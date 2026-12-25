import MWhisperFlamingo
import SwiftUI
import Vision

struct LipOpticalFlow: View {
    let frame: LiveVideoFrame?
    @State private var input: AsyncStream<LiveVideoFrame>.Continuation?
    @State private var output: (image: CGImage, arrows: Path)?
    @State private var unavailable = false

    var body: some View {
        let tracked = frame?.crop.status == .tracked
        Group {
            if tracked, let output {
                Image(decorative: output.image, scale: 1).resizable().scaledToFit()
                    .overlay {
                        Canvas { context, size in
                            let scale = size.width / CGFloat(output.image.width)
                            context.scaleBy(x: scale, y: scale)
                            context.stroke(output.arrows, with: .color(.cyan), lineWidth: 0.75)
                        }
                    }
                    .help("GPU optical flow · arrows show 3× displacement")
            } else {
                Text(unavailable ? "GPU flow unavailable" : "Waiting for tracked lips…")
            }
        }
        .onChange(of: frame?.hostMonotonicNs) {
            if tracked, let frame { input?.yield(frame) }
        }
        .task(id: tracked) {
            output = nil
            unavailable = false
            guard tracked, let frame else { return }
            let (frames, continuation) = AsyncStream<LiveVideoFrame>.makeStream(bufferingPolicy: .bufferingNewest(1))
            input = continuation
            defer { continuation.finish() }
            var previous = frame.mouthImage
            var timestamp = frame.hostMonotonicNs
            for await next in frames {
                let current = next.mouthImage
                let elapsed = next.hostMonotonicNs &- timestamp
                defer {
                    previous = current
                    timestamp = next.hostMonotonicNs
                }
                guard let previous, let current, (1 ... 100_000_000).contains(elapsed) else {
                    output = nil
                    continue
                }
                let arrows = try? await Self.flow(from: previous, to: current)
                guard !Task.isCancelled else { return }
                unavailable = arrows == nil
                output = arrows.map { (previous, $0) }
            }
        }
    }

    private nonisolated static func flow(from source: CGImage, to target: CGImage) async throws -> Path? {
        let request = VNGenerateOpticalFlowRequest(targetedCGImage: target)
        request.computationAccuracy = .low
        request.outputPixelFormat = kCVPixelFormatType_TwoComponent32Float
        let devices = try request.supportedComputeStageDevices
        guard let gpu = devices[.main]?.first(where: { if case .gpu = $0 { true } else { false } }) else {
            return nil
        }
        request.setComputeDevice(gpu, for: .main)
        try VNImageRequestHandler(cgImage: source).perform([request])
        guard let buffer = request.results?.first?.pixelBuffer,
              CVPixelBufferGetPixelFormatType(buffer) == request.outputPixelFormat,
              CVPixelBufferLockBaseAddress(buffer, .readOnly) == kCVReturnSuccess else { return nil }
        defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(buffer) else { return nil }
        var path = Path()
        for rowIndex in stride(from: 4, to: CVPixelBufferGetHeight(buffer), by: 8) {
            let row = base.advanced(by: rowIndex * CVPixelBufferGetBytesPerRow(buffer))
                .assumingMemoryBound(to: SIMD2<Float>.self)
            for column in stride(from: 4, to: CVPixelBufferGetWidth(buffer), by: 8) {
                let delta = row[column] * 3
                guard delta.x.isFinite, delta.y.isFinite, simd_length_squared(delta) >= 1 else { continue }
                let tip = SIMD2(Float(column), Float(rowIndex)) + delta
                let wing = SIMD2(-delta.y, delta.x) * 0.25
                let head = tip - delta * 0.4
                path.move(to: CGPoint(x: column, y: rowIndex))
                path.addLine(to: CGPoint(x: CGFloat(tip.x), y: CGFloat(tip.y)))
                for end in [head + wing, head - wing] {
                    path.move(to: CGPoint(x: CGFloat(tip.x), y: CGFloat(tip.y)))
                    path.addLine(to: CGPoint(x: CGFloat(end.x), y: CGFloat(end.y)))
                }
            }
        }
        return path
    }
}
