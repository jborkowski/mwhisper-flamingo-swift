import MWhisperFlamingo
import SwiftUI

struct LipDepthInspector: View {
    @Bindable var session: LiveWindowApp
    @State private var rotation: Float = 25

    var body: some View {
        let sample = session.frame?.lipDepth
        VStack(spacing: 8) {
            Picker("Depth view", selection: $session.depthDetail) {
                ForEach(LipDepthDetail.allCases, id: \.self) { Text($0.rawValue) }
            }
            .labelsHidden()
            Group {
                switch session.depthDetail {
                case .face:
                    pointCloud(sample?.landmarks3D ?? [])
                case .mask, .segmentation:
                    if let image = Self.regionImage(sample?.segmentation ?? [], mask: session.depthDetail == .mask) {
                        Image(decorative: image, scale: 1).resizable().interpolation(.none).scaledToFit()
                        if session.depthDetail == .segmentation {
                            HStack {
                                Text("Lip").foregroundStyle(.cyan)
                                Text("Opening").foregroundStyle(.orange)
                                Text("No depth").foregroundStyle(.red)
                            }
                        }
                    } else { Text("Waiting for lip depth…") }
                case .blendshapes:
                    BlendshapeView(sample: sample)
                case .flow:
                    LipOpticalFlow(frame: session.frame)
                }
            }
            .frame(maxHeight: .infinity)
        }
        .font(.caption)
        .frame(width: 180)
        .padding(10)
        .background(Color(white: 0.06))
        .environment(\.colorScheme, .dark)
    }

    private func pointCloud(_ points: [SIMD3<Float>?]) -> some View {
        let valid = points.compactMap(\.self)
        let center = valid.reduce(.zero, +) / Float(max(1, valid.count))
        let yaw = rotation * .pi / 180
        let cosine = cos(yaw), sine = sin(yaw)
        return VStack {
            Canvas { context, size in
                let scale = min(size.width, size.height) / 0.23
                var face = Path(), lips = Path(), cheeks = Path()
                for (index, point) in points.enumerated() {
                    guard let point else { continue }
                    let delta = point - center
                    let screenX = size.width / 2 + CGFloat(delta.x * cosine + delta.z * sine) * scale
                    let screenY = size.height / 2 + CGFloat(delta.y) * scale
                    let dot = CGRect(x: screenX - 1, y: screenY - 1, width: 2, height: 2)
                    if LipDepthSampler.outerLipIndices.contains(index) {
                        lips.addEllipse(in: dot.insetBy(dx: -1, dy: -1))
                    } else if LipDepthSampler.cheekIndices.contains(index) {
                        cheeks.addEllipse(in: dot.insetBy(dx: -1, dy: -1))
                    } else {
                        face.addEllipse(in: dot)
                    }
                }
                context.fill(face, with: .color(.white.opacity(0.8)))
                context.fill(lips, with: .color(.cyan))
                context.fill(cheeks, with: .color(.yellow))
            }
            .clipped()
            Text("\(valid.count) / \(LipDepthSampler.faceLandmarkCount) points with depth")
                .monospacedDigit()
            Slider(value: $rotation, in: -90 ... 90).accessibilityLabel("Rotate 3D face")
        }
    }

    private static func regionImage(_ labels: [UInt8], mask: Bool) -> CGImage? {
        let side = LipDepthSampler.maskSide
        guard labels.count == side * side else { return nil }
        let palette: [UInt8] = LipDepthSampler.Region.allCases.flatMap { region -> [UInt8] in
            if mask { return region == .lip ? [255, 255, 255] : [0, 0, 0] }
            switch region {
            case .invalid: return [255, 65, 65]
            case .background: return [0, 0, 0]
            case .skin: return [65, 75, 92]
            case .lip: return [0, 225, 255]
            case .opening: return [255, 155, 30]
            }
        }
        guard let space = CGColorSpace(indexedBaseSpace: CGColorSpaceCreateDeviceRGB(),
                                       last: palette.count / 3 - 1, colorTable: palette),
            let provider = CGDataProvider(data: Data(labels) as CFData) else { return nil }
        return CGImage(width: side, height: side, bitsPerComponent: 8, bitsPerPixel: 8, bytesPerRow: side,
                       space: space, bitmapInfo: [], provider: provider, decode: nil,
                       shouldInterpolate: false, intent: .defaultIntent)
    }
}

private struct BlendshapeView: View {
    let sample: LipDepthFrameSample?
    @State private var input: AsyncStream<[SIMD2<Float>]>.Continuation?
    @State private var scores: [(name: String, score: Float)] = []
    @State private var message = "Waiting for face…"

    var body: some View {
        Group {
            if scores.isEmpty {
                Text(message)
            } else {
                ScrollView {
                    LazyVStack(spacing: 5) {
                        ForEach(scores, id: \.name) { item in
                            HStack {
                                Text(item.name).lineLimit(1).minimumScaleFactor(0.75)
                                Spacer()
                                Text(item.score, format: .number.precision(.fractionLength(2))).monospacedDigit()
                            }
                            .background(alignment: .leading) {
                                GeometryReader { proxy in
                                    Color.cyan.opacity(0.32).frame(width: proxy.size.width * CGFloat(item.score))
                                }
                            }
                        }
                    }
                }
            }
        }
        .onChange(of: sample?.hostMonotonicNs) { input?.yield(sample?.expressionLandmarks ?? []) }
        .task {
            #if canImport(CoreAI)
                if #available(macOS 27, *) {
                    let (stream, continuation) = AsyncStream<[SIMD2<Float>]>.makeStream(
                        bufferingPolicy: .bufferingNewest(1)
                    )
                    input = continuation
                    continuation.yield(sample?.expressionLandmarks ?? [])
                    defer { continuation.finish() }
                    do {
                        let model = try await FaceExpressions()
                        for await points in stream {
                            guard !points.isEmpty else { scores = []; continue }
                            scores = try await model.predict(points)
                        }
                    } catch {
                        scores = []
                        message = String(describing: error)
                    }
                    return
                }
            #endif
            message = "Blendshapes require Core AI on macOS 27."
        }
    }
}
