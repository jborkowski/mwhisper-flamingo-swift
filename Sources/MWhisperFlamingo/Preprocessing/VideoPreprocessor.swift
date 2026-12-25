import Accelerate
import AVFoundation
import CoreVideo
import Foundation
import MLX

public enum VideoPreprocessorError: Error, CustomStringConvertible {
    case noVideoTrack(URL)
    case readerFailed(String)
    case invalidFrameDimensions(String)

    public var description: String {
        switch self {
        case .noVideoTrack(let url): return "No video track found in \(url.path)"
        case .readerFailed(let msg): return "AVAssetReader failed: \(msg)"
        case .invalidFrameDimensions(let msg): return "Invalid video frame dimensions: \(msg)"
        }
    }
}

public enum VideoPreprocessor {
    public static let cropSize: Int = 88
    public static let cropPixels: Int = cropSize * cropSize // 7744
    public static let imageMean: Float = 0.421
    public static let imageStd: Float = 0.165
    public static let defaultVideoFPS: Double = 25.0

    /// Returns `round(audioSampleCount / sampleRate * videoFPS)`.
    public static func expectedVideoFrameCount(
        audioSampleCount: Int,
        sampleRate: Int = 16_000,
        videoFPS: Double = defaultVideoFPS
    ) -> Int {
        Int((Double(audioSampleCount) / Double(sampleRate) * videoFPS).rounded())
    }

    public static func makeVideoTensor(
        fromNormalizedFrames88x88 frames: [[Float]],
        targetFrameCount: Int? = nil
    ) -> MLXArray? {
        let count = min(frames.count, targetFrameCount ?? frames.count)
        guard count > 0 else { return nil }
        let selected = frames.prefix(count)
        precondition(selected.allSatisfy { $0.count == cropPixels })
        return MLXArray(Array(selected.joined()), [1, count, cropSize, cropSize, 1])
    }

    static func centerCrop(_ frame: [UInt8]) -> [UInt8] {
        precondition(frame.count == 96 * 96)
        var crop = [UInt8](repeating: 0, count: cropPixels)
        for row in 0..<cropSize {
            let start = (4 + row) * 96 + 4
            crop.replaceSubrange((row * cropSize)..<((row + 1) * cropSize), with: frame[start..<(start + cropSize)])
        }
        return crop
    }

    static func normalize(_ gray: [UInt8]) -> [Float] {
        var values = vDSP.integerToFloatingPoint(gray, floatingPointType: Float.self)
        vDSP.multiply(1 / 255, values, result: &values)
        vDSP.add(-imageMean, values, result: &values)
        vDSP.multiply(1 / imageStd, values, result: &values)
        return values
    }

    static func grayscale(_ bgra: inout vImage_Buffer) -> [UInt8] {
        var gray = [UInt8](repeating: 0, count: cropPixels)
        gray.withUnsafeMutableBytes { bytes in
            var output = vImage_Buffer(data: bytes.baseAddress, height: bgra.height, width: bgra.width, rowBytes: cropSize)
            let bt601: [Int16] = [114, 587, 299, 0]
            _ = vImageMatrixMultiply_ARGB8888ToPlanar8(&bgra, &output, bt601, 1000, nil, 0, 0)
        }
        return gray
    }

    /// Reads a 25 fps MP4 mouth clip via AVFoundation, converts to grayscale, center-crops `88x88`,
    /// normalizes `(gray / 255.0 - 0.421) / 0.165`, trims to `targetFrameCount`, and returns `[1, T_v, 88, 88, 1]`.
    public static func loadVideoMP4(url: URL, targetFrameCount: Int? = nil) throws -> MLXArray? {
        try makeVideoTensor(fromNormalizedFrames88x88: loadFrames(url: url, targetFrameCount: targetFrameCount))
    }

    static func loadFrames(url: URL, targetFrameCount: Int?) throws -> [[Float]] {
        try waitForResult {
            try await readFrames(url: url, targetFrameCount: targetFrameCount)
        }
    }

    private static func readFrames(url: URL, targetFrameCount: Int?) async throws -> [[Float]] {
        let asset = AVURLAsset(url: url)
        guard let track = try await asset.loadTracks(withMediaType: .video).first else {
            throw VideoPreprocessorError.noVideoTrack(url)
        }

        let reader = try AVAssetReader(asset: asset)
        let outputSettings: [String: Any] = [
            kCVPixelBufferPixelFormatTypeKey as String: Int(kCVPixelFormatType_32BGRA)
        ]
        let trackOutput = AVAssetReaderTrackOutput(track: track, outputSettings: outputSettings)
        trackOutput.alwaysCopiesSampleData = false
        reader.add(trackOutput)

        guard reader.startReading() else {
            throw VideoPreprocessorError.readerFailed(reader.error?.localizedDescription ?? "Unknown start error")
        }

        var frames: [[Float]] = []

        while reader.status == .reading, frames.count < (targetFrameCount ?? .max) {
            guard let sampleBuffer = trackOutput.copyNextSampleBuffer() else { break }
            guard let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { continue }

            CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
            defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }

            let width = CVPixelBufferGetWidth(pixelBuffer)
            let height = CVPixelBufferGetHeight(pixelBuffer)
            let bytesPerRow = CVPixelBufferGetBytesPerRow(pixelBuffer)
            guard let basePtr = CVPixelBufferGetBaseAddress(pixelBuffer)?.assumingMemoryBound(to: UInt8.self) else { continue }
            guard width >= cropSize && height >= cropSize else {
                throw VideoPreprocessorError.invalidFrameDimensions("Frame \(width)x\(height) smaller than \(cropSize)x\(cropSize)")
            }

            let dx = (width - cropSize + 1) / 2
            let dy = (height - cropSize + 1) / 2
            var crop = vImage_Buffer(
                data: basePtr.advanced(by: dy * bytesPerRow + dx * 4),
                height: vImagePixelCount(cropSize), width: vImagePixelCount(cropSize), rowBytes: bytesPerRow
            )
            frames.append(normalize(grayscale(&crop)))
        }

        if reader.status == .failed {
            throw VideoPreprocessorError.readerFailed(reader.error?.localizedDescription ?? "Unknown read error")
        }

        return frames
    }
}
