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
        case let .noVideoTrack(url): "No video track found in \(url.path)"
        case let .readerFailed(msg): "AVAssetReader failed: \(msg)"
        case let .invalidFrameDimensions(msg): "Invalid video frame dimensions: \(msg)"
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
        sampleRate: Int = 16000,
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
        for row in 0 ..< cropSize {
            let start = (4 + row) * 96 + 4
            crop.replaceSubrange((row * cropSize) ..< ((row + 1) * cropSize), with: frame[start ..< (start + cropSize)])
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

    /// Reads a 25 fps MP4 mouth clip via AVFoundation, converts to grayscale, center-crops `88x88`,
    /// normalizes `(gray / 255.0 - 0.421) / 0.165`, trims to `targetFrameCount`, and returns `[1, T_v, 88, 88, 1]`.
    public static func loadVideoMP4(url: URL, targetFrameCount: Int? = nil) throws -> MLXArray? {
        try makeVideoTensor(fromNormalizedFrames88x88: loadFrames(url: url, targetFrameCount: targetFrameCount))
    }

    static func loadFrames(url: URL, targetFrameCount: Int?) throws -> [[Float]] {
        try waitForResult { try await readFrames(url: url, targetFrameCount: targetFrameCount) }
    }

    private static func readFrames(url: URL, targetFrameCount: Int?) async throws -> [[Float]] {
        let asset = AVURLAsset(url: url)
        guard let track = try await asset.loadTracks(withMediaType: .video).first else {
            throw VideoPreprocessorError.noVideoTrack(url)
        }
        var frames: [[Float]] = []
        let bt601: [Int16] = [114, 587, 299, 0]
        let output = AVAssetReaderTrackOutput(track: track, outputSettings: pixelSettings)
        try read(asset, output: output) { sampleBuffer in
            guard frames.count < (targetFrameCount ?? .max) else { return false }
            guard let pixelBuffer = sampleBuffer.imageBuffer else { return true }
            CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
            defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }

            let width = CVPixelBufferGetWidth(pixelBuffer), height = CVPixelBufferGetHeight(pixelBuffer)
            let bytesPerRow = CVPixelBufferGetBytesPerRow(pixelBuffer)
            guard let basePtr = CVPixelBufferGetBaseAddress(pixelBuffer)?.assumingMemoryBound(to: UInt8.self) else {
                return true
            }
            guard width >= cropSize && height >= cropSize else {
                let message = "Frame \(width)x\(height) smaller than \(cropSize)x\(cropSize)"
                throw VideoPreprocessorError.invalidFrameDimensions(message)
            }
            let offsetX = (width - cropSize + 1) / 2, offsetY = (height - cropSize + 1) / 2
            var bgra = vImage_Buffer(
                data: basePtr.advanced(by: offsetY * bytesPerRow + offsetX * 4),
                height: vImagePixelCount(cropSize), width: vImagePixelCount(cropSize), rowBytes: bytesPerRow
            )
            var gray = [UInt8](repeating: 0, count: cropPixels)
            gray.withUnsafeMutableBytes { bytes in
                var output = vImage_Buffer(
                    data: bytes.baseAddress, height: bgra.height, width: bgra.width, rowBytes: cropSize
                )
                _ = vImageMatrixMultiply_ARGB8888ToPlanar8(&bgra, &output, bt601, 1000, nil, 0, 0)
            }
            frames.append(normalize(gray))
            return true
        }
        return frames
    }

    static var pixelSettings: [String: Any] {
        [kCVPixelBufferPixelFormatTypeKey as String: Int(kCVPixelFormatType_32BGRA)]
    }

    static func read(
        _ asset: AVAsset, output: AVAssetReaderOutput, consume: (CMSampleBuffer) throws -> Bool
    ) throws {
        let reader = try AVAssetReader(asset: asset)
        output.alwaysCopiesSampleData = false
        guard reader.canAdd(output) else { throw VideoPreprocessorError.readerFailed("Unsupported track format") }
        reader.add(output)
        guard reader.startReading() else {
            throw VideoPreprocessorError.readerFailed(reader.error?.localizedDescription ?? "Cannot start reader")
        }
        while reader.status == .reading, let sample = output.copyNextSampleBuffer() {
            try Task.checkCancellation()
            if try !autoreleasepool(invoking: { try consume(sample) }) { break }
        }
        if reader.status == .failed {
            throw VideoPreprocessorError.readerFailed(reader.error?.localizedDescription ?? "Unknown read error")
        }
    }
}
