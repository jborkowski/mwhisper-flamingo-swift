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

    private static let inv255: Float = 1.0 / 255.0
    private static let invStd: Float = 1.0 / imageStd

    private static func resolvedFrameCount(_ available: Int, target: Int?) -> Int? {
        let count = target.map { min(available, max(0, $0)) } ?? available
        return count > 0 ? count : nil
    }

    private static func tensor(_ flat: [Float], frameCount: Int) -> MLXArray {
        MLXArray(flat, [1, frameCount, cropSize, cropSize, 1])
    }

    private static func centerOffset(_ size: Int) -> Int {
        Int((Double(size - cropSize) / 2.0).rounded())
    }

    private static func normalize(_ gray: Float) -> Float {
        (gray * inv255 - imageMean) * invStd
    }

    /// Wraps pre-cropped, pre-normalized `88x88` frames (`(gray/255 - 0.421) / 0.165`) into `[1, T_v, 88, 88, 1]`.
    /// Returns `nil` when `frames` is empty or trimmed length is `0`.
    public static func makeVideoTensor(
        fromNormalizedFrames88x88 frames: [[Float]],
        targetFrameCount: Int? = nil
    ) -> MLXArray? {
        guard let count = Self.resolvedFrameCount(frames.count, target: targetFrameCount) else { return nil }

        var flat = [Float]()
        flat.reserveCapacity(count * cropPixels)
        for f in frames[..<count] {
            precondition(f.count == cropPixels, "Expected \(cropPixels) floats per frame, got \(f.count)")
            flat.append(contentsOf: f)
        }
        return tensor(flat, frameCount: count)
    }

    /// Wraps a flat buffer of `frameCount * 88 * 88` pre-normalized floats into `[1, T_v, 88, 88, 1]`.
    /// Returns `nil` when `frameCount` or trimmed length is `0`.
    public static func makeVideoTensor(
        fromFlatNormalized88x88 buffer: [Float],
        frameCount: Int,
        targetFrameCount: Int? = nil
    ) -> MLXArray? {
        precondition(buffer.count >= frameCount * cropPixels, "Buffer too small for \(frameCount) 88x88 frames")
        guard let count = Self.resolvedFrameCount(frameCount, target: targetFrameCount) else { return nil }

        let totalFloats = count * cropPixels
        return tensor(buffer.count == totalFloats ? buffer : Array(buffer[..<totalFloats]), frameCount: count)
    }

    /// Center-crops `width x height` (default `96x96`) UInt8 grayscale frames to `88x88`,
    /// normalizes via `(gray / 255.0 - 0.421) / 0.165`, and returns `[1, T_v, 88, 88, 1]`.
    public static func makeVideoTensor(
        fromGrayscale96x96Frames frames: [[UInt8]],
        width: Int = 96,
        height: Int = 96,
        targetFrameCount: Int? = nil
    ) -> MLXArray? {
        guard width >= cropSize && height >= cropSize else { return nil }
        guard let count = Self.resolvedFrameCount(frames.count, target: targetFrameCount) else { return nil }

        let deltaW = centerOffset(width)
        let deltaH = centerOffset(height)

        var flat = [Float](repeating: 0, count: count * cropPixels)
        for t in 0..<count {
            let src = frames[t]
            precondition(src.count == width * height, "Expected \(width * height) bytes per frame, got \(src.count)")
            let frameOutOffset = t * cropPixels
            for y in 0..<cropSize {
                let srcRow = (deltaH + y) * width + deltaW
                let dstRow = frameOutOffset + y * cropSize
                for x in 0..<cropSize {
                    flat[dstRow + x] = normalize(Float(src[srcRow + x]))
                }
            }
        }
        return tensor(flat, frameCount: count)
    }

    /// Reads a 25 fps MP4 mouth clip via AVFoundation, converts to grayscale, center-crops `88x88`,
    /// normalizes `(gray / 255.0 - 0.421) / 0.165`, trims to `targetFrameCount`, and returns `[1, T_v, 88, 88, 1]`.
    public static func loadVideoMP4(url: URL, targetFrameCount: Int? = nil) throws -> MLXArray? {
        let asset = AVURLAsset(url: url)
        let semaphore = DispatchSemaphore(value: 0)
        var loadedTracks: [AVAssetTrack] = []
        var loadError: Error?

        Task {
            do {
                loadedTracks = try await asset.loadTracks(withMediaType: .video)
            } catch {
                loadError = error
            }
            semaphore.signal()
        }
        semaphore.wait()

        if let loadError { throw loadError }
        guard let track = loadedTracks.first else {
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

        while reader.status == .reading {
            if let target = targetFrameCount, frames.count >= target { break }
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

            let deltaW = centerOffset(width)
            let deltaH = centerOffset(height)
            var frame = [Float](repeating: 0, count: cropPixels)

            for y in 0..<cropSize {
                let rowPtr = basePtr.advanced(by: (deltaH + y) * bytesPerRow)
                let dstRow = y * cropSize
                for x in 0..<cropSize {
                    let px = rowPtr.advanced(by: (deltaW + x) * 4)
                    // 32BGRA -> BT.601 grayscale matching cv2.cvtColor(BGR2GRAY)
                    let b = Float(px[0])
                    let g = Float(px[1])
                    let r = Float(px[2])
                    let gray = (0.114 * b + 0.587 * g + 0.299 * r).rounded()
                    frame[dstRow + x] = normalize(gray)
                }
            }
            frames.append(frame)
        }

        if reader.status == .failed {
            throw VideoPreprocessorError.readerFailed(reader.error?.localizedDescription ?? "Unknown read error")
        }

        return makeVideoTensor(fromNormalizedFrames88x88: frames, targetFrameCount: targetFrameCount)
    }
}
