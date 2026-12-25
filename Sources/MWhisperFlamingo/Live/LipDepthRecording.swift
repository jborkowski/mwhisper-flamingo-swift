import Foundation
import MLX

package struct LipDepthRecording: Sendable {
    package let frames: [[Float]]
    package let audio: [Float]?
    package let depthMM: [Float?]
    package let hypothesis: String
    package let language: String
    package let mode: DecodeMode
    package var headPose: [SIMD4<Float>?]?
    package var neutralMM: Double?
    package var baselineSDMM: Double?
    package var transcript: String?

    private static let columns = "neutralRelativeProtrusionMM,validMask"
    private static let poseColumns = "cheekDepthMM,yawDeg,pitchDeg,rollDeg,validMask"

    package static func load(from url: URL) throws -> LipDepthRecording {
        let invalid = CocoaError(.fileReadCorruptFile, userInfo: [
            NSLocalizedDescriptionKey: "Invalid lip depth recording: \(url.lastPathComponent)"
        ])
        guard url.isFileURL, url.pathExtension == "safetensors" else { throw invalid }
        let (arrays, metadata) = try MLX.loadArraysAndMetadata(url: url)
        let side = VideoPreprocessor.cropSize
        guard let frames = arrays["frames"], frames.ndim == 3, frames.dtype == .float32,
              (1 ... LiveCameraCapture.maxFrames).contains(frames.dim(0)),
              frames.shape == [frames.dim(0), side, side],
              let depth = arrays["lipDepth"], depth.shape == [frames.dim(0), 2], depth.dtype == .float32,
              metadata["fps"].flatMap(Double.init) == VideoPreprocessor.defaultVideoFPS,
              metadata["lipDepthColumns"] == columns,
              let mode = metadata["mode"].flatMap(DecodeMode.init(rawValue:)),
              let language = metadata["language"], let transcript = metadata["transcript"],
              !transcript.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { throw invalid }
        let count = frames.dim(0)
        let pixels = frames.asArray(Float.self)
        guard pixels.allSatisfy(\.isFinite) else { throw invalid }
        let video = stride(from: 0, to: pixels.count, by: side * side).map { Array(pixels[$0 ..< ($0 + side * side)]) }
        let data = depth.asArray(Float.self)
        let measurements = try (0 ..< count).map { index -> Float? in
            let mask = data[2 * index + 1]
            guard mask == 0 || mask == 1 else { throw invalid }
            return mask == 1 ? LipDepthSampler.validDisplacement(data[2 * index]) : nil
        }
        var audio: [Float]?
        if mode != .vsr {
            guard let samples = arrays["audio"], samples.ndim == 1, samples.dtype == .float32,
                  metadata["audioSampleRate"] == String(AudioPreprocessor.sampleRate),
                  VideoPreprocessor.expectedVideoFrameCount(audioSampleCount: samples.size) == count
            else { throw invalid }
            audio = samples.asArray(Float.self)
            guard audio?.allSatisfy(\.isFinite) == true else { throw invalid }
        }
        var pose: [SIMD4<Float>?]?
        if let tensor = arrays["headPose"] {
            guard metadata["headPoseColumns"] == poseColumns, tensor.shape == [count, 5],
                  tensor.dtype == .float32 else { throw invalid }
            let values = tensor.asArray(Float.self)
            guard values.allSatisfy(\.isFinite) else { throw invalid }
            pose = try stride(from: 0, to: values.count, by: 5).map { offset in
                guard values[offset + 4] == 0 || values[offset + 4] == 1 else { throw invalid }
                guard values[offset + 4] == 1 else { return nil }
                return SIMD4(values[offset], values[offset + 1], values[offset + 2], values[offset + 3])
            }
        }
        return LipDepthRecording(
            frames: video, audio: audio, depthMM: measurements, hypothesis: metadata["hypothesis"] ?? "",
            language: language, mode: mode, headPose: pose,
            neutralMM: metadata["neutralMM"].flatMap(Double.init),
            baselineSDMM: metadata["baselineSDMM"].flatMap(Double.init), transcript: transcript
        )
    }

    package func save(to url: URL, transcript: String) async throws {
        let reference = transcript.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !reference.isEmpty, frames.count == depthMM.count,
              depthMM.contains(where: { $0 != nil }), depthMM.allSatisfy({ $0?.isFinite ?? true }),
              frames.allSatisfy({ $0.count == VideoPreprocessor.cropPixels && $0.allSatisfy(\.isFinite) }),
              let video = VideoPreprocessor.makeVideoTensor(fromNormalizedFrames88x88: frames)
        else {
            throw CocoaError(.coderInvalidValue, userInfo: [
                NSLocalizedDescriptionKey: "Provide a reviewed transcript and matching mouth frames with valid depth."
            ])
        }

        let depth = depthMM.flatMap { value -> [Float] in [value ?? 0, value == nil ? 0 : 1] }
        var arrays = [
            "frames": video.squeezed(axes: [0, 4]),
            "lipDepth": MLXArray(depth, [frames.count, 2])
        ]
        var metadata = [
            "transcript": reference, "hypothesis": hypothesis, "language": language, "mode": mode.rawValue,
            "fps": String(VideoPreprocessor.defaultVideoFPS), "lipDepthColumns": Self.columns
        ]
        if let neutralMM { metadata["neutralMM"] = String(neutralMM) }
        if let baselineSDMM { metadata["baselineSDMM"] = String(baselineSDMM) }
        if let headPose {
            guard headPose.count == frames.count else { throw CocoaError(.coderInvalidValue) }
            let pose = headPose.flatMap { value -> [Float] in
                guard let value else { return [0, 0, 0, 0, 0] }
                return [value.x, value.y, value.z, value.w, 1]
            }
            arrays["headPose"] = MLXArray(pose, [frames.count, 5])
            metadata["headPoseColumns"] = Self.poseColumns
        }
        if let audio {
            guard audio.allSatisfy(\.isFinite),
                  VideoPreprocessor.expectedVideoFrameCount(audioSampleCount: audio.count) == frames.count
            else {
                throw CocoaError(.coderInvalidValue, userInfo: [
                    NSLocalizedDescriptionKey: "Audio is invalid or does not match the recorded video duration."
                ])
            }
            arrays["audio"] = MLXArray(audio)
            metadata["audioSampleRate"] = String(AudioPreprocessor.sampleRate)
        }
        try MLX.saveToData(arrays: arrays, metadata: metadata).write(to: url, options: .atomic)
    }
}
