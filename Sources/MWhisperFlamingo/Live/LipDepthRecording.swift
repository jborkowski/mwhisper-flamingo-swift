import Foundation
import MLX

package enum LipDepthSource: String, Sendable, CaseIterable {
    case d435
    case mediaPipeZ
    case fusion

    package var label: String {
        switch self {
        case .d435: "D435 mm"
        case .mediaPipeZ: "MediaPipe Z"
        case .fusion: "D435 + MediaPipe Z"
        }
    }

    package var minimumReadings: Int { self == .d435 ? 1 : 5 }
}

package struct LipDepthSignals: Sendable {
    package let lipDepthMM: [Float?]?
    package let mediaPipeZ: [Float?]?
    package let source: LipDepthSource

    init?(lipDepthMM: [Float?]?, mediaPipeZ: [Float?]?, count: Int) {
        guard lipDepthMM != nil || mediaPipeZ != nil,
              lipDepthMM == nil || lipDepthMM?.count == count,
              mediaPipeZ == nil || mediaPipeZ?.count == count else { return nil }
        self.lipDepthMM = lipDepthMM
        self.mediaPipeZ = mediaPipeZ
        source = lipDepthMM == nil ? .mediaPipeZ : (mediaPipeZ == nil ? .d435 : .fusion)
    }

    package var validCount: Int {
        if let lipDepthMM, let mediaPipeZ {
            return zip(lipDepthMM, mediaPipeZ).count { $0.0 != nil && $0.1 != nil }
        }
        return (lipDepthMM ?? mediaPipeZ ?? []).count { $0 != nil }
    }
}

package struct LipDepthRecording: Sendable {
    package let frames: [[Float]]
    package let audio: [Float]?
    package let depth: LipDepthSignals
    package let hypothesis: String
    package let language: String
    package let mode: DecodeMode
    package var headPose: [SIMD4<Float>?]?
    package var neutralMM: Double?
    package var baselineSDMM: Double?
    package var transcript: String?

    package var source: LipDepthSource { depth.source }

    private static let mmColumns = "neutralRelativeProtrusionMM,validMask"
    private static let zColumns = "cheekMinusLipZOverIrisDistance,validMask"

    private static let poseColumns = "cheekDepthMM,yawDeg,pitchDeg,rollDeg,validMask"

    private static func readDepth(
        _ arrays: [String: MLXArray], _ metadata: [String: String], _ source: LipDepthSource,
        _ count: Int, _ invalid: CocoaError
    ) throws -> LipDepthSignals {
        func readings(_ key: String, columns: String, schema: String) throws -> [Float?]? {
            guard let tensor = arrays[key] else { return nil }
            guard tensor.shape == [count, 2], tensor.dtype == .float32, metadata[schema] == columns else {
                throw invalid
            }
            let data = tensor.asArray(Float.self)
            return try stride(from: 0, to: data.count, by: 2).map { index in
                let mask = data[index + 1]
                guard mask == 0 || mask == 1 else { throw invalid }
                guard mask == 1 else { return nil }
                let value = data[index]
                guard value.isFinite else { throw invalid }
                return key == "lipDepth" ? LipDepthSampler.validDisplacement(value) : value
            }
        }
        let measured = try readings("lipDepth", columns: mmColumns, schema: "lipDepthColumns")
        let relative = try readings("mediaPipeZ", columns: zColumns,
                                    schema: source == .mediaPipeZ ? "lipDepthColumns" : "mediaPipeZColumns")
        guard let depth = LipDepthSignals(lipDepthMM: measured, mediaPipeZ: relative, count: count),
              depth.source == source else { throw invalid }
        return depth
    }

    private static func readPose(
        _ arrays: [String: MLXArray], _ metadata: [String: String], _ count: Int, _ invalid: CocoaError
    ) throws -> [SIMD4<Float>?]? {
        guard let tensor = arrays["headPose"] else { return nil }
        guard metadata["headPoseColumns"] == poseColumns, tensor.shape == [count, 5],
              tensor.dtype == .float32 else { throw invalid }
        let values = tensor.asArray(Float.self)
        guard values.allSatisfy(\.isFinite) else { throw invalid }
        return try stride(from: 0, to: values.count, by: 5).map { offset in
            guard values[offset + 4] == 0 || values[offset + 4] == 1 else { throw invalid }
            guard values[offset + 4] == 1 else { return nil }
            return SIMD4(values[offset], values[offset + 1], values[offset + 2], values[offset + 3])
        }
    }

    package static func load(from url: URL) throws -> LipDepthRecording {
        let invalid = CocoaError(.fileReadCorruptFile, userInfo: [
            NSLocalizedDescriptionKey: "Invalid lip depth recording: \(url.lastPathComponent)"
        ])
        guard url.isFileURL, url.pathExtension == "safetensors" else { throw invalid }
        let (arrays, metadata) = try MLX.loadArraysAndMetadata(url: url)
        let side = VideoPreprocessor.cropSize
        guard let source = LipDepthSource(rawValue: metadata["depthSource"] ?? "d435"),
              let frames = arrays["frames"], frames.ndim == 3, frames.dtype == .float32,
              (1 ... LiveCameraCapture.maxFrames).contains(frames.dim(0)),
              frames.shape == [frames.dim(0), side, side],
              metadata["fps"].flatMap(Double.init) == VideoPreprocessor.defaultVideoFPS,
              let mode = metadata["mode"].flatMap(DecodeMode.init(rawValue:)),
              let language = metadata["language"], let transcript = metadata["transcript"],
              !transcript.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { throw invalid }
        let count = frames.dim(0)
        let pixels = frames.asArray(Float.self)
        guard pixels.allSatisfy(\.isFinite) else { throw invalid }
        let video = stride(from: 0, to: pixels.count, by: side * side).map { Array(pixels[$0 ..< ($0 + side * side)]) }
        let depth = try readDepth(arrays, metadata, source, count, invalid)
        var audio: [Float]?
        if mode != .vsr {
            guard let samples = arrays["audio"], samples.ndim == 1, samples.dtype == .float32,
                  metadata["audioSampleRate"] == String(AudioPreprocessor.sampleRate),
                  VideoPreprocessor.expectedVideoFrameCount(audioSampleCount: samples.size) == count
            else { throw invalid }
            audio = samples.asArray(Float.self)
            guard audio?.allSatisfy(\.isFinite) == true else { throw invalid }
        }
        let pose = try readPose(arrays, metadata, count, invalid)
        return LipDepthRecording(
            frames: video, audio: audio, depth: depth, hypothesis: metadata["hypothesis"] ?? "",
            language: language, mode: mode, headPose: pose,
            neutralMM: metadata["neutralMM"].flatMap(Double.init),
            baselineSDMM: metadata["baselineSDMM"].flatMap(Double.init), transcript: transcript
        )
    }

    package func save(to url: URL, transcript: String) async throws {
        let reference = transcript.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !reference.isEmpty, depth.validCount > 0,
              frames.allSatisfy({ $0.count == VideoPreprocessor.cropPixels && $0.allSatisfy(\.isFinite) }),
              let video = VideoPreprocessor.makeVideoTensor(fromNormalizedFrames88x88: frames)
        else {
            throw CocoaError(.coderInvalidValue, userInfo: [
                NSLocalizedDescriptionKey: "Provide a reviewed transcript and matching mouth frames with valid depth."
            ])
        }

        var arrays = ["frames": video.squeezed(axes: [0, 4])]
        var metadata = [
            "transcript": reference, "hypothesis": hypothesis, "language": language, "mode": mode.rawValue,
            "fps": String(VideoPreprocessor.defaultVideoFPS),
            "lipDepthColumns": source == .mediaPipeZ ? Self.zColumns : Self.mmColumns,
            "depthSource": source.rawValue
        ]
        for (key, stream) in [("lipDepth", depth.lipDepthMM), ("mediaPipeZ", depth.mediaPipeZ)] {
            guard let stream else { continue }
            guard stream.count == frames.count, stream.allSatisfy({ $0?.isFinite ?? true }) else {
                throw CocoaError(.coderInvalidValue)
            }
            let pairs = stream.flatMap { value -> [Float] in [value ?? 0, value == nil ? 0 : 1] }
            arrays[key] = MLXArray(pairs, [frames.count, 2])
        }
        if source == .fusion { metadata["mediaPipeZColumns"] = Self.zColumns }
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
