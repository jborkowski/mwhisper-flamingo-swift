import Foundation
import MLX

public enum RecognitionError: LocalizedError {
    case requiresUSR
    case englishOnly
    case noVideo
    case tooLong

    public var errorDescription: String? {
        switch self {
        case .requiresUSR: return "VSR requires USR 2.0 weights. Run just download usr2."
        case .englishOnly: return "USR 2.0 supports English only."
        case .noVideo: return "No usable mouth video. Check for missing or frozen frames."
        case .tooLong: return "USR 2.0 accepts up to 30 seconds of video per utterance."
        }
    }
}

public final class USR2Engine {
    public let variant: USR2Variant
    public let loadReport: WeightLoadReport
    public let aneResEncoder: ANEResEncoder?
    private let model: USR2Model
    private let vocabulary: USR2Vocabulary

    public static func variant(at url: URL) throws -> USR2Variant? {
        let metadata = try WeightLoader.readSafetensorsHeader(url: url).metadata
        return metadata["architecture"].flatMap(USR2Variant.init(rawValue:))
    }

    public convenience init(weightsURL: URL) throws {
        guard let variant = try Self.variant(at: weightsURL) else { throw RecognitionError.requiresUSR }
        try self.init(weightsURL: weightsURL, variant: variant)
    }

    fileprivate init(weightsURL: URL, variant: USR2Variant) throws {
        self.variant = variant
        model = USR2Model(variant)
        vocabulary = try USR2Vocabulary()
        loadReport = try WeightLoader.applyWeights(MLX.loadArrays(url: weightsURL), into: model, from: weightsURL)
        aneResEncoder = ANEResEncoder.loadOrCompile(for: weightsURL, resEncoderOnly: true)
    }

    public func decode(videoURL: URL) throws -> DecodeResult {
        try decode(VideoPreprocessor.loadVideoMP4(url: videoURL, targetFrameCount: LiveCameraCapture.maxFrames + 1))
    }

    static func hasChangingFrames(_ video: MLXArray) -> Bool {
        guard video.dim(1) > 1 else { return false }
        let first = video[0..., 0..<1, 0..., 0..., 0...]
        return abs(video - first).max().item(Float.self) > 0
    }

    private static func hasChangingFrames(_ frames: [[Float]]) -> Bool {
        guard let first = frames.first, frames.count > 1 else { return false }
        for frame in frames.dropFirst() where frame != first { return true }
        return false
    }

    public func decode(
        frames88x88: [[Float]],
        cache: LiveANEResEncoderCache? = nil,
        shouldCancel: (() -> Bool)? = nil
    ) throws -> DecodeResult {
        guard !frames88x88.isEmpty else { throw RecognitionError.noVideo }
        let count = frames88x88.count
        guard count <= LiveCameraCapture.maxFrames else { throw RecognitionError.tooLong }
        if shouldCancel?() == true { throw CancellationError() }
        guard Self.hasChangingFrames(frames88x88) else { throw RecognitionError.noVideo }
        if let aneResEncoder {
            let start = CFAbsoluteTimeGetCurrent()
            let frontend = try aneResEncoder.encodeSequence(frames88x88: frames88x88, cache: cache, shouldCancel: shouldCancel)
            let memory = model.encodeFromFrontend(frontend)
            eval(memory)
            return try finishDecode(memory: memory, frameCount: count, start: start, shouldCancel: shouldCancel)
        }
        return try decode(VideoPreprocessor.makeVideoTensor(fromNormalizedFrames88x88: frames88x88), shouldCancel: shouldCancel)
    }

    func decode(_ video: MLXArray?, shouldCancel: (() -> Bool)? = nil) throws -> DecodeResult {
        guard let video else { throw RecognitionError.noVideo }
        let count = video.dim(1)
        guard count <= LiveCameraCapture.maxFrames else { throw RecognitionError.tooLong }
        if shouldCancel?() == true { throw CancellationError() }
        guard Self.hasChangingFrames(video) else { throw RecognitionError.noVideo }
        let start = CFAbsoluteTimeGetCurrent()
        let memory: MLXArray
        if let aneResEncoder {
            let frames = ANEResEncoder.extractFrames(from: video)
            let frontend = try aneResEncoder.encodeSequence(frames88x88: frames, shouldCancel: shouldCancel)
            memory = model.encodeFromFrontend(frontend)
        } else {
            memory = model.encode(video)
        }
        eval(memory)
        return try finishDecode(memory: memory, frameCount: count, start: start, shouldCancel: shouldCancel)
    }

    private func finishDecode(
        memory: MLXArray,
        frameCount: Int,
        start: CFAbsoluteTime,
        shouldCancel: (() -> Bool)?
    ) throws -> DecodeResult {
        let encoded = CFAbsoluteTimeGetCurrent()
        let tokens = try model.decode(memory, shouldCancel: shouldCancel)
        let text = vocabulary.text(tokens)
        let end = CFAbsoluteTimeGetCurrent()
        return DecodeResult(
            text: text, promptTokens: [USR2Vocabulary.end], generatedTokens: tokens, language: "en",
            requestedMode: .vsr, effectiveMode: .vsr, audioDurationSec: 0, audioFrames: 0, videoFrames: frameCount,
            encodeTimeSec: encoded - start, decodeTimeSec: end - encoded, totalTimeSec: end - start,
            rtf: (end - start) * VideoPreprocessor.defaultVideoFPS / Double(frameCount),
            peakMemoryBytes: MLX.Memory.peakMemory, gateTanhValues: [], diagnostics: nil,
            beamSize: 1, noSpeechProb: .nan, avgLogProb: .nan,
            compressionRatio: MWhisperFlamingoEngine.compressionRatio(of: text)
        )
    }
}

public enum LiveRecognizer {
    case flamingo(MWhisperFlamingoEngine)
    case usr2(USR2Engine)

    public init(weightsURL: URL) throws {
        if let variant = try USR2Engine.variant(at: weightsURL) {
            self = .usr2(try USR2Engine(weightsURL: weightsURL, variant: variant))
        } else {
            self = .flamingo(try MWhisperFlamingoEngine(weightsURL: weightsURL))
        }
    }

    public var visualOnly: Bool {
        if case .usr2 = self { return true }
        return false
    }

    public var aneResEncoder: ANEResEncoder? {
        switch self {
        case .flamingo(let engine): return engine.aneResEncoder
        case .usr2(let engine): return engine.aneResEncoder
        }
    }

    public var acceleratorSummary: String {
        switch self {
        case .flamingo(let engine):
            let res = engine.aneResEncoder != nil ? "ResEncoder=ANE" : "ResEncoder=MLX"
            let aud = engine.aneAudioEncoder.map { "AudioEncoder=ANE(\($0.bucketSizes))" } ?? "AudioEncoder=MLX"
            return "\(res), \(aud), Transformers/Decoder=MLX"
        case .usr2(let engine):
            let res = engine.aneResEncoder != nil ? "ResEncoder=ANE" : "ResEncoder=MLX"
            return "\(res), RelAttn/Decoder=MLX"
        }
    }

    public var name: String {
        switch self {
        case .flamingo(let engine): return engine.model.config.presetName
        case .usr2(let engine): return engine.variant.name
        }
    }

    public var summary: String {
        if case .flamingo(let engine) = self { return engine.model.config.summary }
        return name + " (English VSR, greedy)"
    }

    public var loadReport: WeightLoadReport {
        switch self {
        case .flamingo(let engine): return engine.loadReport
        case .usr2(let engine): return engine.loadReport
        }
    }

    func decode(
        audio: [Float],
        video: [[Float]],
        options: DecodeOptions,
        aneResCache: LiveANEResEncoderCache? = nil
    ) throws -> DecodeResult {
        switch self {
        case .flamingo(let engine):
            return try engine.decode(
                audioSamples16k: audio,
                normalizedVideoFrames88x88: video,
                options: options,
                aneResCache: aneResCache
            )
        case .usr2(let engine):
            return try engine.decode(
                frames88x88: video,
                cache: aneResCache,
                shouldCancel: options.shouldCancel
            )
        }
    }
}
