import Foundation
import MLX

public enum RecognitionError: LocalizedError {
    case requiresUSR
    case englishOnly
    case noVideo
    case tooLong

    public var errorDescription: String? {
        switch self {
        case .requiresUSR: "VSR requires USR 2.0 weights. Run just download usr2."
        case .englishOnly: "USR 2.0 supports English only."
        case .noVideo: "No usable mouth video. Check for missing or frozen frames."
        case .tooLong: "USR 2.0 accepts up to 30 seconds of video per utterance."
        }
    }
}

public final class USR2Engine {
    public let variant: USR2Variant
    public let loadReport: WeightLoadReport
    private let encoders: ANEEncoders
    let depthAdapters: [LipDepthSource: LipDepthAdapter]
    public var aneResEncoder: ANEResEncoder? { encoders.visual }
    private let model: USR2Model
    private let vocabulary: USR2Vocabulary

    public static func variant(at url: URL) throws -> USR2Variant? {
        try ModelWeights(url).usr2Variant()
    }

    public convenience init(weightsURL: URL) throws {
        try self.init(weights: ModelWeights(weightsURL))
    }

    package init(weights: ModelWeights, live: Bool = false) throws {
        guard let variant = try weights.usr2Variant() else {
            throw RecognitionError.requiresUSR
        }
        self.variant = variant
        model = USR2Model(variant)
        vocabulary = try USR2Vocabulary()
        loadReport = try WeightLoader.applyWeights(weights.load().arrays, into: model)
        depthAdapters = LipDepthAdapter.loadAll(for: weights.url)
        encoders = ANEEncoders(for: weights.url, visualOnly: true, live: live)
    }

    public func decode(videoURL: URL) throws -> DecodeResult {
        let frames = try VideoPreprocessor.loadFrames(url: videoURL, targetFrameCount: LiveCameraCapture.maxFrames + 1)
        return try decode(frames88x88: frames)
    }

    static func hasChangingFrames(_ frames: [[Float]]) -> Bool {
        guard let first = frames.first else { return false }
        return frames.dropFirst().contains { $0 != first }
    }

    private func extractFeatures(
        _ frames: [[Float]],
        cache: LiveANEResEncoderCache? = nil,
        shouldCancel: (@Sendable () -> Bool)? = nil
    ) throws -> MLXArray {
        guard frames.count <= LiveCameraCapture.maxFrames else { throw RecognitionError.tooLong }
        if shouldCancel?() == true { throw CancellationError() }
        guard Self.hasChangingFrames(frames) else { throw RecognitionError.noVideo }
        if let aneResEncoder {
            return try aneResEncoder.encodeSequence(frames88x88: frames, cache: cache, shouldCancel: shouldCancel)
        }
        guard let video = VideoPreprocessor.makeVideoTensor(fromNormalizedFrames88x88: frames) else {
            throw RecognitionError.noVideo
        }
        return model.extractFeatures(video)
    }

    func trainingExample(_ clip: LipDepthRecording) throws -> LipDepthExample {
        guard clip.language == "en" else { throw RecognitionError.englishOnly }
        let tokens = try vocabulary.tokens(clip.transcript ?? "")
        guard tokens.count < clip.frames.count else {
            throw LipDepthTrainingError("The reference is too long for the recorded video.")
        }
        let end = USR2Vocabulary.end
        let labels = LipDepthLabels(prompt: [end], tokens: tokens, end: end)
        let features = try extractFeatures(clip.frames)
        eval(features)
        return LipDepthExample(
            features: features,
            loss: { [model] in model.loss($0, labels: labels) },
            transcribe: { [model, vocabulary] in
                try vocabulary.text(model.decode(model.encodeFromFrontend($0), shouldCancel: nil))
            }
        )
    }

    public func decode(
        frames88x88: [[Float]],
        lipDepthMM: [Float?]? = nil,
        mediaPipeZ: [Float?]? = nil,
        cache: LiveANEResEncoderCache? = nil,
        shouldCancel: (@Sendable () -> Bool)? = nil
    ) throws -> DecodeResult {
        let start = CFAbsoluteTimeGetCurrent()
        let count = frames88x88.count
        let frontend = try extractFeatures(frames88x88, cache: cache, shouldCancel: shouldCancel)
        let depth = LipDepthSignals(lipDepthMM: lipDepthMM, mediaPipeZ: mediaPipeZ, count: count)
        let adapted = depth.flatMap { depthAdapters[$0.source]?(frontend, depth: $0) }
        let memory = model.encodeFromFrontend(adapted ?? frontend)
        eval(memory)
        let encoded = CFAbsoluteTimeGetCurrent()
        let tokens = try model.decode(memory, shouldCancel: shouldCancel)
        let text = vocabulary.text(tokens)
        let end = CFAbsoluteTimeGetCurrent()
        return DecodeResult(
            text: text, promptTokens: [USR2Vocabulary.end], generatedTokens: tokens, language: "en",
            requestedMode: .vsr, effectiveMode: .vsr, audioDurationSec: 0, audioFrames: 0, videoFrames: count,
            encodeTimeSec: encoded - start, decodeTimeSec: end - encoded, totalTimeSec: end - start,
            rtf: (end - start) * VideoPreprocessor.defaultVideoFPS / Double(count),
            peakMemoryBytes: MLX.Memory.peakMemory, gateTanhValues: [], diagnostics: nil,
            beamSize: 1, noSpeechProb: .nan, avgLogProb: .nan
        )
    }
}

public enum LiveRecognizer {
    case flamingo(MWhisperFlamingoEngine)
    case usr2(USR2Engine)
    case none

    public init(weightsURL: URL) throws {
        try self.init(weights: ModelWeights(weightsURL))
    }

    package init(weights: ModelWeights, live: Bool = true) throws {
        if try weights.usr2Variant() != nil {
            self = try .usr2(USR2Engine(weights: weights, live: live))
        } else {
            self = try .flamingo(MWhisperFlamingoEngine(weights: weights, live: live))
        }
    }

    public var visualOnly: Bool {
        switch self {
        case .flamingo: false
        case .usr2, .none: true
        }
    }

    package func hasAdapter(for source: LipDepthSource) -> Bool {
        switch self {
        case let .flamingo(engine): engine.depthAdapters[source] != nil
        case let .usr2(engine): engine.depthAdapters[source] != nil
        case .none: false
        }
    }

    public var aneResEncoder: ANEResEncoder? {
        switch self {
        case let .flamingo(engine): engine.aneResEncoder
        case let .usr2(engine): engine.aneResEncoder
        case .none: nil
        }
    }

    public var acceleratorSummary: String {
        switch self {
        case let .flamingo(engine):
            let res = engine.aneResEncoder != nil ? "ResEncoder=ANE" : "ResEncoder=MLX"
            let aud = engine.aneAudioEncoder.map { "AudioEncoder=ANE(\($0.bucketSizes))" } ?? "AudioEncoder=MLX"
            return "\(res), \(aud), Transformers/Decoder=MLX"
        case let .usr2(engine):
            let res = engine.aneResEncoder != nil ? "ResEncoder=ANE" : "ResEncoder=MLX"
            return "\(res), RelAttn/Decoder=MLX"
        case .none:
            return "Inference disabled (--lip-depth)"
        }
    }

    public var name: String {
        switch self {
        case let .flamingo(engine): engine.model.config.presetName
        case let .usr2(engine): engine.variant.name
        case .none: "Lip Depth Spike"
        }
    }

    public var summary: String {
        switch self {
        case let .flamingo(engine): engine.model.config.summary
        case .usr2: name + " (English VSR, greedy)"
        case .none: "D435i lip-depth spike (inference disabled)"
        }
    }

    public var loadReport: WeightLoadReport {
        switch self {
        case let .flamingo(engine): engine.loadReport
        case let .usr2(engine): engine.loadReport
        case .none: WeightLoadReport(tensorCount: 0, totalParams: 0, dtypeCounts: [:])
        }
    }

    package func decode(
        audio: [Float],
        video: [[Float]],
        lipDepthMM: [Float?]? = nil,
        mediaPipeZ: [Float?]? = nil,
        options: DecodeOptions,
        aneResCache: LiveANEResEncoderCache? = nil
    ) throws -> DecodeResult {
        switch self {
        case let .flamingo(engine):
            try engine.decode(
                audioSamples16k: audio,
                normalizedVideoFrames88x88: video,
                lipDepthMM: lipDepthMM, mediaPipeZ: mediaPipeZ,
                options: options,
                aneResCache: aneResCache
            )
        case let .usr2(engine):
            try engine.decode(
                frames88x88: video,
                lipDepthMM: lipDepthMM, mediaPipeZ: mediaPipeZ,
                cache: aneResCache,
                shouldCancel: options.shouldCancel
            )
        case .none:
            throw RecognitionError.noVideo
        }
    }
}
