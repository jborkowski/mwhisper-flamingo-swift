import Foundation
import MLX
import MLXNN

public enum DecodeMode: String, Sendable, CaseIterable {
    case asr
    case avsr
    case vsr
}

public struct DecodeOptions: Sendable {
    public let language: String
    public let mode: DecodeMode
    public let maxNewTokens: Int
    public let withoutTimestamps: Bool
    public let verifyVisualPath: Bool
    public let beamSize: Int
    public let lengthPenalty: Float
    public let zeroVideo: Bool
    public let visualGateScale: Float
    public let shouldCancel: (@Sendable () -> Bool)?
    var collectGates = true

    public init(
        language: String = "en",
        mode: DecodeMode = .avsr,
        maxNewTokens: Int = 224,
        withoutTimestamps: Bool = true,
        verifyVisualPath: Bool = false,
        beamSize: Int = 1,
        lengthPenalty: Float = 1.0,
        zeroVideo: Bool = false,
        visualGateScale: Float = 1.0,
        shouldCancel: (@Sendable () -> Bool)? = nil
    ) {
        self.language = language
        self.mode = mode
        self.maxNewTokens = maxNewTokens
        self.withoutTimestamps = withoutTimestamps
        self.verifyVisualPath = verifyVisualPath
        self.beamSize = max(1, beamSize)
        self.lengthPenalty = lengthPenalty
        self.zeroVideo = zeroVideo
        self.visualGateScale = visualGateScale
        self.shouldCancel = shouldCancel
    }
}

public struct TensorStats: Sendable {
    public let name: String
    public let shape: [Int]
    public let dtype: String
    public let allFinite: Bool
    public let mean: Float
    public let std: Float
    public let minVal: Float
    public let maxVal: Float

    public static func compute(name: String, array: MLXArray) -> TensorStats {
        let floats = array.asType(.float32)
        let finite = isFinite(floats)
        let count = sum(finite).item(Int.self)
        guard count > 0 else {
            return TensorStats(
                name: name, shape: array.shape, dtype: "\(array.dtype)", allFinite: floats.size == 0,
                mean: 0, std: 0, minVal: .greatestFiniteMagnitude, maxVal: -.greatestFiniteMagnitude
            )
        }
        let meanVal = sum(which(finite, floats, 0)) / Float(count)
        let variance = sum(which(finite, square(floats - meanVal), 0)) / Float(count)
        let minVal = min(which(finite, floats, Float.greatestFiniteMagnitude))
        let maxVal = max(which(finite, floats, -Float.greatestFiniteMagnitude))
        eval(meanVal, variance, minVal, maxVal)
        return TensorStats(
            name: name, shape: array.shape, dtype: "\(array.dtype)", allFinite: count == floats.size,
            mean: meanVal.item(Float.self), std: variance.item(Float.self).squareRoot(),
            minVal: minVal.item(Float.self), maxVal: maxVal.item(Float.self)
        )
    }
}

public struct VisualPathDiagnostics: Sendable {
    public let audioFeatures: TensorStats
    public let videoInput: TensorStats?
    public let visualFeatures: TensorStats?
    public let firstStepLogits: TensorStats
    public let logitMaxAbsDiffVsZeroVideo: Float?
    public let logitMeanAbsDiffVsZeroVideo: Float?
}

public struct DecodeResult: Sendable {
    public let text: String
    public let promptTokens: [Int]
    public let generatedTokens: [Int]
    public let language: String
    public let requestedMode: DecodeMode
    public let effectiveMode: DecodeMode
    public var durationSec: Double {
        effectiveMode == .vsr ? Double(videoFrames) / VideoPreprocessor.defaultVideoFPS : audioDurationSec
    }

    public let audioDurationSec: Double
    public let audioFrames: Int
    public let videoFrames: Int
    public let encodeTimeSec: Double
    public let decodeTimeSec: Double
    public let totalTimeSec: Double
    public let rtf: Double
    public let peakMemoryBytes: Int
    public let gateTanhValues: [(layer: Int, attnGateTanh: Float, ffGateTanh: Float)]
    public let diagnostics: VisualPathDiagnostics?
    public let beamSize: Int
    public let noSpeechProb: Float
    public let avgLogProb: Float
    public var compressionRatio: Float { MWhisperFlamingoEngine.compressionRatio(of: text) }
}

public final class MWhisperFlamingoEngine {
    public let model: MWhisperFlamingoModel
    public let tokenizer: WhisperTokenizer
    public let loadReport: WeightLoadReport
    private let encoders: ANEEncoders
    let depthAdapters: [LipDepthSource: LipDepthAdapter]
    public var aneResEncoder: ANEResEncoder? { encoders.visual }
    public var aneAudioEncoder: ANEAudioEncoder? { encoders.audio }

    public convenience init(
        weightsURL: URL,
        config: WhisperFlamingoConfig? = nil,
        tokenizer: WhisperTokenizer? = nil
    ) throws {
        try self.init(weights: ModelWeights(weightsURL), config: config, tokenizer: tokenizer)
    }

    package init(
        weights: ModelWeights, live: Bool = false,
        config: WhisperFlamingoConfig? = nil, tokenizer: WhisperTokenizer? = nil
    ) throws {
        let loaded = try WeightLoader.loadModel(weights.load(), config: config)
        model = loaded.model
        self.tokenizer = try tokenizer ?? WhisperTokenizer()
        loadReport = loaded.report
        depthAdapters = LipDepthAdapter.loadAll(for: weights.url)
        encoders = ANEEncoders(for: weights.url, visualOnly: false, live: live)
    }

    public init(
        model: MWhisperFlamingoModel,
        tokenizer: WhisperTokenizer,
        loadReport: WeightLoadReport = WeightLoadReport(tensorCount: 0, totalParams: 0, dtypeCounts: [:]),
        aneResEncoder: ANEResEncoder? = nil,
        aneAudioEncoder: ANEAudioEncoder? = nil
    ) {
        self.model = model
        self.tokenizer = tokenizer
        self.loadReport = loadReport
        depthAdapters = [:]
        encoders = ANEEncoders(visual: aneResEncoder, audio: aneAudioEncoder)
    }

    public func decode(
        audioSamples16k: [Float],
        normalizedVideoFrames88x88: [[Float]]?,
        lipDepthMM: [Float?]? = nil,
        mediaPipeZ: [Float?]? = nil,
        options: DecodeOptions = DecodeOptions(),
        aneResCache: LiveANEResEncoderCache? = nil
    ) throws -> DecodeResult {
        guard options.mode != .vsr else { throw RecognitionError.requiresUSR }
        return try runDecode(
            audio: encodeAudio(audioSamples16k),
            options: options,
            depth: options.zeroVideo ? nil : LipDepthSignals(
                lipDepthMM: lipDepthMM, mediaPipeZ: mediaPipeZ, count: normalizedVideoFrames88x88?.count ?? 0
            ),
            rawFramesProvider: { targetFrames in
                guard let frames = normalizedVideoFrames88x88, !frames.isEmpty else { return nil }
                return Array(frames.prefix(targetFrames))
            },
            aneResCache: aneResCache,
            makeVideoTensor: { targetFrames in
                normalizedVideoFrames88x88.flatMap {
                    VideoPreprocessor.makeVideoTensor(fromNormalizedFrames88x88: $0, targetFrameCount: targetFrames)
                }
            }
        )
    }

    public func decode(
        audioURL: URL,
        videoURL: URL?,
        noiseURL: URL? = nil,
        snrDb: Float? = nil,
        options: DecodeOptions = DecodeOptions()
    ) throws -> DecodeResult {
        guard options.mode != .vsr else { throw RecognitionError.requiresUSR }
        var audio = try WavReader.loadMono16k(url: audioURL)
        if let noiseURL, let snrDb {
            let noise = try WavReader.loadMono16k(url: noiseURL)
            audio = AudioNoiseMixer.mix(signal: audio, noise: noise, snrDb: snrDb)
        }
        return try decode(audio: encodeAudio(audio), videoURL: videoURL, options: options)
    }

    func decode(
        audio: EncodedAudio,
        videoURL: URL? = nil,
        options: DecodeOptions,
        aneResCache: LiveANEResEncoderCache? = nil,
        onFirstLogits: ((MLXArray) -> Void)? = nil
    ) throws -> DecodeResult {
        try runDecode(audio: audio, options: options, aneResCache: aneResCache,
                      onFirstLogits: onFirstLogits)
        { targetFrames in
            try videoURL.flatMap { try VideoPreprocessor.loadVideoMP4(url: $0, targetFrameCount: targetFrames) }
        }
    }

    struct EncodedAudio {
        let features: MLXArray
        let sampleCount: Int
        let melFrames: Int
        let encodeTime: Double
    }

    func encodeAudio(_ samples: [Float]) -> EncodedAudio {
        let start = CFAbsoluteTimeGetCurrent()
        let mel = AudioPreprocessor.shared.logMelSpectrogram(audio: samples)
        let encoded = try? aneAudioEncoder?.encode(mel: mel, nAudioCtx: model.config.nAudioCtx)
        let audioFeatures = encoded?.asType(model.encoder.computeDType) ?? model.encodeAudio(mel)
        return EncodedAudio(
            features: audioFeatures, sampleCount: samples.count, melFrames: mel.dim(2),
            encodeTime: CFAbsoluteTimeGetCurrent() - start
        )
    }

    private func videoFrontend(
        frames: [[Float]]?, tensor: MLXArray? = nil, encoder: ANEResEncoder?,
        cache: LiveANEResEncoderCache? = nil, shouldCancel: (@Sendable () -> Bool)? = nil
    ) throws -> MLXArray? {
        if let encoder, let frames, !frames.isEmpty {
            return try encoder.encodeSequence(frames88x88: frames, cache: cache, shouldCancel: shouldCancel)
        }
        let input = tensor ?? frames.flatMap { VideoPreprocessor.makeVideoTensor(fromNormalizedFrames88x88: $0) }
        guard let video = input, video.dim(1) > 0 else { return nil }
        return try encoder?.encode(videoTensor: video, cache: cache, shouldCancel: shouldCancel)
            ?? model.encoder.extractVideoFeatures(video)
    }

    private func runDecode(
        audio: EncodedAudio,
        options: DecodeOptions,
        depth: LipDepthSignals? = nil,
        rawFramesProvider: ((_ targetFrames: Int) -> [[Float]]?)? = nil,
        aneResCache: LiveANEResEncoderCache? = nil,
        onFirstLogits: ((MLXArray) -> Void)? = nil,
        makeVideoTensor: (_ targetFrames: Int) throws -> MLXArray?
    ) throws -> DecodeResult {
        // Match AudioEncoder's 30 s nAudioCtx cap so >30 s offline clips never send excess video frames.
        let maxAudioSamples = model.config.nAudioCtx * 2 * AudioPreprocessor.hopLength
        let cappedAudioSamples = min(audio.sampleCount, maxAudioSamples)
        let targetVideoFrames = VideoPreprocessor.expectedVideoFrameCount(audioSampleCount: cappedAudioSamples)

        let aneResEncoder = aneResEncoder
        var rawFrames: [[Float]]?
        var videoTensor: MLXArray?
        if options.mode == .avsr {
            if options.zeroVideo {
                let nFrames = max(1, targetVideoFrames)
                if aneResEncoder != nil {
                    let blank = [Float](repeating: 0, count: VideoPreprocessor.cropPixels)
                    rawFrames = Array(repeating: blank, count: nFrames)
                }
                if aneResEncoder == nil || options.verifyVisualPath {
                    let side = VideoPreprocessor.cropSize
                    videoTensor = MLXArray.zeros([1, nFrames, side, side, 1])
                }
            } else {
                if aneResEncoder != nil {
                    rawFrames = rawFramesProvider?(targetVideoFrames)
                }
                if rawFrames == nil || options.verifyVisualPath {
                    videoTensor = try makeVideoTensor(targetVideoFrames)
                }
            }
        }

        let tStart = CFAbsoluteTimeGetCurrent() - audio.encodeTime
        let audioDuration = Double(audio.sampleCount) / Double(AudioPreprocessor.sampleRate)
        let audioFeatures = audio.features
        let frontend = try videoFrontend(
            frames: rawFrames, tensor: videoTensor, encoder: aneResEncoder,
            cache: aneResCache, shouldCancel: options.shouldCancel
        )
        let usedVideoFrames = frontend?.dim(1) ?? 0
        var visualFeatures = frontend.map { features in
            let adapted = depth.flatMap { depthAdapters[$0.source]?(features, depth: $0) }
            return model.encodeVideoFromResNet(adapted ?? features)
        }
        if options.visualGateScale != 1.0, let currentXv = visualFeatures {
            visualFeatures = currentXv * options.visualGateScale
        }
        eval([audioFeatures, visualFeatures].compactMap(\.self))
        let tEncode = CFAbsoluteTimeGetCurrent()

        if options.shouldCancel?() == true {
            throw CancellationError()
        }

        let prompt = try tokenizer.sotPrompt(
            language: options.language,
            task: "transcribe",
            withoutTimestamps: options.withoutTimestamps
        )
        var step0Logits: MLXArray?
        let decoded = try decodeTokens(
            audioFeatures: audioFeatures, visualFeatures: visualFeatures,
            promptInput: MLXArray(prompt.map(Int32.init), [1, prompt.count]), options: options
        ) { logits in
            onFirstLogits?(logits)
            if options.verifyVisualPath { step0Logits = logits }
        }
        let tDecode = CFAbsoluteTimeGetCurrent()

        let diagnostics = step0Logits.map {
            visualPathDiagnostics(
                xa: audioFeatures, xv: visualFeatures, videoTensor: videoTensor, prompt: prompt,
                step0Logits: $0, visualGateScale: options.visualGateScale
            )
        }

        let text = tokenizer.decode(decoded.tokens).trimmingCharacters(in: .whitespacesAndNewlines)
        let totalTime = tDecode - tStart
        let avgLogProb = decoded.tokens.isEmpty
            ? 0
            : Float(decoded.sumLogProb / Double(decoded.tokens.count))
        return DecodeResult(
            text: text,
            promptTokens: prompt,
            generatedTokens: decoded.tokens,
            language: options.language,
            requestedMode: options.mode,
            effectiveMode: usedVideoFrames == 0 ? .asr : .avsr,
            audioDurationSec: audioDuration,
            audioFrames: audio.melFrames,
            videoFrames: usedVideoFrames,
            encodeTimeSec: tEncode - tStart,
            decodeTimeSec: tDecode - tEncode,
            totalTimeSec: totalTime,
            rtf: audioDuration > 0 ? totalTime / audioDuration : 0,
            peakMemoryBytes: MLX.Memory.peakMemory,
            gateTanhValues: options.collectGates ? model.gateTanhValues() : [],
            diagnostics: diagnostics,
            beamSize: options.beamSize,
            noSpeechProb: decoded.noSpeechProb,
            avgLogProb: avgLogProb
        )
    }
}

extension MWhisperFlamingoEngine {
    private struct BeamHypothesis {
        let tokens: [Int]
        let sumLogProb: Double
        let cache: [DecoderBlockCache]
    }

    static func topTokens(
        logits: MLXArray, suppress: MLXArray, count: Int, noSpeech: Int?
    ) -> (tokens: [(id: Int, logProb: Double)], noSpeechProb: Float?) {
        let logProbs = logSoftmax(logits)
        // Score against the full vocabulary before suppressing invalid tokens.
        let silence = noSpeech.flatMap { $0 < logits.size ? logProbs[$0] : nil }
        logProbs[suppress] = MLXArray(-Float.infinity)
        let limit = min(count, logits.size)
        let indices = limit == 1
            ? argMax(logProbs).reshaped(1)
            : argPartition(-logProbs, kth: limit - 1)[0 ..< limit]
        let scores = logProbs[indices]
        eval([indices, scores, silence].compactMap(\.self))
        let tokens = zip(indices.asArray(UInt32.self), scores.asArray(Float.self))
            .filter(\.1.isFinite)
            .map { (id: Int($0.0), logProb: Double($0.1)) }
        return (tokens, silence.map { expf($0.item(Float.self)) })
    }

    private struct DecodedTokens {
        let tokens: [Int]
        let sumLogProb: Double
        let noSpeechProb: Float
    }

    private static func normalizedScore(_ tokens: [Int], sum: Double, penalty: Float) -> Double {
        sum / pow(Double(max(tokens.count, 1)), Double(max(0, penalty)))
    }

    private func decodeTokens(
        audioFeatures: MLXArray, visualFeatures: MLXArray?, promptInput: MLXArray, options: DecodeOptions,
        onFirstLogits: (MLXArray) -> Void
    ) throws -> DecodedTokens {
        let steps = max(0, min(options.maxNewTokens, model.config.nTextCtx - promptInput.dim(1)))
        let suppressed = tokenizer.suppressTokens(withoutTimestamps: options.withoutTimestamps)
        func indices(_ ids: [Int]) -> MLXArray {
            MLXArray(ids.filter { $0 < model.config.nVocab }.map(Int32.init))
        }
        let firstMask = indices(Array(Set(suppressed + tokenizer.encode(" ") + [tokenizer.eot])))
        let laterMask = indices(suppressed)
        var active = [BeamHypothesis(tokens: [], sumLogProb: 0, cache: model.decoder.emptyCache())]
        var completed: [(tokens: [Int], sumLogProb: Double, score: Double)] = []
        var noSpeechProb: Float = 0
        let penalty = options.lengthPenalty

        for step in 0 ..< steps {
            var candidates: [BeamHypothesis] = []
            for hypothesis in active {
                if options.shouldCancel?() == true { throw CancellationError() }
                var cache = hypothesis.cache
                let input = hypothesis.tokens.last.map { MLXArray([Int32($0)], [1, 1]) } ?? promptInput
                let logits = model.decode(tokens: input, xa: audioFeatures, xv: visualFeatures, cache: &cache)[
                    0, input.dim(1) - 1, 0...
                ]
                if step == 0 { onFirstLogits(logits) }
                let selected = Self.topTokens(
                    logits: logits, suppress: step == 0 ? firstMask : laterMask,
                    count: options.beamSize, noSpeech: step == 0 ? tokenizer.noSpeech : nil
                )
                if let silence = selected.noSpeechProb { noSpeechProb = silence }
                for (id, logProb) in selected.tokens {
                    let isEnd = id == tokenizer.eot
                    let tokens = isEnd ? hypothesis.tokens : hypothesis.tokens + [id]
                    let sum = hypothesis.sumLogProb + (isEnd && options.beamSize == 1 ? 0 : logProb)
                    if isEnd || Self.hasRepeated4Gram(tokens) {
                        completed.append((tokens, sum, Self.normalizedScore(tokens, sum: sum, penalty: penalty)))
                    } else {
                        candidates.append(BeamHypothesis(tokens: tokens, sumLogProb: sum, cache: cache))
                    }
                }
            }
            // Active hypotheses all have the same length at a given step.
            candidates.sort { $0.sumLogProb > $1.sumLogProb }
            active = Array(candidates.prefix(options.beamSize))
            guard let best = active.first else { break }
            if completed.count >= options.beamSize,
               let bestDone = completed.max(by: { $0.score < $1.score }),
               bestDone.score >= Self.normalizedScore(best.tokens, sum: best.sumLogProb, penalty: penalty)
            {
                break
            }
        }
        completed += active.map {
            ($0.tokens, $0.sumLogProb, Self.normalizedScore($0.tokens, sum: $0.sumLogProb, penalty: penalty))
        }
        let winner = completed.max(by: { $0.score < $1.score })
        return DecodedTokens(
            tokens: winner?.tokens ?? [], sumLogProb: winner?.sumLogProb ?? 0,
            noSpeechProb: noSpeechProb
        )
    }

    func zeroVideoLogits(xa: MLXArray, frames: Int, prompt: [Int], visualGateScale: Float = 1) -> MLXArray {
        let side = VideoPreprocessor.cropSize
        let features = model.encodeVideo(MLXArray.zeros([1, frames, side, side, 1]))
        let zeroXv = visualGateScale == 1 ? features : features * visualGateScale
        let tokens = MLXArray(prompt.map(Int32.init), [1, prompt.count])
        var cache = model.decoder.emptyCache()
        return model.decode(tokens: tokens, xa: xa, xv: zeroXv, cache: &cache)[0, prompt.count - 1, 0...]
    }

    private func visualPathDiagnostics(
        xa: MLXArray,
        xv: MLXArray?,
        videoTensor: MLXArray?,
        prompt: [Int],
        step0Logits: MLXArray,
        visualGateScale: Float
    ) -> VisualPathDiagnostics {
        var maxDiff: Float?
        var meanDiff: Float?
        if let videoTensor {
            let zeroLogits = zeroVideoLogits(
                xa: xa,
                frames: videoTensor.dim(1),
                prompt: prompt,
                visualGateScale: visualGateScale
            )
            let diff = abs(step0Logits - zeroLogits)
            maxDiff = diff.max().item(Float.self)
            meanDiff = diff.mean().item(Float.self)
        }

        return VisualPathDiagnostics(
            audioFeatures: TensorStats.compute(name: "audio_features(xa)", array: xa),
            videoInput: videoTensor.map { TensorStats.compute(name: "video_input(88x88)", array: $0) },
            visualFeatures: xv.map { TensorStats.compute(name: "visual_features(xv)", array: $0) },
            firstStepLogits: TensorStats.compute(name: "decoder_logits_step0", array: step0Logits),
            logitMaxAbsDiffVsZeroVideo: maxDiff,
            logitMeanAbsDiffVsZeroVideo: meanDiff
        )
    }

    private static func hasRepeated4Gram(_ tokens: [Int]) -> Bool {
        tokens.count >= 16 && tokens.suffix(16).dropLast(4).elementsEqual(tokens.suffix(12))
    }

    public static func compressionRatio(of text: String) -> Float {
        guard !text.isEmpty else { return 0 }
        let data = Data(text.utf8) as NSData
        guard let compressed = try? data.compressed(using: .zlib), compressed.length > 0 else { return 1 }
        return Float(data.length) / Float(compressed.length)
    }
}

extension MWhisperFlamingoEngine {
    func trainingExample(_ clip: LipDepthRecording, beamSize: Int) throws -> LipDepthExample {
        guard clip.mode == .avsr, let samples = clip.audio,
              VideoPreprocessor.expectedVideoFrameCount(audioSampleCount: samples.count) == clip.frames.count,
              let reference = clip.transcript?.trimmingCharacters(in: .whitespacesAndNewlines), !reference.isEmpty,
              let prompt = try? tokenizer.sotPrompt(language: clip.language)
        else {
            throw LipDepthTrainingError("Flamingo requires synchronized AVSR audio, video and a reviewed transcript.")
        }
        let options = DecodeOptions(language: clip.language, mode: .avsr, beamSize: beamSize)
        let tokens = tokenizer.encode(reference)
        guard !tokens.isEmpty, tokens.count <= min(options.maxNewTokens, model.config.nTextCtx - prompt.count) else {
            throw LipDepthTrainingError("The reviewed transcript must fit in one Whisper utterance.")
        }
        guard let features = try videoFrontend(frames: clip.frames, encoder: aneResEncoder) else {
            throw LipDepthTrainingError("The AVSR recording has no mouth frames.")
        }
        let audio = encodeAudio(samples).features
        let labels = LipDepthLabels(prompt: prompt, tokens: tokens, end: tokenizer.eot)
        eval(features, audio)
        return LipDepthExample(
            features: features,
            loss: { [model] adapted in
                let visual = model.encodeVideoFromResNet(adapted)
                var cache = model.decoder.emptyCache()
                return labels.loss(model.decode(tokens: labels.input, xa: audio, xv: visual, cache: &cache))
            },
            transcribe: { [self] adapted in
                let decoded = try decodeTokens(
                    audioFeatures: audio, visualFeatures: model.encodeVideoFromResNet(adapted),
                    promptInput: MLXArray(prompt, [1, prompt.count]), options: options
                ) { _ in }
                return tokenizer.decode(decoded.tokens).trimmingCharacters(in: .whitespacesAndNewlines)
            }
        )
    }
}
