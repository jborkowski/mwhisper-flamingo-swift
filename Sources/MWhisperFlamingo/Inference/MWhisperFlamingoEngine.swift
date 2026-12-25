import Compression
import Foundation
import MLX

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
        let values = array.asType(.float32).asArray(Float.self)
        let finiteValues = values.filter(\.isFinite)
        let sum = finiteValues.reduce(0.0) { $0 + Double($1) }
        let sumSq = finiteValues.reduce(0.0) { $0 + Double($1) * Double($1) }
        let n = Double(max(values.count, 1))
        let mean = sum / n
        let variance = max(0.0, sumSq / n - mean * mean)
        return TensorStats(
            name: name,
            shape: array.shape,
            dtype: String(describing: array.dtype),
            allFinite: finiteValues.count == values.count,
            mean: Float(mean),
            std: Float(variance.squareRoot()),
            minVal: finiteValues.min() ?? .greatestFiniteMagnitude,
            maxVal: finiteValues.max() ?? -.greatestFiniteMagnitude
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
    public let compressionRatio: Float
}

public final class MWhisperFlamingoEngine {
    public let model: MWhisperFlamingoModel
    public let tokenizer: WhisperTokenizer
    public let loadReport: WeightLoadReport
    public let aneResEncoder: ANEResEncoder?
    public let aneAudioEncoder: ANEAudioEncoder?

    public init(
        weightsURL: URL,
        config: WhisperFlamingoConfig? = nil,
        tokenizer: WhisperTokenizer? = nil
    ) throws {
        let loaded = try WeightLoader.loadModel(from: weightsURL, config: config)
        self.model = loaded.model
        self.tokenizer = try tokenizer ?? WhisperTokenizer()
        self.loadReport = loaded.report
        self.aneResEncoder = ANEResEncoder.loadOrCompile(for: weightsURL)
        self.aneAudioEncoder = ANEAudioEncoder.loadOrCompile(for: weightsURL)
    }

    public init(
        model: MWhisperFlamingoModel,
        tokenizer: WhisperTokenizer,
        loadReport: WeightLoadReport = WeightLoadReport(tensorCount: 0, totalParams: 0, dtypeCounts: [:], skippedKeys: []),
        aneResEncoder: ANEResEncoder? = nil,
        aneAudioEncoder: ANEAudioEncoder? = nil
    ) {
        self.model = model
        self.tokenizer = tokenizer
        self.loadReport = loadReport
        self.aneResEncoder = aneResEncoder
        self.aneAudioEncoder = aneAudioEncoder
    }

    public func decode(
        audioSamples16k: [Float],
        normalizedVideoFrames88x88: [[Float]]?,
        options: DecodeOptions = DecodeOptions(),
        aneResCache: LiveANEResEncoderCache? = nil
    ) throws -> DecodeResult {
        try runDecode(
            audioSamples16k: audioSamples16k,
            options: options,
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
        audioSamples16k: [Float],
        flatNormalizedVideo88x88: [Float]?,
        frameCount: Int,
        options: DecodeOptions = DecodeOptions()
    ) throws -> DecodeResult {
        try runDecode(audioSamples16k: audioSamples16k, options: options) { targetFrames in
            flatNormalizedVideo88x88.flatMap {
                VideoPreprocessor.makeVideoTensor(
                    fromFlatNormalized88x88: $0, frameCount: frameCount, targetFrameCount: targetFrames)
            }
        }
    }

    public func decode(
        audioSamples16k: [Float],
        grayscaleVideoFrames96x96: [[UInt8]]?,
        options: DecodeOptions = DecodeOptions()
    ) throws -> DecodeResult {
        try runDecode(audioSamples16k: audioSamples16k, options: options) { targetFrames in
            grayscaleVideoFrames96x96.flatMap {
                VideoPreprocessor.makeVideoTensor(fromGrayscale96x96Frames: $0, targetFrameCount: targetFrames)
            }
        }
    }

    public func decode(
        audioURL: URL,
        videoURL: URL?,
        noiseURL: URL? = nil,
        snrDb: Float? = nil,
        options: DecodeOptions = DecodeOptions()
    ) throws -> DecodeResult {
        var audio = try WavReader.loadMono16k(url: audioURL)
        if let noiseURL, let snrDb {
            let noise = try WavReader.loadMono16k(url: noiseURL)
            audio = AudioNoiseMixer.mix(signal: audio, noise: noise, snrDb: snrDb)
        }
        return try runDecode(audioSamples16k: audio, options: options) { targetFrames in
            try videoURL.flatMap { try VideoPreprocessor.loadVideoMP4(url: $0, targetFrameCount: targetFrames) }
        }
    }

    private func runDecode(
        audioSamples16k: [Float],
        options: DecodeOptions,
        rawFramesProvider: ((_ targetFrames: Int) -> [[Float]]?)? = nil,
        aneResCache: LiveANEResEncoderCache? = nil,
        makeVideoTensor: (_ targetFrames: Int) throws -> MLXArray?
    ) throws -> DecodeResult {
        guard options.mode != .vsr else { throw RecognitionError.requiresUSR }
        // Match AudioEncoder's 30 s nAudioCtx cap so >30 s offline clips never send excess video frames.
        let maxAudioSamples = model.config.nAudioCtx * 2 * AudioPreprocessor.hopLength
        let cappedAudioSamples = min(audioSamples16k.count, maxAudioSamples)
        let targetVideoFrames = VideoPreprocessor.expectedVideoFrameCount(audioSampleCount: cappedAudioSamples)

        var rawFrames: [[Float]]?
        var videoTensor: MLXArray?
        if options.mode == .avsr {
            if options.zeroVideo {
                let nFrames = max(1, targetVideoFrames)
                if aneResEncoder != nil {
                    rawFrames = Array(repeating: [Float](repeating: 0, count: VideoPreprocessor.cropPixels), count: nFrames)
                }
                if aneResEncoder == nil || options.verifyVisualPath {
                    videoTensor = MLXArray.zeros([1, nFrames, VideoPreprocessor.cropSize, VideoPreprocessor.cropSize, 1])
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

        let tStart = CFAbsoluteTimeGetCurrent()
        let mel = AudioPreprocessor.shared.logMelSpectrogram(audio: audioSamples16k)
        let audioDuration = Double(audioSamples16k.count) / Double(AudioPreprocessor.sampleRate)

        let xa: MLXArray
        if let aneAudio = aneAudioEncoder,
           let aneXa = try? aneAudio.encode(mel: mel, nAudioCtx: model.config.nAudioCtx) {
            xa = aneXa.asType(model.encoder.computeDType)
        } else {
            xa = model.encodeAudio(mel)
        }

        var xv: MLXArray?
        let usedVideoFrames: Int
        if let aneRes = aneResEncoder, let frames = rawFrames ?? videoTensor.map(ANEResEncoder.extractFrames(from:)), !frames.isEmpty {
            let resnetFeatures = try aneRes.encodeSequence(
                frames88x88: frames,
                cache: aneResCache,
                shouldCancel: options.shouldCancel
            )
            xv = model.encodeVideoFromResNet(resnetFeatures)
            usedVideoFrames = frames.count
        } else if let videoTensor {
            xv = model.encodeVideo(videoTensor)
            usedVideoFrames = videoTensor.dim(1)
        } else {
            usedVideoFrames = 0
        }
        if options.visualGateScale != 1.0, let currentXv = xv {
            xv = currentXv * options.visualGateScale
        }
        eval([xa, xv].compactMap { $0 })
        let tEncode = CFAbsoluteTimeGetCurrent()

        if options.shouldCancel?() == true {
            throw CancellationError()
        }

        let prompt = try tokenizer.sotPrompt(
            language: options.language,
            task: "transcribe",
            withoutTimestamps: options.withoutTimestamps
        )
        let promptInput = MLXArray(prompt.map { Int32($0) }, [1, prompt.count])
        let suppressed = tokenizer.suppressTokens(withoutTimestamps: options.withoutTimestamps)
        let blankSuppressed = Array(Set(tokenizer.encode(" ") + [tokenizer.eot]))
        let maxSteps = max(0, min(options.maxNewTokens, model.config.nTextCtx - prompt.count))

        let decoded: (tokens: [Int], sumLogProb: Double, noSpeechProb: Float, step0Logits: MLXArray?)
        if options.beamSize > 1 {
            decoded = try decodeBeam(
                xa: xa, xv: xv, promptInput: promptInput,
                suppressed: suppressed, blankSuppressed: blankSuppressed,
                maxSteps: maxSteps, beamSize: options.beamSize,
                lengthPenalty: options.lengthPenalty,
                captureStep0Logits: options.verifyVisualPath,
                shouldCancel: options.shouldCancel
            )
        } else {
            decoded = try decodeGreedy(
                xa: xa, xv: xv, promptInput: promptInput,
                suppressed: suppressed, blankSuppressed: blankSuppressed,
                maxSteps: maxSteps,
                captureStep0Logits: options.verifyVisualPath,
                shouldCancel: options.shouldCancel
            )
        }

        let tDecode = CFAbsoluteTimeGetCurrent()

        let diagnostics = decoded.step0Logits.map {
            visualPathDiagnostics(
                xa: xa, xv: xv, videoTensor: videoTensor, promptInput: promptInput,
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
            audioFrames: mel.dim(2),
            videoFrames: usedVideoFrames,
            encodeTimeSec: tEncode - tStart,
            decodeTimeSec: tDecode - tEncode,
            totalTimeSec: totalTime,
            rtf: audioDuration > 0 ? totalTime / audioDuration : 0,
            peakMemoryBytes: MLX.Memory.peakMemory,
            gateTanhValues: model.gateTanhValues(),
            diagnostics: diagnostics,
            beamSize: options.beamSize,
            noSpeechProb: decoded.noSpeechProb,
            avgLogProb: avgLogProb,
            compressionRatio: Self.compressionRatio(of: text)
        )
    }

    private func decodeGreedy(
        xa: MLXArray,
        xv: MLXArray?,
        promptInput: MLXArray,
        suppressed: [Int],
        blankSuppressed: [Int],
        maxSteps: Int,
        captureStep0Logits: Bool,
        shouldCancel: (@Sendable () -> Bool)?
    ) throws -> (tokens: [Int], sumLogProb: Double, noSpeechProb: Float, step0Logits: MLXArray?) {
        var cache = model.decoder.emptyCache()
        var generated: [Int] = []
        var nextInput = promptInput
        var step0Logits: MLXArray?
        var noSpeechProb: Float = 0
        var sumLogProb: Double = 0

        for step in 0..<maxSteps {
            if shouldCancel?() == true { throw CancellationError() }
            let logits = model.decode(tokens: nextInput, xa: xa, xv: xv, cache: &cache)
            let lastLogits = logits[0, logits.dim(1) - 1, 0...]
            eval(lastLogits)

            let rawVals = lastLogits.asArray(Float.self)
            let logProbs = Self.logSoftmax(rawVals)
            if step == 0 {
                if captureStep0Logits { step0Logits = lastLogits }
                if tokenizer.noSpeech < logProbs.count {
                    noSpeechProb = expf(logProbs[tokenizer.noSpeech])
                }
            }

            var masked = logProbs
            for idx in suppressed where idx < masked.count { masked[idx] = -.infinity }
            if step == 0 {
                for idx in blankSuppressed where idx < masked.count { masked[idx] = -.infinity }
            }

            let bestIdx = masked.indices.max { masked[$0] < masked[$1] } ?? tokenizer.eot
            if bestIdx == tokenizer.eot { break }
            sumLogProb += Double(masked[bestIdx])
            generated.append(bestIdx)
            if Self.hasRepeated4Gram(generated) { break }
            nextInput = MLXArray([Int32(bestIdx)], [1, 1])
        }

        return (generated, sumLogProb, noSpeechProb, step0Logits)
    }

    private struct BeamHypothesis {
        var tokens: [Int]
        var sumLogProb: Double
        var cache: [DecoderBlockCache]
    }

    private func decodeBeam(
        xa: MLXArray,
        xv: MLXArray?,
        promptInput: MLXArray,
        suppressed: [Int],
        blankSuppressed: [Int],
        maxSteps: Int,
        beamSize: Int,
        lengthPenalty: Float,
        captureStep0Logits: Bool,
        shouldCancel: (@Sendable () -> Bool)?
    ) throws -> (tokens: [Int], sumLogProb: Double, noSpeechProb: Float, step0Logits: MLXArray?) {
        guard maxSteps > 0 else { return ([], 0, 0, nil) }
        if shouldCancel?() == true { throw CancellationError() }

        var rootCache = model.decoder.emptyCache()
        let firstLogits = model.decode(tokens: promptInput, xa: xa, xv: xv, cache: &rootCache)[
            0, promptInput.dim(1) - 1, 0...]
        eval(firstLogits)

        let raw0 = firstLogits.asArray(Float.self)
        let logProbs0 = Self.logSoftmax(raw0)
        let noSpeechProb = tokenizer.noSpeech < logProbs0.count ? expf(logProbs0[tokenizer.noSpeech]) : 0
        var masked0 = logProbs0
        for idx in suppressed where idx < masked0.count { masked0[idx] = -.infinity }
        for idx in blankSuppressed where idx < masked0.count { masked0[idx] = -.infinity }

        var active: [BeamHypothesis] = Self.topKIndices(masked0, k: beamSize).map { idx in
            BeamHypothesis(tokens: [idx], sumLogProb: Double(masked0[idx]), cache: rootCache)
        }
        var completed: [(tokens: [Int], sumLogProb: Double, score: Double)] = []
        let lp = Double(max(0, lengthPenalty))

        func normalizedScore(_ sumLP: Double, count: Int) -> Double {
            sumLP / pow(Double(max(count, 1)), lp)
        }

        for _ in 1..<maxSteps {
            if active.isEmpty { break }
            if shouldCancel?() == true { throw CancellationError() }

            var candidates: [BeamHypothesis] = []
            for hyp in active {
                if shouldCancel?() == true { throw CancellationError() }
                guard let lastTok = hyp.tokens.last else { continue }
                var nextCache = hyp.cache
                let logits = model.decode(tokens: MLXArray([Int32(lastTok)], [1, 1]), xa: xa, xv: xv, cache: &nextCache)[0, 0, 0...]
                eval(logits)

                var logProbs = Self.logSoftmax(logits.asArray(Float.self))
                for idx in suppressed where idx < logProbs.count { logProbs[idx] = -.infinity }

                for idx in Self.topKIndices(logProbs, k: beamSize) {
                    let scoreLP = hyp.sumLogProb + Double(logProbs[idx])
                    if idx == tokenizer.eot {
                        completed.append((hyp.tokens, scoreLP, normalizedScore(scoreLP, count: hyp.tokens.count)))
                    } else {
                        var nextTokens = hyp.tokens
                        nextTokens.append(idx)
                        if Self.hasRepeated4Gram(nextTokens) {
                            completed.append((nextTokens, scoreLP, normalizedScore(scoreLP, count: nextTokens.count)))
                        } else {
                            candidates.append(BeamHypothesis(tokens: nextTokens, sumLogProb: scoreLP, cache: nextCache))
                        }
                    }
                }
            }

            candidates.sort {
                normalizedScore($0.sumLogProb, count: $0.tokens.count) > normalizedScore($1.sumLogProb, count: $1.tokens.count)
            }
            active = Array(candidates.prefix(beamSize))

            if completed.count >= beamSize,
               let bestActive = active.first,
               let bestDone = completed.max(by: { $0.score < $1.score }),
               bestDone.score >= normalizedScore(bestActive.sumLogProb, count: bestActive.tokens.count) {
                break
            }
        }

        for hyp in active {
            completed.append((hyp.tokens, hyp.sumLogProb, normalizedScore(hyp.sumLogProb, count: hyp.tokens.count)))
        }
        guard let winner = completed.max(by: { $0.score < $1.score }) else {
            return ([], 0, noSpeechProb, captureStep0Logits ? firstLogits : nil)
        }
        return (winner.tokens, winner.sumLogProb, noSpeechProb, captureStep0Logits ? firstLogits : nil)
    }

    private func visualPathDiagnostics(
        xa: MLXArray,
        xv: MLXArray?,
        videoTensor: MLXArray?,
        promptInput: MLXArray,
        step0Logits: MLXArray,
        visualGateScale: Float
    ) -> VisualPathDiagnostics {
        var maxDiff: Float?
        var meanDiff: Float?
        if let videoTensor {
            var zeroXv = model.encodeVideo(MLXArray.zeros(like: videoTensor))
            if visualGateScale != 1.0 { zeroXv = zeroXv * visualGateScale }
            var zeroCache = model.decoder.emptyCache()
            let zeroLogits = model.decode(tokens: promptInput, xa: xa, xv: zeroXv, cache: &zeroCache)[
                0, promptInput.dim(1) - 1, 0...]
            eval(zeroXv, zeroLogits)

            let realVals = step0Logits.asArray(Float.self)
            let diffs = zip(realVals, zeroLogits.asArray(Float.self)).map { abs($0 - $1) }
            maxDiff = diffs.max() ?? 0
            meanDiff = Float(diffs.reduce(0.0) { $0 + Double($1) } / Double(max(realVals.count, 1)))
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

    private static func logSoftmax(_ values: [Float]) -> [Float] {
        guard let maxVal = values.max(), maxVal.isFinite else { return values }
        var sumExp = 0.0
        for v in values {
            sumExp += exp(Double(v - maxVal))
        }
        let logZ = maxVal + Float(log(max(sumExp, 1e-30)))
        return values.map { $0 - logZ }
    }

    private static func topKIndices(_ values: [Float], k: Int) -> [Int] {
        guard k > 0, !values.isEmpty else { return [] }
        var best: [(idx: Int, val: Float)] = []
        best.reserveCapacity(k + 1)
        for (i, v) in values.enumerated() where v.isFinite {
            if best.count == k && v <= best[k - 1].val { continue }
            var insertAt = best.count
            while insertAt > 0 && v > best[insertAt - 1].val { insertAt -= 1 }
            best.insert((i, v), at: insertAt)
            if best.count > k { best.removeLast() }
        }
        return best.map(\.idx)
    }

    private static func hasRepeated4Gram(_ tokens: [Int]) -> Bool {
        let n = tokens.count
        guard n >= 16 else { return false }
        let start = n - 4
        for rep in 1...3 {
            let prev = start - rep * 4
            for j in 0..<4 where tokens[start + j] != tokens[prev + j] {
                return false
            }
        }
        return true
    }

    public static func compressionRatio(of text: String) -> Float {
        let utf8 = Array(text.utf8)
        guard !utf8.isEmpty else { return 0 }
        let dstCapacity = max(64, utf8.count + 64)
        var dst = [UInt8](repeating: 0, count: dstCapacity)
        let compressed = utf8.withUnsafeBufferPointer { src in
            dst.withUnsafeMutableBufferPointer { out in
                compression_encode_buffer(
                    out.baseAddress!, dstCapacity,
                    src.baseAddress!, utf8.count,
                    nil,
                    COMPRESSION_ZLIB
                )
            }
        }
        guard compressed > 0 else { return 1.0 }
        return Float(utf8.count) / Float(compressed)
    }
}
