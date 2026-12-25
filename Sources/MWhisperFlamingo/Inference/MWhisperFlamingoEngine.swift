import Foundation
import MLX

public enum DecodeMode: String, Sendable {
    case asr
    case avsr
}

public struct DecodeOptions: Sendable {
    public let language: String
    public let mode: DecodeMode
    public let maxNewTokens: Int
    public let withoutTimestamps: Bool
    public let verifyVisualPath: Bool

    public init(
        language: String = "en",
        mode: DecodeMode = .avsr,
        maxNewTokens: Int = 224,
        withoutTimestamps: Bool = true,
        verifyVisualPath: Bool = false
    ) {
        self.language = language
        self.mode = mode
        self.maxNewTokens = maxNewTokens
        self.withoutTimestamps = withoutTimestamps
        self.verifyVisualPath = verifyVisualPath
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
}

public final class MWhisperFlamingoEngine {
    public let model: MWhisperFlamingoModel
    public let tokenizer: WhisperTokenizer
    public let loadReport: WeightLoadReport

    public init(
        weightsURL: URL,
        config: WhisperFlamingoConfig? = nil,
        tokenizer: WhisperTokenizer? = nil
    ) throws {
        let loaded = try WeightLoader.loadModel(from: weightsURL, config: config)
        self.model = loaded.model
        self.tokenizer = try tokenizer ?? WhisperTokenizer()
        self.loadReport = loaded.report
    }

    public func decode(
        audioSamples16k: [Float],
        normalizedVideoFrames88x88: [[Float]]?,
        options: DecodeOptions = DecodeOptions()
    ) throws -> DecodeResult {
        try runDecode(audioSamples16k: audioSamples16k, options: options) { targetFrames in
            normalizedVideoFrames88x88.flatMap {
                VideoPreprocessor.makeVideoTensor(fromNormalizedFrames88x88: $0, targetFrameCount: targetFrames)
            }
        }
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
        makeVideoTensor: (_ targetFrames: Int) throws -> MLXArray?
    ) throws -> DecodeResult {
        let videoTensor = options.mode == .avsr
            ? try makeVideoTensor(VideoPreprocessor.expectedVideoFrameCount(audioSampleCount: audioSamples16k.count))
            : nil

        let tStart = CFAbsoluteTimeGetCurrent()
        let mel = AudioPreprocessor.shared.logMelSpectrogram(audio: audioSamples16k)
        let audioDuration = Double(audioSamples16k.count) / Double(AudioPreprocessor.sampleRate)

        let xa = model.encodeAudio(mel)
        let xv = videoTensor.map { model.encodeVideo($0) }
        eval([xa, xv].compactMap { $0 })
        let tEncode = CFAbsoluteTimeGetCurrent()

        let prompt = try tokenizer.sotPrompt(
            language: options.language,
            task: "transcribe",
            withoutTimestamps: options.withoutTimestamps
        )
        let promptInput = MLXArray(prompt.map { Int32($0) }, [1, prompt.count])
        let suppressed = tokenizer.suppressTokens(withoutTimestamps: options.withoutTimestamps)
        let blankSuppressed = Array(Set(tokenizer.encode(" ") + [tokenizer.eot]))

        let maxSteps = min(options.maxNewTokens, model.config.nTextCtx - prompt.count)
        var cache = model.decoder.emptyCache()
        var generated: [Int] = []
        var nextInput = promptInput
        var firstStepLogits: MLXArray?

        for step in 0..<max(0, maxSteps) {
            let logits = model.decode(tokens: nextInput, xa: xa, xv: xv, cache: &cache)
            let lastLogits = logits[0, logits.dim(1) - 1, 0...]
            eval(lastLogits)

            if step == 0 && options.verifyVisualPath {
                firstStepLogits = lastLogits
            }

            var scores = lastLogits.asArray(Float.self)
            for idx in suppressed where idx < scores.count {
                scores[idx] = -.infinity
            }
            if step == 0 {
                for idx in blankSuppressed where idx < scores.count {
                    scores[idx] = -.infinity
                }
            }

            let bestIdx = scores.indices.max { scores[$0] < scores[$1] } ?? 0
            if bestIdx == tokenizer.eot {
                break
            }
            generated.append(bestIdx)
            nextInput = MLXArray([Int32(bestIdx)], [1, 1])
        }

        let tDecode = CFAbsoluteTimeGetCurrent()

        let diagnostics = firstStepLogits.map {
            visualPathDiagnostics(
                xa: xa, xv: xv, videoTensor: videoTensor, promptInput: promptInput, step0Logits: $0)
        }

        let totalTime = tDecode - tStart
        return DecodeResult(
            text: tokenizer.decode(generated).trimmingCharacters(in: .whitespacesAndNewlines),
            promptTokens: prompt,
            generatedTokens: generated,
            language: options.language,
            requestedMode: options.mode,
            effectiveMode: videoTensor == nil ? .asr : .avsr,
            audioDurationSec: audioDuration,
            audioFrames: mel.dim(2),
            videoFrames: videoTensor?.dim(1) ?? 0,
            encodeTimeSec: tEncode - tStart,
            decodeTimeSec: tDecode - tEncode,
            totalTimeSec: totalTime,
            rtf: audioDuration > 0 ? totalTime / audioDuration : 0,
            peakMemoryBytes: MLX.Memory.peakMemory,
            gateTanhValues: model.gateTanhValues(),
            diagnostics: diagnostics
        )
    }

    private func visualPathDiagnostics(
        xa: MLXArray,
        xv: MLXArray?,
        videoTensor: MLXArray?,
        promptInput: MLXArray,
        step0Logits: MLXArray
    ) -> VisualPathDiagnostics {
        var maxDiff: Float?
        var meanDiff: Float?
        if let videoTensor {
            let zeroXv = model.encodeVideo(MLXArray.zeros(like: videoTensor))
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
}
