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
        let f = array.asType(.float32)
        let values = f.asArray(Float.self)
        var finite = true
        var sum = 0.0
        var sumSq = 0.0
        var minV: Float = .greatestFiniteMagnitude
        var maxV: Float = -.greatestFiniteMagnitude
        for v in values {
            if !v.isFinite {
                finite = false
                continue
            }
            let d = Double(v)
            sum += d
            sumSq += d * d
            if v < minV { minV = v }
            if v > maxV { maxV = v }
        }
        let n = Double(max(values.count, 1))
        let mean = sum / n
        let variance = max(0.0, sumSq / n - mean * mean)
        return TensorStats(
            name: name,
            shape: array.shape,
            dtype: String(describing: array.dtype),
            allFinite: finite,
            mean: Float(mean),
            std: Float(variance.squareRoot()),
            minVal: minV,
            maxVal: maxV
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
        let targetFrames = VideoPreprocessor.expectedVideoFrameCount(audioSampleCount: audioSamples16k.count)
        let videoTensor: MLXArray? = (options.mode == .avsr && normalizedVideoFrames88x88 != nil)
            ? VideoPreprocessor.makeVideoTensor(fromNormalizedFrames88x88: normalizedVideoFrames88x88!, targetFrameCount: targetFrames)
            : nil
        return try runDecode(audioSamples16k: audioSamples16k, videoTensor: videoTensor, options: options)
    }

    public func decode(
        audioSamples16k: [Float],
        flatNormalizedVideo88x88: [Float]?,
        frameCount: Int,
        options: DecodeOptions = DecodeOptions()
    ) throws -> DecodeResult {
        let targetFrames = VideoPreprocessor.expectedVideoFrameCount(audioSampleCount: audioSamples16k.count)
        let videoTensor: MLXArray? = (options.mode == .avsr && flatNormalizedVideo88x88 != nil)
            ? VideoPreprocessor.makeVideoTensor(fromFlatNormalized88x88: flatNormalizedVideo88x88!, frameCount: frameCount, targetFrameCount: targetFrames)
            : nil
        return try runDecode(audioSamples16k: audioSamples16k, videoTensor: videoTensor, options: options)
    }

    public func decode(
        audioSamples16k: [Float],
        grayscaleVideoFrames96x96: [[UInt8]]?,
        options: DecodeOptions = DecodeOptions()
    ) throws -> DecodeResult {
        let targetFrames = VideoPreprocessor.expectedVideoFrameCount(audioSampleCount: audioSamples16k.count)
        let videoTensor: MLXArray? = (options.mode == .avsr && grayscaleVideoFrames96x96 != nil)
            ? VideoPreprocessor.makeVideoTensor(fromGrayscale96x96Frames: grayscaleVideoFrames96x96!, targetFrameCount: targetFrames)
            : nil
        return try runDecode(audioSamples16k: audioSamples16k, videoTensor: videoTensor, options: options)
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
        let targetFrames = VideoPreprocessor.expectedVideoFrameCount(audioSampleCount: audio.count)
        let videoTensor: MLXArray?
        if options.mode == .avsr, let videoURL {
            videoTensor = try VideoPreprocessor.loadVideoMP4(url: videoURL, targetFrameCount: targetFrames)
        } else {
            videoTensor = nil
        }
        return try runDecode(audioSamples16k: audio, videoTensor: videoTensor, options: options)
    }

    private func runDecode(
        audioSamples16k: [Float],
        videoTensor: MLXArray?,
        options: DecodeOptions
    ) throws -> DecodeResult {
        let tStart = CFAbsoluteTimeGetCurrent()
        let mel = AudioPreprocessor.shared.logMelSpectrogram(audio: audioSamples16k)
        let audioFrames = mel.dim(2)
        let audioDuration = Double(audioSamples16k.count) / Double(AudioPreprocessor.sampleRate)

        let effectiveMode: DecodeMode = (options.mode == .avsr && videoTensor != nil) ? .avsr : .asr
        let videoFrames = videoTensor?.dim(1) ?? 0

        let xa = model.encodeAudio(mel)
        let xv: MLXArray? = (effectiveMode == .avsr) ? videoTensor.map { model.encodeVideo($0) } : nil
        if let xv {
            eval(xa, xv)
        } else {
            eval(xa)
        }
        let tEncode = CFAbsoluteTimeGetCurrent()

        let prompt = try tokenizer.sotPrompt(
            language: options.language,
            task: "transcribe",
            withoutTimestamps: options.withoutTimestamps
        )
        let suppressed = tokenizer.suppressTokens(withoutTimestamps: options.withoutTimestamps)
        let blankSuppressed = Array(Set(tokenizer.encode(" ") + [tokenizer.eot]))

        let maxSteps = min(options.maxNewTokens, model.config.nTextCtx - prompt.count)
        var cache = model.decoder.emptyCache()
        var generated: [Int] = []
        var nextInput = MLXArray(prompt.map { Int32($0) }, [1, prompt.count])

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

            var bestIdx = 0
            var bestVal: Float = -.greatestFiniteMagnitude
            for i in 0..<scores.count {
                if scores[i] > bestVal {
                    bestVal = scores[i]
                    bestIdx = i
                }
            }

            if bestIdx == tokenizer.eot {
                break
            }
            generated.append(bestIdx)
            nextInput = MLXArray([Int32(bestIdx)], [1, 1])
        }

        let tDecode = CFAbsoluteTimeGetCurrent()

        var diagnostics: VisualPathDiagnostics?
        if options.verifyVisualPath, let step0Logits = firstStepLogits {
            let xaStats = TensorStats.compute(name: "audio_features(xa)", array: xa)
            let videoStats = videoTensor.map { TensorStats.compute(name: "video_input(88x88)", array: $0) }
            let xvStats = xv.map { TensorStats.compute(name: "visual_features(xv)", array: $0) }
            let logitStats = TensorStats.compute(name: "decoder_logits_step0", array: step0Logits)

            var maxDiff: Float?
            var meanDiff: Float?
            if let videoTensor {
                let zeroVideo = MLXArray.zeros(like: videoTensor)
                let zeroXv = model.encodeVideo(zeroVideo)
                var zeroCache = model.decoder.emptyCache()
                let promptArr = MLXArray(prompt.map { Int32($0) }, [1, prompt.count])
                let zeroLogits = model.decode(tokens: promptArr, xa: xa, xv: zeroXv, cache: &zeroCache)[0, prompt.count - 1, 0...]
                eval(zeroXv, zeroLogits)

                let realVals = step0Logits.asArray(Float.self)
                let zeroVals = zeroLogits.asArray(Float.self)
                var mDiff: Float = 0
                var sumDiff = 0.0
                for i in 0..<min(realVals.count, zeroVals.count) {
                    let d = abs(realVals[i] - zeroVals[i])
                    if d > mDiff { mDiff = d }
                    sumDiff += Double(d)
                }
                maxDiff = mDiff
                meanDiff = Float(sumDiff / Double(max(realVals.count, 1)))
            }

            diagnostics = VisualPathDiagnostics(
                audioFeatures: xaStats,
                videoInput: videoStats,
                visualFeatures: xvStats,
                firstStepLogits: logitStats,
                logitMaxAbsDiffVsZeroVideo: maxDiff,
                logitMeanAbsDiffVsZeroVideo: meanDiff
            )
        }

        let encodeTime = tEncode - tStart
        let decodeTime = tDecode - tEncode
        let totalTime = tDecode - tStart
        let rtf = audioDuration > 0 ? totalTime / audioDuration : 0

        let text = tokenizer.decode(generated).trimmingCharacters(in: .whitespacesAndNewlines)
        return DecodeResult(
            text: text,
            promptTokens: prompt,
            generatedTokens: generated,
            language: options.language,
            requestedMode: options.mode,
            effectiveMode: effectiveMode,
            audioDurationSec: audioDuration,
            audioFrames: audioFrames,
            videoFrames: videoFrames,
            encodeTimeSec: encodeTime,
            decodeTimeSec: decodeTime,
            totalTimeSec: totalTime,
            rtf: rtf,
            peakMemoryBytes: MLX.Memory.peakMemory,
            gateTanhValues: model.gateTanhValues(),
            diagnostics: diagnostics
        )
    }
}
