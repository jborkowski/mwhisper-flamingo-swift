import Foundation
import MLX
import MLXNN
import MLXOptimizers

struct LipDepthTrainingError: LocalizedError {
    let errorDescription: String?
    init(_ reason: String) { errorDescription = reason }
}

struct LipDepthLabels {
    let input: MLXArray
    private let targets: MLXArray
    private let positions: Range<Int>

    init(prompt: [Int], tokens: [Int], end: Int) {
        let count = prompt.count + tokens.count
        // MLX 0.33 Metal attention needs at least nine queries for gradients.
        // Right padding is invisible to earlier causal predictions and excluded from loss.
        let padding = Array(repeating: end, count: max(0, 9 - count))
        input = MLXArray((prompt + tokens + padding).map(Int32.init)).reshaped(1, -1)
        targets = MLXArray((tokens + [end]).map(Int32.init))
        positions = (prompt.count - 1) ..< count
    }

    func loss(_ logits: MLXArray) -> MLXArray {
        crossEntropy(logits: logits[0, positions, 0...].asType(.float32), targets: targets, reduction: .mean)
    }
}

struct LipDepthExample {
    let features: MLXArray
    let loss: (MLXArray) -> MLXArray
    let transcribe: (MLXArray) throws -> String
}

package extension LipDepthRecording {
    var promptWords: [String] {
        WhisperTextNormalizer.normalize((transcript ?? "").replacingOccurrences(of: "’", with: "'"))
    }

    static func heldOutPrompts(_ clips: [LipDepthRecording]) -> Set<[String]> {
        let prompts = Set(clips.map(\.promptWords)).sorted { $0.lexicographicallyPrecedes($1) }
        return Set(prompts.suffix((prompts.count + 3) / 4))
    }

    var qualityIssue: String? {
        guard frames.count >= 25, USR2Engine.hasChangingFrames(frames) else {
            return "Record at least one second of moving video."
        }
        guard depthMM.count(where: { $0 != nil }) * 5 >= frames.count * 4 else {
            return "Less than 80% valid lip depth. Keep your face in view."
        }
        if let headPose, headPose.count(where: { $0 != nil }) * 5 < frames.count * 4 {
            return "Head pose was lost. Look straight at the camera."
        }
        if mode == .avsr, audio?.contains(where: { abs($0) >= 0.002 }) != true {
            return "Nearly silent audio. Check the microphone."
        }
        return nil
    }
}

package struct LipDepthTrial: Sendable {
    package struct Comparison: Sendable {
        package let reference: String
        package let baseline: String
        package let adapted: String
    }

    package let trainingCount: Int
    package let comparisons: [Comparison]
    package let loss: [Float]
    package let destination: URL
    package let weights: Data

    package func wer(_ path: KeyPath<Comparison, String>) -> Double {
        let scores = comparisons.map { WERCalculator.compute(reference: $0.reference, hypothesis: $0[keyPath: path]) }
        return Double(scores.reduce(0) { $0 + $1.totalErrors }) / Double(scores.reduce(0) { $0 + $1.referenceWords })
    }
}

struct LipDepthTraining {
    let engine: LiveRecognizer
    let modelURL: URL
    let progress: @Sendable (String) -> Void
    let cancelled: @Sendable () -> Bool

    private struct Sample {
        let example: LipDepthExample
        let reference: String
        let depth: [Float?]
    }

    private func check(_ message: String) throws {
        if cancelled() { throw CancellationError() }
        progress(message)
    }

    private func prepare(_ clip: LipDepthRecording) throws -> Sample {
        if let issue = clip.qualityIssue { throw LipDepthTrainingError(issue) }
        guard clip.mode == (engine.visualOnly ? .vsr : .avsr), clip.language == "en",
              let reference = clip.transcript, !WhisperTextNormalizer.normalize(reference).isEmpty
        else {
            throw LipDepthTrainingError("Choose labeled English \(engine.visualOnly ? "VSR" : "AVSR") recordings.")
        }
        let example: LipDepthExample
        switch engine {
        case let .usr2(model): example = try model.trainingExample(clip)
        case let .flamingo(model): example = try model.trainingExample(clip)
        case .none: throw RecognitionError.noVideo
        }
        guard example.features.shape == [1, clip.depthMM.count, 512] else {
            throw LipDepthTrainingError("Video features and depth have different lengths.")
        }
        return Sample(example: example, reference: reference, depth: clip.depthMM)
    }

    func run(_ clips: [LipDepthRecording]) throws -> LipDepthTrial {
        guard Set(clips.map(\.promptWords)).count >= 3 else {
            throw LipDepthTrainingError("Choose at least three different spoken lines. Repeated lines stay together.")
        }
        let heldOut = LipDepthRecording.heldOutPrompts(clips)
        let trainingClips = clips.filter { !heldOut.contains($0.promptWords) }
        let evaluationClips = clips.filter { heldOut.contains($0.promptWords) }
        let training = try trainingClips.enumerated().map { index, clip in
            try check("Preparing clip \(index + 1) of \(trainingClips.count)")
            return try prepare(clip)
        }
        let adapter = withRandomState(MLXRandom.RandomState(seed: 0)) { LipDepthAdapter() }
        let loss = try fit(adapter, on: training)
        let weights = try adapter.serialized(for: modelURL)
        let comparisons = try evaluationClips.enumerated().map { index, clip in
            try check("Evaluating held-out clip \(index + 1) of \(evaluationClips.count)")
            let sample = try prepare(clip)
            let example = sample.example
            let baseline = try example.transcribe(example.features)
            try check("Evaluating adapter on clip \(index + 1) of \(evaluationClips.count)")
            let adapted = try example.transcribe(adapter(example.features, depthMM: sample.depth))
            return LipDepthTrial.Comparison(reference: sample.reference, baseline: baseline, adapted: adapted)
        }
        return LipDepthTrial(
            trainingCount: training.count, comparisons: comparisons, loss: loss,
            destination: LipDepthAdapter.url(for: modelURL), weights: weights
        )
    }

    private func fit(_ adapter: LipDepthAdapter, on samples: [Sample]) throws -> [Float] {
        let optimizer = Adam(learningRate: 0.001, biasCorrection: true)
        let gradient = valueAndGrad(model: adapter) { (adapter: LipDepthAdapter, sample: Sample) in
            [sample.example.loss(adapter(sample.example.features, depthMM: sample.depth))]
        }
        return try (1 ... 3).map { epoch in
            var total: Float = 0
            for (index, sample) in samples.enumerated() {
                try check("Training locally · pass \(epoch) of 3 · clip \(index + 1) of \(samples.count)")
                let (loss, gradients) = gradient(adapter, sample)
                let (clipped, norm) = clipGradNorm(gradients: gradients, maxNorm: 1)
                optimizer.update(model: adapter, gradients: clipped)
                eval(adapter, optimizer, loss, norm)
                total += loss[0].item(Float.self)
                guard total.isFinite, norm.item(Float.self).isFinite else {
                    throw LipDepthTrainingError("Unstable gradients. No adapter was saved.")
                }
            }
            return total / Float(samples.count)
        }
    }
}
