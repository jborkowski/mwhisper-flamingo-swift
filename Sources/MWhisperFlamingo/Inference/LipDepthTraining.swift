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
        WhisperTextNormalizer.normalize(transcript ?? "")
    }

    static func heldOutPrompts(_ clips: [LipDepthRecording]) -> Set<[String]> {
        let prompts = Set(clips.map(\.promptWords)).sorted { $0.lexicographicallyPrecedes($1) }
        return Set(prompts.suffix((prompts.count + 3) / 4))
    }

    var qualityIssue: String? {
        guard frames.count >= 25, USR2Engine.hasChangingFrames(frames) else {
            return "Record at least one second of moving video."
        }
        guard depth.validCount * 5 >= frames.count * 4 else {
            return source == .fusion ? "Both signals must be valid together on 80% of frames. Retake this line."
                : "Less than 80% valid lip depth. Keep your face in view."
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
    package struct Condition: Sendable {
        package let label: String
        package let hypotheses: [String]
        package let score: WERMetrics
    }

    package let source: LipDepthSource
    package let trainingCount: Int
    package let references: [String]
    package let controls: [Condition]
    package let candidate: Condition
    package let loss: [Float]
    package let destination: URL
    package let weights: Data

    package var conditions: [Condition] { controls + [candidate] }
    package var improved: Bool { controls.allSatisfy { candidate.score.wer < $0.score.wer } }
}

package struct LipDepthTraining {
    let engine: LiveRecognizer
    let config: LiveSessionConfig
    let progress: @Sendable (String) -> Void
    let cancelled: @Sendable () -> Bool

    package init(
        engine: LiveRecognizer, config: LiveSessionConfig, progress: @escaping @Sendable (String) -> Void,
        cancelled: @escaping @Sendable () -> Bool = { false }
    ) {
        self.engine = engine
        self.config = config
        self.progress = progress
        self.cancelled = cancelled
    }

    private struct Sample {
        let example: LipDepthExample
        let reference: String
        let depth: LipDepthSignals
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
        case let .flamingo(model): example = try model.trainingExample(clip, beamSize: config.beamSize)
        case .none: throw RecognitionError.noVideo
        }
        guard example.features.shape == [1, clip.frames.count, 512] else {
            throw LipDepthTrainingError("Video features and depth have different lengths.")
        }
        return Sample(example: example, reference: reference, depth: clip.depth)
    }

    package func run(_ clips: [LipDepthRecording]) throws -> LipDepthTrial {
        guard let source = clips.first?.source, clips.allSatisfy({ $0.source == source }) else {
            throw LipDepthTrainingError("Choose clips from one source. Fusion needs both signals in every recording.")
        }
        guard Set(clips.map(\.promptWords)).count >= 3 else {
            throw LipDepthTrainingError("Choose at least three different spoken lines. Repeated lines stay together.")
        }
        let heldOut = LipDepthRecording.heldOutPrompts(clips)
        // A file picker and a shell glob can return the same training lines in different orders.
        let ordered = clips.sorted { $0.promptWords.lexicographicallyPrecedes($1.promptWords) }
        let trainingClips = ordered.filter { !heldOut.contains($0.promptWords) }
        let evaluationClips = ordered.filter { heldOut.contains($0.promptWords) }
        let training = try trainingClips.enumerated().map { index, clip in
            try check("Preparing clip \(index + 1) of \(trainingClips.count)")
            return try prepare(clip)
        }
        return try evaluate(source, training: training, heldOut: evaluationClips)
    }

    private func evaluate(
        _ source: LipDepthSource, training: [Sample], heldOut evaluationClips: [LipDepthRecording]
    ) throws -> LipDepthTrial {
        let modelURL = config.weightsURL
        let variants: [LipDepthSource] = source == .fusion ? [.mediaPipeZ, .d435, .fusion] : [source]
        let trained = try variants.map { variant in
            let adapter = withRandomState(MLXRandom.RandomState(seed: 0)) { LipDepthAdapter(source: variant) }
            return try (adapter, fit(adapter, on: training))
        }
        guard let (candidate, loss) = trained.last else { throw RecognitionError.noVideo }
        let weights = try candidate.serialized(for: modelURL)
        var conditions: [(String, LipDepthAdapter?)] = [("No adapter", nil)]
        if let installed = LipDepthAdapter.load(for: modelURL, source: source) {
            conditions.append(("Installed", installed))
        }
        for (adapter, _) in trained {
            conditions.append((adapter.source == .fusion ? "Fusion" : adapter.source.label, adapter))
        }
        var hypotheses = Array(repeating: [String](), count: conditions.count)
        var references = [String]()
        for (index, clip) in evaluationClips.enumerated() {
            try check("Preparing held-out clip \(index + 1) of \(evaluationClips.count)")
            let sample = try prepare(clip)
            let example = sample.example
            references.append(sample.reference)
            for (column, (name, adapter)) in conditions.enumerated() {
                try check("\(name) · held-out clip \(index + 1) of \(evaluationClips.count)")
                let features = adapter?(example.features, depth: sample.depth) ?? example.features
                try hypotheses[column].append(example.transcribe(features))
            }
        }
        var scores = zip(conditions, hypotheses).map { condition, predictions in
            let metrics = zip(references, predictions).map { WERCalculator.compute(reference: $0, hypothesis: $1) }
            return LipDepthTrial.Condition(label: condition.0, hypotheses: predictions,
                                           score: WERCalculator.aggregate(metrics))
        }
        let trial = scores.removeLast()
        return LipDepthTrial(
            source: source, trainingCount: training.count, references: references,
            controls: scores, candidate: trial, loss: loss,
            destination: LipDepthAdapter.url(for: modelURL, source: source), weights: weights
        )
    }

    private func fit(_ adapter: LipDepthAdapter, on samples: [Sample]) throws -> [Float] {
        let optimizer = Adam(learningRate: 0.001, biasCorrection: true)
        let gradient = valueAndGrad(model: adapter) { (adapter: LipDepthAdapter, sample: Sample) in
            [sample.example.loss(adapter(sample.example.features, depth: sample.depth))]
        }
        return try (1 ... 3).map { epoch in
            var total: Float = 0
            for (index, sample) in samples.enumerated() {
                try check("\(adapter.source.label) · pass \(epoch) of 3 · clip \(index + 1) of \(samples.count)")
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
