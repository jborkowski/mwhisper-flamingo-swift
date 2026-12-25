import Foundation
import MLX
import MLXNN

public struct WeightLoadReport: Sendable {
    public let tensorCount: Int
    public let totalParams: Int
    public let dtypeCounts: [String: Int]

    public init(tensorCount: Int, totalParams: Int, dtypeCounts: [String: Int]) {
        self.tensorCount = tensorCount
        self.totalParams = totalParams
        self.dtypeCounts = dtypeCounts
    }
}

public enum WeightLoaderError: Error, CustomStringConvertible {
    case keyMismatch(missing: [String], unexpected: [String])
    case shapeMismatch(key: String, expected: [Int], actual: [Int])

    public var description: String {
        switch self {
        case .keyMismatch(let missing, let unexpected):
            return "Weight key mismatch: missing=\(missing.count) \(missing.prefix(12)), unexpected=\(unexpected.count) \(unexpected.prefix(12))"
        case .shapeMismatch(let key, let expected, let actual):
            return "Weight shape mismatch for '\(key)': expected \(expected), got \(actual)"
        }
    }
}

public enum WeightLoader {
    typealias Checkpoint = (arrays: [String: MLXArray], metadata: [String: String])

    public static func loadModel(
        from weightsURL: URL, config: WhisperFlamingoConfig? = nil
    ) throws -> (model: MWhisperFlamingoModel, report: WeightLoadReport) {
        try loadModel(MLX.loadArraysAndMetadata(url: weightsURL), config: config)
    }

    static func loadModel(
        _ checkpoint: Checkpoint, config: WhisperFlamingoConfig?
    ) throws -> (model: MWhisperFlamingoModel, report: WeightLoadReport) {
        let config = try config ?? WhisperFlamingoConfig.infer(
            fromTensorShapes: checkpoint.arrays.mapValues(\.shape), metadata: checkpoint.metadata
        )
        let model = MWhisperFlamingoModel(config: config)
        return (model, try applyWeights(checkpoint.arrays, into: model))
    }

    static func applyWeights(_ weights: [String: MLXArray], into model: Module) throws -> WeightLoadReport {
        let parameters = model.parameters()
        let expected = Set(parameters.flattened().map(\.0))
        let actual = Set(weights.keys)
        guard expected == actual else {
            throw WeightLoaderError.keyMismatch(
                missing: expected.subtracting(actual).sorted(), unexpected: actual.subtracting(expected).sorted()
            )
        }

        var dtypeCounts: [String: Int] = [:]
        var totalParams = 0
        let loaded = try parameters.mapValues { key, parameter in
            var value = weights[key]!
            if key == "encoder.video_projection_scalar", value.size == 1, parameter.size == 1 {
                value = value.reshaped(parameter.shape)
            }
            guard value.shape == parameter.shape else {
                throw WeightLoaderError.shapeMismatch(key: key, expected: parameter.shape, actual: value.shape)
            }
            totalParams += value.size
            dtypeCounts[String(describing: value.dtype), default: 0] += 1
            return value
        }
        try model.update(parameters: loaded, verify: [.noUnusedKeys, .allModelKeysSet, .shapeMismatch])
        eval(model)
        return WeightLoadReport(tensorCount: weights.count, totalParams: totalParams, dtypeCounts: dtypeCounts)
    }
}
