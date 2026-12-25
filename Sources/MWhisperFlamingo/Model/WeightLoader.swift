import Foundation
import MLX
import MLXNN

public struct WeightLoadReport: Sendable {
    public let tensorCount: Int
    public let totalParams: Int
    public let dtypeCounts: [String: Int]
    public let skippedKeys: [String]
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
    public static func load(into model: MWhisperFlamingoModel, from weightsURL: URL) throws -> WeightLoadReport {
        let rawLoaded = try MLX.loadArrays(url: weightsURL)
        let expectedFlat = Dictionary(uniqueKeysWithValues: model.parameters().flattened())

        let expectedKeys = Set(expectedFlat.keys)
        let loadedKeys = Set(rawLoaded.keys)
        let missing = expectedKeys.subtracting(loadedKeys).sorted()
        let unexpected = loadedKeys.subtracting(expectedKeys).sorted()

        guard missing.isEmpty && unexpected.isEmpty else {
            throw WeightLoaderError.keyMismatch(missing: missing, unexpected: unexpected)
        }

        var normalized: [String: MLXArray] = [:]
        normalized.reserveCapacity(rawLoaded.count)
        var dtypeCounts: [String: Int] = [:]
        var totalParams = 0

        for (key, expectedArray) in expectedFlat {
            var array = rawLoaded[key]!
            if key == "encoder.video_projection_scalar"
                && array.size == 1 && expectedArray.size == 1
                && array.shape != expectedArray.shape {
                array = array.reshaped(expectedArray.shape)
            }
            guard array.shape == expectedArray.shape else {
                throw WeightLoaderError.shapeMismatch(
                    key: key,
                    expected: expectedArray.shape,
                    actual: array.shape
                )
            }
            normalized[key] = array
            totalParams += array.size
            let dt = String(describing: array.dtype)
            dtypeCounts[dt, default: 0] += 1
        }

        // Rebuild ModuleParameters mirroring the model's exact dictionary vs array structure
        // so numeric-keyed modules (ff.0, mlp.0, frontend3D.0, downsample.0, pos_conv.0) match cleanly.
        func rebuildItem(template: NestedItem<String, MLXArray>, prefix: String) -> NestedItem<String, MLXArray> {
            switch template {
            case .value:
                return .value(normalized[prefix]!)
            case .array(let items):
                return .array(items.enumerated().map { idx, child in
                    let path = prefix.isEmpty ? "\(idx)" : "\(prefix).\(idx)"
                    return rebuildItem(template: child, prefix: path)
                })
            case .dictionary(let dict):
                var out: [String: NestedItem<String, MLXArray>] = [:]
                out.reserveCapacity(dict.count)
                for (k, child) in dict {
                    let path = prefix.isEmpty ? k : "\(prefix).\(k)"
                    out[k] = rebuildItem(template: child, prefix: path)
                }
                return .dictionary(out)
            case .none:
                return .none
            }
        }

        let rootParams = model.parameters()
        var structuredDict: [String: NestedItem<String, MLXArray>] = [:]
        for (k, item) in rootParams {
            structuredDict[k] = rebuildItem(template: item, prefix: k)
        }
        try model.update(parameters: ModuleParameters(values: structuredDict), verify: [.noUnusedKeys, .allModelKeysSet, .shapeMismatch])
        eval(model)

        var skippedKeys: [String] = []
        let manifestURL = weightsURL.deletingLastPathComponent().appendingPathComponent("manifest.json")
        if let manifestData = try? Data(contentsOf: manifestURL),
           let manifest = try? JSONDecoder().decode(CheckpointManifest.self, from: manifestData) {
            skippedKeys = manifest.skippedKeys
        }

        return WeightLoadReport(
            tensorCount: normalized.count,
            totalParams: totalParams,
            dtypeCounts: dtypeCounts,
            skippedKeys: skippedKeys
        )
    }
}
