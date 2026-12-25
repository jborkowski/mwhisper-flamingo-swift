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
    case invalidSafetensorsHeader(String)

    public var description: String {
        switch self {
        case .keyMismatch(let missing, let unexpected):
            return "Weight key mismatch: missing=\(missing.count) \(missing.prefix(12)), unexpected=\(unexpected.count) \(unexpected.prefix(12))"
        case .shapeMismatch(let key, let expected, let actual):
            return "Weight shape mismatch for '\(key)': expected \(expected), got \(actual)"
        case .invalidSafetensorsHeader(let msg):
            return "Invalid safetensors header: \(msg)"
        }
    }
}

public enum WeightLoader {
    /// Reads only the JSON header from a safetensors file to extract tensor shapes and `__metadata__`.
    public static func readSafetensorsHeader(url: URL) throws -> (shapes: [String: [Int]], metadata: [String: String]) {
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }

        guard let lenData = try handle.read(upToCount: 8), lenData.count == 8 else {
            throw WeightLoaderError.invalidSafetensorsHeader("File truncated before 8-byte header length")
        }
        let headerLen = lenData.withUnsafeBytes { raw in
            UInt64(littleEndian: raw.loadUnaligned(as: UInt64.self))
        }
        guard headerLen > 0, headerLen <= 128 * 1024 * 1024 else {
            throw WeightLoaderError.invalidSafetensorsHeader("Invalid header length \(headerLen)")
        }
        guard let headerData = try handle.read(upToCount: Int(headerLen)), headerData.count == Int(headerLen) else {
            throw WeightLoaderError.invalidSafetensorsHeader("File truncated inside header JSON")
        }
        guard let root = try JSONSerialization.jsonObject(with: headerData) as? [String: Any] else {
            throw WeightLoaderError.invalidSafetensorsHeader("Header root is not a JSON object")
        }

        var metadata: [String: String] = [:]
        var shapes: [String: [Int]] = [:]
        for (key, value) in root {
            if key == "__metadata__" {
                if let metaDict = value as? [String: Any] {
                    for (mk, mv) in metaDict {
                        metadata[mk] = String(describing: mv)
                    }
                }
                continue
            }
            if let entry = value as? [String: Any], let shape = entry["shape"] as? [Int] {
                shapes[key] = shape
            }
        }
        return (shapes, metadata)
    }

    /// Loads a safetensors checkpoint, auto-detecting model dimensions when `config` is `nil`.
    public static func loadModel(
        from weightsURL: URL,
        config: WhisperFlamingoConfig? = nil
    ) throws -> (model: MWhisperFlamingoModel, report: WeightLoadReport) {
        let rawLoaded = try MLX.loadArrays(url: weightsURL)
        let resolvedConfig: WhisperFlamingoConfig
        if let config {
            resolvedConfig = config
        } else {
            let header: (shapes: [String: [Int]], metadata: [String: String]) = (try? readSafetensorsHeader(url: weightsURL)) ?? ([:], [:])
            let shapes = rawLoaded.mapValues { $0.shape }
            resolvedConfig = try WhisperFlamingoConfig.infer(
                fromTensorShapes: shapes,
                metadata: header.metadata,
                isPyTorchLayout: false
            )
        }
        let model = MWhisperFlamingoModel(config: resolvedConfig)
        let report = try applyWeights(rawLoaded, into: model, from: weightsURL)
        return (model, report)
    }

    public static func load(into model: MWhisperFlamingoModel, from weightsURL: URL) throws -> WeightLoadReport {
        let rawLoaded = try MLX.loadArrays(url: weightsURL)
        return try applyWeights(rawLoaded, into: model, from: weightsURL)
    }

    private static func applyWeights(
        _ rawLoaded: [String: MLXArray],
        into model: MWhisperFlamingoModel,
        from weightsURL: URL
    ) throws -> WeightLoadReport {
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
        let perModelManifest = weightsURL.deletingPathExtension().appendingPathExtension("manifest.json")
        let legacyManifest = weightsURL.deletingLastPathComponent().appendingPathComponent("manifest.json")
        let manifestURL = FileManager.default.fileExists(atPath: perModelManifest.path) ? perModelManifest : legacyManifest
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
