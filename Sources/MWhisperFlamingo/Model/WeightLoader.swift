import Foundation
import MLX
import MLXNN

public struct WeightLoadReport: Sendable {
    public let tensorCount: Int
    public let totalParams: Int
    public let dtypeCounts: [String: Int]
    public let skippedKeys: [String]

    public init(tensorCount: Int, totalParams: Int, dtypeCounts: [String: Int], skippedKeys: [String]) {
        self.tensorCount = tensorCount
        self.totalParams = totalParams
        self.dtypeCounts = dtypeCounts
        self.skippedKeys = skippedKeys
    }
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
                for (mk, mv) in value as? [String: Any] ?? [:] {
                    metadata[mk] = String(describing: mv)
                }
            } else if let entry = value as? [String: Any], let shape = entry["shape"] as? [Int] {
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
            let metadata = (try? readSafetensorsHeader(url: weightsURL))?.metadata ?? [:]
            resolvedConfig = try WhisperFlamingoConfig.infer(
                fromTensorShapes: rawLoaded.mapValues { $0.shape },
                metadata: metadata,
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
            dtypeCounts[String(describing: array.dtype), default: 0] += 1
        }

        // Rebuild ModuleParameters mirroring the model's exact dictionary vs array structure
        // so numeric-keyed modules (ff.0, mlp.0, frontend3D.0, downsample.0, pos_conv.0) match cleanly.
        func rebuildItem(template: NestedItem<String, MLXArray>, prefix: String) -> NestedItem<String, MLXArray> {
            func path(_ name: String) -> String { prefix.isEmpty ? name : "\(prefix).\(name)" }
            switch template {
            case .value:
                return .value(normalized[prefix]!)
            case .array(let items):
                return .array(items.enumerated().map { rebuildItem(template: $1, prefix: path("\($0)")) })
            case .dictionary(let dict):
                return .dictionary(Dictionary(uniqueKeysWithValues: dict.map { ($0, rebuildItem(template: $1, prefix: path($0))) }))
            case .none:
                return .none
            }
        }

        let structuredDict = Dictionary(uniqueKeysWithValues: model.parameters().map {
            ($0.key, rebuildItem(template: $0.value, prefix: $0.key))
        })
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
