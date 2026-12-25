import Foundation

public struct ManifestTensorEntry: Codable, Sendable {
    public let name: String
    public let sourceName: String
    public let sourceShape: [Int]
    public let exportedShape: [Int]
    public let sourceDType: String
    public let exportedDType: String
    public let transform: String
}

public struct CheckpointManifest: Codable, Sendable {
    public let sourceFile: String
    public let outputFile: String
    public let totalExportedTensors: Int
    public let totalExportedParams: Int
    public let skippedKeys: [String]
    public let metadataSummary: [String: String]
    public let tensors: [ManifestTensorEntry]
}

public struct SafetensorsWriter {
    public struct TensorRecord {
        public let name: String
        public let dtype: String
        public let shape: [Int]
        public let data: Data
    }

    /// Writes a standard safetensors file (8-byte LE header length + UTF-8 JSON header + raw tensor bytes).
    public static func write(
        tensors: [TensorRecord],
        metadata: [String: String] = [:],
        to outputURL: URL
    ) throws {
        let sorted = tensors.sorted { $0.name < $1.name }

        var headerDict: [String: Any] = [:]
        if !metadata.isEmpty {
            headerDict["__metadata__"] = metadata
        }

        var offset = 0
        for rec in sorted {
            let end = offset + rec.data.count
            headerDict[rec.name] = [
                "dtype": rec.dtype,
                "shape": rec.shape,
                "data_offsets": [offset, end],
            ] as [String: Any]
            offset = end
        }

        var headerJSON = try JSONSerialization.data(withJSONObject: headerDict, options: [.sortedKeys])
        // Align header JSON to 8 bytes with spaces (safetensors convention).
        let pad = (8 - (headerJSON.count % 8)) % 8
        if pad > 0 {
            headerJSON.append(contentsOf: [UInt8](repeating: 0x20, count: pad))
        }

        let parent = outputURL.deletingLastPathComponent()
        let fm = FileManager.default
        try fm.createDirectory(at: parent, withIntermediateDirectories: true)
        let tmpURL = URL(fileURLWithPath: outputURL.path + ".tmp")
        try? fm.removeItem(at: tmpURL)
        fm.createFile(atPath: tmpURL.path, contents: nil)
        let handle = try FileHandle(forWritingTo: tmpURL)
        do {
            var headerLenLE = UInt64(headerJSON.count).littleEndian
            let lenData = withUnsafeBytes(of: &headerLenLE) { Data($0) }
            try handle.write(contentsOf: lenData)
            try handle.write(contentsOf: headerJSON)

            for rec in sorted {
                try handle.write(contentsOf: rec.data)
            }
            try handle.close()

            if fm.fileExists(atPath: outputURL.path) {
                try fm.removeItem(at: outputURL)
            }
            try fm.moveItem(at: tmpURL, to: outputURL)
        } catch {
            try? handle.close()
            try? fm.removeItem(at: tmpURL)
            throw error
        }
    }
}

public enum ConverterError: Error, CustomStringConvertible {
    case missingPickle
    case missingStateDict
    case unexpectedKeyFormat(String)

    public var description: String {
        switch self {
        case .missingPickle: return "No data.pkl found in PyTorch ZIP archive"
        case .missingStateDict: return "Could not locate state_dict dictionary inside checkpoint"
        case .unexpectedKeyFormat(let msg): return msg
        }
    }
}

public struct SafetensorsConverter {
    public struct Options: Sendable {
        public let inputURL: URL
        public let outputURL: URL
        public let manifestURL: URL
        public let fp16: Bool
        public let stripModelPrefix: Bool

        public init(
            inputURL: URL,
            outputURL: URL,
            manifestURL: URL? = nil,
            fp16: Bool = false,
            stripModelPrefix: Bool = true
        ) {
            self.inputURL = inputURL
            self.outputURL = outputURL
            self.manifestURL = manifestURL ?? outputURL.deletingPathExtension().appendingPathExtension("manifest.json")
            self.fp16 = fp16
            self.stripModelPrefix = stripModelPrefix
        }
    }

    public static func convert(_ options: Options) throws -> CheckpointManifest {
        let startTime = CFAbsoluteTimeGetCurrent()
        let archive = try ZipArchive(url: options.inputURL)

        guard let pklEntry = archive.orderedEntries.first(where: { $0.name.hasSuffix("/data.pkl") || $0.name == "data.pkl" }) else {
            throw ConverterError.missingPickle
        }
        let dataPrefix = String(pklEntry.name.dropLast("data.pkl".count))

        print("Parsing \(pklEntry.name) (\(pklEntry.uncompressedSize) bytes)...")
        let pklData = try archive.readData(pklEntry)
        var reader = PickleReader(data: pklData)
        let root = try reader.parse()

        var metadataSummary: [String: String] = [:]
        guard let rootDict = root.dictValue else {
            throw ConverterError.missingStateDict
        }
        metadataSummary["root_keys"] = rootDict.stringMap.keys.sorted().joined(separator: ",")
        if let hp = rootDict["hyper_parameters"]?.dictValue {
            for (k, v) in hp.stringMap.sorted(by: { $0.key < $1.key }) {
                if let s = v.stringValue { metadataSummary["hp.\(k)"] = s }
                else if let i = v.intValue { metadataSummary["hp.\(k)"] = String(i) }
                else if let b = v.boolValue { metadataSummary["hp.\(k)"] = String(b) }
                else if let d = v.doubleValue { metadataSummary["hp.\(k)"] = String(d) }
            }
        }

        let stateDict = rootDict["state_dict"]?.dictValue ?? rootDict["model"]?.dictValue ?? rootDict

        var rawTensors: [String: (sourceName: String, ref: TorchTensorRef)] = [:]
        var skippedKeys: [String] = []

        let isUSR = stateDict["_orig_mod.model.backbone.encoder.linear_v.weight"] != nil
        for (rawKey, val) in stateDict.entries {
            guard let sourceName = rawKey.stringValue else { continue }
            guard case .tensor(let ref) = val else {
                skippedKeys.append("\(sourceName) (non-tensor)")
                continue
            }
            let key: String
            if isUSR {
                guard let visualKey = USR2Model.visualKey(sourceName) else {
                    skippedKeys.append(sourceName)
                    continue
                }
                key = visualKey
            } else {
                key = Self.normalizeCheckpointKey(sourceName, stripModelPrefix: options.stripModelPrefix)
            }
            rawTensors[key] = (sourceName, ref)
        }

        let rawShapes = rawTensors.mapValues { $0.ref.shape }
        let architecture: [String: String]
        if isUSR {
            architecture = ["architecture": try USR2Variant.infer(from: rawShapes).rawValue]
        } else {
            let config = try WhisperFlamingoConfig.infer(
                fromTensorShapes: rawShapes, metadata: metadataSummary, isPyTorchLayout: true
            )
            print("Detected architecture: \(config.summary)")
            architecture = config.metadataDictionary()
        }
        metadataSummary.merge(architecture) { _, value in value }

        var records: [SafetensorsWriter.TensorRecord] = []
        var manifestEntries: [ManifestTensorEntry] = []
        var totalParams = 0

        func read(_ name: String, _ ref: TorchTensorRef) throws -> [Float] {
            try WeightTransforms.readAsFloat32(name: name, ref: ref, archive: archive, dataPrefix: dataPrefix)
        }

        func emit(
            name: String, sourceName: String, source: TorchTensorRef,
            values: [Float], shape: [Int], dtype: TorchDType, transform: String
        ) {
            records.append(.init(
                name: name, dtype: dtype.rawValue, shape: shape,
                data: WeightTransforms.float32ToRawBytes(values, dtype: dtype)
            ))
            manifestEntries.append(.init(
                name: name,
                sourceName: sourceName,
                sourceShape: source.shape,
                exportedShape: shape,
                sourceDType: source.storage.dtype.rawValue,
                exportedDType: dtype.rawValue,
                transform: transform
            ))
            totalParams += values.count
        }

        for key in rawTensors.keys.sorted() {
            let (sourceName, ref) = rawTensors[key]!

            if Self.shouldSkipKey(key) {
                skippedKeys.append(key)
                continue
            }

            let foldPair = Self.weightNormSuffixes.lazy.compactMap { suffix -> (prefix: String, vKey: String)? in
                guard key.hasSuffix(suffix.g) else { return nil }
                let prefix = String(key.dropLast(suffix.g.count))
                return (prefix, prefix + suffix.v)
            }.first
            if let (prefix, vKey) = foldPair, let (_, vRef) = rawTensors[vKey] {
                let folded = try WeightTransforms.foldWeightNormDim2(
                    name: prefix,
                    weightG: try read(sourceName, ref),
                    shapeG: ref.shape,
                    weightV: try read(vKey, vRef),
                    shapeV: vRef.shape
                )
                let (transposed, outShape) = WeightTransforms.transposeConv1d(folded, shape: vRef.shape)
                emit(
                    name: "\(prefix).weight", sourceName: "\(sourceName) + \(vKey)", source: vRef,
                    values: transposed, shape: outShape, dtype: options.fp16 ? .f16 : .f32,
                    transform: "weight_norm_dim2_fold+conv1d_transpose"
                )
                continue
            }

            if Self.weightNormSuffixes.contains(where: { key.hasSuffix($0.v) }) {
                continue
            }

            var values = try read(sourceName, ref)
            var shape = ref.shape
            var transform = "identity"

            if key.hasSuffix(".weight") {
                switch ref.shape.count {
                case 5:
                    (values, shape) = WeightTransforms.transposeConv3d(values, shape: ref.shape)
                    transform = "conv3d_transpose"
                case 4:
                    (values, shape) = WeightTransforms.transposeConv2d(values, shape: ref.shape)
                    transform = "conv2d_transpose"
                case 3:
                    (values, shape) = WeightTransforms.transposeConv1d(values, shape: ref.shape)
                    transform = "conv1d_transpose"
                default:
                    break
                }
            }

            emit(
                name: key, sourceName: sourceName, source: ref,
                values: values, shape: shape,
                dtype: options.fp16 && !Self.shouldKeepFloat32(key) ? .f16 : .f32,
                transform: transform
            )
        }

        var headerMeta: [String: String] = [
            "format": "mlx",
            "dtype": options.fp16 ? "float16" : "float32",
            "source": options.inputURL.lastPathComponent,
        ]
        for (k, v) in architecture {
            headerMeta[k] = v
        }
        try SafetensorsWriter.write(tensors: records, metadata: headerMeta, to: options.outputURL)

        let manifest = CheckpointManifest(
            sourceFile: options.inputURL.lastPathComponent,
            outputFile: options.outputURL.lastPathComponent,
            totalExportedTensors: records.count,
            totalExportedParams: totalParams,
            skippedKeys: skippedKeys.sorted(),
            metadataSummary: metadataSummary,
            tensors: manifestEntries.sorted { $0.name < $1.name }
        )

        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let manifestData = try encoder.encode(manifest)
        try FileManager.default.createDirectory(at: options.manifestURL.deletingLastPathComponent(), withIntermediateDirectories: true)
        try manifestData.write(to: options.manifestURL)

        let elapsed = CFAbsoluteTimeGetCurrent() - startTime
        print(String(format: "Exported %d tensors (%d params) to %@ in %.2fs (skipped %d keys)",
                     records.count, totalParams, options.outputURL.path, elapsed, skippedKeys.count))
        print("Manifest written to \(options.manifestURL.path)")
        return manifest
    }

    /// Strips optional `model.` and nested Fairseq `w2v_model.` prefixes used by `en_large_vc2_noisy.pt`.
    public static func normalizeCheckpointKey(_ sourceName: String, stripModelPrefix: Bool = true) -> String {
        var key = stripModelPrefix && sourceName.hasPrefix("model.") ? String(sourceName.dropFirst(6)) : sourceName
        key = key.replacingOccurrences(of: "encoder.video_model.w2v_model.", with: "encoder.video_model.")
        return key
    }

    /// Legacy `weight_g`/`weight_v` and parametrized `original0`/`original1` weight_norm pairs.
    private static let weightNormSuffixes = [
        (g: ".weight_g", v: ".weight_v"),
        (g: ".parametrizations.weight.original0", v: ".parametrizations.weight.original1"),
    ]

    public static func shouldSkipKey(_ key: String) -> Bool {
        let normalized = normalizeCheckpointKey(key, stripModelPrefix: false)
        return normalized.hasSuffix(".num_batches_tracked")
            || normalized.hasPrefix("encoder.video_model.feature_extractor_audio.")
            || normalized.hasPrefix("encoder.video_model.final_proj.")
            || normalized == "encoder.video_model.label_embs_concat"
            || normalized == "encoder.video_model.mask_emb"
    }

    public static func shouldKeepFloat32(_ key: String) -> Bool {
        key.hasSuffix(".running_mean") || key.hasSuffix(".running_var")
            || key.contains(".frontend3D.1.")
            || key.contains(".bn1.") || key.contains(".bn2.") || key.contains(".downsample.1.")
            || key.hasSuffix(".attn_gate") || key.hasSuffix(".ff_gate") || key == "encoder.video_projection_scalar"
    }
}
