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
        let dataPrefix: String
        if let slashRange = pklEntry.name.range(of: "data.pkl") {
            dataPrefix = String(pklEntry.name[..<slashRange.lowerBound])
        } else {
            dataPrefix = ""
        }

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

        let stateDict: PickleDict
        if let sd = rootDict["state_dict"]?.dictValue {
            stateDict = sd
        } else if let sd = rootDict["model"]?.dictValue {
            stateDict = sd
        } else {
            stateDict = rootDict
        }

        // Collect all raw tensor refs with optional `model.` prefix stripped.
        var rawTensors: [String: (sourceName: String, ref: TorchTensorRef)] = [:]
        var skippedKeys: [String] = []

        for (rawKey, val) in stateDict.entries {
            guard let sourceName = rawKey.stringValue else { continue }
            guard case .tensor(let ref) = val else {
                skippedKeys.append("\(sourceName) (non-tensor)")
                continue
            }
            let key: String
            if options.stripModelPrefix && sourceName.hasPrefix("model.") {
                key = String(sourceName.dropFirst(6))
            } else {
                key = sourceName
            }
            rawTensors[key] = (sourceName, ref)
        }

        // Infer architecture config directly from raw PyTorch tensor shapes + checkpoint metadata.
        let rawShapes = rawTensors.mapValues { $0.ref.shape }
        let inferredConfig = try WhisperFlamingoConfig.infer(
            fromTensorShapes: rawShapes,
            metadata: metadataSummary,
            isPyTorchLayout: true
        )
        print("Detected architecture: \(inferredConfig.summary)")
        for (k, v) in inferredConfig.metadataDictionary() {
            metadataSummary[k] = v
        }

        // Identify weight_norm pairs (legacy weight_g/weight_v and parametrized original0/original1).
        var handledKeys = Set<String>()
        var records: [SafetensorsWriter.TensorRecord] = []
        var manifestEntries: [ManifestTensorEntry] = []
        var totalParams = 0

        let sortedKeys = rawTensors.keys.sorted()

        for key in sortedKeys {
            if handledKeys.contains(key) { continue }
            let (sourceName, ref) = rawTensors[key]!

            // Skip unused pretraining, audio-extractor, and BatchNorm batch counter keys.
            if Self.shouldSkipKey(key) {
                skippedKeys.append(key)
                handledKeys.insert(key)
                continue
            }

            // Fold legacy weight_norm: <prefix>.weight_g + <prefix>.weight_v -> <prefix>.weight
            if key.hasSuffix(".weight_g") {
                let prefix = String(key.dropLast(".weight_g".count))
                let vKey = "\(prefix).weight_v"
                if let (_, vRef) = rawTensors[vKey] {
                    let gData = try WeightTransforms.readAsFloat32(name: sourceName, ref: ref, archive: archive, dataPrefix: dataPrefix)
                    let vData = try WeightTransforms.readAsFloat32(name: vKey, ref: vRef, archive: archive, dataPrefix: dataPrefix)
                    let folded = try WeightTransforms.foldWeightNormDim2(
                        name: prefix,
                        weightG: gData,
                        shapeG: ref.shape,
                        weightV: vData,
                        shapeV: vRef.shape
                    )
                    let (transposed, outShape) = WeightTransforms.transposeConv1d(folded, shape: vRef.shape)
                    let outDType: TorchDType = options.fp16 ? .f16 : .f32
                    let outKey = "\(prefix).weight"
                    let outBytes = WeightTransforms.float32ToRawBytes(transposed, dtype: outDType)

                    records.append(.init(name: outKey, dtype: outDType.rawValue, shape: outShape, data: outBytes))
                    manifestEntries.append(.init(
                        name: outKey,
                        sourceName: "\(sourceName) + \(vKey)",
                        sourceShape: vRef.shape,
                        exportedShape: outShape,
                        sourceDType: vRef.storage.dtype.rawValue,
                        exportedDType: outDType.rawValue,
                        transform: "weight_norm_dim2_fold+conv1d_transpose"
                    ))
                    totalParams += transposed.count
                    handledKeys.insert(key)
                    handledKeys.insert(vKey)
                    continue
                }
            }

            // Fold parametrized weight_norm: <prefix>.parametrizations.weight.original0/1 -> <prefix>.weight
            if key.hasSuffix(".parametrizations.weight.original0") {
                let prefix = String(key.dropLast(".parametrizations.weight.original0".count))
                let vKey = "\(prefix).parametrizations.weight.original1"
                if let (_, vRef) = rawTensors[vKey] {
                    let gData = try WeightTransforms.readAsFloat32(name: sourceName, ref: ref, archive: archive, dataPrefix: dataPrefix)
                    let vData = try WeightTransforms.readAsFloat32(name: vKey, ref: vRef, archive: archive, dataPrefix: dataPrefix)
                    let folded = try WeightTransforms.foldWeightNormDim2(
                        name: prefix,
                        weightG: gData,
                        shapeG: ref.shape,
                        weightV: vData,
                        shapeV: vRef.shape
                    )
                    let (transposed, outShape) = WeightTransforms.transposeConv1d(folded, shape: vRef.shape)
                    let outDType: TorchDType = options.fp16 ? .f16 : .f32
                    let outKey = "\(prefix).weight"
                    let outBytes = WeightTransforms.float32ToRawBytes(transposed, dtype: outDType)

                    records.append(.init(name: outKey, dtype: outDType.rawValue, shape: outShape, data: outBytes))
                    manifestEntries.append(.init(
                        name: outKey,
                        sourceName: "\(sourceName) + \(vKey)",
                        sourceShape: vRef.shape,
                        exportedShape: outShape,
                        sourceDType: vRef.storage.dtype.rawValue,
                        exportedDType: outDType.rawValue,
                        transform: "weight_norm_dim2_fold+conv1d_transpose"
                    ))
                    totalParams += transposed.count
                    handledKeys.insert(key)
                    handledKeys.insert(vKey)
                    continue
                }
            }

            if key.hasSuffix(".weight_v") || key.hasSuffix(".parametrizations.weight.original1") {
                continue
            }

            let values = try WeightTransforms.readAsFloat32(name: sourceName, ref: ref, archive: archive, dataPrefix: dataPrefix)
            var outValues = values
            var outShape = ref.shape
            var transform = "identity"

            if key.hasSuffix(".weight") {
                switch ref.shape.count {
                case 5:
                    (outValues, outShape) = WeightTransforms.transposeConv3d(values, shape: ref.shape)
                    transform = "conv3d_transpose"
                case 4:
                    (outValues, outShape) = WeightTransforms.transposeConv2d(values, shape: ref.shape)
                    transform = "conv2d_transpose"
                case 3:
                    (outValues, outShape) = WeightTransforms.transposeConv1d(values, shape: ref.shape)
                    transform = "conv1d_transpose"
                default:
                    break
                }
            }

            // Keep BatchNorm params/buffers and scalar gates in F32 for numerical stability.
            let keepF32 = Self.shouldKeepFloat32(key)
            let outDType: TorchDType = (options.fp16 && !keepF32) ? .f16 : .f32
            let outBytes = WeightTransforms.float32ToRawBytes(outValues, dtype: outDType)

            records.append(.init(name: key, dtype: outDType.rawValue, shape: outShape, data: outBytes))
            manifestEntries.append(.init(
                name: key,
                sourceName: sourceName,
                sourceShape: ref.shape,
                exportedShape: outShape,
                sourceDType: ref.storage.dtype.rawValue,
                exportedDType: outDType.rawValue,
                transform: transform
            ))
            totalParams += outValues.count
            handledKeys.insert(key)
        }

        var headerMeta: [String: String] = [
            "format": "mlx",
            "dtype": options.fp16 ? "float16" : "float32",
            "source": options.inputURL.lastPathComponent,
        ]
        for (k, v) in inferredConfig.metadataDictionary() {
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

    public static func shouldSkipKey(_ key: String) -> Bool {
        if key.hasSuffix(".num_batches_tracked") { return true }
        if key.hasPrefix("encoder.video_model.feature_extractor_audio.") { return true }
        if key.hasPrefix("encoder.video_model.final_proj.") { return true }
        if key == "encoder.video_model.label_embs_concat" { return true }
        if key == "encoder.video_model.mask_emb" { return true }
        return false
    }

    public static func shouldKeepFloat32(_ key: String) -> Bool {
        if key.hasSuffix(".running_mean") || key.hasSuffix(".running_var") { return true }
        if key.contains(".frontend3D.1.") { return true }
        if key.contains(".bn1.") || key.contains(".bn2.") || key.contains(".downsample.1.") { return true }
        if key.hasSuffix(".attn_gate") || key.hasSuffix(".ff_gate") || key == "encoder.video_projection_scalar" { return true }
        return false
    }
}
