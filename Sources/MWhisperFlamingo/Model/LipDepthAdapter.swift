import Foundation
import MLX
import MLXNN

private extension LipDepthSource {
    var inputWidth: Int { self == .fusion ? 6 : 3 }

    var inputSchema: String {
        switch self {
        case .d435: "millimeters"
        case .mediaPipeZ: "irisRatioFirst5PercentV1"
        case .fusion: "mm,deltaMM,validMM,irisRatioFirst5PercentV1,deltaZ,validZ"
        }
    }
}

/// A separate set of weights keeps the pretrained ResEncoder and its ANE cache independent of depth.
final class LipDepthAdapter: Module {
    static let architecture = "lip-depth-mlp-v1"
    static let suffix = ".lip-depth.safetensors"

    let input: Linear
    let output = Linear(32, 512)
    @ParameterInfo(key: "gate") var gate = MLXArray.zeros([1])

    let source: LipDepthSource

    init(source: LipDepthSource) {
        self.source = source
        input = Linear(source.inputWidth, 32)
        super.init()
    }

    static func url(for weights: URL, source: LipDepthSource) -> URL {
        let stem = weights.deletingPathExtension()
        let base = switch source {
        case .d435: stem
        case .mediaPipeZ: stem.appendingPathExtension("mediapipe")
        case .fusion: stem.appendingPathExtension("fusion")
        }
        return base.appendingPathExtension(String(suffix.dropFirst()))
    }

    static func loadAll(for weights: URL) -> [LipDepthSource: LipDepthAdapter] {
        Dictionary(uniqueKeysWithValues: LipDepthSource.allCases.compactMap { source in
            load(for: weights, source: source).map { (source, $0) }
        })
    }

    static func load(for weights: URL, source: LipDepthSource) -> LipDepthAdapter? {
        let url = url(for: weights, source: source)
        guard FileManager.default.fileExists(atPath: url.path) else { return nil }
        do {
            let (arrays, metadata) = try MLX.loadArraysAndMetadata(url: url)
            guard metadata["architecture"] == architecture,
                  (metadata["depthSource"] ?? "d435") == source.rawValue,
                  (metadata["input"] ?? "millimeters") == source.inputSchema,
                  metadata["baseModel"] == weights.lastPathComponent,
                  metadata["trained"] == "true",
                  metadata["fps"].flatMap(Double.init) == VideoPreprocessor.defaultVideoFPS,
                  arrays.values.allSatisfy({ $0.dtype == .float32 || $0.dtype == .float16 })
            else {
                throw CocoaError(.fileReadCorruptFile)
            }
            let adapter = LipDepthAdapter(source: source)
            _ = try WeightLoader.applyWeights(arrays.mapValues { $0.asType(.float32) }, into: adapter)
            guard adapter.gate.item(Float.self) != 0,
                  arrays.values.allSatisfy({ isFinite($0).all().item(Bool.self) })
            else {
                throw CocoaError(.fileReadCorruptFile)
            }
            return adapter
        } catch {
            fputs("Ignoring invalid lip depth adapter \(url.lastPathComponent): \(error)\n", stderr)
            return nil
        }
    }

    func serialized(for weights: URL) throws -> Data {
        let arrays = Dictionary(uniqueKeysWithValues: parameters().flattened())
        guard gate.item(Float.self) != 0, arrays.values.allSatisfy({ isFinite($0).all().item(Bool.self) }) else {
            throw LipDepthTrainingError("No usable depth update. Check your recordings and try again.")
        }
        return try MLX.saveToData(arrays: arrays, metadata: [
            "architecture": Self.architecture, "baseModel": weights.lastPathComponent,
            "depthSource": source.rawValue, "input": source.inputSchema,
            "trained": "true", "fps": String(VideoPreprocessor.defaultVideoFPS)
        ])
    }

    func callAsFunction(_ features: MLXArray, depth: LipDepthSignals) -> MLXArray {
        let count = features.dim(1)
        let measured = source == .mediaPipeZ ? nil : depth.lipDepthMM
        let relativeZ = source == .d435 ? nil : depth.mediaPipeZ
        guard count > 0, (measured?.count ?? 0) >= count || source == .mediaPipeZ,
              (relativeZ?.count ?? 0) >= count || source == .d435 else { return features }

        // Match live prefixes and imports. A short Z prefix leaves stereo usable.
        let minimum = LipDepthSource.mediaPipeZ.minimumReadings
        let first = relativeZ.map { Array($0.prefix(count).lazy.compactMap(\.self).filter(\.isFinite).prefix(minimum)) }
        let reference = first.flatMap { $0.count == minimum ? LipDepthSampler.median($0) : nil }
        var values = [Float]()
        let width = source.inputWidth
        values.reserveCapacity(count * width)
        var previousMM: Float?
        var previousZ: Float?
        func append(_ current: Float?, after previous: inout Float?) {
            if let current, current.isFinite {
                values.append(contentsOf: [current, current - (previous ?? current), 1])
                previous = current
            } else {
                values.append(contentsOf: [0, 0, 0])
                previous = nil
            }
        }
        for index in 0 ..< count {
            if let measured { append(measured[index].flatMap(LipDepthSampler.validDisplacement), after: &previousMM) }
            if let relativeZ {
                let relative = reference.flatMap { neutral in relativeZ[index].map { ($0 - neutral) * 100 } }
                append(relative, after: &previousZ)
            }
        }
        let signal = MLXArray(values, [1, count, width])
        let residual = tanh(gate) * output(silu(input(signal)))
        let mask = signal[0..., 0..., 2 ..< 3]
        let valid = source == .fusion ? maximum(mask, signal[0..., 0..., 5 ..< 6]) : mask
        return which(valid .> 0, features + residual.asType(features.dtype), features)
    }
}
