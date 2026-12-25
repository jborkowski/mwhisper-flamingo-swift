import Foundation
import MLX
import MLXNN

/// A separate set of weights keeps the pretrained ResEncoder and its ANE cache independent of depth.
final class LipDepthAdapter: Module {
    static let architecture = "lip-depth-mlp-v1"
    static let suffix = ".lip-depth.safetensors"

    let input = Linear(3, 32)
    let output = Linear(32, 512)
    @ParameterInfo(key: "gate") var gate = MLXArray.zeros([1])

    static func url(for weights: URL) -> URL {
        weights.deletingPathExtension().appendingPathExtension(String(suffix.dropFirst()))
    }

    static func load(for weights: URL) -> LipDepthAdapter? {
        let url = url(for: weights)
        guard FileManager.default.fileExists(atPath: url.path) else { return nil }
        do {
            let (arrays, metadata) = try MLX.loadArraysAndMetadata(url: url)
            guard metadata["architecture"] == architecture,
                  metadata["baseModel"] == weights.lastPathComponent,
                  metadata["trained"] == "true",
                  metadata["fps"].flatMap(Double.init) == VideoPreprocessor.defaultVideoFPS,
                  arrays.values.allSatisfy({ $0.dtype == .float32 || $0.dtype == .float16 })
            else {
                throw CocoaError(.fileReadCorruptFile)
            }
            let adapter = LipDepthAdapter()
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
            "trained": "true", "fps": String(VideoPreprocessor.defaultVideoFPS)
        ])
    }

    func callAsFunction(_ features: MLXArray, depthMM: [Float?]?) -> MLXArray {
        guard let depthMM, depthMM.count == features.dim(1) else { return features }
        var values = [Float]()
        values.reserveCapacity(3 * depthMM.count)
        var previous: Float?
        var measured = false
        for reading in depthMM {
            let current = reading.flatMap(LipDepthSampler.validDisplacement)
            if let current {
                values.append(contentsOf: [current, current - (previous ?? current), 1])
                measured = true
            } else {
                values.append(contentsOf: [0, 0, 0])
            }
            previous = current
        }
        guard measured else { return features }
        let signal = MLXArray(values, [1, depthMM.count, 3])
        let residual = tanh(gate) * output(silu(input(signal)))
        let valid = signal[0..., 0..., 2 ..< 3] .> 0
        return which(valid, features + residual.asType(features.dtype), features)
    }
}
