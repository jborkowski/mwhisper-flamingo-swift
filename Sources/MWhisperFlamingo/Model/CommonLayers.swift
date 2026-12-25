import MLX
import MLXNN

final class EvalBatchNorm: Module, UnaryLayer {
    @ParameterInfo(key: "weight") var weight: MLXArray
    @ParameterInfo(key: "bias") var bias: MLXArray
    @ParameterInfo(key: "running_mean") var runningMean: MLXArray
    @ParameterInfo(key: "running_var") var runningVar: MLXArray
    let eps: Float

    init(_ channels: Int, eps: Float = 1e-5) {
        self.eps = eps
        _weight.wrappedValue = MLXArray.ones([channels])
        _bias.wrappedValue = MLXArray.zeros([channels])
        _runningMean.wrappedValue = MLXArray.zeros([channels])
        _runningVar.wrappedValue = MLXArray.ones([channels])
    }

    func callAsFunction(_ input: MLXArray) -> MLXArray {
        let normalized = (input.asType(.float32) - runningMean.asType(.float32))
            * rsqrt(runningVar.asType(.float32) + eps)
        return (normalized * weight.asType(.float32) + bias.asType(.float32)).asType(input.dtype)
    }
}

final class WhisperMLP: Module, UnaryLayer {
    @ModuleInfo(key: "0") var fc1: Linear
    @ModuleInfo(key: "2") var fc2: Linear

    init(width: Int, hiddenWidth: Int? = nil) {
        let hidden = hiddenWidth ?? (width * 4)
        _fc1.wrappedValue = Linear(width, hidden)
        _fc2.wrappedValue = Linear(hidden, width)
    }

    func callAsFunction(_ input: MLXArray) -> MLXArray {
        fc2(gelu(fc1(input)))
    }
}

struct KVCacheEntry {
    let keys: MLXArray
    let values: MLXArray
}

private func splitHeads(_ tensor: MLXArray, heads: Int) -> MLXArray {
    let headDim = tensor.dim(2) / heads
    return tensor.reshaped(tensor.dim(0), tensor.dim(1), heads, headDim).transposed(0, 2, 1, 3)
}

private func scaledDotProductAttention(
    queries: MLXArray,
    keys: MLXArray,
    values: MLXArray,
    mask: MLXFast.ScaledDotProductAttentionMaskMode = .none
) -> MLXArray {
    let headDim = queries.dim(3)
    return MLXFast.scaledDotProductAttention(
        queries: queries, keys: keys, values: values,
        scale: 1 / Float(headDim).squareRoot(), mask: mask
    ).transposed(0, 2, 1, 3).reshaped(queries.dim(0), queries.dim(2), queries.dim(1) * headDim)
}

final class WhisperMultiHeadAttention: Module {
    let query: Linear
    let key: Linear
    let value: Linear
    let out: Linear
    let nHead: Int

    init(width: Int, heads: Int, keyBias: Bool = false) {
        nHead = heads
        query = Linear(width, width, bias: true)
        key = Linear(width, width, bias: keyBias)
        value = Linear(width, width, bias: true)
        out = Linear(width, width, bias: true)
    }

    func callAsFunction(_ input: MLXArray) -> MLXArray {
        out(scaledDotProductAttention(
            queries: splitHeads(query(input), heads: nHead),
            keys: splitHeads(key(input), heads: nHead),
            values: splitHeads(value(input), heads: nHead)
        ))
    }

    func callAsFunction(
        _ input: MLXArray,
        xa crossInput: MLXArray? = nil,
        kvCache: inout KVCacheEntry?
    ) -> MLXArray {
        let entry: KVCacheEntry = if let crossInput {
            kvCache ?? KVCacheEntry(
                keys: splitHeads(key(crossInput), heads: nHead), values: splitHeads(value(crossInput), heads: nHead)
            )
        } else if let cached = kvCache {
            KVCacheEntry(
                keys: concatenated([cached.keys, splitHeads(key(input), heads: nHead)], axis: 2),
                values: concatenated([cached.values, splitHeads(value(input), heads: nHead)], axis: 2)
            )
        } else {
            KVCacheEntry(keys: splitHeads(key(input), heads: nHead), values: splitHeads(value(input), heads: nHead))
        }
        kvCache = entry
        return out(scaledDotProductAttention(
            queries: splitHeads(query(input), heads: nHead), keys: entry.keys, values: entry.values,
            mask: crossInput == nil && input.dim(1) > 1 ? .causal : .none
        ))
    }
}

final class FairseqMultiHeadAttention: Module, UnaryLayer {
    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "out_proj") var outProj: Linear
    let nHead: Int

    init(width: Int, heads: Int) {
        nHead = heads
        _qProj.wrappedValue = Linear(width, width, bias: true)
        _kProj.wrappedValue = Linear(width, width, bias: true)
        _vProj.wrappedValue = Linear(width, width, bias: true)
        _outProj.wrappedValue = Linear(width, width, bias: true)
    }

    func callAsFunction(_ input: MLXArray) -> MLXArray {
        outProj(scaledDotProductAttention(
            queries: splitHeads(qProj(input), heads: nHead), keys: splitHeads(kProj(input), heads: nHead),
            values: splitHeads(vProj(input), heads: nHead)
        ))
    }
}
