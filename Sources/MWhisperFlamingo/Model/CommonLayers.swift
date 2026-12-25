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
        self._weight.wrappedValue = MLXArray.ones([channels])
        self._bias.wrappedValue = MLXArray.zeros([channels])
        self._runningMean.wrappedValue = MLXArray.zeros([channels])
        self._runningVar.wrappedValue = MLXArray.ones([channels])
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let normalized = (x.asType(.float32) - runningMean.asType(.float32))
            * rsqrt(runningVar.asType(.float32) + eps)
        return (normalized * weight.asType(.float32) + bias.asType(.float32)).asType(x.dtype)
    }
}

final class WhisperMLP: Module, UnaryLayer {
    @ModuleInfo(key: "0") var fc1: Linear
    @ModuleInfo(key: "2") var fc2: Linear

    init(width: Int, hiddenWidth: Int? = nil) {
        let hidden = hiddenWidth ?? (width * 4)
        self._fc1.wrappedValue = Linear(width, hidden)
        self._fc2.wrappedValue = Linear(hidden, width)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        fc2(gelu(fc1(x)))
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
        self.nHead = heads
        self.query = Linear(width, width, bias: true)
        self.key = Linear(width, width, bias: keyBias)
        self.value = Linear(width, width, bias: true)
        self.out = Linear(width, width, bias: true)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        out(scaledDotProductAttention(
            queries: splitHeads(query(x), heads: nHead),
            keys: splitHeads(key(x), heads: nHead),
            values: splitHeads(value(x), heads: nHead)
        ))
    }

    func callAsFunction(
        _ x: MLXArray,
        xa: MLXArray? = nil,
        kvCache: inout KVCacheEntry?
    ) -> MLXArray {
        let kv: KVCacheEntry
        if let crossInput = xa {
            kv = kvCache ?? KVCacheEntry(
                keys: splitHeads(key(crossInput), heads: nHead), values: splitHeads(value(crossInput), heads: nHead)
            )
        } else if let cached = kvCache {
            kv = KVCacheEntry(
                keys: concatenated([cached.keys, splitHeads(key(x), heads: nHead)], axis: 2),
                values: concatenated([cached.values, splitHeads(value(x), heads: nHead)], axis: 2)
            )
        } else {
            kv = KVCacheEntry(keys: splitHeads(key(x), heads: nHead), values: splitHeads(value(x), heads: nHead))
        }
        kvCache = kv
        return out(scaledDotProductAttention(
            queries: splitHeads(query(x), heads: nHead), keys: kv.keys, values: kv.values,
            mask: xa == nil && x.dim(1) > 1 ? .causal : .none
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
        self.nHead = heads
        self._qProj.wrappedValue = Linear(width, width, bias: true)
        self._kProj.wrappedValue = Linear(width, width, bias: true)
        self._vProj.wrappedValue = Linear(width, width, bias: true)
        self._outProj.wrappedValue = Linear(width, width, bias: true)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        outProj(scaledDotProductAttention(
            queries: splitHeads(qProj(x), heads: nHead), keys: splitHeads(kProj(x), heads: nHead),
            values: splitHeads(vProj(x), heads: nHead)
        ))
    }
}
