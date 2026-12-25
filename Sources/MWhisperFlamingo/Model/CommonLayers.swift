import MLX
import MLXNN

final class Float32LayerNorm: Module, UnaryLayer {
    let weight: MLXArray
    let bias: MLXArray
    let eps: Float

    init(_ width: Int, eps: Float = 1e-5) {
        self.weight = MLXArray.ones([width])
        self.bias = MLXArray.zeros([width])
        self.eps = eps
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        MLXFast.layerNorm(
            x.asType(.float32),
            weight: weight.asType(.float32),
            bias: bias.asType(.float32),
            eps: eps
        ).asType(x.dtype)
    }
}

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
        let xf = x.asType(.float32)
        let mean = runningMean.asType(.float32)
        let variance = runningVar.asType(.float32)
        let w = weight.asType(.float32)
        let b = bias.asType(.float32)
        let normalized = (xf - mean) * rsqrt(variance + eps)
        return (normalized * w + b).asType(x.dtype)
    }
}

final class PReLULayer: Module, UnaryLayer {
    let weight: MLXArray

    init(_ channels: Int) {
        self.weight = MLXArray.ones([channels]) * Float(0.25)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        MLXNN.prelu(x, alpha: weight.asType(x.dtype))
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

private func scaledDotProductAttention(
    query: MLXArray,
    key: MLXArray,
    value: MLXArray,
    nHead: Int,
    mask: MLXArray? = nil
) -> MLXArray {
    let batch = query.dim(0)
    let qLen = query.dim(1)
    let width = query.dim(2)
    let kLen = key.dim(1)
    let headDim = width / nHead
    let scale = 1.0 / Float(headDim).squareRoot().squareRoot()

    let q = query.reshaped(batch, qLen, nHead, headDim).transposed(0, 2, 1, 3) * scale
    let k = key.reshaped(batch, kLen, nHead, headDim).transposed(0, 2, 3, 1) * scale
    let v = value.reshaped(batch, kLen, nHead, headDim).transposed(0, 2, 1, 3)

    var qk = matmul(q, k).asType(.float32)
    if let mask {
        qk = qk + mask.asType(.float32)
    }
    let weights = softmax(qk, axis: -1).asType(v.dtype)
    return matmul(weights, v).transposed(0, 2, 1, 3).reshaped(batch, qLen, width)
}

final class WhisperMultiHeadAttention: Module {
    let query: Linear
    let key: Linear
    let value: Linear
    let out: Linear
    let nHead: Int

    init(width: Int, heads: Int) {
        self.nHead = heads
        self.query = Linear(width, width, bias: true)
        self.key = Linear(width, width, bias: false)
        self.value = Linear(width, width, bias: true)
        self.out = Linear(width, width, bias: true)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        out(scaledDotProductAttention(query: query(x), key: key(x), value: value(x), nHead: nHead))
    }

    func callAsFunction(
        _ x: MLXArray,
        xa: MLXArray? = nil,
        mask: MLXArray? = nil,
        kvCache: inout KVCacheEntry?
    ) -> MLXArray {
        let kv: KVCacheEntry
        if let xa {
            if let cached = kvCache {
                kv = cached
            } else {
                kv = KVCacheEntry(keys: key(xa), values: value(xa))
            }
        } else if let cached = kvCache {
            kv = KVCacheEntry(
                keys: concatenated([cached.keys, key(x)], axis: 1),
                values: concatenated([cached.values, value(x)], axis: 1)
            )
        } else {
            kv = KVCacheEntry(keys: key(x), values: value(x))
        }
        kvCache = kv
        let q = query(x)
        return out(scaledDotProductAttention(query: q, key: kv.keys, value: kv.values, nHead: nHead, mask: mask))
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
        outProj(scaledDotProductAttention(query: qProj(x), key: kProj(x), value: vProj(x), nHead: nHead))
    }
}
