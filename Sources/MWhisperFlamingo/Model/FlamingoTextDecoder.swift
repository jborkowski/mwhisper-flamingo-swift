import Foundation
import MLX
import MLXNN

struct DecoderBlockCache {
    var selfKV: KVCacheEntry?
    var crossKV: KVCacheEntry?
    var gatedCrossKV: KVCacheEntry?
}

final class FlamingoDecoderBlock: Module {
    let attn: WhisperMultiHeadAttention
    @ModuleInfo(key: "attn_ln") var attnLn: Float32LayerNorm
    @ModuleInfo(key: "cross_attn") var crossAttn: WhisperMultiHeadAttention
    @ModuleInfo(key: "cross_attn_ln") var crossAttnLn: Float32LayerNorm
    let mlp: WhisperMLP
    @ModuleInfo(key: "mlp_ln") var mlpLn: Float32LayerNorm

    @ModuleInfo(key: "gated_x_attn") var gatedXAttn: WhisperMultiHeadAttention
    @ModuleInfo(key: "gated_x_attn_ln") var gatedXAttnLn: Float32LayerNorm
    @ParameterInfo(key: "attn_gate") var attnGate: MLXArray
    @ModuleInfo(key: "ff_ln") var ffLn: Float32LayerNorm
    let ff: WhisperMLP
    @ParameterInfo(key: "ff_gate") var ffGate: MLXArray

    init(width: Int, heads: Int) {
        self.attn = WhisperMultiHeadAttention(width: width, heads: heads)
        self._attnLn.wrappedValue = Float32LayerNorm(width)
        self._crossAttn.wrappedValue = WhisperMultiHeadAttention(width: width, heads: heads)
        self._crossAttnLn.wrappedValue = Float32LayerNorm(width)
        self.mlp = WhisperMLP(width: width)
        self._mlpLn.wrappedValue = Float32LayerNorm(width)

        self._gatedXAttn.wrappedValue = WhisperMultiHeadAttention(width: width, heads: heads)
        self._gatedXAttnLn.wrappedValue = Float32LayerNorm(width)
        self._attnGate.wrappedValue = MLXArray.zeros([1])
        self._ffLn.wrappedValue = Float32LayerNorm(width)
        self.ff = WhisperMLP(width: width)
        self._ffGate.wrappedValue = MLXArray.zeros([1])
    }

    func callAsFunction(
        _ x: MLXArray,
        xa: MLXArray,
        xv: MLXArray?,
        causalMask: MLXArray?,
        cache: inout DecoderBlockCache
    ) -> MLXArray {
        var h = x
        if let xv {
            let aGate = tanh(attnGate.asType(.float32)).asType(h.dtype)
            h = h + gatedXAttn(gatedXAttnLn(h), xa: xv, mask: nil, kvCache: &cache.gatedCrossKV) * aGate
            let fGate = tanh(ffGate.asType(.float32)).asType(h.dtype)
            h = h + ff(ffLn(h)) * fGate
        }
        h = h + attn(attnLn(h), xa: nil, mask: causalMask, kvCache: &cache.selfKV)
        h = h + crossAttn(crossAttnLn(h), xa: xa, mask: nil, kvCache: &cache.crossKV)
        h = h + mlp(mlpLn(h))
        return h
    }

    var attnGateTanh: Float { Self.scalarTanh(attnGate) }

    var ffGateTanh: Float { Self.scalarTanh(ffGate) }

    private static func scalarTanh(_ gate: MLXArray) -> Float {
        Float(Foundation.tanh(Double(gate.asType(.float32).asArray(Float.self).first ?? 0)))
    }
}

final class FlamingoTextDecoder: Module {
    @ModuleInfo(key: "token_embedding") var tokenEmbedding: Embedding
    @ParameterInfo(key: "positional_embedding") var positionalEmbedding: MLXArray
    let blocks: [FlamingoDecoderBlock]
    let ln: Float32LayerNorm

    init(config: WhisperFlamingoConfig) {
        let d = config.nTextState
        self._tokenEmbedding.wrappedValue = Embedding(embeddingCount: config.nVocab, dimensions: d)
        self._positionalEmbedding.wrappedValue = MLXArray.zeros([config.nTextCtx, d])
        self.blocks = (0..<config.nTextLayer).map { _ in
            FlamingoDecoderBlock(width: d, heads: config.nTextHead)
        }
        self.ln = Float32LayerNorm(d)
    }

    private static func makeCausalMask(length: Int) -> MLXArray {
        var mask = [Float](repeating: 0, count: length * length)
        for row in 0..<length {
            for col in (row + 1)..<length {
                mask[row * length + col] = -.infinity
            }
        }
        return MLXArray(mask, [length, length])
    }

    func emptyCache() -> [DecoderBlockCache] {
        Array(repeating: DecoderBlockCache(), count: blocks.count)
    }

    func callAsFunction(
        tokens: MLXArray,
        xa: MLXArray,
        xv: MLXArray?,
        cache: inout [DecoderBlockCache]
    ) -> MLXArray {
        let offset = cache.first?.selfKV?.keys.dim(1) ?? 0
        let seqLen = tokens.dim(1)
        var x = (tokenEmbedding(tokens) + positionalEmbedding[offset..<(offset + seqLen), 0...]).asType(xa.dtype)

        let mask: MLXArray? = (seqLen > 1) ? Self.makeCausalMask(length: seqLen) : nil
        for i in blocks.indices {
            x = blocks[i](x, xa: xa, xv: xv, causalMask: mask, cache: &cache[i])
        }
        x = ln(x)
        return matmul(x, tokenEmbedding.weight.transposed()).asType(.float32)
    }

    func gateTanhValues() -> [(layer: Int, attnGateTanh: Float, ffGateTanh: Float)] {
        blocks.enumerated().map { idx, block in
            (layer: idx, attnGateTanh: block.attnGateTanh, ffGateTanh: block.ffGateTanh)
        }
    }
}
