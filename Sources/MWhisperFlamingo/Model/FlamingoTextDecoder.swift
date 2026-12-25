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
    @ModuleInfo(key: "attn_ln") var attnLn: LayerNorm
    @ModuleInfo(key: "cross_attn") var crossAttn: WhisperMultiHeadAttention
    @ModuleInfo(key: "cross_attn_ln") var crossAttnLn: LayerNorm
    let mlp: WhisperMLP
    @ModuleInfo(key: "mlp_ln") var mlpLn: LayerNorm

    @ModuleInfo(key: "gated_x_attn") var gatedXAttn: WhisperMultiHeadAttention
    @ModuleInfo(key: "gated_x_attn_ln") var gatedXAttnLn: LayerNorm
    @ParameterInfo(key: "attn_gate") var attnGate: MLXArray
    @ModuleInfo(key: "ff_ln") var ffLn: LayerNorm
    let ff: WhisperMLP
    @ParameterInfo(key: "ff_gate") var ffGate: MLXArray

    init(width: Int, heads: Int) {
        self.attn = WhisperMultiHeadAttention(width: width, heads: heads)
        self._attnLn.wrappedValue = LayerNorm(dimensions: width)
        self._crossAttn.wrappedValue = WhisperMultiHeadAttention(width: width, heads: heads)
        self._crossAttnLn.wrappedValue = LayerNorm(dimensions: width)
        self.mlp = WhisperMLP(width: width)
        self._mlpLn.wrappedValue = LayerNorm(dimensions: width)

        self._gatedXAttn.wrappedValue = WhisperMultiHeadAttention(width: width, heads: heads)
        self._gatedXAttnLn.wrappedValue = LayerNorm(dimensions: width)
        self._attnGate.wrappedValue = MLXArray.zeros([1])
        self._ffLn.wrappedValue = LayerNorm(dimensions: width)
        self.ff = WhisperMLP(width: width)
        self._ffGate.wrappedValue = MLXArray.zeros([1])
    }

    func callAsFunction(
        _ x: MLXArray,
        xa: MLXArray,
        xv: MLXArray?,
        cache: inout DecoderBlockCache
    ) -> MLXArray {
        var h = x
        if let xv {
            let aGate = tanh(attnGate.asType(.float32)).asType(h.dtype)
            h = h + gatedXAttn(gatedXAttnLn(h), xa: xv, kvCache: &cache.gatedCrossKV) * aGate
            let fGate = tanh(ffGate.asType(.float32)).asType(h.dtype)
            h = h + ff(ffLn(h)) * fGate
        }
        h = h + attn(attnLn(h), kvCache: &cache.selfKV)
        h = h + crossAttn(crossAttnLn(h), xa: xa, kvCache: &cache.crossKV)
        h = h + mlp(mlpLn(h))
        return h
    }

    var attnGateTanh: Float { Self.scalarTanh(attnGate) }

    var ffGateTanh: Float { Self.scalarTanh(ffGate) }

    private static func scalarTanh(_ gate: MLXArray) -> Float {
        Float(Foundation.tanh(Double(gate.item(Float.self))))
    }
}

final class FlamingoTextDecoder: Module {
    @ModuleInfo(key: "token_embedding") var tokenEmbedding: Embedding
    @ParameterInfo(key: "positional_embedding") var positionalEmbedding: MLXArray
    let blocks: [FlamingoDecoderBlock]
    let ln: LayerNorm

    init(config: WhisperFlamingoConfig) {
        let d = config.nTextState
        self._tokenEmbedding.wrappedValue = Embedding(embeddingCount: config.nVocab, dimensions: d)
        self._positionalEmbedding.wrappedValue = MLXArray.zeros([config.nTextCtx, d])
        self.blocks = (0..<config.nTextLayer).map { _ in
            FlamingoDecoderBlock(width: d, heads: config.nTextHead)
        }
        self.ln = LayerNorm(dimensions: d)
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

        for i in blocks.indices {
            x = blocks[i](x, xa: xa, xv: xv, cache: &cache[i])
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
