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
        attn = WhisperMultiHeadAttention(width: width, heads: heads)
        _attnLn.wrappedValue = LayerNorm(dimensions: width)
        _crossAttn.wrappedValue = WhisperMultiHeadAttention(width: width, heads: heads)
        _crossAttnLn.wrappedValue = LayerNorm(dimensions: width)
        mlp = WhisperMLP(width: width)
        _mlpLn.wrappedValue = LayerNorm(dimensions: width)

        _gatedXAttn.wrappedValue = WhisperMultiHeadAttention(width: width, heads: heads)
        _gatedXAttnLn.wrappedValue = LayerNorm(dimensions: width)
        _attnGate.wrappedValue = MLXArray.zeros([1])
        _ffLn.wrappedValue = LayerNorm(dimensions: width)
        ff = WhisperMLP(width: width)
        _ffGate.wrappedValue = MLXArray.zeros([1])
    }

    func callAsFunction(
        _ input: MLXArray,
        xa audio: MLXArray,
        xv visual: MLXArray?,
        cache: inout DecoderBlockCache
    ) -> MLXArray {
        var hidden = input
        if let visual {
            let attentionScale = tanh(attnGate.asType(.float32)).asType(hidden.dtype)
            hidden += gatedXAttn(gatedXAttnLn(hidden), xa: visual, kvCache: &cache.gatedCrossKV) * attentionScale
            let feedForwardScale = tanh(ffGate.asType(.float32)).asType(hidden.dtype)
            hidden += ff(ffLn(hidden)) * feedForwardScale
        }
        hidden += attn(attnLn(hidden), kvCache: &cache.selfKV)
        hidden += crossAttn(crossAttnLn(hidden), xa: audio, kvCache: &cache.crossKV)
        hidden += mlp(mlpLn(hidden))
        return hidden
    }
}

final class FlamingoTextDecoder: Module {
    @ModuleInfo(key: "token_embedding") var tokenEmbedding: Embedding
    @ParameterInfo(key: "positional_embedding") var positionalEmbedding: MLXArray
    let blocks: [FlamingoDecoderBlock]
    @ModuleInfo(key: "ln") var finalNorm: LayerNorm

    init(config: WhisperFlamingoConfig) {
        let width = config.nTextState
        _tokenEmbedding.wrappedValue = Embedding(embeddingCount: config.nVocab, dimensions: width)
        _positionalEmbedding.wrappedValue = MLXArray.zeros([config.nTextCtx, width])
        blocks = (0 ..< config.nTextLayer).map { _ in
            FlamingoDecoderBlock(width: width, heads: config.nTextHead)
        }
        _finalNorm.wrappedValue = LayerNorm(dimensions: width)
    }

    func emptyCache() -> [DecoderBlockCache] {
        Array(repeating: DecoderBlockCache(), count: blocks.count)
    }

    func callAsFunction(
        tokens: MLXArray,
        xa audio: MLXArray,
        xv visual: MLXArray?,
        cache: inout [DecoderBlockCache]
    ) -> MLXArray {
        let offset = cache.first?.selfKV?.keys.dim(2) ?? 0
        let seqLen = tokens.dim(1)
        var hidden = (tokenEmbedding(tokens) + positionalEmbedding[offset ..< (offset + seqLen), 0...])
            .asType(audio.dtype)

        for index in blocks.indices {
            hidden = blocks[index](hidden, xa: audio, xv: visual, cache: &cache[index])
        }
        return tokenEmbedding.asLinear(finalNorm(hidden)).asType(.float32)
    }

    func gateTanhValues() -> [(layer: Int, attnGateTanh: Float, ffGateTanh: Float)] {
        guard !blocks.isEmpty else { return [] }
        let flat = tanh(
            stacked(blocks.flatMap { [$0.attnGate.reshaped(1), $0.ffGate.reshaped(1)] }).asType(.float32)
        ).asArray(Float.self)
        return blocks.indices.map { index in
            (layer: index, attnGateTanh: flat[index * 2], ffGateTanh: flat[index * 2 + 1])
        }
    }
}
