import Foundation
import MLX
import MLXNN

public enum USR2Variant: String, CaseIterable, Sendable {
    case basePlus = "usr2-baseplus-vsr"
    case huge = "usr2-huge-vsr"

    public var name: String { self == .basePlus ? "USR 2.0 Base+" : "USR 2.0 Huge" }
    public var filename: String {
        self == .basePlus ? "usr2-baseplus-fp16.safetensors" : "usr2-huge-fp16.safetensors"
    }
    var width: Int { self == .basePlus ? 768 : 1280 }
    var heads: Int { self == .basePlus ? 12 : 16 }
    var encoderLayers: Int { self == .basePlus ? 12 : 32 }
    var decoderLayers: Int { self == .basePlus ? 6 : 9 }

    static func infer(from shapes: [String: [Int]]) throws -> Self {
        guard let variant = allCases.first(where: { size in
            shapes["encoder.linear_v.weight"] == [size.width, 512]
                && shapes["encoder.encoders.0.self_attn.pos_bias_u"] == [size.heads, size.width / size.heads]
                && shapes["decoder.out_layer_v.weight"] == [1049, size.width]
        }) else {
            throw ConverterError.unexpectedKeyFormat("Expected USR 2.0 Base+ or Huge fine-tuned weights")
        }
        return variant
    }
}

private func positions(_ indices: MLXArray, width: Int) -> MLXArray {
    let frequencies = exp(arange(width / 2, dtype: .float32) * (-log(Float(10000)) * 2 / Float(width)))
    let angles = indices.reshaped(-1, 1) * frequencies
    return stacked([sin(angles), cos(angles)], axis: -1).reshaped(1, -1, width)
}

private final class FeedForward: Module, UnaryLayer {
    @ModuleInfo(key: "w_1") var expand: Linear
    @ModuleInfo(key: "w_2") var contract: Linear

    init(width: Int) {
        _expand.wrappedValue = Linear(width, width * 4)
        _contract.wrappedValue = Linear(width * 4, width)
    }

    func callAsFunction(_ input: MLXArray) -> MLXArray {
        contract(relu(expand(input)))
    }
}

final class RelativeAttention: Module {
    @ModuleInfo(key: "linear_q") var queryProjection: Linear
    @ModuleInfo(key: "linear_k") var keyProjection: Linear
    @ModuleInfo(key: "linear_v") var valueProjection: Linear
    @ModuleInfo(key: "linear_pos") var positionProjection: Linear
    @ModuleInfo(key: "linear_out") var outputProjection: Linear
    @ParameterInfo(key: "pos_bias_u") var contentBias: MLXArray
    @ParameterInfo(key: "pos_bias_v") var positionBias: MLXArray
    private let heads: Int
    private let headSize: Int

    init(_ size: USR2Variant) {
        let width = size.width
        heads = size.heads
        headSize = width / heads
        _queryProjection.wrappedValue = Linear(width, width)
        _keyProjection.wrappedValue = Linear(width, width)
        _valueProjection.wrappedValue = Linear(width, width)
        _positionProjection.wrappedValue = Linear(width, width, bias: false)
        _outputProjection.wrappedValue = Linear(width, width)
        _contentBias.wrappedValue = MLXArray.zeros([heads, headSize])
        _positionBias.wrappedValue = MLXArray.zeros([heads, headSize])
    }

    static func shift(_ scores: MLXArray) -> MLXArray {
        let count = scores.dim(2)
        let zero = MLXArray.zeros([scores.dim(0), scores.dim(1), count, 1], dtype: scores.dtype)
        let padded = concatenated([zero, scores], axis: -1)
        // Row i needs columns T-1-i through 2T-2-i of the relative scores.
        return padded.reshaped(scores.dim(0), scores.dim(1), 2 * count, count)[0..., 0..., 1..., 0...]
            .reshaped(scores.shape)[0..., 0..., 0..., 0..<count]
    }

    func callAsFunction(_ input: MLXArray, positions: MLXArray) -> MLXArray {
        let query = queryProjection(input).reshaped(1, -1, heads, headSize)
        let key = keyProjection(input).reshaped(1, -1, heads, headSize).transposed(0, 2, 3, 1)
        let pos = positionProjection(positions).reshaped(1, -1, heads, headSize).transposed(0, 2, 3, 1)
        let value = valueProjection(input).reshaped(1, -1, heads, headSize).transposed(0, 2, 1, 3)
        let content = matmul((query + contentBias).transposed(0, 2, 1, 3), key)
        let relative = matmul((query + positionBias).transposed(0, 2, 1, 3), pos)
        let scores = (content + Self.shift(relative)) / Float(headSize).squareRoot()
        let weights = softmax(scores.asType(.float32), axis: -1).asType(value.dtype)
        return outputProjection(matmul(weights, value).transposed(0, 2, 1, 3).reshaped(input.shape))
    }
}

private final class EncoderBlock: Module {
    @ModuleInfo(key: "self_attn") var selfAttention: RelativeAttention
    @ModuleInfo(key: "feed_forward") var feedForward: FeedForward
    @ModuleInfo(key: "norm_mha") var attentionNorm: Float32LayerNorm
    @ModuleInfo(key: "norm_ff") var feedForwardNorm: Float32LayerNorm
    @ParameterInfo(key: "gamma_mha") var attentionScale: MLXArray
    @ParameterInfo(key: "gamma_ff") var feedForwardScale: MLXArray

    init(_ size: USR2Variant) {
        _selfAttention.wrappedValue = RelativeAttention(size)
        _feedForward.wrappedValue = FeedForward(width: size.width)
        _attentionNorm.wrappedValue = Float32LayerNorm(size.width, eps: 1e-12)
        _feedForwardNorm.wrappedValue = Float32LayerNorm(size.width, eps: 1e-12)
        _attentionScale.wrappedValue = MLXArray.ones([size.width])
        _feedForwardScale.wrappedValue = MLXArray.ones([size.width])
    }

    func callAsFunction(_ input: MLXArray, _ positions: MLXArray) -> MLXArray {
        let hidden = input + attentionScale * selfAttention(attentionNorm(input), positions: positions)
        return hidden + feedForwardScale * feedForward(feedForwardNorm(hidden))
    }
}

private final class VisualEncoder: Module {
    @ModuleInfo(key: "frontend_v") var frontend = ResEncoder(swish: true)
    @ModuleInfo(key: "linear_v") var valueProjection: Linear
    let encoders: [EncoderBlock]
    @ModuleInfo(key: "after_norm") var outputNorm: Float32LayerNorm
    private let width: Int

    init(_ size: USR2Variant) {
        width = size.width
        _valueProjection.wrappedValue = Linear(512, width)
        encoders = (0..<size.encoderLayers).map { _ in EncoderBlock(size) }
        _outputNorm.wrappedValue = Float32LayerNorm(width, eps: 1e-12)
    }

    func callAsFunction(_ video: MLXArray) -> MLXArray {
        encodeFromFrontend(frontend(video.asType(valueProjection.weight.dtype)))
    }

    func encodeFromFrontend(_ frontendFeatures: MLXArray) -> MLXArray {
        let count = frontendFeatures.dim(1)
        let features = valueProjection(frontendFeatures.asType(valueProjection.weight.dtype)) * Float(width).squareRoot()
        let offsets = Float(count - 1) - arange(2 * count - 1, dtype: .float32)
        let relative = positions(offsets, width: width).asType(features.dtype)
        return outputNorm(encoders.reduce(features) { $1($0, relative) })
    }
}

private final class DecoderBlock: Module {
    @ModuleInfo(key: "self_attn") var selfAttention: WhisperMultiHeadAttention
    @ModuleInfo(key: "src_attn") var sourceAttention: WhisperMultiHeadAttention
    @ModuleInfo(key: "feed_forward") var feedForward: FeedForward
    let norm1: Float32LayerNorm
    let norm2: Float32LayerNorm
    let norm3: Float32LayerNorm

    init(_ size: USR2Variant) {
        _selfAttention.wrappedValue = WhisperMultiHeadAttention(width: size.width, heads: size.heads, keyBias: true)
        _sourceAttention.wrappedValue = WhisperMultiHeadAttention(width: size.width, heads: size.heads, keyBias: true)
        _feedForward.wrappedValue = FeedForward(width: size.width)
        norm1 = Float32LayerNorm(size.width, eps: 1e-12)
        norm2 = Float32LayerNorm(size.width, eps: 1e-12)
        norm3 = Float32LayerNorm(size.width, eps: 1e-12)
    }

    func callAsFunction(_ input: MLXArray, _ memory: MLXArray, _ cache: inout DecoderBlockCache) -> MLXArray {
        let hidden = input + selfAttention(norm1(input), kvCache: &cache.selfKV)
        let fused = hidden + sourceAttention(norm2(hidden), xa: memory, kvCache: &cache.crossKV)
        return fused + feedForward(norm3(fused))
    }
}

private final class VisualDecoder: Module {
    let embed: [Embedding]
    let decoders: [DecoderBlock]
    @ModuleInfo(key: "after_norm") var outputNorm: Float32LayerNorm
    @ModuleInfo(key: "out_layer_v") var classifier: Linear
    private let width: Int

    init(_ size: USR2Variant) {
        width = size.width
        embed = [Embedding(embeddingCount: 1049, dimensions: width)]
        decoders = (0..<size.decoderLayers).map { _ in DecoderBlock(size) }
        _outputNorm.wrappedValue = Float32LayerNorm(width, eps: 1e-12)
        _classifier.wrappedValue = Linear(width, 1049)
    }

    func decode(_ memory: MLXArray, shouldCancel: (() -> Bool)?) throws -> [Int] {
        let limit = memory.dim(1)
        let positional = positions(arange(limit, dtype: .float32), width: width).asType(memory.dtype)
        var cache = Array(repeating: DecoderBlockCache(), count: decoders.count)
        var token = USR2Vocabulary.end
        var tokens = [Int]()
        for step in 0..<limit {
            if shouldCancel?() == true { throw CancellationError() }
            var hidden = embed[0](MLXArray([Int32(token)]).reshaped(1, 1)) * Float(width).squareRoot()
            hidden += positional[0..., step..<(step + 1), 0...]
            for (index, block) in decoders.enumerated() {
                hidden = block(hidden, memory, &cache[index])
            }
            token = argMax(classifier(outputNorm(hidden))).item(Int.self)
            if token == USR2Vocabulary.end { break }
            tokens.append(token)
        }
        return tokens
    }
}

struct USR2Vocabulary {
    static let end = 1048
    private let units: [String]

    init() throws {
        guard let file = Bundle.module.url(forResource: "usr2-units", withExtension: "txt") else {
            throw CocoaError(.fileNoSuchFile)
        }
        let lines = try String(contentsOf: file, encoding: .utf8).split(whereSeparator: \.isNewline)
        units = [""] + lines.map { String($0.prefix(while: { !$0.isWhitespace })) }
        guard units.count == Self.end else { throw CocoaError(.fileReadCorruptFile) }
    }

    func text(_ tokens: [Int]) -> String {
        tokens.prefix { $0 != Self.end }.map { units[$0] }.joined()
            .replacingOccurrences(of: "▁", with: " ").trimmingCharacters(in: .whitespaces)
    }
}

final class USR2Model: Module {
    private let encoder: VisualEncoder
    private let decoder: VisualDecoder

    init(_ size: USR2Variant) {
        encoder = VisualEncoder(size)
        decoder = VisualDecoder(size)
    }

    static func visualKey(_ source: String) -> String? {
        let prefix = "_orig_mod.model.backbone."
        guard source.hasPrefix(prefix) else { return nil }
        let key = String(source.dropFirst(prefix.count))
        guard ["encoder.frontend_v.", "encoder.linear_v.", "encoder.encoders.", "encoder.after_norm.",
               "decoder.embed.", "decoder.decoders.", "decoder.after_norm.", "decoder.out_layer_v."]
            .contains(where: key.hasPrefix) else { return nil }
        guard key.hasPrefix("decoder.decoders.") else { return key }
        return key.replacingOccurrences(of: ".linear_q.", with: ".query.")
            .replacingOccurrences(of: ".linear_k.", with: ".key.")
            .replacingOccurrences(of: ".linear_v.", with: ".value.")
            .replacingOccurrences(of: ".linear_out.", with: ".out.")
    }

    func encode(_ video: MLXArray) -> MLXArray { encoder(video) }

    func encodeFromFrontend(_ frontendFeatures: MLXArray) -> MLXArray {
        encoder.encodeFromFrontend(frontendFeatures)
    }

    func decode(_ memory: MLXArray, shouldCancel: (() -> Bool)?) throws -> [Int] {
        try decoder.decode(memory, shouldCancel: shouldCancel)
    }
}
