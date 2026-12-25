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
        let paddedScores = padded(
            scores, widths: [IntOrPair(0), IntOrPair(0), IntOrPair(0), IntOrPair((1, 0))]
        )
        // Row i needs columns T-1-i through 2T-2-i of the relative scores.
        return paddedScores.reshaped(scores.dim(0), scores.dim(1), 2 * count, count)[0..., 0..., 1..., 0...]
            .reshaped(scores.shape)[0..., 0..., 0..., 0 ..< count]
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
    @ModuleInfo(key: "norm_mha") var attentionNorm: LayerNorm
    @ModuleInfo(key: "norm_ff") var feedForwardNorm: LayerNorm
    @ParameterInfo(key: "gamma_mha") var attentionScale: MLXArray
    @ParameterInfo(key: "gamma_ff") var feedForwardScale: MLXArray

    init(_ size: USR2Variant) {
        _selfAttention.wrappedValue = RelativeAttention(size)
        _feedForward.wrappedValue = FeedForward(width: size.width)
        _attentionNorm.wrappedValue = LayerNorm(dimensions: size.width, eps: 1e-12)
        _feedForwardNorm.wrappedValue = LayerNorm(dimensions: size.width, eps: 1e-12)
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
    @ModuleInfo(key: "after_norm") var outputNorm: LayerNorm
    private let width: Int

    init(_ size: USR2Variant) {
        width = size.width
        _valueProjection.wrappedValue = Linear(512, width)
        encoders = (0 ..< size.encoderLayers).map { _ in EncoderBlock(size) }
        _outputNorm.wrappedValue = LayerNorm(dimensions: width, eps: 1e-12)
    }

    func extractFeatures(_ video: MLXArray) -> MLXArray {
        frontend(video.asType(valueProjection.weight.dtype))
    }

    func encodeFromFrontend(_ frontendFeatures: MLXArray) -> MLXArray {
        let count = frontendFeatures.dim(1)
        let projected = valueProjection(frontendFeatures.asType(valueProjection.weight.dtype))
        let features = projected * Float(width).squareRoot()
        let offsets = Float(count - 1) - arange(2 * count - 1, dtype: .float32)
        let relative = positions(offsets, width: width).asType(features.dtype)
        return outputNorm(encoders.reduce(features) { $1($0, relative) })
    }
}

private final class DecoderBlock: Module {
    @ModuleInfo(key: "self_attn") var selfAttention: WhisperMultiHeadAttention
    @ModuleInfo(key: "src_attn") var sourceAttention: WhisperMultiHeadAttention
    @ModuleInfo(key: "feed_forward") var feedForward: FeedForward
    let norm1: LayerNorm
    let norm2: LayerNorm
    let norm3: LayerNorm

    init(_ size: USR2Variant) {
        _selfAttention.wrappedValue = WhisperMultiHeadAttention(width: size.width, heads: size.heads, keyBias: true)
        _sourceAttention.wrappedValue = WhisperMultiHeadAttention(width: size.width, heads: size.heads, keyBias: true)
        _feedForward.wrappedValue = FeedForward(width: size.width)
        norm1 = LayerNorm(dimensions: size.width, eps: 1e-12)
        norm2 = LayerNorm(dimensions: size.width, eps: 1e-12)
        norm3 = LayerNorm(dimensions: size.width, eps: 1e-12)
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
    @ModuleInfo(key: "after_norm") var outputNorm: LayerNorm
    @ModuleInfo(key: "out_layer_v") var classifier: Linear
    private let width: Int

    init(_ size: USR2Variant) {
        width = size.width
        embed = [Embedding(embeddingCount: 1049, dimensions: width)]
        decoders = (0 ..< size.decoderLayers).map { _ in DecoderBlock(size) }
        _outputNorm.wrappedValue = LayerNorm(dimensions: width, eps: 1e-12)
        _classifier.wrappedValue = Linear(width, 1049)
    }

    private func logits(
        _ tokens: MLXArray, memory: MLXArray, positional: MLXArray, cache: inout [DecoderBlockCache]
    ) -> MLXArray {
        var hidden = embed[0](tokens) * Float(width).squareRoot() + positional
        for (index, block) in decoders.enumerated() {
            hidden = block(hidden, memory, &cache[index])
        }
        return classifier(outputNorm(hidden))
    }

    func loss(_ memory: MLXArray, labels: LipDepthLabels) -> MLXArray {
        let count = labels.input.dim(1)
        let positional = positions(arange(count, dtype: .float32), width: width).asType(memory.dtype)
        var cache = Array(repeating: DecoderBlockCache(), count: decoders.count)
        return labels.loss(logits(labels.input, memory: memory, positional: positional, cache: &cache))
    }

    func decode(_ memory: MLXArray, shouldCancel: (() -> Bool)?) throws -> [Int] {
        let limit = memory.dim(1)
        let positional = positions(arange(limit, dtype: .float32), width: width).asType(memory.dtype)
        var cache = Array(repeating: DecoderBlockCache(), count: decoders.count)
        var token = USR2Vocabulary.end
        var tokens = [Int]()
        for step in 0 ..< limit {
            if shouldCancel?() == true { throw CancellationError() }
            let input = MLXArray([Int32(token)]).reshaped(1, 1)
            let position = positional[0..., step ..< (step + 1), 0...]
            let scores = logits(input, memory: memory, positional: position, cache: &cache)
            token = argMax(scores).item(Int.self)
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

    func tokens(_ transcript: String) throws -> [Int] {
        let words = WhisperTextNormalizer.normalize(transcript.replacingOccurrences(of: "’", with: "'"))
        guard !words.isEmpty else { throw LipDepthTrainingError("Enter the words spoken in the recording.") }
        // The bundled unit list has no SentencePiece scores. Prefer the longest matching native unit.
        let ids = Dictionary(uniqueKeysWithValues: units.indices.dropFirst(2).map { (units[$0][...], $0) })
        let maxLength = units.map(\.count).max() ?? 0
        var tokens = [Int]()
        for word in words {
            var remaining = ("▁" + word.uppercased())[...]
            while !remaining.isEmpty {
                var piece = remaining.prefix(maxLength)
                while !piece.isEmpty, ids[piece] == nil { piece.removeLast() }
                guard let id = ids[piece] else {
                    throw LipDepthTrainingError("USR 2.0 cannot encode “\(word)” in the reference.")
                }
                tokens.append(id)
                remaining = remaining.dropFirst(piece.count)
            }
        }
        return tokens
    }
}

final class USR2Model: Module {
    private let encoder: VisualEncoder
    private let decoder: VisualDecoder

    init(_ size: USR2Variant) {
        encoder = VisualEncoder(size)
        decoder = VisualDecoder(size)
    }

    func extractFeatures(_ video: MLXArray) -> MLXArray { encoder.extractFeatures(video) }

    func encodeFromFrontend(_ frontendFeatures: MLXArray) -> MLXArray {
        encoder.encodeFromFrontend(frontendFeatures)
    }

    func loss(_ frontendFeatures: MLXArray, labels: LipDepthLabels) -> MLXArray {
        decoder.loss(encodeFromFrontend(frontendFeatures), labels: labels)
    }

    func decode(_ memory: MLXArray, shouldCancel: (() -> Bool)?) throws -> [Int] {
        try decoder.decode(memory, shouldCancel: shouldCancel)
    }
}
