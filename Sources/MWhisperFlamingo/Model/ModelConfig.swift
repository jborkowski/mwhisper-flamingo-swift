import Foundation

public enum ModelConfigError: Error, CustomStringConvertible {
    case missingRequiredTensor(String)
    case invalidTensorShape(tensor: String, shape: [Int], expected: String)

    public var description: String {
        switch self {
        case .missingRequiredTensor(let key):
            return "Cannot infer model config: missing required tensor '\(key)'"
        case .invalidTensorShape(let tensor, let shape, let expected):
            return "Cannot infer model config: tensor '\(tensor)' has shape \(shape), expected \(expected)"
        }
    }
}

public struct WhisperFlamingoConfig: Sendable, Equatable {
    public static let small = WhisperFlamingoConfig()

    public static let medium = WhisperFlamingoConfig(
        nAudioState: 1024, nAudioHead: 16, nAudioLayer: 24,
        nTextState: 1024, nTextHead: 16, nTextLayer: 24
    )

    public static let largeV2 = WhisperFlamingoConfig(
        nAudioState: 1280, nAudioHead: 20, nAudioLayer: 32,
        nTextState: 1280, nTextHead: 20, nTextLayer: 32
    )

    public let nMels: Int
    public let nAudioCtx: Int
    public let nAudioState: Int
    public let nAudioHead: Int
    public let nAudioLayer: Int
    public let nVocab: Int
    public let nTextCtx: Int
    public let nTextState: Int
    public let nTextHead: Int
    public let nTextLayer: Int
    public let nVideoState: Int
    public let nVideoHead: Int
    public let nVideoLayer: Int
    public let videoFeatureDim: Int
    public let videoLayerNormDim: Int
    public let layerNormFirst: Bool

    public init(
        nMels: Int = 80,
        nAudioCtx: Int = 1500,
        nAudioState: Int = 768,
        nAudioHead: Int = 12,
        nAudioLayer: Int = 12,
        nVocab: Int = 51865,
        nTextCtx: Int = 448,
        nTextState: Int = 768,
        nTextHead: Int = 12,
        nTextLayer: Int = 12,
        nVideoState: Int = 1024,
        nVideoHead: Int = 16,
        nVideoLayer: Int = 24,
        videoFeatureDim: Int? = nil,
        videoLayerNormDim: Int? = nil,
        layerNormFirst: Bool = true
    ) {
        let resolvedFeatureDim = videoFeatureDim ?? nVideoState
        let resolvedLayerNormDim = videoLayerNormDim ?? (resolvedFeatureDim * 2)
        precondition(nAudioHead > 0 && nAudioState % nAudioHead == 0)
        precondition(nTextHead > 0 && nTextState % nTextHead == 0)
        precondition(nVideoHead > 0 && nVideoState % nVideoHead == 0)
        precondition(nVideoState % 16 == 0)
        precondition(resolvedFeatureDim > 0 && resolvedLayerNormDim >= resolvedFeatureDim)
        self.nMels = nMels
        self.nAudioCtx = nAudioCtx
        self.nAudioState = nAudioState
        self.nAudioHead = nAudioHead
        self.nAudioLayer = nAudioLayer
        self.nVocab = nVocab
        self.nTextCtx = nTextCtx
        self.nTextState = nTextState
        self.nTextHead = nTextHead
        self.nTextLayer = nTextLayer
        self.nVideoState = nVideoState
        self.nVideoHead = nVideoHead
        self.nVideoLayer = nVideoLayer
        self.videoFeatureDim = resolvedFeatureDim
        self.videoLayerNormDim = resolvedLayerNormDim
        self.layerNormFirst = layerNormFirst
    }

    public var presetName: String {
        if self == .small { return "small" }
        if self == .medium { return "medium" }
        if self == .largeV2 { return "large-v2" }
        return "custom"
    }

    public var summary: String {
        "\(presetName) (audio=\(nAudioState)/\(nAudioHead)H/\(nAudioLayer)L, " +
        "text=\(nTextState)/\(nTextHead)H/\(nTextLayer)L, " +
        "video=\(nVideoState)/\(nVideoHead)H/\(nVideoLayer)L, " +
        "vln=\(videoLayerNormDim), lnFirst=\(layerNormFirst))"
    }

    public func metadataDictionary() -> [String: String] {
        [
            "model_preset": presetName,
            "n_mels": String(nMels),
            "n_audio_ctx": String(nAudioCtx),
            "n_audio_state": String(nAudioState),
            "n_audio_head": String(nAudioHead),
            "n_audio_layer": String(nAudioLayer),
            "n_vocab": String(nVocab),
            "n_text_ctx": String(nTextCtx),
            "n_text_state": String(nTextState),
            "n_text_head": String(nTextHead),
            "n_text_layer": String(nTextLayer),
            "n_video_state": String(nVideoState),
            "n_video_head": String(nVideoHead),
            "n_video_layer": String(nVideoLayer),
            "video_feature_dim": String(videoFeatureDim),
            "video_layer_norm_dim": String(videoLayerNormDim),
            "layer_norm_first": layerNormFirst ? "true" : "false",
        ]
    }

    /// Infers full Whisper-Flamingo architecture dimensions from checkpoint tensor shapes
    /// (supporting both PyTorch NCHW/OIK and exported MLX OHWI/OKI layouts).
    public static func infer(
        fromTensorShapes shapes: [String: [Int]],
        metadata: [String: String] = [:],
        isPyTorchLayout: Bool = false
    ) throws -> WhisperFlamingoConfig {
        let conv1Name = "encoder.conv1.weight"
        let conv1Expected = isPyTorchLayout ? "[nAudioState, nMels, 3]" : "[nAudioState, 3, nMels]"
        let conv1Shape = try requireShape(shapes, conv1Name, rank: 3, expected: conv1Expected)
        let (kernelAxis, melsAxis) = isPyTorchLayout ? (2, 1) : (1, 2)
        guard conv1Shape[kernelAxis] == 3 else {
            throw ModelConfigError.invalidTensorShape(tensor: conv1Name, shape: conv1Shape, expected: conv1Expected)
        }
        let nMels = conv1Shape[melsAxis]

        let encPosShape = try requireShape(
            shapes, "encoder.positional_embedding", rank: 2, expected: "[nAudioCtx, nAudioState]")
        let nAudioCtx = encPosShape[0]
        let nAudioState = encPosShape[1]

        let nAudioLayer = countLayerIndices(in: shapes, prefix: "encoder.blocks.")
        guard nAudioLayer > 0 else {
            throw ModelConfigError.missingRequiredTensor("encoder.blocks.0.*")
        }
        let nAudioHead = try resolveHeads(
            state: nAudioState,
            metadata: metadata,
            keys: ["n_audio_head", "hp.n_audio_head"],
            label: "nAudioHead"
        )

        let tokEmbShape = try requireShape(
            shapes, "decoder.token_embedding.weight", rank: 2, expected: "[nVocab, nTextState]")
        let nVocab = tokEmbShape[0]
        let nTextState = tokEmbShape[1]

        let decPosShape = try requireShape(
            shapes, "decoder.positional_embedding", rank: 2, expected: "[nTextCtx, nTextState]")
        let nTextCtx = decPosShape[0]

        let nTextLayer = countLayerIndices(in: shapes, prefix: "decoder.blocks.")
        guard nTextLayer > 0 else {
            throw ModelConfigError.missingRequiredTensor("decoder.blocks.0.*")
        }
        let nTextHead = try resolveHeads(
            state: nTextState,
            metadata: metadata,
            keys: ["n_text_head", "hp.n_text_head"],
            label: "nTextHead"
        )

        let nestedVideoPrefix = "encoder.video_model.w2v_model."
        let videoPrefix = shapes.keys.contains(where: { $0.hasPrefix(nestedVideoPrefix) })
            ? nestedVideoPrefix
            : "encoder.video_model."
        guard let nVideoState =
            dimension(shapes, videoPrefix + "encoder.layer_norm.weight", rank: 1, axis: 0)
            ?? dimension(shapes, videoPrefix + "encoder.layers.0.self_attn.q_proj.weight", rank: 2, axis: 0)
            ?? dimension(shapes, "encoder.video_projection.weight", rank: 2, axis: 1)
        else {
            throw ModelConfigError.missingRequiredTensor(videoPrefix + "encoder.layer_norm.weight")
        }

        let nVideoLayer = countLayerIndices(in: shapes, prefix: videoPrefix + "encoder.layers.")
        guard nVideoLayer > 0 else {
            throw ModelConfigError.missingRequiredTensor(videoPrefix + "encoder.layers.0.*")
        }
        let nVideoHead = try resolveHeads(
            state: nVideoState,
            metadata: metadata,
            keys: ["n_video_head", "hp.n_video_head"],
            label: "nVideoHead"
        )

        let videoFeatureDim =
            dimension(shapes, videoPrefix + "feature_extractor_video.proj.weight", rank: 2, axis: 0) ?? nVideoState
        let videoLayerNormDim =
            dimension(shapes, videoPrefix + "layer_norm.weight", rank: 1, axis: 0)
            ?? dimension(shapes, videoPrefix + "post_extract_proj.weight", rank: 2, axis: 1)
            ?? videoFeatureDim * 2

        let layerNormFirst = (metadata["layer_norm_first"] ?? metadata["hp.layer_norm_first"]).flatMap(parseBool)
            ?? (nVideoLayer >= 24)

        return WhisperFlamingoConfig(
            nMels: nMels,
            nAudioCtx: nAudioCtx,
            nAudioState: nAudioState,
            nAudioHead: nAudioHead,
            nAudioLayer: nAudioLayer,
            nVocab: nVocab,
            nTextCtx: nTextCtx,
            nTextState: nTextState,
            nTextHead: nTextHead,
            nTextLayer: nTextLayer,
            nVideoState: nVideoState,
            nVideoHead: nVideoHead,
            nVideoLayer: nVideoLayer,
            videoFeatureDim: videoFeatureDim,
            videoLayerNormDim: videoLayerNormDim,
            layerNormFirst: layerNormFirst
        )
    }

    private static func requireShape(
        _ shapes: [String: [Int]],
        _ key: String,
        rank: Int,
        expected: String
    ) throws -> [Int] {
        guard let shape = shapes[key] else { throw ModelConfigError.missingRequiredTensor(key) }
        guard shape.count == rank else {
            throw ModelConfigError.invalidTensorShape(tensor: key, shape: shape, expected: expected)
        }
        return shape
    }

    private static func dimension(_ shapes: [String: [Int]], _ key: String, rank: Int, axis: Int) -> Int? {
        shapes[key].flatMap { $0.count == rank ? $0[axis] : nil }
    }

    private static func countLayerIndices(in shapes: [String: [Int]], prefix: String) -> Int {
        Set(shapes.keys.compactMap { key -> Int? in
            guard key.hasPrefix(prefix) else { return nil }
            let remainder = key.dropFirst(prefix.count)
            return remainder.firstIndex(of: ".").flatMap { Int(remainder[..<$0]) }
        }).count
    }

    private static func resolveHeads(
        state: Int,
        metadata: [String: String],
        keys: [String],
        label: String
    ) throws -> Int {
        if let heads = keys.lazy.compactMap({ metadata[$0].flatMap(Int.init) }).first(where: { $0 > 0 && state % $0 == 0 }) {
            return heads
        }
        guard state % 64 == 0, state > 0 else {
            throw ModelConfigError.invalidTensorShape(
                tensor: label,
                shape: [state],
                expected: "positive multiple of 64 (or explicit metadata)"
            )
        }
        return state / 64
    }

    private static func parseBool(_ value: String) -> Bool? {
        switch value.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() {
        case "true", "1", "yes": return true
        case "false", "0", "no": return false
        default: return nil
        }
    }
}
