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
            "layer_norm_first": layerNormFirst ? "true" : "false"
        ]
    }

    /// Infers Whisper-Flamingo architecture dimensions from MLX-layout checkpoint shapes and metadata.
    public static func infer(
        fromTensorShapes shapes: [String: [Int]],
        metadata: [String: String] = [:]
    ) throws -> WhisperFlamingoConfig {
        let conv1 = try requireShape(shapes, "encoder.conv1.weight", rank: 3, expected: "[nAudioState, 3, nMels]")
        guard conv1[1] == 3 else {
            throw ModelConfigError.invalidTensorShape(
                tensor: "encoder.conv1.weight", shape: conv1, expected: "[nAudioState, 3, nMels]"
            )
        }
        let encPos = try requireShape(shapes, "encoder.positional_embedding", rank: 2,
                                      expected: "[nAudioCtx, nAudioState]")
        let tokEmb = try requireShape(shapes, "decoder.token_embedding.weight", rank: 2,
                                      expected: "[nVocab, nTextState]")
        let decPos = try requireShape(shapes, "decoder.positional_embedding", rank: 2,
                                      expected: "[nTextCtx, nTextState]")
        let nAudioLayer = try requireLayers(shapes, prefix: "encoder.blocks.")
        let nTextLayer = try requireLayers(shapes, prefix: "decoder.blocks.")
        let videoPrefix = "encoder.video_model."
        let nVideoLayer = try requireLayers(shapes, prefix: videoPrefix + "encoder.layers.")
        guard let nVideoState =
            dimension(shapes, videoPrefix + "encoder.layer_norm.weight", rank: 1, axis: 0)
            ?? dimension(shapes, videoPrefix + "encoder.layers.0.self_attn.q_proj.weight", rank: 2, axis: 0)
            ?? dimension(shapes, "encoder.video_projection.weight", rank: 2, axis: 1)
        else { throw ModelConfigError.missingRequiredTensor(videoPrefix + "encoder.layer_norm.weight") }

        let videoFeatureDim =
            dimension(shapes, videoPrefix + "feature_extractor_video.proj.weight", rank: 2, axis: 0) ?? nVideoState
        let videoLayerNormDim =
            dimension(shapes, videoPrefix + "layer_norm.weight", rank: 1, axis: 0)
            ?? dimension(shapes, videoPrefix + "post_extract_proj.weight", rank: 2, axis: 1)
            ?? videoFeatureDim * 2
        let layerNormFirst = metadata["layer_norm_first"].flatMap(parseBool) ?? (nVideoLayer >= 24)
        return WhisperFlamingoConfig(
            nMels: conv1[2], nAudioCtx: encPos[0], nAudioState: encPos[1],
            nAudioHead: try resolveHeads(state: encPos[1], metadata: metadata,
                                         key: "n_audio_head", label: "nAudioHead"),
            nAudioLayer: nAudioLayer, nVocab: tokEmb[0], nTextCtx: decPos[0], nTextState: tokEmb[1],
            nTextHead: try resolveHeads(state: tokEmb[1], metadata: metadata, key: "n_text_head", label: "nTextHead"),
            nTextLayer: nTextLayer, nVideoState: nVideoState,
            nVideoHead: try resolveHeads(state: nVideoState, metadata: metadata,
                                         key: "n_video_head", label: "nVideoHead"),
            nVideoLayer: nVideoLayer, videoFeatureDim: videoFeatureDim,
            videoLayerNormDim: videoLayerNormDim, layerNormFirst: layerNormFirst
        )
    }

    private static func requireShape(
        _ shapes: [String: [Int]], _ key: String, rank: Int, expected: String
    ) throws -> [Int] {
        guard let shape = shapes[key] else { throw ModelConfigError.missingRequiredTensor(key) }
        guard shape.count == rank else {
            throw ModelConfigError.invalidTensorShape(tensor: key, shape: shape, expected: expected)
        }
        return shape
    }

    private static func requireLayers(_ shapes: [String: [Int]], prefix: String) throws -> Int {
        let count = Set(shapes.keys.compactMap { key -> Int? in
            guard key.hasPrefix(prefix) else { return nil }
            let remainder = key.dropFirst(prefix.count)
            return remainder.firstIndex(of: ".").flatMap { Int(remainder[..<$0]) }
        }).count
        guard count > 0 else { throw ModelConfigError.missingRequiredTensor(prefix + "0.*") }
        return count
    }

    private static func dimension(_ shapes: [String: [Int]], _ key: String, rank: Int, axis: Int) -> Int? {
        shapes[key].flatMap { $0.count == rank ? $0[axis] : nil }
    }

    private static func resolveHeads(
        state: Int, metadata: [String: String], key: String, label: String
    ) throws -> Int {
        if let heads = metadata[key].flatMap(Int.init), heads > 0, state % heads == 0 { return heads }
        guard state % 64 == 0, state > 0 else {
            throw ModelConfigError.invalidTensorShape(
                tensor: label, shape: [state], expected: "positive multiple of 64 (or explicit metadata)"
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
