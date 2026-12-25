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
    public static let small = WhisperFlamingoConfig(
        nMels: 80,
        nAudioCtx: 1500,
        nAudioState: 768,
        nAudioHead: 12,
        nAudioLayer: 12,
        nVocab: 51865,
        nTextCtx: 448,
        nTextState: 768,
        nTextHead: 12,
        nTextLayer: 12,
        nVideoState: 1024,
        nVideoHead: 16,
        nVideoLayer: 24,
        videoFeatureDim: 1024,
        videoLayerNormDim: 2048,
        layerNormFirst: true
    )

    public static let medium = WhisperFlamingoConfig(
        nMels: 80,
        nAudioCtx: 1500,
        nAudioState: 1024,
        nAudioHead: 16,
        nAudioLayer: 24,
        nVocab: 51865,
        nTextCtx: 448,
        nTextState: 1024,
        nTextHead: 16,
        nTextLayer: 24,
        nVideoState: 1024,
        nVideoHead: 16,
        nVideoLayer: 24,
        videoFeatureDim: 1024,
        videoLayerNormDim: 2048,
        layerNormFirst: true
    )

    public static let largeV2 = WhisperFlamingoConfig(
        nMels: 80,
        nAudioCtx: 1500,
        nAudioState: 1280,
        nAudioHead: 20,
        nAudioLayer: 32,
        nVocab: 51865,
        nTextCtx: 448,
        nTextState: 1280,
        nTextHead: 20,
        nTextLayer: 32,
        nVideoState: 1024,
        nVideoHead: 16,
        nVideoLayer: 24,
        videoFeatureDim: 1024,
        videoLayerNormDim: 2048,
        layerNormFirst: true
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
        guard let conv1Shape = shapes["encoder.conv1.weight"] else {
            throw ModelConfigError.missingRequiredTensor("encoder.conv1.weight")
        }
        guard conv1Shape.count == 3 else {
            throw ModelConfigError.invalidTensorShape(
                tensor: "encoder.conv1.weight",
                shape: conv1Shape,
                expected: isPyTorchLayout ? "[nAudioState, nMels, 3]" : "[nAudioState, 3, nMels]"
            )
        }
        let nMels: Int
        if isPyTorchLayout {
            guard conv1Shape[2] == 3 else {
                throw ModelConfigError.invalidTensorShape(
                    tensor: "encoder.conv1.weight",
                    shape: conv1Shape,
                    expected: "[nAudioState, nMels, 3]"
                )
            }
            nMels = conv1Shape[1]
        } else {
            guard conv1Shape[1] == 3 else {
                throw ModelConfigError.invalidTensorShape(
                    tensor: "encoder.conv1.weight",
                    shape: conv1Shape,
                    expected: "[nAudioState, 3, nMels]"
                )
            }
            nMels = conv1Shape[2]
        }

        guard let encPosShape = shapes["encoder.positional_embedding"] else {
            throw ModelConfigError.missingRequiredTensor("encoder.positional_embedding")
        }
        guard encPosShape.count == 2 else {
            throw ModelConfigError.invalidTensorShape(
                tensor: "encoder.positional_embedding",
                shape: encPosShape,
                expected: "[nAudioCtx, nAudioState]"
            )
        }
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

        guard let tokEmbShape = shapes["decoder.token_embedding.weight"] else {
            throw ModelConfigError.missingRequiredTensor("decoder.token_embedding.weight")
        }
        guard tokEmbShape.count == 2 else {
            throw ModelConfigError.invalidTensorShape(
                tensor: "decoder.token_embedding.weight",
                shape: tokEmbShape,
                expected: "[nVocab, nTextState]"
            )
        }
        let nVocab = tokEmbShape[0]
        let nTextState = tokEmbShape[1]

        guard let decPosShape = shapes["decoder.positional_embedding"] else {
            throw ModelConfigError.missingRequiredTensor("decoder.positional_embedding")
        }
        guard decPosShape.count == 2 else {
            throw ModelConfigError.invalidTensorShape(
                tensor: "decoder.positional_embedding",
                shape: decPosShape,
                expected: "[nTextCtx, nTextState]"
            )
        }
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

        let nVideoState: Int
        if let vlnShape = shapes["encoder.video_model.encoder.layer_norm.weight"], vlnShape.count == 1 {
            nVideoState = vlnShape[0]
        } else if let qShape = shapes["encoder.video_model.encoder.layers.0.self_attn.q_proj.weight"], qShape.count == 2 {
            nVideoState = qShape[0]
        } else if let vpShape = shapes["encoder.video_projection.weight"], vpShape.count == 2 {
            nVideoState = vpShape[1]
        } else {
            throw ModelConfigError.missingRequiredTensor("encoder.video_model.encoder.layer_norm.weight")
        }

        let nVideoLayer = countLayerIndices(in: shapes, prefix: "encoder.video_model.encoder.layers.")
        guard nVideoLayer > 0 else {
            throw ModelConfigError.missingRequiredTensor("encoder.video_model.encoder.layers.0.*")
        }
        let nVideoHead = try resolveHeads(
            state: nVideoState,
            metadata: metadata,
            keys: ["n_video_head", "hp.n_video_head"],
            label: "nVideoHead"
        )

        let videoFeatureDim: Int
        if let projShape = shapes["encoder.video_model.feature_extractor_video.proj.weight"], projShape.count == 2 {
            videoFeatureDim = projShape[0]
        } else {
            videoFeatureDim = nVideoState
        }

        let videoLayerNormDim: Int
        if let lnShape = shapes["encoder.video_model.layer_norm.weight"], lnShape.count == 1 {
            videoLayerNormDim = lnShape[0]
        } else if let postShape = shapes["encoder.video_model.post_extract_proj.weight"], postShape.count == 2 {
            videoLayerNormDim = postShape[1]
        } else {
            videoLayerNormDim = videoFeatureDim * 2
        }

        let layerNormFirst: Bool
        if let raw = metadata["layer_norm_first"] ?? metadata["hp.layer_norm_first"],
           let parsed = parseBool(raw) {
            layerNormFirst = parsed
        } else {
            layerNormFirst = nVideoLayer >= 24
        }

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

    private static func countLayerIndices(in shapes: [String: [Int]], prefix: String) -> Int {
        var indices = Set<Int>()
        for key in shapes.keys where key.hasPrefix(prefix) {
            let remainder = key.dropFirst(prefix.count)
            if let dotIdx = remainder.firstIndex(of: "."),
               let layerIdx = Int(remainder[..<dotIdx]) {
                indices.insert(layerIdx)
            }
        }
        return indices.count
    }

    private static func resolveHeads(
        state: Int,
        metadata: [String: String],
        keys: [String],
        label: String
    ) throws -> Int {
        for key in keys {
            if let raw = metadata[key], let parsed = Int(raw), parsed > 0, state % parsed == 0 {
                return parsed
            }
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
