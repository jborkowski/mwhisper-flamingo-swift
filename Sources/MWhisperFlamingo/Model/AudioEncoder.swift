import MLX
import MLXNN

final class WhisperEncoderBlock: Module, UnaryLayer {
    let attn: WhisperMultiHeadAttention
    @ModuleInfo(key: "attn_ln") var attnLn: LayerNorm
    let mlp: WhisperMLP
    @ModuleInfo(key: "mlp_ln") var mlpLn: LayerNorm

    init(width: Int, heads: Int) {
        attn = WhisperMultiHeadAttention(width: width, heads: heads)
        _attnLn.wrappedValue = LayerNorm(dimensions: width)
        mlp = WhisperMLP(width: width)
        _mlpLn.wrappedValue = LayerNorm(dimensions: width)
    }

    func callAsFunction(_ input: MLXArray) -> MLXArray {
        let hidden = input + attn(attnLn(input))
        return hidden + mlp(mlpLn(hidden))
    }
}

final class AudioEncoder: Module {
    let conv1: Conv1d
    let conv2: Conv1d
    @ParameterInfo(key: "positional_embedding") var positionalEmbedding: MLXArray
    let blocks: [WhisperEncoderBlock]
    @ModuleInfo(key: "ln_post") var lnPost: LayerNorm
    @ModuleInfo(key: "video_model") var videoModel: MAVHuBERTVisualEncoder
    @ModuleInfo(key: "video_projection") var videoProjection: Linear
    @ParameterInfo(key: "video_projection_scalar") var videoProjectionScalar: MLXArray
    let nAudioCtx: Int

    init(config: WhisperFlamingoConfig) {
        let width = config.nAudioState
        nAudioCtx = config.nAudioCtx
        conv1 = Conv1d(inputChannels: config.nMels, outputChannels: width, kernelSize: 3, stride: 1, padding: 1)
        conv2 = Conv1d(inputChannels: width, outputChannels: width, kernelSize: 3, stride: 2, padding: 1)
        _positionalEmbedding.wrappedValue = MLXArray.zeros([config.nAudioCtx, width])
        blocks = (0 ..< config.nAudioLayer).map { _ in
            WhisperEncoderBlock(width: width, heads: config.nAudioHead)
        }
        _lnPost.wrappedValue = LayerNorm(dimensions: width)
        _videoModel.wrappedValue = MAVHuBERTVisualEncoder(config: config)
        _videoProjection.wrappedValue = Linear(config.nVideoState, width, bias: true)
        _videoProjectionScalar.wrappedValue = MLXArray(Float(1.0))
    }

    var computeDType: DType {
        conv1.weight.dtype
    }

    /// Expects mel shaped `[B, nMels, T_mel]`, returns `xa` shaped `[B, T_a, nAudioState]`.
    func forwardAudio(_ mel: MLXArray) -> MLXArray {
        let input = mel.transposed(0, 2, 1).asType(computeDType)
        let features = gelu(conv2(gelu(conv1(input))))
        let count = min(features.dim(1), nAudioCtx)
        let positions = positionalEmbedding[0 ..< count, 0...].asType(features.dtype)
        let hidden = features[0..., 0 ..< count, 0...] + positions
        return lnPost(blocks.reduce(hidden) { $1($0) })
    }

    func extractVideoFeatures(_ video: MLXArray) -> MLXArray {
        videoModel.featureExtractorVideo.resnet(video.asType(computeDType))
    }

    /// Expects precomputed ResEncoder features `[B, T_v, 512]`, returns `xv` shaped `[B, T_v, nAudioState]`.
    func forwardVideoFromResNet(_ resnetFeatures: MLXArray) -> MLXArray {
        let projected = videoProjection(videoModel.forwardFromResNet(resnetFeatures.asType(computeDType)))
        return projected * videoProjectionScalar.asType(projected.dtype)
    }
}
