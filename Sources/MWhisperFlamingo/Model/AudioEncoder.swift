import MLX
import MLXNN

final class WhisperEncoderBlock: Module, UnaryLayer {
    let attn: WhisperMultiHeadAttention
    @ModuleInfo(key: "attn_ln") var attnLn: Float32LayerNorm
    let mlp: WhisperMLP
    @ModuleInfo(key: "mlp_ln") var mlpLn: Float32LayerNorm

    init(width: Int, heads: Int) {
        self.attn = WhisperMultiHeadAttention(width: width, heads: heads)
        self._attnLn.wrappedValue = Float32LayerNorm(width)
        self.mlp = WhisperMLP(width: width)
        self._mlpLn.wrappedValue = Float32LayerNorm(width)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let h = x + attn(attnLn(x))
        return h + mlp(mlpLn(h))
    }
}

final class AudioEncoder: Module {
    let conv1: Conv1d
    let conv2: Conv1d
    @ParameterInfo(key: "positional_embedding") var positionalEmbedding: MLXArray
    let blocks: [WhisperEncoderBlock]
    @ModuleInfo(key: "ln_post") var lnPost: Float32LayerNorm
    @ModuleInfo(key: "video_model") var videoModel: MAVHuBERTVisualEncoder
    @ModuleInfo(key: "video_projection") var videoProjection: Linear
    @ParameterInfo(key: "video_projection_scalar") var videoProjectionScalar: MLXArray
    let nAudioCtx: Int

    init(config: WhisperFlamingoConfig) {
        let d = config.nAudioState
        self.nAudioCtx = config.nAudioCtx
        self.conv1 = Conv1d(inputChannels: config.nMels, outputChannels: d, kernelSize: 3, stride: 1, padding: 1)
        self.conv2 = Conv1d(inputChannels: d, outputChannels: d, kernelSize: 3, stride: 2, padding: 1)
        self._positionalEmbedding.wrappedValue = MLXArray.zeros([config.nAudioCtx, d])
        self.blocks = (0..<config.nAudioLayer).map { _ in
            WhisperEncoderBlock(width: d, heads: config.nAudioHead)
        }
        self._lnPost.wrappedValue = Float32LayerNorm(d)
        self._videoModel.wrappedValue = MAVHuBERTVisualEncoder(config: config)
        self._videoProjection.wrappedValue = Linear(config.nVideoState, d, bias: true)
        self._videoProjectionScalar.wrappedValue = MLXArray(Float(1.0))
    }

    var computeDType: DType {
        conv1.weight.dtype
    }

    /// Expects mel shaped `[B, nMels, T_mel]`, returns `xa` shaped `[B, T_a, nAudioState]`.
    func forwardAudio(_ mel: MLXArray) -> MLXArray {
        var x = mel.transposed(0, 2, 1).asType(computeDType)
        x = gelu(conv1(x))
        x = gelu(conv2(x))
        let tA = min(x.dim(1), nAudioCtx)
        x = x[0..., 0..<tA, 0...]
        x = x + positionalEmbedding[0..<tA, 0...].asType(x.dtype)
        return lnPost(blocks.reduce(x) { $1($0) })
    }

    /// Expects video NDHWC shaped `[B, T_v, 88, 88, 1]`, returns `xv` shaped `[B, T_v, nAudioState]`.
    func forwardVideo(_ video: MLXArray) -> MLXArray {
        let projected = videoProjection(videoModel(video.asType(computeDType)))
        return projected * videoProjectionScalar.asType(projected.dtype)
    }

    /// Expects precomputed ResEncoder features `[B, T_v, 512]`, returns `xv` shaped `[B, T_v, nAudioState]`.
    func forwardVideoFromResNet(_ resnetFeatures: MLXArray) -> MLXArray {
        let projected = videoProjection(videoModel.forwardFromResNet(resnetFeatures.asType(computeDType)))
        return projected * videoProjectionScalar.asType(projected.dtype)
    }
}
