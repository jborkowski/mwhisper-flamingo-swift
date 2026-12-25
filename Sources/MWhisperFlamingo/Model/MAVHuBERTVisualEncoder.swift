import MLX
import MLXNN

final class ResNetDownsample: Module, UnaryLayer {
    @ModuleInfo(key: "0") var conv: Conv2d
    @ModuleInfo(key: "1") var bn: EvalBatchNorm

    init(inChannels: Int, outChannels: Int, stride: Int) {
        self._conv.wrappedValue = Conv2d(
            inputChannels: inChannels,
            outputChannels: outChannels,
            kernelSize: 1,
            stride: .init(stride),
            padding: 0,
            bias: false
        )
        self._bn.wrappedValue = EvalBatchNorm(outChannels)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        bn(conv(x))
    }
}

final class ResNetBasicBlock: Module, UnaryLayer {
    let conv1: Conv2d
    let bn1: EvalBatchNorm
    let relu1: PReLULayer
    let conv2: Conv2d
    let bn2: EvalBatchNorm
    let relu2: PReLULayer
    let downsample: ResNetDownsample?

    init(inChannels: Int, outChannels: Int, stride: Int = 1, downsample: ResNetDownsample? = nil) {
        self.conv1 = Conv2d(
            inputChannels: inChannels,
            outputChannels: outChannels,
            kernelSize: 3,
            stride: .init(stride),
            padding: 1,
            bias: false
        )
        self.bn1 = EvalBatchNorm(outChannels)
        self.relu1 = PReLULayer(outChannels)
        self.conv2 = Conv2d(
            inputChannels: outChannels,
            outputChannels: outChannels,
            kernelSize: 3,
            stride: 1,
            padding: 1,
            bias: false
        )
        self.bn2 = EvalBatchNorm(outChannels)
        self.relu2 = PReLULayer(outChannels)
        self.downsample = downsample
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        var residual = x
        var out = relu1(bn1(conv1(x)))
        out = bn2(conv2(out))
        if let downsample {
            residual = downsample(x)
        }
        return relu2(out + residual)
    }
}

final class ResNetTrunk: Module, UnaryLayer {
    let layer1: [ResNetBasicBlock]
    let layer2: [ResNetBasicBlock]
    let layer3: [ResNetBasicBlock]
    let layer4: [ResNetBasicBlock]

    override init() {
        self.layer1 = Self.makeLayer(inChannels: 64, outChannels: 64, stride: 1)
        self.layer2 = Self.makeLayer(inChannels: 64, outChannels: 128, stride: 2)
        self.layer3 = Self.makeLayer(inChannels: 128, outChannels: 256, stride: 2)
        self.layer4 = Self.makeLayer(inChannels: 256, outChannels: 512, stride: 2)
    }

    private static func makeLayer(inChannels: Int, outChannels: Int, stride: Int) -> [ResNetBasicBlock] {
        let ds: ResNetDownsample? = (stride != 1 || inChannels != outChannels)
            ? ResNetDownsample(inChannels: inChannels, outChannels: outChannels, stride: stride)
            : nil
        return [
            ResNetBasicBlock(inChannels: inChannels, outChannels: outChannels, stride: stride, downsample: ds),
            ResNetBasicBlock(inChannels: outChannels, outChannels: outChannels, stride: 1, downsample: nil),
        ]
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        var h = x
        for block in layer1 { h = block(h) }
        for block in layer2 { h = block(h) }
        for block in layer3 { h = block(h) }
        for block in layer4 { h = block(h) }
        // Global average pooling over (H, W) -> [B*T, 512].
        return h.mean(axes: [1, 2])
    }
}

final class Frontend3D: Module, UnaryLayer {
    @ModuleInfo(key: "0") var conv: Conv3d
    @ModuleInfo(key: "1") var bn: EvalBatchNorm
    @ModuleInfo(key: "2") var relu: PReLULayer
    private let maxPool = MaxPool3d(kernelSize: [1, 3, 3], stride: [1, 2, 2], padding: [0, 1, 1])

    override init() {
        self._conv.wrappedValue = Conv3d(
            inputChannels: 1,
            outputChannels: 64,
            kernelSize: [5, 7, 7],
            stride: [1, 2, 2],
            padding: [2, 3, 3],
            bias: false
        )
        self._bn.wrappedValue = EvalBatchNorm(64)
        self._relu.wrappedValue = PReLULayer(64)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        maxPool(relu(bn(conv(x))))
    }
}

final class ResEncoder: Module, UnaryLayer {
    let frontend3D: Frontend3D
    let trunk: ResNetTrunk

    override init() {
        self.frontend3D = Frontend3D()
        self.trunk = ResNetTrunk()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        // Input NDHWC: [B, T_v, 88, 88, 1] -> [B, T_v, 22, 22, 64]
        let batch = x.dim(0)
        var h = frontend3D(x)
        let tLen = h.dim(1)
        let height = h.dim(2)
        let width = h.dim(3)
        let channels = h.dim(4)
        h = h.reshaped(batch * tLen, height, width, channels)
        h = trunk(h)
        return h.reshaped(batch, tLen, 512)
    }
}

final class FeatureExtractorVideo: Module, UnaryLayer {
    let resnet: ResEncoder
    let proj: Linear

    init(embedDim: Int) {
        self.resnet = ResEncoder()
        self.proj = Linear(512, embedDim, bias: true)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        proj(resnet(x))
    }
}

final class PosConv: Module, UnaryLayer {
    @ModuleInfo(key: "0") var conv: Conv1d

    init(embedDim: Int, kernelSize: Int = 128, groups: Int = 16) {
        self._conv.wrappedValue = Conv1d(
            inputChannels: embedDim,
            outputChannels: embedDim,
            kernelSize: kernelSize,
            stride: 1,
            padding: kernelSize / 2,
            groups: groups,
            bias: true
        )
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let tLen = x.dim(1)
        // SamePad for even kernel size (k=128, pad=64): drop trailing frame.
        let y = conv(x)[0..., 0..<tLen, 0...]
        return gelu(y)
    }
}

final class FairseqTransformerLayer: Module, UnaryLayer {
    @ModuleInfo(key: "self_attn") var selfAttn: FairseqMultiHeadAttention
    @ModuleInfo(key: "self_attn_layer_norm") var selfAttnLayerNorm: Float32LayerNorm
    let fc1: Linear
    let fc2: Linear
    @ModuleInfo(key: "final_layer_norm") var finalLayerNorm: Float32LayerNorm
    let layerNormFirst: Bool

    init(embedDim: Int, ffnDim: Int, heads: Int, layerNormFirst: Bool) {
        self.layerNormFirst = layerNormFirst
        self._selfAttn.wrappedValue = FairseqMultiHeadAttention(width: embedDim, heads: heads)
        self._selfAttnLayerNorm.wrappedValue = Float32LayerNorm(embedDim)
        self.fc1 = Linear(embedDim, ffnDim, bias: true)
        self.fc2 = Linear(ffnDim, embedDim, bias: true)
        self._finalLayerNorm.wrappedValue = Float32LayerNorm(embedDim)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        var h = x
        if layerNormFirst {
            h = h + selfAttn(selfAttnLayerNorm(h))
            h = h + fc2(gelu(fc1(finalLayerNorm(h))))
        } else {
            h = selfAttnLayerNorm(h + selfAttn(h))
            h = finalLayerNorm(h + fc2(gelu(fc1(h))))
        }
        return h
    }
}

final class FairseqTransformerEncoder: Module, UnaryLayer {
    @ModuleInfo(key: "pos_conv") var posConv: PosConv
    let layers: [FairseqTransformerLayer]
    @ModuleInfo(key: "layer_norm") var layerNorm: Float32LayerNorm
    let layerNormFirst: Bool

    init(embedDim: Int, ffnDim: Int, heads: Int, numLayers: Int, layerNormFirst: Bool) {
        self.layerNormFirst = layerNormFirst
        self._posConv.wrappedValue = PosConv(embedDim: embedDim, kernelSize: 128, groups: 16)
        self.layers = (0..<numLayers).map { _ in
            FairseqTransformerLayer(embedDim: embedDim, ffnDim: ffnDim, heads: heads, layerNormFirst: layerNormFirst)
        }
        self._layerNorm.wrappedValue = Float32LayerNorm(embedDim)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        var h = x + posConv(x)
        if !layerNormFirst {
            h = layerNorm(h)
        }
        for layer in layers {
            h = layer(h)
        }
        if layerNormFirst {
            h = layerNorm(h)
        }
        return h
    }
}

final class MAVHuBERTVisualEncoder: Module, UnaryLayer {
    @ModuleInfo(key: "feature_extractor_video") var featureExtractorVideo: FeatureExtractorVideo
    @ModuleInfo(key: "layer_norm") var layerNorm: Float32LayerNorm
    @ModuleInfo(key: "post_extract_proj") var postExtractProj: Linear
    let encoder: FairseqTransformerEncoder
    let videoLayerNormDim: Int

    init(config: WhisperFlamingoConfig) {
        let d = config.nVideoState
        self.videoLayerNormDim = config.videoLayerNormDim
        self._featureExtractorVideo.wrappedValue = FeatureExtractorVideo(embedDim: config.videoFeatureDim)
        self._layerNorm.wrappedValue = Float32LayerNorm(config.videoLayerNormDim)
        self._postExtractProj.wrappedValue = Linear(config.videoLayerNormDim, d, bias: true)
        self.encoder = FairseqTransformerEncoder(
            embedDim: d,
            ffnDim: d * 4,
            heads: config.nVideoHead,
            numLayers: config.nVideoLayer,
            layerNormFirst: config.layerNormFirst
        )
    }

    func callAsFunction(_ video: MLXArray) -> MLXArray {
        let featuresVideo = featureExtractorVideo(video)
        let padDim = videoLayerNormDim - featuresVideo.dim(-1)
        let fused: MLXArray
        if padDim > 0 {
            let batch = featuresVideo.dim(0)
            let tLen = featuresVideo.dim(1)
            let zeros = MLXArray.zeros([batch, tLen, padDim], dtype: featuresVideo.dtype)
            fused = concatenated([zeros, featuresVideo], axis: -1)
        } else {
            fused = featuresVideo
        }
        let projected = postExtractProj(layerNorm(fused))
        return encoder(projected)
    }
}
