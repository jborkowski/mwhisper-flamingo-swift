import MLX
import MLXNN

final class ResNetDownsample: Module, UnaryLayer {
    @ModuleInfo(key: "0") var conv: Conv2d
    @ModuleInfo(key: "1") var batchNorm: EvalBatchNorm

    init(inChannels: Int, outChannels: Int, stride: Int) {
        _conv.wrappedValue = Conv2d(
            inputChannels: inChannels,
            outputChannels: outChannels,
            kernelSize: 1,
            stride: .init(stride),
            padding: 0,
            bias: false
        )
        _batchNorm.wrappedValue = EvalBatchNorm(outChannels)
    }

    func callAsFunction(_ input: MLXArray) -> MLXArray {
        batchNorm(conv(input))
    }
}

final class ResNetBasicBlock: Module, UnaryLayer {
    let conv1: Conv2d
    let bn1: EvalBatchNorm
    let relu1: any UnaryLayer
    let conv2: Conv2d
    let bn2: EvalBatchNorm
    let relu2: any UnaryLayer
    let downsample: ResNetDownsample?

    init(inChannels: Int, outChannels: Int, stride: Int = 1, downsample: ResNetDownsample? = nil, swish: Bool) {
        conv1 = Conv2d(
            inputChannels: inChannels,
            outputChannels: outChannels,
            kernelSize: 3,
            stride: .init(stride),
            padding: 1,
            bias: false
        )
        bn1 = EvalBatchNorm(outChannels)
        relu1 = swish ? SiLU() : PReLU(count: outChannels)
        conv2 = Conv2d(
            inputChannels: outChannels,
            outputChannels: outChannels,
            kernelSize: 3,
            stride: 1,
            padding: 1,
            bias: false
        )
        bn2 = EvalBatchNorm(outChannels)
        relu2 = swish ? SiLU() : PReLU(count: outChannels)
        self.downsample = downsample
    }

    func callAsFunction(_ input: MLXArray) -> MLXArray {
        let out = bn2(conv2(relu1(bn1(conv1(input)))))
        return relu2(out + (downsample.map { $0(input) } ?? input))
    }
}

final class ResNetTrunk: Module, UnaryLayer {
    let layer1: [ResNetBasicBlock]
    let layer2: [ResNetBasicBlock]
    let layer3: [ResNetBasicBlock]
    let layer4: [ResNetBasicBlock]

    init(swish: Bool = false) {
        layer1 = Self.makeLayer(inChannels: 64, outChannels: 64, stride: 1, swish: swish)
        layer2 = Self.makeLayer(inChannels: 64, outChannels: 128, stride: 2, swish: swish)
        layer3 = Self.makeLayer(inChannels: 128, outChannels: 256, stride: 2, swish: swish)
        layer4 = Self.makeLayer(inChannels: 256, outChannels: 512, stride: 2, swish: swish)
    }

    private static func makeLayer(inChannels: Int, outChannels: Int, stride: Int, swish: Bool) -> [ResNetBasicBlock] {
        let downsample: ResNetDownsample? = (stride != 1 || inChannels != outChannels)
            ? ResNetDownsample(inChannels: inChannels, outChannels: outChannels, stride: stride)
            : nil
        return [
            ResNetBasicBlock(
                inChannels: inChannels, outChannels: outChannels, stride: stride, downsample: downsample, swish: swish
            ),
            ResNetBasicBlock(
                inChannels: outChannels, outChannels: outChannels, stride: 1, downsample: nil, swish: swish
            )
        ]
    }

    func callAsFunction(_ input: MLXArray) -> MLXArray {
        let hidden = [layer1, layer2, layer3, layer4].joined().reduce(input) { $1($0) }
        return hidden.mean(axes: [1, 2])
    }
}

final class Frontend3D: Module, UnaryLayer {
    @ModuleInfo(key: "0") var conv: Conv3d
    @ModuleInfo(key: "1") var batchNorm: EvalBatchNorm
    @ModuleInfo(key: "2") var relu: any UnaryLayer
    private let maxPool = MaxPool3d(kernelSize: [1, 3, 3], stride: [1, 2, 2], padding: [0, 1, 1])

    init(swish: Bool = false) {
        _conv.wrappedValue = Conv3d(
            inputChannels: 1,
            outputChannels: 64,
            kernelSize: [5, 7, 7],
            stride: [1, 2, 2],
            padding: [2, 3, 3],
            bias: false
        )
        _batchNorm.wrappedValue = EvalBatchNorm(64)
        _relu.wrappedValue = swish ? SiLU() : PReLU(count: 64)
    }

    func callAsFunction(_ input: MLXArray) -> MLXArray {
        maxPool(relu(batchNorm(conv(input))))
    }
}

final class ResEncoder: Module, UnaryLayer {
    let frontend3D: Frontend3D
    let trunk: ResNetTrunk

    init(swish: Bool = false) {
        frontend3D = Frontend3D(swish: swish)
        trunk = ResNetTrunk(swish: swish)
    }

    func callAsFunction(_ input: MLXArray) -> MLXArray {
        // Input NDHWC: [B, T_v, 88, 88, 1] -> [B, T_v, 22, 22, 64]
        let hidden = frontend3D(input)
        let tLen = hidden.dim(1)
        let pooled = trunk(hidden.reshaped(input.dim(0) * tLen, hidden.dim(2), hidden.dim(3), hidden.dim(4)))
        return pooled.reshaped(input.dim(0), tLen, 512)
    }
}

final class FeatureExtractorVideo: Module {
    let resnet: ResEncoder
    let proj: Linear

    init(embedDim: Int) {
        resnet = ResEncoder()
        proj = Linear(512, embedDim, bias: true)
    }
}

final class PosConv: Module, UnaryLayer {
    @ModuleInfo(key: "0") var conv: Conv1d

    init(embedDim: Int, kernelSize: Int = 128, groups: Int = 16) {
        _conv.wrappedValue = Conv1d(
            inputChannels: embedDim,
            outputChannels: embedDim,
            kernelSize: kernelSize,
            stride: 1,
            padding: kernelSize / 2,
            groups: groups,
            bias: true
        )
    }

    func callAsFunction(_ input: MLXArray) -> MLXArray {
        let tLen = input.dim(1)
        // SamePad for even kernel size (k=128, pad=64): drop trailing frame.
        let cropped = conv(input)[0..., 0 ..< tLen, 0...]
        return gelu(cropped)
    }
}

final class FairseqTransformerLayer: Module, UnaryLayer {
    @ModuleInfo(key: "self_attn") var selfAttn: FairseqMultiHeadAttention
    @ModuleInfo(key: "self_attn_layer_norm") var selfAttnLayerNorm: LayerNorm
    let fc1: Linear
    let fc2: Linear
    @ModuleInfo(key: "final_layer_norm") var finalLayerNorm: LayerNorm
    let layerNormFirst: Bool

    init(embedDim: Int, ffnDim: Int, heads: Int, layerNormFirst: Bool) {
        self.layerNormFirst = layerNormFirst
        _selfAttn.wrappedValue = FairseqMultiHeadAttention(width: embedDim, heads: heads)
        _selfAttnLayerNorm.wrappedValue = LayerNorm(dimensions: embedDim)
        fc1 = Linear(embedDim, ffnDim, bias: true)
        fc2 = Linear(ffnDim, embedDim, bias: true)
        _finalLayerNorm.wrappedValue = LayerNorm(dimensions: embedDim)
    }

    func callAsFunction(_ input: MLXArray) -> MLXArray {
        if layerNormFirst {
            let hidden = input + selfAttn(selfAttnLayerNorm(input))
            return hidden + fc2(gelu(fc1(finalLayerNorm(hidden))))
        }
        let hidden = selfAttnLayerNorm(input + selfAttn(input))
        return finalLayerNorm(hidden + fc2(gelu(fc1(hidden))))
    }
}

final class FairseqTransformerEncoder: Module, UnaryLayer {
    @ModuleInfo(key: "pos_conv") var posConv: PosConv
    let layers: [FairseqTransformerLayer]
    @ModuleInfo(key: "layer_norm") var layerNorm: LayerNorm
    let layerNormFirst: Bool

    init(embedDim: Int, ffnDim: Int, heads: Int, numLayers: Int, layerNormFirst: Bool) {
        self.layerNormFirst = layerNormFirst
        _posConv.wrappedValue = PosConv(embedDim: embedDim, kernelSize: 128, groups: 16)
        layers = (0 ..< numLayers).map { _ in
            FairseqTransformerLayer(embedDim: embedDim, ffnDim: ffnDim, heads: heads, layerNormFirst: layerNormFirst)
        }
        _layerNorm.wrappedValue = LayerNorm(dimensions: embedDim)
    }

    func callAsFunction(_ input: MLXArray) -> MLXArray {
        var hidden = input + posConv(input)
        if !layerNormFirst {
            hidden = layerNorm(hidden)
        }
        hidden = layers.reduce(hidden) { $1($0) }
        return layerNormFirst ? layerNorm(hidden) : hidden
    }
}

final class MAVHuBERTVisualEncoder: Module {
    @ModuleInfo(key: "feature_extractor_video") var featureExtractorVideo: FeatureExtractorVideo
    @ModuleInfo(key: "layer_norm") var layerNorm: LayerNorm
    @ModuleInfo(key: "post_extract_proj") var postExtractProj: Linear
    let encoder: FairseqTransformerEncoder
    let videoLayerNormDim: Int

    init(config: WhisperFlamingoConfig) {
        let width = config.nVideoState
        videoLayerNormDim = config.videoLayerNormDim
        _featureExtractorVideo.wrappedValue = FeatureExtractorVideo(embedDim: config.videoFeatureDim)
        _layerNorm.wrappedValue = LayerNorm(dimensions: config.videoLayerNormDim)
        _postExtractProj.wrappedValue = Linear(config.videoLayerNormDim, width, bias: true)
        encoder = FairseqTransformerEncoder(
            embedDim: width,
            ffnDim: width * 4,
            heads: config.nVideoHead,
            numLayers: config.nVideoLayer,
            layerNormFirst: config.layerNormFirst
        )
    }

    func forwardFromResNet(_ resnetFeatures: MLXArray) -> MLXArray {
        let featuresVideo = featureExtractorVideo.proj(resnetFeatures)
        let padDim = videoLayerNormDim - featuresVideo.dim(-1)
        var fused = featuresVideo
        if padDim > 0 {
            fused = padded(featuresVideo, widths: [IntOrPair(0), IntOrPair(0), IntOrPair((padDim, 0))])
        }
        return encoder(postExtractProj(layerNorm(fused)))
    }
}
