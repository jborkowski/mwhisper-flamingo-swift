import MLX
import MLXNN

public final class MWhisperFlamingoModel: Module {
    public let config: WhisperFlamingoConfig
    let encoder: AudioEncoder
    let decoder: FlamingoTextDecoder

    public init(config: WhisperFlamingoConfig = .small) {
        self.config = config
        self.encoder = AudioEncoder(config: config)
        self.decoder = FlamingoTextDecoder(config: config)
    }

    func encodeAudio(_ mel: MLXArray) -> MLXArray {
        encoder.forwardAudio(mel)
    }

    func encodeVideo(_ video: MLXArray) -> MLXArray {
        encodeVideoFromResNet(encoder.extractVideoFeatures(video))
    }

    func encodeVideoFromResNet(_ resnetFeatures: MLXArray) -> MLXArray {
        encoder.forwardVideoFromResNet(resnetFeatures)
    }

    func decode(tokens: MLXArray, xa: MLXArray, xv: MLXArray?, cache: inout [DecoderBlockCache]) -> MLXArray {
        decoder(tokens: tokens, xa: xa, xv: xv, cache: &cache)
    }

    public func gateTanhValues() -> [(layer: Int, attnGateTanh: Float, ffGateTanh: Float)] {
        decoder.gateTanhValues()
    }
}
