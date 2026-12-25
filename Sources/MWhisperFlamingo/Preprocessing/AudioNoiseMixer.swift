import Accelerate
import Foundation

public enum AudioNoiseMixer {
    /// Mixes `noise` into `signal` at the target signal-to-noise ratio in dB.
    /// Loops `noise` if shorter than `signal`.
    public static func mix(signal: [Float], noise: [Float], snrDb: Float) -> [Float] {
        guard !signal.isEmpty, !noise.isEmpty else { return signal }

        var alignedNoise = [Float](repeating: 0, count: signal.count)
        for i in 0..<signal.count {
            alignedNoise[i] = noise[i % noise.count]
        }

        var signalPower: Float = 0
        var noisePower: Float = 0
        vDSP_measqv(signal, 1, &signalPower, vDSP_Length(signal.count))
        vDSP_measqv(alignedNoise, 1, &noisePower, vDSP_Length(alignedNoise.count))

        let ratio = powf(10.0, snrDb / 10.0)
        let scale = sqrtf(signalPower / (max(noisePower, 1e-12) * ratio))

        var out = [Float](repeating: 0, count: signal.count)
        var s = scale
        vDSP_vsma(alignedNoise, 1, &s, signal, 1, &out, 1, vDSP_Length(signal.count))
        return out
    }
}
