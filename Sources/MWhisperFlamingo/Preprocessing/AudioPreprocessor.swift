import Foundation
import MLX

public final class AudioPreprocessor: Sendable {
    public static let sampleRate: Int = 16_000
    public static let nFFT: Int = 400
    public static let hopLength: Int = 160
    public static let nFreqs: Int = nFFT / 2 + 1 // 201
    public static let nMels: Int = 80

    private let window: [Float]
    public let melFilters: [Float] // [nMels, nFreqs] row-major

    public static let shared = AudioPreprocessor()

    public init() {
        // Periodic Hann window matching torch.hann_window(400).
        self.window = (0..<Self.nFFT).map {
            Float(0.5 * (1.0 - cos(2.0 * Double.pi * Double($0) / Double(Self.nFFT))))
        }

        self.melFilters = Self.buildSlaneyMelFilterbank(
            sampleRate: Double(Self.sampleRate),
            nFFT: Self.nFFT,
            nMels: Self.nMels,
            fMin: 0.0,
            fMax: Double(Self.sampleRate) / 2.0
        )
    }

    /// Computes exact Slaney-normalized mel filterbank matching `librosa.filters.mel(sr=16000, n_fft=400, n_mels=80)`.
    public static func buildSlaneyMelFilterbank(
        sampleRate: Double,
        nFFT: Int,
        nMels: Int,
        fMin: Double,
        fMax: Double
    ) -> [Float] {
        let fSp = 200.0 / 3.0
        let minLogHz = 1000.0
        let minLogMel = minLogHz / fSp // 15.0
        let logStep = log(6.4) / 27.0

        func hzToMel(_ frequency: Double) -> Double {
            if frequency >= minLogHz {
                return minLogMel + log(frequency / minLogHz) / logStep
            }
            return frequency / fSp
        }

        func melToHz(_ mel: Double) -> Double {
            if mel >= minLogMel {
                return minLogHz * exp(logStep * (mel - minLogMel))
            }
            return fSp * mel
        }

        let nFreqs = nFFT / 2 + 1
        let fftFreqs = (0..<nFreqs).map { Double($0) * (sampleRate / Double(nFFT)) }

        let melMin = hzToMel(fMin)
        let melMax = hzToMel(fMax)
        let nEdges = nMels + 2
        let melFreqs = (0..<nEdges).map {
            melToHz(melMin + (melMax - melMin) * Double($0) / Double(nEdges - 1))
        }

        var weights = [Float](repeating: 0, count: nMels * nFreqs)
        for band in 0..<nMels {
            let lowerEdge = melFreqs[band]
            let center = melFreqs[band + 1]
            let upperEdge = melFreqs[band + 2]
            let downDiff = center - lowerEdge
            let upDiff = upperEdge - center
            let enorm = 2.0 / (upperEdge - lowerEdge)
            let row = band * nFreqs

            for bin in 0..<nFreqs {
                let frequency = fftFreqs[bin]
                let lower = (frequency - lowerEdge) / downDiff
                let upper = (upperEdge - frequency) / upDiff
                weights[row + bin] = Float(max(0.0, min(lower, upper)) * enorm)
            }
        }
        return weights
    }

    public func logMelSpectrogram(audio: [Float]) -> MLXArray {
        // Whisper reflects at the boundaries and omits the final centered frame.
        let count = audio.count / Self.hopLength
        guard count > 0 else { return MLXArray.zeros([1, Self.nMels, 0]) }
        let pad = Self.nFFT / 2
        let padded = (0..<pad).map { audio[min(pad - $0, audio.count - 1)] }
            + audio + (0..<pad).map { audio[max(0, audio.count - 2 - $0)] }
        let frames = asStrided(MLXArray(padded), [count, Self.nFFT], strides: [Self.hopLength, 1])
        let power = square(abs(MLXFFT.rfft(frames * MLXArray(window))))
        let filters = MLXArray(melFilters, [Self.nMels, Self.nFreqs])
        let logMel = maximum(matmul(filters, power.T), 1e-10).log10()
        return ((maximum(logMel, logMel.max() - 8) + 4) / 4).expandedDimensions(axis: 0)
    }

    public func logMelSpectrogramArray(audio: [Float]) -> (values: [Float], nFrames: Int) {
        let mel = logMelSpectrogram(audio: audio)
        return (mel.asArray(Float.self), mel.dim(2))
    }
}
