import Accelerate
import Foundation
import MLX

/// OpenAI Whisper 80-bin log-mel spectrogram extractor backed by Accelerate.
public final class AudioPreprocessor {
    public static let sampleRate: Int = 16_000
    public static let nFFT: Int = 400
    public static let hopLength: Int = 160
    public static let nFreqs: Int = nFFT / 2 + 1 // 201
    public static let nMels: Int = 80

    private let window: [Float]
    private let cosMatrix: [Float] // [nFFT, nFreqs] row-major
    private let sinMatrix: [Float] // [nFFT, nFreqs] row-major
    public let melFilters: [Float] // [nMels, nFreqs] row-major

    public static let shared = AudioPreprocessor()

    public init() {
        // Periodic Hann window matching torch.hann_window(400).
        var win = [Float](repeating: 0, count: Self.nFFT)
        for n in 0..<Self.nFFT {
            win[n] = Float(0.5 * (1.0 - cos(2.0 * Double.pi * Double(n) / Double(Self.nFFT))))
        }
        self.window = win

        // Exact 400-point DFT basis matrices (vDSP_DFT does not support length 400).
        var cosMat = [Float](repeating: 0, count: Self.nFFT * Self.nFreqs)
        var sinMat = [Float](repeating: 0, count: Self.nFFT * Self.nFreqs)
        let twoPiOverN = 2.0 * Double.pi / Double(Self.nFFT)
        for n in 0..<Self.nFFT {
            let row = n * Self.nFreqs
            for k in 0..<Self.nFreqs {
                let angle = twoPiOverN * Double(k * n)
                cosMat[row + k] = Float(cos(angle))
                sinMat[row + k] = Float(-sin(angle))
            }
        }
        self.cosMatrix = cosMat
        self.sinMatrix = sinMat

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

        func hzToMel(_ f: Double) -> Double {
            if f >= minLogHz {
                return minLogMel + log(f / minLogHz) / logStep
            }
            return (f - 0.0) / fSp
        }

        func melToHz(_ m: Double) -> Double {
            if m >= minLogMel {
                return minLogHz * exp(logStep * (m - minLogMel))
            }
            return fSp * m
        }

        let nFreqs = nFFT / 2 + 1
        var fftFreqs = [Double](repeating: 0, count: nFreqs)
        for k in 0..<nFreqs {
            fftFreqs[k] = Double(k) * (sampleRate / Double(nFFT))
        }

        let melMin = hzToMel(fMin)
        let melMax = hzToMel(fMax)
        let nEdges = nMels + 2
        var melFreqs = [Double](repeating: 0, count: nEdges)
        for i in 0..<nEdges {
            let m = melMin + (melMax - melMin) * Double(i) / Double(nEdges - 1)
            melFreqs[i] = melToHz(m)
        }

        var weights = [Float](repeating: 0, count: nMels * nFreqs)
        for i in 0..<nMels {
            let lowerEdge = melFreqs[i]
            let center = melFreqs[i + 1]
            let upperEdge = melFreqs[i + 2]
            let downDiff = center - lowerEdge
            let upDiff = upperEdge - center
            let enorm = 2.0 / (upperEdge - lowerEdge)
            let row = i * nFreqs

            for k in 0..<nFreqs {
                let f = fftFreqs[k]
                let lower = (f - lowerEdge) / downDiff
                let upper = (upperEdge - f) / upDiff
                let w = max(0.0, min(lower, upper)) * enorm
                weights[row + k] = Float(w)
            }
        }
        return weights
    }

    /// Computes unpadded log-mel spectrogram matching OpenAI Whisper with `max_length=None`.
    /// Returns `[nMels, nFrames]` row-major Float32 array.
    public func logMelSpectrogramArray(audio: [Float]) -> (values: [Float], nFrames: Int) {
        let pad = Self.nFFT / 2 // 200
        guard !audio.isEmpty else {
            return ([], 0)
        }

        // Reflect padding matching torch.stft(..., center=True, pad_mode='reflect').
        let paddedLen = audio.count + 2 * pad
        var padded = [Float](repeating: 0, count: paddedLen)
        for i in 0..<pad {
            let leftIdx = min(pad - i, audio.count - 1)
            padded[i] = audio[leftIdx]
        }
        for i in 0..<audio.count {
            padded[pad + i] = audio[i]
        }
        for i in 0..<pad {
            let rightIdx = max(0, audio.count - 2 - i)
            padded[pad + audio.count + i] = audio[rightIdx]
        }

        // torch.stft gives (paddedLen - nFFT) / hop + 1 frames; Whisper drops the last frame (stft[..., :-1]).
        let totalSTFTFrames = 1 + (paddedLen - Self.nFFT) / Self.hopLength
        let nFrames = max(0, totalSTFTFrames - 1)
        if nFrames == 0 {
            return ([], 0)
        }

        // Build windowed frames matrix [nFrames, nFFT].
        var frames = [Float](repeating: 0, count: nFrames * Self.nFFT)
        padded.withUnsafeBufferPointer { padBuf in
            window.withUnsafeBufferPointer { winBuf in
                frames.withUnsafeMutableBufferPointer { dstBuf in
                    for t in 0..<nFrames {
                        let srcPtr = padBuf.baseAddress!.advanced(by: t * Self.hopLength)
                        let dstPtr = dstBuf.baseAddress!.advanced(by: t * Self.nFFT)
                        vDSP_vmul(srcPtr, 1, winBuf.baseAddress!, 1, dstPtr, 1, vDSP_Length(Self.nFFT))
                    }
                }
            }
        }

        // DFT via BLAS: real = frames * cosMatrix, imag = frames * sinMatrix -> [nFrames, nFreqs].
        var real = [Float](repeating: 0, count: nFrames * Self.nFreqs)
        var imag = [Float](repeating: 0, count: nFrames * Self.nFreqs)
        cblas_sgemm(
            CblasRowMajor, CblasNoTrans, CblasNoTrans,
            Int32(nFrames), Int32(Self.nFreqs), Int32(Self.nFFT),
            1.0, frames, Int32(Self.nFFT),
            cosMatrix, Int32(Self.nFreqs),
            0.0, &real, Int32(Self.nFreqs)
        )
        cblas_sgemm(
            CblasRowMajor, CblasNoTrans, CblasNoTrans,
            Int32(nFrames), Int32(Self.nFreqs), Int32(Self.nFFT),
            1.0, frames, Int32(Self.nFFT),
            sinMatrix, Int32(Self.nFreqs),
            0.0, &imag, Int32(Self.nFreqs)
        )

        // Power magnitudes [nFrames, nFreqs] = real^2 + imag^2.
        let count = nFrames * Self.nFreqs
        var mag = [Float](repeating: 0, count: count)
        var imagSq = [Float](repeating: 0, count: count)
        vDSP_vsq(real, 1, &mag, 1, vDSP_Length(count))
        vDSP_vsq(imag, 1, &imagSq, 1, vDSP_Length(count))
        vDSP_vadd(mag, 1, imagSq, 1, &mag, 1, vDSP_Length(count))

        // Project: melSpec [nMels, nFrames] = melFilters [nMels, nFreqs] * mag^T [nFreqs, nFrames].
        var melSpec = [Float](repeating: 0, count: Self.nMels * nFrames)
        cblas_sgemm(
            CblasRowMajor, CblasNoTrans, CblasTrans,
            Int32(Self.nMels), Int32(nFrames), Int32(Self.nFreqs),
            1.0, melFilters, Int32(Self.nFreqs),
            mag, Int32(Self.nFreqs),
            0.0, &melSpec, Int32(nFrames)
        )

        // log10(max(x, 1e-10))
        let melCount = melSpec.count
        var minVal: Float = 1e-10
        var maxVal: Float = .greatestFiniteMagnitude
        vDSP_vclip(melSpec, 1, &minVal, &maxVal, &melSpec, 1, vDSP_Length(melCount))

        var logSpec = [Float](repeating: 0, count: melCount)
        var n = Int32(melCount)
        vvlog10f(&logSpec, melSpec, &n)

        // clamp >= globalMax - 8.0
        var globalMax: Float = -.greatestFiniteMagnitude
        vDSP_maxv(logSpec, 1, &globalMax, vDSP_Length(melCount))
        var lowClamp = globalMax - 8.0
        var highClamp: Float = .greatestFiniteMagnitude
        vDSP_vclip(logSpec, 1, &lowClamp, &highClamp, &logSpec, 1, vDSP_Length(melCount))

        // (logSpec + 4.0) / 4.0
        var addFour: Float = 4.0
        var divFour: Float = 4.0
        vDSP_vsadd(logSpec, 1, &addFour, &logSpec, 1, vDSP_Length(melCount))
        vDSP_vsdiv(logSpec, 1, &divFour, &logSpec, 1, vDSP_Length(melCount))

        return (logSpec, nFrames)
    }

    /// Returns MLXArray of shape `[1, 80, nFrames]` (no 30 s padding).
    public func logMelSpectrogram(audio: [Float]) -> MLXArray {
        let (values, nFrames) = logMelSpectrogramArray(audio: audio)
        return MLXArray(values, [1, Self.nMels, nFrames])
    }
}
