import Accelerate
import CoreMedia
import Foundation

public enum MonotonicClock {
    public static func nowNs() -> UInt64 { clock_gettime_nsec_np(CLOCK_UPTIME_RAW) }

    public static func cmTimeToUptimeNs(_ time: CMTime) -> UInt64 {
        guard time.isValid, time.isNumeric else { return nowNs() }
        let sec = time.seconds
        guard sec.isFinite, sec > 0 else { return nowNs() }
        let candidateNs = UInt64(sec * 1_000_000_000.0)
        let now = nowNs()
        // Reject cameras whose sample timestamps are stream-relative instead of host-clock uptime.
        let delta = candidateNs >= now ? (candidateNs - now) : (now - candidateNs)
        return delta <= 60_000_000_000 ? candidateNs : now
    }
}

public enum PhonatoryRegime: String, Sendable, Codable, Equatable {
    case voiced
    case whispered
    case silent
}

public struct AudioDiagnostics: Sendable, Codable, Equatable {
    public let peak: Float
    public let rmsDb: Float
}

public enum AudioConditioner {
    private static let minimumTrimmedSamples = 3_200
    private static let clickWindowSamples = 720 // 45 ms at 16 kHz
    private static let fadeSamples = 400 // 25 ms at 16 kHz
    private static let trimPadSamples = 1_920 // 120 ms at 16 kHz
    private static let trimFrameSamples = 320 // 20 ms at 16 kHz

    public static func conditionLiveUtterance(
        samples rawSamples: [Float],
        startNs: UInt64,
        endNs: UInt64,
        sampleRate: Int = AudioPreprocessor.sampleRate
    ) -> CapturedAudioUtterance {
        guard !rawSamples.isEmpty else {
            return CapturedAudioUtterance(samples: [], startNs: startNs, endNs: endNs, diagnostics: .init(peak: 0, rmsDb: -96))
        }

        var samples = rawSamples
        let dcOffset = vDSP.mean(samples)
        if abs(dcOffset) > 1e-6 {
            vDSP.add(-dcOffset, samples, result: &samples)
        }

        // Clamp PTT key clicks before Whisper's global maximum sets the floor for quiet speech.
        if samples.count > minimumTrimmedSamples {
            let edge = min(clickWindowSamples, samples.count / 4)
            let interiorRms = rms(samples[edge..<(samples.count - edge)])
            let trigger = max(3 * interiorRms, 0.02)
            let ceiling = max(1.5 * interiorRms, 0.005)
            if maxAbs(samples[..<edge]) > trigger {
                clampAndFadeEdge(&samples, count: edge, ceiling: ceiling, leading: true)
            }
            if maxAbs(samples.suffix(edge)) > trigger {
                clampAndFadeEdge(&samples, count: edge, ceiling: ceiling, leading: false)
            }
        }

        var adjustedStartNs = startNs
        var adjustedEndNs = endNs
        if samples.count > minimumTrimmedSamples {
            let (trimStart, trimEnd) = deadSilenceBounds(samples, threshold: 2e-4)
            let remaining = trimEnd - trimStart
            if remaining >= minimumTrimmedSamples, remaining < samples.count {
                let nsPerSample = 1_000_000_000.0 / Double(max(sampleRate, 1))
                let leadNs = UInt64(Double(trimStart) * nsPerSample)
                let tailNs = UInt64(Double(samples.count - trimEnd) * nsPerSample)
                adjustedStartNs = startNs &+ leadNs
                adjustedEndNs = adjustedEndNs >= adjustedStartNs + tailNs
                    ? (adjustedEndNs - tailNs)
                    : adjustedStartNs + UInt64(Double(remaining) * nsPerSample)
                samples = Array(samples[trimStart..<trimEnd])
            }
        }

        let diagnostics = AudioDiagnostics(peak: maxAbs(samples[...]), rmsDb: toDb(rms(samples[...])))
        return CapturedAudioUtterance(
            samples: samples, startNs: adjustedStartNs, endNs: adjustedEndNs, diagnostics: diagnostics
        )
    }

    // Only the offline WER gates need the harmonic-to-noise ratio.
    static func analyzeSpeech(samples: [Float]) -> (regime: PhonatoryRegime, hnrDb: Float) {
        guard maxAbs(samples[...]) >= 0.002 else { return (.silent, -40) }
        let length = AudioPreprocessor.sampleRate / 40
        let lags = (AudioPreprocessor.sampleRate / 400)...(AudioPreprocessor.sampleRate / 80)
        let starts = stride(from: 0, through: samples.count - length, by: length / 2)
        let levels = starts.map { rms(samples[$0..<($0 + length)]) }
        let threshold = max(8e-4, (levels.max() ?? 0) * 0.2)
        var correlations = [Float]()
        var frame = [Float](repeating: 0, count: length + lags.upperBound)
        var dots = [Float](repeating: 0, count: lags.count)
        for (start, level) in zip(starts, levels) where level >= threshold {
            let window = samples[start..<(start + length)]
            let offset = vDSP.mean(window)
            for index in 0..<length { frame[index] = samples[start + index] - offset }
            frame.withUnsafeBufferPointer { data in
                let base = data.baseAddress!
                vDSP_conv(base + lags.lowerBound, 1, base, 1, &dots, 1, vDSP_Length(dots.count), vDSP_Length(length))
            }
            var left = vDSP.sumOfSquares(frame[..<(length - lags.lowerBound)])
            var right = vDSP.sumOfSquares(frame[lags.lowerBound..<length])
            var best: Float = 0
            for (lag, dot) in zip(lags, dots) {
                best = max(best, dot / sqrtf(max(left * right, 1e-12)))
                let tail = frame[length - lag - 1]
                left -= tail * tail
                right -= frame[lag] * frame[lag]
            }
            correlations.append(best)
        }
        guard !correlations.isEmpty else { return (.whispered, -40) }
        let median = min(0.9999, max(1e-4, correlations.sorted()[correlations.count / 2]))
        let hnr = 10 * log10f(median / (1 - median))
        return (hnr > 4.5 ? .voiced : .whispered, hnr)
    }

    private static func clampAndFadeEdge(_ samples: inout [Float], count: Int, ceiling: Float, leading: Bool) {
        let fade = min(fadeSamples, count)
        for offset in 0..<count {
            let index = leading ? offset : samples.count - 1 - offset
            let clamped = min(ceiling, max(-ceiling, samples[index]))
            let phase = Double(min(offset, fade)) / Double(fade)
            samples[index] = clamped * Float(0.5 * (1 - cos(.pi * phase)))
        }
    }

    private static func deadSilenceBounds(_ samples: [Float], threshold: Float) -> (Int, Int) {
        var firstActive: Int?
        var lastActive: Int?
        for start in stride(from: 0, to: samples.count, by: trimFrameSamples) {
            let end = min(start + trimFrameSamples, samples.count)
            if maxAbs(samples[start..<end]) >= threshold {
                if firstActive == nil { firstActive = start }
                lastActive = end
            }
        }
        guard let first = firstActive, let last = lastActive else {
            return (0, samples.count)
        }
        return (max(0, first - trimPadSamples), min(samples.count, last + trimPadSamples))
    }

    private static func rms(_ slice: ArraySlice<Float>) -> Float {
        slice.isEmpty ? 0 : vDSP.rootMeanSquare(slice)
    }

    private static func maxAbs(_ slice: ArraySlice<Float>) -> Float {
        slice.isEmpty ? 0 : vDSP.maximumMagnitude(slice)
    }

    static func toDb(_ rms: Float) -> Float {
        rms > 1e-6 ? 20 * log10f(rms) : -96
    }
}
