import Accelerate
import CD435SignalBus
import CoreMedia
import Foundation

/// Single monotonic timebase matching CoreAudio `AudioTimeStamp.mHostTime` (`CLOCK_UPTIME_RAW`).
public enum MonotonicClock {
    public static func nowNs() -> UInt64 {
        d435_clock_uptime_raw_ns()
    }

    public static func hostTicksToNs(_ ticks: UInt64) -> UInt64 {
        d435_mach_host_ticks_to_ns(ticks)
    }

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
    public let activeSpeechRmsDb: Float
    public let dcOffset: Float
    public let boundaryCrestFactor: Float
    public let postConditionCrestFactor: Float
    public let silenceFloorRatio: Float
    public let hnrDb: Float
    public let estimatedF0Hz: Float?
    public let regime: PhonatoryRegime
    public let clickSuppressed: Bool

    public init(
        peak: Float,
        rmsDb: Float,
        activeSpeechRmsDb: Float,
        dcOffset: Float,
        boundaryCrestFactor: Float,
        postConditionCrestFactor: Float,
        silenceFloorRatio: Float,
        hnrDb: Float,
        estimatedF0Hz: Float?,
        regime: PhonatoryRegime,
        clickSuppressed: Bool
    ) {
        self.peak = peak
        self.rmsDb = rmsDb
        self.activeSpeechRmsDb = activeSpeechRmsDb
        self.dcOffset = dcOffset
        self.boundaryCrestFactor = boundaryCrestFactor
        self.postConditionCrestFactor = postConditionCrestFactor
        self.silenceFloorRatio = silenceFloorRatio
        self.hnrDb = hnrDb
        self.estimatedF0Hz = estimatedF0Hz
        self.regime = regime
        self.clickSuppressed = clickSuppressed
    }
}

/// Conditions live utterances against PTT keyclicks and DC offset, and stratifies
/// voiced vs. whispered (missing F0 voicing cues) speech via pitch autocorrelation HNR.
public enum AudioConditioner {
    private static let minimumTrimmedSamples = 3_200
    private static let clickWindowSamples = 720 // 45 ms at 16 kHz
    private static let fadeSamples = 400 // 25 ms at 16 kHz
    private static let boundaryMetricSamples = 1_600 // 100 ms at 16 kHz
    private static let trimPadSamples = 1_920 // 120 ms at 16 kHz
    private static let trimFrameSamples = 320 // 20 ms at 16 kHz

    public static func conditionLiveUtterance(
        samples rawSamples: [Float],
        startNs: UInt64,
        endNs: UInt64,
        sampleRate: Int = AudioPreprocessor.sampleRate
    ) -> (samples: [Float], startNs: UInt64, endNs: UInt64, diagnostics: AudioDiagnostics) {
        guard !rawSamples.isEmpty else {
            return ([], startNs, endNs, analyze(samples: [], sampleRate: sampleRate))
        }

        var samples = rawSamples
        let dcOffset = mean(samples)
        if abs(dcOffset) > 1e-6 {
            var shift = -dcOffset
            vDSP_vsadd(samples, 1, &shift, &samples, 1, vDSP_Length(samples.count))
        }

        let interiorRms: Float
        if samples.count > minimumTrimmedSamples {
            let edge = min(clickWindowSamples, samples.count / 4)
            interiorRms = rms(samples[edge..<(samples.count - edge)])
        } else {
            interiorRms = rms(samples[...])
        }

        let rawCrest = boundaryCrestFactor(samples, referenceRms: interiorRms)
        var clickSuppressed = false

        // Suppress mechanical PTT keyclicks so AudioPreprocessor's globalMax-8.0 clamp does not
        // compress soft 30-50 dB SPL whispered speech toward the silence floor.
        if samples.count > minimumTrimmedSamples {
            let edge = min(clickWindowSamples, samples.count / 4)
            let leadingPeak = maxAbs(samples[..<edge])
            let trailingPeak = maxAbs(samples[(samples.count - edge)...])
            let trigger = max(3.0 * max(interiorRms, 1e-3), 0.02)
            let clampCeiling = max(1.5 * interiorRms, 0.005)
            let fadeCount = min(fadeSamples, edge)

            if leadingPeak > trigger {
                clampAndFadeEdge(&samples, start: 0, count: edge, fadeCount: fadeCount, ceiling: clampCeiling, fadeIn: true)
                clickSuppressed = true
            }
            if trailingPeak > trigger {
                clampAndFadeEdge(&samples, start: samples.count - edge, count: edge, fadeCount: fadeCount, ceiling: clampCeiling, fadeIn: false)
                clickSuppressed = true
            }
        }

        var adjustedStartNs = startNs
        var adjustedEndNs = endNs
        if samples.count > minimumTrimmedSamples {
            let (trimStart, trimEnd) = deadSilenceBounds(samples, threshold: 2e-4)
            let remaining = trimEnd - trimStart
            if remaining >= minimumTrimmedSamples, (trimStart > 0 || trimEnd < samples.count) {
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

        let postCrest = boundaryCrestFactor(samples, referenceRms: interiorRms)
        let diag = analyze(
            samples: samples,
            sampleRate: sampleRate,
            dcOffsetOverride: dcOffset,
            boundaryCrestOverride: rawCrest,
            postCrestOverride: postCrest,
            clickSuppressed: clickSuppressed
        )
        return (samples, adjustedStartNs, adjustedEndNs, diag)
    }

    public static func analyze(
        samples: [Float],
        sampleRate: Int = AudioPreprocessor.sampleRate,
        dcOffsetOverride: Float? = nil,
        boundaryCrestOverride: Float? = nil,
        postCrestOverride: Float? = nil,
        clickSuppressed: Bool = false
    ) -> AudioDiagnostics {
        guard !samples.isEmpty else {
            return AudioDiagnostics(
                peak: 0,
                rmsDb: -96.0,
                activeSpeechRmsDb: -96.0,
                dcOffset: 0,
                boundaryCrestFactor: 0,
                postConditionCrestFactor: 0,
                silenceFloorRatio: 1.0,
                hnrDb: -40.0,
                estimatedF0Hz: nil,
                regime: .silent,
                clickSuppressed: clickSuppressed
            )
        }

        let peak = maxAbs(samples[...])
        let totalRms = rms(samples[...])
        let totalRmsDb = toDb(totalRms)
        let dc = dcOffsetOverride ?? mean(samples)
        let rawCrest = boundaryCrestOverride ?? boundaryCrestFactor(samples, referenceRms: totalRms)
        let postCrest = postCrestOverride ?? rawCrest

        // Digital silence fraction over 10 ms hop frames.
        let hop10ms = max(1, sampleRate / 100)
        var silentFrames = 0
        var totalShortFrames = 0
        for start in stride(from: 0, to: samples.count, by: hop10ms) {
            let end = min(start + hop10ms, samples.count)
            if end - start < hop10ms / 2 { continue }
            totalShortFrames += 1
            if rms(samples[start..<end]) <= 1e-5 {
                silentFrames += 1
            }
        }
        let silenceRatio = totalShortFrames > 0 ? Float(silentFrames) / Float(totalShortFrames) : 1.0

        // Frame-based autocorrelation F0 / HNR analysis (25 ms frame, 12.5 ms hop, 80-400 Hz).
        let frameLen = max(64, sampleRate / 40)
        let hopLen = max(32, frameLen / 2)
        let minLag = max(1, sampleRate / 400)
        let maxLag = min(frameLen / 2, sampleRate / 80)

        var frameRmsValues: [(start: Int, value: Float)] = []
        for start in stride(from: 0, through: max(0, samples.count - frameLen), by: hopLen) {
            let end = start + frameLen
            if end > samples.count { break }
            frameRmsValues.append((start: start, value: rms(samples[start..<end])))
        }

        let sortedRms = frameRmsValues.map(\.value).sorted()
        let maxFrameRms = sortedRms.last ?? 0
        let activeThreshold = max(8e-4, maxFrameRms * 0.20)
        let activeFrames = frameRmsValues.filter { $0.value >= activeThreshold }
        let activeRmsDb = activeFrames.isEmpty
            ? totalRmsDb
            : toDb(activeFrames.reduce(0.0) { $0 + $1.value } / Float(activeFrames.count))

        guard peak >= 0.002, !activeFrames.isEmpty, maxLag > minLag else {
            return AudioDiagnostics(
                peak: peak,
                rmsDb: totalRmsDb,
                activeSpeechRmsDb: activeRmsDb,
                dcOffset: dc,
                boundaryCrestFactor: rawCrest,
                postConditionCrestFactor: postCrest,
                silenceFloorRatio: silenceRatio,
                hnrDb: -40.0,
                estimatedF0Hz: nil,
                regime: peak < 0.002 ? .silent : .whispered,
                clickSuppressed: clickSuppressed
            )
        }

        var rMaxValues: [Float] = []
        var f0Values: [Float] = []
        var scratch = [Float](repeating: 0, count: frameLen)
        rMaxValues.reserveCapacity(activeFrames.count)

        for frame in activeFrames {
            for i in 0..<frameLen {
                scratch[i] = samples[frame.start + i]
            }
            let fMean = mean(scratch)
            var shift = -fMean
            vDSP_vsadd(scratch, 1, &shift, &scratch, 1, vDSP_Length(frameLen))

            var bestR: Float = 0
            var bestLag = minLag
            scratch.withUnsafeBufferPointer { buf in
                guard let base = buf.baseAddress else { return }
                for lag in minLag...maxLag {
                    let count = vDSP_Length(frameLen - lag)
                    var dot: Float = 0
                    var e0: Float = 0
                    var e1: Float = 0
                    vDSP_dotpr(base, 1, base.advanced(by: lag), 1, &dot, count)
                    vDSP_dotpr(base, 1, base, 1, &e0, count)
                    vDSP_dotpr(base.advanced(by: lag), 1, base.advanced(by: lag), 1, &e1, count)
                    let denom = sqrtf(max(e0 * e1, 1e-12))
                    let r = min(0.9999, max(0, dot / denom))
                    if r > bestR {
                        bestR = r
                        bestLag = lag
                    }
                }
            }
            rMaxValues.append(bestR)
            if bestR > 0.55 {
                f0Values.append(Float(sampleRate) / Float(bestLag))
            }
        }

        rMaxValues.sort()
        let medianR = rMaxValues[rMaxValues.count / 2]
        let clampedR = min(0.9999, max(1e-4, medianR))
        let hnrDb = 10.0 * log10f(clampedR / max(1.0 - clampedR, 1e-4))
        let medianF0: Float? = f0Values.isEmpty ? nil : f0Values.sorted()[f0Values.count / 2]
        let regime: PhonatoryRegime = hnrDb > 4.5 ? .voiced : .whispered

        return AudioDiagnostics(
            peak: peak,
            rmsDb: totalRmsDb,
            activeSpeechRmsDb: activeRmsDb,
            dcOffset: dc,
            boundaryCrestFactor: rawCrest,
            postConditionCrestFactor: postCrest,
            silenceFloorRatio: silenceRatio,
            hnrDb: hnrDb,
            estimatedF0Hz: medianF0,
            regime: regime,
            clickSuppressed: clickSuppressed
        )
    }

    private static func clampAndFadeEdge(
        _ samples: inout [Float],
        start: Int,
        count: Int,
        fadeCount: Int,
        ceiling: Float,
        fadeIn: Bool
    ) {
        for i in 0..<count {
            let idx = start + i
            var s = samples[idx]
            if abs(s) > ceiling {
                s = s > 0 ? ceiling : -ceiling
            }
            let edgePos = fadeIn ? i : (count - 1 - i)
            if edgePos < fadeCount {
                let phase = Double(edgePos) / Double(max(fadeCount, 1))
                let gain = Float(0.5 * (1.0 - cos(Double.pi * phase)))
                s *= gain
            }
            samples[idx] = s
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

    private static func boundaryCrestFactor(_ samples: [Float], referenceRms: Float) -> Float {
        guard !samples.isEmpty else { return 0 }
        let edge = min(boundaryMetricSamples, samples.count)
        let peak = max(maxAbs(samples[..<edge]), maxAbs(samples[(samples.count - edge)...]))
        return peak / max(referenceRms, 1e-6)
    }

    private static func mean(_ values: [Float]) -> Float {
        guard !values.isEmpty else { return 0 }
        var out: Float = 0
        vDSP_meanv(values, 1, &out, vDSP_Length(values.count))
        return out
    }

    private static func rms(_ slice: ArraySlice<Float>) -> Float {
        guard !slice.isEmpty else { return 0 }
        var ms: Float = 0
        slice.withUnsafeBufferPointer { buf in
            guard let base = buf.baseAddress else { return }
            vDSP_measqv(base, 1, &ms, vDSP_Length(buf.count))
        }
        return sqrtf(max(ms, 0))
    }

    private static func maxAbs(_ slice: ArraySlice<Float>) -> Float {
        guard !slice.isEmpty else { return 0 }
        var m: Float = 0
        slice.withUnsafeBufferPointer { buf in
            guard let base = buf.baseAddress else { return }
            vDSP_maxmgv(base, 1, &m, vDSP_Length(buf.count))
        }
        return m
    }

    private static func toDb(_ rms: Float) -> Float {
        rms > 1e-6 ? 20.0 * log10f(rms) : -96.0
    }
}
