import Foundation

public enum WhisperTextNormalizer {
    public static func normalize(_ text: String) -> [String] {
        let lowered = text.lowercased()
        var cleaned = ""
        cleaned.reserveCapacity(lowered.count)
        for ch in lowered {
            if ch.isLetter || ch.isNumber || ch == "'" {
                cleaned.append(ch)
            } else {
                cleaned.append(" ")
            }
        }
        return cleaned
            .split(whereSeparator: \.isWhitespace)
            .map { $0.trimmingCharacters(in: CharacterSet(charactersIn: "'")) }
            .filter { !$0.isEmpty }
    }
}

public struct WERMetrics: Sendable, Codable, Equatable {
    public let substitutions: Int
    public let insertions: Int
    public let deletions: Int
    public let referenceWords: Int
    public let wer: Double

    public var totalErrors: Int { substitutions + insertions + deletions }
}

public enum WERCalculator {
    public static func compute(reference: String, hypothesis: String) -> WERMetrics {
        let ref = WhisperTextNormalizer.normalize(reference)
        let hyp = WhisperTextNormalizer.normalize(hypothesis)
        return compute(referenceTokens: ref, hypothesisTokens: hyp)
    }

    public static func compute(referenceTokens ref: [String], hypothesisTokens hyp: [String]) -> WERMetrics {
        let n = ref.count
        let m = hyp.count
        if n == 0 {
            return WERMetrics(substitutions: 0, insertions: m, deletions: 0, referenceWords: 0, wer: m == 0 ? 0 : 1.0)
        }

        var dp = Array(repeating: Array(repeating: (cost: 0, s: 0, i: 0, d: 0), count: m + 1), count: n + 1)
        for r in 1...n { dp[r][0] = (r, 0, 0, r) }
        for c in 1...m { dp[0][c] = (c, 0, c, 0) }

        for r in 1...n {
            for c in 1...m {
                if ref[r - 1] == hyp[c - 1] {
                    dp[r][c] = dp[r - 1][c - 1]
                } else {
                    let sub = dp[r - 1][c - 1]
                    let del = dp[r - 1][c]
                    let ins = dp[r][c - 1]
                    if sub.cost <= del.cost && sub.cost <= ins.cost {
                        dp[r][c] = (sub.cost + 1, sub.s + 1, sub.i, sub.d)
                    } else if del.cost <= ins.cost {
                        dp[r][c] = (del.cost + 1, del.s, del.i, del.d + 1)
                    } else {
                        dp[r][c] = (ins.cost + 1, ins.s, ins.i + 1, ins.d)
                    }
                }
            }
        }

        let final = dp[n][m]
        return WERMetrics(
            substitutions: final.s,
            insertions: final.i,
            deletions: final.d,
            referenceWords: n,
            wer: Double(final.cost) / Double(n)
        )
    }

    public static func aggregate(_ items: [WERMetrics]) -> WERMetrics {
        let s = items.reduce(0) { $0 + $1.substitutions }
        let i = items.reduce(0) { $0 + $1.insertions }
        let d = items.reduce(0) { $0 + $1.deletions }
        let n = items.reduce(0) { $0 + $1.referenceWords }
        return WERMetrics(
            substitutions: s,
            insertions: i,
            deletions: d,
            referenceWords: n,
            wer: n > 0 ? Double(s + i + d) / Double(n) : 0
        )
    }
}

public struct BenchmarkManifestEntry: Sendable, Codable {
    public let id: String
    public let audioPath: String
    public let videoPath: String?
    public let reference: String
    public let noisePath: String?
    public let snrDb: Float?
    public let expectedRegime: String?
    public let avSync: AVSyncDiagnostics?
}

public struct BenchmarkClipResult: Sendable, Codable {
    public let id: String
    public let regime: PhonatoryRegime
    public let hnrDb: Float
    public let snrDb: Float?
    public let reference: String
    public let c1AsrText: String
    public let c2AvsrText: String
    public let c3ZeroVideoText: String
    public let c1Metrics: WERMetrics
    public let c2Metrics: WERMetrics
    public let c3Metrics: WERMetrics
    public let logitMaxAbsDiffVsZeroVideo: Float?
    public let c2CompressionRatio: Float
    public let c2NoSpeechProb: Float
    public let avSync: AVSyncDiagnostics?
}

public struct ReadinessGateStatus: Sendable, Codable {
    public let id: String
    public let name: String
    public let passed: Bool?
    public let detail: String
}

public struct WERBenchmarkReport: Sendable, Codable {
    public let clipCount: Int
    public let beamSize: Int
    public let c1AsrOverall: WERMetrics
    public let c2AvsrOverall: WERMetrics
    public let c3ZeroVideoOverall: WERMetrics
    public let c1Voiced: WERMetrics?
    public let c1Whispered: WERMetrics?
    public let c2NoisyAtOrBelow5Db: WERMetrics?
    public let c1NoisyAtOrBelow5Db: WERMetrics?
    public let deltaWerAv: Double
    public let deltaWerBias: Double
    public let deltaWerRealLipMotion: Double
    public let gates: [ReadinessGateStatus]
    public let clips: [BenchmarkClipResult]
}

/// Runs the 4-condition ablation (`C1: ASR-only`, `C2: AVSR`, `C3: Zero-Video AVSR`)
/// on identical audio/video bytes and evaluates Readiness Gates `G1-G6`.
public enum WERBenchmarkRunner {
    public static func run(
        entries: [BenchmarkManifestEntry],
        engine: MWhisperFlamingoEngine,
        language: String = "en",
        beamSize: Int = 1
    ) throws -> WERBenchmarkReport {
        var clipResults: [BenchmarkClipResult] = []
        clipResults.reserveCapacity(entries.count)

        for entry in entries {
            let audioURL = URL(fileURLWithPath: ModelPaths.expandTilde(entry.audioPath))
            let videoURL = entry.videoPath.map { URL(fileURLWithPath: ModelPaths.expandTilde($0)) }
            let noiseURL = entry.noisePath.map { URL(fileURLWithPath: ModelPaths.expandTilde($0)) }

            var audio = try WavReader.loadMono16k(url: audioURL)
            if let noiseURL, let snrDb = entry.snrDb {
                let noise = try WavReader.loadMono16k(url: noiseURL)
                audio = AudioNoiseMixer.mix(signal: audio, noise: noise, snrDb: snrDb)
            }
            let audioDiag = AudioConditioner.analyze(samples: audio)
            let regime = entry.expectedRegime.flatMap(PhonatoryRegime.init(rawValue:)) ?? audioDiag.regime

            let c1 = try engine.decode(
                audioSamples16k: audio,
                normalizedVideoFrames88x88: nil,
                options: DecodeOptions(language: language, mode: .asr, beamSize: beamSize)
            )
            let c2 = try engine.decode(
                audioURL: audioURL,
                videoURL: videoURL,
                noiseURL: noiseURL,
                snrDb: entry.snrDb,
                options: DecodeOptions(language: language, mode: .avsr, verifyVisualPath: true, beamSize: beamSize)
            )
            let c3 = try engine.decode(
                audioSamples16k: audio,
                normalizedVideoFrames88x88: nil,
                options: DecodeOptions(language: language, mode: .avsr, beamSize: beamSize, zeroVideo: true)
            )

            clipResults.append(BenchmarkClipResult(
                id: entry.id,
                regime: regime,
                hnrDb: audioDiag.hnrDb,
                snrDb: entry.snrDb,
                reference: entry.reference,
                c1AsrText: c1.text,
                c2AvsrText: c2.text,
                c3ZeroVideoText: c3.text,
                c1Metrics: WERCalculator.compute(reference: entry.reference, hypothesis: c1.text),
                c2Metrics: WERCalculator.compute(reference: entry.reference, hypothesis: c2.text),
                c3Metrics: WERCalculator.compute(reference: entry.reference, hypothesis: c3.text),
                logitMaxAbsDiffVsZeroVideo: c2.diagnostics?.logitMaxAbsDiffVsZeroVideo,
                c2CompressionRatio: c2.compressionRatio,
                c2NoSpeechProb: c2.noSpeechProb,
                avSync: entry.avSync
            ))
        }

        return summarize(clips: clipResults, beamSize: beamSize)
    }

    public static func summarize(clips: [BenchmarkClipResult], beamSize: Int) -> WERBenchmarkReport {
        let c1All = WERCalculator.aggregate(clips.map(\.c1Metrics))
        let c2All = WERCalculator.aggregate(clips.map(\.c2Metrics))
        let c3All = WERCalculator.aggregate(clips.map(\.c3Metrics))

        let voiced = clips.filter { $0.regime == .voiced }
        let whispered = clips.filter { $0.regime == .whispered }
        let noisy = clips.filter { ($0.snrDb ?? 99) <= 5.0 }

        let c1Voiced = voiced.isEmpty ? nil : WERCalculator.aggregate(voiced.map(\.c1Metrics))
        let c1Whispered = whispered.isEmpty ? nil : WERCalculator.aggregate(whispered.map(\.c1Metrics))
        let c1Noisy = noisy.isEmpty ? nil : WERCalculator.aggregate(noisy.map(\.c1Metrics))
        let c2Noisy = noisy.isEmpty ? nil : WERCalculator.aggregate(noisy.map(\.c2Metrics))

        let gates = evaluateGates(
            clips: clips,
            c1Voiced: c1Voiced,
            c1Whispered: c1Whispered,
            c1Noisy: c1Noisy,
            c2Noisy: c2Noisy
        )

        return WERBenchmarkReport(
            clipCount: clips.count,
            beamSize: beamSize,
            c1AsrOverall: c1All,
            c2AvsrOverall: c2All,
            c3ZeroVideoOverall: c3All,
            c1Voiced: c1Voiced,
            c1Whispered: c1Whispered,
            c2NoisyAtOrBelow5Db: c2Noisy,
            c1NoisyAtOrBelow5Db: c1Noisy,
            deltaWerAv: c2All.wer - c1All.wer,
            deltaWerBias: c3All.wer - c1All.wer,
            deltaWerRealLipMotion: c2All.wer - c3All.wer,
            gates: gates,
            clips: clips
        )
    }

    public static func evaluateGates(
        clips: [BenchmarkClipResult],
        c1Voiced: WERMetrics?,
        c1Whispered: WERMetrics?,
        c1Noisy: WERMetrics?,
        c2Noisy: WERMetrics?
    ) -> [ReadinessGateStatus] {
        let diffs = clips.compactMap(\.logitMaxAbsDiffVsZeroVideo)
        let diffPassRatio = diffs.isEmpty ? 0 : Double(diffs.filter { $0 > 0.05 }.count) / Double(diffs.count)
        let g1Pass: Bool?
        let g1Detail: String
        if let c1N = c1Noisy, let c2N = c2Noisy, !diffs.isEmpty {
            let delta = c2N.wer - c1N.wer
            g1Pass = delta <= 0.0 && diffPassRatio >= 0.95
            g1Detail = String(format: "noisy dWER=%.2f%%, logitDiff>0.05 on %.0f%%", delta * 100, diffPassRatio * 100)
        } else {
            g1Pass = nil
            g1Detail = "needs <= +5 dB SNR clips with real video"
        }

        let syncs = clips.compactMap(\.avSync)
        let g2Pass: Bool?
        let g2Detail: String
        let g3Pass: Bool?
        let g3Detail: String
        let g4Pass: Bool?
        let g4Detail: String
        if !syncs.isEmpty {
            let maxSkew = syncs.map { abs($0.startSkewMs) }.max() ?? 0
            let maxGap = syncs.map(\.maxInterFrameGapMs).max() ?? 0
            g2Pass = maxSkew <= 20.0 && maxGap <= 60.0
            g2Detail = String(format: "max |skew|=%.1f ms (<=20), max gap=%.1f ms (<=60)", maxSkew, maxGap)

            let minPose = syncs.map(\.poseOkRatio).min() ?? 0
            let minBlur = syncs.map(\.blurOkRatio).min() ?? 0
            g3Pass = minPose >= 0.95 && minBlur >= 0.95
            g3Detail = String(format: "min poseOk=%.0f%%, blurOk=%.0f%% (>=95%%)", minPose * 100, minBlur * 100)

            let min3D = syncs.map(\.warp3DRatio).min() ?? 0
            g4Pass = min3D >= 0.95
            g4Detail = String(format: "min homography3D=%.0f%% (>=95%%)", min3D * 100)
        } else {
            g2Pass = nil; g2Detail = "no live A/V sync telemetry in manifest"
            g3Pass = nil; g3Detail = "no capture blur/pose telemetry in manifest"
            g4Pass = nil; g4Detail = "no 3D frontalization telemetry in manifest"
        }

        let g5Pass: Bool?
        let g5Detail: String
        if let v = c1Voiced {
            let wPart = c1Whispered.map { String(format: ", whispered=%.1f%% (unadapted Whisper ref 18.8%%)", $0.wer * 100) } ?? ""
            g5Pass = v.wer <= 0.05
            g5Detail = String(format: "C1 voiced=%.1f%% (<=5%%)%@", v.wer * 100, wPart)
        } else {
            g5Pass = nil
            g5Detail = "no voiced reference clips"
        }

        let g6 = ReadinessGateStatus(
            id: "G6",
            name: "VSR Backbone Policy",
            passed: true,
            detail: "Whisper-Flamingo is AVSR/ASR only (no .vsr mode). 0 dB VSR hits the 11-viseme homophene ceiling (17.6%-24.7% LRS3, 47.0%-73.7% WildVSR); use USR 2.0 (MIT)/Auto-AVSR (Apache-2.0) or FlowW2N + 30-50 dB SPL whisper."
        )

        return [
            ReadinessGateStatus(id: "G1", name: "Visual Signal Integrity", passed: g1Pass, detail: g1Detail),
            ReadinessGateStatus(id: "G2", name: "Temporal A/V Lock", passed: g2Pass, detail: g2Detail),
            ReadinessGateStatus(id: "G3", name: "Capture & Blur Quality", passed: g3Pass, detail: g3Detail),
            ReadinessGateStatus(id: "G4", name: "3D Frontalization Stability", passed: g4Pass, detail: g4Detail),
            ReadinessGateStatus(id: "G5", name: "Acoustic Regime Triage", passed: g5Pass, detail: g5Detail),
            g6,
        ]
    }
}
