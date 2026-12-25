import Foundation
import MLX

public enum WhisperTextNormalizer {
    public static func normalize(_ text: String) -> [String] {
        text.lowercased().replacingOccurrences(of: "’", with: "'")
            .split { !$0.isLetter && !$0.isNumber && $0 != "'" }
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
        if ref.isEmpty {
            return WERMetrics(
                substitutions: 0, insertions: hyp.count, deletions: 0, referenceWords: 0, wer: hyp.isEmpty ? 0 : 1
            )
        }

        if hyp.isEmpty {
            return WERMetrics(substitutions: 0, insertions: 0, deletions: ref.count, referenceWords: ref.count, wer: 1)
        }

        let emptyRow = Array(repeating: (cost: 0, s: 0, i: 0, d: 0), count: hyp.count + 1)
        var edits = Array(repeating: emptyRow, count: ref.count + 1)
        for row in 1 ... ref.count { edits[row][0] = (row, 0, 0, row) }
        for column in 1 ... hyp.count { edits[0][column] = (column, 0, column, 0) }

        for row in 1 ... ref.count {
            for column in 1 ... hyp.count {
                if ref[row - 1] == hyp[column - 1] {
                    edits[row][column] = edits[row - 1][column - 1]
                } else {
                    let sub = edits[row - 1][column - 1]
                    let del = edits[row - 1][column]
                    let ins = edits[row][column - 1]
                    if sub.cost <= del.cost, sub.cost <= ins.cost {
                        edits[row][column] = (sub.cost + 1, sub.s + 1, sub.i, sub.d)
                    } else if del.cost <= ins.cost {
                        edits[row][column] = (del.cost + 1, del.s, del.i, del.d + 1)
                    } else {
                        edits[row][column] = (ins.cost + 1, ins.s, ins.i + 1, ins.d)
                    }
                }
            }
        }

        let final = edits[ref.count][hyp.count]
        return WERMetrics(
            substitutions: final.s,
            insertions: final.i,
            deletions: final.d,
            referenceWords: ref.count,
            wer: Double(final.cost) / Double(ref.count)
        )
    }

    public static func aggregate(_ items: [WERMetrics]) -> WERMetrics {
        let substitutions = items.reduce(0) { $0 + $1.substitutions }
        let insertions = items.reduce(0) { $0 + $1.insertions }
        let deletions = items.reduce(0) { $0 + $1.deletions }
        let words = items.reduce(0) { $0 + $1.referenceWords }
        return WERMetrics(
            substitutions: substitutions,
            insertions: insertions,
            deletions: deletions,
            referenceWords: words,
            wer: words > 0 ? Double(substitutions + insertions + deletions) / Double(words) : 0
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

public enum WERBenchmarkRunner {
    public static func run(
        entries: [BenchmarkManifestEntry],
        engine: MWhisperFlamingoEngine,
        language: String = "en",
        beamSize: Int = 1
    ) throws -> WERBenchmarkReport {
        var clipResults: [BenchmarkClipResult] = []
        clipResults.reserveCapacity(entries.count)
        let zeroVideoCache = LiveANEResEncoderCache()

        for entry in entries {
            let audioURL = URL(fileURLWithPath: ModelPaths.expandTilde(entry.audioPath))
            let videoURL = entry.videoPath.map { URL(fileURLWithPath: ModelPaths.expandTilde($0)) }
            let noiseURL = entry.noisePath.map { URL(fileURLWithPath: ModelPaths.expandTilde($0)) }

            var audio = try WavReader.loadMono16k(url: audioURL)
            if let noiseURL, let snrDb = entry.snrDb {
                let noise = try WavReader.loadMono16k(url: noiseURL)
                audio = AudioNoiseMixer.mix(signal: audio, noise: noise, snrDb: snrDb)
            }
            let audioDiag = AudioConditioner.analyzeSpeech(samples: audio)
            let regime = entry.expectedRegime.flatMap(PhonatoryRegime.init(rawValue:)) ?? audioDiag.regime

            let encoded = engine.encodeAudio(audio)
            let asr = try engine.decode(
                audio: encoded,
                options: DecodeOptions(language: language, mode: .asr, beamSize: beamSize)
            )
            var realLogits: MLXArray?
            var zeroLogits: MLXArray?
            let avsr = try engine.decode(
                audio: encoded, videoURL: videoURL,
                options: DecodeOptions(language: language, mode: .avsr, beamSize: beamSize)
            ) { realLogits = $0 }
            let zeroVideo = try engine.decode(
                audio: encoded,
                options: DecodeOptions(language: language, mode: .avsr, beamSize: beamSize, zeroVideo: true),
                aneResCache: zeroVideoCache
            ) { zeroLogits = $0 }

            var maxDiff: Float?
            if avsr.videoFrames > 0, let realLogits, let zeroLogits {
                // A short MP4 needs a matching baseline. C3 spans the full audio.
                let baseline = avsr.videoFrames == zeroVideo.videoFrames ? zeroLogits
                    : engine.zeroVideoLogits(xa: encoded.features, frames: avsr.videoFrames, prompt: avsr.promptTokens)
                maxDiff = abs(realLogits - baseline).max().item(Float.self)
            }

            clipResults.append(BenchmarkClipResult(
                id: entry.id,
                regime: regime,
                hnrDb: audioDiag.hnrDb,
                snrDb: entry.snrDb,
                reference: entry.reference,
                c1AsrText: asr.text,
                c2AvsrText: avsr.text,
                c3ZeroVideoText: zeroVideo.text,
                c1Metrics: WERCalculator.compute(reference: entry.reference, hypothesis: asr.text),
                c2Metrics: WERCalculator.compute(reference: entry.reference, hypothesis: avsr.text),
                c3Metrics: WERCalculator.compute(reference: entry.reference, hypothesis: zeroVideo.text),
                logitMaxAbsDiffVsZeroVideo: maxDiff,
                c2CompressionRatio: avsr.compressionRatio,
                c2NoSpeechProb: avsr.noSpeechProb,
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
        if let c1Voiced {
            let whispered = c1Whispered.map {
                String(format: ", whispered=%.1f%% (unadapted Whisper ref 18.8%%)", $0.wer * 100)
            } ?? ""
            g5Pass = c1Voiced.wer <= 0.05
            g5Detail = String(format: "C1 voiced=%.1f%% (<=5%%)%@", c1Voiced.wer * 100, whispered)
        } else {
            g5Pass = nil
            g5Detail = "no voiced reference clips"
        }

        let backbone = ReadinessGateStatus(
            id: "G6",
            name: "VSR Backbone Policy",
            passed: true,
            detail: "Whisper-Flamingo handles ASR and AVSR. USR 2.0 handles video-only speech recognition."
        )

        return [
            ReadinessGateStatus(id: "G1", name: "Visual Signal Integrity", passed: g1Pass, detail: g1Detail),
            ReadinessGateStatus(id: "G2", name: "Temporal A/V Lock", passed: g2Pass, detail: g2Detail),
            ReadinessGateStatus(id: "G3", name: "Capture & Blur Quality", passed: g3Pass, detail: g3Detail),
            ReadinessGateStatus(id: "G4", name: "3D Frontalization Stability", passed: g4Pass, detail: g4Detail),
            ReadinessGateStatus(id: "G5", name: "Acoustic Regime Triage", passed: g5Pass, detail: g5Detail),
            backbone
        ]
    }
}
