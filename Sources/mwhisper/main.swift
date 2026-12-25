import Foundation
import MWhisperFlamingo
import os

private func usage() -> Never {
    fputs(
        """
        Usage:
          mwhisper convert --input <ckpt.pt> --output <model.safetensors> [--fp16] [--manifest <path.json>]
          mwhisper decode --weights <model.safetensors> --audio <clip_16k.wav> [--video <mouth_96x96.mp4>] --lang <en|pl|...> --mode <avsr|asr> [--beam <n>] [--zero-video] [--visual-gate-scale <f>] [--verify-visual]
          mwhisper decode --mode vsr --video <mouth_96x96.mp4> [--weights <usr2.safetensors>]
          mwhisper eval --manifest <manifest.json> [--weights <model.safetensors>] [--lang <en|pl|...>] [--beam <n>] [--output <report.json>]
          mwhisper live [--weights <model.safetensors>] [--models-dir <dir>] [--lang <en|pl|...>] [--mode <avsr|asr|vsr>] [--beam <n>] [--camera <substring>] [--d435-sock <path>] [--headless]
          mwhisper d435-stream --ctrl-sock <path> [--ready <path>]
          mwhisper download <usr2|usr2-huge|small|medium|large-v2|large-v2-clean|en-x-large|face-landmarker|all|--list> [--dir <dir>] [--no-convert] [--remove-pt]
          mwhisper permissions [--open-settings] [--always-open-settings]
        \n
        """,
        stderr
    )
    exit(1)
}

private func parseArgs(_ args: [String]) -> (flags: Set<String>, options: [String: String], positional: [String]) {
    var flags = Set<String>()
    var options: [String: String] = [:]
    var positional: [String] = []
    var i = 0
    while i < args.count {
        let arg = args[i]
        if arg.hasPrefix("--") {
            let key = String(arg.dropFirst(2))
            if i + 1 < args.count && !args[i + 1].hasPrefix("--") {
                options[key] = args[i + 1]
                i += 2
            } else {
                flags.insert(key)
                i += 1
            }
        } else {
            positional.append(arg)
            i += 1
        }
    }
    return (flags, options, positional)
}

private func fileURL(_ path: String) -> URL {
    URL(fileURLWithPath: ModelPaths.expandTilde(path))
}

private func formatStats(_ s: TensorStats) -> String {
    String(
        format: "%@ shape=%@ dtype=%@ finite=%@ mean=%.5f std=%.5f min=%.5f max=%.5f",
        s.name, "\(s.shape)", s.dtype, s.allFinite ? "true" : "FALSE",
        s.mean, s.std, s.minVal, s.maxVal
    )
}

let arguments = Array(CommandLine.arguments.dropFirst())
let subcommand: String
let restArgs: [String]
if let first = arguments.first {
    subcommand = first
    restArgs = Array(arguments.dropFirst())
} else if Bundle.main.bundlePath.hasSuffix(".app") {
    subcommand = "live"
    restArgs = []
} else {
    usage()
}
let (flags, options, positional) = parseArgs(restArgs)

do {
    switch subcommand {
    case "convert":
        guard let inputPath = options["input"], let outputPath = options["output"] else {
            usage()
        }
        let manifest = try SafetensorsConverter.convert(.init(
            inputURL: fileURL(inputPath),
            outputURL: fileURL(outputPath),
            manifestURL: options["manifest"].map(fileURL),
            fp16: flags.contains("fp16")
        ))
        print("Skipped keys (\(manifest.skippedKeys.count)):")
        for k in manifest.skippedKeys {
            print("  - \(k)")
        }

    case "decode":
        if options["mode"] == "vsr" {
            guard let path = options["video"] else { usage() }
            guard (options["lang"] ?? "en") == "en" else { throw RecognitionError.englishOnly }
            let weights = options["weights"].map(fileURL)
                ?? ModelPaths.resolveDefaultWeightsURL(explicitDir: directoryURL(options["models-dir"]), mode: .vsr)
            guard FileManager.default.fileExists(atPath: weights.path) else { throw RecognitionError.requiresUSR }
            let engine = try USR2Engine(weightsURL: weights)
            let result = try engine.decode(videoURL: fileURL(path))
            print("\(engine.variant.name) | English VSR | \(result.videoFrames) frames | greedy")
            print("Generated tokens: \(result.generatedTokens)")
            print("Transcript: \(result.text)")
            print(String(format: "Total: %.3fs | RTF: %.3f | MLX peak: %.0f MiB",
                         result.totalTimeSec, result.rtf, Double(result.peakMemoryBytes) / 1_048_576))
            break
        }
        guard let weightsPath = options["weights"], let audioPath = options["audio"] else {
            usage()
        }
        let lang = options["lang"] ?? "en"
        let mode = parseDecodeMode(options)
        let snrDb = options["snr"].flatMap { Float($0) }
        let beamSize = options["beam"].flatMap(Int.init) ?? 1
        let visualGateScale = options["visual-gate-scale"].flatMap(Float.init) ?? 1.0

        let tLoad0 = CFAbsoluteTimeGetCurrent()
        let engine = try MWhisperFlamingoEngine(weightsURL: fileURL(weightsPath))
        let loadSec = CFAbsoluteTimeGetCurrent() - tLoad0

        let r = engine.loadReport
        print(String(
            format: "Loaded %d tensors (%d params) in %.2fs dtypes=%@",
            r.tensorCount, r.totalParams, loadSec, "\(r.dtypeCounts)"
        ))
        print("Config: \(engine.model.config.summary)")
        if !r.skippedKeys.isEmpty {
            print("Skipped checkpoint keys (\(r.skippedKeys.count)): \(r.skippedKeys.joined(separator: ", "))")
        }

        let result = try engine.decode(
            audioURL: fileURL(audioPath),
            videoURL: options["video"].map(fileURL),
            noiseURL: options["noise"].map(fileURL),
            snrDb: snrDb,
            options: DecodeOptions(
                language: lang,
                mode: mode,
                verifyVisualPath: flags.contains("verify-visual"),
                beamSize: beamSize,
                zeroVideo: flags.contains("zero-video"),
                visualGateScale: visualGateScale
            )
        )

        print("Language: \(result.language) | Mode: \(result.effectiveMode.rawValue) (requested: \(result.requestedMode.rawValue), beam=\(result.beamSize))")
        print("Prompt tokens: \(result.promptTokens)")
        print("Generated tokens (\(result.generatedTokens.count)): \(result.generatedTokens)")
        print("Transcript: \(result.text)")
        print(String(
            format: "Audio: %.3fs (%d mel frames) | Video: %d frames | Encode: %.3fs | Decode: %.3fs | Total: %.3fs | RTF: %.3f | Peak Metal: %.1f MB | noSpeech=%.3f cr=%.2f",
            result.audioDurationSec, result.audioFrames, result.videoFrames,
            result.encodeTimeSec, result.decodeTimeSec, result.totalTimeSec,
            result.rtf, Double(result.peakMemoryBytes) / (1024.0 * 1024.0),
            result.noSpeechProb, result.compressionRatio
        ))
        let gateSummary = result.gateTanhValues.map {
            String(format: "L%d(a=%.3f,f=%.3f)", $0.layer, $0.attnGateTanh, $0.ffGateTanh)
        }.joined(separator: " ")
        print("Gates tanh: \(gateSummary)")

        if let d = result.diagnostics {
            print("Diagnostics:")
            print("  " + formatStats(d.audioFeatures))
            if let v = d.videoInput { print("  " + formatStats(v)) }
            if let xv = d.visualFeatures { print("  " + formatStats(xv)) }
            print("  " + formatStats(d.firstStepLogits))
            if let maxD = d.logitMaxAbsDiffVsZeroVideo, let meanD = d.logitMeanAbsDiffVsZeroVideo {
                print(String(format: "  real_vs_zero_video_logits: max_abs_diff=%.6f mean_abs_diff=%.6f", maxD, meanD))
            }
        }

    case "download":
        let explicitDir = directoryURL(options["dir"])
        let targetDir = ModelCatalog.defaultDownloadDirectory(explicitDir: explicitDir)
        var requested = positional
        if let modelOpt = options["model"] {
            requested.append(modelOpt)
        }
        let shouldList = flags.contains("list")
            || requested.isEmpty
            || (requested.count == 1 && requested[0].lowercased() == "list")
        if shouldList {
            print("Models directory: \(targetDir.path)")
            for entry in ModelCatalog.entries {
                let sizeGB = Double(entry.expectedBytes) / 1_000_000_000.0
                let sizeStr = entry.expectedBytes >= 1_000_000_000
                    ? String(format: "%5.2f GB", sizeGB)
                    : String(format: "%5.1f MB", Double(entry.expectedBytes) / 1_000_000.0)
                let installed = ModelDownloader.installedURL(for: entry, in: targetDir) != nil
                    || ModelPaths.searchDirectories(explicitDir: explicitDir).contains {
                        ModelDownloader.installedURL(for: entry, in: $0) != nil
                    }
                let status = installed ? "installed" : "available"
                print(String(format: "  %-16@ %@  %-9@  %@", entry.id, sizeStr, status, entry.title))
            }
            break
        }

        let convertToFP16 = !flags.contains("no-convert")
        let removeSourcePt = flags.contains("remove-pt")
        var entriesToFetch: [ModelCatalogEntry] = []
        for rawName in requested {
            let candidates: [ModelCatalogEntry]
            if rawName.lowercased() == "all" {
                candidates = ModelCatalog.allBundleIDs.compactMap(ModelCatalog.entry(named:))
            } else if let entry = ModelCatalog.entry(named: rawName) {
                candidates = [entry]
            } else {
                throw ModelDownloaderError.unknownModel(rawName)
            }
            for entry in candidates where !entriesToFetch.contains(entry) {
                entriesToFetch.append(entry)
            }
        }

        let isTTY = isatty(STDOUT_FILENO) != 0
        let lastLinePrintTime = OSAllocatedUnfairLock(initialState: CFAbsoluteTime(0))
        for entry in entriesToFetch {
            _ = try ModelDownloader.download(
                entry,
                to: targetDir,
                convertToFP16: convertToFP16,
                removeSourcePt: removeSourcePt
            ) { @Sendable event in
                switch event {
                case .alreadyInstalled(let e, let url):
                    print("[\(e.id)] Already installed: \(url.path)")
                case .downloading(let e, let got, let total, let bps):
                    let line = ModelDownloader.progressLine(
                        prefix: "[\(e.id)]",
                        downloadedBytes: got, totalBytes: total, bytesPerSecond: bps, fractionDigits: 1
                    )
                    if isTTY {
                        print("\r\(line)   ", terminator: "")
                    } else {
                        let now = CFAbsoluteTimeGetCurrent()
                        let due = lastLinePrintTime.withLock { last in
                            guard now - last >= 2 || (total > 0 && got >= total) else { return false }
                            last = now
                            return true
                        }
                        if due { print(line) }
                    }
                case .converting(let e, let inputURL, let outputURL):
                    if isTTY { print("") }
                    print("[\(e.id)] Converting \(inputURL.lastPathComponent) -> \(outputURL.lastPathComponent) (FP16)...")
                case .finished(let e, let url):
                    if isTTY { print("") }
                    print("[\(e.id)] Ready: \(url.path)")
                }
                fflush(stdout)
            }
        }

    case "eval":
        guard let manifestPath = options["manifest"] else { usage() }
        let lang = options["lang"] ?? "en"
        let beamSize = options["beam"].flatMap(Int.init) ?? 1
        let weightsURL = options["weights"].map(fileURL) ?? ModelPaths.resolveDefaultWeightsURL()
        let manifestData = try Data(contentsOf: fileURL(manifestPath))
        let entries = try JSONDecoder().decode([BenchmarkManifestEntry].self, from: manifestData)
        let engine = try MWhisperFlamingoEngine(weightsURL: weightsURL)
        let report = try WERBenchmarkRunner.run(entries: entries, engine: engine, language: lang, beamSize: beamSize)
        print(String(
            format: "Clips: %d | beam=%d | C1 ASR=%.2f%% | C2 AVSR=%.2f%% | C3 ZeroVideo=%.2f%% | dWER_AV=%+.2f%% (bias=%+.2f%%, lip=%+.2f%%)",
            report.clipCount, report.beamSize,
            report.c1AsrOverall.wer * 100, report.c2AvsrOverall.wer * 100, report.c3ZeroVideoOverall.wer * 100,
            report.deltaWerAv * 100, report.deltaWerBias * 100, report.deltaWerRealLipMotion * 100
        ))
        for gate in report.gates {
            let status = gate.passed.map { $0 ? "PASS" : "FAIL" } ?? "SKIP"
            print("  [\(status)] \(gate.id) \(gate.name): \(gate.detail)")
        }
        if let outPath = options["output"] {
            let enc = JSONEncoder()
            enc.outputFormatting = [.prettyPrinted, .sortedKeys]
            try enc.encode(report).write(to: fileURL(outPath))
            print("Report written to \(outPath)")
        }

    case "live":
        try LiveCLI.run(flags: flags, options: options)

    case "d435-stream":
        guard let sockPath = options["ctrl-sock"] else { usage() }
        exit(D435CaptureNode0.run(
            controlSocketPath: sockPath,
            readyFilePath: options["ready"]
        ))

    case "permissions":
        LivePermissions.runPermissionsHelper(flags: flags)

    default:
        usage()
    }
} catch {
    let message = (error as? LocalizedError)?.errorDescription ?? String(describing: error)
    fputs("Error: \(message)\n", stderr)
    exit(1)
}
