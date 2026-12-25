import Foundation
import MWhisperFlamingo

private func usage() -> Never {
    fputs(
        """
        Usage:
          mwhisper convert --input <ckpt.pt> --output <model.safetensors> [--fp16] [--manifest <path.json>]
          mwhisper decode --weights <model.safetensors> --audio <clip_16k.wav> [--video <mouth_96x96.mp4>] --lang <en|pl|...> --mode <avsr|asr> [--verify-visual]
          mwhisper live [--weights <model.safetensors>] [--models-dir <dir>] [--lang <en|pl|...>] [--mode <avsr|asr>] [--camera <substring>] [--headless]
          mwhisper download <small|medium|large-v2|large-v2-clean|en-x-large|face-landmarker|all|--list> [--dir <dir>] [--no-convert] [--remove-pt]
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
        let manifestURL = options["manifest"].map { URL(fileURLWithPath: ModelPaths.expandTilde($0)) }
        let manifest = try SafetensorsConverter.convert(.init(
            inputURL: URL(fileURLWithPath: ModelPaths.expandTilde(inputPath)),
            outputURL: URL(fileURLWithPath: ModelPaths.expandTilde(outputPath)),
            manifestURL: manifestURL,
            fp16: flags.contains("fp16")
        ))
        print("Skipped keys (\(manifest.skippedKeys.count)):")
        for k in manifest.skippedKeys {
            print("  - \(k)")
        }

    case "decode":
        guard let weightsPath = options["weights"], let audioPath = options["audio"] else {
            usage()
        }
        let lang = options["lang"] ?? "en"
        let modeStr = options["mode"] ?? "avsr"
        guard let mode = DecodeMode(rawValue: modeStr) else {
            fputs("Invalid --mode '\(modeStr)' (expected avsr or asr)\n", stderr)
            exit(1)
        }
        let videoURL = options["video"].map { URL(fileURLWithPath: ModelPaths.expandTilde($0)) }
        let noiseURL = options["noise"].map { URL(fileURLWithPath: ModelPaths.expandTilde($0)) }
        let snrDb = options["snr"].flatMap { Float($0) }

        let tLoad0 = CFAbsoluteTimeGetCurrent()
        let engine = try MWhisperFlamingoEngine(weightsURL: URL(fileURLWithPath: ModelPaths.expandTilde(weightsPath)))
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
            audioURL: URL(fileURLWithPath: ModelPaths.expandTilde(audioPath)),
            videoURL: videoURL,
            noiseURL: noiseURL,
            snrDb: snrDb,
            options: DecodeOptions(
                language: lang,
                mode: mode,
                verifyVisualPath: flags.contains("verify-visual")
            )
        )

        print("Language: \(result.language) | Mode: \(result.effectiveMode.rawValue) (requested: \(result.requestedMode.rawValue))")
        print("Prompt tokens: \(result.promptTokens)")
        print("Generated tokens (\(result.generatedTokens.count)): \(result.generatedTokens)")
        print("Transcript: \(result.text)")
        print(String(
            format: "Audio: %.3fs (%d mel frames) | Video: %d frames | Encode: %.3fs | Decode: %.3fs | Total: %.3fs | RTF: %.3f | Peak Metal: %.1f MB",
            result.audioDurationSec, result.audioFrames, result.videoFrames,
            result.encodeTimeSec, result.decodeTimeSec, result.totalTimeSec,
            result.rtf, Double(result.peakMemoryBytes) / (1024.0 * 1024.0)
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
        let explicitDir: URL? = options["dir"].flatMap { raw in
            let expanded = ModelPaths.expandTilde(raw)
            return expanded.isEmpty ? nil : URL(fileURLWithPath: expanded).standardizedFileURL
        }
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
            if rawName.lowercased() == "all" {
                for id in ModelCatalog.allBundleIDs {
                    if let entry = ModelCatalog.entry(named: id), !entriesToFetch.contains(entry) {
                        entriesToFetch.append(entry)
                    }
                }
                continue
            }
            guard let entry = ModelCatalog.entry(named: rawName) else {
                throw ModelDownloaderError.unknownModel(rawName)
            }
            if !entriesToFetch.contains(entry) {
                entriesToFetch.append(entry)
            }
        }

        let isTTY = isatty(STDOUT_FILENO) != 0
        var lastLinePrintTime: CFAbsoluteTime = 0
        for entry in entriesToFetch {
            _ = try ModelDownloader.download(
                entry,
                to: targetDir,
                convertToFP16: convertToFP16,
                removeSourcePt: removeSourcePt
            ) { event in
                switch event {
                case .alreadyInstalled(let e, let url):
                    print("[\(e.id)] Already installed: \(url.path)")
                    fflush(stdout)
                case .downloading(let e, let got, let total, let bps):
                    let gotMB = Double(got) / (1024.0 * 1024.0)
                    let totalMB = total > 0 ? Double(total) / (1024.0 * 1024.0) : 0
                    let pct = total > 0 ? (Double(got) * 100.0 / Double(total)) : 0
                    let speedMBs = bps / (1024.0 * 1024.0)
                    let line = total > 0
                        ? String(format: "[%@] %.1f / %.1f MB (%.1f%%) · %.1f MB/s", e.id, gotMB, totalMB, pct, speedMBs)
                        : String(format: "[%@] %.1f MB · %.1f MB/s", e.id, gotMB, speedMBs)
                    if isTTY {
                        print("\r\(line)   ", terminator: "")
                        fflush(stdout)
                    } else {
                        let now = CFAbsoluteTimeGetCurrent()
                        if now - lastLinePrintTime >= 2.0 || (total > 0 && got >= total) {
                            lastLinePrintTime = now
                            print(line)
                            fflush(stdout)
                        }
                    }
                case .converting(let e, let inputURL, let outputURL):
                    if isTTY { print("") }
                    print("[\(e.id)] Converting \(inputURL.lastPathComponent) -> \(outputURL.lastPathComponent) (FP16)...")
                    fflush(stdout)
                case .finished(let e, let url):
                    if isTTY { print("") }
                    print("[\(e.id)] Ready: \(url.path)")
                    fflush(stdout)
                }
            }
        }

    case "live":
        try LiveCLI.run(flags: flags, options: options)

    case "d435-stream":
        exit(D435StreamHelper.run(
            includePreview: flags.contains("preview"),
            outputPath: options["out"],
            readyFilePath: options["ready"]
        ))

    case "permissions":
        LivePermissions.runPermissionsHelper(flags: flags)

    default:
        usage()
    }
} catch {
    fputs("Error: \(error)\n", stderr)
    exit(1)
}
