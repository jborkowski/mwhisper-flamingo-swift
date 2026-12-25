import Foundation
import MWhisperFlamingo

private func usage() -> Never {
    fputs(
        """
        Usage:
          mwhisper convert --input <ckpt.pt> --output <model.safetensors> [--fp16] [--manifest <path.json>]
          mwhisper decode --weights <model.safetensors> --audio <clip_16k.wav> [--video <mouth_96x96.mp4>] --lang <en|pl|...> --mode <avsr|asr> [--verify-visual]
          mwhisper live [--weights <model.safetensors>] [--models-dir <dir>] [--lang <en|pl|...>] [--mode <avsr|asr>] [--camera <substring>] [--headless]
          mwhisper permissions [--open-settings] [--always-open-settings]
        \n
        """,
        stderr
    )
    exit(1)
}

private func parseArgs(_ args: [String]) -> (flags: Set<String>, options: [String: String]) {
    var flags = Set<String>()
    var options: [String: String] = [:]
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
            i += 1
        }
    }
    return (flags, options)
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
let (flags, options) = parseArgs(restArgs)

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
