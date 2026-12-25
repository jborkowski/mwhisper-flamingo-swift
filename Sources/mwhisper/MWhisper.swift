import ArgumentParser
import Foundation
import MWhisperFlamingo

@main
struct MWhisper: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "mwhisper",
        subcommands: [
            Convert.self, Decode.self, Replay.self, Eval.self,
            Live.self, D435Stream.self, Download.self, Permissions.self
        ],
        defaultSubcommand: Bundle.main.bundlePath.hasSuffix(".app") ? Live.self : nil
    )

    @MainActor
    static func main() async {
        do {
            // Enter AppKit before the first suspension. A nested run loop inside a main-queue job starves UI callbacks.
            var command = try parseAsRoot()
            if let live = command as? Live {
                try await live.launch()
            } else if var asynchronous = command as? any AsyncParsableCommand {
                try await asynchronous.run()
            } else {
                try command.run()
            }
        } catch {
            exit(withError: error)
        }
    }
}

extension DecodeMode: ExpressibleByArgument {}

extension WeightLoadReport {
    func summary(seconds: Double) -> String {
        String(
            format: "Loaded %d tensors (%lld params) in %.2fs dtypes=%@",
            tensorCount, totalParams, seconds, "\(dtypeCounts)"
        )
    }
}

private func fileURL(_ path: String) -> URL {
    URL(fileURLWithPath: ModelPaths.expandTilde(path)).standardizedFileURL
}

struct InferenceOptions: ParsableArguments {
    @Option(transform: fileURL) var weights: URL?
    @Option(transform: fileURL) var modelsDir: URL?
    @Option var lang = "en"
    @Option var beam = 1

    func resolveWeights(for mode: DecodeMode) -> ModelWeights {
        ModelPaths.resolveWeights(explicit: weights, explicitDir: modelsDir, mode: mode)
    }
}

struct Convert: ParsableCommand {
    static let configuration = CommandConfiguration(abstract: "Convert a PyTorch checkpoint to safetensors.")
    @Option(transform: fileURL) var input: URL
    @Option(transform: fileURL) var output: URL
    @Flag var fp16 = false

    func run() throws {
        try SafetensorsConverter.convert(inputURL: input, outputURL: output, fp16: fp16)
    }
}

struct Replay: ParsableCommand {
    static let configuration = CommandConfiguration(abstract: "Inspect or transcribe saved D435i lip depth recordings.")
    @Argument(transform: fileURL) var recordings: [URL]
    @Option(transform: fileURL) var weights: URL?
    @Flag(help: "Check timing and depth coverage without loading a recognition model.") var inspect = false
    @Flag(help: "Decode each clip with and without its trained depth adapter.") var compareDepth = false

    func run() throws {
        guard !inspect || !compareDepth else { throw ValidationError("Choose --inspect or --compare-depth.") }
        var engine: LiveRecognizer?
        for url in recordings {
            let clip = try LipDepthRecording.load(from: url)
            let valid = clip.depthMM.count { $0 != nil }
            let poses = clip.headPose?.count { $0 != nil } ?? 0
            let noise = clip.baselineSDMM.map { String(format: "%.2f mm", $0) } ?? "unavailable"
            let mode = clip.mode
            print("\(url.lastPathComponent) · \(mode.rawValue) · depth \(valid)/\(clip.frames.count)"
                + " · pose \(poses) · baseline SD \(noise)")
            guard !inspect else { continue }
            if engine?.visualOnly != (mode == .vsr) {
                let model = ModelPaths.resolveWeights(explicit: weights, explicitDir: nil, mode: mode)
                // Both comparison passes must use the same encoders, even during cold ANE startup.
                engine = try LiveRecognizer(weights: model, live: false)
            }
            guard let engine, engine.visualOnly == (mode == .vsr) else {
                throw ValidationError("Choose weights matching the saved \(mode.rawValue) recording.")
            }
            let useDepth = engine.hasDepthAdapter && mode != .asr && valid > 0
            guard !compareDepth || useDepth else {
                throw ValidationError("Comparison requires a matching trained adapter and valid depth in VSR or AVSR.")
            }
            let options = DecodeOptions(language: clip.language, mode: mode)
            for enabled in compareDepth ? [false, true] : [useDepth] {
                let result = try engine.decode(
                    audio: clip.audio ?? [], video: clip.frames, lipDepthMM: enabled ? clip.depthMM : nil,
                    options: options
                )
                print("\(enabled ? "Depth" : "Baseline") · \(result.text)")
                if compareDepth, let text = clip.transcript {
                    let wer = WERCalculator.compute(reference: text, hypothesis: result.text)
                    print(String(format: "WER against saved transcript %.1f%%", wer.wer * 100))
                }
            }
        }
    }
}

struct Decode: ParsableCommand {
    static let configuration = CommandConfiguration(abstract: "Transcribe an audio or mouth video clip.")
    @OptionGroup var options: InferenceOptions
    @Option var mode = DecodeMode.avsr
    @Option(transform: fileURL) var audio: URL?
    @Option(transform: fileURL) var video: URL?
    @Option(transform: fileURL) var noise: URL?
    @Option(parsing: .unconditional) var snr: Float?
    @Option(parsing: .unconditional) var visualGateScale: Float = 1
    @Flag var verifyVisual = false
    @Flag var zeroVideo = false

    func validate() throws {
        if mode == .vsr {
            guard video != nil else { throw ValidationError("VSR requires --video.") }
            guard options.lang == "en" else { throw RecognitionError.englishOnly }
        } else if options.weights == nil || audio == nil {
            throw ValidationError("ASR and AVSR require --weights and --audio.")
        }
    }

    func run() throws {
        let weights = options.resolveWeights(for: mode)
        if mode == .vsr, let video {
            guard FileManager.default.fileExists(atPath: weights.url.path) else { throw RecognitionError.requiresUSR }
            let engine = try USR2Engine(weights: weights)
            let result = try engine.decode(videoURL: video)
            print("\(engine.variant.name) | English VSR | \(result.videoFrames) frames | greedy")
            print("Generated tokens: \(result.generatedTokens)")
            print("Transcript: \(result.text)")
            print(String(format: "Total: %.3fs | RTF: %.3f | MLX peak: %.0f MiB",
                         result.totalTimeSec, result.rtf, Double(result.peakMemoryBytes) / 1_048_576))
            return
        }
        guard let audio else { throw ValidationError("Missing --audio.") }
        let tLoad0 = CFAbsoluteTimeGetCurrent()
        let engine = try MWhisperFlamingoEngine(weights: weights)
        let loadSec = CFAbsoluteTimeGetCurrent() - tLoad0

        print(engine.loadReport.summary(seconds: loadSec))
        print("Config: \(engine.model.config.summary)")

        let result = try engine.decode(
            audioURL: audio,
            videoURL: video,
            noiseURL: noise,
            snrDb: snr,
            options: DecodeOptions(
                language: options.lang,
                mode: mode,
                verifyVisualPath: verifyVisual,
                beamSize: options.beam,
                zeroVideo: zeroVideo,
                visualGateScale: visualGateScale
            )
        )

        printResult(result)
    }

    private func printResult(_ result: DecodeResult) {
        print("Language: \(result.language) | Mode: \(result.effectiveMode.rawValue) "
            + "(requested: \(result.requestedMode.rawValue), beam=\(result.beamSize))")
        print("Prompt tokens: \(result.promptTokens)")
        print("Generated tokens (\(result.generatedTokens.count)): \(result.generatedTokens)")
        print("Transcript: \(result.text)")
        print(String(
            format: "Audio: %.3fs (%d mel frames) | Video: %d frames | Encode: %.3fs | Decode: %.3fs | "
                + "Total: %.3fs | RTF: %.3f | Peak Metal: %.1f MB | noSpeech=%.3f cr=%.2f",
            result.audioDurationSec, result.audioFrames, result.videoFrames,
            result.encodeTimeSec, result.decodeTimeSec, result.totalTimeSec,
            result.rtf, Double(result.peakMemoryBytes) / (1024.0 * 1024.0),
            result.noSpeechProb, result.compressionRatio
        ))
        let gateSummary = result.gateTanhValues.map {
            String(format: "L%d(a=%.3f,f=%.3f)", $0.layer, $0.attnGateTanh, $0.ffGateTanh)
        }.joined(separator: " ")
        print("Gates tanh: \(gateSummary)")

        if let diagnostics = result.diagnostics {
            print("Diagnostics:")
            let tensors = [
                diagnostics.audioFeatures, diagnostics.videoInput,
                diagnostics.visualFeatures, diagnostics.firstStepLogits
            ]
            for case let stats? in tensors {
                print(String(
                    format: "  %@ shape=%@ dtype=%@ finite=%@ mean=%.5f std=%.5f min=%.5f max=%.5f",
                    stats.name, "\(stats.shape)", stats.dtype, stats.allFinite ? "true" : "FALSE",
                    stats.mean, stats.std, stats.minVal, stats.maxVal
                ))
            }
            if let maxD = diagnostics.logitMaxAbsDiffVsZeroVideo, let meanD = diagnostics.logitMeanAbsDiffVsZeroVideo {
                print(String(format: "  real_vs_zero_video_logits: max_abs_diff=%.6f mean_abs_diff=%.6f", maxD, meanD))
            }
        }
    }
}

struct Download: AsyncParsableCommand {
    static let configuration = CommandConfiguration(abstract: "List, download, and convert models.")
    @Argument(help: "One or more model IDs, all, or list.") var models: [String] = []
    @Option var model: String?
    @Option(transform: fileURL) var dir: URL?
    @Flag var list = false
    @Flag var noConvert = false
    @Flag var removePt = false

    func run() async throws {
        let targetDir = ModelCatalog.defaultDownloadDirectory(explicitDir: dir)
        let requested = models + [model].compactMap(\.self)
        if list || requested.isEmpty || requested.map({ $0.lowercased() }) == ["list"] {
            print("Models directory: \(targetDir.path)")
            for entry in ModelCatalog.entries {
                let sizeGB = Double(entry.expectedBytes) / 1_000_000_000.0
                let sizeStr = entry.expectedBytes >= 1_000_000_000
                    ? String(format: "%5.2f GB", sizeGB)
                    : String(format: "%5.1f MB", Double(entry.expectedBytes) / 1_000_000.0)
                let installed = ModelDownloader.installedURL(for: entry, in: targetDir) != nil
                    || ModelPaths.searchDirectories(explicitDir: dir).contains {
                        ModelDownloader.installedURL(for: entry, in: $0) != nil
                    }
                let status = installed ? "installed" : "available"
                print(String(format: "  %-16@ %@  %-9@  %@", entry.id, sizeStr, status, entry.title))
            }
            return
        }

        let names = requested.flatMap { $0.lowercased() == "all" ? ModelCatalog.allBundleIDs : [$0] }
        let entries = try names.map { name in
            guard let entry = ModelCatalog.entry(named: name) else { throw ModelDownloaderError.unknownModel(name) }
            return entry
        }
        var seen = Set<String>()
        for entry in entries where seen.insert(entry.id).inserted {
            try await fetch(entry, to: targetDir)
        }
    }

    private func fetch(_ entry: ModelCatalogEntry, to directory: URL) async throws {
        let isTTY = isatty(STDOUT_FILENO) != 0
        var lastPrint: CFAbsoluteTime = 0
        let prefix = "[\(entry.id)]"
        try await ModelDownloader.download(
            entry, to: directory, convertToFP16: !noConvert, removeSourcePt: removePt
        ) { event in
            switch event {
            case let .alreadyInstalled(_, url):
                print("\(prefix) Already installed: \(url.path)")
            case let .downloading(_, got, total, bps):
                let now = CFAbsoluteTimeGetCurrent()
                guard isTTY || now - lastPrint >= 2 || (total > 0 && got >= total) else { return }
                lastPrint = now
                let line = ModelDownloader.progressLine(
                    prefix: prefix, downloadedBytes: got, totalBytes: total, bytesPerSecond: bps, fractionDigits: 1
                )
                print(isTTY ? "\r\(line)   " : line, terminator: isTTY ? "" : "\n")
            case let .converting(_, input, output):
                if isTTY { print("") }
                print("\(prefix) Converting \(input.lastPathComponent) -> \(output.lastPathComponent) (FP16)...")
            case let .finished(_, url):
                if isTTY { print("") }
                print("\(prefix) Ready: \(url.path)")
            }
            fflush(stdout)
        }
    }
}

struct Eval: ParsableCommand {
    static let configuration = CommandConfiguration(abstract: "Evaluate word error rates on a JSON manifest.")
    @OptionGroup var options: InferenceOptions
    @Option(transform: fileURL) var manifest: URL
    @Option(transform: fileURL) var output: URL?

    func run() throws {
        let manifestData = try Data(contentsOf: manifest)
        let entries = try JSONDecoder().decode([BenchmarkManifestEntry].self, from: manifestData)
        let engine = try MWhisperFlamingoEngine(weights: options.resolveWeights(for: .avsr))
        let report = try WERBenchmarkRunner.run(
            entries: entries, engine: engine, language: options.lang, beamSize: options.beam
        )
        print(String(
            format: "Clips: %d | beam=%d | C1 ASR=%.2f%% | C2 AVSR=%.2f%% | C3 ZeroVideo=%.2f%% | "
                + "dWER_AV=%+.2f%% (bias=%+.2f%%, lip=%+.2f%%)",
            report.clipCount, report.beamSize,
            report.c1AsrOverall.wer * 100, report.c2AvsrOverall.wer * 100, report.c3ZeroVideoOverall.wer * 100,
            report.deltaWerAv * 100, report.deltaWerBias * 100, report.deltaWerRealLipMotion * 100
        ))
        for gate in report.gates {
            let status = gate.passed.map { $0 ? "PASS" : "FAIL" } ?? "SKIP"
            print("  [\(status)] \(gate.id) \(gate.name): \(gate.detail)")
        }
        if let output {
            let enc = JSONEncoder()
            enc.outputFormatting = [.prettyPrinted, .sortedKeys]
            try enc.encode(report).write(to: output)
            print("Report written to \(output.path)")
        }
    }
}

struct D435Stream: ParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "d435-stream", abstract: "Run the D435i capture helper."
    )
    @Option(help: "Create the D435i frame ring at this path.") var ring: String
    @Option var ready: String?

    func run() throws {
        let status = D435CaptureNode0.run(ringPath: ring, readyFilePath: ready)
        if status != 0 { throw ExitCode(status) }
    }
}
