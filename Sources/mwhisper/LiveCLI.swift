import Darwin
import Foundation
import MWhisperFlamingo
import os

func parseDecodeMode(_ options: [String: String]) -> DecodeMode {
    let modeStr = options["mode"] ?? "avsr"
    guard let mode = DecodeMode(rawValue: modeStr) else {
        fputs("Invalid --mode '\(modeStr)' (expected avsr, asr or vsr)\n", stderr)
        exit(1)
    }
    return mode
}

func directoryURL(_ raw: String?) -> URL? {
    let expanded = ModelPaths.expandTilde(raw ?? "")
    return expanded.isEmpty ? nil : URL(fileURLWithPath: expanded).standardizedFileURL
}

enum LiveCLI {
    @MainActor
    static func run(flags: Set<String>, options: [String: String]) throws {
        let lang = options["lang"] ?? "en"
        var mode = parseDecodeMode(options)
        let cameraQuery = options["camera"]
        let headless = flags.contains("headless")
        let modelsDir = directoryURL(options["models-dir"])

        let weightsURL: URL
        if let explicitWeights = options["weights"] {
            weightsURL = URL(fileURLWithPath: ModelPaths.expandTilde(explicitWeights)).standardizedFileURL
        } else {
            weightsURL = ModelPaths.resolveDefaultWeightsURL(explicitDir: modelsDir, mode: mode)
        }
        guard FileManager.default.fileExists(atPath: weightsURL.path) else {
            if mode == .vsr { throw RecognitionError.requiresUSR }
            let searched = ModelPaths.searchDirectories(explicitDir: modelsDir).map(\.path).joined(separator: ", ")
            let msg = "Weights file not found: \(weightsURL.path)\nSearched model directories: \(searched)\nSet \(ModelPaths.envKey), pass --models-dir <dir>, or place models in ~/mwhisper-models/"
            fputs("\(msg)\n", stderr)
            if !headless {
                LivePermissions.presentErrorAlert(title: "Weights File Not Found", detail: msg)
            }
            exit(1)
        }

        let tLoad0 = CFAbsoluteTimeGetCurrent()
        let engine = try LiveRecognizer(weightsURL: weightsURL)
        if engine.visualOnly {
            guard lang == "en" else { throw RecognitionError.englishOnly }
            mode = .vsr
        } else if mode == .vsr {
            throw RecognitionError.requiresUSR
        }
        let loadSec = CFAbsoluteTimeGetCurrent() - tLoad0
        let report = engine.loadReport
        print(String(
            format: "Loaded %d tensors (%d params) in %.2fs dtypes=%@",
            report.tensorCount, report.totalParams, loadSec, "\(report.dtypeCounts)"
        ))
        print("Config: \(engine.summary)")
        print("Compute: \(engine.acceleratorSummary)")
        fflush(stdout)

        let beamSize = options["beam"].flatMap(Int.init) ?? 1
        let config = LiveSessionConfig(
            weightsURL: weightsURL,
            language: lang,
            mode: mode,
            cameraQuery: cameraQuery,
            d435ControlSocketPath: options["d435-sock"] ?? options["d435-pipe"],
            modelsDir: modelsDir,
            includePreviewImage: !headless,
            beamSize: beamSize
        )
        let controller = try LiveSessionController(engine: engine, config: config)
        try controller.startCapture()

        print(mode == .vsr ? "Microphone off (VSR)" : "Audio: \(controller.audioCapture.inputDescription)")
        if let camera = controller.videoSource {
            print("Camera: \(camera.selectedCameraName)")
        } else {
            print("Camera: disabled (asr headless)")
        }
        print("Mode: \(mode.rawValue) | Language: \(lang)")
        fflush(stdout)

        if headless {
            runHeadless(controller: controller)
        } else {
            LiveWindowApp.run(controller: controller)
        }
    }

    private static func printReadyPrompt() {
        print("Ready — press Space or Enter to record (q to quit).")
        fflush(stdout)
    }

    private static func enterRawMode() -> (() -> Void)? {
        var saved = termios()
        guard tcgetattr(STDIN_FILENO, &saved) == 0 else { return nil }
        var raw = saved
        raw.c_lflag &= ~tcflag_t(ICANON | ECHO)
        raw.c_cc.16 = 1 // VMIN
        raw.c_cc.17 = 0 // VTIME
        guard tcsetattr(STDIN_FILENO, TCSANOW, &raw) == 0 else { return nil }

        let restore: @Sendable () -> Void = { [saved] in
            var copy = saved
            tcsetattr(STDIN_FILENO, TCSANOW, &copy)
        }
        let previous = signal(SIGINT, SIG_IGN)
        let interrupt = DispatchSource.makeSignalSource(signal: SIGINT, queue: .global())
        interrupt.setEventHandler {
            restore()
            Darwin._exit(130)
        }
        interrupt.resume()
        return {
            restore()
            interrupt.cancel()
            signal(SIGINT, previous)
        }
    }

    private static func runHeadless(controller: LiveSessionController) {
        let utteranceIndex = OSAllocatedUnfairLock(initialState: 0)
        controller.onStateChange = { state in
            switch state {
            case .recording:
                print("\n[REC] Recording… press Space or Enter to stop.")
            case .decoding:
                print("[DEC] Decoding…")
            case .loading(let name):
                print("[LOAD] Loading \(name)…")
            case .idle:
                break
            }
            fflush(stdout)
        }
        controller.onStatusMessage = { msg in
            fputs("\(msg)\n", stderr)
        }
        controller.onPartialResult = { result in
            print(String(
                format: "[LIVE] (%.1fs, %df, %.2fs) %@",
                result.durationSec, result.videoFrames, result.totalTimeSec, result.text
            ))
            fflush(stdout)
        }
        controller.onUtteranceDiagnostics = { result, audio, sync in
            let index = utteranceIndex.withLock { count in
                count += 1
                return count
            }
            print(result.summary(index: index, audio: audio, sync: sync))
            printReadyPrompt()
        }

        printReadyPrompt()

        defer { controller.stopCapture() }

        if isatty(STDIN_FILENO) != 0 {
            let restoreTerminal = enterRawMode()
            defer { restoreTerminal?() }

            var byte: UInt8 = 0
            while read(STDIN_FILENO, &byte, 1) == 1 {
                if byte == 0x20 || byte == 0x0A || byte == 0x0D { // Space, LF, CR
                    controller.toggleRecording()
                } else if byte == UInt8(ascii: "q") || byte == UInt8(ascii: "Q") || byte == 0x03 || byte == 0x04 {
                    break
                }
            }
        } else {
            while readLine(strippingNewline: true) != nil {
                controller.toggleRecording()
            }
        }
    }
}

extension DecodeResult {
    func summary(index: Int, audio: AudioDiagnostics?, sync: AVSyncDiagnostics) -> String {
        let source = audio.map {
            String(format: "audio %.0f dB, %@, HNR %.1fdB", $0.rmsDb, $0.regime.rawValue, $0.hnrDb)
        } ?? "mic off"
        return String(
            format: "[#%d] (%@/%@, %.2fs [%@], %df vid [held %df, skew %+.0fms], enc %.2fs + dec %.2fs = %.2fs, RTF %.2f, %.0f MB Metal) %@",
            index, effectiveMode.rawValue, language, durationSec, source,
            videoFrames, sync.heldFrameCount, sync.startSkewMs, encodeTimeSec, decodeTimeSec, totalTimeSec,
            rtf, Double(peakMemoryBytes) / (1024 * 1024), text
        )
    }
}
