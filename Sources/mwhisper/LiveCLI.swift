import Darwin
import Foundation
import MWhisperFlamingo

private var savedTermios = termios()
private var rawModeActive = false

private func restoreTerminalMode() {
    if rawModeActive {
        var copy = savedTermios
        tcsetattr(STDIN_FILENO, TCSANOW, &copy)
        rawModeActive = false
    }
}

private func handleSigInt(_ signal: Int32) {
    restoreTerminalMode()
    Darwin._exit(130)
}

enum LiveCLI {
    static func run(flags: Set<String>, options: [String: String]) throws {
        let lang = options["lang"] ?? "en"
        let modeStr = options["mode"] ?? "avsr"
        guard let mode = DecodeMode(rawValue: modeStr) else {
            fputs("Invalid --mode '\(modeStr)' (expected avsr or asr)\n", stderr)
            exit(1)
        }
        let cameraQuery = options["camera"]
        let headless = flags.contains("headless")
        let modelsDir: URL? = options["models-dir"].flatMap { raw in
            let expanded = ModelPaths.expandTilde(raw)
            return expanded.isEmpty ? nil : URL(fileURLWithPath: expanded).standardizedFileURL
        }

        let weightsURL: URL
        if let explicitWeights = options["weights"] {
            weightsURL = URL(fileURLWithPath: ModelPaths.expandTilde(explicitWeights)).standardizedFileURL
        } else {
            weightsURL = ModelPaths.resolveDefaultWeightsURL(explicitDir: modelsDir)
        }
        guard FileManager.default.fileExists(atPath: weightsURL.path) else {
            let searched = ModelPaths.searchDirectories(explicitDir: modelsDir).map(\.path).joined(separator: ", ")
            let msg = "Weights file not found: \(weightsURL.path)\nSearched model directories: \(searched)\nSet \(ModelPaths.envKey), pass --models-dir <dir>, or place models in ~/mwhisper-models/"
            fputs("\(msg)\n", stderr)
            if !headless {
                LivePermissions.presentErrorAlert(title: "Weights File Not Found", detail: msg)
            }
            exit(1)
        }

        let controller: LiveSessionController
        do {
            let tLoad0 = CFAbsoluteTimeGetCurrent()
            let engine = try MWhisperFlamingoEngine(weightsURL: weightsURL)
            let loadSec = CFAbsoluteTimeGetCurrent() - tLoad0
            let report = engine.loadReport
            print(String(
                format: "Loaded %d tensors (%d params) in %.2fs dtypes=%@",
                report.tensorCount, report.totalParams, loadSec, "\(report.dtypeCounts)"
            ))
            print("Config: \(engine.model.config.summary)")
            fflush(stdout)

            let config = LiveSessionConfig(
                weightsURL: weightsURL,
                language: lang,
                mode: mode,
                cameraQuery: cameraQuery,
                d435PipePath: options["d435-pipe"],
                modelsDir: modelsDir,
                includePreviewImage: !headless
            )
            controller = try LiveSessionController(engine: engine, config: config)
            try controller.startCapture()
        } catch let error as LiveCameraCaptureError {
            fputs("Error: \(error)\n", stderr)
            fflush(stderr)
            exit(1)
        } catch let error as LiveAudioCaptureError {
            fputs("Error: \(error)\n", stderr)
            fflush(stderr)
            exit(1)
        } catch {
            fputs("Error: \(error)\n", stderr)
            fflush(stderr)
            exit(1)
        }

        print("Audio: \(controller.audioCapture.inputDescription)")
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

    private static func runHeadless(controller: LiveSessionController) {
        var utteranceIndex = 0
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
            fflush(stderr)
        }
        controller.onPartialResult = { result in
            print(String(
                format: "[LIVE] (%.1fs, %df, %.2fs) %@",
                result.audioDurationSec, result.videoFrames, result.totalTimeSec, result.text
            ))
            fflush(stdout)
        }
        controller.onUtteranceResult = { result, rmsDb in
            utteranceIndex += 1
            let peakMB = Double(result.peakMemoryBytes) / (1024.0 * 1024.0)
            let dbStr = rmsDb <= -90 ? "silent" : String(format: "%.0f dB", rmsDb)
            print(String(
                format: "[#%d] (%@/%@, %.2fs audio [%@], %df vid, enc %.2fs + dec %.2fs = %.2fs, RTF %.2f, %.0f MB Metal) %@",
                utteranceIndex, result.effectiveMode.rawValue, result.language,
                result.audioDurationSec, dbStr, result.videoFrames,
                result.encodeTimeSec, result.decodeTimeSec, result.totalTimeSec,
                result.rtf, peakMB, result.text
            ))
            print("Ready — press Space or Enter to record (q to quit).")
            fflush(stdout)
        }

        print("Ready — press Space or Enter to record (q to quit).")
        fflush(stdout)

        defer {
            restoreTerminalMode()
            controller.stopCapture()
        }

        if isatty(STDIN_FILENO) != 0 {
            if tcgetattr(STDIN_FILENO, &savedTermios) == 0 {
                var raw = savedTermios
                raw.c_lflag &= ~tcflag_t(ICANON | ECHO)
                raw.c_cc.16 = 1 // VMIN
                raw.c_cc.17 = 0 // VTIME
                if tcsetattr(STDIN_FILENO, TCSANOW, &raw) == 0 {
                    rawModeActive = true
                    signal(SIGINT, handleSigInt)
                }
            }

            var byte: UInt8 = 0
            while read(STDIN_FILENO, &byte, 1) == 1 {
                if byte == 0x20 || byte == 0x0A || byte == 0x0D { // Space, LF, CR
                    controller.toggleRecording()
                } else if byte == UInt8(ascii: "q") || byte == UInt8(ascii: "Q") || byte == 0x03 || byte == 0x04 {
                    break
                }
            }
        } else {
            while let _ = readLine(strippingNewline: true) {
                controller.toggleRecording()
            }
        }
    }
}
