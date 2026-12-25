import AppKit
import ArgumentParser
import Darwin
import Foundation
import MWhisperFlamingo
import os

struct Live: ParsableCommand {
    static let configuration = CommandConfiguration(abstract: "Transcribe live camera and microphone input.")
    @OptionGroup var options: InferenceOptions
    @Option var mode = DecodeMode.avsr
    @Option var camera: String?
    @Option(help: "Read frames from the D435i helper's ring file.") var d435Ring: String?
    @Flag(name: .long, help: "Require Intel RealSense D435i camera.") var d435 = false
    @Flag(name: .long, help: "Measure D435i lip protrusion depth without speech inference.") var lipDepth = false
    @Flag(name: .customLong("mediapipe-z"), help: "Use relative landmark depth for VSR or AVSR.") var mediaPipeZ = false
    @Flag(help: "Combine calibrated D435i depth and MediaPipe Z in the live window.") var fusion = false
    @Flag(help: "Guide recordings, train a depth adapter and compare held-out clips.") var fineTune = false
    @Flag var headless = false

    private var requireD435: Bool { d435 || fusion || (fineTune && !mediaPipeZ) }

    func validate() throws {
        if fusion && (lipDepth || headless || mode == .asr) {
            throw ValidationError("--fusion needs the VSR or AVSR window for D435i calibration.")
        }
        if mediaPipeZ && (lipDepth || mode == .asr) {
            throw ValidationError("--mediapipe-z requires VSR or AVSR without the standalone --lip-depth spike.")
        }
        if fineTune && (lipDepth || headless || mode == .asr || options.lang != "en") {
            throw ValidationError("--fine-tune needs the English VSR or AVSR window without --lip-depth.")
        }
        if mode == .vsr && options.lang != "en" {
            throw RecognitionError.englishOnly
        }
        if let trimmedCamera = camera?.trimmingCharacters(in: .whitespacesAndNewlines), !trimmedCamera.isEmpty {
            let lowered = trimmedCamera.lowercased()
            let isD435Query = lowered.contains("d435") || lowered.contains("realsense")
            if requireD435, !isD435Query {
                throw ValidationError("--d435 requires a D435i/RealSense camera (got '--camera \(trimmedCamera)').")
            }
            if lipDepth, !isD435Query {
                throw ValidationError("--lip-depth requires a D435i/RealSense camera.")
            }
        }
    }

    @MainActor
    private func resolveWeights() throws -> ModelWeights {
        let weights = options.resolveWeights(for: mode)
        guard FileManager.default.fileExists(atPath: weights.url.path) else {
            if mode == .vsr { throw RecognitionError.requiresUSR }
            let searched = ModelPaths.searchDirectories(explicitDir: options.modelsDir).map(\.path)
            let msg = """
            Weights file not found: \(weights.url.path)
            Searched model directories: \(searched.joined(separator: ", "))
            Set \(ModelPaths.envKey), pass --models-dir <dir>, or place models in ~/mwhisper-models/
            """
            fputs("\(msg)\n", stderr)
            if !headless {
                NSApplication.shared.setActivationPolicy(.regular)
                NSApp.activate()
                let alert = NSAlert()
                alert.alertStyle = .critical
                alert.messageText = "Weights File Not Found"
                alert.informativeText = msg
                alert.runModal()
            }
            throw ExitCode.failure
        }
        return weights
    }

    @MainActor
    private func makeController() throws -> LiveSessionController {
        let trimmedCamera = camera?.trimmingCharacters(in: .whitespacesAndNewlines)
        let cameraQuery = (trimmedCamera?.isEmpty == false) ? trimmedCamera : (requireD435 ? "d435" : nil)

        if lipDepth {
            let engine = LiveRecognizer.none
            print("Config: \(engine.summary)")
            print("Compute: \(engine.acceleratorSummary)")
            fflush(stdout)
            let placeholderWeights = options.weights
                ?? URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
            let config = LiveSessionConfig(
                weightsURL: placeholderWeights,
                language: options.lang,
                mode: mode,
                cameraQuery: cameraQuery,
                d435RingPath: d435Ring,
                modelsDir: options.modelsDir,
                includePreviewImage: !headless,
                beamSize: options.beam,
                lipDepthEnabled: true
            )
            return try LiveSessionController(engine: engine, config: config)
        }

        let weights = try resolveWeights()
        let tLoad0 = CFAbsoluteTimeGetCurrent()
        let engine = try LiveRecognizer(weights: weights)
        let effectiveMode = engine.visualOnly ? .vsr : mode
        print(engine.loadReport.summary(seconds: CFAbsoluteTimeGetCurrent() - tLoad0))
        print("Config: \(engine.summary)")
        print("Compute: \(engine.acceleratorSummary)")
        fflush(stdout)

        let config = LiveSessionConfig(
            weightsURL: weights.url,
            language: options.lang,
            mode: effectiveMode,
            cameraQuery: cameraQuery,
            d435RingPath: d435Ring,
            modelsDir: options.modelsDir,
            includePreviewImage: !headless,
            beamSize: options.beam,
            lipDepthEnabled: false
        )
        return try LiveSessionController(engine: engine, config: config)
    }

    @MainActor
    func launch() async throws {
        let controller = try autoreleasepool(invoking: makeController)
        if mediaPipeZ || fusion {
            try controller.setMediaPipeZ(true)
            let source: LipDepthSource = fusion ? .fusion : .mediaPipeZ
            let ready = controller.engine.hasAdapter(for: source)
            print("\(source.label) \(ready ? "adapter ready" : "capture only")")
        }
        if headless {
            await Self.startCapture(controller)
            Self.runHeadless(controller: controller)
        } else {
            LiveWindowApp.run(
                controller: controller,
                fineTune: fineTune,
                mediaPipeZ: mediaPipeZ || fusion,
                fusion: fusion
            )
        }
    }

    static func startCapture(_ controller: LiveSessionController) async {
        do {
            try await controller.startCapture()
        } catch {
            controller.stopCapture()
            exit(withError: error)
        }
        let config = controller.config
        if config.lipDepthEnabled {
            print("Microphone off (--lip-depth)")
        } else {
            print(config.mode == .vsr ? "Microphone off (VSR)" : "Audio: \(controller.audioCapture.inputDescription)")
        }
        if let camera = controller.videoSource {
            print("Camera: \(camera.selectedCameraName)")
        } else {
            print("Camera: disabled (asr headless)")
        }
        if config.lipDepthEnabled {
            print("Mode: lip-depth (inference disabled)")
        } else {
            print("Mode: \(config.mode.rawValue) | Language: \(config.language)")
        }
        fflush(stdout)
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
            case let .loading(name):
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
            String(format: "audio %.0f dB", $0.rmsDb)
        } ?? "mic off"
        return String(
            format: "[#%d] (%@/%@, %.2fs [%@], %df vid [held %df, skew %+.0fms], "
                + "enc %.2fs + dec %.2fs = %.2fs, RTF %.2f, %.0f MB Metal) %@",
            index, effectiveMode.rawValue, language, durationSec, source,
            videoFrames, sync.heldFrameCount, sync.startSkewMs, encodeTimeSec, decodeTimeSec, totalTimeSec,
            rtf, Double(peakMemoryBytes) / (1024 * 1024), text
        )
    }
}
