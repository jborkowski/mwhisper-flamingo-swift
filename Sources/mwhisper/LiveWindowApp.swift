import MWhisperFlamingo
import SwiftUI

@MainActor @Observable
final class LiveWindowApp: NSObject, NSApplicationDelegate {
    let controller: LiveSessionController
    var config: LiveSessionConfig
    var state = LiveSessionState.idle
    var frame: LiveVideoFrame?
    var level: Float = 0
    var micDb: Float = -96
    var status = "Ready — press Space or Enter to record"
    var caption = ""
    var transcript: [String] = []
    var lastDecode = "—"
    var models: [URL] = []
    var cameras: [VideoInputDevice] = []
    var mics: [AudioInputDevice] = []
    var cameraName = ""
    var micName = ""
    var downloading = false

    private var previousModel: URL?
    private var window: NSWindow?
    private var keyMonitor: Any?

    private init(controller: LiveSessionController) {
        self.controller = controller
        config = controller.config
    }

    static func run(controller: LiveSessionController) {
        let app = NSApplication.shared
        app.setActivationPolicy(.regular)
        let delegate = LiveWindowApp(controller: controller)
        app.delegate = delegate
        withExtendedLifetime(delegate) { app.run() }
    }

    func applicationDidFinishLaunching(_: Notification) {
        let menu = NSMenu()
        let appMenu = NSMenu()
        appMenu.addItem(withTitle: "Quit mwhisper", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
        menu.addItem(withTitle: "", action: nil, keyEquivalent: "").submenu = appMenu
        NSApp.mainMenu = menu

        refreshModels()
        refreshCameras()
        refreshMics()
        bindCallbacks()
        let window = NSWindow(contentViewController: NSHostingController(rootView: LiveView(session: self)))
        window.isReleasedWhenClosed = false
        window.title = "mwhisper live · \(controller.engine.name)"
        window.setContentSize(NSSize(width: 920, height: 760))
        window.center()
        window.makeKeyAndOrderFront(nil)
        self.window = window
        NSApp.activate()
        keyMonitor = NSEvent.addLocalMonitorForEvents(matching: .keyDown) { [weak self] event in
            guard event.window === self?.window, event.modifierFlags.isDisjoint(with: [.command, .control, .option]),
                  [" ", "\r", "\u{3}"].contains(event.charactersIgnoringModifiers) else { return event }
            if !event.isARepeat { self?.controller.toggleRecording() }
            return nil
        }
        log("Window ready — press Space or Enter to record (Cmd+Q or close window to quit).")
    }

    func applicationShouldTerminateAfterLastWindowClosed(_: NSApplication) -> Bool { true }

    func applicationWillTerminate(_: Notification) {
        if let keyMonitor { NSEvent.removeMonitor(keyMonitor) }
        controller.stopCapture()
        window = nil
    }

    private func log(_ message: String, error: Bool = false) {
        let stream = error ? stderr : stdout
        fputs("\(message)\n", stream)
        fflush(stream)
    }

    private func report(_ message: String, error: Bool = false) {
        status = message
        log(message, error: error)
    }

    private func bindCallbacks() {
        controller.onVideoFrame = { [weak self] frame in
            DispatchQueue.main.async { self?.frame = frame }
        }
        controller.onAudioStats = { [weak self] level, decibels in
            DispatchQueue.main.async {
                self?.level = level
                self?.micDb = decibels
            }
        }
        controller.onStatusMessage = { [weak self] message in
            DispatchQueue.main.async { self?.report(message, error: true) }
        }
        controller.onStateChange = { [weak self] state in
            DispatchQueue.main.async { self?.update(state) }
        }
        controller.onPartialResult = { [weak self] result in
            DispatchQueue.main.async { [weak self] in
                guard let self, case .recording = controller.state else { return }
                caption = String(
                    format: "LIVE (%.1fs, %df, %.2fs): %@",
                    result.durationSec, result.videoFrames, result.totalTimeSec, result.text
                )
            }
        }
        controller.onUtteranceDiagnostics = { [weak self] result, audio, sync in
            DispatchQueue.main.async { [weak self] in
                guard let self else { return }
                let line = result.summary(index: transcript.count + 1, audio: audio, sync: sync)
                log(line)
                transcript.append(line)
                lastDecode = String(
                    format: "%.2fs [%@] · %df (held %d) · enc %.2fs · dec %.2fs · RTF %.2f · %.0f MB",
                    result.durationSec, result.effectiveMode.rawValue, result.videoFrames, sync.heldFrameCount,
                    result.encodeTimeSec, result.decodeTimeSec, result.rtf, Double(result.peakMemoryBytes) / 1_048_576
                )
            }
        }
    }

    private func update(_ state: LiveSessionState) {
        self.state = state
        switch state {
        case .idle:
            caption = ""
            status = "Ready — press Space or Enter to record"
        case .recording:
            caption = config.mode == .vsr ? "LIVE: reading lips…" : "LIVE: listening…"
            status = "Recording — press Space or Enter to stop"
        case .decoding: status = "Decoding…"
        case let .loading(name): status = "Loading \(name)…"
        }
    }

    var visualOnly: Bool { config.mode == .vsr }

    func setLanguage(_ language: String) {
        controller.setLanguage(language)
        config = controller.config
        report("Language: \(config.language)")
    }

    func setMode(_ mode: DecodeMode) {
        if (mode == .vsr) == visualOnly {
            controller.setMode(mode)
            config = controller.config
            report("Mode: \(mode.rawValue)")
            return
        }
        refreshModels()
        guard let url = ModelPaths.preferredWeights(for: mode, in: models, previous: previousModel) else {
            status = "Install \(mode == .vsr ? "USR 2.0" : "Flamingo") from Model → Download Model."
            return
        }
        switchModel(to: url, mode: mode)
    }

    func switchModel(to url: URL, mode: DecodeMode? = nil) {
        guard url != config.weightsURL else { return }
        controller.switchModel(weightsURL: url, mode: mode) { [weak self] result in
            let loaded = result.map { engine, time in
                let summary = engine.loadReport.summary(seconds: time)
                    + " | Config: \(engine.summary) | Compute: \(engine.acceleratorSummary)"
                return (engine.name, time, summary)
            }
            DispatchQueue.main.async { [weak self] in
                guard let self else { return }
                switch loaded {
                case .success(let (name, time, summary)):
                    let previous = config
                    config = controller.config
                    if (previous.mode == .vsr) != visualOnly {
                        previousModel = previous.weightsURL
                        refreshMics()
                    }
                    log(summary)
                    window?.title = "mwhisper live · \(name)"
                    status = String(format: "Loaded %@ in %.2fs", name, time)
                case let .failure(error):
                    let reason = (error as? LocalizedError)?.errorDescription ?? String(describing: error)
                    report("Could not load \(url.lastPathComponent): \(reason)", error: true)
                    refreshModels()
                }
            }
        }
    }

    func refreshModels() {
        models = ModelPaths.discoverSafetensors(explicitDir: config.modelsDir, weightsURL: config.weightsURL)
    }

    private var modelsDirectory: URL {
        config.modelsDir ?? ModelPaths.savedModelsDir ?? config.weightsURL.deletingLastPathComponent()
    }

    func chooseFolder() {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.directoryURL = modelsDirectory
        panel.prompt = "Use Folder"
        guard panel.runModal() == .OK, let url = panel.url else { return }
        ModelPaths.savedModelsDir = url
        controller.setModelsDir(url)
        config = controller.config
        refreshModels()
        report("Models folder: \(url.path) (\(models.count) models)")
    }

    func download(_ entry: ModelCatalogEntry) async {
        guard !downloading else { return }
        downloading = true
        status = "Preparing download: \(entry.id)…"
        defer {
            downloading = false
            refreshModels()
        }
        do {
            let url = try await ModelDownloader.download(entry, to: modelsDirectory) { @Sendable [weak self] event in
                DispatchQueue.main.async { [weak self] in
                    guard let self, downloading else { return }
                    switch event {
                    case let .downloading(_, got, total, bps):
                        status = ModelDownloader.progressLine(
                            prefix: "Downloading \(entry.id):", downloadedBytes: got, totalBytes: total,
                            bytesPerSecond: bps, fractionDigits: 0
                        )
                    case .converting: status = "Converting \(entry.id) to FP16…"
                    default: break
                    }
                }
            }
            report("Model ready: \(url.path)")
        } catch {
            report("Download failed (\(entry.id)): \(error)", error: true)
        }
    }

    func refreshCameras() {
        cameras = controller.listVideoDevices()
        cameraName = controller.selectedCameraName ?? "Off"
    }

    func refreshMics() {
        mics = visualOnly ? [] : LiveAudioCapture.listInputDevices()
        micName = visualOnly ? "Off" : controller.audioCapture.selectedDeviceName
    }

    func selectCamera(_ camera: VideoInputDevice) {
        guard camera.id != controller.selectedCameraID else { return }
        frame = nil
        controller.switchVideoDevice(camera) { [weak self] result in
            DispatchQueue.main.async { [weak self] in
                guard let self else { return }
                switch result {
                case let .success(name): report("Camera: \(name)")
                case let .failure(error): report("Camera switch failed: \(error.localizedDescription)", error: true)
                }
                refreshCameras()
            }
        }
    }

    func selectMic(_ mic: AudioInputDevice) {
        do {
            try controller.audioCapture.selectInputDevice(id: mic.id)
            report("Mic: \(controller.audioCapture.inputDescription)")
        } catch {
            report("Mic switch failed: \(error)", error: true)
        }
        refreshMics()
    }
}

private struct LiveView: View {
    let session: LiveWindowApp

    var body: some View {
        VStack(spacing: 8) {
            CameraPreview(session: session)
            VStack(alignment: .leading, spacing: 8) {
                Metrics(session: session)
                Selectors(session: session).disabled(session.state != .idle)
                HStack {
                    Text(session.status).lineLimit(1).help(session.status)
                    Spacer()
                    if !session.visualOnly {
                        ProgressView(value: session.level).tint(session.level > 0.8 ? .orange : .green)
                            .frame(width: 100).accessibilityLabel("Microphone level")
                    }
                    Button(recordButton.title) { session.controller.toggleRecording() }.disabled(!recordButton.enabled)
                }
                Text(session.caption).lineLimit(1).truncationMode(.head).foregroundStyle(.yellow)
                    .font(.system(.callout, design: .monospaced, weight: .semibold))
                Transcript(session: session)
            }
            .padding([.horizontal, .bottom], 14)
        }
        .frame(minWidth: 680, minHeight: 680)
    }

    private var recordButton: (title: String, enabled: Bool) {
        switch session.state {
        case .idle: ("Start Recording", true)
        case .recording: ("Stop & Decode", true)
        case .decoding: ("Decoding…", false)
        case .loading: ("Loading…", false)
        }
    }
}

private struct Transcript: View {
    let session: LiveWindowApp

    var body: some View {
        ScrollViewReader { reader in
            ScrollView {
                Text(session.transcript.joined(separator: "\n"))
                    .font(.system(.callout, design: .monospaced)).textSelection(.enabled)
                    .frame(maxWidth: .infinity, alignment: .leading).padding(8).id("transcript")
            }
            .frame(height: 150).background(.background, in: RoundedRectangle(cornerRadius: 6))
            .onChange(of: session.transcript.count) { reader.scrollTo("transcript", anchor: .bottom) }
        }
    }
}

private struct Metrics: View {
    let session: LiveWindowApp
    @State private var resources = "Sampling resources…"

    var body: some View {
        let decibels = session.micDb <= -90 ? "silent" : String(format: "%.0f dB", session.micDb)
        let mic = session.visualOnly ? "Mic off · VSR" : "Mic: \(session.micName) (\(decibels))"
        return VStack(alignment: .leading, spacing: 2) {
            Text(session.frame?.metrics(camera: session.cameraName) ?? "Video: waiting for frames…")
            Text("\(mic)  |  Last: \(session.lastDecode)")
            Text(resources).help("CPU 100% = one core. RAM includes shared MLX allocations. GPU covers the whole Mac.")
        }
        .font(.system(.caption, design: .monospaced)).lineLimit(1)
        .padding(8).frame(maxWidth: .infinity, alignment: .leading)
        .background(.quaternary, in: RoundedRectangle(cornerRadius: 6))
        .task {
            var previous: LiveResources?
            while !Task.isCancelled {
                let current = await Task.detached(priority: .utility) { LiveResources() }.value
                let tracker = session.controller.takeTrackerMeanMilliseconds()
                resources = current.summary(since: previous, trackerMs: tracker)
                previous = current
                try? await Task.sleep(for: .seconds(1))
            }
        }
    }
}

private struct Selectors: View {
    let session: LiveWindowApp

    var body: some View {
        VStack {
            HStack {
                Text("Model")
                Menu(modelName(session.config.weightsURL)) {
                    ForEach(session.models, id: \.self) { url in
                        Button(modelName(url)) { session.switchModel(to: url) }
                    }
                    Divider()
                    Menu("Download Model") {
                        ForEach(ModelCatalog.entries.filter { $0.safetensorsFilename != nil }, id: \.id) { entry in
                            let installed = session.models.contains {
                                $0.lastPathComponent == entry.safetensorsFilename
                            }
                            let size = String(format: "%.2f GB", Double(entry.expectedBytes) / 1e9)
                            Button("\(installed ? "✓ " : "")\(entry.title) (\(size))") {
                                Task { await session.download(entry) }
                            }
                        }
                    }
                    .disabled(session.downloading)
                    Button("Choose Models Folder…", action: session.chooseFolder)
                    Button("Refresh Models…", action: session.refreshModels)
                }
                Picker("Language", selection: Binding(get: { session.config.language }, set: session.setLanguage)) {
                    ForEach(languages, id: \.self) { Text($0) }
                }
                .fixedSize().disabled(session.visualOnly)
                Picker("Mode", selection: Binding(get: { session.config.mode }, set: session.setMode)) {
                    ForEach(DecodeMode.allCases, id: \.self) { mode in Text(mode.rawValue) }
                }
                .fixedSize()
            }
            HStack {
                Text("Cam")
                Menu(session.cameraName) {
                    ForEach(session.cameras, id: \.id) { camera in
                        Button(camera.name) { session.selectCamera(camera) }
                    }
                    Divider()
                    Button("Refresh Cameras…", action: session.refreshCameras)
                }
                Text("Mic")
                Menu(session.micName) {
                    ForEach(session.mics, id: \.id) { mic in
                        Button("\(mic.name) (\(mic.channels)ch)") { session.selectMic(mic) }
                    }
                    Divider()
                    Button("Refresh Mics…", action: session.refreshMics)
                }
                .disabled(session.visualOnly)
            }
        }
        .controlSize(.small).lineLimit(1)
    }

    private var languages: [String] {
        let standard = ["en", "pl", "de", "es", "fr", "it", "pt", "ru", "ar", "el"]
        let current = session.config.language
        return standard.contains(current) ? standard : [current] + standard
    }

    private func modelName(_ url: URL) -> String {
        let stem = url.deletingPathExtension().lastPathComponent
        if session.models.contains(where: { $0 != url && $0.lastPathComponent == url.lastPathComponent }) {
            return "\(stem) (\(url.deletingLastPathComponent().lastPathComponent))"
        }
        let variant = USR2Variant.allCases.first { $0.filename == url.lastPathComponent }
        return variant.map { "\($0.name) · VSR" } ?? stem
    }
}

private struct CameraPreview: View {
    let session: LiveWindowApp

    var body: some View {
        ZStack {
            Color(white: 0.08)
            if let frame = session.frame, let image = frame.cameraImage {
                Image(decorative: image, scale: 1).resizable().scaledToFit()
                    .overlay { GeometryReader { proxy in frame.outline(in: proxy.size) } }
            } else {
                Text("Waiting for camera frames…").foregroundStyle(.gray)
            }
        }
        .overlay(alignment: .topLeading) {
            VStack(alignment: .leading) {
                let mode = "\(session.config.mode.rawValue) · \(session.config.language)"
                Text("\(mode)  ·  \(session.frame?.tracking ?? "Mouth: waiting")")
                    .foregroundStyle(session.frame?.trackingColor ?? .gray)
                switch session.state {
                case let .recording(start):
                    Text("● REC \(start, style: .timer) · \(session.frame?.recordedFrameCount ?? 0) frames")
                        .foregroundStyle(.red)
                case .decoding, .loading: Text(session.status).foregroundStyle(.yellow)
                case .idle: EmptyView()
                }
            }
            .padding(8).background(.black.opacity(0.75), in: RoundedRectangle(cornerRadius: 8)).padding()
        }
        .overlay(alignment: .topTrailing) {
            if let frame = session.frame, let crop = frame.mouthImage {
                VStack {
                    Image(decorative: crop, scale: 1).interpolation(.none).resizable().frame(width: 176, height: 176)
                        .border(frame.trackingColor, width: 2)
                    Text("88×88 crop").foregroundStyle(.white)
                }
                .background(.black.opacity(0.75)).padding()
            }
        }
        .font(.system(.callout, design: .monospaced, weight: .semibold))
    }
}

private extension LiveVideoFrame {
    var trackingColor: Color {
        switch crop.status {
        case .tracked where poseOk != false: .green
        case .lost: .red
        default: .orange
        }
    }

    var tracking: String {
        switch crop.status {
        case .tracked: return "Mouth: tracked"
        case let .fallback(missed): return "Mouth: fallback (\(missed))"
        case .lost: return "Mouth: lost"
        }
    }

    func metrics(camera: String) -> String {
        let summary = poseSummary ?? "\(camera) · \(fps) · \(tracking)"
        return "Video: \(summary) · rec \(recordedFrameCount)f"
    }

    private var fps: String {
        videoFPS.map { String(format: "%.1f fps", $0) } ?? "—"
    }

    @ViewBuilder func outline(in size: CGSize) -> some View {
        let corners = quadOverlayPx?.count == 4 ? quadOverlayPx : crop.roi?.corners()
        if let corners, crop.frameWidth > 0, crop.frameHeight > 0 {
            let scaleX = size.width / CGFloat(crop.frameWidth)
            let scaleY = size.height / CGFloat(crop.frameHeight)
            Path { path in
                path.addLines(corners.map { CGPoint(x: $0.x * scaleX, y: $0.y * scaleY) })
                path.closeSubpath()
            }
            .stroke(trackingColor, style: StrokeStyle(lineWidth: 2.5, dash: trackingColor == .orange ? [6, 4] : []))
        }
    }

    var mouthImage: CGImage? {
        let side = VideoPreprocessor.cropSize
        guard crop.grayscale88x88.count == side * side,
              let provider = CGDataProvider(data: Data(crop.grayscale88x88) as CFData) else { return nil }
        return CGImage(
            width: side, height: side, bitsPerComponent: 8, bitsPerPixel: 8, bytesPerRow: side,
            space: CGColorSpaceCreateDeviceGray(), bitmapInfo: [], provider: provider,
            decode: nil, shouldInterpolate: false, intent: .defaultIntent
        )
    }
}
