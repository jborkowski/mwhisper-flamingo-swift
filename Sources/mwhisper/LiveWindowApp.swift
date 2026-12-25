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
    var lastDecode = "—"
    var cameraName = ""
    var micName = ""
    var transcript: [String] = []
    var models: [URL] = []
    var cameras: [VideoInputDevice] = []
    var mics: [AudioInputDevice] = []
    var downloading = false
    private(set) var depthCamera: LiveD435Capture?
    private(set) var mediaPipeZ = false
    var depthSource: LipDepthSource {
        mediaPipeZ ? (showLipDepth ? .fusion : .mediaPipeZ) : .d435
    }

    private var capturingZ = false
    var depthDetail = LipDepthDetail.face {
        didSet {
            if showLipDepth || config.lipDepthEnabled { depthCamera?.lipDepthDetail = depthDetail }
        }
    }

    var showLipDepth = false {
        didSet {
            depthCamera?.lipDepthDetail = showLipDepth ? depthDetail : nil
            if !showLipDepth { resetLipDepth() }
        }
    }

    var lipDepthMetrics: LipDepthMetricsSummary?
    var lipDepthSeries: [LipDepthWindowPoint] = []
    private(set) var depthRecording: LipDepthRecording?

    private var captureCalibration: LipDepthMetricsSummary?
    private var lastPlotNs: UInt64 = 0
    var wizard: LipDepthWizard?
    let lipDepthTracker = LipDepthWindowTracker()
    private var previousModel: URL?
    private(set) var window: NSWindow?
    private var keyMonitor: Any?

    private init(controller: LiveSessionController) {
        self.controller = controller
        config = controller.config
        depthCamera = controller.videoSource as? LiveD435Capture
    }

    static func run(
        controller: LiveSessionController,
        fineTune: Bool = false,
        mediaPipeZ: Bool = false,
        fusion: Bool = false
    ) {
        let app = NSApplication.shared
        app.setActivationPolicy(.regular)
        let delegate = LiveWindowApp(controller: controller)
        delegate.mediaPipeZ = mediaPipeZ
        if fusion || (fineTune && !mediaPipeZ) { delegate.showLipDepth = true }
        if fineTune { delegate.wizard = LipDepthWizard(restoreOverlay: fusion) }
        app.delegate = delegate
        withExtendedLifetime(delegate) { app.run() }
    }

    func applicationDidFinishLaunching(_: Notification) {
        let menu = NSMenu(), appMenu = NSMenu()
        appMenu.addItem(withTitle: "Quit mwhisper", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
        menu.addItem(withTitle: "", action: nil, keyEquivalent: "").submenu = appMenu
        NSApp.mainMenu = menu
        Task {
            await Live.startCapture(controller)
            showWindow()
        }
    }

    private func showWindow() {
        let lipDepth = config.lipDepthEnabled
        if !lipDepth {
            refreshModels()
            refreshMics()
        }
        refreshCameras()
        bindCallbacks()
        let window = NSWindow(contentViewController: NSHostingController(rootView: LiveView(session: self)))
        window.isReleasedWhenClosed = false
        let title = lipDepth ? "Lip Depth Spike (D435i)" : controller.engine.name
        window.title = "mwhisper live · \(title)"
        window.setContentSize(NSSize(width: 920, height: 760))
        window.center(); window.makeKeyAndOrderFront(nil)
        self.window = window
        NSApp.activate()
        if !lipDepth {
            keyMonitor = NSEvent.addLocalMonitorForEvents(matching: .keyDown) { [weak self] event in
                guard event.window === self?.window, self?.window?.attachedSheet == nil,
                      !(event.window?.firstResponder is NSTextView),
                      event.modifierFlags.isDisjoint(with: [.command, .control, .option]),
                      [" ", "\r", "\u{3}"].contains(event.charactersIgnoringModifiers) else { return event }
                if !event.isARepeat { self?.toggleRecording() }
                return nil
            }
            log("Window ready — press Space or Enter to record (Cmd+Q or close window to quit).")
        } else {
            log("Window ready — Lip Depth Spike (Cmd+Q or close window to quit).")
        }
    }

    func applicationShouldTerminateAfterLastWindowClosed(_: NSApplication) -> Bool { true }

    func applicationWillTerminate(_: Notification) {
        if let keyMonitor { NSEvent.removeMonitor(keyMonitor) }
        controller.stopCapture(); window = nil
    }

    private func log(_ message: String, error: Bool = false) {
        fputs("\(message)\n", error ? stderr : stdout)
        fflush(error ? stderr : stdout)
    }

    private func report(_ message: String, error: Bool = false) {
        status = message; log(message, error: error)
    }

    private func display(_ value: LiveVideoFrame) {
        frame = value
        if let wizard {
            if state == .idle, wizard.step == .capture {
                let stability = wizard.stability
                let calibrated = stability.calibrated
                stability.observe(value, tracker: lipDepthTracker, source: depthSource)
                if showLipDepth, !calibrated, stability.calibrated {
                    lipDepthMetrics = lipDepthTracker.summary
                    depthCamera?.setLipDepthBaseline(lipDepthMetrics?.neutralBaselineMM)
                }
            }
            return
        }
        guard config.lipDepthEnabled || showLipDepth, let sample = value.lipDepth else { return }
        let calibrating = lipDepthTracker.isCalibrating
        lipDepthTracker.append(sample)
        guard calibrating || sample.hostMonotonicNs &- lastPlotNs >= 100_000_000 else { return }
        lastPlotNs = sample.hostMonotonicNs
        lipDepthMetrics = lipDepthTracker.summary
        lipDepthSeries = lipDepthTracker.series
        if calibrating, !lipDepthTracker.isCalibrating {
            depthCamera?.setLipDepthBaseline(lipDepthMetrics?.neutralBaselineMM)
        }
    }

    private func bindCallbacks() {
        controller.onVideoFrame = { [weak self] value in
            DispatchQueue.main.async { self?.display(value) }
        }
        controller.onAudioStats = { [weak self] level, decibels in
            DispatchQueue.main.async { self?.level = level; self?.micDb = decibels }
        }
        controller.onStatusMessage = { [weak self] msg in
            DispatchQueue.main.async { self?.report(msg, error: true) }
        }
        controller.onStateChange = { [weak self] next in DispatchQueue.main.async { self?.update(next) } }
        controller.onPartialResult = { [weak self] result in
            DispatchQueue.main.async { [weak self] in
                guard let self, case .recording = controller.state else { return }
                caption = String(
                    format: "LIVE (%.1fs, %df, %.2fs): %@",
                    result.durationSec, result.videoFrames, result.totalTimeSec, result.text
                )
            }
        }
        controller.onLipDepthRecording = { [weak self] sample in
            DispatchQueue.main.async {
                guard let self, sample.source == self.depthSource else { return }
                if self.capturingZ, sample.source == .mediaPipeZ {
                    self.depthRecording = sample
                    return
                }
                guard let calibration = self.captureCalibration, calibration.isCalibrated else { return }
                var recording = sample
                recording.neutralMM = calibration.neutralBaselineMM
                recording.baselineSDMM = calibration.calibratedBaselineSDMM
                self.depthRecording = recording
            }
        }
        controller.onUtteranceDiagnostics = { [weak self] result, audio, sync in
            DispatchQueue.main.async { [weak self] in
                guard let self else { return }
                let line = result.summary(index: transcript.count + 1, audio: audio, sync: sync)
                log(line); transcript.append(line)
                lastDecode = String(
                    format: "%.2fs [%@] · %df (held %d) · enc %.2fs · dec %.2fs · RTF %.2f · %.0f MB",
                    result.durationSec, result.effectiveMode.rawValue, result.videoFrames, sync.heldFrameCount,
                    result.encodeTimeSec, result.decodeTimeSec, result.rtf, Double(result.peakMemoryBytes) / 1_048_576
                )
            }
        }
    }

    func toggleRecording() {
        guard controller.state == state else { return }
        if state == .idle {
            if let wizard {
                wizard.stability.expire(tracker: lipDepthTracker)
                guard wizard.step == .capture, wizard.stability.ready else { return }
                wizard.message = ""
            }
            guard lipDepthMetrics?.isCalibrating != true else { return }
            guard depthRecording == nil else {
                status = "Save or discard the previous sample first."
                return
            }
            if depthSource == .fusion, lipDepthMetrics?.isCalibrated != true {
                status = "Calibrate neutral lips before recording both signals."
                return
            }
            captureCalibration = showLipDepth ? lipDepthMetrics : nil
            capturingZ = mediaPipeZ && config.mode != .asr
        }
        controller.toggleRecording()
    }

    private func update(_ next: LiveSessionState) {
        state = next
        switch next {
        case .idle:
            caption = ""
            status = (capturingZ || captureCalibration?.isCalibrated == true) && depthRecording == nil
                ? "Incomplete video or missing depth. Check tracking and record again."
                : "Ready — press Space or Enter to record"
            if capturingZ || captureCalibration != nil { wizard?.review(depthRecording) }
            capturingZ = false
            captureCalibration = nil
        case .recording:
            caption = visualOnly ? "LIVE: reading lips…" : "LIVE: listening…"
            status = "Recording — press Space or Enter to stop"
        case .decoding: status = "Decoding…"
        case let .loading(name): status = "Loading \(name)…"
        }
    }

    var visualOnly: Bool { config.mode == .vsr }
}

extension LiveWindowApp {
    func setLanguage(_ language: String) {
        controller.setLanguage(language); config = controller.config; report("Language: \(config.language)")
    }

    func setMode(_ mode: DecodeMode) {
        if mode == .asr, mediaPipeZ { setMediaPipeZ(false) }
        if (mode == .vsr) == visualOnly {
            controller.setMode(mode); config = controller.config; report("Mode: \(mode.rawValue)"); return
        }
        refreshModels()
        guard let weights = ModelPaths.preferredModel(for: mode, in: models, previous: previousModel) else {
            status = "Install \(mode == .vsr ? "USR 2.0" : "Flamingo") from Model → Download Model."
            return
        }
        switchModel(to: weights, mode: mode)
    }

    func switchModel(to weights: sending ModelWeights, mode: DecodeMode? = nil) {
        let url = weights.url
        controller.switchModel(weights: weights, mode: mode) { [weak self] result in
            let loaded = result.map { engine, time in
                let text = engine.loadReport.summary(seconds: time)
                    + " | Config: \(engine.summary) | Compute: \(engine.acceleratorSummary)"
                return (engine.name, time, text)
            }
            DispatchQueue.main.async { [weak self] in
                guard let self else { return }
                switch loaded {
                case .success(let (name, time, summary)):
                    let previous = config
                    config = controller.config
                    if (previous.mode == .vsr) != visualOnly { previousModel = previous.weightsURL; refreshMics() }
                    log(summary); window?.title = "mwhisper live · \(name)"
                    status = String(format: "Loaded %@ in %.2fs", name, time)
                case let .failure(error):
                    let reason = (error as? LocalizedError)?.errorDescription ?? String(describing: error)
                    report("Could not load \(url.lastPathComponent): \(reason)", error: true); refreshModels()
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
        panel.canChooseDirectories = true; panel.canChooseFiles = false
        panel.directoryURL = modelsDirectory; panel.prompt = "Use Folder"
        guard panel.runModal() == .OK, let url = panel.url else { return }
        ModelPaths.savedModelsDir = url; controller.setModelsDir(url)
        config = controller.config; refreshModels()
        report("Models folder: \(url.path) (\(models.count) models)")
    }

    func download(_ entry: ModelCatalogEntry) async {
        guard !downloading else { return }
        downloading = true; status = "Preparing download: \(entry.id)…"
        defer { downloading = false; refreshModels() }
        do {
            let url = try await ModelDownloader.download(entry, to: modelsDirectory) { @Sendable [weak self] event in
                DispatchQueue.main.async { [weak self] in
                    guard let self, downloading else { return }
                    switch event {
                    case let .downloading(_, got, total, bps):
                        status = ModelDownloader.progressLine(
                            prefix: "Downloading \(entry.id):", downloadedBytes: got,
                            totalBytes: total, bytesPerSecond: bps, fractionDigits: 0
                        )
                    case .converting: status = "Converting \(entry.id) to FP16…"
                    default: break
                    }
                }
            }
            report("Model ready: \(url.path)")
        } catch { report("Download failed (\(entry.id)): \(error)", error: true) }
    }

    func refreshCameras() {
        cameras = controller.listVideoDevices()
        cameraName = controller.selectedCameraName ?? "Off"
        let camera = controller.videoSource as? LiveD435Capture
        if camera !== depthCamera {
            if showLipDepth { showLipDepth = false }
            depthCamera = camera
        }
    }

    func refreshMics() {
        mics = visualOnly ? [] : LiveAudioCapture.listInputDevices()
        micName = visualOnly ? "Off" : controller.audioCapture.selectedDeviceName
    }

    func selectCamera(_ camera: VideoInputDevice) {
        guard camera.id != controller.selectedCameraID else { return }
        if mediaPipeZ { setMediaPipeZ(false) }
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
        } catch { report("Mic switch failed: \(error)", error: true) }
        refreshMics()
    }

    func setMediaPipeZ(_ enabled: Bool) {
        do {
            try controller.setMediaPipeZ(enabled)
            mediaPipeZ = enabled
            status = enabled ? "MediaPipe Z enabled" : "Ready — press Space or Enter to record"
        } catch { report("MediaPipe Z failed · \(error)", error: true) }
    }

    func beginWizard() {
        guard state == .idle, depthRecording == nil, mediaPipeZ || depthCamera != nil,
              config.mode != .asr, config.language == "en" else { return }
        wizard = LipDepthWizard(restoreOverlay: showLipDepth)
        if !mediaPipeZ { showLipDepth = true }
        resetLipDepth()
    }

    func calibrateLipDepthNeutral() {
        depthCamera?.setLipDepthBaseline(nil)
        lipDepthTracker.startCalibration(targetValidFrames: 50)
        lipDepthMetrics = lipDepthTracker.summary
        lipDepthSeries = lipDepthTracker.series
    }

    func discardTake() {
        depthRecording = nil
        status = "Ready — press Space or Enter to record"
    }

    func resetLipDepth() {
        lastPlotNs = 0
        depthCamera?.setLipDepthBaseline(nil)
        lipDepthTracker.reset()
        lipDepthMetrics = lipDepthTracker.summary
        lipDepthSeries = lipDepthTracker.series
    }

    func saveDepthRecording() async {
        guard let window, let recording = depthRecording else { return }
        let panel = NSSavePanel()
        panel.nameFieldStringValue = "lip-depth-\(Int(Date().timeIntervalSince1970)).safetensors"
        panel.message = "Review the spoken words before saving the mouth crops, depth and any recorded audio."
        let reference = NSTextField(string: recording.hypothesis)
        reference.placeholderString = "What did you say?"
        reference.frame.size = NSSize(width: 420, height: 24)
        panel.accessoryView = reference
        guard await panel.beginSheetModal(for: window) == .OK, let url = panel.url else { return }
        do {
            try await recording.save(to: url, transcript: reference.stringValue)
            depthRecording = nil
            report("Saved \(recording.frames.count) frames to \(url.lastPathComponent)")
        } catch { report(error.localizedDescription, error: true) }
    }
}

private struct LiveView: View {
    let session: LiveWindowApp
    @State private var resources = "Sampling resources…"

    var body: some View {
        if session.config.lipDepthEnabled {
            LipDepthView(session: session)
        } else {
            standardBody
        }
    }

    private var standardBody: some View {
        VStack(spacing: 8) {
            HStack(spacing: 0) {
                preview
                if session.showLipDepth { LipDepthInspector(session: session) }
            }
            if let wizard = session.wizard {
                LipDepthWizardView(session: session, wizard: wizard)
            } else {
                controls
            }
        }
        .frame(minWidth: 680, minHeight: 680)
        .task {
            var previous: LiveResources?
            while !Task.isCancelled {
                let current = await Task.detached(priority: .utility) { LiveResources() }.value
                let trackerMs = session.controller.takeTrackerMeanMilliseconds()
                resources = current.summary(since: previous, trackerMs: trackerMs)
                previous = current
                try? await Task.sleep(for: .seconds(1))
            }
        }
    }

    @ViewBuilder private var controls: some View {
        @Bindable var session = session
        let decibels = session.micDb <= -90 ? "silent" : String(format: "%.0f dB", session.micDb)
        let mic = session.visualOnly ? "Mic off · VSR" : "Mic: \(session.micName) (\(decibels))"
        VStack(alignment: .leading, spacing: 8) {
            if session.depthRecording != nil {
                HStack {
                    Text("Unsaved sample").font(.headline)
                    Spacer()
                    Button("Discard", role: .destructive, action: session.discardTake)
                    Button("Save Sample…") { Task { await session.saveDepthRecording() } }
                }
            }
            if session.showLipDepth {
                LipDepthView(session: session).recordingPanel
            }
            VStack(alignment: .leading, spacing: 2) {
                Text(session.frame?.metrics(camera: session.cameraName) ?? "Video: waiting for frames…")
                if session.mediaPipeZ {
                    let value = session.frame?.mediaPipeZ.map { String(format: "%.2f%%", $0 * 100) } ?? "—"
                    let ready = session.controller.engine.hasAdapter(for: session.depthSource)
                    let status = session.showLipDepth ? "Fusion" : (ready ? "Adapter ready" : "Capture only")
                    Text("MediaPipe Z · \(value) of eye distance · \(status)")
                }
                Text("\(mic)  |  Last: \(session.lastDecode)")
                Text(resources).help("CPU 100% = one core. RAM includes shared MLX. GPU covers the whole Mac.")
            }
            .font(.system(.caption, design: .monospaced)).lineLimit(1)
            .padding(8).frame(maxWidth: .infinity, alignment: .leading)
            .background(.quaternary, in: RoundedRectangle(cornerRadius: 6))
            selectors.disabled(session.state != .idle || session.depthRecording != nil)
            HStack {
                Text(session.status).lineLimit(1).help(session.status)
                Spacer()
                if session.depthCamera != nil || session.mediaPipeZ {
                    Button("Fine-tune…", action: session.beginWizard)
                        .disabled(session.state != .idle || session.depthRecording != nil
                            || session.config.mode == .asr || session.config.language != "en")
                        .help("Collect labeled English VSR or AVSR clips and fine-tune the depth adapter locally.")
                }
                Toggle("MediaPipe Z", isOn: Binding(get: { session.mediaPipeZ }, set: session.setMediaPipeZ))
                    .fixedSize()
                    .disabled(session.state != .idle || session.depthRecording != nil || session.config.mode == .asr)
                    .help("Use relative lip depth estimated from the full face.")
                if session.depthCamera != nil {
                    Toggle("Lip Depth", isOn: $session.showLipDepth)
                        .fixedSize()
                        .disabled(session.state != .idle || session.depthRecording != nil)
                        .help("Measure lip motion and use calibrated depth when a trained adapter is loaded.")
                }
                if !session.visualOnly {
                    ProgressView(value: session.level).tint(session.level > 0.8 ? .orange : .green)
                        .frame(width: 100).accessibilityLabel("Microphone level")
                }
                Button(recordButton.title) { session.toggleRecording() }
                    .disabled(!recordButton.enabled)
            }
            Text(session.caption).lineLimit(1).truncationMode(.head).foregroundStyle(.yellow)
                .font(.system(.callout, design: .monospaced, weight: .semibold))
            ScrollViewReader { reader in
                ScrollView {
                    Text(session.transcript.joined(separator: "\n"))
                        .font(.system(.callout, design: .monospaced)).textSelection(.enabled)
                        .frame(maxWidth: .infinity, alignment: .leading).padding(8).id("transcript")
                }
                .frame(height: session.showLipDepth ? 80 : 150)
                .background(.background, in: RoundedRectangle(cornerRadius: 6))
                .onChange(of: session.transcript.count) { reader.scrollTo("transcript", anchor: .bottom) }
            }
        }
        .padding([.horizontal, .bottom], 14)
    }

    private var selectors: some View {
        VStack {
            HStack {
                Text("Model")
                Menu(modelName(session.config.weightsURL)) {
                    ForEach(session.models, id: \.self) { url in
                        Button(modelName(url)) { session.switchModel(to: ModelWeights(url)) }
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
                    ForEach(DecodeMode.allCases, id: \.self) { Text($0.rawValue) }
                }
                .fixedSize()
            }
            HStack {
                Text("Cam")
                Menu(session.cameraName) {
                    ForEach(session.cameras, id: \.id) { cam in Button(cam.name) { session.selectCamera(cam) } }
                    Divider(); Button("Refresh Cameras…", action: session.refreshCameras)
                }
                Text("Mic")
                Menu(session.micName) {
                    ForEach(session.mics, id: \.id) { mic in
                        Button("\(mic.name) (\(mic.channels)ch)") { session.selectMic(mic) }
                    }
                    Divider(); Button("Refresh Mics…", action: session.refreshMics)
                }
                .disabled(session.visualOnly)
            }
        }
        .controlSize(.small).lineLimit(1)
    }

    private var languages: [String] {
        let base = ["en", "pl", "de", "es", "fr", "it", "pt", "ru", "ar", "el"]
        return base.contains(session.config.language) ? base : [session.config.language] + base
    }

    private var recordButton: (title: String, enabled: Bool) {
        switch session.state {
        case .idle: ("Start Recording", session.depthRecording == nil && session.lipDepthMetrics?.isCalibrating != true)
        case .recording: ("Stop & Decode", true)
        case .decoding: ("Decoding…", false)
        case .loading: ("Loading…", false)
        }
    }

    private func modelName(_ url: URL) -> String {
        let stem = url.deletingPathExtension().lastPathComponent
        if session.models.contains(where: { $0 != url && $0.lastPathComponent == url.lastPathComponent }) {
            return "\(stem) (\(url.deletingLastPathComponent().lastPathComponent))"
        }
        return USR2Variant.allCases.first { $0.filename == url.lastPathComponent }.map { "\($0.name) · VSR" } ?? stem
    }

    private var preview: some View {
        session.cameraPreview
            .overlay(alignment: .topLeading) {
                VStack(alignment: .leading) {
                    Text("\(session.config.mode.rawValue) · \(session.config.language)  ·  "
                        + (session.frame?.tracking ?? "Mouth: waiting"))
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
                    let edge: CGFloat = session.showLipDepth ? 112 : 176
                    VStack {
                        Image(decorative: crop, scale: 1).interpolation(.none).resizable().frame(
                            width: edge,
                            height: edge
                        )
                        .border(frame.trackingColor, width: 2)
                        Text("88×88 crop").foregroundStyle(.white)
                    }
                    .background(.black.opacity(0.75)).padding()
                }
            }
            .font(.system(.callout, design: .monospaced, weight: .semibold))
    }
}

extension LiveWindowApp {
    var cameraPreview: some View {
        ZStack {
            Color(white: 0.08)
            if let frame, let image = frame.cameraImage {
                Image(decorative: image, scale: 1).resizable().scaledToFit()
                    .overlay {
                        if showLipDepth || config.lipDepthEnabled {
                            LipDepthView.samplingOverlay(frame)
                        } else {
                            GeometryReader { proxy in frame.outline(in: proxy.size) }
                        }
                    }
            } else {
                Text("Waiting for camera frames…").foregroundStyle(.gray)
            }
        }
    }
}

extension LiveVideoFrame {
    var trackingColor: Color {
        switch crop.status {
        case .tracked where poseOk != false: .green
        case .lost: .red
        default: .orange
        }
    }

    var tracking: String {
        switch crop.status {
        case .tracked: poseOk == false ? "Mouth: off-axis" : "Mouth: tracked"
        case let .fallback(missed): "Mouth: fallback (\(missed))"
        case .lost: "Mouth: lost"
        }
    }

    func metrics(camera: String) -> String {
        "Video: \(poseSummary ?? "\(camera) · \(videoFPS.map { String(format: "%.1f fps", $0) } ?? "—") · \(tracking)")"
            + " · rec \(recordedFrameCount)f"
    }

    @ViewBuilder func outline(in size: CGSize) -> some View {
        if let corners = crop.quadOverlayPx, corners.count == 4, crop.frameWidth > 0, crop.frameHeight > 0 {
            let scaleX = size.width / CGFloat(crop.frameWidth), scaleY = size.height / CGFloat(crop.frameHeight)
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
