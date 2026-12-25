import AppKit
import CoreAudio
import CoreGraphics
import Foundation
import MWhisperFlamingo

private func logLine(_ message: String, error: Bool = false) {
    let stream = error ? stderr : stdout
    fputs("\(message)\n", stream)
    fflush(stream)
}

private final class CameraPreviewView: NSView {
    override var isFlipped: Bool { true }

    private var currentFrame: LiveVideoFrame?
    private var mouthCGImage: CGImage?
    private var sessionState: LiveSessionState = .idle
    private var modeLabel: String

    init(modeLabel: String) {
        self.modeLabel = modeLabel
        super.init(frame: .zero)
        wantsLayer = true
    }

    required init?(coder: NSCoder) {
        self.modeLabel = "avsr · en"
        super.init(coder: coder)
    }

    func update(frame: LiveVideoFrame, state: LiveSessionState) {
        self.currentFrame = frame
        self.sessionState = state
        self.mouthCGImage = Self.makeGrayscaleCGImage(from: frame.crop.grayscale88x88, size: VideoPreprocessor.cropSize)
        needsDisplay = true
    }

    func updateState(_ state: LiveSessionState) {
        self.sessionState = state
        needsDisplay = true
    }

    func updateModeLabel(_ label: String) {
        self.modeLabel = label
        needsDisplay = true
    }

    func clearFrame() {
        self.currentFrame = nil
        self.mouthCGImage = nil
        needsDisplay = true
    }

    private static func makeGrayscaleCGImage(from pixels: [UInt8], size: Int) -> CGImage? {
        guard pixels.count == size * size else { return nil }
        let data = Data(pixels)
        guard let provider = CGDataProvider(data: data as CFData) else { return nil }
        return CGImage(
            width: size,
            height: size,
            bitsPerComponent: 8,
            bitsPerPixel: 8,
            bytesPerRow: size,
            space: CGColorSpaceCreateDeviceGray(),
            bitmapInfo: CGBitmapInfo(rawValue: 0),
            provider: provider,
            decode: nil,
            shouldInterpolate: false,
            intent: .defaultIntent
        )
    }

    override func draw(_ dirtyRect: NSRect) {
        NSColor(calibratedWhite: 0.08, alpha: 1.0).setFill()
        bounds.fill()

        var drawRect = bounds
        if let frame = currentFrame, let cgImage = frame.cameraImage {
            let imgW = CGFloat(cgImage.width)
            let imgH = CGFloat(cgImage.height)
            let scale = min(bounds.width / imgW, bounds.height / imgH)
            let w = imgW * scale
            let h = imgH * scale
            drawRect = NSRect(
                x: (bounds.width - w) * 0.5,
                y: (bounds.height - h) * 0.5,
                width: w,
                height: h
            )
            let nsImage = NSImage(cgImage: cgImage, size: drawRect.size)
            nsImage.draw(in: drawRect)

            let overlayCorners: [(x: Double, y: Double)]?
            if let quad = frame.quadOverlayPx, quad.count == 4 {
                overlayCorners = quad
            } else {
                overlayCorners = frame.crop.roi?.corners()
            }

            if let corners = overlayCorners, frame.crop.frameWidth > 0, frame.crop.frameHeight > 0 {
                let sx = drawRect.width / CGFloat(frame.crop.frameWidth)
                let sy = drawRect.height / CGFloat(frame.crop.frameHeight)
                let path = NSBezierPath()
                for (i, c) in corners.enumerated() {
                    let pt = NSPoint(
                        x: drawRect.origin.x + CGFloat(c.x) * sx,
                        y: drawRect.origin.y + CGFloat(c.y) * sy
                    )
                    if i == 0 {
                        path.move(to: pt)
                    } else {
                        path.line(to: pt)
                    }
                }
                path.close()
                path.lineWidth = 2.5
                switch frame.crop.status {
                case .tracked where frame.poseOk != false:
                    NSColor.systemGreen.setStroke()
                case .lost:
                    NSColor.systemRed.setStroke()
                default:
                    NSColor.systemOrange.setStroke()
                    path.setLineDash([6, 4], count: 2, phase: 0)
                }
                path.stroke()
            }
        } else {
            let placeholder = "Waiting for camera frames…" as NSString
            let attrs: [NSAttributedString.Key: Any] = [
                .font: NSFont.systemFont(ofSize: 15, weight: .medium),
                .foregroundColor: NSColor(calibratedWhite: 0.72, alpha: 1.0),
            ]
            let size = placeholder.size(withAttributes: attrs)
            placeholder.draw(
                at: NSPoint(x: (bounds.width - size.width) * 0.5, y: (bounds.height - size.height) * 0.5),
                withAttributes: attrs
            )
        }

        drawMouthInset()
        drawHUD()
    }

    private func drawMouthInset() {
        let insetSize: CGFloat = 176
        let margin: CGFloat = 16
        let labelHeight: CGFloat = 20
        let containerRect = NSRect(
            x: bounds.width - insetSize - margin,
            y: margin,
            width: insetSize,
            height: insetSize + labelHeight
        )
        let imageRect = NSRect(
            x: containerRect.minX,
            y: containerRect.minY,
            width: insetSize,
            height: insetSize
        )

        NSColor(calibratedWhite: 0.0, alpha: 0.75).setFill()
        containerRect.fill()

        if let mouthCGImage {
            NSGraphicsContext.saveGraphicsState()
            NSGraphicsContext.current?.imageInterpolation = .none
            NSImage(cgImage: mouthCGImage, size: imageRect.size).draw(in: imageRect)
            NSGraphicsContext.restoreGraphicsState()
        }

        let borderColor: NSColor
        switch currentFrame?.crop.status {
        case .tracked where currentFrame?.poseOk != false: borderColor = .systemGreen
        case .lost, .none: borderColor = NSColor(calibratedWhite: 0.55, alpha: 1.0)
        default: borderColor = .systemOrange
        }
        let border = NSBezierPath(rect: imageRect)
        border.lineWidth = 2
        borderColor.setStroke()
        border.stroke()

        let caption = "88×88 crop" as NSString
        let attrs: [NSAttributedString.Key: Any] = [
            .font: NSFont.monospacedSystemFont(ofSize: 11, weight: .medium),
            .foregroundColor: NSColor.white,
        ]
        let sz = caption.size(withAttributes: attrs)
        caption.draw(
            at: NSPoint(
                x: containerRect.minX + (insetSize - sz.width) * 0.5,
                y: imageRect.maxY + (labelHeight - sz.height) * 0.5
            ),
            withAttributes: attrs
        )
    }

    private func drawHUD() {
        let trackingText: String
        let trackingColor: NSColor
        if let poseSummary = currentFrame?.poseSummary {
            trackingText = poseSummary
            switch currentFrame?.crop.status {
            case .tracked where currentFrame?.poseOk != false:
                trackingColor = .systemGreen
            case .lost:
                trackingColor = .systemRed
            default:
                trackingColor = .systemOrange
            }
        } else {
            let fpsPart = currentFrame?.videoFPS.map { String(format: " · %.1f fps", $0) } ?? ""
            switch currentFrame?.crop.status {
            case .tracked:
                trackingText = "Mouth: tracked\(fpsPart)"
                trackingColor = .systemGreen
            case .fallback(let missed):
                trackingText = "Mouth: fallback (\(missed))\(fpsPart)"
                trackingColor = .systemOrange
            case .lost:
                trackingText = "Mouth: lost\(fpsPart)"
                trackingColor = .systemRed
            case .none:
                trackingText = "Mouth: waiting"
                trackingColor = NSColor(calibratedWhite: 0.75, alpha: 1.0)
            }
        }

        let margin: CGFloat = 16
        let paddingX: CGFloat = 10
        let paddingY: CGFloat = 6
        let line1 = "\(modeLabel)  ·  \(trackingText)"
        var line2: String?
        if case .recording(let startedAt) = sessionState {
            let elapsed = max(0, Date().timeIntervalSince(startedAt))
            let frames = currentFrame?.recordedFrameCount ?? 0
            line2 = String(format: "REC  %.1fs  ·  %d frames", elapsed, frames)
        } else if case .decoding = sessionState {
            line2 = "Decoding…"
        } else if case .loading(let name) = sessionState {
            line2 = "Loading \(name)…"
        }

        let attrs1: [NSAttributedString.Key: Any] = [
            .font: NSFont.monospacedSystemFont(ofSize: 12, weight: .semibold),
            .foregroundColor: trackingColor,
        ]
        let attrs2: [NSAttributedString.Key: Any] = [
            .font: NSFont.monospacedSystemFont(ofSize: 12, weight: .bold),
            .foregroundColor: {
                if case .recording = sessionState { return NSColor.systemRed }
                return NSColor.systemYellow
            }(),
        ]

        let size1 = (line1 as NSString).size(withAttributes: attrs1)
        let size2 = line2.map { ($0 as NSString).size(withAttributes: attrs2) } ?? .zero
        let width = max(size1.width, size2.width + 14) + paddingX * 2
        let height = size1.height + (line2 != nil ? size2.height + 4 : 0) + paddingY * 2
        let pillRect = NSRect(x: margin, y: margin, width: width, height: height)

        let pill = NSBezierPath(roundedRect: pillRect, xRadius: 8, yRadius: 8)
        NSColor(calibratedWhite: 0.0, alpha: 0.72).setFill()
        pill.fill()

        (line1 as NSString).draw(at: NSPoint(x: pillRect.minX + paddingX, y: pillRect.minY + paddingY), withAttributes: attrs1)
        if let line2 {
            var textX = pillRect.minX + paddingX
            let textY = pillRect.minY + paddingY + size1.height + 4
            if case .recording = sessionState {
                let dotRect = NSRect(x: textX, y: textY + (size2.height - 8) * 0.5, width: 8, height: 8)
                NSColor.systemRed.setFill()
                NSBezierPath(ovalIn: dotRect).fill()
                textX += 14
            }
            (line2 as NSString).draw(at: NSPoint(x: textX, y: textY), withAttributes: attrs2)
        }
    }
}

private final class LevelBarView: NSView {
    var level: Float = 0 {
        didSet { needsDisplay = true }
    }

    override func draw(_ dirtyRect: NSRect) {
        NSColor(calibratedWhite: 0.22, alpha: 1.0).setFill()
        NSBezierPath(roundedRect: bounds, xRadius: 3, yRadius: 3).fill()

        let clamped = max(0, min(1, CGFloat(level)))
        if clamped > 0 {
            let fillRect = NSRect(x: 0, y: 0, width: bounds.width * clamped, height: bounds.height)
            (clamped > 0.8 ? NSColor.systemOrange : NSColor.systemGreen).setFill()
            NSBezierPath(roundedRect: fillRect, xRadius: 3, yRadius: 3).fill()
        }
    }
}

@MainActor
private final class LiveAppDelegate: NSObject, NSApplicationDelegate, NSWindowDelegate {
    private let controller: LiveSessionController
    private var window: NSWindow!
    private var previewView: CameraPreviewView!
    private var videoMetricsLabel: NSTextField!
    private var audioDecodeMetricsLabel: NSTextField!
    private var resourcesLabel: NSTextField!
    private var previousResources: LiveResources?
    private let resourceTimer = DispatchSource.makeTimerSource(queue: .global(qos: .utility))
    private var liveCaptionLabel: NSTextField!
    private var statusLabel: NSTextField!
    private var modelPopup: NSPopUpButton!
    private var modelURLs: [URL] = []
    private var previousModelURL: URL?
    private var isDownloadingModel = false
    private var langPopup: NSPopUpButton!
    private var langOptions: [String] = []
    private var modePopup: NSPopUpButton!
    private var cameraPopup: NSPopUpButton!
    private var cameraDevices: [VideoInputDevice] = []
    private var micPopup: NSPopUpButton!
    private var micDevices: [AudioInputDevice] = []
    private var levelBar: LevelBarView!
    private var recordButton: NSButton!
    private var transcriptTextView: NSTextView!
    private var keyMonitor: Any?
    private var utteranceIndex = 0
    private var shuttingDown = false
    private var lastMicDb: Float = -96.0
    private var lastDecodeSummary: String = "—"

    init(controller: LiveSessionController) {
        self.controller = controller
        super.init()
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        let modeLabel = "\(controller.config.mode.rawValue) · \(controller.config.language)"
        previewView = CameraPreviewView(modeLabel: modeLabel)
        previewView.translatesAutoresizingMaskIntoConstraints = false

        videoMetricsLabel = makeMetricsLabel("Video: waiting for frames…")
        audioDecodeMetricsLabel = makeMetricsLabel("Mic: —  |  Last: —")

        resourcesLabel = makeMetricsLabel("Sampling resources…")
        resourcesLabel.toolTip = "CPU 100% = one core. RAM includes shared MLX allocations. GPU covers the whole Mac. "
            + "ANE tracker shows mean elapsed time per D435i detection, including expression scores."
        let metricsStack = makeStack(
            [videoMetricsLabel, audioDecodeMetricsLabel, resourcesLabel], .vertical, alignment: .leading, spacing: 2
        )

        let metricsBox = NSView()
        metricsBox.wantsLayer = true
        metricsBox.layer?.backgroundColor = NSColor(calibratedWhite: 0.14, alpha: 1.0).cgColor
        metricsBox.layer?.cornerRadius = 6
        metricsBox.translatesAutoresizingMaskIntoConstraints = false
        metricsBox.addSubview(metricsStack)

        modelPopup = makePopup(#selector(handleModelChanged))
        reloadModelMenu()

        langPopup = makePopup(#selector(handleLangChanged))
        let initialLang = controller.config.language.lowercased()
        langOptions = ["en", "pl", "de", "es", "fr", "it", "pt", "ru", "ar", "el"]
        if !langOptions.contains(initialLang) {
            langOptions.insert(initialLang, at: 0)
        }
        langPopup.addItems(withTitles: langOptions)
        langPopup.selectItem(withTitle: initialLang)

        modePopup = makePopup(#selector(handleModeChanged))
        modePopup.addItems(withTitles: [DecodeMode.avsr, .asr, .vsr].map(\.rawValue))

        cameraPopup = makePopup(#selector(handleCameraChanged))
        reloadCameraMenu()

        micPopup = makePopup(#selector(handleMicChanged))

        let modelRow = makeStack([makeSelectorLabel("Model:"), modelPopup, langPopup, modePopup], .horizontal, alignment: .centerY, spacing: 8)
        let devicesRow = makeStack([makeSelectorLabel("Cam:"), cameraPopup, makeSelectorLabel("Mic:"), micPopup], .horizontal, alignment: .centerY, spacing: 8)
        let selectorsStack = makeStack([modelRow, devicesRow], .vertical, alignment: .leading, spacing: 6)

        statusLabel = NSTextField(labelWithString: "Ready — press Space or Enter to record")
        statusLabel.font = NSFont.systemFont(ofSize: 13, weight: .medium)
        statusLabel.lineBreakMode = .byTruncatingTail
        statusLabel.translatesAutoresizingMaskIntoConstraints = false

        levelBar = LevelBarView()
        levelBar.translatesAutoresizingMaskIntoConstraints = false

        recordButton = NSButton(title: "Start Recording", target: self, action: #selector(handleToggleButton))
        recordButton.bezelStyle = .rounded
        recordButton.translatesAutoresizingMaskIntoConstraints = false

        liveCaptionLabel = NSTextField(labelWithString: "")
        liveCaptionLabel.font = NSFont.monospacedSystemFont(ofSize: 12, weight: .semibold)
        liveCaptionLabel.textColor = .systemYellow
        liveCaptionLabel.lineBreakMode = .byTruncatingHead
        liveCaptionLabel.isHidden = true
        liveCaptionLabel.translatesAutoresizingMaskIntoConstraints = false

        let scrollView = NSScrollView()
        scrollView.hasVerticalScroller = true
        scrollView.borderType = .bezelBorder
        scrollView.translatesAutoresizingMaskIntoConstraints = false

        transcriptTextView = NSTextView()
        transcriptTextView.isEditable = false
        transcriptTextView.isSelectable = true
        transcriptTextView.font = NSFont.monospacedSystemFont(ofSize: 12, weight: .regular)
        transcriptTextView.textContainerInset = NSSize(width: 8, height: 8)
        transcriptTextView.autoresizingMask = [.width]
        transcriptTextView.isHorizontallyResizable = false
        transcriptTextView.isVerticallyResizable = true
        transcriptTextView.textContainer?.widthTracksTextView = true
        scrollView.documentView = transcriptTextView

        let controlsRow = makeStack([statusLabel, levelBar, recordButton], .horizontal, alignment: .centerY, spacing: 10)

        let contentView = NSView()
        contentView.addSubview(previewView)
        contentView.addSubview(metricsBox)
        contentView.addSubview(selectorsStack)
        contentView.addSubview(controlsRow)
        contentView.addSubview(liveCaptionLabel)
        contentView.addSubview(scrollView)

        NSLayoutConstraint.activate([
            previewView.topAnchor.constraint(equalTo: contentView.topAnchor),
            previewView.leadingAnchor.constraint(equalTo: contentView.leadingAnchor),
            previewView.trailingAnchor.constraint(equalTo: contentView.trailingAnchor),
            previewView.heightAnchor.constraint(greaterThanOrEqualToConstant: 360),

            metricsBox.topAnchor.constraint(equalTo: previewView.bottomAnchor, constant: 8),
            metricsBox.leadingAnchor.constraint(equalTo: contentView.leadingAnchor, constant: 14),
            metricsBox.trailingAnchor.constraint(equalTo: contentView.trailingAnchor, constant: -14),

            metricsStack.topAnchor.constraint(equalTo: metricsBox.topAnchor, constant: 6),
            metricsStack.bottomAnchor.constraint(equalTo: metricsBox.bottomAnchor, constant: -6),
            metricsStack.leadingAnchor.constraint(equalTo: metricsBox.leadingAnchor, constant: 10),
            metricsStack.trailingAnchor.constraint(equalTo: metricsBox.trailingAnchor, constant: -10),

            selectorsStack.topAnchor.constraint(equalTo: metricsBox.bottomAnchor, constant: 8),
            selectorsStack.leadingAnchor.constraint(equalTo: contentView.leadingAnchor, constant: 14),
            selectorsStack.trailingAnchor.constraint(lessThanOrEqualTo: contentView.trailingAnchor, constant: -14),

            modelPopup.widthAnchor.constraint(lessThanOrEqualToConstant: 340),
            langPopup.widthAnchor.constraint(equalToConstant: 64),
            modePopup.widthAnchor.constraint(equalToConstant: 72),
            cameraPopup.widthAnchor.constraint(lessThanOrEqualToConstant: 280),
            micPopup.widthAnchor.constraint(lessThanOrEqualToConstant: 280),

            controlsRow.topAnchor.constraint(equalTo: selectorsStack.bottomAnchor, constant: 6),
            controlsRow.leadingAnchor.constraint(equalTo: contentView.leadingAnchor, constant: 14),
            controlsRow.trailingAnchor.constraint(equalTo: contentView.trailingAnchor, constant: -14),

            levelBar.widthAnchor.constraint(equalToConstant: 100),
            levelBar.heightAnchor.constraint(equalToConstant: 10),

            liveCaptionLabel.topAnchor.constraint(equalTo: controlsRow.bottomAnchor, constant: 6),
            liveCaptionLabel.leadingAnchor.constraint(equalTo: contentView.leadingAnchor, constant: 14),
            liveCaptionLabel.trailingAnchor.constraint(equalTo: contentView.trailingAnchor, constant: -14),

            scrollView.topAnchor.constraint(equalTo: liveCaptionLabel.bottomAnchor, constant: 6),
            scrollView.leadingAnchor.constraint(equalTo: contentView.leadingAnchor, constant: 14),
            scrollView.trailingAnchor.constraint(equalTo: contentView.trailingAnchor, constant: -14),
            scrollView.bottomAnchor.constraint(equalTo: contentView.bottomAnchor, constant: -14),
            scrollView.heightAnchor.constraint(equalToConstant: 150),
        ])

        window = NSWindow(
            contentRect: NSRect(x: 0, y: 0, width: 920, height: 760),
            styleMask: [.titled, .closable, .miniaturizable, .resizable],
            backing: .buffered,
            defer: false
        )
        window.title = "mwhisper live · \(controller.engine.name)"
        window.minSize = NSSize(width: 680, height: 680)
        window.contentView = contentView
        window.delegate = self
        window.center()

        bindCallbacks()
        startResourceMonitor()
        refreshRecognizerControls()
        installKeyboardMonitor()
        window.makeKeyAndOrderFront(nil)
        window.orderFrontRegardless()
        NSApp.activate(ignoringOtherApps: true)
        logLine("Window ready — press Space or Enter to record (Cmd+Q or close window to quit).")
    }

    private func makeMetricsLabel(_ text: String) -> NSTextField {
        let label = NSTextField(labelWithString: text)
        label.font = NSFont.monospacedSystemFont(ofSize: 11, weight: .medium)
        label.textColor = .secondaryLabelColor
        label.lineBreakMode = .byTruncatingTail
        return label
    }

    private func makePopup(_ action: Selector) -> NSPopUpButton {
        let popup = NSPopUpButton(frame: .zero, pullsDown: false)
        popup.controlSize = .small
        popup.font = NSFont.systemFont(ofSize: 11)
        popup.target = self
        popup.action = action
        popup.translatesAutoresizingMaskIntoConstraints = false
        return popup
    }

    private func makeStack(
        _ views: [NSView],
        _ orientation: NSUserInterfaceLayoutOrientation,
        alignment: NSLayoutConstraint.Attribute,
        spacing: CGFloat
    ) -> NSStackView {
        let stack = NSStackView(views: views)
        stack.orientation = orientation
        stack.alignment = alignment
        stack.spacing = spacing
        stack.translatesAutoresizingMaskIntoConstraints = false
        return stack
    }

    private func reloadModelMenu() {
        let currentURL = controller.config.weightsURL.standardizedFileURL
        let urls = ModelPaths.discoverSafetensors(
            explicitDir: controller.config.modelsDir,
            weightsURL: currentURL
        )

        let stemCounts = urls.reduce(into: [String: Int]()) {
            $0[$1.deletingPathExtension().lastPathComponent, default: 0] += 1
        }

        modelURLs = urls
        modelPopup.removeAllItems()
        var selectedItem: NSMenuItem?
        for (idx, url) in urls.enumerated() {
            let stem = url.deletingPathExtension().lastPathComponent
            let title = (stemCounts[stem] ?? 0) > 1
                ? "\(stem) (\(url.deletingLastPathComponent().lastPathComponent))"
                : stem
            let variant = USR2Variant.allCases.first { $0.filename == url.lastPathComponent }
            let label = stemCounts[stem] == 1 ? variant.map { "\($0.name) · VSR" } ?? title : title
            let item = NSMenuItem(title: label, action: nil, keyEquivalent: "")
            item.tag = idx
            modelPopup.menu?.addItem(item)
            if url.standardizedFileURL == currentURL {
                selectedItem = item
            }
        }
        modelPopup.menu?.addItem(NSMenuItem.separator())
        let downloadSubmenu = NSMenu(title: "Download Model")
        let searchDirs = ModelPaths.searchDirectories(
            explicitDir: controller.config.modelsDir,
            weightsURL: currentURL
        )
        for entry in ModelCatalog.entries where entry.safetensorsFilename != nil {
            let sizeGB = Double(entry.expectedBytes) / 1_000_000_000.0
            let installed = searchDirs.contains { ModelDownloader.installedURL(for: entry, in: $0) != nil }
            let prefix = installed ? "✓ " : ""
            let item = NSMenuItem(
                title: String(format: "%@%@ (%.2f GB)", prefix, entry.title, sizeGB),
                action: #selector(handleDownloadModelItem(_:)),
                keyEquivalent: ""
            )
            item.target = self
            item.representedObject = entry.id
            item.isEnabled = !isDownloadingModel
            downloadSubmenu.addItem(item)
        }
        let downloadItem = NSMenuItem(title: "Download Model", action: nil, keyEquivalent: "")
        downloadItem.tag = -3
        downloadItem.submenu = downloadSubmenu
        modelPopup.menu?.addItem(downloadItem)

        for (title, tag) in [("Choose Models Folder…", -1), ("Refresh Models…", -2)] {
            let item = NSMenuItem(title: title, action: nil, keyEquivalent: "")
            item.tag = tag
            modelPopup.menu?.addItem(item)
        }

        if let selectedItem {
            modelPopup.select(selectedItem)
        } else if let first = modelPopup.itemArray.first(where: { $0.tag >= 0 }) {
            modelPopup.select(first)
        }
    }

    @objc private func handleDownloadModelItem(_ sender: NSMenuItem) {
        guard !isDownloadingModel,
              let id = sender.representedObject as? String,
              let entry = ModelCatalog.entry(named: id) else {
            reloadModelMenu()
            return
        }
        let targetDir = controller.config.modelsDir
            ?? ModelPaths.savedModelsDir
            ?? controller.config.weightsURL.deletingLastPathComponent()

        isDownloadingModel = true
        reloadModelMenu()
        statusLabel.stringValue = "Preparing download: \(entry.id)…"

        DispatchQueue.global(qos: .utility).async { [weak self] in
            do {
                let resultURL = try ModelDownloader.download(
                    entry,
                    to: targetDir,
                    convertToFP16: true
                ) { event in
                    DispatchQueue.main.async {
                        guard let self else { return }
                        switch event {
                        case .alreadyInstalled:
                            break
                        case .downloading(let e, let got, let total, let bps):
                            self.statusLabel.stringValue = ModelDownloader.progressLine(
                                prefix: "Downloading \(e.id):",
                                downloadedBytes: got, totalBytes: total, bytesPerSecond: bps, fractionDigits: 0
                            )
                        case .converting(let e, _, _):
                            self.statusLabel.stringValue = "Converting \(e.id) to FP16…"
                        case .finished:
                            break
                        }
                    }
                }
                DispatchQueue.main.async {
                    guard let self else { return }
                    self.isDownloadingModel = false
                    self.reloadModelMenu()
                    logLine("Model ready: \(resultURL.path)")
                    self.statusLabel.stringValue = "Ready: \(resultURL.lastPathComponent)"
                }
            } catch {
                DispatchQueue.main.async {
                    guard let self else { return }
                    self.isDownloadingModel = false
                    self.reloadModelMenu()
                    let msg = "Download failed (\(entry.id)): \(error)"
                    logLine(msg, error: true)
                    self.statusLabel.stringValue = msg
                }
            }
        }
    }

    @objc private func handleModelChanged() {
        guard let selected = modelPopup.selectedItem else { return }
        if selected.tag == -2 {
            reloadModelMenu()
            return
        }
        if selected.tag == -1 {
            let panel = NSOpenPanel()
            panel.canChooseDirectories = true
            panel.canChooseFiles = false
            panel.allowsMultipleSelection = false
            panel.prompt = "Use Folder"
            panel.message = "Select a directory containing .safetensors models"
            panel.directoryURL = controller.config.modelsDir
                ?? ModelPaths.savedModelsDir
                ?? controller.config.weightsURL.deletingLastPathComponent()
            if panel.runModal() == .OK, let folderURL = panel.url {
                ModelPaths.savedModelsDir = folderURL
                controller.setModelsDir(folderURL)
                reloadModelMenu()
                let msg = "Models folder: \(folderURL.path) (\(modelURLs.count) models)"
                logLine(msg)
                statusLabel.stringValue = msg
            } else {
                reloadModelMenu()
            }
            return
        }
        let idx = selected.tag
        guard modelURLs.indices.contains(idx) else {
            reloadModelMenu()
            return
        }
        switchModel(to: modelURLs[idx])
    }

    private func switchModel(to targetURL: URL, mode: DecodeMode? = nil) {
        let current = controller.config
        guard targetURL.standardizedFileURL != current.weightsURL.standardizedFileURL else { return }
        controller.switchModel(weightsURL: targetURL, mode: mode) { [weak self] result in
            let loaded = result.map { engine, loadSec in
                let report = engine.loadReport
                let summary = String(
                    format: "Loaded %d tensors (%d params) in %.2fs | Config: %@ | Compute: %@",
                    report.tensorCount, report.totalParams, loadSec, engine.summary, engine.acceleratorSummary
                )
                return (engine.name, engine.visualOnly, loadSec, summary)
            }
            DispatchQueue.main.async {
                guard let self else { return }
                switch loaded {
                case .success(let (name, visualOnly, loadSec, summary)):
                    if visualOnly != (current.mode == .vsr) {
                        self.previousModelURL = current.weightsURL.standardizedFileURL
                    }
                    self.refreshRecognizerControls()
                    logLine(summary)
                    self.window.title = "mwhisper live · \(name)"
                    self.statusLabel.stringValue = String(format: "Loaded %@ in %.2fs", name, loadSec)
                case .failure(let error):
                    self.modePopup.selectItem(withTitle: current.mode.rawValue)
                    let msg = "Model switch failed: \(error.localizedDescription)"
                    self.statusLabel.stringValue = msg
                    logLine(msg, error: true)
                }
                self.reloadModelMenu()
            }
        }
    }

    private func refreshRecognizerControls() {
        let config = controller.config
        let visualOnly = controller.engine.visualOnly
        modePopup.selectItem(withTitle: config.mode.rawValue)
        langPopup.selectItem(withTitle: config.language)
        previewView.updateModeLabel("\(config.mode.rawValue) · \(config.language)")
        levelBar.isHidden = visualOnly
        if visualOnly {
            micPopup.removeAllItems()
            micPopup.addItem(withTitle: "Off")
        } else {
            reloadMicMenu()
        }
        applyState(controller.state)
        updateAudioDecodeMetricsLabel()
    }

    @objc private func handleLangChanged() {
        let idx = langPopup.indexOfSelectedItem
        guard langOptions.indices.contains(idx) else { return }
        let lang = langOptions[idx]
        controller.setLanguage(lang)
        previewView.updateModeLabel("\(controller.config.mode.rawValue) · \(lang)")
        statusLabel.stringValue = "Language: \(lang)"
        logLine("Language switched: \(lang)")
    }

    @objc private func handleModeChanged() {
        guard let title = modePopup.titleOfSelectedItem, let mode = DecodeMode(rawValue: title) else { return }
        if (mode == .vsr) != controller.engine.visualOnly {
            reloadModelMenu()
            guard let url = ModelPaths.preferredWeights(for: mode, in: modelURLs, previous: previousModelURL) else {
                modePopup.selectItem(withTitle: controller.config.mode.rawValue)
                let model = mode == .vsr ? "USR 2.0" : "Flamingo"
                statusLabel.stringValue = "Install \(model) from Model → Download Model."
                return
            }
            switchModel(to: url, mode: mode)
            return
        }
        controller.setMode(mode)
        previewView.updateModeLabel("\(mode.rawValue) · \(controller.config.language)")
        statusLabel.stringValue = "Mode: \(mode.rawValue)"
        logLine("Mode switched: \(mode.rawValue)")
    }

    private func makeSelectorLabel(_ text: String) -> NSTextField {
        let label = NSTextField(labelWithString: text)
        label.font = NSFont.systemFont(ofSize: 11, weight: .medium)
        label.textColor = .secondaryLabelColor
        label.translatesAutoresizingMaskIntoConstraints = false
        return label
    }

    private func reloadCameraMenu() {
        cameraDevices = controller.listVideoDevices()
        cameraPopup.removeAllItems()
        cameraPopup.addItems(withTitles: cameraDevices.map(\.name))
        cameraPopup.addItem(withTitle: "Refresh Cameras…")
        if !cameraDevices.isEmpty {
            cameraPopup.selectItem(at: cameraDevices.firstIndex { $0.id == controller.selectedCameraID } ?? 0)
        }
    }

    @objc private func handleCameraChanged() {
        let idx = cameraPopup.indexOfSelectedItem
        if idx >= cameraDevices.count {
            reloadCameraMenu()
            return
        }
        let chosen = cameraDevices[idx]
        guard chosen.id != controller.selectedCameraID else { return }
        previewView.clearFrame()
        videoMetricsLabel.stringValue = "Video: switching to \(chosen.name)…"
        controller.switchVideoDevice(chosen) { [weak self] result in
            DispatchQueue.main.async {
                guard let self else { return }
                switch result {
                case .success(let name):
                    logLine("Camera switched: \(name)")
                    self.statusLabel.stringValue = "Camera: \(name)"
                case .failure(let error):
                    let msg = "Camera switch failed: \(error.localizedDescription)"
                    logLine(msg, error: true)
                    self.statusLabel.stringValue = msg
                }
                self.reloadCameraMenu()
            }
        }
    }

    private func reloadMicMenu() {
        micDevices = LiveAudioCapture.listInputDevices()
        micPopup.removeAllItems()
        micPopup.addItems(withTitles: micDevices.map { "\($0.name) (\($0.channels)ch)" })
        micPopup.addItem(withTitle: "Refresh Mics…")
        if !micDevices.isEmpty {
            micPopup.selectItem(at: micDevices.firstIndex { $0.id == controller.audioCapture.selectedDeviceID } ?? 0)
        }
    }

    @objc private func handleMicChanged() {
        guard !controller.engine.visualOnly else { return }
        let idx = micPopup.indexOfSelectedItem
        if idx >= micDevices.count {
            reloadMicMenu()
            return
        }
        let chosen = micDevices[idx]
        do {
            try controller.audioCapture.selectInputDevice(id: chosen.id)
            statusLabel.stringValue = "Mic: \(chosen.name)"
            logLine("Audio switched: \(controller.audioCapture.inputDescription)")
            updateAudioDecodeMetricsLabel()
        } catch {
            statusLabel.stringValue = "Mic switch failed: \(error)"
            logLine("Mic switch failed: \(error)", error: true)
            reloadMicMenu()
        }
    }

    private func updateVideoMetricsLabel(frame: LiveVideoFrame) {
        let src = frame.warpModeLabel.map { "D435i (\($0))" } ?? (controller.selectedCameraName ?? "Camera")
        let fpsStr = frame.videoFPS.map { String(format: "%.1f fps", $0) } ?? "—"
        let poseStr: String
        if let yaw = frame.yawDeg, let pitch = frame.pitchDeg {
            let tag = (frame.poseOk != false) ? "pose OK" : "off-axis"
            let depthStr = frame.noseDepthM.flatMap { $0 > 0.01 ? String(format: " · %.0f cm", $0 * 100.0) : nil } ?? ""
            poseStr = String(format: "%@ (yaw %+.0f° pitch %+.0f°%@)", tag, yaw, pitch, depthStr)
        } else {
            switch frame.crop.status {
            case .tracked: poseStr = "mouth tracked"
            case .fallback(let m): poseStr = "fallback (\(m))"
            case .lost: poseStr = "no face"
            }
        }
        videoMetricsLabel.stringValue = "Video: \(src) · \(fpsStr) · \(poseStr) · rec \(frame.recordedFrameCount)f"
    }

    private func updateAudioDecodeMetricsLabel() {
        if controller.engine.visualOnly {
            audioDecodeMetricsLabel.stringValue = "Mic off · VSR  |  Last: \(lastDecodeSummary)"
            return
        }
        let micName = controller.audioCapture.selectedDeviceName
        let dbStr = lastMicDb <= -90 ? "silent" : String(format: "%.0f dB", lastMicDb)
        audioDecodeMetricsLabel.stringValue = "Mic: \(micName) (\(dbStr))  |  Last: \(lastDecodeSummary)"
    }

    private func startResourceMonitor() {
        resourceTimer.schedule(deadline: .now(), repeating: .seconds(1), leeway: .milliseconds(100))
        resourceTimer.setEventHandler { @Sendable [weak self] in
            let sample = LiveResources()
            DispatchQueue.main.async {
                guard let self, !self.shuttingDown else { return }
                self.resourcesLabel.stringValue = sample.summary(
                    since: self.previousResources, trackerMs: self.controller.takeTrackerMeanMilliseconds()
                )
                self.previousResources = sample
            }
        }
        resourceTimer.resume()
    }

    private func bindCallbacks() {
        controller.onVideoFrame = { [weak self] frame in
            DispatchQueue.main.async {
                guard let self else { return }
                self.previewView.update(frame: frame, state: self.controller.state)
                self.updateVideoMetricsLabel(frame: frame)
            }
        }
        controller.onAudioStats = { [weak self] level, rmsDb in
            DispatchQueue.main.async {
                guard let self else { return }
                self.levelBar.level = level
                self.lastMicDb = rmsDb
                self.updateAudioDecodeMetricsLabel()
            }
        }
        controller.onStateChange = { [weak self] state in
            DispatchQueue.main.async {
                self?.applyState(state)
            }
        }
        controller.onStatusMessage = { [weak self] msg in
            logLine(msg, error: true)
            DispatchQueue.main.async {
                self?.statusLabel.stringValue = msg
            }
        }
        controller.onPartialResult = { [weak self] result in
            DispatchQueue.main.async {
                guard let self else { return }
                guard case .recording = self.controller.state else { return }
                self.liveCaptionLabel.isHidden = false
                self.liveCaptionLabel.stringValue = String(
                    format: "LIVE (%.1fs, %df, %.2fs): %@",
                    result.durationSec, result.videoFrames, result.totalTimeSec, result.text
                )
            }
        }
        controller.onUtteranceDiagnostics = { [weak self] result, audio, sync in
            DispatchQueue.main.async {
                guard let self else { return }
                self.utteranceIndex += 1
                let peakMB = Double(result.peakMemoryBytes) / (1024.0 * 1024.0)
                let summary = result.summary(index: self.utteranceIndex, audio: audio, sync: sync)
                logLine(summary)
                self.liveCaptionLabel.isHidden = true
                self.liveCaptionLabel.stringValue = ""
                self.lastDecodeSummary = String(
                    format: "%.2fs [%@] · %df (held %d) · enc %.2fs · dec %.2fs · RTF %.2f · %.0f MB",
                    result.durationSec, result.effectiveMode.rawValue, result.videoFrames, sync.heldFrameCount,
                    result.encodeTimeSec, result.decodeTimeSec, result.rtf, peakMB
                )
                self.updateAudioDecodeMetricsLabel()
                self.appendTranscript(summary + "\n")
            }
        }
    }

    private func applyState(_ state: LiveSessionState) {
        previewView.updateState(state)
        var isIdle = false
        if case .idle = state { isIdle = true }
        modelPopup.isEnabled = isIdle
        cameraPopup.isEnabled = isIdle
        micPopup.isEnabled = isIdle && !controller.engine.visualOnly
        modePopup.isEnabled = isIdle
        langPopup.isEnabled = micPopup.isEnabled
        switch state {
        case .idle:
            statusLabel.stringValue = "Ready — press Space or Enter to record"
            recordButton.title = "Start Recording"
            recordButton.isEnabled = true
            liveCaptionLabel.isHidden = true
        case .recording:
            statusLabel.stringValue = "Recording — press Space or Enter to stop"
            recordButton.title = "Stop & Decode"
            recordButton.isEnabled = true
            liveCaptionLabel.isHidden = false
            liveCaptionLabel.stringValue = controller.engine.visualOnly ? "LIVE: reading lips…" : "LIVE: listening…"
        case .decoding:
            statusLabel.stringValue = "Decoding…"
            recordButton.title = "Decoding…"
            recordButton.isEnabled = false
        case .loading(let name):
            statusLabel.stringValue = "Loading \(name)…"
            recordButton.title = "Loading…"
            recordButton.isEnabled = false
            liveCaptionLabel.isHidden = true
        }
    }

    private func appendTranscript(_ text: String) {
        let attrs: [NSAttributedString.Key: Any] = [
            .font: NSFont.monospacedSystemFont(ofSize: 12, weight: .regular),
            .foregroundColor: NSColor.textColor,
        ]
        transcriptTextView.textStorage?.append(NSAttributedString(string: text, attributes: attrs))
        transcriptTextView.scrollToEndOfDocument(nil)
    }

    private func installKeyboardMonitor() {
        keyMonitor = NSEvent.addLocalMonitorForEvents(matching: .keyDown) { [weak self] event in
            guard let self else { return event }
            let mods = event.modifierFlags.intersection([.command, .control, .option])
            guard mods.isEmpty else { return event }
            // Space (49), Return (36), Numpad Enter (76)
            guard [49, 36, 76].contains(event.keyCode) else { return event }
            if !event.isARepeat {
                self.controller.toggleRecording()
            }
            return nil
        }
    }

    @objc private func handleToggleButton() {
        controller.toggleRecording()
    }

    private func shutdownCapture() {
        guard !shuttingDown else { return }
        shuttingDown = true
        resourceTimer.cancel()
        if let keyMonitor {
            NSEvent.removeMonitor(keyMonitor)
            self.keyMonitor = nil
        }
        controller.stopCapture()
    }

    func windowWillClose(_ notification: Notification) {
        shutdownCapture()
        NSApp.terminate(nil)
    }

    func applicationWillTerminate(_ notification: Notification) {
        shutdownCapture()
    }
}

@MainActor
enum LiveWindowApp {
    static func run(controller: LiveSessionController) {
        let app = NSApplication.shared
        app.setActivationPolicy(.regular)

        let mainMenu = NSMenu()
        let appMenuItem = NSMenuItem()
        mainMenu.addItem(appMenuItem)
        let appMenu = NSMenu()
        appMenu.addItem(
            withTitle: "Quit mwhisper",
            action: #selector(NSApplication.terminate(_:)),
            keyEquivalent: "q"
        )
        appMenuItem.submenu = appMenu
        app.mainMenu = mainMenu

        let delegate = LiveAppDelegate(controller: controller)
        app.delegate = delegate
        withExtendedLifetime(delegate) {
            app.run()
        }
    }
}
