import AppKit
import CoreAudio
import CoreGraphics
import Foundation
import MWhisperFlamingo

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
                case .fallback:
                    NSColor.systemOrange.setStroke()
                    let pattern: [CGFloat] = [6, 4]
                    path.setLineDash(pattern, count: 2, phase: 0)
                case .lost:
                    NSColor.systemRed.setStroke()
                default:
                    NSColor.systemOrange.setStroke()
                    let pattern: [CGFloat] = [6, 4]
                    path.setLineDash(pattern, count: 2, phase: 0)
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
        case .fallback: borderColor = .systemOrange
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
            case .fallback:
                trackingColor = .systemOrange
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
        let bg = NSBezierPath(roundedRect: bounds, xRadius: 3, yRadius: 3)
        NSColor(calibratedWhite: 0.22, alpha: 1.0).setFill()
        bg.fill()

        let clamped = max(0, min(1, CGFloat(level)))
        if clamped > 0 {
            let fillRect = NSRect(x: 0, y: 0, width: bounds.width * clamped, height: bounds.height)
            let fill = NSBezierPath(roundedRect: fillRect, xRadius: 3, yRadius: 3)
            (clamped > 0.8 ? NSColor.systemOrange : NSColor.systemGreen).setFill()
            fill.fill()
        }
    }
}

private final class LiveAppDelegate: NSObject, NSApplicationDelegate, NSWindowDelegate {
    private let controller: LiveSessionController
    private var window: NSWindow!
    private var previewView: CameraPreviewView!
    private var videoMetricsLabel: NSTextField!
    private var audioDecodeMetricsLabel: NSTextField!
    private var liveCaptionLabel: NSTextField!
    private var statusLabel: NSTextField!
    private var modelPopup: NSPopUpButton!
    private var modelURLs: [URL] = []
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

        videoMetricsLabel = NSTextField(labelWithString: "Video: waiting for frames…")
        videoMetricsLabel.font = NSFont.monospacedSystemFont(ofSize: 11, weight: .medium)
        videoMetricsLabel.textColor = .secondaryLabelColor
        videoMetricsLabel.lineBreakMode = .byTruncatingTail

        audioDecodeMetricsLabel = NSTextField(labelWithString: "Mic: —  |  Last: —")
        audioDecodeMetricsLabel.font = NSFont.monospacedSystemFont(ofSize: 11, weight: .medium)
        audioDecodeMetricsLabel.textColor = .secondaryLabelColor
        audioDecodeMetricsLabel.lineBreakMode = .byTruncatingTail

        let metricsStack = NSStackView(views: [videoMetricsLabel, audioDecodeMetricsLabel])
        metricsStack.orientation = .vertical
        metricsStack.alignment = .leading
        metricsStack.spacing = 2
        metricsStack.translatesAutoresizingMaskIntoConstraints = false

        let metricsBox = NSView()
        metricsBox.wantsLayer = true
        metricsBox.layer?.backgroundColor = NSColor(calibratedWhite: 0.14, alpha: 1.0).cgColor
        metricsBox.layer?.cornerRadius = 6
        metricsBox.translatesAutoresizingMaskIntoConstraints = false
        metricsBox.addSubview(metricsStack)

        modelPopup = NSPopUpButton(frame: .zero, pullsDown: false)
        modelPopup.controlSize = .small
        modelPopup.font = NSFont.systemFont(ofSize: 11)
        modelPopup.target = self
        modelPopup.action = #selector(handleModelChanged)
        modelPopup.translatesAutoresizingMaskIntoConstraints = false
        reloadModelMenu()

        langPopup = NSPopUpButton(frame: .zero, pullsDown: false)
        langPopup.controlSize = .small
        langPopup.font = NSFont.systemFont(ofSize: 11)
        langPopup.target = self
        langPopup.action = #selector(handleLangChanged)
        langPopup.translatesAutoresizingMaskIntoConstraints = false
        var langs = ["en", "pl", "de", "es", "fr", "it", "pt", "ru", "ar", "el"]
        let initialLang = controller.config.language.lowercased()
        if !langs.contains(initialLang) {
            langs.insert(initialLang, at: 0)
        }
        langOptions = langs
        for lang in langOptions {
            langPopup.addItem(withTitle: lang)
        }
        if let langIdx = langOptions.firstIndex(of: initialLang) {
            langPopup.selectItem(at: langIdx)
        }

        modePopup = NSPopUpButton(frame: .zero, pullsDown: false)
        modePopup.controlSize = .small
        modePopup.font = NSFont.systemFont(ofSize: 11)
        modePopup.target = self
        modePopup.action = #selector(handleModeChanged)
        modePopup.translatesAutoresizingMaskIntoConstraints = false
        modePopup.addItem(withTitle: "avsr")
        modePopup.addItem(withTitle: "asr")
        modePopup.selectItem(at: controller.config.mode == .avsr ? 0 : 1)

        cameraPopup = NSPopUpButton(frame: .zero, pullsDown: false)
        cameraPopup.controlSize = .small
        cameraPopup.font = NSFont.systemFont(ofSize: 11)
        cameraPopup.target = self
        cameraPopup.action = #selector(handleCameraChanged)
        cameraPopup.translatesAutoresizingMaskIntoConstraints = false
        reloadCameraMenu()

        micPopup = NSPopUpButton(frame: .zero, pullsDown: false)
        micPopup.controlSize = .small
        micPopup.font = NSFont.systemFont(ofSize: 11)
        micPopup.target = self
        micPopup.action = #selector(handleMicChanged)
        micPopup.translatesAutoresizingMaskIntoConstraints = false
        reloadMicMenu()

        let modelRow = NSStackView(views: [makeSelectorLabel("Model:"), modelPopup, langPopup, modePopup])
        modelRow.orientation = .horizontal
        modelRow.alignment = .centerY
        modelRow.spacing = 8
        modelRow.translatesAutoresizingMaskIntoConstraints = false

        let devicesRow = NSStackView(views: [makeSelectorLabel("Cam:"), cameraPopup, makeSelectorLabel("Mic:"), micPopup])
        devicesRow.orientation = .horizontal
        devicesRow.alignment = .centerY
        devicesRow.spacing = 8
        devicesRow.translatesAutoresizingMaskIntoConstraints = false

        let selectorsStack = NSStackView(views: [modelRow, devicesRow])
        selectorsStack.orientation = .vertical
        selectorsStack.alignment = .leading
        selectorsStack.spacing = 6
        selectorsStack.translatesAutoresizingMaskIntoConstraints = false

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

        let controlsRow = NSStackView(views: [statusLabel, levelBar, recordButton])
        controlsRow.orientation = .horizontal
        controlsRow.alignment = .centerY
        controlsRow.spacing = 10
        controlsRow.translatesAutoresizingMaskIntoConstraints = false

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
        window.title = "mwhisper live · \(controller.engine.model.config.presetName)"
        window.minSize = NSSize(width: 680, height: 660)
        window.contentView = contentView
        window.delegate = self
        window.center()

        bindCallbacks()
        updateAudioDecodeMetricsLabel()
        installKeyboardMonitor()
        window.makeKeyAndOrderFront(nil)
        window.orderFrontRegardless()
        NSApp.activate(ignoringOtherApps: true)
        print("Window ready — press Space or Enter to record (Cmd+Q or close window to quit).")
        fflush(stdout)
    }

    private func reloadModelMenu() {
        let currentURL = controller.config.weightsURL.standardizedFileURL
        let urls = ModelPaths.discoverSafetensors(
            explicitDir: controller.config.modelsDir,
            weightsURL: currentURL
        )

        var stemCounts: [String: Int] = [:]
        for url in urls {
            let stem = url.deletingPathExtension().lastPathComponent
            stemCounts[stem, default: 0] += 1
        }

        modelURLs = urls
        modelPopup.removeAllItems()
        var selectedItem: NSMenuItem?
        for (idx, url) in urls.enumerated() {
            let stem = url.deletingPathExtension().lastPathComponent
            let title: String
            if (stemCounts[stem] ?? 0) > 1 {
                title = "\(stem) (\(url.deletingLastPathComponent().lastPathComponent))"
            } else {
                title = stem
            }
            let item = NSMenuItem(title: title, action: nil, keyEquivalent: "")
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

        let chooseItem = NSMenuItem(title: "Choose Models Folder…", action: nil, keyEquivalent: "")
        chooseItem.tag = -1
        modelPopup.menu?.addItem(chooseItem)
        let refreshItem = NSMenuItem(title: "Refresh Models…", action: nil, keyEquivalent: "")
        refreshItem.tag = -2
        modelPopup.menu?.addItem(refreshItem)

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
                            let gotMB = Double(got) / (1024.0 * 1024.0)
                            let totalMB = total > 0 ? Double(total) / (1024.0 * 1024.0) : 0
                            let pct = total > 0 ? (Double(got) * 100.0 / Double(total)) : 0
                            let speedMBs = bps / (1024.0 * 1024.0)
                            self.statusLabel.stringValue = total > 0
                                ? String(format: "Downloading %@: %.0f / %.0f MB (%.1f%%) · %.1f MB/s", e.id, gotMB, totalMB, pct, speedMBs)
                                : String(format: "Downloading %@: %.0f MB · %.1f MB/s", e.id, gotMB, speedMBs)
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
                    print("Model ready: \(resultURL.path)")
                    fflush(stdout)
                    self.statusLabel.stringValue = "Ready: \(resultURL.lastPathComponent)"
                }
            } catch {
                DispatchQueue.main.async {
                    guard let self else { return }
                    self.isDownloadingModel = false
                    self.reloadModelMenu()
                    let msg = "Download failed (\(entry.id)): \(error)"
                    fputs("\(msg)\n", stderr)
                    fflush(stderr)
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
            let response = panel.runModal()
            if response == .OK, let folderURL = panel.url {
                ModelPaths.savedModelsDir = folderURL
                controller.setModelsDir(folderURL)
                reloadModelMenu()
                print("Models folder: \(folderURL.path) (\(modelURLs.count) models)")
                fflush(stdout)
                statusLabel.stringValue = "Models folder: \(folderURL.path) (\(modelURLs.count) models)"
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
        let targetURL = modelURLs[idx]
        if targetURL.standardizedFileURL == controller.config.weightsURL.standardizedFileURL {
            return
        }
        controller.switchModel(weightsURL: targetURL) { [weak self] result in
            DispatchQueue.main.async {
                guard let self else { return }
                switch result {
                case .success(let payload):
                    let r = payload.engine.loadReport
                    let cfg = payload.engine.model.config
                    print(String(
                        format: "Loaded %d tensors (%d params) in %.2fs | Config: %@",
                        r.tensorCount, r.totalParams, payload.loadSec, cfg.summary
                    ))
                    fflush(stdout)
                    self.window.title = "mwhisper live · \(cfg.presetName)"
                    self.statusLabel.stringValue = String(format: "Loaded %@ in %.2fs", cfg.presetName, payload.loadSec)
                    self.reloadModelMenu()
                case .failure(let error):
                    self.statusLabel.stringValue = "Model switch failed: \(error.localizedDescription)"
                    fputs("Model switch failed: \(error.localizedDescription)\n", stderr)
                    fflush(stderr)
                    self.reloadModelMenu()
                }
            }
        }
    }

    @objc private func handleLangChanged() {
        let idx = langPopup.indexOfSelectedItem
        guard langOptions.indices.contains(idx) else { return }
        let lang = langOptions[idx]
        controller.setLanguage(lang)
        let mode = controller.config.mode.rawValue
        previewView.updateModeLabel("\(mode) · \(lang)")
        statusLabel.stringValue = "Language: \(lang)"
        print("Language switched: \(lang)")
        fflush(stdout)
    }

    @objc private func handleModeChanged() {
        let mode: DecodeMode = (modePopup.indexOfSelectedItem == 0) ? .avsr : .asr
        controller.setMode(mode)
        let lang = controller.config.language
        previewView.updateModeLabel("\(mode.rawValue) · \(lang)")
        statusLabel.stringValue = "Mode: \(mode.rawValue)"
        print("Mode switched: \(mode.rawValue)")
        fflush(stdout)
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
        var selectedIdx = 0
        let activeID = controller.selectedCameraID
        for (idx, dev) in cameraDevices.enumerated() {
            cameraPopup.addItem(withTitle: dev.name)
            if dev.id == activeID {
                selectedIdx = idx
            }
        }
        cameraPopup.addItem(withTitle: "Refresh Cameras…")
        if !cameraDevices.isEmpty {
            cameraPopup.selectItem(at: selectedIdx)
        }
    }

    @objc private func handleCameraChanged() {
        let idx = cameraPopup.indexOfSelectedItem
        if idx >= cameraDevices.count {
            reloadCameraMenu()
            return
        }
        let chosen = cameraDevices[idx]
        if chosen.id == controller.selectedCameraID {
            return
        }
        previewView.clearFrame()
        videoMetricsLabel.stringValue = "Video: switching to \(chosen.name)…"
        controller.switchVideoDevice(chosen) { [weak self] result in
            DispatchQueue.main.async {
                guard let self else { return }
                switch result {
                case .success(let name):
                    print("Camera switched: \(name)")
                    fflush(stdout)
                    self.statusLabel.stringValue = "Camera: \(name)"
                    self.reloadCameraMenu()
                case .failure(let error):
                    let msg = "Camera switch failed: \(error.localizedDescription)"
                    fputs("\(msg)\n", stderr)
                    fflush(stderr)
                    self.statusLabel.stringValue = msg
                    self.reloadCameraMenu()
                }
            }
        }
    }

    private func reloadMicMenu() {
        micDevices = LiveAudioCapture.listInputDevices()
        micPopup.removeAllItems()
        var selectedIdx = 0
        for (idx, dev) in micDevices.enumerated() {
            let suffix = dev.channels == 1 ? "1ch" : "\(dev.channels)ch"
            micPopup.addItem(withTitle: "\(dev.name) (\(suffix))")
            if dev.id == controller.audioCapture.selectedDeviceID {
                selectedIdx = idx
            }
        }
        micPopup.addItem(withTitle: "Refresh Mics…")
        if !micDevices.isEmpty {
            micPopup.selectItem(at: selectedIdx)
        }
    }

    @objc private func handleMicChanged() {
        let idx = micPopup.indexOfSelectedItem
        if idx >= micDevices.count {
            reloadMicMenu()
            return
        }
        let chosen = micDevices[idx]
        do {
            try controller.audioCapture.selectInputDevice(id: chosen.id)
            statusLabel.stringValue = "Mic: \(chosen.name)"
            print("Audio switched: \(controller.audioCapture.inputDescription)")
            fflush(stdout)
            updateAudioDecodeMetricsLabel()
        } catch {
            statusLabel.stringValue = "Mic switch failed: \(error)"
            fputs("Mic switch failed: \(error)\n", stderr)
            fflush(stderr)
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
        let micName = controller.audioCapture.selectedDeviceName
        let dbStr = lastMicDb <= -90 ? "silent" : String(format: "%.0f dB", lastMicDb)
        audioDecodeMetricsLabel.stringValue = "Mic: \(micName) (\(dbStr))  |  Last: \(lastDecodeSummary)"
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
            fputs("\(msg)\n", stderr)
            fflush(stderr)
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
                    result.audioDurationSec, result.videoFrames, result.totalTimeSec, result.text
                )
            }
        }
        controller.onUtteranceResult = { [weak self] result, rmsDb in
            guard let self else { return }
            self.utteranceIndex += 1
            let idx = self.utteranceIndex
            let peakMB = Double(result.peakMemoryBytes) / (1024.0 * 1024.0)
            let dbStr = rmsDb <= -90 ? "silent" : String(format: "%.0f dB", rmsDb)
            let summary = String(
                format: "[#%d] (%@/%@, %.2fs audio [%@], %df vid, enc %.2fs + dec %.2fs = %.2fs, RTF %.2f, %.0f MB Metal)\n%@\n",
                idx, result.effectiveMode.rawValue, result.language,
                result.audioDurationSec, dbStr, result.videoFrames,
                result.encodeTimeSec, result.decodeTimeSec, result.totalTimeSec,
                result.rtf, peakMB, result.text
            )
            print(summary, terminator: "")
            fflush(stdout)
            DispatchQueue.main.async {
                self.liveCaptionLabel.isHidden = true
                self.liveCaptionLabel.stringValue = ""
                self.lastDecodeSummary = String(
                    format: "%.2fs [%@] · %df · enc %.2fs · dec %.2fs · RTF %.2f · %.0f MB",
                    result.audioDurationSec, dbStr, result.videoFrames,
                    result.encodeTimeSec, result.decodeTimeSec, result.rtf, peakMB
                )
                self.updateAudioDecodeMetricsLabel()
                self.appendTranscript(summary + "\n")
            }
        }
    }

    private func applyState(_ state: LiveSessionState) {
        previewView.updateState(state)
        switch state {
        case .idle:
            statusLabel.stringValue = "Ready — press Space or Enter to record"
            recordButton.title = "Start Recording"
            recordButton.isEnabled = true
            modelPopup.isEnabled = true
            cameraPopup.isEnabled = true
            liveCaptionLabel.isHidden = true
        case .recording:
            statusLabel.stringValue = "Recording — press Space or Enter to stop"
            recordButton.title = "Stop & Decode"
            recordButton.isEnabled = true
            modelPopup.isEnabled = false
            cameraPopup.isEnabled = false
            liveCaptionLabel.isHidden = false
            liveCaptionLabel.stringValue = "LIVE: listening…"
        case .decoding:
            statusLabel.stringValue = "Decoding…"
            recordButton.title = "Decoding…"
            recordButton.isEnabled = false
            modelPopup.isEnabled = false
            cameraPopup.isEnabled = false
        case .loading(let name):
            statusLabel.stringValue = "Loading \(name)…"
            recordButton.title = "Loading…"
            recordButton.isEnabled = false
            modelPopup.isEnabled = false
            cameraPopup.isEnabled = false
            liveCaptionLabel.isHidden = true
        }
    }

    private func appendTranscript(_ text: String) {
        let storage = transcriptTextView.textStorage
        let attrs: [NSAttributedString.Key: Any] = [
            .font: NSFont.monospacedSystemFont(ofSize: 12, weight: .regular),
            .foregroundColor: NSColor.textColor,
        ]
        storage?.append(NSAttributedString(string: text, attributes: attrs))
        transcriptTextView.scrollToEndOfDocument(nil)
    }

    private func installKeyboardMonitor() {
        keyMonitor = NSEvent.addLocalMonitorForEvents(matching: .keyDown) { [weak self] event in
            guard let self else { return event }
            let mods = event.modifierFlags.intersection([.command, .control, .option])
            guard mods.isEmpty else { return event }
            // Space (49), Return (36), Numpad Enter (76)
            if event.keyCode == 49 || event.keyCode == 36 || event.keyCode == 76 {
                if !event.isARepeat {
                    self.controller.toggleRecording()
                }
                return nil
            }
            return event
        }
    }

    @objc private func handleToggleButton() {
        controller.toggleRecording()
    }

    private func shutdownCapture() {
        guard !shuttingDown else { return }
        shuttingDown = true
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

enum LiveWindowApp {
    private static var activeDelegate: LiveAppDelegate?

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
        activeDelegate = delegate
        app.delegate = delegate
        withExtendedLifetime(delegate) {
            app.run()
        }
    }
}
