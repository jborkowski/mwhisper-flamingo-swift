import AppKit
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

            if let roi = frame.crop.roi, frame.crop.frameWidth > 0, frame.crop.frameHeight > 0 {
                let sx = drawRect.width / CGFloat(frame.crop.frameWidth)
                let sy = drawRect.height / CGFloat(frame.crop.frameHeight)
                let corners = roi.corners()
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
                case .tracked:
                    NSColor.systemGreen.setStroke()
                case .fallback:
                    NSColor.systemOrange.setStroke()
                    let pattern: [CGFloat] = [6, 4]
                    path.setLineDash(pattern, count: 2, phase: 0)
                case .lost:
                    NSColor.systemRed.setStroke()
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
        case .tracked: borderColor = .systemGreen
        case .fallback: borderColor = .systemOrange
        case .lost, .none: borderColor = NSColor(calibratedWhite: 0.55, alpha: 1.0)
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
        switch currentFrame?.crop.status {
        case .tracked:
            trackingText = "Mouth: tracked"
            trackingColor = .systemGreen
        case .fallback(let missed):
            trackingText = "Mouth: fallback (\(missed))"
            trackingColor = .systemOrange
        case .lost:
            trackingText = "Mouth: lost"
            trackingColor = .systemRed
        case .none:
            trackingText = "Mouth: waiting"
            trackingColor = NSColor(calibratedWhite: 0.75, alpha: 1.0)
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
    private var statusLabel: NSTextField!
    private var recordButton: NSButton!
    private var levelBar: LevelBarView!
    private var transcriptTextView: NSTextView!
    private var keyMonitor: Any?
    private var utteranceIndex = 0
    private var shuttingDown = false

    init(controller: LiveSessionController) {
        self.controller = controller
        super.init()
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        let modeLabel = "\(controller.config.mode.rawValue) · \(controller.config.language)"
        previewView = CameraPreviewView(modeLabel: modeLabel)
        previewView.translatesAutoresizingMaskIntoConstraints = false

        statusLabel = NSTextField(labelWithString: "Ready — press Space or Enter to record")
        statusLabel.font = NSFont.systemFont(ofSize: 13, weight: .medium)
        statusLabel.lineBreakMode = .byTruncatingTail
        statusLabel.translatesAutoresizingMaskIntoConstraints = false

        levelBar = LevelBarView()
        levelBar.translatesAutoresizingMaskIntoConstraints = false

        recordButton = NSButton(title: "Start Recording", target: self, action: #selector(handleToggleButton))
        recordButton.bezelStyle = .rounded
        recordButton.translatesAutoresizingMaskIntoConstraints = false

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
        controlsRow.spacing = 12
        controlsRow.translatesAutoresizingMaskIntoConstraints = false

        let contentView = NSView()
        contentView.addSubview(previewView)
        contentView.addSubview(controlsRow)
        contentView.addSubview(scrollView)

        NSLayoutConstraint.activate([
            previewView.topAnchor.constraint(equalTo: contentView.topAnchor),
            previewView.leadingAnchor.constraint(equalTo: contentView.leadingAnchor),
            previewView.trailingAnchor.constraint(equalTo: contentView.trailingAnchor),
            previewView.heightAnchor.constraint(greaterThanOrEqualToConstant: 360),

            controlsRow.topAnchor.constraint(equalTo: previewView.bottomAnchor, constant: 10),
            controlsRow.leadingAnchor.constraint(equalTo: contentView.leadingAnchor, constant: 14),
            controlsRow.trailingAnchor.constraint(equalTo: contentView.trailingAnchor, constant: -14),

            levelBar.widthAnchor.constraint(equalToConstant: 120),
            levelBar.heightAnchor.constraint(equalToConstant: 10),

            scrollView.topAnchor.constraint(equalTo: controlsRow.bottomAnchor, constant: 10),
            scrollView.leadingAnchor.constraint(equalTo: contentView.leadingAnchor, constant: 14),
            scrollView.trailingAnchor.constraint(equalTo: contentView.trailingAnchor, constant: -14),
            scrollView.bottomAnchor.constraint(equalTo: contentView.bottomAnchor, constant: -14),
            scrollView.heightAnchor.constraint(equalToConstant: 140),
        ])

        window = NSWindow(
            contentRect: NSRect(x: 0, y: 0, width: 880, height: 660),
            styleMask: [.titled, .closable, .miniaturizable, .resizable],
            backing: .buffered,
            defer: false
        )
        window.title = "mwhisper live"
        window.minSize = NSSize(width: 640, height: 580)
        window.contentView = contentView
        window.delegate = self
        window.center()

        bindCallbacks()
        installKeyboardMonitor()
        window.makeKeyAndOrderFront(nil)
        window.orderFrontRegardless()
        NSApp.activate(ignoringOtherApps: true)
        print("Window ready — press Space or Enter to record (Cmd+Q or close window to quit).")
        fflush(stdout)
    }

    private func bindCallbacks() {
        controller.onVideoFrame = { [weak self] frame in
            DispatchQueue.main.async {
                guard let self else { return }
                self.previewView.update(frame: frame, state: self.controller.state)
            }
        }
        controller.onAudioLevel = { [weak self] level in
            DispatchQueue.main.async {
                self?.levelBar.level = level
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
        controller.onDecodeResult = { [weak self] result in
            guard let self else { return }
            self.utteranceIndex += 1
            let idx = self.utteranceIndex
            let summary = String(
                format: "[#%d] (%@/%@, %.2fs audio, %d vid frames, %.2fs total, RTF %.2f)\n%@\n",
                idx, result.effectiveMode.rawValue, result.language,
                result.audioDurationSec, result.videoFrames,
                result.totalTimeSec, result.rtf, result.text
            )
            print(summary, terminator: "")
            fflush(stdout)
            DispatchQueue.main.async {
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
        case .recording:
            statusLabel.stringValue = "Recording — press Space or Enter to stop"
            recordButton.title = "Stop & Decode"
            recordButton.isEnabled = true
        case .decoding:
            statusLabel.stringValue = "Decoding…"
            recordButton.title = "Decoding…"
            recordButton.isEnabled = false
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
