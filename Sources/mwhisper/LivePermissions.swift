import AppKit
import AVFoundation
import Foundation

private final class PermissionsHelperDelegate: NSObject, NSApplicationDelegate {
    private let flags: Set<String>

    init(flags: Set<String>) {
        self.flags = flags
        super.init()
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.activate(ignoringOtherApps: true)
        requestAccess(for: .video) { [weak self] in
            self?.requestAccess(for: .audio) { [weak self] in
                self?.finish()
            }
        }
    }

    private func requestAccess(for mediaType: AVMediaType, completion: @escaping () -> Void) {
        let status = AVCaptureDevice.authorizationStatus(for: mediaType)
        guard status == .notDetermined else {
            completion()
            return
        }
        AVCaptureDevice.requestAccess(for: mediaType) { _ in
            DispatchQueue.main.async {
                completion()
            }
        }
    }

    private func finish() {
        let cam = AVCaptureDevice.authorizationStatus(for: .video)
        let mic = AVCaptureDevice.authorizationStatus(for: .audio)
        let bundleName = (Bundle.main.object(forInfoDictionaryKey: "CFBundleDisplayName") as? String)
            ?? (Bundle.main.object(forInfoDictionaryKey: "CFBundleName") as? String)
            ?? ProcessInfo.processInfo.processName
        let bundleID = Bundle.main.bundleIdentifier ?? "unbundled"

        print("App: \(bundleName) (\(bundleID))")
        print("Camera: \(LivePermissions.statusName(cam))")
        print("Microphone: \(LivePermissions.statusName(mic))")
        fflush(stdout)

        if flags.contains("always-open-settings") {
            LivePermissions.openPrivacySettings(for: .video)
        } else if flags.contains("open-settings") && (cam != .authorized || mic != .authorized) {
            LivePermissions.openPrivacySettings(for: cam != .authorized ? .video : .audio)
        }

        NSApp.terminate(nil)
    }
}

enum LivePermissions {
    private static var activeDelegate: PermissionsHelperDelegate?

    static func statusName(_ status: AVAuthorizationStatus) -> String {
        switch status {
        case .authorized: return "authorized"
        case .denied: return "denied"
        case .restricted: return "restricted"
        case .notDetermined: return "notDetermined"
        @unknown default: return "unknown"
        }
    }

    static func privacySettingsURL(for mediaType: AVMediaType) -> URL {
        if mediaType == .audio {
            return URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone")!
        }
        return URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_Camera")!
    }

    @discardableResult
    static func openPrivacySettings(for mediaType: AVMediaType) -> Bool {
        NSWorkspace.shared.open(privacySettingsURL(for: mediaType))
    }

    static func runPermissionsHelper(flags: Set<String>) {
        let app = NSApplication.shared
        app.setActivationPolicy(.regular)
        let delegate = PermissionsHelperDelegate(flags: flags)
        activeDelegate = delegate
        app.delegate = delegate
        withExtendedLifetime(delegate) {
            app.run()
        }
    }

    static func presentPermissionDeniedAlert(mediaType: AVMediaType, detail: String) {
        let isAudio = mediaType == .audio
        let app = NSApplication.shared
        app.setActivationPolicy(.regular)
        app.activate(ignoringOtherApps: true)

        let alert = NSAlert()
        alert.alertStyle = .warning
        alert.messageText = isAudio ? "Microphone Access Denied" : "Camera Access Denied"
        let paneName = isAudio ? "Microphone" : "Camera"
        alert.informativeText = """
        \(detail)

        Enable "MWhisper Live" in System Settings > Privacy & Security > \(paneName), then re-run `just live`.
        """
        alert.addButton(withTitle: "Open System Settings")
        alert.addButton(withTitle: "Quit")

        if alert.runModal() == .alertFirstButtonReturn {
            openPrivacySettings(for: mediaType)
        }
    }

    static func presentErrorAlert(title: String, detail: String) {
        let app = NSApplication.shared
        app.setActivationPolicy(.regular)
        app.activate(ignoringOtherApps: true)

        let alert = NSAlert()
        alert.alertStyle = .critical
        alert.messageText = title
        alert.informativeText = detail
        alert.addButton(withTitle: "OK")
        alert.runModal()
    }
}
