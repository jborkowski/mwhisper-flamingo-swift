import AppKit
import AVFoundation
import Foundation

@MainActor
private final class PermissionsHelperDelegate: NSObject, NSApplicationDelegate {
    private let flags: Set<String>

    init(flags: Set<String>) {
        self.flags = flags
        super.init()
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.activate(ignoringOtherApps: true)
        Task {
            for media in [AVMediaType.video, .audio] {
                guard AVCaptureDevice.authorizationStatus(for: media) == .notDetermined else { continue }
                _ = await AVCaptureDevice.requestAccess(for: media)
            }
            finish()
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

@MainActor
enum LivePermissions {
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
        let pane = mediaType == .audio ? "Privacy_Microphone" : "Privacy_Camera"
        return URL(string: "x-apple.systempreferences:com.apple.preference.security?\(pane)")!
    }

    @discardableResult
    static func openPrivacySettings(for mediaType: AVMediaType) -> Bool {
        NSWorkspace.shared.open(privacySettingsURL(for: mediaType))
    }

    static func runPermissionsHelper(flags: Set<String>) {
        let app = NSApplication.shared
        app.setActivationPolicy(.regular)
        let delegate = PermissionsHelperDelegate(flags: flags)
        app.delegate = delegate
        withExtendedLifetime(delegate) { app.run() }
    }

    private static func activateAsRegularApp() {
        let app = NSApplication.shared
        app.setActivationPolicy(.regular)
        app.activate(ignoringOtherApps: true)
    }

    static func presentPermissionDeniedAlert(mediaType: AVMediaType, detail: String) {
        activateAsRegularApp()

        let paneName = mediaType == .audio ? "Microphone" : "Camera"
        let alert = NSAlert()
        alert.alertStyle = .warning
        alert.messageText = "\(paneName) Access Denied"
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
        activateAsRegularApp()

        let alert = NSAlert()
        alert.alertStyle = .critical
        alert.messageText = title
        alert.informativeText = detail
        alert.addButton(withTitle: "OK")
        alert.runModal()
    }
}
