import AppKit
import ArgumentParser
import AVFoundation

struct Permissions: AsyncParsableCommand {
    static let configuration = CommandConfiguration(abstract: "Request camera and microphone access.")
    @Flag var openSettings = false
    @Flag var alwaysOpenSettings = false

    @MainActor
    func run() async {
        let app = NSApplication.shared
        app.setActivationPolicy(.regular)
        app.activate()
        for media in [AVMediaType.video, .audio] {
            guard AVCaptureDevice.authorizationStatus(for: media) == .notDetermined else { continue }
            _ = await AVCaptureDevice.requestAccess(for: media)
        }

        let camera = AVCaptureDevice.authorizationStatus(for: .video)
        let mic = AVCaptureDevice.authorizationStatus(for: .audio)
        let name = Bundle.main.object(forInfoDictionaryKey: "CFBundleDisplayName") as? String
            ?? Bundle.main.object(forInfoDictionaryKey: "CFBundleName") as? String
            ?? ProcessInfo.processInfo.processName
        print("App: \(name) (\(Bundle.main.bundleIdentifier ?? "unbundled"))")
        print("Camera: \(statusName(camera))")
        print("Microphone: \(statusName(mic))")

        if alwaysOpenSettings || (openSettings && (camera != .authorized || mic != .authorized)) {
            let pane = alwaysOpenSettings || camera != .authorized ? "Privacy_Camera" : "Privacy_Microphone"
            if let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?\(pane)") {
                NSWorkspace.shared.open(url)
            }
        }
    }

    private func statusName(_ status: AVAuthorizationStatus) -> String {
        switch status {
        case .authorized: "authorized"
        case .denied: "denied"
        case .restricted: "restricted"
        case .notDetermined: "notDetermined"
        @unknown default: "unknown"
        }
    }
}
