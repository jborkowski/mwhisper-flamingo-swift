import AVFoundation
import CoreGraphics
import CoreMedia
import CoreVideo
import Foundation
import VideoToolbox

public enum LiveCameraCaptureError: Error, CustomStringConvertible {
    case permissionDenied
    case noCameraAvailable
    case cameraNotFound(query: String, available: [String])
    case cannotAddInput(String)
    case cannotAddOutput

    public var description: String {
        switch self {
        case .permissionDenied:
            return "Camera access denied. Enable it in System Settings > Privacy & Security > Camera."
        case .noCameraAvailable:
            return "No camera devices found."
        case .cameraNotFound(let query, let available):
            let list = available.isEmpty ? "(none)" : available.joined(separator: ", ")
            return "No camera matching '\(query)'. Available cameras: \(list)"
        case .cannotAddInput(let name):
            return "Could not add camera input for '\(name)'."
        case .cannotAddOutput:
            return "Could not add video data output to AVCaptureSession."
        }
    }
}

public struct LiveVideoFrame: Sendable {
    public let cameraImage: CGImage?
    public let crop: MouthCropResult
    public let recordedFrameCount: Int
}

/// Captures camera frames paced to 25 fps and produces roll-aligned `88x88` grayscale mouth crops.
public final class LiveCameraCapture: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate {
    public static let maxDurationSec: Int = 30
    public static let maxFrames: Int = maxDurationSec * 25 // 750 frames at 25 fps

    public let selectedCameraName: String
    public let includePreviewImage: Bool
    public var onFrame: ((LiveVideoFrame) -> Void)?

    private let device: AVCaptureDevice
    private let session = AVCaptureSession()
    private let videoQueue = DispatchQueue(label: "mwhisper.live.video", qos: .userInitiated)
    private let lock = NSLock()
    private let mouthCropper = MouthCropper()
    private var framePacer = FramePacer(targetFPS: VideoPreprocessor.defaultVideoFPS)

    private var isRecording = false
    private var recordedFrames: [[Float]] = []
    private var configured = false

    public init(cameraQuery: String? = nil, includePreviewImage: Bool) throws {
        try Self.ensurePermission()
        let selected = try Self.selectCamera(matching: cameraQuery)
        self.device = selected
        self.selectedCameraName = selected.localizedName
        self.includePreviewImage = includePreviewImage
        super.init()
    }

    deinit {
        stop()
    }

    public static func ensurePermission() throws {
        let status = AVCaptureDevice.authorizationStatus(for: .video)
        switch status {
        case .authorized:
            return
        case .notDetermined:
            let sem = DispatchSemaphore(value: 0)
            var granted = false
            AVCaptureDevice.requestAccess(for: .video) { ok in
                granted = ok
                sem.signal()
            }
            sem.wait()
            if !granted {
                throw LiveCameraCaptureError.permissionDenied
            }
        case .denied, .restricted:
            throw LiveCameraCaptureError.permissionDenied
        @unknown default:
            throw LiveCameraCaptureError.permissionDenied
        }
    }

    public static func discoverCameras() -> [AVCaptureDevice] {
        var deviceTypes: [AVCaptureDevice.DeviceType] = [.builtInWideAngleCamera, .external]
        if #available(macOS 14.0, *) {
            deviceTypes.append(.continuityCamera)
        }
        let discovery = AVCaptureDevice.DiscoverySession(
            deviceTypes: deviceTypes,
            mediaType: .video,
            position: .unspecified
        )
        return discovery.devices
    }

    public static func selectCamera(matching query: String?) throws -> AVCaptureDevice {
        let devices = discoverCameras()
        if let query = query?.trimmingCharacters(in: .whitespacesAndNewlines), !query.isEmpty {
            let needle = query.lowercased()
            if let match = devices.first(where: {
                $0.localizedName.lowercased().contains(needle) || $0.uniqueID.lowercased().contains(needle)
            }) {
                return match
            }
            throw LiveCameraCaptureError.cameraNotFound(
                query: query,
                available: devices.map(\.localizedName)
            )
        }

        if let builtIn = devices.first(where: { $0.deviceType == .builtInWideAngleCamera }) {
            return builtIn
        }
        if let fallback = AVCaptureDevice.default(for: .video) ?? devices.first {
            return fallback
        }
        throw LiveCameraCaptureError.noCameraAvailable
    }

    public func start() throws {
        if !configured {
            try configureSession()
            configured = true
        }
        if !session.isRunning {
            session.startRunning()
        }
    }

    public func stop() {
        if session.isRunning {
            session.stopRunning()
        }
        lock.lock()
        isRecording = false
        recordedFrames.removeAll(keepingCapacity: false)
        lock.unlock()
    }

    public func beginUtterance() {
        lock.lock()
        recordedFrames.removeAll(keepingCapacity: true)
        isRecording = true
        lock.unlock()
    }

    public func endUtterance() -> [[Float]] {
        lock.lock()
        isRecording = false
        let frames = recordedFrames
        recordedFrames.removeAll(keepingCapacity: true)
        lock.unlock()
        return frames
    }

    private func configureSession() throws {
        session.beginConfiguration()
        defer { session.commitConfiguration() }

        if session.canSetSessionPreset(.hd1280x720) {
            session.sessionPreset = .hd1280x720
        } else if session.canSetSessionPreset(.vga640x480) {
            session.sessionPreset = .vga640x480
        }

        let input = try AVCaptureDeviceInput(device: device)
        guard session.canAddInput(input) else {
            throw LiveCameraCaptureError.cannotAddInput(selectedCameraName)
        }
        session.addInput(input)

        // Request native 25 fps when supported; FramePacer still paces all streams (e.g., 30 fps cameras).
        let targetFPS = VideoPreprocessor.defaultVideoFPS
        let supports25 = device.activeFormat.videoSupportedFrameRateRanges.contains {
            $0.minFrameRate <= targetFPS && targetFPS <= $0.maxFrameRate
        }
        if supports25 {
            do {
                try device.lockForConfiguration()
                let duration = CMTime(value: 1, timescale: 25)
                device.activeVideoMinFrameDuration = duration
                device.activeVideoMaxFrameDuration = duration
                device.unlockForConfiguration()
            } catch {
                // Non-fatal: FramePacer guarantees 25 fps output cadence.
            }
        }

        let output = AVCaptureVideoDataOutput()
        output.videoSettings = [
            kCVPixelBufferPixelFormatTypeKey as String: Int(kCVPixelFormatType_32BGRA)
        ]
        output.alwaysDiscardsLateVideoFrames = true
        output.setSampleBufferDelegate(self, queue: videoQueue)

        guard session.canAddOutput(output) else {
            throw LiveCameraCaptureError.cannotAddOutput
        }
        session.addOutput(output)
    }

    public func captureOutput(
        _ output: AVCaptureOutput,
        didOutput sampleBuffer: CMSampleBuffer,
        from connection: AVCaptureConnection
    ) {
        let timestamp = CMSampleBufferGetPresentationTimeStamp(sampleBuffer).seconds
        guard timestamp.isFinite, framePacer.shouldEmit(timestampSeconds: timestamp) else {
            return
        }
        guard let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else {
            return
        }

        let crop = mouthCropper.process(pixelBuffer: pixelBuffer)

        var cgImage: CGImage?
        if includePreviewImage {
            var created: CGImage?
            if VTCreateCGImageFromCVPixelBuffer(pixelBuffer, options: nil, imageOut: &created) == noErr {
                cgImage = created
            }
        }

        lock.lock()
        if isRecording && recordedFrames.count < Self.maxFrames {
            recordedFrames.append(crop.normalized88x88)
        }
        let frameCount = recordedFrames.count
        lock.unlock()

        onFrame?(LiveVideoFrame(
            cameraImage: cgImage,
            crop: crop,
            recordedFrameCount: frameCount
        ))
    }
}
