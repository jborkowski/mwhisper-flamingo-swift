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

public enum VideoInputKind: Sendable, Equatable {
    case d435i
    case avCamera(uniqueID: String)
}

public struct VideoInputDevice: Sendable, Equatable {
    public let id: String
    public let name: String
    public let kind: VideoInputKind

    public init(id: String, name: String, kind: VideoInputKind) {
        self.id = id
        self.name = name
        self.kind = kind
    }
}

public protocol LiveVideoCaptureSource: AnyObject {
    var selectedCameraID: String { get }
    var selectedCameraName: String { get }
    var onFrame: ((LiveVideoFrame) -> Void)? { get set }
    func start() throws
    func stop()
    func beginUtterance()
    func endUtterance() -> [[Float]]
    func currentRecordedFramesSnapshot() -> [[Float]]
}

public struct LiveVideoFrame: Sendable {
    public let cameraImage: CGImage?
    public let crop: MouthCropResult
    public let recordedFrameCount: Int
    public let quadOverlayPx: [(x: Double, y: Double)]?
    public let poseSummary: String?
    public let poseOk: Bool?
    public let videoFPS: Double?
    public let yawDeg: Float?
    public let pitchDeg: Float?
    public let noseDepthM: Float?
    public let warpModeLabel: String?

    public init(
        cameraImage: CGImage?,
        crop: MouthCropResult,
        recordedFrameCount: Int,
        quadOverlayPx: [(x: Double, y: Double)]? = nil,
        poseSummary: String? = nil,
        poseOk: Bool? = nil,
        videoFPS: Double? = nil,
        yawDeg: Float? = nil,
        pitchDeg: Float? = nil,
        noseDepthM: Float? = nil,
        warpModeLabel: String? = nil
    ) {
        self.cameraImage = cameraImage
        self.crop = crop
        self.recordedFrameCount = recordedFrameCount
        self.quadOverlayPx = quadOverlayPx
        self.poseSummary = poseSummary
        self.poseOk = poseOk
        self.videoFPS = videoFPS
        self.yawDeg = yawDeg
        self.pitchDeg = pitchDeg
        self.noseDepthM = noseDepthM
        self.warpModeLabel = warpModeLabel
    }
}

/// Captures camera frames paced to 25 fps and produces roll-aligned `88x88` grayscale mouth crops.
public final class LiveCameraCapture: NSObject, LiveVideoCaptureSource, AVCaptureVideoDataOutputSampleBufferDelegate {
    public static let maxDurationSec: Int = 30
    public static let maxFrames: Int = maxDurationSec * 25 // 750 frames at 25 fps

    public private(set) var selectedCameraID: String
    public private(set) var selectedCameraName: String
    public let includePreviewImage: Bool
    public var onFrame: ((LiveVideoFrame) -> Void)?

    private var device: AVCaptureDevice
    private let candidateDevices: [AVCaptureDevice]
    private let session = AVCaptureSession()
    private let videoQueue = DispatchQueue(label: "mwhisper.live.video", qos: .userInitiated)
    private let lock = NSLock()
    private let mouthCropper = MouthCropper()
    private var framePacer = FramePacer(targetFPS: VideoPreprocessor.defaultVideoFPS)

    private var isRecording = false
    private var recordedFrames: [[Float]] = []
    private var configured = false
    private var fpsWindowStart: Double = 0
    private var fpsFrameCount: Int = 0
    private var currentFPS: Double = 0

    public init(cameraQuery: String? = nil, includePreviewImage: Bool) throws {
        try Self.ensurePermission()
        let candidates = try Self.selectCameras(matching: cameraQuery)
        self.candidateDevices = candidates
        self.device = candidates[0]
        self.selectedCameraID = candidates[0].uniqueID
        self.selectedCameraName = candidates[0].localizedName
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

    public static func selectCameras(matching query: String?) throws -> [AVCaptureDevice] {
        let devices = discoverCameras()
        if let query = query?.trimmingCharacters(in: .whitespacesAndNewlines), !query.isEmpty {
            if let exact = devices.first(where: { $0.uniqueID == query }) {
                return [exact]
            }
            let needle = query.lowercased()
            if let match = devices.first(where: {
                $0.localizedName.lowercased().contains(needle) || $0.uniqueID.lowercased().contains(needle)
            }) {
                return [match]
            }
            throw LiveCameraCaptureError.cameraNotFound(
                query: query,
                available: devices.map(\.localizedName)
            )
        }

        // Prefer built-in wide-angle camera, then non-virtual external devices, then any remaining cameras.
        var ordered: [AVCaptureDevice] = []
        var seen = Set<String>()
        func appendIfNew(_ dev: AVCaptureDevice) {
            if seen.insert(dev.uniqueID).inserted {
                ordered.append(dev)
            }
        }
        for dev in devices where dev.deviceType == .builtInWideAngleCamera {
            appendIfNew(dev)
        }
        for dev in devices where !dev.localizedName.lowercased().contains("virtual")
            && !dev.localizedName.lowercased().contains("corsair") {
            appendIfNew(dev)
        }
        if let def = AVCaptureDevice.default(for: .video) {
            appendIfNew(def)
        }
        for dev in devices {
            appendIfNew(dev)
        }
        guard !ordered.isEmpty else {
            throw LiveCameraCaptureError.noCameraAvailable
        }
        return ordered
    }

    public static func selectCamera(matching query: String?) throws -> AVCaptureDevice {
        try selectCameras(matching: query)[0]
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

    public func currentRecordedFramesSnapshot() -> [[Float]] {
        lock.lock()
        let copy = recordedFrames
        lock.unlock()
        return copy
    }

    private func configureSession() throws {
        session.beginConfiguration()
        defer { session.commitConfiguration() }

        if session.canSetSessionPreset(.hd1280x720) {
            session.sessionPreset = .hd1280x720
        } else if session.canSetSessionPreset(.vga640x480) {
            session.sessionPreset = .vga640x480
        }

        var chosenDevice: AVCaptureDevice?
        var lastError: Error?
        for candidate in candidateDevices {
            do {
                let input = try AVCaptureDeviceInput(device: candidate)
                if session.canAddInput(input) {
                    session.addInput(input)
                    chosenDevice = candidate
                    break
                } else {
                    lastError = LiveCameraCaptureError.cannotAddInput(candidate.localizedName)
                }
            } catch {
                lastError = error
            }
        }
        guard let activeDevice = chosenDevice else {
            if let lastError { throw lastError }
            throw LiveCameraCaptureError.cannotAddInput(selectedCameraName)
        }
        self.device = activeDevice
        self.selectedCameraID = activeDevice.uniqueID
        self.selectedCameraName = activeDevice.localizedName

        // Request native 25 fps when supported; FramePacer still paces all streams (e.g., 30 fps cameras).
        let targetFPS = VideoPreprocessor.defaultVideoFPS
        let supports25 = activeDevice.activeFormat.videoSupportedFrameRateRanges.contains {
            $0.minFrameRate <= targetFPS && targetFPS <= $0.maxFrameRate
        }
        if supports25 {
            do {
                try activeDevice.lockForConfiguration()
                let duration = CMTime(value: 1, timescale: 25)
                activeDevice.activeVideoMinFrameDuration = duration
                activeDevice.activeVideoMaxFrameDuration = duration
                activeDevice.unlockForConfiguration()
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

        let now = CFAbsoluteTimeGetCurrent()
        if fpsWindowStart == 0 {
            fpsWindowStart = now
            fpsFrameCount = 0
        } else {
            fpsFrameCount += 1
            let elapsed = now - fpsWindowStart
            if elapsed >= 0.5 {
                currentFPS = Double(fpsFrameCount) / elapsed
                fpsFrameCount = 0
                fpsWindowStart = now
            }
        }
        let fpsSnapshot = currentFPS > 0 ? currentFPS : nil

        lock.lock()
        if isRecording && recordedFrames.count < Self.maxFrames {
            recordedFrames.append(crop.normalized88x88)
        }
        let frameCount = recordedFrames.count
        lock.unlock()

        onFrame?(LiveVideoFrame(
            cameraImage: cgImage,
            crop: crop,
            recordedFrameCount: frameCount,
            videoFPS: fpsSnapshot
        ))
    }
}
