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

/// Capture sources that buffer mouth frames per utterance through an `UtteranceFrameRecorder`.
public protocol RecordingCaptureSource: LiveVideoCaptureSource {
    var recorder: UtteranceFrameRecorder { get }
}

extension RecordingCaptureSource {
    public func beginUtterance() { recorder.begin() }
    public func endUtterance() -> [[Float]] { recorder.end() }
    public func currentRecordedFramesSnapshot() -> [[Float]] { recorder.snapshot() }
}

/// Thread-safe buffer of normalized mouth frames recorded while an utterance is active.
public final class UtteranceFrameRecorder: @unchecked Sendable {
    private let lock = NSLock()
    private var frames: [[Float]] = []
    private var isRecording = false

    public func begin() {
        lock.lock()
        frames.removeAll(keepingCapacity: true)
        isRecording = true
        lock.unlock()
    }

    public func end() -> [[Float]] {
        lock.lock()
        defer { lock.unlock() }
        isRecording = false
        let recorded = frames
        frames.removeAll(keepingCapacity: true)
        return recorded
    }

    public func snapshot() -> [[Float]] {
        lock.lock()
        defer { lock.unlock() }
        return frames
    }

    public func reset() {
        lock.lock()
        isRecording = false
        frames.removeAll(keepingCapacity: true)
        lock.unlock()
    }

    /// Appends `frame` while recording (up to `LiveCameraCapture.maxFrames`) and returns the recorded frame count.
    public func append(_ frame: [Float]?) -> Int {
        lock.lock()
        defer { lock.unlock() }
        if let frame, !frame.isEmpty, isRecording, frames.count < LiveCameraCapture.maxFrames {
            frames.append(frame)
        }
        return frames.count
    }
}

/// Blocks until the user answers a pending permission prompt; returns whether capture access is granted.
func isCaptureAccessGranted(for mediaType: AVMediaType) -> Bool {
    switch AVCaptureDevice.authorizationStatus(for: mediaType) {
    case .authorized:
        return true
    case .notDetermined:
        let sem = DispatchSemaphore(value: 0)
        var granted = false
        AVCaptureDevice.requestAccess(for: mediaType) { ok in
            granted = ok
            sem.signal()
        }
        sem.wait()
        return granted
    default:
        return false
    }
}

/// Frames-per-second over a rolling half-second window.
final class RollingFPS: @unchecked Sendable {
    private let lock = NSLock()
    private var windowStart: Double = 0
    private var frameCount = 0
    private var current: Double = 0

    func tick() -> Double? {
        lock.lock()
        defer { lock.unlock() }
        let now = CFAbsoluteTimeGetCurrent()
        if windowStart == 0 {
            windowStart = now
            frameCount = 0
            return nil
        }
        frameCount += 1
        let elapsed = now - windowStart
        if elapsed >= 0.5 {
            current = Double(frameCount) / elapsed
            frameCount = 0
            windowStart = now
        }
        return current > 0 ? current : nil
    }

    func reset() {
        lock.lock()
        windowStart = 0
        frameCount = 0
        current = 0
        lock.unlock()
    }
}

/// Captures camera frames paced to 25 fps and produces roll-aligned `88x88` grayscale mouth crops.
public final class LiveCameraCapture: NSObject, RecordingCaptureSource, AVCaptureVideoDataOutputSampleBufferDelegate {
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
    private let mouthCropper = MouthCropper()
    private var framePacer = FramePacer(targetFPS: VideoPreprocessor.defaultVideoFPS)
    public let recorder = UtteranceFrameRecorder()
    private let fps = RollingFPS()
    private var configured = false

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
        guard isCaptureAccessGranted(for: .video) else {
            throw LiveCameraCaptureError.permissionDenied
        }
    }

    public static func discoverCameras() -> [AVCaptureDevice] {
        var deviceTypes: [AVCaptureDevice.DeviceType] = [.builtInWideAngleCamera, .external]
        if #available(macOS 14.0, *) {
            deviceTypes.append(.continuityCamera)
        }
        return AVCaptureDevice.DiscoverySession(
            deviceTypes: deviceTypes,
            mediaType: .video,
            position: .unspecified
        ).devices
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
        let preferred = devices.filter { $0.deviceType == .builtInWideAngleCamera }
            + devices.filter {
                let name = $0.localizedName.lowercased()
                return !name.contains("virtual") && !name.contains("corsair")
            }
            + [AVCaptureDevice.default(for: .video)].compactMap { $0 }
            + devices
        var seen = Set<String>()
        let ordered = preferred.filter { seen.insert($0.uniqueID).inserted }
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
        recorder.reset()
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

        // Best effort: FramePacer guarantees the 25 fps cadence even when this fails or is unsupported.
        let targetFPS = VideoPreprocessor.defaultVideoFPS
        let supports25 = activeDevice.activeFormat.videoSupportedFrameRateRanges.contains {
            $0.minFrameRate <= targetFPS && targetFPS <= $0.maxFrameRate
        }
        if supports25, (try? activeDevice.lockForConfiguration()) != nil {
            let duration = CMTime(value: 1, timescale: 25)
            activeDevice.activeVideoMinFrameDuration = duration
            activeDevice.activeVideoMaxFrameDuration = duration
            activeDevice.unlockForConfiguration()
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
            _ = VTCreateCGImageFromCVPixelBuffer(pixelBuffer, options: nil, imageOut: &cgImage)
        }

        onFrame?(LiveVideoFrame(
            cameraImage: cgImage,
            crop: crop,
            recordedFrameCount: recorder.append(crop.normalized88x88),
            videoFPS: fps.tick()
        ))
    }
}
