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

public struct AVSyncDiagnostics: Sendable, Codable, Equatable {
    public let startSkewMs: Double
    public let rawFrameCount: Int
    public let resampledFrameCount: Int
    public let heldFrameCount: Int
    public let maxInterFrameGapMs: Double
    public let poseOkRatio: Float
    public let warp3DRatio: Float
    public let blurOkRatio: Float

    public init(
        startSkewMs: Double,
        rawFrameCount: Int,
        resampledFrameCount: Int,
        heldFrameCount: Int,
        maxInterFrameGapMs: Double,
        poseOkRatio: Float,
        warp3DRatio: Float,
        blurOkRatio: Float
    ) {
        self.startSkewMs = startSkewMs
        self.rawFrameCount = rawFrameCount
        self.resampledFrameCount = resampledFrameCount
        self.heldFrameCount = heldFrameCount
        self.maxInterFrameGapMs = maxInterFrameGapMs
        self.poseOkRatio = poseOkRatio
        self.warp3DRatio = warp3DRatio
        self.blurOkRatio = blurOkRatio
    }
}

public protocol LiveVideoCaptureSource: AnyObject {
    var selectedCameraID: String { get }
    var selectedCameraName: String { get }
    var onFrame: ((LiveVideoFrame) -> Void)? { get set }
    func start() throws
    func stop()
    func beginUtterance()
    func beginUtterance(atNs fenceNs: UInt64)
    func endUtterance() -> [[Float]]
    func endUtterance(
        audioStartNs: UInt64,
        audioEndNs: UInt64,
        targetFrameCount: Int
    ) -> (frames: [[Float]], sync: AVSyncDiagnostics)
    func currentRecordedFramesSnapshot() -> [[Float]]
    func currentRecordedFramesSnapshot(
        audioStartNs: UInt64,
        audioEndNs: UInt64,
        targetFrameCount: Int
    ) -> [[Float]]
}

extension LiveVideoCaptureSource {
    public func beginUtterance(atNs fenceNs: UInt64) { beginUtterance() }
    public func endUtterance(
        audioStartNs: UInt64,
        audioEndNs: UInt64,
        targetFrameCount: Int
    ) -> (frames: [[Float]], sync: AVSyncDiagnostics) {
        let frames = endUtterance()
        let sync = AVSyncDiagnostics(
            startSkewMs: 0,
            rawFrameCount: frames.count,
            resampledFrameCount: frames.count,
            heldFrameCount: 0,
            maxInterFrameGapMs: 0,
            poseOkRatio: 1,
            warp3DRatio: 0,
            blurOkRatio: 1
        )
        return (frames, sync)
    }
    public func currentRecordedFramesSnapshot(
        audioStartNs: UInt64,
        audioEndNs: UInt64,
        targetFrameCount: Int
    ) -> [[Float]] {
        currentRecordedFramesSnapshot()
    }
}

public struct LiveVideoFrame: Sendable {
    public let cameraImage: CGImage?
    public let crop: MouthCropResult
    public let recordedFrameCount: Int
    public let hostMonotonicNs: UInt64
    public let quadOverlayPx: [(x: Double, y: Double)]?
    public let poseSummary: String?
    public let poseOk: Bool?
    public let videoFPS: Double?
    public let yawDeg: Float?
    public let pitchDeg: Float?
    public let noseDepthM: Float?
    public let warpModeLabel: String?
    public let blurOk: Bool?
    public let lipApertureM: Float?

    public init(
        cameraImage: CGImage?,
        crop: MouthCropResult,
        recordedFrameCount: Int,
        hostMonotonicNs: UInt64 = 0,
        quadOverlayPx: [(x: Double, y: Double)]? = nil,
        poseSummary: String? = nil,
        poseOk: Bool? = nil,
        videoFPS: Double? = nil,
        yawDeg: Float? = nil,
        pitchDeg: Float? = nil,
        noseDepthM: Float? = nil,
        warpModeLabel: String? = nil,
        blurOk: Bool? = nil,
        lipApertureM: Float? = nil
    ) {
        self.cameraImage = cameraImage
        self.crop = crop
        self.recordedFrameCount = recordedFrameCount
        self.hostMonotonicNs = hostMonotonicNs
        self.quadOverlayPx = quadOverlayPx
        self.poseSummary = poseSummary
        self.poseOk = poseOk
        self.videoFPS = videoFPS
        self.yawDeg = yawDeg
        self.pitchDeg = pitchDeg
        self.noseDepthM = noseDepthM
        self.warpModeLabel = warpModeLabel
        self.blurOk = blurOk
        self.lipApertureM = lipApertureM
    }
}

/// Capture sources that buffer mouth frames per utterance through an `UtteranceFrameRecorder`.
public protocol RecordingCaptureSource: LiveVideoCaptureSource {
    var recorder: UtteranceFrameRecorder { get }
}

extension RecordingCaptureSource {
    public func beginUtterance() { recorder.begin() }
    public func beginUtterance(atNs fenceNs: UInt64) { recorder.begin(atNs: fenceNs) }
    public func endUtterance() -> [[Float]] { recorder.end() }
    public func endUtterance(
        audioStartNs: UInt64,
        audioEndNs: UInt64,
        targetFrameCount: Int
    ) -> (frames: [[Float]], sync: AVSyncDiagnostics) {
        recorder.end(audioStartNs: audioStartNs, audioEndNs: audioEndNs, targetFrameCount: targetFrameCount)
    }
    public func currentRecordedFramesSnapshot() -> [[Float]] { recorder.snapshot() }
    public func currentRecordedFramesSnapshot(
        audioStartNs: UInt64,
        audioEndNs: UInt64,
        targetFrameCount: Int
    ) -> [[Float]] {
        recorder.snapshotAligned(audioStartNs: audioStartNs, audioEndNs: audioEndNs, targetFrameCount: targetFrameCount)
    }
}

public struct TimedMouthFrame: Sendable {
    public let timestampNs: UInt64
    public let normalized88x88: [Float]
    public let poseOk: Bool
    public let is3DWarp: Bool
    public let blurOk: Bool
    public let lipApertureM: Float

    public init(
        timestampNs: UInt64,
        normalized88x88: [Float],
        poseOk: Bool = true,
        is3DWarp: Bool = false,
        blurOk: Bool = true,
        lipApertureM: Float = 0
    ) {
        self.timestampNs = timestampNs
        self.normalized88x88 = normalized88x88
        self.poseOk = poseOk
        self.is3DWarp = is3DWarp
        self.blurOk = blurOk
        self.lipApertureM = lipApertureM
    }
}

/// Thread-safe timestamped buffer of normalized mouth frames with idle pre-roll and
/// 25 Hz `CLOCK_UPTIME_RAW` resampling + hold-last-frame dropout protection.
public final class UtteranceFrameRecorder: @unchecked Sendable {
    private static let preRollCapacity = 64
    private static let frameIntervalNs: UInt64 = 40_000_000 // 25.0 fps
    private static let matchToleranceNs: UInt64 = 35_000_000

    private let lock = NSLock()
    private var preRoll: [TimedMouthFrame] = []
    private var frames: [TimedMouthFrame] = []
    private var isRecording = false
    /// Invoked outside the lock whenever 5 consecutive live frames are available during recording.
    public var onFiveFrameWindow: (([[Float]]) -> Void)?

    public func begin(atNs fenceNs: UInt64 = MonotonicClock.nowNs()) {
        lock.lock()
        frames.removeAll(keepingCapacity: true)
        // Seed recent pre-roll frames within 250 ms of the fence so utterance start never drops.
        let floorNs = fenceNs > 250_000_000 ? fenceNs - 250_000_000 : 0
        frames.append(contentsOf: preRoll.filter { $0.timestampNs >= floorNs })
        isRecording = true
        lock.unlock()
    }

    public func end() -> [[Float]] {
        lock.lock()
        defer { lock.unlock() }
        isRecording = false
        let recorded = frames.map(\.normalized88x88)
        frames.removeAll(keepingCapacity: true)
        return recorded
    }

    public func end(
        audioStartNs: UInt64,
        audioEndNs: UInt64,
        targetFrameCount: Int,
        maxHoldSlots: Int = 12
    ) -> (frames: [[Float]], sync: AVSyncDiagnostics) {
        lock.lock()
        isRecording = false
        let captured = frames
        frames.removeAll(keepingCapacity: true)
        lock.unlock()
        return Self.alignToGrid(
            captured,
            audioStartNs: audioStartNs,
            audioEndNs: audioEndNs,
            targetFrameCount: targetFrameCount,
            maxHoldSlots: maxHoldSlots
        )
    }

    public func snapshot() -> [[Float]] {
        lock.lock()
        defer { lock.unlock() }
        return frames.map(\.normalized88x88)
    }

    public func snapshotAligned(
        audioStartNs: UInt64,
        audioEndNs: UInt64,
        targetFrameCount: Int,
        maxHoldSlots: Int = 12
    ) -> [[Float]] {
        lock.lock()
        let captured = frames
        lock.unlock()
        return Self.alignToGrid(
            captured,
            audioStartNs: audioStartNs,
            audioEndNs: audioEndNs,
            targetFrameCount: targetFrameCount,
            maxHoldSlots: maxHoldSlots
        ).frames
    }

    public func reset() {
        lock.lock()
        isRecording = false
        preRoll.removeAll(keepingCapacity: true)
        frames.removeAll(keepingCapacity: true)
        lock.unlock()
    }

    /// Appends `frame` while recording (up to `LiveCameraCapture.maxFrames`) and keeps idle pre-roll.
    @discardableResult
    public func append(
        _ frame: [Float]?,
        timestampNs: UInt64 = MonotonicClock.nowNs(),
        poseOk: Bool = true,
        is3DWarp: Bool = false,
        blurOk: Bool = true,
        lipApertureM: Float = 0
    ) -> Int {
        var windowToEmit: [[Float]]?
        var callback: (([[Float]]) -> Void)?
        lock.lock()
        if let frame, !frame.isEmpty {
            let entry = TimedMouthFrame(
                timestampNs: timestampNs,
                normalized88x88: frame,
                poseOk: poseOk,
                is3DWarp: is3DWarp,
                blurOk: blurOk,
                lipApertureM: lipApertureM
            )
            preRoll.append(entry)
            if preRoll.count > Self.preRollCapacity {
                preRoll.removeFirst(preRoll.count - Self.preRollCapacity)
            }
            if isRecording && frames.count < LiveCameraCapture.maxFrames {
                frames.append(entry)
                if frames.count >= 5, let cb = onFiveFrameWindow {
                    windowToEmit = frames.suffix(5).map(\.normalized88x88)
                    callback = cb
                }
            }
        }
        let count = frames.count
        lock.unlock()
        if let windowToEmit, let callback {
            callback(windowToEmit)
        }
        return count
    }

    private static func alignToGrid(
        _ raw: [TimedMouthFrame],
        audioStartNs: UInt64,
        audioEndNs: UInt64,
        targetFrameCount: Int,
        maxHoldSlots: Int
    ) -> (frames: [[Float]], sync: AVSyncDiagnostics) {
        let clampedTarget = min(max(0, targetFrameCount), LiveCameraCapture.maxFrames)
        let sorted = raw.sorted { $0.timestampNs < $1.timestampNs }
        guard !sorted.isEmpty, clampedTarget > 0 else {
            return (
                [],
                AVSyncDiagnostics(
                    startSkewMs: 0,
                    rawFrameCount: sorted.count,
                    resampledFrameCount: 0,
                    heldFrameCount: 0,
                    maxInterFrameGapMs: 0,
                    poseOkRatio: 0,
                    warp3DRatio: 0,
                    blurOkRatio: 0
                )
            )
        }

        var maxGapNs: UInt64 = 0
        for i in 1..<sorted.count {
            let gap = sorted[i].timestampNs >= sorted[i - 1].timestampNs
                ? sorted[i].timestampNs - sorted[i - 1].timestampNs
                : 0
            if gap > maxGapNs { maxGapNs = gap }
        }

        let startSkewMs = (Double(sorted[0].timestampNs) - Double(audioStartNs)) / 1_000_000.0
        var out: [[Float]] = []
        out.reserveCapacity(clampedTarget)
        var cursor = 0
        var lastValid: TimedMouthFrame?
        var consecutiveHolds = 0
        var heldCount = 0

        for k in 0..<clampedTarget {
            let slotNs = audioStartNs &+ UInt64(k) * frameIntervalNs
            while cursor + 1 < sorted.count && sorted[cursor + 1].timestampNs <= slotNs {
                cursor += 1
            }
            var bestIdx = cursor
            var bestDiff = absDiff(sorted[cursor].timestampNs, slotNs)
            if cursor + 1 < sorted.count {
                let nextDiff = absDiff(sorted[cursor + 1].timestampNs, slotNs)
                if nextDiff < bestDiff {
                    bestDiff = nextDiff
                    bestIdx = cursor + 1
                }
            }

            if bestDiff <= matchToleranceNs {
                let chosen = sorted[bestIdx]
                out.append(chosen.normalized88x88)
                lastValid = chosen
                consecutiveHolds = 0
            } else if let held = lastValid, consecutiveHolds < maxHoldSlots {
                out.append(held.normalized88x88)
                consecutiveHolds += 1
                heldCount += 1
            } else if let first = sorted.first, k == 0 {
                out.append(first.normalized88x88)
                lastValid = first
                heldCount += 1
            } else {
                // Past maxHoldSlots without recovery: stop inventing held frames.
                break
            }
        }

        let denom = Float(max(sorted.count, 1))
        let sync = AVSyncDiagnostics(
            startSkewMs: startSkewMs,
            rawFrameCount: sorted.count,
            resampledFrameCount: out.count,
            heldFrameCount: heldCount,
            maxInterFrameGapMs: Double(maxGapNs) / 1_000_000.0,
            poseOkRatio: Float(sorted.filter(\.poseOk).count) / denom,
            warp3DRatio: Float(sorted.filter(\.is3DWarp).count) / denom,
            blurOkRatio: Float(sorted.filter(\.blurOk).count) / denom
        )
        return (out, sync)
    }

    private static func absDiff(_ a: UInt64, _ b: UInt64) -> UInt64 {
        a >= b ? (a - b) : (b - a)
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
        let cmTime = CMSampleBufferGetPresentationTimeStamp(sampleBuffer)
        let timestamp = cmTime.seconds
        guard timestamp.isFinite, framePacer.shouldEmit(timestampSeconds: timestamp) else {
            return
        }
        guard let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else {
            return
        }

        let hostNs = MonotonicClock.cmTimeToUptimeNs(cmTime)
        let crop = mouthCropper.process(pixelBuffer: pixelBuffer)

        var cgImage: CGImage?
        if includePreviewImage {
            _ = VTCreateCGImageFromCVPixelBuffer(pixelBuffer, options: nil, imageOut: &cgImage)
        }

        let recordedCount = recorder.append(
            crop.status == .lost ? nil : crop.normalized88x88,
            timestampNs: hostNs,
            poseOk: crop.status == .tracked
        )
        onFrame?(LiveVideoFrame(
            cameraImage: cgImage,
            crop: crop,
            recordedFrameCount: recordedCount,
            hostMonotonicNs: hostNs,
            videoFPS: fps.tick()
        ))
    }
}
