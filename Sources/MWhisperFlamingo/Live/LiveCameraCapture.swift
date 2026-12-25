import AVFoundation
import AvsrMouthPipeline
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
        case let .cameraNotFound(query, available):
            let list = available.isEmpty ? "(none)" : available.joined(separator: ", ")
            return "No camera matching '\(query)'. Available cameras: \(list)"
        case let .cannotAddInput(name):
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
    package var lipDepthMM: [Float?]?
    package var mediaPipeZ: [Float?]?
    var headPose: [SIMD4<Float>?]?

    static let zero = AVSyncDiagnostics(
        startSkewMs: 0, rawFrameCount: 0, resampledFrameCount: 0, heldFrameCount: 0,
        maxInterFrameGapMs: 0, poseOkRatio: 0, warp3DRatio: 0, blurOkRatio: 0
    )
}

public protocol LiveVideoCaptureSource: AnyObject {
    var selectedCameraID: String { get }
    var selectedCameraName: String { get }
    var recorder: UtteranceFrameRecorder { get }
    var onFrame: (@Sendable (LiveVideoFrame) -> Void)? { get set }
    func start() async throws
    func stop()
}

public struct LiveVideoFrame: Sendable {
    public let cameraImage: CGImage?
    public let crop: MouthCropResult
    public let recordedFrameCount: Int
    public let hostMonotonicNs: UInt64
    public let poseSummary: String?
    public let poseOk: Bool?
    package let blurOk: Bool
    public let videoFPS: Double?
    public let lipDepth: LipDepthFrameSample?
    package let mediaPipeZ: Float?

    public init(
        cameraImage: CGImage?,
        crop: MouthCropResult,
        recordedFrameCount: Int,
        hostMonotonicNs: UInt64,
        poseSummary: String?,
        poseOk: Bool?,
        videoFPS: Double?,
        lipDepth: LipDepthFrameSample? = nil,
        mediaPipeZ: Float? = nil,
        blurOk: Bool = true
    ) {
        self.cameraImage = cameraImage
        self.crop = crop
        self.recordedFrameCount = recordedFrameCount
        self.hostMonotonicNs = hostMonotonicNs
        self.poseSummary = poseSummary
        self.poseOk = poseOk
        self.videoFPS = videoFPS
        self.lipDepth = lipDepth
        self.mediaPipeZ = mediaPipeZ
        self.blurOk = blurOk
    }
}

private struct TimedMouthFrame: Sendable {
    let timestampNs: UInt64
    let slotNs: UInt64
    let normalized88x88: [Float]
    let poseOk: Bool
    let is3DWarp: Bool
    let blurOk: Bool
    let fusion: Bool
    let lipDepthMM: Float?
    let mediaPipeZ: Float?
    let headPose: SIMD4<Float>?
}

private extension AVSyncDiagnostics {
    mutating func prepareSignals(_ frames: [TimedMouthFrame], diagnostics: Bool) {
        let paired = frames.last?.fusion == true
        if paired || frames.contains(where: { $0.mediaPipeZ != nil }) { mediaPipeZ = [] }
        if paired || frames.contains(where: { $0.lipDepthMM != nil }) {
            lipDepthMM = []
            if diagnostics { headPose = [] }
        }
    }
}

/// Thread-safe timestamped buffer of normalized mouth frames with idle pre-roll and
/// 25 Hz `CLOCK_UPTIME_RAW` resampling + hold-last-frame dropout protection.
public final class UtteranceFrameRecorder: @unchecked Sendable {
    private static let preRollCapacity = 64
    private static let frameIntervalNs: UInt64 = 40_000_000 // 25.0 fps

    private let lock = NSLock()
    private var nextSlotNs: UInt64?
    private var preRoll: [TimedMouthFrame] = []
    private var frames: [TimedMouthFrame] = []
    private var preRollCount = 0
    private var isRecording = false
    /// Invoked outside the lock whenever 5 consecutive live frames are available during recording.
    @LockedCallback public var onFiveFrameWindow: (@Sendable ([[Float]]) -> Void)?

    public func begin(atNs fenceNs: UInt64 = MonotonicClock.nowNs()) {
        lock.lock()
        frames.removeAll(keepingCapacity: true)
        // Seed recent pre-roll frames within 250 ms of the fence so utterance start never drops.
        let floorNs = fenceNs > 250_000_000 ? fenceNs - 250_000_000 : 0
        frames.append(contentsOf: preRoll.filter { $0.timestampNs >= floorNs })
        preRollCount = frames.count
        isRecording = true
        lock.unlock()
    }

    public func end(
        audioStartNs: UInt64,
        audioEndNs _: UInt64,
        targetFrameCount: Int,
        maxHoldSlots: Int = 12
    ) -> (frames: [[Float]], sync: AVSyncDiagnostics) {
        let captured = lock.withLock {
            isRecording = false
            defer { frames = [] }
            return frames
        }
        return Self.alignToGrid(captured, startNs: audioStartNs, count: targetFrameCount, maxHoldSlots: maxHoldSlots,
                                diagnostics: true)
    }

    public func snapshotAligned(
        audioStartNs: UInt64,
        audioEndNs _: UInt64,
        targetFrameCount: Int,
        maxHoldSlots: Int = 12
    ) -> [[Float]] {
        snapshotForDecode(startNs: audioStartNs, count: targetFrameCount, maxHoldSlots: maxHoldSlots,
                          includeDepth: false).frames
    }

    func snapshotForDecode(
        startNs: UInt64, count: Int, maxHoldSlots: Int = 12, includeDepth: Bool
    ) -> (frames: [[Float]], sync: AVSyncDiagnostics) {
        Self.alignToGrid(lock.withLock { frames }, startNs: startNs, count: count,
                         maxHoldSlots: maxHoldSlots, diagnostics: false, includeDepth: includeDepth)
    }

    public func reset() {
        lock.lock()
        isRecording = false
        nextSlotNs = nil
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
        fusion: Bool = false,
        lipDepthMM: Float? = nil,
        mediaPipeZ: Float? = nil,
        headPose: SIMD4<Float>? = nil
    ) -> Int {
        var windowToEmit: [[Float]]?
        var callback: (([[Float]]) -> Void)?
        lock.lock()
        // Both cameras already use FrameRatePacer. Preserve its 25 Hz slots even
        // when a face is missing, and re-anchor when the pacer drops a full slot.
        let slotNs = nextSlotNs.flatMap {
            Self.absDiff(timestampNs, $0) < Self.frameIntervalNs ? $0 : nil
        } ?? timestampNs
        nextSlotNs = slotNs + Self.frameIntervalNs
        if let frame, !frame.isEmpty {
            let entry = TimedMouthFrame(
                timestampNs: timestampNs,
                slotNs: slotNs,
                normalized88x88: frame,
                poseOk: poseOk,
                is3DWarp: is3DWarp,
                blurOk: blurOk,
                fusion: fusion,
                lipDepthMM: lipDepthMM.flatMap(LipDepthSampler.validDisplacement),
                mediaPipeZ: mediaPipeZ,
                headPose: headPose
            )
            preRoll.append(entry)
            if preRoll.count > Self.preRollCapacity {
                preRoll.removeFirst(preRoll.count - Self.preRollCapacity)
            }
            if isRecording, frames.count - preRollCount < LiveCameraCapture.maxFrames {
                frames.append(entry)
                if frames.count >= 5, let handler = onFiveFrameWindow {
                    windowToEmit = frames.suffix(5).map(\.normalized88x88)
                    callback = handler
                }
            }
        }
        let count = max(0, frames.count - preRollCount)
        lock.unlock()
        if let windowToEmit, let callback {
            callback(windowToEmit)
        }
        return count
    }

    private static func alignToGrid(
        _ raw: [TimedMouthFrame],
        startNs: UInt64, count: Int, maxHoldSlots: Int, diagnostics: Bool, includeDepth: Bool = true
    ) -> (frames: [[Float]], sync: AVSyncDiagnostics) {
        let clampedTarget = min(max(0, count), LiveCameraCapture.maxFrames)
        let sorted = raw.sorted { $0.timestampNs < $1.timestampNs }
        guard !sorted.isEmpty, clampedTarget > 0 else {
            return ([], AVSyncDiagnostics(
                startSkewMs: 0, rawFrameCount: sorted.count, resampledFrameCount: 0, heldFrameCount: 0,
                maxInterFrameGapMs: 0, poseOkRatio: 0, warp3DRatio: 0, blurOkRatio: 0
            ))
        }
        var out: [[Float]] = [], cursor = 0, consecutiveHolds = 0, heldCount = 0
        out.reserveCapacity(clampedTarget)
        var sync = AVSyncDiagnostics.zero
        if includeDepth { sync.prepareSignals(sorted, diagnostics: diagnostics) }

        for slot in 0 ..< clampedTarget {
            let center = startNs + UInt64(slot) * frameIntervalNs
            let half = frameIntervalNs / 2
            while cursor < sorted.count, sorted[cursor].slotNs + half < center { cursor += 1 }
            var measured: TimedMouthFrame?
            if cursor < sorted.count, sorted[cursor].slotNs < center + half {
                measured = sorted[cursor]
                out.append(sorted[cursor].normalized88x88)
                cursor += 1
                consecutiveHolds = 0
            } else if let held = out.last, consecutiveHolds < maxHoldSlots {
                out.append(held)
                consecutiveHolds += 1
                heldCount += 1
            } else if let first = sorted.first, slot == 0 {
                out.append(first.normalized88x88)
                heldCount += 1
            } else {
                // Past maxHoldSlots without recovery: stop inventing held frames.
                break
            }
            sync.lipDepthMM?.append(measured?.lipDepthMM)
            sync.mediaPipeZ?.append(measured?.mediaPipeZ)
            sync.headPose?.append(measured?.headPose)
        }
        guard diagnostics else { return (out, sync) }
        let maxGapNs = zip(sorted, sorted.dropFirst()).reduce(UInt64(0)) { best, pair in
            max(best, pair.1.timestampNs - pair.0.timestampNs)
        }
        let startSkewMs = (Double(sorted[0].timestampNs) - Double(startNs)) / 1_000_000
        let denom = Float(sorted.count)
        sync = AVSyncDiagnostics(
            startSkewMs: startSkewMs, rawFrameCount: sorted.count, resampledFrameCount: out.count,
            heldFrameCount: heldCount, maxInterFrameGapMs: Double(maxGapNs) / 1_000_000.0,
            poseOkRatio: Float(sorted.count(where: \.poseOk)) / denom,
            warp3DRatio: Float(sorted.count(where: \.is3DWarp)) / denom,
            blurOkRatio: Float(sorted.count(where: \.blurOk)) / denom,
            lipDepthMM: sync.lipDepthMM, mediaPipeZ: sync.mediaPipeZ, headPose: sync.headPose
        )
        return (out, sync)
    }

    private static func absDiff(_ lhs: UInt64, _ rhs: UInt64) -> UInt64 {
        lhs >= rhs ? (lhs - rhs) : (rhs - lhs)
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
public final class LiveCameraCapture: NSObject, LiveVideoCaptureSource, AVCaptureVideoDataOutputSampleBufferDelegate {
    public static let maxDurationSec: Int = 30
    public static let maxFrames: Int = maxDurationSec * 25 // 750 frames at 25 fps

    public private(set) var selectedCameraID: String
    public private(set) var selectedCameraName: String
    public let includePreviewImage: Bool
    @LockedCallback public var onFrame: (@Sendable (LiveVideoFrame) -> Void)?

    private let candidateDevices: [AVCaptureDevice]
    private let session = AVCaptureSession()
    private let videoQueue = DispatchQueue(label: "mwhisper.live.video", qos: .userInitiated)
    private let mouthCropper = MouthCropper()
    private var zTracker: AcceleratedFaceLandmarkDetector?
    private var framePacer = FrameRatePacer(targetFps: VideoPreprocessor.defaultVideoFPS)
    public let recorder = UtteranceFrameRecorder()
    private let fps = RollingFPS()
    private var configured = false

    public init(cameraQuery: String? = nil, includePreviewImage: Bool) throws {
        let candidates = try Self.selectCameras(matching: cameraQuery)
        candidateDevices = candidates
        selectedCameraID = candidates[0].uniqueID
        selectedCameraName = candidates[0].localizedName
        self.includePreviewImage = includePreviewImage
        super.init()
    }

    deinit {
        stop()
    }

    public static func ensurePermission() async throws {
        guard await AVCaptureDevice.requestAccess(for: .video) else {
            throw LiveCameraCaptureError.permissionDenied
        }
    }

    public static func discoverCameras() -> [AVCaptureDevice] {
        AVCaptureDevice.DiscoverySession(
            deviceTypes: [.builtInWideAngleCamera, .external, .continuityCamera],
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
            + [AVCaptureDevice.default(for: .video)].compactMap(\.self)
            + devices
        var seen = Set<String>()
        let ordered = preferred.filter { seen.insert($0.uniqueID).inserted }
        guard !ordered.isEmpty else {
            throw LiveCameraCaptureError.noCameraAvailable
        }
        return ordered
    }

    public func start() async throws {
        try await Self.ensurePermission()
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
        selectedCameraID = activeDevice.uniqueID
        selectedCameraName = activeDevice.localizedName

        // Best effort: FrameRatePacer guarantees the 25 fps cadence even when this fails or is unsupported.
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

    func setMediaPipeZ(_ enabled: Bool) throws {
        try videoQueue.sync {
            zTracker = enabled ? try AcceleratedFaceLandmarkDetector() : nil
            mouthCropper.reset()
            recorder.reset()
        }
    }

    public func captureOutput(
        _: AVCaptureOutput,
        didOutput sampleBuffer: CMSampleBuffer,
        from _: AVCaptureConnection
    ) {
        let cmTime = CMSampleBufferGetPresentationTimeStamp(sampleBuffer)
        guard cmTime.seconds.isFinite else { return }
        let hostNs = MonotonicClock.cmTimeToUptimeNs(cmTime)
        guard case .emit = framePacer.step(timestampNs: hostNs),
              let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        let onFrame = onFrame
        let preview = includePreviewImage && onFrame != nil
        let crop: MouthCropResult
        let relativeZ: Float?
        if let zTracker {
            do {
                (crop, relativeZ) = try mouthCropper.process(pixelBuffer, detector: zTracker, timestampNs: hostNs,
                                                             includePreview: preview)
            } catch {
                recorder.append(nil, timestampNs: hostNs)
                return
            }
        } else {
            crop = mouthCropper.process(pixelBuffer: pixelBuffer, includePreview: preview)
            relativeZ = nil
        }

        let recordedCount = recorder.append(
            crop.status == .lost ? nil : crop.normalized88x88,
            timestampNs: hostNs,
            poseOk: crop.status == .tracked, mediaPipeZ: relativeZ
        )
        guard let onFrame else { return }
        var cgImage: CGImage?
        if includePreviewImage {
            _ = VTCreateCGImageFromCVPixelBuffer(pixelBuffer, options: nil, imageOut: &cgImage)
        }
        onFrame(LiveVideoFrame(
            cameraImage: cgImage,
            crop: crop,
            recordedFrameCount: recordedCount,
            hostMonotonicNs: hostNs,
            poseSummary: nil,
            poseOk: nil,
            videoFPS: fps.tick(), mediaPipeZ: relativeZ
        ))
    }
}
