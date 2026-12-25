import Accelerate
import AvsrMouthPipeline
import CD435SignalBus
import CoreGraphics
import Darwin
import Foundation
import IOKit
import IOKit.usb
import simd

public enum LiveD435CaptureError: Error, CustomStringConvertible {
    case faceLandmarkerModelNotFound([String])
    case pipelineInitFailed(String)

    public var description: String {
        switch self {
        case let .faceLandmarkerModelNotFound(searched):
            "face_landmarker_ane.task not found (searched: \(searched.joined(separator: ", ")))"
        case let .pipelineInitFailed(detail):
            detail
        }
    }
}

final class TrackedFace: FaceLandmarkDetecting {
    private let detector: FaceLandmarkDetecting
    private(set) var missed = 0
    private(set) var points: [LandmarkPoint] = []
    private var previousCenter: (point: SIMD3<Float>, ns: UInt64)?

    init(_ detector: FaceLandmarkDetecting) { self.detector = detector }

    func reset() {
        missed = 0
        points = []
        previousCenter = nil
    }

    func detect(rgbaData: [UInt8], width: Int, height: Int, timestampMs: Int) throws -> FaceDetectionOutput {
        let result = try detector.detect(rgbaData: rgbaData, width: width, height: height, timestampMs: timestampMs)
        if result.landmarks.isEmpty {
            missed += 1
            if missed > 12 { points = [] }
            previousCenter = nil
        } else {
            points = result.landmarks
            missed = 0
        }
        // Brief dropouts still warp the current image through the last known anchors.
        return FaceDetectionOutput(landmarks: points)
    }

    func isSharp(_ frame: MouthRoiFrame, raw: RawRgbdFrame) -> Bool {
        let gray = vDSP.integerToFloatingPoint(frame.roi96x96Gray, floatingPointType: Float.self)
        var lap = [Float](repeating: 0, count: 96 * 96)
        vDSP_imgfir(gray, 96, 96, [0, 1, 0, 1, -4, 1, 0, 1, 0], &lap, 3, 3)
        let count: Float = 94 * 94
        let mean = vDSP.sum(lap) / count
        let variance = vDSP.sumOfSquares(lap) / count - mean * mean
        let sharp = variance == 0 || variance >= 18
        let intr = raw.intrinsics
        guard missed == 0, points.count > 4, frame.noseDepthM > 0, intr.fx > 1, intr.fy > 1 else {
            previousCenter = nil
            return sharp
        }
        let nose = points[4]
        let ray = SIMD3(
            (nose.x * Float(raw.width) - intr.ppx) / intr.fx,
            (nose.y * Float(raw.height) - intr.ppy) / intr.fy,
            1
        )
        let center = ray * frame.noseDepthM
        defer { previousCenter = (center, raw.hostMonotonicNs) }
        guard let previousCenter, raw.hostMonotonicNs > previousCenter.ns else { return sharp }
        let elapsed = Float(raw.hostMonotonicNs - previousCenter.ns) / 1e9
        return sharp && simd_distance(center, previousCenter.point) <= 0.45 * elapsed
    }
}

public final class LiveD435Capture: LiveVideoCaptureSource {
    public static let deviceID = "realsense-d435i"
    public let selectedCameraID: String = LiveD435Capture.deviceID
    public let selectedCameraName = "Intel RealSense D435i (RGB-D 3D, 25 fps)"
    @LockedCallback public var onFrame: (@Sendable (LiveVideoFrame) -> Void)?

    private let includePreviewImage: Bool
    private let depthOnly: Bool
    private var detail: LipDepthDetail?
    private var baselineMM: Double?
    package func setLipDepthBaseline(_ value: Double?) {
        lock.withLock { baselineMM = value }
    }

    package var lipDepthDetail: LipDepthDetail? {
        get { lock.withLock { detail } }
        set {
            lock.withLock {
                if (detail == nil) != (newValue == nil) { recorder.reset() }
                detail = newValue
                if newValue == nil { baselineMM = nil }
            }
        }
    }

    public var measureLipDepth: Bool { depthOnly || lipDepthDetail != nil }
    private let face: TrackedFace
    private let pipeline: AvsrMouthPipeline
    let trackerTimings: TrackerTimings?
    private var ring: D435FrameRing? { (pipeline.source as? D435FrameRing.Reader)?.ring }
    private let loopGroup = DispatchGroup()
    private let lock = NSLock()
    private var isRunning = false
    private var isPaused = false
    private var useMediaPipeZ = false
    public let recorder = UtteranceFrameRecorder()
    private let fps = RollingFPS()

    public var isStreamAlive: Bool {
        lock.withLock { isRunning && !(ring.map { d435_stopped($0.handle) } ?? false) }
    }

    func setMediaPipeZ(_ enabled: Bool) {
        lock.withLock { useMediaPipeZ = enabled }
        recorder.reset()
    }

    public func setPaused(_ paused: Bool) {
        lock.withLock {
            isPaused = paused
            if let ring { d435_pause(ring.handle, paused) }
        }
        if paused { recorder.reset() } else { fps.reset() }
    }

    public static func isRealSenseConnectedOnUSB() -> Bool {
        guard let matching = IOServiceMatching("IOUSBHostDevice") else { return false }
        var iter: io_iterator_t = 0
        guard IOServiceGetMatchingServices(kIOMainPortDefault, matching, &iter) == KERN_SUCCESS else {
            return false
        }
        defer { IOObjectRelease(iter) }

        while true {
            let service = IOIteratorNext(iter)
            if service == 0 { break }
            defer { IOObjectRelease(service) }

            let vendorObj = IORegistryEntryCreateCFProperty(
                service, "idVendor" as CFString, kCFAllocatorDefault, 0
            )?.takeRetainedValue()
            guard (vendorObj as? NSNumber)?.intValue == 0x8086 else { continue }

            let prodObj = (
                IORegistryEntryCreateCFProperty(service, "USB Product Name" as CFString, kCFAllocatorDefault, 0)
                    ?? IORegistryEntryCreateCFProperty(
                        service,
                        "kUSBProductString" as CFString,
                        kCFAllocatorDefault,
                        0
                    )
            )?.takeRetainedValue()
            if let prodName = prodObj as? String, prodName.lowercased().contains("realsense") {
                return true
            }
        }
        return false
    }

    public static func candidateModelPaths() -> [String] {
        ModelPaths.candidateFaceLandmarkerPaths().map {
            URL(fileURLWithPath: $0).deletingLastPathComponent().appendingPathComponent("face_landmarker_ane.task").path
        }
    }

    public static func resolveFaceLandmarkerModelPath() -> String? {
        let files = FileManager.default
        return candidateModelPaths().first { files.fileExists(atPath: $0) }
    }

    public convenience init(ringPath: String, includePreviewImage: Bool, measureLipDepth: Bool = false) throws {
        try self.init(
            source: D435FrameRing.Reader(path: ringPath),
            includePreviewImage: includePreviewImage,
            measureLipDepth: measureLipDepth
        )
    }

    public convenience init(includePreviewImage: Bool, measureLipDepth: Bool = false) throws {
        guard Self.isRealSenseConnectedOnUSB() else {
            throw LiveD435CaptureError.pipelineInitFailed("RealSense D435i not connected on USB")
        }
        if geteuid() == 0 {
            try self.init(
                source: RealSenseFrameSource(),
                includePreviewImage: includePreviewImage,
                measureLipDepth: measureLipDepth
            )
            return
        }

        let files = FileManager.default
        let dir = files.temporaryDirectory.appendingPathComponent("mw435.\(UUID().uuidString)")
        try files.createDirectory(at: dir, withIntermediateDirectories: false, attributes: [.posixPermissions: 0o700])
        defer { try? files.removeItem(at: dir) }
        let path = dir.appendingPathComponent("capture.ring").path
        let ready = dir.appendingPathComponent("ready").path
        let execPath = Bundle.main.executablePath ?? CommandLine.arguments[0]
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/sudo")
        process.arguments = ["-n", execPath, "d435-stream", "--ring", path, "--ready", ready]
        process.standardInput = FileHandle.nullDevice
        process.standardOutput = FileHandle.nullDevice
        try process.run()
        let deadline = Date().addingTimeInterval(15)
        while !files.fileExists(atPath: ready), process.isRunning, Date() < deadline {
            usleep(50000)
        }
        guard files.fileExists(atPath: ready) else {
            throw LiveD435CaptureError.pipelineInitFailed(
                "D435i helper failed to start. USB capture needs sudo credentials (run 'just live' or 'sudo -v')."
            )
        }
        try self.init(ringPath: path, includePreviewImage: includePreviewImage, measureLipDepth: measureLipDepth)
    }

    private init(source: RgbdFrameSource, includePreviewImage: Bool, measureLipDepth: Bool) throws {
        let detector = try AcceleratedFaceLandmarkDetector()
        trackerTimings = detector.timings
        face = TrackedFace(detector)
        var config = AvsrPipelineConfig()
        config.targetOutputFps = VideoPreprocessor.defaultVideoFPS
        config.poseGatePolicy = .annotateOnly
        config.ringBufferCapacity = 1
        if measureLipDepth {
            config.slabMaxM = 1.5
        }
        pipeline = AvsrMouthPipeline(config: config, source: source, detector: face)
        if measureLipDepth {
            pipeline.setSlabGatingEnabled(config.slabGatingEnabled)
        }
        self.includePreviewImage = includePreviewImage
        depthOnly = measureLipDepth
        detail = measureLipDepth ? .face : nil
    }

    deinit { stop() }

    public func start() throws {
        let thread = Thread(target: self, selector: #selector(captureLoop), object: nil)
        thread.name = "mwhisper.live.d435"
        thread.qualityOfService = .userInitiated
        // MediaPipe and Metal can exceed the default worker stack.
        thread.stackSize = 8 * 1024 * 1024
        try lock.withLock {
            guard !isRunning else { return }
            if let ring {
                guard !d435_stopped(ring.handle) else { throw CaptureError.grabFailed("D435i helper stopped") }
                d435_pause(ring.handle, isPaused)
            }
            isRunning = true
            loopGroup.enter()
            thread.start()
        }
    }

    public func stop() {
        lock.withLock {
            isRunning = false
            if let ring { d435_stop(ring.handle) }
        }
        loopGroup.wait()
        recorder.reset()
    }

    @objc private func captureLoop() {
        defer {
            lock.withLock { isRunning = false }
            if let ring { d435_stop(ring.handle) }
            loopGroup.leave()
        }
        while isStreamAlive {
            if lock.withLock({ isPaused }) {
                face.reset()
                if let ring { _ = d435_read_latest(ring.handle) }
                usleep(50000)
                continue
            }
            do {
                try autoreleasepool {
                    let preview = includePreviewImage && onFrame != nil
                    guard let (raw, step) = try pipeline.step(
                              timeoutMs: 250, captureDiagnostics: preview || measureLipDepth
                          ),
                          step.pacedOut, lock.withLock({ isRunning && !isPaused }) else { return }
                    publish(raw, step)
                }
            } catch {
                if isStreamAlive { fputs("D435i capture error: \(error)\n", stderr) }
                break
            }
        }
    }

    private func publish(_ raw: RawRgbdFrame, _ step: PipelineStepResult) {
        if depthOnly && onFrame == nil { return }
        let frame = step.emittedFrame
        let held = frame != nil && face.missed > 0
        let poseOk = !held && frame?.poseOk == true
        let blurOk = depthOnly || (frame.map { face.isSharp($0, raw: raw) } ?? false)
        let (detail, baseline, useZ) = lock.withLock { (self.detail, baselineMM, useMediaPipeZ) }
        let relativeZ = useZ && !held && frame != nil
            ? LipDepthSampler.mediaPipeZ(face.points, width: raw.width, height: raw.height) : nil
        let lipDepth: LipDepthFrameSample?
        if let detail {
            let diag = step.diagnostics
            let hasLivePose = diag?.hasPose == true
            lipDepth = LipDepthSampler.measure(
                z16: raw.z16Data, z16StrideBytes: raw.z16StrideBytes,
                width: raw.width, height: raw.height, depthScale: raw.depthScale,
                landmarks: diag?.landmarks ?? [], intrinsics: raw.intrinsics, detail: detail,
                landmarksHeld: face.missed != 0, hostMonotonicNs: raw.hostMonotonicNs, hasPose: hasLivePose,
                yawDeg: hasLivePose ? (diag?.yawDeg ?? 0) : 0,
                pitchDeg: hasLivePose ? (diag?.pitchDeg ?? 0) : 0,
                rollDeg: hasLivePose ? (diag?.rollDeg ?? 0) : 0
            )
        } else {
            lipDepth = nil
        }
        let displacement = baseline.flatMap { neutral in lipDepth?.protrusionMM.map { Float($0 - neutral) } }
        let recordedCount = depthOnly ? 0 : recorder.append(
            frame?.tensor88x88, timestampNs: raw.hostMonotonicNs,
            poseOk: poseOk, is3DWarp: frame?.warpMode == .homography3D, blurOk: blurOk,
            fusion: useZ && detail != nil, lipDepthMM: displacement,
            mediaPipeZ: relativeZ, headPose: lipDepth?.headPose
        )
        guard let onFrame else { return }
        let fpsSnapshot = fps.tick()
        let status: MouthTrackingStatus = frame == nil
            ? .lost : (poseOk ? .tracked : .fallback(missedFrames: face.missed))
        var quad: [(x: Double, y: Double)]?
        if let info = step.diagnostics, info.hasQuad3d {
            quad = stride(from: 0, to: 8, by: 2).map {
                (Double(info.quad3dPx[$0]), Double(info.quad3dPx[$0 + 1]))
            }
        }
        let grayscale = frame.map { VideoPreprocessor.centerCrop($0.roi96x96Gray) } ?? MouthCropper.neutralGrayscale
        let crop = MouthCropResult(
            normalized88x88: frame?.tensor88x88 ?? MouthCropper.neutralNormalized,
            grayscale88x88: grayscale,
            quadOverlayPx: quad, status: status, frameWidth: raw.width, frameHeight: raw.height
        )
        onFrame(LiveVideoFrame(
            cameraImage: includePreviewImage ? Self.preview(raw) : nil,
            crop: crop, recordedFrameCount: recordedCount, hostMonotonicNs: raw.hostMonotonicNs,
            poseSummary: Self.formatPoseSummary(frame, blurOk: blurOk, held: held, fps: fpsSnapshot),
            poseOk: poseOk, videoFPS: fpsSnapshot, lipDepth: lipDepth, mediaPipeZ: relativeZ, blurOk: blurOk
        ))
    }

    private static func preview(_ raw: RawRgbdFrame) -> CGImage? {
        let data = Data(bytes: raw.rgbData, count: raw.height * raw.rgbStride)
        guard let provider = CGDataProvider(data: data as CFData) else { return nil }
        return CGImage(
            width: raw.width, height: raw.height, bitsPerComponent: 8, bitsPerPixel: 24,
            bytesPerRow: raw.rgbStride, space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: [],
            provider: provider, decode: nil, shouldInterpolate: true, intent: .defaultIntent
        )
    }

    private static func warpModeLabel(_ warpMode: WarpMode) -> String {
        switch warpMode {
        case .homography3D: "3D"
        case .metricScale2D: "2D-metric"
        case .similarity2D: "2D"
        case .none: "raw"
        }
    }

    private static func formatPoseSummary(
        _ frame: MouthRoiFrame?,
        blurOk: Bool,
        held: Bool,
        fps: Double?
    ) -> String {
        let fpsPart = fps.map { String(format: " · %.1f fps", $0) } ?? ""
        guard let frame else { return "D435i\(fpsPart) · no face" }
        let modeTag = warpModeLabel(frame.warpMode)
        let depthM = frame.planeCenterDepthM
        let depthPart = depthM > 0.01 ? String(format: " · %.0fcm", depthM * 100.0) : ""
        let state = held ? "held" : (frame.poseOk ? (blurOk ? "pose OK" : "blur") : "off-axis")
        return String(
            format: "D435i (%@)%@ · %@ · yaw %+.0f° pitch %+.0f°%@",
            modeTag, fpsPart, state, frame.yawDeg, frame.pitchDeg, depthPart
        )
    }
}
