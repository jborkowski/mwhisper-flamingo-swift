import AvsrMouthPipeline
import CD435SignalBus
import CoreGraphics
import Darwin
import Foundation
import IOKit
import IOKit.usb

public enum LiveD435CaptureError: Error, CustomStringConvertible {
    case faceLandmarkerModelNotFound([String])
    case pipelineInitFailed(String)

    public var description: String {
        switch self {
        case .faceLandmarkerModelNotFound(let searched):
            return "face_landmarker_ane.task not found (searched: \(searched.joined(separator: ", ")))"
        case .pipelineInitFailed(let detail):
            return detail
        }
    }
}

/// Captures RGB-D frames from Intel RealSense D435i through the PipeWire-inspired
/// macOS signal graph: minimal `UID 0` `Node 0` (`mwhisper d435-stream --ctrl-sock`)
/// sends an unlinked `0600` SHM SPSC ring over `AF_UNIX` `SCM_RIGHTS`, while unprivileged
/// `Node 1..4` run inside `MWhisperLive.app` with lazy mount activation.
public final class LiveD435Capture: RecordingCaptureSource {
    public static let deviceID = "realsense-d435i"
    public let selectedCameraID: String = LiveD435Capture.deviceID
    public let selectedCameraName = "Intel RealSense D435i (RGB-D 3D, 25 fps)"
    public var onFrame: ((LiveVideoFrame) -> Void)?

    private enum Transport {
        case direct(source: RealSenseFrameSource)
        case shmClient(
            ctrlFd: Int32,
            shmFd: Int32,
            arena: UnsafeMutableRawPointer,
            mappedBytes: Int,
            layout: D435CaptureShmLayout,
            process: Process?,
            tempDir: URL?
        )
    }

    private let includePreviewImage: Bool
    private let graph: D435VisionGraphProcessor
    var trackerTimings: TrackerTimings? { graph.trackerTimings }
    private let mounts = D435MountRegistry()
    private let transport: Transport
    private var workerThread: Thread?
    private let loopGroup = DispatchGroup()
    private let lock = NSLock()

    private var isRunning = false
    private var isPaused = false
    private var streamEnded = false
    public let recorder = UtteranceFrameRecorder()
    private let fps = RollingFPS()

    public var isStreamAlive: Bool {
        lock.withLock { isRunning && !streamEnded }
    }

    public var activeMountMask: UInt32 {
        mounts.activeMask
    }

    public func setPaused(_ paused: Bool) {
        let newMask = paused ? 0 : desiredMountMask()
        mounts.setMask(newMask)
        lock.withLock { isPaused = paused }
        sendSubscribe(mask: newMask)
        if paused {
            recorder.reset()
        } else {
            fps.reset()
        }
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

            let vendorObj = IORegistryEntryCreateCFProperty(service, "idVendor" as CFString, kCFAllocatorDefault, 0)?.takeRetainedValue()
            guard (vendorObj as? NSNumber)?.intValue == 0x8086 else { continue }

            let prodObj = (
                IORegistryEntryCreateCFProperty(service, "USB Product Name" as CFString, kCFAllocatorDefault, 0)
                    ?? IORegistryEntryCreateCFProperty(service, "kUSBProductString" as CFString, kCFAllocatorDefault, 0)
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
        let fm = FileManager.default
        return candidateModelPaths().first { fm.fileExists(atPath: $0) }
    }

    public convenience init(controlSocketPath: String, includePreviewImage: Bool) throws {
        try self.init(
            controlSocketPath: controlSocketPath,
            includePreviewImage: includePreviewImage,
            process: nil,
            tempDir: nil
        )
    }

    public convenience init(includePreviewImage: Bool) throws {
        guard Self.isRealSenseConnectedOnUSB() else {
            throw LiveD435CaptureError.pipelineInitFailed("RealSense D435i not connected on USB")
        }

        if geteuid() == 0 {
            let (config, detector) = try Self.makeUnprivilegedGraphComponents()
            let source = try RealSenseFrameSource(config: config)
            self.init(
                includePreviewImage: includePreviewImage,
                graph: D435VisionGraphProcessor(config: config, detector: detector),
                transport: .direct(source: source)
            )
            return
        }

        // Spawn minimal `UID 0` Node 0 helper over a short 0700 AF_UNIX socket (sun_path <= 104).
        let fm = FileManager.default
        let sockDir = URL(fileURLWithPath: "/tmp/mw435.\(UUID().uuidString.prefix(8))")
        try fm.createDirectory(at: sockDir, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
        let sockPath = sockDir.appendingPathComponent("ctrl.sock").path
        let readyPath = sockDir.appendingPathComponent("ready").path

        let execPath = Bundle.main.executablePath ?? CommandLine.arguments[0]
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: "/usr/bin/sudo")
        proc.arguments = ["-n", execPath, "d435-stream", "--ctrl-sock", sockPath, "--ready", readyPath]
        let stderrPipe = Pipe()
        proc.standardError = stderrPipe
        proc.standardInput = FileHandle.nullDevice
        proc.standardOutput = FileHandle.nullDevice

        do {
            try proc.run()
        } catch {
            try? fm.removeItem(at: sockDir)
            throw LiveD435CaptureError.pipelineInitFailed("Failed to launch sudo d435-stream helper: \(error.localizedDescription)")
        }

        let deadline = Date().addingTimeInterval(15.0)
        while !fm.fileExists(atPath: readyPath) && proc.isRunning && Date() < deadline {
            usleep(50_000)
        }
        guard fm.fileExists(atPath: readyPath) else {
            let errData = (try? stderrPipe.fileHandleForReading.readToEnd()) ?? Data()
            let errText = String(data: errData, encoding: .utf8)?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
            try? fm.removeItem(at: sockDir)
            if errText.lowercased().contains("password") {
                throw LiveD435CaptureError.pipelineInitFailed(
                    "D435i USB capture needs sudo credentials (run 'just live' or 'sudo -v')"
                )
            }
            throw LiveD435CaptureError.pipelineInitFailed(errText.isEmpty ? "D435i helper failed to start" : errText)
        }

        try self.init(
            controlSocketPath: sockPath,
            includePreviewImage: includePreviewImage,
            process: proc,
            tempDir: sockDir
        )
    }

    private init(
        controlSocketPath: String,
        includePreviewImage: Bool,
        process: Process?,
        tempDir: URL?
    ) throws {
        let (config, detector) = try Self.makeUnprivilegedGraphComponents()
        let ctrlFd = d435_unix_connect(controlSocketPath)
        guard ctrlFd >= 0 else {
            if let tempDir { try? FileManager.default.removeItem(at: tempDir) }
            throw LiveD435CaptureError.pipelineInitFailed(
                "Failed to connect to D435i control socket '\(controlSocketPath)': \(String(cString: strerror(errno)))"
            )
        }

        var shmFd: Int32 = -1
        var pod = D435FormatPod()
        var mappedBytes: UInt64 = 0
        guard d435_recv_fd_with_pod(ctrlFd, &shmFd, &pod, &mappedBytes) == 0,
              shmFd >= 0,
              mappedBytes > 0,
              let arena = d435_shm_map_fd(shmFd, Int(mappedBytes)) else {
            Darwin.close(ctrlFd)
            if shmFd >= 0 { Darwin.close(shmFd) }
            if let tempDir { try? FileManager.default.removeItem(at: tempDir) }
            throw LiveD435CaptureError.pipelineInitFailed("D435i SHM SCM_RIGHTS handshake failed")
        }

        let layout = D435CaptureShmLayout(colorWidth: Int(pod.width), colorHeight: Int(pod.height))
        self.includePreviewImage = includePreviewImage
        self.graph = D435VisionGraphProcessor(config: config, detector: detector)
        self.transport = .shmClient(
            ctrlFd: ctrlFd,
            shmFd: shmFd,
            arena: arena,
            mappedBytes: Int(mappedBytes),
            layout: layout,
            process: process,
            tempDir: tempDir
        )
        self.mounts.setMask(desiredMountMask())
    }

    private init(
        includePreviewImage: Bool,
        graph: D435VisionGraphProcessor,
        transport: Transport
    ) {
        self.includePreviewImage = includePreviewImage
        self.graph = graph
        self.transport = transport
        self.mounts.setMask(desiredMountMask())
    }

    deinit {
        stop()
    }

    public func start() throws {
        let alreadyRunning = lock.withLock {
            defer { isRunning = true }
            return isRunning
        }
        if alreadyRunning { return }
        sendSubscribe(mask: mounts.activeMask)

        loopGroup.enter()
        let thread = Thread { [weak self] in
            defer { self?.loopGroup.leave() }
            guard let self else { return }
            defer { self.lock.withLock { self.streamEnded = true } }
            switch self.transport {
            case .direct(let source):
                self.runDirectLoop(source: source)
            case .shmClient(_, _, let arena, _, let layout, _, _):
                self.runShmClientLoop(arena: arena, layout: layout)
            }
        }
        thread.name = "mwhisper.live.d435"
        thread.qualityOfService = .userInitiated
        // Dedicated 8 MB stack avoids macOS GCD's 544 KB worker stack limit during MediaPipe/Metal calls.
        thread.stackSize = 8 * 1024 * 1024
        lock.withLock { workerThread = thread }
        thread.start()
    }

    public func stop() {
        let wasRunning = lock.withLock {
            defer { isRunning = false }
            return isRunning
        }
        recorder.reset()

        if case .shmClient(let ctrlFd, _, _, _, _, _, _) = transport {
            var shutdown = D435CtrlMsg(
                magic: D435_CTRL_MAGIC,
                type: D435_CTRL_SHUTDOWN.rawValue,
                arg0: 0, arg1: 0, f0: 0, f1: 0, reserved: 0
            )
            _ = d435_send_ctrl(ctrlFd, &shutdown)
        }
        if wasRunning { loopGroup.wait() }
        lock.withLock { workerThread = nil }

        if case .shmClient(let ctrlFd, let shmFd, let arena, let mappedBytes, _, let proc, let tempDir) = transport {
            d435_shm_unmap(arena, mappedBytes)
            Darwin.close(shmFd)
            Darwin.close(ctrlFd)
            if let proc {
                let deadline = Date().addingTimeInterval(2.0)
                while proc.isRunning && Date() < deadline {
                    usleep(20_000)
                }
            }
            if let tempDir {
                try? FileManager.default.removeItem(at: tempDir)
            }
        }
    }

    private func desiredMountMask() -> UInt32 {
        includePreviewImage
            ? (D435MountURI.defaultAVSRMask | D435MountURI.bit(D435_MOUNT_VIDEO_RGB))
            : D435MountURI.defaultAVSRMask
    }

    private func sendSubscribe(mask: UInt32) {
        if case .shmClient(let ctrlFd, _, _, _, _, _, _) = transport {
            var msg = D435CtrlMsg(
                magic: D435_CTRL_MAGIC,
                type: D435_CTRL_SUBSCRIBE.rawValue,
                arg0: mask, arg1: 0, f0: 0, f1: 0, reserved: 0
            )
            _ = d435_send_ctrl(ctrlFd, &msg)
        }
    }

    private func shouldContinue() -> Bool {
        lock.withLock { isRunning }
    }

    private func runShmClientLoop(arena: UnsafeMutableRawPointer, layout: D435CaptureShmLayout) {
        let ringHdr = arena.assumingMemoryBound(to: D435SpscRingHeader.self)
        var skipped: UInt32 = 0

        while shouldContinue() {
            let mask = mounts.activeMask
            if mask == 0 {
                usleep(20_000)
                continue
            }
            let slotIdx = d435_spsc_peek_latest_read_slot(ringHdr, &skipped)
            if slotIdx < 0 {
                usleep(2_000)
                continue
            }

            let slotBase = arena.advanced(by: layout.slotOffset(Int(slotIdx)))
            let meta = slotBase.load(as: D435RawCaptureSlotMeta.self)
            let rgbPtr = slotBase.advanced(by: Int(meta.rgb_offset)).assumingMemoryBound(to: UInt8.self)
            let z16Ptr: UnsafePointer<UInt16>? = meta.has_aligned_z16 != 0
                ? UnsafePointer(slotBase.advanced(by: Int(meta.aligned_z16_offset)).assumingMemoryBound(to: UInt16.self))
                : nil
            let intr: CameraIntrinsics? = meta.fx > 1.0
                ? CameraIntrinsics(
                    fx: meta.fx, fy: meta.fy, ppx: meta.ppx, ppy: meta.ppy,
                    width: Int(meta.width), height: Int(meta.height)
                )
                : nil

            do {
                let out = try graph.process(
                    rgb: rgbPtr,
                    width: Int(meta.width),
                    height: Int(meta.height),
                    rgbStride: Int(meta.rgb_stride),
                    z16: z16Ptr,
                    z16StrideBytes: Int(meta.z16_stride_bytes),
                    depthScale: meta.depth_scale,
                    intrinsics: intr,
                    hostUptimeNs: meta.meta.host_uptime_ns,
                    colorTimestampMs: meta.meta.hw_color_ts_ms,
                    depthTimestampMs: meta.meta.hw_depth_ts_ms,
                    colorDomain: TimestampDomain(rawValue: meta.meta.ts_domain_color) ?? .unknown,
                    depthDomain: TimestampDomain(rawValue: meta.meta.ts_domain_depth) ?? .unknown,
                    emitterEnabled: (meta.meta.quality_flags & D435_QFLAG_EMITTER_ON.rawValue) != 0,
                    rateDiff: meta.meta.rate_diff,
                    exposureMs: meta.meta.exposure_ms,
                    activeMountMask: mask
                )
                d435_spsc_release_read(ringHdr)
                if let out { publish(out) }
            } catch {
                d435_spsc_release_read(ringHdr)
                fputs("D435i graph error: \(error.localizedDescription)\n", stderr)
                fflush(stderr)
                break
            }
        }
    }

    private func runDirectLoop(source: RealSenseFrameSource) {
        while shouldContinue() {
            let mask = mounts.activeMask
            if mask == 0 {
                usleep(20_000)
                continue
            }
            do {
                guard let raw = try source.grabFrame(timeoutMs: 250) else { continue }
                if let out = try graph.process(
                    rgb: raw.rgbData,
                    width: raw.width,
                    height: raw.height,
                    rgbStride: raw.rgbStride,
                    z16: raw.z16Data,
                    z16StrideBytes: raw.z16StrideBytes,
                    depthScale: raw.depthScale,
                    intrinsics: raw.intrinsics.fx > 1.0 ? raw.intrinsics : nil,
                    hostUptimeNs: raw.hostMonotonicNs,
                    colorTimestampMs: raw.colorTimestampMs,
                    depthTimestampMs: raw.depthTimestampMs,
                    colorDomain: raw.colorTimestampDomain,
                    depthDomain: raw.depthTimestampDomain,
                    emitterEnabled: raw.emitterEnabled,
                    activeMountMask: mask
                ) {
                    publish(out)
                }
            } catch {
                fputs("D435i capture error: \(error.localizedDescription)\n", stderr)
                fflush(stderr)
                break
            }
        }
    }

    private func publish(_ out: D435VisionGraphOutput) {
        guard !lock.withLock({ isPaused }) else { return }
        let poseOk = (out.clockMeta.quality_flags & D435_QFLAG_POSE_OK.rawValue) != 0
        let blurOk = (out.clockMeta.quality_flags & D435_QFLAG_BLUR_OK.rawValue) != 0
        let is3D = out.warpMode == .homography3D
        let lipApertureM = out.lipAperture3DM
        let tensorFloats = out.emittedTensor88x88
        let recordedCount = recorder.append(
            tensorFloats,
            timestampNs: out.clockMeta.host_uptime_ns,
            poseOk: poseOk,
            is3DWarp: is3D,
            blurOk: blurOk,
            lipApertureM: lipApertureM
        )

        let fpsSnapshot = fps.tick()
        let yaw = out.facePose3D?.yaw_deg ?? 0
        let pitch = out.facePose3D?.pitch_deg ?? 0
        let depthM = out.facePose3D?.plane_center_z_m ?? 0
        let status: MouthTrackingStatus = !out.hasRoi
            ? .lost
            : (out.heldFromPreviousQuad ? .fallback(missedFrames: 1) : (poseOk ? .tracked : .fallback(missedFrames: 0)))

        var quadOverlay: [(x: Double, y: Double)]?
        if var pose = out.facePose3D, out.hasRoi {
            let quad = withUnsafeBytes(of: &pose.quad_3d_px) { Array($0.bindMemory(to: Float.self)) }
            if quad.contains(where: { $0 != 0 }) {
                quadOverlay = stride(from: 0, to: 8, by: 2).map { (x: Double(quad[$0]), y: Double(quad[$0 + 1])) }
            }
        }

        let crop = MouthCropResult(
            normalized88x88: tensorFloats ?? MouthCropper.neutralNormalized,
            grayscale88x88: out.roi96x96Gray.flatMap(D435VisionGraphProcessor.centerCrop96To88) ?? MouthCropper.neutralGrayscale,
            roi: nil,
            status: status,
            frameWidth: out.frameWidth,
            frameHeight: out.frameHeight
        )
        onFrame?(LiveVideoFrame(
            cameraImage: out.previewImage,
            crop: crop,
            recordedFrameCount: recordedCount,
            hostMonotonicNs: out.clockMeta.host_uptime_ns,
            quadOverlayPx: quadOverlay,
            poseSummary: Self.formatPoseSummary(
                hasRoi: out.hasRoi,
                poseOk: poseOk,
                blurOk: blurOk,
                held: out.heldFromPreviousQuad,
                warpMode: out.warpMode,
                yawDeg: yaw,
                pitchDeg: pitch,
                depthM: depthM,
                fps: fpsSnapshot
            ),
            poseOk: out.hasRoi ? poseOk : false,
            videoFPS: fpsSnapshot,
            yawDeg: out.hasRoi ? yaw : nil,
            pitchDeg: out.hasRoi ? pitch : nil,
            noseDepthM: out.hasRoi ? depthM : nil,
            warpModeLabel: Self.warpModeLabel(out.warpMode),
            blurOk: blurOk,
            lipApertureM: lipApertureM
        ))
    }

    private static func makeUnprivilegedGraphComponents() throws -> (AvsrPipelineConfig, AcceleratedFaceLandmarkDetector) {
        guard let modelPath = resolveFaceLandmarkerModelPath() else {
            throw LiveD435CaptureError.faceLandmarkerModelNotFound(candidateModelPaths())
        }
        var config = AvsrPipelineConfig()
        config.targetOutputFps = VideoPreprocessor.defaultVideoFPS
        config.emitterEnabled = true
        config.slabGatingEnabled = true
        config.poseGatePolicy = .annotateOnly
        do {
            let detector = try AcceleratedFaceLandmarkDetector(modelPath: modelPath)
            print("Vision Landmarker: Apple Neural Engine (478 landmarks, 52 blendshapes)")
            fflush(stdout)
            return (config, detector)
        } catch {
            throw LiveD435CaptureError.pipelineInitFailed(error.localizedDescription)
        }
    }

    private static func warpModeLabel(_ warpMode: WarpMode) -> String {
        switch warpMode {
        case .homography3D: return "3D"
        case .metricScale2D: return "2D-metric"
        case .similarity2D: return "2D"
        case .none: return "raw"
        }
    }

    private static func formatPoseSummary(
        hasRoi: Bool,
        poseOk: Bool,
        blurOk: Bool,
        held: Bool,
        warpMode: WarpMode,
        yawDeg: Float,
        pitchDeg: Float,
        depthM: Float,
        fps: Double?
    ) -> String {
        let fpsPart = fps.map { String(format: " · %.1f fps", $0) } ?? ""
        guard hasRoi else { return "D435i\(fpsPart) · no face" }
        let modeTag = warpModeLabel(warpMode)
        let depthPart = depthM > 0.01 ? String(format: " · %.0fcm", depthM * 100.0) : ""
        let state = held ? "held" : (poseOk ? (blurOk ? "pose OK" : "blur") : "off-axis")
        return String(format: "D435i (%@)%@ · %@ · yaw %+.0f° pitch %+.0f°%@", modeTag, fpsPart, state, yawDeg, pitchDeg, depthPart)
    }
}
