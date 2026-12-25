import AvsrMouthPipeline
import CD435SignalBus
import CoreAI
import CoreGraphics
import CoreVideo
import Darwin
import Foundation
import IOSurface
import MediaPipeTasksCommon
import MediaPipeTasksVision

public final class AcceleratedFaceLandmarkDetector: FaceLandmarkDetecting {
    private let landmarker: FaceLandmarker
    private let scores: ([LandmarkPoint], Int, Int) throws -> [BlendshapeScore]
    public let activeDelegate = Delegate.npu
    fileprivate let timings = TrackerTimings()

    public init(modelPath: String) throws {
        guard #available(macOS 27, *), Delegate.isNPUAvailable else {
            throw LiveD435CaptureError.pipelineInitFailed("Face tracking requires Apple Neural Engine and macOS 27")
        }
        let url = URL(fileURLWithPath: modelPath).deletingLastPathComponent()
            .appendingPathComponent("face_blendshapes.aimodel")
        scores = try FaceExpressions(url: url).predict
        landmarker = try FaceLandmarker(options: FaceLandmarkerOptions(
            baseOptions: BaseOptions(modelAssetPath: modelPath, delegate: activeDelegate),
            runningMode: .video,
            minFaceDetectionConfidence: 0.3,
            minFacePresenceConfidence: 0.3,
            minTrackingConfidence: 0.3,
            outputFaceBlendshapes: false
        ))
    }

    public func detect(pixelBuffer: CVPixelBuffer, timestampMs: Int) throws -> FaceDetectionOutput {
        try detect(MPImage(pixelBuffer: pixelBuffer), CVPixelBufferGetWidth(pixelBuffer),
                   CVPixelBufferGetHeight(pixelBuffer), timestampMs)
    }

    public func detect(rgbaData: [UInt8], width: Int, height: Int, timestampMs: Int) throws -> FaceDetectionOutput {
        try detect(MPImage(rgbaData: rgbaData, width: width, height: height), width, height, timestampMs)
    }

    private func detect(_ image: MPImage, _ width: Int, _ height: Int, _ time: Int) throws -> FaceDetectionOutput {
        let start = MonotonicClock.nowNs()
        defer { timings.record(MonotonicClock.nowNs() - start) }
        let result = try landmarker.detect(videoFrame: image, timestampInMilliseconds: time)
        guard let face = result.faceLandmarks.first else { return FaceDetectionOutput(landmarks: []) }
        let points = face.map { LandmarkPoint(x: $0.x, y: $0.y, z: $0.z) }
        return try FaceDetectionOutput(landmarks: points, blendshapes: scores(points, width, height))
    }
}

@available(macOS 27, *)
struct FaceExpressions {
    private let function: InferenceFunction

    // MediaPipe face_blendshapes_graph.cc specifies pixel coordinates in this order.
    private static let indices = [
        0, 1, 4, 5, 6, 7, 8, 10, 13, 14, 17, 21, 33, 37, 39, 40, 46, 52,
        53, 54, 55, 58, 61, 63, 65, 66, 67, 70, 78, 80, 81, 82, 84, 87, 88, 91,
        93, 95, 103, 105, 107, 109, 127, 132, 133, 136, 144, 145, 146, 148, 149, 150, 152, 153,
        154, 155, 157, 158, 159, 160, 161, 162, 163, 168, 172, 173, 176, 178, 181, 185, 191, 195,
        197, 234, 246, 249, 251, 263, 267, 269, 270, 276, 282, 283, 284, 285, 288, 291, 293, 295,
        296, 297, 300, 308, 310, 311, 312, 314, 317, 318, 321, 323, 324, 332, 334, 336, 338, 356,
        361, 362, 365, 373, 374, 375, 377, 378, 379, 380, 381, 382, 384, 385, 386, 387, 388, 389,
        390, 397, 398, 400, 402, 405, 409, 415, 454, 466, 468, 469, 470, 471, 472, 473, 474, 475,
        476, 477
    ]
    private static let names = [
        "_neutral", "browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft",
        "browOuterUpRight", "cheekPuff", "cheekSquintLeft", "cheekSquintRight", "eyeBlinkLeft",
        "eyeBlinkRight", "eyeLookDownLeft", "eyeLookDownRight", "eyeLookInLeft", "eyeLookInRight",
        "eyeLookOutLeft", "eyeLookOutRight", "eyeLookUpLeft", "eyeLookUpRight", "eyeSquintLeft",
        "eyeSquintRight", "eyeWideLeft", "eyeWideRight", "jawForward", "jawLeft",
        "jawOpen", "jawRight", "mouthClose", "mouthDimpleLeft", "mouthDimpleRight",
        "mouthFrownLeft", "mouthFrownRight", "mouthFunnel", "mouthLeft", "mouthLowerDownLeft",
        "mouthLowerDownRight", "mouthPressLeft", "mouthPressRight", "mouthPucker", "mouthRight",
        "mouthRollLower", "mouthRollUpper", "mouthShrugLower", "mouthShrugUpper", "mouthSmileLeft",
        "mouthSmileRight", "mouthStretchLeft", "mouthStretchRight", "mouthUpperUpLeft", "mouthUpperUpRight",
        "noseSneerLeft", "noseSneerRight"
    ]

    init(url: URL) throws {
        function = try Self.waitForInference {
            let options = SpecializationOptions(preferredComputeUnitKind: .neuralEngine)
            let model = try await AIModel(contentsOf: url, options: options)
            guard let function = try model.loadFunction(named: "serving_default") else {
                throw LiveD435CaptureError.pipelineInitFailed("Missing blendshape function")
            }
            return function
        }
    }

    func predict(_ points: [LandmarkPoint], width: Int, height: Int) throws -> [BlendshapeScore] {
        guard points.count == 478 else {
            throw LiveD435CaptureError.pipelineInitFailed("Expected 478 face landmarks")
        }
        let coordinates = Self.indices.flatMap { [points[$0].x * Float(width), points[$0].y * Float(height)] }
        return try Self.waitForInference {
            let input = NDArray(scalars: coordinates, shape: [1, 146, 2])
            var outputs = try await function.run(inputs: ["input_points": input])
            guard let name = function.descriptor.outputNames.first,
                  let values = outputs.remove(name)?.ndArray, values.shape == [52] else {
                throw LiveD435CaptureError.pipelineInitFailed("Expected 52 blendshape scores")
            }
            let view = values.view(as: Float.self)
            var scores = [BlendshapeScore]()
            for (index, name) in Self.names.enumerated() {
                scores.append(BlendshapeScore(name: name, score: view[scalarAt: [index]]))
            }
            return scores
        }
    }

    // FaceLandmarkDetecting is synchronous on the capture queue.
    private static func waitForInference<T>(_ run: @escaping () async throws -> T) throws -> T {
        let done = DispatchSemaphore(value: 0)
        var result: Result<T, Error>!
        Task.detached {
            do {
                result = .success(try await run())
            } catch {
                result = .failure(error)
            }
            done.signal()
        }
        done.wait()
        return try result.get()
    }
}

/// Typed PipeWire-inspired mount-point URIs for a RealSense D435i graph.
public enum D435MountURI {
    public static func uri(serial: String = "default", mount: D435MountId) -> String {
        switch mount {
        case D435_MOUNT_CLOCK_MASTER:  return "/d435/\(serial)/clock/master"
        case D435_MOUNT_VIDEO_RGB:     return "/d435/\(serial)/video/rgb"
        case D435_MOUNT_DEPTH_Z16:     return "/d435/\(serial)/depth/z16"
        case D435_MOUNT_DEPTH_ALIGNED: return "/d435/\(serial)/depth/aligned_z16"
        case D435_MOUNT_LANDMARKS_3D:  return "/d435/\(serial)/vision/landmarks_3d"
        case D435_MOUNT_FACE_POSE_3D:  return "/d435/\(serial)/vision/face_pose_3d"
        case D435_MOUNT_LIP_MASK:      return "/d435/\(serial)/vision/lip_mask"
        case D435_MOUNT_MOUTH_ROI_88:  return "/d435/\(serial)/avsr/mouth_roi_88"
        default:                       return "/d435/\(serial)/unknown/\(mount.rawValue)"
        }
    }

    public static func audioURI(deviceUID: String) -> String {
        "/audio/\(deviceUID)/pcm_16k"
    }

    public static func bit(_ mount: D435MountId) -> UInt32 {
        UInt32(1) << UInt32(mount.rawValue)
    }

    public static let defaultAVSRMask: UInt32 =
        bit(D435_MOUNT_CLOCK_MASTER)
        | bit(D435_MOUNT_DEPTH_ALIGNED)
        | bit(D435_MOUNT_LANDMARKS_3D)
        | bit(D435_MOUNT_FACE_POSE_3D)
        | bit(D435_MOUNT_LIP_MASK)
        | bit(D435_MOUNT_MOUTH_ROI_88)

    public static let depthDependentMask: UInt32 =
        bit(D435_MOUNT_DEPTH_ALIGNED)
        | bit(D435_MOUNT_LANDMARKS_3D)
        | bit(D435_MOUNT_FACE_POSE_3D)
        | bit(D435_MOUNT_LIP_MASK)
        | bit(D435_MOUNT_MOUTH_ROI_88)
}

/// Thread-safe subscriber registry enabling lazy activation (0% capture work when mask == 0).
public final class D435MountRegistry: @unchecked Sendable {
    private let lock = NSLock()
    private var refCounts: [UInt32: Int] = [:]

    public init() {}

    @discardableResult
    public func retain(_ mount: D435MountId) -> UInt32 {
        lock.withLock {
            refCounts[mount.rawValue, default: 0] += 1
            return maskLocked()
        }
    }

    @discardableResult
    public func release(_ mount: D435MountId) -> UInt32 {
        lock.withLock {
            let next = max(0, refCounts[mount.rawValue, default: 0] - 1)
            refCounts[mount.rawValue] = next > 0 ? next : nil
            return maskLocked()
        }
    }

    @discardableResult
    public func setMask(_ mask: UInt32) -> UInt32 {
        lock.withLock {
            refCounts.removeAll()
            for id in 1...8 {
                if (mask & (UInt32(1) << UInt32(id))) != 0 {
                    refCounts[UInt32(id)] = 1
                }
            }
            return maskLocked()
        }
    }

    public var activeMask: UInt32 {
        lock.withLock { maskLocked() }
    }

    private func maskLocked() -> UInt32 {
        refCounts.keys.reduce(UInt32(0)) { $0 | (UInt32(1) << $1) }
    }
}

/// Private task-scoped `IOSurface` Mach port helpers (never sets deprecated `kIOSurfaceIsGlobal`).
public enum D435IOSurfacePool {
    public static func createSurface(
        width: Int,
        height: Int,
        pixelFormat: OSType = kCVPixelFormatType_32BGRA,
        bytesPerElement: Int = 4
    ) -> IOSurfaceRef? {
        d435_iosurface_create(
            UInt32(max(1, width)),
            UInt32(max(1, height)),
            pixelFormat,
            UInt32(max(1, bytesPerElement))
        )?.takeRetainedValue()
    }

    public static func exportAndLookup(
        _ surface: IOSurfaceRef,
        use: (IOSurfaceRef) throws -> Void
    ) rethrows -> Bool {
        let port = d435_iosurface_create_port(surface)
        guard port != MACH_PORT_NULL else { return false }
        defer { d435_mach_port_deallocate(port) }
        guard let imported = d435_iosurface_lookup_port(port)?.takeRetainedValue() else { return false }
        try use(imported)
        return true
    }

    /// Zero-copy `CVPixelBuffer` wrapper over UMA `mmap`'d SHM pages (`SCM_RIGHTS` dev-mode fallback).
    public static func wrapUMABytes(
        base: UnsafeMutableRawPointer,
        width: Int,
        height: Int,
        bytesPerRow: Int,
        pixelFormat: OSType = kCVPixelFormatType_24RGB
    ) -> CVPixelBuffer? {
        var pixelBuffer: CVPixelBuffer?
        let status = CVPixelBufferCreateWithBytes(
            kCFAllocatorDefault,
            width,
            height,
            pixelFormat,
            base,
            bytesPerRow,
            nil,
            nil,
            nil,
            &pixelBuffer
        )
        return status == kCVReturnSuccess ? pixelBuffer : nil
    }
}

/// Shared memory layout for the `Node 0` (`UID 0`) -> `MWhisperLive.app` capture ring.
public struct D435CaptureShmLayout: Sendable {
    public static let ringCapacity: Int = 4
    public static let headerBytes: Int = MemoryLayout<D435SpscRingHeader>.stride // 384
    public static let slotMetaBytes: Int = MemoryLayout<D435RawCaptureSlotMeta>.stride // 128
    public static let defaultColorWidth: Int = 1280
    public static let defaultColorHeight: Int = 720
    public static let rgbOffset: Int = 128

    public let colorWidth: Int
    public let colorHeight: Int
    public let rgbBytes: Int
    public let alignedZ16Offset: Int
    public let alignedZ16Bytes: Int
    public let slotStrideBytes: Int
    public let totalBytes: Int

    public init(colorWidth: Int = defaultColorWidth, colorHeight: Int = defaultColorHeight) {
        self.colorWidth = colorWidth
        self.colorHeight = colorHeight
        self.rgbBytes = colorWidth * colorHeight * 3
        let z16Off = Self.alignUp(Self.rgbOffset + rgbBytes, to: 16)
        self.alignedZ16Offset = z16Off
        self.alignedZ16Bytes = colorWidth * colorHeight * 2
        let rawSlot = z16Off + alignedZ16Bytes
        self.slotStrideBytes = Self.alignUp(rawSlot, to: 16_384)
        self.totalBytes = Self.alignUp(Self.headerBytes + Self.ringCapacity * slotStrideBytes, to: 16_384)
    }

    public func slotOffset(_ slotIndex: Int) -> Int {
        Self.headerBytes + slotIndex * slotStrideBytes
    }

    private static func alignUp(_ value: Int, to alignment: Int) -> Int {
        ((value + alignment - 1) / alignment) * alignment
    }
}

/// Slim (< 256 B) output summary emitted by unprivileged `Node 1..4` (`D435VisionGraphProcessor`).
/// Full binary C slot buffers (`12 KB` landmarks, `16 KB` lip mask, `40 KB` mouth ROI) live
/// persistently on the heap inside `D435VisionGraphProcessor` so stack frames stay tiny.
public struct D435VisionGraphOutput: Sendable {
    public let clockMeta: D435ClockAndQualityMeta
    public let facePose3D: D435FacePose3DSlot?
    public let hasLandmarks3D: Bool
    public let hasLipMask: Bool
    public let hasEmittedMouthRoi88: Bool
    public let emittedTensor88x88: [Float]?
    public let lipAperture3DM: Float
    public let lipWidth3DM: Float
    public let lipProtrusionDzM: Float
    public let roi96x96Gray: [UInt8]?
    public let previewImage: CGImage?
    public let hasRoi: Bool
    public let heldFromPreviousQuad: Bool
    public let warpMode: WarpMode
    public let frameWidth: Int
    public let frameHeight: Int
}

/// Minimal `UID 0` RealSense producer (`Node 0`): performs USB capture + `rs2::align(COLOR)` only,
/// writing into an unlinked `0600` SHM SPSC ring shared via `AF_UNIX` `SCM_RIGHTS`.
/// Zero MediaPipe, OpenCV 3D math, or preview downsampling run inside root.
public enum D435CaptureNode0 {
    public static func run(controlSocketPath: String, readyFilePath: String? = nil) -> Int32 {
        signal(SIGPIPE, SIG_IGN)
        func fail(_ message: String) -> Int32 {
            fputs("ERROR: \(message)\n", stderr)
            fflush(stderr)
            return 1
        }

        let listenFd = d435_unix_listen(controlSocketPath)
        guard listenFd >= 0 else {
            return fail("failed to bind control socket \(controlSocketPath): \(String(cString: strerror(errno)))")
        }
        defer {
            Darwin.close(listenFd)
            unlink(controlSocketPath)
        }

        var config = AvsrPipelineConfig()
        config.targetOutputFps = VideoPreprocessor.defaultVideoFPS
        config.emitterEnabled = true
        config.slabGatingEnabled = true
        config.poseGatePolicy = .annotateOnly

        let source: RealSenseFrameSource
        do {
            source = try RealSenseFrameSource(config: config)
        } catch {
            return fail("\(error)")
        }

        let layout = D435CaptureShmLayout(colorWidth: config.colorWidth, colorHeight: config.colorHeight)
        var mappedBytes: Int = 0
        var baseAddr: UnsafeMutableRawPointer?
        let shmFd = d435_shm_create_unlinked(layout.totalBytes, &mappedBytes, &baseAddr)
        guard shmFd >= 0, let arena = baseAddr else {
            return fail("failed to allocate unlinked SHM ring: \(String(cString: strerror(errno)))")
        }
        defer {
            d435_shm_unmap(arena, mappedBytes)
            Darwin.close(shmFd)
        }

        let ringHdr = arena.assumingMemoryBound(to: D435SpscRingHeader.self)
        guard d435_spsc_init(ringHdr, UInt32(D435CaptureShmLayout.ringCapacity), UInt32(layout.slotStrideBytes)) == 0 else {
            return fail("failed to initialize SPSC ring header")
        }

        if let readyPath = readyFilePath {
            do {
                try Data("OK\n".utf8).write(to: URL(fileURLWithPath: readyPath), options: .atomic)
            } catch {
                return fail("failed to write ready file \(readyPath): \(error.localizedDescription)")
            }
        }

        let clientFd = d435_unix_accept_verified(listenFd, controlSocketPath)
        guard clientFd >= 0 else {
            return fail("failed to accept verified client on \(controlSocketPath): \(String(cString: strerror(errno)))")
        }
        defer { Darwin.close(clientFd) }

        var pod = D435FormatPod(
            magic: D435_POD_MAGIC,
            mount_id: D435_MOUNT_VIDEO_RGB.rawValue,
            pixel_format: 0x5247_4238, // 'RGB8'
            width: UInt32(config.colorWidth),
            height: UInt32(config.colorHeight),
            stride_bytes: UInt32(config.colorWidth * 3),
            fps_num: UInt32(config.captureFps),
            fps_den: 1,
            pool_slot_count: UInt32(D435CaptureShmLayout.ringCapacity),
            transport_kind: D435_TRANSPORT_SCM_RIGHTS_SHM.rawValue,
            depth_scale_m: 0.001,
            fx: 0, fy: 0, ppx: 0, ppy: 0,
            reserved: 0
        )
        guard d435_send_fd_with_pod(clientFd, shmFd, &pod, UInt64(mappedBytes)) == 0 else {
            return fail("failed to transfer SHM FD via SCM_RIGHTS")
        }

        var activeMountMask = D435MountURI.defaultAVSRMask
        var frameSeq: UInt64 = 0
        var prevColorMs: Double?
        var prevHostNs: UInt64?
        var rateDiff: Double = 0
        var emitterOn = config.emitterEnabled

        while true {
            var ctrl = D435CtrlMsg()
            // Idle at 0% capture/CPU burn when all downstream mounts are unlinked (paused).
            let pollTimeoutMs: Int32 = activeMountMask == 0 ? 250 : 0
            let ctrlRc = d435_recv_ctrl(clientFd, &ctrl, pollTimeoutMs)
            if ctrlRc == 0 {
                switch D435CtrlMsgType(rawValue: ctrl.type) {
                case D435_CTRL_SUBSCRIBE:
                    activeMountMask = ctrl.arg0
                case D435_CTRL_SET_EMITTER:
                    emitterOn = source.setEmitterEnabled(ctrl.arg0 != 0)
                case D435_CTRL_SET_SLAB:
                    source.setSlabGatingEnabled(
                        ctrl.arg0 != 0,
                        slabMinM: ctrl.f0,
                        slabMaxM: ctrl.f1,
                        holeClosePx: Int(ctrl.arg1)
                    )
                case D435_CTRL_SHUTDOWN:
                    return 0
                default:
                    break
                }
                continue
            } else if ctrlRc < 0 {
                return 0 // Peer closed socket; exit cleanly without cross-UID signals.
            }

            if activeMountMask == 0 { continue }

            do {
                guard let raw = try source.grabFrame(timeoutMs: 250) else { continue }
                let slotIdx = d435_spsc_acquire_write_slot(ringHdr)
                if slotIdx < 0 {
                    // Never block libusb ingestion: drop when all 4 pool slots are pinned.
                    continue
                }

                let copyW = min(raw.width, layout.colorWidth)
                let copyH = min(raw.height, layout.colorHeight)
                let dstRgbStride = copyW * 3
                let dstZ16Stride = copyW * 2
                let needDepth = (activeMountMask & D435MountURI.depthDependentMask) != 0

                let slotBase = arena.advanced(by: layout.slotOffset(Int(slotIdx)))
                let rgbDst = slotBase.advanced(by: D435CaptureShmLayout.rgbOffset)
                if raw.rgbStride == dstRgbStride {
                    memcpy(rgbDst, raw.rgbData, copyH * dstRgbStride)
                } else {
                    for y in 0..<copyH {
                        memcpy(rgbDst.advanced(by: y * dstRgbStride), raw.rgbData.advanced(by: y * raw.rgbStride), dstRgbStride)
                    }
                }

                var hasAlignedZ16: UInt32 = 0
                if needDepth, let z16Src = raw.z16Data {
                    let z16Dst = slotBase.advanced(by: layout.alignedZ16Offset)
                    let srcBytes = UnsafeRawPointer(z16Src)
                    if raw.z16StrideBytes == dstZ16Stride {
                        memcpy(z16Dst, srcBytes, copyH * dstZ16Stride)
                    } else {
                        for y in 0..<copyH {
                            memcpy(z16Dst.advanced(by: y * dstZ16Stride), srcBytes.advanced(by: y * raw.z16StrideBytes), dstZ16Stride)
                        }
                    }
                    hasAlignedZ16 = 1
                }

                var exposureProxyMs: Float = 16.0
                if let pc = prevColorMs, let ph = prevHostNs, raw.hostMonotonicNs > ph {
                    let dtHostMs = Double(raw.hostMonotonicNs - ph) / 1_000_000.0
                    let dtHwMs = raw.colorTimestampMs - pc
                    if dtHostMs > 1.0 && dtHwMs > 1.0 && dtHwMs < 500.0 {
                        let instant = (dtHwMs / dtHostMs) - 1.0
                        rateDiff = 0.9 * rateDiff + 0.1 * instant
                        exposureProxyMs = Float(min(100.0, max(1.0, dtHwMs)))
                    }
                }
                prevColorMs = raw.colorTimestampMs
                prevHostNs = raw.hostMonotonicNs

                frameSeq &+= 1
                var qFlags: UInt32 = 0
                if raw.timestampDomainMismatch { qFlags |= D435_QFLAG_TS_MISMATCH.rawValue }
                if emitterOn { qFlags |= D435_QFLAG_EMITTER_ON.rawValue }

                let meta = D435RawCaptureSlotMeta(
                    meta: D435ClockAndQualityMeta(
                        frame_seq: frameSeq,
                        host_uptime_ns: raw.hostMonotonicNs,
                        hw_color_ts_ms: raw.colorTimestampMs,
                        hw_depth_ts_ms: raw.depthTimestampMs,
                        rate_diff: rateDiff,
                        ts_domain_color: raw.colorTimestampDomain.rawValue,
                        ts_domain_depth: raw.depthTimestampDomain.rawValue,
                        quality_flags: qFlags,
                        exposure_ms: exposureProxyMs,
                        lip_velocity_mps: 0,
                        roi_sharpness_lap_var: 0
                    ),
                    width: UInt32(copyW),
                    height: UInt32(copyH),
                    rgb_stride: UInt32(dstRgbStride),
                    z16_stride_bytes: UInt32(dstZ16Stride),
                    depth_scale: raw.depthScale,
                    fx: raw.intrinsics.fx,
                    fy: raw.intrinsics.fy,
                    ppx: raw.intrinsics.ppx,
                    ppy: raw.intrinsics.ppy,
                    foreground_ratio: raw.foregroundRatio,
                    rgb_offset: UInt32(D435CaptureShmLayout.rgbOffset),
                    rgb_bytes: UInt32(copyH * dstRgbStride),
                    aligned_z16_offset: UInt32(layout.alignedZ16Offset),
                    aligned_z16_bytes: UInt32(copyH * dstZ16Stride),
                    has_aligned_z16: hasAlignedZ16,
                    active_mount_mask: activeMountMask
                )
                slotBase.storeBytes(of: meta, as: D435RawCaptureSlotMeta.self)
                d435_spsc_publish_write(ringHdr)
            } catch {
                fputs("D435i Node 0 error: \(error.localizedDescription)\n", stderr)
                fflush(stderr)
                return 1
            }
        }
    }
}

/// Unprivileged `Node 1..4` graph processor transforming RGB-D frames into:
/// - `/clock/master`
/// - `/vision/landmarks_3d` (478 metric 3D pts + 52 blendshapes + lip aperture/width/protrusion)
/// - `/vision/face_pose_3d` (SVD plane normal, yaw/pitch/roll, 3D quad)
/// - `/vision/lip_mask` (128x128 semantic mask: bg, rigid skin, lip tissue, oral cavity, Z16 hole)
/// - `/avsr/mouth_roi_88` (25.0 fps normalized tensor + subject-blur gating + quad dropout hold)
///
/// All large C slot structs (`12 KB`, `16 KB`, `40 KB`) are heap-allocated once and mutated
/// strictly in-place so `process(...)` uses minimal stack even under 544 KB GCD worker threads.
public final class D435VisionGraphProcessor {
    static let mouthRoiTensorOffset = 64
    static let mouthRoiTensorBytes = 88 * 88 * 4
    static let mouthRoiGrayOffset = 64 + 88 * 88 * 4
    private static let landmarksXYZOffset = 64
    private static let landmarksUVOffset = 64 + 478 * 4 * 4
    private static let landmarksBlendshapesOffset = 64 + 478 * 4 * 4 + 478 * 2 * 4
    private static let lipMaskBytesOffset = 64

    private static let outerLipIndices = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146]
    private static let innerLipIndices = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95]
    private static let cheekIndices = [50, 280, 205, 425]
    private static let maxQuadHoldFrames = 12

    public let config: AvsrPipelineConfig
    public let landmarksSlotPtr: UnsafeMutablePointer<D435Landmarks3DSlot>
    public let lipMaskSlotPtr: UnsafeMutablePointer<D435LipMaskSlot>
    public let mouthRoiSlotPtr: UnsafeMutablePointer<D435MouthRoi88Slot>

    var trackerTimings: TrackerTimings? { (detector as? AcceleratedFaceLandmarkDetector)?.timings }
    private let detector: FaceLandmarkDetecting
    private let geometry: MouthGeometryEngine
    private var pacer: FrameRatePacer
    private var clockTracker = SensorClockTracker()

    private var detectionPixelBuffer: CVPixelBuffer?
    private var detectionWidth = 0
    private var detectionHeight = 0
    private var rgbaScratch: [UInt8] = []
    private var lastFrameNs: UInt64?
    private var prevLipCenter3D: (x: Float, y: Float, z: Float)?
    private var lastValidQuad3D: [Float]?
    private var missedTrackingFrames: Int = 0
    private var seq: UInt64 = 0

    public init(config: AvsrPipelineConfig, detector: FaceLandmarkDetecting) {
        self.config = config
        self.detector = detector
        self.geometry = MouthGeometryEngine(config: config)
        self.pacer = FrameRatePacer(targetFps: config.targetOutputFps, sourceFps: Double(config.captureFps))

        self.landmarksSlotPtr = .allocate(capacity: 1)
        memset(self.landmarksSlotPtr, 0, MemoryLayout<D435Landmarks3DSlot>.stride)
        self.lipMaskSlotPtr = .allocate(capacity: 1)
        memset(self.lipMaskSlotPtr, 0, MemoryLayout<D435LipMaskSlot>.stride)
        self.mouthRoiSlotPtr = .allocate(capacity: 1)
        memset(self.mouthRoiSlotPtr, 0, MemoryLayout<D435MouthRoi88Slot>.stride)
    }

    deinit {
        landmarksSlotPtr.deallocate()
        lipMaskSlotPtr.deallocate()
        mouthRoiSlotPtr.deallocate()
    }

    public func reset() {
        geometry.reset()
        clockTracker.reset()
        lastFrameNs = nil
        prevLipCenter3D = nil
        lastValidQuad3D = nil
        missedTrackingFrames = 0
    }

    public func process(
        rgb: UnsafePointer<UInt8>,
        width: Int,
        height: Int,
        rgbStride: Int,
        z16: UnsafePointer<UInt16>?,
        z16StrideBytes: Int,
        depthScale: Float,
        intrinsics: CameraIntrinsics?,
        hostUptimeNs: UInt64,
        colorTimestampMs: Double,
        depthTimestampMs: Double,
        colorDomain: TimestampDomain,
        depthDomain: TimestampDomain,
        emitterEnabled: Bool,
        rateDiff: Double = 0,
        exposureMs: Float = 16.0,
        activeMountMask: UInt32
    ) throws -> D435VisionGraphOutput? {
        guard activeMountMask != 0, width > 0, height > 0 else { return nil }

        seq &+= 1
        let dtSec: Float
        if let prev = lastFrameNs, hostUptimeNs > prev {
            dtSec = Float(min(0.5, Double(hostUptimeNs - prev) / 1_000_000_000.0))
        } else {
            dtSec = Float(1.0 / max(1.0, Double(config.captureFps)))
        }
        lastFrameNs = hostUptimeNs

        var qFlags: UInt32 = 0
        if colorDomain != depthDomain { qFlags |= D435_QFLAG_TS_MISMATCH.rawValue }
        if emitterEnabled { qFlags |= D435_QFLAG_EMITTER_ON.rawValue }

        let wantsPreview = (activeMountMask & D435MountURI.bit(D435_MOUNT_VIDEO_RGB)) != 0
        let wantsVision = (activeMountMask & D435MountURI.depthDependentMask) != 0

        let previewCG: CGImage? = wantsPreview
            ? Self.makeRGBCGImage(data: Data(bytes: rgb, count: height * rgbStride), width: width, height: height, stride: rgbStride)
            : nil

        guard wantsVision else {
            let meta = D435ClockAndQualityMeta(
                frame_seq: seq,
                host_uptime_ns: hostUptimeNs,
                hw_color_ts_ms: colorTimestampMs,
                hw_depth_ts_ms: depthTimestampMs,
                rate_diff: rateDiff,
                ts_domain_color: colorDomain.rawValue,
                ts_domain_depth: depthDomain.rawValue,
                quality_flags: qFlags | D435_QFLAG_BLUR_OK.rawValue,
                exposure_ms: exposureMs,
                lip_velocity_mps: 0,
                roi_sharpness_lap_var: 0
            )
            return D435VisionGraphOutput(
                clockMeta: meta,
                facePose3D: nil,
                hasLandmarks3D: false,
                hasLipMask: false,
                hasEmittedMouthRoi88: false,
                emittedTensor88x88: nil,
                lipAperture3DM: 0,
                lipWidth3DM: 0,
                lipProtrusionDzM: 0,
                roi96x96Gray: nil,
                previewImage: previewCG,
                hasRoi: false,
                heldFromPreviousQuad: false,
                warpMode: .none,
                frameWidth: width,
                frameHeight: height
            )
        }

        // Node 1+2: Zero-copy IOSurface CVPixelBuffer path for Metal/NPU FaceLandmarker.
        let mpTsMs = clockTracker.nextTimestampMs(colorTimestampMs: colorTimestampMs, hostMonotonicNs: hostUptimeNs)
        let detection: FaceDetectionOutput
        if let accelerated = detector as? AcceleratedFaceLandmarkDetector,
           let pb = ensureDetectionPixelBuffer(width: width, height: height) {
            CVPixelBufferLockBaseAddress(pb, [])
            if let base = CVPixelBufferGetBaseAddress(pb)?.assumingMemoryBound(to: UInt8.self) {
                let stride = CVPixelBufferGetBytesPerRow(pb)
                _ = d435_fill_slab_bgra(
                    rgb,
                    Int32(width),
                    Int32(height),
                    Int32(rgbStride),
                    z16,
                    Int32(z16StrideBytes),
                    depthScale,
                    config.slabMinM,
                    config.slabMaxM,
                    config.slabGatingEnabled ? 1 : 0,
                    base,
                    Int32(stride)
                )
            }
            CVPixelBufferUnlockBaseAddress(pb, [])
            // Offset by +1 so warmup frame at timestamp 0 never collides with live VIDEO mode.
            detection = try accelerated.detect(pixelBuffer: pb, timestampMs: mpTsMs + 1)
        } else {
            let neededRGBA = width * height * 4
            if rgbaScratch.count != neededRGBA {
                rgbaScratch = [UInt8](repeating: 0, count: neededRGBA)
            }
            rgbaScratch.withUnsafeMutableBufferPointer { dst in
                guard let base = dst.baseAddress else { return }
                _ = MouthGeometryEngine.buildDetectionRGBA(
                    rgb: rgb,
                    width: width,
                    height: height,
                    rgbStride: rgbStride,
                    z16: z16,
                    z16StrideBytes: z16StrideBytes,
                    depthScale: depthScale,
                    slabMinM: config.slabMinM,
                    slabMaxM: config.slabMaxM,
                    slabGatingEnabled: config.slabGatingEnabled,
                    holeClosePx: config.holeClosePx,
                    outRGBA: base
                )
            }
            detection = try detector.detect(rgbaData: rgbaScratch, width: width, height: height, timestampMs: mpTsMs)
        }

        let effectiveIntr = intrinsics.flatMap { $0.fx > 1.0 ? $0 : nil }
        let geom = geometry.process(
            rgb: rgb,
            width: width,
            height: height,
            rgbStride: rgbStride,
            z16: z16,
            z16StrideBytes: z16StrideBytes,
            depthScale: depthScale,
            intrinsics: effectiveIntr,
            landmarks: detection.landmarks,
            dtSec: dtSec,
            capturePlaneSampleMask: false
        )
        var r = geom.result
        let hasRoiRaw = r.has_roi != 0
        let poseOk = r.pose_ok != 0
        let warpMode = WarpMode(rawValue: r.warp_mode) ?? .none
        let quadArr = withUnsafeBytes(of: &r.quad_3d_px) { Array($0.bindMemory(to: Float.self)) }
        let planeNormal = r.plane_normal

        if poseOk { qFlags |= D435_QFLAG_POSE_OK.rawValue }
        if warpMode == .homography3D { qFlags |= D435_QFLAG_WARP_3D.rawValue }

        var roi96 = geom.roi96x96Gray
        var tensor88 = geom.tensor88x88
        var effectiveHasRoi = hasRoiRaw
        var heldFromPrev = false

        if hasRoiRaw && r.has_quad_3d != 0 && quadArr.count == 8 {
            lastValidQuad3D = quadArr
            missedTrackingFrames = 0
        } else if !hasRoiRaw, let heldQuad = lastValidQuad3D, missedTrackingFrames < Self.maxQuadHoldFrames {
            // Re-warp live RGB through the held 3D quad instead of injecting blank neutral-gray frames.
            missedTrackingFrames += 1
            let rewarped = Self.warpQuadTo96And88(
                rgb: rgb,
                width: width,
                height: height,
                rgbStride: rgbStride,
                quadPx: heldQuad,
                mean: config.normMean,
                std: config.normStd
            )
            roi96 = rewarped.roi96
            tensor88 = rewarped.tensor88
            effectiveHasRoi = true
            heldFromPrev = true
        } else if !hasRoiRaw {
            lastValidQuad3D = nil
            missedTrackingFrames += 1
        }

        // Compute ROI sharpness (3x3 Laplacian variance) — valid subject-motion blur proxy.
        let lapVar: Float = effectiveHasRoi && roi96.count == 96 * 96
            ? roi96.withUnsafeBufferPointer { $0.baseAddress.map(d435_laplacian_variance_96x96) ?? 0 }
            : 0

        let (hasLandmarks3D, lipVelMps, apertureM, widthM, protrusionM) = populateLandmarksSlot(
            landmarks: detection.landmarks,
            blendshapes: detection.blendshapes,
            z16: z16,
            z16StrideBytes: z16StrideBytes,
            depthScale: depthScale,
            intrinsics: effectiveIntr,
            width: width,
            height: height,
            dtSec: dtSec
        )

        // Subject-motion blur check (NOT stationary-camera BMI055 IMU).
        let blurOk = lipVelMps <= 0.45 && (lapVar == 0 || lapVar >= 18.0)
        if blurOk { qFlags |= D435_QFLAG_BLUR_OK.rawValue }

        let meta = D435ClockAndQualityMeta(
            frame_seq: seq,
            host_uptime_ns: hostUptimeNs,
            hw_color_ts_ms: colorTimestampMs,
            hw_depth_ts_ms: depthTimestampMs,
            rate_diff: rateDiff,
            ts_domain_color: colorDomain.rawValue,
            ts_domain_depth: depthDomain.rawValue,
            quality_flags: qFlags,
            exposure_ms: exposureMs,
            lip_velocity_mps: lipVelMps,
            roi_sharpness_lap_var: lapVar
        )

        if hasLandmarks3D {
            landmarksSlotPtr.pointee.meta = meta
        }

        // Node 3: 3D face pose (192 B) + semantic 128x128 lip/depth mask in-place on heap.
        var poseSlot = D435FacePose3DSlot()
        poseSlot.meta = meta
        poseSlot.yaw_deg = r.yaw_deg
        poseSlot.pitch_deg = r.pitch_deg
        poseSlot.roll_deg = r.roll_deg
        poseSlot.plane_normal = (planeNormal.0, planeNormal.1, planeNormal.2)
        poseSlot.plane_center_z_m = r.plane_center_z_m
        poseSlot.plane_inlier_count = r.plane_inlier_count
        let quadTupleSource = heldFromPrev ? (lastValidQuad3D ?? quadArr) : quadArr
        if quadTupleSource.count == 8 {
            poseSlot.quad_3d_px = (
                quadTupleSource[0], quadTupleSource[1], quadTupleSource[2], quadTupleSource[3],
                quadTupleSource[4], quadTupleSource[5], quadTupleSource[6], quadTupleSource[7]
            )
        }
        poseSlot.warp_mode = UInt8(truncatingIfNeeded: warpMode.rawValue)
        poseSlot.pose_ok = poseOk ? 1 : 0

        let wantsLipMask = (activeMountMask & D435MountURI.bit(D435_MOUNT_LIP_MASK)) != 0
        let hasLipMask = wantsLipMask && !detection.landmarks.isEmpty && populateLipMaskSlot(
            meta: meta,
            landmarks: detection.landmarks,
            z16: z16,
            z16StrideBytes: z16StrideBytes,
            depthScale: depthScale,
            width: width,
            height: height,
            planeCenterZ: r.plane_center_z_m
        )

        // Node 4: 25.0 fps paced /avsr/mouth_roi_88 slot written in-place on heap.
        let pacing = pacer.step(timestampNs: hostUptimeNs)
        var emittedTensor: [Float]?
        var hasEmitted = false
        if case .emit = pacing, effectiveHasRoi, tensor88.count == 88 * 88 {
            let allowPose = config.poseGatePolicy == .annotateOnly || poseOk || heldFromPrev
            if allowPose {
                mouthRoiSlotPtr.pointee.meta = meta
                let rawDst = UnsafeMutableRawPointer(mouthRoiSlotPtr)
                tensor88.withUnsafeBytes { src in
                    if let srcBase = src.baseAddress {
                        memcpy(rawDst.advanced(by: Self.mouthRoiTensorOffset), srcBase, Self.mouthRoiTensorBytes)
                    }
                }
                if let gray88 = Self.centerCrop96To88(roi96) {
                    gray88.withUnsafeBytes { src in
                        if let srcBase = src.baseAddress {
                            memcpy(rawDst.advanced(by: Self.mouthRoiGrayOffset), srcBase, src.count)
                        }
                    }
                }
                emittedTensor = tensor88
                hasEmitted = true
            }
        }

        return D435VisionGraphOutput(
            clockMeta: meta,
            facePose3D: poseSlot,
            hasLandmarks3D: hasLandmarks3D,
            hasLipMask: hasLipMask,
            hasEmittedMouthRoi88: hasEmitted,
            emittedTensor88x88: emittedTensor,
            lipAperture3DM: apertureM,
            lipWidth3DM: widthM,
            lipProtrusionDzM: protrusionM,
            roi96x96Gray: effectiveHasRoi ? roi96 : nil,
            previewImage: previewCG,
            hasRoi: effectiveHasRoi,
            heldFromPreviousQuad: heldFromPrev,
            warpMode: warpMode,
            frameWidth: width,
            frameHeight: height
        )
    }

    private func ensureDetectionPixelBuffer(width: Int, height: Int) -> CVPixelBuffer? {
        if let existing = detectionPixelBuffer, detectionWidth == width, detectionHeight == height {
            return existing
        }
        var pb: CVPixelBuffer?
        let attrs: [String: Any] = [
            kCVPixelBufferIOSurfacePropertiesKey as String: [:] as [String: Any],
            kCVPixelBufferMetalCompatibilityKey as String: true,
        ]
        guard CVPixelBufferCreate(
            kCFAllocatorDefault,
            width,
            height,
            kCVPixelFormatType_32BGRA,
            attrs as CFDictionary,
            &pb
        ) == kCVReturnSuccess else {
            return nil
        }
        detectionPixelBuffer = pb
        detectionWidth = width
        detectionHeight = height
        return pb
    }

    private func populateLandmarksSlot(
        landmarks: [LandmarkPoint],
        blendshapes: [BlendshapeScore],
        z16: UnsafePointer<UInt16>?,
        z16StrideBytes: Int,
        depthScale: Float,
        intrinsics: CameraIntrinsics?,
        width: Int,
        height: Int,
        dtSec: Float
    ) -> (hasLandmarks: Bool, lipVelocityMps: Float, apertureM: Float, widthM: Float, protrusionM: Float) {
        guard !landmarks.isEmpty else {
            prevLipCenter3D = nil
            return (false, 0, 0, 0, 0)
        }

        let rawBase = UnsafeMutableRawPointer(landmarksSlotPtr)
        let xyzOut = rawBase.advanced(by: Self.landmarksXYZOffset).assumingMemoryBound(to: Float.self)
        let uvOut = rawBase.advanced(by: Self.landmarksUVOffset).assumingMemoryBound(to: Float.self)
        let bsOut = rawBase.advanced(by: Self.landmarksBlendshapesOffset).assumingMemoryBound(to: Float.self)

        let count = min(478, landmarks.count)
        for i in 0..<count {
            let lm = landmarks[i]
            uvOut[i * 2] = lm.x
            uvOut[i * 2 + 1] = lm.y

            let px = min(width - 1, max(0, Int((lm.x * Float(width)).rounded())))
            let py = min(height - 1, max(0, Int((lm.y * Float(height)).rounded())))

            let metricZ: Float? = z16.flatMap { ptr in
                Self.medianSlabDepth3x3(
                    z16: ptr,
                    strideBytes: z16StrideBytes,
                    depthScale: depthScale,
                    width: width,
                    height: height,
                    cx: px,
                    cy: py,
                    slabMinM: config.slabMinM,
                    slabMaxM: config.slabMaxM
                )
            }
            if let z = metricZ, let intr = intrinsics {
                xyzOut[i * 4] = (Float(px) - intr.ppx) * z / intr.fx
                xyzOut[i * 4 + 1] = (Float(py) - intr.ppy) * z / intr.fy
                xyzOut[i * 4 + 2] = z
                xyzOut[i * 4 + 3] = 1.0
            } else {
                xyzOut[i * 4] = lm.x
                xyzOut[i * 4 + 1] = lm.y
                xyzOut[i * 4 + 2] = lm.z
                xyzOut[i * 4 + 3] = 0.25
            }
        }

        func pt3(_ idx: Int) -> (x: Float, y: Float, z: Float, valid: Float)? {
            guard idx < count else { return nil }
            let o = idx * 4
            return (xyzOut[o], xyzOut[o + 1], xyzOut[o + 2], xyzOut[o + 3])
        }
        func dist3(_ a: Int, _ b: Int) -> Float {
            guard let pa = pt3(a), let pb = pt3(b), pa.valid > 0.5, pb.valid > 0.5 else { return 0 }
            let dx = pa.x - pb.x, dy = pa.y - pb.y, dz = pa.z - pb.z
            return sqrtf(dx * dx + dy * dy + dz * dz)
        }

        let apertureM = dist3(13, 14)
        let widthM = dist3(61, 291)
        var protrusionM: Float = 0

        let cheekZs = Self.cheekIndices.compactMap { idx -> Float? in
            guard let p = pt3(idx), p.valid > 0.5 else { return nil }
            return p.z
        }
        let lipPts = Self.outerLipIndices.compactMap { idx -> (x: Float, y: Float, z: Float)? in
            guard let p = pt3(idx), p.valid > 0.5 else { return nil }
            return (p.x, p.y, p.z)
        }
        var lipVelMps: Float = 0
        if !lipPts.isEmpty {
            let inv = 1.0 / Float(lipPts.count)
            let center = (
                x: lipPts.reduce(0) { $0 + $1.x } * inv,
                y: lipPts.reduce(0) { $0 + $1.y } * inv,
                z: lipPts.reduce(0) { $0 + $1.z } * inv
            )
            if let prev = prevLipCenter3D, dtSec > 1e-4 {
                let dx = center.x - prev.x, dy = center.y - prev.y, dz = center.z - prev.z
                lipVelMps = sqrtf(dx * dx + dy * dy + dz * dz) / dtSec
            }
            prevLipCenter3D = center
            if !cheekZs.isEmpty {
                let lipZMed = lipPts.map(\.z).sorted()[lipPts.count / 2]
                let cheekZMed = cheekZs.sorted()[cheekZs.count / 2]
                protrusionM = lipZMed - cheekZMed
            }
        } else {
            prevLipCenter3D = nil
        }

        landmarksSlotPtr.pointee.lip_aperture_3d_m = apertureM
        landmarksSlotPtr.pointee.lip_width_3d_m = widthM
        landmarksSlotPtr.pointee.lip_protrusion_dz_m = protrusionM

        let bsCount = min(52, blendshapes.count)
        for i in 0..<bsCount { bsOut[i] = blendshapes[i].score }
        if bsCount < 52 {
            for i in bsCount..<52 { bsOut[i] = 0 }
        }
        return (true, lipVelMps, apertureM, widthM, protrusionM)
    }

    private func populateLipMaskSlot(
        meta: D435ClockAndQualityMeta,
        landmarks: [LandmarkPoint],
        z16: UnsafePointer<UInt16>?,
        z16StrideBytes: Int,
        depthScale: Float,
        width: Int,
        height: Int,
        planeCenterZ: Float
    ) -> Bool {
        let outerPoly = Self.outerLipIndices.compactMap { idx -> (Float, Float)? in
            guard idx < landmarks.count else { return nil }
            return (landmarks[idx].x * Float(width), landmarks[idx].y * Float(height))
        }
        let innerPoly = Self.innerLipIndices.compactMap { idx -> (Float, Float)? in
            guard idx < landmarks.count else { return nil }
            return (landmarks[idx].x * Float(width), landmarks[idx].y * Float(height))
        }
        guard outerPoly.count >= 6 else { return false }

        lipMaskSlotPtr.pointee.meta = meta
        let maskOut = UnsafeMutableRawPointer(lipMaskSlotPtr)
            .advanced(by: Self.lipMaskBytesOffset)
            .assumingMemoryBound(to: UInt8.self)

        let minX = outerPoly.map(\.0).min() ?? 0
        let maxX = outerPoly.map(\.0).max() ?? Float(width)
        let minY = outerPoly.map(\.1).min() ?? 0
        let maxY = outerPoly.map(\.1).max() ?? Float(height)
        let span = max(maxX - minX, maxY - minY, 24) * 2.2
        let cx = 0.5 * (minX + maxX)
        let cy = 0.5 * (minY + maxY)
        let x0 = cx - 0.5 * span
        let y0 = cy - 0.5 * span
        let refZ = planeCenterZ > 0.05 ? planeCenterZ : 0.45

        for my in 0..<128 {
            let py = y0 + (Float(my) + 0.5) / 128.0 * span
            let iy = min(height - 1, max(0, Int(py.rounded())))
            for mx in 0..<128 {
                let px = x0 + (Float(mx) + 0.5) / 128.0 * span
                let ix = min(width - 1, max(0, Int(px.rounded())))
                let outIdx = my * 128 + mx

                var zM: Float = 0
                if let z16 {
                    let row = UnsafeRawPointer(z16).advanced(by: iy * z16StrideBytes).assumingMemoryBound(to: UInt16.self)
                    zM = Float(row[ix]) * depthScale
                    if row[ix] == 0 {
                        maskOut[outIdx] = UInt8(D435_MASK_Z16_HOLE.rawValue)
                        continue
                    }
                    if zM < config.slabMinM || zM > config.slabMaxM {
                        maskOut[outIdx] = UInt8(D435_MASK_BG.rawValue)
                        continue
                    }
                }

                if innerPoly.count >= 6 && Self.pointInPolygon(px, py, innerPoly) {
                    maskOut[outIdx] = (zM > 0 && zM > refZ + 0.005)
                        ? UInt8(D435_MASK_ORAL_CAVITY.rawValue)
                        : UInt8(D435_MASK_LIP_TISSUE.rawValue)
                } else if Self.pointInPolygon(px, py, outerPoly) {
                    maskOut[outIdx] = UInt8(D435_MASK_LIP_TISSUE.rawValue)
                } else if zM == 0 || abs(zM - refZ) <= 0.06 {
                    maskOut[outIdx] = UInt8(D435_MASK_RIGID_SKIN.rawValue)
                } else {
                    maskOut[outIdx] = UInt8(D435_MASK_BG.rawValue)
                }
            }
        }
        return true
    }

    private static func pointInPolygon(_ x: Float, _ y: Float, _ poly: [(Float, Float)]) -> Bool {
        var inside = false
        var j = poly.count - 1
        for i in 0..<poly.count {
            let (xi, yi) = poly[i]
            let (xj, yj) = poly[j]
            let intersects = ((yi > y) != (yj > y)) && (x < (xj - xi) * (y - yi) / ((yj - yi) + 1e-6) + xi)
            if intersects { inside.toggle() }
            j = i
        }
        return inside
    }

    private static func medianSlabDepth3x3(
        z16: UnsafePointer<UInt16>,
        strideBytes: Int,
        depthScale: Float,
        width: Int,
        height: Int,
        cx: Int,
        cy: Int,
        slabMinM: Float,
        slabMaxM: Float
    ) -> Float? {
        var samples: [Float] = []
        samples.reserveCapacity(9)
        for dy in -1...1 {
            let y = cy + dy
            guard y >= 0 && y < height else { continue }
            let row = UnsafeRawPointer(z16).advanced(by: y * strideBytes).assumingMemoryBound(to: UInt16.self)
            for dx in -1...1 {
                let x = cx + dx
                guard x >= 0 && x < width else { continue }
                let raw = row[x]
                if raw == 0 { continue }
                let m = Float(raw) * depthScale
                if m >= slabMinM && m <= slabMaxM {
                    samples.append(m)
                }
            }
        }
        guard !samples.isEmpty else { return nil }
        samples.sort()
        return samples[samples.count / 2]
    }

    private static func warpQuadTo96And88(
        rgb: UnsafePointer<UInt8>,
        width: Int,
        height: Int,
        rgbStride: Int,
        quadPx: [Float],
        mean: Float,
        std: Float
    ) -> (roi96: [UInt8], tensor88: [Float]) {
        var roi96 = [UInt8](repeating: 0, count: 96 * 96)
        let tl = (quadPx[0], quadPx[1]), tr = (quadPx[2], quadPx[3])
        let br = (quadPx[4], quadPx[5]), bl = (quadPx[6], quadPx[7])
        for y in 0..<96 {
            let v = (Float(y) + 0.5) / 96.0
            for x in 0..<96 {
                let u = (Float(x) + 0.5) / 96.0
                let topX = tl.0 + u * (tr.0 - tl.0), topY = tl.1 + u * (tr.1 - tl.1)
                let botX = bl.0 + u * (br.0 - bl.0), botY = bl.1 + u * (br.1 - bl.1)
                let sx = max(0, min(width - 1, Int((topX + v * (botX - topX)).rounded())))
                let sy = max(0, min(height - 1, Int((topY + v * (botY - topY)).rounded())))
                let p = rgb.advanced(by: sy * rgbStride + sx * 3)
                let gray = (0.299 * Float(p[0]) + 0.587 * Float(p[1]) + 0.114 * Float(p[2])).rounded()
                roi96[y * 96 + x] = UInt8(max(0, min(255, gray)))
            }
        }
        var tensor88 = [Float](repeating: 0, count: 88 * 88)
        let inv255: Float = 1.0 / 255.0
        let invStd: Float = 1.0 / std
        for y in 0..<88 {
            for x in 0..<88 {
                tensor88[y * 88 + x] = (Float(roi96[(y + 4) * 96 + (x + 4)]) * inv255 - mean) * invStd
            }
        }
        return (roi96, tensor88)
    }

    static func centerCrop96To88(_ roi96: [UInt8]) -> [UInt8]? {
        guard roi96.count == 96 * 96 else { return nil }
        var out = [UInt8](repeating: 0, count: 88 * 88)
        for y in 0..<88 {
            let srcStart = (y + 4) * 96 + 4
            out.replaceSubrange((y * 88)..<(y * 88 + 88), with: roi96[srcStart..<(srcStart + 88)])
        }
        return out
    }

    static func makeRGBCGImage(data: Data, width: Int, height: Int, stride: Int) -> CGImage? {
        guard !data.isEmpty, width > 0, height > 0, stride >= width * 3 else { return nil }
        guard let provider = CGDataProvider(data: data as CFData) else { return nil }
        return CGImage(
            width: width,
            height: height,
            bitsPerComponent: 8,
            bitsPerPixel: 24,
            bytesPerRow: stride,
            space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue),
            provider: provider,
            decode: nil,
            shouldInterpolate: true,
            intent: .defaultIntent
        )
    }
}
