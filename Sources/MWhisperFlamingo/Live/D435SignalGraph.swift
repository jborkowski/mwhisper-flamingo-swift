import AvsrMouthPipeline
import CD435SignalBus
import CoreVideo
import Darwin
import Foundation
import MediaPipeTasksCommon
import MediaPipeTasksVision

public final class AcceleratedFaceLandmarkDetector: FaceLandmarkDetecting {
    private let landmarker: FaceLandmarker
    public let activeDelegate = Delegate.npu
    let timings = TrackerTimings()

    convenience init() throws {
        guard let path = LiveD435Capture.resolveFaceLandmarkerModelPath() else {
            throw LiveD435CaptureError.faceLandmarkerModelNotFound(LiveD435Capture.candidateModelPaths())
        }
        try self.init(modelPath: path)
    }

    public init(modelPath: String) throws {
        guard #available(macOS 27, *), Delegate.isNPUAvailable else {
            throw LiveD435CaptureError.pipelineInitFailed("Face tracking requires Apple Neural Engine and macOS 27")
        }
        landmarker = try FaceLandmarker(options: FaceLandmarkerOptions(
            baseOptions: BaseOptions(modelAssetPath: modelPath, delegate: activeDelegate),
            runningMode: .video,
            minFaceDetectionConfidence: 0.3,
            minFacePresenceConfidence: 0.3,
            minTrackingConfidence: 0.3,
            outputFaceBlendshapes: false
        ))
    }

    public func detect(rgbaData: [UInt8], width: Int, height: Int, timestampMs: Int) throws -> FaceDetectionOutput {
        try detect(MPImage(rgbaData: rgbaData, width: width, height: height), timestampMs: timestampMs)
    }

    func detect(_ buffer: CVPixelBuffer, timestampNs: UInt64) throws -> [LandmarkPoint] {
        try detect(MPImage(pixelBuffer: buffer), timestampMs: Int(timestampNs / 1_000_000)).landmarks
    }

    private func detect(_ image: MPImage, timestampMs: Int) throws -> FaceDetectionOutput {
        let start = MonotonicClock.nowNs()
        defer { timings.record(MonotonicClock.nowNs() - start) }
        let result = try landmarker.detect(videoFrame: image, timestampInMilliseconds: timestampMs)
        let points = result.faceLandmarks.first?.map { LandmarkPoint(x: $0.x, y: $0.y, z: $0.z) }
        return FaceDetectionOutput(landmarks: points ?? [])
    }
}

final class D435FrameRing {
    private static let width = AvsrPipelineConfig().colorWidth
    private static let height = AvsrPipelineConfig().colorHeight
    private static let pixels = width * height
    private static let rgbOffset = MemoryLayout<D435FrameHeader>.stride
    private static let depthOffset = rgbOffset + pixels * 3

    let handle: OpaquePointer

    init(path: String, producer: Bool) throws {
        let user = geteuid() == 0 ? ProcessInfo.processInfo.environment["SUDO_UID"].flatMap(uid_t.init) ?? 0 : geteuid()
        guard let ring = d435_open(path, Self.depthOffset + Self.pixels * 2, producer, user) else {
            throw LiveD435CaptureError
                .pipelineInitFailed("Cannot \(producer ? "create" : "open") D435i frame ring at \(path)")
        }
        handle = ring
    }

    deinit { d435_close(handle) }

    func write(_ raw: RawRgbdFrame) throws {
        guard raw.width == Self.width, raw.height == Self.height,
              raw.rgbStride >= Self.width * 3, raw.z16StrideBytes >= Self.width * 2,
              let depth = raw.z16Data, let slot = d435_write_slot(handle)
        else {
            throw CaptureError.grabFailed("Unexpected RGB-D frame layout")
        }

        let intr = raw.intrinsics
        let header = D435FrameHeader(
            host_ns: raw.hostMonotonicNs, color_ms: raw.colorTimestampMs, depth_ms: raw.depthTimestampMs,
            color_domain: raw.colorTimestampDomain.rawValue, depth_domain: raw.depthTimestampDomain.rawValue,
            depth_scale: raw.depthScale, fx: intr.fx, fy: intr.fy, ppx: intr.ppx, ppy: intr.ppy
        )
        slot.storeBytes(of: header, as: D435FrameHeader.self)

        func copy(_ source: UnsafeRawPointer, stride: Int, rowBytes: Int, offset: Int) {
            let target = slot.advanced(by: offset)
            if stride == rowBytes {
                target.copyMemory(from: source, byteCount: rowBytes * Self.height)
            } else {
                for row in 0 ..< Self.height {
                    target.advanced(by: row * rowBytes).copyMemory(
                        from: source.advanced(by: row * stride),
                        byteCount: rowBytes
                    )
                }
            }
        }
        copy(raw.rgbData, stride: raw.rgbStride, rowBytes: Self.width * 3, offset: Self.rgbOffset)
        copy(depth, stride: raw.z16StrideBytes, rowBytes: Self.width * 2, offset: Self.depthOffset)
        d435_publish(handle)
    }

    final class Reader: RgbdFrameSource {
        let ring: D435FrameRing
        private var config = AvsrPipelineConfig()
        private let rgba: UnsafeMutablePointer<UInt8>

        init(path: String) throws {
            ring = try D435FrameRing(path: path, producer: false)
            rgba = .allocate(capacity: pixels * 4)
        }

        deinit { rgba.deallocate() }

        func setEmitterEnabled(_ enabled: Bool) -> Bool { enabled == config.emitterEnabled }

        func setSlabGatingEnabled(_ enabled: Bool, slabMinM: Float, slabMaxM: Float, holeClosePx: Int) {
            config.slabGatingEnabled = enabled
            config.slabMinM = slabMinM
            config.slabMaxM = slabMaxM
            config.holeClosePx = holeClosePx
        }

        func grabFrame(timeoutMs: Int) throws -> RawRgbdFrame? {
            if d435_stopped(ring.handle) { throw CaptureError.grabFailed("D435i helper stopped") }
            let deadline = MonotonicClock.nowNs() + UInt64(max(0, timeoutMs)) * 1_000_000
            repeat {
                if d435_paused(ring.handle) { return nil }
                if let slot = d435_read_latest(ring.handle) { return read(slot) }
                usleep(2000)
            } while MonotonicClock.nowNs() < deadline
            return nil
        }

        private func read(_ slot: UnsafeRawPointer) -> RawRgbdFrame {
            let meta = slot.load(as: D435FrameHeader.self)
            let rgb = slot.advanced(by: rgbOffset).assumingMemoryBound(to: UInt8.self)
            let z16 = slot.advanced(by: depthOffset).assumingMemoryBound(to: UInt16.self)
            let ratio = MouthGeometryEngine.buildDetectionRGBA(
                rgb: rgb, width: width, height: height, rgbStride: width * 3,
                z16: z16, z16StrideBytes: width * 2, depthScale: meta.depth_scale,
                slabMinM: config.slabMinM, slabMaxM: config.slabMaxM,
                slabGatingEnabled: config.slabGatingEnabled, holeClosePx: config.holeClosePx, outRGBA: rgba
            )
            return RawRgbdFrame(
                rgbData: rgb, rgbStride: width * 3, z16Data: z16, z16StrideBytes: width * 2,
                width: width, height: height, depthScale: meta.depth_scale,
                detectionRgbaData: UnsafePointer(rgba), detectionRgbaBytes: pixels * 4, foregroundRatio: ratio,
                intrinsics: CameraIntrinsics(
                    fx: meta.fx,
                    fy: meta.fy,
                    ppx: meta.ppx,
                    ppy: meta.ppy,
                    width: width,
                    height: height
                ),
                hostMonotonicNs: meta.host_ns, colorTimestampMs: meta.color_ms,
                colorTimestampDomain: TimestampDomain(rawValue: meta.color_domain) ?? .unknown,
                depthTimestampMs: meta.depth_ms,
                depthTimestampDomain: TimestampDomain(rawValue: meta.depth_domain) ?? .unknown,
                timestampDomainMismatch: meta.color_domain != meta.depth_domain,
                emitterEnabled: config.emitterEnabled, slabGatingEnabled: config.slabGatingEnabled, imu: nil
            )
        }
    }
}

public enum D435CaptureNode0 {
    public static func run(ringPath: String, readyFilePath: String? = nil) -> Int32 {
        do {
            var config = AvsrPipelineConfig()
            config.slabGatingEnabled = false
            let source = try RealSenseFrameSource(config: config)
            let ring = try D435FrameRing(path: ringPath, producer: true)
            if let readyFilePath {
                try Data("OK\n".utf8).write(to: URL(fileURLWithPath: readyFilePath), options: .withoutOverwriting)
            }

            let deadline = Date().addingTimeInterval(120)
            while !d435_stopped(ring.handle) {
                if d435_paused(ring.handle) {
                    if !d435_connected(ring.handle), Date() > deadline { break }
                    usleep(50000)
                } else if let raw = try source.grabFrame(timeoutMs: 250) {
                    try ring.write(raw)
                }
            }
            return 0
        } catch {
            fputs("D435i capture error: \(error)\n", stderr)
            return 1
        }
    }
}
