import AVFoundation
import AvsrMouthPipeline
import CD435SignalBus
import CoreVideo
import Darwin
import Foundation
import IOSurface
import MLX
import MLXNN
import XCTest
@testable import MWhisperFlamingo

final class LivePipelineTests: XCTestCase {
    private static let repoRoot: URL = URL(fileURLWithPath: #filePath)
        .deletingLastPathComponent()
        .deletingLastPathComponent()
        .deletingLastPathComponent()

    func testFramePacerTargets25FPSFrom30And60FPS() {
        for inputFPS in [30.0, 60.0] {
            var pacer = FramePacer(targetFPS: 25.0)
            var emitted: [Double] = []
            let totalFrames = Int(inputFPS * 10.0)
            for i in 0..<totalFrames {
                let ts = Double(i) / inputFPS
                if pacer.shouldEmit(timestampSeconds: ts) {
                    emitted.append(ts)
                }
            }
            XCTAssertTrue(
                (248...251).contains(emitted.count),
                "Expected ~250 frames over 10 s from \(inputFPS) fps, got \(emitted.count)"
            )
            // Verify minimum spacing prevents back-to-back burst frames.
            for i in 1..<emitted.count {
                XCTAssertGreaterThanOrEqual(emitted[i] - emitted[i - 1], 0.032)
            }
        }

        // Stall recovery: after a 0.5 s gap, only one frame emits immediately (no catch-up burst).
        var stallPacer = FramePacer(targetFPS: 25.0)
        XCTAssertTrue(stallPacer.shouldEmit(timestampSeconds: 0.0))
        XCTAssertTrue(stallPacer.shouldEmit(timestampSeconds: 0.5))
        XCTAssertFalse(stallPacer.shouldEmit(timestampSeconds: 0.516))
        XCTAssertFalse(stallPacer.shouldEmit(timestampSeconds: 0.533))
        XCTAssertTrue(stallPacer.shouldEmit(timestampSeconds: 0.550))
    }

    func testMouthCropperRollAlignmentAndNormalizationParity() throws {
        let width = 256
        let height = 256
        var pixelBufferOpt: CVPixelBuffer?
        let status = CVPixelBufferCreate(
            kCFAllocatorDefault,
            width,
            height,
            kCVPixelFormatType_32BGRA,
            nil,
            &pixelBufferOpt
        )
        XCTAssertEqual(status, kCVReturnSuccess)
        let pixelBuffer = try XCTUnwrap(pixelBufferOpt)

        let centerX = 140.0
        let centerY = 150.0
        let side = 88.0
        let roll = 20.0 * Double.pi / 180.0
        let cosR = cos(roll)
        let sinR = sin(roll)

        // Draw in the ROI's local frame (u right, v down) so un-rotation should align horizontally and upright:
        // - Bright horizontal bar (B=40, G=180, R=230) along |v| <= 4, |u| <= 28
        // - Upper marker dot (white) at (u=0, v=-22)
        // - Lower marker dot (dark gray 90) at (u=0, v=+22)
        CVPixelBufferLockBaseAddress(pixelBuffer, [])
        let bytesPerRow = CVPixelBufferGetBytesPerRow(pixelBuffer)
        let basePtr = try XCTUnwrap(CVPixelBufferGetBaseAddress(pixelBuffer)?.assumingMemoryBound(to: UInt8.self))

        for y in 0..<height {
            let rowPtr = basePtr.advanced(by: y * bytesPerRow)
            for x in 0..<width {
                let dx = Double(x) - centerX
                let dy = Double(y) - centerY
                let u = dx * cosR + dy * sinR
                let v = -dx * sinR + dy * cosR

                let (b, g, r): (UInt8, UInt8, UInt8)
                if abs(u) <= 28 && abs(v) <= 4 {
                    (b, g, r) = (40, 180, 230)
                } else if hypot(u, v + 22) <= 5 {
                    (b, g, r) = (255, 255, 255)
                } else if hypot(u, v - 22) <= 5 {
                    (b, g, r) = (90, 90, 90)
                } else {
                    (b, g, r) = (20, 20, 20)
                }

                let px = rowPtr.advanced(by: x * 4)
                (px[0], px[1], px[2], px[3]) = (b, g, r, 255)
            }
        }
        CVPixelBufferUnlockBaseAddress(pixelBuffer, [])

        let roi = MouthROI(centerX: centerX, centerY: centerY, sideLength: side, rollRadians: roll)
        let (norm, gray) = MouthCropper.crop(pixelBuffer: pixelBuffer, roi: roi)
        XCTAssertEqual(norm.count, 88 * 88)
        XCTAssertEqual(gray.count, 88 * 88)
        XCTAssertTrue(norm.allSatisfy(\.isFinite))

        // Bar center (44, 44) and horizontal ends (24, 44) / (64, 44) must all match BT.601(40, 180, 230).
        let expectedBarGray = (0.114 * 40.0 + 0.587 * 180.0 + 0.299 * 230.0).rounded()
        let expectedBarNorm = Float((expectedBarGray / 255.0 - Double(VideoPreprocessor.imageMean)) / Double(VideoPreprocessor.imageStd))
        for (ox, oy) in [(24, 44), (44, 44), (64, 44)] {
            let idx = oy * 88 + ox
            XCTAssertEqual(Double(gray[idx]), expectedBarGray, accuracy: 2.0, "Rotated bar failed to align at (\(ox), \(oy))")
            XCTAssertEqual(norm[idx], expectedBarNorm, accuracy: 0.05)
        }

        // Exact normalization parity for every pixel between grayscale88x88 and normalized88x88.
        for i in 0..<gray.count {
            let expected = (Float(gray[i]) / 255.0 - VideoPreprocessor.imageMean) / VideoPreprocessor.imageStd
            XCTAssertEqual(norm[i], expected, accuracy: 1e-6)
        }

        // Upright check (catches Y-inversion): upper marker (y=22) brighter than lower marker (y=66).
        let upperGray = gray[22 * 88 + 44]
        let lowerGray = gray[66 * 88 + 44]
        XCTAssertGreaterThan(upperGray, 230)
        XCTAssertTrue((80...100).contains(lowerGray), "Expected lower marker ~90, got \(lowerGray)")
        XCTAssertGreaterThan(Int(upperGray) - Int(lowerGray), 130)

        // Off-axis points along the original +20° diagonal should be dark background, confirming un-rotation.
        XCTAssertLessThan(gray[36 * 88 + 66], 35)
        XCTAssertLessThan(gray[52 * 88 + 22], 35)
    }

    func testMouthCropperSmoothingAndShortFallback() throws {
        let cropper = MouthCropper(positionAlpha: 0.5, sizeAlpha: 0.5, rollAlpha: 0.5, maxFallbackFrames: 12)

        // Initial acquisition snaps immediately.
        let r0 = MouthROI(centerX: 100, centerY: 100, sideLength: 80, rollRadians: 0.0)
        let s0 = cropper.updateState(detectedROI: r0)
        XCTAssertEqual(s0.status, .tracked)
        XCTAssertEqual(s0.roi, r0)

        // Small jump blends via EMA.
        let r1 = MouthROI(centerX: 120, centerY: 100, sideLength: 100, rollRadians: 0.2)
        let s1 = cropper.updateState(detectedROI: r1)
        XCTAssertEqual(s1.status, .tracked)
        let smoothed = try XCTUnwrap(s1.roi)
        XCTAssertEqual(smoothed.centerX, 110, accuracy: 1e-6)
        XCTAssertEqual(smoothed.sideLength, 90, accuracy: 1e-6)
        XCTAssertEqual(smoothed.rollRadians, 0.1, accuracy: 1e-6)

        // Short drop (1...12 frames) stays in .fallback holding the last smoothed ROI.
        for missed in 1...12 {
            let sf = cropper.updateState(detectedROI: nil)
            XCTAssertEqual(sf.status, .fallback(missedFrames: missed))
            XCTAssertEqual(sf.roi, smoothed)
        }

        // Recovery before expiry returns to .tracked.
        let rec = cropper.updateState(detectedROI: smoothed)
        XCTAssertEqual(rec.status, .tracked)

        // Extended drop (>12 frames) transitions to .lost.
        for missed in 1...12 {
            XCTAssertEqual(cropper.updateState(detectedROI: nil).status, .fallback(missedFrames: missed))
        }
        let lost = cropper.updateState(detectedROI: nil)
        XCTAssertEqual(lost.status, .lost)
        XCTAssertNil(lost.roi)

        // Re-acquisition after .lost snaps immediately to the new location.
        let rFar = MouthROI(centerX: 400, centerY: 300, sideLength: 120, rollRadians: -0.1)
        let reacquired = cropper.updateState(detectedROI: rFar)
        XCTAssertEqual(reacquired.status, .tracked)
        XCTAssertEqual(reacquired.roi, rFar)
    }

    func testAudioResampler48kStereoAnd44k1MonoTo16kMono() throws {
        let configs: [(sampleRate: Double, channels: AVAudioChannelCount, label: String)] = [
            (48_000, 2, "48kHz stereo"),
            (44_100, 1, "44.1kHz mono"),
        ]

        for cfg in configs {
            let format = try XCTUnwrap(AVAudioFormat(
                commonFormat: .pcmFormatFloat32,
                sampleRate: cfg.sampleRate,
                channels: cfg.channels,
                interleaved: false
            ))
            let resampler = try AudioResampler(inputFormat: format)
            let totalInputFrames = Int(cfg.sampleRate) // 1.0 s
            var output: [Float] = []

            for start in stride(from: 0, to: totalInputFrames, by: 1024) {
                let count = min(1024, totalInputFrames - start)
                let buf = try makeBuffer(format: format, frames: count) { _, i in
                    let t = Double(start + i) / cfg.sampleRate
                    return Float(0.5 * sin(2.0 * Double.pi * 1000.0 * t))
                }
                output.append(contentsOf: try resampler.convert(buf))
            }

            XCTAssertTrue(
                (15_700...16_100).contains(output.count),
                "\(cfg.label): expected ~16000 samples, got \(output.count)"
            )
            XCTAssertTrue(output.allSatisfy(\.isFinite))
            let rms = (output.reduce(0.0) { $0 + Double($1) * Double($1) } / Double(output.count)).squareRoot()
            XCTAssertEqual(rms, 0.5 / 2.0.squareRoot(), accuracy: 0.03, "\(cfg.label): unexpected RMS")

            let (mel, nFrames) = AudioPreprocessor.shared.logMelSpectrogramArray(audio: output)
            XCTAssertGreaterThan(nFrames, 90)
            let midFrame = nFrames / 2
            let spectrum = (0..<AudioPreprocessor.nMels).map { mel[$0 * nFrames + midFrame] }
            let peakBin = try XCTUnwrap(spectrum.indices.max { spectrum[$0] < spectrum[$1] })
            let maxMel = 15.0 + 27.0 * log(8.0) / log(6.4)
            let expectedBin = Int((15.0 * 81.0 / maxMel).rounded()) - 1
            XCTAssertLessThanOrEqual(abs(peakBin - expectedBin), 2, "\(cfg.label): peak bin \(peakBin) != ~\(expectedBin)")
        }
    }

    private func makeBuffer(
        format: AVAudioFormat,
        frames: Int,
        sample: (_ channel: Int, _ index: Int) -> Float
    ) throws -> AVAudioPCMBuffer {
        let buffer = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(frames)))
        buffer.frameLength = AVAudioFrameCount(frames)
        for channel in 0..<Int(format.channelCount) {
            let destination = try XCTUnwrap(buffer.floatChannelData)[channel]
            for i in 0..<frames {
                destination[i] = sample(channel, i)
            }
        }
        return buffer
    }

    func testLiveBufferPipelineDecodesRealDemoClipInEngine() throws {
        let weightsURL = Self.repoRoot.appendingPathComponent("models/mwhisper-flamingo-small-fp16.safetensors")
        let wavURL = Self.repoRoot.appendingPathComponent("models/demo/muavic_en_aoGJP02CtPA_00002.wav")
        let mp4URL = Self.repoRoot.appendingPathComponent("models/demo/muavic_en_aoGJP02CtPA_00002.mp4")

        guard FileManager.default.fileExists(atPath: weightsURL.path),
              FileManager.default.fileExists(atPath: wavURL.path),
              FileManager.default.fileExists(atPath: mp4URL.path) else {
            throw XCTSkip("Weights or demo files not present in models/")
        }

        // Convert demo audio through AudioResampler (16k -> 16k PCM buffer path, matching live tap output).
        let rawAudio = try WavReader.loadMono16k(url: wavURL)
        let format16k = try XCTUnwrap(AVAudioFormat(
            commonFormat: .pcmFormatFloat32,
            sampleRate: 16_000,
            channels: 1,
            interleaved: false
        ))
        let resampler = try AudioResampler(inputFormat: format16k)
        var resampledAudio: [Float] = []
        for start in stride(from: 0, to: rawAudio.count, by: 1024) {
            let count = min(1024, rawAudio.count - start)
            let buf = try makeBuffer(format: format16k, frames: count) { _, i in rawAudio[start + i] }
            resampledAudio.append(contentsOf: try resampler.convert(buf))
        }

        // Crop demo MP4 frames through MouthCropper.crop(pixelBuffer:roi:) into [[Float]] 88x88 frames.
        let targetFrames = VideoPreprocessor.expectedVideoFrameCount(audioSampleCount: resampledAudio.count)
        let asset = AVURLAsset(url: mp4URL)
        let sem = DispatchSemaphore(value: 0)
        var tracks: [AVAssetTrack] = []
        Task {
            tracks = (try? await asset.loadTracks(withMediaType: .video)) ?? []
            sem.signal()
        }
        sem.wait()
        let track = try XCTUnwrap(tracks.first)
        let reader = try AVAssetReader(asset: asset)
        let out = AVAssetReaderTrackOutput(track: track, outputSettings: [
            kCVPixelBufferPixelFormatTypeKey as String: Int(kCVPixelFormatType_32BGRA)
        ])
        reader.add(out)
        XCTAssertTrue(reader.startReading())

        var frames88: [[Float]] = []
        while reader.status == .reading && frames88.count < targetFrames {
            guard let sb = out.copyNextSampleBuffer(),
                  let pb = CMSampleBufferGetImageBuffer(sb) else { break }
            let w = Double(CVPixelBufferGetWidth(pb))
            let h = Double(CVPixelBufferGetHeight(pb))
            let centerROI = MouthROI(centerX: w * 0.5, centerY: h * 0.5, sideLength: 88.0, rollRadians: 0.0)
            let (norm, _) = MouthCropper.crop(pixelBuffer: pb, roi: centerROI)
            frames88.append(norm)
        }

        let engine = try MWhisperFlamingoEngine(weightsURL: weightsURL)
        let result = try engine.decode(
            audioSamples16k: resampledAudio,
            normalizedVideoFrames88x88: frames88,
            options: DecodeOptions(language: "en", mode: .avsr)
        )
        XCTAssertEqual(result.effectiveMode, .avsr)
        XCTAssertEqual(result.text, "if any child is found violating these rules he is severely reprimanded")
    }

    func testD435SignalBusPodSizesSpscRingAndScmRightsShm() throws {
        XCTAssertEqual(MemoryLayout<D435ClockAndQualityMeta>.stride, 64)
        XCTAssertEqual(MemoryLayout<D435FacePose3DSlot>.stride, 192)
        XCTAssertEqual(MemoryLayout<D435Landmarks3DSlot>.stride, 12_288)
        XCTAssertEqual(MemoryLayout<D435MouthRoi88Slot>.stride, 40_960)
        XCTAssertEqual(MemoryLayout<D435LipMaskSlot>.stride, 16_448)
        XCTAssertEqual(MemoryLayout<D435RawCaptureSlotMeta>.stride, 128)
        XCTAssertEqual(MemoryLayout<D435SpscRingHeader>.stride, 384)
        XCTAssertEqual(MemoryLayout<D435SpscRingHeader>.offset(of: \.write_idx), 128)
        XCTAssertEqual(MemoryLayout<D435SpscRingHeader>.offset(of: \.read_idx), 256)

        // Create unlinked SHM ring and test backpressure drop + latest-frame-wins semantics.
        var mappedBytes: Int = 0
        var addrOpt: UnsafeMutableRawPointer?
        let shmFd = d435_shm_create_unlinked(4096, &mappedBytes, &addrOpt)
        XCTAssertGreaterThanOrEqual(shmFd, 0)
        let addr = try XCTUnwrap(addrOpt)
        defer {
            d435_shm_unmap(addr, mappedBytes)
            Darwin.close(shmFd)
        }
        let ring = addr.assumingMemoryBound(to: D435SpscRingHeader.self)
        XCTAssertEqual(d435_spsc_init(ring, 4, 64), 0)
        for seq in UInt64(1)...4 {
            let slot = d435_spsc_acquire_write_slot(ring)
            XCTAssertGreaterThanOrEqual(slot, 0)
            addr.advanced(by: 384 + Int(slot) * 64).storeBytes(of: seq, as: UInt64.self)
            d435_spsc_publish_write(ring)
        }
        // Full ring drops non-blockingly (-1).
        XCTAssertEqual(d435_spsc_acquire_write_slot(ring), -1)
        var skipped: UInt32 = 0
        let latestSlot = d435_spsc_peek_latest_read_slot(ring, &skipped)
        XCTAssertEqual(skipped, 3)
        XCTAssertEqual(addr.advanced(by: 384 + Int(latestSlot) * 64).load(as: UInt64.self), 4)
        d435_spsc_release_read(ring)
        XCTAssertEqual(d435_spsc_available(ring), 0)

        // Transfer unlinked SHM FD over a scoped AF_UNIX socket via SCM_RIGHTS.
        let sockDir = URL(fileURLWithPath: "/tmp/mw435.test.\(UUID().uuidString.prefix(8))")
        try FileManager.default.createDirectory(at: sockDir, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
        defer { try? FileManager.default.removeItem(at: sockDir) }
        let sockPath = sockDir.appendingPathComponent("c.sock").path
        let listenFd = d435_unix_listen(sockPath)
        XCTAssertGreaterThanOrEqual(listenFd, 0)
        defer { Darwin.close(listenFd) }

        let clientFd = d435_unix_connect(sockPath)
        XCTAssertGreaterThanOrEqual(clientFd, 0)
        defer { Darwin.close(clientFd) }
        let serverFd = d435_unix_accept_verified(listenFd, sockPath)
        XCTAssertGreaterThanOrEqual(serverFd, 0)
        defer { Darwin.close(serverFd) }
        XCTAssertFalse(FileManager.default.fileExists(atPath: sockPath))

        var pod = D435FormatPod(
            magic: D435_POD_MAGIC,
            mount_id: D435_MOUNT_VIDEO_RGB.rawValue,
            pixel_format: 0x5247_4238,
            width: 1280, height: 720, stride_bytes: 3840,
            fps_num: 30, fps_den: 1, pool_slot_count: 4,
            transport_kind: D435_TRANSPORT_SCM_RIGHTS_SHM.rawValue,
            depth_scale_m: 0.001, fx: 900, fy: 900, ppx: 640, ppy: 360, reserved: 0
        )
        XCTAssertEqual(d435_send_fd_with_pod(serverFd, shmFd, &pod, UInt64(mappedBytes)), 0)

        var recvFd: Int32 = -1
        var recvPod = D435FormatPod()
        var recvBytes: UInt64 = 0
        XCTAssertEqual(d435_recv_fd_with_pod(clientFd, &recvFd, &recvPod, &recvBytes), 0)
        XCTAssertGreaterThanOrEqual(recvFd, 0)
        XCTAssertEqual(recvPod.width, 1280)
        XCTAssertEqual(recvBytes, UInt64(mappedBytes))
        let remapped = try XCTUnwrap(d435_shm_map_fd(recvFd, Int(recvBytes)))
        XCTAssertEqual(remapped.load(as: UInt32.self), D435_RING_MAGIC)
        d435_shm_unmap(remapped, Int(recvBytes))
        Darwin.close(recvFd)
    }

    func testD435IOSurfaceMachPortRoundTrip() throws {
        let surface = try XCTUnwrap(D435IOSurfacePool.createSurface(width: 64, height: 64))
        IOSurfaceLock(surface, [], nil)
        IOSurfaceGetBaseAddress(surface).storeBytes(of: UInt32(0x1234_5678), as: UInt32.self)
        IOSurfaceUnlock(surface, [], nil)

        let ok = D435IOSurfacePool.exportAndLookup(surface) { imported in
            IOSurfaceLock(imported, .readOnly, nil)
            let val = IOSurfaceGetBaseAddress(imported).load(as: UInt32.self)
            IOSurfaceUnlock(imported, .readOnly, nil)
            XCTAssertEqual(val, 0x1234_5678)
        }
        XCTAssertTrue(ok)
    }

    func testD435VisionGraphNodes1To4SyntheticRgbdAndLazyMounts() throws {
        final class FakeDetector: FaceLandmarkDetecting {
            var nextLandmarks: [LandmarkPoint] = []
            func detect(rgbaData: [UInt8], width: Int, height: Int, timestampMs: Int) throws -> FaceDetectionOutput {
                let bs = (0..<52).map { BlendshapeScore(name: "bs\($0)", score: $0 == 25 ? 0.6 : 0.05) }
                return FaceDetectionOutput(landmarks: nextLandmarks, blendshapes: bs)
            }
        }

        let w = 320, h = 240
        var rgb = [UInt8](repeating: 0, count: w * h * 3)
        for y in 0..<h {
            for x in 0..<w {
                let idx = (y * w + x) * 3
                let stripe: UInt8 = ((x + y) & 4) == 0 ? 180 : 60
                rgb[idx] = stripe; rgb[idx + 1] = stripe; rgb[idx + 2] = stripe
            }
        }
        var z16 = [UInt16](repeating: 450, count: w * h) // 0.450 m planar face
        z16[160 * w + 160] = 470 // slightly recessed oral cavity center
        z16[10 * w + 10] = 0 // depth hole

        var landmarks = Array(repeating: LandmarkPoint(x: 0.5, y: 0.5, z: 0), count: 478)
        let outerRing = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146]
        for (i, idx) in outerRing.enumerated() {
            let theta = 2.0 * Double.pi * Double(i) / Double(outerRing.count)
            landmarks[idx] = LandmarkPoint(x: Float(0.5 + 0.09 * cos(theta)), y: Float(0.65 + 0.04 * sin(theta)), z: 0)
        }
        let innerRing = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95]
        for (i, idx) in innerRing.enumerated() {
            let theta = 2.0 * Double.pi * Double(i) / Double(innerRing.count)
            landmarks[idx] = LandmarkPoint(x: Float(0.5 + 0.05 * cos(theta)), y: Float(0.65 + 0.02 * sin(theta)), z: 0)
        }
        landmarks[13] = LandmarkPoint(x: 0.5, y: 0.63, z: 0)
        landmarks[14] = LandmarkPoint(x: 0.5, y: 0.67, z: 0)
        landmarks[61] = LandmarkPoint(x: 0.41, y: 0.65, z: 0)
        landmarks[291] = LandmarkPoint(x: 0.59, y: 0.65, z: 0)
        landmarks[4] = LandmarkPoint(x: 0.5, y: 0.5, z: -0.02)
        for idx in [50, 280, 205, 425] {
            landmarks[idx] = LandmarkPoint(x: idx % 2 == 0 ? 0.36 : 0.64, y: 0.56, z: 0)
        }

        let detector = FakeDetector()
        detector.nextLandmarks = landmarks
        var config = AvsrPipelineConfig()
        config.targetOutputFps = 25.0
        config.poseGatePolicy = .annotateOnly
        let processor = D435VisionGraphProcessor(config: config, detector: detector)
        let intr = CameraIntrinsics(fx: 320, fy: 320, ppx: 160, ppy: 120, width: w, height: h)

        // Lazy mount pause: mask == 0 emits nil.
        let pausedOut = try rgb.withUnsafeBufferPointer { rBuf in
            try z16.withUnsafeBufferPointer { zBuf in
                try processor.process(
                    rgb: rBuf.baseAddress!, width: w, height: h, rgbStride: w * 3,
                    z16: zBuf.baseAddress, z16StrideBytes: w * 2, depthScale: 0.001,
                    intrinsics: intr, hostUptimeNs: 1_000_000_000,
                    colorTimestampMs: 0, depthTimestampMs: 0,
                    colorDomain: .hardwareClock, depthDomain: .hardwareClock,
                    emitterEnabled: true, activeMountMask: 0
                )
            }
        }
        XCTAssertNil(pausedOut)

        // Active frame produces landmarks_3d, face_pose_3d, lip_mask, and mouth_roi_88.
        let out1 = try XCTUnwrap(try rgb.withUnsafeBufferPointer { rBuf in
            try z16.withUnsafeBufferPointer { zBuf in
                try processor.process(
                    rgb: rBuf.baseAddress!, width: w, height: h, rgbStride: w * 3,
                    z16: zBuf.baseAddress, z16StrideBytes: w * 2, depthScale: 0.001,
                    intrinsics: intr, hostUptimeNs: 1_000_000_000,
                    colorTimestampMs: 0, depthTimestampMs: 0,
                    colorDomain: .hardwareClock, depthDomain: .hardwareClock,
                    emitterEnabled: true, activeMountMask: D435MountURI.defaultAVSRMask
                )
            }
        })
        XCTAssertTrue(out1.hasRoi)
        XCTAssertTrue(out1.hasEmittedMouthRoi88)
        XCTAssertNotNil(out1.emittedTensor88x88)
        XCTAssertNil(out1.previewImage) // video/rgb mount not subscribed -> zero preview work
        XCTAssertTrue(out1.hasLandmarks3D)
        XCTAssertGreaterThan(out1.lipAperture3DM, 0.005)
        XCTAssertGreaterThan(out1.lipWidth3DM, 0.02)
        XCTAssertNotNil(out1.facePose3D)
        XCTAssertTrue(out1.hasLipMask)

        // Brief tracking loss holds previous 3D quad instead of dropping to blank neutral gray.
        detector.nextLandmarks = []
        let heldOut = try XCTUnwrap(try rgb.withUnsafeBufferPointer { rBuf in
            try z16.withUnsafeBufferPointer { zBuf in
                try processor.process(
                    rgb: rBuf.baseAddress!, width: w, height: h, rgbStride: w * 3,
                    z16: zBuf.baseAddress, z16StrideBytes: w * 2, depthScale: 0.001,
                    intrinsics: intr, hostUptimeNs: 1_050_000_000,
                    colorTimestampMs: 50, depthTimestampMs: 50,
                    colorDomain: .hardwareClock, depthDomain: .hardwareClock,
                    emitterEnabled: true, activeMountMask: D435MountURI.defaultAVSRMask
                )
            }
        })
        XCTAssertTrue(heldOut.hasRoi)
        XCTAssertTrue(heldOut.heldFromPreviousQuad)
        XCTAssertTrue(heldOut.hasEmittedMouthRoi88)

        // Regression check: full 1280x720 RGB-D frame on a 544 KB GCD worker queue must not stack-overflow.
        let hdW = 1280, hdH = 720
        let hdRgb = [UInt8](repeating: 120, count: hdW * hdH * 3)
        let hdZ16 = [UInt16](repeating: 450, count: hdW * hdH)
        let hdIntr = CameraIntrinsics(fx: 900, fy: 900, ppx: 640, ppy: 360, width: hdW, height: hdH)
        let sem = DispatchSemaphore(value: 0)
        var hdError: Error?
        DispatchQueue(label: "mwhisper.test.gcd.512k").async {
            do {
                _ = try hdRgb.withUnsafeBufferPointer { rBuf in
                    try hdZ16.withUnsafeBufferPointer { zBuf in
                        try processor.process(
                            rgb: rBuf.baseAddress!, width: hdW, height: hdH, rgbStride: hdW * 3,
                            z16: zBuf.baseAddress, z16StrideBytes: hdW * 2, depthScale: 0.001,
                            intrinsics: hdIntr, hostUptimeNs: 1_100_000_000,
                            colorTimestampMs: 100, depthTimestampMs: 100,
                            colorDomain: .hardwareClock, depthDomain: .hardwareClock,
                            emitterEnabled: true, activeMountMask: D435MountURI.defaultAVSRMask
                        )
                    }
                }
            } catch {
                hdError = error
            }
            sem.signal()
        }
        sem.wait()
        XCTAssertNil(hdError)
    }

    func testNeuralEngineBlendshapesKeepMediaPipeOrder() throws {
        let url = Self.repoRoot.appendingPathComponent("models/face_blendshapes.aimodel")
        guard #available(macOS 27, *), FileManager.default.fileExists(atPath: url.path) else {
            throw XCTSkip("Requires macOS 27 and compiled face models")
        }
        let expressions = try FaceExpressions(url: url)
        let points = (0..<478).map { LandmarkPoint(x: Float($0 % 20) / 20, y: Float($0 / 20) / 24) }
        let scores = try expressions.predict(points, width: 820, height: 1024)
        XCTAssertEqual(scores.count, 52)
        XCTAssertEqual(scores.first?.name, "_neutral")
        XCTAssertEqual(scores.last?.name, "noseSneerRight")
        XCTAssertTrue(scores.allSatisfy { (0...1).contains($0.score) })
    }

    func testAcceleratedFaceLandmarkerUsesANEAndRuns1280x720On512KBQueue() throws {
        let modelURL = Self.repoRoot.appendingPathComponent("models/face_landmarker_ane.task")
        guard FileManager.default.fileExists(atPath: modelURL.path) else {
            throw XCTSkip("models/face_landmarker_ane.task not present")
        }

        let detector = try AcceleratedFaceLandmarkDetector(modelPath: modelURL.path)
        XCTAssertEqual(detector.activeDelegate, .npu)

        var config = AvsrPipelineConfig()
        config.targetOutputFps = 25.0
        config.poseGatePolicy = .annotateOnly
        let processor = D435VisionGraphProcessor(config: config, detector: detector)

        let w = 1280, h = 720
        let rgb = [UInt8](repeating: 110, count: w * h * 3)
        let z16 = [UInt16](repeating: 450, count: w * h)
        let intr = CameraIntrinsics(fx: 900, fy: 900, ppx: 640, ppy: 360, width: w, height: h)

        let sem = DispatchSemaphore(value: 0)
        var runError: Error?
        DispatchQueue(label: "mwhisper.test.ane.512k").async {
            do {
                _ = try rgb.withUnsafeBufferPointer { rBuf in
                    try z16.withUnsafeBufferPointer { zBuf in
                        try processor.process(
                            rgb: rBuf.baseAddress!, width: w, height: h, rgbStride: w * 3,
                            z16: zBuf.baseAddress, z16StrideBytes: w * 2, depthScale: 0.001,
                            intrinsics: intr, hostUptimeNs: 2_000_000_000,
                            colorTimestampMs: 0, depthTimestampMs: 0,
                            colorDomain: .hardwareClock, depthDomain: .hardwareClock,
                            emitterEnabled: true, activeMountMask: D435MountURI.defaultAVSRMask
                        )
                    }
                }
            } catch {
                runError = error
            }
            sem.signal()
        }
        sem.wait()
        XCTAssertNil(runError)
        let timings = try XCTUnwrap(processor.trackerTimings)
        XCTAssertGreaterThan(try XCTUnwrap(timings.takeMeanMilliseconds()), 0)
        XCTAssertNil(timings.takeMeanMilliseconds())
    }

    func testAudioResamplerFlushAndConditionerClickSuppressionAndWhisperRegime() throws {
        let format = try XCTUnwrap(AVAudioFormat(
            commonFormat: .pcmFormatFloat32, sampleRate: 48_000, channels: 1, interleaved: false
        ))
        let resampler = try AudioResampler(inputFormat: format)
        let buf = try makeBuffer(format: format, frames: 2048) { _, i in
            Float(0.2 * sin(2.0 * Double.pi * 440.0 * Double(i) / 48_000.0))
        }
        let converted = try resampler.convert(buf)
        let flushed = resampler.flush()
        XCTAssertGreaterThan(converted.count, 500)
        XCTAssertTrue(flushed.allSatisfy(\.isFinite))

        // Soft voiced harmonic wave (F0 = 150 Hz) + loud bipolar mechanical PTT click on leading edge.
        let n = 16_000
        var withClick = (0..<n).map { i -> Float in
            let t = Double(i) / 16_000.0
            return Float(0.004 * (sin(2 * .pi * 150 * t) + 0.5 * sin(2 * .pi * 300 * t)))
        }
        for i in 0..<80 { withClick[i] = (i % 2 == 0) ? 0.95 : -0.95 } // loud PTT keystroke transient

        let (rawMel, rawFrames) = AudioPreprocessor.shared.logMelSpectrogramArray(audio: withClick)
        let conditioned = AudioConditioner.conditionLiveUtterance(
            samples: withClick, startNs: 1_000_000_000, endNs: 2_000_000_000
        )
        let (cleanMel, cleanFrames) = AudioPreprocessor.shared.logMelSpectrogramArray(audio: conditioned.samples)

        XCTAssertTrue(conditioned.diagnostics.clickSuppressed)
        XCTAssertLessThan(conditioned.diagnostics.postConditionCrestFactor, conditioned.diagnostics.boundaryCrestFactor)
        XCTAssertEqual(conditioned.diagnostics.regime, .voiced)
        XCTAssertGreaterThan(conditioned.diagnostics.hnrDb, 4.5)
        let f0 = try XCTUnwrap(conditioned.diagnostics.estimatedF0Hz)
        XCTAssertEqual(f0, 150.0, accuracy: 15.0)
        // Suppressing the click prevents globalMax inflation and preserves interior speech dynamic range.
        let rawGlobalMax = try XCTUnwrap(rawMel.max())
        let cleanGlobalMax = try XCTUnwrap(cleanMel.max())
        XCTAssertGreaterThan(rawGlobalMax, cleanGlobalMax + 0.4)
        let rawMid = rawFrames / 2
        let cleanMid = cleanFrames / 2
        let rawMidSlice = (0..<AudioPreprocessor.nMels).map { rawMel[$0 * rawFrames + rawMid] }
        let cleanMidSlice = (0..<AudioPreprocessor.nMels).map { cleanMel[$0 * cleanFrames + cleanMid] }
        let rawRange = (try XCTUnwrap(rawMidSlice.max())) - (try XCTUnwrap(rawMidSlice.min()))
        let cleanRange = (try XCTUnwrap(cleanMidSlice.max())) - (try XCTUnwrap(cleanMidSlice.min()))
        XCTAssertGreaterThan(cleanRange, rawRange)

        // Aperiodic whispered-like noise (30-50 dB SPL missing F0 voicing cues) -> .whispered.
        var rng: UInt32 = 1337
        let whisperNoise = (0..<n).map { _ -> Float in
            rng = rng &* 1_664_525 &+ 1_013_904_223
            return 0.02 * (2.0 * Float(rng) / Float(UInt32.max) - 1.0)
        }
        let whisperDiag = AudioConditioner.analyze(samples: whisperNoise)
        XCTAssertEqual(whisperDiag.regime, .whispered)
        XCTAssertLessThanOrEqual(whisperDiag.hnrDb, 4.5)
    }

    func testTimedUtteranceFrameRecorder25HzSyncAndDropoutHold() throws {
        let recorder = UtteranceFrameRecorder()
        let baseNs: UInt64 = 10_000_000_000
        recorder.begin(atNs: baseNs)

        // Emit 10 frames over 400 ms at 25 Hz, dropping slots k = 3, 4, 5, 6 (160 ms gap).
        for k in 0..<10 where !(3...6).contains(k) {
            let val = Float(k + 1)
            let frame = [Float](repeating: val, count: VideoPreprocessor.cropPixels)
            recorder.append(frame, timestampNs: baseNs + UInt64(k) * 40_000_000, poseOk: true, is3DWarp: true, blurOk: true)
        }

        let aligned = recorder.end(audioStartNs: baseNs, audioEndNs: baseNs + 400_000_000, targetFrameCount: 10)
        XCTAssertEqual(aligned.frames.count, 10)
        XCTAssertEqual(aligned.sync.heldFrameCount, 4)
        // Slots 3..6 hold frame k=2 (value 3.0) instead of compressing the timeline.
        for k in 3...6 {
            XCTAssertEqual(aligned.frames[k][0], 3.0, accuracy: 1e-6)
        }
        // Frame k=7 stays phase-locked at slot 7 (value 8.0).
        XCTAssertEqual(aligned.frames[7][0], 8.0, accuracy: 1e-6)
    }

    func testEngineBeamSearchZeroVideoCancellationAnd30sCap() throws {
        let tinyConfig = WhisperFlamingoConfig(
            nMels: 80, nAudioCtx: 100, nAudioState: 64, nAudioHead: 1, nAudioLayer: 1,
            nVocab: 51865, nTextCtx: 64, nTextState: 64, nTextHead: 1, nTextLayer: 1,
            nVideoState: 64, nVideoHead: 1, nVideoLayer: 1
        )
        let model = MWhisperFlamingoModel(config: tinyConfig)
        let tokenizer = try WhisperTokenizer()
        let engine = MWhisperFlamingoEngine(model: model, tokenizer: tokenizer)

        // 2.5 s audio exceeds nAudioCtx=100 (2.0 s -> max 50 video frames).
        let audio = [Float](repeating: 0.01, count: 40_000)
        let longVideo = [[Float]](repeating: [Float](repeating: 0.1, count: VideoPreprocessor.cropPixels), count: 70)

        XCTAssertThrowsError(try engine.decode(
            audioSamples16k: [], normalizedVideoFrames88x88: longVideo,
            options: DecodeOptions(mode: .vsr)
        )) { XCTAssertTrue($0 is RecognitionError) }

        let greedy = try engine.decode(
            audioSamples16k: audio,
            normalizedVideoFrames88x88: longVideo,
            options: DecodeOptions(language: "en", mode: .avsr, maxNewTokens: 4, beamSize: 1)
        )
        XCTAssertEqual(greedy.videoFrames, 50)
        XCTAssertGreaterThanOrEqual(greedy.noSpeechProb, 0)
        XCTAssertLessThanOrEqual(greedy.noSpeechProb, 1)

        let beamed = try engine.decode(
            audioSamples16k: audio,
            normalizedVideoFrames88x88: longVideo,
            options: DecodeOptions(language: "en", mode: .avsr, maxNewTokens: 4, beamSize: 3)
        )
        XCTAssertEqual(beamed.beamSize, 3)
        XCTAssertEqual(beamed.videoFrames, 50)

        let zeroVid = try engine.decode(
            audioSamples16k: audio,
            normalizedVideoFrames88x88: nil,
            options: DecodeOptions(language: "en", mode: .avsr, maxNewTokens: 4, zeroVideo: true)
        )
        XCTAssertEqual(zeroVid.effectiveMode, .avsr)
        XCTAssertEqual(zeroVid.videoFrames, 50)

        XCTAssertThrowsError(try engine.decode(
            audioSamples16k: audio,
            normalizedVideoFrames88x88: nil,
            options: DecodeOptions(language: "en", mode: .asr, maxNewTokens: 4, shouldCancel: { true })
        )) { err in
            XCTAssertTrue(err is CancellationError)
        }
    }

    func testWERBenchmarkFourConditionDisambiguationAndReadinessGates() {
        let m = WERCalculator.compute(reference: "Hello, world! This is a test.", hypothesis: "hello world is a best")
        XCTAssertEqual(m.referenceWords, 6)
        XCTAssertEqual(m.deletions, 1)
        XCTAssertEqual(m.substitutions, 1)
        XCTAssertEqual(m.wer, 2.0 / 6.0, accuracy: 1e-6)

        let sync = AVSyncDiagnostics(
            startSkewMs: 8.0, rawFrameCount: 50, resampledFrameCount: 50, heldFrameCount: 0,
            maxInterFrameGapMs: 42.0, poseOkRatio: 0.98, warp3DRatio: 0.96, blurOkRatio: 0.97
        )
        let clips = [
            BenchmarkClipResult(
                id: "v1", regime: .voiced, hnrDb: 12, snrDb: nil, reference: "hello world",
                c1AsrText: "hello world", c2AvsrText: "hello world", c3ZeroVideoText: "hello world",
                c1Metrics: WERCalculator.compute(reference: "hello world", hypothesis: "hello world"),
                c2Metrics: WERCalculator.compute(reference: "hello world", hypothesis: "hello world"),
                c3Metrics: WERCalculator.compute(reference: "hello world", hypothesis: "hello world"),
                logitMaxAbsDiffVsZeroVideo: 0.4, c2CompressionRatio: 1.0, c2NoSpeechProb: 0.01, avSync: sync
            ),
            BenchmarkClipResult(
                id: "n1", regime: .whispered, hnrDb: 1.0, snrDb: 0.0, reference: "one two three four",
                c1AsrText: "one two x x", c2AvsrText: "one two three x", c3ZeroVideoText: "one two x x",
                c1Metrics: WERCalculator.compute(reference: "one two three four", hypothesis: "one two x x"),
                c2Metrics: WERCalculator.compute(reference: "one two three four", hypothesis: "one two three x"),
                c3Metrics: WERCalculator.compute(reference: "one two three four", hypothesis: "one two x x"),
                logitMaxAbsDiffVsZeroVideo: 0.6, c2CompressionRatio: 1.1, c2NoSpeechProb: 0.02, avSync: sync
            ),
        ]

        let report = WERBenchmarkRunner.summarize(clips: clips, beamSize: 5)
        XCTAssertLessThan(report.deltaWerAv, 0)
        XCTAssertEqual(report.gates.count, 6)
        for gate in report.gates {
            XCTAssertEqual(gate.passed, true, "Gate \(gate.id) failed: \(gate.detail)")
        }
    }

    func testModelPathsResolutionPriorityAndDeduplication() throws {
        let fm = FileManager.default
        let tempRoot = fm.temporaryDirectory.appendingPathComponent("mwhisper-modelpaths-\(UUID().uuidString)")
        let dirA = tempRoot.appendingPathComponent("a")
        let dirB = tempRoot.appendingPathComponent("b")
        try fm.createDirectory(at: dirA, withIntermediateDirectories: true)
        try fm.createDirectory(at: dirB, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: tempRoot) }

        // Tilde expansion works for home-relative paths.
        let expanded = ModelPaths.expandTilde("  ~/mwhisper-models  ")
        XCTAssertEqual(expanded, fm.homeDirectoryForCurrentUser.appendingPathComponent("mwhisper-models").path)

        // explicitDir takes priority and deduplicates against weightsURL parent directory.
        let modelA = dirA.appendingPathComponent("alpha.safetensors")
        let modelB = dirB.appendingPathComponent("beta.safetensors")
        try SafetensorsWriter.write(tensors: [], to: modelA)
        let usr = dirA.appendingPathComponent("aaa.safetensors")
        try SafetensorsWriter.write(tensors: [], metadata: ["architecture": USR2Variant.basePlus.rawValue], to: usr)
        XCTAssertEqual(try USR2Engine.variant(at: usr), .basePlus)
        XCTAssertNil(try USR2Engine.variant(at: modelA))
        try Data().write(to: modelB)

        let dirs = ModelPaths.searchDirectories(explicitDir: dirA, weightsURL: modelA)
        XCTAssertEqual(dirs.first, dirA.standardizedFileURL)
        XCTAssertEqual(dirs.filter { $0 == dirA.standardizedFileURL }.count, 1)

        // Falls back to an existing .safetensors when default small weights are absent.
        let fallback = ModelPaths.resolveDefaultWeightsURL(explicitDir: dirA)
        if !fm.fileExists(atPath: dirA.appendingPathComponent(ModelPaths.defaultWeightsFilename).path) {
            XCTAssertTrue(fm.fileExists(atPath: fallback.path))
            XCTAssertNotEqual(fallback, usr)
        }

        // Prefers mwhisper-flamingo-small-fp16.safetensors when present in explicitDir.
        let smallInA = dirA.appendingPathComponent(ModelPaths.defaultWeightsFilename)
        try Data().write(to: smallInA)
        XCTAssertEqual(ModelPaths.resolveDefaultWeightsURL(explicitDir: dirA), smallInA.standardizedFileURL)

        let discovered = ModelPaths.discoverSafetensors(explicitDir: dirA, weightsURL: modelB)
        XCTAssertTrue(discovered.contains(modelA.standardizedFileURL))
        XCTAssertTrue(discovered.contains(modelB.standardizedFileURL))
        XCTAssertTrue(discovered.contains(smallInA.standardizedFileURL))
        XCTAssertEqual(Set(discovered.map(\.path)).count, discovered.count)
    }

    func testUSR2RecognizesVideoWithoutAudio() throws {
        let models = Self.repoRoot.appendingPathComponent("models")
        let weights = models.appendingPathComponent(USR2Variant.basePlus.filename)
        let video = models.appendingPathComponent("demo/muavic_en_aoGJP02CtPA_00002.mp4")
        guard [weights, video].allSatisfy({ FileManager.default.fileExists(atPath: $0.path) }) else {
            throw XCTSkip("Base+ or the MuAViC test clip is unavailable")
        }
        let engine = try USR2Engine(weightsURL: weights)
        let result = try engine.decode(videoURL: video)
        XCTAssertEqual(engine.variant, .basePlus)
        XCTAssertEqual(result.effectiveMode, .vsr)
        XCTAssertEqual(result.audioFrames, 0)
        XCTAssertEqual(result.videoFrames, 141)
        XCTAssertEqual(result.durationSec, 5.64, accuracy: 0.001)
        XCTAssertTrue(result.text.hasPrefix("IF ANY CHILD IS FOUND"))
    }

    func testUSR2UsesCameraClockAndEnglishVocabulary() throws {
        XCTAssertEqual(LiveSessionController.videoFrameCount(from: 200, to: 1_000_000_200), 25)
        XCTAssertEqual(LiveSessionController.videoFrameCount(from: 200, to: 120), 0)
        XCTAssertEqual(try USR2Vocabulary().text([1044, 298, 934, 1032, 1048, 934]), "YOU ARE THE WORLD")
        XCTAssertEqual(ModelCatalog.entry(named: "usr2")?.safetensorsFilename, USR2Variant.basePlus.filename)
    }

    func testLiveResourcesMeasurePerCoreCPUAndResetTrackerSamples() throws {
        XCTAssertEqual(LiveResources.cpuPercent(elapsed: 100, busy: 175), 175)
        XCTAssertNil(LiveResources.cpuPercent(elapsed: 0, busy: 0))
        let timings = TrackerTimings()
        timings.record(3_000_000)
        timings.record(6_000_000)
        XCTAssertEqual(timings.takeMeanMilliseconds(), 4.5)
        XCTAssertNil(timings.takeMeanMilliseconds())
        let resources = LiveResources()
        XCTAssertGreaterThan(try XCTUnwrap(resources.footprint), 0)
        if let percent = resources.gpuPercent { XCTAssertTrue((0...100).contains(percent)) }
        let summary = resources.summary(since: nil, trackerMs: nil)
        XCTAssertTrue(summary.contains("Mac GPU"))
        XCTAssertTrue(summary.contains("ANE tracker —"))
    }

    func testModeSelectionPrefersBasePlusAndRemembersHuge() throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: directory) }
        let base = directory.appendingPathComponent(USR2Variant.basePlus.filename)
        let huge = directory.appendingPathComponent("renamed.safetensors")
        let flamingo = directory.appendingPathComponent("small.safetensors")
        for (url, variant) in [(base, USR2Variant.basePlus), (huge, .huge)] {
            try SafetensorsWriter.write(tensors: [], metadata: ["architecture": variant.rawValue], to: url)
        }
        try SafetensorsWriter.write(tensors: [], to: flamingo)
        let models = [huge, flamingo, base]
        XCTAssertEqual(ModelPaths.preferredWeights(for: .vsr, in: models), base)
        XCTAssertEqual(ModelPaths.preferredWeights(for: .vsr, in: models, previous: huge), huge)
        XCTAssertEqual(ModelPaths.preferredWeights(for: .asr, in: models, previous: base), flamingo)
        XCTAssertEqual(ModelPaths.preferredWeights(for: .avsr, in: models), flamingo)
        XCTAssertNil(ModelPaths.preferredWeights(for: .vsr, in: [flamingo]))
        XCTAssertNil(ModelPaths.preferredWeights(for: .avsr, in: [huge, base]))
    }

    func testUSR2RejectsFrozenVideo() {
        let frozen = MLXArray([Float(0), 1, 0, 1]).reshaped(1, 2, 1, 2, 1)
        let changing = MLXArray([Float(0), 1, 1, 0]).reshaped(1, 2, 1, 2, 1)
        XCTAssertFalse(USR2Engine.hasChangingFrames(frozen))
        XCTAssertTrue(USR2Engine.hasChangingFrames(changing))
    }

    func testUSR2InfersVariantFromWeights() throws {
        for size in USR2Variant.allCases {
            let inferred = try USR2Variant.infer(from: [
                "encoder.linear_v.weight": [size.width, 512],
                "encoder.encoders.0.self_attn.pos_bias_u": [size.heads, size.width / size.heads],
                "decoder.out_layer_v.weight": [1049, size.width]
            ])
            XCTAssertEqual(inferred, size)
        }
        XCTAssertThrowsError(try USR2Variant.infer(from: ["encoder.linear_v.weight": [768, 512]]))
        XCTAssertEqual(ModelCatalog.entry(named: "usr2-huge")?.safetensorsFilename, USR2Variant.huge.filename)
    }

    func testUSR2RelativePositionShift() {
        let input = MLXArray((0..<15).map { Float($0) }).reshaped(1, 1, 3, 5)
        let output = RelativeAttention.shift(input)
        XCTAssertEqual(output.shape, [1, 1, 3, 3])
        XCTAssertEqual(output.asArray(Float.self), [2, 3, 4, 6, 7, 8, 10, 11, 12])
    }

    func testUSR2SelectsOnlyTheVisualStudent() {
        let prefix = "_orig_mod.model.backbone."
        XCTAssertEqual(USR2Model.visualKey(prefix + "decoder.decoders.0.src_attn.linear_k.bias"),
                       "decoder.decoders.0.src_attn.key.bias")
        XCTAssertEqual(USR2Model.visualKey(prefix + "encoder.linear_v.weight"), "encoder.linear_v.weight")
        XCTAssertNil(USR2Model.visualKey(prefix + "encoder.linear_av.weight"))
        XCTAssertNil(USR2Model.visualKey(prefix + "encoder.frontend_a.trunk.conv1.weight"))
        XCTAssertNil(USR2Model.visualKey("_orig_mod.model.target_backbone.encoder.linear_v.weight"))
    }

    func testModelCatalogAndDownloaderOfflineBehavior() throws {
        // Lookup by id, alias, and filenames.
        let small = try XCTUnwrap(ModelCatalog.entry(named: "small"))
        XCTAssertEqual(ModelCatalog.entry(named: "large")?.id, "large-v2")
        XCTAssertEqual(ModelCatalog.entry(named: small.sourceFilename)?.id, "small")
        XCTAssertEqual(ModelCatalog.entry(named: try XCTUnwrap(small.safetensorsFilename))?.id, "small")
        XCTAssertNil(ModelCatalog.entry(named: "nonexistent-model"))

        let fm = FileManager.default
        let tempDir = fm.temporaryDirectory.appendingPathComponent("mwhisper-dl-\(UUID().uuidString)")
        try fm.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: tempDir) }

        // Skips download when converted .safetensors already exists.
        let stURL = tempDir.appendingPathComponent(try XCTUnwrap(small.safetensorsFilename))
        try Data([1, 2, 3, 4]).write(to: stURL)
        var gotAlreadyInstalled = false
        let returnedExisting = try ModelDownloader.download(small, to: tempDir, convertToFP16: true) { event in
            if case .alreadyInstalled(let entry, let url) = event {
                gotAlreadyInstalled = (entry.id == "small" && url.standardizedFileURL == stURL.standardizedFileURL)
            }
        }
        XCTAssertTrue(gotAlreadyInstalled)
        XCTAssertEqual(returnedExisting.standardizedFileURL, stURL.standardizedFileURL)

        // Promotes a complete .dl_parts/*.part file atomically without hitting the network.
        let syntheticEntry = ModelCatalogEntry(
            id: "synthetic",
            title: "Synthetic",
            url: URL(string: "http://127.0.0.1:1/unreachable")!,
            sourceFilename: "synthetic.task",
            safetensorsFilename: nil,
            expectedBytes: 8
        )
        let partsDir = tempDir.appendingPathComponent(".dl_parts")
        try fm.createDirectory(at: partsDir, withIntermediateDirectories: true)
        let payload = Data([10, 20, 30, 40, 50, 60, 70, 80])
        let partURL = partsDir.appendingPathComponent("synthetic.task.part")
        try payload.write(to: partURL)
        let promotedURL = try ModelDownloader.download(syntheticEntry, to: tempDir, convertToFP16: false)
        XCTAssertEqual(promotedURL.standardizedFileURL, tempDir.appendingPathComponent("synthetic.task").standardizedFileURL)
        XCTAssertEqual(try Data(contentsOf: promotedURL), payload)
        XCTAssertFalse(fm.fileExists(atPath: partURL.path))
    }

    func testANEResEncoderAndMaskedAudioEncoderParityAndLive25FpsCache() throws {
        guard #available(macOS 27, *) else {
            throw XCTSkip("CoreAI ANE encoders require macOS 27+")
        }

        let fm = FileManager.default
        let tempDir = fm.temporaryDirectory.appendingPathComponent("mwhisper-ane-test-\(UUID().uuidString)")
        try fm.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: tempDir) }

        func writeSafetensors(
            model: Module,
            metadata: [String: String],
            to url: URL,
            mutate: ((String, MLXArray) -> MLXArray)? = nil
        ) throws {
            var records: [SafetensorsWriter.TensorRecord] = []
            for (key, arr) in model.parameters().flattened() {
                let finalArr = mutate?(key, arr) ?? arr
                let f32 = finalArr.asType(.float32).asArray(Float.self)
                let data = f32.withUnsafeBufferPointer { Data(buffer: $0) }
                records.append(.init(name: key, dtype: "F32", shape: finalArr.shape, data: data))
            }
            try SafetensorsWriter.write(tensors: records, metadata: metadata, to: url)
        }

        func metrics(_ a: [Float], _ b: [Float]) -> (cosine: Double, maxAbsDiff: Float) {
            precondition(a.count == b.count && !a.isEmpty)
            var dot = 0.0, na = 0.0, nb = 0.0
            var maxDiff: Float = 0
            for i in 0..<a.count {
                let da = Double(a[i]), db = Double(b[i])
                dot += da * db; na += da * da; nb += db * db
                let diff = abs(a[i] - b[i])
                if diff > maxDiff { maxDiff = diff }
            }
            return (dot / max(na.squareRoot() * nb.squareRoot(), 1e-12), maxDiff)
        }

        // Deterministic PRNG for non-trivial biases, BatchNorm statistics, and PReLU alphas.
        var seed: UInt64 = 0x1234_5678_9ABC_DEF0
        func nextUniform(_ lo: Float, _ hi: Float) -> Float {
            seed = seed &* 6364136223846793005 &+ 1442695040888963407
            let u = Float(seed >> 40) / Float(1 << 24)
            return lo + (hi - lo) * u
        }

        let tinyConfig = WhisperFlamingoConfig(
            nMels: 80, nAudioCtx: 32, nAudioState: 64, nAudioHead: 4, nAudioLayer: 2,
            nVocab: 51865, nTextCtx: 32, nTextState: 64, nTextHead: 4, nTextLayer: 1,
            nVideoState: 64, nVideoHead: 4, nVideoLayer: 2
        )
        let flamingoModel = MWhisperFlamingoModel(config: tinyConfig)
        let flamingoURL = tempDir.appendingPathComponent("tiny_flamingo.safetensors")
        try writeSafetensors(model: flamingoModel, metadata: tinyConfig.metadataDictionary(), to: flamingoURL) { key, arr in
            let count = arr.size
            var vals = [Float](repeating: 0, count: count)
            if key.contains("running_var") {
                for i in 0..<count { vals[i] = nextUniform(0.6, 1.4) }
            } else if key.contains("running_mean") {
                for i in 0..<count { vals[i] = nextUniform(-0.15, 0.15) }
            } else if key.contains(".bn") && key.hasSuffix(".weight") {
                for i in 0..<count { vals[i] = nextUniform(0.8, 1.2) }
            } else if key.contains(".1.weight") && (key.contains("frontend3D") || key.contains("downsample")) {
                for i in 0..<count { vals[i] = nextUniform(0.8, 1.2) }
            } else if key.contains("relu") && key.hasSuffix(".weight") || key.hasSuffix("frontend3D.2.weight") {
                for i in 0..<count { vals[i] = nextUniform(0.05, 0.35) }
            } else if key.hasSuffix("conv1.bias") || key.hasSuffix("conv2.bias") || key.hasSuffix(".bias") {
                for i in 0..<count { vals[i] = nextUniform(-0.08, 0.08) }
            } else if key.hasSuffix("positional_embedding") {
                for i in 0..<count { vals[i] = nextUniform(-0.05, 0.05) }
            } else if key.contains("weight") && arr.shape.count >= 4 {
                // Variance-preserving fan-in scaling keeps FP16 activations in a realistic trained range.
                let fanIn = arr.shape.dropFirst().reduce(1, *)
                let scale = (3.0 / Float(max(fanIn, 1))).squareRoot()
                for i in 0..<count { vals[i] = nextUniform(-scale, scale) }
            } else {
                let scale: Float = key.contains("weight") ? 0.08 : 0.05
                for i in 0..<count { vals[i] = nextUniform(-scale, scale) }
            }
            return MLXArray(vals, arr.shape)
        }

        // Export a USR2-style Swish ResEncoder checkpoint to verify swish=True ANE parity as well.
        let usr2Model = USR2Model(.basePlus)
        let usr2URL = tempDir.appendingPathComponent("tiny_usr2.safetensors")
        var usr2Records: [SafetensorsWriter.TensorRecord] = []
        for (key, arr) in usr2Model.parameters().flattened() where key.hasPrefix("encoder.frontend_v.") {
            let count = arr.size
            var vals = [Float](repeating: 0, count: count)
            if key.contains("running_var") {
                for i in 0..<count { vals[i] = nextUniform(0.6, 1.4) }
            } else if key.contains("running_mean") {
                for i in 0..<count { vals[i] = nextUniform(-0.15, 0.15) }
            } else if (key.contains(".bn") || key.contains("frontend3D.1") || key.contains("downsample.1")) && key.hasSuffix(".weight") {
                for i in 0..<count { vals[i] = nextUniform(0.8, 1.2) }
            } else if key.contains("weight") && arr.shape.count >= 4 {
                let fanIn = arr.shape.dropFirst().reduce(1, *)
                let scale = (3.0 / Float(max(fanIn, 1))).squareRoot()
                for i in 0..<count { vals[i] = nextUniform(-scale, scale) }
            } else {
                for i in 0..<count { vals[i] = nextUniform(-0.08, 0.08) }
            }
            let data = vals.withUnsafeBufferPointer { Data(buffer: $0) }
            usr2Records.append(.init(name: key, dtype: "F32", shape: arr.shape, data: data))
        }
        try SafetensorsWriter.write(tensors: usr2Records, metadata: ["architecture": USR2Variant.basePlus.rawValue], to: usr2URL)

        let scriptPath = Self.repoRoot.appendingPathComponent("scripts/compile_ane.py").path
        func runCompile(_ args: [String]) throws {
            let proc = Process()
            proc.executableURL = URL(fileURLWithPath: "/opt/homebrew/bin/uv")
            proc.arguments = ["run", "--offline", "--script", scriptPath] + args
            let errPipe = Pipe()
            proc.standardError = errPipe
            proc.standardOutput = FileHandle.nullDevice
            try proc.run()
            proc.waitUntilExit()
            if proc.terminationStatus != 0 {
                let msg = String(data: errPipe.fileHandleForReading.readDataToEndOfFile(), encoding: .utf8) ?? ""
                XCTFail("compile_ane.py failed (\(proc.terminationStatus)): \(msg)")
            }
        }
        try runCompile([flamingoURL.path, tempDir.path, "--buckets", "16,32"])
        try runCompile([usr2URL.path, tempDir.path])

        let flamingoLoaded = try WeightLoader.loadModel(from: flamingoURL, config: tinyConfig)
        let aneRes = try ANEResEncoder(aimodelURL: tempDir.appendingPathComponent("tiny_flamingo-resencoder.aimodel"))
        let aneAudio = try ANEAudioEncoder(aimodelURL: tempDir.appendingPathComponent("tiny_flamingo-audioencoder.aimodel"))
        XCTAssertEqual(aneAudio.bucketSizes, [16, 32])

        // 1. Flamingo PReLU ResEncoder ANE vs MLX parity (9 frames with temporal zero-padding + interior).
        let frames9: [[Float]] = (0..<9).map { t in
            (0..<VideoPreprocessor.cropPixels).map { i in
                nextUniform(-0.5, 0.5) + 0.05 * Float(t) + 0.00001 * Float(i)
            }
        }
        let videoTensor = try XCTUnwrap(VideoPreprocessor.makeVideoTensor(fromNormalizedFrames88x88: frames9))
        let mlxRes = flamingoLoaded.model.encoder.videoModel.featureExtractorVideo.resnet(videoTensor)
        eval(mlxRes)
        let aneResOut = try aneRes.encodeSequence(frames88x88: frames9)
        eval(aneResOut)
        XCTAssertEqual(aneResOut.shape, [1, 9, 512])
        let resParity = metrics(aneResOut.asArray(Float.self), mlxRes.asArray(Float.self))
        XCTAssertGreaterThan(resParity.cosine, 0.9995, "Flamingo ANE ResEncoder cosine=\(resParity.cosine)")
        XCTAssertLessThan(resParity.maxAbsDiff, 0.025, "Flamingo ANE ResEncoder maxAbsDiff=\(resParity.maxAbsDiff)")

        // 2. USR2 Swish ResEncoder ANE vs MLX parity.
        let usr2Arrays = try MLX.loadArrays(url: usr2URL)
        let mlxUsr2Res = ResEncoder(swish: true)
        var stripped: [String: MLXArray] = [:]
        for (k, v) in usr2Arrays {
            stripped[String(k.dropFirst("encoder.frontend_v.".count))] = v
        }
        // Apply stripped weights cleanly via Safetensors round-trip.
        let usr2Flat = Dictionary(uniqueKeysWithValues: mlxUsr2Res.parameters().flattened())
        func rebuild(_ item: NestedItem<String, MLXArray>, prefix: String) -> NestedItem<String, MLXArray> {
            func p(_ n: String) -> String { prefix.isEmpty ? n : "\(prefix).\(n)" }
            switch item {
            case .value: return .value(stripped[prefix]!)
            case .array(let items): return .array(items.enumerated().map { rebuild($1, prefix: p("\($0)")) })
            case .dictionary(let dict): return .dictionary(Dictionary(uniqueKeysWithValues: dict.map { ($0, rebuild($1, prefix: p($0))) }))
            case .none: return .none
            }
        }
        let usr2Dict = Dictionary(uniqueKeysWithValues: mlxUsr2Res.parameters().map { ($0.key, rebuild($0.value, prefix: $0.key)) })
        try mlxUsr2Res.update(parameters: ModuleParameters(values: usr2Dict), verify: [.noUnusedKeys, .allModelKeysSet, .shapeMismatch])
        XCTAssertEqual(usr2Flat.count, stripped.count)
        let mlxSwishOut = mlxUsr2Res(videoTensor)
        eval(mlxSwishOut)
        let aneSwish = try ANEResEncoder(aimodelURL: tempDir.appendingPathComponent("tiny_usr2-resencoder.aimodel"))
        let aneSwishOut = try aneSwish.encodeSequence(frames88x88: frames9)
        eval(aneSwishOut)
        let swishParity = metrics(aneSwishOut.asArray(Float.self), mlxSwishOut.asArray(Float.self))
        XCTAssertGreaterThan(swishParity.cosine, 0.9995, "USR2 Swish ANE ResEncoder cosine=\(swishParity.cosine)")
        XCTAssertLessThan(swishParity.maxAbsDiff, 0.025, "USR2 Swish ANE ResEncoder maxAbsDiff=\(swishParity.maxAbsDiff)")

        // 3. Live 25 fps UtteranceFrameRecorder -> LiveANEResEncoderCache pre-encoding & 100% interior cache hits.
        let cache = LiveANEResEncoderCache()
        let recorder = UtteranceFrameRecorder()
        recorder.onFiveFrameWindow = { five in
            cache.enqueueLiveWindow(five, encoder: aneRes)
        }
        let baseNs: UInt64 = 5_000_000_000
        recorder.begin(atNs: baseNs)
        for (idx, frame) in frames9.enumerated() {
            recorder.append(frame, timestampNs: baseNs + UInt64(idx) * 40_000_000)
        }
        cache.waitForPending()
        XCTAssertEqual(cache.precomputedCount, 5)
        let cachedResOut = try aneRes.encodeSequence(frames88x88: frames9, cache: cache)
        eval(cachedResOut)
        XCTAssertEqual(cache.hitCount, 5)
        let cacheParity = metrics(cachedResOut.asArray(Float.self), aneResOut.asArray(Float.self))
        XCTAssertEqual(cacheParity.maxAbsDiff, 0, accuracy: 1e-7)

        // 4. Masked-bucket ANEAudioEncoder vs unpadded MLX AudioEncoder across odd & multi-bucket lengths.
        for (melLen, expectedTokens) in [(19, 10), (45, 23)] {
            let melVals = (0..<(80 * melLen)).map { _ in nextUniform(-1.0, 1.0) }
            let mel = MLXArray(melVals, [1, 80, melLen])
            let mlxXa = flamingoLoaded.model.encodeAudio(mel)
            eval(mlxXa)
            let aneXa = try XCTUnwrap(try aneAudio.encode(mel: mel, nAudioCtx: tinyConfig.nAudioCtx))
            eval(aneXa)
            XCTAssertEqual(aneXa.shape, [1, expectedTokens, tinyConfig.nAudioState])
            let audioParity = metrics(aneXa.asArray(Float.self), mlxXa.asArray(Float.self))
            XCTAssertGreaterThan(audioParity.cosine, 0.999, "ANEAudioEncoder L=\(melLen) cosine=\(audioParity.cosine)")
            XCTAssertLessThan(audioParity.maxAbsDiff, 0.03, "ANEAudioEncoder L=\(melLen) maxAbsDiff=\(audioParity.maxAbsDiff)")
        }

        // 5. End-to-end MWhisperFlamingoEngine loads both ANE sidecars and matches MLX-only greedy tokens.
        let tokenizer = try WhisperTokenizer()
        let aneEngine = try MWhisperFlamingoEngine(weightsURL: flamingoURL, config: tinyConfig, tokenizer: tokenizer)
        XCTAssertNotNil(aneEngine.aneResEncoder)
        XCTAssertNotNil(aneEngine.aneAudioEncoder)
        let mlxEngine = MWhisperFlamingoEngine(model: flamingoLoaded.model, tokenizer: tokenizer)

        let audio = (0..<5_760).map { i in 0.1 * sinf(Float(i) * 0.05) } // 0.36 s -> 9 video frames
        for mode in [DecodeMode.asr, DecodeMode.avsr] {
            let opts = DecodeOptions(language: "en", mode: mode, maxNewTokens: 4)
            let rAne = try aneEngine.decode(audioSamples16k: audio, normalizedVideoFrames88x88: frames9, options: opts)
            let rMlx = try mlxEngine.decode(audioSamples16k: audio, normalizedVideoFrames88x88: frames9, options: opts)
            XCTAssertEqual(rAne.generatedTokens, rMlx.generatedTokens, "Token mismatch in \(mode.rawValue)")
            XCTAssertEqual(rAne.videoFrames, mode == .avsr ? 9 : 0)
        }
    }
}
