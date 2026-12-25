import AVFoundation
import AvsrMouthPipeline
import CD435SignalBus
import CoreVideo
import Darwin
import Foundation
import MLX
import MLXNN
@testable import MWhisperFlamingo
import XCTest

final class LivePipelineTests: XCTestCase {
    private static let repoRoot: URL = URL(fileURLWithPath: #filePath)
        .deletingLastPathComponent()
        .deletingLastPathComponent()
        .deletingLastPathComponent()

    func testFramePacerTargets25FPSFrom30And60FPS() {
        for inputFPS in [30.0, 60.0] {
            var pacer = FrameRatePacer(targetFps: 25.0, sourceFps: inputFPS)
            var emitted: [Double] = []
            let totalFrames = Int(inputFPS * 10.0)
            for i in 0..<totalFrames {
                let ts = Double(i) / inputFPS
                if case .emit = pacer.step(timestampNs: UInt64((ts * 1e9).rounded())) {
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
        var stallPacer = FrameRatePacer(targetFps: 25.0, sourceFps: 60)
        XCTAssertEqual(stallPacer.step(timestampNs: 0), .emit(droppedSlots: 0))
        XCTAssertEqual(stallPacer.step(timestampNs: 500_000_000), .emit(droppedSlots: 11))
        XCTAssertEqual(stallPacer.step(timestampNs: 516_000_000), .skip)
        XCTAssertEqual(stallPacer.step(timestampNs: 533_000_000), .emit(droppedSlots: 0))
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

        let cropper = MouthCropper(anchorEmaTauSec: 0)
        let anchors = MouthCropper.canonicalAnchors(
            centerX: centerX, centerY: centerY, sideLength: side, rollRadians: roll,
            frameWidth: width, frameHeight: height
        )
        let cropped = cropper.crop(pixelBuffer: pixelBuffer, anchors: anchors, dtSec: 0)
        let (norm, gray) = (cropped.normalized88x88, cropped.grayscale88x88)
        XCTAssertEqual(cropped.quadOverlayPx?.count, 4)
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
        let cropper = MouthCropper(anchorEmaTauSec: 0.04 * Float(log(2.0)), maxFallbackFrames: 12)
        func anchors(_ centerX: Double, _ centerY: Double, side: Double = 80, roll: Double = 0) -> [LandmarkPoint] {
            MouthCropper.canonicalAnchors(
                centerX: centerX, centerY: centerY, sideLength: side, rollRadians: roll,
                frameWidth: 512, frameHeight: 512
            )
        }

        // Initial acquisition snaps immediately.
        let initial = anchors(100, 100)
        let first = cropper.updateAnchors(initial)
        XCTAssertEqual(first.status, .tracked)
        XCTAssertEqual(first.anchors, initial)

        // Small jump blends via EMA when cropped.
        let shifted = anchors(120, 100, side: 100, roll: 0.2)
        let second = cropper.updateAnchors(shifted)
        XCTAssertEqual(second.status, .tracked)
        XCTAssertEqual(second.anchors, shifted)

        // Short drop (1...12 frames) stays in .fallback holding the last anchors.
        for missed in 1...12 {
            let fallback = cropper.updateAnchors(nil)
            XCTAssertEqual(fallback.status, .fallback(missedFrames: missed))
            XCTAssertEqual(fallback.anchors, shifted)
        }

        // Recovery before expiry returns to .tracked.
        let recovered = cropper.updateAnchors(shifted)
        XCTAssertEqual(recovered.status, .tracked)

        // Extended drop (>12 frames) transitions to .lost.
        for missed in 1...12 {
            XCTAssertEqual(cropper.updateAnchors(nil).status, .fallback(missedFrames: missed))
        }
        let lost = cropper.updateAnchors(nil)
        XCTAssertEqual(lost.status, .lost)
        XCTAssertNil(lost.anchors)

        // Re-acquisition after .lost snaps immediately to the new location.
        let far = anchors(400, 300, side: 120, roll: -0.1)
        let reacquired = cropper.updateAnchors(far)
        XCTAssertEqual(reacquired.status, .tracked)
        XCTAssertEqual(reacquired.anchors, far)
    }

    func testLiveBufferPipelineDecodesRealDemoClipInEngine() async throws {
        let weightsURL = Self.repoRoot.appendingPathComponent("models/mwhisper-flamingo-small-fp16.safetensors")
        let wavURL = Self.repoRoot.appendingPathComponent("models/demo/muavic_en_aoGJP02CtPA_00002.wav")
        let mp4URL = Self.repoRoot.appendingPathComponent("models/demo/muavic_en_aoGJP02CtPA_00002.mp4")

        guard FileManager.default.fileExists(atPath: weightsURL.path),
              FileManager.default.fileExists(atPath: wavURL.path),
              FileManager.default.fileExists(atPath: mp4URL.path) else {
            throw XCTSkip("Weights or demo files not present in models/")
        }

        let resampledAudio = try WavReader.loadMono16k(url: wavURL)

        // Crop demo MP4 frames through MouthCropper.crop(pixelBuffer:roi:) into [[Float]] 88x88 frames.
        let targetFrames = VideoPreprocessor.expectedVideoFrameCount(audioSampleCount: resampledAudio.count)
        let asset = AVURLAsset(url: mp4URL)
        let tracks = try await asset.loadTracks(withMediaType: .video)
        let track = try XCTUnwrap(tracks.first)
        let reader = try AVAssetReader(asset: asset)
        let out = AVAssetReaderTrackOutput(track: track, outputSettings: [
            kCVPixelBufferPixelFormatTypeKey as String: Int(kCVPixelFormatType_32BGRA)
        ])
        reader.add(out)
        XCTAssertTrue(reader.startReading())

        let cropper = MouthCropper(anchorEmaTauSec: 0)
        var frames88: [[Float]] = []
        while reader.status == .reading && frames88.count < targetFrames {
            guard let sb = out.copyNextSampleBuffer(),
                  let pb = CMSampleBufferGetImageBuffer(sb) else { break }
            let width = CVPixelBufferGetWidth(pb)
            let height = CVPixelBufferGetHeight(pb)
            let anchors = MouthCropper.canonicalAnchors(
                centerX: Double(width) * 0.5, centerY: Double(height) * 0.5, sideLength: 88, rollRadians: 0,
                frameWidth: width, frameHeight: height
            )
            let cropped = cropper.crop(pixelBuffer: pb, anchors: anchors, dtSec: 0)
            frames88.append(cropped.normalized88x88)
        }

        let loaded = try WeightLoader.loadModel(from: weightsURL)
        let engine = try MWhisperFlamingoEngine(model: loaded.model, tokenizer: WhisperTokenizer())
        let result = try engine.decode(
            audioSamples16k: resampledAudio,
            normalizedVideoFrames88x88: frames88,
            options: DecodeOptions(language: "en", mode: .avsr)
        )
        XCTAssertEqual(result.effectiveMode, .avsr)
        XCTAssertEqual(result.text, "if any child is found violating these rules he is severely reprimanded")
    }

    func testD435RingProtectsTheCurrentFrameAndPublishesOnlyTheLatest() throws {
        let path = Self.ringPath()
        let producer = try XCTUnwrap(d435_open(path, 8, true, geteuid()))
        defer { d435_close(producer) }
        XCTAssertNil(d435_open(path, 8, true, geteuid()))
        XCTAssertNil(d435_open(path, 32, false, geteuid()))
        let client = try XCTUnwrap(d435_open(path, 8, false, geteuid()))
        defer { d435_close(client) }
        XCTAssertFalse(FileManager.default.fileExists(atPath: path))
        XCTAssertTrue(d435_connected(producer))
        XCTAssertTrue(d435_paused(producer))
        d435_pause(client, false)
        XCTAssertFalse(d435_paused(producer))
        XCTAssertNil(d435_read_latest(client))

        func publish(_ value: UInt64) throws {
            let slot = try XCTUnwrap(d435_write_slot(producer))
            slot.storeBytes(of: value, as: UInt64.self)
            d435_publish(producer)
        }
        try publish(1)
        let first = try XCTUnwrap(d435_read_latest(client))
        for value in UInt64(2)...100 { try publish(value) }
        XCTAssertEqual(first.load(as: UInt64.self), 1)
        XCTAssertEqual(d435_read_latest(client)?.load(as: UInt64.self), 100)
        XCTAssertNil(d435_read_latest(client))
        XCTAssertFalse(d435_stopped(producer))
        d435_stop(client)
        XCTAssertTrue(d435_stopped(producer))
    }

    func testD435StopsWhenTheClientCannotUnlinkTheRing() throws {
        try XCTSkipIf(geteuid() == 0, "Root can unlink files in a read-only directory")
        let directory = Self.repoRoot.appendingPathComponent(".build/d435-\(UUID().uuidString)")
        let files = FileManager.default
        try files.createDirectory(
            at: directory, withIntermediateDirectories: false, attributes: [.posixPermissions: 0o700]
        )
        defer {
            XCTAssertEqual(chmod(directory.path, 0o700), 0)
            XCTAssertNoThrow(try files.removeItem(at: directory))
        }
        let path = directory.appendingPathComponent("capture.ring").path
        let producer = try XCTUnwrap(d435_open(path, 8, true, geteuid()))
        defer { d435_close(producer) }
        XCTAssertEqual(chmod(directory.path, 0o500), 0)

        let client = d435_open(path, 8, false, geteuid())
        defer { if let client { d435_close(client) } }
        XCTAssertNil(client)
        XCTAssertTrue(files.fileExists(atPath: path))
        XCTAssertTrue(d435_connected(producer))
        XCTAssertTrue(d435_stopped(producer))
    }

    private static func ringPath() -> String {
        repoRoot.appendingPathComponent(".build/d435-\(UUID().uuidString).ring").path
    }

    private static func writeFrame(_ ring: D435FrameRing, gray: UInt8, timeMs: Int) throws {
        let w = 1280, h = 720
        let image = [UInt8](repeating: gray, count: (w * 3 + 16) * h)
        var depth = [UInt16](repeating: 450, count: (w + 8) * h)
        depth.replaceSubrange(0..<(w + 8) * 64, with: repeatElement(0, count: (w + 8) * 64))
        try image.withUnsafeBufferPointer { rgb in
            try depth.withUnsafeBufferPointer { z in
                let color = try XCTUnwrap(rgb.baseAddress)
                try ring.write(RawRgbdFrame(
                    rgbData: color, rgbStride: w * 3 + 16, z16Data: z.baseAddress, z16StrideBytes: (w + 8) * 2,
                    width: w, height: h, depthScale: 0.001,
                    detectionRgbaData: color, detectionRgbaBytes: 0, foregroundRatio: 0,
                    intrinsics: CameraIntrinsics(fx: 900, fy: 900, ppx: 640, ppy: 360, width: w, height: h),
                    hostMonotonicNs: 1_000_000_000 + UInt64(timeMs) * 1_000_000,
                    colorTimestampMs: Double(timeMs), colorTimestampDomain: .hardwareClock,
                    depthTimestampMs: Double(timeMs), depthTimestampDomain: .hardwareClock,
                    timestampDomainMismatch: false, emitterEnabled: true, slabGatingEnabled: false, imu: nil
                ))
            }
        }
    }

    func testD435RunsSlabGatingAndPacedTrackingOnTheClient() throws {
        final class Detector: FaceLandmarkDetecting {
            var points = [
                LandmarkPoint(x: 0.46, y: 0.65), LandmarkPoint(x: 0.54, y: 0.65), LandmarkPoint(x: 0.5, y: 0.5)
            ]
            func detect(rgbaData: [UInt8], width: Int, height: Int, timestampMs: Int) throws -> FaceDetectionOutput {
                XCTAssertEqual(rgbaData.first, 0)
                XCTAssertGreaterThan(rgbaData[width * height * 2], 0)
                return FaceDetectionOutput(landmarks: points)
            }
        }
        let path = Self.ringPath()
        let producer = try D435FrameRing(path: path, producer: true)
        let source = try D435FrameRing.Reader(path: path)
        let detector = Detector()
        let face = TrackedFace(detector)
        var config = AvsrPipelineConfig()
        config.poseGatePolicy = .annotateOnly
        let pipeline = AvsrMouthPipeline(config: config, source: source, detector: face)
        try Self.writeFrame(producer, gray: 90, timeMs: 0)
        XCTAssertNil(try pipeline.step(timeoutMs: 0))
        d435_pause(source.ring.handle, false)
        XCTAssertNil(try pipeline.step(timeoutMs: 0))
        try Self.writeFrame(producer, gray: 120, timeMs: 0)
        let first = try XCTUnwrap(pipeline.step(timeoutMs: 0, captureDiagnostics: true))
        XCTAssertEqual(first.rawFrame.hostMonotonicNs, 1_000_000_000)
        XCTAssertTrue(first.rawFrame.slabGatingEnabled)
        XCTAssertEqual(first.step.emittedFrame?.tensor88x88.count, 88 * 88)
        XCTAssertEqual(first.step.emittedFrame?.warpMode, .homography3D)
        XCTAssertEqual(first.step.emittedFrame?.roi96x96Gray.first, 120)
        XCTAssertEqual(first.step.diagnostics?.hasQuad3d, true)

        detector.points = []
        try Self.writeFrame(producer, gray: 75, timeMs: 40)
        let held = try XCTUnwrap(pipeline.step(timeoutMs: 0))
        XCTAssertEqual(held.step.emittedFrame?.roi96x96Gray.first, 75)
        XCTAssertNil(held.step.diagnostics)
        XCTAssertEqual(face.missed, 1)
        for ms in 2...13 {
            let next = try face.detect(rgbaData: [0, 0, 1, 255], width: 1, height: 1, timestampMs: ms * 40)
            XCTAssertEqual(next.landmarks.isEmpty, ms == 13)
        }
        d435_stop(producer.handle)
        XCTAssertThrowsError(try source.grabFrame(timeoutMs: 0))
    }

    private func checkOnVisionWorker(_ check: @escaping @Sendable () throws -> Void) {
        let done = expectation(description: "Process 1280×720 RGB-D frame")
        // A synchronous dispatch could run on the caller's larger stack and hide a worker stack overflow.
        DispatchQueue(label: "mwhisper.test.gcd.512k").async {
            do {
                try check()
            } catch {
                XCTFail("Vision worker failed with \(error)")
            }
            done.fulfill()
        }
        wait(for: [done], timeout: 30)
    }

    func testAcceleratedFaceLandmarkerUsesANEAndRuns1280x720On512KBQueue() throws {
        let modelURL = Self.repoRoot.appendingPathComponent("models/face_landmarker_ane.task")
        guard FileManager.default.fileExists(atPath: modelURL.path) else {
            throw XCTSkip("models/face_landmarker_ane.task not present")
        }

        checkOnVisionWorker {
            let detector = try AcceleratedFaceLandmarkDetector(modelPath: modelURL.path)
            XCTAssertEqual(detector.activeDelegate, .npu)
            let path = Self.ringPath()
            let producer = try D435FrameRing(path: path, producer: true)
            let source = try D435FrameRing.Reader(path: path)
            d435_pause(source.ring.handle, false)
            let pipeline = AvsrMouthPipeline(source: source, detector: detector)
            try Self.writeFrame(producer, gray: 110, timeMs: 0)
            XCTAssertNotNil(try pipeline.step(timeoutMs: 0))
            let timings = detector.timings
            XCTAssertGreaterThan(try XCTUnwrap(timings.takeMeanMilliseconds()), 0)
            XCTAssertNil(timings.takeMeanMilliseconds())
        }
    }

    func testLiveCaptureUsesSampleTimestampsAndCapsAtThirtySeconds() {
        let capture = LiveAudioCapture()
        capture.receive([1], at: 100)
        capture.beginUtterance(atNs: 500)
        capture.receive([0.1, -0.1], at: 1_000)
        let first = capture.snapshot()
        XCTAssertEqual(first.samples, [0.1, -0.1])
        XCTAssertEqual(first.startNs, 1_000)
        XCTAssertEqual(first.endNs, 126_000)
        capture.receive(Array(repeating: 0.01, count: LiveAudioCapture.maxSamples), at: first.endNs)
        let full = capture.snapshot()
        XCTAssertEqual(full.samples.count, LiveAudioCapture.maxSamples)
        XCTAssertEqual(full.endNs - full.startNs, 30_000_000_000)
        capture.stop()
        XCTAssertTrue(capture.snapshot().samples.isEmpty)
    }

    func testInactiveDefaultMicIsSkippedUnlessExplicitlySelected() {
        let muted = AudioInputDevice(id: "muted", name: "Capture Inactive", channels: 2, isDefault: true)
        let mic = AudioInputDevice(id: "mic", name: "Microphone", channels: 1, isDefault: false)
        XCTAssertEqual(LiveAudioCapture.preferredDevice(in: [muted, mic], selectedID: ""), mic)
        XCTAssertEqual(LiveAudioCapture.preferredDevice(in: [muted, mic], selectedID: muted.id), muted)
    }

    func testConditionerClickSuppressionAndOfflineWhisperRegime() throws {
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

        XCTAssertLessThan(conditioned.diagnostics.peak, 0.01)
        let voiced = AudioConditioner.analyzeSpeech(samples: conditioned.samples)
        XCTAssertEqual(voiced.regime, .voiced)
        XCTAssertGreaterThan(voiced.hnrDb, 4.5)
        XCTAssertEqual(AudioConditioner.analyzeSpeech(samples: []).regime, .silent)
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
        let whisperDiag = AudioConditioner.analyzeSpeech(samples: whisperNoise)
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

    private func makeTinyEngine() throws -> MWhisperFlamingoEngine {
        let tinyConfig = WhisperFlamingoConfig(
            nMels: 80, nAudioCtx: 100, nAudioState: 64, nAudioHead: 1, nAudioLayer: 1,
            nVocab: 51865, nTextCtx: 64, nTextState: 64, nTextHead: 1, nTextLayer: 1,
            nVideoState: 64, nVideoHead: 1, nVideoLayer: 1
        )
        let model = MWhisperFlamingoModel(config: tinyConfig)
        return try MWhisperFlamingoEngine(model: model, tokenizer: WhisperTokenizer())
    }

    func testRejectedModelRestoresIdleWithOriginalFlamingo() throws {
        let config = LiveSessionConfig(weightsURL: Self.repoRoot, mode: .asr, includePreviewImage: false)
        let original = try makeTinyEngine()
        let session = try LiveSessionController(engine: original, config: config)
        let invalid = FileManager.default.temporaryDirectory.appendingPathComponent("\(UUID()).safetensors")
        defer { try? FileManager.default.removeItem(at: invalid) }
        try MLX.save(arrays: ["unrelated": MLXArray(1)], url: invalid)
        let finished = expectation(description: "Rejected incomplete weights")
        session.switchModel(weightsURL: invalid) { result in
            if case .success = result { XCTFail("Accepted invalid weights") }
            finished.fulfill()
        }
        wait(for: [finished], timeout: 5)
        XCTAssertEqual(session.state, .idle)
        XCTAssertEqual(session.config.weightsURL, config.weightsURL)
        guard case let .flamingo(active) = session.engine else { return XCTFail("Lost original model") }
        XCTAssertTrue(active === original)
    }

    func testSessionCallbackCanReadStateAndUnsubscribe() throws {
        let config = LiveSessionConfig(weightsURL: Self.repoRoot, mode: .asr, includePreviewImage: false)
        let session = try LiveSessionController(engine: makeTinyEngine(), config: config)
        session.onStateChange = { [weak session] state in
            XCTAssertEqual(session?.state, state)
            session?.onStateChange = nil
        }
        XCTAssertTrue(session.toggleRecording())
        XCTAssertNil(session.onStateChange)
        XCTAssertFalse(session.toggleRecording())
        XCTAssertEqual(session.state, .idle)
    }

    func testEngineBeamSearchZeroVideoCancellationAnd30sCap() throws {
        let engine = try makeTinyEngine()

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
            )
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
        try MLX.save(arrays: ["x": MLXArray(1)], url: modelA)
        let usr = dirA.appendingPathComponent("aaa.safetensors")
        try MLX.save(arrays: ["x": MLXArray(1)], metadata: ["architecture": USR2Variant.basePlus.rawValue], url: usr)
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
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let base = directory.appendingPathComponent(USR2Variant.basePlus.filename)
        let huge = directory.appendingPathComponent("renamed.safetensors")
        let flamingo = directory.appendingPathComponent("small.safetensors")
        for (url, variant) in [(base, USR2Variant.basePlus), (huge, .huge)] {
            try MLX.save(arrays: ["x": MLXArray(1)], metadata: ["architecture": variant.rawValue], url: url)
        }
        try MLX.save(arrays: ["x": MLXArray(1)], url: flamingo)
        let models = [huge, flamingo, base]
        XCTAssertEqual(ModelPaths.preferredWeights(for: .vsr, in: models), base)
        XCTAssertEqual(ModelPaths.preferredWeights(for: .vsr, in: models, previous: huge), huge)
        XCTAssertEqual(ModelPaths.preferredWeights(for: .asr, in: models, previous: base), flamingo)
        XCTAssertEqual(ModelPaths.preferredWeights(for: .avsr, in: models), flamingo)
        XCTAssertNil(ModelPaths.preferredWeights(for: .vsr, in: [flamingo]))
        XCTAssertNil(ModelPaths.preferredWeights(for: .avsr, in: [huge, base]))
    }

    func testUSR2RejectsFrozenVideo() {
        XCTAssertFalse(USR2Engine.hasChangingFrames([]))
        XCTAssertFalse(USR2Engine.hasChangingFrames([[0, 1]]))
        XCTAssertFalse(USR2Engine.hasChangingFrames([[0, 1], [0, 1]]))
        XCTAssertTrue(USR2Engine.hasChangingFrames([[0, 1], [0, 1], [1, 0]]))
    }

    func testUSR2RelativePositionShift() {
        let input = MLXArray((0..<15).map { Float($0) }).reshaped(1, 1, 3, 5)
        let output = RelativeAttention.shift(input)
        XCTAssertEqual(output.shape, [1, 1, 3, 3])
        XCTAssertEqual(output.asArray(Float.self), [2, 3, 4, 6, 7, 8, 10, 11, 12])
    }

    func testModelCatalogAndDownloaderOfflineBehavior() async throws {
        XCTAssertEqual(ModelCatalog.entry(named: "usr2-huge")?.safetensorsFilename, USR2Variant.huge.filename)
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
        let returnedExisting = try await ModelDownloader.download(small, to: tempDir, convertToFP16: true) { event in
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
        let promotedURL = try await ModelDownloader.download(syntheticEntry, to: tempDir, convertToFP16: false)
        XCTAssertEqual(promotedURL.standardizedFileURL, tempDir.appendingPathComponent("synthetic.task").standardizedFileURL)
        XCTAssertEqual(try Data(contentsOf: promotedURL), payload)
        XCTAssertFalse(fm.fileExists(atPath: partURL.path))
    }

    func testANEAudioEncoderCanRetryAfterFailure() {
        let encoder = ANEAudioEncoder(bucketSizes: [1]) { _, mel, _, _, _, _ in
            guard mel[0] != 0 else { throw CancellationError() }
            return ([mel[0]], 1)
        }
        XCTAssertThrowsError(try encoder.encode(mel: MLXArray.zeros([1, 1, 1]), nAudioCtx: 1))

        let retried = expectation(description: "Audio encoder released its lock")
        DispatchQueue.global().async {
            let result = try? encoder.encode(mel: MLXArray.ones([1, 1, 1]), nAudioCtx: 1)
            XCTAssertEqual(result?.asArray(Float.self), [1])
            retried.fulfill()
        }
        wait(for: [retried], timeout: 5)
    }

    func testANEResEncoderAndMaskedAudioEncoderParityAndLive25FpsCache() throws {
        guard #available(macOS 27, *) else {
            throw XCTSkip("CoreAI ANE encoders require macOS 27+")
        }

        let fm = FileManager.default
        let tempDir = fm.temporaryDirectory.appendingPathComponent("mwhisper-ane-test-\(UUID().uuidString)")
        try fm.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: tempDir) }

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

        func fixtureRange(for key: String, shape: [Int]) -> ClosedRange<Float> {
            if key.hasSuffix(".running_var") { return 0.6...1.4 }
            if key.hasSuffix(".running_mean") { return -0.15...0.15 }
            if key.hasSuffix(".weight") {
                if key.contains(".bn") || key.hasSuffix("frontend3D.1.weight") || key.hasSuffix("downsample.1.weight") {
                    return 0.8...1.2
                }
                if key.contains("relu") || key.hasSuffix("frontend3D.2.weight") { return 0.05...0.35 }
                if shape.count >= 4 {
                    // Fan-in scaling keeps the convolution outputs in range for FP16.
                    let fanIn = shape.dropFirst().reduce(1, *)
                    let scale = (3 / Float(fanIn)).squareRoot()
                    return -scale...scale
                }
            }
            return key.hasSuffix(".bias") || key.contains("weight") ? -0.08...0.08 : -0.05...0.05
        }

        func writeFixture(_ model: Module, prefix: String = "", metadata: [String: String], to url: URL) throws {
            var arrays: [String: MLXArray] = [:]
            let parameters = model.parameters().flattened().sorted { $0.0 < $1.0 }
            for (key, tensor) in parameters where key.hasPrefix(prefix) {
                let range = fixtureRange(for: key, shape: tensor.shape)
                let values = (0..<tensor.size).map { _ in nextUniform(range.lowerBound, range.upperBound) }
                arrays[key] = MLXArray(values, tensor.shape)
            }
            try MLX.save(arrays: arrays, metadata: metadata, url: url)
        }

        let tinyConfig = WhisperFlamingoConfig(
            nMels: 80, nAudioCtx: 32, nAudioState: 64, nAudioHead: 4, nAudioLayer: 2,
            nVocab: 51865, nTextCtx: 32, nTextState: 64, nTextHead: 4, nTextLayer: 1,
            nVideoState: 64, nVideoHead: 4, nVideoLayer: 2
        )
        let flamingoURL = tempDir.appendingPathComponent("tiny_flamingo.safetensors")
        try writeFixture(
            MWhisperFlamingoModel(config: tinyConfig), metadata: tinyConfig.metadataDictionary(), to: flamingoURL
        )

        let usr2Prefix = "encoder.frontend_v."
        let usr2URL = tempDir.appendingPathComponent("tiny_usr2.safetensors")
        try writeFixture(
            USR2Model(.basePlus), prefix: usr2Prefix,
            metadata: ["architecture": USR2Variant.basePlus.rawValue], to: usr2URL
        )

        let scriptPath = Self.repoRoot.appendingPathComponent("scripts/compile_ane.py").path
        func runCompile(_ args: [String]) throws {
            let proc = Process()
            proc.executableURL = try XCTUnwrap(ANECompilerBridge.findUVExecutable())
            proc.arguments = ["run", "--offline", "--script", scriptPath] + args
            let errPipe = Pipe()
            proc.standardError = errPipe
            proc.standardOutput = FileHandle.nullDevice
            try proc.run()
            let msg = String(decoding: errPipe.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
            proc.waitUntilExit()
            if proc.terminationStatus != 0 {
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
        let stripped = Dictionary(uniqueKeysWithValues: usr2Arrays.map { key, value in
            (String(key.dropFirst(usr2Prefix.count)), value)
        })
        let report = try WeightLoader.applyWeights(stripped, into: mlxUsr2Res)
        XCTAssertEqual(report.tensorCount, usr2Arrays.count)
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

        let mlxEngine = try MWhisperFlamingoEngine(model: flamingoLoaded.model, tokenizer: WhisperTokenizer())
        let session = try LiveSessionController(
            engine: makeTinyEngine(),
            config: LiveSessionConfig(weightsURL: tempDir, language: "pl", mode: .asr, includePreviewImage: false)
        )
        let audio = (0..<5_760).map { i in 0.1 * sinf(Float(i) * 0.05) }
        do {
            ANEEncoders.liveQueue.suspend()
            defer { ANEEncoders.liveQueue.resume() }
            let ready = expectation(description: "Second Flamingo is ready before ANE specialization")
            session.switchModel(weightsURL: flamingoURL) { result in
                if case let .failure(error) = result { XCTFail("Switch failed: \(error)") }
                ready.fulfill()
            }
            wait(for: [ready], timeout: 10)
            XCTAssertEqual(session.state, .idle)
            XCTAssertEqual(session.config.weightsURL, flamingoURL)
            XCTAssertEqual(session.config.language, "pl")
            XCTAssertEqual(session.config.mode, .asr)
            guard case let .flamingo(active) = session.engine else { return XCTFail("Missing Flamingo") }
            XCTAssertNil(active.aneAudioEncoder)
            XCTAssertNil(active.aneResEncoder)
            let result = try active.decode(
                audioSamples16k: audio, normalizedVideoFrames88x88: frames9, options: DecodeOptions(maxNewTokens: 4)
            )
            XCTAssertEqual(result.videoFrames, 9)
        }
        ANEEncoders.liveQueue.sync {}
        guard case let .flamingo(aneEngine) = session.engine else { return XCTFail("Missing Flamingo") }
        XCTAssertNotNil(aneEngine.aneResEncoder)
        XCTAssertNotNil(aneEngine.aneAudioEncoder)
        for mode in [DecodeMode.asr, DecodeMode.avsr] {
            let opts = DecodeOptions(language: "en", mode: mode, maxNewTokens: 4)
            let rAne = try aneEngine.decode(audioSamples16k: audio, normalizedVideoFrames88x88: frames9, options: opts)
            let rMlx = try mlxEngine.decode(audioSamples16k: audio, normalizedVideoFrames88x88: frames9, options: opts)
            XCTAssertEqual(rAne.generatedTokens, rMlx.generatedTokens, "Token mismatch in \(mode.rawValue)")
            XCTAssertEqual(rAne.videoFrames, mode == .avsr ? 9 : 0)
        }
    }
}
