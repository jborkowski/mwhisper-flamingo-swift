import AVFoundation
import CoreVideo
import Foundation
import MLX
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
                px[0] = b
                px[1] = g
                px[2] = r
                px[3] = 255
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

    func testMouthCropperSmoothingAndShortFallback() {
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
        let smoothed = try! XCTUnwrap(s1.roi)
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
            let chunkFrames = 1024
            var output: [Float] = []

            var pos = 0
            while pos < totalInputFrames {
                let count = min(chunkFrames, totalInputFrames - pos)
                let buf = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(count)))
                buf.frameLength = AVAudioFrameCount(count)
                for ch in 0..<Int(cfg.channels) {
                    let dst = buf.floatChannelData![ch]
                    for i in 0..<count {
                        let t = Double(pos + i) / cfg.sampleRate
                        dst[i] = Float(0.5 * sin(2.0 * Double.pi * 1000.0 * t))
                    }
                }
                output.append(contentsOf: try resampler.convert(buf))
                pos += count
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
        let chunk = 1024
        var idx = 0
        while idx < rawAudio.count {
            let n = min(chunk, rawAudio.count - idx)
            let buf = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: format16k, frameCapacity: AVAudioFrameCount(n)))
            buf.frameLength = AVAudioFrameCount(n)
            rawAudio.withUnsafeBufferPointer { src in
                buf.floatChannelData![0].update(from: src.baseAddress!.advanced(by: idx), count: n)
            }
            resampledAudio.append(contentsOf: try resampler.convert(buf))
            idx += n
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

    func testD435StreamProtocolRoundTrip() throws {
        let ready = D435StreamProtocol.encodeReadyPacket(status: 0)
        XCTAssertEqual(ready.count, D435StreamProtocol.readyPacketBytes)
        XCTAssertEqual(D435StreamProtocol.decodeReadyPacket(ready), 0)
        XCTAssertNil(D435StreamProtocol.decodeReadyPacket([UInt8](repeating: 0, count: 8)))

        let tensor = (0..<VideoPreprocessor.cropPixels).map { Float($0) * 0.001 - 1.5 }
        let roi96 = (0..<(96 * 96)).map { UInt8($0 & 0xFF) }
        let prevW = 16
        let prevH = 12
        let preview = (0..<(prevW * prevH * 3)).map { UInt8(($0 * 7) & 0xFF) }
        let quad: [Float] = [100.5, 200.25, 300.0, 201.5, 299.5, 350.0, 101.25, 349.75]
        let flags = D435StreamProtocol.flagHasEmitted
            | D435StreamProtocol.flagHasRoi
            | D435StreamProtocol.flagPoseOk
            | D435StreamProtocol.flagHasQuad3d
            | D435StreamProtocol.flagHasPreviewRGB
            | D435StreamProtocol.flagHasRoi96

        let packet = D435StreamProtocol.Packet(
            flags: flags,
            hostMonotonicNs: 123_456_789_012_345,
            warpMode: 1,
            frameWidth: 1280,
            frameHeight: 720,
            previewWidth: prevW,
            previewHeight: prevH,
            yawDeg: -3.25,
            pitchDeg: 4.5,
            noseDepthM: 0.46,
            quad3dPx: quad,
            tensor88x88: tensor,
            roi96x96Gray: roi96,
            previewRGB: preview
        )

        let encoded = D435StreamProtocol.encodePacket(packet)
        XCTAssertEqual(
            encoded.count,
            D435StreamProtocol.frameHeaderBytes + tensor.count * 4 + roi96.count + preview.count
        )
        let decoded = try XCTUnwrap(D435StreamProtocol.decodePacket(encoded))
        XCTAssertEqual(decoded, packet)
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
        try Data().write(to: modelA)
        try Data().write(to: modelB)

        let dirs = ModelPaths.searchDirectories(explicitDir: dirA, weightsURL: modelA)
        XCTAssertEqual(dirs.first, dirA.standardizedFileURL)
        XCTAssertEqual(dirs.filter { $0 == dirA.standardizedFileURL }.count, 1)

        // Falls back to an existing .safetensors when default small weights are absent.
        let fallback = ModelPaths.resolveDefaultWeightsURL(explicitDir: dirA)
        if !fm.fileExists(atPath: dirA.appendingPathComponent(ModelPaths.defaultWeightsFilename).path) {
            XCTAssertTrue(fm.fileExists(atPath: fallback.path))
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
}
