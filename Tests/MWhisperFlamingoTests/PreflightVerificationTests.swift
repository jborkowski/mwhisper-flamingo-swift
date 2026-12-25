import Foundation
import MLX
import MLXNN
import XCTest
@testable import MWhisperFlamingo

final class PreflightVerificationTests: XCTestCase {
    private static let repoRoot: URL = URL(fileURLWithPath: #filePath)
        .deletingLastPathComponent()
        .deletingLastPathComponent()
        .deletingLastPathComponent()

    private static var demoWav: URL {
        repoRoot.appendingPathComponent("models/demo/muavic_en_aoGJP02CtPA_00002.wav")
    }

    private static var demoMP4: URL {
        repoRoot.appendingPathComponent("models/demo/muavic_en_aoGJP02CtPA_00002.mp4")
    }

    func testRealDemoClipPreprocessingAndVisualCapture() throws {
        guard FileManager.default.fileExists(atPath: Self.demoWav.path),
              FileManager.default.fileExists(atPath: Self.demoMP4.path) else {
            throw XCTSkip("Demo files not present in models/demo/")
        }

        let audio = try WavReader.loadMono16k(url: Self.demoWav)
        let mel = AudioPreprocessor.shared.logMelSpectrogram(audio: audio)
        let targetFrames = VideoPreprocessor.expectedVideoFrameCount(audioSampleCount: audio.count)
        let video = try XCTUnwrap(VideoPreprocessor.loadVideoMP4(url: Self.demoMP4, targetFrameCount: targetFrames))

        XCTAssertEqual(mel.shape[0], 1)
        XCTAssertEqual(mel.shape[1], 80)
        XCTAssertEqual(mel.shape[2], audio.count / 160)
        XCTAssertEqual(video.shape[0], 1)
        XCTAssertEqual(video.shape[2], 88)
        XCTAssertEqual(video.shape[3], 88)
        XCTAssertEqual(video.shape[4], 1)
        XCTAssertLessThanOrEqual(video.shape[1], targetFrames)
        XCTAssertGreaterThan(video.shape[1], 100)

        let melStats = TensorStats.compute(name: "mel", array: mel)
        let videoStats = TensorStats.compute(name: "video_88x88", array: video)
        XCTAssertTrue(melStats.allFinite)
        XCTAssertGreaterThan(melStats.std, 0.1)
        XCTAssertTrue(videoStats.allFinite)
        XCTAssertGreaterThan(videoStats.std, 0.1)

        print(String(
            format: "CAPTURE mel=%@ finite=%@ mean=%.4f std=%.4f min=%.4f max=%.4f",
            "\(melStats.shape)", "\(melStats.allFinite)", melStats.mean, melStats.std, melStats.minVal, melStats.maxVal
        ))
        print(String(
            format: "CAPTURE video=%@ finite=%@ mean=%.4f std=%.4f min=%.4f max=%.4f",
            "\(videoStats.shape)", "\(videoStats.allFinite)", videoStats.mean, videoStats.std, videoStats.minVal, videoStats.maxVal
        ))

        // Render frame 0 (88x88 crop) as a compact 22x11 grayscale ASCII preview.
        let frame0 = video[0, 0, 0..., 0..., 0].asArray(Float.self)
        let ramp = Array(" .:-=+*#%@")
        print("FRAME 0 (88x88 mouth crop, normalized -> [0,1]):")
        for by in 0..<11 {
            var line = ""
            for bx in 0..<22 {
                var sum: Float = 0
                for dy in 0..<8 {
                    for dx in 0..<4 {
                        let norm = frame0[(by * 8 + dy) * 88 + (bx * 4 + dx)]
                        let pixel = max(0, min(1, norm * 0.165 + 0.421))
                        sum += pixel
                    }
                }
                let avg = sum / 32.0
                let idx = min(ramp.count - 1, max(0, Int((avg * Float(ramp.count - 1)).rounded())))
                line.append(ramp[idx])
            }
            print("  |\(line)|")
        }
    }

    func testRealCheckpointDataPklMatchesSmallModelKeysAndShapes() throws {
        let fullPt = Self.repoRoot.appendingPathComponent("models/whisper-flamingo_multi-all_small.pt")
        let part0 = Self.repoRoot.appendingPathComponent("models/.parts/part_00")

        let pklData: Data
        if FileManager.default.fileExists(atPath: fullPt.path) {
            let archive = try ZipArchive(url: fullPt)
            let entry = try XCTUnwrap(archive.orderedEntries.first(where: { $0.name.hasSuffix("/data.pkl") || $0.name == "data.pkl" }))
            pklData = try archive.readData(entry)
        } else if FileManager.default.fileExists(atPath: part0.path) {
            let chunk = try Data(contentsOf: part0, options: .mappedIfSafe)
            pklData = try Self.extractFirstStoredZipEntry(from: chunk)
        } else {
            throw XCTSkip("Neither full checkpoint nor part_00 present")
        }

        var reader = PickleReader(data: pklData)
        let root = try reader.parse()
        let rootDict = try XCTUnwrap(root.dictValue)
        let stateDict = try XCTUnwrap(rootDict["state_dict"]?.dictValue)

        var rawShapes: [String: [Int]] = [:]
        for (k, v) in stateDict.entries {
            guard let sourceName = k.stringValue, case .tensor(let ref) = v else { continue }
            let key = sourceName.hasPrefix("model.") ? String(sourceName.dropFirst(6)) : sourceName
            rawShapes[key] = ref.shape
        }

        var expectedExported: [String: [Int]] = [:]
        var skipped: [String] = []
        var handled = Set<String>()

        for key in rawShapes.keys.sorted() {
            if handled.contains(key) { continue }
            if SafetensorsConverter.shouldSkipKey(key) {
                skipped.append(key)
                handled.insert(key)
                continue
            }
            if key.hasSuffix(".weight_g") {
                let prefix = String(key.dropLast(".weight_g".count))
                let vKey = "\(prefix).weight_v"
                if let vShape = rawShapes[vKey], vShape.count == 3 {
                    expectedExported["\(prefix).weight"] = [vShape[0], vShape[2], vShape[1]]
                    handled.insert(key)
                    handled.insert(vKey)
                    continue
                }
            }
            if key.hasSuffix(".weight_v") { continue }

            let shape = rawShapes[key]!
            if key.hasSuffix(".weight") {
                switch shape.count {
                case 5: expectedExported[key] = [shape[0], shape[2], shape[3], shape[4], shape[1]]
                case 4: expectedExported[key] = [shape[0], shape[2], shape[3], shape[1]]
                case 3: expectedExported[key] = [shape[0], shape[2], shape[1]]
                default: expectedExported[key] = shape
                }
            } else {
                expectedExported[key] = shape
            }
            handled.insert(key)
        }

        let model = MWhisperFlamingoModel(config: .small)
        let modelFlat = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        let modelKeys = Set(modelFlat.keys)
        let ckptKeys = Set(expectedExported.keys)

        let missing = modelKeys.subtracting(ckptKeys).sorted()
        let unexpected = ckptKeys.subtracting(modelKeys).sorted()
        var shapeMismatches: [String] = []
        var totalParams = 0

        for key in modelKeys.intersection(ckptKeys).sorted() {
            let mShape = modelFlat[key]!.shape
            let cShape = expectedExported[key]!
            if key == "encoder.video_projection_scalar" && mShape.reduce(1, *) == 1 && cShape.reduce(1, *) == 1 {
                totalParams += 1
                continue
            }
            if mShape != cShape {
                shapeMismatches.append("\(key): model=\(mShape) ckpt=\(cShape)")
            }
            totalParams += mShape.reduce(1, *)
        }

        print("PKL AUDIT: ckpt_tensors=\(ckptKeys.count) model_tensors=\(modelKeys.count) total_params=\(totalParams) skipped=\(skipped.count)")
        print("PKL SKIPPED: \(skipped.joined(separator: ", "))")
        XCTAssertTrue(missing.isEmpty, "Missing in checkpoint: \(missing.prefix(20))")
        XCTAssertTrue(unexpected.isEmpty, "Unexpected in checkpoint: \(unexpected.prefix(20))")
        XCTAssertTrue(shapeMismatches.isEmpty, "Shape mismatches: \(shapeMismatches.prefix(20))")
        XCTAssertEqual(totalParams, 650_936_410, accuracy: 5_000_000)
    }

    func testFullSmallModelMetalForwardAndKVCacheParity() throws {
        guard FileManager.default.fileExists(atPath: Self.demoWav.path),
              FileManager.default.fileExists(atPath: Self.demoMP4.path) else {
            throw XCTSkip("Demo files not present in models/demo/")
        }

        // Use a real 0.64 s slice (16 video frames, 10,240 audio samples) for fast GPU validation.
        let fullAudio = try WavReader.loadMono16k(url: Self.demoWav)
        let audioSlice = Array(fullAudio.prefix(10_240))
        let mel = AudioPreprocessor.shared.logMelSpectrogram(audio: audioSlice)
        let video = try XCTUnwrap(VideoPreprocessor.loadVideoMP4(url: Self.demoMP4, targetFrameCount: 16))

        let model = MWhisperFlamingoModel(config: .small)
        let xa = model.encodeAudio(mel)
        let xv = model.encodeVideo(video)
        eval(xa, xv)

        let xaStats = TensorStats.compute(name: "xa", array: xa)
        let xvStats = TensorStats.compute(name: "xv", array: xv)
        XCTAssertEqual(xa.shape, [1, 32, 768])
        XCTAssertEqual(xv.shape, [1, 16, 768])
        XCTAssertTrue(xaStats.allFinite)
        XCTAssertTrue(xvStats.allFinite)
        XCTAssertGreaterThan(xaStats.std, 0)
        XCTAssertGreaterThan(xvStats.std, 0)

        // Set non-zero gates so the gated cross-attention path is exercised.
        for block in model.decoder.blocks {
            _ = block.update(parameters: ModuleParameters.unflattened([
                "attn_gate": MLXArray([Float(0.5)]),
                "ff_gate": MLXArray([Float(0.3)]),
            ]))
        }

        let prompt: [Int32] = [50258, 50259, 50359, 50363]
        let promptArr = MLXArray(prompt, [1, prompt.count])

        for (label, visual) in [("asr", nil as MLXArray?), ("avsr", xv)] {
            var fullCache = model.decoder.emptyCache()
            let fullLogits = model.decode(tokens: promptArr, xa: xa, xv: visual, cache: &fullCache)
            eval(fullLogits)
            XCTAssertEqual(fullLogits.shape, [1, 4, 51865])

            // Feed first 3 tokens, then token 4 with KV cache, and compare last step logits.
            var stepCache = model.decoder.emptyCache()
            let prefixArr = MLXArray(Array(prompt.prefix(3)), [1, 3])
            _ = model.decode(tokens: prefixArr, xa: xa, xv: visual, cache: &stepCache)
            let lastTok = MLXArray([prompt[3]], [1, 1])
            let stepLogits = model.decode(tokens: lastTok, xa: xa, xv: visual, cache: &stepCache)
            eval(stepLogits)

            let diff = abs(fullLogits[0, 3, 0...] - stepLogits[0, 0, 0...]).max().item(Float.self)
            print(String(format: "METAL KV-CACHE [%@]: max_abs_diff=%.6f", label, diff))
            XCTAssertLessThan(diff, 1e-3, "KV cache mismatch in \(label) mode")
        }

        // Verify replacing real video frames with zeros changes step-0 logits when gates are non-zero.
        let zeroXv = model.encodeVideo(MLXArray.zeros(like: video))
        var cReal = model.decoder.emptyCache()
        var cZero = model.decoder.emptyCache()
        let logitsReal = model.decode(tokens: promptArr, xa: xa, xv: xv, cache: &cReal)[0, 3, 0...]
        let logitsZero = model.decode(tokens: promptArr, xa: xa, xv: zeroXv, cache: &cZero)[0, 3, 0...]
        eval(logitsReal, logitsZero)
        let visualDiff = abs(logitsReal - logitsZero).max().item(Float.self)
        print(String(format: "METAL VISUAL-DIFF (real vs zero video): max_abs_diff=%.6f", visualDiff))
        XCTAssertGreaterThan(visualDiff, 1e-4)
        print(String(format: "METAL PEAK MEMORY: %.1f MB", Double(MLX.Memory.peakMemory) / (1024.0 * 1024.0)))
    }

    private static func extractFirstStoredZipEntry(from chunk: Data) throws -> Data {
        func u16(_ off: Int) -> UInt16 {
            chunk.withUnsafeBytes { raw in
                let p = raw.baseAddress!.advanced(by: off).assumingMemoryBound(to: UInt8.self)
                return UInt16(p[0]) | (UInt16(p[1]) << 8)
            }
        }
        func u32(_ off: Int) -> UInt32 {
            chunk.withUnsafeBytes { raw in
                let p = raw.baseAddress!.advanced(by: off).assumingMemoryBound(to: UInt8.self)
                return UInt32(p[0]) | (UInt32(p[1]) << 8) | (UInt32(p[2]) << 16) | (UInt32(p[3]) << 24)
            }
        }
        guard chunk.count > 30, u32(0) == 0x04034b50 else {
            throw NSError(domain: "Preflight", code: 1, userInfo: [NSLocalizedDescriptionKey: "Invalid local header"])
        }
        let nameLen = Int(u16(26))
        let extraLen = Int(u16(28))
        let payloadStart = 30 + nameLen + extraLen
        let declaredSize = Int(u32(18))
        if declaredSize > 0 && payloadStart + declaredSize <= chunk.count {
            return chunk[(chunk.startIndex + payloadStart)..<(chunk.startIndex + payloadStart + declaredSize)]
        }
        // PyTorch ZIP writes data descriptor (PK\x07\x08) after payload when bit 3 is set.
        let sig: [UInt8] = [0x50, 0x4B, 0x07, 0x08]
        let nextSig: [UInt8] = [0x50, 0x4B, 0x03, 0x04]
        let bytes = [UInt8](chunk.prefix(min(chunk.count, 16 * 1024 * 1024)))
        for i in payloadStart..<(bytes.count - 4) {
            if bytes[i] == sig[0] && bytes[i + 1] == sig[1] && bytes[i + 2] == sig[2] && bytes[i + 3] == sig[3] {
                return Data(bytes[payloadStart..<i])
            }
            if bytes[i] == nextSig[0] && bytes[i + 1] == nextSig[1] && bytes[i + 2] == nextSig[2] && bytes[i + 3] == nextSig[3] {
                return Data(bytes[payloadStart..<i])
            }
        }
        throw NSError(domain: "Preflight", code: 2, userInfo: [NSLocalizedDescriptionKey: "Could not locate end of data.pkl in part_00"])
    }
}
