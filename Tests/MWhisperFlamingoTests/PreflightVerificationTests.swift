import Foundation
import MLX
import MLXNN
@testable import MWhisperFlamingo
import XCTest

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

    private static func loadDemoInputs(
        audioSampleLimit: Int? = nil,
        videoFrames: Int? = nil
    ) throws -> (audio: [Float], mel: MLXArray, video: MLXArray) {
        guard FileManager.default.fileExists(atPath: demoWav.path),
              FileManager.default.fileExists(atPath: demoMP4.path) else {
            throw XCTSkip("Demo files not present in models/demo/")
        }
        let fullAudio = try WavReader.loadMono16k(url: demoWav)
        let audio = audioSampleLimit.map { Array(fullAudio.prefix($0)) } ?? fullAudio
        let mel = AudioPreprocessor.shared.logMelSpectrogram(audio: audio)
        let frames = videoFrames ?? VideoPreprocessor.expectedVideoFrameCount(audioSampleCount: audio.count)
        let video = try XCTUnwrap(VideoPreprocessor.loadVideoMP4(url: demoMP4, targetFrameCount: frames))
        return (audio, mel, video)
    }

    func testRealDemoClipPreprocessingAndVisualCapture() throws {
        let (audio, mel, video) = try Self.loadDemoInputs()
        let targetFrames = VideoPreprocessor.expectedVideoFrameCount(audioSampleCount: audio.count)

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

    func testSmallCheckpointMatchesEveryModelParameter() throws {
        let url = Self.repoRoot.appendingPathComponent("models/" + ModelPaths.defaultWeightsFilename)
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw XCTSkip("Converted small checkpoint unavailable")
        }
        let (model, report) = try WeightLoader.loadModel(from: url)
        XCTAssertEqual(model.config, .small)
        XCTAssertEqual(model.parameters().flattened().count, report.tensorCount)
        XCTAssertEqual(report.totalParams, 650_936_410, accuracy: 5_000_000)
    }

    func testFullSmallModelMetalForwardAndKVCacheParity() throws {
        // Use a real 0.64 s slice (16 video frames, 10,240 audio samples) for fast GPU validation.
        let (_, mel, video) = try Self.loadDemoInputs(audioSampleLimit: 10_240, videoFrames: 16)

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
                "ff_gate": MLXArray([Float(0.3)])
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
}
