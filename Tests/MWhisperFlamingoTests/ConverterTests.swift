import Foundation
import MLX
@testable import MWhisperFlamingo
import XCTest

final class ConverterTests: XCTestCase {
    private let fixture = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
        .deletingLastPathComponent().appendingPathComponent("Fixtures/flamingo.zip")

    func testConvertsStridedTorchViewsAndBothWeightNormFormats() throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: directory) }
        let url = directory.appendingPathComponent("weights.safetensors")
        for fp16 in [false, true] {
            try SafetensorsConverter.convert(inputURL: fixture, outputURL: url, fp16: fp16)
            let (weights, metadata) = try MLX.loadArraysAndMetadata(url: url)
            XCTAssertEqual(metadata["format"], "mlx")
            XCTAssertEqual(metadata["n_audio_head"], "2")
            XCTAssertEqual(metadata["layer_norm_first"], "true")
            let conv = try XCTUnwrap(weights["encoder.conv1.weight"])
            XCTAssertEqual(conv.dtype, fp16 ? .float16 : .float32)
            XCTAssertEqual(conv.shape, [64, 3, 2])
            XCTAssertEqual(conv.asArray(Float.self), (3..<387).map(Float.init))
            for key in ["encoder.video_projection_scalar", "decoder.blocks.0.ff_gate", "encoder.video_model.bn1.running_mean"] {
                XCTAssertEqual(weights[key]?.dtype, .float32)
            }
            let prefix = "encoder.video_model."
            XCTAssertEqual(weights[prefix + "conv2d.weight"]?.shape, [1, 2, 3, 2])
            XCTAssertEqual(weights[prefix + "conv3d.weight"]?.shape, [1, 2, 2, 3, 2])
            XCTAssertFalse(weights.keys.contains { $0.contains("w2v_model") || $0.contains("num_batches") })
            for key in ["feature_extractor_audio.weight", "mask_emb", "final_proj.weight"] {
                XCTAssertNil(weights[prefix + key])
            }
            for name in ["legacy", "new"] {
                let folded = try XCTUnwrap(weights[prefix + name + ".weight"])
                XCTAssertEqual(folded.shape, [1, 4, 2])
                let expected: [Float] = [1.2, 1.6, -15.0 / 13, -36.0 / 13, 0.005, 0, 0, 0]
                let values = folded.asArray(Float.self)
                XCTAssertEqual(values, fp16 ? expected.map { Float(Float16($0)) } : expected)
            }
        }
        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: directory.path), [url.lastPathComponent])
    }

    func testBadCheckpointLeavesExistingWeightsIntact() throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let url = directory.appendingPathComponent("weights.safetensors")
        let input = directory.appendingPathComponent("truncated.pt")
        let original = Data([1, 2, 3])
        try original.write(to: url)
        try Data().write(to: input)
        XCTAssertThrowsError(try SafetensorsConverter.convert(inputURL: input, outputURL: url, fp16: true))
        XCTAssertEqual(try Data(contentsOf: url), original)
    }

    func testConfigInferenceAcrossSmallMediumLargeAndVideoOnly() throws {
        let cases: [(config: WhisperFlamingoConfig, label: String)] = [
            (.small, "small"),
            (.medium, "medium"),
            (.largeV2, "large-v2"),
            (
                WhisperFlamingoConfig(
                    nVideoState: 768, nVideoHead: 12, nVideoLayer: 12,
                    videoLayerNormDim: 768, layerNormFirst: false
                ),
                "video-only-base-postln"
            )
        ]

        for (expected, label) in cases {
            let pyShapes = makeMinimalShapes(for: expected, isPyTorchLayout: true)
            let inferredPy = try WhisperFlamingoConfig.infer(
                fromTensorShapes: pyShapes,
                isPyTorchLayout: true
            )
            XCTAssertEqual(inferredPy, expected, "PyTorch layout mismatch for \(label)")

            let mlxShapes = makeMinimalShapes(for: expected, isPyTorchLayout: false)
            let inferredMlx = try WhisperFlamingoConfig.infer(
                fromTensorShapes: mlxShapes,
                metadata: expected.metadataDictionary(),
                isPyTorchLayout: false
            )
            XCTAssertEqual(inferredMlx, expected, "MLX layout mismatch for \(label)")
        }

        // Verify metadata override works for non-standard layerNormFirst.
        let smallShapes = makeMinimalShapes(for: .small, isPyTorchLayout: true)
        let overrideCfg = try WhisperFlamingoConfig.infer(
            fromTensorShapes: smallShapes,
            metadata: ["hp.layer_norm_first": "false"],
            isPyTorchLayout: true
        )
        XCTAssertFalse(overrideCfg.layerNormFirst)
    }

    func testW2VModelNestedPrefixLargeV2Inference() throws {
        var rawShapes: [String: [Int]] = [
            "encoder.conv1.weight": [1280, 80, 3],
            "encoder.positional_embedding": [1500, 1280],
            "decoder.token_embedding.weight": [51865, 1280],
            "decoder.positional_embedding": [448, 1280],
            "encoder.video_projection.weight": [1280, 1024],
            "encoder.video_model.w2v_model.feature_extractor_video.proj.weight": [1024, 512],
            "encoder.video_model.w2v_model.layer_norm.weight": [2048],
            "encoder.video_model.w2v_model.post_extract_proj.weight": [1024, 2048],
            "encoder.video_model.w2v_model.encoder.layer_norm.weight": [1024]
        ]
        for layer in 0..<32 {
            rawShapes["encoder.blocks.\(layer).attn.query.weight"] = [1280, 1280]
            rawShapes["decoder.blocks.\(layer).attn.query.weight"] = [1280, 1280]
        }
        for layer in 0..<24 {
            rawShapes["encoder.video_model.w2v_model.encoder.layers.\(layer).self_attn.q_proj.weight"] = [1024, 1024]
        }

        let inferredRaw = try WhisperFlamingoConfig.infer(fromTensorShapes: rawShapes, isPyTorchLayout: true)
        XCTAssertEqual(inferredRaw, .largeV2)
        XCTAssertEqual(inferredRaw.nVocab, 51865)
    }

    private func makeMinimalShapes(
        for cfg: WhisperFlamingoConfig,
        isPyTorchLayout: Bool
    ) -> [String: [Int]] {
        var shapes: [String: [Int]] = [
            "encoder.conv1.weight": isPyTorchLayout
                ? [cfg.nAudioState, cfg.nMels, 3]
                : [cfg.nAudioState, 3, cfg.nMels],
            "encoder.positional_embedding": [cfg.nAudioCtx, cfg.nAudioState],
            "decoder.token_embedding.weight": [cfg.nVocab, cfg.nTextState],
            "decoder.positional_embedding": [cfg.nTextCtx, cfg.nTextState],
            "encoder.video_model.feature_extractor_video.proj.weight": [cfg.videoFeatureDim, 512],
            "encoder.video_model.layer_norm.weight": [cfg.videoLayerNormDim],
            "encoder.video_model.post_extract_proj.weight": [cfg.nVideoState, cfg.videoLayerNormDim],
            "encoder.video_model.encoder.layer_norm.weight": [cfg.nVideoState],
            "encoder.video_projection.weight": [cfg.nAudioState, cfg.nVideoState]
        ]
        for layer in 0..<cfg.nAudioLayer {
            shapes["encoder.blocks.\(layer).attn.query.weight"] = [cfg.nAudioState, cfg.nAudioState]
        }
        for layer in 0..<cfg.nTextLayer {
            shapes["decoder.blocks.\(layer).attn.query.weight"] = [cfg.nTextState, cfg.nTextState]
        }
        for layer in 0..<cfg.nVideoLayer {
            shapes["encoder.video_model.encoder.layers.\(layer).self_attn.q_proj.weight"] = [cfg.nVideoState, cfg.nVideoState]
        }
        return shapes
    }
}
