import Foundation
import MLX
import XCTest
@testable import MWhisperFlamingo

final class ConverterTests: XCTestCase {
    func testPickleBatchedDictionaryAndListUpdates() throws {
        var reader = PickleReader(data: Data("}(U\u{1}a]K\u{1}a(K\u{2}K\u{3}eu(U\u{1}bK\u{4}u.".utf8))
        let dict = try XCTUnwrap(reader.parse().dictValue)
        XCTAssertEqual(dict["a"]?.listValues?.compactMap(\.intValue), [1, 2, 3])
        XCTAssertEqual(dict["b"]?.intValue, 4)
    }

    func testFoldWeightNormDim2() throws {
        let g: [Float] = [2, -3, 0.5, 4]
        let v: [Float] = [
             1,  3,  1e-14, 0,
            -2,  0, -2e-14, 0,
             3,  4,      0, 0,
             4, -5,      0, 0,
             5,  0,      0, 0,
            -6, 12,      0, 0,
        ]
        let folded = try WeightTransforms.foldWeightNormDim2(
            name: "pos_conv", weightG: g, shapeG: [1, 1, 4],
            weightV: v, shapeV: [2, 3, 4]
        )
        guard folded.count == v.count else {
            return XCTFail("Expected \(v.count) folded weights, got \(folded.count)")
        }

        // Column norms span regular, sub-epsilon, and zero inputs.
        let norms: [Double] = [sqrt(91.0), sqrt(194.0), sqrt(5.0) * 1e-14, 0]
        for index in v.indices {
            let k = index % 4
            let expected = Double(g[k]) * Double(v[index]) / max(norms[k], 1e-12)
            XCTAssertEqual(Double(folded[index]), expected, accuracy: 1e-6, "Element \(index)")
        }
    }

    func testConvolutionTransposesMoveInputChannelsLast() {
        checkTranspose(kernel: [4], transform: WeightTransforms.transposeConv1d)
        checkTranspose(kernel: [4, 5], transform: WeightTransforms.transposeConv2d)
        checkTranspose(kernel: [4, 5, 6], transform: WeightTransforms.transposeConv3d)
    }

    private func checkTranspose(
        kernel: [Int],
        transform: ([Float], [Int]) -> ([Float], [Int]),
        file: StaticString = #filePath,
        line: UInt = #line
    ) {
        let spatialCount = kernel.reduce(1, *)
        let source = (0..<(2 * 3 * spatialCount)).map { Float($0) }
        let (values, shape) = transform(source, [2, 3] + kernel)
        XCTAssertEqual(shape, [2] + kernel + [3], file: file, line: line)

        var expected: [Float] = []
        for output in 0..<2 {
            for position in 0..<spatialCount {
                for input in 0..<3 {
                    expected.append(source[(output * 3 + input) * spatialCount + position])
                }
            }
        }
        XCTAssertEqual(values, expected, file: file, line: line)
    }

    func testSafetensorsRoundTripWithMLX() throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }

        let url = directory.appendingPathComponent("weights.safetensors")
        let full: [Float] = [1.0001, -3.25, 0, 42]
        let half: [Float] = [-2.5, 0.125, 1, 0.1, 8, 1024]
        let records = [
            SafetensorsWriter.TensorRecord(
                name: "weights", dtype: "F16", shape: [2, 3],
                data: WeightTransforms.float32ToRawBytes(half, dtype: .f16)
            ),
            SafetensorsWriter.TensorRecord(
                name: "bias", dtype: "F32", shape: [4],
                data: WeightTransforms.float32ToRawBytes(full, dtype: .f32)
            ),
        ]
        try SafetensorsWriter.write(tensors: records, metadata: ["format": "mlx"], to: url)

        let arrays = try MLX.loadArrays(url: url)
        XCTAssertEqual(arrays.count, 2)
        let bias = try XCTUnwrap(arrays["bias"])
        XCTAssertEqual(bias.dtype, .float32)
        XCTAssertEqual(bias.shape, [4])
        XCTAssertEqual(bias.asArray(Float.self), full)
        let weights = try XCTUnwrap(arrays["weights"])
        XCTAssertEqual(weights.dtype, .float16)
        XCTAssertEqual(weights.shape, [2, 3])
        XCTAssertEqual(weights.asArray(Float.self), half.map { Float(Float16($0)) })
    }

    func testSkippedCheckpointKeys() {
        for key in [
            "encoder.video_model.bn1.num_batches_tracked",
            "encoder.video_model.feature_extractor_audio.proj.weight",
            "encoder.video_model.final_proj.bias",
            "encoder.video_model.label_embs_concat",
            "encoder.video_model.mask_emb",
        ] {
            XCTAssertTrue(SafetensorsConverter.shouldSkipKey(key), key)
        }
        for key in [
            "encoder.video_model.feature_extractor_video.proj.weight",
            "encoder.video_model.bn1.running_mean",
            "encoder.conv1.weight",
        ] {
            XCTAssertFalse(SafetensorsConverter.shouldSkipKey(key), key)
        }
    }

    func testFloat32CheckpointKeys() {
        for key in [
            "encoder.norm.running_mean",
            "encoder.norm.running_var",
            "encoder.video_model.frontend3D.1.weight",
            "encoder.video_model.bn1.bias",
            "encoder.video_model.bn2.weight",
            "encoder.video_model.downsample.1.weight",
            "decoder.blocks.0.attn_gate",
            "decoder.blocks.0.ff_gate",
            "encoder.video_projection_scalar",
        ] {
            XCTAssertTrue(SafetensorsConverter.shouldKeepFloat32(key), key)
        }
        for key in [
            "encoder.video_model.frontend3D.0.weight",
            "decoder.blocks.0.attn.query.weight",
            "encoder.conv1.bias",
        ] {
            XCTAssertFalse(SafetensorsConverter.shouldKeepFloat32(key), key)
        }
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
            ),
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

    func testW2VModelNestedPrefixNormalizationAndLargeV2Inference() throws {
        let nestedSource = "model.encoder.video_model.w2v_model.encoder.layers.0.self_attn.q_proj.weight"
        XCTAssertEqual(
            SafetensorsConverter.normalizeCheckpointKey(nestedSource),
            "encoder.video_model.encoder.layers.0.self_attn.q_proj.weight"
        )
        for skip in [
            "encoder.video_model.w2v_model.feature_extractor_audio.proj.weight",
            "encoder.video_model.w2v_model.final_proj.weight",
            "encoder.video_model.w2v_model.label_embs_concat",
            "encoder.video_model.w2v_model.mask_emb",
        ] {
            XCTAssertTrue(SafetensorsConverter.shouldSkipKey(skip), skip)
        }

        // Verify raw unnormalized .w2v_model.* PyTorch shapes infer large-v2 (nVocab=51865).
        var rawShapes: [String: [Int]] = [
            "encoder.conv1.weight": [1280, 80, 3],
            "encoder.positional_embedding": [1500, 1280],
            "decoder.token_embedding.weight": [51865, 1280],
            "decoder.positional_embedding": [448, 1280],
            "encoder.video_projection.weight": [1280, 1024],
            "encoder.video_model.w2v_model.feature_extractor_video.proj.weight": [1024, 512],
            "encoder.video_model.w2v_model.layer_norm.weight": [2048],
            "encoder.video_model.w2v_model.post_extract_proj.weight": [1024, 2048],
            "encoder.video_model.w2v_model.encoder.layer_norm.weight": [1024],
        ]
        for i in 0..<32 {
            rawShapes["encoder.blocks.\(i).attn.query.weight"] = [1280, 1280]
            rawShapes["decoder.blocks.\(i).attn.query.weight"] = [1280, 1280]
        }
        for i in 0..<24 {
            rawShapes["encoder.video_model.w2v_model.encoder.layers.\(i).self_attn.q_proj.weight"] = [1024, 1024]
        }

        let inferredRaw = try WhisperFlamingoConfig.infer(fromTensorShapes: rawShapes, isPyTorchLayout: true)
        XCTAssertEqual(inferredRaw, .largeV2)
        XCTAssertEqual(inferredRaw.nVocab, 51865)

        let normalizedShapes = Dictionary(uniqueKeysWithValues: rawShapes.map {
            (SafetensorsConverter.normalizeCheckpointKey($0.key, stripModelPrefix: false), $0.value)
        })
        XCTAssertEqual(try WhisperFlamingoConfig.infer(fromTensorShapes: normalizedShapes, isPyTorchLayout: true), .largeV2)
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
            "encoder.video_projection.weight": [cfg.nAudioState, cfg.nVideoState],
        ]
        for i in 0..<cfg.nAudioLayer {
            shapes["encoder.blocks.\(i).attn.query.weight"] = [cfg.nAudioState, cfg.nAudioState]
        }
        for i in 0..<cfg.nTextLayer {
            shapes["decoder.blocks.\(i).attn.query.weight"] = [cfg.nTextState, cfg.nTextState]
        }
        for i in 0..<cfg.nVideoLayer {
            shapes["encoder.video_model.encoder.layers.\(i).self_attn.q_proj.weight"] = [cfg.nVideoState, cfg.nVideoState]
        }
        return shapes
    }
}
