import AVFoundation
import MLX
@testable import MWhisperFlamingo
import XCTest

final class InferenceTests: XCTestCase {
    func testGreedyAndBeamScoresUseUnmaskedDistribution() throws {
        let logits = MLXArray([Float(0), 2, 4, 3])
        let suppressed = MLXArray([Int32(2)])
        let normalizer = log(1 + exp(2.0) + exp(4.0) + exp(3.0))
        for count in [1, 2, 10] {
            let result = MWhisperFlamingoEngine.topTokens(
                logits: logits, suppress: suppressed, count: count, noSpeech: 2
            )
            let ranked = result.tokens.sorted { $0.logProb > $1.logProb }
            XCTAssertEqual(ranked.map(\.id), Array([3, 1, 0].prefix(count)))
            XCTAssertEqual(try XCTUnwrap(ranked.first).logProb, 3 - normalizer, accuracy: 1e-6)
            XCTAssertEqual(try XCTUnwrap(result.noSpeechProb), Float(exp(4 - normalizer)), accuracy: 1e-6)
        }
    }

    func testCachedCausalAttentionMatchesOneTokenAtATime() {
        let attention = WhisperMultiHeadAttention(width: 128, heads: 2)
        let input = sin(arange(6 * 128, dtype: .float32)).reshaped(1, 6, 128)
        var singleCache: KVCacheEntry?
        let single = (0..<6).map { attention(input[0..., $0..<($0 + 1), 0...], kvCache: &singleCache) }
        var chunkCache: KVCacheEntry?
        let first = attention(input[0..., 0..<4, 0...], kvCache: &chunkCache)
        let last = attention(input[0..., 4..., 0...], kvCache: &chunkCache)
        let diff = concatenated([first, last], axis: 1) - concatenated(single, axis: 1)
        XCTAssertLessThan(abs(diff).max().item(Float.self), 1e-4)
    }

    func testBenchmarkEncodesAudioOnceForAllThreeConditions() throws {
        let file = FileManager.default.temporaryDirectory.appendingPathComponent("\(UUID()).wav")
        defer { try? FileManager.default.removeItem(at: file) }
        let format = try XCTUnwrap(AVAudioFormat(standardFormatWithSampleRate: 16_000, channels: 1))
        let buffer = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 640))
        buffer.frameLength = 640
        buffer.floatChannelData![0].update(repeating: 0, count: 640)
        try AVAudioFile(forWriting: file, settings: format.settings).write(from: buffer)

        var encodes = 0
        let encoder = ANEAudioEncoder(bucketSizes: [2]) { _, _, _, _, _, tokens in
            encodes += 1
            return (Array(repeating: 0, count: tokens * 64), 64)
        }
        let config = WhisperFlamingoConfig(
            nAudioCtx: 2, nAudioState: 64, nAudioHead: 1, nAudioLayer: 1,
            nTextCtx: 5, nTextState: 64, nTextHead: 1, nTextLayer: 1,
            nVideoState: 64, nVideoHead: 1, nVideoLayer: 1
        )
        let engine = try MWhisperFlamingoEngine(
            model: MWhisperFlamingoModel(config: config), tokenizer: WhisperTokenizer(), aneAudioEncoder: encoder
        )
        let entry = BenchmarkManifestEntry(
            id: "silence", audioPath: file.path, videoPath: nil, reference: "hello",
            noisePath: nil, snrDb: nil, expectedRegime: nil, avSync: nil
        )
        let report = try WERBenchmarkRunner.run(entries: [entry], engine: engine)
        XCTAssertEqual(encodes, 1)
        XCTAssertEqual(report.c1AsrOverall, report.c2AvsrOverall)
        XCTAssertEqual(WERCalculator.compute(reference: "hello", hypothesis: "").deletions, 1)
    }
}
