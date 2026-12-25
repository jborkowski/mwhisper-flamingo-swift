@testable import mwhisper
import XCTest

final class CLIParserTests: XCTestCase {
    func testFlagsDoNotConsumeDownloadTargets() throws {
        let command = try XCTUnwrap(MWhisper.parseAsRoot(["download", "--remove-pt", "small"]) as? Download)
        XCTAssertTrue(command.removePt)
        XCTAssertEqual(command.models, ["small"])
        let multiple = try Download.parse(["small", "--no-convert", "medium", "--dir", "models"])
        XCTAssertTrue(multiple.noConvert)
        XCTAssertEqual(multiple.models, ["small", "medium"])
        XCTAssertEqual(multiple.dir?.lastPathComponent, "models")
    }

    func testDecodeAcceptsNegativeSNRAndValidatesOptions() throws {
        let command = try Decode.parse(["--snr", "-5", "--mode", "asr", "--audio", "clip.wav", "--weights", "model"])
        XCTAssertEqual(command.snr, -5)
        XCTAssertEqual(command.mode.rawValue, "asr")
        XCTAssertThrowsError(try Decode.parse(["--mode", "vsr"]))
        XCTAssertThrowsError(try Decode.parse(["--mode", "invalid", "--video", "clip.mp4"]))
        XCTAssertThrowsError(try Live.parse(["--beam", "many"]))
        XCTAssertThrowsError(try Live.parse(["--mode", "vsr", "--lang", "pl"]))
    }

    func testLiveAndHelperShareTheFrameRing() throws {
        let live = try Live.parse(["--headless", "--d435-ring", "capture.ring", "--models-dir", "models"])
        XCTAssertTrue(live.headless)
        XCTAssertEqual(live.d435Ring, "capture.ring")
        XCTAssertEqual(live.options.modelsDir?.lastPathComponent, "models")
        let args = ["d435-stream", "--ring", "capture.ring", "--ready", "ready"]
        let helper = try XCTUnwrap(MWhisper.parseAsRoot(args) as? D435Stream)
        XCTAssertEqual(helper.ring, live.d435Ring)
        XCTAssertEqual(helper.ready, "ready")
        XCTAssertThrowsError(try D435Stream.parse(["--ready", "ready"]))
    }
}
