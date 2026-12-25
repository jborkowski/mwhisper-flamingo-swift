import XCTest
@testable import MWhisperFlamingo

final class TokenizerTests: XCTestCase {
    private static let tokenizer = Result { try WhisperTokenizer() }

    func testSpecialTokenIDs() throws {
        let tokenizer = try Self.tokenizer.get()
        XCTAssertEqual(WhisperTokenizer.numLanguages, 99)
        XCTAssertEqual(WhisperTokenizer.languages.count, 99)
        XCTAssertEqual(Set(WhisperTokenizer.languages).count, 99)
        XCTAssertEqual(tokenizer.eot, 50257)
        XCTAssertEqual(tokenizer.sot, 50258)
        XCTAssertEqual(try tokenizer.languageToken(for: "en"), 50259)
        XCTAssertEqual(try tokenizer.languageToken(for: "pl"), 50269)
        XCTAssertEqual(try tokenizer.languageToken(for: "su"), 50357)
        XCTAssertEqual(tokenizer.translate, 50358)
        XCTAssertEqual(tokenizer.transcribe, 50359)
        XCTAssertEqual(tokenizer.sotLM, 50360)
        XCTAssertEqual(tokenizer.sotPrev, 50361)
        XCTAssertEqual(tokenizer.noSpeech, 50362)
        XCTAssertEqual(tokenizer.noTimestamps, 50363)
        XCTAssertEqual(tokenizer.timestampBegin, 50364)
        XCTAssertEqual(tokenizer.vocabSize, 51865)
    }

    func testPromptsAndLanguageAliases() throws {
        let tokenizer = try Self.tokenizer.get()
        XCTAssertEqual(try tokenizer.sotPrompt(language: "pl"), [50258, 50269, 50359, 50363])
        XCTAssertEqual(try tokenizer.sotPrompt(language: "en"), [50258, 50259, 50359, 50363])
        XCTAssertEqual(
            try tokenizer.sotPrompt(language: "Polish", task: "translate", withoutTimestamps: false),
            [50258, 50269, 50358]
        )
        XCTAssertEqual(try tokenizer.languageToken(for: "EN"), 50259)
        XCTAssertEqual(try tokenizer.languageToken(for: "Mandarin"), 50260)
        XCTAssertThrowsError(try tokenizer.languageToken(for: "unknown"))
        XCTAssertThrowsError(try tokenizer.sotPrompt(language: "en", task: "unknown"))
    }

    func testEnglishAndPolishEncoding() throws {
        let tokenizer = try Self.tokenizer.get()
        let english = "I'm testing 123, isn't it working?"
        let polish = "Zażółć gęślą jaźń — ą ć ę ł ń ó ś ź ż Ą Ć Ę Ł Ń Ó Ś Ź Ż."
        XCTAssertEqual(tokenizer.encode(english), [40, 478, 4997, 34466, 11, 1943, 380, 309, 1364, 30])
        XCTAssertEqual(
            tokenizer.encode("Zażółć gęślą jaźń"),
            [57, 18264, 16181, 2162, 290, 1274, 19212, 1611, 2784, 10659, 5248]
        )
        for text in [english, polish, "🎤 a\u{301}", ""] {
            XCTAssertEqual(Array(tokenizer.decode(tokenizer.encode(text)).utf8), Array(text.utf8))
        }
    }

    func testDecodeDropsSpecialTokensAndReassemblesUTF8() throws {
        let tokenizer = try Self.tokenizer.get()
        let tokens = [50258, 50269, 50359, 50363, 50364, 28864, 51864, 97, 50257]
        XCTAssertEqual(tokenizer.decode(tokens), "🎤")
        XCTAssertEqual(tokenizer.decode([28864]), "\u{FFFD}")
    }

    func testEqualRankMergesStartOnTheLeft() throws {
        let tokenizer = try Self.tokenizer.get()
        XCTAssertEqual(tokenizer.encode("11111"), [5348, 5348, 16])
    }

    func testNonSpeechTokens() throws {
        let tokenizer = try Self.tokenizer.get()
        let suppressed = Set(tokenizer.nonSpeechTokens)
        XCTAssertEqual(tokenizer.nonSpeechTokens, suppressed.sorted())
        for symbol in ["\"", "♪", "[", "(", " -", " '", "♯"] {
            let first = try XCTUnwrap(tokenizer.encode(symbol).first)
            XCTAssertTrue(suppressed.contains(first), symbol)
        }
        for text in [",", ".", "?", "!", "hello", " world", " cat"] {
            XCTAssertTrue(suppressed.isDisjoint(with: tokenizer.encode(text)), text)
        }
    }

    func testSuppressionWithAndWithoutTimestamps() throws {
        let tokenizer = try Self.tokenizer.get()
        var expected = Set(tokenizer.nonSpeechTokens)
        expected.formUnion([50359, 50358, 50258, 50361, 50360, 50362])
        XCTAssertEqual(tokenizer.suppressTokens(withoutTimestamps: false), expected.sorted())
        expected.insert(50363)
        XCTAssertEqual(tokenizer.suppressTokens(withoutTimestamps: true), expected.sorted())
    }
}
