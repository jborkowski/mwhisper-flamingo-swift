import Foundation
import Hub
import Tokenizers

public final class WhisperTokenizer {
    public static let numLanguages = languages.count
    public static let languages: [String] = [
        "en", "zh", "de", "es", "ru", "ko", "fr", "ja", "pt", "tr",
        "pl", "ca", "nl", "ar", "sv", "it", "id", "hi", "fi", "vi",
        "he", "uk", "el", "ms", "cs", "ro", "da", "hu", "ta", "no",
        "th", "ur", "hr", "bg", "lt", "la", "mi", "ml", "cy", "sk",
        "te", "fa", "lv", "bn", "sr", "az", "sl", "kn", "et", "mk",
        "br", "eu", "is", "hy", "ne", "mn", "bs", "kk", "sq", "sw",
        "gl", "mr", "pa", "si", "km", "sn", "yo", "so", "af", "oc",
        "ka", "be", "tg", "sd", "gu", "am", "yi", "lo", "uz", "fo",
        "ht", "ps", "tk", "nn", "mt", "sa", "lb", "my", "bo", "tl",
        "mg", "as", "tt", "haw", "ln", "ha", "ba", "jw", "su"
    ]

    private static let languageCodes: [String: String] = [
        "english": "en", "chinese": "zh", "german": "de", "spanish": "es", "russian": "ru",
        "korean": "ko", "french": "fr", "japanese": "ja", "portuguese": "pt", "turkish": "tr",
        "polish": "pl", "catalan": "ca", "dutch": "nl", "arabic": "ar", "swedish": "sv",
        "italian": "it", "indonesian": "id", "hindi": "hi", "finnish": "fi", "vietnamese": "vi",
        "hebrew": "he", "ukrainian": "uk", "greek": "el", "malay": "ms", "czech": "cs",
        "romanian": "ro", "danish": "da", "hungarian": "hu", "tamil": "ta", "norwegian": "no",
        "thai": "th", "urdu": "ur", "croatian": "hr", "bulgarian": "bg", "lithuanian": "lt",
        "latin": "la", "maori": "mi", "malayalam": "ml", "welsh": "cy", "slovak": "sk",
        "telugu": "te", "persian": "fa", "latvian": "lv", "bengali": "bn", "serbian": "sr",
        "azerbaijani": "az", "slovenian": "sl", "kannada": "kn", "estonian": "et", "macedonian": "mk",
        "breton": "br", "basque": "eu", "icelandic": "is", "armenian": "hy", "nepali": "ne",
        "mongolian": "mn", "bosnian": "bs", "kazakh": "kk", "albanian": "sq", "swahili": "sw",
        "galician": "gl", "marathi": "mr", "punjabi": "pa", "sinhala": "si", "khmer": "km",
        "shona": "sn", "yoruba": "yo", "somali": "so", "afrikaans": "af", "occitan": "oc",
        "georgian": "ka", "belarusian": "be", "tajik": "tg", "sindhi": "sd", "gujarati": "gu",
        "amharic": "am", "yiddish": "yi", "lao": "lo", "uzbek": "uz", "faroese": "fo",
        "haitian creole": "ht", "pashto": "ps", "turkmen": "tk", "nynorsk": "nn", "maltese": "mt",
        "sanskrit": "sa", "luxembourgish": "lb", "myanmar": "my", "tibetan": "bo", "tagalog": "tl",
        "malagasy": "mg", "assamese": "as", "tatar": "tt", "hawaiian": "haw", "lingala": "ln",
        "hausa": "ha", "bashkir": "ba", "javanese": "jw", "sundanese": "su",
        "burmese": "my", "valencian": "ca", "flemish": "nl", "haitian": "ht", "letzeburgesch": "lb",
        "pushto": "ps", "panjabi": "pa", "moldavian": "ro", "moldovan": "ro", "sinhalese": "si",
        "castilian": "es", "mandarin": "zh"
    ]

    public let eot: Int = 50257
    public let sot: Int = 50258
    public let translate: Int = 50358
    public let transcribe: Int = 50359
    public let sotLM: Int = 50360
    public let sotPrev: Int = 50361
    public let noSpeech: Int = 50362
    public let noTimestamps: Int = 50363
    public let timestampBegin: Int = 50364
    public let vocabSize: Int = 51865

    private let tokenizer: any Tokenizer
    private static let bundled = Result { try makeTokenizer() }

    private static func makeTokenizer(model: Config? = nil) throws -> any Tokenizer {
        func config(_ name: String) throws -> Config {
            guard let url = Bundle.module.url(forResource: name, withExtension: "json", subdirectory: "whisper") else {
                throw TokenizerError.missingResource(name)
            }
            return try JSONDecoder().decode(Config.self, from: Data(contentsOf: url))
        }
        // The decoder builds its own prompt. Treat control strings in input as literal text.
        var data = try config("tokenizer").dictionary(or: [:])
        if let model { data["model"] = model }
        data.removeValue(forKey: "added_tokens")
        data.removeValue(forKey: "post_processor")
        return try AutoTokenizer.from(tokenizerConfig: config("tokenizer_config"), tokenizerData: Config(data))
    }

    private enum TokenizerError: LocalizedError {
        case missingResource(String)
        case invalidRankLine(Int)
        case incompleteVocabulary
        case unsupportedLanguage(String)
        case unsupportedTask(String)

        var errorDescription: String? {
            switch self {
            case let .missingResource(name): "Missing whisper/\(name).json in the module bundle."
            case let .invalidRankLine(line): "Invalid or duplicate token on line \(line)."
            case .incompleteVocabulary: "Incomplete multilingual token vocabulary."
            case let .unsupportedLanguage(language): "Unsupported Whisper language: \(language)"
            case let .unsupportedTask(task): "Unsupported Whisper task: \(task)"
            }
        }
    }

    public init() throws {
        tokenizer = try Self.bundled.get()
    }

    public init(tiktokenURL: URL) throws {
        // ByteLevel represents non-printable bytes with consecutive scalars starting at U+0100.
        var next = 256
        let alphabet = (0...255).map { byte -> Character in
            switch byte {
            case 33...126, 161...172, 174...255: return Character(Unicode.Scalar(byte)!)
            default:
                defer { next += 1 }
                return Character(Unicode.Scalar(next)!)
            }
        }
        var ranks = [String: Int](minimumCapacity: eot)
        var tokens = [String?](repeating: nil, count: eot)
        let contents = try String(contentsOf: tiktokenURL, encoding: .utf8)
        for (index, line) in contents.split(whereSeparator: \.isNewline).enumerated() {
            let fields = line.split(whereSeparator: \.isWhitespace)
            guard fields.count == 2, let rank = Int(fields[1]),
                  tokens.indices.contains(rank), tokens[rank] == nil else {
                throw TokenizerError.invalidRankLine(index + 1)
            }
            let empty = fields[0] == "=" && rank == eot - 1
            guard let bytes = empty ? Data() : Data(base64Encoded: String(fields[0])) else {
                throw TokenizerError.invalidRankLine(index + 1)
            }
            let token = String(bytes.map { alphabet[Int($0)] })
            guard ranks.updateValue(rank, forKey: token) == nil else {
                throw TokenizerError.invalidRankLine(index + 1)
            }
            tokens[rank] = token
        }
        guard ranks.count == eot, alphabet.allSatisfy({ ranks[String($0)] != nil }) else {
            throw TokenizerError.incompleteVocabulary
        }

        // A tiktoken rank applies to every pair that concatenates to that token.
        var merges: [Config] = []
        for case let token? in tokens {
            for split in token.indices.dropFirst() {
                let left = String(token[..<split])
                let right = String(token[split...])
                if ranks[left] != nil, ranks[right] != nil {
                    merges.append(Config("\(left) \(right)"))
                }
            }
        }
        tokenizer = try Self.makeTokenizer(model: [
            "type": "BPE", "vocab": Config(ranks.mapValues { Config($0) }),
            "merges": Config(merges), "ignore_merges": true
        ])
    }

    public func languageToken(for language: String) throws -> Int {
        let name = language.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let code = Self.languageCodes[name] ?? name
        guard let index = Self.languages.firstIndex(of: code) else {
            throw TokenizerError.unsupportedLanguage(language)
        }
        return sot + 1 + index
    }

    public func encode(_ text: String) -> [Int] {
        tokenizer.encode(text: text, addSpecialTokens: false)
    }

    public func decode(_ tokenIds: [Int]) -> String {
        // Whisper timestamps are ordinary added tokens in the bundled vocabulary.
        tokenizer.decode(tokens: tokenIds.filter((0..<eot).contains))
    }

    public lazy var nonSpeechTokens: [Int] = {
        var result: Set<Int> = [encode(" -")[0], encode(" '")[0]]
        var symbols = ##""#()*+/:;<=>@[\]^_`{|}~「」『』"##.map(String.init)
        let groups = #"<< >> <<< >>> -- --- -( -[ (' (" (( )) ((( ))) [[ ]] {{ }} ♪♪ ♪♪♪"#
        symbols.append(contentsOf: groups.split(separator: " ").map(String.init))
        let music = Set("♩♪♫♬♭♮♯".map(String.init))
        symbols.append(contentsOf: music)
        for symbol in symbols {
            for text in [symbol, " " + symbol] {
                let tokens = encode(text)
                if tokens.count == 1 || music.contains(symbol) {
                    result.insert(tokens[0])
                }
            }
        }
        return result.sorted()
    }()

    public func sotPrompt(
        language: String,
        task: String = "transcribe",
        withoutTimestamps: Bool = true
    ) throws -> [Int] {
        let taskToken: Int
        switch task.lowercased() {
        case "transcribe": taskToken = transcribe
        case "translate": taskToken = translate
        default: throw TokenizerError.unsupportedTask(task)
        }
        var prompt = [sot, try languageToken(for: language), taskToken]
        if withoutTimestamps { prompt.append(noTimestamps) }
        return prompt
    }

    public func suppressTokens(withoutTimestamps: Bool = true) -> [Int] {
        var tokens = Set(nonSpeechTokens)
        tokens.formUnion([transcribe, translate, sot, sotPrev, sotLM, noSpeech])
        if withoutTimestamps { tokens.insert(noTimestamps) }
        return tokens.sorted()
    }
}
