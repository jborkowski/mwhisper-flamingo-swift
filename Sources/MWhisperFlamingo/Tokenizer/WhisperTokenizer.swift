import Foundation

public final class WhisperTokenizer {
    public static let numLanguages: Int = 99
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
        "mg", "as", "tt", "haw", "ln", "ha", "ba", "jw", "su",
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
        "castilian": "es", "mandarin": "zh",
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

    private let mergeableRanks: [[UInt8]: Int]
    private let decoderTable: [[UInt8]]
    private let pattern: NSRegularExpression

    private enum TokenizerError: LocalizedError {
        case missingResource
        case invalidRankLine(Int)
        case incompleteVocabulary
        case unsupportedLanguage(String)
        case unsupportedTask(String)

        var errorDescription: String? {
            switch self {
            case .missingResource: return "Missing multilingual.tiktoken in the module bundle."
            case .invalidRankLine(let line): return "Invalid or duplicate token on line \(line)."
            case .incompleteVocabulary: return "Incomplete multilingual token vocabulary."
            case .unsupportedLanguage(let language): return "Unsupported Whisper language: \(language)"
            case .unsupportedTask(let task): return "Unsupported Whisper task: \(task)"
            }
        }
    }

    public convenience init() throws {
        guard let url = Bundle.module.url(forResource: "multilingual", withExtension: "tiktoken") else {
            throw TokenizerError.missingResource
        }
        try self.init(tiktokenURL: url)
    }

    public init(tiktokenURL: URL) throws {
        let contents = try String(contentsOf: tiktokenURL, encoding: .utf8)
        var ranks = [[UInt8]: Int](minimumCapacity: eot)
        var table = [[UInt8]?](repeating: nil, count: eot)
        for (index, line) in contents.split(whereSeparator: \.isNewline).enumerated() {
            let fields = line.split(whereSeparator: \.isWhitespace)
            guard fields.count == 2, let rank = Int(fields[1]), table.indices.contains(rank),
                  table[rank] == nil else {
                throw TokenizerError.invalidRankLine(index + 1)
            }

            // The final multilingual rank uses "=" for the empty byte sequence.
            let bytes: [UInt8]
            if fields[0] == "=", rank == eot - 1 {
                bytes = []
            } else if let data = Data(base64Encoded: String(fields[0])), !data.isEmpty {
                bytes = Array(data)
            } else {
                throw TokenizerError.invalidRankLine(index + 1)
            }
            guard ranks.updateValue(rank, forKey: bytes) == nil else {
                throw TokenizerError.invalidRankLine(index + 1)
            }
            table[rank] = bytes
        }
        guard ranks.count == eot,
              (UInt8.min...UInt8.max).allSatisfy({ ranks[[$0]] != nil }) else {
            throw TokenizerError.incompleteVocabulary
        }
        mergeableRanks = ranks
        decoderTable = table.compactMap { $0 }
        pattern = try NSRegularExpression(
            pattern: #"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"#
        )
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
        let source = text as NSString
        let range = NSRange(location: 0, length: text.utf16.count)
        var tokens: [Int] = []
        for match in pattern.matches(in: text, range: range) {
            let bytes = Array(source.substring(with: match.range).utf8)
            if let rank = mergeableRanks[bytes] {
                tokens.append(rank)
            } else {
                tokens.append(contentsOf: bytePairEncode(bytes))
            }
        }
        return tokens
    }

    private func bytePairEncode(_ bytes: [UInt8]) -> [Int] {
        // Every single-byte rank was verified when loading the vocabulary.
        var tokens = bytes.map { mergeableRanks[[$0]]! }
        func pairRank(_ i: Int) -> Int {
            let pair = decoderTable[tokens[i]] + decoderTable[tokens[i + 1]]
            return mergeableRanks[pair] ?? Int.max
        }

        var candidates = tokens.indices.dropLast().map(pairRank)
        while let rank = candidates.min(), rank != Int.max, let i = candidates.firstIndex(of: rank) {
            tokens[i] = rank
            tokens.remove(at: i + 1)
            candidates.remove(at: i)
            // Only the two pairs touching the merged token can have changed.
            if i > 0 { candidates[i - 1] = pairRank(i - 1) }
            if i < candidates.count { candidates[i] = pairRank(i) }
        }
        return tokens
    }

    public func decode(_ tokenIds: [Int]) -> String {
        var bytes: [UInt8] = []
        for token in tokenIds where decoderTable.indices.contains(token) {
            bytes.append(contentsOf: decoderTable[token])
        }
        return String(decoding: bytes, as: UTF8.self)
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
