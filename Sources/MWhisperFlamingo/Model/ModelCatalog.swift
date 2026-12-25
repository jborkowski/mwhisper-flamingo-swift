import Foundation

public struct ModelCatalogEntry: Sendable, Equatable {
    public let id: String
    public let title: String
    public let url: URL
    public let sourceFilename: String
    public let safetensorsFilename: String?
    public let expectedBytes: Int64

    public init(
        id: String,
        title: String,
        url: URL,
        sourceFilename: String,
        safetensorsFilename: String?,
        expectedBytes: Int64
    ) {
        self.id = id
        self.title = title
        self.url = url
        self.sourceFilename = sourceFilename
        self.safetensorsFilename = safetensorsFilename
        self.expectedBytes = expectedBytes
    }
}

public enum ModelCatalog {
    public static let entries: [ModelCatalogEntry] = [
        ModelCatalogEntry(
            id: "small",
            title: "Small (651M, Multilingual AVSR)",
            url: URL(string: "https://data.csail.mit.edu/public-release-sls/mwhisper-flamingo/models/whisper-flamingo_multi-all_small.pt")!,
            sourceFilename: "whisper-flamingo_multi-all_small.pt",
            safetensorsFilename: "mwhisper-flamingo-small-fp16.safetensors",
            expectedBytes: 2_611_373_899
        ),
        ModelCatalogEntry(
            id: "medium",
            title: "Medium (1.39B, Multilingual AVSR)",
            url: URL(string: "https://data.csail.mit.edu/public-release-sls/mwhisper-flamingo/models/whisper-flamingo_multi-all_medium.pt")!,
            sourceFilename: "whisper-flamingo_multi-all_medium.pt",
            safetensorsFilename: "mwhisper-flamingo-medium-fp16.safetensors",
            expectedBytes: 5_570_138_493
        ),
        ModelCatalogEntry(
            id: "large-v2",
            title: "Large-V2 Noisy (2.50B, English AVSR)",
            url: URL(string: "https://data.csail.mit.edu/public-release-sls/whisper-flamingo/models/whisper-flamingo_en_large_vc2_noisy.pt")!,
            sourceFilename: "whisper-flamingo_en_large_vc2_noisy.pt",
            safetensorsFilename: "whisper-flamingo_en_large_vc2_noisy-fp16.safetensors",
            expectedBytes: 9_998_559_599
        ),
        ModelCatalogEntry(
            id: "large-v2-clean",
            title: "Large-V2 Clean (2.50B, English AVSR)",
            url: URL(string: "https://data.csail.mit.edu/public-release-sls/whisper-flamingo/models/whisper-flamingo_en_large_vc2_clean.pt")!,
            sourceFilename: "whisper-flamingo_en_large_vc2_clean.pt",
            safetensorsFilename: "whisper-flamingo_en_large_vc2_clean-fp16.safetensors",
            expectedBytes: 9_998_559_599
        ),
        ModelCatalogEntry(
            id: "en-x-large",
            title: "Large-V2 En-X (2.50B, English/En->X AVSR)",
            url: URL(string: "https://data.csail.mit.edu/public-release-sls/whisper-flamingo/models/whisper-flamingo_en-x_large.pt")!,
            sourceFilename: "whisper-flamingo_en-x_large.pt",
            safetensorsFilename: "whisper-flamingo_en-x_large-fp16.safetensors",
            expectedBytes: 9_998_540_847
        ),
        ModelCatalogEntry(
            id: "usr2",
            title: "USR 2.0 Base+ (English VSR)",
            url: URL(string: "https://drive.usercontent.google.com/download?id=18vmJjdem5XPOA8bmizybIW5sLJuHMdRR&export=download&confirm=t")!,
            sourceFilename: "baseplus_high_resource_lrs3vox2.pth",
            safetensorsFilename: USR2Variant.basePlus.filename,
            expectedBytes: 1_389_096_590
        ),
        ModelCatalogEntry(
            id: "usr2-huge",
            title: "USR 2.0 Huge (English VSR)",
            url: URL(string: "https://drive.usercontent.google.com/download?id=1LzFOTYu45zCLOHGVLQt7pMGjw6jmmo9Y&export=download&confirm=t")!,
            sourceFilename: "huge_high_resource_lrs2lrs3vox2avsp.pth",
            safetensorsFilename: USR2Variant.huge.filename,
            expectedBytes: 7_597_175_714
        ),
        ModelCatalogEntry(
            id: "face-landmarker",
            title: "MediaPipe Face Landmarker (D435i)",
            url: URL(string: "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task")!,
            sourceFilename: "face_landmarker.task",
            safetensorsFilename: nil,
            expectedBytes: 3_758_596
        )
    ]

    public static let allBundleIDs: [String] = ["small", "medium", "large-v2", "face-landmarker"]

    public static func entry(named query: String) -> ModelCatalogEntry? {
        let trimmed = query.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let normalized = trimmed == "large" ? "large-v2" : trimmed
        return entries.first {
            $0.id.lowercased() == normalized
                || $0.sourceFilename.lowercased() == normalized
                || $0.safetensorsFilename?.lowercased() == normalized
        }
    }

    public static func defaultDownloadDirectory(explicitDir: URL? = nil) -> URL {
        if let explicitDir {
            return explicitDir.standardizedFileURL
        }
        if let envDir = ModelPaths.environmentDirectories().first {
            return envDir.standardizedFileURL
        }
        if let saved = ModelPaths.savedModelsDir {
            return saved
        }
        let cwdModels = URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
            .appendingPathComponent("models")
            .standardizedFileURL
        var isDir: ObjCBool = false
        if FileManager.default.fileExists(atPath: cwdModels.path, isDirectory: &isDir), isDir.boolValue {
            return cwdModels
        }
        return FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("mwhisper-models")
            .standardizedFileURL
    }
}

public enum ModelDownloadEvent: Sendable {
    case alreadyInstalled(entry: ModelCatalogEntry, url: URL)
    case downloading(entry: ModelCatalogEntry, downloadedBytes: Int64, totalBytes: Int64, bytesPerSecond: Double)
    case converting(entry: ModelCatalogEntry, inputURL: URL, outputURL: URL)
    case finished(entry: ModelCatalogEntry, url: URL)
}

public enum ModelDownloaderError: Error, CustomStringConvertible {
    case unknownModel(String)
    case httpError(statusCode: Int, url: URL)
    case incompleteDownload(expectedBytes: Int64, actualBytes: Int64, partURL: URL)
    case ioError(String)
    case networkError(String)

    public var description: String {
        switch self {
        case .unknownModel(let name):
            let ids = ModelCatalog.entries.map(\.id).joined(separator: ", ")
            return "Unknown model '\(name)'. Available: \(ids), all"
        case .httpError(let statusCode, let url):
            return "HTTP \(statusCode) downloading \(url.absoluteString)"
        case .incompleteDownload(let expected, let actual, let partURL):
            return "Incomplete download (\(actual) / \(expected) bytes); partial file kept at \(partURL.path)"
        case .ioError(let detail):
            return "File I/O error: \(detail)"
        case .networkError(let detail):
            return "Download error: \(detail)"
        }
    }
}

public enum ModelDownloader {
    public static func installedURL(
        for entry: ModelCatalogEntry,
        in directory: URL,
        preferSafetensors: Bool = true
    ) -> URL? {
        let converted = entry.safetensorsFilename.map { directory.appendingPathComponent($0) }
        let source = directory.appendingPathComponent(entry.sourceFilename)

        func installedConverted() -> URL? {
            guard let converted, (fileSize(at: converted) ?? 0) > 0 else { return nil }
            return converted.standardizedFileURL
        }
        func installedSource() -> URL? {
            hasCompleteSource(entry, at: source) ? source.standardizedFileURL : nil
        }
        return preferSafetensors ? installedConverted() ?? installedSource() : installedSource() ?? installedConverted()
    }

    public static func progressLine(
        prefix: String,
        downloadedBytes: Int64,
        totalBytes: Int64,
        bytesPerSecond: Double,
        fractionDigits: Int
    ) -> String {
        let mb = 1024.0 * 1024.0
        let digits = Int32(fractionDigits)
        let got = Double(downloadedBytes) / mb
        let speed = bytesPerSecond / mb
        guard totalBytes > 0 else {
            return String(format: "%@ %.*f MB · %.1f MB/s", prefix, digits, got, speed)
        }
        let pct = Double(downloadedBytes) * 100.0 / Double(totalBytes)
        return String(
            format: "%@ %.*f / %.*f MB (%.1f%%) · %.1f MB/s",
            prefix, digits, got, digits, Double(totalBytes) / mb, pct, speed
        )
    }

    @discardableResult
    public static func download(
        _ entry: ModelCatalogEntry,
        to directory: URL,
        convertToFP16: Bool = true,
        removeSourcePt: Bool = false,
        onEvent: ((ModelDownloadEvent) -> Void)? = nil
    ) async throws -> URL {
        let fm = FileManager.default
        let destDir = directory.standardizedFileURL
        let partsDir = destDir.appendingPathComponent(".dl_parts")
        try fm.createDirectory(at: destDir, withIntermediateDirectories: true)
        try fm.createDirectory(at: partsDir, withIntermediateDirectories: true)

        if convertToFP16, let stName = entry.safetensorsFilename {
            let stURL = destDir.appendingPathComponent(stName)
            if (fileSize(at: stURL) ?? 0) > 0 {
                onEvent?(.alreadyInstalled(entry: entry, url: stURL))
                return stURL
            }
        }

        let sourceURL = destDir.appendingPathComponent(entry.sourceFilename)
        let partURL = partsDir.appendingPathComponent("\(entry.sourceFilename).part")

        if !hasCompleteSource(entry, at: sourceURL) {
            if entry.expectedBytes <= 0 || fileSize(at: partURL) != entry.expectedBytes {
                try await downloadFileWithResume(entry: entry, partURL: partURL, onEvent: onEvent)
                let finalPartSize = fileSize(at: partURL) ?? 0
                if finalPartSize <= 0 || (entry.expectedBytes > 0 && finalPartSize != entry.expectedBytes) {
                    throw ModelDownloaderError.incompleteDownload(
                        expectedBytes: entry.expectedBytes,
                        actualBytes: finalPartSize,
                        partURL: partURL
                    )
                }
            }
            try installFile(partURL, at: sourceURL)
        } else if entry.safetensorsFilename == nil {
            onEvent?(.alreadyInstalled(entry: entry, url: sourceURL))
            return sourceURL
        }

        if convertToFP16, let stName = entry.safetensorsFilename {
            let outURL = destDir.appendingPathComponent(stName)
            onEvent?(.converting(entry: entry, inputURL: sourceURL, outputURL: outURL))
            try SafetensorsConverter.convert(inputURL: sourceURL, outputURL: outURL, fp16: true)
            if removeSourcePt {
                try? fm.removeItem(at: sourceURL)
            }
            onEvent?(.finished(entry: entry, url: outURL))
            return outURL
        }

        onEvent?(.finished(entry: entry, url: sourceURL))
        return sourceURL
    }

    private static func fileSize(at url: URL) -> Int64? {
        let attrs = try? FileManager.default.attributesOfItem(atPath: url.path)
        return (attrs?[.size] as? NSNumber)?.int64Value
    }

    private static func hasCompleteSource(_ entry: ModelCatalogEntry, at url: URL) -> Bool {
        guard let size = fileSize(at: url), size > 0 else { return false }
        return entry.expectedBytes <= 0 || size == entry.expectedBytes
    }

    static func installFile(_ file: URL, at destination: URL) throws {
        if rename(file.path, destination.path) != 0 {
            throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
        }
    }

    private static func downloadFileWithResume(
        entry: ModelCatalogEntry, partURL: URL, onEvent: ((ModelDownloadEvent) -> Void)?
    ) async throws {
        let size = fileSize(at: partURL) ?? 0
        let offset = entry.expectedBytes > 0 && size > entry.expectedBytes ? 0 : size
        var request = URLRequest(url: entry.url, timeoutInterval: 120)
        if offset > 0 {
            request.setValue("bytes=\(offset)-", forHTTPHeaderField: "Range")
        }

        let (bytes, response) = try await URLSession.shared.bytes(for: request)
        guard let http = response as? HTTPURLResponse else { throw URLError(.badServerResponse) }
        guard http.statusCode == 200 || http.statusCode == 206 else {
            throw ModelDownloaderError.httpError(statusCode: http.statusCode, url: entry.url)
        }
        guard http.mimeType != "text/html" else {
            throw ModelDownloaderError.networkError(
                "Download unavailable for \(entry.title). Check the host quota or place \(entry.sourceFilename) in the model folder."
            )
        }
        if http.statusCode == 206, http.value(forHTTPHeaderField: "Content-Range")?.hasPrefix("bytes \(offset)-") != true {
            throw ModelDownloaderError.networkError("Mismatched Content-Range for \(entry.title)")
        }
        let start = http.statusCode == 206 ? offset : 0
        if start == 0 { try Data().write(to: partURL) }
        let file = try FileHandle(forWritingTo: partURL)
        defer { try? file.close() }
        try file.seek(toOffset: UInt64(start))

        let length = http.expectedContentLength
        let total = length > 0 ? start + length : entry.expectedBytes
        let began = CFAbsoluteTimeGetCurrent()
        var lastUpdate = 0.0
        var written = start
        var buffer = [UInt8]()
        let chunkSize = 256 * 1024
        buffer.reserveCapacity(chunkSize)

        func flush(final: Bool) throws {
            try file.write(contentsOf: buffer)
            written += Int64(buffer.count)
            buffer.removeAll(keepingCapacity: true)
            let now = CFAbsoluteTimeGetCurrent()
            if final || now - lastUpdate >= 0.2 {
                lastUpdate = now
                onEvent?(.downloading(
                    entry: entry, downloadedBytes: written, totalBytes: total,
                    bytesPerSecond: Double(written - start) / max(now - began, 0.001)
                ))
            }
        }

        for try await byte in bytes {
            buffer.append(byte)
            if buffer.count == chunkSize { try flush(final: false) }
        }
        try flush(final: true)
    }
}
