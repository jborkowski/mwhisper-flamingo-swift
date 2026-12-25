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
        ),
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
    ) throws -> URL {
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
            if entry.expectedBytes > 0, fileSize(at: partURL) == entry.expectedBytes {
                try replaceFileAtomically(from: partURL, to: sourceURL, fm: fm)
            } else {
                try downloadFileWithResume(entry: entry, partURL: partURL, onEvent: onEvent)
                let finalPartSize = fileSize(at: partURL) ?? 0
                if finalPartSize <= 0 || (entry.expectedBytes > 0 && finalPartSize != entry.expectedBytes) {
                    throw ModelDownloaderError.incompleteDownload(
                        expectedBytes: entry.expectedBytes,
                        actualBytes: finalPartSize,
                        partURL: partURL
                    )
                }
                try replaceFileAtomically(from: partURL, to: sourceURL, fm: fm)
            }
        } else if entry.safetensorsFilename == nil {
            onEvent?(.alreadyInstalled(entry: entry, url: sourceURL))
            return sourceURL
        }

        if convertToFP16, let stName = entry.safetensorsFilename {
            let outURL = destDir.appendingPathComponent(stName)
            onEvent?(.converting(entry: entry, inputURL: sourceURL, outputURL: outURL))
            _ = try SafetensorsConverter.convert(.init(
                inputURL: sourceURL,
                outputURL: outURL,
                manifestURL: nil,
                fp16: true
            ))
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

    private static func replaceFileAtomically(from src: URL, to dst: URL, fm: FileManager) throws {
        if fm.fileExists(atPath: dst.path) {
            try fm.removeItem(at: dst)
        }
        try fm.moveItem(at: src, to: dst)
    }

    private static func downloadFileWithResume(
        entry: ModelCatalogEntry,
        partURL: URL,
        onEvent: ((ModelDownloadEvent) -> Void)?
    ) throws {
        var resumeOffset = fileSize(at: partURL) ?? 0
        if entry.expectedBytes > 0 && resumeOffset > entry.expectedBytes {
            try? FileManager.default.removeItem(at: partURL)
            resumeOffset = 0
        }

        var request = URLRequest(url: entry.url)
        request.timeoutInterval = 120
        if resumeOffset > 0 {
            request.setValue("bytes=\(resumeOffset)-", forHTTPHeaderField: "Range")
        }

        let delegate = ResumableDownloadDelegate(
            entry: entry,
            partURL: partURL,
            resumeOffset: resumeOffset,
            onEvent: onEvent
        )
        let config = URLSessionConfiguration.default
        config.timeoutIntervalForRequest = 120
        config.timeoutIntervalForResource = 0
        let session = URLSession(configuration: config, delegate: delegate, delegateQueue: nil)
        defer { session.finishTasksAndInvalidate() }

        session.dataTask(with: request).resume()
        delegate.wait()

        if let error = delegate.failure {
            throw error
        }
    }
}

private final class ResumableDownloadDelegate: NSObject, URLSessionDataDelegate, @unchecked Sendable {
    private let entry: ModelCatalogEntry
    private let partURL: URL
    private let initialOffset: Int64
    private let onEvent: ((ModelDownloadEvent) -> Void)?
    private let semaphore = DispatchSemaphore(value: 0)

    private var fileHandle: FileHandle?
    private var downloadedBytes: Int64 = 0
    private var totalBytes: Int64 = 0
    private var sessionStartBytes: Int64 = 0
    private var startTime: CFAbsoluteTime = 0
    private var lastEmitTime: CFAbsoluteTime = 0
    private var receivedValidResponse = false
    private var rangeSatisfiedAlready = false
    var failure: Error?

    init(
        entry: ModelCatalogEntry,
        partURL: URL,
        resumeOffset: Int64,
        onEvent: ((ModelDownloadEvent) -> Void)?
    ) {
        self.entry = entry
        self.partURL = partURL
        self.initialOffset = resumeOffset
        self.totalBytes = entry.expectedBytes
        self.onEvent = onEvent
    }

    func wait() {
        semaphore.wait()
    }

    func urlSession(
        _ session: URLSession,
        dataTask: URLSessionDataTask,
        didReceive response: URLResponse,
        completionHandler: @escaping (URLSession.ResponseDisposition) -> Void
    ) {
        guard let http = response as? HTTPURLResponse else {
            failure = ModelDownloaderError.networkError("Non-HTTP response for \(entry.url.absoluteString)")
            completionHandler(.cancel)
            return
        }

        let fm = FileManager.default
        let status = http.statusCode

        if status == 416 && entry.expectedBytes > 0 && initialOffset == entry.expectedBytes {
            rangeSatisfiedAlready = true
            downloadedBytes = initialOffset
            totalBytes = entry.expectedBytes
            completionHandler(.cancel)
            return
        }

        guard status == 200 || status == 206 else {
            failure = ModelDownloaderError.httpError(statusCode: status, url: entry.url)
            completionHandler(.cancel)
            return
        }

        guard http.mimeType != "text/html" else {
            failure = ModelDownloaderError.networkError("Download unavailable for \(entry.title). Check the host quota or place \(entry.sourceFilename) in the model folder.")
            completionHandler(.cancel)
            return
        }

        do {
            let partExists = fm.fileExists(atPath: partURL.path)
            let resuming = status == 206 && initialOffset > 0 && partExists
            if !partExists {
                fm.createFile(atPath: partURL.path, contents: nil)
            }
            let handle = try FileHandle(forWritingTo: partURL)
            if resuming {
                try handle.seekToEnd()
            } else {
                try handle.truncate(atOffset: 0)
            }
            fileHandle = handle
            downloadedBytes = resuming ? initialOffset : 0
            if http.expectedContentLength > 0 {
                totalBytes = downloadedBytes + http.expectedContentLength
            }
            sessionStartBytes = downloadedBytes
            startTime = CFAbsoluteTimeGetCurrent()
            lastEmitTime = 0
            receivedValidResponse = true
            completionHandler(.allow)
        } catch {
            failure = ModelDownloaderError.ioError(error.localizedDescription)
            completionHandler(.cancel)
        }
    }

    private func emitProgress(now: CFAbsoluteTime) {
        let elapsed = max(1e-3, now - startTime)
        let bps = Double(downloadedBytes - sessionStartBytes) / elapsed
        onEvent?(.downloading(
            entry: entry,
            downloadedBytes: downloadedBytes,
            totalBytes: totalBytes,
            bytesPerSecond: max(0, bps)
        ))
    }

    func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive data: Data) {
        guard receivedValidResponse, failure == nil, let handle = fileHandle else { return }
        do {
            try handle.write(contentsOf: data)
            downloadedBytes += Int64(data.count)
            let now = CFAbsoluteTimeGetCurrent()
            if lastEmitTime == 0 || (now - lastEmitTime) >= 0.2 {
                lastEmitTime = now
                emitProgress(now: now)
            }
        } catch {
            failure = ModelDownloaderError.ioError(error.localizedDescription)
            dataTask.cancel()
        }
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        try? fileHandle?.close()
        fileHandle = nil

        if rangeSatisfiedAlready {
            failure = nil
        } else if let error, failure == nil {
            failure = ModelDownloaderError.networkError(error.localizedDescription)
        } else if failure == nil && receivedValidResponse {
            emitProgress(now: CFAbsoluteTimeGetCurrent())
        }
        semaphore.signal()
    }
}
