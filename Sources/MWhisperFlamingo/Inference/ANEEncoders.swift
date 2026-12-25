import Foundation
import MLX
import os

#if canImport(CoreAI)
import CoreAI
#endif

/// Content hash identifying a single normalized `88x88` mouth frame for lock-free ANE caching.
@inline(__always)
func hashMouthFrame(_ frame: [Float]) -> UInt64 {
    var h: UInt64 = 0xcbf29ce484222325
    frame.withUnsafeBytes { raw in
        let words = raw.bindMemory(to: UInt64.self)
        for w in words {
            h ^= w
            h &*= 0x100000001b3
        }
        let tailStart = words.count * 8
        for i in tailStart..<raw.count {
            h ^= UInt64(raw[i])
            h &*= 0x100000001b3
        }
    }
    return h
}

@inline(__always)
func hashFiveFrameWindow(_ h0: UInt64, _ h1: UInt64, _ h2: UInt64, _ h3: UInt64, _ h4: UInt64) -> UInt64 {
    var h: UInt64 = 0xcbf29ce484222325
    for v in [h0, h1, h2, h3, h4] {
        h ^= v
        h &*= 0x100000001b3
    }
    return h
}

/// Thread-safe bounded cache of ANE-encoded 5-frame `ResEncoder` embeddings (`[512]` floats, ~2 KB/frame).
public final class LiveANEResEncoderCache: @unchecked Sendable {
    private let lock = NSLock()
    private let queue = DispatchQueue(label: "mwhisper.live.ane.resencoder", qos: .userInitiated)
    private let maxEntries: Int
    private var entries: [UInt64: [Float]] = [:]
    private var order: [UInt64] = []
    private var generation: Int = 0
    private var _hitCount: Int = 0
    private var _precomputedCount: Int = 0

    public init(maxEntries: Int = 1024) {
        self.maxEntries = max(16, maxEntries)
    }

    public var hitCount: Int { lock.withLock { _hitCount } }
    public var precomputedCount: Int { lock.withLock { _precomputedCount } }

    public func reset() {
        lock.withLock {
            generation &+= 1
            entries.removeAll(keepingCapacity: true)
            order.removeAll(keepingCapacity: true)
            _hitCount = 0
            _precomputedCount = 0
        }
    }

    public func lookup(_ key: UInt64) -> [Float]? {
        lock.withLock {
            guard let value = entries[key] else { return nil }
            _hitCount += 1
            return value
        }
    }

    public func store(_ value: [Float], for key: UInt64, precomputed: Bool = false) {
        lock.withLock {
            if entries[key] == nil {
                order.append(key)
                if order.count > maxEntries {
                    let evicted = order.removeFirst()
                    entries.removeValue(forKey: evicted)
                }
            }
            entries[key] = value
            if precomputed { _precomputedCount += 1 }
        }
    }

    /// Asynchronously precomputes a 5-frame window `[t-2...t+2]` on ANE during live 25 fps capture.
    public func enqueueLiveWindow(_ fiveFrames: [[Float]], encoder: ANEResEncoder) {
        guard fiveFrames.count == 5,
              fiveFrames.allSatisfy({ $0.count == VideoPreprocessor.cropPixels }) else {
            return
        }
        let key = hashFiveFrameWindow(
            hashMouthFrame(fiveFrames[0]),
            hashMouthFrame(fiveFrames[1]),
            hashMouthFrame(fiveFrames[2]),
            hashMouthFrame(fiveFrames[3]),
            hashMouthFrame(fiveFrames[4])
        )
        let gen = lock.withLock { () -> Int? in
            if entries[key] != nil { return nil }
            return generation
        }
        guard let gen else { return }

        queue.async { [weak self] in
            guard let self else { return }
            let stillValid = self.lock.withLock { self.generation == gen && self.entries[key] == nil }
            guard stillValid else { return }
            var stacked = [Float16](repeating: 0, count: 5 * VideoPreprocessor.cropPixels)
            ANEResEncoder.packFiveFrames(fiveFrames, into: &stacked)
            guard let emb = try? encoder.encodeWindow(stacked) else { return }
            let commit = self.lock.withLock { self.generation == gen }
            if commit {
                self.store(emb, for: key, precomputed: true)
            }
        }
    }

    /// Blocks until all previously enqueued live ANE precomputations finish.
    public func waitForPending() {
        queue.sync {}
    }
}

enum ANECompilerBridge {
    private static let envDisableKey = "MWHISPER_ANE"

    static var isEnabled: Bool {
        ProcessInfo.processInfo.environment[envDisableKey] != "0"
    }

    static func sidecarURL(for weightsURL: URL, suffix: String) -> URL {
        let stem = weightsURL.deletingPathExtension().lastPathComponent
        return weightsURL.deletingLastPathComponent().appendingPathComponent("\(stem)-\(suffix).aimodel")
    }

    static func ensureCompiled(
        weightsURL: URL,
        suffix: String,
        resEncoderOnly: Bool = false
    ) -> URL? {
        guard isEnabled else { return nil }
        let targetURL = sidecarURL(for: weightsURL, suffix: suffix)
        if isUpToDate(aimodelURL: targetURL, sourceURL: weightsURL) {
            return targetURL
        }
        guard #available(macOS 27, *),
              FileManager.default.fileExists(atPath: weightsURL.path),
              let scriptURL = findCompilerScript(),
              let uvURL = findUVExecutable() else {
            return nil
        }

        var args = ["run", "--offline", "--script", scriptURL.path, weightsURL.path, weightsURL.deletingLastPathComponent().path]
        if resEncoderOnly { args.append("--resencoder-only") }

        if runProcess(executable: uvURL, arguments: args) != 0 {
            let onlineArgs = ["run", "--script", scriptURL.path, weightsURL.path, weightsURL.deletingLastPathComponent().path]
                + (resEncoderOnly ? ["--resencoder-only"] : [])
            guard runProcess(executable: uvURL, arguments: onlineArgs) == 0 else {
                return nil
            }
        }
        return FileManager.default.fileExists(atPath: targetURL.appendingPathComponent("main.mlirb").path)
            ? targetURL
            : nil
    }

    private static func isUpToDate(aimodelURL: URL, sourceURL: URL) -> Bool {
        let fm = FileManager.default
        let mlirb = aimodelURL.appendingPathComponent("main.mlirb")
        guard fm.fileExists(atPath: mlirb.path) else { return false }
        let stampURL = aimodelURL.appendingPathComponent("source_stamp.json")
        guard let stampData = try? Data(contentsOf: stampURL),
              let stamp = try? JSONSerialization.jsonObject(with: stampData) as? [String: Any],
              let expectedSize = (stamp["source_size"] as? NSNumber)?.int64Value,
              let attrs = try? fm.attributesOfItem(atPath: sourceURL.path),
              let actualSize = (attrs[.size] as? NSNumber)?.int64Value else {
            // Allow pre-staged sidecars without a stamp file.
            return !fm.fileExists(atPath: stampURL.path)
        }
        if stamp["swish"] != nil, stamp["pool_padding"] as? Int != -65504 { return false }
        return expectedSize == actualSize
    }

    private static func findCompilerScript() -> URL? {
        let fm = FileManager.default
        var candidates: [URL] = []
        if let res = Bundle.main.resourceURL {
            candidates.append(res.appendingPathComponent("compile_ane.py"))
        }
        candidates.append(
            URL(fileURLWithPath: fm.currentDirectoryPath).appendingPathComponent("scripts/compile_ane.py")
        )
        var dir = URL(fileURLWithPath: Bundle.main.executablePath ?? CommandLine.arguments[0]).deletingLastPathComponent()
        for _ in 0..<6 {
            candidates.append(dir.appendingPathComponent("scripts/compile_ane.py"))
            let parent = dir.deletingLastPathComponent()
            if parent.path == dir.path { break }
            dir = parent
        }
        return candidates.first { fm.fileExists(atPath: $0.path) }
    }

    private static func findUVExecutable() -> URL? {
        let fm = FileManager.default
        let candidates = [
            "/opt/homebrew/bin/uv",
            "/usr/local/bin/uv",
            (NSHomeDirectory() as NSString).appendingPathComponent(".local/bin/uv"),
            (NSHomeDirectory() as NSString).appendingPathComponent(".cargo/bin/uv")
        ]
        if let hit = candidates.first(where: { fm.isExecutableFile(atPath: $0) }) {
            return URL(fileURLWithPath: hit)
        }
        let pathEnv = ProcessInfo.processInfo.environment["PATH"] ?? ""
        for entry in pathEnv.split(separator: ":") {
            let p = "\(entry)/uv"
            if fm.isExecutableFile(atPath: p) {
                return URL(fileURLWithPath: p)
            }
        }
        return nil
    }

    private static func runProcess(executable: URL, arguments: [String]) -> Int32 {
        let proc = Process()
        proc.executableURL = executable
        proc.arguments = arguments
        proc.standardInput = FileHandle.nullDevice
        proc.standardOutput = FileHandle.nullDevice
        proc.standardError = FileHandle.nullDevice
        do {
            try proc.run()
            proc.waitUntilExit()
            return proc.terminationStatus
        } catch {
            return -1
        }
    }
}

// Capture and inference have synchronous callers, including the main thread.
func waitForResult<T: Sendable>(_ body: @escaping @Sendable () async throws -> T) throws -> T {
    let done = DispatchSemaphore(value: 0)
    let outcome = OSAllocatedUnfairLock(initialState: Result<T, Error>?.none)
    Task.detached {
        let result: Result<T, Error>
        do { result = .success(try await body()) } catch { result = .failure(error) }
        outcome.withLock { $0 = result }
        done.signal()
    }
    done.wait()
    return try outcome.withLock { try $0!.get() }
}

/// Static 2D-folded `ResEncoder` (`[1, 5, 88, 88] -> [1, 512]` FP16) executed on Apple Neural Engine (`CoreAI`).
public final class ANEResEncoder: @unchecked Sendable {
    public static let embeddingDim = 512

    private let lock = NSLock()
    private let runner: ([Float16]) throws -> [Float]

    public static func loadOrCompile(for weightsURL: URL, resEncoderOnly: Bool = false) -> ANEResEncoder? {
        guard let url = ANECompilerBridge.ensureCompiled(
            weightsURL: weightsURL,
            suffix: "resencoder",
            resEncoderOnly: resEncoderOnly
        ) else {
            return nil
        }
        return try? ANEResEncoder(aimodelURL: url)
    }

    public init(aimodelURL: URL) throws {
        #if canImport(CoreAI)
        guard #available(macOS 27, *) else {
            throw NSError(
                domain: "MWhisperFlamingo.ANE",
                code: 1,
                userInfo: [NSLocalizedDescriptionKey: "ANEResEncoder requires macOS 27+"]
            )
        }
        let function = try waitForResult {
            let options = SpecializationOptions(preferredComputeUnitKind: .neuralEngine)
            let model = try await AIModel(contentsOf: aimodelURL, options: options)
            guard let fn = try model.loadFunction(named: "serving_default") else {
                throw NSError(
                    domain: "MWhisperFlamingo.ANE",
                    code: 2,
                    userInfo: [NSLocalizedDescriptionKey: "Missing serving_default in \(aimodelURL.lastPathComponent)"]
                )
            }
            return fn
        }
        self.runner = { stacked in
            try waitForResult {
                let input = NDArray(scalars: stacked, shape: [1, 5, VideoPreprocessor.cropSize, VideoPreprocessor.cropSize])
                var outputs = try await function.run(inputs: ["frames": input])
                guard let nd = outputs.remove("embedding")?.ndArray else {
                    throw NSError(
                        domain: "MWhisperFlamingo.ANE",
                        code: 3,
                        userInfo: [NSLocalizedDescriptionKey: "Missing embedding output from ANE ResEncoder"]
                    )
                }
                let view = nd.view(as: Float16.self)
                var out = [Float](repeating: 0, count: Self.embeddingDim)
                for c in 0..<Self.embeddingDim {
                    out[c] = Float(view[scalarAt: [0, c]])
                }
                return out
            }
        }
        #else
        throw NSError(
            domain: "MWhisperFlamingo.ANE",
            code: 1,
            userInfo: [NSLocalizedDescriptionKey: "CoreAI framework unavailable"]
        )
        #endif
    }

    public func encodeWindow(_ stacked5x88x88: [Float16]) throws -> [Float] {
        try lock.withLock { try runner(stacked5x88x88) }
    }

    static func packFiveFrames(_ frames: [[Float]], into dst: inout [Float16]) {
        let plane = VideoPreprocessor.cropPixels
        for dt in 0..<5 {
            let src = frames[dt]
            let offset = dt * plane
            for i in 0..<plane {
                dst[offset + i] = Float16(src[i])
            }
        }
    }

    public func encodeSequence(
        frames88x88: [[Float]],
        cache: LiveANEResEncoderCache? = nil,
        shouldCancel: (() -> Bool)? = nil
    ) throws -> MLXArray {
        let count = frames88x88.count
        guard count > 0 else {
            return MLXArray.zeros([1, 0, Self.embeddingDim], dtype: .float32)
        }

        let plane = VideoPreprocessor.cropPixels
        let hashes: [UInt64]? = cache != nil ? frames88x88.map(hashMouthFrame) : nil
        var stacked = [Float16](repeating: 0, count: 5 * plane)
        var out = [Float]()
        out.reserveCapacity(count * Self.embeddingDim)

        for t in 0..<count {
            if shouldCancel?() == true { throw CancellationError() }

            let isInterior = (t >= 2 && t + 2 < count)
            let windowKey: UInt64? = (isInterior ? hashes : nil).map { h in
                hashFiveFrameWindow(h[t - 2], h[t - 1], h[t], h[t + 1], h[t + 2])
            }
            if let key = windowKey, let cached = cache?.lookup(key) {
                out.append(contentsOf: cached)
                continue
            }

            for dt in 0..<5 {
                let tau = t + dt - 2
                let dstOff = dt * plane
                if tau >= 0 && tau < count {
                    let src = frames88x88[tau]
                    for i in 0..<plane {
                        stacked[dstOff + i] = Float16(src[i])
                    }
                } else {
                    for i in 0..<plane {
                        stacked[dstOff + i] = 0
                    }
                }
            }

            let emb = try encodeWindow(stacked)
            if let key = windowKey {
                cache?.store(emb, for: key, precomputed: false)
            }
            out.append(contentsOf: emb)
        }

        return MLXArray(out, [1, count, Self.embeddingDim])
    }

    /// Extracts `[T, 88*88]` frames from an MLX NDHWC tensor `[1, T, 88, 88, 1]` for offline ANE decode.
    static func extractFrames(from videoTensor: MLXArray) -> [[Float]] {
        let tLen = videoTensor.dim(1)
        let plane = VideoPreprocessor.cropPixels
        let flat = videoTensor.asType(.float32).asArray(Float.self)
        guard flat.count == tLen * plane else { return [] }
        return (0..<tLen).map { t in
            Array(flat[(t * plane)..<((t + 1) * plane)])
        }
    }
}

/// Masked static-bucket Whisper `AudioEncoder` executed on Apple Neural Engine (`CoreAI`).
public final class ANEAudioEncoder: @unchecked Sendable {
    typealias Runner = (
        _ bucket: Int, _ mel: [Float16], _ melMask: [Float16], _ attnMask: [Float16],
        _ nMels: Int, _ validTokens: Int
    ) throws -> (values: [Float], width: Int)

    public let bucketSizes: [Int]
    private let lock = NSLock()
    private let runner: Runner

    init(bucketSizes: [Int], runner: @escaping Runner) {
        self.bucketSizes = bucketSizes
        self.runner = runner
    }

    public static func loadOrCompile(for weightsURL: URL) -> ANEAudioEncoder? {
        guard let url = ANECompilerBridge.ensureCompiled(
            weightsURL: weightsURL,
            suffix: "audioencoder"
        ) else {
            return nil
        }
        return try? ANEAudioEncoder(aimodelURL: url)
    }

    public convenience init(aimodelURL: URL) throws {
        #if canImport(CoreAI)
        guard #available(macOS 27, *) else {
            throw NSError(
                domain: "MWhisperFlamingo.ANE",
                code: 1,
                userInfo: [NSLocalizedDescriptionKey: "ANEAudioEncoder requires macOS 27+"]
            )
        }
        let loaded = try waitForResult { () -> [(Int, InferenceFunction)] in
            let options = SpecializationOptions(preferredComputeUnitKind: .neuralEngine)
            let model = try await AIModel(contentsOf: aimodelURL, options: options)
            var found: [(Int, InferenceFunction)] = []
            for name in model.functionNames.sorted() where name.hasPrefix("bucket_") {
                guard let cap = Int(name.dropFirst("bucket_".count)),
                      let fn = try model.loadFunction(named: name) else {
                    continue
                }
                found.append((cap, fn))
            }
            return found.sorted { $0.0 < $1.0 }
        }
        guard !loaded.isEmpty else {
            throw NSError(
                domain: "MWhisperFlamingo.ANE",
                code: 4,
                userInfo: [NSLocalizedDescriptionKey: "No bucket_* signatures in \(aimodelURL.lastPathComponent)"]
            )
        }
        let fnByBucket = Dictionary(uniqueKeysWithValues: loaded)
        self.init(bucketSizes: loaded.map(\.0)) { bucket, mel, melMask, attnMask, nMels, validTokens in
            guard let fn = fnByBucket[bucket] else {
                throw NSError(
                    domain: "MWhisperFlamingo.ANE",
                    code: 5,
                    userInfo: [NSLocalizedDescriptionKey: "Missing ANE audio bucket \(bucket)"]
                )
            }
            return try waitForResult {
                let melArr = NDArray(scalars: mel, shape: [1, 1, bucket * 2, nMels])
                let mmArr = NDArray(scalars: melMask, shape: [1, 1, bucket * 2, 1])
                let amArr = NDArray(scalars: attnMask, shape: [1, 1, 1, bucket])
                var outputs = try await fn.run(inputs: [
                    "mel": melArr,
                    "mel_mask": mmArr,
                    "attn_mask": amArr
                ])
                guard let nd = outputs.remove("xa")?.ndArray, nd.shape.count == 3 else {
                    throw NSError(
                        domain: "MWhisperFlamingo.ANE",
                        code: 6,
                        userInfo: [NSLocalizedDescriptionKey: "Missing xa output from ANE AudioEncoder"]
                    )
                }
                let width = nd.shape[2]
                let view = nd.view(as: Float16.self)
                var out = [Float](repeating: 0, count: validTokens * width)
                for t in 0..<validTokens {
                    let rowOff = t * width
                    for c in 0..<width {
                        out[rowOff + c] = Float(view[scalarAt: [0, t, c]])
                    }
                }
                return (out, width)
            }
        }
        #else
        throw NSError(
            domain: "MWhisperFlamingo.ANE",
            code: 1,
            userInfo: [NSLocalizedDescriptionKey: "CoreAI framework unavailable"]
        )
        #endif
    }

    public func encode(mel: MLXArray, nAudioCtx: Int) throws -> MLXArray? {
        guard mel.ndim == 3, mel.dim(0) == 1 else { return nil }
        let nMels = mel.dim(1)
        let rawLen = mel.dim(2)
        let validMelLen = min(rawLen, nAudioCtx * 2)
        guard validMelLen > 0 else { return nil }

        let validTokens = min(nAudioCtx, (validMelLen + 1) / 2)
        guard let bucket = bucketSizes.first(where: { $0 * 2 >= validMelLen && $0 >= validTokens }) else {
            return nil
        }

        let bucketMelLen = bucket * 2
        let srcFlat = mel[0, 0..<nMels, 0..<validMelLen].asType(.float32).asArray(Float.self)
        var melBuf = [Float16](repeating: 0, count: bucketMelLen * nMels)
        for m in 0..<nMels {
            let mOff = m * validMelLen
            for t in 0..<validMelLen {
                melBuf[t * nMels + m] = Float16(srcFlat[mOff + t])
            }
        }

        var melMask = [Float16](repeating: 0, count: bucketMelLen)
        for t in 0..<validMelLen { melMask[t] = 1 }

        var attnMask = [Float16](repeating: -10000, count: bucket)
        for t in 0..<validTokens { attnMask[t] = 0 }

        let result = try lock.withLock {
            try runner(bucket, melBuf, melMask, attnMask, nMels, validTokens)
        }
        return MLXArray(result.values, [1, validTokens, result.width])
    }
}
