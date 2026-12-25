import Accelerate
import Foundation
import MLX
import os

#if canImport(CoreAI)
import CoreAI

@available(macOS 27, *)
private extension NDArray {
    func halfValues(rows: Int) -> [Float16] {
        let width = shape.last!
        let view = view(as: Float16.self)
        if let values = view.contiguousElements {
            return values.withUnsafeBufferPointer { Array($0.prefix(rows * width)) }
        }
        // Core AI can return a padded layout with a non-unit stride.
        if shape.count == 2 { return (0..<width).map { view[scalarAt: [0, $0]] } }
        return (0..<rows).flatMap { row in
            (0..<width).map { view[scalarAt: [0, row, $0]] }
        }
    }
}
#endif

private struct EncoderWindow {
    private var frames: [(pixels: [Float], hash: Int, half: [Float16]?)] = []

    mutating func advance(to next: ArraySlice<[Float]>) -> Int {
        let overlap = frames.dropFirst().elementsEqual(next.dropLast()) { prior, current in
            prior.pixels.withUnsafeBufferPointer { previous in
                current.withUnsafeBufferPointer { $0.baseAddress == previous.baseAddress }
            }
        }
        if overlap {
            frames.removeFirst()
        } else {
            frames.removeAll(keepingCapacity: true)
        }
        for frame in next.dropFirst(frames.count) {
            var hasher = Hasher()
            frame.withUnsafeBytes { hasher.combine(bytes: $0) }
            frames.append((frame, hasher.finalize(), nil))
        }
        return frames.map(\.hash).hashValue
    }

    mutating func stack() -> [Float16] {
        var result = [Float16]()
        result.reserveCapacity(5 * VideoPreprocessor.cropPixels)
        for index in frames.indices {
            let half = frames[index].half ?? vDSP.floatToFloat16(frames[index].pixels)
            frames[index].half = half
            result.append(contentsOf: half)
        }
        return result
    }
}

public final class LiveANEResEncoderCache: @unchecked Sendable {
    private let lock = NSLock()
    private let jobs: AsyncStream<@Sendable (inout EncoderWindow) async -> Void>.Continuation
    private let pending = DispatchGroup()
    private let maxEntries: Int
    private var entries: [Int: [Float16]] = [:]
    private var order: [Int] = []
    private var generation = 0
    private var hits = 0
    private var precomputed = 0

    public init(maxEntries: Int = 1024) {
        self.maxEntries = max(16, maxEntries)
        let (stream, continuation) = AsyncStream<@Sendable (inout EncoderWindow) async -> Void>.makeStream()
        jobs = continuation
        Task(priority: .userInitiated) {
            var window = EncoderWindow()
            for await job in stream { await job(&window) }
        }
    }

    deinit { jobs.finish() }

    public var hitCount: Int { lock.withLock { hits } }
    public var precomputedCount: Int { lock.withLock { precomputed } }

    public func reset() {
        lock.withLock {
            generation &+= 1
            entries.removeAll(keepingCapacity: true)
            order.removeAll(keepingCapacity: true)
            hits = 0
            precomputed = 0
        }
    }

    fileprivate func lookup(_ key: Int) -> [Float16]? {
        lock.withLock {
            guard let value = entries[key] else { return nil }
            hits += 1
            return value
        }
    }

    fileprivate func store(_ value: [Float16], for key: Int, liveGeneration: Int? = nil) {
        lock.withLock {
            if let liveGeneration {
                guard liveGeneration == generation else { return }
                precomputed += 1
            }
            if entries.updateValue(value, forKey: key) == nil {
                order.append(key)
                if order.count > maxEntries {
                    entries.removeValue(forKey: order.removeFirst())
                }
            }
        }
    }

    public func enqueueLiveWindow(_ fiveFrames: [[Float]], encoder: ANEResEncoder) {
        guard fiveFrames.count == 5,
              fiveFrames.allSatisfy({ $0.count == VideoPreprocessor.cropPixels }) else { return }
        let current = lock.withLock { generation }
        pending.enter()
        jobs.yield { [weak self, pending] window in
            defer { pending.leave() }
            guard let self else { return }
            let key = window.advance(to: fiveFrames[...])
            guard lock.withLock({ generation == current && entries[key] == nil }) else { return }
            let frames = window.stack()
            if let embedding = try? await encoder.run(frames[...]) {
                store(embedding, for: key, liveGeneration: current)
            }
        }
    }

    public func waitForPending() {
        pending.wait()
    }
}

final class ANEEncoders: Sendable {
    static let liveQueue = DispatchQueue(label: "mwhisper.live.encoders", qos: .utility)
    private let state: OSAllocatedUnfairLock<(visual: ANEResEncoder?, audio: ANEAudioEncoder?)>

    var visual: ANEResEncoder? { state.withLock { $0.visual } }
    var audio: ANEAudioEncoder? { state.withLock { $0.audio } }

    init(visual: ANEResEncoder? = nil, audio: ANEAudioEncoder? = nil) {
        state = OSAllocatedUnfairLock(initialState: (visual, audio))
    }

    convenience init(for url: URL, visualOnly: Bool, live: Bool) {
        self.init()
        guard ANECompilerBridge.isEnabled else { return }
        // A cold Core AI specialization can take minutes. Live inference uses MLX until each encoder is ready.
        let load: @Sendable () -> Void = { [weak self] in
            guard self != nil else { return }
            let visual = ANEResEncoder.loadOrCompile(for: url, resEncoderOnly: visualOnly)
            self?.state.withLock { $0.visual = visual }
            guard !visualOnly, self != nil else { return }
            let audio = ANEAudioEncoder.loadOrCompile(for: url)
            self?.state.withLock { $0.audio = audio }
        }
        if live { Self.liveQueue.async(execute: load) } else { load() }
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

    static func findUVExecutable() -> URL? {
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
            let path = "\(entry)/uv"
            if fm.isExecutableFile(atPath: path) {
                return URL(fileURLWithPath: path)
            }
        }
        return nil
    }

    private static func runProcess(executable: URL, arguments: [String]) -> Int32 {
        let proc = Process()
        proc.executableURL = executable
        proc.arguments = arguments
        proc.environment = ProcessInfo.processInfo.environment
            .merging(["PYTHONDONTWRITEBYTECODE": "1"]) { _, new in new }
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
public final class ANEResEncoder: Sendable {
    public static let embeddingDim = 512

    fileprivate let run: @Sendable (ArraySlice<Float16>) async throws -> [Float16]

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
        self.run = { stacked in
            let input = NDArray(scalars: stacked, shape: [1, 5, VideoPreprocessor.cropSize, VideoPreprocessor.cropSize])
            var outputs = try await function.run(inputs: ["frames": input])
            guard let nd = outputs.remove("embedding")?.ndArray, nd.shape == [1, Self.embeddingDim] else {
                throw NSError(
                    domain: "MWhisperFlamingo.ANE",
                    code: 3,
                    userInfo: [NSLocalizedDescriptionKey: "Missing embedding output from ANE ResEncoder"]
                )
            }
            return nd.halfValues(rows: 1)
        }
        #else
        throw NSError(
            domain: "MWhisperFlamingo.ANE",
            code: 1,
            userInfo: [NSLocalizedDescriptionKey: "CoreAI framework unavailable"]
        )
        #endif
    }

    public func encode(
        videoTensor: MLXArray,
        cache: LiveANEResEncoderCache? = nil,
        shouldCancel: (@Sendable () -> Bool)? = nil
    ) throws -> MLXArray {
        let count = videoTensor.dim(1)
        guard count > 0 else {
            return MLXArray.zeros([1, 0, Self.embeddingDim], dtype: .float16)
        }
        let plane = VideoPreprocessor.cropPixels
        let half = padded(
            videoTensor.reshaped(count, plane).asType(.float16),
            widths: [IntOrPair((2, 2)), IntOrPair(0)]
        ).asArray(Float16.self)
        return try encodePadded(.half(half), count: count, shouldCancel: shouldCancel)
    }

    public func encodeSequence(
        frames88x88: [[Float]],
        cache: LiveANEResEncoderCache? = nil,
        shouldCancel: (@Sendable () -> Bool)? = nil
    ) throws -> MLXArray {
        let count = frames88x88.count
        guard count > 0 else {
            return MLXArray.zeros([1, 0, Self.embeddingDim], dtype: .float16)
        }
        let plane = VideoPreprocessor.cropPixels
        guard frames88x88.allSatisfy({ $0.count == plane }) else {
            throw CocoaError(.coderInvalidValue)
        }
        if let cache {
            let blank = [Float](repeating: 0, count: plane)
            let frames = [blank, blank] + frames88x88 + [blank, blank]
            return try encodePadded(.cached(frames, cache), count: count, shouldCancel: shouldCancel)
        }
        var half = [Float16](repeating: 0, count: 2 * plane)
        half.reserveCapacity((count + 4) * plane)
        for frame in frames88x88 {
            half.append(contentsOf: vDSP.floatToFloat16(frame))
        }
        half.append(contentsOf: repeatElement(0, count: 2 * plane))
        return try encodePadded(.half(half), count: count, shouldCancel: shouldCancel)
    }

    private enum PaddedInput {
        case half([Float16])
        case cached([[Float]], LiveANEResEncoderCache)
    }

    private func encodePadded(
        _ input: PaddedInput,
        count: Int,
        shouldCancel: (@Sendable () -> Bool)?
    ) throws -> MLXArray {
        let plane = VideoPreprocessor.cropPixels
        let values = try waitForResult { [run] in
            var out = [Float16]()
            out.reserveCapacity(count * Self.embeddingDim)
            var window = EncoderWindow()
            for index in 0..<count {
                if shouldCancel?() == true { throw CancellationError() }
                switch input {
                case .half(let half):
                    out.append(contentsOf: try await run(half[index * plane..<(index + 5) * plane]))
                case .cached(let frames, let cache):
                    let key = window.advance(to: frames[index..<(index + 5)])
                    let interior = index >= 2 && index + 2 < count
                    if interior, let cached = cache.lookup(key) {
                        out.append(contentsOf: cached)
                        continue
                    }
                    let embedding = try await run(window.stack()[...])
                    if interior { cache.store(embedding, for: key) }
                    out.append(contentsOf: embedding)
                }
            }
            return out
        }
        return MLXArray(values, [1, count, Self.embeddingDim])
    }
}

/// Masked static-bucket Whisper `AudioEncoder` executed on Apple Neural Engine (`CoreAI`).
public final class ANEAudioEncoder: @unchecked Sendable {
    typealias Runner = (
        _ bucket: Int, _ mel: [Float16], _ melMask: [Float16], _ attnMask: [Float16],
        _ nMels: Int, _ validTokens: Int
    ) throws -> (values: [Float16], width: Int)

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
                guard let nd = outputs.remove("xa")?.ndArray, nd.shape.count == 3,
                      nd.shape[0] == 1, nd.shape[1] >= validTokens else {
                    throw NSError(
                        domain: "MWhisperFlamingo.ANE",
                        code: 6,
                        userInfo: [NSLocalizedDescriptionKey: "Missing xa output from ANE AudioEncoder"]
                    )
                }
                return (nd.halfValues(rows: validTokens), nd.shape[2])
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
        var melBuf = mel[0, 0..., 0..<validMelLen].transposed().asArray(Float16.self)
        melBuf.append(contentsOf: repeatElement(0, count: (bucketMelLen - validMelLen) * nMels))
        let melMask = [Float16](repeating: 1, count: validMelLen) + Array(repeating: 0, count: bucketMelLen - validMelLen)
        let attnMask = [Float16](repeating: 0, count: validTokens) + Array(repeating: -10000, count: bucket - validTokens)

        let result = try lock.withLock {
            try runner(bucket, melBuf, melMask, attnMask, nMels, validTokens)
        }
        return MLXArray(result.values, [1, validTokens, result.width])
    }
}
