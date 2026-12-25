import Foundation
import MLX
import os

/// Copy the handler under lock so it can replace itself during a callback.
@propertyWrapper
public struct LockedCallback<Handler: Sendable>: Sendable {
    private let handler = OSAllocatedUnfairLock(initialState: Handler?.none)

    public init() {}

    public var wrappedValue: Handler? {
        get { handler.withLock { $0 } }
        nonmutating set { handler.withLock { $0 = newValue } }
    }
}

public enum LiveSessionState: Sendable, Equatable {
    case idle
    case recording(startedAt: Date)
    case decoding
    case loading(String)
}

public struct LiveSessionConfig: Sendable {
    public var weightsURL: URL
    public var language: String
    public var mode: DecodeMode
    public let cameraQuery: String?
    public let d435RingPath: String?
    public var modelsDir: URL?
    public let includePreviewImage: Bool
    public let beamSize: Int
    public var lipDepthEnabled: Bool

    public init(
        weightsURL: URL,
        language: String = "en",
        mode: DecodeMode = .avsr,
        cameraQuery: String? = nil,
        d435RingPath: String? = nil,
        modelsDir: URL? = nil,
        includePreviewImage: Bool = true,
        beamSize: Int = 1,
        lipDepthEnabled: Bool = false
    ) {
        self.weightsURL = weightsURL
        self.language = language
        self.mode = mode
        self.cameraQuery = cameraQuery
        self.d435RingPath = d435RingPath
        self.modelsDir = modelsDir
        self.includePreviewImage = includePreviewImage
        self.beamSize = max(1, beamSize)
        self.lipDepthEnabled = lipDepthEnabled
    }
}

/// The loading state excludes recording while a device or model switch awaits permission.
public final class LiveSessionController: @unchecked Sendable {
    public static let minimumAudioSamples: Int = 3200 // 0.2 s at 16 kHz
    public static let minimumStreamingSamples: Int = 8000 // 0.5 s at 16 kHz
    public static let streamingIntervalSec: Double = 0.8

    private var currentConfig: LiveSessionConfig
    private var currentEngine: LiveRecognizer
    public var config: LiveSessionConfig { stateLock.withLock { currentConfig } }
    public var engine: LiveRecognizer { stateLock.withLock { currentEngine } }
    private var flamingoSettings: (language: String, mode: DecodeMode) = ("en", .avsr)
    private var recordingStartNs: UInt64 = 0
    public let audioCapture = LiveAudioCapture()
    private var currentSource: (any LiveVideoCaptureSource)?
    public var videoSource: (any LiveVideoCaptureSource)? { stateLock.withLock { currentSource } }
    private var persistentD435Source: LiveD435Capture?

    public var selectedCameraID: String? { videoSource?.selectedCameraID }
    public var selectedCameraName: String? { videoSource?.selectedCameraName }

    private let stateLock = NSLock()
    private let decodeQueue = DispatchQueue(label: "mwhisper.live.decode", qos: .userInitiated)
    private let aneWindowCache = LiveANEResEncoderCache()
    private var _state: LiveSessionState = .idle
    private var recordingGeneration: Int = 0
    private var partialInFlight: Bool = false
    private var streamingTimer: DispatchSourceTimer?

    @LockedCallback public var onStateChange: (@Sendable (LiveSessionState) -> Void)?
    private var frameHandler: (@Sendable (LiveVideoFrame) -> Void)?
    public var onVideoFrame: (@Sendable (LiveVideoFrame) -> Void)? {
        get { stateLock.withLock { frameHandler } }
        set { stateLock.withLock { frameHandler = newValue; currentSource?.onFrame = newValue } }
    }

    public var onAudioStats: (@Sendable (_ level: Float, _ rmsDb: Float) -> Void)? {
        get { audioCapture.onAudioStats }
        set { audioCapture.onAudioStats = newValue }
    }

    @LockedCallback public var onPartialResult: (@Sendable (DecodeResult) -> Void)?
    @LockedCallback package var onLipDepthRecording: (@Sendable (LipDepthRecording) -> Void)?
    @LockedCallback public var onUtteranceDiagnostics:
        (@Sendable (DecodeResult, AudioDiagnostics?, AVSyncDiagnostics) -> Void)?
    @LockedCallback public var onStatusMessage: (@Sendable (String) -> Void)?

    public var state: LiveSessionState { stateLock.withLock { _state } }

    public convenience init(engine: MWhisperFlamingoEngine, config: LiveSessionConfig) throws {
        try self.init(engine: .flamingo(engine), config: config)
    }

    public init(engine: LiveRecognizer, config: LiveSessionConfig) throws {
        if !config.lipDepthEnabled {
            guard engine.visualOnly == (config.mode == .vsr) else { throw RecognitionError.requiresUSR }
            if engine.visualOnly, config.language != "en" { throw RecognitionError.englishOnly }
        }
        currentEngine = engine
        currentConfig = config
        if config.lipDepthEnabled || config.mode != .asr || config.includePreviewImage {
            currentSource = try Self.makeInitialSource(config)
        }
        persistentD435Source = currentSource as? LiveD435Capture
    }

    private static func makeInitialSource(_ config: LiveSessionConfig) throws -> any LiveVideoCaptureSource {
        if let path = config.d435RingPath?.trimmingCharacters(in: .whitespacesAndNewlines), !path.isEmpty {
            return try LiveD435Capture(
                ringPath: path,
                includePreviewImage: config.includePreviewImage,
                measureLipDepth: config.lipDepthEnabled
            )
        }
        let query = config.cameraQuery?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
        let wantsD435 = config.lipDepthEnabled || query.contains("d435") || query.contains("realsense")
        let makeCam = {
            try LiveCameraCapture(cameraQuery: config.cameraQuery, includePreviewImage: config.includePreviewImage)
        }
        guard query.isEmpty || wantsD435 else { return try makeCam() }
        do {
            return try LiveD435Capture(
                includePreviewImage: config.includePreviewImage,
                measureLipDepth: config.lipDepthEnabled
            )
        } catch {
            if wantsD435 { throw error }
            fputs("D435i unavailable (\(error)); falling back to system camera.\n", stderr); fflush(stderr)
            return try makeCam()
        }
    }

    public func startCapture() async throws {
        if !config.lipDepthEnabled, !engine.visualOnly { try await audioCapture.start() }
        do { try await videoSource?.start() } catch { audioCapture.stop(); throw error }
    }

    package func setMediaPipeZ(_ enabled: Bool) throws {
        guard state == .idle, let source = videoSource else { throw RecognitionError.noVideo }
        if let camera = source as? LiveCameraCapture {
            try camera.setMediaPipeZ(enabled)
        } else if let camera = source as? LiveD435Capture {
            camera.setMediaPipeZ(enabled)
        }
    }

    public func stopCapture() {
        stopStreamingTimer()
        let (current, parked) = stateLock.withLock { (currentSource, persistentD435Source) }
        current?.stop()
        if let parked, parked !== current { parked.stop() }
        audioCapture.stop()
    }

    public func takeTrackerMeanMilliseconds() -> Double? {
        (videoSource as? LiveD435Capture)?.trackerTimings?.takeMeanMilliseconds()
    }

    public func listVideoDevices() -> [VideoInputDevice] {
        let (parked, source) = stateLock.withLock { (persistentD435Source, currentSource) }
        let hasD435 = parked?.isStreamAlive == true || source is LiveD435Capture
            || LiveD435Capture.isRealSenseConnectedOnUSB()
        let d435 = hasD435 ? [VideoInputDevice(
            id: LiveD435Capture.deviceID, name: "Intel RealSense D435i (RGB-D 3D)", kind: .d435i
        )] : []
        return d435 + LiveCameraCapture.discoverCameras().map {
            VideoInputDevice(id: $0.uniqueID, name: $0.localizedName, kind: .avCamera(uniqueID: $0.uniqueID))
        }
    }

    public func switchVideoDevice(
        _ device: VideoInputDevice,
        completion: @escaping @Sendable (Result<String, Error>) -> Void
    ) {
        let decision: (includePreview: Bool, measureLipDepth: Bool, activeName: String?)? = stateLock.withLock {
            guard _state == .idle else { return nil }
            if currentSource?.selectedCameraID == device.id {
                return (
                    currentConfig.includePreviewImage,
                    currentConfig.lipDepthEnabled,
                    currentSource?.selectedCameraName ?? device.name
                )
            }
            _state = .loading(device.name); recordingGeneration += 1
            return (currentConfig.includePreviewImage, currentConfig.lipDepthEnabled, nil)
        }
        guard let decision else {
            return completion(.failure(Self.liveError(code: 2, "Stop recording before switching cameras.")))
        }
        if let activeName = decision.activeName { return completion(.success(activeName)) }
        onStateChange?(.loading(device.name))

        Task { [weak self] in
            guard let self else { return }
            let (previous, parked) = stateLock.withLock { (currentSource, persistentD435Source) }
            if let parked, previous === parked { parked.setPaused(true) } else { previous?.stop() }
            do {
                let next = try await Self.openVideoDevice(
                    device,
                    parked: parked,
                    includePreview: decision.includePreview,
                    measureLipDepth: decision.measureLipDepth
                )
                stateLock.withLock {
                    previous?.onFrame = nil; previous?.recorder.onFiveFrameWindow = nil
                    next.onFrame = frameHandler; currentSource = next
                    if let d435 = next as? LiveD435Capture { persistentD435Source = d435 }
                }
                setState(.idle); completion(.success(next.selectedCameraName))
            } catch {
                if let parked, previous === parked, parked.isStreamAlive { parked.setPaused(false) } else {
                    try? await previous?.start()
                }
                setState(.idle); completion(.failure(error))
            }
        }
    }

    private static func openVideoDevice(
        _ device: VideoInputDevice, parked: LiveD435Capture?, includePreview: Bool, measureLipDepth: Bool
    ) async throws -> any LiveVideoCaptureSource {
        switch device.kind {
        case .d435i:
            if let parked, parked.isStreamAlive { parked.setPaused(false); return parked }
            let d435 = try LiveD435Capture(includePreviewImage: includePreview, measureLipDepth: measureLipDepth)
            try d435.start()
            return d435
        case let .avCamera(uniqueID):
            let cam = try LiveCameraCapture(cameraQuery: uniqueID, includePreviewImage: includePreview)
            try await cam.start()
            return cam
        }
    }

    public func setLanguage(_ language: String) {
        let trimmed = language.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard !trimmed.isEmpty else { return }
        stateLock.withLock {
            if !currentConfig.lipDepthEnabled, !currentEngine.visualOnly { currentConfig.language = trimmed }
        }
    }

    public func setMode(_ mode: DecodeMode) {
        stateLock.withLock {
            if !currentConfig.lipDepthEnabled, !currentEngine.visualOnly, mode != .vsr { currentConfig.mode = mode }
        }
    }

    public func setModelsDir(_ dir: URL?) {
        stateLock.withLock { currentConfig.modelsDir = dir?.standardizedFileURL }
    }

    public func switchModel(
        weightsURL: URL,
        mode: DecodeMode? = nil,
        completion: @escaping @Sendable (Result<(engine: LiveRecognizer, loadSec: Double), Error>) -> Void
    ) {
        switchModel(weights: ModelWeights(weightsURL), mode: mode, completion: completion)
    }

    package func switchModel(
        weights: sending ModelWeights,
        mode: DecodeMode? = nil,
        completion: @escaping @Sendable (Result<(engine: LiveRecognizer, loadSec: Double), Error>) -> Void
    ) {
        let weightsURL = weights.url
        let label = weightsURL.deletingPathExtension().lastPathComponent
        let accepted: Bool? = stateLock.withLock {
            if currentConfig.lipDepthEnabled { return nil }
            guard _state == .idle else { return false }
            _state = .loading(label); recordingGeneration += 1
            return true
        }
        guard let accepted else {
            return completion(.failure(Self.liveError(code: 3, "Model switching is disabled in lip-depth mode.")))
        }
        guard accepted else {
            return completion(.failure(Self.liveError(code: 1, "Stop recording before switching models.")))
        }
        onStateChange?(.loading(label))

        Task { [weak self] in
            guard let self else { return }
            do {
                let start = CFAbsoluteTimeGetCurrent()
                let newEngine = try LiveRecognizer(weights: weights)
                if let mode, (mode == .vsr) != newEngine.visualOnly { throw RecognitionError.requiresUSR }
                if newEngine.visualOnly {
                    guard videoSource != nil else { throw RecognitionError.noVideo }
                    audioCapture.stop()
                } else if engine.visualOnly {
                    do { try await audioCapture.start() } catch { audioCapture.stop(); throw error }
                }
                let loadSec = CFAbsoluteTimeGetCurrent() - start
                stateLock.withLock {
                    if !currentEngine.visualOnly { flamingoSettings = (currentConfig.language, currentConfig.mode) }
                    currentEngine = newEngine; currentConfig.weightsURL = weightsURL
                    currentConfig.language = newEngine.visualOnly ? "en" : flamingoSettings.language
                    currentConfig.mode = newEngine.visualOnly ? .vsr : (mode ?? flamingoSettings.mode)
                }
                aneWindowCache.reset(); MLX.Memory.clearCache()
                setState(.idle); completion(.success((newEngine, loadSec)))
            } catch { setState(.idle); completion(.failure(error)) }
        }
    }

    /// Toggles push-to-talk recording. Returns `true` if recording started, `false` otherwise.
    @discardableResult
    public func toggleRecording() -> Bool {
        stateLock.lock()
        if currentConfig.lipDepthEnabled {
            stateLock.unlock()
            return false
        }
        switch _state {
        case .idle:
            let started = Date(), fenceNs = MonotonicClock.nowNs()
            _state = .recording(startedAt: started); recordingGeneration += 1
            let gen = recordingGeneration; partialInFlight = false
            currentSource?.recorder.onFiveFrameWindow = currentConfig.mode == .asr ? nil : precomputeWindow
            currentSource?.recorder.begin(atNs: fenceNs); recordingStartNs = fenceNs
            if !currentEngine.visualOnly { audioCapture.beginUtterance(atNs: fenceNs) }
            startStreamingTimerLocked(generation: gen); stateLock.unlock()
            onStateChange?(.recording(startedAt: started)); return true
        case .recording:
            _state = .decoding; recordingGeneration += 1; cancelStreamingTimerLocked()
            let endFenceNs = MonotonicClock.nowNs()
            let audio = currentEngine.visualOnly ? nil : audioCapture.endUtterance(atNs: endFenceNs)
            let targetFrames = audio.map {
                VideoPreprocessor.expectedVideoFrameCount(audioSampleCount: $0.samples.count)
            } ?? Self.videoFrameCount(from: recordingStartNs, to: endFenceNs)
            let videoAligned = currentSource?.recorder.end(
                audioStartNs: audio?.startNs ?? recordingStartNs,
                audioEndNs: audio?.endNs ?? endFenceNs,
                targetFrameCount: targetFrames
            ) ?? (frames: [], sync: .zero)
            let config = currentConfig
            stateLock.unlock()
            submitFinalDecode(audio: audio, video: videoAligned, config: config, targetFrames: targetFrames)
            return false
        case .decoding, .loading:
            stateLock.unlock()
            return false
        }
    }

    private func submitFinalDecode(
        audio: CapturedAudioUtterance?,
        video: (frames: [[Float]], sync: AVSyncDiagnostics),
        config: LiveSessionConfig,
        targetFrames: Int
    ) {
        if audio == nil, video.frames.isEmpty {
            setState(.idle)
            onStatusMessage?(RecognitionError.noVideo.localizedDescription)
            return
        }
        if audio.map({ $0.samples.count < Self.minimumAudioSamples }) ?? (video.frames.count < 5) {
            setState(.idle)
            onStatusMessage?("Recording too short (<0.2s) — ignored.")
            return
        }
        if let audio, audio.diagnostics.peak < 0.002 {
            onStatusMessage?(String(
                format: "Warning: recorded audio is nearly silent (%.0f dB) — check microphone selection.",
                audio.diagnostics.rmsDb
            ))
        }
        onStateChange?(.decoding)
        decodeQueue.async { [weak self] in
            guard let self else { return }
            func deliverRecording(_ hypothesis: String) {
                guard video.frames.count == targetFrames,
                      let depth = LipDepthSignals(lipDepthMM: video.sync.lipDepthMM, mediaPipeZ: video.sync.mediaPipeZ,
                                                  count: targetFrames),
                      depth.validCount > 0, USR2Engine.hasChangingFrames(video.frames) else { return }
                onLipDepthRecording?(LipDepthRecording(
                    frames: video.frames, audio: audio?.samples, depth: depth, hypothesis: hypothesis,
                    language: config.language, mode: config.mode, headPose: video.sync.headPose
                ))
            }
            do {
                let options = DecodeOptions(language: config.language, mode: config.mode, beamSize: config.beamSize)
                let result = try engine.decode(
                    audio: audio?.samples ?? [], video: video.frames, lipDepthMM: video.sync.lipDepthMM,
                    mediaPipeZ: video.sync.mediaPipeZ, options: options, aneResCache: aneWindowCache
                )
                deliverRecording(result.text)
                setState(.idle)
                onUtteranceDiagnostics?(result, audio?.diagnostics, video.sync)
            } catch {
                deliverRecording("")
                setState(.idle)
                onStatusMessage?("Decode error: \(error)")
            }
        }
    }
}

extension LiveSessionController {
    package func trainLipDepth(
        _ recordings: [LipDepthRecording], progress: @escaping @Sendable (String) -> Void
    ) async throws -> LipDepthTrial {
        let loading = LiveSessionState.loading("depth adapter")
        let idle = stateLock.withLock {
            guard _state == .idle else { return false }
            _state = loading
            return true
        }
        guard idle else { throw LipDepthTrainingError("Stop recording before training.") }
        onStateChange?(loading)
        let camera = videoSource as? LiveD435Capture
        camera?.setPaused(true)
        defer {
            camera?.setPaused(false)
            setState(.idle)
        }
        let cancelled = OSAllocatedUnfairLock(initialState: false)
        return try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { continuation in
                decodeQueue.async { [self] in
                    let training = LipDepthTraining(
                        engine: engine, config: config, progress: progress,
                        cancelled: { cancelled.withLock { $0 } }
                    )
                    continuation.resume(with: Result { try training.run(recordings) })
                }
            }
        } onCancel: {
            cancelled.withLock { $0 = true }
        }
    }

    private func startStreamingTimerLocked(generation: Int) {
        cancelStreamingTimerLocked()
        let timer = DispatchSource.makeTimerSource(queue: DispatchQueue.global(qos: .utility))
        timer.schedule(deadline: .now() + Self.streamingIntervalSec, repeating: Self.streamingIntervalSec)
        timer.setEventHandler { [weak self] in self?.attemptStreamingDecode(generation: generation) }
        streamingTimer = timer
        timer.resume()
    }

    private func cancelStreamingTimerLocked() {
        streamingTimer?.cancel()
        streamingTimer = nil
    }

    private func stopStreamingTimer() {
        stateLock.withLock { cancelStreamingTimerLocked(); recordingGeneration += 1 }
    }

    private func isRecording(generation: Int) -> Bool {
        stateLock.withLock {
            if case .recording = _state { return recordingGeneration == generation }
            return false
        }
    }

    static func videoFrameCount(from start: UInt64, to end: UInt64) -> Int {
        guard end > start else { return 0 }
        return Int((Double(end - start) * VideoPreprocessor.defaultVideoFPS / 1e9).rounded())
    }

    private func attemptStreamingDecode(generation: Int) {
        stateLock.lock()
        guard case .recording = _state, recordingGeneration == generation, !partialInFlight else {
            stateLock.unlock()
            return
        }
        let visualOnly = currentEngine.visualOnly
        let bounds = visualOnly
            ? (samples: [], startNs: recordingStartNs, endNs: MonotonicClock.nowNs())
            : audioCapture.snapshot()
        let targetFrames = visualOnly
            ? Self.videoFrameCount(from: bounds.startNs, to: bounds.endNs)
            : VideoPreprocessor.expectedVideoFrameCount(audioSampleCount: bounds.samples.count)
        guard visualOnly ? targetFrames >= 13 : bounds.samples.count >= Self.minimumStreamingSamples else {
            stateLock.unlock()
            return
        }
        let config = currentConfig
        let video = config.mode == .asr ? nil : currentSource?.recorder.snapshotForDecode(
            startNs: bounds.startNs, count: targetFrames,
            includeDepth: LipDepthSource.allCases.contains(where: currentEngine.hasAdapter(for:))
        )
        partialInFlight = true
        stateLock.unlock()

        decodeQueue.async { [weak self] in
            guard let self else { return }
            defer { stateLock.withLock { partialInFlight = false } }
            // Cancel immediately when PTT stops so final utterance decode never stalls behind a partial.
            let shouldCancel: @Sendable () -> Bool = { [weak self] in
                !(self?.isRecording(generation: generation) ?? false)
            }
            var options = DecodeOptions(
                language: config.language, mode: config.mode, beamSize: 1, shouldCancel: shouldCancel
            )
            options.collectGates = false
            guard let result = try? engine.decode(
                audio: bounds.samples, video: video?.frames ?? [], lipDepthMM: video?.sync.lipDepthMM,
                mediaPipeZ: video?.sync.mediaPipeZ,
                options: options, aneResCache: aneWindowCache
            ), isRecording(generation: generation) else { return }
            onPartialResult?(result)
        }
    }

    private var precomputeWindow: @Sendable ([[Float]]) -> Void {
        { [weak self] fiveFrames in
            guard let self, let ane = engine.aneResEncoder else { return }
            aneWindowCache.enqueueLiveWindow(fiveFrames, encoder: ane)
        }
    }

    private static func liveError(code: Int, _ message: String) -> NSError {
        NSError(domain: "MWhisperFlamingo.Live", code: code, userInfo: [NSLocalizedDescriptionKey: message])
    }

    private func setState(_ newState: LiveSessionState) {
        stateLock.withLock { _state = newState }
        onStateChange?(newState)
    }
}
