import Foundation
import MLX
import os

// Copy the handler under lock so it can replace itself during a callback.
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
    public let weightsURL: URL
    public let language: String
    public let mode: DecodeMode
    public let cameraQuery: String?
    public let d435ControlSocketPath: String?
    public let modelsDir: URL?
    public let includePreviewImage: Bool
    public let beamSize: Int

    public init(
        weightsURL: URL,
        language: String = "en",
        mode: DecodeMode = .avsr,
        cameraQuery: String? = nil,
        d435ControlSocketPath: String? = nil,
        modelsDir: URL? = nil,
        includePreviewImage: Bool = true,
        beamSize: Int = 1
    ) {
        self.weightsURL = weightsURL
        self.language = language
        self.mode = mode
        self.cameraQuery = cameraQuery
        self.d435ControlSocketPath = d435ControlSocketPath
        self.modelsDir = modelsDir
        self.includePreviewImage = includePreviewImage
        self.beamSize = max(1, beamSize)
    }

    fileprivate func replacing(
        weightsURL: URL? = nil,
        language: String? = nil,
        mode: DecodeMode? = nil,
        modelsDir: URL?? = nil
    ) -> LiveSessionConfig {
        LiveSessionConfig(
            weightsURL: weightsURL ?? self.weightsURL,
            language: language ?? self.language,
            mode: mode ?? self.mode,
            cameraQuery: cameraQuery,
            d435ControlSocketPath: d435ControlSocketPath,
            modelsDir: modelsDir ?? self.modelsDir,
            includePreviewImage: includePreviewImage,
            beamSize: beamSize
        )
    }
}

// The state lock protects session snapshots. Only decodeQueue runs inference or replaces devices and models.
public final class LiveSessionController: @unchecked Sendable {
    public static let minimumAudioSamples: Int = 3_200 // 0.2 s at 16 kHz
    public static let minimumStreamingSamples: Int = 8_000 // 0.5 s at 16 kHz
    public static let streamingIntervalSec: Double = 0.8

    private var currentConfig: LiveSessionConfig
    private var currentEngine: LiveRecognizer
    public var config: LiveSessionConfig { stateLock.withLock { currentConfig } }
    public var engine: LiveRecognizer { stateLock.withLock { currentEngine } }
    private var flamingoSettings: (language: String, mode: DecodeMode) = ("en", .avsr)
    private var recordingStartNs: UInt64 = 0
    public let audioCapture: LiveAudioCapture
    private var currentSource: (any LiveVideoCaptureSource)?
    public var videoSource: (any LiveVideoCaptureSource)? { stateLock.withLock { currentSource } }
    private var persistentD435Source: LiveD435Capture?
    public var cameraCapture: LiveCameraCapture? { videoSource as? LiveCameraCapture }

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
    @LockedCallback public var onVideoFrame: (@Sendable (LiveVideoFrame) -> Void)?
    @LockedCallback public var onAudioLevel: (@Sendable (Float) -> Void)?
    @LockedCallback public var onAudioStats: (@Sendable (_ level: Float, _ rmsDb: Float) -> Void)?
    @LockedCallback public var onPartialResult: (@Sendable (DecodeResult) -> Void)?
    @LockedCallback public var onDecodeResult: (@Sendable (DecodeResult) -> Void)?
    @LockedCallback public var onUtteranceResult: (@Sendable (_ result: DecodeResult, _ audioRmsDb: Float) -> Void)?
    @LockedCallback public var onUtteranceDiagnostics:
        (@Sendable (DecodeResult, AudioDiagnostics?, AVSyncDiagnostics) -> Void)?
    @LockedCallback public var onStatusMessage: (@Sendable (String) -> Void)?

    public var state: LiveSessionState { stateLock.withLock { _state } }

    public convenience init(engine: MWhisperFlamingoEngine, config: LiveSessionConfig) throws {
        try self.init(engine: .flamingo(engine), config: config)
    }

    public init(engine: LiveRecognizer, config: LiveSessionConfig) throws {
        guard engine.visualOnly == (config.mode == .vsr) else { throw RecognitionError.requiresUSR }
        if engine.visualOnly && config.language != "en" { throw RecognitionError.englishOnly }
        currentEngine = engine
        currentConfig = config
        self.audioCapture = LiveAudioCapture()
        if config.mode != .asr || config.includePreviewImage {
            let makeCamera = {
                try LiveCameraCapture(
                    cameraQuery: config.cameraQuery,
                    includePreviewImage: config.includePreviewImage
                )
            }
            if let sockPath = config.d435ControlSocketPath?.trimmingCharacters(in: .whitespacesAndNewlines), !sockPath.isEmpty {
                let d435 = try LiveD435Capture(controlSocketPath: sockPath, includePreviewImage: config.includePreviewImage)
                self.persistentD435Source = d435
                currentSource = d435
            } else {
                let query = config.cameraQuery?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
                let wantsD435 = query.contains("d435") || query.contains("realsense")
                if query.isEmpty || wantsD435 {
                    do {
                        currentSource = try LiveD435Capture(includePreviewImage: config.includePreviewImage)
                    } catch {
                        if wantsD435 { throw error }
                        fputs("D435i unavailable (\(error)); falling back to system camera.\n", stderr)
                        fflush(stderr)
                        currentSource = try makeCamera()
                    }
                } else {
                    currentSource = try makeCamera()
                }
            }
        }

        self.audioCapture.onLevel = { [weak self] level in
            self?.onAudioLevel?(level)
        }
        self.audioCapture.onAudioStats = { [weak self] level, rmsDb in
            self?.onAudioStats?(level, rmsDb)
        }
        self.videoSource?.onFrame = forwardFrame
        attachANEPrecomputer(to: self.videoSource)
    }

    public func startCapture() throws {
        if !engine.visualOnly { try audioCapture.start() }
        do {
            try videoSource?.start()
        } catch {
            audioCapture.stop()
            throw error
        }
    }

    public func stopCapture() {
        stopStreamingTimer()
        let (current, parked) = stateLock.withLock { (currentSource, persistentD435Source) }
        current?.stop()
        if let parked, parked !== current {
            parked.stop()
        }
        audioCapture.stop()
    }

    public func takeTrackerMeanMilliseconds() -> Double? {
        (videoSource as? LiveD435Capture)?.trackerTimings?.takeMeanMilliseconds()
    }

    public func listVideoDevices() -> [VideoInputDevice] {
        let (parkedD435, source) = stateLock.withLock { (persistentD435Source, currentSource) }

        var devices: [VideoInputDevice] = []
        if parkedD435?.isStreamAlive == true
            || (source is LiveD435Capture)
            || LiveD435Capture.isRealSenseConnectedOnUSB() {
            devices.append(VideoInputDevice(
                id: LiveD435Capture.deviceID,
                name: "Intel RealSense D435i (RGB-D 3D)",
                kind: .d435i
            ))
        }
        for dev in LiveCameraCapture.discoverCameras() {
            devices.append(VideoInputDevice(
                id: dev.uniqueID,
                name: dev.localizedName,
                kind: .avCamera(uniqueID: dev.uniqueID)
            ))
        }
        return devices
    }

    public func switchVideoDevice(
        _ device: VideoInputDevice,
        completion: @escaping @Sendable (Result<String, Error>) -> Void
    ) {
        stateLock.lock()
        guard _state == .idle else {
            stateLock.unlock()
            completion(.failure(Self.liveError(code: 2, "Stop recording before switching cameras.")))
            return
        }
        if currentSource?.selectedCameraID == device.id {
            let activeName = currentSource?.selectedCameraName ?? device.name
            stateLock.unlock()
            completion(.success(activeName))
            return
        }
        _state = .loading(device.name)
        recordingGeneration += 1
        let includePreview = currentConfig.includePreviewImage
        stateLock.unlock()
        onStateChange?(.loading(device.name))

        decodeQueue.async { [weak self] in
            guard let self else { return }
            let (previousSource, parkedD435) = stateLock.withLock {
                (currentSource, persistentD435Source)
            }
            previousSource?.onFrame = nil
            (previousSource as? RecordingCaptureSource)?.recorder.onFiveFrameWindow = nil
            if let parkedD435, previousSource === parkedD435 {
                parkedD435.setPaused(true)
            } else {
                previousSource?.stop()
            }

            do {
                let newSource: any LiveVideoCaptureSource
                switch device.kind {
                case .d435i:
                    if let d435 = parkedD435, d435.isStreamAlive {
                        d435.onFrame = self.forwardFrame
                        d435.setPaused(false)
                        newSource = d435
                    } else {
                        let d435 = try LiveD435Capture(includePreviewImage: includePreview)
                        d435.onFrame = self.forwardFrame
                        try d435.start()
                        newSource = d435
                    }
                case .avCamera(let uniqueID):
                    let cam = try LiveCameraCapture(cameraQuery: uniqueID, includePreviewImage: includePreview)
                    cam.onFrame = self.forwardFrame
                    try cam.start()
                    newSource = cam
                }
                stateLock.withLock { self.currentSource = newSource }
                self.attachANEPrecomputer(to: newSource)
                self.setState(.idle)
                completion(.success(newSource.selectedCameraName))
            } catch {
                if let prev = previousSource {
                    prev.onFrame = self.forwardFrame
                    if let parkedD435, prev === parkedD435, parkedD435.isStreamAlive {
                        parkedD435.setPaused(false)
                    } else {
                        try? prev.start()
                    }
                }
                self.attachANEPrecomputer(to: previousSource)
                self.setState(.idle)
                completion(.failure(error))
            }
        }
    }

    public func setLanguage(_ language: String) {
        let trimmed = language.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard !trimmed.isEmpty else { return }
        stateLock.withLock {
            if !currentEngine.visualOnly { currentConfig = currentConfig.replacing(language: trimmed) }
        }
    }

    public func setMode(_ mode: DecodeMode) {
        stateLock.withLock {
            if !currentEngine.visualOnly, mode != .vsr { currentConfig = currentConfig.replacing(mode: mode) }
        }
    }

    public func setModelsDir(_ dir: URL?) {
        stateLock.withLock { currentConfig = currentConfig.replacing(modelsDir: .some(dir?.standardizedFileURL)) }
    }

    public func switchModel(
        weightsURL: URL,
        mode: DecodeMode? = nil,
        completion: @escaping @Sendable (Result<(engine: LiveRecognizer, loadSec: Double), Error>) -> Void
    ) {
        stateLock.lock()
        guard _state == .idle else {
            stateLock.unlock()
            completion(.failure(Self.liveError(code: 1, "Stop recording before switching models.")))
            return
        }
        let label = weightsURL.deletingPathExtension().lastPathComponent
        _state = .loading(label)
        recordingGeneration += 1
        stateLock.unlock()
        onStateChange?(.loading(label))

        decodeQueue.async { [weak self] in
            guard let self else { return }
            do {
                let t0 = CFAbsoluteTimeGetCurrent()
                let newEngine = try LiveRecognizer(weightsURL: weightsURL)
                if let mode, (mode == .vsr) != newEngine.visualOnly { throw RecognitionError.requiresUSR }
                if newEngine.visualOnly {
                    guard self.videoSource != nil else { throw RecognitionError.noVideo }
                    self.audioCapture.stop()
                } else if self.engine.visualOnly {
                    do { try self.audioCapture.start() }
                    catch {
                        self.audioCapture.stop()
                        throw error
                    }
                }
                let loadSec = CFAbsoluteTimeGetCurrent() - t0
                stateLock.withLock {
                    if !self.currentEngine.visualOnly {
                        self.flamingoSettings = (self.currentConfig.language, self.currentConfig.mode)
                    }
                    self.currentEngine = newEngine
                    self.currentConfig = self.currentConfig.replacing(
                        weightsURL: weightsURL,
                        language: newEngine.visualOnly ? "en" : self.flamingoSettings.language,
                        mode: newEngine.visualOnly ? .vsr : (mode ?? self.flamingoSettings.mode)
                    )
                }
                self.aneWindowCache.reset()
                MLX.Memory.clearCache()
                self.setState(.idle)
                completion(.success((newEngine, loadSec)))
            } catch {
                self.setState(.idle)
                completion(.failure(error))
            }
        }
    }

    /// Toggles push-to-talk recording. Returns `true` if recording started, `false` otherwise.
    @discardableResult
    public func toggleRecording() -> Bool {
        stateLock.lock()
        switch _state {
        case .idle:
            let started = Date()
            let fenceNs = MonotonicClock.nowNs()
            _state = .recording(startedAt: started)
            recordingGeneration += 1
            let gen = recordingGeneration
            partialInFlight = false
            currentSource?.beginUtterance(atNs: fenceNs)
            recordingStartNs = fenceNs
            if !currentEngine.visualOnly { audioCapture.beginUtterance(atNs: fenceNs) }
            startStreamingTimerLocked(generation: gen)
            stateLock.unlock()
            onStateChange?(.recording(startedAt: started))
            return true

        case .recording:
            _state = .decoding
            recordingGeneration += 1
            cancelStreamingTimerLocked()
            let endFenceNs = MonotonicClock.nowNs()
            let audio = currentEngine.visualOnly ? nil : audioCapture.endUtterance(atNs: endFenceNs)
            let targetFrames = audio.map { VideoPreprocessor.expectedVideoFrameCount(audioSampleCount: $0.samples.count) }
                ?? Self.videoFrameCount(from: recordingStartNs, to: endFenceNs)
            let videoAligned = currentSource?.endUtterance(
                audioStartNs: audio?.startNs ?? recordingStartNs,
                audioEndNs: audio?.endNs ?? endFenceNs,
                targetFrameCount: targetFrames
            ) ?? (
                frames: [],
                sync: AVSyncDiagnostics(
                    startSkewMs: 0, rawFrameCount: 0, resampledFrameCount: 0, heldFrameCount: 0,
                    maxInterFrameGapMs: 0, poseOkRatio: 0, warp3DRatio: 0, blurOkRatio: 0
                )
            )
            let config = currentConfig
            let visualOnly = currentEngine.visualOnly
            stateLock.unlock()

            if visualOnly, videoAligned.frames.isEmpty {
                setState(.idle)
                onStatusMessage?(RecognitionError.noVideo.localizedDescription)
                return false
            }
            if (audio.map { $0.samples.count < Self.minimumAudioSamples } ?? (videoAligned.frames.count < 5)) {
                setState(.idle)
                onStatusMessage?("Recording too short (<0.2s) — ignored.")
                return false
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
                do {
                    let result = try Self.decode(
                        engine, audio: audio?.samples ?? [], video: videoAligned.frames,
                        language: config.language, mode: config.mode, beamSize: config.beamSize,
                        aneResCache: self.aneWindowCache
                    )
                    self.setState(.idle)
                    self.onUtteranceDiagnostics?(result, audio?.diagnostics, videoAligned.sync)
                    if let audio { self.onUtteranceResult?(result, audio.diagnostics.rmsDb) }
                    self.onDecodeResult?(result)
                } catch {
                    self.setState(.idle)
                    self.onStatusMessage?("Decode error: \(error)")
                }
            }
            return false

        case .decoding, .loading:
            stateLock.unlock()
            return false
        }
    }

    private func startStreamingTimerLocked(generation: Int) {
        cancelStreamingTimerLocked()
        let timer = DispatchSource.makeTimerSource(queue: DispatchQueue.global(qos: .utility))
        timer.schedule(deadline: .now() + Self.streamingIntervalSec, repeating: Self.streamingIntervalSec)
        timer.setEventHandler { [weak self] in
            self?.attemptStreamingDecode(generation: generation)
        }
        streamingTimer = timer
        timer.resume()
    }

    private func cancelStreamingTimerLocked() {
        streamingTimer?.cancel()
        streamingTimer = nil
    }

    private func stopStreamingTimer() {
        stateLock.withLock {
            cancelStreamingTimerLocked()
            recordingGeneration += 1
        }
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
        guard case .recording = _state,
              recordingGeneration == generation,
              !partialInFlight else {
            stateLock.unlock()
            return
        }
        let visualOnly = currentEngine.visualOnly
        let audioSnapshot = visualOnly ? [] : audioCapture.currentSamplesSnapshot()
        let bounds = visualOnly
            ? (startNs: recordingStartNs, endNs: MonotonicClock.nowNs())
            : audioCapture.currentUtteranceBoundsNs()
        let targetFrames = visualOnly
            ? Self.videoFrameCount(from: bounds.startNs, to: bounds.endNs)
            : VideoPreprocessor.expectedVideoFrameCount(audioSampleCount: audioSnapshot.count)
        guard visualOnly ? targetFrames >= 13 : audioSnapshot.count >= Self.minimumStreamingSamples else {
            stateLock.unlock()
            return
        }
        let videoSnapshot = currentSource?.currentRecordedFramesSnapshot(
            audioStartNs: bounds.startNs,
            audioEndNs: bounds.endNs,
            targetFrameCount: targetFrames
        ) ?? []
        let config = currentConfig
        partialInFlight = true
        stateLock.unlock()

        decodeQueue.async { [weak self] in
            guard let self else { return }
            defer { self.stateLock.withLock { self.partialInFlight = false } }
            // Cancel immediately when PTT stops so final utterance decode never stalls behind a partial.
            let shouldCancel: @Sendable () -> Bool = { [weak self] in
                !(self?.isRecording(generation: generation) ?? false)
            }
            guard let result = try? Self.decode(
                engine, audio: audioSnapshot, video: videoSnapshot,
                language: config.language, mode: config.mode, beamSize: 1,
                shouldCancel: shouldCancel, aneResCache: self.aneWindowCache
            ), self.isRecording(generation: generation) else { return }
            self.onPartialResult?(result)
        }
    }

    private func attachANEPrecomputer(to source: (any LiveVideoCaptureSource)?) {
        guard let recording = source as? RecordingCaptureSource else { return }
        recording.recorder.onFiveFrameWindow = { [weak self] fiveFrames in
            guard let self, let ane = engine.aneResEncoder else { return }
            self.aneWindowCache.enqueueLiveWindow(fiveFrames, encoder: ane)
        }
    }

    private static func decode(
        _ engine: LiveRecognizer,
        audio: [Float],
        video: [[Float]],
        language: String,
        mode: DecodeMode,
        beamSize: Int = 1,
        shouldCancel: (@Sendable () -> Bool)? = nil,
        aneResCache: LiveANEResEncoderCache? = nil
    ) throws -> DecodeResult {
        try engine.decode(
            audio: audio,
            video: video,
            options: DecodeOptions(
                language: language,
                mode: mode,
                beamSize: beamSize,
                shouldCancel: shouldCancel
            ),
            aneResCache: aneResCache
        )
    }

    private static func liveError(code: Int, _ message: String) -> NSError {
        NSError(
            domain: "MWhisperFlamingo.Live",
            code: code,
            userInfo: [NSLocalizedDescriptionKey: message]
        )
    }

    private var forwardFrame: @Sendable (LiveVideoFrame) -> Void {
        { [weak self] frame in self?.onVideoFrame?(frame) }
    }

    private func setState(_ newState: LiveSessionState) {
        stateLock.withLock { _state = newState }
        onStateChange?(newState)
    }
}
