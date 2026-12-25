import Foundation
import MLX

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
    public let d435PipePath: String?
    public let modelsDir: URL?
    public let includePreviewImage: Bool

    public init(
        weightsURL: URL,
        language: String = "en",
        mode: DecodeMode = .avsr,
        cameraQuery: String? = nil,
        d435PipePath: String? = nil,
        modelsDir: URL? = nil,
        includePreviewImage: Bool = true
    ) {
        self.weightsURL = weightsURL
        self.language = language
        self.mode = mode
        self.cameraQuery = cameraQuery
        self.d435PipePath = d435PipePath
        self.modelsDir = modelsDir
        self.includePreviewImage = includePreviewImage
    }
}

/// Coordinates live camera/mic capture with a persistently loaded `MWhisperFlamingoEngine`,
/// including single-flight live streaming partial decodes while recording.
public final class LiveSessionController {
    public static let minimumAudioSamples: Int = 3_200 // 0.2 s at 16 kHz
    public static let minimumStreamingSamples: Int = 8_000 // 0.5 s at 16 kHz
    public static let streamingIntervalSec: Double = 0.8

    public private(set) var config: LiveSessionConfig
    public private(set) var engine: MWhisperFlamingoEngine
    public let audioCapture: LiveAudioCapture
    public private(set) var videoSource: (any LiveVideoCaptureSource)?
    private var persistentD435Source: LiveD435Capture?
    public var cameraCapture: LiveCameraCapture? { videoSource as? LiveCameraCapture }

    public var selectedCameraID: String? {
        stateLock.lock()
        let id = videoSource?.selectedCameraID
        stateLock.unlock()
        return id
    }

    public var selectedCameraName: String? {
        stateLock.lock()
        let name = videoSource?.selectedCameraName
        stateLock.unlock()
        return name
    }

    private let stateLock = NSLock()
    private let decodeQueue = DispatchQueue(label: "mwhisper.live.decode", qos: .userInitiated)
    private var _state: LiveSessionState = .idle
    private var recordingGeneration: Int = 0
    private var partialInFlight: Bool = false
    private var streamingTimer: DispatchSourceTimer?

    public var onStateChange: ((LiveSessionState) -> Void)?
    public var onVideoFrame: ((LiveVideoFrame) -> Void)?
    public var onAudioLevel: ((Float) -> Void)?
    public var onAudioStats: ((_ level: Float, _ rmsDb: Float) -> Void)?
    public var onPartialResult: ((DecodeResult) -> Void)?
    public var onDecodeResult: ((DecodeResult) -> Void)?
    public var onUtteranceResult: ((_ result: DecodeResult, _ audioRmsDb: Float) -> Void)?
    public var onStatusMessage: ((String) -> Void)?

    public var state: LiveSessionState {
        stateLock.lock()
        let current = _state
        stateLock.unlock()
        return current
    }

    public init(engine: MWhisperFlamingoEngine, config: LiveSessionConfig) throws {
        self.engine = engine
        self.config = config
        self.audioCapture = LiveAudioCapture()
        if config.mode == .avsr || config.includePreviewImage {
            if let pipePath = config.d435PipePath?.trimmingCharacters(in: .whitespacesAndNewlines), !pipePath.isEmpty {
                let d435 = try LiveD435Capture(fifoPath: pipePath, includePreviewImage: config.includePreviewImage)
                self.persistentD435Source = d435
                self.videoSource = d435
            } else {
                let trimmedQuery = config.cameraQuery?.trimmingCharacters(in: .whitespacesAndNewlines)
                let loweredQuery = trimmedQuery?.lowercased() ?? ""
                let wantsD435 = loweredQuery.contains("d435") || loweredQuery.contains("realsense")
                let tryD435 = (trimmedQuery == nil || trimmedQuery!.isEmpty) || wantsD435

                if tryD435 {
                    do {
                        self.videoSource = try LiveD435Capture(includePreviewImage: config.includePreviewImage)
                    } catch {
                        if wantsD435 {
                            throw error
                        }
                        fputs("D435i unavailable (\(error)); falling back to system camera.\n", stderr)
                        fflush(stderr)
                        self.videoSource = try LiveCameraCapture(
                            cameraQuery: config.cameraQuery,
                            includePreviewImage: config.includePreviewImage
                        )
                    }
                } else {
                    self.videoSource = try LiveCameraCapture(
                        cameraQuery: config.cameraQuery,
                        includePreviewImage: config.includePreviewImage
                    )
                }
            }
        } else {
            self.videoSource = nil
        }

        self.audioCapture.onLevel = { [weak self] level in
            self?.onAudioLevel?(level)
        }
        self.audioCapture.onAudioStats = { [weak self] level, rmsDb in
            self?.onAudioStats?(level, rmsDb)
        }
        self.videoSource?.onFrame = { [weak self] frame in
            self?.onVideoFrame?(frame)
        }
    }

    public func startCapture() throws {
        try audioCapture.start()
        do {
            try videoSource?.start()
        } catch {
            audioCapture.stop()
            throw error
        }
    }

    public func stopCapture() {
        stopStreamingTimer()
        stateLock.lock()
        let current = videoSource
        let parked = persistentD435Source
        stateLock.unlock()
        current?.stop()
        if let parked, parked !== current {
            parked.stop()
        }
        audioCapture.stop()
    }

    public func listVideoDevices() -> [VideoInputDevice] {
        stateLock.lock()
        let parkedD435 = persistentD435Source
        let currentSource = videoSource
        stateLock.unlock()

        var devices: [VideoInputDevice] = []
        if parkedD435?.isStreamAlive == true
            || (currentSource is LiveD435Capture)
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
        completion: @escaping (Result<String, Error>) -> Void
    ) {
        stateLock.lock()
        guard _state == .idle else {
            stateLock.unlock()
            let err = NSError(
                domain: "MWhisperFlamingo.Live",
                code: 2,
                userInfo: [NSLocalizedDescriptionKey: "Stop recording before switching cameras."]
            )
            completion(.failure(err))
            return
        }
        if videoSource?.selectedCameraID == device.id {
            let activeName = videoSource?.selectedCameraName ?? device.name
            stateLock.unlock()
            completion(.success(activeName))
            return
        }
        _state = .loading(device.name)
        recordingGeneration += 1
        let previousSource = videoSource
        let parkedD435 = persistentD435Source
        let includePreview = config.includePreviewImage
        stateLock.unlock()
        onStateChange?(.loading(device.name))

        decodeQueue.async { [weak self] in
            guard let self else { return }
            previousSource?.onFrame = nil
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
                        d435.onFrame = { [weak self] frame in
                            self?.onVideoFrame?(frame)
                        }
                        d435.setPaused(false)
                        newSource = d435
                    } else {
                        let d435 = try LiveD435Capture(includePreviewImage: includePreview)
                        d435.onFrame = { [weak self] frame in
                            self?.onVideoFrame?(frame)
                        }
                        try d435.start()
                        newSource = d435
                    }
                case .avCamera(let uniqueID):
                    let cam = try LiveCameraCapture(cameraQuery: uniqueID, includePreviewImage: includePreview)
                    cam.onFrame = { [weak self] frame in
                        self?.onVideoFrame?(frame)
                    }
                    try cam.start()
                    newSource = cam
                }
                self.stateLock.lock()
                self.videoSource = newSource
                self.stateLock.unlock()
                self.setState(.idle)
                completion(.success(newSource.selectedCameraName))
            } catch {
                if let prev = previousSource {
                    prev.onFrame = { [weak self] frame in
                        self?.onVideoFrame?(frame)
                    }
                    if let parkedD435, prev === parkedD435, parkedD435.isStreamAlive {
                        parkedD435.setPaused(false)
                    } else {
                        try? prev.start()
                    }
                }
                self.stateLock.lock()
                self.videoSource = previousSource
                self.stateLock.unlock()
                self.setState(.idle)
                completion(.failure(error))
            }
        }
    }

    public func setLanguage(_ language: String) {
        let trimmed = language.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard !trimmed.isEmpty else { return }
        stateLock.lock()
        let c = config
        config = LiveSessionConfig(
            weightsURL: c.weightsURL,
            language: trimmed,
            mode: c.mode,
            cameraQuery: c.cameraQuery,
            d435PipePath: c.d435PipePath,
            modelsDir: c.modelsDir,
            includePreviewImage: c.includePreviewImage
        )
        stateLock.unlock()
    }

    public func setMode(_ mode: DecodeMode) {
        stateLock.lock()
        let c = config
        config = LiveSessionConfig(
            weightsURL: c.weightsURL,
            language: c.language,
            mode: mode,
            cameraQuery: c.cameraQuery,
            d435PipePath: c.d435PipePath,
            modelsDir: c.modelsDir,
            includePreviewImage: c.includePreviewImage
        )
        stateLock.unlock()
    }

    public func setModelsDir(_ dir: URL?) {
        stateLock.lock()
        let c = config
        config = LiveSessionConfig(
            weightsURL: c.weightsURL,
            language: c.language,
            mode: c.mode,
            cameraQuery: c.cameraQuery,
            d435PipePath: c.d435PipePath,
            modelsDir: dir?.standardizedFileURL,
            includePreviewImage: c.includePreviewImage
        )
        stateLock.unlock()
    }

    public func switchModel(
        weightsURL: URL,
        completion: @escaping (Result<(engine: MWhisperFlamingoEngine, loadSec: Double), Error>) -> Void
    ) {
        stateLock.lock()
        guard _state == .idle else {
            stateLock.unlock()
            let err = NSError(
                domain: "MWhisperFlamingo.Live",
                code: 1,
                userInfo: [NSLocalizedDescriptionKey: "Stop recording before switching models."]
            )
            completion(.failure(err))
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
                let newEngine = try MWhisperFlamingoEngine(weightsURL: weightsURL)
                let loadSec = CFAbsoluteTimeGetCurrent() - t0
                self.stateLock.lock()
                self.engine = newEngine
                let c = self.config
                self.config = LiveSessionConfig(
                    weightsURL: weightsURL,
                    language: c.language,
                    mode: c.mode,
                    cameraQuery: c.cameraQuery,
                    d435PipePath: c.d435PipePath,
                    modelsDir: c.modelsDir,
                    includePreviewImage: c.includePreviewImage
                )
                self.stateLock.unlock()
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
        let current = _state
        switch current {
        case .idle:
            let started = Date()
            _state = .recording(startedAt: started)
            recordingGeneration += 1
            let gen = recordingGeneration
            partialInFlight = false
            videoSource?.beginUtterance()
            audioCapture.beginUtterance()
            startStreamingTimerLocked(generation: gen)
            stateLock.unlock()
            onStateChange?(.recording(startedAt: started))
            return true

        case .recording:
            _state = .decoding
            recordingGeneration += 1
            cancelStreamingTimerLocked()
            let videoFrames = videoSource?.endUtterance() ?? []
            let audioSamples = audioCapture.endUtterance()
            let language = config.language
            let mode = config.mode
            let activeEngine = engine
            stateLock.unlock()

            if audioSamples.count < Self.minimumAudioSamples {
                setState(.idle)
                onStatusMessage?("Recording too short (<0.2s) — ignored.")
                return false
            }

            let (peak, rmsDb) = Self.measureAudioLevels(audioSamples)
            if peak < 0.002 {
                onStatusMessage?(String(
                    format: "Warning: recorded audio is nearly silent (%.0f dB) — check microphone selection.",
                    rmsDb
                ))
            }

            onStateChange?(.decoding)
            decodeQueue.async { [weak self] in
                guard let self else { return }
                do {
                    let result = try activeEngine.decode(
                        audioSamples16k: audioSamples,
                        normalizedVideoFrames88x88: mode == .avsr ? videoFrames : nil,
                        options: DecodeOptions(language: language, mode: mode)
                    )
                    self.setState(.idle)
                    self.onUtteranceResult?(result, rmsDb)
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
        stateLock.lock()
        cancelStreamingTimerLocked()
        recordingGeneration += 1
        stateLock.unlock()
    }

    private func attemptStreamingDecode(generation: Int) {
        stateLock.lock()
        guard case .recording = _state,
              recordingGeneration == generation,
              !partialInFlight else {
            stateLock.unlock()
            return
        }
        let audioSnapshot = audioCapture.currentSamplesSnapshot()
        guard audioSnapshot.count >= Self.minimumStreamingSamples else {
            stateLock.unlock()
            return
        }
        let videoSnapshot = videoSource?.currentRecordedFramesSnapshot() ?? []
        let language = config.language
        let mode = config.mode
        let activeEngine = engine
        partialInFlight = true
        stateLock.unlock()

        decodeQueue.async { [weak self] in
            guard let self else { return }
            defer {
                self.stateLock.lock()
                self.partialInFlight = false
                self.stateLock.unlock()
            }
            do {
                let result = try activeEngine.decode(
                    audioSamples16k: audioSnapshot,
                    normalizedVideoFrames88x88: mode == .avsr ? videoSnapshot : nil,
                    options: DecodeOptions(language: language, mode: mode)
                )
                self.stateLock.lock()
                let stillActive: Bool
                if case .recording = self._state, self.recordingGeneration == generation {
                    stillActive = true
                } else {
                    stillActive = false
                }
                self.stateLock.unlock()
                if stillActive {
                    self.onPartialResult?(result)
                }
            } catch {
                // Keep recording; final decode will report any fatal error.
            }
        }
    }

    private static func measureAudioLevels(_ samples: [Float]) -> (peak: Float, rmsDb: Float) {
        guard !samples.isEmpty else { return (0, -96.0) }
        var peak: Float = 0
        var sumSq = 0.0
        for s in samples {
            let a = abs(s)
            if a > peak { peak = a }
            let d = Double(s)
            sumSq += d * d
        }
        let rms = Float((sumSq / Double(samples.count)).squareRoot())
        let rmsDb: Float = rms > 1e-6 ? 20.0 * log10f(rms) : -96.0
        return (peak, rmsDb)
    }

    private func setState(_ newState: LiveSessionState) {
        stateLock.lock()
        _state = newState
        stateLock.unlock()
        onStateChange?(newState)
    }
}
