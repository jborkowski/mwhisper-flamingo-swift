import Foundation

public enum LiveSessionState: Sendable, Equatable {
    case idle
    case recording(startedAt: Date)
    case decoding
}

public struct LiveSessionConfig: Sendable {
    public let weightsURL: URL
    public let language: String
    public let mode: DecodeMode
    public let cameraQuery: String?
    public let includePreviewImage: Bool

    public init(
        weightsURL: URL,
        language: String = "en",
        mode: DecodeMode = .avsr,
        cameraQuery: String? = nil,
        includePreviewImage: Bool = true
    ) {
        self.weightsURL = weightsURL
        self.language = language
        self.mode = mode
        self.cameraQuery = cameraQuery
        self.includePreviewImage = includePreviewImage
    }
}

/// Coordinates live camera/mic capture with a persistently loaded `MWhisperFlamingoEngine`.
public final class LiveSessionController {
    public static let minimumAudioSamples: Int = 3_200 // 0.2 s at 16 kHz

    public let config: LiveSessionConfig
    public let engine: MWhisperFlamingoEngine
    public let audioCapture: LiveAudioCapture
    public let cameraCapture: LiveCameraCapture?

    private let stateLock = NSLock()
    private let decodeQueue = DispatchQueue(label: "mwhisper.live.decode", qos: .userInitiated)
    private var _state: LiveSessionState = .idle

    public var onStateChange: ((LiveSessionState) -> Void)?
    public var onVideoFrame: ((LiveVideoFrame) -> Void)?
    public var onAudioLevel: ((Float) -> Void)?
    public var onDecodeResult: ((DecodeResult) -> Void)?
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
            self.cameraCapture = try LiveCameraCapture(
                cameraQuery: config.cameraQuery,
                includePreviewImage: config.includePreviewImage
            )
        } else {
            self.cameraCapture = nil
        }

        self.audioCapture.onLevel = { [weak self] level in
            self?.onAudioLevel?(level)
        }
        self.cameraCapture?.onFrame = { [weak self] frame in
            self?.onVideoFrame?(frame)
        }
    }

    public func startCapture() throws {
        try audioCapture.start()
        do {
            try cameraCapture?.start()
        } catch {
            audioCapture.stop()
            throw error
        }
    }

    public func stopCapture() {
        cameraCapture?.stop()
        audioCapture.stop()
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
            cameraCapture?.beginUtterance()
            audioCapture.beginUtterance()
            stateLock.unlock()
            onStateChange?(.recording(startedAt: started))
            return true

        case .recording:
            _state = .decoding
            let videoFrames = cameraCapture?.endUtterance() ?? []
            let audioSamples = audioCapture.endUtterance()
            stateLock.unlock()

            if audioSamples.count < Self.minimumAudioSamples {
                setState(.idle)
                onStatusMessage?("Recording too short (<0.2s) — ignored.")
                return false
            }

            onStateChange?(.decoding)
            let language = config.language
            let mode = config.mode
            decodeQueue.async { [weak self] in
                guard let self else { return }
                do {
                    let result = try self.engine.decode(
                        audioSamples16k: audioSamples,
                        normalizedVideoFrames88x88: mode == .avsr ? videoFrames : nil,
                        options: DecodeOptions(language: language, mode: mode)
                    )
                    self.setState(.idle)
                    self.onDecodeResult?(result)
                } catch {
                    self.setState(.idle)
                    self.onStatusMessage?("Decode error: \(error)")
                }
            }
            return false

        case .decoding:
            stateLock.unlock()
            return false
        }
    }

    private func setState(_ newState: LiveSessionState) {
        stateLock.lock()
        _state = newState
        stateLock.unlock()
        onStateChange?(newState)
    }
}
