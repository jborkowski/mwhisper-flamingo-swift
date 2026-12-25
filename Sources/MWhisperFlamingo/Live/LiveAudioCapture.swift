import AVFoundation
import Foundation

public enum LiveAudioCaptureError: Error, CustomStringConvertible {
    case permissionDenied
    case invalidInputFormat(String)

    public var description: String {
        switch self {
        case .permissionDenied:
            return "Microphone access denied. Enable it in System Settings > Privacy & Security > Microphone."
        case .invalidInputFormat(let detail):
            return "Invalid microphone input format: \(detail)"
        }
    }
}

/// Captures live microphone audio via `AVAudioEngine` and converts it cleanly to 16 kHz mono Float32.
public final class LiveAudioCapture {
    public static let maxDurationSec: Int = 30
    public static let maxSamples: Int = maxDurationSec * AudioPreprocessor.sampleRate

    private let engine = AVAudioEngine()
    private let lock = NSLock()
    private var resampler: AudioResampler?
    private var isRecording = false
    private var samples: [Float] = []
    private var tapInstalled = false
    private var isRunning = false

    public private(set) var inputDescription: String = ""
    public var onLevel: ((Float) -> Void)?

    public init() {}

    deinit {
        stop()
    }

    public static func ensurePermission() throws {
        let status = AVCaptureDevice.authorizationStatus(for: .audio)
        switch status {
        case .authorized:
            return
        case .notDetermined:
            let sem = DispatchSemaphore(value: 0)
            var granted = false
            AVCaptureDevice.requestAccess(for: .audio) { ok in
                granted = ok
                sem.signal()
            }
            sem.wait()
            if !granted {
                throw LiveAudioCaptureError.permissionDenied
            }
        case .denied, .restricted:
            throw LiveAudioCaptureError.permissionDenied
        @unknown default:
            throw LiveAudioCaptureError.permissionDenied
        }
    }

    public func start() throws {
        if isRunning { return }
        try Self.ensurePermission()

        let inputNode = engine.inputNode
        let inputFormat = inputNode.inputFormat(forBus: 0)
        guard inputFormat.sampleRate > 0, inputFormat.channelCount > 0 else {
            throw LiveAudioCaptureError.invalidInputFormat(
                "sampleRate=\(inputFormat.sampleRate) channels=\(inputFormat.channelCount)"
            )
        }

        let createdResampler = try AudioResampler(inputFormat: inputFormat)
        lock.lock()
        resampler = createdResampler
        lock.unlock()

        inputDescription = "\(Int(inputFormat.sampleRate)) Hz, \(inputFormat.channelCount) ch -> 16000 Hz mono"

        if tapInstalled {
            inputNode.removeTap(onBus: 0)
            tapInstalled = false
        }

        inputNode.installTap(onBus: 0, bufferSize: 1024, format: inputFormat) { [weak self] buffer, _ in
            self?.handleTapBuffer(buffer)
        }
        tapInstalled = true

        engine.prepare()
        try engine.start()
        isRunning = true
    }

    public func stop() {
        if tapInstalled {
            engine.inputNode.removeTap(onBus: 0)
            tapInstalled = false
        }
        if isRunning {
            engine.stop()
            isRunning = false
        }
        lock.lock()
        isRecording = false
        samples.removeAll(keepingCapacity: false)
        resampler = nil
        lock.unlock()
    }

    public func beginUtterance() {
        lock.lock()
        samples.removeAll(keepingCapacity: true)
        resampler?.reset()
        isRecording = true
        lock.unlock()
    }

    public func endUtterance() -> [Float] {
        lock.lock()
        isRecording = false
        let captured = samples
        samples.removeAll(keepingCapacity: true)
        lock.unlock()
        return captured
    }

    public func currentRecordedSampleCount() -> Int {
        lock.lock()
        let count = samples.count
        lock.unlock()
        return count
    }

    private func handleTapBuffer(_ buffer: AVAudioPCMBuffer) {
        let converted: [Float]
        let rms: Float
        let levelCallback: ((Float) -> Void)?

        lock.lock()
        guard let resampler else {
            lock.unlock()
            return
        }
        do {
            converted = try resampler.convert(buffer)
        } catch {
            lock.unlock()
            return
        }
        if isRecording && !converted.isEmpty {
            let remaining = Self.maxSamples - samples.count
            if remaining > 0 {
                if converted.count <= remaining {
                    samples.append(contentsOf: converted)
                } else {
                    samples.append(contentsOf: converted.prefix(remaining))
                }
            }
        }
        levelCallback = onLevel
        lock.unlock()

        if let levelCallback, !converted.isEmpty {
            var sumSq = 0.0
            for s in converted {
                let d = Double(s)
                sumSq += d * d
            }
            rms = Float((sumSq / Double(converted.count)).squareRoot())
            // Scale gentle speech RMS (~0.02-0.25) smoothly into [0, 1].
            levelCallback(min(1.0, rms * 4.5))
        }
    }
}
