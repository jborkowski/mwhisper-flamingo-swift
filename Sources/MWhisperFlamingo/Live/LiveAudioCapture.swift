import Accelerate
import AVFoundation

public struct AudioInputDevice: Sendable, Equatable, Identifiable {
    public let id: String
    public let name: String
    public let channels: Int
    public let isDefault: Bool
}

public enum LiveAudioCaptureError: Error, CustomStringConvertible {
    case permissionDenied
    case invalidInputFormat(String)
    case deviceSwitchFailed(String)

    public var description: String {
        switch self {
        case .permissionDenied:
            "Microphone access denied. Enable it in System Settings > Privacy & Security > Microphone."
        case let .invalidInputFormat(detail):
            "Invalid microphone input format: \(detail)"
        case let .deviceSwitchFailed(detail):
            "Could not switch audio input device: \(detail)"
        }
    }
}

public struct CapturedAudioUtterance: Sendable {
    public let samples: [Float]
    public let startNs: UInt64
    public let endNs: UInt64
    public let diagnostics: AudioDiagnostics
}

public final class LiveAudioCapture: NSObject, AVCaptureAudioDataOutputSampleBufferDelegate {
    public static let maxDurationSec = 30
    public static let maxSamples = maxDurationSec * AudioPreprocessor.sampleRate

    static var outputSettings: [String: Any] {
        [
            AVFormatIDKey: kAudioFormatLinearPCM,
            AVSampleRateKey: AudioPreprocessor.sampleRate,
            AVNumberOfChannelsKey: 1,
            AVLinearPCMBitDepthKey: 32,
            AVLinearPCMIsFloatKey: true,
            AVLinearPCMIsBigEndianKey: false
        ]
    }

    private let session = AVCaptureSession()
    private let queue = DispatchQueue(label: "mwhisper.live.audio", qos: .userInitiated)
    private let lock = NSLock()
    private var isRecording = false
    private var samples: [Float] = []
    private var startNs: UInt64 = 0
    private var endNs: UInt64 = 0
    public private(set) var selectedDeviceID = ""
    public private(set) var selectedDeviceName = ""
    public var inputDescription: String { "\(selectedDeviceName) (16000 Hz mono)" }
    @LockedCallback public var onAudioStats: (@Sendable (_ level: Float, _ rmsDb: Float) -> Void)?

    deinit { stop() }

    public static func listInputDevices() -> [AudioInputDevice] {
        let defaultID = AVCaptureDevice.default(for: .audio)?.uniqueID
        let devices = AVCaptureDevice.DiscoverySession(
            deviceTypes: [.microphone, .external], mediaType: .audio, position: .unspecified
        ).devices
        return devices.map { device in
            let format = device.activeFormat.formatDescription
            return AudioInputDevice(
                id: device.uniqueID, name: device.localizedName,
                channels: Int(format.audioStreamBasicDescription?.mChannelsPerFrame ?? 1),
                isDefault: device.uniqueID == defaultID
            )
        }
    }

    static func preferredDevice(in devices: [AudioInputDevice], selectedID: String) -> AudioInputDevice? {
        if let selected = devices.first(where: { $0.id == selectedID }) { return selected }
        let active = devices.filter { !$0.name.localizedCaseInsensitiveContains("inactive") }
        return active.first(where: \.isDefault) ?? active.first ?? devices.first
    }

    public func start() async throws {
        if session.isRunning { return }
        guard await AVCaptureDevice.requestAccess(for: .audio) else { throw LiveAudioCaptureError.permissionDenied }
        guard let device = Self.preferredDevice(in: Self.listInputDevices(), selectedID: selectedDeviceID) else {
            throw LiveAudioCaptureError.invalidInputFormat("No microphone found")
        }
        try selectInputDevice(id: device.id)
        session.startRunning()
        guard session.isRunning else { throw LiveAudioCaptureError.deviceSwitchFailed(device.name) }
    }

    public func selectInputDevice(id: String) throws {
        guard let device = AVCaptureDevice(uniqueID: id) else {
            throw LiveAudioCaptureError.deviceSwitchFailed("Microphone disconnected")
        }
        let input = try AVCaptureDeviceInput(device: device)
        session.beginConfiguration()
        defer { session.commitConfiguration() }
        let previous = session.inputs.first
        if let previous { session.removeInput(previous) }
        guard session.canAddInput(input) else {
            if let previous { session.addInput(previous) }
            throw LiveAudioCaptureError.deviceSwitchFailed(device.localizedName)
        }
        session.addInput(input)
        if session.outputs.isEmpty {
            let output = AVCaptureAudioDataOutput()
            output.audioSettings = Self.outputSettings
            guard session.canAddOutput(output) else {
                session.removeInput(input)
                throw LiveAudioCaptureError.invalidInputFormat(device.localizedName)
            }
            output.setSampleBufferDelegate(self, queue: queue)
            session.addOutput(output)
        }
        selectedDeviceID = id
        selectedDeviceName = device.localizedName
    }

    public func stop() {
        if session.isRunning { session.stopRunning() }
        lock.withLock {
            isRecording = false
            samples.removeAll()
        }
    }

    public func beginUtterance(atNs fence: UInt64 = MonotonicClock.nowNs()) {
        lock.withLock {
            samples.removeAll(keepingCapacity: true)
            startNs = fence
            endNs = fence
            isRecording = true
        }
    }

    public func endUtterance(atNs fence: UInt64) -> CapturedAudioUtterance {
        let (captured, start, end) = lock.withLock {
            isRecording = false
            defer { samples = [] }
            return (samples, startNs, samples.isEmpty ? max(startNs, fence) : endNs)
        }
        return AudioConditioner.conditionLiveUtterance(samples: captured, startNs: start, endNs: end)
    }

    func snapshot() -> (samples: [Float], startNs: UInt64, endNs: UInt64) {
        lock.withLock { (samples, startNs, endNs) }
    }

    public func captureOutput(
        _: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer, from _: AVCaptureConnection
    ) {
        receive(sampleBuffer)
    }

    func receive(_ sampleBuffer: CMSampleBuffer) {
        guard onAudioStats != nil || lock.withLock({ isRecording && samples.count < Self.maxSamples }),
              let values = Self.monoSamples(sampleBuffer) else { return }
        var time = sampleBuffer.presentationTimeStamp
        if let clock = session.synchronizationClock {
            time = CMSyncConvertTime(time, from: clock, to: CMClockGetHostTimeClock())
        }
        receive(values, at: MonotonicClock.cmTimeToUptimeNs(time))
    }

    static func monoSamples(_ sampleBuffer: CMSampleBuffer) -> [Float]? {
        guard let format = sampleBuffer.formatDescription?.audioStreamBasicDescription,
              format.mSampleRate == Double(AudioPreprocessor.sampleRate), format.mChannelsPerFrame == 1,
              format.mFormatFlags & kAudioFormatFlagIsFloat != 0,
              let buffer = sampleBuffer.dataBuffer, sampleBuffer.numSamples > 0,
              buffer.dataLength == sampleBuffer.numSamples * MemoryLayout<Float>.size else { return nil }
        var values = [Float](repeating: 0, count: sampleBuffer.numSamples)
        let status = CMBlockBufferCopyDataBytes(
            buffer,
            atOffset: 0,
            dataLength: buffer.dataLength,
            destination: &values
        )
        return status == noErr ? values : nil
    }

    func receive(_ values: [Float], at timestamp: UInt64) {
        lock.withLock {
            guard isRecording, samples.count < Self.maxSamples else { return }
            if samples.isEmpty { startNs = timestamp }
            let chunk = values.prefix(Self.maxSamples - samples.count)
            samples.append(contentsOf: chunk)
            endNs = timestamp + UInt64(chunk.count) * 1_000_000_000 / UInt64(AudioPreprocessor.sampleRate)
        }
        guard let onAudioStats else { return }
        let rms = vDSP.rootMeanSquare(values)
        onAudioStats(min(1, rms * 4.5), AudioConditioner.toDb(rms))
    }
}
