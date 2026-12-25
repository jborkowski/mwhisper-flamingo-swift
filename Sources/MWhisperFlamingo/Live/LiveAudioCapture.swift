import AudioToolbox
import AVFoundation
import CoreAudio
import Foundation

public struct AudioInputDevice: Sendable, Equatable {
    public let id: AudioDeviceID
    public let name: String
    public let channels: Int
    public let isDefault: Bool

    public init(id: AudioDeviceID, name: String, channels: Int, isDefault: Bool) {
        self.id = id
        self.name = name
        self.channels = channels
        self.isDefault = isDefault
    }
}

public enum LiveAudioCaptureError: Error, CustomStringConvertible {
    case permissionDenied
    case invalidInputFormat(String)
    case deviceSwitchFailed(String)

    public var description: String {
        switch self {
        case .permissionDenied:
            return "Microphone access denied. Enable it in System Settings > Privacy & Security > Microphone."
        case .invalidInputFormat(let detail):
            return "Invalid microphone input format: \(detail)"
        case .deviceSwitchFailed(let detail):
            return "Could not switch audio input device: \(detail)"
        }
    }
}

public struct CapturedAudioUtterance: Sendable {
    public let samples: [Float]
    public let startNs: UInt64
    public let endNs: UInt64
    public let diagnostics: AudioDiagnostics

    public init(samples: [Float], startNs: UInt64, endNs: UInt64, diagnostics: AudioDiagnostics) {
        self.samples = samples
        self.startNs = startNs
        self.endNs = endNs
        self.diagnostics = diagnostics
    }
}

/// Captures live microphone audio via `AVAudioEngine` and converts it cleanly to 16 kHz mono Float32.
public final class LiveAudioCapture {
    public static let maxDurationSec: Int = 30
    public static let maxSamples: Int = maxDurationSec * AudioPreprocessor.sampleRate

    private var engine = AVAudioEngine()
    private let lock = NSLock()
    private var resampler: AudioResampler?
    private var isRecording = false
    private var samples: [Float] = []
    private var utteranceStartNs: UInt64 = 0
    private var firstBufferStartNs: UInt64?
    private var lastBufferEndNs: UInt64 = 0
    private var tapInstalled = false
    private var isRunning = false
    private var explicitDeviceID: AudioDeviceID?

    public private(set) var selectedDeviceID: AudioDeviceID = 0
    public private(set) var selectedDeviceName: String = ""
    public private(set) var inputDescription: String = ""
    @LockedCallback public var onLevel: (@Sendable (Float) -> Void)?
    @LockedCallback public var onAudioStats: (@Sendable (_ level: Float, _ rmsDb: Float) -> Void)?

    public init() {}

    deinit {
        stop()
    }

    public static func ensurePermission() throws {
        guard isCaptureAccessGranted(for: .audio) else {
            throw LiveAudioCaptureError.permissionDenied
        }
    }

    public static func listInputDevices() -> [AudioInputDevice] {
        var defaultID: AudioDeviceID = 0
        var defaultSize = UInt32(MemoryLayout<AudioDeviceID>.size)
        var defaultAddr = AudioObjectPropertyAddress(
            mSelector: kAudioHardwarePropertyDefaultInputDevice,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        _ = AudioObjectGetPropertyData(
            AudioObjectID(kAudioObjectSystemObject),
            &defaultAddr,
            0,
            nil,
            &defaultSize,
            &defaultID
        )

        var devsAddr = AudioObjectPropertyAddress(
            mSelector: kAudioHardwarePropertyDevices,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        var devsSize: UInt32 = 0
        guard AudioObjectGetPropertyDataSize(
            AudioObjectID(kAudioObjectSystemObject),
            &devsAddr,
            0,
            nil,
            &devsSize
        ) == noErr, devsSize > 0 else {
            return []
        }

        let devCount = Int(devsSize) / MemoryLayout<AudioDeviceID>.size
        var deviceIDs = [AudioDeviceID](repeating: 0, count: devCount)
        guard AudioObjectGetPropertyData(
            AudioObjectID(kAudioObjectSystemObject),
            &devsAddr,
            0,
            nil,
            &devsSize,
            &deviceIDs
        ) == noErr else {
            return []
        }

        var results: [AudioInputDevice] = []
        for id in deviceIDs {
            var streamAddr = AudioObjectPropertyAddress(
                mSelector: kAudioDevicePropertyStreamConfiguration,
                mScope: kAudioDevicePropertyScopeInput,
                mElement: kAudioObjectPropertyElementMain
            )
            var streamSize: UInt32 = 0
            guard AudioObjectGetPropertyDataSize(id, &streamAddr, 0, nil, &streamSize) == noErr,
                  streamSize > 0 else {
                continue
            }
            let bufListRaw = UnsafeMutableRawPointer.allocate(
                byteCount: Int(streamSize),
                alignment: MemoryLayout<AudioBufferList>.alignment
            )
            defer { bufListRaw.deallocate() }
            guard AudioObjectGetPropertyData(id, &streamAddr, 0, nil, &streamSize, bufListRaw) == noErr else {
                continue
            }
            let bufList = UnsafeMutableAudioBufferListPointer(bufListRaw.assumingMemoryBound(to: AudioBufferList.self))
            let channels = bufList.reduce(0) { $0 + Int($1.mNumberChannels) }
            guard channels > 0 else { continue }

            var nameAddr = AudioObjectPropertyAddress(
                mSelector: kAudioObjectPropertyName,
                mScope: kAudioObjectPropertyScopeGlobal,
                mElement: kAudioObjectPropertyElementMain
            )
            var cfName: Unmanaged<CFString>?
            var nameSize = UInt32(MemoryLayout<Unmanaged<CFString>?>.size)
            let name: String
            if AudioObjectGetPropertyData(id, &nameAddr, 0, nil, &nameSize, &cfName) == noErr,
               let unwrapped = cfName?.takeRetainedValue() {
                name = unwrapped as String
            } else {
                name = "Input Device \(id)"
            }

            results.append(AudioInputDevice(
                id: id,
                name: name,
                channels: channels,
                isDefault: id == defaultID
            ))
        }
        return results
    }

    private func pickPreferredDevice() -> AudioInputDevice? {
        let devices = Self.listInputDevices()
        guard !devices.isEmpty else { return nil }

        if let explicitID = explicitDeviceID,
           let match = devices.first(where: { $0.id == explicitID }) {
            return match
        }

        let defaultDev = devices.first(where: \.isDefault) ?? devices[0]
        func isInactive(_ device: AudioInputDevice) -> Bool {
            device.name.lowercased().contains("inactive")
        }
        if isInactive(defaultDev), let activeAlt = devices.first(where: { !isInactive($0) }) {
            fputs("Audio: skipping inactive default input '\(defaultDev.name)' -> using '\(activeAlt.name)'\n", stderr)
            return activeAlt
        }
        return defaultDev
    }

    public func start() throws {
        if isRunning { return }
        try Self.ensurePermission()

        let inputNode = engine.inputNode
        if let chosen = pickPreferredDevice() {
            var devID = chosen.id
            if let audioUnit = inputNode.audioUnit {
                let status = AudioUnitSetProperty(
                    audioUnit,
                    kAudioOutputUnitProperty_CurrentDevice,
                    kAudioUnitScope_Global,
                    0,
                    &devID,
                    UInt32(MemoryLayout<AudioDeviceID>.size)
                )
                if status != noErr {
                    fputs("Audio: warning setting input device '\(chosen.name)' failed (OSStatus \(status))\n", stderr)
                }
            }
            selectedDeviceID = chosen.id
            selectedDeviceName = chosen.name
        } else {
            selectedDeviceID = 0
            selectedDeviceName = "Default Microphone"
        }

        let inputFormat = inputNode.inputFormat(forBus: 0)
        guard inputFormat.sampleRate > 0, inputFormat.channelCount > 0 else {
            throw LiveAudioCaptureError.invalidInputFormat(
                "\(selectedDeviceName): sampleRate=\(inputFormat.sampleRate) channels=\(inputFormat.channelCount)"
            )
        }

        let createdResampler = try AudioResampler(inputFormat: inputFormat)
        lock.lock()
        resampler = createdResampler
        lock.unlock()

        inputDescription = "\(selectedDeviceName) (\(Int(inputFormat.sampleRate)) Hz, \(inputFormat.channelCount) ch -> 16000 Hz mono)"

        if tapInstalled {
            inputNode.removeTap(onBus: 0)
            tapInstalled = false
        }

        inputNode.installTap(onBus: 0, bufferSize: 1024, format: inputFormat) { [weak self] buffer, when in
            self?.handleTapBuffer(buffer, when: when)
        }
        tapInstalled = true

        engine.prepare()
        try engine.start()
        isRunning = true
    }

    public func selectInputDevice(id: AudioDeviceID) throws {
        let wasRunning = isRunning
        let prevExplicit = explicitDeviceID
        stop()
        engine = AVAudioEngine()
        explicitDeviceID = id
        if wasRunning {
            do {
                try start()
            } catch {
                explicitDeviceID = prevExplicit
                engine = AVAudioEngine()
                try? start()
                throw LiveAudioCaptureError.deviceSwitchFailed("\(error)")
            }
        }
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

    public func beginUtterance(atNs fenceNs: UInt64 = MonotonicClock.nowNs()) {
        lock.lock()
        samples.removeAll(keepingCapacity: true)
        resampler?.reset()
        utteranceStartNs = fenceNs
        firstBufferStartNs = nil
        lastBufferEndNs = fenceNs
        isRecording = true
        lock.unlock()
    }

    public func endUtterance(atNs fenceNs: UInt64) -> CapturedAudioUtterance {
        lock.lock()
        isRecording = false
        let flushed = resampler?.flush() ?? []
        var captured = samples
        if !flushed.isEmpty {
            captured.append(contentsOf: flushed.prefix(max(0, Self.maxSamples - captured.count)))
        }
        let startNs = firstBufferStartNs ?? utteranceStartNs
        let endNs = max(startNs, lastBufferEndNs > 0 ? lastBufferEndNs : fenceNs)
        samples.removeAll(keepingCapacity: true)
        firstBufferStartNs = nil
        lastBufferEndNs = 0
        lock.unlock()

        let conditioned = AudioConditioner.conditionLiveUtterance(
            samples: captured,
            startNs: startNs,
            endNs: endNs
        )
        return CapturedAudioUtterance(
            samples: conditioned.samples,
            startNs: conditioned.startNs,
            endNs: conditioned.endNs,
            diagnostics: conditioned.diagnostics
        )
    }

    public func endUtterance() -> [Float] {
        endUtterance(atNs: MonotonicClock.nowNs()).samples
    }

    public func currentSamplesSnapshot() -> [Float] {
        lock.lock()
        defer { lock.unlock() }
        return samples
    }

    public func currentUtteranceBoundsNs() -> (startNs: UInt64, endNs: UInt64) {
        lock.lock()
        defer { lock.unlock() }
        let start = firstBufferStartNs ?? utteranceStartNs
        let end = max(start, lastBufferEndNs > 0 ? lastBufferEndNs : MonotonicClock.nowNs())
        return (start, end)
    }

    public func currentRecordedSampleCount() -> Int {
        lock.lock()
        defer { lock.unlock() }
        return samples.count
    }

    private func handleTapBuffer(_ buffer: AVAudioPCMBuffer, when: AVAudioTime?) {
        let hostStartNs: UInt64
        if let when, when.isHostTimeValid, when.hostTime > 0 {
            hostStartNs = MonotonicClock.hostTicksToNs(when.hostTime)
        } else {
            hostStartNs = MonotonicClock.nowNs()
        }
        let bufferDurationNs = buffer.format.sampleRate > 0
            ? UInt64(Double(buffer.frameLength) / buffer.format.sampleRate * 1_000_000_000.0)
            : 0

        lock.lock()
        guard let resampler, let converted = try? resampler.convert(buffer) else {
            lock.unlock()
            return
        }
        if isRecording {
            if firstBufferStartNs == nil {
                firstBufferStartNs = hostStartNs
            }
            lastBufferEndNs = hostStartNs &+ bufferDurationNs
            samples.append(contentsOf: converted.prefix(max(0, Self.maxSamples - samples.count)))
        }
        lock.unlock()

        let levelCallback = onLevel
        let statsCallback = onAudioStats
        if levelCallback != nil || statsCallback != nil, !converted.isEmpty {
            let sumSq = converted.reduce(0.0) { $0 + Double($1) * Double($1) }
            let rms = Float((sumSq / Double(converted.count)).squareRoot())
            let level = min(1.0, rms * 4.5)
            let rmsDb: Float = rms > 1e-6 ? 20.0 * log10f(rms) : -96.0
            levelCallback?(level)
            statsCallback?(level, rmsDb)
        }
    }
}
