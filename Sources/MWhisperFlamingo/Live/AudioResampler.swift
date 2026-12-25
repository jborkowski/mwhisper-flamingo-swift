import AVFoundation
import Foundation

public enum AudioResamplerError: Error, CustomStringConvertible {
    case converterCreationFailed(from: String, to: String)
    case outputBufferAllocationFailed
    case conversionFailed(String)

    public var description: String {
        switch self {
        case .converterCreationFailed(let from, let to):
            return "Failed to create AVAudioConverter from \(from) to \(to)"
        case .outputBufferAllocationFailed:
            return "Failed to allocate AVAudioPCMBuffer for resampled audio"
        case .conversionFailed(let message):
            return "Audio resampling failed: \(message)"
        }
    }
}

/// Converts arbitrary PCM `AVAudioPCMBuffer` inputs to 16 kHz mono non-interleaved Float32 samples.
public final class AudioResampler {
    public let inputFormat: AVAudioFormat
    public let outputFormat: AVAudioFormat
    private let converter: AVAudioConverter

    public init(inputFormat: AVAudioFormat) throws {
        guard let outputFormat = AVAudioFormat(
            commonFormat: .pcmFormatFloat32,
            sampleRate: Double(AudioPreprocessor.sampleRate),
            channels: 1,
            interleaved: false
        ) else {
            throw AudioResamplerError.outputBufferAllocationFailed
        }
        guard let converter = AVAudioConverter(from: inputFormat, to: outputFormat) else {
            throw AudioResamplerError.converterCreationFailed(
                from: inputFormat.description,
                to: outputFormat.description
            )
        }
        self.inputFormat = inputFormat
        self.outputFormat = outputFormat
        self.converter = converter
    }

    public func convert(_ inputBuffer: AVAudioPCMBuffer) throws -> [Float] {
        guard inputBuffer.frameLength > 0 else { return [] }

        let ratio = outputFormat.sampleRate / inputFormat.sampleRate
        let outCapacity = AVAudioFrameCount(ceil(Double(inputBuffer.frameLength) * ratio)) + 64
        guard let outBuffer = AVAudioPCMBuffer(pcmFormat: outputFormat, frameCapacity: outCapacity) else {
            throw AudioResamplerError.outputBufferAllocationFailed
        }

        var consumed = false
        var nsError: NSError?
        let status = converter.convert(to: outBuffer, error: &nsError) { _, outStatus in
            if consumed {
                outStatus.pointee = .noDataNow
                return nil
            }
            consumed = true
            outStatus.pointee = .haveData
            return inputBuffer
        }

        if status == .error {
            throw AudioResamplerError.conversionFailed(nsError?.localizedDescription ?? "Unknown error")
        }

        let count = Int(outBuffer.frameLength)
        guard count > 0, let channel = outBuffer.floatChannelData?[0] else {
            return []
        }
        return Array(UnsafeBufferPointer(start: channel, count: count))
    }

    /// Drains any samples buffered inside `AVAudioConverter` at end-of-utterance, then resets it.
    public func flush() -> [Float] {
        guard let outBuffer = AVAudioPCMBuffer(pcmFormat: outputFormat, frameCapacity: 512) else {
            converter.reset()
            return []
        }
        var nsError: NSError?
        let status = converter.convert(to: outBuffer, error: &nsError) { _, outStatus in
            outStatus.pointee = .endOfStream
            return nil
        }
        converter.reset()
        guard status != .error, outBuffer.frameLength > 0, let channel = outBuffer.floatChannelData?[0] else {
            return []
        }
        return Array(UnsafeBufferPointer(start: channel, count: Int(outBuffer.frameLength)))
    }

    public func reset() {
        converter.reset()
    }
}
