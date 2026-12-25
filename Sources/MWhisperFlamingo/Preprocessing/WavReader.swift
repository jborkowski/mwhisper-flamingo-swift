import AVFoundation

public enum WavReader {
    public static func loadMono16k(url: URL) throws -> [Float] {
        let file = try AVAudioFile(forReading: url)
        guard file.length > 0 else { return [] }
        let format = file.processingFormat
        let rate = Double(AudioPreprocessor.sampleRate)
        guard let output = AVAudioFormat(standardFormatWithSampleRate: rate, channels: 1),
              let converter = AVAudioConverter(from: format, to: output),
              let input = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 8192),
              let buffer = AVAudioPCMBuffer(pcmFormat: output, frameCapacity: 8192) else {
            throw CocoaError(.fileReadCorruptFile)
        }

        converter.downmix = true
        var samples = [Float]()
        var error: NSError?
        var readError: Error?
        while true {
            let status = converter.convert(to: buffer, error: &error) { requested, state in
                guard file.framePosition < file.length else {
                    state.pointee = .endOfStream
                    return nil
                }
                do { try file.read(into: input, frameCount: min(requested, input.frameCapacity)) } catch { readError = error }
                guard readError == nil, input.frameLength > 0 else {
                    state.pointee = .endOfStream
                    return nil
                }
                state.pointee = .haveData
                return input
            }
            if let readError { throw readError }
            if let error { throw error }
            guard status != .error else { throw CocoaError(.fileReadCorruptFile) }
            samples.append(contentsOf: UnsafeBufferPointer(start: buffer.floatChannelData![0], count: Int(buffer.frameLength)))
            if status == .endOfStream || buffer.frameLength == 0 { return samples }
        }
    }
}
