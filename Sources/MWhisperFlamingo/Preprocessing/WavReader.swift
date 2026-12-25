import AVFoundation
import Foundation

public enum WavReaderError: Error, CustomStringConvertible {
    case fileReadFailed(String)
    case invalidFormat(String)
    case resampleFailed(String)

    public var description: String {
        switch self {
        case .fileReadFailed(let msg): return "Failed to read audio file: \(msg)"
        case .invalidFormat(let msg): return "Invalid audio format: \(msg)"
        case .resampleFailed(let msg): return "Failed to resample audio: \(msg)"
        }
    }
}

public enum WavReader {
    public static let targetSampleRate: Int = 16_000

    /// Reads a WAV (or AVAudioFile-supported) audio file as 16 kHz mono Float32 samples in [-1, 1].
    public static func loadMono16k(url: URL) throws -> [Float] {
        // Fast path for standard RIFF/WAV files to avoid framework overhead.
        if url.pathExtension.lowercased() == "wav", let data = try? Data(contentsOf: url) {
            if let (samples, sampleRate) = try? parseRIFFWav(data: data) {
                if sampleRate == targetSampleRate {
                    return samples
                }
                return try resample(samples: samples, from: Double(sampleRate), to: Double(targetSampleRate))
            }
        }
        return try loadViaAVAudioFile(url: url, targetRate: Double(targetSampleRate))
    }

    /// Parses standard uncompressed RIFF/WAVE PCM (16/24/32-bit int or 32-bit float) and downmixes to mono.
    public static func parseRIFFWav(data: Data) throws -> (samples: [Float], sampleRate: Int) {
        guard data.count >= 44 else {
            throw WavReaderError.invalidFormat("WAV smaller than 44 bytes")
        }
        func ascii(_ offset: Int, _ count: Int) -> String {
            String(decoding: data[(data.startIndex + offset)..<(data.startIndex + offset + count)], as: UTF8.self)
        }
        func u16(_ offset: Int) -> UInt16 {
            data.withUnsafeBytes { raw in
                let p = raw.baseAddress!.advanced(by: offset).assumingMemoryBound(to: UInt8.self)
                return UInt16(p[0]) | (UInt16(p[1]) << 8)
            }
        }
        func u32(_ offset: Int) -> UInt32 {
            data.withUnsafeBytes { raw in
                let p = raw.baseAddress!.advanced(by: offset).assumingMemoryBound(to: UInt8.self)
                return UInt32(p[0]) | (UInt32(p[1]) << 8) | (UInt32(p[2]) << 16) | (UInt32(p[3]) << 24)
            }
        }

        guard ascii(0, 4) == "RIFF" && ascii(8, 4) == "WAVE" else {
            throw WavReaderError.invalidFormat("Missing RIFF/WAVE header")
        }

        var cursor = 12
        var audioFormat: UInt16 = 0
        var numChannels: Int = 0
        var sampleRate: Int = 0
        var bitsPerSample: Int = 0
        var dataRange: Range<Int>?

        while cursor + 8 <= data.count {
            let chunkID = ascii(cursor, 4)
            let chunkSize = Int(u32(cursor + 4))
            let bodyStart = cursor + 8
            let bodyEnd = min(bodyStart + chunkSize, data.count)

            if chunkID == "fmt " && chunkSize >= 16 {
                audioFormat = u16(bodyStart)
                numChannels = Int(u16(bodyStart + 2))
                sampleRate = Int(u32(bodyStart + 4))
                bitsPerSample = Int(u16(bodyStart + 14))
                // WAVE_FORMAT_EXTENSIBLE (0xFFFE): read SubFormat GUID first 2 bytes if present.
                if audioFormat == 0xFFFE && chunkSize >= 40 {
                    audioFormat = u16(bodyStart + 24)
                }
            } else if chunkID == "data" {
                dataRange = bodyStart..<bodyEnd
            }

            cursor = bodyStart + chunkSize + (chunkSize & 1)
        }

        guard let range = dataRange, numChannels > 0, sampleRate > 0, bitsPerSample > 0 else {
            throw WavReaderError.invalidFormat("Missing fmt or data chunk")
        }
        let bytesPerSample = bitsPerSample / 8
        let frameBytes = bytesPerSample * numChannels
        let frameCount = range.count / frameBytes
        guard frameCount > 0 else { return ([], sampleRate) }

        var mono = [Float](repeating: 0, count: frameCount)
        let invChannels = 1.0 / Float(numChannels)

        data.withUnsafeBytes { raw in
            let base = raw.baseAddress!.advanced(by: range.lowerBound)
            switch (audioFormat, bitsPerSample) {
            case (1, 16):
                let p = base.assumingMemoryBound(to: Int16.self)
                let scale: Float = 1.0 / 32768.0
                for f in 0..<frameCount {
                    var sum: Float = 0
                    for c in 0..<numChannels {
                        sum += Float(Int16(littleEndian: p[f * numChannels + c])) * scale
                    }
                    mono[f] = sum * invChannels
                }
            case (1, 24):
                let p = base.assumingMemoryBound(to: UInt8.self)
                let scale: Float = 1.0 / 8_388_608.0
                for f in 0..<frameCount {
                    var sum: Float = 0
                    for c in 0..<numChannels {
                        let off = (f * numChannels + c) * 3
                        var v = Int32(p[off]) | (Int32(p[off + 1]) << 8) | (Int32(p[off + 2]) << 16)
                        if (v & 0x0080_0000) != 0 { v |= Int32(bitPattern: 0xFF00_0000) }
                        sum += Float(v) * scale
                    }
                    mono[f] = sum * invChannels
                }
            case (1, 32):
                let p = base.assumingMemoryBound(to: Int32.self)
                let scale: Float = 1.0 / 2_147_483_648.0
                for f in 0..<frameCount {
                    var sum: Float = 0
                    for c in 0..<numChannels {
                        sum += Float(Int32(littleEndian: p[f * numChannels + c])) * scale
                    }
                    mono[f] = sum * invChannels
                }
            case (3, 32):
                let p = base.assumingMemoryBound(to: UInt32.self)
                for f in 0..<frameCount {
                    var sum: Float = 0
                    for c in 0..<numChannels {
                        sum += Float(bitPattern: UInt32(littleEndian: p[f * numChannels + c]))
                    }
                    mono[f] = sum * invChannels
                }
            default:
                break
            }
        }

        if !((audioFormat == 1 && (bitsPerSample == 16 || bitsPerSample == 24 || bitsPerSample == 32))
             || (audioFormat == 3 && bitsPerSample == 32)) {
            throw WavReaderError.invalidFormat("Unsupported WAV encoding format=\(audioFormat) bits=\(bitsPerSample)")
        }

        return (mono, sampleRate)
    }

    private static func loadViaAVAudioFile(url: URL, targetRate: Double) throws -> [Float] {
        let file = try AVAudioFile(forReading: url)
        let inFormat = file.processingFormat
        let frameCount = AVAudioFrameCount(file.length)
        guard let inBuffer = AVAudioPCMBuffer(pcmFormat: inFormat, frameCapacity: frameCount) else {
            throw WavReaderError.fileReadFailed("Unable to allocate input buffer")
        }
        try file.read(into: inBuffer)

        let chCount = Int(inFormat.channelCount)
        let len = Int(inBuffer.frameLength)
        guard let chData = inBuffer.floatChannelData else {
            throw WavReaderError.fileReadFailed("Non-float AVAudioPCMBuffer")
        }
        var mono = [Float](repeating: 0, count: len)
        let invCh = 1.0 / Float(max(chCount, 1))
        for c in 0..<chCount {
            let src = chData[c]
            for i in 0..<len { mono[i] += src[i] * invCh }
        }

        if Int(inFormat.sampleRate.rounded()) == Int(targetRate) {
            return mono
        }
        return try resample(samples: mono, from: inFormat.sampleRate, to: targetRate)
    }

    public static func resample(samples: [Float], from srcRate: Double, to dstRate: Double) throws -> [Float] {
        guard let srcFormat = AVAudioFormat(standardFormatWithSampleRate: srcRate, channels: 1),
              let dstFormat = AVAudioFormat(standardFormatWithSampleRate: dstRate, channels: 1),
              let converter = AVAudioConverter(from: srcFormat, to: dstFormat) else {
            throw WavReaderError.resampleFailed("Cannot initialize AVAudioConverter \(srcRate) -> \(dstRate)")
        }

        guard let inBuf = AVAudioPCMBuffer(pcmFormat: srcFormat, frameCapacity: AVAudioFrameCount(samples.count)) else {
            throw WavReaderError.resampleFailed("Cannot allocate input buffer")
        }
        inBuf.frameLength = AVAudioFrameCount(samples.count)
        samples.withUnsafeBufferPointer { src in
            inBuf.floatChannelData![0].update(from: src.baseAddress!, count: samples.count)
        }

        let estimatedOut = AVAudioFrameCount(ceil(Double(samples.count) * dstRate / srcRate)) + 16
        guard let outBuf = AVAudioPCMBuffer(pcmFormat: dstFormat, frameCapacity: estimatedOut) else {
            throw WavReaderError.resampleFailed("Cannot allocate output buffer")
        }

        var error: NSError?
        var supplied = false
        let status = converter.convert(to: outBuf, error: &error) { _, outStatus in
            if supplied {
                outStatus.pointee = .endOfStream
                return nil
            }
            supplied = true
            outStatus.pointee = .haveData
            return inBuf
        }

        if let error {
            throw WavReaderError.resampleFailed(error.localizedDescription)
        }
        if status == .error {
            throw WavReaderError.resampleFailed("AVAudioConverter returned error status")
        }

        let outCount = Int(outBuf.frameLength)
        return Array(UnsafeBufferPointer(start: outBuf.floatChannelData![0], count: outCount))
    }
}
