import Accelerate
import AVFoundation
import Foundation
import MLX
@testable import MWhisperFlamingo
import XCTest

final class AudioPreprocessorTests: XCTestCase {
    func testLiveCaptureReadsMonoFloat32SampleBuffers() throws {
        let format = try XCTUnwrap(AVAudioFormat(settings: LiveAudioCapture.outputSettings))
        XCTAssertEqual(format.sampleRate, 16_000)
        XCTAssertEqual(format.channelCount, 1)
        XCTAssertEqual(format.commonFormat, .pcmFormatFloat32)
        let expected = Array(sineWave().prefix(640))
        let pcm = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(expected.count)))
        pcm.frameLength = pcm.frameCapacity
        try XCTUnwrap(pcm.floatChannelData)[0].update(from: expected, count: expected.count)

        var buffer: CMSampleBuffer?
        XCTAssertEqual(CMAudioSampleBufferCreateWithPacketDescriptions(
            allocator: nil, dataBuffer: nil, dataReady: false, makeDataReadyCallback: nil, refcon: nil,
            formatDescription: format.formatDescription, sampleCount: expected.count,
            presentationTimeStamp: CMClockGetTime(CMClockGetHostTimeClock()),
            packetDescriptions: nil, sampleBufferOut: &buffer
        ), noErr)
        let sample = try XCTUnwrap(buffer)
        XCTAssertEqual(CMSampleBufferSetDataBufferFromAudioBufferList(
            sample, blockBufferAllocator: nil, blockBufferMemoryAllocator: nil, flags: 0,
            bufferList: pcm.audioBufferList
        ), noErr)
        XCTAssertEqual(CMSampleBufferSetDataReady(sample), noErr)

        let capture = LiveAudioCapture()
        capture.beginUtterance()
        capture.receive(sample)
        let result = capture.snapshot()
        XCTAssertEqual(result.samples, expected)
        XCTAssertEqual(result.endNs - result.startNs, 40_000_000)
    }

    func testWavReader48kStereoAnd44k1MonoTo16kMono() throws {
        let configs: [(sampleRate: Double, channels: AVAudioChannelCount, label: String)] = [
            (48_000, 2, "48kHz stereo"),
            (44_100, 1, "44.1kHz mono")
        ]

        for cfg in configs {
            let format = try XCTUnwrap(AVAudioFormat(
                commonFormat: .pcmFormatFloat32,
                sampleRate: cfg.sampleRate,
                channels: cfg.channels,
                interleaved: false
            ))
            let url = FileManager.default.temporaryDirectory.appendingPathComponent("\(UUID()).wav")
            defer { try? FileManager.default.removeItem(at: url) }
            let samples = try makeBuffer(format: format, frames: Int(cfg.sampleRate)) { channel, index in
                let time = Double(index) / cfg.sampleRate
                let amplitude = cfg.channels == 1 ? 0.5 : Double(channel)
                return Float(amplitude * sin(2 * .pi * 1000 * time))
            }
            try AVAudioFile(forWriting: url, settings: format.settings).write(from: samples)
            let output = try WavReader.loadMono16k(url: url)
            XCTAssertTrue(
                (15_999...16_001).contains(output.count),
                "\(cfg.label): expected ~16000 samples, got \(output.count)"
            )
            XCTAssertTrue(output.allSatisfy(\.isFinite))
            let rms = (output.reduce(0.0) { $0 + Double($1) * Double($1) } / Double(output.count)).squareRoot()
            XCTAssertEqual(rms, 0.5 / 2.0.squareRoot(), accuracy: 0.03, "\(cfg.label): unexpected RMS")

            let (mel, nFrames) = AudioPreprocessor.shared.logMelSpectrogramArray(audio: output)
            XCTAssertGreaterThan(nFrames, 90)
            let midFrame = nFrames / 2
            let spectrum = (0..<AudioPreprocessor.nMels).map { mel[$0 * nFrames + midFrame] }
            let peakBin = try XCTUnwrap(spectrum.indices.max { spectrum[$0] < spectrum[$1] })
            let maxMel = 15.0 + 27.0 * log(8.0) / log(6.4)
            let expectedBin = Int((15.0 * 81.0 / maxMel).rounded()) - 1
            XCTAssertLessThanOrEqual(abs(peakBin - expectedBin), 2, "\(cfg.label): peak bin \(peakBin) != ~\(expectedBin)")
        }
    }

    private func makeBuffer(
        format: AVAudioFormat,
        frames: Int,
        sample: (_ channel: Int, _ index: Int) -> Float
    ) throws -> AVAudioPCMBuffer {
        let buffer = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(frames)))
        buffer.frameLength = AVAudioFrameCount(frames)
        for channel in 0..<Int(format.channelCount) {
            let destination = try XCTUnwrap(buffer.floatChannelData)[channel]
            for index in 0..<frames {
                destination[index] = sample(channel, index)
            }
        }
        return buffer
    }

    func testSlaneyFilterbank() throws {
        let filters = AudioPreprocessor.shared.melFilters
        XCTAssertEqual(AudioPreprocessor.nMels, 80)
        XCTAssertEqual(AudioPreprocessor.nFreqs, 201)
        guard filters.count == 80 * 201 else {
            return XCTFail("Expected 80 × 201 filter values, got \(filters.count)")
        }
        XCTAssertTrue(filters.allSatisfy { $0.isFinite && $0 >= 0 })

        var peaks: [Int] = []
        for band in 0..<80 {
            let start = band * 201
            let row = filters[start..<(start + 201)]
            XCTAssertGreaterThan(row.reduce(0, +), 0, "Empty mel band \(band)")
            let peak = try XCTUnwrap(row.indices.max { row[$0] < row[$1] })
            peaks.append(peak - start)
        }
        XCTAssertEqual(peaks, peaks.sorted())
        XCTAssertEqual(peaks.first, 1)
        XCTAssertEqual(peaks.last, 192)

        // Slaney's linear scale below 1 kHz and logarithmic scale above it.
        let melStep: Double = (15 + 27 * log(8.0) / log(6.4)) / 81
        let spacing = melStep * 200 / 3
        let falling = (2 * spacing - 40) / spacing
        XCTAssertEqual(Double(filters[1]), falling / spacing, accuracy: 1e-8)

        func logEdge(_ index: Int) -> Double {
            1000 * pow(6.4, (Double(index) * melStep - 15) / 27)
        }
        let lower = logEdge(50)
        let center = logEdge(51)
        let upper = logEdge(52)
        let rising = (2520.0 - lower) / (center - lower)
        XCTAssertEqual(Double(filters[50 * 201 + 63]), rising * 2 / (upper - lower), accuracy: 1e-8)
    }

    func testUnpaddedLogMelSpectrogramOfOneKilohertzTone() throws {
        let mel = AudioPreprocessor.shared.logMelSpectrogram(audio: sineWave())
        guard mel.shape == [1, 80, 100] else {
            return XCTFail("Expected unpadded shape [1, 80, 100], got \(mel.shape)")
        }
        let values = mel.asArray(Float.self)
        XCTAssertTrue(values.allSatisfy { $0.isFinite })
        let low = try XCTUnwrap(values.min())
        let high = try XCTUnwrap(values.max())
        XCTAssertLessThanOrEqual(high - low, 2.0 + 1e-4)

        // The center frame avoids reflected samples at the ends of the signal.
        let middle = (0..<80).map { values[$0 * 100 + 50] }
        let peak = try XCTUnwrap(middle.indices.max { middle[$0] < middle[$1] })
        let maxMel: Double = 15 + 27 * log(8.0) / log(6.4)
        let expected = Int((15 * 81 / maxMel).rounded()) - 1
        XCTAssertLessThanOrEqual(abs(peak - expected), 2)
    }

    func testImpulseProjectsToTheCenterFrameOfEachMelBand() {
        let processor = AudioPreprocessor.shared
        let hop = AudioPreprocessor.hopLength
        var audio = [Float](repeating: 0, count: 5 * hop)
        audio[2 * hop] = 1
        let (values, frames) = processor.logMelSpectrogramArray(audio: audio)
        XCTAssertEqual(frames, 5)
        for band in 0..<AudioPreprocessor.nMels {
            let start = band * AudioPreprocessor.nFreqs
            let weights = processor.melFilters[start..<(start + AudioPreprocessor.nFreqs)]
            // A centered unit impulse has unit power at every frequency.
            let expected = 1 + log10f(weights.reduce(0, +)) / 4
            XCTAssertEqual(values[band * frames + 2], expected, accuracy: 1e-6)
            XCTAssertLessThan(values[band * frames + 1], expected)
        }
    }

    func testNoiseMixerSNRAndLooping() {
        let signal = sineWave()
        var state: UInt32 = 42
        let noise: [Float] = signal.indices.map { _ in
            state = state &* 1_664_525 &+ 1_013_904_223
            return 2 * Float(state) / Float(UInt32.max) - 1
        }
        let signalPower = meanSquare(signal)
        for samples in [noise, Array(noise.prefix(257))] {
            for target in [Float(5), 0] {
                let mixed = AudioNoiseMixer.mix(signal: signal, noise: samples, snrDb: target)
                XCTAssertEqual(mixed.count, signal.count)
                let residual = zip(mixed, signal).map { $0.0 - $0.1 }
                let measured = 10 * log10(signalPower / meanSquare(residual))
                XCTAssertEqual(measured, Double(target), accuracy: 0.05)

                if samples.count < signal.count {
                    let repeated = zip(residual.dropFirst(samples.count), residual)
                    XCTAssertTrue(repeated.allSatisfy { abs($0.0 - $0.1) < 1e-6 })
                }
            }
        }
    }

    private func sineWave() -> [Float] {
        let step = 2 * Double.pi * 1000 / 16_000
        return (0..<16_000).map { Float(sin(Double($0) * step)) }
    }

    private func meanSquare(_ samples: [Float]) -> Double {
        let energy = samples.reduce(0.0) { $0 + Double($1) * Double($1) }
        return energy / Double(samples.count)
    }

    func testVideoFrameCountRoundsHalfFramesUp() {
        XCTAssertEqual(VideoPreprocessor.expectedVideoFrameCount(audioSampleCount: 16_000), 25)
        XCTAssertEqual(VideoPreprocessor.expectedVideoFrameCount(audioSampleCount: 32_000), 50)
        XCTAssertEqual(VideoPreprocessor.expectedVideoFrameCount(audioSampleCount: 24_000), 38)
    }

    func testVideoCenterCropNormalizationAndTrimming() throws {
        var frame = [UInt8](repeating: 255, count: 96 * 96)
        for y in 4..<92 {
            for x in 4..<92 {
                frame[y * 96 + x] = UInt8(y + x + x / 2)
            }
        }
        let second = [UInt8](repeating: 128, count: 96 * 96)
        let third = [UInt8](repeating: 0, count: 96 * 96)
        let frames = [frame, second, third].map { VideoPreprocessor.normalize(VideoPreprocessor.centerCrop($0)) }
        let tensor = try XCTUnwrap(VideoPreprocessor.makeVideoTensor(
            fromNormalizedFrames88x88: frames, targetFrameCount: 2
        ))
        guard tensor.shape == [1, 2, 88, 88, 1] else {
            return XCTFail("Expected cropped shape [1, 2, 88, 88, 1], got \(tensor.shape)")
        }
        let values = tensor.asArray(Float.self)
        for y in 0..<88 {
            for x in 0..<88 {
                let gray = Float(frame[(y + 4) * 96 + x + 4])
                let expected = (gray / 255 - 0.421) / 0.165
                let actual = values[y * 88 + x]
                guard abs(actual - expected) < 1e-6 else {
                    return XCTFail("Crop at (\(x), \(y)) expected \(expected), got \(actual)")
                }
            }
        }
        let expectedSecond = (Float(128) / 255 - 0.421) / 0.165
        XCTAssertTrue(values.suffix(88 * 88).allSatisfy { abs($0 - expectedSecond) < 1e-6 })
    }

    func testVideoTensorWithoutFramesIsNil() {
        XCTAssertNil(VideoPreprocessor.makeVideoTensor(fromNormalizedFrames88x88: []))
        let frame = [Float](repeating: 0, count: VideoPreprocessor.cropPixels)
        XCTAssertNil(VideoPreprocessor.makeVideoTensor(
            fromNormalizedFrames88x88: [frame], targetFrameCount: 0
        ))
    }
}
