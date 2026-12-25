import AVFoundation
import AvsrMouthPipeline

package extension LipDepthRecording {
    static func importVideo(_ url: URL, mode: DecodeMode, transcript: String? = nil) async throws -> Self {
        guard mode == .vsr || mode == .avsr else {
            throw LipDepthTrainingError("Full-face video requires VSR or AVSR.")
        }
        let asset = AVURLAsset(url: url)
        guard let track = try await asset.loadTracks(withMediaType: .video).first else {
            throw VideoPreprocessorError.noVideoTrack(url)
        }
        let (range, rate, transform) = try await track.load(.timeRange, .nominalFrameRate, .preferredTransform)
        let duration = range.duration.seconds
        guard duration.isFinite, duration > 0, duration <= Double(LiveCameraCapture.maxDurationSec) else {
            throw LipDepthTrainingError("Choose a video up to 30 seconds long.")
        }
        let output = videoOutput(asset, track: track, upright: transform.isIdentity)
        let tracker = try AcceleratedFaceLandmarkDetector()
        let cropper = MouthCropper()
        let recorder = UtteranceFrameRecorder()
        var pacer = FrameRatePacer(targetFps: VideoPreprocessor.defaultVideoFPS,
                                   sourceFps: rate > 0 ? Double(rate) : 30)
        let end = UInt64((duration * 1e9).rounded())
        let count = LiveSessionController.videoFrameCount(from: 0, to: end)
        recorder.begin(atNs: 0)
        try VideoPreprocessor.read(asset, output: output) { sample in
            let time = (sample.presentationTimeStamp - range.start).seconds
            guard time.isFinite, time >= 0, time < duration, let buffer = sample.imageBuffer else { return true }
            let timestamp = UInt64((time * 1e9).rounded())
            guard case .emit = pacer.step(timestampNs: timestamp) else { return true }
            let (crop, relativeZ) = try cropper.process(
                buffer, detector: tracker, timestampNs: timestamp, includePreview: false
            )
            recorder.append(
                crop.status == .lost ? nil : crop.normalized88x88,
                timestampNs: timestamp,
                mediaPipeZ: relativeZ
            )
            return true
        }
        let result = recorder.end(audioStartNs: 0, audioEndNs: end, targetFrameCount: count)
        guard result.frames.count == count, let depth = LipDepthSignals(
            lipDepthMM: nil, mediaPipeZ: result.sync.mediaPipeZ, count: count
        ) else {
            throw LipDepthTrainingError("Face tracking failed. Choose a full-face clip with visible eyes and lips.")
        }

        let audio = mode == .avsr ? try await audioSamples(asset, range: range, count: count) : nil
        let label = url.deletingPathExtension().appendingPathExtension("txt")
        let reference = transcript ?? (try? String(contentsOf: label, encoding: .utf8))?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        return Self(frames: result.frames, audio: audio, depth: depth, hypothesis: "",
                    language: "en", mode: mode, transcript: reference)
    }

    private static func videoOutput(_ asset: AVAsset, track: AVAssetTrack, upright: Bool) -> AVAssetReaderOutput {
        let settings = VideoPreprocessor.pixelSettings
        if upright { return AVAssetReaderTrackOutput(track: track, outputSettings: settings) }
        let output = AVAssetReaderVideoCompositionOutput(videoTracks: [track], videoSettings: settings)
        output.videoComposition = AVMutableVideoComposition(propertiesOf: asset)
        return output
    }

    private static func audioSamples(_ asset: AVURLAsset, range: CMTimeRange, count: Int) async throws -> [Float] {
        let wav = asset.url.deletingPathExtension().appendingPathExtension("wav")
        let audio: [Float]
        if let track = try await asset.loadTracks(withMediaType: .audio).first {
            audio = try synchronizedAudio(asset, track: track, range: range)
        } else if FileManager.default.fileExists(atPath: wav.path) {
            audio = try WavReader.loadMono16k(url: wav)
        } else {
            throw LipDepthTrainingError("AVSR needs embedded audio or a matching WAV. Select VSR for silent video.")
        }
        guard VideoPreprocessor.expectedVideoFrameCount(audioSampleCount: audio.count) == count else {
            throw LipDepthTrainingError("Audio and video durations must match.")
        }
        return audio
    }

    private static func synchronizedAudio(
        _ asset: AVAsset, track: AVAssetTrack, range: CMTimeRange
    ) throws -> [Float] {
        let output = AVAssetReaderTrackOutput(track: track, outputSettings: LiveAudioCapture.outputSettings)
        let rate = Double(AudioPreprocessor.sampleRate)
        var audio = [Float](repeating: 0, count: Int((range.duration.seconds * rate).rounded()))
        var copied = 0
        try VideoPreprocessor.read(asset, output: output) { sample in
            let time = (sample.presentationTimeStamp - range.start).seconds
            guard time.isFinite, let samples = LiveAudioCapture.monoSamples(sample) else {
                throw LipDepthTrainingError("Cannot read the audio track as 16 kHz mono.")
            }
            let start = Int((time * rate).rounded())
            if start >= audio.count { return false }
            let lower = max(0, start), upper = min(audio.count, start + samples.count)
            if lower < upper {
                audio.replaceSubrange(lower ..< upper, with: samples[(lower - start) ..< (upper - start)])
                copied += upper - lower
            }
            return true
        }
        guard copied > 0 else { throw LipDepthTrainingError("No audio overlaps the video.") }
        return audio
    }
}
