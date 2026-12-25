import MWhisperFlamingo
import Observation
import simd

@MainActor @Observable
final class LipDepthStability {
    private static let staleNs: UInt64 = 250_000_000
    private static let steadyNs: UInt64 = 800_000_000
    private static let maxNoiseMM = 2.0
    private let nowNs: () -> UInt64
    private var lastNs: UInt64?
    private var steadySince: UInt64?
    private var lowest = SIMD4<Float>.zero
    private var highest = SIMD4<Float>.zero

    private(set) var calibrated = false
    private(set) var progress = 0.0
    private(set) var guidance = "Face the camera and relax your lips."
    private(set) var stage = "Hold steady"
    var ready: Bool { calibrated && progress == 1 }

    init(nowNs: @escaping () -> UInt64 = MonotonicClock.nowNs) {
        self.nowNs = nowNs
    }

    func expire(tracker: LipDepthWindowTracker) {
        if let lastNs, nowNs() &- lastNs > Self.staleNs {
            interrupt("Waiting for fresh camera frames.", tracker)
        }
    }

    func observe(_ frame: LiveVideoFrame, tracker: LipDepthWindowTracker, source: LipDepthSource = .d435) {
        let time = frame.hostMonotonicNs
        guard nowNs() &- time <= Self.staleNs else {
            return interrupt("Waiting for fresh camera frames.", tracker)
        }
        if let lastNs, time <= lastNs || time - lastNs > Self.staleNs {
            interrupt("Hold still while tracking resumes.", tracker)
            if time <= lastNs { return }
        }
        guard frame.crop.status == .tracked, source == .mediaPipeZ ? frame.poseOk != false : frame.poseOk == true else {
            return interrupt("Center your face and look straight at the camera.", tracker)
        }
        guard frame.blurOk else {
            return interrupt("Image blurred. Hold still and check the lighting.", tracker)
        }
        if source != .d435, frame.mediaPipeZ == nil {
            return interrupt("Keep both eyes and your lips visible.", tracker)
        }
        if source == .mediaPipeZ {
            lastNs = time
            if steadySince == nil { steadySince = time }
            progress = min(1, Double(time - (steadySince ?? time)) / Double(Self.steadyNs))
            calibrated = progress == 1
            stage = calibrated ? "MediaPipe Z ready" : "Tracking your face"
            guidance = calibrated ? "Start with relaxed lips, then read the prompt." : "Face the camera and hold still."
            return
        }
        guard let sample = frame.lipDepth, sample.hostMonotonicNs == time,
              sample.protrusionMM?.isFinite == true, let pose = sample.headPose,
              pose.x.isFinite, pose.y.isFinite, pose.z.isFinite, pose.w.isFinite
        else {
            return interrupt("Keep both cheeks and your lips visible.", tracker)
        }
        guard steady(pose, at: time) else {
            return interrupt("Keep your head still and your lips relaxed.", tracker)
        }
        lastNs = time
        advance(sample, tracker)
    }

    private func steady(_ pose: SIMD4<Float>, at time: UInt64) -> Bool {
        if steadySince != nil {
            lowest = simd_min(lowest, pose)
            highest = simd_max(highest, pose)
        } else {
            steadySince = time
            lowest = pose
            highest = pose
        }
        let spread = highest - lowest
        return spread.x <= 15 && spread.y <= 5 && spread.z <= 5 && spread.w <= 5
    }

    private func advance(_ sample: LipDepthFrameSample, _ tracker: LipDepthWindowTracker) {
        guard let steadySince else { return }
        let heldNs = sample.hostMonotonicNs - steadySince
        if heldNs >= Self.steadyNs, !calibrated, !tracker.isCalibrating {
            tracker.startCalibration(targetValidFrames: 50)
        }
        tracker.append(sample)
        guard heldNs >= Self.steadyNs else {
            progress = Double(heldNs) / Double(Self.steadyNs)
            if progress >= 0.75 { guidance = "Hold still with your lips relaxed." }
            return
        }
        if !calibrated {
            let metrics = tracker.summary
            guard metrics.isCalibrated else {
                progress = Double(metrics.calibrationCollected) / Double(metrics.calibrationTarget)
                stage = "Calibrate neutral"
                guidance = "Relax your lips. \(metrics.calibrationCollected) of \(metrics.calibrationTarget) frames."
                return
            }
            guard let noise = metrics.calibratedBaselineSDMM, noise <= Self.maxNoiseMM else {
                return interrupt("Depth is noisy. Hold still and relax your lips.", tracker)
            }
            calibrated = true
        }
        progress = 1
        stage = "Ready to record"
        guidance = "Start recording, then read the prompt."
    }

    private func interrupt(_ message: String, _ tracker: LipDepthWindowTracker) {
        if !calibrated { tracker.reset() }
        lastNs = nil
        steadySince = nil
        progress = 0
        stage = "Hold steady"
        guidance = message
    }
}
