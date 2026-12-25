import AvsrMouthPipeline
import CoreGraphics
import Foundation

public enum LipDepthDetail: String, CaseIterable, Sendable {
    case face = "3D face"
    case mask = "Lip mask"
    case segmentation = "Segmentation"
    case blendshapes = "Blendshapes"
    case flow = "Optical flow"
}

public struct LipDepthSamplingPoint: Sendable, Equatable {
    public let position: SIMD2<Float>
    public let isCheek: Bool
    public let depthM: Float?

    public init(x horizontal: Float, y vertical: Float, isCheek: Bool, depthM: Float?) {
        position = SIMD2(horizontal, vertical)
        self.isCheek = isCheek
        self.depthM = depthM
    }
}

public struct LipDepthFrameSample: Sendable, Equatable {
    public let hostMonotonicNs: UInt64
    public let protrusionMM: Double?
    public let medianLipZM: Double?
    public let medianCheekZM: Double?
    public let validLipCount: Int
    public let validCheekCount: Int
    public let validLandmarkRatio: Double
    public let samplingPoints: [LipDepthSamplingPoint]
    /// Camera-space meters in MediaPipe index order. Missing depth leaves a hole at that index.
    public let landmarks3D: [SIMD3<Float>?]
    public let expressionLandmarks: [SIMD2<Float>]
    public let segmentation: [UInt8]
    public let yawDeg: Float?
    public let pitchDeg: Float?
    public let rollDeg: Float?

    package var headPose: SIMD4<Float>? {
        guard let medianCheekZM, medianCheekZM.isFinite, let yawDeg, let pitchDeg, let rollDeg else { return nil }
        return SIMD4(Float(medianCheekZM * 1000), yawDeg, pitchDeg, rollDeg)
    }

    public init(
        hostMonotonicNs: UInt64,
        protrusionMM: Double?,
        medianLipZM: Double? = nil,
        medianCheekZM: Double? = nil,
        validLipCount: Int = LipDepthSampler.outerLipIndices.count,
        validCheekCount: Int = LipDepthSampler.cheekIndices.count,
        validLandmarkRatio: Double = 1.0,
        samplingPoints: [LipDepthSamplingPoint] = [],
        landmarks3D: [SIMD3<Float>?] = [],
        expressionLandmarks: [SIMD2<Float>] = [],
        segmentation: [UInt8] = [],
        yawDeg: Float? = nil,
        pitchDeg: Float? = nil,
        rollDeg: Float? = nil
    ) {
        self.hostMonotonicNs = hostMonotonicNs
        self.protrusionMM = protrusionMM
        self.medianLipZM = medianLipZM
        self.medianCheekZM = medianCheekZM
        self.validLipCount = validLipCount
        self.validCheekCount = validCheekCount
        self.validLandmarkRatio = validLandmarkRatio
        self.samplingPoints = samplingPoints
        self.landmarks3D = landmarks3D
        self.expressionLandmarks = expressionLandmarks
        self.segmentation = segmentation
        self.yawDeg = yawDeg
        self.pitchDeg = pitchDeg
        self.rollDeg = rollDeg
    }
}

public enum LipDepthSampler {
    public static let faceLandmarkCount = 478
    public static let maskSide = 128
    public enum Region: UInt8, CaseIterable {
        case invalid, background, skin, lip, opening
    }

    private static let innerLipIndices = [
        78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95
    ]
    public static let outerLipIndices: [Int] = [
        61, 185, 40, 39, 37, 0, 267, 269, 270, 409,
        291, 375, 321, 405, 314, 17, 84, 181, 91, 146
    ]
    public static let cheekIndices: [Int] = [50, 280, 205, 425]
    public static let totalLandmarkCount = outerLipIndices.count + cheekIndices.count

    public static let defaultMinDepthM: Float = 0.05
    public static let defaultMaxDepthM: Float = 5.0
    public static let defaultMinValidLipCount = 10
    public static let defaultMinValidCheekCount = 2
    /// The mask and the cheek reference must describe the same depth slab as the lips.
    private static let faceToleranceM: Float = 0.06

    static func validDisplacement(_ millimeters: Float) -> Float? {
        abs(millimeters) <= faceToleranceM * 1000 ? millimeters : nil
    }

    static func mediaPipeZ(_ points: [LandmarkPoint], width: Int, height: Int) -> Float? {
        guard points.count == faceLandmarkCount, width > 0, height > 0 else { return nil }
        func visible(_ point: LandmarkPoint) -> Bool {
            (0 ... 1).contains(point.x) && (0 ... 1).contains(point.y) && point.z.isFinite
        }
        let left = points[468], right = points[473]
        guard visible(left), visible(right) else { return nil }
        // MediaPipe scales Z like X. Express both eye axes in image-width units.
        let eyeSpan = hypot(left.x - right.x, (left.y - right.y) * Float(height) / Float(width))
        guard eyeSpan * Float(width) > 8 else { return nil }
        let cheeks = cheekIndices.map { points[$0] }
        let lips = outerLipIndices.compactMap { visible(points[$0]) ? points[$0].z : nil }
        guard visible(cheeks[0]) || visible(cheeks[2]), visible(cheeks[1]) || visible(cheeks[3]),
              lips.count >= defaultMinValidLipCount,
              let cheek = median(cheeks.filter(visible).map(\.z)), let lip = median(lips) else { return nil }
        let ratio = (cheek - lip) / eyeSpan
        return ratio.isFinite ? ratio : nil
    }

    public static func sampleDepth3x3Meters(
        z16: UnsafePointer<UInt16>?,
        z16StrideBytes: Int,
        width: Int,
        height: Int,
        depthScale: Float,
        normalizedX: Float,
        normalizedY: Float,
        minDepthM: Float = defaultMinDepthM,
        maxDepthM: Float = defaultMaxDepthM
    ) -> Float? {
        guard let z16,
              width > 0,
              height > 0,
              z16StrideBytes >= width * MemoryLayout<UInt16>.stride,
              z16StrideBytes.isMultiple(of: MemoryLayout<UInt16>.stride),
              depthScale.isFinite,
              depthScale > 0,
              minDepthM.isFinite,
              maxDepthM.isFinite,
              minDepthM <= maxDepthM
        else {
            return nil
        }

        let pixelX = normalizedX * Float(width)
        let pixelY = normalizedY * Float(height)
        guard pixelX.isFinite,
              pixelY.isFinite,
              pixelX >= -0.5,
              pixelX < Float(width),
              pixelY >= -0.5,
              pixelY < Float(height)
        else {
            return nil
        }

        let centerX = Int(pixelX.rounded())
        let centerY = Int(pixelY.rounded())
        guard centerX >= 0, centerX < width, centerY >= 0, centerY < height else {
            return nil
        }

        return withUnsafeTemporaryAllocation(of: Float.self, capacity: 9) { samples in
            var count = 0
            let base = UnsafeRawPointer(z16)
            for rowIndex in max(0, centerY - 1) ... min(height - 1, centerY + 1) {
                let row = base.advanced(by: rowIndex * z16StrideBytes).assumingMemoryBound(to: UInt16.self)
                for column in max(0, centerX - 1) ... min(width - 1, centerX + 1) {
                    let depthM = Float(row[column]) * depthScale
                    guard row[column] != 0, depthM.isFinite, depthM >= minDepthM, depthM <= maxDepthM else { continue }
                    samples[count] = depthM
                    count += 1
                }
            }
            guard count > 0 else { return nil }
            var valid = samples.prefix(count)
            valid.sort()
            return (valid[(count - 1) / 2] + valid[count / 2]) * 0.5
        }
    }

    public static func measure(
        z16: UnsafePointer<UInt16>?,
        z16StrideBytes: Int,
        width: Int,
        height: Int,
        depthScale: Float,
        landmarks: [LandmarkPoint],
        intrinsics: CameraIntrinsics? = nil,
        detail: LipDepthDetail = .face,
        landmarksHeld: Bool = false,
        hostMonotonicNs: UInt64,
        hasPose: Bool = false,
        yawDeg: Float = 0,
        pitchDeg: Float = 0,
        rollDeg: Float = 0,
        minDepthM: Float = defaultMinDepthM,
        maxDepthM: Float = defaultMaxDepthM,
        minValidLipCount: Int = defaultMinValidLipCount,
        minValidCheekCount: Int = defaultMinValidCheekCount
    ) -> LipDepthFrameSample {
        let validPose = hasPose && !landmarksHeld
        let poseYaw: Float? = validPose && yawDeg.isFinite ? yawDeg : nil
        let posePitch: Float? = validPose && pitchDeg.isFinite ? pitchDeg : nil
        let poseRoll: Float? = validPose && rollDeg.isFinite ? rollDeg : nil

        guard let z16, landmarks.count > 425, !landmarksHeld else {
            return LipDepthFrameSample(
                hostMonotonicNs: hostMonotonicNs,
                protrusionMM: nil,
                medianLipZM: nil,
                medianCheekZM: nil,
                validLipCount: 0,
                validCheekCount: 0,
                validLandmarkRatio: 0,
                samplingPoints: [],
                yawDeg: poseYaw,
                pitchDeg: posePitch,
                rollDeg: poseRoll
            )
        }

        func depth(at point: LandmarkPoint) -> Float? {
            sampleDepth3x3Meters(
                z16: z16, z16StrideBytes: z16StrideBytes, width: width, height: height, depthScale: depthScale,
                normalizedX: point.x, normalizedY: point.y, minDepthM: minDepthM, maxDepthM: maxDepthM
            )
        }

        var xyz: [SIMD3<Float>?] = []
        if let camera = intrinsics, landmarks.count >= faceLandmarkCount,
           camera.width == width, camera.height == height, camera.fx.isFinite, camera.fx > 0,
           camera.fy.isFinite, camera.fy > 0, camera.ppx.isFinite, camera.ppy.isFinite
        {
            xyz = landmarks.prefix(faceLandmarkCount).map { point -> SIMD3<Float>? in
                guard let depthM = depth(at: point) else { return nil }
                let worldX = (point.x * Float(width) - camera.ppx) * depthM / camera.fx
                let worldY = (point.y * Float(height) - camera.ppy) * depthM / camera.fy
                return worldX.isFinite && worldY.isFinite ? SIMD3(worldX, worldY, depthM) : nil
            }
        }

        var points: [LipDepthSamplingPoint] = []
        points.reserveCapacity(totalLandmarkCount)
        func depths(_ indices: [Int], isCheek: Bool, near reference: Float? = nil) -> [Float] {
            indices.compactMap { index in
                let point = landmarks[index]
                var depthM = xyz.isEmpty ? depth(at: point) : xyz[index]?.z
                if let reference, let value = depthM, abs(value - reference) > faceToleranceM {
                    depthM = nil
                    if !xyz.isEmpty { xyz[index] = nil }
                }
                points.append(LipDepthSamplingPoint(x: point.x, y: point.y, isCheek: isCheek, depthM: depthM))
                return depthM
            }
        }
        let lipDepths = depths(outerLipIndices, isCheek: false)
        let lipMedian = median(lipDepths)
        let cheekDepths = depths(cheekIndices, isCheek: true, near: lipMedian)
        let cheeks = points.suffix(cheekIndices.count).map(\.depthM)
        let bilateral = (cheeks[0] != nil || cheeks[2] != nil) && (cheeks[1] != nil || cheeks[3] != nil)
        let validLipCount = lipDepths.count
        let validCheekCount = cheekDepths.count
        let validLandmarkRatio = Double(validLipCount + validCheekCount) / Double(totalLandmarkCount)

        let medianLipZM = lipMedian.map(Double.init)
        let medianCheekZM = median(cheekDepths).map(Double.init)
        let protrusionMM: Double? = if validLipCount >= minValidLipCount,
                                       validCheekCount >= minValidCheekCount, bilateral,
                                       let lipZ = medianLipZM,
                                       let cheekZ = medianCheekZM
        {
            (cheekZ - lipZ) * 1000.0
        } else {
            nil
        }

        return LipDepthFrameSample(
            hostMonotonicNs: hostMonotonicNs,
            protrusionMM: protrusionMM,
            medianLipZM: medianLipZM,
            medianCheekZM: medianCheekZM,
            validLipCount: validLipCount,
            validCheekCount: validCheekCount,
            validLandmarkRatio: validLandmarkRatio,
            samplingPoints: points,
            landmarks3D: xyz,
            expressionLandmarks: detail == .blendshapes ? landmarks.map {
                SIMD2($0.x * Float(width), $0.y * Float(height))
            } : [],
            segmentation: detail == .mask || detail == .segmentation ? segment(
                landmarks, size: (width, height), z16: z16, stride: z16StrideBytes,
                scale: depthScale, lipZ: medianLipZM, limits: (minDepthM, maxDepthM)
            ) : [],
            yawDeg: poseYaw,
            pitchDeg: posePitch,
            rollDeg: poseRoll
        )
    }

    private static func segment(
        _ landmarks: [LandmarkPoint], size: (Int, Int), z16: UnsafePointer<UInt16>, stride: Int,
        scale: Float, lipZ: Double?, limits: (Float, Float)
    ) -> [UInt8] {
        let (width, height) = size
        let (minDepthM, maxDepthM) = limits
        guard let lipZ, width > 0, height > 0, stride >= width * 2 else { return [] }
        func contour(_ indices: [Int]) -> [CGPoint] {
            indices.map {
                CGPoint(x: CGFloat(landmarks[$0].x) * CGFloat(width), y: CGFloat(landmarks[$0].y) * CGFloat(height))
            }
        }
        let outer = contour(outerLipIndices), inner = contour(innerLipIndices)
        guard (outer + inner).allSatisfy({ $0.x.isFinite && $0.y.isFinite }) else { return [] }
        let path = CGMutablePath()
        path.addLines(between: outer)
        let box = path.boundingBoxOfPath
        let side = max(box.width, box.height) * 1.4
        guard side >= 2, side <= CGFloat(max(width, height)) else { return [] }
        let origin = CGPoint(x: box.midX - side / 2, y: box.midY - side / 2)
        let step = side / CGFloat(maskSide)
        var labels = [UInt8](repeating: Region.skin.rawValue, count: maskSide * maskSide)
        labels.withUnsafeMutableBytes { pixels in
            guard let context = CGContext(
                data: pixels.baseAddress, width: maskSide, height: maskSide, bitsPerComponent: 8,
                bytesPerRow: maskSide, space: CGColorSpaceCreateDeviceGray(), bitmapInfo: 0
            ) else { return }
            context.setShouldAntialias(false)
            context.scaleBy(x: 1 / step, y: 1 / step)
            context.translateBy(x: -origin.x, y: -origin.y)
            for (polygon, region) in [(outer, Region.lip), (inner, .opening)] {
                context.setFillColor(gray: CGFloat(region.rawValue) / 255, alpha: 1)
                context.addLines(between: polygon)
                context.fillPath()
            }
        }
        let base = UnsafeRawPointer(z16)
        for rowIndex in 0 ..< maskSide {
            let pixelY = origin.y + (CGFloat(rowIndex) + 0.5) * step
            for column in 0 ..< maskSide {
                let index = rowIndex * maskSide + column
                let pixelX = origin.x + (CGFloat(column) + 0.5) * step
                guard pixelX >= 0, pixelX < CGFloat(width), pixelY >= 0, pixelY < CGFloat(height) else {
                    labels[index] = Region.invalid.rawValue
                    continue
                }
                let row = base.advanced(by: Int(pixelY) * stride).assumingMemoryBound(to: UInt16.self)
                let depthM = Float(row[Int(pixelX)]) * scale
                if depthM == 0 {
                    labels[index] = Region.invalid.rawValue
                } else if depthM < minDepthM || depthM > maxDepthM || abs(depthM - Float(lipZ)) > faceToleranceM {
                    labels[index] = Region.background.rawValue
                }
            }
        }
        return labels
    }

    static func median(_ values: [Float]) -> Float? {
        guard !values.isEmpty else { return nil }
        let sorted = values.sorted()
        let mid = sorted.count / 2
        if sorted.count.isMultiple(of: 2) {
            return 0.5 * (sorted[mid - 1] + sorted[mid])
        }
        return sorted[mid]
    }
}

public struct LipDepthWindowPoint: Sendable, Equatable {
    public let hostMonotonicNs: UInt64
    public let rawProtrusionMM: Double?
    public let smoothedProtrusionMM: Double?
    public let rawDisplacementMM: Double?
    public let smoothedDisplacementMM: Double?
    public let headDepthMM: Double?
    public let yawDeg: Float?
    public let pitchDeg: Float?
    public let rollDeg: Float?

    public init(
        hostMonotonicNs: UInt64,
        rawProtrusionMM: Double?,
        smoothedProtrusionMM: Double?,
        rawDisplacementMM: Double?,
        smoothedDisplacementMM: Double?,
        headDepthMM: Double?,
        yawDeg: Float?,
        pitchDeg: Float?,
        rollDeg: Float?
    ) {
        self.hostMonotonicNs = hostMonotonicNs
        self.rawProtrusionMM = rawProtrusionMM
        self.smoothedProtrusionMM = smoothedProtrusionMM
        self.rawDisplacementMM = rawDisplacementMM
        self.smoothedDisplacementMM = smoothedDisplacementMM
        self.headDepthMM = headDepthMM
        self.yawDeg = yawDeg
        self.pitchDeg = pitchDeg
        self.rollDeg = rollDeg
    }
}

public struct LipDepthMetricsSummary: Sendable, Equatable {
    public let latestRawProtrusionMM: Double?
    public let latestRawDisplacementMM: Double?
    public let latestSmoothedDisplacementMM: Double?
    public let neutralBaselineMM: Double?
    public let calibratedBaselineSDMM: Double?
    public let rollingSDMM: Double?
    public let baselineSDMM: Double?
    public let amplitudeMM: Double?
    public let snr: Double?
    public let validFramePercent: Double
    public let validLandmarkPercent: Double
    public let headDepthMM: Double?
    public let yawDeg: Float?
    public let pitchDeg: Float?
    public let rollDeg: Float?
    public let headTranslationRangeMM: Double?
    public let headYawRangeDeg: Double?
    public let headPitchRangeDeg: Double?
    public let headMotionInterferenceMM: Double?
    public let peakAbsDisplacementMM: Double?
    public let translationSensitivityMMPer10Cm: Double?
    public let rotationSensitivityMMPer10Deg: Double?
    public let isCalibrating: Bool
    public let calibrationCollected: Int
    public let calibrationTarget: Int
    public let isCalibrated: Bool
    public let sampleCount: Int
}

public final class LipDepthWindowTracker {
    public static let windowDurationNs: UInt64 = 10_000_000_000
    public static let maxBufferedSamples = 512
    public static let emaTauSec = 0.12
    private static let emaGapResetSec = 0.25

    private struct Entry {
        let hostMonotonicNs: UInt64
        let rawProtrusionMM: Double?
        let smoothedProtrusionMM: Double?
        let validLandmarkRatio: Double
        let headDepthMM: Double?
        let yawDeg: Float?
        let pitchDeg: Float?
        let rollDeg: Float?
    }

    private var entries: [Entry] = []
    private var emaProtrusionMM: Double?
    private var neutralBaselineMM: Double?
    private var calibratedBaselineSDMM: Double?
    package private(set) var isCalibrating = false
    private var calibrationSamples: [Double] = []
    private var calibrationTarget = 0
    private var isCalibrated = false

    public init() {}

    public func startCalibration(targetValidFrames: Int = 50) {
        reset()
        calibrationTarget = max(1, targetValidFrames)
        calibrationSamples.reserveCapacity(calibrationTarget)
        isCalibrating = true
    }

    public func reset() {
        entries.removeAll(keepingCapacity: true)
        emaProtrusionMM = nil
        neutralBaselineMM = nil
        calibratedBaselineSDMM = nil
        isCalibrating = false
        calibrationSamples.removeAll(keepingCapacity: true)
        calibrationTarget = 0
        isCalibrated = false
    }

    public func append(_ sample: LipDepthFrameSample) {
        if let lastNs = entries.last?.hostMonotonicNs, sample.hostMonotonicNs < lastNs {
            emaProtrusionMM = nil
            entries.removeAll(keepingCapacity: true)
        }

        let raw = sample.protrusionMM.flatMap { $0.isFinite ? $0 : nil }
        let smoothed: Double?
        if let raw {
            if let prevEma = emaProtrusionMM, let prevNs = entries.last?.hostMonotonicNs {
                let elapsed = sample.hostMonotonicNs > prevNs
                    ? Double(sample.hostMonotonicNs - prevNs) / 1e9
                    : 0.0
                if elapsed > Self.emaGapResetSec || elapsed <= 0 {
                    emaProtrusionMM = raw
                } else {
                    let alpha = 1.0 - exp(-elapsed / Self.emaTauSec)
                    emaProtrusionMM = alpha * raw + (1.0 - alpha) * prevEma
                }
            } else {
                emaProtrusionMM = raw
            }
            smoothed = emaProtrusionMM
        } else {
            emaProtrusionMM = nil
            smoothed = nil
        }

        if isCalibrating, let raw {
            calibrationSamples.append(raw)
            if calibrationSamples.count >= calibrationTarget {
                let mean = calibrationSamples.reduce(0.0, +) / Double(calibrationSamples.count)
                neutralBaselineMM = mean
                calibratedBaselineSDMM = Self.sampleStdDev(calibrationSamples) ?? 0.0
                isCalibrating = false
                isCalibrated = true
            }
        }

        let headDepthMM = sample.medianCheekZM.flatMap { $0.isFinite ? $0 * 1000.0 : nil }
        entries.append(Entry(
            hostMonotonicNs: sample.hostMonotonicNs,
            rawProtrusionMM: raw,
            smoothedProtrusionMM: smoothed,
            validLandmarkRatio: sample.validLandmarkRatio,
            headDepthMM: headDepthMM,
            yawDeg: sample.yawDeg,
            pitchDeg: sample.pitchDeg,
            rollDeg: sample.rollDeg
        ))

        entries.removeAll {
            $0.hostMonotonicNs <= sample.hostMonotonicNs
                && (sample.hostMonotonicNs - $0.hostMonotonicNs) > Self.windowDurationNs
        }
        if entries.count > Self.maxBufferedSamples {
            entries.removeFirst(entries.count - Self.maxBufferedSamples)
        }
    }

    public var series: [LipDepthWindowPoint] {
        let baseline = neutralBaselineMM ?? 0.0
        return entries.map { entry in
            LipDepthWindowPoint(
                hostMonotonicNs: entry.hostMonotonicNs,
                rawProtrusionMM: entry.rawProtrusionMM,
                smoothedProtrusionMM: entry.smoothedProtrusionMM,
                rawDisplacementMM: entry.rawProtrusionMM.map { $0 - baseline },
                smoothedDisplacementMM: entry.smoothedProtrusionMM.map { $0 - baseline },
                headDepthMM: entry.headDepthMM,
                yawDeg: entry.yawDeg,
                pitchDeg: entry.pitchDeg,
                rollDeg: entry.rollDeg
            )
        }
    }

    public var summary: LipDepthMetricsSummary {
        let baseline = neutralBaselineMM ?? 0.0
        let latest = entries.last
        let latestRaw = latest?.rawProtrusionMM
        let latestRawDisp = latestRaw.map { $0 - baseline }
        let latestSmoothedDisp = latest?.smoothedProtrusionMM.map { $0 - baseline }

        let validRawDisp = entries.compactMap { $0.rawProtrusionMM.map { $0 - baseline } }
        let validSmoothedDisp = entries.compactMap { $0.smoothedProtrusionMM.map { $0 - baseline } }

        let rollingSD = Self.sampleStdDev(validRawDisp)
        let baselineSD = calibratedBaselineSDMM ?? rollingSD

        let ampSource = validSmoothedDisp.count >= 2 ? validSmoothedDisp : validRawDisp
        let amplitudeMM: Double? = if ampSource.count >= 2,
                                      let minVal = ampSource.min(),
                                      let maxVal = ampSource.max()
        {
            maxVal - minVal
        } else {
            nil
        }

        let snr: Double? = if let amp = amplitudeMM, let deviation = calibratedBaselineSDMM, deviation > 1e-6 {
            amp / deviation
        } else {
            nil
        }

        let total = entries.count
        let validFramePercent = total > 0 ? 100.0 * Double(validRawDisp.count) / Double(total) : 0.0
        let validLandmarkPercent = total > 0
            ? (entries.reduce(0.0) { $0 + $1.validLandmarkRatio } / Double(total)) * 100.0
            : 0.0

        let headDepths = entries.compactMap(\.headDepthMM)
        let yaws = entries.compactMap { $0.yawDeg.map(Double.init) }
        let pitches = entries.compactMap { $0.pitchDeg.map(Double.init) }

        let headTranslationRangeMM = Self.range(headDepths)
        let headYawRangeDeg = Self.range(yaws)
        let headPitchRangeDeg = Self.range(pitches)

        let headMotionInterferenceMM: Double?
        if validRawDisp.count >= 20 {
            let sorted = validRawDisp.sorted()
            headMotionInterferenceMM = Self.percentile(sorted, 0.95) - Self.percentile(sorted, 0.05)
        } else {
            headMotionInterferenceMM = Self.range(validRawDisp)
        }

        let peakAbsDisplacementMM = validRawDisp.map(\.magnitude).max()

        func slope(minimumRange: Double, axis: (Entry) -> Double?) -> Double? {
            let pairs = entries.compactMap { entry -> (x: Double, y: Double)? in
                guard let position = axis(entry), let raw = entry.rawProtrusionMM else { return nil }
                return (position, raw - baseline)
            }
            guard let span = Self.range(pairs.map(\.x)), span >= minimumRange else { return nil }
            return Self.olsSlope(pairs)
        }

        let translation = slope(minimumRange: 20) { $0.headDepthMM }
        let yaw = slope(minimumRange: 5) { $0.yawDeg.map(Double.init) }
        let pitch = slope(minimumRange: 5) { $0.pitchDeg.map(Double.init) }
        let rotation = [yaw, pitch].compactMap { $0?.magnitude }.max()

        return LipDepthMetricsSummary(
            latestRawProtrusionMM: latestRaw,
            latestRawDisplacementMM: latestRawDisp,
            latestSmoothedDisplacementMM: latestSmoothedDisp,
            neutralBaselineMM: neutralBaselineMM,
            calibratedBaselineSDMM: calibratedBaselineSDMM,
            rollingSDMM: rollingSD,
            baselineSDMM: baselineSD,
            amplitudeMM: amplitudeMM,
            snr: snr,
            validFramePercent: validFramePercent,
            validLandmarkPercent: validLandmarkPercent,
            headDepthMM: latest?.headDepthMM,
            yawDeg: latest?.yawDeg,
            pitchDeg: latest?.pitchDeg,
            rollDeg: latest?.rollDeg,
            headTranslationRangeMM: headTranslationRangeMM,
            headYawRangeDeg: headYawRangeDeg,
            headPitchRangeDeg: headPitchRangeDeg,
            headMotionInterferenceMM: headMotionInterferenceMM,
            peakAbsDisplacementMM: peakAbsDisplacementMM,
            translationSensitivityMMPer10Cm: translation.map { $0 * 100 },
            rotationSensitivityMMPer10Deg: rotation.map { $0 * 10 },
            isCalibrating: isCalibrating,
            calibrationCollected: calibrationSamples.count,
            calibrationTarget: calibrationTarget,
            isCalibrated: isCalibrated,
            sampleCount: total
        )
    }

    private static func sampleStdDev(_ values: [Double]) -> Double? {
        guard values.count >= 2 else { return nil }
        let count = Double(values.count)
        let mean = values.reduce(0.0, +) / count
        let sumSq = values.reduce(0.0) { acc, value in
            let deviation = value - mean
            return acc + deviation * deviation
        }
        return sqrt(max(0.0, sumSq / Double(values.count - 1)))
    }

    private static func range(_ values: [Double]) -> Double? {
        guard values.count >= 2, let minVal = values.min(), let maxVal = values.max() else { return nil }
        return maxVal - minVal
    }

    private static func percentile(_ sorted: [Double], _ fraction: Double) -> Double {
        let pos = fraction * Double(sorted.count - 1)
        let lower = Int(floor(pos))
        let upper = Int(ceil(pos))
        let frac = pos - Double(lower)
        return sorted[lower] + frac * (sorted[upper] - sorted[lower])
    }

    private static func olsSlope(_ pairs: [(x: Double, y: Double)]) -> Double? {
        guard pairs.count >= 10 else { return nil }
        let count = Double(pairs.count)
        let meanX = pairs.reduce(0.0) { $0 + $1.x } / count
        let meanY = pairs.reduce(0.0) { $0 + $1.y } / count
        var varX = 0.0
        var covXY = 0.0
        for pair in pairs {
            let deltaX = pair.x - meanX
            varX += deltaX * deltaX
            covXY += deltaX * (pair.y - meanY)
        }
        guard varX > 1e-9 else { return nil }
        return covXY / varX
    }
}
