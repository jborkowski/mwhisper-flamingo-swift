import CoreVideo
import Foundation
import Vision

/// Square, roll-aligned mouth region of interest in top-down pixel coordinates (`y = 0` at top).
public struct MouthROI: Sendable, Equatable {
    public let centerX: Double
    public let centerY: Double
    public let sideLength: Double
    public let rollRadians: Double

    public init(centerX: Double, centerY: Double, sideLength: Double, rollRadians: Double) {
        self.centerX = centerX
        self.centerY = centerY
        self.sideLength = sideLength
        self.rollRadians = rollRadians
    }

    /// Returns `[topLeft, topRight, bottomRight, bottomLeft]` in top-down pixel coordinates.
    public func corners() -> [(x: Double, y: Double)] {
        let cosR = cos(rollRadians)
        let sinR = sin(rollRadians)
        let half = sideLength * 0.5
        let local: [(Double, Double)] = [
            (-half, -half),
            (half, -half),
            (half, half),
            (-half, half),
        ]
        return local.map { (u, v) in
            (
                x: centerX + u * cosR - v * sinR,
                y: centerY + u * sinR + v * cosR
            )
        }
    }
}

public enum MouthTrackingStatus: Sendable, Equatable {
    case tracked
    case fallback(missedFrames: Int)
    case lost
}

public struct MouthCropResult: Sendable {
    public let normalized88x88: [Float]
    public let grayscale88x88: [UInt8]
    public let roi: MouthROI?
    public let status: MouthTrackingStatus
    public let frameWidth: Int
    public let frameHeight: Int
}

/// Vision face-landmark mouth tracker and roll-aligned `88x88` grayscale cropper.
public final class MouthCropper {
    public let positionAlpha: Double
    public let sizeAlpha: Double
    public let rollAlpha: Double
    public let maxFallbackFrames: Int

    private var smoothedROI: MouthROI?
    private var missedFrames: Int = 0

    private static let neutralNormalized = [Float](repeating: 0, count: VideoPreprocessor.cropPixels)
    private static let neutralGrayscale = [UInt8](
        repeating: UInt8((VideoPreprocessor.imageMean * 255.0).rounded()),
        count: VideoPreprocessor.cropPixels
    )

    public init(
        positionAlpha: Double = 0.45,
        sizeAlpha: Double = 0.35,
        rollAlpha: Double = 0.35,
        maxFallbackFrames: Int = 12
    ) {
        self.positionAlpha = positionAlpha
        self.sizeAlpha = sizeAlpha
        self.rollAlpha = rollAlpha
        self.maxFallbackFrames = maxFallbackFrames
    }

    public func reset() {
        smoothedROI = nil
        missedFrames = 0
    }

    /// Updates temporal smoothing and short-drop fallback state with an optional new detection.
    public func updateState(detectedROI: MouthROI?) -> (roi: MouthROI?, status: MouthTrackingStatus) {
        if let detected = detectedROI {
            missedFrames = 0
            if let prev = smoothedROI {
                let jump = hypot(detected.centerX - prev.centerX, detected.centerY - prev.centerY)
                if jump <= 0.75 * prev.sideLength {
                    let cx = prev.centerX + positionAlpha * (detected.centerX - prev.centerX)
                    let cy = prev.centerY + positionAlpha * (detected.centerY - prev.centerY)
                    let side = prev.sideLength + sizeAlpha * (detected.sideLength - prev.sideLength)
                    let deltaRoll = atan2(
                        sin(detected.rollRadians - prev.rollRadians),
                        cos(detected.rollRadians - prev.rollRadians)
                    )
                    let roll = prev.rollRadians + rollAlpha * deltaRoll
                    smoothedROI = MouthROI(centerX: cx, centerY: cy, sideLength: side, rollRadians: roll)
                } else {
                    smoothedROI = detected
                }
            } else {
                smoothedROI = detected
            }
            return (smoothedROI, .tracked)
        }

        missedFrames += 1
        if let prev = smoothedROI, missedFrames <= maxFallbackFrames {
            return (prev, .fallback(missedFrames: missedFrames))
        }
        smoothedROI = nil
        return (nil, .lost)
    }

    /// Detects the largest face's mouth ROI using Vision landmarks in top-down pixel coordinates.
    public func detectMouthROI(in pixelBuffer: CVPixelBuffer) -> MouthROI? {
        let width = Double(CVPixelBufferGetWidth(pixelBuffer))
        let height = Double(CVPixelBufferGetHeight(pixelBuffer))
        guard width > 0, height > 0 else { return nil }

        let request = VNDetectFaceLandmarksRequest()
        let handler = VNImageRequestHandler(cvPixelBuffer: pixelBuffer, orientation: .up, options: [:])
        do {
            try handler.perform([request])
        } catch {
            return nil
        }

        guard let observations = request.results, !observations.isEmpty else {
            return nil
        }

        guard let observation = observations.max(by: {
            $0.boundingBox.width * $0.boundingBox.height < $1.boundingBox.width * $1.boundingBox.height
        }) else {
            return nil
        }

        let box = observation.boundingBox
        guard let landmarks = observation.landmarks else {
            return nil
        }

        func toTopDownPixels(_ region: VNFaceLandmarkRegion2D) -> [(x: Double, y: Double)] {
            region.normalizedPoints.map { p in
                let nx = Double(box.origin.x) + Double(p.x) * Double(box.size.width)
                let ny = Double(box.origin.y) + Double(p.y) * Double(box.size.height)
                return (x: nx * width, y: (1.0 - ny) * height)
            }
        }

        func centroid(_ pts: [(x: Double, y: Double)]) -> (x: Double, y: Double)? {
            guard !pts.isEmpty else { return nil }
            let inv = 1.0 / Double(pts.count)
            var sx = 0.0
            var sy = 0.0
            for p in pts {
                sx += p.x
                sy += p.y
            }
            return (x: sx * inv, y: sy * inv)
        }

        let lipPoints = landmarks.outerLips.map(toTopDownPixels) ?? []
        let cx: Double
        let cy: Double
        var mouthWidth = 0.0

        if let mouthCenter = centroid(lipPoints) {
            cx = mouthCenter.x
            cy = mouthCenter.y
            for i in 0..<lipPoints.count {
                for j in (i + 1)..<lipPoints.count {
                    let d = hypot(lipPoints[j].x - lipPoints[i].x, lipPoints[j].y - lipPoints[i].y)
                    if d > mouthWidth { mouthWidth = d }
                }
            }
        } else {
            cx = (Double(box.origin.x) + 0.5 * Double(box.size.width)) * width
            cy = (1.0 - (Double(box.origin.y) + 0.28 * Double(box.size.height))) * height
            mouthWidth = 0.35 * Double(box.size.width) * width
        }

        let maxRoll = Double.pi / 3.0
        let leftEyeCenter = landmarks.leftEye.flatMap { centroid(toTopDownPixels($0)) }
        let rightEyeCenter = landmarks.rightEye.flatMap { centroid(toTopDownPixels($0)) }

        let roll: Double
        let sideLength: Double

        if let le = leftEyeCenter, let re = rightEyeCenter {
            let eyeDist = hypot(re.x - le.x, re.y - le.y)
            if eyeDist > 8.0 {
                let (p1, p2) = le.x <= re.x ? (le, re) : (re, le)
                let rawRoll = atan2(p2.y - p1.y, p2.x - p1.x)
                roll = max(-maxRoll, min(maxRoll, rawRoll))
                sideLength = max(1.45 * eyeDist, 1.55 * mouthWidth, 44.0)
            } else {
                let rawRoll = -(observation.roll?.doubleValue ?? 0.0)
                roll = max(-maxRoll, min(maxRoll, rawRoll))
                sideLength = max(1.8 * mouthWidth, 0.55 * Double(box.size.width) * width, 44.0)
            }
        } else {
            let rawRoll = -(observation.roll?.doubleValue ?? 0.0)
            roll = max(-maxRoll, min(maxRoll, rawRoll))
            sideLength = max(1.8 * mouthWidth, 0.55 * Double(box.size.width) * width, 44.0)
        }

        return MouthROI(centerX: cx, centerY: cy, sideLength: sideLength, rollRadians: roll)
    }

    /// Bilinearly samples a roll-aligned `88x88` BT.601 grayscale crop from a `32BGRA` pixel buffer
    /// and normalizes it identically to `VideoPreprocessor`.
    public static func crop(
        pixelBuffer: CVPixelBuffer,
        roi: MouthROI
    ) -> (normalized88x88: [Float], grayscale88x88: [UInt8]) {
        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }

        let width = CVPixelBufferGetWidth(pixelBuffer)
        let height = CVPixelBufferGetHeight(pixelBuffer)
        let bytesPerRow = CVPixelBufferGetBytesPerRow(pixelBuffer)
        guard width > 0, height > 0,
              let basePtr = CVPixelBufferGetBaseAddress(pixelBuffer)?.assumingMemoryBound(to: UInt8.self)
        else {
            return (neutralNormalized, neutralGrayscale)
        }

        let size = VideoPreprocessor.cropSize
        let count = VideoPreprocessor.cropPixels
        var normalized = [Float](repeating: 0, count: count)
        var grayscale = [UInt8](repeating: 0, count: count)

        let cosR = cos(roi.rollRadians)
        let sinR = sin(roi.rollRadians)
        let scale = roi.sideLength / Double(size)
        let halfSize = Double(size) * 0.5
        let maxX = Double(width - 1)
        let maxY = Double(height - 1)
        let inv255: Float = 1.0 / 255.0
        let invStd: Float = 1.0 / VideoPreprocessor.imageStd
        let mean = VideoPreprocessor.imageMean

        for oy in 0..<size {
            let v = (Double(oy) + 0.5 - halfSize) * scale
            let rowOffset = oy * size
            for ox in 0..<size {
                let u = (Double(ox) + 0.5 - halfSize) * scale
                let sx = max(0.0, min(maxX, roi.centerX + u * cosR - v * sinR))
                let sy = max(0.0, min(maxY, roi.centerY + u * sinR + v * cosR))

                let x0 = Int(floor(sx))
                let y0 = Int(floor(sy))
                let x1 = min(x0 + 1, width - 1)
                let y1 = min(y0 + 1, height - 1)
                let fx = Float(sx - Double(x0))
                let fy = Float(sy - Double(y0))
                let w00 = (1.0 - fx) * (1.0 - fy)
                let w10 = fx * (1.0 - fy)
                let w01 = (1.0 - fx) * fy
                let w11 = fx * fy

                let row0 = basePtr.advanced(by: y0 * bytesPerRow)
                let row1 = basePtr.advanced(by: y1 * bytesPerRow)
                let p00 = row0.advanced(by: x0 * 4)
                let p10 = row0.advanced(by: x1 * 4)
                let p01 = row1.advanced(by: x0 * 4)
                let p11 = row1.advanced(by: x1 * 4)

                let b = w00 * Float(p00[0]) + w10 * Float(p10[0]) + w01 * Float(p01[0]) + w11 * Float(p11[0])
                let g = w00 * Float(p00[1]) + w10 * Float(p10[1]) + w01 * Float(p01[1]) + w11 * Float(p11[1])
                let r = w00 * Float(p00[2]) + w10 * Float(p10[2]) + w01 * Float(p01[2]) + w11 * Float(p11[2])

                let gray = max(0.0, min(255.0, (0.114 * b + 0.587 * g + 0.299 * r).rounded()))
                let idx = rowOffset + ox
                grayscale[idx] = UInt8(gray)
                normalized[idx] = (gray * inv255 - mean) * invStd
            }
        }

        return (normalized, grayscale)
    }

    /// Runs landmark detection, temporal smoothing/fallback, and `88x88` normalized mouth cropping.
    public func process(pixelBuffer: CVPixelBuffer) -> MouthCropResult {
        let width = CVPixelBufferGetWidth(pixelBuffer)
        let height = CVPixelBufferGetHeight(pixelBuffer)
        let detected = detectMouthROI(in: pixelBuffer)
        let (roi, status) = updateState(detectedROI: detected)

        if let roi {
            let (norm, gray) = Self.crop(pixelBuffer: pixelBuffer, roi: roi)
            return MouthCropResult(
                normalized88x88: norm,
                grayscale88x88: gray,
                roi: roi,
                status: status,
                frameWidth: width,
                frameHeight: height
            )
        }

        return MouthCropResult(
            normalized88x88: Self.neutralNormalized,
            grayscale88x88: Self.neutralGrayscale,
            roi: nil,
            status: status,
            frameWidth: width,
            frameHeight: height
        )
    }
}
