import Accelerate
import AvsrMouthPipeline
import CoreVideo
import Foundation
import Vision

public enum MouthTrackingStatus: Sendable, Equatable {
    case tracked
    case fallback(missedFrames: Int)
    case lost
}

public struct MouthCropResult: Sendable {
    public let normalized88x88: [Float]
    public let grayscale88x88: [UInt8]
    public let quadOverlayPx: [(x: Double, y: Double)]?
    public let status: MouthTrackingStatus
    public let frameWidth: Int
    public let frameHeight: Int
}

/// Vision 3-anchor mouth detector backed by `AvsrMouthPipeline.MouthGeometryEngine`.
public final class MouthCropper {
    /// Exact lower-face coordinates from 20words_mean_face.npy (256x256 canvas) used by CAvsrMouthMath.
    private static let meanAnchors: [(x: Double, y: Double)] = [
        (107.168, 157.196), (152.193, 156.987), (128.870, 137.303)
    ]
    private static let meanMouthCenter = (x: 129.313, y: 157.823)
    private static let meanAnchorCentroid = (
        x: (107.168 + 152.193 + 128.870) / 3.0,
        y: (157.196 + 156.987 + 137.303) / 3.0
    )

    static let neutralNormalized = [Float](repeating: 0, count: VideoPreprocessor.cropPixels)
    static let neutralGrayscale = [UInt8](
        repeating: UInt8((VideoPreprocessor.imageMean * 255.0).rounded()),
        count: VideoPreprocessor.cropPixels
    )

    public let maxFallbackFrames: Int
    private let geometry: MouthGeometryEngine
    private let landmarkRequest = VNDetectFaceLandmarksRequest()
    private var lastAnchors: [LandmarkPoint]?
    private var missedFrames = 0
    private var rgbBuffer: [UInt8] = []

    public init(anchorEmaTauSec: Float = 0.06, maxFallbackFrames: Int = 12) {
        self.maxFallbackFrames = maxFallbackFrames
        var config = AvsrPipelineConfig()
        config.anchorEmaTauSec = anchorEmaTauSec
        geometry = MouthGeometryEngine(config: config)
    }

    public func reset() {
        lastAnchors = nil
        missedFrames = 0
        geometry.reset()
    }

    static func canonicalAnchors(
        centerX: Double, centerY: Double, sideLength: Double = Double(VideoPreprocessor.cropSize),
        rollRadians: Double = 0, frameWidth: Int, frameHeight: Int
    ) -> [LandmarkPoint] {
        let scale = sideLength / Double(VideoPreprocessor.cropSize)
        let cosR = cos(rollRadians), sinR = sin(rollRadians)
        let width = Double(max(frameWidth, 1)), height = Double(max(frameHeight, 1))
        return meanAnchors.map { anchor in
            let offX = anchor.x - meanMouthCenter.x, offY = anchor.y - meanMouthCenter.y
            return LandmarkPoint(
                x: Float((centerX + (offX * cosR - offY * sinR) * scale) / width),
                y: Float((centerY + (offX * sinR + offY * cosR) * scale) / height)
            )
        }
    }

    public func updateAnchors(
        _ detected: [LandmarkPoint]?
    ) -> (anchors: [LandmarkPoint]?, status: MouthTrackingStatus) {
        if let detected, detected.count == 3 {
            if let prev = lastAnchors, prev.count == 3 {
                let deltaX = Double(0.5 * (detected[0].x + detected[1].x - prev[0].x - prev[1].x))
                let deltaY = Double(0.5 * (detected[0].y + detected[1].y - prev[0].y - prev[1].y))
                if hypot(deltaX, deltaY) > 0.35 { geometry.reset() }
            }
            lastAnchors = detected
            missedFrames = 0
            return (detected, .tracked)
        }
        missedFrames += 1
        if let prev = lastAnchors, missedFrames <= maxFallbackFrames {
            return (prev, .fallback(missedFrames: missedFrames))
        }
        reset()
        return (nil, .lost)
    }

    public func detectAnchors(in pixelBuffer: CVPixelBuffer) -> [LandmarkPoint]? {
        let width = Double(CVPixelBufferGetWidth(pixelBuffer))
        let height = Double(CVPixelBufferGetHeight(pixelBuffer))
        guard width > 0, height > 0 else { return nil }
        let handler = VNImageRequestHandler(cvPixelBuffer: pixelBuffer, orientation: .up, options: [:])
        guard (try? handler.perform([landmarkRequest])) != nil,
              let observation = landmarkRequest.results?.max(by: {
                  $0.boundingBox.width * $0.boundingBox.height < $1.boundingBox.width * $1.boundingBox.height
              }), let landmarks = observation.landmarks else { return nil }
        return Self.extractAnchors(from: landmarks, observation: observation, width: width, height: height)
    }

    private static func extractAnchors(
        from landmarks: VNFaceLandmarks2D, observation: VNFaceObservation, width: Double, height: Double
    ) -> [LandmarkPoint]? {
        let imageSize = CGSize(width: width, height: height)
        func pixels(_ region: VNFaceLandmarkRegion2D) -> [(x: Double, y: Double)] {
            region.pointsInImage(imageSize: imageSize).map { (x: Double($0.x), y: height - Double($0.y)) }
        }
        func centroid(_ points: [(x: Double, y: Double)]) -> (x: Double, y: Double)? {
            guard !points.isEmpty else { return nil }
            let inv = 1.0 / Double(points.count)
            return (points.reduce(0.0) { $0 + $1.x } * inv, points.reduce(0.0) { $0 + $1.y } * inv)
        }
        guard let lips = landmarks.outerLips.map(pixels), lips.count >= 2 else { return nil }
        let roll: Double
        if let leftEye = landmarks.leftEye.flatMap({ centroid(pixels($0)) }),
           let rightEye = landmarks.rightEye.flatMap({ centroid(pixels($0)) }),
           hypot(rightEye.x - leftEye.x, rightEye.y - leftEye.y) > 8.0
        {
            let (first, second) = leftEye.x <= rightEye.x ? (leftEye, rightEye) : (rightEye, leftEye)
            roll = atan2(second.y - first.y, second.x - first.x)
        } else {
            roll = -(observation.roll?.doubleValue ?? 0.0)
        }
        let axisX = (x: cos(roll), y: sin(roll)), axisY = (x: -sin(roll), y: cos(roll))
        let mouthLeft = lips.min { $0.x * axisX.x + $0.y * axisX.y < $1.x * axisX.x + $1.y * axisX.y }!
        let mouthRight = lips.max { $0.x * axisX.x + $0.y * axisX.y < $1.x * axisX.x + $1.y * axisX.y }!
        let nosePoints = (landmarks.noseCrest ?? landmarks.nose).map(pixels) ?? []
        let noseTip = nosePoints.max { $0.x * axisY.x + $0.y * axisY.y < $1.x * axisY.x + $1.y * axisY.y } ?? {
            let chord = hypot(mouthRight.x - mouthLeft.x, mouthRight.y - mouthLeft.y)
            return (
                0.5 * (mouthLeft.x + mouthRight.x) - 0.45 * chord * axisY.x,
                0.5 * (mouthLeft.y + mouthRight.y) - 0.45 * chord * axisY.y
            )
        }()
        return [mouthLeft, mouthRight, noseTip].map {
            LandmarkPoint(x: Float($0.x / width), y: Float($0.y / height))
        }
    }

    public func crop(
        pixelBuffer: CVPixelBuffer,
        anchors: [LandmarkPoint],
        dtSec: Float = 0.04,
        status: MouthTrackingStatus = .tracked,
        includePreview: Bool = true
    ) -> MouthCropResult {
        let width = CVPixelBufferGetWidth(pixelBuffer), height = CVPixelBufferGetHeight(pixelBuffer)
        let neutral = MouthCropResult(
            normalized88x88: Self.neutralNormalized, grayscale88x88: includePreview ? Self.neutralGrayscale : [],
            quadOverlayPx: nil, status: status, frameWidth: width, frameHeight: height
        )
        guard anchors.count == 3,
              CVPixelBufferGetPixelFormatType(pixelBuffer) == kCVPixelFormatType_32BGRA,
              CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly) == kCVReturnSuccess else { return neutral }
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(pixelBuffer) else { return neutral }

        let rgbStride = width * 3
        if rgbBuffer.count != rgbStride * height { rgbBuffer = [UInt8](repeating: 0, count: rgbStride * height) }
        var source = vImage_Buffer(
            data: base, height: vImagePixelCount(height), width: vImagePixelCount(width),
            rowBytes: CVPixelBufferGetBytesPerRow(pixelBuffer)
        )
        let output = rgbBuffer.withUnsafeMutableBytes { rgbBytes -> MouthGeometryOutput? in
            var dest = vImage_Buffer(
                data: rgbBytes.baseAddress, height: vImagePixelCount(height), width: vImagePixelCount(width),
                rowBytes: rgbStride
            )
            guard vImageConvert_BGRA8888toRGB888(&source, &dest, vImage_Flags(kvImageNoFlags)) == kvImageNoError,
                  let rgbPtr = rgbBytes.baseAddress?.assumingMemoryBound(to: UInt8.self) else { return nil }
            return geometry.process(
                rgb: rgbPtr, width: width, height: height, rgbStride: rgbStride,
                z16: nil, z16StrideBytes: 0, depthScale: 0, intrinsics: nil, landmarks: anchors, dtSec: dtSec
            )
        }
        guard let output, output.result.has_roi != 0, output.result.scale_2d > 1e-4 else { return neutral }
        return MouthCropResult(
            normalized88x88: output.tensor88x88,
            grayscale88x88: includePreview ? VideoPreprocessor.centerCrop(output.roi96x96Gray) : [],
            quadOverlayPx: includePreview ? Self.quadCorners(from: output) : nil,
            status: status, frameWidth: width, frameHeight: height
        )
    }

    private static func quadCorners(from output: MouthGeometryOutput) -> [(x: Double, y: Double)] {
        let smoothed = output.result.smoothed_anchors_px
        let srcMeanX = Double(smoothed.0 + smoothed.2 + smoothed.4) / 3.0
        let srcMeanY = Double(smoothed.1 + smoothed.3 + smoothed.5) / 3.0
        let theta = Double(output.result.roll_deg) * .pi / 180.0
        let cosT = cos(theta), sinT = sin(theta), invScale = 1.0 / Double(output.result.scale_2d)
        let corners: [(Double, Double)] = [(-44, -44), (44, -44), (44, 44), (-44, 44)]
        return corners.map { corner in
            let localX = meanMouthCenter.x + corner.0 - meanAnchorCentroid.x
            let localY = meanMouthCenter.y + corner.1 - meanAnchorCentroid.y
            return (
                x: srcMeanX + (cosT * localX + sinT * localY) * invScale,
                y: srcMeanY + (-sinT * localX + cosT * localY) * invScale
            )
        }
    }

    public func process(pixelBuffer: CVPixelBuffer, includePreview: Bool = true) -> MouthCropResult {
        process(pixelBuffer, detected: detectAnchors(in: pixelBuffer), includePreview: includePreview)
    }

    func process(
        _ buffer: CVPixelBuffer, detector: AcceleratedFaceLandmarkDetector,
        timestampNs: UInt64, includePreview: Bool
    ) throws -> (MouthCropResult, Float?) {
        let points = try detector.detect(buffer, timestampNs: timestampNs)
        let anchors = points.count == LipDepthSampler.faceLandmarkCount ? [points[61], points[291], points[4]] : nil
        let crop = process(buffer, detected: anchors, includePreview: includePreview)
        let relativeZ = LipDepthSampler.mediaPipeZ(points, width: crop.frameWidth, height: crop.frameHeight)
        return (crop, crop.status == .tracked ? relativeZ : nil)
    }

    private func process(
        _ pixelBuffer: CVPixelBuffer, detected: [LandmarkPoint]?, includePreview: Bool
    ) -> MouthCropResult {
        let (anchors, status) = updateAnchors(detected)
        guard let anchors else {
            return MouthCropResult(
                normalized88x88: Self.neutralNormalized, grayscale88x88: includePreview ? Self.neutralGrayscale : [],
                quadOverlayPx: nil,
                status: status, frameWidth: CVPixelBufferGetWidth(pixelBuffer),
                frameHeight: CVPixelBufferGetHeight(pixelBuffer)
            )
        }
        return crop(pixelBuffer: pixelBuffer, anchors: anchors, dtSec: status == .tracked ? 0.04 : 0,
                    status: status, includePreview: includePreview)
    }
}
