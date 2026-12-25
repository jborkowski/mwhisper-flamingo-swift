import AvsrMouthPipeline
import Foundation
@testable import mwhisper
@testable import MWhisperFlamingo
import XCTest

final class LipDepthSpikeTests: XCTestCase {
    // MARK: - Helpers

    private func withZ16Buffer(
        width: Int,
        height: Int,
        rowStrideBytes: Int? = nil,
        fill: UInt16 = 0,
        _ configure: ((UnsafeMutablePointer<UInt16>, Int) -> Void)? = nil,
        body: (UnsafePointer<UInt16>, Int) throws -> Void
    ) rethrows {
        let strideBytes = rowStrideBytes ?? (width * MemoryLayout<UInt16>.stride)
        let strideElements = strideBytes / MemoryLayout<UInt16>.stride
        precondition(strideBytes >= width * MemoryLayout<UInt16>.stride)
        precondition(strideBytes % MemoryLayout<UInt16>.stride == 0)

        var buffer = [UInt16](repeating: fill, count: strideElements * height)
        try buffer.withUnsafeMutableBufferPointer { ptr in
            let base = ptr.baseAddress!
            configure?(base, strideElements)
            try body(UnsafePointer(base), strideBytes)
        }
    }

    private func makeLandmarks(
        count: Int = 478,
        lipCoord: (x: Float, y: Float) = (0.5, 0.5),
        cheekCoord: (x: Float, y: Float) = (0.2, 0.2)
    ) -> [LandmarkPoint] {
        var landmarks = [LandmarkPoint](repeating: LandmarkPoint(x: 0.1, y: 0.1, z: 0), count: count)
        for idx in LipDepthSampler.outerLipIndices where idx < count {
            landmarks[idx] = LandmarkPoint(x: lipCoord.x, y: lipCoord.y, z: 0)
        }
        for idx in LipDepthSampler.cheekIndices where idx < count {
            landmarks[idx] = LandmarkPoint(x: cheekCoord.x, y: cheekCoord.y, z: 0)
        }
        return landmarks
    }

    // MARK: - 1. Landmark Index Contracts

    func testExactMediaPipeLandmarkIndices() {
        let expectedLip = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146]
        let expectedCheek = [50, 280, 205, 425]

        XCTAssertEqual(LipDepthSampler.outerLipIndices, expectedLip)
        XCTAssertEqual(LipDepthSampler.outerLipIndices.count, 20)
        XCTAssertEqual(LipDepthSampler.cheekIndices, expectedCheek)
        XCTAssertEqual(LipDepthSampler.cheekIndices.count, 4)
        XCTAssertEqual(LipDepthSampler.totalLandmarkCount, 24)
        XCTAssertEqual(Set(LipDepthSampler.outerLipIndices).count, 20)
        XCTAssertEqual(Set(LipDepthSampler.cheekIndices).count, 4)
        XCTAssertTrue(Set(LipDepthSampler.outerLipIndices).isDisjoint(with: Set(LipDepthSampler.cheekIndices)))
    }

    // MARK: - 2. 3x3 Median Depth Sampling & Rejection

    func testSampleDepth3x3ComputesOddAndEvenMediansWithDepthScaleAndStride() throws {
        // 10x10 frame with extra 8-byte row padding (stride = 28 bytes).
        try withZ16Buffer(width: 10, height: 10, rowStrideBytes: 28, fill: 0, { buf, strideElems in
            // 3x3 centered at (5, 5): 5 valid pixels [500, 510, 520, 540, 600], plus invalid 0/out-of-range.
            let patch: [(dx: Int, dy: Int, val: UInt16)] = [
                (-1, -1, 0), (0, -1, 600), (1, -1, 10),     // 10 * 0.001 = 0.01m (< 0.05m min)
                (-1, 0, 500), (0, 0, 520), (1, 0, 510),
                (-1, 1, 6000), (0, 1, 540), (1, 1, 0),      // 6000 * 0.001 = 6.0m (> 5.0m max)
            ]
            for (dx, dy, val) in patch {
                buf[(5 + dy) * strideElems + (5 + dx)] = val
            }

            // 3x3 centered at (2, 2): 4 valid pixels [4000, 4200, 4600, 5000] at scale 0.0001 -> median 0.44m.
            buf[1 * strideElems + 1] = 4000
            buf[2 * strideElems + 2] = 5000
            buf[2 * strideElems + 3] = 4200
            buf[3 * strideElems + 1] = 4600
        }) { z16, strideBytes in
            let oddMedian = LipDepthSampler.sampleDepth3x3Meters(
                z16: z16, z16StrideBytes: strideBytes, width: 10, height: 10,
                depthScale: 0.001, normalizedX: 0.5, normalizedY: 0.5
            )
            XCTAssertEqual(try XCTUnwrap(oddMedian), 0.52, accuracy: 1e-5)

            let evenMedian = LipDepthSampler.sampleDepth3x3Meters(
                z16: z16, z16StrideBytes: strideBytes, width: 10, height: 10,
                depthScale: 0.0001, normalizedX: 0.2, normalizedY: 0.2
            )
            XCTAssertEqual(try XCTUnwrap(evenMedian), 0.44, accuracy: 1e-5)
        }
    }

    func testSampleDepth3x3HandlesEdgesAndRejectsOutOfBoundsAndInvalidInputs() throws {
        try withZ16Buffer(width: 10, height: 10, fill: 0, { buf, strideElems in
            // Top-left corner (0,0) has 4 in-bounds neighbors: (0,0), (1,0), (0,1), (1,1).
            buf[0 * strideElems + 0] = 600
            buf[0 * strideElems + 1] = 620
            buf[1 * strideElems + 0] = 640
            buf[1 * strideElems + 1] = 0
            // Bottom-right valid cell (9,9) has 1 valid pixel.
            buf[9 * strideElems + 9] = 750
        }) { z16, strideBytes in
            // Edge neighborhood clamps neighbor offsets to frame bounds, not center coordinates.
            let corner = LipDepthSampler.sampleDepth3x3Meters(
                z16: z16, z16StrideBytes: strideBytes, width: 10, height: 10,
                depthScale: 0.001, normalizedX: 0.0, normalizedY: 0.0
            )
            XCTAssertEqual(try XCTUnwrap(corner), 0.62, accuracy: 1e-5)

            let bottomRight = LipDepthSampler.sampleDepth3x3Meters(
                z16: z16, z16StrideBytes: strideBytes, width: 10, height: 10,
                depthScale: 0.001, normalizedX: 0.9, normalizedY: 0.9
            )
            XCTAssertEqual(try XCTUnwrap(bottomRight), 0.75, accuracy: 1e-5)

            // Out-of-bounds centers must return nil (never clamp onto edge pixels).
            let oobCoords: [(Float, Float)] = [
                (-0.1, 0.0), (0.0, -0.1), (1.0, 0.5), (0.5, 1.0), (0.99, 0.99),
                (.nan, 0.5), (0.5, .infinity), (-.infinity, 0.5)
            ]
            for (nx, ny) in oobCoords {
                XCTAssertNil(
                    LipDepthSampler.sampleDepth3x3Meters(
                        z16: z16, z16StrideBytes: strideBytes, width: 10, height: 10,
                        depthScale: 0.001, normalizedX: nx, normalizedY: ny
                    ),
                    "Expected nil for coordinate (\(nx), \(ny))"
                )
            }

            // Invalid pointer, dimensions, stride, or scale.
            XCTAssertNil(LipDepthSampler.sampleDepth3x3Meters(
                z16: nil, z16StrideBytes: strideBytes, width: 10, height: 10,
                depthScale: 0.001, normalizedX: 0.0, normalizedY: 0.0
            ))
            XCTAssertNil(LipDepthSampler.sampleDepth3x3Meters(
                z16: z16, z16StrideBytes: 18, width: 10, height: 10,
                depthScale: 0.001, normalizedX: 0.0, normalizedY: 0.0
            ))
            XCTAssertNil(LipDepthSampler.sampleDepth3x3Meters(
                z16: z16, z16StrideBytes: strideBytes, width: 0, height: 10,
                depthScale: 0.001, normalizedX: 0.0, normalizedY: 0.0
            ))
            for badScale: Float in [0, -0.001, .nan, .infinity] {
                XCTAssertNil(LipDepthSampler.sampleDepth3x3Meters(
                    z16: z16, z16StrideBytes: strideBytes, width: 10, height: 10,
                    depthScale: badScale, normalizedX: 0.0, normalizedY: 0.0
                ))
            }
        }
    }

    // MARK: - 3. Protrusion Math, Rejection & Head-Translation Invariance

    func testMeasureProtrusionSignScaleAndHeadTranslationInvariance() throws {
        let landmarks = makeLandmarks(lipCoord: (0.5, 0.5), cheekCoord: (0.2, 0.2))
        let width = 20
        let height = 20

        func runMeasure(lipRaw: UInt16, cheekRaw: UInt16, scale: Float) -> LipDepthFrameSample {
            var measured: LipDepthFrameSample!
            withZ16Buffer(width: width, height: height, fill: 0, { buf, strideElems in
                for dy in -1...1 {
                    for dx in -1...1 {
                        buf[(10 + dy) * strideElems + (10 + dx)] = lipRaw
                        buf[(4 + dy) * strideElems + (4 + dx)] = cheekRaw
                    }
                }
            }) { z16, strideBytes in
                measured = LipDepthSampler.measure(
                    z16: z16, z16StrideBytes: strideBytes, width: width, height: height,
                    depthScale: scale, landmarks: landmarks, hostMonotonicNs: 1_000_000_000,
                    hasPose: true, yawDeg: 4.5, pitchDeg: -2.0, rollDeg: 1.0
                )
            }
            return measured
        }

        // Protruded lips: cheek = 600mm, lip = 582mm -> +18mm.
        let forward = runMeasure(lipRaw: 5820, cheekRaw: 6000, scale: 0.0001)
        XCTAssertEqual(try XCTUnwrap(forward.protrusionMM), 18.0, accuracy: 1e-3)
        XCTAssertEqual(try XCTUnwrap(forward.medianLipZM), 0.582, accuracy: 1e-5)
        XCTAssertEqual(try XCTUnwrap(forward.medianCheekZM), 0.600, accuracy: 1e-5)
        XCTAssertEqual(forward.validLipCount, 20)
        XCTAssertEqual(forward.validCheekCount, 4)
        XCTAssertEqual(forward.validLandmarkRatio, 1.0, accuracy: 1e-6)
        XCTAssertEqual(forward.samplingPoints.count, 24)
        XCTAssertEqual(forward.yawDeg, 4.5)

        // Retracted lips: cheek = 600mm, lip = 606mm -> -6mm.
        let retracted = runMeasure(lipRaw: 6060, cheekRaw: 6000, scale: 0.0001)
        XCTAssertEqual(try XCTUnwrap(retracted.protrusionMM), -6.0, accuracy: 1e-3)

        // Head-translation invariance: shift both lip and cheek +200mm further away.
        let shifted = runMeasure(lipRaw: 7820, cheekRaw: 8000, scale: 0.0001)
        XCTAssertEqual(
            try XCTUnwrap(shifted.protrusionMM),
            try XCTUnwrap(forward.protrusionMM),
            accuracy: 1e-3
        )
        let shiftedCheek = try XCTUnwrap(shifted.medianCheekZM)
        let forwardCheek = try XCTUnwrap(forward.medianCheekZM)
        XCTAssertEqual(shiftedCheek - forwardCheek, 0.200, accuracy: 1e-5)
    }

    func testMeasureRejectsInvalidFramesWithoutSubstitutingZero() {
        let landmarks = makeLandmarks(lipCoord: (0.5, 0.5), cheekCoord: (0.2, 0.2))

        withZ16Buffer(width: 20, height: 20, fill: 600) { z16, strideBytes in
            // Missing Z16.
            let noDepth = LipDepthSampler.measure(
                z16: nil, z16StrideBytes: strideBytes, width: 20, height: 20,
                depthScale: 0.001, landmarks: landmarks, hostMonotonicNs: 100
            )
            XCTAssertNil(noDepth.protrusionMM)
            XCTAssertEqual(noDepth.validLandmarkRatio, 0)
            XCTAssertTrue(noDepth.samplingPoints.isEmpty)

            // Held landmarks from dropout must be rejected and suppress pose.
            let held = LipDepthSampler.measure(
                z16: z16, z16StrideBytes: strideBytes, width: 20, height: 20,
                depthScale: 0.001, landmarks: landmarks, landmarksHeld: true,
                hostMonotonicNs: 200, hasPose: true, yawDeg: 10, pitchDeg: 5, rollDeg: 2
            )
            XCTAssertNil(held.protrusionMM)
            XCTAssertNil(held.yawDeg)
            XCTAssertNil(held.pitchDeg)
            XCTAssertNil(held.rollDeg)

            // Insufficient landmark count (<= 425).
            let shortLandmarks = Array(landmarks.prefix(425))
            let tooFew = LipDepthSampler.measure(
                z16: z16, z16StrideBytes: strideBytes, width: 20, height: 20,
                depthScale: 0.001, landmarks: shortLandmarks, hostMonotonicNs: 300
            )
            XCTAssertNil(tooFew.protrusionMM)
        }

        // Below minimum valid cheek count threshold: only 1 valid cheek (threshold 2).
        var partialLandmarks = makeLandmarks(lipCoord: (0.5, 0.5), cheekCoord: (0.2, 0.2))
        for idx in LipDepthSampler.cheekIndices.dropFirst() {
            partialLandmarks[idx] = LandmarkPoint(x: 0.9, y: 0.9, z: 0) // lands on 0 depth
        }
        withZ16Buffer(width: 20, height: 20, fill: 0, { buf, strideElems in
            buf[10 * strideElems + 10] = 580
            buf[4 * strideElems + 4] = 600
        }) { z16, strideBytes in
            let belowThreshold = LipDepthSampler.measure(
                z16: z16, z16StrideBytes: strideBytes, width: 20, height: 20,
                depthScale: 0.001, landmarks: partialLandmarks, hostMonotonicNs: 400
            )
            XCTAssertEqual(belowThreshold.validLipCount, 20)
            XCTAssertEqual(belowThreshold.validCheekCount, 1)
            XCTAssertNil(belowThreshold.protrusionMM)
        }
    }

    // MARK: - 4. LipDepthWindowTracker

    func testCalibrationSmoothingAndGapHandling() throws {
        let tracker = LipDepthWindowTracker()
        tracker.startCalibration(targetValidFrames: 4)

        let dtNs: UInt64 = 40_000_000 // 25 Hz
        // Interleave invalid frames during calibration; tracker must ignore them and wait for 4 valid frames.
        let inputs: [(ns: UInt64, prot: Double?)] = [
            (0 * dtNs, 10.0),
            (1 * dtNs, nil),
            (2 * dtNs, 12.0),
            (3 * dtNs, 14.0),
            (4 * dtNs, nil),
            (5 * dtNs, 16.0), // completes calibration: mean = 13.0, SD = sqrt(20/3)
        ]
        for item in inputs {
            tracker.append(LipDepthFrameSample(hostMonotonicNs: item.ns, protrusionMM: item.prot, medianCheekZM: 0.6))
        }

        let summaryAfterCal = tracker.summary
        XCTAssertTrue(summaryAfterCal.isCalibrated)
        XCTAssertFalse(summaryAfterCal.isCalibrating)
        XCTAssertEqual(try XCTUnwrap(summaryAfterCal.neutralBaselineMM), 13.0, accuracy: 1e-6)
        XCTAssertEqual(try XCTUnwrap(summaryAfterCal.calibratedBaselineSDMM), sqrt(20.0 / 3.0), accuracy: 1e-6)

        // Calibration updates displacement relative to baseline without introducing a step transient in EMA.
        let seriesAfterCal = tracker.series
        XCTAssertEqual(try XCTUnwrap(seriesAfterCal[0].rawDisplacementMM), -3.0, accuracy: 1e-6)
        XCTAssertEqual(try XCTUnwrap(seriesAfterCal[0].smoothedDisplacementMM), -3.0, accuracy: 1e-6)
        XCTAssertNil(seriesAfterCal[1].rawDisplacementMM)
        XCTAssertNil(seriesAfterCal[1].smoothedDisplacementMM)
        // After an invalid nil frame, the next valid frame snaps EMA directly to raw (no zero decay/bridging).
        XCTAssertEqual(try XCTUnwrap(seriesAfterCal[2].smoothedProtrusionMM), 12.0, accuracy: 1e-6)
        XCTAssertEqual(try XCTUnwrap(seriesAfterCal[5].smoothedProtrusionMM), 16.0, accuracy: 1e-6)

        // Next valid frame within <= 0.25s smooths via EMA.
        let t6 = 6 * dtNs
        tracker.append(LipDepthFrameSample(hostMonotonicNs: t6, protrusionMM: 23.0, medianCheekZM: 0.6))
        let alpha = 1.0 - exp(-0.04 / LipDepthWindowTracker.emaTauSec)
        let expectedEma6 = alpha * 23.0 + (1.0 - alpha) * 16.0
        XCTAssertEqual(try XCTUnwrap(tracker.series.last?.rawProtrusionMM), 23.0, accuracy: 1e-6)
        XCTAssertEqual(try XCTUnwrap(tracker.series.last?.smoothedProtrusionMM), expectedEma6, accuracy: 1e-6)
        XCTAssertEqual(try XCTUnwrap(tracker.series.last?.smoothedDisplacementMM), expectedEma6 - 13.0, accuracy: 1e-6)

        // Gap > 0.25s snaps EMA cleanly to the new valid frame.
        let t7 = t6 + 300_000_000
        tracker.append(LipDepthFrameSample(hostMonotonicNs: t7, protrusionMM: 15.0, medianCheekZM: 0.6))
        XCTAssertEqual(try XCTUnwrap(tracker.series.last?.smoothedProtrusionMM), 15.0, accuracy: 1e-6)
    }

    func testBoundedTenSecondStorageNonMonotonicResetAndClear() throws {
        let tracker = LipDepthWindowTracker()

        // 10s pruning: t = 0s, 5s, 10.5s -> t = 0s must be pruned.
        tracker.append(LipDepthFrameSample(hostMonotonicNs: 0, protrusionMM: 5.0))
        tracker.append(LipDepthFrameSample(hostMonotonicNs: 5_000_000_000, protrusionMM: 6.0))
        tracker.append(LipDepthFrameSample(hostMonotonicNs: 10_500_000_000, protrusionMM: 7.0))
        XCTAssertEqual(tracker.series.map(\.hostMonotonicNs), [5_000_000_000, 10_500_000_000])

        // Non-monotonic timestamp resets prior buffer and EMA cleanly.
        tracker.append(LipDepthFrameSample(hostMonotonicNs: 1_000_000_000, protrusionMM: 20.0))
        XCTAssertEqual(tracker.series.count, 1)
        XCTAssertEqual(try XCTUnwrap(tracker.series.first?.smoothedProtrusionMM), 20.0, accuracy: 1e-6)

        // Enforce maxBufferedSamples (512) inside a <10s window.
        let baseNs: UInt64 = 2_000_000_000
        for i in 0..<600 {
            tracker.append(LipDepthFrameSample(
                hostMonotonicNs: baseNs + UInt64(i) * 10_000_000, // 6 seconds total
                protrusionMM: Double(i)
            ))
        }
        XCTAssertEqual(tracker.series.count, LipDepthWindowTracker.maxBufferedSamples)
        XCTAssertEqual(tracker.series.first?.rawProtrusionMM, Double(600 - 512))
        XCTAssertEqual(tracker.series.last?.rawProtrusionMM, 599.0)

        // Full reset clears entries and calibration.
        tracker.startCalibration(targetValidFrames: 2)
        tracker.append(LipDepthFrameSample(hostMonotonicNs: baseNs + 7_000_000_000, protrusionMM: 10.0))
        tracker.append(LipDepthFrameSample(hostMonotonicNs: baseNs + 7_040_000_000, protrusionMM: 12.0))
        XCTAssertTrue(tracker.summary.isCalibrated)
        tracker.reset()
        XCTAssertTrue(tracker.series.isEmpty)
        XCTAssertFalse(tracker.summary.isCalibrated)
        XCTAssertNil(tracker.summary.neutralBaselineMM)
        XCTAssertEqual(tracker.summary.sampleCount, 0)
    }

    func testSummaryMetricsAmplitudeSNRHeadMotionAndSensitivities() throws {
        let tracker = LipDepthWindowTracker()
        tracker.startCalibration(targetValidFrames: 2)
        tracker.append(LipDepthFrameSample(hostMonotonicNs: 0, protrusionMM: 9.0, medianCheekZM: 0.50, yawDeg: -10, pitchDeg: 0))
        tracker.append(LipDepthFrameSample(hostMonotonicNs: 40_000_000, protrusionMM: 11.0, medianCheekZM: 0.50, yawDeg: -10, pitchDeg: 0))
        // Calibrated baseline = 10.0, baseline SD = sqrt(2)

        tracker.reset()
        // Feed 12 frames spanning 220mm head Z translation, 22 deg yaw, and linear protrusion coupling + 1 invalid frame.
        // Protrusion = 10.0 + 0.01 * (headZ - 500) + 0.2 * yaw -> 1mm/10cm translation, 2mm/10deg yaw when isolated,
        // so construct two separate trackers to verify exact OLS slopes independently.
        let zTracker = LipDepthWindowTracker()
        for i in 0..<11 {
            let zMM = 500.0 + Double(i) * 20.0 // 500..700 (range 200mm)
            let prot = 10.0 + 0.005 * (zMM - 500.0) // +0.5 mm per 100mm (10cm)
            zTracker.append(LipDepthFrameSample(
                hostMonotonicNs: UInt64(i) * 40_000_000,
                protrusionMM: prot,
                medianCheekZM: zMM / 1000.0,
                validLipCount: 15,
                validCheekCount: 3,
                validLandmarkRatio: 18.0 / 24.0
            ))
        }
        // Add 1 invalid frame with 50% landmarks.
        zTracker.append(LipDepthFrameSample(
            hostMonotonicNs: 11 * 40_000_000,
            protrusionMM: nil,
            medianCheekZM: nil,
            validLipCount: 12,
            validCheekCount: 0,
            validLandmarkRatio: 0.5
        ))

        let zSummary = zTracker.summary
        XCTAssertEqual(try XCTUnwrap(zSummary.headTranslationRangeMM), 200.0, accuracy: 1e-6)
        XCTAssertEqual(try XCTUnwrap(zSummary.translationSensitivityMMPer10Cm), 0.5, accuracy: 1e-5)
        XCTAssertEqual(zSummary.validFramePercent, 100.0 * 11.0 / 12.0, accuracy: 1e-5)
        let expectedLandmarkPct = ((11.0 * (18.0 / 24.0) + 0.5) / 12.0) * 100.0
        XCTAssertEqual(zSummary.validLandmarkPercent, expectedLandmarkPct, accuracy: 1e-5)
        XCTAssertGreaterThan(try XCTUnwrap(zSummary.headMotionInterferenceMM), 0.0)

        let rotTracker = LipDepthWindowTracker()
        rotTracker.startCalibration(targetValidFrames: 2)
        rotTracker.append(LipDepthFrameSample(hostMonotonicNs: 0, protrusionMM: 9.0, medianCheekZM: 0.6))
        rotTracker.append(LipDepthFrameSample(hostMonotonicNs: 40_000_000, protrusionMM: 11.0, medianCheekZM: 0.6))
        for i in 0..<10 {
            let yaw = Float(-10 + i * 2) // -10..+8 (range 18 deg)
            let prot = 10.0 + 0.25 * Double(yaw) // 2.5mm per 10 deg
            rotTracker.append(LipDepthFrameSample(
                hostMonotonicNs: 340_000_000 + UInt64(i) * 40_000_000,
                protrusionMM: prot,
                medianCheekZM: 0.6,
                yawDeg: yaw,
                pitchDeg: 0
            ))
        }
        let rotSummary = rotTracker.summary
        XCTAssertEqual(try XCTUnwrap(rotSummary.baselineSDMM), sqrt(2.0), accuracy: 1e-6)
        let amp = try XCTUnwrap(rotSummary.amplitudeMM)
        XCTAssertGreaterThan(amp, 2.0)
        XCTAssertEqual(try XCTUnwrap(rotSummary.snr), amp / sqrt(2.0), accuracy: 1e-6)
        XCTAssertEqual(try XCTUnwrap(rotSummary.headYawRangeDeg), 18.0, accuracy: 1e-4)
        XCTAssertEqual(try XCTUnwrap(rotSummary.rotationSensitivityMMPer10Deg), 2.5, accuracy: 1e-5)
    }

    // MARK: - 5. CLI & Isolation Contracts

    func testCLILipDepthAndD435FlagsAndValidation() throws {
        let defaultLive = try Live.parse([])
        XCTAssertFalse(defaultLive.d435)
        XCTAssertFalse(defaultLive.lipDepth)

        let spikeLive = try Live.parse(["--d435", "--lip-depth"])
        XCTAssertTrue(spikeLive.d435)
        XCTAssertTrue(spikeLive.lipDepth)

        let explicitD435Cam = try Live.parse(["--d435", "--lip-depth", "--camera", "Intel RealSense D435i"])
        XCTAssertEqual(explicitD435Cam.camera, "Intel RealSense D435i")

        XCTAssertThrowsError(try Live.parse(["--d435", "--camera", "FaceTime HD Camera"]))
        XCTAssertThrowsError(try Live.parse(["--lip-depth", "--camera", "FaceTime HD Camera"]))
    }

    func testIsolationDefaultsAndLiveRecognizerNone() {
        let config = LiveSessionConfig(weightsURL: URL(fileURLWithPath: "/tmp/unused"))
        XCTAssertFalse(config.lipDepthEnabled)

        let frame = LiveVideoFrame(
            cameraImage: nil,
            crop: MouthCropResult(
                normalized88x88: MouthCropper.neutralNormalized,
                grayscale88x88: MouthCropper.neutralGrayscale,
                quadOverlayPx: nil,
                status: .lost,
                frameWidth: 640,
                frameHeight: 480
            ),
            recordedFrameCount: 0,
            hostMonotonicNs: 0,
            poseSummary: nil,
            poseOk: nil,
            videoFPS: nil
        )
        XCTAssertNil(frame.lipDepth)

        let recognizer = LiveRecognizer.none
        XCTAssertTrue(recognizer.visualOnly)
        XCTAssertNil(recognizer.aneResEncoder)
        XCTAssertEqual(recognizer.loadReport.tensorCount, 0)
        XCTAssertEqual(recognizer.loadReport.totalParams, 0)
        XCTAssertThrowsError(try recognizer.decode(
            audio: [],
            video: [],
            options: DecodeOptions(language: "en", mode: .vsr)
        )) { error in
            guard case RecognitionError.noVideo = error else {
                return XCTFail("Expected RecognitionError.noVideo, got \(error)")
            }
        }
    }
}
