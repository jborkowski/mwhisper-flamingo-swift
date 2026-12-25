import MWhisperFlamingo
import SwiftUI

struct LipDepthView: View {
    let session: LiveWindowApp

    var body: some View {
        let metrics = session.lipDepthMetrics
        VStack(spacing: 10) {
            HStack(spacing: 10) {
                preview
                LipDepthInspector(session: session)
            }
            metricsGrid(metrics)
            chart(metrics)
            controls(metrics)
        }
        .padding(12)
        .frame(minWidth: 720, minHeight: 700)
    }

    var recordingPanel: some View {
        let metrics = session.lipDepthMetrics
        let value = formatSigned(metrics?.latestSmoothedDisplacementMM, suffix: " mm")
        return VStack(spacing: 4) {
            HStack {
                Label("Lips", systemImage: "circle.fill").foregroundStyle(.cyan)
                Label("Cheeks", systemImage: "diamond.fill").foregroundStyle(.yellow)
                Text(value).monospacedDigit()
                if metrics?.isCalibrated == true, let snr = metrics?.snr {
                    Text(String(format: "SNR %.1f×", snr)).monospacedDigit()
                }
                Text(adapterStatus).foregroundStyle(.secondary)
                Spacer()
                controls(metrics)
            }
            .font(.caption)
            .controlSize(.small)
            chart(metrics)
        }
    }

    private var adapterStatus: String {
        guard session.config.mode != .asr,
              session.controller.engine.hasAdapter(for: session.depthSource) else { return "Capture only" }
        return session.lipDepthMetrics?.isCalibrated == true ? "Adapter ready" : "Calibrate for adapter"
    }

    private var preview: some View {
        session.cameraPreview
            .frame(minHeight: 280)
            .clipShape(RoundedRectangle(cornerRadius: 8))
            .overlay(alignment: .topLeading) {
                statusBadge
                    .padding(8)
            }
            .overlay(alignment: .bottomLeading) {
                HStack(spacing: 10) {
                    Label("Lip (20)", systemImage: "circle.fill").foregroundStyle(.cyan)
                    Label("Cheek (4)", systemImage: "diamond.fill").foregroundStyle(.yellow)
                    Label("Invalid", systemImage: "circle").foregroundStyle(.red)
                }
                .font(.system(.caption2, design: .monospaced))
                .padding(.horizontal, 8)
                .padding(.vertical, 4)
                .background(.black.opacity(0.65), in: RoundedRectangle(cornerRadius: 6))
                .padding(8)
            }
    }

    static func samplingOverlay(_ frame: LiveVideoFrame) -> some View {
        let points = frame.lipDepth?.samplingPoints ?? []
        return Canvas { context, size in
            for point in points where point.position.x.isFinite && point.position.y.isFinite {
                let centerX = CGFloat(point.position.x) * size.width
                let centerY = CGFloat(point.position.y) * size.height
                let isValid = point.depthM != nil

                if point.isCheek {
                    let radius: CGFloat = 4.5
                    var diamond = Path()
                    diamond.move(to: CGPoint(x: centerX, y: centerY - radius))
                    diamond.addLine(to: CGPoint(x: centerX + radius, y: centerY))
                    diamond.addLine(to: CGPoint(x: centerX, y: centerY + radius))
                    diamond.addLine(to: CGPoint(x: centerX - radius, y: centerY))
                    diamond.closeSubpath()
                    if isValid {
                        context.fill(diamond, with: .color(.yellow))
                    } else {
                        context.stroke(diamond, with: .color(.red), lineWidth: 1.5)
                    }
                } else {
                    let radius: CGFloat = isValid ? 3.0 : 3.5
                    let circle = Path(ellipseIn: CGRect(
                        x: centerX - radius, y: centerY - radius, width: radius * 2, height: radius * 2
                    ))
                    if isValid {
                        context.fill(circle, with: .color(.cyan))
                    } else {
                        context.stroke(circle, with: .color(.red), lineWidth: 1.5)
                    }
                }
            }
        }
        .allowsHitTesting(false)
    }

    private var statusBadge: some View {
        let frame = session.frame
        let metrics = session.lipDepthMetrics
        let fpsText = frame?.videoFPS.map { String(format: "%.1f fps", $0) } ?? "— fps"
        let yaw = metrics?.yawDeg.map { String(format: "%+.0f°", $0) } ?? "—"
        let pitch = metrics?.pitchDeg.map { String(format: "%+.0f°", $0) } ?? "—"
        let roll = metrics?.rollDeg.map { String(format: "%+.0f°", $0) } ?? "—"
        let headZ = metrics?.headDepthMM.map { String(format: "%.1f cm", $0 / 10.0) } ?? "— cm"

        return VStack(alignment: .leading, spacing: 2) {
            HStack(spacing: 8) {
                Text(frame?.tracking ?? "Waiting").foregroundStyle(frame?.trackingColor ?? .gray)
                Text("·").foregroundStyle(.secondary)
                Text(fpsText).foregroundStyle(.white)
            }
            Text("yaw \(yaw)  pitch \(pitch)  roll \(roll)  Z \(headZ)")
                .foregroundStyle(.white.opacity(0.9))
        }
        .font(.system(.caption, design: .monospaced, weight: .semibold))
        .padding(.horizontal, 8)
        .padding(.vertical, 6)
        .background(.black.opacity(0.75), in: RoundedRectangle(cornerRadius: 6))
    }

    private func metricsGrid(_ metrics: LipDepthMetricsSummary?) -> some View {
        let hasSamples = (metrics?.sampleCount ?? 0) > 0
        let validFramesText = hasSamples ? formatMM(metrics?.validFramePercent, suffix: "%", decimals: 1) : "—"
        let validLandmarksText = hasSamples ? formatMM(metrics?.validLandmarkPercent, suffix: "%", decimals: 1) : "—"
        let dispText = "\(formatSigned(metrics?.latestRawDisplacementMM))"
            + " / \(formatSigned(metrics?.latestSmoothedDisplacementMM)) mm"
        let sdText = "cal \(formatMM(metrics?.calibratedBaselineSDMM)) / roll \(formatMM(metrics?.rollingSDMM)) mm"
        let headMotionText = "rng \(formatMM(metrics?.headMotionInterferenceMM))"
            + " / pk \(formatMM(metrics?.peakAbsDisplacementMM)) mm"
        let poseRangeText = "ΔZ \(formatMM(metrics?.headTranslationRangeMM, decimals: 0)) mm"
            + " · Δy \(formatDeg(metrics?.headYawRangeDeg)) / Δp \(formatDeg(metrics?.headPitchRangeDeg))"
        let sensText = "T \(formatMM(metrics?.translationSensitivityMMPer10Cm)) /10cm"
            + " · R \(formatMM(metrics?.rotationSensitivityMMPer10Deg)) /10°"

        return LazyVGrid(
            columns: [GridItem(.flexible()), GridItem(.flexible()), GridItem(.flexible()), GridItem(.flexible())],
            alignment: .leading,
            spacing: 6
        ) {
            metricCell("Protrusion (raw)", formatSigned(metrics?.latestRawProtrusionMM, suffix: " mm"))
            metricCell("Disp (raw / smooth)", dispText)
            metricCell("Neutral Baseline", formatMM(metrics?.neutralBaselineMM, suffix: " mm"))
            metricCell("Baseline SD", sdText)
            metricCell("Amplitude (10s)", formatMM(metrics?.amplitudeMM, suffix: " mm"))
            metricCell("SNR (amp / SD)", metrics?.snr.map { String(format: "%.1f×", $0) } ?? "—")
            metricCell("Valid Frames", validFramesText)
            metricCell("Valid Landmarks", validLandmarksText)
            metricCell("Head Interference", headMotionText)
            metricCell("Head Δ (10s)", poseRangeText)
            metricCell("Sensitivity", sensText)
            metricCell("Samples (10s)", hasSamples ? "\(metrics?.sampleCount ?? 0)" : "—")
        }
        .padding(8)
        .background(.quaternary, in: RoundedRectangle(cornerRadius: 8))
    }

    private func metricCell(_ title: String, _ value: String) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(title)
                .font(.system(.caption2, design: .monospaced))
                .foregroundStyle(.secondary)
                .lineLimit(1)
            Text(value)
                .font(.system(.caption, design: .monospaced, weight: .semibold))
                .lineLimit(1)
                .minimumScaleFactor(0.8)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }
}

private extension LipDepthView {
    func chart(_ metrics: LipDepthMetricsSummary?) -> some View {
        let series = session.lipDepthSeries
        let subtitle = (metrics?.isCalibrated == true)
            ? "Neutral-Relative Displacement (10s)"
            : "Raw / Smoothed Protrusion (10s — uncalibrated)"

        return VStack(alignment: .leading, spacing: 4) {
            HStack {
                Text(subtitle)
                    .font(.system(.caption, design: .monospaced, weight: .semibold))
                Spacer()
                HStack(spacing: 12) {
                    Label("Raw", systemImage: "line.diagonal").foregroundStyle(.cyan.opacity(0.6))
                    Label("Smoothed", systemImage: "line.diagonal").foregroundStyle(.cyan)
                }
                .font(.system(.caption2, design: .monospaced))
            }
            Canvas { context, size in
                drawChart(context: context, size: size, series: series)
            }
            .frame(height: session.config.lipDepthEnabled ? 170 : 76)
            .background(Color(white: 0.08), in: RoundedRectangle(cornerRadius: 6))
        }
    }

    func drawChart(context: GraphicsContext, size: CGSize, series: [LipDepthWindowPoint]) {
        let plot = CGRect(
            x: 46,
            y: 10,
            width: max(1, size.width - 58),
            height: max(1, size.height - 30)
        )

        let values = series.flatMap { [$0.rawDisplacementMM, $0.smoothedDisplacementMM] }
            .compactMap(\.self)
            .filter(\.isFinite)
        let rawMin = min(-5.0, (values.min() ?? 0.0) - 1.5)
        let rawMax = max(15.0, (values.max() ?? 0.0) + 1.5)
        let yMin = floor(rawMin)
        let yMax = ceil(rawMax)
        let ySpan = max(1.0, yMax - yMin)

        func yCoord(_ val: Double) -> CGFloat {
            let norm = (val - yMin) / ySpan
            return plot.maxY - CGFloat(norm) * plot.height
        }

        drawAxes(context, plot: plot, ticks: [yMin, 0, yMax], yCoord: yCoord)
        guard let latestNs = series.last?.hostMonotonicNs else {
            let waiting = Text("Waiting for samples…")
                .font(.system(.caption, design: .monospaced))
                .foregroundStyle(.secondary)
            context.draw(waiting, at: CGPoint(x: plot.midX, y: plot.midY))
            return
        }

        let points = series.compactMap { point -> (position: CGFloat, sample: LipDepthWindowPoint)? in
            guard point.hostMonotonicNs <= latestNs else { return nil }
            let age = Double(latestNs - point.hostMonotonicNs) / 1e9
            guard age <= 10.05 else { return nil }
            return (plot.maxX - CGFloat(age / 10) * plot.width, point)
        }
        for smoothed in [false, true] {
            let path = points.map { position, sample in
                let value = smoothed ? sample.smoothedDisplacementMM : sample.rawDisplacementMM
                return value.flatMap { $0.isFinite ? CGPoint(x: position, y: yCoord($0)) : nil }
            }
            drawSeries(path, in: context, smoothed: smoothed)
        }
    }

    private func drawAxes(
        _ context: GraphicsContext, plot: CGRect, ticks: [Double], yCoord: (Double) -> CGFloat
    ) {
        for tick in ticks {
            let tickY = yCoord(tick)
            var grid = Path()
            grid.move(to: CGPoint(x: plot.minX, y: tickY))
            grid.addLine(to: CGPoint(x: plot.maxX, y: tickY))
            let isZero = tick == 0.0
            context.stroke(
                grid,
                with: .color(isZero ? .white.opacity(0.45) : .white.opacity(0.12)),
                style: StrokeStyle(lineWidth: isZero ? 1.2 : 0.75, dash: isZero ? [4, 4] : [])
            )
            let label = Text(String(format: "%.0f", tick))
                .font(.system(size: 10, design: .monospaced))
                .foregroundStyle(isZero ? .white : .secondary)
            context.draw(label, at: CGPoint(x: plot.minX - 6, y: tickY), anchor: .trailing)
        }

        for sec in [-10.0, -5.0, 0.0] {
            let tickX = plot.minX + CGFloat((sec + 10.0) / 10.0) * plot.width
            var grid = Path()
            grid.move(to: CGPoint(x: tickX, y: plot.minY))
            grid.addLine(to: CGPoint(x: tickX, y: plot.maxY))
            context.stroke(grid, with: .color(.white.opacity(0.12)), lineWidth: 0.75)
            let anchor: UnitPoint = sec == -10.0 ? .topLeading : (sec == 0.0 ? .topTrailing : .top)
            let label = Text("\(Int(sec))s")
                .font(.system(size: 10, design: .monospaced))
                .foregroundStyle(.secondary)
            context.draw(label, at: CGPoint(x: tickX, y: plot.maxY + 3), anchor: anchor)
        }
    }

    private func drawSeries(_ points: [CGPoint?], in context: GraphicsContext, smoothed: Bool) {
        let color = Color.cyan.opacity(smoothed ? 1 : 0.45)
        let dotRadius: CGFloat = smoothed ? 2.5 : 1.75
        let lineWidth: CGFloat = smoothed ? 2.5 : 1.25
        var run: [CGPoint] = []

        func flushRun() {
            guard !run.isEmpty else { return }
            if run.count == 1 {
                let point = run[0]
                let dot = Path(ellipseIn: CGRect(
                    x: point.x - dotRadius, y: point.y - dotRadius, width: dotRadius * 2, height: dotRadius * 2
                ))
                context.fill(dot, with: .color(color))
            } else {
                var path = Path()
                path.addLines(run)
                let style = StrokeStyle(lineWidth: lineWidth, lineCap: .round, lineJoin: .round)
                context.stroke(path, with: .color(color), style: style)
            }
            run.removeAll(keepingCapacity: true)
        }

        for point in points {
            if let point {
                run.append(point)
            } else {
                flushRun()
            }
        }
        flushRun()
    }

    private func controls(_ metrics: LipDepthMetricsSummary?) -> some View {
        let isCalibrating = metrics?.isCalibrating == true
        let calibrateLabel = if isCalibrating, let metrics {
            "Calibrating \(metrics.calibrationCollected)/\(metrics.calibrationTarget)…"
        } else {
            "Calibrate Neutral (2s)"
        }

        return HStack {
            if session.config.lipDepthEnabled {
                Text(session.cameraName.isEmpty ? "Intel RealSense D435i" : session.cameraName)
                    .font(.system(.caption, design: .monospaced))
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
                Spacer()
            }
            Button(calibrateLabel) {
                session.calibrateLipDepthNeutral()
            }
            .disabled(isCalibrating || session.state != .idle)
            Button("Reset") {
                session.resetLipDepth()
            }
            .disabled(session.state != .idle)
        }
    }

    private func formatMM(_ value: Double?, suffix: String = "", decimals: Int = 2) -> String {
        guard let value, value.isFinite else { return "—" }
        return String(format: "%.\(decimals)f%@", value, suffix)
    }

    private func formatSigned(_ value: Double?, suffix: String = "") -> String {
        guard let value, value.isFinite else { return "—" }
        return String(format: "%+.2f%@", value, suffix)
    }

    private func formatDeg(_ value: Double?) -> String {
        guard let value, value.isFinite else { return "—" }
        return String(format: "%.1f°", value)
    }
}
