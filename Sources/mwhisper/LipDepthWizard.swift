import MWhisperFlamingo
import SwiftUI

@MainActor @Observable
final class LipDepthWizard {
    enum Step: Int {
        case capture = 1, review, dataset, training, results
    }

    static let prompts = [
        "I said see. I said Sue.",
        "I said tea. I said two.",
        "I said sheet. I said shoot.",
        "We wore blue shoes.",
        "She sees six seals."
    ]

    let restoreOverlay: Bool
    var stability = LipDepthStability()
    var step = Step.capture
    var reference = ""
    var message = ""
    struct Clip: Identifiable {
        let id: URL
        var take: LipDepthRecording
        var label: String {
            get { take.transcript ?? "" }
            set { take.transcript = newValue }
        }
    }

    var clips = [Clip]()
    var trial: LipDepthTrial?
    var saving = false
    var progress = ""
    var trainingTask: Task<Void, Never>?
    private var directory: URL?
    private(set) var promptIndex = 0

    init(restoreOverlay: Bool) {
        self.restoreOverlay = restoreOverlay
    }

    var prompt: String { Self.prompts[promptIndex] }
    var finished: Bool { promptIndex == Self.prompts.count }

    func review(_ recording: LipDepthRecording?) {
        guard let recording else {
            message = "Missing depth, frozen video or incomplete capture. Check tracking and repeat this line."
            return
        }
        reference = prompt
        message = recording.qualityIssue ?? ""
        step = .review
    }

    func save(_ session: LiveWindowApp) async {
        guard var recording = session.depthRecording, recording.qualityIssue == nil, !saving else { return }
        saving = true
        defer { saving = false }
        if directory == nil {
            guard let window = session.window else { return }
            let panel = NSOpenPanel()
            panel.canChooseDirectories = true
            panel.canCreateDirectories = true
            panel.canChooseFiles = false
            panel.message = "Choose a folder for the reviewed mouth crops, depth and any recorded audio."
            panel.prompt = "Save Here"
            guard await panel.beginSheetModal(for: window) == .OK else { return }
            directory = panel.url
        }
        guard let directory else { return }
        let name = "lip-depth-\(UUID().uuidString)-\(recording.mode.rawValue).safetensors"
        do {
            let url = directory.appendingPathComponent(name)
            try await recording.save(to: url, transcript: reference)
            recording.transcript = reference
            clips.append(Clip(id: url, take: recording))
            session.discardTake()
            promptIndex += 1
            step = finished ? .dataset : .capture
            message = ""
        } catch { message = error.localizedDescription }
    }

    func chooseClips(_ session: LiveWindowApp) async {
        guard let window = session.window else { return }
        let panel = NSOpenPanel()
        panel.allowsMultipleSelection = true
        panel.directoryURL = session.config.weightsURL.deletingLastPathComponent()
        panel.message = "Select saved samples or full-face videos up to 30 seconds. Videos use MediaPipe Z."
        panel.prompt = "Use Selected Clips"
        guard await panel.beginSheetModal(for: window) == .OK else { return }
        let urls = panel.urls
        saving = true
        step = .dataset
        message = "Reading recordings…"
        defer { saving = false }
        do {
            let mode = session.config.mode
            clips = try await Task.detached(priority: .userInitiated) {
                var selected: [Clip] = []
                for url in urls {
                    let take: LipDepthRecording = if url.pathExtension.lowercased() == "safetensors" {
                        try LipDepthRecording.load(from: url)
                    } else {
                        try await LipDepthRecording.importVideo(url, mode: mode)
                    }
                    guard take.mode == mode, take.language == "en" else {
                        throw CocoaError(.fileReadCorruptFile, userInfo: [
                            NSLocalizedDescriptionKey: "Choose English \(mode.rawValue.uppercased()) clips only."
                        ])
                    }
                    selected.append(Clip(id: url, take: take))
                }
                return selected
            }.value
            message = ""
        } catch { message = error.localizedDescription }
    }

    func train(_ controller: LiveSessionController) {
        guard step == .dataset, trainingTask == nil else { return }
        progress = "Preparing recordings…"
        step = .training
        message = ""
        trainingTask = Task {
            defer { trainingTask = nil }
            do {
                let result = try await controller.trainLipDepth(clips.map(\.take)) { [self] update in
                    DispatchQueue.main.async { self.progress = update }
                }
                try Task.checkCancellation()
                trial = result
                step = .results
            } catch {
                step = .dataset
                message = Task.isCancelled ? "Training cancelled." : error.localizedDescription
            }
        }
    }

    func install(_ trial: LipDepthTrial, improved: Bool, window: NSWindow?) async {
        guard let window else { return }
        let alert = NSAlert()
        alert.messageText = improved ? "Install this depth adapter?" : "No improvement. Install anyway?"
        let replace = FileManager.default.fileExists(atPath: trial.destination.path)
        alert.informativeText = "\(replace ? "Replace" : "Create") \(trial.destination.path)\n"
            + "Reload the model to use it. Your base checkpoint stays unchanged."
        let install = alert.addButton(withTitle: replace ? "Replace Adapter" : "Install Adapter")
        let cancel = alert.addButton(withTitle: "Cancel")
        if !improved {
            install.keyEquivalent = ""
            cancel.keyEquivalent = "\r"
        }
        guard await alert.beginSheetModal(for: window) == .alertFirstButtonReturn else { return }
        do {
            try trial.weights.write(to: trial.destination, options: .atomic)
            message = switch trial.source {
            case .mediaPipeZ: "Reload the model and enable MediaPipe Z."
            case .d435: "Reload the model and calibrate Lip Depth."
            case .fusion: "Reload the model, enable both depth toggles and calibrate Lip Depth."
            }
        } catch { message = error.localizedDescription }
    }
}

struct LipDepthWizardView: View {
    let session: LiveWindowApp
    @Bindable var wizard: LipDepthWizard

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Label("Fine-tune lip depth · \(wizard.step.rawValue)/5", systemImage: "waveform.path.ecg")
                    .font(.headline)
                Text(session.visualOnly ? "VSR · Mic off" : "AVSR · \(session.micName)")
                    .foregroundStyle(.secondary).lineLimit(1)
                Spacer()
                if wizard.step == .training {
                    Button("Cancel Training") { wizard.trainingTask?.cancel() }
                } else {
                    Button(wizard.step == .results ? "Done" : "Exit Wizard") {
                        if !wizard.stability.calibrated { session.resetLipDepth() }
                        session.wizard = nil
                        session.showLipDepth = wizard.restoreOverlay
                    }
                    .disabled(session.state != .idle || wizard.saving)
                }
            }
            Divider()
            switch wizard.step {
            case .capture: capture
            case .review: review
            case .dataset: dataset
            case .training:
                ProgressView(wizard.progress).progressViewStyle(.linear)
                Text("The base model stays frozen. No weights are installed during training.")
                    .foregroundStyle(.secondary)
            case .results:
                if let trial = wizard.trial { results(trial) }
            }
            if !wizard.message.isEmpty {
                Text(wizard.message).font(.callout).textSelection(.enabled).fixedSize(horizontal: false, vertical: true)
            }
        }
        .padding(16)
        .task {
            while !Task.isCancelled {
                if wizard.step == .capture, session.state == .idle {
                    wizard.stability.expire(tracker: session.lipDepthTracker)
                }
                try? await Task.sleep(for: .milliseconds(125))
            }
        }
    }

    @ViewBuilder private var capture: some View {
        let stability = wizard.stability
        if session.state == .idle {
            HStack {
                Text(stability.stage).font(.headline)
                ProgressView(value: stability.progress).tint(stability.ready ? .green : .accentColor)
                if let noise = session.lipDepthMetrics?.calibratedBaselineSDMM {
                    Text(String(format: "Noise %.2f mm", noise)).monospacedDigit()
                }
            }
            Text("\(session.depthSource.label) · \(stability.guidance)").foregroundStyle(.secondary)
        }
        if stability.calibrated {
            Text("Line \(wizard.promptIndex + 1) of \(LipDepthWizard.prompts.count)").font(.caption)
            Text(wizard.prompt).font(.title.bold()).textSelection(.enabled)
        }
        if session.state != .idle {
            Text(session.caption).lineLimit(2)
        }
        HStack {
            if session.state == .idle {
                Button("Import Videos or Samples…") { Task { await wizard.chooseClips(session) } }
                if stability.calibrated {
                    Button("Recalibrate") {
                        session.resetLipDepth()
                        wizard.stability = LipDepthStability()
                    }
                }
            }
            Spacer()
            if !session.visualOnly {
                ProgressView(value: session.level).frame(width: 92).accessibilityLabel("Microphone level")
            }
            Text("Space or Enter").font(.caption).foregroundStyle(.secondary)
            Button(session.state == .idle ? "Record" : "Stop & Decode", action: session.toggleRecording)
                .buttonStyle(.borderedProminent)
                .disabled(session.state == .decoding || (session.state == .idle && !stability.ready))
        }
    }

    @ViewBuilder private var review: some View {
        if let take = session.depthRecording {
            let valid = take.depth.validCount
            Text("Line \(wizard.promptIndex + 1) · \(take.source.label) · \(valid)/\(take.frames.count) valid")
                .font(.headline)
            Text("Model prediction   \(take.hypothesis.isEmpty ? "—" : take.hypothesis)")
                .foregroundStyle(.secondary).lineLimit(2).textSelection(.enabled)
            TextField("Words you spoke", text: $wizard.reference).textFieldStyle(.roundedBorder)
            HStack {
                Text("Correct the words before saving.").foregroundStyle(.secondary)
                Spacer()
                Button("Retake") {
                    session.discardTake()
                    wizard.message = ""
                    wizard.step = .capture
                }
                Button("Save & Continue") { Task { await wizard.save(session) } }
                    .buttonStyle(.borderedProminent)
                    .disabled(take.qualityIssue != nil || WhisperTextNormalizer.normalize(wizard.reference).isEmpty)
            }
            .disabled(wizard.saving)
        }
    }

    private var dataset: some View {
        let takes = wizard.clips.map(\.take)
        let holdout = LipDepthRecording.heldOutPrompts(takes)
        let mixed = Set(takes.map(\.source)).count > 1
        let ready = !mixed && Set(takes.map(\.promptWords)).count >= 3
            && takes.allSatisfy { !$0.promptWords.isEmpty && $0.qualityIssue == nil }
        return VStack(alignment: .leading, spacing: 10) {
            Text("Review \(takes.count) recordings").font(.title2.bold())
            if mixed {
                Text("Use the same signals in every clip. Fusion requires paired recordings.")
            } else if takes.first?.source == .fusion {
                Text("Compare no adapter, MediaPipe Z, D435 and fusion on the same held-out lines.")
            } else {
                Text("Enter at least three different spoken lines. Original files stay unchanged.")
            }
            ScrollView {
                VStack(alignment: .leading) {
                    ForEach($wizard.clips) { $clip in
                        HStack {
                            Text(holdout.contains(clip.take.promptWords) ? "Held out" : "Train")
                                .frame(width: 65, alignment: .leading)
                            Text(clip.take.source.label).foregroundStyle(.secondary)
                            TextField(clip.id.lastPathComponent, text: $clip.label)
                                .textFieldStyle(.roundedBorder).help(clip.id.lastPathComponent)
                            Button("Remove") { wizard.clips.removeAll { $0.id == clip.id } }
                        }
                        if let issue = clip.take.qualityIssue {
                            Text(issue).foregroundStyle(.orange).font(.caption)
                        }
                    }
                }
            }.frame(height: 140)
            HStack {
                Button("Choose Clips…") { Task { await wizard.chooseClips(session) } }
                if !wizard.finished { Button("Resume Recording") { wizard.step = .capture } }
                Spacer()
                Button("Train & Evaluate Locally") { wizard.train(session.controller) }
                    .buttonStyle(.borderedProminent).disabled(!ready)
            }
        }.disabled(wizard.saving)
    }

    private func score(_ title: String, _ metrics: WERMetrics) -> some View {
        let matches = metrics.referenceWords - metrics.substitutions - metrics.deletions
        return VStack(alignment: .leading) {
            Text(String(format: "%@ %.1f%%", title, metrics.wer * 100)).font(.headline)
            Text("\(matches)/\(metrics.referenceWords) matched · \(metrics.insertions) extra")
                .font(.caption).foregroundStyle(.secondary)
        }.monospacedDigit()
    }

    private func results(_ trial: LipDepthTrial) -> some View {
        let conditions = trial.conditions
        return VStack(alignment: .leading, spacing: 10) {
            Text("\(trial.source.label) WER · \(trial.trainingCount) train · \(trial.references.count) held out")
                .font(.headline)
            HStack(spacing: 16) {
                ForEach(conditions, id: \.label) { condition in
                    score(condition.label, condition.score)
                }
            }
            if let first = trial.loss.first, let last = trial.loss.last {
                Text(String(format: "\(trial.candidate.label) loss · first pass %.3f · last pass %.3f", first, last))
                    .foregroundStyle(.secondary)
            }
            ScrollView {
                VStack(alignment: .leading, spacing: 10) {
                    ForEach(trial.references.indices, id: \.self) { index in
                        VStack(alignment: .leading, spacing: 2) {
                            Text("Reference   \(trial.references[index])").bold()
                            ForEach(conditions, id: \.label) { condition in
                                Text("\(condition.label)   \(condition.hypotheses[index])")
                            }
                        }.textSelection(.enabled)
                    }
                }.frame(maxWidth: .infinity, alignment: .leading)
            }.frame(height: 100)
            HStack {
                Text(trial.improved ? "\(trial.candidate.label) had the lowest error on this split."
                    : "\(trial.candidate.label) did not beat every control.")
                Spacer()
                Button("Change Clips") {
                    wizard.trial = nil
                    wizard.message = ""
                    wizard.step = .dataset
                }
                Button("Install \(trial.candidate.label)…") {
                    Task { await wizard.install(trial, improved: trial.improved, window: session.window) }
                }
            }
        }
    }
}
