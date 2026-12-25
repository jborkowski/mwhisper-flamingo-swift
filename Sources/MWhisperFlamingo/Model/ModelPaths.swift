import Foundation

/// Centralized discovery and persistence for model directories (`.safetensors` weights and `face_landmarker.task`).
public enum ModelPaths {
    public static let envKey = "MWHISPER_MODELS_DIR"
    public static let defaultsKey = "MWhisperModelsDir"
    public static let defaultWeightsFilename = "mwhisper-flamingo-small-fp16.safetensors"

    public static func expandTilde(_ path: String) -> String {
        let trimmed = path.trimmingCharacters(in: .whitespacesAndNewlines)
        return (trimmed as NSString).expandingTildeInPath
    }

    public static var savedModelsDir: URL? {
        get {
            guard let raw = UserDefaults.standard.string(forKey: defaultsKey) else { return nil }
            let expanded = expandTilde(raw)
            guard !expanded.isEmpty else { return nil }
            return URL(fileURLWithPath: expanded).standardizedFileURL
        }
        set {
            if let newValue {
                UserDefaults.standard.set(newValue.standardizedFileURL.path, forKey: defaultsKey)
            } else {
                UserDefaults.standard.removeObject(forKey: defaultsKey)
            }
        }
    }

    static func environmentDirectories() -> [URL] {
        (ProcessInfo.processInfo.environment[envKey] ?? "").split(separator: ":")
            .map { expandTilde(String($0)) }
            .filter { !$0.isEmpty }
            .map { URL(fileURLWithPath: $0) }
    }

    private static func uniqueStandardized(_ urls: [URL]) -> [URL] {
        var seen = Set<String>()
        return urls.map(\.standardizedFileURL).filter { seen.insert($0.path).inserted }
    }

    public static func searchDirectories(
        explicitDir: URL? = nil,
        weightsURL: URL? = nil
    ) -> [URL] {
        var candidates: [URL] = []

        if let explicitDir {
            candidates.append(explicitDir)
        }
        candidates += environmentDirectories()
        if let saved = savedModelsDir {
            candidates.append(saved)
        }
        if let weightsURL {
            candidates.append(weightsURL.deletingLastPathComponent())
        }

        candidates.append(
            URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
                .appendingPathComponent("models")
        )

        if Bundle.main.bundlePath.hasSuffix(".app") {
            var dir = Bundle.main.bundleURL.deletingLastPathComponent()
            for _ in 0..<4 {
                candidates.append(dir.appendingPathComponent("models"))
                let parent = dir.deletingLastPathComponent()
                if parent.path == dir.path { break }
                dir = parent
            }
        }

        candidates.append(
            FileManager.default.homeDirectoryForCurrentUser
                .appendingPathComponent("mwhisper-models")
        )

        return uniqueStandardized(candidates)
    }

    public static func discoverSafetensors(
        explicitDir: URL? = nil,
        weightsURL: URL? = nil
    ) -> [URL] {
        let fm = FileManager.default
        var candidates = searchDirectories(explicitDir: explicitDir, weightsURL: weightsURL).flatMap { dir in
            ((try? fm.contentsOfDirectory(at: dir, includingPropertiesForKeys: nil, options: [.skipsHiddenFiles])) ?? [])
                .filter { $0.pathExtension.lowercased() == "safetensors" }
        }

        if let weightsURL, fm.fileExists(atPath: weightsURL.path) {
            candidates.append(weightsURL)
        }

        return uniqueStandardized(candidates).sorted { lhs, rhs in
            let nameL = lhs.lastPathComponent
            let nameR = rhs.lastPathComponent
            return nameL != nameR ? nameL < nameR : lhs.path < rhs.path
        }
    }

    public static func preferredWeights(for mode: DecodeMode, in urls: [URL], previous: URL? = nil) -> URL? {
        func matches(_ url: URL) -> Bool {
            do { return try (USR2Engine.variant(at: url) != nil) == (mode == .vsr) }
            catch { return false }
        }
        if let previous, urls.contains(previous), matches(previous) { return previous }
        let filename = mode == .vsr ? USR2Variant.basePlus.filename : defaultWeightsFilename
        return urls.first { $0.lastPathComponent == filename && matches($0) } ?? urls.first(where: matches)
    }

    public static func resolveDefaultWeightsURL(explicitDir: URL? = nil, mode: DecodeMode = .avsr) -> URL {
        let dirs = searchDirectories(explicitDir: explicitDir)
        let filename = mode == .vsr ? USR2Variant.basePlus.filename : defaultWeightsFilename
        for dir in dirs {
            let candidate = dir.appendingPathComponent(filename)
            if FileManager.default.fileExists(atPath: candidate.path) {
                return candidate
            }
        }
        if let first = preferredWeights(for: mode, in: discoverSafetensors(explicitDir: explicitDir)) {
            return first
        }
        return (dirs.first ?? URL(fileURLWithPath: "models")).appendingPathComponent(filename)
    }

    public static func candidateFaceLandmarkerPaths(explicitDir: URL? = nil) -> [String] {
        let dirs = [Bundle.main.resourceURL].compactMap { $0 } + searchDirectories(explicitDir: explicitDir)
        var seen = Set<String>()
        return dirs.map { $0.appendingPathComponent("face_landmarker.task").path }
            .filter { seen.insert($0).inserted }
    }
}
