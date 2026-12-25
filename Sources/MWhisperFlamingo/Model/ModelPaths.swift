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

    public static func searchDirectories(
        explicitDir: URL? = nil,
        weightsURL: URL? = nil
    ) -> [URL] {
        var result: [URL] = []
        var seen = Set<String>()
        func appendIfNew(_ url: URL) {
            let std = url.standardizedFileURL
            if seen.insert(std.path).inserted {
                result.append(std)
            }
        }

        if let explicitDir {
            appendIfNew(explicitDir)
        }

        if let envVal = ProcessInfo.processInfo.environment[envKey] {
            for part in envVal.split(separator: ":") {
                let expanded = expandTilde(String(part))
                if !expanded.isEmpty {
                    appendIfNew(URL(fileURLWithPath: expanded))
                }
            }
        }

        if let saved = savedModelsDir {
            appendIfNew(saved)
        }

        if let weightsURL {
            appendIfNew(weightsURL.deletingLastPathComponent())
        }

        appendIfNew(
            URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
                .appendingPathComponent("models")
        )

        if Bundle.main.bundlePath.hasSuffix(".app") {
            var dir = Bundle.main.bundleURL.deletingLastPathComponent()
            for _ in 0..<4 {
                appendIfNew(dir.appendingPathComponent("models"))
                let parent = dir.deletingLastPathComponent()
                if parent.path == dir.path { break }
                dir = parent
            }
        }

        appendIfNew(
            FileManager.default.homeDirectoryForCurrentUser
                .appendingPathComponent("mwhisper-models")
        )

        return result
    }

    public static func discoverSafetensors(
        explicitDir: URL? = nil,
        weightsURL: URL? = nil
    ) -> [URL] {
        let fm = FileManager.default
        var found: [URL] = []
        var seen = Set<String>()
        func appendIfNew(_ url: URL) {
            let std = url.standardizedFileURL
            if seen.insert(std.path).inserted {
                found.append(std)
            }
        }

        for dir in searchDirectories(explicitDir: explicitDir, weightsURL: weightsURL) {
            let entries = (try? fm.contentsOfDirectory(
                at: dir,
                includingPropertiesForKeys: nil,
                options: [.skipsHiddenFiles]
            )) ?? []
            for entry in entries where entry.pathExtension.lowercased() == "safetensors" {
                appendIfNew(entry)
            }
        }

        if let weightsURL, fm.fileExists(atPath: weightsURL.path) {
            appendIfNew(weightsURL)
        }

        found.sort { lhs, rhs in
            let nameL = lhs.lastPathComponent
            let nameR = rhs.lastPathComponent
            if nameL != nameR { return nameL < nameR }
            return lhs.path < rhs.path
        }
        return found
    }

    public static func resolveDefaultWeightsURL(explicitDir: URL? = nil) -> URL {
        let fm = FileManager.default
        let dirs = searchDirectories(explicitDir: explicitDir)
        for dir in dirs {
            let candidate = dir.appendingPathComponent(defaultWeightsFilename)
            if fm.fileExists(atPath: candidate.path) {
                return candidate.standardizedFileURL
            }
        }
        if let first = discoverSafetensors(explicitDir: explicitDir).first {
            return first
        }
        return (dirs.first ?? URL(fileURLWithPath: "models")).appendingPathComponent(defaultWeightsFilename)
    }

    public static func candidateFaceLandmarkerPaths(explicitDir: URL? = nil) -> [String] {
        var paths: [String] = []
        var seen = Set<String>()
        func appendIfNew(_ path: String) {
            if seen.insert(path).inserted {
                paths.append(path)
            }
        }

        if let resURL = Bundle.main.resourceURL {
            appendIfNew(resURL.appendingPathComponent("face_landmarker.task").path)
        }
        for dir in searchDirectories(explicitDir: explicitDir) {
            appendIfNew(dir.appendingPathComponent("face_landmarker.task").path)
        }
        return paths
    }
}
