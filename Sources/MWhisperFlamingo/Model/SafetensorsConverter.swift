import Foundation
import MLX

public enum SafetensorsConverter {
    public static func convert(inputURL: URL, outputURL: URL, fp16: Bool) throws {
        guard let uvURL = ANECompilerBridge.findUVExecutable(),
              let script = Bundle.module.url(forResource: "convert", withExtension: "py") else {
            throw ModelDownloaderError.ioError("Converting checkpoints requires uv and the bundled convert.py")
        }
        let directory = outputURL.deletingLastPathComponent()
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let temporary = directory.appendingPathComponent(".\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: temporary) }

        let process = Process()
        process.executableURL = uvURL
        process.arguments = ["run", "--script", script.path, inputURL.path, temporary.path] + (fp16 ? ["--fp16"] : [])
        process.environment = ProcessInfo.processInfo.environment
            .merging(["PYTHONDONTWRITEBYTECODE": "1"]) { _, new in new }
        let errors = Pipe()
        process.standardError = errors
        try process.run()
        let log = errors.fileHandleForReading.readDataToEndOfFile()
        process.waitUntilExit()
        guard process.terminationStatus == 0 else {
            let detail = String(bytes: log, encoding: .utf8) ?? ""
            throw ModelDownloaderError.ioError("Conversion failed. \(detail)")
        }

        let (weights, metadata) = try MLX.loadArraysAndMetadata(url: temporary)
        if metadata["architecture"] == nil {
            _ = try WhisperFlamingoConfig.infer(fromTensorShapes: weights.mapValues(\.shape), metadata: metadata)
        }
        try ModelDownloader.installFile(temporary, at: outputURL)
        print("Exported \(weights.count) tensors to \(outputURL.path)")
    }
}
