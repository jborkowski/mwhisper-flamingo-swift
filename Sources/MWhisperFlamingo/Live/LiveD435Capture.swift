import AvsrMouthPipeline
import CoreGraphics
import Darwin
import Foundation
import IOKit
import IOKit.usb

public enum LiveD435CaptureError: Error, CustomStringConvertible {
    case faceLandmarkerModelNotFound([String])
    case pipelineInitFailed(String)

    public var description: String {
        switch self {
        case .faceLandmarkerModelNotFound(let searched):
            return "face_landmarker.task not found (searched: \(searched.joined(separator: ", ")))"
        case .pipelineInitFailed(let detail):
            return detail
        }
    }
}

/// Fixed little-endian binary wire protocol for streaming RealSense D435i frames
/// from the root `mwhisper d435-stream` helper to the unprivileged `MWhisperLive.app` parent.
public enum D435StreamProtocol {
    public static let readyMagic: UInt32 = 0x4434_5244 // "D4RD"
    public static let frameMagic: UInt32 = 0x4434_3335 // "D435"
    public static let readyPacketBytes: Int = 8
    public static let frameHeaderBytes: Int = 92

    public static let flagHasEmitted: UInt32 = 1 << 0
    public static let flagHasRoi: UInt32 = 1 << 1
    public static let flagPoseOk: UInt32 = 1 << 2
    public static let flagHasQuad3d: UInt32 = 1 << 3
    public static let flagHasPreviewRGB: UInt32 = 1 << 4
    public static let flagHasRoi96: UInt32 = 1 << 5

    public struct Packet: Sendable, Equatable {
        public var flags: UInt32
        public var hostMonotonicNs: UInt64
        public var warpMode: Int32
        public var frameWidth: Int
        public var frameHeight: Int
        public var previewWidth: Int
        public var previewHeight: Int
        public var yawDeg: Float
        public var pitchDeg: Float
        public var noseDepthM: Float
        public var quad3dPx: [Float] // exactly 8 floats
        public var tensor88x88: [Float] // 0 or 7744 floats
        public var roi96x96Gray: [UInt8] // 0 or 9216 bytes
        public var previewRGB: [UInt8] // 0 or previewWidth * previewHeight * 3 bytes

        public init(
            flags: UInt32,
            hostMonotonicNs: UInt64,
            warpMode: Int32,
            frameWidth: Int,
            frameHeight: Int,
            previewWidth: Int,
            previewHeight: Int,
            yawDeg: Float,
            pitchDeg: Float,
            noseDepthM: Float,
            quad3dPx: [Float],
            tensor88x88: [Float],
            roi96x96Gray: [UInt8],
            previewRGB: [UInt8]
        ) {
            self.flags = flags
            self.hostMonotonicNs = hostMonotonicNs
            self.warpMode = warpMode
            self.frameWidth = frameWidth
            self.frameHeight = frameHeight
            self.previewWidth = previewWidth
            self.previewHeight = previewHeight
            self.yawDeg = yawDeg
            self.pitchDeg = pitchDeg
            self.noseDepthM = noseDepthM
            self.quad3dPx = quad3dPx.count == 8 ? quad3dPx : [Float](repeating: 0, count: 8)
            self.tensor88x88 = tensor88x88
            self.roi96x96Gray = roi96x96Gray
            self.previewRGB = previewRGB
        }
    }

    public static func encodeReadyPacket(status: UInt32 = 0) -> [UInt8] {
        var bytes: [UInt8] = []
        bytes.reserveCapacity(readyPacketBytes)
        appendUInt32LE(&bytes, readyMagic)
        appendUInt32LE(&bytes, status)
        return bytes
    }

    public static func decodeReadyPacket(_ bytes: [UInt8]) -> UInt32? {
        guard bytes.count == readyPacketBytes else { return nil }
        guard readUInt32LE(bytes, at: 0) == readyMagic else { return nil }
        return readUInt32LE(bytes, at: 4)
    }

    public static func encodeHeader(for packet: Packet) -> [UInt8] {
        let tensorByteCount = UInt32(packet.tensor88x88.count * MemoryLayout<Float>.size)
        let roi96ByteCount = UInt32(packet.roi96x96Gray.count)
        let previewByteCount = UInt32(packet.previewRGB.count)

        var hdr: [UInt8] = []
        hdr.reserveCapacity(frameHeaderBytes)
        appendUInt32LE(&hdr, frameMagic)
        appendUInt32LE(&hdr, packet.flags)
        appendUInt64LE(&hdr, packet.hostMonotonicNs)
        appendUInt32LE(&hdr, UInt32(bitPattern: packet.warpMode))
        appendUInt32LE(&hdr, UInt32(max(0, packet.frameWidth)))
        appendUInt32LE(&hdr, UInt32(max(0, packet.frameHeight)))
        appendUInt32LE(&hdr, UInt32(max(0, packet.previewWidth)))
        appendUInt32LE(&hdr, UInt32(max(0, packet.previewHeight)))
        appendUInt32LE(&hdr, packet.yawDeg.bitPattern)
        appendUInt32LE(&hdr, packet.pitchDeg.bitPattern)
        appendUInt32LE(&hdr, packet.noseDepthM.bitPattern)
        for i in 0..<8 {
            let v: Float = i < packet.quad3dPx.count ? packet.quad3dPx[i] : 0
            appendUInt32LE(&hdr, v.bitPattern)
        }
        appendUInt32LE(&hdr, tensorByteCount)
        appendUInt32LE(&hdr, roi96ByteCount)
        appendUInt32LE(&hdr, previewByteCount)
        assert(hdr.count == frameHeaderBytes)
        return hdr
    }

    public struct DecodedHeader: Sendable {
        public let flags: UInt32
        public let hostMonotonicNs: UInt64
        public let warpMode: Int32
        public let frameWidth: Int
        public let frameHeight: Int
        public let previewWidth: Int
        public let previewHeight: Int
        public let yawDeg: Float
        public let pitchDeg: Float
        public let noseDepthM: Float
        public let quad3dPx: [Float]
        public let tensorByteCount: Int
        public let roi96ByteCount: Int
        public let previewByteCount: Int
    }

    public static func decodeHeader(_ bytes: [UInt8]) -> DecodedHeader? {
        guard bytes.count == frameHeaderBytes else { return nil }
        guard readUInt32LE(bytes, at: 0) == frameMagic else { return nil }
        let flags = readUInt32LE(bytes, at: 4)
        let hostNs = readUInt64LE(bytes, at: 8)
        let warpMode = Int32(bitPattern: readUInt32LE(bytes, at: 16))
        let frameW = Int(readUInt32LE(bytes, at: 20))
        let frameH = Int(readUInt32LE(bytes, at: 24))
        let prevW = Int(readUInt32LE(bytes, at: 28))
        let prevH = Int(readUInt32LE(bytes, at: 32))
        let yaw = Float(bitPattern: readUInt32LE(bytes, at: 36))
        let pitch = Float(bitPattern: readUInt32LE(bytes, at: 40))
        let depth = Float(bitPattern: readUInt32LE(bytes, at: 44))
        var quad = [Float](repeating: 0, count: 8)
        for i in 0..<8 {
            quad[i] = Float(bitPattern: readUInt32LE(bytes, at: 48 + i * 4))
        }
        let tensorBytes = Int(readUInt32LE(bytes, at: 80))
        let roi96Bytes = Int(readUInt32LE(bytes, at: 84))
        let previewBytes = Int(readUInt32LE(bytes, at: 88))
        guard tensorBytes == 0 || tensorBytes == VideoPreprocessor.cropPixels * 4 else { return nil }
        guard roi96Bytes == 0 || roi96Bytes == 96 * 96 else { return nil }
        guard previewBytes >= 0, previewBytes <= 16 * 1024 * 1024 else { return nil }
        return DecodedHeader(
            flags: flags,
            hostMonotonicNs: hostNs,
            warpMode: warpMode,
            frameWidth: frameW,
            frameHeight: frameH,
            previewWidth: prevW,
            previewHeight: prevH,
            yawDeg: yaw,
            pitchDeg: pitch,
            noseDepthM: depth,
            quad3dPx: quad,
            tensorByteCount: tensorBytes,
            roi96ByteCount: roi96Bytes,
            previewByteCount: previewBytes
        )
    }

    public static func encodePacket(_ packet: Packet) -> Data {
        let hdr = encodeHeader(for: packet)
        let tensorBytes = packet.tensor88x88.count * 4
        var data = Data()
        data.reserveCapacity(hdr.count + tensorBytes + packet.roi96x96Gray.count + packet.previewRGB.count)
        data.append(contentsOf: hdr)
        if !packet.tensor88x88.isEmpty {
            for f in packet.tensor88x88 {
                var le = f.bitPattern.littleEndian
                withUnsafeBytes(of: &le) { data.append(contentsOf: $0) }
            }
        }
        if !packet.roi96x96Gray.isEmpty {
            data.append(contentsOf: packet.roi96x96Gray)
        }
        if !packet.previewRGB.isEmpty {
            data.append(contentsOf: packet.previewRGB)
        }
        return data
    }

    public static func decodePacket(_ data: Data) -> Packet? {
        guard data.count >= frameHeaderBytes else { return nil }
        let hdrBytes = [UInt8](data.prefix(frameHeaderBytes))
        guard let hdr = decodeHeader(hdrBytes) else { return nil }
        let expectedTotal = frameHeaderBytes + hdr.tensorByteCount + hdr.roi96ByteCount + hdr.previewByteCount
        guard data.count == expectedTotal else { return nil }

        var offset = data.startIndex + frameHeaderBytes
        let tensorFloats: [Float]
        if hdr.tensorByteCount > 0 {
            let count = hdr.tensorByteCount / 4
            var out = [Float](repeating: 0, count: count)
            data[offset..<(offset + hdr.tensorByteCount)].withUnsafeBytes { raw in
                guard let base = raw.baseAddress else { return }
                for i in 0..<count {
                    let bits = base.loadUnaligned(fromByteOffset: i * 4, as: UInt32.self)
                    out[i] = Float(bitPattern: UInt32(littleEndian: bits))
                }
            }
            tensorFloats = out
            offset += hdr.tensorByteCount
        } else {
            tensorFloats = []
        }

        let roi96: [UInt8]
        if hdr.roi96ByteCount > 0 {
            roi96 = [UInt8](data[offset..<(offset + hdr.roi96ByteCount)])
            offset += hdr.roi96ByteCount
        } else {
            roi96 = []
        }

        let preview: [UInt8]
        if hdr.previewByteCount > 0 {
            preview = [UInt8](data[offset..<(offset + hdr.previewByteCount)])
        } else {
            preview = []
        }

        return Packet(
            flags: hdr.flags,
            hostMonotonicNs: hdr.hostMonotonicNs,
            warpMode: hdr.warpMode,
            frameWidth: hdr.frameWidth,
            frameHeight: hdr.frameHeight,
            previewWidth: hdr.previewWidth,
            previewHeight: hdr.previewHeight,
            yawDeg: hdr.yawDeg,
            pitchDeg: hdr.pitchDeg,
            noseDepthM: hdr.noseDepthM,
            quad3dPx: hdr.quad3dPx,
            tensor88x88: tensorFloats,
            roi96x96Gray: roi96,
            previewRGB: preview
        )
    }

    static func writeAll(fd: Int32, bytes: UnsafeRawPointer, count: Int) -> Bool {
        var written = 0
        while written < count {
            let n = Darwin.write(fd, bytes.advanced(by: written), count - written)
            if n > 0 {
                written += n
            } else if n < 0 && errno == EINTR {
                continue
            } else {
                return false
            }
        }
        return true
    }

    static func readExact(fd: Int32, buffer: UnsafeMutableRawPointer, count: Int) -> Bool {
        var total = 0
        while total < count {
            let n = Darwin.read(fd, buffer.advanced(by: total), count - total)
            if n > 0 {
                total += n
            } else if n < 0 && errno == EINTR {
                continue
            } else {
                return false
            }
        }
        return true
    }

    private static func appendUInt32LE(_ out: inout [UInt8], _ value: UInt32) {
        let le = value.littleEndian
        out.append(UInt8(truncatingIfNeeded: le))
        out.append(UInt8(truncatingIfNeeded: le >> 8))
        out.append(UInt8(truncatingIfNeeded: le >> 16))
        out.append(UInt8(truncatingIfNeeded: le >> 24))
    }

    private static func appendUInt64LE(_ out: inout [UInt8], _ value: UInt64) {
        appendUInt32LE(&out, UInt32(truncatingIfNeeded: value))
        appendUInt32LE(&out, UInt32(truncatingIfNeeded: value >> 32))
    }

    private static func readUInt32LE(_ bytes: [UInt8], at idx: Int) -> UInt32 {
        UInt32(bytes[idx])
            | (UInt32(bytes[idx + 1]) << 8)
            | (UInt32(bytes[idx + 2]) << 16)
            | (UInt32(bytes[idx + 3]) << 24)
    }

    private static func readUInt64LE(_ bytes: [UInt8], at idx: Int) -> UInt64 {
        UInt64(readUInt32LE(bytes, at: idx))
            | (UInt64(readUInt32LE(bytes, at: idx + 4)) << 32)
    }
}

private final class AtomicBool: @unchecked Sendable {
    private let lock = NSLock()
    private var value = false

    func setTrue() {
        lock.lock()
        value = true
        lock.unlock()
    }

    func get() -> Bool {
        lock.lock()
        defer { lock.unlock() }
        return value
    }
}

/// Runs inside `sudo -n <mwhisper> d435-stream` so only RealSense USB access runs as root
/// while `MWhisperLive.app` runs as the logged-in user with full Microphone TCC access.
public enum D435StreamHelper {
    public static func run(
        includePreview: Bool,
        outputPath: String? = nil,
        readyFilePath: String? = nil
    ) -> Int32 {
        signal(SIGPIPE, SIG_IGN)

        // When streaming to stdout pipe, duplicate stdout onto a private fd and redirect
        // stdout -> stderr before initializing RealSense / MediaPipe so logs never corrupt framing.
        let pipeStdoutFd: Int32
        if outputPath == nil {
            pipeStdoutFd = dup(STDOUT_FILENO)
            guard pipeStdoutFd >= 0 else {
                fputs("ERROR: dup(STDOUT_FILENO) failed\n", stderr)
                return 1
            }
            dup2(STDERR_FILENO, STDOUT_FILENO)
        } else {
            pipeStdoutFd = -1
        }

        let shouldStop = AtomicBool()
        if outputPath == nil {
            signal(SIGINT) { _ in }
            let stdinWatch = Thread {
                var byte: UInt8 = 0
                while true {
                    let n = Darwin.read(STDIN_FILENO, &byte, 1)
                    if n > 0 { continue }
                    if n < 0 && errno == EINTR { continue }
                    shouldStop.setTrue()
                    break
                }
            }
            stdinWatch.qualityOfService = .utility
            stdinWatch.start()
        }

        guard let modelPath = LiveD435Capture.resolveFaceLandmarkerModelPath() else {
            let searched = LiveD435Capture.candidateModelPaths().joined(separator: ", ")
            fputs("ERROR: face_landmarker.task not found (searched: \(searched))\n", stderr)
            fflush(stderr)
            if pipeStdoutFd >= 0 { Darwin.close(pipeStdoutFd) }
            return 1
        }

        var config = AvsrPipelineConfig()
        config.targetOutputFps = VideoPreprocessor.defaultVideoFPS
        config.emitterEnabled = true
        config.slabGatingEnabled = true
        config.poseGatePolicy = .annotateOnly

        let source: RealSenseFrameSource
        do {
            source = try RealSenseFrameSource(config: config)
        } catch {
            fputs("ERROR: \(error.localizedDescription)\n", stderr)
            fflush(stderr)
            if pipeStdoutFd >= 0 { Darwin.close(pipeStdoutFd) }
            return 1
        }

        let detector: MediaPipeLandmarkDetector
        do {
            detector = try MediaPipeLandmarkDetector(modelPath: modelPath)
        } catch {
            fputs("ERROR: \(error.localizedDescription)\n", stderr)
            fflush(stderr)
            if pipeStdoutFd >= 0 { Darwin.close(pipeStdoutFd) }
            return 1
        }

        let pipeline = AvsrMouthPipeline(config: config, source: source, detector: detector)

        if let readyPath = readyFilePath {
            do {
                try Data("OK\n".utf8).write(to: URL(fileURLWithPath: readyPath), options: .atomic)
            } catch {
                fputs("ERROR: failed to write ready file \(readyPath): \(error.localizedDescription)\n", stderr)
                fflush(stderr)
                if pipeStdoutFd >= 0 { Darwin.close(pipeStdoutFd) }
                return 1
            }
        }

        let frameFd: Int32
        if let outPath = outputPath {
            frameFd = Darwin.open(outPath, O_WRONLY)
            guard frameFd >= 0 else {
                fputs("ERROR: failed to open FIFO \(outPath): \(String(cString: strerror(errno)))\n", stderr)
                fflush(stderr)
                return 1
            }
        } else {
            frameFd = pipeStdoutFd
        }
        defer { Darwin.close(frameFd) }

        let ready = D435StreamProtocol.encodeReadyPacket(status: 0)
        let readyOk = ready.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return false }
            return D435StreamProtocol.writeAll(fd: frameFd, bytes: base, count: raw.count)
        }
        guard readyOk else {
            return 0
        }

        var previewBuf: [UInt8] = []
        var tensorLEBuf: [UInt32] = []

        while !shouldStop.get() {
            do {
                guard let (rawFrame, stepResult) = try pipeline.step(
                    timeoutMs: 250,
                    captureDiagnostics: includePreview
                ) else {
                    continue
                }

                let emitted = stepResult.emittedFrame
                let diag = stepResult.diagnostics
                guard includePreview || emitted != nil else {
                    continue
                }

                let hasRoi = (emitted != nil) || (diag?.hasRoi ?? false)
                let poseOk = emitted?.poseOk ?? diag?.poseOk ?? false
                let warpMode = emitted?.warpMode ?? diag?.warpMode ?? .none
                let yawDeg = emitted?.yawDeg ?? diag?.yawDeg ?? 0
                let pitchDeg = emitted?.pitchDeg ?? diag?.pitchDeg ?? 0
                let depthM: Float = emitted?.noseDepthM ?? diag?.anchorDepthM.2 ?? 0
                let quad = (diag?.hasQuad3d == true && diag?.quad3dPx.count == 8)
                    ? diag!.quad3dPx
                    : [Float](repeating: 0, count: 8)
                let roi96 = emitted?.roi96x96Gray ?? diag?.roi96x96Gray ?? []

                var flags: UInt32 = 0
                if emitted != nil { flags |= D435StreamProtocol.flagHasEmitted }
                if hasRoi { flags |= D435StreamProtocol.flagHasRoi }
                if poseOk { flags |= D435StreamProtocol.flagPoseOk }
                if diag?.hasQuad3d == true && diag?.quad3dPx.count == 8 {
                    flags |= D435StreamProtocol.flagHasQuad3d
                }
                if roi96.count == 96 * 96 { flags |= D435StreamProtocol.flagHasRoi96 }

                var prevW = 0
                var prevH = 0
                if includePreview {
                    downsampleRGB2x(
                        src: rawFrame.rgbData,
                        width: rawFrame.width,
                        height: rawFrame.height,
                        stride: rawFrame.rgbStride,
                        dst: &previewBuf,
                        outWidth: &prevW,
                        outHeight: &prevH
                    )
                    if !previewBuf.isEmpty {
                        flags |= D435StreamProtocol.flagHasPreviewRGB
                    }
                }

                let packet = D435StreamProtocol.Packet(
                    flags: flags,
                    hostMonotonicNs: emitted?.hostMonotonicNs ?? rawFrame.hostMonotonicNs,
                    warpMode: warpMode.rawValue,
                    frameWidth: rawFrame.width,
                    frameHeight: rawFrame.height,
                    previewWidth: prevW,
                    previewHeight: prevH,
                    yawDeg: yawDeg,
                    pitchDeg: pitchDeg,
                    noseDepthM: depthM,
                    quad3dPx: quad,
                    tensor88x88: emitted?.tensor88x88 ?? [],
                    roi96x96Gray: roi96.count == 96 * 96 ? roi96 : [],
                    previewRGB: includePreview ? previewBuf : []
                )

                let header = D435StreamProtocol.encodeHeader(for: packet)
                let headerOk = header.withUnsafeBytes { raw in
                    guard let base = raw.baseAddress else { return false }
                    return D435StreamProtocol.writeAll(fd: frameFd, bytes: base, count: raw.count)
                }
                if !headerOk { break }

                if let tensor = emitted?.tensor88x88, !tensor.isEmpty {
                    if tensorLEBuf.count != tensor.count {
                        tensorLEBuf = [UInt32](repeating: 0, count: tensor.count)
                    }
                    for i in 0..<tensor.count {
                        tensorLEBuf[i] = tensor[i].bitPattern.littleEndian
                    }
                    let tensorOk = tensorLEBuf.withUnsafeBytes { raw in
                        guard let base = raw.baseAddress else { return false }
                        return D435StreamProtocol.writeAll(fd: frameFd, bytes: base, count: raw.count)
                    }
                    if !tensorOk { break }
                }

                if roi96.count == 96 * 96 {
                    let roiOk = roi96.withUnsafeBytes { raw in
                        guard let base = raw.baseAddress else { return false }
                        return D435StreamProtocol.writeAll(fd: frameFd, bytes: base, count: raw.count)
                    }
                    if !roiOk { break }
                }

                if includePreview && !previewBuf.isEmpty {
                    let prevOk = previewBuf.withUnsafeBytes { raw in
                        guard let base = raw.baseAddress else { return false }
                        return D435StreamProtocol.writeAll(fd: frameFd, bytes: base, count: raw.count)
                    }
                    if !prevOk { break }
                }
            } catch {
                fputs("D435i stream error: \(error.localizedDescription)\n", stderr)
                fflush(stderr)
                return 1
            }
        }
        return 0
    }

    private static func downsampleRGB2x(
        src: UnsafePointer<UInt8>,
        width: Int,
        height: Int,
        stride: Int,
        dst: inout [UInt8],
        outWidth: inout Int,
        outHeight: inout Int
    ) {
        let w2 = width / 2
        let h2 = height / 2
        guard w2 > 0, h2 > 0 else {
            outWidth = 0
            outHeight = 0
            dst.removeAll(keepingCapacity: true)
            return
        }
        outWidth = w2
        outHeight = h2
        let needed = w2 * h2 * 3
        if dst.count != needed {
            dst = [UInt8](repeating: 0, count: needed)
        }
        dst.withUnsafeMutableBufferPointer { dstBuf in
            guard let outBase = dstBuf.baseAddress else { return }
            for y in 0..<h2 {
                let row0 = src.advanced(by: (y * 2) * stride)
                let row1 = src.advanced(by: (y * 2 + 1) * stride)
                let outRow = outBase.advanced(by: y * w2 * 3)
                for x in 0..<w2 {
                    let sx = x * 6
                    let dx = x * 3
                    outRow[dx] = UInt8((Int(row0[sx]) + Int(row0[sx + 3]) + Int(row1[sx]) + Int(row1[sx + 3])) >> 2)
                    outRow[dx + 1] = UInt8((Int(row0[sx + 1]) + Int(row0[sx + 4]) + Int(row1[sx + 1]) + Int(row1[sx + 4])) >> 2)
                    outRow[dx + 2] = UInt8((Int(row0[sx + 2]) + Int(row0[sx + 5]) + Int(row1[sx + 2]) + Int(row1[sx + 5])) >> 2)
                }
            }
        }
    }
}

/// Captures RGB-D frames from Intel RealSense D435i via `AvsrMouthPipeline`.
/// When running as a normal user (`geteuid() != 0`), it spawns `sudo -n <self> d435-stream`
/// over an anonymous pipe so Microphone TCC remains owned by the logged-in user.
public final class LiveD435Capture: LiveVideoCaptureSource {
    public static let deviceID = "realsense-d435i"
    public let selectedCameraID: String = LiveD435Capture.deviceID
    public let selectedCameraName = "Intel RealSense D435i (RGB-D 3D, 25 fps)"
    public var onFrame: ((LiveVideoFrame) -> Void)?

    private enum Mode {
        case direct(AvsrMouthPipeline)
        case helper(process: Process, stdinPipe: Pipe, stdoutPipe: Pipe, stderrPipe: Pipe)
        case fifo(readFd: Int32)
    }

    private let includePreviewImage: Bool
    private let mode: Mode
    private let captureQueue = DispatchQueue(label: "mwhisper.live.d435", qos: .userInitiated)
    private let loopGroup = DispatchGroup()
    private let lock = NSLock()

    private var isRunning = false
    private var isPaused = false
    private var streamEnded = false
    private var fifoClosed = false
    private var isRecording = false
    private var recordedFrames: [[Float]] = []
    private var fpsWindowStart: Double = 0
    private var fpsFrameCount: Int = 0
    private var currentFPS: Double = 0

    public var isStreamAlive: Bool {
        lock.lock()
        let alive = isRunning && !streamEnded
        lock.unlock()
        return alive
    }

    public func setPaused(_ paused: Bool) {
        lock.lock()
        isPaused = paused
        if paused {
            isRecording = false
            recordedFrames.removeAll(keepingCapacity: true)
        } else {
            fpsWindowStart = 0
            fpsFrameCount = 0
            currentFPS = 0
        }
        lock.unlock()
    }

    private static let neutralNormalized = [Float](repeating: 0, count: VideoPreprocessor.cropPixels)
    private static let neutralGrayscale = [UInt8](
        repeating: UInt8((VideoPreprocessor.imageMean * 255.0).rounded()),
        count: VideoPreprocessor.cropPixels
    )

    public static func isRealSenseConnectedOnUSB() -> Bool {
        guard let matching = IOServiceMatching("IOUSBHostDevice") else {
            return false
        }
        var iter: io_iterator_t = 0
        guard IOServiceGetMatchingServices(kIOMainPortDefault, matching, &iter) == KERN_SUCCESS else {
            return false
        }
        defer { IOObjectRelease(iter) }

        while true {
            let service = IOIteratorNext(iter)
            if service == 0 { break }
            defer { IOObjectRelease(service) }

            let vendorObj = IORegistryEntryCreateCFProperty(service, "idVendor" as CFString, kCFAllocatorDefault, 0)?.takeRetainedValue()
            let vendorId = (vendorObj as? NSNumber)?.intValue ?? 0
            guard vendorId == 0x8086 else { continue }

            let prodObj = (
                IORegistryEntryCreateCFProperty(service, "USB Product Name" as CFString, kCFAllocatorDefault, 0)
                    ?? IORegistryEntryCreateCFProperty(service, "kUSBProductString" as CFString, kCFAllocatorDefault, 0)
            )?.takeRetainedValue()
            if let prodName = prodObj as? String, prodName.lowercased().contains("realsense") {
                return true
            }
        }
        return false
    }

    public static func candidateModelPaths() -> [String] {
        var paths: [String] = []
        if let resURL = Bundle.main.resourceURL {
            paths.append(resURL.appendingPathComponent("face_landmarker.task").path)
        }
        paths.append(
            URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
                .appendingPathComponent("models/face_landmarker.task")
                .path
        )
        if Bundle.main.bundlePath.hasSuffix(".app") {
            var dir = Bundle.main.bundleURL.deletingLastPathComponent()
            for _ in 0..<4 {
                paths.append(dir.appendingPathComponent("models/face_landmarker.task").path)
                let parent = dir.deletingLastPathComponent()
                if parent.path == dir.path { break }
                dir = parent
            }
        }
        return paths
    }

    public static func resolveFaceLandmarkerModelPath() -> String? {
        let fm = FileManager.default
        return candidateModelPaths().first { fm.fileExists(atPath: $0) }
    }

    public init(fifoPath: String, includePreviewImage: Bool) throws {
        let fd = Darwin.open(fifoPath, O_RDONLY)
        guard fd >= 0 else {
            throw LiveD435CaptureError.pipelineInitFailed(
                "Failed to open D435i FIFO '\(fifoPath)': \(String(cString: strerror(errno)))"
            )
        }
        var readyBytes = [UInt8](repeating: 0, count: D435StreamProtocol.readyPacketBytes)
        let gotReady = readyBytes.withUnsafeMutableBytes { raw in
            guard let base = raw.baseAddress else { return false }
            return D435StreamProtocol.readExact(fd: fd, buffer: base, count: raw.count)
        }
        guard gotReady, D435StreamProtocol.decodeReadyPacket(readyBytes) == 0 else {
            Darwin.close(fd)
            throw LiveD435CaptureError.pipelineInitFailed("D435i FIFO handshake failed")
        }
        self.includePreviewImage = includePreviewImage
        self.mode = .fifo(readFd: fd)
    }

    public init(includePreviewImage: Bool) throws {
        guard Self.isRealSenseConnectedOnUSB() else {
            throw LiveD435CaptureError.pipelineInitFailed("RealSense D435i not connected on USB")
        }

        self.includePreviewImage = includePreviewImage

        if geteuid() == 0 {
            let candidates = Self.candidateModelPaths()
            guard let modelPath = candidates.first(where: { FileManager.default.fileExists(atPath: $0) }) else {
                throw LiveD435CaptureError.faceLandmarkerModelNotFound(candidates)
            }

            var config = AvsrPipelineConfig()
            config.targetOutputFps = VideoPreprocessor.defaultVideoFPS
            config.emitterEnabled = true
            config.slabGatingEnabled = true
            config.poseGatePolicy = .annotateOnly

            let source: RealSenseFrameSource
            do {
                source = try RealSenseFrameSource(config: config)
            } catch {
                throw LiveD435CaptureError.pipelineInitFailed(error.localizedDescription)
            }

            let detector: MediaPipeLandmarkDetector
            do {
                detector = try MediaPipeLandmarkDetector(modelPath: modelPath)
            } catch {
                throw LiveD435CaptureError.pipelineInitFailed(error.localizedDescription)
            }

            self.mode = .direct(AvsrMouthPipeline(config: config, source: source, detector: detector))
        } else {
            let execPath = Bundle.main.executablePath ?? CommandLine.arguments[0]
            let proc = Process()
            proc.executableURL = URL(fileURLWithPath: "/usr/bin/sudo")
            var args = ["-n", execPath, "d435-stream"]
            if includePreviewImage {
                args.append("--preview")
            }
            proc.arguments = args

            let stdinPipe = Pipe()
            let stdoutPipe = Pipe()
            let stderrPipe = Pipe()
            proc.standardInput = stdinPipe
            proc.standardOutput = stdoutPipe
            proc.standardError = stderrPipe

            do {
                try proc.run()
            } catch {
                throw LiveD435CaptureError.pipelineInitFailed("Failed to launch sudo d435-stream helper: \(error.localizedDescription)")
            }

            let stderrLock = NSLock()
            var startupStderr = Data()
            var pastHandshake = false
            stderrPipe.fileHandleForReading.readabilityHandler = { handle in
                let chunk = handle.availableData
                if chunk.isEmpty {
                    handle.readabilityHandler = nil
                    return
                }
                stderrLock.lock()
                if pastHandshake {
                    stderrLock.unlock()
                    return
                }
                if startupStderr.count < 16 * 1024 {
                    startupStderr.append(chunk)
                }
                stderrLock.unlock()
            }

            var readyBytes = [UInt8](repeating: 0, count: D435StreamProtocol.readyPacketBytes)
            let readFd = stdoutPipe.fileHandleForReading.fileDescriptor
            let gotReady = readyBytes.withUnsafeMutableBytes { raw in
                guard let base = raw.baseAddress else { return false }
                return D435StreamProtocol.readExact(fd: readFd, buffer: base, count: raw.count)
            }

            guard gotReady, D435StreamProtocol.decodeReadyPacket(readyBytes) == 0 else {
                try? stdinPipe.fileHandleForWriting.close()
                proc.waitUntilExit()
                stderrPipe.fileHandleForReading.readabilityHandler = nil
                stderrLock.lock()
                let errText = String(data: startupStderr, encoding: .utf8)?
                    .trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
                stderrLock.unlock()
                let lower = errText.lowercased()
                if lower.contains("a password is required") || lower.contains("password") {
                    throw LiveD435CaptureError.pipelineInitFailed(
                        "D435i USB capture needs sudo credentials (run 'just live' or 'sudo -v')"
                    )
                }
                let detail = errText.isEmpty ? "helper exited with status \(proc.terminationStatus)" : errText
                throw LiveD435CaptureError.pipelineInitFailed(detail)
            }

            stderrLock.lock()
            pastHandshake = true
            startupStderr.removeAll(keepingCapacity: false)
            stderrLock.unlock()

            self.mode = .helper(process: proc, stdinPipe: stdinPipe, stdoutPipe: stdoutPipe, stderrPipe: stderrPipe)
        }
    }

    deinit {
        stop()
    }

    public func start() throws {
        lock.lock()
        if isRunning {
            lock.unlock()
            return
        }
        isRunning = true
        lock.unlock()

        loopGroup.enter()
        captureQueue.async { [weak self] in
            defer { self?.loopGroup.leave() }
            guard let self else { return }
            switch self.mode {
            case .direct(let pipeline):
                self.runDirectLoop(pipeline: pipeline)
            case .helper(_, _, let stdoutPipe, _):
                self.runHelperLoop(readFd: stdoutPipe.fileHandleForReading.fileDescriptor)
            case .fifo(let readFd):
                self.runHelperLoop(readFd: readFd)
            }
        }
    }

    public func stop() {
        lock.lock()
        let wasRunning = isRunning
        let shouldCloseFifo = !fifoClosed
        isRunning = false
        isRecording = false
        recordedFrames.removeAll(keepingCapacity: false)
        if case .fifo = mode {
            fifoClosed = true
        }
        lock.unlock()

        if case .fifo(let readFd) = mode {
            if shouldCloseFifo {
                Darwin.close(readFd)
            }
            if wasRunning {
                loopGroup.wait()
            }
            return
        }

        if case .helper(let proc, let stdinPipe, let stdoutPipe, let stderrPipe) = mode {
            // Closing stdin signals EOF to the root helper so it shuts down cleanly without cross-UID signals.
            try? stdinPipe.fileHandleForWriting.close()
            try? stdoutPipe.fileHandleForReading.close()
            if wasRunning {
                loopGroup.wait()
            }
            stderrPipe.fileHandleForReading.readabilityHandler = nil
            if proc.isRunning {
                let deadline = Date().addingTimeInterval(2.0)
                while proc.isRunning && Date() < deadline {
                    usleep(20_000)
                }
            }
            return
        }

        if wasRunning {
            loopGroup.wait()
        }
    }

    public func beginUtterance() {
        lock.lock()
        recordedFrames.removeAll(keepingCapacity: true)
        isRecording = true
        lock.unlock()
    }

    public func endUtterance() -> [[Float]] {
        lock.lock()
        isRecording = false
        let frames = recordedFrames
        recordedFrames.removeAll(keepingCapacity: true)
        lock.unlock()
        return frames
    }

    public func currentRecordedFramesSnapshot() -> [[Float]] {
        lock.lock()
        let copy = recordedFrames
        lock.unlock()
        return copy
    }

    private func tickFPS() -> Double? {
        let now = CFAbsoluteTimeGetCurrent()
        if fpsWindowStart == 0 {
            fpsWindowStart = now
            fpsFrameCount = 0
            return nil
        }
        fpsFrameCount += 1
        let elapsed = now - fpsWindowStart
        if elapsed >= 0.5 {
            currentFPS = Double(fpsFrameCount) / elapsed
            fpsFrameCount = 0
            fpsWindowStart = now
        }
        return currentFPS > 0 ? currentFPS : nil
    }

    private func shouldContinue() -> Bool {
        lock.lock()
        let running = isRunning
        lock.unlock()
        return running
    }

    private func recordEmittedIfActive(_ tensor: [Float]?) -> Int {
        lock.lock()
        if let tensor, !tensor.isEmpty, isRecording, recordedFrames.count < LiveCameraCapture.maxFrames {
            recordedFrames.append(tensor)
        }
        let count = recordedFrames.count
        lock.unlock()
        return count
    }

    private func runHelperLoop(readFd: Int32) {
        defer {
            lock.lock()
            streamEnded = true
            lock.unlock()
        }
        var hdrBytes = [UInt8](repeating: 0, count: D435StreamProtocol.frameHeaderBytes)
        var tensorRaw = [UInt8](repeating: 0, count: VideoPreprocessor.cropPixels * 4)
        var roi96Buf = [UInt8](repeating: 0, count: 96 * 96)
        var previewBuf: [UInt8] = []

        while shouldContinue() {
            let gotHdr = hdrBytes.withUnsafeMutableBytes { raw in
                guard let base = raw.baseAddress else { return false }
                return D435StreamProtocol.readExact(fd: readFd, buffer: base, count: raw.count)
            }
            guard gotHdr, let hdr = D435StreamProtocol.decodeHeader(hdrBytes) else {
                break
            }

            if hdr.tensorByteCount > 0 {
                let ok = tensorRaw.withUnsafeMutableBytes { raw in
                    guard let base = raw.baseAddress else { return false }
                    return D435StreamProtocol.readExact(fd: readFd, buffer: base, count: hdr.tensorByteCount)
                }
                guard ok else { break }
            }

            var hasRoi96 = false
            if hdr.roi96ByteCount > 0 {
                let ok = roi96Buf.withUnsafeMutableBytes { raw in
                    guard let base = raw.baseAddress else { return false }
                    return D435StreamProtocol.readExact(fd: readFd, buffer: base, count: hdr.roi96ByteCount)
                }
                guard ok else { break }
                hasRoi96 = (hdr.roi96ByteCount == 96 * 96)
            }

            if hdr.previewByteCount > 0 {
                if previewBuf.count != hdr.previewByteCount {
                    previewBuf = [UInt8](repeating: 0, count: hdr.previewByteCount)
                }
                let ok = previewBuf.withUnsafeMutableBytes { raw in
                    guard let base = raw.baseAddress else { return false }
                    return D435StreamProtocol.readExact(fd: readFd, buffer: base, count: hdr.previewByteCount)
                }
                guard ok else { break }
            }

            lock.lock()
            let paused = isPaused
            lock.unlock()
            if paused {
                continue
            }

            var tensorFloats: [Float]? = nil
            if hdr.tensorByteCount > 0 {
                let count = hdr.tensorByteCount / 4
                var out = [Float](repeating: 0, count: count)
                tensorRaw.withUnsafeBytes { raw in
                    guard let base = raw.baseAddress else { return }
                    for i in 0..<count {
                        let bits = base.loadUnaligned(fromByteOffset: i * 4, as: UInt32.self)
                        out[i] = Float(bitPattern: UInt32(littleEndian: bits))
                    }
                }
                tensorFloats = out
            }

            var rgbImage: CGImage? = nil
            if hdr.previewByteCount > 0, includePreviewImage, hdr.previewWidth > 0, hdr.previewHeight > 0 {
                let stride = hdr.previewWidth * 3
                if hdr.previewByteCount == stride * hdr.previewHeight {
                    let data = Data(previewBuf)
                    rgbImage = Self.makeRGBCGImage(data: data, width: hdr.previewWidth, height: hdr.previewHeight, stride: stride)
                }
            }

            let recordedCount = recordEmittedIfActive(tensorFloats)
            let hasRoi = (hdr.flags & D435StreamProtocol.flagHasRoi) != 0
            let poseOk = (hdr.flags & D435StreamProtocol.flagPoseOk) != 0
            let hasQuad = (hdr.flags & D435StreamProtocol.flagHasQuad3d) != 0
            let warpMode = WarpMode(rawValue: hdr.warpMode) ?? .none

            let gray88 = hasRoi96 ? (Self.centerCrop96To88(roi96Buf) ?? Self.neutralGrayscale) : Self.neutralGrayscale
            let status: MouthTrackingStatus = !hasRoi ? .lost : (poseOk ? .tracked : .fallback(missedFrames: 0))

            var quadOverlay: [(x: Double, y: Double)]?
            if hasQuad {
                quadOverlay = [
                    (Double(hdr.quad3dPx[0]), Double(hdr.quad3dPx[1])),
                    (Double(hdr.quad3dPx[2]), Double(hdr.quad3dPx[3])),
                    (Double(hdr.quad3dPx[4]), Double(hdr.quad3dPx[5])),
                    (Double(hdr.quad3dPx[6]), Double(hdr.quad3dPx[7])),
                ]
            }

            let fpsSnapshot = tickFPS()
            let modeLabel = Self.warpModeLabel(warpMode)
            let poseSummary = Self.formatPoseSummary(
                hasRoi: hasRoi,
                poseOk: poseOk,
                warpMode: warpMode,
                yawDeg: hdr.yawDeg,
                pitchDeg: hdr.pitchDeg,
                depthM: hdr.noseDepthM,
                fps: fpsSnapshot
            )

            let crop = MouthCropResult(
                normalized88x88: tensorFloats ?? Self.neutralNormalized,
                grayscale88x88: gray88,
                roi: nil,
                status: status,
                frameWidth: hdr.frameWidth,
                frameHeight: hdr.frameHeight
            )

            onFrame?(LiveVideoFrame(
                cameraImage: rgbImage,
                crop: crop,
                recordedFrameCount: recordedCount,
                quadOverlayPx: quadOverlay,
                poseSummary: poseSummary,
                poseOk: hasRoi ? poseOk : false,
                videoFPS: fpsSnapshot,
                yawDeg: hasRoi ? hdr.yawDeg : nil,
                pitchDeg: hasRoi ? hdr.pitchDeg : nil,
                noseDepthM: hasRoi ? hdr.noseDepthM : nil,
                warpModeLabel: modeLabel
            ))
        }
    }

    private func runDirectLoop(pipeline: AvsrMouthPipeline) {
        defer {
            lock.lock()
            streamEnded = true
            lock.unlock()
        }
        while shouldContinue() {
            do {
                guard let (rawFrame, stepResult) = try pipeline.step(
                    timeoutMs: 1000,
                    captureDiagnostics: includePreviewImage
                ) else {
                    continue
                }

                lock.lock()
                let paused = isPaused
                lock.unlock()
                if paused {
                    continue
                }

                let emitted = stepResult.emittedFrame
                let diag = stepResult.diagnostics
                let recordedCount = recordEmittedIfActive(emitted?.tensor88x88)

                guard includePreviewImage || emitted != nil else {
                    continue
                }

                let rgbImage: CGImage?
                if includePreviewImage {
                    let byteCount = rawFrame.height * rawFrame.rgbStride
                    let copied = Data(bytes: rawFrame.rgbData, count: byteCount)
                    rgbImage = Self.makeRGBCGImage(data: copied, width: rawFrame.width, height: rawFrame.height, stride: rawFrame.rgbStride)
                } else {
                    rgbImage = nil
                }

                let roi96 = emitted?.roi96x96Gray ?? diag?.roi96x96Gray
                let gray88 = roi96.flatMap { Self.centerCrop96To88($0) } ?? Self.neutralGrayscale
                let norm88 = emitted?.tensor88x88 ?? Self.neutralNormalized

                let hasRoi = (emitted != nil) || (diag?.hasRoi ?? false)
                let poseOk: Bool = emitted?.poseOk ?? diag?.poseOk ?? false
                let warpMode = emitted?.warpMode ?? diag?.warpMode ?? .none
                let yawDeg = emitted?.yawDeg ?? diag?.yawDeg ?? 0
                let pitchDeg = emitted?.pitchDeg ?? diag?.pitchDeg ?? 0
                let depthM: Float = emitted?.noseDepthM ?? diag?.anchorDepthM.2 ?? 0

                let status: MouthTrackingStatus = !hasRoi ? .lost : (poseOk ? .tracked : .fallback(missedFrames: 0))

                var quadOverlay: [(x: Double, y: Double)]?
                if let diag, diag.hasQuad3d, diag.quad3dPx.count == 8 {
                    quadOverlay = [
                        (Double(diag.quad3dPx[0]), Double(diag.quad3dPx[1])),
                        (Double(diag.quad3dPx[2]), Double(diag.quad3dPx[3])),
                        (Double(diag.quad3dPx[4]), Double(diag.quad3dPx[5])),
                        (Double(diag.quad3dPx[6]), Double(diag.quad3dPx[7])),
                    ]
                }

                let fpsSnapshot = tickFPS()
                let modeLabel = Self.warpModeLabel(warpMode)
                let poseSummary = Self.formatPoseSummary(
                    hasRoi: hasRoi,
                    poseOk: poseOk,
                    warpMode: warpMode,
                    yawDeg: yawDeg,
                    pitchDeg: pitchDeg,
                    depthM: depthM,
                    fps: fpsSnapshot
                )

                let crop = MouthCropResult(
                    normalized88x88: norm88,
                    grayscale88x88: gray88,
                    roi: nil,
                    status: status,
                    frameWidth: rawFrame.width,
                    frameHeight: rawFrame.height
                )

                onFrame?(LiveVideoFrame(
                    cameraImage: rgbImage,
                    crop: crop,
                    recordedFrameCount: recordedCount,
                    quadOverlayPx: quadOverlay,
                    poseSummary: poseSummary,
                    poseOk: hasRoi ? poseOk : false,
                    videoFPS: fpsSnapshot,
                    yawDeg: hasRoi ? yawDeg : nil,
                    pitchDeg: hasRoi ? pitchDeg : nil,
                    noseDepthM: hasRoi ? depthM : nil,
                    warpModeLabel: modeLabel
                ))
            } catch {
                fputs("D435i capture error: \(error.localizedDescription)\n", stderr)
                fflush(stderr)
                break
            }
        }
    }

    private static func warpModeLabel(_ warpMode: WarpMode) -> String {
        switch warpMode {
        case .homography3D: return "3D"
        case .metricScale2D: return "2D-metric"
        case .similarity2D: return "2D"
        case .none: return "raw"
        }
    }

    private static func formatPoseSummary(
        hasRoi: Bool,
        poseOk: Bool,
        warpMode: WarpMode,
        yawDeg: Float,
        pitchDeg: Float,
        depthM: Float,
        fps: Double?
    ) -> String {
        let fpsPart = fps.map { String(format: " · %.1f fps", $0) } ?? ""
        guard hasRoi else {
            return "D435i\(fpsPart) · no face"
        }
        let modeTag = warpModeLabel(warpMode)
        let depthPart = depthM > 0.01 ? String(format: " · %.0fcm", depthM * 100.0) : ""
        if poseOk {
            return String(format: "D435i (%@)%@ · pose OK · yaw %+.0f° pitch %+.0f°%@", modeTag, fpsPart, yawDeg, pitchDeg, depthPart)
        }
        return String(format: "D435i (%@)%@ · off-axis · yaw %+.0f° pitch %+.0f°%@", modeTag, fpsPart, yawDeg, pitchDeg, depthPart)
    }

    private static func centerCrop96To88(_ roi96: [UInt8]) -> [UInt8]? {
        guard roi96.count == 96 * 96 else { return nil }
        var out = [UInt8](repeating: 0, count: 88 * 88)
        for y in 0..<88 {
            let srcStart = (y + 4) * 96 + 4
            let dstStart = y * 88
            out.replaceSubrange(dstStart..<(dstStart + 88), with: roi96[srcStart..<(srcStart + 88)])
        }
        return out
    }

    private static func makeRGBCGImage(data: Data, width: Int, height: Int, stride: Int) -> CGImage? {
        guard !data.isEmpty, width > 0, height > 0, stride >= width * 3 else { return nil }
        guard let provider = CGDataProvider(data: data as CFData) else { return nil }
        return CGImage(
            width: width,
            height: height,
            bitsPerComponent: 8,
            bitsPerPixel: 24,
            bytesPerRow: stride,
            space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue),
            provider: provider,
            decode: nil,
            shouldInterpolate: true,
            intent: .defaultIntent
        )
    }
}
