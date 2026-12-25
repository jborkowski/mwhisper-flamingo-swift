import Compression
import Foundation

public struct ZipEntry: Sendable {
    public let name: String
    public let compressionMethod: UInt16
    public let compressedSize: UInt64
    public let uncompressedSize: UInt64
    public let localHeaderOffset: UInt64
}

public enum ZipError: Error, CustomStringConvertible {
    case invalidArchive(String)
    case entryNotFound(String)
    case unsupportedCompression(UInt16)
    case decompressionFailed(String)

    public var description: String {
        switch self {
        case .invalidArchive(let msg): return "Invalid ZIP archive: \(msg)"
        case .entryNotFound(let name): return "ZIP entry not found: \(name)"
        case .unsupportedCompression(let method): return "Unsupported ZIP compression method: \(method)"
        case .decompressionFailed(let msg): return "ZIP decompression failed: \(msg)"
        }
    }
}

/// Memory-mapped ZIP reader supporting ZIP64 for archives > 2 GB.
public final class ZipArchive {
    public let data: Data
    public let entries: [String: ZipEntry]
    public let orderedEntries: [ZipEntry]

    private let baseOffset: Int

    public init(url: URL) throws {
        let mapped = try Data(contentsOf: url, options: .mappedIfSafe)
        self.data = mapped
        self.baseOffset = mapped.startIndex

        let fileSize = UInt64(mapped.count)
        guard fileSize >= 22 else {
            throw ZipError.invalidArchive("File smaller than EOCD record")
        }

        // End of Central Directory (0x06054b50) lies within the last 65557 bytes.
        let searchStart = Int(fileSize - min(fileSize, 65_557))
        let eocdOffset = stride(from: Int(fileSize) - 22, through: searchStart, by: -1).first { i in
            Self.readUInt32LE(mapped, offset: i) == 0x06054b50
                && i + 22 + Int(Self.readUInt16LE(mapped, offset: i + 20)) == Int(fileSize)
        }
        guard let eocd = eocdOffset else {
            throw ZipError.invalidArchive("EOCD signature not found")
        }

        var totalEntries = UInt64(Self.readUInt16LE(mapped, offset: eocd + 10))
        var cdSize = UInt64(Self.readUInt32LE(mapped, offset: eocd + 12))
        var cdOffset = UInt64(Self.readUInt32LE(mapped, offset: eocd + 16))

        if eocd >= 20 && Self.readUInt32LE(mapped, offset: eocd - 20) == 0x07064b50 {
            let z = Int(Self.readUInt64LE(mapped, offset: eocd - 12))
            guard z >= 0 && z + 56 <= mapped.count else {
                throw ZipError.invalidArchive("ZIP64 EOCD offset out of bounds")
            }
            guard Self.readUInt32LE(mapped, offset: z) == 0x06064b50 else {
                throw ZipError.invalidArchive("ZIP64 EOCD signature mismatch")
            }
            totalEntries = Self.readUInt64LE(mapped, offset: z + 32)
            cdSize = Self.readUInt64LE(mapped, offset: z + 40)
            cdOffset = Self.readUInt64LE(mapped, offset: z + 48)
        }

        guard cdOffset + cdSize <= fileSize else {
            throw ZipError.invalidArchive("Central directory exceeds archive bounds")
        }

        var cursor = Int(cdOffset)
        var map: [String: ZipEntry] = [:]
        var list: [ZipEntry] = []
        list.reserveCapacity(Int(min(totalEntries, 100_000)))

        for _ in 0..<totalEntries {
            guard cursor + 46 <= mapped.count else {
                throw ZipError.invalidArchive("Truncated central directory header")
            }
            guard Self.readUInt32LE(mapped, offset: cursor) == 0x02014b50 else {
                throw ZipError.invalidArchive("Invalid central directory signature at \(cursor)")
            }

            let method = Self.readUInt16LE(mapped, offset: cursor + 10)
            var compSize = UInt64(Self.readUInt32LE(mapped, offset: cursor + 20))
            var uncompSize = UInt64(Self.readUInt32LE(mapped, offset: cursor + 24))
            let nameLen = Int(Self.readUInt16LE(mapped, offset: cursor + 28))
            let extraLen = Int(Self.readUInt16LE(mapped, offset: cursor + 30))
            let commentLen = Int(Self.readUInt16LE(mapped, offset: cursor + 32))
            var localOffset = UInt64(Self.readUInt32LE(mapped, offset: cursor + 42))

            let nameStart = cursor + 46
            let nameEnd = nameStart + nameLen
            let extraEnd = nameEnd + extraLen
            let nextCursor = extraEnd + commentLen
            guard nextCursor <= mapped.count else {
                throw ZipError.invalidArchive("Truncated central directory variable fields")
            }

            let nameSlice = mapped[(mapped.startIndex + nameStart)..<(mapped.startIndex + nameEnd)]
            let name = String(decoding: nameSlice, as: UTF8.self)

            // ZIP64 extended information extra field (header ID 0x0001).
            if compSize == 0xFFFFFFFF || uncompSize == 0xFFFFFFFF || localOffset == 0xFFFFFFFF {
                var ex = nameEnd
                while ex + 4 <= extraEnd {
                    let fieldId = Self.readUInt16LE(mapped, offset: ex)
                    let fieldSize = Int(Self.readUInt16LE(mapped, offset: ex + 2))
                    let fieldDataStart = ex + 4
                    let fieldEnd = fieldDataStart + fieldSize
                    guard fieldEnd <= extraEnd else { break }
                    if fieldId == 0x0001 {
                        var p = fieldDataStart
                        func resolve(_ value: inout UInt64) {
                            guard value == 0xFFFFFFFF && p + 8 <= fieldEnd else { return }
                            value = Self.readUInt64LE(mapped, offset: p)
                            p += 8
                        }
                        resolve(&uncompSize)
                        resolve(&compSize)
                        resolve(&localOffset)
                        break
                    }
                    ex = fieldEnd
                }
            }

            let entry = ZipEntry(
                name: name,
                compressionMethod: method,
                compressedSize: compSize,
                uncompressedSize: uncompSize,
                localHeaderOffset: localOffset
            )
            map[name] = entry
            list.append(entry)
            cursor = nextCursor
        }

        self.entries = map
        self.orderedEntries = list
    }

    /// Returns a zero-copy byte range inside `self.data` for STORE entries, or nil if compressed.
    public func storedByteRange(for entry: ZipEntry) throws -> Range<Int>? {
        guard entry.compressionMethod == 0 else { return nil }
        let payloadStart = try payloadOffset(for: entry)
        let payloadEnd = payloadStart + Int(entry.uncompressedSize)
        guard payloadEnd <= data.count else {
            throw ZipError.invalidArchive("Payload exceeds file bounds for \(entry.name)")
        }
        return (baseOffset + payloadStart)..<(baseOffset + payloadEnd)
    }

    private func payloadOffset(for entry: ZipEntry) throws -> Int {
        let lfh = Int(entry.localHeaderOffset)
        guard lfh + 30 <= data.count else {
            throw ZipError.invalidArchive("Local header out of bounds for \(entry.name)")
        }
        guard Self.readUInt32LE(data, offset: lfh) == 0x04034b50 else {
            throw ZipError.invalidArchive("Invalid local header signature for \(entry.name)")
        }
        let nameLen = Int(Self.readUInt16LE(data, offset: lfh + 26))
        let extraLen = Int(Self.readUInt16LE(data, offset: lfh + 28))
        return lfh + 30 + nameLen + extraLen
    }

    /// Accesses the uncompressed payload of an entry without copying when stored uncompressed.
    public func withEntryBytes<R>(named name: String, _ body: (UnsafeRawBufferPointer) throws -> R) throws -> R {
        try withEntryBytes(try entry(named: name), body)
    }

    public func withEntryBytes<R>(_ entry: ZipEntry, _ body: (UnsafeRawBufferPointer) throws -> R) throws -> R {
        if let range = try storedByteRange(for: entry) {
            return try data.withUnsafeBytes { raw in
                try body(UnsafeRawBufferPointer(rebasing: raw[(range.lowerBound - baseOffset)..<(range.upperBound - baseOffset)]))
            }
        }
        let decompressed = try readData(entry)
        return try decompressed.withUnsafeBytes(body)
    }

    public func readData(named name: String) throws -> Data {
        try readData(try entry(named: name))
    }

    private func entry(named name: String) throws -> ZipEntry {
        guard let entry = entries[name] else { throw ZipError.entryNotFound(name) }
        return entry
    }

    public func readData(_ entry: ZipEntry) throws -> Data {
        let payloadStart = try payloadOffset(for: entry)
        let compEnd = payloadStart + Int(entry.compressedSize)
        guard compEnd <= data.count else {
            throw ZipError.invalidArchive("Compressed payload out of bounds for \(entry.name)")
        }

        switch entry.compressionMethod {
        case 0:
            return data[(baseOffset + payloadStart)..<(baseOffset + compEnd)]
        case 8:
            let uncompCount = Int(entry.uncompressedSize)
            if uncompCount == 0 { return Data() }
            let compressedCount = Int(entry.compressedSize)
            var output = Data(count: uncompCount)
            let decodedCount = output.withUnsafeMutableBytes { dstBuf -> Int in
                data.withUnsafeBytes { srcBuf -> Int in
                    compression_decode_buffer(
                        dstBuf.baseAddress!.assumingMemoryBound(to: UInt8.self), uncompCount,
                        srcBuf.baseAddress!.advanced(by: payloadStart).assumingMemoryBound(to: UInt8.self), compressedCount,
                        nil,
                        COMPRESSION_ZLIB
                    )
                }
            }
            guard decodedCount == uncompCount else {
                throw ZipError.decompressionFailed("Expected \(uncompCount) bytes for \(entry.name), got \(decodedCount)")
            }
            return output
        default:
            throw ZipError.unsupportedCompression(entry.compressionMethod)
        }
    }

    @inline(__always)
    static func readUInt16LE(_ data: Data, offset: Int) -> UInt16 {
        data.withUnsafeBytes { raw in
            let p = raw.baseAddress!.advanced(by: offset).assumingMemoryBound(to: UInt8.self)
            return UInt16(p[0]) | (UInt16(p[1]) << 8)
        }
    }

    @inline(__always)
    static func readUInt32LE(_ data: Data, offset: Int) -> UInt32 {
        data.withUnsafeBytes { raw in
            let p = raw.baseAddress!.advanced(by: offset).assumingMemoryBound(to: UInt8.self)
            return UInt32(p[0])
                | (UInt32(p[1]) << 8)
                | (UInt32(p[2]) << 16)
                | (UInt32(p[3]) << 24)
        }
    }

    @inline(__always)
    private static func readUInt64LE(_ data: Data, offset: Int) -> UInt64 {
        let lo = UInt64(readUInt32LE(data, offset: offset))
        let hi = UInt64(readUInt32LE(data, offset: offset + 4))
        return lo | (hi << 32)
    }
}
