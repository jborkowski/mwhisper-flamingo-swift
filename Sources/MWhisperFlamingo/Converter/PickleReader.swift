import Foundation

public enum TorchDType: String, Sendable, Codable {
    case f32 = "F32"
    case f16 = "F16"
    case bf16 = "BF16"
    case f64 = "F64"
    case i64 = "I64"
    case i32 = "I32"
    case i16 = "I16"
    case i8 = "I8"
    case u8 = "U8"
    case bool = "BOOL"

    public var byteWidth: Int {
        switch self {
        case .f64, .i64: return 8
        case .f32, .i32: return 4
        case .f16, .bf16, .i16: return 2
        case .i8, .u8, .bool: return 1
        }
    }

    public static func fromStorageClass(_ name: String) -> TorchDType? {
        let base = name.split(separator: ".").last.map(String.init) ?? name
        switch base {
        case "FloatStorage": return .f32
        case "HalfStorage": return .f16
        case "BFloat16Storage": return .bf16
        case "DoubleStorage": return .f64
        case "LongStorage": return .i64
        case "IntStorage": return .i32
        case "ShortStorage": return .i16
        case "CharStorage": return .i8
        case "ByteStorage": return .u8
        case "BoolStorage": return .bool
        default: return nil
        }
    }
}

public struct TorchStorage: Sendable {
    public let dtype: TorchDType
    public let key: String
    public let location: String
    public let numElements: Int
}

public struct TorchTensorRef: Sendable {
    public let storage: TorchStorage
    public let storageOffset: Int
    public let shape: [Int]
    public let stride: [Int]
    public let requiresGrad: Bool
}

public final class PickleObject {
    public let typeName: String
    public var args: [PickleValue]
    public var state: PickleValue?

    public init(typeName: String, args: [PickleValue] = [], state: PickleValue? = nil) {
        self.typeName = typeName
        self.args = args
        self.state = state
    }
}

public final class PickleList {
    public var items: [PickleValue]
    public init(_ items: [PickleValue] = []) {
        self.items = items
    }
}

public final class PickleDict {
    public var entries: [(PickleValue, PickleValue)] = []
    public var stringMap: [String: PickleValue] = [:]

    public func set(_ key: PickleValue, _ value: PickleValue) {
        if case .string(let s) = key {
            stringMap[s] = value
        }
        entries.append((key, value))
    }

    public subscript(_ key: String) -> PickleValue? {
        stringMap[key]
    }
}

public enum PickleValue {
    case none
    case bool(Bool)
    case int(Int64)
    case double(Double)
    case string(String)
    case bytes(Data)
    case tuple([PickleValue])
    case list(PickleList)
    case dict(PickleDict)
    case set([PickleValue])
    case mark
    case globalRef(module: String, name: String)
    case storage(TorchStorage)
    case tensor(TorchTensorRef)
    case object(PickleObject)

    public var stringValue: String? {
        if case .string(let s) = self { return s }
        return nil
    }

    public var intValue: Int? {
        if case .int(let i) = self { return Int(i) }
        return nil
    }

    public var boolValue: Bool? {
        if case .bool(let b) = self { return b }
        return nil
    }

    public var doubleValue: Double? {
        switch self {
        case .double(let d): return d
        case .int(let i): return Double(i)
        default: return nil
        }
    }

    public var dictValue: PickleDict? {
        if case .dict(let d) = self { return d }
        return nil
    }

    public var tupleValues: [PickleValue]? {
        if case .tuple(let t) = self { return t }
        return nil
    }

    public var listValues: [PickleValue]? {
        if case .list(let l) = self { return l.items }
        return nil
    }

    public var intArray: [Int]? {
        let elements: [PickleValue]
        switch self {
        case .tuple(let t): elements = t
        case .list(let l): elements = l.items
        default: return nil
        }
        var out: [Int] = []
        out.reserveCapacity(elements.count)
        for el in elements {
            guard case .int(let v) = el else { return nil }
            out.append(Int(v))
        }
        return out
    }
}

public enum PickleError: Error, CustomStringConvertible {
    case unexpectedEOF(Int)
    case unsupportedOpcode(UInt8, Int)
    case stackUnderflow(String, Int)
    case invalidFormat(String, Int)

    public var description: String {
        switch self {
        case .unexpectedEOF(let pos): return "Pickle unexpected EOF at offset \(pos)"
        case .unsupportedOpcode(let op, let pos):
            return String(format: "Unsupported pickle opcode 0x%02X ('%@') at offset %d", op, String(UnicodeScalar(op)), pos)
        case .stackUnderflow(let op, let pos): return "Pickle stack underflow in \(op) at offset \(pos)"
        case .invalidFormat(let msg, let pos): return "Invalid pickle data at \(pos): \(msg)"
        }
    }
}

/// Pure Swift Python pickle VM supporting protocols 2–5 and PyTorch tensor/storage reconstruction.
public struct PickleReader {
    private let bytes: [UInt8]
    private var pos: Int = 0
    private var stack: [PickleValue] = []
    private var memo: [Int: PickleValue] = [:]

    public init(data: Data) {
        self.bytes = [UInt8](data)
    }

    public mutating func parse() throws -> PickleValue {
        stack.reserveCapacity(256)
        memo.reserveCapacity(4096)

        while pos < bytes.count {
            let opPos = pos
            let op = try readUInt8()
            switch op {
            case 0x80: // PROTO
                _ = try readUInt8()

            case 0x95: // FRAME (protocol 4+)
                _ = try readUInt64LE()

            case 0x2E: // STOP (.)
                return try pop("STOP", opPos)

            case 0x28: // MARK (()
                stack.append(.mark)

            case 0x30: // POP (0)
                _ = try pop("POP", opPos)

            case 0x31: // POP_MARK (1)
                _ = try popMark(opPos)

            case 0x32: // DUP (2)
                guard let top = stack.last else { throw PickleError.stackUnderflow("DUP", opPos) }
                stack.append(top)

            case 0x4E: // NONE (N)
                stack.append(.none)

            case 0x88: // NEWTRUE
                stack.append(.bool(true))

            case 0x89: // NEWFALSE
                stack.append(.bool(false))

            case 0x49: // INT (I)
                let line = try readLineASCII()
                if line == "01" {
                    stack.append(.bool(true))
                } else if line == "00" {
                    stack.append(.bool(false))
                } else if let v = Int64(line) {
                    stack.append(.int(v))
                } else {
                    throw PickleError.invalidFormat("Invalid INT '\(line)'", opPos)
                }

            case 0x4A: // BININT (J)
                let v = Int32(bitPattern: try readUInt32LE())
                stack.append(.int(Int64(v)))

            case 0x4B: // BININT1 (K)
                stack.append(.int(Int64(try readUInt8())))

            case 0x4D: // BININT2 (M)
                stack.append(.int(Int64(try readUInt16LE())))

            case 0x4C: // LONG (L)
                var line = try readLineASCII()
                if line.hasSuffix("L") { line.removeLast() }
                if let v = Int64(line) {
                    stack.append(.int(v))
                } else {
                    stack.append(.string(line))
                }

            case 0x8A: // LONG1
                let n = Int(try readUInt8())
                let raw = try readBytes(n)
                stack.append(Self.decodeSignedLittleEndian(raw))

            case 0x8B: // LONG4
                let n = Int(Int32(bitPattern: try readUInt32LE()))
                guard n >= 0 else { throw PickleError.invalidFormat("Negative LONG4 length", opPos) }
                let raw = try readBytes(n)
                stack.append(Self.decodeSignedLittleEndian(raw))

            case 0x46: // FLOAT (F)
                let line = try readLineASCII()
                guard let v = Double(line) else {
                    throw PickleError.invalidFormat("Invalid FLOAT '\(line)'", opPos)
                }
                stack.append(.double(v))

            case 0x47: // BINFLOAT (G)
                let bits = try readUInt64BE()
                stack.append(.double(Double(bitPattern: bits)))

            case 0x53: // STRING (S)
                let line = try readLineASCII()
                stack.append(.string(Self.unquotePythonString(line)))

            case 0x54: // BINSTRING (T)
                let n = Int(Int32(bitPattern: try readUInt32LE()))
                let raw = try readBytes(n)
                stack.append(.string(String(decoding: raw, as: UTF8.self)))

            case 0x55: // SHORT_BINSTRING (U)
                let n = Int(try readUInt8())
                let raw = try readBytes(n)
                stack.append(.string(String(decoding: raw, as: UTF8.self)))

            case 0x56: // UNICODE (V)
                let line = try readLineASCII()
                stack.append(.string(line))

            case 0x58: // BINUNICODE (X)
                let n = Int(try readUInt32LE())
                let raw = try readBytes(n)
                stack.append(.string(String(decoding: raw, as: UTF8.self)))

            case 0x8C: // SHORT_BINUNICODE
                let n = Int(try readUInt8())
                let raw = try readBytes(n)
                stack.append(.string(String(decoding: raw, as: UTF8.self)))

            case 0x8D: // BINUNICODE8
                let n = Int(try readUInt64LE())
                let raw = try readBytes(n)
                stack.append(.string(String(decoding: raw, as: UTF8.self)))

            case 0x42: // BINBYTES (B)
                let n = Int(try readUInt32LE())
                let raw = try readBytes(n)
                stack.append(.bytes(Data(raw)))

            case 0x43: // SHORT_BINBYTES (C)
                let n = Int(try readUInt8())
                let raw = try readBytes(n)
                stack.append(.bytes(Data(raw)))

            case 0x8E: // BINBYTES8
                let n = Int(try readUInt64LE())
                let raw = try readBytes(n)
                stack.append(.bytes(Data(raw)))

            case 0x96: // BYTEARRAY8
                let n = Int(try readUInt64LE())
                let raw = try readBytes(n)
                stack.append(.bytes(Data(raw)))

            case 0x29: // EMPTY_TUPLE ())
                stack.append(.tuple([]))

            case 0x74: // TUPLE (t)
                stack.append(.tuple(try popMark(opPos)))

            case 0x85: // TUPLE1
                let a = try pop("TUPLE1", opPos)
                stack.append(.tuple([a]))

            case 0x86: // TUPLE2
                let b = try pop("TUPLE2", opPos)
                let a = try pop("TUPLE2", opPos)
                stack.append(.tuple([a, b]))

            case 0x87: // TUPLE3
                let c = try pop("TUPLE3", opPos)
                let b = try pop("TUPLE3", opPos)
                let a = try pop("TUPLE3", opPos)
                stack.append(.tuple([a, b, c]))

            case 0x5D: // EMPTY_LIST (])
                stack.append(.list(PickleList()))

            case 0x6C: // LIST (l)
                stack.append(.list(PickleList(try popMark(opPos))))

            case 0x61: // APPEND (a)
                let item = try pop("APPEND", opPos)
                guard let container = stack.last else { throw PickleError.stackUnderflow("APPEND", opPos) }
                if case .list(let list) = container {
                    list.items.append(item)
                }

            case 0x65: // APPENDS (e)
                let items = try popMark(opPos)
                guard let container = stack.last else { throw PickleError.stackUnderflow("APPENDS", opPos) }
                if case .list(let list) = container {
                    list.items.append(contentsOf: items)
                }

            case 0x7D: // EMPTY_DICT (})
                stack.append(.dict(PickleDict()))

            case 0x64: // DICT (d)
                let items = try popMark(opPos)
                let d = PickleDict()
                var idx = 0
                while idx + 1 < items.count {
                    d.set(items[idx], items[idx + 1])
                    idx += 2
                }
                stack.append(.dict(d))

            case 0x73: // SETITEM (s)
                let val = try pop("SETITEM", opPos)
                let key = try pop("SETITEM", opPos)
                guard let target = stack.last else { throw PickleError.stackUnderflow("SETITEM", opPos) }
                if case .dict(let d) = target {
                    d.set(key, val)
                }

            case 0x75: // SETITEMS (u)
                let items = try popMark(opPos)
                guard let target = stack.last else { throw PickleError.stackUnderflow("SETITEMS", opPos) }
                if case .dict(let d) = target {
                    var idx = 0
                    while idx + 1 < items.count {
                        d.set(items[idx], items[idx + 1])
                        idx += 2
                    }
                }

            case 0x8F: // EMPTY_SET
                stack.append(.set([]))

            case 0x90: // ADDITEMS
                let items = try popMark(opPos)
                guard let target = stack.popLast() else { throw PickleError.stackUnderflow("ADDITEMS", opPos) }
                if case .set(var existing) = target {
                    existing.append(contentsOf: items)
                    stack.append(.set(existing))
                } else {
                    stack.append(target)
                }

            case 0x91: // FROZENSET
                let items = try popMark(opPos)
                stack.append(.set(items))

            case 0x63: // GLOBAL (c)
                let module = try readLineASCII()
                let name = try readLineASCII()
                stack.append(.globalRef(module: module, name: name))

            case 0x93: // STACK_GLOBAL
                let nameVal = try pop("STACK_GLOBAL", opPos)
                let modVal = try pop("STACK_GLOBAL", opPos)
                stack.append(.globalRef(module: modVal.stringValue ?? "", name: nameVal.stringValue ?? ""))

            case 0x52: // REDUCE (R)
                let argsVal = try pop("REDUCE", opPos)
                let callable = try pop("REDUCE", opPos)
                let args = argsVal.tupleValues ?? []
                stack.append(Self.reduce(callable: callable, args: args))

            case 0x62: // BUILD (b)
                let state = try pop("BUILD", opPos)
                let inst = try pop("BUILD", opPos)
                stack.append(Self.build(instance: inst, state: state))

            case 0x81: // NEWOBJ
                let argsVal = try pop("NEWOBJ", opPos)
                let cls = try pop("NEWOBJ", opPos)
                stack.append(Self.reduce(callable: cls, args: argsVal.tupleValues ?? []))

            case 0x92: // NEWOBJ_EX
                _ = try pop("NEWOBJ_EX kwargs", opPos)
                let argsVal = try pop("NEWOBJ_EX args", opPos)
                let cls = try pop("NEWOBJ_EX cls", opPos)
                stack.append(Self.reduce(callable: cls, args: argsVal.tupleValues ?? []))

            case 0x69: // INST (i)
                let module = try readLineASCII()
                let name = try readLineASCII()
                let args = try popMark(opPos)
                stack.append(Self.reduce(callable: .globalRef(module: module, name: name), args: args))

            case 0x6F: // OBJ (o)
                var items = try popMark(opPos)
                guard !items.isEmpty else { throw PickleError.stackUnderflow("OBJ", opPos) }
                let cls = items.removeFirst()
                stack.append(Self.reduce(callable: cls, args: items))

            case 0x50: // PERSID (P)
                let pid = try readLineASCII()
                stack.append(.string(pid))

            case 0x51: // BINPERSID (Q)
                let pid = try pop("BINPERSID", opPos)
                stack.append(Self.resolvePersistentId(pid))

            case 0x70: // PUT (p)
                let line = try readLineASCII()
                guard let idx = Int(line), let top = stack.last else {
                    throw PickleError.invalidFormat("Invalid PUT '\(line)'", opPos)
                }
                memo[idx] = top

            case 0x71: // BINPUT (q)
                let idx = Int(try readUInt8())
                guard let top = stack.last else { throw PickleError.stackUnderflow("BINPUT", opPos) }
                memo[idx] = top

            case 0x72: // LONG_BINPUT (r)
                let idx = Int(try readUInt32LE())
                guard let top = stack.last else { throw PickleError.stackUnderflow("LONG_BINPUT", opPos) }
                memo[idx] = top

            case 0x94: // MEMOIZE
                guard let top = stack.last else { throw PickleError.stackUnderflow("MEMOIZE", opPos) }
                memo[memo.count] = top

            case 0x67: // GET (g)
                let line = try readLineASCII()
                guard let idx = Int(line), let val = memo[idx] else {
                    throw PickleError.invalidFormat("Missing GET memo '\(line)'", opPos)
                }
                stack.append(val)

            case 0x68: // BINGET (h)
                let idx = Int(try readUInt8())
                guard let val = memo[idx] else {
                    throw PickleError.invalidFormat("Missing BINGET memo \(idx)", opPos)
                }
                stack.append(val)

            case 0x6A: // LONG_BINGET (j)
                let idx = Int(try readUInt32LE())
                guard let val = memo[idx] else {
                    throw PickleError.invalidFormat("Missing LONG_BINGET memo \(idx)", opPos)
                }
                stack.append(val)

            case 0x97: // READONLY_BUFFER
                break

            case 0x98: // NEXT_BUFFER
                stack.append(.bytes(Data()))

            default:
                throw PickleError.unsupportedOpcode(op, opPos)
            }
        }
        throw PickleError.invalidFormat("Stream ended without STOP opcode", pos)
    }

    private static func resolvePersistentId(_ pid: PickleValue) -> PickleValue {
        guard let parts = pid.tupleValues, parts.count >= 5,
              parts[0].stringValue == "storage" else {
            return .object(PickleObject(typeName: "persid", args: [pid]))
        }
        let storageClass: String
        switch parts[1] {
        case .globalRef(let m, let n):
            storageClass = m.isEmpty ? n : "\(m).\(n)"
        case .string(let s):
            storageClass = s
        default:
            storageClass = "FloatStorage"
        }
        let key = parts[2].stringValue ?? String(parts[2].intValue ?? 0)
        let location = parts[3].stringValue ?? "cpu"
        let numElements = parts[4].intValue ?? 0
        guard let dtype = TorchDType.fromStorageClass(storageClass) else {
            return .object(PickleObject(typeName: storageClass, args: parts))
        }
        return .storage(TorchStorage(dtype: dtype, key: key, location: location, numElements: numElements))
    }

    private static func reduce(callable: PickleValue, args: [PickleValue]) -> PickleValue {
        let fullName: String
        if case .globalRef(let m, let n) = callable {
            fullName = m.isEmpty ? n : "\(m).\(n)"
        } else {
            return .object(PickleObject(typeName: "unknown", args: args))
        }

        switch fullName {
        case "collections.OrderedDict", "builtins.dict":
            let d = PickleDict()
            if let first = args.first {
                if let pairs = first.listValues {
                    for pair in pairs {
                        if let kv = pair.tupleValues, kv.count == 2 {
                            d.set(kv[0], kv[1])
                        }
                    }
                } else if let existing = first.dictValue {
                    for (k, v) in existing.entries { d.set(k, v) }
                }
            }
            return .dict(d)

        case "torch._utils._rebuild_tensor_v2", "torch._utils._rebuild_tensor":
            // (storage, storage_offset, size, stride, requires_grad, backward_hooks)
            if args.count >= 4, case .storage(let storage) = args[0] {
                let offset = args[1].intValue ?? 0
                let shape = args[2].intArray ?? []
                let stride = args[3].intArray ?? []
                let reqGrad = (args.count >= 5 ? args[4].boolValue : nil) ?? false
                return .tensor(TorchTensorRef(
                    storage: storage,
                    storageOffset: offset,
                    shape: shape,
                    stride: stride,
                    requiresGrad: reqGrad
                ))
            }

        case "torch._utils._rebuild_tensor_v3":
            if args.count >= 4, case .storage(let storage) = args[0] {
                let offset = args[1].intValue ?? 0
                let shape = args[2].intArray ?? []
                let stride = args[3].intArray ?? []
                let reqGrad = (args.count >= 5 ? args[4].boolValue : nil) ?? false
                return .tensor(TorchTensorRef(
                    storage: storage,
                    storageOffset: offset,
                    shape: shape,
                    stride: stride,
                    requiresGrad: reqGrad
                ))
            }

        case "torch._utils._rebuild_parameter", "torch.nn.parameter._rebuild_parameter",
             "torch._utils._rebuild_parameter_with_state":
            if let inner = args.first {
                return inner
            }

        case "_codecs.encode":
            if let str = args.first?.stringValue {
                return .bytes(Data(str.utf8.map { $0 }))
            }
            if let b = args.first, case .bytes(let data) = b {
                return .bytes(data)
            }

        case "builtins.slice":
            return .object(PickleObject(typeName: "slice", args: args))

        case "builtins.set", "builtins.frozenset":
            if let list = args.first?.listValues { return .set(list) }
            if let tuple = args.first?.tupleValues { return .set(tuple) }
            return .set([])

        case "builtins.getattr":
            if args.count == 2, let name = args[1].stringValue {
                return .globalRef(module: "getattr", name: name)
            }

        default:
            break
        }

        return .object(PickleObject(typeName: fullName, args: args))
    }

    private static func build(instance: PickleValue, state: PickleValue) -> PickleValue {
        switch instance {
        case .object(let obj):
            obj.state = state
            return .object(obj)
        case .dict(let d):
            if let stateDict = state.dictValue {
                for (k, v) in stateDict.entries { d.set(k, v) }
            }
            return .dict(d)
        default:
            return instance
        }
    }

    private static func decodeSignedLittleEndian(_ raw: [UInt8]) -> PickleValue {
        guard !raw.isEmpty else { return .int(0) }
        if raw.count <= 8 {
            var val: UInt64 = 0
            for (i, b) in raw.enumerated() {
                val |= UInt64(b) << (8 * i)
            }
            // Sign extend if highest bit is set.
            if (raw.last! & 0x80) != 0 && raw.count < 8 {
                for i in raw.count..<8 {
                    val |= UInt64(0xFF) << (8 * i)
                }
            }
            return .int(Int64(bitPattern: val))
        }
        return .bytes(Data(raw))
    }

    private static func unquotePythonString(_ s: String) -> String {
        var out = s
        if (out.hasPrefix("'") && out.hasSuffix("'")) || (out.hasPrefix("\"") && out.hasSuffix("\"")) {
            if out.count >= 2 {
                out.removeFirst()
                out.removeLast()
            }
        }
        return out
    }

    private mutating func pop(_ op: String, _ opPos: Int) throws -> PickleValue {
        guard let v = stack.popLast() else {
            throw PickleError.stackUnderflow(op, opPos)
        }
        return v
    }

    private mutating func popMark(_ opPos: Int) throws -> [PickleValue] {
        var idx = stack.count - 1
        while idx >= 0 {
            if case .mark = stack[idx] {
                let items = Array(stack[(idx + 1)...])
                stack.removeSubrange(idx...)
                return items
            }
            idx -= 1
        }
        throw PickleError.invalidFormat("MARK not found on stack", opPos)
    }

    @inline(__always)
    private mutating func readUInt8() throws -> UInt8 {
        guard pos < bytes.count else { throw PickleError.unexpectedEOF(pos) }
        let b = bytes[pos]
        pos += 1
        return b
    }

    @inline(__always)
    private mutating func readUInt16LE() throws -> UInt16 {
        guard pos + 2 <= bytes.count else { throw PickleError.unexpectedEOF(pos) }
        let v = UInt16(bytes[pos]) | (UInt16(bytes[pos + 1]) << 8)
        pos += 2
        return v
    }

    @inline(__always)
    private mutating func readUInt32LE() throws -> UInt32 {
        guard pos + 4 <= bytes.count else { throw PickleError.unexpectedEOF(pos) }
        let v = UInt32(bytes[pos])
            | (UInt32(bytes[pos + 1]) << 8)
            | (UInt32(bytes[pos + 2]) << 16)
            | (UInt32(bytes[pos + 3]) << 24)
        pos += 4
        return v
    }

    @inline(__always)
    private mutating func readUInt64LE() throws -> UInt64 {
        let lo = UInt64(try readUInt32LE())
        let hi = UInt64(try readUInt32LE())
        return lo | (hi << 32)
    }

    @inline(__always)
    private mutating func readUInt64BE() throws -> UInt64 {
        guard pos + 8 <= bytes.count else { throw PickleError.unexpectedEOF(pos) }
        var v: UInt64 = 0
        for i in 0..<8 {
            v = (v << 8) | UInt64(bytes[pos + i])
        }
        pos += 8
        return v
    }

    private mutating func readBytes(_ count: Int) throws -> [UInt8] {
        guard count >= 0 && pos + count <= bytes.count else { throw PickleError.unexpectedEOF(pos) }
        let slice = Array(bytes[pos..<(pos + count)])
        pos += count
        return slice
    }

    private mutating func readLineASCII() throws -> String {
        let start = pos
        while pos < bytes.count && bytes[pos] != 0x0A {
            pos += 1
        }
        guard pos < bytes.count else { throw PickleError.unexpectedEOF(start) }
        let lineBytes = bytes[start..<pos]
        pos += 1 // consume '\n'
        return String(decoding: lineBytes, as: UTF8.self)
    }
}
