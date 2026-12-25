import Foundation

public enum WeightTransformError: Error, CustomStringConvertible {
    case unsupportedDType(String, TorchDType)
    case invalidShape(String, [Int])
    case storageBoundsError(String)

    public var description: String {
        switch self {
        case .unsupportedDType(let name, let dt): return "Unsupported dtype \(dt.rawValue) for tensor \(name)"
        case .invalidShape(let name, let shape): return "Invalid shape \(shape) for tensor \(name)"
        case .storageBoundsError(let name): return "Storage out of bounds for tensor \(name)"
        }
    }
}

public enum WeightTransforms {
    public static func elementCount(_ shape: [Int]) -> Int {
        shape.reduce(1, *)
    }

    /// Reads a tensor's elements into a contiguous Float32 array, honoring storage offset and strides.
    public static func readAsFloat32(
        name: String,
        ref: TorchTensorRef,
        archive: ZipArchive,
        dataPrefix: String
    ) throws -> [Float] {
        let entryName = "\(dataPrefix)data/\(ref.storage.key)"
        let count = elementCount(ref.shape)
        if count == 0 { return [] }

        return try archive.withEntryBytes(named: entryName) { raw -> [Float] in
            let dtype = ref.storage.dtype
            let bw = dtype.byteWidth

            guard let base = raw.baseAddress else {
                throw WeightTransformError.storageBoundsError(name)
            }

            if isContiguousLayout(shape: ref.shape, stride: ref.stride) {
                let startByte = ref.storageOffset * bw
                guard startByte + count * bw <= raw.count else {
                    throw WeightTransformError.storageBoundsError("\(name) (need \(startByte + count * bw), have \(raw.count))")
                }
                return try decodeContiguousToFloat32(
                    name: name,
                    ptr: base.advanced(by: startByte),
                    count: count,
                    dtype: dtype
                )
            }

            var out = [Float](repeating: 0, count: count)
            let dims = ref.shape.count
            var coords = [Int](repeating: 0, count: dims)

            for outIdx in 0..<count {
                var elemIdx = ref.storageOffset
                for d in 0..<dims {
                    elemIdx += coords[d] * ref.stride[d]
                }
                let byteOff = elemIdx * bw
                guard byteOff + bw <= raw.count else {
                    throw WeightTransformError.storageBoundsError(name)
                }
                out[outIdx] = try readScalarAsFloat32(name: name, ptr: base.advanced(by: byteOff), dtype: dtype)

                var d = dims - 1
                while d >= 0 {
                    coords[d] += 1
                    if coords[d] < ref.shape[d] { break }
                    coords[d] = 0
                    d -= 1
                }
            }
            return out
        }
    }

    public static func isContiguousLayout(shape: [Int], stride: [Int]) -> Bool {
        guard shape.count == stride.count else { return false }
        var expected = 1
        for i in (0..<shape.count).reversed() {
            if shape[i] != 1 && stride[i] != expected {
                return false
            }
            expected *= shape[i]
        }
        return true
    }

    private static func decodeContiguousToFloat32(
        name: String,
        ptr: UnsafeRawPointer,
        count: Int,
        dtype: TorchDType
    ) throws -> [Float] {
        var out = [Float](repeating: 0, count: count)
        if dtype == .f32 {
            memcpy(&out, ptr, count * 4)
            return out
        }
        let bw = dtype.byteWidth
        for i in 0..<count {
            out[i] = try readScalarAsFloat32(name: name, ptr: ptr.advanced(by: i * bw), dtype: dtype)
        }
        return out
    }

    private static func readScalarAsFloat32(name: String, ptr: UnsafeRawPointer, dtype: TorchDType) throws -> Float {
        switch dtype {
        case .f32:
            return ptr.loadUnaligned(as: Float.self)
        case .f16:
            return Float(Float16(bitPattern: ptr.loadUnaligned(as: UInt16.self)))
        case .bf16:
            return Float(bitPattern: UInt32(ptr.loadUnaligned(as: UInt16.self)) << 16)
        case .f64:
            return Float(ptr.loadUnaligned(as: Double.self))
        case .i64:
            return Float(ptr.loadUnaligned(as: Int64.self))
        case .i32:
            return Float(ptr.loadUnaligned(as: Int32.self))
        default:
            throw WeightTransformError.unsupportedDType(name, dtype)
        }
    }

    /// Folds PyTorch weight normalization (dim=2) for Fairseq pos_conv:
    /// weight_g: [1, 1, K], weight_v: [O, I, K] -> weight: [O, I, K]
    public static func foldWeightNormDim2(
        name: String,
        weightG: [Float],
        shapeG: [Int],
        weightV: [Float],
        shapeV: [Int]
    ) throws -> [Float] {
        guard shapeV.count == 3 else {
            throw WeightTransformError.invalidShape("\(name) weight_v", shapeV)
        }
        let O = shapeV[0]
        let I = shapeV[1]
        let K = shapeV[2]
        guard elementCount(shapeG) == K else {
            throw WeightTransformError.invalidShape("\(name) weight_g", shapeG)
        }

        // L2 norm over (O, I) for each k, accumulated in Double for accuracy.
        var sumSq = [Double](repeating: 0, count: K)
        for row in 0..<(O * I) {
            for k in 0..<K {
                let v = Double(weightV[row * K + k])
                sumSq[k] += v * v
            }
        }
        let scale = (0..<K).map { Double(weightG[$0]) / max(sumSq[$0].squareRoot(), 1e-12) }

        var out = [Float](repeating: 0, count: O * I * K)
        for row in 0..<(O * I) {
            for k in 0..<K {
                out[row * K + k] = Float(Double(weightV[row * K + k]) * scale[k])
            }
        }
        return out
    }

    /// Conv1d: [O, I, K] -> [O, K, I]
    public static func transposeConv1d(_ src: [Float], shape: [Int]) -> ([Float], [Int]) {
        precondition(shape.count == 3)
        return moveChannelsLast(src, shape: shape)
    }

    /// Conv2d: [O, I, kH, kW] -> [O, kH, kW, I]
    public static func transposeConv2d(_ src: [Float], shape: [Int]) -> ([Float], [Int]) {
        precondition(shape.count == 4)
        return moveChannelsLast(src, shape: shape)
    }

    /// Conv3d: [O, I, kD, kH, kW] -> [O, kD, kH, kW, I]
    public static func transposeConv3d(_ src: [Float], shape: [Int]) -> ([Float], [Int]) {
        precondition(shape.count == 5)
        return moveChannelsLast(src, shape: shape)
    }

    /// [O, I, spatial...] -> [O, spatial..., I]
    private static func moveChannelsLast(_ src: [Float], shape: [Int]) -> ([Float], [Int]) {
        let O = shape[0], I = shape[1]
        let spatial = elementCount(Array(shape[2...]))
        var dst = [Float](repeating: 0, count: src.count)
        for o in 0..<O {
            let oOff = o * I * spatial
            for i in 0..<I {
                for s in 0..<spatial {
                    dst[oOff + s * I + i] = src[oOff + i * spatial + s]
                }
            }
        }
        return (dst, [O] + Array(shape[2...]) + [I])
    }

    public static func float32ToRawBytes(_ values: [Float], dtype: TorchDType) -> Data {
        switch dtype {
        case .f32:
            return values.withUnsafeBufferPointer { Data(buffer: $0) }
        case .f16:
            return values.map { Float16($0).bitPattern }.withUnsafeBufferPointer { Data(buffer: $0) }
        default:
            fatalError("Unsupported export dtype \(dtype)")
        }
    }
}
