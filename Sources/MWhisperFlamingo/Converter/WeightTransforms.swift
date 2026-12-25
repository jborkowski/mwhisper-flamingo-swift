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
            let isContiguous = isContiguousLayout(shape: ref.shape, stride: ref.stride)

            guard let base = raw.baseAddress else {
                throw WeightTransformError.storageBoundsError(name)
            }

            if isContiguous {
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
            } else {
                var out = [Float](repeating: 0, count: count)
                let dims = ref.shape.count
                var coords = [Int](repeating: 0, count: dims)
                let strideArr = ref.stride
                let shapeArr = ref.shape
                let baseOffset = ref.storageOffset

                for outIdx in 0..<count {
                    var elemIdx = baseOffset
                    for d in 0..<dims {
                        elemIdx += coords[d] * strideArr[d]
                    }
                    let byteOff = elemIdx * bw
                    guard byteOff + bw <= raw.count else {
                        throw WeightTransformError.storageBoundsError(name)
                    }
                    out[outIdx] = try readScalarAsFloat32(name: name, ptr: base.advanced(by: byteOff), dtype: dtype)

                    var d = dims - 1
                    while d >= 0 {
                        coords[d] += 1
                        if coords[d] < shapeArr[d] { break }
                        coords[d] = 0
                        d -= 1
                    }
                }
                return out
            }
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
        switch dtype {
        case .f32:
            memcpy(&out, ptr, count * 4)
        case .f16:
            let p = ptr.assumingMemoryBound(to: UInt16.self)
            for i in 0..<count {
                out[i] = Float(Float16(bitPattern: p[i]))
            }
        case .bf16:
            let p = ptr.assumingMemoryBound(to: UInt16.self)
            for i in 0..<count {
                let bits = UInt32(p[i]) << 16
                out[i] = Float(bitPattern: bits)
            }
        case .f64:
            let p = ptr.assumingMemoryBound(to: Double.self)
            for i in 0..<count {
                out[i] = Float(p[i])
            }
        case .i64:
            let p = ptr.assumingMemoryBound(to: Int64.self)
            for i in 0..<count {
                out[i] = Float(p[i])
            }
        case .i32:
            let p = ptr.assumingMemoryBound(to: Int32.self)
            for i in 0..<count {
                out[i] = Float(p[i])
            }
        default:
            throw WeightTransformError.unsupportedDType(name, dtype)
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

        // Compute L2 norm over (O, I) for each k in 0..<K in Double for accuracy.
        var sumSq = [Double](repeating: 0, count: K)
        for o in 0..<O {
            let oOff = o * I * K
            for i in 0..<I {
                let rowOff = oOff + i * K
                for k in 0..<K {
                    let v = Double(weightV[rowOff + k])
                    sumSq[k] += v * v
                }
            }
        }

        var scale = [Double](repeating: 0, count: K)
        for k in 0..<K {
            let norm = max(sumSq[k].squareRoot(), 1e-12)
            scale[k] = Double(weightG[k]) / norm
        }

        var out = [Float](repeating: 0, count: O * I * K)
        for o in 0..<O {
            let oOff = o * I * K
            for i in 0..<I {
                let rowOff = oOff + i * K
                for k in 0..<K {
                    out[rowOff + k] = Float(Double(weightV[rowOff + k]) * scale[k])
                }
            }
        }
        return out
    }

    /// Conv1d: [O, I, K] -> [O, K, I]
    public static func transposeConv1d(_ src: [Float], shape: [Int]) -> ([Float], [Int]) {
        precondition(shape.count == 3)
        let O = shape[0], I = shape[1], K = shape[2]
        var dst = [Float](repeating: 0, count: O * K * I)
        for o in 0..<O {
            let oSrc = o * I * K
            let oDst = o * K * I
            for i in 0..<I {
                for k in 0..<K {
                    dst[oDst + k * I + i] = src[oSrc + i * K + k]
                }
            }
        }
        return (dst, [O, K, I])
    }

    /// Conv2d: [O, I, kH, kW] -> [O, kH, kW, I]
    public static func transposeConv2d(_ src: [Float], shape: [Int]) -> ([Float], [Int]) {
        precondition(shape.count == 4)
        let O = shape[0], I = shape[1], H = shape[2], W = shape[3]
        let HW = H * W
        var dst = [Float](repeating: 0, count: O * HW * I)
        for o in 0..<O {
            let oSrc = o * I * HW
            let oDst = o * HW * I
            for i in 0..<I {
                for hw in 0..<HW {
                    dst[oDst + hw * I + i] = src[oSrc + i * HW + hw]
                }
            }
        }
        return (dst, [O, H, W, I])
    }

    /// Conv3d: [O, I, kD, kH, kW] -> [O, kD, kH, kW, I]
    public static func transposeConv3d(_ src: [Float], shape: [Int]) -> ([Float], [Int]) {
        precondition(shape.count == 5)
        let O = shape[0], I = shape[1], D = shape[2], H = shape[3], W = shape[4]
        let DHW = D * H * W
        var dst = [Float](repeating: 0, count: O * DHW * I)
        for o in 0..<O {
            let oSrc = o * I * DHW
            let oDst = o * DHW * I
            for i in 0..<I {
                for dhw in 0..<DHW {
                    dst[oDst + dhw * I + i] = src[oSrc + i * DHW + dhw]
                }
            }
        }
        return (dst, [O, D, H, W, I])
    }

    public static func float32ToRawBytes(_ values: [Float], dtype: TorchDType) -> Data {
        switch dtype {
        case .f32:
            return values.withUnsafeBufferPointer { Data(buffer: $0) }
        case .f16:
            var f16 = [UInt16](repeating: 0, count: values.count)
            for i in 0..<values.count {
                f16[i] = Float16(values[i]).bitPattern
            }
            return f16.withUnsafeBufferPointer { Data(buffer: $0) }
        default:
            fatalError("Unsupported export dtype \(dtype)")
        }
    }
}
