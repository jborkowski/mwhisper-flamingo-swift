#if canImport(CoreAI)
import CoreAI
import Foundation

@available(macOS 27, *)
package struct FaceExpressions: Sendable {
    private let function: InferenceFunction

    // MediaPipe face_blendshapes_graph.cc specifies pixel coordinates in this order.
    private static let indices = [
        0, 1, 4, 5, 6, 7, 8, 10, 13, 14, 17, 21, 33, 37, 39, 40, 46, 52,
        53, 54, 55, 58, 61, 63, 65, 66, 67, 70, 78, 80, 81, 82, 84, 87, 88, 91,
        93, 95, 103, 105, 107, 109, 127, 132, 133, 136, 144, 145, 146, 148, 149, 150, 152, 153,
        154, 155, 157, 158, 159, 160, 161, 162, 163, 168, 172, 173, 176, 178, 181, 185, 191, 195,
        197, 234, 246, 249, 251, 263, 267, 269, 270, 276, 282, 283, 284, 285, 288, 291, 293, 295,
        296, 297, 300, 308, 310, 311, 312, 314, 317, 318, 321, 323, 324, 332, 334, 336, 338, 356,
        361, 362, 365, 373, 374, 375, 377, 378, 379, 380, 381, 382, 384, 385, 386, 387, 388, 389,
        390, 397, 398, 400, 402, 405, 409, 415, 454, 466, 468, 469, 470, 471, 472, 473, 474, 475,
        476, 477
    ]
    private static let names = [
        "_neutral", "browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft",
        "browOuterUpRight", "cheekPuff", "cheekSquintLeft", "cheekSquintRight", "eyeBlinkLeft",
        "eyeBlinkRight", "eyeLookDownLeft", "eyeLookDownRight", "eyeLookInLeft", "eyeLookInRight",
        "eyeLookOutLeft", "eyeLookOutRight", "eyeLookUpLeft", "eyeLookUpRight", "eyeSquintLeft",
        "eyeSquintRight", "eyeWideLeft", "eyeWideRight", "jawForward", "jawLeft",
        "jawOpen", "jawRight", "mouthClose", "mouthDimpleLeft", "mouthDimpleRight",
        "mouthFrownLeft", "mouthFrownRight", "mouthFunnel", "mouthLeft", "mouthLowerDownLeft",
        "mouthLowerDownRight", "mouthPressLeft", "mouthPressRight", "mouthPucker", "mouthRight",
        "mouthRollLower", "mouthRollUpper", "mouthShrugLower", "mouthShrugUpper", "mouthSmileLeft",
        "mouthSmileRight", "mouthStretchLeft", "mouthStretchRight", "mouthUpperUpLeft", "mouthUpperUpRight",
        "noseSneerLeft", "noseSneerRight"
    ]

    package init() async throws {
        guard ComputeUnitKind.availableKinds.contains(.neuralEngine) else {
            throw LiveD435CaptureError.pipelineInitFailed("Blendshapes require Apple Neural Engine")
        }
        guard let path = LiveD435Capture.resolveFaceLandmarkerModelPath() else {
            throw LiveD435CaptureError.faceLandmarkerModelNotFound(LiveD435Capture.candidateModelPaths())
        }
        let url = URL(fileURLWithPath: path).deletingLastPathComponent()
            .appendingPathComponent("face_blendshapes.aimodel")
        let options = SpecializationOptions(preferredComputeUnitKind: .neuralEngine)
        let model = try await AIModel(contentsOf: url, options: options)
        guard let function = try model.loadFunction(named: "serving_default") else {
            throw LiveD435CaptureError.pipelineInitFailed("Missing blendshape function")
        }
        self.function = function
    }

    package func predict(_ points: [SIMD2<Float>]) async throws -> [(name: String, score: Float)] {
        guard points.count == LipDepthSampler.faceLandmarkCount else {
            throw LiveD435CaptureError.pipelineInitFailed("Expected 478 face landmarks")
        }
        var coordinates = [Float]()
        coordinates.reserveCapacity(Self.indices.count * 2)
        for index in Self.indices {
            let point = points[index]
            guard point.x.isFinite, point.y.isFinite else {
                throw LiveD435CaptureError.pipelineInitFailed("Invalid face landmark")
            }
            coordinates.append(point.x)
            coordinates.append(point.y)
        }
        let input = NDArray(scalars: coordinates, shape: [1, Self.indices.count, 2])
        var outputs = try await function.run(inputs: ["input_points": input])
        guard let name = function.descriptor.outputNames.first, let values = outputs.remove(name)?.ndArray,
              values.shape == [Self.names.count], values.scalarType == .float16 else {
            throw LiveD435CaptureError.pipelineInitFailed("Expected 52 FP16 blendshape scores")
        }
        let view = values.view(as: Float16.self)
        var scores = [(name: String, score: Float)]()
        scores.reserveCapacity(Self.names.count)
        for (index, name) in Self.names.enumerated() {
            scores.append((name, Float(view[scalarAt: [index]])))
        }
        return scores
    }
}
#endif
