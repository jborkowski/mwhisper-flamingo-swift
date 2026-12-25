import Foundation

/// Deterministic timestamp-based frame pacer targeting a fixed frame rate (default 25 fps).
public struct FramePacer: Sendable {
    public let targetFPS: Double
    public let frameInterval: Double
    private var nextEmitTime: Double?

    public init(targetFPS: Double = 25.0) {
        precondition(targetFPS > 0, "targetFPS must be positive")
        self.targetFPS = targetFPS
        self.frameInterval = 1.0 / targetFPS
    }

    /// Returns `true` when the frame at `timestampSeconds` should be emitted to match `targetFPS`.
    public mutating func shouldEmit(timestampSeconds: Double) -> Bool {
        guard let next = nextEmitTime else {
            nextEmitTime = timestampSeconds + frameInterval
            return true
        }
        // Small 1 ms jitter tolerance avoids dropping legitimate 25 fps frames due to clock rounding.
        if timestampSeconds + 0.001 < next {
            return false
        }
        let advanced = next + frameInterval
        if timestampSeconds - advanced > frameInterval {
            // Reset schedule after a stall to prevent burst catch-up frames.
            nextEmitTime = timestampSeconds + frameInterval
        } else {
            nextEmitTime = advanced
        }
        return true
    }

    public mutating func reset() {
        nextEmitTime = nil
    }
}
