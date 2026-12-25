import Darwin
import Foundation
import IOKit
import Metal
import MLX

final class TrackerTimings {
    private let lock = NSLock()
    private var totalNs: UInt64 = 0
    private var frames = 0

    func record(_ durationNs: UInt64) {
        lock.withLock {
            totalNs += durationNs
            frames += 1
        }
    }

    func takeMeanMilliseconds() -> Double? {
        lock.withLock {
            guard frames > 0 else { return nil }
            defer {
                totalNs = 0
                frames = 0
            }
            return Double(totalNs) / Double(frames) / 1e6
        }
    }
}

public struct LiveResources: Sendable {
    let wallTicks: UInt64
    let cpuTicks: UInt64?
    let footprint: UInt64?
    let gpuPercent: Int?
    let mlxBytes: Int

    public init() {
        var usage = rusage_info_v6()
        let status = withUnsafeMutablePointer(to: &usage) { pointer in
            pointer.withMemoryRebound(to: rusage_info_t?.self, capacity: 1) {
                proc_pid_rusage(getpid(), RUSAGE_INFO_V6, $0)
            }
        }
        wallTicks = mach_absolute_time()
        cpuTicks = status == 0 ? usage.ri_user_time + usage.ri_system_time : nil
        footprint = status == 0 ? usage.ri_phys_footprint : nil
        gpuPercent = Self.deviceUtilization()
        mlxBytes = Memory.activeMemory
    }

    private static func deviceUtilization() -> Int? {
        guard let device = MTLCreateSystemDefaultDevice() else { return nil }
        let service = IOServiceGetMatchingService(kIOMainPortDefault, IORegistryEntryIDMatching(device.registryID))
        guard service != 0 else { return nil }
        defer { IOObjectRelease(service) }
        let stats = IORegistryEntryCreateCFProperty(
            service, "PerformanceStatistics" as CFString, kCFAllocatorDefault, 0
        )?.takeRetainedValue() as? [String: Any]
        guard let percent = stats?["Device Utilization %"] as? Int, (0...100).contains(percent) else { return nil }
        return percent
    }

    static func cpuPercent(elapsed: UInt64, busy: UInt64) -> Double? {
        guard elapsed > 0 else { return nil }
        return 100 * Double(busy) / Double(elapsed)
    }

    public func summary(since previous: Self?, trackerMs: Double?) -> String {
        var cpu = "—"
        if let previous, let before = previous.cpuTicks, let cpuTicks, cpuTicks >= before,
           wallTicks > previous.wallTicks,
           let percent = Self.cpuPercent(elapsed: wallTicks - previous.wallTicks, busy: cpuTicks - before) {
            cpu = String(format: "%.0f%%", percent)
        }
        let ram = footprint.map { String(format: "%.2f GiB", Double($0) / 1_073_741_824) } ?? "—"
        let gpu = gpuPercent.map { "\($0)%" } ?? "—"
        let tracker = trackerMs.map { String(format: "%.1f ms/frame", $0) } ?? "—"
        return "App CPU \(cpu) · RAM \(ram) · Mac GPU \(gpu) · MLX \(mlxBytes / 1_048_576) MiB · ANE tracker \(tracker)"
    }
}
