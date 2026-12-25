#include "d435_signal_bus.h"

#include <CoreFoundation/CoreFoundation.h>
#include <errno.h>
#include <fcntl.h>
#include <mach/mach_time.h>
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

static_assert(sizeof(D435ClockAndQualityMeta) == 64, "D435ClockAndQualityMeta must be 64 B");
static_assert(sizeof(D435FacePose3DSlot) == 192, "D435FacePose3DSlot must be 192 B");
static_assert(sizeof(D435Landmarks3DSlot) == 12288, "D435Landmarks3DSlot must be 12 KB");
static_assert(sizeof(D435MouthRoi88Slot) == 40960, "D435MouthRoi88Slot must be 40 KB");
static_assert(sizeof(D435LipMaskSlot) == 16448, "D435LipMaskSlot must be 16,448 B");
static_assert(sizeof(D435RawCaptureSlotMeta) == 128, "D435RawCaptureSlotMeta must be 128 B");
static_assert(sizeof(D435SpscRingHeader) == 384, "D435SpscRingHeader must be 3 x 128 B");
static_assert(offsetof(D435SpscRingHeader, write_idx) == 128, "write_idx must sit on cache line 1");
static_assert(offsetof(D435SpscRingHeader, read_idx) == 256, "read_idx must sit on cache line 2");

namespace {

std::atomic<uint32_t> g_shm_seq{1};

const mach_timebase_info_data_t& cached_timebase() {
    static mach_timebase_info_data_t tb = []() {
        mach_timebase_info_data_t info{};
        mach_timebase_info(&info);
        if (info.denom == 0) {
            info.numer = 1;
            info.denom = 1;
        }
        return info;
    }();
    return tb;
}

bool is_power_of_two(uint32_t v) {
    return v != 0 && (v & (v - 1)) == 0;
}

size_t round_up_page(size_t bytes) {
    const size_t page = static_cast<size_t>(vm_page_size > 0 ? vm_page_size : 16384);
    if (bytes == 0) return page;
    return ((bytes + page - 1) / page) * page;
}

struct PodAndSizePayload {
    D435FormatPod pod;
    uint64_t mapped_bytes;
};

}  // namespace

extern "C" {

uint64_t d435_clock_uptime_raw_ns(void) {
    /* CLOCK_UPTIME_RAW pauses during system sleep, matching CoreAudio AudioTimeStamp.mHostTime. */
    return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
}

uint64_t d435_mach_host_ticks_to_ns(uint64_t ticks) {
    const auto& tb = cached_timebase();
    if (tb.numer == tb.denom) return ticks;
    return static_cast<uint64_t>((static_cast<__uint128_t>(ticks) * tb.numer) / tb.denom);
}

int d435_spsc_init(D435SpscRingHeader* hdr, uint32_t capacity, uint32_t slot_stride_bytes) {
    if (!hdr || !is_power_of_two(capacity) || slot_stride_bytes == 0) return -1;
    std::memset(hdr, 0, sizeof(*hdr));
    hdr->magic = D435_RING_MAGIC;
    hdr->capacity = capacity;
    hdr->slot_stride_bytes = slot_stride_bytes;
    __atomic_store_n(&hdr->write_idx, 0ULL, __ATOMIC_RELEASE);
    __atomic_store_n(&hdr->read_idx, 0ULL, __ATOMIC_RELEASE);
    return 0;
}

int32_t d435_spsc_acquire_write_slot(D435SpscRingHeader* hdr) {
    if (!hdr || hdr->magic != D435_RING_MAGIC || hdr->capacity == 0) return -1;
    const uint64_t w = __atomic_load_n(&hdr->write_idx, __ATOMIC_RELAXED);
    const uint64_t r = __atomic_load_n(&hdr->read_idx, __ATOMIC_ACQUIRE);
    if (w - r >= static_cast<uint64_t>(hdr->capacity)) return -1;
    return static_cast<int32_t>(w & (hdr->capacity - 1u));
}

void d435_spsc_publish_write(D435SpscRingHeader* hdr) {
    if (!hdr || hdr->magic != D435_RING_MAGIC) return;
    const uint64_t w = __atomic_load_n(&hdr->write_idx, __ATOMIC_RELAXED);
    __atomic_store_n(&hdr->write_idx, w + 1ULL, __ATOMIC_RELEASE);
}

int32_t d435_spsc_peek_latest_read_slot(D435SpscRingHeader* hdr, uint32_t* out_skipped) {
    if (out_skipped) *out_skipped = 0;
    if (!hdr || hdr->magic != D435_RING_MAGIC || hdr->capacity == 0) return -1;
    const uint64_t w = __atomic_load_n(&hdr->write_idx, __ATOMIC_ACQUIRE);
    const uint64_t r = __atomic_load_n(&hdr->read_idx, __ATOMIC_RELAXED);
    if (w == r) return -1;
    const uint64_t latest = w - 1ULL;
    if (latest > r) {
        if (out_skipped) *out_skipped = static_cast<uint32_t>(latest - r);
        /* Release older unconsumed slots immediately while keeping `latest` pinned. */
        __atomic_store_n(&hdr->read_idx, latest, __ATOMIC_RELEASE);
    }
    return static_cast<int32_t>(latest & (hdr->capacity - 1u));
}

int32_t d435_spsc_consume_next_read_slot(D435SpscRingHeader* hdr) {
    if (!hdr || hdr->magic != D435_RING_MAGIC || hdr->capacity == 0) return -1;
    const uint64_t w = __atomic_load_n(&hdr->write_idx, __ATOMIC_ACQUIRE);
    const uint64_t r = __atomic_load_n(&hdr->read_idx, __ATOMIC_RELAXED);
    if (w == r) return -1;
    return static_cast<int32_t>(r & (hdr->capacity - 1u));
}

void d435_spsc_release_read(D435SpscRingHeader* hdr) {
    if (!hdr || hdr->magic != D435_RING_MAGIC) return;
    const uint64_t r = __atomic_load_n(&hdr->read_idx, __ATOMIC_RELAXED);
    __atomic_store_n(&hdr->read_idx, r + 1ULL, __ATOMIC_RELEASE);
}

uint64_t d435_spsc_available(const D435SpscRingHeader* hdr) {
    if (!hdr || hdr->magic != D435_RING_MAGIC) return 0;
    const uint64_t w = __atomic_load_n(&hdr->write_idx, __ATOMIC_ACQUIRE);
    const uint64_t r = __atomic_load_n(&hdr->read_idx, __ATOMIC_ACQUIRE);
    return w >= r ? (w - r) : 0;
}

int d435_shm_create_unlinked(size_t requested_bytes, size_t* out_mapped_bytes, void** out_addr) {
    if (!out_mapped_bytes || !out_addr) return -1;
    *out_mapped_bytes = 0;
    *out_addr = nullptr;

    const size_t mapped_bytes = round_up_page(requested_bytes);
    const uint32_t pid = static_cast<uint32_t>(getpid());

    int fd = -1;
    char name[32];
    for (int attempt = 0; attempt < 16; ++attempt) {
        const uint32_t seq = g_shm_seq.fetch_add(1u, std::memory_order_relaxed) & 0xFFFFu;
        /* Darwin PSHMNAMLEN is 31 bytes; keep the name <= 20 chars including leading '/'. */
        snprintf(name, sizeof(name), "/mw435_%08x_%04x", pid, seq);
        fd = shm_open(name, O_RDWR | O_CREAT | O_EXCL, 0600);
        if (fd >= 0) break;
        if (errno != EEXIST) return -1;
    }
    if (fd < 0) return -1;

    /* Unlink immediately so no stale object or filesystem path remains visible to other users. */
    shm_unlink(name);

    if (ftruncate(fd, static_cast<off_t>(mapped_bytes)) != 0) {
        close(fd);
        return -1;
    }

    void* addr = mmap(nullptr, mapped_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (addr == MAP_FAILED) {
        close(fd);
        return -1;
    }

    *out_mapped_bytes = mapped_bytes;
    *out_addr = addr;
    return fd;
}

void* d435_shm_map_fd(int fd, size_t mapped_bytes) {
    if (fd < 0 || mapped_bytes == 0) return nullptr;
    void* addr = mmap(nullptr, mapped_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    return (addr == MAP_FAILED) ? nullptr : addr;
}

void d435_shm_unmap(void* addr, size_t mapped_bytes) {
    if (addr && mapped_bytes > 0) {
        munmap(addr, mapped_bytes);
    }
}

int d435_unix_listen(const char* path) {
    if (!path) return -1;
    const size_t path_len = std::strlen(path);
    struct sockaddr_un addr{};
    /* Darwin sun_path is 104 bytes including NUL terminator. */
    if (path_len == 0 || path_len >= sizeof(addr.sun_path)) {
        errno = ENAMETOOLONG;
        return -1;
    }

    unlink(path);
    const int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) return -1;

    addr.sun_family = AF_UNIX;
    std::memcpy(addr.sun_path, path, path_len + 1);

    if (bind(fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0) {
        close(fd);
        return -1;
    }

    /* When running as root via sudo, grant connect permission only to the invoking SUDO_UID. */
    if (geteuid() == 0) {
        const char* sudo_uid_str = std::getenv("SUDO_UID");
        if (sudo_uid_str && sudo_uid_str[0] != '\0') {
            char* end = nullptr;
            const long parsed_uid = std::strtol(sudo_uid_str, &end, 10);
            if (end != sudo_uid_str && parsed_uid > 0) {
                const char* sudo_gid_str = std::getenv("SUDO_GID");
                const gid_t gid = (sudo_gid_str && sudo_gid_str[0] != '\0')
                    ? static_cast<gid_t>(std::strtol(sudo_gid_str, nullptr, 10))
                    : getegid();
                chown(path, static_cast<uid_t>(parsed_uid), gid);
            }
        }
    }
    chmod(path, 0600);

    if (listen(fd, 1) != 0) {
        close(fd);
        unlink(path);
        return -1;
    }
    return fd;
}

int d435_unix_accept_verified(int listen_fd, const char* path_to_unlink) {
    if (listen_fd < 0) return -1;
    int client_fd = -1;
    while (client_fd < 0) {
        client_fd = accept(listen_fd, nullptr, nullptr);
        if (client_fd < 0 && errno == EINTR) continue;
        if (client_fd < 0) break;
    }
    if (path_to_unlink) {
        unlink(path_to_unlink);
    }
    if (client_fd < 0) return -1;

    uid_t peer_uid = static_cast<uid_t>(-1);
    gid_t peer_gid = static_cast<gid_t>(-1);
    if (getpeereid(client_fd, &peer_uid, &peer_gid) != 0) {
        close(client_fd);
        return -1;
    }

    const uid_t my_uid = geteuid();
    bool allowed = (peer_uid == my_uid);
    if (!allowed && my_uid == 0) {
        const char* sudo_uid_str = std::getenv("SUDO_UID");
        if (sudo_uid_str && sudo_uid_str[0] != '\0') {
            allowed = (peer_uid == static_cast<uid_t>(std::strtol(sudo_uid_str, nullptr, 10)));
        }
    }
    if (!allowed) {
        close(client_fd);
        errno = EACCES;
        return -1;
    }
    return client_fd;
}

int d435_unix_connect(const char* path) {
    if (!path) return -1;
    const size_t path_len = std::strlen(path);
    struct sockaddr_un addr{};
    if (path_len == 0 || path_len >= sizeof(addr.sun_path)) {
        errno = ENAMETOOLONG;
        return -1;
    }

    const int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) return -1;

    addr.sun_family = AF_UNIX;
    std::memcpy(addr.sun_path, path, path_len + 1);
    while (connect(fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0) {
        if (errno == EINTR) continue;
        close(fd);
        return -1;
    }
    return fd;
}

int d435_send_fd_with_pod(int sock_fd, int fd_to_send, const D435FormatPod* pod, uint64_t mapped_bytes) {
    if (sock_fd < 0 || fd_to_send < 0 || !pod) return -1;
    PodAndSizePayload payload{};
    payload.pod = *pod;
    payload.mapped_bytes = mapped_bytes;

    struct iovec iov{};
    iov.iov_base = &payload;
    iov.iov_len = sizeof(payload);

    alignas(struct cmsghdr) char cmsg_buf[CMSG_SPACE(sizeof(int))];
    std::memset(cmsg_buf, 0, sizeof(cmsg_buf));

    struct msghdr msg{};
    msg.msg_iov = &iov;
    msg.msg_iovlen = 1;
    msg.msg_control = cmsg_buf;
    msg.msg_controllen = sizeof(cmsg_buf);

    struct cmsghdr* cmsg = CMSG_FIRSTHDR(&msg);
    cmsg->cmsg_level = SOL_SOCKET;
    cmsg->cmsg_type = SCM_RIGHTS;
    cmsg->cmsg_len = CMSG_LEN(sizeof(int));
    std::memcpy(CMSG_DATA(cmsg), &fd_to_send, sizeof(int));

    while (true) {
        const ssize_t n = sendmsg(sock_fd, &msg, 0);
        if (n == static_cast<ssize_t>(sizeof(payload))) return 0;
        if (n < 0 && errno == EINTR) continue;
        return -1;
    }
}

int d435_recv_fd_with_pod(int sock_fd, int* out_fd, D435FormatPod* out_pod, uint64_t* out_mapped_bytes) {
    if (sock_fd < 0 || !out_fd || !out_pod || !out_mapped_bytes) return -1;
    *out_fd = -1;
    *out_mapped_bytes = 0;

    PodAndSizePayload payload{};
    struct iovec iov{};
    iov.iov_base = &payload;
    iov.iov_len = sizeof(payload);

    alignas(struct cmsghdr) char cmsg_buf[CMSG_SPACE(sizeof(int))];
    std::memset(cmsg_buf, 0, sizeof(cmsg_buf));

    struct msghdr msg{};
    msg.msg_iov = &iov;
    msg.msg_iovlen = 1;
    msg.msg_control = cmsg_buf;
    msg.msg_controllen = sizeof(cmsg_buf);

    ssize_t n = -1;
    while (true) {
        n = recvmsg(sock_fd, &msg, 0);
        if (n < 0 && errno == EINTR) continue;
        break;
    }
    if (n != static_cast<ssize_t>(sizeof(payload))) return -1;

    struct cmsghdr* cmsg = CMSG_FIRSTHDR(&msg);
    if (!cmsg || cmsg->cmsg_level != SOL_SOCKET || cmsg->cmsg_type != SCM_RIGHTS ||
        cmsg->cmsg_len < CMSG_LEN(sizeof(int))) {
        return -1;
    }

    int received_fd = -1;
    std::memcpy(&received_fd, CMSG_DATA(cmsg), sizeof(int));
    if (received_fd < 0 || payload.pod.magic != D435_POD_MAGIC) {
        if (received_fd >= 0) close(received_fd);
        return -1;
    }

    *out_fd = received_fd;
    *out_pod = payload.pod;
    *out_mapped_bytes = payload.mapped_bytes;
    return 0;
}

int d435_send_ctrl(int sock_fd, const D435CtrlMsg* msg) {
    if (sock_fd < 0 || !msg) return -1;
    const auto* ptr = reinterpret_cast<const uint8_t*>(msg);
    size_t sent = 0;
    while (sent < sizeof(*msg)) {
        const ssize_t n = send(sock_fd, ptr + sent, sizeof(*msg) - sent, MSG_NOSIGNAL);
        if (n > 0) {
            sent += static_cast<size_t>(n);
        } else if (n < 0 && errno == EINTR) {
            continue;
        } else {
            return -1;
        }
    }
    return 0;
}

int d435_recv_ctrl(int sock_fd, D435CtrlMsg* out_msg, int timeout_ms) {
    if (sock_fd < 0 || !out_msg) return -1;
    if (timeout_ms >= 0) {
        struct pollfd pfd{};
        pfd.fd = sock_fd;
        pfd.events = POLLIN;
        int rc = -1;
        while (true) {
            rc = poll(&pfd, 1, timeout_ms);
            if (rc < 0 && errno == EINTR) continue;
            break;
        }
        if (rc == 0) return 1; /* timeout */
        if (rc < 0) return -1;
    }

    auto* ptr = reinterpret_cast<uint8_t*>(out_msg);
    size_t got = 0;
    while (got < sizeof(*out_msg)) {
        const ssize_t n = recv(sock_fd, ptr + got, sizeof(*out_msg) - got, 0);
        if (n > 0) {
            got += static_cast<size_t>(n);
        } else if (n < 0 && errno == EINTR) {
            continue;
        } else {
            return -1;
        }
    }
    return (out_msg->magic == D435_CTRL_MAGIC) ? 0 : -1;
}

IOSurfaceRef d435_iosurface_create(uint32_t width, uint32_t height, uint32_t pixel_format, uint32_t bytes_per_element) {
    if (width == 0 || height == 0 || bytes_per_element == 0) return nullptr;
    const uint32_t raw_bpr = width * bytes_per_element;
    const uint32_t aligned_bpr = (raw_bpr + 63u) & ~63u;
    const uint32_t alloc_size = aligned_bpr * height;

    /* Deliberately omit deprecated kIOSurfaceIsGlobal so surfaces stay task-scoped. */
    int32_t w = static_cast<int32_t>(width);
    int32_t h = static_cast<int32_t>(height);
    int32_t bpe = static_cast<int32_t>(bytes_per_element);
    int32_t bpr = static_cast<int32_t>(aligned_bpr);
    int32_t pf = static_cast<int32_t>(pixel_format);
    int32_t sz = static_cast<int32_t>(alloc_size);

    const void* keys[] = {
        kIOSurfaceWidth,
        kIOSurfaceHeight,
        kIOSurfaceBytesPerElement,
        kIOSurfaceBytesPerRow,
        kIOSurfacePixelFormat,
        kIOSurfaceAllocSize,
    };
    const void* values[] = {
        CFNumberCreate(kCFAllocatorDefault, kCFNumberSInt32Type, &w),
        CFNumberCreate(kCFAllocatorDefault, kCFNumberSInt32Type, &h),
        CFNumberCreate(kCFAllocatorDefault, kCFNumberSInt32Type, &bpe),
        CFNumberCreate(kCFAllocatorDefault, kCFNumberSInt32Type, &bpr),
        CFNumberCreate(kCFAllocatorDefault, kCFNumberSInt32Type, &pf),
        CFNumberCreate(kCFAllocatorDefault, kCFNumberSInt32Type, &sz),
    };
    CFDictionaryRef props = CFDictionaryCreate(
        kCFAllocatorDefault,
        keys,
        values,
        6,
        &kCFTypeDictionaryKeyCallBacks,
        &kCFTypeDictionaryValueCallBacks
    );
    for (int i = 0; i < 6; ++i) {
        if (values[i]) CFRelease(values[i]);
    }
    if (!props) return nullptr;

    IOSurfaceRef surface = IOSurfaceCreate(props);
    CFRelease(props);
    return surface;
}

mach_port_t d435_iosurface_create_port(IOSurfaceRef surface) {
    if (!surface) return MACH_PORT_NULL;
    return IOSurfaceCreateMachPort(surface);
}

IOSurfaceRef d435_iosurface_lookup_port(mach_port_t port) {
    if (port == MACH_PORT_NULL) return nullptr;
    return IOSurfaceLookupFromMachPort(port);
}

void d435_mach_port_deallocate(mach_port_t port) {
    /* Both sender and receiver must release Mach send rights to prevent IOSurface leaks. */
    if (port != MACH_PORT_NULL) {
        mach_port_deallocate(mach_task_self(), port);
    }
}

float d435_laplacian_variance_96x96(const uint8_t* gray96) {
    if (!gray96) return 0.0f;
    double sum = 0.0;
    double sum_sq = 0.0;
    int count = 0;
    for (int y = 1; y < 95; ++y) {
        const int row = y * 96;
        for (int x = 1; x < 95; ++x) {
            const int c = static_cast<int>(gray96[row + x]);
            const int lap =
                static_cast<int>(gray96[row - 96 + x]) +
                static_cast<int>(gray96[row + 96 + x]) +
                static_cast<int>(gray96[row + x - 1]) +
                static_cast<int>(gray96[row + x + 1]) -
                4 * c;
            const double v = static_cast<double>(lap);
            sum += v;
            sum_sq += v * v;
            ++count;
        }
    }
    if (count <= 0) return 0.0f;
    const double mean = sum / count;
    const double var = (sum_sq / count) - (mean * mean);
    return static_cast<float>(var > 0.0 ? var : 0.0);
}

float d435_fill_slab_bgra(
    const uint8_t* rgb,
    int width,
    int height,
    int rgb_stride,
    const uint16_t* z16,
    int z16_stride_bytes,
    float depth_scale,
    float slab_min_m,
    float slab_max_m,
    int slab_gating_enabled,
    uint8_t* out_bgra,
    int out_bgra_stride
) {
    if (!rgb || !out_bgra || width <= 0 || height <= 0) return 0.0f;
    const bool use_slab = (slab_gating_enabled != 0) && (z16 != nullptr) &&
                          (depth_scale > 0.0f) && (slab_max_m > slab_min_m);
    if (!use_slab) {
        for (int y = 0; y < height; ++y) {
            const uint8_t* src = rgb + static_cast<size_t>(y) * static_cast<size_t>(rgb_stride);
            uint8_t* dst = out_bgra + static_cast<size_t>(y) * static_cast<size_t>(out_bgra_stride);
            for (int x = 0; x < width; ++x) {
                const uint8_t* s = src + x * 3;
                uint8_t* d = dst + x * 4;
                d[0] = s[2];
                d[1] = s[1];
                d[2] = s[0];
                d[3] = 255;
            }
        }
        return 1.0f;
    }

    const int min_u16 = static_cast<int>(std::ceil(slab_min_m / depth_scale));
    const int max_u16 = static_cast<int>(std::floor(slab_max_m / depth_scale));
    const uint16_t lo = static_cast<uint16_t>(min_u16 < 1 ? 1 : (min_u16 > 65535 ? 65535 : min_u16));
    const uint16_t hi = static_cast<uint16_t>(max_u16 < lo ? lo : (max_u16 > 65535 ? 65535 : max_u16));

    auto in_slab = [lo, hi](uint16_t v) -> bool { return v >= lo && v <= hi; };

    uint64_t fg_count = 0;
    for (int y = 0; y < height; ++y) {
        const uint8_t* src = rgb + static_cast<size_t>(y) * static_cast<size_t>(rgb_stride);
        uint8_t* dst = out_bgra + static_cast<size_t>(y) * static_cast<size_t>(out_bgra_stride);
        const auto* zrow = reinterpret_cast<const uint16_t*>(
            reinterpret_cast<const uint8_t*>(z16) + static_cast<size_t>(y) * static_cast<size_t>(z16_stride_bytes)
        );
        const auto* zprev = (y > 0)
            ? reinterpret_cast<const uint16_t*>(
                reinterpret_cast<const uint8_t*>(z16) + static_cast<size_t>(y - 1) * static_cast<size_t>(z16_stride_bytes))
            : zrow;
        const auto* znext = (y + 1 < height)
            ? reinterpret_cast<const uint16_t*>(
                reinterpret_cast<const uint8_t*>(z16) + static_cast<size_t>(y + 1) * static_cast<size_t>(z16_stride_bytes))
            : zrow;

        for (int x = 0; x < width; ++x) {
            const uint16_t z = zrow[x];
            bool keep = in_slab(z);
            if (keep) {
                ++fg_count;
            } else if (z == 0) {
                // Fast zero-alloc 3x3 bridge for isolated interior stereo dropouts.
                const int xl = x > 0 ? x - 1 : x;
                const int xr = x + 1 < width ? x + 1 : x;
                keep = in_slab(zrow[xl]) || in_slab(zrow[xr]) ||
                       in_slab(zprev[x]) || in_slab(znext[x]) ||
                       in_slab(zprev[xl]) || in_slab(zprev[xr]) ||
                       in_slab(znext[xl]) || in_slab(znext[xr]);
            }

            uint8_t* d = dst + x * 4;
            if (keep) {
                const uint8_t* s = src + x * 3;
                d[0] = s[2];
                d[1] = s[1];
                d[2] = s[0];
                d[3] = 255;
            } else {
                d[0] = 0;
                d[1] = 0;
                d[2] = 0;
                d[3] = 255;
            }
        }
    }
    return static_cast<float>(fg_count) / static_cast<float>(static_cast<double>(width) * static_cast<double>(height));
}

}  // extern "C"
