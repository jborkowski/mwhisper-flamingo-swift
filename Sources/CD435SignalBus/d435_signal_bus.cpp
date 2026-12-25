#include "d435_signal_bus.h"
#include <atomic>
#include <cerrno>
#include <fcntl.h>
#include <new>
#include <signal.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace {
constexpr unsigned slots = 3;
constexpr unsigned version = 0x44343501;
struct alignas(8) Shared {
    unsigned magic = version;
    pid_t producerPid = getpid();
    std::atomic<unsigned> middle{1};
    std::atomic<unsigned> connected{0}, paused{1}, stopped{0};
};
static_assert(std::atomic<unsigned>::is_always_lock_free);
}

// Reader and writer each own a slot until exchanging it with the middle slot.
// Only the middle index crosses the privilege boundary, never a pointer or stride.
struct D435Ring {
    Shared *shared;
    size_t stride;
    unsigned slot;
    int fd;
    bool producer;

    void *data() const {
        return reinterpret_cast<char *>(shared + 1) + slot * stride;
    }
};

D435Ring *d435_open(const char *path, size_t stride, bool producer, uid_t user) {
    if (!stride || stride > (SIZE_MAX - sizeof(Shared)) / slots) return nullptr;
    size_t bytes = sizeof(Shared) + stride * slots;
    int fd = open(path, O_RDWR | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK |
                  (producer ? O_CREAT | O_EXCL : 0), 0600);
    if (fd < 0) return nullptr;
    auto fail = [&]() -> D435Ring * { close(fd); return nullptr; };
    if (producer) {
        if (ftruncate(fd, bytes) != 0) return fail();
    } else {
        struct stat st{};
        if (fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_uid != geteuid() ||
            (st.st_mode & 077) || st.st_nlink != 1 || st.st_size != static_cast<off_t>(bytes) ||
            flock(fd, LOCK_EX | LOCK_NB)) return fail();
    }
    void *addr = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (addr == MAP_FAILED) return fail();
    auto *shared = static_cast<Shared *>(addr);
    if (producer) new (addr) Shared();
    auto *ring = new (std::nothrow) D435Ring{shared, stride, producer ? 0u : 2u, fd, producer};
    if (!ring || (producer && user != geteuid() && fchown(fd, user, -1) != 0) ||
        (!producer && (shared->magic != version || shared->connected.exchange(1)))) {
        munmap(addr, bytes);
        delete ring;
        return fail();
    }
    if (!producer && unlink(path) != 0) {
        d435_close(ring);
        return nullptr;
    }
    return ring;
}

void d435_close(D435Ring *ring) {
    d435_stop(ring);
    munmap(ring->shared, sizeof(Shared) + ring->stride * slots);
    close(ring->fd);
    delete ring;
}

void d435_stop(D435Ring *ring) { ring->shared->stopped = 1; }
bool d435_stopped(D435Ring *ring) {
    if (ring->shared->stopped) return true;
    if (!ring->producer) {
        pid_t pid = ring->shared->producerPid;
        return pid <= 0 || (kill(pid, 0) < 0 && errno == ESRCH);
    }
    // The kernel releases the client's exclusive lock even after a crash.
    return ring->shared->connected && flock(ring->fd, LOCK_EX | LOCK_NB) == 0;
}
void d435_pause(D435Ring *ring, bool paused) { ring->shared->paused = paused; }
bool d435_connected(D435Ring *ring) { return ring->shared->connected; }
bool d435_paused(D435Ring *ring) { return ring->shared->paused; }

void *d435_write_slot(D435Ring *ring) { return ring->data(); }
void d435_publish(D435Ring *ring) {
    if (ring->shared->paused) return;
    // Values [slots, 2 * slots) indicate a frame the reader hasn't consumed.
    ring->slot = ring->shared->middle.exchange(ring->slot + slots) % slots;
}
const void *d435_read_latest(D435Ring *ring) {
    if (ring->shared->middle.load() < slots) return nullptr;
    ring->slot = ring->shared->middle.exchange(ring->slot) % slots;
    return ring->data();
}

float d435_laplacian_variance_96x96(const uint8_t *gray) {
    double sum = 0, squares = 0;
    for (int y = 1; y < 95; ++y) {
        for (int x = 1; x < 95; ++x) {
            const auto *p = gray + y * 96 + x;
            int lap = p[-96] + p[96] + p[-1] + p[1] - 4 * p[0];
            sum += lap;
            squares += lap * lap;
        }
    }
    constexpr int count = 94 * 94;
    return squares / count - (sum / count) * (sum / count);
}
