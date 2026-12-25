#pragma once
#include <stdbool.h>
#include <stdint.h>
#include <sys/types.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct D435Ring D435Ring;
typedef struct {
    uint64_t host_ns;
    double color_ms, depth_ms;
    int32_t color_domain, depth_domain;
    float depth_scale, fx, fy, ppx, ppy;
} D435FrameHeader;

D435Ring *d435_open(const char *path, size_t slot_bytes, bool producer, uid_t user);
void d435_close(D435Ring *ring);
void d435_stop(D435Ring *ring);
bool d435_stopped(D435Ring *ring);
void d435_pause(D435Ring *ring, bool paused);
bool d435_connected(D435Ring *ring);
bool d435_paused(D435Ring *ring);
void *d435_write_slot(D435Ring *ring);
void d435_publish(D435Ring *ring);
const void *d435_read_latest(D435Ring *ring);

float d435_laplacian_variance_96x96(const uint8_t *gray);

#ifdef __cplusplus
}
#endif
