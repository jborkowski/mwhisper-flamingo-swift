#ifndef D435_SIGNAL_BUS_H
#define D435_SIGNAL_BUS_H

#include <IOSurface/IOSurface.h>
#include <mach/mach.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define D435_POD_MAGIC   0x44345044u /* 'D4PD' */
#define D435_RING_MAGIC  0x44345247u /* 'D4RG' */
#define D435_CTRL_MAGIC  0x44344354u /* 'D4CT' */

typedef enum D435MountId {
    D435_MOUNT_CLOCK_MASTER  = 1,
    D435_MOUNT_VIDEO_RGB     = 2,
    D435_MOUNT_DEPTH_Z16     = 3,
    D435_MOUNT_DEPTH_ALIGNED = 4,
    D435_MOUNT_LANDMARKS_3D  = 5,
    D435_MOUNT_FACE_POSE_3D  = 6,
    D435_MOUNT_LIP_MASK      = 7,
    D435_MOUNT_MOUTH_ROI_88  = 8,
} D435MountId;

#define D435_MOUNT_BIT(id) (1u << (uint32_t)(id))

typedef enum D435QualityFlag {
    D435_QFLAG_POSE_OK     = 1u << 0,
    D435_QFLAG_WARP_3D     = 1u << 1,
    D435_QFLAG_BLUR_OK     = 1u << 2,
    D435_QFLAG_TS_MISMATCH = 1u << 3,
    D435_QFLAG_EMITTER_ON  = 1u << 4,
} D435QualityFlag;

typedef enum D435TransportKind {
    D435_TRANSPORT_IOSURFACE_XPC = 1,
    D435_TRANSPORT_SCM_RIGHTS_SHM = 2,
} D435TransportKind;

typedef enum D435LipMaskClass {
    D435_MASK_BG          = 0,
    D435_MASK_RIGID_SKIN  = 1,
    D435_MASK_LIP_TISSUE  = 2,
    D435_MASK_ORAL_CAVITY = 3,
    D435_MASK_Z16_HOLE    = 255,
} D435LipMaskClass;

typedef enum D435CtrlMsgType {
    D435_CTRL_HELLO       = 1,
    D435_CTRL_SUBSCRIBE   = 2,
    D435_CTRL_SET_EMITTER = 3,
    D435_CTRL_SET_SLAB    = 4,
    D435_CTRL_SHUTDOWN    = 5,
} D435CtrlMsgType;

typedef struct D435FormatPod {
    uint32_t magic;           /* D435_POD_MAGIC */
    uint32_t mount_id;        /* D435MountId */
    uint32_t pixel_format;    /* 'RGB8', 'BGRA', 'Z16 ', 'L008', 'F32M', or 0 */
    uint32_t width;
    uint32_t height;
    uint32_t stride_bytes;
    uint32_t fps_num;
    uint32_t fps_den;
    uint32_t pool_slot_count;
    uint32_t transport_kind;  /* D435TransportKind */
    float depth_scale_m;
    float fx;
    float fy;
    float ppx;
    float ppy;
    uint32_t reserved;
} D435FormatPod;

/* Apple Silicon arm64 cache-line-isolated SPSC ring header (384 bytes = 3 x 128 B). */
typedef struct D435SpscRingHeader {
    uint32_t magic;             /* D435_RING_MAGIC */
    uint32_t capacity;          /* Power of 2 */
    uint32_t slot_stride_bytes;
    uint32_t flags;
    uint8_t _pad0[112];
    uint64_t write_idx;         /* offset 128; producer acquire/release */
    uint8_t _pad1[120];
    uint64_t read_idx;          /* offset 256; consumer acquire/release */
    uint8_t _pad2[120];
} D435SpscRingHeader;

typedef struct D435ClockAndQualityMeta {
    uint64_t frame_seq;
    uint64_t host_uptime_ns;    /* CLOCK_UPTIME_RAW ns == CoreAudio mHostTime domain */
    double hw_color_ts_ms;
    double hw_depth_ts_ms;
    double rate_diff;
    int32_t ts_domain_color;    /* 0=HW_CLOCK, 1=SYSTEM, 2=GLOBAL, -1=UNKNOWN */
    int32_t ts_domain_depth;
    uint32_t quality_flags;     /* D435QualityFlag bits */
    float exposure_ms;
    float lip_velocity_mps;     /* Subject-motion blur proxy (not stationary IMU) */
    float roi_sharpness_lap_var;
} D435ClockAndQualityMeta;

typedef struct D435FacePose3DSlot {
    D435ClockAndQualityMeta meta;
    float yaw_deg;
    float pitch_deg;
    float roll_deg;
    float plane_normal[3];
    float plane_center_z_m;
    int32_t plane_inlier_count;
    float quad_3d_px[8];
    uint8_t warp_mode;
    uint8_t pose_ok;
    uint8_t _pad[62];
} D435FacePose3DSlot;

typedef struct D435Landmarks3DSlot {
    D435ClockAndQualityMeta meta;
    float xyz_conf[478 * 4];
    float uv_norm[478 * 2];
    float blendshapes[52];
    float lip_protrusion_dz_m;
    float lip_aperture_3d_m;
    float lip_width_3d_m;
    uint8_t _pad[532];
} D435Landmarks3DSlot;

typedef struct D435MouthRoi88Slot {
    D435ClockAndQualityMeta meta;
    float tensor_88x88[88 * 88];
    uint8_t gray_88x88[88 * 88];
    uint8_t _pad[2176];
} D435MouthRoi88Slot;

typedef struct D435LipMaskSlot {
    D435ClockAndQualityMeta meta;
    uint8_t mask_128x128[128 * 128];
} D435LipMaskSlot;

typedef struct D435RawCaptureSlotMeta {
    D435ClockAndQualityMeta meta;
    uint32_t width;
    uint32_t height;
    uint32_t rgb_stride;
    uint32_t z16_stride_bytes;
    float depth_scale;
    float fx;
    float fy;
    float ppx;
    float ppy;
    float foreground_ratio;
    uint32_t rgb_offset;
    uint32_t rgb_bytes;
    uint32_t aligned_z16_offset;
    uint32_t aligned_z16_bytes;
    uint32_t has_aligned_z16;
    uint32_t active_mount_mask;
} D435RawCaptureSlotMeta;

typedef struct D435CtrlMsg {
    uint32_t magic;       /* D435_CTRL_MAGIC */
    uint32_t type;        /* D435CtrlMsgType */
    uint32_t arg0;        /* mount mask / emitter flag / slab flag */
    int32_t arg1;         /* hole_close_px */
    float f0;             /* slab_min_m */
    float f1;             /* slab_max_m */
    uint64_t reserved;
} D435CtrlMsg;

/* Monotonic clock matching CoreAudio AudioTimeStamp.mHostTime (pauses during sleep). */
uint64_t d435_clock_uptime_raw_ns(void);
uint64_t d435_mach_host_ticks_to_ns(uint64_t ticks);

/* Lock-free arm64 SPSC index ring operations (acquire/release). */
int d435_spsc_init(D435SpscRingHeader* hdr, uint32_t capacity, uint32_t slot_stride_bytes);
int32_t d435_spsc_acquire_write_slot(D435SpscRingHeader* hdr);
void d435_spsc_publish_write(D435SpscRingHeader* hdr);
int32_t d435_spsc_peek_latest_read_slot(D435SpscRingHeader* hdr, uint32_t* out_skipped);
int32_t d435_spsc_consume_next_read_slot(D435SpscRingHeader* hdr);
void d435_spsc_release_read(D435SpscRingHeader* hdr);
uint64_t d435_spsc_available(const D435SpscRingHeader* hdr);

/* Unlinked anonymous POSIX SHM (PSHMNAMLEN <= 31 safe, 0600, immediately unlinked). */
int d435_shm_create_unlinked(size_t requested_bytes, size_t* out_mapped_bytes, void** out_addr);
void* d435_shm_map_fd(int fd, size_t mapped_bytes);
void d435_shm_unmap(void* addr, size_t mapped_bytes);

/* Scoped AF_UNIX control socket + SCM_RIGHTS FD passing (no world-readable paths). */
int d435_unix_listen(const char* path);
int d435_unix_accept_verified(int listen_fd, const char* path_to_unlink);
int d435_unix_connect(const char* path);
int d435_send_fd_with_pod(int sock_fd, int fd_to_send, const D435FormatPod* pod, uint64_t mapped_bytes);
int d435_recv_fd_with_pod(int sock_fd, int* out_fd, D435FormatPod* out_pod, uint64_t* out_mapped_bytes);
int d435_send_ctrl(int sock_fd, const D435CtrlMsg* msg);
int d435_recv_ctrl(int sock_fd, D435CtrlMsg* out_msg, int timeout_ms);

/* Task-scoped private IOSurface Mach port helpers (kIOSurfaceIsGlobal is never set). */
IOSurfaceRef d435_iosurface_create(uint32_t width, uint32_t height, uint32_t pixel_format, uint32_t bytes_per_element);
mach_port_t d435_iosurface_create_port(IOSurfaceRef surface);
IOSurfaceRef d435_iosurface_lookup_port(mach_port_t port);
void d435_mach_port_deallocate(mach_port_t port);

/* Fast 3x3 discrete Laplacian variance on a 96x96 grayscale mouth ROI (blur proxy). */
float d435_laplacian_variance_96x96(const uint8_t* gray96);

/* Single-pass slab-gated RGB8 + aligned Z16 -> kCVPixelFormatType_32BGRA into a locked
 * IOSurface-backed CVPixelBuffer (zero heap allocation). Returns foreground pixel ratio [0, 1]. */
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
);

#ifdef __cplusplus
}
#endif

#endif /* D435_SIGNAL_BUS_H */
