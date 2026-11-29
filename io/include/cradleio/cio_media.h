// SPDX-License-Identifier: GPL-3.0-or-later
// Media decoding (io/media/): compressed video and audio in, pictures and PCM out, for the runtimes' movie services
// (nn::movie's Decoder and Extractor, nn::codec, a game's own player). A stream is opened for one codec, fed packets
// with timestamps and drained of frames; a demuxer reads MP4 / WebM / IVF from a file or from the caller's read callback
// and hands out packets in the form the stream (or a guest decoder) takes. io/media/README.md describes the back ends,
// the per-game codec choice, the build and the threading rules.
//
// Calls are synchronous and run on the caller's thread: call them from a host thread with a normal stack (decoders keep
// large frames), never from a guest stack. One stream is used by one thread at a time; different streams are
// independent.
#pragma once
#include <stddef.h>
#include <stdint.h>
#include <vulkan/vulkan_core.h>

#ifdef __cplusplus
extern "C" {
#endif

// ---- Status
enum {
    CIO_MEDIA_OK = 0,
    CIO_MEDIA_AGAIN = 1,                // receive: no frame yet, send more input; send: drain frames first
    CIO_MEDIA_EOF = 2,                  // receive after an end-of-stream packet: every frame is out; demux: no more packets
    CIO_MEDIA_ERR_NOT_BUILT = -1,       // the codec or container is not in this build (the game's build list)
    CIO_MEDIA_ERR_NO_BACKEND = -2,      // built, but no allowed back end can decode it here (no device, refused profile)
    CIO_MEDIA_ERR_INVALID = -3,         // bad argument or configuration
    CIO_MEDIA_ERR_DECODE = -4,          // the decoder refused the data
    CIO_MEDIA_ERR_NOMEM = -5,
    CIO_MEDIA_ERR_IO = -6,              // the demuxer could not read or parse its input
};
const char *cio_media_status_name(int status);

// ---- Codecs and containers. The values are bit positions in the masks below.
typedef enum {
    CIO_CODEC_NONE = 0,
    CIO_CODEC_H264 = 1,
    CIO_CODEC_HEVC = 2,   // reserved: decoded where a back end has it, not part of any game's list yet
    CIO_CODEC_VP9 = 3,
    CIO_CODEC_AV1 = 4,
    CIO_CODEC_AAC = 16,
} CioCodec;
typedef enum {
    CIO_CONTAINER_MP4 = 0,    // ISO BMFF / QuickTime (.mp4, .mov, .m4a)
    CIO_CONTAINER_WEBM = 1,   // Matroska / WebM
    CIO_CONTAINER_IVF = 2,
    CIO_CONTAINER_RAW = 3,    // elementary streams: H.264 / HEVC Annex B, AAC ADTS
} CioContainer;
uint32_t cio_media_codecs_built(void);       // 1 << CioCodec for every codec this build decodes
uint32_t cio_media_containers_built(void);   // 1 << CioContainer for every container this build demuxes
const char *cio_media_codec_name(CioCodec c);

// ---- Back ends. Hardware back ends hand out GPU frames; the software one CPU planes. A stream tries its back ends in
// order (the stream's list, else the codec's list from cio_media_configure, else the platform default) and keeps the
// first that opens.
typedef enum {
    CIO_MB_NONE = 0,
    CIO_MB_SOFTWARE = 1,       // libavcodec (libdav1d for AV1)
    CIO_MB_VULKAN = 2,         // Vulkan Video on the renderer's device (Windows, Linux)
    CIO_MB_D3D11VA = 3,        // Windows
    CIO_MB_VAAPI = 4,          // Linux
    CIO_MB_VIDEOTOOLBOX = 5,   // macOS: VideoToolbox through libavcodec's hwaccel
    CIO_MB_PS5 = 6,            // the console's decoders (video: AVC, HEVC, VP9; AAC)
    CIO_MB_MEDIA_FOUNDATION = 7,       // Windows: the system's decoder MFTs on a D3D11 device (DXVA), no FFmpeg
    CIO_MB_VIDEOTOOLBOX_DIRECT = 8,    // macOS: a VTDecompressionSession of its own, no FFmpeg in the decode path
    CIO_MB_LIBVPX = 9,                 // VP9 in software with libvpx (the path DKB Recomp and Orbitals proved)
    CIO_MB_COUNT
} CioMediaBackend;
uint32_t cio_media_backends_built(void);   // 1 << CioMediaBackend
const char *cio_media_backend_name(CioMediaBackend b);
// The platform's default order for a codec (what a stream uses when nothing else is configured); returns the count.
int cio_media_default_order(CioCodec c, CioMediaBackend *out, int cap);

// ---- The renderer's Vulkan device, for CIO_MB_VULKAN. The device must have been created with the decode queue
// family below, VK_KHR_video_queue, VK_KHR_video_decode_queue, the codec's VK_KHR_video_decode_* extension,
// VK_KHR_synchronization2, VK_KHR_timeline_semaphore (or Vulkan 1.3), VK_KHR_sampler_ycbcr_conversion (1.1) and the
// features the frames context needs (timelineSemaphore, synchronization2, samplerYcbcrConversion). Without a device the
// Vulkan back end makes its own (tests, benchmarks, CPU output), so CPU consumers need not pass one.
typedef struct {
    uint32_t family;                 // queue family index
    uint32_t count;                  // queues of it the device was created with
    VkQueueFlags flags;              // the family's flags (VK_QUEUE_VIDEO_DECODE_BIT_KHR, ...)
    VkVideoCodecOperationFlagsKHR video_ops;   // what its decode queues support (VkQueueFamilyVideoPropertiesKHR)
} CioMediaVkQueue;
typedef struct {
    PFN_vkGetInstanceProcAddr get_instance_proc_addr;
    VkInstance instance;
    VkPhysicalDevice physical;
    VkDevice device;
    const char *const *instance_extensions; uint32_t n_instance_extensions;
    const char *const *device_extensions; uint32_t n_device_extensions;
    const VkPhysicalDeviceFeatures2 *features;   // the chain the device was created with (copied at open)
    CioMediaVkQueue queues[8]; uint32_t n_queues;
    // Queue access is shared with the renderer: the decoder submits on the families above under these (may be NULL
    // when the renderer never touches those queues from another thread).
    void (*lock_queue)(void *user, uint32_t family, uint32_t index);
    void (*unlock_queue)(void *user, uint32_t family, uint32_t index);
    void *user;
} CioMediaVulkan;

// ---- Run-time policy (per game; any time, affects streams opened afterwards). Restricts and orders the back ends per
// codec ({CIO_MB_SOFTWARE} forces software); a codec with no entry keeps the default order. Back ends that were not
// built are skipped. The Vulkan device here is used by streams that do not name their own.
typedef struct {
    CioCodec codec;
    CioMediaBackend order[CIO_MB_COUNT]; uint32_t n;
} CioMediaCodecPolicy;
typedef struct {
    const CioMediaCodecPolicy *policies; uint32_t n_policies;
    const CioMediaVulkan *vulkan;       // copied
    int threads;                        // software decoder threads, 0 = automatic
    // Which adapter a hardware back end opens when it makes its own device (no `vulkan` above), per back end:
    // libavutil's device string (Vulkan: an index or a substring of the device's name; D3D11VA: a DXGI adapter
    // index; VA-API: a render node path). NULL: the system's first adapter, which on a laptop may be the integrated
    // GPU. Copied; takes effect for devices not made yet.
    const char *device_hint[CIO_MB_COUNT];
    // PS5: the compute pipe and queue the console's decoder uses (0, 0 = 2, 2)
    int ps5_compute_pipe, ps5_compute_queue;
} CioMediaConfig;
int cio_media_configure(const CioMediaConfig *cfg);

// ---- Streams
typedef struct CioMediaStream CioMediaStream;

enum {   // CioMediaStreamConfig.output
    CIO_MEDIA_OUT_CPU = 0,   // video as CPU planes (hardware frames are copied down)
    CIO_MEDIA_OUT_GPU = 1,   // video as the back end's GPU frame where it has one (CPU planes otherwise)
};
typedef enum {   // pixel formats of CPU planes
    CIO_PIX_NATIVE = 0,   // request only: whatever the back end gives
    CIO_PIX_NV12 = 1,     // Y plane, interleaved UV plane
    CIO_PIX_I420 = 2,     // Y, U, V planes
    CIO_PIX_P010 = 3,     // 10-bit NV12, samples in the high bits of 16
    CIO_PIX_I010 = 4,     // 10-bit I420, samples in the low bits of 16
} CioPixFormat;
typedef enum { CIO_SAMPLE_S16 = 1, CIO_SAMPLE_F32 = 2 } CioSampleFormat;   // interleaved PCM

typedef struct {
    CioCodec codec;
    // Codec configuration as a demuxer or the game gives it: H.264 avcC or Annex B SPS / PPS, HEVC hvcC or Annex B
    // VPS / SPS / PPS, AV1 av1C, AAC AudioSpecificConfig (none: ADTS in the packets, or AAC-LC from rate and channels).
    // Android's split form (csd-0, csd-1) is passed as csd[0], csd[1]; both are joined when extradata is NULL.
    const uint8_t *extradata; size_t extradata_size;
    const uint8_t *csd[2]; size_t csd_size[2];
    int width, height;                 // hints (0: from the stream)
    int sample_rate, channels;         // AAC without a configuration
    int64_t time_base_num, time_base_den;   // units of the timestamps (0: microseconds); frames carry the same units
    uint32_t output;                   // CIO_MEDIA_OUT_*
    CioPixFormat pix_format;           // CPU planes: NATIVE, NV12 or I420 (8-bit streams)
    CioSampleFormat sample_format;     // 0 = S16
    const CioMediaBackend *order; uint32_t n_order;   // NULL: the codec's policy, else the default
    const CioMediaVulkan *vulkan;      // NULL: the one of cio_media_configure, else the back end's own device
    int threads;                       // 0: the policy's
    uint32_t flags;                    // CIO_MEDIA_REALTIME, CIO_MEDIA_SYNCHRONOUS
} CioMediaStreamConfig;
enum {   // CioMediaStreamConfig.flags: hints a back end may take
    CIO_MEDIA_REALTIME = 1,      // play-back speed matters more than throughput (VideoToolbox direct's RealTime;
                                 // Media Foundation always runs in its low-latency mode)
    CIO_MEDIA_SYNCHRONOUS = 2,   // decode within send (VideoToolbox direct: no asynchronous decompression)
};

typedef struct {
    CioCodec codec;
    CioMediaBackend backend;   // the back end that opened; may turn to CIO_MB_SOFTWARE at the first picture when the
                               // hardware refuses the stream's profile (libavcodec's own fallback), see frames' backend
    int width, height;         // 0 until known
    int sample_rate, channels; // audio, 0 until known
} CioMediaStreamInfo;

int cio_media_open(const CioMediaStreamConfig *cfg, CioMediaStream **out);
void cio_media_close(CioMediaStream *s);
int cio_media_info(CioMediaStream *s, CioMediaStreamInfo *out);

enum {   // CioMediaPacket.flags
    CIO_PKT_KEY = 1,   // a random access point
    CIO_PKT_EOS = 2,   // end of stream: no data (or the last data); frames are drained, receive then gives EOF
};
typedef struct {
    const uint8_t *data; size_t size;
    int64_t pts, dts;          // in the stream's time base; INT64_MIN = unknown
    uint32_t flags;            // CIO_PKT_*
    uint64_t user;             // carried to the frame(s) the packet produces (video), the first frame (audio)
} CioMediaPacket;
// The packet's bytes are copied (or consumed) before the call returns. H.264 / HEVC packets may be Annex B or carry
// length prefixes matching the configuration; either is accepted whatever the configuration's form. AGAIN: the
// decoder holds frames the caller has not received; receive first, then send the same packet again.
int cio_media_send(CioMediaStream *s, const CioMediaPacket *pkt);
// Drops every packet and frame in flight (a seek); the next packet should be a key frame. Frames the caller holds stay
// valid until released.
int cio_media_flush(CioMediaStream *s);

typedef enum {
    CIO_GPU_NONE = 0,
    CIO_GPU_VULKAN = 1,         // vk below
    CIO_GPU_VIDEOTOOLBOX = 2,   // vt.pixel_buffer is a CVPixelBufferRef (IOSurface backed); retain it to keep it
    CIO_GPU_D3D11 = 3,          // d3d11.texture is an ID3D11Texture2D array, d3d11.index the slice (NV12 / P010)
    CIO_GPU_PS5 = 4,            // the picture in direct memory mapped CPU and GPU read/write: the planes below are it
} CioGpuKind;

typedef struct {
    // what the frame is
    int is_audio;
    int64_t pts, duration;      // stream time base; INT64_MIN = unknown
    uint64_t user;              // from the packet
    CioMediaBackend backend;    // that decoded this frame
    // video: size, color, CPU planes (NULL plane pointers for a GPU-only frame: cio_media_map makes them)
    int width, height;          // the visible picture (cropping applied)
    CioPixFormat format;
    uint8_t *planes[3]; int32_t strides[3]; int n_planes;
    int full_range;             // 1: full (JPEG) range
    int matrix;                 // ISO/IEC 23091-4 MatrixCoefficients (1 BT.709, 6 BT.601, 9 BT.2020 NCL, 2 unknown)
    int primaries, transfer;    // ISO/IEC 23091-4 ColourPrimaries, TransferCharacteristics
    CioGpuKind gpu;
    union {
        struct {
            // One multi-planar image (G8_B8R8_2PLANE_420_UNORM or the 10-bit one), owned by the decoder, which may
            // still read it as a reference picture. To use it: cio_media_gpu_begin (locks the image and refreshes the
            // fields below), record and submit work that waits on `semaphore` (timeline) for `wait_value` and
            // signals it to `wait_value + 1`, set `layout` to the layout the work leaves it in, cio_media_gpu_end.
            VkImage image;
            VkFormat format;
            // Separate planes (a D3D11 frame imported into the device): `image` is the luma (R8 / R16), `image_uv`
            // the chroma at half size (R8G8 / R16G16); the same semaphore and layout cover both. VK_NULL_HANDLE: one
            // multi-planar image.
            VkImage image_uv;
            VkFormat format_uv;
            VkImageLayout layout;
            VkSemaphore semaphore;
            uint64_t wait_value;
            uint32_t queue_family;   // the family that owns it (exclusive sharing: transfer if another uses it;
                                     // VK_QUEUE_FAMILY_EXTERNAL for an imported frame: acquire it from there)
        } vk;
        struct { void *pixel_buffer; } vt;
        struct { void *texture; uint32_t index; } d3d11;
        struct { void *base; size_t size; uint32_t pitch; } ps5;
    } g;
    // audio: interleaved PCM at the stream's rate
    int sample_rate, channels, samples;   // samples per channel
    CioSampleFormat sample_format;
    void *pcm;
    // owned by the library
    void *priv_;
} CioMediaFrame;

// OK with a frame (release it), AGAIN (send more), EOF (after an end-of-stream packet, all frames out).
int cio_media_receive(CioMediaStream *s, CioMediaFrame *out);
// CPU planes for a GPU frame (a copy down, kept until the frame is released); a frame with planes is left as it is.
int cio_media_map(CioMediaStream *s, CioMediaFrame *f);
void cio_media_release(CioMediaStream *s, CioMediaFrame *f);
// Vulkan frames: the bracket around the consumer's submission (see the vk fields). `used` = 0 in end: nothing was
// submitted (the image is left as it was). No-ops for other frames.
void cio_media_gpu_begin(CioMediaStream *s, CioMediaFrame *f);
void cio_media_gpu_end(CioMediaStream *s, CioMediaFrame *f, int used);

// ---- Demuxing (libavformat): a file the host opens, or bytes through the caller's callbacks (a guest file, memory).
typedef struct {
    // read: bytes read, 0 at the end, < 0 on error. seek: whence 0/1/2 as fseek; returns the new position or < 0.
    // size: the total size, < 0 when unknown. seek may be NULL for a stream that cannot seek.
    int64_t (*read)(void *user, void *buf, size_t n);
    int64_t (*seek)(void *user, int64_t offset, int whence);
    int64_t size;
    void *user;
} CioMediaIo;
typedef struct CioDemux CioDemux;
enum {   // cio_demux_open flags
    // H.264 / HEVC packets in Annex B (start codes) and the parameter sets in csd[] as Android's MPEG4Extractor gives
    // them (H.264: csd[0] SPS, csd[1] PPS; HEVC: csd[0] VPS + SPS + PPS), for a guest decoder that expects that form.
    // Without it packets keep the container's length prefixes and extradata is avcC / hvcC.
    CIO_DEMUX_ANNEXB = 1,
};
typedef struct {
    int is_audio;
    CioCodec codec;             // CIO_CODEC_NONE for a codec this build does not decode
    const char *codec_name;     // the container's name for it
    const uint8_t *extradata; size_t extradata_size;   // as the container has it (avcC, hvcC, av1C, ASC)
    const uint8_t *csd[2]; size_t csd_size[2];          // CIO_DEMUX_ANNEXB: the Annex B parameter sets
    int width, height;
    int sample_rate, channels;
    int profile, level;         // as the container or the parameter sets give them, -1 unknown
    int64_t duration_us;        // -1 unknown
    int64_t time_base_num, time_base_den;   // the packets' timestamp units (cio_demux_read gives microseconds)
    double frame_rate;          // 0 unknown
    int64_t bit_rate;
} CioMediaTrack;
int cio_demux_open(const CioMediaIo *io, uint32_t flags, CioDemux **out);
int cio_demux_open_file(const char *path, uint32_t flags, CioDemux **out);
void cio_demux_close(CioDemux *d);
CioContainer cio_demux_container(CioDemux *d);
int cio_demux_track_count(CioDemux *d);
int cio_demux_track(CioDemux *d, int index, CioMediaTrack *out);   // pointers valid until close
// Which tracks cio_demux_read returns (all by default).
int cio_demux_select(CioDemux *d, int index, int on);
// The next packet of a selected track in file order: timestamps in microseconds, CIO_PKT_KEY set on key frames. The
// data is valid until the next read, seek or close. EOF at the end.
int cio_demux_read(CioDemux *d, CioMediaPacket *pkt, int *track);
// To the key frame at or before time_us of the selected video track (or the first selected one).
int cio_demux_seek(CioDemux *d, int64_t time_us);

// A stream configuration from a track (codec, extradata, size, rate, microsecond time base); the rest zero.
void cio_media_config_from_track(const CioMediaTrack *t, CioMediaStreamConfig *cfg);

#ifdef __cplusplus
}
#endif
