// SPDX-License-Identifier: GPL-3.0-or-later
// io/media internals: the stream object, the back-end table, the build's codec list, bitstream helpers. C++ only.
#pragma once
#include <stddef.h>
#include <stdint.h>

#include "cradleio/cio_media.h"
#include "core/cio_internal.h"

// ---- The build's codec and container list (io/media/README.md, "Per-game codecs"). tools/build.py --media passes
// -DCIO_MEDIA_<NAME>=1 for every chosen one and -DCIO_MEDIA_FFMPEG=1 when FFmpeg is linked; a game building io/
// itself defines the same. With no CIO_MEDIA_* define at all nothing is built: every open says NOT_BUILT.
#ifndef CIO_MEDIA_FFMPEG
#define CIO_MEDIA_FFMPEG 0
#endif
#ifndef CIO_MEDIA_H264
#define CIO_MEDIA_H264 0
#endif
#ifndef CIO_MEDIA_HEVC
#define CIO_MEDIA_HEVC 0
#endif
#ifndef CIO_MEDIA_VP9
#define CIO_MEDIA_VP9 0
#endif
#ifndef CIO_MEDIA_AV1
#define CIO_MEDIA_AV1 0
#endif
#ifndef CIO_MEDIA_AAC
#define CIO_MEDIA_AAC 0
#endif
#ifndef CIO_MEDIA_MP4
#define CIO_MEDIA_MP4 0
#endif
#ifndef CIO_MEDIA_WEBM
#define CIO_MEDIA_WEBM 0
#endif
#ifndef CIO_MEDIA_IVF
#define CIO_MEDIA_IVF 0
#endif
#ifndef CIO_MEDIA_RAW
#define CIO_MEDIA_RAW 0
#endif

#define CIO_MEDIA_CODEC_MASK                                                                                          \
    ((CIO_MEDIA_H264 ? 1u << CIO_CODEC_H264 : 0) | (CIO_MEDIA_HEVC ? 1u << CIO_CODEC_HEVC : 0) |                      \
     (CIO_MEDIA_VP9 ? 1u << CIO_CODEC_VP9 : 0) | (CIO_MEDIA_AV1 ? 1u << CIO_CODEC_AV1 : 0) |                          \
     (CIO_MEDIA_AAC ? 1u << CIO_CODEC_AAC : 0))
#define CIO_MEDIA_CONTAINER_MASK                                                                                      \
    (CIO_MEDIA_FFMPEG ? ((CIO_MEDIA_MP4 ? 1u << CIO_CONTAINER_MP4 : 0) | (CIO_MEDIA_WEBM ? 1u << CIO_CONTAINER_WEBM : 0) | \
                         (CIO_MEDIA_IVF ? 1u << CIO_CONTAINER_IVF : 0) | (CIO_MEDIA_RAW ? 1u << CIO_CONTAINER_RAW : 0)) \
                      : 0u)

namespace cio::media {

struct Stream;

// One back end. open returns OK, or NO_BACKEND (the next one in the order is tried), or another error (the stream
// fails). The packet the core hands to send is Annex B for H.264 / HEVC, with the parameter sets in front of the first
// packet after open and flush; extradata (Stream::extra) is Annex B for those two too.
struct Backend {
    CioMediaBackend id;
    uint32_t codecs;   // 1 << CioCodec it can try
    int (*open)(Stream *s);
    int (*send)(Stream *s, const CioMediaPacket *pkt);
    int (*receive)(Stream *s, CioMediaFrame *out);
    int (*map)(Stream *s, CioMediaFrame *f);
    void (*release)(Stream *s, CioMediaFrame *f);
    int (*flush)(Stream *s);
    void (*close)(Stream *s);
    void (*gpu_begin)(Stream *s, CioMediaFrame *f);           // NULL: nothing to do
    void (*gpu_end)(Stream *s, CioMediaFrame *f, int used);
};
// The back ends of this build (media_ffmpeg.cpp, ps5/media_ps5.cpp); NULL where not compiled.
const Backend *ffmpeg_backend(CioMediaBackend id);   // SOFTWARE, VULKAN, D3D11VA, VAAPI, VIDEOTOOLBOX
// The system back ends of this target: ps5/media_ps5.cpp (PS5), darwin/media_vt.cpp (VIDEOTOOLBOX_DIRECT),
// win32/media_mf.cpp (MEDIA_FOUNDATION); NULL elsewhere
const Backend *platform_backend(CioMediaBackend id);
const Backend *libvpx_backend(CioMediaBackend id);    // media_vpx.cpp (CIO_MEDIA_LIBVPX)
void ps5_compute_queue(int *pipe, int *queue);       // from cio_media_configure
void device_hint(CioMediaBackend b, char *out, size_t cap);   // from cio_media_configure ("" for none)

// A growable byte buffer without exceptions
struct Bytes {
    uint8_t *p = nullptr;
    size_t n = 0, cap = 0;
    bool reserve(size_t want);
    bool append(const void *src, size_t len);
    void clear() { n = 0; }
    void free_all();
};

struct Stream {
    CioMediaStreamConfig cfg;   // the caller's, pointers cleared (copied below)
    CioMediaVulkan vk;          // a copy when one was given
    int have_vk;
    int threads;
    Bytes extra;                // the configuration in the form backends take (Annex B for H.264 / HEVC)
    int nal_len;                // H.264 / HEVC: the length-prefix size of avcC / hvcC packets (default 4)
    int lp_config;              // the configuration was avcC / hvcC: packets are length-prefixed unless they do not parse so
    Bytes pkt;                  // the packet being converted
    int need_ps;                // put the parameter sets before the next packet
    const Backend *be;
    void *impl;                 // the back end's state
    CioMediaStreamInfo info;
    // CPU plane conversion buffers (NV12 <-> I420), reused
    uint8_t *conv[8]; size_t conv_cap[8]; int conv_busy[8];
    PlatMutex mu;               // guards conv (release may come from another thread)
    void *bridge;               // Windows: D3D11 frames handed to the renderer's Vulkan device (win32/d3d11_vk.cpp)
};

// ---- Windows: D3D11 frames into the renderer's VkDevice (win32/d3d11_vk.cpp). bridge_take turns a CIO_GPU_D3D11
// frame into a CIO_GPU_VULKAN one (a GPU copy into a shared texture imported into the device, ordered by a shared
// fence imported as a timeline semaphore) and releases the decoder's frame; 0 when it cannot (the frame is left as it
// was). adapter_for_vk: the DXGI adapter index of the Vulkan device (its LUID), -1 when none matches.
int bridge_take(Stream *s, CioMediaFrame *f);
bool bridge_owns(const CioMediaFrame *f);
void bridge_begin(Stream *s, CioMediaFrame *f);
void bridge_end(Stream *s, CioMediaFrame *f, int used);
void bridge_release(Stream *s, CioMediaFrame *f);
void bridge_close(Stream *s);
int adapter_for_vk(const CioMediaVulkan *vk);

// Picks a free conversion buffer of at least n bytes; returns its slot, or -1.
int conv_take(Stream *s, size_t n);
void conv_give(Stream *s, int slot);
// Converts planes of an 8-bit frame into the requested layout in a conversion buffer (f's planes are replaced).
int convert_planes(Stream *s, CioMediaFrame *f, CioPixFormat want, int *slot);

// v * num / den, truncated toward zero, without overflow on the way (nanosecond timestamps times 10^9 pass 64 bits
// after 9 seconds). num and den fit 64 bits, the result is assumed to.
static inline int64_t mul_div(int64_t v, int64_t num, int64_t den) { return (int64_t)((__int128)v * num / den); }

// ---- Bitstream helpers (bitstream.cpp)
// avcC / hvcC to Annex B parameter sets (appended to out); the NAL length size into *nal_len. 0 when it is not one.
int avcc_to_annexb(const uint8_t *p, size_t n, Bytes *out, int *nal_len);
int hvcc_to_annexb(const uint8_t *p, size_t n, Bytes *out, int *nal_len);
// H.264: SPS and PPS NAL units of an Annex B blob, separately (csd-0 / csd-1 as Android's demuxer gives them)
int annexb_split_h264(const uint8_t *p, size_t n, Bytes *sps, Bytes *pps);
int is_annexb(const uint8_t *p, size_t n);
// Length-prefixed NAL units to Annex B (appended to out); 0 when the lengths do not add up
int lp_to_annexb(const uint8_t *p, size_t n, int nal_len, Bytes *out);
// An AAC-LC AudioSpecificConfig from a rate and a channel count (2 bytes)
int aac_make_asc(int rate, int channels, uint8_t out[2]);
// From an AudioSpecificConfig: rate, channels, object type (5 / 29 = HE-AAC / HE-AAC v2 signalled explicitly)
int aac_parse_asc(const uint8_t *p, size_t n, int *rate, int *channels, int *object_type);

}  // namespace cio::media
