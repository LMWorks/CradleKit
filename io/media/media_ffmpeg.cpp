// SPDX-License-Identifier: GPL-3.0-or-later
// The FFmpeg back ends (libavcodec 63 / libavutil 61 / libavformat 63, FFmpeg 9.0): software (libavcodec's decoders,
// libdav1d for AV1, AAC) and the hardware decoders through libavcodec's hwaccel framework: Vulkan Video (the
// renderer's device or one of its own), D3D11VA, VA-API, VideoToolbox. libavcodec does the bitstream parsing, the DPB
// and the hardware submission; this file picks the device, checks the codec against what the device reports, and
// turns AVFrames into CioMediaFrames. Also the demuxer (libavformat with the caller's I/O).
// Compiled in every build; without CIO_MEDIA_FFMPEG it only says that it has nothing.
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "media/media_int.h"

#if CIO_MEDIA_FFMPEG
extern "C" {
#include <libavcodec/avcodec.h>
#include <libavutil/hwcontext.h>
#include <libavutil/opt.h>
#include <libavutil/pixdesc.h>
#if CIO_MEDIA_MP4 || CIO_MEDIA_WEBM || CIO_MEDIA_IVF || CIO_MEDIA_RAW
#define CIO_MEDIA_DEMUX 1
#include <libavformat/avformat.h>
#endif
}
#if defined(__APPLE__)
#define CIO_MEDIA_VT 1
#include <VideoToolbox/VideoToolbox.h>
extern "C" {
#include <libavutil/hwcontext_videotoolbox.h>
}
#endif
#if defined(_WIN32)
#define CIO_MEDIA_D3D11 1
#include <d3d11.h>
extern "C" {
#include <libavutil/hwcontext_d3d11va.h>
}
#endif
#if !defined(__APPLE__) && !defined(__PROSPERO__)
#define CIO_MEDIA_VK 1
#define FF_API_VULKAN_SYNC_QUEUES_USE 1
extern "C" {
#include <libavutil/hwcontext_vulkan.h>
}
#endif
#endif

#ifndef CIO_MEDIA_DEMUX
#define CIO_MEDIA_DEMUX 0
#endif
#ifndef CIO_MEDIA_VT
#define CIO_MEDIA_VT 0
#endif
#ifndef CIO_MEDIA_D3D11
#define CIO_MEDIA_D3D11 0
#endif
#ifndef CIO_MEDIA_VK
#define CIO_MEDIA_VK 0
#endif

using namespace cio::media;

#if CIO_MEDIA_FFMPEG

static AVCodecID codec_id(CioCodec c) {
    switch (c) {
    case CIO_CODEC_H264: return AV_CODEC_ID_H264;
    case CIO_CODEC_HEVC: return AV_CODEC_ID_HEVC;
    case CIO_CODEC_VP9: return AV_CODEC_ID_VP9;
    case CIO_CODEC_AV1: return AV_CODEC_ID_AV1;
    case CIO_CODEC_AAC: return AV_CODEC_ID_AAC;
    default: return AV_CODEC_ID_NONE;
    }
}

// libav* messages go to the library's log, warnings and errors only (one per line)
static void av_log_cb(void *avcl, int level, const char *fmt, va_list vl) {
    if (level > AV_LOG_WARNING) return;
    char line[512];
    int prefix = 1;
    av_log_format_line(avcl, level, fmt, vl, line, sizeof line, &prefix);
    size_t n = strlen(line);
    while (n && (line[n - 1] == '\n' || line[n - 1] == '\r')) line[--n] = 0;
    // (libavformat's note that custom I/O names no protocol says nothing about the input)
    if (n && !strstr(line, "Protocol name not provided")) cio::log("ffmpeg: %s", line);
}
static void av_setup() {
    static int done;
    if (!__atomic_exchange_n(&done, 1, __ATOMIC_ACQ_REL)) av_log_set_callback(av_log_cb);
}

static const char *av_err(int e) {
    static thread_local char buf[AV_ERROR_MAX_STRING_SIZE];
    av_strerror(e, buf, sizeof buf);
    return buf;
}

// ---- Hardware devices: one per type for the process (streams share it, so its queue locks are shared too)

static PlatMutex g_dev_mu = PLAT_MUTEX_INIT;
static AVBufferRef *g_dev[CIO_MB_COUNT];
#if CIO_MEDIA_VK
static VkDevice g_dev_vk;   // the external device g_dev[CIO_MB_VULKAN] wraps, or VK_NULL_HANDLE for its own
#endif

static AVHWDeviceType hw_type(CioMediaBackend b) {
    switch (b) {
    case CIO_MB_VULKAN: return AV_HWDEVICE_TYPE_VULKAN;
    case CIO_MB_D3D11VA: return AV_HWDEVICE_TYPE_D3D11VA;
    case CIO_MB_VAAPI: return AV_HWDEVICE_TYPE_VAAPI;
    case CIO_MB_VIDEOTOOLBOX: return AV_HWDEVICE_TYPE_VIDEOTOOLBOX;
    default: return AV_HWDEVICE_TYPE_NONE;
    }
}

#if CIO_MEDIA_VK
struct VkUser { CioMediaVulkan vk; };
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
static void vk_lock(AVHWDeviceContext *ctx, uint32_t family, uint32_t index) {
    VkUser *u = (VkUser *)ctx->user_opaque;
    u->vk.lock_queue(u->vk.user, family, index);
}
static void vk_unlock(AVHWDeviceContext *ctx, uint32_t family, uint32_t index) {
    VkUser *u = (VkUser *)ctx->user_opaque;
    u->vk.unlock_queue(u->vk.user, family, index);
}
static void vk_user_free(AVHWDeviceContext *ctx) { free(ctx->user_opaque); }

static AVBufferRef *vk_wrap(const CioMediaVulkan &v) {
    AVBufferRef *ref = av_hwdevice_ctx_alloc(AV_HWDEVICE_TYPE_VULKAN);
    if (!ref) return nullptr;
    AVHWDeviceContext *dc = (AVHWDeviceContext *)ref->data;
    AVVulkanDeviceContext *h = (AVVulkanDeviceContext *)dc->hwctx;
    h->get_proc_addr = v.get_instance_proc_addr;
    h->inst = v.instance;
    h->phys_dev = v.physical;
    h->act_dev = v.device;
    if (v.features) h->device_features = *v.features;
    else h->device_features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    h->enabled_inst_extensions = v.instance_extensions;
    h->nb_enabled_inst_extensions = (int)v.n_instance_extensions;
    h->enabled_dev_extensions = v.device_extensions;
    h->nb_enabled_dev_extensions = (int)v.n_device_extensions;
    for (uint32_t i = 0; i < v.n_queues && i < 8; i++) {
        h->qf[i].idx = (int)v.queues[i].family;
        h->qf[i].num = (int)v.queues[i].count;
        h->qf[i].flags = (VkQueueFlagBits)v.queues[i].flags;
        h->qf[i].video_caps = (VkVideoCodecOperationFlagBitsKHR)v.queues[i].video_ops;
    }
    h->nb_qf = (int)(v.n_queues < 8 ? v.n_queues : 8);
    if (v.lock_queue && v.unlock_queue) {
        VkUser *u = (VkUser *)calloc(1, sizeof(VkUser));
        if (!u) { av_buffer_unref(&ref); return nullptr; }
        u->vk = v;
        dc->user_opaque = u;
        dc->free = vk_user_free;
        h->lock_queue = vk_lock;
        h->unlock_queue = vk_unlock;
    }
    int e = av_hwdevice_ctx_init(ref);
    if (e < 0) {
        cio::log("media: the renderer's Vulkan device was refused by libavutil (%s)", av_err(e));
        av_buffer_unref(&ref);
    }
    return ref;
}
#pragma GCC diagnostic pop

static VkVideoCodecOperationFlagsKHR vk_op(CioCodec c) {
    switch (c) {
    case CIO_CODEC_H264: return VK_VIDEO_CODEC_OPERATION_DECODE_H264_BIT_KHR;
    case CIO_CODEC_HEVC: return VK_VIDEO_CODEC_OPERATION_DECODE_H265_BIT_KHR;
    case CIO_CODEC_AV1: return VK_VIDEO_CODEC_OPERATION_DECODE_AV1_BIT_KHR;
#ifdef VK_KHR_video_decode_vp9
    case CIO_CODEC_VP9: return VK_VIDEO_CODEC_OPERATION_DECODE_VP9_BIT_KHR;
#endif
    default: return 0;
    }
}
#endif

// Which adapter a device the back end made for itself is on
static void log_device(AVBufferRef *dev, CioMediaBackend b) {
    AVHWDeviceContext *dc = (AVHWDeviceContext *)dev->data;
    (void)dc;
    char name[256] = "";
#if CIO_MEDIA_VK
    if (b == CIO_MB_VULKAN) {
        AVVulkanDeviceContext *h = (AVVulkanDeviceContext *)dc->hwctx;
        PFN_vkGetPhysicalDeviceProperties props =
            (PFN_vkGetPhysicalDeviceProperties)h->get_proc_addr(h->inst, "vkGetPhysicalDeviceProperties");
        VkPhysicalDeviceProperties p;
        if (props) { props(h->phys_dev, &p); cio::copy_str(name, sizeof name, p.deviceName); }
    }
#endif
#if CIO_MEDIA_D3D11
    if (b == CIO_MB_D3D11VA) {
        AVD3D11VADeviceContext *h = (AVD3D11VADeviceContext *)dc->hwctx;
        IDXGIDevice *dx = nullptr;
        IDXGIAdapter *ad = nullptr;
        DXGI_ADAPTER_DESC desc;
        if (SUCCEEDED(h->device->QueryInterface(__uuidof(IDXGIDevice), (void **)&dx)) && SUCCEEDED(dx->GetAdapter(&ad)) &&
            SUCCEEDED(ad->GetDesc(&desc)))
            for (int i = 0; i < 255 && desc.Description[i]; i++) name[i] = desc.Description[i] < 128 ? (char)desc.Description[i] : '?', name[i + 1] = 0;
        if (ad) ad->Release();
        if (dx) dx->Release();
    }
#endif
    cio::log("media: %s device on %s", cio_media_backend_name(b), name[0] ? name : "the default adapter");
}

// The device for a back end (a new reference), or NULL
static AVBufferRef *device_for(Stream *s, CioMediaBackend b) {
    cio::Lock l(&g_dev_mu);
#if CIO_MEDIA_VK
    if (b == CIO_MB_VULKAN && s->have_vk && g_dev[b] && g_dev_vk != s->vk.device) av_buffer_unref(&g_dev[b]);
    if (b == CIO_MB_VULKAN && !g_dev[b] && s->have_vk) {
        g_dev[b] = vk_wrap(s->vk);
        g_dev_vk = s->vk.device;
        if (!g_dev[b]) return nullptr;   // never another device than the renderer's
    }
#endif
    if (!g_dev[b]) {
        char hint[128];
        device_hint(b, hint, sizeof hint);
#if CIO_MEDIA_D3D11
        // with a renderer's Vulkan device: its adapter, so that frames can be imported into it
        if (b == CIO_MB_D3D11VA && !hint[0] && s->have_vk) {
            int a = adapter_for_vk(&s->vk);
            if (a >= 0) snprintf(hint, sizeof hint, "%d", a);
        }
#endif
        int e = av_hwdevice_ctx_create(&g_dev[b], hw_type(b), hint[0] ? hint : nullptr, nullptr, 0);
        if (e < 0) {
            cio::log("media: no %s device (%s)", cio_media_backend_name(b), av_err(e));
            g_dev[b] = nullptr;
            return nullptr;
        }
#if CIO_MEDIA_VK
        if (b == CIO_MB_VULKAN) g_dev_vk = VK_NULL_HANDLE;
#endif
        log_device(g_dev[b], b);
    }
    return av_buffer_ref(g_dev[b]);
}

// Whether the device reports the codec (profile-level refusals show later, in get_format)
static int device_has(AVBufferRef *dev, CioMediaBackend b, CioCodec c) {
    AVHWDeviceContext *dc = (AVHWDeviceContext *)dev->data;
    (void)dc; (void)c;
#if CIO_MEDIA_VK
    if (b == CIO_MB_VULKAN) {
        AVVulkanDeviceContext *h = (AVVulkanDeviceContext *)dc->hwctx;
        VkVideoCodecOperationFlagsKHR want = vk_op(c);
        for (int i = 0; i < h->nb_qf; i++)
            if ((h->qf[i].flags & VK_QUEUE_VIDEO_DECODE_BIT_KHR) && (h->qf[i].video_caps & want)) return 1;
        return 0;
    }
#endif
#if CIO_MEDIA_D3D11
    if (b == CIO_MB_D3D11VA) {
        // The DXVA decoder profiles (dxva2api / d3d11 GUIDs)
        static const GUID h264 = {0x1b81be68, 0xa0c7, 0x11d3, {0xb9, 0x84, 0x00, 0xc0, 0x4f, 0x2e, 0x73, 0xc5}};
        static const GUID hevc = {0x5b11d51b, 0x2f4c, 0x4452, {0xbc, 0xc3, 0x09, 0xf2, 0xa1, 0x16, 0x0c, 0xc0}};
        static const GUID vp9 = {0x463707f8, 0xa1d0, 0x4585, {0x87, 0x6d, 0x83, 0xaa, 0x6d, 0x60, 0xb8, 0x9e}};
        static const GUID av1 = {0xb8be4ccb, 0xcf53, 0x46ba, {0x8d, 0x59, 0xd6, 0xb8, 0xa6, 0xda, 0x5d, 0x2a}};
        const GUID *want = c == CIO_CODEC_H264 ? &h264 : c == CIO_CODEC_HEVC ? &hevc : c == CIO_CODEC_VP9 ? &vp9 : &av1;
        AVD3D11VADeviceContext *h = (AVD3D11VADeviceContext *)dc->hwctx;
        UINT n = h->video_device->GetVideoDecoderProfileCount();
        for (UINT i = 0; i < n; i++) {
            GUID g;
            if (SUCCEEDED(h->video_device->GetVideoDecoderProfile(i, &g)) && !memcmp(&g, want, sizeof g)) return 1;
        }
        return 0;
    }
#endif
#if CIO_MEDIA_VT
    if (b == CIO_MB_VIDEOTOOLBOX) {
        CMVideoCodecType t = c == CIO_CODEC_H264 ? kCMVideoCodecType_H264 : c == CIO_CODEC_HEVC ? kCMVideoCodecType_HEVC
                           : c == CIO_CODEC_VP9 ? kCMVideoCodecType_VP9 : kCMVideoCodecType_AV1;
        return VTIsHardwareDecodeSupported(t) ? 1 : 0;
    }
#endif
    return 1;
}

// ---- Streams

enum { kHeld = 32 };
struct Held {
    AVFrame *frame;   // as decoded
    AVFrame *sw;      // a hardware frame copied down (cio_media_map)
    int pcm;          // conversion slot of interleaved PCM, -1
    int used;
};

struct Ff {
    AVCodecContext *ctx;
    AVBufferRef *dev;
    AVPixelFormat hw_fmt;
    CioMediaBackend id;
    int hw_fell_back;   // libavcodec chose software in get_format
    Held held[kHeld];
};

static Ff *ff(Stream *s) { return (Ff *)s->impl; }

static AVPixelFormat get_format(AVCodecContext *ctx, const AVPixelFormat *fmts) {
    Ff *f = (Ff *)ctx->opaque;
    AVPixelFormat sw = AV_PIX_FMT_NONE;
    for (const AVPixelFormat *p = fmts; *p != AV_PIX_FMT_NONE; p++) {
        if (*p == f->hw_fmt) return *p;
        const AVPixFmtDescriptor *d = av_pix_fmt_desc_get(*p);
        if (sw == AV_PIX_FMT_NONE && d && !(d->flags & AV_PIX_FMT_FLAG_HWACCEL)) sw = *p;
    }
    if (f->hw_fmt != AV_PIX_FMT_NONE && !f->hw_fell_back) {
        f->hw_fell_back = 1;
        cio::log("media: %s refused this stream (%s %dx%d), decoding in software", cio_media_backend_name(f->id),
                 avcodec_get_name(ctx->codec_id), ctx->coded_width, ctx->coded_height);
    }
    return sw;
}

static void ff_close(Stream *s) {
    Ff *f = ff(s);
    if (!f) return;
    for (int i = 0; i < kHeld; i++) {
        av_frame_free(&f->held[i].frame);
        av_frame_free(&f->held[i].sw);
    }
    avcodec_free_context(&f->ctx);
    av_buffer_unref(&f->dev);
    free(f);
    s->impl = nullptr;
}

static int ff_open_as(Stream *s, CioMediaBackend id) {
    av_setup();
    CioCodec c = s->cfg.codec;
    // AV1: libdav1d in software, libavcodec's av1 front end (hardware only) otherwise
    const AVCodec *codec = c == CIO_CODEC_AV1 ? avcodec_find_decoder_by_name(id == CIO_MB_SOFTWARE ? "libdav1d" : "av1")
                                              : avcodec_find_decoder(codec_id(c));
    if (!codec) return CIO_MEDIA_ERR_NO_BACKEND;
    Ff *f = (Ff *)calloc(1, sizeof(Ff));
    if (!f) return CIO_MEDIA_ERR_NOMEM;
    f->id = id;
    f->hw_fmt = AV_PIX_FMT_NONE;
    s->impl = f;
    for (int i = 0; i < kHeld; i++) f->held[i].pcm = -1;
    if (id != CIO_MB_SOFTWARE) {
        AVHWDeviceType t = hw_type(id);
        for (int i = 0;; i++) {
            const AVCodecHWConfig *hc = avcodec_get_hw_config(codec, i);
            if (!hc) break;
            if ((hc->methods & AV_CODEC_HW_CONFIG_METHOD_HW_DEVICE_CTX) && hc->device_type == t) f->hw_fmt = hc->pix_fmt;
        }
        if (f->hw_fmt == AV_PIX_FMT_NONE) { ff_close(s); return CIO_MEDIA_ERR_NO_BACKEND; }   // not in this build
        f->dev = device_for(s, id);
        if (!f->dev) { ff_close(s); return CIO_MEDIA_ERR_NO_BACKEND; }
        if (!device_has(f->dev, id, c)) {
            cio::log("media: %s has no %s decoder", cio_media_backend_name(id), cio_media_codec_name(c));
            ff_close(s);
            return CIO_MEDIA_ERR_NO_BACKEND;
        }
    }
    AVCodecContext *ctx = f->ctx = avcodec_alloc_context3(codec);
    if (!ctx) { ff_close(s); return CIO_MEDIA_ERR_NOMEM; }
    ctx->opaque = f;
    ctx->pkt_timebase = AVRational{(int)s->cfg.time_base_num, (int)s->cfg.time_base_den};
    ctx->flags |= AV_CODEC_FLAG_COPY_OPAQUE;
    if (s->extra.n) {
        ctx->extradata = (uint8_t *)av_mallocz(s->extra.n + AV_INPUT_BUFFER_PADDING_SIZE);
        if (!ctx->extradata) { ff_close(s); return CIO_MEDIA_ERR_NOMEM; }
        memcpy(ctx->extradata, s->extra.p, s->extra.n);
        ctx->extradata_size = (int)s->extra.n;
    }
    if (s->cfg.width > 0 && s->cfg.height > 0) { ctx->width = s->cfg.width; ctx->height = s->cfg.height; }
    if (c == CIO_CODEC_AAC && s->cfg.sample_rate > 0) ctx->sample_rate = s->cfg.sample_rate;
    if (c == CIO_CODEC_AAC && s->cfg.channels > 0) av_channel_layout_default(&ctx->ch_layout, s->cfg.channels);
    if (f->dev) {
        ctx->hw_device_ctx = av_buffer_ref(f->dev);
        ctx->get_format = get_format;
        ctx->extra_hw_frames = 8;   // frames the caller holds while the decoder goes on
        ctx->thread_count = 1;
    } else {
        ctx->thread_count = s->threads;   // 0: libavcodec's choice (one per core)
    }
    if (c == CIO_CODEC_AV1 && id == CIO_MB_SOFTWARE && s->threads) av_opt_set_int(ctx->priv_data, "max_frame_delay", 0, 0);
    int e = avcodec_open2(ctx, codec, nullptr);
    if (e < 0) {
        cio::log("media: %s on %s: avcodec_open2 failed (%s)", codec->name, cio_media_backend_name(id), av_err(e));
        ff_close(s);
        return id == CIO_MB_SOFTWARE ? CIO_MEDIA_ERR_INVALID : CIO_MEDIA_ERR_NO_BACKEND;
    }
    return CIO_MEDIA_OK;
}

static int st_of(int e) {
    if (e >= 0) return CIO_MEDIA_OK;
    if (e == AVERROR(EAGAIN)) return CIO_MEDIA_AGAIN;
    if (e == AVERROR_EOF) return CIO_MEDIA_EOF;
    if (e == AVERROR(ENOMEM)) return CIO_MEDIA_ERR_NOMEM;
    if (e == AVERROR(EINVAL)) return CIO_MEDIA_ERR_INVALID;
    return CIO_MEDIA_ERR_DECODE;
}

static int ff_send(Stream *s, const CioMediaPacket *p) {
    Ff *f = ff(s);
    if (p->flags & CIO_PKT_EOS) return st_of(avcodec_send_packet(f->ctx, nullptr));
    AVPacket *pk = av_packet_alloc();
    if (!pk || av_new_packet(pk, (int)p->size) < 0) { av_packet_free(&pk); return CIO_MEDIA_ERR_NOMEM; }
    memcpy(pk->data, p->data, p->size);
    pk->pts = p->pts;   // INT64_MIN is AV_NOPTS_VALUE
    pk->dts = p->dts;
    if (p->flags & CIO_PKT_KEY) pk->flags |= AV_PKT_FLAG_KEY;
    pk->opaque = (void *)(uintptr_t)p->user;
    int e = avcodec_send_packet(f->ctx, pk);
    av_packet_free(&pk);
    if (e < 0 && e != AVERROR(EAGAIN)) cio::log("media: %s: packet refused (%s)", cio_media_codec_name(s->cfg.codec), av_err(e));
    return st_of(e);
}

static CioPixFormat pix_of(int fmt, int *full) {
    switch (fmt) {
    case AV_PIX_FMT_YUVJ420P: *full = 1; return CIO_PIX_I420;
    case AV_PIX_FMT_YUV420P: return CIO_PIX_I420;
    case AV_PIX_FMT_NV12: return CIO_PIX_NV12;
    case AV_PIX_FMT_P010: return CIO_PIX_P010;
    case AV_PIX_FMT_YUV420P10: return CIO_PIX_I010;
    default: return CIO_PIX_NATIVE;
    }
}

static int planes_from(const AVFrame *fr, CioMediaFrame *out) {
    int full = 0;
    out->format = pix_of(fr->format, &full);
    if (out->format == CIO_PIX_NATIVE) {
        static int told;
        if (!told++) cio::log("media: pixel format %s is not handed out", av_get_pix_fmt_name((AVPixelFormat)fr->format));
        return CIO_MEDIA_ERR_DECODE;
    }
    if (full) out->full_range = 1;
    out->n_planes = out->format == CIO_PIX_NV12 || out->format == CIO_PIX_P010 ? 2 : 3;
    int bpp = out->format == CIO_PIX_P010 || out->format == CIO_PIX_I010 ? 2 : 1;
    for (int i = 0; i < out->n_planes; i++) {
        // the cropping libavcodec leaves to us on hardware frames (top / left; right / bottom are in width / height)
        int sub = i ? 1 : 0;
        size_t x = (size_t)(fr->crop_left >> sub) * bpp * (out->n_planes == 2 && i ? 2 : 1), y = fr->crop_top >> sub;
        out->planes[i] = fr->data[i] + y * fr->linesize[i] + x;
        out->strides[i] = fr->linesize[i];
    }
    return CIO_MEDIA_OK;
}

static int ff_receive(Stream *s, CioMediaFrame *out) {
    Ff *f = ff(s);
    Held *h = nullptr;
    for (int i = 0; i < kHeld; i++)
        if (!__atomic_load_n(&f->held[i].used, __ATOMIC_ACQUIRE)) { h = &f->held[i]; break; }
    if (!h) return CIO_MEDIA_ERR_NOMEM;   // the caller holds every frame
    if (!h->frame && !(h->frame = av_frame_alloc())) return CIO_MEDIA_ERR_NOMEM;
    int e = avcodec_receive_frame(f->ctx, h->frame);
    if (e < 0) return st_of(e);
    AVFrame *fr = h->frame;
    __atomic_store_n(&h->used, 1, __ATOMIC_RELEASE);
    h->pcm = -1;
    out->priv_ = h;
    out->pts = fr->pts != AV_NOPTS_VALUE ? fr->pts : fr->best_effort_timestamp;
    out->duration = fr->duration ? fr->duration : INT64_MIN;
    out->user = (uint64_t)(uintptr_t)fr->opaque;
    if (s->cfg.codec == CIO_CODEC_AAC) {
        out->is_audio = 1;
        out->backend = CIO_MB_SOFTWARE;
        out->sample_rate = fr->sample_rate;
        out->channels = fr->ch_layout.nb_channels;
        out->samples = fr->nb_samples;
        out->sample_format = s->cfg.sample_format;
        int ch = out->channels, n = fr->nb_samples;
        size_t bytes = (size_t)ch * n * (s->cfg.sample_format == CIO_SAMPLE_F32 ? 4 : 2);
        h->pcm = conv_take(s, bytes ? bytes : 1);
        if (h->pcm < 0) { av_frame_unref(fr); __atomic_store_n(&h->used, 0, __ATOMIC_RELEASE); return CIO_MEDIA_ERR_NOMEM; }
        void *dst = s->conv[h->pcm];
        out->pcm = dst;
        int planar = av_sample_fmt_is_planar((AVSampleFormat)fr->format);
        AVSampleFormat sf = av_get_packed_sample_fmt((AVSampleFormat)fr->format);
        for (int c = 0; c < ch; c++) {
            const uint8_t *src = planar ? fr->extended_data[c] : fr->extended_data[0];
            for (int i = 0; i < n; i++) {
                size_t at = planar ? (size_t)i : (size_t)i * ch + c;
                float v;
                if (sf == AV_SAMPLE_FMT_FLT) v = ((const float *)src)[at];
                else if (sf == AV_SAMPLE_FMT_S16) v = ((const int16_t *)src)[at] / 32768.0f;
                else if (sf == AV_SAMPLE_FMT_S32) v = (float)(((const int32_t *)src)[at] / 2147483648.0);
                else v = 0;
                if (s->cfg.sample_format == CIO_SAMPLE_F32) ((float *)dst)[(size_t)i * ch + c] = v;
                else {
                    float q = v * 32768.0f;
                    ((int16_t *)dst)[(size_t)i * ch + c] = (int16_t)(q >= 32767.0f ? 32767 : q <= -32768.0f ? -32768 : (int)lrintf(q));
                }
            }
        }
        return CIO_MEDIA_OK;
    }
    out->width = fr->width - (int)fr->crop_left - (int)fr->crop_right;
    out->height = fr->height - (int)fr->crop_top - (int)fr->crop_bottom;
    out->full_range = fr->color_range == AVCOL_RANGE_JPEG;
    out->matrix = fr->colorspace;
    out->primaries = fr->color_primaries;
    out->transfer = fr->color_trc;
    if (fr->format != f->hw_fmt || f->hw_fmt == AV_PIX_FMT_NONE) {
        out->backend = CIO_MB_SOFTWARE;
        if (f->hw_fell_back) s->info.backend = CIO_MB_SOFTWARE;
        int st = planes_from(fr, out);
        if (st) { av_frame_unref(fr); __atomic_store_n(&h->used, 0, __ATOMIC_RELEASE); }
        return st;
    }
    out->backend = f->id;
    switch (f->id) {
#if CIO_MEDIA_VT
    case CIO_MB_VIDEOTOOLBOX:
        out->gpu = CIO_GPU_VIDEOTOOLBOX;
        out->g.vt.pixel_buffer = fr->data[3];
        break;
#endif
#if CIO_MEDIA_D3D11
    case CIO_MB_D3D11VA:
        out->gpu = CIO_GPU_D3D11;
        out->g.d3d11.texture = fr->data[0];
        out->g.d3d11.index = (uint32_t)(intptr_t)fr->data[1];
        break;
#endif
#if CIO_MEDIA_VK
    case CIO_MB_VULKAN: {
        AVVkFrame *vf = (AVVkFrame *)fr->data[0];
        AVHWFramesContext *fc = (AVHWFramesContext *)fr->hw_frames_ctx->data;
        AVVulkanFramesContext *vfc = (AVVulkanFramesContext *)fc->hwctx;
        out->gpu = CIO_GPU_VULKAN;
        out->g.vk.image = vf->img[0];
        out->g.vk.format = vfc->format[0];
        vfc->lock_frame(fc, vf);
        out->g.vk.layout = vf->layout[0];
        out->g.vk.semaphore = vf->sem[0];
        out->g.vk.wait_value = vf->sem_value[0];
        out->g.vk.queue_family = vf->queue_family[0];
        vfc->unlock_frame(fc, vf);
        break;
    }
#endif
    default: break;
    }
    return CIO_MEDIA_OK;
}

static int ff_map(Stream *s, CioMediaFrame *out) {
    (void)s;
    Held *h = (Held *)out->priv_;
    if (!h || !h->frame) return CIO_MEDIA_ERR_INVALID;
    if (!h->sw && !(h->sw = av_frame_alloc())) return CIO_MEDIA_ERR_NOMEM;
    av_frame_unref(h->sw);
    int e = av_hwframe_transfer_data(h->sw, h->frame, 0);
    if (e < 0) {
        cio::log("media: copying a %s frame down failed (%s)", cio_media_backend_name(out->backend), av_err(e));
        return CIO_MEDIA_ERR_DECODE;
    }
    h->sw->crop_left = h->frame->crop_left;
    h->sw->crop_top = h->frame->crop_top;
    return planes_from(h->sw, out);
}

static void ff_release(Stream *s, CioMediaFrame *out) {
    Held *h = (Held *)out->priv_;
    if (!h) return;
    if (h->pcm >= 0) conv_give(s, h->pcm);
    h->pcm = -1;
    if (h->frame) av_frame_unref(h->frame);
    if (h->sw) av_frame_unref(h->sw);
    __atomic_store_n(&h->used, 0, __ATOMIC_RELEASE);
}

static int ff_flush(Stream *s) {
    avcodec_flush_buffers(ff(s)->ctx);
    return CIO_MEDIA_OK;
}

#if CIO_MEDIA_VK
static void vk_begin(Stream *, CioMediaFrame *out) {
    Held *h = (Held *)out->priv_;
    if (!h || out->gpu != CIO_GPU_VULKAN) return;
    AVVkFrame *vf = (AVVkFrame *)h->frame->data[0];
    AVHWFramesContext *fc = (AVHWFramesContext *)h->frame->hw_frames_ctx->data;
    ((AVVulkanFramesContext *)fc->hwctx)->lock_frame(fc, vf);
    out->g.vk.layout = vf->layout[0];
    out->g.vk.wait_value = vf->sem_value[0];
    out->g.vk.queue_family = vf->queue_family[0];
}
static void vk_end(Stream *, CioMediaFrame *out, int used) {
    Held *h = (Held *)out->priv_;
    if (!h || out->gpu != CIO_GPU_VULKAN) return;
    AVVkFrame *vf = (AVVkFrame *)h->frame->data[0];
    AVHWFramesContext *fc = (AVHWFramesContext *)h->frame->hw_frames_ctx->data;
    if (used) {
        vf->sem_value[0] = out->g.vk.wait_value + 1;
        vf->layout[0] = out->g.vk.layout;
        vf->access[0] = VK_ACCESS_2_NONE;
    }
    ((AVVulkanFramesContext *)fc->hwctx)->unlock_frame(fc, vf);
}
#endif

static int open_sw(Stream *s) { return ff_open_as(s, CIO_MB_SOFTWARE); }
static int open_vk(Stream *s) { return ff_open_as(s, CIO_MB_VULKAN); }
static int open_d3d(Stream *s) { return ff_open_as(s, CIO_MB_D3D11VA); }
static int open_va(Stream *s) { return ff_open_as(s, CIO_MB_VAAPI); }
static int open_vt(Stream *s) { return ff_open_as(s, CIO_MB_VIDEOTOOLBOX); }

static const uint32_t kVideo = (CIO_MEDIA_H264 ? 1u << CIO_CODEC_H264 : 0) | (CIO_MEDIA_HEVC ? 1u << CIO_CODEC_HEVC : 0) |
                               (CIO_MEDIA_VP9 ? 1u << CIO_CODEC_VP9 : 0) | (CIO_MEDIA_AV1 ? 1u << CIO_CODEC_AV1 : 0);
static const Backend kSoftware = {CIO_MB_SOFTWARE, CIO_MEDIA_CODEC_MASK, open_sw, ff_send, ff_receive, ff_map,
                                  ff_release, ff_flush, ff_close, nullptr, nullptr};
#if CIO_MEDIA_VK
static const Backend kVulkan = {CIO_MB_VULKAN, kVideo, open_vk, ff_send, ff_receive, ff_map,
                                ff_release, ff_flush, ff_close, vk_begin, vk_end};
#endif
#if CIO_MEDIA_D3D11
static const Backend kD3d11 = {CIO_MB_D3D11VA, kVideo, open_d3d, ff_send, ff_receive, ff_map,
                               ff_release, ff_flush, ff_close, nullptr, nullptr};
#endif
#if CIO_MEDIA_VK && !defined(_WIN32)
static const Backend kVaapi = {CIO_MB_VAAPI, kVideo, open_va, ff_send, ff_receive, ff_map,
                               ff_release, ff_flush, ff_close, nullptr, nullptr};
#endif
#if CIO_MEDIA_VT
static const Backend kVt = {CIO_MB_VIDEOTOOLBOX, kVideo, open_vt, ff_send, ff_receive, ff_map,
                            ff_release, ff_flush, ff_close, nullptr, nullptr};
#endif
// (hardware back ends whose hwaccel is not in the FFmpeg build answer NO_BACKEND at open)

const Backend *cio::media::ffmpeg_backend(CioMediaBackend id) {
    (void)open_vk; (void)open_d3d; (void)open_va; (void)open_vt; (void)kVideo;
    switch (id) {
    case CIO_MB_SOFTWARE: return &kSoftware;
#if CIO_MEDIA_VK
    case CIO_MB_VULKAN: return &kVulkan;
#endif
#if CIO_MEDIA_D3D11
    case CIO_MB_D3D11VA: return &kD3d11;
#endif
#if CIO_MEDIA_VK && !defined(_WIN32)
    case CIO_MB_VAAPI: return &kVaapi;
#endif
#if CIO_MEDIA_VT
    case CIO_MB_VIDEOTOOLBOX: return &kVt;
#endif
    default: return nullptr;
    }
}

#else   // !CIO_MEDIA_FFMPEG

const Backend *cio::media::ffmpeg_backend(CioMediaBackend) { return nullptr; }

#endif

// ---- Demuxing

#if CIO_MEDIA_DEMUX

struct TrackX {
    CioMediaTrack t;
    Bytes csd[2];
    int nal_len;   // > 0: H.264 / HEVC packets to convert to Annex B
};

struct CioDemux {
    CioMediaIo io;
    FILE *file;
    AVFormatContext *fc;
    AVIOContext *avio;
    AVPacket *pkt;
    uint32_t flags;
    int n;
    TrackX *tr;
    uint8_t *selected;
    Bytes conv;
};

static int io_read(void *u, uint8_t *buf, int n) {
    CioDemux *d = (CioDemux *)u;
    int64_t r = d->io.read(d->io.user, buf, (size_t)n);
    return r > 0 ? (int)r : r == 0 ? AVERROR_EOF : AVERROR(EIO);
}
static int64_t io_seek(void *u, int64_t off, int whence) {
    CioDemux *d = (CioDemux *)u;
    if (whence & AVSEEK_SIZE) return d->io.size >= 0 ? d->io.size : AVERROR(ENOSYS);
    if (!d->io.seek) return AVERROR(ENOSYS);
    return d->io.seek(d->io.user, off, whence & ~AVSEEK_FORCE);
}

static int64_t file_read(void *u, void *buf, size_t n) {
    FILE *f = (FILE *)u;
    size_t r = fread(buf, 1, n, f);
    return r ? (int64_t)r : ferror(f) ? -1 : 0;
}
static int64_t file_seek(void *u, int64_t off, int whence) {
    FILE *f = (FILE *)u;
#if defined(_WIN32)
    if (_fseeki64(f, off, whence)) return -1;
    return _ftelli64(f);
#else
    if (fseeko(f, (off_t)off, whence)) return -1;
    return (int64_t)ftello(f);
#endif
}

static CioCodec codec_of(AVCodecID id) {
    CioCodec c = id == AV_CODEC_ID_H264 ? CIO_CODEC_H264 : id == AV_CODEC_ID_HEVC ? CIO_CODEC_HEVC
               : id == AV_CODEC_ID_VP9 ? CIO_CODEC_VP9 : id == AV_CODEC_ID_AV1 ? CIO_CODEC_AV1
               : id == AV_CODEC_ID_AAC ? CIO_CODEC_AAC : CIO_CODEC_NONE;
    return c && (CIO_MEDIA_CODEC_MASK >> c & 1) ? c : CIO_CODEC_NONE;
}

extern "C" void cio_demux_close(CioDemux *d) {
    if (!d) return;
    if (d->fc) avformat_close_input(&d->fc);
    if (d->avio) {
        av_freep(&d->avio->buffer);
        avio_context_free(&d->avio);
    }
    av_packet_free(&d->pkt);
    if (d->file) fclose(d->file);
    for (int i = 0; i < d->n; i++) { d->tr[i].csd[0].free_all(); d->tr[i].csd[1].free_all(); }
    free(d->tr);
    free(d->selected);
    d->conv.free_all();
    free(d);
}

extern "C" int cio_demux_open(const CioMediaIo *io, uint32_t flags, CioDemux **out) {
    if (!io || !io->read || !out) return CIO_MEDIA_ERR_INVALID;
    *out = nullptr;
    av_setup();
    CioDemux *d = (CioDemux *)calloc(1, sizeof(CioDemux));
    if (!d) return CIO_MEDIA_ERR_NOMEM;
    d->io = *io;
    d->flags = flags;
    const int kBuf = 64 << 10;
    uint8_t *buf = (uint8_t *)av_malloc(kBuf);
    d->avio = buf ? avio_alloc_context(buf, kBuf, 0, d, io_read, nullptr, io->seek ? io_seek : nullptr) : nullptr;
    d->fc = avformat_alloc_context();
    d->pkt = av_packet_alloc();
    if (!d->avio || !d->fc || !d->pkt) { if (!d->avio) av_free(buf); cio_demux_close(d); return CIO_MEDIA_ERR_NOMEM; }
    d->avio->seekable = io->seek ? AVIO_SEEKABLE_NORMAL : 0;
    d->fc->pb = d->avio;
    d->fc->flags |= AVFMT_FLAG_CUSTOM_IO;
    int e = avformat_open_input(&d->fc, nullptr, nullptr, nullptr);
    if (e < 0) {
        cio::log("media: demuxer: not a container this build reads (%s)", av_err(e));
        d->fc = nullptr;   // freed by avformat_open_input on failure
        cio_demux_close(d);
        return e == AVERROR_INVALIDDATA ? CIO_MEDIA_ERR_NOT_BUILT : CIO_MEDIA_ERR_IO;
    }
    int need_info = 0;
    for (unsigned i = 0; i < d->fc->nb_streams; i++) {
        AVCodecParameters *p = d->fc->streams[i]->codecpar;
        if ((p->codec_type == AVMEDIA_TYPE_VIDEO && !p->width) || (p->codec_type == AVMEDIA_TYPE_AUDIO && !p->sample_rate))
            need_info = 1;
    }
    if (need_info && (e = avformat_find_stream_info(d->fc, nullptr)) < 0) cio::log("media: demuxer: no stream info (%s)", av_err(e));
    d->n = (int)d->fc->nb_streams;
    d->tr = (TrackX *)calloc((size_t)d->n + 1, sizeof(TrackX));
    d->selected = (uint8_t *)calloc((size_t)d->n + 1, 1);
    if (!d->tr || !d->selected) { cio_demux_close(d); return CIO_MEDIA_ERR_NOMEM; }
    for (int i = 0; i < d->n; i++) {
        AVStream *st = d->fc->streams[i];
        AVCodecParameters *p = st->codecpar;
        TrackX &x = d->tr[i];
        CioMediaTrack &t = x.t;
        d->selected[i] = 1;
        t.is_audio = p->codec_type == AVMEDIA_TYPE_AUDIO;
        t.codec = codec_of(p->codec_id);
        t.codec_name = avcodec_get_name(p->codec_id);
        t.extradata = p->extradata;
        t.extradata_size = (size_t)p->extradata_size;
        t.width = p->width;
        t.height = p->height;
        t.sample_rate = p->sample_rate;
        t.channels = p->ch_layout.nb_channels;
        t.profile = p->profile;
        t.level = p->level;
        t.duration_us = st->duration != AV_NOPTS_VALUE ? av_rescale_q(st->duration, st->time_base, AVRational{1, 1000000})
                      : d->fc->duration != AV_NOPTS_VALUE ? d->fc->duration : -1;
        t.time_base_num = 1;
        t.time_base_den = 1000000;
        t.frame_rate = st->avg_frame_rate.den ? av_q2d(st->avg_frame_rate) : 0;
        t.bit_rate = p->bit_rate;
        if ((flags & CIO_DEMUX_ANNEXB) && (t.codec == CIO_CODEC_H264 || t.codec == CIO_CODEC_HEVC) && p->extradata_size &&
            !is_annexb(p->extradata, (size_t)p->extradata_size)) {
            Bytes all;
            int nl = 4;
            int ok = t.codec == CIO_CODEC_H264 ? avcc_to_annexb(p->extradata, (size_t)p->extradata_size, &all, &nl)
                                               : hvcc_to_annexb(p->extradata, (size_t)p->extradata_size, &all, &nl);
            if (ok) {
                x.nal_len = nl;
                if (t.codec == CIO_CODEC_H264) ok = annexb_split_h264(all.p, all.n, &x.csd[0], &x.csd[1]);
                else ok = x.csd[0].append(all.p, all.n);
            }
            all.free_all();
            if (ok) {
                for (int k = 0; k < 2; k++) { t.csd[k] = x.csd[k].p; t.csd_size[k] = x.csd[k].n; }
            }
        }
    }
    *out = d;
    return CIO_MEDIA_OK;
}

extern "C" int cio_demux_open_file(const char *path, uint32_t flags, CioDemux **out) {
    if (!path || !out) return CIO_MEDIA_ERR_INVALID;
    FILE *f = fopen(path, "rb");
    if (!f) return CIO_MEDIA_ERR_IO;
    CioMediaIo io = {file_read, file_seek, -1, f};
    io.size = file_seek(f, 0, SEEK_END);
    file_seek(f, 0, SEEK_SET);
    int st = cio_demux_open(&io, flags, out);
    if (st) fclose(f);
    else (*out)->file = f;
    return st;
}

extern "C" CioContainer cio_demux_container(CioDemux *d) {
    const char *n = d && d->fc && d->fc->iformat ? d->fc->iformat->name : "";
    if (strstr(n, "mp4") || strstr(n, "mov")) return CIO_CONTAINER_MP4;
    if (strstr(n, "matroska") || strstr(n, "webm")) return CIO_CONTAINER_WEBM;
    if (!strcmp(n, "ivf")) return CIO_CONTAINER_IVF;
    return CIO_CONTAINER_RAW;
}

extern "C" int cio_demux_track_count(CioDemux *d) { return d ? d->n : 0; }

extern "C" int cio_demux_track(CioDemux *d, int i, CioMediaTrack *out) {
    if (!d || !out || i < 0 || i >= d->n) return CIO_MEDIA_ERR_INVALID;
    *out = d->tr[i].t;
    return CIO_MEDIA_OK;
}

extern "C" int cio_demux_select(CioDemux *d, int i, int on) {
    if (!d || i < 0 || i >= d->n) return CIO_MEDIA_ERR_INVALID;
    d->selected[i] = on != 0;
    d->fc->streams[i]->discard = on ? AVDISCARD_DEFAULT : AVDISCARD_ALL;
    return CIO_MEDIA_OK;
}

extern "C" int cio_demux_read(CioDemux *d, CioMediaPacket *pkt, int *track) {
    if (!d || !pkt) return CIO_MEDIA_ERR_INVALID;
    for (;;) {
        av_packet_unref(d->pkt);
        int e = av_read_frame(d->fc, d->pkt);
        if (e == AVERROR_EOF) return CIO_MEDIA_EOF;
        if (e < 0) return CIO_MEDIA_ERR_IO;
        int i = d->pkt->stream_index;
        if (i < 0 || i >= d->n || !d->selected[i]) continue;
        AVRational tb = d->fc->streams[i]->time_base, us = {1, 1000000};
        memset(pkt, 0, sizeof *pkt);
        pkt->pts = d->pkt->pts == AV_NOPTS_VALUE ? INT64_MIN : av_rescale_q(d->pkt->pts, tb, us);
        pkt->dts = d->pkt->dts == AV_NOPTS_VALUE ? INT64_MIN : av_rescale_q(d->pkt->dts, tb, us);
        pkt->flags = d->pkt->flags & AV_PKT_FLAG_KEY ? CIO_PKT_KEY : 0;
        pkt->data = d->pkt->data;
        pkt->size = (size_t)d->pkt->size;
        if (d->tr[i].nal_len) {
            d->conv.clear();
            if (lp_to_annexb(d->pkt->data, (size_t)d->pkt->size, d->tr[i].nal_len, &d->conv)) {
                pkt->data = d->conv.p;
                pkt->size = d->conv.n;
            }
        }
        if (track) *track = i;
        return CIO_MEDIA_OK;
    }
}

extern "C" int cio_demux_seek(CioDemux *d, int64_t time_us) {
    if (!d) return CIO_MEDIA_ERR_INVALID;
    int idx = -1;
    for (int i = 0; i < d->n; i++)
        if (d->selected[i] && (idx < 0 || (!d->tr[i].t.is_audio && d->tr[idx].t.is_audio))) idx = i;
    if (idx < 0) return CIO_MEDIA_ERR_INVALID;
    int64_t ts = av_rescale_q(time_us, AVRational{1, 1000000}, d->fc->streams[idx]->time_base);
    int e = av_seek_frame(d->fc, idx, ts, AVSEEK_FLAG_BACKWARD);
    return e < 0 ? CIO_MEDIA_ERR_IO : CIO_MEDIA_OK;
}

#else   // no container in this build

extern "C" int cio_demux_open(const CioMediaIo *, uint32_t, CioDemux **out) { if (out) *out = nullptr; return CIO_MEDIA_ERR_NOT_BUILT; }
extern "C" int cio_demux_open_file(const char *, uint32_t, CioDemux **out) { if (out) *out = nullptr; return CIO_MEDIA_ERR_NOT_BUILT; }
extern "C" void cio_demux_close(CioDemux *) {}
extern "C" CioContainer cio_demux_container(CioDemux *) { return CIO_CONTAINER_RAW; }
extern "C" int cio_demux_track_count(CioDemux *) { return 0; }
extern "C" int cio_demux_track(CioDemux *, int, CioMediaTrack *) { return CIO_MEDIA_ERR_NOT_BUILT; }
extern "C" int cio_demux_select(CioDemux *, int, int) { return CIO_MEDIA_ERR_NOT_BUILT; }
extern "C" int cio_demux_read(CioDemux *, CioMediaPacket *, int *) { return CIO_MEDIA_ERR_NOT_BUILT; }
extern "C" int cio_demux_seek(CioDemux *, int64_t) { return CIO_MEDIA_ERR_NOT_BUILT; }

#endif
