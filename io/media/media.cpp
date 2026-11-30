// SPDX-License-Identifier: GPL-3.0-or-later
// io/media core: the build's lists, the back-end order (platform default, per-game policy, per-stream order), opening
// a stream on the first back end that takes it, the packet form back ends get (Annex B for H.264 / HEVC with the
// parameter sets in front after open and flush), CPU plane conversion.
#include <stdlib.h>
#include <string.h>

#include "media/media_int.h"

using namespace cio::media;

// ---- names and lists

extern "C" const char *cio_media_status_name(int st) {
    switch (st) {
    case CIO_MEDIA_OK: return "ok";
    case CIO_MEDIA_AGAIN: return "again";
    case CIO_MEDIA_EOF: return "end of stream";
    case CIO_MEDIA_ERR_NOT_BUILT: return "not in this build";
    case CIO_MEDIA_ERR_NO_BACKEND: return "no back end can decode it";
    case CIO_MEDIA_ERR_INVALID: return "invalid argument";
    case CIO_MEDIA_ERR_DECODE: return "decode error";
    case CIO_MEDIA_ERR_NOMEM: return "out of memory";
    case CIO_MEDIA_ERR_IO: return "read or parse error";
    default: return "unknown status";
    }
}

extern "C" const char *cio_media_codec_name(CioCodec c) {
    switch (c) {
    case CIO_CODEC_H264: return "h264";
    case CIO_CODEC_HEVC: return "hevc";
    case CIO_CODEC_VP9: return "vp9";
    case CIO_CODEC_AV1: return "av1";
    case CIO_CODEC_AAC: return "aac";
    default: return "none";
    }
}

extern "C" const char *cio_media_backend_name(CioMediaBackend b) {
    switch (b) {
    case CIO_MB_SOFTWARE: return "software";
    case CIO_MB_VULKAN: return "vulkan";
    case CIO_MB_D3D11VA: return "d3d11va";
    case CIO_MB_VAAPI: return "vaapi";
    case CIO_MB_VIDEOTOOLBOX: return "videotoolbox";
    case CIO_MB_PS5: return "ps5";
    case CIO_MB_MEDIA_FOUNDATION: return "mediafoundation";
    case CIO_MB_VIDEOTOOLBOX_DIRECT: return "vt-direct";
    case CIO_MB_LIBVPX: return "libvpx";
    default: return "none";
    }
}

extern "C" uint32_t cio_media_codecs_built(void) { return CIO_MEDIA_CODEC_MASK; }
extern "C" uint32_t cio_media_containers_built(void) { return CIO_MEDIA_CONTAINER_MASK; }

static const Backend *backend_of(CioMediaBackend id) {
    const Backend *b = ffmpeg_backend(id);
    if (!b) b = libvpx_backend(id);
    return b ? b : platform_backend(id);
}

extern "C" uint32_t cio_media_backends_built(void) {
    uint32_t m = 0;
    for (int i = 1; i < CIO_MB_COUNT; i++)
        if (backend_of((CioMediaBackend)i)) m |= 1u << i;
    return m;
}

// The platform defaults. Video: the GPU's decoder first (frames stay in GPU memory), software last; on Windows the
// order between Vulkan Video and D3D11VA is the measured one (io/media/README.md, "Measurements"). AAC: software,
// except on the PS5, where the console's own decoder library comes first (the system interfaces wherever there is one).
extern "C" int cio_media_default_order(CioCodec c, CioMediaBackend *out, int cap) {
    CioMediaBackend o[8];
    int n = 0;
#if defined(__PROSPERO__)
    if (c == CIO_CODEC_AAC) o[n++] = CIO_MB_PS5;   // libSceAudiodec; FFmpeg when it does not load or take the stream
#endif
    if (c != CIO_CODEC_AAC) {
#if defined(__PROSPERO__)
        if (c != CIO_CODEC_AV1) o[n++] = CIO_MB_PS5;   // the console's decoder has AVC, HEVC, VP9; AV1 is software
#elif defined(__APPLE__)
        o[n++] = CIO_MB_VIDEOTOOLBOX_DIRECT;   // measured: several times libavcodec's VideoToolbox hwaccel
        o[n++] = CIO_MB_VIDEOTOOLBOX;
#elif defined(_WIN32)
        // measured for a Vulkan renderer (io/media/README.md): Vulkan Video's frames are its own (the least CPU, no
        // copy); then Media Foundation imported into the device, which beat D3D11VA imported the same way; VP9 (which
        // the RTX 4060's Vulkan driver lacks) the same two. A CPU consumer: see cio_media_open
        if (c != CIO_CODEC_VP9) o[n++] = CIO_MB_VULKAN;
        o[n++] = CIO_MB_MEDIA_FOUNDATION;
        o[n++] = CIO_MB_D3D11VA;
        if (c == CIO_CODEC_VP9) o[n++] = CIO_MB_VULKAN;
#else
        o[n++] = CIO_MB_VULKAN;
        o[n++] = CIO_MB_VAAPI;
#endif
    }
    if (c == CIO_CODEC_VP9) o[n++] = CIO_MB_LIBVPX;   // VP9 in software: libvpx first, libavcodec's after it
    o[n++] = CIO_MB_SOFTWARE;
    int k = 0;
    for (int i = 0; i < n && k < cap; i++) out[k++] = o[i];
    return k;
}

// ---- policy

static PlatMutex g_mu = PLAT_MUTEX_INIT;
static struct {
    CioMediaCodecPolicy pol[8];
    uint32_t n_pol;
    CioMediaVulkan vk;
    int have_vk;
    int threads;
    int ps5_pipe, ps5_queue;
    char hint[CIO_MB_COUNT][128];
} g;

extern "C" int cio_media_configure(const CioMediaConfig *cfg) {
    if (!cfg || cfg->n_policies > 8) return CIO_MEDIA_ERR_INVALID;
    for (uint32_t i = 0; i < cfg->n_policies; i++)
        if (cfg->policies[i].n > CIO_MB_COUNT) return CIO_MEDIA_ERR_INVALID;
    cio::Lock l(&g_mu);
    g.n_pol = cfg->n_policies;
    for (uint32_t i = 0; i < cfg->n_policies; i++) g.pol[i] = cfg->policies[i];
    g.have_vk = cfg->vulkan != nullptr;
    if (cfg->vulkan) g.vk = *cfg->vulkan;
    g.threads = cfg->threads;
    g.ps5_pipe = cfg->ps5_compute_pipe;
    g.ps5_queue = cfg->ps5_compute_queue;
    for (int i = 0; i < CIO_MB_COUNT; i++) cio::copy_str(g.hint[i], sizeof g.hint[i], cfg->device_hint[i]);
    return CIO_MEDIA_OK;
}

namespace cio::media {
void ps5_compute_queue(int *pipe, int *queue) {
    cio::Lock l(&g_mu);
    *pipe = g.ps5_pipe;
    *queue = g.ps5_queue;
}
void device_hint(CioMediaBackend b, char *out, size_t cap) {
    cio::Lock l(&g_mu);
    cio::copy_str(out, cap, g.hint[b]);
}
}  // namespace cio::media

// ---- conversion buffers

namespace cio::media {

int conv_take(Stream *s, size_t n) {
    cio::Lock l(&s->mu);
    int best = -1;
    for (int i = 0; i < 8; i++) {
        if (s->conv_busy[i]) continue;
        if (s->conv_cap[i] >= n) { best = i; break; }
        if (best < 0) best = i;
    }
    if (best < 0) return -1;
    if (s->conv_cap[best] < n) {
        free(s->conv[best]);
        s->conv[best] = (uint8_t *)malloc(n);
        s->conv_cap[best] = s->conv[best] ? n : 0;
        if (!s->conv[best]) return -1;
    }
    s->conv_busy[best] = 1;
    return best;
}

void conv_give(Stream *s, int slot) {
    cio::Lock l(&s->mu);
    if (slot >= 0 && slot < 8) s->conv_busy[slot] = 0;
}

int convert_planes(Stream *s, CioMediaFrame *f, CioPixFormat want, int *slot) {
    *slot = -1;
    if (want == CIO_PIX_NATIVE || want == f->format) return CIO_MEDIA_OK;
    if (!((f->format == CIO_PIX_NV12 && want == CIO_PIX_I420) || (f->format == CIO_PIX_I420 && want == CIO_PIX_NV12)))
        return CIO_MEDIA_OK;   // 10-bit and others stay as they are
    int w = f->width, h = f->height, cw = (w + 1) / 2, ch = (h + 1) / 2;
    size_t need = (size_t)w * h + (size_t)cw * ch * 2;
    int k = conv_take(s, need);
    if (k < 0) return CIO_MEDIA_ERR_NOMEM;
    uint8_t *y = s->conv[k], *c = y + (size_t)w * h;
    for (int r = 0; r < h; r++) memcpy(y + (size_t)r * w, f->planes[0] + (size_t)r * f->strides[0], (size_t)w);
    if (want == CIO_PIX_I420) {
        uint8_t *u = c, *v = c + (size_t)cw * ch;
        for (int r = 0; r < ch; r++) {
            const uint8_t *src = f->planes[1] + (size_t)r * f->strides[1];
            for (int x = 0; x < cw; x++) {
                u[(size_t)r * cw + x] = src[2 * x];
                v[(size_t)r * cw + x] = src[2 * x + 1];
            }
        }
        f->planes[1] = u; f->planes[2] = v;
        f->strides[0] = w; f->strides[1] = f->strides[2] = cw;
        f->n_planes = 3;
    } else {
        for (int r = 0; r < ch; r++) {
            const uint8_t *u = f->planes[1] + (size_t)r * f->strides[1], *v = f->planes[2] + (size_t)r * f->strides[2];
            uint8_t *o = c + (size_t)r * cw * 2;
            for (int x = 0; x < cw; x++) { o[2 * x] = u[x]; o[2 * x + 1] = v[x]; }
        }
        f->planes[1] = c; f->planes[2] = nullptr;
        f->strides[0] = w; f->strides[1] = cw * 2; f->strides[2] = 0;
        f->n_planes = 2;
    }
    f->planes[0] = y;
    f->format = want;
    *slot = k;
    return CIO_MEDIA_OK;
}

}  // namespace cio::media

// ---- streams

static int codec_built(CioCodec c) { return (unsigned)c - 1u < 31u && (CIO_MEDIA_CODEC_MASK >> c & 1); }

// The configuration in the form back ends take
static int prepare_extra(Stream *s, const CioMediaStreamConfig &c) {
    s->nal_len = 4;
    Bytes raw;
    if (c.extradata && c.extradata_size) {
        if (!raw.append(c.extradata, c.extradata_size)) { raw.free_all(); return CIO_MEDIA_ERR_NOMEM; }
    } else {
        for (int i = 0; i < 2; i++)
            if (c.csd[i] && c.csd_size[i] && !raw.append(c.csd[i], c.csd_size[i])) { raw.free_all(); return CIO_MEDIA_ERR_NOMEM; }
    }
    int ok = 1;
    if ((c.codec == CIO_CODEC_H264 || c.codec == CIO_CODEC_HEVC) && raw.n && !is_annexb(raw.p, raw.n)) {
        ok = c.codec == CIO_CODEC_H264 ? avcc_to_annexb(raw.p, raw.n, &s->extra, &s->nal_len)
                                       : hvcc_to_annexb(raw.p, raw.n, &s->extra, &s->nal_len);
        s->lp_config = ok;
    } else if (c.codec == CIO_CODEC_AAC && !raw.n && c.sample_rate > 0 && c.channels > 0) {
        uint8_t asc[2];
        ok = aac_make_asc(c.sample_rate, c.channels, asc) && s->extra.append(asc, 2);
    } else if (raw.n) {
        ok = s->extra.append(raw.p, raw.n);
    }
    raw.free_all();
    return ok ? CIO_MEDIA_OK : CIO_MEDIA_ERR_INVALID;
}

extern "C" int cio_media_open(const CioMediaStreamConfig *cfg, CioMediaStream **out) {
    if (!cfg || !out) return CIO_MEDIA_ERR_INVALID;
    *out = nullptr;
    if (!codec_built(cfg->codec)) return CIO_MEDIA_ERR_NOT_BUILT;
    Stream *s = (Stream *)calloc(1, sizeof(Stream));
    if (!s) return CIO_MEDIA_ERR_NOMEM;
    plat_mutex_init(&s->mu);
    s->cfg = *cfg;
    s->cfg.extradata = nullptr;   // copied into extra
    s->cfg.csd[0] = s->cfg.csd[1] = nullptr;
    s->cfg.order = nullptr;
    s->cfg.vulkan = nullptr;
    if (!s->cfg.time_base_num || !s->cfg.time_base_den) { s->cfg.time_base_num = 1; s->cfg.time_base_den = 1000000; }
    if (!s->cfg.sample_format) s->cfg.sample_format = CIO_SAMPLE_S16;
    int st = prepare_extra(s, *cfg);
    if (st) { free(s); return st; }
    s->need_ps = 1;
    s->info.codec = cfg->codec;

    // The order: the stream's, else the codec's policy, else the platform's
    CioMediaBackend order[CIO_MB_COUNT];
    int n = 0;
    {
        cio::Lock l(&g_mu);
        if (cfg->order && cfg->n_order) {
            for (uint32_t i = 0; i < cfg->n_order && n < CIO_MB_COUNT; i++) order[n++] = cfg->order[i];
        } else {
            for (uint32_t p = 0; p < g.n_pol; p++)
                if (g.pol[p].codec == cfg->codec)
                    for (uint32_t i = 0; i < g.pol[p].n && n < CIO_MB_COUNT; i++) order[n++] = g.pol[p].order[i];
        }
        if (!n) {
            n = cio_media_default_order(cfg->codec, order, CIO_MB_COUNT);
#if defined(_WIN32)
            // CPU planes: Media Foundation's copy down (Lock2D) was the slowest, so it goes after D3D11VA
            if (cfg->output == CIO_MEDIA_OUT_CPU)
                for (int i = 0; i + 1 < n; i++)
                    if (order[i] == CIO_MB_MEDIA_FOUNDATION && order[i + 1] == CIO_MB_D3D11VA) {
                        order[i] = CIO_MB_D3D11VA;
                        order[i + 1] = CIO_MB_MEDIA_FOUNDATION;
                    }
#endif
        }
        if (cfg->vulkan) { s->vk = *cfg->vulkan; s->have_vk = 1; }
        else if (g.have_vk) { s->vk = g.vk; s->have_vk = 1; }
        s->threads = cfg->threads ? cfg->threads : g.threads;
    }
    st = CIO_MEDIA_ERR_NO_BACKEND;
    for (int i = 0; i < n; i++) {
        const Backend *b = backend_of(order[i]);
        if (!b || !(b->codecs >> cfg->codec & 1)) continue;
        s->be = b;
        s->info.backend = b->id;
        st = b->open(s);
        if (st == CIO_MEDIA_OK) break;
        s->be = nullptr;
        s->impl = nullptr;
        if (st != CIO_MEDIA_ERR_NO_BACKEND) break;
    }
    if (st != CIO_MEDIA_OK) {
        cio::log("media: %s: no back end opened (%s)", cio_media_codec_name(cfg->codec), cio_media_status_name(st));
        s->extra.free_all();
        free(s);
        return st;
    }
    cio::log("media: %s stream on %s", cio_media_codec_name(cfg->codec), cio_media_backend_name(s->be->id));
    *out = (CioMediaStream *)s;
    return CIO_MEDIA_OK;
}

extern "C" void cio_media_close(CioMediaStream *h) {
    Stream *s = (Stream *)h;
    if (!s) return;
    if (s->be) s->be->close(s);
#if defined(_WIN32)
    bridge_close(s);
#endif
    s->extra.free_all();
    s->pkt.free_all();
    for (int i = 0; i < 8; i++) free(s->conv[i]);
    free(s);
}

extern "C" int cio_media_info(CioMediaStream *h, CioMediaStreamInfo *out) {
    Stream *s = (Stream *)h;
    if (!s || !out) return CIO_MEDIA_ERR_INVALID;
    *out = s->info;
    return CIO_MEDIA_OK;
}

extern "C" int cio_media_send(CioMediaStream *h, const CioMediaPacket *pkt) {
    Stream *s = (Stream *)h;
    if (!s || !pkt) return CIO_MEDIA_ERR_INVALID;
    CioMediaPacket p = *pkt;
    int eos = p.flags & CIO_PKT_EOS;
    if (p.size) {
        p.flags &= ~(uint32_t)CIO_PKT_EOS;
        CioCodec c = s->cfg.codec;
        if (c == CIO_CODEC_H264 || c == CIO_CODEC_HEVC) {
            s->pkt.clear();
            if (s->need_ps && s->extra.n && !s->pkt.append(s->extra.p, s->extra.n)) return CIO_MEDIA_ERR_NOMEM;
            // Length prefixes and start codes can look alike (a 4-byte length of 256..511 reads as a 3-byte start
            // code): the configuration's form decides first, the other is the fallback
            size_t mark = s->pkt.n;
            int lp_first = s->lp_config || !is_annexb(p.data, p.size);
            if (!lp_first || !lp_to_annexb(p.data, p.size, s->nal_len, &s->pkt)) {
                s->pkt.n = mark;   // Annex B as it is
                if (!s->pkt.append(p.data, p.size)) return CIO_MEDIA_ERR_NOMEM;
            }
            p.data = s->pkt.p;
            p.size = s->pkt.n;
        }
        int st = s->be->send(s, &p);
        if (st != CIO_MEDIA_OK) return st;
        s->need_ps = 0;
    }
    if (eos) {
        CioMediaPacket e = {};
        e.flags = CIO_PKT_EOS;
        e.pts = e.dts = INT64_MIN;
        return s->be->send(s, &e);
    }
    return CIO_MEDIA_OK;
}

extern "C" int cio_media_flush(CioMediaStream *h) {
    Stream *s = (Stream *)h;
    if (!s) return CIO_MEDIA_ERR_INVALID;
    s->need_ps = 1;
    return s->be->flush(s);
}

static int finish_video(Stream *s, CioMediaFrame *f) {
    if (f->is_audio || !f->planes[0]) return CIO_MEDIA_OK;
    int slot;
    return convert_planes(s, f, s->cfg.pix_format, &slot);
}

extern "C" int cio_media_receive(CioMediaStream *h, CioMediaFrame *out) {
    Stream *s = (Stream *)h;
    if (!s || !out) return CIO_MEDIA_ERR_INVALID;
    memset(out, 0, sizeof *out);
    int st = s->be->receive(s, out);
    if (st != CIO_MEDIA_OK) return st;
    if (out->is_audio) {
        s->info.sample_rate = out->sample_rate;
        s->info.channels = out->channels;
    } else {
        s->info.width = out->width;
        s->info.height = out->height;
        if (s->cfg.output == CIO_MEDIA_OUT_CPU && !out->planes[0]) {
            st = s->be->map(s, out);
            if (st != CIO_MEDIA_OK) { s->be->release(s, out); return st; }
        }
        st = finish_video(s, out);
        if (st != CIO_MEDIA_OK) { s->be->release(s, out); return st; }
#if defined(_WIN32)
        // a D3D11 texture for a renderer that gave its Vulkan device: imported into it
        if (out->gpu == CIO_GPU_D3D11 && s->have_vk && s->cfg.output == CIO_MEDIA_OUT_GPU) bridge_take(s, out);
#endif
    }
    return CIO_MEDIA_OK;
}

extern "C" int cio_media_map(CioMediaStream *h, CioMediaFrame *f) {
    Stream *s = (Stream *)h;
    if (!s || !f) return CIO_MEDIA_ERR_INVALID;
    if (f->is_audio || f->planes[0]) return CIO_MEDIA_OK;
#if defined(_WIN32)
    if (bridge_owns(f)) return CIO_MEDIA_ERR_INVALID;   // (imported into Vulkan: the decoder's frame is gone)
#endif
    int st = s->be->map(s, f);
    return st ? st : finish_video(s, f);
}

extern "C" void cio_media_release(CioMediaStream *h, CioMediaFrame *f) {
    Stream *s = (Stream *)h;
    if (!s || !f) return;
    if (f->planes[0]) {
        cio::Lock l(&s->mu);
        for (int i = 0; i < 8; i++)
            if (s->conv_busy[i] && s->conv[i] == f->planes[0]) s->conv_busy[i] = 0;
    }
#if defined(_WIN32)
    if (bridge_owns(f)) bridge_release(s, f);
    else
#endif
        s->be->release(s, f);
    memset(f, 0, sizeof *f);
}

extern "C" void cio_media_gpu_begin(CioMediaStream *h, CioMediaFrame *f) {
    Stream *s = (Stream *)h;
#if defined(_WIN32)
    if (s && f && bridge_owns(f)) { bridge_begin(s, f); return; }
#endif
    if (s && f && f->gpu != CIO_GPU_NONE && s->be->gpu_begin) s->be->gpu_begin(s, f);
}

extern "C" void cio_media_gpu_end(CioMediaStream *h, CioMediaFrame *f, int used) {
    Stream *s = (Stream *)h;
#if defined(_WIN32)
    if (s && f && bridge_owns(f)) { bridge_end(s, f, used); return; }
#endif
    if (s && f && f->gpu != CIO_GPU_NONE && s->be->gpu_end) s->be->gpu_end(s, f, used);
}

extern "C" void cio_media_config_from_track(const CioMediaTrack *t, CioMediaStreamConfig *cfg) {
    memset(cfg, 0, sizeof *cfg);
    if (!t) return;
    cfg->codec = t->codec;
    cfg->extradata = t->extradata;
    cfg->extradata_size = t->extradata_size;
    if (!t->extradata_size)
        for (int i = 0; i < 2; i++) { cfg->csd[i] = t->csd[i]; cfg->csd_size[i] = t->csd_size[i]; }
    cfg->width = t->width;
    cfg->height = t->height;
    cfg->sample_rate = t->sample_rate;
    cfg->channels = t->channels;
    cfg->time_base_num = 1;
    cfg->time_base_den = 1000000;
}

#if !defined(__PROSPERO__) && !defined(__APPLE__) && !defined(_WIN32)
// (the system back ends are ps5/, darwin/, win32/; media_ffmpeg.cpp defines ffmpeg_backend in every build)
const Backend *cio::media::platform_backend(CioMediaBackend) { return nullptr; }
#endif
