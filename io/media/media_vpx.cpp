// SPDX-License-Identifier: GPL-3.0-or-later
// libvpx's VP9 decoder (CIO_MB_LIBVPX): the software VP9 path DKB Recomp and Orbitals proved on their movies
// (dkb-cradle runtime/ov_movie.c, orbitals-cradle runtime/sdk/ov/ov_codec.c: four threads, row multithreading). Built
// when the game's list has vp9 and libvpx is in the deps folder (CIO_MEDIA_LIBVPX). Pictures stay in libvpx's frame
// buffers, which come from this stream's pool (vpx_codec_set_frame_buffer_functions): a buffer goes back to the pool
// once libvpx no longer references it and the caller released the frame, so frames are handed out without a copy.
#include <stdlib.h>
#include <string.h>

#include "media/media_int.h"

#ifndef CIO_MEDIA_LIBVPX
#define CIO_MEDIA_LIBVPX 0
#endif

#if CIO_MEDIA_LIBVPX
#include <vpx/vp8dx.h>
#include <vpx/vpx_decoder.h>
#include <vpx/vpx_frame_buffer.h>

using namespace cio::media;

namespace {

enum { kBuffers = 32, kReady = 16, kTimes = 64 };
struct Fb { uint8_t *data; size_t size; int lib, held; };
struct Pic { vpx_image_t img; Fb *fb; int64_t pts; uint64_t user; };
struct Vpx {
    vpx_codec_ctx_t ctx;
    int on, eos, red;
    Fb fb[kBuffers];
    Pic ready[kReady];
    int n_ready;
    struct { int64_t pts; uint64_t user; } times[kTimes];   // by the packet's slot, passed as user_priv
    uint32_t next;
};

static Vpx *vpx(Stream *s) { return (Vpx *)s->impl; }

static int get_fb(void *priv, size_t min, vpx_codec_frame_buffer_t *out) {
    Vpx *v = (Vpx *)priv;
    Fb *best = nullptr;
    for (Fb &f : v->fb)
        if (!__atomic_load_n(&f.lib, __ATOMIC_ACQUIRE) && !__atomic_load_n(&f.held, __ATOMIC_ACQUIRE) &&
            (!best || (f.size >= min && best->size < min)))
            best = &f;
    if (!best) return -1;
    if (best->size < min) {
        free(best->data);
        best->data = (uint8_t *)calloc(1, min);   // (libvpx asks for zeroed memory)
        best->size = best->data ? min : 0;
        if (!best->data) return -1;
    }
    __atomic_store_n(&best->lib, 1, __ATOMIC_RELEASE);
    out->data = best->data;
    out->size = best->size;
    out->priv = best;
    return 0;
}

static int release_fb(void *, vpx_codec_frame_buffer_t *fb) {
    if (fb && fb->priv) __atomic_store_n(&((Fb *)fb->priv)->lib, 0, __ATOMIC_RELEASE);
    return 0;
}

static void vpx_close_(Stream *s) {
    Vpx *v = vpx(s);
    if (!v) return;
    if (v->on) vpx_codec_destroy(&v->ctx);
    for (Fb &f : v->fb) free(f.data);
    free(v);
    s->impl = nullptr;
}

static int vpx_open_(Stream *s) {
    if (s->cfg.codec != CIO_CODEC_VP9) return CIO_MEDIA_ERR_NO_BACKEND;
    Vpx *v = (Vpx *)calloc(1, sizeof(Vpx));
    if (!v) return CIO_MEDIA_ERR_NOMEM;
    s->impl = v;
    vpx_codec_dec_cfg_t cfg = {};
    cfg.threads = s->threads > 0 ? (unsigned)s->threads : 4;
    cfg.w = s->cfg.width > 0 ? (unsigned)s->cfg.width : 0;
    cfg.h = s->cfg.height > 0 ? (unsigned)s->cfg.height : 0;
    if (vpx_codec_dec_init(&v->ctx, vpx_codec_vp9_dx(), &cfg, 0) != VPX_CODEC_OK) { vpx_close_(s); return CIO_MEDIA_ERR_NO_BACKEND; }
    v->on = 1;
    vpx_codec_control(&v->ctx, VP9D_SET_ROW_MT, 1);
    if (vpx_codec_set_frame_buffer_functions(&v->ctx, get_fb, release_fb, v) != VPX_CODEC_OK) {
        vpx_close_(s);
        return CIO_MEDIA_ERR_NO_BACKEND;
    }
    cio::log("media/libvpx: %s, %u threads", vpx_codec_version_str(), cfg.threads);
    return CIO_MEDIA_OK;
}

// The pictures the last call made, into the ready queue
static void collect(Vpx *v) {
    vpx_codec_iter_t it = nullptr;
    vpx_image_t *img;
    while ((img = vpx_codec_get_frame(&v->ctx, &it))) {
        if (v->n_ready == kReady) break;
        uint32_t k = (uint32_t)(uintptr_t)img->user_priv % kTimes;
        Fb *fb = (Fb *)img->fb_priv;
        if (fb) __atomic_add_fetch(&fb->held, 1, __ATOMIC_RELEASE);
        v->ready[v->n_ready++] = Pic{*img, fb, v->times[k].pts, v->times[k].user};
    }
}

static int vpx_send_(Stream *s, const CioMediaPacket *p) {
    Vpx *v = vpx(s);
    if (p->flags & CIO_PKT_EOS) {
        vpx_codec_decode(&v->ctx, nullptr, 0, nullptr, 0);   // (the end: pictures still held come out)
        collect(v);
        v->eos = 1;
        return CIO_MEDIA_OK;
    }
    if (v->n_ready > kReady - 4) return CIO_MEDIA_AGAIN;   // receive first
    uint32_t k = v->next++ % kTimes;
    v->times[k].pts = p->pts;
    v->times[k].user = p->user;
    if (vpx_codec_decode(&v->ctx, p->data, (unsigned)p->size, (void *)(uintptr_t)k, 0) != VPX_CODEC_OK) {
        if (v->red++ < 8) cio::log("media/libvpx: %s (%s)", vpx_codec_error(&v->ctx), vpx_codec_error_detail(&v->ctx) ? vpx_codec_error_detail(&v->ctx) : "");
        return CIO_MEDIA_ERR_DECODE;
    }
    collect(v);
    return CIO_MEDIA_OK;
}

static int vpx_receive_(Stream *s, CioMediaFrame *out) {
    Vpx *v = vpx(s);
    if (!v->n_ready) return v->eos ? CIO_MEDIA_EOF : CIO_MEDIA_AGAIN;
    Pic p = v->ready[0];
    memmove(v->ready, v->ready + 1, sizeof(Pic) * (size_t)--v->n_ready);
    const vpx_image_t &im = p.img;
    out->backend = CIO_MB_LIBVPX;
    out->pts = p.pts;
    out->duration = INT64_MIN;
    out->user = p.user;
    out->width = (int)im.d_w;
    out->height = (int)im.d_h;
    out->full_range = im.range == VPX_CR_FULL_RANGE;
    out->matrix = im.cs == VPX_CS_BT_709 ? 1 : im.cs == VPX_CS_BT_601 || im.cs == VPX_CS_SMPTE_170 ? 6
                : im.cs == VPX_CS_BT_2020 ? 9 : im.cs == VPX_CS_SMPTE_240 ? 7 : 2;
    out->primaries = out->transfer = 2;
    int deep = (im.fmt & VPX_IMG_FMT_HIGHBITDEPTH) != 0;
    if ((im.fmt & ~VPX_IMG_FMT_HIGHBITDEPTH) != VPX_IMG_FMT_I420) {   // 4:2:2 / 4:4:4 profiles: not handed out
        if (p.fb) __atomic_sub_fetch(&p.fb->held, 1, __ATOMIC_RELEASE);
        if (v->red++ < 8) cio::log("media/libvpx: picture format %#x is not 4:2:0", (unsigned)im.fmt);
        return CIO_MEDIA_ERR_DECODE;
    }
    out->format = deep ? CIO_PIX_I010 : CIO_PIX_I420;
    out->n_planes = 3;
    for (int i = 0; i < 3; i++) {
        out->planes[i] = im.planes[i];
        out->strides[i] = im.stride[i];
    }
    out->priv_ = p.fb;
    return CIO_MEDIA_OK;
}

static int vpx_map_(Stream *, CioMediaFrame *) { return CIO_MEDIA_OK; }
static void vpx_release_(Stream *, CioMediaFrame *f) {
    if (f->priv_) __atomic_sub_fetch(&((Fb *)f->priv_)->held, 1, __ATOMIC_RELEASE);
}
static int vpx_flush_(Stream *s) {
    Vpx *v = vpx(s);
    for (int i = 0; i < v->n_ready; i++)
        if (v->ready[i].fb) __atomic_sub_fetch(&v->ready[i].fb->held, 1, __ATOMIC_RELEASE);
    v->n_ready = 0;
    v->eos = 0;
    // (libvpx has no flush: the next key frame starts afresh; pictures in its frame-parallel queue are dropped by
    // draining them now)
    vpx_codec_decode(&v->ctx, nullptr, 0, nullptr, 0);
    vpx_codec_iter_t it = nullptr;
    while (vpx_codec_get_frame(&v->ctx, &it)) {}
    return CIO_MEDIA_OK;
}

const Backend kVpx = {CIO_MB_LIBVPX, 1u << CIO_CODEC_VP9, vpx_open_, vpx_send_, vpx_receive_, vpx_map_,
                      vpx_release_, vpx_flush_, vpx_close_, nullptr, nullptr};

}  // namespace

const Backend *cio::media::libvpx_backend(CioMediaBackend id) { return id == CIO_MB_LIBVPX ? &kVpx : nullptr; }

#else

const cio::media::Backend *cio::media::libvpx_backend(CioMediaBackend) { return nullptr; }

#endif
