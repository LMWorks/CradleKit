// SPDX-License-Identifier: GPL-3.0-or-later
// VideoToolbox directly (CIO_MB_VIDEOTOOLBOX_DIRECT, macOS): a VTDecompressionSession of its own per stream, no
// FFmpeg in the decode path. The format description comes from the parameter sets (H.264 SPS / PPS, HEVC VPS / SPS /
// PPS, from the configuration or in band; a change makes a new session) or, for AV1, from the av1C record (the MP4's,
// or one made from the sequence header OBU of the first packet). Samples are the access units with 4-byte length
// prefixes (AV1: the temporal unit as it is). Decoding is asynchronous with temporal processing, so the session hands
// pictures out in display order; the callback queues them and receive takes them. Pictures are NV12 CVPixelBuffers
// backed by IOSurfaces and Metal-compatible (zero copy for a Metal consumer); CPU planes lock the buffer.
// The approach follows nxnative's dm/host/hle_movie_avc.c (MIT), which reorders by POC itself; here VideoToolbox's
// temporal processing does it.
#include <CoreMedia/CoreMedia.h>
#include <CoreVideo/CoreVideo.h>
#include <VideoToolbox/VideoToolbox.h>
#include <stdlib.h>
#include <string.h>

#include "media/media_int.h"

using namespace cio::media;

namespace {

enum { kQueue = 32 };
struct Pic { CVPixelBufferRef pb; int64_t pts; uint64_t user; };

struct Vt {
    VTDecompressionSessionRef vs;
    CMVideoFormatDescriptionRef fd;
    CMVideoCodecType type;
    Bytes ps[3];       // H.264: SPS, PPS; HEVC: VPS, SPS, PPS (first of each kind, without start codes)
    Bytes ps_live[3];  // what the session was made with
    Bytes av1c;        // AV1: the av1C record
    Bytes sample;
    int w, h;          // AV1: the size for the format description
    int full_range;
    PlatMutex mu;      // guards q (the callback runs on VideoToolbox's thread)
    Pic q[kQueue];
    int nq;
    int eos, drained, red;
    int depth;         // pictures held back for display order (the SPS's reorder bound; AV1 0)
    OSStatus last_error;
    int32_t tb_num, tb_den;
};

static Vt *vt(Stream *s) { return (Vt *)s->impl; }

// ---- parameter sets and samples

template <class F> static void each_nal(const uint8_t *p, size_t n, F fn) {
    size_t i = 0, start = (size_t)-1;
    while (i + 3 <= n) {
        if (!p[i] && !p[i + 1] && p[i + 2] == 1) {
            if (start != (size_t)-1) {
                size_t end = i;
                while (end > start && !p[end - 1]) end--;
                if (end > start) fn(p + start, end - start);
            }
            i += 3;
            start = i;
        } else {
            i++;
        }
    }
    if (start != (size_t)-1 && start < n) fn(p + start, n - start);
}

// Which parameter set a NAL unit is (0..2), -1 for another unit, -2 for one dropped from samples (delimiters)
static int ps_kind(CioCodec c, const uint8_t *nal) {
    if (c == CIO_CODEC_H264) {
        int t = nal[0] & 31;
        return t == 7 ? 0 : t == 8 ? 1 : t == 9 ? -2 : -1;
    }
    int t = nal[0] >> 1 & 63;
    return t == 32 ? 0 : t == 33 ? 1 : t == 34 ? 2 : t == 35 ? -2 : -1;
}

static void keep_ps(Vt *v, CioCodec c, const uint8_t *p, size_t n) {
    each_nal(p, n, [&](const uint8_t *nal, size_t len) {
        int k = ps_kind(c, nal);
        if (k < 0) return;
        v->ps[k].clear();
        v->ps[k].append(nal, len);
    });
}

// The NAL units that are not parameter sets, with 4-byte lengths, into v->sample
static int make_sample(Vt *v, CioCodec c, const uint8_t *p, size_t n) {
    v->sample.clear();
    int ok = 1;
    each_nal(p, n, [&](const uint8_t *nal, size_t len) {
        int k = ps_kind(c, nal);
        if (k >= 0) { v->ps[k].clear(); v->ps[k].append(nal, len); return; }
        if (k == -2) return;
        uint8_t be[4] = {(uint8_t)(len >> 24), (uint8_t)(len >> 16), (uint8_t)(len >> 8), (uint8_t)len};
        if (!v->sample.append(be, 4) || !v->sample.append(nal, len)) ok = 0;
    });
    return ok;
}

// ---- AV1: an av1C record from the sequence header OBU (AV1 spec 5.5; ISO BMFF binding 2.3). 8-bit 4:2:0 is assumed
// for the colour fields, which VideoToolbox takes from the sequence header itself.
struct Bits {
    const uint8_t *p; size_t n, at;
    uint32_t f(int k) { uint32_t v = 0; while (k--) { v = v << 1 | (at < n * 8 ? (p[at >> 3] >> (7 - (at & 7)) & 1) : 0); at++; } return v; }
};
static size_t leb128(const uint8_t *p, size_t n, size_t *len) {
    size_t v = 0;
    for (size_t i = 0; i < 8 && i < n; i++) {
        v |= (size_t)(p[i] & 0x7f) << (7 * i);
        if (!(p[i] & 0x80)) { *len = i + 1; return v; }
    }
    *len = 0;
    return 0;
}
static int av1c_from_packet(Vt *v, const uint8_t *p, size_t n) {
    size_t at = 0;
    while (at < n) {
        uint8_t h = p[at];
        int type = h >> 3 & 15, ext = h >> 2 & 1, has_size = h >> 1 & 1;
        size_t hdr = 1 + (size_t)ext, ll = 0;
        if (hdr > n - at) return 0;
        size_t rem = n - at - hdr, size = rem;
        if (has_size) { size = leb128(p + at + hdr, rem, &ll); if (!ll) return 0; }
        size_t body = at + hdr + ll;
        if (body > n || size > n - body) return 0;
        if (type == 1) {   // OBU_SEQUENCE_HEADER
            Bits b = {p + body, size, 0};
            int profile = (int)b.f(3);
            b.f(1);
            int reduced = (int)b.f(1), level = 0, tier = 0;
            if (reduced) {
                level = (int)b.f(5);
            } else {
                if (b.f(1)) return 0;   // timing info: not met in movies; give up rather than misread
                int delay_present = (int)b.f(1), ops = (int)b.f(5) + 1;
                for (int i = 0; i < ops; i++) {
                    b.f(12);
                    int lv = (int)b.f(5), t = lv > 7 ? (int)b.f(1) : 0;
                    if (!i) { level = lv; tier = t; }
                    if (delay_present && b.f(1)) b.f(4);
                }
            }
            int wb = (int)b.f(4) + 1, hb = (int)b.f(4) + 1;
            int w = (int)b.f(wb) + 1, hh = (int)b.f(hb) + 1;
            if (!v->w || !v->h) { v->w = w; v->h = hh; }
            uint8_t rec[4] = {0x81, (uint8_t)(profile << 5 | level), (uint8_t)(tier << 7 | 0x0c), 0};
            v->av1c.clear();
            // the configOBUs: the sequence header OBU with its size field
            return v->av1c.append(rec, 4) && v->av1c.append(p + at, body + size - at);
        }
        at = body + size;
    }
    return 0;
}

// ---- the reorder bound of the sequence (H.264 7.3.2.1.1 and E.1.1; HEVC 7.3.2.2): how many pictures may follow one in
// decode order and precede it in display order. Without bitstream_restriction H.264 has the DPB size of its level
// (as libavcodec assumes in its strict mode), Baseline and POC type 2 none.
struct Rbsp {
    uint8_t b[512]; size_t n, at; int bad;
    Rbsp(const uint8_t *p, size_t len) : n(0), at(0), bad(0) {
        for (size_t i = 0; i < len && n < sizeof b; i++) {
            if (i >= 2 && p[i] == 3 && !p[i - 1] && !p[i - 2]) continue;   // emulation prevention
            b[n++] = p[i];
        }
    }
    uint32_t u(int k) {
        uint32_t v = 0;
        while (k--) { if (at >= n * 8) { bad = 1; return 0; } v = v << 1 | (b[at >> 3] >> (7 - (at & 7)) & 1); at++; }
        return v;
    }
    uint32_t ue() { int z = 0; while (!u(1)) { if (bad || ++z > 31) { bad = 1; return 0; } } return z ? (1u << z) - 1 + u(z) : 0; }
    int32_t se() { uint32_t k = ue(); return k & 1 ? (int32_t)((k + 1) / 2) : -(int32_t)(k / 2); }
};
static void h264_hrd(Rbsp &r) {
    uint32_t n = r.ue() + 1;
    r.u(8);
    for (uint32_t i = 0; i < n && i < 32; i++) { r.ue(); r.ue(); r.u(1); }
    r.u(20);
}
static int h264_reorder(const uint8_t *sps, size_t len) {
    if (len < 4) return 4;
    Rbsp r(sps + 1, len - 1);
    int profile = (int)r.u(8);
    r.u(8);
    int level = (int)r.u(8);
    r.ue();
    if (profile == 100 || profile == 110 || profile == 122 || profile == 244 || profile == 44 || profile == 83 ||
        profile == 86 || profile == 118 || profile == 128 || profile == 138 || profile == 139 || profile == 134) {
        uint32_t cf = r.ue();
        if (cf == 3) r.u(1);
        r.ue(); r.ue(); r.u(1);
        if (r.u(1))   // scaling matrices
            for (int i = 0; i < (cf == 3 ? 12 : 8); i++)
                if (r.u(1)) {
                    int size = i < 6 ? 16 : 64, last = 8, next = 8;
                    for (int j = 0; j < size && next; j++) { next = (last + r.se() + 256) % 256; if (next) last = next; }
                }
    }
    r.ue();
    uint32_t poc = r.ue();
    if (poc == 0) r.ue();
    else if (poc == 1) { r.u(1); r.se(); r.se(); uint32_t k = r.ue(); for (uint32_t i = 0; i < k && i < 256; i++) r.se(); }
    uint32_t refs = r.ue();
    r.u(1);
    uint32_t wmb = r.ue() + 1, hmu = r.ue() + 1;
    int frame_only = (int)r.u(1);
    if (!frame_only) r.u(1);
    r.u(1);
    if (r.u(1)) { r.ue(); r.ue(); r.ue(); r.ue(); }
    if (r.bad) return 4;
    if (poc == 2 || profile == 66) return 0;
    if (r.u(1)) {   // VUI
        if (r.u(1) && r.u(8) == 255) r.u(32);
        if (r.u(1)) r.u(1);
        if (r.u(1)) { r.u(4); if (r.u(1)) r.u(24); }
        if (r.u(1)) { r.ue(); r.ue(); }
        if (r.u(1)) { r.u(32); r.u(32); r.u(1); }
        int nal = (int)r.u(1);
        if (nal) h264_hrd(r);
        int vcl = (int)r.u(1);
        if (vcl) h264_hrd(r);
        if (nal || vcl) r.u(1);
        r.u(1);
        if (r.u(1)) {   // bitstream_restriction
            r.u(1); r.ue(); r.ue(); r.ue(); r.ue();
            uint32_t reorder = r.ue();
            if (!r.bad) return (int)(reorder > 16 ? 16 : reorder);
        }
    }
    // the level's DPB size in frames (Table A-1's MaxDpbMbs)
    static const struct { int level, mbs; } dpb[] = {{9, 396}, {10, 396}, {11, 900}, {12, 2376}, {13, 2376}, {20, 2376},
        {21, 4752}, {22, 8100}, {30, 8100}, {31, 18000}, {32, 20480}, {40, 32768}, {41, 32768}, {42, 34816}, {50, 110400},
        {51, 184320}, {52, 184320}, {60, 696320}, {61, 696320}, {62, 696320}};
    int mbs = 184320;
    for (auto &d : dpb) if (d.level == level) mbs = d.mbs;
    uint32_t frame_mbs = wmb * hmu * (frame_only ? 1 : 2);
    int n = frame_mbs ? (int)(mbs / frame_mbs) : 16;
    (void)refs;
    return n > 16 ? 16 : n;
}
static int hevc_reorder(const uint8_t *sps, size_t len) {
    if (len < 4) return 4;
    Rbsp r(sps + 2, len - 2);
    r.u(4);
    int sub = (int)r.u(3);
    r.u(1);
    r.u(32); r.u(32); r.u(32);   // general profile, tier, flags, level: 96 bits
    int pp[8] = {0}, lp[8] = {0};
    for (int i = 0; i < sub; i++) { pp[i] = (int)r.u(1); lp[i] = (int)r.u(1); }
    if (sub > 0) for (int i = sub; i < 8; i++) r.u(2);
    for (int i = 0; i < sub; i++) { if (pp[i]) { r.u(32); r.u(32); r.u(24); } if (lp[i]) r.u(8); }
    r.ue();
    if (r.ue() == 3) r.u(1);
    r.ue(); r.ue();
    if (r.u(1)) { r.ue(); r.ue(); r.ue(); r.ue(); }
    r.ue(); r.ue(); r.ue();
    int all = (int)r.u(1);
    uint32_t reorder = 0;
    for (int i = all ? 0 : sub; i <= sub; i++) { r.ue(); reorder = r.ue(); r.ue(); }
    return r.bad ? 4 : (int)(reorder > 16 ? 16 : reorder);
}

// ---- the session

static void on_frame(void *ref, void *src, OSStatus st, VTDecodeInfoFlags, CVImageBufferRef img, CMTime pts, CMTime) {
    Vt *v = (Vt *)ref;
    if (st || !img) {
        if (st) v->last_error = st;
        return;
    }
    cio::Lock l(&v->mu);
    if (v->nq == kQueue) {   // the caller does not take frames: the oldest goes
        CVPixelBufferRelease(v->q[0].pb);
        memmove(v->q, v->q + 1, sizeof(Pic) * --v->nq);
    }
    int64_t t = INT64_MIN;
    if (CMTIME_IS_VALID(pts) && pts.timescale) t = pts.value * v->tb_den / ((int64_t)pts.timescale * v->tb_num);
    // VideoToolbox hands pictures out in decode order (temporal processing does not reorder them): kept sorted by time,
    // receive takes the first once more than `depth` wait
    int k = v->nq;
    while (k > 0 && v->q[k - 1].pts > t) { v->q[k] = v->q[k - 1]; k--; }
    v->q[k] = Pic{CVPixelBufferRetain(img), t, (uint64_t)(uintptr_t)src};
    v->nq++;
}

static void close_session(Vt *v) {
    if (v->vs) {
        VTDecompressionSessionWaitForAsynchronousFrames(v->vs);
        VTDecompressionSessionInvalidate(v->vs);
        CFRelease(v->vs);
        v->vs = nullptr;
    }
    if (v->fd) { CFRelease(v->fd); v->fd = nullptr; }
}

static bool same_ps(Vt *v) {
    for (int i = 0; i < 3; i++)
        if (v->ps[i].n != v->ps_live[i].n || (v->ps[i].n && memcmp(v->ps[i].p, v->ps_live[i].p, v->ps[i].n))) return false;
    return true;
}

static int open_session(Stream *s, Vt *v) {
    close_session(v);
    OSStatus st;
    CioCodec c = s->cfg.codec;
    if (c == CIO_CODEC_H264) {
        if (!v->ps[0].n || !v->ps[1].n) return 0;
        const uint8_t *ps[2] = {v->ps[0].p, v->ps[1].p};
        size_t sz[2] = {v->ps[0].n, v->ps[1].n};
        st = CMVideoFormatDescriptionCreateFromH264ParameterSets(nullptr, 2, ps, sz, 4, &v->fd);
    } else if (c == CIO_CODEC_HEVC) {
        if (!v->ps[0].n || !v->ps[1].n || !v->ps[2].n) return 0;
        const uint8_t *ps[3] = {v->ps[0].p, v->ps[1].p, v->ps[2].p};
        size_t sz[3] = {v->ps[0].n, v->ps[1].n, v->ps[2].n};
        st = CMVideoFormatDescriptionCreateFromHEVCParameterSets(nullptr, 3, ps, sz, 4, nullptr, &v->fd);
    } else {
        if (!v->av1c.n || !v->w || !v->h) return 0;
        CFDataRef rec = CFDataCreate(nullptr, v->av1c.p, (CFIndex)v->av1c.n);
        const void *ak[] = {CFSTR("av1C")}, *av[] = {rec};
        CFDictionaryRef atoms = CFDictionaryCreate(nullptr, ak, av, 1, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
        const void *ek[] = {kCMFormatDescriptionExtension_SampleDescriptionExtensionAtoms}, *ev[] = {atoms};
        CFDictionaryRef ext = CFDictionaryCreate(nullptr, ek, ev, 1, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
        st = CMVideoFormatDescriptionCreate(nullptr, kCMVideoCodecType_AV1, v->w, v->h, ext, &v->fd);
        CFRelease(ext);
        CFRelease(atoms);
        CFRelease(rec);
    }
    if (st) {
        if (!v->red++) cio::log("media/vt: no format description (%d)", (int)st);
        v->fd = nullptr;
        return -1;
    }
    CFTypeRef fr = CMFormatDescriptionGetExtension(v->fd, kCMFormatDescriptionExtension_FullRangeVideo);
    v->full_range = fr && CFGetTypeID(fr) == CFBooleanGetTypeID() && CFBooleanGetValue((CFBooleanRef)fr);
    int32_t pf = v->full_range ? kCVPixelFormatType_420YpCbCr8BiPlanarFullRange : kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange;
    CFNumberRef n = CFNumberCreate(nullptr, kCFNumberSInt32Type, &pf);
    CFDictionaryRef io = CFDictionaryCreate(nullptr, nullptr, nullptr, 0, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
    const void *k[] = {kCVPixelBufferPixelFormatTypeKey, kCVPixelBufferIOSurfacePropertiesKey, kCVPixelBufferMetalCompatibilityKey};
    const void *vv[] = {n, io, kCFBooleanTrue};
    CFDictionaryRef attrs = CFDictionaryCreate(nullptr, k, vv, 3, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
    // hardware only: a software VideoToolbox decoder is not what this back end is for
    const void *sk[] = {kVTVideoDecoderSpecification_RequireHardwareAcceleratedVideoDecoder};
    const void *sv[] = {kCFBooleanTrue};
    CFDictionaryRef spec = CFDictionaryCreate(nullptr, sk, sv, 1, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
    VTDecompressionOutputCallbackRecord cb = {on_frame, v};
    st = VTDecompressionSessionCreate(nullptr, v->fd, spec, attrs, &cb, &v->vs);
    CFRelease(spec);
    CFRelease(attrs);
    CFRelease(io);
    CFRelease(n);
    if (st) {
        if (!v->red++) cio::log("media/vt: VTDecompressionSessionCreate (%s): %d", cio_media_codec_name(c), (int)st);
        v->vs = nullptr;
        return -1;
    }
    if (s->cfg.flags & CIO_MEDIA_REALTIME) VTSessionSetProperty(v->vs, kVTDecompressionPropertyKey_RealTime, kCFBooleanTrue);
    v->depth = c == CIO_CODEC_H264 ? h264_reorder(v->ps[0].p, v->ps[0].n) : c == CIO_CODEC_HEVC ? hevc_reorder(v->ps[1].p, v->ps[1].n) : 0;
    for (int i = 0; i < 3; i++) { v->ps_live[i].clear(); v->ps_live[i].append(v->ps[i].p, v->ps[i].n); }
    return 1;
}

static void vt_close(Stream *s) {
    Vt *v = vt(s);
    if (!v) return;
    close_session(v);
    for (int i = 0; i < v->nq; i++) CVPixelBufferRelease(v->q[i].pb);
    for (int i = 0; i < 3; i++) { v->ps[i].free_all(); v->ps_live[i].free_all(); }
    v->av1c.free_all();
    v->sample.free_all();
    free(v);
    s->impl = nullptr;
}

static int vt_open(Stream *s) {
    CioCodec c = s->cfg.codec;
    CMVideoCodecType t = c == CIO_CODEC_H264 ? kCMVideoCodecType_H264 : c == CIO_CODEC_HEVC ? kCMVideoCodecType_HEVC
                       : c == CIO_CODEC_AV1 ? kCMVideoCodecType_AV1 : 0;
    if (!t || !VTIsHardwareDecodeSupported(t)) return CIO_MEDIA_ERR_NO_BACKEND;
    Vt *v = (Vt *)calloc(1, sizeof(Vt));
    if (!v) return CIO_MEDIA_ERR_NOMEM;
    s->impl = v;
    plat_mutex_init(&v->mu);
    v->type = t;
    v->tb_num = (int32_t)s->cfg.time_base_num;
    v->tb_den = (int32_t)s->cfg.time_base_den;
    v->w = s->cfg.width;
    v->h = s->cfg.height;
    if (c == CIO_CODEC_AV1) {
        if (s->extra.n >= 4 && s->extra.p[0] == 0x81) v->av1c.append(s->extra.p, s->extra.n);
    } else if (s->extra.n) {
        keep_ps(v, c, s->extra.p, s->extra.n);
    }
    // A session now when the configuration is complete: a refused profile shows at open (else at the first packet)
    if ((c == CIO_CODEC_H264 && v->ps[0].n && v->ps[1].n) || (c == CIO_CODEC_HEVC && v->ps[0].n && v->ps[1].n && v->ps[2].n) ||
        (c == CIO_CODEC_AV1 && v->av1c.n && v->w)) {
        if (open_session(s, v) < 0) { vt_close(s); return CIO_MEDIA_ERR_NO_BACKEND; }
    }
    return CIO_MEDIA_OK;
}

static int vt_send(Stream *s, const CioMediaPacket *p) {
    Vt *v = vt(s);
    if (p->flags & CIO_PKT_EOS) {
        if (v->vs) {
            VTDecompressionSessionFinishDelayedFrames(v->vs);
            VTDecompressionSessionWaitForAsynchronousFrames(v->vs);
        }
        v->eos = 1;
        return CIO_MEDIA_OK;
    }
    {
        cio::Lock l(&v->mu);
        if (v->nq >= kQueue - 4) return CIO_MEDIA_AGAIN;   // receive first
    }
    CioCodec c = s->cfg.codec;
    const uint8_t *data;
    size_t size;
    if (c == CIO_CODEC_AV1) {
        if (!v->av1c.n) av1c_from_packet(v, p->data, p->size);
        data = p->data;
        size = p->size;
    } else {
        if (!make_sample(v, c, p->data, p->size)) return CIO_MEDIA_ERR_NOMEM;
        data = v->sample.p;
        size = v->sample.n;
    }
    if (!v->vs || (c != CIO_CODEC_AV1 && !same_ps(v))) {
        if (v->vs) VTDecompressionSessionWaitForAsynchronousFrames(v->vs);   // the old session's pictures first
        int o = open_session(s, v);
        if (o < 0) return CIO_MEDIA_ERR_DECODE;
        if (!o) return CIO_MEDIA_OK;   // no configuration yet: nothing to decode with
    }
    if (!size) return CIO_MEDIA_OK;
    CMBlockBufferRef bb = nullptr;
    CMSampleBufferRef sb = nullptr;
    OSStatus st = CMBlockBufferCreateWithMemoryBlock(nullptr, nullptr, size, nullptr, nullptr, 0, size, 0, &bb);
    if (!st) st = CMBlockBufferReplaceDataBytes(data, bb, 0, size);
    CMSampleTimingInfo ti = {kCMTimeInvalid, kCMTimeInvalid, kCMTimeInvalid};
    if (p->pts != INT64_MIN) ti.presentationTimeStamp = CMTimeMake(p->pts * v->tb_num, v->tb_den);
    if (p->dts != INT64_MIN) ti.decodeTimeStamp = CMTimeMake(p->dts * v->tb_num, v->tb_den);
    if (!st) st = CMSampleBufferCreateReady(nullptr, bb, v->fd, 1, 1, &ti, 1, &size, &sb);
    if (bb) CFRelease(bb);
    if (st) return CIO_MEDIA_ERR_NOMEM;
    VTDecodeFrameFlags fl = kVTDecodeFrame_EnableTemporalProcessing;
    if (!(s->cfg.flags & CIO_MEDIA_SYNCHRONOUS)) fl |= kVTDecodeFrame_EnableAsynchronousDecompression;
    VTDecodeInfoFlags info = 0;
    st = VTDecompressionSessionDecodeFrame(v->vs, sb, fl, (void *)(uintptr_t)p->user, &info);
    CFRelease(sb);
    if (st == kVTInvalidSessionErr) {   // (the system took the decoder away, e.g. while in the background)
        open_session(s, v);
        return CIO_MEDIA_ERR_DECODE;
    }
    if (st) {
        if (v->red++ < 8) cio::log("media/vt: VTDecompressionSessionDecodeFrame: %d", (int)st);
        return CIO_MEDIA_ERR_DECODE;
    }
    return CIO_MEDIA_OK;
}

static int vt_receive(Stream *s, CioMediaFrame *out) {
    Vt *v = vt(s);
    Pic p;
    {
        cio::Lock l(&v->mu);
        if (!v->nq) return v->eos ? CIO_MEDIA_EOF : CIO_MEDIA_AGAIN;
        if (!v->eos && v->nq <= v->depth) return CIO_MEDIA_AGAIN;
        p = v->q[0];
        memmove(v->q, v->q + 1, sizeof(Pic) * --v->nq);
    }
    out->backend = CIO_MB_VIDEOTOOLBOX_DIRECT;
    out->pts = p.pts;
    out->duration = INT64_MIN;
    out->user = p.user;
    CGRect r = CVImageBufferGetCleanRect(p.pb);
    out->width = r.size.width > 0 ? (int)r.size.width : (int)CVPixelBufferGetWidth(p.pb);
    out->height = r.size.height > 0 ? (int)r.size.height : (int)CVPixelBufferGetHeight(p.pb);
    out->full_range = v->full_range;
    CFTypeRef m = CVBufferCopyAttachment(p.pb, kCVImageBufferYCbCrMatrixKey, nullptr);
    out->matrix = !m ? 2 : CFEqual(m, kCVImageBufferYCbCrMatrix_ITU_R_709_2) ? 1 : CFEqual(m, kCVImageBufferYCbCrMatrix_ITU_R_601_4) ? 6
                : CFEqual(m, kCVImageBufferYCbCrMatrix_ITU_R_2020) ? 9 : 2;
    if (m) CFRelease(m);
    out->primaries = out->transfer = 2;
    out->format = CIO_PIX_NV12;
    out->gpu = CIO_GPU_VIDEOTOOLBOX;
    out->g.vt.pixel_buffer = p.pb;
    out->priv_ = p.pb;
    return CIO_MEDIA_OK;
}

static int vt_map(Stream *, CioMediaFrame *f) {
    uintptr_t raw = (uintptr_t)f->priv_;
    CVPixelBufferRef pb = (CVPixelBufferRef)(raw & ~(uintptr_t)1);
    if (!pb) return CIO_MEDIA_ERR_DECODE;
    if (!(raw & 1u)) {
        if (CVPixelBufferLockBaseAddress(pb, kCVPixelBufferLock_ReadOnly)) return CIO_MEDIA_ERR_DECODE;
        f->priv_ = (void *)(raw | 1u);
    }
    f->n_planes = 2;
    for (int i = 0; i < 2; i++) {
        f->planes[i] = (uint8_t *)CVPixelBufferGetBaseAddressOfPlane(pb, (size_t)i);
        f->strides[i] = (int32_t)CVPixelBufferGetBytesPerRowOfPlane(pb, (size_t)i);
    }
    return CIO_MEDIA_OK;
}

static void vt_release(Stream *, CioMediaFrame *f) {
    uintptr_t raw = (uintptr_t)f->priv_;
    CVPixelBufferRef pb = (CVPixelBufferRef)(raw & ~(uintptr_t)1);
    if (!pb) return;
    if (raw & 1u) CVPixelBufferUnlockBaseAddress(pb, kCVPixelBufferLock_ReadOnly);
    CVPixelBufferRelease(pb);
}

static int vt_flush(Stream *s) {
    Vt *v = vt(s);
    if (v->vs) {
        VTDecompressionSessionFinishDelayedFrames(v->vs);
        VTDecompressionSessionWaitForAsynchronousFrames(v->vs);
    }
    cio::Lock l(&v->mu);
    for (int i = 0; i < v->nq; i++) CVPixelBufferRelease(v->q[i].pb);
    v->nq = 0;
    v->eos = 0;
    return CIO_MEDIA_OK;
}

const Backend kVtDirect = {CIO_MB_VIDEOTOOLBOX_DIRECT,
                           (CIO_MEDIA_H264 ? 1u << CIO_CODEC_H264 : 0) | (CIO_MEDIA_HEVC ? 1u << CIO_CODEC_HEVC : 0) |
                               (CIO_MEDIA_AV1 ? 1u << CIO_CODEC_AV1 : 0),
                           vt_open, vt_send, vt_receive, vt_map, vt_release, vt_flush, vt_close, nullptr, nullptr};

}  // namespace

const Backend *cio::media::platform_backend(CioMediaBackend id) {
    return id == CIO_MB_VIDEOTOOLBOX_DIRECT ? &kVtDirect : nullptr;
}
