// SPDX-License-Identifier: GPL-3.0-or-later
// The PS5's own decoders (__PROSPERO__ only). NOT RUN ON A CONSOLE YET: compiled against declarations written here
// from the console SDK's interface facts; every step logs its return code so a first run shows where it stands.
//
// Video: the firmware's video decoder library (libSceVideodec2: AVC, HEVC, VP9; no AV1, which stays on libdav1d). It
// is a system module, loaded with sceSysmoduleLoadModule and resolved with sceKernelDlsym (the homebrew SDK has no stub
// library for it, and a title that never plays a movie should not import it). The decoder works on a compute queue of
// its own (pipe 2, queue 2 unless cio_media_configure names others) and three memories it asks for: CPU (heap), GPU
// (direct memory, type C), CPU+GPU (direct memory, type C shared); it keeps its references in them. One call decodes
// one access unit (Annex B) and may write one picture, in display order, into the frame buffer the call hands it (NV12:
// Y with the reported pitch, then UV at pitch * height); a picture the call does not produce leaves the buffer free
// for the next call. At the end, Flush hands out the pictures still held, one per call. A new sequence (a size change)
// is reported as an error and needs a Reset (which drops what it held). Frame buffers are direct memory mapped for
// the CPU and the GPU: the frame's planes are that memory (no copy), and the renderer can sample it (CIO_GPU_PS5).
//
// Audio: the firmware's audio decoder library (libSceAudiodec, MPEG-4 AAC: LC, HE-AAC; raw frames with the stream's
// sampling frequency index, or ADTS), first in the PS5's AAC order, FFmpeg's software AAC the fallback when the module
// does not load or the stream is outside what it takes. One synchronous call per access unit, no output delay in its
// "nondelay" mode, interleaved S16 or float, channels in L R C LFE Ls Rs order.
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>

#include "media/media_int.h"

using namespace cio::media;

extern "C" {
int sceSysmoduleLoadModule(uint16_t id);
int sceKernelLoadStartModule(const char *path, size_t args, const void *argp, uint32_t flags, void *opt, int *res);
int sceKernelDlsym(int handle, const char *name, void **address);
int sceKernelAllocateMainDirectMemory(size_t len, size_t alignment, int type, off_t *start);
int sceKernelMapDirectMemory(void **addr, size_t len, int prot, int flags, off_t start, size_t alignment);
int sceKernelReleaseDirectMemory(off_t start, size_t len);
int sceKernelMunmap(void *addr, size_t len);
}

namespace {

// ---- direct memory
enum { kTypeC = 11, kTypeCShared = 12 };   // memory types: GPU (C), CPU and GPU (C shared)
enum { kProtCpuRead = 0x01, kProtCpuRw = 0x02, kProtGpuRw = 0x30, kMapNoCoalesce = 0x400000 };
const size_t kPage = 16384;

struct Dmem {
    void *addr;
    off_t off;
    size_t size;
};

static size_t round_up(size_t v, size_t a) { return (v + a - 1) / a * a; }

static int dmem_alloc(Dmem *m, size_t size, size_t align, int type) {
    memset(m, 0, sizeof *m);
    if (!size) return 0;
    align = align < kPage ? kPage : round_up(align, kPage);
    size = round_up(size, kPage);
    int r = sceKernelAllocateMainDirectMemory(size, align, type, &m->off);
    if (r) { cio::log("media/ps5: direct memory of %zu bytes (type %d): %#x", size, type, (unsigned)r); return r; }
    r = sceKernelMapDirectMemory(&m->addr, size, kProtCpuRead | kProtCpuRw | kProtGpuRw, kMapNoCoalesce, m->off, align);
    if (r) {
        cio::log("media/ps5: mapping direct memory: %#x", (unsigned)r);
        sceKernelReleaseDirectMemory(m->off, size);
        m->addr = nullptr;
        return r;
    }
    m->size = size;
    return 0;
}

static void dmem_free(Dmem *m) {
    if (m->addr) {
        sceKernelMunmap(m->addr, m->size);
        sceKernelReleaseDirectMemory(m->off, m->size);
    }
    memset(m, 0, sizeof *m);
}

static int module_open(uint16_t id, const char *path) {
    int r = sceSysmoduleLoadModule(id);
    if (r) { cio::log("media/ps5: sceSysmoduleLoadModule(%#x): %#x", id, (unsigned)r); return -1; }
    int res = 0;
    int h = sceKernelLoadStartModule(path, 0, nullptr, 0, nullptr, &res);
    if (h < 0) { cio::log("media/ps5: %s: %#x", path, (unsigned)h); return -1; }
    return h;
}

// ---- libSceVideodec2 (declarations from the interface's facts)
const uint64_t kTsInvalid = ~0ull;
const int32_t kAuto = -1;
const uint32_t kCodecAvc = 1, kCodecHevc = 974921, kCodecVp9 = 2382845;
const int32_t kErrNewSequence = (int32_t)0x811D0300;

struct VdConfig {
    size_t this_size;
    uint32_t resource_type;   // 1: compute
    uint32_t codec_type, profile, max_level;
    int32_t max_width, max_height, max_dpb;
    uint32_t input_queue_depth;
    void *compute_queue;
    uint64_t affinity;        // 0: inherit
    int32_t priority;         // -1: inherit
    bool optimize_progressive, check_memory_type;
    uint8_t reserved0, reserved1;
    void *extra;
};
struct VdMemory {
    size_t this_size;
    size_t cpu_size; void *cpu;
    size_t gpu_size; void *gpu;
    size_t cpu_gpu_size; void *cpu_gpu;
    size_t max_frame_size;
    uint32_t frame_alignment, reserved0;
};
struct VdInput { size_t this_size; void *au; size_t au_size; uint64_t pts, dts, attached; };
struct VdOutput {
    size_t this_size;
    bool valid, error_frame;
    uint8_t picture_count;
    bool discarded;
    uint32_t codec_type, width, pitch, height;
    void *frame;
    size_t frame_size;
    uint32_t frame_format, pitch_bytes;
};
struct VdFrame { size_t this_size; void *frame; size_t frame_size; bool accepted; };
struct VdComputeMemory { size_t this_size; size_t cpu_gpu_size; void *cpu_gpu; };
struct VdComputeConfig { size_t this_size; uint16_t pipe, queue; bool check_memory_type; uint8_t reserved0; uint16_t reserved1; };
struct VdHevcExtra { size_t this_size; int32_t tier; int8_t depth_luma, depth_chroma; uint16_t reserved0;
                     int32_t max_temporal_id; uint32_t hdr_format, gpu_load_level; };
struct VdVp9Extra { size_t this_size; int8_t max_depth; uint32_t hdr_format; };
// The picture information: each codec's starts {this_size, valid, pts, dts, attached}; the sizes must match the
// library's, so the whole structures are declared
struct VdAvcInfo {
    size_t this_size; bool valid; uint64_t pts, dts, attached;
    uint8_t idr, profile_idc, level_idc; uint32_t width_mbs_minus1, height_map_units_minus1; uint8_t frame_mbs_only;
    uint8_t cropping; uint32_t crop_left, crop_right, crop_top, crop_bottom;
    uint8_t aspect_present, aspect_idc; uint16_t sar_w, sar_h;
    uint8_t signal_present, video_format, full_range, colour_present, primaries, transfer, matrix;
    uint8_t timing_present; uint32_t units_in_tick, time_scale; uint8_t fixed_rate;
    uint8_t restriction, max_dec_frame_buffering;
    uint8_t pic_struct_present, pic_struct, field_pic, bottom_field;
    uint8_t sps_present, pps_present, aud_present, eoseq_present, eos_present, filler_present, timing_sei, buffering_sei;
    uint8_t constraint[6];
};
struct VdHevcInfo {
    size_t this_size; bool valid; uint64_t pts, dts, attached;
    uint32_t width, height; uint8_t depth_luma_minus8, depth_chroma_minus8;
    uint8_t timing_present; uint32_t units_in_tick, time_scale;
    uint32_t aspect_present; uint8_t aspect_idc; uint16_t sar_w, sar_h;
    uint8_t signal_present, video_format, full_range, colour_present, primaries, transfer, matrix, field_info_present;
    uint32_t pic_struct, source_scan_type, duplicate, conformance_window;
    uint32_t conf_left, conf_right, conf_top, conf_bottom;
    uint32_t display_window, disp_left, disp_right, disp_top, disp_bottom;
    uint8_t chroma_loc_present, chroma_loc_top, chroma_loc_bottom, field_seq;
    uint8_t vps_present, sps_present, pps_present, aud_present, eoseq_present, eos_present, filler_present, timing_sei,
        buffering_sei, frame_packing_sei, alt_transfer_sei, idr, irap, profile_space, tier, profile_idc, progressive,
        interlaced, frame_only, level_idc, sub_profile_present, sub_level_present, sub_profile_space, sub_tier,
        sub_profile_idc, sub_level_idc, sub_ordering_present, max_dec_pic_buffering_minus1, preferred_transfer;
    uint8_t cropping; uint32_t crop_left, crop_right, crop_top, crop_bottom;
};
struct VdVp9Info {
    size_t this_size; bool valid; uint64_t pts, dts, attached;
    uint32_t profile, level, key_frame, intra_only;
    uint8_t bit_depth, color_range; uint32_t color_space;
    uint32_t frames;
    uint32_t width, height, render_width, render_height;
};

struct {
    int state;   // 0 not tried, 1 ready, -1 unavailable
    int32_t (*query_compute)(VdComputeMemory *);
    int32_t (*alloc_compute)(const VdComputeConfig *, const VdComputeMemory *, void **);
    int32_t (*query_memory)(const VdConfig *, VdMemory *);
    int32_t (*create)(const VdConfig *, const VdMemory *, void **);
    int32_t (*destroy)(void *);
    int32_t (*decode)(void *, const VdInput *, VdFrame *, VdOutput *);
    int32_t (*flush)(void *, VdFrame *, VdOutput *);
    int32_t (*reset)(void *);
    int32_t (*avc_info)(const VdOutput *, VdAvcInfo *, VdAvcInfo *);
    int32_t (*hevc_info)(const VdOutput *, VdHevcInfo *);
    int32_t (*vp9_info)(const VdOutput *, VdVp9Info *);
    void *compute_queue;
    Dmem compute_mem;
} V;
PlatMutex g_vmu = PLAT_MUTEX_INIT;

template <class F> static bool sym(int h, const char *name, F *out) {
    void *p = nullptr;
    if (sceKernelDlsym(h, name, &p) || !p) { cio::log("media/ps5: no %s", name); return false; }
    *out = (F)p;
    return true;
}

static bool videodec_ready() {
    cio::Lock l(&g_vmu);
    if (V.state) return V.state > 0;
    V.state = -1;
    int h = module_open(0xcf, "/system/common/lib/libSceVideodec2.sprx");
    if (h < 0) return false;
    if (!sym(h, "sceVideodec2QueryComputeMemoryInfo", &V.query_compute) ||
        !sym(h, "sceVideodec2AllocateComputeQueue", &V.alloc_compute) ||
        !sym(h, "sceVideodec2QueryDecoderMemoryInfo", &V.query_memory) || !sym(h, "sceVideodec2CreateDecoder", &V.create) ||
        !sym(h, "sceVideodec2DeleteDecoder", &V.destroy) || !sym(h, "sceVideodec2Decode", &V.decode) ||
        !sym(h, "sceVideodec2Flush", &V.flush) || !sym(h, "sceVideodec2Reset", &V.reset) ||
        !sym(h, "sceVideodec2GetAvcPictureInfo", &V.avc_info) || !sym(h, "sceVideodec2GetHevcPictureInfo", &V.hevc_info) ||
        !sym(h, "sceVideodec2GetVp9PictureInfo", &V.vp9_info))
        return false;
    // One compute queue for every decoder of the process
    VdComputeMemory cm = {sizeof cm, 0, nullptr};
    int32_t r = V.query_compute(&cm);
    if (r) { cio::log("media/ps5: sceVideodec2QueryComputeMemoryInfo: %#x", (unsigned)r); return false; }
    if (dmem_alloc(&V.compute_mem, cm.cpu_gpu_size, kPage, kTypeCShared)) return false;
    cm.cpu_gpu = V.compute_mem.addr;
    int pipe = 0, queue = 0;
    ps5_compute_queue(&pipe, &queue);
    VdComputeConfig cc = {sizeof cc, (uint16_t)(pipe ? pipe : 2), (uint16_t)(queue ? queue : 2), false, 0, 0};
    r = V.alloc_compute(&cc, &cm, &V.compute_queue);
    if (r) {
        cio::log("media/ps5: sceVideodec2AllocateComputeQueue(pipe %u, queue %u): %#x", cc.pipe, cc.queue, (unsigned)r);
        dmem_free(&V.compute_mem);
        return false;
    }
    cio::log("media/ps5: video decoder library ready (compute pipe %u queue %u)", cc.pipe, cc.queue);
    V.state = 1;
    return true;
}

// ---- video streams

enum { kBuffers = 12, kReady = 12 };
struct Pic { int fb; int64_t pts; uint64_t user; uint32_t w, h, pitch; };
struct Vid {
    void *dec;
    void *cpu_mem;
    Dmem gpu, cpu_gpu, frames;
    size_t fb_size;
    uint8_t *fb[kBuffers];
    int fb_busy[kBuffers];   // 1: holds a picture not yet received or held by the caller
    Pic ready[kReady];
    int n_ready;
    int eos, drained;
    VdHevcExtra hevc;
    VdVp9Extra vp9;
};

static Vid *vid(Stream *s) { return (Vid *)s->impl; }

static void vid_close(Stream *s) {
    Vid *v = vid(s);
    if (!v) return;
    if (v->dec) V.destroy(v->dec);
    dmem_free(&v->frames);
    dmem_free(&v->gpu);
    dmem_free(&v->cpu_gpu);
    free(v->cpu_mem);
    free(v);
    s->impl = nullptr;
}

static int vid_open(Stream *s) {
    CioCodec c = s->cfg.codec;
    if (c != CIO_CODEC_H264 && c != CIO_CODEC_HEVC && c != CIO_CODEC_VP9) return CIO_MEDIA_ERR_NO_BACKEND;
    if (!videodec_ready()) return CIO_MEDIA_ERR_NO_BACKEND;
    Vid *v = (Vid *)calloc(1, sizeof(Vid));
    if (!v) return CIO_MEDIA_ERR_NOMEM;
    s->impl = v;
    int big = s->cfg.width > 1920 || s->cfg.height > 1088;
    VdConfig cfg;
    memset(&cfg, 0, sizeof cfg);
    cfg.this_size = sizeof cfg;
    cfg.resource_type = 1;
    cfg.max_dpb = kAuto;
    cfg.input_queue_depth = 4;
    cfg.compute_queue = V.compute_queue;
    cfg.priority = -1;
    cfg.optimize_progressive = true;
    cfg.max_width = big ? 3840 : 1920;
    cfg.max_height = big ? 2160 : 1088;
    if (c == CIO_CODEC_H264) {
        cfg.codec_type = kCodecAvc;
        cfg.profile = 100;              // High (decodes Main and Baseline streams too)
        cfg.max_level = big ? 52 : 42;
    } else if (c == CIO_CODEC_HEVC) {
        cfg.codec_type = kCodecHevc;
        cfg.profile = 1;                // Main
        cfg.max_level = big ? 153 : 123;   // 5.1, 4.1
        v->hevc = VdHevcExtra{sizeof(VdHevcExtra), 1 /* high tier */, 8, 8, 0, -1, 0, 1};
        cfg.extra = &v->hevc;
    } else {
        cfg.codec_type = kCodecVp9;
        cfg.profile = 0;
        cfg.max_level = big ? 51 : 41;
        v->vp9 = VdVp9Extra{sizeof(VdVp9Extra), 8, 0};
        cfg.extra = &v->vp9;
    }
    VdMemory mem;
    memset(&mem, 0, sizeof mem);
    mem.this_size = sizeof mem;
    int32_t r = V.query_memory(&cfg, &mem);
    if (r) { cio::log("media/ps5: sceVideodec2QueryDecoderMemoryInfo: %#x", (unsigned)r); vid_close(s); return CIO_MEDIA_ERR_NO_BACKEND; }
    v->cpu_mem = mem.cpu_size ? aligned_alloc(64, round_up(mem.cpu_size, 64)) : nullptr;
    if ((mem.cpu_size && !v->cpu_mem) || dmem_alloc(&v->gpu, mem.gpu_size, kPage, kTypeC) ||
        dmem_alloc(&v->cpu_gpu, mem.cpu_gpu_size, kPage, kTypeCShared)) {
        vid_close(s);
        return CIO_MEDIA_ERR_NOMEM;
    }
    mem.cpu = v->cpu_mem;
    mem.gpu = v->gpu.addr;
    mem.cpu_gpu = v->cpu_gpu.addr;
    size_t align = mem.frame_alignment > kPage ? mem.frame_alignment : kPage;
    v->fb_size = round_up(mem.max_frame_size, align);
    if (dmem_alloc(&v->frames, v->fb_size * kBuffers, align, kTypeC)) { vid_close(s); return CIO_MEDIA_ERR_NOMEM; }
    for (int i = 0; i < kBuffers; i++) v->fb[i] = (uint8_t *)v->frames.addr + v->fb_size * i;
    r = V.create(&cfg, &mem, &v->dec);
    if (r) { cio::log("media/ps5: sceVideodec2CreateDecoder (%s): %#x", cio_media_codec_name(c), (unsigned)r); v->dec = nullptr; vid_close(s); return CIO_MEDIA_ERR_NO_BACKEND; }
    V.reset(v->dec);
    cio::log("media/ps5: %s decoder: CPU %zu, GPU %zu, CPU+GPU %zu bytes, %d frame buffers of %zu", cio_media_codec_name(c),
             mem.cpu_size, mem.gpu_size, mem.cpu_gpu_size, kBuffers, v->fb_size);
    return CIO_MEDIA_OK;
}

static int free_fb(Vid *v) {
    for (int i = 0; i < kBuffers; i++)
        if (!__atomic_load_n(&v->fb_busy[i], __ATOMIC_ACQUIRE)) return i;
    return -1;
}

// The picture the call wrote into buffer fb, if any
static void take(Stream *s, Vid *v, int fb, const VdOutput &o) {
    if (!o.valid || o.discarded || o.error_frame || v->n_ready == kReady) return;
    int64_t pts = INT64_MIN;
    uint64_t user = 0;
    if (s->cfg.codec == CIO_CODEC_H264) {
        VdAvcInfo a, b;
        memset(&a, 0, sizeof a); memset(&b, 0, sizeof b);
        a.this_size = b.this_size = sizeof a;
        if (!V.avc_info(&o, &a, o.picture_count == 2 ? &b : nullptr) && a.valid) { pts = (int64_t)a.pts; user = a.attached; }
    } else if (s->cfg.codec == CIO_CODEC_HEVC) {
        VdHevcInfo a;
        memset(&a, 0, sizeof a);
        a.this_size = sizeof a;
        if (!V.hevc_info(&o, &a) && a.valid) { pts = (int64_t)a.pts; user = a.attached; }
    } else {
        VdVp9Info a;
        memset(&a, 0, sizeof a);
        a.this_size = sizeof a;
        if (!V.vp9_info(&o, &a) && a.valid) { pts = (int64_t)a.pts; user = a.attached; }
    }
    if ((uint64_t)pts == kTsInvalid) pts = INT64_MIN;
    __atomic_store_n(&v->fb_busy[fb], 1, __ATOMIC_RELEASE);
    v->ready[v->n_ready++] = Pic{fb, pts, user, o.width, o.height, o.pitch};
}

static int vid_send(Stream *s, const CioMediaPacket *p) {
    Vid *v = vid(s);
    if (p->flags & CIO_PKT_EOS) { v->eos = 1; return CIO_MEDIA_OK; }
    int fb = free_fb(v);
    if (fb < 0 || v->n_ready == kReady) return CIO_MEDIA_AGAIN;
    VdInput in = {sizeof in, (void *)p->data, p->size, p->pts == INT64_MIN ? kTsInvalid : (uint64_t)p->pts,
                  p->dts == INT64_MIN ? kTsInvalid : (uint64_t)p->dts, p->user};
    VdFrame f = {sizeof f, v->fb[fb], v->fb_size, false};
    VdOutput o;
    memset(&o, 0, sizeof o);
    o.this_size = sizeof o;
    int32_t r = V.decode(v->dec, &in, &f, &o);
    if (r == kErrNewSequence) {
        cio::log("media/ps5: new sequence: the decoder starts again");
        V.reset(v->dec);
        r = V.decode(v->dec, &in, &f, &o);
    }
    if (r) {
        static int told;
        if (told++ < 8) cio::log("media/ps5: sceVideodec2Decode: %#x", (unsigned)r);
        return CIO_MEDIA_ERR_DECODE;
    }
    take(s, v, fb, o);
    return CIO_MEDIA_OK;
}

static int vid_receive(Stream *s, CioMediaFrame *out) {
    Vid *v = vid(s);
    if (!v->n_ready && v->eos && !v->drained) {
        int fb = free_fb(v);
        if (fb < 0) return CIO_MEDIA_AGAIN;   // the caller holds every buffer
        VdFrame f = {sizeof f, v->fb[fb], v->fb_size, false};
        VdOutput o;
        memset(&o, 0, sizeof o);
        o.this_size = sizeof o;
        int32_t r = V.flush(v->dec, &f, &o);
        if (r || !o.valid) v->drained = 1;
        else take(s, v, fb, o);
    }
    if (!v->n_ready) return v->eos && v->drained ? CIO_MEDIA_EOF : CIO_MEDIA_AGAIN;
    Pic p = v->ready[0];
    memmove(v->ready, v->ready + 1, sizeof(Pic) * (size_t)--v->n_ready);
    uint8_t *base = v->fb[p.fb];
    out->backend = CIO_MB_PS5;
    out->pts = p.pts;
    out->duration = INT64_MIN;
    out->user = p.user;
    // the visible size: the stream's (the decoder reports the coded one), within the coded
    out->width = s->cfg.width > 0 && (uint32_t)s->cfg.width <= p.w ? s->cfg.width : (int)p.w;
    out->height = s->cfg.height > 0 && (uint32_t)s->cfg.height <= p.h ? s->cfg.height : (int)p.h;
    out->format = CIO_PIX_NV12;
    out->n_planes = 2;
    out->planes[0] = base;
    out->planes[1] = base + (size_t)p.pitch * p.h;
    out->strides[0] = out->strides[1] = (int32_t)p.pitch;
    out->matrix = 2;
    out->gpu = CIO_GPU_PS5;
    out->g.ps5.base = base;
    out->g.ps5.size = v->fb_size;
    out->g.ps5.pitch = p.pitch;
    out->priv_ = (void *)(uintptr_t)(p.fb + 1);
    return CIO_MEDIA_OK;
}

static int vid_map(Stream *, CioMediaFrame *) { return CIO_MEDIA_OK; }   // the planes are the frame

static void vid_release(Stream *s, CioMediaFrame *f) {
    Vid *v = vid(s);
    int fb = (int)(uintptr_t)f->priv_ - 1;
    if (fb >= 0 && fb < kBuffers) __atomic_store_n(&v->fb_busy[fb], 0, __ATOMIC_RELEASE);
}

static int vid_flush(Stream *s) {
    Vid *v = vid(s);
    V.reset(v->dec);
    for (int i = 0; i < v->n_ready; i++) __atomic_store_n(&v->fb_busy[v->ready[i].fb], 0, __ATOMIC_RELEASE);
    v->n_ready = 0;
    v->eos = v->drained = 0;
    return CIO_MEDIA_OK;
}

// ---- libSceAudiodec, MPEG-4 AAC (declarations from the interface's facts)
struct AdAu { uint32_t size; void *addr; uint32_t bytes; };
struct AdPcm { uint32_t size; void *addr; uint32_t bytes; };
struct AdCtrl { void *param; void *info; AdAu *au; AdPcm *pcm; };
struct AdAacParam {   // the "Ex2" form: nondelay output and a channel order
    uint32_t size; int32_t word; uint32_t config, freq_index, max_channels, heaac, nondelay, order;
};
struct AdAacInfo { uint32_t size, rate, channels, heaac; int32_t result; };

struct {
    int state;
    int32_t (*init)(uint32_t);
    int32_t (*create)(AdCtrl *, uint32_t);
    int32_t (*destroy)(int32_t);
    int32_t (*decode)(int32_t, AdCtrl *);
    int32_t (*clear)(int32_t);
} A;

static bool audiodec_ready() {
    cio::Lock l(&g_vmu);
    if (A.state) return A.state > 0;
    A.state = -1;
    int h = module_open(0x88, "/system/common/lib/libSceAudiodec.sprx");
    if (h < 0) return false;
    if (!sym(h, "sceAudiodecInitLibrary", &A.init) || !sym(h, "sceAudiodecCreateDecoder", &A.create) ||
        !sym(h, "sceAudiodecDeleteDecoder", &A.destroy) || !sym(h, "sceAudiodecDecode", &A.decode) ||
        !sym(h, "sceAudiodecClearContext", &A.clear))
        return false;
    int32_t r = A.init(3);   // MPEG-4 AAC
    if (r) { cio::log("media/ps5: sceAudiodecInitLibrary(aac): %#x", (unsigned)r); return false; }
    A.state = 1;
    return true;
}

enum { kAudReady = 8, kPcmMax = 2048 * 8 * 4 };   // a frame: at most 2048 samples (HE-AAC), 8 channels, float
struct AudFrame { int slot; int64_t pts; uint64_t user; int samples, channels, rate; };
struct Aud {
    int32_t handle;
    AdAacParam param;
    AdAacInfo info;
    AdAu au;
    AdPcm pcm;
    AdCtrl ctrl;
    int rate, channels, eos;
    AudFrame ready[kAudReady];
    int n_ready;
};

static void aud_close(Stream *s) {
    Aud *a = (Aud *)s->impl;
    if (!a) return;
    if (a->handle >= 0) A.destroy(a->handle);
    for (int i = 0; i < a->n_ready; i++) conv_give(s, a->ready[i].slot);
    free(a);
    s->impl = nullptr;
}

static int aud_open(Stream *s) {
    if (s->cfg.codec != CIO_CODEC_AAC || !audiodec_ready()) return CIO_MEDIA_ERR_NO_BACKEND;
    int rate = s->cfg.sample_rate, ch = s->cfg.channels, ot = 2;
    int raw = s->extra.n >= 2 && aac_parse_asc(s->extra.p, s->extra.n, &rate, &ch, &ot);
    static const int rates[12] = {96000, 88200, 64000, 48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000};
    int fi = -1;
    for (int i = 0; i < 12; i++)
        if (rates[i] == rate) fi = i;
    if (raw && (fi < 0 || ch < 1 || ch > 8)) return CIO_MEDIA_ERR_NO_BACKEND;
    Aud *a = (Aud *)calloc(1, sizeof(Aud));
    if (!a) return CIO_MEDIA_ERR_NOMEM;
    s->impl = a;
    a->handle = -1;
    a->rate = rate;
    a->channels = ch;
    a->param = AdAacParam{sizeof(AdAacParam), s->cfg.sample_format == CIO_SAMPLE_F32 ? 2 : 1, raw ? 2u : 1u,
                          (uint32_t)(fi < 0 ? 3 : fi), (uint32_t)(ch > 0 ? ch : 8), ot == 5 || ot == 29 ? 1u : 0u, 1, 2};
    a->info.size = sizeof a->info;
    a->au.size = sizeof a->au;
    a->pcm.size = sizeof a->pcm;
    a->ctrl = AdCtrl{&a->param, &a->info, &a->au, &a->pcm};
    int32_t h = A.create(&a->ctrl, 3);
    if (h < 0) { cio::log("media/ps5: sceAudiodecCreateDecoder(aac): %#x", (unsigned)h); aud_close(s); return CIO_MEDIA_ERR_NO_BACKEND; }
    a->handle = h;
    return CIO_MEDIA_OK;
}

static int aud_send(Stream *s, const CioMediaPacket *p) {
    Aud *a = (Aud *)s->impl;
    if (p->flags & CIO_PKT_EOS) { a->eos = 1; return CIO_MEDIA_OK; }
    if (a->n_ready == kAudReady) return CIO_MEDIA_AGAIN;
    int slot = conv_take(s, kPcmMax);
    if (slot < 0) return CIO_MEDIA_AGAIN;
    a->au.addr = (void *)p->data;
    a->au.bytes = (uint32_t)p->size;
    a->pcm.addr = s->conv[slot];
    a->pcm.bytes = kPcmMax;
    int32_t r = A.decode(a->handle, &a->ctrl);
    if (r < 0) {
        conv_give(s, slot);
        static int told;
        if (told++ < 8) cio::log("media/ps5: sceAudiodecDecode: %#x (decoder result %#x)", (unsigned)r, (unsigned)a->info.result);
        return CIO_MEDIA_ERR_DECODE;
    }
    int ch = a->info.channels ? (int)a->info.channels : a->channels;
    int rate = a->info.rate ? (int)a->info.rate : a->rate;
    int bytes_per = s->cfg.sample_format == CIO_SAMPLE_F32 ? 4 : 2;
    int samples = ch > 0 ? (int)(a->pcm.bytes / (uint32_t)(ch * bytes_per)) : 0;
    if (!samples) { conv_give(s, slot); return CIO_MEDIA_OK; }
    a->ready[a->n_ready++] = AudFrame{slot, p->pts, p->user, samples, ch, rate};
    return CIO_MEDIA_OK;
}

static int aud_receive(Stream *s, CioMediaFrame *out) {
    Aud *a = (Aud *)s->impl;
    if (!a->n_ready) return a->eos ? CIO_MEDIA_EOF : CIO_MEDIA_AGAIN;
    AudFrame f = a->ready[0];
    memmove(a->ready, a->ready + 1, sizeof(AudFrame) * (size_t)--a->n_ready);
    out->is_audio = 1;
    out->backend = CIO_MB_PS5;
    out->pts = f.pts;
    out->duration = INT64_MIN;
    out->user = f.user;
    out->sample_rate = f.rate;
    out->channels = f.channels;
    out->samples = f.samples;
    out->sample_format = s->cfg.sample_format;
    out->pcm = s->conv[f.slot];
    out->priv_ = (void *)(uintptr_t)(f.slot + 1);
    return CIO_MEDIA_OK;
}

static void aud_release(Stream *s, CioMediaFrame *f) {
    int slot = (int)(uintptr_t)f->priv_ - 1;
    if (slot >= 0) conv_give(s, slot);
}

static int aud_flush(Stream *s) {
    Aud *a = (Aud *)s->impl;
    A.clear(a->handle);
    for (int i = 0; i < a->n_ready; i++) conv_give(s, a->ready[i].slot);
    a->n_ready = 0;
    a->eos = 0;
    return CIO_MEDIA_OK;
}

// One back end id (CIO_MB_PS5) for both: the stream's codec picks
static int ps5_open(Stream *s) { return s->cfg.codec == CIO_CODEC_AAC ? aud_open(s) : vid_open(s); }
static bool is_aud(Stream *s) { return s->cfg.codec == CIO_CODEC_AAC; }
static int ps5_send(Stream *s, const CioMediaPacket *p) { return is_aud(s) ? aud_send(s, p) : vid_send(s, p); }
static int ps5_receive(Stream *s, CioMediaFrame *f) { return is_aud(s) ? aud_receive(s, f) : vid_receive(s, f); }
static void ps5_release(Stream *s, CioMediaFrame *f) { if (is_aud(s)) aud_release(s, f); else vid_release(s, f); }
static int ps5_flush(Stream *s) { return is_aud(s) ? aud_flush(s) : vid_flush(s); }
static void ps5_close(Stream *s) { if (is_aud(s)) aud_close(s); else vid_close(s); }

const Backend kPs5 = {CIO_MB_PS5,
                      (CIO_MEDIA_H264 ? 1u << CIO_CODEC_H264 : 0) | (CIO_MEDIA_HEVC ? 1u << CIO_CODEC_HEVC : 0) |
                          (CIO_MEDIA_VP9 ? 1u << CIO_CODEC_VP9 : 0) | (CIO_MEDIA_AAC ? 1u << CIO_CODEC_AAC : 0),
                      ps5_open, ps5_send, ps5_receive, vid_map, ps5_release, ps5_flush, ps5_close, nullptr, nullptr};

}  // namespace

const Backend *cio::media::platform_backend(CioMediaBackend id) { return id == CIO_MB_PS5 ? &kPs5 : nullptr; }
