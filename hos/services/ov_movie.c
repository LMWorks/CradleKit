// SPDX-License-Identifier: GPL-3.0-or-later
// The SDK's movie library (subsdk0, NintendoSDK_movie): movie::Decoder wraps Android's MediaCodec over NVIDIA's
// hardware decoder, which needs nvdrv. The host takes the decoder over and decodes with CradleKit io/media
// (cio_media): H.264 to NV12 in the client's buffers (CPU output mode, Unity's), AAC to interleaved PCM16.
// The protocol (events, input-index bookkeeping, output slots, end of stream, flush) is ported from nxnative
// dm/host/hle_movie.c (MIT, Copyright (c) 2026 seedds; see NOTICE.md), which played Raging Loop's opening movie:
//   - the client registers 4 nn::os events {input available, output ready, format changed, error} (read at signal
//     time: the SDK keeps only the pointer to the client's struct);
//   - input: AcquireInputBufferIndex (none: 0x1011), GetInputBuffer hands the index's buffer to the client's
//     movie::Buffer, SendInputBufferForDecode(index, offset, size, time us, flags) queues the packet;
//   - output: AcquireOutputBufferIndex (none: 0x100e), GetOutputBuffer copies one frame into the client's buffer,
//     ReleaseOutputBufferIndex gives the slot back.
// Packets queue in arrival order; while an output slot is free the decoder hands a frame into it or takes the head
// packet, whose input index then returns (as MediaCodec: input is consumed only while output can be produced). The
// end-of-stream packet's output carries no picture and the flag. Decoding runs on one host thread per decoder (never
// on a guest stack); the guest thread that sends or releases waits for it with its virtual core given up, then
// signals the events itself (SignalEvent is guest code).
//
// The Decoder object is {vtable, impl} (7.3.2's subsdk0); every method is in its vtable through ABS64 relocations of
// the exported names, so HOST_OVERRIDE takes each one over, and impl holds the host's decoder. A decoder the host
// cannot make (a codec this build has not, an output format other than NV12 / PCM16) keeps impl NULL and every method
// answers with the SDK's own "no implementation" status, as before (the game then skips the movie).
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "cfg.h"
#include "cradlegfx/core.h"
#include "cradleio/cio_media.h"
#include "host.h"
#include "ov.h"
#include "platform.h"

enum { MV_TYPE_AVC = 1, MV_TYPE_AAC = 4, MV_FMT_PCM16 = 1, MV_FMT_NV12 = 4 };
enum { MV_NIN = 4, MV_NOUT_VIDEO = 16, MV_NOUT_AAC = 32, MV_NOUT_MAX = 32 };
enum { MV_EOS = 4 };   // MediaCodec BUFFER_FLAG_END_OF_STREAM
// SDK statuses
enum { ST_NO_IMPL = 0x1000, ST_BAD = 0x100b, ST_NO_OUTPUT = 0x100e, ST_NO_INPUT = 0x1011, ST_START = 0x2002,
       ST_STOP = 0x2003, ST_CONFIGURE = 0x100c };
#define MV_INCAP_VIDEO (2u << 20)    // per input buffer: Raging Loop's 1080p H.264 packets are far smaller
#define MV_INCAP_AUDIO (64u << 10)
#define MV_STALE_NS 250000000ull     // an input the client held across a flush stays withheld this long

typedef struct {
    int used, pic, cli;    // used: holds an output (queued or the client's); pic: buf holds a frame; cli: acquired
    int64_t pts;
    uint32_t flags;
    uint8_t *buf;
    size_t cap, bytes;
} Slot;

typedef struct {
    int type, fmt, mode, nout, audio;
    PlatMutex mu;                  // the queues and slots
    PlatMutex dmu;                 // one pump (or flush / close) at a time
    uint64_t evc, ev[4];           // the client's DecoderEvents struct, and its entries at registration
    int w, h, fmt_sent, started, in_eos;
    uint8_t *in[MV_NIN];           // input buffers, in the kernel region (guest memory)
    uint32_t incap;
    int infree[MV_NIN], ninfree, inown[MV_NIN];
    uint64_t instale[MV_NIN];
    Slot out[MV_NOUT_MAX];
    int outq[MV_NOUT_MAX], noutq;
    struct { int in, off, size; int64_t pts; uint32_t flags; } pend[MV_NIN];
    int npend;
    // codec configuration from Configure: csd-0 / csd-1 (H.264 SPS / PPS in Annex B, AAC AudioSpecificConfig), avcc
    uint8_t *csd[2], *avcc;
    size_t csd_n[2], avcc_n;
    int ch, rate;
    // the decode thread and what it owns
    PlatThread *thr;
    PlatMutex jm;
    PlatCond jc;
    void (*job)(void *d);
    int quit;
    CioMediaStream *s;
    int open_failed, eos_sent, drained;
    int64_t eos_pts;
    int matrix, full_range;
    CioMediaBackend backend;
    int sig_in, sig_out;           // events the last pump found due (read by the guest thread holding dmu)
    // statistics
    uint64_t n_in, n_out, n_dec, dec_ns, dec_max, pcm_peak_frames;
    int red;
} Dec;

static struct {
    uint64_t signal, set_data, set_range, data, cap, set_i32, set_rect, find_i32, find_buf, size, del;
    uint64_t vtable;
} G;

static uint64_t sym(const char *n) {
    uint64_t a = ldr_symbol(n);
    if (!a) rt_fatal("movie: the SDK symbol %s is not loaded", n);
    return a;
}

static void syms_once(void *arg) {
    (void)arg;
    G.vtable = sym("_ZTVN5movie7DecoderE") + 16;
    G.signal = sym("_ZN2nn2os11SignalEventEPNS0_9EventTypeE");
    G.set_data = sym("_ZN5movie6Buffer18SetDataAndCapacityEPvm");
    G.set_range = sym("_ZN5movie6Buffer8SetRangeEii");
    G.data = sym("_ZNK5movie6Buffer4DataEv");
    G.cap = sym("_ZNK5movie6Buffer8CapacityEv");
    G.size = sym("_ZNK5movie6Buffer4SizeEv");
    G.set_i32 = sym("_ZN5movie9MediaData8SetInt32EPKci");
    G.set_rect = sym("_ZN5movie9MediaData7SetRectEPKciiii");
    G.find_i32 = sym("_ZNK5movie9MediaData9FindInt32EPKcPi");
    G.find_buf = sym("_ZNK5movie9MediaData10FindBufferEPKcPPNS_6BufferE");
    G.del = ldr_symbol("_ZdlPv");
}
static void syms(void) {
    static PlatOnce once = PLAT_ONCE_INIT;
    plat_once(&once, syms_once, NULL);
}

#define MV_MAX_DECS 64
static Dec *g_decs[MV_MAX_DECS];
static PlatMutex g_decs_lock = PLAT_MUTEX_INIT;

static Dec *dec_of(Cpu *c) {
    uint64_t self = arg_x(c, 0);
    if (!self) return NULL;
    uint64_t id = LD64(self + 8);
    if (!id || id > MV_MAX_DECS) return NULL;
    plat_mutex_lock_shared(&g_decs_lock);
    Dec *d = g_decs[id - 1];
    plat_mutex_unlock_shared(&g_decs_lock);
    return d;
}

// The trace: the first 12 calls of each kind, then every 2^k-th (TRACE=codec: every one)
static unsigned long ncall[24];
#define MV_TRACE(slot, ...)                                                                                       \
    do {                                                                                                          \
        unsigned long n_ = __atomic_add_fetch(&ncall[slot], 1, __ATOMIC_RELAXED);                                 \
        if ((rt_trace & RT_TRACE_CODEC) || n_ <= 12 || !(n_ & (n_ - 1))) rt_log("movie: " __VA_ARGS__);          \
    } while (0)

// ---- locks a guest thread takes: the virtual core is given up while it waits
static void lock_guest(PlatMutex *m) {
    if (plat_mutex_trylock(m)) return;
    int away = kern_core_away();
    plat_mutex_lock(m);
    kern_core_back(&away);
}

// ---- guest calls (on the calling guest thread)
// Six arguments, each as uint64_t (rt_call reads them so); the callee ignores the ones past its own
static uint64_t gcall6(Cpu *c, uint64_t fn, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3, uint64_t a4,
                       uint64_t a5) {
    return rt_call(c, fn, 6, a0, a1, a2, a3, a4, a5);
}
#define GCALL(c, fn, ...) gcall6(c, fn, __VA_ARGS__)
static void md_set_i32(Cpu *c, uint64_t md, const char *k, int v) {
    GCALL(c, G.set_i32, md, (uint64_t)(uintptr_t)k, (uint64_t)(uint32_t)v, 0, 0, 0);
}
static int md_find_i32(Cpu *c, uint64_t md, const char *k, int *v) {
    int32_t tmp = 0;
    int ok = (int)(GCALL(c, G.find_i32, md, (uint64_t)(uintptr_t)k, (uint64_t)(uintptr_t)&tmp, 0, 0, 0) & 0xff);
    if (ok) *v = tmp;
    return ok;
}
// A MediaData buffer's bytes, copied (NULL if the key is absent or empty)
static uint8_t *md_find_bytes(Cpu *c, uint64_t md, const char *k, size_t *n) {
    uint64_t buf = 0;
    *n = 0;
    if (!(GCALL(c, G.find_buf, md, (uint64_t)(uintptr_t)k, (uint64_t)(uintptr_t)&buf, 0, 0, 0) & 0xff) || !buf)
        return NULL;
    uint64_t p = GCALL(c, G.data, buf, 0, 0, 0, 0, 0), sz = GCALL(c, G.size, buf, 0, 0, 0, 0, 0) & 0xffffffffu;
    if (!p || !sz || sz > (1u << 20)) return NULL;
    uint8_t *out = malloc(sz);
    if (!out) return NULL;
    memcpy(out, (const void *)(uintptr_t)p, sz);
    *n = sz;
    return out;
}

// An EventType pointer that can be signalled: 8-byte aligned, inside the guest address space
static int ev_ok(uint64_t p) { return p >= 0x10000 && p < RT_ADDRESS_LIMIT && !(p & 7); }
static void signal_event(Cpu *c, Dec *d, int i) {   // 0 input, 1 output, 2 format, 3 error
    uint64_t p = d->evc ? LD64(d->evc + 8ull * i) : 0;
    if (!ev_ok(p)) p = d->ev[i];
    if (p) GCALL(c, G.signal, p, 0, 0, 0, 0, 0);
}

// ---- the decode thread
static void worker_main(void *arg) {
    Dec *d = arg;
    plat_mutex_lock(&d->jm);
    for (;;) {
        while (!d->job && !d->quit) plat_cond_wait(&d->jc, &d->jm);
        if (!d->job) break;
        void (*fn)(void *) = d->job;
        plat_mutex_unlock(&d->jm);
        fn(d);
        plat_mutex_lock(&d->jm);
        d->job = NULL;
        plat_cond_broadcast(&d->jc);
    }
    plat_mutex_unlock(&d->jm);
}
// Runs fn(d) on the decode thread and waits for it, with the virtual core given up (the caller holds dmu)
static void run_job(Dec *d, void (*fn)(void *)) {
    int away = kern_core_away();
    plat_mutex_lock(&d->jm);
    d->job = fn;
    plat_cond_broadcast(&d->jc);
    while (d->job) plat_cond_wait(&d->jc, &d->jm);
    plat_mutex_unlock(&d->jm);
    kern_core_back(&away);
}

static const char *backend_name(CioMediaBackend b) { return cio_media_backend_name(b); }

// ---- io/media on the renderer's device (once, on a decode thread, before the first stream): the graphics core's
// VkDevice with its video decode queue (gfx/core enables VK_KHR_video_decode_* when the GPU has them), so Vulkan Video
// decodes on the renderer's GPU and D3D11VA / Media Foundation open on its adapter. Without it a back end makes its own
// device on the system's first adapter: on rea-msi the Iris Xe, whose Vulkan driver crashed in a flush (igvk64.dll).
// The frames still come down to the CPU: the game takes NV12 into its own buffers. MOVIE_DEVICE=own leaves the
// choice to io/media; MOVIE_DECODER=software decodes every video codec in software (H.264 and AV1 with libavcodec /
// dav1d, VP9 with libvpx). Shared with nn::codec's video decoders (ov_codec_video.c): ov_media_configure.
CgCore *gfx_core_current(void);   // nvn/gfx_core.c

static CgCore *mv_core;
static PlatMutex mv_vk_lock = PLAT_MUTEX_INIT;   // the video queue (the core never uses it)
static void vk_lock(void *user, uint32_t family, uint32_t index) {
    (void)index;
    if (family == (uint32_t)(uintptr_t)user) cg_core_queue_lock(mv_core);
    else plat_mutex_lock(&mv_vk_lock);
}
static void vk_unlock(void *user, uint32_t family, uint32_t index) {
    (void)index;
    if (family == (uint32_t)(uintptr_t)user) cg_core_queue_unlock(mv_core);
    else plat_mutex_unlock(&mv_vk_lock);
}

static void media_configure_once(void *arg) {
    (void)arg;
    hos_io_hooks();
    static CioMediaConfig mc;
    static CioMediaCodecPolicy pol, sw[3];
    const char *how = cfg_get("MOVIE_DECODER");
    if (how && !strcmp(how, "software")) {
        sw[0].codec = CIO_CODEC_H264, sw[0].order[0] = CIO_MB_SOFTWARE, sw[0].n = 1;
        sw[1].codec = CIO_CODEC_AV1, sw[1].order[0] = CIO_MB_SOFTWARE, sw[1].n = 1;
        sw[2].codec = CIO_CODEC_VP9, sw[2].order[0] = CIO_MB_LIBVPX, sw[2].order[1] = CIO_MB_SOFTWARE, sw[2].n = 2;
        mc.policies = sw, mc.n_policies = 3;
        rt_log("movie: MOVIE_DECODER=software: video in software");
    }
    const char *dev = cfg_get("MOVIE_DEVICE");
    CgCoreVulkan v;
    memset(&v, 0, sizeof v);
    mv_core = gfx_core_current();
    if (dev && !strcmp(dev, "own")) {
        rt_log("movie: io/media chooses its own devices (MOVIE_DEVICE=own)");
    } else if (!mv_core || !cg_core_vulkan(mv_core, &v) || !v.device || v.video_family == UINT32_MAX) {
        rt_log("movie: the graphics core has no Vulkan device with a video decode queue: H.264 in software");
        pol.codec = CIO_CODEC_H264, pol.order[0] = CIO_MB_SOFTWARE, pol.n = 1;
        if (!mc.policies) mc.policies = &pol, mc.n_policies = 1;
    } else {
        static CioMediaVulkan mv;
        static const char *ext[16];
        static VkPhysicalDeviceVulkan13Features f13 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
        static VkPhysicalDeviceVulkan12Features f12 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &f13};
        static VkPhysicalDeviceVulkan11Features f11 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &f12};
        static VkPhysicalDeviceFeatures2 f2 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f11};
        PFN_vkGetInstanceProcAddr gipa = (PFN_vkGetInstanceProcAddr)v.get_instance_proc_addr;
        VkInstance inst = (VkInstance)v.instance;
        VkPhysicalDevice pd = (VkPhysicalDevice)v.physical_device;
        PFN_vkEnumerateDeviceExtensionProperties enum_ext =
            (PFN_vkEnumerateDeviceExtensionProperties)gipa(inst, "vkEnumerateDeviceExtensionProperties");
        PFN_vkGetPhysicalDeviceQueueFamilyProperties2 qprops =
            (PFN_vkGetPhysicalDeviceQueueFamilyProperties2)gipa(inst, "vkGetPhysicalDeviceQueueFamilyProperties2");
        // The decode extensions the core enabled: every one of these the device has (gfx/core vk_dev.cpp)
        uint32_t n = 0, ne = 0;
        enum_ext(pd, NULL, &n, NULL);
        VkExtensionProperties *have = calloc(n ? n : 1, sizeof *have);
        enum_ext(pd, NULL, &n, have);
        static const char *const want[] = {"VK_KHR_video_queue", "VK_KHR_video_decode_queue", "VK_KHR_video_decode_h264",
                                           "VK_KHR_video_decode_h265", "VK_KHR_video_decode_av1",
                                           "VK_KHR_video_decode_vp9", "VK_KHR_video_maintenance1", "VK_KHR_push_descriptor"};
        for (size_t w = 0; w < sizeof want / sizeof *want; w++)
            for (uint32_t i = 0; i < n; i++)
                if (!strcmp(have[i].extensionName, want[w])) {
                    ext[ne++] = want[w];
                    break;
                }
        free(have);
        // The features the core enabled that decoding uses
        f13.synchronization2 = VK_TRUE, f13.dynamicRendering = VK_TRUE, f13.maintenance4 = VK_TRUE;
        f12.timelineSemaphore = VK_TRUE, f12.shaderInt8 = VK_TRUE, f12.storageBuffer8BitAccess = VK_TRUE;
        f12.uniformAndStorageBuffer8BitAccess = VK_TRUE, f12.scalarBlockLayout = VK_TRUE, f12.shaderFloat16 = VK_TRUE;
        f12.uniformBufferStandardLayout = VK_TRUE;
        f11.storageBuffer16BitAccess = VK_TRUE, f11.uniformAndStorageBuffer16BitAccess = VK_TRUE;
        // The two families the core made queues of: graphics (shared, under the core's queue lock) and video decode
        uint32_t nq = 0;
        qprops(pd, &nq, NULL);
        VkQueueFamilyProperties2 *qp = calloc(nq ? nq : 1, sizeof *qp);
        VkQueueFamilyVideoPropertiesKHR *vp = calloc(nq ? nq : 1, sizeof *vp);
        for (uint32_t i = 0; i < nq; i++) {
            vp[i].sType = VK_STRUCTURE_TYPE_QUEUE_FAMILY_VIDEO_PROPERTIES_KHR;
            qp[i].sType = VK_STRUCTURE_TYPE_QUEUE_FAMILY_PROPERTIES_2, qp[i].pNext = &vp[i];
        }
        qprops(pd, &nq, qp);
        mv.get_instance_proc_addr = gipa, mv.instance = inst, mv.physical = pd, mv.device = (VkDevice)v.device;
        mv.device_extensions = ext, mv.n_device_extensions = ne;
        mv.features = &f2;
        uint32_t fam[2] = {v.graphics_family, v.video_family};
        for (int i = 0; i < 2; i++) {
            if (i && fam[1] == fam[0]) break;
            CioMediaVkQueue *q = &mv.queues[mv.n_queues++];
            q->family = fam[i], q->count = 1;
            q->flags = fam[i] < nq ? qp[fam[i]].queueFamilyProperties.queueFlags : 0;
            q->video_ops = fam[i] < nq ? vp[fam[i]].videoCodecOperations : 0;
        }
        free(qp);
        free(vp);
        mv.lock_queue = vk_lock, mv.unlock_queue = vk_unlock, mv.user = (void *)(uintptr_t)v.graphics_family;
        mc.vulkan = &mv;
        rt_log("movie: io/media decodes on the renderer's device (%s): graphics family %u, video family %u, %u "
               "extensions", cg_core_device_name(mv_core), v.graphics_family, v.video_family, ne);
    }
    int r = cio_media_configure(&mc);
    if (r) rt_log("movie: [RED] cio_media_configure: %s", cio_media_status_name(r));
}
void ov_media_configure(void) {
    static PlatOnce once = PLAT_ONCE_INIT;
    plat_once(&once, media_configure_once, NULL);
}

// On the decode thread: the stream, from Configure's data, at the first packet
static void stream_open(Dec *d) {
    if (d->s || d->open_failed) return;
    ov_media_configure();
    CioMediaStreamConfig cfg;
    memset(&cfg, 0, sizeof cfg);
    if (d->audio) {
        cfg.codec = CIO_CODEC_AAC;
        cfg.extradata = d->csd[0], cfg.extradata_size = d->csd_n[0];
        cfg.sample_rate = d->rate, cfg.channels = d->ch;
        cfg.sample_format = CIO_SAMPLE_S16;
    } else {
        cfg.codec = CIO_CODEC_H264;
        if (d->avcc) cfg.extradata = d->avcc, cfg.extradata_size = d->avcc_n;
        else cfg.csd[0] = d->csd[0], cfg.csd_size[0] = d->csd_n[0], cfg.csd[1] = d->csd[1], cfg.csd_size[1] = d->csd_n[1];
        cfg.width = d->w, cfg.height = d->h;
        cfg.output = CIO_MEDIA_OUT_CPU;
        cfg.pix_format = CIO_PIX_NV12;
        cfg.flags = CIO_MEDIA_REALTIME;
    }
    int r = cio_media_open(&cfg, &d->s);
    if (r) {
        d->open_failed = 1;
        d->s = NULL;
        rt_log("movie: [RED] cio_media_open (%s) failed: %s; the decoder's outputs carry no %s",
               d->audio ? "AAC" : "H.264", cio_media_status_name(r), d->audio ? "samples" : "pictures");
        return;
    }
    CioMediaStreamInfo in;
    cio_media_info(d->s, &in);
    d->backend = in.backend;
    if (d->audio)
        rt_log("movie: AAC stream open (%s): %d channels %d Hz, AudioSpecificConfig %zu bytes", backend_name(in.backend),
               d->ch, d->rate, d->csd_n[0]);
    else
        rt_log("movie: H.264 stream open (%s): %dx%d, NV12 CPU output, %s", backend_name(in.backend), d->w, d->h,
               d->avcc ? "avcC" : "csd-0 / csd-1");
}

static void slot_reserve(Slot *s, size_t need) {
    if (s->cap >= need) return;
    free(s->buf);
    s->buf = malloc(need);
    s->cap = s->buf ? need : 0;
    if (!s->buf) rt_fatal("movie: out of memory for a %zu-byte output", need);
}

// A frame into a slot: NV12 at stride = width, plane height = height (Unity's layout), cropped or padded with black
static void frame_to_slot(Dec *d, CioMediaFrame *f, Slot *s) {
    if (d->audio) {
        size_t n = (size_t)f->samples * (size_t)f->channels * 2;
        slot_reserve(s, n ? n : 1);
        if (n && f->pcm) memcpy(s->buf, f->pcm, n);
        s->bytes = n;
        int peak = 0;
        const int16_t *p = (const int16_t *)s->buf;
        for (size_t i = 0; i < n / 2; i++) {
            int v = p[i] < 0 ? -p[i] : p[i];
            if (v > peak) peak = v;
        }
        if (peak > 64) d->pcm_peak_frames++;
        if (f->channels > 0) d->ch = f->channels;
        if (f->sample_rate > 0) d->rate = f->sample_rate;
        unsigned long k = (unsigned long)d->n_dec;
        if (k < 4 || !(k & (k - 1)))
            rt_log("movie: AAC frame %lu: %d samples x %d channels at %d Hz, peak %d (%llu of the frames so far are "
                   "not silent)", k, f->samples, f->channels, f->sample_rate, peak,
                   (unsigned long long)d->pcm_peak_frames);
        return;
    }
    int w = d->w, h = d->h;
    size_t uw = (size_t)((w + 1) & ~1), uh = (size_t)((h + 1) / 2);
    size_t y_bytes = (size_t)w * h, need = y_bytes + uw * uh;
    slot_reserve(s, need);
    s->bytes = need;
    d->matrix = f->matrix, d->full_range = f->full_range;
    if (!f->planes[0]) {
        if (!d->red++) rt_log("movie: [RED] an H.264 frame without CPU planes: black frame");
        memset(s->buf, 16, y_bytes);
        memset(s->buf + y_bytes, 128, need - y_bytes);
        return;
    }
    int cw = f->width < w ? f->width : w, chh = f->height < h ? f->height : h;
    if (cw < w || chh < h) {
        memset(s->buf, 16, y_bytes);
        memset(s->buf + y_bytes, 128, need - y_bytes);
        if (!d->red++) rt_log("movie: [RED] frame %dx%d does not match the output %dx%d: cropped / padded", f->width,
                              f->height, w, h);
    }
    for (int y = 0; y < chh; y++) memcpy(s->buf + (size_t)y * w, f->planes[0] + (size_t)y * f->strides[0], (size_t)cw);
    uint8_t *uv = s->buf + y_bytes;
    size_t uv_cw = (size_t)((cw + 1) & ~1);
    if (uv_cw > uw) uv_cw = uw;
    if (f->format == CIO_PIX_NV12) {
        for (size_t y = 0; y < (size_t)((chh + 1) / 2) && y < uh; y++)
            memcpy(uv + y * uw, f->planes[1] + y * (size_t)f->strides[1], uv_cw);
    } else if (f->format == CIO_PIX_I420) {
        for (size_t y = 0; y < (size_t)((chh + 1) / 2) && y < uh; y++) {
            const uint8_t *u = f->planes[1] + y * (size_t)f->strides[1], *v = f->planes[2] + y * (size_t)f->strides[2];
            uint8_t *o = uv + y * uw;
            for (size_t x = 0; x < uv_cw / 2; x++) o[2 * x] = u[x], o[2 * x + 1] = v[x];
        }
    } else if (!d->red++) {
        rt_log("movie: [RED] frame format %d is not NV12 / I420", (int)f->format);
    }
}

// On the decode thread: while an output slot is free, hand the decoder's next frame into it or give it the head
// packet; counts the events due in sig_in / sig_out
static void pump_job(void *arg) {
    Dec *d = arg;
    int again_eos = 0, bad_eos = 0;
    for (;;) {
        plat_mutex_lock(&d->mu);
        int k = -1;
        for (int i = 0; i < d->nout && k < 0; i++)
            if (!d->out[i].used) k = i;
        int pending = d->npend;
        plat_mutex_unlock(&d->mu);
        if (k < 0) break;
        Slot *s = &d->out[k];
        // 1. a frame the decoder has, or the end-of-stream output once every frame is out
        if (d->s) {
            CioMediaFrame f;
            uint64_t t0 = plat_now_ns();
            int r = cio_media_receive(d->s, &f);
            if (r == CIO_MEDIA_OK) {
                bad_eos = 0;
                uint64_t dt = plat_now_ns() - t0;
                d->dec_ns += dt;
                if (dt > d->dec_max) d->dec_max = dt;
                frame_to_slot(d, &f, s);
                d->n_dec++;
                int64_t pts = f.pts != INT64_MIN ? f.pts : (int64_t)f.user;
                if (!d->audio && d->backend != f.backend) {
                    rt_log("movie: H.264 frames now come from %s", backend_name(f.backend));
                    d->backend = f.backend;
                }
                cio_media_release(d->s, &f);
                plat_mutex_lock(&d->mu);
                s->used = 1, s->pic = 1, s->cli = 0, s->pts = pts, s->flags = 0;
                d->outq[d->noutq++] = k;
                plat_mutex_unlock(&d->mu);
                d->sig_out++;
                continue;
            }
            if (r == CIO_MEDIA_EOF && d->eos_sent && !d->drained) goto eos_out;
            if (r == CIO_MEDIA_AGAIN && d->eos_sent && !d->drained && again_eos++ < 250) {
                plat_sleep_ms(2);   // a back end still finishing after the end of stream
                continue;
            }
            if (r < 0 && !d->red++) rt_log("movie: [RED] cio_media_receive: %s", cio_media_status_name(r));
            if (r < 0 && d->eos_sent && !d->drained) {
                // broken data at the end of the stream: on to the frames behind it, and the end-of-stream output comes
                // even from a decoder that only fails, or a player waiting for it with no output held would hang
                if (bad_eos++ < 64) continue;
                goto eos_out;
            }
        } else if (d->eos_sent && !d->drained) {
            goto eos_out;
        }
        if (!pending) break;
        {
            // 2. the head packet into the decoder; its input index comes back
            plat_mutex_lock(&d->mu);
            __typeof__(d->pend[0]) pk = d->pend[0];
            plat_mutex_unlock(&d->mu);
            int eos = (pk.flags & MV_EOS) != 0;
            if (eos && (pk.pts < 0 || (uint32_t)pk.size >= d->incap)) pk.size = 0;   // nxnative: no data
            stream_open(d);
            if (d->s && pk.size > 0) {
                CioMediaPacket p = {d->in[pk.in] + pk.off, (size_t)pk.size, pk.pts, INT64_MIN, 0, (uint64_t)pk.pts};
                uint64_t t0 = plat_now_ns();
                int r = cio_media_send(d->s, &p);
                uint64_t dt = plat_now_ns() - t0;
                d->dec_ns += dt;
                if (dt > d->dec_max) d->dec_max = dt;
                if (r == CIO_MEDIA_AGAIN) break;   // frames to take first, and no slot was free for them
                if (r < 0 && !d->red++)
                    rt_log("movie: [RED] cio_media_send (%d bytes at %lld us): %s, packet dropped", pk.size,
                           (long long)pk.pts, cio_media_status_name(r));
            }
            if (eos) {
                if (d->s) {
                    CioMediaPacket p = {NULL, 0, pk.pts, INT64_MIN, CIO_PKT_EOS, (uint64_t)pk.pts};
                    cio_media_send(d->s, &p);
                }
                d->eos_sent = 1, d->eos_pts = pk.pts;
            }
            plat_mutex_lock(&d->mu);
            memmove(d->pend, d->pend + 1, (size_t)--d->npend * sizeof d->pend[0]);
            d->infree[d->ninfree++] = pk.in;
            int ineos = d->in_eos;
            plat_mutex_unlock(&d->mu);
            if (!ineos) d->sig_in++;   // no input is announced after an end-of-stream packet
            continue;
        }
    eos_out:
        plat_mutex_lock(&d->mu);
        s->used = 1, s->pic = 0, s->cli = 0, s->pts = d->eos_pts, s->flags = MV_EOS, s->bytes = 0;
        d->outq[d->noutq++] = k;
        plat_mutex_unlock(&d->mu);
        d->drained = 1;
        d->sig_out++;
        rt_log("movie: %s decoder %p: end of stream (%llu packets in, %llu frames decoded)", d->audio ? "AAC" : "H.264",
               (void *)d, (unsigned long long)d->n_in, (unsigned long long)d->n_dec);
    }
}

static void flush_job(void *arg) {
    Dec *d = arg;
    if (d->s) cio_media_flush(d->s);
}
static void close_job(void *arg) {
    Dec *d = arg;
    if (d->s) cio_media_close(d->s);
    d->s = NULL;
    d->open_failed = 0;
}

// Pump on the decode thread and signal what it found, from the calling guest thread
static void pump(Cpu *c, Dec *d) {
    lock_guest(&d->dmu);
    d->sig_in = d->sig_out = 0;
    run_job(d, pump_job);
    int si = d->sig_in, so = d->sig_out;
    plat_mutex_unlock(&d->dmu);
    if (si) signal_event(c, d, 0);
    if (so) signal_event(c, d, 1);
}

// Queues and slots back to empty (Flush, Stop, Reset); close: the stream too (made again at the next packet)
static void reset(Dec *d, int close) {
    lock_guest(&d->dmu);
    run_job(d, close ? close_job : flush_job);
    plat_mutex_lock(&d->mu);
    uint64_t now = plat_now_ns();
    for (int i = 0; i < MV_NIN; i++) {
        d->infree[i] = i;
        d->instale[i] = d->inown[i] ? now : 0;
        d->inown[i] = 0;
    }
    d->ninfree = MV_NIN, d->noutq = 0, d->npend = 0, d->in_eos = 0;
    d->eos_sent = 0, d->drained = 0;
    // a flush keeps each slot's last picture (a client may read an output it acquired before the flush)
    for (int i = 0; i < MV_NOUT_MAX; i++) {
        d->out[i].used = d->out[i].cli = 0;
        if (close) d->out[i].pic = 0;
    }
    plat_mutex_unlock(&d->mu);
    plat_mutex_unlock(&d->dmu);
}

// ---- construction and destruction
// movie::Decoder::Decoder(DecoderType, DecoderOutputFormat, DecoderMode, int priority)
static void decoder_make(uint64_t self, int type, int fmt, int mode) {
    syms();
    ST64(self, G.vtable);
    ST64(self + 8, 0);
    int audio = type == MV_TYPE_AAC && fmt == MV_FMT_PCM16;
    int video = type == MV_TYPE_AVC && fmt == MV_FMT_NV12;
    uint32_t built = cio_media_codecs_built();
    int have = audio ? (built >> CIO_CODEC_AAC & 1) : video ? (built >> CIO_CODEC_H264 & 1) : 0;
    if (!have) {
        rt_log("movie: [RED] decoder type %d output %d mode %d: no host decoder for it in this build; every method "
               "answers \"not available\" and the game skips the movie", type, fmt, mode);
        return;
    }
    Dec *d = calloc(1, sizeof *d);
    if (!d) rt_fatal("movie: out of memory");
    d->type = type, d->fmt = fmt, d->mode = mode, d->audio = audio;
    d->nout = audio ? MV_NOUT_AAC : MV_NOUT_VIDEO;
    d->incap = audio ? MV_INCAP_AUDIO : MV_INCAP_VIDEO;
    plat_mutex_init(&d->mu);
    plat_mutex_init(&d->dmu);
    plat_mutex_init(&d->jm);
    plat_cond_init(&d->jc);
    for (int i = 0; i < MV_NIN; i++) {
        d->in[i] = mem_kernel_alloc(d->incap, 64);
        d->infree[i] = i;
    }
    d->ninfree = MV_NIN;
    d->thr = plat_thread_new_ex(worker_main, d, audio ? "movie aac" : "movie h264", 1u << 20);
    if (!d->thr) rt_fatal("movie: cannot start a decode thread");
    uint64_t slot_id = 0;
    plat_mutex_lock(&g_decs_lock);
    for (int i = 0; i < MV_MAX_DECS; i++)
        if (!g_decs[i]) {
            g_decs[i] = d;
            slot_id = (uint64_t)(i + 1);
            break;
        }
    plat_mutex_unlock(&g_decs_lock);
    if (!slot_id) rt_fatal("movie: decoder handle table full (%d)", MV_MAX_DECS);
    ST64(self + 8, slot_id);
    rt_log("movie: decoder %#llx: %s on the host (io/media), output %d mode %d", (unsigned long long)self,
           audio ? "AAC to PCM16" : "H.264 to NV12", fmt, mode);
}
static void ov_decoder_ctor(Cpu *c) {
    decoder_make(arg_x(c, 0), (int)arg_x(c, 1), (int)arg_x(c, 2), (int)arg_x(c, 3));
}
// SDK 3 (no mode, no priority): format 3 is NV12 there, 2 ABGR (nxnative h_movie_Decoder3); not seen in this game
static void ov_decoder_ctor3(Cpu *c) {
    int fmt = (int)arg_x(c, 2);
    decoder_make(arg_x(c, 0), (int)arg_x(c, 1), fmt == 3 ? MV_FMT_NV12 : fmt, 1);
}

static void decoder_free(Cpu *c) {
    uint64_t self = arg_x(c, 0);
    if (!self) return;
    uint64_t id = LD64(self + 8);
    if (!id || id > MV_MAX_DECS) return;
    plat_mutex_lock(&g_decs_lock);
    Dec *d = g_decs[id - 1];
    g_decs[id - 1] = NULL;
    plat_mutex_unlock(&g_decs_lock);
    if (!d) return;
    ST64(self + 8, 0);
    rt_log("movie: %s decoder %p destroyed: %llu packets in, %llu frames out, %llu decoded; %.2f ms per frame in the "
           "decoder on average, longest %.2f ms", d->audio ? "AAC" : "H.264", (void *)d, (unsigned long long)d->n_in,
           (unsigned long long)d->n_out, (unsigned long long)d->n_dec,
           d->n_dec ? (double)d->dec_ns / 1e6 / (double)d->n_dec : 0.0, (double)d->dec_max / 1e6);
    if (d->audio)
        rt_log("movie: AAC decoder %p: %llu of %llu frames had sound (peak above 64)", (void *)d,
               (unsigned long long)d->pcm_peak_frames, (unsigned long long)d->n_dec);
    lock_guest(&d->dmu);
    run_job(d, close_job);
    plat_mutex_lock(&d->jm);
    d->quit = 1;
    plat_cond_broadcast(&d->jc);
    plat_mutex_unlock(&d->jm);
    plat_mutex_unlock(&d->dmu);
    int away = kern_core_away();
    plat_thread_join(d->thr);
    kern_core_back(&away);
    for (int i = 0; i < MV_NIN; i++) mem_kernel_free(d->in[i], d->incap);
    for (int i = 0; i < MV_NOUT_MAX; i++) free(d->out[i].buf);
    free(d->csd[0]), free(d->csd[1]), free(d->avcc);
    free(d);
}
static void ov_decoder_dtor(Cpu *c) { decoder_free(c); }
// deleting destructor: the object itself goes back through the game's operator delete
static void ov_decoder_dtor_delete(Cpu *c) {
    uint64_t self = arg_x(c, 0);
    decoder_free(c);
    syms();
    if (G.del) rt_call(c, G.del, 1, self);
    else rt_log("movie: [RED] no operator delete in the game; the decoder object is not freed");
}

// ---- configuration
static void ov_configure(Cpu *c) {
    Dec *d = dec_of(c);
    uint64_t md = arg_x(c, 1);
    if (!d) {
        ret_x(c, ST_CONFIGURE);
        return;
    }
    if (md) {
        for (int k = 0; k < 2; k++) {
            size_t n;
            uint8_t *b = md_find_bytes(c, md, k ? "csd-1" : "csd-0", &n);
            if (b) free(d->csd[k]), d->csd[k] = b, d->csd_n[k] = n;
        }
        if (!d->audio) {
            size_t n;
            uint8_t *b = md_find_bytes(c, md, "avcc", &n);
            if (b) free(d->avcc), d->avcc = b, d->avcc_n = n;
        }
    }
    int w = 0, h = 0, ch = 0, rate = 0;
    if (md) {
        if (d->audio) {
            md_find_i32(c, md, "channel-count", &ch);
            md_find_i32(c, md, "sample-rate", &rate);
        } else {
            md_find_i32(c, md, "width", &w);
            md_find_i32(c, md, "height", &h);
        }
    }
    plat_mutex_lock(&d->mu);
    if (ch > 0) d->ch = ch;
    if (rate > 0) d->rate = rate;
    if (w > 0 && h > 0 && !d->fmt_sent) d->w = w, d->h = h;
    plat_mutex_unlock(&d->mu);
    if (d->audio) MV_TRACE(0, "Configure (AAC): %d channels %d Hz, csd-0 %zu bytes", ch, rate, d->csd_n[0]);
    else MV_TRACE(0, "Configure (H.264): %dx%d, csd-0 %zu csd-1 %zu avcc %zu bytes", w, h, d->csd_n[0], d->csd_n[1],
                  d->avcc_n);
    ret_x(c, 0);
}

static void ov_register_events(Cpu *c) {
    Dec *d = dec_of(c);
    uint64_t ev = arg_x(c, 1);
    if (!d) {
        ret_x(c, ST_NO_IMPL);
        return;
    }
    for (int i = 0; i < 4; i++) {
        uint64_t p = ev ? LD64(ev + 8ull * i) : 0;
        d->ev[i] = ev_ok(p) ? p : 0;
    }
    d->evc = ev;
    MV_TRACE(1, "RegisterClientEvents %#llx", (unsigned long long)ev);
    ret_x(c, 0);
}

static void ov_start(Cpu *c) {
    Dec *d = dec_of(c);
    if (!d) {
        ret_x(c, ST_START);
        return;
    }
    plat_mutex_lock(&d->mu);
    d->started = 1;
    plat_mutex_unlock(&d->mu);
    MV_TRACE(2, "Start (%s)", d->audio ? "AAC" : "H.264");
    signal_event(c, d, 0);   // every input is free
    ret_x(c, 0);
}

static void ov_stop(Cpu *c) {
    Dec *d = dec_of(c);
    if (!d) {
        ret_x(c, ST_STOP);
        return;
    }
    MV_TRACE(3, "Stop (%s)", d->audio ? "AAC" : "H.264");
    plat_mutex_lock(&d->mu);
    d->started = 0;
    plat_mutex_unlock(&d->mu);
    reset(d, 1);
    ret_x(c, 0);
}

static void ov_reset(Cpu *c) {
    Dec *d = dec_of(c);
    if (!d) {
        ret_x(c, ST_NO_IMPL);
        return;
    }
    MV_TRACE(4, "Reset");
    reset(d, 1);
    d->fmt_sent = 0;
    ret_x(c, 0);
}

// No "input available" after a flush: as MediaCodec, nothing is announced until the next Start
static void ov_flush(Cpu *c) {
    Dec *d = dec_of(c);
    if (!d) {
        ret_x(c, ST_NO_IMPL);
        return;
    }
    MV_TRACE(5, "Flush (%s)", d->audio ? "AAC" : "H.264");
    reset(d, 0);
    ret_x(c, 0);
}

// ---- input
static void ov_acquire_input(Cpu *c) {
    Dec *d = dec_of(c);
    int32_t *idx = arg_p(c, 1), *left = arg_p(c, 2);
    if (!d) {
        ret_x(c, ST_NO_IMPL);
        return;
    }
    if (!idx || !left) {
        ret_x(c, ST_BAD);
        return;
    }
    plat_mutex_lock(&d->mu);
    int r = ST_NO_INPUT;
    *idx = -1, *left = 0;
    uint64_t now = plat_now_ns();
    int k = -1;
    for (int j = 0; j < d->ninfree && k < 0; j++) {
        int x = d->infree[j];
        if (!d->instale[x] || now - d->instale[x] >= MV_STALE_NS) k = j;
    }
    if (k >= 0 && d->started && !d->in_eos) {
        int i = d->infree[k];
        memmove(d->infree + k, d->infree + k + 1, (size_t)(--d->ninfree - k) * sizeof d->infree[0]);
        d->inown[i] = 1, d->instale[i] = 0;
        *idx = i, *left = d->ninfree;
        r = 0;
    }
    plat_mutex_unlock(&d->mu);
    if (!r) MV_TRACE(6, "AcquireInputBufferIndex (%s) -> %d, %d left", d->audio ? "AAC" : "H.264", *idx, *left);
    hos_mark_output(idx, sizeof *idx);
    hos_mark_output(left, sizeof *left);
    ret_x(c, (uint64_t)r);
}

static void ov_get_input(Cpu *c) {
    Dec *d = dec_of(c);
    int i = (int)arg_x(c, 1);
    uint64_t buf = arg_x(c, 2);
    if (!d) {
        ret_x(c, ST_NO_IMPL);
        return;
    }
    if (!buf || i < 0 || i >= MV_NIN) {
        ret_x(c, ST_BAD);
        return;
    }
    GCALL(c, G.set_data, buf, (uint64_t)(uintptr_t)d->in[i], d->incap, 0, 0, 0);
    GCALL(c, G.set_range, buf, 0, d->incap, 0, 0, 0);
    ret_x(c, 0);
}

static void ov_send_input(Cpu *c) {
    Dec *d = dec_of(c);
    int i = (int)arg_x(c, 1), off = (int)arg_x(c, 2), size = (int)arg_x(c, 3);
    int64_t pts = (int64_t)arg_x(c, 4);
    uint32_t flags = (uint32_t)arg_x(c, 5);
    if (!d) {
        ret_x(c, ST_NO_IMPL);
        return;
    }
    if (i < 0 || i >= MV_NIN || off < 0 || size < 0 || (uint64_t)(uint32_t)off + (uint32_t)size > d->incap) {
        ret_x(c, ST_BAD);
        return;
    }
    plat_mutex_lock(&d->mu);
    for (int k = 0; k < d->npend; k++)
        if (d->pend[k].in == i) {
            plat_mutex_unlock(&d->mu);
            if (!d->red++) rt_log("movie: [RED] input index %d sent twice, the second packet is dropped", i);
            ret_x(c, ST_BAD);
            return;
        }
    // After an end-of-stream packet a client's held buffer only comes back (MediaCodec keeps the input port at EOS)
    if (d->in_eos) {
        int ok = d->inown[i] || d->instale[i];
        if (d->inown[i]) d->infree[d->ninfree++] = i;
        d->inown[i] = 0, d->instale[i] = 0;
        plat_mutex_unlock(&d->mu);
        ret_x(c, ok ? 0 : ST_BAD);
        return;
    }
    if (d->npend == MV_NIN) {
        plat_mutex_unlock(&d->mu);
        if (!d->red++) rt_log("movie: [RED] more packets pending than input buffers, one dropped");
        ret_x(c, ST_BAD);
        return;
    }
    // an index acquired before a flush and sent after it: claimed back from the free list
    for (int k = 0; k < d->ninfree; k++)
        if (d->infree[k] == i) {
            memmove(d->infree + k, d->infree + k + 1, (size_t)(--d->ninfree - k) * sizeof d->infree[0]);
            break;
        }
    d->inown[i] = 0, d->instale[i] = 0;
    int fmt_now = 0;
    if (!d->fmt_sent) {
        d->fmt_sent = 1, fmt_now = 1;
        if (!d->audio && (d->w <= 0 || d->h <= 0)) d->w = 1920, d->h = 1080;   // the size is fixed from here on
    }
    d->pend[d->npend].in = i, d->pend[d->npend].off = off, d->pend[d->npend].size = size;
    d->pend[d->npend].pts = pts, d->pend[d->npend].flags = flags;
    d->npend++;
    if (flags & MV_EOS) d->in_eos = 1;
    d->n_in++;
    int queued = d->npend;
    plat_mutex_unlock(&d->mu);
    MV_TRACE(7, "SendInputBufferForDecode (%s) index %d offset %d length %d time %lld us flags %#x (%d queued)",
             d->audio ? "AAC" : "H.264", i, off, size, (long long)pts, flags, queued);
    if (fmt_now) signal_event(c, d, 2);
    pump(c, d);
    ret_x(c, 0);
}

// ---- output
static void ov_acquire_output(Cpu *c) {
    Dec *d = dec_of(c);
    int32_t *idx = arg_p(c, 1), *left = arg_p(c, 4);
    int64_t *pts = arg_p(c, 2);
    uint32_t *flags = arg_p(c, 3);
    if (!d) {
        ret_x(c, ST_NO_IMPL);
        return;
    }
    if (!idx || !pts || !flags || !left) {
        ret_x(c, ST_BAD);
        return;
    }
    plat_mutex_lock(&d->mu);
    int r = ST_NO_OUTPUT;
    *idx = -1, *left = 0;
    if (d->noutq && d->started) {
        int s = d->outq[0];
        memmove(d->outq, d->outq + 1, (size_t)--d->noutq * sizeof d->outq[0]);
        *idx = s, *pts = d->out[s].pts, *flags = d->out[s].flags, *left = d->noutq;
        d->out[s].cli = 1;
        d->n_out++;
        r = 0;
    }
    plat_mutex_unlock(&d->mu);
    hos_mark_output(idx, sizeof *idx);
    hos_mark_output(left, sizeof *left);
    if (!r) {
        hos_mark_output(pts, sizeof *pts);
        hos_mark_output(flags, sizeof *flags);
        MV_TRACE(8, "AcquireOutputBufferIndex (%s) -> %d time %lld us flags %#x, %d left", d->audio ? "AAC" : "H.264",
                 *idx, (long long)*pts, *flags, *left);
        if (*left) signal_event(c, d, 1);   // a client taking one output per event still needs a wake for the rest
    }
    ret_x(c, (uint64_t)r);
}

// The output format as Unity reads it: NV12 at stride = width, plane height = height
static void put_format(Cpu *c, Dec *d, uint64_t md) {
    if (d->audio) {
        md_set_i32(c, md, "channel-count", d->ch > 0 ? d->ch : 2);
        md_set_i32(c, md, "sample-rate", d->rate > 0 ? d->rate : 48000);
        return;
    }
    int w = d->w > 0 ? d->w : 1920, h = d->h > 0 ? d->h : 1080;
    md_set_i32(c, md, "width", w);
    md_set_i32(c, md, "height", h);
    GCALL(c, G.set_rect, md, (uint64_t)(uintptr_t)"crop", 0, 0, (uint64_t)(uint32_t)(w - 1), (uint64_t)(uint32_t)(h - 1));
    md_set_i32(c, md, "stride", w);
    md_set_i32(c, md, "slice-height", h);
    md_set_i32(c, md, "nv12-y-stride", w);
    md_set_i32(c, md, "nv12-y-offset", 0);
    md_set_i32(c, md, "nv12-uv-offset", w * h);
    md_set_i32(c, md, "nv12-uv-stride", w);
    md_set_i32(c, md, "nv12-width", w);
    md_set_i32(c, md, "nv12-height", h);
    // NintendoSDK_movie 7.3.2 takes the hardware's colour index as it is (nxnative MOVIE_NATIVE_COLOR_KEYS): 1 full
    // BT.601, 2 limited BT.709, 3 full BT.709, 4 limited BT.601
    int b709 = d->matrix == 1 || (d->matrix != 6 && d->matrix != 5 && h >= 720);
    int full = d->full_range;
    md_set_i32(c, md, "nv12-colorspace", b709 ? 2 + full : full ? 1 : 4);
}

static void ov_output_format(Cpu *c) {
    Dec *d = dec_of(c);
    uint64_t md = arg_x(c, 1);
    if (!d) {
        ret_x(c, ST_NO_IMPL);
        return;
    }
    if (!md) {
        ret_x(c, ST_BAD);
        return;
    }
    put_format(c, d, md);
    MV_TRACE(9, "GetOutputFormat (%s)", d->audio ? "AAC" : "H.264");
    ret_x(c, 0);
}

static void ov_buffer_format(Cpu *c) {
    Dec *d = dec_of(c);
    uint64_t md = arg_x(c, 2);
    if (!d) {
        ret_x(c, ST_NO_IMPL);
        return;
    }
    if (!md) {
        ret_x(c, ST_BAD);
        return;
    }
    put_format(c, d, md);
    MV_TRACE(10, "GetOutputBufferFormat (%s) index %d", d->audio ? "AAC" : "H.264", (int)arg_x(c, 1));
    ret_x(c, 0);
}

static void ov_output_size(Cpu *c) {
    Dec *d = dec_of(c);
    int32_t *size = arg_p(c, 1), *mode = arg_p(c, 2);
    if (!d) {
        ret_x(c, ST_NO_IMPL);
        return;
    }
    if (!size || !mode) {
        ret_x(c, ST_BAD);
        return;
    }
    if (d->audio) {   // one AAC frame: 1024 samples per channel (2048 with SBR, object type 5 or 29)
        int sbr = d->csd_n[0] > 0 && ((d->csd[0][0] >> 3) == 5 || (d->csd[0][0] >> 3) == 29);
        *size = 1024 * (sbr ? 2 : 1) * (d->ch > 0 ? d->ch : 2) * 2;
    } else {
        int w = d->w > 0 ? d->w : 1920, h = d->h > 0 ? d->h : 1080;
        *size = w * h * 3 / 2;
    }
    *mode = d->mode;
    hos_mark_output(size, sizeof *size);
    hos_mark_output(mode, sizeof *mode);
    MV_TRACE(11, "GetOutputBufferSize (%s) -> %d", d->audio ? "AAC" : "H.264", *size);
    ret_x(c, 0);
}

static int get_output(Cpu *c, Dec *d, int i, uint64_t buf) {
    if (!buf || i < 0 || i >= d->nout) return ST_BAD;
    // the decoder writes from the start of the client's buffer (Data() is Base() + Offset())
    GCALL(c, G.set_range, buf, 0, 0, 0, 0, 0);
    uint8_t *p = (uint8_t *)(uintptr_t)GCALL(c, G.data, buf, 0, 0, 0, 0, 0);
    uint64_t cap = GCALL(c, G.cap, buf, 0, 0, 0, 0, 0);
    Slot *s = &d->out[i];
    plat_mutex_lock(&d->mu);
    size_t need;
    if (d->audio) need = s->pic ? s->bytes : 0;
    else need = (size_t)(d->w > 0 ? d->w : 1920) * (d->h > 0 ? d->h : 1080) * 3 / 2;
    int has_pic = s->pic;
    plat_mutex_unlock(&d->mu);
    if (need && (!p || cap < need)) {
        rt_log("movie: [RED] the client's output buffer is %llu bytes, this output needs %zu", (unsigned long long)cap,
               need);
        return ST_BAD;
    }
    if (need) {
        mem_touch((uintptr_t)p, need);
        mem_thaw((uintptr_t)p, need);
        plat_mutex_lock(&d->mu);
        has_pic = s->pic;
        if (s->pic && s->buf && s->bytes >= need) {
            memcpy(p, s->buf, need);
        } else {   // no picture (the end-of-stream output): black
            size_t y = need * 2 / 3;
            memset(p, 16, y);
            memset(p + y, 128, need - y);
        }
        plat_mutex_unlock(&d->mu);
        hos_mark_output(p, need);
    }
    GCALL(c, G.set_range, buf, 0, (uint64_t)(uint32_t)need, 0, 0, 0);
    MV_TRACE(12, "GetOutputBuffer (%s) index %d -> %zu bytes%s", d->audio ? "AAC" : "H.264", i, need,
             has_pic ? "" : " (no frame)");
    return 0;
}

static void ov_get_output(Cpu *c) {
    Dec *d = dec_of(c);
    if (!d) {
        ret_x(c, ST_NO_IMPL);
        return;
    }
    ret_x(c, (uint64_t)get_output(c, d, (int)arg_x(c, 1), arg_x(c, 2)));
}

static void ov_get_output_md(Cpu *c) {
    Dec *d = dec_of(c);
    if (!d) {
        ret_x(c, ST_NO_IMPL);
        return;
    }
    int i = (int)arg_x(c, 1);
    uint64_t buf = arg_x(c, 2), md = arg_x(c, 3);
    if (md) put_format(c, d, md);
    ret_x(c, (uint64_t)get_output(c, d, i, buf));
}

// A slot the client does not hold (released already, or returned by a flush) is left alone, as MediaCodec does
static void ov_release_output(Cpu *c) {
    Dec *d = dec_of(c);
    int i = (int)arg_x(c, 1);
    if (!d) {
        ret_x(c, ST_NO_IMPL);
        return;
    }
    if (i < 0 || i >= d->nout) {
        ret_x(c, ST_BAD);
        return;
    }
    plat_mutex_lock(&d->mu);
    int held = d->out[i].cli;
    if (held) d->out[i].used = d->out[i].pic = d->out[i].cli = 0;
    int more = d->npend || (d->eos_sent && !d->drained) || d->s;
    plat_mutex_unlock(&d->mu);
    MV_TRACE(13, "ReleaseOutputBufferIndex (%s) %d%s", d->audio ? "AAC" : "H.264", i, held ? "" : " (not held)");
    if (held && more) pump(c, d);
    ret_x(c, 0);
}

static void ov_last_error(Cpu *c) { ret_x(c, 0); }

HOST_OVERRIDE("_ZN5movie7DecoderC1ENS_11DecoderTypeENS_19DecoderOutputFormatENS_11DecoderModeEi", ov_decoder_ctor);
HOST_OVERRIDE("_ZN5movie7DecoderC2ENS_11DecoderTypeENS_19DecoderOutputFormatENS_11DecoderModeEi", ov_decoder_ctor);
HOST_OVERRIDE("_ZN5movie7DecoderC1ENS_11DecoderTypeENS_19DecoderOutputFormatENS_11DecoderModeE", ov_decoder_ctor);
HOST_OVERRIDE("_ZN5movie7DecoderC2ENS_11DecoderTypeENS_19DecoderOutputFormatENS_11DecoderModeE", ov_decoder_ctor);
HOST_OVERRIDE("_ZN5movie7DecoderC1ENS_11DecoderTypeENS_19DecoderOutputFormatE", ov_decoder_ctor3);
HOST_OVERRIDE("_ZN5movie7DecoderC2ENS_11DecoderTypeENS_19DecoderOutputFormatE", ov_decoder_ctor3);
HOST_OVERRIDE("_ZN5movie7DecoderD1Ev", ov_decoder_dtor);
HOST_OVERRIDE("_ZN5movie7DecoderD2Ev", ov_decoder_dtor);
HOST_OVERRIDE("_ZN5movie7DecoderD0Ev", ov_decoder_dtor_delete);
HOST_OVERRIDE("_ZN5movie7Decoder9ConfigureEPNS_9MediaDataE", ov_configure);
HOST_OVERRIDE("_ZN5movie7Decoder20RegisterClientEventsEPNS_13DecoderEventsE", ov_register_events);
HOST_OVERRIDE("_ZN5movie7Decoder5StartEv", ov_start);
HOST_OVERRIDE("_ZN5movie7Decoder4StopEv", ov_stop);
HOST_OVERRIDE("_ZN5movie7Decoder5ResetEv", ov_reset);
HOST_OVERRIDE("_ZN5movie7Decoder5FlushEv", ov_flush);
HOST_OVERRIDE("_ZN5movie7Decoder23AcquireInputBufferIndexEPiS1_", ov_acquire_input);
HOST_OVERRIDE("_ZN5movie7Decoder14GetInputBufferEiPNS_6BufferE", ov_get_input);
HOST_OVERRIDE("_ZN5movie7Decoder24SendInputBufferForDecodeEiiilj", ov_send_input);
HOST_OVERRIDE("_ZN5movie7Decoder24AcquireOutputBufferIndexEPiPlPjS1_", ov_acquire_output);
HOST_OVERRIDE("_ZN5movie7Decoder15GetOutputFormatEPNS_9MediaDataE", ov_output_format);
HOST_OVERRIDE("_ZN5movie7Decoder21GetOutputBufferFormatEiPNS_9MediaDataE", ov_buffer_format);
HOST_OVERRIDE("_ZN5movie7Decoder19GetOutputBufferSizeEPiS1_", ov_output_size);
HOST_OVERRIDE("_ZN5movie7Decoder15GetOutputBufferEiPNS_6BufferE", ov_get_output);
HOST_OVERRIDE("_ZN5movie7Decoder15GetOutputBufferEiPNS_6BufferEPNS_9MediaDataE", ov_get_output_md);
HOST_OVERRIDE("_ZN5movie7Decoder24ReleaseOutputBufferIndexEi", ov_release_output);
HOST_OVERRIDE("_ZN5movie7Decoder12GetLastErrorEv", ov_last_error);
