// SPDX-License-Identifier: GPL-3.0-or-later
// nn::codec's video decoders (the Switch 2 SDK: VP8, VP9, H.264, AV1) and nn::syncpt's sync point events, taken over
// on the host with CradleKit io/media (cio_media). The SDK sends every decoder call to a video service over IPC that
// the host does not serve (nn::codec::video::Initialize crashed in it: Donkey Kong Bananza's first guide movie), so
// every entry point is a host function here. The game's demuxer (nn::movie::MediaExtractor, or the game's own) stays
// guest code. The protocol is ported from nxnative dm/host/hle_codec_video.c (MIT, Copyright (c) 2026 seedds; see
// NOTICE.md), which read it from the SDK's implementation and played Donkey Kong Bananza's guide movies, Mario Kart
// World's and Ocarina of Time's; DKB Recomp runtime/ov_codec.c (libvpx, VP9 only) served Bananza the same way:
//   - the client makes one image pool per output picture (MakeDecodeImagePreference, CalculateDecoderImagePoolBuffer,
//     InitializeDecoderImagePool) and registers each with the decoder under an index (Register<C>DecoderBuffer).
//     Registering hands the buffer to the decoder to fill and puts its index in the queue of acquirable buffers (8
//     deep); Acquire takes the oldest index with a sync handle (nn::gs::NativeSyncHandle) that signals once the decoder
//     has written a picture into it; Release gives the buffer back to fill and makes it acquirable again at once, with
//     a new sync handle. Pictures go into the released buffers in release order;
//   - the client waits for a sync handle through nn::syncpt (RequestSyncPointEvent on a SyncPointEventType in a
//     MultiWait, or TryWaitSyncPoint / nn::gs::TryWaitNativeSync polls), then reads the picture's properties (3604 until
//     it is filled) and the picture (ReadDecoderOutputImageNv12 / Rgba into its own memory: the CPU route);
//   - Submit<C>DecoderInputBuffer takes one packet (an access unit) with its time (nn::TimeSpan, ns) and an end of
//     stream flag; 3603 ("busy") while packets and pictures waiting fill the decoder, retried by the client after the
//     submission-ready event, which is signalled while the decoder takes packets.
// A submission copies the packet and returns, as on the console (its decoder is another process): each decoder has a
// host thread that feeds io/media (the platform's decoder: VideoToolbox, Media Foundation, Vulkan Video, libvpx,
// dav1d / libavcodec as io/media orders them) and converts its frames into the host's NV12 pictures, never on a guest
// thread. A codec io/media cannot open on this platform or build (VP8: io/media has no VP8) fails cleanly: the decoder
// takes the packets and hands out a black picture for each, so the client's player runs its course and ends.
// Not served: the GPU route (GetDecoderImagePoolNativeImageHandle answers 0: the pictures stay host memory), encrypted
// input (2004), HDR reads (black).
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "cfg.h"
#include "cradleio/cio_media.h"
#include "host.h"
#include "ov.h"
#include "platform.h"

enum { CV_VP8, CV_VP9, CV_H264, CV_AV1, CV_NCODECS };
static const char *const k_name[CV_NCODECS] = {"VP8", "VP9", "H.264", "AV1"};
static const CioCodec k_cio[CV_NCODECS] = {CIO_CODEC_NONE, CIO_CODEC_VP9, CIO_CODEC_H264, CIO_CODEC_AV1};

enum {
    CV_BUFS = 32,      // buffer indices a decoder takes
    CV_FIFO = 8,       // acquirable indices (the SDK's queue)
    CV_READY = 4,      // packets and pictures waiting at which the submission-ready event goes down
    CV_HOLD = 12,      // and at which packets are refused. A player that sends one packet per signal and ignores the
                       // result (Mario Tennis Fever, nxnative) must still find room for a signal in flight
    CV_DECS = 16,
    CV_POOLS = 256,
    CV_SPT = 64,       // armed sync point events
    CV_EVENTS = 128,   // guest system events standing for decoder and sync point event objects
};
#define CV_MAGIC 0x76436b43u        // 'CkCv': +0 of a decoder or pool type the host made (+4: its id)
#define CV_SYNC 0x73436b43u         // 'CkCs': a sync handle the host made {magic, decoder id, index, generation}
#define CV_PREF 0x70436b43u         // 'CkCp': a preference the host made
#define CV_R(desc) ((uint64_t)RT_RESULT(111, desc))
#define CV_BAD CV_R(2004)           // a decoder or index the host does not know
#define CV_BUSY CV_R(3603)          // the decoder cannot take the packet now (0x1c266f: DKB's "try again")
#define CV_NONE CV_R(3604)          // no buffer to acquire / no picture in the buffer yet

#define TRACE(...)                                                                                                   \
    do {                                                                                                             \
        if (rt_trace & RT_TRACE_CODEC) rt_log("codec: " __VA_ARGS__);                                                \
    } while (0)
#define LOG_ONCE(...)                                                                                                \
    do {                                                                                                             \
        static int logged_;                                                                                          \
        if (!__atomic_exchange_n(&logged_, 1, __ATOMIC_RELAXED)) rt_log(__VA_ARGS__);                                \
    } while (0)

// A decoded picture, host memory: tight NV12 (w * h luma, then (h + 1) / 2 rows of 2 * ((w + 1) / 2) bytes of UV)
typedef struct {
    uint16_t w, h;
    int matrix, full_range;   // ISO/IEC 23091-4 MatrixCoefficients, range of the stream
    uint8_t *nv12;
} Pic;
static size_t cw2(uint32_t w) { return 2 * (((size_t)w + 1) / 2); }
static size_t pic_bytes(uint32_t w, uint32_t h) { return (size_t)w * h + cw2(w) * (((size_t)h + 1) / 2); }
static void pic_free(Pic *p) {
    if (p) free(p->nv12), free(p);
}
static Pic *pic_new(uint32_t w, uint32_t h) {
    Pic *p = calloc(1, sizeof *p);
    if (p) p->nv12 = malloc(pic_bytes(w, h) ? pic_bytes(w, h) : 1);
    if (!p || !p->nv12) rt_fatal("codec: out of memory for a %ux%u picture", w, h);
    p->w = (uint16_t)w, p->h = (uint16_t)h, p->matrix = 2;
    return p;
}
static Pic *pic_black(uint32_t w, uint32_t h) {
    if (!w || !h) w = h = 16;
    Pic *p = pic_new(w, h);
    memset(p->nv12, 16, (size_t)w * h);
    memset(p->nv12 + (size_t)w * h, 128, pic_bytes(w, h) - (size_t)w * h);
    return p;
}

typedef struct {
    uint32_t id;
    uint16_t w, h;
    uint32_t fmt, count;
    Pic **pic;   // the picture each image holds (the last one written into it)
} Pool;

typedef struct { uint32_t magic, dec, idx, gen; } Sync;   // nn::gs::NativeSyncHandle as the host fills it (16 bytes)

typedef struct {
    uint32_t id;
    int codec;
    uint64_t key;                 // the guest decoder type
    uint64_t event;               // the submission-ready event (a guest SystemEventType in the kernel region)
    uint16_t w, h;                // Initialize's (the black pictures' size)
    uint8_t *csd;                 // H.264: the parameter sets Initialize gave
    size_t csd_n;
    struct {
        Pool *pool;
        uint32_t pidx, gen, filled_gen;
        int reg, filled, eos;
        uint16_t w, h;
        int64_t ts;
    } buf[CV_BUFS];
    uint32_t fifo[CV_FIFO], fhead, fcount;    // acquirable indices
    uint32_t pend[CV_BUFS], phead, pcount;    // registered or released, waiting for a picture
    struct { Pic *pic; int64_t ts; int eos; } held[CV_HOLD];   // decoded pictures no released buffer has taken yet
    int nheld, eos_pending;
    struct { uint8_t *data; size_t size; int64_t ts; int eos; } q[CV_HOLD];   // packets taken, not decoded yet
    uint32_t qhead, qcount;
    uint64_t submits, pictures;
    // the decoder's thread; the stream below is its own from Initialize to Finalize
    PlatThread *thr;
    PlatCond work;                // a packet came, room for pictures came back, a Stop / Flush or Finalize came
    int quit, busy, reopen;       // reopen: a Stop / Flush came; the thread starts a new stream before its next packet
    uint32_t epoch;               // counts Stop / Flush: pictures of a packet taken before one are dropped
    CioMediaStream *s;
    int open_failed, ended;       // ended: an end of stream went into s (a new one is opened for the next packet)
    CioMediaBackend backend;
    uint64_t n, ns, max, late, black;   // decode statistics
} Dec;

// One lock for the decoders, the pools and the armed sync point events. The decoder threads hold it only to move
// packets and pictures (never across a decode); guest threads that wait for it give their virtual core up.
static PlatMutex g_mu = PLAT_MUTEX_INIT;
static Dec *g_dec[CV_DECS];
static Pool *g_pool[CV_POOLS];
static struct { uint64_t ev; Sync want; } g_spt[CV_SPT];

static void lock_guest(void) {
    if (plat_mutex_trylock(&g_mu)) return;
    int away = kern_core_away();
    plat_mutex_lock(&g_mu);
    kern_core_back(&away);
}

// ---- guest objects: +0 magic, +4 the host's id (the SDK's types are larger: decoder 0x400, pool 0x20 bytes)
static Dec *dec_of(uint64_t t) {   // g_mu held
    if (!t || LD32(t) != CV_MAGIC) return NULL;
    uint32_t id = LD32(t + 4);
    Dec *d = id && id <= CV_DECS ? g_dec[id - 1] : NULL;
    return d && d->key == t ? d : NULL;
}
static Pool *pool_of(uint64_t t) {   // g_mu held
    if (!t || LD32(t) != CV_MAGIC) return NULL;
    uint32_t id = LD32(t + 4);
    return id && id <= CV_POOLS ? g_pool[id - 1] : NULL;
}

static uint64_t gsym(const char *name) {
    uint64_t a = ldr_symbol(name);
    if (!a) rt_fatal("codec: the SDK function %s is not loaded", name);
    return a;
}

// A guest SystemEventType (manual clear) standing for the game object at `key`: the same one for the same object, so
// decoder after decoder (and movie after movie) reuses its event instead of filling the kernel's table of bound
// events, and nothing the game clears or reuses in its own memory is bound. A finalized decoder's or destroyed sync
// point event's stays its object's until the table is full; then the one given up longest ago goes to the new object,
// cleared. Guest thread only; leaves x0-x2 changed.
static struct { uint64_t key, ev, freed; } g_evt[CV_EVENTS];   // freed: 0 in use, else the order it was given up in
static int g_nevt;
static uint64_t g_evt_frees;
static PlatMutex g_evt_lock = PLAT_MUTEX_INIT;   // never held with g_mu

static uint64_t event_for(Cpu *c, uint64_t key) {
    plat_mutex_lock(&g_evt_lock);
    int k = -1, oldest = -1, taken = 0;
    for (int i = 0; i < g_nevt && k < 0; i++) {
        if (g_evt[i].key == key) k = i;
        else if (g_evt[i].freed && (oldest < 0 || g_evt[i].freed < g_evt[oldest].freed)) oldest = i;
    }
    if (k < 0 && g_nevt < CV_EVENTS) {
        k = g_nevt++;
        g_evt[k].ev = (uint64_t)(uintptr_t)mem_kernel_alloc(0x100, 16);
    } else if (k < 0) {
        if (oldest < 0) rt_fatal("codec: more than %d decoder and sync point event objects", CV_EVENTS);
        k = oldest, taken = 1;
    }
    g_evt[k].key = key, g_evt[k].freed = 0;
    uint64_t ev = g_evt[k].ev;
    plat_mutex_unlock(&g_evt_lock);
    kern_bind_system_event(c, ev, 0);   // once per event
    if (taken) kern_clear_system_event(ev);
    return ev;
}
// The object at key is gone: its event may go to another one (event_for).
static void event_release(uint64_t key) {
    plat_mutex_lock(&g_evt_lock);
    for (int i = 0; i < g_nevt; i++)
        if (g_evt[i].key == key && !g_evt[i].freed) g_evt[i].freed = ++g_evt_frees;
    plat_mutex_unlock(&g_evt_lock);
}

// ---- sync handles and sync point events
static int sync_ours(const Sync *s) { return s && s->magic == CV_SYNC; }
static int sync_reached(const Sync *s) {   // g_mu held; a decoder that is gone reads as signalled
    Dec *d = s->dec && s->dec <= CV_DECS ? g_dec[s->dec - 1] : NULL;
    if (!d || s->idx >= CV_BUFS) return 1;
    return d->buf[s->idx].filled && d->buf[s->idx].filled_gen >= s->gen;
}
static void spt_unarm(uint64_t ev) {   // g_mu held
    for (int k = 0; k < CV_SPT; k++)
        if (g_spt[k].ev == ev) g_spt[k].ev = 0;
}
static void spt_fire(Dec *d, uint32_t i) {   // buffer i of d was filled (g_mu held)
    for (int k = 0; k < CV_SPT; k++)
        if (g_spt[k].ev && g_spt[k].want.dec == d->id && g_spt[k].want.idx == i &&
            d->buf[i].filled_gen >= g_spt[k].want.gen) {
            kern_signal_system_event(g_spt[k].ev);
            g_spt[k].ev = 0;
        }
}

// ---- the queues (g_mu held)
static int pending(const Dec *d) { return d->nheld + (int)d->qcount + d->busy; }
static void drop_index(uint32_t *q, uint32_t *head, uint32_t *count, uint32_t cap, uint32_t i) {
    uint32_t n = 0, tmp[CV_BUFS];
    for (uint32_t k = 0; k < *count; k++) {
        uint32_t v = q[(*head + k) % cap];
        if (v != i) tmp[n++] = v;
    }
    for (uint32_t k = 0; k < n; k++) q[k] = tmp[k];
    *head = 0, *count = n;
}
static void push_index(uint32_t *q, uint32_t head, uint32_t *count, uint32_t cap, uint32_t i) {
    if (*count < cap) q[(head + (*count)++) % cap] = i;
    else rt_log("codec: [RED] a queue of %u buffer indices is full at index %u", cap, i);
}
// Pictures (and a pending end of stream) into the released buffers, in order. decoded: from the decoder's thread with
// the pictures of the packet it has just decoded, so a buffer that was waiting for them counts as late.
static void fill(Dec *d, int decoded) {
    int had = d->nheld;
    while (d->pcount && (d->nheld || d->eos_pending)) {
        uint32_t i = d->pend[d->phead];
        d->phead = (d->phead + 1) % CV_BUFS, d->pcount--;
        __typeof__(d->buf[0]) *b = &d->buf[i];
        if (d->nheld) {
            Pic *p = d->held[0].pic;
            b->w = p->w, b->h = p->h, b->ts = d->held[0].ts, b->eos = d->held[0].eos;
            memmove(d->held, d->held + 1, (size_t)(--d->nheld) * sizeof d->held[0]);
            if (b->pool && b->pidx < b->pool->count) {
                pic_free(b->pool->pic[b->pidx]);
                b->pool->pic[b->pidx] = p;
            } else {
                pic_free(p);
            }
            if (!d->pictures++)
                rt_log("codec: %s decoder %u: first picture %ux%u into buffer %u", k_name[d->codec], d->id, b->w, b->h,
                       i);
            if (decoded) d->late++;
        } else {
            b->w = b->h = 0, b->ts = 0, b->eos = 1, d->eos_pending = 0;
        }
        if (b->eos)
            rt_log("codec: %s decoder %u: end of stream after %llu pictures", k_name[d->codec], d->id,
                   (unsigned long long)d->pictures);
        b->filled = 1, b->filled_gen = b->gen;
        TRACE("%s decoder %u: buffer %u filled (%ux%u, %lld ns%s)", k_name[d->codec], d->id, i, b->w, b->h,
              (long long)b->ts, b->eos ? ", end" : "");
        spt_fire(d, i);
    }
    if (had >= CV_HOLD && d->nheld < CV_HOLD) plat_cond_signal(&d->work);   // the thread waited for room
}
// The submission-ready event rises when a packet was taken (took) or room came back (before: pending before the
// change), not at every release: a client that counts each signal as one packet it may send overran CV_HOLD
// otherwise (Mario Tennis Fever, nxnative).
static void ready(Dec *d, int before, int took) {
    if (!d->event) return;
    if (pending(d) >= CV_READY) kern_clear_system_event(d->event);
    else if (took || before >= CV_READY) kern_signal_system_event(d->event);
}

// ---- the decoder's thread: io/media
// Copies a frame into a new picture (visible size, NV12)
static Pic *pic_of_frame(Dec *d, CioMediaFrame *f) {
    if (!f->planes[0] && cio_media_map(d->s, f) != CIO_MEDIA_OK) {
        LOG_ONCE("codec: [RED] a %s frame without CPU planes: black", k_name[d->codec]);
        return pic_black((uint32_t)f->width, (uint32_t)f->height);
    }
    uint32_t w = (uint32_t)f->width, h = (uint32_t)f->height;
    Pic *p = pic_new(w, h);
    p->matrix = f->matrix, p->full_range = f->full_range;
    int hi = f->format == CIO_PIX_P010 || f->format == CIO_PIX_I010;   // 16-bit samples: the top 8 bits
    int shift = f->format == CIO_PIX_P010 ? 8 : 2;
    for (uint32_t y = 0; y < h; y++) {
        const uint8_t *src = f->planes[0] + (size_t)y * (size_t)f->strides[0];
        uint8_t *dst = p->nv12 + (size_t)y * w;
        if (!hi) memcpy(dst, src, w);
        else
            for (uint32_t x = 0; x < w; x++) dst[x] = (uint8_t)(((const uint16_t *)src)[x] >> shift);
    }
    uint8_t *uv = p->nv12 + (size_t)w * h;
    size_t cw = (w + 1) / 2;
    for (uint32_t y = 0; y < (h + 1) / 2; y++) {
        uint8_t *o = uv + (size_t)y * cw2(w);
        if (f->format == CIO_PIX_NV12) {
            memcpy(o, f->planes[1] + (size_t)y * (size_t)f->strides[1], 2 * cw);
        } else if (f->format == CIO_PIX_I420) {
            const uint8_t *u = f->planes[1] + (size_t)y * (size_t)f->strides[1];
            const uint8_t *v = f->planes[2] + (size_t)y * (size_t)f->strides[2];
            for (size_t x = 0; x < cw; x++) o[2 * x] = u[x], o[2 * x + 1] = v[x];
        } else if (f->format == CIO_PIX_P010) {
            const uint16_t *s = (const uint16_t *)(f->planes[1] + (size_t)y * (size_t)f->strides[1]);
            for (size_t x = 0; x < 2 * cw; x++) o[x] = (uint8_t)(s[x] >> 8);
        } else if (f->format == CIO_PIX_I010) {
            const uint16_t *u = (const uint16_t *)(f->planes[1] + (size_t)y * (size_t)f->strides[1]);
            const uint16_t *v = (const uint16_t *)(f->planes[2] + (size_t)y * (size_t)f->strides[2]);
            for (size_t x = 0; x < cw; x++) o[2 * x] = (uint8_t)(u[x] >> 2), o[2 * x + 1] = (uint8_t)(v[x] >> 2);
        } else {
            memset(o, 128, cw2(w));
            LOG_ONCE("codec: [RED] %s frame format %d is not NV12 / I420 / P010 / I010: no colour", k_name[d->codec],
                     (int)f->format);
        }
    }
    return p;
}

static void stream_close(Dec *d) {
    if (d->s) cio_media_close(d->s);
    d->s = NULL, d->ended = 0;
}
// The stream for the next packet (a new one after an end of stream or a Stop / Flush); NULL when io/media cannot
// decode the codec here, logged once per decoder: the decoder then hands out black pictures
static void stream_open(Dec *d) {
    if (d->s || d->open_failed) return;
    ov_media_configure();
    int r = CIO_MEDIA_ERR_NOT_BUILT;
    if (k_cio[d->codec] != CIO_CODEC_NONE) {
        CioMediaStreamConfig cfg;
        memset(&cfg, 0, sizeof cfg);
        cfg.codec = k_cio[d->codec];
        if (d->csd_n) cfg.extradata = d->csd, cfg.extradata_size = d->csd_n;   // H.264: avcC or Annex B SPS / PPS
        cfg.width = d->w, cfg.height = d->h;
        cfg.time_base_num = 1, cfg.time_base_den = 1000000000;   // nn::TimeSpan: nanoseconds
        cfg.output = CIO_MEDIA_OUT_CPU;
        cfg.pix_format = CIO_PIX_NV12;
        cfg.flags = CIO_MEDIA_REALTIME;
        // AV1 in software: a thread count makes libavcodec's dav1d decode without frame delay, so a picture leaves
        // with its own packet (a client that waits for it before the next packet is not stalled)
        if (d->codec == CV_AV1) cfg.threads = 4;
        r = cio_media_open(&cfg, &d->s);
    }
    if (r) {
        d->s = NULL, d->open_failed = 1;
        rt_log("codec: [RED] %s decoder %u: io/media cannot decode %s here (%s): black pictures, one per packet",
               k_name[d->codec], d->id, k_name[d->codec],
               k_cio[d->codec] == CIO_CODEC_NONE ? "io/media has no such codec" : cio_media_status_name(r));
        return;
    }
    CioMediaStreamInfo in;
    cio_media_info(d->s, &in);
    if (in.backend != d->backend)
        rt_log("codec: %s decoder %u: %s on %s, NV12 pictures in host memory", k_name[d->codec], d->id,
               k_name[d->codec], cio_media_backend_name(in.backend));
    d->backend = in.backend;
}

// A packet's pictures on their way from the stream to the pictures waiting. The packet's last one is kept back until
// the packet ends, as it carries the end of stream.
typedef struct { uint32_t epoch; Pic *last; int64_t last_ts; int stop; uint64_t waited; } Out;
// Room for one more waiting picture (g_mu held): a release makes some. 0 when a Stop / Flush or Finalize came instead.
static int room(Dec *d, Out *o) {
    if (d->nheld >= CV_HOLD && !d->quit && o->epoch == d->epoch) {
        uint64_t t0 = plat_now_ns();
        while (d->nheld >= CV_HOLD && !d->quit && o->epoch == d->epoch) plat_cond_wait(&d->work, &g_mu);
        o->waited += plat_now_ns() - t0;
    }
    return !d->quit && o->epoch == d->epoch;
}
static void hold(Dec *d, Pic *p, int64_t ts, int eos) {   // g_mu held, with room
    d->held[d->nheld].pic = p, d->held[d->nheld].ts = ts, d->held[d->nheld++].eos = eos;
}
static void put(Dec *d, Out *o, Pic *p, int64_t ts) {   // outside g_mu
    if (o->last) {
        plat_mutex_lock(&g_mu);
        if (room(d, o)) {
            hold(d, o->last, o->last_ts, 0);
            fill(d, 1);
        } else {
            pic_free(o->last);
            o->stop = 1;
        }
        plat_mutex_unlock(&g_mu);
    }
    o->last = p, o->last_ts = ts;
}
// Every frame the stream has; CIO_MEDIA_EOF once an end of stream is drained
static int take_frames(Dec *d, Out *o) {
    for (;;) {
        CioMediaFrame f;
        int r = cio_media_receive(d->s, &f);
        if (r != CIO_MEDIA_OK) return r;
        if (!o->stop) {
            Pic *p = pic_of_frame(d, &f);
            int64_t ts = f.pts != INT64_MIN ? f.pts : (int64_t)f.user;
            if (f.backend != d->backend) {
                rt_log("codec: %s decoder %u: frames now come from %s", k_name[d->codec], d->id,
                       cio_media_backend_name(f.backend));
                d->backend = f.backend;
            }
            cio_media_release(d->s, &f);
            put(d, o, p, ts);
        } else {
            cio_media_release(d->s, &f);
        }
    }
}
// One packet through the stream, on the decoder's thread outside g_mu
static void decode(Dec *d, const uint8_t *data, size_t size, int64_t ts, int eos, Out *o) {
    if (d->ended) stream_close(d);   // a packet after an end of stream: a new stream
    stream_open(d);
    if (!d->s) {
        if (size) {
            put(d, o, pic_black(d->w, d->h), ts);
            d->black++;
        }
        return;
    }
    if (size) {
        CioMediaPacket p = {data, size, ts, INT64_MIN, 0, (uint64_t)ts};
        int r;
        for (int tries = 0; (r = cio_media_send(d->s, &p)) == CIO_MEDIA_AGAIN && tries < 64 && !o->stop; tries++)
            take_frames(d, o);   // the stream holds frames: take them, then send again
        if (r < 0) {
            static int n;
            if (n++ < 4)
                rt_log("codec: [RED] %s decoder %u: a packet of %zu bytes at %lld ns was refused (%s): %02x %02x %02x %02x",
                       k_name[d->codec], d->id, size, (long long)ts, cio_media_status_name(r), data[0],
                       size > 1 ? data[1] : 0, size > 2 ? data[2] : 0, size > 3 ? data[3] : 0);
        }
        take_frames(d, o);
    }
    if (eos) {
        CioMediaPacket p = {NULL, 0, ts, INT64_MIN, CIO_PKT_EOS, (uint64_t)ts};
        cio_media_send(d->s, &p);
        int r = CIO_MEDIA_AGAIN;
        for (int tries = 0; r == CIO_MEDIA_AGAIN && tries < 500 && !o->stop; tries++) {
            r = take_frames(d, o);
            if (r == CIO_MEDIA_AGAIN) plat_sleep_ms(2);   // a back end still finishing after the end of stream
        }
        d->ended = 1;
    }
}
static void stat_line(const Dec *d) {
    if (!d->n) return;
    rt_log("codec: %s decoder %u: %llu packets decoded in %.2f ms each, %.2f ms the longest; %llu pictures came after "
           "their buffer was released%s", k_name[d->codec], d->id, (unsigned long long)d->n,
           (double)d->ns / 1e6 / (double)d->n, (double)d->max / 1e6, (unsigned long long)d->late,
           d->black ? " (black pictures: no decoder)" : "");
}
// The packets in the order they were taken, one at a time; a packet's pictures wait for released buffers. It starts a
// packet, and adds a picture to those waiting, only with room for it (a release makes some): no picture is dropped
// for want of room.
static void worker(void *arg) {
    Dec *d = arg;
    plat_mutex_lock(&g_mu);
    for (;;) {
        while (!d->quit && (!d->qcount || d->nheld >= CV_HOLD)) plat_cond_wait(&d->work, &g_mu);
        if (d->quit) break;
        __typeof__(d->q[0]) p = d->q[d->qhead];
        d->qhead = (d->qhead + 1) % CV_HOLD, d->qcount--;
        Out o = {.epoch = d->epoch};
        int reopen = d->reopen;
        d->reopen = 0, d->busy = 1;
        plat_mutex_unlock(&g_mu);
        if (reopen) stream_close(d);
        uint64_t t0 = plat_now_ns();
        decode(d, p.data, p.size, p.ts, p.eos, &o);
        free(p.data);
        plat_mutex_lock(&g_mu);
        uint64_t dt = plat_now_ns() - t0 - o.waited;
        if (o.last) room(d, &o);   // before the packet is counted out: the client finds the decoder full until then
        int before = pending(d);
        d->busy = 0;
        if (d->quit || o.epoch != d->epoch) {   // Finalize, or a Stop / Flush since the packet was taken
            pic_free(o.last);
            if (d->quit) break;
        } else {
            if (o.last) hold(d, o.last, o.last_ts, p.eos);
            else if (p.eos) d->eos_pending = 1;
            fill(d, 1);
        }
        ready(d, before, 0);
        d->n++, d->ns += dt;
        if (dt > d->max) d->max = dt;
    }
    plat_mutex_unlock(&g_mu);
    stream_close(d);
}

// ---- nn::codec::video
// Result Initialize(), Finalize(): nothing to open on the host
static void ov_video_init(Cpu *c) { ret_x(c, 0); }

// Result Initialize<C>Decoder(...) in every form: the decoder type, the picture size and, for H.264, the stream's
// parameter sets (SPS / PPS, which some players give only here)
static int dec_free(uint64_t t);
static void dec_init(Cpu *c, int codec, uint64_t t, uint32_t w, uint32_t h, uint32_t in, uint32_t out,
                     const void *csd, uint64_t csd_n) {
    if (dec_free(t)) rt_log("codec: [RED] a decoder initialized again without Finalize: the old one is finalized");
    uint64_t ev = event_for(c, t);
    Dec *d = calloc(1, sizeof *d);
    if (!d) rt_fatal("codec: out of memory");
    d->codec = codec, d->key = t, d->event = ev, d->w = (uint16_t)w, d->h = (uint16_t)h;
    plat_cond_init(&d->work);
    if (csd && csd_n && csd_n < (1u << 20)) {
        d->csd = malloc((size_t)csd_n);
        if (!d->csd) rt_fatal("codec: out of memory");
        memcpy(d->csd, csd, (size_t)csd_n);
        d->csd_n = (size_t)csd_n;
    }
    lock_guest();
    for (int i = 0; i < CV_DECS && !d->id; i++)
        if (!g_dec[i]) g_dec[i] = d, d->id = (uint32_t)i + 1;
    plat_mutex_unlock(&g_mu);
    if (!d->id) rt_fatal("codec: more than %d video decoders", CV_DECS);
    d->thr = plat_thread_new_ex(worker, d, "codec video", 2u << 20);
    if (!d->thr) rt_fatal("codec: cannot start a video decoder's thread");
    ST32(t, CV_MAGIC);
    ST32(t + 4, d->id);
    kern_signal_system_event(ev);   // takes packets from the start
    int built = k_cio[codec] != CIO_CODEC_NONE && (cio_media_codecs_built() >> k_cio[codec] & 1);
    rt_log("codec: %s decoder %u (%#llx): %ux%u, input format %u, output format %u%s, %s", k_name[codec], d->id,
           (unsigned long long)t, w, h, in, out, d->csd_n ? ", with parameter sets" : "",
           built ? "on io/media" : "[RED] not in this build's io/media: black pictures");
    ret_x(c, 0);
}
// Takes the decoder of t out of the table and frees it (its thread first); 0 when t has none
static int dec_free(uint64_t t) {
    lock_guest();
    Dec *d = dec_of(t);
    if (d) {
        g_dec[d->id - 1] = NULL;
        d->quit = 1;
        plat_cond_signal(&d->work);
        for (int k = 0; k < CV_SPT; k++)   // a waiter for one of its buffers is not left waiting
            if (g_spt[k].ev && g_spt[k].want.dec == d->id) kern_signal_system_event(g_spt[k].ev), g_spt[k].ev = 0;
    }
    plat_mutex_unlock(&g_mu);
    if (!d) return 0;
    int away = kern_core_away();
    plat_thread_join(d->thr);   // a packet it decodes ends first; its pictures are dropped
    kern_core_back(&away);
    stat_line(d);
    for (int i = 0; i < d->nheld; i++) pic_free(d->held[i].pic);
    for (uint32_t k = 0; k < d->qcount; k++) free(d->q[(d->qhead + k) % CV_HOLD].data);
    free(d->csd);
    ST32(t, 0);
    event_release(t);   // after the join: the thread signalled it
    rt_log("codec: %s decoder %u finalized: %llu packets, %llu pictures", k_name[d->codec], d->id,
           (unsigned long long)d->submits, (unsigned long long)d->pictures);
    free(d);
    return 1;
}
static void dec_fini(Cpu *c, uint64_t t) {
    dec_free(t);
    ret_x(c, 0);
}

// Result Register<C>DecoderBuffer(T *, u32 index, VideoDecoderImagePoolType *, u32 image): the buffer is the
// decoder's to fill and acquirable at once
static void dec_reg(Cpu *c, uint64_t t, uint32_t i, uint64_t pool, uint32_t pidx) {
    lock_guest();
    Dec *d = dec_of(t);
    uint64_t r = 0;
    if (!d || i >= CV_BUFS) {
        r = CV_BAD;
    } else {
        __typeof__(d->buf[0]) *b = &d->buf[i];
        b->pool = pool_of(pool), b->pidx = pidx, b->reg = 1, b->filled = 0, b->gen++;
        drop_index(d->pend, &d->phead, &d->pcount, CV_BUFS, i);
        push_index(d->pend, d->phead, &d->pcount, CV_BUFS, i);
        drop_index(d->fifo, &d->fhead, &d->fcount, CV_FIFO, i);
        push_index(d->fifo, d->fhead, &d->fcount, CV_FIFO, i);
        int before = pending(d);
        fill(d, 0);
        ready(d, before, 0);
    }
    plat_mutex_unlock(&g_mu);
    if (r) rt_log("codec: [RED] Register...DecoderBuffer: index %u of an unknown decoder %#llx", i, (unsigned long long)t);
    ret_x(c, r);
}
// Result Unregister<C>DecoderBuffer(T *, u32 index): no longer acquirable, filled or waited for
static void dec_unreg(Cpu *c, uint64_t t, uint32_t i) {
    lock_guest();
    Dec *d = dec_of(t);
    if (d && i < CV_BUFS) {
        d->buf[i].reg = 0, d->buf[i].filled = 0, d->buf[i].pool = NULL, d->buf[i].gen++;
        drop_index(d->fifo, &d->fhead, &d->fcount, CV_FIFO, i);
        drop_index(d->pend, &d->phead, &d->pcount, CV_BUFS, i);
    }
    plat_mutex_unlock(&g_mu);
    ret_x(c, d && i < CV_BUFS ? 0 : CV_BAD);
}
// Result Start<C>Decoder(T *): a started decoder with room takes packets, whatever became of the signal Initialize
// gave (a player that clears it before Start and counts only later signals never sent a packet: nxnative)
static void dec_start(Cpu *c, uint64_t t) {
    lock_guest();
    Dec *d = dec_of(t);
    if (d && pending(d) < CV_READY) kern_signal_system_event(d->event);
    plat_mutex_unlock(&g_mu);
    ret_x(c, d ? 0 : CV_BAD);
}
// Result Stop / Flush<C>Decoder(T *): packets not decoded yet, pictures not given to a buffer yet and a pending end of
// stream are dropped; the decoder starts over at the next key frame. The stream is the decoder thread's: it makes a
// new one before its next packet (reopen) and drops the pictures of a packet it was decoding (epoch).
static void dec_reset(Cpu *c, uint64_t t, int stop) {
    lock_guest();
    Dec *d = dec_of(t);
    if (d) {
        for (uint32_t k = 0; k < d->qcount; k++) free(d->q[(d->qhead + k) % CV_HOLD].data);
        d->qhead = d->qcount = 0;
        for (int i = 0; i < d->nheld; i++) pic_free(d->held[i].pic);
        d->nheld = 0, d->eos_pending = 0;
        d->epoch++, d->reopen = 1;
        plat_cond_signal(&d->work);
        kern_signal_system_event(d->event);
    }
    plat_mutex_unlock(&g_mu);
    TRACE("%s decoder %#llx", stop ? "stop" : "flush", (unsigned long long)t);
    ret_x(c, 0);
}
// Result Get<C>DecoderSubmissionReadyEvent(nn::os::SystemEventType **out, T *); SDK 22: SystemEventType *(T *)
static uint64_t dec_event(uint64_t t) {
    lock_guest();
    Dec *d = dec_of(t);
    uint64_t ev = d ? d->event : 0;
    plat_mutex_unlock(&g_mu);
    return ev;
}
// Result Submit<C>DecoderInputBuffer(u64 *id, T *, const void *data, size_t size, nn::TimeSpan pts, bool end): the
// packet is copied into the decoder's queue for its thread and the call returns. A refusal (3603) is the decoder's
// defined answer, which the SDK's movie library turns into its retry code: logged plainly.
static void dec_submit(Cpu *c, uint64_t *out, uint64_t t, const uint8_t *data, uint64_t size, int64_t ts, int eos) {
    uint8_t *copy = NULL;
    if (size && size < (64u << 20) && data) {
        copy = malloc((size_t)size);
        if (!copy) rt_fatal("codec: out of memory for a %llu-byte packet", (unsigned long long)size);
        memcpy(copy, data, (size_t)size);
    } else {
        size = 0;
    }
    lock_guest();
    Dec *d = dec_of(t);
    uint64_t r = 0;
    if (!d) {
        r = CV_BAD;
    } else if (pending(d) >= CV_HOLD) {
        r = CV_BUSY;
        kern_clear_system_event(d->event);
        TRACE("%s decoder %u: busy, %d pictures waiting for a released buffer, %u packets to decode", k_name[d->codec],
              d->id, d->nheld, d->qcount + (uint32_t)d->busy);
    } else {
        __typeof__(d->q[0]) *p = &d->q[(d->qhead + d->qcount++) % CV_HOLD];
        p->data = copy, p->size = (size_t)size, p->ts = ts, p->eos = eos;
        copy = NULL;
        if (out) *out = ++d->submits;
        else d->submits++;
        hos_mark_output(out, sizeof *out);
        TRACE("%s decoder %u: packet %llu, %llu bytes at %lld ns%s", k_name[d->codec], d->id,
              (unsigned long long)d->submits, (unsigned long long)size, (long long)ts, eos ? ", end" : "");
        ready(d, 0, 1);
        plat_cond_signal(&d->work);
    }
    plat_mutex_unlock(&g_mu);
    free(copy);
    ret_x(c, r);
}
// Result Acquire<C>DecoderOutputBuffer(u32 *index, nn::gs::NativeSyncHandle *sync, T *): the oldest acquirable
// buffer and the sync handle that signals when the picture is in it
static void dec_acquire(Cpu *c, uint32_t *idx, Sync *sync, uint64_t t) {
    lock_guest();
    Dec *d = dec_of(t);
    uint64_t r = d ? 0 : CV_BAD;
    if (d && !d->fcount) {
        r = CV_NONE;
    } else if (d) {
        uint32_t i = d->fifo[d->fhead];
        d->fhead = (d->fhead + 1) % CV_FIFO, d->fcount--;
        if (idx) *idx = i;
        if (sync) *sync = (Sync){CV_SYNC, d->id, i, d->buf[i].gen};
        hos_mark_output(idx, sizeof *idx);
        hos_mark_output(sync, sizeof *sync);
        TRACE("%s decoder %u: acquire buffer %u (generation %u, %s)", k_name[d->codec], d->id, i, d->buf[i].gen,
              d->buf[i].filled ? "filled" : "waits for its picture");
    }
    plat_mutex_unlock(&g_mu);
    ret_x(c, r);
}
// void Release<C>DecoderOutputBuffer(T *, u32 index, nn::gs::NativeSyncHandle): the buffer waits for the next picture
// and is acquirable again
static void dec_release(Cpu *c, uint64_t t, uint32_t i) {
    lock_guest();
    Dec *d = dec_of(t);
    int ok = d && i < CV_BUFS && d->buf[i].reg;
    if (ok) {
        d->buf[i].gen++, d->buf[i].filled = 0;
        drop_index(d->pend, &d->phead, &d->pcount, CV_BUFS, i);   // an unfilled buffer may still wait in pend
        push_index(d->pend, d->phead, &d->pcount, CV_BUFS, i);
        push_index(d->fifo, d->fhead, &d->fcount, CV_FIFO, i);
        int before = pending(d);
        fill(d, 0);
        ready(d, before, 0);
    }
    plat_mutex_unlock(&g_mu);
    if (!ok) rt_log("codec: [RED] Release...DecoderOutputBuffer: index %u of %#llx is not registered", i,
                    (unsigned long long)t);
    TRACE("release buffer %u", i);
    ret_x(c, 0);
}
// Result Get<C>DecoderOutputBufferProperties(u16 *w, u16 *h, u16 *cw, u16 *ch, [ColorSpace *,] TimeSpan *pts,
// bool *end, T *, u32 index): the filled buffer's picture size, time and end of stream (3604 until it is filled)
static void dec_props(Cpu *c, uint16_t *w, uint16_t *h, uint16_t *cw, uint16_t *ch, uint32_t *cs, int64_t *ts,
                      uint8_t *eos, uint64_t t, uint32_t i) {
    lock_guest();
    Dec *d = dec_of(t);
    uint64_t r = !d || i >= CV_BUFS ? CV_BAD : d->buf[i].filled ? 0 : CV_NONE;
    if (!r) {
        if (w) *w = d->buf[i].w;
        if (h) *h = d->buf[i].h;
        if (cw) *cw = d->buf[i].w;
        if (ch) *ch = d->buf[i].h;
        if (ts) *ts = d->buf[i].ts;
        if (eos) *eos = (uint8_t)(d->buf[i].eos != 0);
        hos_mark_output(w, sizeof *w);
        hos_mark_output(h, sizeof *h);
        hos_mark_output(cw, sizeof *cw);
        hos_mark_output(ch, sizeof *ch);
        hos_mark_output(ts, sizeof *ts);
        hos_mark_output(eos, sizeof *eos);
    }
    plat_mutex_unlock(&g_mu);
    if (cs) *cs = 0;   // no player reads it (nxnative); the pictures carry their matrix for the RGBA read
    hos_mark_output(cs, sizeof *cs);
    ret_x(c, r);
}
static void dec_encrypted(Cpu *c) {
    LOG_ONCE("codec: [RED] an encrypted input buffer: protected streams are not served");
    ret_x(c, CV_BAD);
}

// Result Calculate<C>DecoderWorkBuffer(size_t *size, size_t *align, size_t, u16 w, u16 h) and
// CalculateDecoderImagePoolBuffer(size_t *size, size_t *align, const VideoDecoderImagePreference &, u32): the host
// keeps the pictures in its own memory, so one page each
static void ov_calc_size(Cpu *c) {
    uint64_t *size = arg_p(c, 0), *align = arg_p(c, 1);
    if (size) *size = 0x1000;
    if (align) *align = 0x1000;
    hos_mark_output(size, sizeof *size);
    hos_mark_output(align, sizeof *align);
    ret_x(c, 0);
}

// ---- image pools
// VideoDecoderImagePreference MakeDecodeImagePreference(u16 w, u16 h, VideoDecoderOutputFormat, CodecMode / tiling):
// returned through x8. The host's layout keeps the SDK's size fields (+8 width - 1, +10 height - 1, as DKB Recomp
// read them) and marks itself at +0; the pool takes either.
static void ov_make_pref(Cpu *c) {
    uint8_t *p = (uint8_t *)(uintptr_t)c->x[8];
    uint16_t w = (uint16_t)(arg_x(c, 0) - 1), h = (uint16_t)(arg_x(c, 1) - 1);
    uint32_t magic = CV_PREF, fmt = (uint32_t)arg_x(c, 2), mode = (uint32_t)arg_x(c, 3);
    if (!p) return;
    memcpy(p, &magic, 4), memcpy(p + 4, &fmt, 4), memcpy(p + 8, &w, 2), memcpy(p + 10, &h, 2), memcpy(p + 12, &mode, 4);
    hos_mark_output(p, 16);
}
// Result InitializeDecoderImagePool(pool, void *mem, size_t, const VideoDecoderImagePreference &, u32 count
// [, CodecMode])
static void ov_pool_init(Cpu *c) {
    uint64_t t = arg_x(c, 0);
    const uint8_t *pref = arg_p(c, 3);
    uint32_t n = (uint32_t)arg_x(c, 4), magic = 0, fmt = 0;
    uint16_t w = 0, h = 0;
    if (pref) {
        memcpy(&magic, pref, 4), memcpy(&w, pref + 8, 2), memcpy(&h, pref + 10, 2);
        if (magic == CV_PREF) memcpy(&fmt, pref + 4, 4);
        w++, h++;
    }
    Pool *p = calloc(1, sizeof *p);
    if (!p) rt_fatal("codec: out of memory");
    p->w = w, p->h = h, p->fmt = fmt, p->count = n ? n : 1;
    p->pic = calloc(p->count, sizeof *p->pic);
    if (!p->pic) rt_fatal("codec: out of memory");
    lock_guest();
    for (int i = 0; i < CV_POOLS && !p->id; i++)
        if (!g_pool[i]) g_pool[i] = p, p->id = (uint32_t)i + 1;
    plat_mutex_unlock(&g_mu);
    if (!p->id) rt_fatal("codec: more than %d image pools", CV_POOLS);
    ST32(t, CV_MAGIC);
    ST32(t + 4, p->id);
    LOG_ONCE("codec: image pool %ux%u, format %u, %u picture(s)%s: the host keeps the decoded pictures", w, h, fmt,
             p->count, magic == CV_PREF ? "" : " (the SDK's preference)");
    ret_x(c, 0);
}
// void / Result FinalizeDecoderImagePool(pool): a decoder still holding a buffer of it keeps the buffer, with no pool to
// write its picture into
static void ov_pool_fini(Cpu *c) {
    uint64_t t = arg_x(c, 0);
    lock_guest();
    Pool *p = pool_of(t);
    if (p) {
        for (int k = 0; k < CV_DECS; k++)
            for (int i = 0; g_dec[k] && i < CV_BUFS; i++)
                if (g_dec[k]->buf[i].pool == p) g_dec[k]->buf[i].pool = NULL;
        g_pool[p->id - 1] = NULL;
        ST32(t, 0);
    }
    plat_mutex_unlock(&g_mu);
    if (p) {
        for (uint32_t i = 0; i < p->count; i++) pic_free(p->pic[i]);
        free(p->pic);
        free(p);
    }
    ret_x(c, 0);
}
// NativeImageHandle GetDecoderImagePoolNativeImageHandle(pool, u32): the GPU route is not served
static void ov_pool_native(Cpu *c) {
    LOG_ONCE("codec: [RED] GetDecoderImagePoolNativeImageHandle: the GPU route is not served (0); the pictures are "
             "read through ReadDecoderOutputImageNv12 / Rgba");
    ret_x(c, 0);
}

// The picture of pool image i, copied (g_mu is not held while the caller converts it)
static Pic *pool_pic(uint64_t t, uint32_t i) {
    lock_guest();
    Pool *p = pool_of(t);
    const Pic *src = p && i < p->count ? p->pic[i] : NULL;
    Pic *copy = NULL;
    if (src) {
        copy = pic_new(src->w, src->h);
        copy->matrix = src->matrix, copy->full_range = src->full_range;
        memcpy(copy->nv12, src->nv12, pic_bytes(src->w, src->h));
    }
    plat_mutex_unlock(&g_mu);
    return copy;
}

// Result ReadDecoderOutputImageNv12(pool, u32 image, u16 x, u16 y, u16 w, u16 h, void *luma, size_t luma_pitch,
// size_t luma_size, void *chroma, size_t chroma_pitch, size_t chroma_size): the region, each row inside the caller's
// pitch and buffer; black (16, 128) without a picture
static void nv12_region(const Pic *s, uint32_t x0, uint32_t y0, uint32_t w, uint32_t h, uint8_t *ly, size_t yp,
                        size_t ys, uint8_t *luv, size_t uvp, size_t uvs) {
    if (!s) {
        if (ly) memset(ly, 16, ys);
        if (luv) memset(luv, 128, uvs);
        return;
    }
    uint32_t cx = x0 < s->w ? x0 : s->w, cy = y0 < s->h ? y0 : s->h;
    uint32_t rw = w < s->w - cx ? w : s->w - cx, rh = h < s->h - cy ? h : s->h - cy;
    size_t n = rw < yp ? rw : yp;
    for (uint32_t r = 0; r < rh && ly && (size_t)r * yp + n <= ys; r++)
        memcpy(ly + (size_t)r * yp, s->nv12 + (size_t)(cy + r) * s->w + cx, n);
    const uint8_t *uv = s->nv12 + (size_t)s->w * s->h;
    uint32_t uw = 2 * ((rw + 1) / 2), uh = (rh + 1) / 2, ux = 2 * (cx / 2), uy = cy / 2;
    n = uw < uvp ? uw : uvp;
    for (uint32_t r = 0; r < uh && luv && (size_t)r * uvp + n <= uvs; r++)
        memcpy(luv + (size_t)r * uvp, uv + (size_t)(uy + r) * cw2(s->w) + ux, n);
}
static void ov_read_nv12(Cpu *c) {
    uint64_t t = arg_x(c, 0);
    uint32_t i = (uint32_t)arg_x(c, 1);
    uint32_t x0 = arg_x(c, 2) & 0xffff, y0 = arg_x(c, 3) & 0xffff, w = arg_x(c, 4) & 0xffff, h = arg_x(c, 5) & 0xffff;
    uint8_t *ly = arg_p(c, 6), *luv = arg_p(c, 9);
    size_t yp = arg_x(c, 7), ys = arg_x(c, 8), uvp = arg_x(c, 10), uvs = arg_x(c, 11);
    Pic *s = pool_pic(t, i);
    nv12_region(s, x0, y0, w, h, ly, yp, ys, luv, uvp, uvs);
    hos_mark_output(ly, ys);
    hos_mark_output(luv, uvs);
    LOG_ONCE("codec: first NV12 read %ux%u (%s)", w, h, s ? "a decoded picture" : "no picture yet: black");
    TRACE("read NV12 of pool %#llx image %u: %s", (unsigned long long)t, i, s ? "a picture" : "black");
    pic_free(s);
    ret_x(c, 0);
}

// YCbCr to RGB coefficients (16.16) for a picture's matrix and range: BT.709, BT.601 or BT.2020 (unknown: by size)
typedef struct { int32_t y, rv, gu, gv, bu, yoff; } Coef;
static Coef coef_of(const Pic *p) {
    double kr = 0.299, kb = 0.114;
    int m = p->matrix;
    if (m == 2 || m == 0 || m > 14) m = p->h >= 720 ? 1 : 6;
    if (m == 1) kr = 0.2126, kb = 0.0722;
    else if (m == 9 || m == 10) kr = 0.2627, kb = 0.0593;
    double kg = 1.0 - kr - kb, ys = p->full_range ? 1.0 : 255.0 / 219.0, cs = p->full_range ? 1.0 : 255.0 / 224.0;
    Coef k;
    k.y = (int32_t)(ys * 65536 + 0.5);
    k.rv = (int32_t)(2 * (1 - kr) * cs * 65536 + 0.5);
    k.bu = (int32_t)(2 * (1 - kb) * cs * 65536 + 0.5);
    k.gu = (int32_t)(2 * kb * (1 - kb) / kg * cs * 65536 + 0.5);
    k.gv = (int32_t)(2 * kr * (1 - kr) / kg * cs * 65536 + 0.5);
    k.yoff = p->full_range ? 0 : 16;
    return k;
}
static uint8_t clamp8(int32_t v) { return (uint8_t)(v < 0 ? 0 : v > 255 ? 255 : v); }
static void rgba_region(const Pic *s, uint32_t x0, uint32_t y0, uint32_t w, uint32_t h, uint8_t *dst, size_t stride,
                        size_t size) {
    if (!dst) return;
    if (!s) {
        memset(dst, 0, size);
        return;
    }
    Coef k = coef_of(s);
    uint32_t cx = x0 < s->w ? x0 : s->w, cy = y0 < s->h ? y0 : s->h;
    uint32_t rw = w < s->w - cx ? w : s->w - cx, rh = h < s->h - cy ? h : s->h - cy;
    if (stride && rw > stride / 4) rw = (uint32_t)(stride / 4);
    const uint8_t *uv = s->nv12 + (size_t)s->w * s->h;
    for (uint32_t r = 0; r < rh && (size_t)r * stride + (size_t)rw * 4 <= size; r++) {
        const uint8_t *yl = s->nv12 + (size_t)(cy + r) * s->w;
        const uint8_t *cl = uv + (size_t)((cy + r) / 2) * cw2(s->w);
        uint8_t *o = dst + (size_t)r * stride;
        for (uint32_t x = 0; x < rw; x++) {
            uint32_t sx = cx + x;
            int32_t yy = ((int32_t)yl[sx] - k.yoff) * k.y;
            int32_t u = (int32_t)cl[2 * (sx / 2)] - 128, v = (int32_t)cl[2 * (sx / 2) + 1] - 128;
            o[4 * x] = clamp8((yy + k.rv * v + 32768) >> 16);
            o[4 * x + 1] = clamp8((yy - k.gu * u - k.gv * v + 32768) >> 16);
            o[4 * x + 2] = clamp8((yy + k.bu * u + 32768) >> 16);
            o[4 * x + 3] = 255;
        }
    }
}
// Result ReadDecoderOutputImageRgba(pool, u32 image, u16 x, u16 y, u16 w, u16 h, void *dst, size_t stride, size_t size)
static void ov_read_rgba(Cpu *c) {
    uint64_t t = arg_x(c, 0);
    uint32_t i = (uint32_t)arg_x(c, 1);
    uint32_t x0 = arg_x(c, 2) & 0xffff, y0 = arg_x(c, 3) & 0xffff, w = arg_x(c, 4) & 0xffff, h = arg_x(c, 5) & 0xffff;
    uint8_t *dst = arg_p(c, 6);
    size_t stride = arg_x(c, 7), size = arg_x(c, 8);
    Pic *s = pool_pic(t, i);
    rgba_region(s, x0, y0, w, h, dst, stride, size);
    hos_mark_output(dst, size);
    LOG_ONCE("codec: first RGBA read %ux%u (%s)", w, h, s ? "a decoded picture" : "no picture yet: transparent");
    pic_free(s);
    ret_x(c, 0);
}
// Result ReadDecoderOutputImageRgbaHdr(...): HDR pictures are not served, black
static void ov_read_rgba_hdr(Cpu *c) {
    uint8_t *dst = arg_p(c, 6);
    size_t size = arg_x(c, 8);
    LOG_ONCE("codec: [RED] ReadDecoderOutputImageRgbaHdr: HDR pictures are not served, black");
    if (dst) memset(dst, 0, size);
    hos_mark_output(dst, size);
    ret_x(c, 0);
}

// ---- nn::syncpt::sdk and nn::gs: sync point events and polls for the decoders' sync handles. Each sync point event
// object stands for a guest SystemEvent of the host's (event_for). A handle the host did not make goes to the SDK's own
// code where the SDK has it, else reads as signalled (the host has no GPU sync points to wait for).
// Result CreateSyncPointEvent(SyncPointEventType *)
static void ov_sp_create(Cpu *c) {
    uint64_t e = arg_x(c, 0);
    event_for(c, e);
    ret_x(c, 0);
}
// void InitializeMultiWaitHolder(nn::os::MultiWaitHolderType *, SyncPointEventType *): the system event's holder
static void ov_sp_holder(Cpu *c) {
    static uint64_t init;
    uint64_t holder = arg_x(c, 0), e = arg_x(c, 1);
    if (!init) init = gsym("_ZN2nn2os25InitializeMultiWaitHolderEPNS0_19MultiWaitHolderTypeEPNS0_15SystemEventTypeE");
    uint64_t ev = event_for(c, e);
    rt_call(c, init, 2, holder, ev);
}
// bool TryWaitSyncPointEvent(const SyncPointEventType *): its system event is signalled (manual clear)
static void ov_sp_trywait(Cpu *c) {
    static uint64_t tw;
    uint64_t e = arg_x(c, 0);
    if (!tw) tw = gsym("_ZN2nn2os18TryWaitSystemEventEPNS0_15SystemEventTypeE");
    uint64_t ev = event_for(c, e);
    ret_x(c, rt_call(c, tw, 1, ev) & 1);
}
// Result / void RequestSyncPointEvent(SyncPointEventType *, const SyncPointHandle &): re-armed (cleared, as the last
// request may have left it signalled); a decoder's handle fires when its buffer holds the picture, anything else at once
static void ov_sp_request(Cpu *c) {
    uint64_t e = arg_x(c, 0);
    const Sync *s = arg_p(c, 1);
    Sync want = s ? *s : (Sync){0, 0, 0, 0};
    uint64_t ev = event_for(c, e);
    kern_clear_system_event(ev);
    int now = 1;
    if (sync_ours(&want)) {
        lock_guest();
        spt_unarm(ev);
        if (!sync_reached(&want))
            for (int k = 0; k < CV_SPT && now; k++)
                if (!g_spt[k].ev) g_spt[k].ev = ev, g_spt[k].want = want, now = 0;
        plat_mutex_unlock(&g_mu);
        if (now) TRACE("sync point request for buffer %u: signalled at once", want.idx);
    } else {
        LOG_ONCE("codec: RequestSyncPointEvent with a handle the decoders did not make (%#x): signalled at once",
                 want.magic);
    }
    if (now) kern_signal_system_event(ev);
    ret_x(c, 0);
}
// void CancelSyncPointEvent(SyncPointEventType *): the request is dropped and the event cleared
static void ov_sp_cancel(Cpu *c) {
    uint64_t ev = event_for(c, arg_x(c, 0));
    lock_guest();
    spt_unarm(ev);
    plat_mutex_unlock(&g_mu);
    kern_clear_system_event(ev);
}
// void DestroySyncPointEvent(SyncPointEventType *): unarmed; the event stays bound for the next Create on the object,
// or for another object when the table is full
static void ov_sp_destroy(Cpu *c) {
    uint64_t e = arg_x(c, 0), ev = event_for(c, e);
    lock_guest();
    spt_unarm(ev);
    plat_mutex_unlock(&g_mu);
    event_release(e);
}
// bool TryWaitSyncPoint(const SyncPointHandle &) and bool nn::gs::TryWaitNativeSync(const NativeSyncHandle &): a
// decoder's handle answers from its buffer, any other goes to the SDK's own function (signalled where it has none)
static void try_wait(Cpu *c, const char *orig) {
    const Sync *s = arg_p(c, 0);
    if (s && sync_ours(s)) {
        Sync want = *s;
        lock_guest();
        int r = sync_reached(&want);
        plat_mutex_unlock(&g_mu);
        ret_x(c, (uint64_t)r);
        return;
    }
    uint64_t fn = ldr_symbol(orig);
    if (fn) {
        ret_x(c, rt_call(c, fn, 1, (uint64_t)(uintptr_t)s) & 0xff);
        return;
    }
    LOG_ONCE("codec: %s with a handle the decoders did not make and no SDK definition: signalled", orig);
    ret_x(c, 1);
}
static void ov_sp_trywait_point(Cpu *c) { try_wait(c, "_ZN2nn6syncpt3sdk16TryWaitSyncPointERKNS1_15SyncPointHandleE"); }
static void ov_gs_trywait(Cpu *c) { try_wait(c, "_ZN2nn2gs17TryWaitNativeSyncERKNS0_16NativeSyncHandleE"); }

// ---- the entry points, per codec and SDK form. Past the eight registers the guest's AAPCS64 gives each argument its
// own 8-byte stack slot (arg_x 8, 9, ...); 16-bit sizes are masked, as the guest does not extend them.
#define W16(i) ((uint32_t)(arg_x(c, i) & 0xffff))
#define CV_FAMILY(tag, codec, s_work, s_init, s_init2, s_fin, s_reg, s_unreg, s_start, s_stop, s_flush, s_ev, s_sub,     \
                  s_enc, s_acq, s_rel, s_props, s_tm, s_rm, s_ev22, s_rm19, s_props19)                                  \
    /* Initialize(T *, void *work, size_t, size_t, u16 w, u16 h, u32, input, output[, csd, size]) */                   \
    static void ov_##tag##_init(Cpu *c) {                                                                               \
        dec_init(c, codec, arg_x(c, 0), W16(4), W16(5), (uint32_t)arg_x(c, 7), (uint32_t)arg_x(c, 8),                  \
                 codec == CV_H264 ? arg_p(c, 9) : NULL, codec == CV_H264 ? arg_x(c, 10) : 0);                           \
    }                                                                                                                   \
    /* Initialize(T *, size_t, u16 w, u16 h, u32, input, output[, csd, size]) */                                       \
    static void ov_##tag##_init2(Cpu *c) {                                                                              \
        dec_init(c, codec, arg_x(c, 0), W16(2), W16(3), (uint32_t)arg_x(c, 5), (uint32_t)arg_x(c, 6),                  \
                 codec == CV_H264 ? arg_p(c, 7) : NULL, codec == CV_H264 ? arg_x(c, 8) : 0);                            \
    }                                                                                                                   \
    /* SDK 22: ...ByTransferMemory(T *, void *, size_t, size_t, u16, u16, u32, input, output, mode[, csd, size]) */    \
    static void ov_##tag##_init_tm(Cpu *c) {                                                                            \
        dec_init(c, codec, arg_x(c, 0), W16(4), W16(5), (uint32_t)arg_x(c, 7), (uint32_t)arg_x(c, 8),                  \
                 codec == CV_H264 ? arg_p(c, 10) : NULL, codec == CV_H264 ? arg_x(c, 11) : 0);                          \
    }                                                                                                                   \
    /* SDK 22: ...ByRemoteMemory(T *, size_t, u16, u16, u32, input, output, mode[, csd, size]) */                       \
    static void ov_##tag##_init_rm(Cpu *c) {                                                                            \
        dec_init(c, codec, arg_x(c, 0), W16(2), W16(3), (uint32_t)arg_x(c, 5), (uint32_t)arg_x(c, 6),                  \
                 codec == CV_H264 ? arg_p(c, 8) : NULL, codec == CV_H264 ? arg_x(c, 9) : 0);                            \
    }                                                                                                                   \
    /* SDK 19 (Mario Kart World 1.0): Initialize(T *, size_t, size_t, u16, u16, u32, input, output[, csd, size]) */     \
    static void ov_##tag##_init19(Cpu *c) {                                                                             \
        dec_init(c, codec, arg_x(c, 0), W16(3), W16(4), (uint32_t)arg_x(c, 6), (uint32_t)arg_x(c, 7),                  \
                 codec == CV_H264 ? arg_p(c, 8) : NULL, codec == CV_H264 ? arg_x(c, 9) : 0);                            \
    }                                                                                                                   \
    static void ov_##tag##_fin(Cpu *c) { dec_fini(c, arg_x(c, 0)); }                                                    \
    static void ov_##tag##_reg(Cpu *c) {                                                                                \
        dec_reg(c, arg_x(c, 0), (uint32_t)arg_x(c, 1), arg_x(c, 2), (uint32_t)arg_x(c, 3));                             \
    }                                                                                                                   \
    static void ov_##tag##_unreg(Cpu *c) { dec_unreg(c, arg_x(c, 0), (uint32_t)arg_x(c, 1)); }                          \
    static void ov_##tag##_start(Cpu *c) { dec_start(c, arg_x(c, 0)); }                                                 \
    static void ov_##tag##_stop(Cpu *c) { dec_reset(c, arg_x(c, 0), 1); }                                               \
    static void ov_##tag##_flush(Cpu *c) { dec_reset(c, arg_x(c, 0), 0); }                                              \
    static void ov_##tag##_ev(Cpu *c) {                                                                                 \
        uint64_t *out = arg_p(c, 0), ev = dec_event(arg_x(c, 1));                                                       \
        if (out) *out = ev;                                                                                             \
        hos_mark_output(out, sizeof *out);                                                                             \
        ret_x(c, ev ? 0 : CV_BAD);                                                                                      \
    }                                                                                                                   \
    static void ov_##tag##_ev22(Cpu *c) { ret_x(c, dec_event(arg_x(c, 0))); }                                          \
    static void ov_##tag##_sub(Cpu *c) {                                                                                \
        dec_submit(c, arg_p(c, 0), arg_x(c, 1), arg_p(c, 2), arg_x(c, 3), (int64_t)arg_x(c, 4),                        \
                   (int)(arg_x(c, 5) & 1));                                                                             \
    }                                                                                                                   \
    static void ov_##tag##_acq(Cpu *c) { dec_acquire(c, arg_p(c, 0), arg_p(c, 1), arg_x(c, 2)); }                       \
    static void ov_##tag##_rel(Cpu *c) { dec_release(c, arg_x(c, 0), (uint32_t)arg_x(c, 1)); }                          \
    static void ov_##tag##_props(Cpu *c) {                                                                              \
        dec_props(c, arg_p(c, 0), arg_p(c, 1), arg_p(c, 2), arg_p(c, 3), NULL, arg_p(c, 4), arg_p(c, 5), arg_x(c, 6),  \
                  (uint32_t)arg_x(c, 7));                                                                               \
    }                                                                                                                   \
    /* SDK 19: a nn::movie::ColorSpace * before the time; the index is the first stack slot */                         \
    static void ov_##tag##_props19(Cpu *c) {                                                                            \
        dec_props(c, arg_p(c, 0), arg_p(c, 1), arg_p(c, 2), arg_p(c, 3), arg_p(c, 4), arg_p(c, 5), arg_p(c, 6),        \
                  arg_x(c, 7), (uint32_t)arg_x(c, 8));                                                                  \
    }                                                                                                                   \
    HOST_OVERRIDE(s_work, ov_calc_size);                                                                                \
    HOST_OVERRIDE(s_init, ov_##tag##_init);                                                                             \
    HOST_OVERRIDE(s_init2, ov_##tag##_init2);                                                                           \
    HOST_OVERRIDE(s_tm, ov_##tag##_init_tm);                                                                            \
    HOST_OVERRIDE(s_rm, ov_##tag##_init_rm);                                                                            \
    HOST_OVERRIDE(s_rm19, ov_##tag##_init19);                                                                           \
    HOST_OVERRIDE(s_fin, ov_##tag##_fin);                                                                               \
    HOST_OVERRIDE(s_reg, ov_##tag##_reg);                                                                               \
    HOST_OVERRIDE(s_unreg, ov_##tag##_unreg);                                                                           \
    HOST_OVERRIDE(s_start, ov_##tag##_start);                                                                           \
    HOST_OVERRIDE(s_stop, ov_##tag##_stop);                                                                             \
    HOST_OVERRIDE(s_flush, ov_##tag##_flush);                                                                           \
    HOST_OVERRIDE(s_ev, ov_##tag##_ev);                                                                                 \
    HOST_OVERRIDE(s_ev22, ov_##tag##_ev22);                                                                             \
    HOST_OVERRIDE(s_sub, ov_##tag##_sub);                                                                               \
    HOST_OVERRIDE(s_enc, dec_encrypted);                                                                                \
    HOST_OVERRIDE(s_acq, ov_##tag##_acq);                                                                               \
    HOST_OVERRIDE(s_rel, ov_##tag##_rel);                                                                               \
    HOST_OVERRIDE(s_props, ov_##tag##_props);                                                                           \
    HOST_OVERRIDE(s_props19, ov_##tag##_props19);

// (CV_FAMILY_: the names of CV_NAMES are separate arguments only once expanded)
#define CV_FAMILY_(...) CV_FAMILY(__VA_ARGS__)
#define NNC "_ZN2nn5codec"
#define VF "NS0_23VideoDecoderInputFormatENS0_24VideoDecoderOutputFormatE"
#define MODE "NS0_22VideoDecoderOutputModeE"
#define GSH "NS_2gs16NativeSyncHandleE"
// The names of one codec family. T: the decoder type's mangled name ("14Vp9DecoderType"); N: the decoder's name with
// its length as it appears inside function names, given as the pieces each name needs.
#define CV_NAMES(T, Work, Init, Fin, Reg, Unreg, Start, Stop, Flush, Ev, Sub, Enc, Acq, Rel, Props, Tm, Rm)            \
    NNC Work "EPmS1_mtt", NNC Init "EPNS0_" T "EPvmmttj" VF, NNC Init "EPNS0_" T "Emttj" VF,                            \
        NNC Fin "EPNS0_" T "E", NNC Reg "EPNS0_" T "EjPNS0_25VideoDecoderImagePoolTypeEj", NNC Unreg "EPNS0_" T "Ej",  \
        NNC Start "EPNS0_" T "E", NNC Stop "EPNS0_" T "E", NNC Flush "EPNS0_" T "E",                                   \
        NNC Ev "EPPNS_2os15SystemEventTypeEPNS0_" T "E", NNC Sub "EPmPNS0_" T "EPKvmNS_8TimeSpanEb",                   \
        NNC Enc "EPmPNS0_" T "EPKNS0_18EncryptionPropertyEPKvmNS_8TimeSpanEb",                                         \
        NNC Acq "EPjP" GSH "PNS0_" T "E", NNC Rel "EPNS0_" T "Ej" GSH,                                                  \
        NNC Props "EPtS1_S1_S1_PNS_8TimeSpanEPbPNS0_" T "Ej", NNC Tm "EPNS0_" T "EPvmmttj" VF MODE,                    \
        NNC Rm "EPNS0_" T "Emttj" VF MODE, NNC Ev "EPNS0_" T "E", NNC Init "EPNS0_" T "Emmttj" VF,                      \
        NNC Props "EPtS1_S1_S1_PNS_5movie10ColorSpaceEPNS_8TimeSpanEPbPNS0_" T "Ej"

CV_FAMILY_(vp9, CV_VP9,
          CV_NAMES("14Vp9DecoderType", "29CalculateVp9DecoderWorkBuffer", "20InitializeVp9Decoder",
                   "18FinalizeVp9Decoder", "24RegisterVp9DecoderBuffer", "26UnregisterVp9DecoderBuffer",
                   "15StartVp9Decoder", "14StopVp9Decoder", "15FlushVp9Decoder", "33GetVp9DecoderSubmissionReadyEvent",
                   "27SubmitVp9DecoderInputBuffer", "36SubmitEncryptedVp9DecoderInputBuffer",
                   "29AcquireVp9DecoderOutputBuffer", "29ReleaseVp9DecoderOutputBuffer",
                   "35GetVp9DecoderOutputBufferProperties", "36InitializeVp9DecoderByTransferMemory",
                   "34InitializeVp9DecoderByRemoteMemory"))
CV_FAMILY_(vp8, CV_VP8,
          CV_NAMES("14Vp8DecoderType", "29CalculateVp8DecoderWorkBuffer", "20InitializeVp8Decoder",
                   "18FinalizeVp8Decoder", "24RegisterVp8DecoderBuffer", "26UnregisterVp8DecoderBuffer",
                   "15StartVp8Decoder", "14StopVp8Decoder", "15FlushVp8Decoder", "33GetVp8DecoderSubmissionReadyEvent",
                   "27SubmitVp8DecoderInputBuffer", "36SubmitEncryptedVp8DecoderInputBuffer",
                   "29AcquireVp8DecoderOutputBuffer", "29ReleaseVp8DecoderOutputBuffer",
                   "35GetVp8DecoderOutputBufferProperties", "36InitializeVp8DecoderByTransferMemory",
                   "34InitializeVp8DecoderByRemoteMemory"))
CV_FAMILY_(av1, CV_AV1,
          CV_NAMES("14Av1DecoderType", "29CalculateAv1DecoderWorkBuffer", "20InitializeAv1Decoder",
                   "18FinalizeAv1Decoder", "24RegisterAv1DecoderBuffer", "26UnregisterAv1DecoderBuffer",
                   "15StartAv1Decoder", "14StopAv1Decoder", "15FlushAv1Decoder", "33GetAv1DecoderSubmissionReadyEvent",
                   "27SubmitAv1DecoderInputBuffer", "36SubmitEncryptedAv1DecoderInputBuffer",
                   "29AcquireAv1DecoderOutputBuffer", "29ReleaseAv1DecoderOutputBuffer",
                   "35GetAv1DecoderOutputBufferProperties", "36InitializeAv1DecoderByTransferMemory",
                   "34InitializeAv1DecoderByRemoteMemory"))
// H.264: every Initialize form ends with the stream's parameter sets (a pointer and a size)
#define CSD "PKvm"
CV_FAMILY(h264, CV_H264,
          NNC "30CalculateH264DecoderWorkBufferEPmS1_mtt",
          NNC "21InitializeH264DecoderEPNS0_15H264DecoderTypeEPvmmttj" VF CSD,
          NNC "21InitializeH264DecoderEPNS0_15H264DecoderTypeEmttj" VF CSD,
          NNC "19FinalizeH264DecoderEPNS0_15H264DecoderTypeE",
          NNC "25RegisterH264DecoderBufferEPNS0_15H264DecoderTypeEjPNS0_25VideoDecoderImagePoolTypeEj",
          NNC "27UnregisterH264DecoderBufferEPNS0_15H264DecoderTypeEj",
          NNC "16StartH264DecoderEPNS0_15H264DecoderTypeE", NNC "15StopH264DecoderEPNS0_15H264DecoderTypeE",
          NNC "16FlushH264DecoderEPNS0_15H264DecoderTypeE",
          NNC "34GetH264DecoderSubmissionReadyEventEPPNS_2os15SystemEventTypeEPNS0_15H264DecoderTypeE",
          NNC "28SubmitH264DecoderInputBufferEPmPNS0_15H264DecoderTypeEPKvmNS_8TimeSpanEb",
          NNC "37SubmitEncryptedH264DecoderInputBufferEPmPNS0_15H264DecoderTypeEPKNS0_18EncryptionPropertyEPKvmNS_8"
              "TimeSpanEb",
          NNC "30AcquireH264DecoderOutputBufferEPjP" GSH "PNS0_15H264DecoderTypeE",
          NNC "30ReleaseH264DecoderOutputBufferEPNS0_15H264DecoderTypeEj" GSH,
          NNC "36GetH264DecoderOutputBufferPropertiesEPtS1_S1_S1_PNS_8TimeSpanEPbPNS0_15H264DecoderTypeEj",
          NNC "37InitializeH264DecoderByTransferMemoryEPNS0_15H264DecoderTypeEPvmmttj" VF MODE CSD,
          NNC "35InitializeH264DecoderByRemoteMemoryEPNS0_15H264DecoderTypeEmttj" VF MODE CSD,
          NNC "34GetH264DecoderSubmissionReadyEventEPNS0_15H264DecoderTypeE",
          NNC "21InitializeH264DecoderEPNS0_15H264DecoderTypeEmmttj" VF CSD,
          NNC "36GetH264DecoderOutputBufferPropertiesEPtS1_S1_S1_PNS_5movie10ColorSpaceEPNS_8TimeSpanEPbPNS0_15H264"
              "DecoderTypeEj")
// H.264 with an output mode before the parameter sets (Initialize with work memory, SDK 20.5): the same as
// ByTransferMemory
HOST_OVERRIDE(NNC "21InitializeH264DecoderEPNS0_15H264DecoderTypeEPvmmttj" VF MODE CSD, ov_h264_init_tm);

HOST_OVERRIDE(NNC "5video10InitializeEv", ov_video_init);
HOST_OVERRIDE(NNC "5video8FinalizeEv", ov_video_init);
HOST_OVERRIDE(NNC "25MakeDecodeImagePreferenceEttNS0_24VideoDecoderOutputFormatENS0_9CodecModeE", ov_make_pref);
HOST_OVERRIDE(NNC "25MakeDecodeImagePreferenceEttNS0_24VideoDecoderOutputFormatENS0_15ImageTilingModeE", ov_make_pref);
HOST_OVERRIDE(NNC "3sdk34MakeDecodeImagePreferenceForCompatEttNS0_24VideoDecoderOutputFormatENS0_9CodecModeE",
              ov_make_pref);
HOST_OVERRIDE(NNC "31CalculateDecoderImagePoolBufferEPmS1_RKNS0_27VideoDecoderImagePreferenceEj", ov_calc_size);
HOST_OVERRIDE(NNC "26InitializeDecoderImagePoolEPNS0_25VideoDecoderImagePoolTypeEPvmRKNS0_27VideoDecoderImage"
                  "PreferenceEjNS0_9CodecModeE", ov_pool_init);
HOST_OVERRIDE(NNC "26InitializeDecoderImagePoolEPNS0_25VideoDecoderImagePoolTypeEPvmRKNS0_27VideoDecoderImage"
                  "PreferenceEj", ov_pool_init);
HOST_OVERRIDE(NNC "24FinalizeDecoderImagePoolEPNS0_25VideoDecoderImagePoolTypeE", ov_pool_fini);
HOST_OVERRIDE(NNC "36GetDecoderImagePoolNativeImageHandleEPKNS0_25VideoDecoderImagePoolTypeEj", ov_pool_native);
HOST_OVERRIDE(NNC "26ReadDecoderOutputImageNv12EPKNS0_25VideoDecoderImagePoolTypeEjttttPvmmS4_mm", ov_read_nv12);
HOST_OVERRIDE(NNC "26ReadDecoderOutputImageRgbaEPKNS0_25VideoDecoderImagePoolTypeEjttttPvmm", ov_read_rgba);
HOST_OVERRIDE(NNC "29ReadDecoderOutputImageRgbaHdrEPKNS0_25VideoDecoderImagePoolTypeEjttttPvmm", ov_read_rgba_hdr);
HOST_OVERRIDE("_ZN2nn6syncpt3sdk20CreateSyncPointEventEPNS1_18SyncPointEventTypeE", ov_sp_create);
HOST_OVERRIDE("_ZN2nn6syncpt3sdk25InitializeMultiWaitHolderEPNS_2os19MultiWaitHolderTypeEPNS1_18SyncPointEventTypeE",
              ov_sp_holder);
HOST_OVERRIDE("_ZN2nn6syncpt3sdk21TryWaitSyncPointEventEPKNS1_18SyncPointEventTypeE", ov_sp_trywait);
HOST_OVERRIDE("_ZN2nn6syncpt3sdk21RequestSyncPointEventEPNS1_18SyncPointEventTypeERKNS1_15SyncPointHandleE",
              ov_sp_request);
HOST_OVERRIDE("_ZN2nn6syncpt3sdk20CancelSyncPointEventEPNS1_18SyncPointEventTypeE", ov_sp_cancel);
HOST_OVERRIDE("_ZN2nn6syncpt3sdk21DestroySyncPointEventEPNS1_18SyncPointEventTypeE", ov_sp_destroy);
HOST_OVERRIDE("_ZN2nn6syncpt3sdk16TryWaitSyncPointERKNS1_15SyncPointHandleE", ov_sp_trywait_point);
HOST_OVERRIDE("_ZN2nn2gs17TryWaitNativeSyncERKNS0_16NativeSyncHandleE", ov_gs_trywait);
