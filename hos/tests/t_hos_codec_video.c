// SPDX-License-Identifier: GPL-3.0-or-later
// services/ov_codec_video.c (nn::codec's video decoders on io/media) played as a game's movie player plays it: image
// pools and buffers registered, packets submitted while the submission-ready event is up, buffers acquired, waited for
// through their sync handles, read as NV12 and released, to the end of the stream. The streams are the game-free clips
// of io/media/tests/make_clips.py (CIO_MEDIA_CLIPS, else /Volumes/Working/Git/nx/cradlekit-deps/media-clips), demuxed
// with io/media; every picture is checked against the clip's reference (count, size, time, and the I420 hash where the
// decoder is a software one, which is bit-exact). The kernel's system events, the settings and the log are stand-ins.
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>

#include "ov_codec_video.c"
#include "t.h"

// ---- stand-ins for the HOS library
unsigned rt_trace;
static int quiet;
void rt_log(const char *fmt, ...) {
    if (quiet) return;
    va_list ap;
    va_start(ap, fmt);
    vprintf(fmt, ap);
    va_end(ap);
    putchar('\n');
}
void rt_fatal(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vfprintf(stderr, fmt, ap);
    va_end(ap);
    fputc('\n', stderr);
    abort();
}
const char *cfg_get(const char *name) { (void)name; return NULL; }
int kern_core_away(void) { return 0; }
void kern_core_back(int *away) { (void)away; }
void *mem_kernel_alloc(uint64_t size, uint64_t align) { (void)align; return calloc(1, size); }
uint64_t ldr_symbol(const char *name) { (void)name; return 0; }
uint64_t rt_call(Cpu *c, uint64_t fn, int n, ...) { (void)c, (void)fn, (void)n; return 0; }
// System events: a flag each (any thread signals and clears; the test polls)
static struct { uint64_t ev; int on; } g_ev[64];
static PlatMutex g_ev_mu = PLAT_MUTEX_INIT;
static int *ev_flag(uint64_t ev) {
    for (int i = 0; i < 64; i++)
        if (g_ev[i].ev == ev) return &g_ev[i].on;
    for (int i = 0; i < 64; i++)
        if (!g_ev[i].ev) {
            g_ev[i].ev = ev;
            return &g_ev[i].on;
        }
    abort();
}
void kern_bind_system_event(Cpu *c, uint64_t ev, int autoclear) {
    (void)autoclear;
    plat_mutex_lock(&g_ev_mu);
    ev_flag(ev);
    plat_mutex_unlock(&g_ev_mu);
    c->x[0] = c->x[1] = c->x[2] = 0xdead;   // as the kernel's, which leaves the handles there
}
void kern_signal_system_event(uint64_t ev) {
    plat_mutex_lock(&g_ev_mu);
    *ev_flag(ev) = 1;
    plat_mutex_unlock(&g_ev_mu);
}
void kern_clear_system_event(uint64_t ev) {
    plat_mutex_lock(&g_ev_mu);
    *ev_flag(ev) = 0;
    plat_mutex_unlock(&g_ev_mu);
}
static int ev_on(uint64_t ev) {
    plat_mutex_lock(&g_ev_mu);
    int on = *ev_flag(ev);
    plat_mutex_unlock(&g_ev_mu);
    return on;
}
// io/media's configuration (ov_movie.c's, with no renderer): the test's policy, per run
static const CioMediaCodecPolicy *g_policy;
void ov_media_configure(void) {}
static void configure(const CioMediaCodecPolicy *p, uint32_t n) {
    CioMediaConfig mc;
    memset(&mc, 0, sizeof mc);
    mc.policies = p, mc.n_policies = n;
    T_CHECK(cio_media_configure(&mc) == CIO_MEDIA_OK);
    g_policy = p;
}

// ---- calling the overrides: x0..x7, the rest on a stack of 8-byte slots, x8 the indirect result
static Cpu g_cpu;
static uint64_t g_stack[16];
static uint64_t callv(void (*fn)(Cpu *), int n, const uint64_t *a, uint64_t x8) {
    memset(&g_cpu, 0, sizeof g_cpu);
    for (int i = 0; i < n && i < 8; i++) g_cpu.x[i] = a[i];
    for (int i = 8; i < n; i++) g_stack[i - 8] = a[i];
    g_cpu.sp = (uint64_t)(uintptr_t)g_stack;
    g_cpu.x[8] = x8;
    fn(&g_cpu);
    return g_cpu.x[0];
}
#define CALL(fn, ...) callv(fn, (int)(sizeof((uint64_t[]){__VA_ARGS__}) / 8), (uint64_t[]){__VA_ARGS__}, 0)
static uint64_t P(const void *p) { return (uint64_t)(uintptr_t)p; }

// ---- the clips
static char g_dir[512];
typedef struct { int64_t pts_us; int w, h; uint64_t hash; } Ref;
static int load_ref(const char *name, Ref *out, int cap) {
    char path[600];
    snprintf(path, sizeof path, "%s/%s.ref", g_dir, name);
    FILE *f = fopen(path, "r");
    if (!f) return -1;
    int n = 0;
    long long pts;
    int w, h;
    unsigned long long hash;
    while (n < cap && fscanf(f, "%lld %d %d %llx", &pts, &w, &h, &hash) == 4) out[n++] = (Ref){pts, w, h, hash};
    fclose(f);
    return n;
}
// FNV-1a 64 of the visible picture as I420, as make_clips.py hashes it, from the NV12 a player reads
static uint64_t hash_nv12(const uint8_t *y, size_t yp, const uint8_t *uv, size_t uvp, int w, int h) {
    uint64_t hsh = 0xcbf29ce484222325ull;
#define FNV(b) (hsh = (hsh ^ (b)) * 0x100000001b3ull)
    for (int r = 0; r < h; r++)
        for (int x = 0; x < w; x++) FNV(y[(size_t)r * yp + x]);
    for (int k = 0; k < 2; k++)
        for (int r = 0; r < (h + 1) / 2; r++)
            for (int x = 0; x < (w + 1) / 2; x++) FNV(uv[(size_t)r * uvp + 2 * x + k]);
#undef FNV
    return hsh;
}

// ---- one movie through a decoder, as a player plays it
enum { NBUF = 4 };
typedef struct {
    int pictures, sizes_ok, times_ok, hashes_ok, eos, busy, black;
} Played;
typedef struct { uint8_t *data; size_t size; int64_t pts_us; } Pkt;

static void (*const k_init[CV_NCODECS])(Cpu *) = {ov_vp8_init, ov_vp9_init, ov_h264_init, ov_av1_init};
static void (*const k_sub[CV_NCODECS])(Cpu *) = {ov_vp8_sub, ov_vp9_sub, ov_h264_sub, ov_av1_sub};
static void (*const k_acq[CV_NCODECS])(Cpu *) = {ov_vp8_acq, ov_vp9_acq, ov_h264_acq, ov_av1_acq};
static void (*const k_rel[CV_NCODECS])(Cpu *) = {ov_vp8_rel, ov_vp9_rel, ov_h264_rel, ov_av1_rel};
static void (*const k_props[CV_NCODECS])(Cpu *) = {ov_vp8_props, ov_vp9_props, ov_h264_props, ov_av1_props};
static void (*const k_reg[CV_NCODECS])(Cpu *) = {ov_vp8_reg, ov_vp9_reg, ov_h264_reg, ov_av1_reg};
static void (*const k_ev[CV_NCODECS])(Cpu *) = {ov_vp8_ev, ov_vp9_ev, ov_h264_ev, ov_av1_ev};

// Waits (polls, as TryWaitSyncPoint does) for a sync handle; 0 on a timeout
static int wait_sync(const Sync *s, int ms) {
    for (int i = 0; i < ms; i++) {
        if (CALL(ov_sp_trywait_point, P(s)) & 1) return 1;
        plat_sleep_ms(1);
    }
    return 0;
}

// Plays packets (all of them, the last with the end flag) through a codec's decoder of w x h; ref (n_ref, NULL for
// none) is what each picture must be; strict: the hashes must match too. flush_at: a Flush after that many packets
// (and the stream played again from the start), -1 none.
static Played play(int codec, int w, int h, const Pkt *pk, int npk, const uint8_t *csd, size_t csd_n, const Ref *ref,
                   int n_ref, int strict) {
    Played r = {0};
    static uint8_t dec[0x400], pool[NBUF][0x20], pref[24];
    memset(dec, 0, sizeof dec);
    // pools: one picture each, as Bananza's and Mario Kart World's players make them
    callv(ov_make_pref, 4, (uint64_t[]){(uint64_t)w, (uint64_t)h, 0, 0}, P(pref));
    for (int i = 0; i < NBUF; i++) {
        memset(pool[i], 0, sizeof pool[i]);
        T_EQ_U64(CALL(ov_pool_init, P(pool[i]), 0, 0, P(pref), 1, 0), 0);
    }
    // Initialize(T *, work, size, size, w, h, refs, input, output[, csd, size]) with work memory
    T_EQ_U64(CALL(k_init[codec], P(dec), 0, 0x1000, 0, (uint64_t)w, (uint64_t)h, 4, 0, 0, P(csd), csd_n), 0);
    uint64_t ev = 0;
    T_EQ_U64(CALL(k_ev[codec], P(&ev), P(dec)), 0);
    T_CHECK(ev != 0 && ev_on(ev));
    for (int i = 0; i < NBUF; i++) T_EQ_U64(CALL(k_reg[codec], P(dec), (uint64_t)i, P(pool[i]), 0), 0);
    uint8_t *y = malloc((size_t)w * h), *uv = malloc((size_t)w * h / 2 + w);
    int next = 0, ref_i = 0;
    uint64_t t0 = plat_now_ns();
    while (!r.eos && plat_now_ns() - t0 < 60000000000ull) {
        // submit while the decoder takes packets
        while (next < npk && ev_on(ev)) {
            uint64_t id = 0;
            uint64_t res = CALL(k_sub[codec], P(&id), P(dec), P(pk[next].data), pk[next].size,
                                (uint64_t)(pk[next].pts_us * 1000), next == npk - 1);
            if (res == CV_BUSY) {
                r.busy++;
                break;
            }
            T_EQ_U64(res, 0);
            next++;
        }
        // the oldest acquirable buffer, once its picture is in
        uint32_t idx = 99;
        Sync s;
        memset(&s, 0, sizeof s);
        if (CALL(k_acq[codec], P(&idx), P(&s), P(dec)) != 0) {
            plat_sleep_ms(1);
            continue;
        }
        T_CHECK(idx < NBUF && s.magic == CV_SYNC);
        while (!wait_sync(&s, 20)) {   // more packets while it waits (a player keeps feeding)
            while (next < npk && ev_on(ev)) {
                uint64_t id = 0;
                if (CALL(k_sub[codec], P(&id), P(dec), P(pk[next].data), pk[next].size,
                         (uint64_t)(pk[next].pts_us * 1000), next == npk - 1)) break;
                next++;
            }
            if (plat_now_ns() - t0 > 60000000000ull) break;
        }
        uint16_t pw = 0, ph = 0, cw = 0, chh = 0;
        int64_t ts = -1;
        uint8_t end = 0;
        uint64_t pr = CALL(k_props[codec], P(&pw), P(&ph), P(&cw), P(&chh), P(&ts), P(&end), P(dec), idx);
        T_EQ_U64(pr, 0);
        if (pw && ph) {
            T_CHECK(pw == w && ph == h);
            CALL(ov_read_nv12, P(pool[idx]), 0, 0, 0, pw, ph, P(y), pw, (uint64_t)pw * ph, P(uv), pw,
                 (uint64_t)pw * ((ph + 1) / 2));
            uint64_t hsh = hash_nv12(y, pw, uv, pw, pw, ph);
            if (ref && ref_i < n_ref) {
                r.sizes_ok += pw == ref[ref_i].w && ph == ref[ref_i].h;
                r.times_ok += ts == ref[ref_i].pts_us * 1000;
                r.hashes_ok += hsh == ref[ref_i].hash;
                if (strict && hsh != ref[ref_i].hash && r.hashes_ok == r.pictures)   // the first one that differs
                    printf("    picture %d: hash %016llx, reference %016llx\n", r.pictures,
                           (unsigned long long)hsh, (unsigned long long)ref[ref_i].hash);
            }
            if (y[0] == 16 && y[(size_t)pw * ph - 1] == 16 && uv[0] == 128) r.black++;
            r.pictures++, ref_i++;
        }
        r.eos = end;
        CALL(k_rel[codec], P(dec), idx, 0, 0);
    }
    T_EQ_U64(next, npk);
    // the RGBA read of the last picture (a buffer still holds it): opaque
    uint8_t px[16 * 4];
    memset(px, 0, sizeof px);
    CALL(ov_read_rgba, P(pool[0]), 0, 0, 0, 16, 1, P(px), 64, sizeof px);
    T_CHECK(px[3] == 255 && px[63] == 255);
    CALL(ov_vp9_fin, P(dec));   // any family's Finalize takes any decoder
    T_EQ_U64(LD32(P(dec)), 0);
    for (int i = 0; i < NBUF; i++) CALL(ov_pool_fini, P(pool[i]));
    free(y), free(uv);
    return r;
}

// The clip's video packets (Annex B H.264 with its parameter sets apart, as nn::codec's H.264 takes them)
static int load_packets(const char *clip, Pkt *out, int cap, uint8_t **csd, size_t *csd_n, int *w, int *h) {
    char path[600];
    snprintf(path, sizeof path, "%s/%s", g_dir, clip);
    CioDemux *dm = NULL;
    if (cio_demux_open_file(path, CIO_DEMUX_ANNEXB, &dm) != CIO_MEDIA_OK) return -1;
    int vt = -1;
    for (int i = 0; i < cio_demux_track_count(dm); i++) {
        CioMediaTrack t;
        cio_demux_track(dm, i, &t);
        if (!t.is_audio && vt < 0) {
            vt = i, *w = t.width, *h = t.height;
            if (csd) {
                *csd_n = t.csd_size[0] + t.csd_size[1];
                *csd = malloc(*csd_n ? *csd_n : 1);
                if (t.csd_size[0]) memcpy(*csd, t.csd[0], t.csd_size[0]);
                if (t.csd_size[1]) memcpy(*csd + t.csd_size[0], t.csd[1], t.csd_size[1]);
            }
        }
    }
    for (int i = 0; i < cio_demux_track_count(dm); i++) cio_demux_select(dm, i, i == vt);
    int n = 0, track;
    CioMediaPacket p;
    while (n < cap && cio_demux_read(dm, &p, &track) == CIO_MEDIA_OK) {
        out[n].data = malloc(p.size);
        memcpy(out[n].data, p.data, p.size);
        out[n].size = p.size, out[n].pts_us = p.pts;
        n++;
    }
    cio_demux_close(dm);
    return n;
}

static Pkt g_pk[512];
static Ref g_ref[512];

static void run_clip(int codec, const char *clip, const char *refname, int use_csd) {
    if (!(cio_media_codecs_built() >> k_cio[codec] & 1)) {
        printf("  %s: not in this build\n", clip);
        return;
    }
    uint8_t *csd = NULL;
    size_t csd_n = 0;
    int w = 0, h = 0;
    int n = load_packets(clip, g_pk, 512, use_csd ? &csd : NULL, &csd_n, &w, &h);
    if (n <= 0) {
        printf("  %s: no clip (make_clips.py)\n", clip);
        return;
    }
    int nref = load_ref(refname, g_ref, 512);
    T_CHECK(nref > 0);
    static const CioMediaCodecPolicy sw[3] = {{CIO_CODEC_H264, {CIO_MB_SOFTWARE}, 1},
                                              {CIO_CODEC_AV1, {CIO_MB_SOFTWARE}, 1},
                                              {CIO_CODEC_VP9, {CIO_MB_LIBVPX, CIO_MB_SOFTWARE}, 2}};
    for (int pass = 0; pass < 2; pass++) {
        configure(pass ? sw : NULL, pass ? 3 : 0);
        Played r = play(codec, w, h, g_pk, n, csd, csd_n, g_ref, nref, pass);
        printf("  %-6s %-14s %s: %d of %d pictures, %d sizes, %d times, %d hashes equal, %d busy answers%s\n",
               k_name[codec], clip, pass ? "software" : "default ", r.pictures, nref, r.sizes_ok, r.times_ok,
               r.hashes_ok, r.busy, r.eos ? ", end of stream" : ", NO END");
        T_EQ_U64(r.pictures, nref);
        T_EQ_U64(r.sizes_ok, nref);
        T_EQ_U64(r.times_ok, nref);
        T_CHECK(r.eos);
        T_EQ_U64(r.black, 0);
        if (pass) T_EQ_U64(r.hashes_ok, nref);   // the software decoders are bit-exact
    }
    configure(NULL, 0);
    for (int i = 0; i < n; i++) free(g_pk[i].data);
    free(csd);
}

// VP8 is not in io/media: the decoder takes the packets and hands out a black picture for each, to the end
static void test_fail_clean(void) {
    static uint8_t fake[NBUF + 2][16];
    Pkt pk[NBUF + 2];
    for (int i = 0; i < NBUF + 2; i++) pk[i] = (Pkt){fake[i], sizeof fake[i], i * 33333};
    Played r = play(CV_VP8, 320, 180, pk, NBUF + 2, NULL, 0, NULL, 0, 0);
    printf("  VP8    (no decoder)     %d pictures, %d black%s\n", r.pictures, r.black, r.eos ? ", end of stream" : "");
    T_EQ_U64(r.pictures, NBUF + 2);
    T_EQ_U64(r.black, NBUF + 2);
    T_CHECK(r.eos);
}

// The busy answer, flush and the sync point event path on a VP9 stream: a player that never releases fills the
// decoder; a Flush empties it; a sync point event requested for an acquired buffer fires when its picture comes
static void test_protocol(void) {
    int w = 0, h = 0;
    int n = load_packets("vp9.webm", g_pk, 512, NULL, NULL, &w, &h);
    if (n <= 0 || !(cio_media_codecs_built() >> CIO_CODEC_VP9 & 1)) return;
    static uint8_t dec[0x400], pool[NBUF][0x20], pref[24], spe[0x80];
    memset(dec, 0, sizeof dec);
    callv(ov_make_pref, 4, (uint64_t[]){(uint64_t)w, (uint64_t)h, 0, 0}, P(pref));
    for (int i = 0; i < NBUF; i++) CALL(ov_pool_init, P(pool[i]), 0, 0, P(pref), 1);
    // the SDK 22 form (by remote memory: T *, size, w, h, refs, input, output, mode) and its event getter
    T_EQ_U64(CALL(ov_vp9_init_rm, P(dec), 0, (uint64_t)w, (uint64_t)h, 4, 0, 0, 0), 0);
    uint64_t ev = CALL(ov_vp9_ev22, P(dec));
    T_CHECK(ev && ev_on(ev));
    for (int i = 0; i < NBUF; i++) CALL(ov_vp9_reg, P(dec), (uint64_t)i, P(pool[i]), 0);
    CALL(ov_sp_create, P(spe));
    uint64_t spev = event_for(&g_cpu, P(spe));
    uint32_t idx = 99;
    Sync s;
    memset(&s, 0, sizeof s);
    T_EQ_U64(CALL(ov_vp9_acq, P(&idx), P(&s), P(dec)), 0);
    CALL(ov_sp_request, P(spe), P(&s));
    T_CHECK(!ev_on(spev));   // no picture yet
    int took = 0, busy = 0;
    for (int i = 0; i < n && !busy; i++) {
        uint64_t id = 0, res = CALL(ov_vp9_sub, P(&id), P(dec), P(g_pk[i].data), g_pk[i].size,
                                (uint64_t)(g_pk[i].pts_us * 1000), 0);
        if (res == CV_BUSY) busy = 1;
        else took++;
        if (took == CV_READY + 2) plat_sleep_ms(200);   // let the thread decode into the buffers
    }
    printf("  VP9    protocol: %d packets taken before the decoder was busy\n", took);
    T_CHECK(busy && took >= CV_HOLD);
    T_CHECK(!ev_on(ev));   // the submission-ready event is down while it is full
    for (int i = 0; i < 2000 && !ev_on(spev); i++) plat_sleep_ms(1);
    T_CHECK(ev_on(spev));   // the requested buffer got its picture
    uint16_t pw = 0, ph = 0;
    int64_t ts = -1;
    uint8_t end = 1;
    T_EQ_U64(CALL(ov_vp9_props, P(&pw), P(&ph), 0, 0, P(&ts), P(&end), P(dec), idx), 0);
    T_CHECK(pw == w && ph == h && ts == g_pk[0].pts_us * 1000 && !end);
    // a buffer not acquired yet but filled, then a buffer index never acquired: 3604 until filled is fine; flush
    T_EQ_U64(CALL(ov_vp9_flush, P(dec)), 0);
    T_CHECK(ev_on(ev));   // empty again: takes packets
    uint64_t id = 0;
    T_EQ_U64(CALL(ov_vp9_sub, P(&id), P(dec), P(g_pk[0].data), g_pk[0].size, 0, 0), 0);
    CALL(ov_vp9_fin, P(dec));
    for (int i = 0; i < NBUF; i++) CALL(ov_pool_fini, P(pool[i]));
    for (int i = 0; i < n; i++) free(g_pk[i].data);
}

// RGBA conversion of known colours (BT.601 limited: the 16..235 range to 0..255)
static void test_rgba(void) {
    Pic *p = pic_new(2, 2);
    p->matrix = 6, p->full_range = 0;
    memset(p->nv12, 235, 4);   // white
    p->nv12[4] = 128, p->nv12[5] = 128;
    uint8_t o[16];
    rgba_region(p, 0, 0, 2, 2, o, 8, sizeof o);
    T_CHECK(o[0] == 255 && o[1] == 255 && o[2] == 255 && o[3] == 255);
    memset(p->nv12, 16, 4);   // black
    rgba_region(p, 0, 0, 2, 2, o, 8, sizeof o);
    T_CHECK(o[0] == 0 && o[1] == 0 && o[2] == 0 && o[3] == 255);
    // pure red in BT.601 limited: Y 81, U 90, V 240
    memset(p->nv12, 81, 4), p->nv12[4] = 90, p->nv12[5] = 240;
    rgba_region(p, 0, 0, 2, 2, o, 8, sizeof o);
    T_CHECK(o[0] >= 250 && o[1] <= 4 && o[2] <= 4);
    pic_free(p);
}

int main(void) {
    const char *dir = getenv("CIO_MEDIA_CLIPS");
    snprintf(g_dir, sizeof g_dir, "%s", dir ? dir : "/Volumes/Working/Git/nx/cradlekit-deps/media-clips");
    quiet = !getenv("T_VERBOSE");
    printf("t_hos_codec_video: clips in %s; io/media codecs built %#x\n", g_dir, cio_media_codecs_built());
    test_rgba();
    run_clip(CV_VP9, "vp9.webm", "vp9.webm", 0);
    run_clip(CV_AV1, "av1.ivf", "av1.mp4", 0);
    run_clip(CV_H264, "h264_aac.mp4", "h264_aac.mp4", 1);
    test_fail_clean();
    test_protocol();
    return T_DONE();
}
