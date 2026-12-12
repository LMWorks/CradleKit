// SPDX-License-Identifier: GPL-3.0-or-later
// The present side of the NVN implementation that is not the back end's: the frame limit the pacer holds frames to,
// the game clocks (frame_step_*), the end of a --seconds run with its shot (rt_frame_presented), and the 60 Hz vsync
// clock of a build without a window (gfx_vsync_bind). From DKB Recomp runtime/boot.c and frame_rate.c @ 465a0f1, the
// latter from MacNativeGames games/totk/runtime/game_patches.c @ ebe621d (MIT, Copyright (c) 2026 MacNativeGames
// contributors); TotK's and Bananza's frame-rate patch sets are not carried: the game paces itself, the pacer follows
// the interval it asks for, FRAME_LIMIT (FPS_LIMIT) caps it at 60 or below.
#ifdef __PROSPERO__
#include "cradlegfx/diagnostics_ps5.h"
#endif

#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cfg.h"
#include "fs.h"
#include "gfx.h"
#include "hitch_trace.h"
#include "host.h"
#include "hot_sample.h"
#include "nvn_api.h"
#include "platform.h"
#include "ps5_stage_watch.h"

#define LIMIT_MIN_HZ 30
#define LIMIT_MAX_HZ 360
#define LIMIT_NONE (-2)   // limit_hz for unlimited; 0 is display and -1 is "not read yet"
static unsigned limit_seen;
static int limit_read;
static int limit_hz = -1;

void frame_step_init(void) { rt_log("frame rate: the game's own timing (present interval as it asks)"); }

int frame_step_realtime(void) { return 0; }

static int limit_parse(void) {
    const char *e = cfg_get("FPS_LIMIT");
    if (!e || !*e) return 60;
    if (!strcmp(e, "display")) return 0;
    if (!strcmp(e, "unlimited")) return LIMIT_NONE;
    char *end;
    long n = strtol(e, &end, 10);
    if (!*end && n >= LIMIT_MIN_HZ && n <= LIMIT_MAX_HZ) return (int)n;
    rt_log("frame rate: FPS_LIMIT=%s is not 30..360, display or unlimited; 60", e);
    return 60;
}

static void frame_limit_live(void) {
    unsigned v = cfg_version();
    if (limit_read && v == limit_seen) return;
    limit_read = 1;
    limit_seen = v;
    int hz = limit_parse();
    if (hz == limit_hz) return;
    limit_hz = hz;
    if (hz == LIMIT_NONE || hz > 60) rt_log("frame rate: the game paces itself at 60 fps at most; limit %s ignored above 60",
                                            hz == LIMIT_NONE ? "unlimited" : "above 60");
    else if (hz) rt_log("frame rate: limit %d fps", hz);
    else rt_log("frame rate: limit at the monitor's refresh rate");
}

uint64_t frame_step_cap_ns(void) {
    frame_limit_live();
    double hz = limit_hz > 0 ? limit_hz : limit_hz == 0 ? gfx_window_refresh_hz() : 60;
    if (hz < LIMIT_MIN_HZ) hz = 60;   // display rate unknown (no window yet)
    if (hz > 60) hz = 60;
    return (uint64_t)(1e9 / hz + 0.5);
}

double frame_step_limit_hz(void) {
    if (limit_hz < 0) return limit_hz == LIMIT_NONE ? 60 : 0;
    double r = limit_hz ? limit_hz : gfx_window_refresh_hz();
    if (r < LIMIT_MIN_HZ) r = 60;
    return r > 60 ? 60 : r;
}

// ---- TRACE=perf lines
static uint64_t win_t0, win_frames, win_hist[4];   // win_hist: frames by present interval 1, 2, 3+ ([0] unused)

// Charge completed calls to the current present interval, by guest thread.
typedef struct {
    uint64_t sum[NV_PERF_GROUPS][NV_PERF_COLUMNS];
    unsigned calls[NV_PERF_GROUPS];
    uint32_t thread;
    uint64_t entry;
} NvPerfRow;

typedef struct {
    uint64_t start, ns, ticket;
    uint32_t thread;
    unsigned group;
} NvPerfSpan;

enum { NV_PERF_THREADS = 16, NV_PERF_SPANS = 128 };
static PlatMutex nv_perf_mu = PLAT_MUTEX_INIT;
static NvPerfRow nv_perf_rows[NV_PERF_THREADS + 1];
static NvPerfSpan nv_perf_spans[NV_PERF_SPANS];
static unsigned nv_perf_used, nv_perf_count, nv_perf_dropped;

void nvn_perf_record(unsigned group, const uint64_t ns[NV_PERF_COLUMNS], uint64_t start, uint64_t ticket) {
    uint64_t entry;
    uint32_t thread = kern_thread_identity(&entry);
    plat_mutex_lock(&nv_perf_mu);
    unsigned i = 0;
    while (i < nv_perf_used && nv_perf_rows[i].thread != thread) ++i;
    NvPerfRow *row = &nv_perf_rows[i];
    if (i == nv_perf_used && i < NV_PERF_THREADS) {
        row->thread = thread, row->entry = entry;
        ++nv_perf_used;
    }
    ++row->calls[group];
    for (unsigned k = 0; k < NV_PERF_COLUMNS; ++k) row->sum[group][k] += ns[k];
    if (start) {
        const uint64_t duration = group == NV_PERF_SUBMIT ? ns[3] : ns[0];
        if (nv_perf_count < NV_PERF_SPANS) nv_perf_spans[nv_perf_count++] = (NvPerfSpan){start, duration, ticket, thread, group};
        else ++nv_perf_dropped;
    }
    plat_mutex_unlock(&nv_perf_mu);
}

static void nvn_perf_frame(uint64_t slot, int interval) {
    static uint64_t frame, previous, previous_slot;
    NvPerfRow rows[NV_PERF_THREADS + 1];
    NvPerfSpan spans[NV_PERF_SPANS];
    const uint64_t now = plat_now_ns();
    uint64_t entry;
    const uint32_t presenter = kern_thread_identity(&entry);
    plat_mutex_lock(&nv_perf_mu);
    unsigned count = nv_perf_used;
    memcpy(rows, nv_perf_rows, count * sizeof *rows);
    memset(nv_perf_rows, 0, count * sizeof *rows);
    if (count == NV_PERF_THREADS) {
        rows[count] = nv_perf_rows[count];
        memset(&nv_perf_rows[count++], 0, sizeof *rows);
    }
    const unsigned n = nv_perf_count, dropped = nv_perf_dropped;
    memcpy(spans, nv_perf_spans, n * sizeof *spans);
    nv_perf_used = nv_perf_count = nv_perf_dropped = 0;
    plat_mutex_unlock(&nv_perf_mu);

    ++frame;
    rt_log("nvn: perf frame %llu: presenter %#x entry %#llx interval %d wall %.3f ms slot %.3f ms",
           (unsigned long long)frame, presenter, (unsigned long long)entry, interval, previous ? (now - previous) / 1e6 : 0,
           previous_slot && slot >= previous_slot ? (slot - previous_slot) / 1e6 : 0);
    previous = now, previous_slot = slot;
    static const char *const groups[] = {"submit", "sync", "acquire", "present", "wsi", "pace"};
    char line[1536];
    size_t used = 0;
    for (unsigned i = 0; i < count; ++i) {
        for (unsigned g = 0; g < NV_PERF_GROUPS; ++g) {
            if (!rows[i].calls[g]) continue;
            if (sizeof line - used < 200) {
                rt_log("nvn: perf frame %llu activity%s", (unsigned long long)frame, line);
                used = 0;
            }
            const uint64_t *v = rows[i].sum[g];
            used += (size_t)snprintf(line + used, sizeof line - used, " %s,%s%#x,%#llx,%u,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f",
                                     groups[g], i == NV_PERF_THREADS ? "overflow:" : "", rows[i].thread,
                                     (unsigned long long)rows[i].entry, rows[i].calls[g],
                                     v[0] / 1e6, v[1] / 1e6, v[2] / 1e6, v[3] / 1e6, v[4] / 1e6, v[5] / 1e6);
        }
    }
    if (used) rt_log("nvn: perf frame %llu activity%s", (unsigned long long)frame, line);
    used = 0;
    for (unsigned i = 0; i < n; ++i) {
        if (sizeof line - used < 120) {
            rt_log("nvn: perf frame %llu timeline%s", (unsigned long long)frame, line);
            used = 0;
        }
        const NvPerfSpan *span = &spans[i];
        const int64_t from = span->start >= now ? (int64_t)(span->start - now) : -(int64_t)(now - span->start);
        used += (size_t)snprintf(line + used, sizeof line - used, " %s,%#x,%lld,%llu,%llu", groups[span->group],
                                 span->thread, (long long)(from / 1000), (unsigned long long)(span->ns / 1000),
                                 (unsigned long long)span->ticket);
    }
    if (used) rt_log("nvn: perf frame %llu timeline%s", (unsigned long long)frame, line);
    if (dropped) rt_log("nvn: perf frame %llu timeline dropped %u", (unsigned long long)frame, dropped);
}

static void speed_report(uint64_t now, int interval) {
    if (!win_t0) {
        win_t0 = now;
        return;
    }
    win_frames++;
    win_hist[interval < 1 ? 1 : interval > 3 ? 3 : interval]++;
    if (win_frames < 120) return;
    double wall = (double)(now - win_t0) * 1e-9;
    rt_log("fps: %llu frames in %.3f s (%.1f fps); interval 1/2/3+ %llu/%llu/%llu", (unsigned long long)win_frames,
           wall, (double)win_frames / wall, (unsigned long long)win_hist[1], (unsigned long long)win_hist[2],
           (unsigned long long)win_hist[3]);
    {   // per frame: the submits' lock wait, walk and core time; nvnSyncWait's blocked time
        extern _Atomic uint64_t nvn_perf_submit_ns, nvn_perf_walk_ns, nvn_perf_lock_ns, nvn_perf_submits, nvn_perf_sync_ns,
            nvn_perf_syncs;
        const double fr = (double)win_frames;
        rt_log("fps: per frame %.1f submits (lock %.2f ms, walk %.2f ms, core %.2f ms), %.1f sync waits %.2f ms",
               atomic_exchange_explicit(&nvn_perf_submits, 0, memory_order_relaxed) / fr,
               atomic_exchange_explicit(&nvn_perf_lock_ns, 0, memory_order_relaxed) / 1e6 / fr,
               atomic_exchange_explicit(&nvn_perf_walk_ns, 0, memory_order_relaxed) / 1e6 / fr,
               atomic_exchange_explicit(&nvn_perf_submit_ns, 0, memory_order_relaxed) / 1e6 / fr,
               atomic_exchange_explicit(&nvn_perf_syncs, 0, memory_order_relaxed) / fr,
               atomic_exchange_explicit(&nvn_perf_sync_ns, 0, memory_order_relaxed) / 1e6 / fr);
    }
    win_t0 = now;
    win_frames = 0;
    memset(win_hist, 0, sizeof win_hist);
}

static _Atomic int64_t world_us = -1;
static _Atomic uint64_t game_us;   // game time since the first present (frame_step_ticks)

int64_t frame_step_world_us(void) { return atomic_load_explicit(&world_us, memory_order_relaxed); }
uint64_t frame_step_ticks(void) { return atomic_load_explicit(&game_us, memory_order_relaxed) * 60 / 1000000; }

void frame_step_present(uint64_t display_ns, int interval) {
    frame_limit_live();
    uint64_t step = (uint64_t)((interval > 0 ? interval : 1) * 1e6 / 60.0 + 0.5);
    atomic_store_explicit(&game_us, atomic_load_explicit(&game_us, memory_order_relaxed) + step, memory_order_relaxed);
    int64_t w = atomic_load_explicit(&world_us, memory_order_relaxed);
    if (w < 0) {
        rt_log("frame step: world clock starts at the first present, %.2f s after the guest started",
               rt_guest_start_ns ? (kern_now_ns() - rt_guest_start_ns) / 1e9 : 0.0);
        atomic_store_explicit(&world_us, 0, memory_order_relaxed);
    } else {
        atomic_store_explicit(&world_us, w + (int64_t)step, memory_order_relaxed);
    }
    if (rt_trace & RT_TRACE_PERF) {
        nvn_perf_frame(display_ns, interval);
        speed_report(display_ns, interval);
    }
    engine_ue_present();   // core/engine_ue.c: Unreal's console variables the settings ask for
}

// ---- --seconds S and shots
// The presented texture t as 8-bit RGBA, box-filtered to ow x oh (the full size when they are its own), into out.
// Returns 0, reading nothing, for a format it does not convert. 8-bit RGBA and BGRA are taken as they are; RGB10A2
// (NVN_FORMAT_RGB10A2, an A2B10G10R10 image: red in the low 10 bits) has its codes taken as display values. A test
// tool's picture, to compare runs with each other. alpha: keep an 8-bit image's alpha (--shot did), else every pixel is
// opaque.
// The window's crop of the presented texture (nvnWindowSetCrop; 0 sizes: the whole texture): what the screen shows,
// and what the shots take (AI: The Somnium Files draws 1280x720 into a 1920x1080 texture and crops it)
static int present_crop[4];
void rt_present_crop(const int crop[4]) { memcpy(present_crop, crop, sizeof present_crop); }
static void crop_of(const tex_t *t, uint32_t *cx, uint32_t *cy, uint32_t *cw, uint32_t *ch) {
    uint32_t w = t->d.width, h = t->d.height;
    int x = present_crop[0], y = present_crop[1], cwi = present_crop[2], chi = present_crop[3];
    if (cwi <= 0 || chi <= 0 || x < 0 || y < 0 || (uint32_t)(x + cwi) > w || (uint32_t)(y + chi) > h) x = y = 0, cwi = (int)w, chi = (int)h;
    *cx = (uint32_t)x, *cy = (uint32_t)y, *cw = (uint32_t)cwi, *ch = (uint32_t)chi;
}

static int shot_pixels(const tex_t *t, uint32_t ow, uint32_t oh, uint8_t *out, int alpha) {
    int fmt = t->d.format;
    int bgra = fmt == NVN_FORMAT_BGRA8 || fmt == NVN_FORMAT_BGRA8_SRGB, rgb10 = fmt == NVN_FORMAT_RGB10A2;
    if (!bgra && !rgb10 && fmt != NVN_FORMAT_RGBA8 && fmt != NVN_FORMAT_RGBA8_SRGB) return 0;
    uint32_t w = t->d.width, h = t->d.height;
    uint8_t *px = malloc(4ull * w * h);
    if (!px) rt_fatal("boot: out of memory for the shot");
    view_t view;
    memset(&view, 0, sizeof view);
    NVNcopyRegion r = {.width = (int)w, .height = (int)h, .depth = 1};
    if (gfx_replay_async()) gfx_backend()->finish();   // the presented frame may still be queued for the replay
    gfx_backend()->read_texels(t, &view, &r, px, 4ull * w, 4ull * w * h);
    static float lut[1024];   // a 10-bit code to what is averaged: code / 1023
    if (rgb10 && lut[1023] != 1.0f)
        for (int i = 0; i < 1024; i++) lut[i] = (float)i / 1023.0f;
    uint32_t cx, cy, cw, ch;
    crop_of(t, &cx, &cy, &cw, &ch);
    for (uint32_t y = 0; y < oh; y++)
        for (uint32_t x = 0; x < ow; x++) {
            uint32_t x0 = cx + x * cw / ow, x1 = cx + (x + 1) * cw / ow, y0 = cy + y * ch / oh, y1 = cy + (y + 1) * ch / oh;
            if (x1 <= x0) x1 = x0 + 1;
            if (y1 <= y0) y1 = y0 + 1;
            uint8_t *o = out + 4ull * (y * ow + x);
            uint32_t k = 0;
            if (rgb10) {
                float s[3] = {0, 0, 0};
                for (uint32_t sy = y0; sy < y1; sy++)
                    for (uint32_t sx = x0; sx < x1; sx++, k++) {
                        uint32_t v;
                        memcpy(&v, px + 4ull * (sy * (uint64_t)w + sx), 4);
                        s[0] += lut[v & 0x3ff], s[1] += lut[v >> 10 & 0x3ff], s[2] += lut[v >> 20 & 0x3ff];
                    }
                for (int c = 0; c < 3; c++) s[c] /= (float)k;
                for (int c = 0; c < 3; c++) o[c] = (uint8_t)(s[c] * 255.0f + 0.5f);
            } else {
                uint32_t sum[4] = {0};
                for (uint32_t sy = y0; sy < y1; sy++)
                    for (uint32_t sx = x0; sx < x1; sx++, k++)
                        for (int c = 0; c < 4; c++) sum[c] += px[4ull * (sy * (uint64_t)w + sx) + (uint32_t)c];
                for (int c = 0; c < 3; c++) o[c] = (uint8_t)(sum[bgra ? 2 - c : c] / k);
                o[3] = alpha ? (uint8_t)(sum[3] / k) : 255;
                continue;
            }
            o[3] = 255;
        }
    free(px);
    return 1;
}

static void save_shot(const tex_t *t, const char *path) {
    uint32_t cx, cy, w, h;
    crop_of(t, &cx, &cy, &w, &h);
    (void)cx, (void)cy;
    uint8_t *px = malloc(4ull * w * h);
    if (!px) rt_fatal("boot: out of memory for the shot");
    if (!shot_pixels(t, w, h, px, 1))
        rt_fatal("boot: --shot supports 8-bit RGBA and BGRA and RGB10A2 targets, the presented texture has NVN format %#x",
                 t->d.format);
    rt_write_png(path, px, w, h);
    free(px);
    rt_logf("boot: shot %s (%ux%u)\n", path, w, h);
}

// SHOTS=lo-hi:step [SHOTS_DIR=dir]: every step-th present in [lo, hi] saved as <dir>/f<n>.png (n the
// present), box-filtered to 480x270; SHOTS=w<lo>-<hi>:<step> takes them by world-clock seconds instead, the first
// present at or after each step (full size with SHOTS_FULL=1), for finding short glitches. Pipeline builds stay asynchronous, so the
// pictures show what a player sees. The presented formats shot_pixels converts are saved; another gets one line.
static void series_shot(const tex_t *t, uint64_t n) {
    static int parsed;
    static unsigned long long lo, hi, step, next;
    static const char *dir;
    static int full, world;
    if (!parsed) {
        full = cfg_get("SHOTS_FULL") != NULL;
        const char *e = cfg_get("SHOTS");
        double wl, wh, ws;
        if (e && e[0] == 'w' && sscanf(e + 1, "%lf-%lf:%lf", &wl, &wh, &ws) == 3 && wl >= 0 && wh >= wl && ws > 0) {
            unsigned long long st = (unsigned long long)(ws * 1e6);
            if (st > 0)
                world = 1, lo = (unsigned long long)(wl * 1e6), hi = (unsigned long long)(wh * 1e6), step = st, next = lo;
            else hi = 0;
        } else if (!e || sscanf(e, "%llu-%llu:%llu", &lo, &hi, &step) != 3 || !step) hi = 0;
        dir = cfg_get("SHOTS_DIR") ? cfg_get("SHOTS_DIR") : ".";
        if (hi) plat_file_mkdir_p(dir);
        parsed = 1;
    }
    if (world) {   // the first present at or after each step of the world clock
        int64_t w = frame_step_world_us();
        if (w < 0 || (unsigned long long)w < next || next > hi) return;
        while (next <= (unsigned long long)w) next += step;
    } else if (n < lo || n > hi || (n - lo) % step) {
        return;
    }
    uint32_t cx, cy, cw, ch;
    crop_of(t, &cx, &cy, &cw, &ch);
    uint32_t ow = full ? cw : 480, oh = full ? ch : 270;
    uint8_t *out = malloc(4ull * ow * oh);
    if (!out) rt_fatal("boot: out of memory for a SHOTS frame");
    if (!shot_pixels(t, ow, oh, out, 0)) {   // a format shot_pixels does not convert: said once, no file
        static int told;
        if (!told++)
            rt_log("boot: SHOTS: the presented texture has NVN format %#x, which the shots do not convert; none "
                   "is saved", t->d.format);
        free(out);
        return;
    }
    char path[PLAT_PATH_MAX];
    snprintf(path, sizeof path, "%s/f%05llu.png", dir, (unsigned long long)n);
    rt_write_png(path, out, ow, oh);
    free(out);
}

// The last presented texture as 8-bit RGBA, box-filtered to w x h, into out (the NVN capture, cap_dkb.c); with out NULL
// only its size into fw, fh. 0 when nothing was presented yet or shot_pixels does not convert its format.
static const tex_t *volatile last_presented;
int rt_present_rgba(uint8_t *out, uint32_t w, uint32_t h, uint32_t *fw, uint32_t *fh) {
    const tex_t *t = last_presented;
    if (!t) return 0;
    if (fw) *fw = t->d.width;
    if (fh) *fh = t->d.height;
    return out ? shot_pixels(t, w, h, out, 0) : 1;
}


#ifdef __PROSPERO__
static VkResult stage_wait_displayed(uint64_t target, uint64_t *shown) {
    HITCH("flip_wait_begin", "stage_wait_displayed", target, 0);
    const VkResult result = cg_ps5_wait_displayed(target, shown);
    HITCH("flip_wait_end", "stage_wait_displayed", *shown, (uint32_t)result);
    return result;
}
#endif

// A --seconds run ends at the first present after the world clock (game time since the save's first frame,
// frame_step_world_us) passed S seconds, so a run covers the same game time at any frame rate; any other frame is
// counted by the back end only.
void rt_frame_presented(const tex_t *t, uint64_t n) {
#ifdef __PROSPERO__
    const uint64_t target = ps5_stage_present_cap();
    uint64_t displayed = 0;
    if (ps5_stage_need_first_flip()) {
        const VkResult result = stage_wait_displayed(1, &displayed);
        if (result != VK_SUCCESS) {
            rt_log("[RED] boot: VideoOut failed before the first flip was confirmed (%d)", (int)result);
            plat_exit(EXIT_FAILURE);
        }
        ps5_stage_displayed(displayed);
    }
#endif
    hos_hot_frame(n);
    const RtConfig *cfg = rt_config();
    {   // the kernel's per-present diagnosis: it starts the stall watchdog (STALL_DUMP) after the first frames and feeds
        // it the last present's time, and closes the frame's core wait counters (CORE_DIAG)
        static uint64_t last_ns;
        const uint64_t now = kern_now_ns();
        kern_core_diag_frame(n, last_ns ? now - last_ns : 0);
        last_ns = now;
    }
    last_presented = t;
    series_shot(t, n);
    hos_cap_presented(n);
    int64_t w = cfg->seconds ? frame_step_world_us() : -1;
    int stop = w >= 0 && (double)w >= cfg->seconds * 1e6;
#ifdef __PROSPERO__
    if (displayed < target) {
        const VkResult result = stage_wait_displayed(target, &displayed);
        if (result != VK_SUCCESS) {
            rt_log("[RED] boot: VideoOut failed before flip %llu was confirmed (%d)",
                   (unsigned long long)target, (int)result);
            plat_exit(EXIT_FAILURE);
        }
        ps5_stage_displayed(displayed);
    }
    stop |= target && displayed >= target;
    if (stop) ps5_stage_exit_started();
    if (stop && target) {
        const VkResult result = cg_ps5_finish_display(1);
        if (result != VK_SUCCESS || displayed < target) {
            rt_log("[RED] boot: final VideoOut verdict failed (displayed %llu, target %llu, status %d)",
                   (unsigned long long)displayed, (unsigned long long)target, (int)result);
            plat_exit(EXIT_FAILURE);
        }
        rt_log("boot: final VideoOut drain passed");
    }
#endif
    if (!stop || !kern_begin_exit()) return;
    if (cfg->shot) save_shot(t, cfg->shot);
    GfxStats g = gfx_stats();
    rt_logf("boot: frames %llu presented (nvn calls %llu, distinct %llu, unimplemented %llu, validation errors %llu, "
           "shader failures %llu, draws skipped %llu)\n", (unsigned long long)g.frames,
           (unsigned long long)g.nvn_calls, (unsigned long long)g.nvn_distinct, (unsigned long long)g.unimplemented,
           (unsigned long long)g.validation_errors, (unsigned long long)g.shader_failures,
           (unsigned long long)g.draws_skipped);
    rt_stats_line();
    if (rt_trace & RT_TRACE_HOSTCALL) hostfn_report();   // which host functions the run leaned on
    fflush(stdout);
    fflush(stderr);
    fs_save_flush();
    gfx_backend()->save();   // the pipeline cache and keys; nothing on a back end without a device
    hos_run_exit_hooks();
    fflush(stderr);
    gfx_exit_release();
#ifdef __PROSPERO__
    if (target)
        rt_log("boot: scripted exit after %llu displayed presents (flip %llu)",
               (unsigned long long)target, (unsigned long long)displayed);
#endif
    plat_exit(0);
}


// ---- the vsync clock without a window: a host thread signals the display's vsync event at 60 Hz. A window back end
// that has its own clock replaces this (strong definition).
static uint64_t vsync_event;
static void vsync_main(void *arg) {
    (void)arg;
    uint64_t next = plat_now_ns();
    for (;;) {
        next += 1000000000ull / 60;
        uint64_t now = plat_now_ns();
        if (next > now) plat_sleep_ms((uint32_t)((next - now) / 1000000));
        else next = now;
        kern_signal_system_event(__atomic_load_n(&vsync_event, __ATOMIC_ACQUIRE));
    }
}

__attribute__((weak)) void gfx_vsync_bind(uint64_t system_event) {
    if (__atomic_exchange_n(&vsync_event, system_event, __ATOMIC_ACQ_REL)) return;
    if (!plat_thread_new(vsync_main, NULL, "vsync")) rt_fatal("gfx: cannot start the vsync thread");
}

// The movie decoders hand decoded frames over at each present when they are linked.
__attribute__((weak)) void movie_tick(Cpu *c) { (void)c; }
