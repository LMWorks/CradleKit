// SPDX-License-Identifier: GPL-3.0-or-later
// Adapted from DKB Recomp runtime/boot.c @ 465a0f1, which came from MacNativeGames games/totk/runtime/loader.c (lines
// 456-477) and services.c (lines 219-235) @ b75be8cf (MIT, Copyright (c) 2026 MacNativeGames contributors) and LAS
// Recomp runtime/main.c (lines 16-35, 141-159) @ da35b83 (MIT, Copyright (c) 2026 Peiikai).
// The boot driver: the guest main thread runs the game's own nn::init::Start with three host callbacks, the second of
// which runs DT_INIT of every module in load order; Start then calls nnMain. --boot logs two checkpoints on the way and
// ends at the first nvnBootstrapLoader call (the graphics side reports it through rt_boot_event):
//   SetFocusHandlingMode   every module's constructor flag reads 2 by then
//   nvnBootstrapLoader     the graphics bring-up; logs the run statistics, exits 0
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cfg.h"
#include "fs.h"
#include "gfx.h"
#include "host.h"
#include "hot_sample.h"
#include "cradlehos/hos.h"
#include "ov.h"
#include "platform.h"
#include "cradleio/cio_audio.h"
#include "cradleio/cio_window.h"

// nn::init::Start as the SDK's version has it: (thread, arguments, loader_ready, module_inits, module_finis) in newer
// SDKs; (thread, arguments, loader_ready, module_inits) in older ones (SDK 7.3: Raging Loop's sdk), which run the
// first after nnosInitialize and the second after nninitStartup, right before nnMain, and quick-exit when nnMain
// returns.
#define SYM_INIT_START "_ZN2nn4init5StartEmmPFvvES2_S2_"
#define SYM_INIT_START2 "_ZN2nn4init5StartEmmPFvvES2_"
#define CTOR_DONE 2                      // a module's constructor flag after its DT_INIT ran the init_array

static volatile int32_t inits_done, checkpoint_seen;
uint64_t rt_guest_start_ns;

static const RtLoaded *module_named(const char *name) {
    for (int i = 0; i < ldr_count(); i++)
        if (!strcmp(ldr_module(i)->name, name)) return ldr_module(i);
    rt_fatal("boot: module %s is not loaded", name);
}

static uint32_t ctor_state(const RtLoaded *m) { return LD32(m->ctor_flag); }

static const char *caller(const Cpu *c, char *buf, int n) { return ldr_describe(c->x[30] - 4, buf, n); }

// main.npdm META: the main thread's priority (+0xE), core (+0xF) and stack size (+0x1C); kernel.c builds the main
// thread from them. hos_game names the values of its own build (0: not checked), so another npdm is another build.
// ACI0 (META +0x70) gives the program id.
uint64_t rt_application_id;
static int npdm_prio = 44, npdm_core = 0;
static uint32_t npdm_stack = 0x100000;
void boot_main_thread_params(int *prio, int *core, uint32_t *stack) { *prio = npdm_prio, *core = npdm_core, *stack = npdm_stack; }

static void check_npdm(void) {
    size_t n;
    uint8_t *npdm = ldr_read_verified(rt_config()->exefs, "main.npdm", &n);
    if (n < 0x80 || memcmp(npdm, "META", 4)) rt_fatal("boot: main.npdm has no META header");
    uint32_t stack, aci;
    memcpy(&stack, npdm + 0x1C, 4);
    memcpy(&aci, npdm + 0x70, 4);
    int prio = npdm[0xE], core = npdm[0xF];
    if (aci <= n && n - aci >= 0x18 && !memcmp(npdm + aci, "ACI0", 4)) memcpy(&rt_application_id, npdm + aci + 0x10, 8);
    free(npdm);
    if ((hos_game.main_priority && prio != hos_game.main_priority) || (hos_game.main_core && core != hos_game.main_core) ||
        (hos_game.main_stack && stack != hos_game.main_stack))
        rt_fatal("boot: main.npdm asks for priority %d, core %d, stack %#x; this build is for %d, %d, %#x", prio, core,
                 stack, hos_game.main_priority, hos_game.main_core, hos_game.main_stack);
    npdm_prio = prio, npdm_core = core, npdm_stack = stack;
    rt_log("boot: main.npdm: program %016llx, main thread priority %d, core %d, stack %#x",
           (unsigned long long)rt_application_id, prio, core, stack);
}

// ---- the three callbacks of nn::init::Start (rtld's job on hardware)
static void cb_loader_ready(Cpu *c) {
    (void)c;
    rt_log("boot: rtld callback: modules linked");
}

// DT_INIT registers the module with musl (__nnmusl_init_dso) and runs its init_array; the constructor flag reads 2
// afterwards (MacNativeGames loader.c:458-462).
// The init_array size hos_game gives module name, 0 when it gives none.
static uint64_t expected_entries(const char *name) {
    for (int k = 0; k < hos_game.module_count; k++)
        if (!strcmp(hos_game.modules[k].name, name)) return hos_game.modules[k].init_array;
    return 0;
}

static void cb_module_inits(Cpu *c) {
    if (plat_cas32(&inits_done, 0, 0)) rt_fatal("boot: module constructors requested twice");
    for (int k = 0; k < hos_game.module_count; k++) module_named(hos_game.modules[k].name);
    // Load order (main, subsdk*, sdk), as rtld runs them.
    for (int k = 0; k < ldr_count(); k++) {
        const RtLoaded *m = ldr_module(k);
        uint64_t entries = m->init_array_size / 8, want = expected_entries(m->name);
        if (!m->init) rt_fatal("boot: %s has no DT_INIT", m->name);
        rt_log("boot: ENTER %s DT_INIT (%llu init_array entries)", m->name, (unsigned long long)entries);
        rt_call(c, m->init, 0);
        uint32_t state = ctor_state(m);
        rt_logf("boot: DT_INIT %s state=%u (%llu)\n", m->name, state, (unsigned long long)entries);
        if (state != CTOR_DONE) rt_fatal("boot: %s DT_INIT left its constructor flag at %u, not 2", m->name, state);
        hos_musl_clock_hooks(m->name);   // the SDK's constructors may have set musl's clock pointers to its stubs
        if (want && entries != want)
            rt_fatal("boot: %s has %llu init_array entries, this game version has %llu", m->name, (unsigned long long)entries,
                     (unsigned long long)want);
    }
    engine_ue_startup();
    plat_xchg32(&inits_done, 1);
}

static void cb_module_finis(Cpu *c) {
    char lr[128];
    rt_fatal("boot: the game asked for module finalizers (from %s): the guest exited", caller(c, lr, sizeof lr));
}

// ---- checkpoints (host.h)
void rt_stats_line(void) {
    RtStats s = rt_stats();
    rt_logf("boot: passed (%llu SVCs, %llu threads, %llu host calls)\n", (unsigned long long)s.svcs,
           (unsigned long long)s.threads, (unsigned long long)s.host_calls);
}

void rt_boot_event(const char *what, Cpu *c, const char *detail) {
    char at[128];
    caller(c, at, sizeof at);
    if (!strcmp(what, "checkpoint")) {
        if (!plat_cas32(&inits_done, 0, 0)) rt_fatal("boot: checkpoint %s before DT_INIT", detail);
        for (int i = 0; i < ldr_count(); i++)
            if (ctor_state(ldr_module(i)) != CTOR_DONE)
                rt_fatal("boot: checkpoint %s: %s constructor flag reads %u", detail, ldr_module(i)->name,
                         ctor_state(ldr_module(i)));
        plat_xchg32(&checkpoint_seen, 1);
        rt_logf("boot: checkpoint %s from %s\n", detail, at);
        return;
    }
    if (!strcmp(what, "nvn")) {
        if (!plat_cas32(&checkpoint_seen, 0, 0)) rt_log("boot: first NVN call before the SetFocusHandlingMode checkpoint");
        rt_logf("boot: first NVN call nvnBootstrapLoader(\"%s\") from %s\n", detail, at);
        if (rt_config()->seconds) return;   // --seconds: the run goes on into the world
        if (!kern_begin_exit()) return;
        if (rt_trace & RT_TRACE_HOSTCALL) hostfn_report();
        rt_stats_line();
        hos_run_exit_hooks();
        gfx_exit_release();
        fflush(stdout);
        fflush(stderr);
        plat_exit(0);
    }
    rt_fatal("boot: unknown boot event %s (%s) from %s", what, detail ? detail : "", at);
}

// ---- PNG files
// A PNG with stored (uncompressed) deflate blocks: no compression library, and the shots are only read by tools.
static uint32_t crc32_update(uint32_t crc, const uint8_t *p, size_t n) {
    static uint32_t table[256];
    if (!table[1])
        for (uint32_t i = 0; i < 256; i++) {
            uint32_t c = i;
            for (int k = 0; k < 8; k++) c = c & 1 ? 0xEDB88320u ^ (c >> 1) : c >> 1;
            table[i] = c;
        }
    for (size_t i = 0; i < n; i++) crc = table[(crc ^ p[i]) & 0xFF] ^ (crc >> 8);
    return crc;
}

static void png_chunk(FILE *f, const char *type, const uint8_t *data, uint32_t n) {
    uint8_t hdr[8] = {(uint8_t)(n >> 24), (uint8_t)(n >> 16), (uint8_t)(n >> 8), (uint8_t)n};
    memcpy(hdr + 4, type, 4);
    uint32_t crc = crc32_update(crc32_update(~0u, hdr + 4, 4), data, n) ^ ~0u;
    uint8_t tail[4] = {(uint8_t)(crc >> 24), (uint8_t)(crc >> 16), (uint8_t)(crc >> 8), (uint8_t)crc};
    fwrite(hdr, 1, 8, f);
    if (n) fwrite(data, 1, n, f);
    fwrite(tail, 1, 4, f);
}

void rt_write_png(const char *path, const uint8_t *rgba, uint32_t w, uint32_t h) {
    uint64_t row = 1 + 4ull * w, raw_n = row * h;
    uint8_t *raw = malloc(raw_n);
    if (!raw) rt_fatal("boot: out of memory for the shot");
    for (uint32_t y = 0; y < h; y++) {
        raw[y * row] = 0;   // filter: none
        memcpy(raw + y * row + 1, rgba + 4ull * w * y, 4ull * w);
    }
    uint64_t blocks = (raw_n + 65534) / 65535;
    uint8_t *z = malloc(2 + raw_n + 5 * blocks + 4);
    if (!z) rt_fatal("boot: out of memory for the shot");
    uint64_t zn = 0;
    z[zn++] = 0x78, z[zn++] = 0x01;
    uint32_t a = 1, b = 0;
    for (uint64_t off = 0; off < raw_n; off += 65535) {
        uint32_t k = raw_n - off > 65535 ? 65535 : (uint32_t)(raw_n - off);
        z[zn++] = off + k >= raw_n;
        z[zn++] = (uint8_t)k, z[zn++] = (uint8_t)(k >> 8), z[zn++] = (uint8_t)~k, z[zn++] = (uint8_t)(~k >> 8);
        memcpy(z + zn, raw + off, k);
        zn += k;
        for (uint32_t i = 0; i < k; i++) a = (a + raw[off + i]) % 65521, b = (b + a) % 65521;
    }
    uint32_t ad = b << 16 | a;
    z[zn++] = (uint8_t)(ad >> 24), z[zn++] = (uint8_t)(ad >> 16), z[zn++] = (uint8_t)(ad >> 8), z[zn++] = (uint8_t)ad;
    FILE *f = fopen(path, "wb");
    if (!f) rt_fatal("boot: cannot write %s", path);
    static const uint8_t sig[8] = {0x89, 'P', 'N', 'G', 13, 10, 26, 10};
    uint8_t ihdr[13] = {(uint8_t)(w >> 24), (uint8_t)(w >> 16), (uint8_t)(w >> 8), (uint8_t)w,
                        (uint8_t)(h >> 24), (uint8_t)(h >> 16), (uint8_t)(h >> 8), (uint8_t)h, 8, 6, 0, 0, 0};
    fwrite(sig, 1, 8, f);
    png_chunk(f, "IHDR", ihdr, 13);
    png_chunk(f, "IDAT", z, (uint32_t)zn);
    png_chunk(f, "IEND", NULL, 0);
    if (fclose(f)) rt_fatal("boot: cannot write %s", path);
    free(z);
    free(raw);
}

// ---- steps 9-14
static uint64_t cb_addr[3];

static void guest_main(Cpu *c) {
    uint32_t handle = kern_main_thread(&c);
    uint64_t start = ldr_symbol(SYM_INIT_START), start2 = start ? 0 : ldr_symbol(SYM_INIT_START2);
    if (!start && !start2) rt_fatal("boot: neither %s nor %s is exported", SYM_INIT_START, SYM_INIT_START2);
    char d[128];
    rt_log("boot: ENTER nn::init::Start at %s (%d callbacks), main thread %#x",
           ldr_describe(start ? start : start2, d, sizeof d), start ? 3 : 2, handle);
    // nn::init::Start(main thread handle, arguments region, loader_ready, module_inits[, module_finis])
    if (start) rt_call(c, start, 5, (uint64_t)handle, (uint64_t)0, cb_addr[0], cb_addr[1], cb_addr[2]);
    else rt_call(c, start2, 4, (uint64_t)handle, (uint64_t)0, cb_addr[0], cb_addr[1]);
    rt_fatal("boot: nn::init::Start returned");
}

static void boot_main(void) {
    check_npdm();
    ldr_load(rt_config()->exefs);
    rt_patches_init();
    cb_addr[0] = hostfn_register("<rtld loader_ready>", cb_loader_ready);
    cb_addr[1] = hostfn_register("<rtld module_inits>", cb_module_inits);
    cb_addr[2] = hostfn_register("<rtld module_finis>", cb_module_finis);
    hostfn_seal();
    hos_hot_init();
    rt_log("boot: guest starts %llu ms after process start", (unsigned long long)(plat_process_uptime_ns() / 1000000));
    rt_guest_start_ns = kern_now_ns();
    kern_run_on_guest_main(guest_main);
    rt_fatal("boot: the guest main thread ended");
}

#ifdef __APPLE__
static void boot_thread(void *arg) {
    (void)arg;
    boot_main();
}
#endif

// Whether this run draws into a window: the graphics core's (hos/nvn/gfx_core.c; CORE_WINDOW=0 draws offscreen), and
// none without a GPU (GPU=null, CORE_DEVICE=none)
int rt_window_wanted(void) {
    const char *gpu = rt_config()->gpu, *dev = cfg_get("CORE_DEVICE"), *w = cfg_get("CORE_WINDOW");
    if ((gpu && !strcmp(gpu, "null")) || (dev && !strcmp(dev, "none"))) return 0;
    return !(w && !strcmp(w, "0"));
}

// ---- the window's settings (cfg.c: WINDOW_SIZE, WINDOW_MODE, WINDOW_DISPLAY), saved in the player's store when F11
// or a resize by hand changes them
static int parse_size(const char *s, int *w, int *h) {
    char *end;
    long a = s ? strtol(s, &end, 10) : 0;
    if (!s || (*end != 'x' && *end != 'X')) return 0;
    long b = strtol(end + 1, &end, 10);
    if (*end || a < 320 || b < 200 || a > 16384 || b > 16384) return 0;
    *w = (int)a, *h = (int)b;
    return 1;
}

static void window_mode_changed(void *user, int mode) {
    (void)user;
    cfg_store_put("WINDOW_MODE", mode ? "fullscreen" : "window");
}

// A resize by hand comes many times while the player drags: the last size is written when the window loses the focus
// or closes, and at the exit (hos_on_exit).
static PlatMutex size_lock = PLAT_MUTEX_INIT;
static int size_w, size_h;
static void window_size_flush(void) {
    plat_mutex_lock(&size_lock);
    int w = size_w, h = size_h;
    size_w = size_h = 0;
    plat_mutex_unlock(&size_lock);
    if (!w) return;
    char v[32];
    snprintf(v, sizeof v, "%dx%d", w, h);
    cfg_store_put("WINDOW_SIZE", v);
}

static void window_resized(void *user, int w, int h) {
    (void)user;
    if (w < 320 || h < 200) return;
    plat_mutex_lock(&size_lock);
    size_w = w, size_h = h;
    plat_mutex_unlock(&size_lock);
}

// Focus: io/input releases what the keyboard and mouse held (their key-ups go to the other window) and, with
// PAD_BACKGROUND=0, ignores the controllers until the focus comes back; audio goes silent with MUTE_BACKGROUND=1. The
// game's own focus state follows only with ASSUME_FOCUS=0 (services/ov_system.c says why it stays in focus by default),
// and then it is told through its applet message, as a Switch tells it.
static void window_focus(void *user, int in) {
    (void)user;
    cio_audio_set_background_mute(cfg_bool("MUTE_BACKGROUND"));
    cio_audio_set_focus(in);
    if (oe_set_focus(in)) oe_push_message(OE_MSG_FOCUS_STATE_CHANGED);
    if (!in) window_size_flush();
}

// The player closed the window (the close button, Cmd-Q): end the process the way ExitProcess does (kernel/svc.c):
// saves written, the exit hooks run, logs flushed
static void window_exit(void *user) {
    (void)user;
    oe_wait_exit();
    if (!kern_begin_exit()) return;
    rt_log("boot: the window was closed; exiting");
    window_size_flush();
    fs_save_flush();
    hos_run_exit_hooks();
    gfx_exit_release();
    fflush(NULL);
    plat_exit(0);
}

// Keep the window thread available while a guest finishes a synchronous window request.
static void window_closed(void *user) {
    if (!kern_terminating() && oe_request_exit() && !plat_thread_spawn(window_exit, user, "window exit", PLAT_STACK_DEFAULT))
        rt_fatal("boot: cannot start the window exit thread");
}

// The window's configuration from the settings
static void window_config(CioWindowConfig *wc) {
    memset(wc, 0, sizeof *wc);
    wc->title = hos_title();   // the game's name and icon (control.c)
    wc->icon_rgba = hos_icon(&wc->icon_w, &wc->icon_h);
    wc->width = 1280, wc->height = 720;
    const char *size = cfg_value("WINDOW_SIZE"), *mode = cfg_value("WINDOW_MODE");
    if (!parse_size(size, &wc->width, &wc->height) && *size) rt_log("boot: WINDOW_SIZE=%s is not WxH: 1280x720", size);
    if (!strcmp(mode, "fullscreen")) wc->mode = CIO_MODE_FULLSCREEN;
    else if (strcmp(mode, "window")) rt_log("boot: WINDOW_MODE=%s is not window or fullscreen: window", mode);
#ifdef __PROSPERO__
    wc->ps5_width = wc->width;
    wc->ps5_height = wc->height;
#endif
    wc->display = cfg_int("WINDOW_DISPLAY");
    wc->on_close = window_closed, wc->on_focus = window_focus, wc->on_mode = window_mode_changed;
    wc->on_resize = window_resized;
    cio_audio_set_background_mute(cfg_bool("MUTE_BACKGROUND"));
    hos_on_exit(window_size_flush);
    rt_log("boot: window %dx%d, %s%s", wc->width, wc->height, wc->mode ? "fullscreen" : "windowed",
           wc->display ? ", on the chosen display" : "");
}

// The window library set up with the run's window settings, when this run draws into one (rt_boot, and the capture
// replay, whose macOS main thread runs the window's events as the game's does): 1 when it started
int rt_window_start(void) {
    if (!rt_window_wanted()) return 0;
    CioWindowConfig wc;
    window_config(&wc);
    return cio_window_init(&wc);
}

void rt_boot(void) {
#ifdef __APPLE__
    // Settings are final. Install guest overrides before the loader resolves imports.
    if (gfx_vulkan_configure_import) gfx_vulkan_configure_import();
#endif
    // The window library is set up here, before the game's thread exists, so the graphics core finds it ready and the
    // player's close ends the process (window_closed); the core's own cio_window_init then returns this one's result.
    // macOS runs AppKit, and with it SDL's video and the window's events, on the process's main thread only: the boot
    // and the guest's main thread move to a thread of their own (the main thread's 16 MiB stack) and the main thread
    // runs the window's event loop until the game ends the process (as DKB Recomp and the earlier Orbitals port do).
    // Elsewhere the library runs a window thread of its own.
    if (rt_window_wanted()) {
#ifdef __APPLE__
        if (rt_window_start()) {
            if (!plat_thread_spawn(boot_thread, NULL, "game", (size_t)16 << 20)) rt_fatal("boot: cannot start the game thread");
            cio_window_main_thread();   // does not return
        }
        rt_log("boot: no window (io/window did not start): the game runs on the main thread and draws offscreen");
#else
        if (!rt_window_start()) rt_log("boot: no window (io/window did not start): the game draws offscreen");
#endif
    }
    boot_main();
}
