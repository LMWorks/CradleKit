// SPDX-License-Identifier: GPL-3.0-or-later
// The window's core (cio_window.h): what every back end shares. The window modes and the settings applied only on a
// change, F11's toggle, focus and its count, the swapchain's dirty mark, the exit latch, the monitor's refresh rate
// and DPI, the vsync clock, the aspect fit and the HDR format choice. From DKB Recomp runtime/gfx_window.c @ 465a0f1
// (the vsync thread, fit rect, focus; focus and vsync behaviour after MacNativeGames games/totk/runtime/frontend.m, MIT),
// gfx_window_win.c / gfx_window_sdl.c (the mode logic both back ends repeated) and Orbitals
// runtime/gfx/nvn/host/gfx_hdr.c @ c7036a4 (the HDR choice; DKB Recomp's vk_hdr.c surface pick).
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "core/cio_internal.h"
#include "cradleio/cio_input.h"
#include "window/window_int.h"

using namespace cio::window;

namespace {

CioWindowConfig g_cfg;
char g_title[256], g_app_id[128];
const Backend *g_be;
int g_inited, g_init_ok;
PlatMutex g_init_lock = PLAT_MUTEX_INIT;

volatile int32_t g_dirty, g_exit, g_focused = 1, g_focus_msgs, g_rate_mhz, g_dpi = 96;
int g_applied_w, g_applied_h, g_applied_mode, g_last_fs = 1;   // window thread
int g_first_focus_pending;                                      // window thread: defer_fullscreen

// ---- vsync
PlatMutex g_vs_lock = PLAT_MUTEX_INIT;
struct { CioVsyncFn fn; void *user; } g_vs_fn[16];
int g_vs_nfn;
volatile int32_t *g_vs_ctr[4];
int g_vs_nctr;
volatile int64_t g_ticks, g_vs_start;
int g_vs_started;

uint64_t period_ns(void) { return 1000000000ull / (uint64_t)(g_cfg.vsync_hz > 0 ? g_cfg.vsync_hz : 60); }

void vsync_main(void *) {
    plat_thread_priority(PLAT_PRIO_HIGHEST);
    uint64_t n = 0;
    for (;;) {
        uint64_t start = (uint64_t)g_vs_start, due = start + (n + 1) * period_ns(), now = plat_now_ns();
        if (now > due + 100000000ull) g_vs_start = (int64_t)(now - (n + 1) * period_ns());   // stalled: no catch-up burst
        else if (due > now) plat_wait_ns(due - now);
        n++;
        plat_xchg64(&g_ticks, (int64_t)n);
        decltype(g_vs_fn) fns;
        volatile int32_t *ctr[4];
        int nf, nc;
        plat_mutex_lock_shared(&g_vs_lock);
        nf = g_vs_nfn, nc = g_vs_nctr;
        memcpy(fns, g_vs_fn, sizeof fns);
        memcpy(ctr, g_vs_ctr, sizeof ctr);
        plat_mutex_unlock_shared(&g_vs_lock);
        for (int i = 0; i < nc; i++) plat_inc32(ctr[i]);
        for (int i = 0; i < nf; i++) fns[i].fn(fns[i].user, n);
    }
}

void vsync_ensure(void) {
    cio::Lock l(&g_vs_lock);
    if (g_vs_started) return;
    g_vs_started = 1;
    __atomic_store_n(&g_vs_start, (int64_t)plat_now_ns(), __ATOMIC_RELEASE);
    if (!plat_thread_spawn(vsync_main, NULL, "vsync", 0)) cio::fatal("window: cannot start the vsync thread");
}

// ---- modes (window thread)

void set_mode(int mode) {
    if (mode) g_last_fs = mode;
    cio_input_cursor_suspend(1);
    g_be->set_mode(mode, g_cfg.fullscreen_exclusive);
    if (g_be->set_topmost && !g_cfg.background) g_be->set_topmost(mode == CIO_MODE_FULLSCREEN && !g_cfg.fullscreen_exclusive);
    cio_input_cursor_suspend(0);
}

struct Apply { int w, h, mode; };
PlatMutex g_apply_lock = PLAT_MUTEX_INIT;
Apply g_apply_pending;
void apply_on_thread(void *) {
    Apply a;
    {
        cio::Lock l(&g_apply_lock);
        a = g_apply_pending;
    }
    int size_changed = a.w != g_applied_w || a.h != g_applied_h, mode_changed = a.mode != g_applied_mode;
    g_applied_w = a.w, g_applied_h = a.h, g_applied_mode = a.mode;
    if (size_changed && g_be->mode() == CIO_MODE_WINDOWED) g_be->resize(a.w, a.h);
    else if (size_changed) g_be->set_mode(CIO_MODE_WINDOWED, 0), g_be->resize(a.w, a.h), set_mode(a.mode);
    if (mode_changed) set_mode(a.mode);
}

void toggle_on_thread(void *) {
    // the real window decides, so a mode forced by the configuration cannot stick F11
    int cur = g_be->mode() ? (g_applied_mode ? g_applied_mode : 1) : 0, mode = cur ? 0 : g_last_fs;
    set_mode(mode);
    g_applied_mode = mode;
    if (g_cfg.on_mode) g_cfg.on_mode(g_cfg.user, mode);
}

}  // namespace

namespace cio::window {

const CioWindowConfig &config(void) { return g_cfg; }

void focus_changed(int in) {
    plat_xchg32(&g_focused, in);
    plat_inc32(&g_focus_msgs);
    cio::log("window: %s the focus", in ? "gained" : "lost");
    if (g_applied_mode == CIO_MODE_FULLSCREEN && !g_cfg.fullscreen_exclusive && g_be->mode() && g_be->set_topmost &&
        !g_cfg.background)
        g_be->set_topmost(in);   // fullscreen is topmost only while the game has the focus
    if (in && g_first_focus_pending) {
        g_first_focus_pending = 0;
        if (g_applied_mode && !g_be->mode()) set_mode(g_applied_mode);
    }
    if (g_cfg.on_focus) g_cfg.on_focus(g_cfg.user, in);
}

void closed(void) {
    cio::log("window: closed by the player");
    if (g_cfg.on_close) g_cfg.on_close(g_cfg.user);
}

void set_refresh(double hz) {
    int32_t mhz = (int32_t)(hz * 1000 + 0.5);
    if (plat_xchg32(&g_rate_mhz, mhz) != mhz) cio::log("window: monitor refresh rate %.3f Hz", hz);
}

void set_dpi(unsigned dpi) {
    if ((unsigned)plat_xchg32(&g_dpi, (int32_t)dpi) != dpi) cio::log("window: DPI %u (%u%%)", dpi, dpi * 100u / 96);
}

void key_f11(void) { toggle_on_thread(NULL); }

// The window system changed the mode itself (macOS's green button or Ctrl+Cmd+F, a window manager's key): the
// application saves it as an F11. Our own changes record the mode before their events arrive, so they are not reported.
void os_mode(int fullscreen) {
    int mode = fullscreen ? (g_applied_mode ? g_applied_mode : g_last_fs) : CIO_MODE_WINDOWED;
    if (mode == g_applied_mode) return;
    cio::log("window: %s fullscreen by the window system", fullscreen ? "entered" : "left");
    if (mode) g_last_fs = mode;
    g_applied_mode = mode;
    if (g_cfg.on_mode) g_cfg.on_mode(g_cfg.user, mode);
}

void resized_by_hand(int w, int h) {
    if (g_cfg.on_resize) g_cfg.on_resize(g_cfg.user, w, h);
}

void event_hook(const void *e) {
    if (g_cfg.event) g_cfg.event(g_cfg.user, e);
}

int applied_mode(void) { return g_applied_mode; }

void note_applied(int w, int h, int mode) {
    g_applied_w = w, g_applied_h = h, g_applied_mode = mode;
    if (mode) g_last_fs = mode;
    g_first_focus_pending = mode && g_cfg.defer_fullscreen && !g_cfg.background;
}

}  // namespace cio::window

extern "C" {

int cio_window_init(const CioWindowConfig *cfg) {
    cio::Lock l(&g_init_lock);
    if (g_inited) return g_init_ok;
    g_inited = 1;
    g_cfg = cfg ? *cfg : CioWindowConfig{};
    cio::copy_str(g_title, sizeof g_title, g_cfg.title ? g_cfg.title : "CradleKit");
    cio::copy_str(g_app_id, sizeof g_app_id, g_cfg.app_id);
    g_cfg.title = g_title;
    g_cfg.icon_rgba = NULL;   // (the caller's pixels need not outlive the call: the back end copies them at open)
    if (cfg && cfg->icon_rgba && cfg->icon_w > 0 && cfg->icon_h > 0 && cfg->icon_w <= 1024 && cfg->icon_h <= 1024) {
        size_t n = (size_t)cfg->icon_w * (size_t)cfg->icon_h * 4;
        if (uint8_t *p = (uint8_t *)malloc(n)) memcpy(p, cfg->icon_rgba, n), g_cfg.icon_rgba = p;
    }
    g_cfg.app_id = g_app_id[0] ? g_app_id : NULL;
    if (g_cfg.width < 320 || g_cfg.height < 200) g_cfg.width = 1280, g_cfg.height = 720;
    if (!g_cfg.vsync_hz) g_cfg.vsync_hz = 60;
    int be = g_cfg.backend ? g_cfg.backend : CIO_SDL ? CIO_WINDOW_SDL : CIO_WINDOW_PS5;
    g_be = be == CIO_WINDOW_FAKE ? &backend_fake : be == CIO_WINDOW_PS5 ? &backend_ps5 : &backend_sdl;
    g_applied_w = g_cfg.width, g_applied_h = g_cfg.height, g_applied_mode = g_cfg.mode;
    if (g_cfg.mode) g_last_fs = g_cfg.mode;
    g_init_ok = g_be->init(&g_cfg);
    return g_init_ok;
}

int cio_window_main_thread(void) { return g_be && g_be->main_thread ? g_be->main_thread() : 0; }

int cio_window_vk_extensions(const char **out, int max) { return g_init_ok ? g_be->vk_extensions(out, max) : 0; }
int cio_window_vk_presentable(VkInstance i, VkPhysicalDevice pd, uint32_t f) { return g_init_ok && g_be->vk_presentable(i, pd, f); }

int cio_window_open(void) {
    if (!g_init_ok || cio_window_exiting()) return 0;
    int ok = g_be->open();
    vsync_ensure();
    return ok;
}

VkSurfaceKHR cio_window_surface(VkInstance inst, VkPhysicalDevice pd, uint32_t family) {
    return g_init_ok && !cio_window_exiting() ? g_be->surface(inst, pd, family) : VK_NULL_HANDLE;
}

void cio_window_size(int *w, int *h) {
    *w = *h = 0;
    if (g_init_ok) g_be->client_size(w, h);
}

int cio_window_minimized(void) { return g_init_ok && g_be->minimized(); }

namespace {
struct Size { int w, h; };
void resize_on_thread(void *arg) {
    Size *s = (Size *)arg;
    g_be->resize(s->w, s->h);
}
}  // namespace

void cio_window_resize(int w, int h) {
    if (!g_init_ok || cio_window_exiting()) return;
    Size s = {w, h};
    g_be->run(resize_on_thread, &s);
    cio_window_mark_dirty();
}

void cio_window_apply(int w, int h, int mode) {
    if (!g_init_ok) return;
    {
        cio::Lock l(&g_apply_lock);
        g_apply_pending = Apply{w, h, mode};
    }
    g_be->post(apply_on_thread, NULL);
}

void cio_window_toggle_mode(void) {
    if (g_init_ok) g_be->post(toggle_on_thread, NULL);
}

int cio_window_mode(void) { return g_init_ok ? g_be->mode() : 0; }
void cio_window_request_close(void) {
    if (g_init_ok) g_be->close();
}

int cio_window_monitor_size(int *w, int *h) { return g_init_ok && g_be->monitor_size(w, h); }

int cio_window_shape(int *w, int *h) {
    if (!g_cfg.mode || g_cfg.headless) {
        *w = g_cfg.width, *h = g_cfg.height;
        return *h > 0;
    }
    return g_init_ok && g_be->desktop_size && g_be->desktop_size(w, h);
}

double cio_window_refresh_hz(void) { return plat_cas32(&g_rate_mhz, 0, 0) / 1000.0; }
unsigned cio_window_dpi(void) { return (unsigned)plat_cas32(&g_dpi, 0, 0); }
double cio_window_density(void) { return g_init_ok && g_be->density ? g_be->density() : 1.0; }

void cio_window_mark_dirty(void) { plat_xchg32(&g_dirty, 1); }
int cio_window_dirty(void) { return plat_cas32(&g_dirty, 0, 0) != 0; }
int cio_window_take_dirty(void) { return plat_xchg32(&g_dirty, 0); }
int cio_window_focused(void) { return plat_cas32(&g_focused, 0, 0); }
unsigned cio_window_focus_messages(void) { return (unsigned)plat_cas32(&g_focus_msgs, 0, 0); }
int cio_window_exit_begin(void) { return plat_cas32(&g_exit, 1, 0) == 0; }
int cio_window_exiting(void) { return plat_cas32(&g_exit, 0, 0) != 0; }

int cio_window_hdr(float *white, float *headroom) {
    *white = *headroom = 0;
    return g_init_ok && g_be->hdr ? g_be->hdr(white, headroom) : -1;
}

void cio_window_vsync_bind(CioVsyncFn fn, void *user) {
    {
        cio::Lock l(&g_vs_lock);
        for (int i = 0; i < g_vs_nfn; i++)
            if (g_vs_fn[i].fn == fn && g_vs_fn[i].user == user) return;
        if (g_vs_nfn == 16) cio::fatal("window: more than 16 vsync callbacks");
        g_vs_fn[g_vs_nfn].fn = fn, g_vs_fn[g_vs_nfn].user = user, g_vs_nfn++;
    }
    vsync_ensure();
}

void cio_window_vsync_bind_counter(volatile int32_t *counter) {
    {
        cio::Lock l(&g_vs_lock);
        if (g_vs_nctr == 4) cio::fatal("window: more than 4 vsync counters");
        g_vs_ctr[g_vs_nctr++] = counter;
    }
    vsync_ensure();
}

uint64_t cio_window_vsync_ticks(void) { return (uint64_t)plat_cas64(&g_ticks, 0, 0); }
uint64_t cio_window_vsync_time_ns(uint64_t tick) { return (uint64_t)__atomic_load_n(&g_vs_start, __ATOMIC_ACQUIRE) + tick * period_ns(); }

void cio_fit_rect(int cw, int ch, int dw, int dh, int stretch, int out[4]) {
    out[0] = out[1] = 0, out[2] = dw, out[3] = dh;
    if (cw <= 0 || ch <= 0 || stretch) return;
    if ((int64_t)dw * ch > (int64_t)dh * cw) out[2] = (int)(((int64_t)dh * cw + ch / 2) / ch);   // wider: pillarbox
    else out[3] = (int)(((int64_t)dw * ch + cw / 2) / cw);                                        // taller: letterbox
    // A side of the window's parity keeps the two bars equal; a picture one pixel short of the window fills it
    out[2] += (dw - out[2]) & 1, out[3] += (dh - out[3]) & 1;
    out[0] = (dw - out[2]) / 2, out[1] = (dh - out[3]) / 2;
}

void cio_window_probe_focus(int in) {
    if (g_init_ok && g_be->probe) g_be->probe(0, in);
}
void cio_window_probe_escape(void) {
    if (g_init_ok && g_be->probe) g_be->probe(1, 0);
}
int cio_window_probe_click(int where) {
    if (!g_init_ok || !g_be->probe || (where == 2 && g_be != &backend_fake && g_be != &backend_sdl)) return 0;
    if (where == 2 && g_be == &backend_sdl) return 0;   // SDL reports no activation by a title bar click
    g_be->probe(2, where);
    return 1;
}

// ---- HDR choice

enum { NITS_SCRGB_ONE = 80, WHITE_DEFAULT = 203, PEAK_DEFAULT = 1000 };   // scRGB 1.0; BT.2408 paper white

int cio_hdr_pick(const VkSurfaceFormatKHR *f, uint32_t n, const CioHdrPolicy *p, VkSurfaceFormatKHR *out, CioHdrChoice *c) {
    CioHdrChoice r = {};
    r.white_nits = p->display == 1 && p->sdr_white > 0 ? p->sdr_white : (float)WHITE_DEFAULT;
    r.peak_nits = p->display == 1 && p->sdr_white > 0 && p->headroom > 1 ? p->sdr_white * p->headroom : (float)PEAK_DEFAULT;
    if (r.peak_nits > 10000) r.peak_nits = 10000;
    if (r.peak_nits < r.white_nits) r.peak_nits = r.white_nits;
    int found = -1, kind = CIO_HDR_SDR;
    if (p->has_colorspace && p->mode != CIO_HDR_OFF && !(p->mode == CIO_HDR_AUTO && p->display == 0)) {
        for (int pass = 0; pass < 2 && found < 0; pass++)   // A2B10G10R10 first, as the game's RGB10A2 window
            for (uint32_t i = 0; i < n && found < 0; i++)
                if (f[i].colorSpace == VK_COLOR_SPACE_HDR10_ST2084_EXT &&
                    f[i].format == (pass ? VK_FORMAT_A2R10G10B10_UNORM_PACK32 : VK_FORMAT_A2B10G10R10_UNORM_PACK32))
                    found = (int)i, kind = CIO_HDR_HDR10;
        for (uint32_t i = 0; p->allow_scrgb && i < n && found < 0; i++)
            if (f[i].colorSpace == VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT && f[i].format == VK_FORMAT_R16G16B16A16_SFLOAT)
                found = (int)i, kind = CIO_HDR_SCRGB;
    }
    r.capable = found >= 0;
    if (found >= 0 && p->wait_for_game && !p->game_asked) {
        found = -1, kind = CIO_HDR_SDR;
        r.why = "SDR until the game asks for the display's HDR status (the display can show HDR)";
    } else if (found >= 0) r.why = kind == CIO_HDR_HDR10 ? "HDR10 (PQ, Rec. 2020)" : "scRGB (extended sRGB, linear)";
    else if (p->mode == CIO_HDR_OFF) r.why = "SDR: HDR is off";
    else if (!p->has_colorspace) r.why = "SDR: no VK_EXT_swapchain_colorspace";
    else if (p->mode == CIO_HDR_AUTO && p->display == 0) r.why = "SDR: the display is not in HDR";
    else r.why = "SDR: the display offers no HDR format (Windows: \"Use HDR\" in the display settings; Linux: a "
                 "Wayland compositor with colour management and HDR on)";
    r.kind = kind;
    if (c) *c = r;
    if (found < 0) return 0;
    *out = f[found];
    return 1;
}

void cio_hdr_metadata(float peak, float white, VkHdrMetadataEXT *m) {
    *m = VkHdrMetadataEXT{};
    m->sType = VK_STRUCTURE_TYPE_HDR_METADATA_EXT;
    m->displayPrimaryRed = {0.708f, 0.292f};
    m->displayPrimaryGreen = {0.170f, 0.797f};
    m->displayPrimaryBlue = {0.131f, 0.046f};
    m->whitePoint = {0.3127f, 0.3290f};
    m->maxLuminance = peak, m->minLuminance = 0.0f;
    m->maxContentLightLevel = peak, m->maxFrameAverageLightLevel = white;
}

}  // extern "C"
