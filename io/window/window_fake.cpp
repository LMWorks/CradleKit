// SPDX-License-Identifier: GPL-3.0-or-later
// The fake window back end (CIO_WINDOW_FAKE): a window that exists only as state, driven by cio_window_fake_* and the
// probes, so the core's mode, settings, focus and dirty logic run in tests without a display. Work for the window
// thread runs on the caller's thread.
#include "core/cio_internal.h"
#include "cradleio/cio_input.h"
#include "window/window_int.h"

using namespace cio::window;

namespace {
int g_w, g_h, g_mode, g_min, g_topmost, g_hdr = -1, g_open;
float g_white, g_headroom;
PlatMutex g_mu = PLAT_MUTEX_INIT;

int f_init(const CioWindowConfig *c) {
    g_w = c->width, g_h = c->height;
    return 1;
}
int f_ext(const char **out, int max) {
    if (max < 1) return 0;
    out[0] = VK_KHR_SURFACE_EXTENSION_NAME;
    return 1;
}
int f_presentable(VkInstance, VkPhysicalDevice, uint32_t) { return 1; }
int f_open(void) {
    if (!g_open) {
        g_open = 1;
        const CioWindowConfig &c = config();
        note_applied(c.width, c.height, c.mode);
        if (c.mode && !(c.defer_fullscreen && !c.background) && !c.background) g_mode = c.mode;
        set_refresh(60.0);
    }
    return 1;
}
VkSurfaceKHR f_surface(VkInstance, VkPhysicalDevice, uint32_t) { return VK_NULL_HANDLE; }
void f_size(int *w, int *h) {
    cio::Lock l(&g_mu);
    *w = g_w, *h = g_h;
}
int f_min(void) { return g_min; }
void f_resize(int w, int h) {
    cio::Lock l(&g_mu);
    if (!g_mode) g_w = w, g_h = h;
}
void f_set_mode(int mode, int) {
    g_mode = mode;
    cio_window_mark_dirty();
}
int f_mode(void) { return g_mode; }
void f_topmost(int on) { g_topmost = on; }
void f_run(void (*fn)(void *), void *arg) { fn(arg); }
int f_hdr(float *w, float *h) {
    *w = g_white, *h = g_headroom;
    return g_hdr;
}
int f_monitor(int *w, int *h) {
    *w = 1920, *h = 1080;
    return 1;
}
double f_density(void) { return 1.0; }
void f_probe(int what, int arg) {
    if (what == 0) focus_changed(arg), cio_input_focus_event(arg);
    else if (what == 1) cio_input_escape_event(1, 0), cio_input_escape_event(0, 0);
    else if (arg == 0) cio_input_mouse_button(CIO_KEY_MOUSE_L, 1), cio_input_mouse_button(CIO_KEY_MOUSE_L, 0);
}
void f_close(void) { closed(); }
}  // namespace

namespace cio::window {
const Backend backend_fake = {f_init, NULL, f_ext, f_presentable, f_open, f_surface, f_size, f_min, f_resize,
                              f_set_mode, f_mode, f_topmost, f_run, f_run, f_hdr, f_monitor, f_monitor, f_density,
                              f_probe, f_close};
}

extern "C" void cio_window_fake_resize(int w, int h) {
    {
        cio::Lock l(&g_mu);
        g_w = w, g_h = h;
    }
    if (!g_mode) resized_by_hand(w, h);
    cio_window_mark_dirty();
}

extern "C" void cio_window_fake_display(double hz, unsigned dpi, int hdr, float white, float headroom) {
    set_refresh(hz);
    set_dpi(dpi);
    g_hdr = hdr, g_white = white, g_headroom = headroom;
    cio_window_mark_dirty();
}

extern "C" void cio_window_fake_minimize(int on) {
    g_min = on;
    if (!on) cio_window_mark_dirty();
}

extern "C" int cio_window_fake_topmost(void) { return g_topmost; }
