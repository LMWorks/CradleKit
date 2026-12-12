// SPDX-License-Identifier: GPL-3.0-or-later
// Between the window's core (window.cpp: modes, settings, focus, dirty, vsync, HDR) and its back ends
// (window_sdl.cpp, ps5/window_ps5.cpp, window_fake.cpp). Internal.
#pragma once
#include "cradleio/cio_window.h"

namespace cio::window {

struct Backend {
    int (*init)(const CioWindowConfig *cfg);       // video up; 0 when this back end cannot run
    int (*main_thread)(void);                      // macOS: run the event loop on the calling (main) thread
    int (*vk_extensions)(const char **out, int max);
    int (*vk_presentable)(VkInstance inst, VkPhysicalDevice pd, uint32_t family);
    int (*open)(void);
    VkSurfaceKHR (*surface)(VkInstance inst, VkPhysicalDevice pd, uint32_t family);
    void (*client_size)(int *w, int *h);
    int (*minimized)(void);
    // On the window thread (the core calls these through run / post).
    void (*resize)(int w, int h);                  // the client area in pixels
    void (*set_mode)(int mode, int exclusive);     // CIO_MODE_*
    int (*mode)(void);                             // the real window's mode
    void (*set_topmost)(int on);                   // fullscreen kept above other windows (non-exclusive)
    void (*run)(void (*fn)(void *), void *arg);    // on the window thread, waiting for it
    void (*post)(void (*fn)(void *), void *arg);   // on the window thread, not waiting (arg must outlive it)
    int (*hdr)(float *white, float *headroom);
    int (*monitor_size)(int *w, int *h);
    int (*desktop_size)(int *w, int *h);           // the primary display's desktop mode (cio_window_shape)
    double (*density)(void);
    void (*probe)(int what, int arg);              // 0 focus(arg), 1 escape, 2 click(arg)
    void (*close)(void);                           // cio_window_request_close
};
extern const Backend backend_sdl;
extern const Backend backend_ps5;
extern const Backend backend_fake;

// What the back ends report to the core (any thread unless noted).
const CioWindowConfig &config(void);
void focus_changed(int in);                        // window thread
void closed(void);                                 // the player closed the window
void set_refresh(double hz);
void set_dpi(unsigned dpi);
void key_f11(void);                                // window thread: F11 pressed (not a repeat)
void resized_by_hand(int w, int h);                // window thread: the player resized the windowed window
void os_mode(int fullscreen);                      // window thread: the window system entered or left fullscreen
void event_hook(const void *sdl_event);            // window thread: after the library's handling
int applied_mode(void);
void note_applied(int w, int h, int mode);

// Windows helpers the SDL back end uses (win32/window_win32.cpp; no-ops elsewhere).
double win32_refresh_hz(void *hwnd);               // exact rational rate (QueryDisplayConfig), 0 unknown
void win32_display_keepalive(void *hwnd);
int win32_blit_bgra(void *hwnd, const void *pixels, int width, int height);
void win32_to_bottom(void *hwnd);                  // behind every other window, without activating it
void win32_detach_ime(void *hwnd);                 // no IME composes over the game's window
void win32_keep_awake(int on);                     // window thread: the display and the system stay on

}  // namespace cio::window
