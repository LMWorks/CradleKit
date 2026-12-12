// SPDX-License-Identifier: GPL-3.0-or-later
// The SDL3 window back end (window_int.h), for Windows, Linux and macOS: the window on a thread of its own that also
// runs SDL's event loop (on macOS the process's main thread), the keyboard and mouse fed to the input component, the
// cursor capture for the mouse camera (SDL's relative mouse mode), the monitor's refresh rate, DPI and HDR state, the
// Vulkan surface. From DKB Recomp runtime/gfx_window_sdl.c and input_sdl.c @ 465a0f1 and Orbitals
// runtime/gfx/nvn/host/gfx_window_sdl.c @ c7036a4 (background and hidden windows, the HDR state), with what DKB
// Recomp's Win32 window did that SDL's did not: the window opened behind the user's windows with its taskbar button
// flashing and fullscreen deferred to the first activation, fullscreen kept above the other windows only while
// focused, the exact refresh rate, a client size kept in pixels across monitors at other scales, the IME detached
// (win32/window_win32.cpp has the Windows calls).
//
// SDL wants its video calls on the thread that initialised video, so this thread makes them all: the others hand it
// work through run (a user event and a wait) or post. Video starts before the window: the Vulkan instance asks for
// SDL's surface extensions first, the window comes with cio_window_open.
#include "core/cio_internal.h"
#if CIO_SDL
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <SDL3/SDL.h>
#include <SDL3/SDL_vulkan.h>

#include "cradleio/cio_input.h"
#include "input/input_dev.h"
#include "input/input_sdl.h"
#include "window/window_int.h"
#if defined(__APPLE__)
#include <pthread.h>   // pthread_main_np
#endif

using namespace cio::window;

namespace {

SDL_Window *g_win;
uint32_t g_ev_base;   // SDL_RegisterEvents: the user events below
enum { EV_RUN, EV_POST, EV_WAKE, EV_CLOSE, EV_COUNT };
PlatEvent g_video_ready;
PlatOnce g_ready_once = PLAT_ONCE_INIT;
#if defined(__APPLE__)
PlatOnce g_main_init_once = PLAT_ONCE_INIT;   // video_init on the main thread
#else
PlatOnce g_thread_once = PLAT_ONCE_INIT;
#endif
int g_video_ok, g_open_ok;
uint32_t g_window_tid;
volatile int32_t g_density_milli = 1000, g_cursor_pending, g_minimized;
int g_want_w, g_want_h;    // the client size in pixels the window should keep (keep_pixels_on_dpi)
float g_scale_seen;

const CioWindowConfig &cfg(void) { return config(); }

struct RunReq {
    void (*fn)(void *);
    void *arg;
    PlatEvent done;
};

void run(void (*fn)(void *), void *arg) {
    if (plat_thread_id() == g_window_tid) {
        fn(arg);
        return;
    }
    RunReq r = {fn, arg, {}};
    plat_event_init(&r.done, 1, 0);
    SDL_Event e = {};
    e.user.type = g_ev_base + EV_RUN, e.user.data1 = &r;
    if (!SDL_PushEvent(&e)) cio::fatal("window: cannot reach the window thread (%s)", SDL_GetError());
    plat_event_wait(&r.done);
}

void post(void (*fn)(void *), void *arg) {
    SDL_Event e = {};
    e.user.type = g_ev_base + EV_POST, e.user.data1 = (void *)fn, e.user.data2 = arg;
    if (!SDL_PushEvent(&e)) cio::log("window: dropped a request to the window thread (%s)", SDL_GetError());
}

void wake(int ev) {
    if (!g_ev_base) return;
    SDL_Event e = {};
    e.user.type = g_ev_base + (uint32_t)ev;
    SDL_PushEvent(&e);
}

void *hwnd(void) {
#ifdef _WIN32
    return g_win ? SDL_GetPointerProperty(SDL_GetWindowProperties(g_win), SDL_PROP_WINDOW_WIN32_HWND_POINTER, NULL) : NULL;
#else
    return NULL;
#endif
}

// ---- window thread

void density_update(void) {
    float d = SDL_GetWindowPixelDensity(g_win);
    __atomic_store_n(&g_density_milli, (int32_t)((d > 0 ? d : 1) * 1000 + 0.5f), __ATOMIC_RELAXED);
    float s = SDL_GetWindowDisplayScale(g_win);
    set_dpi(s > 0 ? (unsigned)(s * 96 + 0.5f) : 96);
}

void refresh_update(void) {
    double hz = win32_refresh_hz(hwnd());   // exact (59.94, 143.998) where Windows says it
    if (!(hz > 0)) {
        const SDL_DisplayMode *m = SDL_GetCurrentDisplayMode(SDL_GetDisplayForWindow(g_win));
        if (m && m->refresh_rate_denominator) hz = (double)m->refresh_rate_numerator / m->refresh_rate_denominator;
        else if (m) hz = m->refresh_rate;
    }
    set_refresh(hz);
}

// The window's size in its units for w x h pixels.
void set_pixel_size(int w, int h) {
    float density = SDL_GetWindowPixelDensity(g_win);
    if (!(density > 0)) density = 1;
    SDL_SetWindowSize(g_win, (int)(w / density + 0.5f), (int)(h / density + 0.5f));
    g_want_w = w, g_want_h = h;
}

int mode_now(void) {
    if (!g_win || !(SDL_GetWindowFlags(g_win) & SDL_WINDOW_FULLSCREEN)) return CIO_MODE_WINDOWED;
    return SDL_GetWindowFullscreenMode(g_win) ? CIO_MODE_FULLSCREEN : applied_mode() ? applied_mode() : CIO_MODE_BORDERLESS;
}

void cursor_apply(void) {
    __atomic_store_n(&g_cursor_pending, 0, __ATOMIC_RELAXED);
    if (!g_win) return;
    int want = cio::input::kbm_focused() && !cio::input::kbm_cursor_released() && !cio::input::kbm_cursor_suspended() &&
               cio_input_cursor_allowed() && !(SDL_GetWindowFlags(g_win) & SDL_WINDOW_MINIMIZED);
    if (want == cio::input::kbm_captured()) return;
    if (!SDL_SetWindowRelativeMouseMode(g_win, want)) {
        cio::log("input: relative mouse mode %s failed (%s)", want ? "on" : "off", SDL_GetError());
        return;
    }
    cio::input::kbm_set_captured(want);
    cio::log("input: cursor %s", want ? "captured (mouse camera)" : "released");
}

void cursor_hook(void) {   // any thread: the window thread applies it at its next event
    __atomic_store_n(&g_cursor_pending, 1, __ATOMIC_RELAXED);
    wake(EV_WAKE);
}

// Keyboard, mouse and focus into the input component (DKB Recomp input_sdl.c).
void input_event(const SDL_Event *e) {
    switch (e->type) {
    case SDL_EVENT_KEY_DOWN:
    case SDL_EVENT_KEY_UP: {
        int down = e->type == SDL_EVENT_KEY_DOWN;
        if (e->key.scancode == SDL_SCANCODE_ESCAPE) cio_input_escape_event(down, e->key.repeat);
        if (e->key.scancode == SDL_SCANCODE_F8) cio::input::kbm_f8(down);
        if (int k = cio::input::key_of_scancode(e->key.scancode)) cio_input_key_event(k, down);
        break;
    }
    case SDL_EVENT_MOUSE_BUTTON_DOWN:
    case SDL_EVENT_MOUSE_BUTTON_UP:
        if (int k = cio::input::key_of_mouse_button(e->button.button))
            cio_input_mouse_button(k, e->type == SDL_EVENT_MOUSE_BUTTON_DOWN);
        break;
    case SDL_EVENT_MOUSE_MOTION:
        cio_input_mouse_motion(e->motion.xrel, e->motion.yrel);
        break;
    case SDL_EVENT_WINDOW_FOCUS_GAINED:
    case SDL_EVENT_WINDOW_FOCUS_LOST:
        cio_input_focus_event(e->type == SDL_EVENT_WINDOW_FOCUS_GAINED);
        break;
    }
}

void handle(const SDL_Event *e) {
    if (e->type == g_ev_base + EV_RUN) {
        RunReq *r = (RunReq *)e->user.data1;
        r->fn(r->arg);
        plat_event_set(&r->done);
        return;
    }
    if (e->type == g_ev_base + EV_POST) {
        ((void (*)(void *))e->user.data1)(e->user.data2);
        return;
    }
    if (e->type == g_ev_base + EV_CLOSE) {
        closed();
        return;
    }
    if (e->type == g_ev_base + EV_WAKE) {
        cursor_apply();
        return;
    }
    if (!g_win) return;
    input_event(e);
    switch (e->type) {
    case SDL_EVENT_KEY_DOWN:
        if (e->key.scancode == SDL_SCANCODE_F11 && !e->key.repeat) key_f11();
        break;
    case SDL_EVENT_WINDOW_RESIZED:
        // a resize by hand (not one a scale change made): the size to keep from now on
        if (SDL_GetWindowDisplayScale(g_win) == g_scale_seen && mode_now() == CIO_MODE_WINDOWED &&
            !(SDL_GetWindowFlags(g_win) & SDL_WINDOW_MAXIMIZED)) {
            int ow = g_want_w, oh = g_want_h;
            SDL_GetWindowSizeInPixels(g_win, &g_want_w, &g_want_h);
            if (g_want_w != ow || g_want_h != oh) {
#if defined(__APPLE__)
                resized_by_hand(e->window.data1, e->window.data2);   // (points on macOS, as the configuration's size)
#else
                resized_by_hand(g_want_w, g_want_h);
#endif
            }
        }
        [[fallthrough]];
    case SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED:
    case SDL_EVENT_WINDOW_RESTORED:
        __atomic_store_n(&g_minimized, 0, __ATOMIC_RELAXED);
        win32_keep_awake(1);
        density_update();
        cio_window_mark_dirty();
        refresh_update();
        break;
    case SDL_EVENT_WINDOW_ENTER_FULLSCREEN:
    case SDL_EVENT_WINDOW_LEAVE_FULLSCREEN:
        os_mode(e->type == SDL_EVENT_WINDOW_ENTER_FULLSCREEN);
        __atomic_store_n(&g_minimized, 0, __ATOMIC_RELAXED);
        density_update();
        refresh_update();
        cio_window_mark_dirty();
        break;
    case SDL_EVENT_WINDOW_MINIMIZED:
        __atomic_store_n(&g_minimized, 1, __ATOMIC_RELAXED);
        win32_keep_awake(0);
        break;
    case SDL_EVENT_WINDOW_DISPLAY_SCALE_CHANGED: {
        // DKB Recomp's Win32 window kept its client size in pixels on a monitor at another scale (WM_GETDPISCALEDSIZE)
        int w, h;
        SDL_GetWindowSizeInPixels(g_win, &w, &h);
        if (cfg().keep_pixels_on_dpi && mode_now() == CIO_MODE_WINDOWED && g_want_w && (w != g_want_w || h != g_want_h) &&
            !(SDL_GetWindowFlags(g_win) & SDL_WINDOW_MAXIMIZED))
            set_pixel_size(g_want_w, g_want_h);
        g_scale_seen = SDL_GetWindowDisplayScale(g_win);
    }
        [[fallthrough]];
    case SDL_EVENT_WINDOW_HDR_STATE_CHANGED:   // the system turned HDR on or off: the swapchain follows
    case SDL_EVENT_WINDOW_DISPLAY_CHANGED:
    case SDL_EVENT_DISPLAY_CURRENT_MODE_CHANGED:
        density_update();
        refresh_update();
        cio_window_mark_dirty();
        break;
    case SDL_EVENT_WINDOW_FOCUS_GAINED:
    case SDL_EVENT_WINDOW_FOCUS_LOST:
        focus_changed(e->type == SDL_EVENT_WINDOW_FOCUS_GAINED);
        break;
    case SDL_EVENT_QUIT:
    case SDL_EVENT_WINDOW_CLOSE_REQUESTED:
        closed();
        break;
    }
    cursor_apply();
    event_hook(e);
}


// SDL's clipboard as the OS layer's (plat_clipboard_hook): text in UTF-8, 1 on success.
static int sdl_clipboard_set(const char *utf8) { return SDL_SetClipboardText(utf8) ? 1 : 0; }

void video_init(void) {
    g_window_tid = plat_thread_id();
    if (cfg().headless) {   // no video: the other threads only need the ready signal
        plat_event_set(&g_video_ready);
        return;
    }
    if (cfg().app_id) SDL_SetHint(SDL_HINT_APP_ID, cfg().app_id);
    SDL_SetHint(SDL_HINT_VIDEO_ALLOW_SCREENSAVER, "0");   // the display stays on while the game runs
#ifdef _WIN32
    if (cfg().win32_icon_resource) {
        char id[16];
        snprintf(id, sizeof id, "%d", cfg().win32_icon_resource);
        SDL_SetHint(SDL_HINT_WINDOWS_INTRESOURCE_ICON, id);
        SDL_SetHint(SDL_HINT_WINDOWS_INTRESOURCE_ICON_SMALL, id);
    }
    // Enter is the Plus button and F10 is the menu's: no system menu key, no Alt+F4 handling beyond closing
    SDL_SetHint(SDL_HINT_WINDOWS_ENABLE_MENU_MNEMONICS, "0");
#endif
    __atomic_store_n(&g_video_ok, SDL_InitSubSystem(SDL_INIT_VIDEO) ? 1 : 0, __ATOMIC_RELEASE);
    // The OS layer's clipboard (plat_clipboard_set: the menus' "copy") goes to SDL's from here on, so no runtime has
    // to register it; Windows has a native default before that (CradleKit src/win32/win32_sys.c).
    if (g_video_ok) plat_clipboard_hook(sdl_clipboard_set);
    if (!g_video_ok) cio::log("window: SDL video init failed (%s)", SDL_GetError());
    // SDL's Vulkan queries need its Vulkan loader, which a window would load at creation: the instance and the device
    // are made before the window.
    else if (!SDL_Vulkan_LoadLibrary(NULL)) {
        cio::log("window: SDL cannot load Vulkan (%s)", SDL_GetError());
        g_video_ok = 0;
    } else {
        g_ev_base = SDL_RegisterEvents(EV_COUNT);
        int v = SDL_GetVersion();
        cio::log("window: SDL %d.%d.%d, video driver %s", SDL_VERSIONNUM_MAJOR(v), SDL_VERSIONNUM_MINOR(v),
                 SDL_VERSIONNUM_MICRO(v), SDL_GetCurrentVideoDriver());
        cio::input::kbm_set_cursor_hook(cursor_hook);
    }
    plat_event_set(&g_video_ready);
}

#ifdef _WIN32
uint64_t g_display_until_ms;
uint64_t g_display_next_ms;

int display_timeout(void) {
    if (!g_win || !__atomic_load_n(&g_display_until_ms, __ATOMIC_RELAXED)) return 100;
    uint64_t now = SDL_GetTicks();
    if (now >= __atomic_load_n(&g_display_until_ms, __ATOMIC_RELAXED) ||
        (SDL_GetWindowFlags(g_win) & (SDL_WINDOW_MINIMIZED | SDL_WINDOW_HIDDEN))) return 100;
    // Keep a steady cadence even at low frame rates or under a flood of input events.
    if (now >= g_display_next_ms) {
        win32_display_keepalive(hwnd());
        g_display_next_ms = now + 16;
    }
    return (int)(g_display_next_ms - now);
}
#endif

// The event loop. A close request does not end it: the application is told and ends the process itself.
void window_loop(void) {
    if (!g_video_ok) return;
    for (;;) {
        SDL_Event e;
        int timeout = 100;
#ifdef _WIN32
        timeout = display_timeout();
#endif
        if (SDL_WaitEventTimeout(&e, timeout)) handle(&e);
        else if (g_cursor_pending) cursor_apply();
    }
}

void ready_init(void *) { plat_event_init(&g_video_ready, 1, 0); }

#if defined(__APPLE__)
int on_main_thread(void) { return pthread_main_np() != 0; }
#else
void window_main(void *) {
    video_init();
    window_loop();
}
#endif

#if !defined(__APPLE__)
void video_start(void *) {
    plat_once(&g_ready_once, ready_init, NULL);
    if (!plat_thread_spawn(window_main, NULL, "window", 0)) cio::fatal("window: cannot start the window thread");
    plat_event_wait(&g_video_ready);
}
#endif

int video_up(void) {
#if defined(__APPLE__)
    plat_once(&g_ready_once, ready_init, NULL);
    if (on_main_thread()) {
        plat_once(&g_main_init_once, [](void *) { video_init(); }, NULL);
    } else {
        plat_event_wait(&g_video_ready);
    }
    return __atomic_load_n(&g_video_ok, __ATOMIC_ACQUIRE);
#else
    plat_once(&g_thread_once, video_start, NULL);
    return __atomic_load_n(&g_video_ok, __ATOMIC_ACQUIRE);
#endif
}

// ---- Backend

int s_init(const CioWindowConfig *) {
#if defined(__APPLE__)
    // On macOS the video starts on the main thread: from cio_window_main_thread, or here when this is it.
    if (on_main_thread()) return video_up();
    return 1;   // cio_window_main_thread will start it
#else
    return video_up() || config().headless;
#endif
}

int s_main_thread(void) {
#if defined(__APPLE__)
    plat_once(&g_ready_once, ready_init, NULL);
    plat_once(&g_main_init_once, [](void *) { video_init(); }, NULL);   // once, if a probe here already did it
    if (!cfg().headless) window_loop();
    for (;;) plat_sleep_ms(1000);   // no video: the game's thread ends the process
#endif
    return 0;
}

int s_vk_extensions(const char **out, int max) {
    if (cfg().headless || !video_up()) return 0;
    Uint32 n = 0;
    const char *const *ext = SDL_Vulkan_GetInstanceExtensions(&n);
    if (!ext) {
        cio::log("window: SDL_Vulkan_GetInstanceExtensions failed (%s)", SDL_GetError());
        return 0;
    }
    int k = 0;
    for (Uint32 i = 0; i < n && k < max; i++) out[k++] = ext[i];
    return k;
}

int s_vk_presentable(VkInstance inst, VkPhysicalDevice pd, uint32_t family) {
    if (cfg().headless) return 1;   // no surface: any graphics family will do
    return video_up() && SDL_Vulkan_GetPresentationSupport(inst, pd, family);
}

void open_window(void *) {
    const CioWindowConfig &c = cfg();
    int background = c.background != 0, hidden = c.background == 2;
    if (background) SDL_SetHint(SDL_HINT_WINDOW_ACTIVATE_WHEN_SHOWN, "0");
    g_win = SDL_CreateWindow(c.title, c.width, c.height,
                             SDL_WINDOW_VULKAN | SDL_WINDOW_RESIZABLE | SDL_WINDOW_HIGH_PIXEL_DENSITY |
                                 (background ? SDL_WINDOW_NOT_FOCUSABLE : 0) | (hidden ? SDL_WINDOW_HIDDEN : 0));
    if (!g_win) {
        cio::log("window: SDL_CreateWindow failed (%s)", SDL_GetError());
        return;
    }
    if (c.icon_rgba) {
        SDL_Surface *s = SDL_CreateSurfaceFrom(c.icon_w, c.icon_h, SDL_PIXELFORMAT_RGBA32, (void *)c.icon_rgba, c.icon_w * 4);
        if (!s || !SDL_SetWindowIcon(g_win, s)) cio::log("window: the icon was not set (%s)", SDL_GetError());
        SDL_DestroySurface(s);
    }
    if (c.display > 0) {   // centred on that monitor (fullscreen then takes it too)
        int n = 0;
        SDL_DisplayID *ids = SDL_GetDisplays(&n);
        if (ids && c.display <= n) {
            int id = (int)ids[c.display - 1];
            SDL_SetWindowPosition(g_win, SDL_WINDOWPOS_CENTERED_DISPLAY(id), SDL_WINDOWPOS_CENTERED_DISPLAY(id));
        } else cio::log("window: display %d of %d: the system's choice", c.display, n);
        SDL_free(ids);
    }
    if (c.on_window) c.on_window(c.user, g_win);
#if !defined(__APPLE__)
    set_pixel_size(c.width, c.height);   // width x height were window units; the setting is in pixels
#else
    // macOS sizes windows in points, as every Mac app (and nxnative's 1280x720 window): on a Retina display the window
    // has twice the pixels, and the picture is scaled up into them. In pixels it was a 640x360-point window there, and a
    // 1080p game picture scaled down into 1280x720 pixels showed moire on Orbitals' screen tones.
    SDL_GetWindowSizeInPixels(g_win, &g_want_w, &g_want_h);   // the windowed size, before any fullscreen
#endif
    g_scale_seen = SDL_GetWindowDisplayScale(g_win);
    density_update();
    refresh_update();
    note_applied(c.width, c.height, c.mode);
    win32_detach_ime(hwnd());
    win32_keep_awake(1);
    if (background) {
        win32_to_bottom(hwnd());
        cio::log("window: opened in the background, not focusable");
    } else if (c.flash_until_focused) SDL_FlashWindow(g_win, SDL_FLASH_UNTIL_FOCUSED);
    if (c.mode && !background && !c.defer_fullscreen) {
        cio_input_cursor_suspend(1);
        SDL_SetWindowFullscreenMode(g_win, NULL);
        SDL_SetWindowFullscreen(g_win, true);
        cio_input_cursor_suspend(0);
    }
    SDL_SyncWindow(g_win);
    // the size the window really got (a window larger than the screen is cut to it: macOS fits a 1280x720-point window
    // into a 1280x720-point screen's free area): its resize event is not one by hand
    if (!c.mode || background || c.defer_fullscreen) SDL_GetWindowSizeInPixels(g_win, &g_want_w, &g_want_h);
    plat_xchg32((volatile int32_t *)&g_minimized, 0);
    g_open_ok = 1;
    cursor_apply();
}

int s_open(void) {
    if (cfg().headless) return 1;
    if (!video_up()) return 0;
    if (!g_win) run(open_window, NULL);
    return g_open_ok;
}

struct SurfaceReq {
    VkInstance inst;
    VkSurfaceKHR surface;
};
void make_surface(void *arg) {
    SurfaceReq *r = (SurfaceReq *)arg;
    if (!SDL_Vulkan_CreateSurface(g_win, r->inst, NULL, &r->surface)) {
        cio::log("window: SDL_Vulkan_CreateSurface failed (%s)", SDL_GetError());
        r->surface = VK_NULL_HANDLE;
    }
}

VkSurfaceKHR s_surface(VkInstance inst, VkPhysicalDevice, uint32_t) {
    if (cfg().headless || !g_win) return VK_NULL_HANDLE;
    SurfaceReq r = {inst, VK_NULL_HANDLE};
    run(make_surface, &r);
    return r.surface;
}

void s_size(int *w, int *h) {
    if (cfg().headless) {
        *w = cfg().width, *h = cfg().height;   // the offscreen picture's size
        return;
    }
    *w = *h = 0;
    if (g_win) SDL_GetWindowSizeInPixels(g_win, w, h);
}

int s_minimized(void) {
    return g_win && ((SDL_GetWindowFlags(g_win) & (SDL_WINDOW_MINIMIZED | SDL_WINDOW_HIDDEN)) && cfg().background != 2);
}

void s_resize(int w, int h) {
    if (!g_win) return;
    set_pixel_size(w, h);
    SDL_SyncWindow(g_win);
}

// Mode 0 windowed, 1 borderless (the desktop's mode over the display), 2 fullscreen: with exclusive the display's
// current size at its highest refresh rate (a null mode is the desktop's), else borderless kept on top while focused.
void s_set_mode(int mode, int exclusive) {
    if (!g_win) return;
    if (mode == CIO_MODE_WINDOWED) {
        if (SDL_GetWindowFlags(g_win) & SDL_WINDOW_FULLSCREEN) SDL_SetWindowFullscreen(g_win, false);
    } else {
        const SDL_DisplayMode *best = NULL;
        int n = 0;
        SDL_DisplayID d = SDL_GetDisplayForWindow(g_win);
        SDL_DisplayMode **modes = mode == CIO_MODE_FULLSCREEN && exclusive ? SDL_GetFullscreenDisplayModes(d, &n) : NULL;
        const SDL_DisplayMode *cur = modes ? SDL_GetDesktopDisplayMode(d) : NULL;
        for (int i = 0; cur && i < n; i++)
            if (modes[i]->w == cur->w && modes[i]->h == cur->h && (!best || modes[i]->refresh_rate > best->refresh_rate))
                best = modes[i];
        if (mode == CIO_MODE_FULLSCREEN && exclusive && !best) cio::log("window: no matching display mode for fullscreen; borderless");
        SDL_SetWindowFullscreenMode(g_win, best);
        if (!(SDL_GetWindowFlags(g_win) & SDL_WINDOW_FULLSCREEN)) SDL_SetWindowFullscreen(g_win, true);
        SDL_free(modes);
    }
    SDL_SyncWindow(g_win);
}

int s_mode(void) { return mode_now(); }
void s_topmost(int on) {
    if (g_win) SDL_SetWindowAlwaysOnTop(g_win, on);
}
void s_run(void (*fn)(void *), void *arg) {
    if (g_video_ok) run(fn, arg);
}
void s_post(void (*fn)(void *), void *arg) {
    if (g_video_ok) post(fn, arg);
}

int s_hdr(float *white, float *headroom) {
    *white = *headroom = 0;
    if (!g_win) return -1;
    SDL_PropertiesID p = SDL_GetWindowProperties(g_win);
    if (!p || !SDL_HasProperty(p, SDL_PROP_WINDOW_HDR_ENABLED_BOOLEAN)) return -1;
    // SDL's X11 driver sets the property but never to true (it cannot know). Inside gamescope (its Xwayland: the Steam
    // Deck's game mode) that is unknown, so the surface's formats decide; elsewhere on X11 it stays SDR (a driver may
    // list HDR10 on an SDR screen).
    const char *drv = SDL_GetCurrentVideoDriver();
    int gamescope = drv && !strcmp(drv, "x11") && SDL_getenv("GAMESCOPE_WAYLAND_DISPLAY");
    if (!SDL_GetBooleanProperty(p, SDL_PROP_WINDOW_HDR_ENABLED_BOOLEAN, false)) return gamescope ? -1 : 0;
    // SDL gives SDR white as a scRGB value (1.0 = 80 nits)
    *white = SDL_GetFloatProperty(p, SDL_PROP_WINDOW_SDR_WHITE_LEVEL_FLOAT, 0.0f) * 80.0f;
    *headroom = SDL_GetFloatProperty(p, SDL_PROP_WINDOW_HDR_HEADROOM_FLOAT, 0.0f);
    return 1;
}

int s_monitor(int *w, int *h) {
    if (!g_win) return 0;
    const SDL_DisplayMode *m = SDL_GetCurrentDisplayMode(SDL_GetDisplayForWindow(g_win));
    if (!m) return 0;
    *w = (int)(m->w * m->pixel_density + 0.5f), *h = (int)(m->h * m->pixel_density + 0.5f);
    return 1;
}

int s_desktop(int *w, int *h) {
    if (!video_up()) return 0;
    const SDL_DisplayMode *m = SDL_GetDesktopDisplayMode(SDL_GetPrimaryDisplay());
    if (!m) return 0;
    *w = (int)(m->w * m->pixel_density + 0.5f), *h = (int)(m->h * m->pixel_density + 0.5f);
    return 1;
}

double s_density(void) { return __atomic_load_n(&g_density_milli, __ATOMIC_RELAXED) / 1000.0; }

struct Probe {
    SDL_Event e;
};
void probe_run(void *arg) { handle(&((Probe *)arg)->e); }

void s_probe(int what, int arg) {
    if (!g_win) return;
    Probe p = {};
    SDL_WindowID id = SDL_GetWindowID(g_win);
    if (what == 0) {
        p.e.window.type = arg ? SDL_EVENT_WINDOW_FOCUS_GAINED : SDL_EVENT_WINDOW_FOCUS_LOST, p.e.window.windowID = id;
        run(probe_run, &p);
    } else if (what == 1) {
        p.e.key.type = SDL_EVENT_KEY_DOWN, p.e.key.scancode = SDL_SCANCODE_ESCAPE, p.e.key.key = SDLK_ESCAPE;
        p.e.key.down = true, p.e.key.windowID = id;
        run(probe_run, &p);
        p.e.key.type = SDL_EVENT_KEY_UP, p.e.key.down = false;
        run(probe_run, &p);
    } else {
        p.e.button.type = SDL_EVENT_MOUSE_BUTTON_DOWN, p.e.button.button = SDL_BUTTON_LEFT, p.e.button.down = true;
        p.e.button.windowID = id;
        run(probe_run, &p);
        p.e.button.type = SDL_EVENT_MOUSE_BUTTON_UP, p.e.button.down = false;
        run(probe_run, &p);
    }
}

void s_close(void) {
    if (g_video_ok) wake(EV_CLOSE);
    else closed();
}

}  // namespace

namespace cio::window {
const Backend backend_sdl = {s_init, s_main_thread, s_vk_extensions, s_vk_presentable, s_open, s_surface, s_size,
                             s_minimized, s_resize, s_set_mode, s_mode, s_topmost, s_run, s_post, s_hdr, s_monitor,
                             s_desktop, s_density, s_probe, s_close};
}

extern "C" void *cio_window_native(void) { return g_win; }
#ifdef _WIN32
extern "C" void cio_window_display_keepalive(void) {
    // Stop shortly after rendering pauses. Only wake an idle event loop on resume.
    uint64_t now = SDL_GetTicks();
    if (__atomic_exchange_n(&g_display_until_ms, now + 250, __ATOMIC_RELAXED) <= now) wake(EV_WAKE);
}

extern "C" int cio_window_blit_bgra(const void *pixels, int width, int height) {
    return win32_blit_bgra(hwnd(), pixels, width, height);
}
#endif

#else   // !CIO_SDL
#include "window/window_int.h"
namespace cio::window {
static int no_sdl(const CioWindowConfig *) { return 0; }
const Backend backend_sdl = {no_sdl};
}  // namespace cio::window
extern "C" void *cio_window_native(void) { return NULL; }
#ifdef _WIN32
extern "C" void cio_window_display_keepalive(void) {}
extern "C" int cio_window_blit_bgra(const void *, int, int) { return 0; }
#endif
#endif
