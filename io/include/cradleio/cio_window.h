// SPDX-License-Identifier: GPL-3.0-or-later
// The game window (io/window/): the window and its event loop, the Vulkan surface, the window's size and mode
// (windowed, borderless, fullscreen), its monitor's refresh rate, DPI and HDR state, focus, and the 60 Hz vsync clock
// the renderer and the game's display events run on. Back ends: SDL3 (Windows, Linux, macOS), the PS5's display
// (VK_KHR_display over VideoOut), and a fake one for tests. The swapchain, the present and HDR encoding stay the
// renderer's; this component tells it when the swapchain is stale (cio_window_dirty), what the display can show
// (cio_window_hdr, cio_hdr_pick) and how fast it refreshes.
//
// Threads: the window thread (the back end's) owns the window and runs its event loop; on macOS it must be the
// process's main thread (cio_window_main_thread). Every other call may come from any thread.
#pragma once
#include <stddef.h>
#include <stdint.h>

#include <vulkan/vulkan_core.h>

#ifdef __cplusplus
extern "C" {
#endif

enum { CIO_WINDOW_SDL = 1, CIO_WINDOW_PS5 = 2, CIO_WINDOW_FAKE = 3 };
enum { CIO_MODE_WINDOWED = 0, CIO_MODE_BORDERLESS = 1, CIO_MODE_FULLSCREEN = 2 };

typedef struct {
    int backend;                  // CIO_WINDOW_* [SDL on the desktop, PS5 on the console]
    const char *title;            // [the application's name]
    const char *app_id;           // Wayland's app id (the desktop file matches it); NULL: none
    int width, height;            // client area in pixels [1280 x 720] (macOS: in points, as every Mac window)
    int display;                  // the monitor the window opens on: 1 the first SDL lists, ... [0: the system's choice]
    // The window's icon (title bar, taskbar, Dock): icon_w x icon_h RGBA8 pixels, rows packed; NULL: the default. Copied
    // by cio_window_open.
    const uint8_t *icon_rgba;
    int icon_w, icon_h;
    int mode;                     // CIO_MODE_*
    // Fullscreen (mode 2): 1 switches the display to its desktop size at the highest refresh it offers (SDL's
    // exclusive mode), 0 keeps the desktop's mode and keeps the borderless window above every other window while it has
    // the focus (DKB Recomp's Win32 window). [Windows 0, elsewhere 1]
    int fullscreen_exclusive;
    // 1: open behind the user's windows without taking the focus (test runs; the game should be told it has the
    // focus); 2: no window on screen at all (replays read the presents back).
    int background;
    int headless;                 // no window, no surface: the renderer draws offscreen
    int defer_fullscreen;         // a fullscreen mode waits for the window's first activation (DKB Recomp)
    int flash_until_focused;      // the taskbar button flashes until the window is brought up
    int keep_pixels_on_dpi;       // a windowed window keeps its client size in pixels on a monitor at another scale
    int win32_icon_resource;      // Windows: resource id of the icon (title bar, taskbar, Alt+Tab); 0 SDL's default
    int vsync_hz;                 // the vsync clock's rate [60]
    // PS5: the display mode: size (0 x 0: the display's largest, its first) and refresh in mHz [59940].
    int ps5_width, ps5_height, ps5_refresh_mhz;
    // Callbacks, on the window thread unless noted. NULL: none.
    void (*on_close)(void *user);                  // the player closed the window
    void (*on_focus)(void *user, int in);          // focus gained (1) or lost (0)
    // F11, cio_window_toggle_mode or the window system (macOS's green button) changed the mode: save the setting
    void (*on_mode)(void *user, int mode);
    // The player resized the windowed window by hand (not a scale change, not fullscreen): its new client size, in the
    // units of width and height. Save the setting; it comes once per resize event, many while dragging.
    void (*on_resize)(void *user, int w, int h);
    void (*on_window)(void *user, void *native);   // the window exists (SDL_Window*): icons, the menu's hooks
    void (*event)(void *user, const void *sdl_event);   // every event after the library handled it (the menu, F9)
    void *user;
} CioWindowConfig;

// Video up (before the Vulkan instance: it asks for the surface extensions), not the window yet; 0 when the back end
// cannot run. Once.
int cio_window_init(const CioWindowConfig *cfg);
// macOS: AppKit, and with it SDL's video, runs on the process's main thread only. The application calls this on the
// main thread after cio_window_init's configuration is known and runs the game on another thread; it does not return.
// Elsewhere the library makes a window thread of its own and this returns 0 at once.
int cio_window_main_thread(void);

// ---- Vulkan
int cio_window_vk_extensions(const char **out, int max);   // instance extensions the surface needs
int cio_window_vk_presentable(VkInstance inst, VkPhysicalDevice pd, uint32_t family);
int cio_window_open(void);                                  // makes the window (idempotent); 0 on failure
VkSurfaceKHR cio_window_surface(VkInstance inst, VkPhysicalDevice pd, uint32_t family);   // a new surface

// ---- size, mode, monitor
void cio_window_size(int *w, int *h);          // the drawable area in pixels (the swapchain's extent)
int cio_window_minimized(void);                // nothing to present into
void cio_window_resize(int w, int h);          // the client area becomes w x h pixels
// The settings changed: the window takes the size and mode when either differs from what was applied last (a window
// resized by hand keeps its size when another setting changes). In fullscreen a new size waits for windowed.
void cio_window_apply(int w, int h, int mode);
void cio_window_toggle_mode(void);             // F11: windowed <-> the last fullscreen mode (on_mode tells)
int cio_window_mode(void);                     // the real window's mode
void cio_window_request_close(void);           // as if the player closed it (on_close)
int cio_window_monitor_size(int *w, int *h);   // the window's monitor in pixels; 0 unknown
// The picture's shape before the window exists: the monitor's desktop mode in fullscreen, else the configured size.
int cio_window_shape(int *w, int *h);
double cio_window_refresh_hz(void);            // the window's monitor, 0 unknown (exact rational rate where known)
unsigned cio_window_dpi(void);                 // the display scale as DPI, 96 at 100 %
double cio_window_density(void);               // pixels per window unit (mouse positions in units)
void *cio_window_native(void);                 // SDL_Window* on the desktop, NULL elsewhere
#ifdef _WIN32
// Renew display activity after a successful native present on affected hybrid systems.
void cio_window_display_keepalive(void);
// Synchronous SDR fallback for stalled swapchains. Top-down, tightly packed BGRA8.
int cio_window_blit_bgra(const void *pixels, int width, int height);
#endif

// ---- the swapchain's staleness and focus
void cio_window_mark_dirty(void);              // the swapchain is stale (size, display, HDR changed)
int cio_window_dirty(void);                    // read without clearing: a resize seen while minimised still rebuilds
int cio_window_take_dirty(void);               // the swapchain build clears it
int cio_window_focused(void);
unsigned cio_window_focus_messages(void);      // focus changes so far
// The exit latch: the first caller gets 1, every later one 0; cio_window_exiting is 1 from then on.
int cio_window_exit_begin(void);
int cio_window_exiting(void);
void cio_window_presented(void);               // after each present that succeeded (PS5: the launch screen goes)

// ---- HDR
// The display's HDR state as the window system reports it: 1 on (with SDR white in nits, 80 = scRGB 1.0, and the
// headroom over it, 0 unknown), 0 off, -1 unknown (X11, gamescope's Xwayland: the surface formats decide).
int cio_window_hdr(float *sdr_white_nits, float *headroom);

enum { CIO_HDR_OFF, CIO_HDR_AUTO, CIO_HDR_ON };   // the policy's mode
enum { CIO_HDR_SDR, CIO_HDR_HDR10, CIO_HDR_SCRGB };
typedef struct {
    int mode;           // OFF: SDR. AUTO: HDR when the display is in HDR (or cannot tell and the surface offers it).
                        // ON: HDR whenever the surface offers it (DKB Recomp's hdr = 1).
    int game_asked;     // the game asked for the display's HDR status (0 with wait_for_game: SDR until it does)
    int wait_for_game;  // Orbitals: a game that never asks draws SDR, and its sRGB bytes as PQ looked wrong
    int allow_scrgb;    // also take scRGB (R16G16B16A16_SFLOAT, extended sRGB linear) when no HDR10 format is there
    int has_colorspace; // the instance has VK_EXT_swapchain_colorspace
    int display;        // cio_window_hdr's answer
    float sdr_white, headroom;   // cio_window_hdr's values
} CioHdrPolicy;
typedef struct {
    int kind;           // CIO_HDR_*
    int capable;        // the display could show HDR now (an HDR format is there), whatever the policy chose
    float peak_nits, white_nits;   // for the game and the metadata (BT.2408 203 / 1000 when unknown)
    const char *why;    // one line for the log
} CioHdrChoice;
// Picks the swapchain format. Returns 1 with *out set for HDR10 / scRGB, 0 for SDR (*out untouched).
int cio_hdr_pick(const VkSurfaceFormatKHR *formats, uint32_t n, const CioHdrPolicy *p, VkSurfaceFormatKHR *out,
                 CioHdrChoice *choice);
// VK_EXT_hdr_metadata for an HDR10 swapchain: Rec. 2020 primaries and D65, content as bright as peak, frame
// average at white.
void cio_hdr_metadata(float peak_nits, float white_nits, VkHdrMetadataEXT *out);

// ---- the vsync clock (a thread at vsync_hz; display events, the game's vsync counters)
typedef void (*CioVsyncFn)(void *user, uint64_t tick);
void cio_window_vsync_bind(CioVsyncFn fn, void *user);        // up to 16; the same pair once
void cio_window_vsync_bind_counter(volatile int32_t *counter); // incremented each tick; up to 4
uint64_t cio_window_vsync_ticks(void);
uint64_t cio_window_vsync_time_ns(uint64_t tick);              // plat_now_ns of a tick

// The rectangle {x, y, w, h} of a dw x dh image the cw x ch picture goes into: the whole image with stretch, else the
// largest one of the picture's aspect ratio, centred, with even bars.
void cio_fit_rect(int cw, int ch, int dw, int dh, int stretch, int out[4]);

// ---- tests: synthetic window events through the back end's own handler (the runtimes' --probe-window)
void cio_window_probe_focus(int in);
void cio_window_probe_escape(void);
int cio_window_probe_click(int where);   // 0 client area, 1 activation from it, 2 from the title bar; 0 = no such event
// The fake back end (CIO_WINDOW_FAKE): what the window system would do, by hand.
void cio_window_fake_resize(int w, int h);        // the user resized the window
void cio_window_fake_display(double hz, unsigned dpi, int hdr, float white, float headroom);
void cio_window_fake_minimize(int on);
int cio_window_fake_topmost(void);                 // the fake window is kept above the others

#ifdef __cplusplus
}
#endif
