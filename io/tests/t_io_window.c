// SPDX-License-Identifier: GPL-3.0-or-later
// The window's core with the fake back end (cio_window.h): settings applied only on a change, F11's toggle and the
// mode it saves, fullscreen deferred to the first activation, topmost only while focused, the dirty mark, focus,
// probes, the exit latch, the fit rectangle, the HDR choice and the vsync clock.
#include <string.h>

#include "cradleio/cio_input.h"
#include "cradleio/cio_window.h"
#include "platform.h"
#include "t.h"

static int saved_mode = -1, focus_calls, closes, resized_w, resized_h;
static void on_resize(void *u, int w, int h) { (void)u, resized_w = w, resized_h = h; }
static void on_mode(void *u, int mode) { (void)u, saved_mode = mode; }
static void on_focus(void *u, int in) { (void)u, (void)in, focus_calls++; }
static void on_close(void *u) { (void)u, closes++; }
static volatile int32_t counter;
static int fn_ticks;
static void on_vsync(void *u, uint64_t t) { (void)u, (void)t, fn_ticks++; }

int main(void) {
    CioWindowConfig c;
    memset(&c, 0, sizeof c);
    c.backend = CIO_WINDOW_FAKE, c.title = "test", c.width = 1280, c.height = 720, c.mode = CIO_MODE_FULLSCREEN;
    c.defer_fullscreen = 1, c.on_mode = on_mode, c.on_focus = on_focus, c.on_close = on_close, c.on_resize = on_resize;
    T_CHECK(cio_window_init(&c) == 1 && cio_window_main_thread() == 0);
    const char *ext[4];
    T_CHECK(cio_window_vk_extensions(ext, 4) == 1);
    int w, h;
    T_CHECK(cio_window_shape(&w, &h) == 1 && w == 1920 && h == 1080);   // fullscreen: the desktop's size
    T_CHECK(cio_window_open() == 1);
    T_CHECK(cio_window_mode() == CIO_MODE_WINDOWED);           // fullscreen waits for the first activation
    cio_window_probe_focus(1);
    T_CHECK(cio_window_mode() == CIO_MODE_FULLSCREEN && cio_window_fake_topmost() == 1 && focus_calls == 1);
    cio_window_probe_focus(0);
    T_CHECK(cio_window_fake_topmost() == 0 && !cio_window_focused() && cio_window_focus_messages() == 2);
    cio_window_probe_focus(1);
    T_CHECK(cio_window_fake_topmost() == 1);
    cio_window_take_dirty();
    cio_window_toggle_mode();   // F11: windowed, saved
    T_CHECK(cio_window_mode() == CIO_MODE_WINDOWED && saved_mode == CIO_MODE_WINDOWED && cio_window_dirty());
    T_CHECK(cio_window_take_dirty() == 1 && !cio_window_dirty());
    cio_window_toggle_mode();   // back to the last fullscreen mode
    T_CHECK(cio_window_mode() == CIO_MODE_FULLSCREEN && saved_mode == CIO_MODE_FULLSCREEN);
    // settings: act only on a change; a window resized by hand keeps its size when another setting changes
    cio_window_apply(1280, 720, CIO_MODE_WINDOWED);
    T_CHECK(cio_window_mode() == CIO_MODE_WINDOWED);
    cio_window_fake_resize(1000, 600);
    T_CHECK(resized_w == 1000 && resized_h == 600);   // by hand: the application saves it
    cio_window_apply(1280, 720, CIO_MODE_WINDOWED);   // nothing changed in the settings
    cio_window_size(&w, &h);
    T_CHECK(w == 1000 && h == 600);
    cio_window_apply(1600, 900, CIO_MODE_WINDOWED);
    cio_window_size(&w, &h);
    T_CHECK(w == 1600 && h == 900);
    cio_window_resize(800, 450);
    cio_window_size(&w, &h);
    T_CHECK(w == 800 && h == 450 && cio_window_dirty());
    cio_window_fake_display(143.998, 144, 1, 240.0f, 4.0f);
    T_CHECK(cio_window_refresh_hz() > 143.99 && cio_window_refresh_hz() < 144.01 && cio_window_dpi() == 144);
    float white, headroom;
    T_CHECK(cio_window_hdr(&white, &headroom) == 1 && white == 240.0f && headroom == 4.0f);
    cio_window_fake_minimize(1);
    T_CHECK(cio_window_minimized());
    cio_window_fake_minimize(0);
    // the probes reach the input component as the window's events do
    cio_window_probe_escape();
    T_CHECK(cio_input_cursor_released());
    cio_window_probe_click(0);
    T_CHECK(!cio_input_cursor_released());
    cio_window_request_close();
    T_CHECK(closes == 1);
    T_CHECK(cio_window_exit_begin() == 1 && cio_window_exit_begin() == 0 && cio_window_exiting());
    T_CHECK(cio_window_surface(VK_NULL_HANDLE, VK_NULL_HANDLE, 0) == VK_NULL_HANDLE);   // exiting: no new surface

    // fit: a 16:9 picture on 1280x800 gets 40-row bars; on 21:9 bars at the sides; stretch fills
    int r[4];
    cio_fit_rect(1920, 1080, 1280, 800, 0, r);
    T_CHECK(r[0] == 0 && r[1] == 40 && r[2] == 1280 && r[3] == 720);
    cio_fit_rect(1920, 1080, 2560, 1080, 0, r);
    T_CHECK(r[0] == 320 && r[2] == 1920 && r[3] == 1080);
    cio_fit_rect(1920, 1080, 1281, 721, 0, r);
    T_CHECK(r[2] == 1281 && r[3] == 721);   // one pixel short fills
    cio_fit_rect(1920, 1080, 1000, 1000, 1, r);
    T_CHECK(r[2] == 1000 && r[3] == 1000);

    // HDR: the policy against the surface's formats and the display's state
    VkSurfaceFormatKHR f[3] = {{VK_FORMAT_B8G8R8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR},
                               {VK_FORMAT_A2R10G10B10_UNORM_PACK32, VK_COLOR_SPACE_HDR10_ST2084_EXT},
                               {VK_FORMAT_R16G16B16A16_SFLOAT, VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT}};
    VkSurfaceFormatKHR out;
    CioHdrChoice ch;
    CioHdrPolicy p;
    memset(&p, 0, sizeof p);
    p.mode = CIO_HDR_AUTO, p.has_colorspace = 1, p.display = 1, p.sdr_white = 240, p.headroom = 4;
    T_CHECK(cio_hdr_pick(f, 3, &p, &out, &ch) == 1 && ch.kind == CIO_HDR_HDR10 && out.format == VK_FORMAT_A2R10G10B10_UNORM_PACK32);
    T_CHECK(ch.white_nits == 240 && ch.peak_nits == 960);
    p.display = 0;   // auto on an SDR display
    T_CHECK(cio_hdr_pick(f, 3, &p, &out, &ch) == 0 && ch.kind == CIO_HDR_SDR);
    p.mode = CIO_HDR_ON;   // DKB Recomp's hdr = 1: whenever the surface offers it
    T_CHECK(cio_hdr_pick(f, 3, &p, &out, &ch) == 1 && ch.peak_nits == 1000 && ch.white_nits == 203);
    p.mode = CIO_HDR_AUTO, p.display = -1, p.wait_for_game = 1;   // unknown display; the game has not asked yet
    T_CHECK(cio_hdr_pick(f, 3, &p, &out, &ch) == 0 && ch.capable == 1);
    p.game_asked = 1;
    T_CHECK(cio_hdr_pick(f, 3, &p, &out, &ch) == 1);
    p.allow_scrgb = 1;
    T_CHECK(cio_hdr_pick(f + 2, 1, &p, &out, &ch) == 1 && ch.kind == CIO_HDR_SCRGB);
    p.has_colorspace = 0;
    T_CHECK(cio_hdr_pick(f, 3, &p, &out, &ch) == 0);
    VkHdrMetadataEXT md;
    cio_hdr_metadata(1000, 203, &md);
    T_CHECK(md.sType == VK_STRUCTURE_TYPE_HDR_METADATA_EXT && md.maxLuminance == 1000 && md.maxFrameAverageLightLevel == 203 &&
            md.displayPrimaryRed.x == 0.708f);

    // vsync: callbacks and counters at 60 Hz
    cio_window_vsync_bind(on_vsync, NULL);
    cio_window_vsync_bind(on_vsync, NULL);   // the same pair once
    cio_window_vsync_bind_counter(&counter);
    plat_sleep_ms(120);
    uint64_t t = cio_window_vsync_ticks();
    T_CHECK(t >= 3 && t <= 12 && fn_ticks >= 3 && counter >= 3);
    T_CHECK(cio_window_vsync_time_ns(t + 1) - cio_window_vsync_time_ns(t) == 16666666);
    return T_DONE();
}
