// SPDX-License-Identifier: GPL-3.0-or-later
// The PS5 back end of the window (window_int.h), from DKB Recomp runtime/gfx_window_ps5.c @ 465a0f1. The console has
// no window system: the "window" is the TV, a fixed picture the size of one of the display's modes, always full
// screen, always focused, never resized or minimised. The Vulkan surface is a VK_KHR_display plane over VideoOut
// (instance extensions VK_KHR_surface and VK_KHR_display), made as Grapnel's gpu/vk/vk_ps5.cpp ps5_display_surface
// makes it (after PS5_Vulkan's smoke title and ProsperoEden): the first display, one of its modes, plane 0, identity
// transform, opaque. The swapchain is the renderer's: the surface's currentExtent is the mode's size, and FIFO (paced
// by VideoOut's flips) is the one present mode. The mode: CioWindowConfig.ps5_width x ps5_height (3840x2160, 2560x1440
// or 1920x1080; 0 x 0 the display's largest, its first) nearest ps5_refresh_mhz (59940 by default; 119880 needs the
// title's param.json to declare the high frame rate, or the swapchain is refused). VideoOut scales the mode to the
// screen. The first present that succeeded takes the system's launch screen away (cio_window_presented).
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "core/cio_internal.h"
#include "core/ps5_sce.h"
#include "window/window_int.h"
#include "cradleio/cio_window_ps5.h"

using namespace cio::window;

namespace {

enum { DEFAULT_W = 3840, DEFAULT_H = 2160, DEFAULT_REFRESH_MHZ = 59940 };
uint64_t g_presents;
volatile int32_t g_w, g_h;   // the chosen mode's size; 0 before the surface

int p_init(const CioWindowConfig *) { return 1; }
int p_ext(const char **out, int max) {
    if (config().headless || max < 2) return 0;
    out[0] = VK_KHR_SURFACE_EXTENSION_NAME;
    out[1] = VK_KHR_DISPLAY_EXTENSION_NAME;
    return 2;
}
// The display surface does not exist before the device is chosen; every graphics family of the console's GPU presents.
int p_presentable(VkInstance, VkPhysicalDevice, uint32_t) { return 1; }
int p_open(void) {
    static int said;
    if (!said++) cio::log("window: PS5: no window system, the picture goes to the display through VK_KHR_display");
    set_refresh((config().ps5_refresh_mhz ? config().ps5_refresh_mhz : DEFAULT_REFRESH_MHZ) / 1000.0);
    return 1;
}

VkSurfaceKHR p_surface(VkInstance inst, VkPhysicalDevice phys, uint32_t family) {
    if (config().headless) return VK_NULL_HANDLE;
    PFN_vkGetPhysicalDeviceDisplayPropertiesKHR get_displays =
        (PFN_vkGetPhysicalDeviceDisplayPropertiesKHR)vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceDisplayPropertiesKHR");
    PFN_vkGetDisplayModePropertiesKHR get_modes =
        (PFN_vkGetDisplayModePropertiesKHR)vkGetInstanceProcAddr(inst, "vkGetDisplayModePropertiesKHR");
    PFN_vkCreateDisplayPlaneSurfaceKHR create =
        (PFN_vkCreateDisplayPlaneSurfaceKHR)vkGetInstanceProcAddr(inst, "vkCreateDisplayPlaneSurfaceKHR");
    if (!get_displays || !get_modes || !create) {
        cio::log("gfx: PS5: VK_KHR_display's commands are missing");
        return VK_NULL_HANDLE;
    }
    uint32_t n = 1;
    VkDisplayPropertiesKHR display = {0};
    VkResult r = get_displays(phys, &n, &display);
    if ((r != VK_SUCCESS && r != VK_INCOMPLETE) || !n) {
        cio::log("gfx: PS5: no display (VkResult %d, %u displays)", (int)r, n);
        return VK_NULL_HANDLE;
    }
    // Every mode, however many the TV offers (a fixed-size query failed on a TV with more than two in Grapnel's tests).
    VkDisplayModePropertiesKHR *modes = NULL;
    do {
        n = 0;
        r = get_modes(phys, display.display, &n, NULL);
        if (r != VK_SUCCESS || !n) break;
        free(modes);
        modes = (VkDisplayModePropertiesKHR *)calloc(n, sizeof *modes);
        if (!modes) { r = VK_ERROR_OUT_OF_HOST_MEMORY; break; }
        r = get_modes(phys, display.display, &n, modes);
    } while (r == VK_INCOMPLETE);
    if (r != VK_SUCCESS || !n || !modes) {
        cio::log("gfx: PS5: the display %s has no modes (VkResult %d)", display.displayName ? display.displayName : "?", (int)r);
        free(modes);
        return VK_NULL_HANDLE;
    }
    // The mode: the size asked for (0 x 0: the largest, the first), nearest the refresh asked for.
    uint32_t want_w = (uint32_t)config().ps5_width, want_h = (uint32_t)config().ps5_height;
    int want_mhz = config().ps5_refresh_mhz;
    if (want_mhz <= 0) want_mhz = DEFAULT_REFRESH_MHZ;
    const VkExtent2D first = modes[0].parameters.visibleRegion;
    uint32_t pick = 0;
    long best = LONG_MIN;
    for (uint32_t i = 0; i < n; i++) {
        VkExtent2D e = modes[i].parameters.visibleRegion;
        int size_ok = want_w ? e.width == want_w && e.height == want_h : e.width == first.width && e.height == first.height;
        long off = labs((long)modes[i].parameters.refreshRate - want_mhz);
        if (off > (1 << 20) - 1) off = (1 << 20) - 1;
        long score = (size_ok ? 1L << 20 : 0) - off;
        if (score > best) best = score, pick = i;
    }
    for (uint32_t i = 0; i < n; i++)
        cio::log("gfx: PS5 display mode %ux%u at %.3f Hz%s", modes[i].parameters.visibleRegion.width,
               modes[i].parameters.visibleRegion.height, modes[i].parameters.refreshRate / 1000.0, i == pick ? " (chosen)" : "");
    if (want_w && (modes[pick].parameters.visibleRegion.width != want_w || modes[pick].parameters.visibleRegion.height != want_h))
        cio::log("gfx: PS5: no %ux%u mode (the configured size): the nearest refresh of another size is used", want_w, want_h);
    VkDisplaySurfaceCreateInfoKHR si = {
        .sType = VK_STRUCTURE_TYPE_DISPLAY_SURFACE_CREATE_INFO_KHR, .displayMode = modes[pick].displayMode,
        .planeIndex = 0, .planeStackIndex = 0, .transform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR, .globalAlpha = 1.0f,
        .alphaMode = VK_DISPLAY_PLANE_ALPHA_OPAQUE_BIT_KHR, .imageExtent = modes[pick].parameters.visibleRegion};
    uint32_t mhz = modes[pick].parameters.refreshRate;
    free(modes);
    VkSurfaceKHR surface = VK_NULL_HANDLE;
    r = create(inst, &si, NULL, &surface);
    if (r != VK_SUCCESS) {
        cio::log("gfx: PS5: vkCreateDisplayPlaneSurfaceKHR failed (VkResult %d)", (int)r);
        return VK_NULL_HANDLE;
    }
    VkBool32 ok = VK_FALSE;
    r = vkGetPhysicalDeviceSurfaceSupportKHR(phys, family, surface, &ok);
    if (r != VK_SUCCESS || !ok) {
        cio::log("gfx: PS5: queue family %u cannot present to the display (VkResult %d, supported %u)", family,
               (int)r, (unsigned)ok);
        vkDestroySurfaceKHR(inst, surface, NULL);
        return VK_NULL_HANDLE;
    }
    plat_xchg32(&g_w, (int32_t)si.imageExtent.width);
    plat_xchg32(&g_h, (int32_t)si.imageExtent.height);
    set_refresh(mhz / 1000.0);
    cio::log("gfx: PS5 display (%s): %ux%u at %.3f Hz", display.displayName ? display.displayName : "VideoOut",
           si.imageExtent.width, si.imageExtent.height, mhz / 1000.0);
    return surface;
}


void p_size(int *w, int *h) {
    if (config().headless) {
        *w = config().width, *h = config().height;   // the offscreen picture's size
        return;
    }
    *w = plat_cas32(&g_w, 0, 0), *h = plat_cas32(&g_h, 0, 0);
    if (!*w || !*h) *w = DEFAULT_W, *h = DEFAULT_H;   // before the surface: the size the display most likely has
}
int p_min(void) { return 0; }
void p_resize(int, int) {}   // the picture keeps the display mode's size
void p_set_mode(int, int) {}
int p_mode(void) { return CIO_MODE_BORDERLESS; }   // always full screen
void p_run(void (*fn)(void *), void *arg) { fn(arg); }
int p_hdr(float *w, float *h) { *w = *h = 0; return 0; }   // no HDR on the console yet
int p_monitor(int *w, int *h) {
    int cw = plat_cas32(&g_w, 0, 0), ch = plat_cas32(&g_h, 0, 0);
    if (!cw || !ch) return 0;
    *w = cw, *h = ch;
    return 1;
}
int p_desktop(int *w, int *h) {
    if (p_monitor(w, h)) return 1;
    *w = config().ps5_width ? config().ps5_width : DEFAULT_W, *h = config().ps5_height ? config().ps5_height : DEFAULT_H;
    return 1;
}
double p_density(void) { return 1.0; }
void p_probe(int what, int arg) {   // the events the console has none of are applied directly
    if (what == 0) focus_changed(arg);
}
void close_main(void *) { closed(); }
void p_close(void) {   // the menu's Quit: off the caller's thread, as the other back ends post it to their window thread
    if (!plat_thread_spawn(close_main, NULL, "close", 0)) closed();
}

}  // namespace

namespace cio::window {
const Backend backend_ps5 = {p_init, NULL, p_ext, p_presentable, p_open, p_surface, p_size, p_min, p_resize,
                             p_set_mode, p_mode, NULL, p_run, p_run, p_hdr, p_monitor, p_desktop, p_density, p_probe,
                             p_close};
}

// The system's launch screen (sce_sys/pic1) covers the display until the title takes it away: without this the game
// runs behind it (Hookshot's PS5 port, host/ps5/ps5_splash.c). The first present that succeeded takes it away.
extern "C" void cio_window_presented(void) {
    if (__atomic_fetch_add(&g_presents, 1, __ATOMIC_RELAXED)) return;
    int r = sceSystemServiceHideSplashScreen();
    char line[96];
    snprintf(line, sizeof line, "window: launch screen hidden at the first present (%#x)\n", (unsigned)r);
    sceKernelDebugOutText(0, line);
    cio::log("%.*s", (int)strlen(line) - 1, line);
}

extern "C" uint64_t cio_window_ps5_presents(void) {
    return __atomic_load_n(&g_presents, __ATOMIC_RELAXED);
}
