// SPDX-License-Identifier: GPL-3.0-or-later
// Sources: DKB Recomp runtime/gfx_window_ps5.c @ 465a0f1 (wsys_surface, wsys_presented), Orbitals' copy of it
// (runtime/gfx/nvn/host/gfx_window_ps5.c, working tree of 2026-11-29), Grapnel gpu/vk/vk_ps5.cpp ps5_display_surface
// @ 44047b8 (GPL-3.0-or-later): the three make the surface the same way, after PS5_Vulkan's smoke title and
// ProsperoEden.
//
// The display surface of a PS5 title. The console has no window system: the picture is a VK_KHR_display plane over
// VideoOut (instance extensions VK_KHR_surface and VK_KHR_display): the first display, one of its modes, plane 0,
// identity transform, opaque. The swapchain is the runtime's as on every host: the surface's currentExtent is the
// mode's size, FIFO (paced by VideoOut's flips) the one present mode, and PS5_Mesa's WSI (wsi_common_videoout.c) offers
// B8G8R8A8_UNORM with TRANSFER_DST among the usages. The modes: 3840x2160, 2560x1440 and 1920x1080, largest first,
// each size's 119.88 Hz mode (when param.json declares the high frame rate and the display takes it) before its 59.94 Hz
// one; VideoOut scales the mode to the screen.
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#include "cradlegfx/driver_ps5.h"
#include "../driver_int.h"

int sceSystemServiceHideSplashScreen(void);

int cg_ps5_display_extensions(const char **out, int max) {
    if (max < 2) return 0;
    out[0] = VK_KHR_SURFACE_EXTENSION_NAME;
    out[1] = VK_KHR_DISPLAY_EXTENSION_NAME;
    return 2;
}

VkSurfaceKHR cg_ps5_display_surface(VkInstance inst, VkPhysicalDevice phys, uint32_t present_family, uint32_t want_w,
                                    uint32_t want_h, uint32_t want_mhz, CgDisplayMode *mode) {
    PFN_vkGetPhysicalDeviceDisplayPropertiesKHR get_displays =
        (PFN_vkGetPhysicalDeviceDisplayPropertiesKHR)vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceDisplayPropertiesKHR");
    PFN_vkGetDisplayModePropertiesKHR get_modes =
        (PFN_vkGetDisplayModePropertiesKHR)vkGetInstanceProcAddr(inst, "vkGetDisplayModePropertiesKHR");
    PFN_vkCreateDisplayPlaneSurfaceKHR create =
        (PFN_vkCreateDisplayPlaneSurfaceKHR)vkGetInstanceProcAddr(inst, "vkCreateDisplayPlaneSurfaceKHR");
    PFN_vkGetPhysicalDeviceSurfaceSupportKHR supports =
        (PFN_vkGetPhysicalDeviceSurfaceSupportKHR)vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceSurfaceSupportKHR");
    PFN_vkDestroySurfaceKHR destroy = (PFN_vkDestroySurfaceKHR)vkGetInstanceProcAddr(inst, "vkDestroySurfaceKHR");
    if (!get_displays || !get_modes || !create || !supports || !destroy) {
        cg_drv_log("vk: PS5: VK_KHR_display's commands are missing (was VK_KHR_display enabled?)");
        return VK_NULL_HANDLE;
    }
    uint32_t n = 1;
    VkDisplayPropertiesKHR display;
    memset(&display, 0, sizeof display);
    VkResult r = get_displays(phys, &n, &display);
    if ((r != VK_SUCCESS && r != VK_INCOMPLETE) || !n) {
        cg_drv_log("vk: PS5: no display (VkResult %d, %u displays)", (int)r, n);
        return VK_NULL_HANDLE;
    }
    // Every mode, however many the TV offers: a fixed-size query failed on a TV with more than two (Grapnel).
    VkDisplayModePropertiesKHR *modes = NULL;
    do {
        n = 0;
        r = get_modes(phys, display.display, &n, NULL);
        if (r != VK_SUCCESS || !n) break;
        free(modes);
        modes = calloc(n, sizeof *modes);
        if (!modes) {
            r = VK_ERROR_OUT_OF_HOST_MEMORY;
            break;
        }
        r = get_modes(phys, display.display, &n, modes);
    } while (r == VK_INCOMPLETE);
    CgDisplayMode *ms = modes && n ? calloc(n, sizeof *ms) : NULL;
    if (r != VK_SUCCESS || !n || !modes || !ms) {
        cg_drv_log("vk: PS5: the display %s has no modes (VkResult %d)", display.displayName ? display.displayName : "?",
                   (int)r);
        free(modes);
        free(ms);
        return VK_NULL_HANDLE;
    }
    for (uint32_t i = 0; i < n; i++)
        ms[i] = (CgDisplayMode){modes[i].parameters.visibleRegion.width, modes[i].parameters.visibleRegion.height,
                                modes[i].parameters.refreshRate};
    int size_found = 0;
    uint32_t pick = cg_display_pick(ms, n, want_w, want_h, want_mhz, &size_found);
    for (uint32_t i = 0; i < n; i++)
        cg_drv_log("vk: PS5 display mode %ux%u at %.3f Hz%s", ms[i].width, ms[i].height, ms[i].refresh_mhz / 1000.0,
                   i == pick ? " (chosen)" : "");
    if (want_w && !size_found)
        cg_drv_log("vk: PS5: no %ux%u mode: the nearest refresh of another size is used", want_w, want_h);
    VkDisplaySurfaceCreateInfoKHR si = {
        .sType = VK_STRUCTURE_TYPE_DISPLAY_SURFACE_CREATE_INFO_KHR, .displayMode = modes[pick].displayMode,
        .planeIndex = 0, .planeStackIndex = 0, .transform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR, .globalAlpha = 1.0f,
        .alphaMode = VK_DISPLAY_PLANE_ALPHA_OPAQUE_BIT_KHR, .imageExtent = modes[pick].parameters.visibleRegion};
    CgDisplayMode chosen = ms[pick];
    free(modes);
    free(ms);
    VkSurfaceKHR surface = VK_NULL_HANDLE;
    r = create(inst, &si, NULL, &surface);
    if (r != VK_SUCCESS) {
        cg_drv_log("vk: PS5: vkCreateDisplayPlaneSurfaceKHR failed (VkResult %d)", (int)r);
        return VK_NULL_HANDLE;
    }
    VkBool32 ok = VK_FALSE;
    r = supports(phys, present_family, surface, &ok);
    if (r != VK_SUCCESS || !ok) {
        cg_drv_log("vk: PS5: queue family %u cannot present to the display (VkResult %d, supported %u)", present_family,
                   (int)r, (unsigned)ok);
        destroy(inst, surface, NULL);
        return VK_NULL_HANDLE;
    }
    if (mode) *mode = chosen;
    cg_drv_log("vk: PS5 display (%s): %ux%u at %.3f Hz", display.displayName ? display.displayName : "VideoOut",
               chosen.width, chosen.height, chosen.refresh_mhz / 1000.0);
    return surface;
}

// The system's launch screen (sce_sys/pic1) covers the display until the title takes it away: without this the game
// runs behind it (Hookshot's host/ps5/ps5_splash.c, DKB's and Orbitals' wsys_presented). The first present that
// succeeded takes it away, so what shows next is a frame the game drew.
void cg_ps5_display_presented(void) {
    static volatile int done;
    if (__atomic_load_n(&done, __ATOMIC_RELAXED) || __atomic_exchange_n(&done, 1, __ATOMIC_ACQ_REL)) return;
    int r = sceSystemServiceHideSplashScreen();
    cg_drv_log("vk: PS5: launch screen hidden at the first present (%#x)", (unsigned)r);
}
