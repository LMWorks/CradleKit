// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "cradleio/cio_window.h"

// The core draws offscreen here; io/ is not linked (tools/build.py): these stand in for io/window's entry points
extern "C" {
__attribute__((weak)) int cio_window_init(const CioWindowConfig *cfg) { (void)cfg; return 0; }
__attribute__((weak)) int cio_window_main_thread(void) { return 0; }
__attribute__((weak)) int cio_window_vk_extensions(const char **out, int max) { (void)out, (void)max; return 0; }
__attribute__((weak)) int cio_window_open(void) { return 0; }
__attribute__((weak)) VkSurfaceKHR cio_window_surface(VkInstance i, VkPhysicalDevice p, uint32_t f) {
    (void)i, (void)p, (void)f;
    return VK_NULL_HANDLE;
}
__attribute__((weak)) void cio_window_size(int *w, int *h) { *w = 0, *h = 0; }
__attribute__((weak)) void cio_window_mark_dirty(void) {}
__attribute__((weak)) int cio_window_take_dirty(void) { return 0; }
__attribute__((weak)) void cio_window_presented(void) {}
}
