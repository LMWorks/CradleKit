// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "cradleio/cio_window.h"

// The core draws offscreen here; io/ is not linked (tools/build.py): these stand in for io/window's entry points
#ifdef _WIN32
// A MinGW weak definition does not satisfy an undefined symbol from a COFF archive.
#define CG_WINDOW_STUB
#else
#define CG_WINDOW_STUB __attribute__((weak))
#endif
extern "C" {
CG_WINDOW_STUB int cio_window_init(const CioWindowConfig *cfg) { (void)cfg; return 0; }
CG_WINDOW_STUB int cio_window_main_thread(void) { return 0; }
CG_WINDOW_STUB int cio_window_vk_extensions(const char **out, int max) { (void)out, (void)max; return 0; }
CG_WINDOW_STUB int cio_window_open(void) { return 0; }
CG_WINDOW_STUB VkSurfaceKHR cio_window_surface(VkInstance i, VkPhysicalDevice p, uint32_t f) {
    (void)i, (void)p, (void)f;
    return VK_NULL_HANDLE;
}
CG_WINDOW_STUB void cio_window_size(int *w, int *h) { *w = 0, *h = 0; }
CG_WINDOW_STUB void cio_window_mark_dirty(void) {}
CG_WINDOW_STUB int cio_window_take_dirty(void) { return 0; }
CG_WINDOW_STUB void cio_window_presented(void) {}
#ifdef _WIN32
static int window_test_keepalives;
CG_WINDOW_STUB void cio_window_display_keepalive(void) { ++window_test_keepalives; }
static int (*window_test_blit)(const void *, int, int);
CG_WINDOW_STUB int cio_window_blit_bgra(const void *pixels, int w, int h) {
    return window_test_blit && window_test_blit(pixels, w, h);
}
#endif
}
#undef CG_WINDOW_STUB
