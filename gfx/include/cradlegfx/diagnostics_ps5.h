// SPDX-License-Identifier: GPL-3.0-or-later
#ifndef CRADLEGFX_DIAGNOSTICS_PS5_H
#define CRADLEGFX_DIAGNOSTICS_PS5_H

#include <vulkan/vulkan.h>

#ifdef __cplusplus
extern "C" {
#endif

// Run one offscreen GPU clear and readback, then exit the process.
#ifdef __cplusplus
[[noreturn]]
#else
_Noreturn
#endif
void cg_ps5_gpu_selftest(void);

// VideoOut reports the displayed flip id. Wait for target only after it was queued.
VkResult cg_ps5_wait_displayed(uint64_t target, uint64_t *shown);
// Drain the worker and scanout. A final drain also closes the queue to new presents.
VkResult cg_ps5_finish_display(int final);

#ifdef __cplusplus
}
#endif
#endif
