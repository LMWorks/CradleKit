// SPDX-License-Identifier: GPL-3.0-or-later
// The PS5 driver kit (gfx/driver/README.md): RADV linked into the title, its device-memory region, the Vulkan entry
// points without a loader, the VK_KHR_display surface over VideoOut, the driver switches and the console's memory.
//
// The region arithmetic and the display mode choice are pure logic, built on every target (the host tests run them);
// the rest exists on the PS5 only (gfx/driver/ps5/).
#ifndef CRADLEGFX_DRIVER_PS5_H
#define CRADLEGFX_DRIVER_PS5_H

#include <stddef.h>
#include <stdint.h>

#include <vulkan/vulkan.h>

#include "cradlegfx/driver.h"

#ifdef __cplusplus
extern "C" {
#endif

// ---- RADV's device-memory region (pure logic)

// PS5_Mesa hands GPU-visible memory out in 2 MiB granules of a 256 GiB region at 0x40_0000_0000, at hints that go up
// from the base as granules are taken. A title whose own reservations overlap it gets the region moved when it is
// linked (tools/radv_build.py rewrites the archive's immediates).
#define CG_PS5_RADV_REGION_STOCK 0x4000000000ull   // PS5_Mesa's base (radv_ps5_platform.c RADV_PS5_REGION_BASE)
#define CG_PS5_RADV_REGION_SIZE 0x4000000000ull    // 256 GiB (radv_ps5_vrange_space_bytes)
#define CG_PS5_RADV_GRANULE 0x200000ull            // 2 MiB (RADV_PS5_LARGE_BYTES)
// The end of what the kernel grants a title: Grapnel's probe found the map ending at 0xFC_0000_0000 (the last 16 GiB
// slot below 1 TiB refused, firmware 12.60; docs/ps5-port.md section 1b).
#define CG_PS5_MAP_END 0xFC00000000ull
// RADV's 32-bit window [8 GiB, 12 GiB) and the payload SDK's platform heap [128 GiB, 144 GiB).
#define CG_PS5_RADV_WINDOW32_BASE 0x200000000ull
#define CG_PS5_RADV_WINDOW32_SIZE 0x100000000ull
#define CG_PS5_PLATFORM_HEAP_BASE 0x2000000000ull
#define CG_PS5_PLATFORM_HEAP_SIZE 0x400000000ull
// CradleKit's old plat_mem_* window (src/ps5/ps5_mem.c), which DKB's and Orbitals' ports reserve at load. A title uses
// it (RADV's region moved to 0x80_0000_0000) or plat_win_* (stock region), never both (platform.h).
#define CG_PS5_OLD_WINDOW_BASE 0x2400000000ull
#define CG_PS5_OLD_WINDOW_END 0x8000000000ull

typedef struct CgRange {
    uint64_t base, size;
    const char *name;
} CgRange;

// The ranges every title has besides its own: RADV's 32-bit window and the platform heap. Returns how many (2) were
// written to out (max permitting).
int cg_ps5_fixed_ranges(CgRange *out, int max);
// 1 when RADV's region at base fits beside taken[0..n): granule-aligned, at or above 2^38 (RADV's replay paths test a
// replayed address against the base as va >> 38), below CG_PS5_MAP_END, overlapping none of them; else 0 with the
// reason in why (may be NULL).
int cg_ps5_region_fits(uint64_t base, const CgRange *taken, int n, char *why, size_t cap);
// What plat_win_* reserves for a window of that base, span and limit (0: plat_win_init's defaults): [base, limit),
// [0x80_0000_0000, 0xFC_0000_0000) by default, right above the stock region [0x40_0000_0000, 0x80_0000_0000). (Its
// dirty table is in the title's image, .lazybss: not a range of its own here.)
CgRange cg_ps5_win_range(uint64_t base, uint64_t span, uint64_t limit);
// The lowest granule-aligned base at or above lo where the region fits, 0 when there is none below CG_PS5_MAP_END.
uint64_t cg_ps5_region_place(const CgRange *taken, int n, uint64_t lo);
// The three 64-bit immediates of radv_ps5_platform.c's object that hold the base (base, -base, base - 1), as the
// archive has them for old_base and as they become for new_base. The patch rewrites old[i] into new[i] in every .text
// section but leaves old[0] in radv_ps5_vrange_space_bytes, where the same value is the region's size.
void cg_ps5_region_immediates(uint64_t old_base, uint64_t new_base, uint64_t old_imm[3], uint64_t new_imm[3]);

// What a title linked: the base tools/radv_build.py recorded in the archive (the symbol cg_ps5_radv_region_base of
// the member cg_radv_region.o), CG_PS5_RADV_REGION_STOCK for an archive it did not make. PS5 only (0 elsewhere).
uint64_t cg_ps5_radv_region_linked(void);
// Checks at start, before vkCreateInstance, that the linked region overlaps nothing the process reserved: the fixed
// ranges, the old window when old_window is 1, and plat_win's window once plat_win_init has made it
// (cg_ps5_win_range). 1 when it fits;
// 0 with an error line in the log (the runtime should stop: RADV would map device memory over guest memory).
int cg_ps5_region_check(int old_window);

// ---- the Vulkan entry points without a loader (PS5 only)

// A title has no Vulkan loader: RADV is linked in whole and exports only the ICD interface. The library defines every
// command of vulkan_core.h (but vkCreateInstance and vkGetInstanceProcAddr, written by hand) as a one-instruction
// trampoline through a table filled from vk_icdGetInstanceProcAddr: the global commands before main, the rest when
// vkCreateInstance returns. A command the driver lacks stops the title with its name in the log instead of jumping
// to 0. Nothing to call: a runtime that calls vkCreateBuffer links the trampolines in.
int cg_ps5_vk_count(void);                 // commands with a trampoline
const char *cg_ps5_vk_name(int i);         // NULL out of range
int cg_ps5_vk_resolved(void);              // trampolines that reach the driver now

// ---- the display (VK_KHR_display over VideoOut)

typedef struct CgDisplayMode {
    uint32_t width, height, refresh_mhz;
} CgDisplayMode;

// Pure logic. "<w>x<h>" into *w, *h: 1; 0 x 0 (the display's largest) for NULL or ""; 0 when malformed.
int cg_display_parse_size(const char *s, uint32_t *w, uint32_t *h);
// The mode to take of modes[0..n) (the display's order: largest first): the size asked for (0 x 0: the first mode's)
// at the refresh nearest want_mhz (0: 59940). Returns its index; *size_found 0 when no mode had the size (the nearest
// refresh of another size is taken then). 0 for n == 0.
uint32_t cg_display_pick(const CgDisplayMode *modes, uint32_t n, uint32_t want_w, uint32_t want_h, uint32_t want_mhz,
                         int *size_found);

// PS5 only. The instance extensions the display needs (VK_KHR_surface, VK_KHR_display); returns how many were written.
int cg_ps5_display_extensions(const char **out, int max);
// The surface: the first display, the mode cg_display_pick chooses, plane 0, identity transform, opaque; then checks
// that queue family present_family can present to it. The chosen mode in *mode. VK_NULL_HANDLE on failure (logged).
// The swapchain is the runtime's: the surface's currentExtent is the mode's size, FIFO paced by VideoOut's flips.
VkSurfaceKHR cg_ps5_display_surface(VkInstance instance, VkPhysicalDevice phys, uint32_t present_family,
                                    uint32_t want_w, uint32_t want_h, uint32_t want_mhz, CgDisplayMode *mode);
// Call after each successful vkQueuePresentKHR: the first one takes the system's launch screen away
// (sceSystemServiceHideSplashScreen); without it the game runs behind the title's pic1 for good.
void cg_ps5_display_presented(void);

// ---- the driver's switches

// cg_preset_apply of the PS5 preset to the process's environment, ${DATA} being the data root (plat_exe_path's
// folder). Call first in main, before vkCreateInstance; env.txt (read before main by the platform layer) wins over
// the preset. Returns the number of hang-class switches env.txt overrode (0: the console runs with every protection).
// Off the PS5 it does nothing and returns 0.
int cg_ps5_driver_env_apply(CgApplyReport *report);

// ---- memory

typedef struct CgPs5Memory {
    uint64_t total;          // direct memory of the title
    uint64_t free;           // free now, all pieces summed
    uint64_t largest;        // the largest free piece (what an allocation of one piece can have)
    uint64_t flexible;       // free flexible memory (the 448 MiB pool that loaded segments and libc stacks use)
    uint32_t free_ranges;    // how many free pieces; 0 when not walked
    int walked;              // 1: free is the sum of the pieces; 0: the walk failed and free is the largest piece
} CgPs5Memory;

// A snapshot of the console's memory (the payload SDK's ps5_memory_query; when its walk fails, the largest free piece
// stands for the free memory: never more than the truth). 1 when known. Not from a signal handler. 0 off the PS5.
int cg_ps5_memory(CgPs5Memory *m);
// cg_mem_level for an allocation of want bytes now, with the PS5 preset's cg.memory_floor_mib and
// cg.evict_keep_free_mib (CG_MEM_OK when the memory is unknown).
CgMemLevel cg_ps5_memory_level(uint64_t want);

#ifdef __cplusplus
}
#endif

#endif
