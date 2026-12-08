// SPDX-License-Identifier: GPL-3.0-or-later
// The PS5 driver kit's run-time checks and queries: the driver switches applied from the preset, the linked RADV
// region checked against the process's reservations, and the console's memory.
// Sources: the env.txt switches of DKB (tools/ps5/env.txt), Orbitals (tools/build/ps5/env.txt) and Grapnel
// (ps5/hookshot_env.default.txt); the memory query after Grapnel host/posix/ps5_early.c hos_ps5_memory_free @ 44047b8.
#include <stdio.h>
#include <string.h>

#include <ps5platform/memory.h>

#include "cradlegfx/driver_ps5.h"
#include "cradlegfx/diagnostics_ps5.h"
#include "../driver_int.h"

// ---- the switches

int cg_ps5_driver_env_apply(CgApplyReport *report) {
    char exe[512];
    const char *data = NULL;
    if (plat_exe_path(exe, sizeof exe)) {
        char *slash = strrchr(exe, '/');
        if (slash && slash != exe) *slash = 0, data = exe;
    }
    CgApplyReport r;
    int bad = cg_preset_apply(cg_preset_ps5(), NULL, data, &r);
    cg_drv_log("driver: PS5 preset applied: %d set, %d lists extended, %d kept from env.txt%s", r.set, r.merged, r.kept,
               bad ? " (some hang protections are OFF: see the WARNING lines)" : "");
    if (report) *report = r;
    return bad;
}

// ---- RADV's region

// tools/radv_build.py adds the member cg_radv_region.o, which defines this, to the archive it patches; the title links
// RADV's archive whole, so the symbol is there when the archive is one of the script's.
extern const uint64_t cg_ps5_radv_region_base __attribute__((weak));

uint64_t cg_ps5_radv_region_linked(void) {
    return &cg_ps5_radv_region_base ? cg_ps5_radv_region_base : CG_PS5_RADV_REGION_STOCK;
}

int cg_ps5_region_check(int old_window) {
    CgRange taken[5];
    int n = cg_ps5_fixed_ranges(taken, 4);
    if (old_window)
        taken[n++] = (CgRange){CG_PS5_OLD_WINDOW_BASE, CG_PS5_OLD_WINDOW_END - CG_PS5_OLD_WINDOW_BASE,
                               "the old plat_mem window"};
    if (plat_win_base())   // the window [base, limit) (its dirty table is in the image's .lazybss)
        taken[n++] = cg_ps5_win_range(plat_win_base(), plat_win_span(), plat_win_limit());
    uint64_t base = cg_ps5_radv_region_linked();
    char why[256];
    if (cg_ps5_region_fits(base, taken, n, why, sizeof why)) {
        cg_drv_log("driver: RADV's device memory at %#llx fits the title's layout", (unsigned long long)base);
        return 1;
    }
    uint64_t place = cg_ps5_region_place(taken, n, 0);
    cg_drv_log("driver: FATAL: RADV's device memory as linked (%#llx): %s; %s%#llx", (unsigned long long)base, why,
               place ? "link with tools/radv_build.py --region " : "no base fits this layout ",
               (unsigned long long)place);
    return 0;
}

// ---- memory

int cg_ps5_memory(CgPs5Memory *m) {
    memset(m, 0, sizeof *m);
    struct ps5_memory_stats s;
    if (ps5_memory_query(&s)) {
        m->total = s.total_bytes, m->free = s.free_bytes, m->largest = s.largest_bytes, m->flexible = s.flexible_bytes;
        m->free_ranges = s.free_ranges, m->walked = 1;
        return 1;
    }
    // The walk failed (it gives up past 8192 questions to the kernel): the largest free piece, one question, stands
    // for the free memory, never more than the truth, so a floor still stops the title early rather than late.
    uint64_t avail = 0, swap_free = 0, total = 0;
    int has_swap = 0;
    if (!plat_mem_avail(&avail, &swap_free, &total, &has_swap)) return 0;
    m->total = total, m->free = m->largest = avail;
    return 1;
}

// These entry points fill the status gap in Vulkan's void swapchain destruction.
extern VkResult wsi_videoout_wait_displayed(uint64_t target, uint64_t *shown);
extern VkResult wsi_videoout_finish(int final);

VkResult cg_ps5_wait_displayed(uint64_t target, uint64_t *shown) {
    return wsi_videoout_wait_displayed(target, shown);
}

VkResult cg_ps5_finish_display(int final) {
    return wsi_videoout_finish(final);
}
