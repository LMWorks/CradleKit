// SPDX-License-Identifier: GPL-3.0-or-later
// The PS5 driver kit's pure logic, built on every target so that the host tests run it: RADV's region beside the
// title's reservations, the immediates the region patch rewrites, the display mode choice. And what driver_ps5.h
// promises off the console (the calls that do nothing there).
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cradlegfx/driver_ps5.h"
#include "driver_int.h"

extern "C" int cg_ps5_fixed_ranges(CgRange *out, int max) {
    const CgRange fixed[] = {
        {CG_PS5_RADV_WINDOW32_BASE, CG_PS5_RADV_WINDOW32_SIZE, "RADV's 32-bit window"},
        {CG_PS5_PLATFORM_HEAP_BASE, CG_PS5_PLATFORM_HEAP_SIZE, "the platform heap"},
    };
    int n = 0;
    for (const CgRange &r : fixed)
        if (n < max) out[n++] = r;
    return n;
}

extern "C" int cg_ps5_region_fits(uint64_t base, const CgRange *taken, int n, char *why, size_t cap) {
    typedef unsigned long long ull;
    const uint64_t end = base + CG_PS5_RADV_REGION_SIZE;
    char dummy[1];
    if (!why || !cap) why = dummy, cap = sizeof dummy;
    *why = 0;
    if (base % CG_PS5_RADV_GRANULE) {
        snprintf(why, cap, "the base %#llx is not a multiple of the 2 MiB granule", (ull)base);
        return 0;
    }
    if (base < (1ull << 38)) {
        snprintf(why, cap, "the base %#llx is below 2^38, which RADV's replay paths test as va >> 38", (ull)base);
        return 0;
    }
    if (end > CG_PS5_MAP_END || end < base) {
        snprintf(why, cap, "the region ends at %#llx, past the end of a title's map (%#llx)", (ull)end,
                 (ull)CG_PS5_MAP_END);
        return 0;
    }
    for (int i = 0; i < n; i++) {
        const CgRange &r = taken[i];
        if (r.size && base < r.base + r.size && r.base < end) {
            snprintf(why, cap, "the region [%#llx, %#llx) overlaps %s [%#llx, %#llx)", (ull)base, (ull)end,
                     r.name ? r.name : "a reserved range", (ull)r.base, (ull)(r.base + r.size));
            return 0;
        }
    }
    return 1;
}

extern "C" CgRange cg_ps5_win_range(uint64_t base, uint64_t span, uint64_t limit) {
    if (!base) base = PLAT_WIN_DEFAULT_BASE;
    if (!span) span = PLAT_WIN_DEFAULT_SPAN;
    if (!limit) {   // plat_win_init's rule: base + span, capped at the default limit when the window starts below it
        limit = base + span;
        if (base < PLAT_WIN_DEFAULT_LIMIT && limit > PLAT_WIN_DEFAULT_LIMIT) limit = PLAT_WIN_DEFAULT_LIMIT;
    }
    return CgRange{base, limit - base, "plat_win's window"};
}

static uint64_t granule_up(uint64_t a) { return (a + CG_PS5_RADV_GRANULE - 1) & ~(CG_PS5_RADV_GRANULE - 1); }

extern "C" uint64_t cg_ps5_region_place(const CgRange *taken, int n, uint64_t lo) {
    uint64_t from = granule_up(lo) < (1ull << 38) ? 1ull << 38 : granule_up(lo);
    // The lowest base that fits is lo itself or the end of a taken range.
    uint64_t best = 0;
    for (int i = -1; i < n; i++) {
        uint64_t c = i < 0 ? from : granule_up(taken[i].base + taken[i].size);
        if (c >= from && (!best || c < best) && cg_ps5_region_fits(c, taken, n, nullptr, 0)) best = c;
    }
    return best;
}

extern "C" void cg_ps5_region_immediates(uint64_t old_base, uint64_t new_base, uint64_t old_imm[3], uint64_t new_imm[3]) {
    old_imm[0] = old_base, old_imm[1] = (uint64_t)0 - old_base, old_imm[2] = old_base - 1;
    new_imm[0] = new_base, new_imm[1] = (uint64_t)0 - new_base, new_imm[2] = new_base - 1;
}

// ---- the display mode

extern "C" int cg_display_parse_size(const char *s, uint32_t *w, uint32_t *h) {
    *w = *h = 0;
    if (!s || !*s) return 1;
    char *e = nullptr;
    unsigned long a = strtoul(s, &e, 10);
    if (e == s || (*e != 'x' && *e != 'X')) return 0;
    const char *t = e + 1;
    unsigned long b = strtoul(t, &e, 10);
    if (e == t || *e || !a || !b || a > 16384 || b > 16384) return 0;
    *w = (uint32_t)a, *h = (uint32_t)b;
    return 1;
}

extern "C" uint32_t cg_display_pick(const CgDisplayMode *modes, uint32_t n, uint32_t want_w, uint32_t want_h,
                                    uint32_t want_mhz, int *size_found) {
    if (size_found) *size_found = 0;
    if (!n) return 0;
    if (!want_mhz) want_mhz = 59940;
    const CgDisplayMode first = modes[0];
    uint32_t pick = 0;
    long best = LONG_MIN;
    int found = 0;
    for (uint32_t i = 0; i < n; i++) {
        const CgDisplayMode &m = modes[i];
        int size_ok = want_w ? m.width == want_w && m.height == want_h : m.width == first.width && m.height == first.height;
        long off = labs((long)m.refresh_mhz - (long)want_mhz);
        if (off > (1L << 20) - 1) off = (1L << 20) - 1;
        long score = (size_ok ? 1L << 20 : 0) - off;
        found |= size_ok;
        if (score > best) best = score, pick = i;
    }
    if (size_found) *size_found = found;
    return pick;
}

#ifndef __PROSPERO__
// ---- off the console

extern "C" uint64_t cg_ps5_radv_region_linked(void) { return 0; }
extern "C" int cg_ps5_region_check(int old_window) {
    (void)old_window;
    return 1;
}
extern "C" int cg_ps5_driver_env_apply(CgApplyReport *report) {
    if (report) *report = CgApplyReport{};
    return 0;
}
extern "C" int cg_ps5_memory(CgPs5Memory *m) {
    *m = CgPs5Memory{};
    return 0;
}
#endif

extern "C" CgMemLevel cg_ps5_memory_level(uint64_t want) {
    CgPs5Memory m;
    if (!cg_ps5_memory(&m)) return CG_MEM_OK;
    const CgPreset *p = cg_preset_ps5();
    return cg_mem_level(m.free, want, (uint64_t)cg_preset_int(p, "cg.memory_floor_mib", 192),
                        (uint64_t)cg_preset_int(p, "cg.evict_keep_free_mib", 0));
}
