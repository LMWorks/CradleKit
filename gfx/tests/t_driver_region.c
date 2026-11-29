// SPDX-License-Identifier: GPL-3.0-or-later
// The PS5 driver kit's pure logic on the host: RADV's region beside the layouts the three projects run and the one
// CradleKit's plat_win makes (stock region right below its window), the immediates the region patch rewrites, the
// display mode choice, the memory-pressure rule, and the compile threads' stacks.
#include <stdio.h>
#include <string.h>

#include "t.h"
#include "cradlegfx/driver_ps5.h"

#define GIB (1ull << 30)

static void quiet(const char *line) { (void)line; }

static int with_fixed(CgRange *r, int n, CgRange extra) {
    r[n] = extra;
    return n + 1;
}

static volatile size_t compile_stack;
static volatile int compile_ok = -1;
static void compile_main(void *arg) {
    (void)arg;
    compile_stack = cg_driver_stack_bytes();
    compile_ok = cg_driver_stack_ok();
}

int main(void) {
    cg_driver_log_hook(quiet);
    char why[256];

    // The immediates: base, -base, base - 1 (what tools/radv_build.py rewrites).
    uint64_t o[3], nw[3];
    cg_ps5_region_immediates(CG_PS5_RADV_REGION_STOCK, 0x8000000000ull, o, nw);
    T_EQ_U64(o[0], 0x4000000000ull);
    T_EQ_U64(o[1], 0xffffffc000000000ull);
    T_EQ_U64(o[2], 0x3fffffffffull);
    T_EQ_U64(nw[0], 0x8000000000ull);
    T_EQ_U64(nw[1], 0xffffff8000000000ull);
    T_EQ_U64(nw[2], 0x7fffffffffull);

    CgRange fixed[8];
    int nf = cg_ps5_fixed_ranges(fixed, 8);
    T_EQ_U64(nf, 2);

    // DKB and Orbitals today: the old plat_mem window [0x24_0000_0000, 0x80_0000_0000); RADV moved to 0x80_0000_0000.
    CgRange dkb[8];
    memcpy(dkb, fixed, sizeof fixed);
    int nd = with_fixed(dkb, nf, (CgRange){CG_PS5_OLD_WINDOW_BASE, CG_PS5_OLD_WINDOW_END - CG_PS5_OLD_WINDOW_BASE, "old"});
    T_CHECK(cg_ps5_region_fits(0x8000000000ull, dkb, nd, why, sizeof why));
    T_CHECK(!cg_ps5_region_fits(CG_PS5_RADV_REGION_STOCK, dkb, nd, why, sizeof why) && strstr(why, "overlaps old"));
    T_EQ_U64(cg_ps5_region_place(dkb, nd, 0), 0x8000000000ull);

    // Grapnel: its window [0x80_0000_0000, 0xFC_0000_0000) (496 GiB), RADV where PS5_Mesa puts it.
    CgRange grap[8];
    memcpy(grap, fixed, sizeof fixed);
    int ng = with_fixed(grap, nf, (CgRange){0x8000000000ull, 496 * GIB, "Grapnel's window"});
    T_CHECK(cg_ps5_region_fits(CG_PS5_RADV_REGION_STOCK, grap, ng, why, sizeof why));
    T_CHECK(!cg_ps5_region_fits(0x8000000000ull, grap, ng, why, sizeof why));
    T_EQ_U64(cg_ps5_region_place(grap, ng, 0), CG_PS5_RADV_REGION_STOCK);

    // CradleKit's plat_win with its defaults, the layout of every OS: the window [0x80_0000_0000, 0xFC_0000_0000) (its
    // dirty table is in the image's .lazybss); RADV's stock region right below it fits, and is the lowest base.
    CgRange pw = cg_ps5_win_range(0, 0, 0);
    T_EQ_U64(pw.base, 0x8000000000ull);
    T_EQ_U64(pw.base + pw.size, 0xFC00000000ull);
    T_EQ_U64(pw.base + pw.size, CG_PS5_MAP_END);   // the window ends where a title's map does
    T_EQ_U64(pw.base, CG_PS5_RADV_REGION_STOCK + CG_PS5_RADV_REGION_SIZE);   // and starts where the stock region ends
    CgRange pw2 = cg_ps5_win_range(PLAT_WIN_DEFAULT_BASE, PLAT_WIN_DEFAULT_SPAN, PLAT_WIN_DEFAULT_LIMIT);
    T_EQ_U64(pw2.size, 496 * GIB);
    T_EQ_U64(cg_ps5_win_range(0x4000000000ull, 0x4000000000ull, 0).size, 256 * GIB);   // a window moved down: base + span
    CgRange win[8];
    memcpy(win, fixed, sizeof fixed);
    int nw2 = with_fixed(win, nf, pw);
    T_CHECK(cg_ps5_region_fits(CG_PS5_RADV_REGION_STOCK, win, nw2, why, sizeof why));
    T_EQ_U64(cg_ps5_region_place(win, nw2, 0), CG_PS5_RADV_REGION_STOCK);
    T_CHECK(!cg_ps5_region_fits(0x8000000000ull, win, nw2, why, sizeof why) && strstr(why, "plat_win's window"));
    // Beside the old window: no base fits (it overlaps the stock region), which is why a PS5 title uses one interface
    // or the other and ps5_window.c refuses while the old window is reserved.
    CgRange both[8];
    memcpy(both, dkb, sizeof dkb);
    int nb = with_fixed(both, nd, pw);
    T_EQ_U64(cg_ps5_region_place(both, nb, 0), 0);
    // The old placement (the table right below the window, [0x7F_F800_0000, 0x80_0000_0000)) took the stock region's
    // top 128 MiB: nothing fitted.
    const uint64_t table = 0x8000000000ull / 4096;
    CgRange old[8];
    memcpy(old, fixed, sizeof fixed);
    int no = with_fixed(old, nf, (CgRange){0x8000000000ull - table, 496 * GIB + table, "the old table and window"});
    T_EQ_U64(cg_ps5_region_place(old, no, 0), 0);
    // Grapnel's window matches plat_win's to the byte.
    T_EQ_U64(grap[nf].base, pw.base);
    T_EQ_U64(grap[nf].size, pw.size);

    // The rules: the granule, 2^38, the map's end.
    T_CHECK(!cg_ps5_region_fits(0x8000100000ull, NULL, 0, why, sizeof why) && strstr(why, "granule"));
    T_CHECK(!cg_ps5_region_fits(0x1100000000ull, NULL, 0, why, sizeof why) && strstr(why, "2^38"));
    T_CHECK(!cg_ps5_region_fits(0xC000000000ull, NULL, 0, why, sizeof why) && strstr(why, "map"));
    T_CHECK(cg_ps5_region_fits(0xBC00000000ull, NULL, 0, NULL, 0));   // ends exactly at the map's end
    T_EQ_U64(cg_ps5_region_place(NULL, 0, 0), 1ull << 38);
    T_EQ_U64(cg_ps5_region_place(NULL, 0, 0x8000000001ull), 0x8000200000ull);   // rounded up to a granule

    // The display: the size asked for at the refresh nearest the one asked for; else the first mode's size.
    const CgDisplayMode modes[] = {{3840, 2160, 119880}, {3840, 2160, 59940}, {2560, 1440, 119880},
                                   {2560, 1440, 59940},  {1920, 1080, 59940}};
    int found = -1;
    T_EQ_U64(cg_display_pick(modes, 5, 0, 0, 0, &found), 1);
    T_EQ_U64(found, 1);
    T_EQ_U64(cg_display_pick(modes, 5, 2560, 1440, 0, &found), 3);
    T_EQ_U64(cg_display_pick(modes, 5, 2560, 1440, 119880, &found), 2);
    T_EQ_U64(cg_display_pick(modes, 5, 1920, 1080, 119880, &found), 4);
    T_EQ_U64(cg_display_pick(modes, 5, 1280, 720, 59940, &found), 1);   // no such size: the nearest refresh
    T_EQ_U64(found, 0);
    T_EQ_U64(cg_display_pick(modes, 0, 0, 0, 0, &found), 0);
    uint32_t w, h;
    T_CHECK(cg_display_parse_size("2560x1440", &w, &h) && w == 2560 && h == 1440);
    T_CHECK(cg_display_parse_size("", &w, &h) && w == 0 && h == 0);
    T_CHECK(cg_display_parse_size(NULL, &w, &h) && w == 0);
    T_CHECK(!cg_display_parse_size("2560*1440", &w, &h));
    T_CHECK(!cg_display_parse_size("2560x", &w, &h));
    T_CHECK(!cg_display_parse_size("0x1440", &w, &h));
    T_CHECK(!cg_display_parse_size("2560x1440p", &w, &h));

    // The memory rule (Grapnel's floor: free - want under the floor stops the title).
    const uint64_t MIB = 1 << 20;
    T_EQ_U64(cg_mem_level(4096 * MIB, 0, 192, 1200), CG_MEM_OK);
    T_EQ_U64(cg_mem_level(1000 * MIB, 0, 192, 1200), CG_MEM_LOW);
    T_EQ_U64(cg_mem_level(300 * MIB, 200 * MIB, 192, 1200), CG_MEM_CRITICAL);
    T_EQ_U64(cg_mem_level(100 * MIB, 200 * MIB, 192, 0), CG_MEM_CRITICAL);
    T_EQ_U64(cg_mem_level(100 * MIB, 0, 0, 0), CG_MEM_OK);
    T_EQ_U64(cg_ps5_memory_level(1 << 20), CG_MEM_OK);   // unknown off the console

    // Off the console the PS5 calls do nothing.
    CgApplyReport rep;
    T_EQ_U64(cg_ps5_driver_env_apply(&rep), 0);
    T_EQ_U64(cg_ps5_radv_region_linked(), 0);

    // A compile thread gets the compiler's stack.
    PlatThread *t = cg_driver_compile_thread(compile_main, NULL, "compile", 0);
    T_CHECK(t != NULL);
    if (t) plat_thread_join(t);
    T_CHECK(compile_stack == 0 || compile_stack >= CG_DRIVER_COMPILE_STACK);
    T_EQ_U64(compile_ok, 1);
    printf("t_driver_region: compile thread stack %zu KiB, main thread %zu KiB\n", (size_t)compile_stack >> 10,
           cg_driver_stack_bytes() >> 10);
    return T_DONE();
}
