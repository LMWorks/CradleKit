// SPDX-License-Identifier: GPL-3.0-or-later
#include "platform.h"
#include "mark_scan.h"
#include <stdlib.h>
#include "t.h"

#ifdef PLAT_MIRROR_LIFT_OUTLINE
#define RT_DIRTY_MARKS 1
#define RT_GPU_MARK_BITMAP 1
#define PLAT_WIN_SPAN_CONST PLAT_WIN_DEFAULT_SPAN
#include "../lift/rt/cpu.h"

static void lifted_outlined(uint64_t base, uint64_t pg) {
    const uint64_t boundary = base + 8 * pg, addr = boundary - 2;
    uint64_t pages[2];
    uint8_t tags[2] = {0};
    plat_gpu_mark_init(1);
    RT_PRESTORE_OUTLINED(addr, 4, RT_MARK_OUTLINED(addr, 4););
    T_EQ_U64(plat_mark_collect_tagged(addr, 4, pages, tags, 2, 1), 0);
    plat_gpu_mark_mapping(boundary, pg);
    RT_PRESTORE_OUTLINED(addr, 4, RT_MARK_OUTLINED(addr, 4););
    T_EQ_U64(plat_mark_collect_tagged(addr, 4, pages, tags, 2, 1), 2);
    T_EQ_U64(tags[0], 1);
    T_EQ_U64(tags[1], 1);

    plat_mirror_enable(1);
    const uint8_t *bits = __atomic_load_n(&plat_mirror_write_bitmap, __ATOMIC_ACQUIRE);

    // First publication after the precheck: mark both pages and journal the owned bytes.
    T_EQ_U64(plat_mirror_lift_begin_preserve_all(addr, 4, bits), 0);
    T_EQ_U64(plat_mirror_gpu_write(boundary, pg), 1);
    plat_mirror_lift_mark_preserve_all(addr, 4, bits, 0, 1);
    T_EQ_U64(plat_mark_collect_tagged(addr, 4, pages, tags, 2, 1), 2);
    T_EQ_U64(tags[0], PLAT_MIRROR_FAST_MARK);
    T_EQ_U64(tags[1], PLAT_MIRROR_FAST_MARK);

    // A failed conditional store completes the reservation with zero bytes.
    int token = plat_mirror_lift_begin_preserve_all(boundary + 8, 4, bits);
    T_CHECK(token);
    plat_mirror_complete(token, boundary + 8, 0);
    T_EQ_U64(plat_mark_collect_tagged(boundary, pg, pages, tags, 2, 1), 0);

    token = plat_mirror_lift_begin_preserve_all(boundary + 18, 4, bits);
    T_CHECK(token);
    plat_mirror_lift_mark_preserve_all(boundary + 18, 4, bits, token, 1);
    plat_mirror_lock();
    T_EQ_U64(plat_mirror_keep(boundary - 8), 0);
    T_EQ_U64(plat_mirror_keep(boundary), 3);
    T_EQ_U64(plat_mirror_keep(boundary + 8), 0);
    T_EQ_U64(plat_mirror_keep(boundary + 16), 0x3c);
    plat_mirror_unlock();
    plat_mirror_enable(0);
    plat_mark_discard(base, 9 * pg);
    plat_gpu_mark_init(0);
}
#endif

int main(void) {
    const uint64_t pg = 4096, base = 0x100000000ull;
    uint64_t pages[8];
    plat_mark_host_enable(PLAT_WIN_DEFAULT_SPAN);
    const char *profile = getenv("CG_CORE_SUBMIT_PROFILE");
    const PlatMarkScanStats before = plat_mark_scan_stats();
    T_EQ_U64(plat_mark_collect(base, 256 * pg, pages, 8, 0), 0);
    const PlatMarkScanStats after = plat_mark_scan_stats();
    const int measuring = profile && profile[0] == '1' && !profile[1];
    T_EQ_U64(after.word_loads - before.word_loads, measuring ? 32 : 0);
    T_EQ_U64(after.clean_pages - before.clean_pages, measuring ? 256 : 0);
    plat_mark_host_write((const void *)(uintptr_t)(base + 255 * pg + pg - 1), 2);
    plat_win_mark(base + 513 * pg, 4);
    T_EQ_U64(plat_mark_collect(base + 7, 514 * pg - 7, pages, 8, 0), 3);
    T_EQ_U64(pages[0], base + 255 * pg);
    T_EQ_U64(pages[1], base + 256 * pg);
    T_EQ_U64(plat_mark_collect(base, 514 * pg, pages, 1, 1), 1);
    T_EQ_U64(plat_mark_collect(base, 514 * pg, pages, 8, 1), 2);
    T_EQ_U64(pages[1], base + 513 * pg);
    T_EQ_U64(plat_mark_collect(base, 514 * pg, pages, 8, 1), 0);
    plat_mark_host_write((const void *)(uintptr_t)base, 3 * pg);
    T_EQ_U64(plat_mark_collect(base, 3 * pg, pages, 8, 1), 3);
    plat_mark_host_write((const void *)(uintptr_t)base, 3 * pg);
    plat_mark_discard(base + pg, pg);
    T_EQ_U64(plat_mark_collect(base, 3 * pg, pages, 8, 1), 2);
    T_EQ_U64(pages[1], base + 2 * pg);
    T_EQ_U64(plat_mark_collect(PLAT_WIN_DEFAULT_SPAN - 1, 2, pages, 8, 1), UINT64_MAX);
    plat_gpu_mark_init(1);
    plat_gpu_mark_store(base, 8);
    T_EQ_U64(plat_mark_collect(base, pg, pages, 8, 1), 0);
    plat_gpu_mark_mapping(base + 8 * pg, pg);
    plat_gpu_mark_store(base + 8 * pg - 2, 4);
    T_EQ_U64(plat_mark_collect(base, 11 * pg, pages, 8, 1), 2);
    T_EQ_U64(pages[0], base + 7 * pg);
    T_EQ_U64(pages[1], base + 8 * pg);
    plat_gpu_mark_mapping(base + 9 * pg, 10 * pg);
    plat_gpu_mark_store(base + 18 * pg, 8);
    plat_gpu_mark_store(base + 19 * pg, 8);
    plat_gpu_mark_store(base + 8 * pg, 8);
    T_EQ_U64(plat_mark_collect(base, 20 * pg, pages, 8, 1), 2);
    T_EQ_U64(pages[1], base + 18 * pg);
    plat_gpu_mark_init(0);
    plat_gpu_mark_store(base, 8);
    T_EQ_U64(plat_mark_collect(base, pg, pages, 8, 1), 1);
#ifdef PLAT_MIRROR_LIFT_OUTLINE
    lifted_outlined(base + 2560 * pg, pg);
#endif
    return T_DONE();
}
