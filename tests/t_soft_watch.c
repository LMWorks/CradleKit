// SPDX-License-Identifier: GPL-3.0-or-later
#include "platform.h"
#include "t.h"

int main(void) {
    const uint64_t pg = 4096, base = 0x100000000ull;
    uint64_t pages[8];
    plat_mark_host_enable(PLAT_WIN_DEFAULT_SPAN);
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
    return T_DONE();
}
