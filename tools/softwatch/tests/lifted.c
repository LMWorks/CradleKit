// SPDX-License-Identifier: GPL-3.0-or-later
#define RT_DIRTY_MARKS 1
#define RT_GPU_MARK_BITMAP 1
#define PLAT_WIN_SPAN_CONST PLAT_WIN_DEFAULT_SPAN
#include "cpu.h"

#include <stdio.h>
#include <stdlib.h>

static _Alignas(4096) uint8_t bytes[17 * 4096];
static uint8_t bitmap[(PLAT_WIN_DEFAULT_SPAN >> 15) + 1];
uint8_t plat_win_dirty_table[PLAT_WIN_DIRTY_BYTES(PLAT_WIN_DEFAULT_SPAN)];
const uint8_t *plat_mirror_write_bitmap;
const uint8_t *plat_gpu_mark_bitmap;
static unsigned pre, complete, late, pre_miss, late_miss;

static int owned(uint64_t addr, uint64_t size) {
    return plat_mirror_test(plat_mirror_write_bitmap, addr, size);
}

int plat_mirror_touches(const uint8_t *bits, uint64_t addr, uint64_t size) {
    (void)bits; (void)addr; (void)size;
    abort();
}

static void check_marks(uint64_t addr) {
    if (plat_win_dirty_table[addr >> 12] != 2 || plat_win_dirty_table[(addr + 7) >> 12] != 2) abort();
}

PLAT_MIRROR_SLOW int plat_mirror_begin(uint64_t addr, uint64_t size) {
    if (size != 8 || LD64(addr) != 3) abort();
    if (!owned(addr, size)) { ++pre_miss; return 0; }
    ++pre;
    return 1;
}

PLAT_MIRROR_SLOW void plat_mirror_complete(int token, uint64_t addr, uint64_t size) {
    if (token != 1 || size != 8 || LD64(addr) != 5) abort();
    check_marks(addr);
    ++complete;
}

PLAT_MIRROR_SLOW void plat_mirror_late(uint64_t addr, uint64_t size) {
    if (size != 8 || LD64(addr) != 5) abort();
    check_marks(addr);
    if (!owned(addr, size)) { ++late_miss; return; }
    ++late;
}

__attribute__((noinline)) static void write_store(uint64_t addr, int publish_late) {
    RT_PRESTORE(addr, 8,
        ST64(addr, 5);
        if (publish_late) {
            const uint64_t p = (addr + 7) >> 12;
            __atomic_store_n(&bitmap[p >> 3], 1u << (p & 7), __ATOMIC_RELEASE);
        }
        RT_MARK(addr, 8);
    );
}

int main(void) {
    const uintptr_t base = ((uintptr_t)bytes + 32767) & ~(uintptr_t)32767;
    const uint64_t addr = base + 8 * 4096 - 4;
    const uint64_t first = addr >> 12, last = (addr + 7) >> 12;
    if (last >= PLAT_WIN_DIRTY_BYTES(PLAT_WIN_DEFAULT_SPAN)) return 1;
    for (unsigned mode = 0; mode < 5; ++mode) {
        pre = complete = late = pre_miss = late_miss = 0;
        ST64(addr, 3);
        plat_win_dirty_table[first] = plat_win_dirty_table[last] = 0;
        bitmap[first >> 3] = bitmap[last >> 3] = 0;
        plat_mirror_write_bitmap = mode ? bitmap : NULL;
        if (mode == 2) bitmap[last >> 3] = 1u << (last & 7);
        // The neighboring page shares the bitmap word but the store does not touch it.
        if (mode == 4) bitmap[first >> 3] = 1u << ((first - 1) & 7);
        write_store(addr, mode == 3);
        check_marks(addr);
        if (LD64(addr) != 5 || pre != (mode == 2) || complete != (mode == 2) || late != (mode == 3))
            abort();
#ifdef RT_MIRROR_PRECISE_X86
        if (pre_miss != (mode == 4) || late_miss != (mode == 4)) abort();
#else
        if (pre_miss || late_miss) abort();
#endif
    }
    puts("lifted MIRROR: bitmap-byte crossing, neighbor rejection and both publication paths passed");
}
