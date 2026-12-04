// SPDX-License-Identifier: GPL-3.0-or-later
// The 39-bit HOS layout uses absolute guest addresses. Its two reservations do not use window.c's page-state table.
#include "platform.h"

static uint64_t limit;
static uint8_t gpu_bits[PLAT_WIN_DEFAULT_SPAN >> 15];
const uint8_t *plat_gpu_mark_bitmap;

void plat_gpu_mark_init(int enabled) { plat_gpu_mark_bitmap = enabled ? gpu_bits : NULL; }

void plat_gpu_mark_mapping(uint64_t addr, uint64_t size) {
    if (!plat_gpu_mark_bitmap || !size || addr >= PLAT_WIN_DEFAULT_SPAN || size > PLAT_WIN_DEFAULT_SPAN - addr) return;
    uint64_t first = addr >> 12, last = (addr + size - 1) >> 12;
    if (first) first--;   // a lifted store can cross into the mapping from the preceding page
    uint64_t lo = first >> 3, hi = last >> 3;
    uint8_t start = (uint8_t)(0xffu << (first & 7)), end = (uint8_t)(0xffu >> (7 - (last & 7)));
    if (lo == hi) {
        __atomic_fetch_or(gpu_bits + lo, start & end, __ATOMIC_RELEASE);
        return;
    }
    __atomic_fetch_or(gpu_bits + lo, start, __ATOMIC_RELEASE);
    for (uint64_t i = lo + 1; i < hi; i++) __atomic_store_n(gpu_bits + i, 0xff, __ATOMIC_RELEASE);
    __atomic_fetch_or(gpu_bits + hi, end, __ATOMIC_RELEASE);
}

void plat_mark_host_enable(uint64_t span) {
    if ((span >> 12) == plat_win_dirty_table_bytes) {
        plat_win_dirty_mask = plat_win_dirty_table_bytes - 1;
        __atomic_store_n(&limit, span, __ATOMIC_RELEASE);
    }
}

static void mark_range(uint64_t a, uint64_t size, uint8_t value) {
    uint64_t end = __atomic_load_n(&limit, __ATOMIC_ACQUIRE);
    if (!size || a >= end || size > end - a) return;
    uint64_t last = (a + size - 1) >> 12;
    for (uint64_t i = a >> 12; i <= last; i++) __atomic_store_n(plat_win_dirty_table + i, value, __ATOMIC_RELEASE);
}

void plat_mark_host_write(const void *dst, uint64_t size) { mark_range((uintptr_t)dst, size, 1); }
void plat_mark_discard(uint64_t addr, uint64_t size) { mark_range(addr, size, 0); }

typedef uint64_t MarkWord __attribute__((may_alias));

uint64_t plat_mark_collect(uint64_t a, uint64_t size, uint64_t *pages, uint64_t max, int reset) {
    if (!size || !max) return 0;
    uint64_t end = __atomic_load_n(&limit, __ATOMIC_ACQUIRE);
    if (a >= end || size > end - a) return UINT64_MAX;
    uint64_t p = a >> 12, hi = ((a + size - 1) >> 12) + 1, got = 0;
    while (p < hi && got < max) {
        // The clean test never clears a neighbouring byte. Only a single-byte exchange consumes a store.
        if (!(p & 7) && hi - p >= 8) {
            uint64_t n = !(p & 255) && hi - p >= 256 ? 256 : 8, bits = 0;
            for (uint64_t i = 0; i < n; i += 8)
                bits |= __atomic_load_n((MarkWord *)(plat_win_dirty_table + p + i), __ATOMIC_RELAXED);
            if (!bits) { p += n; continue; }
        }
        uint8_t *slot = plat_win_dirty_table + p;
        if (__atomic_load_n(slot, __ATOMIC_ACQUIRE) && (!reset || __atomic_exchange_n(slot, 0, __ATOMIC_ACQ_REL)))
            pages[got++] = p << 12;
        p++;
    }
    return got;
}
