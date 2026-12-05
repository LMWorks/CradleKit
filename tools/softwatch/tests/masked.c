// SPDX-License-Identifier: GPL-3.0-or-later
#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>
_Alignas(32) static uint64_t data[4];
static unsigned seen;
static unsigned reserved;
static uint8_t bitmap[1u << 24];
const uint8_t *plat_mirror_write_bitmap;
uint8_t plat_win_dirty_table[1u << 27];
uint64_t plat_mark_host_limit = 1ull << 39;
uint8_t plat_mirror_store_fence_required;
static uint64_t page(void *p) { return (uintptr_t)p >> 12; }
typedef struct { void *addr; uint64_t size; } Span;
void masked(void *);
void scalar_loop(void *);
void bulk(void *, uint64_t);
static void done(void *p, uint64_t n) {
    if (!n) return;
    if (n != 8 || (p != data + 1 && p != data + 3)) abort();
    unsigned i = (unsigned)((uint64_t *)p - data);
    if (data[i] != i + 1) abort();
    seen |= 1u << i;
    plat_win_dirty_table[page(p)] = 2;
}
int plat_mirror_native_begin_many(const Span *spans, uint64_t n) {
    for (uint64_t i = 0; i < n; ++i) {
        if (!spans[i].size) continue;
        uint64_t *p = spans[i].addr;
        if (spans[i].size != 8 || (p != data + 1 && p != data + 3) || *p) abort();
        reserved |= 1u << (p - data);
    }
    return 1;
}
void plat_mirror_native_end_many(int token, const Span *spans, uint64_t n) {
    if (token != 1 || reserved != 10) abort();
    for (uint64_t i = 0; i < n; ++i) done(spans[i].addr, spans[i].size);
}
void plat_mark_host_write(void *p, uint64_t n) { done(p, n); }
int plat_mirror_native_begin(void *p, uint64_t n) {
    if (n != 8 || (p != data + 1 && p != data + 3) || *(uint64_t *)p) abort();
    reserved |= 1u << ((uint64_t *)p - data);
    return 1;
}
void plat_mirror_native_end(int token, void *p, uint64_t n) {
    if (token != 1) abort();
    done(p, n);
}
static void exercise(void (*write)(void *)) {
    const uint64_t pg = page(data + 1);
    if (pg != page(data + 3) || pg >= sizeof plat_win_dirty_table) abort();
    for (unsigned mode = 0; mode < 3; ++mode) {
        data[1] = data[3] = seen = reserved = 0;
        plat_win_dirty_table[pg] = 0;
        plat_mirror_write_bitmap = mode ? bitmap : NULL;
        bitmap[pg / 8] = mode == 2 ? 1u << (pg & 7) : 0;
        write(data);
        if (data[1] != 2 || data[3] != 4 || data[0] || data[2]) abort();
        if (reserved != (mode == 2 ? 10u : 0u) || seen != reserved) abort();
        if (plat_win_dirty_table[pg] != (mode ? 2 : 1)) abort();
    }
}
int main(void) {
    exercise(masked);
    exercise(scalar_loop);
    _Alignas(4096) static uint8_t bytes[3 * 4096];
    const uint64_t pg = page(bytes);
    for (unsigned i = 0; i < 3; ++i) {
        bitmap[(pg + i) / 8] &= ~(1u << ((pg + i) & 7));
        plat_win_dirty_table[pg + i] = 0;
    }
    plat_mirror_write_bitmap = bitmap;
    seen = reserved = 0;
    bulk(bytes + 4095, 4098);
    if (seen || reserved || bytes[4094] || bytes[8193]) abort();
    if (bytes[4095] != 7 || bytes[8192] != 7) abort();
    for (unsigned i = 0; i < 3; ++i)
        if (plat_win_dirty_table[pg + i] != 2) abort();
    puts("hostmark: unowned scalar, masked and bulk stores mark inline; owned stores reserve");
}
