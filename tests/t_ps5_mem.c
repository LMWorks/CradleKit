// SPDX-License-Identifier: GPL-3.0-or-later
// PS5 guest window (src/ps5/ps5_mem.c), for a title to run on the console: reserve, commit, a unit backed at its first
// touch (the fault handler), decommitted pages reading zero once committed again, 4 KiB guest pages over 16 KiB host
// pages (a host page takes the strongest permission of its guest pages, and a write to a read-only one reaches the fault
// hook), plat_mem_alloc inside the window, and the write watch off unless <env_prefix>PS5_WRITE_WATCH is set.
// Compiled everywhere, run nowhere yet: PS5 tests are compiled, not linked (tools/build.py).
#include "platform.h"
#include "t.h"

#ifdef __PROSPERO__
#include <string.h>

// A free part of the window below the modules (0x70_0000_0000) and above what memory.c hands out first: no runtime runs
// in this test, so nothing else lives there.
#define BASE 0x3000000000ull
#define UNIT 0x10000ull

static volatile uint64_t hook_addr;
static volatile int hook_calls;

// A write to a read-only page: made writable again, the write retried (memory.c's thaw does the same).
static int write_hook(uint64_t addr) {
    hook_addr = addr;
    hook_calls++;
    return plat_mem_protect(addr & ~0xfffull, 0x1000, PLAT_PROT_RW);
}

static void reserve_commit(void) {
    uint64_t end;
    T_CHECK(plat_mem_state(BASE, BASE + UNIT, &end) == PLAT_MEM_FREE);
    T_CHECK(plat_mem_reserve(BASE, 64u << 20, 0));
    T_CHECK(!plat_mem_reserve(BASE, UNIT, 0));   // taken
    T_CHECK(plat_mem_state(BASE, BASE + (64u << 20), &end) == PLAT_MEM_RESERVED);
    T_EQ_U64(end, BASE + (64u << 20));
    T_CHECK(!plat_mem_readable(BASE, 1));   // reserved: no reads

    // 4 MiB, above the eager size (1 MiB): no unit is backed until it is touched
    uint64_t b0, p0, pin, f0, ff0, ea;
    int32_t err;
    plat_ps5_window_stats(&b0, &p0, &pin, &f0, &ff0, &err, &ea);
    T_CHECK(plat_mem_commit(BASE, 4u << 20));
    T_CHECK(plat_mem_state(BASE, BASE + (4u << 20), &end) == PLAT_PROT_RW);
    T_EQ_U64(end, BASE + (4u << 20));
    volatile uint8_t *p = (volatile uint8_t *)(uintptr_t)(BASE + (2u << 20) + 123);
    T_EQ_U64(*p, 0);   // the first touch backs it, zeroed
    uint64_t b1, f1;
    plat_ps5_window_stats(&b1, &p0, &pin, &f1, &ff0, &err, &ea);
    T_CHECK(f1 > f0);
    T_CHECK(b1 > b0);
    *p = 0x5a;
    T_EQ_U64(*p, 0x5a);

    // decommitted: reserved again; committed again: zero
    T_CHECK(plat_mem_decommit(BASE, 4u << 20));
    T_CHECK(plat_mem_state(BASE, BASE + (4u << 20), &end) == PLAT_MEM_RESERVED);
    T_CHECK(plat_mem_commit(BASE, 4u << 20));
    T_EQ_U64(*p, 0);

    // part of a backed unit decommitted: that part zeroed, the rest kept
    volatile uint32_t *q = (volatile uint32_t *)(uintptr_t)(BASE + UNIT);
    q[0] = 1, q[0x1000 / 4] = 2;
    T_CHECK(plat_mem_decommit(BASE + UNIT, 0x1000));
    T_CHECK(plat_mem_commit(BASE + UNIT, 0x1000));
    T_EQ_U64(q[0], 0);
    T_EQ_U64(q[0x1000 / 4], 2);
    T_CHECK(plat_mem_decommit(BASE, 4u << 20));
}

static void guest_pages(void) {
    uint64_t a = BASE + (8u << 20), end;   // a 16 KiB host page: four guest pages
    T_CHECK(plat_mem_commit(a, UNIT));
    volatile uint8_t *p = (volatile uint8_t *)(uintptr_t)a;
    p[0] = 1;
    // one guest page read-only: its state says so, the host page stays writable for the others
    T_CHECK(plat_mem_protect(a + 0x1000, 0x1000, PLAT_PROT_READ));
    T_CHECK(plat_mem_state(a + 0x1000, a + UNIT, &end) == PLAT_PROT_READ);
    T_EQ_U64(end, a + 0x2000);
    T_CHECK(plat_mem_state(a, a + UNIT, &end) == PLAT_PROT_RW);
    p[0x2000] = 3;
    T_EQ_U64(p[0x2000], 3);
    // a guest page with no access: not readable for plat_mem_read, though its host page is
    T_CHECK(plat_mem_protect(a + 0x3000, 0x1000, PLAT_PROT_NONE));
    T_CHECK(!plat_mem_readable(a + 0x3000, 1));
    T_CHECK(plat_mem_readable(a, 0x3000));
    uint8_t got = 0;
    T_CHECK(plat_mem_read(a, &got, 1) && got == 1);
    T_CHECK(!plat_mem_read(a + 0x3000, &got, 1));
    // the whole host page read-only: a write faults into the hook, which makes the page writable again
    T_CHECK(plat_mem_protect(a, 0x4000, PLAT_PROT_READ));
    plat_mem_fault_hook(write_hook);
    hook_calls = 0;
    p[0x10] = 7;
    T_EQ_U64(hook_calls, 1);
    T_EQ_U64(hook_addr, a + 0x10);
    T_EQ_U64(p[0x10], 7);
    T_CHECK(plat_mem_state(a, a + UNIT, &end) == PLAT_PROT_RW);
    T_EQ_U64(end, a + 0x1000);
    plat_mem_fault_hook(NULL);
    T_CHECK(plat_mem_decommit(a, UNIT));
}

static void alloc_and_watch(void) {
    // plat_mem_alloc: zero memory inside the window ([0x7e_0000_0000, 0x80_0000_0000)), backed as touched
    uint8_t *m = plat_mem_alloc(3u << 20);
    T_CHECK(m != NULL);
    T_CHECK((uint64_t)(uintptr_t)m >= 0x7e00000000ull && (uint64_t)(uintptr_t)m < 0x8000000000ull);
    T_EQ_U64(m[(3u << 20) - 1], 0);
    m[0] = 1;
    T_CHECK(plat_mem_protect((uint64_t)(uintptr_t)m, 0x4000, PLAT_PROT_READ));
    T_CHECK(plat_mem_protect((uint64_t)(uintptr_t)m, 0x4000, PLAT_PROT_RW));

    // the write watch is off unless <env_prefix>PS5_WRITE_WATCH is set: a watched reservation reports untracked
    char ww[8];
    char name[96];
    snprintf(name, sizeof name, "%sPS5_WRITE_WATCH", plat_config.env_prefix);
    if (!plat_getenv(name, ww, sizeof ww)) {
        uint64_t w = BASE + (96u << 20), pages[4];
        T_CHECK(plat_mem_reserve(w, 1u << 20, 1));
        T_CHECK(plat_mem_commit(w, UNIT));
        *(volatile uint8_t *)(uintptr_t)w = 1;
        T_EQ_U64(plat_mem_written(w, UNIT, pages, 4, 1), UINT64_MAX);
        T_CHECK(plat_mem_decommit(w, UNIT));
    }

    // the stacks of threads and fibers come from the window too: plat_mem_reserve_in finds the next free range
    uint64_t at = 0;
    T_CHECK(plat_mem_reserve_in(BASE, BASE + (128u << 20), UNIT, UNIT, 0, &at));
    T_EQ_U64(at, BASE + (64u << 20));   // the first unit past what this test reserved
}

int main(void) {
    reserve_commit();
    guest_pages();
    alloc_and_watch();
    return T_DONE();
}
#else
int main(void) { return 0; }
#endif
