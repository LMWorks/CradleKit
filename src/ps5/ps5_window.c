// SPDX-License-Identifier: GPL-3.0-or-later
// New for CradleKit; the unit handling is ps5_mem.c's (Orbitals runtime/platform/ps5_mem.c, DKB Recomp's PS5 port), the
// lazily backed table after PS5_Grapnel @ 1c1ef33 host/posix/ps5_early.c hos_ps5_dirty_fault (GPL-3.0).
// PS5 primitives of the guest window (src/window_os.h; the core is src/window.c).
//
// Memory: the window is reserved with sceKernelReserveVirtualRange (ps5_vrange_reserve_at) in pieces of 16 GiB, the size
// the console was measured to grant at a fixed address (PS5_PayloadSDK platform/docs/PROBE.md); a title has no anonymous
// mmap to speak of (PROT_NONE mappings are refused, every other one comes out of the 448 MiB-1 GiB flexible pool), so
// every byte of the window and of its tables is direct memory in 64 KiB units mapped over that reservation:
// - A unit gets memory (ck_os_commit) the first time the core commits a host page of it: on a first touch (the core's
//   chunk around the fault, 1 MiB by default) or at an eager commit (up to 1 MiB by default). The direct memory is
//   zeroed at a scratch mapping BEFORE it is mapped at its place: once it is there, other threads write it without
//   faulting, and zeroing it in place wiped what they wrote meanwhile (DKB's game crashed calling through a vtable read
//   as 0, a minute or two into play; Grapnel's back_unit zeroes the same way for the same reason).
// - The core's host pages are 16 KiB, four to a unit. A host page the core has not committed (ck_win_host_prot -1) is
//   inaccessible in a backed unit and holds zero; ck_os_decommit gives a unit back (a reservation laid over it, never a
//   moment where the range is free, the direct memory released) when none of its host pages keeps memory in the core's
//   view, and zeroes the host pages in place otherwise.
// - Pinned units (ck_os_pin: the GPU was given them) are never given back and keep PS5_KERNEL_PROT_GPU_READ | GPU_WRITE
//   on every host page through every later protection change: RADV grants the GPU a range by sceKernelMprotect with the
//   GPU bits and keeps nothing else. The core never write-protects them for the PROTECT source (it reports pinned
//   PROTECT pages written at every query instead).
// - The tables (the core's page and host-page tables, the units' own table here, and the dirty table) are reservations
//   backed in parts of 256 KiB at their first touch, from the fault handler (ps5_win_fault), never out of the flexible
//   pool: Grapnel moved its 128 MiB dirty table out of .bss for that, and backing it whole stopped a save's area at the
//   memory floor with about 0.8 GiB to go. The dirty table is the image's (platform.h): the title's linker script puts
//   it in .lazybss, ps5_gametext.c leaves its range reserved at start (ps5_lazy_table), and it is registered here as one
//   more table; one linked in .bss (charged to the flexible pool) makes ck_os_reserve refuse. Lifted code marks from any thread, so that path takes only the parts'
//   spinlock. The fault handler backs the parts the core will read for a window fault before it calls ck_win_fault, so
//   no fault nests inside the core's own handling (ps5_mem.c installs the handler with SA_NODEFER, so one would be
//   answered, but nested faults are unproven on the console).
// - Layout (platform.h, the same on every OS): the window [0x80_0000_0000, 0xFC_0000_0000), the end of what the kernel
//   grants a title (the last 16 GiB below 1 TiB are refused: Grapnel's probe); RADV's device-memory region at its stock
//   [0x40_0000_0000, 0x80_0000_0000) right below it (gfx/driver/README.md section 2). The old plat_mem_* window
//   [0x24_0000_0000, 0x80_0000_0000) overlaps the stock region: a title uses the old interface or this one, never both. With the old window reserved (the title did not set
//   PLAT_WIN_CFG_PS5_NO_OLD_WINDOW) ck_os_reserve refuses with a message saying so.
// Every primitive but ck_os_resident runs with the core's lock held, never twice at once: the units' table needs no
// lock of its own. In the fault path (the core's first-touch commit and PROTECT faults): kernel calls and the tables
// only, no malloc, no stdio, the parts' spinlock only.
//
// Dirty sources: MARKS (the default). PROTECT only with <env_prefix>WIN_PROTECT=1: on 2026-11-29 the console powered off
// right after a title with the old interface's protection watch armed on GPU-pinned units was killed; the cause is not
// established (ps5_mem.c's write watch is off by default for the same reason). No OS write watch (OSWATCH).
//
// Not here yet (shared-platform-plan.md 3.8): Grapnel's zero-unit reclaim (units reading all zero given back to a shared
// zero unit) and cold units (parked, spilled or packed after 60 s). Both need the core to know that a committed host page
// can lose its memory.
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#ifdef __PROSPERO__
#include <ps5platform/kernel.h>
#include <ps5platform/shm.h>
#endif

#include "platform.h"
#include "ps5_int.h"
#include "window_os.h"

#define UNIT PS5_UNIT
#define HPG 0x4000ull                    // the host page: the console's 16 KiB
#define PIECE (16ull << 30)              // what the console was measured to grant at a fixed address
#define TPART (256ull << 10)             // a table part: the dirty or page table of 1 GiB of the window
#define TMAX_PARTS 4096u                 // a table of up to 1 GiB
#define CPU_RW (PS5_KERNEL_PROT_CPU_READ | PS5_KERNEL_PROT_CPU_WRITE)
#define GPU_RW (PS5_KERNEL_PROT_GPU_READ | PS5_KERNEL_PROT_GPU_WRITE)

enum { NTAB = 8, T_UNITS = 0 };
// A unit's word in the units' table: backed, pinned, and its direct memory's start / 64 KiB (30 bits: 64 TiB)
enum { U_BACKED = 1u << 31, U_PINNED = 1u << 30 };
#define U_START 0x3fffffffu

typedef struct {
    uint64_t lo, size;   // the range (size a multiple of 64 KiB)
    int shift;           // window address a: its entry at lo + ((a - base) >> shift) * esize; -1 none (not per page)
    unsigned esize;
    uint8_t part[TMAX_PARTS / 8];   // a part backed
} Table;

static struct {
    uint64_t base, size, end;
    uint64_t npieces;
    int64_t dm_total;
    Table t[NTAB];
    volatile int nt;
    volatile int tlock;
    uint32_t *unit;
    volatile uint64_t units, peak, pinned, parts, prot_calls, failures, last_addr;
    volatile int32_t last_err;
} P;

static char why_buf[256];   // the reason of a failed reservation, with its numbers (plat_win_init's caller prints it)

static void note(int32_t err, uint64_t a) {
    __atomic_add_fetch(&P.failures, 1, __ATOMIC_RELAXED);
    __atomic_store_n(&P.last_err, err, __ATOMIC_RELAXED);
    __atomic_store_n(&P.last_addr, a, __ATOMIC_RELAXED);
}

static int bit_of(const uint8_t *b, uint64_t k) { return __atomic_load_n(&b[k >> 3], __ATOMIC_ACQUIRE) >> (k & 7) & 1; }

// ---- direct memory: len bytes (a multiple of 64 KiB) at exactly at, zeroed at a scratch mapping before they are
// placed (the top of this file says why), CPU read-write. Safe in the fault handler: kernel calls only.
static int32_t map_zeroed(uint64_t at, uint64_t len, int64_t *start_out) {
    int64_t start = -1;
    int32_t r = sceKernelAllocateDirectMemory(0, P.dm_total, (size_t)len, UNIT, PS5_KERNEL_DIRECT_TYPE_CPU, &start);
    if (r) return r;
    void *scratch = NULL;
    r = sceKernelMapDirectMemory(&scratch, (size_t)len, CPU_RW, 0, start, PS5_KERNEL_PAGE_SIZE);
    if (r || !scratch) {
        sceKernelReleaseDirectMemory(start, (size_t)len);
        return r ? r : PS5_SHM_NO_PLACE;
    }
    memset(scratch, 0, (size_t)len);   // direct memory comes back with what it last held
    sceKernelMunmap(scratch, (size_t)len);
    void *placed = (void *)(uintptr_t)at;
    r = sceKernelMapDirectMemory(&placed, (size_t)len, CPU_RW, PS5_KERNEL_MAP_FIXED, start, PS5_KERNEL_PAGE_SIZE);
    if (r == 0 && placed != (void *)(uintptr_t)at) sceKernelMunmap(placed, (size_t)len), r = PS5_SHM_NO_PLACE;
    if (r) {
        sceKernelReleaseDirectMemory(start, (size_t)len);
        return r;
    }
    *start_out = start;
    return 0;
}

// ---- the tables: parts backed at their first touch

static void tlock(void) {
    unsigned spins = 0;
    while (__atomic_exchange_n(&P.tlock, 1, __ATOMIC_ACQUIRE))
        while (__atomic_load_n(&P.tlock, __ATOMIC_RELAXED)) {
            if (++spins < 128) plat_pause();
            else plat_yield();
        }
}
static void tunlock(void) { __atomic_store_n(&P.tlock, 0, __ATOMIC_RELEASE); }

// Part k of table t backed (0), or the kernel's error. From any thread, the fault handler included.
static int32_t tpart_back(Table *t, uint64_t k) {
    if (bit_of(t->part, k)) return 0;
    tlock();
    int32_t r = 0;
    if (!bit_of(t->part, k)) {
        uint64_t off = k * TPART, len = t->size - off < TPART ? t->size - off : TPART;
        int64_t start;
        r = map_zeroed(t->lo + off, len, &start);
        if (!r) {
            __atomic_fetch_or(&t->part[k >> 3], (uint8_t)(1u << (k & 7)), __ATOMIC_RELEASE);
            __atomic_add_fetch(&P.parts, 1, __ATOMIC_RELAXED);
        }
    }
    tunlock();
    if (r) note(r, t->lo + k * TPART);
    return r;
}

static int tables(void) { return __atomic_load_n(&P.nt, __ATOMIC_ACQUIRE); }

static Table *table_add(uint64_t lo, uint64_t size, uint64_t asked, unsigned esize, int shift) {
    Table *t = &P.t[P.nt];
    memset(t, 0, sizeof *t);
    t->lo = lo, t->size = size, t->esize = esize, t->shift = shift;
    // A table with one entry per 2^k bytes of the window: its entry for an address is known (the fault path backs it
    // first). When shift < 0, infer k as the smallest shift that gives the window's every address an entry.
    if (shift < 0) {
        uint64_t per = asked / esize;
        if (per && P.size) {
            int k = 0;
            while (k < 40 && ((P.size + (1ull << k) - 1) >> k) > per) k++;
            if (k < 40) t->shift = k;
        }
    }
    __atomic_store_n(&P.nt, P.nt + 1, __ATOMIC_RELEASE);
    return t;
}

// The parts of every per-page table holding window address a's entries: what the core reads and writes for a fault
// there (its chunk lies inside one GiB, the span of one part).
static void tables_for(uint64_t a) {
    for (int i = 0, n = tables(); i < n; i++) {
        Table *t = &P.t[i];
        if (t->shift < 0) continue;
        uint64_t off = ((a - P.base) >> t->shift) * t->esize;
        if (off < t->size) tpart_back(t, off / TPART);
    }
}

// ---- units

static int inside(uint64_t a, uint64_t n) { return P.size && a >= P.base && a < P.end && n <= P.end - a; }

// The word of unit ua, its part of the table backed; NULL when that failed.
static uint32_t *ucell(uint64_t ua) {
    uint64_t i = (ua - P.base) / UNIT;
    return tpart_back(&P.t[T_UNITS], i * 4 / TPART) ? NULL : &P.unit[i];
}
// The word without backing anything: 0 (not backed) where the table's part has no memory.
static uint32_t upeek(uint64_t ua) {
    uint64_t i = (ua - P.base) / UNIT;
    if (!bit_of(P.t[T_UNITS].part, i * 4 / TPART)) return 0;
    return __atomic_load_n(&P.unit[i], __ATOMIC_ACQUIRE);
}
static void uset(uint32_t *c, uint32_t v) { __atomic_store_n(c, v, __ATOMIC_RELEASE); }

// The console's protection: CK_W includes read (x86 pages are never write-only), the GPU's bits on a pinned unit.
static int kprot(int p, int pinned) {
    int k = p & CK_W ? CPU_RW : p & CK_R ? PS5_KERNEL_PROT_CPU_READ : 0;
    return pinned ? k | GPU_RW : k;
}
static int core_prot(uint64_t h) {
    int p = ck_win_host_prot(h);
    return p < 0 ? 0 : p;
}

// Runs of host pages with the same protection, one sceKernelMprotect each: one call per host page made a re-arm of a
// texture's pages or a load's commits thousands of system calls (ps5_mem.c apply_prot).
typedef struct {
    uint64_t lo, hi;
    int p;
    int32_t err;
} Run;
static void run_flush(Run *r) {
    if (r->hi > r->lo) {
        int32_t e = sceKernelMprotect((void *)(uintptr_t)r->lo, (size_t)(r->hi - r->lo), r->p);
        if (e && !r->err) r->err = e;
        __atomic_add_fetch(&P.prot_calls, 1, __ATOMIC_RELAXED);
    }
    r->lo = r->hi = 0;
}
static void run_add(Run *r, uint64_t h, int p) {
    if (r->hi > r->lo && r->hi == h && r->p == p) {
        r->hi += HPG;
        return;
    }
    run_flush(r);
    r->lo = h, r->hi = h + HPG, r->p = p;
}

// Unit ua's memory given back, its place a reservation again with no moment where the range is free (ps5_mem.c
// unback_unit).
static int32_t unback(uint64_t ua, uint32_t *c) {
    void *placed = (void *)(uintptr_t)ua;
    int32_t r = sceKernelReserveVirtualRange(&placed, UNIT, PS5_KERNEL_MAP_FIXED, UNIT);
    if (r == 0 && placed != (void *)(uintptr_t)ua) sceKernelMunmap(placed, UNIT), r = PS5_SHM_NO_PLACE;
    if (r) {
        r = sceKernelMunmap((void *)(uintptr_t)ua, UNIT);
        if (r) return r;
        placed = (void *)(uintptr_t)ua;
        r = sceKernelReserveVirtualRange(&placed, UNIT, PS5_KERNEL_MAP_FIXED, UNIT);
        if (r == 0 && placed != (void *)(uintptr_t)ua) sceKernelMunmap(placed, UNIT);
    }
    sceKernelReleaseDirectMemory((int64_t)(*c & U_START) * (int64_t)UNIT, UNIT);
    uset(c, 0);
    __atomic_sub_fetch(&P.units, 1, __ATOMIC_RELAXED);
    return 0;
}

// ---- the primitives

void ck_os_info(CkOsInfo *o) {
    memset(o, 0, sizeof *o);
    o->host_page = HPG;
    o->pin_grain = o->chunk_min = UNIT;
    o->eager_max = 1ull << 20;   // DKB, Orbitals (PS5_EAGER_KB)
    o->chunk = 1ull << 20;       // 16 times fewer faults than a unit each (PS5_FAULT_KB); ~57 us a fault (PROBE.md)
    o->default_source = PLAT_WIN_SRC_MARKS;
    o->sources = CK_SRC_MARKS;
    const char *e = ps5_getenv("WIN_PROTECT");   // the top of this file says why it is off
    if (e && !strcmp(e, "1")) o->sources |= CK_SRC_PROTECT;
}

int ck_os_reserve(uint64_t base, uint64_t size, const char **why) {
    if (P.size) {
        *why = "the PS5 window is reserved already";
        return 0;
    }
    if ((base | size) % UNIT || base + size > PLAT_WIN_DEFAULT_LIMIT) {
        *why = "the PS5 window must end at or below 0xFC_0000_0000 (the console refuses a title the last 16 GiB below "
               "1 TiB) and lie on 64 KiB boundaries";
        return 0;
    }
    if (ps5_window_reserved()) {
        *why = "the old plat_mem_* window [0x24_0000_0000, 0x80_0000_0000) is reserved: a PS5 title uses either plat_mem_* "
               "or plat_win_*, never both (it overlaps RADV's stock region); a plat_win_* title sets "
               "PLAT_WIN_CFG_PS5_NO_OLD_WINDOW in plat_config.win_flags";
        return 0;
    }
    uint64_t tlo = 0, thi = 0;
    int lazy = ps5_lazy_table(&tlo, &thi);
    if (lazy <= 0 || tlo != (uint64_t)(uintptr_t)plat_win_dirty_table ||
        thi - tlo != ((plat_win_dirty_table_bytes + UNIT - 1) & ~(UNIT - 1))) {
        *why = lazy < 0 ? "the dirty table is in the image's .bss, which costs the flexible pool: the title's linker "
                          "script must put the input section .bss.plat_win_dirty_table in .lazybss"
                        : "the dirty table was not left reserved at start (ps5_gametext.c): link the title with .lazybss "
                          "holding .bss.plat_win_dirty_table, 64 KiB aligned";
        return 0;
    }
    P.dm_total = sceKernelGetDirectMemorySize();
    uint64_t at = 0;
    int32_t r = 0;
    for (; at < size; at += PIECE) {
        uint64_t len = size - at < PIECE ? size - at : PIECE;
        if ((r = ps5_vrange_reserve_at((void *)(uintptr_t)(base + at), (size_t)len))) break;
    }
    if (at < size) {
        for (uint64_t b = 0; b < at; b += PIECE)
            ps5_vrange_release((void *)(uintptr_t)(base + b), (size_t)(size - b < PIECE ? size - b : PIECE));
        // A prefix of the window would do for a game, but the core has no notion of a window shorter than plat_config's
        snprintf(why_buf, sizeof why_buf,
                 "the PS5 window %#llx-%#llx was refused at %#llx (%#x) after %llu GiB; it is needed whole",
                 (unsigned long long)base, (unsigned long long)(base + size), (unsigned long long)(base + at),
                 (unsigned)r, (unsigned long long)(at >> 30));
        *why = why_buf;
        return 0;
    }
    P.npieces = (size + PIECE - 1) / PIECE;
    P.base = base, P.size = size, P.end = base + size;
    // The units' table: 4 bytes a unit (32 MiB for 512 GiB), backed as the window is
    uint64_t tb = ((size / UNIT) * 4 + UNIT - 1) & ~(UNIT - 1);
    void *ut = NULL;
    if ((r = ps5_vrange_reserve((size_t)tb, NULL, UNIT, &ut)) || !ut) {
        for (uint64_t b = 0; b < size; b += PIECE)
            ps5_vrange_release((void *)(uintptr_t)(base + b), (size_t)(size - b < PIECE ? size - b : PIECE));
        P.size = 0;
        snprintf(why_buf, sizeof why_buf, "no address space for the PS5 window's unit table (%#x)", (unsigned)r);
        *why = why_buf;
        return 0;
    }
    P.unit = ut;
    table_add((uint64_t)(uintptr_t)ut, tb, size / UNIT * 4, 4, 16);
    // The dirty table, reserved by ps5_gametext.c: 1 byte per 4 KiB guest page, backed in parts as touched
    table_add(tlo, thi - tlo, plat_win_dirty_table_bytes, 1, 12);
    fprintf(stderr, "platform: guest window %#llx-%#llx reserved in %llu pieces; units' table at %p\n",
            (unsigned long long)base, (unsigned long long)P.end, (unsigned long long)P.npieces, ut);
    return 1;
}

void *ck_os_table(uint64_t size, const char **why) {
    uint64_t rs = (size + UNIT - 1) & ~(UNIT - 1);
    if (P.nt >= NTAB || !rs || rs > (uint64_t)TMAX_PARTS * TPART) {
        *why = "the PS5 window's tables: too many or too large";
        return NULL;
    }
    void *p = NULL;
    int32_t r = ps5_vrange_reserve((size_t)rs, NULL, UNIT, &p);
    if (r || !p) {
        snprintf(why_buf, sizeof why_buf, "no address space for a table of the PS5 window (%#x)", (unsigned)r);
        *why = why_buf;
        return NULL;
    }
    table_add((uint64_t)(uintptr_t)p, rs, size, 1, -1);
    fprintf(stderr, "platform: guest window table of %llu MiB at %p, backed in %llu KiB parts as touched\n",
            (unsigned long long)(rs >> 20), p, (unsigned long long)(TPART >> 10));
    return p;
}

int ck_os_commit(uint64_t h, uint64_t n, int prot) {
    if (!n || !inside(h, n)) return 0;
    uint64_t e = h + n, ua0 = h & ~(UNIT - 1);
    uint64_t n_units = ((e - 1) & ~(UNIT - 1)) / UNIT - ua0 / UNIT + 1;
    uint8_t fresh_stack[256];
    uint8_t *fresh_map = n_units <= sizeof fresh_stack ? fresh_stack : calloc((size_t)n_units, 1);
    if (!fresh_map) return 0;
    if (fresh_map == fresh_stack) memset(fresh_stack, 0, (size_t)n_units);
    int ok = 1;
    Run r = {0};
    for (uint64_t ua = ua0, ui = 0; ua < e; ua += UNIT, ui++) {
        uint32_t *c = ucell(ua);
        if (!c) {
            ok = 0, run_flush(&r);
            break;
        }
        int fresh = 0;
        if (!(*c & U_BACKED)) {
            int64_t start;
            int32_t err = map_zeroed(ua, UNIT, &start);
            if (err) {
                note(err, ua);
                ok = 0, run_flush(&r);
                break;
            }
            uset(c, U_BACKED | (uint32_t)((uint64_t)start / UNIT));
            uint64_t now = __atomic_add_fetch(&P.units, 1, __ATOMIC_RELAXED), pk = __atomic_load_n(&P.peak, __ATOMIC_RELAXED);
            while (now > pk && !__atomic_compare_exchange_n(&P.peak, &pk, now, 1, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {}
            fresh = 1;
            fresh_map[ui] = 1;
        }
        int pin = (*c & U_PINNED) != 0;
        for (uint64_t hp = ua; hp < ua + UNIT; hp += HPG) {
            int in = hp >= h && hp < e;
            if (!in && !fresh) {   // a host page of a unit backed before: as it was
                run_flush(&r);
                continue;
            }
            // A fresh unit is mapped read-write: only its other host pages need a call (ps5_mem.c back_unit)
            int k = kprot(in ? prot : core_prot(hp), pin);
            if (fresh && k == CPU_RW) {
                run_flush(&r);
                continue;
            }
            run_add(&r, hp, k);
        }
    }
    run_flush(&r);
    if (r.err) note(r.err, h), ok = 0;
    if (!ok) {
        // Roll back units newly backed in this failed commit so direct memory is not leaked
        // (window.c leaves H_BACKED unset when ck_os_commit returns 0).
        for (uint64_t ui = 0; ui < n_units; ui++) {
            if (!fresh_map[ui]) continue;
            uint64_t ua = ua0 + ui * UNIT;
            uint32_t *c = ucell(ua);
            if (c && (*c & U_BACKED) && !(*c & U_PINNED)) unback(ua, c);
        }
    }
    if (fresh_map != fresh_stack) free(fresh_map);
    return ok;
}

int ck_os_decommit(uint64_t h, uint64_t n) {
    if (!n || !inside(h, n)) return 0;
    uint64_t e = h + n;
    int ok = 1;
    for (uint64_t ua = h & ~(UNIT - 1); ua < e; ua += UNIT) {
        uint32_t v = upeek(ua);
        if (!(v & U_BACKED)) continue;
        uint64_t lo = ua > h ? ua : h, hi = ua + UNIT < e ? ua + UNIT : e;
        int pin = (v & U_PINNED) != 0, rest = 0;
        // Given back whole when no host page of it keeps memory in the core's view (the ones of [lo, hi) are about to
        // lose theirs); a pinned unit never (the GPU reaches it at this address for as long as any command names it)
        for (uint64_t hp = ua; hp < ua + UNIT && !pin && !rest; hp += HPG)
            if ((hp < lo || hp >= hi) && ck_win_host_prot(hp) >= 0) rest = 1;
        if (!pin && !rest) {
            int32_t err = unback(ua, ucell(ua));
            if (err) note(err, ua), ok = 0;
            continue;
        }
        // Kept: its host pages of [lo, hi) zeroed in place (made writable for it first) and left inaccessible
        int32_t err = sceKernelMprotect((void *)(uintptr_t)lo, (size_t)(hi - lo), kprot(CK_R | CK_W, pin));
        if (err) {
            note(err, lo), ok = 0;
            continue;
        }
        memset((void *)(uintptr_t)lo, 0, (size_t)(hi - lo));
        if ((err = sceKernelMprotect((void *)(uintptr_t)lo, (size_t)(hi - lo), kprot(0, pin)))) note(err, lo), ok = 0;
        __atomic_add_fetch(&P.prot_calls, 2, __ATOMIC_RELAXED);
    }
    return ok;
}

int ck_os_protect(uint64_t h, uint64_t n, int prot) {
    if (!n || !inside(h, n)) return 0;
    Run r = {0};
    for (uint64_t hp = h; hp < h + n; hp += HPG) {
        uint32_t v = upeek(hp & ~(UNIT - 1));
        if (!(v & U_BACKED)) {   // no memory: nothing to protect (the core does not ask for one)
            run_flush(&r);
            continue;
        }
        run_add(&r, hp, kprot(prot, (v & U_PINNED) != 0));
    }
    run_flush(&r);
    if (r.err) note(r.err, h);
    return r.err == 0;
}

int ck_os_fault_install(const char **why) {
    (void)why;
    ps5_fault_install();   // ps5_mem.c's handler: the old window first, then ps5_win_fault, then the hooks
    return 1;
}

int ck_os_watch(uint64_t addr, uint64_t n, int on) { return (void)addr, (void)n, (void)on, 0; }
int ck_os_watch_collect(uint64_t addr, uint64_t n, uint8_t *dirty) { return (void)addr, (void)n, (void)dirty, 0; }

// The units of [addr, addr + n) (64 KiB aligned, every one backed) are the GPU's from now on: marked, and their host
// pages given the GPU's bits on top of the core's protection (the core protected them before this call, without).
int ck_os_pin(uint64_t addr, uint64_t n) {
    if (!n || !inside(addr, n)) return 0;
    int ok = 1;
    Run r = {0};
    for (uint64_t ua = addr & ~(UNIT - 1); ua < addr + n; ua += UNIT) {
        uint32_t *c = ucell(ua);
        if (!c || !(*c & U_BACKED)) {
            ok = 0, run_flush(&r);
            continue;
        }
        if (*c & U_PINNED) {   // pinned before: its protection is not touched again for the pin
            run_flush(&r);
            continue;
        }
        uset(c, *c | U_PINNED);
        __atomic_add_fetch(&P.pinned, 1, __ATOMIC_RELAXED);
        for (uint64_t hp = ua; hp < ua + UNIT; hp += HPG) run_add(&r, hp, kprot(core_prot(hp), 1));
    }
    run_flush(&r);
    if (r.err) note(r.err, addr), ok = 0;
    return ok;
}

// Backed units over the range (ps5_mem.c plat_mem_resident); a part of the units' table without memory is a run of
// units without any, skipped whole.
uint64_t ck_os_resident(uint64_t addr, uint64_t n) {
    if (!P.size || !n) return 0;
    uint64_t lo = addr > P.base ? addr : P.base, e = addr + n < addr ? UINT64_MAX : addr + n, got = 0;
    if (e > P.end) e = P.end;
    const uint64_t span = TPART / 4 * UNIT;   // the window bytes of one part of the units' table
    for (uint64_t ua = lo & ~(UNIT - 1); ua < e;) {
        if (!bit_of(P.t[T_UNITS].part, ((ua - P.base) / UNIT) * 4 / TPART)) {
            ua = P.base + ((ua - P.base) / span + 1) * span;
            continue;
        }
        if (upeek(ua) & U_BACKED) {
            uint64_t a = ua > lo ? ua : lo, b = ua + UNIT < e ? ua + UNIT : e;
            got += b - a;
        }
        ua += UNIT;
    }
    return got;
}

int ck_os_memfd(void) { return -1; }

// ---- for ps5_mem.c

// From the fault handler, after the old window's own handling: a table's part backed at its first touch, else the core
// (with the parts it will read for a window address backed first). 1 when the access may run again.
int ps5_win_fault(uint64_t addr, int access, uint64_t pc, uint64_t ret, uint64_t *resume) {
    for (int i = 0, n = tables(); i < n; i++) {
        Table *t = &P.t[i];
        if (addr - t->lo >= t->size) continue;
        // A table is read-write wherever it has memory: a fault on a part with memory lost a race with another thread
        // backing it, and runs again
        if (access == 8 || tpart_back(t, (addr - t->lo) / TPART) != 0) return 0;
        // Only offer the resume redirect for the dirty table (lifted code's first mark); other tables (P.unit, W.ps,
        // W.hs) fault while window.c holds W.lock and must never be redirected out.
        if (t->lo == (uint64_t)(uintptr_t)plat_win_dirty_table) ck_win_resumed(resume);
        return 1;
    }
    if (P.size && addr - P.base < P.size) tables_for(addr);
    CkFault f = {addr, pc, ret, access, resume};
    return ck_win_fault(&f);
}

// A system call is about to read or write [buf, buf + n): 1 when that is the window's (its pages backed now), 0 when it
// is not (the old window's handling goes on). The callers do not say which way the kernel goes (ps5_fs.c, ps5_ramfs.c):
// a writable range is taken as written (marked: at worst a page the kernel only read is reported written once), a
// read-only one as read.
int ps5_win_syscall(const void *buf, size_t n) {
    uint64_t a = (uint64_t)(uintptr_t)buf;
    if (!n || !ck_win_contains(a)) return 0;
    uint64_t len = n > P.end - a ? P.end - a : n;
    if (!plat_win_kernel_access(a, len, 1)) plat_win_kernel_access(a, len, 0);
    return 1;
}

// A line of the backend's own counters (units, pins, table parts, protection calls, the last kernel error).
void ps5_win_report(char *out, size_t cap) {
    snprintf(out, cap,
             "window %#llx-%#llx: units %llu (peak %llu, %.0f MiB), pinned %llu, table parts %llu (%.1f MiB), "
             "protection calls %llu, failures %llu (last %#x at %#llx)",
             (unsigned long long)P.base, (unsigned long long)P.end, (unsigned long long)P.units,
             (unsigned long long)P.peak, P.units * (double)UNIT / 1048576.0, (unsigned long long)P.pinned,
             (unsigned long long)P.parts, P.parts * (double)TPART / 1048576.0, (unsigned long long)P.prot_calls,
             (unsigned long long)P.failures, (unsigned)P.last_err, (unsigned long long)P.last_addr);
}
