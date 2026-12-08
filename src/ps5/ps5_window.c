// SPDX-License-Identifier: GPL-3.0-or-later
// New for CradleKit; the unit handling is ps5_mem.c's (Orbitals runtime/platform/ps5_mem.c, DKB Recomp's PS5 port), the
// lazily backed table after PS5_Grapnel @ 1c1ef33 host/posix/ps5_early.c hos_ps5_dirty_fault (GPL-3.0).
// PS5 primitives of the shared guest window (src/window.c).
// The window is reserved in 16 GiB pieces. Its 64 KiB direct-memory units are zeroed at a scratch
// mapping before placement. The four host pages of a unit retain independent CPU protections.
// Vulkan imports retain whole units until their last GPU reader completes. RADV grants GPU access.
// The dirty and VM metadata tables are backed on touch in 256 KiB parts.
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
#define HPG PS5_HOST_PAGE
#define PIECE (16ull << 30)              // what the console was measured to grant at a fixed address
#define TPART (256ull << 10)             // a table part: the dirty or page table of 1 GiB of the window
#define TMAX_PARTS 4096u                 // a table of up to 1 GiB
#define CPU_RW (PS5_KERNEL_PROT_CPU_READ | PS5_KERNEL_PROT_CPU_WRITE)

enum { NTAB = 8, T_UNITS = 0 };
// The backing is shared by four independently protected host pages.
enum { U_BACKED = 1u << 31, U_POISON = 1u << 30 };
#define U_START 0x3fffffffu
typedef struct { uint32_t state; uint16_t refs[UNIT / HPG]; } __attribute__((aligned(16))) Unit;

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
    Unit *unit;
    volatile uint64_t units, peak, pinned, parts, prot_calls, failures, last_addr;
    volatile int32_t last_err;
    volatile int poisoned;
} P;

static char why_buf[256];   // the reason of a failed reservation, with its numbers (plat_win_init's caller prints it)

static void note(int32_t err, uint64_t a) {
    __atomic_add_fetch(&P.failures, 1, __ATOMIC_RELAXED);
    __atomic_store_n(&P.last_err, err, __ATOMIC_RELAXED);
    __atomic_store_n(&P.last_addr, a, __ATOMIC_RELAXED);
}

static int bit_of(const uint8_t *b, uint64_t k) { return __atomic_load_n(&b[k >> 3], __ATOMIC_ACQUIRE) >> (k & 7) & 1; }

// Back a fixed range of direct memory. Shared pages are zeroed before publication. A native stack's
// active owner can zero its new pages in place. This uses kernel calls and already backed memory.
int32_t ps5_map_zeroed(uint64_t at, uint64_t len, int64_t total, int64_t *start_out, int private_mapping) {
    int64_t start = -1;
    int32_t r = sceKernelAllocateDirectMemory(0, total, (size_t)len, UNIT, PS5_KERNEL_DIRECT_TYPE_CPU, &start);
    if (r) return r;
    if (!private_mapping) {
        void *scratch = NULL;
        r = sceKernelMapDirectMemory(&scratch, (size_t)len, CPU_RW, 0, start, PS5_KERNEL_PAGE_SIZE);
        if (r || !scratch) {
            sceKernelReleaseDirectMemory(start, (size_t)len);
            return r ? r : PS5_SHM_NO_PLACE;
        }
        memset(scratch, 0, (size_t)len);
        sceKernelMunmap(scratch, (size_t)len);
    }
    void *placed = (void *)(uintptr_t)at;
    r = sceKernelMapDirectMemory(&placed, (size_t)len, CPU_RW, PS5_KERNEL_MAP_FIXED, start, PS5_KERNEL_PAGE_SIZE);
    if (r == 0 && placed != (void *)(uintptr_t)at) sceKernelMunmap(placed, (size_t)len), r = PS5_SHM_NO_PLACE;
    if (r) {
        sceKernelReleaseDirectMemory(start, (size_t)len);
        return r;
    }
    if (private_mapping) memset(placed, 0, (size_t)len);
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
static int32_t tpart_back(Table *t, uint64_t k, int *made) {
    if (bit_of(t->part, k)) return 0;
    tlock();
    int32_t r = 0;
    if (!bit_of(t->part, k)) {
        uint64_t off = k * TPART, len = t->size - off < TPART ? t->size - off : TPART;
        int64_t start;
        r = ps5_map_zeroed(t->lo + off, len, P.dm_total, &start, 0);
        if (!r) {
            __atomic_fetch_or(&t->part[k >> 3], (uint8_t)(1u << (k & 7)), __ATOMIC_RELEASE);
            __atomic_add_fetch(&P.parts, 1, __ATOMIC_RELAXED);
            if (made) *made = 1;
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

// Back the metadata before the fault handler accesses it, including chunks crossing a table part.
int ps5_win_touch_tables(uint64_t lo, uint64_t hi) {
    for (int i = 0, n = tables(); i < n; i++) {
        Table *t = &P.t[i];
        if (t->shift < 0) continue;
        const uint64_t first = ((lo - P.base) >> t->shift) * t->esize;
        const uint64_t last = ((hi - 1 - P.base) >> t->shift) * t->esize;
        for (uint64_t p = first / TPART; p <= last / TPART && p * TPART < t->size; ++p)
            if (tpart_back(t, p, NULL)) return 0;
    }
    return 1;
}

// ---- units

static int inside(uint64_t a, uint64_t n) { return P.size && a >= P.base && a < P.end && n <= P.end - a; }

// The word of unit ua, its part of the table backed; NULL when that failed.
static Unit *ucell(uint64_t ua) {
    uint64_t i = (ua - P.base) / UNIT;
    return tpart_back(&P.t[T_UNITS], i * sizeof(*P.unit) / TPART, NULL) ? NULL : &P.unit[i];
}
// The word without backing anything: 0 (not backed) where the table's part has no memory.
static Unit *upeek(uint64_t ua) {
    uint64_t i = (ua - P.base) / UNIT;
    if (!bit_of(P.t[T_UNITS].part, i * sizeof(*P.unit) / TPART)) return NULL;
    return &P.unit[i];
}
static uint32_t ustate(const Unit *c) { return c ? __atomic_load_n(&c->state, __ATOMIC_ACQUIRE) : 0; }
static void uset(Unit *c, uint32_t v) { __atomic_store_n(&c->state, v, __ATOMIC_RELEASE); }
static int held(const Unit *c) { return c->refs[0] || c->refs[1] || c->refs[2] || c->refs[3]; }

static int32_t poison(Unit *c, int32_t error) {
    uset(c, ustate(c) | U_POISON);
    __atomic_store_n(&P.poisoned, 1, __ATOMIC_RELEASE);
#ifdef __PROSPERO__
    static const char message[] = "PS5 VM: failed to restore or release a direct-memory unit; unit poisoned\n";
    ps5_klog_write(message, sizeof message - 1);
#endif
    return error;
}

int ps5_win_poisoned(uint64_t addr, uint64_t n) {
    if (!__atomic_load_n(&P.poisoned, __ATOMIC_ACQUIRE) || !n) return 0;
    for (uint64_t a = addr & ~(UNIT - 1); a < addr + n; a += UNIT)
        if (ustate(upeek(a)) & U_POISON) return 1;
    return 0;
}

// The console's CPU protection. Imported host pages do not pass through this path.
static int kprot(int p) {
    return p & CK_W ? CPU_RW : p & CK_R ? PS5_KERNEL_PROT_CPU_READ : 0;
}
static int core_prot(uint64_t h) {
    int p = ck_win_host_prot(h);
    return p < 0 ? 0 : p;
}

// Coalesce adjacent host pages with the same CPU protection into one kernel call.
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

// Return direct backing and restore the reservation. Poison the unit on any incomplete transition.
static int32_t unback(uint64_t ua, Unit *c) {
    void *placed = (void *)(uintptr_t)ua;
    int32_t r = sceKernelReserveVirtualRange(&placed, UNIT, PS5_KERNEL_MAP_FIXED, UNIT);
    if (r == 0 && placed != (void *)(uintptr_t)ua) sceKernelMunmap(placed, UNIT), r = PS5_SHM_NO_PLACE;
    if (r) {
        r = sceKernelMunmap((void *)(uintptr_t)ua, UNIT);
        if (r) return poison(c, r);
        // The fixed replacement failed. The checked reserve cannot clobber an intervening mapping.
        r = ps5_vrange_reserve_at((void *)(uintptr_t)ua, UNIT);
        if (r) return poison(c, r);
    }
    r = sceKernelReleaseDirectMemory((int64_t)(ustate(c) & U_START) * (int64_t)UNIT, UNIT);
    if (r) return poison(c, r);
    uset(c, 0);
    __atomic_sub_fetch(&P.units, 1, __ATOMIC_RELAXED);
    return 0;
}

// ---- the primitives

void ck_os_info(CkOsInfo *o) {
    memset(o, 0, sizeof *o);
    o->host_page = HPG;
    o->pin_grain = o->chunk_min = UNIT;
    o->eager_max = 1ull << 20;
    o->chunk = 1ull << 20;
    o->default_source = PLAT_WIN_SRC_MARKS;
    o->sources = CK_SRC_MARKS;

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
    // Each unit holds its backing and the active import reference count.
    uint64_t tb = ((size / UNIT) * sizeof(*P.unit) + UNIT - 1) & ~(UNIT - 1);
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
    table_add((uint64_t)(uintptr_t)ut, tb, size / UNIT * sizeof(*P.unit), sizeof(*P.unit), 16);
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
        Unit *c = ucell(ua);
        if (!c || (ustate(c) & U_POISON)) {
            ok = 0, run_flush(&r);
            break;
        }
        int fresh = 0;
        if (!(ustate(c) & U_BACKED)) {
            int64_t start;
            int32_t err = ps5_map_zeroed(ua, UNIT, P.dm_total, &start, 0);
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
        for (uint64_t hp = ua; hp < ua + UNIT; hp += HPG) {
            int in = hp >= h && hp < e;
            if (!in && !fresh) {   // a host page of a unit backed before: as it was
                run_flush(&r);
                continue;
            }
            // A fresh unit is mapped read-write: only its other host pages need a call (ps5_mem.c back_unit)
            int k = kprot(in ? prot : core_prot(hp));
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
            Unit *c = upeek(ua);
            if (ustate(c) & U_BACKED) {
                const int32_t err = unback(ua, c);
                if (err) note(err, ua);
            }
        }
    }
    if (fresh_map != fresh_stack) free(fresh_map);
    return ok;
}

int ck_os_decommit(uint64_t h, uint64_t n) {
    if (!n || !inside(h, n)) return 0;
    uint64_t e = h + n;
    for (uint64_t hp = h; hp < e; hp += HPG)
        if (ck_os_pinned(hp) || (ustate(upeek(hp & ~(UNIT - 1))) & U_POISON)) return 0;
    int ok = 1;
    for (uint64_t ua = h & ~(UNIT - 1); ua < e; ua += UNIT) {
        Unit *c = upeek(ua);
        const uint32_t v = ustate(c);
        if (!(v & U_BACKED)) continue;
        uint64_t lo = ua > h ? ua : h, hi = ua + UNIT < e ? ua + UNIT : e;
        int rest = held(c);
        // Given back whole when no host page of it keeps memory in the core's view (the ones of [lo, hi) are about to
        // lose theirs); a pinned unit never (the GPU reaches it at this address for as long as any command names it)
        for (uint64_t hp = ua; hp < ua + UNIT && !rest; hp += HPG)
            if ((hp < lo || hp >= hi) && ck_win_host_prot(hp) >= 0) rest = 1;
        if (!rest) {
            int32_t err = unback(ua, c);
            if (err) note(err, ua), ok = 0;
            continue;
        }
        // Kept: its host pages of [lo, hi) zeroed in place (made writable for it first) and left inaccessible
        int32_t err = sceKernelMprotect((void *)(uintptr_t)lo, (size_t)(hi - lo), CPU_RW);
        if (err) {
            note(err, lo), ok = 0;
            continue;
        }
        memset((void *)(uintptr_t)lo, 0, (size_t)(hi - lo));
        if ((err = sceKernelMprotect((void *)(uintptr_t)lo, (size_t)(hi - lo), 0))) note(err, lo), ok = 0;
        __atomic_add_fetch(&P.prot_calls, 2, __ATOMIC_RELAXED);
    }
    return ok;
}

int ck_os_protect(uint64_t h, uint64_t n, int prot) {
    if (!n || !inside(h, n)) return 0;
    Run r = {0};
    for (uint64_t hp = h; hp < h + n; hp += HPG) {
        const uint32_t v = ustate(upeek(hp & ~(UNIT - 1)));
        if (v & U_POISON) return 0;
        if (!(v & U_BACKED)) {   // no memory: nothing to protect (the core does not ask for one)
            run_flush(&r);
            continue;
        }
        if (ck_os_pinned(hp)) {
            note(PS5_SHM_NO_PLACE, hp);
            return 0;
        }
        run_add(&r, hp, kprot(prot));
    }
    run_flush(&r);
    if (r.err) note(r.err, h);
    return r.err == 0;
}

int ck_os_fault_install(const char **why) {
    (void)why;
    ps5_fault_install();   // the shared window and then application hooks
    return 1;
}

int ck_os_watch(uint64_t addr, uint64_t n, int on) { return (void)addr, (void)n, (void)on, 0; }
int ck_os_watch_collect(uint64_t addr, uint64_t n, uint8_t *dirty) { return (void)addr, (void)n, (void)dirty, 0; }

int ck_os_pinned(uint64_t addr) {
    const Unit *c = upeek(addr & ~(UNIT - 1));
    return c && c->refs[(addr & (UNIT - 1)) / HPG] != 0;
}

void ck_os_unpin(uint64_t addr, uint64_t n) {
    for (uint64_t hp = addr; hp < addr + n; hp += HPG) {
        Unit *cell = upeek(hp & ~(UNIT - 1));
        if (!--cell->refs[(hp & (UNIT - 1)) / HPG] && !held(cell))
            __atomic_sub_fetch(&P.pinned, 1, __ATOMIC_RELAXED);
    }
}

// The window holds its lock. An import protects its host pages from CPU protection changes,
// and its units from backing reuse. RADV grants GPU access separately.
int ck_os_pin(uint64_t addr, uint64_t n) {
    if (!n || !inside(addr, n) || ((addr | n) & (HPG - 1))) return 0;
    uint64_t hp = addr;
    for (; hp < addr + n; hp += HPG) {
        Unit *cell = upeek(hp & ~(UNIT - 1));
        if ((ustate(cell) & (U_BACKED | U_POISON)) != U_BACKED) break;
        uint16_t *refs = &cell->refs[(hp & (UNIT - 1)) / HPG];
        if (*refs == UINT16_MAX) break;
        if (!held(cell)) __atomic_add_fetch(&P.pinned, 1, __ATOMIC_RELAXED);
        ++*refs;
    }
    if (hp == addr + n) return 1;
    ck_os_unpin(addr, hp - addr);
    return 0;
}

// Backed units over the range (ps5_mem.c plat_mem_resident); a part of the units' table without memory is a run of
// units without any, skipped whole.
uint64_t ck_os_resident(uint64_t addr, uint64_t n) {
    if (!P.size || !n) return 0;
    uint64_t lo = addr > P.base ? addr : P.base, e = addr + n < addr ? UINT64_MAX : addr + n, got = 0;
    if (e > P.end) e = P.end;
    const uint64_t span = TPART / sizeof(*P.unit) * UNIT;   // the window bytes of one part of the units' table
    for (uint64_t ua = lo & ~(UNIT - 1); ua < e;) {
        if (!bit_of(P.t[T_UNITS].part, ((ua - P.base) / UNIT) * sizeof(*P.unit) / TPART)) {
            ua = P.base + ((ua - P.base) / span + 1) * span;
            continue;
        }
        if (ustate(upeek(ua)) & U_BACKED) {
            uint64_t a = ua > lo ? ua : lo, b = ua + UNIT < e ? ua + UNIT : e;
            got += b - a;
        }
        ua += UNIT;
    }
    return got;
}

int ck_os_memfd(void) { return -1; }


// ---- for ps5_mem.c

// From the fault handler: a table part backed at first touch, else the core
// (with the parts it will read for a window address backed first). 1 when the access may run again.
int ps5_win_fault(uint64_t addr, int access, uint64_t pc, uint64_t ret, uint64_t *resume) {
    for (int i = 0, n = tables(); i < n; i++) {
        Table *t = &P.t[i];
        if (addr - t->lo >= t->size) continue;
        // A table is read-write wherever it has memory: a fault on a part with memory lost a race with another thread
        // backing it, and runs again
        const uint64_t part = (addr - t->lo) / TPART;
        int made = 0;
        if (access == 8 || tpart_back(t, part, &made) != 0) return 0;
        // Only offer the resume redirect for the dirty table (lifted code's first mark); other tables (P.unit, W.ps,
        // W.hs) fault while window.c holds W.lock and must never be redirected out.
        if (t->lo == (uint64_t)(uintptr_t)plat_win_dirty_table) ck_win_resumed(resume);
        return made ? 1 : 2;
    }
    if (P.size && addr - P.base < P.size && !ps5_win_touch_tables(addr, addr + 1)) return 0;
    CkFault f = {addr, pc, ret, access, resume};
    return ck_win_fault(&f);
}

uint64_t ps5_backed_bytes(void) {
    return __atomic_load_n(&P.units, __ATOMIC_RELAXED) * UNIT + ps5_stack_backed_bytes();
}

uint64_t plat_ps5_import_units(void) { return __atomic_load_n(&P.pinned, __ATOMIC_RELAXED); }

// A line of the backend's own counters (units, pins, table parts, protection calls, the last kernel error).
void ps5_win_report(char *out, size_t cap) {
    snprintf(out, cap,
             "window %#llx-%#llx: units %llu (peak %llu, %.0f MiB), pinned %llu, table parts %llu (%.1f MiB), "
             "protection calls %llu, failures %llu (last %#x at %#llx), native stacks %.2f MiB (peak %.2f MiB)",
             (unsigned long long)P.base, (unsigned long long)P.end, (unsigned long long)P.units,
             (unsigned long long)P.peak, P.units * (double)UNIT / 1048576.0, (unsigned long long)P.pinned,
             (unsigned long long)P.parts, P.parts * (double)TPART / 1048576.0, (unsigned long long)P.prot_calls,
             (unsigned long long)P.failures, (unsigned)P.last_err, (unsigned long long)P.last_addr,
             ps5_stack_backed_bytes() / 1048576.0, ps5_stack_peak_bytes() / 1048576.0);
}
