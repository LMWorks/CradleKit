// SPDX-License-Identifier: GPL-3.0-or-later
// New for CradleKit; the bookkeeping follows darwin_mem.c and ps5_mem.c (4 KiB guest pages over 16 KiB host pages, the
// write watch by write protection) and Grapnel's software dirty marks (a64-kit A64_MARK, rx_backend.c collect_in).
// The guest window's OS-independent core (platform.h "the guest window"): every guest page's state and protection, the
// host pages' bookkeeping, the commit policy, the dirty table and its query, the fault dispatch and the statistics. The
// backends provide the primitives of window_os.h and nothing else.
//
// Tables, costing memory only where they are touched (ps and hs mapped by ck_os_table):
// - ps: one byte per guest page: its state (bits 0-1: PLAT_WIN_FREE/RESERVED/COMMITTED), its protection (bits 2-4:
//   PLAT_WIN_R/W/X), P_PENDING (committed for the guest, waiting for its first touch: its host page has no memory), and
//   the source that fills its dirty byte (bits 6-7: PLAT_WIN_SRC_* - 1, so 0 is PLAT_WIN_SRC_NONE).
// - hs: one byte per host page: H_BACKED (the host page has memory: ck_os_commit made it, ck_os_decommit has not undone
//   it), H_ARMED (write-protected for the PROTECT source), H_PINNED (given to the GPU).
// - the dirty table (platform.h), one byte per guest page of the span: an array in the program's image
//   (plat_win_dirty_table, src/window_table.c or the application's), not mapped here.
// The page and host-page tables cover the usable window [base, limit) only.
// Invariants: a guest page is P_PENDING only while its host page is not H_BACKED (backing a host page backs all of its
// committed guest pages); a host page that is not H_BACKED holds zero (it was never committed, or ck_os_decommit gave
// its memory back); a guest page that is not committed inside an H_BACKED host page holds zero (decommit zeroes it in
// place). Every change runs under one spinlock (W.lock), which the fault path takes only for faults that are the
// library's own; the readers (plat_win_state, the fault path's first look) read the bytes without it.
#include <string.h>

#include "platform.h"
#include "window_os.h"
#if defined(__PROSPERO__) || defined(CK_PS5_WINDOW_HOST)
#include <stdlib.h>
#include "ps5/ps5_int.h"
#include "ps5_import.h"
#endif

#define PG 4096ull
enum { S_MASK = 3, P_SHIFT = 2, P_PENDING = 1 << 5, SRC_SHIFT = 6 };
enum { SRC_NONE, SRC_MARKS, SRC_OSWATCH, SRC_PROTECT };   // the 2-bit field: PLAT_WIN_SRC_* - 1
enum { H_BACKED = 1, H_ARMED = 2, H_PINNED = 4, H_NEW = 8 };

#if defined(__PROSPERO__) || defined(CK_PS5_WINDOW_HOST)
typedef struct ImportPayload {
    uint64_t first, end;
    struct ImportPayload *next;
} ImportPayload;
static ImportPayload *imports;   // protected by W.lock

static int imported_guest_pages(uint64_t first, uint64_t end) {
    for (const ImportPayload *p = imports; p; p = p->next)
        if (first < p->end && p->first < end) return 1;
    return 0;
}
#endif

uint64_t plat_win_dirty_mask;

static struct {
    volatile int state;   // 0 not tried, 1 up, -1 failed (why says why)
    const char *why;
    uint64_t base, span, end, hpg, gph;   // end: the limit; gph: guest pages per host page
    unsigned hshift;
    uint8_t *ps, *hs, *dirty;
    CkOsInfo os;
    uint64_t eager_max, chunk;
    int default_source;
    volatile int lock;
    int (*volatile access_hook)(const PlatWinFault *f);
    void (*volatile resume_hook)(uint64_t *pc);
    // statistics (PlatWinStats); pages, host pages and counts
    // One past the highest page ever reserved: everything from there on is free, so plat_win_state need not read the
    // page states up to the window's end to say so (on Windows that read committed ~124 MiB of the table)
    volatile uint64_t hi;
    volatile uint64_t n_reserved, n_committed, n_backed, n_pinned;
    volatile uint64_t touch_faults, touch_fail, protect_faults, hook_calls, hook_taken, queries, query_ns;
} W;

// ---- the lock: a spinlock, not a mutex, because the fault path takes it on the faulting thread inside a signal or
// vectored handler; nothing holds it while it writes guest memory the protection could refuse.
static void lock(void) {
    unsigned spins = 0;
    while (__atomic_exchange_n(&W.lock, 1, __ATOMIC_ACQUIRE))
        while (__atomic_load_n(&W.lock, __ATOMIC_RELAXED))
            if (++spins < 256) plat_pause();
            else plat_yield();
}
static void unlock(void) { __atomic_store_n(&W.lock, 0, __ATOMIC_RELEASE); }

static void count(volatile uint64_t *c, int64_t d) { __atomic_add_fetch(c, (uint64_t)d, __ATOMIC_RELAXED); }

static uint64_t gidx(uint64_t a) { return (a - W.base) >> 12; }
static uint64_t hidx(uint64_t a) { return (a - W.base) >> W.hshift; }
static uint64_t haddr(uint64_t h) { return W.base + (h << W.hshift); }
static uint8_t ps_get(uint64_t i) { return __atomic_load_n(&W.ps[i], __ATOMIC_RELAXED); }
static uint8_t hs_get(uint64_t h) { return __atomic_load_n(&W.hs[h], __ATOMIC_RELAXED); }
static int st_of(uint8_t b) { return b & S_MASK; }
static int prot_of(uint8_t b) { return (b >> P_SHIFT) & 7; }
static int src_of(uint8_t b) { return b >> SRC_SHIFT; }

// A guest page's byte with a new state and protection; the source bits stay, P_PENDING as given. Keeps the counters.
static void page_set(uint64_t i, int st, int prot, int pending) {
    uint8_t o = W.ps[i];
    if (st_of(o) != st) {
        if (st_of(o) == PLAT_WIN_RESERVED) count(&W.n_reserved, -1);
        if (st_of(o) == PLAT_WIN_COMMITTED) count(&W.n_committed, -1);
        if (st == PLAT_WIN_RESERVED) count(&W.n_reserved, 1);
        if (st == PLAT_WIN_COMMITTED) count(&W.n_committed, 1);
    }
#if defined(__PROSPERO__) || defined(CK_PS5_WINDOW_HOST)
    const unsigned source = SRC_MARKS << SRC_SHIFT;
#else
    const unsigned source = o & (3u << SRC_SHIFT);
#endif
    uint8_t v = (uint8_t)(source | st | (prot << P_SHIFT) | (pending ? P_PENDING : 0));
    __atomic_store_n(&W.ps[i], v, __ATOMIC_RELAXED);
}
static void hs_set(uint64_t h, uint8_t set, uint8_t clear) {
    uint8_t o = W.hs[h], v = (uint8_t)((o | set) & ~clear);
    if ((o ^ v) & H_BACKED) count(&W.n_backed, (v & H_BACKED) ? 1 : -1);
    if ((o ^ v) & H_PINNED) count(&W.n_pinned, (v & H_PINNED) ? 1 : -1);
    __atomic_store_n(&W.hs[h], v, __ATOMIC_RELAXED);
}

// The protection host page h should have from its committed guest pages (CK_R | CK_W), without write while armed.
static int want(uint64_t h) {
    int p = 0;
    for (uint64_t i = h * W.gph, e = i + W.gph; i < e; i++) {
        uint8_t b = ps_get(i);
        if (st_of(b) == PLAT_WIN_COMMITTED) p |= prot_of(b) & (CK_R | CK_W);
    }
#if !defined(__PROSPERO__) && !defined(CK_PS5_WINDOW_HOST)
    if (hs_get(h) & H_ARMED) p &= ~CK_W;
#endif
    return p;
}
static int any_committed(uint64_t h) {
    for (uint64_t i = h * W.gph, e = i + W.gph; i < e; i++)
        if (st_of(ps_get(i)) == PLAT_WIN_COMMITTED) return 1;
    return 0;
}
// A committed writable guest page of host page h whose writes the PROTECT source tracks.
static int protect_w(uint64_t h) {
    for (uint64_t i = h * W.gph, e = i + W.gph; i < e; i++) {
        uint8_t b = ps_get(i);
        if (st_of(b) == PLAT_WIN_COMMITTED && (prot_of(b) & PLAT_WIN_W) && src_of(b) == SRC_PROTECT) return 1;
    }
    return 0;
}

int ck_win_host_prot(uint64_t a) {
    if (!ck_win_contains(a)) return -1;
    uint64_t h = hidx(a);
    return hs_get(h) & H_BACKED ? want(h) : -1;
}

int ck_win_contains(uint64_t a) { return W.state > 0 && a >= W.base && a < W.end; }

// Gives the backed host pages of [h0, h1) the protection their guest pages want, one call per run with the same one.
// only: just the host pages with that bit (H_NEW), 0 for all.
static int apply(uint64_t h0, uint64_t h1, uint8_t only) {
    int ok = 1;
    for (uint64_t h = h0; h < h1;) {
        uint8_t f = hs_get(h);
        if (!(f & H_BACKED) || (only && !(f & only))
#if defined(__PROSPERO__) || defined(CK_PS5_WINDOW_HOST)
            || (f & H_PINNED)
#endif
        ) {
            h++;
            continue;
        }
        int p = want(h);
        uint64_t e = h + 1;
        while (e < h1 && (hs_get(e) & H_BACKED) && (!only || (hs_get(e) & only)) && want(e) == p
#if defined(__PROSPERO__) || defined(CK_PS5_WINDOW_HOST)
               && !(hs_get(e) & H_PINNED)
#endif
        ) e++;
        if (!ck_os_protect(haddr(h), (e - h) << W.hshift, p)) ok = 0;
        h = e;
    }
    return ok;
}

// Arms (for the PROTECT source) the host pages of [h0, h1) that hold a tracked writable page, are not pinned and, with
// fresh_only, have no memory yet (newly backed pages start unwritten; a backed one that is not armed was written, and
// stays disarmed until the query that reports it).
static void arm(uint64_t h0, uint64_t h1, int fresh_only) {
#if defined(__PROSPERO__) || defined(CK_PS5_WINDOW_HOST)
    (void)h0;
    (void)h1;
    (void)fresh_only;
#else
    for (uint64_t h = h0; h < h1; h++) {
        uint8_t f = hs_get(h);
        if (f & (H_PINNED | H_ARMED) || (fresh_only && (f & H_BACKED))) continue;
        if (protect_w(h)) hs_set(h, H_ARMED, 0);
    }
#endif
}

// The PROTECT-tracked writable pages of host page h written: what a write to the host page may have touched.
static void mark_protect_w(uint64_t h) {
    for (uint64_t i = h * W.gph, e = i + W.gph; i < e; i++) {
        uint8_t b = ps_get(i);
        if (st_of(b) == PLAT_WIN_COMMITTED && (prot_of(b) & PLAT_WIN_W) && src_of(b) == SRC_PROTECT)
            __atomic_store_n(&W.dirty[i], (uint8_t)1, __ATOMIC_RELEASE);
    }
}

// Backs the host pages of [h0, h1) that hold a committed guest page and have no memory yet, one ck_os_commit per run
// with the same protection. 0 when the host refused one (its pages stay pending).
static int host_commit(uint64_t h0, uint64_t h1) {
    int ok = 1;
    for (uint64_t h = h0; h < h1;) {
        if ((hs_get(h) & H_BACKED) || !any_committed(h)) {
            h++;
            continue;
        }
        int p = want(h);
        uint64_t e = h + 1;
        while (e < h1 && !(hs_get(e) & H_BACKED) && any_committed(e) && want(e) == p) e++;
        if (!ck_os_commit(haddr(h), (e - h) << W.hshift, p)) {
            ok = 0;
            h = e;
            continue;
        }
        for (uint64_t x = h; x < e; x++) {
            hs_set(x, H_BACKED, 0);
            for (uint64_t i = x * W.gph, ie = i + W.gph; i < ie; i++)
                if (ps_get(i) & P_PENDING) __atomic_store_n(&W.ps[i], (uint8_t)(ps_get(i) & ~P_PENDING), __ATOMIC_RELAXED);
        }
        h = e;
    }
    return ok;
}

// [addr, addr + n) rounded out to guest pages and checked against the window: page indexes [*i0, *i1). 0 outside.
static int range(uint64_t addr, uint64_t n, uint64_t *i0, uint64_t *i1) {
    if (W.state <= 0 || !n || addr < W.base || addr >= W.end || n > W.end - addr) return 0;
    *i0 = gidx(addr & ~(PG - 1));
    *i1 = gidx((addr + n + PG - 1) & ~(PG - 1));
    return 1;
}
static uint64_t h_of(uint64_t i) { return i / W.gph; }

// ---- environment and policy

static uint64_t env_u64(const char *suffix, uint64_t otherwise, uint64_t scale) {
    char name[96], v[32];
    const char *pre = plat_config.env_prefix ? plat_config.env_prefix : "";
    size_t k = strlen(pre);
    if (k + strlen(suffix) + 1 > sizeof name) return otherwise;
    memcpy(name, pre, k);
    strcpy(name + k, suffix);
    if (!plat_getenv(name, v, sizeof v)) return otherwise;
    uint64_t x = 0;
    for (const char *p = v; *p >= '0' && *p <= '9'; p++) x = x * 10 + (uint64_t)(*p - '0');
    return x ? x * scale : otherwise;
}

static int env_source(int otherwise) {
    char name[96], v[16];
    const char *pre = plat_config.env_prefix ? plat_config.env_prefix : "";
    if (strlen(pre) + sizeof "WIN_DIRTY" > sizeof name) return otherwise;
    strcpy(name, pre);
    strcat(name, "WIN_DIRTY");
    if (!plat_getenv(name, v, sizeof v)) return otherwise;
    return !strcmp(v, "marks") ? PLAT_WIN_SRC_MARKS : !strcmp(v, "oswatch") ? PLAT_WIN_SRC_OSWATCH
         : !strcmp(v, "protect") ? PLAT_WIN_SRC_PROTECT : !strcmp(v, "none") ? PLAT_WIN_SRC_NONE : otherwise;
}

static int pow2(uint64_t x) { return x && !(x & (x - 1)); }

static int supported(int src) {
#if defined(__PROSPERO__) || defined(CK_PS5_WINDOW_HOST)
    return src == PLAT_WIN_SRC_MARKS;
#else
    return src == PLAT_WIN_SRC_NONE || src == PLAT_WIN_SRC_MARKS || (src > 0 && src <= PLAT_WIN_SRC_PROTECT &&
                                                                      (W.os.sources & (1u << src)));
#endif
}

void plat_win_commit_policy(uint64_t eager_max, uint64_t chunk) {
    lock();
    if (eager_max) W.eager_max = eager_max;
    uint64_t lo = W.os.chunk_min > W.hpg ? W.os.chunk_min : W.hpg;
    if (chunk && pow2(chunk)) W.chunk = chunk < lo ? lo : chunk;
    unlock();
}

// ---- init

int plat_win_init(const char **why) {
    if (__atomic_load_n(&W.state, __ATOMIC_ACQUIRE) > 0) return 1;
    lock();
    if (W.state) {
        int ok = W.state > 0;
        if (!ok && why) *why = W.why;
        unlock();
        return ok;
    }
    const char *err = NULL;
    uint64_t base = plat_config.win_base ? plat_config.win_base : PLAT_WIN_DEFAULT_BASE;
    uint64_t span = plat_config.win_span ? plat_config.win_span : PLAT_WIN_DEFAULT_SPAN;
    uint64_t limit = plat_config.win_limit;
    if (!limit) {   // base + span, capped at the default limit when the window starts below it
        limit = base + span;
        if (base < PLAT_WIN_DEFAULT_LIMIT && limit > PLAT_WIN_DEFAULT_LIMIT) limit = PLAT_WIN_DEFAULT_LIMIT;
    }
    uint64_t tsize = PLAT_WIN_DIRTY_BYTES(span);
    if (!pow2(span) || span < (1ull << 30) || span > (1ull << 46))
        err = "plat_config.win_span is not a power of two from 1 GiB to 64 TiB";
    else if (base % span) err = "plat_config.win_base is not a multiple of win_span";
    else if (limit <= base || limit - base > span || limit % (1ull << 30))
        err = "plat_config.win_limit is not a multiple of 1 GiB above win_base and at most win_base + win_span";
    else if (limit > (1ull << 47)) err = "the window does not fit the user address space";
    else if (plat_win_dirty_table_bytes != tsize)
        err = "the dirty table (plat_win_dirty_table_bytes) is not sized for plat_config.win_span: define it with "
              "PLAT_WIN_DIRTY_TABLE(span) in the application";
    if (!err) {
        ck_os_info(&W.os);
        W.base = base, W.span = span, W.end = limit, W.hpg = W.os.host_page, W.gph = W.hpg / PG;
        W.hshift = (unsigned)__builtin_ctzll(W.hpg);
        W.eager_max = plat_config.win_eager_max ? plat_config.win_eager_max : W.os.eager_max;
        W.eager_max = env_u64("WIN_EAGER_KB", W.eager_max, 1024);
        uint64_t chunk = plat_config.win_commit_chunk ? plat_config.win_commit_chunk : W.os.chunk;
        chunk = env_u64("WIN_CHUNK_KB", chunk, 1024);
        uint64_t lo = W.os.chunk_min > W.hpg ? W.os.chunk_min : W.hpg;
        W.chunk = !pow2(chunk) || chunk < lo ? (pow2(W.os.chunk) && W.os.chunk >= lo ? W.os.chunk : lo) : chunk;
        int src = plat_config.win_dirty_source ? plat_config.win_dirty_source : W.os.default_source;
        src = env_source(src);
        W.default_source = src != PLAT_WIN_SRC_DEFAULT && supported(src) ? src : W.os.default_source;
    }
    if (!err && ck_os_reserve(base, limit - base, &err)) {
        W.dirty = plat_win_dirty_table;
        W.ps = ck_os_table((limit - base) >> 12, &err);
        W.hs = W.ps ? ck_os_table((limit - base) >> W.hshift, &err) : NULL;
        // The handler last: it reads the tables. (A failure from here leaves the window reserved: the process is not
        // expected to go on without it.)
        if (W.hs && ck_os_fault_install(&err)) {
            plat_win_dirty_mask = tsize - 1;
            __atomic_store_n(&W.state, 1, __ATOMIC_RELEASE);
            unlock();
            return 1;
        }
    }
    W.why = err ? err : "the window could not be set up";
    if (why) *why = W.why;
    __atomic_store_n(&W.state, -1, __ATOMIC_RELEASE);
    unlock();
    return 0;
}

uint64_t plat_win_base(void) { return W.state > 0 ? W.base : 0; }
uint64_t plat_win_span(void) { return W.state > 0 ? W.span : 0; }
uint64_t plat_win_limit(void) { return W.state > 0 ? W.end : 0; }
uint64_t plat_win_host_page(void) { return W.state > 0 ? W.hpg : 0; }

// ---- state changes

int plat_win_reserve(uint64_t addr, uint64_t n) {
    uint64_t i0, i1;
    if (!range(addr, n, &i0, &i1)) return 0;
    lock();
    int ok = 1;
#if defined(__PROSPERO__) || defined(CK_PS5_WINDOW_HOST)
    ok = !ps5_win_poisoned(addr, n);
#endif
    for (uint64_t i = i0; i < i1 && ok; i++) ok = st_of(W.ps[i]) == PLAT_WIN_FREE;
    if (ok) {
        for (uint64_t i = i0; i < i1; i++) page_set(i, PLAT_WIN_RESERVED, 0, 0);
        if (i1 > W.hi) __atomic_store_n(&W.hi, i1, __ATOMIC_RELEASE);
    }
    unlock();
    return ok;
}

// Committed pages of [i0, i1) to state st (RESERVED, or FREE for the reserved ones too). Host pages left with no
// committed guest page give their memory back (unless pinned); the guest pages of the others are zeroed in place, the
// host page made writable for it (and disarmed: its tracked pages count as written, since the watch was off meanwhile).
// Lock held.
static int decommit_locked(uint64_t i0, uint64_t i1, int st) {
#if defined(__PROSPERO__) || defined(CK_PS5_WINDOW_HOST)
    if (ps5_win_poisoned(W.base + i0 * PG, (i1 - i0) * PG)) return 0;
    if (imported_guest_pages(i0, i1)) return 0;
#endif
    int ok = 1;
    for (uint64_t i = i0; i < i1; i++) {
        int s = st_of(W.ps[i]);
        if (s == PLAT_WIN_COMMITTED) __atomic_store_n(&W.dirty[i], (uint8_t)0, __ATOMIC_RELAXED);
        if (s == PLAT_WIN_COMMITTED || (s == PLAT_WIN_RESERVED && st == PLAT_WIN_FREE)) page_set(i, st, 0, 0);
    }
    uint64_t h0 = h_of(i0), h1 = h_of(i1 - 1) + 1;
    for (uint64_t h = h0; h < h1;) {
        uint8_t f = hs_get(h);
        if (!(f & H_BACKED)) {
            h++;
            continue;
        }
#if defined(__PROSPERO__) || defined(CK_PS5_WINDOW_HOST)
        if (f & H_PINNED) {
            // The imported payload keeps this page RW. Zero only the released padding,
            // keeping the physical mapping and GPU access for its live neighbor.
            const uint64_t g0 = h * W.gph, g1 = g0 + W.gph;
            const uint64_t a = g0 < i0 ? i0 : g0, e = g1 > i1 ? i1 : g1;
            memset((void *)(uintptr_t)(W.base + a * PG), 0, (size_t)((e - a) * PG));
            ++h;
            continue;
        }
#endif
        if (!(f & H_PINNED) && !any_committed(h)) {   // a run of host pages to give back
            uint64_t e = h + 1;
#if defined(__PROSPERO__) || defined(CK_PS5_WINDOW_HOST)
            const uint64_t end = h1 < (h | 3u) + 1 ? h1 : (h | 3u) + 1;
#else
            const uint64_t end = h1;
#endif
            while (e < end && (hs_get(e) & (H_BACKED | H_PINNED)) == H_BACKED && !any_committed(e)) e++;
            const int released = ck_os_decommit(haddr(h), (e - h) << W.hshift);
            if (!released) ok = 0;
#if defined(__PROSPERO__) || defined(CK_PS5_WINDOW_HOST)
            if (released)
#endif
                for (uint64_t x = h; x < e; x++) hs_set(x, 0, H_BACKED | H_ARMED);
            h = e;
            continue;
        }
        // Kept: zero our guest pages of it in place. Flush OSWATCH for live neighbors before zeroing, then clear
        // OSWATCH after zeroing so the zeroing write itself is not reported as dirty after recommit (preserving any
        // concurrent write on live neighbors).
        int any_os = 0;
        uint64_t g0 = h * W.gph, g1 = g0 + W.gph;
        if (W.os.sources & CK_SRC_OSWATCH) {
            for (uint64_t g = g0; g < g1; g++)
                if (src_of(W.ps[g]) == SRC_OSWATCH) { any_os = 1; break; }
            if (any_os) {
                uint8_t tmp[64];
                if (W.gph <= sizeof tmp) {
                    memset(tmp, 0, (size_t)W.gph);
                    (void)ck_os_watch_collect(haddr(h), W.hpg, tmp);
                    for (uint64_t g = g0; g < g1; g++)
                        if (tmp[g - g0] && st_of(W.ps[g]) == PLAT_WIN_COMMITTED && src_of(W.ps[g]) == SRC_OSWATCH)
                            __atomic_store_n(&W.dirty[g], (uint8_t)1, __ATOMIC_RELAXED);
                }
            }
        }
        if (f & H_ARMED) {
            mark_protect_w(h);
            hs_set(h, 0, H_ARMED);
        }
        if (!ck_os_protect(haddr(h), W.hpg, CK_R | CK_W)) ok = 0;
        else {
            uint64_t a = g0 < i0 ? i0 : g0, e = g1 > i1 ? i1 : g1;
            memset((void *)(uintptr_t)(W.base + a * PG), 0, (size_t)((e - a) * PG));
            if (any_os) {
                uint8_t tmp[64];
                if (W.gph <= sizeof tmp) {
                    memset(tmp, 0, (size_t)W.gph);
                    (void)ck_os_watch_collect(haddr(h), W.hpg, tmp);
                    for (uint64_t g = g0; g < g1; g++)
                        if ((g < a || g >= e) && tmp[g - g0] && st_of(W.ps[g]) == PLAT_WIN_COMMITTED &&
                            src_of(W.ps[g]) == SRC_OSWATCH)
                            __atomic_store_n(&W.dirty[g], (uint8_t)1, __ATOMIC_RELAXED);
                }
            }
        }
        h++;
    }
    if (!apply(h0, h1, 0)) ok = 0;
    return ok;
}

int plat_win_decommit(uint64_t addr, uint64_t n) {
    uint64_t i0, i1;
    if (!range(addr, n, &i0, &i1)) return 0;
    lock();
    int ok = 1;
    for (uint64_t i = i0; i < i1 && ok; i++) ok = st_of(W.ps[i]) != PLAT_WIN_FREE;
    if (ok) ok = decommit_locked(i0, i1, PLAT_WIN_RESERVED);
    unlock();
    return ok;
}

int plat_win_release(uint64_t addr, uint64_t n) {
    uint64_t i0, i1;
    if (!range(addr, n, &i0, &i1)) return 0;
    lock();
    int ok = 1;
    for (uint64_t i = i0; i < i1 && ok; i++) ok = st_of(W.ps[i]) != PLAT_WIN_FREE;
    if (ok) ok = decommit_locked(i0, i1, PLAT_WIN_FREE);
    unlock();
    return ok;
}

int plat_win_commit(uint64_t addr, uint64_t n, int prot, int flags) {
    uint64_t i0, i1;
    if (!range(addr, n, &i0, &i1) || prot & ~7) return 0;
    lock();
    int ok = 1;
#if defined(__PROSPERO__) || defined(CK_PS5_WINDOW_HOST)
    ok = !ps5_win_poisoned(addr, n);
#endif
    for (uint64_t i = i0; i < i1 && ok; i++) {
        const uint8_t page = W.ps[i];
        ok = st_of(page) != PLAT_WIN_FREE;
#if defined(__PROSPERO__) || defined(CK_PS5_WINDOW_HOST)
        if ((st_of(page) != PLAT_WIN_COMMITTED || prot_of(page) != prot) &&
            (hs_get(h_of(i)) & H_PINNED) && imported_guest_pages(i, i + 1)) ok = 0;
#endif
    }
    if (ok) {
        int eager = flags & PLAT_WIN_EAGER ? 1 : flags & PLAT_WIN_ON_TOUCH ? 0 : (i1 - i0) * PG <= W.eager_max;
        for (uint64_t i = i0; i < i1; i++) {
            uint8_t b = W.ps[i];
            int was = st_of(b) == PLAT_WIN_COMMITTED;
            if (!was) __atomic_store_n(&W.dirty[i], (uint8_t)0, __ATOMIC_RELAXED);   // starts unwritten
            int pending = was ? (b & P_PENDING) != 0 : !(hs_get(h_of(i)) & H_BACKED);
            page_set(i, PLAT_WIN_COMMITTED, prot, pending);
        }
        uint64_t h0 = h_of(i0), h1 = h_of(i1 - 1) + 1;
        // Armed again also where a host page is backed and was disarmed by a write: that write marked its tracked pages
        // then, and the pages committed now must not go untracked until the next query.
        arm(h0, h1, 0);
        if (eager) ok = host_commit(h0, h1);
        if (!apply(h0, h1, 0)) ok = 0;
    }
    unlock();
    return ok;
}

int plat_win_protect(uint64_t addr, uint64_t n, int prot) {
    uint64_t i0, i1;
    if (!range(addr, n, &i0, &i1) || prot & ~7) return 0;
    lock();
    int ok = 1;
    for (uint64_t i = i0; i < i1 && ok; i++) {
        const uint8_t page = W.ps[i];
        ok = st_of(page) == PLAT_WIN_COMMITTED;
#if defined(__PROSPERO__) || defined(CK_PS5_WINDOW_HOST)
        if (prot_of(page) != prot && (hs_get(h_of(i)) & H_PINNED) && imported_guest_pages(i, i + 1)) ok = 0;
#endif
    }
    if (ok) {
        for (uint64_t i = i0; i < i1; i++) page_set(i, PLAT_WIN_COMMITTED, prot, (W.ps[i] & P_PENDING) != 0);
        uint64_t h0 = h_of(i0), h1 = h_of(i1 - 1) + 1;
        // A page that becomes writable under PROTECT is tracked from now on: its host page armed. (One that was
        // disarmed by a write was marked then; arming it again costs at most a fault.)
        arm(h0, h1, 0);
        ok = apply(h0, h1, 0);
    }
    unlock();
    return ok;
}

int plat_win_state(uint64_t addr, int *prot, uint64_t *end) {
    if (W.state <= 0 || addr < W.base || addr >= W.end) {
        if (prot) *prot = 0;
        if (end) *end = W.state > 0 && addr < W.base ? W.base : addr + PG;
        return PLAT_WIN_FREE;
    }
    uint64_t i = gidx(addr), all = (W.end - W.base) >> 12, n = __atomic_load_n(&W.hi, __ATOMIC_ACQUIRE);
    if (i >= n) {   // past everything ever reserved: free to the window's end, without reading the table
        if (prot) *prot = 0;
        if (end) *end = W.end;
        return PLAT_WIN_FREE;
    }
    uint8_t b = ps_get(i), key = b & (S_MASK | (7 << P_SHIFT));
    if (prot) *prot = st_of(b) == PLAT_WIN_COMMITTED ? prot_of(b) : 0;
    if (end) {
        uint64_t j = i + 1;
        while (j < n && (j & 7) && (ps_get(j) & (S_MASK | (7 << P_SHIFT))) == key) j++;
        if (j < n && !(j & 7)) {   // whole words of identical bytes, then byte by byte
            uint64_t pat = 0x0101010101010101ull * key, m = 0x0101010101010101ull * (S_MASK | (7 << P_SHIFT));
            while (j + 8 <= n) {
                uint64_t w;
                memcpy(&w, W.ps + j, 8);
                if ((w & m) != pat) break;
                j += 8;
            }
            while (j < n && (ps_get(j) & (S_MASK | (7 << P_SHIFT))) == key) j++;
        }
        if (j == n && st_of(b) == PLAT_WIN_FREE) j = all;   // a free run that reaches the last reserved page runs on
        *end = W.base + j * PG;
    }
    return st_of(b);
}

// ---- write tracking

void plat_win_mark_range(uint64_t addr, uint64_t n) {
    uint64_t i0, i1;
    if (!range(addr, n, &i0, &i1)) return;
    for (uint64_t i = i0; i < i1; i++) __atomic_store_n(&W.dirty[i], (uint8_t)1, __ATOMIC_RELEASE);
}

// The OS's record of writes to the committed, OS-watched pages of [i0, i1) into the dirty table (with the lock held).
static void collect_os(uint64_t i0, uint64_t i1) {
    uint64_t os_lo = UINT64_MAX;
    for (uint64_t i = i0; i < i1; i++) {
        int in = st_of(W.ps[i]) == PLAT_WIN_COMMITTED && src_of(W.ps[i]) == SRC_OSWATCH;
        if (in && os_lo == UINT64_MAX) os_lo = i;
        if (!in && os_lo != UINT64_MAX) {
            ck_os_watch_collect(W.base + os_lo * PG, (i - os_lo) * PG, W.dirty + os_lo);
            os_lo = UINT64_MAX;
        }
    }
    if (os_lo != UINT64_MAX) ck_os_watch_collect(W.base + os_lo * PG, (i1 - os_lo) * PG, W.dirty + os_lo);
}

int plat_win_watch(uint64_t addr, uint64_t n, int source) {
    uint64_t i0, i1;
    if (!range(addr, n, &i0, &i1)) return -1;
    int dflt = source == PLAT_WIN_SRC_DEFAULT;
    if (dflt) source = W.default_source;
    if (!supported(source)) return -1;
#if defined(__PROSPERO__) || defined(CK_PS5_WINDOW_HOST)
    return source;
#endif
    lock();
    int had_os = 0, all_os = 1;
    for (uint64_t i = i0; i < i1; i++) {
        int is_os = src_of(W.ps[i]) == SRC_OSWATCH;
        had_os |= is_os;
        all_os &= is_os;
    }
    uint64_t a = W.base + i0 * PG, len = (i1 - i0) * PG;
    // Arming resets the OS's record over the whole range (ResetWriteWatch, a full write-protect): what the pages
    // already watched have recorded is collected first.
    if (source == PLAT_WIN_SRC_OSWATCH && had_os && !all_os) collect_os(i0, i1);
    if (source == PLAT_WIN_SRC_OSWATCH && !all_os && !ck_os_watch(a, len, 1)) {
        if (!dflt || !supported(PLAT_WIN_SRC_PROTECT)) {
            unlock();
            return -1;
        }
        source = PLAT_WIN_SRC_PROTECT;   // the OS watch is not there (Linux before 6.7)
    }
    if (had_os && source != PLAT_WIN_SRC_OSWATCH) collect_os(i0, i1);
    uint8_t bits = (uint8_t)((source - 1) << SRC_SHIFT);
    for (uint64_t i = i0; i < i1; i++)
        __atomic_store_n(&W.ps[i], (uint8_t)((W.ps[i] & ~(3u << SRC_SHIFT)) | bits), __ATOMIC_RELAXED);
    uint64_t h0 = h_of(i0), h1 = h_of(i1 - 1) + 1;
    if (had_os && source != PLAT_WIN_SRC_OSWATCH) {
        uint64_t u0 = UINT64_MAX;
        for (uint64_t h = h0; h < h1; h++) {
            int any = 0;
            for (uint64_t g = h * W.gph, ge = g + W.gph; g < ge && !any; g++) any = src_of(W.ps[g]) == SRC_OSWATCH;
            if (!any && u0 == UINT64_MAX) u0 = h;
            if (any && u0 != UINT64_MAX) {
                ck_os_watch(haddr(u0), (h - u0) << W.hshift, 0);
                u0 = UINT64_MAX;
            }
        }
        if (u0 != UINT64_MAX) ck_os_watch(haddr(u0), (h1 - u0) << W.hshift, 0);
    }
    if (source == PLAT_WIN_SRC_PROTECT) {
        arm(h0, h1, 0);
    } else {   // armed host pages with nothing left to track: writable again
        for (uint64_t h = h0; h < h1; h++)
            if ((hs_get(h) & H_ARMED) && !protect_w(h)) hs_set(h, 0, H_ARMED);
    }
    apply(h0, h1, 0);
    unlock();
    return source;
}

#if !defined(__PROSPERO__) && !defined(CK_PS5_WINDOW_HOST)
// SWAR over 8 guest-page bytes: a 0x01 in each byte for which the test holds.
#define ONES 0x0101010101010101ull
static uint64_t committed8(uint64_t w) { return (w >> 1) & ~w & ONES; }   // state bits == 2
static uint64_t src8(uint64_t w, int s) {
    uint64_t hi = (w >> 7) & ONES, lo = (w >> 6) & ONES;
    return (s & 2 ? hi : ~hi & ONES) & (s & 1 ? lo : ~lo & ONES);
}

#endif

uint64_t plat_win_written(uint64_t addr, uint64_t n, uint64_t *pages, uint64_t max, int flags) {
    uint64_t i0, i1;
    if (!max || !n) return 0;
    if (!range(addr, n, &i0, &i1)) return UINT64_MAX;
    uint64_t t0 = plat_now_ns(), got = 0;
#if defined(__PROSPERO__) || defined(CK_PS5_WINDOW_HOST)
    typedef uint64_t MarkWord __attribute__((may_alias));
    for (uint64_t i = i0; i < i1 && got < max;) {
        if (!(i & 7) && i + 8 <= i1 &&
            !__atomic_load_n((const MarkWord *)(W.dirty + i), __ATOMIC_RELAXED)) {
            i += 8;
            continue;
        }
        uint8_t *mark = W.dirty + i;
        if (__atomic_load_n(mark, __ATOMIC_RELAXED) &&
            ((flags & PLAT_WIN_PEEK) ? __atomic_load_n(mark, __ATOMIC_ACQUIRE)
                                    : __atomic_exchange_n(mark, 0, __ATOMIC_ACQUIRE)))
            pages[got++] = W.base + i * PG;
        ++i;
    }
#else
    int peek = flags & PLAT_WIN_PEEK, any_protect = 0;
    int pinned = __atomic_load_n(&W.n_pinned, __ATOMIC_RELAXED) != 0;
    lock();
    // 1. The guest pages: an untracked committed page makes the answer "untracked"; OS-watched runs are collected into
    // the table; PROTECT pages the GPU holds count as written (they cannot be write-protected).
    uint64_t os_lo = UINT64_MAX;
    for (uint64_t i = i0; i < i1;) {
        if (!(i & 7) && i + 64 <= i1 && os_lo == UINT64_MAX) {   // 64 pages at a time while nothing is found
            uint64_t none = 0, any_os = 0, any_prot = 0, w8[8];
            memcpy(w8, W.ps + i, sizeof w8);
            for (int k = 0; k < 8; k++) {
                uint64_t c = committed8(w8[k]);
                none |= c & src8(w8[k], SRC_NONE), any_os |= c & src8(w8[k], SRC_OSWATCH);
                any_prot |= c & src8(w8[k], SRC_PROTECT);
            }
            any_protect |= any_prot != 0;
            if (!none && !any_os && !(pinned && any_prot)) {
                i += 64;
                continue;
            }
        }
        uint64_t w = 0, k = i1 - i < 8 ? i1 - i : 8;
        memcpy(&w, W.ps + i, (size_t)k);
        if (k < 8) w &= ~0ull >> (64 - 8 * k);
        uint64_t c = committed8(w);
        if (c & src8(w, SRC_NONE)) {
            unlock();
            return UINT64_MAX;
        }
        uint64_t os = c & src8(w, SRC_OSWATCH), prot = c & src8(w, SRC_PROTECT);
        any_protect |= prot != 0;
        if (!os && os_lo == UINT64_MAX && !(pinned && prot)) {   // the common case: nothing to do byte by byte
            i += k;
            continue;
        }
        for (uint64_t j = 0; j < k; j++) {   // OS-watched runs: [os_lo, i + j) when a run ends
            int in = (os >> (8 * j)) & 1;
            if (in && os_lo == UINT64_MAX) os_lo = i + j;
            if (!in && os_lo != UINT64_MAX) {
                ck_os_watch_collect(W.base + os_lo * PG, (i + j - os_lo) * PG, W.dirty + os_lo);
                os_lo = UINT64_MAX;
            }
            if (pinned && ((c & src8(w, SRC_PROTECT)) >> (8 * j) & 1) && (hs_get(h_of(i + j)) & H_PINNED) &&
                (prot_of(W.ps[i + j]) & PLAT_WIN_W))
                __atomic_store_n(&W.dirty[i + j], (uint8_t)1, __ATOMIC_RELAXED);
        }
        i += k;
    }
    if (os_lo != UINT64_MAX) ck_os_watch_collect(W.base + os_lo * PG, (i1 - os_lo) * PG, W.dirty + os_lo);
    // 2. The table: eight marks at a time, skipping clear words (the walk, not the memory, is what a scan costs).
    // MARKS and OSWATCH pages are cleared as they are taken, by exchange, so a mark set after the data it marks is never
    // lost; PROTECT pages only after their host pages are armed again (3.).
    for (uint64_t i = i0; i < i1 && got < max;) {
        if (!(i & 7) && i + 64 <= i1) {
            uint64_t w8[8];
            memcpy(w8, W.dirty + i, sizeof w8);
            if (!(w8[0] | w8[1] | w8[2] | w8[3] | w8[4] | w8[5] | w8[6] | w8[7])) {
                i += 64;
                continue;
            }
        }
        if (!(i & 7) && i + 8 <= i1) {
            uint64_t w;
            memcpy(&w, W.dirty + i, 8);
            if (!w) {
                i += 8;
                continue;
            }
        }
        if (__atomic_load_n(&W.dirty[i], __ATOMIC_RELAXED)) {
            uint8_t b = W.ps[i];
            if (st_of(b) != PLAT_WIN_COMMITTED) {   // a mark of an address outside the window, or a stale one
                if (!peek) __atomic_store_n(&W.dirty[i], (uint8_t)0, __ATOMIC_RELAXED);
            } else if (src_of(b) == SRC_PROTECT || peek) {
                pages[got++] = W.base + i * PG;
            } else if (__atomic_exchange_n(&W.dirty[i], (uint8_t)0, __ATOMIC_ACQUIRE)) {
                pages[got++] = W.base + i * PG;
            }
        }
        i++;
    }
    // 3. PROTECT: the host pages of the pages reported write-protected again, then their marks cleared: a write after
    // the protection faults and marks again (the fault waits for the lock), one before it is in the data the caller
    // reads next.
    if (any_protect && !peek && got) {
        uint64_t lo = UINT64_MAX, hi = 0;
        for (uint64_t k = 0; k < got; k++) {
            uint64_t i = gidx(pages[k]), h = h_of(i);
            if (src_of(W.ps[i]) != SRC_PROTECT) continue;
            uint8_t f = hs_get(h);
            if ((f & H_BACKED) && !(f & (H_ARMED | H_PINNED))) {
                hs_set(h, H_ARMED | H_NEW, 0);
                if (h < lo) lo = h;
                hi = h + 1;
            }
        }
        if (lo < hi) {
            apply(lo, hi, H_NEW);
            for (uint64_t h = lo; h < hi; h++)
                if (hs_get(h) & H_NEW) hs_set(h, 0, H_NEW);
        }
        for (uint64_t k = 0; k < got; k++) {
            uint64_t i = gidx(pages[k]);
            if (src_of(W.ps[i]) == SRC_PROTECT) __atomic_store_n(&W.dirty[i], (uint8_t)0, __ATOMIC_RELEASE);
        }
    }
    unlock();
#endif
    count(&W.queries, 1);
    count(&W.query_ns, (int64_t)(plat_now_ns() - t0));
    return got;
}

// ---- faults

void plat_win_access_hook(int (*fn)(const PlatWinFault *f)) { W.access_hook = fn; }
void plat_win_resume_hook(void (*fn)(uint64_t *pc)) { W.resume_hook = fn; }

// A first touch of a page committed on touch: the chunk around it backed. Lock held. 1 when the page has memory now.
static int touch_commit(uint64_t addr) {
    uint64_t lo = addr & ~(W.chunk - 1), hi = lo + W.chunk;
    if (lo < W.base) lo = W.base;
    if (hi > W.end) hi = W.end;
#if defined(__PROSPERO__) || defined(CK_PS5_WINDOW_HOST)
    if (!ps5_win_touch_tables(lo, hi)) return 0;
#endif
    uint64_t h0 = hidx(lo), h1 = hidx(hi - 1) + 1;
    arm(h0, h1, 1);
    host_commit(h0, h1);
    // Pages of the chunk that host_commit could not back stay pending; the faulting one decides
#if defined(__PROSPERO__) || defined(CK_PS5_WINDOW_HOST)
    return (hs_get(hidx(addr)) & H_BACKED) != 0;
#else
    return (hs_get(hidx(addr)) & H_BACKED) != 0 && apply(h0, h1, 0);
#endif
}

// The library's own faults: 1 when the access may run again.
static int own_fault(const CkFault *f) {
    if (!ck_win_contains(f->addr) || f->access == 8) return 0;
    uint64_t i = gidx(f->addr), h = hidx(f->addr);
    uint8_t b = ps_get(i);
    if (st_of(b) != PLAT_WIN_COMMITTED) return 0;
    int p = prot_of(b), write = f->access == 1;
    if (!(p & (write ? PLAT_WIN_W : PLAT_WIN_R))) return 0;   // the guest's protection forbids it: a real fault
    if (!(hs_get(h) & H_BACKED)) {
        lock();
        int ok;
        if (hs_get(h) & H_BACKED) {
#if defined(__PROSPERO__) || defined(CK_PS5_WINDOW_HOST)
            const uint8_t now = ps_get(i);
            ok = st_of(now) == PLAT_WIN_COMMITTED && (prot_of(now) & (write ? PLAT_WIN_W : PLAT_WIN_R)) ? 2 : 0;
#else
            ok = 1;
#endif
        } else ok = (ps_get(i) & P_PENDING) && touch_commit(f->addr);
        unlock();
        count(ok ? &W.touch_faults : &W.touch_fail, 1);
        return ok;
    }
    if (write && (hs_get(h) & H_ARMED)) {
        lock();
        int ok = 1;
        if (hs_get(h) & H_ARMED) {   // else another thread disarmed it first
            mark_protect_w(h);
            hs_set(h, 0, H_ARMED);
            ok = apply(h, h + 1, 0);
        }
        unlock();
        count(&W.protect_faults, 1);
        return ok;
    }
    // The host page allows it by now: another thread made it valid between the fault and here
    int want_now = want(h);
#if defined(__PROSPERO__) || defined(CK_PS5_WINDOW_HOST)
    return (want_now & (write ? CK_W : CK_R)) ? 2 : 0;
#else
    return (want_now & (write ? CK_W : CK_R)) != 0;
#endif
}

int ck_win_fault(CkFault *f) {
    int ok = W.state > 0 ? own_fault(f) : 0;
    if (!ok) {
        int (*hook)(const PlatWinFault *) = W.access_hook;
        if (!hook) return 0;
        PlatWinFault pf = {f->addr, f->pc, f->ret, f->access};
        count(&W.hook_calls, 1);
        if (!hook(&pf)) return 0;
        count(&W.hook_taken, 1);
    }
    void (*rh)(uint64_t *) = W.resume_hook;
    if (rh && f->resume) rh(f->resume);
#if defined(__PROSPERO__) || defined(CK_PS5_WINDOW_HOST)
    return ok ? ok : 2;
#else
    return 1;
#endif
}

void ck_win_resumed(uint64_t *pc) {
    void (*rh)(uint64_t *) = W.resume_hook;
    if (rh && pc) rh(pc);
}

// ---- the kernel, other threads, the GPU

int plat_win_kernel_access(uint64_t addr, uint64_t n, int write) {
    uint64_t i0, i1;
    if (!range(addr, n, &i0, &i1)) return 0;
    lock();
    int ok = 1, need = write ? PLAT_WIN_W : PLAT_WIN_R;
    for (uint64_t i = i0; i < i1 && ok; i++) ok = st_of(W.ps[i]) == PLAT_WIN_COMMITTED && (prot_of(W.ps[i]) & need);
    if (ok) {
        uint64_t h0 = h_of(i0), h1 = h_of(i1 - 1) + 1;
#if defined(__PROSPERO__) || defined(CK_PS5_WINDOW_HOST)
        ok = host_commit(h0, h1);
#else
        if (!write) arm(h0, h1, 1);
        ok = host_commit(h0, h1);
        if (write) {
            for (uint64_t h = h0; h < h1; h++)
                if (hs_get(h) & H_ARMED) {
                    mark_protect_w(h);   // its neighbours outside the range lose their watch too
                    hs_set(h, 0, H_ARMED);
                }
            for (uint64_t i = i0; i < i1; i++) __atomic_store_n(&W.dirty[i], (uint8_t)1, __ATOMIC_RELEASE);
        }
        if (!apply(h0, h1, 0)) ok = 0;
#endif
    }
    unlock();
    return ok;
}

int plat_win_readable(uint64_t addr, uint64_t n) {
    uint64_t i0, i1;
    if (!range(addr, n ? n : 1, &i0, &i1)) return 0;
    for (uint64_t i = i0; i < i1; i++) {
        uint8_t b = ps_get(i);
        if (st_of(b) != PLAT_WIN_COMMITTED || !(prot_of(b) & PLAT_WIN_R)) return 0;
    }
    return 1;
}

// Runs of pages with memory are copied through plat_mem_read, which never faults (a page decommitted meanwhile fails the
// read); pending ones read zero.
int plat_win_read(void *dst, uint64_t addr, size_t n) {
    if (!n) return 1;
    if (!plat_win_readable(addr, n)) return 0;
    uint8_t *out = dst;
    for (uint64_t a = addr, end = addr + n; a < end;) {
        int backed = (hs_get(hidx(a)) & H_BACKED) != 0;
        uint64_t e = (a | (PG - 1)) + 1;
        while (e < end && ((hs_get(hidx(e)) & H_BACKED) != 0) == backed) e += PG;
        if (e > end) e = end;
        if (!backed) memset(out, 0, (size_t)(e - a));
#ifdef __PROSPERO__
        else if (!ps5_read_backed(a, out, (size_t)(e - a))) return 0;
#else
        else if (!plat_mem_read(a, out, (size_t)(e - a))) return 0;
#endif
        out += e - a;
        a = e;
    }
    return 1;
}

#if defined(__PROSPERO__) || defined(CK_PS5_WINDOW_HOST)
static const char *import_check(uint64_t addr, uint64_t n, uint64_t payload, uint64_t bytes) {
    uint64_t first, end;
    if ((addr | n) & (W.hpg - 1) || !range(addr, n, &first, &end)) return "invalid-host-span";
    if (payload < addr || payload - addr >= n || !bytes || bytes > n - (payload - addr))
        return "invalid-payload";
    const uint64_t lo = gidx(payload), hi = gidx(payload + bytes - 1) + 1;
    if (h_of(lo) != h_of(first) || h_of(hi - 1) != h_of(end - 1))
        return "padding-has-unused-host-pages";
    for (uint64_t i = first; i < end; i++) {
        const uint8_t page = W.ps[i];
        if (i >= lo && i < hi) {
            if (st_of(page) != PLAT_WIN_COMMITTED || (prot_of(page) & PLAT_WIN_RW) != PLAT_WIN_RW)
                return "payload-not-committed-rw";
        }
    }
    return NULL;
}

const char *plat_win_import_hold(uint64_t addr, uint64_t n, uint64_t payload, uint64_t bytes, int probe) {
    lock();
    const char *why = import_check(addr, n, payload, bytes);
    if (!why && !probe) {
        const uint64_t h0 = hidx(addr), h1 = hidx(addr + n - 1) + 1;
        ImportPayload *record = malloc(sizeof *record);
        if (!record) why = "payload-reference-allocation-failed";
        else if (!host_commit(h0, h1)) why = "direct-backing-failed";
        else if (!ck_os_pin(addr, n)) why = "backing-reference-failed";
        else {
            *record = (ImportPayload){gidx(payload), gidx(payload + bytes - 1) + 1, imports};
            imports = record;
            for (uint64_t h = h0; h < h1; h++) hs_set(h, H_PINNED, 0);
        }
        if (why) free(record);
    }
    unlock();
    return why;
}

void plat_win_import_release(uint64_t addr, uint64_t n, uint64_t payload, uint64_t bytes) {
    lock();
    const uint64_t first = gidx(payload), end = gidx(payload + bytes - 1) + 1;
    ImportPayload **at = &imports;
    while (*at && ((*at)->first != first || (*at)->end != end)) at = &(*at)->next;
    if (!*at) abort();
    ImportPayload *record = *at;
    *at = record->next;
    free(record);
    ck_os_unpin(addr, n);
    for (uint64_t h = hidx(addr), end = hidx(addr + n - 1) + 1; h < end; h++)
        if (!ck_os_pinned(haddr(h))) hs_set(h, 0, H_PINNED);
    unlock();
}

#else
static int pin_pages_ok(uint64_t i0, uint64_t i1) {
    for (uint64_t i = i0; i < i1; i++)
        if (st_of(W.ps[i]) != PLAT_WIN_COMMITTED) return 0;
    return 1;
}

int plat_win_gpu_pin(uint64_t addr, uint64_t n) {
    uint64_t i0, i1;
    if (!range(addr, n, &i0, &i1)) return 0;
    lock();
    int ok = pin_pages_ok(i0, i1);
    if (ok) {
        uint64_t g = W.os.pin_grain, a0 = (W.base + i0 * PG) & ~(g - 1), a1 = ((W.base + i1 * PG) + g - 1) & ~(g - 1);
        if (a0 < W.base) a0 = W.base;
        if (a1 > W.end) a1 = W.end;
        uint64_t h0 = hidx(a0), h1 = hidx(a1 - 1) + 1;
        ok = host_commit(h0, h1);
        if (ok) {
            for (uint64_t h = h0; h < h1; h++) {
                if (hs_get(h) & H_ARMED) mark_protect_w(h);
                hs_set(h, 0, H_ARMED);
            }
            ok = apply(h0, h1, 0) && ck_os_pin(a0, a1 - a0);
            if (ok) {
                for (uint64_t h = h0; h < h1; h++) hs_set(h, H_PINNED, H_ARMED);
            } else {
                arm(h0, h1, 0);
                apply(h0, h1, 0);
            }
        }
    }
    unlock();
    return ok;
}

#endif

int plat_win_gpu_pinned_any(uint64_t addr, uint64_t n) {
    uint64_t i0, i1;
    if (!range(addr, n, &i0, &i1)) return 0;
    for (uint64_t h = h_of(i0), h1 = h_of(i1 - 1) + 1; h < h1; h++)
        if (hs_get(h) & H_PINNED) return 1;
    return 0;
}

// ---- statistics

void plat_win_stats(PlatWinStats *s) {
    memset(s, 0, sizeof *s);
    if (W.state <= 0) return;
    s->reserved = W.n_reserved * PG, s->committed = W.n_committed * PG;
    s->backed = W.n_backed * W.hpg, s->pinned = W.n_pinned * W.hpg;
    s->touch_faults = W.touch_faults, s->touch_fail = W.touch_fail, s->protect_faults = W.protect_faults;
    s->hook_calls = W.hook_calls, s->hook_taken = W.hook_taken;
    s->queries = W.queries, s->query_ns = W.query_ns;
}

uint64_t plat_win_resident(uint64_t addr, uint64_t n) { return n ? ck_os_resident(addr, n) : 0; }

int plat_win_memfd(void) { return W.state > 0 ? ck_os_memfd() : -1; }
