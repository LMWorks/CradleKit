// SPDX-License-Identifier: GPL-3.0-or-later
// New for CradleKit.
// The guest window (plat_win_*) on the default layout (span [512 GiB, 1 TiB), usable to the limit 1008 GiB, the dirty
// table the image's 128 MiB array): init and the layout, page states across host-page boundaries,
// decommit reading zero, real protection reaching the access hook, commit on first touch with two chunk sizes, the
// MARKS and PROTECT sources and their query, the dirty table's cost, the fault order up to the crash hook, GPU pins, and
// the old plat_mem_* interface working in the same process. OS-independent: where the backend's primitives are not
// implemented yet, plat_win_init says so and the test reports "skipped". CRADLEKIT_TEST_WIN_CHILD=init runs only
// plat_win_init and prints the layout (exit 0) or the reason (exit 3): run it in many fresh processes to check that the
// window and the table's fixed range are always free.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "platform.h"
#include "t.h"

#define KB 1024ull
#define MB (1024 * KB)
#define GB (1024 * MB)
#define PG 4096ull

static uint64_t B, HP;
static volatile uint8_t *at(uint64_t a) { return (volatile uint8_t *)(uintptr_t)a; }

// ---- the access hook: counts the faults that reach it inside the window; mode 1 makes the page writable and lets the
// access run again, mode 0 declines
static volatile int hook_mode, hook_calls;
static PlatWinFault hook_last;
static int hook(const PlatWinFault *f) {
    if (f->addr < B || f->addr >= plat_win_limit()) return 0;
    hook_calls++;
    hook_last = *f;
    return hook_mode == 1 && plat_win_protect(f->addr & ~(PG - 1), PG, PLAT_WIN_RW);
}
static volatile int resumes;
static void resume(uint64_t *pc) {
    (void)pc;
    resumes++;
}

static int state(uint64_t a, int *prot, uint64_t *end) { return plat_win_state(a, prot, end); }

static uint64_t written(uint64_t a, uint64_t n, uint64_t *pages, uint64_t max) {
    return plat_win_written(a, n, pages, max, 0);
}

static PlatWinStats stats(void) {
    PlatWinStats s;
    plat_win_stats(&s);
    return s;
}

static void init(void) {
    const char *why = NULL;
    T_CHECK(plat_win_init(&why));
    T_CHECK(plat_win_init(&why));   // twice: still up, nothing new reserved
    B = plat_win_base(), HP = plat_win_host_page();
    T_EQ_U64(B, PLAT_WIN_DEFAULT_BASE);
    T_EQ_U64(plat_win_span(), PLAT_WIN_DEFAULT_SPAN);
    T_EQ_U64(plat_win_limit(), PLAT_WIN_DEFAULT_LIMIT);
    T_EQ_U64(plat_win_limit(), 0xFC00000000ull);   // the same on every OS: what a PS5 title is granted
    T_CHECK(HP == 4096 || HP == 16384);
    // The table: the image's zero-fill array (src/window_table.c), 128 MiB for the default span, outside the window
    T_EQ_U64(plat_win_dirty_table_bytes, PLAT_WIN_DIRTY_BYTES(plat_win_span()));
    T_EQ_U64(plat_win_dirty_table_bytes, 128 * MB);
    T_EQ_U64(plat_win_dirty_mask, (plat_win_span() >> 12) - 1);
    uint64_t t = (uint64_t)(uintptr_t)plat_win_dirty_table;
    T_CHECK(t + plat_win_dirty_table_bytes <= B || t >= plat_win_limit());
    T_EQ_U64(t % 4096, 0);
    int prot = -1;
    uint64_t end = 0;
    T_EQ_U64(state(B, &prot, &end), PLAT_WIN_FREE);
    T_EQ_U64(end, plat_win_limit());   // all free, up to the limit
    T_EQ_U64(state(B - PG, &prot, &end), PLAT_WIN_FREE);   // outside
    T_CHECK(!plat_win_reserve(B - PG, 2 * PG));             // not inside the window
    T_CHECK(!plat_win_reserve(plat_win_limit() - PG, 2 * PG));   // past the limit
    T_CHECK(!plat_win_reserve(plat_win_limit(), PG));
    T_CHECK(!plat_win_reserve(B + plat_win_span() - PG, PG));   // in the span but above the limit
    // The last usable page is the window's
    uint64_t last = plat_win_limit() - PG;
    T_CHECK(plat_win_reserve(last, PG) && plat_win_commit(last, PG, PLAT_WIN_RW, PLAT_WIN_EAGER));
    at(last)[PG - 1] = 7;
    T_EQ_U64(at(last)[PG - 1], 7);
    T_CHECK(plat_win_release(last, PG));
    // A mark above the limit (lifted code does not check) still lands in the table, at its page's index
    uint64_t gap = plat_win_limit() + 5 * PG;
    plat_win_mark(gap, 1);
    T_EQ_U64(plat_win_dirty_table[(gap - B) >> 12], 1);
    plat_win_dirty_table[(gap - B) >> 12] = 0;
    // The whole usable window is the guest's: its first and last pages are reservable (nothing of the table is in it)
    T_CHECK(plat_win_reserve(B, PG) && plat_win_release(B, PG));
}

// Reserve, commit, protect, state across host-page boundaries
static void states(void) {
    uint64_t r = B + 1 * GB, end = 0;
    int prot = 0;
    T_CHECK(!plat_win_commit(r, PG, PLAT_WIN_RW, 0));   // free: not committable
    T_CHECK(plat_win_reserve(r, 16 * MB));
    T_CHECK(!plat_win_reserve(r + MB, PG));             // taken
    T_EQ_U64(state(r, &prot, &end), PLAT_WIN_RESERVED);
    T_EQ_U64(end, r + 16 * MB);
    uint64_t h = r + 16 * HP;   // two guest pages straddling the end of a host page
    T_CHECK(plat_win_commit(h + HP - PG, 2 * PG, PLAT_WIN_RW, 0));
    T_EQ_U64(state(h + HP - 2 * PG, &prot, &end), PLAT_WIN_RESERVED);   // the page before them (4 KiB hosts: h - PG)
    T_EQ_U64(end, h + HP - PG);
    T_EQ_U64(state(h + HP - PG, &prot, &end), PLAT_WIN_COMMITTED);
    T_EQ_U64(prot, PLAT_WIN_RW);
    T_EQ_U64(end, h + HP + PG);
    T_EQ_U64(state(h + HP + PG, &prot, &end), PLAT_WIN_RESERVED);
    at(h + HP - 1)[0] = 1, at(h + HP)[0] = 2;   // both host pages writable
    T_CHECK(plat_win_readable(h + HP - PG, 2 * PG));
    T_CHECK(!plat_win_readable(h + HP - 2 * PG, 2 * PG));   // a reserved page
    T_CHECK(plat_win_protect(h + HP, PG, PLAT_WIN_R));
    T_EQ_U64(state(h + HP, &prot, &end), PLAT_WIN_COMMITTED);
    T_EQ_U64(prot, PLAT_WIN_R);
    T_EQ_U64(end, h + HP + PG);
    T_CHECK(!plat_win_protect(h + HP - 2 * PG, 2 * HP, PLAT_WIN_R));   // a reserved page in the range: refused, nothing changed
    T_EQ_U64(state(h + HP - PG, &prot, &end), PLAT_WIN_COMMITTED);
    T_EQ_U64(prot, PLAT_WIN_RW);
    uint8_t b = 0;
    T_CHECK(plat_win_read(&b, h + HP, 1) && b == 2);
    // The documented limit on 16 KiB hosts: a read-only guest page that shares its host page with a writable one takes
    // a write without a fault (the state still says read-only).
    uint64_t s = h + 4 * HP;
    T_CHECK(plat_win_commit(s, HP, PLAT_WIN_RW, 0));
    T_CHECK(plat_win_protect(s, PG, PLAT_WIN_R));
    if (HP > PG) {
        int before = hook_calls;
        at(s)[0] = 7;
        T_EQ_U64(hook_calls, before);
        T_EQ_U64(at(s)[0], 7);
    }
    T_CHECK(plat_win_release(r, 16 * MB));
    T_EQ_U64(state(r, &prot, &end), PLAT_WIN_FREE);
    T_CHECK(!plat_win_decommit(r, PG));   // free
}

// Decommit: whole host pages given back, guest pages of a kept host page zeroed in place; all read zero committed again
static void decommit_zero(void) {
    uint64_t d = B + 1 * GB + 64 * MB;
    T_CHECK(plat_win_reserve(d, 8 * HP));
    T_CHECK(plat_win_commit(d, 8 * HP, PLAT_WIN_RW, PLAT_WIN_EAGER));
    memset((void *)(uintptr_t)d, 0xab, (size_t)(8 * HP));
    PlatWinStats s0 = stats();
    T_CHECK(plat_win_decommit(d + PG, PG));            // inside host page 0 (alone on a 4 KiB host)
    T_CHECK(plat_win_decommit(d + 4 * HP, HP));        // host page 4, whole (not the guest page d + 2 * PG)
    PlatWinStats s1 = stats();
    T_EQ_U64(s0.backed - s1.backed, HP > PG ? HP : 2 * HP);
    T_EQ_U64(s0.committed - s1.committed, PG + HP);
    int prot;
    T_EQ_U64(state(d + PG, &prot, NULL), PLAT_WIN_RESERVED);
    T_EQ_U64(at(d)[0], 0xab);
    T_EQ_U64(at(d + 2 * PG)[0], 0xab);   // the next guest page keeps its data
    T_EQ_U64(at(d + 3 * HP)[0], 0xab);
    T_CHECK(plat_win_commit(d + PG, PG, PLAT_WIN_RW, 0));
    T_CHECK(plat_win_commit(d + 4 * HP, HP, PLAT_WIN_RW, 0));
    int zero = 1;
    for (uint64_t i = 0; i < PG; i++) zero &= at(d + PG + i)[0] == 0;
    for (uint64_t i = 0; i < HP; i++) zero &= at(d + 4 * HP + i)[0] == 0;
    T_CHECK(zero);
    T_EQ_U64(at(d + PG - 1)[0], 0xab);
    T_EQ_U64(at(d + 2 * PG)[0], 0xab);
    T_CHECK(plat_win_release(d, 8 * HP));
}

// A write to a read-only page (alone on its host page) reaches the access hook with the right address and is_write;
// a read of an inaccessible page too, as a read
static void real_protection(void) {
    uint64_t p = B + 1 * GB + 128 * MB;
    T_CHECK(plat_win_reserve(p, 4 * HP));
    T_CHECK(plat_win_commit(p, 4 * HP, PLAT_WIN_RW, 0));
    T_CHECK(plat_win_protect(p, HP, PLAT_WIN_R));
    T_CHECK(plat_win_protect(p + HP, HP, 0));
    hook_mode = 1;
    int before = hook_calls;
    at(p + 8)[0] = 5;
    T_EQ_U64(hook_calls, before + 1);
    T_EQ_U64(hook_last.addr, p + 8);
    T_EQ_U64(hook_last.access, 1);
    T_CHECK(hook_last.pc != 0);
    T_EQ_U64(at(p + 8)[0], 5);
    int prot;
    T_EQ_U64(state(p, &prot, NULL), PLAT_WIN_COMMITTED);
    T_EQ_U64(prot, PLAT_WIN_RW);   // the hook made the page writable
    uint8_t v = at(p + HP + 100)[0];
    T_EQ_U64(v, 0);
    T_EQ_U64(hook_calls, before + 2);
    T_EQ_U64(hook_last.addr, p + HP + 100);
    T_EQ_U64(hook_last.access, 0);
    hook_mode = 0;
    T_CHECK(plat_win_release(p, 4 * HP));
}

// Commit on first touch: nothing backed at the commit, the chunk around the first access backed by one fault, which
// never reaches the access hook; the resume hook sees it.
static void touch(uint64_t chunk, uint64_t at_off) {
    uint64_t t = B + 2 * GB + chunk * 64;
    plat_win_commit_policy(0, chunk);
    T_CHECK(plat_win_reserve(t, 8 * MB));
    PlatWinStats s0 = stats();
    T_CHECK(plat_win_commit(t, 8 * MB, PLAT_WIN_RW, PLAT_WIN_ON_TOUCH));
    PlatWinStats s1 = stats();
    T_EQ_U64(s1.backed, s0.backed);
    T_EQ_U64(s1.committed - s0.committed, 8 * MB);
    uint8_t z = 1;
    T_CHECK(plat_win_read(&z, t + at_off, 1) && z == 0);   // reads zero, takes no fault
    T_EQ_U64(stats().touch_faults, s1.touch_faults);
    int hooks = hook_calls, res = resumes;
    at(t + at_off)[0] = 9;
    PlatWinStats s2 = stats();
    T_EQ_U64(s2.touch_faults, s1.touch_faults + 1);
    T_EQ_U64(s2.backed - s1.backed, chunk);
    T_EQ_U64(hook_calls, hooks);
    T_EQ_U64(resumes, res + 1);
    uint64_t c0 = (t + at_off) & ~(chunk - 1);
    at(c0)[0] = 1, at(c0 + chunk - 1)[0] = 1;   // the rest of the chunk: no fault
    T_EQ_U64(stats().touch_faults, s2.touch_faults);
    at(c0 + chunk)[0] = 1;                       // the next chunk: one
    T_EQ_U64(stats().touch_faults, s2.touch_faults + 1);
    T_EQ_U64(at(t + at_off)[0], 9);
    // The kernel's access backs pending pages at once
    T_CHECK(plat_win_kernel_access(t + 6 * MB, 3 * PG, 1));
    T_EQ_U64(stats().touch_faults, s2.touch_faults + 1);
    T_CHECK(plat_win_release(t, 8 * MB));
    T_EQ_U64(stats().backed, s0.backed);
}

static int same(const uint64_t *got, uint64_t n, const uint64_t *want, uint64_t m) {
    if (n != m) {
        fprintf(stderr, "  got %llu pages, want %llu\n", (unsigned long long)n, (unsigned long long)m);
        return 0;
    }
    for (uint64_t i = 0; i < n; i++)
        if (got[i] != want[i]) {
            fprintf(stderr, "  page %llu: %#llx, want %#llx\n", (unsigned long long)i, (unsigned long long)got[i],
                    (unsigned long long)want[i]);
            return 0;
        }
    return 1;
}

static uint64_t pages[4096];

static void marks(void) {
    uint64_t m = B + 3 * GB;
    T_CHECK(plat_win_reserve(m, 4 * MB));
    T_CHECK(plat_win_commit(m, 4 * MB, PLAT_WIN_RW, 0));
    T_EQ_U64(written(m, 4 * MB, pages, 4096), UINT64_MAX);   // committed and not tracked
    T_EQ_U64(plat_win_watch(m, 4 * MB, PLAT_WIN_SRC_MARKS), PLAT_WIN_SRC_MARKS);
    T_EQ_U64(written(m, 4 * MB, pages, 4096), 0);
    at(m + 5 * PG)[0] = 1;   // a store without a mark is not seen
    plat_win_mark(m + 5, 1);
    plat_win_mark(m + 3 * PG - 2, 4);   // crosses into the next page
    plat_win_mark(m + MB, 8);
    uint64_t want[] = {m, m + 2 * PG, m + 3 * PG, m + MB};
    T_CHECK(same(pages, written(m, 4 * MB, pages, 4096), want, 4));
    T_EQ_U64(written(m, 4 * MB, pages, 4096), 0);   // cleared
    plat_win_mark(m + PG, 1);
    T_EQ_U64(plat_win_written(m, 4 * MB, pages, 4096, PLAT_WIN_PEEK), 1);
    T_EQ_U64(written(m, 4 * MB, pages, 4096), 1);
    T_EQ_U64(pages[0], m + PG);
    plat_win_mark(m, 1), plat_win_mark(m + 7 * PG, 1), plat_win_mark(m + 9 * PG, 1);
    T_EQ_U64(written(m, 4 * MB, pages, 2), 2);   // max: the rest stays marked
    T_EQ_U64(written(m, 4 * MB, pages, 4096), 1);
    T_EQ_U64(pages[0], m + 9 * PG);
    plat_win_mark_range(m + 2 * MB + 100, 2 * PG);
    T_EQ_U64(written(m, 4 * MB, pages, 4096), 3);
    T_CHECK(plat_win_release(m, 4 * MB));
}

#if !defined(__PROSPERO__)   // the PS5 window has no PROTECT source; its pins are imports (t_ps5_window.c)
// The pages a PROTECT fault at a marks written: every writable guest page of its host page
static uint64_t host_pages_of(uint64_t a, uint64_t *out) {
    uint64_t h = a & ~(HP - 1), n = 0;
    for (uint64_t g = h; g < h + HP; g += PG) out[n++] = g;
    return n;
}

static void protect_source(void) {
    uint64_t p = B + 4 * GB;
    T_CHECK(plat_win_reserve(p, 4 * MB));
    T_CHECK(plat_win_commit(p, 4 * MB, PLAT_WIN_RW, 0));
    T_EQ_U64(plat_win_watch(p, 4 * MB, PLAT_WIN_SRC_PROTECT), PLAT_WIN_SRC_PROTECT);
    T_EQ_U64(written(p, 4 * MB, pages, 4096), 0);
    PlatWinStats s0 = stats();
    int hooks = hook_calls;
    at(p + PG + 3)[0] = 1;
    at(p + 5 * HP + 9)[0] = 1;
    at(p + 5 * HP + 10)[0] = 1;   // the same host page: no second fault
    T_EQ_U64(stats().protect_faults - s0.protect_faults, 2);
    T_EQ_U64(hook_calls, hooks);
    uint64_t want[16], n = host_pages_of(p + PG, want);
    n += host_pages_of(p + 5 * HP, want + n);
    T_CHECK(same(pages, written(p, 4 * MB, pages, 4096), want, n));
    T_EQ_U64(written(p, 4 * MB, pages, 4096), 0);
    at(p + PG)[0] = 2;   // armed again by the query
    T_EQ_U64(stats().protect_faults - s0.protect_faults, 3);
    n = host_pages_of(p + PG, want);
    T_CHECK(same(pages, written(p, 4 * MB, pages, 4096), want, n));
    // A kernel write: its pages, and its host page's writable pages, written
    T_CHECK(plat_win_kernel_access(p + 10 * HP, PG, 1));
    at(p + 10 * HP + HP - 1)[0] = 3;   // disarmed: no fault
    T_EQ_U64(stats().protect_faults - s0.protect_faults, 3);
    n = host_pages_of(p + 10 * HP, want);
    T_CHECK(same(pages, written(p, 4 * MB, pages, 4096), want, n));
    // Read-only pages take no write; the watch on them is the guest's protection
    T_CHECK(plat_win_protect(p + 20 * HP, HP, PLAT_WIN_R));
    hook_mode = 0;
    T_EQ_U64(at(p + 20 * HP)[0], 0);
    T_EQ_U64(written(p, 4 * MB, pages, 4096), 0);
    // A newly committed page in a backed, disarmed host page is tracked too
    T_CHECK(plat_win_decommit(p + 30 * HP + PG, PG));
    at(p + 30 * HP)[0] = 1;   // disarms the host page
    T_CHECK(plat_win_commit(p + 30 * HP + PG, PG, PLAT_WIN_RW, 0));
    written(p, 4 * MB, pages, 4096);
    at(p + 30 * HP + PG)[0] = 1;
    n = host_pages_of(p + 30 * HP + PG, want);   // its host page (on a 4 KiB host, that page alone)
    T_CHECK(same(pages, written(p, 4 * MB, pages, 4096), want, n));
    // Switched to MARKS: no more faults, marks only
    T_EQ_U64(plat_win_watch(p, 4 * MB, PLAT_WIN_SRC_MARKS), PLAT_WIN_SRC_MARKS);
    uint64_t f = stats().protect_faults;
    at(p + 40 * HP)[0] = 1;
    T_EQ_U64(stats().protect_faults, f);
    T_EQ_U64(written(p, 4 * MB, pages, 4096), 0);
    // GPU pins: never protected, so a pinned PROTECT page counts written at every query; decommit zeroes in place
    T_EQ_U64(plat_win_watch(p, 4 * MB, PLAT_WIN_SRC_PROTECT), PLAT_WIN_SRC_PROTECT);
    written(p, 4 * MB, pages, 4096);
    T_CHECK(!plat_win_gpu_pinned_any(p, 4 * MB));
    T_CHECK(plat_win_gpu_pin(p + MB, HP));
    T_CHECK(plat_win_gpu_pinned_any(p, 4 * MB));
    uint64_t pf = stats().protect_faults;
    at(p + MB)[0] = 0x55;
    T_EQ_U64(stats().protect_faults, pf);
    n = host_pages_of(p + MB, want);
    T_CHECK(same(pages, written(p, 4 * MB, pages, 4096), want, n));
    T_CHECK(same(pages, written(p, 4 * MB, pages, 4096), want, n));
    uint64_t backed = stats().backed;
    T_CHECK(plat_win_decommit(p + MB, HP));
    T_EQ_U64(stats().backed, backed);   // kept
    T_CHECK(plat_win_commit(p + MB, HP, PLAT_WIN_RW, 0));
    T_EQ_U64(at(p + MB)[0], 0);
    T_CHECK(plat_win_release(p, 4 * MB));
}
#endif

// Writers racing the query: every page a thread wrote (and marked) shows up in some query, with the value it wrote
// visible once reported. Four threads each write their quarter of a range page by page, several passes; the main thread
// queries meanwhile and once after they are done.
#define RACE_PAGES 2048
static uint64_t race_base;
static volatile int race_src;
static uint8_t race_seen[RACE_PAGES];
static void race_writer(void *arg) {
    uint64_t q = (uint64_t)(uintptr_t)arg;
    for (int pass = 1; pass <= 3; pass++)
        for (uint64_t i = q * RACE_PAGES / 4; i < (q + 1) * RACE_PAGES / 4; i++) {
            uint64_t a = race_base + i * PG + (uint64_t)pass * 8;
            at(a)[0] = (uint8_t)pass;
            if (race_src == PLAT_WIN_SRC_MARKS) plat_win_mark(a, 1);
        }
}
static void race(int src) {
    race_base = B + 6 * GB + (uint64_t)src * 64 * MB, race_src = src;
    uint64_t n = RACE_PAGES * PG;
    T_CHECK(plat_win_reserve(race_base, n));
    T_CHECK(plat_win_commit(race_base, n, PLAT_WIN_RW, 0));
    T_EQ_U64(plat_win_watch(race_base, n, src), src);
    memset(race_seen, 0, sizeof race_seen);
    PlatThread *t[4];
    for (int k = 0; k < 4; k++) t[k] = plat_thread_new(race_writer, (void *)(uintptr_t)k, "race");
    static uint64_t got[RACE_PAGES];
    for (int r = 0; r < 200; r++) {
        uint64_t k = written(race_base, n, got, RACE_PAGES);
        for (uint64_t j = 0; j < k && k != UINT64_MAX; j++) race_seen[(got[j] - race_base) / PG] = 1;
    }
    for (int k = 0; k < 4; k++) plat_thread_join(t[k]);
    uint64_t k = written(race_base, n, got, RACE_PAGES);
    for (uint64_t j = 0; j < k && k != UINT64_MAX; j++) race_seen[(got[j] - race_base) / PG] = 1;
    int all = 1, last = 1;
    for (uint64_t i = 0; i < RACE_PAGES; i++) all &= race_seen[i], last &= at(race_base + i * PG + 24)[0] == 3;
    T_CHECK(all);
    T_CHECK(last);
    // Nothing written since: nothing reported
    T_EQ_U64(written(race_base, n, got, RACE_PAGES), 0);
    T_CHECK(plat_win_release(race_base, n));
}

// The dirty table costs nothing where nothing marked it (nor queried it)
static void table_cost(void) {
    uint64_t u = B + 300 * GB, slice = (uint64_t)(uintptr_t)plat_win_dirty_table + ((u - B) >> 12);
    uint64_t r = plat_win_resident(slice, 16 * KB);
    if (r == UINT64_MAX) {
        printf("t_window: residency unknown on this OS, table cost not checked\n");
        return;
    }
    T_EQ_U64(r, 0);
    uint64_t all = plat_win_resident((uint64_t)(uintptr_t)plat_win_dirty_table, plat_win_span() >> 12);
    T_CHECK(all < 2 * MB);   // 128 MiB of table, a few host pages touched by the tests above
    plat_win_mark(u, 1);
    T_EQ_U64(plat_win_resident(slice, 16 * KB), HP < 16 * KB ? HP : 16 * KB);
}

// The old interface in the same process: a watched reservation outside the window, its write watch, its fault path
static void old_api(void) {
    uint64_t a = 0;
    if (!plat_mem_reserve_in(448 * GB, 512 * GB - 256 * MB, 16 * MB, 16 * KB, 1, &a)) {
        T_CHECK(!"plat_mem_reserve_in outside the window");
        return;
    }
    T_CHECK(a < B);
    T_CHECK(plat_mem_commit(a, 1 * MB));
    uint64_t w[64];
    T_EQ_U64(plat_mem_written(a, MB, w, 64, 1), 0);
    int hooks = hook_calls;
    at(a + 3 * PG)[0] = 1;
    T_EQ_U64(hook_calls, hooks);
    uint64_t n = plat_mem_written(a, MB, w, 64, 1);
    T_CHECK(n != UINT64_MAX && n >= 1);   // the old watch: its own granularity (host page on macOS)
    T_CHECK(plat_mem_decommit(a, MB));
}

// The crash path, in a child: an access to a reserved page goes to the access hook, which declines, then to the crash
// hook. Output: "hook <addr> <access>" then "crash <addr> <access>".
static void child_crash_hook(const PlatCrash *c) {
    fprintf(stderr, "crash %#llx %d %s\n", (unsigned long long)c->addr, c->access, c->what);
    fflush(stderr);
    exit(42);
}
static int child_hook(const PlatWinFault *f) {
    fprintf(stderr, "hook %#llx %d\n", (unsigned long long)f->addr, f->access);
    fflush(stderr);
    return 0;
}
static int child(const char *mode) {
    const char *why = NULL;
    if (!strcmp(mode, "init")) {   // the layout in a fresh process
        if (!plat_win_init(&why)) {
            printf("refused: %s\n", why ? why : "?");
            return 3;
        }
        printf("ok window %#llx-%#llx table %#llx\n", (unsigned long long)plat_win_base(),
               (unsigned long long)plat_win_limit(), (unsigned long long)(uintptr_t)plat_win_dirty_table);
        return 0;
    }
    if (!plat_win_init(&why)) return 3;
    uint64_t r = plat_win_base() + 5 * GB;
    if (!plat_win_reserve(r, MB)) return 4;
    plat_win_access_hook(child_hook);
    plat_crash_hook(child_crash_hook);
    at(r + 0x123)[0] = 1;
    return 5;   // not reached
}

static void crash(void) {
    char out[2048];
    int code = plat_run_self("CRADLEKIT_TEST_WIN_CHILD", "crash", out, sizeof out, 20000);
    T_EQ_U64(code, 42);
    char want_hook[64], want_crash[64];
    snprintf(want_hook, sizeof want_hook, "hook %#llx 1", (unsigned long long)(B + 5 * GB + 0x123));
    snprintf(want_crash, sizeof want_crash, "crash %#llx 1 ", (unsigned long long)(B + 5 * GB + 0x123));
    const char *h = strstr(out, want_hook), *c = strstr(out, want_crash);
    T_CHECK(h && c && h < c);
    if (!(h && c && h < c)) fprintf(stderr, "child said:\n%s\n", out);
}

int main(void) {
    char v[16];
    if (plat_getenv("CRADLEKIT_TEST_WIN_CHILD", v, sizeof v)) return child(v);
    const char *why = NULL;
    if (!plat_win_init(&why)) {
        if (why && strstr(why, "not implemented")) {
            printf("t_window: skipped (%s)\n", why);
            return 0;
        }
        fprintf(stderr, "t_window: plat_win_init: %s\n", why ? why : "?");
        T_CHECK(!"plat_win_init");
        return T_DONE();
    }
    plat_win_access_hook(hook);
    plat_win_resume_hook(resume);
    init();
    states();
    decommit_zero();
    real_protection();
    touch(64 * KB, 1 * MB + 5);
    touch(1 * MB, 3 * MB + 4 * PG + 7);
    marks();
    race(PLAT_WIN_SRC_MARKS);
#if !defined(__PROSPERO__)
    protect_source();
    race(PLAT_WIN_SRC_PROTECT);
#endif
    table_cost();
    old_api();
    crash();
    return T_DONE();
}
