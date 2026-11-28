// SPDX-License-Identifier: GPL-3.0-or-later
// The Linux backend's virtual memory without a game: a reservation at a fixed address in the guest window
// [512 GiB, 1 TiB), commit, protect, decommit, plat_mem_state, the userfaultfd write watch (exactly the pages written),
// plat_mem_populated, poke/peek through the protection, and the fault handler's hooks: the fault hook for an access
// to reserved-but-uncommitted memory, the watch hook, the access hook of sealed pages, and the crash hook (in a child
// started with plat_run_self, since the crash hook must end the process).
#ifdef __linux__
#define _GNU_SOURCE
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#include "platform.h"
#include "t.h"

#define PGSZ 4096ull
#define WIN_LO (512ull << 30)   // the guest window the project uses: [512 GiB, 1 TiB)
#define WIN_HI (1024ull << 30)
#define R (WIN_LO + (5ull << 30))   // 517 GiB: the main reservation
#define RN (16ull << 20)

static const char *leaf(const char *p) {
    const char *s = strrchr(p, '/');
    return s ? s + 1 : p;
}

static int state_of(uint64_t a, uint64_t lim, uint64_t *end) { return plat_mem_state(a, lim, end); }

// ---- the fault hook: commits a reserved page of R that an access touched, as a lazy guest heap would
static volatile int hook_calls, hook_write;
static volatile uint64_t hook_addr, hook_pc;

static int fault_hook(uint64_t a) {
    if (a < R || a >= R + RN) return 0;
    uint64_t pg = a & ~(PGSZ - 1), end;
    if (plat_mem_state(pg, pg + PGSZ, &end) != PLAT_MEM_RESERVED) return 0;
    hook_calls++;
    hook_addr = a, hook_write = plat_fault_write, hook_pc = plat_fault_pc;
    return plat_mem_commit(pg, PGSZ);
}

static volatile uint64_t watch_page;
static volatile int watch_calls;
static volatile uint64_t watch_rip;

static int watch_hook(uint64_t a, uint64_t rip) {
    if ((a & ~(PGSZ - 1)) != watch_page) return 0;
    watch_calls++;
    watch_rip = rip;
    return plat_mem_protect(watch_page, PGSZ, PLAT_PROT_RW);
}

static volatile uint64_t sealed_page;
static volatile int access_calls;

static int access_hook(uint64_t a) {
    if ((a & ~(PGSZ - 1)) != sealed_page) return 0;
    access_calls++;
    return plat_mem_seal(sealed_page, PGSZ, 0);
}

static void reserve_and_state(void) {
    T_CHECK(plat_mem_reserve(R, RN, 1));
    T_CHECK(!plat_mem_reserve(R, RN, 1));               // taken
    T_CHECK(!plat_mem_reserve(R + RN - PGSZ, 2 * PGSZ, 0));   // overlaps its end
    uint64_t end = 0;
    T_EQ_U64(state_of(R, R + RN, &end), (uint64_t)PLAT_MEM_RESERVED);
    T_EQ_U64(end, R + RN);
    T_EQ_U64(state_of(R - PGSZ, R, &end), (uint64_t)PLAT_MEM_FREE);
    T_EQ_U64(state_of(R + RN, R + RN + PGSZ, &end), (uint64_t)PLAT_MEM_FREE);

    // reserve_in finds the lowest free aligned range inside the window, past the one taken
    uint64_t at = 0;
    T_CHECK(plat_mem_reserve_in(R, R + RN + (4ull << 20), 1ull << 20, 1ull << 20, 0, &at));
    T_EQ_U64(at, R + RN);
    uint64_t at2 = 0;
    T_CHECK(plat_mem_reserve_in(R, R + RN + (4ull << 20), 1ull << 20, 1ull << 20, 0, &at2));
    T_EQ_U64(at2, R + RN + (1ull << 20));
    T_CHECK(!plat_mem_reserve_in(R, R + RN, 1ull << 20, 1ull << 20, 0, &at));   // all taken
    T_CHECK(at2 >= WIN_LO && at2 < WIN_HI);
}

static void commit_protect_decommit(void) {
    uint64_t end;
    uint64_t c = R + (1ull << 20);   // 8 pages at R + 1 MiB
    T_CHECK(plat_mem_commit(c, 8 * PGSZ));
    T_EQ_U64(state_of(c, R + RN, &end), (uint64_t)PLAT_PROT_RW);
    T_EQ_U64(end, c + 8 * PGSZ);
    T_EQ_U64(state_of(c - PGSZ, c, &end), (uint64_t)PLAT_MEM_RESERVED);
    volatile uint32_t *p = (volatile uint32_t *)(uintptr_t)c;
    T_EQ_U64(p[0], 0);   // fresh pages read zero
    for (int i = 0; i < 8; i++) p[i * PGSZ / 4] = 0xA5A50000u + (uint32_t)i;
    T_EQ_U64(p[3 * PGSZ / 4], 0xA5A50003u);

    T_CHECK(plat_mem_protect(c + 2 * PGSZ, 2 * PGSZ, PLAT_PROT_READ));
    T_EQ_U64(state_of(c + 2 * PGSZ, R + RN, &end), (uint64_t)PLAT_PROT_READ);
    T_EQ_U64(end, c + 4 * PGSZ);
    T_CHECK(plat_mem_readable(c + 2 * PGSZ, 2 * PGSZ));
    T_CHECK(plat_mem_protect(c + 2 * PGSZ, PGSZ, PLAT_PROT_NONE));
    T_EQ_U64(state_of(c + 2 * PGSZ, R + RN, &end), (uint64_t)PLAT_PROT_NONE);
    T_EQ_U64(end, c + 3 * PGSZ);
    T_CHECK(!plat_mem_readable(c + 2 * PGSZ, 1));
    uint32_t v = 0;
    T_CHECK(!plat_mem_read(c + 2 * PGSZ, &v, 4));   // no fault, just 0
    T_CHECK(plat_mem_read(c + 4 * PGSZ, &v, 4) && v == 0xA5A50004u);

    // poke and peek through the protection
    T_CHECK(plat_mem_peek(&v, c + 2 * PGSZ, 4));
    T_EQ_U64(v, 0xA5A50002u);
    uint32_t nv = 0x12345678u;
    T_CHECK(plat_mem_poke(c + 2 * PGSZ + 8, &nv, 4));
    T_CHECK(plat_mem_poke(c + 3 * PGSZ, &nv, 4));   // a read-only page
    T_EQ_U64(state_of(c + 2 * PGSZ, R + RN, &end), (uint64_t)PLAT_PROT_NONE);   // unchanged by the poke
    T_CHECK(plat_mem_protect(c + 2 * PGSZ, 2 * PGSZ, PLAT_PROT_RW));
    T_EQ_U64(p[(2 * PGSZ + 8) / 4], 0x12345678u);
    T_EQ_U64(p[3 * PGSZ / 4], 0x12345678u);

    // decommit: reserved again, and committed again the pages read zero
    T_CHECK(plat_mem_decommit(c, 8 * PGSZ));
    T_EQ_U64(state_of(c, R + RN, &end), (uint64_t)PLAT_MEM_RESERVED);
    T_CHECK(!plat_mem_readable(c, 1));
    T_CHECK(plat_mem_commit(c, 8 * PGSZ));
    int zero = 1;
    for (int i = 0; i < 8; i++) zero &= p[i * PGSZ / 4] == 0 && p[(i * PGSZ + 8) / 4] == 0;
    T_CHECK(zero);
}

static int same_pages(const uint64_t *got, uint64_t n, const uint64_t *want, uint64_t m) {
    if (n != m) return 0;
    for (uint64_t i = 0; i < n; i++)
        if (got[i] != want[i]) return 0;
    return 1;
}

static void write_watch(void) {
    uint64_t w = R + (2ull << 20);   // 16 pages at R + 2 MiB
    T_CHECK(plat_mem_commit(w, 16 * PGSZ));
    uint64_t pages[64];
    uint64_t n = plat_mem_written(w, 16 * PGSZ, pages, 64, 1);
    T_CHECK(n != UINT64_MAX);   // kernel 6.7+: tracked
    if (n == UINT64_MAX) return;
    T_EQ_U64(n, 0);   // committed, untouched

    volatile uint8_t *b = (volatile uint8_t *)(uintptr_t)w;
    b[0 * PGSZ] = 1, b[3 * PGSZ + 100] = 2, b[5 * PGSZ + 4095] = 3;
    (void)b[6 * PGSZ];   // a read maps the zero page: not a write
    uint64_t want1[] = {w, w + 3 * PGSZ, w + 5 * PGSZ};
    n = plat_mem_written(w, 16 * PGSZ, pages, 64, 0);   // without reset: reported, not cleared
    T_CHECK(same_pages(pages, n, want1, 3));
    n = plat_mem_written(w, 16 * PGSZ, pages, 2, 0);   // max
    T_EQ_U64(n, 2);
    n = plat_mem_written(w, 16 * PGSZ, pages, 64, 1);
    T_CHECK(same_pages(pages, n, want1, 3));
    n = plat_mem_written(w, 16 * PGSZ, pages, 64, 1);
    T_EQ_U64(n, 0);   // reset: none written since

    b[3 * PGSZ] = 9;   // once more after the reset
    b[3 * PGSZ + 1] = 9;
    uint64_t want2[] = {w + 3 * PGSZ};
    n = plat_mem_written(w, 16 * PGSZ, pages, 64, 1);
    T_CHECK(same_pages(pages, n, want2, 1));
    n = plat_mem_written(w + 4 * PGSZ, 12 * PGSZ, pages, 64, 1);   // a sub-range
    T_EQ_U64(n, 0);

    // prewrite: the writes that follow take no fault, and the pages report as written after them
    plat_mem_prewrite(w + 8 * PGSZ, 2 * PGSZ);
    b[8 * PGSZ] = 1, b[9 * PGSZ] = 1;
    uint64_t want3[] = {w + 8 * PGSZ, w + 9 * PGSZ};
    n = plat_mem_written(w, 16 * PGSZ, pages, 64, 1);
    T_CHECK(same_pages(pages, n, want3, 2));

    // the kernel's writes count too (read() into a watched page)
    int fds[2];
    T_CHECK(!pipe(fds));
    T_CHECK(write(fds[1], "abc", 3) == 3);
    plat_mem_kernel_write((const void *)(uintptr_t)(w + 12 * PGSZ), 3);
    T_CHECK(read(fds[0], (void *)(uintptr_t)(w + 12 * PGSZ), 3) == 3);
    close(fds[0]), close(fds[1]);
    uint64_t want4[] = {w + 12 * PGSZ};
    n = plat_mem_written(w, 16 * PGSZ, pages, 64, 1);
    T_CHECK(same_pages(pages, n, want4, 1));

    // populated runs: the pages that hold data (not the zero page read at 6)
    uint64_t runs[16][2];
    n = plat_mem_populated(w, 16 * PGSZ, runs, 16);
    T_CHECK(n != UINT64_MAX);
    uint64_t want_runs[][2] = {{w, w + PGSZ}, {w + 3 * PGSZ, w + 4 * PGSZ}, {w + 5 * PGSZ, w + 6 * PGSZ},
                               {w + 8 * PGSZ, w + 10 * PGSZ}, {w + 12 * PGSZ, w + 13 * PGSZ}};
    int runs_ok = n == 5;
    for (uint64_t i = 0; runs_ok && i < n; i++) runs_ok = runs[i][0] == want_runs[i][0] && runs[i][1] == want_runs[i][1];
    T_CHECK(runs_ok);
    if (!runs_ok)
        for (uint64_t i = 0; i < n && i < 16; i++)
            fprintf(stderr, "  run %llu: +%#llx..+%#llx\n", (unsigned long long)i, (unsigned long long)(runs[i][0] - w),
                    (unsigned long long)(runs[i][1] - w));

    // fresh pages over a range: read-write, zero, and still watched
    T_CHECK(plat_mem_replace_anon(w, 4 * PGSZ));
    T_EQ_U64(b[0], 0);
    uint64_t end;
    T_EQ_U64(state_of(w, w + 4 * PGSZ, &end), (uint64_t)PLAT_PROT_RW);
    plat_mem_written(w, 16 * PGSZ, pages, 64, 1);
    b[PGSZ] = 7;
    uint64_t want5[] = {w + PGSZ};
    n = plat_mem_written(w, 16 * PGSZ, pages, 64, 1);
    T_CHECK(same_pages(pages, n, want5, 1));

    // an unwatched reservation is not tracked
    T_CHECK(plat_mem_reserve(R + (64ull << 20), 1ull << 20, 0));
    T_CHECK(plat_mem_commit(R + (64ull << 20), PGSZ));
    *(volatile uint8_t *)(uintptr_t)(R + (64ull << 20)) = 1;
    n = plat_mem_written(R + (64ull << 20), PGSZ, pages, 64, 1);
    T_CHECK(n == UINT64_MAX || n == 0);   // the kernel refuses the scan of an unregistered range, or finds nothing
}

static void hooks(void) {
    char exe[PLAT_PATH_MAX], mod[256];
    T_CHECK(plat_exe_path(exe, sizeof exe));
    plat_mem_fault_hook(fault_hook);

    // a read of a reserved, uncommitted page goes to the fault hook, which commits it; the read retries and sees zero
    uint64_t a = R + (4ull << 20) + 3 * PGSZ + 40;
    uint8_t v = *(volatile uint8_t *)(uintptr_t)a;
    T_EQ_U64(v, 0);
    T_EQ_U64(hook_calls, 1);
    T_EQ_U64(hook_addr, a);
    T_EQ_U64(hook_write, 0);
    uintptr_t base = 0;
    T_CHECK(hook_pc && plat_module_of((uintptr_t)hook_pc, mod, sizeof mod, &base) && !strcmp(mod, leaf(exe)));
    uint64_t end;
    T_EQ_U64(state_of(a & ~(PGSZ - 1), R + RN, &end), (uint64_t)PLAT_PROT_RW);

    // a write: the hook sees it as one, and the write lands
    uint64_t b = R + (4ull << 20) + 9 * PGSZ + 8;
    *(volatile uint64_t *)(uintptr_t)b = 0x1122334455667788ull;
    T_EQ_U64(hook_calls, 2);
    T_EQ_U64(hook_addr, b);
    T_EQ_U64(hook_write, 1);
    T_EQ_U64(*(volatile uint64_t *)(uintptr_t)b, 0x1122334455667788ull);

    // the watch hook takes a write to a read-only page before the fault hook, with the faulting instruction
    uint64_t wp = R + (4ull << 20) + 12 * PGSZ;
    T_CHECK(plat_mem_commit(wp, PGSZ));
    *(volatile uint32_t *)(uintptr_t)wp = 1;
    T_CHECK(plat_mem_protect(wp, PGSZ, PLAT_PROT_READ));
    watch_page = wp;
    plat_mem_watch_hook(watch_hook);
    int calls = hook_calls;
    *(volatile uint32_t *)(uintptr_t)(wp + 4) = 2;
    T_EQ_U64(watch_calls, 1);
    T_EQ_U64(hook_calls, calls);
    T_CHECK(watch_rip && plat_module_of((uintptr_t)watch_rip, mod, sizeof mod, &base) && !strcmp(mod, leaf(exe)));
    T_EQ_U64(*(volatile uint32_t *)(uintptr_t)(wp + 4), 2);
    (void)*(volatile uint32_t *)(uintptr_t)(R + (4ull << 20) + 13 * PGSZ);   // a read: not the watch hook's
    T_EQ_U64(watch_calls, 1);
    T_EQ_U64(hook_calls, calls + 1);
    plat_mem_watch_hook(NULL);

    // sealed pages: inaccessible without a change in plat_mem_state; the first access, a read, goes to the access hook
    uint64_t sp = R + (4ull << 20) + 14 * PGSZ;
    T_CHECK(plat_mem_commit(sp, PGSZ));
    *(volatile uint32_t *)(uintptr_t)sp = 77;
    T_CHECK(plat_mem_access_hook(access_hook));
    sealed_page = sp;
    T_CHECK(plat_mem_seal(sp, PGSZ, 1));
    T_EQ_U64(state_of(sp, sp + PGSZ, &end), (uint64_t)PLAT_PROT_RW);
    T_CHECK(!plat_mem_readable(sp, 4));
    calls = hook_calls;
    T_EQ_U64(*(volatile uint32_t *)(uintptr_t)sp, 77);
    T_EQ_U64(access_calls, 1);
    T_EQ_U64(hook_calls, calls);
    T_CHECK(plat_mem_seal(sp, PGSZ, 1));
    *(volatile uint32_t *)(uintptr_t)sp = 78;   // a write too
    T_EQ_U64(access_calls, 2);
    T_EQ_U64(*(volatile uint32_t *)(uintptr_t)sp, 78);
    plat_mem_access_hook(NULL);
}

// ---- the crash hook, in a child: a fault nobody handles in this executable's code
static volatile int child_hook_calls;
static int decline_hook(uint64_t a) {
    (void)a;
    child_hook_calls++;
    return 0;
}

static void crash_fn(const PlatCrash *c) {
    char line[256];
    int n = snprintf(line, sizeof line, "crash what=%s code=%u access=%d addr=%#llx module=%s hooks=%d inexe=%d\n",
                     c->what, c->code, c->access, (unsigned long long)c->addr, c->module ? c->module : "(exe)",
                     child_hook_calls, c->rip - c->offset == plat_exe_base());
    (void)!write(1, line, (size_t)n);
    plat_exit(71);
}

static int crash_child(const char *mode) {
    uint64_t r = WIN_LO + (7ull << 30);
    if (!plat_mem_reserve(r, 1ull << 20, 0)) return 3;
    plat_crash_hook(crash_fn);
    plat_mem_fault_hook(decline_hook);
    volatile uint8_t *p = (volatile uint8_t *)(uintptr_t)(r + 5 * PGSZ + 16);
    if (*mode == 'w') *p = 1;
    else (void)*p;
    return 4;   // not reached
}

static void crash(void) {
    char out[1024], want[160];
    uint64_t r = WIN_LO + (7ull << 30) + 5 * PGSZ + 16;
    int rc = plat_run_self("CRADLEKIT_T_CRASH", "r", out, sizeof out, 20000);
    T_EQ_U64(rc, 71);
    snprintf(want, sizeof want, "crash what=access violation code=11 access=0 addr=%#llx module=(exe) hooks=1 inexe=1",
             (unsigned long long)r);
    T_CHECK(strstr(out, want) != NULL);
    if (!strstr(out, want)) fprintf(stderr, "  child said: %s\n", out);
    rc = plat_run_self("CRADLEKIT_T_CRASH", "w", out, sizeof out, 20000);
    T_EQ_U64(rc, 71);
    snprintf(want, sizeof want, "crash what=access violation code=11 access=1 addr=%#llx module=(exe) hooks=1 inexe=1",
             (unsigned long long)r);
    T_CHECK(strstr(out, want) != NULL);
    if (!strstr(out, want)) fprintf(stderr, "  child said: %s\n", out);
}

static void misc(void) {
    uint8_t *a = plat_mem_alloc(1u << 20);
    T_CHECK(a && a[12345] == 0);
    if (a) a[1 << 19] = 1;
    void *p = plat_aligned_alloc(100, 4096);
    T_CHECK(p && ((uintptr_t)p & 4095) == 0);
    plat_aligned_free(p);
    PlatVmStat st[PLAT_VM_N];
    memset(st, 0xff, sizeof st);
    plat_vm_stats(st);
    T_EQ_U64(st[PLAT_VM_PROTECT].calls, 0);
    int known = 1;
    T_EQ_U64(plat_mem_lazy_run(0, 4096, &known), 4096);
    T_EQ_U64(known, 0);
    T_EQ_U64(plat_mem_lazy_faults(), 0);
    T_CHECK(plat_crash_dump() == NULL);
    T_EQ_U64(plat_mem_resident(0, 4096), 0);
    uint64_t avail = 0, swap = 0, total = 0;
    int has_swap = -1;
    T_CHECK(plat_mem_avail(&avail, &swap, &total, &has_swap) && avail && total >= avail && has_swap >= 0);
    (void)plat_mem_trim();
}

int main(void) {
    char mode[8];
    if (plat_getenv("CRADLEKIT_T_CRASH", mode, sizeof mode)) return crash_child(mode);
    reserve_and_state();
    commit_protect_decommit();
    write_watch();
    hooks();
    crash();
    misc();
    return T_DONE();
}
#else
int main(void) { return 0; }
#endif
