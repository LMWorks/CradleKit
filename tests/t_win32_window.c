// SPDX-License-Identifier: GPL-3.0-or-later
// New for CradleKit.
// The Windows primitives of the guest window (src/win32/win32_window.c) beyond tests/t_window.c: the reservation's
// shape and the reasons plat_win_init gives when something sits in the window (in children), the OSWATCH source
// (GetWriteWatch: exact pages, batches past 4,096, commit and decommit not reported, first-touch pages, kernel writes,
// writers racing the query), the commit charge of the tables and of first-touch commits (GetProcessMemoryInfo), table
// faults nested inside the vectored handler, and the resume hook's Rip rewrite.
#ifdef _WIN32
#include <windows.h>
// after windows.h, which it needs
#include <psapi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "platform.h"
#include "t.h"

#define KB 1024ull
#define MB (1024 * KB)
#define GB (1024 * MB)
#define PG 4096ull
#define CHILD_ENV "CRADLEKIT_TEST_WWIN_CHILD"
#define MAP_NAME "t_win32_window.map"

static uint64_t B;
static volatile uint8_t *at(uint64_t a) { return (volatile uint8_t *)(uintptr_t)a; }

static uint64_t private_usage(void) {
    PROCESS_MEMORY_COUNTERS_EX c = {.cb = sizeof c};
    GetProcessMemoryInfo(GetCurrentProcess(), (PROCESS_MEMORY_COUNTERS *)&c, sizeof c);
    return c.PrivateUsage;
}

static MEMORY_BASIC_INFORMATION query(uint64_t a) {
    MEMORY_BASIC_INFORMATION q = {0};
    VirtualQuery((void *)(uintptr_t)a, &q, sizeof q);
    return q;
}

static uint64_t pages[16384];
static uint64_t written(uint64_t a, uint64_t n) { return plat_win_written(a, n, pages, 16384, 0); }

static int same(uint64_t n, const uint64_t *want, uint64_t m) {
    if (n != m) {
        fprintf(stderr, "  got %llu pages, want %llu\n", (unsigned long long)n, (unsigned long long)m);
        return 0;
    }
    for (uint64_t i = 0; i < n; i++)
        if (pages[i] != want[i]) {
            fprintf(stderr, "  page %llu: %#llx, want %#llx\n", (unsigned long long)i, (unsigned long long)pages[i],
                    (unsigned long long)want[i]);
            return 0;
        }
    return 1;
}

// ---- children: something in the way of the window, then plat_win_init's reason
static int child(const char *mode) {
    uint64_t base = PLAT_WIN_DEFAULT_BASE;
    if (!strcmp(mode, "private")) {
        if (!VirtualAlloc((void *)(uintptr_t)(base + GB), 64 * KB, MEM_RESERVE, PAGE_NOACCESS)) return 3;
    } else if (!strcmp(mode, "file")) {
        HANDLE f = CreateFileA(MAP_NAME, GENERIC_READ | GENERIC_WRITE, 0, NULL, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
        if (f == INVALID_HANDLE_VALUE) return 3;
        DWORD k;
        static char buf[64 * 1024];
        WriteFile(f, buf, sizeof buf, &k, NULL);
        HANDLE m = CreateFileMappingA(f, NULL, PAGE_READONLY, 0, 0, NULL);
        if (!m || !MapViewOfFileEx(m, FILE_MAP_READ, 0, 0, 0, (void *)(uintptr_t)(base + 2 * GB))) return 4;
    } else if (!strcmp(mode, "table")) {
        uint64_t t = PLAT_WIN_DIRTY_AT(base, PLAT_WIN_DEFAULT_SIZE);
        if (!VirtualAlloc((void *)(uintptr_t)(t + MB), 64 * KB, MEM_RESERVE, PAGE_NOACCESS)) return 3;
    }
    const char *why = NULL, *why2 = NULL;
    int ok = plat_win_init(&why), ok2 = plat_win_init(&why2);
    printf("init=%d again=%d same=%d base=%#llx why=[%s]\n", ok, ok2, why == why2, (unsigned long long)plat_win_base(),
           why ? why : "");
    fflush(stdout);
    return 0;
}

static void taken(void) {
    char out[4096];
    T_EQ_U64(plat_run_self(CHILD_ENV, "private", out, sizeof out, 20000), 0);
    T_CHECK(strstr(out, "init=0 again=0 same=1 base=0 "));
    T_CHECK(strstr(out, "window's address range [0x8000000000, 0x10000000000) is taken: private memory"));
    T_CHECK(strstr(out, "at 0x8040000000"));
    T_CHECK(strstr(out, "High-entropy ASLR is the usual cause"));
    T_CHECK(strstr(out, "it is off for this executable"));   // the tests link with the flag
    printf("t_win32_window: private: %s", out);

    T_EQ_U64(plat_run_self(CHILD_ENV, "file", out, sizeof out, 20000), 0);
    T_CHECK(strstr(out, "init=0 "));
    T_CHECK(strstr(out, "a mapped file or section (" MAP_NAME ") at 0x8080000000"));
    T_CHECK(strstr(out, "High-entropy ASLR is the usual cause"));
    printf("t_win32_window: file: %s", out);
    DeleteFileA(MAP_NAME);

    T_EQ_U64(plat_run_self(CHILD_ENV, "table", out, sizeof out, 20000), 0);
    T_CHECK(strstr(out, "init=0 "));
    T_CHECK(strstr(out, "the dirty table's address range, right below the window, [0x7ff8000000, 0x8000000000) is "
                        "taken: private memory"));
    T_CHECK(strstr(out, "at 0x7ff8100000"));
    printf("t_win32_window: table: %s", out);
}

// ---- the reservation and the tables' commit charge
static void reservation(uint64_t usage0) {
    const char *why = NULL;
    T_CHECK(plat_win_init(&why));
    if (!plat_win_base()) {
        fprintf(stderr, "plat_win_init: %s\n", why ? why : "?");
        exit(1);
    }
    B = plat_win_base();
    uint64_t usage1 = private_usage();
    printf("t_win32_window: commit charge of plat_win_init: %lld KiB\n", (long long)(usage1 - usage0) / 1024);
    T_CHECK(usage1 - usage0 < 2 * MB);   // 384 MiB of tables reserved, not committed
    MEMORY_BASIC_INFORMATION q = query(B);
    T_EQ_U64(q.State, MEM_RESERVE);
    T_EQ_U64((uint64_t)(uintptr_t)q.AllocationBase, B);
    T_EQ_U64(q.Type, MEM_PRIVATE);
    T_EQ_U64(q.RegionSize, PLAT_WIN_DEFAULT_SIZE);   // one reservation, nothing committed yet
    uint64_t t = (uint64_t)(uintptr_t)plat_win_dirty_table;
    T_EQ_U64(query(t).State, MEM_RESERVE);
    T_EQ_U64(query(t).RegionSize, PLAT_WIN_DEFAULT_SIZE >> 12);

    // A mark commits 64 KiB of the table around it, and only that
    uint64_t u = B + 400 * GB, slot = t + ((u - B) >> 12);
    plat_win_mark(u, 1);
    T_EQ_U64(query(slot).State, MEM_COMMIT);
    T_EQ_U64((uint64_t)(uintptr_t)query(slot).BaseAddress, slot & ~(64 * KB - 1));
    T_EQ_U64(query(slot).RegionSize, 64 * KB);
    T_EQ_U64(query(slot + 64 * KB).State, MEM_RESERVE);
    T_EQ_U64(plat_win_resident(slot & ~(64 * KB - 1), 64 * KB), PG);   // committed, one page touched
    uint64_t usage2 = private_usage();
    T_CHECK(usage2 - usage1 <= 64 * KB + 64 * KB);
    // A state query of an untouched part reads the core's page table: committed on the read, zero
    int prot = -1;
    T_EQ_U64(plat_win_state(B + 450 * GB, &prot, NULL), PLAT_WIN_FREE);
    T_EQ_U64(prot, 0);
    // The high-entropy flag is really off in this executable (src/win32/link.txt)
    const uint8_t *m = (const uint8_t *)GetModuleHandleW(NULL);
    const IMAGE_NT_HEADERS64 *nt = (const IMAGE_NT_HEADERS64 *)(m + ((const IMAGE_DOS_HEADER *)m)->e_lfanew);
    T_CHECK(!(nt->OptionalHeader.DllCharacteristics & IMAGE_DLLCHARACTERISTICS_HIGH_ENTROPY_VA));
}

// ---- first-touch commits: committed for the guest at once, commit charge only per chunk touched; decommit gives it
// back (MEM_RESERVE again)
static void touch_charge(void) {
    uint64_t r = B + 20 * GB;
    T_CHECK(plat_win_reserve(r, GB));
    plat_win_commit_policy(0, 64 * KB);
    uint64_t u0 = private_usage();
    T_CHECK(plat_win_commit(r, GB, PLAT_WIN_RW, PLAT_WIN_ON_TOUCH));
    uint64_t u1 = private_usage();
    printf("t_win32_window: 1 GiB committed on touch: %lld KiB of commit charge\n", (long long)(u1 - u0) / 1024);
    T_CHECK(u1 - u0 < MB);   // the page table's bytes only
    for (int k = 0; k < 10; k++) at(r + (uint64_t)k * 50 * MB + 123)[0] = (uint8_t)k;
    uint64_t u2 = private_usage();
    T_CHECK(u2 - u1 >= 10 * 64 * KB && u2 - u1 < 10 * 64 * KB + MB);
    T_EQ_U64(query(r + 50 * MB).State, MEM_COMMIT);
    T_EQ_U64(query(r + 50 * MB).RegionSize, 64 * KB);
    T_EQ_U64(plat_win_resident(r, GB), 10 * PG);
    // Decommit: the memory goes back, and the pages read zero when committed again
    T_CHECK(plat_win_decommit(r + 50 * MB, 64 * KB));
    T_EQ_U64(query(r + 50 * MB).State, MEM_RESERVE);
    T_CHECK(plat_win_commit(r + 50 * MB, 64 * KB, PLAT_WIN_RW, PLAT_WIN_EAGER));
    T_EQ_U64(at(r + 50 * MB + 123)[0], 0);
    T_CHECK(plat_win_release(r, GB));
    uint64_t u3 = private_usage();
    T_CHECK(u3 < u2 && u2 - u3 >= 10 * 64 * KB);
    T_EQ_U64(query(r).State, MEM_RESERVE);
}

// ---- OSWATCH
static void oswatch(void) {
    uint64_t o = B + 10 * GB, n = 64 * MB;
    T_CHECK(plat_win_reserve(o, n));
    T_CHECK(plat_win_commit(o, n, PLAT_WIN_RW, PLAT_WIN_EAGER));
    T_EQ_U64(plat_win_watch(o, n, PLAT_WIN_SRC_DEFAULT), PLAT_WIN_SRC_OSWATCH);   // Windows' default
    T_EQ_U64(written(o, n), 0);   // committing is not writing
    at(o + 1000 * PG + 5)[0] = 1;
    at(o)[0] = 1;
    at(o + 5 * PG + PG - 1)[0] = 1;
    uint64_t w1[] = {o, o + 5 * PG, o + 1000 * PG};
    T_CHECK(same(written(o, n), w1, 3));
    T_EQ_U64(written(o, n), 0);
    // PEEK, max
    at(o + 7 * PG)[0] = 2;
    T_EQ_U64(plat_win_written(o, n, pages, 16384, PLAT_WIN_PEEK), 1);
    T_EQ_U64(written(o, n), 1);
    T_EQ_U64(pages[0], o + 7 * PG);
    at(o + PG)[0] = 1, at(o + 2 * PG)[0] = 1, at(o + 3 * PG)[0] = 1;
    T_EQ_U64(plat_win_written(o, n, pages, 2, 0), 2);
    T_EQ_U64(written(o, n), 1);
    T_EQ_U64(pages[0], o + 3 * PG);
    // More than one GetWriteWatch batch (4,096 pages): every other page of 64 MiB
    static uint64_t want[8192];
    for (uint64_t i = 0; i < 8192; i++) at(o + 2 * i * PG)[0] = 3, want[i] = o + 2 * i * PG;
    T_CHECK(same(written(o, n), want, 8192));
    T_EQ_U64(written(o, n), 0);
    // A sub-range query sees only its pages and leaves the rest
    at(o + 10 * PG)[0] = 4, at(o + 20 * MB)[0] = 4;
    T_EQ_U64(written(o + 16 * MB, 16 * MB), 1);
    T_EQ_U64(pages[0], o + 20 * MB);
    T_EQ_U64(written(o, n), 1);
    T_EQ_U64(pages[0], o + 10 * PG);
    // A write before a decommit is not reported after the commit again; the pages read zero
    at(o + 30 * MB)[0] = 5;
    T_CHECK(plat_win_decommit(o + 30 * MB, MB));
    T_EQ_U64(query(o + 30 * MB).State, MEM_RESERVE);
    T_CHECK(plat_win_commit(o + 30 * MB, MB, PLAT_WIN_RW, PLAT_WIN_EAGER));
    T_EQ_U64(written(o, n), 0);
    T_EQ_U64(at(o + 30 * MB)[0], 0);
    // That first read of a fresh page is reported written: Windows counts the page dirty when it zero-fills it (rea-msi,
    // Windows 11 26200). Reporting too much is safe; the query drops it here.
    T_EQ_U64(written(o, n), 1);
    T_EQ_U64(pages[0], o + 30 * MB);
    // A kernel write (WriteProcessMemory into our own pages) is seen without plat_win_kernel_access
    uint32_t v = 0x12345678;
    SIZE_T k = 0;
    T_CHECK(WriteProcessMemory(GetCurrentProcess(), (void *)(uintptr_t)(o + 40 * MB + 16), &v, 4, &k) && k == 4);
    T_EQ_U64(written(o, n), 1);
    T_EQ_U64(pages[0], o + 40 * MB);
    // Decommitted (reserved) host pages inside a watched run: the query over them works
    T_CHECK(plat_win_decommit(o + 50 * MB, 4 * MB));
    at(o + 49 * MB)[0] = 1;
    T_EQ_U64(written(o + 48 * MB, 8 * MB), 1);
    T_CHECK(plat_win_release(o, n));

    // First-touch pages under OSWATCH: the touch's write is reported, the commit is not
    uint64_t t = B + 11 * GB;
    T_CHECK(plat_win_reserve(t, 4 * MB));
    T_EQ_U64(plat_win_watch(t, 4 * MB, PLAT_WIN_SRC_OSWATCH), PLAT_WIN_SRC_OSWATCH);
    T_CHECK(plat_win_commit(t, 4 * MB, PLAT_WIN_RW, PLAT_WIN_ON_TOUCH));
    T_EQ_U64(written(t, 4 * MB), 0);
    PlatWinStats s0, s1;
    plat_win_stats(&s0);
    at(t + MB + 77)[0] = 1;
    plat_win_stats(&s1);
    T_EQ_U64(s1.touch_faults, s0.touch_faults + 1);
    T_EQ_U64(written(t, 4 * MB), 1);
    T_EQ_U64(pages[0], t + MB);
    (void)at(t + 2 * MB)[0];   // a read touch: the zero-filled page counts as written, as above
    T_EQ_U64(written(t, 4 * MB), 1);
    T_EQ_U64(pages[0], t + 2 * MB);
    (void)at(t + 2 * MB + PG)[0];   // in the chunk the read backed: a read of a page never touched, the same
    (void)at(t + 2 * MB)[0];        // read again: nothing
    T_EQ_U64(written(t, 4 * MB), 1);
    T_EQ_U64(pages[0], t + 2 * MB + PG);
    T_CHECK(plat_win_release(t, 4 * MB));
}

// Writers racing the OSWATCH query (as t_window.c race, which runs MARKS and PROTECT): every page written shows up in
// some query, and nothing after the writers are done
#define RACE_PAGES 2048
static uint64_t race_base;
static void race_writer(void *arg) {
    uint64_t q = (uint64_t)(uintptr_t)arg;
    for (int pass = 1; pass <= 3; pass++)
        for (uint64_t i = q * RACE_PAGES / 4; i < (q + 1) * RACE_PAGES / 4; i++)
            at(race_base + i * PG + (uint64_t)pass * 8)[0] = (uint8_t)pass;
}
static void oswatch_race(void) {
    static uint8_t seen[RACE_PAGES];
    race_base = B + 12 * GB;
    uint64_t n = RACE_PAGES * PG;
    T_CHECK(plat_win_reserve(race_base, n));
    T_CHECK(plat_win_commit(race_base, n, PLAT_WIN_RW, 0));
    T_EQ_U64(plat_win_watch(race_base, n, PLAT_WIN_SRC_OSWATCH), PLAT_WIN_SRC_OSWATCH);
    PlatThread *t[4];
    for (int k = 0; k < 4; k++) t[k] = plat_thread_new(race_writer, (void *)(uintptr_t)k, "race");
    for (int r = 0; r < 200; r++) {
        uint64_t k = written(race_base, n);
        for (uint64_t j = 0; j < k && k != UINT64_MAX; j++) seen[(pages[j] - race_base) / PG] = 1;
    }
    for (int k = 0; k < 4; k++) plat_thread_join(t[k]);
    uint64_t k = written(race_base, n);
    for (uint64_t j = 0; j < k && k != UINT64_MAX; j++) seen[(pages[j] - race_base) / PG] = 1;
    int all = 1, last = 1;
    for (uint64_t i = 0; i < RACE_PAGES; i++) all &= seen[i], last &= at(race_base + i * PG + 24)[0] == 3;
    T_CHECK(all);
    T_CHECK(last);
    T_EQ_U64(written(race_base, n), 0);
    T_CHECK(plat_win_release(race_base, n));
}

// ---- PROTECT: the armed host page is read-only for the OS, writable again after the write's fault
static void protect_os(void) {
    uint64_t p = B + 13 * GB;
    T_CHECK(plat_win_reserve(p, MB));
    T_CHECK(plat_win_commit(p, MB, PLAT_WIN_RW, 0));
    T_EQ_U64(plat_win_watch(p, MB, PLAT_WIN_SRC_PROTECT), PLAT_WIN_SRC_PROTECT);
    T_EQ_U64(query(p + 3 * PG).Protect, PAGE_READONLY);
    at(p + 3 * PG)[0] = 1;
    T_EQ_U64(query(p + 3 * PG).Protect, PAGE_READWRITE);
    T_EQ_U64(query(p + 4 * PG).Protect, PAGE_READONLY);
    T_EQ_U64(written(p, MB), 1);
    T_EQ_U64(query(p + 3 * PG).Protect, PAGE_READONLY);   // armed again by the query
    T_CHECK(plat_win_release(p, MB));
}

// ---- faults inside the handler: the access hook touches untouched parts of the tables (a mark, a state query), which
// fault again inside the vectored handler and are committed there
static volatile int nested_calls;
static int nested_hook(const PlatWinFault *f) {
    if (f->addr < B + 14 * GB || f->addr >= B + 14 * GB + MB) return 0;
    nested_calls++;
    plat_win_mark(B + 480 * GB + (uint64_t)nested_calls * 8 * GB, 1);
    int prot;
    plat_win_state(B + 490 * GB + (uint64_t)nested_calls * 4 * GB, &prot, NULL);
    return plat_win_protect(f->addr & ~(PG - 1), PG, PLAT_WIN_RW);
}
static void nested(void) {
    uint64_t p = B + 14 * GB, t = (uint64_t)(uintptr_t)plat_win_dirty_table;
    T_CHECK(plat_win_reserve(p, MB));
    T_CHECK(plat_win_commit(p, MB, PLAT_WIN_R, 0));
    plat_win_access_hook(nested_hook);
    T_EQ_U64(query(t + ((480 * GB + 8 * GB) >> 12)).State, MEM_RESERVE);
    at(p + 100)[0] = 7;
    T_EQ_U64(nested_calls, 1);
    T_EQ_U64(at(p + 100)[0], 7);
    T_EQ_U64(query(t + ((480 * GB + 8 * GB) >> 12)).State, MEM_COMMIT);
    at(p + PG)[0] = 8;
    T_EQ_U64(nested_calls, 2);
    T_EQ_U64(at(p + PG)[0], 8);
    plat_win_access_hook(NULL);
    T_CHECK(plat_win_release(p, MB));
}

// ---- the resume hook's redirect reaches the thread: a first-touch store whose fault is sent past it (the store and
// the instruction after it are skipped, so r stays 0 and the byte 0)
static volatile uint64_t skip_to;
static volatile int redirect_on, redirects;
static void redirect(uint64_t *pc) {
    if (!redirect_on) return;
    redirects++;
    *pc = skip_to;
}
static int skipped_store(volatile uint8_t *p) {
    int r;
    __asm__ volatile("leaq 1f(%%rip), %%rcx\n\t"
                     "movq %%rcx, %[st]\n\t"
                     "movl $0, %[r]\n\t"
                     "movb $7, (%[p])\n\t"
                     "movl $1, %[r]\n"
                     "1:\n"
                     : [r] "=&r"(r), [st] "=m"(skip_to)
                     : [p] "r"(p)
                     : "rcx", "memory");
    return r;
}
static void resume_redirect(void) {
    uint64_t t = B + 15 * GB;
    T_CHECK(plat_win_reserve(t, MB));
    T_CHECK(plat_win_commit(t, MB, PLAT_WIN_RW, PLAT_WIN_ON_TOUCH));
    plat_win_resume_hook(redirect);
    redirect_on = 1;
    int r = skipped_store(at(t + 64 * KB + 9));
    redirect_on = 0;
    T_EQ_U64(r, 0);
    T_EQ_U64(redirects, 1);
    T_EQ_U64(at(t + 64 * KB + 9)[0], 0);   // backed by the fault, the store skipped
    T_EQ_U64(skipped_store(at(t + 64 * KB + 9)), 1);   // no fault now: the store runs
    T_EQ_U64(at(t + 64 * KB + 9)[0], 7);
    plat_win_resume_hook(NULL);
    T_CHECK(plat_win_release(t, MB));
}

int main(void) {
    char mode[16];
    if (plat_getenv(CHILD_ENV, mode, sizeof mode)) return child(mode);
    uint64_t usage0 = private_usage();
    reservation(usage0);
    touch_charge();
    oswatch();
    oswatch_race();
    protect_os();
    nested();
    resume_redirect();
    taken();
    // Not checked, for the record: a state query whose run reaches the window's end reads the core's page table over
    // it, which commits (and, read, makes resident) that much of the table here
    uint64_t u0 = private_usage(), end = 0;
    plat_win_state(B + 16 * GB, NULL, &end);
    printf("t_win32_window: a state query over %llu GiB of free window: %lld KiB of commit charge\n",
           (unsigned long long)((end - B - 16 * GB) >> 30), (long long)(private_usage() - u0) / 1024);
    return T_DONE();
}
#else
int main(void) { return 0; }
#endif
