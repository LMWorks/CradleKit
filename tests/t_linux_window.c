// SPDX-License-Identifier: GPL-3.0-or-later
// New for CradleKit.
// The Linux guest window's own parts (src/linux/linux_window.c), past what tests/t_window.c checks on every OS: the OS
// write watch (userfaultfd asynchronous write protection + PAGEMAP_SCAN) reporting exactly the pages written (not the
// pages only read, not decommitted ones, kernel writes included, across a source switch, on first-touch commits, with
// writer threads racing the query, through a protection fault), no transparent huge pages in the window, and residency.
// The same file runs in three modes, one binary each: anonymous memory (this file), the memfd window
// (t_linux_window_memfd.c: <env_prefix>WIN_MEMFD=1; the file's contents, hole punching, udmabuf when the user may open
// it) and the fallback without an OS watch (t_linux_window_fallback.c: <env_prefix>WIN_OSWATCH=0).
#ifdef __linux__
#define _GNU_SOURCE
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/utsname.h>
#include <unistd.h>

#include "platform.h"
#include "t.h"

#ifndef LW_MODE
#define LW_MODE 0   // 0 anonymous, 1 memfd, 2 no OS watch
#endif

#define KB 1024ull
#define MB (1024 * KB)
#define GB (1024 * MB)
#define PG 4096ull

static uint64_t B, HP;
static volatile uint8_t *at(uint64_t a) { return (volatile uint8_t *)(uintptr_t)a; }
static uint64_t pages[4096];

static uint64_t written(uint64_t a, uint64_t n, uint64_t max) { return plat_win_written(a, n, pages, max, 0); }

static PlatWinStats stats(void) {
    PlatWinStats s;
    plat_win_stats(&s);
    return s;
}

// The pages reported, as page indexes from r, equal want (n of them)
static int got_pages(uint64_t r, uint64_t got, const uint64_t *want, uint64_t n) {
    int ok = got == n;
    for (uint64_t i = 0; ok && i < n; i++) ok = pages[i] == r + want[i] * PG;
    if (!ok) {
        fprintf(stderr, "  got %llu pages:", (unsigned long long)got);
        for (uint64_t i = 0; got != UINT64_MAX && i < got && i < 16; i++)
            fprintf(stderr, " %llu", (unsigned long long)((pages[i] - r) / PG));
        fprintf(stderr, "; want %llu:", (unsigned long long)n);
        for (uint64_t i = 0; i < n; i++) fprintf(stderr, " %llu", (unsigned long long)want[i]);
        fprintf(stderr, "\n");
    }
    return ok;
}
#define WANT(r, ...)                                                                          \
    do {                                                                                      \
        static const uint64_t w_[] = {__VA_ARGS__};                                           \
        T_CHECK(got_pages(r, written(r, 4 * MB, 4096), w_, sizeof w_ / sizeof w_[0]));      \
    } while (0)

// Kernel 6.7 or later (where the OS watch must be there unless switched off)
static int kernel_has_wp_async(void) {
    struct utsname u;
    int a = 0, b = 0;
    return !uname(&u) && sscanf(u.release, "%d.%d", &a, &b) == 2 && (a > 6 || (a == 6 && b >= 7));
}

static int hook_mode;
static volatile int hook_calls;
static int hook(const PlatWinFault *f) {
    if (f->addr < B || f->addr >= plat_win_limit()) return 0;
    hook_calls++;
    return hook_mode == 1 && plat_win_protect(f->addr & ~(PG - 1), PG, PLAT_WIN_RW);
}

// The source a DEFAULT range gets: the OS watch where it works, PROTECT otherwise
static int default_source(void) {
    uint64_t r = B + 9 * GB;
    T_CHECK(plat_win_reserve(r, 4 * MB));
    T_CHECK(plat_win_commit(r, 4 * MB, PLAT_WIN_RW, 0));
    int src = plat_win_watch(r, 4 * MB, PLAT_WIN_SRC_DEFAULT);
    int os = plat_win_watch(r, 4 * MB, PLAT_WIN_SRC_OSWATCH);
    printf("t_linux_window: default source %s, OS watch %s\n",
           src == PLAT_WIN_SRC_OSWATCH ? "oswatch" : src == PLAT_WIN_SRC_PROTECT ? "protect" : "?",
           os == PLAT_WIN_SRC_OSWATCH ? "available" : "not available");
    if (LW_MODE == 2) {
        T_EQ_U64(src, PLAT_WIN_SRC_PROTECT);
        T_EQ_U64((uint64_t)(int64_t)os, (uint64_t)(int64_t)-1);
    } else if (os == PLAT_WIN_SRC_OSWATCH) {
        T_EQ_U64(src, PLAT_WIN_SRC_OSWATCH);
    } else {
        T_EQ_U64(src, PLAT_WIN_SRC_PROTECT);
        T_EQ_U64((uint64_t)(int64_t)os, (uint64_t)(int64_t)-1);
        if (LW_MODE == 0) T_CHECK(!kernel_has_wp_async());   // 6.7+ must have it for anonymous memory
    }
    T_CHECK(plat_win_release(r, 4 * MB));
    return os == PLAT_WIN_SRC_OSWATCH;
}

// Exactly the pages written, whatever else happened to the range
static void oswatch_exact(void) {
    uint64_t r = B + 10 * GB;
    T_CHECK(plat_win_reserve(r, 4 * MB));
    T_CHECK(plat_win_commit(r, 4 * MB, PLAT_WIN_RW, 0));
    T_EQ_U64(plat_win_watch(r, 4 * MB, PLAT_WIN_SRC_OSWATCH), PLAT_WIN_SRC_OSWATCH);
    T_EQ_U64(written(r, 4 * MB, 4096), 0);
    PlatWinStats s0 = stats();
    at(r)[0] = 1, at(r + 5 * PG + 9)[0] = 1, at(r + 100 * PG + PG - 1)[0] = 1;
    T_EQ_U64(at(r + 7 * PG)[0], 0);   // a read: not a write
    T_EQ_U64(stats().protect_faults, s0.protect_faults);   // the OS took the writes, not our handler
    WANT(r, 0, 5, 100);
    T_EQ_U64(written(r, 4 * MB, 4096), 0);   // reset by the query
    at(r + 5 * PG)[0] = 2;
    WANT(r, 5);
    // PEEK keeps the answer for the next query
    at(r + 9 * PG)[0] = 1;
    T_EQ_U64(plat_win_written(r, 4 * MB, pages, 4096, PLAT_WIN_PEEK), 1);
    WANT(r, 9);
    T_EQ_U64(written(r, 4 * MB, 4096), 0);
    // max: the rest stays for the next query
    at(r + PG)[0] = 1, at(r + 2 * PG)[0] = 1, at(r + 3 * PG)[0] = 1;
    T_EQ_U64(written(r, 4 * MB, 2), 2);
    WANT(r, 3);
    // Decommitted pages stop being written, read zero, and a read after the commit is no write either
    at(r + 20 * PG)[0] = 1;
    T_CHECK(plat_win_decommit(r + 20 * PG, PG));
    T_CHECK(plat_win_commit(r + 20 * PG, PG, PLAT_WIN_RW, 0));
    T_EQ_U64(written(r, 4 * MB, 4096), 0);
    T_EQ_U64(at(r + 20 * PG)[0], 0);
    T_EQ_U64(written(r, 4 * MB, 4096), 0);
    at(r + 20 * PG)[0] = 1;
    WANT(r, 20);
    // The kernel's write (read() into the page, without plat_win_kernel_access) clears the protection like ours
    int p[2];
    T_CHECK(!pipe(p));
    T_CHECK(write(p[1], "abc", 3) == 3);
    T_CHECK(read(p[0], (void *)(uintptr_t)(r + 30 * PG + 8), 3) == 3);
    close(p[0]), close(p[1]);
    WANT(r, 30);
    // Switched to MARKS: the OS watch is off (an unmarked store is not seen), and back on it starts clean
    T_EQ_U64(plat_win_watch(r, 4 * MB, PLAT_WIN_SRC_MARKS), PLAT_WIN_SRC_MARKS);
    at(r + 40 * PG)[0] = 1;
    T_EQ_U64(written(r, 4 * MB, 4096), 0);
    T_EQ_U64(plat_win_watch(r, 4 * MB, PLAT_WIN_SRC_OSWATCH), PLAT_WIN_SRC_OSWATCH);
    T_EQ_U64(written(r, 4 * MB, 4096), 0);
    at(r + 41 * PG)[0] = 1;
    WANT(r, 41);
    // A write refused by the guest's protection reaches the access hook; once it made the page writable the write
    // that runs again is seen by the OS watch
    T_CHECK(plat_win_protect(r + 50 * PG, PG, PLAT_WIN_R));
    hook_mode = 1;
    int hooks = hook_calls;
    at(r + 50 * PG)[0] = 7;
    T_EQ_U64(hook_calls, hooks + 1);
    hook_mode = 0;
    T_EQ_U64(at(r + 50 * PG)[0], 7);
    WANT(r, 50);
    // Only part of a range watched by the OS: the other part's pages are another source's business
    T_EQ_U64(plat_win_watch(r + 2 * MB, 2 * MB, PLAT_WIN_SRC_MARKS), PLAT_WIN_SRC_MARKS);
    at(r + 60 * PG)[0] = 1, at(r + 2 * MB + 3 * PG)[0] = 1;
    plat_win_mark(r + 2 * MB + 4 * PG, 1);
    WANT(r, 60, 512 + 4);
    T_CHECK(plat_win_release(r, 4 * MB));
}

// Committed on first touch, watched before: the fault commits the chunk, the OS sees the write
static void oswatch_touch(void) {
    uint64_t r = B + 11 * GB;
    T_CHECK(plat_win_reserve(r, 4 * MB));
    T_CHECK(plat_win_commit(r, 4 * MB, PLAT_WIN_RW, PLAT_WIN_ON_TOUCH));
    T_EQ_U64(plat_win_watch(r, 4 * MB, PLAT_WIN_SRC_OSWATCH), PLAT_WIN_SRC_OSWATCH);
    PlatWinStats s0 = stats();
    at(r + 3 * PG)[0] = 1;
    T_EQ_U64(stats().touch_faults, s0.touch_faults + 1);
    T_EQ_U64(at(r + 4 * PG)[0], 0);   // the same chunk, read only
    WANT(r, 3);
    T_CHECK(plat_win_release(r, 4 * MB));
}

// Writer threads racing the query: every page written shows up in some query, and nothing more after they finished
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
    static uint64_t got[RACE_PAGES];
    uint64_t n = RACE_PAGES * PG;
    race_base = B + 12 * GB;
    T_CHECK(plat_win_reserve(race_base, n));
    T_CHECK(plat_win_commit(race_base, n, PLAT_WIN_RW, 0));
    T_EQ_U64(plat_win_watch(race_base, n, PLAT_WIN_SRC_OSWATCH), PLAT_WIN_SRC_OSWATCH);
    memset(seen, 0, sizeof seen);
    PlatThread *t[4];
    for (int k = 0; k < 4; k++) t[k] = plat_thread_new(race_writer, (void *)(uintptr_t)k, "race");
    for (int r = 0; r < 200; r++) {
        uint64_t k = plat_win_written(race_base, n, got, RACE_PAGES, 0);
        for (uint64_t j = 0; k != UINT64_MAX && j < k; j++) seen[(got[j] - race_base) / PG] = 1;
    }
    for (int k = 0; k < 4; k++) plat_thread_join(t[k]);
    uint64_t k = plat_win_written(race_base, n, got, RACE_PAGES, 0);
    for (uint64_t j = 0; k != UINT64_MAX && j < k; j++) seen[(got[j] - race_base) / PG] = 1;
    int all = 1, last = 1;
    for (uint64_t i = 0; i < RACE_PAGES; i++) all &= seen[i], last &= at(race_base + i * PG + 24)[0] == 3;
    T_CHECK(all);
    T_CHECK(last);
    T_EQ_U64(plat_win_written(race_base, n, got, RACE_PAGES, 0), 0);
    T_CHECK(plat_win_release(race_base, n));
}

// No transparent huge pages in the window: one written page costs one host page, untouched committed pages nothing
static void residency(void) {
    uint64_t r = B + 13 * GB;   // 2 MiB aligned
    T_CHECK(plat_win_reserve(r, 4 * MB));
    T_CHECK(plat_win_commit(r, 4 * MB, PLAT_WIN_RW, PLAT_WIN_EAGER));
    T_EQ_U64(plat_win_resident(r, 4 * MB), 0);
    at(r + 5)[0] = 1;
    T_EQ_U64(plat_win_resident(r, 4 * MB), HP);
    (void)at(r + MB)[0];   // a read: anonymous memory maps the zero page, which is not counted; the memfd a page
    T_EQ_U64(plat_win_resident(r, 4 * MB), LW_MODE == 1 ? 2 * HP : HP);
    T_EQ_U64(plat_win_resident(r + 1, 10), 10);   // partial host pages count their bytes
    T_CHECK(plat_win_decommit(r, 4 * MB));
    T_EQ_U64(plat_win_resident(r, 4 * MB), 0);
    T_CHECK(plat_win_release(r, 4 * MB));
}

// The memfd window: the file is the memory, holes after decommit, and dma-bufs of it where udmabuf can be opened
static void memfd_window(int oswatch) {
    int fd = plat_win_memfd();
    if (LW_MODE != 1) {
        T_EQ_U64((uint64_t)(int64_t)fd, (uint64_t)(int64_t)-1);
        return;
    }
    T_CHECK(fd >= 0);
    if (fd < 0) return;
    struct stat st;
    T_CHECK(!fstat(fd, &st));
    T_EQ_U64((uint64_t)st.st_size, plat_win_limit() - plat_win_base());   // the usable window, not the span
    uint64_t r = B + 14 * GB, off = r - B;
    T_CHECK(plat_win_reserve(r, 4 * MB));
    T_CHECK(plat_win_commit(r, 4 * MB, PLAT_WIN_RW, 0));
    memset((void *)(uintptr_t)r, 0x5a, (size_t)(2 * MB));
    uint8_t b[16] = {0};
    T_CHECK(pread(fd, b, sizeof b, (off_t)(off + MB)) == sizeof b && b[0] == 0x5a && b[15] == 0x5a);
    T_CHECK(pwrite(fd, "xyz", 3, (off_t)(off + 3 * MB + 4)) == 3);
    T_EQ_U64(at(r + 3 * MB + 5)[0], 'y');
    T_CHECK(!fstat(fd, &st));
    uint64_t blocks = (uint64_t)st.st_blocks;
    T_CHECK(blocks >= 2 * MB / 512);
    T_CHECK(plat_win_decommit(r, 2 * MB));
    T_CHECK(!fstat(fd, &st));
    T_CHECK((uint64_t)st.st_blocks + 2 * MB / 512 <= blocks);   // the hole is punched: the memory is given back
    T_CHECK(pread(fd, b, sizeof b, (off_t)(off + MB)) == sizeof b && b[0] == 0 && b[15] == 0);
    T_CHECK(plat_win_commit(r, 2 * MB, PLAT_WIN_RW, 0));
    int zero = 1;
    for (uint64_t i = 0; i < 2 * MB; i += 512) zero &= at(r + i)[0] == 0;
    T_CHECK(zero);
    if (oswatch) {
        // Shared memory maps a real page at the first read of a hole: that must not count as written (the backend
        // protects the decommitted pages again)
        T_EQ_U64(plat_win_watch(r, 4 * MB, PLAT_WIN_SRC_OSWATCH), PLAT_WIN_SRC_OSWATCH);
        at(r + 3 * PG)[0] = 1;
        WANT(r, 3);
        T_CHECK(plat_win_decommit(r, 8 * PG));
        T_CHECK(plat_win_commit(r, 8 * PG, PLAT_WIN_RW, 0));
        T_EQ_U64(at(r + 3 * PG)[0], 0);
        T_EQ_U64(at(r + 4 * PG)[0], 0);
        T_EQ_U64(written(r, 4 * MB, 4096), 0);
        at(r + 4 * PG)[0] = 1;
        WANT(r, 4);
    }
    // A dma-buf of a committed range (udmabuf: /dev/udmabuf is root:kvm 0660 on Ubuntu)
    struct { uint32_t memfd, flags; uint64_t offset, size; } c = {(uint32_t)fd, 1, off + 2 * MB, MB};
    int dev = open("/dev/udmabuf", O_RDWR | O_CLOEXEC);
    if (dev < 0) {
        printf("t_linux_window: udmabuf not checked (/dev/udmabuf: %m)\n");
    } else {
        at(r + 2 * MB + 100)[0] = 0x77;
        T_CHECK(plat_win_gpu_pin(r + 2 * MB, MB));
        int buf = ioctl(dev, (1ul << 30) | (sizeof c << 16) | ('u' << 8) | 0x42, &c);
        T_CHECK(buf >= 0);
        if (buf >= 0) {
            uint8_t *m = mmap(NULL, MB, PROT_READ, MAP_SHARED, buf, 0);
            T_CHECK(m != MAP_FAILED && m[100] == 0x77);
            if (m != MAP_FAILED) munmap(m, MB);
            close(buf);
        } else {
            printf("t_linux_window: UDMABUF_CREATE failed: %m\n");
        }
        close(dev);
    }
    T_CHECK(plat_win_release(r, 4 * MB));
}

// PROTECT, with its faults: what a DEFAULT range gets without the OS watch
static void protect_source(void) {
    uint64_t r = B + 15 * GB;
    T_CHECK(plat_win_reserve(r, 4 * MB));
    T_CHECK(plat_win_commit(r, 4 * MB, PLAT_WIN_RW, 0));
    T_EQ_U64(plat_win_watch(r, 4 * MB, LW_MODE == 2 ? PLAT_WIN_SRC_DEFAULT : PLAT_WIN_SRC_PROTECT), PLAT_WIN_SRC_PROTECT);
    T_EQ_U64(written(r, 4 * MB, 4096), 0);
    PlatWinStats s0 = stats();
    at(r + 6 * PG)[0] = 1;
    T_EQ_U64(stats().protect_faults, s0.protect_faults + 1);
    WANT(r, 6);
    T_CHECK(plat_win_release(r, 4 * MB));
}

int main(void) {
    if (LW_MODE == 1) setenv("CRADLEKIT_TEST_WIN_MEMFD", "1", 1);
    if (LW_MODE == 2) setenv("CRADLEKIT_TEST_WIN_OSWATCH", "0", 1);
    const char *why = NULL;
    if (!plat_win_init(&why)) {
        fprintf(stderr, "t_linux_window: plat_win_init: %s\n", why ? why : "?");
        return 1;
    }
    B = plat_win_base(), HP = plat_win_host_page();
    plat_win_access_hook(hook);
    int os = default_source();
    if (os) {
        oswatch_exact();
        oswatch_touch();
        oswatch_race();
    }
    residency();
    memfd_window(os);
    protect_source();
    return T_DONE();
}
#else
int main(void) { return 0; }
#endif
