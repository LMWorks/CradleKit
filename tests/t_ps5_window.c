// SPDX-License-Identifier: GPL-3.0-or-later
// PS5 window checks for a title link that leaves the dirty table in .lazybss.
// Covers eager and demand backing, host-page permissions, import lifetime, syscall backing and software marks.
#include "platform.h"
#include "ps5_import.h"
#include "t.h"

#if defined(__PROSPERO__)
#include <errno.h>
#include <string.h>
#include <unistd.h>

void ps5_win_report(char *out, size_t cap);   // src/ps5/ps5_int.h

#define KB 1024ull
#define MB (1024 * KB)
#define PG 4096ull
#define STEP(s) fprintf(stderr, "t_ps5_window: %s\n", s)

static uint64_t B;
static volatile int hook_calls, hook_write;
static int hook(const PlatWinFault *f) {
    if (f->addr < B || f->addr >= plat_win_limit()) return 0;
    hook_calls++;
    hook_write = f->access == 1;
    return plat_win_protect(f->addr & ~(PG - 1), PG, PLAT_WIN_RW);   // made writable: the write runs again
}
static int all_zero(uint64_t a, uint64_t n) {
    for (uint64_t i = 0; i < n; i++)
        if (((volatile uint8_t *)(uintptr_t)a)[i]) return 0;
    return 1;
}
static PlatWinStats stats(void) {
    PlatWinStats s;
    plat_win_stats(&s);
    return s;
}

int main(void) {
    char line[400];
    STEP("init");
    const char *why = NULL;
    int up = plat_win_init(&why);
    T_CHECK(up);
    if (!up) {
        fprintf(stderr, "t_ps5_window: plat_win_init: %s\n", why ? why : "?");
        return T_DONE();
    }
    B = plat_win_base();
    T_EQ_U64(B, PLAT_WIN_DEFAULT_BASE);
    T_EQ_U64(plat_win_host_page(), 16384);
    T_EQ_U64(plat_win_limit(), 0xFC00000000ull);
    // The dirty table: the image's, in .lazybss, left reserved at start and backed by a mark's fault
    T_EQ_U64(plat_win_dirty_table_bytes, plat_win_span() >> 12);
    plat_win_mark(B + 200 * (1ull << 30), 1);   // a part of the table backed by this mark's fault
    T_EQ_U64(plat_win_dirty_table[((B + 200 * (1ull << 30)) >> 12) & plat_win_dirty_mask], 1);
    plat_win_dirty_table[((B + 200 * (1ull << 30)) >> 12) & plat_win_dirty_mask] = 0;
    void *old = plat_mem_alloc(1 * MB);   // without the old window: direct memory mapped anywhere
    T_CHECK(old != NULL);
    if (old) memset(old, 1, MB);

    uint64_t r = B + 1 * (1ull << 30);
    T_CHECK(plat_win_reserve(r, 64 * MB));

    STEP("eager commit");
    PlatWinStats s0 = stats();
    T_CHECK(plat_win_commit(r, 256 * KB, PLAT_WIN_RW, 0));   // <= 1 MiB: backed at once
    T_EQ_U64(stats().backed - s0.backed, 256 * KB);
    T_CHECK(all_zero(r, 256 * KB));   // direct memory comes back with what it held: zeroed before it was placed
    memset((void *)(uintptr_t)r, 0x5a, 256 * KB);

    STEP("first touch");
    uint64_t t0 = r + 8 * MB;
    s0 = stats();
    T_CHECK(plat_win_commit(t0, 16 * MB, PLAT_WIN_RW, PLAT_WIN_ON_TOUCH));
    T_EQ_U64(stats().backed, s0.backed);
    *(volatile uint8_t *)(uintptr_t)(t0 + 3 * MB + 5) = 7;   // faults: the 1 MiB chunk around it
    T_EQ_U64(stats().touch_faults - s0.touch_faults, 1);
    T_EQ_U64(stats().backed - s0.backed, 1 * MB);
    T_EQ_U64(plat_win_resident(t0 + 3 * MB, MB), MB);
    T_EQ_U64(plat_win_resident(t0, MB), 0);

    STEP("decommit reads zero");
    T_CHECK(plat_win_decommit(t0, 16 * MB));
    T_EQ_U64(plat_win_resident(t0, 16 * MB), 0);
    T_CHECK(plat_win_commit(t0 + 3 * MB, 64 * KB, PLAT_WIN_RW, PLAT_WIN_EAGER));
    T_CHECK(all_zero(t0 + 3 * MB, 64 * KB));
    T_CHECK(plat_win_decommit(r + 16 * KB, 16 * KB));   // a host page of a unit that stays: zeroed in place
    T_CHECK(plat_win_commit(r + 16 * KB, 16 * KB, PLAT_WIN_RW, 0));
    T_CHECK(all_zero(r + 16 * KB, 16 * KB));
    T_EQ_U64(*(volatile uint8_t *)(uintptr_t)r, 0x5a);

    STEP("protection across host pages");
    uint64_t hb = r + 32 * MB + 16 * KB;
    T_CHECK(plat_win_commit(hb - PG, PG, PLAT_WIN_RW, 0) && plat_win_commit(hb, PG, PLAT_WIN_R, 0));
    *(volatile uint8_t *)(uintptr_t)(hb - 1) = 1;   // the writable host page
    plat_win_access_hook(hook);
    *(volatile uint8_t *)(uintptr_t)hb = 1;         // the read-only one: the hook makes it writable
    plat_win_access_hook(NULL);
    T_EQ_U64(hook_calls, 1);
    T_CHECK(hook_write);
    T_EQ_U64(*(volatile uint8_t *)(uintptr_t)hb, 1);

    STEP("GPU pin");
    uint64_t g0 = r + 40 * MB;
    T_CHECK(plat_win_commit(g0, 128 * KB, PLAT_WIN_RW, PLAT_WIN_EAGER));
    memset((void *)(uintptr_t)g0, 0x22, 128 * KB);
    T_CHECK(!plat_win_import_hold(g0, 64 * KB, g0, 64 * KB, 0));
    T_CHECK(plat_win_gpu_pinned_any(g0, PG) && !plat_win_gpu_pinned_any(g0 + 64 * KB, PG));
    T_CHECK(!plat_win_decommit(g0, 128 * KB));
    T_EQ_U64(*(uint8_t *)(uintptr_t)g0, 0x22);
    plat_win_import_release(g0, 64 * KB, g0, 64 * KB);
    T_CHECK(plat_win_decommit(g0, 128 * KB));
    T_EQ_U64(plat_win_resident(g0, 128 * KB), 0);
    T_CHECK(plat_win_commit(g0, 64 * KB, PLAT_WIN_RW, 0));
    T_CHECK(all_zero(g0, 64 * KB));

    STEP("kernel access before read()");
    uint64_t k0 = r + 48 * MB;
    T_CHECK(plat_win_commit(k0, 2 * MB, PLAT_WIN_RW, PLAT_WIN_ON_TOUCH));
    int fds[2];
    T_CHECK(!pipe(fds));
    char msg[200];
    memset(msg, 'k', sizeof msg);
    T_CHECK(write(fds[1], msg, sizeof msg) == (ssize_t)sizeof msg);
    T_CHECK(plat_win_kernel_access(k0 + 12 * KB, sizeof msg, 1));
    T_CHECK(read(fds[0], (void *)(uintptr_t)(k0 + 12 * KB), sizeof msg) == (ssize_t)sizeof msg);
    T_CHECK(!memcmp((void *)(uintptr_t)(k0 + 12 * KB), msg, sizeof msg));
    close(fds[0]), close(fds[1]);

    STEP("MARKS source");
    uint64_t pages[8];
    T_EQ_U64(plat_win_watch(r, 64 * MB, PLAT_WIN_SRC_DEFAULT), PLAT_WIN_SRC_MARKS);
    T_EQ_U64(plat_win_watch(r, 64 * MB, PLAT_WIN_SRC_OSWATCH), (uint64_t)-1);
    T_EQ_U64(plat_win_watch(r, 64 * MB, PLAT_WIN_SRC_PROTECT), (uint64_t)-1);
    *(volatile uint8_t *)(uintptr_t)(r + 3 * PG) = 3;
    plat_win_mark(r + 3 * PG, 1);
    T_EQ_U64(plat_win_written(r, 64 * MB, pages, 8, 0), 1);
    T_EQ_U64(pages[0], r + 3 * PG);
    T_EQ_U64(plat_win_written(r, 64 * MB, pages, 8, 0), 0);

    STEP("release");
    T_CHECK(plat_win_release(r, 64 * MB));
    ps5_win_report(line, sizeof line);
    fprintf(stderr, "t_ps5_window: %s\n", line);
    return T_DONE();
}

#else
int main(void) { return 0; }
#endif
