// SPDX-License-Identifier: GPL-3.0-or-later
// New for CradleKit.
// Benchmark of the guest window's write tracking (not run by default: python3 tools/build.py --target <host> --bench).
// Over a 2 GiB committed range, for each dirty source this OS has: the time of plat_win_written with no page, one in
// 256 (2048 pages: the per-frame case of shared-platform-plan.md 4.2), one in 16 and every page written; the time of
// the writes themselves (PROTECT and OSWATCH: the first write of a page after a query costs a fault or an OS round
// trip), and one PROTECT fault's cost. Medians of 5 rounds. Uses about 2 GiB of memory.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "platform.h"

#define GB (1ull << 30)
#define PG 4096ull
#define SPAN (2 * GB)
#define NPG (SPAN / PG)
#define ROUNDS 5

static uint64_t *pages;

static int cmp(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y;
}
static double median(double *v) {
    qsort(v, ROUNDS, sizeof *v, cmp);
    return v[ROUNDS / 2];
}

// Marks or writes every step-th page of the range (step 0: none); returns the time in ms.
static double dirty(uint64_t base, uint64_t step, int source) {
    if (!step) return 0;
    uint64_t t0 = plat_now_ns();
    for (uint64_t i = 0; i < NPG; i += step) {
        volatile uint8_t *p = (volatile uint8_t *)(uintptr_t)(base + i * PG);
        p[0] = (uint8_t)i;
        if (source == PLAT_WIN_SRC_MARKS) plat_win_mark(base + i * PG, 1);
    }
    return (plat_now_ns() - t0) / 1e6;
}

int main(void) {
    const char *why = NULL;
    if (!plat_win_init(&why)) {
        printf("b_window: no window (%s)\n", why);
        return 0;
    }
    uint64_t base = plat_win_base() + 8 * GB;
    pages = malloc(NPG * sizeof *pages);
    if (!pages || !plat_win_reserve(base, SPAN) || !plat_win_commit(base, SPAN, PLAT_WIN_RW, PLAT_WIN_EAGER)) {
        printf("b_window: could not commit 2 GiB\n");
        return 1;
    }
    memset((void *)(uintptr_t)base, 1, SPAN);   // resident first: the faults measured are the watch's, not the OS's
    printf("b_window: 2 GiB committed at %#llx, host page %llu KiB; ms, median of %d rounds\n",
           (unsigned long long)base, (unsigned long long)(plat_win_host_page() >> 10), ROUNDS);
    printf("%-8s %-10s %8s %10s %10s\n", "source", "written", "pages", "writes", "query");
    static const int srcs[] = {PLAT_WIN_SRC_MARKS, PLAT_WIN_SRC_OSWATCH, PLAT_WIN_SRC_PROTECT};
    static const char *const names[] = {"", "", "marks", "oswatch", "protect"};
    static const uint64_t steps[] = {0, 256, 16, 1};
    static const char *const dens[] = {"none", "1 in 256", "1 in 16", "all"};
    double fault_us = -1;
    for (int s = 0; s < 3; s++) {
        if (plat_win_watch(base, SPAN, srcs[s]) != srcs[s]) {
            printf("%-8s not on this OS\n", names[srcs[s]]);
            continue;
        }
        plat_win_written(base, SPAN, pages, NPG, 0);   // start clean
        for (int d = 0; d < 4; d++) {
            double w[ROUNDS], q[ROUNDS];
            uint64_t got = 0;
            PlatWinStats s0, s1;
            plat_win_stats(&s0);
            for (int r = 0; r < ROUNDS; r++) {
                w[r] = dirty(base, steps[d], srcs[s]);
                uint64_t t0 = plat_now_ns();
                got = plat_win_written(base, SPAN, pages, NPG, 0);
                q[r] = (plat_now_ns() - t0) / 1e6;
            }
            plat_win_stats(&s1);
            uint64_t faults = s1.protect_faults - s0.protect_faults;
            printf("%-8s %-10s %8llu %10.3f %10.3f\n", names[srcs[s]], dens[d], (unsigned long long)got, median(w),
                   median(q));
            if (srcs[s] == PLAT_WIN_SRC_PROTECT && steps[d] == 1 && faults) {
                double tot = 0;
                for (int r = 0; r < ROUNDS; r++) tot += w[r];
                fault_us = tot * 1000.0 / (double)faults;
            }
        }
    }
    if (fault_us >= 0) printf("one PROTECT fault (mark, unprotect, return): %.2f us\n", fault_us);
    plat_win_release(base, SPAN);
    return 0;
}
