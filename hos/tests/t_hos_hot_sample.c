// SPDX-License-Identifier: GPL-3.0-or-later
// The real sampler's range mapping, stack accounting and text report with host PCs in synthetic ranges.
#include "hot_sample.h"
#include "t.h"

#include <stdlib.h>
#include <string.h>

static uintptr_t end_of(uintptr_t begin) {
    if (begin == 0x100) return 0x140;
    if (begin == 0x200) return 0x270;
    return 0;   // the leaf has no unwind extent
}

int main(void) {
    const uint64_t main_addrs[] = {0x7010, 0x7030, 0x7040, 0x7080};
    const uint64_t sdk_addrs[] = {0x8040};
    const GuestFn main_fns[] = {(GuestFn)0x200, (GuestFn)0x100, (GuestFn)0x270, (GuestFn)0x250};
    const GuestFn sdk_fns[] = {(GuestFn)0x250};
    const RtModule mods[] = {{"main", 0x7000, 0x1000, main_addrs, main_fns, 4},
                             {"sdk", 0x8000, 0x1000, sdk_addrs, sdk_fns, 1}};
    HotSample s = {.from_frame = 7021, .first_frame = 7021, .last_frame = 7244, .interval_us = 500, .seconds = 20};
    T_CHECK(hot_map_init(&s, mods, 2, end_of));
    if (!s.ranges) return 1;
    T_EQ_U64(s.count, 4);
    T_EQ_U64(s.entries, 5);
    T_EQ_U64(s.with_extent, 2);
    T_EQ_U64(s.aliases, 2);
    const uintptr_t nested[] = {0x13f, 0x249, 0x110};
    hot_record(&s, HOT_GAME, nested, 3, HOT_RUNTIME);
    hot_record(&s, HOT_GAME, nested, 3, HOT_RUNTIME);
    hot_record(&s, HOT_GAME, nested, 3, HOT_WAIT);
    const uintptr_t runtime[] = {0x140, 0x220};
    hot_record(&s, HOT_GAME, runtime, 2, HOT_RUNTIME);
    const uintptr_t ambiguous[] = {0x250, 0x271};
    hot_record(&s, HOT_RENDER, ambiguous, 2, HOT_RUNTIME);
    const uintptr_t leaf[] = {0x270};
    hot_record(&s, HOT_WORKER, leaf, 1, HOT_RUNTIME);
    hot_record(&s, HOT_AUDIO, runtime, 1, HOT_OTHER);
    T_EQ_U64(s.ranges[0].exclusive[HOT_GAME], 2);
    T_EQ_U64(s.ranges[0].inclusive[HOT_GAME], 2);
    T_EQ_U64(s.ranges[1].inclusive[HOT_GAME], 3);
    T_EQ_U64(s.samples[HOT_GAME][HOT_LIFTED], 2);
    T_EQ_U64(s.samples[HOT_GAME][HOT_RUNTIME], 1);
    T_EQ_U64(s.samples[HOT_GAME][HOT_WAIT], 1);
    T_EQ_U64(s.samples[HOT_RENDER][HOT_RUNTIME], 1);
    T_EQ_U64(s.samples[HOT_WORKER][HOT_LIFTED], 1);
    FILE *f = tmpfile();
    if (!f) return 1;
    T_CHECK(hot_report(f, &s, "window complete"));
    rewind(f);
    char report[8192];
    size_t n = fread(report, 1, sizeof report - 1, f);
    report[n] = 0;
    fclose(f);
    T_CHECK(strstr(report, "CradleKit hot samples v1 (window complete)"));
    T_CHECK(strstr(report, "from_frame=7021 first_frame=7021 last_frame=7244 seconds=20 interval_us=500"));
    T_CHECK(strstr(report, "game  total=4\n  lifted  2 (50.00%)"));
    T_CHECK(strstr(report, "wait  1 (25.00%)"));
    T_CHECK(strstr(report, "inclusive top 30 (samples, guest address, module offset)\n"
                           "         3  0x7010  main+0x10\n         2  0x7030  main+0x30"));
    T_CHECK(strstr(report, "workers  total=1"));
    T_CHECK(strstr(report, "0x7040  main+0x40"));
    T_CHECK(strstr(report, "main+0x30 2 2\nmain+0x10 0 3\nmain+0x40 1 1\n"));
    const uint64_t calls[] = {UINT64_MAX, 0, 0, 23, 19, 7};
    const char *ids[] = {"0000000000000000000000000000000000000000000000000000000000000001",
                         "0000000000000000000000000000000000000000000000000000000000000002"};
    size_t size, functions;
    char *coverage = hot_coverage_text(mods, ids, 2, calls, 5, &size, &functions);
    T_CHECK(coverage);
    if (coverage) {
        T_EQ_U64(functions, 3);
        T_EQ_U64(size, strlen(coverage));
        T_CHECK(!strcmp(coverage, "# CradleKit MIRROR coverage v2\n# unmapped=7 dropped=5\n"
                                  "# build-id main 0000000000000000000000000000000000000000000000000000000000000001\n"
                                  "# build-id sdk 0000000000000000000000000000000000000000000000000000000000000002\n"
                                  "main+0x10 18446744073709551615\nmain+0x80 23\nsdk+0x40 19\n"));
        free(coverage);
    }
    free(s.ranges);
    return T_DONE();
}
