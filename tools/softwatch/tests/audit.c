// SPDX-License-Identifier: GPL-3.0-or-later
// The OS reports a page between snapshots. Exercise both possible outcomes on its next visit.
#define plat_mem_written mock_os
#include "memory.c"
#include "t.h"
static int phase;
static uint64_t reference;
uint64_t mock_os(uint64_t addr, uint64_t size, uint64_t *out, uint64_t max, int reset) {
    (void)addr; (void)size; (void)max; (void)reset;
    if (++phase != 2 || !reference) return 0;
    *out = reference;
    return 1;
}
void rt_log(const char *fmt, ...) { (void)fmt; }
void rt_fatal(const char *fmt, ...) { (void)fmt; abort(); }
uint64_t perf_ph_begin(void) { return 0; }
void perf_ph_end(int p, uint64_t t) { (void)p; (void)t; }
int main(void) {
    uint64_t page = 0x800000000ull, out[2];
    L.alias = (RtRange){page, 8192};
    verify_frame = watch_frame = 10;
    soft_watch = 1;
    plat_mark_host_enable(RT_ADDRESS_LIMIT);
    for (int delayed = 1; delayed >= 0; delayed--) {
        phase = 0;
        reference = page;
        T_EQ_U64(mem_written_pages(page, 8192, out, 2), 1);
        T_EQ_U64(out[0], page);
        T_EQ_U64(audit_pending_n, 1);
        if (delayed) plat_win_mark(page, 8);
        T_EQ_U64(mem_written_pages(page, 8192, out, 2), 1);
        T_EQ_U64(out[0], page);
        T_EQ_U64(audit_pending_n, 0);
        T_EQ_U64(audit_late, 1);
        T_EQ_U64(audit_missed, delayed ? 0 : 1);
    }
    return T_DONE();
}
