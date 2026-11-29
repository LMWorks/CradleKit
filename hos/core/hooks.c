// SPDX-License-Identifier: GPL-3.0-or-later
// What other parts of a runtime (the graphics back end, a profiler) hook in: defaults that do nothing, weak so that
// the part that has them replaces them at link time.
#include <stdint.h>

#include "host.h"

// TRACE=perf: a part of the replay, timed by the graphics side (memory.c times its write-watch query with it).
__attribute__((weak)) uint64_t perf_ph_begin(void) { return 0; }
__attribute__((weak)) void perf_ph_end(int part, uint64_t t0) { (void)part, (void)t0; }
__attribute__((weak)) void perf_main_thread(void) {}
__attribute__((weak)) uint64_t perf_begin(void) { return 0; }
__attribute__((weak)) void perf_end(int kind, uint64_t t0) { (void)kind, (void)t0; }
