// SPDX-License-Identifier: GPL-3.0-or-later
// A minimal check-and-report helper for the library's tests: T_CHECK records a failure with its file and line and goes
// on, so one run lists every broken check; T_DONE() ends main with non-zero when any failed.
#pragma once
#include <stdio.h>

static int t_failed, t_checked;

#define T_CHECK(cond)                                                                    \
    do {                                                                                 \
        t_checked++;                                                                     \
        if (!(cond)) {                                                                   \
            t_failed++;                                                                  \
            fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #cond);     \
        }                                                                                \
    } while (0)

// Equality of two unsigned 64-bit values, both printed on failure.
#define T_EQ_U64(a, b)                                                                   \
    do {                                                                                 \
        unsigned long long t_a_ = (unsigned long long)(a), t_b_ = (unsigned long long)(b); \
        t_checked++;                                                                     \
        if (t_a_ != t_b_) {                                                              \
            t_failed++;                                                                  \
            fprintf(stderr, "%s:%d: %s == %s: %llu != %llu\n", __FILE__, __LINE__, #a, #b, \
                    t_a_, t_b_);                                                         \
        }                                                                                \
    } while (0)

// The result line, and main's return value: 0 when every check passed.
static inline int t_report(const char *name) {
    if (t_failed) fprintf(stderr, "%s: %d of %d checks failed\n", name, t_failed, t_checked);
    else printf("%s: %d checks passed\n", name, t_checked);
    return t_failed != 0;
}
#define T_DONE() t_report(__FILE__)
