// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <stdint.h>

typedef struct {
    uint64_t word_loads, clean_pages;
} PlatMarkScanStats;

// Cumulative software write-watch scan work with CG_CORE_SUBMIT_PROFILE=1.
PlatMarkScanStats plat_mark_scan_stats(void);
