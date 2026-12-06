// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#include "dispatch.h"

enum { HOT_GAME, HOT_RENDER, HOT_AUDIO, HOT_WORKER, HOT_ROLES };
enum { HOT_LIFTED, HOT_RUNTIME, HOT_WAIT, HOT_OTHER, HOT_CLASSES };
enum { HOT_DEPTH = 8 };

typedef struct {
    uintptr_t begin, end;
    uint64_t guest;
    const RtModule *mod;
    uint64_t exclusive[HOT_ROLES], inclusive[HOT_ROLES];
} HotRange;

typedef struct {
    HotRange *ranges;
    size_t count, entries, with_extent, aliases;
    uint64_t samples[HOT_ROLES][HOT_CLASSES], failures, pre_suspended;
    uint64_t rounds, elapsed_ns, stop_ns, max_stop_ns, targets_dropped;
    uint64_t from_frame, first_frame, last_frame, interval_us, seconds;
} HotSample;

// end_of returns the exclusive end, or zero for an entry without a verified extent.
int hot_map_init(HotSample *s, const RtModule *mods, int count, uintptr_t (*end_of)(uintptr_t));
void hot_record(HotSample *s, int role, const uintptr_t *pcs, size_t n, int category);
int hot_report(FILE *out, const HotSample *s, const char *reason);
// Return an allocated coverage file. Counts follow the module tables, then one unresolved slot.
char *hot_coverage_text(const RtModule *mods, const char *const *build_ids, int nmods, const uint64_t *counts,
                        uint64_t dropped, size_t *size, size_t *functions);

#if defined(_WIN32) && defined(__x86_64__)
void hos_hot_init(void);
void hos_hot_frame(uint64_t frame);
void hos_hot_thread_enter(int role);
void hos_hot_worker_enter(uint64_t entry, uint64_t arg);
void hos_hot_thread_leave(void);
#else
static inline void hos_hot_init(void) {}
static inline void hos_hot_frame(uint64_t frame) { (void)frame; }
static inline void hos_hot_thread_enter(int role) { (void)role; }
static inline void hos_hot_worker_enter(uint64_t entry, uint64_t arg) { (void)entry; (void)arg; }
static inline void hos_hot_thread_leave(void) {}
#endif
