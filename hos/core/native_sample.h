// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <stdint.h>
#include <stdio.h>

enum { NATIVE_CORE, NATIVE_RECORDER, NATIVE_PRESENT, NATIVE_ROLES };
enum { NATIVE_DEPTH = 20, NATIVE_CAPACITY = 262144 };

typedef struct {
    uint64_t frame;
    uintptr_t pcs[NATIVE_DEPTH];
    unsigned char depth, role, wait;
} NativeStack;

// Resolve returns a function's start (or the original PC when unknown).
// Print receives a resolved PC. The collector owns the input array.
int native_report(FILE *out, NativeStack *stacks, size_t count, uint64_t from, uint64_t window,
                  uintptr_t (*resolve)(uintptr_t), void (*print)(FILE *, uintptr_t));

#if defined(_WIN32) && defined(__x86_64__)
int hos_native_sampling(void);
void hos_native_core(int enter);
void hos_native_recorder(void *user, int enter);
#else
static inline int hos_native_sampling(void) { return 0; }
static inline void hos_native_core(int enter) { (void)enter; }
static inline void hos_native_recorder(void *user, int enter) { (void)user; (void)enter; }
#endif
