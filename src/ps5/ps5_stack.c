// SPDX-License-Identifier: GPL-3.0-or-later
// Native stack growth is independent of the guest VM and stack registry locks.
#include <stdlib.h>

#ifdef __PROSPERO__
#include <ps5platform/kernel.h>
#include <ps5platform/shm.h>
#endif

#include "platform.h"
#include "ps5_int.h"

enum { STACK_SLOTS = 8192 };
#define STACK_CLOSED (1u << 31)
typedef struct {
    uint64_t base;
    size_t size;
    int64_t *direct;
    unsigned users;
} NativeStack;

static NativeStack stacks[STACK_SLOTS];
static PlatMutex stacks_lock = PLAT_MUTEX_INIT;
static unsigned stack_limit;
static uint64_t stack_lo = UINT64_MAX, stack_hi, stack_backed, stack_peak;

static int stack_back(NativeStack *s, uint64_t base, size_t off, uint32_t tid, int private_mapping) {
    int64_t *unit = &s->direct[off / PS5_UNIT];
    const int64_t owner = -2 - (int64_t)tid;
    for (unsigned spins = 0;; ++spins) {
        int64_t state = __atomic_load_n(unit, __ATOMIC_ACQUIRE);
        if (state >= 0) return 2;
        if (state == owner) return 0;
        if (state == -1 && __atomic_compare_exchange_n(unit, &state, owner, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE))
            break;
        if (spins < 128) plat_pause();
        else plat_yield();
    }
    int64_t start;
    if (ps5_map_zeroed(base + off, PS5_UNIT, sceKernelGetDirectMemorySize(), &start, private_mapping)) {
        __atomic_store_n(unit, -1, __ATOMIC_RELEASE);
        return 0;
    }
    __atomic_store_n(unit, start, __ATOMIC_RELEASE);
    const uint64_t bytes = __atomic_add_fetch(&stack_backed, PS5_UNIT, __ATOMIC_RELAXED);
    uint64_t peak = __atomic_load_n(&stack_peak, __ATOMIC_RELAXED);
    while (bytes > peak && !__atomic_compare_exchange_n(&stack_peak, &peak, bytes, 1, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {}
    return 1;
}

void *ps5_stack_new(size_t size) {
    if (size <= PS5_UNIT || size % PS5_UNIT) return NULL;
    void *base = NULL;
    if (sceKernelReserveVirtualRange(&base, size, 0, PS5_UNIT) || !base) return NULL;
    const size_t units = size / PS5_UNIT;
    int64_t *direct = malloc(units * sizeof *direct);
    if (direct) {
        for (size_t i = 0; i < units; ++i) direct[i] = -1;
        plat_mutex_lock(&stacks_lock);
        for (unsigned i = 0; i < STACK_SLOTS; ++i) {
            NativeStack *s = &stacks[i];
            if (s->base) continue;
            const uint64_t at = (uintptr_t)base;
            s->direct = direct;
            if (!stack_back(s, at, size - PS5_UNIT, 0, 1)) break;
            __atomic_store_n(&s->size, size, __ATOMIC_RELAXED);
            __atomic_store_n(&s->users, 0, __ATOMIC_RELAXED);
            if (stack_lo > at) __atomic_store_n(&stack_lo, at, __ATOMIC_RELAXED);
            if (stack_hi < at + size) __atomic_store_n(&stack_hi, at + size, __ATOMIC_RELAXED);
            __atomic_store_n(&s->base, at, __ATOMIC_RELEASE);
            if (i >= stack_limit) __atomic_store_n(&stack_limit, i + 1, __ATOMIC_RELEASE);
            plat_mutex_unlock(&stacks_lock);
            return base;
        }
        plat_mutex_unlock(&stacks_lock);
        free(direct);
    }
    sceKernelMunmap(base, size);
    return NULL;
}

// Take a reference before touching the unit list. A closed slot retains its metadata until all references leave.
static NativeStack *stack_find(uint64_t addr, uint64_t end, uint64_t *base, size_t *size) {
    *size = 0;
    if (end <= __atomic_load_n(&stack_lo, __ATOMIC_RELAXED) ||
        addr >= __atomic_load_n(&stack_hi, __ATOMIC_RELAXED)) return NULL;
    for (unsigned i = 0, n = __atomic_load_n(&stack_limit, __ATOMIC_ACQUIRE); i < n; ++i) {
        NativeStack *s = &stacks[i];
        const uint64_t at = __atomic_load_n(&s->base, __ATOMIC_ACQUIRE);
        const size_t len = __atomic_load_n(&s->size, __ATOMIC_RELAXED);
        if (!at || !len || end <= at || addr >= at + len) continue;
        *size = len;
        unsigned users = __atomic_load_n(&s->users, __ATOMIC_ACQUIRE);
        while (!(users & STACK_CLOSED)) {
            if (!__atomic_compare_exchange_n(&s->users, &users, users + 1, 1, __ATOMIC_ACQUIRE, __ATOMIC_RELAXED))
                continue;
            if (__atomic_load_n(&s->base, __ATOMIC_ACQUIRE) == at &&
                __atomic_load_n(&s->size, __ATOMIC_RELAXED) == len) {
                *base = at, *size = len;
                return s;
            }
            __atomic_fetch_sub(&s->users, 1, __ATOMIC_RELEASE);
            break;
        }
    }
    return NULL;
}

int ps5_stack_fault(uint64_t addr, int access, uint32_t tid) {
    uint64_t base;
    size_t size;
    if (access == 8 || addr == UINT64_MAX) return 0;
    NativeStack *s = stack_find(addr, addr + 1, &base, &size);
    if (!s) return 0;
    const size_t off = (size_t)(addr - base) & ~(PS5_UNIT - 1);
    const int ok = off ? stack_back(s, base, off, tid, 0) : 0;
    __atomic_fetch_sub(&s->users, 1, __ATOMIC_RELEASE);
    return ok;
}

int ps5_stack_preback(uint64_t addr, size_t bytes, uint32_t tid) {
    if (!bytes) return 1;
    if (bytes > UINT64_MAX - addr) return 0;
    uint64_t base;
    size_t size;
    const uint64_t end = addr + bytes;
    NativeStack *s = stack_find(addr, end, &base, &size);
    if (!s) return !size;
    int ok = addr >= base + PS5_UNIT && end <= base + size;
    for (size_t off = (size_t)(addr - base) & ~(PS5_UNIT - 1); ok && base + off < end; off += PS5_UNIT)
        ok = stack_back(s, base, off, tid, 0) != 0;
    __atomic_fetch_sub(&s->users, 1, __ATOMIC_RELEASE);
    return ok;
}

void ps5_stack_free(void *base, size_t size) {
    if (!base) return;
    int ok = 0;
    plat_mutex_lock(&stacks_lock);
    for (unsigned i = 0; i < stack_limit; ++i) {
        NativeStack *s = &stacks[i];
        if (s->base != (uintptr_t)base || (__atomic_load_n(&s->users, __ATOMIC_RELAXED) & STACK_CLOSED)) continue;
        __atomic_fetch_or(&s->users, STACK_CLOSED, __ATOMIC_ACQ_REL);
        while (__atomic_load_n(&s->users, __ATOMIC_ACQUIRE) != STACK_CLOSED) plat_sleep_ns(50000);
        if (size != s->size || sceKernelMunmap(base, size)) break;
        __atomic_store_n(&s->size, 0, __ATOMIC_RELEASE);
        ok = 1;
        for (size_t unit = 1; unit < size / PS5_UNIT; ++unit) {
            if (s->direct[unit] < 0) continue;
            if (!sceKernelReleaseDirectMemory(s->direct[unit], PS5_UNIT)) {
                __atomic_fetch_sub(&stack_backed, PS5_UNIT, __ATOMIC_RELAXED);
                s->direct[unit] = -1;
            } else ok = 0;
        }
        // A failed release poisons the slot and preserves the direct-memory handles for diagnosis.
        if (!ok) break;
        __atomic_store_n(&s->base, 0, __ATOMIC_RELEASE);
        free(s->direct);
        unsigned end = stack_limit;
        while (end && !stacks[end - 1].base) --end;
        __atomic_store_n(&stack_limit, end, __ATOMIC_RELEASE);
        break;
    }
    plat_mutex_unlock(&stacks_lock);
#ifdef __PROSPERO__
    static const char message[] = "PS5: could not reclaim a native stack; entry poisoned\n";
    if (!ok) ps5_klog_write(message, sizeof message - 1);
#else
    (void)ok;
#endif
}

uint64_t ps5_stack_backed_bytes(void) { return __atomic_load_n(&stack_backed, __ATOMIC_RELAXED); }
uint64_t ps5_stack_peak_bytes(void) { return __atomic_load_n(&stack_peak, __ATOMIC_RELAXED); }
