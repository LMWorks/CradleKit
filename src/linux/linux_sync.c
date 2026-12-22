// SPDX-License-Identifier: GPL-3.0-or-later
// From Orbitals runtime/platform/linux_sync.c @ c7036a4 (+ working tree of 2026-11-29), DKB Recomp runtime/platform/linux.c @ 465a0f1 and Hookshot @ d01e064e (counted condition variables); base TotK Recomp (MIT).
// Linux implementation of platform.h, time, locks and condition variables (the parts: linux_int.h).
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <errno.h>
#include <limits.h>
#include <linux/futex.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#include "platform.h"
#include "linux_int.h"

// ---- time

uint64_t plat_now_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000u + (uint64_t)t.tv_nsec;
}

uint64_t plat_counter(void) { return plat_now_ns(); }
uint64_t plat_counter_hz(void) { return 1000000000u; }

// The timer slack (50 us by default) is how late the kernel may wake a sleeping thread to batch wakeups. New threads
// inherit it from the thread that creates them.
void plat_timer_1ms(void) { prctl(PR_SET_TIMERSLACK, 1000ul, 0, 0, 0); }
const char *plat_console_hide(void) { return NULL; }

// clock_nanosleep wakes within the timer slack (50 us by default) of its deadline; the last PLAT_SPIN_NS are spent
// yielding so the deadline is met closely, as on Windows.
#define PLAT_SPIN_NS 100000u

void plat_sleep_ns(uint64_t ns) {
    uint64_t now = plat_now_ns();
    uint64_t end = ns > UINT64_MAX - now ? UINT64_MAX : now + ns;
    if (ns > PLAT_SPIN_NS) {
        uint64_t at = end - PLAT_SPIN_NS;
        struct timespec ts = {(time_t)(at / 1000000000u), (long)(at % 1000000000u)};
        while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, NULL) == EINTR) {}
    }
    while (plat_now_ns() < end) sched_yield();
}

void plat_wait_ns(uint64_t ns) {
    struct timespec ts = {(time_t)(ns / 1000000000u), (long)(ns % 1000000000u)};
    while (nanosleep(&ts, &ts) == -1 && errno == EINTR) {}
}

void plat_sleep_ms(uint32_t ms) {
    struct timespec ts = {(time_t)(ms / 1000), (long)(ms % 1000) * 1000000};
    while (nanosleep(&ts, &ts) == -1 && errno == EINTR) {}
}

// ---- locks: a reader-writer lock in one 32-bit word, zero when free.
// bit 31: a writer holds it; bit 30: some thread sleeps on the word; bits 0-29: readers holding it.
// A thread that cannot take the lock sets the sleeper bit and waits on the futex; every release that finds the bit
// clears it and wakes all sleepers, which retry (and set it again if they still cannot get in). Readers do not enter
// while the sleeper bit is set, so a waiting writer is not starved by a stream of readers. The bit goes in the write
// that frees the lock: another thread may take the lock and free its memory right after, so a release never writes the
// word again (the wake only names its address).

#define LK_W 0x80000000u
#define LK_S 0x40000000u
#define LK_R 0x3fffffffu
#define LK_SPINS 64

static long futex(volatile uint32_t *w, int op, uint32_t val, const struct timespec *ts) {
    return syscall(SYS_futex, w, op | FUTEX_PRIVATE_FLAG, val, ts, NULL, 0);
}

static inline volatile uint32_t *lk(PlatMutex *m) { return (volatile uint32_t *)&m->p; }

// Sets the sleeper bit on s and sleeps while the word still equals the result.
static void lk_sleep(volatile uint32_t *w, uint32_t s) {
    if (!(s & LK_S) && !__atomic_compare_exchange_n(w, &s, s | LK_S, 0, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) return;
    futex(w, FUTEX_WAIT, s | LK_S, NULL);
}

void plat_mutex_init(PlatMutex *m) { m->p = 0; }

int plat_mutex_trylock(PlatMutex *m) {
    volatile uint32_t *w = lk(m);
    uint32_t s = __atomic_load_n(w, __ATOMIC_RELAXED);
    while (!(s & (LK_W | LK_R)))
        if (__atomic_compare_exchange_n(w, &s, s | LK_W, 1, __ATOMIC_ACQUIRE, __ATOMIC_RELAXED)) return 1;
    return 0;
}

// <env_prefix>LOCK_PROF=1: time from finding a lock taken to getting it, per lock, for plat_lock_report (which locks the
// replay waits on: its recording spent 25-30 % of its wall time off the CPU, rt-k0/rt-k1). Off: one load per contention.
// Also how long a holder kept a lock that some thread slept waiting for, per the holder's caller: the waits name who
// waited, not which section to shorten (shadow_lock's ~1 ms waits at the fence, aq-on2, 06/11/2026).
#define LP_N 512
typedef struct { volatile uintptr_t a, ra, lk; volatile int64_t ns, n; } LpEnt;   // a: key of (lock, caller)
static LpEnt lp[LP_N], lp_hold[LP_N];
static int lp_on = -1;   // -1 until the switch is read (at load, below); 0 off, 1 on

// The locks this thread holds exclusively since <env_prefix>LOCK_PROF found its first contention, with when and by whom.
#define LH_DEPTH 16
static __thread struct { const void *m; uintptr_t ra; uint64_t t; } lh[LH_DEPTH];
static __thread int nlh;

static void lp_read_switch(void) {
    const char *e = lx_env("LOCK_PROF");
    __atomic_store_n(&lp_on, e && *e && *e != '0', __ATOMIC_RELAXED);
}

// The switch is read when the program is loaded (plat_config is a constant, readable before main), so every lock
// after that knows at once whether it takes the profiler's path or DKB Recomp's plain one.
__attribute__((constructor)) static void lp_init(void) { lp_read_switch(); }

static uint64_t lp_begin(void) {
    if (lp_on < 0) lp_read_switch();
    return lp_on ? plat_now_ns() : 0;
}

static void lp_add(LpEnt *lp, const void *m, uint64_t t0, uintptr_t ra) {
    uintptr_t a = (uintptr_t)m, key = a ^ ra * 0x9E3779B97F4A7C15ull;
    uint64_t d = plat_now_ns() - t0;
    for (uint32_t i = (uint32_t)((key >> 3) * 0x9E3779B1u) % LP_N, k = 0; k < LP_N; k++, i = (i + 1) % LP_N) {
        uintptr_t cur = __atomic_load_n(&lp[i].a, __ATOMIC_RELAXED);
        if (!cur && __atomic_compare_exchange_n(&lp[i].a, &cur, key, 0, __ATOMIC_RELAXED, __ATOMIC_RELAXED))
            cur = key, lp[i].ra = ra, lp[i].lk = a;
        if (cur == key && lp[i].ra == ra) {
            __atomic_fetch_add(&lp[i].ns, (int64_t)d, __ATOMIC_RELAXED), __atomic_fetch_add(&lp[i].n, 1, __ATOMIC_RELAXED);
            return;
        }
    }
}

static void lh_push(const void *m, uintptr_t ra) {
    if (nlh == LH_DEPTH) memmove(lh, lh + 1, sizeof lh - sizeof *lh), nlh--;   // one released by another thread
    lh[nlh].m = m, lh[nlh].ra = ra, lh[nlh++].t = plat_now_ns();
}

static void lh_pop(const void *m, int slept) {
    for (int i = nlh - 1; i >= 0; i--)
        if (lh[i].m == m) {
            if (slept) lp_add(lp_hold, m, lh[i].t, lh[i].ra);
            lh[i] = lh[--nlh];
            return;
        }
}

int plat_lock_report(int holds, char *buf, int size) {
    if (lp_on <= 0) return 0;
    LpEnt *t = holds ? lp_hold : lp;
    int k = 0;
    for (int top = 0; top < 10; top++) {   // the ten longest waits since the last report, then reset
        int best = -1;
        for (int i = 0; i < LP_N; i++)
            if (t[i].a && t[i].ns > 0 && (best < 0 || t[i].ns > t[best].ns)) best = i;
        if (best < 0) break;
        if (k < size)
            k += snprintf(buf + k, (size_t)(size - k), "%s exe+%#lx from exe+%#lx %.1f ms (%lld)", top ? ";" : "",
                          (unsigned long)(t[best].lk - plat_exe_base()), (unsigned long)(t[best].ra - plat_exe_base()),
                          t[best].ns / 1e6, (long long)t[best].n);
        t[best].ns = -t[best].ns;   // taken; restored to zero below
    }
    for (int i = 0; i < LP_N; i++) t[i].ns = 0, t[i].n = 0;
    return k < size ? k : size > 0 ? size - 1 : 0;
}

// The lock with the profiler (Orbitals): a contended acquire records its wait under (lock, ra).
static __attribute__((noinline)) void lock_at(PlatMutex *m, uintptr_t ra) {
    volatile uint32_t *w = lk(m);
    uint64_t t0 = 0;
    for (int spin = 0;; spin++) {
        uint32_t s = __atomic_load_n(w, __ATOMIC_RELAXED);
        if (!(s & (LK_W | LK_R))) {
            if (__atomic_compare_exchange_n(w, &s, s | LK_W, 1, __ATOMIC_ACQUIRE, __ATOMIC_RELAXED)) {
                if (t0) lp_add(lp, m, t0, ra);
                if (lp_on > 0) lh_push(m, ra);
                return;
            }
            continue;
        }
        if (!spin) t0 = lp_begin();
        if (spin < LK_SPINS) plat_pause();
        else lk_sleep(w, s);
    }
}

// Every exclusive acquire comes here (common.c's plat_rmutex_lock passes its own caller). With the profiler off, the
// path of every lock in play, it is DKB Recomp's loop with nothing else in it.
void plat_mutex_lock_from(PlatMutex *m, uintptr_t ra) {
    if (__builtin_expect(__atomic_load_n(&lp_on, __ATOMIC_RELAXED) > 0, 0)) {
        lock_at(m, ra);
        return;
    }
    volatile uint32_t *w = lk(m);
    for (int spin = 0;; spin++) {
        uint32_t s = __atomic_load_n(w, __ATOMIC_RELAXED);
        if (!(s & (LK_W | LK_R))) {
            if (__atomic_compare_exchange_n(w, &s, s | LK_W, 1, __ATOMIC_ACQUIRE, __ATOMIC_RELAXED)) return;
            continue;
        }
        if (spin < LK_SPINS) plat_pause();
        else lk_sleep(w, s);
    }
}

void plat_mutex_lock(PlatMutex *m) { plat_mutex_lock_from(m, (uintptr_t)__builtin_return_address(0)); }

void plat_mutex_unlock(PlatMutex *m) {
    volatile uint32_t *w = lk(m);
    uint32_t s = __atomic_fetch_and(w, ~(LK_W | LK_S), __ATOMIC_RELEASE);
    if (lp_on > 0) lh_pop(m, (s & LK_S) != 0);
    if (s & LK_S) futex(w, FUTEX_WAKE, INT_MAX, NULL);
}

int plat_mutex_trylock_shared(PlatMutex *m) {
    volatile uint32_t *w = lk(m);
    uint32_t s = __atomic_load_n(w, __ATOMIC_RELAXED);
    while (!(s & (LK_W | LK_S)))
        if (__atomic_compare_exchange_n(w, &s, s + 1, 1, __ATOMIC_ACQUIRE, __ATOMIC_RELAXED)) return 1;
    return 0;
}

void plat_mutex_lock_shared(PlatMutex *m) {
    volatile uint32_t *w = lk(m);
    int prof = __atomic_load_n(&lp_on, __ATOMIC_RELAXED) > 0;
    uint64_t t0 = 0;
    for (int spin = 0;; spin++) {
        uint32_t s = __atomic_load_n(w, __ATOMIC_RELAXED);
        if (!(s & (LK_W | LK_S))) {
            if (__atomic_compare_exchange_n(w, &s, s + 1, 1, __ATOMIC_ACQUIRE, __ATOMIC_RELAXED)) {
                if (t0) lp_add(lp, m, t0, (uintptr_t)__builtin_return_address(0));
                return;
            }
            continue;
        }
        if (prof && !spin) t0 = lp_begin();
        if (spin < LK_SPINS) plat_pause();
        else lk_sleep(w, s);
    }
}

void plat_mutex_unlock_shared(PlatMutex *m) {
    volatile uint32_t *w = lk(m);
    uint32_t s = __atomic_load_n(w, __ATOMIC_RELAXED), left;
    do left = (s & LK_R) == 1 ? 0 : s - 1;   // the last reader clears the sleeper bit too
    while (!__atomic_compare_exchange_n(w, &s, left, 1, __ATOMIC_RELEASE, __ATOMIC_RELAXED));
    if (!left && (s & LK_S)) futex(w, FUTEX_WAKE, INT_MAX, NULL);
}

// ---- condition variables: a sequence number in the first 32 bits and the count of waiting threads in the second. A
// waiter reads the number before releasing the lock and sleeps only while it is unchanged, so a signal between the
// release and the sleep is not lost. A signal skips the futex system call when nobody waits, as Hookshot's
// WakeConditionVariable and cv_wait do (Hookshot, host/posix/win32_posix.c). Every access is sequentially consistent:
// a signal that reads no waiter came, in that one order, before the waiter counted itself, so either the waiter read
// the number after the signal's increment (the signal came before the wait, which the caller's predicate under the
// lock covers) or the futex wait finds the number changed and returns at once. Nothing is lost.

_Static_assert(sizeof(PlatCond) >= 2 * sizeof(uint32_t), "PlatCond holds the sequence number and the waiter count");
static inline volatile uint32_t *cv(PlatCond *c) { return (volatile uint32_t *)&c->p; }
static inline volatile uint32_t *cv_waiters(PlatCond *c) { return (volatile uint32_t *)&c->p + 1; }

void plat_cond_init(PlatCond *c) { c->p = 0; }

void plat_cond_wait(PlatCond *c, PlatMutex *m) {
    uint32_t seq = __atomic_load_n(cv(c), __ATOMIC_SEQ_CST);
    __atomic_add_fetch(cv_waiters(c), 1, __ATOMIC_SEQ_CST);
    plat_mutex_unlock(m);
    futex(cv(c), FUTEX_WAIT, seq, NULL);
    __atomic_sub_fetch(cv_waiters(c), 1, __ATOMIC_SEQ_CST);
    plat_mutex_lock_from(m, (uintptr_t)__builtin_return_address(0));
}

int plat_cond_wait_ns(PlatCond *c, PlatMutex *m, uint64_t ns) {
    uint32_t seq = __atomic_load_n(cv(c), __ATOMIC_SEQ_CST);
    struct timespec ts = {(time_t)(ns / 1000000000u), (long)(ns % 1000000000u)};
    __atomic_add_fetch(cv_waiters(c), 1, __ATOMIC_SEQ_CST);
    plat_mutex_unlock(m);
    long r = futex(cv(c), FUTEX_WAIT, seq, &ts);
    int timed_out = r == -1 && errno == ETIMEDOUT;
    __atomic_sub_fetch(cv_waiters(c), 1, __ATOMIC_SEQ_CST);
    plat_mutex_lock_from(m, (uintptr_t)__builtin_return_address(0));
    return !timed_out;
}

void plat_cond_signal(PlatCond *c) {
    __atomic_add_fetch(cv(c), 1, __ATOMIC_SEQ_CST);
    if (__atomic_load_n(cv_waiters(c), __ATOMIC_SEQ_CST)) futex(cv(c), FUTEX_WAKE, 1, NULL);
}

void plat_cond_broadcast(PlatCond *c) {
    __atomic_add_fetch(cv(c), 1, __ATOMIC_SEQ_CST);
    if (__atomic_load_n(cv_waiters(c), __ATOMIC_SEQ_CST)) futex(cv(c), FUTEX_WAKE, INT_MAX, NULL);
}
