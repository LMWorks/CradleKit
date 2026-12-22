// SPDX-License-Identifier: GPL-3.0-or-later
// Sources: Orbitals runtime/platform/ps5_sync.c @ c7036a4 + working tree of 2026-11-29 and DKB Recomp runtime/platform/ps5.c @ 465a0f1 (GPL-3.0-or-later); the waiter count after Hookshot @ d01e064e host/posix/win32_posix.c (GPL-3.0-or-later).
// PS5 implementation of platform.h, time, locks and condition variables (the parts: ps5_int.h). The lock word and
// the lock profiler are darwin_sync.c's (linux_sync.c's), on FreeBSD's _umtx_op instead of a futex; the clock is the
// time-stamp counter, as DKB Recomp's PS5 port reads it.
#define _BSD_SOURCE
#include <errno.h>
#include <limits.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>
#include <sys/umtx.h>
#include <time.h>

#include <ps5platform/kernel.h>

#include "platform.h"
#include "ps5_fault_sync.h"
#include "ps5_int.h"
#include "ps5_cpu_profile.h"

int _umtx_op(void *obj, int op, u_long val, void *uaddr, void *uaddr2);

// ---- time. clock_gettime is a system call on the console, about 875 ns a read (rdtsc: 11 ns), and every guest
// counter read (rt_ticks), lock wait and timing of the runtime reads this clock. Zen 2's counter is invariant and shared
// by the cores; its rate is the one the kernel reports (sceKernelGetTscFrequency). tsc_state: 0 not set up, 1 being
// set up, 2 ready, 3 clock_gettime (no usable rate, or <env_prefix>PS5_CLOCK=syscall in env.txt, which ps5_sys.c's
// start reads after the first reads). The first read sets it up, against CLOCK_MONOTONIC.
static int tsc_state;
static uint64_t tsc_base, tsc_ns_base, tsc_mult;   // ns = tsc_ns_base + ((tsc - tsc_base) * tsc_mult >> 32)

static uint64_t mono_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000u + (uint64_t)t.tv_nsec;
}

static void tsc_setup(void) {
    int st = 0;
    if (__atomic_compare_exchange_n(&tsc_state, &st, 1, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
        uint64_t hz = sceKernelGetTscFrequency();
        if (hz < 100000000u || hz > 10000000000ull) {   // no usable rate: clock_gettime
            __atomic_store_n(&tsc_state, 3, __ATOMIC_RELEASE);
            return;
        }
        tsc_mult = (uint64_t)(((unsigned __int128)1000000000u << 32) / hz);
        tsc_ns_base = mono_ns();
        tsc_base = __builtin_ia32_rdtsc();
        __atomic_store_n(&tsc_state, 2, __ATOMIC_RELEASE);
        return;
    }
    while (__atomic_load_n(&tsc_state, __ATOMIC_ACQUIRE) == 1) __builtin_ia32_pause();
}

void ps5_clock_syscall(void) { __atomic_store_n(&tsc_state, 3, __ATOMIC_RELEASE); }
int ps5_clock_tsc(void) { return __atomic_load_n(&tsc_state, __ATOMIC_ACQUIRE) == 2; }

uint64_t plat_now_ns(void) {
    int st = __atomic_load_n(&tsc_state, __ATOMIC_ACQUIRE);
    if (st != 2) {
        if (st == 3) return mono_ns();
        tsc_setup();
        if (__atomic_load_n(&tsc_state, __ATOMIC_ACQUIRE) != 2) return mono_ns();
    }
    uint64_t d = __builtin_ia32_rdtsc() - tsc_base;
    return tsc_ns_base + (uint64_t)(((unsigned __int128)d * tsc_mult) >> 32);
}

uint64_t plat_counter(void) { return plat_now_ns(); }
uint64_t plat_counter_hz(void) { return 1000000000u; }
void plat_timer_1ms(void) {}   // FreeBSD's timed waits already wake within tens of microseconds
const char *plat_console_hide(void) { return NULL; }   // no console window

#define PLAT_SPIN_NS 100000u

void plat_sleep_ns(uint64_t ns) {
    uint64_t now = plat_now_ns();
    uint64_t end = ns > UINT64_MAX - now ? UINT64_MAX : now + ns;
    if (ns > PLAT_SPIN_NS) {
        // (relative: the clock above and CLOCK_MONOTONIC share no epoch once the counter is in use. DKB slept to an
        // absolute CLOCK_MONOTONIC time computed from this clock, which drifts from it by the counter's rate error)
        uint64_t rel = ns - PLAT_SPIN_NS;
        struct timespec ts = {(time_t)(rel / 1000000000u), (long)(rel % 1000000000u)};
        const unsigned previous = ps5_cpu_enter(PS5_CPU_WAIT);
        while (nanosleep(&ts, &ts) == -1 && errno == EINTR) {}
        ps5_cpu_leave(previous);
    }
    while (plat_now_ns() < end) sched_yield();
}

void plat_wait_ns(uint64_t ns) {
    struct timespec ts = {(time_t)(ns / 1000000000u), (long)(ns % 1000000000u)};
    const unsigned previous = ps5_cpu_enter(PS5_CPU_WAIT);
    while (nanosleep(&ts, &ts) == -1 && errno == EINTR) {}
    ps5_cpu_leave(previous);
}

void plat_sleep_ms(uint32_t ms) {
    struct timespec ts = {(time_t)(ms / 1000), (long)(ms % 1000) * 1000000};
    const unsigned previous = ps5_cpu_enter(PS5_CPU_WAIT);
    while (nanosleep(&ts, &ts) == -1 && errno == EINTR) {}
    ps5_cpu_leave(previous);
}

// ---- locks: a reader-writer lock in one 32-bit word, zero when free (darwin_sync.c's).
// bit 31: a writer holds it; bit 30: some thread sleeps on the word; bits 0-29: readers holding it.
// The write that frees the lock clears bit 30 too: another thread may take the lock and free its memory right after, so
// a release never writes the word again (the wake only names its address).

#define LK_W 0x80000000u
#define LK_S 0x40000000u
#define LK_R 0x3fffffffu
#define LK_SPINS 64

// FreeBSD's futex: sleeps while the 4 bytes at w equal value (process-private). 0 when woken or the word had changed.
static inline int umtx_wait_raw(volatile uint32_t *w, uint32_t value, const struct timespec *ts) {
    return _umtx_op((void *)w, UMTX_OP_WAIT_UINT_PRIVATE, value,
                    ts ? (void *)(uintptr_t)sizeof *ts : NULL, (void *)ts);
}

static int umtx_wait(volatile uint32_t *w, uint32_t value, const struct timespec *ts) {
    const unsigned previous = ps5_cpu_enter(PS5_CPU_WAIT);
    const int result = umtx_wait_raw(w, value, ts);
    if (previous) {
        const int saved_errno = errno;
        ps5_cpu_leave(previous);
        errno = saved_errno;
    }
    return result;
}

static void sync_wait(volatile uint32_t *w, uint32_t value) { umtx_wait(w, value, NULL); }

// 0 when it timed out.
static int sync_wait_ns(volatile uint32_t *w, uint32_t value, uint64_t ns) {
    if (!ns) return 0;
    struct timespec ts = {(time_t)(ns / 1000000000u), (long)(ns % 1000000000u)};
    return !(umtx_wait(w, value, &ts) == -1 && errno == ETIMEDOUT);
}

static void sync_wake_all(volatile uint32_t *w) { _umtx_op((void *)w, UMTX_OP_WAKE_PRIVATE, INT_MAX, NULL, NULL); }
static void sync_wake_one(volatile uint32_t *w) { _umtx_op((void *)w, UMTX_OP_WAKE_PRIVATE, 1, NULL, NULL); }

static inline volatile uint32_t *lk(PlatMutex *m) { return (volatile uint32_t *)&m->p; }

// Sets the sleeper bit on s and sleeps while the word still equals the result.
static inline __attribute__((always_inline)) void lk_sleep(volatile uint32_t *w, uint32_t s, int profile) {
    if (!(s & LK_S) && !__atomic_compare_exchange_n(w, &s, s | LK_S, 0, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) return;
    if (profile) sync_wait(w, s | LK_S);
    else umtx_wait_raw(w, s | LK_S, NULL);
}

void plat_mutex_init(PlatMutex *m) { m->p = 0; }

int plat_mutex_trylock(PlatMutex *m) {
    volatile uint32_t *w = lk(m);
    uint32_t s = __atomic_load_n(w, __ATOMIC_RELAXED);
    while (!(s & (LK_W | LK_R)))
        if (__atomic_compare_exchange_n(w, &s, s | LK_W, 1, __ATOMIC_ACQUIRE, __ATOMIC_RELAXED)) return 1;
    return 0;
}

// <env_prefix>LOCK_PROF=1: time from finding a lock taken to getting it, per lock and caller, and how long a holder kept
// a lock some thread slept on (darwin_sync.c). Off: one load per contention.
#define LP_N 512
typedef struct { volatile uintptr_t a, ra, lk; volatile int64_t ns, n; } LpEnt;   // a: key of (lock, caller)
static LpEnt lp[LP_N], lp_hold[LP_N];
static int lp_on = -1;

#define LH_DEPTH 16
static __thread struct { const void *m; uintptr_t ra; uint64_t t; } lh[LH_DEPTH];
static __thread int nlh;

static uint64_t lp_begin(void) {
    if (lp_on < 0) {
        const char *e = ps5_getenv("LOCK_PROF");
        lp_on = e && *e && *e != '0';
    }
    return lp_on ? plat_now_ns() : 0;
}

static void lp_add(LpEnt *t, const void *m, uint64_t t0, uintptr_t ra) {
    uintptr_t a = (uintptr_t)m, key = a ^ ra * 0x9E3779B97F4A7C15ull;
    uint64_t d = plat_now_ns() - t0;
    for (uint32_t i = (uint32_t)((key >> 3) * 0x9E3779B1u) % LP_N, k = 0; k < LP_N; k++, i = (i + 1) % LP_N) {
        uintptr_t cur = __atomic_load_n(&t[i].a, __ATOMIC_RELAXED);
        if (!cur && __atomic_compare_exchange_n(&t[i].a, &cur, key, 0, __ATOMIC_RELAXED, __ATOMIC_RELAXED))
            cur = key, t[i].ra = ra, t[i].lk = a;
        if (cur == key && t[i].ra == ra) {
            __atomic_fetch_add(&t[i].ns, (int64_t)d, __ATOMIC_RELAXED), __atomic_fetch_add(&t[i].n, 1, __ATOMIC_RELAXED);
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
    LpEnt *t = holds ? lp_hold : lp;
    int k = 0;
    for (int top = 0; top < 10; top++) {   // the ten longest waits since the last report, then reset
        int best = -1;
        for (int i = 0; i < LP_N; i++)
            if (t[i].a && t[i].ns > 0 && (best < 0 || t[i].ns > t[best].ns)) best = i;
        if (best < 0) break;
        if (k < size) {
            int n = snprintf(buf + k, (size_t)(size - k), "%s exe+%#lx from exe+%#lx %.1f ms (%lld)", top ? ";" : "",
                             (unsigned long)(t[best].lk - plat_exe_base()), (unsigned long)(t[best].ra - plat_exe_base()),
                             t[best].ns / 1e6, (long long)t[best].n);
            if (n > 0) k += n < size - k ? n : size - k - 1;
        }
        t[best].ns = -t[best].ns;   // taken; restored to zero below
    }
    for (int i = 0; i < LP_N; i++) t[i].ns = 0, t[i].n = 0;
    return k;
}

static inline __attribute__((always_inline)) void lock_at(PlatMutex *m, uintptr_t ra, int profile) {
    volatile uint32_t *w = lk(m);
    uint64_t t0 = 0;
    for (int spin = 0;; spin++) {
        uint32_t s = __atomic_load_n(w, __ATOMIC_RELAXED);
        if (!(s & (LK_W | LK_R))) {
            if (__atomic_compare_exchange_n(w, &s, s | LK_W, 1, __ATOMIC_ACQUIRE, __ATOMIC_RELAXED)) {
                if (profile && t0) lp_add(lp, m, t0, ra);
                if (profile && lp_on > 0) lh_push(m, ra);
                return;
            }
            continue;
        }
        if (profile && !spin) t0 = lp_begin();
        if (spin < LK_SPINS) plat_pause();
        else lk_sleep(w, s, profile);
    }
}

void plat_mutex_lock(PlatMutex *m) { lock_at(m, (uintptr_t)__builtin_return_address(0), 1); }
void plat_mutex_lock_from(PlatMutex *m, uintptr_t ra) { lock_at(m, ra, 1); }
void ps5_fault_mutex_lock(PlatMutex *m) { lock_at(m, 0, 0); }

static inline __attribute__((always_inline)) void unlock(PlatMutex *m, int profile) {
    volatile uint32_t *w = lk(m);
    uint32_t s = __atomic_fetch_and(w, ~(LK_W | LK_S), __ATOMIC_RELEASE);
    if (profile && lp_on > 0) lh_pop(m, (s & LK_S) != 0);
    if (s & LK_S) sync_wake_all(w);
}

void plat_mutex_unlock(PlatMutex *m) { unlock(m, 1); }
void ps5_fault_mutex_unlock(PlatMutex *m) { unlock(m, 0); }

int plat_mutex_trylock_shared(PlatMutex *m) {
    volatile uint32_t *w = lk(m);
    uint32_t s = __atomic_load_n(w, __ATOMIC_RELAXED);
    while (!(s & (LK_W | LK_S)))
        if (__atomic_compare_exchange_n(w, &s, s + 1, 1, __ATOMIC_ACQUIRE, __ATOMIC_RELAXED)) return 1;
    return 0;
}

void plat_mutex_lock_shared(PlatMutex *m) {
    volatile uint32_t *w = lk(m);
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
        if (!spin) t0 = lp_begin();
        if (spin < LK_SPINS) plat_pause();
        else lk_sleep(w, s, 1);
    }
}

void plat_mutex_unlock_shared(PlatMutex *m) {
    volatile uint32_t *w = lk(m);
    uint32_t s = __atomic_load_n(w, __ATOMIC_RELAXED), left;
    do left = (s & LK_R) == 1 ? 0 : s - 1;   // the last reader clears the sleeper bit too
    while (!__atomic_compare_exchange_n(w, &s, left, 1, __ATOMIC_RELEASE, __ATOMIC_RELAXED));
    if (!left && (s & LK_S)) sync_wake_all(w);
}

// ---- condition variables: a sequence number in the first 32 bits and the count of waiters in the next 32. A waiter
// reads the number before releasing the lock and sleeps only while it is unchanged, so a signal between the release
// and the sleep is not lost. The count spares a signal with nobody waiting its wake call: a system call costs about a
// microsecond on the console (DKB's PS5 port keeps the same count; the method is Hookshot's win32_posix.c).

_Static_assert(sizeof(PlatCond) >= 2 * sizeof(uint32_t), "PlatCond holds the sequence number and the waiter count");
static inline volatile uint32_t *cv(PlatCond *c) { return (volatile uint32_t *)&c->p; }
static inline volatile uint32_t *cv_waiters(PlatCond *c) { return (volatile uint32_t *)&c->p + 1; }

void plat_cond_init(PlatCond *c) { c->p = 0; }

void plat_cond_wait(PlatCond *c, PlatMutex *m) {
    uint32_t seq = __atomic_load_n(cv(c), __ATOMIC_SEQ_CST);
    __atomic_add_fetch(cv_waiters(c), 1, __ATOMIC_SEQ_CST);
    plat_mutex_unlock(m);
    sync_wait(cv(c), seq);
    __atomic_sub_fetch(cv_waiters(c), 1, __ATOMIC_SEQ_CST);
    plat_mutex_lock(m);
}

int plat_cond_wait_ns(PlatCond *c, PlatMutex *m, uint64_t ns) {
    uint32_t seq = __atomic_load_n(cv(c), __ATOMIC_SEQ_CST);
    __atomic_add_fetch(cv_waiters(c), 1, __ATOMIC_SEQ_CST);
    plat_mutex_unlock(m);
    int woke = sync_wait_ns(cv(c), seq, ns);
    __atomic_sub_fetch(cv_waiters(c), 1, __ATOMIC_SEQ_CST);
    plat_mutex_lock(m);
    return woke;
}

void plat_cond_signal(PlatCond *c) {
    __atomic_add_fetch(cv(c), 1, __ATOMIC_SEQ_CST);
    if (__atomic_load_n(cv_waiters(c), __ATOMIC_SEQ_CST)) sync_wake_one(cv(c));
}

void plat_cond_broadcast(PlatCond *c) {
    __atomic_add_fetch(cv(c), 1, __ATOMIC_SEQ_CST);
    if (__atomic_load_n(cv_waiters(c), __ATOMIC_SEQ_CST)) sync_wake_all(cv(c));
}
