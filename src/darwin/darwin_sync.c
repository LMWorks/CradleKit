// SPDX-License-Identifier: GPL-3.0-or-later
// From Orbitals runtime/platform/darwin_sync.c @ c7036a4 (+ working tree 2026-11-29) and DKB Recomp runtime/platform/darwin.c @ 465a0f1.
// macOS implementation of platform.h, time, locks and condition variables (the parts: darwin_int.h).
// os_sync_wait_on_address (macOS 14.4) stands in for the futex; the lock word and the profiler are linux_sync.c's.
#define _DARWIN_C_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <mach/mach_time.h>
#include <pthread.h>
#include <sys/event.h>
#include <unistd.h>
#include <os/clock.h>
#include <os/os_sync_wait_on_address.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "platform.h"
#include "darwin_int.h"

// ---- time: CLOCK_UPTIME_RAW is mach_absolute_time in ns (it stops while the machine sleeps, as Linux's
// CLOCK_MONOTONIC does), read in user space without a system call.

uint64_t plat_now_ns(void) { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }

uint64_t plat_counter(void) { return plat_now_ns(); }
uint64_t plat_counter_hz(void) { return 1000000000u; }

// macOS's timers already wake within tens of microseconds; there is no timer slack to lower.
void plat_timer_1ms(void) {}
// No console window of our own to hide (Windows only).
const char *plat_console_hide(void) { return NULL; }

// mach_absolute_time ticks per ns (125/3 on Apple silicon).
static mach_timebase_info_data_t timebase(void) {
    static mach_timebase_info_data_t tb;
    if (!tb.denom) mach_timebase_info(&tb);
    return tb;
}

// The timed waits below take a kqueue timer with NOTE_CRITICAL, which gets no timer leeway. nanosleep and
// mach_wait_until get the leeway macOS gives an ordinary thread's timers and woke about 0.5 ms late for a 1 ms wait
// (median of 41, M4, macOS 26.7.2, 29/11/2026: nanosleep 507 us, mach_wait_until 507 us, the critical kqueue timer
// 20-27 us), past PLAT_WAIT_LATE_NS. One kqueue per thread, made at its first wait and closed when the thread ends.
static __thread int wait_kq = -1;
static pthread_key_t wait_key;
static pthread_once_t wait_once = PTHREAD_ONCE_INIT;

static void wait_kq_close(void *v) { close((int)(intptr_t)v - 1); }
static void wait_kq_forget(void) { wait_kq = -1; }   // a forked child has no kqueue of its parent's
static void wait_init(void) {
    pthread_key_create(&wait_key, wait_kq_close);
    pthread_atfork(NULL, NULL, wait_kq_forget);
}

// Sleeps until plat_now_ns reaches end, never earlier; 0 when no kqueue timer could be had (the caller sleeps
// another way).
static int timer_wait_until(uint64_t end) {
    if (wait_kq < 0) {
        pthread_once(&wait_once, wait_init);
        int kq = kqueue();
        if (kq < 0) return 0;
        fcntl(kq, F_SETFD, FD_CLOEXEC);
        wait_kq = kq;
        pthread_setspecific(wait_key, (void *)(intptr_t)(kq + 1));
    }
    for (;;) {
        uint64_t now = plat_now_ns();
        if (now >= end) return 1;
        struct kevent ev, out;
        uint64_t rem = end - now;
        if (rem > (uint64_t)INTPTR_MAX) rem = (uint64_t)INTPTR_MAX;
        EV_SET(&ev, 1, EVFILT_TIMER, EV_ADD | EV_ONESHOT, NOTE_NSECONDS | NOTE_CRITICAL, (intptr_t)rem, 0);
        if (kevent(wait_kq, &ev, 1, &out, 1, NULL) < 0 && errno != EINTR) return 0;
    }
}

// Sleeps to an absolute deadline, as clock_nanosleep(TIMER_ABSTIME) on Linux; the last PLAT_SPIN_NS are spent yielding
// so the deadline is met closely, as on Windows. mach_wait_until where no kqueue timer could be had.
#define PLAT_SPIN_NS 100000u

void plat_sleep_ns(uint64_t ns) {
    uint64_t now = plat_now_ns();
    uint64_t end = ns > UINT64_MAX - now ? UINT64_MAX : now + ns;
    if (ns > PLAT_SPIN_NS && !timer_wait_until(end - PLAT_SPIN_NS)) {
        mach_timebase_info_data_t tb = timebase();
        uint64_t at = (ns - PLAT_SPIN_NS) * tb.denom / tb.numer;
        mach_wait_until(mach_absolute_time() + at);
    }
    while (plat_now_ns() < end) sched_yield();
}

void plat_wait_ns(uint64_t ns) {
    uint64_t now = plat_now_ns();
    uint64_t end = ns > UINT64_MAX - now ? UINT64_MAX : now + ns;
    if (timer_wait_until(end)) return;
    struct timespec ts = {(time_t)(ns / 1000000000u), (long)(ns % 1000000000u)};
    while (nanosleep(&ts, &ts) == -1 && errno == EINTR) {}
}

void plat_sleep_ms(uint32_t ms) {
    struct timespec ts = {(time_t)(ms / 1000), (long)(ms % 1000) * 1000000};
    while (nanosleep(&ts, &ts) == -1 && errno == EINTR) {}
}

// ---- locks: a reader-writer lock in one 32-bit word, zero when free.
// bit 31: a writer holds it; bit 30: some thread sleeps on the word; bits 0-29: readers holding it.
// A thread that cannot take the lock sets the sleeper bit and waits on the word; every release that finds the bit
// clears it and wakes all sleepers, which retry (and set it again if they still cannot get in). Readers do not enter
// while the sleeper bit is set, so a waiting writer is not starved by a stream of readers. The bit goes in the write
// that frees the lock: another thread may take the lock and free its memory right after, so a release never writes the
// word again (the wake only names its address).

#define LK_W 0x80000000u
#define LK_S 0x40000000u
#define LK_R 0x3fffffffu
#define LK_SPINS 64

// The futex of macOS: sleeps while the 4 bytes at w equal value. It may return early (EINTR, or EFAULT under memory
// pressure) with the value unchanged; every caller tests the word again, as the header asks.
static void sync_wait(volatile uint32_t *w, uint32_t value) {
    os_sync_wait_on_address((void *)w, value, 4, OS_SYNC_WAIT_ON_ADDRESS_NONE);
}

// 0 when it timed out. A timeout of 0 is an error to the call: it times out at once here.
static int sync_wait_ns(volatile uint32_t *w, uint32_t value, uint64_t ns) {
    if (!ns) return 0;
    int r = os_sync_wait_on_address_with_timeout((void *)w, value, 4, OS_SYNC_WAIT_ON_ADDRESS_NONE,
                                                 OS_CLOCK_MACH_ABSOLUTE_TIME, ns);
    return r >= 0 || errno != ETIMEDOUT;
}

static void sync_wake_all(volatile uint32_t *w) {
    os_sync_wake_by_address_all((void *)w, 4, OS_SYNC_WAKE_BY_ADDRESS_NONE);
}

static void sync_wake_one(volatile uint32_t *w) {
    os_sync_wake_by_address_any((void *)w, 4, OS_SYNC_WAKE_BY_ADDRESS_NONE);
}

static inline volatile uint32_t *lk(PlatMutex *m) { return (volatile uint32_t *)&m->p; }

// Sets the sleeper bit on s and sleeps while the word still equals the result.
static void lk_sleep(volatile uint32_t *w, uint32_t s) {
    if (!(s & LK_S) && !__atomic_compare_exchange_n(w, &s, s | LK_S, 0, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) return;
    sync_wait(w, s | LK_S);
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
static int lp_on = -1;

// The locks this thread holds exclusively since <env_prefix>LOCK_PROF found its first contention, with when and by whom.
#define LH_DEPTH 16
static __thread struct { const void *m; uintptr_t ra; uint64_t t; } lh[LH_DEPTH];
static __thread int nlh;

static uint64_t lp_begin(void) {
    if (lp_on < 0) {
        const char *e = darwin_env("LOCK_PROF");
        lp_on = e && *e && *e != '0';
    }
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
    if (lp_on <= 0) return 0;   // the profiler is off (or has seen no contention yet)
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

static inline __attribute__((always_inline)) void lock_at(PlatMutex *m, uintptr_t ra) {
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

// plat_mutex_lock is plat_mutex_lock_from with its own caller: common.c's recursive mutex passes its caller instead,
// so the profiler names who took the recursive mutex rather than common.c.
void plat_mutex_lock(PlatMutex *m) { lock_at(m, (uintptr_t)__builtin_return_address(0)); }
void plat_mutex_lock_from(PlatMutex *m, uintptr_t ra) { lock_at(m, ra); }

void plat_mutex_unlock(PlatMutex *m) {
    volatile uint32_t *w = lk(m);
    uint32_t s = __atomic_fetch_and(w, ~(LK_W | LK_S), __ATOMIC_RELEASE);
    if (lp_on > 0) lh_pop(m, (s & LK_S) != 0);
    if (s & LK_S) sync_wake_all(w);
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
        else lk_sleep(w, s);
    }
}

void plat_mutex_unlock_shared(PlatMutex *m) {
    volatile uint32_t *w = lk(m);
    uint32_t s = __atomic_load_n(w, __ATOMIC_RELAXED), left;
    do left = (s & LK_R) == 1 ? 0 : s - 1;   // the last reader clears the sleeper bit too
    while (!__atomic_compare_exchange_n(w, &s, left, 1, __ATOMIC_RELEASE, __ATOMIC_RELAXED));
    if (!left && (s & LK_S)) sync_wake_all(w);
}

// ---- condition variables: a sequence number in the first 32 bits. A waiter reads it before releasing the lock and
// sleeps only while it is unchanged, so a signal between the release and the sleep is not lost.

static inline volatile uint32_t *cv(PlatCond *c) { return (volatile uint32_t *)&c->p; }

void plat_cond_init(PlatCond *c) { c->p = 0; }

void plat_cond_wait(PlatCond *c, PlatMutex *m) {
    uint32_t seq = __atomic_load_n(cv(c), __ATOMIC_RELAXED);
    plat_mutex_unlock(m);
    sync_wait(cv(c), seq);
    plat_mutex_lock(m);
}

int plat_cond_wait_ns(PlatCond *c, PlatMutex *m, uint64_t ns) {
    uint32_t seq = __atomic_load_n(cv(c), __ATOMIC_RELAXED);
    plat_mutex_unlock(m);
    int woke = sync_wait_ns(cv(c), seq, ns);
    plat_mutex_lock(m);
    return woke;
}

void plat_cond_signal(PlatCond *c) {
    __atomic_add_fetch(cv(c), 1, __ATOMIC_RELEASE);
    sync_wake_one(cv(c));
}

void plat_cond_broadcast(PlatCond *c) {
    __atomic_add_fetch(cv(c), 1, __ATOMIC_RELEASE);
    sync_wake_all(cv(c));
}
