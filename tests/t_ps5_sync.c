// SPDX-License-Identifier: GPL-3.0-or-later
// PS5 clock and locks (src/ps5/ps5_sync.c), for a title to run on the console: the clock from the time-stamp counter
// against CLOCK_MONOTONIC, the sleeps, and the reader-writer lock and condition variables on _umtx_op under contention.
// Compiled everywhere, run nowhere yet: PS5 tests are compiled, not linked (tools/build.py).
#include "platform.h"
#include "t.h"

#ifdef __PROSPERO__
#include <time.h>

static uint64_t mono_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000u + (uint64_t)t.tv_nsec;
}

static void clock_rate(void) {
    T_EQ_U64(plat_counter_hz(), 1000000000u);
    uint64_t a = plat_now_ns(), m0 = mono_ns();
    uint64_t prev = a;
    int mono = 1;
    for (int i = 0; i < 100000; i++) {   // monotonic across many reads
        uint64_t v = plat_now_ns();
        mono &= v >= prev;
        prev = v;
    }
    T_CHECK(mono);
    plat_sleep_ms(200);
    uint64_t b = plat_now_ns(), m1 = mono_ns();
    // the counter's rate is the kernel's (sceKernelGetTscFrequency): within 0.5% of CLOCK_MONOTONIC over 200 ms
    double ratio = (double)(b - a) / (double)(m1 - m0);
    T_CHECK(ratio > 0.995 && ratio < 1.005);
    T_CHECK(b - a >= 200000000u);   // a sleep never returns early
}

static void sleeps(void) {
    for (uint64_t ns = 50000; ns <= 5000000; ns *= 10) {
        uint64_t t0 = plat_now_ns();
        plat_sleep_ns(ns);
        uint64_t d = plat_now_ns() - t0;
        T_CHECK(d >= ns);
        T_CHECK(d < ns + 1000000);   // overshoot well under 1 ms
        t0 = plat_now_ns();
        plat_wait_ns(ns);
        d = plat_now_ns() - t0;
        T_CHECK(d + 1000 >= ns);   // (relative nanosleep: the two clocks round differently by a few ns)
    }
}

// ---- locks under contention

#define THREADS 8
#define ROUNDS 200000
static PlatMutex mu = PLAT_MUTEX_INIT;
static PlatCond cv = PLAT_COND_INIT;
static volatile uint64_t counter;
static volatile int readers_in, readers_max, go;

static void excl_worker(void *arg) {
    (void)arg;
    for (int i = 0; i < ROUNDS; i++) {
        plat_mutex_lock(&mu);
        counter++;
        plat_mutex_unlock(&mu);
    }
}

static void shared_worker(void *arg) {
    (void)arg;
    for (int i = 0; i < 2000; i++) {
        plat_mutex_lock_shared(&mu);
        int n = __atomic_add_fetch(&readers_in, 1, __ATOMIC_SEQ_CST);
        int m = readers_max;
        while (n > m && !__atomic_compare_exchange_n(&readers_max, &m, n, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) {}
        __atomic_sub_fetch(&readers_in, 1, __ATOMIC_SEQ_CST);
        plat_mutex_unlock_shared(&mu);
    }
}

static void cond_waiter(void *arg) {
    (void)arg;
    plat_mutex_lock(&mu);
    while (!go) plat_cond_wait(&cv, &mu);
    counter++;
    plat_mutex_unlock(&mu);
}

static void locks(void) {
    PlatThread *t[THREADS];
    counter = 0;
    for (int i = 0; i < THREADS; i++) t[i] = plat_thread_new(excl_worker, NULL, "lock test");
    for (int i = 0; i < THREADS; i++)
        if (t[i]) plat_thread_join(t[i]);
    T_EQ_U64(counter, (uint64_t)THREADS * ROUNDS);

    T_CHECK(plat_mutex_trylock(&mu));
    T_CHECK(!plat_mutex_trylock(&mu));
    T_CHECK(!plat_mutex_trylock_shared(&mu));
    plat_mutex_unlock(&mu);
    T_CHECK(plat_mutex_trylock_shared(&mu));
    T_CHECK(plat_mutex_trylock_shared(&mu));   // readers share it
    T_CHECK(!plat_mutex_trylock(&mu));
    plat_mutex_unlock_shared(&mu);
    plat_mutex_unlock_shared(&mu);

    for (int i = 0; i < THREADS; i++) t[i] = plat_thread_new(shared_worker, NULL, "shared test");
    for (int i = 0; i < THREADS; i++)
        if (t[i]) plat_thread_join(t[i]);
    T_CHECK(readers_max >= 1 && readers_max <= THREADS);
    T_EQ_U64(readers_in, 0);

    // a timed wait nobody signals times out, about on time
    plat_mutex_lock(&mu);
    uint64_t t0 = plat_now_ns();
    T_CHECK(plat_cond_wait_ns(&cv, &mu, 20000000u) == 0);
    T_CHECK(plat_now_ns() - t0 >= 19000000u);
    plat_mutex_unlock(&mu);

    // a broadcast wakes every waiter
    counter = 0, go = 0;
    for (int i = 0; i < THREADS; i++) t[i] = plat_thread_new(cond_waiter, NULL, "cond test");
    plat_sleep_ms(20);
    plat_mutex_lock(&mu);
    go = 1;
    plat_cond_broadcast(&cv);
    plat_mutex_unlock(&mu);
    for (int i = 0; i < THREADS; i++)
        if (t[i]) plat_thread_join(t[i]);
    T_EQ_U64(counter, THREADS);

    // the recursive mutex and events of common.c on these locks
    PlatRMutex r = PLAT_RMUTEX_INIT;
    plat_rmutex_lock(&r);
    T_CHECK(plat_rmutex_trylock(&r));
    plat_rmutex_unlock(&r);
    plat_rmutex_unlock(&r);
    PlatEvent e;
    plat_event_init(&e, 0, 0);
    T_CHECK(!plat_event_wait_ns(&e, 1000000));
    plat_event_set(&e);
    T_CHECK(plat_event_wait_ns(&e, 1000000));
    T_CHECK(!plat_event_wait_ns(&e, 1000000));   // auto-reset
}

int main(void) {
    clock_rate();
    sleeps();
    locks();
    return T_DONE();
}
#else
int main(void) { return 0; }
#endif
