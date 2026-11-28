// SPDX-License-Identifier: GPL-3.0-or-later
// The Linux backend's threads without a game: start, join with and without a time limit, names, CPU time, affinity
// and priority; plat_intr_* stopping a spinning thread, reading where it is, letting it go on and sending it elsewhere;
// fibers switching on one thread and resuming on another, each keeping its own floating-point control state.
#ifdef __linux__
#define _GNU_SOURCE
#include <stdio.h>
#include <string.h>

#include "platform.h"
#include "t.h"

// ---- threads

static volatile int32_t ran;
static void bump(void *arg) { plat_add32(&ran, (int32_t)(intptr_t)arg); }

static volatile int32_t sleeper_go;
static void sleeper(void *arg) {
    (void)arg;
    while (!__atomic_load_n(&sleeper_go, __ATOMIC_ACQUIRE)) plat_sleep_ms(1);
}

static void threads(void) {
    PlatThread *t[4];
    for (int i = 0; i < 4; i++) t[i] = plat_thread_new(bump, (void *)(intptr_t)(i + 1), "bump");
    for (int i = 0; i < 4; i++) T_CHECK(t[i] != NULL);
    for (int i = 0; i < 4; i++)
        if (t[i]) plat_thread_join(t[i]);
    T_EQ_U64(ran, 10);

    PlatThread *s = plat_thread_new_ex(sleeper, NULL, "sleeper", 256 << 10);
    T_CHECK(s != NULL);
    if (s) {
        uint64_t t0 = plat_now_ns();
        T_EQ_U64(plat_thread_join_ns(s, 20000000), 0);   // still running: s stays valid
        T_CHECK(plat_now_ns() - t0 >= 15000000);
        __atomic_store_n(&sleeper_go, 1, __ATOMIC_RELEASE);
        T_EQ_U64(plat_thread_join_ns(s, 5000000000ull), 1);
    }
    T_CHECK(plat_thread_spawn(bump, (void *)(intptr_t)100, "detached", 0));
    for (int i = 0; i < 1000 && ran != 110; i++) plat_sleep_ms(1);
    T_EQ_U64(ran, 110);

    uint32_t n = plat_cpu_count(), u = plat_cpu_usable();
    T_CHECK(n >= 1 && u >= 1 && u <= n);
    uint64_t all = 0, first = 0;
    int cores = plat_cpu_cores(&all, &first);
    T_CHECK(cores >= 1 && (first & ~all) == 0 && first);
    uint64_t prev = plat_thread_affinity(NULL, all);
    T_CHECK(prev != 0);
    T_EQ_U64(plat_thread_affinity(NULL, prev), all);
    T_CHECK(plat_process_affinity(all));

    plat_thread_priority(PLAT_PRIO_NORMAL);
    int pr = plat_thread_priority_get();
    T_CHECK(pr >= PLAT_PRIO_IDLE && pr <= PLAT_PRIO_TIME_CRITICAL);
    plat_yield();
}

// ---- interruption

static volatile uint64_t spins;
static volatile int32_t spin_stop;
static PlatIntr *volatile spin_intr;

static void spinner(void *arg) {
    (void)arg;
    PlatIntr *me = plat_intr_self();
    __atomic_store_n(&spin_intr, me, __ATOMIC_RELEASE);
    while (!__atomic_load_n(&spin_stop, __ATOMIC_ACQUIRE)) __atomic_add_fetch(&spins, 1, __ATOMIC_RELAXED);
    plat_intr_free(me);
}

// Where a redirected thread goes: it was stopped anywhere, so its stack is realigned and it never returns.
static volatile int32_t redirected;
static volatile uint64_t redirect_spins;
__attribute__((noinline, noreturn, force_align_arg_pointer)) static void redirect_target(void) {
    char buf[64];
    snprintf(buf, sizeof buf, "%f", 1.5);   // touches the stack with aligned SSE stores
    __atomic_store_n(&redirected, buf[0] == '1' ? 1 : 2, __ATOMIC_RELEASE);
    for (;;) {
        __atomic_add_fetch(&redirect_spins, 1, __ATOMIC_RELAXED);
        plat_sleep_ms(1);
    }
}

static void interrupt(void) {
    PlatThread *t = plat_thread_new(spinner, NULL, "spinner");
    T_CHECK(t != NULL);
    if (!t) return;
    while (!__atomic_load_n(&spin_intr, __ATOMIC_ACQUIRE)) plat_yield();
    PlatIntr *in = spin_intr;
    T_CHECK(in != NULL);
    while (spins < 1000) plat_pause();
    char exe[PLAT_PATH_MAX], mod[256];
    T_CHECK(plat_exe_path(exe, sizeof exe));
    const char *leaf = strrchr(exe, '/') ? strrchr(exe, '/') + 1 : exe;
    int stopped = 0, still = 0, moved = 0, in_exe = 0;
    for (int i = 0; i < 50; i++) {
        uint64_t rip = 0, rsp = 0;
        int r = plat_intr_stop(in, &rip, &rsp);
        if (r) {
            stopped++;
            uint64_t a = spins;
            plat_sleep_ns(2000000);
            still += spins == a;   // nothing runs while it is stopped
            uintptr_t base;
            in_exe += plat_module_of((uintptr_t)rip, mod, sizeof mod, &base) && !strcmp(mod, leaf) && rsp;
            T_CHECK(plat_intr_resume(in, 0));
            uint64_t b = spins;
            for (int k = 0; k < 2000 && spins == b; k++) plat_sleep_ns(100000);
            moved += spins != b;   // and it goes on once resumed
        }
    }
    T_EQ_U64(stopped, 50);
    T_EQ_U64(still, stopped);
    T_EQ_U64(moved, stopped);
    T_EQ_U64(in_exe, stopped);
    plat_threads_cpu_ns_named("spinner");
    T_CHECK(plat_threads_cpu_ns_named("spinner") > 0);
    T_CHECK(plat_threads_cpu_ns_named("no such thread") == -1);
    __atomic_store_n(&spin_stop, 1, __ATOMIC_RELEASE);
    plat_thread_join(t);

    // sent elsewhere: the thread continues at the address given
    __atomic_store_n(&spin_stop, 0, __ATOMIC_RELEASE);
    spin_intr = NULL;
    T_CHECK(plat_thread_spawn(spinner, NULL, "spinner2", 0));
    while (!__atomic_load_n(&spin_intr, __ATOMIC_ACQUIRE)) plat_yield();
    uint64_t rip, rsp;
    T_EQ_U64(plat_intr_stop(spin_intr, &rip, &rsp), 1);
    T_CHECK(plat_intr_resume(spin_intr, (uint64_t)(uintptr_t)redirect_target));
    for (int k = 0; k < 2000 && !redirected; k++) plat_sleep_ms(1);
    T_EQ_U64(redirected, 1);
    uint64_t r0 = redirect_spins;
    plat_sleep_ms(20);
    T_CHECK(redirect_spins > r0);
    T_CHECK(plat_self_cpu_ns() > 0);
    T_CHECK(plat_thread_cpu_ns(plat_thread_id()) > 0);
}

// ---- fibers

typedef struct {
    PlatFiber *back;   // whom to switch to: set by whoever switched in
    int n;
    uint32_t rc[8];    // the fiber's rounding mode each time it ran
    double sum;
} FibCtx;

static void fib_fn(void *arg) {
    FibCtx *c = arg;
    plat_fp_set((plat_fp_get() & ~PLAT_FP_RC_MASK) | (PLAT_FP_RC_MASK & (PLAT_FP_RC_MASK >> 1)));   // its own mode
    for (;;) {
        char buf[64];
        snprintf(buf, sizeof buf, "%f", 0.25 * c->n);   // aligned SSE on the fiber's stack
        c->sum += buf[0] - '0';
        if (c->n < 8) c->rc[c->n] = plat_fp_get() & PLAT_FP_RC_MASK;
        c->n++;
        plat_fiber_switch(c->back);
    }
}

static FibCtx fctx;
static PlatFiber *fib;

static void other_thread(void *arg) {
    (void)arg;
    PlatFiber *me = plat_fiber_self();
    fctx.back = me;
    uint32_t fp = plat_fp_get();
    plat_fiber_switch(fib);   // the fiber goes on here, on another thread
    T_EQ_U64(plat_fp_get(), fp);
    plat_fiber_unself();
}

static void fibers(void) {
    uint32_t fp = plat_fp_get();
    PlatFiber *me = plat_fiber_self();
    T_CHECK(me != NULL);
    fib = plat_fiber_new(256 << 10, fib_fn, &fctx);
    T_CHECK(fib != NULL);
    if (!fib) return;
    volatile int local = 1234;   // callee-saved state and the stack survive the switches
    for (int i = 0; i < 3; i++) {
        fctx.back = me;
        plat_fiber_switch(fib);
        T_EQ_U64(plat_fp_get(), fp);   // ours again, whatever the fiber set
    }
    T_EQ_U64(fctx.n, 3);
    T_EQ_U64(local, 1234);
    PlatThread *t = plat_thread_new(other_thread, NULL, "fiberhost");
    if (t) plat_thread_join(t);
    T_EQ_U64(fctx.n, 4);
    fctx.back = me;
    plat_fiber_switch(fib);
    T_EQ_U64(fctx.n, 5);
    int rc_ok = 1;
    for (int i = 0; i < 5; i++) rc_ok &= fctx.rc[i] == (PLAT_FP_RC_MASK & (PLAT_FP_RC_MASK >> 1));
    T_CHECK(rc_ok);
    T_CHECK(fctx.sum >= 0);
    plat_fiber_free(fib);
    plat_fiber_unself();
}

int main(void) {
    threads();
    interrupt();
    fibers();
    return T_DONE();
}
#else
int main(void) { return 0; }
#endif
