// SPDX-License-Identifier: GPL-3.0-or-later
// PS5 threads (src/ps5/ps5.c), for a title to run on the console: threads made SCHED_RR from the title's SCHED_FIFO
// (unless <env_prefix>PS5_SCHED=keep), their stacks in the guest window, the 8-byte cpuset, stopping a running thread
// with SIGUSR2 and letting it go on, fibers, and the mask-less _setjmp/_longjmp.
// Compiled everywhere, run nowhere yet: PS5 tests are compiled, not linked (tools/build.py).
#include "platform.h"
#include "t.h"

#ifdef __PROSPERO__
#include <pthread.h>
#include <sched.h>
#include <setjmp.h>

int _setjmp(jmp_buf env);
void _longjmp(jmp_buf env, int val) __attribute__((noreturn));

static int main_policy;
static volatile int seen_policy = -1;
static volatile uintptr_t seen_stack;

static void sched_worker(void *arg) {
    (void)arg;
    struct sched_param p;
    int pol = -1;
    pthread_getschedparam(pthread_self(), &pol, &p);
    seen_policy = pol;
    int local;
    seen_stack = (uintptr_t)&local;
}

static void sched_and_stack(void) {
    struct sched_param p;
    pthread_getschedparam(pthread_self(), &main_policy, &p);
    PlatThread *t = plat_thread_new_ex(sched_worker, NULL, "sched test", 0);
    T_CHECK(t != NULL);
    if (!t) return;
    plat_thread_join(t);
    char keep[8], name[96];
    snprintf(name, sizeof name, "%sPS5_SCHED", plat_config.env_prefix);
    if (main_policy == SCHED_FIFO && !plat_getenv(name, keep, sizeof keep)) T_CHECK(seen_policy == SCHED_RR);
    else T_CHECK(seen_policy == main_policy);
    // a 16 MiB default stack sits in the window's stack range [0x74_0000_0000, 0x7e_0000_0000)
    T_CHECK(seen_stack >= 0x7400000000ull && seen_stack < 0x7e00000000ull);
}

static void processors(void) {
    uint32_t n = plat_cpu_count(), u = plat_cpu_usable();
    T_CHECK(n >= 1 && n <= 16);
    T_EQ_U64(n, u);   // both are the title's affinity here (13 of 16 on a retail console)
    uint64_t all = 0, first = 0;
    int cores = plat_cpu_cores(&all, &first);
    T_CHECK(cores >= 1 && cores <= 8);
    T_EQ_U64((uint64_t)__builtin_popcountll(first), (uint64_t)cores);
    T_CHECK((first & ~all) == 0);
    uint64_t old = plat_thread_affinity(NULL, all & -all);   // the lowest processor alone, then back
    T_CHECK(old == all);
    T_CHECK(plat_thread_affinity(NULL, old) == (all & -all));
}

// ---- stopping a running thread

static volatile uint64_t spins;
static volatile int spin_stop;
static PlatIntr *volatile spin_intr;

static void spinner(void *arg) {
    (void)arg;
    spin_intr = plat_intr_self();
    while (!spin_stop) spins++;
}

static void stop_resume(void) {
    PlatThread *t = plat_thread_new(spinner, NULL, "intr test");
    T_CHECK(t != NULL);
    if (!t) return;
    while (!spin_intr && !spin_stop) plat_yield();
    PlatIntr *h = spin_intr;
    T_CHECK(h != NULL);
    if (h) {
        uint64_t rip = 0, rsp = 0;
        int stopped = 0;
        for (int tries = 0; tries < 10 && !stopped; tries++) stopped = plat_intr_stop(h, &rip, &rsp);
        T_CHECK(stopped == 1);
        if (stopped) {
            uint64_t a = spins;
            plat_sleep_ms(5);
            T_EQ_U64(spins, a);   // it does not run while stopped
            T_CHECK(rip >= plat_exe_base());
            T_CHECK(rsp >= 0x7400000000ull && rsp < 0x7e00000000ull);   // on its window stack
            T_CHECK(plat_intr_resume(h, 0));
            plat_sleep_ms(5);
            T_CHECK(spins != a);   // and goes on where it stopped
        }
    }
    spin_stop = 1;
    plat_thread_join(t);
    if (h) plat_intr_free(h);
}

// ---- fibers

static PlatFiber *main_fiber, *other;
static volatile int fiber_steps;

static void fiber_fn(void *arg) {
    for (;;) {
        fiber_steps += (int)(intptr_t)arg;
        plat_fiber_switch(main_fiber);
    }
}

static void fibers(void) {
    main_fiber = plat_fiber_self();
    other = plat_fiber_new(256u << 10, fiber_fn, (void *)(intptr_t)3);
    T_CHECK(other != NULL);
    if (!other) return;
    plat_fiber_switch(other);
    plat_fiber_switch(other);
    T_EQ_U64(fiber_steps, 6);
    plat_fiber_unself();
    plat_fiber_free(other);
}

static void jumps(void) {
    jmp_buf b;
    volatile int n = 0;
    int r = _setjmp(b);
    if (n++ < 2) _longjmp(b, 0);   // 0 comes back as 1
    T_EQ_U64(n, 3);
    T_EQ_U64(r, 1);
}

int main(void) {
    sched_and_stack();
    processors();
    stop_resume();
    fibers();
    jumps();
    return T_DONE();
}
#else
int main(void) { return 0; }
#endif
