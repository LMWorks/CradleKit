// SPDX-License-Identifier: GPL-3.0-or-later
// The Windows backend's threads, interruption (stop a spinning thread, resume it, redirect it), fibers, locks and the
// lock profiler, condition variables, events, once, and the clocks, without a game.
#ifdef _WIN32
#include <string.h>
#include <windows.h>

#include "platform.h"
#include "t.h"

// ---- threads
static volatile int32_t ran;
static void bump(void *arg) { plat_add32(&ran, (int32_t)(intptr_t)arg); }

static void threads(void) {
    PlatThread *t = plat_thread_new(bump, (void *)3, "CradleKit test");
    T_CHECK(t != NULL);
    plat_thread_join(t);
    T_EQ_U64(ran, 3);
    t = plat_thread_new_ex(bump, (void *)4, NULL, 1 << 20);
    T_CHECK(t && plat_thread_join_ns(t, 5000000000ull));
    T_EQ_U64(ran, 7);
    T_CHECK(plat_thread_spawn(bump, (void *)1, "spawned", 0));
    for (int i = 0; i < 500 && ran != 8; i++) plat_sleep_ms(2);
    T_EQ_U64(ran, 8);
    T_CHECK(plat_cpu_count() >= 1 && plat_cpu_usable() >= 1 && plat_cpu_usable() <= plat_cpu_count());
    uint64_t all, first;
    int cores = plat_cpu_cores(&all, &first);
    T_CHECK(cores >= 1 && all && (first & all) == first && __builtin_popcountll(first) == cores);
    T_CHECK(plat_thread_id() != 0);
    int prio = plat_thread_priority_get();
    plat_thread_priority(PLAT_PRIO_ABOVE_NORMAL);
    T_EQ_U64(plat_thread_priority_get(), PLAT_PRIO_ABOVE_NORMAL);
    plat_thread_priority(prio);
    uint64_t c0 = plat_self_cpu_ns();
    volatile uint64_t x = 0;
    for (int i = 0; i < 20000000; i++) x += i;
    (void)x;
    uint64_t c1 = plat_self_cpu_ns();
    T_CHECK(c1 > c0 && c1 - c0 < 5000000000ull);
    T_CHECK(plat_threads_cpu_ns_named("no such thread") == -1);
}

// ---- interruption: a thread spins; another stops it, sees it stand still, resumes it, then sends it elsewhere
static volatile uint64_t spins;
static volatile int32_t spin_stop, redirected;
static PlatIntr *volatile spinner;

static void spin(void *arg) {
    (void)arg;
    spinner = plat_intr_self();
    while (!spin_stop) spins++;
}

// The thread arrives here with the stack wherever the loop left it: realign it before calling C.
void cradlekit_test_redirected(void) {
    plat_xchg32(&redirected, 1);
    ExitThread(0);
}
__asm__(".text\n.globl cradlekit_test_redirect_stub\ncradlekit_test_redirect_stub:\n"
        "  andq $-16, %rsp\n  subq $32, %rsp\n  call cradlekit_test_redirected\n  int3\n");
void cradlekit_test_redirect_stub(void);

static void intr(void) {
    PlatThread *t = plat_thread_new(spin, NULL, "spinner");
    while (!spinner || spins < 1000) plat_yield();
    uint64_t rip = 0, rsp = 0;
    int r = plat_intr_stop(spinner, &rip, &rsp);
    T_CHECK(r >= 1);
    T_CHECK(rip && rsp);
    uint64_t a = spins;
    plat_sleep_ms(30);
    T_EQ_U64(spins, a);   // stopped
    T_CHECK(plat_threads_cpu_ns_named("spinner") >= 0);   // a thread alive, by the name given at its start (-1: none)
    T_CHECK(plat_intr_resume(spinner, 0));
    plat_sleep_ms(30);
    T_CHECK(spins > a);   // going again
    // Redirect: only where the OS says a redirection holds (1).
    int done = 0;
    for (int i = 0; i < 100 && !done; i++) {
        r = plat_intr_stop(spinner, &rip, &rsp);
        if (r == 1) {
            T_CHECK(plat_intr_resume(spinner, (uint64_t)(uintptr_t)cradlekit_test_redirect_stub));
            done = 1;
        } else if (r) {
            plat_intr_resume(spinner, 0);
            plat_sleep_ms(1);
        }
    }
    T_CHECK(done);
    T_CHECK(plat_thread_join_ns(t, 5000000000ull));
    T_EQ_U64(redirected, 1);
    plat_intr_free(spinner);
}

// ---- fibers
static PlatFiber *main_fiber, *worker;
static volatile int fiber_steps;
static void fiber_fn(void *arg) {
    for (;;) {
        fiber_steps += (int)(intptr_t)arg;
        plat_fiber_switch(main_fiber);
    }
}

static void fibers(void) {
    main_fiber = plat_fiber_self();
    T_CHECK(main_fiber != NULL);
    worker = plat_fiber_new(256 << 10, fiber_fn, (void *)5);
    T_CHECK(worker != NULL);
    for (int i = 0; i < 3; i++) plat_fiber_switch(worker);
    T_EQ_U64(fiber_steps, 15);
    plat_fiber_free(worker);
    plat_fiber_unself();
}

// ---- locks
static PlatMutex mtx = PLAT_MUTEX_INIT;
static PlatCond cnd = PLAT_COND_INIT;
static volatile int64_t counter;
static void locker(void *arg) {
    (void)arg;
    for (int i = 0; i < 20000; i++) {
        plat_mutex_lock(&mtx);
        int64_t v = counter;
        if (!(i & 1023)) plat_yield();   // hold it a while now and then: contention for the profiler
        counter = v + 1;
        plat_mutex_unlock(&mtx);
    }
}

static PlatRMutex rmx = PLAT_RMUTEX_INIT;
static PlatOnce once = PLAT_ONCE_INIT;
static volatile int once_runs;
static void once_fn(void *arg) { (void)arg, once_runs++, plat_sleep_ms(20); }
static void once_thread(void *arg) { (void)arg, plat_once(&once, once_fn, NULL); }

static PlatEvent ev;
static volatile int waiter_woke;
static void event_waiter(void *arg) {
    (void)arg;
    plat_event_wait(&ev);
    waiter_woke = 1;
}

static void locks(void) {
    PlatThread *t[4];
    for (int i = 0; i < 4; i++) t[i] = plat_thread_new(locker, NULL, "locker");
    for (int i = 0; i < 4; i++) plat_thread_join(t[i]);
    T_EQ_U64(counter, 80000);
    char rep[2048];
    int n = plat_lock_report(0, rep, sizeof rep);   // CRADLEKIT_TEST_LOCK_PROF=1 is set at start
    T_CHECK(n > 0 && (int)strlen(rep) == n && strstr(rep, "exe+"));
    if (n <= 0) fprintf(stderr, "lock report empty\n");
    T_EQ_U64(plat_lock_report(0, rep, sizeof rep), 0);   // reset
    T_CHECK(plat_mutex_trylock(&mtx));
    T_CHECK(!plat_mutex_trylock(&mtx) && !plat_mutex_trylock_shared(&mtx));
    plat_mutex_unlock(&mtx);
    plat_mutex_lock_shared(&mtx);
    T_CHECK(plat_mutex_trylock_shared(&mtx) && !plat_mutex_trylock(&mtx));
    plat_mutex_unlock_shared(&mtx);
    plat_mutex_unlock_shared(&mtx);
    // condition variable timeout
    plat_mutex_lock(&mtx);
    uint64_t t0 = plat_now_ns();
    T_EQ_U64(plat_cond_wait_ns(&cnd, &mtx, 20000000), 0);
    T_CHECK(plat_now_ns() - t0 >= 15000000);
    plat_mutex_unlock(&mtx);
    // recursive mutex
    plat_rmutex_lock(&rmx);
    plat_rmutex_lock(&rmx);
    T_CHECK(plat_rmutex_trylock(&rmx));
    T_EQ_U64(plat_rmutex_release(&rmx), 3);
    plat_rmutex_retake(&rmx, 3);
    plat_rmutex_unlock(&rmx), plat_rmutex_unlock(&rmx), plat_rmutex_unlock(&rmx);
    T_CHECK(plat_mutex_trylock(&rmx.m));
    plat_mutex_unlock(&rmx.m);
    // once from several threads
    for (int i = 0; i < 4; i++) t[i] = plat_thread_new(once_thread, NULL, "once");
    for (int i = 0; i < 4; i++) plat_thread_join(t[i]);
    T_EQ_U64(once_runs, 1);
    // events
    plat_event_init(&ev, 0, 0);
    T_EQ_U64(plat_event_wait_ns(&ev, 10000000), 0);
    PlatThread *w = plat_thread_new(event_waiter, NULL, "waiter");
    plat_sleep_ms(20);
    T_EQ_U64(waiter_woke, 0);
    plat_event_set(&ev);
    plat_thread_join(w);
    T_EQ_U64(waiter_woke, 1);
    T_EQ_U64(plat_event_wait_ns(&ev, 1000000), 0);   // auto-reset: consumed
    plat_event_init(&ev, 1, 1);
    T_EQ_U64(plat_event_wait_ns(&ev, 0), 1);
    T_EQ_U64(plat_event_wait_ns(&ev, 0), 1);   // manual: stays set
    plat_event_reset(&ev);
    T_EQ_U64(plat_event_wait_ns(&ev, 1000000), 0);
}

// ---- time
static void timing(void) {
    plat_timer_1ms();
    T_CHECK(plat_counter_hz() >= 1000000);
    uint64_t a = plat_now_ns(), c = plat_counter(), b = plat_now_ns();
    T_CHECK(b >= a && c);
    // plat_wait_ns: never early, and the median lateness within PLAT_WAIT_LATE_NS (the margin callers budget; the
    // worst case is not a bound: a busy machine wakes threads later).
    enum { NW = 41 };
    uint64_t worst_early = 0, late[NW];
    for (int i = 0; i < NW; i++) {
        uint64_t ns = 100000 + 120000ull * i;   // 0.1 to 4.9 ms
        uint64_t t0 = plat_now_ns();
        plat_wait_ns(ns);
        uint64_t d = plat_now_ns() - t0;
        if (d < ns && ns - d > worst_early) worst_early = ns - d;
        late[i] = d > ns ? d - ns : 0;
    }
    for (int i = 1; i < NW; i++)   // insertion sort: the median
        for (int j = i; j > 0 && late[j - 1] > late[j]; j--) {
            uint64_t x = late[j];
            late[j] = late[j - 1];
            late[j - 1] = x;
        }
    printf("plat_wait_ns: worst early %llu ns, late median %llu ns, worst %llu ns\n", (unsigned long long)worst_early,
           (unsigned long long)late[NW / 2], (unsigned long long)late[NW - 1]);
    T_EQ_U64(worst_early, 0);
    T_CHECK(late[NW / 2] <= PLAT_WAIT_LATE_NS);
    uint64_t t0 = plat_now_ns();
    plat_sleep_ns(2000000);
    uint64_t d = plat_now_ns() - t0;
    T_CHECK(d >= 2000000 && d < 2000000 + 2000000);
    t0 = plat_now_ns();
    plat_sleep_ms(10);
    T_CHECK(plat_now_ns() - t0 >= 9000000);
    T_CHECK(plat_unix_time_ns() > 1700000000ull * 1000000000ull);
    T_CHECK(plat_process_uptime_ns() > 0 && plat_process_cpu_ns() > 0);
    struct tm tm;
    T_CHECK(plat_gmtime(0, &tm) && tm.tm_year == 70 && tm.tm_mday == 1);
    T_CHECK(plat_gmtime(PLAT_TIME_MAX, &tm) && tm.tm_year == 1100);
    T_CHECK(!plat_gmtime(PLAT_TIME_MAX + 1, &tm) && !plat_gmtime(-1, &tm) && !plat_localtime(-1, &tm));
    T_CHECK(plat_localtime(86400 * 365, &tm));
    plat_local_time(&tm);
    T_CHECK(tm.tm_year >= 125);
    long west = plat_tz_west();
    T_CHECK(west > -15 * 3600 && west < 15 * 3600);
    char tz[64];
    if (plat_time_zone(tz, sizeof tz)) T_CHECK(strchr(tz, '/') || !strcmp(tz, "UTC") || strlen(tz) > 0);
}

int main(void) {
    plat_setenv("CRADLEKIT_TEST_LOCK_PROF", "1");   // before the first contended lock
    threads();
    intr();
    fibers();
    locks();
    timing();
    return T_DONE();
}
#else
int main(void) { return 0; }
#endif
