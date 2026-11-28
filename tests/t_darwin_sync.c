// SPDX-License-Identifier: GPL-3.0-or-later
// macOS backend: locks, condition variables, the lock profiler, common.c's once, events and recursive mutexes on top
// of them, and the clocks and waits.
#ifdef __APPLE__
#include <stdlib.h>
#include <string.h>

#include "platform.h"
#include "t.h"

#define NT 8
#define ROUNDS 20000

static PlatMutex m = PLAT_MUTEX_INIT;
static volatile int64_t counter;
static volatile int32_t readers_in, max_readers, writer_in, overlap;

static void inc(void *arg) {
    (void)arg;
    for (int i = 0; i < ROUNDS; i++) {
        plat_mutex_lock(&m);
        counter = counter + 1;   // not atomic: the lock makes it so
        plat_mutex_unlock(&m);
    }
}

static void rw(void *arg) {
    int writer = (int)(intptr_t)arg & 1;
    for (int i = 0; i < 2000; i++) {
        if (writer) {
            plat_mutex_lock(&m);
            if (plat_inc32(&writer_in) != 1 || readers_in) plat_inc32(&overlap);
            plat_dec32(&writer_in);
            plat_mutex_unlock(&m);
        } else {
            plat_mutex_lock_shared(&m);
            int32_t r = plat_inc32(&readers_in);
            if (writer_in) plat_inc32(&overlap);
            int32_t mx = max_readers;
            while (r > mx && plat_cas32(&max_readers, r, mx) != mx) mx = max_readers;
            plat_yield();
            plat_dec32(&readers_in);
            plat_mutex_unlock_shared(&m);
        }
    }
}

static void locks(void) {
    PlatThread *t[NT];
    for (int i = 0; i < NT; i++) t[i] = plat_thread_new(inc, NULL, "t-darwin-inc");
    for (int i = 0; i < NT; i++)
        if (t[i]) plat_thread_join(t[i]);
    T_EQ_U64(counter, (uint64_t)NT * ROUNDS);

    T_CHECK(plat_mutex_trylock(&m));
    T_CHECK(!plat_mutex_trylock(&m));
    T_CHECK(!plat_mutex_trylock_shared(&m));
    plat_mutex_unlock(&m);
    T_CHECK(plat_mutex_trylock_shared(&m));
    T_CHECK(plat_mutex_trylock_shared(&m));   // readers share
    T_CHECK(!plat_mutex_trylock(&m));
    plat_mutex_unlock_shared(&m);
    plat_mutex_unlock_shared(&m);
    T_CHECK(plat_mutex_trylock(&m));
    plat_mutex_unlock(&m);
    T_EQ_U64((uint64_t)(uintptr_t)m.p, 0);   // free again: zero

    for (int i = 0; i < NT; i++) t[i] = plat_thread_new(rw, (void *)(intptr_t)i, "t-darwin-rw");
    for (int i = 0; i < NT; i++)
        if (t[i]) plat_thread_join(t[i]);
    T_EQ_U64(overlap, 0);
    T_CHECK(max_readers >= 1);

    PlatMutex z;
    plat_mutex_init(&z);
    plat_mutex_lock_from(&z, (uintptr_t)locks);
    T_CHECK(!plat_mutex_trylock(&z));
    plat_mutex_unlock(&z);
}

// ---- condition variables: a queue of one item, a producer and a consumer.

static PlatMutex qm = PLAT_MUTEX_INIT;
static PlatCond qc = PLAT_COND_INIT;
static int item, taken, done;

static void consumer(void *arg) {
    (void)arg;
    plat_mutex_lock(&qm);
    for (;;) {
        while (!item && !done) plat_cond_wait(&qc, &qm);
        if (item) {
            taken += item;
            item = 0;
            plat_cond_broadcast(&qc);
        } else if (done) break;
    }
    plat_mutex_unlock(&qm);
}

static void conds(void) {
    PlatThread *t = plat_thread_new(consumer, NULL, "t-darwin-cons");
    for (int i = 1; i <= 1000; i++) {
        plat_mutex_lock(&qm);
        while (item) plat_cond_wait(&qc, &qm);
        item = i;
        plat_cond_signal(&qc);
        plat_mutex_unlock(&qm);
    }
    plat_mutex_lock(&qm);
    while (item) plat_cond_wait(&qc, &qm);
    done = 1;
    plat_cond_broadcast(&qc);
    plat_mutex_unlock(&qm);
    if (t) plat_thread_join(t);
    T_EQ_U64(taken, 1000 * 1001 / 2);

    // A timed wait nobody signals times out, no earlier than asked
    PlatCond c;
    plat_cond_init(&c);
    plat_mutex_lock(&qm);
    uint64_t t0 = plat_now_ns();
    int woke = 0;
    while (plat_now_ns() - t0 < 5000000 && (woke = plat_cond_wait_ns(&c, &qm, 5000000 - (plat_now_ns() - t0)))) {}
    T_CHECK(!woke);
    T_CHECK(plat_now_ns() - t0 >= 5000000);
    T_CHECK(!plat_cond_wait_ns(&c, &qm, 0));   // zero: at once
    T_CHECK(plat_cond_wait_ms(&c, &qm, 1) == 0);
    plat_mutex_unlock(&qm);
}

// ---- common.c on the backend: once, events, recursive mutexes

static volatile int32_t once_runs;
static PlatOnce once = PLAT_ONCE_INIT;
static void once_fn(void *arg) {
    plat_sleep_ms(10);   // the other callers must wait for it
    plat_inc32(&once_runs);
    *(int *)arg = 7;
}
static int once_value;
static volatile int32_t once_seen;
static void once_caller(void *arg) {
    (void)arg;
    plat_once(&once, once_fn, &once_value);
    if (once_value == 7) plat_inc32(&once_seen);
}

static PlatEvent ev;
static volatile int32_t ev_passed;
static void ev_waiter(void *arg) {
    (void)arg;
    plat_event_wait(&ev);
    plat_inc32(&ev_passed);
}

static PlatRMutex rm = PLAT_RMUTEX_INIT;
static volatile int32_t rm_other;
static void rm_try(void *arg) {
    (void)arg;
    rm_other = plat_rmutex_trylock(&rm);
    if (rm_other) plat_rmutex_unlock(&rm);
}

static void common(void) {
    PlatThread *t[NT];
    for (int i = 0; i < NT; i++) t[i] = plat_thread_new(once_caller, NULL, "t-darwin-once");
    for (int i = 0; i < NT; i++)
        if (t[i]) plat_thread_join(t[i]);
    T_EQ_U64(once_runs, 1);
    T_EQ_U64(once_seen, NT);

    // Auto-reset: one waiter per set
    plat_event_init(&ev, 0, 0);
    T_CHECK(plat_event_wait_ns(&ev, 2000000) == 0);
    for (int i = 0; i < 4; i++) t[i] = plat_thread_new(ev_waiter, NULL, "t-darwin-ev");
    plat_sleep_ms(20);
    T_EQ_U64(ev_passed, 0);
    for (int k = 1; k <= 4; k++) {
        plat_event_set(&ev);
        for (int i = 0; i < 1000 && ev_passed < k; i++) plat_sleep_ms(1);
        T_EQ_U64(ev_passed, (uint64_t)k);
    }
    for (int i = 0; i < 4; i++)
        if (t[i]) plat_thread_join(t[i]);
    T_CHECK(plat_event_wait_ns(&ev, 1000000) == 0);   // consumed
    // Manual reset: stays set for every waiter until reset
    plat_event_init(&ev, 1, 1);
    T_CHECK(plat_event_wait_ns(&ev, 0) == 1);
    T_CHECK(plat_event_wait_ns(&ev, 1000) == 1);
    plat_event_reset(&ev);
    T_CHECK(plat_event_wait_ns(&ev, 1000000) == 0);

    plat_rmutex_lock(&rm);
    plat_rmutex_lock(&rm);
    T_CHECK(plat_rmutex_trylock(&rm));
    T_EQ_U64(rm.depth, 3);
    PlatThread *o = plat_thread_new(rm_try, NULL, "t-darwin-rm");
    if (o) plat_thread_join(o);
    T_EQ_U64(rm_other, 0);   // held by this thread
    uint32_t d = plat_rmutex_release(&rm);
    T_EQ_U64(d, 3);
    o = plat_thread_new(rm_try, NULL, "t-darwin-rm");
    if (o) plat_thread_join(o);
    T_EQ_U64(rm_other, 1);   // released however deep
    plat_rmutex_retake(&rm, d);
    plat_rmutex_unlock(&rm);
    plat_rmutex_unlock(&rm);
    plat_rmutex_unlock(&rm);
    T_EQ_U64(rm.owner, 0);
}

// ---- the lock profiler: <env_prefix>LOCK_PROF=1 (the test's prefix is CRADLEKIT_TEST_)

static PlatMutex pm = PLAT_MUTEX_INIT;
static void hold(void *arg) {
    (void)arg;
    plat_mutex_lock(&pm);
    plat_sleep_ms(30);
    plat_mutex_unlock(&pm);
}

static void profiler(void) {
    PlatThread *t = plat_thread_new(hold, NULL, "t-darwin-hold");
    plat_sleep_ms(5);
    plat_mutex_lock(&pm);   // contended: recorded
    plat_mutex_unlock(&pm);
    if (t) plat_thread_join(t);
    char buf[2048];
    int n = plat_lock_report(0, buf, sizeof buf);
    T_CHECK(n > 0 && (size_t)n == strlen(buf) && strstr(buf, "exe+"));
    T_CHECK(plat_lock_report(0, buf, sizeof buf) == 0);   // reset by the report
    n = plat_lock_report(1, buf, sizeof buf);   // the holder kept it while this thread slept on it
    T_CHECK(n > 0);
    // A buffer too small: the length is what landed in it
    t = plat_thread_new(hold, NULL, "t-darwin-hold");
    plat_sleep_ms(5);
    plat_mutex_lock(&pm);
    plat_mutex_unlock(&pm);
    if (t) plat_thread_join(t);
    char small[16];
    n = plat_lock_report(0, small, sizeof small);
    T_CHECK(n > 0 && n < (int)sizeof small && (size_t)n == strlen(small));
}

// ---- time

static void time_(void) {
    uint64_t a = plat_now_ns(), b = plat_now_ns();
    T_CHECK(b >= a);
    int mono = 1;
    for (int i = 0; i < 100000; i++) {
        uint64_t c = plat_now_ns();
        mono &= c >= b;
        b = c;
    }
    T_CHECK(mono);
    T_EQ_U64(plat_counter_hz(), 1000000000u);
    T_CHECK(plat_counter() >= a);
    plat_timer_1ms();
    T_CHECK(plat_console_hide() == NULL);
    // plat_wait_ns: never early, at most PLAT_WAIT_LATE_NS late in the median (a loaded machine may add more: the
    // bound on the worst is generous)
    uint64_t late[21];
    for (int i = 0; i < 21; i++) {
        uint64_t t0 = plat_now_ns();
        plat_wait_ns(1000000);
        uint64_t d = plat_now_ns() - t0;
        T_CHECK(d >= 1000000);
        late[i] = d - 1000000;
    }
    for (int i = 0; i < 21; i++)   // sort for the median
        for (int j = i + 1; j < 21; j++)
            if (late[j] < late[i]) {
                uint64_t x = late[i];
                late[i] = late[j], late[j] = x;
            }
    T_CHECK(late[10] < 5 * PLAT_WAIT_LATE_NS);
    T_CHECK(late[20] < 20000000);
    if (late[10] >= PLAT_WAIT_LATE_NS) printf("t_darwin_sync: plat_wait_ns median lateness %llu ns\n",
                                              (unsigned long long)late[10]);
    uint64_t t0 = plat_now_ns();
    plat_sleep_ns(2000000);
    uint64_t d = plat_now_ns() - t0;
    T_CHECK(d >= 2000000 && d < 2000000 + 10000000);
    t0 = plat_now_ns();
    plat_sleep_ms(3);
    T_CHECK(plat_now_ns() - t0 >= 3000000);
    T_CHECK(plat_now_ms() == plat_now_ns() / 1000000 || plat_now_ms() + 1 >= plat_now_ns() / 1000000);
    T_CHECK(plat_unix_time_ns() > 1700000000ull * 1000000000ull);
}

int main(void) {
    plat_setenv("CRADLEKIT_TEST_LOCK_PROF", "1");   // before the first contention, which reads it
    time_();
    locks();
    conds();
    common();
    profiler();
    return T_DONE();
}
#else
int main(void) { return 0; }
#endif
