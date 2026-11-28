// SPDX-License-Identifier: GPL-3.0-or-later
// The Linux backend's locks and clocks without a game: exclusive and shared PlatMutex, condition variables (signal,
// broadcast, timeout), common.c's events, once and recursive mutexes on top of them, the lock profiler switched on
// through plat_config.env_prefix (in a child, since the switch is read at load), and the time calls.
#ifdef __linux__
#define _GNU_SOURCE
#include <stdlib.h>
#include <string.h>

#include "platform.h"
#include "t.h"

#define NT 4

// ---- exclusive and shared

static PlatMutex mx = PLAT_MUTEX_INIT;
static volatile uint64_t counter;

static void add_many(void *arg) {
    int n = (int)(intptr_t)arg;
    for (int i = 0; i < n; i++) {
        plat_mutex_lock(&mx);
        counter++;
        plat_mutex_unlock(&mx);
    }
}

static PlatMutex rw = PLAT_MUTEX_INIT;
static volatile uint64_t pa, pb;   // equal whenever no writer holds rw
static volatile int32_t torn, rw_stop;

static void writer(void *arg) {
    (void)arg;
    for (int i = 0; i < 20000; i++) {
        plat_mutex_lock(&rw);
        pa++;
        plat_pause();
        pb++;
        plat_mutex_unlock(&rw);
    }
}

static void reader(void *arg) {
    (void)arg;
    while (!__atomic_load_n(&rw_stop, __ATOMIC_ACQUIRE)) {
        plat_mutex_lock_shared(&rw);
        if (pa != pb) plat_inc32(&torn);
        plat_mutex_unlock_shared(&rw);
    }
}

static void mutexes(void) {
    PlatThread *t[NT];
    for (int i = 0; i < NT; i++) t[i] = plat_thread_new(add_many, (void *)(intptr_t)200000, "adder");
    for (int i = 0; i < NT; i++) plat_thread_join(t[i]);
    T_EQ_U64(counter, NT * 200000ull);

    PlatMutex m;
    plat_mutex_init(&m);
    T_CHECK(plat_mutex_trylock(&m));
    T_CHECK(!plat_mutex_trylock(&m));
    T_CHECK(!plat_mutex_trylock_shared(&m));
    plat_mutex_unlock(&m);
    plat_mutex_lock_shared(&m);
    T_CHECK(plat_mutex_trylock_shared(&m));   // readers share it
    T_CHECK(!plat_mutex_trylock(&m));
    plat_mutex_unlock_shared(&m);
    plat_mutex_unlock_shared(&m);
    T_CHECK(plat_mutex_trylock(&m));
    plat_mutex_unlock(&m);

    PlatThread *r[2], *w[2];
    for (int i = 0; i < 2; i++) r[i] = plat_thread_new(reader, NULL, "reader");
    for (int i = 0; i < 2; i++) w[i] = plat_thread_new(writer, NULL, "writer");
    for (int i = 0; i < 2; i++) plat_thread_join(w[i]);   // writers are not starved by the readers
    __atomic_store_n(&rw_stop, 1, __ATOMIC_RELEASE);
    for (int i = 0; i < 2; i++) plat_thread_join(r[i]);
    T_EQ_U64(torn, 0);
    T_EQ_U64(pa, 40000);
    T_EQ_U64(pb, 40000);
}

// ---- condition variables

#define QN 16
static PlatMutex qm = PLAT_MUTEX_INIT;
static PlatCond qc = PLAT_COND_INIT;
static int queue[QN], qhead, qtail;
static volatile uint64_t qsum;

static void consumer(void *arg) {
    (void)arg;
    for (;;) {
        plat_mutex_lock(&qm);
        while (qhead == qtail) plat_cond_wait(&qc, &qm);
        int v = queue[qhead++ % QN];
        plat_cond_broadcast(&qc);   // room for the producer
        plat_mutex_unlock(&qm);
        if (v < 0) return;
        qsum += (uint64_t)v;
    }
}

static PlatCond bc = PLAT_COND_INIT;
static int gate, woke;

static void gate_waiter(void *arg) {
    (void)arg;
    plat_mutex_lock(&qm);
    while (!gate) plat_cond_wait(&bc, &qm);
    woke++;
    plat_mutex_unlock(&qm);
}

static void conds(void) {
    PlatThread *c = plat_thread_new(consumer, NULL, "consumer");
    uint64_t want = 0;
    for (int i = 1; i <= 50000; i++) {
        plat_mutex_lock(&qm);
        while (qtail - qhead == QN) plat_cond_wait(&qc, &qm);
        queue[qtail++ % QN] = i;
        want += (uint64_t)i;
        plat_cond_signal(&qc);
        plat_mutex_unlock(&qm);
    }
    plat_mutex_lock(&qm);
    while (qtail - qhead == QN) plat_cond_wait(&qc, &qm);
    queue[qtail++ % QN] = -1;
    plat_cond_signal(&qc);
    plat_mutex_unlock(&qm);
    plat_thread_join(c);
    T_EQ_U64(qsum, want);

    // a wait with nobody signalling times out, no earlier than asked
    PlatCond lone;
    plat_cond_init(&lone);
    plat_mutex_lock(&qm);
    uint64_t t0 = plat_now_ns();
    int r = plat_cond_wait_ns(&lone, &qm, 20000000);
    uint64_t dt = plat_now_ns() - t0;
    T_EQ_U64(r, 0);
    T_CHECK(dt >= 19000000 && dt < 500000000);
    T_EQ_U64(plat_cond_wait_ms(&lone, &qm, 1), 0);
    plat_mutex_unlock(&qm);
    plat_cond_signal(&lone);   // nobody waits: no-op
    plat_cond_broadcast(&lone);

    // broadcast wakes every waiter
    PlatThread *g[NT];
    for (int i = 0; i < NT; i++) g[i] = plat_thread_new(gate_waiter, NULL, "gate");
    plat_sleep_ms(20);
    plat_mutex_lock(&qm);
    gate = 1;
    plat_cond_broadcast(&bc);
    plat_mutex_unlock(&qm);
    for (int i = 0; i < NT; i++) plat_thread_join(g[i]);
    T_EQ_U64(woke, NT);
}

// ---- events, once, recursive mutexes (common.c on the backend's locks)

static PlatEvent ev;
static void setter(void *arg) {
    (void)arg;
    plat_sleep_ms(10);
    plat_event_set(&ev);
}

static PlatOnce once = PLAT_ONCE_INIT;
static volatile int32_t once_runs, once_seen;
static void once_fn(void *arg) {
    (void)arg;
    plat_sleep_ms(20);   // the others wait meanwhile
    plat_inc32(&once_runs);
}
static void once_caller(void *arg) {
    (void)arg;
    plat_once(&once, once_fn, NULL);
    if (__atomic_load_n(&once_runs, __ATOMIC_ACQUIRE) == 1) plat_inc32(&once_seen);
}

static PlatRMutex rm = PLAT_RMUTEX_INIT;
static volatile int32_t rm_try;
static void rm_other(void *arg) {
    (void)arg;
    rm_try = plat_rmutex_trylock(&rm);
    if (rm_try) plat_rmutex_unlock(&rm);
}

static void common_on_backend(void) {
    plat_event_init(&ev, 0, 0);
    T_EQ_U64(plat_event_wait_ns(&ev, 1000000), 0);
    plat_event_set(&ev);
    T_EQ_U64(plat_event_wait_ns(&ev, 1000000), 1);
    T_EQ_U64(plat_event_wait_ns(&ev, 1000000), 0);   // auto-reset: let one through
    PlatThread *s = plat_thread_new(setter, NULL, "setter");
    plat_event_wait(&ev);
    plat_thread_join(s);
    plat_event_init(&ev, 1, 1);   // manual, set
    T_EQ_U64(plat_event_wait_ns(&ev, 0), 1);
    T_EQ_U64(plat_event_wait_ns(&ev, 0), 1);
    plat_event_reset(&ev);
    T_EQ_U64(plat_event_wait_ns(&ev, 1000000), 0);

    PlatThread *t[8];
    for (int i = 0; i < 8; i++) t[i] = plat_thread_new(once_caller, NULL, "once");
    for (int i = 0; i < 8; i++) plat_thread_join(t[i]);
    T_EQ_U64(once_runs, 1);
    T_EQ_U64(once_seen, 8);

    plat_rmutex_lock(&rm);
    plat_rmutex_lock(&rm);
    T_CHECK(plat_rmutex_trylock(&rm));
    PlatThread *o = plat_thread_new(rm_other, NULL, "rm");
    plat_thread_join(o);
    T_EQ_U64(rm_try, 0);
    uint32_t depth = plat_rmutex_release(&rm);
    T_EQ_U64(depth, 3);
    o = plat_thread_new(rm_other, NULL, "rm");
    plat_thread_join(o);
    T_EQ_U64(rm_try, 1);
    plat_rmutex_retake(&rm, depth);
    plat_rmutex_unlock(&rm);
    plat_rmutex_unlock(&rm);
    plat_rmutex_unlock(&rm);
    o = plat_thread_new(rm_other, NULL, "rm");
    plat_thread_join(o);
    T_EQ_U64(rm_try, 1);
}

// ---- the lock profiler: <env_prefix>LOCK_PROF=1 in a child

static PlatMutex hot = PLAT_MUTEX_INIT;
static PlatRMutex rhot = PLAT_RMUTEX_INIT;
static void contend(void *arg) {
    (void)arg;
    for (int i = 0; i < 50; i++) {
        plat_mutex_lock(&hot);
        plat_sleep_ms(1);
        plat_mutex_unlock(&hot);
        plat_rmutex_lock(&rhot);
        plat_sleep_ns(200000);
        plat_rmutex_unlock(&rhot);
    }
}

static int prof_child(void) {
    PlatThread *t[3];
    for (int i = 0; i < 3; i++) t[i] = plat_thread_new(contend, NULL, "contend");
    for (int i = 0; i < 3; i++) plat_thread_join(t[i]);
    char buf[2048];
    int n = plat_lock_report(0, buf, sizeof buf), h = plat_lock_report(1, buf + 1024, 1024);
    printf("lockprof waits=%d holds=%d %s\n", n, h, n > 0 && strstr(buf, "exe+") ? "named" : "unnamed");
    return 0;
}

static void profiler(void) {
    char buf[256];
    T_EQ_U64(plat_lock_report(0, buf, sizeof buf), 0);   // off here
    char out[4096];
    int rc = plat_run_self("CRADLEKIT_TEST_LOCK_PROF", "1", out, sizeof out, 30000);
    T_EQ_U64(rc, 0);
    int waits = 0, holds = 0;
    char named[16] = "";
    const char *l = strstr(out, "lockprof ");
    T_CHECK(l && sscanf(l, "lockprof waits=%d holds=%d %15s", &waits, &holds, named) == 3);
    T_CHECK(waits > 0 && holds > 0 && !strcmp(named, "named"));
    if (!l || waits <= 0) fprintf(stderr, "  child said: %s\n", out);
}

// ---- time

static void times(void) {
    T_EQ_U64(plat_counter_hz(), 1000000000u);
    uint64_t a = plat_now_ns(), c = plat_counter();
    T_CHECK(plat_now_ns() >= a && plat_counter() >= c);
    plat_timer_1ms();
    T_CHECK(plat_console_hide() == NULL);
    uint64_t t0 = plat_now_ns();
    plat_sleep_ns(2000000);
    uint64_t dt = plat_now_ns() - t0;
    T_CHECK(dt >= 2000000 && dt < 50000000);
    t0 = plat_now_ns();
    plat_wait_ns(1000000);
    dt = plat_now_ns() - t0;
    T_CHECK(dt >= 1000000 && dt < 50000000);
    t0 = plat_now_ms();
    plat_sleep_ms(5);
    T_CHECK(plat_now_ms() - t0 >= 4);

    T_CHECK(plat_unix_time_ns() > 1700000000ull * 1000000000ull);
    struct tm tm;
    T_CHECK(plat_gmtime(0, &tm) && tm.tm_year == 70 && tm.tm_mon == 0 && tm.tm_mday == 1);
    T_CHECK(plat_gmtime(PLAT_TIME_MAX, &tm) && tm.tm_year + 1900 == 3000);
    T_CHECK(!plat_gmtime(PLAT_TIME_MAX + 1, &tm));
    T_CHECK(!plat_localtime(-1, &tm));
    T_CHECK(plat_localtime(86400 * 365, &tm) && tm.tm_year >= 70);
    plat_local_time(&tm);
    T_CHECK(tm.tm_year + 1900 >= 2024);
    long west = plat_tz_west();
    T_CHECK(west >= -14 * 3600 && west <= 12 * 3600);
    char zone[128];
    if (plat_time_zone(zone, sizeof zone)) T_CHECK(zone[0] != 0);   // an IANA name when /etc/localtime links to one
    T_CHECK(plat_process_uptime_ns() > 0);
    T_CHECK(plat_process_cpu_ns() > 0);
}

int main(void) {
    char v[8];
    if (plat_getenv("CRADLEKIT_TEST_LOCK_PROF", v, sizeof v)) return prof_child();
    mutexes();
    conds();
    common_on_backend();
    profiler();
    times();
    return T_DONE();
}
#else
int main(void) { return 0; }
#endif
