// SPDX-License-Identifier: GPL-3.0-or-later
#include <pthread.h>
#include <pthread_np.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "platform.h"
#include "ps5_cpu_profile.h"
#include "ps5_int.h"

enum { THREADS = 256, TOP = 6, TOP_GFX = 2, PHASES = PS5_CPU_SUBMIT + 1 };
enum { CPU_SAMPLE_NS = 2000000 };
enum CpuClock { CPU_WALL, CPU_REMOTE, CPU_SELF };
struct CpuSample {
    uint64_t ns[PHASES], cpu;
    uint64_t at, cpu_at;
    enum CpuClock mode;
};
struct CpuThread {
    uintptr_t key;
    unsigned seq, phase, tid, guest;
    uint64_t since, ns[PHASES];
    char name[24];
    clockid_t clock;
    int live;
    enum CpuClock mode;
    uint64_t cpu, cpu_sample_at, baseline_frame;
    int baseline_cpu_fresh;
    struct CpuSample baseline;
};

unsigned ps5_cpu_profile_frames;
static uint64_t presents;
static struct CpuThread threads[THREADS];
static pthread_mutex_t registry = PTHREAD_MUTEX_INITIALIZER;
static _Thread_local struct CpuThread *current;

static int tick_cpu(clockid_t clock, uint64_t *ns) {
    struct timespec t;
    if (clock_gettime(clock, &t)) return 0;
    *ns = (uint64_t)t.tv_sec * 1000000000u + (uint64_t)t.tv_nsec;
    return 1;
}

void ps5_cpu_guest(unsigned handle) {
    if (current && handle) __atomic_store_n(&current->guest, handle, __ATOMIC_RELAXED);
}

static uintptr_t thread_key(void) { return (uintptr_t)__builtin_thread_pointer(); }
static unsigned thread_slot(uintptr_t key) { return ((key >> 4) * UINT64_C(0x9e3779b97f4a7c15)) >> 56; }

void ps5_cpu_thread_start(const char *name) {
    if (!ps5_cpu_profile_frames || current) return;
    const uintptr_t key = thread_key();
    pthread_mutex_lock(&registry);
    for (unsigned i = 0; i < THREADS; ++i) {
        struct CpuThread *t = threads + ((thread_slot(key) + i) & (THREADS - 1));
        if (t->live || t->tid) continue;
        t->tid = (unsigned)pthread_getthreadid_np();
        snprintf(t->name, sizeof t->name, "%s", name && *name ? name : "host");
        if (!pthread_getcpuclockid(pthread_self(), &t->clock) && t->clock != CLOCK_THREAD_CPUTIME_ID &&
            tick_cpu(t->clock, &t->baseline.cpu))
            t->mode = CPU_REMOTE;
        else if (tick_cpu(CLOCK_THREAD_CPUTIME_ID, &t->baseline.cpu))
            t->mode = CPU_SELF;
        t->baseline.mode = t->mode;
        t->cpu = t->baseline.cpu;
        t->phase = PS5_CPU_HOST;
        t->since = plat_now_ns();
        t->baseline.at = t->cpu_sample_at = t->since;
        const uint64_t frame = __atomic_load_n(&presents, __ATOMIC_RELAXED);
        t->baseline_frame = frame - frame % ps5_cpu_profile_frames;
        t->baseline_cpu_fresh = 1;
        t->live = 1;
        current = t;
        __atomic_store_n(&t->key, key, __ATOMIC_RELEASE);
        break;
    }
    pthread_mutex_unlock(&registry);
}

void ps5_cpu_profile_init(void) {
    const char *s = ps5_getenv("PS5_CPU_STATS_FRAMES");
    if (!s) return;
    char *end;
    unsigned long n = strtoul(s, &end, 10);
    if (end != s && !*end && n > 0 && n <= 100000) {
        ps5_cpu_profile_frames = (unsigned)n;
        ps5_cpu_thread_start("main");
    }
}

unsigned ps5_cpu_change(unsigned phase) {
    struct CpuThread *t = current;
    if (!t) return 0;
    unsigned previous = t->phase;
    if (phase == previous) return 0;
    const unsigned seq = t->seq;
    __atomic_store_n(&t->seq, seq + 1, __ATOMIC_RELAXED);
    __atomic_thread_fence(__ATOMIC_RELEASE);
    const uint64_t now = plat_now_ns();
    __atomic_store_n(&t->ns[previous], t->ns[previous] + now - t->since, __ATOMIC_RELAXED);
    __atomic_store_n(&t->since, now, __ATOMIC_RELAXED);
    __atomic_store_n(&t->phase, phase, __ATOMIC_RELAXED);
    if (t->mode == CPU_SELF && now - t->cpu_sample_at >= CPU_SAMPLE_NS) {
        uint64_t cpu;
        if (tick_cpu(CLOCK_THREAD_CPUTIME_ID, &cpu)) {
            __atomic_store_n(&t->cpu, cpu, __ATOMIC_RELAXED);
            __atomic_store_n(&t->cpu_sample_at, now, __ATOMIC_RELAXED);
        }
    }
    __atomic_store_n(&t->seq, seq + 2, __ATOMIC_RELEASE);
    return previous;
}

void ps5_cpu_thread_finish(void) {
    if (!ps5_cpu_profile_frames || !current) return;
    struct CpuThread *t = current;
    pthread_mutex_lock(&registry);
    ps5_cpu_change(0);
    if (t->mode != CPU_WALL) {
        const clockid_t clock = t->mode == CPU_SELF ? CLOCK_THREAD_CPUTIME_ID : t->clock;
        if (tick_cpu(clock, &t->cpu)) t->cpu_sample_at = plat_now_ns();
        else t->mode = CPU_WALL;
    }
    __atomic_store_n(&t->key, 0, __ATOMIC_RELEASE);
    t->live = 0;
    current = NULL;
    pthread_mutex_unlock(&registry);
}

static int snapshot(struct CpuThread *t, struct CpuSample *s) {
    for (unsigned retry = 0; retry < 4; ++retry) {
        const unsigned seq = __atomic_load_n(&t->seq, __ATOMIC_ACQUIRE);
        if (seq & 1) continue;
        for (unsigned i = 1; i < PHASES; ++i) s->ns[i] = __atomic_load_n(&t->ns[i], __ATOMIC_RELAXED);
        const uint64_t since = __atomic_load_n(&t->since, __ATOMIC_RELAXED);
        const unsigned phase = __atomic_load_n(&t->phase, __ATOMIC_RELAXED);
        s->cpu = __atomic_load_n(&t->cpu, __ATOMIC_RELAXED);
        s->cpu_at = __atomic_load_n(&t->cpu_sample_at, __ATOMIC_RELAXED);
        const uint64_t now = plat_now_ns();
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        if (seq != __atomic_load_n(&t->seq, __ATOMIC_RELAXED)) continue;
        if (phase) s->ns[phase] += now - since;
        s->at = now;
        s->mode = t->mode;
        if (t->live && t->mode == CPU_REMOTE && !tick_cpu(t->clock, &s->cpu)) s->mode = CPU_WALL;
        return 1;
    }
    return 0;
}

struct CpuRow {
    struct CpuSample delta;
    unsigned tid, guest;
    char name[24];
    uint64_t score;
};

static void rank(struct CpuRow *rows, unsigned count, const struct CpuRow *row) {
    for (unsigned i = 0; i < count; ++i) {
        if (row->score <= rows[i].score) continue;
        memmove(rows + i + 1, rows + i, (count - i - 1) * sizeof *rows);
        rows[i] = *row;
        break;
    }
}

void ps5_cpu_profile_present(void) {
    const unsigned frames = ps5_cpu_profile_frames;
    if (!frames) return;
    const uint64_t frame = __atomic_add_fetch(&presents, 1, __ATOMIC_RELAXED);
    if (frame % frames) return;
    struct CpuRow top[TOP] = {0}, gfx[TOP_GFX] = {0};
    pthread_mutex_lock(&registry);
    for (unsigned i = 0; i < THREADS; ++i) {
        struct CpuThread *t = threads + i;
        struct CpuSample now = {0};
        if (!t->tid || !snapshot(t, &now)) continue;
        const int adjacent = t->baseline_frame == frame - frames;
        const int cpu_fresh = now.cpu_at > t->baseline.at && now.at - now.cpu_at <= CPU_SAMPLE_NS;
        struct CpuSample delta = now;
        for (unsigned k = 1; k < PHASES; ++k) delta.ns[k] -= t->baseline.ns[k];
        if (now.mode != t->baseline.mode || now.cpu < t->baseline.cpu) delta.mode = CPU_WALL;
        // After a stale endpoint, resume sampled deltas only once both endpoints are fresh.
        if (delta.mode == CPU_SELF && (!cpu_fresh || !t->baseline_cpu_fresh)) delta.mode = CPU_WALL;
        delta.cpu = delta.mode != CPU_WALL ? now.cpu - t->baseline.cpu : 0;
        if (delta.mode == CPU_WALL)
            for (unsigned k = 1; k < PHASES; ++k)
                if (k != PS5_CPU_WAIT) delta.cpu += delta.ns[k];
        t->baseline = now;
        t->baseline_frame = frame;
        t->baseline_cpu_fresh = cpu_fresh;
        // Rebase after a missed snapshot so a row always covers at most this window.
        if (adjacent) {
            struct CpuRow row = {.delta = delta, .tid = t->tid, .score = delta.cpu,
                                 .guest = __atomic_load_n(&t->guest, __ATOMIC_RELAXED)};
            memcpy(row.name, t->name, sizeof row.name);
            rank(top, TOP, &row);
            row.score = delta.ns[PS5_CPU_WALK] + delta.ns[PS5_CPU_ENCODE] + delta.ns[PS5_CPU_SUBMIT];
            rank(gfx, TOP_GFX, &row);
        }
        if (!t->live) {
            memset(&t->seq, 0, sizeof *t - offsetof(struct CpuThread, seq));
        }
    }
    pthread_mutex_unlock(&registry);

    // Keep the leading graphics threads even in a window full of busy guest workers.
    for (unsigned i = 0; i < TOP_GFX && gfx[i].tid; ++i) {
        unsigned present = 0;
        for (unsigned j = 0; j < TOP; ++j) present |= top[j].tid == gfx[i].tid;
        if (present) continue;
        for (unsigned j = TOP; j-- > 0;) {
            if (top[j].tid && (top[j].tid == gfx[0].tid || top[j].tid == gfx[1].tid)) continue;
            top[j] = gfx[i];
            break;
        }
    }

    for (unsigned i = 0; i < TOP; ++i) {
        if (!top[i].tid) continue;
        const struct CpuSample *d = &top[i].delta;
        static const char *const source[] = {"active-wall", "cpu", "cpu-sampled"};
        fprintf(stderr, "cpu: frame %llu (%u) tid %u guest %#x %.23s %s %.2f ms "
                        "wall guest/host/wait %.2f/%.2f/%.2f walk/encode/submit %.2f/%.2f/%.2f\n",
                (unsigned long long)frame, frames, top[i].tid, top[i].guest, top[i].name, source[d->mode],
                d->cpu / 1e6, d->ns[PS5_CPU_GUEST] / 1e6,
                (d->ns[PS5_CPU_HOST] + d->ns[PS5_CPU_WALK] + d->ns[PS5_CPU_ENCODE] + d->ns[PS5_CPU_SUBMIT]) / 1e6,
                d->ns[PS5_CPU_WAIT] / 1e6, d->ns[PS5_CPU_WALK] / 1e6,
                d->ns[PS5_CPU_ENCODE] / 1e6, d->ns[PS5_CPU_SUBMIT] / 1e6);
    }
}
