// SPDX-License-Identifier: GPL-3.0-or-later
#include "hitch_trace.h"

#include <stdio.h>
#include <stdlib.h>

#include "cradlehos/hos.h"
#include "host.h"
#include "platform.h"

enum { HITCH_EVENTS = 32768, HITCH_WINDOWS = 16 };
#define BEFORE_NS 50000000ull
#define AFTER_NS 30000000ull

typedef struct {
    uint64_t ns, a, b;
    uint32_t tid, guest;
    const char *event, *site;
} HitchEvent;

typedef struct { uint64_t frame, total_frame, previous, ns; } HitchWindow;

int hos_hitch_enabled;
static uint64_t threshold_ns;
static PlatMutex mu = PLAT_MUTEX_INIT;
static PlatCond changed = PLAT_COND_INIT;
static PlatThread *worker;
static int stop;
static uint64_t head, previous, requested, copied, dropped;
static HitchEvent ring[HITCH_EVENTS], snapshot[HITCH_EVENTS];
static HitchWindow windows[HITCH_WINDOWS];

static void push(HitchEvent event) { ring[head++ % HITCH_EVENTS] = event; }

void hos_hitch_event(const char *event, const char *site, uint64_t a, uint64_t b) {
    const uint64_t now = plat_now_ns();
    uint64_t entry;
    HitchEvent rec = {now, a, b, plat_thread_id(), kern_thread_identity(&entry), event, site};
    plat_mutex_lock(&mu);
    push(rec);
    plat_mutex_unlock(&mu);
}

void hos_hitch_frame(uint64_t frame, uint64_t total_frame) {
    if (!hos_hitch_enabled) return;
    uint64_t entry;
    const uint32_t tid = plat_thread_id(), guest = kern_thread_identity(&entry);
    plat_mutex_lock(&mu);
    const uint64_t now = plat_now_ns();
    push((HitchEvent){now, frame, previous ? now - previous : 0, tid, guest, "frame", "guest_present"});
    if (!stop && previous && now - previous > threshold_ns) {
        if (requested - copied < HITCH_WINDOWS) {
            windows[requested++ % HITCH_WINDOWS] = (HitchWindow){frame, total_frame, previous, now};
            plat_cond_signal(&changed);
        } else ++dropped;
    }
    previous = now;
    plat_mutex_unlock(&mu);
}

static void print_window(HitchWindow w, uint64_t start, uint64_t oldest, unsigned count) {
    rt_log("hitch: frame %llu interval_ns %llu end_ns %llu window_start_ns %llu ring_oldest_ns %llu events %u total_frame %llu",
           (unsigned long long)w.frame, (unsigned long long)(w.ns - w.previous), (unsigned long long)w.ns,
           (unsigned long long)start, (unsigned long long)oldest, count, (unsigned long long)w.total_frame);
    char line[1536];
    size_t at = 0;
    for (unsigned i = 0; i < count; ++i) {
        const HitchEvent *e = &snapshot[i];
        if (sizeof line - at < 220) {
            rt_log("hitch: frame %llu events%s", (unsigned long long)w.frame, line);
            at = 0;
        }
        at += (size_t)snprintf(line + at, sizeof line - at, " %llu,%u,%#x,%s,%s,%#llx,%#llx",
                               (unsigned long long)e->ns, e->tid, e->guest, e->event, e->site,
                               (unsigned long long)e->a, (unsigned long long)e->b);
    }
    if (at) rt_log("hitch: frame %llu events%s", (unsigned long long)w.frame, line);
}

static void dump_worker(void *unused) {
    (void)unused;
    plat_mutex_lock(&mu);
    for (;;) {
        while (copied == requested && !stop) plat_cond_wait(&changed, &mu);
        if (copied == requested) break;
        const HitchWindow w = windows[copied % HITCH_WINDOWS];
        uint64_t now;
        while (!stop && (now = plat_now_ns()) < w.ns + AFTER_NS)
            plat_cond_wait_ns(&changed, &mu, w.ns + AFTER_NS - now);
        const uint64_t start = w.previous >= BEFORE_NS ? w.previous - BEFORE_NS : 0;
        const uint64_t first = head > HITCH_EVENTS ? head - HITCH_EVENTS : 0;
        unsigned count = 0;
        for (uint64_t i = first; i < head; ++i) {
            const HitchEvent *e = &ring[i % HITCH_EVENTS];
            if (e->ns >= start && e->ns <= w.ns + AFTER_NS) snapshot[count++] = *e;
        }
        const uint64_t oldest = ring[first % HITCH_EVENTS].ns;
        const uint64_t missed = dropped;
        dropped = 0;
        ++copied;
        plat_mutex_unlock(&mu);
        print_window(w, start, oldest, count);
        if (missed) rt_log("hitch: dropped %llu windows while the dump queue was full", (unsigned long long)missed);
        plat_mutex_lock(&mu);
    }
    plat_mutex_unlock(&mu);
}

static void hitch_finish(void);

void hos_hitch_init(void) {
    const char *value = getenv("HOS_HITCH_MS");
    if (!value || !*value) return;
    char *end;
    unsigned long ms = strtoul(value, &end, 10);
    if (*end || ms > 60000) {
        rt_log("hitch: HOS_HITCH_MS must be an integer from 0 to 60000");
        return;
    }
    if (!ms) return;
    threshold_ns = (uint64_t)ms * 1000000;
    worker = plat_thread_new_ex(dump_worker, NULL, "hitch trace", 256u << 10);
    if (!worker) {
        rt_log("hitch: could not start the trace writer");
        return;
    }
    hos_hitch_enabled = 1;
    hos_on_exit(hitch_finish);
    rt_log("hitch: tracing guest present intervals over %lu ms", ms);
}

static void hitch_finish(void) {
    plat_mutex_lock(&mu);
    PlatThread *thread = worker;
    worker = NULL;
    stop = 1;
    plat_cond_signal(&changed);
    plat_mutex_unlock(&mu);
    if (thread) plat_thread_join(thread);
}
