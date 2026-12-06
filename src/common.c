// SPDX-License-Identifier: GPL-3.0-or-later
// The parts of platform.h built on its locks or its other calls rather than on the OS: recursive mutexes, one-time
// initialisation, events, the clean-up of torn atomic writes, the clipboard hook and the operations-in-flight recorder.
// Every OS shares them.
#include <stdio.h>
#include <stdlib.h>
#if defined(__APPLE__) || defined(__linux__)
#include <unistd.h>
#endif
#include <string.h>

#include "platform.h"
#include "platform_file_map.h"
#include "platform_discard.h"
#include "mem_discard.h"

// ---- recursive mutex: owner is the holder's thread id (0 when free); only the holder writes depth.

void plat_rmutex_lock(PlatRMutex *m) {
    uint32_t me = plat_thread_id();
    if (__atomic_load_n(&m->owner, __ATOMIC_RELAXED) == me) {
        m->depth++;
        return;
    }
    plat_mutex_lock_from(&m->m, (uintptr_t)__builtin_return_address(0));
    __atomic_store_n(&m->owner, me, __ATOMIC_RELAXED);
    m->depth = 1;
}

int plat_rmutex_trylock(PlatRMutex *m) {
    uint32_t me = plat_thread_id();
    if (__atomic_load_n(&m->owner, __ATOMIC_RELAXED) == me) {
        m->depth++;
        return 1;
    }
    if (!plat_mutex_trylock(&m->m)) return 0;
    __atomic_store_n(&m->owner, me, __ATOMIC_RELAXED);
    m->depth = 1;
    return 1;
}

void plat_rmutex_unlock(PlatRMutex *m) {
    if (--m->depth) return;
    __atomic_store_n(&m->owner, 0, __ATOMIC_RELAXED);
    plat_mutex_unlock(&m->m);
}

uint32_t plat_rmutex_release(PlatRMutex *m) {
    uint32_t depth = m->depth;
    m->depth = 1;
    plat_rmutex_unlock(m);
    return depth;
}

void plat_rmutex_retake(PlatRMutex *m, uint32_t depth) {
    plat_rmutex_lock(m);
    m->depth = depth;
}

// ---- once: state 0 not run, 1 running, 2 done. Waiters for a running initialiser sleep on one process-wide
// condition variable; initialisers are rare and short.

static PlatMutex once_lock = PLAT_MUTEX_INIT;
static PlatCond once_done = PLAT_COND_INIT;

void plat_once(PlatOnce *o, void (*fn)(void *arg), void *arg) {
    if (__atomic_load_n(&o->state, __ATOMIC_ACQUIRE) == 2) return;
    int32_t expected = 0;
    if (__atomic_compare_exchange_n(&o->state, &expected, 1, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
        fn(arg);
        plat_mutex_lock(&once_lock);
        __atomic_store_n(&o->state, 2, __ATOMIC_RELEASE);
        plat_cond_broadcast(&once_done);
        plat_mutex_unlock(&once_lock);
        return;
    }
    plat_mutex_lock(&once_lock);
    while (__atomic_load_n(&o->state, __ATOMIC_ACQUIRE) != 2) plat_cond_wait(&once_done, &once_lock);
    plat_mutex_unlock(&once_lock);
}

// ---- events

void plat_event_init(PlatEvent *e, int manual, int initially_set) {
    plat_mutex_init(&e->m);
    plat_cond_init(&e->c);
    e->manual = manual;
    e->set = initially_set;
}

void plat_event_set(PlatEvent *e) {
    plat_mutex_lock(&e->m);
    e->set = 1;
    if (e->manual) plat_cond_broadcast(&e->c);
    else plat_cond_signal(&e->c);
    plat_mutex_unlock(&e->m);
}

void plat_event_reset(PlatEvent *e) {
    plat_mutex_lock(&e->m);
    e->set = 0;
    plat_mutex_unlock(&e->m);
}

void plat_event_wait(PlatEvent *e) {
    plat_mutex_lock(&e->m);
    while (!e->set) plat_cond_wait(&e->c, &e->m);
    if (!e->manual) e->set = 0;
    plat_mutex_unlock(&e->m);
}

int plat_event_wait_ns(PlatEvent *e, uint64_t ns) {
    uint64_t now0 = plat_now_ns();
    uint64_t end = ns > UINT64_MAX - now0 ? UINT64_MAX : now0 + ns;
    plat_mutex_lock(&e->m);
    while (!e->set) {
        uint64_t now = plat_now_ns();
        if (now >= end) break;
        plat_cond_wait_ns(&e->c, &e->m, end - now);
    }
    int got = e->set;
    if (got && !e->manual) e->set = 0;
    plat_mutex_unlock(&e->m);
    return got;
}

// ---- torn atomic writes (platform.h plat_file_atomic_cleanup)

typedef struct { const char *dir, *base; size_t base_len; int n; } Stale;

static int stale_tmp(const char *name, void *ctx) {
    Stale *s = ctx;
    const char *tmp = strrchr(name, '.');
    if (!tmp || strcmp(tmp, ".tmp")) return 1;
    const char *suffix = tmp;
    for (int i = 0; i < 2; i++) {
        const char *end = suffix;
        while (suffix > name && suffix[-1] >= '0' && suffix[-1] <= '9') --suffix;
        if (suffix == end || suffix <= name + 1 || *--suffix != '.') return 1;
    }
    if (s->base && ((size_t)(suffix - name) != s->base_len || strncmp(name, s->base, s->base_len))) return 1;
    unsigned pid, tid;
    if (sscanf(suffix, ".%u.%u.tmp", &pid, &tid) != 2 || pid == plat_process_id() || plat_process_alive(pid))
        return 1;
    char path[PLAT_PATH_MAX * 3];
    if (snprintf(path, sizeof path, "%s/%s", s->dir, name) < (int)sizeof path &&
        plat_fs_unlink(path) == PLAT_FS_OK) s->n++;
    return 1;
}

int plat_file_atomic_cleanup(const char *path) {
    char dir[PLAT_PATH_MAX * 2];
    const char *cut = plat_last_sep(path);
    if (cut) snprintf(dir, sizeof dir, "%.*s", (int)(cut - path), path);
    else snprintf(dir, sizeof dir, ".");
    const char *base = cut ? cut + 1 : path;
    Stale s = {dir, base, strlen(base), 0};
    plat_file_list(dir, ".tmp", stale_tmp, &s);
    return s.n;
}

int plat_file_atomic_cleanup_dir(const char *dir) {
    Stale s = {dir, NULL, 0, 0};
    plat_file_list(dir, ".tmp", stale_tmp, &s);
    return s.n;
}

// ---- clipboard: the application's toolkit does the work (platform.h plat_clipboard_hook: the I/O library's window
// registers SDL's when it opens), so no backend links a window system for it. Windows has a default of its own
// (win32_sys.c), which needs no window: a tool without one copies too.

static int (*clip_set)(const char *utf8);

void plat_clipboard_hook(int (*set)(const char *utf8)) { __atomic_store_n(&clip_set, set, __ATOMIC_RELEASE); }

#ifdef _WIN32
int ck_win32_clipboard_set(const char *utf8);   // win32_sys.c
#endif

int plat_clipboard_set(const char *utf8) {
    int (*set)(const char *) = __atomic_load_n(&clip_set, __ATOMIC_ACQUIRE);
    if (set) return set(utf8) != 0;
#ifdef _WIN32
    return ck_win32_clipboard_set(utf8);
#else
    return 0;
#endif
}

// ---- operations in flight (platform.h plat_op_begin)
// Each thread owns one slot of op_threads (claimed at its first operation, never given back: a thread that ends leaves
// an empty slot behind) and is the only writer of it; a reader copies a slot between two even reads of its seq, which
// the owner makes odd while it changes the slot. Finished operations go to op_ring, whose entries carry the index they
// were written at (plus one) once complete. Nothing here takes a lock: the system calls it brackets run in exception
// handlers (the lazy heap's fault handler) and under the runtime's locks.
#define OP_THREADS 1024
#define OP_DEPTH 8
#define OP_RING 16384   // a layer exit makes about 700 in one frame; a frame in play about 60
typedef struct {
    int64_t kind;
    uint64_t addr, size, t0;
} OpFrame;
typedef struct {
    volatile uint32_t seq;
    uint32_t tid;
    int32_t role, depth;
    OpFrame st[OP_DEPTH];
} OpThread;
typedef struct {
    volatile uint64_t seq;   // ring index + 1 once written, 0 while written
    uint32_t tid;
    int32_t role, kind, depth;
    uint64_t addr, size, run, t0, t1;
} OpRec;
int plat_op_on;
static OpThread op_threads[OP_THREADS];
static volatile int32_t op_nthreads;
static OpRec op_ring[OP_RING];
static volatile uint64_t op_head;
static volatile int64_t op_tot[PLAT_OP_ROLES][PLAT_OP_N][3];   // calls, ns, longest ns
static OpThread op_none;   // op_me of a thread that found every slot taken: it records nothing
static _Thread_local OpThread *op_me;
static _Thread_local int op_my_role;

void plat_op_trace(void) { __atomic_store_n(&plat_op_on, 1, __ATOMIC_RELEASE); }

void plat_op_role(int role) {
    op_my_role = role >= 0 && role < PLAT_OP_ROLES ? role : PLAT_OP_OTHER;
    if (op_me && op_me != &op_none) __atomic_store_n(&op_me->role, op_my_role, __ATOMIC_RELAXED);
}

const char *plat_op_name(int kind) {
    static const char *const name[] = {
        "readable query", "state query", "lazy heap query", "protect", "commit", "decommit", "write-watch query", "thaw",
        "fault thaw", "freeze", "freeze lock wait", "touch", "heap size", "pool init", "pool finalize",
        "pool release wait", "import", "import release", "file read"};
    _Static_assert(sizeof name / sizeof *name == PLAT_OP_N, "a name for every kind of operation");
    return kind >= 0 && kind < PLAT_OP_N ? name[kind] : "?";
}

const char *plat_op_role_name(int role) {
    static const char *const name[PLAT_OP_ROLES] = {"other host thread", "game thread", "render thread", "replay thread"};
    return role >= 0 && role < PLAT_OP_ROLES ? name[role] : "?";
}

static OpThread *op_self(void) {
    if (op_me) return op_me;
    int32_t i = __atomic_fetch_add(&op_nthreads, 1, __ATOMIC_RELAXED);
    if (i >= OP_THREADS) return op_me = &op_none;
    OpThread *t = &op_threads[i];
    __atomic_store_n(&t->tid, plat_thread_id(), __ATOMIC_RELAXED);
    __atomic_store_n(&t->role, op_my_role, __ATOMIC_RELAXED);
    __atomic_store_n(&t->depth, 0, __ATOMIC_RELEASE);
    return op_me = t;
}

int plat_op_begin_(int kind, uint64_t addr, uint64_t size) {
    OpThread *t = op_self();
    if (t == &op_none) return -1;
    int d = t->depth;
    uint64_t now = plat_now_ns();
    __atomic_store_n(&t->seq, t->seq + 1, __ATOMIC_RELAXED);   // odd: being changed
    __atomic_thread_fence(__ATOMIC_RELEASE);
    if (d < OP_DEPTH) {
        __atomic_store_n(&t->st[d].kind, kind, __ATOMIC_RELAXED);
        __atomic_store_n(&t->st[d].addr, addr, __ATOMIC_RELAXED);
        __atomic_store_n(&t->st[d].size, size, __ATOMIC_RELAXED);
        __atomic_store_n(&t->st[d].t0, now, __ATOMIC_RELAXED);
    }
    __atomic_store_n(&t->depth, d + 1, __ATOMIC_RELAXED);
    __atomic_store_n(&t->seq, t->seq + 1, __ATOMIC_RELEASE);
    return d;
}

static void op_max(volatile int64_t *m, int64_t v) {
    int64_t o = __atomic_load_n(m, __ATOMIC_RELAXED);
    while (v > o && !__atomic_compare_exchange_n(m, &o, v, 1, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {}
}

void plat_op_end_(int token, uint64_t run) {
    OpThread *t = op_self();
    if (t == &op_none) return;
    int d = token;
    // An inner operation whose end was skipped is dropped with it (the token names the frame begin pushed); an end
    // whose frame is gone already does nothing.
    if (d < 0 || d >= t->depth) return;
    uint64_t now = plat_now_ns();
    OpFrame f = d < OP_DEPTH ? t->st[d] : (OpFrame){-1, 0, 0, now};
    __atomic_store_n(&t->seq, t->seq + 1, __ATOMIC_RELAXED);
    __atomic_thread_fence(__ATOMIC_RELEASE);
    __atomic_store_n(&t->depth, d, __ATOMIC_RELAXED);
    __atomic_store_n(&t->seq, t->seq + 1, __ATOMIC_RELEASE);
    if (f.kind < 0 || f.kind >= PLAT_OP_N) return;   // nested deeper than OP_DEPTH: its start was not kept
    int role = __atomic_load_n(&t->role, __ATOMIC_RELAXED);
    int64_t ns = (int64_t)(now - f.t0);
    __atomic_add_fetch(&op_tot[role][f.kind][0], 1, __ATOMIC_RELAXED);
    __atomic_add_fetch(&op_tot[role][f.kind][1], ns, __ATOMIC_RELAXED);
    op_max(&op_tot[role][f.kind][2], ns);
    uint64_t i = __atomic_fetch_add(&op_head, 1, __ATOMIC_RELAXED);
    OpRec *r = &op_ring[i % OP_RING];
    __atomic_store_n(&r->seq, 0, __ATOMIC_RELAXED);
    __atomic_thread_fence(__ATOMIC_RELEASE);
    __atomic_store_n(&r->tid, t->tid, __ATOMIC_RELAXED);
    __atomic_store_n(&r->role, role, __ATOMIC_RELAXED);
    __atomic_store_n(&r->kind, (int32_t)f.kind, __ATOMIC_RELAXED);
    __atomic_store_n(&r->depth, d, __ATOMIC_RELAXED);
    __atomic_store_n(&r->addr, f.addr, __ATOMIC_RELAXED);
    __atomic_store_n(&r->size, f.size, __ATOMIC_RELAXED);
    __atomic_store_n(&r->run, run, __ATOMIC_RELAXED);
    __atomic_store_n(&r->t0, f.t0, __ATOMIC_RELAXED);
    __atomic_store_n(&r->t1, now, __ATOMIC_RELAXED);
    __atomic_store_n(&r->seq, i + 1, __ATOMIC_RELEASE);
}

int plat_op_overlap(uint64_t t0, uint64_t t1, uint32_t skip_tid, PlatOp *out, int max, int *lost) {
    int n = 0;
    *lost = 0;
    uint64_t head = __atomic_load_n(&op_head, __ATOMIC_ACQUIRE);
    uint64_t oldest = head > OP_RING ? head - OP_RING : 0;
    for (uint64_t i = head; i > oldest && n < max; i--) {
        const OpRec *r = &op_ring[(i - 1) % OP_RING];
        uint64_t s = __atomic_load_n(&r->seq, __ATOMIC_ACQUIRE);
        if (s != i) continue;   // being written, or already overwritten by a newer one
        PlatOp o = {__atomic_load_n(&r->tid, __ATOMIC_RELAXED), __atomic_load_n(&r->role, __ATOMIC_RELAXED),
                    __atomic_load_n(&r->kind, __ATOMIC_RELAXED), __atomic_load_n(&r->depth, __ATOMIC_RELAXED), 1,
                    __atomic_load_n(&r->addr, __ATOMIC_RELAXED), __atomic_load_n(&r->size, __ATOMIC_RELAXED),
                    __atomic_load_n(&r->run, __ATOMIC_RELAXED), __atomic_load_n(&r->t0, __ATOMIC_RELAXED),
                    __atomic_load_n(&r->t1, __ATOMIC_RELAXED)};
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        if (__atomic_load_n(&r->seq, __ATOMIC_RELAXED) != s) continue;
        // Entries go in at their end, so one that ended a second before t0 has only older ones behind it (the second
        // covers a writer preempted between its end and its entry).
        if (o.t1 + 1000000000ull < t0) break;
        if (o.tid == skip_tid || o.t1 <= t0 || o.t0 >= t1) continue;
        out[n++] = o;
    }
    if (oldest) {   // the oldest entry still held ended after t0: older overlapping ones may have been overwritten
        const OpRec *r = &op_ring[oldest % OP_RING];
        if (__atomic_load_n(&r->seq, __ATOMIC_ACQUIRE) == oldest + 1 && __atomic_load_n(&r->t1, __ATOMIC_RELAXED) > t0)
            *lost = 1;
    }
    int nt = __atomic_load_n(&op_nthreads, __ATOMIC_RELAXED);
    if (nt > OP_THREADS) nt = OP_THREADS;
    uint64_t now = plat_now_ns();
    for (int k = 0; k < nt && n < max; k++) {
        const OpThread *t = &op_threads[k];
        uint32_t tid = __atomic_load_n(&t->tid, __ATOMIC_RELAXED);
        if (tid == skip_tid) continue;
        for (int tries = 0; tries < 4; tries++) {
            uint32_t s = __atomic_load_n(&t->seq, __ATOMIC_ACQUIRE);
            if (s & 1) continue;
            int d = __atomic_load_n(&t->depth, __ATOMIC_RELAXED), role = __atomic_load_n(&t->role, __ATOMIC_RELAXED);
            if (d > OP_DEPTH) d = OP_DEPTH;
            OpFrame f[OP_DEPTH];
            for (int j = 0; j < d; j++)
                f[j] = (OpFrame){__atomic_load_n(&t->st[j].kind, __ATOMIC_RELAXED),
                                 __atomic_load_n(&t->st[j].addr, __ATOMIC_RELAXED),
                                 __atomic_load_n(&t->st[j].size, __ATOMIC_RELAXED),
                                 __atomic_load_n(&t->st[j].t0, __ATOMIC_RELAXED)};
            __atomic_thread_fence(__ATOMIC_ACQUIRE);
            if (__atomic_load_n(&t->seq, __ATOMIC_RELAXED) != s) continue;
            for (int j = 0; j < d && n < max; j++)
                if (f[j].t0 < t1 && f[j].kind >= 0 && f[j].kind < PLAT_OP_N)
                    out[n++] = (PlatOp){tid, role, (int)f[j].kind, j, 0, f[j].addr, f[j].size, 0, f[j].t0, now};
            break;
        }
    }
    return n;
}

void plat_op_totals(PlatOpTotal out[PLAT_OP_ROLES][PLAT_OP_N]) {
    for (int r = 0; r < PLAT_OP_ROLES; r++)
        for (int k = 0; k < PLAT_OP_N; k++) {
            out[r][k].calls = (uint64_t)__atomic_exchange_n(&op_tot[r][k][0], 0, __ATOMIC_RELAXED);
            out[r][k].ns = (uint64_t)__atomic_exchange_n(&op_tot[r][k][1], 0, __ATOMIC_RELAXED);
            out[r][k].max_ns = (uint64_t)__atomic_exchange_n(&op_tot[r][k][2], 0, __ATOMIC_RELAXED);
        }
}

// Guest discard and GPU ownership. Registration and advice share a lock; no GPU or HOS call runs under it.
#if defined(__APPLE__) || defined(__linux__)
struct PlatDiscardPin {
    uint64_t lo, hi;
    PlatDiscardPin *next;
};
static PlatMutex discard_lock = PLAT_MUTEX_INIT;
static PlatDiscardPin *discard_pins;   // sorted by start
static int discard_pin_failed;         // fail closed if a GPU owner could not be recorded

static uint64_t discard_page(void) { return (uint64_t)getpagesize(); }
#endif

void plat_mem_discard_reuse(uint64_t addr, uint64_t size) {
#ifdef __APPLE__
    uint64_t mask = discard_page() - 1;
    if (size && size <= UINT64_MAX - addr && addr + size <= UINT64_MAX - mask)
        plat_mem_reuse_anon(addr & ~mask, (addr + size + mask) & ~mask);
#else
    (void)addr; (void)size;
#endif
}

PlatDiscardPin *plat_mem_discard_pin(uint64_t addr, uint64_t size) {
#if defined(__APPLE__) || defined(__linux__)
    uint64_t mask = discard_page() - 1;
    if (!addr || !size || size > UINT64_MAX - addr || addr + size > UINT64_MAX - mask) return NULL;
    PlatDiscardPin *pin = malloc(sizeof *pin);
    plat_mutex_lock(&discard_lock);
    if (pin) {
        pin->lo = addr & ~mask;
        pin->hi = (addr + size + mask) & ~mask;
        PlatDiscardPin **at = &discard_pins;
        while (*at && (*at)->lo < pin->lo) at = &(*at)->next;
        pin->next = *at;
        *at = pin;
    } else discard_pin_failed = 1;
    plat_mem_discard_reuse(addr, size);
    plat_mutex_unlock(&discard_lock);
    return pin;
#else
    (void)addr; (void)size;
    return NULL;
#endif
}

void plat_mem_discard_unpin(PlatDiscardPin *pin) {
#if defined(__APPLE__) || defined(__linux__)
    if (!pin) return;
    plat_mutex_lock(&discard_lock);
    PlatDiscardPin **at = &discard_pins;
    while (*at != pin) at = &(*at)->next;
    *at = pin->next;
    plat_mutex_unlock(&discard_lock);
    free(pin);
#else
    (void)pin;
#endif
}

void plat_mem_discard(uint64_t addr, uint64_t size, uint64_t *calls, uint64_t *bytes) {
    *calls = *bytes = 0;
#if defined(__APPLE__) || defined(__linux__)
    uint64_t page = discard_page(), mask = page - 1;
    if (size < 3 * page || size > UINT64_MAX - addr) return;
    uint64_t lo = ((addr + mask) & ~mask) + page;
    uint64_t hi = ((addr + size) & ~mask) - page;
    if (lo >= hi) return;
    plat_mutex_lock(&discard_lock);
    if (!discard_pin_failed) {
        for (PlatDiscardPin *p = discard_pins; p && lo < hi && p->lo < hi; p = p->next) {
            if (p->hi <= lo) continue;
            if (lo < p->lo) plat_mem_discard_anon(lo, p->lo, page, calls, bytes);
            lo = p->hi;
        }
        if (lo < hi) plat_mem_discard_anon(lo, hi, page, calls, bytes);
    }
    plat_mutex_unlock(&discard_lock);
#else
    (void)addr; (void)size;
#endif
}
