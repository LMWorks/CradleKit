// SPDX-License-Identifier: GPL-3.0-or-later
// The CPU side of a batch's GPU work (gfx_fx.h). Not thread-safe: the caller serializes fx_submitted and fx_drain.
#include <stdlib.h>
#include <string.h>

#include "gfx_fx.h"
#include "nvn_api.h"

typedef struct { uint32_t op, bytes; } FxHdr;   // followed by the op's payload, 8-byte aligned
typedef struct Done {
    struct Done *next;
    uint64_t fence;
    size_t bytes;
    uint8_t fx[];
} Done;
typedef struct { uint8_t *p; size_t used, cap; } Buf;

static FxHost host;
static int gpu_order = 1, supersede = 1, cpu_transfers;
static Buf sigs;   // the batch being recorded: its effects in command order
static Done *head, **tail = &head;
static FxStats stats;

void fx_setup(const FxHost *h, int order, int sup) { host = *h, gpu_order = order, supersede = sup; }
void fx_cpu_transfers(int cpu) { cpu_transfers = cpu; }

static void put(Buf *b, uint32_t op, const void *payload, size_t n, const void *extra, size_t extra_n) {
    size_t need = (sizeof(FxHdr) + n + extra_n + 7) & ~(size_t)7;
    if (b->used + need > b->cap) {
        b->cap = (b->used + need) * 2;
        b->p = realloc(b->p, b->cap);
        if (!b->p) abort();
    }
    FxHdr *h = (FxHdr *)(b->p + b->used);
    h->op = op, h->bytes = (uint32_t)need;
    memcpy(h + 1, payload, n);
    if (extra_n) memcpy((uint8_t *)(h + 1) + n, extra, extra_n);
    b->used += need;
}

void fx_record(uint32_t op, const void *payload, size_t n, const void *extra, size_t extra_n) {
    if (!cpu_transfers && (op == OP_UPDATE_UB || op == OP_COPY_B2B || op == OP_CLEAR_BUF)) return;
    put(&sigs, op, payload, n, extra, extra_n);
}
void fx_reset(void) { sigs.used = 0; }

// A transfer's destination
static int dst_of(const FxHdr *h, uint64_t *a, uint64_t *n) {
    const void *p = h + 1;
    if (h->op == OP_UPDATE_UB) *a = ((const p_update_ub *)p)->dst, *n = ((const p_update_ub *)p)->size;
    else if (h->op == OP_COPY_B2B) *a = ((const p_copy_b2b *)p)->dst, *n = ((const p_copy_b2b *)p)->size;
    else if (h->op == OP_CLEAR_BUF) *a = ((const p_clear_buf *)p)->addr, *n = ((const p_clear_buf *)p)->size;
    else return 0;
    return 1;
}

// The parts of [a, a + n) no later batch still queued writes: in pieces [*lo, *hi) from *from (0 when none is left).
// Those later batches were submitted already and wrote the same bytes on the GPU, so writing this batch's bytes there
// now would make the next upload take them over the newer ones; the later batch writes its own when it is done.
static int next_piece(const Done *later, uint64_t a, uint64_t n, uint64_t *from, uint64_t *lo, uint64_t *hi) {
    uint64_t x = *from, end = a + n;
    while (x < end) {
        uint64_t stop = end, skip = 0;   // the first later write at or after x: [x, its start) is free
        for (const Done *l = later; l; l = l->next)
            for (const uint8_t *q = l->fx, *qe = l->fx + l->bytes; q < qe; q += ((const FxHdr *)q)->bytes) {
                uint64_t b, m;
                if (!dst_of((const FxHdr *)q, &b, &m) || b + m <= x || b >= end) continue;
                if (b <= x) skip = skip > b + m ? skip : b + m;   // x is covered: jump past this write
                else if (b < stop) stop = b;
            }
        if (skip) {
            x = skip;
            continue;
        }
        *lo = x, *hi = stop, *from = stop;
        return 1;
    }
    *from = end;
    return 0;
}

static void apply(const uint8_t *p, size_t bytes, const Done *later, uint64_t fence) {
    for (const uint8_t *end = p + bytes; p < end;) {
        const FxHdr *h = (const FxHdr *)p;
        const void *a = h + 1;
        switch (h->op) {
        case OP_FENCE_SYNC: {
            sync_t *s = ((const p_fence_sync *)a)->sync;
            if (host.sync_signaled) host.sync_signaled(s, fence);
            __atomic_store_n(&s->fenced, SYNC_SIGNALED, __ATOMIC_RELEASE);
            break;
        }
        case OP_SIGNAL_EVENT: {
            const p_signal_event *e = a;
            if (e->mode == NVN_EVENT_SIGNAL_MODE_ADD) __atomic_fetch_add(e->val, e->value, __ATOMIC_RELEASE);
            else __atomic_store_n(e->val, e->value, __ATOMIC_RELEASE);
            break;
        }
        case OP_REPORT_COUNTER: {
            const p_report_counter *r = a;
            uint32_t nth = UINT32_MAX;
            if (h->bytes >= sizeof *h + sizeof *r + sizeof nth) memcpy(&nth, r + 1, sizeof nth);
            host.report(r->type, r->addr, fence, nth);
            break;
        }
        case OP_UPDATE_UB: case OP_COPY_B2B: case OP_CLEAR_BUF: {
            uint64_t da, dn, from, lo, hi;
            dst_of(h, &da, &dn);
            uint8_t *d = host.cpu_addr(da, dn);
            const uint8_t *src = NULL;
            uint32_t fill = 0;
            if (h->op == OP_UPDATE_UB) src = ((const p_update_ub *)a)->data;
            else if (h->op == OP_COPY_B2B) src = host.cpu_addr(((const p_copy_b2b *)a)->src, dn);
            else fill = ((const p_clear_buf *)a)->value, dn &= ~3ull;
            stats.transfers++;
            if (!d || (h->op == OP_COPY_B2B && !src)) break;
            uint64_t wrote = 0;
            from = da;
            while (next_piece(supersede ? later : NULL, da, dn, &from, &lo, &hi)) {
                if (src) memmove(d + (lo - da), src + (lo - da), hi - lo);
                else
                    for (uint64_t k = lo; k < hi; k++) d[k - da] = (uint8_t)(fill >> (8 * ((k - da) & 3)));
                wrote += hi - lo;
            }
            stats.superseded += dn - wrote;
            break;
        }
        }
        stats.effects++;
        p += h->bytes;
    }
}

int fx_submitted(uint64_t fence) {
    if (!sigs.used) return 0;
    if (!gpu_order) {
        apply(sigs.p, sigs.used, NULL, 0);
        sigs.used = 0;
        return 0;
    }
    Done *d = malloc(sizeof *d + sigs.used);
    if (!d) abort();
    d->next = NULL, d->fence = fence, d->bytes = sigs.used;
    memcpy(d->fx, sigs.p, sigs.used);
    sigs.used = 0;
    *tail = d, tail = &d->next;
    stats.batches++;
    return 1;
}

static void pop(void) {
    Done *d = head;
    head = d->next;
    if (!head) tail = &head;
    free(d);
}

void fx_drain(uint64_t done) {
    while (head && head->fence <= done) {
        apply(head->fx, head->bytes, head->next, head->fence);
        pop();
    }
}

static void fail_syncs(const uint8_t *p, size_t bytes) {
    for (const uint8_t *end = p + bytes; p < end;) {
        const FxHdr *h = (const FxHdr *)p;
        if (h->op == OP_FENCE_SYNC) {
            const p_fence_sync *f = (const void *)(h + 1);
            __atomic_store_n(&f->sync->fenced, SYNC_FAILED, __ATOMIC_RELEASE);
        }
        p += h->bytes;
    }
}

void fx_fail_recorded(void) {
    if (sigs.used) fail_syncs(sigs.p, sigs.used);
    fx_reset();
}

void fx_fail_head(void) {
    fail_syncs(head->fx, head->bytes);
    pop();
}

void fx_discard(void) {
    while (head) fx_fail_head();
}

uint64_t fx_head_fence(void) { return head ? head->fence : 0; }
FxStats fx_stats(void) { return stats; }
