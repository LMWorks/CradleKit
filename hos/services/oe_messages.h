// SPDX-License-Identifier: GPL-3.0-or-later
// nn::oe notification queue. The exit request has its own slot, even under a flood of focus changes.
#pragma once
#include "host.h"
#include "ov.h"
#include "platform.h"

typedef struct {
    PlatMutex lock;
    PlatCond changed;
    uint32_t messages[32];
    unsigned head, tail, sections;
    int closing, pending;
} OeMessages;

static void oe_enqueue(OeMessages *q, uint32_t message) {
    plat_mutex_lock(&q->lock);
    if (q->tail - q->head < 32) {
        q->messages[q->tail++ % 32] = message;
        plat_cond_broadcast(&q->changed);
    }
    plat_mutex_unlock(&q->lock);
}

static void oe_section(OeMessages *q, int enter) {
    plat_mutex_lock(&q->lock);
    if (enter) {
        if (!q->closing || q->sections) q->sections++;
    } else if (q->sections && !--q->sections && q->closing) {
        plat_cond_broadcast(&q->changed);
    }
    plat_mutex_unlock(&q->lock);
}

// Only the first close starts a worker. Without a handling section the window can close immediately.
static int oe_request_close(OeMessages *q) {
    plat_mutex_lock(&q->lock);
    int first = !q->closing;
    if (first) {
        q->closing = 1;
        q->pending = q->sections != 0;
        plat_cond_broadcast(&q->changed);
    }
    int notify = first && q->pending;
    plat_mutex_unlock(&q->lock);
    if (notify) rt_log("oe: ExitRequest queued");
    return first;
}

static int oe_wait_close(OeMessages *q, uint64_t budget_ns) {
    const uint64_t start = plat_now_ns();
    plat_mutex_lock(&q->lock);
    while (q->sections && !kern_terminating()) {
        uint64_t elapsed = plat_now_ns() - start;
        if (elapsed >= budget_ns) break;
        plat_cond_wait_ns(&q->changed, &q->lock, budget_ns - elapsed);
    }
    int released = !q->sections;
    plat_mutex_unlock(&q->lock);
    return released;
}

static int oe_receive(OeMessages *q, uint32_t *out, int block) {
    plat_mutex_lock(&q->lock);
    while (block && !q->pending && q->head == q->tail && !kern_terminating())
        plat_cond_wait_ms(&q->changed, &q->lock, 100);
    int ok = q->pending || q->head != q->tail;
    if (q->pending) {
        *out = OE_MSG_EXIT_REQUEST;
        q->pending = 0;
    } else if (ok) {
        *out = q->messages[q->head++ % 32];
    }
    plat_mutex_unlock(&q->lock);
    if (ok && *out == OE_MSG_EXIT_REQUEST) rt_log("oe: ExitRequest delivered");
    return ok;
}
