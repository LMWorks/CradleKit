// SPDX-License-Identifier: GPL-3.0-or-later
// The samples-passed counter (CG_REC_COUNTER, cradlegfx/core.h) through occlusion queries: one query around each draw
// the counter takes in (vk_query_draw from the encoder's issue), its results summed in command order once the batch
// is done (vk_query_results). The counter goes on over batches, so a report adds what the batches before it counted
// since the last reset (the carry, resolved in fence order).
// Which draws are counted: those a report reads, so the draws between a reset (or a report) and the next report. Draws
// after a batch's last counter record are counted only when the game reports without resetting first: the first such
// report (or one past draws a full query pool left out) is unknown (CG_COUNTER_UNKNOWN), which the front end answers
// as it did before (a count no occlusion test fails), and the trailing draws are counted from then on.
// Timestamp records use a separate pool and share only the ordered result stream with occlusion reports.
// Resolve them after the same fence so reading guest counters never waits on an additional GPU submission.
#include <deque>
#include <vector>

#include "vk_int.h"

namespace cg {

namespace {

enum : int64_t { EV_RESET = -1, EV_REPORT = -2, EV_UNKNOWN = -3, EV_TIME = -4, EV_REPEAT_TIME = -5 };   // events; >= 0: a query slot's samples
struct Pending {
    uint64_t fence;
    VkQueryPool qp;
    uint32_t cap, used;
    VkQueryPool clock;
    uint32_t clock_base, clock_cap, stamps;
    std::vector<int64_t> ev;
};
struct Resolved {
    uint64_t fence;
    std::vector<uint64_t> v;
};
struct FreePool {
    VkQueryPool qp;
    uint32_t cap;
};

struct Queries {
    PlatMutex lock;   // pending, resolved, carry, free pools: the submit thread and cg_core_counter_results' callers
    std::deque<Pending> pending;     // by fence
    std::deque<Resolved> resolved;   // by fence, the last 256
    std::vector<FreePool> free_pools, free_clocks;
    VkQueryPool shared_clock = VK_NULL_HANDLE;
    static constexpr uint32_t slice = 4096 / Vk::NBATCH;
    bool busy[Vk::NBATCH] = {};

    void release_clock(const Pending &p) {
        if (!p.clock) return;
        if (p.clock == shared_clock) busy[p.clock_base / slice] = false;
        else free_clocks.push_back({p.clock, p.clock_cap});
    }
    uint64_t last_tick = 0, last_ns = 0;
    uint64_t carry = 0;
    int carry_unknown = 0;
    // the submit thread's: the batch being encoded
    Pending cur{};
    std::vector<uint8_t> live;   // a segment between counter records: its draws counted
    size_t seg = 0;
    int active = 0;              // a query begun (inside a draw's issue)
    int started = 0;             // a counter record seen (the counter counts from then on)
    int tail = 0;                // count the draws after a batch's last counter record (a report came without a reset)
    int tail_unknown = 0;        // this batch's trailing draws are not counted, though a later report may read them
    int uncounted = 0;           // trailing draws not counted since the last counter record
    uint64_t reports = 0, unknown = 0;   // (unknown: counted as they are resolved)
};

Queries *qs(Vk *v) {
    if (!v->queries) {
        Queries *q = new Queries;
        plat_mutex_init(&q->lock);
        __atomic_store_n(&v->queries, (void *)q, __ATOMIC_RELEASE);   // (vk_query_results reads it on another thread)
    }
    return (Queries *)v->queries;
}
void sync_query_live(Vk *v) {
    Queries *q = (Queries *)v->queries;
    v->query_live = q && q->seg < q->live.size() && q->live[q->seg] ? 1 : 0;
}

void resolve(Vk *v, Queries *q, uint64_t done) {   // (under q->lock)
    struct Stamp { uint64_t tick, available; };
    std::vector<uint64_t> r;
    std::vector<Stamp> ticks;
    while (!q->pending.empty() && q->pending.front().fence <= done) {
        Pending &p = q->pending.front();
        if (vk_submit_part_failed(v, p.fence, UINT64_MAX)) {
            if (p.qp) q->free_pools.push_back(FreePool{p.qp, p.cap});
            q->release_clock(p);
            q->carry_unknown = 1;
            q->pending.pop_front();
            continue;
        }
        r.assign(p.used, 0);
        int ok = !p.used || (p.qp && vkGetQueryPoolResults(v->dev, p.qp, 0, p.used, r.size() * 8, r.data(), 8,
                                                           VK_QUERY_RESULT_64_BIT) == VK_SUCCESS);
        ticks.assign(p.stamps, {});
        size_t count = p.stamps;
        if (count) {
            const VkResult status = vkGetQueryPoolResults(v->dev, p.clock, p.clock_base, p.stamps, ticks.size() * sizeof(Stamp),
                                                          ticks.data(), sizeof(Stamp),
                                                          VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
            if (status != VK_SUCCESS && status != VK_NOT_READY) count = 0;
            while (count && !ticks[count - 1].available) count--;
        }
        const bool timed = count != 0;
        const uint64_t last = timed ? ticks[count - 1].tick : 0;
        // Anchor the first range at completion. Continue on the device clock across submissions, including
        // wrap on queues with fewer than 64 valid bits. A late poll must not make a report lie in the future.
        const uint64_t mask = timed ? UINT64_MAX >> (64 - v->timestamp_bits) : 0;
        const double period = v->props.limits.timestampPeriod;
        uint64_t end = 0;
        if (timed) {
            end = plat_now_ns();
            const double delta = ((last - q->last_tick) & mask) * period;
            if (q->last_ns && end >= q->last_ns && delta < (double)(end - q->last_ns))
                end = q->last_ns + (uint64_t)delta;
        }
        uint64_t previous = q->last_ns;
        uint32_t at = 0;
        Resolved out;
        out.fence = p.fence;
        for (int64_t e : p.ev) {
            if (e >= 0) {
                if (ok) q->carry += r[(size_t)e];
                else q->carry_unknown = 1;   // (its batch was dropped)
            } else if (e == EV_REPEAT_TIME) {
                // Only emitted after a timestamp in this submission. Preserve unavailable reports too.
                out.v.push_back(out.v.back());
            } else if (e == EV_TIME) {
                uint64_t value = CG_COUNTER_UNKNOWN;
                if (at < count && ticks[at].available) {
                    const double back = ((last - ticks[at].tick) & mask) * period;
                    // Some drivers leave a stale slot between valid stamps. Keep that report at the
                    // preceding boundary instead of returning a negative interval to the guest.
                    if (back <= (double)end) value = end - (uint64_t)back;
                    if (value == CG_COUNTER_UNKNOWN || value < previous) value = previous ? previous : CG_COUNTER_UNKNOWN;
                }
                if (value == CG_COUNTER_UNKNOWN && timed) value = previous ? previous : end;
                if (value != CG_COUNTER_UNKNOWN) previous = value;
                out.v.push_back(value);
                at++;
            } else if (e == EV_RESET) {
                q->carry = 0, q->carry_unknown = 0;
            } else if (e == EV_UNKNOWN) {
                q->carry_unknown = 1;
            } else {
                // the first report past draws not counted is unknown; the later ones count on without them (a game
                // that never resets reads differences of reports, which stay right)
                out.v.push_back(q->carry_unknown ? CG_COUNTER_UNKNOWN : q->carry);
                q->unknown += q->carry_unknown;
                q->carry_unknown = 0;
            }
        }
        if (p.qp) q->free_pools.push_back(FreePool{p.qp, p.cap});
        q->release_clock(p);
        if (timed) q->last_tick = last, q->last_ns = end;
        if (!out.v.empty()) {
            q->resolved.push_back(std::move(out));
            if (q->resolved.size() > 256) q->resolved.pop_front();
        }
        q->pending.pop_front();
    }
}

VkQueryPool pool_get(Vk *v, std::vector<FreePool> &pools, VkQueryType type, uint32_t need, uint32_t *cap) {   // (under q->lock)
    for (size_t i = 0; i < pools.size(); i++)
        if (pools[i].cap >= need) {
            VkQueryPool p = pools[i].qp;
            *cap = pools[i].cap;
            pools[i] = pools.back(), pools.pop_back();
            return p;
        }
    uint32_t n = type == VK_QUERY_TYPE_TIMESTAMP ? 16 : 256;
    while (n < need) n *= 2;
    VkQueryPoolCreateInfo ci = {VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, nullptr, 0, type, n, 0};
    VkQueryPool p = VK_NULL_HANDLE;
    if (vkCreateQueryPool(v->dev, &ci, nullptr, &p) != VK_SUCCESS) return VK_NULL_HANDLE;
    *cap = n;
    return p;
}

}   // namespace

void vk_query_batch_begin(Vk *v, const Schedule &s, VkCommandBuffer cb) {
    v->query_live = 0;
    if (!v->queries && s.query_ops.empty() && !s.timestamp_count) return;
    Queries *q = qs(v);
    const auto &draws = s.query_draws;
    const auto &next = s.query_ops;
    // a report the batch begins with, no reset before it, after trailing draws an earlier batch did not count: that
    // report is unknown, and from now on trailing draws are counted
    int started = q->started;
    if (!next.empty()) {
        if (q->uncounted && next[0] == CG_COUNTER_REPORT) q->tail = 1;
        q->uncounted = 0;
    }
    q->live.assign(draws.size(), 0);
    q->seg = 0, q->active = 0;
    q->cur = Pending{};
    uint32_t need = 0;
    for (size_t k = 0; k < draws.size(); k++) {
        int reads = k < next.size() ? next[k] == CG_COUNTER_REPORT : q->tail;
        q->live[k] = started && reads;
        if (q->live[k]) need += draws[k];
        if (k < next.size()) started = 1;
    }
    // trailing draws a later report may read, not counted: that count is unknown until the next reset
    q->tail_unknown = started && !q->tail && draws.back();
    q->uncounted |= q->tail_unknown;
    plat_mutex_lock(&q->lock);
    uint64_t done = 0;
    vk_timeline_poll(v->dev, v->timeline, &done);
    resolve(v, q, done);
    if (need) {
        need *= 2;   // (a geometry-emulated draw issues twice)
        q->cur.qp = pool_get(v, q->free_pools, VK_QUERY_TYPE_OCCLUSION, need, &q->cur.cap);
    }
    if (s.timestamp_count && v->has_timestamps) {
        Pending &p = q->cur;
        // A Metal timestamp heap is scarce. Share a pool across in-flight submissions.
        // A slice stays reserved until resolve consumes the results under this lock.
        if (s.timestamp_count <= Queries::slice) {
            if (!q->shared_clock) {
                const VkQueryPoolCreateInfo ci = {VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, nullptr, 0,
                                                  VK_QUERY_TYPE_TIMESTAMP, Vk::NBATCH * Queries::slice, 0};
                if (vkCreateQueryPool(v->dev, &ci, nullptr, &q->shared_clock) != VK_SUCCESS)
                    q->shared_clock = VK_NULL_HANDLE;
            }
            for (uint32_t i = 0; q->shared_clock && i < Vk::NBATCH; ++i) {
                if (q->busy[i]) continue;
                q->busy[i] = true;
                p.clock = q->shared_clock;
                p.clock_base = i * Queries::slice;
                p.clock_cap = Queries::slice;
                break;
            }
        }
        if (!p.clock)
            p.clock = pool_get(v, q->free_clocks, VK_QUERY_TYPE_TIMESTAMP, s.timestamp_count, &p.clock_cap);
    }
    plat_mutex_unlock(&q->lock);
    if (q->cur.clock) vkCmdResetQueryPool(cb, q->cur.clock, q->cur.clock_base, s.timestamp_count);
    if (q->cur.qp) vkCmdResetQueryPool(cb, q->cur.qp, 0, q->cur.cap);
    sync_query_live(v);
}

void vk_query_op(Vk *v, VkCommandBuffer cb, int op, bool repeat) {
    Queries *q = qs(v);
    if (op == CG_COUNTER_TIMESTAMP || op == CG_COUNTER_TIMESTAMP_TOP) {
        Pending &p = q->cur;
        if (repeat && !p.ev.empty() && (p.ev.back() == EV_TIME || p.ev.back() == EV_REPEAT_TIME)) {
            p.ev.push_back(EV_REPEAT_TIME);
            return;
        }
        if (p.clock && p.stamps < p.clock_cap) {
            const auto stage = op == CG_COUNTER_TIMESTAMP_TOP ? VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT
                                                              : VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
            vkCmdWriteTimestamp2(cb, stage, p.clock, p.clock_base + p.stamps++);
        }
        p.ev.push_back(EV_TIME);
        return;
    }
    if (q->seg + 1 < q->live.size()) q->seg++;
    q->started = 1;
    q->cur.ev.push_back(op == CG_COUNTER_RESET ? EV_RESET : EV_REPORT);
    q->reports += op == CG_COUNTER_REPORT;
    sync_query_live(v);
}

bool vk_query_draw(Vk *v, VkCommandBuffer cb, int end) {
    Queries *q = (Queries *)v->queries;
    if (!v->query_live) return false;
    if (end) {
        if (!q->active) return false;
        vkCmdEndQuery(cb, q->cur.qp, q->cur.used - 1);
        q->active = 0;
        return true;
    }
    if (!q->cur.qp || q->cur.used >= q->cur.cap) {
        q->cur.ev.push_back(EV_UNKNOWN);
        return false;
    }
    vkCmdBeginQuery(cb, q->cur.qp, q->cur.used, v->has_precise_occlusion ? VK_QUERY_CONTROL_PRECISE_BIT : 0);
    q->cur.ev.push_back((int64_t)q->cur.used++);
    q->active = 1;
    return true;
}

void vk_query_batch_end(Vk *v, uint64_t fence) {
    v->query_live = 0;
    Queries *q = (Queries *)v->queries;
    if (!q) return;
    q->live.clear(), q->seg = 0, q->active = 0;
    if (q->tail_unknown) q->cur.ev.push_back(EV_UNKNOWN), q->tail_unknown = 0;
    if (q->cur.ev.empty() && !q->cur.clock && !q->cur.qp) return;
    q->cur.fence = fence;
    plat_mutex_lock(&q->lock);
    q->pending.push_back(std::move(q->cur));
    plat_mutex_unlock(&q->lock);
    q->cur = Pending{};
}

uint32_t vk_query_results(Vk *v, uint64_t fence, uint64_t *out, uint32_t max) {
    Queries *q = (Queries *)__atomic_load_n(&v->queries, __ATOMIC_ACQUIRE);
    if (!q) return 0;
    uint64_t done = 0;
    vk_timeline_poll(v->dev, v->timeline, &done);
    uint32_t n = 0;
    plat_mutex_lock(&q->lock);
    resolve(v, q, done);
    // (asked in fence order: the batches before this one are not asked again; this one may be, with a larger out)
    while (!q->resolved.empty() && q->resolved.front().fence < fence) q->resolved.pop_front();
    if (!q->resolved.empty() && q->resolved.front().fence == fence) {
        const std::vector<uint64_t> &r = q->resolved.front().v;
        n = (uint32_t)r.size();
        for (uint32_t i = 0; i < n && i < max; i++) out[i] = r[i];
    }
    plat_mutex_unlock(&q->lock);
    return n;
}

void vk_query_free(Vk *v) {   // (the device idle)
    v->query_live = 0;
    Queries *q = (Queries *)v->queries;
    if (!q) return;
    if (q->reports) vk_log(v, "core: samples-passed counter: %llu reports, %llu unknown", (unsigned long long)q->reports,
                           (unsigned long long)q->unknown);
    for (const Pending &p : q->pending)
        if (p.qp) vkDestroyQueryPool(v->dev, p.qp, nullptr);
    if (q->cur.qp) vkDestroyQueryPool(v->dev, q->cur.qp, nullptr);
    for (const FreePool &p : q->free_pools) vkDestroyQueryPool(v->dev, p.qp, nullptr);
    for (const Pending &p : q->pending)
        q->release_clock(p);
    q->release_clock(q->cur);
    if (q->shared_clock) vkDestroyQueryPool(v->dev, q->shared_clock, nullptr);
    for (const FreePool &p : q->free_clocks) vkDestroyQueryPool(v->dev, p.qp, nullptr);
    delete q;
    v->queries = nullptr;
}

}   // namespace cg
