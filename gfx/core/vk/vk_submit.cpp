// SPDX-License-Identifier: GPL-3.0-or-later
#include "vk_int.h"
#include "../submit_trace.h"
#include <cstdlib>
#include <cstring>

namespace cg {

struct SubmitPart {
    VkCommandBuffer cb;
    uint64_t seq, fence, batch, queued;
    Cmd *cmd;
};

struct SubmitWork {
    SubmitPart part{};
    void (*encode)(Vk *, void *) = nullptr;
    void *job = nullptr;
    uint64_t queued = 0;
};

static thread_local Vk *recording_on;

struct SubmitRecorder {
    Vk *v;
    PlatThread *thread = nullptr;
    PlatMutex mutex;
    PlatCond changed;
    std::vector<SubmitWork> work;
    uint64_t posted = 0, issued = 0;
    bool stop = false;

    SubmitRecorder(Vk *owner, unsigned depth) : v(owner), work(depth) {
        plat_mutex_init(&mutex);
        plat_cond_init(&changed);
    }
};

bool vk_submit_terminal(Vk *v) {
    return v->device_lost.load(std::memory_order_acquire) ||
           v->submit_error.load(std::memory_order_acquire) != VK_SUCCESS;
}

bool vk_submit_part_failed(Vk *v, uint64_t batch, uint64_t seq) {
    if (!v->has_failed_batches.load(std::memory_order_acquire)) return false;
    plat_mutex_lock(&v->submit_fail_lock);
    const auto it = v->failed_batches.find(batch);
    const bool failed = it != v->failed_batches.end() && it->second <= seq;
    plat_mutex_unlock(&v->submit_fail_lock);
    return failed;
}

bool vk_submit_failed(Vk *v, uint64_t batch) {
    if (!batch) return vk_submit_terminal(v);
    if (vk_submit_part_failed(v, batch, UINT64_MAX)) return true;
    return vk_submit_terminal(v) && batch > v->completed.load(std::memory_order_acquire);
}

void vk_submit_reject(Vk *v, uint64_t batch) {
    plat_mutex_lock(&v->submit_fail_lock);
    v->failed_batches.emplace(batch, UINT64_MAX);
    v->has_failed_batches.store(true, std::memory_order_release);
    plat_mutex_unlock(&v->submit_fail_lock);
}

uint64_t vk_submit_completed(Vk *v, uint64_t done) {
    if (v->has_failed_batches.load(std::memory_order_acquire)) {
        plat_mutex_lock(&v->submit_fail_lock);
        while (done && v->failed_batches.count(done)) --done;
        plat_mutex_unlock(&v->submit_fail_lock);
    }
    uint64_t old = v->completed.load(std::memory_order_acquire);
    while (old < done && !v->completed.compare_exchange_weak(old, done)) {}
    return std::max(done, old);
}

void vk_submit_reclaim(Vk *v) {
    if (vk_submit_terminal(v) || !v->submit_oom.exchange(false)) return;
    vk_submit_drain(v);
    if (vk_submit_terminal(v)) return;
    if (vk_wait_all(v, "submit_oom_reclaim") != VK_SUCCESS) return;
    uint64_t done = 0;
    VkResult result = vk_timeline_poll(v->dev, v->timeline, &done);
    if (result == VK_SUCCESS) {
        vk_mem_reclaim_pools(v, done);
        vk_img_evict(v, 128ull << 20, 1);
    } else vk_device_lost(v, result);
}

void vk_initial_layout(Vk *v, VkCommandBuffer cb, const VkImageMemoryBarrier2 &barrier) {
    if (cb == v->cur_cb && v->cur_cmd >= 0)
        v->cmds[(size_t)v->cur_cmd].initial_layouts.push_back(barrier);
    VkDependencyInfo di = {VK_STRUCTURE_TYPE_DEPENDENCY_INFO, nullptr, 0, 0, nullptr, 0, nullptr, 1, &barrier};
    vkCmdPipelineBarrier2(cb, &di);
}

#ifndef __PROSPERO__
// Later command buffers can already refer to images in GENERAL. Establish their initial
// layout without running any of the discarded commands.
static VkResult repair_layouts(Vk *v, const SubmitPart &part, const VkSubmitInfo2 &submit) {
    Cmd &cmd = *part.cmd;
    if (!cmd.layout_repair) {
        VkCommandBufferAllocateInfo ai = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr,
                                          cmd.pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
        VkResult result = vkAllocateCommandBuffers(v->dev, &ai, &cmd.layout_repair);
        if (result != VK_SUCCESS) return result;
    }
    VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    VkResult result = vkBeginCommandBuffer(cmd.layout_repair, &bi);
    if (result != VK_SUCCESS) return result;
    const auto &layouts = cmd.initial_layouts;
    VkDependencyInfo di = {VK_STRUCTURE_TYPE_DEPENDENCY_INFO, nullptr, 0, 0, nullptr,
                           0, nullptr, (uint32_t)layouts.size(), layouts.data()};
    vkCmdPipelineBarrier2(cmd.layout_repair, &di);
    result = vkEndCommandBuffer(cmd.layout_repair);
    if (result != VK_SUCCESS) return result;
    VkCommandBufferSubmitInfo cbi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, cmd.layout_repair, 0};
    VkSubmitInfo2 si = submit;
    si.pCommandBufferInfos = &cbi;
    plat_mutex_lock(&v->qlock);
    result = vkQueueSubmit2(v->q, 1, &si, VK_NULL_HANDLE);
    plat_mutex_unlock(&v->qlock);
    return result;
}

static VkResult retire_failed_part(Vk *v, const SubmitPart &part) {
    // Keep the allocation timelines ordered with earlier GPU work.
    const uint64_t previous = part.seq - 1;
    if (previous) {
        VkSemaphoreWaitInfo wi = {VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO, nullptr, 0, 1, &v->seq_tl, &previous};
        VkResult result = vkWaitSemaphores(v->dev, &wi, UINT64_MAX);
        if (result != VK_SUCCESS) return result;
    }
    VkSemaphoreSignalInfo seq = {VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO, nullptr, v->seq_tl, part.seq};
    VkResult result = vkSignalSemaphore(v->dev, &seq);
    if (result == VK_SUCCESS && part.fence) {
        VkSemaphoreSignalInfo fence = {VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO, nullptr, v->timeline, part.fence};
        result = vkSignalSemaphore(v->dev, &fence);
    }
    return result;
}

#endif

static VkResult submit_status(Vk *v) {
    const VkResult result = v->submit_error.load(std::memory_order_acquire);
    if (result != VK_SUCCESS) return result;
    return v->device_lost.load(std::memory_order_acquire) ? VK_ERROR_DEVICE_LOST : VK_SUCCESS;
}

// The driver can still own allocations after a timeout. Publish terminal failure without
// polling it, repairing commands, signaling a timeline, or taking the queue lock.
static void issue_failed(SubmitRecorder &r, VkResult result, const char *site) {
    VkResult ok = VK_SUCCESS;
    if (r.v->submit_error.compare_exchange_strong(ok, result, std::memory_order_acq_rel))
        vk_log(r.v, "[RED] core: strict IMPORT issue failed at %s (%d); retaining unproven storage", site, (int)result);
    r.stop = true;
    plat_cond_broadcast(&r.changed);
}

static VkResult issue_part(Vk *v, const SubmitPart &part, bool strict_worker = false) {
    Ps5CpuScope cpu(PS5_CPU_SUBMIT);
    Batch *import_batch = v->strict_import && !strict_worker ? v->batch : nullptr;
    SubmitTrace *trace = strict_worker ? nullptr : v->submit_trace;
    const uint64_t start = trace ? plat_now_ns() : 0;
    VkResult result = v->submit_error.load(std::memory_order_acquire);
    if (v->device_lost.load(std::memory_order_acquire)) result = VK_ERROR_DEVICE_LOST;
    const bool terminal = result != VK_SUCCESS;
    const bool dropped = !terminal && vk_submit_part_failed(v, part.batch, part.seq);
    if (dropped && v->strict_import && v->async_parts) return VK_ERROR_INITIALIZATION_FAILED;
    if (!terminal && !dropped) {
        ImportDetailScope detail(import_batch, IF_CMD_END);
        WaitTiming timing("command_end", part.batch, 0, 0, part.seq);
        result = vkEndCommandBuffer(part.cb);
    }
    const uint64_t ended = trace ? plat_now_ns() : 0;
    uint64_t driver = 0;
    uint64_t driver_end = 0;
    SubmitSample *profile = submit_sample;
    VkSemaphoreSubmitInfo sig[2] = {
        {VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, v->seq_tl, part.seq, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0},
        {VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, v->timeline, part.fence, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0}};
    VkCommandBufferSubmitInfo cbi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, part.cb, 0};
    VkSubmitInfo2 si = {VK_STRUCTURE_TYPE_SUBMIT_INFO_2, nullptr, 0, 0, nullptr, 1, &cbi, part.fence ? 2u : 1u, sig};
    if (result == VK_SUCCESS && !dropped) {
        if (v->watch_thread) vk_watch_submit(v, *part.cmd);
        WaitTiming lock("queue_lock", part.batch, 0, 0, part.seq);
        {
            ImportDetailScope detail(import_batch, IF_QUEUE_LOCK);
            plat_mutex_lock(&v->qlock);
        }
        lock.stop();
        if (trace || profile) driver = plat_now_ns();
        {
            ImportDetailScope detail(import_batch, IF_QUEUE_ISSUE);
            WaitTiming timing("queue_submit", part.batch, 0, 0, part.seq);
            result = vk_submit_terminal(v) ? VK_ERROR_DEVICE_LOST : vkQueueSubmit2(v->q, 1, &si, VK_NULL_HANDLE);
        }
        if (driver) driver_end = plat_now_ns();
        plat_mutex_unlock(&v->qlock);
        if (profile) {
            profile->value[SM_QUEUE_NS] += driver_end - driver;
            if (profile->first_queue_start) {
                profile->value[SM_FIRST_QUEUE_NS] += driver - profile->first_queue_start;
                profile->value[SM_FIRST_QUEUE_COUNT]++;
                profile->first_queue_start = 0;
            }
        }
    }
    const uint64_t end = trace ? plat_now_ns() : 0;
    if (!(v->strict_import && v->async_parts) &&
        !terminal && (dropped || result != VK_SUCCESS) && !vk_submit_terminal(v)) {
        if (!dropped) {
            plat_mutex_lock(&v->submit_fail_lock);
            v->failed_batches.emplace(part.batch, part.seq);
            v->has_failed_batches.store(true, std::memory_order_release);
            plat_mutex_unlock(&v->submit_fail_lock);
            vk_log(v, "core: command submission failed (%d), batch %llu part %llu", (int)result,
                   (unsigned long long)part.batch, (unsigned long long)part.seq);
            if (result == VK_ERROR_OUT_OF_HOST_MEMORY || result == VK_ERROR_OUT_OF_DEVICE_MEMORY)
                v->submit_oom.store(true, std::memory_order_release);
        }
        VkResult retire = result;
#ifndef __PROSPERO__
        if (retire != VK_ERROR_DEVICE_LOST)
            retire = part.cmd->initial_layouts.empty() ? retire_failed_part(v, part) : repair_layouts(v, part, si);
#endif
        if (retire != VK_SUCCESS) {
            uint64_t done = 0;
            if (vk_timeline_poll(v->dev, v->timeline, &done) == VK_SUCCESS) vk_submit_completed(v, done);
            if (retire != VK_ERROR_DEVICE_LOST)
                vk_log(v, "core: could not retire failed submission (%d)", (int)retire);
            vk_sync_failed(v, retire, "retire failed submission");
        }
    }
    if (trace) trace->issued(part.fence, part.queued, start, ended, driver, driver_end ? driver_end : end,
                             !dropped && result == VK_SUCCESS);
    return result;
}

static void recorder_main(void *arg) {
    SubmitRecorder &r = *(SubmitRecorder *)arg;
    if (r.v->host.recorder_thread) r.v->host.recorder_thread(r.v->host.user, 1);
    recording_on = r.v;
    plat_mutex_lock(&r.mutex);
    const bool strict = r.v->strict_import;
    for (;;) {
        while (r.issued == r.posted && !r.stop) plat_cond_wait(&r.changed, &r.mutex);
        if (r.stop && (strict || r.issued == r.posted)) break;
        const SubmitWork job = r.work[r.issued % r.work.size()];
        plat_mutex_unlock(&r.mutex);
        if (job.encode) {
            if (job.queued) r.v->submit_trace->sample(SubmitTrace::ENCODE_QUEUE, plat_now_ns() - job.queued);
            job.encode(r.v, job.job);
        } else {
            const uint64_t start = strict && r.v->import_stats ? plat_now_ns() : 0;
            const VkResult result = issue_part(r.v, job.part, strict);
            if (start) {
                r.v->import_issue_ns.fetch_add(plat_now_ns() - start, std::memory_order_relaxed);
                r.v->import_issue_count.fetch_add(1, std::memory_order_relaxed);
            }
            if (strict) {
                plat_mutex_lock(&r.mutex);
                if (result != VK_SUCCESS || vk_submit_terminal(r.v)) {
                    issue_failed(r, result != VK_SUCCESS ? result : submit_status(r.v), "command submit");
                    break;
                }
                r.v->issued_part.store(job.part.seq, std::memory_order_release);
                if (job.part.fence) r.v->issued_fence.store(job.part.fence, std::memory_order_release);
                ++r.issued;
                plat_cond_broadcast(&r.changed);
                continue;
            }
            r.v->issued_part.store(job.part.seq, std::memory_order_release);
        }
        plat_mutex_lock(&r.mutex);
        ++r.issued;
        plat_cond_broadcast(&r.changed);
    }
    plat_mutex_unlock(&r.mutex);
    if (r.v->host.recorder_thread && !(strict && vk_submit_terminal(r.v)))
        r.v->host.recorder_thread(r.v->host.user, 0);
}

void vk_submit_start(Vk *v) {
    const char *parts = getenv("CG_VK_ASYNC_SUBMIT");
    const char *encode = getenv("CG_VK_ASYNC_ENCODE");
    const char *import = getenv("CG_VK_ASYNC_IMPORT_PARTS");
#ifdef __PROSPERO__
    const bool import_issue = !import || !strcmp(import, "1");
#else
    const bool import_issue = import && !strcmp(import, "1");
#endif
    const bool strict_parts = v->strict_import && v->mem_mode == CG_MEM_IMPORT && import_issue;
    const bool async_parts = strict_parts || (v->mem_mode == CG_MEM_MIRROR && (!parts || !strcmp(parts, "1")));
    const bool async_encode = v->mem_mode == CG_MEM_MIRROR && encode && !strcmp(encode, "1");
    if (!async_parts && !async_encode) {
        if (v->mem_mode == CG_MEM_IMPORT && parts && !strcmp(parts, "1"))
            vk_log(v, "core: asynchronous command submission unavailable with imported guest memory");
        return;
    }
    if (v->cfg && v->cfg->no_async_submit) {
        if (parts || async_encode) vk_log(v, "core: front end requested inline command submission");
        return;
    }
    // Recovery of queued parts references the command slot until its completion marker.
    if (async_parts) v->cmds.reserve(Vk::CMD_MAX);
    unsigned depth = 8;
    if (const char *s = v->strict_import ? getenv("CG_VK_ASYNC_SUBMIT_DEPTH") : nullptr) {
        char *end;
        const unsigned long n = strtoul(s, &end, 10);
        if (*s >= '0' && *s <= '9' && !*end && n >= 1 && n <= Vk::CMD_MAX) depth = (unsigned)n;
        else vk_log(v, "core: invalid CG_VK_ASYNC_SUBMIT_DEPTH; using %u", depth);
    }
    auto *r = new SubmitRecorder(v, depth);
    r->thread = plat_thread_new_ex(recorder_main, r, "cg-submit", async_encode ? 8u << 20 : 512u << 10);
    if (!r->thread) {
        delete r;
        vk_log(v, "core: asynchronous command submission thread could not start");
        return;
    }
    v->submit_recorder = r;
    v->async_parts = async_parts, v->async_encode = async_encode;
    if (async_parts)
        vk_log(v, "core: asynchronous command submission enabled%s (up to %u parts in the CPU queue)",
               strict_parts ? " for strict IMPORT" : "", depth);
    if (async_encode)
        vk_log(v, "core: asynchronous encoding enabled (one prepared batch ahead of the producer)");
}

// Called with the recorder mutex. Condition waits release it and never require qlock.
template <typename Ready>
static VkResult wait_for_issue(SubmitRecorder &r, Ready ready, const char *site, uint64_t timeout_ns = UINT64_MAX) {
    if (!r.v->strict_import) {
        while (!ready()) plat_cond_wait(&r.changed, &r.mutex);
        return VK_SUCCESS;
    }
    uint64_t progress = r.issued, since = 0, start = 0;
    for (;;) {
        if (const VkResult result = submit_status(r.v); result != VK_SUCCESS) return result;
        if (ready()) return VK_SUCCESS;
        const uint64_t now = plat_now_ns();
        if (!start) start = now;
        if (!since || progress != r.issued) since = now, progress = r.issued;
        const uint64_t elapsed = now - since;
        if (elapsed >= r.v->retire_timeout_ns) {
            issue_failed(r, VK_TIMEOUT, site);
            return VK_TIMEOUT;
        }
        if (now - start >= timeout_ns) return VK_NOT_READY;
        plat_cond_wait_ns(&r.changed, &r.mutex, std::min(r.v->retire_timeout_ns - elapsed, timeout_ns - (now - start)));
    }
}

VkResult vk_submit_wait_issue(Vk *v, uint64_t value, bool fence, uint64_t timeout_ns) {
    if (!v->strict_import || !v->async_parts || !value) return VK_SUCCESS;
    if (!v->submit_recorder) return submit_status(v);
    SubmitRecorder &r = *v->submit_recorder;
    const auto &marker = fence ? v->issued_fence : v->issued_part;
    if (marker.load(std::memory_order_acquire) >= value) return submit_status(v);
    WaitTiming timing(fence ? "batch_issue" : "part_issue", fence ? value : 0, 0, 0, fence ? 0 : value);
    plat_mutex_lock(&r.mutex);
    const VkResult result = wait_for_issue(r, [&] { return marker.load(std::memory_order_acquire) >= value; },
                                           fence ? "batch issue" : "part issue", timeout_ns);
    plat_mutex_unlock(&r.mutex);
    return result;
}

static VkResult drain(Vk *v, const Vk::PoolSet *set) {
    SubmitRecorder *r = v->submit_recorder;
    if (!r || recording_on == v) return VK_SUCCESS;
    plat_mutex_lock(&r->mutex);
    const bool targeted = set && v->pool_targeted_drain;
    const uint64_t target = targeted ? set->recorder_use : r->posted;
    const uint64_t start = v->submit_trace && r->issued < target ? plat_now_ns() : 0;
    if (set) {
        if (r->issued >= target)
            submit_count(r->issued < r->posted ? SM_POOL_RECORDER_BYPASS : SM_POOL_RECORDER_READY);
        else submit_count(targeted ? SM_POOL_RECORDER_WAIT : SM_POOL_RECORDER_FULL_WAIT);
    }
    const char *site = targeted ? "descriptor_recorder_use" : "recorder_drain";
    VkResult result = v->strict_import ? submit_status(v) : VK_SUCCESS;
    if (result == VK_SUCCESS && r->issued < target) {
        WaitTiming timing(site, target, r->posted, r->issued);
        result = wait_for_issue(*r, [&] { return r->issued >= target; }, site);
    }
    plat_mutex_unlock(&r->mutex);
    if (start) v->submit_trace->sample(SubmitTrace::RECORDER_DRAIN, plat_now_ns() - start);
    return result;
}

VkResult vk_submit_drain(Vk *v) {
    return drain(v, nullptr);
}

VkResult vk_submit_drain_pool(Vk *v, const Vk::PoolSet &set) {
    return drain(v, &set);
}

void vk_submit_stop(Vk *v) {
    SubmitRecorder *r = v->submit_recorder;
    if (!r) return;
    const VkResult drained = vk_submit_drain(v);
    plat_mutex_lock(&r->mutex);
    r->stop = true;
    plat_cond_broadcast(&r->changed);
    plat_mutex_unlock(&r->mutex);
    if (v->strict_import) {
        if (drained != VK_SUCCESS) v->quarantine = true;
        if (!plat_thread_join_ns(r->thread, drained == VK_SUCCESS ? v->retire_timeout_ns : 0)) {
            plat_mutex_lock(&r->mutex);
            issue_failed(*r, VK_TIMEOUT, "worker shutdown");
            plat_mutex_unlock(&r->mutex);
            v->quarantine = true;
            return;
        }
    } else plat_thread_join(r->thread);
    v->submit_recorder = nullptr;
    v->async_parts = false;
    delete r;
}

static VkResult enqueue(Vk *v, SubmitWork job) {
    SubmitRecorder *r = v->submit_recorder;
    SubmitTrace *trace = v->submit_trace;
    plat_mutex_lock(&r->mutex);
    const uint64_t start = trace && r->posted - r->issued == r->work.size() ? plat_now_ns() : 0;
    VkResult result = v->strict_import ? submit_status(v) : VK_SUCCESS;
    if (result == VK_SUCCESS && r->posted - r->issued == r->work.size()) {
        WaitTiming timing("recorder_full", job.part.batch, 0, 0, job.part.seq);
        result = wait_for_issue(*r, [&] { return r->posted - r->issued < r->work.size(); }, "recorder_full");
    }
    if (result != VK_SUCCESS) {
        plat_mutex_unlock(&r->mutex);
        return result;
    }
    if (trace) {
        job.queued = plat_now_ns();
        if (start) trace->sample(SubmitTrace::RECORDER_FULL, job.queued - start);
        if (!job.encode) {
            job.part.queued = job.queued;
            trace->posted((unsigned)(r->posted - r->issued + 1));
        }
    }
    r->work[r->posted++ % r->work.size()] = job;
    if (job.part.cmd) {
        for (uint32_t bits = job.part.cmd->pool_bindings; bits; bits &= bits - 1)
            v->pool_sets[std::countr_zero(bits)].recorder_use = r->posted;
    }
    plat_cond_broadcast(&r->changed);
    plat_mutex_unlock(&r->mutex);
    return VK_SUCCESS;
}

void vk_submit_encode(Vk *v, void (*run)(Vk *, void *), void *job) {
    enqueue(v, {{}, run, job, 0});
}

VkResult vk_submit_part(Vk *v, Cmd &cmd, uint64_t fence, bool inline_part) {
    SubmitPart part{cmd.cb, cmd.seq, fence, cmd.fence, 0, &cmd};
    VkResult result;
    if (!v->async_parts || inline_part || recording_on == v || (v->strict_import && v->submit_trace)) {
        const VkResult drained = vk_submit_drain(v);
        if (drained != VK_SUCCESS) return drained;
        if (v->strict_import && v->async_parts) {
            result = issue_part(v, part);
            SubmitRecorder &r = *v->submit_recorder;
            plat_mutex_lock(&r.mutex);
            if (result == VK_SUCCESS && vk_submit_terminal(v)) result = submit_status(v);
            if (result != VK_SUCCESS) issue_failed(r, result, "inline ordered part");
            else {
                v->issued_part.store(part.seq, std::memory_order_release);
                if (part.fence) v->issued_fence.store(part.fence, std::memory_order_release);
                plat_cond_broadcast(&r.changed);
            }
            plat_mutex_unlock(&r.mutex);
        } else {
            result = issue_part(v, part);
            v->issued_part.store(part.seq, std::memory_order_release);
            if (v->strict_import && part.fence && result == VK_SUCCESS)
                v->issued_fence.store(part.fence, std::memory_order_release);
        }
    } else result = enqueue(v, {part});
    return result;
}

}
