// SPDX-License-Identifier: GPL-3.0-or-later
#include "vk_int.h"
#include "../submit_trace.h"
#include <array>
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
    static constexpr unsigned CAP = 8;
    Vk *v;
    PlatThread *thread = nullptr;
    PlatMutex mutex;
    PlatCond changed;
    std::array<SubmitWork, CAP> work{};
    uint64_t posted = 0, issued = 0;
    bool stop = false;

    explicit SubmitRecorder(Vk *owner) : v(owner) {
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
    vk_wait_all(v, "submit_oom_reclaim");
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

static VkResult issue_part(Vk *v, const SubmitPart &part) {
    SubmitTrace *trace = v->submit_trace;
    const uint64_t start = trace ? plat_now_ns() : 0;
    VkResult result = v->submit_error.load(std::memory_order_acquire);
    if (v->device_lost.load(std::memory_order_acquire)) result = VK_ERROR_DEVICE_LOST;
    const bool terminal = result != VK_SUCCESS;
    const bool dropped = !terminal && vk_submit_part_failed(v, part.batch, part.seq);
    if (!terminal && !dropped) {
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
        plat_mutex_lock(&v->qlock);
        lock.stop();
        if (trace || profile) driver = plat_now_ns();
        {
            WaitTiming timing("queue_submit", part.batch, 0, 0, part.seq);
            result = vkQueueSubmit2(v->q, 1, &si, VK_NULL_HANDLE);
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
    if (!terminal && (dropped || result != VK_SUCCESS)) {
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
        if (retire != VK_ERROR_DEVICE_LOST)
            retire = part.cmd->initial_layouts.empty() ? retire_failed_part(v, part) : repair_layouts(v, part, si);
        if (retire != VK_SUCCESS) {
            uint64_t done = 0;
            if (vk_timeline_poll(v->dev, v->timeline, &done) == VK_SUCCESS) vk_submit_completed(v, done);
            if (retire != VK_ERROR_DEVICE_LOST)
                vk_log(v, "core: could not retire failed submission (%d)", (int)retire);
            v->submit_error.store(retire, std::memory_order_release);
            vk_device_lost(v, retire);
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
    for (;;) {
        while (r.issued == r.posted && !r.stop) plat_cond_wait(&r.changed, &r.mutex);
        if (r.issued == r.posted && r.stop) break;
        const SubmitWork job = r.work[r.issued % r.CAP];
        plat_mutex_unlock(&r.mutex);
        if (job.encode) {
            if (job.queued) r.v->submit_trace->sample(SubmitTrace::ENCODE_QUEUE, plat_now_ns() - job.queued);
            job.encode(r.v, job.job);
        } else {
            issue_part(r.v, job.part);
        }
        plat_mutex_lock(&r.mutex);
        ++r.issued;
        plat_cond_broadcast(&r.changed);
    }
    plat_mutex_unlock(&r.mutex);
    if (r.v->host.recorder_thread) r.v->host.recorder_thread(r.v->host.user, 0);
}

void vk_submit_start(Vk *v) {
    const char *parts = getenv("CG_VK_ASYNC_SUBMIT");
    const char *encode = getenv("CG_VK_ASYNC_ENCODE");
    const bool async_parts = !parts || !strcmp(parts, "1");
    const bool async_encode = encode && !strcmp(encode, "1");
    if (!async_parts && !async_encode) return;
    if (v->cfg && v->cfg->no_async_submit) {
        if (parts || async_encode) vk_log(v, "core: front end requested inline command submission");
        return;
    }
    if (v->mem_mode != CG_MEM_MIRROR) {
        if (parts || async_encode) vk_log(v, "core: asynchronous command submission unavailable with imported guest memory");
        return;
    }
    // Recovery of queued parts references the command slot until its completion marker.
    if (async_parts) v->cmds.reserve(Vk::CMD_MAX);
    auto *r = new SubmitRecorder(v);
    r->thread = plat_thread_new_ex(recorder_main, r, "cg-submit", async_encode ? 8u << 20 : 512u << 10);
    if (!r->thread) {
        delete r;
        vk_log(v, "core: asynchronous command submission thread could not start");
        return;
    }
    v->submit_recorder = r;
    v->async_parts = async_parts, v->async_encode = async_encode;
    if (async_parts)
        vk_log(v, "core: asynchronous command submission enabled (up to %u parts in the CPU queue)", r->CAP);
    if (async_encode)
        vk_log(v, "core: asynchronous encoding enabled (one prepared batch ahead of the producer)");
}

void vk_submit_drain(Vk *v) {
    SubmitRecorder *r = v->submit_recorder;
    if (!r || recording_on == v) return;
    plat_mutex_lock(&r->mutex);
    const uint64_t target = r->posted;
    const uint64_t start = v->submit_trace && r->issued < target ? plat_now_ns() : 0;
    if (r->issued < target) {
        WaitTiming timing("recorder_drain");
        do plat_cond_wait(&r->changed, &r->mutex); while (r->issued < target);
    }
    plat_mutex_unlock(&r->mutex);
    if (start) v->submit_trace->sample(SubmitTrace::RECORDER_DRAIN, plat_now_ns() - start);
}

void vk_submit_stop(Vk *v) {
    SubmitRecorder *r = v->submit_recorder;
    if (!r) return;
    vk_submit_drain(v);
    plat_mutex_lock(&r->mutex);
    r->stop = true;
    plat_cond_broadcast(&r->changed);
    plat_mutex_unlock(&r->mutex);
    plat_thread_join(r->thread);
    v->submit_recorder = nullptr;
    delete r;
}

static void enqueue(Vk *v, SubmitWork job) {
    SubmitRecorder *r = v->submit_recorder;
    SubmitTrace *trace = v->submit_trace;
    plat_mutex_lock(&r->mutex);
    const uint64_t start = trace && r->posted - r->issued == r->CAP ? plat_now_ns() : 0;
    if (r->posted - r->issued == r->CAP) {
        WaitTiming timing("recorder_full", job.part.batch, 0, 0, job.part.seq);
        do plat_cond_wait(&r->changed, &r->mutex); while (r->posted - r->issued == r->CAP);
    }
    if (trace) {
        job.queued = plat_now_ns();
        if (start) trace->sample(SubmitTrace::RECORDER_FULL, job.queued - start);
        if (!job.encode) {
            job.part.queued = job.queued;
            trace->posted((unsigned)(r->posted - r->issued + 1));
        }
    }
    r->work[r->posted++ % r->CAP] = job;
    plat_cond_broadcast(&r->changed);
    plat_mutex_unlock(&r->mutex);
}

void vk_submit_encode(Vk *v, void (*run)(Vk *, void *), void *job) {
    enqueue(v, {{}, run, job, 0});
}

VkResult vk_submit_part(Vk *v, Cmd &cmd, uint64_t fence, bool inline_part) {
    SubmitPart part{cmd.cb, cmd.seq, fence, cmd.fence, 0, &cmd};
    if (!v->async_parts || inline_part || recording_on == v) {
        vk_submit_drain(v);
        return issue_part(v, part);
    }
    enqueue(v, {part});
    return VK_SUCCESS;
}

}
