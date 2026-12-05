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
};

struct SubmitRecorder {
    static constexpr unsigned CAP = 8;
    Vk *v;
    PlatThread *thread = nullptr;
    PlatMutex mutex;
    PlatCond changed;
    std::array<SubmitPart, CAP> parts{};
    uint64_t posted = 0, issued = 0;
    bool stop = false;

    explicit SubmitRecorder(Vk *owner) : v(owner) {
        plat_mutex_init(&mutex);
        plat_cond_init(&changed);
    }
};

uint64_t vk_submit_limit(Vk *v, uint64_t done) {
    const uint64_t failed = v->failed_batch.load(std::memory_order_acquire);
    return failed && done >= failed ? failed - 1 : done;
}

static void retire_failed_part(Vk *v, const SubmitPart &part) {
    // The host signals are for allocator progress. The failed batch and its successors
    // are excluded from guest-visible completion and from readback publication.
    const uint64_t previous = part.seq - 1;
    if (previous) {
        VkSemaphoreWaitInfo wi = {VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO, nullptr, 0, 1, &v->seq_tl, &previous};
        if (vkWaitSemaphores(v->dev, &wi, UINT64_MAX) != VK_SUCCESS) return;
    }
    VkSemaphoreSignalInfo seq = {VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO, nullptr, v->seq_tl, part.seq};
    vkSignalSemaphore(v->dev, &seq);
    if (part.fence) {
        VkSemaphoreSignalInfo fence = {VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO, nullptr, v->timeline, part.fence};
        vkSignalSemaphore(v->dev, &fence);
    }
}

static VkResult issue_part(Vk *v, const SubmitPart &part) {
    SubmitTrace *trace = v->submit_trace;
    const uint64_t start = trace ? plat_now_ns() : 0;
    VkResult result = v->submit_error.load(std::memory_order_acquire);
    const bool first_attempt = result == VK_SUCCESS;
    if (first_attempt)
        result = v->device_lost.load(std::memory_order_acquire) ? VK_ERROR_DEVICE_LOST : vkEndCommandBuffer(part.cb);
    const uint64_t ended = trace ? plat_now_ns() : 0;
    uint64_t driver = 0;
    uint64_t driver_end = 0;
    SubmitSample *profile = submit_sample;
    if (result == VK_SUCCESS) {
        VkSemaphoreSubmitInfo sig[2] = {
            {VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, v->seq_tl, part.seq, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0},
            {VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, v->timeline, part.fence, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0}};
        VkCommandBufferSubmitInfo cbi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, part.cb, 0};
        VkSubmitInfo2 si = {VK_STRUCTURE_TYPE_SUBMIT_INFO_2, nullptr, 0, 0, nullptr, 1, &cbi, part.fence ? 2u : 1u, sig};
        plat_mutex_lock(&v->qlock);
        if (trace || profile) driver = plat_now_ns();
        result = vkQueueSubmit2(v->q, 1, &si, VK_NULL_HANDLE);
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
    if (result != VK_SUCCESS) {
        if (first_attempt) {
            v->failed_part.store(part.seq, std::memory_order_release);
            v->failed_batch.store(part.batch, std::memory_order_release);
            v->submit_error.store(result, std::memory_order_release);
            vk_log(v, "core: command submission failed (%d), batch %llu part %llu", (int)result,
                   (unsigned long long)part.batch, (unsigned long long)part.seq);
            vk_device_lost(v, result);
        }
        if (result != VK_ERROR_DEVICE_LOST) retire_failed_part(v, part);
    }
    if (trace) trace->issued(part.fence, part.queued, start, ended, driver, driver_end ? driver_end : end, result == VK_SUCCESS);
    return result;
}

static void recorder_main(void *arg) {
    SubmitRecorder &r = *(SubmitRecorder *)arg;
    plat_mutex_lock(&r.mutex);
    for (;;) {
        while (r.issued == r.posted && !r.stop) plat_cond_wait(&r.changed, &r.mutex);
        if (r.issued == r.posted && r.stop) break;
        const SubmitPart part = r.parts[r.issued % r.CAP];
        plat_mutex_unlock(&r.mutex);
        issue_part(r.v, part);
        plat_mutex_lock(&r.mutex);
        ++r.issued;
        plat_cond_broadcast(&r.changed);
    }
    plat_mutex_unlock(&r.mutex);
}

void vk_submit_start(Vk *v) {
    const char *enabled = getenv("CG_VK_ASYNC_SUBMIT");
    if (!enabled || strcmp(enabled, "1")) return;
    if (v->cfg && v->cfg->no_async_submit) {
        vk_log(v, "core: front end requested inline command submission");
        return;
    }
    if (v->mem_mode != CG_MEM_MIRROR) {
        vk_log(v, "core: asynchronous command submission unavailable with imported guest memory");
        return;
    }
    auto *r = new SubmitRecorder(v);
    r->thread = plat_thread_new_ex(recorder_main, r, "cg-submit", 512 << 10);
    if (!r->thread) {
        delete r;
        vk_log(v, "core: asynchronous command submission thread could not start");
        return;
    }
    v->submit_recorder = r;
    vk_log(v, "core: asynchronous command submission enabled (up to %u parts in the CPU queue)", r->CAP);
}

void vk_submit_drain(Vk *v) {
    SubmitRecorder *r = v->submit_recorder;
    if (!r) return;
    plat_mutex_lock(&r->mutex);
    const uint64_t target = r->posted;
    const uint64_t start = v->submit_trace && r->issued < target ? plat_now_ns() : 0;
    while (r->issued < target) plat_cond_wait(&r->changed, &r->mutex);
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

VkResult vk_submit_part(Vk *v, VkCommandBuffer cb, uint64_t seq, uint64_t fence, uint64_t batch, bool inline_part) {
    SubmitRecorder *r = v->submit_recorder;
    SubmitTrace *trace = v->submit_trace;
    SubmitPart part{cb, seq, fence, batch, 0};
    if (!r || inline_part) {
        vk_submit_drain(v);
        return issue_part(v, part);
    }
    plat_mutex_lock(&r->mutex);
    const uint64_t start = trace && r->posted - r->issued == r->CAP ? plat_now_ns() : 0;
    while (r->posted - r->issued == r->CAP) plat_cond_wait(&r->changed, &r->mutex);
    if (trace) {
        part.queued = plat_now_ns();
        if (start) trace->sample(SubmitTrace::RECORDER_FULL, part.queued - start);
        trace->posted((unsigned)(r->posted - r->issued + 1));
    }
    r->parts[r->posted++ % r->CAP] = part;
    plat_cond_broadcast(&r->changed);
    plat_mutex_unlock(&r->mutex);
    return VK_SUCCESS;
}

}
