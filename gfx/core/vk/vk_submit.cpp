// SPDX-License-Identifier: GPL-3.0-or-later
#include "vk_int.h"
#include "../submit_trace.h"

namespace cg {

struct SubmitPart {
    VkCommandBuffer cb;
    uint64_t seq, fence, batch;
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
    if (trace) trace->issued(part.fence, 0, start, ended, driver, driver_end ? driver_end : end, result == VK_SUCCESS);
    return result;
}

VkResult vk_submit_part(Vk *v, VkCommandBuffer cb, uint64_t seq, uint64_t fence, uint64_t batch) {
    return issue_part(v, {cb, seq, fence, batch});
}

}
