// SPDX-License-Identifier: GPL-3.0-or-later
#include "submit_trace.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

extern "C" int cg_core_async_profile_enabled(void) {
    static const bool enabled = [] {
        const char *s = getenv("CG_CORE_ASYNC_PROFILE");
        return s && !strcmp(s, "1");
    }();
    return enabled;
}

namespace cg {

SubmitTrace::SubmitTrace() { plat_mutex_init(&mutex); }

void SubmitTrace::admit(uint64_t id, uint64_t start, uint64_t ready) {
    plat_mutex_lock(&mutex);
    get(id) = Ticket{id, start};
    samples[HANDOFF].push_back(ready - start);
    plat_mutex_unlock(&mutex);
}

void SubmitTrace::recorded(uint64_t id, uint64_t now) {
    plat_mutex_lock(&mutex);
    get(id).recorded = now;
    plat_mutex_unlock(&mutex);
}

void SubmitTrace::posted(unsigned depth) {
    plat_mutex_lock(&mutex);
    ++posted_parts;
    peak_depth = std::max(peak_depth, depth);
    plat_mutex_unlock(&mutex);
}

void SubmitTrace::issued(uint64_t id, uint64_t queued, uint64_t start, uint64_t ended, uint64_t driver, uint64_t now, bool ok) {
    plat_mutex_lock(&mutex);
    if (queued) samples[RECORDER_DELAY].push_back(start - queued);
    else ++inline_parts;
    samples[END_COMMAND].push_back(ended - start);
    if (driver) samples[DRIVER_SUBMIT].push_back(now - driver);
    if (!ok) ++failed_parts;
    if (id && get(id).id == id) {
        Ticket &t = get(id);
        t.issued = now;
        if (ok && t.returned && t.returned < now) ++early_returns;
        if (t.recorded) samples[RECORD].push_back(t.recorded - t.admit);
        if (ok && t.gpu) samples[GPU_OBSERVED].push_back(t.gpu > now ? t.gpu - now : 0);
    }
    plat_mutex_unlock(&mutex);
}

void SubmitTrace::returned(uint64_t id) {
    plat_mutex_lock(&mutex);
    if (id && get(id).id == id) {
        Ticket &t = get(id);
        t.returned = plat_now_ns();
    }
    plat_mutex_unlock(&mutex);
}

void SubmitTrace::gpu(uint64_t done) {
    const uint64_t now = plat_now_ns();
    plat_mutex_lock(&mutex);
    const uint64_t first = done >= CAP ? done - CAP + 1 : 1;
    for (uint64_t i = std::max(gpu_done + 1, first); i <= done; ++i) {
        Ticket &t = get(i);
        if (t.id != i) continue;
        t.gpu = now;
        if (t.issued) samples[GPU_OBSERVED].push_back(now > t.issued ? now - t.issued : 0);
    }
    gpu_done = std::max(gpu_done, done);
    plat_mutex_unlock(&mutex);
}

void SubmitTrace::effects(uint64_t done) {
    const uint64_t now = plat_now_ns();
    plat_mutex_lock(&mutex);
    const uint64_t first = done >= CAP ? done - CAP + 1 : 1;
    for (uint64_t i = std::max(effects_done + 1, first); i <= done; ++i) {
        const Ticket &t = get(i);
        if (t.id == i && t.gpu) samples[EFFECTS].push_back(now > t.gpu ? now - t.gpu : 0);
    }
    effects_done = std::max(effects_done, done);
    plat_mutex_unlock(&mutex);
}

void SubmitTrace::sample(Metric metric, uint64_t ns) {
    plat_mutex_lock(&mutex);
    samples[metric].push_back(ns);
    if (metric == RECORDER_FULL || metric == RECORDER_DRAIN) recorder_block_ns += ns;
    plat_mutex_unlock(&mutex);
}

void SubmitTrace::encode_admission(size_t bytes, bool restricted, bool capacity) {
    plat_mutex_lock(&mutex);
    encode_jobs += !restricted && !capacity;
    encode_bytes += bytes;
    if (!restricted && !capacity) encode_sizes.push_back(bytes);
    encode_fallback += restricted || capacity;
    encode_restricted += restricted;
    encode_capacity += capacity;
    plat_mutex_unlock(&mutex);
}

void SubmitTrace::present(uint64_t id, void (*log)(void *, const char *), void *user) {
    static const char *const names[] = {
        "admission_to_owned", "admission_to_recorded", "recorder_queue", "end_command_buffer", "driver_submit",
        "submit_to_gpu_observed", "gpu_observed_to_effects", "admission_to_present", "present_interval",
        "guest_submit", "guest_sync", "guest_readback", "guest_acquire", "surface_acquire", "recorder_drain", "recorder_full", "encode_snapshot", "encode_queue", "encode_worker", "encode_prepare"
    };
    static_assert(sizeof names / sizeof *names == METRICS);
    const uint64_t now = plat_now_ns();
    plat_mutex_lock(&mutex);
    if (last_present) samples[PRESENT_INTERVAL].push_back(now - last_present);
    last_present = now;
    const uint64_t first = id >= CAP ? id - CAP + 1 : 1;
    for (uint64_t i = std::max(presented + 1, first); i <= id; ++i) {
        const Ticket &t = get(i);
        if (t.id == i) samples[TO_PRESENT].push_back(now - t.admit);
    }
    presented = id;
    if (++frames % 120 || !log) {
        plat_mutex_unlock(&mutex);
        return;
    }
    decltype(samples) window;
    samples.swap(window);
    char line[256];
    snprintf(line, sizeof line, "core: async frames %llu-%llu: recorder parts %llu inline parts %llu failures %llu "
             "peak queue depth %u guest returns before driver submit returned %llu",
             (unsigned long long)(frames - 119), (unsigned long long)frames, (unsigned long long)posted_parts,
             (unsigned long long)inline_parts, (unsigned long long)failed_parts, peak_depth, (unsigned long long)early_returns);
    posted_parts = inline_parts = failed_parts = early_returns = peak_depth = 0;
    const uint64_t blocked = recorder_block_ns;
    recorder_block_ns = 0;
    char encode_line[256];
    std::vector<size_t> sizes;
    sizes.swap(encode_sizes);
    const bool have_encode = encode_jobs || encode_fallback;
    if (have_encode) {
        snprintf(encode_line, sizeof encode_line,
                 "core: async encode batches %llu snapshot bytes %llu fallback %llu restricted %llu capacity %llu",
                 (unsigned long long)encode_jobs, (unsigned long long)encode_bytes, (unsigned long long)encode_fallback,
                 (unsigned long long)encode_restricted, (unsigned long long)encode_capacity);
        encode_jobs = encode_bytes = encode_fallback = encode_restricted = encode_capacity = 0;
    }
    plat_mutex_unlock(&mutex);
    log(user, line);
    snprintf(line, sizeof line, "core: async submit producer blocked ms: total %.3f per present %.3f",
             blocked / 1e6, blocked / 120e6);
    log(user, line);
    if (have_encode) log(user, encode_line);
    if (!sizes.empty()) {
        std::sort(sizes.begin(), sizes.end());
        const size_t last = sizes.size() - 1;
        snprintf(line, sizeof line, "core: async encode snapshot bytes: n %zu p50 %zu p95 %zu max %zu",
                 sizes.size(), sizes[last / 2], sizes[last * 95 / 100], sizes.back());
        log(user, line);
    }
    for (size_t i = 0; i < window.size(); ++i) {
        auto &values = window[i];
        if (values.empty()) continue;
        std::sort(values.begin(), values.end());
        double total = 0;
        for (uint64_t ns : values) total += ns;
        snprintf(line, sizeof line, "core: async %s ms: n %zu total %.3f p50 %.3f p95 %.3f max %.3f", names[i], values.size(),
                 total / 1e6, values[(values.size() - 1) / 2] / 1e6, values[(values.size() - 1) * 95 / 100] / 1e6,
                 values.back() / 1e6);
        log(user, line);
    }
}

}
