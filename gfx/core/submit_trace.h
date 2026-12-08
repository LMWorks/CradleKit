// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include "cradlegfx/core.h"
#include "platform.h"
#include <array>
#include <vector>

namespace cg {

struct SubmitTrace {
    enum Metric {
        HANDOFF, RECORD, RECORDER_DELAY, END_COMMAND, DRIVER_SUBMIT, GPU_OBSERVED, EFFECTS, TO_PRESENT, PRESENT_INTERVAL,
        GUEST_SUBMIT, GUEST_SYNC, GUEST_READBACK, GUEST_ACQUIRE, SURFACE_ACQUIRE, RECORDER_DRAIN, RECORDER_FULL, ENCODE_SNAPSHOT, ENCODE_QUEUE, ENCODE_WORK, ENCODE_PREPARE, METRICS
    };

    SubmitTrace();
    void admit(uint64_t ticket, uint64_t start, uint64_t ready);
    void recorded(uint64_t ticket, uint64_t now);
    void posted(unsigned depth);
    void issued(uint64_t ticket, uint64_t queued, uint64_t start, uint64_t ended, uint64_t driver, uint64_t now, bool ok);
    void returned(uint64_t ticket);
    void gpu(uint64_t done);
    void effects(uint64_t done);
    void present(uint64_t ticket, void (*log)(void *, const char *), void *user);
    void sample(Metric metric, uint64_t ns);
    void encode_admission(size_t bytes, bool restricted, bool capacity);

private:
    struct Ticket {
        uint64_t id = 0, admit = 0, recorded = 0, issued = 0, gpu = 0, returned = 0;
    };
    static constexpr size_t CAP = 4096;
    Ticket &get(uint64_t id) { return tickets[id % CAP]; }
    PlatMutex mutex;
    std::array<Ticket, CAP> tickets{};
    std::array<std::vector<uint64_t>, METRICS> samples;
    uint64_t gpu_done = 0, effects_done = 0, presented = 0, last_present = 0, frames = 0;
    uint64_t posted_parts = 0, inline_parts = 0, failed_parts = 0, early_returns = 0;
    unsigned peak_depth = 0;
    uint64_t recorder_block_ns = 0;
    uint64_t encode_jobs = 0, encode_bytes = 0, encode_fallback = 0;
    std::vector<size_t> encode_sizes;
    uint64_t encode_restricted = 0, encode_capacity = 0;
};

}
