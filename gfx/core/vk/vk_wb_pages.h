// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>

namespace cg {

// Refines an existing 64 KiB writeback bitmap on PS5. An empty or colliding slot
// means that the coarse hit is authoritative. Only a complete tag can reject it.
struct WritebackPages {
    static constexpr size_t capacity = 4096;
    static constexpr unsigned shift = 16;

    static size_t bucket(uint64_t granule) {
        return (granule * 0x9e3779b97f4a7c15ull) >> 52;
    }

    static uint64_t coverage(uint64_t granule, uint64_t addr, uint64_t end) {
        const uint64_t base = granule << shift;
        const unsigned first = (std::max(addr, base) - base) >> 12;
        const unsigned after = ((std::min(end, base + (uint64_t{1} << shift)) - 1 - base) >> 12) + 1;
        return ((1ull << after) - 1) & ~((1ull << first) - 1);
    }

    // The encoder serializes add and clear. Add coverage before publishing the coarse bit.
    void add(uint64_t granule, uint64_t addr, uint64_t end, bool was_marked) {
        auto &slot = pages[bucket(granule)];
        const uint64_t prior = slot.load(std::memory_order_relaxed);
        const uint64_t tag = granule + 1;
        if ((prior >> 16) == tag || (!prior && !was_marked)) {
            const uint64_t value = tag << 16 | (prior & 0xffff) | coverage(granule, addr, end);
            if (value != prior) slot.store(value, std::memory_order_release);
        }
    }

    // Called after clearing the coarse bit, when no image still covers the granule.
    void clear(uint64_t granule) {
        auto &slot = pages[bucket(granule)];
        if ((slot.load(std::memory_order_relaxed) >> 16) == granule + 1)
            slot.store(0, std::memory_order_release);
    }

    bool hits(uint64_t granule, uint64_t addr, uint64_t end) const {
        const uint64_t value = pages[bucket(granule)].load(std::memory_order_acquire);
        return (value >> 16) != granule + 1 || (value & coverage(granule, addr, end));
    }

private:
    std::atomic<uint64_t> pages[capacity] = {};
};

}   // namespace cg
