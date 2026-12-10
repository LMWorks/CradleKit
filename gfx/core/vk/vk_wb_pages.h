// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>

namespace cg {

// Refines an existing 64 KiB writeback bitmap on PS5. A missing tag leaves the
// coarse hit authoritative. Only a complete tag can reject it.
struct WritebackPages {
    static constexpr size_t sets = 16384;
    static constexpr size_t ways = 4;
    static constexpr size_t capacity = sets * ways;
    static constexpr unsigned hash_shift = 50;
    static_assert((size_t{1} << (64 - hash_shift)) == sets);
    static constexpr unsigned shift = 16;

    static size_t bucket(uint64_t granule) {
        return (granule * 0x9e3779b97f4a7c15ull) >> hash_shift;
    }

    static uint64_t coverage(uint64_t granule, uint64_t addr, uint64_t end) {
        const uint64_t base = granule << shift;
        const unsigned first = (std::max(addr, base) - base) >> 12;
        const unsigned after = ((std::min(end, base + (uint64_t{1} << shift)) - 1 - base) >> 12) + 1;
        return ((1ull << after) - 1) & ~((1ull << first) - 1);
    }

    // The encoder serializes add and clear. Add coverage before publishing the coarse bit.
    void add(uint64_t granule, uint64_t addr, uint64_t end, bool was_marked) {
        const uint64_t tag = granule + 1;
        std::atomic<uint64_t> *empty = nullptr;
        for (auto &slot : pages[bucket(granule)]) {
            const uint64_t prior = slot.load(std::memory_order_relaxed);
            if ((prior >> 16) == tag) {
                const uint64_t value = prior | coverage(granule, addr, end);
                if (value != prior) slot.store(value, std::memory_order_release);
                return;
            }
            if (!prior && !empty) empty = &slot;
        }
        if (empty && !was_marked)
            empty->store((tag << 16) | coverage(granule, addr, end), std::memory_order_release);
    }

    // Called after clearing the coarse bit, when no image still covers the granule.
    void clear(uint64_t granule) {
        for (auto &slot : pages[bucket(granule)]) {
            if ((slot.load(std::memory_order_relaxed) >> 16) != granule + 1) continue;
            slot.store(0, std::memory_order_release);
            break;
        }
    }

    int probe(uint64_t granule, uint64_t addr, uint64_t end) const {
        const uint64_t cov = coverage(granule, addr, end);
        for (const auto &slot : pages[bucket(granule)]) {
            const uint64_t value = slot.load(std::memory_order_acquire);
            if ((value >> 16) == granule + 1) return (value & cov) ? 1 : 0;
        }
        return 2;
    }

    bool hits(uint64_t granule, uint64_t addr, uint64_t end) const { return probe(granule, addr, end) != 0; }

    template <bool Detailed>
    int probe_range(const uint64_t *bits, uint64_t addr, uint64_t end) const {
        int reasons = 0;
        for (uint64_t g = addr >> shift; g <= (end - 1) >> shift; ++g) {
            if (!(__atomic_load_n(bits + g / 64, __ATOMIC_ACQUIRE) >> (g % 64) & 1)) continue;
            const int reason = probe(g, addr, end);
            if constexpr (Detailed) {
                reasons |= reason;
                if ((reasons & 3) == 3) break;
            } else if (reason) {
                return reason;
            }
        }
        return reasons;
    }

private:
    std::atomic<uint64_t> pages[sets][ways] = {};
};

}   // namespace cg
