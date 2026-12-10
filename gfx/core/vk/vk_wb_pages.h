// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <algorithm>
#include <atomic>
#include <bit>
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

    void set_mask(uint64_t granule, uint16_t mask) {
        if (!mask) {
            clear(granule);
            return;
        }
        const uint64_t tag = granule + 1;
        std::atomic<uint64_t> *empty = nullptr;
        for (auto &slot : pages[bucket(granule)]) {
            const uint64_t prior = slot.load(std::memory_order_relaxed);
            if ((prior >> 16) == tag) {
                if ((prior & 0xffffu) != mask) slot.store((tag << 16) | mask, std::memory_order_release);
                return;
            }
            if (!prior && !empty) empty = &slot;
        }
        if (empty) empty->store((tag << 16) | mask, std::memory_order_release);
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

inline void writeback_publish_bit(uint64_t *bits, uint64_t granule, bool live) {
    uint64_t *word = bits + granule / 64;
    const uint64_t bit = 1ull << (granule % 64);
    if (!live) __atomic_fetch_and(word, ~bit, __ATOMIC_RELEASE);
    else if (!(__atomic_load_n(word, __ATOMIC_RELAXED) & bit))
        __atomic_fetch_or(word, bit, __ATOMIC_RELEASE);
}

struct WritebackGranule {
    uint32_t image_refs = 0;
    uint16_t hint_mask = 0;

    void ref_image(WritebackPages *pages, uint64_t *bits, uint64_t granule, uint64_t addr, uint64_t end, bool mark) {
        if (mark) ++image_refs;
        else --image_refs;
        for (uint64_t cov = WritebackPages::coverage(granule, addr, end); cov; cov &= cov - 1) {
            auto &refs = page_refs[std::countr_zero(cov)];
            if (mark) ++refs;
            else --refs;
        }
        publish(pages, bits, granule);
    }

    void add_hint(WritebackPages *pages, uint64_t *bits, uint64_t granule, uint64_t addr, uint64_t end) {
        hint_mask |= uint16_t(WritebackPages::coverage(granule, addr, end));
        publish(pages, bits, granule);
    }

    void clear_hint(WritebackPages *pages, uint64_t *bits, uint64_t granule) {
        hint_mask = 0;
        publish(pages, bits, granule);
    }

private:
    uint32_t page_refs[16] = {};

    void publish(WritebackPages *pages, uint64_t *bits, uint64_t granule) const {
        uint16_t mask = hint_mask;
        for (unsigned p = 0; p < 16; ++p)
            if (page_refs[p]) mask |= uint16_t(1u << p);
        // Publish refinement before setting the coarse bit and clear it after clearing the bit.
        if (pages && mask) pages->set_mask(granule, mask);
        writeback_publish_bit(bits, granule, mask != 0);
        if (pages && !mask) pages->clear(granule);
    }
};

}   // namespace cg
