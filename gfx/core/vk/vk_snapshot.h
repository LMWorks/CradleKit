// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include "cradlegfx/core.h"
#include <vector>

namespace cg {

struct Vk;
struct PoolBuf;

// Sorted, disjoint guest ranges and their bytes at the encoding handoff.
struct GuestSnapshot {
    struct Span {
        uint64_t addr, end;
        size_t offset;
    };
    std::vector<Span> spans;
    std::vector<uint8_t> bytes;

    bool plan(std::vector<CgRange> &ranges, size_t budget);
    bool capture();
    const uint8_t *find(uint64_t addr, uint64_t size) const;
    bool overlaps(uint64_t addr, uint64_t size) const;
};

// Only the ordered encoder uses this view. The inline path reads live guest memory.
const uint8_t *vk_encode_bytes(Vk *v, uint64_t addr, uint64_t size, const PoolBuf *pool = nullptr);

}
