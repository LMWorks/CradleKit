// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <bit>
#include <cstdint>

#include "cradlegfx/core.h"
#include <vulkan/vulkan.h>

namespace cg {

// Resolved bindings emitted in the current command buffer. Layout (including stride) is set separately.
struct VertexBuffers {
    uint32_t valid = 0;
    VkBuffer buffers[CG_MAX_VERTEX];
    VkDeviceSize offsets[CG_MAX_VERTEX], sizes[CG_MAX_VERTEX];

    bool update(uint32_t i, VkBuffer buffer, VkDeviceSize offset, VkDeviceSize size) {
        const uint32_t bit = 1u << i;
        if ((valid & bit) && buffers[i] == buffer && offsets[i] == offset && sizes[i] == size) return false;
        valid |= bit;
        buffers[i] = buffer;
        offsets[i] = offset;
        sizes[i] = size;
        return true;
    }

    // bridge: unchanged slots whose emitted binding may be sent again as it is, so that one call can span a single
    // such slot between two changed runs (a repeated binding is the same state; one call instead of two).
    template<class Bind> void bind(uint32_t changed, bool group, Bind emit, uint32_t bridge = 0) const {
        bridge &= valid & ~changed;
        while (changed) {
            const uint32_t first = std::countr_zero(changed);
            uint32_t count = group ? std::countr_one(changed >> first) : 1;
            for (uint32_t next = first + count; group && next + 1 < CG_MAX_VERTEX && (bridge >> next & 1) &&
                                                (changed >> (next + 1) & 1);
                 next = first + count)
                count += 1 + std::countr_one(changed >> (next + 1));
            emit(first, count, buffers + first, offsets + first, sizes + first);
            changed &= ~((UINT32_MAX >> (32 - count)) << first);
        }
    }
};

}   // namespace cg
