// SPDX-License-Identifier: GPL-3.0-or-later
// The geometry emulation's backend-neutral half (gfx/shader/README.md, "Geometry emulation"): the input topology a
// draw's primitive gives the geometry stage, and the draw's input primitives assembled into B1's list.
#include <cstring>

#include "core_int.h"

#include "cradlegfx/shader.h"

namespace cg {

int gs_input(int prim) {
    switch (prim) {
    case 0: return CG_SHADER_POINTS;
    case 1: case 3: return CG_SHADER_LINES;
    case 10: case 11: return CG_SHADER_LINES_ADJACENCY;
    case 4: case 5: case 6: return CG_SHADER_TRIANGLES;
    case 12: return CG_SHADER_TRIANGLES_ADJACENCY;
    default: return -1;   // triangle strips with adjacency, patches, quads, line loops, polygons
    }
}

int gs_vertices(const CgRecHdr *h, const void *indices, int restart, std::vector<uint32_t> &vx, uint32_t *top) {
    vx.clear();
    uint32_t hi = 0;
    if (h->op == CG_REC_DRAW) {
        const CgRecDraw *d = (const CgRecDraw *)(h + 1);
        if (d->count <= 0) return 0;
        const uint32_t first = (uint32_t)d->first, count = (uint32_t)d->count;
        for (uint32_t i = 0; i < count; i++) vx.push_back(first + i);
        hi = count - 1 > UINT32_MAX - first ? UINT32_MAX : first + count - 1;   // (a range that wraps holds the last index)
    } else if (h->op == CG_REC_DRAW_IDX && indices) {
        const CgRecDrawIdx *d = (const CgRecDrawIdx *)(h + 1);
        if (d->count <= 0) return 0;
        const uint8_t *ib = (const uint8_t *)indices;
        uint32_t size = d->index_type == 2 ? 4 : d->index_type == 1 ? 2 : 1;
        uint32_t cut = size == 4 ? 0xffffffffu : size == 2 ? 0xffffu : 0xffu;   // (Vulkan's restart index, as drawn)
        for (int32_t i = 0; i < d->count; i++) {
            const uint8_t *index = ib + (size_t)i * size;
            uint32_t x;
            if (size == 4) {
                std::memcpy(&x, index, sizeof x);
            } else if (size == 2) {
                uint16_t value;
                std::memcpy(&value, index, sizeof value);
                x = value;
            } else {
                x = *index;
            }
            if (restart && x == cut) {
                vx.push_back(~0u);
                continue;
            }
            x += (uint32_t)d->base_vertex;
            vx.push_back(x);
            hi = x > hi ? x : hi;
        }
    } else {
        return 0;
    }
    *top = hi;
    return 1;
}

int gs_assemble(int prim, const uint32_t *vx, size_t n, std::vector<uint32_t> &out, int restart) {
    out.clear();
    size_t at = 0;
    while (at <= n) {
        size_t end = restart ? at : n;
        if (restart) while (end < n && vx[end] != ~0u) end++;
        const uint32_t *v = vx + at;
        size_t k = end - at;
        switch (prim) {
        case 0: for (size_t i = 0; i < k; i++) out.push_back(v[i]); break;
        case 1: for (size_t i = 0; i + 1 < k; i += 2) out.insert(out.end(), {v[i], v[i + 1]}); break;
        case 3: for (size_t i = 0; i + 1 < k; i++) out.insert(out.end(), {v[i], v[i + 1]}); break;
        case 10: for (size_t i = 0; i + 3 < k; i += 4) out.insert(out.end(), {v[i], v[i + 1], v[i + 2], v[i + 3]}); break;
        case 11: for (size_t i = 0; i + 3 < k; i++) out.insert(out.end(), {v[i], v[i + 1], v[i + 2], v[i + 3]}); break;
        case 4: for (size_t i = 0; i + 2 < k; i += 3) out.insert(out.end(), {v[i], v[i + 1], v[i + 2]}); break;
        case 5:   // Vulkan: i, i + 1 + i % 2, i + 2 - i % 2
            for (size_t i = 0; i + 2 < k; i++) out.insert(out.end(), {v[i], v[i + 1 + i % 2], v[i + 2 - i % 2]});
            break;
        case 6: for (size_t i = 1; i + 1 < k; i++) out.insert(out.end(), {v[i], v[i + 1], v[0]}); break;
        case 12:
            for (size_t i = 0; i + 5 < k; i += 6) out.insert(out.end(), {v[i], v[i + 1], v[i + 2], v[i + 3], v[i + 4], v[i + 5]});
            break;
        default: return 0;
        }
        at = end + 1;
    }
    return 1;
}

GsSizes gs_sizes(uint32_t P, uint32_t top, uint32_t V, uint32_t I, uint32_t R, uint32_t WG, uint32_t instances) {
    GsSizes s;
    uint32_t inst = instances ? instances : 1;
    uint64_t spare = R > 3 ? R : 3;
    s.groups = (P + WG - 1) / WG;
    s.b0 = (uint64_t)inst * ((uint64_t)top + 1) * 1024;
    s.b1 = (uint64_t)s.groups * WG * V * 4;
    s.b2 = ((uint64_t)inst * P * I * R + spare) * 1024;
    return s;
}

}   // namespace cg
