// SPDX-License-Identifier: GPL-3.0-or-later
// The geometry emulation's backend-neutral half (gfx/core/geometry.cpp) without a GPU: NVN primitives to input
// topologies, a draw's vertices (indexed, base vertex, restarts), strips and fans assembled into B1's list in Vulkan's
// vertex order, and the buffers' sizes.
#include <stdio.h>
#include <string.h>

#include <vector>

#include "t.h"
#include "core/core_int.h"
#include "cradlegfx/shader.h"

using namespace cg;

namespace {

int same(const std::vector<uint32_t> &got, std::initializer_list<uint32_t> want) {
    if (got.size() != want.size()) return 0;
    size_t i = 0;
    for (uint32_t w : want)
        if (got[i++] != w) return 0;
    return 1;
}

// A record of op with its payload right after the header (the layout cg_core_submit reads)
template <typename T> struct Rec {
    CgRecHdr h;
    T d;
};

}   // namespace

int main(void) {
    T_EQ_U64(gs_input(0), CG_SHADER_POINTS);
    T_EQ_U64(gs_input(3), CG_SHADER_LINES);
    T_EQ_U64(gs_input(11), CG_SHADER_LINES_ADJACENCY);
    T_EQ_U64(gs_input(5), CG_SHADER_TRIANGLES);
    T_EQ_U64(gs_input(6), CG_SHADER_TRIANGLES);
    T_EQ_U64(gs_input(12), CG_SHADER_TRIANGLES_ADJACENCY);
    T_CHECK(gs_input(13) < 0 && gs_input(7) < 0 && gs_input(2) < 0);

    std::vector<uint32_t> vx, list;
    uint32_t top = 0;
    // a non-indexed draw: first .. first + count - 1
    Rec<CgRecDraw> d;
    memset(&d, 0, sizeof d);
    d.h.op = CG_REC_DRAW, d.d.prim = 5, d.d.first = 10, d.d.count = 5, d.d.instances = 1;
    T_CHECK(gs_vertices(&d.h, nullptr, 0, vx, &top));
    T_CHECK(same(vx, {10, 11, 12, 13, 14}));
    T_EQ_U64(top, 14);
    // a triangle strip: an odd triangle's last two swapped (Vulkan's order: i, i + 1 + i % 2, i + 2 - i % 2)
    T_CHECK(gs_assemble(5, vx.data(), vx.size(), list));
    T_CHECK(same(list, {10, 11, 12, 11, 13, 12, 12, 13, 14}));
    // a fan: (i, i + 1, 0)
    T_CHECK(gs_assemble(6, vx.data(), vx.size(), list));
    T_CHECK(same(list, {11, 12, 10, 12, 13, 10, 13, 14, 10}));
    // lists drop a short tail; a line strip shares its vertices
    T_CHECK(gs_assemble(4, vx.data(), vx.size(), list) && same(list, {10, 11, 12}));
    T_CHECK(gs_assemble(1, vx.data(), vx.size(), list) && same(list, {10, 11, 12, 13}));
    T_CHECK(gs_assemble(3, vx.data(), vx.size(), list) && same(list, {10, 11, 11, 12, 12, 13, 13, 14}));
    T_CHECK(gs_assemble(0, vx.data(), vx.size(), list) && same(list, {10, 11, 12, 13, 14}));
    T_CHECK(!gs_assemble(7, vx.data(), vx.size(), list));   // quads: not assembled

    // an indexed strip with base vertex 100 and a restart (u16): two strips, the restart's vertex not counted
    const uint16_t idx[] = {0, 1, 2, 3, 0xffff, 7, 8, 9};
    Rec<CgRecDrawIdx> di;
    memset(&di, 0, sizeof di);
    di.h.op = CG_REC_DRAW_IDX, di.d.prim = 5, di.d.index_type = 1, di.d.count = 8, di.d.base_vertex = 100, di.d.instances = 1;
    T_CHECK(gs_vertices(&di.h, idx, 1, vx, &top));
    T_CHECK(same(vx, {100, 101, 102, 103, ~0u, 107, 108, 109}));
    T_EQ_U64(top, 109);
    T_CHECK(gs_assemble(5, vx.data(), vx.size(), list));
    T_CHECK(same(list, {100, 101, 102, 101, 103, 102, 107, 108, 109}));
    // restart off: 0xffff is a vertex like any other
    T_CHECK(gs_vertices(&di.h, idx, 0, vx, &top));
    T_EQ_U64(vx[4], 0xffffu + 100);
    T_EQ_U64(top, 0xffffu + 100);
    // u8 and u32 indices
    const uint8_t i8[] = {3, 0xff, 4};
    di.d.index_type = 0, di.d.count = 3, di.d.base_vertex = 0;
    T_CHECK(gs_vertices(&di.h, i8, 1, vx, &top) && same(vx, {3, ~0u, 4}) && top == 4);
    const uint32_t i32[] = {5, 0xffffffffu, 6};
    di.d.index_type = 2;
    T_CHECK(gs_vertices(&di.h, i32, 1, vx, &top) && same(vx, {5, ~0u, 6}) && top == 6);
    // Packed snapshot spans can start at any byte offset.
    alignas(uint32_t) uint8_t packed[1 + sizeof i32];
    memcpy(packed + 1, i32, sizeof i32);
    T_CHECK(gs_vertices(&di.h, packed + 1, 1, vx, &top) && same(vx, {5, ~0u, 6}) && top == 6);
    di.d.index_type = 1;
    memcpy(packed + 1, idx + 3, 3 * sizeof idx[0]);
    T_CHECK(gs_vertices(&di.h, packed + 1, 1, vx, &top) && same(vx, {3, ~0u, 7}) && top == 7);
    // an indexed draw without its indices, an indirect one: not taken
    T_CHECK(!gs_vertices(&di.h, nullptr, 1, vx, &top));
    Rec<CgRecDrawIdxInd> ind;
    memset(&ind, 0, sizeof ind);
    ind.h.op = CG_REC_DRAW_IDX_IND;
    T_CHECK(!gs_vertices(&ind.h, i32, 1, vx, &top));

    // sizes: 33 triangles in (2 workgroups of 32), 2 invocations, regions of 6 vertices, highest vertex 99
    GsSizes s = gs_sizes(33, 99, 3, 2, 6, 32);
    T_EQ_U64(s.groups, 2);
    T_EQ_U64(s.b0, 100 * 1024);
    T_EQ_U64(s.b1, 64 * 3 * 4);
    T_EQ_U64(s.b2, (33 * 2 * 6 + 6) * 1024);
    GsSizes si = gs_sizes(2, 3, 3, 1, 3, 32, 32);
    T_EQ_U64(si.groups, 1);
    T_EQ_U64(si.b0, 32 * 4 * 1024);
    T_EQ_U64(si.b1, 32 * 3 * 4);
    T_EQ_U64(si.b2, (32 * 2 * 1 * 3 + 3) * 1024);
    T_DONE();
    return 0;
}
