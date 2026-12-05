// SPDX-License-Identifier: GPL-3.0-or-later
// The shader translator's reflection (CgShaderReflection): what the stage reads and writes, from Eden's Shader::Info,
// and where its descriptors are, from the SPIR-V's own decorations; and SHA-256 for the keys.
#include <algorithm>
#include <cstring>
#include <map>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "cg_shader_int.h"
#include "shader_recompiler/frontend/ir/program.h"
#include "shader_recompiler/program_header.h"

namespace cg_shader {

// ---- SHA-256

namespace {
constexpr uint32_t kRound[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01,
    0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc,
    0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147,
    0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08,
    0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
    0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
inline uint32_t rotr(uint32_t x, int n) { return x >> n | x << (32 - n); }
} // namespace

Sha256::Sha256() : h{0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19} {}

void Sha256::block(const uint8_t* p) {
    uint32_t w[64];
    for (int i = 0; i < 16; i++) w[i] = uint32_t{p[4 * i]} << 24 | uint32_t{p[4 * i + 1]} << 16 | uint32_t{p[4 * i + 2]} << 8 | p[4 * i + 3];
    for (int i = 16; i < 64; i++) {
        const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
        const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], k = h[7];
    for (int i = 0; i < 64; i++) {
        const uint32_t t1 = k + (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) + ((e & f) ^ (~e & g)) + kRound[i] + w[i];
        const uint32_t t2 = (rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
        k = g, g = f, f = e, e = d + t1, d = c, c = b, b = a, a = t1 + t2;
    }
    h[0] += a, h[1] += b, h[2] += c, h[3] += d, h[4] += e, h[5] += f, h[6] += g, h[7] += k;
}

void Sha256::add(const void* data, size_t n) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    total += n;
    while (n) {
        const size_t take = std::min(n, sizeof buf - used);
        std::memcpy(buf + used, p, take);
        used += take, p += take, n -= take;
        if (used == sizeof buf) block(buf), used = 0;
    }
}

void Sha256::finish(uint8_t out[32]) {
    const uint64_t bits = total * 8;
    const uint8_t one = 0x80, zero = 0;
    add(&one, 1);
    while (used != 56) add(&zero, 1);
    uint8_t len[8];
    for (int i = 0; i < 8; i++) len[i] = static_cast<uint8_t>(bits >> (56 - 8 * i));
    add(len, 8);
    for (int i = 0; i < 8; i++)
        for (int j = 0; j < 4; j++) out[4 * i + j] = static_cast<uint8_t>(h[i] >> (24 - 8 * j));
}

// ---- the SPIR-V's descriptors

namespace {

enum : uint32_t {
    OpTypeInt = 21, OpTypeFloat = 22, OpTypeVector = 23, OpTypeMatrix = 24, OpTypeImage = 25, OpTypeSampler = 26,
    OpTypeSampledImage = 27, OpTypeArray = 28, OpTypeRuntimeArray = 29, OpTypeStruct = 30, OpTypePointer = 32,
    OpConstant = 43, OpVariable = 59, OpDecorate = 71, OpMemberDecorate = 72,
    DecBinding = 33, DecDescriptorSet = 34, DecOffset = 35,
    ScUniformConstant = 0, ScUniform = 2, ScPushConstant = 9, ScStorageBuffer = 12, DimBuffer = 5,
};

struct SpvVar {
    uint32_t binding, kind, count;
};

// The variables with a Binding in set 0, as (binding, kind, count), one per binding (aliases of one binding share it),
// the push constant block's size, and the pool set's bindings (CG_SHADER_POOL_SET; bit b: binding b)
std::vector<SpvVar> spirv_descriptors(const std::vector<uint32_t>& w, uint32_t* push_bytes, uint32_t* pools) {
    std::vector<SpvVar> out;
    *push_bytes = 0, *pools = 0;
    if (w.size() < 5) return out;
    const uint32_t bound = w[3];
    if (bound > (1u << 22)) return out;
    std::vector<uint32_t> binding(bound, ~0u), set(bound, 0), op_of(bound, 0), constant(bound, 0);
    std::vector<size_t> at(bound, 0);
    std::map<uint64_t, uint32_t> member_offset;   // (struct << 32 | member) -> Offset
    for (size_t i = 5; i < w.size();) {
        const uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (!len || i + len > w.size()) break;
        const uint32_t* a = &w[i + 1];
        if (op == OpDecorate && len >= 4 && a[0] < bound && a[1] == DecBinding) binding[a[0]] = a[2];
        else if (op == OpDecorate && len >= 4 && a[0] < bound && a[1] == DecDescriptorSet) set[a[0]] = a[2];
        else if (op == OpMemberDecorate && len >= 5 && a[2] == DecOffset) member_offset[uint64_t{a[0]} << 32 | a[1]] = a[3];
        else if ((op == OpTypeInt || op == OpTypeFloat || op == OpTypeVector || op == OpTypeMatrix || op == OpTypeImage ||
                  op == OpTypeSampler || op == OpTypeSampledImage || op == OpTypeArray || op == OpTypeRuntimeArray ||
                  op == OpTypeStruct || op == OpTypePointer) && len >= 2 && a[0] < bound)
            op_of[a[0]] = op, at[a[0]] = i;
        else if (op == OpConstant && len >= 4 && a[1] < bound) constant[a[1]] = a[2];
        i += len;
    }
    // (a type's size in bytes, for the push constant block: scalars, vectors, matrices, arrays, structs)
    const auto size_of = [&](auto&& self, uint32_t id, int depth) -> uint32_t {
        if (id >= bound || depth > 8) return 0;
        const uint32_t* t = &w[at[id] + 1];
        switch (op_of[id]) {
        case OpTypeInt: case OpTypeFloat: return t[1] / 8;
        case OpTypeVector: case OpTypeMatrix: return self(self, t[1], depth + 1) * t[2];
        case OpTypeArray: return self(self, t[1], depth + 1) * constant[t[2] < bound ? t[2] : 0];
        case OpTypeStruct: {
            const uint32_t n = (w[at[id]] >> 16) - 2;
            uint32_t end = 0;
            for (uint32_t m = 0; m < n; m++) {
                const auto it = member_offset.find(uint64_t{id} << 32 | m);
                end = std::max(end, (it != member_offset.end() ? it->second : 0) + self(self, t[1 + m], depth + 1));
            }
            return end;
        }
        default: return 0;
        }
    };
    std::map<uint32_t, SpvVar> by_binding;
    for (size_t i = 5; i < w.size();) {
        const uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (!len || i + len > w.size()) break;
        if (op == OpVariable && len >= 4) {
            const uint32_t type = w[i + 1], id = w[i + 2], sc = w[i + 3];
            uint32_t pointee = type < bound && op_of[type] == OpTypePointer ? w[at[type] + 3] : 0;
            if (sc == ScPushConstant) {
                *push_bytes = std::max(*push_bytes, size_of(size_of, pointee, 0));
            } else if (id < bound && binding[id] != ~0u && set[id] == CG_SHADER_POOL_SET) {
                if (binding[id] < 32) *pools |= 1u << binding[id];
            } else if (id < bound && binding[id] != ~0u && pointee < bound) {
                uint32_t count = 1;
                while (pointee < bound && (op_of[pointee] == OpTypeArray || op_of[pointee] == OpTypeRuntimeArray)) {
                    const uint32_t* t = &w[at[pointee] + 1];
                    count *= op_of[pointee] == OpTypeArray && t[2] < bound ? constant[t[2]] : 0;
                    pointee = t[1];
                }
                uint32_t kind = ~0u;
                if (sc == ScUniform) kind = CG_SHADER_RES_UNIFORM;
                else if (sc == ScStorageBuffer) kind = CG_SHADER_RES_STORAGE;
                else if (sc == ScUniformConstant && pointee < bound) {
                    uint32_t image = pointee;
                    if (op_of[image] == OpTypeSampledImage) image = w[at[image] + 2];
                    if (image < bound && op_of[image] == OpTypeImage) {
                        const uint32_t* t = &w[at[image] + 1];   // result, sampled type, dim, depth, arrayed, ms, sampled
                        const bool buffer = t[2] == DimBuffer;
                        kind = t[6] == 2 ? (buffer ? CG_SHADER_RES_IMAGE_BUFFER : CG_SHADER_RES_IMAGE)
                                         : (buffer ? CG_SHADER_RES_TEXEL : CG_SHADER_RES_TEXTURE);
                    }
                }
                if (kind != ~0u && !by_binding.count(binding[id])) by_binding[binding[id]] = SpvVar{binding[id], kind, count};
            }
        }
        i += len;
    }
    for (const auto& [b, v] : by_binding) out.push_back(v);
    return out;
}

uint8_t components(const Shader::VaryingState& v, size_t generic) {
    uint8_t m = 0;
    for (size_t c = 0; c < 4; c++) m |= v.Generic(generic, c) ? 1u << c : 0u;
    return m;
}

} // namespace

void reflect_program(const Shader::IR::Program& program, CgShaderResult* r) {
    using Shader::IR::Attribute;
    CgShaderReflection& rf = r->refl;
    const Shader::Info& info = program.info;
    for (int i = 0; i < 3; i++) rf.workgroup[i] = program.workgroup_size[i];
    rf.shared_memory = program.shared_memory_size;
    rf.local_memory = program.local_memory_size;
    // the fixed varyings
    uint32_t bi = 0;
    const auto& ld = info.loads;
    const auto& stv = info.stores;
    if (stv.AnyComponent(Attribute::PositionX) || ld.AnyComponent(Attribute::PositionX)) bi |= CG_SHADER_BI_POSITION;
    if (stv[Attribute::PointSize]) bi |= CG_SHADER_BI_POINT_SIZE;
    if (stv[Attribute::Layer]) bi |= CG_SHADER_BI_LAYER;
    if (stv[Attribute::ViewportIndex]) bi |= CG_SHADER_BI_VIEWPORT;
    if (stv.ClipDistances() || info.used_clip_distances) bi |= CG_SHADER_BI_CLIP;
    if (info.stores_frag_depth) bi |= CG_SHADER_BI_FRAG_DEPTH;
    if (info.stores_sample_mask) bi |= CG_SHADER_BI_SAMPLE_MASK;
    if (ld[Attribute::VertexId]) bi |= CG_SHADER_BI_VERTEX_ID;
    if (ld[Attribute::InstanceId]) bi |= CG_SHADER_BI_INSTANCE_ID;
    if (ld[Attribute::BaseVertex]) bi |= CG_SHADER_BI_BASE_VERTEX;
    if (ld[Attribute::BaseInstance]) bi |= CG_SHADER_BI_BASE_INSTANCE;
    if (ld[Attribute::DrawID]) bi |= CG_SHADER_BI_DRAW_ID;
    if (ld[Attribute::FrontFace]) bi |= CG_SHADER_BI_FRONT_FACING;
    if (info.uses_sample_id) bi |= CG_SHADER_BI_SAMPLE_ID;
    if (info.stores_tess_level_outer || info.stores_tess_level_inner) bi |= CG_SHADER_BI_TESS_LEVELS;
    if (ld[Attribute::PrimitiveId]) bi |= CG_SHADER_BI_PRIMITIVE_ID;
    if (info.uses_invocation_id) bi |= CG_SHADER_BI_INVOCATION_ID;
    rf.builtins = bi;
    rf.clip_distances = info.used_clip_distances;
    uint32_t f = 0;
    if (info.uses_fp16) f |= CG_SHADER_F_FLOAT16;
    if (info.uses_fp64) f |= CG_SHADER_F_FLOAT64;
    if (info.uses_int8) f |= CG_SHADER_F_INT8;
    if (info.uses_int16) f |= CG_SHADER_F_INT16;
    if (info.uses_int64) f |= CG_SHADER_F_INT64;
    if (info.uses_int64_bit_atomics) f |= CG_SHADER_F_INT64_ATOMICS;
    if (info.uses_atomic_f32_add) f |= CG_SHADER_F_FLOAT_ATOMIC_ADD;
    if (info.uses_demote_to_helper_invocation) f |= CG_SHADER_F_DEMOTE;
    if (info.uses_subgroup_vote || info.uses_subgroup_mask || info.uses_subgroup_shuffles || info.uses_subgroup_invocation_id ||
        info.uses_quad_shuffles || info.uses_fswzadd)
        f |= CG_SHADER_F_SUBGROUP;
    if (info.uses_cooperative_matrix) f |= CG_SHADER_F_COOPERATIVE_MATRIX;
    if (info.uses_typeless_image_reads) f |= CG_SHADER_F_TYPELESS_IMAGE_READ;
    if (info.uses_typeless_image_writes) f |= CG_SHADER_F_TYPELESS_IMAGE_WRITE;
    if (info.uses_sparse_residency) f |= CG_SHADER_F_SPARSE;
    if (info.uses_global_memory) f |= CG_SHADER_F_GLOBAL_MEMORY;
    if (info.uses_local_memory) f |= CG_SHADER_F_LOCAL_MEMORY;
    if (info.uses_derivatives) f |= CG_SHADER_F_DERIVATIVES;
    rf.features = f;
    rf.uses_discard = info.uses_demote_to_helper_invocation;
    // the generic varyings
    for (size_t g = 0; g < 32; g++) {
        rf.input_components[g] = components(ld, g);
        rf.output_components[g] = components(stv, g);
        if (rf.input_components[g]) rf.inputs |= 1u << g;
        if (rf.output_components[g]) rf.outputs |= 1u << g;
        rf.interpolation[g] = static_cast<uint8_t>(info.interpolation[g]);
    }
    for (int i = 0; i < 8; i++) {
        if (info.stores_frag_color[i]) rf.color_outputs |= 1u << i;
        rf.color_components[i] = info.frag_color_components[i];
    }
    rf.mesh_topology = static_cast<uint8_t>(program.mesh.topology);
    rf.mesh_max_vertices = program.mesh.max_vertices, rf.mesh_max_primitives = program.mesh.max_primitives;
    rf.task_payload_bytes = program.mesh.payload_words * 4;
    for (const uint32_t line : program.mesh.primitive_lines) {
        const auto attribute = static_cast<Attribute>(line);
        if (Shader::IR::IsGeneric(attribute)) rf.mesh_primitive_generics |= 1u << Shader::IR::GenericAttributeIndex(attribute);
    }
    if (program.stage == Shader::Stage::Geometry) {
        rf.geometry_output = static_cast<uint32_t>(program.output_topology);
        rf.geometry_max_vertices = program.output_vertices, rf.geometry_invocations = program.invocations;
    }
    rf.constant_buffers = info.constant_buffer_mask;
    for (size_t i = 0; i < 18; i++) rf.constant_buffer_sizes[i] = info.constant_buffer_used_sizes[i];

    // The descriptors: Eden's Info in its emission order, each kind paired in binding order with the SPIR-V's
    // variables of that kind. One the SPIR-V has and Info does not (a storage buffer table's) is listed with bank 0xff.
    uint32_t push = 0, pools = 0;
    const std::vector<SpvVar> vars = spirv_descriptors(r->spirv, &push, &pools);
    rf.push_constant_bytes = push;
    rf.pools = pools;
    std::vector<CgShaderResource>& out = r->resources;
    std::vector<CgShaderResource> made;
    const auto pair = [&](uint32_t kind, std::vector<CgShaderResource> descs) {
        size_t k = 0;
        for (const SpvVar& v : vars) {
            if (v.kind != kind) continue;
            CgShaderResource e{};
            if (k < descs.size()) e = descs[k++];
            else e.bank = 0xff, e.handle_program = -1;
            e.kind = static_cast<uint8_t>(kind), e.binding = v.binding;
            if (!e.count) e.count = v.count ? v.count : 1;
            made.push_back(e);
        }
    };
    const auto res = [](uint32_t bank, uint32_t offset, uint32_t count) {
        CgShaderResource e{};
        e.bank = static_cast<uint8_t>(bank), e.offset = offset, e.count = count, e.handle_program = -1;
        return e;
    };
    {
        std::vector<CgShaderResource> d;
        for (const auto& c : info.constant_buffer_descriptors) d.push_back(res(c.index, 0, c.count));
        pair(CG_SHADER_RES_UNIFORM, d);
    }
    {
        std::vector<CgShaderResource> d;
        for (const auto& s : info.storage_buffers_descriptors) {
            CgShaderResource e = res(s.cbuf_index, s.cbuf_offset, s.count);
            e.flags = CG_SHADER_RES_READ | (s.is_written ? CG_SHADER_RES_WRITTEN : 0);
            d.push_back(e);
        }
        pair(CG_SHADER_RES_STORAGE, d);
    }
    const auto handle = [&](CgShaderResource& e, bool secondary, uint32_t shift, uint32_t b2, uint32_t o2, uint32_t s2,
                            uint32_t size_shift, uint32_t hp) {
        e.shift = static_cast<uint8_t>(shift), e.size_shift = size_shift;
        if (secondary) e.flags |= CG_SHADER_RES_SECONDARY, e.bank2 = static_cast<uint8_t>(b2), e.offset2 = o2, e.shift2 = static_cast<uint8_t>(s2);
        if (hp != ~0u) e.flags |= CG_SHADER_RES_PER_DRAW, e.handle_program = static_cast<int32_t>(hp);
    };
    {
        std::vector<CgShaderResource> d;
        for (const auto& t : info.texture_buffer_descriptors) {
            CgShaderResource e = res(t.cbuf_index, t.cbuf_offset, t.count);
            e.type = CG_SHADER_TEX_BUFFER, e.flags = CG_SHADER_RES_READ;
            handle(e, t.has_secondary, t.shift_left, t.secondary_cbuf_index, t.secondary_cbuf_offset, t.secondary_shift_left,
                   t.size_shift, t.handle_program);
            d.push_back(e);
        }
        pair(CG_SHADER_RES_TEXEL, d);
    }
    {
        std::vector<CgShaderResource> d;
        for (const auto& t : info.image_buffer_descriptors) {
            CgShaderResource e = res(t.cbuf_index, t.cbuf_offset, t.count);
            e.type = CG_SHADER_TEX_BUFFER, e.format = static_cast<uint8_t>(t.format);
            e.flags = (t.is_written ? CG_SHADER_RES_WRITTEN : 0) | (t.is_read ? CG_SHADER_RES_READ : 0) |
                      (t.is_integer ? CG_SHADER_RES_INTEGER : 0);
            handle(e, false, 0, 0, 0, 0, t.size_shift, t.handle_program);
            d.push_back(e);
        }
        pair(CG_SHADER_RES_IMAGE_BUFFER, d);
    }
    {
        std::vector<CgShaderResource> d;
        for (const auto& t : info.texture_descriptors) {
            CgShaderResource e = res(t.cbuf_index, t.cbuf_offset, t.count);
            e.type = static_cast<uint8_t>(t.type);
            e.flags = CG_SHADER_RES_READ | (t.is_integer ? CG_SHADER_RES_INTEGER : 0) | (t.is_depth ? CG_SHADER_RES_DEPTH : 0) |
                      (t.is_multisample ? CG_SHADER_RES_MULTISAMPLE : 0) | (t.type_fixed ? CG_SHADER_RES_TYPE_FIXED : 0);
            handle(e, t.has_secondary, t.shift_left, t.secondary_cbuf_index, t.secondary_cbuf_offset, t.secondary_shift_left,
                   t.size_shift, t.handle_program);
            d.push_back(e);
        }
        pair(CG_SHADER_RES_TEXTURE, d);
    }
    {
        std::vector<CgShaderResource> d;
        for (const auto& t : info.image_descriptors) {
            CgShaderResource e = res(t.cbuf_index, t.cbuf_offset, t.count);
            e.type = static_cast<uint8_t>(t.type), e.format = static_cast<uint8_t>(t.format);
            e.flags = (t.is_written ? CG_SHADER_RES_WRITTEN : 0) | (t.is_read ? CG_SHADER_RES_READ : 0) |
                      (t.is_integer ? CG_SHADER_RES_INTEGER : 0);
            handle(e, false, 0, 0, 0, 0, t.size_shift, t.handle_program);
            d.push_back(e);
        }
        pair(CG_SHADER_RES_IMAGE, d);
    }
    std::sort(made.begin(), made.end(), [](const CgShaderResource& a, const CgShaderResource& b) { return a.binding < b.binding; });
    // Descriptor pools: what the stage reads through them, by the bank word of each handle (no set 0 binding). The
    // pool binding is the view type's (sampled images and storage images) or the kind's
    r->pooled.clear();
    if (pools) {
        const auto view = [](uint8_t type, bool ms) -> uint32_t {
            switch (type) {
            case CG_SHADER_TEX_1D: return CG_SHADER_POOL_VIEW_1D;
            case CG_SHADER_TEX_1D_ARRAY: return CG_SHADER_POOL_VIEW_1D_ARRAY;
            case CG_SHADER_TEX_2D_ARRAY: return ms ? CG_SHADER_POOL_VIEW_2D_MS_ARRAY : CG_SHADER_POOL_VIEW_2D_ARRAY;
            case CG_SHADER_TEX_3D: return CG_SHADER_POOL_VIEW_3D;
            case CG_SHADER_TEX_CUBE: return CG_SHADER_POOL_VIEW_CUBE;
            case CG_SHADER_TEX_CUBE_ARRAY: return CG_SHADER_POOL_VIEW_CUBE_ARRAY;
            default: return ms ? CG_SHADER_POOL_VIEW_2D_MS : CG_SHADER_POOL_VIEW_2D;
            }
        };
        const auto add = [&](uint32_t kind, CgShaderResource e, uint32_t binding) {
            e.kind = static_cast<uint8_t>(kind), e.binding = binding;
            r->pooled.push_back(e);
        };
        for (const auto& t : info.texture_buffer_descriptors)
            add(CG_SHADER_RES_TEXEL, res(t.cbuf_index, t.cbuf_offset, 1), CG_SHADER_POOL_TEXEL);
        for (const auto& t : info.image_buffer_descriptors) {
            CgShaderResource e = res(t.cbuf_index, t.cbuf_offset, t.count);
            e.type = CG_SHADER_TEX_BUFFER, e.format = static_cast<uint8_t>(t.format);
            e.flags = (t.is_written ? CG_SHADER_RES_WRITTEN : 0) | (t.is_read ? CG_SHADER_RES_READ : 0) |
                      (t.is_integer ? CG_SHADER_RES_INTEGER : 0);
            handle(e, false, 0, 0, 0, 0, t.size_shift, t.handle_program);
            add(CG_SHADER_RES_IMAGE_BUFFER, e, CG_SHADER_POOL_STORAGE_TEXEL);
        }
        for (const auto& t : info.texture_descriptors) {
            CgShaderResource e = res(t.cbuf_index, t.cbuf_offset, 1);
            e.type = static_cast<uint8_t>(t.type);
            e.flags = CG_SHADER_RES_READ | (t.is_integer ? CG_SHADER_RES_INTEGER : 0) | (t.is_depth ? CG_SHADER_RES_DEPTH : 0) |
                      (t.is_multisample ? CG_SHADER_RES_MULTISAMPLE : 0) | (t.type_fixed ? CG_SHADER_RES_TYPE_FIXED : 0);
            handle(e, t.has_secondary, t.shift_left, t.secondary_cbuf_index, t.secondary_cbuf_offset, t.secondary_shift_left, 0, ~0u);
            add(CG_SHADER_RES_TEXTURE, e, CG_SHADER_POOL_SAMPLED + view(e.type, t.is_multisample));
        }
        for (const auto& t : info.image_descriptors) {
            CgShaderResource e = res(t.cbuf_index, t.cbuf_offset, 1);
            e.type = static_cast<uint8_t>(t.type), e.format = static_cast<uint8_t>(t.format);
            e.flags = (t.is_written ? CG_SHADER_RES_WRITTEN : 0) | (t.is_read ? CG_SHADER_RES_READ : 0) |
                      (t.is_integer ? CG_SHADER_RES_INTEGER : 0);
            add(CG_SHADER_RES_IMAGE, e, CG_SHADER_POOL_STORAGE + view(e.type, false));
        }
    }
    rf.storage_table_cut = info.storage_table_cut;
    rf.pooled = r->pooled.data();
    rf.pooled_count = static_cast<uint32_t>(r->pooled.size());
    out = std::move(made);
    rf.resources = out.data();
    rf.resource_count = static_cast<uint32_t>(out.size());
    rf.bindings = out.empty() ? 0 : out.back().binding + 1;
    for (const CgShaderResource& e : out) rf.bindings = std::max(rf.bindings, e.binding + e.count);
    // the per-draw handle programs
    r->handle_programs.assign(info.handle_programs.begin(), info.handle_programs.end());
    for (const auto& hp : r->handle_programs) {
        r->handle_program_ptrs.push_back(hp.data());
        r->handle_program_sizes.push_back(static_cast<uint32_t>(hp.size()));
    }
    rf.handle_programs = r->handle_program_ptrs.data();
    rf.handle_program_sizes = r->handle_program_sizes.data();
    rf.handle_program_count = static_cast<uint32_t>(r->handle_programs.size());
}

void reflect_header(const uint8_t* sph_bytes, CgShaderReflection& rf) {
    Shader::ProgramHeader sph;
    std::memcpy(&sph, sph_bytes, sizeof sph);
    for (size_t g = 0; g < 32; g++) {
        const auto out = sph.vtg.OutputGeneric(g);
        uint8_t m = 0;
        for (size_t c = 0; c < 4; c++) m |= out[c] ? 1u << c : 0u;
        rf.output_components[g] = m;
        if (m) rf.outputs |= 1u << g;
    }
}

} // namespace cg_shader

int64_t cg_shader_handle_eval(const CgShaderReflection *r, int32_t index,
                              int64_t (*cbuf_word)(void *, uint32_t bank, uint32_t offset), void *user) {
    if (index < 0 || (uint32_t)index >= r->handle_program_count) return -1;
    bool known = true;
    const auto value = Shader::EvaluateHandleProgram(
        std::span(r->handle_programs[index], r->handle_program_sizes[index]),
        [&](uint32_t bank, uint32_t offset) {
            const int64_t word = cbuf_word(user, bank, offset);
            known &= word >= 0;
            return static_cast<uint32_t>(word);
        },
        [&](uint32_t, uint32_t) { known = false; return 0u; }, std::nullopt);
    return known && value ? *value : -1ll;
}
