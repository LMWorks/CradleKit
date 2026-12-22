// SPDX-License-Identifier: GPL-3.0-or-later
// Programs of the Vulkan back end: one linked set of shader objects (VK_EXT_shader_object) per program, so the
// pipeline key is the stages and nothing else; every other state is dynamic. Each stage's translation numbers its
// bindings from 0 in descriptor set 0. A pipeline layout may hold only one push-descriptor set, so all stages share set
// 0: each stage's bindings move up by the bindings of the stages before it (a rewrite of its Binding decorations), and
// one push-descriptor set layout is made from every stage's reflection. The stages' compiler constants
// (bank 1) go into a small buffer of the program's. Runs on the core's build thread.
#include <stdio.h>
#include <stdlib.h>
#include <algorithm>
#include <atomic>
#include <cstring>
#include <span>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "vk_int.h"
#include "vk_mirror_hash.h"

namespace cg {

static VkShaderStageFlagBits stage_bit(int s) {
    switch (s) {
    case CG_STAGE_VS: return VK_SHADER_STAGE_VERTEX_BIT;
    case CG_STAGE_FS: return VK_SHADER_STAGE_FRAGMENT_BIT;
    case CG_STAGE_GS: return VK_SHADER_STAGE_GEOMETRY_BIT;
    case CG_STAGE_TCS: return VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT;
    case CG_STAGE_TES: return VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT;
    case CG_STAGE_TASK: return VK_SHADER_STAGE_TASK_BIT_EXT;
    case CG_STAGE_MESH: return VK_SHADER_STAGE_MESH_BIT_EXT;
    default: return VK_SHADER_STAGE_COMPUTE_BIT;
    }
}

static uint64_t workgroup_size(uint32_t x, uint32_t y, uint32_t z) {
    const uint64_t xy = uint64_t(x) * y;
    return z && xy > UINT64_MAX / z ? UINT64_MAX : xy * z;
}

static bool subgroup_builtin(uint32_t builtin) {
    return (builtin >= 36 && builtin <= 41) || (builtin >= 4416 && builtin <= 4420);
}

static bool entry_model_matches(uint32_t model, int stage) {
    switch (stage) {
    case CG_STAGE_VS: return model == 0;
    case CG_STAGE_TCS: return model == 1;
    case CG_STAGE_TES: return model == 2;
    case CG_STAGE_GS: return model == 3;
    case CG_STAGE_FS: return model == 4;
    case CG_STAGE_CS: return model == 5;
    case CG_STAGE_TASK: return model == 5364 || model == 5267;
    case CG_STAGE_MESH: return model == 5365 || model == 5268;
    default: return true;
    }
}

bool vk_spirv_uses_subgroup(const uint32_t *words, size_t count, uint64_t *local_size, int stage) {
    if (local_size) *local_size = 0;
    if (!words || count < 5 || words[0] != 0x07230203) return false;

    bool uses_subgroup = false;
    bool has_entry_point = false;
    bool has_literal_size = false;
    uint32_t main_id = 0, workgroup_id = 0;
    uint64_t literal_size = 0;
    const uint32_t *local_ids = nullptr, *workgroup_ids = nullptr;
    std::unordered_set<uint32_t> int32_types, subgroup_scopes;
    std::unordered_map<uint32_t, uint32_t> constants;
    for (size_t i = 5; i < count;) {
        const uint32_t *w = words + i;
        const uint32_t length = w[0] >> 16, op = w[0] & 0xffff;
        if (!length || length > count - i) break;
        i += length;

        if (local_size) {
            if (op == 15 && length >= 4) {   // OpEntryPoint
                has_entry_point = true;
                if (length >= 5 && entry_model_matches(w[1], stage) && w[3] == 0x6e69616du && w[4] == 0u)
                    main_id = w[2];
            } else if (op == 16 && length == 6 && w[2] == 17) {   // OpExecutionMode LocalSize
                if (!has_entry_point || (main_id && w[1] == main_id)) {
                    literal_size = workgroup_size(w[3], w[4], w[5]);
                    has_literal_size = true;
                }
            } else if (op == 331 && length == 6 && w[2] == 38) {   // OpExecutionModeId LocalSizeId
                if (!has_entry_point || (main_id && w[1] == main_id)) local_ids = w + 3;
            } else if (op == 71 && length == 4 && w[2] == 11 && w[3] == 25) {   // OpDecorate BuiltIn WorkgroupSize
                workgroup_id = w[1];
            } else if (op == 44 && length == 6 && workgroup_id && w[2] == workgroup_id) {   // OpConstantComposite
                workgroup_ids = w + 3;
            }
        }
        const bool need_constants = local_size && (local_ids || workgroup_id);
        if (!uses_subgroup || need_constants) {
            if (op == 21 && length == 4 && w[2] == 32) {   // OpTypeInt, signed or unsigned
                int32_types.insert(w[1]);
            } else if (op == 43 && length == 4 && int32_types.count(w[1])) {   // OpConstant
                if (need_constants) constants.emplace(w[2], w[3]);
                if (!uses_subgroup && w[3] == 3) subgroup_scopes.insert(w[2]);   // Scope::Subgroup
            }
        }
        if (!uses_subgroup) {
            if (op == 17 && length == 2) {   // OpCapability: group operations, legacy subgroup ops and cooperative matrix
                const uint32_t cap = w[1];
                uses_subgroup = (cap >= 61 && cap <= 68) || cap == 4423 || cap == 4431 ||
                                cap == 5297 || cap == 5357 || cap == 6022 || cap == 6026;
            } else if (op == 71 && length == 4 && w[2] == 11) {   // OpDecorate BuiltIn: subgroup IDs, sizes and masks
                uses_subgroup = subgroup_builtin(w[3]);
            } else if (op == 72 && length == 5 && w[3] == 11) {   // OpMemberDecorate BuiltIn
                uses_subgroup = subgroup_builtin(w[4]);
            } else if ((op >= 333 && op <= 370) || op == 383 || (op >= 4421 && op <= 4422) ||
                       (op >= 4428 && op <= 4432) || op == 5110 || op == 5111 || op == 5296) {
                uses_subgroup = true;
            } else if (op == 224 && length == 4) {   // OpControlBarrier: execution and memory scopes
                uses_subgroup = subgroup_scopes.count(w[1]) || subgroup_scopes.count(w[2]);
            } else if (op == 225 && length == 3) {   // OpMemoryBarrier: memory scope
                uses_subgroup = subgroup_scopes.count(w[1]) != 0;
            }
        }
        if (uses_subgroup && (!local_size || op == 54)) break;   // OpFunction starts after all modes/decorations/constants
    }
    // Vulkan precedence: BuiltIn WorkgroupSize overrides LocalSizeId and LocalSize.
    if (local_size) {
        const auto resolve_ids = [&](const uint32_t *ids) {
            if (!ids) return;
            const auto x = constants.find(ids[0]), y = constants.find(ids[1]), z = constants.find(ids[2]);
            if (x != constants.end() && y != constants.end() && z != constants.end())
                *local_size = workgroup_size(x->second, y->second, z->second);
        };
        if (workgroup_id) resolve_ids(workgroup_ids);
        else if (local_ids) resolve_ids(local_ids);
        else if (has_literal_size) *local_size = literal_size;
    }
    return uses_subgroup;
}

// OpDecorate %x Binding b -> b + base for the variables of set 0 (the descriptor pools' set keeps its bindings)
static std::vector<uint32_t> with_binding_base(const uint32_t *w, size_t n, uint32_t base) {
    std::vector<uint32_t> out(w, w + n);
    std::vector<uint8_t> pooled(n > 3 ? out[3] : 0, 0);   // (by id: decorated with another set)
    for (size_t i = 5; i < n;) {
        uint32_t wc = out[i] >> 16, op = out[i] & 0xffff;
        if (!wc || i + wc > n) break;
        if (op == 71 && wc == 4 && out[i + 2] == 34 && out[i + 3] != 0 && out[i + 1] < pooled.size()) pooled[out[i + 1]] = 1;
        i += wc;
    }
    for (size_t i = 5; i < n;) {
        uint32_t wc = out[i] >> 16, op = out[i] & 0xffff;
        if (!wc || i + wc > n) break;
        if (op == 71 && wc == 4 && out[i + 2] == 33 && !(out[i + 1] < pooled.size() && pooled[out[i + 1]]))
            out[i + 3] += base;   // OpDecorate Binding
        i += wc;
    }
    return out;
}

// ---- shader objects' binaries (Vk::sobin_dir): what the driver compiled a set's linked stages into
// (vkGetShaderBinaryDataEXT), kept by a hash of everything the creation reads, and made again from it
// (VK_SHADER_CODE_TYPE_BINARY_EXT) on a later start or on the device a prebuild ran for: a driver that keeps no disk
// cache of shader objects (RADV) compiles nothing then. The folder is named by the driver's shaderBinaryUUID and
// version, which say which binaries it takes; one it refuses anyway is compiled from the SPIR-V again.
static void lanes(uint64_t h[2], const void *p, size_t n) {
    const uint8_t *b = (const uint8_t *)p;
    for (size_t i = 0; i < n; i++) h[0] = (h[0] ^ b[i]) * 0x100000001b3ull, h[1] = (h[1] ^ b[i]) * 0x100000001b3ull;
}
std::string vk_sobin_path(const Vk *v, std::span<const VkShaderCreateInfoEXT> ci,
                          std::span<const VkDescriptorSetLayoutBinding> bl, std::span<const VkPushConstantRange> push) {
    uint64_t h[2] = {0xcbf29ce484222325ull, 0x84222325cbf29ce4ull};
    for (const VkShaderCreateInfoEXT &c : ci) {
        uint32_t w[4] = {(uint32_t)c.stage, (uint32_t)c.nextStage, (uint32_t)c.flags, (uint32_t)c.codeSize};
        lanes(h, w, sizeof w), lanes(h, c.pCode, c.codeSize);
        // Size 0 keeps the existing cache key. A pinned stage adds its required size.
        if (c.pNext) {
            const auto *subgroup = static_cast<const VkShaderRequiredSubgroupSizeCreateInfoEXT *>(c.pNext);
            lanes(h, &subgroup->requiredSubgroupSize, sizeof subgroup->requiredSubgroupSize);
        }
    }
    for (const VkDescriptorSetLayoutBinding &b : bl) {
        uint32_t w[4] = {b.binding, (uint32_t)b.descriptorType, b.descriptorCount, (uint32_t)b.stageFlags};
        lanes(h, w, sizeof w);
    }
    for (const VkPushConstantRange &r : push) lanes(h, &r, sizeof r);
    lanes(h, &v->pool_n, sizeof v->pool_n);   // (the pools' set layout, CG_SHADER_POOL_SET, is sized by it)
    char name[40];
    snprintf(name, sizeof name, "/%016llx%016llx.bin", (unsigned long long)h[0], (unsigned long long)h[1]);
    return v->sobin_dir + name;
}

VkPipelineShaderStageCreateInfo vk_pipeline_stage_info(VkShaderStageFlagBits bit, VkShaderModule mod, bool pin32) {
    static constexpr VkPipelineShaderStageRequiredSubgroupSizeCreateInfo wave32 = {
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO, nullptr, 32};
    return {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, pin32 ? &wave32 : nullptr, 0, bit, mod, "main", nullptr};
}

VkShaderCreateInfoEXT vk_shader_object_info(bool pin32) {
    static constexpr VkShaderRequiredSubgroupSizeCreateInfoEXT wave32 = {
        VK_STRUCTURE_TYPE_SHADER_REQUIRED_SUBGROUP_SIZE_CREATE_INFO_EXT, nullptr, 32};
    return {VK_STRUCTURE_TYPE_SHADER_CREATE_INFO_EXT, pin32 ? &wave32 : nullptr};
}
// "CGSOBIN2", the hash of all after it, the count, per shader its stage and size, then the bytes; 1 when the shaders
// were made from it. The driver takes the bytes as they are, so a file that does not match its hash (a power loss can
// leave one: plat_file_write_cache) is compiled and written again. "CGSOBIN1" is the same without the hash: files from
// before it, still taken.
constexpr size_t SOBIN_HASHED = 16, SOBIN_HEADER = 20;
// The disk payload is packed; Vulkan requires 16-byte-aligned binary input and output pointers.
struct alignas(16) ShaderBinaryBlock { uint8_t bytes[16]; };

static int sobin_load(Vk *v, const std::string &path, const std::vector<VkShaderCreateInfoEXT> &ci, VkShaderEXT *out) {
    uint64_t n = 0;
    const uint64_t start = v->residency_report ? plat_now_ns() : 0;
    uint8_t *f = plat_file_read(path.c_str(), &n);
    if (!f) return 0;
    uint32_t cnt = 0;
    uint64_t hash = 0;
    const bool old = n >= 12 && !memcmp(f, "CGSOBIN1", 8);
    const size_t head = old ? 12 : SOBIN_HEADER;   // where the table of stages and sizes starts
    int ok = old || (n >= SOBIN_HEADER && !memcmp(f, "CGSOBIN2", 8));
    if (ok && !old) memcpy(&hash, f + 8, 8), ok = hash == vk_mirror_page_hash(f + SOBIN_HASHED, n - SOBIN_HASHED);
    if (ok) memcpy(&cnt, f + head - 4, 4), ok = cnt == ci.size() && n >= head + 8ull * cnt;
    // Reload with the same subgroup requirement used to compile the binary.
    std::vector<VkShaderCreateInfoEXT> bi(ci);
    std::vector<std::vector<ShaderBinaryBlock>> code(ci.size());
    uint64_t at = head + 8ull * cnt;
    for (uint32_t i = 0; ok && i < cnt; i++) {
        uint32_t w[2];
        memcpy(w, f + head + 8 * i, 8);
        ok = w[0] == (uint32_t)ci[i].stage && w[1] && w[1] <= n - at;
        if (!ok) break;
        code[i].resize((uint64_t(w[1]) + 15) / 16);
        memcpy(code[i].data(), f + at, w[1]);
        bi[i].codeType = VK_SHADER_CODE_TYPE_BINARY_EXT, bi[i].codeSize = w[1], bi[i].pCode = code[i].data();
        at += w[1];
    }
    VkResult r = ok ? vkCreateShadersEXT(v->dev, cnt, bi.data(), nullptr, out) : VK_ERROR_UNKNOWN;
    free(f);
    if (ok && r == VK_SUCCESS) {
        __atomic_fetch_add(&v->sobin_hits, cnt, __ATOMIC_RELAXED);
        if (start) {
            const uint64_t ns = plat_now_ns() - start;
            v->sobin_load_ns.fetch_add(ns, std::memory_order_relaxed);
            v->sobin_load_sets.fetch_add(1, std::memory_order_relaxed);
            uint64_t top = v->sobin_load_max_ns.load(std::memory_order_relaxed);
            while (top < ns && !v->sobin_load_max_ns.compare_exchange_weak(top, ns, std::memory_order_relaxed)) {}
        }
        return 1;
    }
    for (uint32_t i = 0; i < cnt && i < ci.size(); i++)
        if (out[i]) vkDestroyShaderEXT(v->dev, out[i], nullptr), out[i] = VK_NULL_HANDLE;
    if (ok) __atomic_fetch_add(&v->sobin_refused, 1, __ATOMIC_RELAXED);   // (the driver did not take them: compiled again)
    return 0;
}
static void sobin_store(Vk *v, const std::string &path, const std::vector<VkShaderCreateInfoEXT> &ci, const VkShaderEXT *sh) {
    std::vector<uint8_t> f(SOBIN_HEADER + 8 * ci.size());
    memcpy(f.data(), "CGSOBIN2", 8);
    uint32_t cnt = (uint32_t)ci.size();
    memcpy(f.data() + SOBIN_HASHED, &cnt, 4);
    std::vector<ShaderBinaryBlock> code;
    for (uint32_t i = 0; i < cnt; i++) {
        size_t n = 0;
        if (vkGetShaderBinaryDataEXT(v->dev, sh[i], &n, nullptr) != VK_SUCCESS || !n || n > UINT32_MAX) return;
        code.resize((uint64_t(n) + 15) / 16);
        if (vkGetShaderBinaryDataEXT(v->dev, sh[i], &n, code.data()) != VK_SUCCESS || !n) return;
        size_t at = f.size();
        f.resize(at + n);
        memcpy(f.data() + at, code.data(), n);
        uint32_t w[2] = {(uint32_t)ci[i].stage, (uint32_t)n};
        memcpy(f.data() + SOBIN_HEADER + 8 * i, w, 8);
    }
    const uint64_t hash = vk_mirror_page_hash(f.data() + SOBIN_HASHED, f.size() - SOBIN_HASHED);
    memcpy(f.data() + 8, &hash, 8);
    if (plat_file_write_cache(path.c_str(), f.data(), f.size())) __atomic_fetch_add(&v->sobin_written, 1, __ATOMIC_RELAXED);
}

static VkDescriptorType desc_type(uint8_t kind) {
    switch (kind) {
    case CG_SHADER_RES_UNIFORM: return VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    case CG_SHADER_RES_STORAGE: return VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    case CG_SHADER_RES_TEXEL: return VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER;
    case CG_SHADER_RES_IMAGE_BUFFER: return VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER;
    case CG_SHADER_RES_TEXTURE: return VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    default: return VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    }
}

// Offsets are unsigned in the shader's lowered storage accesses. An unknown value
// has the entire u32 range, which can still be narrowed by a mask, min or shift.
struct IndexBounds { uint32_t lo = 0, hi = UINT32_MAX; };

static IndexBounds index_bounds(uint32_t id, const std::unordered_map<uint32_t, const uint32_t *> &defs,
                                const std::unordered_set<uint32_t> &glsl, unsigned &budget) {
    if (!budget) return {};
    --budget;
    const auto it = defs.find(id);
    if (it == defs.end()) return {};
    const uint32_t *w = it->second;
    const uint32_t op = w[0] & 0xffff, count = w[0] >> 16;
    if (op == 43 && count == 4) return {w[3], w[3]};    // OpConstant
    if (op == 46 && count == 3) return {0, 0};          // OpConstantNull
    if (op == 169 && count == 6) {                     // OpSelect
        const auto a = index_bounds(w[4], defs, glsl, budget), b = index_bounds(w[5], defs, glsl, budget);
        return {std::min(a.lo, b.lo), std::max(a.hi, b.hi)};
    }
    if (op == 12 && count == 7 && glsl.count(w[3]) && w[4] == 38) {   // GLSL.std.450 UMin
        const auto a = index_bounds(w[5], defs, glsl, budget), b = index_bounds(w[6], defs, glsl, budget);
        return {std::min(a.lo, b.lo), std::min(a.hi, b.hi)};
    }
    if (count != 5) return {};
    const auto a = index_bounds(w[3], defs, glsl, budget), b = index_bounds(w[4], defs, glsl, budget);
    switch (op) {
    case 128:   // OpIAdd
        if (uint64_t(a.hi) + b.hi <= UINT32_MAX) return {a.lo + b.lo, a.hi + b.hi};
        break;
    case 130:   // OpISub
        if (a.lo >= b.hi) return {a.lo - b.hi, a.hi - b.lo};
        break;
    case 132:   // OpIMul
        if (uint64_t(a.hi) * b.hi <= UINT32_MAX) return {a.lo * b.lo, a.hi * b.hi};
        break;
    case 137:   // OpUMod
        if (b.lo) return {0, std::min(a.hi, b.hi - 1)};
        break;
    case 194:   // OpShiftRightLogical
        if (b.hi < 32) return {a.lo >> b.hi, a.hi >> b.lo};
        break;
    case 196:   // OpShiftLeftLogical
        if (b.hi < 32 && a.hi <= (UINT32_MAX >> b.hi)) return {a.lo << b.lo, a.hi << b.hi};
        break;
    case 199:   // OpBitwiseAnd
        return {0, std::min(a.hi, b.hi)};
    }
    return {};
}

MirrorStageWrites vk_mirror_stage_writes(const StageBin &stage) {
    enum : uint32_t {
        entry_point = 15, type_runtime_array = 29, type_struct = 30, type_pointer = 32, constant = 43,
        function = 54, function_end = 56, function_call = 57, variable = 59, store = 62, copy_memory = 63,
        copy_memory_sized = 64, access_chain = 65, in_bounds_chain = 66, decorate = 71, member_decorate = 72,
        atomic_store = 228, atomic_exchange = 229, atomic_xor = 242, atomic_flag_set = 318, atomic_flag_clear = 319,
        cooperative_matrix_store = 4458, cooperative_matrix_store_nv = 5360, cooperative_matrix_store_tensor = 5368,
        atomic_float_min = 5614, atomic_float_max = 5615, atomic_float_add = 6035,
        array_stride = 6, binding = 33, descriptor_set = 34, member_offset = 35,
        uniform = 2, storage_buffer = 12, physical_storage = 5349,
    };
    MirrorStageWrites result;
    const uint32_t *words = stage.spirv;
    if (!words || stage.words < 5) {
        result.physical = stage.refl && (stage.refl->features & CG_SHADER_F_GLOBAL_MEMORY);
        return result;
    }
    struct Target { uint32_t id; bool element; };
    std::unordered_map<uint32_t, const uint32_t *> types, pointers, index_defs;
    std::unordered_map<uint32_t, uint32_t> constants, strides, bindings, sets, member_zero;
    std::unordered_set<uint32_t> glsl;
    std::unordered_map<uint32_t, std::vector<Target>> targets;
    std::unordered_map<uint32_t, std::vector<uint32_t>> calls;
    std::unordered_set<uint32_t> reachable;
    std::vector<uint32_t> roots;
    uint32_t fn = 0;
    for (size_t at = 5; at < stage.words;) {
        const uint32_t *w = words + at;
        const uint32_t count = w[0] >> 16, op = w[0] & 0xffff;
        if (!count || count > stage.words - at) {
            result.physical = stage.refl && (stage.refl->features & CG_SHADER_F_GLOBAL_MEMORY);
            return result;
        }
        if (op == entry_point && count >= 3) roots.push_back(w[2]);
        if (op == function && count >= 3) fn = w[2];
        if (op == function_end) fn = 0;
        if (op == function_call && count >= 4) calls[fn].push_back(w[3]);
        if (count >= 2 && op >= 19 && op <= type_pointer) types[w[1]] = w;
        if (count == 4 && op == constant) constants[w[2]] = w[3];
        if (op == 11 && count >= 6 && !std::memcmp(w + 2, "GLSL.std.450", sizeof "GLSL.std.450")) glsl.insert(w[1]);
        if (count >= 3 && (op == constant || op == 46 || op == 12 || op == 128 || op == 130 || op == 132 ||
                           op == 137 || op == 169 || op == 194 || op == 196 || op == 199)) {
            // Only scalar 32-bit integer results can bound a storage index.
            if (auto t = types.find(w[1]); t != types.end() && (t->second[0] & 0xffff) == 21 && t->second[2] == 32)
                index_defs[w[2]] = w;
        }
        if (count == 4 && op == decorate) {
            if (w[2] == array_stride) strides[w[1]] = w[3];
            if (w[2] == binding) bindings[w[1]] = w[3];
            if (w[2] == descriptor_set) sets[w[1]] = w[3];
        }
        if (count == 5 && op == member_decorate && !w[2] && w[3] == member_offset) member_zero[w[1]] = w[4];
        if (count >= 3 && (fn || op == variable)) {
            if (const auto t = types.find(w[1]); t != types.end() && (t->second[0] & 0xffff) == type_pointer)
                pointers.try_emplace(w[2], w);
        }
        if (count >= 2 && (op == store || op == copy_memory || op == copy_memory_sized || op == atomic_store ||
                          op == atomic_flag_clear || op == cooperative_matrix_store || op == cooperative_matrix_store_nv ||
                          op == cooperative_matrix_store_tensor))
            targets[fn].push_back({w[1], op == store || op == atomic_store || op == atomic_flag_clear});
        if (count >= 4 && ((op >= atomic_exchange && op <= atomic_xor) || op == atomic_flag_set ||
                           op == atomic_float_min || op == atomic_float_max || op == atomic_float_add))
            targets[fn].push_back({w[3], true});
        at += count;
    }
    result.complete = !roots.empty();
    if (!result.complete) result.physical = stage.refl && (stage.refl->features & CG_SHADER_F_GLOBAL_MEMORY);
    while (!roots.empty()) {
        const uint32_t id = roots.back();
        roots.pop_back();
        if (!reachable.insert(id).second) continue;
        if (auto c = calls.find(id); c != calls.end()) roots.insert(roots.end(), c->second.begin(), c->second.end());
        auto t = targets.find(id);
        if (t == targets.end()) continue;
        for (const Target target : t->second) {
            const auto ptr = pointers.find(target.id);
            if (ptr == pointers.end()) {
                result.complete = false;
                continue;
            }
            const uint32_t *op = ptr->second;
            const uint32_t space = types.at(op[1])[2];
            if (space == physical_storage) {
                result.physical |= stage.refl && (stage.refl->features & CG_SHADER_F_GLOBAL_MEMORY);
                continue;
            }
            if (space == uniform) result.complete = false;   // a legacy BufferBlock may also be written
            if (space != storage_buffer) continue;

            // Walk back to the descriptor. A phi, pointer parameter or any unfamiliar alias
            // disables narrowing for the stage, since it could write through any binding.
            const uint32_t *root = op;
            while ((root[0] & 0xffff) == access_chain || (root[0] & 0xffff) == in_bounds_chain) {
                auto parent = pointers.find(root[3]);
                if (parent == pointers.end() || parent->second >= root) break;
                root = parent->second;
            }
            const auto bind = bindings.find(root[2]);
            const auto set = sets.find(root[2]);
            if ((root[0] & 0xffff) != variable || bind == bindings.end() || set == sets.end() || set->second) {
                result.complete = false;
                continue;
            }
            auto &range = result.bindings[bind->second];
            if (range.whole) continue;
            // Match a single SSBO variable's member 0 -> array element. Nested aliases
            // and writes of unknown size stay wide.
            const uint32_t *block = types.at(types.at(root[1])[3]);
            const auto offset = member_zero.find(block[1]);
            uint32_t index = 0;
            if (op != root && (op[0] >> 16) == 6 && op[3] == root[2]) {
                const auto member = constants.find(op[4]);
                if (member != constants.end() && member->second == 0) index = op[5];
            }
            if (!target.element || !index || (block[0] & 0xffff) != type_struct ||
                (block[0] >> 16) != 3 || offset == member_zero.end() || offset->second) {
                range.whole = true;
                continue;
            }
            const auto stride = strides.find(block[2]);
            const auto array = types.find(block[2]);
            if (stride == strides.end() || !stride->second || array == types.end() ||
                (array->second[0] & 0xffff) != type_runtime_array || types.at(op[1])[3] != array->second[2]) {
                range.whole = true;
                continue;
            }
            unsigned budget = 32;
            const auto bounds = index_bounds(index, index_defs, glsl, budget);
            if (bounds.hi > INT32_MAX) {
                range.whole = true;
                continue;
            }
            const uint64_t lo = uint64_t(bounds.lo) * stride->second;
            const uint64_t end = (uint64_t(bounds.hi) + 1) * stride->second;
            // Ownership is page-granular. Merge close offsets and cap per-binding bookkeeping.
            auto &spans = range.ranges;
            auto first = std::lower_bound(spans.begin(), spans.end(), lo, [](const CgRange &r, uint64_t addr) {
                return r.addr + r.size < addr && addr - (r.addr + r.size) >= 4096;
            });
            auto last = first;
            uint64_t stop = end;
            while (last != spans.end() && (last->addr <= stop || last->addr - stop < 4096)) {
                stop = std::max(stop, last->addr + last->size);
                ++last;
            }
            const uint64_t base = first == last ? lo : std::min(lo, first->addr);
            first = spans.erase(first, last);
            spans.insert(first, {base, stop - base});
            if (spans.size() > 64) range.whole = true, spans.clear();
        }
    }
    if (!result.complete && stage.refl && (stage.refl->features & CG_SHADER_F_GLOBAL_MEMORY)) result.physical = true;
    return result;
}

// Builds shader objects (or modules when make_modules is set) for a stage set's bins.
// fs_code_override, when non-null, replaces the fragment stage's SPIR-V (already binding-based).
static int create_set_shaders(Vk *v, const Program *p, const VkProg *vp,
                              const std::vector<VkDescriptorSetLayoutBinding> &bl,
                              const std::vector<VkDescriptorSetLayout> &sets,
                              const std::vector<VkPushConstantRange> &push,
                              const std::vector<uint32_t> *fs_code_override, uint64_t variant_key,
                              bool make_modules, VkShaderEXT out_sh[CG_STAGES], VkShaderModule out_mod[CG_STAGES],
                              VkShaderStageFlagBits *out_bits, char *why, size_t why_size) {
    static const int order[] = {CG_STAGE_TASK, CG_STAGE_MESH, CG_STAGE_VS,  CG_STAGE_TCS,
                                CG_STAGE_TES,  CG_STAGE_GS,   CG_STAGE_FS,  CG_STAGE_CS};
    const int ngraphics = 7;   // order[0 .. 6]
    int nstages = 0;
    for (int s : order)
        if (vp->bin[s] && vp->bin[s]->refl) nstages++;
    std::vector<std::vector<uint32_t>> code;
    std::vector<VkShaderCreateInfoEXT> ci;
    std::vector<int> which;
    code.reserve(CG_STAGES);
    for (int k = 0; k < CG_STAGES; k++) {
        int s = order[k];
        if (!vp->bin[s] || !vp->bin[s]->refl) continue;
        const StageBin &b = *vp->bin[s];
        if (fs_code_override && s == CG_STAGE_FS) code.push_back(*fs_code_override);
        else code.push_back(with_binding_base(b.spirv, b.words, vp->binding_base[s]));
        if (const char *dir = getenv("CG_VK_DUMP_SPV")) {   // diagnosis: every stage's SPIR-V as the device gets it
            char path[512];
            if (fs_code_override && s == CG_STAGE_FS)
                snprintf(path, sizeof path, "%s/p%u-s%d-t%llx.spv", dir, p->id, s, (unsigned long long)variant_key);
            else
                snprintf(path, sizeof path, "%s/p%u-s%d.spv", dir, p->id, s);
            if (FILE *f = fopen(path, "wb")) fwrite(code.back().data(), 4, code.back().size(), f), fclose(f);
            if (!fs_code_override) {
                snprintf(path, sizeof path, "%s/p%u-s%d.ctl", dir, p->id, s);
                if (FILE *f = fopen(path, "wb")) fwrite(b.control.data(), 1, b.control.size(), f), fclose(f);
                snprintf(path, sizeof path, "%s/p%u-s%d.code", dir, p->id, s);
                if (FILE *f = fopen(path, "wb")) fwrite(b.code.data(), 1, b.code.size(), f), fclose(f);
            }
        }
        VkShaderStageFlags next = 0;
        for (int j = k + 1; j < ngraphics; j++)
            if (vp->bin[order[j]] && vp->bin[order[j]]->refl) {
                next = stage_bit(order[j]);
                break;
            }
        VkShaderCreateInfoEXT c = vk_shader_object_info(!make_modules && (vp->stage_pin32 >> s & 1));
        c.flags = nstages > 1 && s != CG_STAGE_CS ? VK_SHADER_CREATE_LINK_STAGE_BIT_EXT : 0;
        if (s == CG_STAGE_MESH && !(vp->bin[CG_STAGE_TASK] && vp->bin[CG_STAGE_TASK]->refl))   // (drawn with no task stage bound)
            c.flags |= VK_SHADER_CREATE_NO_TASK_SHADER_BIT_EXT;
        c.stage = stage_bit(s), c.nextStage = next, c.codeType = VK_SHADER_CODE_TYPE_SPIRV_EXT;
        c.codeSize = code.back().size() * 4, c.pCode = code.back().data(), c.pName = "main";
        c.setLayoutCount = (uint32_t)sets.size(), c.pSetLayouts = sets.data();
        c.pushConstantRangeCount = (uint32_t)push.size(), c.pPushConstantRanges = push.data();
        ci.push_back(c);
        which.push_back(s);
    }
    if (make_modules) {   // the pipeline path or compute: modules, made into pipelines per key (vk_exec.cpp)
        for (size_t i = 0; i < which.size(); i++) {
            VkShaderModuleCreateInfo mi = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, ci[i].codeSize,
                                           (const uint32_t *)ci[i].pCode};
            VkResult r = vkCreateShaderModule(v->dev, &mi, nullptr, &out_mod[which[i]]);
            if (r) {
                snprintf(why, why_size, "vkCreateShaderModule failed (%d)", (int)r);
                return 0;
            }
            if (out_bits) out_bits[which[i]] = stage_bit(which[i]);
        }
    } else {
        std::vector<VkShaderEXT> out(ci.size(), VK_NULL_HANDLE);
        std::string bin = v->sobin_dir.empty() || ci.empty() ? "" : vk_sobin_path(v, ci, bl, push);
        VkResult r = VK_SUCCESS;
        if (bin.empty() || !sobin_load(v, bin, ci, out.data())) {
            r = ci.empty() ? VK_ERROR_UNKNOWN : vkCreateShadersEXT(v->dev, (uint32_t)ci.size(), ci.data(), nullptr, out.data());
            if (!r) __atomic_fetch_add(&v->sobin_compiled, ci.size(), __ATOMIC_RELAXED);
            if (!r && !bin.empty()) sobin_store(v, bin, ci, out.data());
        }
        if (r) {
            for (VkShaderEXT s : out)
                if (s) vkDestroyShaderEXT(v->dev, s, nullptr);
            snprintf(why, why_size, "vkCreateShadersEXT failed (%d)", (int)r);
            return 0;
        }
        for (size_t i = 0; i < which.size(); i++) {
            out_sh[which[i]] = out[i];
            if (out_bits) out_bits[which[i]] = stage_bit(which[i]);
        }
    }
    return 1;
}

// One set of stages (bins by stage slot; state: whose bound state each slot reads) into vp: its push-descriptor set
// layout, pipeline layout, compiler constants and shader objects, or modules on the pipeline path or with as_modules
// (a compute set: its pipeline is made from the module). 0 with p->why set when it fails; vp is released by the caller
static int build_set(Vk *v, Program *p, const StageBin *const bins[CG_STAGES], const int state[CG_STAGES], VkProg *vp,
                     int as_modules) {
    for (int &s : vp->set_of) s = -1;
    for (int s = 0; s < CG_STAGES; s++) vp->bin[s] = bins[s], vp->state_of[s] = state[s];
    // (pipeline order: a set has the vertex stages or the task and mesh stages, never both; compute alone)
    static const int order[] = {CG_STAGE_TASK, CG_STAGE_MESH, CG_STAGE_VS,  CG_STAGE_TCS,
                                CG_STAGE_TES,  CG_STAGE_GS,   CG_STAGE_FS,  CG_STAGE_CS};
    const int ngraphics = 7;   // order[0 .. 6]
    std::vector<VkDescriptorSetLayout> sets;
    std::vector<VkPushConstantRange> push;
    std::vector<VkDescriptorSetLayoutBinding> bl;
    int nstages = 0;
    uint32_t base = 0;
    const auto shader_writes = [](const CgShaderResource &res) {
        return (res.flags & CG_SHADER_RES_WRITTEN) &&
               (res.kind == CG_SHADER_RES_STORAGE || res.kind == CG_SHADER_RES_IMAGE || res.kind == CG_SHADER_RES_IMAGE_BUFFER);
    };
    for (int s : order) {
        if (!bins[s]) continue;
        if (!bins[s]->refl) {
            vp->has_shader_writes = true;
            continue;
        }
        const StageBin &b = *bins[s];
        const auto &r = *b.refl;
        const auto resources = std::span(r.resources, r.resource_count);
        const auto pooled = std::span(r.pooled, r.pooled_count);
        vp->has_shader_writes |= (r.features & CG_SHADER_F_GLOBAL_MEMORY) ||
                                 std::any_of(resources.begin(), resources.end(), shader_writes) ||
                                 std::any_of(pooled.begin(), pooled.end(), shader_writes);
        const bool has_readonly = std::any_of(resources.begin(), resources.end(), storage_readonly_reflection);
        const bool storage = std::any_of(resources.begin(), resources.end(), [](const CgShaderResource &res) {
            return res.kind == CG_SHADER_RES_STORAGE && (res.flags & CG_SHADER_RES_WRITTEN);
        });
        const bool analyze_mirror = storage || (r.features & CG_SHADER_F_GLOBAL_MEMORY);
        MirrorStageWrites writes;
        if (analyze_mirror || has_readonly) writes = vk_mirror_stage_writes(b);
        if (analyze_mirror) {
            vp->mirror_global_writes |= writes.physical;
            vp->mirror_storage_writes |= !writes.bindings.empty();
        }
        vp->mirror_storage_writes |= storage;
        auto buffer_bank = [](uint32_t bank) { return bank >= 3 && bank - 3 < CG_MAX_UBO; };
        for (const auto &res : pooled) {
            if (res.kind == CG_SHADER_RES_IMAGE && (res.flags & CG_SHADER_RES_WRITTEN)) {
                vp->has_storage_image_writes = true;
                if (!(res.flags & CG_SHADER_RES_PER_DRAW) && res.count <= 64)
                    vp->cpu_buffer_inputs |= buffer_bank(res.bank) ||
                                             ((res.flags & CG_SHADER_RES_SECONDARY) && buffer_bank(res.bank2));
            }
            if (res.kind == CG_SHADER_RES_IMAGE_BUFFER && (res.flags & CG_SHADER_RES_WRITTEN)) {
                vp->mirror_texels.push_back({&res, s});
                if (res.count <= 1 && !(res.flags & CG_SHADER_RES_PER_DRAW) && res.bank >= 3 && res.bank - 3 < CG_MAX_UBO)
                    v->mirror_has_uniform_texel.store(true, std::memory_order_relaxed);
            }
        }
        vp->mirror_texel_writes = !vp->mirror_texels.empty();
        vp->has_shader_writes |= vp->mirror_storage_writes || vp->mirror_global_writes ||
                                 vp->mirror_texel_writes || vp->has_storage_image_writes;
        nstages++;
        vp->binding_base[s] = base;
        // Keep pointers into the program's immutable write analysis.
        if (analyze_mirror) vp->mirror_stage[s] = std::move(writes);
        const auto &analysis = analyze_mirror ? vp->mirror_stage[s] : writes;
        auto &metadata = vp->binding_meta[s];
        metadata.reserve(resources.size());
        uint32_t top = 0;
        for (uint32_t i = 0; i < b.refl->resource_count; i++) {
            const CgShaderResource &r = b.refl->resources[i];
            VkProg::BindingMeta meta{nullptr, base + r.binding, false, false};
            if (r.kind == CG_SHADER_RES_STORAGE) {
                meta.readonly = has_readonly && vk_storage_readonly(r, analysis);
                if (analyze_mirror) {
                    const auto write = analysis.bindings.find(r.binding);
                    if (write != analysis.bindings.end()) meta.write = &write->second;
                }
                meta.writable = meta.write || (!vp->mirror_stage[s].complete && (r.flags & CG_SHADER_RES_WRITTEN));
                vp->storage_resources[s].push_back(&r);
                if (buffer_bank(r.bank)) {
                    vp->cpu_buffer_inputs = true;
                    const uint32_t slot = r.bank - 3, bit = 1u << slot;
                    uint32_t &lo = vp->storage_bank_lo[s][slot], &hi = vp->storage_bank_hi[s][slot];
                    const bool first = !(vp->storage_bank_mask[s] & bit);
                    lo = first ? r.offset : std::min(lo, r.offset);
                    // A zero end disables the preflight for a bank whose bounds cannot be represented.
                    if (first || hi) hi = r.offset <= UINT32_MAX - 12 ? std::max(hi, r.offset + 12) : 0;
                    vp->storage_bank_mask[s] |= bit;
                }
            }
            uint32_t cnt = r.count ? r.count : 1;
            metadata.push_back(meta);
            bl.push_back({meta.binding, desc_type(r.kind), cnt, (VkShaderStageFlags)stage_bit(s), nullptr});
            if (r.binding + cnt > top) top = r.binding + cnt;
        }
        if ((s == CG_STAGE_VS || s == CG_STAGE_TES || s == CG_STAGE_GS || s == CG_STAGE_MESH) &&
            (b.refl->builtins & CG_SHADER_BI_VIEWPORT))
            vp->viewports = 16;
        if (b.refl->bindings > top) top = b.refl->bindings;
        base += top;
        vp->set_of[s] = 0;
        vp->active_stages |= uint8_t(1u << s);
        if (b.refl->push_constant_bytes) {
            if (b.refl->push_constant_bytes > vp->push_bytes) vp->push_bytes = b.refl->push_constant_bytes;
            vp->push_stages |= (VkShaderStageFlags)stage_bit(s);
            if (push.empty()) push.push_back({vp->push_stages, 0, vp->push_bytes});
            else push[0].stageFlags = vp->push_stages, push[0].size = vp->push_bytes;
        }
    }
    for (int s = 0; s < CG_STAGES; s++)   // (storage table entries the translation left out for the cap)
        if (bins[s] && bins[s]->refl && bins[s]->refl->storage_table_cut)
            vk_log(v, "core: program %u stage %d: %u storage table entries not bound (the device's storage buffers)", p->id, s,
                   bins[s]->refl->storage_table_cut);
    if (v->push_range_reuse && !bins[CG_STAGE_CS] && vp->push_bytes > 0) {
        const uint32_t canon = std::max<uint32_t>(vp->push_bytes, CG_SHADER_PUSH_POOL_LIMIT + 4);
        if (canon <= v->props.limits.maxPushConstantsSize) {
            vp->push_bytes = canon;
            vp->push_stages = VK_SHADER_STAGE_ALL_GRAPHICS |
                (vp->push_stages & (VK_SHADER_STAGE_TASK_BIT_EXT | VK_SHADER_STAGE_MESH_BIT_EXT));
            push[0].stageFlags = vp->push_stages;
            push[0].size = vp->push_bytes;
        }
    }
    uint32_t total_desc = 0;
    for (const VkDescriptorSetLayoutBinding &b : bl) total_desc += b.descriptorCount;
    vp->use_desc_set = (v->force_desc_set || total_desc > v->max_push_descriptors) ? 1 : 0;
    const bool intern = v->layout_lock_ready;
    if (intern) {
        std::vector<Vk::InternedBinding> key;
        key.reserve(bl.size());
        for (const auto &b : bl) key.push_back({b.binding, b.descriptorCount, b.descriptorType, b.stageFlags});
        plat_mutex_lock(&v->layout_lock);
        for (const auto &entry : v->interned_set_layouts)
            if (entry.use_desc_set == vp->use_desc_set && entry.bindings == key) {
                vp->set[0] = entry.layout;
                break;
            }
        if (!vp->set[0]) {
            VkDescriptorSetLayoutCreateInfo li = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr,
                                                  vp->use_desc_set ? 0u : (VkDescriptorSetLayoutCreateFlags)VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
                                                  (uint32_t)bl.size(), bl.data()};
            if (vkCreateDescriptorSetLayout(v->dev, &li, nullptr, &vp->set[0])) {
                plat_mutex_unlock(&v->layout_lock);
                snprintf(p->why, sizeof p->why, "no descriptor set layout for %zu bindings", bl.size());
                return 0;
            }
            v->interned_set_layouts.push_back({vp->use_desc_set, std::move(key), vp->set[0]});
        }
        vp->owns_layouts = false;
        sets.push_back(vp->set[0]);
        sets.push_back(v->pool_layout);   // (CG_SHADER_POOL_SET: the descriptor pools, every program's)
        const VkShaderStageFlags ps = push.empty() ? 0 : push[0].stageFlags;
        const uint32_t pb = push.empty() ? 0 : push[0].size;
        for (const auto &entry : v->interned_pipe_layouts)
            if (entry.set0 == vp->set[0] && entry.push_stages == ps && entry.push_bytes == pb) {
                vp->layout = entry.layout;
                break;
            }
        if (!vp->layout) {
            VkPipelineLayoutCreateInfo pl = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, (uint32_t)sets.size(),
                                             sets.data(), (uint32_t)push.size(), push.data()};
            if (vkCreatePipelineLayout(v->dev, &pl, nullptr, &vp->layout)) {
                plat_mutex_unlock(&v->layout_lock);
                snprintf(p->why, sizeof p->why, "vkCreatePipelineLayout failed");
                return 0;
            }
            v->interned_pipe_layouts.push_back({vp->set[0], ps, pb, vp->layout});
        }
        plat_mutex_unlock(&v->layout_lock);
    } else {
        VkDescriptorSetLayoutCreateInfo li = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr,
                                              vp->use_desc_set ? 0u : (VkDescriptorSetLayoutCreateFlags)VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
                                              (uint32_t)bl.size(), bl.data()};
        if (vkCreateDescriptorSetLayout(v->dev, &li, nullptr, &vp->set[0])) {
            snprintf(p->why, sizeof p->why, "no descriptor set layout for %zu bindings", bl.size());
            return 0;
        }
        sets.push_back(vp->set[0]);
        sets.push_back(v->pool_layout);   // (CG_SHADER_POOL_SET: the descriptor pools, every program's)
        VkPipelineLayoutCreateInfo pl = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, (uint32_t)sets.size(),
                                         sets.data(), (uint32_t)push.size(), push.data()};
        if (vkCreatePipelineLayout(v->dev, &pl, nullptr, &vp->layout)) {
            snprintf(p->why, sizeof p->why, "vkCreatePipelineLayout failed");
            return 0;
        }
    }
    for (int s = 0; s < CG_STAGES; s++)   // the constant banks given inline (CG_REC_CONST) it reads
        if (bins[s] && bins[s]->refl)
            for (uint32_t i = 0; i < bins[s]->refl->resource_count; i++) {
                const CgShaderResource &r = bins[s]->refl->resources[i];
                if (r.kind == CG_SHADER_RES_UNIFORM && (r.bank == 0 || r.bank == 2)) vp->inline_banks[s] |= 1u << r.bank;
            }
    // the shader objects, linked when there is more than one graphics stage
    for (int s : order) {
        if (!bins[s] || !bins[s]->refl) continue;
        const StageBin &b = *bins[s];
        if (v->pinned_stages >> s & 1) {
            const bool workgroup = s == CG_STAGE_CS || s == CG_STAGE_TASK || s == CG_STAGE_MESH;
            uint64_t local_size = 0;
            if (vk_spirv_uses_subgroup(b.spirv, b.words, workgroup ? &local_size : nullptr, s)) {
                if (workgroup && !local_size) {
                    snprintf(p->why, sizeof p->why, "wave32 stage workgroup size could not be resolved");
                    return 0;
                }
                if (workgroup && local_size > 32ull * v->max_compute_workgroup_subgroups) {
                    snprintf(p->why, sizeof p->why, "wave32 stage workgroup size exceeds device subgroup limit");
                    return 0;
                }
                vp->stage_pin32 |= 1u << s;
            }
        }
    }
    (void)nstages;
    (void)ngraphics;
    if (!create_set_shaders(v, p, vp, bl, sets, push, nullptr, 0, v->pipe_mode || as_modules, vp->sh, vp->mod, vp->bits,
                            p->why, sizeof p->why))
        return 0;
    // compiler constants
    uint64_t align = v->props.limits.minUniformBufferOffsetAlignment, total = 0;
    for (int s = 0; s < CG_STAGES; s++) {
        vp->c1_off[s] = total;
        if (bins[s] && bins[s]->refl && bins[s]->c1_size) total += (bins[s]->c1_size + align - 1) / align * align;
    }
    if (total) {
        vp->c1 = vk_buffer(v, total, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                           VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, &vp->c1a);
        if (!vp->c1) {
            for (int s = 0; s < CG_STAGES; ++s)
                if (bins[s] && bins[s]->c1_size && !bins[s]->answers.empty()) return 0;
        }
        for (int s = 0; vp->c1 && s < CG_STAGES; s++)
            if (bins[s] && bins[s]->refl && bins[s]->c1_size)
                memcpy((uint8_t *)vp->c1a.map + vp->c1_off[s], bins[s]->code.data() + bins[s]->c1_off, bins[s]->c1_size);
    }
    return 1;
}

static void release_set(Vk *v, VkProg *vp) {
    if (!vp) return;
    for (VkShaderEXT s : vp->sh)
        if (s) vkDestroyShaderEXT(v->dev, s, nullptr);
    for (VkShaderModule m : vp->mod)
        if (m) vkDestroyShaderModule(v->dev, m, nullptr);
    for (auto &t : vp->fs_typed)
        if (t.second) vkDestroyShaderModule(v->dev, t.second, nullptr);
    for (auto &t : vp->sh_typed)
        for (VkShaderEXT s : t.sh)
            if (s) vkDestroyShaderEXT(v->dev, s, nullptr);
    if (vp->owns_layouts) {
        for (VkDescriptorSetLayout l : vp->set)
            if (l) vkDestroyDescriptorSetLayout(v->dev, l, nullptr);
        if (vp->layout) vkDestroyPipelineLayout(v->dev, vp->layout, nullptr);
    }
    if (vp->cs_pipe) vkDestroyPipeline(v->dev, vp->cs_pipe, nullptr);
    if (vp->c1) vkDestroyBuffer(v->dev, vp->c1, nullptr), vk_free(v, &vp->c1a);
    for (VkProg *x : vp->topo) release_set(v, x);
    for (VkProg *x : vp->emu_cs) release_set(v, x);
    release_set(v, vp->pull);
    release_set(v, vp->mesh);
    delete vp;
}

// The stand-in's set (Program::vs_pull): the pulling vertex stage in the vertex stage's place. A set past the device's
// push descriptors or storage buffers per stage is not made; neither is one whose build fails: the program keeps its
// real pipelines and its draws skip while those build (standin_why says why)
static void build_pull(Vk *v, Program *p, VkProg *vp, const StageBin *const bins[CG_STAGES], const int state[CG_STAGES]) {
    const CgShaderReflection *r = p->vs_pull.refl;
    if (!r) return;
    uint32_t bindings = 0, storage = 0;
    for (int s = 0; s < CG_STAGES; s++) {
        const StageBin *b = s == CG_STAGE_VS ? &p->vs_pull : bins[s];
        if (!b || !b->refl) continue;
        uint32_t top = b->refl->bindings;
        for (uint32_t i = 0; i < b->refl->resource_count; i++) {
            const CgShaderResource &x = b->refl->resources[i];
            uint32_t end = x.binding + (x.count ? x.count : 1);
            if (end > top) top = end;
            if (s == CG_STAGE_VS && x.kind == CG_SHADER_RES_STORAGE) storage += x.count ? x.count : 1;
        }
        bindings += top;
    }
    if (storage > v->props.limits.maxPerStageDescriptorStorageBuffers) {
        snprintf(p->standin_why, sizeof p->standin_why, "%u bindings, %u storage buffers in the vertex stage: past the device's",
                 bindings, storage);
        return;
    }
    const StageBin *pb[CG_STAGES];
    for (int s = 0; s < CG_STAGES; s++) pb[s] = bins[s];
    pb[CG_STAGE_VS] = &p->vs_pull;
    VkProg *x = new VkProg;
    char why[sizeof p->why];
    memcpy(why, p->why, sizeof why);
    if (build_set(v, p, pb, state, x, 0)) {
        vp->pull = x;
    } else {
        snprintf(p->standin_why, sizeof p->standin_why, "%.119s", p->why);
        memcpy(p->why, why, sizeof why);   // (the program itself is fine)
        release_set(v, x);
    }
}

// The program's stages; with a geometry stage one set per input topology besides (the program's stages with that
// geometry stage); with the geometry emulation (Program::emulated) the storing vertex stage alone, and per input
// topology the draw stage with the pixel stage and the compute program (a compute pipeline)
int vk_program_build(void *self, Program *p) {
    Vk *v = (Vk *)self;
    if (p->st[CG_STAGE_CS].present) {   // a compute program: its stage as a module, made into a compute pipeline
        VkProg *vp = new VkProg;
        const StageBin *bins[CG_STAGES] = {};
        int state[CG_STAGES];
        for (int s = 0; s < CG_STAGES; s++) state[s] = s;
        bins[CG_STAGE_CS] = &p->st[CG_STAGE_CS];
        int ok = build_set(v, p, bins, state, vp, 1);
        if (ok) {
            VkComputePipelineCreateInfo ci = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
            ci.stage = vk_pipeline_stage_info(VK_SHADER_STAGE_COMPUTE_BIT, vp->mod[CG_STAGE_CS], vp->stage_pin32 >> CG_STAGE_CS & 1);
            ci.layout = vp->layout;
            VkResult r = vk_create_cached_pipeline(v, p, ci, 0, &vp->cs_pipe);
            if (r) snprintf(p->why, sizeof p->why, "vkCreateComputePipelines failed (%d)", (int)r), ok = 0;
        }
        if (!ok) {
            release_set(v, vp);
            return 0;
        }
        p->be = vp;
        return 1;
    }
    if (p->st[CG_STAGE_GS].present && !p->emulated && !v->has_geometry) {   // (no vertex stage stores either: vk_dev.cpp)
        snprintf(p->why, sizeof p->why, "a geometry stage: the device has none and cannot emulate them");
        return 0;
    }
    if ((p->st[CG_STAGE_TCS].present || p->st[CG_STAGE_TES].present) && !v->has_tess) {
        snprintf(p->why, sizeof p->why, "a tessellation stage: %s",
                 v->pipe_mode ? "the device has none" : "not drawn with shader objects");
        return 0;
    }
    VkProg *vp = new VkProg;
    for (int &x : vp->set_of) x = -1;   // (no set built yet)
    const StageBin *bins[CG_STAGES] = {};
    int state[CG_STAGES];
    for (int s = 0; s < CG_STAGES; s++) bins[s] = p->st[s].present ? &p->st[s] : nullptr, state[s] = s;
    bins[CG_STAGE_GS] = nullptr;   // (per input topology below)
    bins[CG_STAGE_TASK] = bins[CG_STAGE_MESH] = nullptr;   // (the mesh set's, below)
    if (p->emulated) bins[CG_STAGE_FS] = nullptr;   // the vertex stage stores, with the rasteriser off
    // The vertex stages' set, unless the program has a mesh stage and no vertex stage (its own set is then the mesh set)
    const int has_mesh = p->st[CG_STAGE_MESH].present;
    int ok = has_mesh && !p->st[CG_STAGE_VS].present ? 1 : build_set(v, p, bins, state, vp, 0);
    if (ok && has_mesh) {   // the mesh set: the task stage (if any), the mesh stage and the pixel stage
        if (!v->has_mesh || (p->st[CG_STAGE_TASK].present && !v->has_task)) {
            // (no mesh shaders on the device: no set, its mesh draws are skipped and counted; vk_exec.cpp)
        } else {
            const StageBin *mb[CG_STAGES] = {};
            mb[CG_STAGE_TASK] = p->st[CG_STAGE_TASK].present ? &p->st[CG_STAGE_TASK] : nullptr;
            mb[CG_STAGE_MESH] = &p->st[CG_STAGE_MESH];
            mb[CG_STAGE_FS] = p->st[CG_STAGE_FS].present ? &p->st[CG_STAGE_FS] : nullptr;
            vp->mesh = new VkProg;
            ok = build_set(v, p, mb, state, vp->mesh, 0);
        }
    }
    if (ok && v->standins && (!p->st[CG_STAGE_GS].present || p->emulated)) build_pull(v, p, vp, bins, state);
    for (int t = 0; ok && p->st[CG_STAGE_GS].present && t < 5; t++) {
        if (!p->gs_ds[t].refl || (p->emulated && !p->gs_cs[t].refl)) continue;
        const StageBin *db[CG_STAGES] = {}, *cb[CG_STAGES] = {};
        int ds[CG_STAGES], cs[CG_STAGES];
        for (int s = 0; s < CG_STAGES; s++) db[s] = bins[s], ds[s] = cs[s] = s;
        db[CG_STAGE_FS] = p->st[CG_STAGE_FS].present ? &p->st[CG_STAGE_FS] : nullptr;
        vp->topo[t] = new VkProg;
        if (!p->emulated) {   // the program's stages with this geometry stage
            db[CG_STAGE_GS] = &p->gs_ds[t];
            ok = build_set(v, p, db, ds, vp->topo[t], 0);
            continue;
        }
        db[CG_STAGE_VS] = &p->gs_ds[t], ds[CG_STAGE_VS] = CG_STAGE_GS;   // the draw stage: the geometry stage's bindings
        cb[CG_STAGE_CS] = &p->gs_cs[t], cs[CG_STAGE_CS] = CG_STAGE_GS;
        vp->emu_cs[t] = new VkProg;
        ok = build_set(v, p, db, ds, vp->topo[t], 0) && build_set(v, p, cb, cs, vp->emu_cs[t], 1);
        if (ok) {
            VkComputePipelineCreateInfo ci = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
            ci.stage = vk_pipeline_stage_info(VK_SHADER_STAGE_COMPUTE_BIT, vp->emu_cs[t]->mod[CG_STAGE_CS],
                                              vp->emu_cs[t]->stage_pin32 >> CG_STAGE_CS & 1);
            ci.layout = vp->emu_cs[t]->layout;
            VkResult r = vk_create_cached_pipeline(v, p, ci, 1 + t, &vp->emu_cs[t]->cs_pipe);
            if (r) snprintf(p->why, sizeof p->why, "geometry emulation: vkCreateComputePipelines failed (%d)", (int)r), ok = 0;
        }
    }
    if (!ok) {
        release_set(v, vp);
        return 0;
    }
    // Publish the proof with the program summary. A pulling stand-in can replace the vertex module at draw time.
    static const bool readonly_vertex = [] {
        const char *setting = getenv("CG_VK_READONLY_VERTEX_GLOBALS");
        return setting && atoi(setting);
    }();
    const StageBin &vs = p->st[CG_STAGE_VS];
    if (readonly_vertex && !has_mesh && !p->st[CG_STAGE_GS].present && vs.refl &&
        (vs.refl->features & CG_SHADER_F_GLOBAL_MEMORY) && vk_no_buffer_stores(vp->mirror_stage[CG_STAGE_VS]) &&
        (!vp->pull || vk_no_buffer_stores(vp->pull->mirror_stage[CG_STAGE_VS])))
        p->sum.vertex_global_readonly = 1;
    p->be = vp;
    return 1;
}

VkShaderModule vk_fs_typed(Vk *v, Program *p, VkProg *set, const uint32_t color_fmt[CG_MAX_COLOR], uint32_t blend_en) {
    const StageBin *fs = set->bin[CG_STAGE_FS];
    VkShaderModule base = set->mod[CG_STAGE_FS];
    if (!base || !fs || !fs->refl) return base;
    const auto variant = fragment_variant(*fs, color_fmt, blend_en, !!(v->statics & PS_BLEND));
    const uint64_t key = variant.key;
    if (!key) return base;   // (every target float, none to guard: the translation as it is)
    plat_mutex_lock(&v->typed_lock);
    for (auto &t : set->fs_typed)
        if (t.first == key) {
            VkShaderModule m = t.second;
            plat_mutex_unlock(&v->typed_lock);
            return m ? m : base;
        }
    // (made under the lock: a few per game, and two builds asking for the same one wait for it)
    VkShaderModule mod = VK_NULL_HANDLE;
    char why[200] = "";
    std::vector<uint32_t> raw;
    if (stage_typed_spirv(*fs, variant, raw, why, sizeof why)) {
        std::vector<uint32_t> code = with_binding_base(raw.data(), raw.size(), set->binding_base[CG_STAGE_FS]);
        VkShaderModuleCreateInfo mi = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, code.size() * 4, code.data()};
        VkResult r = vkCreateShaderModule(v->dev, &mi, nullptr, &mod);
        if (r) snprintf(why, sizeof why, "vkCreateShaderModule failed (%d)", (int)r), mod = VK_NULL_HANDLE;
    }
    if (!mod)
        vk_log(v, "core: program %u: no pixel stage for its targets' classes and NaN guard (%#llx): %s; drawn with the base one",
               p->id, (unsigned long long)key, why);
    set->fs_typed.push_back({key, mod});
    plat_mutex_unlock(&v->typed_lock);
    return mod ? mod : base;
}

bool vk_sh_typed(Vk *v, Program *p, VkProg *set, const uint32_t color_fmt[CG_MAX_COLOR], uint32_t blend_en,
                 VkShaderEXT out[CG_STAGES]) {
    const StageBin *fs = set ? set->bin[CG_STAGE_FS] : nullptr;
    if (!set || !set->sh[CG_STAGE_FS] || !fs || !fs->refl) return false;
    const auto variant = fragment_variant(*fs, color_fmt, blend_en, false);
    const uint64_t key = variant.key;
    if (!key) {
        memcpy(out, set->sh, sizeof set->sh);
        return true;
    }
    plat_mutex_lock(&v->typed_lock);
    for (const auto &t : set->sh_typed)
        if (t.key == key) {
            if (t.ok) memcpy(out, t.sh, sizeof t.sh);
            plat_mutex_unlock(&v->typed_lock);
            return t.ok;
        }
    VkProg::ShTyped entry;
    entry.key = key;
    char why[200] = "";
    std::vector<uint32_t> raw;
    if (stage_typed_spirv(*fs, variant, raw, why, sizeof why)) {
        std::vector<uint32_t> fs_code = with_binding_base(raw.data(), raw.size(), set->binding_base[CG_STAGE_FS]);
        static const int order[] = {CG_STAGE_TASK, CG_STAGE_MESH, CG_STAGE_VS,  CG_STAGE_TCS,
                                    CG_STAGE_TES,  CG_STAGE_GS,   CG_STAGE_FS,  CG_STAGE_CS};
        std::vector<VkDescriptorSetLayoutBinding> bl;
        for (int s : order) {
            if (!set->bin[s] || !set->bin[s]->refl) continue;
            const CgShaderReflection &r = *set->bin[s]->refl;
            for (uint32_t i = 0; i < r.resource_count; i++) {
                const CgShaderResource &res = r.resources[i];
                uint32_t cnt = res.count ? res.count : 1;
                bl.push_back({set->binding_base[s] + res.binding, desc_type(res.kind), cnt,
                              (VkShaderStageFlags)stage_bit(s), nullptr});
            }
        }
        std::vector<VkDescriptorSetLayout> sets = {set->set[0], v->pool_layout};
        std::vector<VkPushConstantRange> push;
        if (set->push_bytes) push.push_back({set->push_stages, 0, set->push_bytes});
        entry.ok = create_set_shaders(v, p, set, bl, sets, push, &fs_code, key, false, entry.sh, nullptr, nullptr,
                                      why, sizeof why) != 0;
    }
    if (!entry.ok)
        vk_log(v, "core: program %u: no pixel shader object for its targets' classes (%#llx): %s; drawn with the base one",
               p->id, (unsigned long long)key, why);
    set->sh_typed.push_back(entry);
    if (entry.ok) memcpy(out, entry.sh, sizeof entry.sh);
    plat_mutex_unlock(&v->typed_lock);
    return entry.ok;
}

void vk_prog_free_layouts(Vk *v) {
    if (!v->layout_lock_ready) return;
    plat_mutex_lock(&v->layout_lock);
    for (const auto &entry : v->interned_pipe_layouts)
        if (entry.layout) vkDestroyPipelineLayout(v->dev, entry.layout, nullptr);
    for (const auto &entry : v->interned_set_layouts)
        if (entry.layout) vkDestroyDescriptorSetLayout(v->dev, entry.layout, nullptr);
    v->interned_pipe_layouts.clear();
    v->interned_set_layouts.clear();
    plat_mutex_unlock(&v->layout_lock);
}

void vk_program_release(void *self, Program *p) {
    Vk *v = (Vk *)self;
    if (v->quarantine) return;
    VkProg *vp = (VkProg *)p->be;
    if (!vp) return;
    release_set(v, vp);
    p->be = nullptr;
}

}   // namespace cg
