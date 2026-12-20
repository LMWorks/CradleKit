// SPDX-License-Identifier: GPL-3.0-or-later
#include "cg_shader_cache.h"

#include <cstring>
#include <spirv/unified1/spirv.hpp11>
#include <utility>
#include <vector>

namespace cg_shader {
namespace {

using spv::Decoration;
using spv::ExecutionModel;
using spv::Op;
using spv::StorageClass;

bool is_marked(uint32_t id, const std::vector<uint8_t> &kind) {
    return id < kind.size() && kind[id] != 0;
}

bool any_marked(const uint32_t *a, uint32_t begin, uint32_t end, const std::vector<uint8_t> &kind) {
    for (uint32_t j = begin; j < end; ++j)
        if (is_marked(a[j], kind)) return true;
    return false;
}

// Skips literal/string operands so data words never false-match a retyped output variable ID.
bool has_marked_id_in_global_op(Op op, const uint32_t *a, uint32_t n_ops, const std::vector<uint8_t> &kind) {
    switch (op) {
    case Op::OpSource:
    case Op::OpSourceExtension:
    case Op::OpSourceContinued:
    case Op::OpString:
    case Op::OpExtension:
    case Op::OpExtInstImport:
    case Op::OpCapability:
    case Op::OpMemoryModel:
    case Op::OpModuleProcessed:
    case Op::OpNoLine:
        return false;
    case Op::OpLine:
    case Op::OpExecutionMode:
    case Op::OpMemberName:
    case Op::OpMemberDecorate:
    case Op::OpMemberDecorateString:
    case Op::OpDecorateString:
    case Op::OpTypeInt:
    case Op::OpTypeFloat:
    case Op::OpTypeForwardPointer:
        return n_ops >= 1 && is_marked(a[0], kind);
    case Op::OpName:
        // Allowed for marked output variables.
        return false;
    case Op::OpEntryPoint:
        // Interface IDs follow the null-terminated name string and may reference marked outputs.
        return n_ops >= 2 && is_marked(a[1], kind);
    case Op::OpDecorate:
        if (n_ops == 3 && a[1] == uint32_t(Decoration::Location) && is_marked(a[0], kind)) return false;
        return n_ops >= 1 && is_marked(a[0], kind);
    case Op::OpDecorateId:
        return (n_ops >= 1 && is_marked(a[0], kind)) || any_marked(a, 2, n_ops, kind);
    case Op::OpGroupDecorate:
        return any_marked(a, 0, n_ops, kind);
    case Op::OpGroupMemberDecorate:
        if (n_ops >= 1 && is_marked(a[0], kind)) return true;
        for (uint32_t j = 1; j < n_ops; j += 2)
            if (is_marked(a[j], kind)) return true;
        return false;
    case Op::OpExecutionModeId:
        return (n_ops >= 1 && is_marked(a[0], kind)) || any_marked(a, 2, n_ops, kind);
    case Op::OpTypeVector:
    case Op::OpTypeMatrix:
    case Op::OpTypeImage:
    case Op::OpConstant:
    case Op::OpSpecConstant:
    case Op::OpConstantSampler:
        return any_marked(a, 0, n_ops < 2 ? n_ops : 2, kind);
    case Op::OpTypePointer:
        return (n_ops >= 1 && is_marked(a[0], kind)) || (n_ops >= 3 && is_marked(a[2], kind));
    case Op::OpSpecConstantOp:
        return any_marked(a, 0, n_ops < 2 ? n_ops : 2, kind) || any_marked(a, 3, n_ops, kind);
    case Op::OpVariable:
        // Defining declarations of marked outputs were validated in Pass 1b (len == 4).
        if (n_ops == 3 && a[1] < kind.size() && (kind[a[1]] & 3)) return is_marked(a[0], kind);
        return (n_ops >= 1 && is_marked(a[0], kind)) || (n_ops >= 2 && is_marked(a[1], kind)) ||
               (n_ops >= 4 && is_marked(a[3], kind));
    default:
        return any_marked(a, 0, n_ops, kind);
    }
}

bool has_marked_id_in_func_op(Op op, const uint32_t *a, uint32_t n_ops, const std::vector<uint8_t> &kind) {
    switch (op) {
    case Op::OpNoLine:
    case Op::OpFunctionEnd:
    case Op::OpKill:
    case Op::OpReturn:
    case Op::OpUnreachable:
    case Op::OpDemoteToHelperInvocation:
    case Op::OpTerminateInvocation:
        return false;
    case Op::OpLine:
    case Op::OpSelectionMerge:
        return n_ops >= 1 && is_marked(a[0], kind);
    case Op::OpLoopMerge:
    case Op::OpCopyMemory:
    case Op::OpSwitch:
        return any_marked(a, 0, n_ops < 2 ? n_ops : 2, kind);
    case Op::OpLoad:
    case Op::OpCopyMemorySized:
    case Op::OpBranchConditional:
        return any_marked(a, 0, n_ops < 3 ? n_ops : 3, kind);
    case Op::OpVectorShuffle:
    case Op::OpCompositeInsert:
        return any_marked(a, 0, n_ops < 4 ? n_ops : 4, kind);
    case Op::OpCompositeExtract:
        return any_marked(a, 0, n_ops < 3 ? n_ops : 3, kind);
    case Op::OpFunction:
        return any_marked(a, 0, n_ops < 2 ? n_ops : 2, kind) || (n_ops >= 4 && is_marked(a[3], kind));
    case Op::OpVariable:
        return any_marked(a, 0, n_ops < 2 ? n_ops : 2, kind) || (n_ops >= 4 && is_marked(a[3], kind));
    case Op::OpExtInst:
        return any_marked(a, 0, n_ops < 3 ? n_ops : 3, kind) || any_marked(a, 4, n_ops, kind);
    default:
        return any_marked(a, 0, n_ops, kind);
    }
}

uint32_t make_word0(Op op, uint32_t len) {
    return (len << 16) | uint32_t(op);
}

bool rewrite_impl(const uint32_t *spirv, size_t words, const uint8_t color_types[8], std::vector<uint32_t> &out) {
    if (!spirv || !color_types || words < 5 || words > (1u << 26) || spirv[0] != spv::MagicNumber) return false;
    const uint32_t bound = spirv[3];
    if (bound == 0 || bound > (1u << 24)) return false;
    for (int i = 0; i < 8; ++i) {
        if (color_types[i] != CG_SHADER_TYPE_FLOAT && color_types[i] != CG_SHADER_TYPE_SINT &&
            color_types[i] != CG_SHADER_TYPE_UINT)
            return false;
    }

    // Pass 1a: verify framing, locate the first OpFunction, and collect entry points, scalar types, and decorations.
    size_t fn_at = words;
    uint32_t entry_points = 0;
    uint32_t f32 = 0, u32 = 0, i32 = 0;
    std::vector<uint8_t> has_loc(bound, 0), other_decor(bound, 0);
    std::vector<uint32_t> loc(bound, 0);

    for (size_t i = 5; i < words;) {
        const uint32_t len = spirv[i] >> 16;
        const auto op = static_cast<Op>(spirv[i] & 0xffff);
        if (!len || len > words - i) return false;
        if (op == Op::OpFunction && fn_at == words) fn_at = i;
        if (i < fn_at) {
            const uint32_t *a = spirv + i + 1;
            switch (op) {
            case Op::OpEntryPoint:
                if (len < 4 || a[0] != uint32_t(ExecutionModel::Fragment)) return false;
                ++entry_points;
                break;
            case Op::OpTypeFloat:
                if (len == 3 && a[1] == 32 && a[0] < bound) f32 = a[0];
                break;
            case Op::OpTypeInt:
                if (len == 4 && a[1] == 32 && a[0] < bound) {
                    if (a[2] == 0) u32 = a[0];
                    else if (a[2] == 1) i32 = a[0];
                }
                break;
            case Op::OpDecorate:
                if (len >= 3 && a[0] < bound) {
                    if (a[1] == uint32_t(Decoration::Location) && len == 4 && !has_loc[a[0]]) {
                        has_loc[a[0]] = 1;
                        loc[a[0]] = a[2];
                    } else {
                        other_decor[a[0]] = 1;
                    }
                }
                break;
            case Op::OpDecorateId:
                if (len >= 3 && a[0] < bound) other_decor[a[0]] = 1;
                for (uint32_t j = 2; j < len - 1; ++j)
                    if (a[j] < bound) other_decor[a[j]] = 1;
                break;
            case Op::OpDecorateString:
                if (len >= 3 && a[0] < bound) other_decor[a[0]] = 1;
                break;
            case Op::OpGroupDecorate:
                for (uint32_t j = 1; j < len - 1; ++j)
                    if (a[j] < bound) other_decor[a[j]] = 1;
                break;
            default:
                break;
            }
        }
        i += len;
    }
    if (fn_at == words || entry_points != 1) return false;

    // Pass 1b: collect vec4 types, Output pointer types, and Output variables to retype.
    uint32_t v4f = 0, v4u = 0, v4i = 0;
    for (size_t i = 5; i < fn_at;) {
        const uint32_t len = spirv[i] >> 16;
        const auto op = static_cast<Op>(spirv[i] & 0xffff);
        const uint32_t *a = spirv + i + 1;
        if (op == Op::OpTypeVector && len == 4 && a[2] == 4 && a[0] < bound) {
            if (f32 && a[1] == f32) v4f = a[0];
            else if (u32 && a[1] == u32) v4u = a[0];
            else if (i32 && a[1] == i32) v4i = a[0];
        }
        i += len;
    }

    std::vector<uint8_t> is_ptr_out_v4f(bound, 0), is_ptr_out_f32(bound, 0);
    uint32_t ptr_out_v4u = 0, ptr_out_v4i = 0, ptr_out_u32 = 0, ptr_out_i32 = 0;
    for (size_t i = 5; i < fn_at;) {
        const uint32_t len = spirv[i] >> 16;
        const auto op = static_cast<Op>(spirv[i] & 0xffff);
        const uint32_t *a = spirv + i + 1;
        if (op == Op::OpTypePointer && len == 4 && a[1] == uint32_t(StorageClass::Output) && a[0] < bound) {
            if (v4f && a[2] == v4f) is_ptr_out_v4f[a[0]] = 1;
            if (f32 && a[2] == f32) is_ptr_out_f32[a[0]] = 1;
            if (v4u && a[2] == v4u) ptr_out_v4u = a[0];
            if (v4i && a[2] == v4i) ptr_out_v4i = a[0];
            if (u32 && a[2] == u32) ptr_out_u32 = a[0];
            if (i32 && a[2] == i32) ptr_out_i32 = a[0];
        }
        i += len;
    }

    // kind: 1 = SINT, 2 = UINT; bit 4 marks scalar OpAccessChain IDs derived from a retyped output variable.
    std::vector<uint8_t> kind(bound, 0);
    std::vector<std::pair<uint32_t, uint8_t>> moved;
    uint32_t seen_loc_mask = 0;
    bool need_sint = false, need_uint = false;

    for (size_t i = 5; i < fn_at;) {
        const uint32_t len = spirv[i] >> 16;
        const auto op = static_cast<Op>(spirv[i] & 0xffff);
        if (op == Op::OpVariable) {
            if (len < 4) return false;
            const uint32_t *a = spirv + i + 1;
            if (a[0] >= bound || a[1] >= bound) return false;
            if (a[2] == uint32_t(StorageClass::Output) && has_loc[a[1]]) {
                const uint32_t l = loc[a[1]];
                const uint8_t k = l < 8 ? color_types[l] : uint8_t(CG_SHADER_TYPE_FLOAT);
                if (k == CG_SHADER_TYPE_SINT || k == CG_SHADER_TYPE_UINT) {
                    if (len != 4 || other_decor[a[1]] || !f32 || !v4f || !is_ptr_out_v4f[a[0]] ||
                        (seen_loc_mask & (1u << l)))
                        return false;
                    seen_loc_mask |= 1u << l;
                    kind[a[1]] = k;
                    moved.emplace_back(a[1], k);
                    if (k == CG_SHADER_TYPE_SINT) need_sint = true;
                    else need_uint = true;
                }
            }
        }
        i += len;
    }

    if (moved.empty()) {
        out.assign(spirv, spirv + words);
        return true;
    }

    // Global whitelist check: reject any unexpected reference to a retyped output variable before OpFunction.
    for (size_t i = 5; i < fn_at;) {
        const uint32_t len = spirv[i] >> 16;
        const auto op = static_cast<Op>(spirv[i] & 0xffff);
        if (has_marked_id_in_global_op(op, spirv + i + 1, len - 1, kind)) return false;
        i += len;
    }

    // Pass 2: emit header, global section minus moved variables, new types, moved variables, and rewritten bodies.
    uint32_t next_id = bound;
    out.clear();
    out.reserve(words + 32);
    out.insert(out.end(), spirv, spirv + 5);

    for (size_t i = 5; i < fn_at;) {
        const uint32_t len = spirv[i] >> 16;
        const auto op = static_cast<Op>(spirv[i] & 0xffff);
        if (op == Op::OpVariable && len == 4 && (kind[spirv[i + 2]] & 3)) {
            i += len;
            continue;
        }
        out.insert(out.end(), spirv + i, spirv + i + len);
        i += len;
    }

    auto emit_int_types = [&](uint32_t signedness, uint32_t &scalar, uint32_t &vec4, uint32_t &pv4, uint32_t &ps) {
        if (!scalar) {
            scalar = next_id++;
            out.push_back(make_word0(Op::OpTypeInt, 4));
            out.push_back(scalar);
            out.push_back(32);
            out.push_back(signedness);
        }
        if (!vec4) {
            vec4 = next_id++;
            out.push_back(make_word0(Op::OpTypeVector, 4));
            out.push_back(vec4);
            out.push_back(scalar);
            out.push_back(4);
        }
        if (!pv4) {
            pv4 = next_id++;
            out.push_back(make_word0(Op::OpTypePointer, 4));
            out.push_back(pv4);
            out.push_back(uint32_t(StorageClass::Output));
            out.push_back(vec4);
        }
        if (!ps) {
            ps = next_id++;
            out.push_back(make_word0(Op::OpTypePointer, 4));
            out.push_back(ps);
            out.push_back(uint32_t(StorageClass::Output));
            out.push_back(scalar);
        }
    };
    if (need_uint) emit_int_types(0, u32, v4u, ptr_out_v4u, ptr_out_u32);
    if (need_sint) emit_int_types(1, i32, v4i, ptr_out_v4i, ptr_out_i32);

    // Emit moved Output variables after their new pointer types to avoid forward references.
    for (const auto &[var_id, k] : moved) {
        out.push_back(make_word0(Op::OpVariable, 4));
        out.push_back(k == CG_SHADER_TYPE_UINT ? ptr_out_v4u : ptr_out_v4i);
        out.push_back(var_id);
        out.push_back(uint32_t(StorageClass::Output));
    }

    for (size_t i = fn_at; i < words;) {
        const uint32_t len = spirv[i] >> 16;
        const auto op = static_cast<Op>(spirv[i] & 0xffff);
        const uint32_t *a = spirv + i + 1;
        if (op == Op::OpAccessChain || op == Op::OpInBoundsAccessChain) {
            if (len >= 4 && a[2] < bound && (kind[a[2]] & 3)) {
                if ((kind[a[2]] & 4) || len != 5 || a[0] >= bound || !is_ptr_out_f32[a[0]] || a[1] >= bound ||
                    is_marked(a[3], kind))
                    return false;
                const uint8_t k = kind[a[2]] & 3;
                kind[a[1]] = uint8_t(k | 4);
                out.push_back(spirv[i]);
                out.push_back(k == CG_SHADER_TYPE_UINT ? ptr_out_u32 : ptr_out_i32);
                out.push_back(a[1]);
                out.push_back(a[2]);
                out.push_back(a[3]);
                i += len;
                continue;
            }
        } else if (op == Op::OpStore) {
            if (len < 3) return false;
            if (is_marked(a[1], kind)) return false;
            if (a[0] < bound && (kind[a[0]] & 3)) {
                if (!(kind[a[0]] & 4) || len != 3) return false;
                const uint8_t k = kind[a[0]] & 3;
                const uint32_t tmp = next_id++;
                out.push_back(make_word0(Op::OpBitcast, 4));
                out.push_back(k == CG_SHADER_TYPE_UINT ? u32 : i32);
                out.push_back(tmp);
                out.push_back(a[1]);
                out.push_back(make_word0(Op::OpStore, 3));
                out.push_back(a[0]);
                out.push_back(tmp);
                i += len;
                continue;
            }
        }
        if (has_marked_id_in_func_op(op, a, len - 1, kind)) return false;
        out.insert(out.end(), spirv + i, spirv + i + len);
        i += len;
    }

    out[3] = next_id;
    return true;
}

} // namespace

bool rewrite_int_outputs(const uint32_t *spirv, size_t words, const uint8_t color_types[8],
                         std::vector<uint32_t> &out) {
    try {
        return rewrite_impl(spirv, words, color_types, out);
    } catch (...) {
        out.clear();
        return false;
    }
}

} // namespace cg_shader

extern "C" size_t cg_shader_int_outputs(const uint32_t *spirv, size_t words, const uint8_t color_types[8],
                                        uint32_t *out, size_t capacity) {
    try {
        std::vector<uint32_t> tmp;
        if (!cg_shader::rewrite_int_outputs(spirv, words, color_types, tmp)) return 0;
        if (!out) return tmp.size();
        if (capacity < tmp.size()) return 0;
        std::memcpy(out, tmp.data(), tmp.size() * sizeof(uint32_t));
        return tmp.size();
    } catch (...) {
        return 0;
    }
}
