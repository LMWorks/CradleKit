// SPDX-FileCopyrightText: Copyright 2023 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <array>
#include <iterator>
#include <optional>
#include <vector>

#include "shader_recompiler/frontend/ir/program.h"
#include "shader_recompiler/ir_opt/passes.h"

namespace Shader::Optimization {

void ConditionalBarrierPass(IR::Program& program) {
    s32 conditional_control_flow_count{0};
    s32 conditional_return_count{0};
    for (IR::AbstractSyntaxNode& node : program.syntax_list) {
        switch (node.type) {
        case IR::AbstractSyntaxNode::Type::If:
        case IR::AbstractSyntaxNode::Type::Loop:
            conditional_control_flow_count++;
            break;
        case IR::AbstractSyntaxNode::Type::EndIf:
        case IR::AbstractSyntaxNode::Type::Repeat:
            conditional_control_flow_count--;
            break;
        case IR::AbstractSyntaxNode::Type::Unreachable:
        case IR::AbstractSyntaxNode::Type::Return:
            if (conditional_control_flow_count > 0) {
                conditional_return_count++;
            }
            break;
        case IR::AbstractSyntaxNode::Type::Block:
            for (IR::Inst& inst : node.data.block->Instructions()) {
                if ((conditional_control_flow_count > 0 || conditional_return_count > 0) &&
                    inst.GetOpcode() == IR::Opcode::Barrier) {
                    LOG_WARNING(Shader, "Barrier within conditional control flow");
                    inst.ReplaceOpcode(IR::Opcode::Identity);
                }
            }
            break;
        default:
            break;
        }
    }
    ASSERT(conditional_control_flow_count == 0);
}

namespace {
enum class Variation { Unknown, Uniform, Distinct };

// Distinct means injective over this workgroup. Unknown includes phis, loads and
// expressions outside this small proof. The depth limit also bounds analysis cost.
Variation Classify(IR::Value value, const IR::Program& program, unsigned depth) {
    if (value.IsImmediate()) return Variation::Uniform;
    if (depth == 0) return Variation::Unknown;
    const auto* inst = value.InstRecursive();
    const auto op = inst->GetOpcode();
    if (op == IR::Opcode::CompositeExtractU32x3 && inst->Arg(1).IsImmediate()) {
        const auto* vec = inst->Arg(0).TryInstRecursive();
        if (!vec) return Variation::Unknown;
        const u32 axis = inst->Arg(1).Resolve().U32();
        if (axis < 3 && vec->GetOpcode() == IR::Opcode::WorkgroupId) return Variation::Uniform;
        if (axis < 3 && vec->GetOpcode() == IR::Opcode::LocalInvocationId &&
            program.workgroup_size[(axis + 1) % 3] == 1 && program.workgroup_size[(axis + 2) % 3] == 1)
            return Variation::Distinct;
    }
    if (op == IR::Opcode::IAdd32 || op == IR::Opcode::IMul32 || op == IR::Opcode::ShiftLeftLogical32) {
        const auto a = Classify(inst->Arg(0), program, depth - 1);
        const auto b = Classify(inst->Arg(1), program, depth - 1);
        if (a == Variation::Uniform && b == Variation::Uniform) return Variation::Uniform;
        // Adding any uniform offset preserves injectivity, even on u32 wrap.
        if (op == IR::Opcode::IAdd32 && (a == Variation::Uniform || b == Variation::Uniform))
            return a == Variation::Uniform ? b : a;
    }
    return Variation::Unknown;
}

bool AtMostOne(IR::Value cond, const IR::Program& program) {
    bool negated = false;
    for (const IR::Inst* inst = cond.TryInstRecursive(); inst; inst = cond.TryInstRecursive()) {
        const auto op = inst->GetOpcode();
        if (op == IR::Opcode::ConditionRef || op == IR::Opcode::LogicalNot) {
            if (op == IR::Opcode::LogicalNot) negated = !negated;
            cond = inst->Arg(0);
            continue;
        }
        if (op != (negated ? IR::Opcode::INotEqual : IR::Opcode::IEqual)) return false;
        const auto a = Classify(inst->Arg(0), program, 8);
        const auto b = Classify(inst->Arg(1), program, 8);
        return (a == Variation::Distinct && b == Variation::Uniform) ||
               (b == Variation::Distinct && a == Variation::Uniform);
    }
    return false;
}

// Evaluate a small integer address expression for a single local invocation.
std::optional<u32> SharedAddress(IR::Value value, u32 lane, unsigned depth = 12) {
    if (value.IsImmediate()) return value.Type() == IR::Type::U1 ? value.U1() : value.U32();
    const auto* inst = value.TryInstRecursive();
    if (!inst || !depth) return {};
    using IR::Opcode;
    const auto op = inst->GetOpcode();
    if (op == Opcode::CompositeExtractU32x3 && inst->Arg(1).IsImmediate()) {
        const auto* vec = inst->Arg(0).TryInstRecursive();
        const u32 axis = inst->Arg(1).U32();
        if (vec && vec->GetOpcode() == Opcode::LocalInvocationId && axis < 3)
            return axis == 0 ? lane : 0;
    }
    if (op == Opcode::SelectU32) {
        const auto cond = SharedAddress(inst->Arg(0), lane, depth - 1);
        return cond ? SharedAddress(inst->Arg(*cond ? 1 : 2), lane, depth - 1) : std::nullopt;
    }
    switch (op) {
    case Opcode::IAdd32: case Opcode::ISub32: case Opcode::IMul32:
    case Opcode::ULessThan: case Opcode::ULessThanEqual: case Opcode::UMin32:
    case Opcode::IEqual: case Opcode::INotEqual:
    case Opcode::BitwiseAnd32: case Opcode::BitwiseOr32:
    case Opcode::ShiftLeftLogical32: case Opcode::ShiftRightLogical32: break;
    default: return {};
    }
    const auto a = SharedAddress(inst->Arg(0), lane, depth - 1);
    const auto b = SharedAddress(inst->Arg(1), lane, depth - 1);
    if (!a || !b) return {};
    switch (op) {
    case Opcode::IAdd32: return *a + *b;
    case Opcode::ISub32: return *a - *b;
    case Opcode::IMul32: return *a * *b;
    case Opcode::ULessThan: return *a < *b;
    case Opcode::ULessThanEqual: return *a <= *b;
    case Opcode::UMin32: return std::min(*a, *b);
    case Opcode::IEqual: return *a == *b;
    case Opcode::INotEqual: return *a != *b;
    case Opcode::BitwiseAnd32: return *a & *b;
    case Opcode::BitwiseOr32: return *a | *b;
    case Opcode::ShiftLeftLogical32: if (*b < 32) return *a << *b; return {};
    case Opcode::ShiftRightLogical32: if (*b < 32) return *a >> *b; return {};
    default: return {};
    }
}

constexpr u32 MaxInvocations = 64;
struct SharedAccess {
    std::array<u32, MaxInvocations> first;
    u32 bytes;
    bool write;
};

bool CollectSharedAccesses(const IR::Program& program, const IR::Block& origin, const IR::Inst& barrier,
                           bool before, std::vector<SharedAccess>& accesses) {
    using IR::Opcode;
    // Stop each path at a guest workgroup barrier. Earlier accesses are already ordered.
    std::vector<const IR::Block*> blocks{&origin};
    for (size_t i = 0; i < blocks.size(); ++i) {
        const auto* block = blocks[i];
        const auto& list = block->Instructions();
        auto begin = list.begin(), end = list.end();
        if (i == 0) {
            const auto pivot = list.iterator_to(barrier);
            if (before) end = pivot;
            else begin = std::next(pivot);
        }
        bool ordered = false;
        if (before) {
            for (auto it = end; it != begin;) {
                if ((--it)->GetOpcode() != Opcode::Barrier) continue;
                begin = std::next(it);
                ordered = true;
                break;
            }
        }
        for (auto it = begin; it != end; ++it) {
            const auto op = it->GetOpcode();
            if (op == Opcode::Barrier) {
                ordered = true;
                break;
            }
            const bool load = op >= Opcode::LoadSharedU8 && op <= Opcode::LoadSharedU128;
            const bool write = op >= Opcode::WriteSharedU8 && op <= Opcode::WriteSharedU128;
            if (!load && !write) {
                if (op >= Opcode::SharedAtomicIAdd32 && op <= Opcode::SharedAtomicCompareExchange32) return false;
                continue;
            }
            if (accesses.size() == 64) return false;
            SharedAccess access{};
            access.write = write;
            switch (op) {
            case Opcode::LoadSharedU32: case Opcode::WriteSharedU32: access.bytes = 4; break;
            case Opcode::LoadSharedU64: case Opcode::WriteSharedU64: access.bytes = 8; break;
            case Opcode::LoadSharedU128: case Opcode::WriteSharedU128: access.bytes = 16; break;
            default: return false;
            }
            for (u32 lane = 0; lane < program.workgroup_size[0]; ++lane) {
                const auto addr = SharedAddress(it->Arg(0), lane);
                if (!addr || (*addr & 3) || u64(*addr) + access.bytes > program.shared_memory_size) return false;
                access.first[lane] = *addr;
            }
            accesses.push_back(access);
        }
        if (ordered) continue;
        const auto next = before ? block->ImmPredecessors() : block->ImmSuccessors();
        for (const auto* other : next) {
            if (other == &origin) return false;
            if (std::find(blocks.begin(), blocks.end(), other) != blocks.end()) continue;
            if (blocks.size() == 16) return false;
            blocks.push_back(other);
        }
    }
    return true;
}

// Inferred barriers only need to order shared accesses between different invocations.
bool DisjointAcrossInvocations(const IR::Program& program, const IR::Block& block, const IR::Inst& barrier) {
    const auto [x, y, z] = program.workgroup_size;
    if (x > MaxInvocations || y != 1 || z != 1) return false;
    std::vector<SharedAccess> before, after;
    if (!CollectSharedAccesses(program, block, barrier, true, before) ||
        !CollectSharedAccesses(program, block, barrier, false, after)) return false;
    for (const auto& a : before) {
        for (const auto& b : after) {
            if (!a.write && !b.write) continue;
            for (u32 src = 0; src < x; ++src) {
                for (u32 dst = 0; dst < x; ++dst) {
                    if (src != dst && a.first[src] < b.first[dst] + b.bytes && b.first[dst] < a.first[src] + a.bytes)
                        return false;
                }
            }
        }
    }
    return true;
}
} // namespace

void LowerInferredSharedLoadBarriers(IR::Program& program) {
    if (program.stage != Stage::Compute) return;
    using Type = IR::AbstractSyntaxNode::Type;
    std::vector<bool> singleton{false};
    for (const auto& node : program.syntax_list) {
        if (node.type == Type::If) {
            singleton.push_back(singleton.back() || AtMostOne(node.data.if_node.cond, program));
        } else if (node.type == Type::EndIf) {
            singleton.pop_back();
        } else if (node.type == Type::Block) {
            for (auto& inst : node.data.block->Instructions()) {
                if (inst.GetOpcode() != IR::Opcode::SubgroupBarrier || !inst.Flags<bool>()) continue;
                if (singleton.back()) inst.ReplaceOpcode(IR::Opcode::SubgroupSharedMemoryFence);
                else if (DisjointAcrossInvocations(program, *node.data.block, inst)) inst.Invalidate();
            }
        }
    }
}

} // namespace Shader::Optimization
