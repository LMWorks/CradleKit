// SPDX-FileCopyrightText: Copyright 2023 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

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
} // namespace

void LowerSingletonLoadBarriers(IR::Program& program) {
    if (program.stage != Stage::Compute) return;
    using Type = IR::AbstractSyntaxNode::Type;
    std::vector<bool> singleton{false};
    for (const auto& node : program.syntax_list) {
        if (node.type == Type::If) {
            singleton.push_back(singleton.back() || AtMostOne(node.data.if_node.cond, program));
        } else if (node.type == Type::EndIf) {
            singleton.pop_back();
        } else if (node.type == Type::Block && singleton.back()) {
            for (auto& inst : node.data.block->Instructions()) {
                if (inst.GetOpcode() == IR::Opcode::SubgroupBarrier && inst.Flags<bool>())
                    inst.ReplaceOpcode(IR::Opcode::SubgroupSharedMemoryFence);
            }
        }
    }
}

} // namespace Shader::Optimization
