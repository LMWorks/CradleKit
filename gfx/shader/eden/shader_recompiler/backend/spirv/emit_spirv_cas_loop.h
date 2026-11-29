// SPDX-License-Identifier: GPL-3.0-or-later
// (cradlekit) Inline compare-exchange loops for the atomics SPIR-V lacks (emit_spirv_atomic.cpp, emit_spirv_image_atomic.cpp)
#pragma once

#include "shader_recompiler/backend/spirv/spirv_emit_context.h"

namespace Shader::Backend::SPIRV {

// (cradlekit) A compare-exchange loop inline, for the atomics SPIR-V has no instruction for (the wrapping INC / DEC):
// the word's new value from the old one (compute), swapped in where it still holds the old (cas: expected, new -> the
// word found); the old value is the result. The loop splits the IR block: its exit label is recorded for the phis
// (EmitContext::block_exit_labels). At most 1,024 attempts, as the context's loops
template <typename Cas, typename Compute>
Id InlineCasLoop(EmitContext& ctx, Id initial, Cas&& cas, Compute&& compute) {
    if (!Sirit::ValidId(ctx.cas_expected_var)) {
        throw LogicError("Inline compare-exchange loop without its variables");
    }
    const Id expected_var{ctx.cas_expected_var};   // (main's, declared first: EmitSPIRV)
    const Id tries_var{ctx.cas_tries_var};
    ctx.OpStore(expected_var, initial);
    ctx.OpStore(tries_var, ctx.u32_zero_value);
    const Id header{ctx.OpLabel()}, body{ctx.OpLabel()}, merge{ctx.OpLabel()};
    ctx.OpBranch(header);
    ctx.AddLabel(header);
    ctx.OpLoopMerge(merge, body, spv::LoopControlMask::MaskNone);
    ctx.OpBranch(body);
    ctx.AddLabel(body);
    const Id expected{ctx.OpLoad(ctx.U32[1], expected_var)};
    const Id found{cas(expected, compute(expected))};
    ctx.OpStore(expected_var, found);
    const Id tries{ctx.OpIAdd(ctx.U32[1], ctx.OpLoad(ctx.U32[1], tries_var), ctx.Const(1U))};
    ctx.OpStore(tries_var, tries);
    const Id done{ctx.OpLogicalOr(ctx.U1, ctx.OpIEqual(ctx.U1, found, expected),
                                  ctx.OpUGreaterThanEqual(ctx.U1, tries, ctx.Const(1024U)))};
    ctx.OpBranchConditional(done, merge, header);
    ctx.AddLabel(merge);
    ctx.block_exit_labels[ctx.current_block_label.value] = merge;
    return found;
}

// INC: 0 at or past the bound, else one more; DEC: the bound at 0 or past it, else one less (PTX atom.inc / .dec)
inline Id WrapIncrement(EmitContext& ctx, Id old, Id bound) {
    return ctx.OpSelect(ctx.U32[1], ctx.OpUGreaterThanEqual(ctx.U1, old, bound), ctx.u32_zero_value,
                        ctx.OpIAdd(ctx.U32[1], old, ctx.Const(1U)));
}
inline Id WrapDecrement(EmitContext& ctx, Id old, Id bound) {
    const Id wrap{ctx.OpLogicalOr(ctx.U1, ctx.OpIEqual(ctx.U1, old, ctx.u32_zero_value),
                                  ctx.OpUGreaterThan(ctx.U1, old, bound))};
    return ctx.OpSelect(ctx.U32[1], wrap, bound, ctx.OpISub(ctx.U32[1], old, ctx.Const(1U)));
}

} // namespace Shader::Backend::SPIRV
