// SPDX-License-Identifier: GPL-3.0-or-later
// (cradlekit) The native Ampere front end: an NVN 2 program's SM86 code straight into Eden's IR, no Maxwell lowering.
//
//   Maxwell::Flow::CFG cfg{Maxwell::Flow::CFG::External{}, env, flow_blocks, exits_to_dispatcher};
//   Ampere::BuildCFG(cfg, env, flow_blocks, start);
//   IR::Program program{Ampere::TranslateProgram(inst_pool, block_pool, env, cfg, host_info)};
//
// The environment's ReadInstruction(address) gives the code's 64-bit words at byte addresses (an instruction is two),
// start is the first instruction's address. Everything after the front end (the IR passes, the SPIR-V back end) is
// Eden's, as for Maxwell programs.
#pragma once

#include "shader_recompiler/environment.h"
#include "shader_recompiler/frontend/ampere/control_flow.h"
#include "shader_recompiler/frontend/ir/basic_block.h"
#include "shader_recompiler/frontend/ir/program.h"
#include "shader_recompiler/frontend/maxwell/translate_program.h"

namespace Shader::Ampere {

// Set by the caller for the program it translates: the host has cooperative matrices (HMMA.16816.F16 in a compute
// program becomes MatrixMulAddF16)
inline thread_local bool cooperative_matrix = false;
// Set by the caller: the host has double precision (CgShaderHost.float64); without it the double arithmetic is refused
// (Eden's LowerFp64ToFp32 would give a lossy single-precision result)
inline thread_local bool host_float64 = true;
// Set by the caller: the host's GLSL Fma without NoContraction rounds once (CgShaderHost.fused_fma): a product's exact
// error in one instruction. Else Dekker's product
inline thread_local bool fused_fma = false;
// Set by the caller: directed roundings (FADD / FMUL / FFMA .RZ / .RM / .RP) left to the host's nearest rounding, as a
// faster, inexact choice (CgShaderHost.host_rounding)
inline thread_local bool host_rounding = false;
// Set by BuildCFG: where a program starts with a guarded instruction or a KILL, the word before its start is a NOP the
// structured control flow enters by (a guard's virtual block cannot be the entry); ~0 when there is none. Translate
// skips it (its bytes are the program header's)
inline thread_local u32 entry_nop_pc = ~0u;

// The instructions of [location_begin, location_end) into block (Maxwell::BlockTranslator)
void Translate(Environment& env, IR::Block* block, u32 location_begin, u32 location_end);

[[nodiscard]] inline IR::Program TranslateProgram(ObjectPool<IR::Inst>& inst_pool, ObjectPool<IR::Block>& block_pool,
                                                  Environment& env, Maxwell::Flow::CFG& cfg,
                                                  const HostTranslateInfo& host_info) {
    return Maxwell::TranslateProgram(inst_pool, block_pool, env, cfg, host_info, &Translate);
}

} // namespace Shader::Ampere
