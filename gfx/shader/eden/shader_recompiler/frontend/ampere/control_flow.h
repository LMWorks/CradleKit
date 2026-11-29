// SPDX-License-Identifier: GPL-3.0-or-later
// (cradlekit) The control flow of a native Ampere program as Eden's Flow::CFG, which the structured control flow pass
// (frontend/maxwell/structured_control_flow.cpp) takes as it takes Maxwell's.
#pragma once

#include "shader_recompiler/environment.h"
#include "shader_recompiler/frontend/maxwell/control_flow.h"
#include "shader_recompiler/object_pool.h"

namespace Shader::Ampere {

// Fills cfg (made with Flow::CFG::External) from the code at start (a byte offset as Environment::ReadInstruction
// takes it). Blocks end at BRA, BRX / BRXU, EXIT, KILL, CALL and RET; a guarded instruction is a block of its own
// behind a virtual block that tests its guard, as Eden's Maxwell analysis does. Convergence barriers (BSSY, BSYNC,
// BREAK), WARPSYNC and the like only order the warp's threads and are no control flow per thread (nxnative's
// Ryujinx, DecoderAmpere.cs). A CALL whose target never returns (no RET reachable: the compiler's jump into a
// shared EXIT tail) is a branch.
void BuildCFG(Maxwell::Flow::CFG& cfg, Environment& env, ObjectPool<Maxwell::Flow::Block>& block_pool, u32 start);

} // namespace Shader::Ampere
