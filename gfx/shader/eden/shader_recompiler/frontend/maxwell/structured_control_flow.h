// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include "shader_recompiler/environment.h"
#include "shader_recompiler/frontend/ir/abstract_syntax_list.h"
#include "shader_recompiler/frontend/ir/basic_block.h"
#include "shader_recompiler/frontend/ir/value.h"
#include "shader_recompiler/frontend/maxwell/control_flow.h"
#include "shader_recompiler/object_pool.h"

namespace Shader {
struct HostTranslateInfo;
namespace Maxwell {

// (cradlekit) The translation of a block's instructions [begin, end): Maxwell's Translate when none is given, Ampere's
// (frontend/ampere/translate.h) for native Ampere programs
using BlockTranslator = void (*)(Environment& env, IR::Block* block, u32 location_begin, u32 location_end);

[[nodiscard]] IR::AbstractSyntaxList BuildASL(ObjectPool<IR::Inst>& inst_pool,
                                              ObjectPool<IR::Block>& block_pool, Environment& env,
                                              Flow::CFG& cfg, const HostTranslateInfo& host_info,
                                              BlockTranslator translate = nullptr);

} // namespace Maxwell
} // namespace Shader
