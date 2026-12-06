// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include "shader_recompiler/environment.h"
#include "shader_recompiler/frontend/ir/program.h"
#include "shader_recompiler/object_pool.h"

namespace Shader {
struct HostTranslateInfo;
}

namespace Shader::Optimization {

void CollectShaderInfoPass(Environment& env, IR::Program& program);
void ConditionalBarrierPass(IR::Program& program);
void LowerInferredSharedLoadBarriers(IR::Program& program);
void ConstantPropagationPass(Environment& env, IR::Program& program);
void DeadCodeEliminationPass(IR::Program& program);
void GeometryCompactionPass(IR::Program& program, const HostTranslateInfo& host_info);
void GlobalMemoryToStorageBufferPass(Environment& env, IR::Program& program,
                                     const HostTranslateInfo& host_info);
void IdentityRemovalPass(IR::Program& program);
void LowerFp64ToFp32(IR::Program& program);
void LowerFp16ToFp32(IR::Program& program);
void LowerInt64ToInt32(IR::Program& program);
void RescalingPass(IR::Program& program);
void SsaRewritePass(IR::Program& program);
void PositionPass(Environment& env, IR::Program& program);
void BlitConstantsPass(Environment& env, IR::Program& program);
void TexturePass(Environment& env, IR::Program& program, const HostTranslateInfo& host_info);
void LayerPass(IR::Program& program, const HostTranslateInfo& host_info);
void VendorWorkaroundPass(IR::Program& program);
void VerificationPass(const IR::Program& program);
bool HasBrokenPattern(const IR::Program& program);

// (cradlekit) Geometry stages as a compute program and a vertex stage (geometry_emulation_pass.cpp). The mode and the
// input topology's vertices are set for the translation by its caller; the result is the compute program's layout
enum class GeometryEmulation : u32 { None, StoreVertex, Compute, Draw };
struct GeometryEmulationResult {
    u32 input_vertices;    // vertices a primitive lists in B1
    u32 region_vertices;   // vertices of B2 a primitive's invocation owns
    u32 list;              // vertices a drawn primitive has (1, 2, 3)
};
constexpr u32 GS_EMULATION_WORKGROUP = 32;
extern thread_local GeometryEmulation g_gs_emulation_mode;
extern thread_local u32 g_gs_emulation_input_vertices;
extern thread_local GeometryEmulationResult g_gs_emulation_result;
GeometryEmulationResult GeometryEmulationLayout(const IR::Program& program, u32 input_vertices);
void GeometryEmulationPass(IR::Program& program);
void GeometryEmulationFinish(IR::Program& program);
IR::Program GeometryEmulationDraw(ObjectPool<IR::Inst>& inst_pool, ObjectPool<IR::Block>& block_pool,
                                  const IR::Program& geometry);

// (cradlekit) a vertex stage's generic attributes from storage buffers (vertex_pulling_pass.cpp), when set by the
// translation's caller
extern thread_local bool g_vertex_pulling;
void VertexPullingPass(IR::Program& program);

// Dual Vertex
void VertexATransformPass(IR::Program& program);
void VertexBTransformPass(IR::Program& program);
void JoinTextureInfo(Info& base, Info& source);
void JoinStorageInfo(Info& base, Info& source);

} // namespace Shader::Optimization
