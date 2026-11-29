// SPDX-License-Identifier: GPL-3.0-or-later
// Grapnel's game-specific IR work for The Legend of Zelda: Ocarina of Time (NVN 2), as a hook table a runtime installs
// (cg_shader_hooks_grapnel): nothing here runs unless it does.
//   - PsychoV35 in place of the game's ACES fit in its scene mapping programs (Grapnel's HDR "Tone mapper" row;
//     eden/shader_recompiler/ir_opt/scene_tonemap_pass.h, psychov35.h after RenoDX, MIT).
//   - The meshlet cull of the task programs a list names, made true (Grapnel's RX_VK_MESH_NOCULL, Longshot issue 817:
//     a task program's grid walk ran past RDNA 2's 10 s and reset the GPU).
// From Grapnel's gpu/vk/vk_shader.cpp @ 44047b8 (translate_into, mesh_nocull, reads_c3_2320_bit4).
#include <cstdio>
#include <cstring>
#include <string>

#include "cg_shader_int.h"
#include "shader_recompiler/frontend/ir/program.h"
#include "shader_recompiler/ir_opt/passes.h"
#include "shader_recompiler/ir_opt/scene_tonemap_pass.h"

namespace {

struct GrapnelHooks {
    bool scene_tonemap = false;
    std::string mesh_nocull;   // FNV key prefixes, comma-separated
};
GrapnelHooks grapnel;

bool listed(const std::string& list, uint64_t key) {
    if (list.empty() || list == "0") return false;
    char hex[24];
    snprintf(hex, sizeof hex, "%016llx", static_cast<unsigned long long>(key));
    for (size_t at = 0; at < list.size();) {
        const size_t e = list.find(',', at);
        const std::string k = list.substr(at, e == std::string::npos ? std::string::npos : e - at);
        if (!k.empty() && !strncmp(hex, k.c_str(), k.size())) return true;
        at = e == std::string::npos ? list.size() : e + 1;
    }
    return false;
}

// BitwiseAnd32 of #4 and GetCbufU32 #3, #2320, through Identity: the game's own "draw everything" bit
bool reads_c3_2320_bit4(const Shader::IR::Value& v) {
    using namespace Shader::IR;
    const Value r = v.Resolve();
    if (r.IsImmediate()) return false;
    const Inst* and_ = r.InstRecursive();
    if (and_->GetOpcode() != Opcode::BitwiseAnd32) return false;
    bool four = false, cbuf = false;
    for (size_t i = 0; i < 2; i++) {
        const Value a = and_->Arg(i).Resolve();
        if (a.IsImmediate()) {
            four = four || a.U32() == 4;
            continue;
        }
        const Inst* c = a.InstRecursive();
        if (c->GetOpcode() != Opcode::GetCbufU32) continue;
        const Value bank = c->Arg(0).Resolve(), off = c->Arg(1).Resolve();
        cbuf = cbuf || (bank.IsImmediate() && off.IsImmediate() && bank.U32() == 3 && off.U32() == 2320);
    }
    return four && cbuf;
}

// visible = (result & 1) | (c3[2320] & 4) made true: dead code elimination takes the grid walk with it
void mesh_nocull(Shader::IR::Program& program) {
    using namespace Shader::IR;
    int made = 0;
    for (Block* block : program.blocks)
        for (Inst& inst : block->Instructions()) {
            if (inst.GetOpcode() != Opcode::INotEqual) continue;
            const Value zero = inst.Arg(1).Resolve();
            if (!zero.IsImmediate() || zero.U32() != 0) continue;
            const Value orv = inst.Arg(0).Resolve();
            if (orv.IsImmediate()) continue;
            const Inst* o = orv.InstRecursive();
            if (o->GetOpcode() != Opcode::BitwiseOr32) continue;
            if (!reads_c3_2320_bit4(o->Arg(0)) && !reads_c3_2320_bit4(o->Arg(1))) continue;
            inst.ReplaceUsesWith(Value{true});
            made++;
        }
    if (made) Shader::Optimization::DeadCodeEliminationPass(program);
}

int grapnel_ir(void*, const CgShaderHookInfo* info, void* program_v, const char**) {
    auto& program = *static_cast<Shader::IR::Program*>(program_v);
    if (info->stage == CG_SHADER_TASK && listed(grapnel.mesh_nocull, info->fnv_key)) mesh_nocull(program);
    // (a scene mapping program the pass does not recognise is left as the game's: SceneToneMapPass says why)
    if (info->stage == CG_SHADER_FRAGMENT && info->scene_tone_fit && grapnel.scene_tonemap)
        (void)Shader::Optimization::SceneToneMapPass(program);
    return 1;
}

} // namespace

extern "C" const CgShaderHooks* cg_shader_hooks_grapnel(int scene_tonemap, const char* mesh_nocull) {
    static CgShaderHooks h{nullptr, grapnel_ir};
    grapnel.scene_tonemap = scene_tonemap != 0;
    grapnel.mesh_nocull = mesh_nocull ? mesh_nocull : "";
    return &h;
}
