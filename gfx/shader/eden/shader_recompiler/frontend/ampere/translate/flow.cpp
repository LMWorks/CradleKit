// SPDX-License-Identifier: GPL-3.0-or-later
// (cradlekit) Ampere's flow instructions in the translation: the analysis (control_flow.cpp) made the blocks; BRX /
// BRXU set the indirect branch variable the blocks' targets test: the next instruction's address + Ra (a uniform
// register for BRXU, 24-29) + the offset (34-81), as nxnative's Ryujinx ABrx computes the target (MIT).
#include "shader_recompiler/frontend/ampere/translate/visitor.h"
#include "shader_recompiler/program_header.h"

namespace Shader::Ampere {

void Visitor::Flow() {
    const u32 op{x.Opcode()};
    if (op == Op::EXIT && env.ShaderStage() == Stage::Fragment) {
        // A fragment program's outputs are its registers when it exits: the colour targets' enabled components from
        // R0 on, then the sample mask and the depth, as the program header maps them (Eden's Maxwell EXIT)
        const ProgramHeader sph{env.SPH()};
        u32 reg{0};
        for (u32 target = 0; target < 8; ++target) {
            if (!sph.ps.HasOutputComponents(target)) {
                continue;
            }
            const std::array<bool, 4> mask{sph.ps.EnabledOutputComponents(target)};
            for (u32 component = 0; component < 4; ++component, ++reg) {
                if (mask[component]) {
                    ir.SetFragColor(target, component, RF(reg));
                }
            }
        }
        if (sph.ps.omap.sample_mask != 0) {
            ir.SetSampleMask(R(reg));
        }
        if (sph.ps.omap.depth != 0) {
            ir.SetFragDepth(RF(reg + 1));
        }
        return;
    }
    if (op != Op::BRX && op != Op::BRXU) {
        return;
    }
    const IR::U32 reg{op == Op::BRXU ? UR(x.Bits(24, 6)) : R(x.Ra())};
    const s64 next{static_cast<s64>(pc) + INST_SIZE + x.BranchOffset()};
    ir.SetIndirectBranchVariable(ir.IAdd(reg, ir.Imm32(static_cast<u32>(next))));
}

} // namespace Shader::Ampere
