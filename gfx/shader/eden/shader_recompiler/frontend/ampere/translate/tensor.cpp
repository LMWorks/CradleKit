// SPDX-License-Identifier: GPL-3.0-or-later
// (cradlekit) Ampere's warp-cooperative matrix instructions: HMMA, LDSM, MOVM. A fragment is spread over the warp's 32
// lanes as PTX documents it (mma.m16n8k16, ldmatrix, movmatrix): lane L holds row L / 4 (and L / 4 + 8) at columns
// 2 (L % 4), + 1. HMMA.16816.F16 is Grapnel's MatrixMulAddF16 (a subgroup matrix multiply on the host's cooperative
// matrices) where the host has them; otherwise, and for the other shapes, each lane gathers what it needs with
// shuffles and computes its own part (nxnative's Ryujinx AHmma), as Grapnel's EDEN_NX2_TENSOR expansion did.
// Encodings and the per-lane forms: nxnative's Ryujinx InstEmitAmpereTensor.cs (AHmma, ALdsm, LdsmLane, AMovm; MIT),
// Mesa NAK sm70_encode.rs (OpHmma, OpLdsm, OpMovm; MIT); the subgroup barriers around LDSM: Grapnel's lowering after
// nxnative (LDSM reads rows that other lanes stored).
#include <cstdlib>
#include <cstring>

#include "shader_recompiler/frontend/ampere/translate.h"
#include "shader_recompiler/frontend/ampere/translate/visitor.h"

namespace Shader::Ampere {
namespace {

bool EnvOn(const char* name) {
    const char* v = std::getenv(name);
    return v && *v && std::strcmp(v, "0") != 0;
}

IR::F32 HalfOf(IR::IREmitter& ir, const IR::U32& packed, u32 half) {
    return IR::F32{ir.CompositeExtract(ir.UnpackHalf2x16(packed), half)};
}

IR::U32 Shuffle(IR::IREmitter& ir, const IR::U32& value, const IR::U32& lane) {
    return ir.ShuffleIndex(value, lane, ir.Imm32(31u), ir.Imm32(0u));
}

} // Anonymous namespace

void Visitor::Tensor() {
    const u32 op{x.Opcode()};
    if (op == 0x23a) {   // MOVM.16.MT88 Rd, Ra: the 8 x 8 matrix of halves the warp holds, transposed into the same layout
        if (x.Bits(78, 2) != 0) {
            Fail("MOVM mode");
        }
        const IR::U32 lane{ir.LaneId()};
        const IR::U32 r{ir.ShiftRightLogical(lane, ir.Imm32(2u))}, t{ir.BitwiseAnd(lane, ir.Imm32(3u))};
        const IR::U32 src{R(x.Ra())};
        IR::U32 h[2];
        for (u32 j = 0; j < 2; ++j) {
            // out (r, c = 2t + j) = in (c, r): held by lane 4c + r / 2, half r % 2
            const IR::U32 c{ir.IAdd(ir.ShiftLeftLogical(t, ir.Imm32(1u)), ir.Imm32(j))};
            const IR::U32 v{Shuffle(ir, src, ir.IAdd(ir.ShiftLeftLogical(c, ir.Imm32(2u)), ir.ShiftRightLogical(r, ir.Imm32(1u))))};
            h[j] = ir.BitFieldExtract(v, ir.ShiftLeftLogical(ir.BitwiseAnd(r, ir.Imm32(1u)), ir.Imm32(4u)), ir.Imm32(16u));
        }
        SetR(x.Rd(), ir.BitwiseOr(h[0], ir.ShiftLeftLogical(h[1], ir.Imm32(16u))));
        return;
    }
    if (op == 0x83b) {   // LDSM.16.M88.n / .MT88.n Rd, [Ra + UR + offset]: n (72-73: 1, 2, 4) matrices; .MT88 (78-79 = 1)
        const u32 count{1u << x.Bits(72, 2)};
        const u32 mode{x.Bits(78, 2)};
        if (count > 4 || mode > 1) {
            Fail("LDSM mode");
        }
        IR::U32 addr{x.Ra() == RZ ? ir.Imm32(0u) : R(x.Ra())};
        if (x.Bit(91) && x.Bits(32, 6) != URZ) {
            addr = ir.IAdd(addr, UR(x.Bits(32, 6)));
        }
        addr = ir.IAdd(addr, ir.Imm32(static_cast<s32>(x.SBits(40, 24))));
        static const bool barrier{!EnvOn("RX_VK_MMA_NO_LDSM_BARRIER")};
        if (barrier) {
            ir.SubgroupBarrier();
        }
        const IR::U32 lane{ir.LaneId()};
        const IR::U32 g{ir.ShiftRightLogical(lane, ir.Imm32(2u))}, t{ir.BitwiseAnd(lane, ir.Imm32(3u))};
        IR::U32 results[4];
        for (u32 m = 0; m < count; ++m) {
            if (mode == 0) {
                const IR::U32 row{Shuffle(ir, addr, ir.IAdd(g, ir.Imm32(8 * m)))};
                results[m] = IR::U32{ir.LoadShared(32, false, ir.IAdd(row, ir.ShiftLeftLogical(t, ir.Imm32(2u))))};
                continue;
            }
            IR::U32 h[2];
            for (u32 j = 0; j < 2; ++j) {
                const IR::U32 row{ir.IAdd(ir.ShiftLeftLogical(t, ir.Imm32(1u)), ir.Imm32(j))};
                const IR::U32 row_addr{Shuffle(ir, addr, ir.IAdd(row, ir.Imm32(8 * m)))};
                h[j] = IR::U32{ir.LoadShared(16, false, ir.IAdd(row_addr, ir.ShiftLeftLogical(g, ir.Imm32(1u))))};
            }
            results[m] = ir.BitwiseOr(h[0], ir.ShiftLeftLogical(h[1], ir.Imm32(16u)));
        }
        for (u32 m = 0; m < count && x.Rd() != RZ; ++m) {
            SetR(x.Rd() + m, results[m]);
        }
        if (barrier) {
            ir.SubgroupBarrier();
        }
        return;
    }
    // HMMA.16816 / .1688 Rd, Ra, Rb, Rc: D (16 x 8) = A (16 x k) * B (k x 8) + C. Size 75 / 78 (0 m16n8k8, 1 m16n8k16),
    // F32 accumulator and result (76; else packed halves), source type 82-83 (0 f16)
    const u32 size{x.Bits(75, 1) | (x.Bits(78, 1) << 1)};
    const bool f32{x.Bit(76)};
    if (size > 1 || x.Bits(82, 2) != 0) {
        Fail("HMMA size or source type");
    }
    if (size == 1 && !f32 && cooperative_matrix && env.ShaderStage() == Stage::Compute) {
        const auto r = [&](u32 base, u32 i) { return base == RZ ? ir.Imm32(0u) : R(base + i); };
        const IR::Value a{ir.CompositeConstruct(r(x.Ra(), 0), r(x.Ra(), 1), r(x.Ra(), 2), r(x.Ra(), 3))};
        const IR::Value b{ir.CompositeConstruct(r(x.Rb(), 0), r(x.Rb(), 1))};
        const IR::Value c{ir.CompositeConstruct(r(x.Rc(), 0), r(x.Rc(), 1))};
        const IR::Value d{ir.MatrixMulAddF16(a, b, c)};
        if (x.Rd() != RZ) {
            SetR(x.Rd(), IR::U32{ir.CompositeExtract(d, 0)});
            SetR(x.Rd() + 1, IR::U32{ir.CompositeExtract(d, 1)});
        }
        return;
    }
    static const bool expand{EnvOn("EDEN_NX2_TENSOR")};
    if (!expand) {
        Fail("HMMA without the host's cooperative matrices (set EDEN_NX2_TENSOR to expand it per lane)");
    }
    const u32 k{size == 1 ? 16u : 8u};
    const u32 a_regs{k / 4}, b_regs{k / 8};
    const IR::U32 lane{ir.LaneId()};
    const IR::U32 g{ir.ShiftRightLogical(lane, ir.Imm32(2u))}, t{ir.BitwiseAnd(lane, ir.Imm32(3u))};
    const auto gpr = [&](u32 base, u32 i) { return base == RZ ? ir.Imm32(0u) : R(base + i); };
    IR::F32 a[2][16], b[2][16];
    for (u32 j = 0; j < 4; ++j) {   // A rows g, g + 8 from lanes 4g + j (k = 2j, 2j + 1, + 8)
        const IR::U32 src{ir.IAdd(ir.ShiftLeftLogical(g, ir.Imm32(2u)), ir.Imm32(j))};
        for (u32 reg = 0; reg < a_regs; ++reg) {
            const IR::U32 v{Shuffle(ir, gpr(x.Ra(), reg), src)};
            const u32 row{reg & 1}, kb{(reg >> 1) * 8 + 2 * j};
            a[row][kb] = HalfOf(ir, v, 0);
            a[row][kb + 1] = HalfOf(ir, v, 1);
        }
    }
    for (u32 c = 0; c < 2; ++c) {   // B columns 2t, 2t + 1 from lanes 4 col + j
        const IR::U32 col{ir.IAdd(ir.ShiftLeftLogical(t, ir.Imm32(1u)), ir.Imm32(c))};
        for (u32 j = 0; j < 4; ++j) {
            const IR::U32 src{ir.IAdd(ir.ShiftLeftLogical(col, ir.Imm32(2u)), ir.Imm32(j))};
            for (u32 reg = 0; reg < b_regs; ++reg) {
                const IR::U32 v{Shuffle(ir, gpr(x.Rb(), reg), src)};
                const u32 kb{reg * 8 + 2 * j};
                b[c][kb] = HalfOf(ir, v, 0);
                b[c][kb + 1] = HalfOf(ir, v, 1);
            }
        }
    }
    IR::F32 acc[4];
    for (u32 i = 0; i < 4; ++i) {
        const u32 row{i >> 1}, c{i & 1};
        acc[i] = f32 ? ir.BitCast<IR::F32>(gpr(x.Rc(), i)) : HalfOf(ir, gpr(x.Rc(), row), c);
        for (u32 kk = 0; kk < k; ++kk) {
            acc[i] = IR::F32{ir.FPFma(a[row][kk], b[c][kk], acc[i])};
            if (!f32 && kk % 8 == 7) {
                // (an f16 accumulator is a half after each block of 8 products, as the tensor core's: nxnative's
                // finding, PR #1897)
                acc[i] = IR::F32{ir.FPConvert(32, IR::F16{ir.FPConvert(16, acc[i])})};
            }
        }
    }
    if (x.Rd() == RZ) {
        return;
    }
    if (f32) {
        for (u32 i = 0; i < 4; ++i) SetRF(x.Rd() + i, acc[i]);
    } else {
        for (u32 row = 0; row < 2; ++row) {
            SetR(x.Rd() + row, ir.PackHalf2x16(ir.CompositeConstruct(acc[row * 2], acc[row * 2 + 1])));
        }
    }
}

} // namespace Shader::Ampere
