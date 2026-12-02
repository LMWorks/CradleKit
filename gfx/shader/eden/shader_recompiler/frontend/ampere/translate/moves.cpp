// SPDX-License-Identifier: GPL-3.0-or-later
// (cradlekit) Ampere moves, special registers, constant loads, predicate instructions and warp operations: UMOV, R2UR,
// CS2R, S2R / S2UR, LDC / ULDC, P2R / R2P / UR2UP, PLOP3 / UPLOP3, UP2UR, VOTE / VOTEU, SHFL, REDUX, MATCH, PIXLD, CSMTEST.
// Encodings: nxnative's Ryujinx InstEmitAmpereAlu.cs (AUMov, AR2ur, ACs2r, AS2r, AUldc, ALdc, ALdcBindless, AR2p,
// AP2r, APlop3, AUp2ur, AVote, AShfl, AGuardCull, APixelCovered) and InstEmitAmpereTensor.cs (ARedux, AMatch; MIT),
// Mesa NAK sm70_encode.rs (MIT). Semantics: Eden's Maxwell S2R (the special registers by the same numbers), LDC,
// P2R / R2P, VOTE, SHFL (its quad forms in fragment programs); Grapnel's lowering for SR_VARIABLE_RATE (132).
#include "shader_recompiler/frontend/ampere/translate/visitor.h"

namespace Shader::Ampere {
namespace {

IR::U32 SpecialRegister(IR::IREmitter& ir, u32 sr, const Visitor& v) {
    switch (sr) {
    case 0: return ir.LaneId();
    case 17: return ir.InvocationId();
    case 18: return ir.BitCast<IR::U32>(ir.YDirection());
    case 19: return IR::U32{ir.Select(ir.IsHelperInvocation(), ir.Imm32(~0u), ir.Imm32(0u))};
    case 29: return ir.InvocationInfo();
    case 30: return ir.SR_WScaleFactorXY();
    case 31: return ir.SR_WScaleFactorZ();
    case 32: {
        const IR::Value tid{ir.LocalInvocationId()};
        return ir.BitFieldInsert(ir.BitFieldInsert(IR::U32{ir.CompositeExtract(tid, 0)}, IR::U32{ir.CompositeExtract(tid, 1)},
                                                   ir.Imm32(16u), ir.Imm32(8u)),
                                 IR::U32{ir.CompositeExtract(tid, 2)}, ir.Imm32(26u), ir.Imm32(6u));
    }
    case 33: return ir.LocalInvocationIdX();
    case 34: return ir.LocalInvocationIdY();
    case 35: return ir.LocalInvocationIdZ();
    case 37: return ir.WorkgroupIdX();
    case 38: return ir.WorkgroupIdY();
    case 39: return ir.WorkgroupIdZ();
    case 56: return ir.SubgroupEqMask();
    case 57: return ir.SubgroupLtMask();
    case 58: return ir.SubgroupLeMask();
    case 59: return ir.SubgroupGtMask();
    case 60: return ir.SubgroupGeMask();
    case 132:   // SR_VARIABLE_RATE: without variable-rate shading every fragment is 1x1 (bytes 1 and 2)
        return ir.Imm32(0x00010100u);
    case 255:   // SRZ
        return ir.Imm32(0u);
    default:
        v.Fail("special register");
    }
}

} // Anonymous namespace

void Visitor::Ldc() {
    const u32 op{x.Opcode()};
    const u32 size{x.Bits(73, 3)};
    if (size > 5) {
        Fail("constant load size");
    }
    const u32 rd{x.Rd()};
    if (op == 0x582) {   // LDC Rd, cx[URa][Rb + offset]: a bindless constant buffer (Ryujinx's ALdcBindless)
        if (!x.Bit(91)) {
            Fail("0x582 without the bindless bit");
        }
        const IR::U32 addr{ir.IAdd(R(x.Rc()), ir.Imm32(static_cast<s32>(x.SBits(38, 16))))};
        const IR::U32 word{ir.BitwiseAnd(addr, ir.Imm32(~3u))};
        for (u32 k = 0; k < (size == 5 ? 2u : 1u); ++k) {
            IR::U32 value{BindlessCbuf(x.Bits(24, 6), word, static_cast<s32>(4 * k))};
            if (size < 4) {
                const IR::U32 bit{ir.ShiftLeftLogical(ir.BitwiseAnd(addr, ir.Imm32(3u)), ir.Imm32(3u))};
                value = ir.BitFieldExtract(value, bit, ir.Imm32(size < 2 ? 8u : 16u), (size & 1) != 0);
            }
            if (rd != RZ) SetR(rd + k, value);
        }
        return;
    }
    const u32 mode{x.Bits(78, 2)};
    if (x.Bit(91)) {
        Fail("LDC with a bindless bank");
    }
    const IR::U32 reg{R(x.Ra())};
    IR::U32 bank, offset;
    IR::U1 in_range{ir.Imm1(true)};
    // The address modes (CUDA probes on Ada: LDC c[0x3][R] patched, Ra's high half naming banks and offsets near 64 KiB):
    // .IL (1) Ra + offset in a flat space of the banks (bank + its bits 16-31); .IS (2) and .ISL (3) the bank plus Ra's
    // high half, Ra's low half plus the offset within it, 0 past 64 KiB
    const u32 base{BankBase(x.Bits(54, 5))};   // (a push block's place in bank 17)
    if (mode == 1) {
        const IR::U32 address{ir.IAdd(reg, ir.Imm32(static_cast<s32>(x.SBits(38, 16))))};
        bank = ir.IAdd(ir.BitFieldExtract(address, ir.Imm32(16u), ir.Imm32(16u)), ir.Imm32(Bank(x.Bits(54, 5))));
        offset = ir.BitFieldExtract(address, ir.Imm32(0u), ir.Imm32(16u));
    } else if (mode != 0) {
        bank = ir.IAdd(ir.BitFieldExtract(reg, ir.Imm32(16u), ir.Imm32(16u)), ir.Imm32(Bank(x.Bits(54, 5))));
        offset = ir.IAdd(ir.BitFieldExtract(reg, ir.Imm32(0u), ir.Imm32(16u)), ir.Imm32(static_cast<s32>(x.SBits(38, 16))));
        in_range = ir.ILessThan(offset, ir.Imm32(0x10000u), false);
        offset = ir.BitwiseAnd(offset, ir.Imm32(0xffffu));
    } else {
        bank = ir.Imm32(Bank(x.Bits(54, 5)));
        offset = x.Ra() == RZ ? ir.Imm32(x.Bits(38, 16)) : IR::U32{ir.IAdd(reg, ir.Imm32(static_cast<s32>(x.SBits(38, 16))))};
    }
    if (base) {
        offset = ir.IAdd(offset, ir.Imm32(base));
    }
    const auto ranged = [&](const IR::U32& v) {
        return mode >= 2 ? IR::U32{ir.Select(in_range, v, ir.Imm32(0u))} : v;
    };
    if (size == 5) {
        const IR::Value vector{ir.GetCbuf(bank, offset, 64, false)};
        if (rd != RZ) {
            SetR(rd, ranged(IR::U32{ir.CompositeExtract(vector, 0)}));
            SetR(rd + 1, ranged(IR::U32{ir.CompositeExtract(vector, 1)}));
        }
        return;
    }
    const size_t bits{size < 2 ? 8u : size < 4 ? 16u : 32u};
    SetR(rd, ranged(IR::U32{ir.GetCbuf(bank, offset, bits, size < 4 && (size & 1) != 0)}));
}

// ULDC URd, c[bank][offset] (0xab9) or c[bank][URa + offset] (0xabb, URa at 24-29); with bit 91 (0xab9) cx[URa][offset]
void Visitor::Uldc() {
    const u32 size{x.Bits(73, 3)};
    if (size > 5) {
        Fail("constant load size");
    }
    const u32 rd{x.Bits(16, 6)};
    if (x.Opcode() == Op::ULDC && x.Bit(91)) {
        const u32 offset{static_cast<u32>(x.SBits(38, 16))};
        for (u32 k = 0; k < (size == 5 ? 2u : 1u); ++k) {
            IR::U32 value{BindlessCbuf(x.Bits(24, 6), ir.Imm32(0u), static_cast<s32>((offset & ~3u) + 4 * k))};
            if (size < 4) {
                value = ir.BitFieldExtract(value, ir.Imm32((offset & 3) * 8), ir.Imm32(size < 2 ? 8u : 16u), (size & 1) != 0);
            }
            if (rd != URZ) SetUR(rd + k, value);
        }
        return;
    }
    const IR::U32 bank{ir.Imm32(Bank(x.Bits(54, 5)))};
    const u32 base{BankBase(x.Bits(54, 5))};   // (a push block's place in bank 17)
    const IR::U32 offset{x.Opcode() == Op::ULDC_INDEXED
                             ? IR::U32{ir.IAdd(UR(x.Bits(24, 6)), ir.Imm32(static_cast<s32>(x.SBits(38, 16) + base)))}
                             : ir.Imm32(x.Bits(38, 16) + base)};
    if (size == 5) {
        const IR::Value vector{ir.GetCbuf(bank, offset, 64, false)};
        if (rd != URZ) {
            SetUR(rd, IR::U32{ir.CompositeExtract(vector, 0)});
            SetUR(rd + 1, IR::U32{ir.CompositeExtract(vector, 1)});
        }
        return;
    }
    const size_t bits{size < 2 ? 8u : size < 4 ? 16u : 32u};
    SetUR(rd, IR::U32{ir.GetCbuf(bank, offset, bits, size < 4 && (size & 1) != 0)});
}

void Visitor::Moves() {
    const u32 op{x.Opcode()};
    switch (op) {
    case 0x882:   // UMOV URd, imm
        return SetUR(x.Bits(16, 6), ir.Imm32(x.Imm32()));
    case 0xc82:   // UMOV URd, URb
        return SetUR(x.Bits(16, 6), UR(x.Bits(32, 6)));
    case 0x3c2:   // R2UR URd, Ra (per lane: the warp's lanes hold the same value)
        return SetUR(x.Bits(16, 6), R(x.Ra()));
    case 0x805: {   // CS2R Rd, SR (72-79; 255 SRZ), .64 (80): two registers
        const u32 sr{x.Bits(72, 8)};
        for (u32 k = 0; k < (x.Bit(80) ? 2u : 1u); ++k) {
            if (x.Rd() + k >= RZ) break;
            SetR(x.Rd() + k, sr == 255 ? ir.Imm32(0u) : SpecialRegister(ir, sr + k, *this));
        }
        return;
    }
    case 0x919:   // S2R Rd, SR
        return SetR(x.Rd(), SpecialRegister(ir, x.Bits(72, 8), *this));
    case 0x9c3:   // S2UR URd, SR
        return SetUR(x.Bits(16, 6), SpecialRegister(ir, x.Bits(72, 8), *this));
    case 0xb82:
    case 0x582:
        return Ldc();
    case 0xab9:
    case 0xabb:
        return Uldc();
    case 0x804:
    case 0x204:
    case 0xa04:
    case 0xc04:
    case 0x884:
    case 0xc84: {   // R2P PR, Ra, mask / UR2UP UPR, URa, mask: P0-P6 (UP0-UP6) from bits of one byte (76-77) of Ra, where
                    // the mask (B: a register, an immediate, a constant or a uniform register) has them
        const bool u{(op & 0x1ff) == 0x084};
        const IR::U32 src{Reg(x.Bits(24, u ? 6 : 8), u)};
        const IR::U32 mask{u ? (x.Form() == 4 ? ir.Imm32(x.Imm32()) : UR(x.Bits(32, 6)))
                             : Get(One(false, false, false))};
        const u32 base{x.Bits(76, 2) * 8};
        for (u32 i = 0; i < 7; ++i) {
            const IR::U1 bit{ir.INotEqual(ir.BitFieldExtract(src, ir.Imm32(base + i), ir.Imm32(1u)), ir.Imm32(0u))};
            const IR::U1 masked{ir.INotEqual(ir.BitFieldExtract(mask, ir.Imm32(i), ir.Imm32(1u)), ir.Imm32(0u))};
            SetP(i, IR::U1{ir.Select(masked, bit, P(i, false, u))}, u);
        }
        return;
    }
    case 0x803:
    case 0x203:
    case 0xa03:
    case 0xc03: {   // P2R Rd, PR, Ra, mask: Ra with the predicates where the mask (B) has them, in one byte (76-77)
        const IR::U32 mask{ir.BitwiseAnd(Get(One(false, false, false)), ir.Imm32(0x7fu))};
        IR::U32 preds{ir.Imm32(0u)};
        for (u32 i = 0; i < 7; ++i) {
            preds = ir.BitwiseOr(preds, IR::U32{ir.Select(P(i, false), ir.Imm32(1u << i), ir.Imm32(0u))});
        }
        const IR::U32 shift{ir.Imm32(x.Bits(76, 2) * 8)};
        const IR::U32 field{ir.ShiftLeftLogical(mask, shift)};
        const IR::U32 kept{ir.BitwiseAnd(R(x.Ra()), ir.BitwiseNot(field))};
        return SetR(x.Rd(), ir.BitwiseOr(kept, ir.BitwiseAnd(ir.ShiftLeftLogical(preds, shift), field)));
    }
    case 0x81c:
    case 0x89c: {   // PLOP3 Pd0, Pd1, a (87-90), b (77-80), c (68-71; uniform with bit 67), lut0 (64-66 | 72-76 << 3), lut1 (16-23)
        const bool u{op == 0x89c};
        const IR::U1 a{PredAt(87, 90, u)}, b{PredAt(77, 80, u)}, c{PredAt(68, 71, u || x.Bit(67))};
        const u32 lut0{x.Bits(64, 3) | (x.Bits(72, 5) << 3)}, lut1{x.Bits(16, 8)};
        const IR::U1 r0{PredLut(ir, a, b, c, lut0)}, r1{PredLut(ir, a, b, c, lut1)};
        SetP(x.Bits(81, 3), r0, u);
        SetP(x.Bits(84, 3), r1, u);
        return;
    }
    case 0x883:
    case 0xc83: {   // UP2UR URd, UPR, URa, mask: URa with UP0-UP7 (UPT the last) where the mask (an immediate or a uniform
                    // register at 32) has them, in one byte (76-77), as P2R
        const IR::U32 mask{ir.BitwiseAnd(op == 0x883 ? ir.Imm32(x.Imm32()) : UR(x.Bits(32, 6)), ir.Imm32(0xffu))};
        IR::U32 preds{ir.Imm32(0u)};
        for (u32 k = 0; k < 8; ++k) {
            preds = ir.BitwiseOr(preds, IR::U32{ir.Select(P(k, false, true), ir.Imm32(1u << k), ir.Imm32(0u))});
        }
        const IR::U32 shift{ir.Imm32(x.Bits(76, 2) * 8)};
        const IR::U32 field{ir.ShiftLeftLogical(mask, shift)};
        const IR::U32 kept{ir.BitwiseAnd(UR(x.Bits(24, 6)), ir.BitwiseNot(field))};
        return SetUR(x.Bits(16, 6), ir.BitwiseOr(kept, ir.BitwiseAnd(ir.ShiftLeftLogical(preds, shift), field)));
    }
    case 0x80d: {
        // CSMTEST: a test of the console's shading state no API exposes (Kirby Air Riders' guard band cull; PRAGMATA
        // with no result): false, so every vertex writes its outputs and clipping does the rest (Ryujinx's AGuardCull,
        // Grapnel's lowering)
        SetP(x.Bits(81, 3), ir.Imm1(false));
        SetP(x.Bits(84, 3), ir.Imm1(false));
        return;
    }
    case 0x806:
    case 0x886: {   // VOTE Rd, Pd, P / VOTEU URd, UPd, P: Pd (81-83) the vote (72-73: all, any, equal) of P, Rd the ballot
        const bool to_uniform{op == 0x886};
        const IR::U1 pred{PredAt(87, 90)};
        const u32 mode{x.Bits(72, 2)};
        if (x.Bits(81, 3) != PT) {
            const IR::U1 vote{mode == 0 ? ir.VoteAll(pred) : mode == 1 ? ir.VoteAny(pred) : ir.VoteEqual(pred)};
            SetP(x.Bits(81, 3), vote, to_uniform);
        }
        const u32 rd{to_uniform ? x.Bits(16, 6) : x.Rd()};
        if (rd != Zero(to_uniform)) {
            SetReg(rd, ir.SubgroupBallot(pred), to_uniform);
        }
        return;
    }
    case 0x389:
    case 0x589:
    case 0x989:
    case 0xf89: {   // SHFL Rd, Pd, a, lane, c: lane a register (32) or an immediate (53-57; 0x989, 0xf89); c a register (64)
                    // or an immediate (40-52; 0x589, 0xf89), clamp bits 0-4 and segment mask 8-12; mode 58-59
        const bool lane_imm{op == 0x989 || op == 0xf89};
        const bool c_imm{op == 0x589 || op == 0xf89};
        const IR::U32 value{R(x.Ra())};
        const IR::U32 lane{lane_imm ? ir.Imm32(x.Bits(53, 5)) : R(x.Rb())};
        const u32 c_value{x.Bits(40, 13)};
        const IR::U32 c{c_imm ? ir.Imm32(c_value) : R(x.Rc())};
        const u32 mode{x.Bits(58, 2)};
        constexpr u32 QUAD_MASK = (28u << 8) | 3u;
        if (lane_imm && c_imm && c_value == QUAD_MASK && env.ShaderStage() == Stage::Fragment) {
            const u32 index{x.Bits(53, 5)};
            if (mode == 0 && index <= 3) {
                SetR(x.Rd(), ir.QuadBroadcast(value, ir.Imm32(index)));
                SetP(x.Bits(81, 3), ir.Imm1(true));
                return;
            }
            if (mode == 3 && index >= 1 && index <= 3) {
                SetR(x.Rd(), ir.QuadSwap(value, ir.Imm32(index - 1)));
                SetP(x.Bits(81, 3), ir.Imm1(true));
                return;
            }
        }
        const IR::U32 clamp{ir.BitFieldExtract(c, ir.Imm32(0u), ir.Imm32(5u))};
        const IR::U32 seg_mask{ir.BitFieldExtract(c, ir.Imm32(8u), ir.Imm32(5u))};
        IR::U32 result;
        switch (mode) {
        case 0: result = ir.ShuffleIndex(value, lane, clamp, seg_mask); break;
        case 1: result = ir.ShuffleUp(value, lane, clamp, seg_mask); break;
        case 2: result = ir.ShuffleDown(value, lane, clamp, seg_mask); break;
        default: result = ir.ShuffleButterfly(value, lane, clamp, seg_mask); break;
        }
        SetP(x.Bits(81, 3), ir.GetInBoundsFromOp(result));
        SetR(x.Rd(), result);
        return;
    }
    case 0x3c4: {   // REDUX URd, Ra: Ra of the warp's active lanes reduced; 78-80: and, or, xor, sum, min, max; 73 signed
        const u32 operation{x.Bits(78, 3)};
        const bool is_signed{x.Bit(73)};
        if (operation > 5) {
            Fail("REDUX operation");
        }
        const IR::U32 src{R(x.Ra())};
        const IR::U32 active{ir.SubgroupBallot(ir.Imm1(true))};
        const IR::U32 zero{ir.Imm32(0u)}, clamp{ir.Imm32(31u)};
        const u32 identity{operation == 0 ? ~0u : operation == 4 ? (is_signed ? 0x7fffffffu : ~0u)
                          : operation == 5 ? (is_signed ? 0x80000000u : 0u) : 0u};
        IR::U32 acc{ir.Imm32(identity)};
        for (u32 lane = 0; lane < 32; ++lane) {
            const IR::U32 v{ir.ShuffleIndex(src, ir.Imm32(lane), clamp, zero)};
            IR::U32 r;
            switch (operation) {
            case 0: r = ir.BitwiseAnd(acc, v); break;
            case 1: r = ir.BitwiseOr(acc, v); break;
            case 2: r = ir.BitwiseXor(acc, v); break;
            case 3: r = ir.IAdd(acc, v); break;
            case 4: r = ir.IMin(acc, v, is_signed); break;
            default: r = ir.IMax(acc, v, is_signed); break;
            }
            const IR::U1 on{ir.INotEqual(ir.BitwiseAnd(active, ir.Imm32(1u << lane)), zero)};
            acc = IR::U32{ir.Select(on, r, acc)};
        }
        return SetUR(x.Bits(16, 6), acc);
    }
    case 0x3a1: {   // MATCH.ANY / .ALL Rd, Ra (.U64 73, .ANY 79, .ALL's predicate 81-83)
        const bool u64{x.Bit(73)}, any{x.Bit(79)};
        const IR::U32 lo{R(x.Ra())};
        const IR::U32 hi{u64 ? R(x.Ra() + 1) : ir.Imm32(0u)};
        const IR::U32 active{ir.SubgroupBallot(ir.Imm1(true))};
        const IR::U32 zero{ir.Imm32(0u)}, clamp{ir.Imm32(31u)};
        IR::U32 same{zero};
        for (u32 lane = 0; lane < 32; ++lane) {
            IR::U1 eq{ir.IEqual(ir.ShuffleIndex(lo, ir.Imm32(lane), clamp, zero), lo)};
            if (u64) {
                eq = ir.LogicalAnd(eq, ir.IEqual(ir.ShuffleIndex(hi, ir.Imm32(lane), clamp, zero), hi));
            }
            same = ir.BitwiseOr(same, IR::U32{ir.Select(eq, ir.Imm32(1u << lane), zero)});
        }
        same = ir.BitwiseAnd(same, active);
        const IR::U1 all{ir.IEqual(same, active)};
        SetR(x.Rd(), any ? same : IR::U32{ir.Select(all, active, zero)});
        if (!any) {
            SetP(x.Bits(81, 3), all);
        }
        return;
    }
    case 0x925: {   // PIXLD Rd: the mode at 78-80 (nvdisasm: 1 COVMASK, 2 CENTROID_OFFSET, 3 MY_INDEX, 4 INNER_COVERAGE).
                    // COVMASK 1 for a covered pixel, 0 for a helper invocation (as Ryujinx's APixelCovered: one sample);
                    // MY_INDEX the sample index; CENTROID_OFFSET 0 (the centroid is the pixel centre where the pixel is
                    // covered whole, all a single-sample target has); INNER_COVERAGE as COVMASK (no conservative
                    // rasterisation: a covered pixel is covered whole). Mode 0 and the predicate (81-83) are refused
        const u32 form{x.Bits(78, 3)};
        if (form == 0 || form > 4 || x.Bits(81, 3) != PT || env.ShaderStage() != Stage::Fragment) {
            Fail("PIXLD form");
        }
        if (form == 3) {
            return SetR(x.Rd(), ir.SampleId());
        }
        if (form == 2) {
            return SetR(x.Rd(), ir.Imm32(0u));
        }
        return SetR(x.Rd(), IR::U32{ir.Select(ir.IsHelperInvocation(), ir.Imm32(0u), ir.Imm32(1u))});
    }
    default:
        Unsupported();
    }
}

} // namespace Shader::Ampere
