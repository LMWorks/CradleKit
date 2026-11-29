// SPDX-License-Identifier: GPL-3.0-or-later
// (cradlekit) Ampere packed-half arithmetic: HADD2, HMUL2, HFMA2 (and HFMA2.MMA), HMNMX2, HSET2, HSETP2.
// Encodings: nxnative's Ryujinx InstEmitAmpereAlu.cs (AHalfSrcs, AHalfResult, AHadd2, AHmul2, AHfma2) and
// InstEmitAmpereTensor.cs (AHsetp2, AHset2, AHmnmx2; MIT), Mesa NAK sm70_encode.rs (MIT): A's swizzle at 74-75 (neg
// 72, abs 73), the 32-bit slot's at 60-61 (neg 63, abs 62; an immediate has none), the 64-bit slot's at 81-82 (neg
// 84, abs 83); .SAT 77, .F32 result 78, .RELU 79, .FTZ 80, .BF16_V2 85, HFMA2's .H0_NH1 86. Semantics: Eden's Maxwell
// HADD2 / HMUL2 / HFMA2 / HSET2 / HSETP2 (half_floating_point_*.cpp): the lanes as halves when every source is one,
// else in single precision.
#include "shader_recompiler/frontend/ampere/translate/visitor.h"
#include "shader_recompiler/frontend/maxwell/translate/impl/half_floating_point_helper.h"

namespace Shader::Ampere {
namespace {

struct Lanes {
    IR::F16F32F64 lo, hi;
};

struct HalfSrcs {
    Lanes a, b, c;
    bool promoted;
};

} // Anonymous namespace

namespace {

Lanes Extract(IR::IREmitter& ir, const IR::U32& value, u32 swizzle, bool immediate) {
    const auto [lo, hi]{Maxwell::Extract(ir, value, immediate ? Maxwell::Swizzle::H1_H0 : static_cast<Maxwell::Swizzle>(swizzle & 3))};
    return {lo, hi};
}

void Promote(IR::IREmitter& ir, Lanes& l) {
    if (l.lo.Type() == IR::Type::F16) {
        l.lo = ir.FPConvert(32, l.lo);
        l.hi = ir.FPConvert(32, l.hi);
    }
}

// .FTZ of a half lane: below the half's smallest normal (2^-14) a zero of its sign. Done here, not by the IR's denormal
// control: hosts keep f16 subnormals whatever the shader asks (NVIDIA did on the recorded HFMA2.FTZ cases)
IR::F16F32F64 FlushHalf(IR::IREmitter& ir, const IR::F16F32F64& v) {
    const bool f16{v.Type() == IR::Type::F16};
    const auto c = [&](f32 value) -> IR::F16F32F64 {
        return f16 ? IR::F16F32F64{ir.FPConvert(16, ir.Imm32(value))} : IR::F16F32F64{ir.Imm32(value)};
    };
    const IR::U1 tiny{ir.FPLessThan(ir.FPAbs(v), c(0x1p-14f))};
    return IR::F16F32F64{ir.Select(tiny, ir.FPMul(v, c(0.0f)), v)};
}

void Flush(IR::IREmitter& ir, Lanes& l) {
    l.lo = FlushHalf(ir, l.lo);
    l.hi = FlushHalf(ir, l.hi);
}

void Mods(IR::IREmitter& ir, Lanes& l, bool neg, bool abs) {
    l.lo = ir.FPAbsNeg(l.lo, abs, neg);
    l.hi = ir.FPAbsNeg(l.hi, abs, neg);
}

} // Anonymous namespace

void Visitor::HalfArith() {
    const u32 family{x.Opcode() & 0x1ff};
    if (x.Bit(85) && family != 0x034 && family != 0x033) {   // (bits 84-86 are HSETP2's second predicate)
        Fail("BF16 half pair");
    }
    const Srcs s{AluSrcs(false, false, false)};
    const bool b_in_32{SecondInB()};
    const Src slot32{b_in_32 ? s.b : s.c};
    const Src slot64{b_in_32 ? s.c : s.b};
    const bool imm32{slot32.kind == SrcKind::Imm};
    Lanes la{Extract(ir, Get(s.a), x.Bits(74, 2), false)};
    Lanes l32{Extract(ir, Get(slot32), x.Bits(60, 2), imm32)};
    Lanes l64{Extract(ir, Get(slot64), x.Bits(81, 2), false)};
    const bool fma{family == 0x031 || family == 0x035};
    // The operands as halves when all are, else in single precision
    const bool all_half{la.lo.Type() == IR::Type::F16 && l32.lo.Type() == IR::Type::F16 &&
                        (!fma || l64.lo.Type() == IR::Type::F16)};
    if (!all_half) {
        Promote(ir, la);
        Promote(ir, l32);
        Promote(ir, l64);
    }
    Mods(ir, la, x.Bit(72), x.Bit(73));
    if (!imm32) {
        Mods(ir, l32, x.Bit(63), x.Bit(62));
    }
    Mods(ir, l64, x.Bit(84), x.Bit(83));
    if (x.Bit(80)) {
        Flush(ir, la);
        Flush(ir, l32);
        Flush(ir, l64);
    }
    // B and C by the form (the 32-bit slot is B in forms 1, 4, 5, 6, C in 2, 3, 7); a two-source operation's second
    // source is the 32-bit slot in every form (Ryujinx's AHalfSecond)
    Lanes b{fma ? (b_in_32 ? l32 : l64) : l32}, c{b_in_32 ? l64 : l32};
    const IR::FpControl control{
        .no_contraction = true,
        .rounding = IR::FpRounding::DontCare,
        .fmz_mode = x.Bit(80) ? IR::FmzMode::FTZ : IR::FmzMode::None,
    };
    const IR::FpControl compare_control{.fmz_mode = control.fmz_mode};
    switch (family) {
    case 0x034:   // HSETP2 Pd0, Pd1, a, b, P: the comparison at 76-79, the combination at 69-70, .H_AND 71
    case 0x033: { // HSET2 Rd: each half 1.0 (.BF, 71) or all ones where it holds
        const IR::U1 p{PredAt(87, 90)};
        const u32 op{x.Bits(76, 4)}, bop{x.Bits(69, 2)};
        IR::U1 lo{FloatCompare(ir, la.lo, b.lo, op, compare_control)};
        IR::U1 hi{FloatCompare(ir, la.hi, b.hi, op, compare_control)};
        if (family == 0x033) {
            const u32 one{x.Bit(71) ? 0x3c00u : 0xffffu};
            const IR::U32 rlo{ir.Select(PredCombine(ir, lo, p, bop), ir.Imm32(one), ir.Imm32(0u))};
            const IR::U32 rhi{ir.Select(PredCombine(ir, hi, p, bop), ir.Imm32(one << 16), ir.Imm32(0u))};
            SetR(x.Rd(), ir.BitwiseOr(rlo, rhi));
            return;
        }
        lo = PredCombine(ir, lo, p, bop);
        hi = PredCombine(ir, hi, p, bop);
        if (x.Bit(71)) {
            const IR::U1 both{ir.LogicalAnd(lo, hi)};
            SetPredPair(both, ir.LogicalNot(both), false);
        } else {
            SetPredPair(lo, hi, false);
        }
        return;
    }
    case 0x040: {   // HMNMX2 Rd, a, b, P: each half's minimum where P holds, else its maximum
        if (x.Bit(78) || x.Bit(81) || x.Bit(82)) {
            Fail("HMNMX2 .F32 / .NAN / .XORSIGN");
        }
        Promote(ir, la);
        Promote(ir, b);
        const IR::U1 p{PredAt(87, 90)};
        const auto lane = [&](const IR::F16F32F64& l, const IR::F16F32F64& r) {
            const IR::F32 lf{l}, rf{r};
            return IR::F32{ir.Select(p, ir.FPMin(lf, rf, control), ir.FPMax(lf, rf, control))};
        };
        SetR(x.Rd(), ir.PackHalf2x16(ir.CompositeConstruct(lane(la.lo, b.lo), lane(la.hi, b.hi))));
        return;
    }
    default:
        break;
    }
    IR::F16F32F64 lo, hi;
    switch (family) {
    case 0x030:
        lo = ir.FPAdd(la.lo, b.lo, control);
        hi = ir.FPAdd(la.hi, b.hi, control);
        break;
    case 0x032:
        lo = ir.FPMul(la.lo, b.lo, control);
        hi = ir.FPMul(la.hi, b.hi, control);
        break;
    case 0x031:
    case 0x035:
        if (x.Bit(86)) {   // .H0_NH1: the high lane reads B's low half, the low lane B's high half negated
            b = Lanes{ir.FPNeg(b.hi), b.lo};
        }
        lo = ir.FPFma(la.lo, b.lo, c.lo, control);
        hi = ir.FPFma(la.hi, b.hi, c.hi, control);
        break;
    default:
        Unsupported();
    }
    if (x.Bit(79) && (family == 0x031 || family == 0x032 || family == 0x035)) {
        // .RELU: negatives and -0 to +0, NaN kept
        const auto relu = [&](const IR::F16F32F64& v) -> IR::F16F32F64 {
            const IR::F16F32F64 zero{v.Type() == IR::Type::F16 ? IR::F16F32F64{ir.FPConvert(16, ir.Imm32(0.0f))}
                                                                : IR::F16F32F64{ir.Imm32(0.0f)}};
            return IR::F16F32F64{ir.Select(ir.FPLessThanEqual(v, zero, {}, true), zero, v)};
        };
        lo = relu(lo);
        hi = relu(hi);
    }
    if (x.Bit(77)) {
        lo = ir.FPSaturate(lo);
        hi = ir.FPSaturate(hi);
    }
    if (x.Bit(78)) {   // .F32: the low lane as one float
        SetR(x.Rd(), ir.BitCast<IR::U32, IR::F32>(lo.Type() == IR::Type::F16 ? IR::F32{ir.FPConvert(32, lo)} : IR::F32{lo}));
        return;
    }
    if (lo.Type() != IR::Type::F16) {
        lo = ir.FPConvert(16, lo);
        hi = ir.FPConvert(16, hi);
    }
    if (x.Bit(80)) {   // (a subnormal result lane flushed after the rounding to half)
        lo = FlushHalf(ir, lo);
        hi = FlushHalf(ir, hi);
    }
    SetR(x.Rd(), ir.PackFloat2x16(ir.CompositeConstruct(lo, hi)));
}

} // namespace Shader::Ampere
