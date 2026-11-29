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

namespace {

// A lane's 16 bits (or a whole F32 operand) as a float, exactly: bfloat16 is a float's high half, a half converts exactly
IR::F32 LaneF32(IR::IREmitter& ir, const IR::U32& value, u32 lane, bool bf16) {
    const IR::U32 bits{ir.BitFieldExtract(value, ir.Imm32(16 * lane), ir.Imm32(16u))};
    if (bf16) {
        return ir.BitCast<IR::F32>(IR::U32{ir.ShiftLeftLogical(bits, ir.Imm32(16u))});
    }
    return IR::F32{ir.CompositeExtract(ir.UnpackHalf2x16(bits), 0)};
}

struct LanesF32 {
    IR::F32 lo, hi;
    IR::U32 bits_lo, bits_hi;   // the lanes' own 16 bits (zero for an F32 operand)
    bool f32{};
};

// The two lanes by the swizzle (0 H1_H0, 1 F32, 2 H0_H0, 3 H1_H1; an immediate is a pair as it is)
LanesF32 ExtractF32(IR::IREmitter& ir, const IR::U32& value, u32 swizzle, bool immediate, bool bf16) {
    if (!immediate && swizzle == 1) {
        const IR::F32 f{ir.BitCast<IR::F32>(value)};
        return {f, f, ir.Imm32(0u), ir.Imm32(0u), true};
    }
    const u32 lo{immediate || swizzle == 0 || swizzle == 2 ? 0u : 1u};
    const u32 hi{immediate || swizzle == 0 || swizzle == 3 ? 1u : 0u};
    return {LaneF32(ir, value, lo, bf16), LaneF32(ir, value, hi, bf16),
            ir.BitFieldExtract(value, ir.Imm32(16 * lo), ir.Imm32(16u)),
            ir.BitFieldExtract(value, ir.Imm32(16 * hi), ir.Imm32(16u))};
}

// A float rounded to bfloat16 (to nearest even) given err, the sign-exact residual of the exact value from it: a tie
// in the float's low half goes the way the residual says (the exact value's single rounding, no double rounding).
// NaN gives the canonical 0x7fff (recorded on an Orin: HFMA2.BF16_V2 of any NaN); subnormals are kept, as the Orin
IR::U32 RoundBf16(IR::IREmitter& ir, const IR::F32& v, const IR::F32& err) {
    const IR::U32 u{ir.BitCast<IR::U32>(v)};
    const IR::U32 high{ir.ShiftRightLogical(u, ir.Imm32(16u))}, low{ir.BitwiseAnd(u, ir.Imm32(0xffffu))};
    const IR::F32 zero{ir.Imm32(0.0f)};
    const IR::U1 err_away{ir.LogicalOr(ir.LogicalAnd(ir.FPGreaterThan(v, zero), ir.FPGreaterThan(err, zero)),
                                       ir.LogicalAnd(ir.FPLessThan(v, zero), ir.FPLessThan(err, zero)))};
    const IR::U1 err_zero{ir.FPEqual(err, zero)};
    const IR::U1 odd{ir.INotEqual(ir.BitwiseAnd(high, ir.Imm32(1u)), ir.Imm32(0u))};
    const IR::U1 tie{ir.IEqual(low, ir.Imm32(0x8000u))};
    const IR::U1 up{ir.LogicalOr(ir.IGreaterThan(low, ir.Imm32(0x8000u), false),
                                 ir.LogicalAnd(tie, ir.LogicalOr(ir.LogicalAnd(err_zero, odd), err_away)))};
    const IR::U32 r{ir.Select(up, ir.IAdd(high, ir.Imm32(1u)), high)};
    return IR::U32{ir.Select(ir.FPIsNan(v), ir.Imm32(0x7fffu), r)};
}

IR::F32 AbsNeg(IR::IREmitter& ir, const IR::F32& v, bool neg, bool abs) {
    return ir.FPAbsNeg(v, abs, neg);
}

} // Anonymous namespace

// HMNMX2 Rd, a, b, P (0x040): each lane's minimum where P (87-90) holds, else its maximum, the lane's own bits (no
// rounding); halves, or bfloat16 with .BF16_V2 (85). -0 is below +0. A NaN lane gives the other lane's value, two give
// the canonical NaN (0x7fff), and with .NAN (81) any NaN gives it. .XORSIGN (82): of the magnitudes, the result's sign
// the XOR of the two signs (PTX min.xorsign.abs). Recorded on an Orin (hmin2, hmax2, hmin2_nan, bmin2, bmax2_nan)
// .FTZ (80, halves only): a subnormal operand lane is its sign's zero before the comparison (CUDA probes on Ada; .F32
// and .BF16_V2.FTZ are illegal instructions there, refused)
void Visitor::Hmnmx2() {
    const bool bf16{x.Bit(85)}, nan_mode{x.Bit(81)}, xorsign{x.Bit(82)}, ftz{x.Bit(80)};
    if (x.Bit(78) || (ftz && bf16)) {
        Fail("HMNMX2 .F32 / .BF16_V2.FTZ");
    }
    const Srcs s{AluSrcs(false, false, false)};
    const bool b_in_32{SecondInB()};
    const Src slot32{b_in_32 ? s.b : s.c};
    const bool imm32{slot32.kind == SrcKind::Imm};
    const IR::U32 va{Get(s.a)}, vb{Get(slot32)};
    const IR::U1 p{PredAt(87, 90)};
    const u32 sw_a{x.Bits(74, 2)}, sw_b{imm32 ? 0u : x.Bits(60, 2)};
    if ((sw_a == 1) || (!imm32 && sw_b == 1)) {
        Fail("HMNMX2 of an F32 operand");
    }
    const LanesF32 la{ExtractF32(ir, va, sw_a, false, bf16)}, lb{ExtractF32(ir, vb, sw_b, imm32, bf16)};
    const auto lane = [&](IR::U32 ba, IR::U32 bb, bool neg_a, bool abs_a, bool neg_b, bool abs_b) {
        // the modifiers on the bits: abs clears the sign, neg flips it
        const auto mods = [&](IR::U32 b, bool neg, bool abs) {
            if (abs) b = ir.BitwiseAnd(b, ir.Imm32(0x7fffu));
            if (neg) b = ir.BitwiseXor(b, ir.Imm32(0x8000u));
            return b;
        };
        if (ftz) {
            const auto flush = [&](const IR::U32& v) {
                return IR::U32{ir.Select(ir.IEqual(ir.BitwiseAnd(v, ir.Imm32(0x7c00u)), ir.Imm32(0u)),
                                         ir.BitwiseAnd(v, ir.Imm32(0x8000u)), v)};
            };
            ba = flush(ba);
            bb = flush(bb);
        }
        ba = mods(ba, neg_a, abs_a);
        bb = mods(bb, neg_b, abs_b);
        const IR::U32 sign{ir.BitwiseAnd(ir.BitwiseXor(ba, bb), ir.Imm32(0x8000u))};
        if (xorsign) {
            ba = ir.BitwiseAnd(ba, ir.Imm32(0x7fffu));
            bb = ir.BitwiseAnd(bb, ir.Imm32(0x7fffu));
        }
        // NaN: all exponent bits and a significand (bfloat16's 8 + 7 bits, a half's 5 + 10)
        const u32 exp_mask{bf16 ? 0x7f80u : 0x7c00u};
        const auto is_nan = [&](const IR::U32& v) {
            return ir.IGreaterThan(ir.BitwiseAnd(v, ir.Imm32(0x7fffu)), ir.Imm32(exp_mask), false);
        };
        const IR::U1 a_nan{is_nan(ba)}, b_nan{is_nan(bb)};
        // the order on the bits, sign and magnitude made one unsigned key (-0 below +0): no float comparison, which
        // a host flushing subnormals would make equal (bfloat16's are a float's)
        const auto key = [&](const IR::U32& v) {
            return IR::U32{ir.Select(ir.INotEqual(ir.BitwiseAnd(v, ir.Imm32(0x8000u)), ir.Imm32(0u)),
                                     ir.ISub(ir.Imm32(0xffffu), v), ir.BitwiseOr(v, ir.Imm32(0x8000u)))};
        };
        const IR::U1 a_less{ir.ILessThan(key(ba), key(bb), false)};
        IR::U32 r{ir.Select(p, ir.Select(a_less, ba, bb), ir.Select(a_less, bb, ba))};
        const IR::U32 canonical{ir.Imm32(0x7fffu)};
        if (nan_mode) {
            r = IR::U32{ir.Select(ir.LogicalOr(a_nan, b_nan), canonical, r)};
        } else {
            r = IR::U32{ir.Select(a_nan, ir.Select(b_nan, canonical, bb), ir.Select(b_nan, ba, r))};
        }
        if (xorsign) {
            r = ir.BitwiseOr(ir.BitwiseAnd(r, ir.Imm32(0x7fffu)), sign);
        }
        return r;
    };
    const bool neg_b{!imm32 && x.Bit(63)}, abs_b{!imm32 && x.Bit(62)};
    const IR::U32 lo{lane(la.bits_lo, lb.bits_lo, x.Bit(72), x.Bit(73), neg_b, abs_b)};
    const IR::U32 hi{lane(la.bits_hi, lb.bits_hi, x.Bit(72), x.Bit(73), neg_b, abs_b)};
    SetR(x.Rd(), ir.BitwiseOr(lo, ir.ShiftLeftLogical(hi, ir.Imm32(16u))));
}

// HFMA2 .BF16_V2 (85): bfloat16 lanes, each result the exact value rounded once to bfloat16 (the
// product of two bfloat16s is exact in a float; the sum's error by TwoSum decides the ties). .RELU 79, .SAT 77
void Visitor::Bf16Arith() {
    const u32 family{x.Opcode() & 0x1ff};
    // (.F32 (78): CUDA probes on Ada gave results no lane model fits; .FTZ (80) is an illegal instruction there)
    if (x.Bit(78) || x.Bit(80)) {
        Fail("BF16 pair .F32 / .FTZ");
    }
    const Srcs s{AluSrcs(false, false, false)};
    const bool b_in_32{SecondInB()};
    const Src slot32{b_in_32 ? s.b : s.c};
    const Src slot64{b_in_32 ? s.c : s.b};
    const bool imm32{slot32.kind == SrcKind::Imm};
    LanesF32 la{ExtractF32(ir, Get(s.a), x.Bits(74, 2), false, true)};
    LanesF32 l32{ExtractF32(ir, Get(slot32), x.Bits(60, 2), imm32, true)};
    LanesF32 l64{ExtractF32(ir, Get(slot64), x.Bits(81, 2), false, true)};
    const auto mods = [&](LanesF32& l, bool neg, bool abs) {
        l.lo = AbsNeg(ir, l.lo, neg, abs);
        l.hi = AbsNeg(ir, l.hi, neg, abs);
    };
    mods(la, x.Bit(72), x.Bit(73));
    if (!imm32) {
        mods(l32, x.Bit(63), x.Bit(62));
    }
    mods(l64, x.Bit(84), x.Bit(83));
    const bool fma{family == 0x031 || family == 0x035};
    LanesF32 b{fma ? (b_in_32 ? l32 : l64) : l32};
    const LanesF32& c{b_in_32 ? l64 : l32};
    if (x.Bit(86)) {   // .H0_NH1: the high lane reads B's low half, the low lane B's high half negated (as the halves';
                       // CUDA probes on Ada, HFMA2.BF16_V2 patched)
        const IR::F32 lo{ir.FPNeg(b.hi)};
        b.hi = b.lo;
        b.lo = lo;
    }
    const IR::FpControl exact{.no_contraction = true};
    const auto lane = [&](const IR::F32& fa, const IR::F32& fb, const IR::F32& fc) {
        IR::F32 v, err;
        if (family == 0x030) {   // a + b
            v = IR::F32{ir.FPAdd(fa, fb, exact)};
            const IR::F32 bb{ir.FPAdd(v, ir.FPNeg(fa), exact)};
            err = IR::F32{ir.FPAdd(ir.FPAdd(fa, ir.FPNeg(ir.FPAdd(v, ir.FPNeg(bb), exact)), exact),
                                   ir.FPAdd(fb, ir.FPNeg(bb), exact), exact)};
        } else {
            const IR::F32 p{ir.FPMul(fa, fb, exact)};
            const IR::F32 pe{ir.FPFma(fa, fb, ir.FPNeg(p), exact)};
            if (family == 0x032) {   // a * b
                v = p;
                err = pe;
            } else {                 // a * b + c
                v = IR::F32{ir.FPAdd(p, fc, exact)};
                const IR::F32 bb{ir.FPAdd(v, ir.FPNeg(p), exact)};
                const IR::F32 e{ir.FPAdd(ir.FPAdd(p, ir.FPNeg(ir.FPAdd(v, ir.FPNeg(bb), exact)), exact),
                                         ir.FPAdd(fc, ir.FPNeg(bb), exact), exact)};
                err = IR::F32{ir.FPAdd(e, pe, exact)};
            }
        }
        if (x.Bit(77)) {   // .SAT: clamped to [0, 1] (NaN to 0) before the rounding, which is then exact
            v = ir.FPSaturate(v);
            err = ir.Imm32(0.0f);
        }
        IR::U32 r{RoundBf16(ir, v, err)};
        if (x.Bit(79)) {   // .RELU: negatives and -0 to +0, NaN kept
            const IR::U1 neg{ir.LogicalAnd(ir.INotEqual(ir.BitwiseAnd(r, ir.Imm32(0x8000u)), ir.Imm32(0u)),
                                           ir.ILessThanEqual(r, ir.Imm32(0xff80u), false))};
            r = IR::U32{ir.Select(neg, ir.Imm32(0u), r)};
        }
        return r;
    };
    const IR::U32 lo{lane(la.lo, b.lo, c.lo)}, hi{lane(la.hi, b.hi, c.hi)};
    SetR(x.Rd(), ir.BitwiseOr(lo, ir.ShiftLeftLogical(hi, ir.Imm32(16u))));
}

void Visitor::HalfArith() {
    const u32 family{x.Opcode() & 0x1ff};
    if (family == 0x040) {
        return Hmnmx2();
    }
    // .BF16_V2 (85) is HFMA2's (and HMNMX2's): nvdisasm decodes no such bit for HADD2 and HMUL2 (85 nothing there),
    // and bits 84-86 are HSETP2's second predicate
    if (x.Bit(85) && (family == 0x031 || family == 0x035)) {
        return Bf16Arith();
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
