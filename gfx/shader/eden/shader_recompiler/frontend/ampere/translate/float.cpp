// SPDX-License-Identifier: GPL-3.0-or-later
// (cradlekit) Ampere single-precision arithmetic, comparisons and special functions.
// Encodings: nxnative's Ryujinx InstEmitAmpereAlu.cs (AFadd, AFmul, AFfma, AFmnmx, AFset, AFsetp, AFsel, AMufu,
// AFrnd, AFswzadd; MIT), Mesa NAK sm70_encode.rs (MIT), Grapnel's lowering (lower_to_maxwell.h: the FSWZADD lane
// codes, MUFU's turns, FMNMX.NAN). Semantics: Eden's Maxwell FADD / FMUL / FFMA / FMNMX / FSET / FSETP / MUFU /
// FRND / FSWZADD (frontend/maxwell/translate/impl), whose rounding and denormal controls the IR carries.
#include <array>
#include <initializer_list>
#include <limits>

#include "shader_recompiler/frontend/ampere/translate.h"
#include "shader_recompiler/frontend/ampere/translate/visitor.h"
#include "shader_recompiler/frontend/maxwell/translate/impl/common_funcs.h"

namespace Shader::Ampere {
namespace {

// Rounding at 78-79: RN, RM, RP, RZ
IR::FpRounding Rounding(u32 bits) {
    static constexpr std::array table{IR::FpRounding::RN, IR::FpRounding::RM, IR::FpRounding::RP, IR::FpRounding::RZ};
    return table[bits & 3];
}

// A directed rounding (bits 78-79: 1 RM, 2 RP, 3 RZ) of r, the round-to-nearest result, from err, the exact value's
// residual (value - r), whose sign is exact (the error-free transformations: TwoSum, the fused product error): Vulkan's
// arithmetic rounds to nearest only, so r is stepped to its neighbour where the rounding asks for the other side. On
// the bits: a step toward zero is the magnitude less one, away from zero one more (a zero steps to the smallest
// subnormal of its sign), toward zero exactly where err's sign is not r's. An infinite r of finite operands is an
// overflow: the exact value lies below the infinity's magnitude, where RZ and the rounding toward the other infinity
// give the largest float, as the Orin's FMUL.RZ did. Other infinities and NaN stay
IR::F32 DirectedRound(IR::IREmitter& ir, u32 rnd, const IR::F32& r, const IR::F32& err, const IR::U1& operands_finite) {
    const IR::U32 rb{ir.BitCast<IR::U32>(r)};
    const IR::U1 finite{ir.INotEqual(ir.BitwiseAnd(rb, ir.Imm32(0x7f800000u)), ir.Imm32(0x7f800000u))};
    const IR::U1 overflow{ir.LogicalAnd(ir.IEqual(ir.BitwiseAnd(rb, ir.Imm32(0x7fffffffu)), ir.Imm32(0x7f800000u)),
                                        operands_finite)};
    // (an overflow's residual: of the other sign, not zero)
    const IR::U32 eb{ir.Select(overflow, ir.BitwiseXor(rb, ir.Imm32(0x80000001u)), ir.BitCast<IR::U32>(err))};
    const IR::U1 inexact{ir.INotEqual(ir.BitwiseAnd(eb, ir.Imm32(0x7fffffffu)), ir.Imm32(0u))};
    const IR::U1 opposite{ir.ILessThan(ir.BitwiseXor(rb, eb), ir.Imm32(0u), true)};
    IR::U1 step;
    switch (rnd) {
    case 1: step = ir.ILessThan(eb, ir.Imm32(0u), true); break;                        // RM: the value is below r
    case 2: step = ir.LogicalNot(ir.ILessThan(eb, ir.Imm32(0u), true)); break;         // RP: above
    default: step = opposite; break;                                                   // RZ: nearer zero
    }
    step = ir.LogicalAnd(ir.LogicalAnd(step, inexact), ir.LogicalOr(finite, overflow));
    const IR::U32 moved{ir.Select(opposite, ir.ISub(rb, ir.Imm32(1u)), ir.IAdd(rb, ir.Imm32(1u)))};
    return ir.BitCast<IR::F32>(IR::U32{ir.Select(step, moved, rb)});
}

IR::U1 Finite(IR::IREmitter& ir, std::initializer_list<IR::F32> values) {
    IR::U1 all{ir.Imm1(true)};
    for (const IR::F32& v : values) {
        all = ir.LogicalAnd(all, ir.FPLessThan(ir.FPAbs(v), ir.Imm32(std::numeric_limits<f32>::infinity())));
    }
    return all;
}

// The exact error a * b - p of the rounded product p. Where the host's Fma is fused (CgShaderHost.fused_fma), one Fma
// without NoContraction: NVIDIA's compiler computes a NoContraction-decorated Fma as a multiply and an add, which made
// fma(a, b, -p) zero (the recorded FMUL.RZ / .RM / .RP gave the nearest result in every row where it was not exact),
// and fuses the undecorated one (every row exact, as on lavapipe). Elsewhere Dekker's product (Veltkamp's split, every
// term exact for a and b below 2^100, farther out the fma). A product below 2^-100 is made 2^128 times larger first (each
// operand scaled by 2^64, p by 2^128, exactly), so that the error stays above the subnormals a host flushes: .scaled is
// the error times that scale, whose sign is the error's even where .error, the error itself, is too small for a float
struct ProductErr {
    IR::F32 error, scaled;
};
ProductErr ProductError(IR::IREmitter& ir, const IR::F32& a, const IR::F32& b, const IR::F32& p) {
    const IR::FpControl exact{.no_contraction = true};
    // (both operands times 2^64, p by 2^128: neither overflows, as a nonzero product below 2^-100 of finite floats has
    // both below 2^-100 * 2^149; a zero operand makes the product exact, and is not scaled: FLT_MAX * 0 would be
    // inf * 0. The smallest product of normal floats, 2^-252, becomes 2^-124: its error stays normal)
    const IR::F32 zero{ir.Imm32(0.0f)};
    const IR::U1 small{ir.LogicalAnd(ir.FPLessThan(ir.FPAbs(p), ir.Imm32(0x1p-100f)),
                                     ir.LogicalAnd(ir.FPNotEqual(a, zero), ir.FPNotEqual(b, zero)))};
    const IR::F32 k{ir.Select(small, ir.Imm32(0x1p64f), ir.Imm32(1.0f))};
    const IR::F32 sa{ir.FPMul(a, k, exact)}, sb{ir.FPMul(b, k, exact)};
    const IR::F32 sp{ir.FPMul(ir.FPMul(p, k, exact), k, exact)};
    IR::F32 scaled;
    if (fused_fma) {
        scaled = IR::F32{ir.FPFma(sa, sb, ir.FPNeg(sp), IR::FpControl{.no_contraction = false})};
    } else {
        const auto split = [&](const IR::F32& v) {
            const IR::F32 c{ir.FPMul(v, ir.Imm32(4097.0f), exact)};
            const IR::F32 hi{ir.FPAdd(c, ir.FPNeg(ir.FPAdd(c, ir.FPNeg(v), exact)), exact)};
            return std::pair{hi, IR::F32{ir.FPAdd(v, ir.FPNeg(hi), exact)}};
        };
        const auto [ah, al] = split(sa);
        const auto [bh, bl] = split(sb);
        IR::F32 err{ir.FPAdd(ir.FPMul(ah, bh, exact), ir.FPNeg(sp), exact)};
        err = IR::F32{ir.FPAdd(err, ir.FPMul(ah, bl, exact), exact)};
        err = IR::F32{ir.FPAdd(err, ir.FPMul(al, bh, exact), exact)};
        err = IR::F32{ir.FPAdd(err, ir.FPMul(al, bl, exact), exact)};
        const IR::U1 large{ir.LogicalOr(ir.FPGreaterThanEqual(ir.FPAbs(a), ir.Imm32(0x1p100f)),
                                        ir.FPGreaterThanEqual(ir.FPAbs(b), ir.Imm32(0x1p100f)))};
        scaled = IR::F32{ir.Select(large, ir.FPFma(a, b, ir.FPNeg(p), exact), err)};
    }
    const IR::F32 unscale{ir.Select(small, ir.Imm32(0x1p-64f), ir.Imm32(1.0f))};
    return {IR::F32{ir.FPMul(ir.FPMul(scaled, unscale, exact), unscale, exact)}, scaled};
}

// The exact error of a + b = s (TwoSum)
IR::F32 SumError(IR::IREmitter& ir, const IR::F32& a, const IR::F32& b, const IR::F32& s) {
    const IR::FpControl exact{.no_contraction = true};
    const IR::F32 bb{ir.FPAdd(s, ir.FPNeg(a), exact)};
    const IR::F32 ea{ir.FPAdd(a, ir.FPNeg(ir.FPAdd(s, ir.FPNeg(bb), exact)), exact)};
    const IR::F32 eb{ir.FPAdd(b, ir.FPNeg(bb), exact)};
    return ir.FPAdd(ea, eb, exact);
}

// .FTZ of an operation the IR's denormal control does not reach (min / max, comparisons on hosts without
// DenormFlushToZero): a subnormal reads as a zero of its sign
IR::F32 Flush(IR::IREmitter& ir, const IR::F32& v) {
    return Maxwell::FlushF32(ir, v);
}

} // Anonymous namespace

void Visitor::FloatAdd() {
    const auto [a, b]{Second(false)};
    const IR::FpControl control{
        .no_contraction = true,
        .rounding = Rounding(x.Bits(78, 2)),
        .fmz_mode = x.Bit(80) ? IR::FmzMode::FTZ : IR::FmzMode::None,
    };
    const IR::F32 fa{GetF(a)}, fb{GetF(b)};
    IR::F32 value{ir.FPAdd(fa, fb, control)};
    if (const u32 rnd{x.Bits(78, 2)}; rnd != 0 && !host_rounding) {
        value = DirectedRound(ir, rnd, value, SumError(ir, fa, fb, value), Finite(ir, {fa, fb}));
    }
    if (x.Bit(77)) {
        value = ir.FPSaturate(value);
    }
    SetRF(x.Rd(), value);
}

void Visitor::FloatMul() {
    const auto [a, b]{Second(false)};
    IR::F32 op_a{GetF(a)};
    const IR::F32 op_b{GetF(b)};
    // Bits 84-86: the product times 2^(v - 4) (4: no scale)
    const u32 scale{x.Bits(84, 3)};
    if (scale == 0) {
        Fail("FMUL scale 0");
    }
    if (scale != 4) {
        op_a = ir.FPMul(op_a, ir.Imm32(scale > 4 ? static_cast<f32>(1u << (scale - 4)) : 1.0f / static_cast<f32>(1u << (4 - scale))));
    }
    const bool fmz{x.Bit(76)}, sat{x.Bit(77)};
    const IR::FpControl control{
        .no_contraction = true,
        .rounding = Rounding(x.Bits(78, 2)),
        .fmz_mode = fmz || x.Bit(80) ? IR::FmzMode::FTZ : IR::FmzMode::None,
    };
    IR::F32 value{ir.FPMul(op_a, op_b, control)};
    if (const u32 rnd{x.Bits(78, 2)}; rnd != 0 && !host_rounding) {
        value = DirectedRound(ir, rnd, value, ProductError(ir, op_a, op_b, value).scaled, Finite(ir, {op_a, op_b}));
    }
    if (fmz && !sat) {   // (.FMZ: anything times zero is zero, NaN and infinity too; SAT does it by itself)
        const IR::F32 zero{ir.Imm32(0.0f)};
        value = IR::F32{ir.Select(ir.LogicalOr(ir.FPEqual(op_a, zero), ir.FPEqual(op_b, zero)), zero, value)};
    }
    if (sat) {
        value = ir.FPSaturate(value);
    }
    SetRF(x.Rd(), value);
}

void Visitor::FloatFma() {
    const Srcs s{AluSrcs(false)};
    const IR::F32 op_a{GetF(s.a)}, op_b{GetF(s.b)};
    // RZ as the addend adds nothing, not +0: the product's -0 stays (the Orin's div.rn fast path, FFMA R0, R4, R7, RZ,
    // gave -0 for 0 / -1); -0 is the addend that does that in IEEE arithmetic
    const IR::F32 op_c{s.c.kind == SrcKind::Reg && s.c.value == RZ ? ir.Imm32(-0.0f) : GetF(s.c)};
    const bool fmz{x.Bit(76)}, sat{x.Bit(77)};
    const IR::FpControl control{
        .no_contraction = true,
        .rounding = Rounding(x.Bits(78, 2)),
        .fmz_mode = fmz || x.Bit(80) ? IR::FmzMode::FTZ : IR::FmzMode::None,
    };
    IR::F32 value{ir.FPFma(op_a, op_b, op_c, control)};
    if (const u32 rnd{x.Bits(78, 2)}; rnd != 0 && !host_rounding) {
        // (the residual: the product's exact error, plus that of the rounded product and c's sum, plus its distance
        // from the result; exact in sign wherever the result is not exact)
        const IR::FpControl exact{.no_contraction = true};
        const IR::F32 p{ir.FPMul(op_a, op_b, exact)};
        const ProductErr pe{ProductError(ir, op_a, op_b, p)};
        const IR::F32 s{ir.FPAdd(p, op_c, exact)};
        IR::F32 err{ir.FPAdd(ir.FPAdd(ir.FPAdd(s, ir.FPNeg(value), exact), SumError(ir, p, op_c, s), exact), pe.error, exact)};
        // (where the product's error is too small for a float unscaled and the rest is zero, its scaled sign)
        const IR::F32 zero{ir.Imm32(0.0f)};
        const IR::U1 lost{ir.LogicalAnd(ir.FPEqual(pe.error, zero), ir.FPEqual(err, zero))};
        err = IR::F32{ir.Select(lost, pe.scaled, err)};
        value = DirectedRound(ir, rnd, value, err, Finite(ir, {op_a, op_b, op_c}));
    }
    if (fmz && !sat) {
        const IR::F32 zero{ir.Imm32(0.0f)};
        value = IR::F32{ir.Select(ir.LogicalOr(ir.FPEqual(op_a, zero), ir.FPEqual(op_b, zero)), op_c, value)};
    }
    if (sat) {
        value = ir.FPSaturate(value);
    }
    SetRF(x.Rd(), value);
}

void Visitor::FloatMinMax() {
    const auto [a, b]{Second(false)};
    IR::F32 op_a{GetF(a)}, op_b{GetF(b)};
    if (x.Bit(80)) {
        op_a = Flush(ir, op_a);
        op_b = Flush(ir, op_b);
    }
    const IR::FpControl control{
        .no_contraction = false,
        .rounding = IR::FpRounding::DontCare,
        .fmz_mode = x.Bit(80) ? IR::FmzMode::FTZ : IR::FmzMode::None,
    };
    // The predicate (87-90) picks the minimum where it holds
    IR::F32 value{ir.Select(PredAt(87, 90), ir.FPMin(op_a, op_b, control), ir.FPMax(op_a, op_b, control))};
    if (x.Bit(81)) {   // .NAN: an unordered pair gives the canonical NaN
        value = IR::F32{ir.Select(ir.FPUnordered(op_a, op_b), ir.BitCast<IR::F32>(ir.Imm32(0x7fffffffu)), value)};
    }
    SetRF(x.Rd(), value);
}

// FSET Rd, a, b (1.0 where (a cmp b) bop P holds, else 0) and FSETP Pd0, Pd1, a, b, P: the comparison at 76-79,
// .FTZ at 80, the combination at 74-75 with P at 87-90
void Visitor::FloatSet(bool to_predicate) {
    const bool uniform_b{x.Form() == 6 || x.Form() == 7};
    static_cast<void>(uniform_b);
    const auto [a, b]{Second(false)};
    IR::F32 op_a{GetF(a)}, op_b{GetF(b)};
    if (x.Bit(80)) {
        if (!a.IsZero()) {
            op_a = Flush(ir, op_a);
        }
        if (!b.IsZero()) {
            op_b = Flush(ir, op_b);
        }
    }
    const IR::FpControl control{
        .no_contraction = false,
        .rounding = IR::FpRounding::DontCare,
        .fmz_mode = x.Bit(80) ? IR::FmzMode::FTZ : IR::FmzMode::None,
    };
    const IR::U1 cmp{FloatCompare(ir, op_a, op_b, x.Bits(76, 4), control)};
    const IR::U1 p{PredAt(87, 90)};
    const u32 bop{x.Bits(74, 2)};
    if (to_predicate) {
        const IR::U1 r0{PredCombine(ir, cmp, p, bop)};
        const IR::U1 r1{PredCombine(ir, ir.LogicalNot(cmp), p, bop)};
        SetPredPair(r0, r1, false);
        return;
    }
    const IR::U1 r{PredCombine(ir, cmp, p, bop)};
    SetR(x.Rd(), IR::U32{ir.Select(r, ir.Imm32(0x3f800000u), ir.Imm32(0u))});
}

void Visitor::FloatSelect() {
    const auto [a, b]{Second(false)};
    SetRF(x.Rd(), IR::F32{ir.Select(PredAt(87, 90), GetF(a), GetF(b))});
}

void Visitor::Mufu() {
    const u32 operation{x.Bits(74, 4)};   // (78-79: nvdisasm decodes nothing there)
    const Src s{One(false)};
    IR::F32 value;
    if (x.Bit(73)) {   // .F16: one half of the source (bits 60-61, odd: the high one); the result in the low half
        // (an immediate's half is its low 16 bits: CUDA probes on Ada, MUFU.RCP.F16 of four immediates)
        const IR::Value halves{ir.UnpackHalf2x16(Get(s))};
        const bool high{x.Form() != 4 && (x.Bits(60, 2) & 1) != 0};
        value = ir.FPAbsNeg(IR::F32{ir.CompositeExtract(halves, high ? 1 : 0)}, s.abs, s.neg);
    } else {
        value = GetF(s);
    }
    // SIN / COS take the angle in turns (the compiler multiplies by 1 / 2pi first) and use its fraction only: t - rint(t)
    // is exact and keeps a large angle's fraction (Ryujinx's ATurnsToRadians); the IR's are in radians
    const auto radians = [&](const IR::F32& turns) {
        IR::F32 fraction{ir.FPAdd(turns, ir.FPNeg(IR::F32{ir.FPRoundEven(turns)}))};
        // (a whole number of turns: a zero of the angle's sign, as the console's SIN gives -0 for a negative one;
        // t - rint(t) is +0 either way)
        fraction = IR::F32{ir.Select(ir.FPEqual(fraction, ir.Imm32(0.0f)), ir.FPMul(turns, ir.Imm32(0.0f)), fraction)};
        return ir.FPMul(fraction, ir.Imm32(6.2831853071795864769f));
    };
    switch (operation) {
    case 0: value = ir.FPCos(radians(value)); break;
    case 1: value = ir.FPSin(radians(value)); break;
    case 2: value = ir.FPExp2(value); break;
    case 3: value = ir.FPLog2(value); break;
    case 4: value = IR::F32{ir.FPRecip(value)}; break;
    case 5: value = IR::F32{ir.FPRecipSqrt(value)}; break;
    case 8: value = ir.FPSqrt(value); break;
    case 9: {   // TANH: an approximation on the console (within about 2^-11 of tanh, recorded on an Orin); below 2^-12
                // tanh(x) rounds to x itself, which the console returns, subnormals and the zero's sign included, and
                // which the host's formula may not keep
        const IR::U1 tiny{ir.FPLessThan(ir.FPAbs(value), ir.Imm32(0x1p-12f))};
        value = IR::F32{ir.Select(tiny, value, ir.FPTanh(value))};
        break;
    }
    case 6:
    case 7: {   // RCP64H / RSQ64H: the high word of the double result of the double {value:0}
        if (x.Bit(73)) {
            Fail("MUFU.F16 RCP64H / RSQ64H");
        }
        const IR::F64 d{ir.PackDouble2x32(ir.CompositeConstruct(ir.Imm32(0u), ir.BitCast<IR::U32>(value)))};
        const IR::F64 r{operation == 6 ? IR::F64{ir.FPRecip(d)} : IR::F64{ir.FPRecipSqrt(d)}};
        SetR(x.Rd(), IR::U32{ir.CompositeExtract(ir.UnpackDouble2x32(r), 1)});
        return;
    }
    default:
        Fail("MUFU operation");
    }
    if (x.Bit(73)) {   // (the float result truncated to a half, 2^16 and above infinite: every one of the 65,536 halves'
                       // EX2.F16 and TANH.F16 on an RTX 4060 (Ada) is its MUFU.EX2 / TANH of the half as a float so
                       // rounded, and Ada's results are the Orin's on all 2,048 recorded lanes)
        const IR::U32 h{F32ToF16Directed(ir, value, 3)};
        const IR::U1 over{ir.FPGreaterThanEqual(ir.FPAbs(value), ir.Imm32(65536.0f))};
        const IR::U32 inf{ir.BitwiseOr(ir.BitwiseAnd(h, ir.Imm32(0x8000u)), ir.Imm32(0x7c00u))};
        SetR(x.Rd(), IR::U32{ir.Select(over, inf, h)});
        return;
    }
    SetRF(x.Rd(), value);
}

// FRND: to an integral value (78-79: nearest even, floor, ceiling, truncation); sizes at 75-76 (result) and 84-85
// (source), 2 for F32, 1 for F16 (the half 60-61 selects, the result in the low half)
void Visitor::Frnd() {
    const u32 size{x.Bits(84, 2)};
    if ((size != 1 && size != 2) || x.Bits(75, 2) != size) {
        Fail("FRND size");
    }
    const Src s{One(false)};
    IR::F32 value;
    if (size == 1) {
        const IR::Value halves{ir.UnpackHalf2x16(Get(s))};
        value = ir.FPAbsNeg(IR::F32{ir.CompositeExtract(halves, (x.Bits(60, 2) & 1) ? 1 : 0)}, s.abs, s.neg);
    } else {
        value = GetF(s);
    }
    const IR::FpControl control{
        .no_contraction = true,
        .rounding = IR::FpRounding::DontCare,
        .fmz_mode = x.Bit(80) ? IR::FmzMode::FTZ : IR::FmzMode::None,
    };
    switch (x.Bits(78, 2)) {
    case 0: value = IR::F32{ir.FPRoundEven(value, control)}; break;
    case 1: value = IR::F32{ir.FPFloor(value, control)}; break;
    case 2: value = IR::F32{ir.FPCeil(value, control)}; break;
    default: value = IR::F32{ir.FPTrunc(value, control)}; break;
    }
    if (size == 1) {
        SetR(x.Rd(), ir.PackHalf2x16(ir.CompositeConstruct(value, ir.Imm32(0.0f))));
        return;
    }
    SetRF(x.Rd(), value);
}

// FSWZADD Rd, a, b (64), swizzle (32-39): per quad lane 0 a + b, 1 a - b, 2 b - a, 3 b (nvdisasm's PP, PN, NP, ZP);
// Eden's FSwizzleAdd has Maxwell's codes, where 1 and 2 are the other way round (Grapnel's lowering)
void Visitor::Fswzadd() {
    const u32 swizzle{x.Bits(32, 8)};
    const u32 maxwell{((swizzle & 0x55) << 1) | ((swizzle & 0xaa) >> 1)};
    const IR::FpControl control{
        .no_contraction = false,
        .rounding = IR::FpRounding::DontCare,
        .fmz_mode = x.Bit(80) ? IR::FmzMode::FTZ : IR::FmzMode::None,
    };
    SetRF(x.Rd(), ir.FSwizzleAdd(RF(x.Ra()), RF(x.Rc()), ir.Imm32(maxwell), control));
}

} // namespace Shader::Ampere
