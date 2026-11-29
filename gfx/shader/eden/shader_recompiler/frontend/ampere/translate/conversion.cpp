// SPDX-License-Identifier: GPL-3.0-or-later
// (cradlekit) Ampere conversions: F2I, I2F, I2FP, F2F, F2FP, F2IP.
// Encodings: nxnative's Ryujinx InstEmitAmpereAlu.cs (AF2i, AF2i64, AI2f, AI2f64, AI2fp, AF2f, AF2fp, AF2ip; MIT) and
// Mesa NAK sm70_encode.rs (MIT); sizes as log2 bytes (F2I destination 75-76, source 84-85; I2F the other way), the
// rounding at 78-79. Semantics: Eden's Maxwell F2I / I2F / F2F (frontend/maxwell/translate/impl), with the console's
// results where Eden's IR leaves them undefined or the host cannot round as asked: an out-of-range or NaN source
// saturates (NaN to 0) instead of reaching an undefined OpConvertFToU (as Grapnel's lowering did for the unsigned
// forms), and the directed roundings of I2F.F32.(S|U)32 and F2F.F16.F32, which Vulkan's conversions cannot take, are
// the nearest result stepped to its neighbour (Ryujinx's ADirected).
#include <array>

#include "shader_recompiler/frontend/ampere/translate/visitor.h"

namespace Shader::Ampere {
namespace {

IR::FpRounding Rounding(u32 bits) {
    static constexpr std::array table{IR::FpRounding::RN, IR::FpRounding::RM, IR::FpRounding::RP, IR::FpRounding::RZ};
    return table[bits & 3];
}

// A half of a register (select 0 low, 1 high; Ampere's F16 forms read bit 60)
IR::F32 Half(IR::IREmitter& ir, const IR::U32& value, bool high) {
    return IR::F32{ir.CompositeExtract(ir.UnpackHalf2x16(value), high ? 1 : 0)};
}

// A result r rounded to nearest moved to the directed rounding rnd (1 RM, 2 RP, 3 RZ) from how it compares with the
// exact value: gt (r above it), lt (r below it), neg (the value is negative; empty: never). One step of a float's bits
// moves it to its neighbour of the same sign (Ryujinx's ADirected)
IR::U32 Directed(IR::IREmitter& ir, u32 rnd, IR::U32 r, const IR::U1& gt, const IR::U1& lt, const IR::U1* neg) {
    IR::U1 away, toward;
    bool has_away{false}, has_toward{false};
    switch (rnd) {
    case 2:   // RP: below the value, step up
        away = neg ? ir.LogicalAnd(lt, ir.LogicalNot(*neg)) : lt;
        has_away = true;
        if (neg) {
            toward = ir.LogicalAnd(lt, *neg);
            has_toward = true;
        }
        break;
    case 1:   // RM: above the value, step down
        if (neg) {
            away = ir.LogicalAnd(gt, *neg);
            has_away = true;
        }
        toward = neg ? ir.LogicalAnd(gt, ir.LogicalNot(*neg)) : gt;
        has_toward = true;
        break;
    default:   // RZ: larger in magnitude, step toward zero
        toward = neg ? ir.LogicalOr(ir.LogicalAnd(gt, ir.LogicalNot(*neg)), ir.LogicalAnd(lt, *neg)) : gt;
        has_toward = true;
        break;
    }
    if (has_away) {
        r = IR::U32{ir.Select(away, ir.IAdd(r, ir.Imm32(1u)), r)};
    }
    if (has_toward) {
        r = IR::U32{ir.Select(toward, ir.ISub(r, ir.Imm32(1u)), r)};
    }
    return r;
}

// A float rounded to an integral value and converted with saturation: NaN gives 0, the range's ends what lies beyond
IR::U32 SaturatingToInt32(IR::IREmitter& ir, const IR::F32& value, u32 bits, bool is_signed) {
    const IR::U1 nan{ir.FPIsNan(value)};
    IR::U32 result;
    if (bits == 32) {
        const f32 hi_limit{is_signed ? 0x1p31f : 0x1p32f};
        const f32 lo_limit{is_signed ? -0x1p31f : 0.0f};
        const IR::F32 clamped{ir.FPClamp(value, ir.Imm32(lo_limit), ir.Imm32(is_signed ? 0x1.fffffep30f : 0x1.fffffep31f))};
        result = IR::U32{ir.ConvertFToI(32, is_signed, clamped)};
        result = IR::U32{ir.Select(ir.FPGreaterThanEqual(value, ir.Imm32(hi_limit)),
                                   ir.Imm32(is_signed ? 0x7fffffffu : 0xffffffffu), result)};
    } else {
        const f32 max{is_signed ? static_cast<f32>((1u << (bits - 1)) - 1) : static_cast<f32>((1u << bits) - 1)};
        const f32 min{is_signed ? -static_cast<f32>(1u << (bits - 1)) : 0.0f};
        result = IR::U32{ir.ConvertFToI(32, is_signed, ir.FPClamp(value, ir.Imm32(min), ir.Imm32(max)))};
        if (is_signed) {
            result = ir.BitwiseAnd(result, ir.Imm32((1u << bits) - 1));   // (a narrow result's bits, as stored)
            result = ir.BitFieldExtract(result, ir.Imm32(0u), ir.Imm32(bits), true);
        }
    }
    return IR::U32{ir.Select(nan, ir.Imm32(0u), result)};
}

IR::F32 RoundIntegral(IR::IREmitter& ir, const IR::F32& value, u32 mode, IR::FpControl control) {
    switch (mode) {
    case 0: return IR::F32{ir.FPRoundEven(value, control)};
    case 1: return IR::F32{ir.FPFloor(value, control)};
    case 2: return IR::F32{ir.FPCeil(value, control)};
    default: return IR::F32{ir.FPTrunc(value, control)};
    }
}

// A float to bfloat16 bits (in the low half) with the rounding 0 nearest even, 1 down, 2 up, 3 toward zero; a NaN
// the quiet 0x7fff, as F2FP.BF16's
IR::U32 F32ToBf16(IR::IREmitter& ir, const IR::F32& f, u32 rnd) {
    const IR::U32 u{ir.BitCast<IR::U32>(f)};
    const IR::U1 nan{ir.IGreaterThan(ir.BitwiseAnd(u, ir.Imm32(0x7fffffffu)), ir.Imm32(0x7f800000u), false)};
    IR::U32 r;
    if (rnd == 0) {
        const IR::U32 odd{ir.BitwiseAnd(ir.ShiftRightLogical(u, ir.Imm32(16u)), ir.Imm32(1u))};
        r = ir.ShiftRightLogical(ir.IAdd(u, ir.IAdd(odd, ir.Imm32(0x7fffu))), ir.Imm32(16u));
    } else {
        // toward zero, then one step away from zero where the discarded bits are not zero and the direction is the
        // sign's (down for a negative, up for a positive); an infinity stays (its discarded bits are zero)
        const IR::U32 t{ir.ShiftRightLogical(u, ir.Imm32(16u))};
        if (rnd == 3) {
            r = t;
        } else {
            const IR::U1 inexact{ir.INotEqual(ir.BitwiseAnd(u, ir.Imm32(0xffffu)), ir.Imm32(0u))};
            const IR::U1 negative{ir.ILessThan(u, ir.Imm32(0u), true)};
            const IR::U1 away{ir.LogicalAnd(inexact, rnd == 1 ? negative : ir.LogicalNot(negative))};
            r = IR::U32{ir.Select(away, ir.IAdd(t, ir.Imm32(1u)), t)};
        }
    }
    return IR::U32{ir.Select(nan, ir.Imm32(0x7fffu), r)};
}

} // Anonymous namespace

// A float to a half with a directed rounding (1 RM, 2 RP, 3 RZ), on the bits: toward zero by truncating the
// significand (a subnormal half's at 2^-24, a finite value past the range the largest half), one step up in magnitude
// where RM / RP point away from zero and anything was cut off. Not by comparing the half read back with the float: a
// driver may remove that round trip (NVIDIA's did: F2F.F16.F32.RZ gave the nearest half in every inexact row). NaN as
// the nearest conversion gives it
IR::U32 F32ToF16Directed(IR::IREmitter& ir, const IR::F32& f, u32 rnd) {
    const IR::U32 u{ir.BitCast<IR::U32>(f)};
    const IR::U32 sign{ir.ShiftRightLogical(ir.BitwiseAnd(u, ir.Imm32(0x80000000u)), ir.Imm32(16u))};
    const IR::U32 a{ir.BitwiseAnd(u, ir.Imm32(0x7fffffffu))};
    const IR::U32 e{ir.ISub(ir.ShiftRightLogical(a, ir.Imm32(23u)), ir.Imm32(127u))};   // (signed)
    const IR::U32 m{ir.BitwiseOr(ir.BitwiseAnd(a, ir.Imm32(0x7fffffu)), ir.Imm32(0x800000u))};
    const auto lt = [&](const IR::U32& l, s32 r) { return ir.ILessThan(l, ir.Imm32(r), true); };
    // normal half: e in [-14, 15]
    const IR::U32 normal{ir.BitwiseOr(ir.ShiftLeftLogical(ir.IAdd(e, ir.Imm32(15u)), ir.Imm32(10u)),
                                      ir.BitwiseAnd(ir.ShiftRightLogical(m, ir.Imm32(13u)), ir.Imm32(0x3ffu)))};
    const IR::U32 normal_rem{ir.BitwiseAnd(m, ir.Imm32(0x1fffu))};
    // subnormal half: e in [-25, -15], the significand shifted 13 + (-14 - e)
    const IR::U32 shift{ir.UMin(ir.ISub(ir.Imm32(static_cast<u32>(-1)), e), ir.Imm32(31u))};
    const IR::U32 sub{ir.ShiftRightLogical(m, shift)};
    const IR::U32 sub_rem{ir.BitwiseAnd(m, ir.ISub(ir.ShiftLeftLogical(ir.Imm32(1u), shift), ir.Imm32(1u)))};
    const IR::U1 over{ir.LogicalNot(lt(e, 16))};
    const IR::U1 is_normal{ir.LogicalAnd(ir.LogicalNot(lt(e, -14)), ir.LogicalNot(over))};
    const IR::U1 is_sub{ir.LogicalAnd(lt(e, -14), ir.LogicalNot(lt(e, -25)))};
    IR::U32 h{ir.Select(over, ir.Imm32(0x7bffu), ir.Select(is_normal, normal, ir.Select(is_sub, sub, ir.Imm32(0u))))};
    const IR::U1 inexact{ir.LogicalOr(over, IR::U1{ir.Select(is_normal, ir.INotEqual(normal_rem, ir.Imm32(0u)),
                                                             IR::U1{ir.Select(is_sub, ir.INotEqual(sub_rem, ir.Imm32(0u)),
                                                                              ir.INotEqual(a, ir.Imm32(0u)))})})};
    const IR::U1 negative{ir.INotEqual(sign, ir.Imm32(0u))};
    if (rnd == 1 || rnd == 2) {
        const IR::U1 away{ir.LogicalAnd(inexact, rnd == 1 ? negative : ir.LogicalNot(negative))};
        h = IR::U32{ir.Select(away, ir.IAdd(h, ir.Imm32(1u)), h)};
    }
    IR::U32 r{ir.BitwiseOr(sign, h)};
    const IR::U1 inf{ir.IEqual(a, ir.Imm32(0x7f800000u))};
    r = IR::U32{ir.Select(inf, ir.BitwiseOr(sign, ir.Imm32(0x7c00u)), r)};
    const IR::U32 nearest{ir.BitwiseAnd(ir.PackHalf2x16(ir.CompositeConstruct(f, ir.Imm32(0.0f))), ir.Imm32(0xffffu))};
    return IR::U32{ir.Select(ir.IGreaterThan(a, ir.Imm32(0x7f800000u), false), nearest, r)};
}

// F2I Rd, b: destination signed (72) and size (75-76), rounding (78-79), FTZ (80), source size (84-85)
void Visitor::F2I() {
    const Src s{One(false)};
    const u32 src_size{x.Bits(84, 2)}, dst_size{x.Bits(75, 2)};
    const bool is_signed{x.Bit(72)};
    if (src_size == 3 || dst_size == 3) {
        return F2I64();
    }
    if (src_size != 1 && src_size != 2) {
        Fail("F2I source size");
    }
    IR::F32 value;
    if (src_size == 1) {
        // (an immediate's half is its low 16 bits: CUDA probes on Ada)
        value = ir.FPAbsNeg(Half(ir, Get(s), x.Form() != 4 && x.Bit(60)), s.abs, s.neg);
    } else {
        value = GetF(s);
    }
    const IR::FpControl control{
        .no_contraction = true,
        .rounding = IR::FpRounding::DontCare,
        .fmz_mode = src_size == 2 ? (x.Bit(80) ? IR::FmzMode::FTZ : IR::FmzMode::None) : IR::FmzMode::DontCare,
    };
    const IR::F32 rounded{RoundIntegral(ir, value, x.Bits(78, 2), control)};
    SetR(x.Rd(), SaturatingToInt32(ir, rounded, 8u << dst_size, is_signed));
}

// F2I to or from 64 bits: the pair Rd, Rd + 1 (or a double source pair)
void Visitor::F2I64() {
    const Src s{One(false)};
    const u32 src_size{x.Bits(84, 2)}, dst_size{x.Bits(75, 2)};
    const bool is_signed{x.Bit(72)};
    const IR::FpControl control{.no_contraction = true};
    if (src_size == 3) {   // F64 source: a register pair, a constant pair, or an immediate (the double's high word)
        IR::F64 value{GetD(s)};
        IR::F64 rounded;
        switch (x.Bits(78, 2)) {
        case 0: rounded = IR::F64{ir.FPRoundEven(value, control)}; break;
        case 1: rounded = IR::F64{ir.FPFloor(value, control)}; break;
        case 2: rounded = IR::F64{ir.FPCeil(value, control)}; break;
        default: rounded = IR::F64{ir.FPTrunc(value, control)}; break;
        }
        const IR::U1 nan{ir.FPIsNan(value)};
        if (dst_size == 3) {
            const f64 hi{is_signed ? 0x1p63 : 0x1p64};
            const IR::F64 clamped{ir.FPClamp(rounded, ir.Imm64(is_signed ? -0x1p63 : 0.0),
                                             ir.Imm64(is_signed ? 0x1.fffffffffffffp62 : 0x1.fffffffffffffp63))};
            IR::U64 r{ir.ConvertFToI(64, is_signed, clamped)};
            r = IR::U64{ir.Select(ir.FPGreaterThanEqual(value, ir.Imm64(hi)),
                                  ir.Imm64(is_signed ? u64{0x7fffffffffffffffULL} : ~u64{0}), r)};
            r = IR::U64{ir.Select(nan, ir.Imm64(is_signed ? u64{0x8000000000000000ULL} : u64{0}), r)};
            const IR::Value pair{ir.UnpackUint2x32(r)};
            SetR(x.Rd(), IR::U32{ir.CompositeExtract(pair, 0)});
            if (x.Rd() != RZ) SetR(x.Rd() + 1, IR::U32{ir.CompositeExtract(pair, 1)});
        } else {
            const u32 bits{8u << dst_size};
            const f64 max{is_signed ? static_cast<f64>((u64{1} << (bits - 1)) - 1) : static_cast<f64>((u64{1} << bits) - 1)};
            const f64 min{is_signed ? -static_cast<f64>(u64{1} << (bits - 1)) : 0.0};
            IR::U32 r{ir.ConvertFToI(32, is_signed, ir.FPClamp(rounded, ir.Imm64(min), ir.Imm64(max)))};
            SetR(x.Rd(), IR::U32{ir.Select(nan, ir.Imm32(0u), r)});
        }
        return;
    }
    if (dst_size != 3 || (src_size != 1 && src_size != 2)) {
        Fail("F2I 64-bit form");
    }
    IR::F32 value{src_size == 1 ? IR::F32{ir.FPAbsNeg(Half(ir, Get(s), x.Bit(60)), s.abs, s.neg)} : GetF(s)};
    const IR::F32 rounded{RoundIntegral(ir, value, x.Bits(78, 2), control)};
    const f32 hi{is_signed ? 0x1p63f : 0x1p64f};
    const IR::F32 clamped{ir.FPClamp(rounded, ir.Imm32(is_signed ? -0x1p63f : 0.0f),
                                     ir.Imm32(is_signed ? 0x1.fffffep62f : 0x1.fffffep63f))};
    IR::U64 r{ir.ConvertFToI(64, is_signed, clamped)};
    r = IR::U64{ir.Select(ir.FPGreaterThanEqual(value, ir.Imm32(hi)),
                          ir.Imm64(is_signed ? u64{0x7fffffffffffffffULL} : ~u64{0}), r)};
    // (NaN: the console's signed 64-bit result is the smallest value, the unsigned one 0; recorded on an Orin)
    r = IR::U64{ir.Select(ir.FPIsNan(value), ir.Imm64(is_signed ? u64{0x8000000000000000ULL} : u64{0}), r)};
    const IR::Value pair{ir.UnpackUint2x32(r)};
    SetR(x.Rd(), IR::U32{ir.CompositeExtract(pair, 0)});
    if (x.Rd() != RZ) SetR(x.Rd() + 1, IR::U32{ir.CompositeExtract(pair, 1)});
}

// I2F Rd, b: source signed (74) and size (84-85), destination size (75-76), the byte or half of a narrow source
// (60-61; an immediate has none), rounding (78-79)
void Visitor::I2F() {
    const u32 src_size{x.Bits(84, 2)}, dst_size{x.Bits(75, 2)};
    const bool is_signed{x.Bit(74)};
    if (src_size == 3) {
        return I2F64();
    }
    if (dst_size < 1) {
        Fail("I2F destination size");
    }
    const Src s{One(false, false, false)};
    IR::U32 v{Get(s)};
    const u32 select{x.Form() == 4 ? 0u : x.Bits(60, 2)};
    if (src_size < 2) {
        const u32 bits{8u << src_size};
        v = ir.BitFieldExtract(v, ir.Imm32(select * bits), ir.Imm32(bits), is_signed);
    }   // (a 32-bit source has no select: nvdisasm decodes none)
    const u32 rnd{x.Bits(78, 2)};
    if (dst_size == 3) {
        const IR::F64 d{ir.ConvertIToF(64, 32, is_signed, v)};
        const IR::Value pair{ir.UnpackDouble2x32(d)};
        SetR(x.Rd(), IR::U32{ir.CompositeExtract(pair, 0)});
        if (x.Rd() != RZ) SetR(x.Rd() + 1, IR::U32{ir.CompositeExtract(pair, 1)});
        return;
    }
    const IR::F32 f{ir.ConvertIToF(32, 32, is_signed, v)};
    IR::U32 bits{ir.BitCast<IR::U32>(f)};
    if (src_size == 2 && dst_size == 2 && rnd != 0) {
        // f is integral, exact back in 32 bits unless it rounded up to 2^31 (signed) or 2^32, where it is above v
        const IR::U1 big{ir.LogicalNot(ir.FPLessThan(f, ir.Imm32(is_signed ? 0x1p31f : 0x1p32f)))};
        const IR::U32 back{ir.ConvertFToI(32, is_signed, IR::F32{ir.Select(big, ir.Imm32(0.0f), f)})};
        const IR::U1 gt{ir.LogicalOr(big, ir.IGreaterThan(back, v, is_signed))};
        const IR::U1 lt{ir.LogicalAnd(ir.LogicalNot(big), ir.ILessThan(back, v, is_signed))};
        const IR::U1 neg{ir.ILessThan(v, ir.Imm32(0u), true)};
        bits = Directed(ir, rnd, bits, gt, lt, is_signed ? &neg : nullptr);
    }
    if (dst_size == 1) {
        SetR(x.Rd(), ir.PackHalf2x16(ir.CompositeConstruct(ir.BitCast<IR::F32>(bits), ir.Imm32(0.0f))));
        return;
    }
    SetR(x.Rd(), bits);
}

// I2F.F32 Rd, b:b+1: a 64-bit register pair, low word first; signed with 74
void Visitor::I2F64() {
    const u32 dst_size{x.Bits(75, 2)};
    const bool is_signed{x.Bit(74)};
    const Src s{One(false, false, false)};
    const IR::U64 v{ir.PackUint2x32(ir.CompositeConstruct(Get(s), GetHigh(s)))};
    const IR::FpControl control{.no_contraction = true, .rounding = Rounding(x.Bits(78, 2))};
    if (dst_size == 3) {
        const IR::F64 d{ir.ConvertIToF(64, 64, is_signed, v, control)};
        const IR::Value pair{ir.UnpackDouble2x32(d)};
        SetR(x.Rd(), IR::U32{ir.CompositeExtract(pair, 0)});
        if (x.Rd() != RZ) SetR(x.Rd() + 1, IR::U32{ir.CompositeExtract(pair, 1)});
        return;
    }
    const IR::F32 f{ir.ConvertIToF(32, 64, is_signed, v, control)};
    if (dst_size == 1) {   // (through the float, as the 32-bit sources' half results)
        SetR(x.Rd(), ir.PackHalf2x16(ir.CompositeConstruct(f, ir.Imm32(0.0f))));
        return;
    }
    if (dst_size != 2) {
        Fail("I2F destination size");
    }
    SetRF(x.Rd(), f);
}

// I2FP.F32.S32 / .U32 (signed 74)
void Visitor::I2FP() {
    const Src s{One(false, false, false)};
    const bool is_signed{x.Bit(74)};
    const IR::U32 v{Get(s)};
    const IR::F32 f{ir.ConvertIToF(32, 32, is_signed, v)};
    IR::U32 bits{ir.BitCast<IR::U32>(f)};
    if (const u32 rnd{x.Bits(78, 2)}; rnd != 0) {   // (as I2F's directed roundings)
        const IR::U1 big{ir.LogicalNot(ir.FPLessThan(f, ir.Imm32(is_signed ? 0x1p31f : 0x1p32f)))};
        const IR::U32 back{ir.ConvertFToI(32, is_signed, IR::F32{ir.Select(big, ir.Imm32(0.0f), f)})};
        const IR::U1 gt{ir.LogicalOr(big, ir.IGreaterThan(back, v, is_signed))};
        const IR::U1 lt{ir.LogicalAnd(ir.LogicalNot(big), ir.ILessThan(back, v, is_signed))};
        const IR::U1 neg{ir.ILessThan(v, ir.Imm32(0u), true)};
        bits = Directed(ir, rnd, bits, gt, lt, is_signed ? &neg : nullptr);
    }
    SetR(x.Rd(), bits);
}

// F2F: between half, single and double precision (sizes as F2I's); a half result in the low 16 bits
void Visitor::F2F() {
    const Src s{One(false)};
    const u32 src_size{x.Bits(84, 2)}, dst_size{x.Bits(75, 2)};
    if (src_size == 2 && dst_size == 0) {   // F2F.BF16.F32 (nvdisasm's name of size 0 from a float)
        return SetR(x.Rd(), F32ToBf16(ir, GetF(s), x.Bits(78, 2)));
    }
    if (src_size < 1 || dst_size < 1) {
        Fail("F2F size");
    }
    const IR::FpControl control{
        .no_contraction = true,
        .rounding = IR::FpRounding::DontCare,
        .fmz_mode = x.Bit(80) ? IR::FmzMode::FTZ : IR::FmzMode::None,
    };
    const u32 rnd{x.Bits(78, 2)};
    if (src_size == 3 || dst_size == 3) {
        if (src_size == 3) {
            IR::F64 d{ir.PackDouble2x32(ir.CompositeConstruct(Get(s), GetHigh(s)))};
            d = IR::F64{ir.FPAbsNeg(d, s.abs, s.neg)};
            if (dst_size == 3) {
                const IR::Value pair{ir.UnpackDouble2x32(d)};
                SetR(x.Rd(), IR::U32{ir.CompositeExtract(pair, 0)});
                if (x.Rd() != RZ) SetR(x.Rd() + 1, IR::U32{ir.CompositeExtract(pair, 1)});
                return;
            }
            const IR::F32 f{ir.FPConvert(32, d, IR::FpControl{.rounding = Rounding(rnd)})};
            if (dst_size == 1) {
                SetR(x.Rd(), ir.PackHalf2x16(ir.CompositeConstruct(f, ir.Imm32(0.0f))));
            } else {
                SetRF(x.Rd(), f);
            }
            return;
        }
        const IR::F32 f{src_size == 1 ? IR::F32{ir.FPAbsNeg(Half(ir, Get(s), x.Bit(60)), s.abs, s.neg)} : GetF(s)};
        const IR::Value pair{ir.UnpackDouble2x32(IR::F64{ir.FPConvert(64, f)})};
        SetR(x.Rd(), IR::U32{ir.CompositeExtract(pair, 0)});
        if (x.Rd() != RZ) SetR(x.Rd() + 1, IR::U32{ir.CompositeExtract(pair, 1)});
        return;
    }
    IR::F32 f{src_size == 1 ? Half(ir, Get(s), x.Bit(60)) : ir.BitCast<IR::F32>(Get(s))};
    f = ir.FPAbsNeg(f, s.abs, s.neg);
    if (dst_size == 2) {
        // (to F32: from a half exact; F32 to F32 the modifiers and the denormal flush)
        SetRF(x.Rd(), src_size == 2 ? IR::F32{ir.FPAdd(f, ir.Imm32(-0.0f), control)} : f);
        return;
    }
    // To F16: nearest by the pack, a directed rounding on the bits (F32ToF16Directed)
    IR::U32 h{ir.PackHalf2x16(ir.CompositeConstruct(f, ir.Imm32(0.0f)))};
    if (src_size == 2 && rnd != 0) {
        h = F32ToF16Directed(ir, f, rnd);
    }
    SetR(x.Rd(), h);
}

// F2FP.F16.F32.PACK_AB Rd, a, b: a to the high half, b to the low one, rounded to nearest (.RZ at 79-80 toward zero),
// .RELU (75) clamping negatives, .BF16 (76) bfloat16 halves, .SATFINITE (77) an infinite result the largest finite one
// of its sign (NaN kept: PTX cvt's .satfinite). .MERGE_C (78): b converted the same to the low half, the low half of c
// to the high one (Ryujinx's AF2fp). nvdisasm decodes nothing at 72-74; the stochastic rounding .RS (81) is refused
void Visitor::F2FP() {
    if (x.Bit(81)) {
        Fail("F2FP .RS");
    }
    const auto [a, b]{Second(false, true, false)};
    const bool relu{x.Bit(75)}, bf16{x.Bit(76)}, satfinite{x.Bit(77)}, toward_zero{x.Bits(79, 2) == 3};
    const auto relu_of = [&](const IR::F32& f) {
        // -0 through -inf to +0; a NaN stays for the conversion
        const IR::U32 u{ir.BitCast<IR::U32>(f)};
        const IR::U1 neg{ir.LogicalAnd(ir.IGreaterThanEqual(u, ir.Imm32(0x80000000u), false),
                                       ir.ILessThanEqual(u, ir.Imm32(0xff800000u), false))};
        return ir.BitCast<IR::F32>(IR::U32{ir.Select(neg, ir.Imm32(0u), u)});
    };
    const auto convert = [&](IR::F32 f) -> IR::U32 {
        if (relu) {
            f = relu_of(f);
        }
        IR::U32 h;
        if (bf16) {
            IR::U32 u{ir.BitCast<IR::U32>(f)};
            const IR::U1 nan{ir.IGreaterThan(ir.BitwiseAnd(u, ir.Imm32(0x7fffffffu)), ir.Imm32(0x7f800000u), false)};
            if (!toward_zero) {
                const IR::U32 odd{ir.BitwiseAnd(ir.ShiftRightLogical(u, ir.Imm32(16u)), ir.Imm32(1u))};
                u = ir.IAdd(u, ir.IAdd(odd, ir.Imm32(0x7fffu)));
            }
            h = IR::U32{ir.Select(nan, ir.Imm32(0x7fffu), ir.ShiftRightLogical(u, ir.Imm32(16u)))};
        } else {
            // (toward zero on the bits, F32ToF16Directed: not the half read back, which a driver may fold)
            h = toward_zero ? F32ToF16Directed(ir, f, 3)
                            : ir.BitwiseAnd(ir.PackHalf2x16(ir.CompositeConstruct(f, ir.Imm32(0.0f))), ir.Imm32(0xffffu));
            if (relu) {
                const IR::U32 magnitude{ir.BitwiseAnd(ir.BitCast<IR::U32>(f), ir.Imm32(0x7fffffffu))};
                h = IR::U32{ir.Select(ir.IGreaterThan(magnitude, ir.Imm32(0x7f800000u), false), ir.Imm32(0x7fffu), h)};
            }
        }
        if (satfinite) {   // (the infinity's bits less one: 0x7bff / 0x7f7f, the sign kept; a NaN 0x7fff. CUDA probes on
                           // Ada: cvt.rn.satfinite.f16x2.f32 / .bf16x2.f32, infinities, NaNs, the edges and random words)
            const IR::U1 inf{ir.IEqual(ir.BitwiseAnd(h, ir.Imm32(0x7fffu)), ir.Imm32(bf16 ? 0x7f80u : 0x7c00u))};
            h = IR::U32{ir.Select(inf, ir.ISub(h, ir.Imm32(1u)), h)};
            const IR::U1 nan{ir.IGreaterThan(ir.BitwiseAnd(ir.BitCast<IR::U32>(f), ir.Imm32(0x7fffffffu)), ir.Imm32(0x7f800000u), false)};
            h = IR::U32{ir.Select(nan, ir.Imm32(0x7fffu), h)};
        }
        return h;
    };
    if (x.Bit(78)) {
        SetR(x.Rd(), ir.BitwiseOr(ir.ShiftLeftLogical(R(x.Rc()), ir.Imm32(16u)), convert(GetF(b))));
        return;
    }
    SetR(x.Rd(), ir.BitwiseOr(ir.ShiftLeftLogical(convert(GetF(a)), ir.Imm32(16u)), convert(GetF(b))));
}

// F2IP.(U8|S8) Rd, a, b, c: a and b rounded (78-79: 0 to nearest even, 3 toward zero) and saturated to bytes (S8 76),
// a in byte 1 and b in byte 0, the low half of c above them (the high half with 72). A NaN is 0x80, 0 with .NTZ (74) or
// .RELU (75: negatives to 0, signed only). CUDA probes on Ada (cvt.rni.sat.u8.f32's F2IP patched to every form; the
// other roundings, unsigned .RELU and 77 are illegal instructions there, refused)
void Visitor::F2IP() {
    const u32 mode{x.Bits(78, 2)};
    const bool s8{x.Bit(76)}, relu{x.Bit(75)}, ntz{x.Bit(74)};
    if ((mode != 0 && mode != 3) || x.Bit(77) || (relu && !s8) || x.Bit(73)) {
        Fail("F2IP form");
    }
    const Srcs src{AluSrcs(false, false, false)};
    const auto byte = [&](const IR::F32& f) {
        const IR::F32 r{RoundIntegral(ir, f, mode, {})};
        const IR::F32 lo{ir.Imm32(s8 && !relu ? -128.0f : 0.0f)}, hi{ir.Imm32(s8 ? 127.0f : 255.0f)};
        const IR::F32 clamped{ir.FPMin(ir.FPMax(r, lo), hi)};
        const IR::U32 v{ir.BitwiseAnd(IR::U32{ir.ConvertFToS(32, clamped)}, ir.Imm32(0xffu))};
        return IR::U32{ir.Select(ir.FPIsNan(f), ir.Imm32(ntz || relu ? 0u : 0x80u), v)};
    };
    IR::U32 res{ir.BitwiseOr(ir.ShiftLeftLogical(byte(GetF(src.a)), ir.Imm32(8u)), byte(GetF(src.b)))};
    if (!src.c.IsZero()) {
        const IR::U32 c{Get(src.c)};
        res = ir.BitwiseOr(res, x.Bit(72) ? ir.BitwiseAnd(c, ir.Imm32(0xffff0000u)) : IR::U32{ir.ShiftLeftLogical(c, ir.Imm32(16u))});
    }
    SetR(x.Rd(), res);
}

// I2IP.(U8|S8|U16|S16|U2|S2|U4|S4).S32 Rd, a, b, c: a and b converted to the size (76-78) and packed, a above b; the
// 8-bit forms put the low half of c above them (the high half with 72), the 2- and 4-bit forms c shifted above them
// (73 set: nvdisasm's .24), the 16-bit forms take no c. Saturated (.SAT) unless 74; .SATRELU (75, signed only) clamps
// negatives to 0 too; without saturation the low bits. CUDA probes on Ada (cvt.pack.sat's I2IP patched to every valid
// form; unsigned .SATRELU is an illegal instruction there, refused)
void Visitor::I2IP() {
    const u32 size{x.Bits(76, 3)};
    static constexpr u32 kBits[8]{8, 8, 16, 16, 2, 2, 4, 4};
    const u32 bits{kBits[size]};
    const bool is_signed{(size & 1) != 0}, nosat{x.Bit(74)}, relu{x.Bit(75)};
    const u32 c_mode{x.Bits(72, 2)};
    if ((relu && !is_signed) || (bits == 8 && c_mode > 1) || (bits < 8 && c_mode != 2)) {
        Fail("I2IP form");
    }
    const Srcs src{AluSrcs(false, false, false)};
    const s32 lo{relu ? 0 : is_signed ? -(1 << (bits - 1)) : 0};
    const s32 hi{is_signed ? (1 << (bits - 1)) - 1 : (1 << bits) - 1};
    const auto conv = [&](IR::U32 v) {
        if (!nosat) {
            v = ir.SMax(ir.SMin(v, ir.Imm32(hi)), ir.Imm32(lo));
        }
        return IR::U32{ir.BitwiseAnd(v, ir.Imm32((1u << bits) - 1))};
    };
    IR::U32 res{ir.BitwiseOr(ir.ShiftLeftLogical(conv(Get(src.a)), ir.Imm32(bits)), conv(Get(src.b)))};
    if (bits != 16 && !src.c.IsZero()) {
        const IR::U32 c{Get(src.c)};
        res = ir.BitwiseOr(res, bits == 8 && c_mode == 1 ? ir.BitwiseAnd(c, ir.Imm32(0xffff0000u))
                                                        : IR::U32{ir.ShiftLeftLogical(c, ir.Imm32(2 * bits))});
    }
    SetR(x.Rd(), res);
}

} // namespace Shader::Ampere
