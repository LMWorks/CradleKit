// SPDX-License-Identifier: GPL-3.0-or-later
// (cradlekit) Ampere double precision (DADD, DMUL, DFMA, DSETP, FRND.F64), FCHK and the CUDA driver's precise slow
// paths a CALL.ABS reaches.
// Encodings: Mesa NAK sm70_encode.rs (OpDAdd 0x029, OpDMul 0x028, OpDFma 0x02b, OpDSetP 0x02a, OpFRnd 0x113; MIT):
// the operand forms as FADD / FMUL / FFMA / FSETP's, a 64-bit operand a register pair (low word first), an immediate
// the double's high word, a constant the two words at the offset; the rounding at 78-79. FCHK and CALL.ABS as nvdisasm
// shows them in nxnative's Orin recordings (dm/gfx/tests/ampere_orin/ampere_orin.sass: fdiv_rn, frcp_rn, fsqrt_rn).
// A host without float64 (CgShaderHost.float64) refuses the double arithmetic here instead of the lossy single
// precision Eden's LowerFp64ToFp32 would give it.
#include <array>
#include <limits>
#include <vector>

#include <fmt/format.h>

#include "shader_recompiler/frontend/ampere/translate.h"
#include "shader_recompiler/frontend/ampere/translate/visitor.h"

namespace Shader::Ampere {
namespace {

IR::FpRounding Rounding(u32 bits) {
    static constexpr std::array table{IR::FpRounding::RN, IR::FpRounding::RM, IR::FpRounding::RP, IR::FpRounding::RZ};
    return table[bits & 3];
}

// As float.cpp's DirectedRound, on doubles: r the nearest result, err the sign-exact residual (value - r)
// (a double's bits through its two words: the back end has no 64-bit bitcast)
IR::U64 BitsOf(IR::IREmitter& ir, const IR::F64& d) {
    return ir.PackUint2x32(ir.UnpackDouble2x32(d));
}
IR::F64 DoubleOf(IR::IREmitter& ir, const IR::U64& u) {
    return ir.PackDouble2x32(ir.UnpackUint2x32(u));
}

IR::F64 DirectedRound64(IR::IREmitter& ir, u32 rnd, const IR::F64& r, const IR::F64& err) {
    const IR::U64 bits{BitsOf(ir, r)};
    const IR::F64 zero{ir.Imm64(0.0)};
    const IR::U1 negative{ir.FPLessThan(r, zero)};
    const IR::U1 is_zero{ir.FPEqual(r, zero)};
    const IR::U64 one{ir.Imm64(u64{1})};
    const IR::U64 up{ir.Select(is_zero, one, ir.Select(negative, ir.ISub(bits, one), ir.IAdd(bits, one)))};
    const IR::U64 down{
        ir.Select(is_zero, ir.Imm64(u64{0x8000000000000001ULL}), ir.Select(negative, ir.IAdd(bits, one), ir.ISub(bits, one)))};
    const IR::U1 below{ir.FPLessThan(err, zero)}, above{ir.FPGreaterThan(err, zero)};
    IR::U64 out{bits};
    switch (rnd) {
    case 1: out = IR::U64{ir.Select(below, down, bits)}; break;
    case 2: out = IR::U64{ir.Select(above, up, bits)}; break;
    default: {
        const IR::U1 positive{ir.FPGreaterThan(r, zero)};
        out = IR::U64{ir.Select(ir.LogicalAnd(positive, below), down, ir.Select(ir.LogicalAnd(negative, above), up, bits))};
        break;
    }
    }
    const IR::U1 finite{ir.FPLessThan(ir.FPAbs(r), ir.Imm64(std::numeric_limits<f64>::infinity()))};
    return DoubleOf(ir, IR::U64{ir.Select(finite, out, bits)});
}

IR::F64 SumError64(IR::IREmitter& ir, const IR::F64& a, const IR::F64& b, const IR::F64& s) {
    const IR::FpControl exact{.no_contraction = true};
    const IR::F64 bb{ir.FPAdd(s, ir.FPNeg(a), exact)};
    const IR::F64 ea{ir.FPAdd(a, ir.FPNeg(ir.FPAdd(s, ir.FPNeg(bb), exact)), exact)};
    const IR::F64 eb{ir.FPAdd(b, ir.FPNeg(bb), exact)};
    return ir.FPAdd(ea, eb, exact);
}

IR::F32 F32Of(IR::IREmitter& ir, const IR::U32& bits) {
    return ir.BitCast<IR::F32>(bits);
}

// One step of a float's bits toward +inf (up) or -inf
IR::F32 Step(IR::IREmitter& ir, const IR::F32& f, bool up) {
    const IR::U32 bits{ir.BitCast<IR::U32>(f)};
    const IR::U1 negative{ir.ILessThan(bits, ir.Imm32(0u), true)};
    const IR::U1 zero{ir.FPEqual(f, ir.Imm32(0.0f))};
    IR::U32 r;
    if (up) {
        r = IR::U32{ir.Select(zero, ir.Imm32(1u), ir.Select(negative, ir.ISub(bits, ir.Imm32(1u)), ir.IAdd(bits, ir.Imm32(1u))))};
    } else {
        r = IR::U32{ir.Select(zero, ir.Imm32(0x80000001u),
                              ir.Select(negative, ir.IAdd(bits, ir.Imm32(1u)), ir.ISub(bits, ir.Imm32(1u))))};
    }
    return F32Of(ir, r);
}

// The correctly rounded (to nearest even) single result whose exact value is v, given q, a result within one step of
// it, and the exact sign of (candidate - v) for a double candidate: below(m) is true when the exact value is below m.
// The midpoints between q and its neighbours are exact doubles (25 significant bits), so each comparison is exact
template <typename Below>
IR::F32 Nearest(IR::IREmitter& ir, IR::F32 q, Below below) {
    for (int pass = 0; pass < 2; ++pass) {   // (q may be one step off: two passes reach the nearest)
        const IR::F32 lo{Step(ir, q, false)}, hi{Step(ir, q, true)};
        const IR::F64 qd{ir.FPConvert(64, q)};
        const IR::F64 m_lo{ir.FPMul(ir.FPAdd(qd, ir.FPConvert(64, lo)), ir.Imm64(0.5))};
        const IR::F64 m_hi{ir.FPMul(ir.FPAdd(qd, ir.FPConvert(64, hi)), ir.Imm64(0.5))};
        const IR::U1 even{ir.IEqual(ir.BitwiseAnd(ir.BitCast<IR::U32>(q), ir.Imm32(1u)), ir.Imm32(0u))};
        // below m_lo (or on it with q odd): the lower neighbour; above m_hi (or on it, q odd): the upper one
        const auto [lt_lo, eq_lo] = below(m_lo);
        const auto [lt_hi, eq_hi] = below(m_hi);
        const IR::U1 go_down{ir.LogicalOr(lt_lo, ir.LogicalAnd(eq_lo, ir.LogicalNot(even)))};
        const IR::U1 go_up{ir.LogicalAnd(ir.LogicalNot(lt_hi), ir.LogicalOr(ir.LogicalNot(eq_hi), ir.LogicalNot(even)))};
        const IR::U1 finite{ir.FPLessThan(ir.FPAbs(q), ir.Imm32(std::numeric_limits<f32>::infinity()))};
        q = IR::F32{ir.Select(ir.LogicalAnd(finite, go_down), lo, ir.Select(ir.LogicalAnd(finite, go_up), hi, q))};
    }
    return q;
}

} // Anonymous namespace

// A NaN operand's NaN, quieted, as the result: the last NaN operand's (the Orin's DADD and DMUL: of two NaNs the second
// source's, every recorded case; DFMA's order is assumed the same, its third source last). The host's NaN result is
// otherwise of its own choosing
IR::F64 Visitor::PropagateNan(IR::F64 value, const std::vector<IR::F64>& operands) {
    for (const IR::F64& op : operands) {
        const IR::Value pair{ir.UnpackDouble2x32(op)};
        const IR::U32 hi{ir.BitwiseOr(IR::U32{ir.CompositeExtract(pair, 1)}, ir.Imm32(0x00080000u))};
        const IR::F64 quiet{ir.PackDouble2x32(ir.CompositeConstruct(IR::U32{ir.CompositeExtract(pair, 0)}, hi))};
        value = IR::F64{ir.Select(ir.FPIsNan(op), quiet, value)};
    }
    return value;
}

IR::F64 Visitor::GetD(const Src& s) {
    IR::U32 lo, hi;
    if (s.kind == SrcKind::Imm) {   // (the double's high word)
        lo = ir.Imm32(0u);
        hi = ir.Imm32(s.value);
    } else {
        lo = Get(s);
        hi = GetHigh(s);
    }
    const IR::F64 d{ir.PackDouble2x32(ir.CompositeConstruct(lo, hi))};
    return IR::F64{ir.FPAbsNeg(d, s.abs, s.neg)};
}

void Visitor::SetD(u32 reg, const IR::F64& value) {
    if (reg == RZ) {
        return;
    }
    const IR::Value pair{ir.UnpackDouble2x32(value)};
    SetR(reg, IR::U32{ir.CompositeExtract(pair, 0)});
    SetR(reg + 1, IR::U32{ir.CompositeExtract(pair, 1)});
}

void Visitor::RequireFloat64(std::string_view what) const {
    if (!host_float64) {
        Fail(fmt::format("{}: the host has no double precision (CgShaderHost.float64)", what));
    }
}

// DADD Rd, a, b; DMUL Rd, a, b; DFMA Rd, a, b, c: the rounding at 78-79 (a directed one stepped from the nearest
// result by the exact residual's sign, as FADD's)
void Visitor::DoubleArith() {
    const u32 family{x.Opcode() & 0x1ff};
    RequireFloat64(family == 0x029 ? "DADD" : family == 0x028 ? "DMUL" : "DFMA");
    const u32 rnd{x.Bits(78, 2)};
    const IR::FpControl control{.no_contraction = true, .rounding = Rounding(rnd)};
    const IR::FpControl exact{.no_contraction = true};
    IR::F64 value;
    std::vector<IR::F64> nans;   // (the operands, the one whose NaN wins last)
    if (family == 0x029) {   // (NAK's OpDAdd: the second source in the C slot, the 64-bit one in the register form)
        const u32 form{x.Form()};
        if (form != 1 && form != 2 && form != 3 && form != 7) {
            Fail("DADD form");
        }
        const Srcs s{AluSrcs(false)};
        const IR::F64 da{GetD(s.a)}, db{GetD(s.c)};
        nans = {da, db};
        value = IR::F64{ir.FPAdd(da, db, control)};
        if (rnd != 0) {
            value = DirectedRound64(ir, rnd, value, SumError64(ir, da, db, value));
        }
    } else if (family == 0x028) {
        const auto [a, b]{Second(false)};
        const IR::F64 da{GetD(a)}, db{GetD(b)};
        nans = {da, db};
        value = IR::F64{ir.FPMul(da, db, control)};
        if (rnd != 0) {
            value = DirectedRound64(ir, rnd, value, IR::F64{ir.FPFma(da, db, ir.FPNeg(value), exact)});
        }
    } else {
        const Srcs s{AluSrcs(false)};
        const IR::F64 da{GetD(s.a)}, db{GetD(s.b)}, dc{GetD(s.c)};
        nans = {da, db, dc};
        value = IR::F64{ir.FPFma(da, db, dc, control)};
        if (rnd != 0) {
            const IR::F64 p{ir.FPMul(da, db, exact)};
            const IR::F64 pe{ir.FPFma(da, db, ir.FPNeg(p), exact)};
            const IR::F64 sum{ir.FPAdd(p, dc, exact)};
            const IR::F64 err{ir.FPAdd(ir.FPAdd(ir.FPAdd(sum, ir.FPNeg(value), exact), SumError64(ir, p, dc, sum), exact), pe, exact)};
            value = DirectedRound64(ir, rnd, value, err);
        }
    }
    SetD(x.Rd(), PropagateNan(value, nans));
}

// DSETP Pd0, Pd1, a, b, P: as FSETP (comparison 76-79, combination 74-75 with P at 87-90)
void Visitor::DoubleSetPred() {
    RequireFloat64("DSETP");
    const auto [a, b]{Second(false)};
    const IR::U1 cmp{FloatCompare(ir, GetD(a), GetD(b), x.Bits(76, 4))};
    const IR::U1 p{PredAt(87, 90)};
    const u32 bop{x.Bits(74, 2)};
    SetPredPair(PredCombine(ir, cmp, p, bop), PredCombine(ir, ir.LogicalNot(cmp), p, bop), false);
}

// FRND.F64 (0x113): to an integral double (78-79 as FRND's)
void Visitor::FrndDouble() {
    if (x.Bits(84, 2) != 3 || x.Bits(75, 2) != 3) {
        Fail("FRND.F64 sizes");
    }
    RequireFloat64("FRND.F64");
    const IR::F64 value{GetD(One(false))};
    IR::F64 r;
    switch (x.Bits(78, 2)) {
    case 0: r = IR::F64{ir.FPRoundEven(value)}; break;
    case 1: r = IR::F64{ir.FPFloor(value)}; break;
    case 2: r = IR::F64{ir.FPCeil(value)}; break;
    default: r = IR::F64{ir.FPTrunc(value)}; break;
    }
    SetD(x.Rd(), r);
}

// FCHK Pd, a, b: whether the quotient a / b needs the precise slow path instead of the reciprocal and its two FFMA
// corrections, which round correctly only for normal operands whose quotient and divisor's reciprocal stay normal.
// The console's exact conditions are not documented; this asks for the slow path in each case where the fast one can
// be wrong (a subnormal, zero, infinite or NaN divisor, a dividend near the subnormals or special, a quotient or
// reciprocal near either end of the range), which costs only time: the slow path's result is exact (CallAbs)
void Visitor::Fchk() {
    const auto [sa, sb]{Second(false, true, true)};
    const IR::U32 a{ir.BitCast<IR::U32>(GetF(sa))}, b{ir.BitCast<IR::U32>(GetF(sb))};   // (Pd at 81-83)
    const auto exponent = [&](const IR::U32& v) {
        return ir.BitFieldExtract(v, ir.Imm32(23u), ir.Imm32(8u));
    };
    const IR::U32 ea{exponent(a)}, eb{exponent(b)};
    const IR::U1 a_zero{ir.IEqual(ir.BitwiseAnd(a, ir.Imm32(0x7fffffffu)), ir.Imm32(0u))};
    const IR::U1 b_bad{ir.LogicalOr(ir.IEqual(eb, ir.Imm32(0u)), ir.IGreaterThanEqual(eb, ir.Imm32(253u), false))};
    // (a dividend within 2^24 of the subnormals: the fast path's residual a - b * q would be one, which a host may
    // flush; the Orin's quotient of -8.79e-36 by -0.013 took the slow path's value)
    const IR::U1 a_bad{ir.LogicalAnd(ir.LogicalNot(a_zero),
                                     ir.LogicalOr(ir.ILessThan(ea, ir.Imm32(25u), false), ir.IEqual(ea, ir.Imm32(255u))))};
    // the quotient's biased exponent is ea - eb + 127 or one less
    const IR::U32 eq{ir.IAdd(ir.ISub(ea, eb), ir.Imm32(127u))};
    const IR::U1 q_bad{ir.LogicalAnd(ir.LogicalNot(a_zero),
                                     ir.LogicalOr(ir.ILessThan(eq, ir.Imm32(3), true), ir.IGreaterThan(eq, ir.Imm32(252), true)))};
    SetP(x.Bits(81, 3), ir.LogicalOr(b_bad, ir.LogicalOr(a_bad, q_bad)));
}

// CALL.ABS.NOINC: a call into the CUDA driver's code, which the program does not contain (its address a relocation the
// recording shows as 0): the precise single-precision slow paths of div.rn, rcp.rn and sqrt.rn, which take R4 (and R5)
// and return in R4 (the fdiv_rn, frcp_rn and fsqrt_rn recordings: the result read from R4 after the call). Which one
// is called is told by the convergence region around the call (BSSY ... BSYNC): an FCHK there is the division, a
// MUFU.RSQ the square root, a MUFU.RCP alone the reciprocal. Their results here are correctly rounded (the exact
// comparison of the midpoints around the host's result, in double precision); anything else is refused
void Visitor::CallAbs() {
    // the region: back to its BSSY, forward to its BSYNC
    u32 begin{pc}, end{pc};
    for (u32 n = 0; begin >= INST_SIZE && n < 64; ++n) {
        const u32 at{begin - INST_SIZE};
        const Instruction w{env.ReadInstruction(at), env.ReadInstruction(at + 8)};
        begin = at;
        if (w.Opcode() == Op::BSSY) {
            break;
        }
    }
    for (u32 n = 0; n < 64; ++n) {
        const u32 at{end + INST_SIZE};
        Instruction w;
        try {
            w = Instruction{env.ReadInstruction(at), env.ReadInstruction(at + 8)};
        } catch (...) {
            break;
        }
        end = at;
        if (w.Opcode() == Op::BSYNC || w.Opcode() == Op::EXIT) {
            break;
        }
    }
    bool fchk{false}, rsq{false}, rcp{false};
    for (u32 at = begin; at <= end; at += INST_SIZE) {
        const Instruction w{env.ReadInstruction(at), env.ReadInstruction(at + 8)};
        if ((w.Opcode() & 0x1ff) == 0x102 && w.Form() != 0) {
            fchk = true;
        } else if ((w.Opcode() & 0x1ff) == 0x108 && w.Form() != 0 && !w.Bit(73)) {
            rsq |= w.Bits(74, 6) == 5;
            rcp |= w.Bits(74, 6) == 4;
        }
    }
    if (!fchk && !rsq && !rcp) {
        Fail("CALL.ABS into code the program does not contain");
    }
    RequireFloat64("CALL.ABS (the precise slow path)");
    const IR::F32 a{RF(4)};
    IR::F32 q;
    if (fchk) {   // a / b
        const IR::F32 b{RF(5)};
        const IR::F64 ad{ir.FPConvert(64, a)}, bd{ir.FPConvert(64, b)};
        q = IR::F32{ir.FPConvert(32, IR::F64{ir.FPMul(ad, IR::F64{ir.FPRecip(bd)})})};
        // exact value a / b against a midpoint m: a - m * b (m * b exact: 25 + 24 bits), its sign by b's
        const IR::U1 b_negative{ir.FPLessThan(b, ir.Imm32(0.0f))};
        q = Nearest(ir, q, [&](const IR::F64& m) {
            const IR::F64 r{ir.FPFma(ir.FPNeg(m), bd, ad, IR::FpControl{.no_contraction = true})};
            const IR::U1 r_neg{ir.FPLessThan(r, ir.Imm64(0.0))}, r_pos{ir.FPGreaterThan(r, ir.Imm64(0.0))};
            return std::pair{IR::U1{ir.Select(b_negative, r_pos, r_neg)}, ir.FPEqual(r, ir.Imm64(0.0))};
        });
        // (zero, infinite and NaN operands: the host's quotient, which IEEE defines exactly)
        const IR::F32 inf{ir.Imm32(std::numeric_limits<f32>::infinity())};
        const IR::U1 special{ir.LogicalOr(ir.LogicalOr(ir.FPEqual(b, ir.Imm32(0.0f)), ir.FPEqual(ir.FPAbs(b), inf)),
                                          ir.LogicalOr(ir.LogicalOr(ir.FPIsNan(a), ir.FPIsNan(b)), ir.FPEqual(ir.FPAbs(a), inf)))};
        q = IR::F32{ir.Select(special, ir.FPMul(a, IR::F32{ir.FPRecip(b)}), q)};
    } else if (rsq) {   // sqrt(a)
        const IR::F64 ad{ir.FPConvert(64, a)};
        q = IR::F32{ir.FPConvert(32, IR::F64{ir.FPRecip(IR::F64{ir.FPRecipSqrt(ad)})})};
        q = Nearest(ir, q, [&](const IR::F64& m) {   // a against m * m (50 bits: exact)
            const IR::F64 r{ir.FPFma(ir.FPNeg(m), m, ad, IR::FpControl{.no_contraction = true})};
            return std::pair{ir.FPLessThan(r, ir.Imm64(0.0)), ir.FPEqual(r, ir.Imm64(0.0))};
        });
        const IR::U1 special{ir.LogicalOr(ir.FPLessThanEqual(a, ir.Imm32(0.0f)),
                                          ir.LogicalOr(ir.FPIsNan(a), ir.FPEqual(a, ir.Imm32(std::numeric_limits<f32>::infinity()))))};
        q = IR::F32{ir.Select(special, ir.FPSqrt(a), q)};
    } else {   // 1 / a
        const IR::F64 ad{ir.FPConvert(64, a)};
        q = IR::F32{ir.FPConvert(32, IR::F64{ir.FPRecip(ad)})};
        const IR::U1 a_negative{ir.FPLessThan(a, ir.Imm32(0.0f))};
        q = Nearest(ir, q, [&](const IR::F64& m) {
            const IR::F64 r{ir.FPFma(ir.FPNeg(m), ad, ir.Imm64(1.0), IR::FpControl{.no_contraction = true})};
            const IR::U1 r_neg{ir.FPLessThan(r, ir.Imm64(0.0))}, r_pos{ir.FPGreaterThan(r, ir.Imm64(0.0))};
            return std::pair{IR::U1{ir.Select(a_negative, r_pos, r_neg)}, ir.FPEqual(r, ir.Imm64(0.0))};
        });
        const IR::U1 special{ir.LogicalOr(ir.FPEqual(a, ir.Imm32(0.0f)),
                                          ir.LogicalOr(ir.FPIsNan(a), ir.FPEqual(ir.FPAbs(a), ir.Imm32(std::numeric_limits<f32>::infinity()))))};
        q = IR::F32{ir.Select(special, IR::F32{ir.FPRecip(a)}, q)};
    }
    SetRF(4, q);
}

} // namespace Shader::Ampere
