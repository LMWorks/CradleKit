// SPDX-License-Identifier: GPL-3.0-or-later
// (cradlekit) Ampere integer arithmetic and logic, on the vector and the uniform datapath.
// Encodings and semantics: nxnative's Ryujinx InstEmitAmpereAlu.cs (AIadd3, AImad, AImadWide, AImadHi, AIdp, ALop3,
// AShf, ALea, AImnmx, AIabs, APrmt, APopc, AFlo, ABrev, ASgxt, ABmsk, AIsetp, ASel, AVabsdiff; MIT), Mesa NAK
// sm70_encode.rs and its OpIAdd3 / OpLea / OpISetP folds (MIT); Eden's Maxwell common_funcs for the comparisons and
// LOP3's table (logic_operation_three_input.cpp).
#include <algorithm>

#include "shader_recompiler/frontend/ampere/translate/visitor.h"
#include "shader_recompiler/frontend/maxwell/translate/impl/common_funcs.h"

namespace Shader::Ampere {
namespace {

IR::U32 Bool(IR::IREmitter& ir, const IR::U1& b) {
    return IR::U32{ir.Select(b, ir.Imm32(1u), ir.Imm32(0u))};
}

// A word to 64 bits, sign- or zero-extended
IR::U64 Widen(IR::IREmitter& ir, const IR::U32& v, bool is_signed) {
    const IR::U32 high{is_signed ? IR::U32{ir.ShiftRightArithmetic(v, ir.Imm32(31u))} : ir.Imm32(0u)};
    return ir.PackUint2x32(ir.CompositeConstruct(v, high));
}

} // Anonymous namespace

// IADD3 Rd, Pc0, Pc1, a, b, c: a + b + c. A negated source is its two's complement; with .X (74) its bitwise not, and
// the carry predicates (87-90, 77-80) are added. The carries out of the 32-bit sum go to the predicates at 81-83 (sum
// >= 2^32) and 84-86 (sum >= 2^33), as NAK's OpIAdd3 fold
void Visitor::Iadd3() {
    const bool u{IsUniformDatapath(x.Opcode())};
    const Srcs s{AluSrcs(u, true, false)};
    const bool ex{x.Bit(74)};
    IR::U32 terms[5];
    u32 n{0}, plus_one{0};
    for (const Src& src : {s.a, s.b, s.c}) {
        IR::U32 v{Get(src)};
        if (src.neg) {
            v = ir.BitwiseNot(v);
            if (!ex) {
                ++plus_one;
            }
        }
        terms[n++] = v;
    }
    if (ex) {
        for (const auto [lo, not_bit] : {std::pair{87u, 90u}, std::pair{77u, 80u}}) {
            if (x.Bits(lo, 3) == PT && x.Bit(not_bit)) {
                continue;   // (!PT: no carry)
            }
            terms[n++] = Bool(ir, PredAt(lo, not_bit, u));
        }
    }
    if (plus_one != 0) {
        terms[n++] = ir.Imm32(plus_one);
    }
    const u32 o0{x.Bits(81, 3)}, o1{x.Bits(84, 3)};
    const bool carries{o0 != PT || o1 != PT};
    IR::U32 sum{terms[0]};
    IR::U32 carry_count{ir.Imm32(0u)};
    for (u32 i = 1; i < n; ++i) {
        const IR::U32 next{ir.IAdd(sum, terms[i])};
        if (carries) {
            carry_count = ir.IAdd(carry_count, Bool(ir, ir.ILessThan(next, sum, false)));
        }
        sum = next;
    }
    SetReg(x.Rd(), sum, u);
    if (carries) {
        SetP(o0, ir.INotEqual(carry_count, ir.Imm32(0u)), u);
        SetP(o1, ir.ILessThan(ir.Imm32(1u), carry_count, false), u);
    }
}

// UIADD3.64 URd, Pc0, Pc1, a, b, c: IADD3 of the register pairs (nvdisasm's text of each bit: IADD3's fields), to
// {URd + 1:URd}; a negated source is the pair's two's complement, with .X (74) its bitwise not and the carry
// predicates added; the carries out of the 64-bit sum to 81-83 (>= 2^64) and 84-86 (>= 2^65), as IADD3's
void Visitor::Iadd3Wide() {
    const bool u{IsUniformDatapath(x.Opcode())};
    const Srcs s{AluSrcs(u, true, false)};
    const bool ex{x.Bit(74)};
    std::vector<std::pair<IR::U32, IR::U32>> terms;
    u32 plus_one{0};
    for (const Src& src : {s.a, s.b, s.c}) {
        IR::U32 lo{Get(src)}, hi{GetHigh(src)};
        if (src.neg) {
            lo = ir.BitwiseNot(lo);
            hi = ir.BitwiseNot(hi);
            if (!ex) {
                ++plus_one;
            }
        }
        terms.emplace_back(lo, hi);
    }
    if (ex) {
        for (const auto [lo, not_bit] : {std::pair{87u, 90u}, std::pair{77u, 80u}}) {
            if (x.Bits(lo, 3) == PT && x.Bit(not_bit)) {
                continue;
            }
            terms.emplace_back(Bool(ir, PredAt(lo, not_bit, u)), ir.Imm32(0u));
        }
    }
    if (plus_one != 0) {
        terms.emplace_back(ir.Imm32(plus_one), ir.Imm32(0u));
    }
    // The low words with their carries into the high words, then the high words with theirs out
    IR::U32 lo{terms[0].first}, hi{terms[0].second};
    IR::U32 carries{ir.Imm32(0u)}, outs{ir.Imm32(0u)};
    for (size_t i = 1; i < terms.size(); ++i) {
        const IR::U32 next{ir.IAdd(lo, terms[i].first)};
        carries = ir.IAdd(carries, Bool(ir, ir.ILessThan(next, lo, false)));
        lo = next;
    }
    for (size_t i = 1; i <= terms.size(); ++i) {
        const IR::U32 add{i < terms.size() ? terms[i].second : carries};
        const IR::U32 next{ir.IAdd(hi, add)};
        outs = ir.IAdd(outs, Bool(ir, ir.ILessThan(next, hi, false)));
        hi = next;
    }
    const u32 rd{x.Bits(16, 6)};
    if (rd != Zero(u)) {
        SetReg(rd, lo, u);
        SetReg(rd + 1, hi, u);
    }
    SetP(x.Bits(81, 3), ir.INotEqual(outs, ir.Imm32(0u)), u);
    SetP(x.Bits(84, 3), ir.ILessThan(ir.Imm32(1u), outs, false), u);
}

namespace {
// IMAD.WIDE's and IMAD.HI's C pair: negated (75 / 63) it is the 64-bit two's complement, with .X (74) the bitwise not
// of both words (CUDA probes on Ada: mad.wide.u32 and mad.hi.u32 with the bit set, against that model)
std::pair<IR::U32, IR::U32> CPair(IR::IREmitter& ir, IR::U32 lo, IR::U32 hi, bool neg, bool ex) {
    if (!neg) {
        return {lo, hi};
    }
    if (ex) {
        return {ir.BitwiseNot(lo), ir.BitwiseNot(hi)};
    }
    const IR::U32 nlo{ir.INeg(lo)};
    const IR::U32 nhi{ir.IAdd(ir.BitwiseNot(hi), IR::U32{ir.Select(ir.IEqual(lo, ir.Imm32(0u)), ir.Imm32(1u), ir.Imm32(0u))})};
    return {nlo, nhi};
}
// IMAD's sources: only C has a negation (75 where C is the 64-slot register, 63 where it is the 32-bit slot); the
// other slot's bit is no modifier of B (Ryujinx's AImadSrcs, after NAK's OpIMad)
} // Anonymous namespace

void Visitor::Imad() {
    const bool u{IsUniformDatapath(x.Opcode())};
    Srcs s{AluSrcs(u, true, false)};
    s.a = s.a.Mods(false, false);
    s.b = s.b.Mods(false, false);
    // (81-83: nvdisasm decodes no field there for IMAD; IMAD.WIDE's carry out)
    IR::U32 res{ir.IMul(Get(s.a), Get(s.b))};
    const bool ex{x.Bit(74)};
    if (ex && s.c.neg) {
        res = ir.IAdd(res, ir.BitwiseNot(Get(s.c)));
    } else if (!s.c.IsZero()) {
        res = ir.IAdd(res, GetI(s.c));
    }
    if (ex && !(x.Bits(87, 3) == PT && x.Bit(90))) {   // .X: the carry in
        res = ir.IAdd(res, Bool(ir, PredAt(87, 90, u)));
    }
    SetReg(x.Rd(), res, u);
}

// IMAD.WIDE Rd, a, b, c: the 64-bit a * b (signed 73) + the pair {c + 1:c}, to {Rd + 1:Rd}; the carry out of the 64-bit
// addition to the predicate at 81-83
void Visitor::ImadWide() {
    const bool u{IsUniformDatapath(x.Opcode())};
    Srcs s{AluSrcs(u, true, false)};
    const bool is_signed{x.Bit(73)};
    const IR::U32 a{Get(s.a.Mods(false, false))}, b{Get(s.b.Mods(false, false))};
    const IR::U64 a64{Widen(ir, a, is_signed)};
    const IR::U64 b64{Widen(ir, b, is_signed)};
    const IR::Value product{ir.UnpackUint2x32(IR::U64{ir.IMul(a64, b64)})};
    IR::U32 lo{ir.CompositeExtract(product, 0)}, hi{ir.CompositeExtract(product, 1)};
    const bool ex{x.Bit(74)} ;
    const bool carry_in{ex && !(x.Bits(87, 3) == PT && x.Bit(90))};
    IR::U1 carry_out{ir.Imm1(false)};
    if (!s.c.IsZero() || s.c.neg || carry_in) {
        const auto [c_lo, c_hi]{CPair(ir, Get(s.c), GetHigh(s.c), s.c.neg, ex)};
        const IR::U32 sum{ir.IAdd(lo, c_lo)};
        IR::U32 carry{Bool(ir, ir.ILessThan(sum, lo, false))};
        IR::U32 total{sum};
        if (carry_in) {
            total = ir.IAdd(sum, Bool(ir, PredAt(87, 90, u)));
            carry = ir.BitwiseOr(carry, Bool(ir, ir.ILessThan(total, sum, false)));
        }
        const IR::U32 hi1{ir.IAdd(hi, c_hi)};
        const IR::U32 hi2{ir.IAdd(hi1, carry)};
        carry_out = ir.LogicalOr(ir.ILessThan(hi1, hi, false), ir.ILessThan(hi2, hi1, false));
        lo = total;
        hi = hi2;
    }
    SetP(x.Bits(81, 3), carry_out, u);
    const u32 rd{u ? x.Bits(16, 6) : x.Rd()};
    if (rd != Zero(u)) {
        SetReg(rd, lo, u);
        SetReg(rd + 1, hi, u);
    }
}

// IMAD.HI Rd, a, b, c: the high word of the 64-bit a * b (signed 73) + the pair {c + 1:c}
void Visitor::ImadHi() {
    Srcs s{AluSrcs(false, true, false)};
    const bool is_signed{x.Bit(73)};
    const IR::U32 a{Get(s.a.Mods(false, false))}, b{Get(s.b.Mods(false, false))};
    const IR::U64 a64{Widen(ir, a, is_signed)};
    const IR::U64 b64{Widen(ir, b, is_signed)};
    const IR::Value product{ir.UnpackUint2x32(IR::U64{ir.IMul(a64, b64)})};
    const IR::U32 lo{ir.CompositeExtract(product, 0)};
    IR::U32 hi{ir.CompositeExtract(product, 1)};
    const bool carry_in{x.Bit(74) && !(x.Bits(87, 3) == PT && x.Bit(90))};
    IR::U1 carry_out{ir.Imm1(false)};
    if (!s.c.IsZero() || s.c.neg || carry_in) {
        const auto [c_lo, c_hi]{CPair(ir, Get(s.c), GetHigh(s.c), s.c.neg, x.Bit(74))};
        const IR::U32 sum{ir.IAdd(lo, c_lo)};
        IR::U32 carry{Bool(ir, ir.ILessThan(sum, lo, false))};
        if (carry_in) {
            const IR::U32 total{ir.IAdd(sum, Bool(ir, PredAt(87, 90)))};
            carry = ir.BitwiseOr(carry, Bool(ir, ir.ILessThan(total, sum, false)));
        }
        const IR::U32 hi1{ir.IAdd(hi, c_hi)};
        const IR::U32 hi2{ir.IAdd(hi1, carry)};
        carry_out = ir.LogicalOr(ir.ILessThan(hi1, hi, false), ir.ILessThan(hi2, hi1, false));
        hi = hi2;
    }
    SetP(x.Bits(81, 3), carry_out);
    SetR(x.Rd(), hi);
}

// IDP Rd, a, b, c (dp4a / dp2a): c plus a dot product. 73: a's parts signed, 74: b's bytes signed, 76: .2A, 77: .HI
void Visitor::Idp() {
    const Srcs s{AluSrcs(false, false, false)};
    if (x.Bit(72) || x.Bit(75) || x.Bits(78, 3) != 0 || (!x.Bit(76) && x.Bit(77))) {
        Fail("IDP modifiers");
    }
    const bool signed_a{x.Bit(73)}, signed_b{x.Bit(74)}, two{x.Bit(76)};
    const u32 a_bits{two ? 16u : 8u}, b_first{x.Bit(77) ? 2u : 0u};
    const IR::U32 va{Get(s.a)}, vb{Get(s.b)};
    IR::U32 res{Get(s.c)};
    for (u32 i = 0; i < (two ? 2u : 4u); ++i) {
        const IR::U32 pa{ir.BitFieldExtract(va, ir.Imm32(i * a_bits), ir.Imm32(a_bits), signed_a)};
        const IR::U32 pb{ir.BitFieldExtract(vb, ir.Imm32((b_first + i) * 8), ir.Imm32(8u), signed_b)};
        res = ir.IAdd(res, ir.IMul(pa, pb));
    }
    SetR(x.Rd(), res);
}

// LOP3 Rd, Pd, a, b, c, lut (72-79): Pd (81-83) = (result != 0) OR P (87-90), AND with .PAND (80)
void Visitor::Lop3() {
    const bool u{IsUniformDatapath(x.Opcode())};
    const Srcs s{AluSrcs(u, false, false)};
    const IR::U32 res{Maxwell::ApplyLUT(ir, Get(s.a), Get(s.b), Get(s.c), x.Bits(72, 8))};
    SetReg(x.Rd(), res, u);
    const u32 pd{x.Bits(81, 3)};
    if (pd != PT) {
        const IR::U1 nz{ir.INotEqual(res, ir.Imm32(0u))};
        const IR::U1 q{PredAt(87, 90, u)};
        SetP(pd, x.Bit(80) ? ir.LogicalAnd(nz, q) : ir.LogicalOr(nz, q), u);
    }
}

// SHF Rd, lo, shift, hi: a funnel shift of {hi:lo}. Type at 73-74 (S64, U64, S32, U32), .W (75) wraps the shift instead
// of clamping it, .R (76), .HI (80) the high word of the result
void Visitor::Shf() {
    const bool u{IsUniformDatapath(x.Opcode())};
    const Srcs s{AluSrcs(u, false, false)};
    const u32 type{x.Bits(73, 2)};
    const bool wide{type <= 1}, is_signed{type == 0 || type == 2};
    const bool wrap{x.Bit(75)}, right{x.Bit(76)}, high{x.Bit(80)};
    const u32 max{wide ? 64u : 32u};
    const IR::U32 lo{Get(s.a)}, hi{Get(s.c)};
    IR::U32 sh{Get(s.b)};
    sh = wrap ? ir.BitwiseAnd(sh, ir.Imm32(max - 1)) : ir.UMin(sh, ir.Imm32(max));
    const IR::U32 c32{ir.Imm32(32u)}, c31{ir.Imm32(31u)}, zero{ir.Imm32(0u)};
    const IR::U1 under32{ir.ILessThan(sh, c32, false)};
    IR::U32 res;
    if (!right && !high) {   // the low word of {hi:lo} << sh
        res = IR::U32{ir.Select(under32, ir.ShiftLeftLogical(lo, sh), zero)};
    } else if (right && high) {   // the high word of {hi:lo} >> sh
        if (is_signed) {
            res = ir.ShiftRightArithmetic(hi, ir.UMin(sh, c31));
        } else {
            res = IR::U32{ir.Select(under32, ir.ShiftRightLogical(hi, sh), zero)};
        }
    } else {   // the other word of the funnel: left .HI, or right low
        const IR::U1 none{ir.IEqual(sh, zero)};
        const IR::U32 back{ir.ISub(c32, sh)}, over{ir.ISub(sh, c32)};
        const IR::U1 over_under32{ir.ILessThan(over, c32, false)};
        if (!right) {
            IR::U32 v{ir.BitwiseOr(ir.ShiftLeftLogical(hi, sh), ir.ShiftRightLogical(lo, back))};
            v = IR::U32{ir.Select(none, hi, v)};
            const IR::U32 big{ir.Select(over_under32, ir.ShiftLeftLogical(lo, over), zero)};
            res = IR::U32{ir.Select(under32, v, big)};
        } else {
            IR::U32 v{ir.BitwiseOr(ir.ShiftRightLogical(lo, sh), ir.ShiftLeftLogical(hi, back))};
            v = IR::U32{ir.Select(none, lo, v)};
            const IR::U32 big{is_signed ? IR::U32{ir.ShiftRightArithmetic(hi, ir.UMin(over, c31))}
                                        : IR::U32{ir.Select(over_under32, ir.ShiftRightLogical(hi, over), zero)}};
            res = IR::U32{ir.Select(under32, v, big)};
        }
    }
    SetReg(x.Rd(), res, u);
}

// LEA Rd, Pd, a, b, a_hi, shift (75-79): (a << shift) + b, or with .HI (80) the high word of ({a_hi:a} << shift) + b
// (.SX32, 73: a_hi is a's sign). The intermediate negated with 72 (with .X its bitwise not); .X (74) adds the carry
// predicate (87-90); Pd (81-83) the carry out. B's negation (63) where B is in the 32-bit slot (forms 1, 5, 6)
void Visitor::Lea() {
    const bool u{IsUniformDatapath(x.Opcode())};
    const Srcs s{AluSrcs(u, false, false)};
    const u32 shift{x.Bits(75, 5)};
    const bool high{x.Bit(80)}, ex{x.Bit(74)}, neg_inter{x.Bit(72)};
    const u32 form{x.Form()};
    const bool neg_b{(form == 1 || form == 5 || form == 6) && x.Bit(63)};
    IR::U32 b{Get(s.b)};
    if (neg_b) {
        b = ir.BitwiseNot(b);
    }
    const IR::U32 lo{Get(s.a)};
    IR::U32 t;
    if (!high) {
        t = ir.ShiftLeftLogical(lo, ir.Imm32(shift));
    } else {
        const IR::U32 hi{x.Bit(73) ? IR::U32{ir.ShiftRightArithmetic(lo, ir.Imm32(31u))} : Get(s.c)};
        t = shift == 0 ? hi
                       : IR::U32{ir.BitwiseOr(ir.ShiftLeftLogical(hi, ir.Imm32(shift)),
                                      ir.ShiftRightLogical(lo, ir.Imm32(32 - shift)))};
    }
    u32 plus_one{neg_b && !ex ? 1u : 0u};
    if (neg_inter) {
        t = ir.BitwiseNot(t);
        if (!ex) {
            ++plus_one;
        }
    }
    IR::U32 sum{ir.IAdd(t, b)};
    IR::U1 carry{ir.ILessThan(sum, t, false)};
    for (u32 k = 0; k < plus_one; ++k) {
        const IR::U32 next{ir.IAdd(sum, ir.Imm32(1u))};
        carry = ir.LogicalOr(carry, ir.ILessThan(next, sum, false));
        sum = next;
    }
    if (ex && !(x.Bits(87, 3) == PT && x.Bit(90))) {
        const IR::U32 next{ir.IAdd(sum, Bool(ir, PredAt(87, 90, u)))};
        carry = ir.LogicalOr(carry, ir.ILessThan(next, sum, false));
        sum = next;
    }
    SetReg(x.Rd(), sum, u);
    SetP(x.Bits(81, 3), carry, u);
}

void Visitor::Imnmx() {
    const bool u{IsUniformDatapath(x.Opcode())};
    const auto [sa, sb]{Second(u, false, false)};
    const IR::U32 a{Get(sa)}, b{Get(sb)};
    const bool is_signed{x.Bit(73)};
    SetReg(x.Rd(), IR::U32{ir.Select(PredAt(87, 90, u), ir.IMin(a, b, is_signed), ir.IMax(a, b, is_signed))}, u);
}

void Visitor::Iabs() {
    SetR(x.Rd(), IR::U32{ir.IAbs(Get(One(false, false, false)))});
}

// PRMT Rd, a, sel, c: byte i of the result is byte (s & 7) of {c:a}, or its sign repeated when s & 8, s = sel's nibble
// i (the index mode, 72-74 = 0). The other modes (NAK's PrmtMode: 1 F4E, 2 B4E, 3 RC8, 4 ECL, 5 ECR, 6 RC16) take the
// selector's two low bits and pick the bytes as PTX's prmt documents them
void Visitor::Prmt() {
    const bool u{IsUniformDatapath(x.Opcode())};
    const Srcs s{AluSrcs(u, false, false)};
    const IR::U32 a{Get(s.a)}, c{Get(s.c)};
    if (const u32 mode{x.Bits(72, 3)}; mode != 0) {
        if (mode == 7) {
            Fail("PRMT mode 7");
        }
        // The byte of {c:a} each result byte takes (byte 0 first), per selector value
        static constexpr u8 kTable[6][4][4]{
            {{0, 1, 2, 3}, {1, 2, 3, 4}, {2, 3, 4, 5}, {3, 4, 5, 6}},   // F4E
            {{0, 7, 6, 5}, {1, 0, 7, 6}, {2, 1, 0, 7}, {3, 2, 1, 0}},   // B4E
            {{0, 0, 0, 0}, {1, 1, 1, 1}, {2, 2, 2, 2}, {3, 3, 3, 3}},   // RC8
            {{0, 1, 2, 3}, {1, 1, 2, 3}, {2, 2, 2, 3}, {3, 3, 3, 3}},   // ECL
            {{0, 0, 0, 0}, {0, 1, 1, 1}, {0, 1, 2, 2}, {0, 1, 2, 3}},   // ECR
            {{0, 1, 0, 1}, {2, 3, 2, 3}, {0, 1, 0, 1}, {2, 3, 2, 3}},   // RC16
        };
        const auto pick = [&](u32 sel) {
            IR::U32 res{ir.Imm32(0u)};
            for (u32 i = 0; i < 4; ++i) {
                const u32 byte{kTable[mode - 1][sel][i]};
                const IR::U32 v{ir.BitFieldExtract(byte < 4 ? a : c, ir.Imm32((byte & 3) * 8), ir.Imm32(8u))};
                res = ir.BitwiseOr(res, ir.ShiftLeftLogical(v, ir.Imm32(i * 8)));
            }
            return res;
        };
        if (s.b.kind == SrcKind::Imm) {
            return SetReg(x.Rd(), pick(s.b.value & 3), u);
        }
        const IR::U32 sel{ir.BitwiseAnd(Get(s.b), ir.Imm32(3u))};
        IR::U32 res{pick(3)};
        for (u32 v = 0; v < 3; ++v) {
            res = IR::U32{ir.Select(ir.IEqual(sel, ir.Imm32(v)), pick(v), res)};
        }
        return SetReg(x.Rd(), res, u);
    }
    IR::U32 res{ir.Imm32(0u)};
    if (s.b.kind == SrcKind::Imm) {
        const u32 sel{s.b.value};
        for (u32 i = 0; i < 4; ++i) {
            const u32 nib{(sel >> (i * 4)) & 0xf};
            IR::U32 byte{ir.BitFieldExtract((nib & 4) ? c : a, ir.Imm32((nib & 3) * 8), ir.Imm32(8u))};
            if (nib & 8) {
                byte = ir.ShiftRightArithmetic(ir.ShiftLeftLogical(byte, ir.Imm32(24u)), ir.Imm32(31u));
            }
            res = ir.BitwiseOr(res, ir.ShiftLeftLogical(ir.BitwiseAnd(byte, ir.Imm32(0xffu)), ir.Imm32(i * 8)));
        }
    } else {
        const IR::U32 sel{Get(s.b)};
        for (u32 i = 0; i < 4; ++i) {
            const IR::U32 nib{ir.BitFieldExtract(sel, ir.Imm32(i * 4), ir.Imm32(4u))};
            const IR::U32 src{ir.Select(ir.INotEqual(ir.BitwiseAnd(nib, ir.Imm32(4u)), ir.Imm32(0u)), c, a)};
            IR::U32 byte{ir.BitFieldExtract(src, ir.ShiftLeftLogical(ir.BitwiseAnd(nib, ir.Imm32(3u)), ir.Imm32(3u)), ir.Imm32(8u))};
            const IR::U32 sign{ir.ShiftRightArithmetic(ir.ShiftLeftLogical(byte, ir.Imm32(24u)), ir.Imm32(31u))};
            byte = IR::U32{ir.Select(ir.INotEqual(ir.BitwiseAnd(nib, ir.Imm32(8u)), ir.Imm32(0u)), sign, byte)};
            res = ir.BitwiseOr(res, ir.ShiftLeftLogical(ir.BitwiseAnd(byte, ir.Imm32(0xffu)), ir.Imm32(i * 8)));
        }
    }
    SetReg(x.Rd(), res, u);
}

// POPC Rd, b: bits set (63: of the bitwise not, where B is a register, uniform register or constant: forms 1, 5, 6)
void Visitor::Popc() {
    const bool u{IsUniformDatapath(x.Opcode())};
    IR::U32 src{Get(One(u, false, false))};
    const u32 form{x.Form()};
    if (x.Bit(63) && (form == 1 || form == 5 || form == 6)) {
        src = ir.BitwiseNot(src);
    }
    SetReg(x.Rd(), ir.BitCount(src), u);
}

// FLO Rd, Pd, b: the most significant set bit (signed 73: of the first bit unlike the sign), .SH (74) as a shift amount;
// Pd (81-83) whether there was one (the result before .SH is not ~0: CUDA probes on Ada, bfind.u32 with the field set,
// unsigned, signed and .SH)
void Visitor::Flo() {
    const bool u{IsUniformDatapath(x.Opcode())};
    IR::U32 src{Get(One(u, false, false))};
    const u32 form{x.Form()};
    if (x.Bit(63) && (form == 1 || form == 5 || form == 6)) {
        src = ir.BitwiseNot(src);
    }
    IR::U32 res{x.Bit(73) ? ir.FindSMsb(src) : ir.FindUMsb(src)};
    SetP(x.Bits(81, 3), ir.INotEqual(res, ir.Imm32(~0u)), u);
    if (x.Bit(74)) {
        res = IR::U32{ir.Select(ir.INotEqual(res, ir.Imm32(~0u)), ir.BitwiseXor(res, ir.Imm32(31u)), res)};
    }
    SetReg(x.Rd(), res, u);
}

void Visitor::Brev() {
    const bool u{IsUniformDatapath(x.Opcode())};
    SetReg(x.Rd(), ir.BitReverse(Get(One(u, false, false))), u);
}

// SGXT Rd, a, n: the low n bits of a, sign-extended (73) or zero-extended; .W (75) wraps n, else it is clamped to 32
void Visitor::Sgxt() {
    const bool u{IsUniformDatapath(x.Opcode())};
    const auto [sa, sb]{Second(u, false, false)};
    IR::U32 n{Get(sb)};
    if (n.IsImmediate()) {   // (a width known here: an extract of no bits would not fold)
        const u32 w{x.Bit(75) ? (n.U32() & 31) : std::min(n.U32(), 32u)};
        return SetReg(x.Rd(), w == 0 ? ir.Imm32(0u)
                                     : ir.BitFieldExtract(Get(sa), ir.Imm32(0u), ir.Imm32(w), x.Bit(73)), u);
    }
    n = x.Bit(75) ? ir.BitwiseAnd(n, ir.Imm32(31u)) : ir.UMin(n, ir.Imm32(32u));
    const IR::U32 res{ir.BitFieldExtract(Get(sa), ir.Imm32(0u), n, x.Bit(73))};
    SetReg(x.Rd(), IR::U32{ir.Select(ir.IEqual(n, ir.Imm32(0u)), ir.Imm32(0u), res)}, u);
}

// BMSK Rd, a, b: b set bits from bit a (PTX bmsk; .W, 75, takes both modulo 32, else a >= 32 is no mask and b reaches
// bit 31 at most)
void Visitor::Bmsk() {
    const bool u{IsUniformDatapath(x.Opcode())};
    const auto [sa, sb]{Second(u, false, false)};
    const IR::U32 a{Get(sa)}, b{Get(sb)};
    const IR::U32 c31{ir.Imm32(31u)}, c32{ir.Imm32(32u)}, ones{ir.Imm32(~0u)}, zero{ir.Imm32(0u)};
    const IR::U32 a1{ir.BitwiseAnd(a, c31)}, b1{ir.BitwiseAnd(b, c31)}, sum{ir.IAdd(a1, b1)};
    IR::U32 mask0{ir.ShiftLeftLogical(ones, a1)};
    IR::U1 reaches_top{ir.IGreaterThanEqual(sum, c32, false)};
    if (!x.Bit(75)) {
        const IR::U1 a_over{ir.IGreaterThanEqual(a, c32, false)};
        mask0 = IR::U32{ir.Select(a_over, zero, mask0)};
        reaches_top = ir.LogicalOr(reaches_top, ir.LogicalOr(a_over, ir.IGreaterThanEqual(b, c32, false)));
    }
    IR::U32 above{ir.Select(ir.IEqual(b1, zero), ones, ir.ShiftLeftLogical(ones, ir.BitwiseAnd(sum, c31)))};
    above = IR::U32{ir.Select(reaches_top, zero, above)};
    SetReg(x.Rd(), ir.BitwiseAnd(mask0, ir.BitwiseNot(above)), u);
}

// ISETP / UISETP Pd0, Pd1, a, b, P: the comparison at 76-78 (signed 73), combined with P (87-90) by 74-75. .EX (72):
// the high words of a 64-bit comparison whose low words' result is the predicate at 68-71
void Visitor::Isetp() {
    const bool u{IsUniformDatapath(x.Opcode())};
    const auto [sa, sb]{Second(u, false, false)};
    const IR::U32 a{Get(sa)}, b{Get(sb)};
    const u32 op{x.Bits(76, 3)};
    const bool is_signed{x.Bit(73)};
    IR::U1 cmp;
    if (x.Bit(72)) {
        const IR::U1 low{PredAt(68, 71, u)};
        const IR::U1 eq{ir.IEqual(a, b)};
        switch (op) {
        case 0: cmp = ir.Imm1(false); break;
        case 7: cmp = ir.Imm1(true); break;
        case 2: cmp = ir.LogicalAnd(eq, low); break;
        case 5: cmp = ir.LogicalOr(ir.INotEqual(a, b), low); break;
        case 1: case 3: cmp = ir.LogicalOr(IntCompare(ir, a, b, 1, is_signed), ir.LogicalAnd(eq, low)); break;
        default: cmp = ir.LogicalOr(IntCompare(ir, a, b, 4, is_signed), ir.LogicalAnd(eq, low)); break;
        }
    } else {
        cmp = IntCompare(ir, a, b, op, is_signed);
    }
    const IR::U1 p{PredAt(87, 90, u)};
    const u32 bop{x.Bits(74, 2)};
    SetPredPair(PredCombine(ir, cmp, p, bop), PredCombine(ir, ir.LogicalNot(cmp), p, bop), u);
}

void Visitor::Sel() {
    const bool u{IsUniformDatapath(x.Opcode())};
    const auto [sa, sb]{Second(u, false, false)};
    SetReg(x.Rd(), IR::U32{ir.Select(PredAt(87, 90, u), Get(sa), Get(sb))}, u);
}

// VABSDIFF Rd, Pd, a, b, c (sad): |a - b| + c, signed with 73; Pd (81-83) the carry out of the addition. VABSDIFF4
// Rd, Pd, a, b, c: the four bytes' absolute differences (signed bytes without 73), with .ACC (75) summed and added to
// c (Pd its carry out), else packed (Pd false). nvdisasm decodes no other field; CUDA probes on Ada (vabsdiff4 with
// .add, patched to each variant and to VABSDIFF, against that model)
void Visitor::Vabsdiff() {
    const Srcs s{AluSrcs(false, false, false)};
    const IR::U32 a{Get(s.a)}, b{Get(s.b)}, c{Get(s.c)};
    const bool is_signed{x.Bit(73)};
    const u32 pd{x.Bits(81, 3)};
    if ((x.Opcode() & 0x1ff) == 0x014) {
        const IR::U32 d{ir.ISub(ir.IMax(a, b, is_signed), ir.IMin(a, b, is_signed))};
        const IR::U32 sum{ir.IAdd(d, c)};
        SetP(pd, ir.ILessThan(sum, d, false));
        return SetR(x.Rd(), sum);
    }
    const bool acc{x.Bit(75)};
    const bool bytes_signed{!x.Bit(73)};
    IR::U32 res{ir.Imm32(0u)};
    for (u32 i = 0; i < 4; ++i) {
        const IR::U32 ba{ir.BitFieldExtract(a, ir.Imm32(i * 8), ir.Imm32(8u), bytes_signed)};
        const IR::U32 bb{ir.BitFieldExtract(b, ir.Imm32(i * 8), ir.Imm32(8u), bytes_signed)};
        const IR::U32 d{ir.ISub(ir.SMax(ba, bb), ir.SMin(ba, bb))};
        res = acc ? IR::U32{ir.IAdd(res, d)} : IR::U32{ir.BitwiseOr(res, ir.ShiftLeftLogical(d, ir.Imm32(i * 8)))};
    }
    if (!acc) {
        SetP(pd, ir.Imm1(false));
        return SetR(x.Rd(), res);
    }
    const IR::U32 sum{ir.IAdd(res, c)};
    SetP(pd, ir.ILessThan(sum, res, false));
    SetR(x.Rd(), sum);
}

// PLOP3 Pd0, Pd1, a, b, c, lut0 (72-79), lut1 (16-23) with sign bits among the sources (a 0xf0, b 0xcc, c 0xaa):
// 0x21f takes the signs of A, B and C (nvdisasm's "PLOP3.LUT P0, PT, R0.SIGN, R5.SIGN, R6.SIGN, 0x2, 0x0" of the
// recorded add.sat.s32: 0x02 at 72, P0 at 81, PT at 84); 0x21d a predicate (87-90), B's sign and a predicate (68-71);
// 0x21e a predicate (87-90), B's and C's signs. B is a register, a constant or a uniform register by the form, C the
// register at 64. UPLOP3 (0x29d-0x29f) the same on the uniform datapath (nvdisasm's text of each bit)
void Visitor::PlopSign() {
    const bool u{IsUniformDatapath(x.Opcode())};
    const Srcs s{AluSrcs(u, false, false)};
    const auto sign = [&](const Src& src) { return ir.ILessThan(Get(src), ir.Imm32(0u), true); };
    const u32 kind{x.Opcode() & 0xf};
    const IR::U1 a{kind == 0xf ? sign(s.a) : PredAt(87, 90, u)};
    const IR::U1 b{sign(s.b)};
    const IR::U1 c{kind == 0xd ? PredAt(68, 71, u) : sign(s.c)};
    const IR::U1 r0{PredLut(ir, a, b, c, x.Bits(72, 8))}, r1{PredLut(ir, a, b, c, x.Bits(16, 8))};
    SetP(x.Bits(81, 3), r0, u);
    SetP(x.Bits(84, 3), r1, u);
}

// I2I.(U8|S8|U16|S16).S32.SAT Rd, b (0x238): the signed word clamped to the destination type's range, zero- or
// sign-extended as the type says. The type at 76-78 in LDG's order (0 U8, 1 S8, 2 U16, 3 S16: the recorded
// I2I.S8.S32.SAT has 1, I2I.U16.S32.SAT 2); the console's compiler writes only the saturating form, nvdisasm shows .SAT
// on both, and no other field of theirs is set: anything else is refused
void Visitor::I2I() {
    const u32 type{x.Bits(76, 3)};
    if (type > 3 || x.Bits(72, 4) != 0 || x.Bits(79, 2) != 0 || x.Bits(60, 2) != 0) {
        Fail("I2I form");
    }
    const IR::U32 v{GetI(One(false, true, false))};
    const u32 bits{type < 2 ? 8u : 16u};
    const bool is_signed{(type & 1) != 0};
    const s32 lo{is_signed ? -(1 << (bits - 1)) : 0}, hi{is_signed ? (1 << (bits - 1)) - 1 : (1 << bits) - 1};
    IR::U32 r{ir.SMax(ir.SMin(v, ir.Imm32(hi)), ir.Imm32(lo))};
    if (is_signed) {
        r = ir.BitFieldExtract(r, ir.Imm32(0u), ir.Imm32(bits), true);
    }
    SetR(x.Rd(), r);
}

} // namespace Shader::Ampere
