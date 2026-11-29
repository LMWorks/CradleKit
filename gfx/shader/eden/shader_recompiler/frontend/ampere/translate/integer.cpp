// SPDX-License-Identifier: GPL-3.0-or-later
// (cradlekit) Ampere integer arithmetic and logic, on the vector and the uniform datapath.
// Encodings and semantics: nxnative's Ryujinx InstEmitAmpereAlu.cs (AIadd3, AImad, AImadWide, AImadHi, AIdp, ALop3,
// AShf, ALea, AImnmx, AIabs, APrmt, APopc, AFlo, ABrev, ASgxt, ABmsk, AIsetp, ASel, AVabsdiff; MIT), Mesa NAK
// sm70_encode.rs and its OpIAdd3 / OpLea / OpISetP folds (MIT); Eden's Maxwell common_funcs for the comparisons and
// LOP3's table (logic_operation_three_input.cpp).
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

namespace {
// IMAD's sources: only C has a negation (75 where C is the 64-slot register, 63 where it is the 32-bit slot); the
// other slot's bit is no modifier of B (Ryujinx's AImadSrcs, after NAK's OpIMad)
} // Anonymous namespace

void Visitor::Imad() {
    const bool u{IsUniformDatapath(x.Opcode())};
    Srcs s{AluSrcs(u, true, false)};
    s.a = s.a.Mods(false, false);
    s.b = s.b.Mods(false, false);
    if (x.Bits(81, 3) != PT) {
        Fail("IMAD predicate output");
    }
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
    if (s.c.neg) {
        Fail("IMAD.WIDE negation");
    }
    const bool is_signed{x.Bit(73)};
    const IR::U32 a{Get(s.a.Mods(false, false))}, b{Get(s.b.Mods(false, false))};
    const IR::U64 a64{Widen(ir, a, is_signed)};
    const IR::U64 b64{Widen(ir, b, is_signed)};
    const IR::Value product{ir.UnpackUint2x32(IR::U64{ir.IMul(a64, b64)})};
    IR::U32 lo{ir.CompositeExtract(product, 0)}, hi{ir.CompositeExtract(product, 1)};
    const bool ex{x.Bit(74)} ;
    const bool carry_in{ex && !(x.Bits(87, 3) == PT && x.Bit(90))};
    IR::U1 carry_out{ir.Imm1(false)};
    if (!s.c.IsZero() || carry_in) {
        const IR::U32 sum{ir.IAdd(lo, Get(s.c))};
        IR::U32 carry{Bool(ir, ir.ILessThan(sum, lo, false))};
        IR::U32 total{sum};
        if (carry_in) {
            total = ir.IAdd(sum, Bool(ir, PredAt(87, 90, u)));
            carry = ir.BitwiseOr(carry, Bool(ir, ir.ILessThan(total, sum, false)));
        }
        const IR::U32 hi1{ir.IAdd(hi, GetHigh(s.c))};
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
    if (s.c.neg) {
        Fail("IMAD.HI negation");
    }
    const bool is_signed{x.Bit(73)};
    const IR::U32 a{Get(s.a.Mods(false, false))}, b{Get(s.b.Mods(false, false))};
    const IR::U64 a64{Widen(ir, a, is_signed)};
    const IR::U64 b64{Widen(ir, b, is_signed)};
    const IR::Value product{ir.UnpackUint2x32(IR::U64{ir.IMul(a64, b64)})};
    const IR::U32 lo{ir.CompositeExtract(product, 0)};
    IR::U32 hi{ir.CompositeExtract(product, 1)};
    const bool carry_in{x.Bit(74) && !(x.Bits(87, 3) == PT && x.Bit(90))};
    IR::U1 carry_out{ir.Imm1(false)};
    if (!s.c.IsZero() || carry_in) {
        const IR::U32 sum{ir.IAdd(lo, Get(s.c))};
        IR::U32 carry{Bool(ir, ir.ILessThan(sum, lo, false))};
        if (carry_in) {
            const IR::U32 total{ir.IAdd(sum, Bool(ir, PredAt(87, 90)))};
            carry = ir.BitwiseOr(carry, Bool(ir, ir.ILessThan(total, sum, false)));
        }
        const IR::U32 hi1{ir.IAdd(hi, GetHigh(s.c))};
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
// i (the index mode, 72-74 = 0; the others are refused)
void Visitor::Prmt() {
    const bool u{IsUniformDatapath(x.Opcode())};
    const Srcs s{AluSrcs(u, false, false)};
    if (x.Bits(72, 3) != 0) {
        Fail("PRMT mode");
    }
    const IR::U32 a{Get(s.a)}, c{Get(s.c)};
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

// FLO Rd, b: the most significant set bit (signed 73: of the first bit unlike the sign), .SH (74) as a shift amount
void Visitor::Flo() {
    const bool u{IsUniformDatapath(x.Opcode())};
    if (x.Bits(81, 3) != PT) {
        Fail("FLO predicate output");
    }
    IR::U32 src{Get(One(u, false, false))};
    const u32 form{x.Form()};
    if (x.Bit(63) && (form == 1 || form == 5 || form == 6)) {
        src = ir.BitwiseNot(src);
    }
    IR::U32 res{x.Bit(73) ? ir.FindSMsb(src) : ir.FindUMsb(src)};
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

// VABSDIFF Rd, a, b, c (sad): |a - b| + c, signed with 73
void Visitor::Vabsdiff() {
    const Srcs s{AluSrcs(false, false, false)};
    if (x.Bits(81, 3) != PT || x.Bit(72) || x.Bits(74, 7) != 0 || x.Bits(84, 7) != 0) {
        Fail("VABSDIFF predicate field or modifiers");
    }
    const IR::U32 a{Get(s.a)}, b{Get(s.b)};
    const bool is_signed{x.Bit(73)};
    SetR(x.Rd(), ir.IAdd(ir.ISub(ir.IMax(a, b, is_signed), ir.IMin(a, b, is_signed)), Get(s.c)));
}

} // namespace Shader::Ampere
