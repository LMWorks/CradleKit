// SPDX-License-Identifier: GPL-3.0-or-later
// (cradlekit) The native Ampere translator's operands and its dispatch by opcode.
// Opcode numbers and operand forms: nxnative's Ryujinx (InstEmitAmpere.cs AmpereTable, AAluSrcs, ACbufOperand; MIT),
// Mesa NAK sm70_encode.rs (MIT); the cbuf operand's bank 24 as Grapnel's lowering read it (lower_to_maxwell.h bank()).
#include <fmt/format.h>

#include "shader_recompiler/frontend/ampere/translate.h"
#include "shader_recompiler/frontend/ampere/translate/visitor.h"
#include "shader_recompiler/frontend/maxwell/translate/impl/common_funcs.h"

namespace Shader::Ampere {

bool IsUniformDatapath(u32 opcode) noexcept {
    switch (opcode) {
    case 0x882: case 0xc82:   // UMOV
    case 0x883: case 0xc83:   // UP2UR
    case 0x884: case 0xc84:   // UR2UP
    case 0x9c3:               // S2UR
    case 0xab9: case 0xabb:   // ULDC
    case 0x89c:               // UPLOP3
        return true;
    default:
        break;
    }
    if ((opcode >> 9) == 0 || (opcode & 0x1ff) < 0x080) {
        return false;
    }
    switch (opcode & 0x1ff) {
    case 0x085:   // UIMNMX
    case 0x087:   // USEL
    case 0x08c:   // UISETP
    case 0x090:   // UIADD3
    case 0x091:   // ULEA
    case 0x092:   // ULOP3
    case 0x096:   // UPRMT
    case 0x099:   // USHF
    case 0x09a:   // USGXT
    case 0x09b:   // UBMSK
    case 0x09d: case 0x09e: case 0x09f:   // UPLOP3 of signs
    case 0x097:   // UIADD3.64
    case 0x0a4:   // UIMAD
    case 0x0a5:   // UIMAD.WIDE
    case 0x0bd:   // UFLO
    case 0x0be:   // UBREV
    case 0x0bf:   // UPOPC
        return true;
    default:
        return false;
    }
}

bool IsPerThreadNop(const Instruction& insn) noexcept {
    switch (insn.Opcode()) {
    case Op::NOP:
    case Op::DEPBAR:
    case Op::BSSY:
    case Op::BSYNC:
    case Op::BREAK:
    case Op::YIELD:
    case Op::WARPSYNC:
    case Op::BMOV_R:   // (BMOV of the convergence barrier B15 to and from a GPR around shuffles: Ryujinx's ANop)
    case Op::BMOV_B:
    case 0x357:        // (a geometry stage's exit stub setup and its end: InstEmitAmpereMem.RegisterAmpereGeometry)
    case 0x957:
    // (cradlekit) The other forms of the same: WARPSYNC of a register, constant or uniform register mask; BMOV.32 of a
    // convergence barrier from and to a register, an immediate, a constant or a uniform register (the barrier state
    // the structured control flow does not keep, as BMOV_R / BMOV_B); NANOSLEEP (a delay); CCTL / CCTLL / CCTLT
    // (cache maintenance: a SPIR-V program's memory is coherent as its barriers order it); PMTRIG (a performance
    // monitor trigger)
    case 0x348: case 0xb48: case 0xd48:
    case 0x355: case 0x356: case 0x956: case 0xb56: case 0xd56:
    case 0x35d: case 0x95d: case 0xb5d: case 0xd5d:
    case 0x98f: case 0xd8f: case 0x990: case 0xd90: case 0x391: case 0xb91: case 0xd91:
    case 0x801:
        return true;
    default:
        return false;
    }
}

void Visitor::Fail(std::string_view what) const {
    throw NotImplementedException("Ampere {:03x} at {:#x}: {} ({:016x}{:016x})", x.Opcode(), pc, what, x.hi, x.lo);
}

void Visitor::Unsupported() const {
    throw NotImplementedException("Ampere opcode {:03x} at {:#x} ({:016x}{:016x})", x.Opcode(), pc, x.hi, x.lo);
}

IR::U32 Visitor::R(u32 reg) {
    if (reg == RZ) {
        return ir.Imm32(0);
    }
    return ir.GetReg(static_cast<IR::Reg>(reg));
}

void Visitor::SetR(u32 reg, const IR::U32& value) {
    if (reg != RZ) {
        ir.SetReg(static_cast<IR::Reg>(reg), value);
    }
}

IR::U32 Visitor::UR(u32 reg) {
    return ir.GetUReg(static_cast<IR::UReg>(reg & 63));
}

void Visitor::SetUR(u32 reg, const IR::U32& value) {
    ir.SetUReg(static_cast<IR::UReg>(reg & 63), value);
}

IR::U1 Visitor::P(u32 index, bool negated, bool uniform) {
    if (uniform) {
        return ir.GetUPred(static_cast<IR::UPred>(index & 7), negated);
    }
    return ir.GetPred(static_cast<IR::Pred>(index & 7), negated);
}

void Visitor::SetP(u32 index, const IR::U1& value, bool uniform) {
    if ((index & 7) == PT) {
        return;
    }
    if (uniform) {
        ir.SetUPred(static_cast<IR::UPred>(index & 7), value);
    } else {
        ir.SetPred(static_cast<IR::Pred>(index & 7), value);
    }
}

void Visitor::SetPredPair(const IR::U1& r0, const IR::U1& r1, bool uniform) {
    // (both computed before either is written: Pd0 may be the accumulator the second reads; Ryujinx ASetPredPair)
    SetP(x.Bits(81, 3), r0, uniform);
    SetP(x.Bits(84, 3), r1, uniform);
}

Src Visitor::CbufOperand(bool neg, bool abs) {
    if (x.Bit(91)) {   // cx[URb][offset]: URb at 32, where the register form has Rb
        return Src{SrcKind::BindlessCbuf, x.Bits(38, 16), x.Bits(32, 6), neg, abs};
    }
    return Src{SrcKind::Cbuf, x.Bits(38, 16), x.Bits(54, 5), neg, abs};
}

Visitor::Srcs Visitor::AluSrcs(bool uniform, bool neg, bool abs) {
    const u32 rbits{uniform ? 6u : 8u};
    const SrcKind rk{uniform ? SrcKind::UReg : SrcKind::Reg};
    const auto reg = [&](u32 lo, u32 neg_bit, u32 abs_bit) {
        return Src{rk, x.Bits(lo, rbits), 0, neg && x.Bit(neg_bit), abs && x.Bit(abs_bit)};
    };
    const Src a{reg(24, 72, 73)};
    const Src c64{reg(64, 75, 74)};
    const auto slot32 = [&](SrcKind kind) -> Src {
        switch (kind) {
        case SrcKind::Reg:
            return reg(32, 63, 62);
        case SrcKind::Imm:
            return Src{SrcKind::Imm, x.Imm32()};
        case SrcKind::Cbuf:
            return CbufOperand(neg && x.Bit(63), abs && x.Bit(62));
        default:
            return Src{SrcKind::UReg, x.Bits(32, 6), 0, neg && x.Bit(63), abs && x.Bit(62)};
        }
    };
    const u32 form{x.Form()};
    if (uniform) {
        switch (form) {
        case 1: return {a, slot32(SrcKind::Reg), c64};
        case 2: return {a, c64, slot32(SrcKind::Imm)};
        case 4: return {a, slot32(SrcKind::Imm), c64};
        default: Fail(fmt::format("uniform ALU form {}", form));
        }
    }
    switch (form) {
    case 1: return {a, slot32(SrcKind::Reg), c64};
    case 2: return {a, c64, slot32(SrcKind::Imm)};
    case 3: return {a, c64, slot32(SrcKind::Cbuf)};
    case 4: return {a, slot32(SrcKind::Imm), c64};
    case 5: return {a, slot32(SrcKind::Cbuf), c64};
    case 6: return {a, slot32(SrcKind::UReg), c64};
    case 7: return {a, c64, slot32(SrcKind::UReg)};
    default: Fail(fmt::format("ALU form {}", form));
    }
}

std::pair<Src, Src> Visitor::Second(bool uniform, bool neg, bool abs) {
    const Srcs s{AluSrcs(uniform, neg, abs)};
    return {s.a, SecondInB() ? s.b : s.c};
}

u32 Visitor::Bank(u32 bank) const {
    if (bank >= 24 && bank <= 29) {
        return 17;
    }
    if (bank > 17) {
        Fail(fmt::format("constant buffer bank {}", bank));
    }
    return bank;
}

u32 Visitor::BankBase(u32 bank) const {
    return bank >= 24 && bank <= 29 ? (bank - 24) * 0x100 : 0;
}

IR::U32 Visitor::Cbuf(u32 bank, u32 byte_offset) {
    return ir.GetCbuf(ir.Imm32(Bank(bank)), ir.Imm32(byte_offset + BankBase(bank)));
}

IR::U32 Visitor::BindlessCbuf(u32 ureg, const IR::U32& index, s32 offset) {
    if ((ureg & 63) == URZ) {
        return ir.Imm32(0);
    }
    // The pair is a handle in the hardware's layout (as NVK's nvk_bindless_cbuf): bits 0-44 the address >> 4, bits
    // 45-63 the size >> 4, so a handle of any size has a bit at 45 or above; or a plain GPU address, which has none
    // (the {address, size} entries the front end writes in compute c0). A handle's address is (handle & (2^45 - 1))
    // << 4, a plain address is itself (nxnative shaders.md "Bindless constant buffer handles in the hardware's layout")
    const IR::U32 lo{UR(ureg)}, hi{UR(ureg + 1)};
    const IR::U64 plain{ir.PackUint2x32(ir.CompositeConstruct(lo, hi))};
    const IR::U64 handle{ir.PackUint2x32(ir.CompositeConstruct(lo, ir.BitwiseAnd(hi, ir.Imm32(0x1fff))))};
    const IR::U1 is_handle{ir.INotEqual(ir.ShiftRightLogical(hi, ir.Imm32(13)), ir.Imm32(0))};
    const IR::U64 base{ir.Select(is_handle, ir.ShiftLeftLogical(handle, ir.Imm32(4)), plain)};
    const IR::U32 at{ir.IAdd(index, ir.Imm32(offset))};
    const IR::U64 address{ir.IAdd(base, ir.UConvert(64, at))};
    return ir.LoadGlobal32(address);
}

IR::U32 Visitor::Get(const Src& s) {
    switch (s.kind) {
    case SrcKind::Reg:
        return R(s.value);
    case SrcKind::UReg:
        return UR(s.value);
    case SrcKind::Imm:
        return ir.Imm32(s.value);
    case SrcKind::BindlessCbuf:
        return BindlessCbuf(s.bank, ir.Imm32(0), static_cast<s32>(s.value));
    case SrcKind::Cbuf:
        if (s.value & 3) {
            Fail("unaligned constant buffer operand");
        }
        return Cbuf(s.bank, s.value);
    }
    Fail("operand kind");
}

IR::U32 Visitor::GetHigh(const Src& s) {
    switch (s.kind) {
    case SrcKind::Reg:
        return s.value == RZ ? ir.Imm32(0) : R(s.value + 1);
    case SrcKind::UReg:
        return s.value == URZ ? ir.Imm32(0) : UR(s.value + 1);
    case SrcKind::Imm:
        return ir.Imm32(static_cast<s32>(s.value) < 0 ? ~0u : 0u);
    case SrcKind::BindlessCbuf:
        return BindlessCbuf(s.bank, ir.Imm32(0), static_cast<s32>(s.value) + 4);
    case SrcKind::Cbuf:
        return Cbuf(s.bank, s.value + 4);
    }
    Fail("operand kind");
}

IR::U32 Visitor::GetI(const Src& s) {
    if (s.abs) {
        Fail("integer absolute value modifier");
    }
    const IR::U32 v{Get(s)};
    return s.neg ? IR::U32{ir.INeg(v)} : v;
}

IR::U1 IntCompare(IR::IREmitter& ir, const IR::U32& a, const IR::U32& b, u32 op, bool is_signed) {
    return Maxwell::IntegerCompare(ir, a, b, static_cast<Maxwell::CompareOp>(op & 7), is_signed);
}

IR::U1 FloatCompare(IR::IREmitter& ir, const IR::F16F32F64& a, const IR::F16F32F64& b, u32 op,
                    IR::FpControl control) {
    return Maxwell::FloatingPointCompare(ir, a, b, static_cast<Maxwell::FPCompareOp>(op & 15), control);
}

IR::U1 PredCombine(IR::IREmitter& ir, const IR::U1& a, const IR::U1& b, u32 bop) {
    if (bop > 2) {
        throw NotImplementedException("predicate operation {}", bop);
    }
    return Maxwell::PredicateCombine(ir, a, b, static_cast<Maxwell::BooleanOp>(bop));
}

// A three-input boolean function by its truth table (a = 0xf0, b = 0xcc, c = 0xaa, as LOP3's)
IR::U1 PredLut(IR::IREmitter& ir, const IR::U1& a, const IR::U1& b, const IR::U1& c, u32 lut) {
    lut &= 0xff;
    if (lut == 0) {
        return ir.Imm1(false);
    }
    if (lut == 0xff) {
        return ir.Imm1(true);
    }
    // The common tables directly, the rest as a sum of minterms
    switch (lut) {
    case 0xf0: return a;
    case 0xcc: return b;
    case 0xaa: return c;
    case 0x0f: return ir.LogicalNot(a);
    case 0x33: return ir.LogicalNot(b);
    case 0x55: return ir.LogicalNot(c);
    case 0xc0: return ir.LogicalAnd(a, b);
    case 0xa0: return ir.LogicalAnd(a, c);
    case 0x88: return ir.LogicalAnd(b, c);
    case 0xfc: return ir.LogicalOr(a, b);
    case 0xfa: return ir.LogicalOr(a, c);
    case 0xee: return ir.LogicalOr(b, c);
    case 0x3c: return ir.LogicalXor(a, b);
    case 0x5a: return ir.LogicalXor(a, c);
    case 0x66: return ir.LogicalXor(b, c);
    case 0x80: return ir.LogicalAnd(ir.LogicalAnd(a, b), c);
    case 0xfe: return ir.LogicalOr(ir.LogicalOr(a, b), c);
    default: break;
    }
    IR::U1 result;
    bool any{false};
    for (u32 m = 0; m < 8; ++m) {
        const u32 bit{((m & 4) ? 0xf0u : 0x0fu) & ((m & 2) ? 0xccu : 0x33u) & ((m & 1) ? 0xaau : 0x55u)};
        if ((lut & bit) == 0) {
            continue;
        }
        const IR::U1 term{ir.LogicalAnd(ir.LogicalAnd((m & 4) ? a : ir.LogicalNot(a), (m & 2) ? b : ir.LogicalNot(b)),
                                        (m & 1) ? c : ir.LogicalNot(c))};
        result = any ? ir.LogicalOr(result, term) : term;
        any = true;
    }
    return result;
}

void Visitor::Translate() {
    const u32 op{x.Opcode()};
    switch (op) {
    // flow: the analysis did the work (control_flow.cpp); BRX sets the indirect branch variable
    case Op::BRA: case Op::EXIT: case Op::KILL: case Op::CALL: case Op::RET:
    case Op::BRX: case Op::BRXU:
        return Flow();
    case 0x822:
        return Fswzadd();
    case 0x882: case 0xc82: case 0x883: case 0x805: case 0x919: case 0x9c3: case 0x3c2:
    case 0xab9: case 0xabb: case 0xb82: case 0x582:
    case 0x804: case 0x204: case 0xa04: case 0xc04: case 0x884: case 0xc84:
    case 0x803: case 0x203: case 0xa03: case 0xc03: case 0x81c: case 0x89c: case 0x80d: case 0xc83:
    case 0x806: case 0x886: case 0x389: case 0x589: case 0x989: case 0xf89:
    case 0x3c4: case 0x3a1: case 0x925:
        return Moves();
    case 0x981: case 0x381: case 0x986: case 0x386: case 0x98e: case 0x9a8: case 0x3a8: case 0x3a9:
    case 0x983: case 0x984: case 0x387: case 0x987: case 0x388: case 0x988: case 0x38c: case 0x98c: case 0x38d: case 0xf8c:
    case 0x992: case 0x9ab: case 0xb1d:
        return Memory();
    case 0x326: case 0x526: case 0x926: case 0xb26: case 0x3ad: case 0x321: case 0x322: case 0x521: case 0x522: case 0x923: case 0x927: case 0x34e: case 0x920:
        return Attributes();
    case 0xb60: case 0x361: case 0x364: case 0x367: case 0xf60: case 0xf63: case 0xf66: case 0xf6c:
    case 0xf69: case 0x36a: case 0xb66: case 0xb63: case 0xb69: case 0xb6c: case 0x36d:
    case 0xb6f: case 0x370: case 0xf6f:
        return Textures();
    case 0xb97: case 0xb99: case 0xb9b: case 0xb9d: case 0x593: case 0x595: case 0x59f:
    case 0x998: case 0x99a: case 0x99c: case 0x99e: case 0x394: case 0x396: case 0x3a0:
    case 0xf93: case 0xf95: case 0xf97: case 0xf99: case 0xf9b: case 0xf9d: case 0xf9f:
        return Surfaces();
    case 0x23c: case 0x83b: case 0x23a: case 0x237:
        return Tensor();
    case 0x943:   // CALL.ABS
        return CallAbs();
    default:
        break;
    }
    if (IsPerThreadNop(x)) {
        return;
    }
    const u32 form{x.Form()};
    if (form == 0) {
        Unsupported();
    }
    switch (op & 0x1ff) {
    case 0x021: return FloatAdd();
    case 0x020: return FloatMul();
    case 0x023: return FloatFma();
    case 0x009: return FloatMinMax();
    case 0x00a: return FloatSet(false);
    case 0x00b: return FloatSet(true);
    case 0x008: return FloatSelect();
    case 0x108: return Mufu();
    case 0x107: return Frnd();
    case 0x105: return F2I();
    case 0x111: return F2I64();
    case 0x106: return I2F();
    case 0x112: return I2F64();
    case 0x045: return I2FP();
    case 0x104: case 0x110: return F2F();
    case 0x113: return FrndDouble();
    case 0x029: case 0x028: case 0x02b: return DoubleArith();
    case 0x02a: return DoubleSetPred();
    case 0x102: return Fchk();
    case 0x01d: case 0x01e: case 0x01f:
    case 0x09d: case 0x09e: case 0x09f: return PlopSign();
    case 0x097: return Iadd3Wide();
    case 0x038: return I2I();
    case 0x03e: return F2FP();
    case 0x043: return F2IP();
    case 0x039: return I2IP();
    case 0x030: case 0x031: case 0x032: case 0x035: case 0x040: case 0x033: case 0x034:
        return HalfArith();
    case 0x002: {
        const Src s{One(false, false, false)};
        return SetR(x.Rd(), Get(s));
    }
    case 0x007: case 0x087: return Sel();
    case 0x00c: case 0x08c: return Isetp();
    case 0x010: case 0x090: return Iadd3();
    case 0x024: case 0x0a4: return Imad();
    case 0x025: case 0x0a5: return ImadWide();
    case 0x027: return ImadHi();
    case 0x026: return Idp();
    case 0x012: case 0x092: return Lop3();
    case 0x019: case 0x099: return Shf();
    case 0x011: case 0x091: return Lea();
    case 0x017: case 0x085: return Imnmx();
    case 0x013: return Iabs();
    case 0x016: case 0x096: return Prmt();
    case 0x109: case 0x0bf: return Popc();
    case 0x100: case 0x0bd: return Flo();
    case 0x101: case 0x0be: return Brev();
    case 0x01a: case 0x09a: return Sgxt();
    case 0x01b: case 0x09b: return Bmsk();
    case 0x014: case 0x015: return Vabsdiff();
    case 0x124: return Attributes();   // OUT
    default:
        Unsupported();
    }
}

void Translate(Environment& env, IR::Block* block, u32 location_begin, u32 location_end) {
    const u32 slot{location_begin % INST_SIZE};
    if (location_begin < location_end && (slot == LDG_READ_BLOCK || slot == LDG_ZERO_BLOCK)) {
        const u32 pc{location_begin - slot};
        const Instruction insn{env.ReadInstruction(pc), env.ReadInstruction(pc + 8)};
        Visitor visitor{env, *block, pc, insn};
        if (slot == LDG_READ_BLOCK) visitor.Memory();
        else visitor.ZeroLdg();
        return;
    }
    for (u32 pc = location_begin; pc < location_end; pc += INST_SIZE) {
        const Instruction insn{env.ReadInstruction(pc), env.ReadInstruction(pc + 8)};
        if (insn.Never() || pc == entry_nop_pc) {   // (the entry NOP: control_flow.cpp)
            continue;
        }
        Visitor{env, *block, pc, insn}.Translate();
    }
}

} // namespace Shader::Ampere
