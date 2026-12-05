// SPDX-License-Identifier: GPL-3.0-or-later
// (cradlekit) The native Ampere translator: one instruction at a time into Eden's IR. Operands, registers and
// predicates here; the instructions by family in the files beside this one. The guard predicate is the control flow
// analysis's (control_flow.cpp): an instruction translated here runs.
//
// Operand layout (nxnative's Ryujinx InstEmitAmpere.cs AAluSrcs, after Mesa NAK's sm70_encode.rs; MIT): A is the
// register at 24 (float neg 72, abs 73); by the form (bits 9-11) B and C are
//   1  B = R(32) (neg 63, abs 62)   C = R(64) (neg 75, abs 74)
//   2  B = R(64)                    C = imm32 (32-63)
//   3  B = R(64)                    C = c[54-58][38-53] (neg 63, abs 62; bindless cx[UR(32)] with bit 91)
//   4  B = imm32                    C = R(64)
//   5  B = cbuf                     C = R(64)
//   6  B = UR(32)                   C = R(64)
//   7  B = R(64)                    C = UR(32)
// The uniform datapath's ALU forms are 1, 2 and 4 with uniform registers (6 bits) in every register field.
#pragma once

#include <array>
#include <string_view>
#include <vector>

#include "shader_recompiler/environment.h"
#include "shader_recompiler/exception.h"
#include "shader_recompiler/frontend/ampere/decode.h"
#include "shader_recompiler/frontend/ir/basic_block.h"
#include "shader_recompiler/frontend/ir/ir_emitter.h"

namespace Shader::Ampere {

enum class SrcKind { Reg, UReg, Imm, Cbuf, BindlessCbuf };

struct Src {
    SrcKind kind{SrcKind::Reg};
    u32 value{RZ};   // register, immediate, or constant buffer byte offset
    u32 bank{};      // the constant buffer, or (BindlessCbuf) the uniform register pair holding its handle
    bool neg{};
    bool abs{};

    [[nodiscard]] Src Mods(bool neg_, bool abs_) const {
        Src s{*this};
        s.neg = neg_;
        s.abs = abs_;
        return s;
    }
    [[nodiscard]] bool IsZero() const {
        return (kind == SrcKind::Reg && value == RZ) || (kind == SrcKind::UReg && value == URZ) ||
               (kind == SrcKind::Imm && value == 0);
    }
};

class Visitor {
public:
    Visitor(Environment& env_, IR::Block& block, u32 pc_, const Instruction& insn_)
        : env{env_}, ir{block}, pc{pc_}, x{insn_} {}

    Environment& env;
    IR::IREmitter ir;
    u32 pc;          // the instruction's byte offset in the code
    Instruction x;

    [[noreturn]] void Fail(std::string_view what) const;
    [[noreturn]] void Unsupported() const;

    // ---- registers and predicates
    [[nodiscard]] IR::U32 R(u32 reg);
    void SetR(u32 reg, const IR::U32& value);
    [[nodiscard]] IR::F32 RF(u32 reg) {
        return ir.BitCast<IR::F32>(R(reg));
    }
    void SetRF(u32 reg, const IR::F32& value) {
        SetR(reg, ir.BitCast<IR::U32>(value));
    }
    [[nodiscard]] IR::U32 UR(u32 reg);
    void SetUR(u32 reg, const IR::U32& value);
    // A register of either file: uniform when the instruction runs on the uniform datapath
    [[nodiscard]] IR::U32 Reg(u32 reg, bool uniform) {
        return uniform ? UR(reg) : R(reg);
    }
    void SetReg(u32 reg, const IR::U32& value, bool uniform) {
        uniform ? SetUR(reg, value) : SetR(reg, value);
    }
    [[nodiscard]] u32 Zero(bool uniform) const {
        return uniform ? URZ : RZ;
    }
    // A predicate: index (7 the true one) and the negation bit
    [[nodiscard]] IR::U1 P(u32 index, bool negated, bool uniform = false);
    void SetP(u32 index, const IR::U1& value, bool uniform = false);
    // A predicate source as 3 bits at lo and the not bit at not_bit
    [[nodiscard]] IR::U1 PredAt(u32 lo, u32 not_bit, bool uniform = false) {
        return P(x.Bits(lo, 3), x.Bit(not_bit), uniform);
    }
    [[nodiscard]] bool PredAtIsTrue(u32 lo, u32 not_bit) const {
        return x.Bits(lo, 3) == PT && !x.Bit(not_bit);
    }

    // ---- operands
    struct Srcs {
        Src a, b, c;
    };
    // A, B and C by the form; float modifiers where neg / abs (integer operations use those bits for other fields)
    [[nodiscard]] Srcs AluSrcs(bool uniform, bool neg = true, bool abs = true);
    // The second source of a two-source operation: B in forms 1, 4, 5, 6; C in forms 2, 3, 7
    [[nodiscard]] std::pair<Src, Src> Second(bool uniform, bool neg = true, bool abs = true);
    // The only source of a one-source operation (the B slot)
    [[nodiscard]] Src One(bool uniform, bool neg = true, bool abs = true) {
        return AluSrcs(uniform, neg, abs).b;
    }
    [[nodiscard]] bool SecondInB() const {
        const u32 f{x.Form()};
        return f == 1 || f == 4 || f == 5 || f == 6;
    }
    [[nodiscard]] Src CbufOperand(bool neg, bool abs);
    // The operand's 32 bits, modifiers not applied
    [[nodiscard]] IR::U32 Get(const Src& s);
    // The upper word of a 64-bit operand pair
    [[nodiscard]] IR::U32 GetHigh(const Src& s);
    [[nodiscard]] IR::F32 GetF(const Src& s) {
        return ir.FPAbsNeg(ir.BitCast<IR::F32>(Get(s)), s.abs, s.neg);
    }
    // An integer operand: negation as two's complement, no absolute value
    [[nodiscard]] IR::U32 GetI(const Src& s);
    // A double operand (a register pair; an immediate is the double's high word), its modifiers applied
    [[nodiscard]] IR::F64 GetD(const Src& s);
    void SetD(u32 reg, const IR::F64& value);
    [[nodiscard]] IR::F64 PropagateNan(IR::F64 value, const std::vector<IR::F64>& operands);
    // Refuses the instruction on a host without double precision
    void RequireFloat64(std::string_view what) const;

    // ---- constant buffers
    // NVN 2 banks as the translator's reflection names them: 0-17 as they are; the push blocks as 17, block b at
    // b * 0x100 (BankBase): 24 is block 0 (the graphics stages' push constants, which the console's driver leaves
    // unbound where a program reads it unasked), and graphics stage i's buffer bank 25 + i is block 1 + i, the entries
    // the game pushes for that stage (nxnative shaders.md "NVN2 graphics stages' buffer banks (c[25] to c[29]) are
    // push blocks": vertex 0, hull or mesh 1, domain 2, geometry 3, pixel 4); others past 17 are refused
    [[nodiscard]] u32 Bank(u32 bank) const;
    [[nodiscard]] u32 BankBase(u32 bank) const;
    [[nodiscard]] IR::U32 Cbuf(u32 bank, u32 byte_offset);
    // cx[UR][index + offset]: the bindless constant buffer whose 64-bit handle a uniform register pair holds
    // (bits 0-44 the address >> 4), read from global memory (Ryujinx's ABindlessConstant)
    [[nodiscard]] IR::U32 BindlessCbuf(u32 ureg, const IR::U32& index, s32 offset);

    // ---- the families (one file each)
    void Translate();
    void FloatArith();   // FADD FMUL FFMA FMNMX FSET FSETP FSEL MUFU FRND FSWZADD
    void Conversion();   // F2I I2F I2FP F2F F2FP F2IP
    void HalfArith();    // HADD2 HMUL2 HFMA2 HMNMX2 HSET2 HSETP2
    void IntArith();     // IADD3 IMAD IMAD.WIDE IMAD.HI IDP LOP3 SHF LEA IMNMX IABS PRMT POPC FLO BREV SGXT BMSK ISETP SEL
    void Moves();        // MOV UMOV R2UR CS2R S2R S2UR LDC ULDC P2R R2P PLOP3 UP2UR VOTE SHFL ...
    void ZeroLdg();
    void Memory();       // LDG STG LDS STS LDL STL ATOMG ATOMS RED MEMBAR BAR ...
    void Attributes();   // IPA ALD AST OUT ISBERD ISBEWR PIXLD ...
    void Textures();     // TEX TLD TLD4 TMML TXD TXQ
    void Surfaces();     // SULD SUST SUATOM SURED
    void Tensor();       // HMMA LDSM MOVM
    void Flow();         // BRX (the variable), the flow instructions' no-ops

    // Families' helpers used across files
    void FloatAdd();
    void FloatMul();
    void FloatFma();
    void FloatMinMax();
    void FloatSet(bool to_predicate);
    void FloatSelect();
    void Mufu();
    void Frnd();
    void Fswzadd();
    void F2I();
    void F2I64();
    void I2F();
    void I2F64();
    void I2FP();
    void F2F();
    void F2FP();
    void F2IP();
    void I2IP();
    void Iadd3();
    void Iadd3Wide();
    void Imad();
    void ImadWide();
    void ImadHi();
    void Idp();
    void Lop3();
    void Shf();
    void Lea();
    void Imnmx();
    void Iabs();
    void Prmt();
    void Popc();
    void Flo();
    void Brev();
    void Sgxt();
    void Bmsk();
    void Isetp();
    void Sel();
    void Vabsdiff();
    void PlopSign();
    void I2I();
    void Bf16Arith();
    void Hmnmx2();
    void HmmaPerLane(u32 k, bool f32, u32 type);
    void Imma();
    void DoubleArith();
    void DoubleSetPred();
    void FrndDouble();
    void Fchk();
    void CallAbs();
    void Ldc();
    void Uldc();
    void SetPredPair(const IR::U1& r0, const IR::U1& r1, bool uniform);
};

// A float to a half's bits with a directed rounding (1 RM, 2 RP, 3 RZ), on the bits (conversion.cpp)
[[nodiscard]] IR::U32 F32ToF16Directed(IR::IREmitter& ir, const IR::F32& f, u32 rnd);

// Shared semantics (Eden's Maxwell common_funcs, named by Ampere's field values, which are Maxwell's)
[[nodiscard]] IR::U1 IntCompare(IR::IREmitter& ir, const IR::U32& a, const IR::U32& b, u32 op, bool is_signed);
[[nodiscard]] IR::U1 FloatCompare(IR::IREmitter& ir, const IR::F16F32F64& a, const IR::F16F32F64& b, u32 op,
                                  IR::FpControl control = {});
[[nodiscard]] IR::U1 PredCombine(IR::IREmitter& ir, const IR::U1& a, const IR::U1& b, u32 bop);
[[nodiscard]] IR::U1 PredLut(IR::IREmitter& ir, const IR::U1& a, const IR::U1& b, const IR::U1& c, u32 lut);

} // namespace Shader::Ampere
