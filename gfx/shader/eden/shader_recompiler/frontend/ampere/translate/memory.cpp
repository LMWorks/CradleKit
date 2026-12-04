// SPDX-License-Identifier: GPL-3.0-or-later
// (cradlekit) Ampere memory instructions: LDG / STG, RED / ATOMG, LDL / STL, LDS / STS, ATOMS, MEMBAR, ERRBAR, BAR.
// Encodings: nxnative's Ryujinx InstEmitAmpereMem.cs (AGlobalAddress, ALdg, AStg, ARed, AAtomg, AAtomgCas,
// ALocalAddress, AStride, ALdLocalShared, AStLocalShared, AAtoms, AAtomsCas, AMembar, ABar; MIT), Mesa NAK
// sm70_encode.rs (MIT), Grapnel's lowering (lower_to_maxwell.h: the operation numbers as Maxwell's, MEMBAR's scopes, the
// .STRONG.GPU load's fences). Semantics: Eden's Maxwell LDG / STG / RED / ATOM / LDL / STL / LDS / STS / ATOMS /
// MEMBAR / BAR (frontend/maxwell/translate/impl). A global address is built as Eden's global memory pass expects it:
// PackUint2x32 of the low and high words (a carry between them), plus a 64-bit immediate offset.
#include <cstdlib>
#include <cstring>

#include "shader_recompiler/frontend/ampere/translate/visitor.h"

namespace Shader::Ampere {
namespace {

bool EnvOn(const char* name) {
    const char* v = std::getenv(name);
    return v && *v && std::strcmp(v, "0") != 0;
}

// Shared accesses with only an immediate offset have the same address in every lane.
bool DisjointSharedAccesses(const Instruction& store, const Instruction& load) {
    if (store.Ra() != RZ || load.Ra() != RZ || (store.Bit(91) && store.Bits(64, 6) != URZ) ||
        (load.Bit(91) && load.Bits(32, 6) != URZ)) {
        return false;
    }
    constexpr u32 bytes[]{1, 1, 2, 2, 4, 8, 16};
    const u32 st_size = store.Bits(73, 3), ld_size = load.Bits(73, 3);
    if (st_size >= 7 || ld_size >= 7) return false;
    const s64 st = store.SBits(40, 24), ld = load.SBits(40, 24);
    return st + bytes[st_size] <= ld || ld + bytes[ld_size] <= st;
}

struct Global {
    IR::U32 lo, hi;
    s64 offset;
};

IR::U64 Address(IR::IREmitter& ir, const Global& g, s64 extra = 0) {
    const IR::U64 base{ir.PackUint2x32(ir.CompositeConstruct(g.lo, g.hi))};
    const s64 offset{g.offset + extra};
    return offset == 0 ? base : IR::U64{ir.IAdd(base, ir.Imm64(static_cast<u64>(offset)))};
}

} // Anonymous namespace

namespace {

// The 64-bit address of a global access: Ra (a pair with ra_pair_bit in the uniform form, bit 72 in the register
// form, else 32 bits) plus a uniform register (pair with bit 72) at ur_lo in the uniform form (bit 91) unless
// desc_bit says it is a memory descriptor (desc[UR][Ra.64]), plus the signed offset (40-63)
Global GlobalAddress(Visitor& v, u32 ra_pair_bit, u32 ur_lo, u32 desc_bit) {
    IR::IREmitter& ir{v.ir};
    const Instruction& x{v.x};
    const bool uniform_form{x.Bit(91)};
    const bool ra_pair{uniform_form ? x.Bit(ra_pair_bit) : x.Bit(72)};
    const u32 ra{x.Ra()};
    IR::U32 lo{v.R(ra)};
    IR::U32 hi{ra_pair && ra != RZ ? v.R(ra + 1) : ir.Imm32(0u)};
    if (uniform_form && !x.Bit(desc_bit)) {
        const u32 ur{x.Bits(ur_lo, 6)};
        if (ur != URZ) {
            const IR::U32 ulo{v.UR(ur)};
            const IR::U32 uhi{x.Bit(72) ? v.UR(ur + 1) : ir.Imm32(0u)};
            if (ra == RZ) {
                lo = ulo;
                hi = uhi;
            } else {
                const IR::U32 sum{ir.IAdd(ulo, lo)};
                const IR::U32 carry{ir.Select(ir.ILessThan(sum, ulo, false), ir.Imm32(1u), ir.Imm32(0u))};
                hi = ir.IAdd(ir.IAdd(uhi, hi), carry);
                lo = sum;
            }
        }
    }
    return Global{lo, hi, x.SBits(40, 24)};
}

} // Anonymous namespace

void Visitor::Memory() {
    const u32 op{x.Opcode()};
    switch (op) {
    case 0x381:
    case 0x981: {   // LDG Rd, [Ra + UR + offset]: size 73-75 (U8 S8 U16 S16 32 64 128); the uniform form loads only
                    // where its predicate (64-66 as 7 - P, 67 inverts) holds and is zero elsewhere
        const u32 size{x.Bits(73, 3)};
        if (size > 6) {
            Fail("LDG size");
        }
        const Global g{GlobalAddress(*this, 90, 32, 76)};
        const IR::U64 address{Address(ir, g)};
        const bool strong{op == 0x981 && x.Bit(78)};
        // (the load's own predicate: the words where it holds, zero elsewhere; all of them read before any is written,
        // the destination may be the address register)
        const bool predicated{op == 0x981 && (7 - x.Bits(64, 3) != PT || x.Bit(67))};
        const IR::U1 load_pred{predicated ? P(7 - x.Bits(64, 3), x.Bit(67)) : ir.Imm1(true)};
        const auto keep = [&](const IR::U32& v) {
            return predicated ? IR::U32{ir.Select(load_pred, v, ir.Imm32(0u))} : v;
        };
        if (strong) {
            ir.DeviceMemoryBarrier();
        }
        const u32 rd{x.Rd()};
        IR::U32 words[4];
        u32 count{1};
        switch (size) {
        case 0: words[0] = ir.LoadGlobalU8(address); break;
        case 1: words[0] = ir.LoadGlobalS8(address); break;
        case 2: words[0] = ir.LoadGlobalU16(address); break;
        case 3: words[0] = ir.LoadGlobalS16(address); break;
        case 4: words[0] = ir.LoadGlobal32(address); break;
        case 5: {
            const IR::Value vector{ir.LoadGlobal64(address)};
            count = 2;
            for (u32 i = 0; i < 2; ++i) words[i] = IR::U32{ir.CompositeExtract(vector, i)};
            break;
        }
        default: {
            const IR::Value vector{ir.LoadGlobal128(address)};
            count = 4;
            for (u32 i = 0; i < 4; ++i) words[i] = IR::U32{ir.CompositeExtract(vector, i)};
            break;
        }
        }
        for (u32 i = 0; i < count && rd != RZ; ++i) {
            SetR(rd + i, keep(words[i]));
        }
        if (strong) {
            ir.DeviceMemoryBarrier();
        }
        return;
    }
    case 0x386:
    case 0x986: {   // STG [Ra + UR + offset], Rb: UR at 64 in the uniform form
        const u32 size{x.Bits(73, 3)};
        if (size > 6) {
            Fail("STG size");
        }
        const Global g{GlobalAddress(*this, 90, 64, 76)};
        const IR::U64 address{Address(ir, g)};
        const u32 rb{x.Rb()};
        const bool strong{op == 0x986 && x.Bit(78)};
        const auto data = [&](u32 i) { return rb == RZ ? ir.Imm32(0u) : R(rb + i); };
        if (strong) {
            ir.DeviceMemoryBarrier();
        }
        switch (size) {
        case 0: ir.WriteGlobalU8(address, data(0)); break;
        case 1: ir.WriteGlobalS8(address, data(0)); break;
        case 2: ir.WriteGlobalU16(address, data(0)); break;
        case 3: ir.WriteGlobalS16(address, data(0)); break;
        case 4: ir.WriteGlobal32(address, data(0)); break;
        case 5: ir.WriteGlobal64(address, ir.CompositeConstruct(data(0), data(1))); break;
        default: ir.WriteGlobal128(address, ir.CompositeConstruct(data(0), data(1), data(2), data(3))); break;
        }
        if (strong) {
            ir.DeviceMemoryBarrier();
        }
        return;
    }
    case 0x98e:     // RED [Ra + UR + offset], Rb: type 73-75 (U32 S32 U64 F32 ...), operation 87-89
    case 0x9a8:
    case 0x3a8: {   // ATOMG Rd, [Ra + UR + offset], Rb: operation 87-90 (ADD MIN MAX INC DEC AND OR XOR EXCH)
        const bool red{op == 0x98e};
        const Global g{GlobalAddress(*this, red ? 90 : 70, 64, 71)};
        const IR::U64 address{Address(ir, g)};
        const u32 type{x.Bits(73, 3)};
        const u32 operation{red ? x.Bits(87, 3) : x.Bits(87, 4)};
        const u32 rb{x.Rb()};
        IR::Value result;
        if (type == 2 || type == 5) {   // 64 bits
            const IR::U64 value{ir.PackUint2x32(ir.CompositeConstruct(R(rb), rb == RZ ? ir.Imm32(0u) : R(rb + 1)))};
            const bool is_signed{type == 5};
            switch (operation) {
            case 0: result = ir.GlobalAtomicIAdd(address, value); break;
            case 1: result = ir.GlobalAtomicIMin(address, value, is_signed); break;
            case 2: result = ir.GlobalAtomicIMax(address, value, is_signed); break;
            case 5: result = ir.GlobalAtomicAnd(address, value); break;
            case 6: result = ir.GlobalAtomicOr(address, value); break;
            case 7: result = ir.GlobalAtomicXor(address, value); break;
            case 8: result = ir.GlobalAtomicExchange(address, value); break;
            default: Fail("64-bit global atomic operation");
            }
            if (!red && x.Rd() != RZ) {
                const IR::Value pair{ir.UnpackUint2x32(IR::U64{result})};
                SetR(x.Rd(), IR::U32{ir.CompositeExtract(pair, 0)});
                SetR(x.Rd() + 1, IR::U32{ir.CompositeExtract(pair, 1)});
            }
            return;
        }
        if (type == 3) {   // F32 add (.FTZ.RN, as Eden's Maxwell ATOM)
            if (operation != 0) {
                Fail("float global atomic operation");
            }
            result = ir.GlobalAtomicF32Add(address, ir.BitCast<IR::F32>(R(rb)), IR::FpControl{.rounding = IR::FpRounding::RN, .fmz_mode = IR::FmzMode::FTZ});
            if (!red) SetR(x.Rd(), ir.BitCast<IR::U32>(IR::F32{result}));
            return;
        }
        if (type == 4) {   // F16x2 add, min, max
            const IR::Value pair{ir.UnpackFloat2x16(R(rb))};
            const IR::FpControl control{.rounding = IR::FpRounding::RN};
            switch (operation) {
            case 0: result = ir.GlobalAtomicF16x2Add(address, pair, control); break;
            case 1: result = ir.GlobalAtomicF16x2Min(address, pair, control); break;
            case 2: result = ir.GlobalAtomicF16x2Max(address, pair, control); break;
            default: Fail("half pair global atomic operation");
            }
            if (!red) SetR(x.Rd(), IR::U32{result});
            return;
        }
        if (type > 1) {
            Fail("global atomic type");
        }
        const bool is_signed{type == 1};
        const IR::U32 value{R(rb)};
        switch (operation) {
        case 0: result = ir.GlobalAtomicIAdd(address, value); break;
        case 1: result = ir.GlobalAtomicIMin(address, value, is_signed); break;
        case 2: result = ir.GlobalAtomicIMax(address, value, is_signed); break;
        case 3: result = ir.GlobalAtomicInc(address, value); break;
        case 4: result = ir.GlobalAtomicDec(address, value); break;
        case 5: result = ir.GlobalAtomicAnd(address, value); break;
        case 6: result = ir.GlobalAtomicOr(address, value); break;
        case 7: result = ir.GlobalAtomicXor(address, value); break;
        case 8: result = ir.GlobalAtomicExchange(address, value); break;
        default: Fail("global atomic operation");
        }
        if (!red) {
            SetR(x.Rd(), IR::U32{result});
        }
        return;
    }
    case 0x3a9: {   // ATOMG.CAS Rd, [Ra + offset], Rb (expected), Rc (new value): 32 bits
        if (x.Bits(73, 3) != 0) {
            Fail("ATOMG.CAS size");
        }
        const Global g{GlobalAddress(*this, 70, 64, 71)};
        SetR(x.Rd(), ir.GlobalAtomicCompareExchange(Address(ir, g), R(x.Rb()), R(x.Rc())));
        return;
    }
    case 0x983:
    case 0x984:
    case 0x387:
    case 0x987:
    case 0x388:
    case 0x988:
        break;
    case 0x38c:
    case 0x98c:
    case 0x38d:
    case 0xf8c: {   // ATOMS Rd, [Ra + UR + offset], Rb (operation 87-90, signed 73; 0x98c: UR at 64 with bit 91, NAK's
                    // OpAtom); CAS (0x38d) Rb expected, Rc new
        const bool popc_inc{op == 0xf8c};
        if (popc_inc ? (x.Bits(87, 4) != 10 || !x.Bit(91) || x.Rd() != RZ) : (x.Bit(91) != (op == 0x98c))) {
            Fail("ATOMS form");
        }
        IR::U32 addr{x.Ra() == RZ ? ir.Imm32(0u) : R(x.Ra())};
        if (x.Ra() != RZ && x.Bits(78, 2) != 0) {
            addr = ir.ShiftLeftLogical(addr, ir.Imm32(x.Bits(78, 2) + 1));
        }
        if (op == 0x98c && x.Bits(64, 6) != URZ) {
            addr = ir.IAdd(addr, UR(x.Bits(64, 6)));
        }
        const IR::U32 offset{ir.IAdd(addr, ir.Imm32(static_cast<s32>(x.SBits(40, 24))))};
        if (popc_inc) {
            static_cast<void>(ir.SharedAtomicIAdd(offset, ir.Imm32(1u)));
            return;
        }
        if (x.Bits(73, 3) == 2 && x.Bits(87, 4) == 8 && op != 0x38d) {   // ATOMS.EXCH.64: the pair Rb, Rb + 1 to Rd, Rd + 1
            const u32 rb{x.Rb()};
            const IR::U64 value{ir.PackUint2x32(ir.CompositeConstruct(R(rb), rb == RZ ? ir.Imm32(0u) : R(rb + 1)))};
            const IR::Value old{ir.UnpackUint2x32(IR::U64{ir.SharedAtomicExchange(offset, value)})};
            if (x.Rd() != RZ) {
                SetR(x.Rd(), IR::U32{ir.CompositeExtract(old, 0)});
                SetR(x.Rd() + 1, IR::U32{ir.CompositeExtract(old, 1)});
            }
            return;
        }
        if (op == 0x38d && x.Bits(73, 3) == 2) {
            // ATOMS.CAS.64 Rd, [a], Rb (the expected pair), Rc (the new pair): the old pair, or with .CAST (87) 1 / 0 as
            // a pair (.SPIN, 88, as .CAST). CUDA probes on Ada: ptxas writes every 64-bit shared atomic as a loop of
            // these; ATOMS.ADD / MIN / MAX / AND / OR / XOR .64 are illegal instructions there (refused below)
            const auto pair = [&](u32 r) {
                return IR::U64{ir.PackUint2x32(ir.CompositeConstruct(r == RZ ? ir.Imm32(0u) : R(r), r == RZ ? ir.Imm32(0u) : R(r + 1)))};
            };
            const IR::U64 expected{pair(x.Rb())};
            const IR::U64 old{ir.SharedAtomic64(offset, pair(x.Rc()), expected, IR::Atomic64Op::CompareExchange)};
            if (x.Rd() != RZ) {
                if (x.Bit(87)) {
                    SetR(x.Rd(), IR::U32{ir.Select(ir.IEqual(old, expected), ir.Imm32(1u), ir.Imm32(0u))});
                    SetR(x.Rd() + 1, ir.Imm32(0u));
                } else {
                    const IR::Value p{ir.UnpackUint2x32(old)};
                    SetR(x.Rd(), IR::U32{ir.CompositeExtract(p, 0)});
                    SetR(x.Rd() + 1, IR::U32{ir.CompositeExtract(p, 1)});
                }
            }
            return;
        }
        if (x.Bits(73, 3) > 1) {   // (the other 64-bit shared atomics: illegal instructions on Ada, as above)
            Fail("ATOMS size");
        }
        if (op == 0x38d) {
            // CAS Rd, [a], Rb (expected, 32-39), Rc (the new value, 64-71): the old word (NAK's OpAtom CmpExch with
            // separate sources); .CAST (87) 1 where the swap happened instead, 0 elsewhere
            if (x.Bits(73, 3) > 1) {
                Fail("ATOMS.CAS size");
            }
            const IR::U32 expected{R(x.Rb())};
            const IR::U32 old{ir.SharedAtomicCompareExchange(offset, expected, R(x.Rc()))};
            SetR(x.Rd(), x.Bit(87) ? IR::U32{ir.Select(ir.IEqual(old, expected), ir.Imm32(1u), ir.Imm32(0u))} : old);
            return;
        }
        const bool is_signed{x.Bit(73)};
        const IR::U32 value{R(x.Rb())};
        IR::U32 result;
        switch (x.Bits(87, 4)) {
        case 0: result = ir.SharedAtomicIAdd(offset, value); break;
        case 1: result = ir.SharedAtomicIMin(offset, value, is_signed); break;
        case 2: result = ir.SharedAtomicIMax(offset, value, is_signed); break;
        case 3: result = ir.SharedAtomicInc(offset, value); break;
        case 4: result = ir.SharedAtomicDec(offset, value); break;
        case 5: result = ir.SharedAtomicAnd(offset, value); break;
        case 6: result = ir.SharedAtomicOr(offset, value); break;
        case 7: result = ir.SharedAtomicXor(offset, value); break;
        case 8: result = IR::U32{ir.SharedAtomicExchange(offset, value)}; break;
        default: Fail("shared atomic operation");
        }
        SetR(x.Rd(), result);
        return;
    }
    case 0x992: {   // MEMBAR: 76-78 the scope (0 CTA, 2 GPU, 3 SYS, 5 ...): within the workgroup or the device
        if (x.Bits(76, 3) == 0) {
            ir.WorkgroupMemoryBarrier();
        } else {
            ir.DeviceMemoryBarrier();
        }
        return;
    }
    case 0x9ab:   // ERRBAR: earlier memory operations' errors reported; on the host a device barrier, as the lowering's
        ir.DeviceMemoryBarrier();
        return;
    case 0xb1d: {   // BAR.SYNC 0 (bit 80 .DEFER_BLOCKING), the whole workgroup
        if (x.Bits(77, 3) != 0 && x.Bits(77, 3) != 4) {
            Fail("BAR mode");
        }
        ir.Barrier();
        return;
    }
    default:
        Unsupported();
    }

    // Local and shared memory: [Ra * stride (78-79: 1, 4, 8, 16 bytes) + UR (with bit 91; at 32 for loads, 64 for
    // stores) + offset (40-63)], size 73-75 as LDG's
    const bool load{op == 0x983 || op == 0x984};
    const bool local{op == 0x983 || op == 0x387 || op == 0x987};
    const u32 size{x.Bits(73, 3)};
    if (size > 6) {
        Fail("local or shared memory size");
    }
    IR::U32 addr{x.Ra() == RZ ? ir.Imm32(0u) : R(x.Ra())};
    if (x.Ra() != RZ && x.Bits(78, 2) != 0) {
        addr = ir.ShiftLeftLogical(addr, ir.Imm32(x.Bits(78, 2) + 1));
    }
    if (x.Bit(91)) {
        const u32 ur{x.Bits(load ? 32 : 64, 6)};
        if (ur != URZ) {
            addr = ir.IAdd(addr, UR(ur));
        }
    }
    const IR::U32 offset{ir.IAdd(addr, ir.Imm32(static_cast<s32>(x.SBits(40, 24))))};
    const u32 words{size == 6 ? 4u : size == 5 ? 2u : 1u};
    const u32 reg{load ? x.Rd() : x.Rb()};
    if (local) {
        const IR::U32 word_offset{ir.ShiftRightLogical(offset, ir.Imm32(2u))};
        const IR::U32 local_size{ir.Imm32(env.LocalMemorySize())};
        if (load) {
            const auto read = [&](const IR::U32& wo, const IR::U32& o) {
                return IR::U32{ir.Select(ir.ILessThan(o, local_size, false), ir.LoadLocal(wo), ir.Imm32(0u))};
            };
            const IR::U32 word{read(word_offset, offset)};
            if (size < 4) {
                const u32 bits{size < 2 ? 8u : 16u};
                const IR::U32 bit{ir.BitwiseAnd(ir.ShiftLeftLogical(offset, ir.Imm32(3u)), ir.Imm32(bits == 8 ? 24u : 16u))};
                SetR(reg, ir.BitFieldExtract(word, bit, ir.Imm32(bits), (size & 1) != 0));
                return;
            }
            SetR(reg, word);
            for (u32 i = 1; i < words && reg != RZ; ++i) {
                SetR(reg + i, read(ir.IAdd(word_offset, ir.Imm32(i)), ir.IAdd(offset, ir.Imm32(i * 4))));
            }
            return;
        }
        if (offset.IsImmediate() && offset.U32() >= env.LocalMemorySize()) {
            return;   // (past the program's local memory: dropped, as Eden's STL)
        }
        const auto data = [&](u32 i) { return reg == RZ ? ir.Imm32(0u) : R(reg + i); };
        if (size < 4) {
            const u32 bits{size < 2 ? 8u : 16u};
            const IR::U32 bit{ir.BitwiseAnd(ir.ShiftLeftLogical(offset, ir.Imm32(3u)), ir.Imm32(bits == 8 ? 24u : 16u))};
            ir.WriteLocal(word_offset, ir.BitFieldInsert(ir.LoadLocal(word_offset), data(0), bit, ir.Imm32(bits)));
            return;
        }
        for (u32 i = 0; i < words; ++i) {
            ir.WriteLocal(i == 0 ? word_offset : IR::U32{ir.IAdd(word_offset, ir.Imm32(i))}, data(i));
        }
        return;
    }
    const int bit_size{size < 2 ? 8 : size < 4 ? 16 : size == 4 ? 32 : size == 5 ? 64 : 128};
    if (load) {
        // A warp's store to shared memory (STS) read back by another of its lanes with no barrier between: the console
        // runs a warp's shared memory accesses in order, Vulkan orders another lane's store and this lane's load only
        // through a barrier (OoT's gameplay network, Longshot issue 2455). As Grapnel's lowering: a subgroup barrier
        // before an unguarded LDS that a STS precedes with no BAR or such LDS between. RX_VK_SHARED_NO_LDS_BARRIER=1: none
        static const bool lds_barrier{!EnvOn("RX_VK_SHARED_NO_LDS_BARRIER")};
        if (lds_barrier && op == 0x984 && x.Always()) {
            for (u32 at = pc, n = 0; at >= INST_SIZE && n < 4096; ++n) {
                at -= INST_SIZE;
                Instruction w;
                try {
                    w = Instruction{env.ReadInstruction(at), env.ReadInstruction(at + 8)};
                } catch (...) {
                    break;
                }
                const u32 wop{w.Opcode()};
                if (wop == 0xb1d || (wop == 0x984 && w.Always())) {
                    break;
                }
                if (wop == 0x388 && !DisjointSharedAccesses(w, x)) {
                    ir.ImplicitSharedLoadBarrier();
                    break;
                }
            }
        }
        const IR::Value value{ir.LoadShared(bit_size, size < 4 && (size & 1) != 0, offset)};
        if (bit_size <= 32) {
            SetR(reg, IR::U32{value});
        } else {
            for (u32 i = 0; i < words && reg != RZ; ++i) SetR(reg + i, IR::U32{ir.CompositeExtract(value, i)});
        }
        return;
    }
    const auto data = [&](u32 i) { return reg == RZ ? ir.Imm32(0u) : R(reg + i); };
    switch (words) {
    case 1: ir.WriteShared(bit_size, offset, data(0)); break;
    case 2: ir.WriteShared(64, offset, ir.CompositeConstruct(data(0), data(1))); break;
    default: ir.WriteShared(128, offset, ir.CompositeConstruct(data(0), data(1), data(2), data(3))); break;
    }
}

} // namespace Shader::Ampere
