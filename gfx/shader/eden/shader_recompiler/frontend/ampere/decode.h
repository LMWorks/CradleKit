// SPDX-License-Identifier: GPL-3.0-or-later
// (cradlekit) Ampere (SM86, NVN 2) machine code as the native front end reads it: 128-bit instructions with no
// scheduling words, the opcode in bits 0-11, the guard predicate in 12-15.
//
// Field positions: Mesa NAK's sm70_encode.rs (MIT) as nxnative's patched Ryujinx decodes them
// (Decoders/AmpereOp.cs, Instructions/InstEmitAmpere*.cs; MIT), checked against Orbitals' open SM86 decode table
// (sm86/decode/sm86_open.json) and the Ampere -> Maxwell lowering this front end replaced (Grapnel's
// frontend/ampere/lower_to_maxwell.h). Each instruction's file names what it took from where.
#pragma once

#include "common/common_types.h"

namespace Shader::Ampere {

constexpr u32 INST_SIZE = 16;
// Synthetic blocks within an LDG instruction's slot, in control-flow order.
constexpr u32 LDG_PREDICATE_BLOCK = 4, LDG_READ_BLOCK = 8, LDG_ZERO_BLOCK = 12;
constexpr u32 RZ = 255;    // the zero GPR
constexpr u32 URZ = 63;    // the zero uniform register
constexpr u32 PT = 7;      // the true predicate (and UPT)

struct Instruction {
    u64 lo{};
    u64 hi{};

    // Bits [at, at + count), count at most 32
    [[nodiscard]] constexpr u32 Bits(u32 at, u32 count) const noexcept {
        u64 v;
        if (at >= 64) {
            v = hi >> (at - 64);
        } else if (at + count <= 64) {
            v = lo >> at;
        } else {
            v = (lo >> at) | (hi << (64 - at));
        }
        return static_cast<u32>(v & ((u64{1} << count) - 1));
    }
    // Bits [at, at + count) as a signed number, count at most 48
    [[nodiscard]] constexpr s64 SBits(u32 at, u32 count) const noexcept {
        u64 v;
        if (at >= 64) {
            v = hi >> (at - 64);
        } else if (at + count <= 64) {
            v = lo >> at;
        } else {
            v = (lo >> at) | (hi << (64 - at));
        }
        v &= (u64{1} << count) - 1;
        if (v >> (count - 1)) v |= ~((u64{1} << count) - 1);
        return static_cast<s64>(v);
    }
    [[nodiscard]] constexpr bool Bit(u32 at) const noexcept {
        return Bits(at, 1) != 0;
    }
    [[nodiscard]] constexpr u32 Opcode() const noexcept {
        return static_cast<u32>(lo & 0xfff);
    }
    // The ALU operand form (bits 9-11): 1 R-R, 2 R-imm (C slot), 3 R-cbuf (C slot), 4 imm, 5 cbuf, 6 UR, 7 UR (C slot)
    [[nodiscard]] constexpr u32 Form() const noexcept {
        return Bits(9, 3);
    }
    [[nodiscard]] constexpr u32 Guard() const noexcept {
        return Bits(12, 3);
    }
    [[nodiscard]] constexpr bool GuardNegated() const noexcept {
        return Bit(15);
    }
    // @!PT: never runs (the compiler's padding)
    [[nodiscard]] constexpr bool Never() const noexcept {
        return Bits(12, 4) == 15;
    }
    [[nodiscard]] constexpr bool Always() const noexcept {
        return Bits(12, 4) == 7;
    }
    // Both SM86 LDG forms use the same Pnz field, with zero encoding PT.
    [[nodiscard]] constexpr bool HasLdgPredicate() const noexcept {
        return (Opcode() == 0x381 || Opcode() == 0x981) && Bits(64, 4) != 0;
    }
    // An immediate transfer names its destinations in the mask. A runtime mask can name any of them.
    [[nodiscard]] constexpr u32 PredicateTransferMask() const noexcept {
        switch (Opcode()) {
        case 0x204: case 0x804: case 0xa04: case 0xc04:   // R2P
        case 0x884: case 0xc84:                          // UR2UP
            return Form() == 4 ? Imm32() & 0x7f : 0x7f;
        default:
            return 0;
        }
    }
    [[nodiscard]] constexpr u32 LdgResultWords() const noexcept {
        const u32 size{Bits(73, 3)};
        return size == 6 ? 4 : size == 5 ? 2 : 1;
    }
    [[nodiscard]] constexpr u32 Rd() const noexcept {
        return Bits(16, 8);
    }
    [[nodiscard]] constexpr u32 Ra() const noexcept {
        return Bits(24, 8);
    }
    [[nodiscard]] constexpr u32 Rb() const noexcept {
        return Bits(32, 8);
    }
    [[nodiscard]] constexpr u32 Rc() const noexcept {
        return Bits(64, 8);
    }
    [[nodiscard]] constexpr u32 Imm32() const noexcept {
        return static_cast<u32>(lo >> 32);
    }
    // BRA, BRX, CALL: the signed offset from the next instruction (bits 34-81, in words)
    [[nodiscard]] constexpr s64 BranchOffset() const noexcept {
        return SBits(34, 48) * 4;
    }
};

// Opcodes the control flow analysis and the translator both name
namespace Op {
constexpr u32 BRA = 0x947, BRX = 0x949, BRXU = 0x958, EXIT = 0x94d, KILL = 0x95b, RET = 0x950, CALL = 0x944;
constexpr u32 BSYNC = 0x941, BREAK = 0x942, BSSY = 0x945, YIELD = 0x946, WARPSYNC = 0x948;
constexpr u32 NOP = 0x918, DEPBAR = 0x91a, ERRBAR = 0x9ab, BMOV_R = 0xf55, BMOV_B = 0xf56;
constexpr u32 LDC = 0xb82, ULDC = 0xab9, ULDC_INDEXED = 0xabb;
} // namespace Op

// Whether the instruction runs on the uniform datapath: its guard (12-15) names a uniform predicate, its register
// fields uniform registers (6 bits). Ryujinx's AmpereTable registrations with uniform: true.
[[nodiscard]] bool IsUniformDatapath(u32 opcode) noexcept;

// Whether the instruction only orders the warp's threads or the memory system's work and does nothing per thread
// (convergence barriers, WARPSYNC, DEPBAR, NOP, YIELD, BMOV of a barrier): nxnative's Ryujinx (AmpereTable) decodes
// them so. Its guard needs no conditional block.
[[nodiscard]] bool IsPerThreadNop(const Instruction& insn) noexcept;

} // namespace Shader::Ampere
