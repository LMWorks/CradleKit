// SPDX-License-Identifier: GPL-3.0-or-later
// (cradlekit) Ampere surface instructions: SULD, SUST, SUATOM, SURED, the handle bound or in a register.
// Encodings: nxnative's Ryujinx InstEmitAmpereMem.cs (ASurfaceHandle, ASurface, ASured, ASuatom, ASuatomCas; MIT) and
// Mesa NAK sm70_encode.rs (OpSuLd, OpSuSt, OpSuAtom: the register forms 0x1ff below the bound ones; MIT): the handle
// as a texture's (40-58) or in Rc (64), the dimension at 61-63 (1D, 1D buffer, 1D array, 2D, 2D array, 3D), the
// formatted forms' channel mask at 72-75 and the binary forms' size at 73-75, the atomics' operation at 87-90 and size
// at 73-75. Semantics: Eden's Maxwell SULD / SUST / SUATOM / SURED (surface_load_store.cpp,
// surface_atomic_operations.cpp).
#include <array>
#include <bit>

#include "shader_recompiler/frontend/ampere/translate/visitor.h"

namespace Shader::Ampere {
namespace {

TextureType TypeOf(const Visitor& v, u32 dim) {
    switch (dim) {
    case 0: return TextureType::Color1D;
    case 1: return TextureType::Buffer;
    case 2: return TextureType::ColorArray1D;
    case 3: return TextureType::Color2D;
    case 4: return TextureType::ColorArray2D;
    case 5: return TextureType::Color3D;
    default: v.Fail("surface dimension");
    }
}

// The coordinates; x_shift turns .BA's x (72: a byte offset, as CUDA writes it) into the texel's
IR::Value Coords(Visitor& v, u32 reg, u32 dim, u32 x_shift = 0) {
    IR::IREmitter& ir{v.ir};
    const auto r = [&](u32 i) {
        const IR::U32 c{reg == RZ ? ir.Imm32(0u) : v.R(reg + i)};
        return i == 0 && x_shift != 0 ? IR::U32{ir.ShiftRightLogical(c, ir.Imm32(x_shift))} : c;
    };
    const auto layer = [&](u32 i) { return ir.BitFieldExtract(r(i), ir.Imm32(0u), ir.Imm32(16u)); };
    switch (dim) {
    case 0:
    case 1: return r(0);
    case 2: return ir.CompositeConstruct(r(0), layer(1));
    case 3: return ir.CompositeConstruct(r(0), r(1));
    case 4: return ir.CompositeConstruct(r(0), r(1), layer(2));
    default: return ir.CompositeConstruct(r(0), r(1), r(2));
    }
}

ImageFormat FormatOf(const Visitor& v, u32 size) {
    switch (size) {
    case 0: return ImageFormat::R8_UINT;
    case 1: return ImageFormat::R8_SINT;
    case 2: return ImageFormat::R16_UINT;
    case 3: return ImageFormat::R16_SINT;
    case 4: return ImageFormat::R32_UINT;
    case 5: return ImageFormat::R32G32_UINT;
    case 6: return ImageFormat::R32G32B32A32_UINT;
    default: v.Fail("surface size");
    }
}

} // Anonymous namespace

void Visitor::Surfaces() {
    u32 op{x.Opcode()};
    const bool in_register{op == 0x998 || op == 0x99a || op == 0x99c || op == 0x99e || op == 0x394 || op == 0x396 ||
                           op == 0x3a0};
    // The handle in a uniform register (40-45; 0xf97 SULD.P, 0xf99 SULD.D, 0xf9b SUST.P, 0xf9d SUST.D, 0xf93 SUATOM,
    // 0xf95 SUATOM.CAS, 0xf9f SURED), as the textures' 0xf6x forms (nvdisasm's operands: the register, then an 8-bit
    // immediate at 46-53, which no compiler output examined sets: refused unless 0); read as the bound forms
    const bool in_uniform{(op & 0xff0) == 0xf90};
    if (in_uniform) {
        if (x.Bits(46, 8) != 0) {
            Fail("surface with a uniform register handle and an immediate");
        }
        static constexpr u32 kBound[16]{0, 0, 0, 0x593, 0, 0x595, 0, 0xb97, 0, 0xb99, 0, 0xb9b, 0, 0xb9d, 0, 0x59f};
        op = kBound[op & 0xf];
        if (op == 0) {
            Unsupported();
        }
    }
    const IR::U32 handle{in_uniform ? UR(x.Bits(40, 6)) : in_register ? R(x.Rc()) : Cbuf(x.Bits(54, 5), x.Bits(40, 14) * 4)};
    const u32 dim{x.Bits(61, 3)};
    IR::TextureInstInfo info{};
    info.type.Assign(TypeOf(*this, dim));
    // .BA (72, the binary and atomic forms; the formatted ones' channel mask starts there): x in bytes (CUDA's surfaces;
    // the games' programs never set it), the texel's size by the access's (bytes 0: a formatted access)
    const auto coords_of = [&](u32 bytes) {
        const bool byte_x{bytes != 0 && x.Bit(72)};
        return Coords(*this, x.Ra(), dim, byte_x ? static_cast<u32>(std::countr_zero(bytes)) : 0u);
    };
    static constexpr u32 kSizeBytes[8]{1, 1, 2, 2, 4, 8, 16, 0};   // (SULD.D / SUST.D's sizes 73-75)
    switch (op) {
    case 0xb97: case 0x998:     // SULD.P Rd, [Ra]: the channels of the mask
    case 0xb99: case 0x99a: {   // SULD.D Rd, [Ra]: a size
        const bool formatted{op == 0xb97 || op == 0x998};
        info.image_format.Assign(formatted ? ImageFormat::Typeless : FormatOf(*this, x.Bits(73, 3)));
        const IR::Value coords{coords_of(formatted ? 0u : kSizeBytes[x.Bits(73, 3)])};
        const IR::Value result{ir.ImageRead(handle, coords, info)};
        if (const u32 pred{x.Bits(81, 3)}; pred != PT) {   // (the fault predicate: a page not resident, as TEX's)
            SetP(pred, ir.LogicalNot(ir.GetSparseFromOp(result)));
        }
        u32 dest{x.Rd()};
        if (formatted) {
            const u32 mask{x.Bits(72, 4)};
            if (mask == 0) return;   // (no channel: nothing written)
            for (u32 c = 0; c < 4; ++c) {
                if (((mask >> c) & 1) == 0) continue;
                if (dest != RZ) SetR(dest, IR::U32{ir.CompositeExtract(result, c)});
                if (dest != RZ) ++dest;
            }
        } else {
            const u32 size{x.Bits(73, 3)};
            const u32 regs{size == 6 ? 4u : size == 5 ? 2u : 1u};
            for (u32 i = 0; i < regs && dest != RZ; ++i) SetR(dest + i, IR::U32{ir.CompositeExtract(result, i)});
        }
        return;
    }
    case 0xb9b: case 0x99c:     // SUST.P [Ra], Rb
    case 0xb9d: case 0x99e: {   // SUST.D [Ra], Rb
        const bool formatted{op == 0xb9b || op == 0x99c};
        const IR::Value coords{coords_of(formatted ? 0u : kSizeBytes[x.Bits(73, 3)])};
        u32 regs{4};
        if (formatted) {
            info.image_format.Assign(ImageFormat::Typeless);
            const u32 mask{x.Bits(72, 4)};
            if (mask != 0xf && mask != (1u << std::popcount(mask)) - 1) {
                // A mask with gaps or not from the first channel: the data registers hold its channels in order; the
                // others keep the texel's own (read back first: the texel is this invocation's to write)
                const IR::Value old{ir.ImageRead(handle, coords, info)};
                const u32 data{x.Rb()};
                std::array<IR::U32, 4> c;
                u32 k{0};
                for (u32 i = 0; i < 4; ++i) {
                    if ((mask >> i) & 1) {
                        c[i] = data == RZ ? ir.Imm32(0u) : R(data + k);
                        ++k;
                    } else {
                        c[i] = IR::U32{ir.CompositeExtract(old, i)};
                    }
                }
                ir.ImageWrite(handle, coords, ir.CompositeConstruct(c[0], c[1], c[2], c[3]), info);
                return;
            }
            if (mask != 0xf) {
                regs = static_cast<u32>(std::popcount(mask));   // (the first channels: the rest written as zeros)
            }
        } else {
            const u32 size{x.Bits(73, 3)};
            info.image_format.Assign(FormatOf(*this, size));
            regs = size == 6 ? 4u : size == 5 ? 2u : 1u;
        }
        const u32 data{x.Rb()};
        std::array<IR::U32, 4> c;
        for (u32 i = 0; i < 4; ++i) c[i] = i < regs && data != RZ ? R(data + i) : ir.Imm32(0u);
        ir.ImageWrite(handle, coords, ir.CompositeConstruct(c[0], c[1], c[2], c[3]), info);
        return;
    }
    case 0x593: case 0x394:     // SUATOM Rd, [Ra], Rb: operation 87-90, size 73-75
    case 0x59f: case 0x3a0: {   // SURED [Ra], Rb: the same with no result
        // (81-83, SUATOM's fault predicate, NAK's OpSuAtom fault: a SPIR-V image atomic has no residency result, and
        // an image a program can write atomically is resident: false)
        const bool returns{op == 0x593 || op == 0x394};
        if (returns) {
            SetP(x.Bits(81, 3), ir.Imm1(false));
        }
        const u32 size{x.Bits(73, 3)};
        const u32 operation{x.Bits(87, 4)};
        if (size == 2 || size == 5) {
            // .U64 (2) and .S64 (5) on 64-bit texels, the pair Rb, Rb + 1 (Rd, Rd + 1 the old texel). CUDA probes on Ada
            // (sured.b .u64 / .s64 patched to each operation and to SUATOM): U64 has ADD, MIN, MAX, AND, OR, XOR and EXCH,
            // S64 MIN and MAX; the rest are illegal instructions there
            static constexpr std::array<IR::Atomic64Op, 9> kOps{
                IR::Atomic64Op::IAdd, IR::Atomic64Op::UMin, IR::Atomic64Op::UMax, IR::Atomic64Op::IAdd,
                IR::Atomic64Op::IAdd, IR::Atomic64Op::And,  IR::Atomic64Op::Or,   IR::Atomic64Op::Xor,
                IR::Atomic64Op::Exchange};
            const bool legal{size == 2 ? (operation <= 8 && operation != 3 && operation != 4 && (returns || operation != 8))
                                       : (operation == 1 || operation == 2)};
            if (!legal) {
                Fail("64-bit surface atomic operation");
            }
            IR::Atomic64Op o{kOps[operation]};
            if (size == 5) {
                o = operation == 1 ? IR::Atomic64Op::SMin : IR::Atomic64Op::SMax;
            }
            info.image_format.Assign(ImageFormat::Typeless);   // (R64_UINT: the texture pass knows it by the opcode)
            const u32 rb{x.Rb()};
            const IR::U64 value{ir.PackUint2x32(ir.CompositeConstruct(R(rb), rb == RZ ? ir.Imm32(0u) : R(rb + 1)))};
            const IR::U64 old{ir.ImageAtomic64(handle, coords_of(8), value, ir.Imm64(u64{0}), o, info)};
            if (returns && x.Rd() != RZ) {
                const IR::Value pair{ir.UnpackUint2x32(old)};
                SetR(x.Rd(), IR::U32{ir.CompositeExtract(pair, 0)});
                SetR(x.Rd() + 1, IR::U32{ir.CompositeExtract(pair, 1)});
            }
            return;
        }
        if (size != 0 && size != 1) {
            Fail("surface atomic size");
        }
        info.image_format.Assign(ImageFormat::R32_UINT);
        const IR::Value coords{coords_of(4)};
        const bool is_signed{size == 1};
        const IR::U32 value{R(x.Rb())};
        IR::Value result;
        switch (operation) {
        case 0: result = ir.ImageAtomicIAdd(handle, coords, value, info); break;
        case 1: result = ir.ImageAtomicIMin(handle, coords, value, is_signed, info); break;
        case 2: result = ir.ImageAtomicIMax(handle, coords, value, is_signed, info); break;
        case 3: result = ir.ImageAtomicInc(handle, coords, value, info); break;
        case 4: result = ir.ImageAtomicDec(handle, coords, value, info); break;
        case 5: result = ir.ImageAtomicAnd(handle, coords, value, info); break;
        case 6: result = ir.ImageAtomicOr(handle, coords, value, info); break;
        case 7: result = ir.ImageAtomicXor(handle, coords, value, info); break;
        case 8: result = ir.ImageAtomicExchange(handle, coords, value, info); break;
        default: Fail("surface atomic operation");
        }
        if (returns) {
            SetR(x.Rd(), IR::U32{result});
        }
        return;
    }
    case 0x595: case 0x396: {   // SUATOM.CAS Rd, [Ra], Rb: Rb the expected word, Rb + 1 the new one (NAK's OpSuAtom with
                                // a packed comparison: NIR's image_atomic_swap sources in that order); .64 (size 2):
                                // the pairs Rb, Rb + 1 and Rb + 2, Rb + 3, Rd's pair the old texel (CUDA probes on Ada)
        SetP(x.Bits(81, 3), ir.Imm1(false));   // (the fault predicate, as SUATOM's)
        const u32 data{x.Rb()};
        if (x.Bits(73, 3) == 2) {
            info.image_format.Assign(ImageFormat::Typeless);   // (R64_UINT: the texture pass knows it by the opcode)
            const auto pair = [&](u32 k) {
                return IR::U64{ir.PackUint2x32(ir.CompositeConstruct(data == RZ ? ir.Imm32(0u) : R(data + k),
                                                                     data == RZ ? ir.Imm32(0u) : R(data + k + 1)))};
            };
            const IR::U64 old{ir.ImageAtomic64(handle, coords_of(8), pair(2), pair(0), IR::Atomic64Op::CompareExchange, info)};
            if (x.Rd() != RZ) {
                const IR::Value p{ir.UnpackUint2x32(old)};
                SetR(x.Rd(), IR::U32{ir.CompositeExtract(p, 0)});
                SetR(x.Rd() + 1, IR::U32{ir.CompositeExtract(p, 1)});
            }
            return;
        }
        if (x.Bits(73, 3) > 1) {
            Fail("surface compare-and-swap size");
        }
        info.image_format.Assign(ImageFormat::R32_UINT);
        const IR::U32 expected{R(data)}, desired{data == RZ ? ir.Imm32(0u) : R(data + 1)};
        SetR(x.Rd(), IR::U32{ir.ImageAtomicCompareExchange(handle, coords_of(4), expected, desired, info)});
        return;
    }
    default:
        Unsupported();
    }
}

} // namespace Shader::Ampere
