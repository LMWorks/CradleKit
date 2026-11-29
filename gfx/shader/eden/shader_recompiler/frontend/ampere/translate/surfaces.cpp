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

IR::Value Coords(Visitor& v, u32 reg, u32 dim) {
    IR::IREmitter& ir{v.ir};
    const auto r = [&](u32 i) { return reg == RZ ? ir.Imm32(0u) : v.R(reg + i); };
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
    const u32 op{x.Opcode()};
    const bool in_register{op == 0x998 || op == 0x99a || op == 0x99c || op == 0x99e || op == 0x394 || op == 0x396 ||
                           op == 0x3a0};
    const IR::U32 handle{in_register ? R(x.Rc()) : Cbuf(x.Bits(54, 5), x.Bits(40, 14) * 4)};
    const u32 dim{x.Bits(61, 3)};
    IR::TextureInstInfo info{};
    info.type.Assign(TypeOf(*this, dim));
    const IR::Value coords{Coords(*this, x.Ra(), dim)};
    switch (op) {
    case 0xb97: case 0x998:     // SULD.P Rd, [Ra]: the channels of the mask
    case 0xb99: case 0x99a: {   // SULD.D Rd, [Ra]: a size
        const bool formatted{op == 0xb97 || op == 0x998};
        info.image_format.Assign(formatted ? ImageFormat::Typeless : FormatOf(*this, x.Bits(73, 3)));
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
        u32 regs{4};
        if (formatted) {
            info.image_format.Assign(ImageFormat::Typeless);
            const u32 mask{x.Bits(72, 4)};
            if (mask != 0xf) {
                // (the channels the mask leaves out are not written: the channels it has, in order, then zeros)
                regs = static_cast<u32>(std::popcount(mask));
                if (mask != (1u << regs) - 1) Fail("SUST channel mask other than the first channels");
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
        if (op == 0x593 || op == 0x394) {
            SetP(x.Bits(81, 3), ir.Imm1(false));
        }
        const u32 size{x.Bits(73, 3)};
        if (size != 0 && size != 1) {
            Fail("surface atomic size");
        }
        info.image_format.Assign(ImageFormat::R32_UINT);
        const bool is_signed{size == 1};
        const IR::U32 value{R(x.Rb())};
        IR::Value result;
        switch (x.Bits(87, 4)) {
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
        if (op == 0x593 || op == 0x394) {
            SetR(x.Rd(), IR::U32{result});
        }
        return;
    }
    case 0x595: case 0x396: {   // SUATOM.CAS Rd, [Ra], Rb: Rb the expected word, Rb + 1 the new one (NAK's OpSuAtom with
                                // a packed comparison: NIR's image_atomic_swap sources in that order); 32 bits
        SetP(x.Bits(81, 3), ir.Imm1(false));   // (the fault predicate, as SUATOM's)
        if (x.Bits(73, 3) > 1) {
            Fail("surface compare-and-swap size");
        }
        info.image_format.Assign(ImageFormat::R32_UINT);
        const u32 data{x.Rb()};
        const IR::U32 expected{R(data)}, desired{data == RZ ? ir.Imm32(0u) : R(data + 1)};
        SetR(x.Rd(), IR::U32{ir.ImageAtomicCompareExchange(handle, coords, expected, desired, info)});
        return;
    }
    default:
        Unsupported();
    }
}

} // namespace Shader::Ampere
