// SPDX-License-Identifier: GPL-3.0-or-later
// (cradlekit) Ampere attribute and stage instructions: IPA, ALD, AST, AL2P, OUT, ISBERD / ISBEWR, LEPC.
// Encodings: nxnative's Ryujinx InstEmitAmpereMem.cs (AIpa, AAld, AAst, AOut, AIsberd, AStageOut, ALepc; MIT), Mesa
// NAK sm70_encode.rs (OpIpa, OpALd, OpASt, OpIsberd; MIT), Grapnel's lowering (lower_to_maxwell.h: IPA's sample and
// frequency bits, ISBERD / ISBEWR's fields, the a[0x5c] store). Semantics: Eden's Maxwell IPA / ALD / AST / OUT and
// its task and mesh stage buffer IR (IsbeRead / IsbeWrite*), which the stage passes take.
#include "shader_recompiler/frontend/ampere/translate/visitor.h"
#include "shader_recompiler/frontend/ir/attribute.h"
#include "shader_recompiler/program_header.h"

namespace Shader::Ampere {

void Visitor::Attributes() {
    const u32 op{x.Opcode()};
    switch (op) {
    case 0x326:
    case 0x526:
    case 0x926:
    case 0xb26: {   // IPA Rd, a[addr] (64-71, words) or a[URa + addr] (0x526, URa at 24-29); sample location 76-77
                    // (default, centroid, offset), frequency 78-79 (pass, constant). .OFFSET's offset is B (a register at
                    // 32, an immediate in 0x926, a constant in 0xb26; nvdisasm's operands): x in the low half, y in the
                    // high one, signed 4.12 fixed point from the pixel centre (NAK's nak_nir_lower_fs_inputs packs it so)
        const IR::Attribute attribute{static_cast<IR::Attribute>(x.Bits(64, 8))};
        const bool indexed{op == 0x526 && x.Bits(24, 6) != URZ};
        const bool at_offset{x.Bits(76, 2) == 2};
        IR::Value offset;
        if (at_offset) {
            if (indexed) {
                Fail("IPA at an offset of an indexed attribute");
            }
            const Src s{op == 0x526 ? Src{SrcKind::Reg, x.Bits(32, 8)} : One(false, false, false)};
            const IR::U32 packed{Get(s)};
            const auto axis = [&](u32 at) {
                return ir.FPMul(IR::F32{ir.ConvertSToF(32, 32, ir.BitFieldExtract(packed, ir.Imm32(at), ir.Imm32(16u), true))},
                                ir.Imm32(1.0f / 4096.0f));
            };
            offset = ir.CompositeConstruct(axis(0), axis(16));
        } else if (op == 0x926 || op == 0xb26) {
            Fail("IPA form");
        }
        const auto read = [&](IR::Attribute a) { return at_offset ? ir.GetAttributeAtOffset(a, offset) : ir.GetAttribute(a); };
        IR::F32 value{indexed ? ir.GetAttributeIndexed(ir.IAdd(UR(x.Bits(24, 6)), ir.Imm32(x.Bits(64, 8) * 4)))
                              : read(attribute)};
        const bool is_legacy{IR::IsLegacyAttribute(attribute)};
        if (!indexed && (IR::IsGeneric(attribute) || is_legacy)) {
            // A perspective attribute is read divided by w, as by Maxwell's IPA.PASS: the program multiplies by 1/w
            bool is_perspective{is_legacy};
            if (!is_legacy) {
                const ProgramHeader& sph{env.SPH()};
                const std::array input_map{sph.ps.GenericInputMap(IR::GenericAttributeIndex(attribute))};
                PixelImap effective{PixelImap::Unused};
                for (const PixelImap component : input_map) {
                    if (component != PixelImap::Unused) {
                        effective = component;
                        break;
                    }
                }
                is_perspective = effective == PixelImap::Perspective || effective == PixelImap::Unused;
            }
            if (is_perspective) {
                value = ir.FPMul(value, read(IR::Attribute::PositionW));
            }
        }
        SetRF(x.Rd(), value);
        return;
    }
    case 0x321: {   // ALD Rd, a[Ra + addr], vtx: addr 40-49, vertex 32-39, count - 1 74-75, patch 76, physical 77, output 79
                    // (a tessellation control program reading its own outputs: of the vertex, or its patch's)
        const u32 address{x.Bits(40, 10)};
        if (x.Bit(79) && !x.Bit(76)) {
            if (env.ShaderStage() != Stage::TessellationControl || x.Ra() != RZ || address % 4 != 0) {
                Fail("ALD of an output");
            }
            const IR::U32 vtx{R(x.Rb())};
            for (u32 i = 0; i < x.Bits(74, 2) + 1u; ++i) {
                if (x.Rd() != RZ) SetRF(x.Rd() + i, ir.GetOutputAttribute(static_cast<IR::Attribute>(address / 4 + i), vtx));
            }
            return;
        }
        const u32 count{x.Bits(74, 2) + 1};
        const bool patch{x.Bit(76)};
        const IR::U32 vertex{R(x.Rb())};
        if (x.Ra() == RZ) {
            if (address % 4 != 0) {
                Fail("unaligned attribute address");
            }
            for (u32 i = 0; i < count; ++i) {
                const IR::F32 v{patch ? ir.GetPatch(static_cast<IR::Patch>(address / 4 + i))
                                      : ir.GetAttribute(static_cast<IR::Attribute>(address / 4 + i), vertex)};
                if (x.Rd() != RZ) SetRF(x.Rd() + i, v);
            }
            return;
        }
        if (!x.Bit(77) || patch) {
            Fail("ALD with an offset register and an address");
        }
        for (u32 i = 0; i < count; ++i) {
            const IR::U32 at{ir.IAdd(R(x.Ra()), ir.Imm32(address + i * 4))};
            if (x.Rd() != RZ) SetRF(x.Rd() + i, ir.GetAttributeIndexed(at, vertex));
        }
        return;
    }
    case 0x521:
    case 0x522: {   // ALD Rd, a[URa + addr], vtx (32) / AST a[URa + addr], data (32), vtx (64): URa at 24-29, addr signed
                    // at 40-50, count - 1 74-75, patch 76, output 79 (ALD; nvdisasm's text of each bit, no physical
                    // form): the attribute at the address the uniform register and the offset make
        const bool load{op == 0x521};
        const u32 ureg{x.Bits(24, 6)};
        const s32 offset{static_cast<s32>(x.SBits(40, 11))};
        const u32 count{x.Bits(74, 2) + 1};
        const bool patch{x.Bit(76)};
        const IR::U32 vertex{R(load ? x.Rb() : x.Rc())};
        if (ureg == URZ) {   // (a constant address: the plain forms)
            if (offset < 0 || offset % 4 != 0 || (load && x.Bit(79) && !patch)) {
                Fail("ALD / AST of a uniform address");
            }
            for (u32 i = 0; i < count; ++i) {
                const u32 word{static_cast<u32>(offset) / 4 + i};
                if (load) {
                    const IR::F32 v{patch ? ir.GetPatch(static_cast<IR::Patch>(word))
                                          : ir.GetAttribute(static_cast<IR::Attribute>(word), vertex)};
                    if (x.Rd() != RZ) SetRF(x.Rd() + i, v);
                } else {
                    const IR::F32 v{x.Rb() == RZ ? ir.Imm32(0.0f) : RF(x.Rb() + i)};
                    patch ? ir.SetPatch(static_cast<IR::Patch>(word), v)
                          : ir.SetAttribute(static_cast<IR::Attribute>(word), v, vertex);
                }
            }
            return;
        }
        if (patch || (load && x.Bit(79))) {
            Fail("ALD / AST of a patch or an output at a uniform register's address");
        }
        for (u32 i = 0; i < count; ++i) {
            const IR::U32 at{ir.IAdd(UR(ureg), ir.Imm32(offset + static_cast<s32>(i * 4)))};
            if (load) {
                if (x.Rd() != RZ) SetRF(x.Rd() + i, ir.GetAttributeIndexed(at, vertex));
            } else {
                ir.SetAttributeIndexed(at, x.Rb() == RZ ? ir.Imm32(0.0f) : RF(x.Rb() + i), vertex);
            }
        }
        return;
    }
    case 0x322: {   // AST a[Ra + addr], data (32), vtx (64)
        const u32 address{x.Bits(40, 10)};
        const u32 count{x.Bits(74, 2) + 1};
        const bool patch{x.Bit(76)};
        const u32 data{x.Rb()};
        const IR::U32 vertex{R(x.Rc())};
        const auto value = [&](u32 i) { return data == RZ ? ir.Imm32(0.0f) : RF(data + i); };
        if (x.Ra() == RZ) {
            if (address % 4 != 0) {
                Fail("unaligned attribute address");
            }
            // a[0x5c] has no meaning outside the console (a per-primitive hint such as the shading rate); nothing
            // reads it back (Grapnel's lowering dropped the store)
            if (!patch && address == 0x5c && count == 1) {
                return;
            }
            for (u32 i = 0; i < count; ++i) {
                if (patch) {
                    ir.SetPatch(static_cast<IR::Patch>(address / 4 + i), value(i));
                } else {
                    ir.SetAttribute(static_cast<IR::Attribute>(address / 4 + i), value(i), vertex);
                }
            }
            return;
        }
        if (!x.Bit(77) || patch) {
            Fail("AST with an offset register and an address");
        }
        for (u32 i = 0; i < count; ++i) {
            ir.SetAttributeIndexed(ir.IAdd(R(x.Ra()), ir.Imm32(address + i * 4)), value(i), vertex);
        }
        return;
    }
    case 0x923:
    case 0x927: {   // ISBERD Rd, [Ra + offset] / ISBEWR [Ra + offset], Rb: offset 40-63; .32 75 (else U8), .ATTR 76-77 = 3
                    // (0 the map region), .SKEW 78, .O 79 (the output region)
        const Stage stage{env.ShaderStage()};
        const bool write{op == 0x927};
        if (stage != Stage::Task && stage != Stage::Mesh) {
            if (write) {
                Fail("stage buffer write outside task and mesh programs");
            }
            // A vertex's stage buffer entry, which only ALD reads: the handle passes through (Eden's Maxwell ISBERD,
            // Ryujinx's AIsberd)
            SetR(x.Rd(), R(x.Ra()));
            return;
        }
        const u32 region{x.Bits(76, 2)};
        const bool output{x.Bit(79)}, is_32{x.Bit(75)};
        if (x.Bits(80, 12) != 0 || (region != 0 && region != 3) || (write && !output) || (!write && region != 3) ||
            x.Bits(64, 11) != 0) {   // (.SKEW, 78, needs nothing: the addresses are linear bytes of the region)
            Fail("stage buffer access mode");
        }
        const IR::U32 address{ir.IAdd(R(x.Ra()), ir.Imm32(x.Bits(40, 24)))};
        if (!write) {
            SetR(x.Rd(), output ? ir.IsbeReadOutput(address) : ir.IsbeRead(address));
            return;
        }
        const IR::U32 value{R(x.Rb())};
        if (region == 3) {
            if (!is_32) {
                Fail("U8 stage buffer attribute write");
            }
            ir.IsbeWriteAttribute(address, value);
        } else if (is_32) {
            ir.IsbeWriteMapU32(address, value);
        } else {
            ir.IsbeWriteMapU8(address, value);
        }
        return;
    }
    case 0x3ad: {   // LDTRAM Rd, a[URa + addr]: a generic's word as the triangle's vertices hold it, not interpolated; addr
                    // 64-71 in words, URa at 24-29; .AB (72 clear) Rd vertex 0's and Rd + 1 vertex 1's, .C (72) Rd
                    // vertex 2's (nvdisasm's fields; nxnative's Ryujinx ALdTram and NAK's OpLdTram read it so): the
                    // PerVertexKHR input of VK_KHR_fragment_shader_barycentric (refused without it)
        const IR::Attribute attribute{static_cast<IR::Attribute>(x.Bits(64, 8))};
        if (env.ShaderStage() != Stage::Fragment || x.Bits(24, 6) != URZ || !IR::IsGeneric(attribute)) {
            Fail("LDTRAM of an indexed or non-generic attribute");
        }
        const bool vertex_c{x.Bit(72)};
        for (u32 i = 0; i < (vertex_c ? 1u : 2u); ++i) {
            if (x.Rd() + i >= RZ) {
                break;
            }
            SetRF(x.Rd() + i, ir.GetPerVertexAttribute(attribute, vertex_c ? 2u : i));
        }
        return;
    }
    case 0x34e:   // LEPC Rd: the instruction's own address (only a geometry stage's exit stub setup reads it)
        SetR(x.Rd(), ir.Imm32(pc));
        if (x.Rd() != RZ) SetR(x.Rd() + 1, ir.Imm32(0u));
        return;
    case 0x920: {   // AL2P Rd, Ra, addr: the attribute's address in the stage's attribute space, Ra + addr (40-49),
                    // whatever the size (74-75) and the output bit (79): the address ALD / AST then take in Ra (NAK's
                    // OpAL2P; Eden's Maxwell AL2P)
        SetR(x.Rd(), ir.IAdd(R(x.Ra()), ir.Imm32(x.Bits(40, 10))));
        return;
    }
    default:
        break;
    }
    if ((op & 0x1ff) == 0x124) {   // OUT Rd, Ra, stream (the second source): 78-79 emit (1), cut (2)
        const auto [a, stream_src]{Second(false, false, false)};
        const IR::U32 stream{ir.BitwiseAnd(Get(stream_src), ir.Imm32(3u))};
        const u32 type{x.Bits(78, 2)};
        if (type & 1) {
            ir.EmitVertex(stream);
        }
        if (type & 2) {
            ir.EndPrimitive(stream);
        }
        SetR(x.Rd(), Get(a));
        return;
    }
    Unsupported();
}

} // namespace Shader::Ampere
