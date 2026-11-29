// SPDX-License-Identifier: GPL-3.0-or-later
// (cradlekit) Ampere texture instructions: TEX, TLD, TLD4, TMML, TXD, TXQ, with the handle bound (a constant buffer
// word), in a register or in a uniform register.
// Encodings: nxnative's Ryujinx InstEmitAmpereMem.cs (ATex, ATexBlocks, ATexResults, ATexDim, ATexHandle, ATxq; MIT),
// Mesa NAK sm70_encode.rs (OpTex, OpTld, OpTld4, OpTmml, OpTxd, OpTxq) and nak_nir_lower_tex (the source blocks;
// MIT), Grapnel's lowering (lower_to_maxwell.h: the LOD modes 6 and 7, the TXD layout) and Orbitals' open decode table
// (sm86/decode/sm86_open.json, its bound texture forms). Semantics: Eden's Maxwell TEX / TLD / TLD4 / TMML / TXD / TXQ
// (texture_*.cpp), with every handle read as a constant buffer word the texture pass tracks: a bound texture's word
// names its own bank (40-58), so a program may sample from several banks (the lowering could bind only one).
//
// Source blocks: A (Ra...) holds the array index, then the coordinates (TXD: the coordinates, then the array index
// with the offsets in its high half); B (Rb...) the LOD or bias, the offsets, the depth reference, the sample (TXD:
// the derivatives). With .SCR (60) the sequence is spread over the two registers instead (4 as 2 + 2, 3 as 2 + 1, 2 as
// 1 + 1). The results (mask 72-75) go to Rd, Rd + 1, ..., the third and fourth to the second destination (Rc) when
// there is one; .F16 (79) packs them two a register.
#include <bit>
#include <vector>

#include "shader_recompiler/frontend/ampere/translate/visitor.h"

namespace Shader::Ampere {
namespace {

struct Dim {
    TextureType type;
    u32 coords;
    bool array;
};

Dim DimOf(const Visitor& v, u32 dim) {
    switch (dim) {
    case 0: return {TextureType::Color1D, 1, false};
    case 1: return {TextureType::Color2D, 2, false};
    case 2: return {TextureType::Color3D, 3, false};
    case 3: return {TextureType::ColorCube, 3, false};
    case 4: return {TextureType::ColorArray1D, 1, true};
    case 5: return {TextureType::ColorArray2D, 2, true};
    case 7: return {TextureType::ColorArrayCube, 3, true};
    default: v.Fail("texture dimension");
    }
}

} // Anonymous namespace

void Visitor::Textures() {
    u32 op{x.Opcode()};
    // The handle: bound (a constant buffer word), in a uniform register (40-45: 0xf60, 0xf63, 0xf66, 0xf69, 0xf6c,
    // 0xf6f), first of the B block (0x361, 0x364, 0x367, 0x36a) or of the A block (0x36d), or Ra and after it the LOD
    // (0x370)
    IR::U32 handle;
    bool handle_in_a{false}, handle_in_b{false};
    switch (op) {
    case 0xf60: case 0xf63: case 0xf66: case 0xf69: case 0xf6c: case 0xf6f:
        handle = UR(x.Bits(40, 6));
        op = op == 0xf6f ? 0xb6f : op - 0x400;
        break;
    case 0x361: case 0x364: case 0x367: case 0x36a:
        handle_in_b = true;
        op = op == 0x361 ? 0xb60 : op + 0x7ff;
        break;
    case 0x36d:
        handle_in_a = true;
        op = 0xb6c;
        break;
    case 0x370:
        handle = R(x.Ra());
        op = 0xb6f;
        break;
    default:
        handle = Cbuf(x.Bits(54, 5), x.Bits(40, 14) * 4);
        break;
    }
    const u32 mask{x.Bits(72, 4)};
    const u32 rd{x.Rd()}, rd2{x.Rc()};
    const bool split{rd2 != RZ};

    // The results to their registers
    const auto write = [&](const std::vector<IR::U32>& results, bool f16) {
        if (rd == RZ) {
            return;
        }
        if (f16) {
            for (size_t pair = 0; pair * 2 < results.size(); ++pair) {
                const IR::F32 lo{ir.BitCast<IR::F32>(results[pair * 2])};
                const IR::F32 hi{pair * 2 + 1 < results.size() ? ir.BitCast<IR::F32>(results[pair * 2 + 1]) : ir.Imm32(0.0f)};
                const u32 reg{pair == 0 ? rd : split ? rd2 : rd + 1};
                SetR(reg, ir.PackHalf2x16(ir.CompositeConstruct(lo, hi)));
            }
            return;
        }
        for (size_t i = 0; i < results.size(); ++i) {
            const u32 reg{!split || i < 2 ? rd + static_cast<u32>(i) : rd2 + static_cast<u32>(i - 2)};
            if (reg < RZ) SetR(reg, results[i]);
        }
    };

    if (op == 0xb6f) {   // TXQ Rd, Ra: query 62-63 (0 dimensions with Ra the LOD, 1 the type: z its sample count)
        const u32 query{x.Bits(62, 2)};
        const IR::U32 lod{x.Opcode() == 0x370 ? R(x.Ra() == RZ ? RZ : x.Ra() + 1) : R(x.Ra())};
        std::vector<IR::U32> results;
        if (query == 0) {
            const IR::Value dims{ir.ImageQueryDimension(handle, lod, ir.Imm1(((mask >> 3) & 1) == 0))};
            for (u32 c = 0; c < 4; ++c) {
                if ((mask >> c) & 1) results.push_back(IR::U32{ir.CompositeExtract(dims, c)});
            }
        } else if (query == 1) {
            // (the texture type query: z the sample count, the other components 0, as nxnative's Ryujinx ATxq reads
            // it; Orbitals' fragment program 14b3d64382dd0e94 asks it of the MSAA target it resolves)
            const IR::U32 samples{ir.ImageQuerySamples(handle)};
            for (u32 c = 0; c < 4; ++c) {
                if ((mask >> c) & 1) results.push_back(c == 2 ? samples : ir.Imm32(0u));
            }
        } else {
            Fail("TXQ query");
        }
        write(results, false);
        return;
    }

    const Dim dim{DimOf(*this, x.Bits(61, 3))};
    // The residency predicate (81-83; not TMML's): set where the sample touched a page that is not resident, as
    // Maxwell's sparse predicate (Eden's GetSparseFromOp; NAK's fault destination)
    const u32 sparse_pred{op != 0xb69 ? x.Bits(81, 3) : PT};
    const auto sparse = [&](const IR::Value& sample) {
        if (sparse_pred != PT) {
            SetP(sparse_pred, ir.LogicalNot(ir.GetSparseFromOp(sample)));
        }
    };
    const bool f16{x.Bit(79) && op != 0xb6c};
    u32 lod_mode{0};
    bool aoffi{false}, depth{false}, ms{false}, ptp{false}, clamp{false};
    u32 n0{dim.coords + (dim.array ? 1u : 0u)}, n1{0};
    switch (op) {
    case 0xb60:   // TEX: LOD 87-89 (0 auto, 1 zero, 2 bias, 3 level, 4 auto with a clamp, 5 bias with a clamp; 6, 7
                  // as 2, 3), AOFFI 76, depth reference 78. The clamp (NAK's lod modes CLAMP / BIAS_CLAMP) is the high
                  // half of A's first word, the array index's (a word of its own before the coordinates where the
                  // texture has no layers), in 8.8 fixed point (nak_nir_lower_tex)
        lod_mode = x.Bits(87, 3);
        if (lod_mode == 6 || lod_mode == 7) lod_mode -= 4;
        if (lod_mode > 5) Fail("TEX LOD mode");
        if (lod_mode >= 4) {
            clamp = true;
            lod_mode = lod_mode == 4 ? 0u : 2u;
            if (!dim.array) ++n0;
        }
        aoffi = x.Bit(76);
        depth = x.Bit(78);
        n1 = (lod_mode >= 2 ? 1u : 0u) + (aoffi ? 1u : 0u) + (depth ? 1u : 0u);
        break;
    case 0xb66:   // TLD: LOD 87-89 (1 zero, 3 level), AOFFI 76, multisample 78
        lod_mode = x.Bits(87, 3);
        if (lod_mode != 1 && lod_mode != 3) Fail("TLD LOD mode");
        aoffi = x.Bit(76);
        ms = x.Bit(78);
        n1 = (lod_mode == 3 ? 1u : 0u) + (aoffi ? 1u : 0u) + (ms ? 1u : 0u);
        break;
    case 0xb63: {   // TLD4: offsets 76-77 (1 AOFFI, 2 per texel), depth reference 78, component 87-88
        const u32 off_mode{x.Bits(76, 2)};
        if (off_mode == 3) Fail("TLD4 offset mode 3");
        aoffi = off_mode != 0;
        ptp = off_mode == 2;
        depth = x.Bit(78);
        n1 = (ptp ? 2u : off_mode) + (depth ? 1u : 0u);
        break;
    }
    case 0xb69:   // TMML
        break;
    case 0xb6c:   // TXD: AOFFI 76
        aoffi = x.Bit(76);
        n0 = dim.coords + (dim.array || aoffi ? 1u : 0u);
        n1 = 2 * dim.coords;
        break;
    default:
        Unsupported();
    }
    // The two blocks
    const u32 a_count{n0 + (handle_in_a ? 1u : 0u)}, b_count{n1 + (handle_in_b ? 1u : 0u)};
    std::vector<IR::U32> seq;
    const auto take = [&](u32 reg, u32 n) {
        for (u32 k = 0; k < n; ++k) seq.push_back(reg == RZ || reg + k >= RZ ? ir.Imm32(0u) : R(reg + k));
    };
    if (x.Bit(60) && op != 0xb6c) {   // (.SCR; TXD has none: nvdisasm decodes no field at its bit 60)
        const u32 total{a_count + b_count};
        if (total > 4) Fail("texture .SCR with more than four sources");
        const u32 k0{std::min(total >= 3 ? 2u : 1u, total)};
        take(x.Ra(), k0);
        take(x.Rb(), total - k0);
    } else {
        take(x.Ra(), a_count);
        take(x.Rb(), b_count);
    }
    std::vector<IR::U32> a(seq.begin(), seq.begin() + a_count), b(seq.begin() + a_count, seq.end());
    u32 ia{0}, ib{0};
    if (handle_in_a) handle = a[ia++];
    if (handle_in_b) handle = b[ib++];

    IR::TextureInstInfo info{};
    info.type.Assign(dim.type);
    info.is_depth.Assign(depth ? 1 : 0);

    const auto float_coords = [&](u32 first, bool layer_first) -> IR::Value {
        // the coordinates as floats, the layer (its low 16 bits, unsigned) last
        std::vector<IR::Value> c;
        const u32 base{first + (layer_first && dim.array ? 1u : 0u)};
        for (u32 i = 0; i < dim.coords; ++i) c.push_back(ir.BitCast<IR::F32>(a[base + i]));
        if (dim.array) {
            const IR::U32 layer_word{layer_first ? a[first] : a[first + dim.coords]};
            c.push_back(ir.ConvertUToF(32, 16, ir.BitwiseAnd(layer_word, ir.Imm32(0xffffu))));
        }
        switch (c.size()) {
        case 1: return c[0];
        case 2: return ir.CompositeConstruct(c[0], c[1]);
        case 3: return ir.CompositeConstruct(c[0], c[1], c[2]);
        default: return ir.CompositeConstruct(c[0], c[1], c[2], c[3]);
        }
    };
    const auto offsets = [&](const IR::U32& packed, u32 bits, u32 stride, u32 shift) -> IR::Value {
        std::vector<IR::Value> c;
        for (u32 i = 0; i < dim.coords; ++i) {
            c.push_back(ir.BitFieldExtract(packed, ir.Imm32(shift + i * stride), ir.Imm32(bits), true));
        }
        switch (c.size()) {
        case 1: return c[0];
        case 2: return ir.CompositeConstruct(c[0], c[1]);
        default: return ir.CompositeConstruct(c[0], c[1], c[2]);
        }
    };
    const u32 count{static_cast<u32>(std::popcount(mask))};
    std::vector<IR::U32> results;
    const auto collect = [&](const IR::Value& sample, bool scalar) {
        for (u32 c = 0; c < 4; ++c) {
            if (((mask >> c) & 1) == 0) continue;
            if (scalar) {
                results.push_back(c < 3 ? ir.BitCast<IR::U32>(IR::F32{sample}) : ir.Imm32(0x3f800000u));
            } else {
                results.push_back(ir.BitCast<IR::U32>(IR::F32{ir.CompositeExtract(sample, c)}));
            }
        }
    };
    static_cast<void>(count);

    switch (op) {
    case 0xb60: {
        IR::F32 lod_clamp;
        if (clamp) {
            lod_clamp = ir.FPMul(IR::F32{ir.ConvertUToF(32, 32, ir.ShiftRightLogical(a[ia], ir.Imm32(16u)))},
                                 ir.Imm32(1.0f / 256.0f));
            info.has_lod_clamp.Assign(1);
            if (!dim.array) ++ia;   // (the clamp's own word)
        }
        const IR::Value coords{float_coords(ia, true)};
        IR::F32 lod{ir.Imm32(0.0f)};
        if (lod_mode >= 2) lod = ir.BitCast<IR::F32>(b[ib++]);
        IR::Value offset;
        if (aoffi) offset = offsets(b[ib++], 4, 4, 0);
        IR::F32 dref;
        if (depth) dref = ir.BitCast<IR::F32>(b[ib++]);
        info.has_bias.Assign(lod_mode == 2 ? 1 : 0);
        const bool explicit_lod{lod_mode == 1 || lod_mode == 3};
        IR::Value sample;
        if (!depth) {
            sample = explicit_lod ? ir.ImageSampleExplicitLod(handle, coords, lod, offset, info)
                                  : ir.ImageSampleImplicitLod(handle, coords, lod, offset, lod_clamp, info);
        } else {
            sample = explicit_lod ? IR::Value{ir.ImageSampleDrefExplicitLod(handle, coords, dref, lod, offset, info)}
                                  : IR::Value{ir.ImageSampleDrefImplicitLod(handle, coords, dref, lod, offset, lod_clamp, info)};
        }
        sparse(sample);
        collect(sample, depth);
        break;
    }
    case 0xb66: {
        // integer coordinates, the layer's low 16 bits last
        std::vector<IR::Value> c;
        const u32 base{ia + (dim.array ? 1u : 0u)};
        for (u32 i = 0; i < dim.coords; ++i) c.push_back(a[base + i]);
        if (dim.array) c.push_back(ir.BitFieldExtract(a[ia], ir.Imm32(0u), ir.Imm32(16u)));
        const IR::Value coords{c.size() == 1 ? c[0] : c.size() == 2 ? ir.CompositeConstruct(c[0], c[1])
                               : c.size() == 3 ? ir.CompositeConstruct(c[0], c[1], c[2])
                                               : ir.CompositeConstruct(c[0], c[1], c[2], c[3])};
        IR::U32 lod{ir.Imm32(0u)};
        if (lod_mode == 3) lod = b[ib++];
        IR::Value offset;
        if (aoffi) offset = offsets(b[ib++], 4, 4, 0);
        IR::U32 sample_index;
        if (ms) {
            sample_index = b[ib++];
            info.type.Assign(dim.array ? TextureType::ColorArray2D : TextureType::Color2D);
        }
        const IR::Value sample{ir.ImageFetch(handle, coords, offset, lod, sample_index, info)};
        sparse(sample);
        for (u32 c2 = 0; c2 < 4; ++c2) {
            if ((mask >> c2) & 1) results.push_back(ir.BitCast<IR::U32>(IR::F32{ir.CompositeExtract(sample, c2)}));
        }
        break;
    }
    case 0xb63: {
        const IR::Value coords{float_coords(ia, true)};
        IR::Value offset, offset2;
        if (ptp) {
            const IR::U32 p0{b[ib++]}, p1{b[ib++]};
            const auto texels = [&](const IR::U32& p) {
                return ir.CompositeConstruct(ir.BitFieldExtract(p, ir.Imm32(0u), ir.Imm32(6u), true),
                                             ir.BitFieldExtract(p, ir.Imm32(8u), ir.Imm32(6u), true),
                                             ir.BitFieldExtract(p, ir.Imm32(16u), ir.Imm32(6u), true),
                                             ir.BitFieldExtract(p, ir.Imm32(24u), ir.Imm32(6u), true));
            };
            offset = texels(p0);
            offset2 = texels(p1);
        } else if (aoffi) {
            offset = offsets(b[ib++], 6, 8, 0);
        }
        info.gather_component.Assign(depth ? 0 : x.Bits(87, 2));
        IR::Value sample;
        if (depth) {
            sample = ir.ImageGatherDref(handle, coords, offset, offset2, ir.BitCast<IR::F32>(b[ib++]), info);
        } else {
            sample = ir.ImageGather(handle, coords, offset, offset2, info);
        }
        sparse(sample);
        collect(sample, false);
        break;
    }
    case 0xb69: {   // TMML: the LOD a sample would use, x and y in 8.8 fixed point (as Maxwell's)
        const IR::Value coords{float_coords(ia, true)};
        const IR::Value lod{ir.ImageQueryLod(handle, coords, info)};
        for (u32 c = 0; c < 4; ++c) {
            if (((mask >> c) & 1) == 0) continue;
            if (c >= 2) {
                results.push_back(ir.Imm32(0u));
                continue;
            }
            const IR::F32 value{ir.CompositeExtract(lod, c ^ 1)};
            const IR::F32 scaled{ir.FPMul(value, ir.Imm32(256.0f))};
            const IR::U32 fixed{c == 0 ? IR::U32{ir.ConvertFToS(32, scaled)} : IR::U32{ir.ConvertFToU(32, scaled)}};
            results.push_back(ir.BitwiseAnd(fixed, ir.Imm32(0xffffu)));
        }
        break;
    }
    case 0xb6c: {   // TXD: A = coordinates, then the array index with the offsets (4 bits each from 16); B = derivatives
        const IR::Value coords{float_coords(ia, false)};
        std::vector<IR::Value> d;
        for (u32 i = 0; i < 2 * dim.coords; ++i) d.push_back(ir.BitCast<IR::F32>(b[ib + i]));
        const IR::Value derivatives{d.size() == 2 ? ir.CompositeConstruct(d[0], d[1])
                                    : d.size() == 4 ? ir.CompositeConstruct(d[0], d[1], d[2], d[3])
                                                    : IR::Value{}};
        if (d.size() == 6) {
            Fail("TXD of a 3D or cube texture");
        }
        IR::Value offset;
        if (aoffi) offset = offsets(a[ia + dim.coords], 4, 4, 16);
        info.num_derivatives.Assign(dim.coords);
        const IR::Value sample{ir.ImageGradient(handle, coords, derivatives, offset, {}, info)};
        sparse(sample);
        collect(sample, false);
        break;
    }
    default:
        Unsupported();
    }
    write(results, f16);
}

} // namespace Shader::Ampere
