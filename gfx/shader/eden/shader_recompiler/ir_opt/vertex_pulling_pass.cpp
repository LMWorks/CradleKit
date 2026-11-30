// SPDX-License-Identifier: GPL-3.0-or-later
// (cradlekit) Vertex pulling (CgShaderStageInfo.vertex_pulling; gfx/shader/README.md, "Vertex pulling", has the
// interface the renderer follows): a vertex stage that reads its generic attributes from storage buffers instead of
// vertex input, so one pipeline serves any vertex layout. Each generic attribute k the stage reads comes from:
//   the layout block (bank GS_EMULATION_BANK, offset 0x40): attribute k's eight words at byte 32 k: the format word
//     (cg_shader_vertex_format), the byte offset of element 0 in A_k, the stride, the instance divisor (0: per vertex),
//     the bytes bound at A_k, three words unused
//   A_k (bank GS_EMULATION_BANK, offset 0x100 + 16 k): the buffer its stream is in
// and becomes the 32-bit words the console's attribute fetch gives the program for that format: floats for float,
// normalised and scaled formats (the normalised ones correctly rounded, as c / (2^b - 1)), integers for the integer
// ones, (0, 0, 0, 1) where the format has no component.
#include <algorithm>
#include <array>
#include <bit>
#include <map>

#include "shader_recompiler/exception.h"
#include "shader_recompiler/frontend/ir/basic_block.h"
#include "shader_recompiler/frontend/ir/ir_emitter.h"
#include "shader_recompiler/ir_opt/passes.h"

namespace Shader::Optimization {

thread_local bool g_vertex_pulling{false};

namespace {

// The format word (shader.h CG_SHADER_VFMT_*): bits 0-3 the size, 4-7 the type, 8-10 the components, 12 BGRA
enum : u32 { SIZE_8 = 1, SIZE_16 = 2, SIZE_32 = 3, SIZE_10_10_10_2 = 4, SIZE_11_11_10 = 5 };
enum : u32 { TYPE_FLOAT = 0, TYPE_UNORM, TYPE_SNORM, TYPE_UINT, TYPE_SINT, TYPE_USCALED, TYPE_SSCALED };

u32 AddBuffer(IR::Program& program, u32 offset) {
    auto& d{program.info.storage_buffers_descriptors};
    for (size_t i = 0; i < d.size(); ++i) {
        if (d[i].cbuf_index == GS_EMULATION_BANK && d[i].cbuf_offset == offset) {
            return static_cast<u32>(i);
        }
    }
    if (d.size() >= Info::MAX_SSBOS) {
        throw NotImplementedException("Vertex pulling with no storage buffer binding left");
    }
    d.push_back({.cbuf_index = GS_EMULATION_BANK, .cbuf_offset = offset, .count = 1, .is_written = false});
    return static_cast<u32>(d.size() - 1);
}

struct Puller {
    IR::Block& block;
    IR::Block::iterator at;
    IR::IREmitter ir;
    Puller(IR::Block& b, IR::Block::iterator it) : block{b}, at{it}, ir{b, it} {}

    IR::U32 Load(u32 binding, const IR::U32& offset) {
        return IR::U32{IR::Value{&*block.PrependNewInst(at, IR::Opcode::LoadStorage32, {ir.Imm32(binding), offset})}};
    }
    IR::U32 UDiv(const IR::U32& a, const IR::U32& b) {
        return IR::U32{IR::Value{&*block.PrependNewInst(at, IR::Opcode::UDiv32, {a, b})}};
    }
    IR::U32 Sel(const IR::U1& c, const IR::U32& a, const IR::U32& b) { return IR::U32{ir.Select(c, a, b)}; }
    IR::U32 Imm(u32 v) { return ir.Imm32(v); }
    IR::U1 Eq(const IR::U32& a, u32 b) { return ir.IEqual(a, Imm(b)); }
    IR::U32 Bits(const IR::F32& f) { return ir.BitCast<IR::U32>(f); }
    IR::F32 Float(const IR::U32& u) { return ir.BitCast<IR::F32>(u); }

    // c / (2^b - 1) correctly rounded, as an f32's bits, by integers alone (no float division or fused multiply-add
    // the host may not have exact): its binary expansion is c's b bits repeated, so the 24 bits from the leading one
    // are read off that pattern and rounded by the next bit (never a tie: the value is not dyadic). The pattern is c
    // at the top of a word, then copies of itself shifted by b, 2b, 4b, 8b, 16b (32 bits from c's leading one for
    // any b >= 2). 2 <= b <= 16
    IR::U32 Normalized(const IR::U32& c, const IR::U32& b) {
        const IR::U32 bc{ir.UMin(b, Imm(16))};   // keep shift counts in range even when Select discards this arm
        const IR::U32 d{ir.ISub(ir.ShiftLeftLogical(Imm(1), bc), Imm(1))};
        const IR::U32 length{ir.IAdd(IR::U32{ir.FindUMsb(c)}, Imm(1))};
        // (c == 0: length 0, a shift of 32, its result selected away below; kept in range all the same)
        IR::U32 pattern{ir.ShiftLeftLogical(c, ir.UMin(ir.ISub(Imm(32), length), Imm(31)))};
        for (u32 i = 0; i < 5; ++i) {
            const IR::U32 s{ir.ShiftLeftLogical(bc, Imm(i))};
            const IR::U32 copy{Sel(ir.ILessThan(s, Imm(32), false),
                                   ir.ShiftRightLogical(pattern, ir.UMin(s, Imm(31))), Imm(0))};
            pattern = ir.BitwiseOr(pattern, copy);
        }
        const IR::U32 exponent{ir.ISub(Imm(126), ir.ISub(bc, length))};   // (127 - (b - length + 1))
        const IR::U32 mantissa{ir.BitwiseAnd(ir.ShiftRightLogical(pattern, Imm(8)), Imm(0x7fffff))};
        const IR::U32 round{ir.BitwiseAnd(ir.ShiftRightLogical(pattern, Imm(7)), Imm(1))};
        const IR::U32 value{ir.IAdd(ir.BitwiseOr(ir.ShiftLeftLogical(exponent, Imm(23)), mantissa), round)};
        return Sel(Eq(c, 0), Imm(0), Sel(ir.IEqual(c, d), Imm(0x3f800000), value));
    }

    // A small float (no sign when sign_bit is 0; 5 exponent bits) as an f32's bits: exact
    IR::U32 SmallFloat(const IR::U32& raw, const IR::U32& mbits, const IR::U32& sign_bit) {
        const IR::U32 m{ir.BitFieldExtract(raw, Imm(0), mbits, false)};
        const IR::U32 e{ir.BitFieldExtract(raw, mbits, Imm(5), false)};
        const IR::U32 sign{ir.ShiftLeftLogical(
            ir.BitwiseAnd(ir.ShiftRightLogical(raw, ir.IAdd(mbits, Imm(5))), sign_bit), Imm(31))};
        const IR::U32 shift{ir.ISub(Imm(23), mbits)};
        const IR::U32 normal{ir.BitwiseOr(ir.ShiftLeftLogical(ir.IAdd(e, Imm(112)), Imm(23)), ir.ShiftLeftLogical(m, shift))};
        const IR::U32 special{ir.BitwiseOr(Imm(0x7f800000), ir.ShiftLeftLogical(m, shift))};
        // (a subnormal: m * 2^-(14 + mbits), exact as a float; 2^-(14 + mbits) as bits: (113 - mbits) << 23)
        const IR::F32 scale{Float(ir.ShiftLeftLogical(ir.ISub(Imm(113), mbits), Imm(23)))};
        const IR::U32 sub{Bits(ir.FPMul(IR::F32{ir.ConvertUToF(32, 32, m)}, scale))};
        const IR::U32 mag{Sel(Eq(e, 0), sub, Sel(Eq(e, 31), special, normal))};
        return ir.BitwiseOr(mag, sign);
    }

    std::array<IR::U32, 4> Fetch(u32 layout, u32 data, u32 k) {
        const auto word = [&](u32 i) { return Load(layout, Imm(k * 32 + i * 4)); };
        const IR::U32 format{word(0)}, offset{word(1)}, stride{word(2)}, divisor{word(3)}, bound{word(4)};
        const IR::U32 size{ir.BitFieldExtract(format, Imm(0), Imm(4), false)};
        const IR::U32 type{ir.BitFieldExtract(format, Imm(4), Imm(4), false)};
        const IR::U32 count{ir.BitFieldExtract(format, Imm(8), Imm(3), false)};
        const IR::U1 bgra{ir.INotEqual(ir.BitFieldExtract(format, Imm(12), Imm(1), false), Imm(0))};
        // the element: per vertex gl_VertexIndex; per instance the first instance + the instance / the divisor
        const IR::U32 vertex{ir.GetAttributeU32(IR::Attribute::VertexId)};
        const IR::U32 per_instance{ir.IAdd(ir.GetAttributeU32(IR::Attribute::BaseInstance),
                                           UDiv(ir.GetAttributeU32(IR::Attribute::InstanceId),
                                                Sel(Eq(divisor, 0), Imm(1), divisor)))};
        const IR::U32 element{Sel(Eq(divisor, 0), vertex, per_instance)};
        const IR::U32 address{ir.IAdd(offset, ir.IMul(element, stride))};
        // five words from the aligned one (an element is at most 16 bytes), each kept inside the bound range
        const IR::U1 empty{Eq(bound, 0)};
        const IR::U32 first{ir.ShiftRightLogical(address, Imm(2))};
        const IR::U32 last{Sel(empty, Imm(0), ir.ShiftRightLogical(ir.ISub(bound, Imm(1)), Imm(2)))};
        std::array<IR::U32, 5> w;
        for (u32 i = 0; i < 5; ++i) {
            const IR::U32 idx{ir.IAdd(first, Imm(i))};
            const IR::U1 wrap{ir.ILessThan(idx, first, false)};
            const IR::U32 at_word{Sel(empty, Imm(0), Sel(wrap, last, ir.UMin(idx, last)))};
            w[i] = Sel(empty, Imm(0), Load(data, ir.ShiftLeftLogical(at_word, Imm(2))));
        }
        const IR::U32 sh{ir.ShiftLeftLogical(ir.BitwiseAnd(address, Imm(3)), Imm(3))};
        const IR::U1 aligned{Eq(sh, 0)};
        const IR::U32 rsh{Sel(aligned, Imm(0), ir.ISub(Imm(32), sh))};
        std::array<IR::U32, 4> e;
        for (u32 i = 0; i < 4; ++i) {
            const IR::U32 joined{ir.BitwiseOr(ir.ShiftRightLogical(w[i], sh), ir.ShiftLeftLogical(w[i + 1], rsh))};
            e[i] = Sel(aligned, w[i], joined);
        }
        // bits a component: 8, 16, 32
        const IR::U32 bits{Sel(Eq(size, SIZE_8), Imm(8), Sel(Eq(size, SIZE_16), Imm(16), Imm(32)))};
        const IR::U1 p1010102{Eq(size, SIZE_10_10_10_2)}, p111110{Eq(size, SIZE_11_11_10)};
        const IR::U1 is_float{Eq(type, TYPE_FLOAT)}, is_unorm{Eq(type, TYPE_UNORM)}, is_snorm{Eq(type, TYPE_SNORM)};
        const IR::U1 is_uint{Eq(type, TYPE_UINT)}, is_sint{Eq(type, TYPE_SINT)}, is_uscaled{Eq(type, TYPE_USCALED)};
        const IR::U1 is_integer{ir.LogicalOr(is_uint, is_sint)};
        // (the integer 1 from the format word, not a constant: a driver's compiler (lavapipe's) that folds a select of
        // constants through the float the attribute becomes flushes a constant 1, a subnormal float, to 0)
        const IR::U32 int_one{ir.BitwiseXor(ir.ShiftRightLogical(format, Imm(31)), Imm(1))};
        const IR::U32 one{Sel(is_integer, int_one, Imm(0x3f800000))};
        std::array<IR::U32, 4> out;
        for (u32 j = 0; j < 4; ++j) {
            // where component j is: (word, offset, width)
            const IR::U32 bitpos{ir.IMul(bits, Imm(j))};
            const IR::U32 wi{ir.ShiftRightLogical(bitpos, Imm(5))};
            IR::U32 src{Sel(Eq(wi, 0), e[0], Sel(Eq(wi, 1), e[1], Sel(Eq(wi, 2), e[2], e[3])))};
            IR::U32 off{ir.BitwiseAnd(bitpos, Imm(31))};
            IR::U32 width{bits};
            const u32 packed_off_a{j * 10}, packed_w_a{j == 3 ? 2u : 10u};
            const u32 packed_off_b{std::min(j, 2u) * 11}, packed_w_b{j == 2 ? 10u : 11u};
            src = Sel(ir.LogicalOr(p1010102, p111110), e[0], src);
            off = Sel(p1010102, Imm(packed_off_a), Sel(p111110, Imm(packed_off_b), off));
            width = Sel(p1010102, Imm(packed_w_a), Sel(p111110, Imm(packed_w_b), width));
            const IR::U32 ru{ir.BitFieldExtract(src, off, width, false)};
            const IR::U32 rs{ir.BitFieldExtract(src, off, width, true)};
            // float: 32-bit as is, 16-bit and 11 / 10-bit through the small float decoding
            const IR::U32 f16{SmallFloat(ru, Imm(10), Imm(1))};
            const IR::U32 f1110{SmallFloat(ru, Sel(p111110, ir.ISub(width, Imm(5)), Imm(6)), Imm(0))};
            const IR::U32 as_float{Sel(p111110, f1110, Sel(Eq(size, SIZE_16), f16, ru))};
            // normalised: c / (2^w - 1), max(c / (2^(w-1) - 1), -1)
            const IR::U32 dn_s{ir.ISub(ir.ShiftLeftLogical(Imm(1), ir.ISub(width, Imm(1))), Imm(1))};
            const IR::F32 c_u{ir.ConvertUToF(32, 32, ru)};
            const IR::F32 c_s{ir.ConvertSToF(32, 32, rs)};
            const IR::U32 unorm{Normalized(ru, width)};
            // (snorm: the magnitude over 2^(w-1) - 1, the sign put back; -2^(w-1) is -1, as max(c / d, -1) gives)
            const IR::U32 sw{ir.ISub(width, Imm(1))};
            const IR::U32 magnitude{ir.UMin(IR::U32{ir.IAbs(rs)}, dn_s)};
            const IR::U32 negative{Sel(ir.ILessThan(rs, Imm(0), true), Imm(0x80000000u), Imm(0))};
            const IR::U32 snorm{ir.BitwiseOr(Sel(ir.ILessThan(sw, Imm(2), false),   // (a 1-bit magnitude: 0 or 1)
                                                 Sel(Eq(magnitude, 0), Imm(0), Imm(0x3f800000)), Normalized(magnitude, sw)),
                                             Sel(Eq(magnitude, 0), Imm(0), negative))};
            IR::U32 value{Sel(is_float, as_float,
                              Sel(is_unorm, unorm,
                                  Sel(is_snorm, snorm,
                                      Sel(is_uint, ru,
                                          Sel(is_sint, rs, Sel(is_uscaled, Bits(c_u), Bits(c_s)))))))};
            const IR::U32 missing{j == 3 ? one : Imm(0)};
            out[j] = Sel(ir.ILessThan(Imm(j), count, false), value, missing);
        }
        const IR::U32 x{Sel(bgra, out[2], out[0])}, z{Sel(bgra, out[0], out[2])};
        out[0] = x, out[2] = z;
        // (no format: (0, 0, 0, 1.0))
        const IR::U1 none{Eq(format, 0)};
        for (u32 j = 0; j < 4; ++j) {
            out[j] = Sel(none, Imm(j == 3 ? 0x3f800000u : 0u), out[j]);
        }
        return out;
    }
};

} // Anonymous namespace

void VertexPullingPass(IR::Program& program) {
    if (!g_vertex_pulling) {
        return;
    }
    if (program.stage != Stage::VertexB && program.stage != Stage::VertexA) {
        throw LogicError("Vertex pulling of a stage that is not a vertex stage");
    }
    std::map<u32, bool> generics;   // (the generic attributes read)
    for (IR::Block* const block : program.blocks) {
        for (const IR::Inst& inst : block->Instructions()) {
            const IR::Opcode op{inst.GetOpcode()};
            if (op == IR::Opcode::GetAttributeIndexed) {
                throw NotImplementedException("Vertex pulling of an attribute read at a computed address");
            }
            if ((op == IR::Opcode::GetAttribute || op == IR::Opcode::GetAttributeU32) &&
                IR::IsGeneric(inst.Arg(0).Attribute())) {
                generics[IR::GenericAttributeIndex(inst.Arg(0).Attribute())] = true;
            }
        }
    }
    if (generics.empty()) {
        return;
    }
    const u32 layout{AddBuffer(program, 0x40)};
    IR::Block* const entry{program.blocks.front()};
    auto first{entry->Instructions().begin()};
    while (first != entry->Instructions().end() &&
           (first->GetOpcode() == IR::Opcode::Phi || first->GetOpcode() == IR::Opcode::Prologue)) {
        ++first;
    }
    std::map<u32, std::array<IR::U32, 4>> values;
    for (const auto& [k, used] : generics) {
        const u32 data{AddBuffer(program, 0x100 + 16 * k)};
        Puller p{*entry, first};
        values[k] = p.Fetch(layout, data, k);
    }
    for (IR::Block* const block : program.blocks) {
        for (IR::Inst& inst : block->Instructions()) {
            const IR::Opcode op{inst.GetOpcode()};
            if ((op != IR::Opcode::GetAttribute && op != IR::Opcode::GetAttributeU32) ||
                !IR::IsGeneric(inst.Arg(0).Attribute())) {
                continue;
            }
            const IR::Attribute attr{inst.Arg(0).Attribute()};
            const IR::U32 word{values.at(IR::GenericAttributeIndex(attr))[IR::GenericAttributeElement(attr)]};
            if (op == IR::Opcode::GetAttributeU32) {
                inst.ReplaceUsesWith(word);
            } else {
                IR::IREmitter ir{*block, IR::Block::InstructionList::s_iterator_to(inst)};
                inst.ReplaceUsesWith(ir.BitCast<IR::F32>(word));
            }
        }
    }
}

} // namespace Shader::Optimization
