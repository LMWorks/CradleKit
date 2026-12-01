// SPDX-License-Identifier: GPL-3.0-or-later
// (cradlekit) Geometry stages on a host without them (CgShaderHost.no_geometry_stages; gfx/shader/README.md, "Geometry
// emulation", has the interface the renderer follows). Three translations take part, each right after the storage
// buffer pass (translate_program.cpp):
//   StoreVertex   the vertex stage before the geometry stage also stores every output word to B0, at gl_VertexIndex *
//                 1024 + the attribute's byte address (the attribute space, so an indexed read finds its word)
//   Compute       the geometry stage becomes a compute program: lane x of workgroup (x, y) is input primitive
//                 x + WorkgroupIdX * 32 and geometry invocation y. It reads its inputs from B0 at the slots B1 lists for
//                 the primitive and writes the vertices it emits on stream 0 to its own region of B2 as a list (strips
//                 cut into triangles or segments in order, each triangle's vertices in Vulkan's strip order),
//                 after filling the region with primitives out of the view volume; a vertex that completes no
//                 primitive goes to a spare one after all the regions, which the draw leaves out. And the draw's
//                 arguments to B3 words 0-3 from the input primitive count the renderer put in word 4
//   Draw          the vertex stage that draws B2: each output word the geometry stage writes, from gl_VertexIndex * 1024
// The buffers are storage buffer descriptors of bank GS_EMULATION_BANK at offsets 0x00 (B0), 0x10 (B1), 0x20 (B2) and
// 0x30 (B3), which the reflection reports as CG_SHADER_RES_STORAGE resources of bank 254.
#include <algorithm>
#include <array>
#include <bit>
#include <map>
#include <vector>

#include "shader_recompiler/exception.h"
#include "shader_recompiler/frontend/ir/basic_block.h"
#include "shader_recompiler/frontend/ir/ir_emitter.h"
#include "shader_recompiler/frontend/ir/post_order.h"
#include "shader_recompiler/ir_opt/passes.h"

namespace Shader::Optimization {

thread_local GeometryEmulation g_gs_emulation_mode{GeometryEmulation::None};
thread_local u32 g_gs_emulation_input_vertices{1};
thread_local GeometryEmulationResult g_gs_emulation_result{};

namespace {

constexpr u32 VERTEX_BYTES = 1024;
constexpr u32 B0 = 0x00, B1 = 0x10, B2 = 0x20, B3 = 0x30;

u32 AddBuffer(IR::Program& program, u32 offset, bool written) {
    auto& d{program.info.storage_buffers_descriptors};
    for (size_t i = 0; i < d.size(); ++i) {
        if (d[i].cbuf_index == GS_EMULATION_BANK && d[i].cbuf_offset == offset) {
            d[i].is_written |= written;
            return static_cast<u32>(i);
        }
    }
    if (d.size() >= Info::MAX_SSBOS) {
        throw NotImplementedException("Geometry emulation with no storage buffer binding left");
    }
    d.push_back({.cbuf_index = GS_EMULATION_BANK, .cbuf_offset = offset, .count = 1, .is_written = written});
    return static_cast<u32>(d.size() - 1);
}

// An emitter that also inserts the storage buffer accesses IREmitter has no helpers for, at the same place
struct Emitter {
    IR::Block& block;
    IR::Block::iterator at;
    IR::IREmitter ir;
    Emitter(IR::Block& b, IR::Block::iterator it) : block{b}, at{it}, ir{b, it} {}
    IR::U32 Load(u32 binding, const IR::U32& offset) {
        return IR::U32{IR::Value{&*block.PrependNewInst(at, IR::Opcode::LoadStorage32, {ir.Imm32(binding), offset})}};
    }
    void Store(u32 binding, const IR::U32& offset, const IR::U32& value) {
        block.PrependNewInst(at, IR::Opcode::WriteStorage32, {ir.Imm32(binding), offset, value});
    }
    IR::U32 Bits(const IR::Value& v) {
        return v.Type() == IR::Type::U32 ? IR::U32{v} : ir.BitCast<IR::U32>(IR::F32{v});
    }
    IR::U32 Primitive() {
        return ir.IAdd(ir.IMul(ir.WorkgroupIdX(), ir.Imm32(GS_EMULATION_WORKGROUP)), ir.LocalInvocationIdX());
    }
};

void StoreVertex(IR::Program& program) {
    if (program.stage != Stage::VertexB && program.stage != Stage::VertexA) {
        throw NotImplementedException("Geometry emulation after a stage other than the vertex stage");
    }
    const u32 b0{AddBuffer(program, B0, true)};
    const u32 b3{AddBuffer(program, B3, false)};
    // Match EmitPrologue's default outputs: Position and any written generics start at (0, 0, 0, 1) so a stage that
    // writes only .xy still leaves .zw = (0, 1) for a geometry stage that reads all four components.
    u32 written_generics{0};
    bool indexed_stores{false};
    for (IR::Block* const block : program.blocks) {
        for (const IR::Inst& inst : block->Instructions()) {
            const IR::Opcode op{inst.GetOpcode()};
            if (op == IR::Opcode::SetAttribute) {
                const IR::Attribute attr{inst.Arg(0).Attribute()};
                if (IR::IsGeneric(attr)) {
                    written_generics |= 1u << IR::GenericAttributeIndex(attr);
                }
            } else if (op == IR::Opcode::SetAttributeIndexed) {
                indexed_stores = true;
            }
        }
    }
    if (indexed_stores) {
        written_generics = ~0u;
    }
    IR::Block* const entry{program.blocks.front()};
    auto first{entry->Instructions().begin()};
    while (first != entry->Instructions().end() &&
           (first->GetOpcode() == IR::Opcode::Phi || first->GetOpcode() == IR::Opcode::Prologue)) {
        ++first;
    }
    {
        Emitter e{*entry, first};
        const IR::U32 vstride{e.Load(b3, e.ir.Imm32(20u))};
        const IR::U32 inst{e.ir.GetAttributeU32(IR::Attribute::InstanceId)};
        const IR::U32 slot{e.ir.IAdd(e.ir.IMul(inst, vstride), e.ir.GetAttributeU32(IR::Attribute::VertexId))};
        const IR::U32 base{e.ir.IMul(slot, e.ir.Imm32(VERTEX_BYTES))};
        const IR::U32 zero{e.ir.Imm32(0u)};
        const IR::U32 one{e.ir.Imm32(std::bit_cast<u32>(1.0f))};
        auto init_vec4 = [&](IR::Attribute x) {
            const u32 off{static_cast<u32>(x) * 4};
            e.Store(b0, e.ir.IAdd(base, e.ir.Imm32(off + 0)), zero);
            e.Store(b0, e.ir.IAdd(base, e.ir.Imm32(off + 4)), zero);
            e.Store(b0, e.ir.IAdd(base, e.ir.Imm32(off + 8)), zero);
            e.Store(b0, e.ir.IAdd(base, e.ir.Imm32(off + 12)), one);
        };
        init_vec4(IR::Attribute::PositionX);
        for (u32 g = 0; g < 32; ++g) {
            if ((written_generics & (1u << g)) != 0) {
                init_vec4(IR::Attribute::Generic0X + g * 4);
            }
        }
    }
    for (IR::Block* const block : program.blocks) {
        for (auto it = block->Instructions().begin(); it != block->Instructions().end(); ++it) {
            const IR::Opcode op{it->GetOpcode()};
            if (op != IR::Opcode::SetAttribute && op != IR::Opcode::SetAttributeIndexed) {
                continue;
            }
            Emitter e{*block, std::next(it)};
            const IR::U32 byte{op == IR::Opcode::SetAttribute
                                   ? e.ir.Imm32(static_cast<u32>(it->Arg(0).Attribute()) * 4)
                                   : IR::U32{it->Arg(0)}};
            const IR::U32 vstride{e.Load(b3, e.ir.Imm32(20u))};
            const IR::U32 inst{e.ir.GetAttributeU32(IR::Attribute::InstanceId)};
            const IR::U32 slot{e.ir.IAdd(e.ir.IMul(inst, vstride), e.ir.GetAttributeU32(IR::Attribute::VertexId))};
            e.Store(b0, e.ir.IAdd(e.ir.IMul(slot, e.ir.Imm32(VERTEX_BYTES)), byte), e.Bits(it->Arg(1)));
        }
    }
}

u32 ListVertices(const IR::Program& program) {
    switch (program.output_topology) {
    case OutputTopology::PointList:
        return 1;
    case OutputTopology::LineStrip:
        return 2;
    default:
        return 3;
    }
}

// Primitives a strip of the header's most vertices makes
u32 StripPrimitives(const IR::Program& program) {
    const u32 per{ListVertices(program)}, n{program.output_vertices};
    return n >= per ? n - (per - 1) : 0;
}

void Compute(IR::Program& program) {
    if (program.stage != Stage::Geometry) {
        throw LogicError("Geometry emulation of a stage that is not a geometry stage");
    }
    const u32 input_vertices{g_gs_emulation_input_vertices};
    const u32 b0{AddBuffer(program, B0, false)}, b1{AddBuffer(program, B1, false)};
    const u32 b2{AddBuffer(program, B2, true)}, b3{AddBuffer(program, B3, true)};
    // The output words: the attributes the program's SetAttribute name
    std::map<IR::Attribute, u32> words;
    for (IR::Block* const block : program.blocks) {
        for (IR::Inst& inst : block->Instructions()) {
            if (inst.GetOpcode() == IR::Opcode::SetAttribute) {
                words.emplace(inst.Arg(0).Attribute(), 0);
            } else if (inst.GetOpcode() == IR::Opcode::SetAttributeIndexed) {
                throw NotImplementedException("Geometry emulation of an output at a computed address");
            }
        }
    }
    u32 n_words{0};
    for (auto& [attr, k] : words) {
        k = n_words++;
    }
    const GeometryEmulationResult layout{GeometryEmulationLayout(program, input_vertices)};
    g_gs_emulation_result = layout;
    const u32 per{layout.list};
    const u32 primitives{StripPrimitives(program)};
    const u32 invocations{std::max(program.invocations, 1u)};
    // Local memory after the program's own: the vertex being written, the two before it, the vertices since the last
    // cut, the primitives written
    const u32 base{(program.local_memory_size + 3) / 4};
    const u32 cur{base}, prev1{base + n_words}, prev2{base + 2 * n_words}, n_at{base + 3 * n_words}, t_at{n_at + 1};
    program.local_memory_size = (t_at + 1) * 4;

    IR::Block* const entry{program.blocks.front()};
    auto first{entry->Instructions().begin()};
    while (first != entry->Instructions().end() &&
           (first->GetOpcode() == IR::Opcode::Phi || first->GetOpcode() == IR::Opcode::Prologue)) {
        ++first;
    }
    {
        Emitter e{*entry, first};
        IR::IREmitter& ir{e.ir};
        ir.WriteLocal(ir.Imm32(n_at), ir.Imm32(0u));
        ir.WriteLocal(ir.Imm32(t_at), ir.Imm32(0u));
        for (const auto& [attr, k] : words) {
            const bool is_w{attr == IR::Attribute::PositionW ||
                            (IR::IsGeneric(attr) && IR::GenericAttributeElement(attr) == 3)};
            ir.WriteLocal(ir.Imm32(cur + k), ir.Imm32(is_w ? std::bit_cast<u32>(1.0f) : 0u));
        }
        // The draw's arguments (every lane writes the same words) and the region's primitives out of view
        const IR::U32 p_count{e.Load(b3, ir.Imm32(16u))};
        const IR::U32 inst_count{ir.UMax(e.Load(b3, ir.Imm32(24u)), ir.Imm32(1u))};
        const IR::U32 total_prims{ir.IMul(p_count, inst_count)};
        const IR::U32 count{ir.IMul(total_prims, ir.Imm32(invocations * layout.region_vertices))};
        e.Store(b3, ir.Imm32(0u), count);
        e.Store(b3, ir.Imm32(4u), ir.Imm32(1u));
        e.Store(b3, ir.Imm32(8u), ir.Imm32(0u));
        e.Store(b3, ir.Imm32(12u), ir.Imm32(0u));
        const IR::U32 prim{e.Primitive()};
        const IR::U1 in_range{ir.ILessThan(prim, p_count, false)};
        const IR::U32 global_prim{ir.IAdd(ir.IMul(ir.WorkgroupIdZ(), p_count), prim)};
        const IR::U32 region{ir.Select(
            in_range,
            ir.IMul(ir.IAdd(ir.IMul(global_prim, ir.Imm32(invocations)), ir.WorkgroupIdY()),
                    ir.Imm32(layout.region_vertices)),
            count)};
        constexpr std::array<f32, 4> OUT_OF_VIEW{2.0f, 2.0f, 2.0f, 1.0f};
        for (u32 v = 0; v < layout.region_vertices; ++v) {
            const IR::U32 at{ir.IMul(ir.IAdd(region, ir.Imm32(v)), ir.Imm32(VERTEX_BYTES))};
            for (u32 c = 0; c < 4; ++c) {
                const u32 byte{(static_cast<u32>(IR::Attribute::PositionX) + c) * 4};
                e.Store(b2, ir.IAdd(at, ir.Imm32(byte)), ir.Imm32(std::bit_cast<u32>(OUT_OF_VIEW[c])));
            }
        }
    }
    for (IR::Block* const block : program.blocks) {
        for (auto it = block->Instructions().begin(); it != block->Instructions().end();) {
            IR::Inst& inst{*it};
            switch (inst.GetOpcode()) {
            case IR::Opcode::GetAttribute:
            case IR::Opcode::GetAttributeU32:
            case IR::Opcode::GetAttributeIndexed: {
                Emitter e{*block, it};
                IR::IREmitter& ir{e.ir};
                const bool indexed{inst.GetOpcode() == IR::Opcode::GetAttributeIndexed};
                IR::U32 value;
                if (!indexed && inst.Arg(0).Attribute() == IR::Attribute::PrimitiveId) {
                    value = e.Primitive();
                } else {
                    const IR::U32 vertex{inst.Arg(1)};
                    const IR::U32 list_at{ir.IMul(
                        ir.IAdd(ir.IMul(e.Primitive(), ir.Imm32(input_vertices)), vertex), ir.Imm32(4u))};
                    const IR::U32 vstride{e.Load(b3, ir.Imm32(20u))};
                    const IR::U32 slot{ir.IAdd(ir.IMul(ir.WorkgroupIdZ(), vstride), e.Load(b1, list_at))};
                    const IR::U32 byte{indexed ? IR::U32{inst.Arg(0)}
                                               : ir.Imm32(static_cast<u32>(inst.Arg(0).Attribute()) * 4)};
                    value = e.Load(b0, ir.IAdd(ir.IMul(slot, ir.Imm32(VERTEX_BYTES)), byte));
                }
                const bool raw{inst.GetOpcode() == IR::Opcode::GetAttributeU32};
                inst.ReplaceUsesWith(raw ? IR::Value{value} : IR::Value{ir.BitCast<IR::F32>(value)});
                ++it;
                continue;
            }
            case IR::Opcode::InvocationId: {
                Emitter e{*block, it};
                inst.ReplaceUsesWith(e.ir.WorkgroupIdY());
                ++it;
                continue;
            }
            case IR::Opcode::InvocationInfo: {
                Emitter e{*block, it};
                inst.ReplaceUsesWith(e.ir.Imm32(input_vertices << 16));
                ++it;
                continue;
            }
            case IR::Opcode::SetAttribute: {
                Emitter e{*block, it};
                e.ir.WriteLocal(e.ir.Imm32(cur + words.at(inst.Arg(0).Attribute())), e.Bits(inst.Arg(1)));
                inst.Invalidate();
                it = block->Instructions().erase(it);
                continue;
            }
            case IR::Opcode::EndPrimitive: {
                Emitter e{*block, it};
                e.ir.WriteLocal(e.ir.Imm32(n_at), e.ir.Imm32(0u));
                inst.Invalidate();
                it = block->Instructions().erase(it);
                continue;
            }
            case IR::Opcode::EmitVertex: {
                // (stream 0 only: what another stream emits is not drawn, as it is not without transform feedback)
                const IR::Value stream{inst.Arg(0)};
                if (stream.IsImmediate() && stream.U32() != 0) {
                    inst.Invalidate();
                    it = block->Instructions().erase(it);
                    continue;
                }
                Emitter e{*block, it};
                IR::IREmitter& ir{e.ir};
                const IR::U32 p_count{e.Load(b3, ir.Imm32(16u))};
                const IR::U32 n{ir.LoadLocal(ir.Imm32(n_at))}, t{ir.LoadLocal(ir.Imm32(t_at))};
                const IR::U1 is_s0{stream.IsImmediate() ? ir.Imm1(true) : ir.IEqual(IR::U32{stream}, ir.Imm32(0u))};
                IR::U1 ok{ir.LogicalAnd(ir.ILessThan(e.Primitive(), p_count, false),
                                        ir.ILessThan(t, ir.Imm32(primitives), false))};
                if (per > 1) {
                    ok = ir.LogicalAnd(ok, ir.IGreaterThanEqual(n, ir.Imm32(per - 1), false));
                }
                if (!stream.IsImmediate()) {
                    ok = ir.LogicalAnd(ok, is_s0);
                }
                // (a vertex that completes no primitive, or one past the most, goes to the spare region after
                // all instances' regions, which the draw leaves out)
                const IR::U32 inst_count{ir.UMax(e.Load(b3, ir.Imm32(24u)), ir.Imm32(1u))};
                const IR::U32 global_prim{ir.IAdd(ir.IMul(ir.WorkgroupIdZ(), p_count), e.Primitive())};
                const IR::U32 region{ir.IMul(ir.IAdd(ir.IMul(global_prim, ir.Imm32(invocations)), ir.WorkgroupIdY()),
                                             ir.Imm32(layout.region_vertices))};
                const IR::U32 spare{ir.IMul(ir.IMul(p_count, inst_count), ir.Imm32(invocations * layout.region_vertices))};
                const IR::U32 first_vertex{ir.Select(ok, ir.IAdd(region, ir.IMul(t, ir.Imm32(per))), spare)};
                // (triangle i of a strip, i = n - 2, as Vulkan orders it: v_i, v_i+1, v_i+2, the last two swapped
                // when i is odd, so the provoking vertex is v_i and the winding the strip's)
                const IR::U1 odd{ir.INotEqual(ir.BitwiseAnd(n, ir.Imm32(1u)), ir.Imm32(0u))};
                for (const auto& [attr, k] : words) {
                    const IR::U32 c{ir.LoadLocal(ir.Imm32(cur + k))};
                    std::vector<IR::U32> order;
                    if (per == 3) {
                        const IR::U32 p1{ir.LoadLocal(ir.Imm32(prev1 + k))};
                        const IR::U32 p2{ir.LoadLocal(ir.Imm32(prev2 + k))};
                        order = {p2, IR::U32{ir.Select(odd, c, p1)}, IR::U32{ir.Select(odd, p1, c)}};
                        ir.WriteLocal(ir.Imm32(prev2 + k), IR::U32{ir.Select(is_s0, p1, p2)});
                        ir.WriteLocal(ir.Imm32(prev1 + k), IR::U32{ir.Select(is_s0, c, p1)});
                    } else if (per == 2) {
                        const IR::U32 p1{ir.LoadLocal(ir.Imm32(prev1 + k))};
                        order = {p1, c};
                        ir.WriteLocal(ir.Imm32(prev1 + k), IR::U32{ir.Select(is_s0, c, p1)});
                    } else {
                        order = {c};
                    }
                    for (u32 v = 0; v < per; ++v) {
                        const IR::U32 at{ir.IMul(ir.IAdd(first_vertex, ir.Imm32(v)), ir.Imm32(VERTEX_BYTES))};
                        e.Store(b2, ir.IAdd(at, ir.Imm32(static_cast<u32>(attr) * 4)), order[v]);
                    }
                }
                ir.WriteLocal(ir.Imm32(n_at), IR::U32{ir.Select(is_s0, ir.IAdd(n, ir.Imm32(1u)), n)});
                ir.WriteLocal(ir.Imm32(t_at), IR::U32{ir.Select(ok, ir.IAdd(t, ir.Imm32(1u)), t)});
                inst.Invalidate();
                it = block->Instructions().erase(it);
                continue;
            }
            default:
                ++it;
                continue;
            }
        }
    }
}

} // Anonymous namespace

GeometryEmulationResult GeometryEmulationLayout(const IR::Program& program, u32 input_vertices) {
    const u32 per{ListVertices(program)};
    return {.input_vertices = input_vertices, .region_vertices = StripPrimitives(program) * per, .list = per};
}

void GeometryEmulationPass(IR::Program& program) {
    switch (g_gs_emulation_mode) {
    case GeometryEmulation::StoreVertex:
        return StoreVertex(program);
    case GeometryEmulation::Compute:
        return Compute(program);
    default:
        return;
    }
}

// The compute program's own state, at the end of the translation (the passes before, the NVN driver bank's storage
// buffer slots among them, took it for the geometry stage it was)
void GeometryEmulationFinish(IR::Program& program) {
    if (g_gs_emulation_mode != GeometryEmulation::Compute || program.stage != Stage::Geometry) {
        return;
    }
    program.stage = Stage::Compute;
    program.workgroup_size = {GS_EMULATION_WORKGROUP, 1, 1};
    program.is_geometry_passthrough = false;
    program.info.loads = {};
    program.info.stores = {};
    program.info.passthrough = {};
    program.info.loads_indexed_attributes = false;
    program.info.stores_indexed_attributes = false;
    program.info.uses_workgroup_id = true;
    program.info.uses_local_invocation_id = true;
    program.info.uses_local_memory = true;
}

IR::Program GeometryEmulationDraw(ObjectPool<IR::Inst>& inst_pool, ObjectPool<IR::Block>& block_pool,
                                  const IR::Program& geometry) {
    std::vector<IR::Attribute> attrs;
    for (IR::Block* const block : geometry.blocks) {
        for (const IR::Inst& inst : block->Instructions()) {
            if (inst.GetOpcode() == IR::Opcode::SetAttribute) {
                attrs.push_back(inst.Arg(0).Attribute());
            } else if (inst.GetOpcode() == IR::Opcode::SetAttributeIndexed) {
                throw NotImplementedException("Geometry emulation of an output at a computed address");
            }
        }
    }
    std::ranges::sort(attrs);
    attrs.erase(std::unique(attrs.begin(), attrs.end()), attrs.end());
    g_gs_emulation_result = GeometryEmulationLayout(geometry, g_gs_emulation_input_vertices);

    IR::Program program;
    program.stage = Stage::VertexB;
    program.output_topology = geometry.output_topology;
    program.output_vertices = geometry.output_vertices;
    program.invocations = geometry.invocations;
    const u32 b2{AddBuffer(program, B2, false)};
    IR::Block* const block{block_pool.Create(inst_pool)};
    {
        Emitter e{*block, block->end()};
        IR::IREmitter& ir{e.ir};
        const IR::U32 at{ir.IMul(ir.GetAttributeU32(IR::Attribute::VertexId), ir.Imm32(VERTEX_BYTES))};
        for (const IR::Attribute attr : attrs) {
            const IR::U32 word{e.Load(b2, ir.IAdd(at, ir.Imm32(static_cast<u32>(attr) * 4)))};
            ir.SetAttribute(attr, ir.BitCast<IR::F32>(word), ir.Imm32(0u));
        }
    }
    IR::Block* const ret{block_pool.Create(inst_pool)};
    IR::IREmitter{*ret}.Epilogue();
    block->AddBranch(ret);
    auto& node{program.syntax_list.emplace_back()};
    node.type = IR::AbstractSyntaxNode::Type::Block;
    node.data.block = block;
    auto& merge{program.syntax_list.emplace_back()};
    merge.type = IR::AbstractSyntaxNode::Type::Block;
    merge.data.block = ret;
    program.syntax_list.emplace_back().type = IR::AbstractSyntaxNode::Type::Return;
    program.blocks = {block, ret};
    program.post_order_blocks = PostOrder(program.syntax_list.front());
    return program;
}

} // namespace Shader::Optimization
