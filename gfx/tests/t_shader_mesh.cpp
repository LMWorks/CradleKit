// SPDX-License-Identifier: GPL-3.0-or-later
// NVN 2's task and mesh stages through the translator (no GPU, no game code): hand-made stages as the console's driver
// hands them (the control section with the stage's threads, payload bytes, most vertices and primitives and output
// topology at +0x58 .. +0x62, the code area with its program header, then Ampere instructions that write the stage
// buffer with ISBEWR). A mesh stage that writes one triangle (its count and index bytes into the map, its vertices'
// positions and generic 0 into the attribute lines) translates to a SPIR-V MeshEXT entry point whose reflection has its
// limits and topology, and with the header-only stage bound with it, the per-primitive generics its output map names;
// a task stage that starts one mesh workgroup translates to a TaskEXT entry point with its mesh stage's control section
// and is refused without it; the header-only stage alone is CG_SHADER_HEADER_ONLY; the pixel stage after the mesh
// stage reads those generics per primitive (PerPrimitiveEXT). The same stages are drawn on a GPU by t_core_vk.
#include <stdlib.h>
#include <string.h>

#include <vector>

#include "t.h"
#include "cradlegfx/shader.h"

namespace {

constexpr uint64_t G7 = 7ull << 12, RZ = 255;
struct Insn { uint64_t lo, hi; };
Insn mov_int(uint64_t rd, uint32_t imm) { return {0x802 | G7 | rd << 16 | (uint64_t)imm << 32, 0xfull << 8}; }
Insn mov_f(uint64_t rd, float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    return mov_int(rd, u);
}
// ISBEWR [RZ + offset], Rb: region 3 the attributes (.32), 0 the map (.32 or a byte); .O (the output region) always
Insn isbewr(uint32_t offset, uint64_t rb, int attr, int is32) {
    return {0x927 | G7 | RZ << 16 | RZ << 24 | rb << 32 | (uint64_t)offset << 40,
            (is32 ? 1ull << 11 : 0) | (attr ? 3ull << 12 : 0) | 1ull << 15};
}
// IPA Rd, a[addr] (constant frequency: flat)
Insn ipa(uint64_t rd, uint64_t addr) { return {0x326 | G7 | rd << 16 | RZ << 24 | RZ << 32, addr / 4 | 1ull << 14}; }

struct Stage { std::vector<uint8_t> ctl, code; };
// A graphics stage of NVN 2: control section, the program header, the instructions, EXIT and the closing self-branch
Stage make_stage(uint32_t stage, const uint8_t sph[0x80], std::vector<Insn> insns, int header_only = 0) {
    Stage s;
    s.ctl.assign(CG_SHADER_CONTROL_SIZE, 0);
    s.code.assign(sph, sph + 0x80);
    if (!header_only) insns.push_back({0x947 | G7 | 0xfffffffffff0ull << 32, 0x0383ffffull});   // (after EXIT below)
    insns.insert(insns.end() - (header_only ? 0 : 1), Insn{0x94d | G7, 7ull << 23});           // EXIT
    for (const Insn &i : insns) {
        uint8_t b[16];
        memcpy(b, &i.lo, 8), memcpy(b + 8, &i.hi, 8);
        s.code.insert(s.code.end(), b, b + 16);
    }
    auto put32 = [&](uint32_t at, uint32_t v) { memcpy(s.ctl.data() + at, &v, 4); };
    put32(0, 0x98761234), put32(4, 0xc9);
    put32(0x38, (uint32_t)s.code.size()), put32(0x40, (uint32_t)s.code.size()), put32(0x44, (uint32_t)s.code.size());
    const uint16_t st = (uint16_t)stage;
    memcpy(s.ctl.data() + 0x56, &st, 2);
    return s;
}
// The task and mesh fields: threads and payload bytes (+0x58), most primitives and vertices (+0x60), whether a mesh
// stage has a task stage (+0x5e) and a primitive's vertices (+0x5f: 1 point, 2 line, 3 triangle)
void mesh_fields(Stage &s, uint32_t threads, uint32_t payload, uint32_t prims, uint32_t verts, int has_task, int corners) {
    const uint32_t w58 = threads | payload << 16, w60 = prims | verts << 16;
    memcpy(s.ctl.data() + 0x58, &w58, 4), memcpy(s.ctl.data() + 0x60, &w60, 4);
    s.ctl[0x5e] = (uint8_t)has_task, s.ctl[0x5f] = (uint8_t)corners;
}
struct Sph {   // program headers (Eden's program_header.h): VTG type 1 (vertex) or the fragment one
    uint8_t b[0x80] = {};
    explicit Sph(int fragment) {
        const uint32_t w0 = (fragment ? 2u : 1u) | 3u << 5 | (fragment ? 5u : 1u) << 10;
        memcpy(b, &w0, 4);
    }
    void vtg_out(uint32_t i) { b[0x36 + i / 2] |= (uint8_t)(0xf << (i % 2 * 4)); }
    void vtg_pos_out() { b[0x35] |= 0xf0; }
};

// The mesh stage: one triangle over (-1, -1), (3, -1), (-1, 3), each vertex's generic 0 (0, 1, 0, 1); its attribute
// lines are the position's four, then generic 0's (line L of vertex v at byte 0x80 L + 4 v)
Stage mesh_stage(int has_task) {
    Sph h(0);
    h.vtg_pos_out(), h.vtg_out(0);
    std::vector<Insn> k = {mov_int(0, 1), isbewr(3, 0, 0, 1)};   // the primitive count (the map's word at byte 3)
    for (uint32_t i = 0; i < 3; i++) k.push_back(mov_int(1, i)), k.push_back(isbewr(4 + i, 1, 0, 0));   // its indices
    const float pos[3][4] = {{-1, -1, 0, 1}, {3, -1, 0, 1}, {-1, 3, 0, 1}}, col[4] = {0, 1, 0, 1};
    for (uint32_t v = 0; v < 3; v++)
        for (uint32_t l = 0; l < 8; l++) k.push_back(mov_f(2, l < 4 ? pos[v][l] : col[l - 4])), k.push_back(isbewr(0x80 * l + 4 * v, 2, 1, 1));
    Stage s = make_stage(CG_SHADER_MESH, h.b, k);
    mesh_fields(s, 1, 0, 1, 3, has_task, 3);
    return s;
}
// The task stage: starts `launches` mesh workgroups (the payload's word 1)
Stage task_stage(uint32_t launches) {
    Sph h(0);
    Stage s = make_stage(CG_SHADER_TASK, h.b, {mov_int(0, launches), isbewr(4, 0, 1, 1)});
    mesh_fields(s, 1, 16, 0, 0, 0, 0);
    return s;
}
// The header-only stage bound with the mesh stage: its output map names generic 1 per primitive
Stage primitive_stage() {
    Sph h(0);
    h.vtg_out(1);
    return make_stage(CG_SHADER_FRAGMENT, h.b, {}, 1);
}

int has_word(const uint32_t *w, size_t n, uint32_t opcode, uint32_t operand_at, uint32_t value) {
    for (size_t i = 5; i < n;) {
        uint32_t wc = w[i] >> 16, op = w[i] & 0xffff;
        if (!wc || i + wc > n) return 0;
        if (op == opcode && operand_at < wc && w[i + operand_at] == value) return 1;
        i += wc;
    }
    return 0;
}

void mesh_tests() {
    Stage mesh = mesh_stage(1), task = task_stage(1), prim = primitive_stage();
    CgShaderResult *r = nullptr;
    // the header-only stage alone: not a stage to translate
    CgShaderCode pc = {prim.ctl.data(), prim.code.data(), (uint32_t)prim.code.size(), 0};
    T_EQ_U64(cg_shader_translate(&pc, nullptr, nullptr, 0, &r), CG_SHADER_HEADER_ONLY);
    cg_shader_free(r);
    // the mesh stage with its task stage's control section and the primitive header
    CgShaderStageInfo info;
    memset(&info, 0, sizeof info);
    info.task_control = task.ctl.data(), info.primitive_header = prim.code.data();
    CgShaderCode mc = {mesh.ctl.data(), mesh.code.data(), (uint32_t)mesh.code.size(), 0};
    T_EQ_U64(cg_shader_stage(&mc), CG_SHADER_MESH);
    CgShaderStatus st = cg_shader_translate(&mc, &info, nullptr, 0, &r);
    T_EQ_U64(st, CG_SHADER_OK);
    if (st != CG_SHADER_OK) fprintf(stderr, "mesh: %s\n", cg_shader_reason(r));
    uint32_t prim_generics = 0, mesh_outputs = 0;
    if (st == CG_SHADER_OK) {
        const CgShaderReflection *rf = cg_shader_reflection(r);
        size_t n = 0;
        const uint32_t *w = cg_shader_spirv(r, &n);
        T_EQ_U64(rf->stage, CG_SHADER_MESH);
        T_EQ_U64(rf->workgroup[0], 1);
        T_EQ_U64(rf->mesh_topology, 4);   // triangles (GL's number)
        T_EQ_U64(rf->mesh_max_vertices, 3);
        T_EQ_U64(rf->mesh_max_primitives, 3);   // (the mesh registers keep the larger of the two for both)
        T_EQ_U64(rf->mesh_primitive_generics, 1u << 1);
        T_CHECK(rf->outputs & 1);
        prim_generics = rf->mesh_primitive_generics, mesh_outputs = rf->outputs;
        T_CHECK(has_word(w, n, 15, 1, 5365));   // OpEntryPoint MeshEXT
        T_CHECK(has_word(w, n, 17, 1, 5283));   // OpCapability MeshShadingEXT
    }
    cg_shader_free(r);
    // without the primitive header: no per-primitive generics
    info.primitive_header = nullptr;
    st = cg_shader_translate(&mc, &info, nullptr, 0, &r);
    T_EQ_U64(st, CG_SHADER_OK);
    if (st == CG_SHADER_OK) T_EQ_U64(cg_shader_reflection(r)->mesh_primitive_generics, 0);
    cg_shader_free(r);
    // a mesh stage without a task stage
    Stage alone = mesh_stage(0);
    CgShaderCode ac = {alone.ctl.data(), alone.code.data(), (uint32_t)alone.code.size(), 0};
    T_EQ_U64(cg_shader_translate(&ac, nullptr, nullptr, 0, &r), CG_SHADER_OK);
    cg_shader_free(r);
    // the task stage: with its mesh stage's control section, and refused without it
    CgShaderCode tc = {task.ctl.data(), task.code.data(), (uint32_t)task.code.size(), 0};
    T_EQ_U64(cg_shader_stage(&tc), CG_SHADER_TASK);
    T_EQ_U64(cg_shader_translate(&tc, nullptr, nullptr, 0, &r), CG_SHADER_UNSUPPORTED);
    cg_shader_free(r);
    memset(&info, 0, sizeof info);
    info.mesh_control = mesh.ctl.data();
    st = cg_shader_translate(&tc, &info, nullptr, 0, &r);
    T_EQ_U64(st, CG_SHADER_OK);
    if (st != CG_SHADER_OK) fprintf(stderr, "task: %s\n", cg_shader_reason(r));
    if (st == CG_SHADER_OK) {
        size_t n = 0;
        const uint32_t *w = cg_shader_spirv(r, &n);
        T_EQ_U64(cg_shader_reflection(r)->stage, CG_SHADER_TASK);
        T_CHECK(has_word(w, n, 15, 1, 5364));   // OpEntryPoint TaskEXT
    }
    cg_shader_free(r);
    // the pixel stage after it: generic 0 per vertex, generic 1 per primitive
    Sph fh(1);
    fh.b[0x18] = 0x55, fh.b[0x19] = 0x55, fh.b[0x48] |= 0xf;   // generics 0 and 1 constant; target 0
    Stage fs = make_stage(CG_SHADER_FRAGMENT, fh.b, {ipa(0, 0x80), ipa(1, 0x84), ipa(2, 0x88), ipa(3, 0x9c)});
    CgShaderCode fc = {fs.ctl.data(), fs.code.data(), (uint32_t)fs.code.size(), 0};
    memset(&info, 0, sizeof info);
    info.per_primitive_generics = prim_generics;
    (void)mesh_outputs;
    st = cg_shader_translate(&fc, &info, nullptr, 0, &r);
    T_EQ_U64(st, CG_SHADER_OK);
    if (st == CG_SHADER_OK) {
        size_t n = 0;
        const uint32_t *w = cg_shader_spirv(r, &n);
        T_CHECK(has_word(w, n, 71, 2, 5271));   // OpDecorate PerPrimitiveEXT
    }
    cg_shader_free(r);
}

}   // namespace

int main(void) {
    mesh_tests();
    return T_DONE();
}
