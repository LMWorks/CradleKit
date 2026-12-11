// SPDX-License-Identifier: GPL-3.0-or-later
// The pass builder's rules as small programs (gfx/core/pass.cpp): each writes a recording, forms its passes and
// checks them. No GPU, no game. Every rule with a switch is also run with it off, which must give the old count.
#include "t.h"
#include "core/core_int.h"

#include <algorithm>
#include <vector>

using namespace cg;

namespace {

uint8_t buf[1 << 16] __attribute__((aligned(8)));
CgRecWriter w;
Bindless bt;
ProgramSummary prog;   // program 1: vertex and fragment, reads uniform slot 0 and texture slot 0
ProgramSummary prog_v; // program 2: as 1, and its vertex stage reads attribute 0
ProgramSummary prog_h; // program 3: NVN 2's way: its fragment stage reads a texture whose handle is in uniform slot 0
                       // (bank 3) at 0, ORed with a sampler word at 8
ProgramSummary prog_u; // program 4: as 3, with a handle the builder cannot read (computed per draw)
ProgramSummary prog_c; // program 5: as 1, its pixel stage writing colour target 0 only (its output map)
ProgramSummary prog_w; // program 6: fragment storage-buffer writes with no unknown textures
ProgramSummary prog_cs; // program 9: ready, compute stage only (no graphics stage: a zero graphics mask)
ProgramSummary prog_nr; // program 10: as 9 but not ready yet (the builder must assume every graphics read)
// (programs 7 and 8 have no reflection)
const ProgramSummary *progs[] = {nullptr, &prog, &prog_v, &prog_h, &prog_u, &prog_c, &prog_w, nullptr, nullptr,
                                 &prog_cs, &prog_nr};
alignas(4) uint8_t cpu_mem[4096];  // CPU-visible bytes at CPU_AT (index data)
const uint64_t CPU_AT = 0x6000000;
const uint8_t *cpu_bytes(void *user, uint64_t a, uint64_t n) {
    (void)user;
    return a >= CPU_AT && a + n <= CPU_AT + sizeof cpu_mem ? cpu_mem + (a - CPU_AT) : nullptr;
}

void start() { w = CgRecWriter{buf, sizeof buf, 0, 0}; }

CgImage image(uint64_t addr, uint32_t w_, uint32_t h, uint32_t fmt = 0x25) {
    CgImage i;
    memset(&i, 0, sizeof i);
    i.addr = addr, i.size = (uint64_t)w_ * h * 4, i.layer_size = i.size, i.format = fmt, i.target = 1;
    i.width = w_, i.height = h, i.depth = 1, i.levels = 1, i.layers = 1;
    return i;
}
CgView whole() {
    CgView v;
    memset(&v, 0, sizeof v);
    v.target = 0xff;
    return v;
}

void targets(const CgImage *c0, const CgImage *c1 = nullptr, int ncolor = -1) {
    CgRecTargets *t = (CgRecTargets *)cg_rec_put(&w, CG_REC_TARGETS, sizeof(CgRecTargets));
    t->ncolor = ncolor >= 0 ? (uint32_t)ncolor : c1 ? 2 : c0 ? 1 : 0;
    if (c0) t->has_color[0] = 1, t->color[0] = *c0, t->color_view[0] = whole();
    if (c1) t->has_color[1] = 1, t->color[1] = *c1, t->color_view[1] = whole();
}
void program(uint32_t id = 1) { ((CgRecProgram *)cg_rec_put(&w, CG_REC_PROGRAM, sizeof(CgRecProgram)))->program = id; }
void vertex_setup(uint64_t vb, uint64_t size, uint32_t stride) {
    CgRecVattr *a = (CgRecVattr *)cg_rec_put(&w, CG_REC_VATTR, sizeof(CgRecVattr));
    a->first = 0, a->n = 1, a->a[0] = CgVattr{0x25, 0, 0};   // RGBA8 at offset 0 of stream 0
    CgRecVstream *s = (CgRecVstream *)cg_rec_put(&w, CG_REC_VSTREAM, sizeof(CgRecVstream));
    s->first = 0, s->n = 1, s->stride[0] = stride;
    CgRecVbuf *v = (CgRecVbuf *)cg_rec_put(&w, CG_REC_VBUF, sizeof(CgRecVbuf));
    v->first = 0, v->n = 1, v->r[0] = CgRange{vb, size};
}
void draw_idx(uint64_t ibuf, int count) {
    CgRecDrawIdx *d = (CgRecDrawIdx *)cg_rec_put(&w, CG_REC_DRAW_IDX, sizeof(CgRecDrawIdx));
    d->prim = 4, d->index_type = 1, d->count = count, d->instances = 1, d->ibuf = ibuf;
}
void update_bytes(uint64_t dst, const void *src, uint64_t size) {
    CgRecUpdate *u = (CgRecUpdate *)cg_rec_put(&w, CG_REC_UPDATE, sizeof(CgRecUpdate) + size);
    u->dst = dst, u->size = size;
    memcpy(u + 1, src, size);
}
void ubo(uint64_t addr, uint64_t size) {
    CgRecBuf *b = (CgRecBuf *)cg_rec_put(&w, CG_REC_UBO, sizeof(CgRecBuf));
    b->stage = CG_STAGE_FS, b->index = 0, b->r = CgRange{addr, size};
}
// texture id in the fragment stage's first slot: NVN 1's bank 2 given inline, the handle at 0x20
void tex(uint32_t id) {
    CgRecConst *k = (CgRecConst *)cg_rec_put(&w, CG_REC_CONST, sizeof(CgRecConst) + 0x120);
    k->stage = CG_STAGE_FS, k->bank = 2, k->size = 0x120;
    memcpy((uint8_t *)(k + 1) + 0x20, &id, 4);
}
void draw() {
    CgRecDraw *d = (CgRecDraw *)cg_rec_put(&w, CG_REC_DRAW, sizeof(CgRecDraw));
    d->prim = 4, d->count = 3, d->instances = 1;
}
void update(uint64_t dst, uint64_t size, uint8_t fill = 0) {
    CgRecUpdate *u = (CgRecUpdate *)cg_rec_put(&w, CG_REC_UPDATE, sizeof(CgRecUpdate) + size);
    u->dst = dst, u->size = size;
    memset(u + 1, fill, size);
}
void clear_color(int slot) {
    CgRecClearColor *c = (CgRecClearColor *)cg_rec_put(&w, CG_REC_CLEAR_COLOR, sizeof(CgRecClearColor));
    c->slot = slot, c->mask = 0xf, c->c.f[0] = 1;
}
void scissor(int x, int y, int ww, int hh) {
    CgRecScissors *s = (CgRecScissors *)cg_rec_put(&w, CG_REC_SCISSORS, sizeof(CgRecScissors));
    s->first = 0, s->n = 1, s->r[0][0] = x, s->r[0][1] = y, s->r[0][2] = ww, s->r[0][3] = hh;
}

const uint64_t SCR = 0x8000000, SCR_BYTES = 1 << 20;

Schedule run(int no_merge = 0, int no_hoist = 0, int no_clear = 0, int versions = 0, int no_handles = 0, int no_fold = 0,
             int skip_feedback = 0, const VirtMap *virt = nullptr,
             std::vector<std::vector<uint64_t>> *resolved_out = nullptr) {
    cg_rec_end(&w);
    T_CHECK(cg_rec_valid(buf, w.used));
    BuildEnv env = {&bt, progs, std::size(progs), no_merge, no_hoist, no_clear, 0, versions ? SCR : 0, versions ? SCR + SCR_BYTES : 0,
                    cpu_bytes, nullptr, no_fold, no_handles};
    env.skip_feedback_count = skip_feedback;
    env.virt = virt;
    Schedule s;
    BuildState st;   // each program starts from NVN's defaults
    const void *r[1] = {buf};
    size_t n[1] = {w.used};
    std::vector<std::vector<uint64_t>> local_resolved;
    auto *resolved = resolved_out ? resolved_out : &local_resolved;
    VirtStats stats{};
    if (virt) virt_resolve_recs(*virt, r, n, 1, resolved, &stats);
    build_passes(env, &st, r, n, 1, &s);
    return s;
}

const uint64_t RT = 0x1000000, RT2 = 0x2000000, UB = 0x3000000, TEX = 0x4000000;

// A transfer in a second recording can still query reads accumulated by the first recording's open pass.
void late_transfer() {
    CgImage a = image(RT, 64, 64);
    start();
    targets(&a);
    program();
    ubo(UB, 256);
    draw();
    cg_rec_end(&w);
    const size_t split = w.used;
    update(UB, 16);
    cg_rec_end(&w);
    const void *recs[] = {buf, buf + split};
    const size_t sizes[] = {split, w.used - split};
    T_CHECK(cg_rec_valid(recs[0], sizes[0]) && cg_rec_valid(recs[1], sizes[1]));
    for (int mode : {0, 1, 2}) {
        const bool versions = mode != 0, usable = mode == 1;
        BuildEnv env = {&bt, progs, 6, 0, 0, 0, 0, versions ? SCR : 0, versions ? SCR + SCR_BYTES : 0,
                        cpu_bytes, nullptr, 0, 0};
        Schedule s;
        BuildState st;
        struct Scratch { bool usable; unsigned calls = 0; } scratch{usable};
        env.scratch_user = &scratch;
        env.prepare_scratch = [](void *user) {
            auto &scratch = *static_cast<Scratch *>(user);
            scratch.calls++;
            return scratch.usable;
        };
        build_passes(env, &st, recs, sizes, 2, &s);
        T_EQ_U64(s.splits_dep, !usable);
        T_EQ_U64(s.versions, usable);
        T_EQ_U64(s.version_writebacks, usable);
        T_EQ_U64(scratch.calls, versions);
    }
}

// Rule 1: binding the same targets again, with a trailing empty slot, or after an empty binding, keeps the pass.
void rule1_rebind() {
    CgImage a = image(RT, 64, 64);
    start();
    program();
    targets(&a), draw();
    targets(&a), draw();               // the same again
    targets(&a, nullptr, 3), draw();   // trailing empty slots
    targets(nullptr), targets(&a), draw();   // an empty binding, then the same targets: still pending
    Schedule s = run();
    T_EQ_U64(s.passes.size(), 1);
    T_EQ_U64(s.target_merges, 3);   // the empty binding is pending, not a merge
    T_EQ_U64(s.passes[0].draws, 4);
    Schedule off = run(1);
    T_EQ_U64(off.passes.size(), 4);    // the switch off: every binding ends the pass (the empty one makes none)
}

// Rule 1: other targets end the pass; an empty binding followed by a draw ends it too.
void rule1_change() {
    CgImage a = image(RT, 64, 64), b = image(RT2, 64, 64);
    start();
    program();
    targets(&a), draw();
    targets(&b), draw();
    targets(&a), draw();
    Schedule s = run();
    T_EQ_U64(s.passes.size(), 3);
    T_EQ_U64(s.passes[1].begun_by, SPLIT_TARGETS);
}

// Rule 2: an update whose bytes no draw of the pass read goes before the pass; one that a draw read splits it.
void rule2_hoist() {
    CgImage a = image(RT, 64, 64);
    start();
    program();
    targets(&a);
    ubo(UB, 256);
    draw();
    update(UB + 256, 256);   // the next uniform block, not read yet: hoisted
    ubo(UB + 256, 256);
    draw();
    Schedule s = run();
    T_EQ_U64(s.passes.size(), 1);
    T_EQ_U64(s.hoisted, 1);
    size_t at_update = 0, at_begin = 0;
    for (size_t i = 0; i < s.items.size(); i++) {
        if (s.items[i].kind == IT_REC && s.items[i].rec->op == CG_REC_UPDATE) at_update = i;
        if (s.items[i].kind == IT_BEGIN) at_begin = i;
    }
    T_CHECK(at_update < at_begin);   // ahead of the pass
    Schedule off = run(0, 1);
    T_EQ_U64(off.passes.size(), 2);
    start();
    program();
    targets(&a);
    ubo(UB, 256);
    draw();
    update(UB + 128, 4);   // inside what the draw read: the pass must end before it
    draw();
    Schedule d = run();
    T_EQ_U64(d.passes.size(), 2);
    T_EQ_U64(d.splits_dep, 1);
    T_EQ_U64(d.passes[1].begun_by, SPLIT_DEP);
    T_EQ_U64(d.passes[1].load[0], LOAD_LOAD);
}

void unknown_vertex_input() {
    CgImage a = image(RT, 64, 64);
    start();
    program(7);   // No reflection for this program.
    targets(&a);
    vertex_setup(RT2, 64, 4);
    auto *attr = (CgRecVattr *)cg_rec_put(&w, CG_REC_VATTR, sizeof(CgRecVattr));
    attr->first = 0, attr->n = 1;   // Leave stream zero used only by location 20.
    attr = (CgRecVattr *)cg_rec_put(&w, CG_REC_VATTR, sizeof(CgRecVattr));
    attr->first = 20, attr->n = 1, attr->a[0] = CgVattr{0x25, 0, 0};
    draw();
    update(RT2, 4);
    draw();
    Schedule s = run();
    T_EQ_U64(s.hoisted, 0);
    T_EQ_U64(s.splits_dep, 1);
    T_EQ_U64(s.passes.size(), 2);
}

void buffer_image_slice_hazards() {
    CgImage a = image(RT, 16, 1);
    for (int64_t stride : {0, 4096, 4097}) {
        const uint64_t next_slice = stride ? stride : 64;
        for (bool to_image : {true, false}) {
            start();
            program();
            targets(&a);
            if (!to_image) ubo(RT2 + next_slice, 64);
            draw();
            auto *copy = (CgRecCopyBufImage *)cg_rec_put(&w, to_image ? CG_REC_COPY_B2I : CG_REC_COPY_I2B,
                                                       sizeof(CgRecCopyBufImage));
            copy->buf = to_image ? RT - next_slice : RT2;
            copy->img = image(TEX, 32, 1, 0x41);
            copy->img.layers = 2;
            copy->r = CgRegion{0, 0, 0, 32, 1, 2};
            copy->row_stride = 64, copy->img_stride = stride;
            draw();
            Schedule s = run();
            T_EQ_U64(s.hoisted, 0);
            T_EQ_U64(s.splits_dep, 1);
            T_EQ_U64(s.passes.size(), 2);
        }
    }
}

// Rule 3: byte exactness. An update one byte past a read range is hoisted; one touching its last byte is not.
void rule3_exact() {
    CgImage a = image(RT, 64, 64);
    // Touching destinations must stay distinct. The first conflict closes the pass,
    // so writing the same bytes again after a disjoint draw can be hoisted.
    for (int count : {2, 8, 9}) {
        start();
        program();
        targets(&a);
        ubo(UB, 256);
        draw();
        for (int i = 1; i < count; ++i) update(UB + i * 256, 256);
        update(UB, 256);
        ubo(UB + 4096, 256);
        draw();
        update(UB, 256);
        draw();
        const auto result = run();
        T_EQ_U64(result.passes.size(), 2);
        T_EQ_U64(result.hoisted, count);
        T_EQ_U64(result.splits_dep, 1);
    }
    for (int k = 0; k < 2; k++) {
        start();
        program();
        targets(&a);
        ubo(UB, 256);
        draw();
        update(UB + 256 - k, 1);
        draw();
        Schedule s = run();
        T_EQ_U64(s.passes.size(), (uint64_t)(1 + k));
    }
    // a texture the program samples: its image's bytes are read, a copy into the bytes after it is not
    CgImage t = image(TEX, 16, 16);
    CgView v = whole();
    bt.set_texture(5, &t, &v);
    start();
    program();
    targets(&a);
    tex(5);
    draw();
    update(TEX + t.size, 16);
    draw();
    update(TEX + t.size - 1, 1);
    draw();
    Schedule s = run();
    T_EQ_U64(s.passes.size(), 2);
    T_EQ_U64(s.hoisted, 1);
}

// Later writes to GPU-read commands must stay after the draw, even with no current versions.
void indirect_arguments() {
    CgImage a = image(RT, 64, 64);
    const uint64_t args = UB + 0x1000, draw_count = UB + 0x2000, indices = UB + 0x3000;
    for (int kind = 0; kind < 7; kind++) {
        auto draw_indirect = [&] {
            if (kind == 0 || kind == 5) {
                auto *d = (CgRecDrawIdxInd *)cg_rec_put(&w, CG_REC_DRAW_IDX_IND, sizeof(CgRecDrawIdxInd));
                *d = {4, 1, indices, args};
            } else if (kind < 3) {
                auto *d = (CgRecDrawMesh *)cg_rec_put(&w, CG_REC_DRAW_MESH, sizeof(CgRecDrawMesh));
                *d = {CG_MESH_INDIRECT_3D, 0, 0, 0, 2, 16, args, draw_count};
            } else {
                auto *d = (CgRecDrawIndirect *)cg_rec_put(&w, CG_REC_DRAW_INDIRECT, sizeof(CgRecDrawIndirect));
                *d = {4, kind == 6 ? 1 : -1, 2, 24, indices, args, draw_count};
            }
        };
        const uint64_t overwritten = kind >= 5 ? indices + 64 :
            kind == 2 || kind == 4 ? draw_count : kind == 3 ? args + 36 : args + 16;
        for (int versions = 0; versions <= 1; versions++) {
            start();
            program();
            targets(&a);
            draw_indirect();
            update(overwritten, 4, 1);
            draw_indirect();
            Schedule s = run(0, 0, 0, versions);
            T_EQ_U64(s.hoisted, 0);
            T_EQ_U64(s.passes.size(), 2);
            T_EQ_U64(s.versions, (uint64_t)versions);
        }
    }

    start();
    program();
    targets(&a);
    draw();
    auto *barrier = (CgRecBarrier *)cg_rec_put(&w, CG_REC_BARRIER, sizeof(CgRecBarrier));
    barrier->bits = CG_BARRIER_ORDER_INDIRECT_DATA;
    auto *d = (CgRecDrawIndirect *)cg_rec_put(&w, CG_REC_DRAW_INDIRECT, sizeof(CgRecDrawIndirect));
    *d = {4, -1, 1, 0, 0, args, 0};
    Schedule ordered = run();
    T_EQ_U64(ordered.passes.size(), 2);
    T_EQ_U64(ordered.splits_barrier, 1);
}

// Rule 4: a clear before any draw is the pass's load action; after a draw, or scissored, it is recorded in the pass.
void rule4_clear() {
    CgImage a = image(RT, 64, 64);
    start();
    program();
    targets(&a);
    clear_color(0);
    draw();
    clear_color(0);
    draw();
    Schedule s = run();
    T_EQ_U64(s.passes.size(), 1);
    T_EQ_U64(s.passes[0].load[0], LOAD_CLEAR);
    T_EQ_U64(s.clears_load, 1);
    T_EQ_U64(s.clears_in_pass, 1);
    T_EQ_U64(s.load_bytes, 0);   // nothing loaded: the clear is the load
    Schedule off = run(0, 0, 1);
    T_EQ_U64(off.passes[0].load[0], LOAD_LOAD);
    T_EQ_U64(off.clears_in_pass, 2);
    start();
    program();
    targets(&a);
    scissor(0, 0, 32, 32);
    clear_color(0);
    Schedule sc = run();
    T_EQ_U64(sc.clears_load, 0);
    T_EQ_U64(sc.clears_in_pass, 1);
    // a clear of targets bound and then replaced before any work makes a pass of its own (the clear must happen)
    CgImage b = image(RT2, 64, 64);
    start();
    program();
    targets(&a);
    clear_color(0);
    targets(&b);
    draw();
    Schedule two = run();
    T_EQ_U64(two.passes.size(), 2);
    T_EQ_U64(two.passes[0].load[0], LOAD_CLEAR);
    T_EQ_U64(two.passes[0].draws, 0);
}

// Rule 5: a draw sampling an attachment of its own pass is counted
void rule5_feedback() {
    CgImage a = image(RT, 64, 64);
    CgView v = whole();
    bt.set_texture(7, &a, &v);
    start();
    program();
    targets(&a);
    tex(7);
    draw();
    Schedule s = run();
    T_EQ_U64(s.feedback_draws, 1);
}

void barrier() { ((CgRecBarrier *)cg_rec_put(&w, CG_REC_BARRIER, sizeof(CgRecBarrier)))->bits = 0xf; }
// NVN 2's handles: the fragment stage's uniform slot 0 bound to CPU-visible bytes at CPU_AT + 0x100 holding the
// texture id at 0 and a sampler word (sampler 3 << 20) at 8; block k of them at HUB + 0x100 k
const uint64_t HUB = CPU_AT + 0x100;
void handle_ubo(uint32_t id, int k = 0) {
    uint32_t samp = 3u << 20;
    memcpy(cpu_mem + 0x100 * (k + 1), &id, 4), memcpy(cpu_mem + 0x100 * (k + 1) + 8, &samp, 4);
    ubo(HUB + 0x100 * k, 256);
}

// Rule 6: a barrier between draws that read textures through NVN 2's handles: the builder reads the handles from the
// uniform bytes. A draw after the barrier that samples neither attachment goes on in the pass; one that samples an
// attachment, or whose handles cannot be read, ends it there; a transfer after the barrier ends a pass whose draws read
// unknown textures. Switched off, the barrier ends every pass with a draw of such a program.
void rule6_barrier() {
    CgImage a = image(RT, 64, 64), t = image(TEX, 64, 64);
    CgView v = whole();
    bt.set_texture(11, &t, &v);
    bt.set_texture(12, &a, &v);
    auto two = [&](uint32_t prog2, uint32_t id2) {
        start();
        program(3);
        targets(&a);
        handle_ubo(11);
        draw();
        barrier();
        program(prog2);
        if (id2 != 11) handle_ubo(id2, 1);
        draw();
    };
    two(3, 11);   // the same texture again: one pass
    Schedule s = run();
    T_EQ_U64(s.passes.size(), 1);
    T_EQ_U64(s.passes[0].draws, 2);
    T_EQ_U64(s.splits_barrier, 0);
    T_EQ_U64(s.handle_draws, 2);
    T_EQ_U64(s.handle_unknown, 0);
    Schedule off = run(0, 0, 0, 0, 1);   // the switch off: the barrier ends the pass
    T_EQ_U64(off.passes.size(), 2);
    T_EQ_U64(off.passes[1].begun_by, SPLIT_BARRIER);
    T_EQ_U64(off.splits_barrier, 1);
    T_EQ_U64(off.handle_draws, 0);
    // the draw after the barrier samples the attachment (texture 12 is the target): the pass ends before it
    two(3, 12);
    s = run();
    T_EQ_U64(s.passes.size(), 2);
    T_EQ_U64(s.passes[1].begun_by, SPLIT_BARRIER);
    T_EQ_U64(s.passes[0].draws, 1);
    // ... and without a barrier before it, it is a feedback draw of the same pass (rule 5)
    start();
    program(3);
    targets(&a);
    handle_ubo(12, 1);
    draw();
    s = run();
    T_EQ_U64(s.passes.size(), 1);
    T_EQ_U64(s.feedback_draws, 1);
    // a handle the builder cannot read after the barrier: the pass ends
    two(4, 11);
    s = run();
    T_EQ_U64(s.passes.size(), 2);
    T_EQ_U64(s.handle_unknown, 1);
    // a dispatch earlier (its writes are not tracked): the handles are still read
    start();
    ((CgRecDispatch *)cg_rec_put(&w, CG_REC_DISPATCH, sizeof(CgRecDispatch)))->x = 1;
    program(3);
    targets(&a);
    handle_ubo(11);
    draw();
    barrier();
    draw();
    s = run();
    T_EQ_U64(s.passes.size(), 1);
    T_EQ_U64(s.handle_draws, 2);
    // a handle in bytes the GPU wrote (an update before the pass): its CPU bytes may be stale, the pass ends
    start();
    program(3);
    targets(&a);
    handle_ubo(11);
    update_bytes(HUB, cpu_mem + 0x100, 4);
    draw();
    barrier();
    draw();
    s = run();
    T_EQ_U64(s.passes.size(), 2);
    T_EQ_U64(s.handle_draws, 0);
    T_EQ_U64(s.handle_unknown, 2);
    // A transfer invalidates the clean gap established by the first draw, even within this batch.
    start();
    program(3);
    targets(&a);
    handle_ubo(11);
    draw();
    update_bytes(HUB, cpu_mem + 0x100, 4);
    draw();
    barrier();
    draw();
    s = run();
    T_EQ_U64(s.handle_draws, 1);
    T_EQ_U64(s.handle_unknown, 2);
    T_EQ_U64(s.splits_barrier, 1);
    // unknown handles before the barrier, a transfer after it: the transfer may write what they read, so the pass
    // ends before it instead of the transfer being hoisted
    start();
    program(4);
    targets(&a);
    handle_ubo(11);
    draw();
    barrier();
    update(UB, 16);
    program(3);
    draw();
    s = run();
    T_EQ_U64(s.passes.size(), 2);
    T_EQ_U64(s.hoisted, 0);
    T_EQ_U64(s.passes[1].begun_by, SPLIT_BARRIER);
    // known handles before the barrier: the transfer writing the texture they read ends the pass (rule 3), one
    // writing elsewhere is hoisted
    start();
    program(3);
    targets(&a);
    handle_ubo(11);
    draw();
    barrier();
    update(UB, 16);
    update(TEX, 16);
    draw();
    s = run();
    T_EQ_U64(s.passes.size(), 2);
    T_EQ_U64(s.hoisted, 1);
    T_EQ_U64(s.passes[1].begun_by, SPLIT_DEP);
    bt.set_texture(11, nullptr, nullptr), bt.set_texture(12, nullptr, nullptr);
}

// Rule 9: a pass that only clears gives its clears to the next pass that attaches the same images, and is left out
// when all went; anything that reads or writes those bytes in between keeps the clear where it was.
size_t begun(const Schedule &s) {   // passes the back end begins
    size_t n = 0;
    for (const Item &it : s.items) n += it.kind == IT_BEGIN;
    T_EQ_U64(n, s.passes.size() - s.passes_elided);
    return n;
}
void rule9_fold() {
    CgImage a = image(RT, 64, 64), b = image(RT2, 64, 64), small = image(TEX + 0x100000, 32, 32);
    CgView v = whole();
    // clear A alone, draw into B, then draw into A: A's clear is the last pass's load action
    start();
    program();
    targets(&a), clear_color(0);
    targets(&b), draw();
    targets(&a), draw();
    Schedule s = run();
    T_EQ_U64(begun(s), 2);
    T_EQ_U64(s.clears_folded, 1);
    T_EQ_U64(s.passes[2].load[0], LOAD_CLEAR);
    T_CHECK(s.passes[0].elided);
    Schedule off = run(0, 0, 0, 0, 0, 1);
    T_EQ_U64(begun(off), 3);
    T_EQ_U64(off.passes[2].load[0], LOAD_LOAD);
    // each target cleared alone, then both drawn together (Unreal's G-buffer): one pass
    start();
    program();
    targets(&a), clear_color(0);
    targets(&b), clear_color(0);
    targets(&a, &b), draw();
    s = run();
    T_EQ_U64(begun(s), 1);
    T_EQ_U64(s.clears_folded, 2);
    T_CHECK(s.passes[2].load[0] == LOAD_CLEAR && s.passes[2].load[1] == LOAD_CLEAR);
    T_EQ_U64(s.load_bytes, 0);
    // both cleared together, then only A drawn: A's clear moves, the first pass stays for B's
    start();
    program();
    targets(&a, &b), clear_color(0), clear_color(1);
    targets(&a), draw();
    s = run();
    T_EQ_U64(begun(s), 2);
    T_EQ_U64(s.clears_folded, 1);
    T_CHECK(!s.passes[0].elided && !s.passes[0].has_color[0] && s.passes[0].has_color[1]);
    // a draw sampling A in between: the clear stays
    bt.set_texture(13, &a, &v);
    start();
    program();
    targets(&a), clear_color(0);
    targets(&b), tex(13), draw();
    targets(&a), draw();
    s = run();
    T_EQ_U64(begun(s), 3);
    T_EQ_U64(s.clears_folded, 0);
    bt.set_texture(13, nullptr, nullptr);
    // a transfer writing A in between: the clear stays
    start();
    program();
    targets(&a), clear_color(0);
    targets(&b), draw();
    update(RT + 64, 16);
    targets(&a), draw();
    s = run();
    T_EQ_U64(begun(s), 3);
    T_EQ_U64(s.clears_folded, 0);
    // A cleared alone, then a dispatch (it may read or write A), then a draw into A: the clear stays before the
    // dispatch (the pass that only clears was still open at the dispatch, and became a waiting clear when it closed)
    start();
    program();
    targets(&a), clear_color(0);
    ((CgRecDispatch *)cg_rec_put(&w, CG_REC_DISPATCH, sizeof(CgRecDispatch)))->x = 1;
    targets(&a), draw();
    s = run();
    T_EQ_U64(begun(s), 2);
    T_EQ_U64(s.clears_folded, 0);
    // ... and a transfer writing or reading A in the same place: the clear stays before it
    start();
    program();
    targets(&a), clear_color(0);
    update(RT + 64, 16);
    targets(&a), draw();
    s = run();
    T_EQ_U64(begun(s), 2);
    T_EQ_U64(s.clears_folded, 0);
    start();
    program();
    targets(&a), clear_color(0);
    {
        CgRecCopyBuf *cp = (CgRecCopyBuf *)cg_rec_put(&w, CG_REC_COPY_BUF, sizeof(CgRecCopyBuf));
        cp->src = RT + 64, cp->dst = UB, cp->size = 16;
    }
    targets(&a), draw();
    s = run();
    T_EQ_U64(begun(s), 2);
    T_EQ_U64(s.clears_folded, 0);
    // a later pass smaller than A (another attachment of 32x32): its clear would not cover A, so it stays
    start();
    program();
    targets(&a), clear_color(0);
    targets(&a, &small), draw();
    s = run();
    T_EQ_U64(begun(s), 2);
    T_EQ_U64(s.clears_folded, 0);
}

// Runs a schedule on a model of memory (the uniform bytes at UB and scratch): updates and copies in item order, and
// every draw takes the bytes of its fragment uniform slot 0 as bound. log: what the draws read, one block each.
struct Model {
    uint8_t ub[4096], scr[SCR_BYTES];
    std::vector<uint8_t> log;
    uint8_t *at(uint64_t a) {
        if (a >= UB && a < UB + sizeof ub) return ub + (a - UB);
        if (a >= SCR && a < SCR + SCR_BYTES) return scr + (a - SCR);
        return nullptr;
    }
    void run(const Schedule &s) {
        memset(ub, 0xee, sizeof ub), memset(scr, 0xdd, sizeof scr);
        log.clear();
        CgRange u = {};
        for (const Item &it : s.items) {
            if (it.kind != IT_REC) continue;
            const void *a = it.rec + 1;
            switch (it.rec->op) {
            case CG_REC_UBO: {
                const CgRecBuf *b = (const CgRecBuf *)a;
                if (b->stage == CG_STAGE_FS && b->index == 0) u = b->r;
                break;
            }
            case CG_REC_UPDATE: {
                const CgRecUpdate *p = (const CgRecUpdate *)a;
                T_CHECK(at(p->dst) != nullptr);
                if (at(p->dst)) memcpy(at(p->dst), p + 1, p->size);
                break;
            }
            case CG_REC_COPY_BUF: {
                const CgRecCopyBuf *c = (const CgRecCopyBuf *)a;
                T_CHECK(at(c->src) && at(c->dst));
                if (at(c->src) && at(c->dst)) memmove(at(c->dst), at(c->src), c->size);
                break;
            }
            case CG_REC_DRAW:
                T_CHECK(at(u.addr) != nullptr);
                if (at(u.addr)) log.insert(log.end(), at(u.addr), at(u.addr) + u.size);
                break;
            default: break;
            }
        }
    }
};

// Versions: per-draw uniform updates to the same bytes (Unity's way) stay in one pass; the draws see what they saw
// with the pass split at every update, and the real bytes end the same. Switched off it splits as before.
void versions() {
    CgImage a = image(RT, 64, 64);
    static Model m;
    auto per_draw = [&]() {
        start();
        program();
        targets(&a);
        ubo(UB, 256);
        for (int i = 0; i < 5; i++) update(UB + 64, 32, (uint8_t)(i + 1)), draw();
        update(UB, 256, 9);   // the whole extent, after the last draw
    };
    per_draw();
    Schedule v = run(0, 0, 0, 1);
    T_EQ_U64(v.passes.size(), 1);
    T_EQ_U64(v.splits_dep, 0);
    T_EQ_U64(v.versions, 5);         // the first update is hoisted: no draw read the bytes yet
    T_EQ_U64(v.version_draws, 4);
    T_EQ_U64(v.version_writebacks, 1);
    m.run(v);
    std::vector<uint8_t> got = m.log;
    uint8_t end_v[256];
    memcpy(end_v, m.ub, 256);
    per_draw();
    Schedule off = run();
    T_EQ_U64(off.passes.size(), 5);
    T_EQ_U64(off.versions, 0);
    m.run(off);
    T_CHECK(got == m.log);           // every draw read the same bytes
    T_EQ_U64(got.size(), 5 * 256);
    T_CHECK(got[64] == 1 && got[4 * 256 + 64] == 5 && got[4 * 256] == 0xee);
    T_CHECK(memcmp(end_v, m.ub, 256) == 0 && end_v[0] == 9);
    // a read that crosses the extent's edge grows the extent: still one pass, the same bytes read
    auto crossing = [&]() {
        start();
        program();
        targets(&a);
        ubo(UB, 256);
        draw();
        update(UB + 64, 32, 1);
        ubo(UB + 128, 256);
        draw();
        update(UB + 200, 8, 3);   // inside the grown extent
        draw();
    };
    crossing();
    Schedule g = run(0, 0, 0, 1);
    T_EQ_U64(g.passes.size(), 1);
    T_EQ_U64(g.version_grows, 1);
    m.run(g);
    got = m.log;
    memcpy(end_v, m.ub, 256);
    crossing();
    Schedule gs = run();
    T_EQ_U64(gs.passes.size(), 3);
    m.run(gs);
    T_CHECK(got == m.log);
    T_CHECK(memcmp(end_v, m.ub, 256) == 0 && end_v[64] == 1 && end_v[200] == 3);
    // a write across a version's edge (index data of a growing size) grows the extent too
    auto growing = [&]() {
        start();
        program();
        targets(&a);
        ubo(UB + 1024, 32);
        draw();
        update(UB + 1024, 64, 5);    // more than the binding: the write alone is the extent
        draw();
        update(UB + 1024, 96, 6);    // across that extent's edge
        draw();
    };
    growing();
    Schedule gw = run(0, 0, 0, 1);
    T_EQ_U64(gw.passes.size(), 1);
    T_EQ_U64(gw.version_grows, 1);
    m.run(gw);
    got = m.log;
    uint8_t end_w[128];
    memcpy(end_w, m.ub + 1024, 128);
    growing();
    Schedule gws = run();
    T_EQ_U64(gws.passes.size(), 3);
    m.run(gws);
    T_CHECK(got == m.log);
    T_CHECK(memcmp(end_w, m.ub + 1024, 128) == 0 && end_w[95] == 6 && end_w[96] == 0xee);
    // a texture over a versioned extent cannot take the version: the pass ends (the version goes back first)
    CgImage t = image(UB, 8, 8);
    CgView tv = whole();
    bt.set_texture(9, &t, &tv);
    start();
    program();
    targets(&a);
    ubo(UB + 1024, 256);
    update(UB + 1024, 16, 4);
    draw();
    ubo(UB, 256);
    draw();
    update(UB + 64, 32, 1);
    tex(9);
    draw();
    Schedule x = run(0, 0, 0, 1);
    T_EQ_U64(x.passes.size(), 2);
    T_EQ_U64(x.splits_dep, 1);
    m.run(x);
    T_CHECK(m.ub[64] == 1);
    bt.set_texture(9, nullptr, nullptr);
}

// Index bounds: an indexed draw reads the vertices its indices name, when the builder knows the index bytes (CPU
// bytes the GPU did not write, or a version's). A write past them is hoisted; Unity's per-sprite vertex and index
// writes become versions of their own bytes, not of the 1 MiB vertex binding.
void index_bounds() {
    CgImage a = image(RT, 64, 64);
    const uint64_t VB = 0x7000000;
    uint16_t ix[6] = {0, 1, 2, 2, 1, 3};
    memcpy(cpu_mem, ix, sizeof ix);
    start();
    program(2);
    targets(&a);
    vertex_setup(VB, 1 << 20, 16);
    draw_idx(CPU_AT, 6);              // vertices 0..3: bytes [VB, VB + 52)
    update(VB + 52, 16, 1);           // past them: hoisted
    draw_idx(CPU_AT, 6);
    update(VB + 51, 1, 1);            // the last byte read: not hoisted
    draw_idx(CPU_AT, 6);
    Schedule s = run();
    T_EQ_U64(s.index_bounds, 3);
    T_EQ_U64(s.hoisted, 1);
    T_EQ_U64(s.passes.size(), 2);
    // a vertex attribute past the stride's first bytes widens what a vertex reads; an unknown index buffer (not CPU
    // bytes) reads the whole binding
    start();
    program(2);
    targets(&a);
    vertex_setup(VB, 1 << 20, 16);
    draw_idx(0x9000000, 6);
    update(VB + 4096, 16, 1);
    draw_idx(0x9000000, 6);
    Schedule u = run();
    T_EQ_U64(u.index_bounds, 0);
    T_EQ_U64(u.passes.size(), 2);
    // Unity's way, with versions: each sprite's vertices and indices written to the same bytes before its draw
    uint8_t verts[64];
    memset(verts, 7, sizeof verts);
    start();
    program(2);
    targets(&a);
    vertex_setup(VB, 1 << 20, 16);
    for (int i = 0; i < 4; i++) {
        update_bytes(VB, verts, sizeof verts);
        update_bytes(CPU_AT + 64, ix, sizeof ix);
        draw_idx(CPU_AT + 64, 6);
    }
    Schedule v = run(0, 0, 0, 1);
    T_EQ_U64(v.passes.size(), 1);
    T_EQ_U64(v.versions, 6);           // the first sprite's writes are hoisted
    T_EQ_U64(v.version_grows, 0);
    T_CHECK(v.version_bytes < 1024);   // the write-backs of 64 + 12 bytes: no 1 MiB extent
    T_EQ_U64(v.index_bounds, 3);       // not the first: its index bytes were hoisted, not versioned (no copy kept)
}

// The range set: merges, overlap queries, and when full the closest neighbours join (never everything)
void ranges() {
    static RangeSet r;
    r.clear();
    r.add(100, 200), r.add(300, 400), r.add(200, 250);
    T_EQ_U64(r.n, 2);
    T_CHECK(r.overlaps(249, 250) && !r.overlaps(250, 300) && r.overlaps(399, 1000) && !r.overlaps(400, 1000));
    r.clear();
    for (int i = 0; i < RangeSet::CAP + 10; i++) r.add((uint64_t)i * 100, (uint64_t)i * 100 + 10);
    T_CHECK(r.n <= RangeSet::CAP);
    T_EQ_U64(r.merges, 10);
    T_CHECK(!r.overlaps(0, 0) && r.overlaps(5, 6) && r.lo[0] == 0);
    T_CHECK(r.hi[r.n - 1] == (uint64_t)(RangeSet::CAP + 9) * 100 + 10);
}

}   // namespace

// Store actions: a colour target the pass loads and never writes (channel mask 0, or raster discard) is kept (no
// store); one a draw writes, one cleared as the load action and one cleared inside the pass are stored.
void chmask(uint32_t m) {
    CgRecState *r = (CgRecState *)cg_rec_put(&w, CG_REC_STATE, sizeof(CgRecState));
    r->kind = CG_STATE_CHMASK, r->v[0] = m;
}
void raster_discard(int on) {
    CgRecFlag *f = (CgRecFlag *)cg_rec_put(&w, CG_REC_FLAG, sizeof(CgRecFlag));
    f->flag = CG_FLAG_RASTER_DISCARD, f->value = on;
}
void store_keep() {
    CgImage a = image(RT, 64, 64), b = image(RT2, 64, 64);
    start();
    program();
    chmask(0);
    targets(&a), draw();                  // 1: loaded, never written: kept
    chmask(0xffffffffu);
    targets(&b), draw();                  // 2: written: stored
    raster_discard(1);
    targets(&a), draw();                  // 3: raster discard: kept
    raster_discard(0);
    chmask(0);
    targets(&b), clear_color(0), draw();  // 4: cleared as its load action: stored
    scissor(0, 0, 8, 8);
    targets(&a), draw(), clear_color(0);  // 5: a scissored clear inside the pass: stored
    Schedule s = run();
    T_EQ_U64(s.passes.size(), 5);
    T_EQ_U64(s.passes[0].wrote[0], 0);
    T_EQ_U64(s.passes[1].wrote[0], 1);
    T_EQ_U64(s.passes[2].wrote[0], 0);
    T_EQ_U64(s.passes[3].load[0], LOAD_CLEAR);
    T_EQ_U64(s.passes[4].wrote[0], 1);
    T_EQ_U64(s.stores_kept, 2);
    T_EQ_U64(s.store_kept_bytes, 2 * attach_bytes(s.passes[0].color[0]));
}

// A colour target the program's pixel stage has no output for is not written by its draws, whatever the channel mask
// (the console keeps its value; Vulkan would leave it undefined, so the back end masks it too): kept, not stored. A
// program not translated yet may write every target
void color_outputs() {
    CgImage a = image(RT, 64, 64), b = image(RT2, 64, 64);
    start();
    program(5);
    chmask(0xffffffffu);
    targets(&a, &b), draw();
    Schedule s = run();
    T_EQ_U64(s.passes.size(), 1);
    T_EQ_U64(s.passes[0].wrote[0], 1);
    T_EQ_U64(s.passes[0].wrote[1], 0);
    T_EQ_U64(s.stores_kept, 1);
    prog_c.ready = 0;
    s = run();
    T_EQ_U64(s.passes[0].wrote[1], 1);
    prog_c.ready = 1;
}

// Ready emulated and unresolved direct draws still require a prestep scan.
void gs_prestep_hint() {
    CgImage a = image(RT, 64, 64);
    auto scan_unneeded = [&](uint32_t id) {
        start();
        targets(&a);
        program(1);
        draw();
        program(id);
        draw_idx(CPU_AT, 3);
        return run().passes[0].gs_scan_unneeded;
    };
    T_CHECK(scan_unneeded(1));
    T_CHECK(!scan_unneeded(0));
    prog_v.ready = 0;
    T_CHECK(!scan_unneeded(2));
    prog_v.ready = 1;
    prog_v.emulated = 1;
    T_CHECK(!scan_unneeded(2));
    prog_v.emulated = 0;
}

void compact_records_and_query_segments() {
    auto build = [](bool compact) {
        start();
        auto put = [&]<class T>(uint32_t op, size_t used) {
            return (T *)cg_rec_put(&w, op, compact ? used : sizeof(T));
        };
        auto *vb = put.operator()<CgRecVbuf>(CG_REC_VBUF, offsetof(CgRecVbuf, r) + sizeof(CgRange));
        vb->first = 0, vb->n = 1, vb->r[0] = {CPU_AT + 512, 256};
        auto *va = put.operator()<CgRecVattr>(CG_REC_VATTR, offsetof(CgRecVattr, a) + sizeof(CgVattr));
        va->first = 0, va->n = 1, va->a[0] = {0x25, 0, 0};
        auto *vp = put.operator()<CgRecViewports>(CG_REC_VIEWPORTS, offsetof(CgRecViewports, v) + sizeof(float[4]));
        vp->n = 1, vp->v[0][2] = 64, vp->v[0][3] = 64;
        auto *sc = put.operator()<CgRecScissors>(CG_REC_SCISSORS, offsetof(CgRecScissors, r) + sizeof(int32_t[4]));
        sc->n = 1, sc->r[0][2] = 64, sc->r[0][3] = 64;
        auto *dr = put.operator()<CgRecDepthRanges>(CG_REC_DEPTH_RANGES, offsetof(CgRecDepthRanges, r) + sizeof(float[2]));
        dr->n = 1, dr->r[0][1] = 1;
        const CgImage a = image(RT, 64, 64);
        targets(&a);
        program(2);
        auto counter = [](int op) { ((CgRecCounter *)cg_rec_put(&w, CG_REC_COUNTER, sizeof(CgRecCounter)))->op = op; };
        counter(CG_COUNTER_RESET);
        counter(CG_COUNTER_TIMESTAMP_TOP);
        draw();
        counter(CG_COUNTER_TIMESTAMP);
        draw_idx(CPU_AT, 3);
        counter(CG_COUNTER_REPORT);
        counter(CG_COUNTER_RESET);
        draw();
        auto schedule = run();
        T_EQ_U64(schedule.timestamp_count, 2);
        T_CHECK(schedule.query_draws == (std::vector<uint32_t>{0, 2, 0, 1}));
        T_CHECK(schedule.query_ops == (std::vector<int>{CG_COUNTER_RESET, CG_COUNTER_REPORT, CG_COUNTER_RESET}));
        T_EQ_U64(schedule.draws, 3);
        for (const auto &item : schedule.items)
            if (item.kind == IT_REC && item.rec->op == CG_REC_DRAW) T_EQ_U64(item.vertex_streams, 1);
        const size_t size = w.used;
        vb->first = CG_MAX_VERTEX - 1, vb->n = 2;
        T_CHECK(!cg_rec_valid(buf, size));
        vb->first = 0;
        T_EQ_U64(cg_rec_valid(buf, size), !compact);
        vb->n = 1;
        schedule.reset();
        T_CHECK(schedule.query_draws == std::vector<uint32_t>{0});
        T_CHECK(schedule.query_ops.empty());
        T_EQ_U64(schedule.timestamp_count, 0);
        return size;
    };
    const auto legacy = build(false);
    T_CHECK(build(true) < legacy);
}

void skip_feedback_equivalence() {
    CgImage a = image(RT, 64, 64), b = image(RT2, 64, 64), sampled = image(TEX, 64, 64);
    CgView view = whole();
    bt.set_texture(65, &sampled, &view);
    auto compare = [&](int version, int no_handles = 0, const VirtMap *virt = nullptr) {
        const auto saved = w;
        std::vector<std::vector<uint64_t>> full_resolved, fast_resolved;
        Schedule full = run(0, 0, 0, version, no_handles, 0, 0, virt, &full_resolved);
        w = saved;
        Schedule fast = run(0, 0, 0, version, no_handles, 0, 1, virt, &fast_resolved);
        T_EQ_U64(fast.hoisted, full.hoisted);
        T_EQ_U64(fast.splits_dep, full.splits_dep);
        T_EQ_U64(fast.splits_barrier, full.splits_barrier);
        T_EQ_U64(fast.clears_folded, full.clears_folded);
        T_EQ_U64(fast.versions, full.versions);
        T_EQ_U64(fast.version_draws, full.version_draws);
        T_EQ_U64(fast.passes.size(), full.passes.size());
        for (size_t i = 0; i < std::min(fast.passes.size(), full.passes.size()); ++i) {
            T_EQ_U64(fast.passes[i].load[0], full.passes[i].load[0]);
            T_EQ_U64(fast.passes[i].elided, full.passes[i].elided);
            T_EQ_U64(fast.passes[i].draws, full.passes[i].draws);
        }
        T_EQ_U64(fast.items.size(), full.items.size());
        for (size_t i = 0; i < std::min(fast.items.size(), full.items.size()); ++i) {
            const auto &x = fast.items[i], &y = full.items[i];
            T_EQ_U64(x.kind, y.kind);
            T_EQ_U64(x.pass, y.pass);
            T_EQ_U64(x.vertex_streams, y.vertex_streams);
            if (x.kind == IT_REC && y.kind == IT_REC) {
                T_EQ_U64(x.rec->size, y.rec->size);
                T_CHECK(x.rec->size == y.rec->size && !memcmp(x.rec, y.rec, x.rec->size));
            }
        }
        return fast;
    };

    for (uint64_t dst : {TEX, TEX + sampled.size, UB}) {
        start();
        program(2);
        targets(&a);
        vertex_setup(CPU_AT + 512, 256, 16);
        ubo(UB, 64);
        tex(65);
        draw();
        update(dst, 16);
        draw();
        const auto fast = compare(dst == UB);
        T_EQ_U64(fast.hoisted, dst == TEX + sampled.size);
        T_EQ_U64(fast.versions, dst == UB);
    }

    start();
    program();
    targets(&a), clear_color(0);
    targets(&b), draw();
    targets(&a), draw();
    bt.set_texture(65, &a, &view);
    tex(65);
    barrier();
    draw();
    const auto fast = compare(0);
    T_EQ_U64(fast.clears_folded, 1);
    T_EQ_U64(fast.splits_barrier, 1);

    start();
    program(4);
    targets(&b), draw();
    barrier();
    draw();
    T_EQ_U64(compare(0, 1).splits_barrier, 1);

    // Compare the direct barrier scan with the complete read list.
    for (uint32_t id : {0u, 1u, 2u, 3u, 4u, 6u}) {
        bt.set_texture(65, &sampled, &view);
        start();
        program(id);
        targets(&b), draw();
        barrier();
        tex(65);
        draw();
        T_EQ_U64(compare(0).splits_barrier, id == 0 || id == 3 || id == 4 || id == 6);
    }
    // A shader memory write followed by a barrier orders a later direct draw reading unrelated buffer addresses.
    {
        start();
        program(6);
        targets(&a), draw();
        barrier();
        program(2);
        vertex_setup(UB, 256, 16);
        draw();
        T_EQ_U64(compare(0).splits_barrier, 1);
    }
    // A split virtual target followed by a barrier orders a later direct draw reading its physical backing as a buffer.
    for (int no_handles : {0, 1}) {
        VirtMap split_virt;
        split_virt.pool_add(a.addr, a.size, CG_POOL_VIRTUAL);
        split_virt.map({a.addr, TEX, 4096});
        split_virt.map({a.addr + 4096, TEX + 8192, a.size - 4096});
        start();
        program(2);
        targets(&a), draw();
        barrier();
        vertex_setup(TEX + 8192, 256, 16);
        draw();
        T_EQ_U64(compare(0, no_handles, &split_virt).splits_barrier, 1);
    }
    for (bool hits : {false, true}) {
        start();
        program(2);
        targets(&a);
        vertex_setup(hits ? RT : UB, 256, 16);
        draw(), barrier(), draw();
        T_EQ_U64(compare(0).splits_barrier, hits);
    }
    start();
    program(2);
    targets(&a), draw();
    barrier();
    vertex_setup(RT - 16, UINT64_MAX, 16);
    draw();
    const auto wrapping = compare(0);
    T_EQ_U64(wrapping.splits_barrier, 1);
    T_EQ_U64(wrapping.passes.size(), 2);

    // The bound range can intersect the target even when the indexed vertices miss it.
    auto indexed_barrier = [&](uint64_t vb, uint64_t ib, uint32_t stride, uint32_t divisor, uint16_t last,
                               bool restart, uint32_t id, const VirtMap *virt, unsigned splits, unsigned scans) {
        const uint16_t ix[] = {0, 1, 2, last};
        if (ib >= CPU_AT && ib - CPU_AT <= sizeof cpu_mem - sizeof ix)
            memcpy(cpu_mem + (ib - CPU_AT), ix, sizeof ix);
        start();
        program(id);
        targets(&a), draw();
        vertex_setup(vb, 256, stride);
        auto *attr = static_cast<CgRecVattr *>(cg_rec_put(&w, CG_REC_VATTR, sizeof(CgRecVattr)));
        attr->first = 1, attr->n = 1, attr->a[0] = {0x25, 0, 1};
        auto *binding = static_cast<CgRecVbuf *>(cg_rec_put(&w, CG_REC_VBUF, sizeof(CgRecVbuf)));
        binding->first = 1, binding->n = 1, binding->r[0] = {UB + 512, 256};
        auto *stream = static_cast<CgRecVstream *>(cg_rec_put(&w, CG_REC_VSTREAM, sizeof(CgRecVstream)));
        stream->n = 1, stream->stride[0] = stride, stream->divisor[0] = divisor;
        auto *pr = static_cast<CgRecPrimRestart *>(cg_rec_put(&w, CG_REC_PRIM_RESTART, sizeof(CgRecPrimRestart)));
        pr->enable = restart, pr->index = UINT16_MAX;
        barrier();
        draw_idx(ib, std::size(ix));
        const Schedule s = compare(0, 0, virt);
        T_EQ_U64(s.splits_barrier, splits);
        T_EQ_U64(s.index_bounds, scans);
        for (const Item &item : s.items)
            if (item.kind == IT_REC && item.rec->op == CG_REC_DRAW_IDX)
                T_EQ_U64(item.vertex_streams, id ? 3 : UINT32_MAX);
    };
    prog_v.st[CG_STAGE_VS].inputs = 3;
    indexed_barrier(UB, CPU_AT, 16, 0, 3, false, 2, nullptr, 0, 0);
    indexed_barrier(UB, RT, 16, 0, 3, false, 2, nullptr, 1, 0);
    indexed_barrier(RT - 128, CPU_AT, 16, 0, 3, false, 2, nullptr, 0, 1);
    indexed_barrier(RT - 128, CPU_AT, 16, 0, 8, false, 2, nullptr, 1, 1);
    indexed_barrier(RT - 128, CPU_AT + 1, 16, 0, 3, false, 2, nullptr, 0, 1);
    indexed_barrier(RT - 128, CPU_AT, 16, 0, UINT16_MAX, true, 2, nullptr, 0, 1);
    indexed_barrier(RT - 128, TEX, 16, 0, 3, false, 2, nullptr, 1, 0);
    indexed_barrier(RT - 128, CPU_AT, 0, 0, 3, false, 2, nullptr, 1, 0);
    indexed_barrier(RT - 128, CPU_AT, 16, 1, 3, false, 2, nullptr, 1, 0);
    indexed_barrier(UB, CPU_AT, 16, 0, 3, false, 0, nullptr, 1, 0);
    prog_v.st[CG_STAGE_FS].tex_unknown = 1;
    finalize_program_summary(prog_v);
    indexed_barrier(UB, CPU_AT, 16, 0, 3, false, 2, nullptr, 1, 0);
    prog_v.st[CG_STAGE_FS].tex_unknown = 0;
    finalize_program_summary(prog_v);
    VirtMap indexed_virt;
    indexed_virt.pool_add(a.addr, a.size, CG_POOL_VIRTUAL);
    indexed_virt.map({a.addr, TEX, 4096});
    indexed_virt.map({a.addr + 4096, TEX + 8192, a.size - 4096});
    indexed_barrier(TEX + 8192, CPU_AT, 16, 0, 3, false, 2, &indexed_virt, 1, 0);
    prog_v.st[CG_STAGE_VS].inputs = 1;
    const uint32_t direct_handle = 65;
    memset(cpu_mem, 0, 12);
    memcpy(cpu_mem, &direct_handle, sizeof direct_handle);
    for (bool hits : {false, true}) {
        bt.set_texture(65, hits ? &a : &sampled, &view);
        start();
        program(3);
        targets(&a);
        ubo(CPU_AT, 12);
        draw(), barrier(), draw();
        T_EQ_U64(compare(0).splits_barrier, hits);

        start();
        program(1);
        targets(&a);
        ubo(hits ? RT : UB, 64);
        draw(), barrier(), draw();
        T_EQ_U64(compare(0).splits_barrier, hits);
    }
    bt.set_texture(65, &sampled, &view);
    start();
    program();
    targets(&a), draw();
    ((CgRecBarrier *)cg_rec_put(&w, CG_REC_BARRIER, sizeof(CgRecBarrier)))->bits = CG_BARRIER_ORDER_INDIRECT_DATA;
    auto *ind = (CgRecDrawIndirect *)cg_rec_put(&w, CG_REC_DRAW_INDIRECT, sizeof(CgRecDrawIndirect));
    ind->index_type = -1, ind->ind = CPU_AT, ind->draws = 1;
    T_EQ_U64(compare(0).splits_barrier, 1);

    // Virtual mode treats a known texture as an unknown dependency, even with disjoint address ranges.
    VirtMap virt;
    start();
    program();
    targets(&a), draw();
    barrier();
    tex(65), draw();
    T_EQ_U64(compare(0, 0, &virt).splits_barrier, 1);

    // A transfer can cross an unresolved sampled handle when it misses every live texture.
    for (uint64_t dst : {RT, TEX + 0x200000}) {
        start();
        program(3);
        targets(&b), draw();
        barrier();
        update(dst, 16);
        program(), draw();
        const auto s = run(0, 0, 0, 0, 0, 0, 1);
        T_EQ_U64(s.splits_barrier, dst == RT);
        T_EQ_U64(s.hoisted, dst != RT);
    }
    // Draws with only waiting clears still check matching vertex, uniform and texture reads.
    const uint32_t handle = 65;
    memset(cpu_mem, 0, 12);
    memcpy(cpu_mem, &handle, sizeof handle);
    for (int reader = 0; reader < 5; ++reader) {
        bt.set_texture(65, reader == 3 ? &a : &sampled, &view);
        start();
        program(reader == 1 || reader == 4 ? 2 : 3);
        targets(&a), clear_color(0);
        targets(&b);
        ubo(reader == 2 ? a.addr : CPU_AT, 32);
        if (reader == 1) vertex_setup(a.addr, 64, 16);
        if (reader == 4) vertex_setup(a.addr, UINT64_MAX, 16);
        draw();
        targets(&a), draw();
        T_EQ_U64(compare(0).clears_folded, reader == 0);
    }
    bt.set_texture(65, nullptr, nullptr);
}

void skipped_texture_reads_ordering() {
    const CgImage target = image(RT, 64, 64), texture = image(TEX, 64, 64);
    const CgView view = whole();
    bt.set_texture(65, &texture, &view);
    auto barrier = [] { cg_rec_put(&w, CG_REC_BARRIER, sizeof(CgRecBarrier)); };

    for (uint32_t writer : {0u, 4u}) {
        start();
        program(writer);
        targets(&target), draw();
        barrier();
        auto *copy = (CgRecCopyBuf *)cg_rec_put(&w, CG_REC_COPY_BUF, sizeof(CgRecCopyBuf));
        *copy = {texture.addr, UB, 16};
        draw();
        const auto s = run(0, 0, 0, 0, 0, 0, 1);
        T_EQ_U64(s.hoisted, 0);
        T_EQ_U64(s.splits_barrier, 1);
    }

    // The virtual texture's reported address misses its physical backing.
    VirtMap virt;
    virt.pool_add(TEX, texture.size, CG_POOL_VIRTUAL);
    virt.map({TEX, TEX + 0x200000, 4096});
    for (bool mapped : {false, true}) {
        start();
        program(3);
        targets(&target), draw();
        barrier();
        update(TEX + 0x200000, 16);
        program(), draw();
        const auto s = run(0, 0, 0, 0, 0, 0, 1, mapped ? &virt : nullptr);
        T_EQ_U64(s.hoisted, !mapped);
        T_EQ_U64(s.splits_barrier, mapped);
    }
    bt.set_texture(65, nullptr, nullptr);
}

void readonly_vertex_barrier() {
    const CgImage target = image(RT, 64, 64);
    CgView view = whole();
    bt.set_texture(66, &target, &view);
    const auto saved = prog_v;
    prog_v.st[CG_STAGE_VS].mem_write = 1;
    for (int skip : {0, 1}) {
        enum { ReadOnly, Unproven, FragmentStore, Transfer, NextStore, Feedback, NoHandles, DepthWrite, DepthOnly };
        for (int scenario = ReadOnly; scenario <= DepthOnly; ++scenario) {
            prog_v.vertex_global_readonly = scenario != Unproven;
            prog_v.st[CG_STAGE_FS].mem_write = scenario == FragmentStore;
            finalize_program_summary(prog_v);   // (the builder reads the derived flags)
            start();
            auto *ds = (CgRecState *)cg_rec_put(&w, CG_REC_STATE, sizeof(CgRecState));
            *ds = {};
            ds->kind = CG_STATE_DS;
            ds->v[0] = 1;
            ds->v[1] = scenario == DepthWrite;
            program(2);
            auto *rt = (CgRecTargets *)cg_rec_put(&w, CG_REC_TARGETS, sizeof(CgRecTargets));
            *rt = {};
            rt->has_depth = 1, rt->depth = image(RT2, 64, 64, 0x33), rt->depth_view = whole();
            if (scenario != DepthOnly)
                rt->ncolor = rt->has_color[0] = 1, rt->color[0] = target, rt->color_view[0] = whole();
            draw();
            barrier();
            if (scenario == Transfer) update(UB, 16);
            if (scenario == NextStore) program(6);
            if (scenario == Feedback) tex(66);
            draw();
            const auto s = run(0, 0, 0, 0, scenario == NoHandles, 0, skip);
            T_EQ_U64(s.splits_barrier, scenario != ReadOnly);
            T_EQ_U64(s.hoisted, 0);
        }
    }
    prog_v = saved;
    bt.set_texture(66, nullptr, nullptr);
}

void shader_memory_write_ordering() {
    const CgImage target = image(RT, 64, 64);
    for (int skip_feedback : {0, 1}) {
        start();
        program(6);
        targets(&target), draw();
        cg_rec_put(&w, CG_REC_BARRIER, sizeof(CgRecBarrier));
        auto *copy = (CgRecCopyBuf *)cg_rec_put(&w, CG_REC_COPY_BUF, sizeof(CgRecCopyBuf));
        *copy = {UB, TEX, 16};
        draw();
        const auto s = run(0, 0, 0, 0, 0, 0, skip_feedback);
        T_EQ_U64(s.hoisted, 0);
        T_EQ_U64(s.splits_barrier, 1);
        T_EQ_U64(s.passes.size(), 2);
    }
}

void split_virtual_target_ordering() {
    const CgImage target = image(RT, 64, 64), physical = image(RT2, 64, 64);
    VirtMap virt;
    virt.pool_add(target.addr, target.size, CG_POOL_VIRTUAL);
    virt.map({target.addr, TEX, 4096});
    virt.map({target.addr + 4096, TEX + 8192, target.size - 4096});
    T_EQ_U64(virt.resolve(target.addr, target.size), target.addr);
    for (const CgImage *bound : {&target, &physical})
        for (bool write_backing : {false, true}) {
            start();
            program();
            targets(bound), draw();
            cg_rec_put(&w, CG_REC_BARRIER, sizeof(CgRecBarrier));
            auto *copy = (CgRecCopyBuf *)cg_rec_put(&w, CG_REC_COPY_BUF, sizeof(CgRecCopyBuf));
            *copy = write_backing ? CgRecCopyBuf{UB, TEX + 8192, 16} : CgRecCopyBuf{TEX + 8192, UB, 16};
            draw();
            const auto s = run(0, 0, 0, 1, 0, 0, 1, &virt);
            T_EQ_U64(s.hoisted, bound == &physical);
            T_EQ_U64(s.splits_dep, bound == &target);
            T_EQ_U64(s.passes.size(), bound == &target ? 2 : 1);
        }
    // Physical target drawn, then split virtual image backed by it copied to an unrelated buffer.
    const CgImage backing = image(TEX, 64, 64);
    start();
    program();
    targets(&backing), draw();
    cg_rec_put(&w, CG_REC_BARRIER, sizeof(CgRecBarrier));
    auto *i2b = (CgRecCopyBufImage *)cg_rec_put(&w, CG_REC_COPY_I2B, sizeof(CgRecCopyBufImage));
    i2b->buf = UB, i2b->img = target, i2b->r = {0, 0, 0, 64, 64, 1};
    draw();
    {
        const auto s = run(0, 0, 0, 1, 0, 0, 1, &virt);
        T_EQ_U64(s.hoisted, 0);
        T_EQ_U64(s.splits_dep, 1);
        T_EQ_U64(s.passes.size(), 2);
    }
    // Pending physical clear must not fold across a clear of its split virtual alias.
    start();
    targets(&backing), clear_color(0);
    targets(&target), clear_color(0);
    targets(&backing), program(), draw();
    {
        const auto s = run(0, 0, 0, 1, 0, 0, 1, &virt);
        T_EQ_U64(s.clears_folded, 0);
        T_EQ_U64(s.passes_elided, 0);
        T_EQ_U64(s.passes.size(), 3);
        T_EQ_U64(s.passes[2].load[0], LOAD_LOAD);
    }
}

void raw_record_writer() {
    alignas(8) uint8_t plain[64], raw[64];
    for (size_t payload = 16; payload < 24; ++payload) {
        memset(plain, 0x5a, sizeof plain);
        memset(raw, 0x5a, sizeof raw);
        CgRecWriter a{plain, 32, 0, 0}, b{raw, 32, 0, 0};
        auto *x = static_cast<uint8_t *>(cg_rec_put(&a, CG_REC_UPDATE, payload));
        auto *y = static_cast<uint8_t *>(cg_rec_put_raw(&b, CG_REC_UPDATE, payload));
        T_CHECK(x && y);
        for (size_t i = 0; i < payload; ++i) {
            T_EQ_U64(x[i], 0);
            T_EQ_U64(y[i], 0x5a);
            x[i] = y[i] = uint8_t(i);
        }
        T_EQ_U64(a.used, b.used);
        T_CHECK(!memcmp(plain, raw, sizeof raw));
        T_CHECK(!cg_rec_put(&a, CG_REC_END, 8) && !cg_rec_put_raw(&b, CG_REC_END, 8));
        T_CHECK(!cg_rec_put(&a, CG_REC_END, 0) && !cg_rec_put_raw(&b, CG_REC_END, 0));
        T_EQ_U64(a.need, b.need);
        T_EQ_U64(a.used, b.used);
    }
}

void transfer_hints() {
    const CgImage target = image(RT, 64, 64);
    for (int mode = 0; mode < 5; ++mode) {
        start();
        program(2);
        targets(&target);
        vertex_setup(CPU_AT, 256, 16);
        ubo(UB, 256);
        draw();
        const size_t first = w.used;
        if (mode) update(UB + 16, 16);
        draw();
        const size_t second = w.used;
        if (mode) update(TEX, 16);
        draw();
        cg_rec_end(&w);
        const size_t split = w.used;
        const size_t third = w.used - split;
        if (mode >= 2) update(CPU_AT + 16, 16);
        draw();
        cg_rec_end(&w);
        const void *recs[] = {buf, buf + split};
        size_t bytes[] = {split, w.used - split};
        const int count = mode >= 2 ? 2 : 1;
        const size_t offsets0[] = {first, mode == 3 ? split : second};
        const size_t offsets1[] = {third};
        const size_t *offsets[] = {offsets0, offsets1};
        const size_t counts[] = {mode ? 2u : 0u, 1};
        VirtMap virt;
        std::vector<std::vector<uint64_t>> resolved;
        BuildEnv env{};
        env.bt = &bt, env.progs = progs, env.nprogs = std::size(progs);
        env.skip_feedback_count = 1;
        env.scratch_lo = SCR, env.scratch_hi = SCR + SCR_BYTES;
        if (mode == 4) {
            // One virtual update expands to two records, shifting every later offset.
            virt.pool_add(UB, 64, CG_POOL_VIRTUAL);
            virt.map({UB, UB + 0x10000, 24});
            virt.map({UB + 24, UB + 0x20000, 40});
            VirtStats stats{};
            virt_resolve_recs(virt, recs, bytes, count, &resolved, &stats);
            T_EQ_U64(stats.records_split, 1);
            T_CHECK(recs[0] != buf);
            env.virt = &virt;
        }
        Schedule scanned, hinted;
        BuildState a, b;
        build_passes(env, &a, recs, bytes, count, &scanned);
        env.transfer_offsets = offsets, env.transfer_counts = counts;
        build_passes(env, &b, recs, bytes, count, &hinted);
        T_EQ_U64(scanned.transfers, hinted.transfers);
        T_EQ_U64(scanned.hoisted, hinted.hoisted);
        T_EQ_U64(scanned.splits_dep, hinted.splits_dep);
        T_EQ_U64(scanned.versions, hinted.versions);
        T_EQ_U64(scanned.draws, hinted.draws);
        T_EQ_U64(scanned.passes.size(), hinted.passes.size());
        T_CHECK(scanned.query_draws == hinted.query_draws);
        T_EQ_U64(scanned.items.size(), hinted.items.size());
        for (size_t i = 0; i < std::min(scanned.items.size(), hinted.items.size()); ++i) {
            const auto &x = scanned.items[i], &y = hinted.items[i];
            T_EQ_U64(x.kind, y.kind);
            T_EQ_U64(x.pass, y.pass);
            T_EQ_U64(x.vertex_streams, y.vertex_streams);
            T_EQ_U64(x.end_reason, y.end_reason);
            if (x.rec && y.rec) T_CHECK(x.rec->size == y.rec->size && !memcmp(x.rec, y.rec, x.rec->size));
            else T_CHECK(x.rec == y.rec);
        }
    }
    // A truncated trailing transfer record must not be read past the recording byte bound.
    start();
    targets(&target);
    draw();
    const size_t cut_off = w.used;
    update(UB + 16, 16);
    const size_t full_used = w.used;
    const void *trunc_recs[] = {buf};
    const size_t trunc_bytes[] = {full_used - 4};
    const size_t trunc_offsets0[] = {cut_off};
    const size_t *trunc_offsets[] = {trunc_offsets0};
    const size_t trunc_counts[] = {1};
    BuildEnv trunc_env{};
    trunc_env.bt = &bt, trunc_env.progs = progs, trunc_env.nprogs = std::size(progs);
    trunc_env.skip_feedback_count = 1;
    Schedule trunc_scanned, trunc_hinted;
    BuildState ta, tb;
    build_passes(trunc_env, &ta, trunc_recs, trunc_bytes, 1, &trunc_scanned);
    trunc_env.transfer_offsets = trunc_offsets, trunc_env.transfer_counts = trunc_counts;
    build_passes(trunc_env, &tb, trunc_recs, trunc_bytes, 1, &trunc_hinted);
    T_EQ_U64(trunc_scanned.draws, 1);
    T_EQ_U64(trunc_scanned.transfers, 0);
    T_EQ_U64(trunc_hinted.draws, 1);
    T_EQ_U64(trunc_hinted.transfers, 0);

    // An UPDATE whose declared inline byte count exceeds its record size must be rejected with and without hints.
    start();
    targets(&target);
    draw();
    const size_t bad_off = w.used;
    auto *bad = static_cast<CgRecUpdate *>(cg_rec_put(&w, CG_REC_UPDATE, sizeof(CgRecUpdate) + 8));
    bad->dst = UB + 16, bad->size = 64;
    cg_rec_end(&w);
    const void *bad_recs[] = {buf};
    const size_t bad_bytes[] = {w.used};
    const size_t bad_offsets0[] = {bad_off};
    const size_t *bad_offsets[] = {bad_offsets0};
    BuildEnv bad_env{};
    bad_env.bt = &bt, bad_env.progs = progs, bad_env.nprogs = std::size(progs);
    bad_env.skip_feedback_count = 1;
    Schedule bad_scanned, bad_hinted;
    BuildState ba, bb;
    build_passes(bad_env, &ba, bad_recs, bad_bytes, 1, &bad_scanned);
    bad_env.transfer_offsets = bad_offsets, bad_env.transfer_counts = trunc_counts;
    build_passes(bad_env, &bb, bad_recs, bad_bytes, 1, &bad_hinted);
    T_EQ_U64(bad_scanned.draws, 1);
    T_EQ_U64(bad_scanned.transfers, 0);
    T_EQ_U64(bad_hinted.draws, 1);
    T_EQ_U64(bad_hinted.transfers, 0);
}

void cached_uniform_words() {
    struct Input {
        uint8_t bytes[64] = {};
        unsigned lookups = 0;
    } input;
    const auto addr = reinterpret_cast<uint64_t>(input.bytes);
    const CgImage target = image(RT, 64, 64);
    uint32_t id = 65;
    memcpy(input.bytes, &id, sizeof id);
    memcpy(input.bytes + 32, &id, sizeof id);
    start();
    program(3);
    targets(&target);
    ubo(addr, 16);
    draw(), draw();
    update(addr, 4);
    draw();
    ubo(addr + 32, 16);
    draw(), draw();
    cg_rec_end(&w);
    const void *recs[] = {buf};
    const size_t sizes[] = {w.used};
    BuildEnv env{};
    env.bt = &bt, env.progs = progs, env.nprogs = std::size(progs);
    env.no_version = 1, env.cpu_user = &input;
    env.cpu_bytes = [](void *user, uint64_t a, uint64_t size) -> const uint8_t * {
        const auto &m = *static_cast<Input *>(user);
        const uint64_t off = a - reinterpret_cast<uint64_t>(m.bytes);
        return off < sizeof m.bytes && size <= sizeof m.bytes - off ? m.bytes + off : nullptr;
    };
    BuildState a, b;
    Schedule uncached, cached;
    build_passes(env, &a, recs, sizes, 1, &uncached);
    env.cpu_handle_range = [](void *user, uint64_t a, uint64_t size, CgRange &range) {
        auto &m = *static_cast<Input *>(user);
        ++m.lookups;
        const uint64_t off = a - reinterpret_cast<uint64_t>(m.bytes);
        if (off >= sizeof m.bytes || size > sizeof m.bytes - off) return false;
        range = {reinterpret_cast<uint64_t>(m.bytes), sizeof m.bytes};
        return true;
    };
    SubmitSample profile{};
    env.profile = &profile;
    build_passes(env, &b, recs, sizes, 1, &cached);
    // One search per clean base and one for the write. Repeated reads take the base-pointer path.
    T_EQ_U64(profile.value[SM_UNIFORM_OVERLAP_SEARCH], uniform_gap_cache_enabled ? 3 : 5);
    T_EQ_U64(profile.value[SM_HANDLE_LOCAL], 1);
    T_EQ_U64(cached.handle_draws, 4);
    T_EQ_U64(cached.handle_unknown, 1);
    T_EQ_U64(cached.handle_draws, uncached.handle_draws);
    T_EQ_U64(cached.handle_unknown, uncached.handle_unknown);
    T_EQ_U64(cached.splits_dep, uncached.splits_dep);
    T_EQ_U64(cached.items.size(), uncached.items.size());
    T_EQ_U64(input.lookups, 1);
}

void cached_vertex_streams_and_targets() {
    CgImage images[8];
    for (unsigned i = 0; i < std::size(images); ++i) images[i] = image(RT + i * 0x10000, 64 - i * 4, 64);
    start();
    program(2);
    vertex_setup(CPU_AT, 256, 16);
    const unsigned order[] = {0, 1, 2, 3, 4, 5, 6, 7, 0};
    for (unsigned i : order) {
        targets(&images[i]), draw();
        targets(nullptr);
        targets(&images[i]), draw();
    }
    auto *attr = static_cast<CgRecVattr *>(cg_rec_put(&w, CG_REC_VATTR, sizeof(CgRecVattr)));
    attr->first = 0, attr->n = 1, attr->a[0] = {0x25, 4, 1};
    draw();
    auto *binding = static_cast<CgRecVbuf *>(cg_rec_put(&w, CG_REC_VBUF, sizeof(CgRecVbuf)));
    binding->first = 1, binding->n = 1, binding->r[0] = {CPU_AT + 512, 256};
    draw();
    const auto schedule = run(0, 0, 0, 0, 0, 0, 1);
    T_EQ_U64(schedule.passes.size(), std::size(order));
    T_EQ_U64(schedule.target_merges, std::size(order));
    for (unsigned i = 0; i < schedule.passes.size() && i < std::size(order); ++i) {
        T_EQ_U64(schedule.passes[i].color[0].img.addr, images[order[i]].addr);
        T_EQ_U64(schedule.passes[i].w, images[order[i]].width);
    }
    std::vector<uint32_t> streams;
    for (const Item &it : schedule.items)
        if (it.kind == IT_REC && it.rec->op == CG_REC_DRAW) streams.push_back(it.vertex_streams);
    std::vector<uint32_t> expected(2 * std::size(order), 1);
    expected.push_back(0);
    expected.push_back(2);
    T_CHECK(streams == expected);
}

// The derived summary flags keep the builder's predicates: graphics stages (task and mesh too) for stage scans and
// memory writes, every present stage (compute too) for dynamic and unknown textures; finalizing again resets them.
// A ready summary with no graphics stage reads nothing through its stages on any of the three draw scans (reads,
// clear folding, barrier); an unready one is conservative and reads every graphics UBO.
static void zero_graphics_mask() {
    CgImage a = image(RT, 64, 64), b = image(RT2, 64, 64);
    auto fold = [&](uint32_t id, int skip_feedback) {
        start();
        program();
        targets(&a), clear_color(0);
        targets(&b), ubo(RT, 256), program(id), draw();
        targets(&a), ubo(UB, 256), program(), draw();
        return run(0, 0, 0, 0, 0, 0, skip_feedback);
    };
    for (int skip_feedback : {0, 1}) {
        T_EQ_U64(fold(9, skip_feedback).clears_folded, 1);
        T_EQ_U64(fold(10, skip_feedback).clears_folded, 0);
    }
    auto split = [&](uint32_t id) {
        start();
        program();
        targets(&a), draw();
        barrier();
        ubo(RT, 256), program(id), draw();
        return run(0, 0, 0, 0, 0, 0, 1);
    };
    T_EQ_U64(split(9).passes.size(), 1);
    T_EQ_U64(split(10).passes.size(), 2);
}

static void summary_flags() {
    ProgramSummary sum{};
    sum.st[CG_STAGE_VS].present = 1;
    sum.st[CG_STAGE_MESH].present = 1;
    sum.st[CG_STAGE_CS].present = 1;
    sum.st[CG_STAGE_CS].tex_dynamic = sum.st[CG_STAGE_CS].tex_unknown = sum.st[CG_STAGE_CS].mem_write = 1;
    sum.st[CG_STAGE_FS].mem_write = 1;   // (not present: ignored)
    finalize_program_summary(sum);
    T_EQ_U64(sum.gfx_stage_mask, (1u << CG_STAGE_VS) | (1u << CG_STAGE_MESH));
    T_EQ_U64(sum.gfx_mem_write, 0);
    T_EQ_U64(sum.any_tex_dynamic, 1);
    T_EQ_U64(sum.any_tex_unknown, 1);
    sum.st[CG_STAGE_CS].present = 0;
    sum.st[CG_STAGE_MESH].mem_write = 1;
    finalize_program_summary(sum);
    T_EQ_U64(sum.gfx_mem_write, 1);
    T_EQ_U64(sum.any_tex_dynamic, 0);
    T_EQ_U64(sum.any_tex_unknown, 0);
}

int main(void) {
    summary_flags();
    memset(&prog, 0, sizeof prog);
    prog.ready = 1;
    prog.st[CG_STAGE_VS].present = 1;
    prog.st[CG_STAGE_FS].present = 1, prog.st[CG_STAGE_FS].ubo_mask = 1, prog.st[CG_STAGE_FS].tex_mask = 1;
    prog.st[CG_STAGE_FS].colors = 0xffffffffu;   // (every component of every target)
    prog_v = prog;
    prog_v.st[CG_STAGE_VS].inputs = 1;
    prog_h = prog;
    prog_h.st[CG_STAGE_FS].tex_mask = 0, prog_h.st[CG_STAGE_FS].tex_dynamic = 1, prog_h.st[CG_STAGE_FS].nrefs = 1;
    prog_h.st[CG_STAGE_FS].refs[0] = HandleRef{3, 3, 0, 0, 1, 0, 1, 0, 8};
    prog_u = prog_h;
    prog_u.st[CG_STAGE_FS].tex_unknown = 1, prog_u.st[CG_STAGE_FS].nrefs = 0;
    prog_w = prog;
    prog_w.st[CG_STAGE_FS].tex_mask = 0;
    prog_w.st[CG_STAGE_FS].mem_write = 1;
    prog_c = prog;
    prog_c.st[CG_STAGE_FS].colors = 0xf;
    finalize_program_summary(prog);
    finalize_program_summary(prog_v);
    finalize_program_summary(prog_h);
    finalize_program_summary(prog_u);
    finalize_program_summary(prog_c);
    finalize_program_summary(prog_w);
    prog_cs.ready = 1;
    prog_cs.st[CG_STAGE_CS].present = 1, prog_cs.st[CG_STAGE_CS].ubo_mask = 1;
    finalize_program_summary(prog_cs);
    prog_nr = prog_cs;
    prog_nr.ready = 0;
    zero_graphics_mask();
    rule1_rebind();
    rule1_change();
    late_transfer();
    transfer_hints();
    cached_vertex_streams_and_targets();
    cached_uniform_words();
    raw_record_writer();
    rule2_hoist();
    unknown_vertex_input();
    buffer_image_slice_hazards();
    rule3_exact();
    indirect_arguments();
    rule4_clear();
    rule5_feedback();
    gs_prestep_hint();
    rule6_barrier();
    compact_records_and_query_segments();
    skip_feedback_equivalence();
    readonly_vertex_barrier();
    shader_memory_write_ordering();
    split_virtual_target_ordering();
    skipped_texture_reads_ordering();
    rule9_fold();
    versions();
    index_bounds();
    ranges();
    store_keep();
    color_outputs();
    return T_DONE();
}
