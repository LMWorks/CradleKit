// SPDX-License-Identifier: GPL-3.0-or-later
// The pass builder's rules as small programs (gfx/core/pass.cpp): each writes a recording, forms its passes and
// checks them. No GPU, no game. Every rule with a switch is also run with it off, which must give the old count.
#include "t.h"
#include "core/core_int.h"

using namespace cg;

namespace {

uint8_t buf[1 << 16] __attribute__((aligned(8)));
CgRecWriter w;
Bindless bt;
ProgramSummary prog;   // program 1: vertex and fragment, reads uniform slot 0 and texture slot 0
const ProgramSummary *progs[2] = {nullptr, &prog};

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
void program() { ((CgRecProgram *)cg_rec_put(&w, CG_REC_PROGRAM, sizeof(CgRecProgram)))->program = 1; }
void ubo(uint64_t addr, uint64_t size) {
    CgRecBuf *b = (CgRecBuf *)cg_rec_put(&w, CG_REC_UBO, sizeof(CgRecBuf));
    b->stage = CG_STAGE_FS, b->index = 0, b->r = CgRange{addr, size};
}
void tex(uint32_t id) {
    CgRecHandles *h = (CgRecHandles *)cg_rec_put(&w, CG_REC_TEX, sizeof(CgRecHandles));
    h->stage = CG_STAGE_FS, h->first = 0, h->n = 1, h->h[0] = id;
}
void draw() {
    CgRecDraw *d = (CgRecDraw *)cg_rec_put(&w, CG_REC_DRAW, sizeof(CgRecDraw));
    d->prim = 4, d->count = 3, d->instances = 1;
}
void update(uint64_t dst, uint64_t size) {
    CgRecUpdate *u = (CgRecUpdate *)cg_rec_put(&w, CG_REC_UPDATE, sizeof(CgRecUpdate) + size);
    u->dst = dst, u->size = size;
}
void clear_color(int slot) {
    CgRecClearColor *c = (CgRecClearColor *)cg_rec_put(&w, CG_REC_CLEAR_COLOR, sizeof(CgRecClearColor));
    c->slot = slot, c->mask = 0xf, c->c.f[0] = 1;
}
void scissor(int x, int y, int ww, int hh) {
    CgRecScissors *s = (CgRecScissors *)cg_rec_put(&w, CG_REC_SCISSORS, sizeof(CgRecScissors));
    s->first = 0, s->n = 1, s->r[0][0] = x, s->r[0][1] = y, s->r[0][2] = ww, s->r[0][3] = hh;
}

Schedule run(int no_merge = 0, int no_hoist = 0, int no_clear = 0) {
    cg_rec_end(&w);
    T_CHECK(cg_rec_valid(buf, w.used));
    BuildEnv env = {&bt, progs, 2, no_merge, no_hoist, no_clear};
    Schedule s;
    BuildState st;   // each program starts from NVN's defaults
    const void *r[1] = {buf};
    size_t n[1] = {w.used};
    build_passes(env, &st, r, n, 1, &s);
    return s;
}

const uint64_t RT = 0x1000000, RT2 = 0x2000000, UB = 0x3000000, TEX = 0x4000000;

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

// Rule 3: byte exactness. An update one byte past a read range is hoisted; one touching its last byte is not.
void rule3_exact() {
    CgImage a = image(RT, 64, 64);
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

int main(void) {
    memset(&prog, 0, sizeof prog);
    prog.ready = 1;
    prog.st[CG_STAGE_VS].present = 1;
    prog.st[CG_STAGE_FS].present = 1, prog.st[CG_STAGE_FS].ubo_mask = 1, prog.st[CG_STAGE_FS].tex_mask = 1;
    rule1_rebind();
    rule1_change();
    rule2_hoist();
    rule3_exact();
    rule4_clear();
    rule5_feedback();
    ranges();
    return T_DONE();
}
