// SPDX-License-Identifier: GPL-3.0-or-later
// The pass builder: one batch's recordings to host render passes and the schedule a back end encodes (plan 2.4).
//   1. SetRenderTargets does not end a pass by itself: the new targets are compared with the open pass's by image
//      and view, trailing empty slots ignored; an empty binding is pending until the next binding or real work.
//   2. Work that is not a draw (uniform updates, buffer copies and fills, texture copies and clears, dispatches,
//      barriers) does not end the pass unless its bytes meet the pass's: it is hoisted before the pass instead.
//   3. Dependencies are byte-exact: what a draw reads (the vertex streams its attributes use, the index range, the
//      uniform ranges and textures its program reads, as bound) and what the pass writes (its attachments' bytes);
//      nothing unknown is taken as everything.
//   4. A clear is a load action: it waits for the pass that holds its target, and only a clear after a draw of the
//      same pass, or one that does not cover the attachment, is recorded inside it.
//   5. A draw that samples an attachment of its own pass is counted (feedback_draws); the pass is not split for it.
//   7. Nothing is elided across passes: every attachment is stored.
//   8. The back end begins and ends passes with dynamic rendering (no render pass objects).
// The switches (BuildEnv no_*) turn rules 1, 2 and 4 off for the A/B.
#include "core_int.h"

namespace cg {

void Schedule::reset() {
    passes.clear(), items.clear();
    draws = clears_load = clears_in_pass = dispatches = transfers = target_binds = target_merges = hoisted = 0;
    splits_dep = splits_feedback = splits_barrier = splits_other = feedback_draws = load_bytes = store_bytes = 0;
    range_merges = 0;
}

uint64_t attach_bytes(const Attach &a) {
    FormatInfo f = format_info(a.view.format ? a.view.format : a.img.format);
    uint32_t s = a.img.samples > 1 ? a.img.samples : 1;
    return (uint64_t)((a.w + f.bw - 1) / f.bw) * ((a.h + f.bh - 1) / f.bh) * f.bpb * s;
}

static void make_attach(const CgImage *img, const CgView *v, Attach *a) {
    a->img = *img, a->view = *v, a->key = cg_image_key(img);
    uint32_t lv = v->base_level;
    a->w = img->width >> lv ? img->width >> lv : 1, a->h = img->height >> lv ? img->height >> lv : 1;
    uint32_t layers = img->layers ? img->layers : 1;
    if (v->layers && img->layer_size && layers > 1) {
        a->lo = img->addr + (uint64_t)v->base_layer * img->layer_size;
        a->hi = a->lo + (uint64_t)v->layers * img->layer_size;
    } else {
        a->lo = img->addr, a->hi = img->addr + img->size;
    }
}

static int same_attach(const Attach &a, const Attach &b) {
    return a.key == b.key && a.view.base_level == b.view.base_level && a.view.base_layer == b.view.base_layer &&
           a.view.layers == b.view.layers && a.view.format == b.view.format && a.view.target == b.view.target;
}

namespace {

struct Targets {
    uint32_t ncolor;   // up to the last bound slot
    uint8_t has_color[CG_MAX_COLOR], has_depth;
    Attach color[CG_MAX_COLOR], depth;
};

int targets_empty(const Targets &t) { return !t.ncolor && !t.has_depth; }

int same_targets(const Targets &a, const Targets &b) {
    if (a.ncolor != b.ncolor || a.has_depth != b.has_depth) return 0;
    for (uint32_t i = 0; i < a.ncolor; i++)
        if (a.has_color[i] != b.has_color[i] || (a.has_color[i] && !same_attach(a.color[i], b.color[i]))) return 0;
    return !a.has_depth || same_attach(a.depth, b.depth);
}

struct Builder {
    const BuildEnv &env;
    Schedule &s;
    Targets cur = {};          // the targets the next work draws into
    int open = -1;             // the pass whose items are being written; -1 none
    size_t open_begin = 0;     // index of its IT_BEGIN in s.items
    int open_has_work = 0;     // a draw or an in-pass clear went into it
    int pending_empty = 0;     // an empty binding came after the open pass's targets
    uint8_t next_reason = SPLIT_NONE;
    RangeSet reads, writes;    // of the open pass: what its draws read, its attachments
    // bound state the dependency rules read (carried over batches)
    uint32_t &program;
    CgVattr (&vattr)[CG_MAX_VERTEX];
    CgRange (&vbuf)[CG_MAX_VERTEX];
    CgRange (&ubo)[CG_STAGES][CG_MAX_UBO];
    uint64_t (&tex)[CG_STAGES][CG_MAX_TEX];
    int32_t (&scissor)[4];

    Builder(const BuildEnv &e, BuildState &st, Schedule &o)
        : env(e), s(o), program(st.program), vattr(st.vattr), vbuf(st.vbuf), ubo(st.ubo), tex(st.tex),
          scissor(st.scissor) {}

    void item(uint32_t kind, uint32_t pass, const CgRecHdr *rec) { s.items.push_back(Item{kind, pass, rec}); }

    void close(uint8_t why) {
        if (open < 0) return;
        Pass &p = s.passes[(size_t)open];
        for (uint32_t i = 0; i < p.ncolor; i++)
            if (p.has_color[i]) s.store_bytes += attach_bytes(p.color[i]), s.load_bytes += p.load[i] == LOAD_LOAD ? attach_bytes(p.color[i]) : 0;
        if (p.has_depth)
            s.store_bytes += attach_bytes(p.depth), s.load_bytes += p.load_depth == LOAD_LOAD ? attach_bytes(p.depth) : 0;
        item(IT_END, (uint32_t)open, nullptr);
        s.range_merges += reads.merges + writes.merges;
        reads.merges = writes.merges = 0;
        open = -1, open_has_work = 0, pending_empty = 0;
        next_reason = why;
    }

    // The open pass, begun for the current targets when there is none
    Pass &begin() {
        if (open >= 0) return s.passes[(size_t)open];
        Pass p;
        memset(&p, 0, sizeof p);
        p.ncolor = cur.ncolor;
        memcpy(p.has_color, cur.has_color, sizeof p.has_color);
        p.has_depth = cur.has_depth;
        uint32_t w = 0x7fffffff, h = 0x7fffffff;
        for (uint32_t i = 0; i < cur.ncolor; i++)
            if (cur.has_color[i]) {
                p.color[i] = cur.color[i];
                if (cur.color[i].w < w) w = cur.color[i].w;
                if (cur.color[i].h < h) h = cur.color[i].h;
            }
        if (cur.has_depth) {
            p.depth = cur.depth;
            if (cur.depth.w < w) w = cur.depth.w;
            if (cur.depth.h < h) h = cur.depth.h;
        }
        p.w = w == 0x7fffffff ? 0 : w, p.h = h == 0x7fffffff ? 0 : h;
        p.begun_by = next_reason;
        s.passes.push_back(p);
        open = (int)s.passes.size() - 1;
        open_begin = s.items.size();
        item(IT_BEGIN, (uint32_t)open, nullptr);
        reads.clear(), writes.clear();
        for (uint32_t i = 0; i < cur.ncolor; i++)
            if (cur.has_color[i]) writes.add(cur.color[i].lo, cur.color[i].hi);
        if (cur.has_depth) writes.add(cur.depth.lo, cur.depth.hi);
        return s.passes[(size_t)open];
    }

    // Work that is not a draw: before the open pass when its bytes do not meet the pass's (rule 2), else the pass
    // ends before it. reads_r / writes_r: its ranges.
    void transfer(const CgRecHdr *h, const CgRange *rd, int nrd, const CgRange *wr, int nwr) {
        s.transfers++;
        if (open < 0) {
            item(IT_REC, 0, h);
            return;
        }
        int conflict = env.no_hoist;
        for (int i = 0; i < nwr && !conflict; i++)
            conflict = reads.overlaps(wr[i].addr, wr[i].addr + wr[i].size) ||
                       writes.overlaps(wr[i].addr, wr[i].addr + wr[i].size);
        for (int i = 0; i < nrd && !conflict; i++) conflict = writes.overlaps(rd[i].addr, rd[i].addr + rd[i].size);
        if (!conflict) {   // hoisted: in front of the pass's IT_BEGIN
            s.items.insert(s.items.begin() + (ptrdiff_t)open_begin, Item{IT_REC, 0, h});
            open_begin++;
            s.hoisted++;
            return;
        }
        if (env.no_hoist) s.splits_other++;
        else s.splits_dep++;
        Targets keep = cur;
        close(env.no_hoist ? SPLIT_OTHER : SPLIT_DEP);
        cur = keep;
        item(IT_REC, 0, h);
    }

    // What a draw reads, by the program's summary: unknown programs read every bound range of the stages it has
    void draw_reads(CgRange *out, int *n, int max, const CgRecHdr *h) {
        const ProgramSummary *ps = program < env.nprogs ? env.progs[program] : nullptr;
        auto add = [&](uint64_t a, uint64_t sz) {
            if (sz && *n < max) out[(*n)++] = CgRange{a, sz};
        };
        uint32_t inputs = ps && ps->ready ? ps->st[CG_STAGE_VS].inputs : 0xffff;
        uint32_t streams = 0;
        for (int i = 0; i < CG_MAX_VERTEX; i++)
            if ((inputs >> i & 1) && vattr[i].format) streams |= 1u << vattr[i].stream;
        for (int i = 0; i < CG_MAX_VERTEX; i++)
            if (streams >> i & 1) add(vbuf[i].addr, vbuf[i].size);
        if (h->op == CG_REC_DRAW_IDX) {
            const CgRecDrawIdx *d = (const CgRecDrawIdx *)(h + 1);
            uint32_t isz = d->index_type == 2 ? 4 : d->index_type == 1 ? 2 : 1;
            add(d->ibuf, (uint64_t)d->count * isz);
        }
        for (int st = 0; st < CG_STAGES; st++) {
            if (st == CG_STAGE_CS) continue;
            const StageSummary *ss = ps && ps->ready ? &ps->st[st] : nullptr;
            if (ps && ps->ready && !ss->present) continue;
            uint32_t um = ss ? ss->ubo_mask : 0x3ffff, tm = ss ? ss->tex_mask : 0xffffffffu;
            for (int u = 0; u < CG_MAX_UBO; u++)
                if (um >> u & 1) add(ubo[st][u].addr, ubo[st][u].size);
            for (int t = 0; t < CG_MAX_TEX; t++)
                if ((tm >> t & 1) && tex[st][t]) {
                    const TexEntry *e = env.bt ? env.bt->texture(handle_tex(tex[st][t])) : nullptr;
                    if (e) add(e->img.addr, e->img.size);
                }
        }
    }

    void draw(const CgRecHdr *h) {
        s.draws++;
        if (pending_empty) {   // the empty binding stands: the pass before it is over
            Targets keep = cur;
            close(SPLIT_TARGETS);
            cur = keep;
        }
        CgRange rd[CG_MAX_VERTEX + 1 + 4 * (CG_MAX_UBO + CG_MAX_TEX)];
        int nrd = 0;
        draw_reads(rd, &nrd, (int)(sizeof rd / sizeof *rd), h);
        Pass &p = begin();
        int fb = 0;
        for (int i = 0; i < nrd && !fb; i++) fb = writes.overlaps(rd[i].addr, rd[i].addr + rd[i].size);
        if (fb) s.feedback_draws++;
        for (int i = 0; i < nrd; i++) reads.add(rd[i].addr, rd[i].addr + rd[i].size);
        item(IT_REC, (uint32_t)open, h);
        p.draws++;
        open_has_work = 1;
    }

    int scissor_covers(uint32_t w, uint32_t h) const {
        return scissor[0] <= 0 && scissor[1] <= 0 && (int64_t)scissor[0] + scissor[2] >= (int64_t)w &&
               (int64_t)scissor[1] + scissor[3] >= (int64_t)h;
    }

    void clear(const CgRecHdr *h) {
        if (pending_empty) {
            Targets keep = cur;
            close(SPLIT_TARGETS);
            cur = keep;
        }
        if (targets_empty(cur)) return;   // nothing bound: NVN clears nothing
        Pass &p = begin();
        int as_load = !env.no_clear_load && !open_has_work;
        if (h->op == CG_REC_CLEAR_COLOR) {
            const CgRecClearColor *c = (const CgRecClearColor *)(h + 1);
            uint32_t slot = (uint32_t)c->slot;
            if (slot >= p.ncolor || !p.has_color[slot]) return;
            if (as_load && (c->mask & 0xf) == 0xf && scissor_covers(p.color[slot].w, p.color[slot].h)) {
                p.load[slot] = LOAD_CLEAR;
                memcpy(p.clear[slot].u, c->c.u, 16);
                s.clears_load++;
                return;
            }
        } else {
            const CgRecClearDs *c = (const CgRecClearDs *)(h + 1);
            if (!p.has_depth) return;
            FormatInfo f = format_info(p.depth.view.format ? p.depth.view.format : p.depth.img.format);
            int has_s = f.kind == FMT_DEPTH_STENCIL || f.kind == FMT_STENCIL, has_d = f.kind != FMT_STENCIL;
            int whole = (!has_d || c->depth_mask) && (!has_s || (c->stencil_mask & 0xff) == 0xff);
            if (as_load && whole && scissor_covers(p.depth.w, p.depth.h)) {
                p.load_depth = LOAD_CLEAR, p.load_stencil = LOAD_CLEAR;
                p.clear_depth = c->depth, p.clear_stencil = (uint32_t)c->stencil;
                s.clears_load++;
                return;
            }
        }
        item(IT_REC, (uint32_t)open, h);
        p.clears_in_pass++;
        s.clears_in_pass++;
        open_has_work = 1;
    }

    void targets(const CgRecHdr *h) {
        const CgRecTargets *t = (const CgRecTargets *)(h + 1);
        Targets n;
        memset(&n, 0, sizeof n);
        for (uint32_t i = 0; i < t->ncolor && i < CG_MAX_COLOR; i++)
            if (t->has_color[i]) {
                n.has_color[i] = 1;
                make_attach(&t->color[i], &t->color_view[i], &n.color[i]);
                n.ncolor = i + 1;   // trailing empty slots do not count
            }
        if (t->has_depth) n.has_depth = 1, make_attach(&t->depth, &t->depth_view, &n.depth);
        s.target_binds++;
        if (open >= 0 && !env.no_target_merge) {
            if (targets_empty(n)) {   // pending: decided by the next binding or the next work
                pending_empty = 1;
                cur = n;
                return;
            }
            const Pass &p = s.passes[(size_t)open];
            Targets o;
            memset(&o, 0, sizeof o);
            o.ncolor = p.ncolor, o.has_depth = p.has_depth;
            memcpy(o.has_color, p.has_color, sizeof o.has_color);
            for (uint32_t i = 0; i < p.ncolor; i++) o.color[i] = p.color[i];
            o.depth = p.depth;
            if (same_targets(o, n)) {
                pending_empty = 0;
                cur = n;
                s.target_merges++;
                return;
            }
        }
        close(SPLIT_TARGETS);
        cur = n;
    }

    void barrier(const CgRecHdr *h) {
        // Inside a pass the builder's own tracking orders the draws (a draw reading its pass's attachments is
        // counted, rule 5); outside one the back end orders every item anyway. Kept in the schedule outside passes.
        if (open < 0) item(IT_REC, 0, h);
    }

    void run(const CgRecHdr *h) {
        const void *a = h + 1;
        switch (h->op) {
        case CG_REC_TARGETS: targets(h); return;
        case CG_REC_CLEAR_COLOR: case CG_REC_CLEAR_DS: clear(h); return;
        case CG_REC_DRAW: case CG_REC_DRAW_IDX: case CG_REC_DRAW_IDX_IND: draw(h); return;
        case CG_REC_BARRIER: barrier(h); return;
        case CG_REC_UPDATE: {
            const CgRecUpdate *u = (const CgRecUpdate *)a;
            CgRange w = {u->dst, u->size};
            transfer(h, nullptr, 0, &w, 1);
            return;
        }
        case CG_REC_COPY_BUF: {
            const CgRecCopyBuf *c = (const CgRecCopyBuf *)a;
            CgRange r = {c->src, c->size}, w = {c->dst, c->size};
            transfer(h, &r, 1, &w, 1);
            return;
        }
        case CG_REC_FILL_BUF: {
            const CgRecFillBuf *f = (const CgRecFillBuf *)a;
            CgRange w = {f->dst, f->size};
            transfer(h, nullptr, 0, &w, 1);
            return;
        }
        case CG_REC_COPY_B2I: {
            const CgRecCopyBufImage *c = (const CgRecCopyBufImage *)a;
            CgRange w = {c->img.addr, c->img.size};
            // the source rows: row stride by rows, or the image's size when the stride is unknown
            uint64_t rows = (uint64_t)(c->r.h > 0 ? c->r.h : 1) * (c->r.d > 0 ? c->r.d : 1);
            FormatInfo f = format_info(c->img.format);
            uint64_t rb = c->row_stride > 0 ? (uint64_t)c->row_stride : (uint64_t)(c->r.w > 0 ? c->r.w : 1) * f.bpb;
            CgRange r = {c->buf, rb * ((rows + f.bh - 1) / f.bh)};
            transfer(h, &r, 1, &w, 1);
            return;
        }
        case CG_REC_COPY_I2B: {
            const CgRecCopyBufImage *c = (const CgRecCopyBufImage *)a;
            CgRange r = {c->img.addr, c->img.size};
            uint64_t rows = (uint64_t)(c->r.h > 0 ? c->r.h : 1) * (c->r.d > 0 ? c->r.d : 1);
            FormatInfo f = format_info(c->img.format);
            uint64_t rb = c->row_stride > 0 ? (uint64_t)c->row_stride : (uint64_t)(c->r.w > 0 ? c->r.w : 1) * f.bpb;
            CgRange w = {c->buf, rb * ((rows + f.bh - 1) / f.bh)};
            transfer(h, &r, 1, &w, 1);
            return;
        }
        case CG_REC_COPY_I2I: {
            const CgRecCopyImage *c = (const CgRecCopyImage *)a;
            CgRange r = {c->src.addr, c->src.size}, w = {c->dst.addr, c->dst.size};
            transfer(h, &r, 1, &w, 1);
            return;
        }
        case CG_REC_CLEAR_IMAGE: {
            const CgRecClearImage *c = (const CgRecClearImage *)a;
            CgRange w = {c->img.addr, c->img.size};
            transfer(h, nullptr, 0, &w, 1);
            return;
        }
        case CG_REC_DISPATCH:
            // Compute between draws: not hoisted yet (its bindings would have to travel with it); it ends the pass.
            s.dispatches++;
            if (open >= 0) {
                Targets keep = cur;
                close(SPLIT_OTHER);
                cur = keep;
                s.splits_other++;
            }
            item(IT_REC, 0, h);
            return;
        // state: tracked here for the rules, executed in place by the back end
        case CG_REC_PROGRAM: program = ((const CgRecProgram *)a)->program; break;
        case CG_REC_VATTR: {
            const CgRecVattr *v = (const CgRecVattr *)a;
            for (int i = 0; i < v->n && v->first + i < CG_MAX_VERTEX; i++) vattr[v->first + i] = v->a[i];
            break;
        }
        case CG_REC_VBUF: {
            const CgRecVbuf *v = (const CgRecVbuf *)a;
            for (int i = 0; i < v->n && v->first + i < CG_MAX_VERTEX; i++) vbuf[v->first + i] = v->r[i];
            break;
        }
        case CG_REC_UBO: {
            const CgRecBuf *b = (const CgRecBuf *)a;
            if ((unsigned)b->stage < CG_STAGES && (unsigned)b->index < CG_MAX_UBO) ubo[b->stage][b->index] = b->r;
            break;
        }
        case CG_REC_TEX: {
            const CgRecHandles *t = (const CgRecHandles *)a;
            if ((unsigned)t->stage < CG_STAGES)
                for (int i = 0; i < t->n && t->first + i < CG_MAX_TEX; i++) tex[t->stage][t->first + i] = t->h[i];
            break;
        }
        case CG_REC_SCISSORS: {
            const CgRecScissors *c = (const CgRecScissors *)a;
            if (c->first == 0 && c->n > 0) memcpy(scissor, c->r[0], sizeof scissor);
            break;
        }
        default: break;
        }
        // state goes where it was recorded: into the open pass, or between passes
        item(IT_REC, open >= 0 ? (uint32_t)open : 0, h);
    }
};

}   // namespace

void build_passes(const BuildEnv &env, BuildState *st, const void *const *recs, const size_t *bytes, int n, Schedule *out) {
    out->reset();
    Builder b(env, *st, *out);
    for (int r = 0; r < n; r++) {
        const uint8_t *p = (const uint8_t *)recs[r], *end = p + bytes[r];
        while (p + sizeof(CgRecHdr) <= end) {
            const CgRecHdr *h = (const CgRecHdr *)p;
            if (h->op == CG_REC_END || h->size < sizeof *h) break;
            b.run(h);
            p += h->size;
        }
    }
    b.close(SPLIT_NONE);
}

}   // namespace cg
