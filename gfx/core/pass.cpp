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
//   6. A game barrier inside a pass does not end it by itself: the next draw of the pass that may sample what the pass
//      drew (its reads meet the attachments, or it reads textures through handles the builder cannot name) ends it
//      there, and so does the next transfer when a draw of the pass read such textures. NVN 2's handles are read from
//      the bound uniform bytes when the builder knows them (a version's, or CPU bytes the GPU did not write).
//   9. A pass that only clears (its load actions; no draw, no clear inside it) gives each cleared attachment to the next
//      pass of the batch that attaches it the same way, as that pass's load action, when nothing between them reads or
//      writes its bytes and both passes cover the attachment whole (one layer, the same size); a pass whose clears all
//      went is left out of the schedule.
//   7. Nothing is elided across passes: every attachment is stored.
//   8. The back end begins and ends passes with dynamic rendering (no render pass objects).
// Versions: a uniform update or buffer copy whose bytes earlier draws of the open pass read (Unity writes every
// sprite's vertices to the same place, and every draw's uniforms) would end the pass (rule 2). Instead it is written
// into a version of its extent in scratch memory, hoisted before the pass like any other transfer: the extent is the
// smallest bound vertex or uniform range holding the write (the write alone when none does), the version first takes
// the extent's latest bytes (the real ones, or the last version's) unless the write covers it. The draws after it
// bind the version (builder-made binding records and, for the index range, a rewritten draw), the draws before it
// still read the real bytes, and when the pass ends every extent's last version is copied back and the real bindings
// are bound again. What a version cannot express ends the pass as before: a read that crosses an extent's edge,
// a texture or indirect buffer in an extent, a transfer that reads an extent, a write that meets an attachment or
// crosses an extent's edge, scratch or the extent table full.
// The switches (BuildEnv no_*) turn rules 1, 2, 4, 6 and 9 and versions off for the A/B.
#include <algorithm>
#include <bit>
#include <cstdlib>

#include "core_int.h"

namespace cg {

void Schedule::reset() {
    passes.clear(), items.clear();
    query_draws.assign(1, 0);
    query_ops.clear();
    timestamp_count = 0;
    draws = clears_load = clears_in_pass = dispatches = transfers = target_binds = target_merges = hoisted = 0;
    splits_dep = splits_feedback = splits_barrier = splits_other = feedback_draws = load_bytes = store_bytes = 0;
    stores_kept = store_kept_bytes = 0;
    range_merges = 0;
    versions = version_draws = version_writebacks = version_bytes = version_grows = version_full = scratch_used = 0;
    index_bounds = handle_draws = handle_unknown = clears_folded = passes_elided = 0;
    chunk = 0, chunk_used = 0;
}

CgRecHdr *Schedule::rec_alloc(uint32_t bytes) {
    static const size_t CHUNK = 8192;   // words
    size_t words = (bytes + 7) / 8;
    if (words > CHUNK) return nullptr;
    if (chunk < chunks.size() && chunk_used + words > CHUNK) chunk++, chunk_used = 0;
    if (chunk == chunks.size()) chunks.emplace_back(new uint64_t[CHUNK]), chunk_used = 0;
    CgRecHdr *h = (CgRecHdr *)(chunks[chunk].get() + chunk_used);
    chunk_used += words;
    memset(h, 0, words * 8);
    h->size = (uint32_t)(words * 8);
    return h;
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

void copy_targets(Targets &dst, const Targets &src) {
    dst.ncolor = src.ncolor;
    dst.has_depth = src.has_depth;
    for (uint32_t i = 0; i < src.ncolor; ++i) {
        dst.has_color[i] = src.has_color[i];
        if (src.has_color[i]) dst.color[i] = src.color[i];
    }
    if (src.has_depth) dst.depth = src.depth;
}

bool same_target_record(const CgRecTargets &a, const CgRecTargets &b) {
    if (a.ncolor != b.ncolor || a.has_depth != b.has_depth) return false;
    const uint32_t ncolor = std::min<uint32_t>(a.ncolor, CG_MAX_COLOR);
    if (ncolor && a.has_color[0] && b.has_color[0] && a.color[0].addr != b.color[0].addr) return false;
    if (a.has_depth && a.depth.addr != b.depth.addr) return false;
    if (memcmp(a.has_color, b.has_color, ncolor * sizeof a.has_color[0])) return false;
    for (uint32_t i = 0; i < ncolor; ++i)
        if (a.has_color[i] && (memcmp(&a.color[i], &b.color[i], sizeof a.color[i]) ||
                               memcmp(&a.color_view[i], &b.color_view[i], sizeof a.color_view[i]))) return false;
    return !a.has_depth || (!memcmp(&a.depth, &b.depth, sizeof a.depth) &&
                            !memcmp(&a.depth_view, &b.depth_view, sizeof a.depth_view));
}

int targets_empty(const Targets &t) { return !t.ncolor && !t.has_depth; }

int same_targets(const Pass &a, const Targets &b) {
    if (a.ncolor != b.ncolor || a.has_depth != b.has_depth) return 0;
    for (uint32_t i = 0; i < a.ncolor; i++)
        if (a.has_color[i] != b.has_color[i] || (a.has_color[i] && !same_attach(a.color[i], b.color[i]))) return 0;
    return !a.has_depth || same_attach(a.depth, b.depth);
}

// One read of a draw and where it comes from, so that a version can be bound in its place
enum { RD_VB, RD_UBO, RD_IBUF, RD_OTHER, RD_INDIRECT_INDEX };
struct Read {
    CgRange r;            // the bytes read (RD_VB: the vertices the draw uses, when known)
    uint8_t kind, a, b;   // RD_VB: stream a; RD_UBO: stage a, slot b
};
static const uint64_t SHADOW_MAX = 64 << 10;   // extents up to this keep a CPU copy of their latest bytes when known

static const int MAX_ALIAS = 64;
static const uint64_t VERSION_MAX = 4ull << 20;   // a bound range larger than this is not taken as an extent

static CgRange buffer_image_range(const CgRecCopyBufImage &c) {
    return {c.buf, buffer_image_footprint(c, format_info(c.img.format)).bytes};
}

// The range that transfer() will test against earlier draw reads.
static bool transfer_destination(const CgRecHdr *h, CgRange &w) {
    const void *a = h + 1;
    switch (h->op) {
    case CG_REC_UPDATE: {
        const auto &u = *static_cast<const CgRecUpdate *>(a);
        w = {u.dst, u.size};
        return true;
    }
    case CG_REC_COPY_BUF: {
        const auto &c = *static_cast<const CgRecCopyBuf *>(a);
        w = {c.dst, c.size};
        return true;
    }
    case CG_REC_FILL_BUF: {
        const auto &f = *static_cast<const CgRecFillBuf *>(a);
        w = {f.dst, f.size};
        return true;
    }
    case CG_REC_COPY_B2I: case CG_REC_COPY_I2I: case CG_REC_CLEAR_IMAGE: case CG_REC_UPSCALE: {
        const CgImage &d = h->op == CG_REC_COPY_B2I ? static_cast<const CgRecCopyBufImage *>(a)->img
                         : h->op == CG_REC_COPY_I2I ? static_cast<const CgRecCopyImage *>(a)->dst
                         : h->op == CG_REC_CLEAR_IMAGE ? static_cast<const CgRecClearImage *>(a)->img
                         : static_cast<const CgRecUpscale *>(a)->out;
        w = {d.addr, d.size};
        return true;
    }
    case CG_REC_COPY_I2B:
        w = buffer_image_range(*static_cast<const CgRecCopyBufImage *>(a));
        return true;
    default:
        return false;
    }
}

static bool is_transfer_op(uint32_t op) {
    return op - CG_REC_UPDATE <= CG_REC_CLEAR_IMAGE - CG_REC_UPDATE || op == CG_REC_UPSCALE;
}

static uint64_t range_end(uint64_t addr, uint64_t size) {
    return size > UINT64_MAX - addr ? UINT64_MAX : addr + size;
}

static bool draw_overlap(const RangeSet &set, uint64_t a, uint64_t b) {
    // A range outside the set's extent cannot meet any of its intervals.
    if (!set.n || a >= b || b <= set.lo[0] || a >= set.hi[set.n - 1]) return false;
    if (set.n == 1) return true;
    return set.overlaps(a, b);
}

template<class Overlaps>
bool hits_live_texture(const BuildEnv &env, Overlaps overlaps) {
    if (env.virt || !env.bt) return true;
    const Bindless &bt = *env.bt;
    if (bt.live_tex_lo >= bt.live_tex_hi || !overlaps(bt.live_tex_lo, bt.live_tex_hi)) return false;
    auto hits = [&](const TexEntry &entry) {
        return entry.valid && overlaps(entry.img.addr, entry.img.addr + entry.img.size);
    };
    for (size_t i = 0; i < bt.live_tex.size(); ++i)
        for (uint64_t mask = bt.live_tex[i]; mask; mask &= mask - 1)
            if (hits(bt.tex[i * 64 + std::countr_zero(mask)])) return true;
    return false;
}

constexpr uint32_t all_gfx_stages = ((1u << CG_STAGES) - 1) & ~(1u << CG_STAGE_CS);

struct Builder {
    const BuildEnv &env;
    Schedule &s;
    Targets cur;               // the targets the next work draws into
    struct TargetEntry {
        const CgRecTargets *record;   // the recording is immutable during the build
        Targets decoded;
    } target_cache[8];
    uint8_t target_mru[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    const CgRecTargets *cur_target_record = nullptr;
    struct VertexLayout {
        uint32_t gen, inputs, streams;
        uint64_t end[CG_MAX_VERTEX];
    } vertex_layouts[8];
    uint32_t vattr_gen = 1, vbuf_nonzero_mask = 0;
    int open = -1;             // the pass whose items are being written; -1 none
    size_t open_begin = 0;     // index of its IT_BEGIN in s.items
    int open_has_work = 0;     // a draw or an in-pass clear went into it
    int open_dynamic_tex = 0;  // a draw in it reads textures through handles the builder could not read (rule 6)
    bool open_global_read = false;   // unbounded vertex reads must still precede transfers and shader writes
    bool open_mem_write = false;     // a draw may write bytes outside the attachment write set
    bool open_virtual_target = false;
    bool indirect_barrier = false;
    bool barrier_mem_write = false;  // a barrier arrived after a draw in this pass could write outside attachments
    bool writes_hits_tex = false;
    int barrier_pending = 0;   // a game barrier came after some of its draws (rule 6)
    int pending_empty = 0;     // an empty binding came after the open pass's targets
    uint8_t next_reason = SPLIT_NONE;
    uint16_t next_op = 0;      // SPLIT_DEP: what met the pass, for the next pass's record
    uint8_t next_met = 0;
    uint64_t next_addr = 0, next_size = 0;
    bool collect_draw_reads = true, transfer_hits_tex = true;
    const RangeSet *transfer_writes = nullptr;
    // Only transfer destinations query the open pass's reads. Keep distinct destinations
    // separate even when their union is contiguous. Zero selects the general range set.
    CgRange destinations[8];
    unsigned destination_count = 0, read_mask = 0;
    bool read_before_write(CgRange w) const {
        for (unsigned i = 0; i < destination_count; ++i)
            if (destinations[i].addr == w.addr && destinations[i].size == w.size)
                return read_mask & (1u << i);
        return destination_count || reads.overlaps(w.addr, w.addr + w.size);
    }
    RangeSet &reads, &writes;  // of the open pass: what its draws read, its attachments
    // rule 9: attachments that clear-only passes cleared, waiting for a later pass to take the clear
    using Cleared = BuildScratch::Cleared;
    std::vector<Cleared> &cleared;
    uint64_t cleared_lo = UINT64_MAX, cleared_hi = 0;
    bool cleared_hits_tex = false;

    void sync_cleared_bounds(bool added = false) {
        cleared_lo = UINT64_MAX, cleared_hi = 0;
        for (const Cleared &c : cleared) {
            cleared_lo = std::min(cleared_lo, c.a.lo);
            cleared_hi = std::max(cleared_hi, c.a.hi);
        }
        if (cleared.empty()) cleared_hits_tex = false;
        else if (added && env.skip_feedback_count && !cleared_hits_tex)
            cleared_hits_tex = hits_live_texture(env, [&](uint64_t a, uint64_t b) {
                if (a >= cleared_hi || cleared_lo >= b || a >= b) return false;
                return std::any_of(cleared.begin(), cleared.end(),
                                   [&](const Cleared &c) { return a < c.a.hi && c.a.lo < b; });
            });
    }
    // bound state the dependency rules read (carried over batches)
    uint32_t &program;
    CgVattr (&vattr)[CG_MAX_VERTEX];
    CgRange (&vbuf)[CG_MAX_VERTEX];
    CgRange (&ubo)[CG_STAGES][CG_MAX_UBO];
    uint64_t (&tex)[CG_STAGES][CG_MAX_TEX];
    int32_t (&scissor)[4];
    // versions of the open pass: real extent [lo, hi) -> its latest version at s
    struct Alias {
        uint64_t lo, hi, s;
        const uint8_t *shadow;   // the version's bytes as the GPU will have them, when the builder knows them
    } alias[MAX_ALIAS];
    BuildState &st;
    // Only Builder::transfer mutates gpu_written during this build. A new builder starts with no cached gap.
    uint64_t uniform_gap_begin = 0, uniform_gap_end = 0;
    CgRange uniform_cpu_range{};
    struct UniformBase {
        uint64_t addr, size, epoch;
        const uint8_t *ptr;
    } uniform_bases[CG_STAGES][CG_MAX_UBO];
    uint64_t uniform_epoch = 1;
    int nalias = 0;
    uint64_t scr;                                  // next free scratch byte
    uint64_t vb_cur[CG_MAX_VERTEX] = {};           // what the back end has bound: 0 the real range, else a version
    uint64_t ubo_cur[CG_STAGES][CG_MAX_UBO] = {};

    // A draw's reads and the versions they take: the fixed arrays, or larger ones once a draw had more (a stage's
    // handle refs can name up to 64 textures each)
    struct DrawReads {
        static constexpr int N = CG_MAX_VERTEX + 3 + 5 * (CG_MAX_UBO + CG_MAX_TEX) + 64;
        Read fixed[N];
        uint64_t fixed_to[N];
        std::vector<Read> more;
        std::vector<uint64_t> more_to;
        Read *rd = fixed;
        uint64_t *to = fixed_to;
        int cap = N;
        void enlarge() {
            std::vector<Read> larger((size_t)cap * 2);
            std::copy_n(rd, cap, larger.begin());
            more.swap(larger), more_to.resize(more.size());
            rd = more.data(), to = more_to.data(), cap *= 2;
        }
    } draw_list;

    Builder(const BuildEnv &e, BuildState &st, Schedule &o)
        : env(e), s(o), reads(st.scratch.reads), writes(st.scratch.writes), cleared(st.scratch.cleared),
          program(st.program), vattr(st.vattr), vbuf(st.vbuf), ubo(st.ubo), tex(st.tex), scissor(st.scissor),
          st(st), scr(e.scratch_lo) {
        cur.ncolor = 0, cur.has_depth = 0;
        for (auto &entry : target_cache) entry.record = nullptr;
        for (auto &layout : vertex_layouts) layout.gen = 0;
        for (auto &stage : uniform_bases)
            for (auto &base : stage) base.epoch = 0;
        for (int i = 0; i < CG_MAX_VERTEX; ++i)
            if (vbuf[i].size) vbuf_nonzero_mask |= 1u << i;
    }

    const VertexLayout &vertex_layout(uint32_t inputs) {
        auto &layout = vertex_layouts[(inputs ^ (inputs >> 8) ^ (inputs >> 16) ^ (inputs >> 24)) & 7];
        if (layout.gen == vattr_gen && layout.inputs == inputs) return layout;
        layout.gen = vattr_gen, layout.inputs = inputs, layout.streams = 0;
        memset(layout.end, 0, sizeof layout.end);
        for (uint32_t mask = inputs; mask; mask &= mask - 1) {
            const auto &a = vattr[std::countr_zero(mask)];
            if (!a.format || a.stream >= CG_MAX_VERTEX) continue;
            layout.streams |= 1u << a.stream;
            const FormatInfo f = format_info(a.format);
            layout.end[a.stream] = std::max(layout.end[a.stream], (uint64_t)a.offset + (f.bpb ? f.bpb : 16));
        }
        return layout;
    }

    // CPU bytes the GPU also has (never bytes the GPU may have written)
    const uint8_t *trusted_cpu(uint64_t a, uint64_t n) const {
        if (!env.cpu_bytes || st.gpu_unknown || st.gpu_written.overlaps(a, a + n)) return nullptr;
        return env.cpu_bytes(env.cpu_user, a, n);
    }
    uint8_t *raw_alloc(uint64_t n) {
        CgRecHdr *h = s.rec_alloc((uint32_t)(sizeof(CgRecHdr) + n));
        return h ? (uint8_t *)(h + 1) : nullptr;
    }

    bool scratch_failed = false;
    int versions_on() const { return !env.no_version && !env.no_hoist && env.scratch_hi > env.scratch_lo; }
    // the alias [a, b) meets: -1 none; -2 more than one
    int alias_meeting(uint64_t a, uint64_t b) const {
        int k = -1;
        for (int i = 0; i < nalias; i++)
            if (a < alias[i].hi && alias[i].lo < b) k = k == -1 ? i : -2;
        return k;
    }
    // Where a read of [a, a + n) goes: 0 the real bytes, 1 *to a version, -1 impossible (it crosses an extent's edge)
    int target(uint64_t a, uint64_t n, uint64_t *to) const {
        if (!n || !nalias) return 0;
        int k = alias_meeting(a, a + n);
        if (k == -1) return 0;
        if (k < 0 || a < alias[k].lo || a + n > alias[k].hi) return -1;
        *to = alias[k].s + (a - alias[k].lo);
        return 1;
    }
    const CgRecHdr *mk_copy(uint64_t src, uint64_t dst, uint64_t size) {
        CgRecHdr *h = s.rec_alloc(sizeof(CgRecHdr) + sizeof(CgRecCopyBuf));
        h->op = CG_REC_COPY_BUF;
        CgRecCopyBuf *c = (CgRecCopyBuf *)(h + 1);
        c->src = src, c->dst = dst, c->size = size;
        return h;
    }
    const CgRecHdr *mk_vbuf(int slot, CgRange r) {
        CgRecHdr *h = s.rec_alloc(sizeof(CgRecHdr) + sizeof(CgRecVbuf));
        h->op = CG_REC_VBUF;
        CgRecVbuf *v = (CgRecVbuf *)(h + 1);
        v->first = slot, v->n = 1, v->r[0] = r;
        return h;
    }
    const CgRecHdr *mk_ubo(int st, int slot, CgRange r) {
        CgRecHdr *h = s.rec_alloc(sizeof(CgRecHdr) + sizeof(CgRecBuf));
        h->op = CG_REC_UBO;
        CgRecBuf *b = (CgRecBuf *)(h + 1);
        b->stage = st, b->index = slot, b->r = r;
        return h;
    }
    // A copy of a record (a transfer, a draw) with the 8 bytes at payload offset off replaced
    const CgRecHdr *mk_patched(const CgRecHdr *o, size_t off, uint64_t v) {
        CgRecHdr *h = s.rec_alloc(o->size);
        if (!h) return nullptr;
        memcpy(h, o, o->size);
        memcpy((uint8_t *)(h + 1) + off, &v, 8);
        return h;
    }
    void hoist(const CgRecHdr *h) {
        s.items.insert(s.items.begin() + (ptrdiff_t)open_begin, Item{IT_REC, 0, h});
        open_begin++;
    }

    void item(uint32_t kind, uint32_t pass, const CgRecHdr *rec) { s.items.push_back(Item{kind, pass, rec}); }

    // ---- Store actions: an attachment the pass loaded and never wrote keeps its memory (STORE_OP_NONE), as nxnative's
    // sd_finish does for an unchanged loaded attachment (dm/gfx/nvn/nvn_mtl.m). Written: a draw with channel mask bits
    // for it (raster discard off), or with depth writes (depth test and write on), or stencil writes (stencil test on and
    // a write mask), an in-pass clear, or the load action's clear. Image stores into an attachment go around the tiles
    // and are kept the better for it. Unknown depth state (not seen in this run yet) counts as writing. A colour
    // target the program's pixel stage has no output for is not written (program_colors).
    void mark_writes(Pass &p) {
        if (st.raster_discard) return;
        const uint32_t chmask = st.chmask & program_colors(program < env.nprogs ? env.progs[program] : nullptr);
        for (uint32_t i = 0; i < p.ncolor && i < 8; i++)
            if (p.has_color[i] && (chmask >> (4 * i) & 0xf)) p.wrote[i] = 1;
        if (!p.has_depth) return;
        if (!st.ds_known || st.ds[0] || st.ds[3]) p.read_ds = 1;
        if (!st.ds_known || (st.ds[0] && st.ds[1])) p.wrote_depth = 1;
        if (!st.ds_known || (st.ds[3] && ((st.stencil_wmask[0] | st.stencil_wmask[1]) & 0xff))) p.wrote_stencil = 1;
    }
    // (a kept colour attachment is not read either: a channel mask of 0 also leaves its blending out; a kept depth
    // attachment is not read when no draw tests depth or stencil: then LOAD_OP_NONE, where the device has it)
    // slot CG_MAX_COLOR: depth and stencil
    static int pass_keeps(const Pass &p, uint32_t slot) {
        if (slot < CG_MAX_COLOR) return p.load[slot] == LOAD_LOAD && !p.wrote[slot];
        return p.load_depth == LOAD_LOAD && p.load_stencil == LOAD_LOAD && !p.wrote_depth && !p.wrote_stencil;
    }

    void close(uint8_t why) {
        if (open < 0) return;
        Pass &p = s.passes[(size_t)open];
        for (uint32_t i = 0; i < p.ncolor; i++)
            if (p.has_color[i]) {
                const uint64_t b = attach_bytes(p.color[i]);
                s.load_bytes += p.load[i] == LOAD_LOAD ? b : 0;
                if (pass_keeps(p, i)) s.stores_kept++, s.store_kept_bytes += b;
                else s.store_bytes += b;
            }
        if (p.has_depth) {
            const uint64_t b = attach_bytes(p.depth);
            s.load_bytes += p.load_depth == LOAD_LOAD ? b : 0;
            if (pass_keeps(p, CG_MAX_COLOR)) s.stores_kept++, s.store_kept_bytes += b;
            else s.store_bytes += b;
        }
        s.items.push_back({IT_END, (uint32_t)open, nullptr, 0, why});
        if (!env.no_clear_fold && !open_virtual_target && !p.draws && !p.clears_in_pass) {   // rule 9
            const size_t before = cleared.size();
            auto whole = [&](const Attach &a) {
                return a.w == p.w && a.h == p.h && a.img.depth <= 1 && (a.img.layers <= 1 || a.view.layers == 1);
            };
            for (uint32_t i = 0; i < p.ncolor; i++)
                if (p.has_color[i] && p.load[i] == LOAD_CLEAR && whole(p.color[i]) && cleared.size() < 64)
                    cleared.push_back(Cleared{(uint32_t)open, i, p.color[i]});
            if (p.has_depth && p.load_depth == LOAD_CLEAR && p.load_stencil == LOAD_CLEAR && whole(p.depth) && cleared.size() < 64)
                cleared.push_back(Cleared{(uint32_t)open, CG_MAX_COLOR, p.depth});
            if (cleared.size() != before) sync_cleared_bounds(true);
        }
        for (int i = 0; i < nalias; i++) {   // the extents' last versions back to the real bytes
            item(IT_REC, 0, mk_copy(alias[i].s, alias[i].lo, alias[i].hi - alias[i].lo));
            s.version_writebacks++, s.version_bytes += alias[i].hi - alias[i].lo;
        }
        if (nalias) ++uniform_epoch;
        nalias = 0;
        for (int i = 0; i < CG_MAX_VERTEX; i++)
            if (vb_cur[i]) item(IT_REC, 0, mk_vbuf(i, vbuf[i])), vb_cur[i] = 0;
        for (int st = 0; st < CG_STAGES; st++)
            for (int u = 0; u < CG_MAX_UBO; u++)
                if (ubo_cur[st][u]) item(IT_REC, 0, mk_ubo(st, u, ubo[st][u])), ubo_cur[st][u] = 0;
        if (env.profile) {
            env.profile->value[SM_READSET_CLOSEST] += reads.merges;
            env.profile->value[SM_WRITESET_CLOSEST] += writes.merges;
        }
        s.range_merges += reads.merges + writes.merges;
        reads.merges = writes.merges = 0;
        open = -1, open_has_work = 0, open_dynamic_tex = 0, barrier_pending = 0, pending_empty = 0;
        open_global_read = open_mem_write = open_virtual_target = false;
        indirect_barrier = barrier_mem_write = writes_hits_tex = false;
        next_reason = why;
    }

    // The open pass, begun for the current targets when there is none
    Pass &begin() {
        if (open >= 0) return s.passes[(size_t)open];
        Pass &p = s.passes.emplace_back();
        p.gs_scan_unneeded = 1;
        p.ncolor = cur.ncolor;
        memcpy(p.has_color, cur.has_color, cur.ncolor);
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
        p.split_op = next_op, p.split_met = next_met, p.split_addr = next_addr, p.split_size = next_size;
        next_op = 0, next_met = 0, next_addr = next_size = 0;
        open = (int)s.passes.size() - 1;
        open_begin = s.items.size();
        item(IT_BEGIN, (uint32_t)open, nullptr);
        reads.clear(), writes.clear();
        read_mask = 0;
        for (uint32_t i = 0; i < cur.ncolor; i++)
            if (cur.has_color[i]) writes.add(cur.color[i].lo, cur.color[i].hi);
        if (cur.has_depth) writes.add(cur.depth.lo, cur.depth.hi);
        if (env.virt) {
            open_virtual_target = cur.has_depth && env.virt->has(cur.depth.img.addr);
            for (uint32_t i = 0; i < cur.ncolor && !open_virtual_target; i++)
                open_virtual_target = cur.has_color[i] && env.virt->has(cur.color[i].img.addr);
        }
        if (env.profile) {
            env.profile->value[SM_WRITESET_ADDS] += cur.has_depth;
            for (uint32_t i = 0; i < cur.ncolor; i++)
                env.profile->value[SM_WRITESET_ADDS] += cur.has_color[i];
        }
        if (!cleared.empty()) {
            if (open_virtual_target) cleared.clear(), sync_cleared_bounds(false);
            else take_clears(p);
        }
        return p;
    }

    // Rule 9: the waiting clears of the new pass q's attachments become its load actions; a waiting clear whose bytes
    // q attaches otherwise stays where it is
    void take_clears(Pass &q) {
        const size_t before = cleared.size();
        for (size_t k = 0; k < cleared.size();) {
            const Cleared &c = cleared[k];
            int slot = -1, other = 0;
            for (uint32_t i = 0; i < q.ncolor; i++)
                if (q.has_color[i] && c.a.lo < q.color[i].hi && q.color[i].lo < c.a.hi) {
                    if (c.slot < CG_MAX_COLOR && same_attach(q.color[i], c.a) && q.color[i].w == q.w && q.color[i].h == q.h && slot < 0)
                        slot = (int)i;
                    else
                        other = 1;
                }
            if (q.has_depth && c.a.lo < q.depth.hi && q.depth.lo < c.a.hi) {
                if (c.slot == CG_MAX_COLOR && same_attach(q.depth, c.a) && q.depth.w == q.w && q.depth.h == q.h && slot < 0)
                    slot = CG_MAX_COLOR;
                else
                    other = 1;
            }
            if (slot < 0 && !other) {
                k++;
                continue;
            }
            if (slot >= 0 && !other) {
                Pass &p = s.passes[c.pass];
                if (slot < CG_MAX_COLOR) {
                    q.load[slot] = LOAD_CLEAR, q.clear[slot] = p.clear[c.slot], p.has_color[c.slot] = 0;
                } else {
                    q.load_depth = q.load_stencil = LOAD_CLEAR, p.has_depth = 0;
                    q.clear_depth = p.clear_depth, q.clear_stencil = p.clear_stencil;
                }
                s.store_bytes -= attach_bytes(c.a);   // (p's store of it; q's load of it is not counted at its close)
                s.clears_folded++;
                int left = p.has_depth;
                for (uint32_t i = 0; i < p.ncolor; i++) left |= p.has_color[i];
                if (!left) p.elided = 1, s.passes_elided++;
            }
            cleared.erase(cleared.begin() + (ptrdiff_t)k);
        }
        if (before != cleared.size()) sync_cleared_bounds();
    }
    // Rule 9: bytes [a, b) read or written: a waiting clear over them must happen where it is
    void touch_cleared(uint64_t a, uint64_t b) {
        if (a >= cleared_hi || b <= cleared_lo) return;
        const size_t before = cleared.size();
        for (size_t k = 0; k < cleared.size();)
            if (a < cleared[k].a.hi && cleared[k].a.lo < b) cleared.erase(cleared.begin() + (ptrdiff_t)k);
            else k++;
        if (before != cleared.size()) sync_cleared_bounds();
    }

    // Work that is not a draw: before the open pass when its bytes do not meet the pass's (rule 2), else the pass
    // ends before it. reads_r / writes_r: its ranges.
    void transfer(const CgRecHdr *h, const CgRange *rd, int nrd, const CgRange *wr, int nwr) {
        s.transfers++;
        if (nwr) ++uniform_epoch;
        if (nwr && uniform_gap_end) {
            uniform_gap_end = 0;
            if (env.profile) env.profile->value[SM_UNIFORM_GAP_INVALIDATED]++;
        }
        for (int i = 0; i < nwr; i++) st.gpu_written.add(wr[i].addr, wr[i].addr + wr[i].size);
        // (rule 9: a waiting clear over its bytes happens where it is; again after the open pass closes here, as a pass
        // that only clears gives its clears to later passes when it closes)
        bool virtual_transfer = false;
        if (env.virt && !env.virt->pools.empty()) {
            auto hits_virtual = [&](const CgRange &r) {
                if (!r.size || r.addr >= env.virt->hi || r.addr + r.size <= env.virt->lo) return false;
                for (const VirtMap::Pool &vp : env.virt->pools)
                    if (r.addr < vp.addr + vp.size && vp.addr < r.addr + r.size) return true;
                return false;
            };
            for (int i = 0; i < nrd && !virtual_transfer; i++) virtual_transfer = hits_virtual(rd[i]);
            for (int i = 0; i < nwr && !virtual_transfer; i++) virtual_transfer = hits_virtual(wr[i]);
        }
        auto touch = [&] {
            if (cleared.empty()) return;
            if (virtual_transfer) {
                cleared.clear();
                sync_cleared_bounds(false);
                return;
            }
            for (int i = 0; i < nrd; i++) touch_cleared(rd[i].addr, rd[i].addr + rd[i].size);
            for (int i = 0; i < nwr; i++) touch_cleared(wr[i].addr, wr[i].addr + wr[i].size);
        };
        if (env.profile) env.profile->value[SM_GPU_WRITESET_ADDS] += nwr;
        touch();
        if (open >= 0 && barrier_pending && (open_dynamic_tex || open_mem_write || open_global_read)) {
            close(SPLIT_BARRIER);
            touch();
            s.splits_barrier++;
        }
        if (open < 0) {
            item(IT_REC, 0, h);
            return;
        }
        // Split targets or virtual transfers may alias physical backing ranges not matched by virtual intervals.
        const bool virtual_conflict = (open_virtual_target || virtual_transfer) && (nrd || nwr);
        int conflict = virtual_conflict ? (nwr ? 2 : 3) : env.no_hoist;
        if (virtual_conflict) {
            const CgRange &range = nwr ? wr[0] : rd[0];
            next_addr = range.addr, next_size = range.size;
        }
        for (int i = 0; i < nwr && !conflict; i++) {
            if (read_before_write(wr[i])) conflict = 1;
            else if (writes.overlaps(wr[i].addr, wr[i].addr + wr[i].size)) conflict = 2;
            if (conflict) next_addr = wr[i].addr, next_size = wr[i].size;
        }
        for (int i = 0; i < nrd && !conflict; i++)
            if (writes.overlaps(rd[i].addr, rd[i].addr + rd[i].size))
                conflict = 3, next_addr = rd[i].addr, next_size = rd[i].size;
        int src_versioned = 0, dst_versioned = 0;   // its bytes have versions: the real ones are not the latest
        for (int i = 0; i < nrd; i++) src_versioned |= alias_meeting(rd[i].addr, rd[i].addr + rd[i].size) != -1;
        for (int i = 0; i < nwr; i++) dst_versioned |= alias_meeting(wr[i].addr, wr[i].addr + wr[i].size) != -1;
        if (!conflict && !src_versioned && !dst_versioned) {   // hoisted: in front of the pass's IT_BEGIN
            hoist(h);
            s.hoisted++;
            return;
        }
        if ((conflict == 0 || conflict == 1) && !src_versioned && version(h, rd, nrd, wr, nwr)) return;
        if (!conflict) conflict = 1, next_addr = nwr ? wr[0].addr : rd[0].addr, next_size = nwr ? wr[0].size : rd[0].size;
        if (env.no_hoist) s.splits_other++;
        else s.splits_dep++;
        uint8_t met = (uint8_t)conflict;
        uint64_t a = next_addr, z = next_size;
        close(env.no_hoist ? SPLIT_OTHER : SPLIT_DEP);
        touch();
        next_op = h->op, next_met = met, next_addr = a, next_size = z;
        item(IT_REC, 0, h);
    }

    // The write as a version of its extent (see Versions above); 0: it cannot be one
    int version(const CgRecHdr *h, const CgRange *rd, int nrd, const CgRange *wr, int nwr) {
        if (!versions_on() || nwr != 1 || !wr[0].size) return 0;
        size_t dst_off;
        switch (h->op) {
        case CG_REC_UPDATE: dst_off = offsetof(CgRecUpdate, dst); break;
        case CG_REC_COPY_BUF: dst_off = offsetof(CgRecCopyBuf, dst); break;
        case CG_REC_FILL_BUF: dst_off = offsetof(CgRecFillBuf, dst); break;
        default: return 0;
        }
        uint64_t a = wr[0].addr, b = a + wr[0].size;
        if (writes.overlaps(a, b)) return 0;
        for (int i = 0; i < nrd; i++)
            if (writes.overlaps(rd[i].addr, rd[i].addr + rd[i].size)) return 0;
        int k = alias_meeting(a, b);
        if (k >= 0 && (a < alias[k].lo || b > alias[k].hi) && grow(a, b)) k = alias_meeting(a, b);   // across its edge
        if (k == -2 || (k >= 0 && (a < alias[k].lo || b > alias[k].hi))) return 0;
        uint64_t lo = a, hi = b;
        if (k >= 0) {
            lo = alias[k].lo, hi = alias[k].hi;
        } else {
            if (nalias == MAX_ALIAS) return 0;
            auto take = [&](CgRange r) {   // the smallest bound range that holds the write
                if (r.size && r.size <= VERSION_MAX && r.addr <= a && b <= r.addr + r.size &&
                    (hi - lo == b - a || r.size < hi - lo) && !writes.overlaps(r.addr, r.addr + r.size) &&
                    alias_meeting(r.addr, r.addr + r.size) == -1)
                    lo = r.addr, hi = r.addr + r.size;
            };
            // (vertex bindings are not taken: a draw's vertex reads are bounded by its indices when they are known,
            // and the extent grows when they are not)
            for (int sg = 0; sg < CG_STAGES; sg++)
                for (int u = 0; u < CG_MAX_UBO; u++) take(ubo[sg][u]);
        }
        uint64_t size = hi - lo, at = ((scr + 255) & ~255ull) + (lo & 255);   // the extent's alignment mod 256 kept
        if (at + size > env.scratch_hi) return s.version_full++, 0;
        if (!s.scratch_used && env.prepare_scratch) {
            if (!scratch_failed) {
                uniform_cpu_range = {};   // scratch registration can change pool ordering
                scratch_failed = !env.prepare_scratch(env.scratch_user);
            }
            if (scratch_failed) return s.version_full++, 0;
        }
        const CgRecHdr *w = mk_patched(h, dst_off, at + (a - lo));
        if (!w) return 0;
        scr = at + size;
        s.scratch_used = scr - env.scratch_lo;
        if (a > lo || b < hi) {   // the rest of the extent: its latest bytes
            hoist(mk_copy(k >= 0 ? alias[k].s : lo, at, size));
            s.version_bytes += size;
        }
        hoist(w);
        // what the version will hold, when known: the write's bytes over the extent's known ones
        const uint8_t *data = nullptr;
        if (h->op == CG_REC_UPDATE) data = (const uint8_t *)((const CgRecUpdate *)(h + 1) + 1);
        else if (h->op == CG_REC_COPY_BUF) data = trusted_cpu(rd[0].addr, rd[0].size);
        const uint8_t *old = k >= 0 ? alias[k].shadow : nullptr;
        uint8_t *sh = nullptr;
        if (size <= SHADOW_MAX && (data || h->op == CG_REC_FILL_BUF) && (old || (a == lo && b == hi)) && (sh = raw_alloc(size))) {
            if (old) memcpy(sh, old, size);
            if (data) memcpy(sh + (a - lo), data, b - a);
            else
                for (uint64_t i = 0; i + 4 <= b - a; i += 4) memcpy(sh + (a - lo) + i, &((const CgRecFillBuf *)(h + 1))->value, 4);
        }
        if (k >= 0) alias[k].s = at, alias[k].shadow = sh;
        else alias[nalias++] = Alias{lo, hi, at, sh};
        ++uniform_epoch;
        s.versions++;
        return 1;
    }

    // A read [a, b) that crosses the edge of extent k only: the extent grows to hold it (a new version: the real bytes
    // around, the last version's over them), when that is allowed; 1 grown
    int grow(uint64_t a, uint64_t b) {
        int k = alias_meeting(a, b);
        if (k < 0 || !versions_on()) return 0;
        uint64_t lo = a < alias[k].lo ? a : alias[k].lo, hi = b > alias[k].hi ? b : alias[k].hi, size = hi - lo;
        if (size > VERSION_MAX || writes.overlaps(lo, hi)) return 0;
        for (int i = 0; i < nalias; i++)
            if (i != k && lo < alias[i].hi && alias[i].lo < hi) return 0;
        uint64_t at = ((scr + 255) & ~255ull) + (lo & 255);
        if (at + size > env.scratch_hi) return s.version_full++, 0;
        scr = at + size;
        s.scratch_used = scr - env.scratch_lo;
        hoist(mk_copy(lo, at, size));
        hoist(mk_copy(alias[k].s, at + (alias[k].lo - lo), alias[k].hi - alias[k].lo));
        s.version_bytes += size + (alias[k].hi - alias[k].lo);
        alias[k] = Alias{lo, hi, at, nullptr};
        ++uniform_epoch;
        s.version_grows++;
        return 1;
    }

    // A 32-bit word of uniform slot bank - 3 of stage sg as the draw will read it (rule 6): a version's bytes when the
    // builder knows them, else CPU bytes the GPU did not write; 0: not known
    int uniform_word(int sg, uint32_t bank, uint64_t off, uint32_t *v) {
        if (bank < 3 || bank - 3 >= CG_MAX_UBO) return 0;
        const CgRange &u = ubo[sg][bank - 3];
        if (off > u.size || u.size - off < 4) return 0;
        uint64_t a = u.addr + off;
        auto &base = uniform_bases[sg][bank - 3];
        auto read_cpu = [&](const uint8_t *p) {
            memcpy(v, p, 4);
            if (env.profile) env.profile->value[SM_HANDLE_WORDS]++;
            if (env.handle_words) ++*env.handle_words;
            return 1;
        };
        if (base.epoch == uniform_epoch && base.addr == u.addr && base.size == u.size && base.ptr)
            return read_cpu(base.ptr + off);
        int k = nalias ? alias_meeting(a, a + 4) : -1;
        if (k >= 0) {
            if (a < alias[k].lo || a + 4 > alias[k].hi || !alias[k].shadow) return 0;
            memcpy(v, alias[k].shadow + (a - alias[k].lo), 4);
            if (env.profile) env.profile->value[SM_HANDLE_WORDS]++;
            return 1;
        }
        if (k == -2) return 0;
        // (CPU bytes no transfer wrote; unlike trusted_cpu, compute is not taken to have written them: the game writes
        // its handles into uniform data on the CPU, as nxnative's ubo_handle reads them)
        if (!env.cpu_bytes) return 0;
        SubmitSample *profile = env.profile;
        const uint64_t end = a + 4;
        if (uniform_gap_cache_enabled && uniform_gap_end && a >= uniform_gap_begin && end <= uniform_gap_end && end > a) {
            if (profile) profile->value[SM_UNIFORM_GAP_HIT]++;
        } else {
            if (profile) profile->value[SM_UNIFORM_OVERLAP_SEARCH]++;
            const bool clean = uniform_gap_cache_enabled
                ? st.gpu_written.clean_gap(a, end, uniform_gap_begin, uniform_gap_end)
                : !st.gpu_written.overlaps(a, end);
            if (!clean) return 0;
        }
        const uint8_t *p;
        if (env.cpu_handle_range) {
            const uint64_t offset = a - uniform_cpu_range.addr;
            if (offset >= uniform_cpu_range.size || 4 > uniform_cpu_range.size - offset) {
                if (!env.cpu_handle_range(env.cpu_user, a, 4, uniform_cpu_range)) return 0;
            } else if (profile) {
                profile->value[SM_HANDLE_LOCAL]++;
            }
            p = reinterpret_cast<const uint8_t *>(a);
        } else {
            if (profile) profile->handle_search = true;
            p = env.cpu_bytes(env.cpu_user, a, 4);
            if (profile) profile->handle_search = false;
        }
        if (!p) return 0;
        if (env.cpu_handle_range) {
            const uint64_t offset = u.addr - uniform_cpu_range.addr;
            const uint64_t end = u.addr + u.size;
            if (offset < uniform_cpu_range.size && u.size <= uniform_cpu_range.size - offset &&
                end > u.addr && (!nalias || alias_meeting(u.addr, end) == -1)) {
                const bool in_gap = uniform_gap_cache_enabled && uniform_gap_end &&
                                    u.addr >= uniform_gap_begin && end <= uniform_gap_end;
                if (!in_gap && profile) profile->value[SM_UNIFORM_OVERLAP_SEARCH]++;
                if (in_gap || !st.gpu_written.overlaps(u.addr, end))
                    base = {u.addr, u.size, uniform_epoch, reinterpret_cast<const uint8_t *>(u.addr)};
            }
        }
        return read_cpu(p);
    }
    // The textures stage sg reads through its handle refs, added as reads; 0: some handle is not known
    template <class Add> int read_handles(int sg, const StageSummary &ss, Add add, bool resolve_textures = true) {
        if (ss.tex_unknown) return 0;
        for (int i = 0; i < ss.nrefs; i++) {
            const HandleRef &r = ss.refs[i];
            for (uint32_t e = 0; e < r.count; e++) {
                uint32_t w0 = 0, w1 = 0;
                if (!uniform_word(sg, r.bank, r.offset + ((uint64_t)e << r.size_shift), &w0)) return 0;
                if (r.two && !uniform_word(sg, r.bank2, r.offset2, &w1)) return 0;
                if (!resolve_textures) continue;
                uint64_t hd = (uint64_t)w0 << r.shift | (r.two ? (uint64_t)w1 << r.shift2 : 0);
                const TexEntry *t = env.bt ? env.bt->texture(handle_tex(hd)) : nullptr;
                if (t && !add(t->img.addr, t->img.size)) return 1;
            }
        }
        return 1;
    }

    template<bool ClearsOnly = false, bool BarrierOnly = false, class Add>
    void draw_buffer_reads(const CgRecHdr *h, const ProgramSummary *ps, uint32_t inputs,
                           uint32_t &vertex_streams, Add add) {
        auto index_indirect = [&](uint64_t ibuf, int type) {
            // firstIndex and indexCount are both 32-bit GPU arguments.
            const uint64_t element = type == 2 ? 4 : type == 1 ? 2 : 1;
            add(ibuf, std::min(uint64_t{2} * UINT32_MAX * element, UINT64_MAX - ibuf), RD_INDIRECT_INDEX);
        };
        const auto &layout = vertex_layout(inputs);
        uint32_t streams = layout.streams & vbuf_nonzero_mask;
        if constexpr (ClearsOnly) {
            vertex_streams |= streams;
            for (uint32_t mask = streams; mask; mask &= mask - 1) {
                const auto &v = vbuf[std::countr_zero(mask)];
                if (v.addr >= cleared_hi || range_end(v.addr, v.size) <= cleared_lo)
                    streams &= ~(1u << std::countr_zero(mask));
            }
        }
        uint32_t narrow = streams;
        if constexpr (BarrierOnly) {
            vertex_streams |= streams;
            narrow = 0;
            if (ps && !open_virtual_target) {
                for (uint32_t mask = streams; mask; mask &= mask - 1) {
                    const int i = std::countr_zero(mask);
                    const uint32_t bit = 1u << i;
                    const auto &v = vbuf[i];
                    if (!draw_overlap(writes, v.addr, range_end(v.addr, v.size)))
                        streams &= ~bit;
                    else if (st.vstride[i] && !st.vdivisor[i])
                        narrow |= bit;
                }
            }
        }
        // the vertices used: [first, first + count) of a draw; of an indexed draw, its indices' range when the builder
        // knows the index bytes (a version's, or CPU bytes the GPU did not write)
        int64_t v0 = 0, v1 = -1;
        if ((!ClearsOnly || streams) && h->op == CG_REC_DRAW) {
            const CgRecDraw *d = (const CgRecDraw *)(h + 1);
            if (d->count > 0 && d->first >= 0) v0 = d->first, v1 = (int64_t)d->first + d->count;
        } else if (((!ClearsOnly && !BarrierOnly) || narrow) && h->op == CG_REC_DRAW_IDX) {
            const CgRecDrawIdx *d = (const CgRecDrawIdx *)(h + 1);
            uint32_t isz = d->index_type == 2 ? 4 : d->index_type == 1 ? 2 : 1;
            uint64_t ib = d->ibuf, n = (uint64_t)(d->count > 0 ? d->count : 0) * isz;
            const uint8_t *ix = nullptr;
            int k = n ? alias_meeting(ib, ib + n) : -1;
            if (k >= 0 && ib >= alias[k].lo && ib + n <= alias[k].hi && alias[k].shadow) ix = alias[k].shadow + (ib - alias[k].lo);
            else if (k == -1 && n) ix = trusted_cpu(ib, n);
            if (ix) {
                uint32_t mn = UINT32_MAX, mx = 0, all = isz == 4 ? UINT32_MAX : isz == 2 ? 0xffff : 0xff;
                for (int32_t i = 0; i < d->count; i++) {
                    const uint8_t *element = ix + (uint64_t)i * isz;
                    uint32_t x;
                    if (isz == 4) {
                        memcpy(&x, element, sizeof x);
                    } else if (isz == 2) {
                        uint16_t value;
                        memcpy(&value, element, sizeof value);
                        x = value;
                    } else {
                        x = *element;
                    }
                    if (st.restart && x == (st.restart_index & all)) continue;
                    mn = x < mn ? x : mn, mx = x > mx ? x : mx;
                }
                if (mn <= mx && (int64_t)mn + d->base_vertex >= 0)
                    v0 = (int64_t)mn + d->base_vertex, v1 = (int64_t)mx + d->base_vertex + 1, s.index_bounds++;
            }
        }
        for (uint32_t mask = streams; mask; mask &= mask - 1) {
            const int i = std::countr_zero(mask);
            uint64_t lo = vbuf[i].addr, hi = range_end(lo, vbuf[i].size);
            uint32_t stride = st.vstride[i];
            if (v1 > v0 && stride && !st.vdivisor[i]) {
                auto vertex_addr = [lo, stride](uint64_t vertex) {
                    uint64_t offset;
                    return __builtin_mul_overflow(vertex, stride, &offset) ? UINT64_MAX : range_end(lo, offset);
                };
                const uint64_t a = vertex_addr(v0);
                if (a < hi) {
                    lo = a;
                    hi = std::min(hi, range_end(vertex_addr(v1 - 1), layout.end[i]));
                }
            }
            add(lo, hi - lo, RD_VB, i);
        }
        if (h->op == CG_REC_DRAW_IDX) {
            const CgRecDrawIdx *d = (const CgRecDrawIdx *)(h + 1);
            uint32_t isz = d->index_type == 2 ? 4 : d->index_type == 1 ? 2 : 1;
            // (the geometry emulation reads the indices on the CPU: a version cannot stand in for them)
            int has_gs = ps && ps->st[CG_STAGE_GS].present && ps->emulated;
            add(d->ibuf, (uint64_t)(d->count > 0 ? d->count : 0) * isz, has_gs ? RD_OTHER : RD_IBUF);
        } else if (h->op == CG_REC_DRAW_IDX_IND) {
            const CgRecDrawIdxInd *d = (const CgRecDrawIdxInd *)(h + 1);
            index_indirect(d->ibuf, d->index_type);
            add(d->ind, 20);   // a later write must not be hoisted before this read
        } else if (h->op == CG_REC_DRAW_INDIRECT) {
            const auto &d = *(const CgRecDrawIndirect *)(h + 1);
            if (d.index_type >= 0) index_indirect(d.ibuf, d.index_type);
            add(d.ind, indirect_span(d.draws, d.stride, d.index_type >= 0 ? 20 : 16));
            if (d.count) add(d.count, 4);
        } else if (h->op == CG_REC_DRAW_MESH) {
            const CgRecDrawMesh *d = (const CgRecDrawMesh *)(h + 1);
            if (d->kind == CG_MESH_INDIRECT || d->kind == CG_MESH_INDIRECT_3D) {
                add(d->ind, indirect_span(d->draws, d->stride, d->kind == CG_MESH_INDIRECT ? 8 : 12));
                if (d->count) add(d->count, 4);
            }
        }
    }

    // What a draw reads, by the program's summary, into draw_list, *n of them. Pending programs can read every bound range.
    void draw_reads(int *n, const CgRecHdr *h, int *unknown, const ProgramSummary *ps, uint32_t inputs,
                    bool need_tex_reads, uint32_t &vertex_streams) {
        auto add = [&](uint64_t a, uint64_t sz, uint8_t kind = RD_OTHER, int x = 0, int y = 0) {
            if (sz) {
                if (*n == draw_list.cap) draw_list.enlarge();
                draw_list.rd[(*n)++] = Read{CgRange{a, sz}, kind, (uint8_t)x, (uint8_t)y};
                if (kind == RD_VB) vertex_streams |= 1u << x;
            }
        };
        draw_buffer_reads(h, ps, inputs, vertex_streams, add);
        // ps is passed only once ready: its mask stands even when zero; without it every graphics stage counts
        for (uint32_t stage_mask = ps ? ps->gfx_stage_mask : all_gfx_stages; stage_mask; stage_mask &= stage_mask - 1) {
            const int st = std::countr_zero(stage_mask);
            const StageSummary *ss = ps ? &ps->st[st] : nullptr;
            const uint32_t um = ss ? ss->ubo_mask : 0x3ffff;
            const uint32_t tm = !need_tex_reads ? 0 : ss ? ss->tex_mask : UINT32_MAX;
            auto texture_read = [&](int t) {
                if (!tex[st][t]) return;
                const TexEntry *e = env.bt ? env.bt->texture(handle_tex(tex[st][t])) : nullptr;
                if (e) {
                    add(e->img.addr, e->img.size);
                    if (env.virt) *unknown = 1;
                }
            };
            for (uint32_t mask = um & ((1u << CG_MAX_UBO) - 1); mask; mask &= mask - 1) {
                const int u = std::countr_zero(mask);
                add(ubo[st][u].addr, ubo[st][u].size, RD_UBO, st, u);
            }
            for (uint32_t mask = tm; mask; mask &= mask - 1) texture_read(std::countr_zero(mask));
            if (!need_tex_reads) continue;
            if (!ss || ss->tex_unknown) *unknown = 1;
            else if (ss->tex_dynamic) {
                int had = *n;
                if (env.no_handles || !read_handles(st, *ss, [&](uint64_t a, uint64_t sz) {
                        add(a, sz);
                        if (env.virt) *unknown = 1;
                        return true;
                    }))
                    *unknown = 1, *n = had;   // (the reads it did name are dropped with the rest: unknown is all)
            }
        }
    }

    void draw_cleared_reads(const CgRecHdr *h, const ProgramSummary *ps, uint32_t inputs,
                            int &unknown, uint32_t &vertex_streams) {
        auto touch = [&](uint64_t addr, uint64_t size) {
            if (size) touch_cleared(addr, addr + size);
        };
        draw_buffer_reads<true>(h, ps, inputs, vertex_streams,
                                [&](uint64_t addr, uint64_t size, auto...) { touch(addr, size); });
        for (uint32_t stage_mask = ps ? ps->gfx_stage_mask : all_gfx_stages;
             stage_mask && !cleared.empty() && !unknown; stage_mask &= stage_mask - 1) {
            const int st = std::countr_zero(stage_mask);
            const StageSummary *ss = ps ? &ps->st[st] : nullptr;
            constexpr uint32_t all_ubos = (1u << CG_MAX_UBO) - 1;
            for (uint32_t mask = ss ? ss->ubo_mask & all_ubos : all_ubos; mask && !cleared.empty(); mask &= mask - 1) {
                const auto &u = ubo[st][std::countr_zero(mask)];
                touch(u.addr, u.size);
            }
            if (!cleared_hits_tex) continue;
            if (!ss || ss->tex_unknown) {
                unknown = 1;
                break;
            }
            auto texture = [&](uint64_t addr, uint64_t size) {
                if (env.virt) unknown = 1;
                touch(addr, size);
                return !cleared.empty() && !unknown;
            };
            for (uint32_t mask = ss->tex_mask; mask && !cleared.empty() && !unknown; mask &= mask - 1)
                if (const uint64_t handle = tex[st][std::countr_zero(mask)])
                    if (const TexEntry *t = env.bt ? env.bt->texture(handle_tex(handle)) : nullptr)
                        texture(t->img.addr, t->img.size);
            if (ss->tex_dynamic && !cleared.empty() && !unknown && !read_handles(st, *ss, texture)) unknown = 1;
        }
    }

    bool draw_barrier_reads(const CgRecHdr *h, const ProgramSummary *ps, uint32_t inputs,
                            int &unknown, uint32_t &vertex_streams) {
        bool meet = !ps;
        auto overlaps = [&](uint64_t addr, uint64_t size) {
            return size && draw_overlap(writes, addr, addr + size);
        };
        draw_buffer_reads<false, true>(h, ps, inputs, vertex_streams, [&](uint64_t addr, uint64_t size,
                                                                        uint8_t = RD_OTHER, int = 0) {
            if (!meet) meet = size && (open_virtual_target || overlaps(addr, size));
        });
        if (!ps) unknown = 1;
        if (meet) return true;

        constexpr uint32_t all_ubos = (1u << CG_MAX_UBO) - 1;
        for (uint32_t stage_mask = ps->gfx_stage_mask; stage_mask; stage_mask &= stage_mask - 1) {   // (ps ready here)
            const int st = std::countr_zero(stage_mask);
            const StageSummary &ss = ps->st[st];
            if (ss.tex_unknown) {
                unknown = 1;
                return true;
            }
            for (uint32_t mask = ss.ubo_mask & all_ubos; mask; mask &= mask - 1) {
                const auto &u = ubo[st][std::countr_zero(mask)];
                if (u.size && (open_virtual_target || overlaps(u.addr, u.size))) return true;
            }
            auto texture = [&](uint64_t addr, uint64_t size) {
                if (env.virt) unknown = 1;
                meet = unknown || overlaps(addr, size);
                return !meet;
            };
            if (writes_hits_tex || env.virt) {
                for (uint32_t mask = ss.tex_mask; mask; mask &= mask - 1)
                    if (const uint64_t handle = tex[st][std::countr_zero(mask)])
                        if (const TexEntry *t = env.bt ? env.bt->texture(handle_tex(handle)) : nullptr)
                            if (!texture(t->img.addr, t->img.size)) return true;
            }
            // A texture range can be rejected before lookup, but an unreadable handle still orders the draw.
            if (ss.tex_dynamic && !read_handles(st, ss, texture, writes_hits_tex || env.virt)) unknown = 1;
            if (unknown || meet) return true;
        }
        return false;
    }

    void draw(const CgRecHdr *h) {
        s.draws++;
        s.query_draws.back()++;
        if (pending_empty) {   // the empty binding stands: the pass before it is over
            close(SPLIT_TARGETS);
        }
        int nrd = 0, unknown = 0;
        const ProgramSummary *ps = program < env.nprogs ? env.progs[program] : nullptr;
        const bool ps_ready = ps && __atomic_load_n(&ps->ready, __ATOMIC_ACQUIRE);
        const bool program_non_emulated = ps_ready && !ps->emulated;
        // With no handles, even the first draw must tell a later barrier about unknown textures.
        const bool need_tex_reads = !cleared.empty() || (open >= 0 && barrier_pending) || nalias != 0 ||
                                    (collect_draw_reads && transfer_hits_tex) || !env.skip_feedback_count ||
                                    env.no_handles;
        const bool cleared_only = !collect_draw_reads && !(open >= 0 && barrier_pending) && !nalias &&
                                  !cleared.empty() && env.skip_feedback_count && !env.no_handles;
        const bool barrier_only = !collect_draw_reads && open >= 0 && barrier_pending && !nalias &&
                                  cleared.empty() && env.skip_feedback_count && !env.no_handles;
        const bool need_any_reads = (need_tex_reads || collect_draw_reads) && !cleared_only && !barrier_only;
        const uint32_t inputs = h->op == CG_REC_DRAW_MESH ? 0 : ps_ready ? ps->st[CG_STAGE_VS].inputs : UINT32_MAX;
        uint32_t vertex_streams = 0;
        bool barrier_hit = false;
        if (barrier_only) {
            barrier_hit = draw_barrier_reads(h, ps_ready ? ps : nullptr, inputs, unknown, vertex_streams);
        } else if (cleared_only) {
            draw_cleared_reads(h, ps_ready ? ps : nullptr, inputs, unknown, vertex_streams);
        } else if (need_any_reads) {
            draw_reads(&nrd, h, &unknown, ps_ready ? ps : nullptr, inputs, need_tex_reads, vertex_streams);
        } else if (ps_ready) {
            vertex_streams = vertex_layout(inputs).streams & vbuf_nonzero_mask;
        }
        const Read *const rd = draw_list.rd;   // (after draw_reads: it can move them)
        uint64_t *const to = draw_list.to;
        // The direct scans can stop before they have checked every handle.
        if (need_tex_reads && !cleared_only && !(barrier_only && barrier_hit && !unknown) && ps_ready) {
            if (ps->any_tex_dynamic) unknown ? s.handle_unknown++ : s.handle_draws++;
        }
        if (!cleared.empty()) {   // (rule 9: what the draw reads, or anything when it reads unknown textures)
            if (unknown) {
                cleared.clear();
                sync_cleared_bounds();
            }
            for (int i = 0; i < nrd && !cleared.empty(); i++) touch_cleared(rd[i].r.addr, rd[i].r.addr + rd[i].r.size);
        }
        bool indirect = h->op == CG_REC_DRAW_INDIRECT || h->op == CG_REC_DRAW_IDX_IND;
        if (h->op == CG_REC_DRAW_MESH) {
            const int kind = ((const CgRecDrawMesh *)(h + 1))->kind;
            indirect = kind == CG_MESH_INDIRECT || kind == CG_MESH_INDIRECT_3D;
        }
        // A pointer read can alias depth written earlier. Keep depth-producing passes conservative.
        const bool global_read = ps_ready && ps->vertex_global_readonly && cur.ncolor && st.ds_known &&
                                 !(st.ds[0] && st.ds[1]);
        auto may_write = [&] {
            if (!ps_ready || ps->failed) return true;
            if (!ps->gfx_mem_write || !global_read) return ps->gfx_mem_write != 0;   // (the summary's union of stages)
            for (int sg = 0; sg < CG_STAGES; sg++)
                if (sg != CG_STAGE_CS && !(sg == CG_STAGE_VS && global_read) && ps->st[sg].present && ps->st[sg].mem_write)
                    return true;
            return false;
        };
        if (open >= 0 && (barrier_pending || (indirect && indirect_barrier))) {   // rule 6: after a barrier, a draw that may sample what the pass drew
            const Pass &pass = s.passes[open];
            const bool order_global = open_global_read && (may_write() || pass.wrote_depth || pass.load_depth == LOAD_CLEAR);
            int meet = (barrier_pending && (barrier_mem_write || order_global || (open_virtual_target && nrd > 0))) ||
                       barrier_hit || unknown || (indirect && indirect_barrier);
            for (int i = 0; i < nrd && !meet; i++) meet = draw_overlap(writes, rd[i].r.addr, rd[i].r.addr + rd[i].r.size);
            if (meet) {
                close(SPLIT_BARRIER);
                s.splits_barrier++;
            }
        }
        // versions: every read of a versioned extent takes its latest version, or the pass ends (its versions go back)
        int redirected = 0;
        const bool check_versions = nalias != 0;
        for (int i = 0; check_versions && i < nrd; i++) {
            to[i] = 0;
            int t = target(rd[i].r.addr, rd[i].r.size, &to[i]);
            if (t < 0 && rd[i].kind != RD_OTHER && rd[i].kind != RD_INDIRECT_INDEX && grow(rd[i].r.addr, rd[i].r.addr + rd[i].r.size))
                t = target(rd[i].r.addr, rd[i].r.size, &to[i]);
            // a vertex binding is bound at its start: mapped below scratch, the extent takes the bytes before the read
            if (t > 0 && rd[i].kind == RD_VB && to[i] - env.scratch_lo < rd[i].r.addr - vbuf[rd[i].a].addr) {
                t = grow(vbuf[rd[i].a].addr, rd[i].r.addr + rd[i].r.size) ? target(rd[i].r.addr, rd[i].r.size, &to[i]) : -1;
                if (t > 0 && to[i] - env.scratch_lo < rd[i].r.addr - vbuf[rd[i].a].addr) t = -1;
            }
            if (t < 0 || (t > 0 && (rd[i].kind == RD_OTHER || rd[i].kind == RD_INDIRECT_INDEX))) {
                close(SPLIT_DEP);
                next_op = h->op, next_met = 1, next_addr = rd[i].r.addr, next_size = rd[i].r.size;
                s.splits_dep++;
                for (int j = 0; j < nrd; j++) to[j] = 0;
                redirected = 0;
                break;
            }
            redirected |= t;
        }
        Pass &p = begin();
        if (!program_non_emulated && (h->op == CG_REC_DRAW || h->op == CG_REC_DRAW_IDX)) p.gs_scan_unneeded = 0;
        if (h->op == CG_REC_DRAW_IDX_IND) p.indirect |= PASS_INDIRECT_INDEXED;
        if (h->op == CG_REC_DRAW_INDIRECT) {
            const auto &d = *(const CgRecDrawIndirect *)(h + 1);
            if (d.draws > 1 || d.count) p.indirect |= PASS_INDIRECT_NORMALIZE;
            else p.indirect |= d.index_type >= 0 ? PASS_INDIRECT_INDEXED : PASS_INDIRECT_ARRAYS;
        }
        if (h->op == CG_REC_DRAW_MESH && indirect) p.indirect |= PASS_INDIRECT_NORMALIZE;
        int fb = 0;
        // The indirect index extent is an ordering bound, not an observed feedback read.
        for (int i = 0; !env.skip_feedback_count && i < nrd && !fb; i++)
            if (rd[i].kind != RD_INDIRECT_INDEX) fb = draw_overlap(writes, rd[i].r.addr, rd[i].r.addr + rd[i].r.size);
        if (fb) s.feedback_draws++;
        uint64_t added = 0;
        if (collect_draw_reads && destination_count) {
            for (unsigned j = 0; j < destination_count; ++j) {
                if (read_mask & (1u << j)) continue;
                const auto &dst = destinations[j];
                for (int i = 0; i < nrd; ++i) {
                    const uint64_t a = check_versions && to[i] ? to[i] : rd[i].r.addr;
                    const uint64_t end = a + rd[i].r.size;
                    if (a < end && a < dst.addr + dst.size && dst.addr < end) {
                        read_mask |= 1u << j;
                        break;
                    }
                }
            }
        } else if (collect_draw_reads)
            for (int i = 0; i < nrd; i++) {
                const uint64_t a = check_versions && to[i] ? to[i] : rd[i].r.addr;
                const uint64_t end = a + rd[i].r.size;
                if (!transfer_writes || draw_overlap(*transfer_writes, a, end)) {
                    reads.add(a, end);
                    ++added;
                }
            }
        if (env.profile) {
            env.profile->value[SM_READSET_ADDS] += added;
            env.profile->value[SM_READSET_SKIPPED] += nrd - added;
            if (!collect_draw_reads) env.profile->value[SM_READSET_ELIGIBLE]++;
        }
        // bind what the draw reads: versions, or the real ranges again where a version was bound before
        const bool scan_bindings = need_any_reads && check_versions;
        if (scan_bindings) vertex_streams = 0;
        for (int i = 0; scan_bindings && i < nrd; i++)
            if (rd[i].kind == RD_VB && !(vertex_streams >> rd[i].a & 1)) {
                int sl = rd[i].a;
                vertex_streams |= 1u << sl;
                uint64_t base = to[i] ? to[i] - (rd[i].r.addr - vbuf[sl].addr) : 0;   // the binding's start, mapped
                if (vb_cur[sl] != base)
                    item(IT_REC, (uint32_t)open, mk_vbuf(sl, base ? CgRange{base, vbuf[sl].size} : vbuf[sl])), vb_cur[sl] = base;
            } else if (rd[i].kind == RD_UBO) {
                int st = rd[i].a, u = rd[i].b;
                if (ubo_cur[st][u] != to[i])
                    item(IT_REC, (uint32_t)open, mk_ubo(st, u, to[i] ? CgRange{to[i], ubo[st][u].size} : ubo[st][u])),
                        ubo_cur[st][u] = to[i];
            } else if (rd[i].kind == RD_IBUF && to[i]) {
                h = mk_patched(h, offsetof(CgRecDrawIdx, ibuf), to[i]);
            }
        if (redirected) s.version_draws++;
        if (!ps_ready) vertex_streams = UINT32_MAX;
        s.items.push_back({IT_REC, (uint32_t)open, h, vertex_streams});
        p.draws++;
        open_has_work = 1;
        mark_writes(p);
        open_global_read |= global_read;
        if (!open_mem_write) open_mem_write = may_write();
        // Even if transfers miss all live textures, they may read from an image written by the shader.
        open_dynamic_tex |= unknown || (!need_tex_reads && (!ps_ready || ps->any_tex_unknown));
    }

    int scissor_covers(uint32_t w, uint32_t h) const {
        return scissor[0] <= 0 && scissor[1] <= 0 && (int64_t)scissor[0] + scissor[2] >= (int64_t)w &&
               (int64_t)scissor[1] + scissor[3] >= (int64_t)h;
    }

    void clear(const CgRecHdr *h) {
        if (pending_empty) {
            close(SPLIT_TARGETS);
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
        if (h->op == CG_REC_CLEAR_COLOR) {
            const uint32_t slot = (uint32_t)((const CgRecClearColor *)(h + 1))->slot;
            if (slot < CG_MAX_COLOR) p.wrote[slot] = 1;
        } else {
            p.wrote_depth = p.wrote_stencil = 1;
        }
        p.clears_in_pass++;
        s.clears_in_pass++;
        open_has_work = 1;
    }

    void targets(const CgRecHdr *h) {
        const CgRecTargets *t = (const CgRecTargets *)(h + 1);
        Targets empty;
        empty.ncolor = 0, empty.has_depth = 0;
        const Targets *decoded = &empty;
        const CgRecTargets *record = t;
        unsigned slot = 0;
        while ((t->ncolor || t->has_depth) && slot < std::size(target_mru)) {
            const auto &entry = target_cache[target_mru[slot]];
            if (entry.record && same_target_record(*t, *entry.record)) {
                decoded = &entry.decoded, record = entry.record;
                break;
            }
            ++slot;
        }
        if (slot == std::size(target_mru)) {
            const bool active = t->has_depth || std::any_of(t->has_color, t->has_color + std::min<uint32_t>(t->ncolor, CG_MAX_COLOR),
                                                             [](uint8_t x) { return x != 0; });
            if (active) {
                auto &entry = target_cache[target_mru[--slot]];
                entry.record = t;
                Targets &decoded_entry = entry.decoded;
                decoded_entry.ncolor = 0, decoded_entry.has_depth = 0;
                for (uint32_t i = 0; i < t->ncolor && i < CG_MAX_COLOR; i++)
                    if ((decoded_entry.has_color[i] = t->has_color[i] != 0)) {
                        make_attach(&t->color[i], &t->color_view[i], &decoded_entry.color[i]);
                        decoded_entry.ncolor = i + 1;
                    }
                if (t->has_depth) decoded_entry.has_depth = 1, make_attach(&t->depth, &t->depth_view, &decoded_entry.depth);
                decoded = &decoded_entry;
            }
        }
        if (decoded != &empty) {
            const uint8_t hit = target_mru[slot];
            while (slot) target_mru[slot] = target_mru[slot - 1], --slot;
            target_mru[0] = hit;
        }
        const Targets &n = *decoded;
        s.target_binds++;
        if (open >= 0 && !env.no_target_merge) {
            if (targets_empty(n)) {   // pending: decided by the next binding or the next work
                pending_empty = 1;
                copy_targets(cur, n);
                return;
            }
            const Pass &p = s.passes[(size_t)open];
            if (same_targets(p, n)) {
                // Merge compatibility allows a view with different unused fields.
                if (pending_empty || cur_target_record != record) copy_targets(cur, n);
                cur_target_record = record;
                pending_empty = 0;
                s.target_merges++;
                return;
            }
        }
        close(SPLIT_TARGETS);
        copy_targets(cur, n);
        cur_target_record = record;
    }

    void barrier(const CgRecHdr *h) {
        // Inside a pass the builder's own tracking orders the draws (a draw reading its pass's attachments is
        // counted, rule 5); outside one the back end orders every item anyway. Kept in the schedule outside passes.
        // A pass with a draw that reads textures through handles from uniform data (NVN 2): which images it read is
        // not known here, so the barrier the game put before sampling what the pass drew ends the pass
        // Rule 6: the barrier is pending; the next draw that may sample what the pass drew ends the pass (draw), and so
        // does the next transfer when a draw of the pass read textures the builder could not name (transfer). Off: it
        // ends the pass at once when a draw of the pass read such textures
        if (open >= 0)
            indirect_barrier |= (((const CgRecBarrier *)(h + 1))->bits & CG_BARRIER_ORDER_INDIRECT_DATA) != 0;
        if (open >= 0 && env.no_handles && (open_dynamic_tex || open_mem_write || open_global_read || open_virtual_target)) {
            close(SPLIT_BARRIER);
            s.splits_barrier++;
        } else if (open >= 0 && !env.no_handles) {
            if (open_mem_write) barrier_mem_write = true;
            if (!barrier_pending) {
                writes_hits_tex = env.skip_feedback_count && writes.n && hits_live_texture(env, [&](uint64_t a, uint64_t b) {
                    return draw_overlap(writes, a, b);
                });
                barrier_pending = 1;
            }
        }
        if (open < 0) item(IT_REC, 0, h);
    }

    void run(const CgRecHdr *h) {
        const void *a = h + 1;
        switch (h->op) {
        case CG_REC_TARGETS: targets(h); return;
        case CG_REC_CLEAR_COLOR: case CG_REC_CLEAR_DS: clear(h); return;
        case CG_REC_DRAW: case CG_REC_DRAW_IDX: case CG_REC_DRAW_IDX_IND: case CG_REC_DRAW_INDIRECT: case CG_REC_DRAW_MESH: draw(h); return;
        case CG_REC_BARRIER: barrier(h); return;
        case CG_REC_UPDATE: case CG_REC_FILL_BUF: case CG_REC_CLEAR_IMAGE: {
            CgRange w;
            transfer_destination(h, w);
            transfer(h, nullptr, 0, &w, 1);
            return;
        }
        case CG_REC_COPY_BUF: {
            const CgRecCopyBuf *c = (const CgRecCopyBuf *)a;
            CgRange r = {c->src, c->size}, w;
            transfer_destination(h, w);
            transfer(h, &r, 1, &w, 1);
            return;
        }
        case CG_REC_COPY_B2I: {
            const CgRecCopyBufImage *c = (const CgRecCopyBufImage *)a;
            CgRange r = buffer_image_range(*c), w;
            transfer_destination(h, w);
            transfer(h, &r, 1, &w, 1);
            return;
        }
        case CG_REC_COPY_I2B: {
            const CgRecCopyBufImage *c = (const CgRecCopyBufImage *)a;
            CgRange r = {c->img.addr, c->img.size}, w;
            transfer_destination(h, w);
            transfer(h, &r, 1, &w, 1);
            return;
        }
        case CG_REC_COPY_I2I: {
            const CgRecCopyImage *c = (const CgRecCopyImage *)a;
            CgRange r = {c->src.addr, c->src.size}, w;
            transfer_destination(h, w);
            transfer(h, &r, 1, &w, 1);
            return;
        }
        case CG_REC_UPSCALE: {   // (outside passes, like a copy: it reads its inputs and writes the output)
            const CgRecUpscale *u = (const CgRecUpscale *)a;
            CgRange r[5];
            int nr = 0;
            for (const CgImage *im : {&u->color, &u->depth, &u->motion, &u->exposure, &u->bias})
                if (im->addr) r[nr++] = CgRange{im->addr, im->size};
            CgRange w;
            transfer_destination(h, w);
            transfer(h, r, nr, &w, 1);
            return;
        }
        case CG_REC_DISPATCH:
            st.gpu_unknown = 1;   // its writes are not tracked: no CPU bytes are trusted from now on
            // Compute between draws: not hoisted yet (its bindings would have to travel with it); it ends the pass.
            s.dispatches++;
            if (open >= 0) {
                close(SPLIT_OTHER);
                s.splits_other++;
            }
            cleared.clear();   // Compute can use any waiting clear.
            sync_cleared_bounds();
            item(IT_REC, 0, h);
            return;
        // state: tracked here for the rules, executed in place by the back end
        case CG_REC_PROGRAM:   // (the draws' program; a compute program's dispatches end the pass and are not tracked)
            if (((const CgRecProgram *)a)->stages != CG_PROGRAM_COMPUTE) program = ((const CgRecProgram *)a)->program;
            break;
        case CG_REC_VATTR: {
            if (++vattr_gen == 0) {   // (wrapped: 0 marks a layout slot invalid, so restart the versions)
                for (auto &layout : vertex_layouts) layout.gen = 0;
                vattr_gen = 1;
            }
            const CgRecVattr *v = (const CgRecVattr *)a;
            if (v->first >= 0 && v->n > 0)
                for (int i = 0; i < v->n && i < CG_MAX_VERTEX && v->first + i < CG_MAX_VERTEX; i++) vattr[v->first + i] = v->a[i];
            break;
        }
        case CG_REC_VBUF: {
            const CgRecVbuf *v = (const CgRecVbuf *)a;
            if (v->first >= 0 && v->n > 0)
                for (int i = 0; i < v->n && i < CG_MAX_VERTEX && v->first + i < CG_MAX_VERTEX; i++) {
                    const int slot = v->first + i;
                    vbuf[slot] = v->r[i], vb_cur[slot] = 0;
                    const uint32_t bit = 1u << slot;
                    vbuf_nonzero_mask = (vbuf_nonzero_mask & ~bit) | (v->r[i].size ? bit : 0);
                }
            break;
        }
        case CG_REC_VSTREAM: {
            const CgRecVstream *v = (const CgRecVstream *)a;
            if (v->first >= 0 && v->n > 0)
                for (int i = 0; i < v->n && i < CG_MAX_VERTEX && v->first + i < CG_MAX_VERTEX; i++)
                    st.vstride[v->first + i] = v->stride[i], st.vdivisor[v->first + i] = v->divisor[i];
            break;
        }
        case CG_REC_PRIM_RESTART: {
            const CgRecPrimRestart *r = (const CgRecPrimRestart *)a;
            st.restart = r->enable, st.restart_index = r->index;
            break;
        }
        case CG_REC_UBO: {
            const CgRecBuf *b = (const CgRecBuf *)a;
            if ((unsigned)b->stage < CG_STAGES && (unsigned)b->index < CG_MAX_UBO) {
                CgRange &bound = ubo[b->stage][b->index];
                uint64_t &version = ubo_cur[b->stage][b->index];
                if (bound.addr != b->r.addr || bound.size != b->r.size || version) {
                    bound = b->r;
                    version = 0;
                    uniform_bases[b->stage][b->index].epoch = 0;
                }
            }
            break;
        }
        case CG_REC_CONST: {   // bank 2 given inline: NVN 1's texture handles, the slot words at 0x20 + 8 i
            const CgRecConst *k = (const CgRecConst *)a;
            if ((unsigned)k->stage < CG_STAGES && k->bank >= 3 && k->bank - 3 < CG_MAX_UBO)
                uniform_bases[k->stage][k->bank - 3].epoch = 0;
            if ((unsigned)k->stage < CG_STAGES && k->bank == 2)
                for (int i = 0; i < CG_MAX_TEX; i++) {
                    uint32_t w = 0;
                    if (0x20 + 8u * i + 4 <= k->size) memcpy(&w, (const uint8_t *)(k + 1) + 0x20 + 8 * i, 4);
                    tex[k->stage][i] = w;
                }
            break;
        }
        case CG_REC_STATE: {
            const CgRecState *r = (const CgRecState *)a;
            if (r->kind == CG_STATE_CHMASK) st.chmask = r->v[0];
            else if (r->kind == CG_STATE_DS) memcpy(st.ds, r->v, sizeof st.ds), st.ds_known = 1;
            break;
        }
        case CG_REC_STENCIL: {
            const CgRecStencil *r = (const CgRecStencil *)a;
            if (r->which == 1)
                for (int f = 0; f < 2; f++)
                    if (r->face >> f & 1) st.stencil_wmask[f] = (uint32_t)r->value;
            break;
        }
        case CG_REC_FLAG: {
            const CgRecFlag *r = (const CgRecFlag *)a;
            if (r->flag == CG_FLAG_RASTER_DISCARD) st.raster_discard = r->value != 0;
            break;
        }
        case CG_REC_SCISSORS: {
            const CgRecScissors *c = (const CgRecScissors *)a;
            if (c->first == 0 && c->n > 0) memcpy(scissor, c->r[0], sizeof scissor);
            break;
        }
        case CG_REC_COUNTER: {
            const int op = ((const CgRecCounter *)a)->op;
            if (op == CG_COUNTER_TIMESTAMP || op == CG_COUNTER_TIMESTAMP_TOP) s.timestamp_count++;
            else {
                s.query_ops.push_back(op);
                s.query_draws.push_back(0);
            }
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
    st->scratch.clear();
    Builder b(env, *st, *out);
    static const bool skip_dead_reads = [] {
        const char *setting = std::getenv("CG_CORE_SKIP_DEAD_READS");
        return !setting || std::atoi(setting);
    }();
    int last_recording = -1;
    const CgRecHdr *last_transfer = nullptr;
    RangeSet &transfer_writes = st->scratch.transfer_writes;
    static const bool direct_reads = [] {
        const char *setting = std::getenv("CG_CORE_DIRECT_TRANSFER_READS");
        return !setting || std::atoi(setting);
    }();
    bool direct = direct_reads;
    // Build a conservative union of transfer destinations across all recordings.
    auto note_transfer = [&](const CgRecHdr *h, int r) {
        if (r >= last_recording) last_transfer = h, last_recording = r;
        CgRange w;
        if (!transfer_destination(h, w)) return;
        transfer_writes.add(w.addr, range_end(w.addr, w.size));
        if (!direct) return;
        for (unsigned i = 0; i < b.destination_count; ++i)
            if (b.destinations[i].addr == w.addr && b.destinations[i].size == w.size) return;
        if (b.destination_count == std::size(b.destinations) || !w.size || w.size > UINT64_MAX - w.addr) {
            direct = false;
            b.destination_count = 0;
        } else b.destinations[b.destination_count++] = w;
    };
    auto rec_fits = [](const CgRecHdr *h, size_t avail) {
        return avail >= sizeof(CgRecHdr) && h->op != CG_REC_END && rec_record_valid_inline(h, avail);
    };
    {
        bool hinted = env.transfer_offsets && env.transfer_counts && !env.virt;
        if (hinted) {
            for (int r = n; r-- > 0 && hinted;) {
                const auto *p = static_cast<const uint8_t *>(recs[r]);
                const auto *offsets = env.transfer_offsets[r];
                const size_t count = env.transfer_counts[r];
                if ((count && !offsets) || count > bytes[r] / sizeof(CgRecHdr)) {
                    hinted = false;
                    break;
                }
                size_t next = 0;
                for (size_t i = 0; i < count; ++i) {
                    const size_t off = offsets[i];
                    if (off < next || off % 8 || off > bytes[r] || bytes[r] - off < sizeof(CgRecHdr)) {
                        hinted = false;
                        break;
                    }
                    const auto *h = reinterpret_cast<const CgRecHdr *>(p + off);
                    if (!is_transfer_op(h->op) || !rec_fits(h, bytes[r] - off)) {
                        hinted = false;
                        break;
                    }
                    next = off + h->size;
                    note_transfer(h, r);
                }
            }
        }
        if (!hinted) {
            last_recording = -1, last_transfer = nullptr, transfer_writes.clear();
            direct = direct_reads;
            b.destination_count = 0;
            for (int r = n; r-- > 0;) {
                const uint8_t *p = (const uint8_t *)recs[r], *end = p + bytes[r];
                while ((size_t)(end - p) >= sizeof(CgRecHdr)) {
                    const auto *h = reinterpret_cast<const CgRecHdr *>(p);
                    if (!rec_fits(h, (size_t)(end - p))) break;
                    if (is_transfer_op(h->op)) note_transfer(h, r);
                    p += h->size;
                }
            }
        }
    }
    b.collect_draw_reads = !skip_dead_reads || last_transfer != nullptr;
    if (!skip_dead_reads) last_transfer = nullptr;
    b.transfer_writes = &transfer_writes;
    if (env.skip_feedback_count)
        b.transfer_hits_tex = hits_live_texture(env, [&](uint64_t a, uint64_t z) {
            return transfer_writes.n && draw_overlap(transfer_writes, a, z);
        });
    const uint64_t gpu_merges = st->gpu_written.merges;
    for (int r = 0; r < n; r++) {
        const uint8_t *p = (const uint8_t *)recs[r], *end = p + bytes[r];
        while ((size_t)(end - p) >= sizeof(CgRecHdr)) {
            const auto *h = reinterpret_cast<const CgRecHdr *>(p);
            if (!rec_fits(h, (size_t)(end - p))) break;
            b.run(h);
            if (r == last_recording && h == last_transfer) b.collect_draw_reads = false;
            p += h->size;
        }
    }
    b.close(SPLIT_NONE);
    st->scratch.clear();
    if (env.profile) env.profile->value[SM_GPU_WRITESET_CLOSEST] += st->gpu_written.merges - gpu_merges;
    if (out->passes_elided) {   // rule 9: the passes whose clears all went elsewhere are not begun
        auto keep = [&](const Item &it) { return it.kind == IT_REC || !out->passes[it.pass].elided; };
        auto &items = out->items;
        auto dst = std::find_if_not(items.begin(), items.end(), keep);
        if (dst != items.end()) {
            for (auto src = dst + 1; src != items.end(); ++src)
                if (keep(*src)) *dst++ = *src;
            items.erase(dst, items.end());
        }
    }
}

}   // namespace cg
