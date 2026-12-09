// SPDX-License-Identifier: GPL-3.0-or-later
// Virtual pools on the CPU side (gfx/core/virt.cpp): the page map (map, remap, unmap, runs that merge and split, a
// pool removed under its mappings), the recordings resolved through it (images, bound ranges cut to their run, writes
// split per run, pages not mapped left alone, recordings without such addresses not copied) and the texture entries
// over virtual pools made again when their pages are mapped again. No GPU.
#include "t.h"
#include "core/core_int.h"

#include <vector>

#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>

#include "cradleio/cio_window.h"

#include "core_window_stubs.h"

using namespace cg;

namespace {

const uint64_t K = 4096, P64 = 64 * 1024;
const uint64_t V0 = 0x8000000000ull, VSZ = 64 * P64;   // the virtual pool
const uint64_t PA = 0x7100000000ull, PSZ = 64 * P64;   // a physical pool

void map_test() {
    VirtMap m;
    m.pool_add(V0, VSZ, CG_POOL_VIRTUAL);
    T_CHECK(m.has(V0) && m.has(V0 + VSZ - 1) && !m.has(V0 + VSZ) && !m.has(V0 - 1));
    uint64_t pa, len;
    T_EQ_U64(m.segment(V0 + 100, 50, &pa, &len), VirtMap::SEG_UNMAPPED);
    T_EQ_U64(pa, V0 + 100);
    T_EQ_U64(m.segment(PA, 50, &pa, &len), VirtMap::SEG_NONE);
    // bad requests: outside the pool, past its end, not page-aligned; nothing applied
    CgPoolMapping bad[3] = {{V0 - P64, PA, P64}, {V0 + VSZ - P64, PA, 2 * P64}, {V0 + 100, PA, P64}};
    for (int i = 0; i < 3; i++) T_EQ_U64(m.check(&bad[i], 1), 0);
    // two requests that continue each other: one run
    CgPoolMapping a = {V0, PA, 4 * P64}, b = {V0 + 4 * P64, PA + 4 * P64, 4 * P64};
    T_CHECK(m.check(&a, 1) && m.check(&b, 1));
    m.map(a), m.map(b);
    T_EQ_U64(m.runs.size(), 1);
    T_EQ_U64(m.resolve(V0 + 5 * P64 + 12, 100), PA + 5 * P64 + 12);
    T_EQ_U64(m.resolve(V0 + 7 * P64, 2 * P64), V0 + 7 * P64);   // (past the run: not one range)
    int how;
    m.resolve(V0 + 7 * P64, 2 * P64, &how);
    T_EQ_U64(how, VirtMap::SEG_UNMAPPED + 8);
    // a remap in the middle splits it in three
    CgPoolMapping c = {V0 + 2 * P64, PA + 40 * P64, P64};
    m.map(c);
    T_EQ_U64(m.runs.size(), 3);
    T_EQ_U64(m.resolve(V0 + 2 * P64 + 8, 8), PA + 40 * P64 + 8);
    T_EQ_U64(m.resolve(V0 + 3 * P64, 8), PA + 3 * P64);
    T_EQ_U64(m.segment(V0 + P64, 4 * P64, &pa, &len), VirtMap::SEG_MAPPED);
    T_EQ_U64(pa, PA + P64); T_EQ_U64(len, P64);   // (up to the remapped page)
    // mapping it back merges the three again
    CgPoolMapping d = {V0 + 2 * P64, PA + 2 * P64, P64};
    m.map(d);
    T_EQ_U64(m.runs.size(), 1);
    // unmap (paddr 0) of a part: 4 KiB granular
    CgPoolMapping u = {V0 + 3 * K, 0, 2 * K};
    T_CHECK(m.check(&u, 1));
    m.map(u);
    T_EQ_U64(m.runs.size(), 2);
    T_EQ_U64(m.segment(V0 + 3 * K, 8 * K, &pa, &len), VirtMap::SEG_UNMAPPED);
    T_EQ_U64(len, 2 * K);
    T_EQ_U64(m.resolve(V0 + 5 * K, 8), PA + 5 * K);
    // the physical pool's pages [PA + 4 K, PA + 64 K + 4 K) go: the virtual pages over them are unmapped
    std::vector<CgRange> gone;
    m.unmap_target(PA + 4 * K, PA + P64 + 4 * K, &gone);
    T_EQ_U64(gone.size(), 1);
    T_EQ_U64(gone[0].addr, V0 + 5 * K);
    T_EQ_U64(gone[0].size, P64 + 4 * K - 5 * K);
    T_EQ_U64(m.resolve(V0 + 3 * K - 8, 8), PA + 3 * K - 8);
    T_EQ_U64(m.resolve(V0 + P64 + 4 * K, 8), PA + P64 + 4 * K);
    T_EQ_U64(m.resolve(V0 + 8 * K, 8), V0 + 8 * K);
    // the virtual pool goes: everything in it unmapped
    m.pool_remove(V0);
    T_EQ_U64(m.runs.size(), 0);
    T_CHECK(!m.has(V0));
}

struct Rec {
    uint8_t buf[1 << 15] __attribute__((aligned(8)));
    CgRecWriter w;
    void start() { w = CgRecWriter{buf, sizeof buf, 0, 0}; }
    template <class T> T *put(uint32_t op, size_t extra = 0) { return (T *)cg_rec_put(&w, op, sizeof(T) + extra); }
};
Rec r;

CgImage image(uint64_t addr, uint64_t size) {
    CgImage i;
    memset(&i, 0, sizeof i);
    i.addr = addr, i.size = size, i.layer_size = size, i.format = 0x25, i.target = 1;
    i.width = 64, i.height = (uint32_t)(size / 256), i.depth = 1, i.levels = 1, i.layers = 1, i.linear = 1, i.stride = 256;
    return i;
}

template <class T> const T *find(const void *rec, size_t bytes, uint32_t op, int nth = 0) {
    const uint8_t *p = (const uint8_t *)rec, *e = p + bytes;
    while (p < e) {
        const CgRecHdr *h = (const CgRecHdr *)p;
        if (h->op == op && !nth--) return (const T *)(h + 1);
        if (h->op == CG_REC_END) break;
        p += h->size;
    }
    return nullptr;
}
int count(const void *rec, size_t bytes, uint32_t op) {
    int n = 0;
    while (find<CgRecHdr>(rec, bytes, op, n)) n++;
    return n;
}

void compact_vbuf_test() {
    VirtMap m;
    m.pool_add(V0, VSZ, CG_POOL_VIRTUAL);
    m.map({V0, PA, P64});
    for (bool compact : {false, true}) {
        r.start();
        const size_t payload = compact ? offsetof(CgRecVbuf, r) + sizeof(CgRange) : sizeof(CgRecVbuf);
        auto *vb = (CgRecVbuf *)cg_rec_put(&r.w, CG_REC_VBUF, payload);
        vb->first = CG_MAX_VERTEX - 1, vb->n = 1, vb->r[0] = {V0 + P64 - 16, 32};
        cg_rec_end(&r.w);
        const void *rec = r.buf;
        size_t bytes = r.w.used;
        T_CHECK(cg_rec_valid(rec, bytes));
        std::vector<std::vector<uint64_t>> rewritten;
        VirtStats stats{};
        virt_resolve_recs(m, &rec, &bytes, 1, &rewritten, &stats);
        T_CHECK(rec != r.buf && cg_rec_valid(rec, bytes));
        T_EQ_U64(bytes, r.w.used);
        const auto *out = find<CgRecVbuf>(rec, bytes, CG_REC_VBUF);
        T_CHECK(out);
        if (out) {
            T_EQ_U64(out->first, CG_MAX_VERTEX - 1);
            T_EQ_U64(out->n, 1);
            T_EQ_U64(out->r[0].addr, PA + P64 - 16);
            T_EQ_U64(out->r[0].size, 16);
        }
    }
}

void recs_test() {
    VirtMap m;
    m.pool_add(V0, VSZ, CG_POOL_VIRTUAL);
    // [V0, +2 P64) -> PA + 10 P64; [V0 + 2 P64, +P64) -> PA (apart); [V0 + 3 P64, ...) unmapped
    m.map(CgPoolMapping{V0, PA + 10 * P64, 2 * P64});
    m.map(CgPoolMapping{V0 + 2 * P64, PA, P64});
    std::vector<std::vector<uint64_t>> bufs;
    VirtStats st = {};

    // a recording with no virtual address: not copied
    r.start();
    r.put<CgRecDraw>(CG_REC_DRAW)->count = 3;
    CgRecBuf *ub = r.put<CgRecBuf>(CG_REC_UBO);
    ub->r = CgRange{PA + 64, 256};
    cg_rec_end(&r.w);
    const void *recs[2] = {r.buf};
    size_t bytes[2] = {r.w.used};
    virt_resolve_recs(m, recs, bytes, 1, &bufs, &st);
    T_CHECK(recs[0] == r.buf);
    T_EQ_U64(bytes[0], r.w.used);

    r.start();
    r.put<CgRecDraw>(CG_REC_DRAW)->count = 3;   // (before the first virtual address: copied as it is)
    CgRecTargets *t = r.put<CgRecTargets>(CG_REC_TARGETS);
    t->ncolor = 2, t->has_color[0] = 1, t->color[0] = image(V0 + 4096, 64 * 256);     // in the first run
    t->has_color[1] = 1, t->color[1] = image(V0 + 2 * P64 - 4096, 8192);              // across the two runs
    CgRecVbuf *vb = r.put<CgRecVbuf>(CG_REC_VBUF);
    vb->first = 0, vb->n = 3;
    vb->r[0] = CgRange{V0 + 100, 1000};             // inside
    vb->r[1] = CgRange{V0 + 2 * P64 - 100, 1000};   // cut at the run's end
    vb->r[2] = CgRange{V0 + 3 * P64, 1000};         // not mapped
    CgRecUpdate *u = r.put<CgRecUpdate>(CG_REC_UPDATE, 64);
    u->dst = V0 + 2 * P64 - 32, u->size = 64;       // over both runs: two updates
    for (int i = 0; i < 64; i++) ((uint8_t *)(u + 1))[i] = (uint8_t)i;
    CgRecCopyBuf *cb = r.put<CgRecCopyBuf>(CG_REC_COPY_BUF);
    cb->src = PA + 20 * P64, cb->dst = V0 + 3 * P64 - 16, cb->size = 48;   // into a run and past it, unmapped
    CgRecFillBuf *fb = r.put<CgRecFillBuf>(CG_REC_FILL_BUF);
    fb->dst = V0 + 8, fb->size = 64, fb->value = 7;
    CgRecDrawIdx *di = r.put<CgRecDrawIdx>(CG_REC_DRAW_IDX);
    di->index_type = 1, di->count = 6, di->ibuf = V0 + 2 * P64 + 16, di->instances = 1;
    CgRecCopyImage *ci = r.put<CgRecCopyImage>(CG_REC_COPY_I2I);
    ci->src = image(V0 + 2 * P64, 4096), ci->dst = image(PA + 30 * P64, 4096);
    cg_rec_end(&r.w);
    T_CHECK(cg_rec_valid(r.buf, r.w.used));
    recs[0] = r.buf, bytes[0] = r.w.used;
    recs[1] = r.buf, bytes[1] = r.w.used;   // (two recordings: each its own copy)
    st = VirtStats{};
    virt_resolve_recs(m, recs, bytes, 2, &bufs, &st);
    T_CHECK(recs[0] != r.buf && recs[1] != r.buf && recs[0] != recs[1]);
    T_CHECK(cg_rec_valid(recs[0], bytes[0]));
    T_EQ_U64(count(recs[0], bytes[0], CG_REC_DRAW), 1);
    const CgRecTargets *t2 = find<CgRecTargets>(recs[0], bytes[0], CG_REC_TARGETS);
    T_EQ_U64(t2->color[0].addr, PA + 10 * P64 + 4096);
    T_EQ_U64(t2->color[1].addr, V0 + 2 * P64 - 4096);   // (across runs mapped apart: left in no pool)
    const CgRecVbuf *vb2 = find<CgRecVbuf>(recs[0], bytes[0], CG_REC_VBUF);
    T_EQ_U64(vb2->r[0].addr, PA + 10 * P64 + 100); T_EQ_U64(vb2->r[0].size, 1000);
    T_EQ_U64(vb2->r[1].addr, PA + 12 * P64 - 100); T_EQ_U64(vb2->r[1].size, 100);
    T_EQ_U64(vb2->r[2].addr, V0 + 3 * P64); T_EQ_U64(vb2->r[2].size, 1000);
    T_EQ_U64(count(recs[0], bytes[0], CG_REC_UPDATE), 2);
    const CgRecUpdate *u0 = find<CgRecUpdate>(recs[0], bytes[0], CG_REC_UPDATE, 0);
    const CgRecUpdate *u1 = find<CgRecUpdate>(recs[0], bytes[0], CG_REC_UPDATE, 1);
    T_EQ_U64(u0->dst, PA + 12 * P64 - 32); T_EQ_U64(u0->size, 32);
    T_EQ_U64(u1->dst, PA); T_EQ_U64(u1->size, 32);
    T_EQ_U64(((const uint8_t *)(u0 + 1))[31], 31);
    T_EQ_U64(((const uint8_t *)(u1 + 1))[0], 32);
    T_EQ_U64(((const uint8_t *)(u1 + 1))[31], 63);
    T_EQ_U64(count(recs[0], bytes[0], CG_REC_COPY_BUF), 2);
    const CgRecCopyBuf *c0 = find<CgRecCopyBuf>(recs[0], bytes[0], CG_REC_COPY_BUF, 0);
    const CgRecCopyBuf *c1 = find<CgRecCopyBuf>(recs[0], bytes[0], CG_REC_COPY_BUF, 1);
    T_EQ_U64(c0->src, PA + 20 * P64); T_EQ_U64(c0->dst, PA + P64 - 16); T_EQ_U64(c0->size, 16);
    T_EQ_U64(c1->src, PA + 20 * P64 + 16); T_EQ_U64(c1->dst, V0 + 3 * P64); T_EQ_U64(c1->size, 32);
    const CgRecFillBuf *f0 = find<CgRecFillBuf>(recs[0], bytes[0], CG_REC_FILL_BUF);
    T_EQ_U64(f0->dst, PA + 10 * P64 + 8); T_EQ_U64(f0->size, 64); T_EQ_U64(f0->value, 7);
    T_EQ_U64(find<CgRecDrawIdx>(recs[0], bytes[0], CG_REC_DRAW_IDX)->ibuf, PA + 16);
    const CgRecCopyImage *ci2 = find<CgRecCopyImage>(recs[0], bytes[0], CG_REC_COPY_I2I);
    T_EQ_U64(ci2->src.addr, PA); T_EQ_U64(ci2->dst.addr, PA + 30 * P64);
    T_CHECK(memcmp(recs[0], recs[1], bytes[0]) == 0 && bytes[0] == bytes[1]);
    T_EQ_U64(st.images_split, 2);
    T_EQ_U64(st.ranges_cut, 2);
    T_EQ_U64(st.records_split, 4);
    T_CHECK(st.unmapped >= 2);
}

// The core: texture entries over a virtual pool follow its mappings; a pool's removal unmaps the pages mapped to it
void core_test() {
    CgCoreConfig cfg;
    memset(&cfg, 0, sizeof cfg);
    cfg.device = CG_DEVICE_NONE;
    const char *why = "";
    CgCore *c = cg_core_create(&cfg, nullptr, &why);
    T_CHECK(c != nullptr);
    if (!c) return;
    T_CHECK(cg_core_pool_add_flags(c, PA, PSZ, CG_POOL_CPU_VISIBLE));
    T_CHECK(cg_core_pool_add_flags(c, V0, VSZ, CG_POOL_VIRTUAL));
    CgImage img = image(V0 + P64, 64 * 256);
    CgView vw;
    memset(&vw, 0, sizeof vw);
    vw.target = 0xff;
    cg_core_texture(c, 3, &img, &vw);   // before its pages are mapped
    const Bindless &bt = core_bindless(c);
    T_EQ_U64(bt.texture(3)->img.addr, V0 + P64);
    CgPoolMapping m = {V0, PA + 4 * P64, 4 * P64};
    T_CHECK(cg_core_pool_map(c, &m, 1));
    T_EQ_U64(bt.texture(3)->img.addr, PA + 5 * P64);
    T_EQ_U64(cg_core_pool_resolve(c, V0 + P64 + 8, 8), PA + 5 * P64 + 8);
    T_EQ_U64(cg_core_pool_resolve(c, PA + 8, 8), PA + 8);
    uint32_t gen = bt.texture(3)->gen;
    m = CgPoolMapping{V0 + 2 * P64, PA, P64};   // pages it does not cover: the entry stays as it is
    T_CHECK(cg_core_pool_map(c, &m, 1));
    T_EQ_U64(bt.texture(3)->gen, gen);
    m = CgPoolMapping{V0 + P64, PA + 20 * P64, P64};   // its page remapped
    T_CHECK(cg_core_pool_map(c, &m, 1));
    T_EQ_U64(bt.texture(3)->img.addr, PA + 20 * P64);
    CgPoolMapping bad[2] = {{V0, PA, P64}, {V0 + 100, PA, P64}};   // (one bad request: none applied)
    T_EQ_U64(cg_core_pool_map(c, bad, 2), 0);
    T_EQ_U64(cg_core_pool_resolve(c, V0, 8), PA + 4 * P64);
    // a recording through the core: the pass builder sees the resolved target
    r.start();
    CgRecTargets *t = r.put<CgRecTargets>(CG_REC_TARGETS);
    t->ncolor = 1, t->has_color[0] = 1, t->color[0] = image(V0 + P64, 64 * 256), t->color_view[0] = vw;
    CgRecClearColor *k = r.put<CgRecClearColor>(CG_REC_CLEAR_COLOR);
    k->mask = 0xf;
    cg_rec_end(&r.w);
    const void *recs[1] = {r.buf};
    size_t n[1] = {r.w.used};
    cg_core_submit(c, recs, n, 1);
    T_CHECK(core_virt_stats(c).resolved >= 1);
    // the physical pool goes: the virtual pages mapped to it are unmapped, the entry back to its virtual address
    cg_core_pool_remove(c, PA);
    T_EQ_U64(bt.texture(3)->img.addr, V0 + P64);
    T_EQ_U64(cg_core_pool_resolve(c, V0, 8), V0);
    cg_core_texture(c, 3, nullptr, nullptr);
    T_CHECK(!bt.texture(3));
    cg_core_pool_remove(c, V0);
    cg_core_destroy(c);
}

}   // namespace

int main(void) {
    map_test();
    recs_test();
    compact_vbuf_test();
    core_test();
    return T_DONE();
}
