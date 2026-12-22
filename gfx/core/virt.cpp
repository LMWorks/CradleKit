// SPDX-License-Identifier: GPL-3.0-or-later
// Virtual pools (gfx/core/README.md, "Virtual pools"): the page map of NVN's virtual memory pools, and the resolving of
// the GPU addresses that reach the core (recordings, texture entries, presents, reads) through it. Everything after it
// sees the mapped pages' own addresses, so two virtual addresses of one page are one address for the pass builder's
// dependencies, one image, one pool page for the write tracking and the write-backs.
#include "core_int.h"

namespace cg {

static const uint64_t PAGE = 4096;

const VirtMap::Pool *VirtMap::pool_of(uint64_t a) const {
    size_t l = 0, r = pools.size();   // the last pool starting at or below a
    while (l < r) {
        size_t m = (l + r) / 2;
        if (pools[m].addr <= a) l = m + 1;
        else r = m;
    }
    return l && a - pools[l - 1].addr < pools[l - 1].size ? &pools[l - 1] : nullptr;
}

int VirtMap::segment(uint64_t a, uint64_t n, uint64_t *pa, uint64_t *len) const {
    *pa = a, *len = n;
    const Pool *p = a - lo < hi - lo ? pool_of(a) : nullptr;
    if (!p) return SEG_NONE;
    auto it = runs.upper_bound(a);   // the first run starting past a
    uint64_t end = p->addr + p->size;   // (the pool's end, or the next run's start)
    if (it != runs.end() && it->first < end) end = it->first;
    if (it != runs.begin()) {
        auto pr = std::prev(it);
        if (a < pr->second.vhi) {
            const uint64_t room = pr->second.vhi - a;
            *pa = pr->second.plo + (a - pr->first), *len = n < room ? n : room;
            return SEG_MAPPED;
        }
    }
    const uint64_t room = end - a;
    *len = n < room ? n : room;
    return SEG_UNMAPPED;
}

uint64_t VirtMap::resolve(uint64_t a, uint64_t n, int *how) const {
    uint64_t pa, len;
    const int k = segment(a, n ? n : 1, &pa, &len);
    if (how) *how = k == SEG_MAPPED && len < (n ? n : 1) ? SEG_UNMAPPED + 8 : k;
    return k == SEG_MAPPED && len == (n ? n : 1) ? pa : a;
}

bool VirtMap::pool_add(uint64_t addr, uint64_t size, uint32_t flags) {
    size_t i = 0;
    while (i < pools.size() && pools[i].addr < addr) i++;
    if (i < pools.size() && pools[i].addr == addr) {
        pools[i].owners++;
        return pools[i].size == size && pools[i].flags == flags;
    }
    pools.insert(pools.begin() + (ptrdiff_t)i, Pool{addr, size, flags, 1});
    lo = UINT64_MAX, hi = 0;
    for (const Pool &p : pools) lo = p.addr < lo ? p.addr : lo, hi = p.addr + p.size > hi ? p.addr + p.size : hi;
    return true;
}

bool VirtMap::pool_remove(uint64_t addr) {
    for (size_t i = 0; i < pools.size(); i++)
        if (pools[i].addr == addr) {
            if (--pools[i].owners) return false;
            cut(addr, addr + pools[i].size);
            pools.erase(pools.begin() + (ptrdiff_t)i);
            break;
        }
    lo = UINT64_MAX, hi = 0;
    for (const Pool &p : pools) lo = p.addr < lo ? p.addr : lo, hi = p.addr + p.size > hi ? p.addr + p.size : hi;
    return true;
}

int VirtMap::check(const CgPoolMapping *m, int n) const {
    for (int i = 0; i < n; i++) {
        const Pool *p = pool_of(m[i].vaddr);
        if (!p || !m[i].size || (m[i].vaddr | m[i].paddr | m[i].size) % PAGE) return 0;
        if (m[i].size > p->size - (m[i].vaddr - p->addr)) return 0;
        if (m[i].paddr && m[i].paddr + m[i].size < m[i].paddr) return 0;
    }
    return 1;
}

void VirtMap::cut(uint64_t vlo, uint64_t vhi) {
    auto it = runs.upper_bound(vlo);
    if (it != runs.begin()) --it;
    while (it != runs.end() && it->first < vhi) {
        const uint64_t a = it->first, b = it->second.vhi, p = it->second.plo;
        if (b <= vlo) { ++it; continue; }
        it = runs.erase(it);
        if (a < vlo) runs[a] = Run{vlo, p};
        if (b > vhi) it = runs.emplace(vhi, Run{b, p + (vhi - a)}).first, ++it;
    }
}

void VirtMap::map(const CgPoolMapping &m) {
    cut(m.vaddr, m.vaddr + m.size);
    if (!m.paddr) return;
    auto it = runs.emplace(m.vaddr, Run{m.vaddr + m.size, m.paddr}).first;
    if (it != runs.begin()) {   // the run before continues into this one: one run
        auto pr = std::prev(it);
        if (pr->second.vhi == it->first && pr->second.plo + (it->first - pr->first) == it->second.plo) {
            pr->second.vhi = it->second.vhi;
            runs.erase(it);
            it = pr;
        }
    }
    auto nx = std::next(it);
    if (nx != runs.end() && it->second.vhi == nx->first && it->second.plo + (nx->first - it->first) == nx->second.plo) {
        it->second.vhi = nx->second.vhi;
        runs.erase(nx);
    }
}

void VirtMap::unmap_target(uint64_t plo, uint64_t phi, std::vector<CgRange> *out) {
    std::vector<CgRange> gone;
    for (const auto &r : runs) {
        const uint64_t len = r.second.vhi - r.first, p0 = r.second.plo, p1 = p0 + len;
        if (p1 <= plo || p0 >= phi) continue;
        const uint64_t a = p0 > plo ? p0 : plo, b = p1 < phi ? p1 : phi;
        gone.push_back(CgRange{r.first + (a - p0), b - a});
    }
    for (const CgRange &g : gone) cut(g.addr, g.addr + g.size);
    if (out) out->insert(out->end(), gone.begin(), gone.end());
}

// ---- the recordings

int virt_resolve_image(const VirtMap &m, CgImage *img, VirtStats *st) {
    if (!m.has(img->addr)) return 0;
    int how;
    const uint64_t pa = m.resolve(img->addr, img->size, &how);
    if (how == VirtMap::SEG_MAPPED) {
        img->addr = pa;
        if (st) st->resolved++;
        return 1;
    }
    if (st) {
        if (how == VirtMap::SEG_UNMAPPED + 8) st->images_split++;
        else st->unmapped++;
    }
    return 0;
}

namespace {

struct Out {
    std::vector<uint64_t> *w;
    void *put(const CgRecHdr *h) {   // a copy of the record at the end
        void *d = put(h->op, h->size - (uint32_t)sizeof(CgRecHdr));
        memcpy(d, h + 1, h->size - sizeof(CgRecHdr));
        return d;
    }
    void *put(uint32_t op, size_t payload) {   // a new record, its payload (8-byte padded, zeroed) returned
        const size_t bytes = sizeof(CgRecHdr) + ((payload + 7) & ~(size_t)7), at = w->size();
        w->resize(at + bytes / 8);
        CgRecHdr *h = (CgRecHdr *)(w->data() + at);
        h->op = op, h->size = (uint32_t)bytes;
        memset(h + 1, 0, bytes - sizeof *h);
        return h + 1;
    }
};

// A bound range: its address resolved, its size cut to the run
void range(const VirtMap &m, CgRange *r, VirtStats *st) {
    if (!m.has(r->addr)) return;
    uint64_t pa, len;
    if (m.segment(r->addr, r->size ? r->size : 1, &pa, &len) != VirtMap::SEG_MAPPED) {
        st->unmapped++;
        return;
    }
    st->resolved++;
    if (r->size && len < r->size) r->size = len, st->ranges_cut++;
    r->addr = pa;
}
void addr(const VirtMap &m, uint64_t *a, uint64_t n, VirtStats *st) {
    if (!*a || !m.has(*a)) return;
    CgRange r = {*a, n};
    range(m, &r, st);
    *a = r.addr;
}
void image(const VirtMap &m, CgImage *img, VirtStats *st) { virt_resolve_image(m, img, st); }

// Whether a record names an address in a virtual pool
int touches(const VirtMap &m, const CgRecHdr *h) {
    const void *a = h + 1;
    switch (h->op) {
    case CG_REC_TARGETS: {
        const CgRecTargets *t = (const CgRecTargets *)a;
        for (uint32_t i = 0; i < t->ncolor && i < CG_MAX_COLOR; i++)
            if (t->has_color[i] && m.has(t->color[i].addr)) return 1;
        return t->has_depth && m.has(t->depth.addr);
    }
    case CG_REC_VBUF: {
        const CgRecVbuf *v = (const CgRecVbuf *)a;
        for (int i = 0; i < v->n && i < CG_MAX_VERTEX; i++)
            if (m.has(v->r[i].addr)) return 1;
        return 0;
    }
    case CG_REC_UBO: case CG_REC_SSBO: return m.has(((const CgRecBuf *)a)->r.addr);
    case CG_REC_TEX_POOL: case CG_REC_SAMP_POOL: return m.has(((const CgRecPool *)a)->addr);
    case CG_REC_DRAW_IDX: return m.has(((const CgRecDrawIdx *)a)->ibuf);
    case CG_REC_DRAW_IDX_IND: return m.has(((const CgRecDrawIdxInd *)a)->ibuf) || m.has(((const CgRecDrawIdxInd *)a)->ind);
    case CG_REC_DRAW_INDIRECT: {
        const auto &d = *(const CgRecDrawIndirect *)a;
        return (d.index_type >= 0 && m.has(d.ibuf)) || m.has(d.ind) || (d.count && m.has(d.count));
    }
    case CG_REC_DRAW_MESH: {
        const auto &d = *(const CgRecDrawMesh *)a;
        return (d.kind == CG_MESH_INDIRECT || d.kind == CG_MESH_INDIRECT_3D) &&
               (m.has(d.ind) || (d.count && m.has(d.count)));
    }
    case CG_REC_DISPATCH: return m.has(((const CgRecDispatch *)a)->ind);
    case CG_REC_UPDATE: return m.has(((const CgRecUpdate *)a)->dst);
    case CG_REC_COPY_BUF: return m.has(((const CgRecCopyBuf *)a)->src) || m.has(((const CgRecCopyBuf *)a)->dst);
    case CG_REC_FILL_BUF: return m.has(((const CgRecFillBuf *)a)->dst);
    case CG_REC_COPY_B2I: case CG_REC_COPY_I2B:
        return m.has(((const CgRecCopyBufImage *)a)->buf) || m.has(((const CgRecCopyBufImage *)a)->img.addr);
    case CG_REC_COPY_I2I: return m.has(((const CgRecCopyImage *)a)->src.addr) || m.has(((const CgRecCopyImage *)a)->dst.addr);
    case CG_REC_CLEAR_IMAGE: return m.has(((const CgRecClearImage *)a)->img.addr);
    case CG_REC_UPSCALE: {
        const auto &u = *(const CgRecUpscale *)a;
        for (const CgImage *im : {&u.color, &u.depth, &u.motion, &u.exposure, &u.bias, &u.out})
            if (m.has(im->addr)) return 1;   // (an image it lacks: address 0, in no pool)
        return 0;
    }
    default: return 0;
    }
}

// The length from a (n bytes at most) over which a's mapping stays one (the run, the gap, or n outside the pools)
uint64_t seg_len(const VirtMap &m, uint64_t a, uint64_t n, uint64_t *pa) {
    uint64_t len;
    m.segment(a, n, pa, &len);
    return len ? len : n;
}

// The record (copied into o) with its addresses resolved; updates, copies and fills over several runs split
void rewrite(const VirtMap &m, const CgRecHdr *h, Out &o, VirtStats *st) {
    const void *a = h + 1;
    switch (h->op) {
    case CG_REC_UPDATE: {
        const CgRecUpdate *u = (const CgRecUpdate *)a;
        if (!u->size) break;
        const uint8_t *data = (const uint8_t *)(u + 1);
        int parts = 0;
        for (uint64_t off = 0; off < u->size; parts++) {
            uint64_t pa, len = seg_len(m, u->dst + off, u->size - off, &pa);
            CgRecUpdate *d = (CgRecUpdate *)o.put(CG_REC_UPDATE, sizeof *d + len);
            d->dst = pa, d->size = len;
            memcpy(d + 1, data + off, len);
            if (pa != u->dst + off) st->resolved++;
            else if (m.has(u->dst + off)) st->unmapped++;
            off += len;
        }
        if (parts > 1) st->records_split++;
        return;
    }
    case CG_REC_COPY_BUF: {
        const CgRecCopyBuf *c = (const CgRecCopyBuf *)a;
        if (!c->size) break;
        int parts = 0;
        for (uint64_t off = 0; off < c->size; parts++) {
            uint64_t ps, pd;
            uint64_t ls = seg_len(m, c->src + off, c->size - off, &ps), ld = seg_len(m, c->dst + off, c->size - off, &pd);
            const uint64_t len = ls < ld ? ls : ld;
            CgRecCopyBuf *d = (CgRecCopyBuf *)o.put(CG_REC_COPY_BUF, sizeof *d);
            d->src = ps, d->dst = pd, d->size = len;
            st->resolved += (ps != c->src + off) + (pd != c->dst + off);
            off += len;
        }
        if (parts > 1) st->records_split++;
        return;
    }
    case CG_REC_FILL_BUF: {
        const CgRecFillBuf *f = (const CgRecFillBuf *)a;
        if (!f->size) break;
        int parts = 0;
        for (uint64_t off = 0; off < f->size; parts++) {
            uint64_t pd, len = seg_len(m, f->dst + off, f->size - off, &pd);
            CgRecFillBuf *d = (CgRecFillBuf *)o.put(CG_REC_FILL_BUF, sizeof *d);
            d->dst = pd, d->size = len, d->value = f->value;
            st->resolved += pd != f->dst + off;
            off += len;
        }
        if (parts > 1) st->records_split++;
        return;
    }
    default: break;
    }
    void *d = o.put(h);
    switch (h->op) {
    case CG_REC_TARGETS: {
        CgRecTargets *t = (CgRecTargets *)d;
        for (uint32_t i = 0; i < t->ncolor && i < CG_MAX_COLOR; i++)
            if (t->has_color[i]) image(m, &t->color[i], st);
        if (t->has_depth) image(m, &t->depth, st);
        break;
    }
    case CG_REC_VBUF: {
        CgRecVbuf *v = (CgRecVbuf *)d;
        for (int i = 0; i < v->n && i < CG_MAX_VERTEX; i++) range(m, &v->r[i], st);
        break;
    }
    case CG_REC_UBO: case CG_REC_SSBO: range(m, &((CgRecBuf *)d)->r, st); break;
    case CG_REC_TEX_POOL: case CG_REC_SAMP_POOL: addr(m, &((CgRecPool *)d)->addr, 1, st); break;
    case CG_REC_DRAW_IDX: {
        CgRecDrawIdx *x = (CgRecDrawIdx *)d;
        addr(m, &x->ibuf, (uint64_t)(x->count > 0 ? x->count : 1) << (x->index_type & 3), st);
        break;
    }
    case CG_REC_DRAW_IDX_IND: {
        CgRecDrawIdxInd *x = (CgRecDrawIdxInd *)d;
        addr(m, &x->ibuf, 1, st), addr(m, &x->ind, 20, st);
        break;
    }
    case CG_REC_DRAW_INDIRECT: {
        auto &x = *(CgRecDrawIndirect *)d;
        if (x.index_type >= 0) addr(m, &x.ibuf, 1, st);
        addr(m, &x.ind, indirect_span(x.draws, x.stride, x.index_type >= 0 ? 20 : 16), st);
        if (x.count) addr(m, &x.count, 4, st);
        break;
    }
    case CG_REC_DRAW_MESH: {
        auto &x = *(CgRecDrawMesh *)d;
        if (x.kind == CG_MESH_INDIRECT || x.kind == CG_MESH_INDIRECT_3D) {
            addr(m, &x.ind, indirect_span(x.draws, x.stride, x.kind == CG_MESH_INDIRECT ? 8 : 12), st);
            if (x.count) addr(m, &x.count, 4, st);
        }
        break;
    }
    case CG_REC_DISPATCH: addr(m, &((CgRecDispatch *)d)->ind, 12, st); break;
    case CG_REC_UPDATE: addr(m, &((CgRecUpdate *)d)->dst, 1, st); break;   // (the empty ones)
    case CG_REC_COPY_BUF: addr(m, &((CgRecCopyBuf *)d)->src, 1, st), addr(m, &((CgRecCopyBuf *)d)->dst, 1, st); break;
    case CG_REC_FILL_BUF: addr(m, &((CgRecFillBuf *)d)->dst, 1, st); break;
    case CG_REC_COPY_B2I: {
        auto &x = *(CgRecCopyBufImage *)d;
        const uint64_t bytes = buffer_image_footprint(x, format_info(x.img.format)).bytes;
        if (bytes && bytes <= UINT64_MAX - x.buf && m.has(x.buf)) {
            int how;
            x.buf = m.resolve(x.buf, bytes, &how);
            // Keep split sources virtual so the encoder can see every physical run.
            if (how == VirtMap::SEG_MAPPED) st->resolved++;
            else if (how == VirtMap::SEG_UNMAPPED + 8) st->ranges_cut++;
            else st->unmapped++;
        }
        image(m, &x.img, st);
        break;
    }
    case CG_REC_COPY_I2B: {
        CgRecCopyBufImage *x = (CgRecCopyBufImage *)d;
        addr(m, &x->buf, buffer_image_footprint(*x, format_info(x->img.format)).bytes, st), image(m, &x->img, st);
        break;
    }
    case CG_REC_COPY_I2I: image(m, &((CgRecCopyImage *)d)->src, st), image(m, &((CgRecCopyImage *)d)->dst, st); break;
    case CG_REC_CLEAR_IMAGE: image(m, &((CgRecClearImage *)d)->img, st); break;
    case CG_REC_UPSCALE: {
        auto &u = *(CgRecUpscale *)d;
        for (CgImage *im : {&u.color, &u.depth, &u.motion, &u.exposure, &u.bias, &u.out}) image(m, im, st);
        break;
    }
    default: break;
    }
}

}   // namespace

void virt_resolve_recs(const VirtMap &m, const void **recs, size_t *bytes, int n,
                       std::vector<std::vector<uint64_t>> *bufs, VirtStats *st) {
    if (m.pools.empty()) return;
    if (bufs->size() < (size_t)n) bufs->resize((size_t)n);
    for (int i = 0; i < n; i++) {
        const uint8_t *p = (const uint8_t *)recs[i], *e = p + bytes[i];
        Out o = {&(*bufs)[i]};
        int copying = 0;
        for (const uint8_t *q = p; q + sizeof(CgRecHdr) <= e;) {
            const CgRecHdr *h = (const CgRecHdr *)q;
            if (h->size < sizeof *h || h->size > (size_t)(e - q)) break;   // (cg_rec_valid's business)
            if (!copying && touches(m, h)) {
                copying = 1;
                o.w->assign((const uint64_t *)p, (const uint64_t *)q);   // the records before it as they are
            }
            if (copying) {
                if (h->op == CG_REC_END) o.put(h);
                else rewrite(m, h, o, st);
            }
            if (h->op == CG_REC_END) break;
            q += h->size;
        }
        if (copying) recs[i] = o.w->data(), bytes[i] = o.w->size() * 8;
    }
}

}   // namespace cg
