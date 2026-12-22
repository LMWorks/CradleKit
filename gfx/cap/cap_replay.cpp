// SPDX-License-Identifier: GPL-3.0-or-later
// The replay (cradlegfx/cap.h, README "Replay"): guest memory back at its addresses, then every recorded call into
// the adapter's renderer, in the recorded order (or per recorded thread, ordered by edges), with the values a
// renderer chooses (command, texture and image handles, GPU addresses of pools) translated from the recorded ones to
// the replay's, waits capped, callbacks replaced by stand-ins, each present read back and compared.
#include <stdlib.h>

#include <algorithm>
#include <deque>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "cap_int.h"

namespace {

struct ProcMap {
    uint32_t sig = UINT32_MAX;   // this build's signature, UINT32_MAX: unknown here (replayed raw)
    uint64_t handle = 0;         // the adapter's proc, 0: missing
    uint32_t flags = 0;
    int known = 0;
};

struct Item {
    uint16_t type = 0;
    std::vector<uint8_t> data;
    uint64_t chunk_off = 0;
    uint32_t rec_off = 0;
    std::vector<Item> nested;    // CALL: the calls made inside it (callbacks), with their RETs
};

struct Result {
    CgCapRegs before, after;
    uint32_t proc;
    uint8_t depth;
};

struct Blob {
    uint64_t chunk_off;
    uint32_t rec_off, idx;
};

struct GpuMap {
    uint64_t rec, act, size;
};

uint64_t round8(uint64_t n) { return (n + 7) & ~7ull; }
thread_local std::vector<Item> *cur_nested;   // the calls the running call's callbacks may run

}   // namespace

struct CgCapReplay {
    CgCapReplayConfig cfg{};
    CgCapAdapter ad{};
    CapReader *rd = nullptr;
    CapTrack *track = nullptr;
    std::vector<ProcMap> procs;
    std::vector<Blob> blobs;
    std::unordered_map<uint64_t, uint64_t> hmap[CG_CAP_H_N];
    std::vector<GpuMap> gmap;
    std::unordered_map<uint64_t, Result> results;
    std::unordered_set<uint64_t> skipped;              // calls not made: their RET is expected and ignored
    std::unordered_map<uint64_t, uint64_t> standins;   // recorded callback address -> stand-in
    struct CallInfo { uint16_t tid; int serial; };
    std::unordered_map<uint64_t, CallInfo> call_tid;
    std::deque<Item> queue;
    PlatMutex lock = PLAT_MUTEX_INIT;                  // maps and results, for the per-thread mode
    char err[512] = "";
    int ended = 0, in_journal = 0;
    uint64_t frame = 0;                                // the capture's frame being replayed
    CgCapReplayStats st{};
    CgCapFrameStats fs{};
    std::vector<uint8_t> image;                        // the replay's image of this frame (RGBA, packed)
    uint32_t img_w = 0, img_h = 0;
    int have_image = 0;
    int pt_mode = 0;                                   // calls run on several threads: lock around shared state
    uint64_t sig_present = UINT32_MAX;
    // the GPU resource being put together from its GPURES records (README "What only the GPU holds")
    std::vector<uint8_t> res_key, res_data;
    uint64_t res_total = 0, res_got = 0;
    int res_open = 0;
    // Control memory of the replay's own for the recordings the journal rebuilds (journal_control)
    uint32_t sig_add_ctl = UINT32_MAX;
    uint64_t proc_add_ctl = 0;
    int add_ctl_looked = 0;
    std::unordered_map<uint64_t, uint64_t> ctl_size;   // command buffer -> size of the control memory last added
    std::vector<void *> scratch;
    // the file's last version of each page restored since the frames began (PDELTA bases)
    int delta_on = 0;
    std::unordered_map<uint64_t, uint32_t> prev;
    std::vector<uint8_t> prev_mem;
    // past CAP_PREV_PAGES kept pages, only where a page's last version is, by page of the guest memory (LATE_PAGES per
    // element, made when used): 0 none, 1 zeros, else its blob + 2
    std::vector<std::vector<uint32_t>> late;
};

namespace {

int fail(CgCapReplay *r, const char *fmt, unsigned long long a = 0, unsigned long long b = 0) {
    snprintf(r->err, sizeof r->err, fmt, a, b);
    return -1;
}

// Writes n bytes at guest address addr: pages committed and made writable as needed, marked written after.
void write_guest(uint64_t addr, const uint8_t *src, uint64_t n) {
    while (n) {
        uint64_t page = addr & ~(PLAT_WIN_PAGE - 1), k = page + PLAT_WIN_PAGE - addr;
        if (k > n) k = n;
        int back = cap_mem_writable(page);
        if (back != -2) {
            if (memcmp((void *)(uintptr_t)addr, src, k)) {
                memcpy((void *)(uintptr_t)addr, src, k);
                cap_m_mark(page, PLAT_WIN_PAGE);
            }
            if (back >= 0) cap_m->protect(page, PLAT_WIN_PAGE, back);
        }
        addr += k, src += k, n -= k;
    }
}

uint64_t map_handle(CgCapReplay *r, int space, uint64_t v) {
    if (!v || space <= 0 || space >= CG_CAP_H_N) return v;
    auto it = r->hmap[space].find(v);
    if (it != r->hmap[space].end()) return it->second;
    return v;
}

uint64_t map_gpu(CgCapReplay *r, uint64_t v) {
    if (!v) return v;
    for (const GpuMap &g : r->gmap)
        if (v >= g.rec && v - g.rec < (g.size ? g.size : 1)) {
            r->st.gpuaddr_moved++;
            return g.act + (v - g.rec);
        }
    return v;
}

// Translates the elements of an input array in place (handles, GPU addresses at offset 0).
void translate_elems(CgCapReplay *r, const CapArg *a, uint8_t *p, uint32_t len) {
    uint32_t stride = a->size ? a->size : 8;
    for (uint32_t k = 0; k + 8 <= len; k += stride) {
        uint64_t v;
        memcpy(&v, p + k, 8);
        switch (a->type) {
        case CG_CAP_E_BUFRANGE: case CG_CAP_E_SHADERDATA: v = map_gpu(r, v); break;
        case CG_CAP_E_HCMD: v = map_handle(r, CG_CAP_H_CMD, v); break;
        case CG_CAP_E_HTEX: v = map_handle(r, CG_CAP_H_TEX, v); break;
        case CG_CAP_E_HIMG: v = map_handle(r, CG_CAP_H_IMG, v); break;
        case CG_CAP_E_HSTEX: v = map_handle(r, CG_CAP_H_STEX, v); break;
        case CG_CAP_E_HSSAMP: v = map_handle(r, CG_CAP_H_SSAMP, v); break;
        default: return;
        }
        memcpy(p + k, &v, 8);
    }
}

void standin(void *user, CgCapRegs *regs);
void exec_call(CgCapReplay *r, Item &it, int fast);
void exec_ret(CgCapReplay *r, const uint8_t *p, uint32_t len);

void run_nested(CgCapReplay *r, std::vector<Item> &list) {
    std::vector<Item> mine;
    mine.swap(list);
    for (Item &n : mine) {
        if (n.type == CAP_R_CALL) exec_call(r, n, 0);
        else if (n.type == CAP_R_RET) exec_ret(r, n.data.data(), (uint32_t)n.data.size());
    }
}

void standin(void *user, CgCapRegs *regs) {
    (void)regs;
    CgCapReplay *r = (CgCapReplay *)user;
    if (cur_nested && !cur_nested->empty()) {
        r->st.nested_in_callback += cur_nested->size();
        std::vector<Item> *list = cur_nested;
        cur_nested = nullptr;   // a callback inside these runs nothing more
        run_nested(r, *list);
    }
}

// Calls of these classes reach the GPU or wait: a fast-forward skips them.
int fast_skips(const CapSig *s) {
    return s && (s->p->cls == CG_CAP_C_QUEUE || s->p->cls == CG_CAP_C_WAIT);
}

// A recording the journal rebuilds is made in control memory of the replay's own, given just before its
// BeginRecording (host memory: guest == host): in the recorded run it was made in control memory the game added long
// before, maybe after other recordings since gone, so the journal cannot give it the same place, and a renderer that
// retires a recording when its control memory is given again (DKB) would retire it at the journal's next
// AddControlMemory of that block while the capture's frames still call it. Memory of its own is never given again.
// The size is that of the control memory the buffer had last (the recording fitted in what was left of it).
void journal_control(CgCapReplay *r, uint64_t cmdbuf) {
    if (!r->add_ctl_looked) {
        r->add_ctl_looked = 1;
        r->proc_add_ctl = r->ad.get_proc ? r->ad.get_proc(r->ad.self, "nvnCommandBufferAddControlMemory") : 0;
    }
    if (!r->proc_add_ctl || !cmdbuf) return;
    auto f = r->ctl_size.find(cmdbuf);
    uint64_t size = f != r->ctl_size.end() && f->second ? f->second : 64u << 10;
    void *m = calloc(1, (size_t)size);
    if (!m) return;
    r->scratch.push_back(m);
    CgCapRegs regs;
    memset(&regs, 0, sizeof regs);
    regs.x[0] = cmdbuf, regs.x[1] = (uint64_t)(uintptr_t)m, regs.x[2] = size;
    r->ad.call(r->ad.self, r->proc_add_ctl, &regs);
    r->st.journal_ctl++;
}

void exec_call(CgCapReplay *r, Item &it, int fast) {
    const uint8_t *p = it.data.data();
    uint32_t len = (uint32_t)it.data.size();
    CapRCall c;
    if (len < sizeof c) return;
    memcpy(&c, p, sizeof c);
    size_t need = sizeof c + 8u * c.nx + 16u * c.nv;
    auto skip = [&](uint64_t *counter) {
        if (r->pt_mode) plat_mutex_lock(&r->lock);
        (*counter)++, r->fs.calls_skipped++;
        r->skipped.insert(c.seq);
        if (r->pt_mode) plat_mutex_unlock(&r->lock);
    };
    if (c.nx > 8 || c.nv > 8 || need > len || c.proc >= r->procs.size() || !r->procs[c.proc].known)
        return skip(&r->st.skipped);
    ProcMap &pm = r->procs[c.proc];
    const CapSig *s = pm.sig != UINT32_MAX ? cap_sig(pm.sig) : nullptr;
    int raw = !s || (c.flags & CAP_CALL_RAW) || (s->p->flags & CG_CAP_F_RAW);
    if (s && s->p->cls == CG_CAP_C_LOOKUP) return skip(&r->st.skipped);   // GetProcAddress: the replay has its procs
    if (fast && fast_skips(s)) return skip(&r->st.skipped);
    if (!pm.handle) return skip(&r->st.missing_procs);
    if (r->pt_mode) plat_mutex_lock(&r->lock);
    CgCapRegs regs;
    memset(&regs, 0, sizeof regs);
    memcpy(regs.x, p + sizeof c, 8u * c.nx);
    memcpy(regs.v, p + sizeof c + 8u * c.nx, 16u * c.nv);
    CgCapRegs recorded = regs;
    // Inputs: written where the game had them (the stack mostly), translated; a journal call's are put back after.
    std::vector<CapInput> in;
    std::vector<std::vector<uint8_t>> copies, saved;
    size_t at = need;
    for (int i = 0; i < c.nin; i++) {
        CapRBuf b;
        if (at + sizeof b > len) break;
        memcpy(&b, p + at, sizeof b);
        at += sizeof b;
        if (at + b.len > len) break;
        copies.emplace_back(p + at, p + at + b.len);
        in.push_back(CapInput{b.arg, b.len, b.addr, nullptr});
        at += round8(b.len);
    }
    for (size_t i = 0; i < in.size(); i++) in[i].bytes = copies[i].data();
    if (s && !raw) cap_track_call(r->track, s, &recorded, in.data(), (int)in.size());
    // A journal call may rebuild an object in memory the game has given back since (a builder on a heap block freed
    // before the capture began): its pages are committed again, as they were when the call was made.
    if (s && !raw && (c.flags & CAP_CALL_JOURNAL))
        for (int i = 0; i < s->p->nargs && i < CAP_MAX_ARGS; i++) {
            const CapArg *a = &s->args[i];
            uint64_t v = s->isv[i] ? 0 : recorded.x[s->reg[i]], size = a->kind == CG_CAP_A_OBJ ? cap_track_size(r->track, a->type) : 0;
            for (uint64_t pg = v & ~(PLAT_WIN_PAGE - 1); size && pg < v + size; pg += PLAT_WIN_PAGE)
                if (cap_m_state(pg, nullptr, nullptr) != PLAT_WIN_COMMITTED) cap_mem_writable(pg);
        }
    for (size_t i = 0; i < in.size(); i++) {
        if ((in[i].arg & CAP_IN_OBJSTATE) && !r->ad.object_states) {
            if (c.flags & CAP_CALL_JOURNAL) saved.emplace_back();
            continue;
        }
        if (s && !raw && in[i].arg < s->p->nargs) translate_elems(r, &s->args[in[i].arg], copies[i].data(), in[i].len);
        if (c.flags & CAP_CALL_JOURNAL) {   // put back after, except object states (they stay)
            saved.emplace_back((in[i].arg & CAP_IN_OBJSTATE) ? 0 : in[i].len);
            if (!saved.back().empty() && !cap_m_read(saved.back().data(), in[i].addr, in[i].len)) saved.back().clear();
        }
        write_guest(in[i].addr, copies[i].data(), in[i].len);
    }
    // Scalar arguments the renderer chose.
    if (s && !raw) {
        for (int i = 0; i < s->p->nargs && i < CAP_MAX_ARGS; i++) {
            const CapArg *a = &s->args[i];
            if (s->isv[i]) continue;
            uint64_t &x = regs.x[s->reg[i]];
            if (a->kind == CG_CAP_A_HANDLE) x = map_handle(r, a->type, x);
            else if (a->kind == CG_CAP_A_GPUADDR) x = map_gpu(r, x);
            else if (a->kind == CG_CAP_A_CALLBACK && x) {
                auto f = r->standins.find(x);
                uint64_t sa = 0;
                if (f != r->standins.end()) sa = f->second;
                else if (r->ad.make_callback) sa = r->standins[x] = r->ad.make_callback(r->ad.self, standin, r);
                x = sa;
            }
        }
        if (s->p->own.kind == CG_CAP_O_TIMEOUT && s->p->own.a >= 0 && s->p->own.a < s->p->nargs) {
            uint64_t &x = regs.x[s->reg[(int)s->p->own.a]];
            uint64_t cap = r->cfg.wait_cap_ns ? r->cfg.wait_cap_ns : 1000000000ull;
            if (x > cap) x = cap, r->st.wait_capped++;
        }
    }
    if (s && !raw) {
        if (r->sig_add_ctl == UINT32_MAX) r->sig_add_ctl = cap_sig_find("nvnCommandBufferAddControlMemory");
        if (pm.sig == r->sig_add_ctl) r->ctl_size[recorded.x[0]] = recorded.x[2];
        if ((c.flags & CAP_CALL_JOURNAL) && (s->p->flags & CG_CAP_F_BEGINREC)) journal_control(r, regs.x[0]);
    }
    if (r->pt_mode) plat_mutex_unlock(&r->lock);
    std::vector<Item> *outer = cur_nested;
    cur_nested = &it.nested;
    uint64_t cpu0 = plat_self_cpu_ns(), t0 = plat_now_ns();
    r->ad.call(r->ad.self, pm.handle, &regs);
    uint64_t t1 = plat_now_ns(), cpu1 = plat_self_cpu_ns();
    cur_nested = outer;
    if (r->pt_mode) plat_mutex_lock(&r->lock);
    r->fs.wall_ns += t1 - t0;
    r->fs.cpu_ns += cpu1 - cpu0;
    r->fs.calls++, r->st.calls++;
    if (raw) r->st.raw_calls++;
    for (size_t i = 0; i < saved.size(); i++)
        if (!saved[i].empty()) write_guest(in[i].addr, saved[i].data(), saved[i].size());
    Result res;
    res.before = recorded, res.after = regs, res.proc = c.proc, res.depth = c.depth;
    r->results[c.seq] = res;
    if (r->pt_mode) plat_mutex_unlock(&r->lock);
    if (!it.nested.empty()) {   // the renderer never called the callback: the game's calls come after
        if (r->pt_mode) plat_mutex_lock(&r->lock);
        r->st.nested_late += it.nested.size();
        if (r->pt_mode) plat_mutex_unlock(&r->lock);
        run_nested(r, it.nested);
    }
    if (s && (s->p->flags & CG_CAP_F_PRESENT) && !fast) {
        r->have_image = 0;
        if (r->ad.finish) r->ad.finish(r->ad.self);
        CgCapImage img;
        memset(&img, 0, sizeof img);
        if (r->ad.read_present && r->ad.read_present(r->ad.self, &img) && img.pixels && img.width && img.height &&
            img.stride >= img.width * 4) {
            r->img_w = img.width, r->img_h = img.height;
            r->image.resize((size_t)img.width * img.height * 4);
            for (uint32_t y = 0; y < img.height; y++) {
                const uint8_t *src = img.pixels + (size_t)y * img.stride;
                uint8_t *dst = &r->image[(size_t)y * img.width * 4];
                memcpy(dst, src, (size_t)img.width * 4);
                if (img.format == CG_CAP_IMG_BGRA8)
                    for (uint32_t x = 0; x < img.width; x++) {
                        uint8_t t = dst[x * 4];
                        dst[x * 4] = dst[x * 4 + 2], dst[x * 4 + 2] = t;
                    }
            }
            r->have_image = 1;
        }
        if (r->ad.counters) r->ad.counters(r->ad.self, &r->fs.counters);
    }
}

void exec_ret(CgCapReplay *r, const uint8_t *p, uint32_t len) {
    CapRRet rr;
    if (len < sizeof rr) return;
    memcpy(&rr, p, sizeof rr);
    auto f = r->results.find(rr.seq);
    if (f == r->results.end()) {
        if (!r->skipped.erase(rr.seq)) r->st.late_rets++;
        return;
    }
    Result res = f->second;
    r->results.erase(f);
    if (!res.depth) r->fs.rec_ns += rr.dur_ns;
    const ProcMap &pm = r->procs[res.proc];
    const CapSig *s = pm.sig != UINT32_MAX ? cap_sig(pm.sig) : nullptr;
    if (!s || (s->p->flags & CG_CAP_F_RAW)) return;
    const CapArg *ret = &s->p->ret;
    uint64_t act = res.after.x[0];
    if (ret->kind == CG_CAP_A_HANDLE) {
        if (ret->type > 0 && ret->type < CG_CAP_H_N && rr.x0) r->hmap[ret->type][rr.x0] = act;
    } else if (ret->kind == CG_CAP_A_GPUADDR) {
        if (rr.x0 != act && rr.x0) {
            uint64_t size = 0;
            if (cap_track_pool_storage(r->track, res.before.x[0], &size) == 0) size = 0;
            GpuMap g = {rr.x0, act, size};
            int found = 0;
            for (GpuMap &e : r->gmap)
                if (e.rec == g.rec) e = g, found = 1;
            if (!found) r->gmap.push_back(g);
        }
    } else if (ret->kind == CG_CAP_A_F32) {
        if (memcmp(rr.v0, res.after.v[0], 4)) r->fs.ret_mismatch++;
    } else if (ret->kind != CG_CAP_A_VOID && ret->kind != CG_CAP_A_PTR) {
        uint64_t mask = ret->kind == CG_CAP_A_BOOL ? 0xff : UINT64_MAX;
        if ((rr.x0 & mask) != (act & mask)) r->fs.ret_mismatch++;
    }
    // Outputs: the bytes the renderer wrote against the recorded ones.
    size_t at = sizeof rr;
    for (int i = 0; i < rr.nout; i++) {
        CapRBuf b;
        if (at + sizeof b > len) break;
        memcpy(&b, p + at, sizeof b);
        at += sizeof b;
        if (at + b.len > len) break;
        std::vector<uint8_t> now(b.len);
        if (cap_m_read(now.data(), b.addr, b.len) && memcmp(now.data(), p + at, b.len)) r->fs.out_mismatch++;
        at += round8(b.len);
    }
}

// The bytes of page blob id, read back from the file; NULL with the error set.
const uint8_t *blob_page(CgCapReplay *r, uint64_t id) {
    if (id >= r->blobs.size()) {
        fail(r, "a page refers to blob %llu of %llu", id, r->blobs.size());
        return nullptr;
    }
    const Blob &b = r->blobs[id];
    uint32_t blen = 0;
    const uint8_t *bp = cap_r_at(r->rd, b.chunk_off, b.rec_off, &blen);
    if (!bp || blen < sizeof(CapRPages) + (uint64_t)(b.idx + 1) * PLAT_WIN_PAGE) {
        snprintf(r->err, sizeof r->err, "cannot read page blob %llu: %s", (unsigned long long)id,
                 cap_r_error(r->rd) ? cap_r_error(r->rd) : "?");
        return nullptr;
    }
    return bp + sizeof(CapRPages) + (size_t)b.idx * PLAT_WIN_PAGE;
}

constexpr uint64_t LATE_PAGES = 4096;
// Where the last version of the page at a is noted (late); NULL outside the guest memory, or when not made yet.
uint32_t *late_slot(CgCapReplay *r, uint64_t a, int make) {
    if (a < cap_m_base() || a - cap_m_base() >= cap_m_size()) return nullptr;
    uint64_t i = (a - cap_m_base()) / PLAT_WIN_PAGE, c = i / LATE_PAGES;
    if (c >= r->late.size()) {
        if (!make) return nullptr;
        r->late.resize(c + 1);
    }
    if (r->late[c].empty()) {
        if (!make) return nullptr;
        r->late[c].resize(LATE_PAGES);
    }
    return &r->late[c][i % LATE_PAGES];
}

// The kept version of the page at a (PDELTA's base), made when missing.
uint8_t *prev_page(CgCapReplay *r, uint64_t a) {
    auto it = r->prev.find(a);
    uint32_t slot;
    if (it != r->prev.end()) slot = it->second;
    else {
        slot = (uint32_t)r->prev.size();
        r->prev.emplace(a, slot);
        if (r->prev_mem.size() < (size_t)(slot + 1) * PLAT_WIN_PAGE)
            r->prev_mem.resize(std::max<size_t>((size_t)(slot + 1) * PLAT_WIN_PAGE, r->prev_mem.size() * 2));
    }
    return &r->prev_mem[(size_t)slot * PLAT_WIN_PAGE];
}
// The file's version of the page at a is now src, blob id (NULL: zeros). The first CAP_PREV_PAGES pages are kept whole,
// of the others only where to find them. Refusing them as the recorder does would lose some of its bases: a sync's
// records are not in the order it chose its pages in.
void keep_page(CgCapReplay *r, uint64_t a, const uint8_t *src, uint64_t id) {
    if (!r->delta_on) return;
    if (r->prev.size() >= CAP_PREV_PAGES && !r->prev.count(a)) {
        if (uint32_t *l = late_slot(r, a, 1)) *l = src ? (uint32_t)(id + 2) : 1;
        return;
    }
    uint8_t *p = prev_page(r, a);
    if (src) memcpy(p, src, PLAT_WIN_PAGE);
    else memset(p, 0, PLAT_WIN_PAGE);
}
// The version of the page at a that a delta applies to; NULL when the file gave none (or with the error set). The
// recorder makes deltas of at most CAP_PREV_PAGES pages, so no capture of its needs more than that many late ones.
uint8_t *delta_base(CgCapReplay *r, uint64_t a) {
    if (!r->delta_on) return nullptr;
    if (r->prev.count(a)) return prev_page(r, a);
    const uint32_t *l = late_slot(r, a, 0);
    if (!l || !*l || r->prev.size() >= 2 * (size_t)CAP_PREV_PAGES) return nullptr;
    const uint8_t *src = nullptr;
    if (*l > 1 && !(src = blob_page(r, *l - 2))) return nullptr;
    uint8_t *p = prev_page(r, a);
    if (src) memcpy(p, src, PLAT_WIN_PAGE);
    else memset(p, 0, PLAT_WIN_PAGE);
    return p;
}

// Records that only change replay state; 1 handled, 0 not this kind, -1 error.
int exec_state(CgCapReplay *r, const Item &it) {
    const uint8_t *p = it.data.data();
    uint32_t len = (uint32_t)it.data.size();
    switch (it.type) {
    case CAP_R_META: {
        std::string txt((const char *)p, len);
        unsigned long long base = 0, size = 0;
        const char *b = strstr(txt.c_str(), "win_base="), *z = strstr(txt.c_str(), "win_size=");
        if (b) base = strtoull(b + 9, nullptr, 0);
        if (z) size = strtoull(z + 9, nullptr, 0);
        if (base != cap_m_base() || size != cap_m_size())
            return fail(r, "the capture's guest memory is %#llx+%#llx, this process's differs", base, size);
        return 1;
    }
    case CAP_R_PROC: {
        CapRProc pr;
        if (len <= sizeof pr) return fail(r, "damaged PROC record");
        memcpy(&pr, p, sizeof pr);
        if (pr.id > 1u << 20) return fail(r, "damaged PROC record (id %llu)", pr.id);
        if (pr.id >= r->procs.size()) r->procs.resize(pr.id + 1);
        char name[128];
        snprintf(name, sizeof name, "%.*s", (int)(len - sizeof pr), (const char *)p + sizeof pr);
        ProcMap &m = r->procs[pr.id];
        m.known = 1, m.flags = pr.flags;
        m.sig = cap_sig_find(name);
        m.handle = r->ad.get_proc ? r->ad.get_proc(r->ad.self, name) : 0;
        if (!strcmp(name, "nvnQueuePresentTexture")) r->sig_present = pr.id;
        return 1;
    }
    case CAP_R_OBJTYPE: {
        CapRObjType o;
        if (len <= sizeof o) return 1;
        memcpy(&o, p, sizeof o);
        char name[128];
        snprintf(name, sizeof name, "%.*s", (int)(len - sizeof o), (const char *)p + sizeof o);
        uint32_t local = cap_obj_type_find(name);
        uint32_t size = o.size;
        for (uint32_t k = 0; k < r->ad.n_obj_sizes; k++)
            if (r->ad.obj_sizes[k].type && !strcmp(r->ad.obj_sizes[k].type, name) &&
                r->ad.obj_sizes[k].size > size)
                size = r->ad.obj_sizes[k].size;
        if (local) cap_track_set_size(r->track, local, size);
        return 1;
    }
    case CAP_R_REGION: {
        CapRRegion g;
        if (len < sizeof g) return fail(r, "damaged REGION record");
        memcpy(&g, p, sizeof g);
        cap_mem_region(g.addr, g.len, g.state, g.prot);
        return 1;
    }
    case CAP_R_PAGES: {
        CapRPages h;
        if (len < sizeof h) return fail(r, "damaged PAGES record");
        memcpy(&h, p, sizeof h);
        if ((uint64_t)h.npages * PLAT_WIN_PAGE + sizeof h > len) return fail(r, "damaged PAGES record (%llu pages)", h.npages);
        if (h.addr % PLAT_WIN_PAGE) return fail(r, "damaged PAGES record (page at %#llx)", h.addr);
        if (h.first_blob != r->blobs.size()) return fail(r, "page blobs out of order (%llu, expected %llu)", h.first_blob, r->blobs.size());
        for (uint32_t i = 0; i < h.npages; i++) {
            r->blobs.push_back(Blob{it.chunk_off, it.rec_off, i});
            cap_mem_restore(r->track, h.addr + (uint64_t)i * PLAT_WIN_PAGE, p + sizeof h + (size_t)i * PLAT_WIN_PAGE,
                            PLAT_WIN_PAGE, 0);
            keep_page(r, h.addr + (uint64_t)i * PLAT_WIN_PAGE, p + sizeof h + (size_t)i * PLAT_WIN_PAGE, h.first_blob + i);
        }
        r->fs.mem_bytes += (uint64_t)h.npages * PLAT_WIN_PAGE;
        r->st.mem_bytes += (uint64_t)h.npages * PLAT_WIN_PAGE;
        return 1;
    }
    case CAP_R_REFS: {
        uint64_t n;
        if (len < 8) return fail(r, "damaged REFS record");
        memcpy(&n, p, 8);
        if (n > (len - 8) / sizeof(CapRRef)) return fail(r, "damaged REFS record (%llu refs)", n);
        for (uint64_t i = 0; i < n; i++) {
            CapRRef ref;
            memcpy(&ref, p + 8 + i * sizeof ref, sizeof ref);
            if (ref.addr % PLAT_WIN_PAGE) return fail(r, "damaged REFS record (page at %#llx)", ref.addr);
            const uint8_t *bp = blob_page(r, ref.blob);
            if (!bp) return -1;
            cap_mem_restore(r->track, ref.addr, bp, PLAT_WIN_PAGE, 0);
            keep_page(r, ref.addr, bp, ref.blob);
            r->fs.mem_bytes += PLAT_WIN_PAGE, r->st.mem_bytes += PLAT_WIN_PAGE;
        }
        return 1;
    }
    case CAP_R_ZERO: {
        CapRZero z;
        if (len < sizeof z) return fail(r, "damaged ZERO record");
        memcpy(&z, p, sizeof z);
        if (z.len > cap_m_size() || z.addr < cap_m_base() || z.addr - cap_m_base() > cap_m_size() - z.len ||
            z.addr % PLAT_WIN_PAGE || z.len % PLAT_WIN_PAGE)
            return fail(r, "damaged ZERO record (%#llx+%#llx)", z.addr, z.len);
        cap_mem_restore(r->track, z.addr, nullptr, z.len, 1);
        for (uint64_t a = 0; r->delta_on && a < z.len; a += PLAT_WIN_PAGE) {
            keep_page(r, z.addr + a, nullptr, 0);
            if (z.len - a <= PLAT_WIN_PAGE) break;
        }
        return 1;
    }
    case CAP_R_PDELTA: {
        CapRPages h;
        if (len < sizeof h) return fail(r, "damaged PDELTA record");
        memcpy(&h, p, sizeof h);
        if ((uint64_t)h.npages * PLAT_WIN_PAGE + sizeof h > len) return fail(r, "damaged PDELTA record (%llu pages)", h.npages);
        if (h.addr % PLAT_WIN_PAGE) return fail(r, "damaged PDELTA record (page at %#llx)", h.addr);
        for (uint32_t i = 0; i < h.npages; i++) {
            uint64_t a = h.addr + (uint64_t)i * PLAT_WIN_PAGE;
            uint8_t *base = delta_base(r, a);
            if (!base) return r->err[0] ? -1 : fail(r, "a page delta at %#llx has no page to apply to", a);
            const uint8_t *d = p + sizeof h + (size_t)i * PLAT_WIN_PAGE;
            for (size_t k = 0; k < PLAT_WIN_PAGE; k++) base[k] ^= d[k];
            cap_mem_restore(r->track, a, base, PLAT_WIN_PAGE, 0);
        }
        r->fs.mem_bytes += (uint64_t)h.npages * PLAT_WIN_PAGE;
        r->st.mem_bytes += (uint64_t)h.npages * PLAT_WIN_PAGE;
        return 1;
    }
    case CAP_R_LIVE: {
        uint64_t n;
        if (len < 8) return fail(r, "damaged LIVE record");
        memcpy(&n, p, 8);
        if (n > (len - 8) / sizeof(CapRLive)) return fail(r, "damaged LIVE record (%llu)", n);
        for (uint64_t i = 0; i < n; i++) {
            CapRLive l;
            memcpy(&l, p + 8 + i * sizeof l, sizeof l);
            cap_track_add(r->track, l.addr, l.size, l.type, l.kind);
        }
        return 1;
    }
    case CAP_R_GPUMEM: {
        CapRGpuMem g;
        if (len < sizeof g) return fail(r, "damaged GPUMEM record");
        memcpy(&g, p, sizeof g);
        if (g.len > len - sizeof g) return fail(r, "damaged GPUMEM record");
        if (r->ad.pool_write) {
            r->ad.pool_write(r->ad.self, g.pool, g.offset, p + sizeof g, g.len);
            r->st.gpu_bytes += g.len;
        }
        return 1;
    }
    case CAP_R_GPURES: {
        CapRGpuRes g;
        if (len < sizeof g) return fail(r, "damaged GPURES record");
        memcpy(&g, p, sizeof g);
        uint64_t kp = ((uint64_t)g.key_len + 7u) & ~7ull;
        if (!g.key_len || g.key_len > CG_CAP_RES_KEY_MAX || kp > len - sizeof g || g.len > len - sizeof g - kp ||
            g.total > (1ull << 30) || g.offset > g.total || g.len > g.total - g.offset)
            return fail(r, "damaged GPURES record");
        const uint8_t *key = p + sizeof g, *data = key + kp;
        if (g.offset == 0) {   // a new resource; one left unfinished before it is lost
            if (r->res_open) r->st.res_failed++;
            r->res_key.assign(key, key + g.key_len);
            r->res_data.clear();
            r->res_total = g.total, r->res_got = 0;
            r->res_open = 1;
            if (r->ad.resource_write) r->res_data.reserve(g.total);
        } else if (!r->res_open || r->res_total != g.total || r->res_got != g.offset ||
                   r->res_key.size() != g.key_len || memcmp(r->res_key.data(), key, g.key_len)) {
            return fail(r, "GPURES record out of order (offset %llu)", g.offset);
        }
        if (r->ad.resource_write) r->res_data.insert(r->res_data.end(), data, data + g.len);
        r->res_got += g.len;
        if (r->res_got == r->res_total) {
            r->res_open = 0;
            if (r->ad.resource_write) {
                if (r->ad.resource_write(r->ad.self, r->res_key.data(), (uint32_t)r->res_key.size(), r->res_data.data(),
                                         r->res_total))
                    r->st.res_restored++, r->st.res_bytes += r->res_total;
                else
                    r->st.res_failed++;
            }
            r->res_data.clear();
            r->res_data.shrink_to_fit();
        }
        return 1;
    }
    case CAP_R_JOURNAL:
        r->in_journal = len >= 5 && !memcmp(p, "begin", 5);
        if (len >= 3 && !memcmp(p, "end", 3)) r->delta_on = 1;   // the frames' pages are kept from here (PDELTA)
        return 1;
    case CAP_R_THREAD: case CAP_R_NOTE: case CAP_R_STATS: case CAP_R_IMAGE: case CAP_R_FRAME: case CAP_R_CALL:
    case CAP_R_RET:
        return 0;
    case CAP_R_END:
        r->ended = 1;
        return 1;
    default:
        return 1;   // a newer record type this build does not know: skipped
    }
}

// The next record, taken from the look-ahead queue first. 1, 0 at the end, -1 on damage.
int next_item(CgCapReplay *r, Item *out) {
    if (!r->queue.empty()) {
        *out = std::move(r->queue.front());
        r->queue.pop_front();
        return 1;
    }
    CapRec rec;
    int got = cap_r_next(r->rd, &rec);
    if (got <= 0) {
        if (got < 0) snprintf(r->err, sizeof r->err, "%s", cap_r_error(r->rd) ? cap_r_error(r->rd) : "damaged");
        return got;
    }
    out->type = rec.type;
    out->data.assign(rec.p, rec.p + rec.len);
    out->chunk_off = rec.chunk_off, out->rec_off = rec.rec_off;
    out->nested.clear();
    return 1;
}

// After a top-level call: reads ahead to its RET and takes out the calls made inside it (and their RETs).
void collect_nested(CgCapReplay *r, Item &call) {
    CapRCall c;
    memcpy(&c, call.data.data(), sizeof c);
    std::vector<uint64_t> inside{c.seq};
    size_t scanned = 0;
    for (size_t i = 0;; i++) {
        if (i == r->queue.size()) {
            if (scanned > 65536 || r->queue.size() > 65536) return;
            CapRec rec;
            if (cap_r_next(r->rd, &rec) <= 0) return;
            Item it;
            it.type = rec.type;
            it.data.assign(rec.p, rec.p + rec.len);
            it.chunk_off = rec.chunk_off, it.rec_off = rec.rec_off;
            r->queue.push_back(std::move(it));
        }
        scanned++;
        Item &it = r->queue[i];
        if (it.type == CAP_R_RET && it.data.size() >= 8) {
            uint64_t seq;
            memcpy(&seq, it.data.data(), 8);
            if (seq == c.seq) return;
            for (uint64_t s : inside)
                if (s == seq) {
                    call.nested.push_back(std::move(it));
                    r->queue.erase(r->queue.begin() + (long)i--);
                    break;
                }
        } else if (it.type == CAP_R_CALL && it.data.size() >= sizeof(CapRCall)) {
            CapRCall n;
            memcpy(&n, it.data.data(), sizeof n);
            int nested = 0;
            for (uint64_t s : inside) nested |= n.depth && n.parent == s;
            if (nested) {
                inside.push_back(n.seq);
                call.nested.push_back(std::move(it));
                r->queue.erase(r->queue.begin() + (long)i--);
            }
        } else if (it.type == CAP_R_FRAME || it.type == CAP_R_END) {
            return;
        }
    }
}

void finish_image(CgCapReplay *r, const Item &it) {
    CapRImage h;
    if (it.data.size() < sizeof h) return;
    memcpy(&h, it.data.data(), sizeof h);
    if ((uint64_t)h.stride * h.height + sizeof h > it.data.size() || !r->have_image) return;
    CgCapImage a = {r->img_w, r->img_h, r->img_w * 4, CG_CAP_IMG_RGBA8, r->image.data()};
    std::vector<uint8_t> orig;
    CgCapImage b = {h.width, h.height, h.stride, h.format, it.data.data() + sizeof h};
    if (!cap_image_fits(&b)) return;
    if (h.format == CG_CAP_IMG_BGRA8) {
        orig.assign(it.data.begin() + sizeof h, it.data.end());
        for (size_t i = 0; i + 3 < orig.size(); i += 4) {
            uint8_t t = orig[i];
            orig[i] = orig[i + 2], orig[i + 2] = t;
        }
        b.pixels = orig.data(), b.format = CG_CAP_IMG_RGBA8;
    }
    CgCapDiff d;
    if (cg_cap_image_diff(&a, &b, r->cfg.threshold ? r->cfg.threshold : 2, &d)) {
        r->fs.has_diff = 1;
        r->fs.diff_pixels = d.over, r->fs.diff_max = d.max, r->fs.diff_mean = d.mean;
    }
}

void dump_image(CgCapReplay *r, uint64_t frame) {
    if (!r->cfg.out_dir || !r->cfg.dump || !r->have_image) return;
    char path[1200];
    const char *tag = r->cfg.tag ? r->cfg.tag : (r->ad.name ? r->ad.name : "replay");
    CgCapImage img = {r->img_w, r->img_h, r->img_w * 4, CG_CAP_IMG_RGBA8, r->image.data()};
    if (r->cfg.dump == CG_CAP_DUMP_PNG) {
        snprintf(path, sizeof path, "%s/%s-f%04llu.png", r->cfg.out_dir, tag, (unsigned long long)frame);
        cg_cap_png_write(path, &img);
    } else {
        snprintf(path, sizeof path, "%s/%s-f%04llu.rgba", r->cfg.out_dir, tag, (unsigned long long)frame);
        FILE *f = fopen(path, "wb");
        if (f) {
            uint32_t hdr[2] = {r->img_w, r->img_h};   // width, height, then RGBA rows
            fwrite(hdr, 1, sizeof hdr, f);
            fwrite(r->image.data(), 1, r->image.size(), f);
            fclose(f);
        }
    }
}

// ---- per-thread replay: one frame's items, a worker per recorded thread, edges from the recorded order
struct PtItem {
    Item it;
    uint16_t tid;
    uint8_t serial;
    uint64_t wait;   // items [0, wait) must be done first
};
struct Pt {
    CgCapReplay *r;
    std::vector<PtItem> items;
    std::vector<uint8_t> done;
    uint64_t prefix = 0;
    PlatMutex m = PLAT_MUTEX_INIT;
    PlatCond c = {0};
    int fast;
};
struct PtWorker {
    Pt *pt;
    std::vector<uint16_t> tids;   // the recorded threads whose items this worker runs, in the recorded order
};

int pt_free_call(CgCapReplay *r, const Item &it) {
    CapRCall c;
    memcpy(&c, it.data.data(), sizeof c);
    if (c.proc >= r->procs.size()) return 0;
    const ProcMap &pm = r->procs[c.proc];
    const CapSig *s = pm.sig != UINT32_MAX ? cap_sig(pm.sig) : nullptr;
    if (!s || (s->p->flags & CG_CAP_F_RAW)) return 0;
    if (s->p->cls != CG_CAP_C_CMD && s->p->cls != CG_CAP_C_GET) return 0;
    for (int i = 0; i < s->p->nargs && i < CAP_MAX_ARGS; i++)
        if (s->args[i].kind == CG_CAP_A_HANDLE || (s->args[i].kind == CG_CAP_A_IN && s->args[i].type >= CG_CAP_E_HCMD) ||
            s->args[i].kind == CG_CAP_A_CALLBACK)
            return 0;
    return 1;
}

// Serial items run alone (everything before them is done and everything after waits); free ones (command buffer
// calls and getters of different threads between two serial items) run together, exec_call locking around the
// shared maps.
void pt_run(Pt *pt, uint64_t i) {
    PtItem &x = pt->items[i];
    plat_mutex_lock(&pt->m);
    while (pt->prefix < x.wait) plat_cond_wait(&pt->c, &pt->m);
    plat_mutex_unlock(&pt->m);
    CgCapReplay *r = pt->r;
    // Only serial items set the error, and this item waited for those before it: after one, nothing more runs.
    if (r->err[0]) {
    } else if (x.it.type == CAP_R_CALL) {
        exec_call(r, x.it, pt->fast);
    } else if (x.it.type == CAP_R_RET) {
        plat_mutex_lock(&r->lock);
        exec_ret(r, x.it.data.data(), (uint32_t)x.it.data.size());
        plat_mutex_unlock(&r->lock);
    } else {
        exec_state(r, x.it);
    }
    plat_mutex_lock(&pt->m);
    pt->done[i] = 1;
    while (pt->prefix < pt->done.size() && pt->done[pt->prefix]) pt->prefix++;
    plat_cond_broadcast(&pt->c);
    plat_mutex_unlock(&pt->m);
}

void pt_worker(void *arg) {
    PtWorker *w = (PtWorker *)arg;
    for (uint64_t i = 0; i < w->pt->items.size(); i++)
        for (uint16_t t : w->tids)
            if (w->pt->items[i].tid == t) {
                pt_run(w->pt, i);
                break;
            }
}

}   // namespace

// ---- public interface
CgCapReplay *cg_cap_replay_open(const CgCapReplayConfig *cfg, const CgCapAdapter *a, const char **why) {
    static thread_local char msg[512];
    if (!cfg || !cfg->path || !a || !a->call) {
        if (why) *why = "no capture path or no adapter call";
        return nullptr;
    }
    if (!a->mem && !plat_win_base() && !plat_win_init(why)) return nullptr;
    cap_mem_use(a->mem);
    const char *rwhy = nullptr;
    CapReader *rd = cap_r_open(cfg->path, cfg->salvage ? CAP_RD_SALVAGE : 0, &rwhy);
    if (!rd) {
        snprintf(msg, sizeof msg, "%s: %s", cfg->path, rwhy ? rwhy : "cannot read");
        if (why) *why = msg;
        return nullptr;
    }
    CgCapReplay *r = new CgCapReplay;
    r->cfg = *cfg;
    r->ad = *a;
    r->rd = rd;
    r->track = cap_track_new();
    // The first record must be the capture's META (and its window must be this process's).
    CapRec rec;
    int got = cap_r_next(rd, &rec);
    if (got <= 0 || rec.type != CAP_R_META) {
        snprintf(msg, sizeof msg, "%s: %s", cfg->path, got < 0 ? cap_r_error(rd) : "no META record first");
        if (why) *why = msg;
        cg_cap_replay_close(r);
        return nullptr;
    }
    Item it;
    it.type = rec.type;
    it.data.assign(rec.p, rec.p + rec.len);
    it.data.push_back(0);
    if (exec_state(r, it) < 0) {
        snprintf(msg, sizeof msg, "%s", r->err);
        if (why) *why = msg;
        cg_cap_replay_close(r);
        return nullptr;
    }
    return r;
}

const char *cg_cap_replay_error(CgCapReplay *r) { return r->err[0] ? r->err : nullptr; }

static int replay_frame_pt(CgCapReplay *r, CgCapFrameStats *st, int fast);

int cg_cap_replay_frame(CgCapReplay *r, CgCapFrameStats *st) {
    if (r->ended || r->err[0]) return r->err[0] ? -1 : 0;
    for (;;) {
        int fast = r->frame < r->cfg.first_frame;
        if (r->cfg.frames && r->frame >= r->cfg.first_frame + r->cfg.frames) return 0;
        memset(&r->fs, 0, sizeof r->fs);
        r->fs.frame = r->frame;
        r->have_image = 0;
        int got;
        if (r->cfg.per_thread && !r->in_journal) {
            got = replay_frame_pt(r, st, fast);
        } else {
            got = 0;
            Item it;
            for (;;) {
                int n = next_item(r, &it);
                if (n < 0) return -1;
                if (n == 0) break;
                r->st.records++;
                if (it.type == CAP_R_CALL) {
                    CapRCall c;
                    if (it.data.size() < sizeof c) return fail(r, "damaged CALL record");
                    memcpy(&c, it.data.data(), sizeof c);
                    if (!c.depth) collect_nested(r, it);
                    exec_call(r, it, fast);
                } else if (it.type == CAP_R_RET) {
                    exec_ret(r, it.data.data(), (uint32_t)it.data.size());
                } else if (it.type == CAP_R_IMAGE) {
                    if (!fast) finish_image(r, it);
                } else if (it.type == CAP_R_FRAME) {
                    got = 1;
                    break;
                } else if (exec_state(r, it) < 0) {
                    return -1;
                }
                if (r->ended) break;
                if (r->err[0]) return -1;
            }
        }
        if (got < 0) return -1;
        if (!got) {
            if (r->ad.finish) r->ad.finish(r->ad.self);
            return 0;
        }
        uint64_t f = r->frame++;
        if (fast) continue;
        r->fs.frame = f;
        r->fs.has_image = r->have_image;
        r->st.frames++;
        dump_image(r, f);
        if (st) *st = r->fs;
        return 1;
    }
}

static int replay_frame_pt(CgCapReplay *r, CgCapFrameStats *st, int fast) {
    (void)st;
    Pt pt;
    pt.r = r, pt.fast = fast;
    plat_cond_init(&pt.c);
    int got = 0;
    uint64_t last_serial_end = 0;
    std::vector<uint16_t> tids;
    for (;;) {
        Item it;
        int n = next_item(r, &it);
        if (n < 0) return -1;
        if (n == 0) break;
        r->st.records++;
        if (it.type == CAP_R_FRAME) {
            got = 1;
            break;
        }
        if (it.type == CAP_R_IMAGE) {   // compared after the frame's calls ran
            pt.items.push_back(PtItem{std::move(it), 0, 2, 0});
            continue;
        }
        PtItem x;
        x.tid = 0, x.serial = 1;
        if (it.type == CAP_R_CALL && it.data.size() >= sizeof(CapRCall)) {
            CapRCall c;
            memcpy(&c, it.data.data(), sizeof c);
            x.tid = c.tid;
            x.serial = !pt_free_call(r, it);
            r->call_tid[c.seq] = CgCapReplay::CallInfo{c.tid, x.serial};
        } else if (it.type == CAP_R_RET && it.data.size() >= 8) {
            uint64_t seq;
            memcpy(&seq, it.data.data(), 8);
            auto f = r->call_tid.find(seq);
            x.tid = f != r->call_tid.end() ? f->second.tid : 0;
            x.serial = f != r->call_tid.end() ? f->second.serial : 1;
            if (f != r->call_tid.end()) r->call_tid.erase(f);
        }
        uint64_t idx = pt.items.size();
        x.wait = x.serial ? idx : last_serial_end;
        if (x.serial) last_serial_end = idx + 1;
        x.it = std::move(it);
        pt.items.push_back(std::move(x));
        int known = 0;
        for (uint16_t t : tids) known |= t == pt.items.back().tid;
        if (!known) tids.push_back(pt.items.back().tid);
        if (r->ended) break;
    }
    // Images: compared once everything before them ran (they are not executed by workers).
    std::vector<Item> images;
    std::vector<PtItem> items;
    for (PtItem &x : pt.items)
        if (x.serial == 2) images.push_back(std::move(x.it));
        else items.push_back(std::move(x));
    // Indexes moved: recompute the edges over the items left.
    last_serial_end = 0;
    for (uint64_t i = 0; i < items.size(); i++) {
        items[i].wait = items[i].serial ? i : last_serial_end;
        if (items[i].serial) last_serial_end = i + 1;
    }
    pt.items.swap(items);
    pt.done.assign(pt.items.size(), 0);
    // A worker per recorded thread; the recorded threads no OS thread could be made for go to this one's worker.
    std::vector<PtWorker> ws(tids.size());
    std::vector<PlatThread *> th(tids.size(), nullptr);
    r->pt_mode = 1;
    for (size_t i = 0; i < tids.size(); i++) {
        ws[i].pt = &pt;
        if (!i) {
            ws[0].tids.push_back(tids[0]);
            continue;
        }
        ws[i].tids.push_back(tids[i]);
        if (!(th[i] = plat_thread_new(pt_worker, &ws[i], "cap replay"))) {
            ws[i].tids.clear();
            ws[0].tids.push_back(tids[i]);
        }
    }
    if (!tids.empty()) pt_worker(&ws[0]);
    for (size_t i = 1; i < tids.size(); i++)
        if (th[i]) plat_thread_join(th[i]);
    r->pt_mode = 0;
    for (Item &im : images)
        if (!fast) finish_image(r, im);
    return r->err[0] ? -1 : got;
}

void cg_cap_replay_stats(CgCapReplay *r, CgCapReplayStats *s) { *s = r->st; }

void cg_cap_replay_close(CgCapReplay *r) {
    if (!r) return;
    cap_r_close(r->rd);
    cap_track_free(r->track);
    for (void *m : r->scratch) free(m);
    delete r;
}
