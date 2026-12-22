// SPDX-License-Identifier: GPL-3.0-or-later
// The recorder (cradlegfx/cap.h): thunks around the renderer's procs, the journal from start-up, and while a capture
// runs every call, its inputs and outputs, the guest memory changes before each sync point, the presented images.
// One lock covers the capture and the journal; calls the journal ignores take no lock outside a capture.
#include <stdlib.h>

#include <algorithm>
#include <array>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "cap_int.h"
#include "cap_journal.h"
#include "cradlegfx/version.h"

namespace {

constexpr uint32_t MAX_SLOTS = 1536;
constexpr uint64_t PAGE = PLAT_WIN_PAGE;
constexpr uint64_t CHUNK_PAGES = 512;                // page hashes are kept per 2 MiB
constexpr uint32_t BATCH_PAGES = 256;                // pages per PAGES record
constexpr size_t PREV_MAX = CAP_PREV_PAGES;          // pages kept for PDELTA (512 MiB)

struct Slot {
    uint32_t sig;
    void *fn, *user;
    uint64_t addr;
    char name[96];
};

struct HashKey {
    size_t operator()(const CapHash &h) const { return (size_t)(h.a ^ (h.b * 0x9e3779b97f4a7c15ull)); }
};
struct HashEq {
    bool operator()(const CapHash &x, const CapHash &y) const { return cap_hash_eq(x, y); }
};

struct Run {
    uint64_t addr, end;
    int state, prot;
};

enum { M_OFF, M_ARMED, M_PENDING, M_CAPTURING };

struct Rec {
    CgCapRecHost host{};
    CgCapRecConfig cfg{};
    int mode = M_OFF, last = CG_CAP_REC_OFF;
    char error[256] = "";
    PlatMutex lock = PLAT_MUTEX_INIT;
    Slot slots[MAX_SLOTS];
    uint32_t nslots = 0;
    CapJournal *journal = nullptr;
    uint64_t seq = 0;
    uint16_t ntids = 0;
    // the capture
    char path[1024] = "";
    uint32_t frames_req = 0;
    uint64_t frames_done = 0;
    CapWriter *w = nullptr;
    CapTrack *track = nullptr;
    std::vector<CapHash *> hashes;                   // per 2 MiB of the window: CHUNK_PAGES page hashes, {0,0} unknown
    std::unordered_map<CapHash, uint64_t, HashKey, HashEq> blobs;
    uint64_t nblobs = 0;
    std::vector<Run> runs;
    uint64_t walk_gen = 0;                           // the memory's generation at the last walk
    int walked = 0;
    std::vector<uint8_t> sig_emitted;
    std::vector<uint8_t> tid_emitted;
    std::vector<uint8_t> gpu_buf;                    // CAP_R_GPUMEM and CAP_R_GPURES records collected during flush_gpu
    int collecting_gpu = 0;
    // The gate around a capture's start (start_gated): while it is up, calls of other threads that may change NVN or
    // GPU state wait before they run, and the starting thread waits until those already running have returned, so
    // that no submission falls between the GPU snapshot and the capture's first record.
    int gate = 0;
    uint16_t gate_tid = 0;
    uint64_t inflight = 0;                           // gated calls running now (atomic)
    PlatCond gate_cond{};
    uint64_t t0 = 0;
    CgCapRecStats st{};
    // staging for the memory records of one sync
    std::vector<uint8_t> batch;
    uint64_t batch_addr = 0;
    uint32_t batch_n = 0;
    std::vector<CapRRef> refs;
    uint64_t zero_lo = 0, zero_hi = 0;
    // pages stored during the frames, as the file has them: a later change of such a page goes as its XOR with them
    // (PDELTA: the uniform and vertex pages a game rewrites every frame differ in a few bytes)
    int delta_on = 0;
    std::unordered_map<uint64_t, uint32_t> prev;     // page address -> slot in prev_mem
    std::vector<uint8_t> prev_mem;
    std::vector<uint8_t> dbatch;                     // the open PDELTA record's pages
    uint64_t dbatch_addr = 0;
    uint32_t dbatch_n = 0;
    std::vector<uint64_t> pagebuf;
    // the scope (CG_CAP_SCOPE_READ): what mem_sync follows
    int scope_read = 0, scope_built = 0, scope_stale = 0;
    uint64_t scope_gen = 0;
    std::vector<std::pair<uint64_t, uint64_t>> scope, scope_new;
    std::unordered_set<uint64_t> defer_pages;
    std::vector<uint64_t> unsized_by_sig;            // captured calls with an unsized pointer, per proc
};

Rec *R;
thread_local uint16_t t_tid;
thread_local uint8_t t_depth;
thread_local uint64_t t_inflight;                    // this thread's gated calls running (callbacks nest them)
thread_local uint64_t t_parent[64];

// ---- writing helpers (lock held)
void fail(const char *why) {
    if (R->mode != M_CAPTURING && R->mode != M_PENDING) return;
    snprintf(R->error, sizeof R->error, "%s", why);
    if (R->w) {
        cap_w_close(R->w);
        R->w = nullptr;
    }
    R->mode = M_ARMED;
    R->last = CG_CAP_REC_FAILED;
}

void put(uint16_t type, const void *a, size_t na, const void *b = nullptr, size_t nb = 0) {
    if (!R->w) return;
    if (!cap_w_put(R->w, type, a, na, b, nb) || cap_w_failed(R->w)) fail("cannot write the capture (disk full?)");
}

void put_text(uint16_t type, const char *text) { put(type, text, strlen(text) + 1); }

uint16_t tid_of() {
    if (!t_tid) t_tid = __atomic_add_fetch(&R->ntids, (uint16_t)1, __ATOMIC_RELAXED);
    return t_tid;
}

void emit_thread(uint16_t tid) {
    if (tid < R->tid_emitted.size() && R->tid_emitted[tid]) return;
    if (tid >= R->tid_emitted.size()) R->tid_emitted.resize(tid + 64u);
    R->tid_emitted[tid] = 1;
    CapRThread t = {tid, 0, tid == t_tid ? plat_thread_id() : 0};   // journal entries may name other threads
    char name[32];
    snprintf(name, sizeof name, "thread %u", tid);
    put(CAP_R_THREAD, &t, sizeof t, name, strlen(name) + 1);
}

void emit_proc(uint32_t sig) {
    if (sig < R->sig_emitted.size() && R->sig_emitted[sig]) return;
    if (sig >= R->sig_emitted.size()) R->sig_emitted.resize(sig + 256u);
    R->sig_emitted[sig] = 1;
    const CapSig *s = cap_sig(sig);
    CapRProc p = {sig, s->p->flags};
    put(CAP_R_PROC, &p, sizeof p, s->p->name, strlen(s->p->name) + 1);
}

// ---- inputs and outputs of a call
struct Bufs {
    CapInput in[CAP_MAX_ARGS];
    int n = 0;
    std::vector<uint8_t> data;
};

// Reads the guest memory the pointer arguments of kind IN, STR, OBJARR (out: OUT) name.
void read_bufs(const CapSig *s, const CgCapRegs *r, int out, Bufs *b) {
    b->n = 0;
    if (s->p->flags & CG_CAP_F_RAW) return;
    size_t sizes[CAP_MAX_ARGS] = {0}, total = 0;
    for (int i = 0; i < s->p->nargs && i < CAP_MAX_ARGS; i++) {
        uint8_t k = s->args[i].kind;
        int want = out ? k == CG_CAP_A_OUT : (k == CG_CAP_A_IN || k == CG_CAP_A_STR || k == CG_CAP_A_OBJARR);
        if (want && cap_arg_value(s, i, r)) total += sizes[i] = (size_t)cap_arg_bytes(s, i, r);
        // a builder or state object read by the call (not the one it acts on): its bytes (CAP_IN_OBJSTATE)
        if (!out && i > 0 && k == CG_CAP_A_OBJ && cap_obj_state_type(s->args[i].type) && cap_arg_value(s, i, r))
            total += sizes[i] = cap_obj_type(s->args[i].type)->size;
    }
    if (!total) return;
    b->data.resize(total);
    size_t at = 0;
    for (int i = 0; i < s->p->nargs && i < CAP_MAX_ARGS; i++) {
        if (!sizes[i]) continue;
        uint64_t addr = cap_arg_value(s, i, r);
        if (!cap_m_read(&b->data[at], addr, sizes[i])) continue;   // not guest memory: the value alone is kept
        uint8_t arg = (uint8_t)(i | (s->args[i].kind == CG_CAP_A_OBJ ? CAP_IN_OBJSTATE : 0));
        b->in[b->n++] = CapInput{arg, (uint32_t)sizes[i], addr, nullptr};
        at += sizes[i];
    }
    // The builders and state objects an object array names (SetRenderTargets' texture views): each one's bytes, as for
    // an object argument (CAP_IN_OBJSTATE, at the element's address). Their memory is kept out of the capture like any
    // object's: without them a replay bound its targets through views of zeros (Orbitals' G-buffer normals were black).
    for (int k = 0, nin = b->n; !out && k < nin; k++) {
        int i = b->in[k].arg;
        if (i >= s->p->nargs || s->args[i].kind != CG_CAP_A_OBJARR || !cap_obj_state_type(s->args[i].type)) continue;
        uint32_t size = cap_obj_type(s->args[i].type)->size;
        size_t off = 0;
        for (int q = 0; q < k; q++) off += b->in[q].len;
        for (uint32_t e = 0; e + 8 <= b->in[k].len && b->n < CAP_MAX_ARGS; e += 8) {
            uint64_t el;
            memcpy(&el, &b->data[off + e], 8);
            if (!el) continue;
            b->data.resize(at + size);
            if (!cap_m_read(&b->data[at], el, size)) continue;
            b->in[b->n++] = CapInput{(uint8_t)(i | CAP_IN_OBJSTATE), size, el, nullptr};
            at += size;
        }
    }
    // The control sections the stages of a shader list point to (NVNshaderData.control, at 8): read by the call, in
    // CPU memory no pool holds (CAP_IN_PTRDATA). And each stage's code (NVNshaderData.data, at 0, up to the code
    // area's end its control section gives): it is in a pool, but a capture that starts later finds that memory as it
    // is then, which need not be the code any more (a renderer's write-back of an image it kept from a texture the game
    // let go, over memory the game gave to shader code since): the replay's renderer takes the code as the call had it.
    for (int k = 0, nin = b->n; !out && k < nin; k++) {
        int i = b->in[k].arg;
        if (i >= s->p->nargs || s->args[i].kind != CG_CAP_A_IN || s->args[i].type != CG_CAP_E_SHADERDATA) continue;
        uint32_t stride = s->args[i].size ? s->args[i].size : 16;
        size_t off = 0;
        for (int q = 0; q < k; q++) off += b->in[q].len;
        for (uint32_t e = 0; e + 16 <= b->in[k].len && b->n < CAP_MAX_ARGS; e += stride) {
            uint64_t ctl;
            memcpy(&ctl, &b->data[off + e + 8], 8);
            uint64_t n = ctl ? cap_shader_control_size(ctl) : 0;
            if (!n) continue;
            b->data.resize(at + n);
            if (!cap_m_read(&b->data[at], ctl, n)) continue;
            b->in[b->n++] = CapInput{(uint8_t)(i | CAP_IN_PTRDATA), (uint32_t)n, ctl, nullptr};
            uint64_t code, cn = cap_shader_code_size(&b->data[at], n);
            at += n;
            memcpy(&code, &b->data[off + e], 8);
            if (!code || !cn || b->n >= CAP_MAX_ARGS) continue;
            b->data.resize(at + cn);
            if (!cap_m_read(&b->data[at], code, cn)) continue;
            b->in[b->n++] = CapInput{(uint8_t)(i | CAP_IN_PTRDATA), (uint32_t)cn, code, nullptr};
            at += cn;
        }
    }
    at = 0;
    for (int i = 0; i < b->n; i++) b->in[i].bytes = &b->data[at], at += b->in[i].len;
}

size_t bufs_bytes(const Bufs *b) {
    size_t n = 0;
    for (int i = 0; i < b->n; i++) n += sizeof(CapRBuf) + ((b->in[i].len + 7u) & ~7u);
    return n;
}

uint8_t *put_bufs(uint8_t *p, const Bufs *b) {
    for (int i = 0; i < b->n; i++) {
        CapRBuf h = {b->in[i].arg, {0, 0, 0}, b->in[i].len, b->in[i].addr};
        memcpy(p, &h, sizeof h);
        p += sizeof h;
        memcpy(p, b->in[i].bytes, b->in[i].len);
        size_t pad = ((b->in[i].len + 7u) & ~7u) - b->in[i].len;
        memset(p + b->in[i].len, 0, pad);
        p += b->in[i].len + pad;
    }
    return p;
}

void put_call(uint32_t sig, const CgCapRegs *r, const CapInput *in, int nin, uint64_t seq, uint64_t parent,
              uint16_t tid, uint8_t depth, uint8_t flags) {
    const CapSig *s = cap_sig(sig);
    emit_proc(sig);
    emit_thread(tid);
    Bufs b;
    b.n = nin;
    for (int i = 0; i < nin; i++) b.in[i] = in[i];
    CapRCall c;
    memset(&c, 0, sizeof c);
    c.seq = seq, c.parent = parent, c.t_ns = plat_now_ns() - R->t0, c.proc = sig, c.tid = tid, c.depth = depth;
    c.flags = flags | ((s->p->flags & CG_CAP_F_RAW) ? CAP_CALL_RAW : 0);
    c.nx = s->nx, c.nv = s->nv, c.nin = (uint8_t)nin;
    size_t len = sizeof c + 8u * c.nx + 16u * c.nv + bufs_bytes(&b);
    uint8_t *p = R->w ? (uint8_t *)cap_w_rec(R->w, CAP_R_CALL, (uint32_t)len) : nullptr;
    if (!p) {
        fail("cannot write the capture (disk full?)");
        return;
    }
    memcpy(p, &c, sizeof c);
    p += sizeof c;
    memcpy(p, r->x, 8u * c.nx), p += 8u * c.nx;
    memcpy(p, r->v, 16u * c.nv), p += 16u * c.nv;
    put_bufs(p, &b);
}

void put_ret(uint64_t seq, uint64_t dur, const CgCapRegs *after, const Bufs *out) {
    CapRRet rr;
    memset(&rr, 0, sizeof rr);
    rr.seq = seq, rr.dur_ns = dur, rr.x0 = after->x[0];
    memcpy(rr.v0, after->v[0], 16);
    rr.nout = (uint8_t)(out ? out->n : 0);
    size_t len = sizeof rr + (out ? bufs_bytes(out) : 0);
    uint8_t *p = R->w ? (uint8_t *)cap_w_rec(R->w, CAP_R_RET, (uint32_t)len) : nullptr;
    if (!p) {
        fail("cannot write the capture (disk full?)");
        return;
    }
    memcpy(p, &rr, sizeof rr);
    if (out) put_bufs(p + sizeof rr, out);
}

// ---- guest memory (lock held)
CapHash *hash_slot(uint64_t addr) {
    uint64_t idx = (addr - cap_m_base()) / PAGE, c = idx / CHUNK_PAGES;
    if (c >= R->hashes.size()) return nullptr;
    if (!R->hashes[c]) R->hashes[c] = (CapHash *)calloc(CHUNK_PAGES, sizeof(CapHash));
    return R->hashes[c] ? &R->hashes[c][idx % CHUNK_PAGES] : nullptr;
}

void flush_batch() {
    if (!R->batch_n) return;
    CapRPages h = {R->batch_addr, R->batch_n, 0, R->nblobs};
    put(CAP_R_PAGES, &h, sizeof h, R->batch.data(), (size_t)R->batch_n * PAGE);
    R->nblobs += R->batch_n;
    R->batch_n = 0;
}
void flush_delta() {
    if (!R->dbatch_n) return;
    CapRPages h = {R->dbatch_addr, R->dbatch_n, 0, 0};
    put(CAP_R_PDELTA, &h, sizeof h, R->dbatch.data(), (size_t)R->dbatch_n * PAGE);
    R->dbatch_n = 0;
}
void flush_refs() {
    if (R->refs.empty()) return;
    uint64_t n = R->refs.size();
    put(CAP_R_REFS, &n, 8, R->refs.data(), R->refs.size() * sizeof(CapRRef));
    R->refs.clear();
}
void flush_zero() {
    if (R->zero_hi == R->zero_lo) return;
    CapRZero z = {R->zero_lo, R->zero_hi - R->zero_lo};
    put(CAP_R_ZERO, &z, sizeof z);
    R->zero_lo = R->zero_hi = 0;
}
void flush_mem() {
    flush_delta();
    flush_batch();
    flush_refs();
    flush_zero();
}

// One page as it is now (buf: its bytes, tracked ranges zeroed): recorded when its hash differs from the last one
// recorded. Returns 1 when it was.
// The last version of the page at a the file holds, once the frames run; NULL when not kept. keep: make room for it.
uint8_t *prev_page(uint64_t a, int keep) {
    auto it = R->prev.find(a);
    if (it != R->prev.end()) return &R->prev_mem[(size_t)it->second * PAGE];
    if (!keep || R->prev.size() >= PREV_MAX) return nullptr;
    uint32_t slot = (uint32_t)R->prev.size();
    R->prev.emplace(a, slot);
    if (R->prev_mem.size() < (size_t)(slot + 1) * PAGE) R->prev_mem.resize(std::max<size_t>((size_t)(slot + 1) * PAGE, R->prev_mem.size() * 2));
    return &R->prev_mem[(size_t)slot * PAGE];
}

// One page as it is now (buf: its bytes, tracked ranges zeroed): recorded when its hash differs from the last one
// recorded. Returns 1 when it was.
int page_have(uint64_t a, const uint8_t *buf, int silent) {
    CapHash *slot = hash_slot(a);
    if (!slot) return 0;
    CapHash h = cap_hash_page(buf);
    R->st.hash_bytes += PAGE;
    if (cap_hash_eq(h, *slot)) return 0;
    *slot = h;
    if (silent) return 0;
    uint8_t *prev = R->delta_on ? prev_page(a, 0) : nullptr;
    if (cap_hash_eq(h, cap_zero_hash)) {
        if (R->zero_hi != a) flush_zero(), R->zero_lo = a;
        R->zero_hi = a + PAGE;
        R->st.pages_zero++;
        if (R->delta_on && (prev || (prev = prev_page(a, 1)))) memset(prev, 0, PAGE);
        return 1;
    }
    auto it = R->blobs.find(h);
    if (it != R->blobs.end()) {
        R->refs.push_back(CapRRef{a, it->second});
        R->st.pages_dedup++;
        if (R->refs.size() >= 4096) flush_batch(), flush_refs();   // a ref may name a page of the open batch
        if (R->delta_on && (prev || (prev = prev_page(a, 1)))) memcpy(prev, buf, PAGE);
        return 1;
    }
    if (prev) {   // the change against the version the replay has
        if (R->dbatch_n && (R->dbatch_addr + (uint64_t)R->dbatch_n * PAGE != a || R->dbatch_n == BATCH_PAGES)) flush_delta();
        if (!R->dbatch_n) R->dbatch_addr = a;
        R->dbatch.resize((size_t)BATCH_PAGES * PAGE);
        uint64_t *d = (uint64_t *)(void *)&R->dbatch[(size_t)R->dbatch_n * PAGE];
        const uint64_t *x = (const uint64_t *)(const void *)buf, *y = (const uint64_t *)(const void *)prev;
        for (size_t i = 0; i < PAGE / 8; i++) d[i] = x[i] ^ y[i];
        R->dbatch_n++;
        R->st.pages_delta++;
        memcpy(prev, buf, PAGE);
        return 1;
    }
    if (R->batch_n && (R->batch_addr + (uint64_t)R->batch_n * PAGE != a || R->batch_n == BATCH_PAGES)) flush_batch();
    if (!R->batch_n) R->batch_addr = a;
    R->batch.resize((size_t)BATCH_PAGES * PAGE);
    memcpy(&R->batch[(size_t)R->batch_n * PAGE], buf, PAGE);
    R->blobs.emplace(h, R->nblobs + R->batch_n);
    R->batch_n++;
    R->st.pages++;
    if (R->delta_on && (prev = prev_page(a, 1))) memcpy(prev, buf, PAGE);
    return 1;
}

int page_now(uint64_t a, int silent) {
    uint8_t buf[PAGE];
    if (!cap_mem_read_masked(R->track, a, buf)) return 0;
    return page_have(a, buf, silent);
}

// Every page of [a, e), read 64 at a time (one window read instead of 64: half the cost of a scan).
uint64_t pages_all(uint64_t a, uint64_t e) {
    constexpr uint64_t N = 64;
    static thread_local std::vector<uint8_t> big;
    big.resize(N * PAGE);
    uint64_t n = 0;
    for (uint64_t p = a; p < e; p += N * PAGE) {
        uint64_t k = (e - p) / PAGE < N ? (e - p) / PAGE : N;
        if (cap_m_read(big.data(), p, k * PAGE)) {
            for (uint64_t i = 0; i < k; i++) {
                cap_mem_mask(R->track, p + i * PAGE, &big[i * PAGE]);
                n += page_have(p + i * PAGE, &big[i * PAGE], 0);
            }
        } else {
            for (uint64_t i = 0; i < k; i++) n += page_now(p + i * PAGE, 0);
        }
    }
    return n;
}

// The window's page states now, as runs, and a REGION record for each run that differs from the last walk's (a
// replay only ever adds memory, so runs that became free need no record). Pages that stopped being committed lose
// their hash, so that they are recorded again (as zeros) when committed again.
void walk_regions() {
    if (cap_m->generation) {   // nothing was committed, decommitted or protected since the last walk
        uint64_t g = cap_m->generation();
        if (R->walked && g == R->walk_gen) return;
        R->walk_gen = g, R->walked = 1;
    }
    std::vector<Run> now;
    uint64_t base = cap_m_base(), end = base + cap_m_size();
    for (uint64_t a = base, e; a < end; a = e) {
        int prot = 0;
        int st = cap_m_state(a, &prot, &e);
        if (e <= a) e = a + PAGE;
        if (st != PLAT_WIN_FREE) now.push_back(Run{a, e, st, prot});
    }
    size_t k = 0;
    for (const Run &r : now) {
        while (k < R->runs.size() && R->runs[k].addr < r.addr) k++;
        const Run *o = k < R->runs.size() ? &R->runs[k] : nullptr;
        if (!o || o->addr != r.addr || o->end != r.end || o->state != r.state || o->prot != r.prot) {
            CapRRegion x = {r.addr, r.end - r.addr, (uint32_t)r.state, (uint32_t)r.prot};
            put(CAP_R_REGION, &x, sizeof x);
        }
    }
    for (const Run &g : R->runs) {
        if (g.state != PLAT_WIN_COMMITTED) continue;
        for (uint64_t a = g.addr; a < g.end;) {
            uint64_t e;
            int st = cap_m_state(a, nullptr, &e);
            if (e <= a || e > g.end) e = g.end;
            if (st != PLAT_WIN_COMMITTED)
                for (uint64_t p = a; p < e; p += PAGE) {
                    uint64_t idx = (p - base) / PAGE, c = idx / CHUNK_PAGES;
                    if (c < R->hashes.size() && R->hashes[c]) R->hashes[c][idx % CHUNK_PAGES] = CapHash{0, 0};
                }
            a = e;
        }
    }
    R->runs.swap(now);
}

// ---- what the recorder follows (README "Memory"): with CG_CAP_SCOPE_ALL every committed page, with
// CG_CAP_SCOPE_READ only what a replay's renderer can read of guest memory after the call that names it: the storage
// of the memory pools alive and the arrays of deferred binds (the CG_CAP_A_DEFER arguments of the captured calls and
// of the journal's). Everything else a call reads is recorded with the call (its inputs).
typedef std::pair<uint64_t, uint64_t> Span;

void scope_pool_cb(void *u, uint64_t addr, uint64_t size) {
    std::vector<Span> *v = (std::vector<Span> *)u;
    if (size) v->push_back(Span{addr & ~(PAGE - 1), (addr + size + PAGE - 1) & ~(PAGE - 1)});
}

// A pointer argument the table has no size for, which the call or the renderer may read: not a getter's (its
// pointers are outputs), not memory the driver takes over or a pool's storage (own and storage rules).
int unsized_ptr(const CapSig *s, const CgCapRegs *r) {
    if ((s->p->flags & CG_CAP_F_RAW) || s->p->cls == CG_CAP_C_GET) return 0;
    const CapOwn *o = &s->p->own;
    for (int i = 0; i < s->p->nargs && i < CAP_MAX_ARGS; i++) {
        if (s->args[i].kind != CG_CAP_A_PTR || !cap_arg_value(s, i, r)) continue;
        if ((o->kind == CG_CAP_O_PTR || o->kind == CG_CAP_O_STORAGE) && o->a == i) continue;
        return 1;
    }
    return 0;
}

// Counts a captured or journaled call with an unsized pointer (README "Memory", CG_CAP_SCOPE_READ).
void note_unsized(uint32_t sig, const CapSig *s, const CgCapRegs *r) {
    if (!unsized_ptr(s, r)) return;
    R->st.unsized_ptr_calls++;
    if (sig >= R->unsized_by_sig.size()) R->unsized_by_sig.resize(sig + 64u);
    R->unsized_by_sig[sig]++;
}

// The deferred arrays a call names (its CG_CAP_A_DEFER arguments): their pages join the scope.
void scope_note_call(const CapSig *s, const CgCapRegs *r) {
    if (!R->scope_read || (s->p->flags & CG_CAP_F_RAW)) return;
    for (int i = 0; i < s->p->nargs && i < CAP_MAX_ARGS; i++) {
        if (s->args[i].kind != CG_CAP_A_DEFER) continue;
        uint64_t p = cap_arg_value(s, i, r), n = cap_arg_bytes(s, i, r);
        if (!p || !n) continue;
        for (uint64_t a = p & ~(PAGE - 1); a < p + n; a += PAGE)
            if (R->defer_pages.insert(a).second) R->scope_stale = 1;
    }
}

// The scope as sorted, merged page spans, made again when the pools or the deferred pages changed; the spans that
// joined it go to scope_new (hashed whole at the next sync: their pages were written before they were followed).
void scope_build() {
    uint64_t g = cap_track_pool_gen(R->track);
    if (!R->scope_stale && R->scope_built && g == R->scope_gen) return;
    std::vector<Span> v;
    cap_track_pools(R->track, scope_pool_cb, &v);
    for (uint64_t a : R->defer_pages) v.push_back(Span{a, a + PAGE});
    std::sort(v.begin(), v.end());
    std::vector<Span> m;
    for (const Span &x : v)
        if (!m.empty() && x.first <= m.back().second) m.back().second = std::max(m.back().second, x.second);
        else m.push_back(x);
    // the parts of m not in the old scope
    size_t k = 0;
    for (const Span &x : m) {
        uint64_t a = x.first;
        while (a < x.second) {
            while (k < R->scope.size() && R->scope[k].second <= a) k++;
            if (k == R->scope.size() || R->scope[k].first >= x.second) {
                R->scope_new.push_back(Span{a, x.second});
                break;
            }
            if (R->scope[k].first > a) R->scope_new.push_back(Span{a, R->scope[k].first});
            a = R->scope[k].second;
        }
    }
    R->scope.swap(m);
    R->scope_gen = g, R->scope_built = 1, R->scope_stale = 0;
    uint64_t bytes = 0;
    for (const Span &x : R->scope) bytes += x.second - x.first;
    R->st.scope_bytes = bytes;
}

// One committed run's pieces of [a, e) that the scope holds (all of it with CG_CAP_SCOPE_ALL): fn(lo, hi).
template <class F>
void in_scope(uint64_t a, uint64_t e, F fn) {
    if (!R->scope_read) return fn(a, e);
    auto it = std::upper_bound(R->scope.begin(), R->scope.end(), Span{a, UINT64_MAX});
    if (it != R->scope.begin()) --it;
    for (; it != R->scope.end() && it->first < e; ++it) {
        uint64_t lo = std::max(a, it->first), hi = std::min(e, it->second);
        if (lo < hi) fn(lo, hi);
    }
}

// Brings the capture's memory up to date. full: every committed page (of the scope); otherwise the dirty table where it
// is armed. Returns the pages recorded.
uint64_t mem_sync(int full) {
    uint64_t t = plat_now_ns(), n = 0;
    walk_regions();
    if (R->scope_read) scope_build();
    int peek = R->cfg.mem_mode == CG_CAP_MEM_OWN ? 0 : PLAT_WIN_PEEK;
    if (R->pagebuf.empty()) R->pagebuf.resize(CHUNK_PAGES);
    if (!full)   // spans that joined the scope: whole (committed pages only: pages_all reads nothing else)
        for (const Span &x : R->scope_new)
            for (const Run &r : R->runs)
                if (r.state == PLAT_WIN_COMMITTED && (r.prot & PLAT_WIN_R) && r.addr < x.second && x.first < r.end)
                    n += pages_all(std::max(r.addr, x.first), std::min(r.end, x.second));
    // The walk below visits these pages again, and another thread may have written one meanwhile: what was recorded of
    // them goes out first, so that a delta follows the version it is made against.
    if (!R->scope_new.empty()) flush_mem();
    R->scope_new.clear();
    for (const Run &r : R->runs) {
        if (r.state != PLAT_WIN_COMMITTED || !(r.prot & PLAT_WIN_R)) continue;
        in_scope(r.addr, r.end, [&](uint64_t lo, uint64_t hi) {
            for (uint64_t a = lo; a < hi; a = (a / (CHUNK_PAGES * PAGE) + 1) * CHUNK_PAGES * PAGE) {
                uint64_t e = (a / (CHUNK_PAGES * PAGE) + 1) * CHUNK_PAGES * PAGE;
                if (e > hi) e = hi;
                uint64_t got = UINT64_MAX;
                if (!full && R->cfg.mem_mode != CG_CAP_MEM_HASH)
                    got = cap_m->written ? cap_m->written(a, e - a, R->pagebuf.data(), CHUNK_PAGES, peek) : UINT64_MAX;
                if (got == UINT64_MAX) {
                    n += pages_all(a, e);
                } else {
                    for (uint64_t k = 0; k < got && k < CHUNK_PAGES; k++) n += page_now(R->pagebuf[k], 0);
                }
            }
        });
    }
    flush_mem();
    R->st.syncs++;
    R->st.sync_ns += plat_now_ns() - t;
    return n;
}

// ---- the capture's start and end (lock held)
void put_meta() {
    char m[2048];
    int n = snprintf(m, sizeof m,
                     "format=%u\nlibrary=cradlegfx %u.%u\nwin_base=%#llx\nwin_size=%#llx\nwin_span=%#llx\nhost_page=%llu\n"
                     "mem_mode=%d\nmem_scope=%d\nframes=%u\nsync_all=%d\njournal_cmd=%d\ncall_style=%d\n",
                     CG_CAP_FORMAT_VERSION, (unsigned)(cg_version() >> 16), (unsigned)(cg_version() & 0xffff), (unsigned long long)cap_m_base(),
                     (unsigned long long)cap_m_size(), (unsigned long long)plat_win_span(), (unsigned long long)plat_win_host_page(), R->cfg.mem_mode, R->cfg.mem_scope,
                     R->frames_req, R->cfg.sync_all, !R->cfg.no_journal_cmd, R->host.call_style);
    if (R->host.info) snprintf(m + n, sizeof m - (size_t)n, "%s", R->host.info);
    put_text(CAP_R_META, m);
}

void live_cb(void *u, uint64_t addr, uint64_t size, uint32_t type, uint32_t kind) {
    std::vector<CapRLive> *v = (std::vector<CapRLive> *)u;
    v->push_back(CapRLive{addr, size, type, kind});
}

void journal_track_cb(void *u, const CapJEntry *e) {
    (void)u;
    const CapSig *s = cap_sig(e->sig);
    if (s) cap_track_call(R->track, s, &e->regs, e->in.data(), (int)e->in.size());
    if (s) scope_note_call(s, &e->regs);
    if (s) note_unsized(e->sig, s, &e->regs);
}

void journal_emit_cb(void *u, const CapJEntry *e) {
    (void)u;
    put_call(e->sig, &e->regs, e->in.data(), (int)e->in.size(), e->seq, e->parent, e->tid, e->depth,
             CAP_CALL_JOURNAL);
    CgCapRegs after;
    memset(&after, 0, sizeof after);
    after.x[0] = e->ret;
    put_ret(e->seq, 0, &after, nullptr);
}

int begin_capture() {
    R->w = cap_w_open(R->path, (R->cfg.chunk_kb ? R->cfg.chunk_kb : 4096) * 1024u, !R->cfg.no_compress);
    if (!R->w) {
        snprintf(R->error, sizeof R->error, "cannot create %s (it must not exist yet)", R->path);
        R->mode = M_ARMED, R->last = CG_CAP_REC_FAILED;
        return 0;
    }
    R->t0 = plat_now_ns();
    R->frames_done = 0;
    if (!R->cfg.fast_start) cap_w_strong(R->w, 1);   // the start (memory, journal, GPU state): CAP_CODEC_LZH
    R->sig_emitted.assign(cap_sig_count() + 256u, 0);
    R->tid_emitted.assign(256, 0);
    R->blobs.clear();
    R->nblobs = 0;
    R->delta_on = 0, R->prev.clear(), R->prev_mem.clear(), R->dbatch_n = 0;
    R->runs.clear();
    R->walked = 0;
    for (CapHash *&h : R->hashes) free(h), h = nullptr;
    R->hashes.assign((cap_m_size() / PAGE + CHUNK_PAGES - 1) / CHUNK_PAGES, nullptr);
    if (R->track) cap_track_free(R->track);
    R->track = cap_track_new();
    R->scope_read = R->cfg.mem_scope == CG_CAP_SCOPE_READ;
    R->scope_built = R->scope_stale = 0;
    R->scope.clear(), R->scope_new.clear(), R->defer_pages.clear();
    R->unsized_by_sig.clear();
    {   // flush_gpu ran just before: its counts belong to this capture
        uint64_t gb = R->st.gpu_bytes, gr = R->st.gpu_resources, grb = R->st.gpu_res_bytes;
        memset(&R->st, 0, sizeof R->st);
        R->st.gpu_bytes = gb, R->st.gpu_resources = gr, R->st.gpu_res_bytes = grb;
    }
    if (R->cfg.arm_watch && !R->host.mem) plat_win_watch(plat_win_base(), plat_win_limit() - plat_win_base(), PLAT_WIN_SRC_DEFAULT);
    put_meta();
    for (uint32_t i = 1; i < cap_obj_type_count(); i++) {
        const CapObjType *t = cap_obj_type(i);
        uint32_t size = t->size;
        for (uint32_t k = 0; k < R->host.n_obj_sizes; k++)
            if (R->host.obj_sizes[k].type && !strcmp(R->host.obj_sizes[k].type, t->name)) size = R->host.obj_sizes[k].size;
        cap_track_set_size(R->track, i, size);
        CapRObjType o = {i, size};
        put(CAP_R_OBJTYPE, &o, sizeof o, t->name, strlen(t->name) + 1);
    }
    // The objects alive now, from the journal, then the memory without them.
    cap_journal_each(R->journal, journal_track_cb, nullptr);
    std::vector<CapRLive> live;
    cap_track_list(R->track, live_cb, &live);
    uint64_t nlive = live.size();
    put(CAP_R_LIVE, &nlive, 8, live.data(), live.size() * sizeof(CapRLive));
    mem_sync(1);
    // The calls that rebuild them, then what only the GPU held.
    const char *jb = "begin";
    put(CAP_R_JOURNAL, jb, strlen(jb) + 1);
    cap_journal_each(R->journal, journal_emit_cb, nullptr);
    const char *je = "end";
    put(CAP_R_JOURNAL, je, strlen(je) + 1);
    if (!R->gpu_buf.empty()) {   // already whole records: header + payload, 8-aligned
        size_t at = 0;
        while (at + sizeof(CapRecHdr) <= R->gpu_buf.size()) {
            CapRecHdr h;
            memcpy(&h, &R->gpu_buf[at], sizeof h);
            put(h.type, &R->gpu_buf[at + sizeof h], h.len);
            at += sizeof h + ((h.len + 7u) & ~7u);
        }
    }
    if (!R->w) return 0;
    flush_mem();
    cap_w_strong(R->w, 0);   // the frames: LZ4, fast
    R->delta_on = 1;   // from here on (after JOURNAL end and the GPU state) pages may go as deltas
    __atomic_store_n(&R->mode, M_CAPTURING, __ATOMIC_RELEASE);
    __atomic_store_n(&R->last, CG_CAP_REC_CAPTURING, __ATOMIC_RELEASE);
    return 1;
}

void end_capture() {
    if (!R->w) return;
    flush_mem();
    char s[1024];
    snprintf(s, sizeof s,
             "calls=%llu\nframes=%llu\npages=%llu\npages_dedup=%llu\npages_zero=%llu\npages_missed=%llu\nsyncs=%llu\n"
             "pages_delta=%llu\nsync_ms=%.1f\njournal_live=%llu\nunknown_procs=%llu\nscope_bytes=%llu\nunsized_ptr_calls=%llu\n"
             "gpu_wrote_pages=%llu\ngpu_wrote_raced=%llu\n",
             (unsigned long long)R->st.calls, (unsigned long long)R->frames_done, (unsigned long long)R->st.pages,
             (unsigned long long)R->st.pages_dedup, (unsigned long long)R->st.pages_zero,
             (unsigned long long)R->st.pages_missed, (unsigned long long)R->st.syncs,
             (unsigned long long)R->st.pages_delta, R->st.sync_ns / 1e6,
             (unsigned long long)cap_journal_live(R->journal), (unsigned long long)R->st.unknown_procs,
             (unsigned long long)R->st.scope_bytes, (unsigned long long)R->st.unsized_ptr_calls,
             (unsigned long long)R->st.gpu_wrote_pages, (unsigned long long)R->st.gpu_wrote_raced);
    std::string up = "unsized_ptr_procs=";
    for (uint32_t i = 0; i < R->unsized_by_sig.size(); i++)
        if (R->unsized_by_sig[i]) up += std::string(cap_sig(i)->p->name) + ":" + std::to_string(R->unsized_by_sig[i]) + " ";
    up += "\n";
    std::string all = std::string(s) + up;
    put_text(CAP_R_STATS, all.c_str());
    R->st.records = cap_w_records(R->w);
    R->st.bytes_raw = cap_w_bytes_raw(R->w);
    R->st.frames = R->frames_done;
    int ok = cap_w_close(R->w);
    R->st.bytes_file = 0;
    int64_t sz = plat_file_size(R->path);
    if (sz > 0) R->st.bytes_file = (uint64_t)sz;
    R->w = nullptr;
    __atomic_store_n(&R->mode, M_ARMED, __ATOMIC_RELEASE);
    __atomic_store_n(&R->last, ok ? CG_CAP_REC_DONE : CG_CAP_REC_FAILED, __ATOMIC_RELEASE);
    if (!ok) snprintf(R->error, sizeof R->error, "cannot finish %s (disk full?)", R->path);
    for (CapHash *&h : R->hashes) free(h), h = nullptr;
    R->blobs.clear();
    R->delta_on = 0, R->prev.clear(), R->prev_mem.clear(), R->prev_mem.shrink_to_fit();
}

// Before a capture's start (lock held): the host's flush_gpu, whose gpu_data and gpu_resource calls take the lock and
// fill gpu_buf. The lock is let go meanwhile: the host may wait for its GPU and read it back.
void collect_gpu() {
    R->st.gpu_bytes = R->st.gpu_resources = R->st.gpu_res_bytes = 0;
    R->gpu_buf.clear();
    if (!R->host.flush_gpu) return;
    R->collecting_gpu = 1;
    plat_mutex_unlock(&R->lock);
    R->host.flush_gpu(R->host.self);
    plat_mutex_lock(&R->lock);
    R->collecting_gpu = 0;
}

// After begin_capture, written or not: gpu_buf's memory goes.
void drop_gpu() {
    R->gpu_buf.clear();
    R->gpu_buf.shrink_to_fit();
}

// A pending capture's start (lock held): the gate goes up, the calls other threads are running end, then the host's
// flush_gpu takes what only the GPU holds and begin_capture writes the start, and the gate comes down. Without the gate
// a submission another thread made after flush_gpu waited for the GPU and before the journal was written would be in
// neither: its work missing from the GPU snapshot, its call from the capture.
void start_gated() {
    __atomic_store_n(&R->gate_tid, tid_of(), __ATOMIC_SEQ_CST);
    __atomic_store_n(&R->gate, 1, __ATOMIC_SEQ_CST);
    while (__atomic_load_n(&R->inflight, __ATOMIC_SEQ_CST) > t_inflight) plat_cond_wait_ms(&R->gate_cond, &R->lock, 5);
    collect_gpu();
    if (R->mode == M_PENDING) begin_capture();
    drop_gpu();
    __atomic_store_n(&R->gate, 0, __ATOMIC_SEQ_CST);
    __atomic_store_n(&R->gate_tid, 0, __ATOMIC_SEQ_CST);
    plat_cond_broadcast(&R->gate_cond);
}

// After a present returned (lock held): the frame's image and boundary; the start of a pending capture.
void after_present() {
    if (R->mode == M_CAPTURING) {
        if (R->host.read_present) {
            CgCapImage img;
            memset(&img, 0, sizeof img);
            plat_mutex_unlock(&R->lock);   // the host may wait for its GPU
            int got = R->host.read_present(R->host.self, &img);
            plat_mutex_lock(&R->lock);
            if (got && img.pixels && img.width && img.height && img.stride >= img.width * 4 && R->w) {
                CapRImage h = {R->frames_done, img.width, img.height, img.format, img.width * 4};
                uint8_t *p = (uint8_t *)cap_w_rec(R->w, CAP_R_IMAGE, (uint32_t)(sizeof h + (size_t)h.stride * h.height));
                if (p) {
                    memcpy(p, &h, sizeof h);
                    for (uint32_t y = 0; y < img.height; y++)
                        memcpy(p + sizeof h + (size_t)y * h.stride, img.pixels + (size_t)y * img.stride, h.stride);
                }
            }
        }
        if (R->cfg.verify && R->cfg.mem_mode != CG_CAP_MEM_HASH && R->w) {
            uint64_t before = R->st.pages + R->st.pages_dedup + R->st.pages_zero + R->st.pages_delta;
            mem_sync(1);   // what the dirty table missed since the last sync
            R->st.pages_missed += R->st.pages + R->st.pages_dedup + R->st.pages_zero + R->st.pages_delta - before;
        }
        if (R->w && !cap_w_frame(R->w, R->frames_done, R->seq)) fail("cannot write the capture (disk full?)");
        R->frames_done++;
        if (R->w && R->frames_req && R->frames_done >= R->frames_req) end_capture();
    } else if (R->mode == M_PENDING) {
        start_gated();
    }
}

// ---- the call path
void forward(const Slot *s, void *ctx) {
    if (R->host.call_style == CG_CAP_CALL_CTX_USER) ((CgCapFnCtxUser)s->fn)(ctx, s->user);
    else ((CgCapFnCtx)s->fn)(ctx);
}

int journaled(const CapSig *s) {
    switch (s->p->cls) {
    case CG_CAP_C_GET: return s->p->ret.kind == CG_CAP_A_GPUADDR || s->p->ret.kind == CG_CAP_A_HANDLE;
    case CG_CAP_C_QUEUE: case CG_CAP_C_DATA: case CG_CAP_C_LOOKUP: case CG_CAP_C_WAIT: return 0;
    default: return 1;
    }
}

// The command handles a call submits or calls (they keep their recordings in the journal).
void note_handles(const CapSig *s, const CgCapRegs *r, const Bufs *in) {
    if (s->p->flags & CG_CAP_F_RAW) return;
    for (int i = 0; i < s->p->nargs && i < CAP_MAX_ARGS; i++) {
        const CapArg *a = &s->args[i];
        if (a->kind == CG_CAP_A_HANDLE && a->type == CG_CAP_H_CMD) {
            uint64_t h = cap_arg_value(s, i, r);
            cap_journal_used(R->journal, &h, 1);
        } else if (a->kind == CG_CAP_A_IN && a->type == CG_CAP_E_HCMD) {
            for (int k = 0; k < in->n; k++)
                if (in->in[k].arg == i)
                    cap_journal_used(R->journal, (const uint64_t *)(const void *)in->in[k].bytes, in->in[k].len / 8);
        }
    }
}

void rec_call_in(const Slot *sl, const CapSig *s, void *ctx, int mode);

// Calls the gate holds back and waits for: all but waits, getters and lookups (they change no state; a wait may wait
// for work only a held-back thread would submit).
int gated(const CapSig *s) {
    uint8_t c = s->p->cls;
    return c != CG_CAP_C_WAIT && c != CG_CAP_C_GET && c != CG_CAP_C_LOOKUP;
}

// Before a gated call runs: counted as running, or held while the gate is up (unless this thread raised it).
void gate_enter() {
    for (;;) {
        __atomic_add_fetch(&R->inflight, 1, __ATOMIC_SEQ_CST);
        if (!__atomic_load_n(&R->gate, __ATOMIC_SEQ_CST) || __atomic_load_n(&R->gate_tid, __ATOMIC_SEQ_CST) == tid_of()) break;
        __atomic_sub_fetch(&R->inflight, 1, __ATOMIC_SEQ_CST);
        plat_mutex_lock(&R->lock);
        plat_cond_broadcast(&R->gate_cond);
        while (__atomic_load_n(&R->gate, __ATOMIC_SEQ_CST)) plat_cond_wait_ms(&R->gate_cond, &R->lock, 5);
        plat_mutex_unlock(&R->lock);
    }
    t_inflight++;
}

void gate_leave() {
    t_inflight--;
    __atomic_sub_fetch(&R->inflight, 1, __ATOMIC_SEQ_CST);
    if (__atomic_load_n(&R->gate, __ATOMIC_SEQ_CST)) {   // the starting thread may wait for this one
        plat_mutex_lock(&R->lock);
        plat_cond_broadcast(&R->gate_cond);
        plat_mutex_unlock(&R->lock);
    }
}

void rec_call(uint32_t slot, void *ctx) {
    const Slot *sl = &R->slots[slot];
    int mode = __atomic_load_n(&R->mode, __ATOMIC_ACQUIRE);
    if (mode == M_OFF) {
        forward(sl, ctx);
        return;
    }
    const CapSig *s = cap_sig(sl->sig);
    int gate = gated(s);
    if (gate) {
        gate_enter();
        mode = __atomic_load_n(&R->mode, __ATOMIC_ACQUIRE);   // start_gated() may have transitioned PENDING -> CAPTURING
    }
    rec_call_in(sl, s, ctx, mode);
    if (gate) gate_leave();
}

void rec_call_in(const Slot *sl, const CapSig *s, void *ctx, int mode) {
    CgCapRegs regs;
    cg_cap_regs_from_ctx(&R->host.cpu, ctx, &regs);
    int jn = journaled(s), cmd = s->p->cls == CG_CAP_C_CMD;
    int present = s->p->flags & CG_CAP_F_PRESENT, submits = s->p->cls == CG_CAP_C_QUEUE || cmd;
    int capturing = mode == M_CAPTURING;
    if (!capturing && !jn && !present && !submits) {   // the cheap path outside a capture
        forward(sl, ctx);
        return;
    }
    if (!capturing && cmd && R->cfg.no_journal_cmd && !(s->p->flags & CG_CAP_F_ENDREC)) {
        forward(sl, ctx);
        return;
    }
    Bufs in;
    read_bufs(s, &regs, 0, &in);
    uint16_t tid = tid_of();
    uint8_t depth = t_depth;
    uint64_t parent = depth ? t_parent[(depth - 1) & 63] : 0;
    plat_mutex_lock(&R->lock);
    capturing = R->mode == M_CAPTURING;
    uint64_t seq = ++R->seq;
    if (capturing) {
        if (R->cfg.sync_all || (s->p->flags & CG_CAP_F_SYNC)) mem_sync(0);
        put_call(sl->sig, &regs, in.in, in.n, seq, parent, tid, depth, 0);
        cap_track_call(R->track, s, &regs, in.in, in.n);
        scope_note_call(s, &regs);
        note_unsized(sl->sig, s, &regs);
        R->st.calls++;
        if (s->p->flags & CG_CAP_F_UNKNOWN) R->st.unknown_procs++;
    }
    CapJEntry *je = jn ? cap_journal_call(R->journal, sl->sig, &regs, in.in, in.n, seq, tid, depth, parent) : nullptr;
    if (submits) note_handles(s, &regs, &in);
    plat_mutex_unlock(&R->lock);

    uint64_t t0 = plat_now_ns();
    t_parent[depth & 63] = seq;
    t_depth = depth + 1;
    forward(sl, ctx);
    t_depth = depth;
    uint64_t dur = plat_now_ns() - t0;

    CgCapRegs after;
    cg_cap_regs_from_ctx(&R->host.cpu, ctx, &after);
    Bufs out;
    if (capturing) read_bufs(s, &regs, 1, &out);
    plat_mutex_lock(&R->lock);
    if (R->mode == M_CAPTURING && capturing) put_ret(seq, dur, &after, &out);
    cap_journal_ret(R->journal, je, sl->sig, &regs, after.x[0]);
    if (present) {
        cap_journal_frame(R->journal);
        after_present();
    }
    plat_mutex_unlock(&R->lock);
}

template <uint32_t I>
void thunk(void *ctx) {
    rec_call(I, ctx);
}
void thunk_user(void *ctx, void *user) { rec_call((uint32_t)((uintptr_t)user - 1), ctx); }

template <uint32_t... I>
constexpr std::array<CgCapFnCtx, sizeof...(I)> make_thunks(std::integer_sequence<uint32_t, I...>) {
    return {{&thunk<I>...}};
}
const std::array<CgCapFnCtx, MAX_SLOTS> thunks = make_thunks(std::make_integer_sequence<uint32_t, MAX_SLOTS>{});

}   // namespace

// ---- registers
void cg_cap_regs_from_ctx(const CgCapCpuLayout *l, const void *ctx, CgCapRegs *r) {
    const uint8_t *c = (const uint8_t *)ctx;
    memcpy(r->x, c + l->x_off, sizeof r->x);
    uint32_t stride = l->v_stride ? l->v_stride : 16;
    for (int i = 0; i < 8; i++) memcpy(r->v[i], c + l->v_off + (size_t)i * stride, 16);
}

void cg_cap_regs_to_ctx(const CgCapCpuLayout *l, void *ctx, const CgCapRegs *r) {
    uint8_t *c = (uint8_t *)ctx;
    memcpy(c + l->x_off, r->x, sizeof r->x);
    uint32_t stride = l->v_stride ? l->v_stride : 16;
    for (int i = 0; i < 8; i++) memcpy(c + l->v_off + (size_t)i * stride, r->v[i], 16);
}

// ---- public interface
int cg_cap_rec_init(const CgCapRecHost *host, const CgCapRecConfig *cfg) {
    if (R || !host || !host->make_proc) return R != nullptr;
    if (!host->mem && !plat_win_base()) return 0;   // the guest window must be up: captures are of its memory
    cap_mem_use(host->mem);
    Rec *r = new Rec;
    r->host = *host;
    if (cfg) r->cfg = *cfg;
    r->journal = cap_journal_new(!r->cfg.no_journal_cmd, r->cfg.cmd_keep_frames);
    plat_cond_init(&r->gate_cond);
    r->mode = M_ARMED;
    r->last = CG_CAP_REC_ARMED;
    __atomic_store_n(&R, r, __ATOMIC_RELEASE);
    return 1;
}

uint64_t cg_cap_rec_wrap(const char *name, uint64_t real_addr, void *fn, void *user) {
    (void)real_addr;
    if (!R || !name || !fn) return 0;
    plat_mutex_lock(&R->lock);
    uint64_t addr = 0;
    for (uint32_t i = 0; i < R->nslots; i++)
        if (!strcmp(R->slots[i].name, name) && R->slots[i].fn == fn && R->slots[i].user == user) {
            addr = R->slots[i].addr;
            break;
        }
    if (!addr && R->nslots < MAX_SLOTS) {
        uint32_t sig = cap_sig_find(name);
        if (sig == UINT32_MAX) sig = cap_sig_add_unknown(name);
        if (sig != UINT32_MAX) {
            uint32_t i = R->nslots;
            Slot *s = &R->slots[i];
            s->sig = sig, s->fn = fn, s->user = user;
            snprintf(s->name, sizeof s->name, "%s", name);
            void *thunk_fn = R->host.call_style == CG_CAP_CALL_CTX_USER ? (void *)&thunk_user : (void *)thunks[i];
            s->addr = R->host.make_proc(R->host.self, name, thunk_fn, (void *)(uintptr_t)(i + 1));
            if (s->addr) {
                addr = s->addr;
                R->nslots++;
            }
        }
    }
    plat_mutex_unlock(&R->lock);
    return addr;
}

int cg_cap_rec_start(const char *path, uint32_t frames, int now) {
    if (!R || !path) return 0;
    plat_mutex_lock(&R->lock);
    int ok = R->mode == M_ARMED;
    if (ok) {
        snprintf(R->path, sizeof R->path, "%s", path);
        R->frames_req = frames;
        R->error[0] = 0;
        __atomic_store_n(&R->mode, M_PENDING, __ATOMIC_RELEASE);
        __atomic_store_n(&R->last, CG_CAP_REC_PENDING, __ATOMIC_RELEASE);
        if (now) {
            start_gated();
            ok = R->mode == M_CAPTURING;
        }
    }
    plat_mutex_unlock(&R->lock);
    return ok;
}

int cg_cap_rec_stop(void) {
    if (!R) return 0;
    plat_mutex_lock(&R->lock);
    int was = R->mode == M_CAPTURING;
    if (was) end_capture();
    else if (R->mode == M_PENDING) {
        __atomic_store_n(&R->mode, M_ARMED, __ATOMIC_RELEASE);
        __atomic_store_n(&R->last, CG_CAP_REC_ARMED, __ATOMIC_RELEASE);
    }
    plat_mutex_unlock(&R->lock);
    return was;
}

int cg_cap_rec_state(void) { return R ? __atomic_load_n(&R->last, __ATOMIC_ACQUIRE) : CG_CAP_REC_OFF; }
const char *cg_cap_rec_error(void) { return R && R->error[0] ? R->error : nullptr; }

// A renderer's write of GPU results into guest memory (README "Memory"): begin stores what the game changed in those
// pages so far and keeps a copy of them; wrote takes the pages as they are now as known (not stored: the replay's
// renderer writes its own results), unless bytes outside the written range changed meanwhile (another thread of the
// game wrote the page): then the page is stored at once, with everything. The recorder's lock is held from begin to
// wrote, so no sync point reads a page half written.
namespace {
thread_local int t_wb;                    // this thread is between begin and wrote
thread_local std::vector<uint8_t> t_wb_pre;
}   // namespace

int cg_cap_rec_gpu_write_begin(uint64_t addr, uint64_t n) {
    if (!R || !n || t_wb || __atomic_load_n(&R->mode, __ATOMIC_ACQUIRE) != M_CAPTURING) return 0;
    plat_mutex_lock(&R->lock);
    if (R->mode != M_CAPTURING || !R->track) {
        plat_mutex_unlock(&R->lock);
        return 0;
    }
    uint64_t lo = addr & ~(PAGE - 1), hi = (addr + n + PAGE - 1) & ~(PAGE - 1);
    t_wb_pre.assign((size_t)(hi - lo), 0);
    for (uint64_t a = lo; a < hi; a += PAGE) {
        uint8_t *buf = &t_wb_pre[(size_t)(a - lo)];
        if (cap_mem_read_masked(R->track, a, buf)) page_have(a, buf, 0);
    }
    flush_mem();
    t_wb = 1;
    return 1;
}

void cg_cap_rec_gpu_wrote(uint64_t addr, uint64_t n) {
    if (!R || !t_wb) return;   // without begin nothing is taken as known: the pages are recorded as any others
    t_wb = 0;
    uint64_t lo = addr & ~(PAGE - 1), hi = (addr + n + PAGE - 1) & ~(PAGE - 1);
    if (R->mode == M_CAPTURING && R->track && t_wb_pre.size() == hi - lo) {
        uint8_t buf[PAGE];
        for (uint64_t a = lo; a < hi; a += PAGE) {
            if (!cap_mem_read_masked(R->track, a, buf)) continue;
            const uint8_t *pre = &t_wb_pre[(size_t)(a - lo)];
            uint64_t w0 = addr > a ? addr - a : 0, w1 = addr + n < a + PAGE ? addr + n - a : PAGE;
            int other = memcmp(buf, pre, (size_t)w0) || memcmp(buf + w1, pre + w1, (size_t)(PAGE - w1));
            page_have(a, buf, !other);
            if (other) R->st.gpu_wrote_raced++;
            else R->st.gpu_wrote_pages++;
        }
        flush_mem();
    }
    plat_mutex_unlock(&R->lock);
}

// A record of what only the GPU held, kept in gpu_buf (lock held) until the journal is written: the objects it belongs
// to (pools, textures) must exist in the replay before their bytes come. Whole records: header, then the payload
// padded to 8 bytes, as begin_capture puts them.
static void gpu_buf_put(uint16_t type, const void *a, size_t na, const void *b, size_t nb, const void *c, size_t nc) {
    size_t len = na + nb + nc;
    CapRecHdr h = {type, 0, (uint32_t)len};
    size_t at = R->gpu_buf.size(), need = sizeof h + ((len + 7u) & ~(size_t)7);
    R->gpu_buf.resize(at + need);
    uint8_t *p = &R->gpu_buf[at];
    memcpy(p, &h, sizeof h);
    memcpy(p + sizeof h, a, na);
    if (nb) memcpy(p + sizeof h + na, b, nb);
    if (nc) memcpy(p + sizeof h + na + nb, c, nc);
    memset(p + sizeof h + len, 0, need - sizeof h - len);
}

// The largest piece of GPU bytes put in one record (a chunk holds whole records; readers refuse chunks over
// CAP_MAX_CHUNK). Larger pieces are split here.
static const uint64_t GPU_PIECE = 16ull << 20;

void cg_cap_rec_gpu_data(uint64_t pool, uint64_t offset, const void *data, uint64_t n) {
    if (!R || !data || !n) return;
    plat_mutex_lock(&R->lock);
    if (R->collecting_gpu)
        for (uint64_t at = 0; at < n; at += GPU_PIECE) {
            uint64_t k = n - at < GPU_PIECE ? n - at : GPU_PIECE;
            CapRGpuMem g = {pool, offset + at, k};
            gpu_buf_put(CAP_R_GPUMEM, &g, sizeof g, (const uint8_t *)data + at, k, nullptr, 0);
            R->st.gpu_bytes += k;
        }
    plat_mutex_unlock(&R->lock);
}

void cg_cap_rec_gpu_resource(const void *key, uint32_t key_len, uint64_t offset, uint64_t total, const void *data,
                             uint64_t n) {
    if (!R || !key || !key_len || key_len > CG_CAP_RES_KEY_MAX || offset > total || n > total - offset ||
        (n && !data) || (!n && total))
        return;
    uint8_t kpad[CG_CAP_RES_KEY_MAX + 8] = {};
    memcpy(kpad, key, key_len);
    uint32_t kp = (key_len + 7u) & ~7u;
    plat_mutex_lock(&R->lock);
    if (R->collecting_gpu) {
        uint64_t at = 0;
        do {   // a resource of 0 bytes is one empty record
            uint64_t k = n - at < GPU_PIECE ? n - at : GPU_PIECE;
            CapRGpuRes g = {offset + at, total, k, key_len, 0};
            gpu_buf_put(CAP_R_GPURES, &g, sizeof g, kpad, kp, k ? (const uint8_t *)data + at : nullptr, k);
            at += k;
        } while (at < n);
        if (offset == 0) R->st.gpu_resources++;
        R->st.gpu_res_bytes += n;
    }
    plat_mutex_unlock(&R->lock);
}

void cg_cap_rec_stats(CgCapRecStats *s) {
    memset(s, 0, sizeof *s);
    if (!R) return;
    plat_mutex_lock(&R->lock);
    *s = R->st;
    if (R->w) {
        s->records = cap_w_records(R->w);
        s->bytes_raw = cap_w_bytes_raw(R->w);
        s->bytes_file = cap_w_bytes_file(R->w);
        s->frames = R->frames_done;
    }
    s->journal_entries = cap_journal_total(R->journal);
    s->journal_live = cap_journal_live(R->journal);
    plat_mutex_unlock(&R->lock);
}
