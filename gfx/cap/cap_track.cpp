// SPDX-License-Identifier: GPL-3.0-or-later
// The guest memory that is not the game's to give: NVN objects (their bytes are the renderer's own representation,
// different in every renderer, often holding host pointers) and memory handed to the driver (command, control and
// queue memory). The recorder zeroes these ranges in the pages it stores and the replay never writes into them, so a
// capture carries no renderer's private bytes and a replay never overwrites its renderer's objects. Both sides apply
// the same rules to the same calls:
//   - the object a call acts on (argument 0) makes [object, object + size of its type) live; any other object
//     argument (an object array: each element) only keeps one that is live already: one that is not was never named
//     by a call acting on it, so it is a copy the game made by value of an object the renderer made (Unity copies
//     the window's NVNtexture into its own surfaces and binds the copies as render targets), and its bytes are what
//     the replay's renderer, the recording one, must find there: they stay in the capture;
//   - an input argument overlapping a live object ends that object (its storage now holds data: a stack slot reused);
//   - a finalizer ends its object;
//   - owned-memory rules (cap_sigs.txt `own`) add ranges; MemoryPoolBuilderSetStorage + MemoryPoolInitialize tell
//     where a pool's storage is, for command memory given as pool + offset.
// A new range replaces whatever live ranges it overlaps.
#include <map>
#include <unordered_map>
#include <vector>

#include "cap_int.h"

namespace {
struct Range {
    uint64_t end;
    uint32_t type, kind;
};
struct Storage {
    uint64_t addr, size;
};
}   // namespace

struct CapTrack {
    std::map<uint64_t, Range> live;                       // by start; never overlapping
    std::vector<uint32_t> size;                           // by object type
    std::unordered_map<uint64_t, Storage> builder_storage, pool_storage;
    uint32_t pool_init = UINT32_MAX;
    uint64_t pool_gen = 0;                                // changes with pool_storage
};

CapTrack *cap_track_new(void) {
    CapTrack *t = new CapTrack;
    t->size.resize(cap_obj_type_count());
    for (uint32_t i = 0; i < cap_obj_type_count(); i++) t->size[i] = cap_obj_type(i)->size;
    t->pool_init = cap_sig_find("nvnMemoryPoolInitialize");
    return t;
}
void cap_track_free(CapTrack *t) { delete t; }

void cap_track_set_size(CapTrack *t, uint32_t type, uint32_t size) {
    if (type < t->size.size()) t->size[type] = size;
}
uint32_t cap_track_size(const CapTrack *t, uint32_t type) { return type < t->size.size() ? t->size[type] : 0; }

static void erase_overlap(CapTrack *t, uint64_t lo, uint64_t hi, int objects_only) {
    auto it = t->live.upper_bound(lo);
    if (it != t->live.begin()) --it;
    while (it != t->live.end() && it->first < hi) {
        if (it->second.end > lo && (!objects_only || it->second.kind == CAP_LIVE_OBJ)) it = t->live.erase(it);
        else ++it;
    }
}

void cap_track_add(CapTrack *t, uint64_t addr, uint64_t size, uint32_t type, uint32_t kind) {
    if (!addr || !size) return;
    uint64_t base = cap_m_base(), wsize = cap_m_size();
    if (base && (addr < base || addr - base >= wsize || size > wsize - (addr - base))) return;   // not guest memory
    auto it = t->live.find(addr);
    if (it != t->live.end() && it->second.end == addr + size && it->second.type == type && it->second.kind == kind)
        return;   // the usual case: the same object again
    erase_overlap(t, addr, addr + size, 0);
    t->live.emplace(addr, Range{addr + size, type, kind});
}

// [addr, addr + size) is this live object already
static int is_live(const CapTrack *t, uint64_t addr, uint64_t size, uint32_t type) {
    auto it = t->live.find(addr);
    return it != t->live.end() && it->second.end == addr + size && it->second.type == type && it->second.kind == CAP_LIVE_OBJ;
}

static const CapInput *input_of(const CapInput *in, int nin, int arg) {
    for (int i = 0; i < nin; i++)
        if (in[i].arg == arg) return &in[i];
    return nullptr;
}

void cap_track_call(CapTrack *t, const CapSig *s, const CgCapRegs *r, const CapInput *in, int nin) {
    const CapProc *p = s->p;
    if (p->flags & CG_CAP_F_RAW) return;
    for (int i = 0; i < p->nargs && i < CAP_MAX_ARGS; i++) {
        const CapArg *a = &s->args[i];
        uint64_t v = cap_arg_value(s, i, r);
        if (a->kind == CG_CAP_A_IN && v) {
            const CapInput *x = input_of(in, nin, i);
            if (x && x->len) erase_overlap(t, x->addr, x->addr + x->len, 1);
        }
    }
    if (p->cls == CG_CAP_C_FINI && s->obj0) {
        uint64_t a = cap_arg_value(s, 0, r);
        auto it = t->live.find(a);
        if (it != t->live.end() && it->second.kind == CAP_LIVE_OBJ) t->live.erase(it);
        if (t->pool_storage.erase(a)) t->pool_gen++;
        return;
    }
    for (int i = 0; i < p->nargs && i < CAP_MAX_ARGS; i++) {
        const CapArg *a = &s->args[i];
        if (a->kind == CG_CAP_A_OBJ) {
            uint32_t sz = cap_track_size(t, a->type);
            uint64_t v = cap_arg_value(s, i, r);
            if (sz && (i == 0 || is_live(t, v, sz, a->type))) cap_track_add(t, v, sz, a->type, CAP_LIVE_OBJ);
        } else if (a->kind == CG_CAP_A_OBJARR) {
            const CapInput *x = input_of(in, nin, i);
            uint32_t sz = cap_track_size(t, a->type);
            if (!x || !sz) continue;
            for (uint32_t k = 0; k + 8 <= x->len; k += 8) {
                uint64_t e;
                memcpy(&e, x->bytes + k, 8);
                if (is_live(t, e, sz, a->type)) cap_track_add(t, e, sz, a->type, CAP_LIVE_OBJ);
            }
        }
    }
    const CapOwn *o = &p->own;
    auto arg = [&](int i) { return i >= 0 && i < p->nargs ? cap_arg_value(s, i, r) : 0; };
    if (o->kind == CG_CAP_O_PTR) {
        cap_track_add(t, arg(o->a), arg(o->b), 0, CAP_LIVE_OWNED);
    } else if (o->kind == CG_CAP_O_POOL) {
        auto it = t->pool_storage.find(arg(o->a));
        uint64_t off = arg(o->b), n = arg(o->c);
        if (it != t->pool_storage.end() && off < it->second.size && n <= it->second.size - off)
            cap_track_add(t, it->second.addr + off, n, 0, CAP_LIVE_OWNED);
    } else if (o->kind == CG_CAP_O_STORAGE) {
        t->builder_storage[arg(0)] = Storage{arg(o->a), arg(o->b)};
    }
    if (s == cap_sig(t->pool_init) && p->nargs >= 2) {   // nvnMemoryPoolInitialize(pool, builder)
        auto it = t->builder_storage.find(arg(1));
        if (it != t->builder_storage.end()) t->pool_storage[arg(0)] = it->second, t->pool_gen++;
    }
}

uint64_t cap_track_pool_storage(const CapTrack *t, uint64_t pool, uint64_t *size) {
    auto it = t->pool_storage.find(pool);
    if (it == t->pool_storage.end()) return 0;
    if (size) *size = it->second.size;
    return it->second.addr;
}

void cap_track_ranges(const CapTrack *t, uint64_t addr, uint64_t n, void (*fn)(void *, uint64_t, uint64_t), void *user) {
    auto it = t->live.upper_bound(addr);
    if (it != t->live.begin()) --it;
    for (; it != t->live.end() && it->first < addr + n; ++it) {
        uint64_t lo = it->first > addr ? it->first : addr, hi = it->second.end < addr + n ? it->second.end : addr + n;
        if (lo < hi) fn(user, lo, hi);
    }
}

int cap_track_any(const CapTrack *t, uint64_t addr, uint64_t n) {
    auto it = t->live.upper_bound(addr);
    if (it != t->live.begin()) --it;
    for (; it != t->live.end() && it->first < addr + n; ++it)
        if (it->second.end > addr) return 1;
    return 0;
}

uint64_t cap_track_count(const CapTrack *t) { return t->live.size(); }

uint64_t cap_track_pool_gen(const CapTrack *t) { return t->pool_gen; }
void cap_track_pools(const CapTrack *t, void (*fn)(void *, uint64_t addr, uint64_t size), void *user) {
    for (const auto &e : t->pool_storage) fn(user, e.second.addr, e.second.size);
}

void cap_track_list(const CapTrack *t, void (*fn)(void *, uint64_t, uint64_t, uint32_t, uint32_t), void *user) {
    for (const auto &e : t->live) fn(user, e.first, e.second.end - e.first, e.second.type, e.second.kind);
}
