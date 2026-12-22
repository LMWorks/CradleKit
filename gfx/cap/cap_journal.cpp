// SPDX-License-Identifier: GPL-3.0-or-later
// The journal (cap_journal.h, README "Journal"). Calls are grouped by epochs: an object's epoch runs from its
// Initialize or SetDefaults to the next one (or its Finalize); a command buffer's recording epoch from BeginRecording
// to the next BeginRecording. An entry belongs to the epoch of its first argument and holds a reference on the epochs
// of the other objects it reads (a texture's Initialize reads its builder; RegisterTexture reads the texture and the
// view; CallCommands reads other recordings). An epoch goes when nothing alive reads it any more and it is no longer
// current (superseded), or at once with everything that reads it when its object is finalized. Recording epochs stay
// while their handle was submitted in the last keep_frames frames. Every entry left is replayed, in the original
// order, when a capture starts mid-game.
#include <stdlib.h>

#include <unordered_map>

#include "cap_journal.h"

namespace {
enum { EP_OBJ = 0, EP_REC = 1 };
struct Epoch {
    uint64_t obj = 0, last_used = 0, handle = 0;
    uint64_t ctl_lo = 0, ctl_hi = 0;   // recordings: the control memory their handle lives in
    uint32_t refs = 0;
    uint8_t kind = EP_OBJ, superseded = 0, dead = 0, open = 0, has_handle = 0;
    std::vector<CapJEntry *> entries, referrers;
    std::vector<CapJEntry *> named;   // builders and state objects: per proc, its last call that names objects
};
uint64_t mix(uint64_t a, uint64_t b) {
    uint64_t h = (a ^ (b + 0x9e3779b97f4a7c15ull + (a << 6) + (a >> 2))) * 0xff51afd7ed558ccdull;
    return (h ^ (h >> 33)) | 1;
}
}   // namespace

struct CapJournal {
    std::vector<CapJEntry *> order;
    std::vector<Epoch> epochs{1};                     // id 0: calls on no object, never ended
    std::vector<uint32_t> free_ids;
    std::unordered_map<uint64_t, uint32_t> cur_obj, cur_rec, handles;
    std::unordered_map<uint64_t, CapJEntry *> keys;
    std::vector<uint32_t> rec_superseded;
    std::unordered_map<uint64_t, std::pair<uint64_t, uint64_t>> ctl;   // command buffer -> its control memory now
    uint32_t sig_add_ctl = UINT32_MAX - 1;
    uint64_t frame = 0, ndead = 0, total = 0;
    int journal_cmd = 1;
    uint32_t keep = 4;
};

CapJournal *cap_journal_new(int journal_cmd, uint32_t keep_frames) {
    CapJournal *j = new CapJournal;
    j->journal_cmd = journal_cmd;
    j->keep = keep_frames ? keep_frames : 4;
    return j;
}

void cap_journal_free(CapJournal *j) {
    if (!j) return;
    for (CapJEntry *e : j->order) delete e;
    delete j;
}

static uint32_t new_epoch(CapJournal *j, uint64_t obj, uint8_t kind) {
    uint32_t id;
    if (!j->free_ids.empty()) {
        id = j->free_ids.back();
        j->free_ids.pop_back();
        j->epochs[id] = Epoch();
    } else {
        id = (uint32_t)j->epochs.size();
        j->epochs.emplace_back();
    }
    Epoch &e = j->epochs[id];
    e.obj = obj, e.kind = kind, e.last_used = j->frame;
    return id;
}

static void kill_epochs(CapJournal *j, uint32_t first, int fini);

static void kill_entry(CapJournal *j, CapJEntry *e, std::vector<uint32_t> &work) {
    if (e->dead) return;
    e->dead = 1;
    j->ndead++;
    for (uint32_t r : e->refs) {
        Epoch &ep = j->epochs[r];
        if (ep.refs) ep.refs--;
        if (!ep.dead && ep.superseded && !ep.refs && ep.kind == EP_OBJ) work.push_back(r);
    }
}

// A reader of a finalized object takes its own object with it when it is the Initialize of an object (made from the
// finalized one: a texture in a pool gone, a window with a texture gone). A call on a builder or state object that
// names it goes alone: the builder's other calls, and what was initialized from it, may name other objects. An
// Initialize reads the objects its builder names directly (named, add_named), so it ends with them.
static int spreads(CapJournal *j, const CapJEntry *e, uint32_t from) {
    const Epoch &of = j->epochs[e->epoch];
    if (!e->epoch || e->epoch == from || of.kind != EP_OBJ || of.dead) return 0;
    const CapSig *s = cap_sig(e->sig);
    return s && s->p->cls == CG_CAP_C_INIT;
}

// Ends epoch first (and those that lose their last reader with it). fini: the entries reading it end too, and so do the
// objects those entries belonged to (a buffer initialized from a builder whose pool was finalized is gone with it; a
// replay would initialize it from a builder that no longer names a pool), with their own readers.
static void kill_epochs(CapJournal *j, uint32_t first, int fini) {
    if (!first) return;
    std::vector<uint32_t> work{first}, finis;
    if (fini) finis.push_back(first);
    while (!work.empty() || !finis.empty()) {
        int top = work.empty();
        uint32_t id;
        if (top) id = finis.back(), finis.pop_back();
        else id = work.back(), work.pop_back();
        Epoch &ep = j->epochs[id];
        if (top) {   // a finalized object: its readers first (even when it is already dead)
            std::vector<CapJEntry *> rs = ep.referrers;
            for (CapJEntry *e : rs) {
                if (e->dead) continue;
                kill_entry(j, e, work);
                if (spreads(j, e, id)) finis.push_back(e->epoch);
            }
        }
        if (ep.dead) continue;
        ep.dead = 1;
        // An object or command buffer whose current epoch this is has none now: a later call on it starts a fresh one
        // instead of joining a dead epoch, whose id compact() gives to another object (the later Initialize would
        // supersede that object's epoch, and entries added here would outlive their epoch, naming objects gone)
        auto &cur = ep.kind == EP_REC ? j->cur_rec : j->cur_obj;
        auto c = cur.find(ep.obj);
        if (c != cur.end() && c->second == id) cur.erase(c);
        if (ep.has_handle) {   // the handle's value may name a newer recording by now (the renderer reused it)
            auto h = j->handles.find(ep.handle);
            if (h != j->handles.end() && h->second == id) j->handles.erase(h);
        }
        std::vector<CapJEntry *> es = ep.entries;
        for (CapJEntry *e : es) kill_entry(j, e, work);
    }
}

static void supersede(CapJournal *j, uint32_t id) {
    if (!id) return;
    Epoch &ep = j->epochs[id];
    ep.superseded = 1, ep.open = 0;
    if (ep.kind == EP_REC) j->rec_superseded.push_back(id);
    else if (!ep.refs) kill_epochs(j, id, 0);
}

static uint32_t obj_epoch(CapJournal *j, uint64_t obj) {
    if (!obj) return 0;
    auto it = j->cur_obj.find(obj);
    if (it != j->cur_obj.end()) return it->second;
    uint32_t id = new_epoch(j, obj, EP_OBJ);
    j->cur_obj[obj] = id;
    return id;
}

static void compact(CapJournal *j) {
    if (j->ndead < 4096 || j->ndead * 2 < j->order.size()) return;
    auto alive = [](std::vector<CapJEntry *> &v) {
        size_t k = 0;
        for (CapJEntry *e : v)
            if (!e->dead) v[k++] = e;
        v.resize(k);
    };
    size_t n = 0;   // ids about to be reused must not stay on the sweep list
    for (uint32_t id : j->rec_superseded)
        if (!j->epochs[id].dead) j->rec_superseded[n++] = id;
    j->rec_superseded.resize(n);
    for (uint32_t id = 1; id < j->epochs.size(); id++) {
        Epoch &ep = j->epochs[id];
        if (ep.dead) {
            if (!ep.entries.empty() || !ep.referrers.empty() || ep.obj) {   // a dead epoch: only dead entries name it
                ep.entries.clear(), ep.entries.shrink_to_fit(), ep.referrers.clear(), ep.referrers.shrink_to_fit();
                ep.named.clear(), ep.named.shrink_to_fit();
                ep.obj = 0;
                j->free_ids.push_back(id);
            }
            continue;
        }
        alive(ep.entries), alive(ep.referrers), alive(ep.named);
    }
    for (auto it = j->keys.begin(); it != j->keys.end();)
        if (it->second->dead) it = j->keys.erase(it);
        else ++it;
    size_t k = 0;
    j->ndead = 0;
    for (CapJEntry *e : j->order) {
        if (e->dead && !e->running) {
            delete e;
            continue;
        }
        j->ndead += e->dead;   // its call still runs on another thread: a later compact() frees it
        j->order[k++] = e;
    }
    j->order.resize(k);
}

static void add_ref(CapJournal *j, CapJEntry *e, uint32_t id) {
    if (!id || id == e->epoch) return;
    for (uint32_t r : e->refs)
        if (r == id) return;
    e->refs.push_back(id);
    j->epochs[id].refs++;
    j->epochs[id].referrers.push_back(e);
}

// A call on a builder or state object: the last call of its proc that names objects (refs) is the one its object's
// state holds now; a call of that proc that names none clears it.
static void note_named(CapJournal *j, CapJEntry *e) {
    Epoch &ep = j->epochs[e->epoch];
    for (size_t i = 0; i < ep.named.size(); i++)
        if (ep.named[i]->sig == e->sig) {
            if (e->refs.empty()) ep.named.erase(ep.named.begin() + (ptrdiff_t)i);
            else ep.named[i] = e;
            return;
        }
    if (!e->refs.empty()) ep.named.push_back(e);
}

// An Initialize reading builder epoch b: it reads what the builder names now too (the pool of a texture's storage,
// the textures of a window), so finalizing one of those ends the object made from it, and not the objects made from
// the same builder when it named others.
static void add_named(CapJournal *j, CapJEntry *e, uint32_t b) {
    if (!b) return;
    std::vector<uint32_t> ids;
    for (const CapJEntry *n : j->epochs[b].named)
        if (!n->dead) ids.insert(ids.end(), n->refs.begin(), n->refs.end());
    for (uint32_t id : ids) add_ref(j, e, id);
}

static void use_handle(CapJournal *j, CapJEntry *e, uint64_t h) {
    auto it = j->handles.find(h);
    if (it == j->handles.end()) return;
    j->epochs[it->second].last_used = j->frame;
    if (e) add_ref(j, e, it->second);
}

// The replace key of a setter (a call of class other on a builder or state object, or one named Set...): the object,
// the proc, the epoch and every argument the call passes (registers and input bytes). A later call with the same key
// writes the same fields with the same values, so the earlier one changes nothing the later one does not set again,
// and dropping it leaves every field's last writer in place: the object ends up as it was. Calls of one proc that
// differ in any argument (another index, another value) all stay, in their order, so a field set by A, then B, then
// A again keeps the last A after the B. Games that set a state object for every draw without SetDefaults (DKB's
// opening: 1.2 million ChannelMask calls) keep one entry per distinct call instead.
static uint64_t setter_key(const CapSig *s, const CgCapRegs *r, const CapInput *in, int nin, uint64_t obj, uint32_t sig,
                           uint32_t epoch) {
    uint64_t k = mix(mix(mix(obj, sig), epoch), 0x5e77e2ull);
    for (int i = 1; i < s->p->nargs && i < CAP_MAX_ARGS; i++) {
        if (s->isv[i]) {
            uint64_t lo, hi;
            memcpy(&lo, r->v[s->reg[i]], 8), memcpy(&hi, r->v[s->reg[i]] + 8, 8);
            k = mix(mix(k, lo), hi);
        } else {
            k = mix(k, r->x[s->reg[i]]);
        }
    }
    for (int i = 0; i < nin; i++) {
        k = mix(mix(k, in[i].arg), in[i].len);
        uint64_t w = 0;
        for (uint32_t b = 0; b < in[i].len; b++) {
            w = w << 8 | in[i].bytes[b];
            if ((b & 7) == 7 || b + 1 == in[i].len) k = mix(k, w), w = 0;
        }
    }
    return k;
}

// Whether two calls of one setter pass the same arguments (the registers the signature names, the input bytes).
static int same_call(const CapSig *s, const CapJEntry *a, const CapJEntry *b) {
    if (a->sig != b->sig || a->epoch != b->epoch || a->in.size() != b->in.size() || a->data != b->data) return 0;
    for (int i = 0; i < s->p->nargs && i < CAP_MAX_ARGS; i++)
        if (s->isv[i] ? memcmp(a->regs.v[s->reg[i]], b->regs.v[s->reg[i]], 16) : a->regs.x[s->reg[i]] != b->regs.x[s->reg[i]])
            return 0;
    for (size_t i = 0; i < a->in.size(); i++)
        if (a->in[i].arg != b->in[i].arg || a->in[i].len != b->in[i].len) return 0;   // where the bytes were: no matter
    return 1;
}

CapJEntry *cap_journal_call(CapJournal *j, uint32_t sig, const CgCapRegs *r, const CapInput *in, int nin, uint64_t seq,
                            uint16_t tid, uint8_t depth, uint64_t parent) {
    const CapSig *s = cap_sig(sig);
    if (!s) return nullptr;
    const CapProc *p = s->p;
    // Getters that hand out a value the renderer chose (a GPU address, a handle) are kept too: the replay learns
    // from them how its renderer's values map to the recorded ones.
    int value_get = p->cls == CG_CAP_C_GET && (p->ret.kind == CG_CAP_A_GPUADDR || p->ret.kind == CG_CAP_A_HANDLE);
    switch (p->cls) {
    case CG_CAP_C_GET: if (!value_get) return nullptr; break;
    case CG_CAP_C_QUEUE: case CG_CAP_C_DATA: case CG_CAP_C_LOOKUP: case CG_CAP_C_WAIT: return nullptr;
    default: break;
    }
    int raw = p->flags & CG_CAP_F_RAW;
    uint64_t obj = (s->obj0 || raw) ? r->x[0] : 0;
    uint64_t key = 0;
    int exact = 0;   // the key replaces only an identical call (setter_key; a hash collision keeps both)
    uint32_t epoch;
    if (p->cls == CG_CAP_C_FINI) {
        j->ctl.erase(obj);
        auto it = j->cur_obj.find(obj);
        if (it != j->cur_obj.end()) {
            // A finished recording outlives its command buffer (its handle stays valid until its control memory is
            // reused; workers finalize their buffers after each job): the buffer's calls stay while such a recording
            // does, and only the other readers end with it.
            uint32_t id = it->second;
            int held = 0;
            for (CapJEntry *e : j->epochs[id].referrers)
                if (!e->dead && j->epochs[e->epoch].kind == EP_REC && j->epochs[e->epoch].has_handle) held = 1;
            if (held) {
                std::vector<uint32_t> work, finis;
                std::vector<CapJEntry *> rs = j->epochs[id].referrers;
                for (CapJEntry *e : rs)
                    if (!e->dead && !(j->epochs[e->epoch].kind == EP_REC && j->epochs[e->epoch].has_handle)) {
                        kill_entry(j, e, work);
                        if (spreads(j, e, id)) finis.push_back(e->epoch);
                    }
                for (uint32_t w : work)
                    if (w != id) kill_epochs(j, w, 0);
                for (uint32_t f : finis) kill_epochs(j, f, 1);
                supersede(j, id);
            } else {
                kill_epochs(j, id, 1);
            }
            j->cur_obj.erase(obj);   // by key: the kills above may have erased it already
        }
        auto rt = j->cur_rec.find(obj);
        if (rt != j->cur_rec.end()) {
            uint32_t id = rt->second;
            j->cur_rec.erase(rt);
            supersede(j, id);
        }
        compact(j);
        return nullptr;
    }
    // A recording's handle lives in the control memory it was made in, and stays valid, however long unused, until
    // that memory is given to a command buffer again: the superseded recordings made there end then.
    if (j->sig_add_ctl == UINT32_MAX - 1) j->sig_add_ctl = cap_sig_find("nvnCommandBufferAddControlMemory");
    if (sig == j->sig_add_ctl && r->x[2]) {
        uint64_t lo = r->x[1], hi = r->x[1] + r->x[2];
        j->ctl[obj] = {lo, hi};
        std::vector<uint32_t> gone;
        for (uint32_t id : j->rec_superseded) {
            Epoch &ep = j->epochs[id];
            // the new memory starts at or before the one the recording was made in: given again, not continued (a
            // game adds the rest of a block after each recording; that later part leaves earlier recordings alone)
            if (!ep.dead && !ep.refs && ep.ctl_hi && lo <= ep.ctl_lo && ep.ctl_lo < hi) gone.push_back(id);
        }
        for (uint32_t id : gone) kill_epochs(j, id, 0);
    }
    auto rt = j->cur_rec.find(obj);
    int rec_open = rt != j->cur_rec.end() && j->epochs[rt->second].open;
    if (p->cls == CG_CAP_C_CMD && (p->flags & CG_CAP_F_BEGINREC)) {
        if (!j->journal_cmd) return nullptr;
        if (rt != j->cur_rec.end()) supersede(j, rt->second);
        epoch = new_epoch(j, obj, EP_REC);
        j->epochs[epoch].open = 1;
        j->cur_rec[obj] = epoch;
    } else if (p->cls == CG_CAP_C_CMD && rec_open) {
        if (!j->journal_cmd) return nullptr;
        epoch = rt->second;
    } else if (p->cls == CG_CAP_C_CMD) {
        epoch = obj_epoch(j, obj);   // outside a recording (memory added ahead): the latest of each proc is enough
        key = mix(mix(obj, sig), epoch);   // per epoch: recordings of an earlier one keep the memory they were made in
    } else if (p->cls == CG_CAP_C_INIT || p->cls == CG_CAP_C_DEFAULTS) {
        auto it = j->cur_obj.find(obj);
        if (it != j->cur_obj.end()) supersede(j, it->second);
        epoch = obj ? new_epoch(j, obj, EP_OBJ) : 0;
        if (obj) j->cur_obj[obj] = epoch;
    } else if (value_get) {
        epoch = obj_epoch(j, obj);
        key = mix(mix(mix(obj, sig), r->x[1]), r->x[2]);   // one per question asked
    } else {
        epoch = obj_epoch(j, obj);
        if (strstr(p->name, "Register") && p->nargs > 1) key = mix(mix(obj, sig), r->x[1]);   // one entry per slot
        else if (!raw && obj && p->cls == CG_CAP_C_OTHER && (cap_obj_state_type(s->obj0) || strstr(p->name, "Set")))
            key = setter_key(s, r, in, nin, obj, sig, epoch), exact = 1;
    }
    CapJEntry *e = new CapJEntry;
    e->seq = seq, e->parent = parent, e->ret = 0, e->sig = sig, e->tid = tid, e->depth = depth, e->dead = 0, e->running = 1;
    e->regs = *r;
    e->epoch = epoch, e->key = key;
    size_t total = 0;
    for (int i = 0; i < nin; i++) total += in[i].len;
    e->data.resize(total);
    e->in.resize((size_t)nin);
    size_t at = 0;
    for (int i = 0; i < nin; i++) {
        e->in[i] = in[i];
        if (in[i].len) memcpy(&e->data[at], in[i].bytes, in[i].len);
        e->in[i].bytes = e->data.data() + at;
        at += in[i].len;
    }
    if (epoch) j->epochs[epoch].entries.push_back(e);
    if (!raw) {
        for (int i = 1; i < p->nargs && i < CAP_MAX_ARGS; i++) {
            const CapArg *a = &s->args[i];
            uint64_t v = cap_arg_value(s, i, r);
            if (a->kind == CG_CAP_A_OBJ && v) {
                uint32_t b = obj_epoch(j, v);
                add_ref(j, e, b);
                if (p->cls == CG_CAP_C_INIT && cap_obj_state_type(a->type)) add_named(j, e, b);
            } else if (a->kind == CG_CAP_A_HANDLE && a->type == CG_CAP_H_CMD) {
                use_handle(j, e, v);
            } else if (a->kind == CG_CAP_A_OBJARR || (a->kind == CG_CAP_A_IN && a->type == CG_CAP_E_HCMD)) {
                for (const CapInput &x : e->in)
                    if (x.arg == i)
                        for (uint32_t k = 0; k + 8 <= x.len; k += 8) {
                            uint64_t el;
                            memcpy(&el, x.bytes + k, 8);
                            if (a->kind == CG_CAP_A_OBJARR) add_ref(j, e, obj_epoch(j, el));
                            else use_handle(j, e, el);
                        }
            } else if (a->kind == CG_CAP_A_IN && a->type == CG_CAP_E_MAPREQ) {
                for (const CapInput &x : e->in)   // NVNmappingRequest: the physical pool at offset 0
                    if (x.arg == i)
                        for (uint32_t k = 0; k + 40 <= x.len; k += 40) {
                            uint64_t pool;
                            memcpy(&pool, x.bytes + k, 8);
                            if (pool) add_ref(j, e, obj_epoch(j, pool));
                        }
            }
        }
        if (j->epochs[epoch].kind == EP_REC && epoch) add_ref(j, e, obj_epoch(j, obj));   // the buffer's memory
        if (epoch && p->cls != CG_CAP_C_INIT && p->cls != CG_CAP_C_DEFAULTS && cap_obj_state_type(s->obj0)) note_named(j, e);
    }
    if (key) {
        auto it = j->keys.find(key);
        if (it != j->keys.end() && !it->second->dead && (!exact || same_call(s, it->second, e))) {
            std::vector<uint32_t> work;
            kill_entry(j, it->second, work);
            for (uint32_t id : work) kill_epochs(j, id, 0);
        }
        j->keys[key] = e;
    }
    j->order.push_back(e);
    j->total++;
    compact(j);
    return e;
}

void cap_journal_ret(CapJournal *j, CapJEntry *e, uint32_t sig, const CgCapRegs *before, uint64_t x0) {
    if (e) e->ret = x0, e->running = 0;
    const CapSig *s = cap_sig(sig);
    if (!s || !(s->p->flags & CG_CAP_F_ENDREC)) return;
    auto rt = j->cur_rec.find(before->x[0]);
    if (rt == j->cur_rec.end()) return;
    Epoch &ep = j->epochs[rt->second];
    ep.open = 0, ep.handle = x0, ep.has_handle = 1, ep.last_used = j->frame;
    auto c = j->ctl.find(before->x[0]);
    if (c != j->ctl.end()) ep.ctl_lo = c->second.first, ep.ctl_hi = c->second.second;
    j->handles[x0] = rt->second;
}

void cap_journal_used(CapJournal *j, const uint64_t *handles, uint64_t n) {
    for (uint64_t i = 0; i < n; i++) use_handle(j, nullptr, handles[i]);
}

void cap_journal_frame(CapJournal *j) {
    j->frame++;
    size_t k = 0;
    for (uint32_t id : j->rec_superseded) {
        Epoch &ep = j->epochs[id];
        if (ep.dead) continue;
        // without known control memory, by age: unused for keep frames
        if (!ep.refs && !ep.ctl_hi && j->frame - ep.last_used > j->keep) kill_epochs(j, id, 0);
        else j->rec_superseded[k++] = id;
    }
    j->rec_superseded.resize(k);
    compact(j);
}

void cap_journal_each(CapJournal *j, void (*fn)(void *, const CapJEntry *), void *user) {
    for (CapJEntry *e : j->order)
        if (!e->dead) fn(user, e);
}

uint64_t cap_journal_live(const CapJournal *j) { return j->order.size() - j->ndead; }
uint64_t cap_journal_total(const CapJournal *j) { return j->total; }
