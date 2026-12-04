// SPDX-License-Identifier: GPL-3.0-or-later
// Pipelines for back ends without fully dynamic state (pipeline.h). One map from key to pipeline, one build thread
// taking requests in order, the drawing thread only looking up (or, with sync, building what it waits for itself).
// Fault table: before each build the key is written to <cache_dir>/pipeline-building-<device>.txt and the file is
// removed after; a file left over at the start names a build that brought the process down, which goes into
// <cache_dir>/pipeline-faults-<device>.txt and is never built again on that driver.
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <string>
#include <unordered_map>
#include <unordered_set>

#include "pipeline.h"
#include "platform.h"

namespace cg {

void pipe_normalize(PipeDesc *d, uint32_t statics, uint32_t vs_inputs) {
    for (uint32_t i = d->ncolor; i < CG_MAX_COLOR; i++) d->color_fmt[i] = 0;
    uint32_t live = 0;   // attachments the pass has, and those of them that can blend (integer formats cannot: NVN
                         // ignores blending there, Vulkan forbids it)
    uint32_t blendable = 0;
    for (uint32_t i = 0; i < d->ncolor; i++)
        if (d->color_fmt[i]) live |= 1u << i, blendable |= format_color_type(d->color_fmt[i]) ? 0 : 1u << i;
    if (statics & PS_BLEND) {
        d->blend_en &= blendable;
        for (int i = 0; i < CG_MAX_COLOR; i++)
            if (!(d->blend_en >> i & 1)) memset(d->blend[i], 0, sizeof d->blend[i]);
    } else {
        d->blend_en = 0, memset(d->blend, 0, sizeof d->blend);
    }
    if (statics & PS_WRITE_MASK) {
        uint32_t m = 0;
        for (int i = 0; i < CG_MAX_COLOR; i++)
            if (live >> i & 1) m |= d->chmask & (0xfu << (4 * i));
        d->chmask = m;
    } else {
        d->chmask = 0;
    }
    if (!(statics & PS_POLYGON)) d->polygon = 0;
    if (!(statics & PS_SAMPLES)) d->samples = 0;
    if (!(statics & PS_A2C)) d->a2c = 0;
    if (!(statics & PS_DEPTH_CLAMP)) d->depth_clamp = 0;
    if (statics & PS_VERTEX) {
        d->attr_mask &= vs_inputs;
        uint32_t streams = 0;
        for (int i = 0; i < CG_MAX_VERTEX; i++)
            if (d->attr_mask >> i & 1) streams |= 1u << d->attr[i].stream;
            else d->attr[i] = CgVattr{0, 0, 0};
        for (int i = 0; i < CG_MAX_VERTEX; i++)
            if (!(streams >> i & 1)) d->stride[i] = 0, d->divisor[i] = 0;
    } else {
        d->attr_mask = 0, memset(d->attr, 0, sizeof d->attr), memset(d->stride, 0, sizeof d->stride);
        memset(d->divisor, 0, sizeof d->divisor);
    }
}

void pipe_standin(PipeDesc *d) {
    d->attr_mask = 0, memset(d->attr, 0, sizeof d->attr), memset(d->stride, 0, sizeof d->stride);
    memset(d->divisor, 0, sizeof d->divisor);
    d->standin = 1;
}

uint64_t pipe_hash(const PipeDesc &d) {
    const uint8_t *p = (const uint8_t *)&d;
    uint64_t h = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < sizeof d; i++) h = (h ^ p[i]) * 0x100000001b3ull;
    return h ? h : 1;
}

namespace {
enum { P_QUEUED = 1, P_READY = 2, P_FAILED = 3 };
struct Entry {
    PipeDesc d;
    void *pipe = nullptr;
    volatile int state = 0;
};
}   // namespace

struct Pipelines {
    PipeBackend be;
    std::string dir, id;
    void (*log)(const char *);
    PlatMutex m;
    PlatCond cv;
    PlatThread *thread = nullptr;
    volatile int quit = 0;
    std::unordered_map<uint64_t, Entry *> map;
    std::vector<uint64_t> queue;
    size_t qhead = 0;
    std::unordered_set<uint64_t> faults;
    std::vector<uint8_t> cache;
    PipeStats st = {};
    uint64_t saved_built = 0, saved_ns = 0;   // the blob was last written with this many built, at this time
    int no_blob = 0;
    Pipelines *standins = nullptr;            // (its counters in this one's log line)
    uint32_t gen = 1;                         // moves when pipelines are destroyed (PipeFront entries go)
};

static void plog(Pipelines *ps, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
static void plog(Pipelines *ps, const char *fmt, ...) {
    char b[512];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(b, sizeof b, fmt, ap);
    va_end(ap);
    if (ps->log) ps->log(b);
    else fprintf(stderr, "%s\n", b);
}

static std::string path_of(Pipelines *ps, const char *what) { return ps->dir + "/" + what + "-" + ps->id + ".txt"; }

// The driver's blob to <dir>/pipelines-<device>.bin (through a temporary file) and the counters to the log
static void save(Pipelines *ps, const char *when) {
    plat_mutex_lock(&ps->m);
    PipeStats st = ps->st;
    plat_mutex_unlock(&ps->m);
    size_t n = 0;
    if (ps->no_blob) return;   // (the stand-ins': the real ones' Pipelines saves the shared cache and logs both)
    if (!ps->dir.empty() && ps->be.cache_save) {
        // (sized by the back end: a fixed buffer stopped every save once the blob outgrew it)
        std::vector<uint8_t> b(ps->be.cache_save(ps->be.self, nullptr, 0));
        n = b.empty() ? 0 : ps->be.cache_save(ps->be.self, b.data(), b.size());
        std::string bin = ps->dir + "/pipelines-" + ps->id + ".bin", tmp = bin + ".tmp";
        if (n)
            if (FILE *f = fopen(tmp.c_str(), "wb")) {
                size_t w = fwrite(b.data(), 1, n, f);
                fclose(f);
                if (w == n) rename(tmp.c_str(), bin.c_str());
                else remove(tmp.c_str());
            }
    }
    plat_mutex_lock(&ps->m);
    ps->saved_built = st.built, ps->saved_ns = plat_now_ns();
    plat_mutex_unlock(&ps->m);
    PipeStats sst = {};
    if (ps->standins) sst = pipelines_stats(ps->standins);
    plog(ps, "core: pipelines (%s): %llu built (%llu from the driver's cache, %llu compiled; %llu failed, %llu in the "
         "fault table, %llu on the asking thread), %.2f ms the slowest, %.2f ms on average; stand-ins: %llu built (%llu "
         "compiled, %llu failed), %llu draws drawn by one; %zu bytes of the driver's cache saved", when,
         (unsigned long long)st.built, (unsigned long long)st.cache_hits, (unsigned long long)st.cache_misses,
         (unsigned long long)st.failed, (unsigned long long)st.faulted, (unsigned long long)st.sync_builds,
         st.build_max_ns / 1e6, st.built ? st.build_ns / 1e6 / (double)st.built : 0.0, (unsigned long long)sst.built,
         (unsigned long long)sst.cache_misses, (unsigned long long)sst.failed, (unsigned long long)st.standin_draws, n);
}

// Builds one (any thread), with the fault table's marker around it
static void build(Pipelines *ps, uint64_t key, Entry *e, int sync) {
    std::string marker = ps->dir.empty() ? "" : path_of(ps, "pipeline-building");
    if (!marker.empty())
        if (FILE *f = fopen(marker.c_str(), "w")) fprintf(f, "%016llx\n", (unsigned long long)key), fclose(f);
    uint64_t t0 = plat_now_ns();
    int hit = -1;
    void *p = ps->be.build(ps->be.self, e->d, &hit);
    uint64_t dt = plat_now_ns() - t0;
    if (!marker.empty()) remove(marker.c_str());
    plat_mutex_lock(&ps->m);
    e->pipe = p;
    __atomic_store_n(&e->state, p ? P_READY : P_FAILED, __ATOMIC_RELEASE);
    if (p) ps->st.built++, ps->st.cache_hits += hit == 1, ps->st.cache_misses += hit == 0;
    else ps->st.failed++;
    ps->st.build_ns += dt;
    if (dt > ps->st.build_max_ns) ps->st.build_max_ns = dt;
    if (sync) ps->st.sync_builds++, plat_cond_signal(&ps->cv);   // (the worker writes the blob)
    plat_mutex_unlock(&ps->m);
    if (!p) plog(ps, "core: pipeline %016llx of program %u could not be made", (unsigned long long)key, e->d.program);
}

// Takes the requests in order; between them, new pipelines since the blob was written are written within 10 s of the
// last write, so a run that never shuts the core down (a game's exit) keeps its builds
static void worker(void *arg) {
    Pipelines *ps = (Pipelines *)arg;
    const uint64_t every = 10000000000ull;
    plat_mutex_lock(&ps->m);
    for (;;) {
        while (!ps->quit && ps->qhead == ps->queue.size()) {
            if (ps->st.built == ps->saved_built || ps->no_blob) {
                plat_cond_wait(&ps->cv, &ps->m);
                continue;
            }
            uint64_t since = plat_now_ns() - ps->saved_ns;
            if (since < every) {
                plat_cond_wait_ns(&ps->cv, &ps->m, every - since);
                continue;
            }
            plat_mutex_unlock(&ps->m);
            save(ps, "while running");
            plat_mutex_lock(&ps->m);
        }
        if (ps->quit) break;
        uint64_t key = ps->queue[ps->qhead++];
        auto it = ps->map.find(key);
        if (it == ps->map.end()) continue;
        Entry *e = it->second;
        if (e->state != P_QUEUED) continue;   // (built by a sync draw meanwhile)
        e->state = 0;                         // claimed: sync draw waits instead of building concurrently
        plat_mutex_unlock(&ps->m);
        build(ps, key, e, 0);
        plat_mutex_lock(&ps->m);
    }
    plat_mutex_unlock(&ps->m);
}

Pipelines *pipelines_new(const PipeBackend &be, const char *cache_dir, const char *device_id, void (*log)(const char *),
                         int no_blob) {
    Pipelines *ps = new Pipelines;
    ps->be = be, ps->log = log, ps->no_blob = no_blob;
    ps->dir = cache_dir && *cache_dir ? cache_dir : "";
    ps->id = device_id ? device_id : "device";
    plat_mutex_init(&ps->m);
    plat_cond_init(&ps->cv);
    ps->saved_ns = plat_now_ns();
    if (!ps->dir.empty()) {
        plat_file_mkdir_p(ps->dir.c_str());
        std::string faults = path_of(ps, "pipeline-faults"), marker = path_of(ps, "pipeline-building");
        if (FILE *f = fopen(marker.c_str(), "r")) {   // a build the last run did not come back from
            unsigned long long k = 0;
            int ok = fscanf(f, "%llx", &k) == 1;
            fclose(f);
            remove(marker.c_str());
            if (ok)
                if (FILE *o = fopen(faults.c_str(), "a")) fprintf(o, "%016llx\n", k), fclose(o);
            if (ok) plog(ps, "core: pipeline %016llx brought the last run down while it was built: never again on this driver", k);
        }
        if (FILE *f = fopen(faults.c_str(), "r")) {
            unsigned long long k;
            while (fscanf(f, "%llx", &k) == 1) ps->faults.insert(k);
            fclose(f);
        }
        std::string bin = ps->dir + "/pipelines-" + ps->id + ".bin";
        if (FILE *f = no_blob ? nullptr : fopen(bin.c_str(), "rb")) {
            fseek(f, 0, SEEK_END);
            long n = ftell(f);
            fseek(f, 0, SEEK_SET);
            if (n > 0) {
                ps->cache.resize((size_t)n);
                if (fread(ps->cache.data(), 1, (size_t)n, f) != (size_t)n) ps->cache.clear();
            }
            fclose(f);
        }
        if (!no_blob)
            plog(ps, "core: pipelines: %zu cached bytes, %zu in the fault table (%s)", ps->cache.size(), ps->faults.size(),
                 ps->id.c_str());
    }
    ps->thread = plat_thread_new(worker, ps, "pipelines");
    return ps;
}

const void *pipelines_cache_data(Pipelines *ps, size_t *size) {
    *size = ps->cache.size();
    return ps->cache.empty() ? nullptr : ps->cache.data();
}

void pipelines_stop(Pipelines *ps) {
    if (!ps) return;
    plat_mutex_lock(&ps->m);
    ps->quit = 1;
    plat_cond_broadcast(&ps->cv);
    plat_mutex_unlock(&ps->m);
    if (ps->thread) plat_thread_join(ps->thread);
    ps->thread = nullptr;
}

void pipelines_set_standins(Pipelines *ps, Pipelines *standins) { ps->standins = standins; }

void pipelines_standin_draws(Pipelines *ps, uint64_t n) {
    plat_mutex_lock(&ps->m);
    ps->st.standin_draws += n;
    plat_mutex_unlock(&ps->m);
}

void pipelines_free(Pipelines *ps) {
    if (!ps) return;
    pipelines_stop(ps);
    save(ps, "at the end");
    for (auto &kv : ps->map) {
        if (kv.second->pipe) ps->be.destroy(ps->be.self, kv.second->pipe);
        delete kv.second;
    }
    delete ps;
}

void *pipelines_get(Pipelines *ps, const PipeDesc &d, int sync) {
    uint64_t key = pipe_hash(d);
    plat_mutex_lock(&ps->m);
    Entry *&e = ps->map[key];
    int mine = 0;
    if (!e) {
        e = new Entry;
        e->d = d;
        if (ps->faults.count(key)) {
            e->state = P_FAILED, ps->st.faulted++;
        } else if (sync) {
            e->state = 0, mine = 1;   // never queued: the worker could otherwise claim it before this thread does
        } else {
            e->state = P_QUEUED;
            ps->queue.push_back(key);
            plat_cond_signal(&ps->cv);
        }
    }
    Entry *x = e;
    int state = x->state;
    if (state == P_READY) __atomic_add_fetch(&ps->st.hits, 1, __ATOMIC_RELAXED);   // (PipeFront adds without the lock)
    if (state == P_QUEUED && sync) x->state = 0, mine = 1;   // taken: the worker skips it
    plat_mutex_unlock(&ps->m);
    if (state == P_READY) return x->pipe;
    if ((state == P_QUEUED || state == 0) && sync) {   // built here (a sync core: replays, shots), or wait if worker holds it
        if (mine) build(ps, key, x, 1);
        while (__atomic_load_n(&x->state, __ATOMIC_ACQUIRE) == 0) plat_sleep_ns(100000);
        if (__atomic_load_n(&x->state, __ATOMIC_ACQUIRE) == P_READY) return x->pipe;
    }
    plat_mutex_lock(&ps->m);
    ps->st.waits++;
    plat_mutex_unlock(&ps->m);
    return nullptr;
}

struct PipeFront {
    enum { N = 512 };   // direct-mapped (a frame of Orbitals' cutscene uses a few hundred keys)
    struct Slot {
        uint64_t h;
        uint32_t gen;
        void *pipe;   // nullptr: empty
        PipeDesc d;
    } s[N];
};

PipeFront *pipe_front_new(void) { return new PipeFront(); }
void pipe_front_free(PipeFront *f) { delete f; }

// Four independent multiply-xorshift lanes over the key's words: no long dependency chain
static uint64_t front_hash(const PipeDesc &d) {
    static_assert(sizeof(PipeDesc) % 4 == 0, "PipeDesc is made of 32-bit fields");
    const uint8_t *p = (const uint8_t *)&d;
    const size_t n = sizeof d;
    uint64_t a = 0x9e3779b97f4a7c15ull, b = 0xc2b2ae3d27d4eb4full, c = 0x165667b19e3779f9ull, e = 0x27d4eb2f165667c5ull;
    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        uint64_t w[4];
        memcpy(w, p + i, 32);
        a = (a ^ w[0]) * 0xff51afd7ed558ccdull, a ^= a >> 29;
        b = (b ^ w[1]) * 0xff51afd7ed558ccdull, b ^= b >> 29;
        c = (c ^ w[2]) * 0xff51afd7ed558ccdull, c ^= c >> 29;
        e = (e ^ w[3]) * 0xff51afd7ed558ccdull, e ^= e >> 29;
    }
    for (; i + 4 <= n; i += 4) {
        uint32_t w;
        memcpy(&w, p + i, 4);
        a = (a ^ w) * 0xc4ceb9fe1a85ec53ull, a ^= a >> 31;
    }
    uint64_t h = a ^ (b * 0x9e3779b97f4a7c15ull) ^ (c * 0xc2b2ae3d27d4eb4full) ^ (e * 0x165667b19e3779f9ull);
    h ^= h >> 33, h *= 0xff51afd7ed558ccdull, h ^= h >> 33;
    return h;
}

void *pipelines_get_front(Pipelines *ps, PipeFront *f, const PipeDesc &d, int sync) {
    if (!f) return pipelines_get(ps, d, sync);
    uint64_t h = front_hash(d);
    uint32_t gen = __atomic_load_n(&ps->gen, __ATOMIC_ACQUIRE);
    PipeFront::Slot &s = f->s[h % PipeFront::N];
    if (s.pipe && s.h == h && s.gen == gen && !memcmp(&s.d, &d, sizeof d)) {
        __atomic_add_fetch(&ps->st.hits, 1, __ATOMIC_RELAXED);
        return s.pipe;
    }
    void *pipe = pipelines_get(ps, d, sync);
    if (pipe) s.h = h, s.gen = gen, s.pipe = pipe, s.d = d;
    return pipe;
}

void pipelines_drop_program(Pipelines *ps, uint32_t program) {
    plat_mutex_lock(&ps->m);
    for (auto it = ps->map.begin(); it != ps->map.end();) {
        Entry *e = it->second;
        if (e->d.program == program && e->state != P_QUEUED && e->state != 0) {
            __atomic_add_fetch(&ps->gen, 1, __ATOMIC_RELEASE);
            if (e->pipe) ps->be.destroy(ps->be.self, e->pipe);
            delete e;
            it = ps->map.erase(it);
        } else {
            ++it;
        }
    }
    plat_mutex_unlock(&ps->m);
}

PipeStats pipelines_stats(Pipelines *ps) {
    plat_mutex_lock(&ps->m);
    PipeStats s = ps->st;
    plat_mutex_unlock(&ps->m);
    return s;
}

}   // namespace cg
