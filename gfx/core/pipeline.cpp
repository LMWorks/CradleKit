// SPDX-License-Identifier: GPL-3.0-or-later
// Pipelines for back ends without fully dynamic state (pipeline.h). One map from key to pipeline, one build thread
// taking requests in order, the drawing thread only looking up (or, with sync, building what it waits for itself).
// Fault table: before each build its stable key (the shaders and the state, no run-local program id) is written to
// <cache_dir>/pipeline-building-<device>.t<thread>.txt and the file is removed after. A file left over at the start
// names a build the last run did not come back from: a driver crash, or the game closed meanwhile. The key becomes a
// suspect (pipeline-suspects-<device>.txt) until a build of it returns; left over a second time it goes into
// pipeline-cold-faults-<device>.txt and is never built again on that driver.
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <string>
#include <unordered_map>
#include <unordered_set>

#include "pipeline.h"
#include "platform.h"
#include "platform_file_map.h"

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
enum { P_QUEUED = 1, P_READY = 2, P_FAILED = 3, P_PREBUILD = 4, P_RETRY = 5 };
struct Entry {
    PipeDesc d;
    void *pipe = nullptr;
    volatile int state = 0;
    bool restore = false;
    uint64_t stable_fault = 0;
};
struct Prebuilt {
    Entry *live = nullptr;
    bool building = false;
    bool released = false;
};
}   // namespace

PipelineKey pipeline_key(const PipeDesc &d, const uint8_t shader_key[32]) {
    PipeDesc key = d;
    key.program = 0;
    PipelineKey out{};
    memcpy(out.data(), shader_key, 32);
    out.back() = pipe_hash(key);
    return out;
}

struct Pipelines {
    PipeBackend be;
    std::string dir, id;
    void (*log)(const char *);
    PlatMutex m;
    PlatCond cv, prebuild_done;
    PlatThread *thread = nullptr;
    volatile int quit = 0;
    std::unordered_map<uint64_t, Entry *> map;
    std::map<PipelineKey, Prebuilt> prebuilt;
    std::vector<uint64_t> queue;
    size_t qhead = 0;
    std::unordered_set<uint64_t> cold_faults, suspects;   // stable keys: never built, left over once (under m)
    std::vector<uint8_t> cache;
    PipeStats st = {};
    uint64_t saved_built = 0, saved_ns = 0;   // the blob was last written with this many built, at this time
    int no_blob = 0;
    bool log_stats = true;
    bool prebuild = true;   // keyed requests enter `prebuilt` (pipelines_set_prebuild)
    Pipelines *standins = nullptr;            // (its counters in this one's log line)
    uint32_t gen = 1;                         // moves when pipelines are destroyed (PipeFront entries go)
};

static void plog(Pipelines *ps, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
static void plog(Pipelines *ps, const char *fmt, ...) {
    if (!ps) return;
    char buf[512];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    if (ps->be.log) ps->be.log(ps->be.self, buf);
    else if (ps->log) ps->log(buf);
    else fprintf(stderr, "%s\n", buf);
}

static std::string path_of(Pipelines *ps, const char *what) { return ps->dir + "/" + what + "-" + ps->id + ".txt"; }

static uint64_t stable_fault_key(const PipelineKey &key) {
    const uint64_t hash = key[0] ^ key.back();
    return hash ? hash : 1;
}

static bool faulted(Pipelines *ps, uint64_t stable) { return stable && ps->cold_faults.count(stable); }

// The calling thread's marker: builds run on several threads at once
static std::string marker_of(Pipelines *ps, const char *what) {
    return ps->dir + "/" + what + "-" + ps->id + ".t" + std::to_string(plat_thread_id()) + ".txt";
}

static void marker_write(const std::string &path, uint64_t stable) {
    char line[24];
    const int n = snprintf(line, sizeof line, "%016llx\n", (unsigned long long)stable);
    plat_file_write(path.c_str(), line, (size_t)n);
}

static void keys_read(const std::string &path, std::unordered_set<uint64_t> &out) {
    uint64_t size = 0;
    uint8_t *text = plat_file_read(path.c_str(), &size);
    if (!text) return;
    for (const char *s = (const char *)text; *s;) {
        char *end;
        const uint64_t key = strtoull(s, &end, 16);
        if (end == s) break;
        out.insert(key), s = end;
    }
    free(text);
}

static void suspects_write(Pipelines *ps) {
    const std::string path = path_of(ps, "pipeline-suspects");
    if (ps->suspects.empty()) {
        plat_file_delete(path.c_str());
        return;
    }
    std::string text;
    for (uint64_t key : ps->suspects) {
        char line[24];
        text.append(line, (size_t)snprintf(line, sizeof line, "%016llx\n", (unsigned long long)key));
    }
    plat_file_write_cache(path.c_str(), text.data(), text.size());
}

// m held: a build of the key returned, so it did not bring the process down
static void suspect_clear(Pipelines *ps, uint64_t stable) {
    if (!ps->suspects.empty() && ps->suspects.erase(stable)) suspects_write(ps);
}

// The markers the last run left behind, then the table. A marker is <what>-<id>.t<thread>.txt with the stable key;
// older versions wrote one <what>-<id>.txt, for a live build "<run-local key>[ <stable key>]". Run-local keys (those
// markers without a stable key, and pipeline-faults-<id>.txt) name other pipelines in this run: not used.
static void faults_load(Pipelines *ps) {
    const std::string faults = path_of(ps, "pipeline-cold-faults");
    keys_read(faults, ps->cold_faults);
    keys_read(path_of(ps, "pipeline-suspects"), ps->suspects);
    std::unordered_set<uint64_t> left;   // (a key left over by two threads counts once)
    struct Found {
        std::string live, cold;
        std::vector<std::string> names;
    } found{"pipeline-building-" + ps->id + ".t", "pipeline-cold-building-" + ps->id + ".t", {}};
    plat_file_list(ps->dir.c_str(), ".txt", [](const char *name, void *user) {
        auto &f = *static_cast<Found *>(user);
        const std::string s(name);
        if (s.rfind(f.live, 0) == 0 || s.rfind(f.cold, 0) == 0) f.names.push_back(s);
        return 1;
    }, &found);
    for (const std::string &name : found.names) {
        const std::string path = ps->dir + "/" + name;
        keys_read(path, left);
        plat_file_delete(path.c_str());
    }
    const std::string old_cold = path_of(ps, "pipeline-cold-building"), old_live = path_of(ps, "pipeline-building");
    keys_read(old_cold, left);
    plat_file_delete(old_cold.c_str());
    uint64_t size = 0;
    if (uint8_t *text = plat_file_read(old_live.c_str(), &size)) {
        unsigned long long live = 0, stable = 0;
        if (sscanf((const char *)text, "%llx %llx", &live, &stable) == 2) left.insert(stable);
        free(text);
        plat_file_delete(old_live.c_str());
    }
    left.erase(0);
    for (uint64_t key : left) {
        if (ps->cold_faults.count(key)) continue;
        if (ps->suspects.insert(key).second) {
            plog(ps, "core: pipeline %016llx: the last run ended while it was built; again, and it is not built any more",
                 (unsigned long long)key);
            continue;
        }
        ps->suspects.erase(key), ps->cold_faults.insert(key);
        char line[24];
        const int n = snprintf(line, sizeof line, "%016llx\n", (unsigned long long)key);
        file_append(faults.c_str(), line, (size_t)n);
        plog(ps, "core: pipeline %016llx: two runs ended while it was built: never again on this driver",
             (unsigned long long)key);
    }
    if (!left.empty()) suspects_write(ps);
}

static bool compact_cache_io() {
    static const bool enabled = [] {
        const char *value = getenv("CG_VK_COMPACT_CACHE_IO");
        return !value || strcmp(value, "0");
    }();
    return enabled;
}

// Vulkan serializes into a single span. On hosts, use the temporary cache file as that span.
static size_t save_blob(Pipelines *ps, const std::string &bin) {
    const size_t capacity = ps->be.cache_save(ps->be.self, nullptr, 0);
    if (!capacity) return 0;
#ifndef __PROSPERO__
    if (compact_cache_io()) {
        const std::string tmp = bin + "." + std::to_string(plat_process_id()) + "." +
                                std::to_string(plat_thread_id()) + ".tmp";
        int err = PLAT_FS_OK;
        PlatFile *created = plat_fs_create(tmp.c_str(), &err);
        // This name belongs to the calling process and thread.
        if (!created && err == PLAT_FS_EXISTS && plat_fs_unlink(tmp.c_str()) == PLAT_FS_OK)
            created = plat_fs_create(tmp.c_str(), nullptr);
        if (created) {
            plat_file_close(created);
            size_t n = 0;
            if (PlatFile *file = plat_fs_open(tmp.c_str(), 1, nullptr)) {
                if (plat_file_set_size(file, capacity) == PLAT_FS_OK) {
                    if (void *mapped = plat_file_map_write(file, capacity)) {
                        n = ps->be.cache_save(ps->be.self, mapped, capacity);
                        plat_file_unmap_write(mapped, capacity);
                        if (n > capacity || (n && n != capacity && plat_file_set_size(file, n) != PLAT_FS_OK))
                            n = 0;
                    }
                }
                plat_file_close(file);
            }
            if (n && plat_file_replace_cache(tmp.c_str(), bin.c_str())) return n;
            plat_file_delete(tmp.c_str());
        }
    }
#endif
    // Fall back to a scoped save buffer when the file mapping path fails.
    std::vector<uint8_t> bytes(capacity);
    const size_t n = ps->be.cache_save(ps->be.self, bytes.data(), capacity);
    return n && n <= capacity && plat_file_write_cache(bin.c_str(), bytes.data(), n) ? n : 0;
}

// The driver's blob to <dir>/pipelines-<device>.bin (through a temporary file) and the counters to the log
static void save(Pipelines *ps, const char *when) {
    plat_mutex_lock(&ps->m);
    PipeStats st = ps->st;
    plat_mutex_unlock(&ps->m);
    size_t n = 0;
    if (!ps->log_stats) return;   // the main Pipelines logs both sets of counters
    if (!ps->no_blob && !ps->dir.empty() && ps->be.cache_save)
        n = save_blob(ps, ps->dir + "/pipelines-" + ps->id + ".bin");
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
    // (no marker without a stable key: the next run could not tell which pipeline it names)
    const std::string marker = ps->dir.empty() || !e->stable_fault ? "" : marker_of(ps, "pipeline-building");
    if (!marker.empty()) marker_write(marker, e->stable_fault);
    uint64_t t0 = plat_now_ns();
    int hit = -1;
    void *p = ps->be.build(ps->be.self, e->d, &hit);
    uint64_t dt = plat_now_ns() - t0;
    if (!marker.empty()) plat_file_delete(marker.c_str());
    plat_mutex_lock(&ps->m);
    if (!marker.empty()) suspect_clear(ps, e->stable_fault);
    e->pipe = p;
    __atomic_store_n(&e->state, p ? P_READY : P_FAILED, __ATOMIC_RELEASE);
    if (p) ps->st.built++, ps->st.cache_hits += hit == 1, ps->st.cache_misses += hit == 0;
    else ps->st.failed++;
    ps->st.build_ns += dt;
    if (dt > ps->st.build_max_ns) ps->st.build_max_ns = dt;
    if (p && e->restore) ps->st.restored++;
    if (p && hit == 1) {
        ps->st.cached_build_ns += dt;
        ps->st.cached_builds++;
        ps->st.cached_build_max_ns = std::max(ps->st.cached_build_max_ns, dt);
    }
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
            if (ps->st.built == ps->saved_built || !ps->log_stats) {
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
        if (ps->qhead == ps->queue.size()) ps->queue.clear(), ps->qhead = 0;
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
                         int no_blob, bool log_stats) {
    Pipelines *ps = new Pipelines;
    ps->be = be, ps->log = log, ps->no_blob = no_blob, ps->log_stats = log_stats;
    ps->dir = cache_dir && *cache_dir ? cache_dir : "";
    ps->id = device_id ? device_id : "device";
    plat_mutex_init(&ps->m);
    plat_cond_init(&ps->cv);
    plat_cond_init(&ps->prebuild_done);
    ps->saved_ns = plat_now_ns();
    if (!ps->dir.empty()) {
        plat_file_mkdir_p(ps->dir.c_str());
        faults_load(ps);
        std::string bin = ps->dir + "/pipelines-" + ps->id + ".bin";
        if (log_stats) plat_file_atomic_cleanup(bin.c_str());
        const int64_t bytes = no_blob ? -1 : plat_file_size(bin.c_str());
        if (PlatFile *f = bytes > 0 ? plat_file_open(bin.c_str()) : nullptr) {
            ps->cache.resize((size_t)bytes);
            for (size_t at = 0; at < ps->cache.size();) {
                const uint32_t part = (uint32_t)std::min<size_t>(ps->cache.size() - at, 1u << 30);
                const int64_t got = plat_file_pread(f, ps->cache.data() + at, part, at);
                if (got <= 0) {
                    ps->cache.clear();
                    break;
                }
                at += (size_t)got;
            }
            plat_file_close(f);
        }
        if (log_stats)
            plog(ps, "core: pipelines: %zu cached bytes, %zu in the fault table (%s)", ps->cache.size(), ps->cold_faults.size(),
                 ps->id.c_str());
    }
    ps->thread = plat_thread_new(worker, ps, "pipelines");
    return ps;
}

const void *pipelines_cache_data(Pipelines *ps, size_t *size) {
    *size = ps->cache.size();
    return ps->cache.empty() ? nullptr : ps->cache.data();
}

void pipelines_cache_consumed(Pipelines *ps) {
    if (compact_cache_io()) std::vector<uint8_t>().swap(ps->cache);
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
void pipelines_set_prebuild(Pipelines *ps, bool on) { ps->prebuild = on; }

PrebuildPipeline pipelines_cold_begin(Pipelines *ps, const PipelineKey &key, const PipeDesc &) {
    const uint64_t marker_key = stable_fault_key(key);
    plat_mutex_lock(&ps->m);
    if (faulted(ps, marker_key)) {
        ps->st.faulted++;
        plat_mutex_unlock(&ps->m);
        return PrebuildPipeline::Faulted;
    }
    Prebuilt &p = ps->prebuilt[key];
    if (p.live || p.released || p.building) {
        plat_mutex_unlock(&ps->m);
        return PrebuildPipeline::AlreadyRequested;
    }
    p.building = true;
    plat_mutex_unlock(&ps->m);
    if (!ps->dir.empty()) marker_write(marker_of(ps, "pipeline-cold-building"), marker_key);
    return PrebuildPipeline::Build;
}

bool pipelines_cold_result(Pipelines *ps, const PipelineKey &key, void *pipeline, int hit, uint64_t ns) {
    if (!ps->dir.empty()) plat_file_delete(marker_of(ps, "pipeline-cold-building").c_str());   // (cold_begin's thread)
    plat_mutex_lock(&ps->m);
    if (!ps->dir.empty()) suspect_clear(ps, stable_fault_key(key));
    Prebuilt &p = ps->prebuilt.at(key);
    p.building = false;
    if (pipeline) ps->st.built++, ps->st.cache_hits += hit == 1, ps->st.cache_misses += hit == 0;
    else ps->st.failed++;
    ps->st.build_ns += ns;
    if (ns > ps->st.build_max_ns) ps->st.build_max_ns = ns;
    if (p.live && p.live->state == P_PREBUILD) {
        // The draw requested this variant during prebuild. Hand it the pipeline that was just created.
        p.live->pipe = pipeline;
        __atomic_store_n(&p.live->state, pipeline ? P_READY : P_RETRY, __ATOMIC_RELEASE);
        plat_cond_broadcast(&ps->prebuild_done);
        pipeline = nullptr;
    } else if (!p.live) {
        p.released = pipeline != nullptr;
    }
    plat_mutex_unlock(&ps->m);
    if (pipeline) ps->be.destroy(ps->be.self, pipeline);
    return pipeline != nullptr;
}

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

static Entry *get(Pipelines *ps, const PipeDesc &d, int sync, const uint8_t *shader_key) {
    uint64_t key = pipe_hash(d);
    plat_mutex_lock(&ps->m);
    Entry *&e = ps->map[key];
    int mine = 0;
    if (!e) {
        e = new Entry;
        e->d = d;
        if (shader_key) {
            const auto stable_key = pipeline_key(d, shader_key);
            e->stable_fault = stable_fault_key(stable_key);
            if (ps->prebuild) {
                Prebuilt *warm = &ps->prebuilt[stable_key];
                // Only a request concurrent with the private build can consume its object.
                if (warm->building && !warm->live) {
                    e->state = P_PREBUILD;
                    ps->st.prebuild_waits++;
                }
                e->restore = warm->released;
                if (!warm->live) warm->live = e;
                sync |= e->restore;
            }
        }
        if (faulted(ps, e->stable_fault)) {
            e->state = P_FAILED, ps->st.faulted++;
        } else if (e->state == P_PREBUILD) {
            // The prebuild completes this entry, or asks the drawing thread to retry it.
        } else if (sync) {
            e->state = 0, mine = 1;   // never queued: the worker could otherwise claim it before this thread does
        } else {
            e->state = P_QUEUED;
            ps->queue.push_back(key);
            plat_cond_signal(&ps->cv);
        }
    }
    Entry *x = e;
    while (x->state == P_PREBUILD) plat_cond_wait(&ps->prebuild_done, &ps->m);
    int state = x->state;
    if (state == P_RETRY) {
        if (faulted(ps, x->stable_fault)) x->state = state = P_FAILED, ps->st.faulted++;
        else x->state = state = 0, mine = 1, sync = 1;
    }
    sync |= x->restore;
    if (state == P_READY) __atomic_add_fetch(&ps->st.hits, 1, __ATOMIC_RELAXED);   // (PipeFront adds without the lock)
    if (state == P_QUEUED && sync) x->state = 0, mine = 1;   // taken: the worker skips it
    plat_mutex_unlock(&ps->m);
    if (state == P_READY) return x;
    if ((state == P_QUEUED || state == 0) && sync) {   // built here (a sync core: replays, shots), or wait if worker holds it
        if (mine) build(ps, key, x, 1);
        while (__atomic_load_n(&x->state, __ATOMIC_ACQUIRE) == 0) plat_sleep_ns(100000);
        if (__atomic_load_n(&x->state, __ATOMIC_ACQUIRE) == P_READY) return x;
    }
    plat_mutex_lock(&ps->m);
    ps->st.waits++;
    plat_mutex_unlock(&ps->m);
    return nullptr;
}

void *pipelines_get(Pipelines *ps, const PipeDesc &d, int sync, const uint8_t *shader_key) {
    Entry *entry = get(ps, d, sync, shader_key);
    return entry ? entry->pipe : nullptr;
}

struct PipeFront {
    enum { N = 512 };   // direct-mapped (a frame of Orbitals' cutscene uses a few hundred keys)
    struct Slot {
        uint64_t h;
        uint32_t gen;
        Entry *entry;   // nullptr: empty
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

void *pipelines_get_front(Pipelines *ps, PipeFront *f, const PipeDesc &d, int sync, const uint8_t *shader_key) {
    if (!f) {
        Entry *entry = get(ps, d, sync, shader_key);
        return entry ? entry->pipe : nullptr;
    }
    uint64_t h = front_hash(d);
    uint32_t gen = __atomic_load_n(&ps->gen, __ATOMIC_ACQUIRE);
    PipeFront::Slot &s = f->s[h % PipeFront::N];
    if (s.entry && s.h == h && s.gen == gen && !memcmp(&s.d, &d, sizeof d)) {
        __atomic_add_fetch(&ps->st.hits, 1, __ATOMIC_RELAXED);
        return s.entry->pipe;
    }
    Entry *entry = get(ps, d, sync, shader_key);
    if (entry) s.h = h, s.gen = gen, s.entry = entry, s.d = d;
    return entry ? entry->pipe : nullptr;
}

PipeFormats pipe_formats(const Pass &pass) {
    PipeFormats formats;
    formats.count = pass.ncolor;
    for (uint32_t i = 0; i < pass.ncolor; ++i)
        if (pass.has_color[i])
            formats.color[i] = pass.color[i].view.format ? pass.color[i].view.format : pass.color[i].img.format;
    if (pass.has_depth) formats.depth = pass.depth.view.format ? pass.depth.view.format : pass.depth.img.format;
    return formats;
}

void *pipelines_get_compact(Pipelines *ps, PipeCompactFront &front, const PipeFormats &formats,
                            uint32_t program, uint8_t topology, uint8_t variant, bool standin, int sync,
                            uint64_t *wait_ns, const uint8_t *shader_key) {
    const uint32_t kind = topology | (uint32_t(variant) << 8) | (uint32_t(standin) << 16);
    uint32_t hash = program * 0x9e3779b9u ^ kind * 0x85ebca6bu ^
                    formats.color[0] * 0xc2b2ae35u ^ formats.depth * 0x27d4eb2fu;
    hash ^= hash >> 16;
    auto &slot = front.slots[hash % PipeCompactFront::N];
    const uint32_t generation = __atomic_load_n(&ps->gen, __ATOMIC_ACQUIRE);
    if (slot.pipe && slot.owner == ps && slot.generation == generation &&
        slot.program == program && slot.kind == kind && slot.formats == formats) {
        __atomic_add_fetch(&ps->st.hits, 1, __ATOMIC_RELAXED);
        return slot.pipe;
    }

    const uint64_t t0 = wait_ns ? plat_now_ns() : 0;
    PipeDesc d;
    memset(&d, 0, sizeof d);
    d.program = program, d.topo_class = topology, d.variant = variant, d.standin = standin;
    d.ncolor = uint8_t(formats.count), d.depth_fmt = formats.depth;
    std::copy(formats.color.begin(), formats.color.end(), d.color_fmt);
    Entry *entry = get(ps, d, sync, shader_key);
    if (wait_ns) *wait_ns += plat_now_ns() - t0;
    // The backing table uses the full hash. Never return a different descriptor on collision.
    if (!entry || memcmp(&entry->d, &d, sizeof d)) return nullptr;
    slot = {formats, ps, entry->pipe, generation, program, kind};
    return slot.pipe;
}

void pipelines_drop_program(Pipelines *ps, uint32_t program) {
    plat_mutex_lock(&ps->m);
    for (auto it = ps->map.begin(); it != ps->map.end();) {
        Entry *e = it->second;
        if (e->d.program == program && e->state != P_QUEUED && e->state != P_PREBUILD && e->state != 0) {
            for (auto &kv : ps->prebuilt)
                if (kv.second.live == e) kv.second.live = nullptr;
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
