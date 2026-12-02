// SPDX-License-Identifier: GPL-3.0-or-later
// The core object (cradlegfx/core.h): settings, the bindless table, programs, the pass builder per batch, the back end
// below it, fences and the frame counters with their periodic log line.
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>

#include <string>
#include <unordered_map>

#include "core_int.h"
#include "manifest.h"
#include "pipeline.h"
#include "platform.h"
#include "program.h"

using namespace cg;

struct CgCore {
    CgCoreConfig cfg;
    CgCoreHost host;
    Bindless bt;
    Programs *progs = nullptr;
    Schedule sched;
    BuildState bstate;
    Backend *be = nullptr;
    uint64_t fence = 0, fence_cpu = 0;   // the last submitted; without a device every batch is done at once
    CgCoreFrameStats frame, last, total;
    uint64_t frame_t0 = 0;
    // present to present on the host, over the counter line's window: the frame time a player sees, and its hitches
    uint64_t present_ns = 0, gap_sum = 0, gap_max = 0, gap_n = 0, gap_long = 0, run_long = 0;
    char name[128] = "";
    // scratch memory for versions (pass.cpp): SCRATCH_SLOTS windows taken in turn, one a batch, each free again
    // when the batch that used it is done
    int scratch = 0, scratch_slot = 0;
    uint64_t scratch_fence[4] = {};
    Manifest *manifest = nullptr;
    std::string cache_dir;
    // the prebuild (cg_core_prebuild): its thread when it runs in the background, its counts
    PlatThread *prebuild_thread = nullptr;
    std::string prebuild_path;
    volatile int prebuild_quit = 0;
    PlatMutex prebuild_m;
    CgCorePrebuildStats prebuild = {};
};
static const uint64_t SCRATCH_BASE = 1ull << 56, SCRATCH_SLOT_BYTES = 128ull << 20;
static const int SCRATCH_SLOTS = 4;

static CgCore *log_core;   // the log of the core being made, for the program builder's lines

static void core_log(CgCore *c, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
static void core_log(CgCore *c, const char *fmt, ...) {
    char b[1024];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(b, sizeof b, fmt, ap);
    va_end(ap);
    if (c && c->host.log) c->host.log(c->host.user, b);
    else fprintf(stderr, "%s\n", b);
}

static void prog_log(const char *line) { core_log(log_core, "%s", line); }

// ---- the prebuild (cradlegfx/core.h cg_core_prebuild; gfx/core/README.md, "Offline prebuild")

static void prebuild_add(CgCore *c, uint64_t CgCorePrebuildStats::*f, uint64_t n = 1) {
    plat_mutex_lock(&c->prebuild_m);
    c->prebuild.*f += n;
    plat_mutex_unlock(&c->prebuild_m);
}

// The manifest's programs, then its draw states' pipelines, on this thread. A program whose build took a process down
// (its hash left in <cache_dir>/prebuild-building-<device>.txt) goes into prebuild-faults-<device>.txt and is never
// built again on that driver; the pipelines have their own fault table (pipeline.cpp).
static int prebuild_run(CgCore *c, const char *path) {
    uint64_t t0 = plat_now_ns();
    ManifestData md;
    int r = manifest_read(path, &md);
    if (r <= 0) {
        core_log(c, "core: prebuild: %s %s", path, r < 0 ? "cannot be read" : "is not a manifest of this version");
        plat_mutex_lock(&c->prebuild_m);
        c->prebuild.done = 1;
        plat_mutex_unlock(&c->prebuild_m);
        return 0;
    }
    plat_mutex_lock(&c->prebuild_m);
    c->prebuild.programs = md.programs.size(), c->prebuild.draws = md.draws.size();
    plat_mutex_unlock(&c->prebuild_m);
    std::string id = c->be && c->be->device_id ? c->be->device_id(c->be->self) : "none";
    std::string marker, faults;
    std::unordered_map<std::string, int> faulted;
    if (!c->cache_dir.empty()) {
        marker = c->cache_dir + "/prebuild-building-" + id + ".txt", faults = c->cache_dir + "/prebuild-faults-" + id + ".txt";
        uint64_t n = 0;
        if (uint8_t *t = plat_file_read(marker.c_str(), &n)) {   // a program build the last run did not come back from
            if (FILE *f = fopen(faults.c_str(), "a")) fprintf(f, "%.32s\n", (const char *)t), fclose(f);
            core_log(c, "core: prebuild: program %.32s brought the last run down while it was built: never again on this driver",
                     (const char *)t);
            free(t);
            plat_file_delete(marker.c_str());
        }
        if (uint8_t *t = plat_file_read(faults.c_str(), &n)) {
            for (const char *s = (const char *)t; *s;) {
                const char *nl = strchr(s, '\n');
                std::string line(s, nl ? (size_t)(nl - s) : strlen(s));
                if (line.size() >= 32) faulted[line.substr(0, 32)] = 1;
                s = nl ? nl + 1 : s + strlen(s);
            }
            free(t);
        }
    }
    PipeStats r0 = {}, s0 = {};
    if (c->be && c->be->pipe_stats) c->be->pipe_stats(c->be->self, &r0, &s0);
    uint64_t oc0 = 0, om0 = 0;
    if (c->be && c->be->object_stats) c->be->object_stats(c->be->self, &oc0, &om0);
    std::unordered_map<std::string, uint32_t> ids;
    for (const ManifestProgram &mp : md.programs) {
        if (c->prebuild_quit) break;
        std::string h = hex16(mp.hash);
        if (faulted.count(h)) {
            prebuild_add(c, &CgCorePrebuildStats::programs_faulted);
            continue;
        }
        std::vector<uint8_t> ctl[CG_STAGES], code[CG_STAGES];
        CgStageCode sc[CG_STAGES];
        int n = 0, missing = 0;
        for (int s = 0; s < CG_STAGES; s++) {
            if (!(mp.present >> s & 1)) continue;
            uint32_t st = 0;
            if (!manifest_stage_load(path, mp.stage_hash[s], &st, &ctl[s], &code[s]) || st != (uint32_t)s) {
                missing = 1;
                break;
            }
            sc[n++] = CgStageCode{st, ctl[s].data(), code[s].data(), (uint32_t)code[s].size(), (uint32_t)ctl[s].size()};
        }
        if (missing) {
            prebuild_add(c, &CgCorePrebuildStats::programs_missing);
            continue;
        }
        uint32_t pid = programs_add(c->progs, sc, n, mp.depth_zero);
        Program *p = programs_get(c->progs, pid);
        if (p && memcmp(p->hash, mp.hash, 16))   // (another translator version keys its stages otherwise: still built)
            core_log(c, "core: prebuild: program %s came back as %s", h.c_str(), hex16(p->hash).c_str());
        if (!marker.empty())
            if (FILE *f = fopen(marker.c_str(), "w")) fprintf(f, "%s\n", h.c_str()), fclose(f);
        int ok = programs_ready(c->progs, pid, 1);
        if (!marker.empty()) plat_file_delete(marker.c_str());
        prebuild_add(c, ok ? &CgCorePrebuildStats::programs_built : &CgCorePrebuildStats::programs_failed);
        if (ok) ids[h] = pid;
    }
    for (const ManifestDraw &d : md.draws) {
        if (c->prebuild_quit) break;
        auto it = ids.find(hex16(d.program));
        if (it == ids.end() || !c->be || !c->be->prebuild_draw) {
            prebuild_add(c, &CgCorePrebuildStats::skipped);
            continue;
        }
        Program *p = programs_get(c->progs, it->second);
        manifest_draw(c->manifest, p->hash, d.k);   // (this cache dir's manifest holds what it was built from)
        c->be->prebuild_draw(c->be->self, p, d.k, 1);
    }
    PipeStats r1 = {}, s1 = {};
    if (c->be && c->be->pipe_stats) c->be->pipe_stats(c->be->self, &r1, &s1);
    uint64_t oc1 = 0, om1 = 0;
    if (c->be && c->be->object_stats) c->be->object_stats(c->be->self, &oc1, &om1);
    plat_mutex_lock(&c->prebuild_m);
    CgCorePrebuildStats &st = c->prebuild;
    st.pipelines_built = r1.built - r0.built, st.pipelines_failed = r1.failed - r0.failed;
    st.pipelines_faulted = r1.faulted - r0.faulted, st.pipelines_cached = r1.cache_hits - r0.cache_hits;
    st.pipelines_compiled = r1.cache_misses - r0.cache_misses;
    st.standins_built = s1.built - s0.built, st.standins_failed = s1.failed - s0.failed;
    st.objects_cached = oc1 - oc0, st.objects_compiled = om1 - om0;
    st.ns = plat_now_ns() - t0, st.done = 1;
    CgCorePrebuildStats out = st;
    plat_mutex_unlock(&c->prebuild_m);
    core_log(c, "core: prebuild of %s: %llu programs (%llu built, %llu failed, %llu in the fault table, %llu without their "
             "stages; shader objects: %llu stages from the kept binaries, %llu compiled), %llu draw states (%llu skipped): "
             "%llu pipelines built (%llu from the driver's cache, %llu compiled; %llu failed, %llu in the fault table), %llu "
             "stand-ins built (%llu failed), %.2f s",
             path, (unsigned long long)out.programs, (unsigned long long)out.programs_built,
             (unsigned long long)out.programs_failed, (unsigned long long)out.programs_faulted,
             (unsigned long long)out.programs_missing, (unsigned long long)out.objects_cached,
             (unsigned long long)out.objects_compiled, (unsigned long long)out.draws, (unsigned long long)out.skipped,
             (unsigned long long)out.pipelines_built, (unsigned long long)out.pipelines_cached,
             (unsigned long long)out.pipelines_compiled, (unsigned long long)out.pipelines_failed,
             (unsigned long long)out.pipelines_faulted, (unsigned long long)out.standins_built,
             (unsigned long long)out.standins_failed, out.ns / 1e9);
    return 1;
}

static void prebuild_thread(void *arg) {
    CgCore *c = (CgCore *)arg;
    prebuild_run(c, c->prebuild_path.c_str());
}

static void manifest_log(const char *line) { core_log(log_core, "%s", line); }

// The pass builder's CPU bytes (BuildEnv.cpu_bytes): a CPU-visible pool's guest memory is at the GPU address
static const uint8_t *cpu_bytes(void *user, uint64_t addr, uint64_t size) {
    Backend *be = (Backend *)user;
    return be->cpu_visible && be->cpu_visible(be->self, addr, size) ? (const uint8_t *)(uintptr_t)addr : nullptr;
}

// The frame dump (CgCoreConfig.dump_frame): each pass's 8-bit colour attachments, read back after the batch
static void dump_passes(CgCore *c, uint64_t batch) {
    const Schedule &s = c->sched;
    for (size_t p = 0; p < s.passes.size(); p++)
        if (s.passes[p].begun_by == SPLIT_DEP)
            core_log(c, "core: dump pass %zu begun by op %u meeting %s at %#llx+%#llx", p, s.passes[p].split_op,
                     s.passes[p].split_met == 1 ? "reads" : s.passes[p].split_met == 2 ? "attachments" : "attachments (read)",
                     (unsigned long long)s.passes[p].split_addr, (unsigned long long)s.passes[p].split_size);
    for (size_t p = 0; p < s.passes.size(); p++)
        for (uint32_t k = 0; k < s.passes[p].ncolor; k++) {
            if (!s.passes[p].has_color[k]) continue;
            const Attach &a = s.passes[p].color[k];
            const FormatInfo fi = format_info(a.img.format);
            if (fi.bw != 1 || !fi.bpb) continue;
            if (fi.bpb != 4) {   // (other formats: how much of it is not zero, for the log)
                std::vector<uint8_t> raw((size_t)a.w * a.h * fi.bpb);
                CgRegion r = {0, 0, 0, (int)a.w, (int)a.h, 1};
                if (!c->be->read_image(c->be->self, &a.img, &a.view, &r, raw.data(), (uint64_t)a.w * fi.bpb, raw.size())) continue;
                size_t nz = 0;
                for (uint8_t b : raw) nz += b != 0;
                core_log(c, "core: dump pass %zu colour %u: format %#x, %ux%u at %#llx, %u draws, %.1f%% of its bytes not zero", p, k,
                         a.img.format, a.w, a.h, (unsigned long long)a.img.addr, s.passes[p].draws, 100.0 * nz / (raw.size() ? raw.size() : 1));
                continue;
            }
            std::vector<uint8_t> px((size_t)a.w * a.h * 4);
            CgRegion r = {0, 0, 0, (int)a.w, (int)a.h, 1};
            if (!c->be->read_image(c->be->self, &a.img, &a.view, &r, px.data(), (uint64_t)a.w * 4, px.size())) continue;
            char path[1024];
            snprintf(path, sizeof path, "%s/f%04llu-b%llu-p%02zu-c%u.rgba", c->cfg.dump_dir ? c->cfg.dump_dir : ".",
                     (unsigned long long)c->total.frames + 1, (unsigned long long)batch, p, k);
            FILE *f = fopen(path, "wb");
            if (!f) continue;
            uint32_t wh[2] = {a.w, a.h};
            fwrite(wh, 4, 2, f), fwrite(px.data(), 1, px.size(), f);
            fclose(f);
            core_log(c, "core: dump %s (format %#x, %ux%u at %#llx, %u draws, load %s; depth %s %#x at %#llx load %s)", path,
                     a.img.format, a.w, a.h, (unsigned long long)a.img.addr, s.passes[p].draws,
                     s.passes[p].load[k] == LOAD_CLEAR ? "clear" : "load", s.passes[p].has_depth ? "yes" : "no",
                     s.passes[p].depth.img.format, (unsigned long long)s.passes[p].depth.img.addr,
                     s.passes[p].load_depth == LOAD_CLEAR ? "clear" : "load");
        }
}

extern "C" {

void cg_core_mem_info(CgCore *c, CgCoreMemInfo *out) {
    memset(out, 0, sizeof *out);
    if (c->be && c->be->mem_info) c->be->mem_info(c->be->self, out);
}

static const char *mem_name(CgCore *c) {
    CgCoreMemInfo m;
    cg_core_mem_info(c, &m);
    return m.mode == CG_MEM_IMPORT ? "import (the guest pages are the pools' memory; written images uploaded again)"
                                   : "mirror (device-local, written pages through a staging ring)";
}

CgCore *cg_core_create(const CgCoreConfig *cfg, const CgCoreHost *host, const char **why) {
    static const char *none = "";
    if (why) *why = none;
    CgCore *c = new CgCore;
    c->cfg = *cfg;
    if (host) c->host = *host;
    else memset(&c->host, 0, sizeof c->host);
    memset(&c->frame, 0, sizeof c->frame), memset(&c->last, 0, sizeof c->last), memset(&c->total, 0, sizeof c->total);
    if (!c->cfg.log_every) c->cfg.log_every = 60;
    log_core = c;
    BuildFn bf = nullptr;
    ReleaseFn rf = nullptr;
    void *bs = nullptr;
    if (cfg->device == CG_DEVICE_VULKAN) {
        c->be = vk_backend_new(&c->cfg, &c->host, why);
        if (!c->be) {
            delete c;
            return nullptr;
        }
        snprintf(c->name, sizeof c->name, "%s", c->be->device_name(c->be->self));
        bf = c->be->program_build, rf = c->be->program_release, bs = c->be->self;
    }
    if (c->be && !cfg->no_version && !cfg->no_hoist) {
        c->be->pool_add(c->be->self, SCRATCH_BASE, SCRATCH_SLOT_BYTES * SCRATCH_SLOTS, 0);
        c->scratch = 1;
    }
    plat_mutex_init(&c->prebuild_m);
    c->cache_dir = cfg->cache_dir ? cfg->cache_dir : "";
    c->cfg.cache_dir = c->cache_dir.empty() ? nullptr : c->cache_dir.c_str();   // (the caller's string may go)
    if (!cfg->no_manifest) c->manifest = manifest_open(c->cfg.cache_dir, manifest_log);
    ProgramsConfig pc = {cfg->depth_mode_zero, cfg->sync_pipelines, c->be ? c->be->emulate_geometry : 0,
                         c->be ? c->be->standins : 0, bf, rf, bs, prog_log, c->manifest};
    c->progs = programs_new(pc);
    if (c->be && c->be->set_programs) c->be->set_programs(c->be->self, c->progs);
    core_log(c, "core: made: device %s, memory %s, passes: target merge %s, hoist %s, clear as load %s, versions %s, "
             "narrow barriers %s%s",
             c->name[0] ? c->name : "none",
             cfg->device == CG_DEVICE_NONE ? "none" : mem_name(c),
             cfg->no_target_merge ? "off" : "on", cfg->no_hoist ? "off" : "on", cfg->no_clear_load ? "off" : "on",
             cfg->no_version || cfg->no_hoist ? "off" : c->be ? "on" : "on (no device: not run)",
             cfg->no_narrow_barriers ? "off" : "on",
             cfg->sync_pipelines ? ", programs built when first drawn (sync)" : "");
    c->frame_t0 = plat_now_ns();
    if (cfg->prebuild && !c->cache_dir.empty())
        cg_core_prebuild(c, (c->cache_dir + "/manifest.txt").c_str(), 0, nullptr);
    return c;
}

void cg_core_destroy(CgCore *c) {
    if (!c) return;
    if (c->prebuild_thread) {   // (a background prebuild stops at its next entry)
        c->prebuild_quit = 1;
        plat_thread_join(c->prebuild_thread);
    }
    cg_core_finish(c);
    programs_free(c->progs);   // before the back end: it releases the back end's program objects
    manifest_close(c->manifest);
    if (c->be) c->be->destroy(c->be->self);
    if (log_core == c) log_core = nullptr;
    delete c;
}

int cg_core_pool_add_flags(CgCore *c, uint64_t addr, uint64_t size, uint32_t flags) {
    if (c->be) c->be->pool_add(c->be->self, addr, size, flags);
    return 1;
}
int cg_core_pool_add(CgCore *c, uint64_t addr, uint64_t size, int cpu_visible) {
    return cg_core_pool_add_flags(c, addr, size, cpu_visible ? CG_POOL_CPU_VISIBLE : 0u);
}
void cg_core_pool_remove(CgCore *c, uint64_t addr) {
    if (c->be) c->be->pool_remove(c->be->self, addr);
}
void cg_core_written(CgCore *c, uint64_t addr, uint64_t size) {
    if (c->be) c->be->written(c->be->self, addr, size);
}

void cg_core_write_back(CgCore *c, uint64_t addr, uint64_t size) {
    if (c->be && c->be->write_back) c->be->write_back(c->be->self, addr, size);
}

int cg_core_may_write_back(CgCore *c, uint64_t addr, uint64_t size) {
    if (!c->be || !c->be->write_back) return 0;
    return c->be->may_write_back ? c->be->may_write_back(c->be->self, addr, size) : 1;
}

void cg_core_texture(CgCore *c, uint32_t id, const CgImage *img, const CgView *view) { c->bt.set_texture(id, img, view); }
void cg_core_sampler(CgCore *c, uint32_t id, const CgSampler *s) { c->bt.set_sampler(id, s); }

uint32_t cg_core_program(CgCore *c, const CgStageCode *stages, int n) { return programs_add(c->progs, stages, n); }
void cg_core_depth_mode(CgCore *c, int near_is_zero) { programs_depth_mode(c->progs, near_is_zero); }
void cg_core_program_release(CgCore *c, uint32_t program) { programs_release(c->progs, program); }

uint64_t cg_core_submit(CgCore *c, const void *const *recs, const size_t *bytes, int n) {
    size_t nprogs;
    const ProgramSummary *const *sums = programs_summaries(c->progs, &nprogs);
    BuildEnv env = {&c->bt, sums, nprogs, c->cfg.no_target_merge, c->cfg.no_hoist, c->cfg.no_clear_load,
                    c->cfg.no_version, 0, 0, c->be ? cpu_bytes : nullptr, c->be};
    int slot = c->scratch_slot;
    if (c->scratch) {   // this batch's scratch window, once the batch that had it last is done
        if (c->scratch_fence[slot]) c->be->fence_wait(c->be->self, c->scratch_fence[slot], UINT64_MAX);
        env.scratch_lo = SCRATCH_BASE + (uint64_t)slot * SCRATCH_SLOT_BYTES;
        env.scratch_hi = env.scratch_lo + SCRATCH_SLOT_BYTES;
    } else if (!c->be && !c->cfg.no_version) {   // no device: the schedule is still formed with versions
        env.scratch_lo = SCRATCH_BASE, env.scratch_hi = SCRATCH_BASE + SCRATCH_SLOT_BYTES;
    }
    build_passes(env, &c->bstate, recs, bytes, n, &c->sched);
    const Schedule &s = c->sched;
    CgCoreFrameStats &f = c->frame;
    f.submits++;
    for (int i = 0; i < n; i++) f.records += bytes[i];
    f.passes += s.passes.size(), f.draws += s.draws, f.clears_load += s.clears_load, f.clears_in_pass += s.clears_in_pass;
    f.dispatches += s.dispatches, f.transfers += s.transfers, f.target_binds += s.target_binds;
    f.target_merges += s.target_merges, f.hoisted += s.hoisted, f.splits_dep += s.splits_dep;
    f.splits_feedback += s.feedback_draws, f.splits_other += s.splits_other, f.load_bytes += s.load_bytes;
    f.store_bytes += s.store_bytes, f.range_merges += s.range_merges;
    f.versions += s.versions, f.version_draws += s.version_draws, f.version_writebacks += s.version_writebacks;
    f.version_bytes += s.version_bytes, f.version_grows += s.version_grows, f.version_full += s.version_full;
    f.index_bounds += s.index_bounds;
    uint64_t v = ++c->fence;
    if (c->scratch && s.scratch_used) c->scratch_fence[slot] = v, c->scratch_slot = (slot + 1) % SCRATCH_SLOTS;
    if (c->be) {
        Batch b;
        memset(&b, 0, sizeof b);
        b.s = &s, b.bt = &c->bt, b.progs = c->progs, b.manifest = c->manifest, b.sync = c->cfg.sync_pipelines, b.fence = v;
        b.trace = c->cfg.dump_frame && c->cfg.dump_frame == c->total.frames + 1;
        c->be->execute(c->be->self, b);
        if (c->cfg.dump_frame && c->cfg.dump_frame == c->total.frames + 1) dump_passes(c, f.submits);
        f.draws_skipped += b.draws_skipped, f.upload_bytes += b.upload_bytes, f.upload_pages += b.upload_pages;
        f.texture_uploads += b.texture_uploads, f.texture_upload_bytes += b.texture_upload_bytes;
        f.barriers += b.barriers, f.barriers_saved += b.barriers_saved, f.gpu_ns += b.gpu_ns;
        f.astc_uploads += b.astc_uploads, f.astc_bc_uploads += b.astc_bc_uploads, f.astc_cache_hits += b.astc_cache_hits;
        f.astc_cache_misses += b.astc_cache_misses, f.astc_upload_ns += b.astc_upload_ns;
        f.pipeline_waits += b.pipeline_waits, f.pipeline_wait_ns += b.pipeline_wait_ns;
        f.gs_draws += b.gs_draws, f.gs_primitives += b.gs_primitives, f.gs_skipped += b.gs_skipped;
        f.standin_draws += b.standin_draws;
        f.readbacks_dropped += b.readbacks_dropped;
        f.alloc_retries_skipped += b.alloc_retries_skipped;
    } else {
        c->fence_cpu = v;
    }
    return v;
}

uint64_t cg_core_fence_done(CgCore *c) { return c->be ? c->be->fence_done(c->be->self) : c->fence_cpu; }
int cg_core_fence_wait(CgCore *c, uint64_t value, uint64_t timeout_ns) {
    return c->be ? c->be->fence_wait(c->be->self, value, timeout_ns) : value <= c->fence_cpu;
}
void cg_core_finish(CgCore *c) { cg_core_fence_wait(c, c->fence, UINT64_MAX); }

static void add_stats(CgCoreFrameStats *t, const CgCoreFrameStats &f) {
    uint64_t *a = (uint64_t *)t;
    const uint64_t *b = (const uint64_t *)&f;
    for (size_t i = 0; i < sizeof f / 8; i++) a[i] += b[i];
}

void cg_core_present_acquire(CgCore *c) {
    if (c && c->be && c->be->present_acquire) c->be->present_acquire(c->be->self);
}

void cg_core_present(CgCore *c, const CgImage *img, const int crop[4]) {
    if (c->be && img) c->be->present(c->be->self, img, crop);
    CgCoreFrameStats &f = c->frame;
    f.frames = 1;
    uint64_t now = plat_now_ns();
    if (c->present_ns) {
        uint64_t gap = now - c->present_ns;
        c->gap_sum += gap, c->gap_n++, c->gap_max = gap > c->gap_max ? gap : c->gap_max;
        if (gap > 25000000) c->gap_long++, c->run_long++;   // a frame over 25 ms: a missed 60 Hz refresh at least
    }
    c->present_ns = now;
    manifest_flush(c->manifest, 0);
    programs_counts(c->progs, &f.pipelines_ready, &f.pipelines_pending, &f.shaders_failed);
    c->last = f;
    uint64_t ready = f.pipelines_ready, pending = f.pipelines_pending, failed = f.shaders_failed;
    f.pipelines_ready = f.pipelines_pending = f.shaders_failed = 0;
    add_stats(&c->total, f);
    c->total.pipelines_ready = ready, c->total.pipelines_pending = pending, c->total.shaders_failed = failed;
    if (c->total.frames % (uint64_t)c->cfg.log_every == 1 || c->cfg.log_every == 1) {
        const CgCoreFrameStats &l = c->last;
        core_log(c,
                 "core: frame %llu: %llu passes, %llu draws (%llu skipped), %llu set-targets (%llu merged), %llu "
                 "transfers (%llu hoisted), splits %llu dep %llu other, %llu feedback draws, clears %llu as load %llu "
                 "in pass, versions %llu (%llu draws, %llu grown, %llu back, %.2f MiB, %llu refused: scratch full), %llu draws bounded by their indices, attachments %.2f MiB loaded %.2f MiB stored, barriers %llu (%llu left out), GPU %.3f ms, uploads %.2f MiB (%llu pages, %llu textures "
                 "%.2f MiB, %llu ASTC levels transcoded: %llu as BC, %llu from the cache, %.2f ms), pipelines: %llu draws waited, "
                 "%llu drawn by a stand-in, %.2f ms getting them, geometry emulated: %llu draws (%llu primitives, %llu not made), programs %llu ready %llu pending %llu failed, %llu submits; presents %.2f ms apart on "
                 "average, %.2f ms the longest, %llu over 25 ms (%llu in the run)",
                 (unsigned long long)c->total.frames, (unsigned long long)l.passes, (unsigned long long)l.draws,
                 (unsigned long long)l.draws_skipped, (unsigned long long)l.target_binds,
                 (unsigned long long)l.target_merges, (unsigned long long)l.transfers, (unsigned long long)l.hoisted,
                 (unsigned long long)l.splits_dep, (unsigned long long)l.splits_other,
                 (unsigned long long)l.splits_feedback, (unsigned long long)l.clears_load,
                 (unsigned long long)l.clears_in_pass, (unsigned long long)l.versions,
                 (unsigned long long)l.version_draws, (unsigned long long)l.version_grows,
                 (unsigned long long)l.version_writebacks,
                 l.version_bytes / 1048576.0, (unsigned long long)l.version_full, (unsigned long long)l.index_bounds, l.load_bytes / 1048576.0, l.store_bytes / 1048576.0,
                 (unsigned long long)l.barriers, (unsigned long long)l.barriers_saved, l.gpu_ns / 1e6,
                 l.upload_bytes / 1048576.0, (unsigned long long)l.upload_pages, (unsigned long long)l.texture_uploads,
                 l.texture_upload_bytes / 1048576.0, (unsigned long long)l.astc_uploads, (unsigned long long)l.astc_bc_uploads,
                 (unsigned long long)l.astc_cache_hits, l.astc_upload_ns / 1e6, (unsigned long long)l.pipeline_waits,
                 (unsigned long long)l.standin_draws, l.pipeline_wait_ns / 1e6, (unsigned long long)l.gs_draws, (unsigned long long)l.gs_primitives,
                 (unsigned long long)l.gs_skipped, (unsigned long long)ready, (unsigned long long)pending,
                 (unsigned long long)failed, (unsigned long long)l.submits,
                 c->gap_n ? c->gap_sum / 1e6 / (double)c->gap_n : 0.0, c->gap_max / 1e6, (unsigned long long)c->gap_long,
                 (unsigned long long)c->run_long);
        c->gap_sum = c->gap_max = c->gap_n = c->gap_long = 0;
    }
    memset(&c->frame, 0, sizeof c->frame);
}

int cg_core_read_image(CgCore *c, const CgImage *img, const CgView *view, const CgRegion *r, uint8_t *dst,
                       uint64_t row_bytes, uint64_t img_bytes) {
    if (c->be && c->be->read_image(c->be->self, img, view, r, dst, row_bytes, img_bytes)) return 1;
    FormatInfo f = img ? format_info(img->format) : FormatInfo{};
    uint64_t bh_div = f.bh ? f.bh : 1;
    uint64_t h = (uint64_t)(r->h > 0 ? r->h : 1), bh = (h + bh_div - 1) / bh_div;
    int d = r->d > 0 ? r->d : 1;
    for (int z = 0; z < d; z++) memset(dst + (uint64_t)z * img_bytes, 0, row_bytes * bh);
    return 0;
}

void cg_core_stats(CgCore *c, CgCoreFrameStats *last, CgCoreFrameStats *total) {
    if (last) *last = c->last;
    if (total) *total = c->total;
}

const char *cg_core_device_name(CgCore *c) { return c->name; }

const char *cg_core_device_id(CgCore *c) { return c->be && c->be->device_id ? c->be->device_id(c->be->self) : ""; }

int cg_core_prebuild(CgCore *c, const char *manifest_path, int wait, CgCorePrebuildStats *out) {
    if (c->prebuild_thread) {   // (one at a time: the last one ends first)
        plat_thread_join(c->prebuild_thread);
        c->prebuild_thread = nullptr;
    }
    plat_mutex_lock(&c->prebuild_m);
    memset(&c->prebuild, 0, sizeof c->prebuild);
    plat_mutex_unlock(&c->prebuild_m);
    c->prebuild_quit = 0;
    if (!wait) {
        if (!plat_file_exists(manifest_path)) return 0;
        c->prebuild_path = manifest_path;
        // (translations recurse deeply: gfx/include/cradlegfx/shader.h asks for 2 MiB at least)
        c->prebuild_thread = plat_thread_new_ex(prebuild_thread, c, "cg-prebuild", 8u << 20);
        return c->prebuild_thread != nullptr;
    }
    int ok = prebuild_run(c, manifest_path);
    if (out) cg_core_prebuild_stats(c, out);
    return ok;
}

void cg_core_prebuild_stats(CgCore *c, CgCorePrebuildStats *out) {
    plat_mutex_lock(&c->prebuild_m);
    *out = c->prebuild;
    plat_mutex_unlock(&c->prebuild_m);
}

int cg_core_vulkan(CgCore *c, CgCoreVulkan *out) {
    memset(out, 0, sizeof *out);
    out->video_family = UINT32_MAX;
    return c->be && c->be->vulkan ? c->be->vulkan(c->be->self, out) : 0;
}
void cg_core_queue_lock(CgCore *c) {
    if (c->be && c->be->queue_lock) c->be->queue_lock(c->be->self, 1);
}
void cg_core_queue_unlock(CgCore *c) {
    if (c->be && c->be->queue_lock) c->be->queue_lock(c->be->self, 0);
}

}   // extern "C"
