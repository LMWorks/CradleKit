// SPDX-License-Identifier: GPL-3.0-or-later
// The core object (cradlegfx/core.h): settings, the bindless table, programs, the pass builder per batch, the back end
// below it, fences and the frame counters with their periodic log line.
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>

#include "core_int.h"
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
            if (format_info(a.img.format).bpb != 4 || format_info(a.img.format).bw != 1) continue;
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
    ProgramsConfig pc = {cfg->depth_mode_zero, cfg->sync_pipelines, c->be ? c->be->emulate_geometry : 0,
                         c->be ? c->be->standins : 0, bf, rf, bs, prog_log};
    c->progs = programs_new(pc);
    core_log(c, "core: made: device %s, memory %s, passes: target merge %s, hoist %s, clear as load %s, versions %s, "
             "narrow barriers %s%s",
             c->name[0] ? c->name : "none",
             cfg->device == CG_DEVICE_NONE ? "none" : "mirror (device-local, written pages through a staging ring)",
             cfg->no_target_merge ? "off" : "on", cfg->no_hoist ? "off" : "on", cfg->no_clear_load ? "off" : "on",
             cfg->no_version || cfg->no_hoist ? "off" : c->be ? "on" : "on (no device: not run)",
             cfg->no_narrow_barriers ? "off" : "on",
             cfg->sync_pipelines ? ", programs built when first drawn (sync)" : "");
    c->frame_t0 = plat_now_ns();
    return c;
}

void cg_core_destroy(CgCore *c) {
    if (!c) return;
    cg_core_finish(c);
    programs_free(c->progs);   // before the back end: it releases the back end's program objects
    if (c->be) c->be->destroy(c->be->self);
    if (log_core == c) log_core = nullptr;
    delete c;
}

int cg_core_pool_add(CgCore *c, uint64_t addr, uint64_t size, int cpu_visible) {
    if (c->be) c->be->pool_add(c->be->self, addr, size, cpu_visible);
    return 1;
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
        b.s = &s, b.bt = &c->bt, b.progs = c->progs, b.sync = c->cfg.sync_pipelines, b.fence = v;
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
