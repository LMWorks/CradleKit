// SPDX-License-Identifier: GPL-3.0-or-later
// The graphics back end on CradleKit's graphics core (gfx/core, cradlegfx/core.h): the NVN front end's recordings are
// turned into the core's recording format at submit, textures and samplers registered go to its bindless table,
// programs to its background translation, pools to its memory layer. GPU=null keeps the null back end (gfx_null.c);
// any other value, or none, takes this one.
// Settings (cfg.h, no prefix): CORE_DEVICE=vulkan|none (none: the core forms and counts the passes without a GPU: the
// offline pass tool over a capture), CORE_SYNC=1 (programs are built when first drawn instead of skipping the draw;
// a replay's default), CORE_TARGET_MERGE=0, CORE_HOIST=0, CORE_CLEAR_LOAD=0, CORE_VERSION=0, CORE_NARROW_BARRIERS=0 (the
// pass builder's rules off, for the A/B), CORE_ASTC=rgba8|bc3|bc7, CORE_ASTC_ALL=1, CORE_ASTC_CACHE=0,
// CORE_CACHE_DIR=<dir>, CORE_PIPELINES=1 (pipelines where the device has shader objects, for the A/B),
// CORE_GEOMETRY_EMULATION=1 (geometry stages through the emulation where the device has them, for the A/B),
// CORE_MESH=0 (NVN 2's mesh draws skipped and counted as on a device without VK_EXT_mesh_shader, for the A/B),
// CORE_STANDIN=0 (no stand-in pipelines: a draw whose pipeline is being built skips, for the A/B) or only (the real
// pipelines never asked for: every draw with a stand-in takes it, diagnosis), CORE_MANIFEST=0 (no collection)
// or programs (skip draw states), CORE_PREBUILD=0 (disable background prebuild), CORE_PREBUILD=opening
// (prebuild entries first used before CORE_PREBUILD_UNTIL_S), CORE_OBJECT_CACHE=0 (no shader object binaries),
// CORE_MEM=mirror|import (the memory mode, gfx/core/README.md "Memory"; default auto: import on unified memory, for the
// A/B), CORE_MEM=strict (macOS guest boot, ordered host-pointer imports), CORE_MEM_PLACED=0 (import: host-pointer imports only, no placed maps),
// CORE_LOG_EVERY=<frames> (the core's counter line), CORE_DUMP_FRAME=<n> and CORE_DUMP_DIR=<dir> (the passes of frame
// n as images, cradlegfx/core.h), CORE_OCCLUSION=0 (samples-passed reports say 2^20 again instead of the GPU's count).
// CORE_FENCE_STALL_MS=<positive ms> (PS5, 2000 by default): GPU fence wait budget without completion progress.
// The CPU-visible side effects of a batch (gfx_fx.c): its events and its counter reports happen once the GPU has done
// the batch: a completion thread waits for each batch's fence, and a guest that waits for a fence or asks whether one
// is done finds the effects of every batch up to it applied first. Its uniform updates, buffer copies and fills reach
// the guest pages through the core (MIRROR: read back after the fence, newer CPU stores kept; IMPORT: the GPU writes
// the pages themselves), so gfx_fx copies them only with no GPU (CORE_DEVICE=none, fx_cpu_transfers), the same way:
// bytes a later batch, submitted already, also writes are left to it. CORE_GPU_ORDER=0 does every effect at submit
// (the null back end's way); CORE_FX_SUPERSEDE=0 writes the superseded bytes too (the A/B).
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cfg.h"
#include "cradlegfx/core.h"
#include "cradlehos/hos.h"
#include "cradleio/cio_window.h"
#include "cradlegfx/shader.h"
#include "platform.h"
#include "ps5_cpu_profile.h"
#include "gfx.h"
#include "gfx_upscale.h"
#include "hitch_trace.h"
#include "host.h"
#include "hot_sample.h"
#include "native_sample.h"
#include "nvn_api.h"
#include "nvn_int.h"
#include "gfx_fx.h"
#include "nvn_hmap.h"
#include "nvn_tex.h"
#include "mark_scan.h"
#include "mirror_watch.h"
#include "nvn2_c0.h"
#include "gfx_c0.h"

#if defined(__PROSPERO__) || defined(HOS_TEST_IMPORT_ACCESS) || defined(__APPLE__)
static int import_stats_enabled;
#else
static const int import_stats_enabled;
#endif
static unsigned import_report_every = 60;
static CgCore *core;
static PlatMutex core_lock = PLAT_MUTEX_INIT;
static PlatCond core_cond = PLAT_COND_INIT;
static unsigned core_users;
#define CORE_REF_CLOSING (1u << 31)
static unsigned core_fast_refs;   // low bits count lock-free users; high bit closes admission
static int core_closing, core_closed;
enum { IMPORT_UNAVAILABLE, IMPORT_PENDING, IMPORT_ENABLED };
static int import_access;
static int core_retired;
static CgCore *core_acquire(int create);
static void core_release(CgCore **c);

#define CORE_REF(name, create) CgCore *name __attribute__((cleanup(core_release))) = core_acquire(create)
_Static_assert(NVN_MESH_DIRECT == CG_MESH_DIRECT && NVN_MESH_DIRECT_3D == CG_MESH_DIRECT_3D &&
               NVN_MESH_INDIRECT == CG_MESH_INDIRECT && NVN_MESH_INDIRECT_3D == CG_MESH_INDIRECT_3D, "mesh draw kinds");
_Static_assert(CG_PROGRAM_TASK == 1u << CG_STAGE_TASK && CG_PROGRAM_MESH == 1u << CG_STAGE_MESH, "stage bits");
static int device_none, merge_targets, mirror_pools;
#ifdef __PROSPERO__
static uint64_t fence_stall_ns = UINT64_C(2000000000);
static uint64_t fence_progress_at;   // under done_lock, zero until a waiter observes pending work
#endif

static uint64_t host_written(void *u, uint64_t addr, uint64_t size, uint64_t *pages, uint64_t max) {
    (void)u;
    return mem_written_pages(addr, size, pages, max);
}
static int host_mirror_tracking(void *u, uint64_t addr, uint64_t size) {
    (void)u;
    return mem_mirror_tracking(addr, size);
}
static int host_written_spans(void *u) {
    (void)u;
    return mem_written_spans_ok();
}
static void host_log(void *u, const char *line) {
    (void)u;
    rt_log("%s", line);
}

static int setting_off(const char *key) {
    const char *v = cfg_get(key);
    return v && !strcmp(v, "0");
}

// NVN 2's DLSS on the core's upscaler (CG_REC_UPSCALE), for evaluations with depth and motion vectors
static int core_upscale(void *self, CgRecWriter *rw, const GfxUpscaleFrame *f) {
    (void)self;
    if (!f->has[DLSS_DEPTH] || !f->has[DLSS_MOTION]) return 0;
    CgRecUpscale *u = cg_rec_put(rw, CG_REC_UPSCALE, sizeof *u);
    if (!u) return 1;   // (the writer is full: the batch is recorded again in a larger one)
    u->color = f->img[DLSS_COLOR], u->depth = f->img[DLSS_DEPTH], u->motion = f->img[DLSS_MOTION], u->out = f->img[DLSS_OUTPUT];
    if (f->has[DLSS_EXPOSURE]) u->exposure = f->img[DLSS_EXPOSURE];
    if (f->has[DLSS_BIAS]) u->bias = f->img[DLSS_BIAS];
    u->in = f->in, u->dst = f->out;
    memcpy(u->depth_base, f->base[DLSS_DEPTH], 8), memcpy(u->motion_base, f->base[DLSS_MOTION], 8);
    memcpy(u->bias_base, f->base[DLSS_BIAS], 8);
    memcpy(u->jitter, f->jitter, 8), memcpy(u->mv_scale, f->mv_scale, 8);
    u->pre_exposure = f->pre_exposure, u->flags = f->flags, u->reset = f->reset, u->network = f->network;
    return 1;
}
static int core_upscale_sizes(int method, uint32_t w, uint32_t h, uint32_t out[6]) {
    CORE_REF(c, 0);
    return c && cg_core_upscale_sizes(c, method, w, h, out);
}

// The guest's memory under a removed pool's spare is about to change (kernel/memory.c): the core lets it go first
static void core_mem_changing(uint64_t a, uint64_t n) {
    CORE_REF(c, 0);
    if (!c) return;
    cg_core_memory_changing(c, a, n);
}

static CgCore *core_acquire(int create) {
    plat_mutex_lock(&core_lock);
    if (__atomic_load_n(&core_closing, __ATOMIC_ACQUIRE)) {
        plat_mutex_unlock(&core_lock);
        return NULL;
    }
    if (!core && create) {
        const char *dev = cfg_get("CORE_DEVICE"), *sync = cfg_get("CORE_SYNC"), *every = cfg_get("CORE_LOG_EVERY");
        device_none = dev && !strcmp(dev, "none");
        fx_cpu_transfers(device_none);   // (no GPU: the transfers' guest writes are the CPU's to make)
        CgCoreConfig cc = {0};
        cc.device = device_none ? CG_DEVICE_NONE : CG_DEVICE_VULKAN;
        cc.depth_mode_zero = !nvn_depth_minus_w();
        // a window (CORE_WINDOW=0: offscreen; the shots see every frame either way). macOS: the boot runs the game off the
        // main thread, which runs the window's events (boot.c rt_boot, cio_window_main_thread)
        cc.window = !setting_off("CORE_WINDOW");
        cc.display_trace = (rt_trace & RT_TRACE_PERF) != 0;
        cc.sync_pipelines = sync && !strcmp(sync, "1");
        cc.no_async_submit = setting_off("CORE_GPU_ORDER");
        merge_targets = !setting_off("CORE_TARGET_MERGE");
        cc.no_target_merge = !merge_targets;
        cc.no_hoist = setting_off("CORE_HOIST");
        cc.no_clear_load = setting_off("CORE_CLEAR_LOAD");
        cc.no_version = setting_off("CORE_VERSION");
        cc.no_handles = setting_off("CORE_HANDLES");
        cc.no_clear_fold = setting_off("CORE_CLEAR_FOLD");
        cc.no_narrow_barriers = setting_off("CORE_NARROW_BARRIERS");
        const char *astc = cfg_get("CORE_ASTC");   // rgba8 | bc3 | bc7 (default: the policy with BC3)
        cc.astc = !astc ? 0 : !strcmp(astc, "rgba8") ? 1 : !strcmp(astc, "bc7") ? 7 : !strcmp(astc, "bc3") ? 3 : 0;
        cc.astc_all = cfg_get("CORE_ASTC_ALL") && !strcmp(cfg_get("CORE_ASTC_ALL"), "1");
        cc.no_astc_cache = setting_off("CORE_ASTC_CACHE");
        cc.pipelines = cfg_get("CORE_PIPELINES") && !strcmp(cfg_get("CORE_PIPELINES"), "1");
        cc.geometry_emulation = cfg_get("CORE_GEOMETRY_EMULATION") && !strcmp(cfg_get("CORE_GEOMETRY_EMULATION"), "1");
        cc.no_geometry_emulation = setting_off("CORE_GEOMETRY_EMULATION");
        cc.no_mesh_shaders = setting_off("CORE_MESH");
        const char *pt = cfg_get("CORE_POOL_TEXTURES");
        if (pt && *pt) cc.pool_textures = (uint32_t)strtoul(pt, NULL, 0);
        cc.cache_dir = cfg_get("CORE_CACHE_DIR") ? cfg_get("CORE_CACHE_DIR") : "cache";
        const char *standin = cfg_get("CORE_STANDIN");
        cc.no_standins = standin && !strcmp(standin, "0");
        cc.standin_only = standin && !strcmp(standin, "only");
        const char *manifest = cfg_value("CORE_MANIFEST");
        cc.no_manifest = !strcmp(manifest, "0");
        cc.no_draw_manifest = !strcmp(manifest, "programs");
        const char *prebuild = cfg_value("CORE_PREBUILD");
        cc.prebuild = CG_PREBUILD_OFF;
        if (!strcmp(prebuild, "1")) cc.prebuild = CG_PREBUILD_FULL;
        else if (!strcmp(prebuild, "opening")) {
            const char *limit = cfg_value("CORE_PREBUILD_UNTIL_S");
            char *end;
            uint64_t seconds = strtoull(limit, &end, 10);
            if (*limit >= '0' && *limit <= '9' && !*end && seconds && seconds <= UINT64_MAX / 1000) {
                cc.prebuild = CG_PREBUILD_OPENING;
                cc.prebuild_until_ms = seconds * 1000;
            } else rt_log("gfx: opening prebuild disabled: set CORE_PREBUILD_UNTIL_S to a positive number of seconds");
        }
        cc.no_object_cache = setting_off("CORE_OBJECT_CACHE");
        cc.no_translation_cache = !cfg_bool("CORE_TRANSLATION_CACHE");
#ifdef __PROSPERO__
        cc.mem_mode = CG_MEM_IMPORT;
        cc.mem_no_placed = 1;
        const char *stall = cfg_get("CORE_FENCE_STALL_MS");
        if (stall) {
            char *end;
            const uint64_t ms = strtoull(stall, &end, 10);
            if (*stall >= '0' && *stall <= '9' && !*end && ms && ms <= UINT32_MAX)
                fence_stall_ns = ms * UINT64_C(1000000);
        }
#else
        const char *mem = cfg_get("CORE_MEM");
        cc.mem_mode = mem && !strcmp(mem, "mirror") ? CG_MEM_MIRROR : mem && !strcmp(mem, "import") ? CG_MEM_IMPORT : CG_MEM_AUTO;
        cc.mem_no_placed = setting_off("CORE_MEM_PLACED");
#ifdef __APPLE__
        if (import_access == IMPORT_PENDING && !device_none) cc.mem_mode = CG_MEM_IMPORT_STRICT;
#endif
#endif
        const char *gap = cfg_value("CORE_SPAN_GAP_MB");
        char *end;
        uint64_t gap_mb = strtoull(gap, &end, 10);
        if (*gap >= '0' && *gap <= '9' && !*end && gap_mb <= (UINT64_MAX >> 20))
            cc.written_span_gap_bytes = gap_mb << 20;
        else rt_log("gfx: invalid CORE_SPAN_GAP_MB value; using per-pool write-watch queries");
        const char *snapshot = cfg_get("CORE_ASYNC_SNAPSHOT_MB");
        if (snapshot) {
            uint64_t mb = strtoull(snapshot, &end, 10);
            if (*snapshot >= '0' && *snapshot <= '9' && !*end && mb <= (UINT64_MAX >> 20))
                cc.async_snapshot_bytes = mb << 20;
            else rt_log("gfx: invalid CORE_ASYNC_SNAPSHOT_MB value; using the kit snapshot budget");
        }
        cc.log_every = every ? atoi(every) : 0;
        import_report_every = cc.log_every ? cc.log_every : 60;
        // two-level 4 KiB guest page table covering [0, 1 TiB) (heap, alias region, GPU-only pools). CORE_GUEST_PAGES=0: none
        cc.guest_pages = !setting_off("CORE_GUEST_PAGES");
        const char *df = cfg_get("CORE_DUMP_FRAME");
        cc.dump_frame = df ? strtoull(df, NULL, 0) : 0;
        cc.dump_dir = cfg_get("CORE_DUMP_DIR");
        // NVN 2's DLSS: CORE_DLSS=auto (the default: NVIDIA DLSS through Streamline where its DLLs are found and the GPU
        // runs it, Windows), off (the filtered copy) or on (auto, saying why DLSS is not had); CORE_DLSS_DIR=<folder>
        // of the DLLs (default: upscalers/streamline next to the executable, then the executable's folder)
        const char *dlss = cfg_get("CORE_DLSS");
        cc.upscaler = dlss && (!strcmp(dlss, "off") || !strcmp(dlss, "0")) ? CG_UPSCALER_OFF
                      : dlss && (!strcmp(dlss, "on") || !strcmp(dlss, "1")) ? CG_UPSCALER_DLSS : CG_UPSCALER_AUTO;
        cc.upscaler_dir = cfg_get("CORE_DLSS_DIR");
        CgCoreHost h = {NULL, host_written, host_log, host_written_spans, host_mirror_tracking,
                        hos_native_sampling() ? hos_native_recorder : NULL, mem_written_grain()};
        const char *why = "";
        CgCore *made = cg_core_create(&cc, &h, &why);
        if (!made) rt_fatal("gfx: the graphics core could not start: %s", why);
#if defined(_WIN32) || defined(__APPLE__) || defined(__linux__)
        CgCoreMemInfo mirror_info;
        cg_core_mem_info(made, &mirror_info);
        mirror_pools = mirror_info.mode == CG_MEM_MIRROR && cc.device == CG_DEVICE_VULKAN;
        if (mirror_pools) {
            if (mem_mirror_ready()) plat_mirror_enable(1);
            else rt_log("gfx: MIRROR exact writes require full software marks in a zero-based guest arena");
        }
#endif
        const char *profile = cfg_value("CORE_TRANSLATION_PROFILE");
        if (*profile)
            rt_log("gfx: translation profile %s: %s", profile,
                   cg_core_write_translation_profile(made, profile) ? "written" : "cannot write");
        __atomic_store_n(&core, made, __ATOMIC_RELEASE);
        if (import_access == IMPORT_PENDING)
            __atomic_store_n(&import_access, cg_core_import_access_enabled(made) ? IMPORT_ENABLED : IMPORT_UNAVAILABLE,
                             __ATOMIC_RELEASE);
        mem_map_hook(core_mem_changing);
        if (cg_core_upscaler(made)) {   // the core's DLSS stands in for NVN 2's DLSS (gfx_upscale.h)
            static const GfxUpscaler up = {"NVIDIA DLSS", NULL, core_upscale};
            gfx_upscale_add(&up);
            gfx_upscale_sizes = core_upscale_sizes;
        }
    }
    CgCore *c = core;
    if (c) core_users++;
    plat_mutex_unlock(&core_lock);
    return c;
}

static void core_release(CgCore **c) {
    if (!*c) return;
    plat_mutex_lock(&core_lock);
    if (!--core_users && core_closing) plat_cond_broadcast(&core_cond);
    plat_mutex_unlock(&core_lock);
}

static int core_fast_enter(void) {
    unsigned refs = __atomic_load_n(&core_fast_refs, __ATOMIC_RELAXED);
    do {
        if (refs & CORE_REF_CLOSING) return 0;
    } while (!__atomic_compare_exchange_n(&core_fast_refs, &refs, refs + 1, 1, __ATOMIC_ACQUIRE, __ATOMIC_RELAXED));
    return 1;
}

static void core_fast_leave(int *admitted) {
    if (!*admitted) return;
    if (__atomic_sub_fetch(&core_fast_refs, 1, __ATOMIC_ACQ_REL) == CORE_REF_CLOSING) {
        plat_mutex_lock(&core_lock);
        plat_cond_broadcast(&core_cond);
        plat_mutex_unlock(&core_lock);
    }
}

// Admission is closed. Let teardown establish whether CPU access is safe again.
static int core_import_retired(void) {
    plat_mutex_lock(&core_lock);
    while (!core_closed) plat_cond_wait(&core_cond, &core_lock);
    const int safe = core_retired;
    plat_mutex_unlock(&core_lock);
    return safe;
}

// ---- resources by value

static void image_of(const tex_t *t, CgImage *o) {
    memset(o, 0, sizeof *o);
    o->addr = (uint64_t)(uintptr_t)t->mem;
    o->size = t->L.size, o->layer_size = t->L.layer_size;
    o->format = (uint32_t)t->d.format, o->target = (uint32_t)t->d.target;
    o->width = t->d.width, o->height = t->d.height, o->depth = t->d.depth ? t->d.depth : 1;
    o->levels = t->d.levels ? t->d.levels : 1, o->layers = t->L.layers ? t->L.layers : 1;
    o->samples = (uint32_t)t->d.samples;
    o->linear = (uint8_t)nvn_tex_is_linear(&t->d);
    o->stride = o->linear ? nvn_tex_linear_stride(&t->d) : 0;
    o->tile_h = (uint8_t)t->L.tileH, o->tile_d = (uint8_t)t->L.tileD;
    o->gob_order = t->gob_order;   // (CG_GOB_*: nvnTextureInitialize picks it from the generation and device)
    o->flags = (uint32_t)t->d.flags;
}

static void view_of(const view_t *v, int has, CgView *o) {
    memset(o, 0, sizeof *o);
    o->target = 0xff;
    if (!has || !v) return;
    if (v->set_levels) o->base_level = v->base_level, o->levels = v->nlevels;
    if (v->set_layers) o->base_layer = v->min_layer, o->layers = v->nlayers;
    if (v->set_format) o->format = v->format;
    if (v->set_target) o->target = v->target;
    if (v->set_swizzle) memcpy(o->swizzle, v->swz, 4);
    if (v->set_dsmode) o->ds_mode = v->dsmode;
}

// ---- programs. NVN binds a program per stage set (BindProgram(program, stage bits)): Unity binds a vertex program and
// a fragment program apiece. The core's program is the combination bound at a draw, made once per combination of
// stage copies (keyed by the NVN programs' SetShaders serials per stage); its translation and pipeline key follow the
// stages, so two combinations of the same stages are one pipeline.

// Slots: the stages (NVNshaderStage: its bit is 1 << stage, NVN 2's task 0x40 and mesh 0x80 too), then the mesh
// stage's header-only stage (CG_STAGE_MESH_PRIMITIVES: NVN 2's per-primitive output map, a graphics program header and
// no code), bound and unbound with the mesh stage's bit
#define PROG_SLOTS (CG_STAGES + 1)
#define GFX_GRAPHICS_STAGES (((1u << (CG_STAGES < GFX_C0_STAGE_MESH + 1 ? CG_STAGES : GFX_C0_STAGE_MESH + 1)) - 1) & ~(1u << CG_STAGE_CS))
typedef struct { const uint8_t *control, *code; uint32_t end; int present; ProgShaderStorage *storage; } StageSrc;
static uint64_t bound_serial[PROG_SLOTS];
static StageSrc bound_stage[PROG_SLOTS];
static uint32_t bound_graphics_stages;
typedef struct { uint64_t serial[PROG_SLOTS], depth_zero; } ComboKey;
static nvn_hmap combos = {.klen = sizeof(ComboKey)};   // stage serials and depth mode -> program id + 1
// Only accessed under submit_mu.
static struct {
    CgCore *core;
    ComboKey key;
    uint32_t id;
} last_graphics_combo;
static PlatMutex prog_lock = PLAT_MUTEX_INIT;

// BindProgram: the program's stages among the bits replace the bound ones; a bit whose stage the program lacks unbinds
// that stage
static void bind_program(const prog_t *p, uint32_t bits) {
    bound_graphics_stages &= ~bits;
    for (int st = 0; st < PROG_SLOTS; st++) {
        if (!(bits & (1u << (st == CG_STAGE_MESH_PRIMITIVES ? CG_STAGE_MESH : st)))) continue;
        bound_serial[st] = 0;
        nvn_program_storage_release(bound_stage[st].storage);
        memset(&bound_stage[st], 0, sizeof bound_stage[st]);
    }
    if (!p || !p->serial) return;
    for (uint32_t i = 0; i < p->nstage && i < 6; i++) {
        const uint8_t *ctl = p->sd[i].control, *code = (const uint8_t *)(uintptr_t)p->sd[i].data;
        if (!ctl || !code || nvn_gpu_only((uint64_t)(uintptr_t)code)) continue;
        uint32_t end, len = 0;
        memcpy(&end, ctl + (gfx_shader_is_nvn2(ctl) ? 0x44 : 0x704), 4);   // the code area's end (c1 included)
        if (gfx_shader_is_nvn2(ctl)) memcpy(&len, ctl + 0x38, 4);           // its code's length
        CgShaderCode sc = {ctl, code, end, 0};
        int st = cg_shader_stage(&sc);
        if (st < 0 || st >= CG_STAGES) continue;
        // (NVN 2: a graphics stage of a program header alone is the mesh stage's per-primitive output map, whatever
        // stage its control section names: gfx/shader's CG_SHADER_HEADER_ONLY)
        int slot = gfx_shader_is_nvn2(ctl) && st != CG_STAGE_CS && len <= CG_SHADER_HEADER_SIZE + 16 ? (int)CG_STAGE_MESH_PRIMITIVES : st;
        if (!(bits & (1u << (slot == CG_STAGE_MESH_PRIMITIVES ? CG_STAGE_MESH : st)))) continue;
        bound_serial[slot] = p->serial;
        nvn_program_storage_retain(p->shaders);
        nvn_program_storage_release(bound_stage[slot].storage);
        bound_stage[slot] = (StageSrc){ctl, code, end, 1, p->shaders};
        bound_graphics_stages |= (1u << slot) & GFX_GRAPHICS_STAGES;
    }
}

// The core's program of the bound stages: the compute stage alone (compute), or every other bound stage. NVN binds
// compute and graphics stages in the same BindProgram calls; the core keeps one program bound for draws and one for
// dispatches (CgRecProgram)
static uint32_t bound_program(CgCore *c, int compute) {
    ComboKey key;
    memcpy(key.serial, bound_serial, sizeof key.serial);
    for (int s = 0; s < PROG_SLOTS; s++)
        if ((s == CG_STAGE_CS) != !!compute) key.serial[s] = 0;
    key.depth_zero = !nvn_depth_minus_w();
    if (!compute && last_graphics_combo.core == c && !memcmp(&last_graphics_combo.key, &key, sizeof key))
        return last_graphics_combo.id;

    plat_mutex_lock(&prog_lock);
    void *v = nvn_hm_get(&combos, &key);
    plat_mutex_unlock(&prog_lock);
    uint32_t id;
    if (v) {
        id = (uint32_t)((uintptr_t)v - 1);
    } else {
        CgStageCode st[PROG_SLOTS];
        int n = 0;
        for (int s = 0; s < PROG_SLOTS; s++)
            if (bound_stage[s].present && (s == CG_STAGE_CS) == !!compute)
                st[n++] = (CgStageCode){(uint32_t)s, bound_stage[s].control, bound_stage[s].code, bound_stage[s].end, 0};
        cg_core_depth_mode(c, (int)key.depth_zero);
        id = cg_core_program(c, st, n);
        plat_mutex_lock(&prog_lock);
        nvn_hm_put(&combos, &key, (void *)(uintptr_t)(id + 1));
        plat_mutex_unlock(&prog_lock);
    }
    if (!compute) {
        last_graphics_combo.core = c;
        last_graphics_combo.key = key;
        last_graphics_combo.id = id;
    }
    return id;
}

// ---- the recording at submit

static CgRecWriter w;
static uint8_t *arena;
static size_t arena_cap;
static size_t *walk_transfers;
static size_t walk_transfer_count, walk_transfer_cap;

static inline void walk_transfer(uint32_t op, size_t offset) {
    if (!(op - CG_REC_UPDATE <= CG_REC_CLEAR_IMAGE - CG_REC_UPDATE || op == CG_REC_UPSCALE)) return;
    if (walk_transfer_count == walk_transfer_cap) {
        if (walk_transfer_cap > SIZE_MAX / (2 * sizeof *walk_transfers))
            rt_fatal("gfx: too many transfer records");
        const size_t cap = walk_transfer_cap ? walk_transfer_cap * 2 : 32;
        size_t *grown = realloc(walk_transfers, cap * sizeof *grown);
        if (!grown) rt_fatal("gfx: out of memory for transfer offsets");
        walk_transfers = grown, walk_transfer_cap = cap;
    }
    walk_transfers[walk_transfer_count++] = offset;
}
// submit_mu guards the committed carry state and the walk counters.
typedef struct CarryState CarryState;
static CarryState *walk_carry, *dedup_carry;
static void carry_invalidate_buffers(void);
typedef struct {
    uint64_t records[CG_REC_OP_COUNT], bytes[CG_REC_OP_COUNT];
    uint64_t retries, tracked, scanned, restored;
} WalkCounts;
static WalkCounts walk_counts, walk_attempt;
static int walk_profile = -1;

static int walk_profile_enabled(void) {
    if (walk_profile < 0) {
        const char *setting = getenv("CG_CORE_SUBMIT_PROFILE");
        walk_profile = setting && !strcmp(setting, "1");
    }
    return walk_profile;
}

static void walk_count(const CgRecHdr *h) {
    if (h->op < CG_REC_OP_COUNT) {
        walk_attempt.records[h->op]++;
        walk_attempt.bytes[h->op] += h->size;
    }
}

static void arena_reserve(size_t extra) {
    if (extra <= w.cap - w.used) return;
    if (extra > SIZE_MAX - w.used) rt_fatal("gfx: out of memory for a recording");
    const size_t want = w.used + extra;
    size_t cap = arena_cap ? arena_cap : (1u << 20);
    while (cap < want) {
        if (cap > SIZE_MAX / 2) rt_fatal("gfx: out of memory for a recording of %zu bytes", want);
        cap *= 2;
    }
    uint8_t *grown = realloc(arena, cap);
    if (!grown) rt_fatal("gfx: out of memory for a recording of %zu bytes", cap);
    arena = grown;
    arena_cap = cap;
    w.buf = arena;
    w.cap = arena_cap;
}

static inline void *walk_put_impl(uint32_t op, size_t payload, int raw) {
    const size_t need = (sizeof(CgRecHdr) + payload + 7) & ~(size_t)7;
    if (need > w.cap - w.used) arena_reserve(need);
    const size_t offset = w.used;
    void *p = raw ? cg_rec_put_raw(&w, op, payload) : cg_rec_put(&w, op, payload);
    if (p) {
        walk_transfer(op, offset);
        if (walk_profile > 0) walk_count((const CgRecHdr *)p - 1);
    }
    return p;
}

static inline void *walk_put(uint32_t op, size_t payload) { return walk_put_impl(op, payload, 0); }
static inline void *walk_put_raw(uint32_t op, size_t payload) { return walk_put_impl(op, payload, 1); }

static void carry_record(CarryState *state, const CgRecHdr *h);

static inline void carry_emitted(const void *p) {
    if (walk_carry && p) {
        carry_record(walk_carry, (const CgRecHdr *)p - 1);
        if (walk_profile > 0) walk_attempt.tracked++;
    }
}
// The core is driven by one thread at a time (cradlegfx/core.h): its submits, and the calls guest threads make into it
// (pools, the pools' table entries, CPU writes and reads of pool storage), all hold this
static PlatMutex submit_mu = PLAT_MUTEX_INIT;

static void submit_take(const char *site) {
    HITCH("submit_wait", site, 0, 0);
    plat_mutex_lock(&submit_mu);
    HITCH("submit_owner", site, 0, 0);
}
static void submit_release(const char *site) {
    HITCH("submit_release", site, 0, 0);
    plat_mutex_unlock(&submit_mu);
}

// ---- queued operations
// Texture and sampler entries, new pools and the CPU's writes into pools change only what the next submit sees (a pool
// is placed or imported when applied, with the bytes its pages hold then), so the threads
// that make them do not take submit_mu (held by a submit for its whole recording, a dozen ms in a heavy frame): they
// queue the operation, and whoever takes submit_mu next applies the queue first, in order (submit_lock). An operation
// queued before a submit was called, which NVN requires of a texture before the submit that uses it, is applied
// before that submit records; every other holder of submit_mu (pools, reads, presents) sees them applied too.
enum { PEND_TEXTURE, PEND_TEXTURE_GONE, PEND_SAMPLER, PEND_WRITTEN, PEND_TEXELS_WRITTEN, PEND_POOL };
typedef struct {
    uint8_t kind;
    uint32_t id;
    union {
        struct { CgImage img; CgView view; } tex;
        CgSampler samp;
        struct { uint64_t addr, size; uint32_t flags; void *prepared; } range;   // (flags, prepared: PEND_POOL's)
    } u;
} PendOp;
static PlatMutex pend_mu = PLAT_MUTEX_INIT;
static PendOp *pend[2];       // the queue (pend[0], under pend_mu) and the one being applied (pend[1], submit_mu)
static size_t pend_n, pend_cap[2];
static int pend_any;          // (read without pend_mu: an empty queue costs a submit_mu holder nothing)
static uint64_t pend_applied;

static void pend_push(const PendOp *op) {
    plat_mutex_lock(&pend_mu);
    if (pend_n == pend_cap[0]) {
        size_t cap = pend_cap[0] ? pend_cap[0] * 2 : 256;
        PendOp *q = realloc(pend[0], cap * sizeof *q);
        if (!q) rt_fatal("gfx: out of memory for the queued operations (%zu)", cap);
        pend[0] = q, pend_cap[0] = cap;
    }
    pend[0][pend_n++] = *op;
    __atomic_store_n(&pend_any, 1, __ATOMIC_RELEASE);
    plat_mutex_unlock(&pend_mu);
}

// submit_mu held: the queue applied, in order
static void pend_apply(void) {
    if (!__atomic_load_n(&pend_any, __ATOMIC_ACQUIRE)) return;
    plat_mutex_lock(&pend_mu);
    PendOp *q = pend[0];
    size_t n = pend_n, cap = pend_cap[0];
    pend[0] = pend[1], pend_cap[0] = pend_cap[1], pend_n = 0;   // (the other buffer takes new ones meanwhile)
    pend[1] = q, pend_cap[1] = cap;
    __atomic_store_n(&pend_any, 0, __ATOMIC_RELEASE);
    plat_mutex_unlock(&pend_mu);
    CgCore *c = __atomic_load_n(&core, __ATOMIC_ACQUIRE);
    size_t grouped = 0;
    for (size_t i = 0; i < n && c; i++) {
        const PendOp *o = &q[i];
        if (o->kind == PEND_POOL && grouped) {
            --grouped;
            continue;
        }
        // Physical pool registration is independent of descriptor edits. Stop before any
        // write notification, virtual mapping or prepared import that could observe storage.
        if (mirror_pools && o->kind == PEND_POOL && !o->u.range.prepared && (o->u.range.flags & CG_POOL_CPU_VISIBLE) &&
            !(o->u.range.flags & (CG_POOL_TEXTURE_ONLY | CG_POOL_VIRTUAL))) {
            CgRange ranges[32];
            size_t count = 0;
            for (size_t j = i; j < n && count < 32; ++j) {
                const PendOp *p = &q[j];
                if (p->kind == PEND_TEXTURE || p->kind == PEND_TEXTURE_GONE || p->kind == PEND_SAMPLER) continue;
                if (p->kind != PEND_POOL || p->u.range.prepared || p->u.range.flags != o->u.range.flags) break;
                ranges[count++] = (CgRange){p->u.range.addr, p->u.range.size};
            }
            if (count > 1) {
                HITCH("pending_begin", "pool_group", 0, count);
                size_t used = cg_core_pool_add_group(c, ranges, count, o->u.range.flags);
                if (hos_hitch_enabled) {
                    uint64_t total = 0;
                    for (size_t j = 0; j < used; ++j) total += ranges[j].size;
                    HITCH("pending_end", "pool_group", total, used);
                }
                if (used) {
                    grouped = used - 1;
                    continue;
                }
            }
        }
        const uint64_t bytes = !hos_hitch_enabled ? 0 : o->kind == PEND_TEXTURE ? o->u.tex.img.size
                               : o->kind >= PEND_WRITTEN ? o->u.range.size : 0;
        static const char *const kinds[] = {
            [PEND_TEXTURE] = "texture", [PEND_TEXTURE_GONE] = "texture_remove", [PEND_SAMPLER] = "sampler",
            [PEND_WRITTEN] = "buffer_write", [PEND_TEXELS_WRITTEN] = "texel_write", [PEND_POOL] = "prepared_pool",
        };
        HITCH("pending_begin", kinds[o->kind], bytes, o->id);
        if (o->kind == PEND_TEXTURE) cg_core_texture(c, o->id, &o->u.tex.img, &o->u.tex.view);
        else if (o->kind == PEND_TEXTURE_GONE) cg_core_texture(c, o->id, NULL, NULL);
        else if (o->kind == PEND_SAMPLER) cg_core_sampler(c, o->id, &o->u.samp);
        else if (o->kind == PEND_POOL) {
            cg_core_pool_add_prepared(c, o->u.range.addr, o->u.range.size, o->u.range.flags, o->u.range.prepared);
            if (o->u.range.flags & CG_POOL_VIRTUAL) carry_invalidate_buffers();
        } else if (o->kind == PEND_TEXELS_WRITTEN) cg_core_texels_written(c, o->u.range.addr, o->u.range.size);
        else cg_core_written(c, o->u.range.addr, o->u.range.size);
        HITCH("pending_end", kinds[o->kind], bytes, o->id);
    }
    pend_applied += n;
}

// submit_mu taken, the queued operations applied
static void submit_lock(const char *site) {
    submit_take(site);
    pend_apply();
}
// Presents, one at a time: taken before submit_mu (never while holding it). The present's waits for the display run
// under this alone (cg_core_present_acquire), so submits and the pools' table entries go on meanwhile
static PlatMutex present_mu = PLAT_MUTEX_INIT;
static uint64_t unsupported[OP_COUNT_];

// ---- the handles the stages index the descriptor pools with (gfx/core/README.md, "Descriptor pools"). NVN 1: each
// stage's texture slots as the words of its bank 2 (0x20 + 8 i, the handle texture id | sampler id << 20), given to the
// core inline whenever a bind changes them. NVN 2 compute: the driver bank c0 the program's control section lays out
// (root tables, uniform and storage buffer tables, texture and image handles), given inline at each dispatch. NVN 2's
// graphics stages read their handles from the game's own uniform data: nothing to give. The binds last across submits.
static uint64_t slot_tex[CG_STAGES][NVN2_C0_HANDLES], slot_img[CG_STAGES][NVN2_C0_IMAGES];
static uint64_t cs_septex[NVN2_C0_HANDLES], cs_samp[NVN2_C0_HANDLES];   // NVN 2 compute's separate handles
static p_bind_buf cs_ubo[16], cs_ssbo[16];
static uint32_t cs_roots[NVN2_ROOT_TABLES][NVN2_ROOT_WORDS];
#define BANK2_BYTES (0x20 + 8 * CG_MAX_TEX)

static void put_bank2(int stage) {
    CgRecConst *r = walk_put_raw(CG_REC_CONST, sizeof *r + BANK2_BYTES);
    if (!r) return;
    r->stage = stage, r->bank = 2, r->size = BANK2_BYTES, r->pad_ = 0;
    memset(r + 1, 0, 0x20);
    for (int i = 0; i < CG_MAX_TEX; i++) memcpy((uint8_t *)(r + 1) + 0x20 + 8 * i, &slot_tex[stage][i], 8);
    carry_emitted(r);
}

// NVN 2 compute's c0 for the dispatch that follows (nvn2_c0_pack: the workgroup counts at 0x4, an indirect dispatch's
// copied there by the core, then the program's layout from its control section, cradlegfx/nvn2_layout.h: the push
// blocks +0xa9.., uniform buffers +0xb1, storage buffers +0xb2, textures +0xb3, separate textures +0xb4, separate
// samplers +0xb5, images +0xb6; the translator reads the same computation). 1: given
static int put_c0(const int32_t dispatch[3]) {
    const StageSrc *cs = &bound_stage[CG_STAGE_CS];
    if (!cs->present || !gfx_shader_is_nvn2(cs->control)) return 0;
    Nvn2C0Layout l;
    cg_nvn2_c0_layout(cs->control, &l);
    if (!nvn2_c0_valid(&l, CG_CONST_MAX)) {
        unsupported[OP_DISPATCH]++;
        return 0;
    }
    uint32_t size = (l.end + 15) & ~15u;
    CgRecConst *r = walk_put_raw(CG_REC_CONST, sizeof *r + size);
    if (!r) return 0;
    r->stage = CG_STAGE_CS, r->bank = 0, r->size = size, r->pad_ = 0;
    Nvn2C0Input in = {{(uint32_t)dispatch[0], (uint32_t)dispatch[1], (uint32_t)dispatch[2]},
                      (const uint32_t (*)[NVN2_ROOT_WORDS])cs_roots, cs_ubo, cs_ssbo, slot_tex[CG_STAGE_CS], cs_septex,
                      cs_samp, slot_img[CG_STAGE_CS]};
    nvn2_c0_pack((uint8_t *)(r + 1), r->size, &l, &in);
    return 1;
}
// The graphics stages' c0 (gfx_c0_fill: their storage buffer tables, the largest point size, the pixel stage's sample
// position rows), given inline before a draw to each bound stage whose bank changed since it was last given: a bind of
// its storage buffers, the pass's sample count (the pixel stage). The core binds it only to a stage that reads c0, and
// only the bytes the stage reads. The draw parameters at 0x640.. are the translator's (left out); the bank lasts
// across submits as the core's state does
// (Called before every kind of draw; the graphics stages are every core stage up to NVN 2's mesh stage but compute: a
// core with task and mesh stages, CG_STAGE numbers 6 and 7 as gfx_c0_fill's, gets their tables at 0x670 / 0x770)
_Static_assert(GFX_C0_STAGE_TASK == CG_STAGE_TASK && GFX_C0_STAGE_MESH == CG_STAGE_MESH, "task and mesh stage numbers");
static p_bind_buf gfx_ssbo[CG_STAGES][16];
static uint32_t gfx_samples = 1, gfx_c0_dirty = GFX_GRAPHICS_STAGES;
static uint32_t gfx_c0_restored;
static void put_graphics_c0(void) {
    static uint8_t bank[GFX_C0_BYTES];
    static const p_bind_buf none[16];
    const uint32_t zero[3] = {0, 0, 0};
    for (uint32_t pending = gfx_c0_dirty & bound_graphics_stages; pending; pending &= pending - 1) {
        const int st = __builtin_ctz(pending);
        const uint32_t size = st >= GFX_C0_STAGE_TASK ? GFX_C0_BYTES : GFX_C0_GRAPHICS_BYTES;   // (task, mesh: 0x670.. tables)
        CgRecConst *r = walk_put_raw(CG_REC_CONST, sizeof *r + size);
        if (!r) return;
        gfx_c0_dirty &= ~(1u << st);
        gfx_c0_restored &= ~(1u << st);
        gfx_c0_fill(bank, st, gfx_ssbo[st], none, zero, 0, NULL, NULL, gfx_samples,
                    hos_game.generation == HOS_SWITCH2 ? 2 : 1);
        r->stage = st, r->bank = 0, r->size = size, r->pad_ = 0;
        memcpy(r + 1, bank, size);
        if (gfx_c0_emit_hook) gfx_c0_emit_hook(st, (const uint8_t *)(r + 1), size);
    }
}

// NVN 2's graphics push blocks (PushGraphicsConstants(block, offset, size, data)): the stages read them as bank 24 and
// stage i's buffer entries as bank 25 + i, block 1 + i, both through the translator's bank 17, block b at b * 0x100
// (gfx/shader Visitor::Bank; nxnative shaders.md "NVN2 graphics stages' buffer banks (c[25] to c[29]) are push
// blocks"). Given inline to each bound graphics stage before a draw after a push, up to the highest block pushed
#define GFX_PUSH_BANK 17
#define GFX_PUSH_BLOCK 0x100u
static uint32_t gfx_push[NVN2_ROOT_TABLES][NVN2_ROOT_WORDS];
static uint32_t gfx_push_blocks, gfx_push_dirty;   // blocks given (the highest pushed + 1); stages to give them to
static void put_graphics_push(void) {
    for (uint32_t pending = gfx_push_dirty & bound_graphics_stages; pending; pending &= pending - 1) {
        const int st = __builtin_ctz(pending);
        const uint32_t size = gfx_push_blocks * GFX_PUSH_BLOCK;
        CgRecConst *r = walk_put_raw(CG_REC_CONST, sizeof *r + size);
        if (!r) return;
        gfx_push_dirty &= ~(1u << st);
        r->stage = st, r->bank = GFX_PUSH_BANK, r->size = size, r->pad_ = 0;
        memcpy(r + 1, gfx_push, size);
    }
}

static int64_t copy_row_stride, copy_img_stride;   // SetCopyRowStride / SetCopyImageStride, in command order

#define PUT(op, T) ((T *)walk_put((op), sizeof(T)))
#define PUT_RAW(op, T) ((T *)walk_put_raw((op), sizeof(T)))

static void *cpu_addr(uint64_t addr, uint64_t size) {
    if (size && nvn_gpu_only(addr) && core) {   // a virtual pool's page mapped to a CPU-visible physical pool's
        uint64_t a = cg_core_pool_resolve(core, addr, size);
        if (a != addr && !nvn_gpu_only(a)) return (void *)(uintptr_t)a;
    }
    if (!size || nvn_gpu_only(addr) || !nvn_pool_find(addr, size)) return NULL;
    return (void *)(uintptr_t)addr;
}

// ---- the side effects (see the header): gfx_fx.c keeps them; here the completion thread and its lock
static PlatMutex done_lock = PLAT_MUTEX_INIT;   // fx_submitted and fx_drain
static PlatCond done_cond = PLAT_COND_INIT;
static int done_thread, gpu_order = -1;
static uint64_t observe_fence_polls, observe_fence_waits;
static unsigned queue_observers;  // the current walk, under submit_lock
static uint64_t fx_waits_applied;   // batches whose signals a waiter applied (the save line)
static void fx_add(uint32_t op, const void *payload, size_t n, const void *extra, size_t extra_n) {
    if (op == OP_SIGNAL_EVENT) queue_observers |= CG_QUEUE_EVENT;
    else if (op == OP_REPORT_COUNTER) queue_observers |= CG_QUEUE_REPORT;
    fx_record(op, payload, n, extra, extra_n);
}

// Samples-passed reports: the GPU's count (the core's occlusion queries, cg_core_counter_results) once the batch is
// done. A count the core does not know (no device, CORE_OCCLUSION=0, effects at submit, draws it did not count) is a
// number no occlusion test fails, as before the queries: Unreal culls whatever its queries report 0 samples for, so a
// made-up 0 would leave Orbitals' scenes without their base pass.
static int occlusion = -1, gpu_timestamps;
static uint32_t counter_reports;   // the batch being recorded: its counter results so far
static uint64_t counter_of(uint64_t fence, uint32_t nth) {
    static uint64_t *vals, cached_fence;
    static uint32_t n, cap;
    if (nth == UINT32_MAX || !fence) return CG_COUNTER_UNKNOWN;
    if (fence != cached_fence) {
        cached_fence = fence;
        CgCore *c = __atomic_load_n(&core, __ATOMIC_ACQUIRE);
        n = cg_core_counter_results(c, fence, vals, cap);
        if (n > cap) {
            uint64_t *grown = realloc(vals, (size_t)n * sizeof *vals);
            if (grown) vals = grown, cap = n;
            n = cg_core_counter_results(c, fence, vals, cap);
            if (n > cap) n = cap;
        }
    }
    return nth < n ? vals[nth] : CG_COUNTER_UNKNOWN;
}
// NVNcounterData {counter, timestamp}: timestamps in guest ticks (NVN 1) or nanoseconds (NVN 2, rt_report_time);
// samples passed as above; every other counter 0 (the core counts no pipeline statistics).
// Explicit timestamp reports use GPU time. Unsupported devices and submit-time effects use the guest clock.
static void report(uint64_t type, uint64_t addr, uint64_t fence, uint32_t nth) {
    NVNcounterData *d = cpu_addr(addr, sizeof *d);
    if (!d) return;
    const uint64_t value = counter_of(fence, nth);
    const int samples = type == NVN_COUNTER_TYPE_SAMPLES_PASSED;
    uint64_t ns = !samples && value != CG_COUNTER_UNKNOWN ? value : kern_now_ns();
    if (!samples && nth != UINT32_MAX) {
        // Serialized by done_lock. A fallback to the host clock may precede the next GPU result.
        static uint64_t last_ns;
        if (ns < last_ns) ns = last_ns;
        last_ns = ns;
    }
    uint64_t rec[2] = {samples ? (value == CG_COUNTER_UNKNOWN ? 1u << 20 : value) : 0,
                       rt_report_time(rt_ns_to_ticks(ns))};
    memcpy(d, rec, sizeof rec);
}

typedef struct {
    const tex_t *tex;
    uint64_t serial;
    view_t view;
    uint8_t has_view;
} RtBinding;

struct CarryState {
    RtBinding rt_color[CG_MAX_COLOR], rt_depth;
    uint32_t rt_ncolor;
    int rt_valid;
    CgRecViewports vp;
    CgRecScissors sc;
    CgRecDepthRanges dr;
    CgRecState blend[8], other[CG_STATE_KINDS];
    uint8_t has_blend[8], has_other[CG_STATE_KINDS];
    CgRecVattr va;
    CgRecVstream vs;
    CgRecVbuf vb;
    CgRecBuf ubo[CG_STAGES][CG_MAX_UBO];
    uint32_t vp_valid, sc_valid, dr_valid, va_valid, vs_valid, vb_valid, ubo_valid[CG_STAGES];
    uint32_t vb_rebind, ubo_rebind[CG_STAGES];
    uint8_t bank2[CG_STAGES][BANK2_BYTES];   // NVN 1's texture slots (CG_REC_CONST of bank 2)
    uint8_t has_bank2[CG_STAGES];
    CgRecStencil stencil[2][3];
    uint8_t has_stencil[2][3];
    CgRecPolyOffset po;
    CgRecBlendColor bc;
    CgRecFlag flag[CG_FLAGS];
    uint8_t has_flag[CG_FLAGS];
    CgRecPrimRestart pr;
    int has_po, has_bc, has_pr;
    CgRecProgram prog[2];
    int has_prog[2];
};
static CarryState carry_state;
static CarryState *carry = &carry_state;

static void carry_invalidate_buffers(void) {
    // The core resolves a bind's address when it sees the record.
    carry->vb_rebind = carry->vb_valid;
    memcpy(carry->ubo_rebind, carry->ubo_valid, sizeof carry->ubo_rebind);
}

static int rt_matches(const RtBinding *old, const tex_t *tex, unsigned has_view, const view_t *view) {
    // Initialize assigns a fresh serial to the texture and its immutable image description.
    return old->tex == tex && (!tex || (tex->serial && old->serial == tex->serial &&
        old->has_view == has_view && (!has_view || !memcmp(&old->view, view, sizeof *view))));
}

static void rt_remember(RtBinding *binding, const tex_t *tex, unsigned has_view, const view_t *view) {
    binding->tex = tex;
    if (tex) {
        binding->serial = tex->serial;
        binding->has_view = has_view;
        if (has_view) binding->view = *view;
    }
}

static uint32_t carry_mask(int first, int n, int capacity) {
    if (n <= 0 || n > capacity || first < 0 || first > capacity - n) return 0;
    return (UINT32_MAX >> (32 - n)) << first;
}

static int carry_range_matches(const uint8_t *before, const uint8_t *values, int n, size_t element, size_t stride) {
    if (element == stride) return !memcmp(before, values, (size_t)n * element);
    for (int i = 0; i < n; i++)
        if (memcmp(before + (size_t)i * element, values + (size_t)i * stride, element)) return 0;
    return 1;
}

static inline void emit_state(uint32_t op, const void *value, size_t size) {
    void *r = walk_put_raw(op, size);
    if (r) memcpy(r, value, size);
    carry_emitted(r);
}

static inline void emit_range(uint32_t op, int32_t first, int32_t n, int capacity, size_t offset, size_t element,
                              const void *values, size_t stride, const void *bound, uint32_t valid) {
    const uint32_t mask = carry_mask(first, n, capacity);
    if (n && !mask) return;
    if (mask && (valid & mask) == mask &&
        carry_range_matches((const uint8_t *)bound + (size_t)first * element, values, n, element, stride)) return;

    int32_t *r = walk_put_raw(op, offset + (size_t)n * element);
    if (!r) return;
    r[0] = first, r[1] = n;
    if (offset > 2 * sizeof *r) memset(r + 2, 0, offset - 2 * sizeof *r);
    uint8_t *tail = (uint8_t *)r + offset;
    if (element == stride) memcpy(tail, values, (size_t)n * element);
    else for (int i = 0; i < n; i++) memcpy(tail + (size_t)i * element, (const uint8_t *)values + (size_t)i * stride, element);
    carry_emitted(r);
}

#define EMIT_RECORD(op, value) emit_state((op), &(value), sizeof(value))
#define EMIT_SCALAR(op, field, value) do { \
    if (!dedup_carry || !dedup_carry->has_##field || memcmp(&dedup_carry->field, &(value), sizeof(value))) \
        EMIT_RECORD((op), value); \
} while (0)

#define EMIT_RANGE(op, field, T, tail, first, n, values, stride, valid) \
    emit_range((op), (first), (n), sizeof(((T *)0)->tail) / sizeof(((T *)0)->tail[0]), \
               offsetof(T, tail), sizeof(((T *)0)->tail[0]), (values), (stride), \
               dedup_carry ? dedup_carry->field.tail : NULL, dedup_carry ? (valid) : 0)

static struct {
    uint8_t bytes[sizeof(((p_bind_state *)0)->bytes)];
    int valid;
} raw_state[15];   // eight blend targets and seven other state packet kinds

static void state_record(const p_bind_state *s) {
    static const size_t sizes[] = {sizeof(blend_st), sizeof(color_st), sizeof(chmask_st), sizeof(ms_st),
                                   sizeof(poly_st), sizeof(ds_st), sizeof(float), sizeof(float)};
    if (dedup_carry && (unsigned)s->kind < sizeof sizes / sizeof sizes[0]) {
        const unsigned slot = s->kind ? 7 + s->kind : s->bytes[0] & 7;
        const size_t size = sizes[s->kind];
        if (raw_state[slot].valid && !memcmp(raw_state[slot].bytes, s->bytes, size)) return;
        memcpy(raw_state[slot].bytes, s->bytes, size);
        raw_state[slot].valid = 1;
    }
    CgRecState value = {0}, *r = &value;
    switch (s->kind) {
    case 0: {
        blend_st b;
        memcpy(&b, s->bytes, sizeof b);
        r->kind = CG_STATE_BLEND;
        uint32_t v[7] = {(uint32_t)b.target, (uint32_t)b.src_rgb, (uint32_t)b.dst_rgb, (uint32_t)b.src_a,
                         (uint32_t)b.dst_a, (uint32_t)b.eq_rgb, (uint32_t)b.eq_a};
        memcpy(r->v, v, sizeof v);
        break;
    }
    case 1: {
        color_st c;
        memcpy(&c, s->bytes, sizeof c);
        r->kind = CG_STATE_COLOR, r->v[0] = c.blend_en, r->v[1] = c.logic_op, r->v[2] = c.alpha_func;
        break;
    }
    case 2: {
        chmask_st m;
        memcpy(&m, s->bytes, sizeof m);
        r->kind = CG_STATE_CHMASK, r->v[0] = m.mask;
        break;
    }
    case 3: {
        ms_st m;
        memcpy(&m, s->bytes, sizeof m);
        r->kind = CG_STATE_MS, r->v[0] = m.enable, r->v[1] = m.samples, r->v[2] = m.a2c, r->v[3] = m.a2c_dither;
        r->v[4] = m.raster_samples;
        break;
    }
    case 4: {
        poly_st p;
        memcpy(&p, s->bytes, sizeof p);
        r->kind = CG_STATE_POLY, r->v[0] = p.cull, r->v[1] = p.front, r->v[2] = p.mode, r->v[3] = p.offset_en;
        break;
    }
    case 5: {
        ds_st d;
        memcpy(&d, s->bytes, sizeof d);
        r->kind = CG_STATE_DS;
        uint32_t v[12] = {(uint32_t)d.dt, (uint32_t)d.dw, (uint32_t)d.df, (uint32_t)d.st, (uint32_t)d.sf_f,
                          (uint32_t)d.sf_b, (uint32_t)d.fail_f, (uint32_t)d.zfail_f, (uint32_t)d.zpass_f,
                          (uint32_t)d.fail_b, (uint32_t)d.zfail_b, (uint32_t)d.zpass_b};
        memcpy(r->v, v, sizeof v);
        break;
    }
    case 6: r->kind = CG_STATE_POINT_SIZE, memcpy(&r->f[0], s->bytes, 4); break;
    case 7: r->kind = CG_STATE_ALPHA_REF, memcpy(&r->f[0], s->bytes, 4); break;
    default: r->kind = CG_STATE_KINDS; break;
    }
    if (dedup_carry) {
        if (r->kind == CG_STATE_BLEND && r->v[0] < 8) {
            const unsigned slot = r->v[0];
            if (dedup_carry->has_blend[slot] && !memcmp(r, &dedup_carry->blend[slot], sizeof *r)) return;
        } else if ((unsigned)r->kind < CG_STATE_KINDS && dedup_carry->has_other[r->kind] &&
                   !memcmp(r, &dedup_carry->other[r->kind], sizeof *r)) return;
    }
    EMIT_RECORD(CG_REC_STATE, value);
}

static void program_record(CgCore *c, uint32_t stages, int compute) {
    const CgRecProgram r = {bound_program(c, compute), stages};
    if (!dedup_carry || !dedup_carry->has_prog[compute] ||
        memcmp(&r, &dedup_carry->prog[compute], sizeof r))
        EMIT_RECORD(CG_REC_PROGRAM, r);
}

// NVN 2's compute and copy enables (OP_WORK_ENABLE): disabled, the dispatches or the copies after it are left out.
// NVN's state lasts across command buffers and submits, so these do too. A conditional enable compares the two
// counters at addr / addr + 16 as the CPU sees them, when nothing the GPU has yet to do can change them: no effect of an
// earlier batch is waiting to be applied, the GPU has done every earlier batch (their copies are in the guest pages),
// and this batch writes none of the 32 bytes before the enable. Otherwise the result is not known and the work runs (as
// nxnative draws when a render condition's operand is not known).
static int compute_on = 1, copy_on = 1;
static uint64_t work_skipped[2], work_cond[2], work_cond_unknown[2];   // dispatches / copies
static uint64_t last_submit;   // last ticket whose effects have been registered
static uint64_t effects_done;  // under done_lock
#define WALK_WRITES 64
static CgRange walk_writes[WALK_WRITES];   // what this batch writes in guest memory, in command order so far
static int n_walk_writes;                  // > WALK_WRITES: too many to tell
static void walk_wrote(uint64_t addr, uint64_t size) {
    if (n_walk_writes < WALK_WRITES) walk_writes[n_walk_writes] = (CgRange){addr, size};
    if (n_walk_writes <= WALK_WRITES) n_walk_writes++;
}
// A command whose writes are not worked out here: a compute shader's stores, a copy without its extent. Draws are taken
// not to write counters: marking each would leave no enable known in a batch that draws.
static void walk_wrote_unknown(void) { n_walk_writes = WALK_WRITES + 1; }
static int work_cond_on(CgCore *c, const p_work_enable *s) {
    const uint64_t *v = cpu_addr(s->addr, 32);
    int known = v && n_walk_writes <= WALK_WRITES && cg_core_fence_done(c) >= __atomic_load_n(&last_submit, __ATOMIC_ACQUIRE);
    for (int i = 0; known && i < n_walk_writes; i++)
        known = walk_writes[i].addr >= s->addr + 32 || walk_writes[i].addr + walk_writes[i].size <= s->addr;
    if (known) {
        plat_mutex_lock(&done_lock);
        known = !fx_head_fence();
        plat_mutex_unlock(&done_lock);
    }
    work_cond[s->copy != 0]++;
    if (!known) {
        work_cond_unknown[s->copy != 0]++;
        return 1;
    }
    uint64_t a = __atomic_load_n(&v[0], __ATOMIC_ACQUIRE), b = __atomic_load_n(&v[2], __ATOMIC_ACQUIRE);
    return s->mode == 0 ? a == b : a != b;
}

// Sample one frame at a time. NVN viewport slots/rectangles have no guest player IDs.
#define RESOLUTION_SAMPLE_PERIOD 120
static uint64_t resolution_frame;
static unsigned resolution_dropped, resolution_evals;
static char resolution_rows[96][224];
static unsigned resolution_count;

static void resolution_note(const char *row) {
    for (unsigned i = 0; i < resolution_count; i++)
        if (!strcmp(resolution_rows[i], row)) return;
    if (resolution_count == sizeof resolution_rows / sizeof *resolution_rows) {
        resolution_dropped++;
        return;
    }
    snprintf(resolution_rows[resolution_count++], sizeof resolution_rows[0], "%s", row);
}

static void resolution_eval(const GfxUpscaleFrame *f, const char *path) {
    const CgImage *color = &f->img[DLSS_COLOR], *depth = &f->img[DLSS_DEPTH];
    const CgImage *motion = &f->img[DLSS_MOTION], *out = &f->img[DLSS_OUTPUT];
    char row[sizeof resolution_rows[0]];
    snprintf(row, sizeof row,
             "NVN2 evaluate %s scene=%ux%u input=(%d,%d %dx%d) depth=%ux%u motion=%ux%u output=%ux%u dst=(%d,%d %dx%d)",
             path, color->width, color->height, f->in.x, f->in.y, f->in.w, f->in.h,
             depth->width, depth->height, motion->width, motion->height, out->width, out->height,
             f->out.x, f->out.y, f->out.w, f->out.h);
    resolution_note(row);
    resolution_evals++;
}

static void resolution_scan(const void *data, size_t bytes) {
    const CgRecTargets *targets = NULL;
    for (size_t at = 0; at < bytes;) {
        const CgRecHdr *h = (const CgRecHdr *)((const char *)data + at);
        at += h->size;
        char row[sizeof resolution_rows[0]];
        if (h->op == CG_REC_TARGETS) {
            targets = (const CgRecTargets *)(h + 1);
            for (uint32_t i = 0; i <= targets->ncolor; i++) {
                const int ds = i == targets->ncolor;
                if (ds ? !targets->has_depth : !targets->has_color[i]) continue;
                const CgImage *img = ds ? &targets->depth : &targets->color[i];
                const CgView *view = ds ? &targets->depth_view : &targets->color_view[i];
                snprintf(row, sizeof row, "target %s slot=%u texture=%ux%u format=%u mip=%u layer=%u",
                         ds ? "depth" : "color", ds ? 0 : i, img->width, img->height,
                         view->format ? view->format : img->format, view->base_level, view->base_layer);
                resolution_note(row);
            }
        } else if (h->op == CG_REC_VIEWPORTS) {
            const CgRecViewports *vp = (const CgRecViewports *)(h + 1);
            for (int i = 0; i < vp->n; i++) {
                const float *r = vp->v[i];
                const CgImage *color = targets && targets->ncolor && targets->has_color[0] ? &targets->color[0] : NULL;
                const CgImage *depth = targets && targets->has_depth ? &targets->depth : NULL;
                snprintf(row, sizeof row, "viewport slot=%d rect=(%g,%g %gx%g) bound-color0=%ux%u bound-depth=%ux%u",
                         vp->first + i, r[0], r[1], r[2], r[3], color ? color->width : 0, color ? color->height : 0,
                         depth ? depth->width : 0, depth ? depth->height : 0);
                resolution_note(row);
            }
        }
    }
}

static void walk(CgCore *c, uint64_t handle, int depth) {
    for (const op_hdr *h = nvn_op_first(handle);; h = nvn_op_next(h)) {
        const void *a = nvn_op_payload(h);
        switch (h->op) {
        case OP_END: return;
        case OP_BEGIN: case OP_WAIT_SYNC: case OP_JUMP: break;
        case OP_CALL:
            if (depth < 8) walk(c, ((const p_jump *)a)->target, depth + 1);
            break;
        case OP_FENCE_SYNC: fx_add(OP_FENCE_SYNC, a, sizeof(p_fence_sync), NULL, 0); break;
        case OP_SIGNAL_EVENT: fx_add(OP_SIGNAL_EVENT, a, sizeof(p_signal_event), NULL, 0); break;
        case OP_WORK_ENABLE: {
            const p_work_enable *s = a;
            int on = s->mode < 0 ? s->value != 0 : work_cond_on(c, s);
            if (s->copy) copy_on = on;
            else compute_on = on;
            break;
        }
        case OP_REPORT_COUNTER: case OP_RESET_COUNTER: {
            // (both payloads start with the type)
            uint32_t type = h->op == OP_REPORT_COUNTER ? ((const p_report_counter *)a)->type : ((const p_reset_counter *)a)->type;
            uint32_t nth = UINT32_MAX;   // the report's place among the batch's counter results
            if (type == NVN_COUNTER_TYPE_SAMPLES_PASSED && occlusion) {
                CgRecCounter *r = PUT(CG_REC_COUNTER, CgRecCounter);
                if (r) r->op = h->op == OP_REPORT_COUNTER ? CG_COUNTER_REPORT : CG_COUNTER_RESET;
                if (h->op == OP_REPORT_COUNTER) nth = counter_reports++;
            } else if (gpu_timestamps && h->op == OP_REPORT_COUNTER &&
                       (type == NVN_COUNTER_TYPE_TIMESTAMP || type == NVN_COUNTER_TYPE_TIMESTAMP_TOP)) {
                CgRecCounter *r = PUT(CG_REC_COUNTER, CgRecCounter);
                if (r) r->op = type == NVN_COUNTER_TYPE_TIMESTAMP_TOP ? CG_COUNTER_TIMESTAMP_TOP : CG_COUNTER_TIMESTAMP;
                nth = counter_reports++;
            }
            if (h->op == OP_REPORT_COUNTER) {
                fx_add(OP_REPORT_COUNTER, a, sizeof(p_report_counter), &nth, sizeof nth);
                walk_wrote(((const p_report_counter *)a)->addr, sizeof(NVNcounterData));
            }
            break;
        }
        case OP_SET_RT: {
            const p_set_rt *s = a;
            const tex_t *first = s->n > 0 && s->color[0] ? s->color[0] : s->depth;
            const uint32_t samples = first && first->d.samples > 1 ? (uint32_t)first->d.samples : 1;
            if (samples != gfx_samples) gfx_samples = samples, gfx_c0_dirty |= 1u << CG_STAGE_FS;
            const uint32_t ncolor = s->n > 0 ? (uint32_t)(s->n < CG_MAX_COLOR ? s->n : CG_MAX_COLOR) : 0;
            CarryState *rt = merge_targets ? dedup_carry : NULL;
            if (rt && rt->rt_valid && rt->rt_ncolor == ncolor &&
                rt_matches(&rt->rt_depth, s->depth, s->has_dview, &s->dview)) {
                uint32_t i = 0;
                while (i < ncolor && rt_matches(&rt->rt_color[i], s->color[i], s->has_cview[i], &s->cview[i])) i++;
                if (i == ncolor) break;
            }
            CgRecTargets *r = PUT(CG_REC_TARGETS, CgRecTargets);
            if (!r) break;
            r->ncolor = ncolor;
            for (uint32_t i = 0; i < r->ncolor; i++)
                if (s->color[i]) {
                    r->has_color[i] = 1;
                    image_of(s->color[i], &r->color[i]);
                    view_of(&s->cview[i], s->has_cview[i], &r->color_view[i]);
                }
            if (s->depth) {
                r->has_depth = 1;
                image_of(s->depth, &r->depth);
                view_of(&s->dview, s->has_dview, &r->depth_view);
            }
            if (rt) {
                rt->rt_valid = 1;
                rt->rt_ncolor = ncolor;
                for (uint32_t i = 0; i < ncolor; i++)
                    rt_remember(&rt->rt_color[i], s->color[i], s->has_cview[i], &s->cview[i]);
                rt_remember(&rt->rt_depth, s->depth, s->has_dview, &s->dview);
            }
            break;
        }
        case OP_CLEAR_COLOR: {
            const p_clear_color *s = a;
            CgRecClearColor *r = PUT(CG_REC_CLEAR_COLOR, CgRecClearColor);
            if (r) r->slot = s->index, r->mask = s->mask, memcpy(r->c.f, s->rgba, 16);
            break;
        }
        case OP_CLEAR_DS: {
            const p_clear_ds *s = a;
            CgRecClearDs *r = PUT(CG_REC_CLEAR_DS, CgRecClearDs);
            if (r) *r = (CgRecClearDs){s->depth, s->depth_mask, s->stencil, s->stencil_mask};
            break;
        }
        case OP_VIEWPORTS: {
            const p_viewports *s = a;
            EMIT_RANGE(CG_REC_VIEWPORTS, vp, CgRecViewports, v, s->first, s->n, s->v, sizeof s->v[0],
                       resolution_frame ? 0 : dedup_carry->vp_valid);
            break;
        }
        case OP_SCISSOR: {
            const p_scissor *s = a;
            const int32_t rect[4] = {s->x, s->y, s->w, s->h};
            EMIT_RANGE(CG_REC_SCISSORS, sc, CgRecScissors, r, 0, 1, rect, sizeof rect, dedup_carry->sc_valid);
            break;
        }
        case OP_DEPTH_RANGE: {
            const p_depth_range *s = a;
            const float range[2] = {s->n, s->f};
            EMIT_RANGE(CG_REC_DEPTH_RANGES, dr, CgRecDepthRanges, r, 0, 1, range, sizeof range, dedup_carry->dr_valid);
            break;
        }
        case OP_BIND_PROGRAM: {
            const p_bind_program *s = a;
            bind_program(s->prog, (uint32_t)s->stages);
            if (s->stages & CG_PROGRAM_COMPUTE) program_record(c, CG_PROGRAM_COMPUTE, 1);
            const uint32_t graphics = (uint32_t)s->stages & ~CG_PROGRAM_COMPUTE;
            if (graphics) program_record(c, graphics, 0);
            break;
        }
        case OP_BIND_STATE: state_record(a); break;
        case OP_BIND_VATTR: {
            const p_bind_vattr *s = a;
            if (s->n < 0 || s->n > CG_MAX_VERTEX) break;
            const uint32_t mask = carry_mask(s->first, s->n, CG_MAX_VERTEX);
            if (dedup_carry && mask && (dedup_carry->va_valid & mask) == mask) {
                int i = 0;
                for (; i < s->n; ++i) {
                    va_st v;
                    memcpy(&v, &s->st[i], sizeof v);
                    const CgVattr *old = &dedup_carry->va.a[s->first + i];
                    if (old->format != v.fmt || old->offset != v.offset || old->stream != v.stream) break;
                }
                if (i == s->n) break;
            }
            CgVattr attrs[CG_MAX_VERTEX];
            for (int i = 0; i < s->n; i++) {
                va_st v;
                memcpy(&v, &s->st[i], sizeof v);
                attrs[i] = (CgVattr){v.fmt, v.offset, v.stream};
            }
            emit_range(CG_REC_VATTR, s->first, s->n, CG_MAX_VERTEX, offsetof(CgRecVattr, a),
                       sizeof attrs[0], attrs, sizeof attrs[0], NULL, 0);
            break;
        }
        case OP_BIND_VSTREAM: {
            const p_bind_vstream *s = a;
            const uint32_t mask = carry_mask(s->first, s->n, CG_MAX_VERTEX);
            if (!mask && s->n != 0) break;
            if (dedup_carry && mask && (dedup_carry->vs_valid & mask) == mask) {
                int i = 0;
                while (i < s->n && dedup_carry->vs.stride[s->first + i] == s->st[i].stride &&
                       dedup_carry->vs.divisor[s->first + i] == s->st[i].divisor) i++;
                if (i == s->n) break;
            }
            CgRecVstream *r = PUT(CG_REC_VSTREAM, CgRecVstream);
            if (!r) break;
            r->first = s->first, r->n = s->n;
            for (int i = 0; i < r->n; i++) r->stride[i] = s->st[i].stride, r->divisor[i] = s->st[i].divisor;
            carry_emitted(r);
            break;
        }
        case OP_BIND_VBUF: {
            const p_bind_vbuf *s = a;
            _Static_assert(sizeof(NVNbufferRange) == sizeof(CgRange) &&
                           offsetof(NVNbufferRange, address) == offsetof(CgRange, addr) &&
                           offsetof(NVNbufferRange, size) == offsetof(CgRange, size), "vertex buffer range layout");
            EMIT_RANGE(CG_REC_VBUF, vb, CgRecVbuf, r, s->first, s->n, s->r, sizeof s->r[0],
                       dedup_carry->vb_valid & ~dedup_carry->vb_rebind);
            break;
        }
        case OP_BIND_UBO: case OP_BIND_SSBO: {
            const p_bind_buf *s = a;
            const CgRecBuf r = {s->stage, s->index, {s->addr, s->size}};
            if (h->op == OP_BIND_SSBO) {
                CgRecBuf *out = PUT(CG_REC_SSBO, CgRecBuf);
                if (out) *out = r;
            } else {
                int same = 0;
                if (dedup_carry && (unsigned)s->stage < CG_STAGES && (unsigned)s->index < CG_MAX_UBO) {
                    const uint32_t valid = dedup_carry->ubo_valid[s->stage] & ~dedup_carry->ubo_rebind[s->stage];
                    const CgRange *bound = &dedup_carry->ubo[s->stage][s->index].r;
                    same = (valid >> s->index & 1) && bound->addr == s->addr && bound->size == s->size;
                }
                if (!same) EMIT_RECORD(CG_REC_UBO, r);
            }
            if (s->stage == CG_STAGE_CS && (unsigned)s->index < 16) (h->op == OP_BIND_UBO ? cs_ubo : cs_ssbo)[s->index] = *s;
            if (h->op == OP_BIND_SSBO && (unsigned)s->stage < CG_STAGES && (GFX_GRAPHICS_STAGES >> s->stage & 1) &&
                (gfx_c0_bind_ssbo(gfx_ssbo[s->stage], s) ||
                 ((gfx_c0_restored >> s->stage & 1) && gfx_c0_ssbo_valid(s))))
                gfx_c0_dirty |= 1u << s->stage;
            break;
        }
        case OP_BIND_TEX: case OP_BIND_IMG: case OP_BIND_SAMP: {
            const p_bind_handles *s = a;
            if ((unsigned)s->stage >= CG_STAGES || s->first < 0) break;
            // NVN 2 compute keeps separate textures and separate samplers in tables of their own (put_c0); NVN 1's
            // separate textures share the texture slots (its bank 2's separate tables are not given yet)
            const int nvn2 = hos_game.generation == HOS_SWITCH2, cs = s->stage == CG_STAGE_CS;
            if (h->op == OP_BIND_SAMP && !(nvn2 && cs)) {
                unsupported[h->op]++;
                break;
            }
            uint64_t *slots = h->op == OP_BIND_IMG ? slot_img[s->stage] : h->op == OP_BIND_SAMP ? cs_samp
                            : s->separate && nvn2 && cs ? cs_septex : slot_tex[s->stage];
            const int cap = h->op == OP_BIND_IMG ? NVN2_C0_IMAGES : NVN2_C0_HANDLES;
            for (int i = 0; i < s->n && s->first + i < cap; i++) slots[s->first + i] = s->h[i];
            if (h->op == OP_BIND_SAMP) break;
            // NVN 1's texture slots are its stages' bank 2 (NVN 1's images have no bank layout here yet)
            if (hos_game.generation != HOS_SWITCH2) {
                if (h->op == OP_BIND_TEX) put_bank2(s->stage);
                else unsupported[h->op]++;
            }
            break;
        }
        case OP_PUSH_CONST: {   // NVN 2's push blocks: compute's in its c0 (put_c0), the graphics stages' bank 17
            const p_push_const *s = a;
            if ((unsigned)s->table >= NVN2_ROOT_TABLES || s->offset < 0 || s->bytes < 0 || s->offset % 4 ||
                s->offset / 4 + s->bytes / 4 > NVN2_ROOT_WORDS || s->bytes / 4 > 64) {
                unsupported[h->op]++;
                break;
            }
            memcpy(&(s->compute ? cs_roots : gfx_push)[s->table][s->offset / 4], s->w, (size_t)s->bytes / 4 * 4);
            if (!s->compute) {
                if ((uint32_t)s->table + 1 > gfx_push_blocks) gfx_push_blocks = (uint32_t)s->table + 1;
                gfx_push_dirty = GFX_GRAPHICS_STAGES;
            }
            break;
        }
        case OP_STENCIL: {
            const p_stencil *s = a;
            const CgRecStencil r = {s->face, s->which, s->which == 0 ? s->value_mask : s->which == 1 ? s->mask : s->ref, 0};
            if (dedup_carry && r.face > 0 && r.face <= 3 && (unsigned)r.which < 3) {
                int same = 1;
                for (int f = 0; f < 2; f++)
                    if (r.face >> f & 1)
                        same &= dedup_carry->has_stencil[f][r.which] &&
                                dedup_carry->stencil[f][r.which].value == r.value;
                if (same) break;
            }
            EMIT_RECORD(CG_REC_STENCIL, r);
            break;
        }
        case OP_POLY_OFFSET: {
            const p_poly_offset *s = a;
            const CgRecPolyOffset r = {s->factor, s->units, s->clamp, 0};
            EMIT_SCALAR(CG_REC_POLY_OFFSET, po, r);
            break;
        }
        case OP_BLEND_COLOR: {
            CgRecBlendColor r;
            memcpy(r.rgba, ((const p_blend_color *)a)->rgba, sizeof r.rgba);
            EMIT_SCALAR(CG_REC_BLEND_COLOR, bc, r);
            break;
        }
        case OP_DEPTH_CLAMP: case OP_RASTER_DISCARD: case OP_RENDER_ENABLE: {
            CgRecFlag *r = PUT(CG_REC_FLAG, CgRecFlag);
            if (r)
                r->flag = h->op == OP_DEPTH_CLAMP ? CG_FLAG_DEPTH_CLAMP : h->op == OP_RASTER_DISCARD ? CG_FLAG_RASTER_DISCARD
                                                                                                   : CG_FLAG_RENDER_ENABLE,
                r->value = ((const p_flag *)a)->value;
            carry_emitted(r);
            break;
        }
        case OP_PRIM_RESTART: {
            const p_prim_restart *s = a;
            const CgRecPrimRestart r = {s->enable, s->index};
            EMIT_SCALAR(CG_REC_PRIM_RESTART, pr, r);
            break;
        }
        case OP_DRAW: {
            put_graphics_c0();
            put_graphics_push();
            const p_draw *s = a;
            CgRecDraw *r = PUT_RAW(CG_REC_DRAW, CgRecDraw);
            if (r) *r = (CgRecDraw){s->prim, s->first, s->count, s->base_instance, s->instances ? s->instances : 1, 0};
            break;
        }
        case OP_DRAW_IDX: {
            put_graphics_c0();
            put_graphics_push();
            const p_draw_idx *s = a;
            CgRecDrawIdx *r = PUT_RAW(CG_REC_DRAW_IDX, CgRecDrawIdx);
            if (r)
                *r = (CgRecDrawIdx){s->prim, s->itype, s->count, s->base_vertex, s->base_instance,
                                    s->instances ? s->instances : 1, s->ibuf};
            break;
        }
        case OP_DRAW_IDX_IND: {
            put_graphics_c0();
            put_graphics_push();
            const p_draw_idx_ind *s = a;
            CgRecDrawIdxInd *r = PUT_RAW(CG_REC_DRAW_IDX_IND, CgRecDrawIdxInd);
            if (r) *r = (CgRecDrawIdxInd){s->prim, s->itype, s->ibuf, s->ind};
            break;
        }
        case OP_DRAW_INDIRECT: {
            put_graphics_c0();
            put_graphics_push();
            const p_draw_indirect *s = a;
            CgRecDrawIndirect *r = PUT_RAW(CG_REC_DRAW_INDIRECT, CgRecDrawIndirect);
            if (r) *r = (CgRecDrawIndirect){s->prim, s->itype, s->draws, s->stride, s->ibuf, s->ind, s->count};
            break;
        }
        case OP_DRAW_MESH: {   // (NVN 2: the bound program's task and mesh stages)
            put_graphics_c0();
            put_graphics_push();
            const p_draw_mesh *s = a;
            CgRecDrawMesh *r = PUT_RAW(CG_REC_DRAW_MESH, CgRecDrawMesh);
            if (r) *r = (CgRecDrawMesh){s->kind, s->x, s->y, s->z, s->draws, s->stride, s->ind, s->count};
            break;
        }
        case OP_DISPATCH: case OP_DISPATCH_IND: {
            if (!compute_on) {
                work_skipped[0]++;
                break;
            }
            walk_wrote_unknown();
            const p_dispatch *s = h->op == OP_DISPATCH ? a : NULL;
            const int32_t counts[3] = {s ? s->x : 0, s ? s->y : 0, s ? s->z : 0};
            const int c0 = put_c0(counts);
            CgRecDispatch *r = PUT(CG_REC_DISPATCH, CgRecDispatch);
            if (!r) break;
            if (s) {
                r->x = s->x, r->y = s->y, r->z = s->z;
            } else {
                r->ind = ((const p_dispatch_ind *)a)->ind;
                r->ind_c0 = c0 ? (int32_t)CG_NVN2_C0_DISPATCH : 0;   // (its counts into c0 by the GPU)
            }
            break;
        }
        case OP_BARRIER: {
            CgRecBarrier *r = PUT(CG_REC_BARRIER, CgRecBarrier);
            if (r) r->bits = ((const p_barrier *)a)->bits;
            break;
        }
        case OP_UPDATE_UB: {
            const p_update_ub *s = a;
            walk_wrote(s->dst, s->size);
            CgRecUpdate *r = walk_put_raw(CG_REC_UPDATE, sizeof *r + s->size);
            if (r) r->dst = s->dst, r->size = s->size, memcpy(r + 1, s->data, s->size);
            fx_add(OP_UPDATE_UB, s, sizeof *s, s->data, s->size);   // (kept with no GPU only: fx_cpu_transfers)
            break;
        }
        case OP_COPY_B2B: {
            const p_copy_b2b *s = a;
            if (!copy_on) {
                work_skipped[1]++;
                break;
            }
            walk_wrote(s->dst, s->size);
            CgRecCopyBuf *r = PUT_RAW(CG_REC_COPY_BUF, CgRecCopyBuf);
            if (r) *r = (CgRecCopyBuf){s->src, s->dst, s->size};
            fx_add(OP_COPY_B2B, s, sizeof *s, NULL, 0);
            break;
        }
        case OP_CLEAR_BUF: {
            const p_clear_buf *s = a;
            walk_wrote(s->addr, s->size);
            CgRecFillBuf *r = PUT_RAW(CG_REC_FILL_BUF, CgRecFillBuf);
            if (r) r->dst = s->addr, r->size = s->size, r->value = s->value, r->pad_ = 0;
            fx_add(OP_CLEAR_BUF, s, sizeof *s, NULL, 0);
            break;
        }
        case OP_COPY_STRIDE: copy_row_stride = ((const p_copy_stride *)a)->stride; break;
        case OP_COPY_IMAGE_STRIDE: copy_img_stride = ((const p_copy_stride *)a)->stride; break;
        case OP_COPY_B2T: case OP_COPY_T2B: {
            const p_copy_b2t *s = a;
            if (!copy_on) {
                work_skipped[1]++;
                break;
            }
            if (h->op == OP_COPY_T2B) walk_wrote_unknown();   // (its buffer extent is not worked out here)
            CgRecCopyBufImage *r = PUT(h->op == OP_COPY_B2T ? CG_REC_COPY_B2I : CG_REC_COPY_I2B, CgRecCopyBufImage);
            if (!r || !s->tex) break;
            r->buf = s->src, r->row_stride = copy_row_stride, r->img_stride = copy_img_stride;
            image_of(s->tex, &r->img);
            view_of(&s->view, s->has_view, &r->view);
            r->r = (CgRegion){s->r.xoffset, s->r.yoffset, s->r.zoffset, s->r.width, s->r.height, s->r.depth};
            r->flags = s->flags;
            break;
        }
        case OP_COPY_T2T: {
            const p_copy_t2t *s = a;
            if (!copy_on) {
                work_skipped[1]++;
                break;
            }
            CgRecCopyImage *r = PUT(CG_REC_COPY_I2I, CgRecCopyImage);
            if (!r || !s->src || !s->dst) break;
            image_of(s->src, &r->src), image_of(s->dst, &r->dst);
            view_of(&s->sv, s->has_sv, &r->sv), view_of(&s->dv, s->has_dv, &r->dv);
            r->sr = (CgRegion){s->sr.xoffset, s->sr.yoffset, s->sr.zoffset, s->sr.width, s->sr.height, s->sr.depth};
            r->dr = (CgRegion){s->dr.xoffset, s->dr.yoffset, s->dr.zoffset, s->dr.width, s->dr.height, s->dr.depth};
            r->flags = s->flags;
            break;
        }
        case OP_CLEAR_TEX: {
            const p_clear_tex *s = a;
            CgRecClearImage *r = PUT(CG_REC_CLEAR_IMAGE, CgRecClearImage);
            if (!r || !s->tex) break;
            image_of(s->tex, &r->img);
            view_of(&s->view, s->has_view, &r->view);
            r->r = (CgRegion){s->r.xoffset, s->r.yoffset, s->r.zoffset, s->r.width, s->r.height, s->r.depth};
            r->mask = s->mask, r->is_int = s->is_uint;
            memcpy(r->c.u, s->c.u, 16);
            break;
        }
        case OP_DLSS: {   // NVN 2's DLSS: the upscaler that stands in (gfx_upscale.h)
            GfxUpscaleFrame f;
            gfx_upscale_frame(a, image_of, &f);
            arena_reserve((sizeof(CgRecHdr) + sizeof(CgRecUpscale) + 7) & ~(size_t)7);
            const size_t start = w.used;
            int recorded = gfx_upscale_record(&w, &f);
            while (w.need > w.cap) {
                const size_t extra = w.need - start;
                w.used = w.need = start;
                arena_reserve(extra);
                recorded = gfx_upscale_record(&w, &f);
            }
            if (!recorded) unsupported[h->op]++;
            if (resolution_frame) {
                const CgRecHdr *record = w.used > start ? (const CgRecHdr *)(w.buf + start) : NULL;
                resolution_eval(&f, record ? (record->op == CG_REC_UPSCALE ? "DLSS requested" : "filtered copy")
                                           : "no record");
            }
            // The upscaler can emit its own upscaler or copy records through the same writer.
            for (size_t at = start; at < w.used;) {
                const CgRecHdr *record = (const CgRecHdr *)(w.buf + at);
                walk_transfer(record->op, at);
                if (walk_profile > 0) walk_count(record);
                at += record->size;
            }
            break;
        }
        case OP_SET_TEX_POOL: case OP_SET_SAMP_POOL: {
            const p_set_pool *s = a;
            CgRecPool *r = PUT(h->op == OP_SET_TEX_POOL ? CG_REC_TEX_POOL : CG_REC_SAMP_POOL, CgRecPool);
            if (r) r->addr = s->pool.addr, r->count = s->pool.count;
            break;
        }
        default: unsupported[h->op < OP_COUNT_ ? h->op : 0]++; break;   // render conditions, NVN 2 pushes
        }
    }
}

static PlatThread *done_thr;
static int done_quit;

// Only expose tickets whose completion records are installed, even if the GPU
// (or the null device) finishes while the producer is publishing them.
static uint64_t publish_effects(CgCore *c, uint64_t done) {
    const uint64_t ready = __atomic_load_n(&last_submit, __ATOMIC_ACQUIRE);
    if (done > ready) done = ready;
    uint64_t head;
    while ((head = fx_head_fence())) {
        if (cg_core_fence_failed(c, head)) fx_fail_head();
        else if (head <= done) fx_drain(head);
        else break;
    }
    if (done > effects_done) {
#ifdef __PROSPERO__
        if (fence_progress_at) fence_progress_at = plat_now_ns();
#endif
        effects_done = done;
        cg_core_effects_published(c, done);
    }
#ifdef __PROSPERO__
    if (effects_done >= ready) fence_progress_at = 0;
#endif
    return effects_done;
}

static void done_main(void *arg) {
    hos_hot_thread_enter(HOT_RENDER);
    CgCore *c = arg;
    plat_mutex_lock(&done_lock);
    for (;;) {
        while (!done_quit && !fx_head_fence()) plat_cond_wait(&done_cond, &done_lock);
        if (done_quit) break;
        uint64_t f = fx_head_fence();
        plat_mutex_unlock(&done_lock);
        cg_core_fence_wait(c, f, 10000000);   // recheck shutdown even if a ticket never signals
        uint64_t done = cg_core_fence_done(c);
        plat_mutex_lock(&done_lock);
        publish_effects(c, done);
    }
    plat_mutex_unlock(&done_lock);
    hos_hot_thread_leave();
}

static void *fx_cpu_addr(uint64_t addr, uint64_t size) { return cpu_addr(addr, size); }
static void fx_sync_signaled(const void *sync, uint64_t fence) { nvn_sync_profile_signal(sync, fence, 0); }

// After the submit of fence f: the batch's effects when the GPU is done with it
static void fx_submitted_core(CgCore *c, uint64_t f) {
    if (gpu_order < 0) {
        gpu_order = !setting_off("CORE_GPU_ORDER");
        FxHost h = {fx_cpu_addr, report, nvn_sync_profile_enabled() ? fx_sync_signaled : NULL};
        fx_setup(&h, gpu_order, !setting_off("CORE_FX_SUPERSEDE"));
    }
    plat_mutex_lock(&done_lock);
    if (cg_core_fence_failed(c, f)) fx_fail_recorded();
    if (fx_submitted(f)) {
        if (!done_thread) {
            done_quit = 0;
            done_thr = plat_thread_new_ex(done_main, c, "gfx-done", 256 << 10);
            if (!done_thr) rt_fatal("gfx: no completion thread");
            done_thread = 1;
        }
        plat_cond_signal(&done_cond);
    }
    __atomic_store_n(&last_submit, f, __ATOMIC_RELEASE);
    plat_mutex_unlock(&done_lock);
}

// The GPU's progress as the guest sees it: the signals of what is done are applied first. Returns that progress.
static uint64_t fx_catch_up(CgCore *c) {
    uint64_t done = cg_core_fence_done(c);
    plat_mutex_lock(&done_lock);
    uint64_t h = fx_head_fence();
    if (h && h <= done) fx_waits_applied++;
    done = publish_effects(c, done);
    plat_mutex_unlock(&done_lock);
    return done;
}

#ifdef __PROSPERO__
// Called with done_lock held. A command sync with no known producer uses the outstanding queue as its target.
static int fence_watch_pending(uint64_t pending, uint64_t submitted, const sync_t *sync) {
    return effects_done < pending && pending <= submitted &&
           !__atomic_load_n(&core_closing, __ATOMIC_ACQUIRE) &&
           (!sync || !__atomic_load_n(&sync->fenced, __ATOMIC_ACQUIRE));
}

// Waiters share the completion watermark so repeated short guest waits keep the same progress clock.
static int core_check_fence_progress(CgCore *c, uint64_t target, const sync_t *sync, const char *site) {
    const uint64_t observed = cg_core_fence_done(c);
    plat_mutex_lock(&done_lock);
    uint64_t done = publish_effects(c, observed);
    const uint64_t submitted = __atomic_load_n(&last_submit, __ATOMIC_ACQUIRE);
    const uint64_t pending = sync ? submitted : target;
    const uint64_t now = plat_now_ns();
    if (!fence_watch_pending(pending, submitted, sync)) {
        plat_mutex_unlock(&done_lock);
        return target && done >= target;
    }
    if (!fence_progress_at) fence_progress_at = now;
    const uint64_t progress_at = fence_progress_at;
    const uint64_t progress_ticket = done;
    plat_mutex_unlock(&done_lock);
    if (now - progress_at < fence_stall_ns) return 0;

    // The first poll can predate the stall by a scheduler delay. Confirm outside done_lock.
    const uint64_t confirm_at = plat_now_ns();
    const uint64_t confirmed = cg_core_fence_done(c);
    plat_mutex_lock(&done_lock);
    done = publish_effects(c, confirmed);
    const uint64_t current_submit = __atomic_load_n(&last_submit, __ATOMIC_ACQUIRE);
    const int stalled = done == progress_ticket && fence_progress_at == progress_at &&
                        (!sync || current_submit == pending) && fence_watch_pending(pending, current_submit, sync);
    plat_mutex_unlock(&done_lock);
    if (stalled) {
        rt_log("[RED] gfx: %s stalled at fence %llu waiting for %llu (%llu ms without GPU progress); retaining GPU state",
               site, (unsigned long long)done, (unsigned long long)pending,
               (unsigned long long)((confirm_at - progress_at) / 1000000));
        plat_exit(EXIT_FAILURE);
    }
    return target && done >= target;
}

static void core_sync_wait_pending(const sync_t *sync) {
    CORE_REF(c, 0);
    if (c) core_check_fence_progress(c, 0, sync, "nvnSyncWait (command fence)");
}
#endif

// ---- the state that lasts across submits. NVN's GPU state (viewports, blend states, bindings...) stays as the last
// command buffer left it; a capture that starts mid-game finds it only on the GPU (Unity sets its viewport once, in a
// command buffer submitted long before). The last record of each kind is kept here, given to the capture as the back
// end's GPU-only state (cap_snapshot, key CG_REC_SAVED_KEY) and submitted again by the replay before its first frame
// (cap_resource_write).
#undef EMIT_RANGE
#undef EMIT_SCALAR
#undef EMIT_RECORD

static void carry_record(CarryState *state, const CgRecHdr *h) {
    const void *a = h + 1;
    switch (h->op) {
    case CG_REC_VIEWPORTS: {
        const CgRecViewports *r = a;
        const uint32_t mask = carry_mask(r->first, r->n, sizeof r->v / sizeof r->v[0]);
        if (mask) {
            memcpy(state->vp.v + r->first, r->v, (size_t)r->n * sizeof r->v[0]);
            state->vp_valid |= mask;
        }
        break;
    }
    case CG_REC_SCISSORS: {
        const CgRecScissors *r = a;
        const uint32_t mask = carry_mask(r->first, r->n, sizeof r->r / sizeof r->r[0]);
        if (mask) {
            memcpy(state->sc.r + r->first, r->r, (size_t)r->n * sizeof r->r[0]);
            state->sc_valid |= mask;
        }
        break;
    }
    case CG_REC_DEPTH_RANGES: {
        const CgRecDepthRanges *r = a;
        const uint32_t mask = carry_mask(r->first, r->n, sizeof r->r / sizeof r->r[0]);
        if (mask) {
            memcpy(state->dr.r + r->first, r->r, (size_t)r->n * sizeof r->r[0]);
            state->dr_valid |= mask;
        }
        break;
    }
    case CG_REC_STATE: {
        const CgRecState *r = a;
        if (r->kind == CG_STATE_BLEND && r->v[0] < 8) state->blend[r->v[0]] = *r, state->has_blend[r->v[0]] = 1;
        else if ((unsigned)r->kind < CG_STATE_KINDS) state->other[r->kind] = *r, state->has_other[r->kind] = 1;
        break;
    }
    case CG_REC_VATTR: {
        const CgRecVattr *r = a;
        const uint32_t mask = carry_mask(r->first, r->n, sizeof r->a / sizeof r->a[0]);
        if (mask) {
            memcpy(state->va.a + r->first, r->a, (size_t)r->n * sizeof r->a[0]);
            state->va_valid |= mask;
        }
        break;
    }
    case CG_REC_VSTREAM: {
        const CgRecVstream *r = a;
        const uint32_t mask = carry_mask(r->first, r->n, CG_MAX_VERTEX);
        if (mask) {
            memcpy(state->vs.stride + r->first, r->stride, (size_t)r->n * sizeof r->stride[0]);
            memcpy(state->vs.divisor + r->first, r->divisor, (size_t)r->n * sizeof r->divisor[0]);
            state->vs_valid |= mask;
        }
        break;
    }
    case CG_REC_VBUF: {
        const CgRecVbuf *r = a;
        const uint32_t mask = carry_mask(r->first, r->n, sizeof r->r / sizeof r->r[0]);
        if (mask) {
            memcpy(state->vb.r + r->first, r->r, (size_t)r->n * sizeof r->r[0]);
            state->vb_valid |= mask;
            state->vb_rebind &= ~mask;
        }
        break;
    }
    case CG_REC_UBO: {
        const CgRecBuf *r = a;
        if ((unsigned)r->stage < CG_STAGES && (unsigned)r->index < CG_MAX_UBO) {
            state->ubo[r->stage][r->index] = *r;
            state->ubo_valid[r->stage] |= 1u << r->index;
            state->ubo_rebind[r->stage] &= ~(1u << r->index);
        }
        break;
    }
    case CG_REC_CONST: {
        const CgRecConst *r = a;
        if ((unsigned)r->stage >= CG_STAGES || r->bank != 2 || r->size != BANK2_BYTES) break;
        memcpy(state->bank2[r->stage], r + 1, BANK2_BYTES), state->has_bank2[r->stage] = 1;
        break;
    }
    case CG_REC_STENCIL: {
        const CgRecStencil *r = a;
        for (int f = 0; f < 2; f++)
            if ((r->face >> f & 1) && (unsigned)r->which < 3) state->stencil[f][r->which] = *r, state->stencil[f][r->which].face = 1 << f, state->has_stencil[f][r->which] = 1;
        break;
    }
    case CG_REC_POLY_OFFSET: state->po = *(const CgRecPolyOffset *)a, state->has_po = 1; break;
    case CG_REC_BLEND_COLOR: state->bc = *(const CgRecBlendColor *)a, state->has_bc = 1; break;
    case CG_REC_FLAG: {
        const CgRecFlag *r = a;
        if ((unsigned)r->flag < CG_FLAGS) state->flag[r->flag] = *r, state->has_flag[r->flag] = 1;
        break;
    }
    case CG_REC_PRIM_RESTART: state->pr = *(const CgRecPrimRestart *)a, state->has_pr = 1; break;
    case CG_REC_PROGRAM: {
        const CgRecProgram *r = a;
        const int compute = r->stages == CG_PROGRAM_COMPUTE;
        state->prog[compute] = *r;
        state->has_prog[compute] = 1;
        break;
    }
    default: break;
    }
}

static void carry_walk(const uint8_t *p, size_t n, uint64_t *scanned, int restoring) {
    uint64_t count = 0;
    for (const uint8_t *end = p + n; p + sizeof(CgRecHdr) <= end;) {
        const CgRecHdr *h = (const CgRecHdr *)p;
        if (h->op == CG_REC_END || h->size < sizeof *h) break;
        carry_record(carry, h);
        if (restoring && h->op == CG_REC_CONST && h->size >= sizeof *h + sizeof(CgRecConst)) {
            const CgRecConst *r = (const CgRecConst *)(h + 1);
            if (r->bank == 0 && (unsigned)r->stage < CG_STAGES && (GFX_GRAPHICS_STAGES >> r->stage & 1) &&
                r->size <= h->size - sizeof *h - sizeof *r) {
                // Keep the restored bank until a new bind changes the stage's state, and preserve restored slots.
                int full = gfx_c0_unpack_ssbo(gfx_ssbo[r->stage], r->stage, (const uint8_t *)(r + 1), r->size);
                if (r->stage == CG_STAGE_FS) {
                    uint32_t restored_samples = 1;
                    if (gfx_c0_unpack_samples((const uint8_t *)(r + 1), r->size, &restored_samples))
                        gfx_samples = restored_samples;
                    else
                        gfx_samples = 0, full = 0;   // force the next OP_SET_RT to regenerate FS sample rows
                }
                if (full) gfx_c0_restored &= ~(1u << r->stage);
                else gfx_c0_restored |= 1u << r->stage;
                gfx_c0_dirty &= ~(1u << r->stage);
            }
        }
        count++;
        p += h->size;
    }
    if (scanned) *scanned += count;
}

#define CARRY_PUT(op, T, v) do { T *r_ = cg_rec_put(cw, (op), sizeof(T)); if (r_) *r_ = (v); } while (0)
static void carry_write_range(CgRecWriter *cw, uint32_t op, uint32_t valid, const void *data, size_t element,
                              size_t record_size) {
    // Saved capture state keeps full-size payloads so older layout-2 readers accept CGRS2.
    for (int first = 0; valid; ) {
        while (!(valid & 1)) first++, valid >>= 1;
        int n = 0;
        while (valid & 1) n++, valid >>= 1;
        int32_t *r = cg_rec_put(cw, op, record_size);
        if (r) {
            r[0] = first, r[1] = n;
            memcpy(r + 2, (const uint8_t *)data + (size_t)first * element, (size_t)n * element);
        }
        first += n;
    }
}

static void carry_write(CgRecWriter *cw) {
    carry_write_range(cw, CG_REC_VIEWPORTS, carry->vp_valid, carry->vp.v, sizeof carry->vp.v[0], sizeof(CgRecViewports));
    carry_write_range(cw, CG_REC_SCISSORS, carry->sc_valid, carry->sc.r, sizeof carry->sc.r[0], sizeof(CgRecScissors));
    carry_write_range(cw, CG_REC_DEPTH_RANGES, carry->dr_valid, carry->dr.r, sizeof carry->dr.r[0], sizeof(CgRecDepthRanges));
    for (int i = 0; i < 8; i++) if (carry->has_blend[i]) CARRY_PUT(CG_REC_STATE, CgRecState, carry->blend[i]);
    for (int i = 0; i < CG_STATE_KINDS; i++) if (carry->has_other[i]) CARRY_PUT(CG_REC_STATE, CgRecState, carry->other[i]);
    carry_write_range(cw, CG_REC_VATTR, carry->va_valid, carry->va.a, sizeof carry->va.a[0], sizeof(CgRecVattr));
    for (uint32_t valid = carry->vs_valid, first = 0; valid; ) {
        while (!(valid & 1)) first++, valid >>= 1;
        uint32_t n = 0;
        while (valid & 1) n++, valid >>= 1;
        CgRecVstream *r = cg_rec_put(cw, CG_REC_VSTREAM, sizeof *r);
        if (r) {
            r->first = (int32_t)first, r->n = (int32_t)n;
            memcpy(r->stride, carry->vs.stride + first, (size_t)n * sizeof r->stride[0]);
            memcpy(r->divisor, carry->vs.divisor + first, (size_t)n * sizeof r->divisor[0]);
        }
        first += n;
    }
    carry_write_range(cw, CG_REC_VBUF, carry->vb_valid, carry->vb.r, sizeof carry->vb.r[0], sizeof(CgRecVbuf));
    for (int s = 0; s < CG_STAGES; s++) {
        for (int i = 0; i < CG_MAX_UBO; i++) if (carry->ubo_valid[s] >> i & 1) CARRY_PUT(CG_REC_UBO, CgRecBuf, carry->ubo[s][i]);
        if (carry->has_bank2[s]) {
            CgRecConst *r = cg_rec_put(cw, CG_REC_CONST, sizeof *r + BANK2_BYTES);
            if (r) r->stage = s, r->bank = 2, r->size = BANK2_BYTES, memcpy(r + 1, carry->bank2[s], BANK2_BYTES);
        }
    }
    for (int f = 0; f < 2; f++)
        for (int k = 0; k < 3; k++) if (carry->has_stencil[f][k]) CARRY_PUT(CG_REC_STENCIL, CgRecStencil, carry->stencil[f][k]);
    if (carry->has_po) CARRY_PUT(CG_REC_POLY_OFFSET, CgRecPolyOffset, carry->po);
    if (carry->has_bc) CARRY_PUT(CG_REC_BLEND_COLOR, CgRecBlendColor, carry->bc);
    for (int i = 0; i < CG_FLAGS; i++) if (carry->has_flag[i]) CARRY_PUT(CG_REC_FLAG, CgRecFlag, carry->flag[i]);
    if (carry->has_pr) CARRY_PUT(CG_REC_PRIM_RESTART, CgRecPrimRestart, carry->pr);
    cg_rec_end(cw);
}

// The images the GPU drew or copied into, for a capture (gfx/cap README "What only the GPU holds"): render targets a
// later frame reads (history, exposure, a glyph cache drawn once), textures the game streamed in through GPU copies.
// Key: "CGIM", version 1, the levels' bits, the CgImage; the bytes: cg_core_gpu_images' texels. Not written back into
// guest memory: an image the core keeps of a texture the game has let go may lie over memory reused since (Orbitals'
// shader code), and an image in a pool the CPU cannot see is never taken from its storage anyway.
#define CAP_IMG_MAGIC "CGIM"
typedef struct { char magic[4]; uint32_t version, levels, pad; CgImage img; } CapImgKey;
static void cap_img(void *u, const CgImage *img, uint32_t levels, const uint8_t *texels, uint64_t n) {
    GfxCapSink *sink = u;
    CapImgKey k;
    memset(&k, 0, sizeof k);
    memcpy(k.magic, CAP_IMG_MAGIC, 4);
    k.version = 1, k.levels = levels, k.img = *img;
    sink->res(sink->u, &k, (uint32_t)sizeof k, texels, n);
    sink->res_count++, sink->res_bytes += n;
}

// The pools the CPU cannot see: their bytes live on the device only (what GPU copies and compute stores put there:
// Unreal's scene data, the instances of every static mesh). The pool is named by its storage address here, not by its
// NVN object (core_cap_pool_write takes the same)
static void cap_pool(void *u, uint64_t pool, uint64_t offset, const uint8_t *bytes, uint64_t n) {
    GfxCapSink *sink = u;
    sink->pool(sink->u, pool, offset, bytes, n);
    sink->pool_bytes += n;
}

static void core_cap_snapshot(GfxCapSink *sink) {
    CORE_REF(c, 1);
    if (!c) return;
    const size_t cap = 64 << 10;
    uint8_t *buf = malloc(cap);
    CgRecWriter cw = {buf, cap, 0, 0};
    uint64_t skipped = 0;
    submit_lock(__func__);
    cg_core_gpu_pools(c, cap_pool, sink);
    cg_core_gpu_images(c, cap_img, sink, &skipped);
    if (buf) carry_write(&cw);
    submit_release(__func__);
    sink->res_skipped += skipped;
    if (buf && cw.need <= cw.cap) {
        sink->res(sink->u, CG_REC_SAVED_KEY, (uint32_t)(sizeof CG_REC_SAVED_KEY - 1), buf, cw.used);
        sink->res_count++, sink->res_bytes += cw.used;
    }
    free(buf);
}

static int core_cap_pool_write(uint64_t pool, uint64_t off, const void *p, uint64_t n) {
    CORE_REF(c, 1);
    if (!c) return 0;
    submit_lock(__func__);
    int ok = cg_core_pool_restore(c, pool, off, p, n);
    submit_release(__func__);
    return ok;
}

static int core_cap_resource_write(const void *key, uint32_t key_len, const void *p, uint64_t n) {
    if (key_len == sizeof(CapImgKey) && !memcmp(key, CAP_IMG_MAGIC, 4)) {
        CapImgKey k;
        memcpy(&k, key, sizeof k);
        if (k.version != 1) return 0;
        CORE_REF(c, 1);
        if (!c) return 0;
        submit_lock(__func__);
        memset(raw_state, 0, sizeof raw_state);
        int ok = cg_core_restore_image(c, &k.img, k.levels, p, n);
        submit_release(__func__);
        return ok;
    }
    const char *why = NULL;
    if (!cg_rec_saved_key_check(key, key_len, &why)) {
        if (key_len > 4 && !memcmp(key, "CGRS", 4)) rt_log("replay: the graphics state the capture started with is not set: %s", why);
        return 0;
    }
    if (n % 8 || !cg_rec_valid(p, n)) {   // (records of another size than this build's: refused whole)
        rt_log("replay: the graphics state the capture started with is not set: its records do not check (%llu bytes)",
               (unsigned long long)n);
        return 0;
    }
    static uint8_t *copy;   // the core reads it at submit only; kept for the run
    free(copy);
    if (!(copy = malloc(n))) return 0;
    memcpy(copy, p, n);
    const void *recs[1] = {copy};
    size_t bytes[1] = {n};
    CORE_REF(c, 1);
    if (!c) return 0;
    submit_lock(__func__);   // (the carried state and the core: as every submit)
    if (__atomic_load_n(&core_closing, __ATOMIC_ACQUIRE)) {
        submit_release(__func__);
        return 0;
    }
    memset(raw_state, 0, sizeof raw_state);
    carry_walk(copy, n, walk_profile_enabled() ? &walk_counts.restored : NULL, 1);
    carry->has_prog[0] = carry->has_prog[1] = 0;
    carry->rt_valid = 0;
    uint64_t ticket = cg_core_submit(c, recs, bytes, 1);
    plat_mutex_lock(&done_lock);
    __atomic_store_n(&last_submit, ticket, __ATOMIC_RELEASE);   // the restore has no guest effects
    plat_mutex_unlock(&done_lock);
    submit_release(__func__);
    rt_log("replay: the graphics state the capture started with is set again (%llu bytes)", (unsigned long long)n);
    return 1;
}


// TRACE=perf: the time submits took (the lock taken, the command buffers walked, the core's recording and submit)
_Atomic uint64_t nvn_perf_submit_ns, nvn_perf_walk_ns, nvn_perf_lock_ns, nvn_perf_submits;

// Protected by submit_lock. Only reporting frames take timestamps.
typedef struct { uint64_t lock, pending, walk, core, tail; } ImportSubmitTimes;
static ImportSubmitTimes import_submit_times;

static int import_measure_frame(uint64_t frame) {
    return import_stats_enabled && frame % import_report_every == 0;
}

static uint64_t core_submit(const uint64_t *handles, int n, uint64_t submitted_ticks) {
    (void)submitted_ticks;
    int profile = cg_core_async_profile_enabled();
    const int perf = (rt_trace & RT_TRACE_PERF) != 0;
    const int measure = import_stats_enabled &&
        import_measure_frame(__atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED));
    const uint64_t t_lock = (perf || profile || measure) ? plat_now_ns() : 0;
    CORE_REF(c, 1);
    if (!c) return 0;
    submit_take(__func__);
    const int stats = import_stats_enabled &&
        import_measure_frame(__atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED));
    const uint64_t t_pending = perf || stats ? plat_now_ns() : 0;
    pend_apply();
    if (__atomic_load_n(&core_closing, __ATOMIC_ACQUIRE)) {
        submit_release(__func__);
        return 0;
    }
    HITCH("walk_begin", __func__, n, 0);
    const unsigned cpu_phase = ps5_cpu_enter(PS5_CPU_WALK);
    const uint64_t t_walk = t_lock || stats ? plat_now_ns() : 0;
    static int track_carry = -1, dedup_state;
    if (track_carry < 0) {
        const char *setting = getenv("CG_NV_CARRY_DURING_WALK");
        track_carry = !setting || atoi(setting);
        setting = getenv("CG_NV_DEDUP_STATE");
        dedup_state = !setting || atoi(setting);
    }
    const int profile_walk = walk_profile_enabled();
    const uint64_t frame = perf ? __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED) + 1 : 0;
    resolution_frame = frame % RESOLUTION_SAMPLE_PERIOD == 0 ? frame : 0;
    walk_carry = track_carry ? carry : NULL;
    dedup_carry = track_carry && dedup_state ? carry : NULL;
    carry->rt_valid = 0;
    if (!dedup_carry) memset(raw_state, 0, sizeof raw_state);
    walk_transfer_count = 0;
    if (profile_walk) memset(&walk_attempt, 0, sizeof walk_attempt);
    w = (CgRecWriter){arena, arena_cap, 0, 0};
    fx_reset();
    queue_observers = 0;
    n_walk_writes = 0;
    counter_reports = 0;
    if (occlusion < 0) {
        occlusion = !setting_off("CORE_OCCLUSION");
        gpu_timestamps = !setting_off("CORE_GPU_ORDER");
    }
    CgRecFlag *o = PUT(CG_REC_FLAG, CgRecFlag);   // the device's window origin, for every batch
    if (o) o->flag = CG_FLAG_ORIGIN_UPPER_LEFT, o->value = nvn_origin_upper_left();
    carry_emitted(o);
    for (int i = 0; i < n; i++) walk(c, handles[i], 0);
    walk_put(CG_REC_END, 0);
    walk_carry = dedup_carry = NULL;
    if (w.need != w.used) rt_fatal("gfx: truncated command recording (%zu of %zu bytes)", w.used, w.need);
    // Transfer the flattened recording from the writer to this submission.
    // The command handles and deferred source pointers end at walk().
    uint8_t *owned = arena;
    const void *recs[1] = {owned};
    const size_t bytes[1] = {w.used};
    arena = NULL;
    w = (CgRecWriter){0};
    ps5_cpu_leave(cpu_phase);
    HITCH("encode_begin", __func__, bytes[0], 0);
    const uint64_t t_core = t_lock || stats ? plat_now_ns() : 0;
    cg_core_queue_observers(c, queue_observers);
    const size_t *offsets[] = {walk_transfers};
    uint64_t f = cg_core_submit_at_hint(c, recs, bytes, 1, profile ? t_lock : 0, offsets, &walk_transfer_count);
    HITCH("encode_end", __func__, bytes[0], f);
    const uint64_t t_end = perf || stats ? plat_now_ns() : 0;
    if (resolution_frame) resolution_scan(owned, bytes[0]);
    if (!track_carry) carry_walk(owned, bytes[0], profile_walk ? &walk_counts.scanned : NULL, 0);
    if (profile_walk) {
        walk_counts.tracked += walk_attempt.tracked;
        for (unsigned op = 0; op < CG_REC_OP_COUNT; op++) {
            walk_counts.records[op] += walk_attempt.records[op];
            walk_counts.bytes[op] += walk_attempt.bytes[op];
        }
    }
    fx_submitted_core(c, f);
    arena = owned;   // recycle after the inline consumer has finished with the bytes
    if (stats) {
        if (t_lock) import_submit_times.lock += t_pending - t_lock;
        import_submit_times.pending += t_walk - t_pending;
        import_submit_times.walk += t_core - t_walk;
        import_submit_times.core += t_end - t_core;
        import_submit_times.tail += plat_now_ns() - t_end;
    }
    submit_release(__func__);
    if (perf) {
        const uint64_t tail = plat_now_ns() - t_end;
        nvn_perf_lock_ns += t_walk - t_lock, nvn_perf_walk_ns += t_core - t_walk, nvn_perf_submit_ns += t_end - t_core;
        nvn_perf_submits++;
        const uint64_t times[NV_PERF_COLUMNS] = {t_pending - t_lock, t_walk - t_pending, t_core - t_walk,
                                               t_end - t_core, tail, 0};
        nvn_perf_record(NV_PERF_SUBMIT, times, t_core, f);
    }
    return f;
}

#if defined(_WIN32) && defined(__x86_64__)
static uint64_t core_submit_sampled(const uint64_t *handles, int n, uint64_t submitted_ticks) {
    if (!hos_native_sampling()) return core_submit(handles, n, submitted_ticks);
    hos_native_core(1);
    uint64_t fence = core_submit(handles, n, submitted_ticks);
    hos_native_core(0);
    return fence;
}
#endif

// ---- the rest of the back-end interface

static int core_wait_ticket(CgCore *c, uint64_t value, uint64_t timeout_ns, const char *site);

static int core_pool_init(pool_t *p) {
    // GPU_NO_ACCESS (non-physical CPU-only staging/command pools) is never GPU-read. SHADER_CODE only says a pool MAY
    // hold shader code, not that it holds nothing else: Orbitals keeps its vertex, index and uniform data in such pools
    // (flags 0x64), so those are given to the core like any other.
    if ((p->flags & NVN_MEMORY_POOL_FLAGS_GPU_NO_ACCESS) && !(p->flags & NVN_MEMORY_POOL_FLAGS_PHYSICAL)) return 1;
    CORE_REF(c, 1);
    // A loader thread can make a pool while the process exits (a present cap, plat_exit). Refusing it makes the SDK
    // abort and turns a clean exit into a crash, so the pool is accepted without the core: nothing draws from it again.
    if (!c) return __atomic_load_n(&core_closing, __ATOMIC_ACQUIRE) ? 1 : 0;
    uint32_t flags = 0;
    if (!nvn_gpu_only((uint64_t)(uintptr_t)p->mem)) flags |= CG_POOL_CPU_VISIBLE;
    // CPU_NO_ACCESS: the game does not write the pool once it is made (nvnMemoryPoolMap gives it no pointer), so the
    // core uploads its bytes once instead of asking for its written pages every batch. CORE_NOACCESS_UNWATCHED=0: asked
    // as before (the A/B)
    if ((flags & CG_POOL_CPU_VISIBLE) && (p->flags & NVN_MEMORY_POOL_FLAGS_CPU_NO_ACCESS) &&
        !setting_off("CORE_NOACCESS_UNWATCHED"))
        flags |= CG_POOL_NO_CPU_WRITE;
    // COMPRESSIBLE is a memory-compression hint, not a promise that the pool holds images only: a game may keep buffers
    // and plain CPU-written texels in a compressible CPU-visible pool (SD GUNDAM G GENERATION CROSS RAYS does, per
    // nxnative). Only a CPU_NO_ACCESS compressible pool is treated as image/render-target storage.
    if ((p->flags & NVN_MEMORY_POOL_FLAGS_COMPRESSIBLE) && (p->flags & NVN_MEMORY_POOL_FLAGS_CPU_NO_ACCESS))
        flags |= CG_POOL_TEXTURE_ONLY;
    // a virtual pool has no memory: its pages are physical pools' pages (core_pool_map_virtual). CORE_VPOOLS=0: a
    // GPU-only pool of its own, mappings ignored (the A/B)
    if ((p->flags & NVN_MEMORY_POOL_FLAGS_VIRTUAL) && !setting_off("CORE_VPOOLS"))
        flags = CG_POOL_VIRTUAL | (flags & CG_POOL_TEXTURE_ONLY);
    if (p->flags & (NVN_MEMORY_POOL_FLAGS_VIRTUAL | NVN_MEMORY_POOL_FLAGS_PHYSICAL))
        rt_log("gfx: %s pool %#llx + %#llx (flags %#x)", p->flags & NVN_MEMORY_POOL_FLAGS_VIRTUAL ? "virtual" : "physical",
               (unsigned long long)(uintptr_t)p->mem, (unsigned long long)p->size, p->flags);
    if (!p->mem || !p->size) return 1;
    if (!(flags & CG_POOL_VIRTUAL)) plat_gpu_mark_mapping((uintptr_t)p->mem, p->size);
    // A pool whose storage the core may back with its own pages (CPU-visible, not texture-only: a placed map copies the
    // pages' bytes, then maps the driver's memory over them) is added now, before the game writes into it: applied
    // later from the queue, the copy raced the game's first writes, and the bytes written between the copy and the map
    // were lost. Unreal writes shader code into a pool right after making it; Orbitals' shelter then had programs of
    // zeros or old texels that failed to translate, and their draws were skipped.
    // So the core places or imports the pages here, on the game's thread and without the submit lock
    // (cg_core_pool_prepare), and only the add is queued. A pool the core would back but cannot prepare ahead (spare
    // pools on) is added now under the lock. In MIRROR the copy takes the pages' bytes when it is made, later, and
    // the write watch has every write since: queued as the rest.
    void *prepared = NULL;
    if ((flags & CG_POOL_CPU_VISIBLE) && !(flags & CG_POOL_TEXTURE_ONLY)) {
        static int mode = -1;
        if (mode < 0) {
            CgCoreMemInfo mi;
            memset(&mi, 0, sizeof mi);
            cg_core_mem_info(c, &mi);
            mode = (int)mi.mode;
        }
        if (mode == CG_MEM_IMPORT && !(prepared = cg_core_pool_prepare(c, (uint64_t)(uintptr_t)p->mem, p->size, flags))) {
            submit_lock(__func__);
            int added = cg_core_pool_add_flags(c, (uint64_t)(uintptr_t)p->mem, p->size, flags);
            submit_release(__func__);
            return added;
        }
    }
    // Queued, as the game's movie threads make pools every frame while a submit holds the lock; its finalize, the next
    // submit and any other holder of the lock apply it first
    PendOp o;
    memset(&o, 0, sizeof o);
    o.kind = PEND_POOL;
    o.u.range.addr = (uint64_t)(uintptr_t)p->mem, o.u.range.size = p->size, o.u.range.flags = flags;
    o.u.range.prepared = prepared;
    pend_push(&o);
    return 1;
}
static void core_pool_fini(pool_t *p) {
    CORE_REF(c, 1);
    if (!c) return;
    if (!p->mem) return;
    const uint64_t addr = (uint64_t)(uintptr_t)p->mem;
    submit_lock(__func__);
    const uint64_t fence = cg_core_pool_remove_fence(c, addr);
    if (fence) {
        // Wait for the submitted backlog outside the lock. Removal checks for submissions that raced the wait.
        submit_release(__func__);
        if (!core_wait_ticket(c, fence, UINT64_MAX, __func__) && __atomic_load_n(&core_closing, __ATOMIC_ACQUIRE)) return;
        submit_lock(__func__);
    }
    cg_core_pool_remove(c, addr);
    carry_invalidate_buffers();
    submit_release(__func__);
}
// MapVirtual: the virtual pool's pages reach the physical pools' pages (the core resolves the GPU addresses through
// its map; the requests were checked in nvn_api_core.c). A physical pool's GPU address is its mem: the game's storage
// for a CPU-visible one, its GPU window range otherwise.
static int core_pool_map_virtual(pool_t *v, int n, const void *requests) {
    const nvn_mapping_t *r = requests;
    if (setting_off("CORE_VPOOLS")) return 1;
    CgPoolMapping stack[64], *m = n <= 64 ? stack : malloc(sizeof *m * (size_t)n);
    if (!m) return 0;
    static uint64_t calls, mapped, unmapped;
    for (int i = 0; i < n; i++) {
        const pool_t *p = (const pool_t *)(const void *)r[i].physical_pool;
        m[i].vaddr = (uint64_t)(uintptr_t)v->mem + (uint64_t)r[i].virtual_offset;
        m[i].paddr = p ? (uint64_t)(uintptr_t)p->mem + (uint64_t)r[i].physical_offset : 0;
        m[i].size = r[i].size;
        if (p) {
            plat_gpu_mark_mapping(m[i].paddr, m[i].size);
            mapped += r[i].size;
        }
        else unmapped += r[i].size;
        if (calls < 4 && i < 4)
            rt_log("gfx: MapVirtual %#llx + %#llx -> %#llx (storage class %#x)", (unsigned long long)m[i].vaddr,
                   (unsigned long long)m[i].size, (unsigned long long)m[i].paddr, r[i].storage_class);
    }
    CORE_REF(c, 1);
    if (!c) {
        if (m != stack) free(m);
        return 0;
    }
    submit_lock(__func__);
    int ok = cg_core_pool_map(c, m, n);
    if (ok && n) carry_invalidate_buffers();
    submit_release(__func__);
    if (m != stack) free(m);
    calls++;
    if (!(calls & (calls - 1)))
        rt_log("gfx: MapVirtual %llu calls: %.1f MiB mapped, %.1f MiB unmapped", (unsigned long long)calls,
               mapped / 1048576.0, unmapped / 1048576.0);
    return ok;
}
static void core_texture_register(const dpool_ref *pool, int id, const tex_t *t, const view_t *v) {
    (void)pool;
    if (id < 0) return;
    CgImage img;
    CgView view;
    if (!t || t->magic != NVN_TEX_MAGIC) {
        CORE_REF(c, 1);
        if (!c) return;
        PendOp o;
        memset(&o, 0, sizeof o);
        o.kind = PEND_TEXTURE_GONE, o.id = (uint32_t)id;
        pend_push(&o);
        return;
    }
    image_of(t, &img);
    view_of(v, v != NULL, &view);
    if (nvn_gpu_only(img.addr)) {   // (which textures live in virtual pools: the first ones, then the count)
        const pool_t *p = nvn_pool_find(img.addr, 1);
        static uint64_t in_virtual;
        if (p && (p->flags & NVN_MEMORY_POOL_FLAGS_VIRTUAL)) {
            uint64_t k = __atomic_add_fetch(&in_virtual, 1, __ATOMIC_RELAXED);
            if (k <= 24 || !(k & (k - 1)))
                rt_log("gfx: texture id %d in virtual pool %#llx + %#llx: %ux%ux%u format %#x target %u levels %u, "
                       "%#llx bytes (%llu so far)", id, (unsigned long long)(uintptr_t)p->mem,
                       (unsigned long long)(img.addr - (uintptr_t)p->mem), img.width, img.height, img.depth, img.format,
                       img.target, img.levels, (unsigned long long)img.size, (unsigned long long)k);
        }
    }
    // the texture's own swizzle (TextureBuilderSetSwizzle) when the view sets none
    if (!(v && v->set_swizzle)) {
        uint8_t sw[4] = {(uint8_t)t->d.swizzle_r, (uint8_t)t->d.swizzle_g, (uint8_t)t->d.swizzle_b, (uint8_t)t->d.swizzle_a};
        memcpy(view.swizzle, sw, 4);
    }
    CORE_REF(c, 1);
    if (!c) return;
    PendOp o;
    memset(&o, 0, sizeof o);
    o.kind = PEND_TEXTURE, o.id = (uint32_t)id;
    o.u.tex.img = img, o.u.tex.view = view;
    pend_push(&o);
}
static void core_sampler_register(const dpool_ref *pool, int id, const samp_par *s) {
    (void)pool;
    if (id < 0 || !s) return;
    CgSampler o = {s->minf, s->magf, {s->ws, s->wt, s->wr}, s->cmp_mode, s->cmp_func, s->reduction,
                   s->lod_min, s->lod_max, s->lod_bias, s->aniso, {s->border[0], s->border[1], s->border[2], s->border[3]}};
    CORE_REF(c, 1);
    if (!c) return;
    PendOp q;
    memset(&q, 0, sizeof q);
    q.kind = PEND_SAMPLER, q.id = (uint32_t)id;
    q.u.samp = o;
    pend_push(&q);
}
static void core_texture_release(const tex_t *t) { (void)t; }
static void core_program_release(const prog_t *p) { (void)p; }   // the core keeps programs: recordings in flight name them
static int core_wait_ticket(CgCore *c, uint64_t value, uint64_t timeout_ns, const char *site) {
    (void)site;
    const uint64_t start = timeout_ns == UINT64_MAX ? 0 : plat_now_ns();
    while (!__atomic_load_n(&core_closing, __ATOMIC_ACQUIRE)) {
        const uint64_t elapsed = timeout_ns == UINT64_MAX ? 0 : plat_now_ns() - start;
        const uint64_t remaining = elapsed < timeout_ns ? timeout_ns - elapsed : 0;
        const uint64_t slice = remaining < 10000000 ? remaining : 10000000;
        if (cg_core_fence_wait(c, value, slice)) return 1;
#ifdef __PROSPERO__
        if (cg_core_fence_failed(c, value)) break;
        if (core_check_fence_progress(c, value, NULL, site)) return 1;
        if (slice == remaining) break;
#else
        if (slice == remaining || cg_core_fence_failed(c, value)) break;
#endif
    }
    return 0;
}

static int core_fence_wait(uint64_t value, uint64_t timeout_ns) {
    if (import_stats_enabled && __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED) % 240 == 239)
        __atomic_fetch_add(&observe_fence_waits, 1, __ATOMIC_RELAXED);
    CORE_REF(c, 1);
    if (!c) return 0;
    const uint64_t start = nvn_sync_gpu_begin();
    const int ready = core_wait_ticket(c, value, timeout_ns, "NVN fence wait");
    nvn_sync_gpu_end(start);
    if (!ready)
        return fx_catch_up(c) >= value && !cg_core_fence_failed(c, value);
    plat_mutex_lock(&done_lock);
    const uint64_t done = publish_effects(c, value);
    plat_mutex_unlock(&done_lock);
    return done >= value;
}
static int core_fence_failed(uint64_t value) {
    CORE_REF(c, 0);
    return c ? cg_core_fence_failed(c, value) : __atomic_load_n(&core_closing, __ATOMIC_ACQUIRE);
}
static void core_guest_timing(GfxGuestTiming kind, uint64_t ns, uint64_t fence) {
    CORE_REF(c, 0);
    if (!c) return;
    static const CgCoreGuestTiming metrics[] = {CG_GUEST_SUBMIT, CG_GUEST_SYNC, CG_GUEST_ACQUIRE};
    if (kind == GFX_TIME_SUBMIT) cg_core_submit_returned(c, fence);
    cg_core_guest_timing(c, metrics[kind], ns);
}
static uint64_t core_fence_done(void) {
    if (import_stats_enabled && __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED) % 240 == 239)
        __atomic_fetch_add(&observe_fence_polls, 1, __ATOMIC_RELAXED);
    CORE_REF(c, 1);
    return c ? fx_catch_up(c) : 0;
}
static void core_present_feedback(void) {
    CORE_REF(c, 0);
    if (c && plat_mutex_trylock(&present_mu)) {
        cg_core_present_feedback(c);
        plat_mutex_unlock(&present_mu);
    }
}
enum { IMPORT_MEMCPY, IMPORT_TEXELS, IMPORT_CALL_KINDS };
typedef struct {
    uint64_t src, dst, size;
    CgRange src_owned, dst_owned;
    int hazards;
    int init_src, init_dst, lock_src, lock_dst;
} ImportCopySample;
typedef struct {
    uint64_t start, check_ns, wait_ns, caller, lock_ns;
    int kind, probe, waited;
    const ImportCopySample *copy;
} ImportCall;
typedef struct { uint64_t calls[4], ns[4]; } ImportCallTotals;
static PlatMutex import_stats_mu = PLAT_MUTEX_INIT;
static ImportCallTotals import_stats[IMPORT_CALL_KINDS];
// Sample memcpy so diagnostics do not serialize millions of otherwise independent copies.
#ifdef HOS_TEST_IMPORT_ACCESS
enum { IMPORT_MEMCPY_SAMPLE = 1 };
#else
enum { IMPORT_MEMCPY_SAMPLE = 64 };
#endif
enum { IMPORT_CALLERS = 32 };
typedef struct {
    uint64_t pc, locked, wait, worst;
    uint32_t thread;
    ImportCopySample copy;
} ImportCaller;
static ImportCaller import_callers[IMPORT_CALLERS];
static _Thread_local unsigned import_memcpy_sample;
static _Thread_local uint32_t import_memcpy_thread;
static uint64_t import_lock_window_count, import_lock_window_ns;
static uint64_t import_lock_frame, import_lock_frame_count, import_lock_frame_ns;


static void import_call_end(ImportCall *call) {
    if (!call->start) return;
    const uint64_t elapsed = plat_now_ns() - call->start;
    plat_mutex_lock(&import_stats_mu);
    ImportCallTotals *t = &import_stats[call->kind];
    ++t->calls[0], t->ns[0] += elapsed;
    if (call->probe & CG_IMPORT_MASK_HIT) ++t->calls[1], t->ns[1] += call->check_ns;
    if (call->probe & CG_IMPORT_OVERLAP) ++t->calls[2], t->ns[2] += call->check_ns;
    if (call->waited) ++t->calls[3], t->ns[3] += call->wait_ns;
    if (call->kind == IMPORT_MEMCPY && call->lock_ns) {
        ++import_lock_window_count;
        import_lock_window_ns += call->lock_ns;
        const uint64_t frame = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED);
        if (import_lock_frame != frame) {
            import_lock_frame = frame;
            import_lock_frame_count = import_lock_frame_ns = 0;
        }
        ++import_lock_frame_count;
        import_lock_frame_ns += call->lock_ns;
        if (!import_memcpy_thread) import_memcpy_thread = plat_thread_id();
        ImportCaller *slot = import_callers;
        for (unsigned i = 0; i < IMPORT_CALLERS; ++i) {
            ImportCaller *candidate = &import_callers[i];
            if (candidate->thread == import_memcpy_thread && candidate->pc == call->caller) {
                slot = candidate;
                break;
            }
            if (candidate->wait < slot->wait) slot = candidate;
        }
        if (slot->thread != import_memcpy_thread || slot->pc != call->caller)
            *slot = (ImportCaller){.pc = call->caller, .thread = import_memcpy_thread};
        ++slot->locked;
        slot->wait += call->lock_ns;
        if (call->copy && call->lock_ns > slot->worst) {
            slot->worst = call->lock_ns;
            slot->copy = *call->copy;
        }
    }
    plat_mutex_unlock(&import_stats_mu);
}

static void import_stats_present(uint64_t frame) {
    if (!import_stats_enabled || frame % 600) return;
    ImportCallTotals totals[IMPORT_CALL_KINDS];
    ImportCaller callers[IMPORT_CALLERS];
    plat_mutex_lock(&import_stats_mu);
    const uint64_t lock_count = import_lock_window_count, lock_ns = import_lock_window_ns;
    import_lock_window_count = import_lock_window_ns = 0;
    memcpy(totals, import_stats, sizeof totals);
    memcpy(callers, import_callers, sizeof callers);
    memset(import_stats, 0, sizeof import_stats);
    memset(import_callers, 0, sizeof import_callers);
    plat_mutex_unlock(&import_stats_mu);
    for (int i = 0; i < IMPORT_CALL_KINDS; ++i) {
        const ImportCallTotals *t = &totals[i];
        rt_log("core: import stats frame=%llu %s sample=%u calls=%llu ns=%llu mask-hits=%llu mask-check-ns=%llu "
               "overlaps=%llu overlap-check-ns=%llu waits=%llu wait-ns=%llu",
               (unsigned long long)frame, i == IMPORT_MEMCPY ? "memcpy" : "WriteTexels",
               i == IMPORT_MEMCPY ? IMPORT_MEMCPY_SAMPLE : 1, (unsigned long long)t->calls[0], (unsigned long long)t->ns[0],
               (unsigned long long)t->calls[1], (unsigned long long)t->ns[1],
               (unsigned long long)t->calls[2], (unsigned long long)t->ns[2],
               (unsigned long long)t->calls[3], (unsigned long long)t->ns[3]);
    }
    rt_log("core: memcpy submit-lock through frame=%llu sample=%u calls=%llu lock-ns=%llu",
           (unsigned long long)frame, IMPORT_MEMCPY_SAMPLE, (unsigned long long)lock_count, (unsigned long long)lock_ns);
    for (unsigned i = 0; i < 6; ++i) {
        ImportCaller *top = callers;
        for (unsigned j = 1; j < IMPORT_CALLERS; ++j)
            if (callers[j].wait > top->wait) top = &callers[j];
        if (!top->wait) break;
        rt_log("core: memcpy caller frame=%llu thread=%u guest-lr=%#llx locked-samples=%llu lock-ns=%llu",
               (unsigned long long)frame, top->thread, (unsigned long long)top->pc,
               (unsigned long long)top->locked, (unsigned long long)top->wait);
        if (top->worst)
            rt_log("core: memcpy locked sample lr=%#llx src=%#llx dst=%#llx bytes=%llu ns=%llu hazards=%d "
                   "src-owned=%#llx/+%llu dst-owned=%#llx/+%llu reasons=init(%d,%d) lock(%d,%d)",
                   (unsigned long long)top->pc, (unsigned long long)top->copy.src, (unsigned long long)top->copy.dst,
                   (unsigned long long)top->copy.size, (unsigned long long)top->worst, top->copy.hazards,
                   (unsigned long long)top->copy.src_owned.addr, (unsigned long long)top->copy.src_owned.size,
                   (unsigned long long)top->copy.dst_owned.addr, (unsigned long long)top->copy.dst_owned.size,
                   top->copy.init_src, top->copy.init_dst, top->copy.lock_src, top->copy.lock_dst);
        top->wait = 0;
    }

}

static void core_present(const tex_t *t, const int crop[4], uint64_t at_ns) {
    CgImage img;
    if (t) image_of(t, &img);
    CORE_REF(c, 1);
    if (!c) return;
    const int perf = (rt_trace & RT_TRACE_PERF) != 0;
    const int stats = import_stats_enabled &&
        import_measure_frame(__atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED));
    const int timed = perf || stats;
    const uint64_t start = timed ? plat_now_ns() : 0;
    CgCorePresentTiming timing = {.timings_only = !perf};
    plat_mutex_lock(&present_mu);
    HITCH("present_lock_owner", __func__, 0, 0);
    const uint64_t acquire = timed ? plat_now_ns() : 0;
    if (t) {
        const int profile = cg_core_async_profile_enabled();
        const uint64_t t0 = profile ? plat_now_ns() : 0;
        cg_core_present_acquire_timed(c, timed ? &timing : NULL);
        if (profile) cg_core_guest_timing(c, CG_SURFACE_ACQUIRE, plat_now_ns() - t0);
    }
    const uint64_t lock = timed ? plat_now_ns() : 0;
    submit_take(__func__);
    const uint64_t pending = timed ? plat_now_ns() : 0;
    pend_apply();
    const uint64_t present = timed ? plat_now_ns() : 0;
    const CgCorePresentRequest request = {at_ns, __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED) + 1};
    cg_core_present_requested(c, t ? &img : NULL, crop, &request, timed ? &timing : NULL);
    const uint64_t bookkeeping = timed ? plat_now_ns() : 0;
    CgCoreFrameStats total;   // (the run summary's skipped draws: the core's count, kept current)
    cg_core_stats(c, NULL, &total);
    __atomic_store_n(&gfx_counters.draws_skipped, total.draws_skipped, __ATOMIC_RELAXED);
    mem_watch_present();
    const uint64_t next_frame = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED) + 1;
    const int log_walk = !(next_frame % 120) && walk_profile_enabled();
    WalkCounts counts;
    if (log_walk) {
        counts = walk_counts;
        memset(&walk_counts, 0, sizeof walk_counts);
    }
    if (perf && next_frame % RESOLUTION_SAMPLE_PERIOD == 0) {
        rt_log("nvn: resolution frame %llu: output=%ux%u crop=(%d,%d %dx%d) NVN2 evaluates=%u dropped=%u",
               (unsigned long long)next_frame, t ? img.width : 0, t ? img.height : 0,
               crop ? crop[0] : 0, crop ? crop[1] : 0, crop ? crop[2] : 0, crop ? crop[3] : 0,
               resolution_evals, resolution_dropped);
        for (unsigned i = 0; i < resolution_count; i++)
            rt_log("nvn: resolution frame %llu: %s", (unsigned long long)next_frame, resolution_rows[i]);
        resolution_count = resolution_dropped = resolution_evals = 0;
    }
    uint64_t sampled_locks = 0, sampled_ns = 0;
    ImportSubmitTimes submit_times;
    if (stats) plat_mutex_lock(&import_stats_mu);
    uint64_t frame = __atomic_add_fetch(&gfx_counters.frames, 1, __ATOMIC_RELAXED);
    if (stats) {
        if (import_lock_frame == frame - 1) {
            sampled_locks = import_lock_frame_count;
            sampled_ns = import_lock_frame_ns;
        }
        plat_mutex_unlock(&import_stats_mu);
        submit_times = import_submit_times;
        import_submit_times = (ImportSubmitTimes){0};
    }
    const uint64_t ended = stats ? plat_now_ns() : 0;
    submit_release(__func__);
    if (stats) {
        rt_log("core: import host frame=%llu submit-lock=%.3f pend=%.3f walk=%.3f core=%.3f tail=%.3f ms "
               "present-mutex=%.3f acquire=%.3f prior-blit=%.3f acquire-image=%.3f present-lock=%.3f "
               "present-pend=%.3f present-core=%.3f drain=%.3f queue-present=%.3f present-tail=%.3f ms "
               "memcpy-lock-sample=%llu/%llu ns (1/%u)",
               (unsigned long long)frame, submit_times.lock / 1e6, submit_times.pending / 1e6,
               submit_times.walk / 1e6, submit_times.core / 1e6, submit_times.tail / 1e6,
               (acquire - start) / 1e6, (lock - acquire) / 1e6, timing.prior_blit_ns / 1e6,
               timing.acquire_image_ns / 1e6, (pending - lock) / 1e6, (present - pending) / 1e6,
               (bookkeeping - present) / 1e6, timing.submit_drain_ns / 1e6, timing.queue_present_ns / 1e6,
               (ended - bookkeeping) / 1e6, (unsigned long long)sampled_locks,
               (unsigned long long)sampled_ns, IMPORT_MEMCPY_SAMPLE);
    }
    import_stats_present(frame);
    if (import_stats_enabled && frame % 240 == 0)
        rt_log("core: eager observe frame=%llu fence polls=%llu waits=%llu",
               (unsigned long long)frame, (unsigned long long)__atomic_exchange_n(&observe_fence_polls, 0, __ATOMIC_RELAXED),
               (unsigned long long)__atomic_exchange_n(&observe_fence_waits, 0, __ATOMIC_RELAXED));
    if (nvn_sync_profile_enabled()) nvn_sync_profile_frame(frame);
    plat_mutex_unlock(&present_mu);
    if (perf && timing.present_id)
        rt_log("display: queue frame %llu swapchain %u id %llu target_ns %llu queue_ns %llu",
               (unsigned long long)frame, timing.swapchain_generation, (unsigned long long)timing.present_id,
               (unsigned long long)request.target_ns, (unsigned long long)timing.queue_ns);
    if (log_walk) {
        rt_log("core: NVN walk through frame %llu: %llu retries, %llu carry updates during walk, "
               "%llu records scanned after submit, %llu restored records scanned",
               (unsigned long long)frame, (unsigned long long)counts.retries, (unsigned long long)counts.tracked,
               (unsigned long long)counts.scanned, (unsigned long long)counts.restored);
        for (unsigned op = 0; op < CG_REC_OP_COUNT; op++)
            if (counts.records[op])
                rt_log("core: NVN walk through frame %llu: %s %llu records %llu bytes",
                       (unsigned long long)frame, cg_rec_op_name(op), (unsigned long long)counts.records[op],
                       (unsigned long long)counts.bytes[op]);
    }
    if (!(frame % 120)) {
        uint64_t discard_calls, discard_bytes;
        hos_mem_discard_stats(&discard_calls, &discard_bytes);
        if (discard_calls)
            rt_log("core: guest discard through frame %llu: %llu bytes in %llu calls",
                   (unsigned long long)frame, (unsigned long long)discard_bytes, (unsigned long long)discard_calls);
        if (perf && __atomic_load_n(&plat_mirror_write_bitmap, __ATOMIC_ACQUIRE)) {
            uint64_t ranges, untracked;
            PlatMirrorStats journal;
            plat_mirror_measure(&journal);
            submit_lock(__func__);
            cg_core_mirror_stats(c, &ranges, &untracked);
            submit_release(__func__);
            rt_log("core: MIRROR journal through frame %llu: %llu GPU-written pages, %llu stores, %llu uploaded ranges, "
                   "%llu sparse masks beyond the cache, %llu untracked pages, %llu process-wide barriers (%.3f ms), "
                   "%llu native lock acquisitions, %llu retirement waits, "
                   "%llu thread ranges merged, %llu folded stores, %llu exclusive log fallbacks, "
                   "%llu contended exclusive acquisitions (%.3f ms)",
                   (unsigned long long)frame, (unsigned long long)journal.pages, (unsigned long long)journal.stores,
                   (unsigned long long)ranges, (unsigned long long)journal.overflows,
                   (unsigned long long)untracked, (unsigned long long)journal.heavy_barriers, journal.heavy_barrier_ns / 1e6,
                   (unsigned long long)journal.native_locks, (unsigned long long)journal.retire_waits,
                   (unsigned long long)journal.thread_ranges, (unsigned long long)journal.thread_folded,
                   (unsigned long long)journal.thread_fallbacks, (unsigned long long)journal.exclusive_waits,
                   journal.exclusive_wait_ns / 1e6);
        }
        static int profile = -1;
        if (profile < 0) {
            const char *s = getenv("CG_CORE_SUBMIT_PROFILE");
            profile = s && !strcmp(s, "1");
        }
        if (profile) {
            static PlatMarkScanStats previous;
            const PlatMarkScanStats scan = plat_mark_scan_stats();
            rt_log("core: software mark scan through frame %llu: %llu word loads, %llu clean pages skipped",
                   (unsigned long long)frame, (unsigned long long)(scan.word_loads - previous.word_loads),
                   (unsigned long long)(scan.clean_pages - previous.clean_pages));
            previous = scan;
            kern_guest_cpu_profile(frame);
        }
    }
    if (perf) {
        const uint64_t times[NV_PERF_COLUMNS] = {acquire - start, lock - acquire, pending - lock, present - pending,
                                               bookkeeping - present, plat_now_ns() - bookkeeping};
        const uint64_t wsi[NV_PERF_COLUMNS] = {timing.prior_blit_ns, timing.acquire_image_ns, timing.queue_present_ns};
        nvn_perf_record(NV_PERF_PRESENT, times, 0, 0);
        nvn_perf_record(NV_PERF_WSI, wsi, 0, 0);
    }
}
static void core_finish(void) {
    CORE_REF(c, 1);
    if (!c) return;
    const uint64_t ticket = __atomic_load_n(&last_submit, __ATOMIC_ACQUIRE);
    if (!core_wait_ticket(c, ticket, UINT64_MAX, __func__) && !__atomic_load_n(&core_closing, __ATOMIC_ACQUIRE))
        cg_core_finish(c);
    fx_catch_up(c);
}
// The last slice and row end at the last block, except that the readback fallback zeros whole rows.
static int texel_cpu_span(const tex_t *t, const CgRegion *r, uint64_t row, uint64_t img, uintptr_t addr,
                          int padded, uint64_t *size) {
    int bw, bh;
    const int bpb = nvn_fmt_bpb(t->d.format, &bw, &bh);
    if (!bpb || r->w <= 0) return 0;
    const uint64_t cols = ((uint64_t)r->w + bw - 1) / bw;
    const uint64_t rows = ((uint64_t)(r->h > 0 ? r->h : 1) + bh - 1) / bh;
    const uint64_t slices = r->d > 0 ? r->d : 1;
    const uint64_t block_row = cols * bpb;
    const uint64_t tail = padded && row > block_row ? row : block_row;
    uint64_t last_slice, last_row, end;
    return !__builtin_mul_overflow(slices - 1, img, &last_slice) &&
           !__builtin_mul_overflow(rows - 1, row, &last_row) &&
           !__builtin_add_overflow(last_slice, last_row, &end) &&
           !__builtin_add_overflow(end, tail, size) && *size <= UINTPTR_MAX - addr;
}

static inline __attribute__((always_inline)) void
core_read_texels_impl(const tex_t *t, const view_t *v, const NVNcopyRegion *r, uint8_t *dst, uint64_t row,
                      uint64_t img, int check_import) {
    CgImage i;
    CgView vw;
    image_of(t, &i);
    view_of(v, v != NULL, &vw);
    CgRegion rg = {r->xoffset, r->yoffset, r->zoffset, r->width, r->height, r->depth};
    CORE_REF(c, 1);
    if (!c) return;
    const int ordered = check_import && cg_core_import_access_enabled(c);
    uint64_t size = 0;
    if (ordered && !texel_cpu_span(t, &rg, row, img, (uintptr_t)dst, 1, &size)) return;
    const uint64_t start = cg_core_async_profile_enabled() ? plat_now_ns() : 0;
    const char *site = "core_read_texels";
    submit_lock(site);
    HITCH("readback_begin", site, i.addr, i.size);
    int readable = !ordered || (cg_core_import_cpu_access(c, i.addr, i.size, 0) &&
                                cg_core_import_cpu_access(c, (uintptr_t)dst, size, 1));
    if (ordered && readable && size && cg_core_may_invalidate(c, (uintptr_t)dst, size))
        readable = cg_core_write_back(c, (uintptr_t)dst, size);
    int ok = readable && cg_core_read_image(c, &i, &vw, &rg, dst, row, img);
    HITCH("readback_end", site, i.addr, i.size);
    if (!ordered) submit_release(site);
    if (!ok && (!ordered || (readable && !cg_core_fence_failed(c, 0)))) {
        const uint8_t *base = cpu_addr(i.addr, i.size);   // never on the GPU: what its storage holds
        if (base && (!ordered || cg_core_import_cpu_access(c, (uintptr_t)base, i.size, 0))) {
            int wb_ok = 1;
            if (ordered && cg_core_may_invalidate(c, (uintptr_t)base, i.size))
                wb_ok = cg_core_write_back(c, (uintptr_t)base, i.size);
            if (!ordered || (wb_ok && !cg_core_fence_failed(c, 0)))
                ok = cg_image_read_texels(base, &i, &vw, &rg, dst, row, img);
        }
    }
#ifdef __PROSPERO__
    if (ok && (size || texel_cpu_span(t, &rg, row, img, (uintptr_t)dst, 1, &size)))
        hos_mark_guest_write((uintptr_t)dst, size);
#endif
    if (ordered) submit_release(site);
    if (start) cg_core_guest_timing(c, CG_GUEST_READBACK, plat_now_ns() - start);
}

static void core_read_texels(const tex_t *t, const view_t *v, const NVNcopyRegion *r, uint8_t *dst, uint64_t row,
                             uint64_t img) {
    core_read_texels_impl(t, v, r, dst, row, img, 0);
}

static void core_read_texels_import(const tex_t *t, const view_t *v, const NVNcopyRegion *r, uint8_t *dst,
                                    uint64_t row, uint64_t img) {
    core_read_texels_impl(t, v, r, dst, row, img, 1);
}

static void write_texel_bytes(uint8_t *base, const CgImage *i, const CgView *vw, const CgRegion *rg,
                              const uint8_t *src, uint64_t row, uint64_t img) {
    if (!cg_image_write_texels(base, i, vw, rg, src, row, img)) {
        rt_log("gfx: WriteTexels: format %#x region %dx%dx%d at %d,%d,%d not addressable", i->format, rg->w, rg->h,
               rg->d, rg->x, rg->y, rg->z);
        return;
    }
#ifdef __PROSPERO__
    CgRange written;
    if (cg_image_texel_storage_span(i, vw, rg, &written))
        hos_mark_guest_write((uintptr_t)base + written.addr, written.size);
#endif
}

static void queue_texels_written(uint64_t addr, uint64_t size) {
    PendOp o = {0};
    o.kind = PEND_TEXELS_WRITTEN;
    o.u.range.addr = addr, o.u.range.size = size;
    pend_push(&o);
}

typedef struct {
    CgCore *core;
    uint64_t epoch;
    int overlap;
} TexelImportCheck;

static int probe_texel_chunk(void *user, uint64_t dst, uint64_t src, uint64_t size) {
    TexelImportCheck *check = user;
    check->overlap = (cg_core_import_probe(check->core, check->epoch, src, size) |
                      cg_core_import_probe(check->core, check->epoch, dst, size)) & CG_IMPORT_OVERLAP;
    return !check->overlap;
}

static int wait_texel_chunk(void *user, uint64_t dst, uint64_t src, uint64_t size) {
    CgCore *c = user;
    return cg_core_import_cpu_access(c, src, size, 0) && cg_core_import_cpu_access(c, dst, size, 1);
}

// WriteTexels writes the texture's storage; the core picks up the dirty bytes at the next submit.
static inline __attribute__((always_inline)) int core_write_texels_impl(const tex_t *t, const view_t *v, const NVNcopyRegion *r, const uint8_t *src,
                                   uint64_t row, uint64_t img, CgCore *c, ImportCall *call) {
    CgImage i;
    CgView vw;
    image_of(t, &i);
    view_of(v, v != NULL, &vw);
    CgRegion rg = {r->xoffset, r->yoffset, r->zoffset, r->width, r->height, r->depth};
    uint64_t size = 0;
    if (c && !texel_cpu_span(t, &rg, row, img, (uintptr_t)src, 0, &size)) return 0;
    // Virtual destinations must resolve under the same ordering as mapping changes.
    const int virtual = c && nvn_gpu_only(i.addr);
    uint8_t *base = virtual ? NULL : cpu_addr(i.addr, i.size);
    CgRange storage = {0, i.size};
    if (c && !virtual && base) {
        if (!cg_image_texel_storage_span(&i, &vw, &rg, &storage)) {
            rt_log("gfx: WriteTexels: region outside image storage");
            return 0;
        }
        const uint64_t epoch = cg_core_import_begin(c);
        const uint64_t at = call->start ? plat_now_ns() : 0;
        const int probe = cg_core_import_probe(c, epoch, (uintptr_t)src, size) |
                          cg_core_import_probe(c, epoch, (uintptr_t)base + storage.addr, storage.size);
        TexelImportCheck check = {c, epoch, 0};
        if (probe & CG_IMPORT_OVERLAP)
            cg_image_visit_write_spans(base, &i, &vw, &rg, src, row, img, probe_texel_chunk, &check);
#ifdef __PROSPERO__
        if (cg_core_may_invalidate(c, (uintptr_t)base + storage.addr, storage.size) ||
            cg_core_may_invalidate(c, (uintptr_t)src, size))
            check.overlap = CG_IMPORT_OVERLAP;
#endif
        call->probe = (probe & CG_IMPORT_MASK_HIT) | check.overlap;
        if (at) call->check_ns = plat_now_ns() - at;
        if (!check.overlap) {
            write_texel_bytes(base, &i, &vw, &rg, src, row, img);
            queue_texels_written(i.addr + storage.addr, storage.size);
            cg_core_import_end(c, epoch);
            return 1;
        }
        cg_core_import_end(c, epoch);
    }
    const uint64_t wait = c && call->start ? plat_now_ns() : 0;
    if (c && (base || virtual)) submit_lock(__func__);
    if (virtual) base = cpu_addr(i.addr, i.size);
    int writable = 1;
#ifdef __PROSPERO__
    if (c && (base || virtual) && cg_core_may_invalidate(c, (uintptr_t)src, size))
        writable = cg_core_write_back(c, (uintptr_t)src, size);
    if (writable && virtual && !base && cg_core_import_cpu_access(c, (uintptr_t)src, size, 0) &&
        cg_core_write_virtual_image(c, &i, &vw, &rg, src, row, img)) {
        submit_release(__func__);
        return 1;
    }
#endif
    writable = writable && base && (!c ||
        cg_image_visit_write_spans(base, &i, &vw, &rg, src, row, img, wait_texel_chunk, c));
#ifdef __PROSPERO__
    if (writable && c) {
        writable = cg_image_texel_storage_span(&i, &vw, &rg, &storage);
        if (writable && cg_core_may_invalidate(c, (uintptr_t)base + storage.addr, storage.size))
            writable = cg_core_write_back(c, (uintptr_t)base + storage.addr, storage.size);
    }
#else
    if (writable && c && !cg_image_texel_storage_span(&i, &vw, &rg, &storage))
        storage = (CgRange){0, i.size};
#endif
    if (wait && (call->probe & CG_IMPORT_OVERLAP)) {
        call->waited = 1;
        call->wait_ns = plat_now_ns() - wait;
    }
    if (!base) {
        static int told;
        if (!__atomic_exchange_n(&told, 1, __ATOMIC_RELAXED))
            rt_log("gfx: WriteTexels into a texture the CPU cannot see (%#llx): not written", (unsigned long long)i.addr);
    } else if (writable) {
        write_texel_bytes(base, &i, &vw, &rg, src, row, img);
        if (c) cg_core_texels_written(c, i.addr + storage.addr, storage.size);
    }
    if (c && (base || virtual)) submit_release(__func__);
    return writable;
}

static void core_write_texels(const tex_t *t, const view_t *v, const NVNcopyRegion *r, const uint8_t *src,
                              uint64_t row, uint64_t img) {
    ImportCall call __attribute__((cleanup(import_call_end))) = {
        .start = import_stats_enabled ? plat_now_ns() : 0, .kind = IMPORT_TEXELS,
    };
    if (!core_write_texels_impl(t, v, r, src, row, img, NULL, NULL)) return;
    CORE_REF(active, 1);
    if (active) {
        CgImage i;
        image_of(t, &i);
        queue_texels_written(i.addr, i.size);
    }
}

static void core_write_texels_import(const tex_t *t, const view_t *v, const NVNcopyRegion *r, const uint8_t *src,
                                     uint64_t row, uint64_t img) {
    int access = __atomic_load_n(&import_access, __ATOMIC_ACQUIRE);
    if (access == IMPORT_PENDING) {
        CORE_REF(started, 1);
        access = __atomic_load_n(&import_access, __ATOMIC_ACQUIRE);
    }
    if (access != IMPORT_ENABLED) {
        core_write_texels(t, v, r, src, row, img);
        return;
    }
    ImportCall call __attribute__((cleanup(import_call_end))) = {
        .start = import_stats_enabled ? plat_now_ns() : 0, .kind = IMPORT_TEXELS,
    };
    int admitted __attribute__((cleanup(core_fast_leave))) = core_fast_enter();
    if (admitted) {
        core_write_texels_impl(t, v, r, src, row, img, __atomic_load_n(&core, __ATOMIC_ACQUIRE), &call);
    } else if (core_import_retired()) {
        core_write_texels_impl(t, v, r, src, row, img, NULL, &call);
    }
}

static int core_guest_copy_bytes(void *dst, const void *src, uint64_t size) {
    int access = __atomic_load_n(&import_access, __ATOMIC_ACQUIRE);
    if (access == IMPORT_PENDING) {
        CORE_REF(started, 1);
        access = __atomic_load_n(&import_access, __ATOMIC_ACQUIRE);
    }
    if (access == IMPORT_ENABLED) {
        int admitted __attribute__((cleanup(core_fast_leave))) = core_fast_enter();
        if (admitted) {
            CgCore *c = __atomic_load_n(&core, __ATOMIC_ACQUIRE);
            const uintptr_t from = (uintptr_t)src, to = (uintptr_t)dst;
            submit_lock(__func__);
            int ready = cg_core_import_cpu_access(c, from, size, 0) &&
                        cg_core_import_cpu_access(c, to, size, 1);
            if (ready && cg_core_may_invalidate(c, from, size))
                ready = cg_core_write_back(c, from, size);
            if (ready && cg_core_may_invalidate(c, to, size))
                ready = cg_core_write_back(c, to, size);
            if (ready) {
                nvn_copy_guest_storage(dst, src, size);
                cg_core_written(c, to, size);
            }
            submit_release(__func__);
            return ready;
        }
        if (!core_import_retired()) return 0;
    }
    nvn_copy_guest_storage(dst, src, size);
    nvn_guest_written((uintptr_t)dst, size);
    return 1;
}

static void core_guest_written(uint64_t addr, uint64_t size) {
    CORE_REF(c, 1);
    if (!c) return;
    PendOp o;
    memset(&o, 0, sizeof o);
    o.kind = PEND_WRITTEN, o.id = 0;
    o.u.range.addr = addr, o.u.range.size = size;
    pend_push(&o);
}
static void core_write_back_range(CgCore *c, uint64_t addr, uint64_t size, const char *site) {
    const uint64_t start = cg_core_async_profile_enabled() ? plat_now_ns() : 0;
    HITCH("readback_begin", site, addr, size);
    int away = kern_core_away();
    submit_lock(site);
    cg_core_write_back(c, addr, size);
    submit_release(site);
    kern_core_back(&away);
    HITCH("readback_end", site, addr, size);
    if (start) cg_core_guest_timing(c, CG_GUEST_READBACK, plat_now_ns() - start);
}

// Implicit reads, including guest memcpy, take the submit lock only for a possible stale image.
static void core_guest_read(uint64_t addr, uint64_t size) {
    CORE_REF(c, 0);
    if (c && cg_core_may_write_back(c, addr, size)) core_write_back_range(c, addr, size, __func__);
}

static int core_guest_memcpy(uint64_t dst, uint64_t src, uint64_t size, uint64_t caller,
                             void (*copy)(uint64_t dst, uint64_t src, uint64_t size)) {
    const int sample = import_stats_enabled &&
        (++import_memcpy_sample * 0x9e3779b9u) < UINT32_MAX / IMPORT_MEMCPY_SAMPLE;
    ImportCopySample detail;
    ImportCall call __attribute__((cleanup(import_call_end))) = {
        .start = sample ? plat_now_ns() : 0, .kind = IMPORT_MEMCPY, .caller = caller,
    };
    int access = __atomic_load_n(&import_access, __ATOMIC_ACQUIRE);
    if (access == IMPORT_PENDING) {
        plat_mutex_lock(&core_lock);
        access = import_access;
        // No pools can be published until startup takes core_lock.
        if (access == IMPORT_PENDING) copy(dst, src, size);
        plat_mutex_unlock(&core_lock);
        if (access == IMPORT_PENDING) return 1;
    }
    if (access != IMPORT_ENABLED) return 0;
    if (!size || size > UINTPTR_MAX - src || size > UINTPTR_MAX - dst) return 1;
    int away __attribute__((cleanup(kern_core_back))) = 0;
    int admitted __attribute__((cleanup(core_fast_leave))) = core_fast_enter();
    if (!admitted) {
        away = kern_core_away();
        if (core_import_retired()) copy(dst, src, size);
        return 1;
    }
    CgCore *c = __atomic_load_n(&core, __ATOMIC_ACQUIRE);
    {
        // Guest fences protect direct buffers. Only renderer-owned contents require this
        // HLE to join submit ordering. The epoch covers copies that race hazard publication.
        const uint64_t epoch = cg_core_import_begin(c);
        const int src_hazard = call.start ? cg_core_import_copy_hazard_detail(c, src, size)
                                          : cg_core_import_copy_hazard(c, src, size);
        if (src_hazard >= 0) {
            const uint64_t check = call.start ? plat_now_ns() : 0;
            if (check) {
                call.probe = cg_core_import_probe(c, epoch, src, size) | cg_core_import_probe(c, epoch, dst, size);
                call.check_ns = plat_now_ns() - check;
            }
            const int dst_hazard = call.start ? cg_core_import_copy_hazard_detail(c, dst, size)
                                              : (src_hazard ? 0 : cg_core_import_copy_hazard(c, dst, size));
            if (!src_hazard && !dst_hazard) {
                copy(dst, src, size);
                cg_core_import_end(c, epoch);
                return 1;
            }
            cg_core_import_end(c, epoch);
            const uint64_t wait = call.start ? plat_now_ns() : 0;
            if (wait) {
                detail = (ImportCopySample){
                    .src = src, .dst = dst, .size = size,
                    .init_src = src_hazard,
                    .init_dst = dst_hazard,
                };
                call.copy = &detail;
            }
            away = kern_core_away();
            const uint64_t lock_start = wait ? plat_now_ns() : 0;
            submit_lock(__func__);
            if (lock_start) call.lock_ns = plat_now_ns() - lock_start;
            const int lock_src = wait ? cg_core_import_copy_hazard_detail(c, src, size)
                                      : cg_core_import_copy_hazard(c, src, size);
            if (lock_src) {
                cg_core_import_copy_write_back(c, src, size, wait ? &detail.src_owned : NULL);
                if (wait) detail.hazards |= 1;
            }
            const int lock_dst = wait ? cg_core_import_copy_hazard_detail(c, dst, size)
                                      : cg_core_import_copy_hazard(c, dst, size);
            if (lock_dst) {
                cg_core_import_copy_write_back(c, dst, size, wait ? &detail.dst_owned : NULL);
                if (wait) detail.hazards |= 2;
            }
            if (wait) {
                detail.lock_src = lock_src;
                detail.lock_dst = lock_dst;
                call.waited = 1;
                call.wait_ns = plat_now_ns() - wait;
            }
            if (!cg_core_fence_failed(c, 0)) copy(dst, src, size);
            submit_release(__func__);
            return 1;
        }
        cg_core_import_end(c, epoch);
    }
    {
        const uint64_t epoch = cg_core_import_begin(c);
        const uint64_t check = call.start ? plat_now_ns() : 0;
        call.probe = cg_core_import_probe(c, epoch, src, size) | cg_core_import_probe(c, epoch, dst, size);
#ifdef __PROSPERO__
        if (cg_core_may_invalidate(c, dst, size)) call.probe |= CG_IMPORT_OVERLAP;
#endif
        if (check) call.check_ns = plat_now_ns() - check;
        if (!(call.probe & CG_IMPORT_OVERLAP) &&
            (size < 1024 || !cg_core_may_write_back(c, src, size))) {
            copy(dst, src, size);
            cg_core_import_end(c, epoch);
            return 1;
        }
        cg_core_import_end(c, epoch);
    }
    const uint64_t wait = call.start ? plat_now_ns() : 0;
    away = kern_core_away();
    const uint64_t lock_start = wait ? plat_now_ns() : 0;
    submit_lock(__func__);
    if (lock_start) call.lock_ns = plat_now_ns() - lock_start;
    int ready = cg_core_import_cpu_access(c, src, size, 0) && cg_core_import_cpu_access(c, dst, size, 1);
#ifdef __PROSPERO__
    if (ready && cg_core_may_invalidate(c, dst, size)) ready = cg_core_write_back(c, dst, size);
#endif
    if (ready && size >= 1024 && cg_core_may_write_back(c, src, size)) ready = cg_core_write_back(c, src, size);
    if (wait && (call.probe & CG_IMPORT_OVERLAP)) {
        call.waited = 1;
        call.wait_ns = plat_now_ns() - wait;
    }
    if (ready) copy(dst, src, size);
    submit_release(__func__);
    return 1;
}

// Explicit invalidation also covers buffer transfers an encoder has yet to publish.
static void core_guest_invalidate(uint64_t addr, uint64_t size) {
    int admitted __attribute__((cleanup(core_fast_leave))) = core_fast_enter();
    if (!admitted) return;
    HITCH("invalidate_begin", __func__, addr, size);
    CgCore *c = __atomic_load_n(&core, __ATOMIC_ACQUIRE);
    if (c && cg_core_may_invalidate(c, addr, size)) core_write_back_range(c, addr, size, __func__);
    HITCH("invalidate_end", __func__, addr, size);
}
static void core_cpu_synced(uint64_t fence) { (void)fence; }
static void core_nothing(void) {}
static int core_zero(void) { return 0; }
static void core_save(void) {
    CORE_REF(c, 0);
    if (!c) return;
    CgCoreFrameStats t;
    cg_core_stats(c, NULL, &t);
    uint64_t un = 0;
    for (int i = 0; i < OP_COUNT_; i++) un += unsupported[i];
    for (int i = 0; i < OP_COUNT_; i++)   // (which records, by op)
        if (unsupported[i]) rt_log("core: %llu records of op %d not supported yet", (unsigned long long)unsupported[i], i);
    if (work_skipped[0] || work_skipped[1] || work_cond[0] || work_cond[1])
        rt_log("core: NVN 2 enables: %llu dispatches and %llu copies left out; conditional %llu compute (%llu not known: "
               "run), %llu copy (%llu not known: run)", (unsigned long long)work_skipped[0], (unsigned long long)work_skipped[1],
               (unsigned long long)work_cond[0], (unsigned long long)work_cond_unknown[0], (unsigned long long)work_cond[1],
               (unsigned long long)work_cond_unknown[1]);
    FxStats fs = fx_stats();
    rt_log("core: %llu frames, %llu passes, %llu draws (%llu skipped), %llu uploads (%.1f MiB), %llu records not "
           "supported yet; side effects %s: %llu batches waited for, %llu effects, %llu applied by a waiter, %llu bytes left to a later batch", (unsigned long long)t.frames, (unsigned long long)t.passes, (unsigned long long)t.draws,
           (unsigned long long)t.draws_skipped, (unsigned long long)t.upload_pages, t.upload_bytes / 1048576.0,
           (unsigned long long)un, gpu_order ? "in GPU order" : "at submit", (unsigned long long)fs.batches,
           (unsigned long long)fs.effects, (unsigned long long)fx_waits_applied, (unsigned long long)fs.superseded);
    rt_log("core: ASTC: %llu levels transcoded (%llu as BC), %llu from the disk cache, %llu written to it, %.1f ms recording "
           "them; GPU %.1f ms over the run", (unsigned long long)t.astc_uploads,
           (unsigned long long)t.astc_bc_uploads, (unsigned long long)t.astc_cache_hits,
           (unsigned long long)t.astc_cache_misses, t.astc_upload_ns / 1e6, t.gpu_ns / 1e6);
    if (t.mesh_draws || t.mesh_skipped)
        rt_log("core: mesh draws: %llu made, %llu not made", (unsigned long long)t.mesh_draws, (unsigned long long)t.mesh_skipped);
    if (t.gs_draws || t.gs_skipped)
        rt_log("core: geometry emulated: %llu draws (%llu made before their pass), %llu input primitives, %llu draws not made",
               (unsigned long long)t.gs_draws, (unsigned long long)t.gs_batched, (unsigned long long)t.gs_primitives,
               (unsigned long long)t.gs_skipped);
}
#ifdef __PROSPERO__
#define CORE_EXIT_WAIT_NS UINT64_C(2000000000)

static uint64_t exit_wait_remaining(uint64_t deadline, const char *site) {
    const uint64_t now = plat_now_ns();
    if (now >= deadline) {
        rt_log("[RED] gfx: teardown timed out waiting for %s; retaining GPU state", site);
        plat_exit(EXIT_FAILURE);
    }
    return deadline - now;
}

static void exit_take_lock(PlatMutex *lock, uint64_t deadline, const char *site) {
    for (;;) {
        exit_wait_remaining(deadline, site);
        if (plat_mutex_trylock(lock)) return;
        plat_sleep_ms(1);
    }
}

// A timed condition wait still has to reacquire core_lock before returning.
static void exit_wait_core(uint64_t deadline, const char *site) {
    plat_mutex_unlock(&core_lock);
    exit_wait_remaining(deadline, site);
    plat_sleep_ms(1);
    exit_take_lock(&core_lock, deadline, site);
}
#endif

static void core_exit_release(void) {
#ifdef __PROSPERO__
    const uint64_t deadline = plat_now_ns() + CORE_EXIT_WAIT_NS;
    exit_take_lock(&core_lock, deadline, "core lock");
#else
    plat_mutex_lock(&core_lock);
#endif
    if (core_closing) {
        while (!core_closed) {
#ifdef __PROSPERO__
            exit_wait_core(deadline, "graphics teardown");
#else
            plat_cond_wait(&core_cond, &core_lock);
#endif
        }
        plat_mutex_unlock(&core_lock);
        return;
    }
    __atomic_store_n(&core_closing, 1, __ATOMIC_RELEASE);
    __atomic_fetch_or(&core_fast_refs, CORE_REF_CLOSING, __ATOMIC_ACQ_REL);
#ifndef __PROSPERO__
    plat_mirror_enable(0);
#endif
    // Drain admitted calls, including fence and memory users, before stopping completion.
    while (core_users || __atomic_load_n(&core_fast_refs, __ATOMIC_ACQUIRE) != CORE_REF_CLOSING) {
#ifdef __PROSPERO__
        exit_wait_core(deadline, "admitted graphics users");
#else
        plat_cond_wait(&core_cond, &core_lock);
#endif
    }
    CgCore *c = core;
    plat_mutex_unlock(&core_lock);

#ifdef __PROSPERO__
    exit_take_lock(&done_lock, deadline, "completion lock");
#else
    plat_mutex_lock(&done_lock);
#endif
    done_quit = 1;
    plat_cond_broadcast(&done_cond);
    plat_mutex_unlock(&done_lock);
    if (done_thr) {
#ifdef __PROSPERO__
        if (!plat_thread_join_ns(done_thr, exit_wait_remaining(deadline, "completion thread"))) {
            rt_log("[RED] gfx: teardown timed out waiting for completion thread; retaining GPU state");
            plat_exit(EXIT_FAILURE);
        }
#else
        plat_thread_join(done_thr);
#endif
    }
#ifdef __PROSPERO__
    // The try operation keeps the journal lock through disable, so no writer can take it between the check and update.
    for (;;) {
        exit_wait_remaining(deadline, "MIRROR disable");
        if (plat_mirror_try_disable()) break;
        plat_sleep_ms(1);
    }
#endif
    int retired = 1;
    if (c) {
        submit_lock(__func__);   // apply pending operations, including ownership of prepared pools
        retired = cg_core_finish_checked(c);
        fx_catch_up(c);
        fx_discard();
        __atomic_store_n(&core, NULL, __ATOMIC_RELEASE);
        memset(carry, 0, sizeof *carry);
        memset(raw_state, 0, sizeof raw_state);
        free(walk_transfers);
        walk_transfers = NULL;
        walk_transfer_count = walk_transfer_cap = 0;
        last_graphics_combo.core = NULL;
        nvn_hm_clear(&combos, NULL);
        cg_core_destroy(c);
        submit_release(__func__);
    }

#ifdef __PROSPERO__
    exit_take_lock(&core_lock, plat_now_ns() + CORE_EXIT_WAIT_NS, "core lock after graphics teardown");
#else
    plat_mutex_lock(&core_lock);
#endif
    core_retired = retired;
    core_closed = 1;
    plat_cond_broadcast(&core_cond);
    plat_mutex_unlock(&core_lock);
}
static int core_shader_tool(int tool) {
    (void)tool;
    rt_logf("the shader tools are gfx/shader's x_shader_tool now\n");
    return 1;
}
static void core_thumbs_enable(int n) { (void)n; }
static int core_thumbs_read(uint64_t frame, uint8_t *rgba) { (void)frame, (void)rgba; return 0; }
static const char *core_present_mode(void) { return device_none ? "none" : "fifo"; }
static void core_splash(int when) { (void)when; }
static GfxExecFrame exec;
static const GfxExecFrame *core_exec_frame(void) {
    CORE_REF(c, 0);
    if (!c) return &exec;
    CgCoreFrameStats t;
    cg_core_stats(c, NULL, &t);
    exec.passes = t.passes, exec.draws_seen = t.draws, exec.draws = t.draws - t.draws_skipped;
    exec.clears = t.clears_load + t.clears_in_pass, exec.copies = t.transfers, exec.dispatches = t.dispatches;
    exec.submits = t.submits, exec.gpu_ns = t.gpu_ns;
    return &exec;
}
static int core_device_text(char *buf, size_t n) {
    CORE_REF(c, 0);
    const char *name = c ? cg_core_device_name(c) : "";
    int k = snprintf(buf, n, "GPU: %s (CradleKit graphics core)\n", *name ? name : "none");
    return k > 0 && (size_t)k < n;
}

const GfxBackend gfx_core_backend = {
    .name = "core",
    .pool_init = core_pool_init,
    .pool_fini = core_pool_fini,
    .pool_map_virtual = core_pool_map_virtual,
    .texture_register = core_texture_register,
    .sampler_register = core_sampler_register,
    .texture_release = core_texture_release,
    .program_release = core_program_release,
    .submit = core_submit,
    .fence_wait = core_fence_wait,
#ifdef __PROSPERO__
    .sync_wait_pending = core_sync_wait_pending,
#endif
    .fence_done = core_fence_done,
    .fence_failed = core_fence_failed,
    .guest_timing = core_guest_timing,
    .present_feedback = core_present_feedback,
    .present = core_present,
    .finish = core_finish,
    .read_texels = core_read_texels,
    .write_texels = core_write_texels,
    .guest_copy_bytes = core_guest_copy_bytes,
    .guest_written = core_guest_written,
    .guest_read = core_guest_read,
    .guest_invalidate = core_guest_invalidate,
    .cpu_synced = core_cpu_synced,
    .window_start = core_nothing,
    .window_resize = core_nothing,
    .present_mode = core_present_mode,
    .window_hdr10 = core_zero,
    .splash = core_splash,
    .boot_async = core_nothing,
    .boot_prewarm = core_nothing,
    .save = core_save,
    .exit_wait = core_nothing,
    .exit_release = core_exit_release,
    .shader_tool = core_shader_tool,
    .thumbs_enable = core_thumbs_enable,
    .thumbs_read = core_thumbs_read,
    .exec_frame = core_exec_frame,
    .device_text = core_device_text,
    .dump_request = core_nothing,
    .cap_snapshot = core_cap_snapshot,
    .cap_pool_write = core_cap_pool_write,
    .cap_resource_write = core_cap_resource_write,
};

// The back end GPU=vulkan (and no GPU setting) chooses (gfx_null.c gfx_backend)
#if defined(_WIN32) && defined(__x86_64__)
static void core_native_sample_enable(void) {
    static GfxBackend sampled;
    sampled = *gfx_vulkan_backend_ptr;
    sampled.submit = core_submit_sampled;
    gfx_vulkan_backend_ptr = &sampled;
}
#endif

#if defined(__PROSPERO__) || defined(HOS_TEST_IMPORT_ACCESS) || defined(__APPLE__)
static void core_install_import(void) {
#if defined(__APPLE__) && !defined(HOS_TEST_IMPORT_ACCESS)
    const char *mem = cfg_get("CORE_MEM");
    if (!mem || strcmp(mem, "strict")) return;
#endif
    const char *stats = getenv("CG_VK_IMPORT_STATS");
    import_stats_enabled = stats && !strcmp(stats, "1");
    static GfxBackend ordered;
    ordered = gfx_core_backend;
    ordered.read_texels = core_read_texels_import;
    ordered.write_texels = core_write_texels_import;
    ordered.guest_memcpy = core_guest_memcpy;
    gfx_vulkan_backend_ptr = &ordered;
    nvn_install_import_memcpy();
    import_access = IMPORT_PENDING;
}
#endif

__attribute__((constructor)) static void core_install(void) {
    gfx_vulkan_backend_ptr = &gfx_core_backend;
#if defined(__PROSPERO__) || defined(HOS_TEST_IMPORT_ACCESS)
    core_install_import();
#elif defined(__APPLE__)
    gfx_vulkan_configure_import = core_install_import;
#endif
#if defined(_WIN32) && defined(__x86_64__)
    gfx_vulkan_native_sample_enable = core_native_sample_enable;
#endif
}

// The graphics core once it is made (NULL before the first frame, after the exit): for io/media, which decodes video on
// the core's device (services/ov_movie.c)
CgCore *gfx_core_current(void) {
    return __atomic_load_n(&core_closing, __ATOMIC_ACQUIRE) ? NULL : __atomic_load_n(&core, __ATOMIC_ACQUIRE);
}

// The replay's main thread on macOS (cap_hos.c): the window's events, for good
void gfx_window_main_thread(void) { cio_window_main_thread(); }
