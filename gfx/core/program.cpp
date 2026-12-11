// SPDX-License-Identifier: GPL-3.0-or-later
// Programs and their background build: each stage through gfx/shader, then the back end's object. Workers
// claim programs in registration order. A synchronous caller can claim a pending program itself.
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>

#include <algorithm>
#include <string>
#include <unordered_map>
#include <unordered_set>

#include "manifest.h"
#include "platform.h"
#include "program.h"
#include "shader/cg_shader_cache.h"

namespace cg {

struct Programs {
    std::vector<Program *> list;               // by id; [0] unused
    std::vector<const ProgramSummary *> sums;  // by id, for the pass builder
    std::vector<Program *> variants;   // private ids, outside the pass builder's summaries
    std::unordered_map<std::string, Program *> variants_by_key;
    std::vector<uint32_t> queue;
    size_t qhead = 0;
    const std::function<void(size_t)> *replay = nullptr;
    size_t next = 0, end = 0, active = 0;
    PlatMutex m;
    PlatCond cv, built;
    std::vector<PlatThread *> workers;
    volatile int quit = 0;
    ProgramsConfig cfg;
    int depth_zero;                                      // the current depth mode (programs added take it)
    std::unordered_map<std::string, uint32_t> by_hash;   // Program::hash -> id
    std::unordered_set<std::string> warmed;
    uint64_t ready = 0, failed = 0, registered = 0, deferred = 0, summary_revision = 0, restored = 0;
};

static void program_lock(Programs *ps, SubmitMetric caller = SM_LOCK_OTHER) {
    if (auto *profile = submit_profiler()) {
        profile->value[SM_PROGRAM_LOCKS]++;
        profile->value[caller]++;
    }
    plat_mutex_lock(&ps->m);
}

static void logf(Programs *ps, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
static void logf(Programs *ps, const char *fmt, ...) {
    char b[512];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(b, sizeof b, fmt, ap);
    va_end(ap);
    if (ps->cfg.log) ps->cfg.log(b);
    else fprintf(stderr, "%s\n", b);
}

static void fnv32(uint8_t out[32], const uint8_t *a, size_t n, uint64_t seed) {   // a 256-bit key from FNV lanes
    for (int lane = 0; lane < 4; lane++) {
        uint64_t h = 0xcbf29ce484222325ull ^ (seed + (uint64_t)lane * 0x9e3779b97f4a7c15ull);
        for (size_t i = 0; i < n; i++) h = (h ^ a[i]) * 0x100000001b3ull;
        memcpy(out + 8 * lane, &h, 8);
    }
}

static uint32_t u32_at(const std::vector<uint8_t> &v, size_t off) {
    uint32_t x = 0;
    if (off + 4 <= v.size()) memcpy(&x, v.data() + off, 4);
    return x;
}

// Ignore control padding supplied by older callers or manifests.
static CgShaderCode shader_code(const StageBin &bin) {
    uint32_t size = (uint32_t)bin.control.size();
    if (u32_at(bin.control, 4) == 0xc9) {
        if (size > 0x30) size = std::min(size, cg_shader_nvn2_control_size(bin.control.data()));
    } else {
        const uint32_t declared = u32_at(bin.control, 0x20);
        if (declared >= 0x760 && declared < CG_SHADER_NVN1_CONTROL_SIZE) size = std::min(size, declared);
    }
    return {bin.control.data(), bin.code.data(), (uint32_t)bin.code.size(), size};
}

static uint32_t shader_end(const StageBin &bin) {
    return u32_at(bin.control, u32_at(bin.control, 4) == 0xc9 ? 0x44 : 0x704);
}

// CGSTAGE1 used the raw payload hash for padded controls the shader API did not recognize.
void stage_record_key(const StageBin &bin, uint8_t hash[16]) {
    const CgShaderCode code = {bin.control.data(), bin.code.data(), (uint32_t)bin.code.size(),
                               (uint32_t)bin.control.size()};
    uint8_t key[CG_SHADER_KEY_SIZE];
    if (bin.control.empty() || shader_end(bin) != code.code_size || !cg_shader_key(&code, key)) {
        std::vector<uint8_t> bytes(bin.control);
        bytes.insert(bytes.end(), bin.code.begin(), bin.code.end());
        fnv32(key, bytes.data(), bytes.size(), 0x5354414745424e31ull);   // "STAGEBN1"
    }
    memcpy(hash, key, 16);
}

bool stage_record_matches(const StageBin &bin, const uint8_t hash[16]) {
    uint8_t actual[16];
    stage_record_key(bin, actual);
    if (!memcmp(actual, hash, 16)) return true;

    // Some legacy records used the translator key and stored a zero-padded control.
    const CgShaderCode code = shader_code(bin);
    if (code.control_size == bin.control.size() ||
        std::any_of(bin.control.begin() + code.control_size, bin.control.end(), [](uint8_t b) { return b != 0; }))
        return false;
    uint8_t key[CG_SHADER_KEY_SIZE];
    return shader_end(bin) == code.code_size && cg_shader_key(&code, key) && !memcmp(key, hash, 16);
}

// One translation of a stage's code (from src) into b; 0 with why set when it fails
static int translate(cg_shader::TranslationCache *cache, StageBin &b, const StageBin &src, const CgShaderStageInfo &info, char *why, size_t why_size, int s) {
    if (&b != &src) {
        b.answers = src.answers;
        b.present = 1, b.stage = src.stage, b.control = src.control, b.code = src.code;
        b.c1_off = src.c1_off, b.c1_size = src.c1_size;
    }
    const CgShaderCode code = shader_code(b);
    b.cache = cache;
    const auto count = (uint32_t)b.answers.size();
    CgShaderStatus st = cache ? cache->translate(&code, &info, b.answers.data(), count, &b.res)
                             : cg_shader_translate(&code, &info, b.answers.data(), count, &b.res);
    if (st != CG_SHADER_OK) {
        snprintf(why, why_size, "stage %d: %s: %s", s, cg_shader_status_name(st), cg_shader_reason(b.res));
        if (b.res) cg_shader_free(b.res);
        b.res = nullptr;
        return 0;
    }
    b.spirv = cg_shader_spirv(b.res, &b.words);
    b.refl = cg_shader_reflection(b.res);
    b.info = info;
    if (b.answers.empty()) memcpy(b.key, b.refl->key, CG_SHADER_KEY_SIZE);
    else cg_shader_variant_key(b.refl->key, &info, b.answers.data(), (uint32_t)b.answers.size(), b.key);
    return 1;
}

FragmentVariant fragment_variant(const StageBin &stage, const uint32_t formats[CG_MAX_COLOR],
                                 uint32_t blend_en, bool static_blend) {
    static_assert(CG_MAX_COLOR == 8);
    FragmentVariant v;
    for (int i = 0; i < CG_MAX_COLOR; i++) {
        v.types[i] = (uint8_t)format_color_type(formats[i]);
        v.key |= uint64_t(v.types[i] & 0xf) << (4 * i);
        if (stage.info.nan_guard_masked && formats[i] && !v.types[i] && (!static_blend || (blend_en >> i & 1)))
            v.guard |= 1u << i;
    }
    v.key |= uint64_t(v.guard) << 32;
    return v;
}

CgShaderResult *stage_typed(const StageBin &src, const uint8_t color_types[8], uint8_t guard_targets, char *why,
                            size_t why_size) {
    CgShaderStageInfo info = src.info;
    memcpy(info.color_types, color_types, sizeof info.color_types);
    if (info.nan_guard_masked) info.nan_guard_targets = guard_targets;
    const CgShaderCode code = shader_code(src);
    CgShaderResult *res = nullptr;
    const auto count = (uint32_t)src.answers.size();
    CgShaderStatus st = src.cache ? src.cache->translate(&code, &info, src.answers.data(), count, &res)
                                 : cg_shader_translate(&code, &info, src.answers.data(), count, &res);
    if (st == CG_SHADER_OK) return res;
    snprintf(why, why_size, "typed pixel stage: %s: %s", cg_shader_status_name(st), cg_shader_reason(res));
    if (res) cg_shader_free(res);
    return nullptr;
}

bool stage_typed_spirv(const StageBin &src, const FragmentVariant &variant, std::vector<uint32_t> &out,
                       char *why, size_t why_size, bool *rewritten) {
    const char *no_rw = getenv("CG_SHADER_NO_INT_REWRITE");
    const bool allow_rw = !(no_rw && atoi(no_rw));
    if (allow_rw && src.spirv && src.words && !variant.guard &&
        (src.info.nan_guard_masked || !cg_shader::shader_host_nan_guard())) {
        if (cg_shader::rewrite_int_outputs(src.spirv, src.words, variant.types, out)) {
            if (rewritten) *rewritten = true;
            return true;
        }
    }
    CgShaderResult *res = stage_typed(src, variant.types, variant.guard, why, why_size);
    if (!res) return false;
    size_t words = 0;
    const uint32_t *spirv = cg_shader_spirv(res, &words);
    if (!spirv || !words) {
        snprintf(why, why_size, "typed pixel stage returned no SPIR-V");
        cg_shader_free(res);
        return false;
    }
    out.assign(spirv, spirv + words);
    cg_shader_free(res);
    if (rewritten) *rewritten = false;
    return true;
}

// What the pass builder needs of a stage: the uniform banks it reads, and the textures it reads through the pools by
// where their handles come from: bank 2's slot words (NVN 1), or anywhere else (or-ed in)
static void summarise(StageSummary &ss, const CgShaderReflection *r) {
    ss.present = 1;
    ss.mem_write |= (r->features & CG_SHADER_F_GLOBAL_MEMORY) != 0;
    for (uint32_t i = 0; i < r->resource_count && !ss.mem_write; i++) {
        const CgShaderResource &x = r->resources[i];
        ss.mem_write = x.kind == CG_SHADER_RES_STORAGE && (x.flags & CG_SHADER_RES_WRITTEN);
    }
    ss.ubo_mask |= r->constant_buffers >> 3;
    if (r->stage == CG_SHADER_FRAGMENT)
        for (int i = 0; i < 8; i++) ss.colors |= (uint32_t)(r->color_components[i] & 0xf) << (4 * i);
    for (uint32_t i = 0; i < r->pooled_count; i++) {
        const CgShaderResource &x = r->pooled[i];
        if (x.kind == CG_SHADER_RES_TEXTURE && x.bank == 2 && x.offset >= 0x20 && (x.offset - 0x20) % 8 == 0 &&
            (x.offset - 0x20) / 8 < CG_MAX_TEX && !(x.flags & CG_SHADER_RES_SECONDARY))
            ss.tex_mask |= 1u << ((x.offset - 0x20) / 8);
        else {
            ss.tex_dynamic = 1;
            const int bank_ok = x.bank >= 3 && x.bank < 3 + CG_MAX_UBO &&
                                (!(x.flags & CG_SHADER_RES_SECONDARY) || (x.bank2 >= 3 && x.bank2 < 3 + CG_MAX_UBO));
            if (!bank_ok || (x.flags & CG_SHADER_RES_PER_DRAW) || (x.flags & CG_SHADER_RES_WRITTEN) || !x.count ||
                x.count > 64 || ((x.flags & CG_SHADER_RES_SECONDARY) && x.count > 1) || ss.nrefs == MAX_HANDLE_REFS) {
                ss.tex_unknown = 1;
                continue;
            }
            ss.refs[ss.nrefs++] = HandleRef{x.bank, x.bank2, x.shift, x.shift2, (uint8_t)!!(x.flags & CG_SHADER_RES_SECONDARY),
                                            (uint8_t)x.size_shift, (uint16_t)x.count, x.offset, x.offset2};
        }
    }
}

// Translates every stage, fills the summary and lets the back end build its object. With the geometry emulation a
// geometry stage is translated per input topology, as the compute program and as the draw stage, and the vertex
// stage before it as the one that stores its outputs (gfx/shader/README.md, "Geometry emulation"). A task stage is
// translated with its mesh stage's control section, a mesh stage with its task stage's and the program header of the
// header-only stage bound with it, and the pixel stage after a mesh stage with the generics it writes per primitive
// (so the mesh stage goes first)
static void build_one(Programs *ps, Program *p) {
    uint8_t keys[CG_STAGES * CG_SHADER_KEY_SIZE];
    memset(keys, 0, sizeof keys);
    // The pre-rasterisation stages in pipeline order: only the last writes a point size (gfx/shader/README.md, "Drivers'
    // known defects": on MoltenVK a vertex stage writing one before a control stage that reads none breaks its inputs).
    // A mesh stage is the last of its own pipeline: none of these
    static const int raster_rank[CG_STAGES] = {0, -1, 3, 1, 2, -1, -1, -1};   // VS, FS, GS, TCS, TES, CS, TASK, MESH
    static const int order[CG_STAGES] = {CG_STAGE_TASK, CG_STAGE_MESH, CG_STAGE_VS, CG_STAGE_FS, CG_STAGE_GS,
                                         CG_STAGE_TCS,  CG_STAGE_TES,  CG_STAGE_CS};
    int last_rank = -1;
    for (int s = 0; s < CG_STAGES; s++)
        if (p->st[s].present && raster_rank[s] > last_rank) last_rank = raster_rank[s];
    p->emulated = (uint8_t)(ps->cfg.emulate_geometry && p->st[CG_STAGE_GS].present);
    p->sum.emulated = p->emulated;
    const StageBin &task = p->st[CG_STAGE_TASK], &mesh = p->st[CG_STAGE_MESH], &prim = p->st[CG_STAGE_MESH_PRIMITIVES];
    for (int s : order) {
        StageBin &b = p->st[s];
        if (!b.present) continue;
        CgShaderStageInfo info;
        memset(&info, 0, sizeof info);
        info.depth_minus_one_to_one = (uint8_t)!p->depth_zero;
        if (raster_rank[s] >= 0 && raster_rank[s] < last_rank) info.point_size = -1.0f;   // a later stage rasterises
        if (s == CG_STAGE_TASK) info.mesh_control = mesh.control.size() >= 0xc0 ? mesh.control.data() : nullptr;
        if (s == CG_STAGE_MESH) {
            info.task_control = task.control.size() >= 0xc0 ? task.control.data() : nullptr;
            info.primitive_header = prim.present && prim.code.size() >= CG_SHADER_HEADER_SIZE ? prim.code.data() : nullptr;
        }
        if (s == CG_STAGE_FS && ps->cfg.fs_guard_by_blend) info.nan_guard_masked = 1;   // (no target: the variants)
        if (s == CG_STAGE_FS && mesh.present && mesh.refl) {   // (after a mesh stage: its per-primitive generics)
            info.per_primitive_generics = mesh.refl->mesh_primitive_generics;
            if (mesh.refl->mesh_topology == 0) info.point_coord_generics = ~mesh.refl->outputs;   // points: the sprite's
        }
        if (s == CG_STAGE_GS) {   // per input topology (the draw's primitive names it): native or emulated
            int any = 0;
            char why[sizeof p->why] = "";
            for (int t = 0; t <= CG_SHADER_TRIANGLES_ADJACENCY; t++) {
                info.input_topology = (uint8_t)t;
                if (p->emulated) {
                    info.geometry_emulation = 1;
                    if (!translate(ps->cfg.cache, p->gs_cs[t], b, info, why, sizeof why, s)) continue;
                    info.geometry_emulation = 2;
                }
                if (!translate(ps->cfg.cache, p->gs_ds[t], b, info, why, sizeof why, s)) {
                    if (p->gs_cs[t].res) cg_shader_free(p->gs_cs[t].res), p->gs_cs[t].res = nullptr, p->gs_cs[t].refl = nullptr;
                    continue;
                }
                if (!any) memcpy(keys + s * CG_SHADER_KEY_SIZE, p->gs_ds[t].key, CG_SHADER_KEY_SIZE);
                any = 1;
                summarise(p->sum.st[s], p->gs_ds[t].refl);
                if (p->emulated) summarise(p->sum.st[s], p->gs_cs[t].refl);
            }
            if (!any) {
                snprintf(p->why, sizeof p->why, "geometry stage: %s", why);
                __atomic_store_n(&p->state, PROG_FAILED, __ATOMIC_RELEASE);
                return;
            }
            continue;
        }
        if (p->emulated && s == CG_STAGE_VS) info.geometry_emulation = 1;   // stores its outputs for the compute program
        if (!translate(ps->cfg.cache, b, b, info, p->why, sizeof p->why, s)) {
            __atomic_store_n(&p->state, PROG_FAILED, __ATOMIC_RELEASE);
            return;
        }
        memcpy(keys + s * CG_SHADER_KEY_SIZE, b.key, CG_SHADER_KEY_SIZE);
        summarise(p->sum.st[s], b.refl);
        if (s == CG_STAGE_VS) p->sum.st[s].inputs = b.refl->inputs;
        // The stand-in's vertex stage: the same translation pulling its attributes (only a stage that reads some, and
        // not before a native geometry stage: the stand-in set has none). A refusal leaves the program without one.
        if (s == CG_STAGE_VS && ps->cfg.standins && b.refl->inputs && (!p->st[CG_STAGE_GS].present || p->emulated)) {
            info.vertex_pulling = 1;
            if (!translate(ps->cfg.cache, p->vs_pull, b, info, p->standin_why, sizeof p->standin_why, s)) p->vs_pull.refl = nullptr;
            info.vertex_pulling = 0;
        }
    }
    const auto collect = [&](int stage, const StageBin &bin) {
        if (!bin.refl) return;
        for (uint32_t i = 0; i < bin.refl->question_count; ++i) {
            const auto &q = bin.refl->questions[i];
            if (q.question != CG_SHADER_Q_TEXEL_TYPE) continue;
            const auto same = [&](const TexelSlot &slot) {
                return slot.stage == (uint32_t)stage && slot.bank == q.bank && slot.offset == q.offset;
            };
            if (std::none_of(p->texel_slots.begin(), p->texel_slots.end(), same))
                p->texel_slots.push_back({(uint32_t)stage, q.bank, q.offset});
        }
    };
    for (int s : order) collect(s, p->st[s]);
    collect(CG_STAGE_VS, p->vs_pull);
    for (int t = 0; t < 5; ++t) {
        collect(CG_STAGE_GS, p->gs_cs[t]);
        collect(CG_STAGE_GS, p->gs_ds[t]);
    }
    // "PIPECGK1": shaders only (the first six stages' keys alone for a program without task or mesh stages: as before)
    const size_t nkeys = task.present || mesh.present ? sizeof keys : 6 * CG_SHADER_KEY_SIZE;
    fnv32(p->pair_key, keys, nkeys, 0x5049504543474b31ull);
    if (ps->cfg.build && !ps->cfg.build(ps->cfg.be_self, p)) {
        if (!p->why[0]) snprintf(p->why, sizeof p->why, "the back end could not build it");
        __atomic_store_n(&p->state, PROG_FAILED, __ATOMIC_RELEASE);
        return;
    }
    finalize_program_summary(p->sum);
    __atomic_store_n(&p->sum.ready, 1, __ATOMIC_RELEASE);
    __atomic_store_n(&p->state, PROG_READY, __ATOMIC_RELEASE);
}

// Called with the program lock, after a private build publishes its result or is adopted.
static void count_prebuild(Programs *ps, Program *p) {
    if (!p->guest_registered || p->counted) return;
    const int state = __atomic_load_n(&p->state, __ATOMIC_ACQUIRE);
    if (state == PROG_READY || state == PROG_FAILED) {
        p->counted = true;
        __atomic_fetch_add(state == PROG_READY ? &ps->ready : &ps->failed, 1, __ATOMIC_RELAXED);
    }
}

static void finish_one(Programs *ps, Program *p) {
    if (!(p->id & 0x80000000u)) {
        if (ps->cfg.manifest) manifest_program(ps->cfg.manifest, p, p->manifest_ms);
        if (ps->cfg.residency_dir && !p->archived)
            p->archived = manifest_store_stages(ps->cfg.residency_dir, p, ps->cfg.log);
    }   // (what was asked for, whether it builds or not)
    build_one(ps, p);
    if (!p->preload && p->restore &&
        __atomic_load_n(&p->state, __ATOMIC_ACQUIRE) == PROG_READY)
        __atomic_fetch_add(&ps->restored, 1, __ATOMIC_RELAXED);
    if (__atomic_load_n(&p->state, __ATOMIC_ACQUIRE) == PROG_FAILED) {
        __atomic_store_n(&p->sum.failed, 1, __ATOMIC_RELEASE);
        if (!(p->id & 0x80000000u)) __atomic_fetch_add(&ps->failed, 1, __ATOMIC_RELAXED);
        logf(ps, "core: program %u failed: %s", p->id, p->why);
    } else {
        if (!(p->id & 0x80000000u)) __atomic_fetch_add(&ps->ready, 1, __ATOMIC_RELAXED);
        if (p->st[CG_STAGE_GS].present) {   // (few programs have one: each said)
            char tops[8] = "";
            for (int t = 0, n = 0; t < 5; t++)
                if (p->gs_ds[t].refl) tops[n++] = "plLtT"[t];   // points, lines (L: adjacency), triangles (T)
            logf(ps, "core: program %u: a geometry stage, %s, input topologies %s", p->id,
                 p->emulated ? "through the emulation" : "native", tops);
        }
        if (const CgShaderReflection *m = p->st[CG_STAGE_MESH].refl)   // (few programs have one: each said)
            logf(ps, "core: program %u: a mesh stage%s, %u threads, at most %u vertices and %u primitives (topology %u)%s",
                 p->id, p->st[CG_STAGE_TASK].present ? " with a task stage" : "", m->workgroup[0], m->mesh_max_vertices,
                 m->mesh_max_primitives, m->mesh_topology,
                 p->st[CG_STAGE_MESH_PRIMITIVES].present ? ", per-primitive outputs" : "");
    }

    program_lock(ps);
    plat_cond_broadcast(&ps->built);
    plat_mutex_unlock(&ps->m);
}

static void worker(void *arg) {
    Programs *ps = (Programs *)arg;
    for (;;) {
        program_lock(ps);
        while (!ps->quit && ps->qhead == ps->queue.size() && ps->next == ps->end)
            plat_cond_wait(&ps->cv, &ps->m);
        if (ps->quit) {
            plat_mutex_unlock(&ps->m);
            return;
        }
        if (ps->qhead == ps->queue.size()) {
            const size_t index = ps->next++;
            const auto *replay = ps->replay;
            ++ps->active;
            plat_mutex_unlock(&ps->m);
            (*replay)(index);
            program_lock(ps);
            if (!--ps->active && ps->next == ps->end) plat_cond_broadcast(&ps->built);
            plat_mutex_unlock(&ps->m);
            continue;
        }
        const uint32_t id = ps->queue[ps->qhead++];
        Program *p = id & 0x80000000u ? ps->variants[id & 0x7fffffffu] : ps->list[id];
        if (ps->qhead == ps->queue.size()) ps->queue.clear(), ps->qhead = 0;
        // Claim under the same lock as programs_ready. A sync caller may have taken this id already.
        const bool mine = p && __atomic_load_n(&p->state, __ATOMIC_ACQUIRE) == PROG_PENDING;
        if (mine) __atomic_store_n(&p->state, -1, __ATOMIC_RELAXED);
        plat_mutex_unlock(&ps->m);
        if (mine) finish_one(ps, p);
    }
}

Programs *programs_new(const ProgramsConfig &cfg) {
    Programs *ps = new Programs;
    plat_mutex_init(&ps->m);
    plat_cond_init(&ps->cv);
    plat_cond_init(&ps->built);
    ps->cfg = cfg, ps->depth_zero = cfg.depth_zero;
    if (cfg.residency_dir) plat_file_mkdir_p((std::string(cfg.residency_dir) + "/stages").c_str());
    ps->list.push_back(nullptr);
    ps->sums.push_back(nullptr);
    const unsigned count = std::clamp(cfg.workers, 1u, 8u);
    ps->workers.reserve(count);
    for (unsigned i = 0; i < count; ++i) {
        auto *thread = plat_thread_new(worker, ps, "cg-build");
        if (!thread) break;
        ps->workers.push_back(thread);
    }
    if (count > 1 || ps->workers.empty())
        logf(ps, "core: %u background shader program workers", (unsigned)ps->workers.size());
    return ps;
}

unsigned programs_worker_count(const Programs *ps) { return (unsigned)ps->workers.size(); }

void programs_replay(Programs *ps, size_t count, const std::function<void(size_t)> &build) {
    if (ps->workers.size() < 2) {
        for (size_t i = 0; i < count; ++i) build(i);
        return;
    }
    program_lock(ps);
    ps->replay = &build;
    ps->next = 0;
    ps->end = count;
    plat_cond_broadcast(&ps->cv);
    while (ps->next != ps->end || ps->active) plat_cond_wait(&ps->built, &ps->m);
    ps->replay = nullptr;
    plat_mutex_unlock(&ps->m);
}

void programs_stop(Programs *ps) {
    program_lock(ps);
    ps->quit = 1;
    plat_cond_broadcast(&ps->cv);
    plat_mutex_unlock(&ps->m);
    for (auto *thread : ps->workers) plat_thread_join(thread);
    ps->workers.clear();
}

static void free_program(Programs *ps, Program *p) {
    if (!p) return;
    if (p->be && ps->cfg.release) ps->cfg.release(ps->cfg.be_self, p);
    for (auto &b : p->st) cg_shader_free(b.res);
    for (auto &b : p->gs_cs) cg_shader_free(b.res);
    for (auto &b : p->gs_ds) cg_shader_free(b.res);
    cg_shader_free(p->vs_pull.res);
    delete p;
}

void programs_free(Programs *ps) {
    programs_stop(ps);
    for (Program *p : ps->list) free_program(ps, p);
    for (Program *p : ps->variants) free_program(ps, p);
    delete ps;
}

static Program *make_program(Programs *ps, const CgStageCode *stages, int n, int depth_zero) {
    Program *p = new Program;
    memset(&p->sum, 0, sizeof p->sum);
    memset(p->pair_key, 0, sizeof p->pair_key);
    memset(p->hash, 0, sizeof p->hash), memset(p->stage_hash, 0, sizeof p->stage_hash);
    p->depth_zero = depth_zero >= 0 ? depth_zero : __atomic_load_n(&ps->depth_zero, __ATOMIC_RELAXED);
    for (int i = 0; i < n; i++) {
        const CgStageCode &s = stages[i];
        if (s.stage >= CG_PROG_SLOTS || !s.control || !s.code) continue;
        StageBin &b = p->st[s.stage];
        b.present = 1, b.stage = s.stage;
        uint32_t cs = s.control_size ? s.control_size : CG_SHADER_NVN1_CONTROL_SIZE;
        b.control.assign(s.control, s.control + cs);
        b.code.assign(s.code, s.code + s.code_size);
        const CgShaderCode input = shader_code(b);
        b.control.resize(input.control_size);
        const uint32_t end = shader_end(b);
        if (end && end < b.code.size()) b.code.resize(end);
        b.c1_off = u32_at(b.control, u32_at(b.control, 4) == 0xc9 ? 0x40 : 0x700);
        b.c1_size = end > b.c1_off && end <= b.code.size() ? end - b.c1_off : 0;
    }
    // Its identity: each stage's key (SHA-256 of what the translation reads; the bytes themselves when the control
    // section is not NVN's), then the stages and the depth mode. The first six stages' keys and the depth mode as they
    // always were; the task and mesh stages and the mesh stage's header-only stage after them, only when there are any
    // (a program without them keeps its hash, and the manifests and caches that name it)
    uint8_t ids[6 * 16 + 4 + (CG_PROG_SLOTS - 6) * 16];
    memset(ids, 0, sizeof ids);
    int ext = 0;
    for (int s = 0; s < CG_PROG_SLOTS; s++) {
        StageBin &b = p->st[s];
        if (!b.present) continue;
        stage_record_key(b, p->stage_hash[s]);
        memcpy(ids + (s < 6 ? 16 * s : 6 * 16 + 4 + 16 * (s - 6)), p->stage_hash[s], 16);
        ext |= s >= 6;
    }
    ids[6 * 16] = (uint8_t)p->depth_zero;
    uint8_t h[32];
    fnv32(h, ids, ext ? sizeof ids : 6 * 16 + 4, 0x50524f4743474b31ull);   // "PROGCGK1"
    memcpy(p->hash, h, 16);
    return p;
}

bool manifest_record_program(Manifest *m, const CgStageCode *stages, int n, int depth_zero) {
    if (!m || !stages || n <= 0) return false;
    Program *p = make_program(nullptr, stages, n, depth_zero ? 1 : 0);
    bool any = false;
    for (int s = 0; s < CG_PROG_SLOTS; ++s) any |= p->st[s].present != 0;
    const bool ok = any && manifest_program(m, p, UINT64_MAX);
    delete p;
    return ok;
}

Program *programs_prebuild(Programs *ps, const CgStageCode *stages, int n, int depth_zero, uint64_t first_ms,
                           bool speculative, bool *already_warmed) {
    if (!speculative) {
        Program *p = programs_get(ps, programs_add(ps, stages, n, depth_zero, &first_ms));
        programs_ready(ps, p, 1);
        return p;
    }

    Program *p = make_program(ps, stages, n, depth_zero);
    const std::string key(reinterpret_cast<const char *>(p->hash), 16);
    program_lock(ps);
    if (auto found = ps->by_hash.find(key); found != ps->by_hash.end()) {
        Program *live = ps->list[found->second];
        plat_mutex_unlock(&ps->m);
        delete p;
        programs_ready(ps, live, 1);
        return live;
    }
    if (already_warmed && ps->warmed.count(key)) {
        *already_warmed = true;
        plat_mutex_unlock(&ps->m);
        delete p;
        return nullptr;
    }
    p->id = uint32_t(ps->list.size());
    p->temporary = true;
    p->state = -1;   // the prebuild thread owns creation; a racing draw waits for this same object
    ps->list.push_back(p);
    ps->sums.push_back(nullptr);
    ps->by_hash.emplace(key, p->id);
    plat_mutex_unlock(&ps->m);

    if (ps->cfg.manifest) manifest_program(ps->cfg.manifest, p, first_ms);
    if (ps->cfg.residency_dir)
        p->archived = manifest_store_stages(ps->cfg.residency_dir, p, ps->cfg.log);
    build_one(ps, p);
    if (__atomic_load_n(&p->state, __ATOMIC_ACQUIRE) == PROG_FAILED)
        __atomic_store_n(&p->sum.failed, 1, __ATOMIC_RELEASE);
    program_lock(ps);
    count_prebuild(ps, p);
    plat_cond_broadcast(&ps->built);
    plat_mutex_unlock(&ps->m);
    return p;
}

void programs_end_prebuild(Programs *ps, Program *p) {
    if (!p || !p->temporary) return;
    program_lock(ps);
    // A registered ID is already visible to the pass builder and can be used at any time.
    const bool release = !p->guest_registered;
    if (release) {
        const std::string key(reinterpret_cast<const char *>(p->hash), 16);
        if (p->state == PROG_READY) ps->warmed.insert(key);
        ps->by_hash.erase(key);
        ps->list[p->id] = nullptr;   // no summary was exposed for this slot
    }
    plat_mutex_unlock(&ps->m);
    if (release) free_program(ps, p);
}

uint64_t programs_restored(Programs *ps) { return __atomic_load_n(&ps->restored, __ATOMIC_RELAXED); }

uint32_t programs_add(Programs *ps, const CgStageCode *stages, int n, int depth_zero, const uint64_t *replay_ms) {
    Program *p = make_program(ps, stages, n, depth_zero);
    const std::string hk((const char *)p->hash, 16);
    program_lock(ps);
    auto same = ps->by_hash.find(hk);
    if (same != ps->by_hash.end()) {   // (the same stages again: one program, translated once)
        uint32_t id = same->second;
        Program *existing = ps->list[id];
        bool observe = ps->cfg.manifest && (replay_ms || !existing->guest_registered);
        if (!replay_ms && !existing->guest_registered) {
            existing->guest_registered = true;
            if (existing->temporary) {
                ps->registered++;
                ps->sums[id] = &existing->sum;
                ps->summary_revision++;
                count_prebuild(ps, existing);
            }
        }
        plat_mutex_unlock(&ps->m);
        if (observe) {
            uint64_t ms = replay_ms ? *replay_ms : manifest_elapsed_ms(ps->cfg.manifest);
            manifest_program(ps->cfg.manifest, p, ms);
        }
        delete p;
        return id;
    }
    p->guest_registered = !replay_ms;
    p->preload = replay_ms != nullptr;
    if (ps->cfg.manifest) p->manifest_ms = replay_ms ? *replay_ms : manifest_elapsed_ms(ps->cfg.manifest);
    p->id = (uint32_t)ps->list.size();
    p->restore = ps->warmed.count(hk) != 0;
    ps->registered++;
    ps->by_hash[hk] = p->id;
    ps->list.push_back(p);
    ps->sums.push_back(&p->sum);
    const bool inline_build = !replay_ms && !ps->quit && ps->workers.empty();
    if (inline_build) p->state = -1;
    else if (!replay_ms) {
        if (p->restore && !p->st[CG_STAGE_CS].present) {
            p->state = PROG_DEFERRED;
            ps->deferred++;
        } else {
            ps->queue.push_back(p->id);
            plat_cond_signal(&ps->cv);
        }
    }
    plat_mutex_unlock(&ps->m);
    if (inline_build) finish_one(ps, p);
    return p->id;
}

// GPU objects and pipeline keys use the private program id. The manifest keeps the guest identity.
Program *programs_texel_variant(Programs *ps, Program *base, const std::string &classes) {
    std::string key(reinterpret_cast<const char *>(&base->id), sizeof(base->id));
    key += classes;
    program_lock(ps);
    auto found = ps->variants_by_key.find(key);
    if (found != ps->variants_by_key.end()) {
        Program *p = found->second;
        plat_mutex_unlock(&ps->m);
        return __atomic_load_n(&p->state, __ATOMIC_ACQUIRE) == PROG_READY ? p : base;
    }
    Program *p = new Program{};
    p->id = 0x80000000u | (uint32_t)ps->variants.size();
    ps->variants.push_back(p);
    ps->variants_by_key.emplace(key, p);
    plat_mutex_unlock(&ps->m);
    p->depth_zero = base->depth_zero;
    p->archived = base->archived;
    memcpy(p->hash, base->hash, sizeof p->hash);
    memcpy(p->stage_hash, base->stage_hash, sizeof p->stage_hash);
    for (int s = 0; s < CG_PROG_SLOTS; ++s) {
        const auto &src = base->st[s];
        auto &bin = p->st[s];
        bin.present = src.present;
        bin.stage = src.stage;
        bin.control = src.control;
        bin.code = src.code;
        bin.c1_off = src.c1_off;
        bin.c1_size = src.c1_size;
    }
    for (size_t i = 0; i < classes.size(); ++i) {
        const auto &q = base->texel_slots[i];
        if (classes[i]) p->st[q.stage].answers.push_back({CG_SHADER_Q_TEXEL_TYPE, (uint8_t)q.bank, 0,
                                                          q.offset, (uint32_t)classes[i] - 1});
    }
    build_one(ps, p);

    return p->state == PROG_READY ? p : base;
}

void programs_release(Programs *ps, uint32_t id) {
    (void)ps, (void)id;   // kept until the core goes: a recording in flight may still name it
}

void programs_summaries(Programs *ps, std::vector<const ProgramSummary *> &out, uint64_t &revision) {
    program_lock(ps, SM_LOCK_SUMMARIES);
    // A guest registration can publish a summary in a previously invisible prebuild slot.
    if (revision != ps->summary_revision) {
        out = ps->sums;
        revision = ps->summary_revision;
    } else {
        out.insert(out.end(), ps->sums.begin() + out.size(), ps->sums.end());
    }
    plat_mutex_unlock(&ps->m);
}

Program *programs_get(Programs *ps, uint32_t id, SubmitMetric caller, bool *retained) {
    program_lock(ps, caller);
    const uint32_t index = id & 0x7fffffffu;
    const auto &list = id & 0x80000000u ? ps->variants : ps->list;
    Program *p = index < list.size() ? list[index] : nullptr;
    if (retained) *retained = p && id == index && ps->sums[index];
    plat_mutex_unlock(&ps->m);
    return p;
}

int programs_ready(Programs *ps, Program *p, int sync) {
    if (!p) return 0;
    int st = __atomic_load_n(&p->state, __ATOMIC_ACQUIRE);
    if (st == PROG_READY) return 1;
    if (st == PROG_FAILED || (!sync && !p->temporary && !p->restore)) return 0;
    program_lock(ps, SM_LOCK_BUILD_WAIT);
    while ((st = __atomic_load_n(&p->state, __ATOMIC_ACQUIRE)) == -1)
        plat_cond_wait(&ps->built, &ps->m);
    if (st == PROG_PENDING || st == PROG_DEFERRED) {
        if (st == PROG_DEFERRED) ps->deferred--;
        __atomic_store_n(&p->state, -1, __ATOMIC_RELAXED);
        plat_mutex_unlock(&ps->m);
        finish_one(ps, p);
        return __atomic_load_n(&p->state, __ATOMIC_ACQUIRE) == PROG_READY;
    }
    plat_mutex_unlock(&ps->m);
    return st == PROG_READY;
}

void programs_depth_mode(Programs *ps, int zero) { __atomic_store_n(&ps->depth_zero, zero, __ATOMIC_RELAXED); }

uint32_t programs_find(Programs *ps, const uint8_t hash[16]) {
    program_lock(ps);
    auto it = ps->by_hash.find(std::string((const char *)hash, 16));
    uint32_t id = 0;
    if (it != ps->by_hash.end()) {
        const auto *p = ps->list[it->second];
        if (!p->temporary || p->guest_registered) id = p->id;
    }
    plat_mutex_unlock(&ps->m);
    return id;
}

void programs_counts(Programs *ps, uint64_t *ready, uint64_t *pending, uint64_t *failed) {
    *ready = __atomic_load_n(&ps->ready, __ATOMIC_RELAXED);
    *failed = __atomic_load_n(&ps->failed, __ATOMIC_RELAXED);
    program_lock(ps);
    const uint64_t total = ps->registered - ps->deferred;
    plat_mutex_unlock(&ps->m);
    *pending = total > *ready + *failed ? total - *ready - *failed : 0;
}

}   // namespace cg
