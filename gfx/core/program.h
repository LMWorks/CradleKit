// SPDX-License-Identifier: GPL-3.0-or-later
// Programs: an NVN program's stages, their translations (gfx/shader) and the back end's built object, made on the
// core's build workers (program.cpp). The submitting thread only reads `state`: a program not ready is a skipped draw.
#pragma once
#include <functional>
#include <string>

#include "core_int.h"
#include "cradlegfx/shader.h"

namespace cg_shader { class TranslationCache; }

namespace cg {

enum { PROG_PENDING = 0, PROG_READY = 1, PROG_FAILED = 2, PROG_DEFERRED = 3 };

struct StageBin {
    uint8_t present = 0;
    uint32_t stage = 0;             // CG_STAGE_*
    std::vector<uint8_t> control, code;   // the copies the translation reads
    std::vector<CgShaderAnswer> answers;
    CgShaderResult *res = nullptr;
    cg_shader::TranslationCache *cache = nullptr;  // owned by the core, outlives its programs
    const uint32_t *spirv = nullptr;
    size_t words = 0;
    const CgShaderReflection *refl = nullptr;
    uint8_t key[CG_SHADER_KEY_SIZE];
    uint32_t c1_off = 0, c1_size = 0;   // the stage's compiler constants (bank 1) inside code
    CgShaderStageInfo info{};       // what it was translated with (a typed pixel stage starts from it: stage_typed)
};

void stage_record_key(const StageBin &bin, uint8_t hash[16]);
bool stage_record_matches(const StageBin &bin, const uint8_t hash[16]);

struct TexelSlot { uint32_t stage, bank, offset; };

struct Program {
    std::vector<TexelSlot> texel_slots;
    uint32_t id;
    uint64_t manifest_ms = UINT64_MAX;   // time supplied to the build worker
    bool guest_registered = false;
    bool temporary = false;
    bool restore = false;          // the first request must restore a released program
    bool preload = false;          // registered by startup warmup instead of the guest
    bool counted = false;          // speculative builds enter the frame counters only after adoption
    bool archived = false;
    // The program's identity across runs and devices (the manifest's): a hash of its stages' keys (cg_shader_key) and
    // the depth mode it is translated for (taken when it is added: cradlegfx/core.h's cg_core_depth_mode)
    uint8_t hash[16];
    uint8_t stage_hash[CG_PROG_SLOTS][16];   // each present stage's key (its first half), the name of its binary
    int depth_zero = 0;
    StageBin st[CG_PROG_SLOTS];         // [CG_STAGE_MESH_PRIMITIVES]: the mesh stage's header-only stage (not translated)
    ProgramSummary sum;
    uint8_t pair_key[32];           // the pipeline key: the stages' keys, nothing else
    volatile int state = PROG_PENDING;
    void *be = nullptr;             // the back end's object (shader objects and layouts)
    // A geometry stage is translated per input topology t (CG_SHADER_POINTS...; the draw's primitive names it): gs_ds[t]
    // (refl NULL: not translated for t). With the geometry emulation (programs_new's emulate_geometry; gfx/shader/
    // README.md, "Geometry emulation") gs_ds[t] is the draw stage, gs_cs[t] the compute program, and st[CG_STAGE_VS]
    // the vertex stage that stores its outputs
    uint8_t emulated = 0;
    StageBin gs_cs[5], gs_ds[5];
    // The stand-in's vertex stage (programs_new's standins; gfx/shader/README.md, "Vertex pulling"): the vertex stage
    // translated with vertex_pulling (and the storing form with the emulation). refl NULL: none (the program reads no
    // attribute, has a native geometry stage, or the translation refused it: standin_why)
    StageBin vs_pull;
    char why[160] = "";
    char standin_why[120] = "";
};

// The pipeline's fragment-stage specialization, also used by the CPU-only prebuild.
struct FragmentVariant {
    uint64_t key = 0;
    uint8_t types[CG_MAX_COLOR]{};
    uint8_t guard = 0;
};
FragmentVariant fragment_variant(const StageBin &stage, const uint32_t formats[CG_MAX_COLOR],
                                 uint32_t blend_en, bool static_blend);

// A pixel stage translated again for colour targets of other classes than float (color_types: CG_SHADER_TYPE_* per
// target, as format_color_type gives them): the same translation with those outputs typed, so the same bindings as
// src. NVN's pixel stages write register bits and the target's format says what they are, so the back end asks for one
// per set of classes a program draws into. Any thread (it reads src only). The caller frees the result
// (cg_shader_free); NULL with why set when the translation fails
CgShaderResult *stage_typed(const StageBin &src, const uint8_t color_types[8], uint8_t guard_targets, char *why,
                            size_t why_size);
// Derives the typed fragment SPIR-V by rewriting src's base float SPIR-V when no NaN guard is needed, falling back
// to stage_typed otherwise. Set CG_SHADER_NO_INT_REWRITE=1 to force full retranslation.
bool stage_typed_spirv(const StageBin &src, const FragmentVariant &variant, std::vector<uint32_t> &out,
                       char *why, size_t why_size, bool *rewritten = nullptr);

// The back end's part of a program build, on a build worker or a sync caller; 0 fails the program
typedef int (*BuildFn)(void *be_self, Program *p);
typedef void (*ReleaseFn)(void *be_self, Program *p);

struct Manifest;
struct ProgramsConfig {
    int depth_zero, sync;
    int emulate_geometry;    // geometry stages through the emulation (the back end's choice)
    int standins;            // also translate each vertex stage's vertex-pulling form (the back end's stand-ins)
    // pixel stages translated without the NaN guard (CgShaderStageInfo.nan_guard_masked, no targets): the back end
    // makes a variant guarding the float targets a pipeline blends (stage_typed)
    int fs_guard_by_blend;
    BuildFn build;
    ReleaseFn release;
    void *be_self;
    void (*log)(const char *line);
    cg_shader::TranslationCache *cache;
    Manifest *manifest;      // each program is recorded there before its build (NULL: none)
    const char *residency_dir = nullptr;
    unsigned workers = 1;
};
struct Programs;
Program *programs_texel_variant(Programs *ps, Program *base, const std::string &classes);
Programs *programs_new(const ProgramsConfig &cfg);
void programs_stop(Programs *ps);
unsigned programs_worker_count(const Programs *ps);
// Only the prebuild coordinator calls this. It waits for all callbacks and must join before programs_stop.
// Workers take queued guest work before claiming another replay index.
void programs_replay(Programs *ps, size_t count, const std::function<void(size_t)> &build);
void programs_free(Programs *ps);
Program *programs_prebuild(Programs *ps, const CgStageCode *stages, int n, int depth_zero, uint64_t first_ms,
                           bool speculative, bool *already_warmed = nullptr);
void programs_end_prebuild(Programs *ps, Program *p);
uint64_t programs_restored(Programs *ps);
// A program of these stages: the one already added with the same stages and depth mode (programs are kept until the
// core goes), else a new one queued for the build workers. depth_zero < 0: the current depth mode
uint32_t programs_add(Programs *ps, const CgStageCode *stages, int n, int depth_zero = -1,
                      const uint64_t *replay_ms = nullptr);
void programs_release(Programs *ps, uint32_t id);
// The summaries by id for the pass builder (pointers stay valid until programs_free)
void programs_summaries(Programs *ps, std::vector<const ProgramSummary *> &out, uint64_t &revision);
Program *programs_get(Programs *ps, uint32_t id, SubmitMetric caller = SM_LOOKUP_OTHER, bool *retained = nullptr);
// sync: build it now on this thread if it is still pending (replays, shots)
int programs_ready(Programs *ps, Program *p, int sync);
void programs_depth_mode(Programs *ps, int zero);
void programs_counts(Programs *ps, uint64_t *ready, uint64_t *pending, uint64_t *failed);
// The program with this hash (Program::hash), 0: none
uint32_t programs_find(Programs *ps, const uint8_t hash[16]);

}   // namespace cg
