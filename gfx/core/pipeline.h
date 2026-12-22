// SPDX-License-Identifier: GPL-3.0-or-later
// Pipelines for back ends whose device cannot take every state dynamically (pipeline.cpp; plan 2.5 and 2.9): Vulkan
// without VK_EXT_shader_object (KosmicKrisp, MoltenVK), Metal later. The key is the program and only the state the
// device cannot make dynamic (PipeStatic), normalised so equivalent pipelines hash the same. Pipelines are built on a
// background thread and never on the drawing thread in play (a draw whose pipeline is not ready draws with its
// stand-in when it has one, else is skipped and counted); sync (replays, shots) builds on the drawing thread. The back
// end's binary cache is kept on disk per device and driver, and a pipeline two runs did not come back from building is
// written to a per-driver fault table and never built again (Grapnel's way).
//
// Stand-ins (gfx/core/README.md, "Stand-in pipelines"): on a device that keeps the vertex layout in the key, a second
// Pipelines of its own thread builds, per program and key without the vertex layout, a pipeline whose vertex stage
// pulls its attributes from storage buffers; a draw uses it only while its real pipeline is not ready.
#pragma once
#include <array>
#include "core_int.h"

namespace cg {

// The state groups a device cannot set dynamically: they go into the key
enum {
    PS_VERTEX = 1 << 0,       // vertex input (no VK_EXT_vertex_input_dynamic_state)
    PS_BLEND = 1 << 1,        // blend enables and equations
    PS_WRITE_MASK = 1 << 2,   // colour write masks
    PS_POLYGON = 1 << 3,      // polygon mode
    PS_SAMPLES = 1 << 4,      // rasterization samples and sample mask
    PS_A2C = 1 << 5,          // alpha to coverage
    PS_DEPTH_CLAMP = 1 << 6,  // depth clamp
};

struct PipeDesc {             // all zero but what the key holds (pipe_normalize)
    uint32_t program;
    uint8_t topo_class;       // 0 points, 1 lines, 2 triangles, 3 patches
    uint8_t samples;          // 1, 2, 4, 8
    uint8_t ncolor, polygon;  // polygon: NVN's (0 point, 1 line, 2 fill)
    uint32_t color_fmt[CG_MAX_COLOR], depth_fmt;   // the pass's attachments' formats (NVN numbers, 0: none)
    uint32_t attr_mask;       // vertex attributes the program reads that are set
    CgVattr attr[CG_MAX_VERTEX];
    uint32_t stride[CG_MAX_VERTEX], divisor[CG_MAX_VERTEX];
    uint32_t blend_en;        // bit per colour attachment
    uint32_t blend[CG_MAX_COLOR][6];   // src rgb, dst rgb, src a, dst a, eq rgb, eq a (NVN)
    uint32_t chmask;          // 4 bits per attachment
    uint8_t a2c, depth_clamp;
    uint8_t variant;          // which of the program's stage sets: 0 its own, 1 + t the geometry emulation's draw for input
                              // topology t (CG_SHADER_POINTS...), PIPE_VARIANT_MESH its mesh set
    uint8_t standin;          // 1: the stand-in for this key (vertex layout cleared, the vertex stage pulling)
};

// A draw's pipeline state before any device's normalisation (the back end makes the real and the stand-in keys from
// it; the manifest keeps it): PipeDesc with program, topo_class and variant 0, normalised with every state static
// (pipe_normalize(&d, PS_ALL_STATIC, the vertex stage's inputs): only dead state cleared), and the primitive the back
// end derives the topology class and stage set from
struct DrawKey {
    PipeDesc d;
    uint8_t prim;            // NVNdrawPrimitive
    uint8_t store_restart;   // the geometry emulation's storing draw has primitive restart (indexed, restart on)
};
// A mesh draw's (CG_REC_DRAW_MESH): DrawKey.prim (no NVN primitive has it) and PipeDesc.variant (its mesh set)
enum { PIPE_PRIM_MESH = 0x40, PIPE_VARIANT_MESH = 7 };
enum { PS_ALL_STATIC = PS_VERTEX | PS_BLEND | PS_WRITE_MASK | PS_POLYGON | PS_SAMPLES | PS_A2C | PS_DEPTH_CLAMP };

// Zeroes what the device sets dynamically (static: PS_* of the device) and what cannot matter (attachments the pass
// lacks, equations of disabled blends, attributes the program does not read)
void pipe_normalize(PipeDesc *d, uint32_t statics, uint32_t vs_inputs);
// The stand-in's key of a key: the vertex layout cleared, marked as the stand-in (one for every vertex layout)
void pipe_standin(PipeDesc *d);
uint64_t pipe_hash(const PipeDesc &d);

struct PipeBackend {
    void *self;
    // makes the pipeline (on the build thread, or the drawing thread with sync); NULL: it failed. *cache_hit: 1 the
    // driver found it in its cache (creation feedback), 0 it compiled it, -1 the driver does not say
    void *(*build)(void *self, const PipeDesc &d, int *cache_hit);
    void (*destroy)(void *self, void *pipeline);
    // the back end's binary cache as bytes (saved while running and at exit; out null: its size), and loaded from
    // them at the start
    size_t (*cache_save)(void *self, void *out, size_t max);
    void (*log)(void *self, const char *line) = nullptr;
};

struct Pipelines;
// cache_dir: where the binary cache and the fault table live (NULL: nowhere); device_id: the device and driver, part
// of their file names. no_blob disables the shared binary cache file. Stand-ins set log_stats to false because
// the main Pipelines includes their counters in its log.
Pipelines *pipelines_new(const PipeBackend &be, const char *cache_dir, const char *device_id, void (*log)(const char *),
                         int no_blob = 0, bool log_stats = true);
void pipelines_stop(Pipelines *ps);   // the build thread ends (a queued build is not made); idempotent
void pipelines_free(Pipelines *ps);   // after the device is idle: stops, destroys every pipeline, saves the cache
// The stand-ins' Pipelines: its counters go into this one's log line (set once, before the first build)
void pipelines_set_standins(Pipelines *ps, Pipelines *standins);
// Whether a keyed request is matched with the cold prebuilds (pipelines_cold_begin); on at the start. Off, for a set
// nothing prebuilds, the key only names the pipeline in the fault table.
void pipelines_set_prebuild(Pipelines *ps, bool on);
void pipelines_standin_draws(Pipelines *ps, uint64_t n);   // draws a stand-in drew (counted in the log line)
// The pipeline for d (normalised), or NULL: then it is being built (or failed, or in the fault table) and the draw is
// skipped. sync: built here and now when it is missing. shader_key: the program's (Program::pair_key), which names the
// pipeline in the fault table across runs; without it the table does not cover the pipeline.
void *pipelines_get(Pipelines *ps, const PipeDesc &d, int sync, const uint8_t *shader_key = nullptr);
// One thread's cache in front of pipelines_get for the drawing path: a key it found ready before is found again by a
// word-wise hash and a compare of the whole key, without pipe_hash's byte-wise FNV (about 1 us for this ~900-byte key,
// 10% of the render thread at 13k draws a frame) or the set's lock. Entries go when the set's generation moves
// (pipelines_drop_program). Only ready pipelines are kept, so a miss is pipelines_get's answer.
struct PipeFront;
PipeFront *pipe_front_new(void);
void pipe_front_free(PipeFront *f);
using PipelineKey = std::array<uint64_t, 5>;
PipelineKey pipeline_key(const PipeDesc &d, const uint8_t shader_key[32]);
void *pipelines_get_front(Pipelines *ps, PipeFront *f, const PipeDesc &d, int sync,
                          const uint8_t *shader_key = nullptr);
// A program's pipelines go (it is released)
void pipelines_drop_program(Pipelines *ps, uint32_t program);

// All attachment fields that survive normalization with no static state.
struct PipeFormats {
    std::array<uint32_t, CG_MAX_COLOR> color{};
    uint32_t depth = 0, count = 0;
    bool operator==(const PipeFormats &) const = default;
};
PipeFormats pipe_formats(const Pass &pass);

// Ready entries only. The caller owns the cache on the recording thread.
struct PipeCompactFront {
    static constexpr unsigned N = 512;
    struct Slot {
        PipeFormats formats;
        Pipelines *owner = nullptr;
        void *pipe = nullptr;
        uint32_t generation = 0, program = 0, kind = 0;
    } slots[N];
};
void *pipelines_get_compact(Pipelines *ps, PipeCompactFront &front, const PipeFormats &formats,
                            uint32_t program, uint8_t topology, uint8_t variant, bool standin, int sync,
                            uint64_t *wait_ns = nullptr, const uint8_t *shader_key = nullptr);
// The cache bytes a previous run saved (NULL, 0: none); the back end makes its cache from them before the first build
const void *pipelines_cache_data(Pipelines *ps, size_t *size);
void pipelines_cache_consumed(Pipelines *ps);
struct PipeStats {
    uint64_t built, failed, faulted, waits, hits;   // made; failed; refused by the fault table; draws that waited; found
    uint64_t build_ns, build_max_ns;                // time building them, the longest
    uint64_t sync_builds;                           // built on the drawing thread (sync)
    uint64_t cache_hits, cache_misses;              // of those built: found in the driver's cache, compiled (creation
                                                    // feedback; neither: the driver does not say)
    uint64_t restored, prebuild_waits;   // distinct released restores and requests that waited for prebuild
    uint64_t cached_build_ns, cached_build_max_ns, cached_builds;  // live table creations from disk/cache
    uint64_t standin_draws;                         // draws a stand-in drew (pipelines_standin_draws)
};
PipeStats pipelines_stats(Pipelines *ps);
enum class PrebuildPipeline { Build, AlreadyRequested, Faulted };
PrebuildPipeline pipelines_cold_begin(Pipelines *ps, const PipelineKey &key, const PipeDesc &d);
bool pipelines_cold_result(Pipelines *ps, const PipelineKey &key, void *pipeline, int hit, uint64_t ns);

}   // namespace cg
