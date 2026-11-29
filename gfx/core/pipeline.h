// SPDX-License-Identifier: GPL-3.0-or-later
// Pipelines for back ends whose device cannot take every state dynamically (pipeline.cpp; plan 2.5 and 2.9): Vulkan
// without VK_EXT_shader_object (KosmicKrisp, MoltenVK), Metal later. The key is the program and only the state the
// device cannot make dynamic (PipeStatic), normalised so equivalent pipelines hash the same. Pipelines are built on a
// background thread and never on the drawing thread in play (a draw whose pipeline is not ready is skipped and
// counted); sync (replays, shots) builds on the drawing thread. The back end's binary cache is kept on disk per device
// and driver, and a pipeline whose build brought the process down is written to a per-driver fault table and never
// built again (Grapnel's way).
#pragma once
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
                              // topology t (CG_SHADER_POINTS...)
    uint8_t pad_;
};

// Zeroes what the device sets dynamically (static: PS_* of the device) and what cannot matter (attachments the pass
// lacks, equations of disabled blends, attributes the program does not read)
void pipe_normalize(PipeDesc *d, uint32_t statics, uint32_t vs_inputs);
uint64_t pipe_hash(const PipeDesc &d);

struct PipeBackend {
    void *self;
    // makes the pipeline (on the build thread, or the drawing thread with sync); NULL: it failed
    void *(*build)(void *self, const PipeDesc &d);
    void (*destroy)(void *self, void *pipeline);
    // the back end's binary cache as bytes (saved at exit), and loaded from them at the start
    size_t (*cache_save)(void *self, void *out, size_t max);
};

struct Pipelines;
// cache_dir: where the binary cache and the fault table live (NULL: nowhere); device_id: the device and driver, part
// of their file names
Pipelines *pipelines_new(const PipeBackend &be, const char *cache_dir, const char *device_id, void (*log)(const char *));
void pipelines_free(Pipelines *ps);   // after the device is idle: destroys every pipeline, saves the cache
// The pipeline for d (normalised), or NULL: then it is being built (or failed, or in the fault table) and the draw is
// skipped. sync: built here and now when it is missing.
void *pipelines_get(Pipelines *ps, const PipeDesc &d, int sync);
// A program's pipelines go (it is released)
void pipelines_drop_program(Pipelines *ps, uint32_t program);
// The cache bytes a previous run saved (NULL, 0: none); the back end makes its cache from them before the first build
const void *pipelines_cache_data(Pipelines *ps, size_t *size);
struct PipeStats {
    uint64_t built, failed, faulted, waits, hits;   // made; failed; refused by the fault table; draws that waited; found
    uint64_t build_ns, build_max_ns;                // time building them, the longest
    uint64_t sync_builds;                           // built on the drawing thread (sync)
};
PipeStats pipelines_stats(Pipelines *ps);

}   // namespace cg
