// SPDX-License-Identifier: GPL-3.0-or-later
// The graphics core (gfx/core/, its README.md has the design): an NVN front end's command recordings in, one GPU
// back end's work out. Everything above the formed pass stream is written once here, backend-neutral: the recording
// format, the pass builder and its byte-exact dependency tracking, the bindless texture and sampler table, the memory
// layer's page generations, descriptor generations, pipeline keys and the background shader and pipeline builds. A
// back end (gfx/core/vk/ now, gfx/core/metal/ later) only makes buffers, images and heaps, builds pipelines from shader
// binaries, encodes descriptors, draws, dispatches, copies and barriers, submits, fences and presents.
//
// Values are NVN's own numbers wherever NVN has one (formats, texture targets, primitive types, blend factors,
// compare functions, sampler filters...): both NVN generations share them, and the front end then copies them through.
//
// Threads: one core is driven by one thread at a time (the front end's submit and present path); its background
// translation and build threads are its own. Nothing on the submit path allocates once its arenas reached their size.
// A core can be destroyed and made again in the same process.
#ifndef CRADLEGFX_CORE_H
#define CRADLEGFX_CORE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ---- resources, described by value

// An image as the front end laid it out in GPU memory. Two descriptions with the same storage and the same fields
// are the same image (cg_image_key); its bytes [addr, addr + size) are what the dependency tracker follows.
typedef struct CgImage {
    uint64_t addr;            // GPU address of its storage (== the guest address in a CPU-visible pool)
    uint64_t size;            // bytes of its storage, every layer and level
    uint64_t layer_size;      // bytes of one layer (array images)
    uint32_t format;          // NVNformat
    uint32_t target;          // NVNtextureTarget
    uint32_t width, height, depth;   // depth: 3D depth or array layers as NVN counts them
    uint32_t levels, layers;  // levels >= 1; layers >= 1 (6 per cube)
    uint32_t samples;         // 0 or 1: single-sampled
    uint32_t stride;          // pitch images: bytes a row
    uint8_t linear;           // pitch storage instead of block-linear
    uint8_t tile_h, tile_d;   // block-linear: log2 of the block height and depth in GOBs (level 0)
    uint8_t gob_order;        // block-linear: the byte order inside a GOB, CG_GOB_* (0: the Tegra X1's)
    uint32_t flags;           // NVNtextureFlags
} CgImage;

// The byte order inside a 64 x 8 GOB. Switch 2 swaps offset bits 5 and 6 of the Tegra X1's: bit 5 comes from row bit 1
// and bit 6 from x bit 4 (eden-nx2 NativeGobOffset, as the earlier Orbitals port found; with the X1 order its textures
// came out in interleaved 16-byte strips).
enum { CG_GOB_TX1 = 0, CG_GOB_SWITCH2 = 1 };

// A view of an image: a range of levels and layers, a format and target to read it as, a swizzle
typedef struct CgView {
    uint16_t base_level, levels;     // levels 0: to the last
    uint16_t base_layer, layers;     // layers 0: to the last
    uint32_t format;                 // 0: the image's
    uint8_t target;                  // 0xff: the image's
    uint8_t swizzle[4];              // NVNtextureSwizzle per channel; all 0: identity
    uint8_t ds_mode;                 // NVNtextureDepthStencilMode
    uint8_t pad_[2];
} CgView;

typedef struct CgSampler {
    uint8_t min_filter, mag_filter;  // NVNminFilter, NVNmagFilter
    uint8_t wrap[3];                 // NVNwrapMode s, t, r
    uint8_t compare_mode, compare_func, reduction;
    float lod_min, lod_max, lod_bias, max_anisotropy;
    float border[4];
} CgSampler;

// ---- the recording format
// A recording is a sequence of 8-byte-aligned records {CgRecHdr, payload}, CG_REC_END last. The front end writes them
// (cg_rec_* in core/rec.cpp help); the core reads them only at submit. Addresses are GPU addresses; images, views
// and samplers are by value, so a record never points at front-end objects.
typedef struct CgRecHdr {
    uint32_t op;     // CgRecOp
    uint32_t size;   // bytes of the record with its header, a multiple of 8
} CgRecHdr;

typedef enum CgRecOp {
    CG_REC_END = 0,
    // targets and clears
    CG_REC_TARGETS,        // CgRecTargets
    CG_REC_CLEAR_COLOR,    // CgRecClearColor: the bound target, scissored
    CG_REC_CLEAR_DS,       // CgRecClearDs
    // fixed-function state
    CG_REC_VIEWPORTS,      // CgRecViewports
    CG_REC_SCISSORS,       // CgRecScissors
    CG_REC_DEPTH_RANGES,   // CgRecDepthRanges
    CG_REC_PROGRAM,        // CgRecProgram
    CG_REC_STATE,          // CgRecState: one NVN state object's packed fields
    CG_REC_VATTR,          // CgRecVattr
    CG_REC_VSTREAM,        // CgRecVstream
    CG_REC_STENCIL,        // CgRecStencil
    CG_REC_POLY_OFFSET,    // CgRecPolyOffset
    CG_REC_BLEND_COLOR,    // CgRecBlendColor
    CG_REC_FLAG,           // CgRecFlag: one boolean state
    CG_REC_PRIM_RESTART,   // CgRecPrimRestart
    // bindings
    CG_REC_VBUF,           // CgRecVbuf
    CG_REC_UBO,            // CgRecBuf
    CG_REC_SSBO,           // CgRecBuf
    // A stage's constant bank given inline: the bank reads these bytes from here on instead of a bound uniform buffer.
    // NVN 1's bank 2 (the texture handles of its slots at 0x20 + 8 i, which the stages load and index the descriptor
    // pools with), NVN 2 compute's driver bank c0 (laid out from the bound buffers, the roots and the dispatch size)
    CG_REC_CONST,          // CgRecConst, followed by size bytes from bank offset zero (padded)
    CG_REC_TEX_POOL,       // CgRecPool
    CG_REC_SAMP_POOL,      // CgRecPool
    // work
    CG_REC_DRAW,           // CgRecDraw
    CG_REC_DRAW_IDX,       // CgRecDrawIdx
    CG_REC_DRAW_IDX_IND,   // CgRecDrawIdxInd
    CG_REC_DISPATCH,       // CgRecDispatch
    CG_REC_BARRIER,        // CgRecBarrier
    CG_REC_UPDATE,         // CgRecUpdate: bytes written at a GPU address in command order
    CG_REC_COPY_BUF,       // CgRecCopyBuf
    CG_REC_FILL_BUF,       // CgRecFillBuf
    CG_REC_COPY_B2I,       // CgRecCopyBufImage: buffer to image
    CG_REC_COPY_I2B,       // CgRecCopyBufImage: image to buffer
    CG_REC_COPY_I2I,       // CgRecCopyImage
    CG_REC_CLEAR_IMAGE,    // CgRecClearImage
    CG_REC_DRAW_MESH,      // CgRecDrawMesh: NVN 2's DrawMeshTasks* (the task and mesh stages of the bound program)
    CG_REC_COUNTER,        // CgRecCounter: occlusion and timestamp reports (cg_core_counter_results)
    CG_REC_UPSCALE,        // CgRecUpscale: NVN 2's DLSS evaluation (CgCoreConfig.upscaler)
    CG_REC_DRAW_INDIRECT,  // CgRecDrawIndirect
    CG_REC_OP_COUNT
} CgRecOp;

// Stages as NVN numbers them (NVNshaderStage; gfx/shader's CgShaderStage too). Task and mesh are NVN 2's
enum { CG_STAGE_VS = 0, CG_STAGE_FS, CG_STAGE_GS, CG_STAGE_TCS, CG_STAGE_TES, CG_STAGE_CS, CG_STAGE_TASK, CG_STAGE_MESH,
       CG_STAGES };
// cg_core_program: not a stage of its own but the header-only stage NVN 2 binds with a mesh stage (its control section
// and code area, the program header alone), whose output map names the mesh stage's per-primitive outputs
#define CG_STAGE_MESH_PRIMITIVES 8u
#define CG_MAX_COLOR 8
#define CG_MAX_VERTEX 32
#define CG_MAX_UBO 18
#define CG_MAX_TEX 32

typedef struct CgRecTargets {
    uint32_t ncolor;          // colour slots given; a slot with has_color 0 is empty
    uint8_t has_color[CG_MAX_COLOR], has_depth, pad_[7];
    CgImage color[CG_MAX_COLOR];
    CgView color_view[CG_MAX_COLOR];
    CgImage depth;
    CgView depth_view;
} CgRecTargets;
typedef struct CgRecClearColor { int32_t slot, mask; uint32_t is_int, pad_; union { float f[4]; uint32_t u[4]; } c; } CgRecClearColor;
typedef struct CgRecClearDs { float depth; int32_t depth_mask, stencil, stencil_mask; } CgRecClearDs;
typedef struct CgRecViewports { int32_t first, n; float v[16][4]; } CgRecViewports;   // x, y, w, h
typedef struct CgRecScissors { int32_t first, n; int32_t r[16][4]; } CgRecScissors;   // x, y, w, h
typedef struct CgRecDepthRanges { int32_t first, n; float r[16][2]; } CgRecDepthRanges;
// cg_core_program; stages: NVNshaderStageBits. A program of the compute stage alone (CG_PROGRAM_COMPUTE) is the one
// dispatches run, any other the one draws run: binding one leaves the other bound, as NVN's BindProgram does
typedef struct CgRecProgram { uint32_t program, stages; } CgRecProgram;
#define CG_PROGRAM_COMPUTE 32u   // NVN_SHADER_STAGE_COMPUTE_BIT
#define CG_PROGRAM_TASK 64u      // NVN 2's task and mesh stage bits
#define CG_PROGRAM_MESH 128u
// One NVN state object, its fields unpacked into v[] (NVN's numbers):
//   CG_STATE_BLEND   target, src rgb, dst rgb, src alpha, dst alpha, equation rgb, equation alpha (NVNblendFunc/Equation)
//   CG_STATE_COLOR   blend enable (bit per target), logic op, alpha test function (NVNalphaFunc)
//   CG_STATE_CHMASK  channel mask, 4 bits a target (r 1, g 2, b 4, a 8)
//   CG_STATE_MS      enable, samples, alpha to coverage, its dither, raster samples
//   CG_STATE_POLY    cull face (NVNface), front face (NVNfrontFace), polygon mode, offset enables (bits)
//   CG_STATE_DS      depth test, depth write, depth func, stencil test, stencil func front, back, then fail, depth fail,
//                    pass ops front (v[6..8]) and back (v[9..11]) (NVNdepthFunc, NVNstencilFunc, NVNstencilOp)
//   CG_STATE_POINT_SIZE, CG_STATE_LINE_WIDTH, CG_STATE_ALPHA_REF: f[0]
enum { CG_STATE_BLEND, CG_STATE_COLOR, CG_STATE_CHMASK, CG_STATE_MS, CG_STATE_POLY, CG_STATE_DS, CG_STATE_POINT_SIZE,
       CG_STATE_ALPHA_REF, CG_STATE_LINE_WIDTH, CG_STATE_KINDS };
typedef struct CgRecState { int32_t kind, pad_; union { uint32_t v[12]; float f[12]; }; } CgRecState;
// One vertex attribute: NVNformat, offset in its stream, stream; fmt 0 disables it
typedef struct CgVattr { uint32_t format, offset, stream; } CgVattr;
typedef struct CgRecVattr { int32_t first, n; CgVattr a[CG_MAX_VERTEX]; } CgRecVattr;
typedef struct CgRecVstream { int32_t first, n; uint32_t stride[CG_MAX_VERTEX], divisor[CG_MAX_VERTEX]; } CgRecVstream;
typedef struct CgRecStencil { int32_t face, which, value, pad_; } CgRecStencil;   // which: 0 value mask, 1 write mask, 2 reference
typedef struct CgRecPolyOffset { float factor, units, clamp, pad_; } CgRecPolyOffset;
typedef struct CgRecBlendColor { float rgba[4]; } CgRecBlendColor;
// CG_FLAG_ORIGIN_UPPER_LEFT: NVN's window origin mode (DeviceSetWindowOriginMode): upper left keeps clip space's +y up
// with row 0 at the top (as D3D and Metal), so a Vulkan back end flips its viewports; lower left (GL) does not
enum { CG_FLAG_DEPTH_CLAMP, CG_FLAG_RASTER_DISCARD, CG_FLAG_RENDER_ENABLE, CG_FLAG_ORIGIN_UPPER_LEFT, CG_FLAGS };
typedef struct CgRecFlag { int32_t flag, value; } CgRecFlag;
typedef struct CgRecPrimRestart { int32_t enable; uint32_t index; } CgRecPrimRestart;
typedef struct CgRange { uint64_t addr, size; } CgRange;
typedef struct CgRecVbuf { int32_t first, n; CgRange r[CG_MAX_VERTEX]; } CgRecVbuf;
typedef struct CgRecBuf { int32_t stage, index; CgRange r; } CgRecBuf;   // CG_STAGE_*, slot
typedef struct CgRecConst { int32_t stage, bank; uint32_t size, pad_; } CgRecConst;   // size: at most CG_CONST_MAX
#define CG_CONST_MAX 2048u   // (NVN 2 compute's c0 is 0x800 bytes)
typedef struct CgRecPool { uint64_t addr; uint32_t count, pad_; } CgRecPool;   // the descriptor pool's place (id base)
// prim: NVNdrawPrimitive; index type: NVNindexType
typedef struct CgRecDraw { int32_t prim, first, count, base_instance, instances, pad_; } CgRecDraw;
typedef struct CgRecDrawIdx { int32_t prim, index_type, count, base_vertex, base_instance, instances; uint64_t ibuf; } CgRecDrawIdx;
typedef struct CgRecDrawIdxInd { int32_t prim, index_type; uint64_t ibuf, ind; } CgRecDrawIdxInd;
// index_type -1 is non-indexed. A zero stride is tightly packed (16 or 20 bytes).
// If count is nonzero, its GPU word limits the number of records to at most draws.
typedef struct CgRecDrawIndirect {
    int32_t prim, index_type;
    uint32_t draws, stride;
    uint64_t ibuf, ind, count;
} CgRecDrawIndirect;
#define CG_BARRIER_ORDER_INDIRECT_DATA 8u
// ind != 0: indirect, its workgroup counts (12 bytes) at that address. ind_c0 (indirect only): the byte offset in the
// compute stage's bank 0 given inline (CG_REC_CONST) where the GPU copies those counts before the work, as the NVN 2
// driver writes them at c0 + 4 for the shader (0: none; the inline bytes there stay as given)
typedef struct CgRecDispatch { int32_t x, y, z, ind_c0; uint64_t ind; } CgRecDispatch;
typedef struct CgRecBarrier { int32_t bits, pad_; } CgRecBarrier;   // NVNbarrierBits
typedef struct CgRecUpdate { uint64_t dst, size; } CgRecUpdate;      // followed by size bytes (padded)
typedef struct CgRecCopyBuf { uint64_t src, dst, size; } CgRecCopyBuf;
typedef struct CgRecFillBuf { uint64_t dst, size; uint32_t value, pad_; } CgRecFillBuf;
// A copy region as NVN gives it: x, y, z, width, height, depth (texels; layers in z for arrays)
typedef struct CgRegion { int32_t x, y, z, w, h, d; } CgRegion;
typedef struct CgRecCopyBufImage { uint64_t buf; int64_t row_stride, img_stride; CgImage img; CgView view; CgRegion r; int32_t flags, pad_; } CgRecCopyBufImage;
typedef struct CgRecCopyImage { CgImage src, dst; CgView sv, dv; CgRegion sr, dr; int32_t flags, pad_; } CgRecCopyImage;
typedef struct CgRecClearImage { CgImage img; CgView view; CgRegion r; int32_t mask, is_int; union { float f[4]; uint32_t u[4]; } c; } CgRecClearImage;
// A mesh draw (NVN 2): the bound program's task stage (if any) and mesh stage, with its pixel stage.
//   CG_MESH_DIRECT        DrawMeshTasks(first, count): count workgroups (first: NVN's first one; Vulkan has no such
//                         thing, the draw starts at 0)
//   CG_MESH_DIRECT_3D     DrawMeshTasks3D(x, y, z)
//   CG_MESH_INDIRECT      {count, first} records (8 bytes, NVN's DrawMeshTasksIndirect layout) at ind, draws of them
//                         stride apart; count != 0: as many as the 32-bit value at count says, at most draws
//   CG_MESH_INDIRECT_3D   {x, y, z} records (12 bytes), the same way
enum { CG_MESH_DIRECT = 0, CG_MESH_DIRECT_3D, CG_MESH_INDIRECT, CG_MESH_INDIRECT_3D };
typedef struct CgRecDrawMesh {
    int32_t kind;
    uint32_t x, y, z;          // DIRECT: x first, y count; DIRECT_3D: the workgroups
    uint32_t draws, stride;    // INDIRECT*: records (at least 1) and the bytes from one to the next (0: tightly packed)
    uint64_t ind, count;       // INDIRECT*: the records' address, the draw count's (0: none)
} CgRecDrawMesh;
// The samples-passed counter (NVN's SAMPLES_PASSED): the samples the draws since the last CG_COUNTER_RESET passed.
// It counts from the first CG_REC_COUNTER on (draws before any are not counted, as no one reads them); a report
// takes its value at that point in command order, given by cg_core_counter_results once the batch is done.
// TIMESTAMP and TIMESTAMP_TOP report GPU time in host monotonic ns (estimated origin), or CG_COUNTER_UNKNOWN.
// These records share the report order but never reset or advance the samples-passed counter.
enum { CG_COUNTER_RESET, CG_COUNTER_REPORT, CG_COUNTER_TIMESTAMP, CG_COUNTER_TIMESTAMP_TOP };
typedef struct CgRecCounter { int32_t op, pad_; } CgRecCounter;
#define CG_COUNTER_UNKNOWN UINT64_MAX   // an unavailable sample count or timestamp
// A temporal upscale (NVN 2's nvnCommandBufferEvaluateDlss) of the input colour's rectangle in onto the output's dst,
// with the depth and motion vectors at the input's size from their bases, the jitter (input pixels), the motion
// vector scale (to input pixels), the pre-exposure, a history reset, and NVN's network flags (taken to be NGX's DLSS
// feature flags: 1 HDR, 2 motion vectors at the input's size, 4 jittered motion vectors, 8 inverted depth, 0x40 auto
// exposure). An image of addr 0 is not given (color and out are needed). network: its history (one a network). Run
// with DLSS where the core has it (cg_core_upscaler), else as a filtered copy of in onto dst (CG_REC_COPY_I2I flag 1).
typedef struct CgRecUpscale {
    CgImage color, depth, motion, exposure, bias, out;
    CgRegion in, dst;
    int32_t depth_base[2], motion_base[2], bias_base[2];
    float jitter[2], mv_scale[2], pre_exposure;
    uint32_t flags;
    int32_t reset, pad_;
    uint64_t network;
} CgRecUpscale;

// The writer: records into a caller's buffer. cg_rec_put returns the payload (zeroed), NULL when the buffer is full
// (the writer then keeps failing and cg_rec_bytes says how much it needed).
typedef struct CgRecWriter { uint8_t *buf; size_t cap, used, need; } CgRecWriter;
void *cg_rec_put(CgRecWriter *w, uint32_t op, size_t payload);
// The caller initializes every payload byte. Alignment padding is still zeroed.
void *cg_rec_put_raw(CgRecWriter *w, uint32_t op, size_t payload);
void cg_rec_end(CgRecWriter *w);   // CG_REC_END
// Checks a recording: every size in range and aligned, ops known, END last. 1 when valid.
int cg_rec_valid(const void *rec, size_t bytes);
// The records' layout, bumped whenever a record's fields or size change, and the key of a front end's recordings kept
// across runs (a capture's GPU-only state) that names it. 2: CG_MAX_VERTEX 32 (VATTR, VSTREAM and VBUF twice the size,
// CgRecVstream.divisor moved); 1: 16
#define CG_REC_LAYOUT 2
#define CG_REC_SAVED_KEY "CGRS2"
// 1 when key (len bytes) names saved recordings of this layout (CG_REC_SAVED_KEY). 0 otherwise, *why (static, may be
// NULL) saying why: saved recordings of another layout (an older capture), or not such a key at all
int cg_rec_saved_key_check(const void *key, uint32_t len, const char **why);
const char *cg_rec_op_name(uint32_t op);
uint64_t cg_image_key(const CgImage *img);   // FNV-1a over the description
// CPU texel access to an image's storage in host-addressable memory (base: where its first byte is): a region of the
// view's level (its first layer plus the region's z) from or to tightly packed rows of row_bytes, images of img_bytes,
// through the block-linear layout. 0 when the format or region is not one it can address.
// Bounding storage offsets, and the exact read/write chunks of a CPU texel transfer.
int cg_image_texel_storage_span(const CgImage *img, const CgView *view, const CgRegion *r, CgRange *span);
typedef int (*CgTexelSpanFn)(void *user, uint64_t dst, uint64_t src, uint64_t size);
int cg_image_visit_write_spans(uint8_t *base, const CgImage *img, const CgView *view, const CgRegion *r,
                               const uint8_t *src, uint64_t row, uint64_t slice, CgTexelSpanFn visit, void *user);
int cg_image_write_texels(uint8_t *base, const CgImage *img, const CgView *view, const CgRegion *r, const uint8_t *src,
                          uint64_t row_bytes, uint64_t img_bytes);
int cg_image_read_texels(const uint8_t *base, const CgImage *img, const CgView *view, const CgRegion *r, uint8_t *dst,
                         uint64_t row_bytes, uint64_t img_bytes);

// ---- the core

typedef enum CgDevice {
    CG_DEVICE_NONE = 0,   // no GPU: the core forms the pass stream and counts it (offline tools, CPU-side tests)
    CG_DEVICE_VULKAN,
} CgDevice;

// How CPU-visible pools reach the GPU (gfx/core/README.md, "Memory"); per platform, chosen at run time. AUTO: IMPORT
// on a unified-memory device that can import (gfx/core/README.md has the rule), MIRROR otherwise
typedef enum CgMemMode {
    CG_MEM_AUTO = 0,
    CG_MEM_MIRROR,     // a device-local copy; the pages the CPU wrote go up through a staging ring, in GPU order
    CG_MEM_SHADOW,     // a host-visible copy the GPU reads in place; the pages the CPU wrote are copied into it (not yet:
                       // taken as MIRROR)
    CG_MEM_IMPORT,     // the guest pages themselves are the pool's memory (placed maps or host-pointer imports): no
                       // buffer uploads; images over written pages are still uploaded again
    CG_MEM_IMPORT_STRICT, // Require host-pointer imports and ordered CPU access. Reports CG_MEM_IMPORT when active.
} CgMemMode;

typedef struct CgCoreHost {
    void *user;
    // Pages the CPU wrote in [addr, addr + size) since the last call for that range, which resets them: up to max
    // 4 KiB page addresses into pages, the count returned; UINT64_MAX when the range has no write tracking (the core
    // then takes every page as written).
    uint64_t (*written)(void *user, uint64_t addr, uint64_t size, uint64_t *pages, uint64_t max);
    void (*log)(void *user, const char *line);   // one line, no newline; NULL: stderr
    // Nonzero now: written may be asked for a range spanning several pools and the bytes between them (its reset of
    // pages no pool holds harms nothing), one query instead of one a pool. NULL: never
    int (*written_spans)(void *user);
    // Nonzero only for ranges with exact, zero-based software write marks.
    int (*mirror_tracking)(void *user, uint64_t addr, uint64_t size);
    // Optional notification from the Vulkan recorder thread at entry (1) and exit (0).
    void (*recorder_thread)(void *user, int enter);
    // Minimum byte granularity of write-watch marks reported by `written` (power of two >= 4096; 0 means 4096).
    // Hardware page-fault trackers on larger host pages (e.g. 16 KiB on Apple Silicon) set this to the host page size.
    uint64_t written_grain;
} CgCoreHost;

typedef enum CgPrebuildMode {
    CG_PREBUILD_DEFAULT = 0,   // full manifest in the background
    CG_PREBUILD_FULL,
    CG_PREBUILD_OPENING,
    CG_PREBUILD_OFF,
} CgPrebuildMode;

typedef struct CgCoreConfig {
    CgDevice device;
    CgMemMode mem_mode;
    // CG_MEM_IMPORT: host-pointer imports only, never placed maps (the A/B; placed maps are taken where the platform
    // keeps its write watch over them: macOS)
    int mem_no_placed;
    int depth_mode_zero;      // the game asked for NVN's 0..1 depth (DeviceSetDepthMode NEAR_IS_ZERO); else -1..1
    int window;               // present into io/window's window (cradleio/cio_window.h); 0: offscreen only
    int display_trace;        // opt into driver presentation feedback on a window
    int sync_pipelines;       // translate and build on the submitting thread instead of skipping draws (replays, shots)
    const char *cache_dir;    // shader and pipeline caches; NULL: none
    // Switches of the pass builder (gfx/core/README.md "Switches"); 0 keeps a rule on
    int no_target_merge;      // rule 1: every SetRenderTargets ends the pass
    int no_hoist;             // rule 2: every non-draw operation ends the pass
    int no_clear_load;        // rule 4: clears are recorded in the pass instead of becoming its load action
    int no_version;           // versions: a transfer whose bytes the open pass's draws read ends the pass
    int no_clear_fold;        // rule 9: a pass that only clears stays; its clears do not go to a later pass
    int no_handles;           // rule 6: NVN 2's texture handles are not read; a barrier ends a pass whose draws have them
    int no_narrow_barriers;   // back end: a full barrier after every transfer, not only between those whose bytes meet
    // ASTC on a device without it (gfx/core/README.md, "ASTC"): 0 Grapnel's policy (large textures re-encoded as BC3,
    // the rest RGBA8), 1 RGBA8 always, 3 or 7 the policy with BC3 or BC7; astc_all: every 2D texture re-encoded, not
    // only the large ones; no_astc_cache: no disk cache of the transcoded levels (<cache_dir>/astc)
    int astc, astc_all, no_astc_cache;
    // Pipelines instead of shader objects (gfx/core/pipeline.h): taken when the device has no VK_EXT_shader_object
    // (KosmicKrisp, MoltenVK); 1 takes them where it has them too (the A/B)
    int pipelines;
    // Geometry stages through the emulation (gfx/shader/README.md, "Geometry emulation"): taken when the device has no
    // geometry stages (KosmicKrisp, Metal); 1 takes it where it has them too (the A/B, the tests). no_geometry_emulation:
    // keep geometry emulation off even without native geometry stages (diagnosis / A/B).
    int geometry_emulation, no_geometry_emulation;
    // Stand-in pipelines (gfx/core/README.md, "Stand-in pipelines"): on the pipeline path of a device that keeps the
    // vertex layout in the key, a draw whose pipeline is being built draws with one made for its program and state
    // without the vertex layout, its vertex stage pulling the attributes. no_standins: those draws skip (the A/B);
    // standin_only: the real pipelines are never asked for and every such draw takes its stand-in (tests, diagnosis)
    int no_standins, standin_only;
    // The manifest and the offline prebuild (gfx/core/README.md, "Offline prebuild"): every program and draw state is
    // recorded in <cache_dir>/manifest.txt (no_manifest: not). An existing manifest is prebuilt in the background
    // at startup unless prebuild is CG_PREBUILD_OFF. OPENING limits replay to first uses before prebuild_until_ms.
    int no_manifest;
    int prebuild;   // CgPrebuildMode
    // Shader objects' binaries kept in <cache_dir>/shaders-<driver>/ and made again from them (gfx/core/README.md,
    // "Offline prebuild"). no_object_cache disables this and the compute store on that path without residency.
    int no_object_cache;
    // The descriptor pools' texture arrays: elements of each (0: 65536), at most the device's limit.
    // CG_VK_SHADER_BOUNDS reserves the last slot for its stand-in. Registrations past the guest limit are logged.
    uint32_t pool_textures;
    // Mesh draws (CG_REC_DRAW_MESH) go through VK_EXT_mesh_shader where the device has it. no_mesh_shaders: as if it had
    // not (the fallback: mesh draws are skipped and counted, logged once; the A/B and the tests)
    int no_mesh_shaders;
    // The guest page table (gfx/core/README.md, "Global memory"): non-zero enables the two-level 4 KiB page table
    // covering [0, 1 TiB) of guest GPU addresses, mapping every pool's pages to its device address (NVN 2's storage
    // buffers in graphics stages, pointers compute follows). 0: none (such reads give zeros)
    int guest_pages;
    int log_every;            // frames between the periodic counter lines (0: 60)
    // A frame dump: every pass of frame dump_frame (1 the first) leaves its colour attachments as
    // <dump_dir>/f<frame>-b<batch>-p<pass>-c<slot>.rgba (u32 width, u32 height, RGBA8 rows: 8-bit formats only)
    uint64_t dump_frame;
    const char *dump_dir;
    // CG_REC_UPSCALE's upscaler: CG_UPSCALER_AUTO NVIDIA DLSS through Streamline where sl.interposer.dll (NVIDIA-signed),
    // sl.dlss.dll and nvngx_dlss.dll are found and the GPU runs DLSS (Windows), else the filtered copy; OFF the filtered
    // copy always; DLSS the same as AUTO, with a log line saying why when DLSS cannot be had. Streamline is started
    // with the first core of the process that wants it, before its Vulkan instance (it must see the instance, the
    // device and the swapchain): the cores after it in the process are made through it too. upscaler_dir: the folder
    // of the DLLs (NULL: upscalers/streamline next to the executable when it has them, else the executable's folder)
    int upscaler;
    const char *upscaler_dir;
    uint64_t prebuild_until_ms;   // required and positive for CG_PREBUILD_OPENING; exclusive cutoff
    uint64_t written_span_gap_bytes;   // max gap between pools in one write-watch query; 0: per-pool queries
    int no_translation_cache;   // disable persistent SPIR-V and reflection caching
    int no_async_submit;         // this front end needs Vulkan submission before cg_core_submit returns
    uint64_t async_snapshot_bytes;   // MIRROR encode handoff budget in bytes (0: kit default)
    int no_draw_manifest;   // collect programs only; existing draw states still replay
} CgCoreConfig;
enum { CG_UPSCALER_AUTO = 0, CG_UPSCALER_OFF, CG_UPSCALER_DLSS };

typedef struct CgCore CgCore;

// NULL with *why set for an invalid configuration or when the device cannot be made
CgCore *cg_core_create(const CgCoreConfig *cfg, const CgCoreHost *host, const char **why);
void cg_core_destroy(CgCore *c);   // waits for the GPU; everything the core made goes

// Memory pool flags (cg_core_pool_add_flags):
//   CG_POOL_CPU_VISIBLE  - guest host memory backs [addr, addr + size) and is uploaded when written
//   CG_POOL_TEXTURE_ONLY - image/render-target-only pool (e.g. NVN COMPRESSIBLE + CPU_NO_ACCESS): never eagerly backed as a VkBuffer
//   CG_POOL_VIRTUAL      - a virtual pool (NVN VIRTUAL): no memory of its own; its pages are other pools' pages, mapped
//                          into it with cg_core_pool_map (gfx/core/README.md, "Virtual pools"). An address in a page
//                          not mapped is in no pool (as an address outside every pool)
//   CG_POOL_NO_CPU_WRITE - with CPU_VISIBLE: the guest does not write the pool after adding it (NVN CPU_NO_ACCESS):
//                          its bytes go up once, then the back end no longer asks which pages were written
//                          (MIRROR: a write-watch query of the whole pool every batch, the most of a batch's CPU time on
//                          Windows); bytes the host itself writes there still reach the GPU through cg_core_written
enum {
    CG_POOL_CPU_VISIBLE = 1u << 0,
    CG_POOL_TEXTURE_ONLY = 1u << 1,
    CG_POOL_VIRTUAL = 1u << 2,
    CG_POOL_NO_CPU_WRITE = 1u << 3,
};
// Memory pools: [addr, addr + size) is GPU memory; cpu_visible: guest memory at the same address the CPU writes
// (MIRROR: its pages are uploaded when written; IMPORT: the GPU works in those pages, which must stay mapped while the
// pool exists); otherwise GPU-only memory the core keeps device-local. 0 on failure. Removing a directly backed
// pool waits for submitted work before handing its guest pages back. A device copy can be retired asynchronously;
// wait on its fence before removal to receive pending writes into its guest pages.
int cg_core_pool_add(CgCore *c, uint64_t addr, uint64_t size, int cpu_visible);
int cg_core_pool_add_flags(CgCore *c, uint64_t addr, uint64_t size, uint32_t flags);
// The pool's memory made ready now, on the calling thread and without the front end's lock: an IMPORT pool's guest
// pages placed or imported (a placed map copies the bytes the pages hold now, so the game's next writes land in it).
// NULL when there is nothing to do ahead (other pools, other modes). Then cg_core_pool_add_prepared adds it, in command
// order with the rest, under the lock; a preparation the add finds no use for (a pool there already) is released. Only
// for a new pool's storage: preparing over a live pool's pages replaces its map.
void *cg_core_pool_prepare(CgCore *c, uint64_t addr, uint64_t size, uint32_t flags);
int cg_core_pool_add_prepared(CgCore *c, uint64_t addr, uint64_t size, uint32_t flags, void *prepared);
// Try registering a prefix of new CPU-visible pools with common flags in one transfer. Returns
// the number consumed (zero if unavailable). Register the remainder normally, in order.
size_t cg_core_pool_add_group(CgCore *c, const CgRange *ranges, size_t count, uint32_t flags);
// Under the submit lock: a submitted fence to wait for before removing this pool, or 0 for deferred removal.
uint64_t cg_core_pool_remove_fence(CgCore *c, uint64_t addr);
void cg_core_pool_remove(CgCore *c, uint64_t addr);
// The same, for a front end that knows no work submitted after fence (a cg_core_submit value) uses the pool, as NVN
// requires of a finalized pool. The backend also retains resources through its own submissions that can use them.
void cg_core_pool_remove_after(CgCore *c, uint64_t addr, uint64_t fence);
void cg_core_written(CgCore *c, uint64_t addr, uint64_t size);   // the host wrote these bytes of a pool
void cg_core_texels_written(CgCore *c, uint64_t addr, uint64_t size);   // texel stores already carry exact dirty marks
// The host is about to change the guest pages of [addr, addr + size) (commit, decommit, or protect): any spare pool
// or deferred retired import covering them is drained and released first. Any thread, any lock but the core's.
void cg_core_memory_changing(CgCore *c, uint64_t addr, uint64_t size);

// Virtual pools' page mappings (NVN's MemoryPoolMapVirtual; gfx/core/README.md, "Virtual pools"): from the call on,
// GPU addresses [vaddr, vaddr + size) of a virtual pool reach [paddr, paddr + size) of another pool (paddr 0: the pages
// are unmapped), for every command submitted after it, the texture entries registered over them and the guest page
// table. Addresses and sizes in whole 4 KiB pages (NVN maps 64 KiB ones). Applied in order; 0 when one is not
// inside a virtual pool or not page-aligned, and then none is applied. Removing a pool unmaps the pages mapped to it.
typedef struct CgPoolMapping { uint64_t vaddr, paddr, size; } CgPoolMapping;
int cg_core_pool_map(CgCore *c, const CgPoolMapping *m, int n);
// The address the GPU reaches for [addr, addr + size): in a virtual pool's mapped pages, the other pool's address when
// the whole range maps to one contiguous run of it; addr otherwise. Any thread.
uint64_t cg_core_pool_resolve(CgCore *c, uint64_t addr, uint64_t size);
#ifdef __PROSPERO__
// Write guest-backed texels through a virtual image's mappings. The caller holds submit ordering.
int cg_core_write_virtual_image(CgCore *c, const CgImage *img, const CgView *view, const CgRegion *r,
                                const uint8_t *src, uint64_t row_bytes, uint64_t img_bytes);
#endif

// The descriptor pools (gfx/core/README.md, "Descriptor pools"): NVN's texture and sampler pools, by id, mirrored into
// the back end's pool arrays as they are registered (patched per entry). A stage indexes them with the handle it loads
// (texture id the low 20 bits, sampler id the next 12). img NULL: the entry goes
void cg_core_texture(CgCore *c, uint32_t id, const CgImage *img, const CgView *view);
void cg_core_sampler(CgCore *c, uint32_t id, const CgSampler *s);

// Programs: the stages' control sections and code (copied: the front end may free them after the call). Translation
// runs in the background; a draw whose program is not ready is skipped and counted. Returns the program's id.
typedef struct CgStageCode { uint32_t stage; const uint8_t *control; const uint8_t *code; uint32_t code_size, control_size; } CgStageCode;
uint32_t cg_core_program(CgCore *c, const CgStageCode *stages, int n);
void cg_core_program_release(CgCore *c, uint32_t program);

// NVN's depth mode (DeviceSetDepthMode): programs added after the call are translated for it
void cg_core_depth_mode(CgCore *c, int near_is_zero);

// Consumes the recordings in order as one batch and returns its fence value. The caller can recycle the
// record bytes on return, even when issuing the encoded GPU commands is deferred.
uint64_t cg_core_submit(CgCore *c, const void *const *recs, const size_t *bytes, int n);
// Like cg_core_submit, with an optional producer timestamp on the platform's monotonic clock.
// Effects observable when the next submission completes. Diagnostic metadata only.
enum { CG_QUEUE_EVENT = 1, CG_QUEUE_REPORT = 2 };
void cg_core_queue_observers(CgCore *c, unsigned effects);
uint64_t cg_core_submit_at(CgCore *c, const void *const *recs, const size_t *bytes, int n, uint64_t admission_ns);
// Optional complete, ascending byte offsets of the transfer records in each recording.
// Each array has n entries. A recording with zero transfers may have a NULL offsets entry.
uint64_t cg_core_submit_at_hint(CgCore *c, const void *const *recs, const size_t *bytes, int n, uint64_t admission_ns,
                                const size_t *const *transfer_offsets, const size_t *transfer_counts);
// A nonzero ticket can fail individually, even if a later ticket completes. Zero asks about terminal failure.
int cg_core_fence_failed(CgCore *c, uint64_t value);
#ifndef __PROSPERO__
// Legacy desktop recorder poll. Desktop IMPORT issues its submissions inline.
int cg_core_fence_issue_pending(CgCore *c, uint64_t value);
#endif
// Whether asynchronous submit profiling is enabled.
int cg_core_async_profile_enabled(void);
typedef enum CgCoreGuestTiming {
    CG_GUEST_SUBMIT, CG_GUEST_SYNC, CG_GUEST_READBACK, CG_GUEST_ACQUIRE, CG_SURFACE_ACQUIRE
} CgCoreGuestTiming;
void cg_core_guest_timing(CgCore *c, CgCoreGuestTiming kind, uint64_t elapsed_ns);
void cg_core_submit_returned(CgCore *c, uint64_t value);
void cg_core_effects_published(CgCore *c, uint64_t value);
// Latest observed successful ticket. Check an individual ticket for failure before treating it as complete.
uint64_t cg_core_fence_done(CgCore *c);
int cg_core_fence_wait(CgCore *c, uint64_t value, uint64_t timeout_ns);   // 1 reached
void cg_core_finish(CgCore *c);
int cg_core_finish_checked(CgCore *c);   // 1 when all submitted work is done
// The values of the report and timestamp records of the batch whose fence is given, in recording order, once that batch is
// done: up to max of them into out. Returns how many the batch had; 0 when it had none, or when they are not known
// (no device, or a batch whose results were dropped: the core keeps the last 256 batches'). Ask in fence order: asking
// for a batch drops the results of the batches before it (the same batch may be asked again). Any thread.
uint32_t cg_core_counter_results(CgCore *c, uint64_t fence, uint64_t *out, uint32_t max);
// The upscaler CG_REC_UPSCALE runs with ("DLSS"); NULL: none (the records are filtered copies)
const char *cg_core_upscaler(CgCore *c);
// That upscaler's input sizes for an output of out_w x out_h at NVN's DLSS method (0: half the output, 1: a third,
// 2: the same): the optimal width and height, the smallest, the largest. 0: no upscaler (sizes untouched)
int cg_core_upscale_sizes(CgCore *c, int method, uint32_t out_w, uint32_t out_h, uint32_t sizes[6]);

// Presents crop {x, y, w, h} of an image (a window texture) and ends the frame (the periodic log line counts frames)
void cg_core_present(CgCore *c, const CgImage *img, const int crop[4]);
// Optional, before cg_core_present: the waits of the next present (the window's previous present done, its next
// swapchain image: the display's pace), so that cg_core_present only records and submits. Unlike the other calls it
// may run while another thread drives the core (a front end makes it outside the lock its submits take, which then
// do not wait for the display); calls to it and cg_core_present must not overlap one another. Without it
// cg_core_present makes the waits itself.
void cg_core_present_acquire(CgCore *c);
// Optional wall-clock breakdown, in ns. Start with zeroes and pass the same accumulator to both calls.
typedef struct {
    uint64_t prior_blit_ns, acquire_image_ns, queue_present_ns;
    uint64_t present_id, queue_ns;
    uint32_t swapchain_generation;
    int timings_only;  // skip display-feedback registration
    uint64_t submit_drain_ns;
} CgCorePresentTiming;
void cg_core_present_acquire_timed(CgCore *c, CgCorePresentTiming *timing);
void cg_core_present_timed(CgCore *c, const CgImage *img, const int crop[4], CgCorePresentTiming *timing);
// Host monotonic target and front-end frame number for display tracing.
typedef struct {
    uint64_t target_ns, frame;
} CgCorePresentRequest;
void cg_core_present_requested(CgCore *c, const CgImage *img, const int crop[4],
                               const CgCorePresentRequest *request, CgCorePresentTiming *timing);
// Poll optional display feedback. Serialize with swapchain acquire, present and teardown.
void cg_core_present_feedback(CgCore *c);
// The CPU is about to read [addr, addr + size) of a CPU-visible pool (NVN's MemoryPoolInvalidateMappedRange, a
// capture's start): merge pending buffer transfers and write back GPU-written colour images of known layout,
// waiting for the applicable GPU work first. Returns 1 on success or when there is no work, 0 on failure.
int cg_core_write_back(CgCore *c, uint64_t addr, uint64_t size);
// Possible overlap with imported memory, on any thread.
int cg_core_may_access_import(CgCore *c, uint64_t addr, uint64_t size);
// Pin an immutable import snapshot across a CPU access that misses it. Release before taking submit ordering.
uint64_t cg_core_import_begin(CgCore *c);
void cg_core_import_end(CgCore *c, uint64_t epoch);
enum { CG_IMPORT_MASK_HIT = 1, CG_IMPORT_OVERLAP = 2 };
int cg_core_import_probe(CgCore *c, uint64_t epoch, uint64_t addr, uint64_t size);
// Wait before a kit-managed CPU access to imported memory. Hold submit ordering through the access.
// Returns zero if completion could not be established.
int cg_core_import_access_enabled(const CgCore *c);   // effective after backend startup
// Renderer-managed backing (image writeback or copied-buffer readback) needs submit ordering.
// Returns -1 when the backend requires the conservative access path.
int cg_core_import_copy_hazard(const CgCore *c, uint64_t addr, uint64_t size);
// Sample all hazard reasons: 1 for tracked image pages, 2 for coarse image coverage, 4 for buffer readback.
int cg_core_import_copy_hazard_detail(const CgCore *c, uint64_t addr, uint64_t size);
// Resolve renderer-owned contents for a guest-synchronized native copy. Under submit ordering.
void cg_core_import_copy_write_back(CgCore *c, uint64_t addr, uint64_t size, CgRange *owned);
int cg_core_import_cpu_access(CgCore *c, uint64_t addr, uint64_t size, int write);
// Whether the range may need an image write-back or an imported writer wait. Used before an implicit CPU read.
int cg_core_may_write_back(CgCore *c, uint64_t addr, uint64_t size);
// Whether explicit invalidation may need a write-back or readback, including work still being encoded. Any thread.
int cg_core_may_invalidate(CgCore *c, uint64_t addr, uint64_t size);

// Reads a region of an image (level 0 of the view's first layer, or the region's layers) back as tightly packed
// texels of its format, rows of row_bytes, images of img_bytes; waits for the GPU. 0 when the core has no such image
// (it was never drawn or uploaded) or no device: dst is then zeroed.
int cg_core_read_image(CgCore *c, const CgImage *img, const CgView *view, const CgRegion *r, uint8_t *dst,
                       uint64_t row_bytes, uint64_t img_bytes);

// A capture's start (gfx/cap README "What only the GPU holds"): every image the GPU drew or copied into, with the
// texels of the levels the GPU wrote (bits of levels), read back: fn once per image, levels in order, each level's
// layers (3D: slices) one after the other as tightly packed block rows. Waits for the GPU. Returns how many fn got;
// skipped: those left out (depth or stencil, multisample, 1D, ASTC kept transcoded, not read back). The bytes are
// valid during the call only.
typedef void (*CgCoreImageFn)(void *u, const CgImage *img, uint32_t levels, const uint8_t *texels, uint64_t n);
uint64_t cg_core_gpu_images(CgCore *c, CgCoreImageFn fn, void *u, uint64_t *skipped);
// Its replay: makes the image when it does not exist and puts those texels into those levels; the image then counts
// as drawn by the GPU there (its storage does not replace them), its other levels come from its storage as usual.
// 1 when done (0: no device, an image the device cannot make, or n is not the size cg_core_gpu_images gave).
int cg_core_restore_image(CgCore *c, const CgImage *img, uint32_t levels, const uint8_t *texels, uint64_t n);
// The same for the pools the CPU cannot see (cg_core_pool_add without CPU visibility): their bytes live in a copy on
// the device only, which GPU work fills (copies, compute stores) and no CPU write reaches. fn once per piece of at most
// 16 MiB of each such pool's copy: its storage address, the piece's offset in it, the bytes (valid during the call).
// Returns the bytes given. cg_core_pool_restore puts bytes back at [pool + offset, + n) of such a pool's copy (made
// when not yet); 1 when done.
typedef void (*CgCorePoolFn)(void *u, uint64_t pool, uint64_t offset, const uint8_t *bytes, uint64_t n);
uint64_t cg_core_gpu_pools(CgCore *c, CgCorePoolFn fn, void *u);
int cg_core_pool_restore(CgCore *c, uint64_t pool, uint64_t offset, const uint8_t *bytes, uint64_t n);

typedef struct CgCoreFrameStats {
    uint64_t frames, submits, records;
    uint64_t passes, draws, draws_skipped, clears_load, clears_in_pass, dispatches, transfers;
    uint64_t target_binds, target_merges, hoisted, splits_dep, splits_feedback, splits_barrier, splits_other;
    uint64_t load_bytes, store_bytes;              // attachment bytes loaded and stored by passes
    uint64_t stores_kept, store_kept_bytes;        // attachments loaded and not written: not stored (STORE_OP_NONE)
    uint64_t upload_bytes, upload_pages, texture_uploads, texture_upload_bytes;
    uint64_t pipelines_ready, pipelines_pending, shaders_failed, range_merges;
    uint64_t gpu_ns;                               // GPU time of the frame's submissions, 0 unknown
    uint64_t gpu_gap_ns, gpu_batch_gap_ns;         // of the interval between those submissions' parts, the GPU's idle
                                                   // within one submission and over a submission boundary: a frame
                                                   // whose GPU idles waited for the recorder
    uint64_t gpu_gaps, gpu_batch_gaps;             // part boundaries each was measured over
    uint64_t versions, version_draws, version_writebacks, version_bytes;   // transfers written as versions, draws
                                                   // bound to versions, extents copied back, bytes copied for them
    uint64_t version_grows;                        // extents grown for a read across their edge
    uint64_t version_full;                         // versions refused: the batch's scratch window was full
    uint64_t barriers, barriers_saved;             // full barriers between items, and those narrow barriers left out
    uint64_t index_bounds;                         // indexed draws whose vertex reads were bounded by their indices
    uint64_t astc_uploads;                         // ASTC levels transcoded on upload (a device without ASTC)
    uint64_t astc_bc_uploads, astc_cache_hits, astc_cache_misses;   // of those: re-encoded as BC; levels the disk cache
                                                   // held (not transcoded); levels transcoded and written to it
    uint64_t astc_upload_ns;                       // CPU time recording ASTC uploads (hashing, cache reads, commands)
    uint64_t pipeline_waits, pipeline_wait_ns;     // the pipeline path: draws skipped for a pipeline being built; time
                                                   // the drawing thread spent getting pipelines (building them, sync)
    uint64_t gs_draws, gs_primitives, gs_skipped;  // the geometry emulation: draws made through it, their input
                                                   // primitives, and draws it does not make yet (counted as skipped)
    uint64_t gs_batched;                           // of gs_draws: those whose vertex stores and dispatch were made before
                                                   // their pass began, the pass unbroken (CG_VK_GS_BATCH)
    uint64_t standin_draws;                        // the pipeline path: draws a stand-in pipeline drew
    uint64_t readbacks_dropped;                    // GPU buffer writes into CPU-visible copies (MIRROR) that never reach
                                                   // the guest pages: no buffer for the pool, no staging bytes
    uint64_t alloc_retries_skipped;                // pool copies and images not tried again: they failed and no memory
                                                   // was freed since
    uint64_t mesh_draws, mesh_skipped;             // mesh draws (CG_REC_DRAW_MESH) made, and those not made (no mesh
                                                   // shaders on the device, no mesh stage, ...; in draws_skipped too)
    uint64_t handle_draws, handle_unknown;         // draws reading textures through NVN 2's handles: the pass builder
                                                   // read all of them from the uniform bytes, or not (rule 6)
    uint64_t clears_folded;                        // clears of clear-only passes made a later pass's load action (rule 9)
} CgCoreFrameStats;
// The counters of the last whole frame (between the last two presents), and the totals since creation
void cg_core_stats(CgCore *c, CgCoreFrameStats *last, CgCoreFrameStats *total);
const char *cg_core_device_name(CgCore *c);   // "" with no device

// The memory mode in effect (CgCoreConfig.mem_mode resolved for the device; AUTO with no device) and the pools by how
// they reach the GPU
typedef struct CgCoreMemInfo {
    CgMemMode mode;
    uint64_t pools_copied;     // a device-local copy (MIRROR, the GPU-only pools, an IMPORT pool that could not be imported)
    uint64_t pools_imported;   // CPU-visible pools whose guest pages were imported (VK_EXT_external_memory_host)
    uint64_t pools_placed;     // CPU-visible pools whose guest pages were replaced by a placed map (VK_EXT_map_memory_placed)
    uint64_t pools_unbacked;   // pools with no buffer yet (a lazy copy not used yet, texture-only pools)
    uint64_t spares;           // removed pools kept for a pool made again over the same storage (IMPORT)
    uint64_t spare_hits, spare_dropped;   // pools that took one back; spares let go (aged, evicted, their pages changed)
} CgCoreMemInfo;
void cg_core_mem_info(CgCore *c, CgCoreMemInfo *out);
void cg_core_mirror_stats(CgCore *c, uint64_t *ranges, uint64_t *untracked);

// The prebuild (gfx/core/README.md, "Offline prebuild"): every program of a manifest (its stages from the stages folder
// beside it) translated for this core's device and built, then every draw state's pipelines (and stand-ins) as this
// device's draws would ask for them, so that the core's caches (its pipeline cache file, the driver's own disk cache)
// hold them; on a device with shader objects, the binaries they were compiled into (<cache_dir>/shaders-*/: a driver
// such as RADV keeps no disk cache of shader objects). wait 1: on this thread, the counts when it returns; 0: on a thread of its own (cg_core_prebuild_stats
// says how far it is). A program or pipeline whose build brought a process down (the fault tables in the cache dir)
// is not built again. 0 when the manifest cannot be read.
typedef struct CgCorePrebuildStats {
    uint64_t programs, programs_built, programs_failed, programs_faulted, programs_missing;   // missing: stage binaries
    uint64_t draws, pipelines_built, pipelines_failed, pipelines_faulted;   // the draw states, the pipelines they made
    uint64_t pipelines_cached, pipelines_compiled;   // of those built: the driver found them in its cache, compiled them
    uint64_t standins_built, standins_failed;
    // shader objects (a device with them): stages made from the binaries the core kept in its cache dir, compiled
    uint64_t objects_cached, objects_compiled;
    uint64_t skipped;      // draw states of programs that did not build, or a device without pipelines (shader objects)
    uint64_t ns;           // time it took
    int done;
    uint64_t translation_hits, translation_misses, translation_writes, translation_write_failures;
    uint64_t translation_variants_failed;  // CPU-only draw variants the translator refused
} CgCorePrebuildStats;
// Offline tool, before any submissions. Creates the bundled helper pipelines in the configured cache.
int cg_core_prebuild_builtins(CgCore *c);
int cg_core_prebuild(CgCore *c, const char *manifest_path, int wait, CgCorePrebuildStats *out);
void cg_core_prebuild_stats(CgCore *c, CgCorePrebuildStats *out);
// Save a Vulkan core's translation target for x_core_prebuild translate. Returns 0 on I/O error, without Vulkan,
// or when custom IR hooks would make the profile non-reproducible.
int cg_core_write_translation_profile(CgCore *c, const char *path);
// The core's cache dir name of this device and driver (the pipeline cache's and the fault tables'), "" with no device
const char *cg_core_device_id(CgCore *c);

// The core's Vulkan objects, for a component that works on the same device (io/media decodes video on its video
// decode queue). Handles as Vulkan's (VkInstance, VkPhysicalDevice, VkDevice, VkQueue), the loader's
// vkGetInstanceProcAddr. The graphics queue is shared: a submit to it goes between cg_core_queue_lock and
// cg_core_queue_unlock; the video queue is the caller's alone.
// video_family is UINT32_MAX when the device has no decode queue (or the extensions). 0 without a Vulkan device.
typedef struct CgCoreVulkan {
    void *instance, *physical_device, *device;
    void *get_instance_proc_addr;
    void *graphics_queue;
    uint32_t graphics_family;
    void *video_queue;
    uint32_t video_family;
    uint32_t api_version;
} CgCoreVulkan;
int cg_core_vulkan(CgCore *c, CgCoreVulkan *out);
void cg_core_queue_lock(CgCore *c);
void cg_core_queue_unlock(CgCore *c);

#ifdef __cplusplus
}
#endif

#endif
