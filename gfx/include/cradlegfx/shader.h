// SPDX-License-Identifier: GPL-3.0-or-later
// The shader translator (gfx/shader/, its README.md has the design): a game's precompiled shader stage (a control
// section and its code area: a graphics program header and the instructions, or bare compute code) to SPIR-V and its
// reflection. Both NVN generations: NVN 2 (Switch 2, Ampere SM86 code, read by a native front end) and NVN 1
// (Switch 1, Maxwell code, read by Eden's Maxwell front end); the control section says which. Eden's recompiler does
// the rest, as in Grapnel: its IR, its passes and sirit's SPIR-V.
//
// One stage at a time, with no draw state. What a translation depends on is, in full:
//   - the stage's bytes (CgShaderCode): their SHA-256 is the program's key (cg_shader_key), state independent;
//   - the host (CgShaderHost, set once with cg_shader_set_host): its hash is in cg_shader_stamp, with the
//     translator's version;
//   - the stage's link and fixed-function inputs (CgShaderStageInfo): zero is the default for every field;
//   - the answers (CgShaderAnswer) to the questions the translation asked about bound state.
// cg_shader_variant_key hashes the four. A renderer translates each program once with the defaults and no answers
// (the base variant, which is what an offline translation makes), reads the questions it asked
// (CgShaderReflection.questions), and only when the bound state answers one differently translates again with those
// answers, or derives the variant from the base SPIR-V by a rewrite (the integer inputs, outputs and images of
// Orbitals' gfx_spirv_io.c / gfx_spirv_img.c: the next milestone).
//
// Threads: any number of translations may run at once, each on its own thread. Nothing here is on the draw path:
// a translation allocates (its IR, its result); cg_shader_key and cg_shader_variant_key do not.
// Stack: a translation recurses as deep as a program's calls nest (each call is inlined) and its control flow is
// structured (Eden's goto elimination). Give the translating threads at least 2 MiB: every stage of the four measured
// sets (Ocarina of Time, Donkey Kong Bananza, Orbitals, Raging Loop; 86,580 stages) translated with 1 MiB
// (x_shader_tool --stack, 2026-11-29); a platform's default secondary thread (512 KiB on macOS) is not enough.
// Errors: nothing is thrown across this interface. The translator inside uses C++ exceptions; they are caught in
// cg_shader_translate and become a status and a reason. A stage is never reported translated when part of its code
// was not decoded: a code area that ends before the program does is CG_SHADER_TRUNCATED.
#ifndef CRADLEGFX_SHADER_H
#define CRADLEGFX_SHADER_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CG_SHADER_CONTROL_SIZE 0xd8   // an NVN 2 control section's bytes the key and the translation read
#define CG_SHADER_HEADER_SIZE 0x80    // the program header (SPH) an NVN 2 graphics stage's code area starts with
#define CG_SHADER_NVN1_CONTROL_SIZE 0x880   // an NVN 1 control section (SDK 10's are 0x850: their +0x20 says so)
#define CG_SHADER_KEY_SIZE 32

// ---- input

// NVN 2's stage numbers, as its control section has them (+0x56); an NVN 1 stage's comes from its code area
typedef enum CgShaderStage {
    CG_SHADER_VERTEX = 0,
    CG_SHADER_FRAGMENT = 1,
    CG_SHADER_GEOMETRY = 2,
    CG_SHADER_TESS_CONTROL = 3,
    CG_SHADER_TESS_EVAL = 4,
    CG_SHADER_COMPUTE = 5,
    CG_SHADER_TASK = 6,
    CG_SHADER_MESH = 7,
    CG_SHADER_STAGES = 8,
} CgShaderStage;

// A stage as the game hands it to the GPU
typedef struct CgShaderCode {
    // The control section, magic 0x98761234.
    //   NVN 2 (version 0xc9 at +4): code bytes +0x38, the program's own constants (c1) from +0x40 to +0x44 (the code
    //   area's end), stage +0x56, compute's workgroup +0x58, shared memory +0x64, local memory +0x68, its c0 layout
    //   +0xa9..+0xb6.
    //   NVN 1 (anything else at +4): c1 from +0x700 to +0x704 (the code area's end; the instructions end where c1
    //   starts), compute's workgroup +0x748, shared memory +0x754. Its local memory size is not read from it
    //   (CgShaderStageInfo.local_memory).
    const uint8_t *control;
    // The code area. NVN 2: the program header (graphics), instructions, c1. NVN 1: the 0x30-byte code header
    // (0x12345678 graphics, 0x12345679 compute), the 0x50-byte program header (graphics), instructions, c1; a compute
    // area may start at its instructions (no code header), as it is in GPU memory. An NVN 1 stage is read from here:
    // compute by its code header or the lack of one, a graphics stage by its program header's shader type.
    const uint8_t *code;
    uint32_t code_size;       // bytes readable at code; less than the control section's end is CG_SHADER_TRUNCATED
    uint32_t control_size;    // the control section's bytes as the shader file's stage record gives them. NVN 2: 0xd8,
                              // or 0xd0 for some of Bananza's; 0 is its own size (cg_shader_nvn2_control_size); at
                              // least 0xc0. NVN 1: 0 is its own length (+0x20 when 0x760..0x87f, else 0x880); 0x760..0x880
} CgShaderCode;

// An NVN 2 control section's size by its +0x30: 0xd0 (some of Bananza's), 0xd8, or larger (Ocarina of Time's and
// Orbitals': a table of code offsets from 0xe0 on, which nothing here reads, so at most CG_SHADER_CONTROL_SIZE). 0 or
// out of range is CG_SHADER_CONTROL_SIZE. A fixed 0xd8 read past a 0xd0 section into what follows it in the guest
// (often a relocated pointer), which made such a stage's key differ from run to run
static inline uint32_t cg_shader_nvn2_control_size(const uint8_t *control) {
    const uint32_t size = (uint32_t)control[0x30] | (uint32_t)control[0x31] << 8 | (uint32_t)control[0x32] << 16 |
                          (uint32_t)control[0x33] << 24;
    return size >= 0xc0 && size < CG_SHADER_CONTROL_SIZE ? size : CG_SHADER_CONTROL_SIZE;
}

// Vertex attribute and colour target types (CgShaderStageInfo): what the bound format makes the data
enum { CG_SHADER_TYPE_FLOAT = 0, CG_SHADER_TYPE_SINT, CG_SHADER_TYPE_UINT, CG_SHADER_TYPE_SSCALED, CG_SHADER_TYPE_USCALED,
       CG_SHADER_TYPE_DISABLED };
// Geometry input topologies
enum { CG_SHADER_POINTS = 0, CG_SHADER_LINES, CG_SHADER_LINES_ADJACENCY, CG_SHADER_TRIANGLES, CG_SHADER_TRIANGLES_ADJACENCY };
// Tessellation
enum { CG_SHADER_TESS_TRIANGLES = 0, CG_SHADER_TESS_ISOLINES, CG_SHADER_TESS_QUADS };
enum { CG_SHADER_SPACING_EQUAL = 0, CG_SHADER_SPACING_FRACTIONAL_ODD, CG_SHADER_SPACING_FRACTIONAL_EVEN };

// What a stage's translation needs from outside its own bytes, other than the answers. Zero is the default of every
// field and the base variant's value; each line says what the default means.
typedef struct CgShaderStageInfo {
    // vertex: each generic attribute's type (default float: the program reads raw bits, as the console does)
    uint8_t attribute_types[32];
    // fragment: each colour target's type (default float)
    uint8_t color_types[8];
    // fragment: generics the previous stage writes (bit i: generic i); 0: all of them. An input never written reads
    // (0, 0, 0, 1) when the bit is clear
    uint32_t previous_generics;
    // fragment after a mesh stage: generics it writes per primitive (its primitive map), and, when it draws points,
    // generics it never writes, which the point sprite's coordinate replaces
    uint32_t per_primitive_generics;
    uint32_t point_coord_generics;
    // fragment: the fixed-function alpha test, CompareFunction + 1 as NVN numbers it (0: none), and its reference
    uint8_t alpha_test;
    uint8_t early_fragment_tests;   // fragment: force early depth and stencil tests
    // fragment on a host with nan_guard: 1 guards only the float targets nan_guard_targets names (bit i: target i;
    // those a pipeline blends, where NVN's blender drops a NaN under a zero weight and Apple's stores it), 0 every
    // float target
    uint8_t nan_guard_masked;
    uint8_t nan_guard_targets;
    // last pre-rasterisation stage: depth from NVN's -1..1 to Vulkan's 0..1 (the renderer's depth mode)
    uint8_t depth_minus_one_to_one;
    uint8_t input_topology;        // geometry: CG_SHADER_POINTS...
    uint8_t tess_primitive;        // tessellation evaluation: CG_SHADER_TESS_*
    uint8_t tess_spacing;          // CG_SHADER_SPACING_*
    uint8_t tess_clockwise;
    // A geometry stage on a host without them (CgShaderHost.no_geometry_stages; gfx/shader/README.md, "Geometry
    // emulation", has the buffers and the draw). The vertex stage before it: 1 also stores its outputs to the emulation's
    // vertex buffer. The geometry stage: 0 the compute program when the host has no geometry stages (else the native
    // stage), 1 the compute program on any host, 2 the vertex stage that draws what the compute program wrote
    uint8_t geometry_emulation;
    float point_size;              // last pre-rasterisation stage that writes no point size: this one (0: 1.0).
                                   // Negative: none written (a stage another one follows: MoltenVK reads a vertex
                                   // stage's outputs wrong for the tessellation control stage when it writes one)
    float alpha_reference;
    // task / mesh: the other stage of the pair's control section (NULL: a mesh stage without a task stage)
    const uint8_t *task_control;   // a mesh stage's task stage
    const uint8_t *mesh_control;   // a task stage's mesh stage
    // mesh: the program header of the header-only stage bound with it, whose output map names the per-primitive
    // outputs (CG_SHADER_HEADER_SIZE bytes; NULL: none)
    const uint8_t *primitive_header;
    // NVN 1 compute: local memory bytes a thread (where its control section keeps them is not known). 0: none; a stage
    // that uses local memory without it is CG_SHADER_UNSUPPORTED rather than reading zeros
    uint32_t local_memory;
    // vertex: 1 reads the generic attributes from storage buffers by gl_VertexIndex / gl_InstanceIndex and a per-draw
    // layout block instead of vertex input (vertex pulling: one pipeline for any vertex layout; gfx/shader/README.md,
    // "Vertex pulling", has what to bind). Other stages ignore it
    uint8_t vertex_pulling;
    uint8_t pad2_[3];
} CgShaderStageInfo;

// Vertex pulling's format word (the layout block's first word of an attribute; cg_shader_vertex_format makes it from
// an NVN format): bits 0-3 the component size, 4-7 the type, 8-10 the components (1-4), 12 B and R swapped. 0: no
// attribute, read as (0, 0, 0, 1.0)
enum { CG_SHADER_VFMT_8 = 1, CG_SHADER_VFMT_16 = 2, CG_SHADER_VFMT_32 = 3, CG_SHADER_VFMT_10_10_10_2 = 4,
       CG_SHADER_VFMT_11_11_10 = 5 };
enum { CG_SHADER_VFMT_FLOAT = 0, CG_SHADER_VFMT_UNORM = 1, CG_SHADER_VFMT_SNORM = 2, CG_SHADER_VFMT_UINT = 3,
       CG_SHADER_VFMT_SINT = 4, CG_SHADER_VFMT_USCALED = 5, CG_SHADER_VFMT_SSCALED = 6 };
#define CG_SHADER_VFMT(size, type, components, bgra) \
    ((uint32_t)(size) | (uint32_t)(type) << 4 | (uint32_t)(components) << 8 | ((bgra) ? 1u << 12 : 0u))

// What the GPU can do: set once, before the first translation (cg_shader_set_host). Zero is a device with none of the
// optional features below, 32 lanes and SPIR-V 1.6.
typedef struct CgShaderHost {
    uint32_t spirv_version;        // 0x00010600 when 0
    uint32_t subgroup_size;        // the host's largest subgroup (32 when 0); larger: the warp operations' long path
    uint32_t pinned_stages;        // stages (bit CgShaderStage) the renderer runs with exactly 32 lanes
                                   // (requiredSubgroupSize): those keep the short path
    uint32_t storage_alignment;    // minStorageBufferOffsetAlignment (16 when less)
    uint8_t float16, int8, int16, float64;
    uint8_t float32_atomic_add;    // VK_EXT_shader_atomic_float's add
    uint8_t storage_image_nonuniform, uniform_texel_nonuniform, storage_texel_nonuniform;   // descriptor indexing
    uint8_t handle_tables;         // handles read from a table become descriptor arrays (sampled-image nonuniform
                                   // indexing and 256 sampled images a stage)
    uint8_t broken_fragment_shuffle;   // AMD's proprietary driver and RADV: fragment shuffles through broadcasts
    uint8_t gather_subpixel_offset;    // AMD and Intel: gathers nudged by 1/512 of a texel
    uint8_t cooperative_matrix;    // HMMA as VK_KHR_cooperative_matrix (its layout as mma_order_* says); else expanded
    // Translation fixes that were per-vendor switches in Grapnel (vk_vendor.h); all off when 0
    uint8_t nan_guard;             // float colour outputs carry no NaN or infinity
    uint8_t position_invariant;    // gl_Position Invariant (AMD's depth-equal passes)
    uint8_t fetch_bounds;          // out-of-bounds texel fetches answer zero, as NVIDIA's GPUs do
    uint8_t fetch_bounds_buffers;  // and texel buffers' (without robustBufferAccess2)
    uint8_t nan_bits;              // isnan on the bits (AMD's older Windows compiler)
    uint8_t global_table_loop;     // storage buffer tables searched in a loop (Intel's Mesa compiler)
    uint8_t access_diagnostics;    // Enabled stage families: compute 1, fragment 2, other graphics 4.
    uint8_t access_bounds;         // Emit optional storage, descriptor and address checks.
    uint8_t no_guest_pages;       // The Vulkan device does not have shader buffer device addresses.
    // Where the console's HMMA.16816.F16 fragment elements are in the host's cooperative matrices (16x16 A, 16x8 B,
    // 16x8 accumulator of f16 on the subgroup): element e of the console's fragment (two a register, low half first,
    // PTX mma.m16n8k16's layout) is the host's element mma_order_x[e] of the same lane. Only read when
    // mma_order_given; cg_shader_mma_probe measures it. Not given: the identity, which no measured GPU has, so a host
    // with cooperative_matrix should give it (else HMMA's results are the elements in the wrong places)
    uint8_t mma_order_given;
    uint8_t mma_order_a[8], mma_order_b[4], mma_order_c[4];
    // GLSL's Fma without NoContraction rounds once on this host (NVIDIA's and lavapipe's do; Vulkan does not promise
    // it): a directed rounding's product error is then one instruction instead of Dekker's twenty
    uint8_t fused_fma;
    // FADD / FMUL / FFMA .RZ / .RM / .RP rounded to nearest as the host rounds, not stepped to the console's result: a
    // faster, inexact choice for comparison (0, the default: exact)
    uint8_t host_rounding;
    // Descriptor pools (the core's binding model, gfx/core/README.md "Descriptor pools"): every texture, sampler,
    // storage image and texel buffer is an element of a large array in descriptor set CG_SHADER_POOL_SET, indexed by
    // the handle the stage loads at run time from its bank (texture id the low 20 bits, sampler id the next 12),
    // instead of a descriptor of its own in set 0. 0, the default: one descriptor in set 0 per handle, as before
    uint8_t texture_pools;
    // Optional device features the console's rarer instructions need; 0 (not available) refuses them with a reason
    uint8_t fragment_barycentric;   // VK_KHR_fragment_shader_barycentric's fragmentShaderBarycentric: LDTRAM (a
                                    // vertex's attribute, not interpolated) as PerVertexKHR inputs
    uint8_t shared_int64_atomics;   // VK_KHR_workgroup_memory_explicit_layout's workgroupMemoryExplicitLayout and
                                    // shaderSharedInt64Atomics: ATOMS .64 (shared memory as 64-bit words where a
                                    // program needs them)
    uint8_t image_int64_atomics;    // VK_EXT_shader_image_atomic_int64's shaderImageInt64Atomics: SUATOM / SURED .64
                                    // on R64UI images (CG_SHADER_FMT_R64_UINT; the format's storage image atomics)
    // The host has no geometry stages (KosmicKrisp, Metal): a geometry stage translates as a compute program and a vertex
    // stage (CgShaderStageInfo.geometry_emulation). 0, the default, is a host with them, as before this field
    uint8_t no_geometry_stages;
    // Float controls the device lacks (VkPhysicalDeviceVulkan12Properties' shaderDenormFlushToZeroFloat32 and the
    // rest): a stage then gets no such execution mode. KosmicKrisp has no denorm flush or preserve, and Mesa turns a
    // flushing stage's float moves into fcanonicalize, which its Metal back end cannot write (Orbitals' stages failed
    // to build). 0, the default: every mode, as before these fields
    uint8_t no_denorm_flush32, no_denorm_preserve32, no_signed_zero16, no_signed_zero32;
    // Storage buffers a stage may have (the device's maxPerStageDescriptorStorageBuffers; 0: the translator's 64). With
    // texture_pools, a stage whose global accesses the translation cannot trace to a buffer also gets every other
    // {address, size} entry of a bank table that holds a traced one (16 bytes an entry, up to the bank's used size)
    // as a candidate binding, within this many (CgShaderReflection.storage_table_cut counts those left out)
    uint32_t max_storage_buffers;
    // Device texel gather offset range (VkPhysicalDeviceLimits' minTexelGatherOffset / maxTexelGatherOffset).
    // (0, 0): full 6-bit range -32..31; narrower (Metal: -8..7): runtime and out-of-range gather offsets are
    // lowered to coordinate shifts by offset / textureSize(level 0)
    int16_t min_gather_offset, max_gather_offset;
} CgShaderHost;
// Where a stage's push constants hold the guest page table's root (L1) device address (a u64; 0 disables lookups, the
// block's other words are zero). Two-level 4 KiB page table covering [0, 1 TiB): L1 has 262,144 u64 entries (2 MiB,
// indexed by addr >> 22), each a device address of an L2 table of 1,024 u64 entries (8 KiB, indexed by (addr >> 12) &
// 0x3ff) holding each mapped 4 KiB page's device address (0: unmapped, read as zeros)
#define CG_SHADER_PUSH_GUEST_PAGES 48u
#define CG_SHADER_PUSH_POOL_LIMIT 88u       // Exclusive guest index limit; the slot at the limit is a stand-in.
#define CG_SHADER_PUSH_ACCESS_LOG 96u       // Buffer address, program id, pass index (16 bytes).
#define CG_SHADER_ACCESS_KINDS 4u
#define CG_SHADER_ACCESS_CAP 4096u          // The per-batch miss counter stops sampling above this threshold.

// The pools' descriptor set (CgShaderHost.texture_pools): one runtime array per binding, every element written by the
// renderer (a stand-in where nothing is registered). Sampled images and storage images have a binding per view type,
// each holding every texture as that view type where it can be one (CG_SHADER_POOL_VIEW_*, storage images the first
// five); texel buffers and storage texel buffers one each. A stage reads element (handle & 0xfffff) of a texture or
// image array and element (handle >> 20) of the samplers.
enum {
    CG_SHADER_POOL_SET = 1,
    CG_SHADER_POOL_SAMPLERS = 0,         // VK_DESCRIPTOR_TYPE_SAMPLER, 4096 (NVN's 12-bit sampler id)
    CG_SHADER_POOL_SAMPLED = 1,          // + CG_SHADER_POOL_VIEW_*: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE
    CG_SHADER_POOL_TEXEL = 10,           // VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER
    CG_SHADER_POOL_STORAGE = 11,         // + CG_SHADER_POOL_VIEW_1D .. _3D: VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
    CG_SHADER_POOL_STORAGE_TEXEL = 16,   // VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER
    CG_SHADER_POOL_TEXEL_CLASS = 17,     // R32_UINT view whose size encodes the sampled and storage classes
    CG_SHADER_POOL_BINDINGS = 18,
};
// The texel class view has one element more than the tag. The low two bits hold the sampled class
// (0 float, 1 signed, 2 unsigned). The next two hold the storage class (0 unbound, otherwise 1 + sampled class).
enum { CG_SHADER_TEXEL_CLASS_SHIFT = 2, CG_SHADER_TEXEL_CLASS_VIEWS = 16 };

enum { CG_SHADER_POOL_VIEW_1D = 0, CG_SHADER_POOL_VIEW_1D_ARRAY, CG_SHADER_POOL_VIEW_2D, CG_SHADER_POOL_VIEW_2D_ARRAY,
       CG_SHADER_POOL_VIEW_3D, CG_SHADER_POOL_VIEW_CUBE, CG_SHADER_POOL_VIEW_CUBE_ARRAY, CG_SHADER_POOL_VIEW_2D_MS,
       CG_SHADER_POOL_VIEW_2D_MS_ARRAY, CG_SHADER_POOL_VIEWS };
#define CG_SHADER_POOL_UNKNOWN_BANK 0xfd   // a pooled handle the translation could not trace to a bank word

// A question the translation asks about bound state, and its answer
typedef enum CgShaderQuestion {
    CG_SHADER_Q_TEXTURE_TYPE = 1,    // the texture whose handle is at (bank, offset): CG_SHADER_TEX_* (default 2D)
    CG_SHADER_Q_TEXTURE_INTEGER,     // whether its format is an integer one (default 0)
    CG_SHADER_Q_TEXTURE_FORMAT,      // its format as Eden's TexturePixelFormat numbers it (default 0); asked only of a
                                     // host that cannot read storage images without a format, which this one can
    CG_SHADER_Q_STORAGE_POINTER,     // whether the 8 bytes at (bank, offset) are a buffer's GPU address (default: an
                                     // entry of the compute c0 buffer tables, which the control section lays out; no
                                     // for anything in a graphics stage's banks)
    CG_SHADER_Q_CBUF_WORD,           // the word at (bank, offset), for a jump table outside c1 (default 0)
    CG_SHADER_Q_TEXEL_TYPE,         // sampled buffer at (bank, offset): CG_SHADER_TYPE_FLOAT, _SINT or _UINT
} CgShaderQuestion;
// Texture types (CG_SHADER_Q_TEXTURE_TYPE, CgShaderResource.type)
enum { CG_SHADER_TEX_1D = 0, CG_SHADER_TEX_1D_ARRAY, CG_SHADER_TEX_2D, CG_SHADER_TEX_2D_ARRAY, CG_SHADER_TEX_3D,
       CG_SHADER_TEX_CUBE, CG_SHADER_TEX_CUBE_ARRAY, CG_SHADER_TEX_BUFFER, CG_SHADER_TEX_2D_RECT };

typedef struct CgShaderAnswer {
    uint8_t question;   // CgShaderQuestion
    uint8_t bank;       // constant buffer
    uint16_t pad_;
    uint32_t offset;    // byte offset in it
    uint32_t value;
} CgShaderAnswer;

// Optional, per process: game-specific IR passes and policies (gfx/shader/README.md lists the ones carried over from
// Grapnel, which a runtime installs: cg_shader_hooks_grapnel). Called on the translating thread.
typedef struct CgShaderHookInfo {
    const uint8_t *key;          // the stage's SHA-256 key
    uint64_t fnv_key;            // FNV-1a 64 of the same bytes: Grapnel's code key and DKB's stage name (DKB_SHADER_DUMP),
                                 // which their key lists use
    CgShaderStage stage;
    uint8_t scene_tone_fit;      // fragment: the code holds the five constants of the ACES fit (Grapnel's scene_fit)
    uint8_t cooperative_matrix;  // the stage multiplies matrices (HMMA)
} CgShaderHookInfo;
typedef struct CgShaderHooks {
    void *user;
    // After the IR is built and optimised, before the SPIR-V. program is a Shader::IR::Program * (C++ only).
    // Return 0 to refuse the stage (CG_SHADER_REFUSED, reason the hook's text in *why).
    int (*ir)(void *user, const CgShaderHookInfo *info, void *program, const char **why);
} CgShaderHooks;

// ---- output

typedef enum CgShaderStatus {
    CG_SHADER_OK = 0,
    CG_SHADER_HEADER_ONLY,       // a graphics header and no code (NVN 2's per-primitive output map of a mesh
                                 // program): reflection only, no SPIR-V
    CG_SHADER_FORMAT,            // not an NVN control section, sizes out of range, or an NVN 1 area with no stage
    CG_SHADER_TRUNCATED,         // the code area ends before the program does
    CG_SHADER_LOWER_FAILED,      // (no longer given: the Ampere lowering is gone; kept for the numbering)
    CG_SHADER_TRANSLATE_FAILED,  // a front end (an instruction or form it does not take), the IR or a pass
    CG_SHADER_EMIT_FAILED,       // the SPIR-V back end
    CG_SHADER_UNSUPPORTED,       // needs what the host lacks (16-bit floats for a network), or a stage input missing
    CG_SHADER_REFUSED,           // a hook refused it
    CG_SHADER_INVALID,           // an argument breaks the contract
} CgShaderStatus;

typedef enum CgShaderResourceKind {
    CG_SHADER_RES_UNIFORM = 0,   // a constant buffer: bank
    CG_SHADER_RES_STORAGE,       // a storage buffer: its address and size at (bank, offset)
    CG_SHADER_RES_TEXEL,         // a texel buffer read through a texture handle at (bank, offset)
    CG_SHADER_RES_IMAGE_BUFFER,  // an image buffer through an image handle
    CG_SHADER_RES_TEXTURE,       // a combined image and sampler through a texture handle
    CG_SHADER_RES_IMAGE,         // a storage image through an image handle
} CgShaderResourceKind;

enum {   // CgShaderResource.flags
    CG_SHADER_RES_WRITTEN = 1,
    CG_SHADER_RES_READ = 2,
    CG_SHADER_RES_INTEGER = 4,      // textures and images: read or written as integers
    CG_SHADER_RES_DEPTH = 8,        // a depth comparison
    CG_SHADER_RES_MULTISAMPLE = 16,
    CG_SHADER_RES_SECONDARY = 32,   // the handle is two words ORed: (bank, offset) << shift | (bank2, offset2) << shift2
    CG_SHADER_RES_TYPE_FIXED = 64,  // the type is the instruction's own; no answer about the bound texture set it
    CG_SHADER_RES_PER_DRAW = 128,   // the handle is computed per draw (handle_program)
};

typedef struct CgShaderResource {
    uint8_t kind;          // CgShaderResourceKind
    uint8_t type;          // textures, images: CG_SHADER_TEX_*
    uint8_t format;        // images: CG_SHADER_FMT_* (0 typeless)
    uint8_t flags;         // CG_SHADER_RES_*
    uint32_t binding;      // descriptor set 0
    uint32_t count;        // array length (1: one descriptor)
    uint8_t bank, bank2;   // the constant buffer of the handle or address; uniform buffers: the bank itself
    uint8_t shift, shift2;
    uint32_t offset, offset2;
    uint32_t size_shift;   // log2 of the stride between array elements' handles
    int32_t handle_program;   // CG_SHADER_RES_PER_DRAW: its index in handle_programs; -1 otherwise
} CgShaderResource;

// Image formats (CgShaderResource.format, CG_SHADER_Q_TEXTURE_FORMAT): Eden's ImageFormat
enum { CG_SHADER_FMT_TYPELESS = 0, CG_SHADER_FMT_R8_UINT, CG_SHADER_FMT_R8_SINT, CG_SHADER_FMT_R16_UINT,
       CG_SHADER_FMT_R16_SINT, CG_SHADER_FMT_R32_UINT, CG_SHADER_FMT_R32G32_UINT, CG_SHADER_FMT_R32G32B32A32_UINT,
       CG_SHADER_FMT_R64_UINT };   // (R64_UINT: a 64-bit atomic's image, R64ui; CgShaderHost.image_int64_atomics)

enum {   // CgShaderReflection.builtins: what the stage reads (r) or writes (w) of the fixed varyings
    CG_SHADER_BI_POSITION = 1u << 0,       // w (r in fragment: FragCoord)
    CG_SHADER_BI_POINT_SIZE = 1u << 1,     // w
    CG_SHADER_BI_LAYER = 1u << 2,          // w
    CG_SHADER_BI_VIEWPORT = 1u << 3,       // w
    CG_SHADER_BI_CLIP = 1u << 4,           // w: clip distances (clip_distances names them)
    CG_SHADER_BI_FRAG_DEPTH = 1u << 5,     // w
    CG_SHADER_BI_SAMPLE_MASK = 1u << 6,    // w
    CG_SHADER_BI_VERTEX_ID = 1u << 7,      // r
    CG_SHADER_BI_INSTANCE_ID = 1u << 8,    // r
    CG_SHADER_BI_BASE_VERTEX = 1u << 9,    // r: from c0 +0x640 (NVN's draw macros)
    CG_SHADER_BI_BASE_INSTANCE = 1u << 10, // r: c0 +0x644
    CG_SHADER_BI_DRAW_ID = 1u << 11,       // r: c0 +0x648
    CG_SHADER_BI_FRONT_FACING = 1u << 12,  // r
    CG_SHADER_BI_SAMPLE_ID = 1u << 13,     // r
    CG_SHADER_BI_TESS_LEVELS = 1u << 14,   // w
    CG_SHADER_BI_PRIMITIVE_ID = 1u << 15,  // r
    CG_SHADER_BI_INVOCATION_ID = 1u << 16, // r
};
enum {   // CgShaderReflection.features: what the SPIR-V needs of the device (beyond Vulkan 1.3's core)
    CG_SHADER_F_FLOAT16 = 1u << 0, CG_SHADER_F_FLOAT64 = 1u << 1, CG_SHADER_F_INT8 = 1u << 2, CG_SHADER_F_INT16 = 1u << 3,
    CG_SHADER_F_INT64 = 1u << 4, CG_SHADER_F_INT64_ATOMICS = 1u << 5, CG_SHADER_F_FLOAT_ATOMIC_ADD = 1u << 6,
    CG_SHADER_F_DEMOTE = 1u << 7, CG_SHADER_F_SUBGROUP = 1u << 8, CG_SHADER_F_COOPERATIVE_MATRIX = 1u << 9,
    CG_SHADER_F_TYPELESS_IMAGE_READ = 1u << 10, CG_SHADER_F_TYPELESS_IMAGE_WRITE = 1u << 11,
    CG_SHADER_F_SPARSE = 1u << 12, CG_SHADER_F_GLOBAL_MEMORY = 1u << 13,   // physical storage buffer pointers
    CG_SHADER_F_LOCAL_MEMORY = 1u << 14, CG_SHADER_F_DERIVATIVES = 1u << 15,
};

typedef struct CgShaderReflection {
    CgShaderStage stage;
    uint8_t key[CG_SHADER_KEY_SIZE];   // cg_shader_key of the stage
    uint64_t fnv_key;                  // the FNV-1a 64 key of Grapnel and DKB (CgShaderHookInfo)
    uint32_t workgroup[3];             // compute, task, mesh
    uint32_t shared_memory, local_memory;   // bytes
    uint32_t native_bytes;             // code the front end decoded (the end of the last reachable instruction)
    uint32_t builtins;                 // CG_SHADER_BI_*
    uint32_t features;                 // CG_SHADER_F_*
    uint32_t clip_distances;           // mask
    // generic varyings: bit i is generic i (vertex input i: attribute i); components: 4 bits a generic, xyzw
    uint32_t inputs, outputs;
    uint8_t input_components[32], output_components[32];
    uint8_t interpolation[32];         // fragment inputs: 0 smooth, 1 flat, 2 noperspective
    uint8_t color_outputs;             // fragment: targets written (bit i)
    uint8_t color_components[8];       // and their components (4 bits)
    uint8_t uses_discard;
    uint8_t mesh_topology;             // mesh: 0 points, 1 lines, 4 triangles (GL's numbers)
    uint32_t mesh_max_vertices, mesh_max_primitives, task_payload_bytes;
    uint32_t geometry_output, geometry_max_vertices, geometry_invocations;   // geometry: from its header
    uint32_t constant_buffers;         // banks read (bit i: c[i])
    uint32_t constant_buffer_sizes[18];   // bytes read of each
    const CgShaderResource *resources; // in binding order
    uint32_t resource_count;
    uint32_t bindings;                 // bindings the stage uses in set 0: 0 .. bindings - 1
    uint32_t push_constant_bytes;
    // Per-draw texture handles (CG_SHADER_RES_PER_DRAW): stack programs over constant and storage buffer words, Eden's
    // EvaluateHandleProgram form; handle_programs[i] is words, its length handle_program_sizes[i]
    const uint32_t *const *handle_programs;
    const uint32_t *handle_program_sizes;
    uint32_t handle_program_count;
    // The questions the translation asked, each once, with the answer it used: the given one or the default
    const CgShaderAnswer *questions;
    uint32_t question_count;
    // Geometry emulation (CgShaderStageInfo.geometry_emulation; gfx/shader/README.md): the compute program and the vertex
    // stage that draws its output give these; 0 elsewhere
    uint32_t emulation_input_vertices;    // vertices an input primitive lists in B1 (1 points ... 6 triangles with adjacency)
    uint32_t emulation_region_vertices;   // vertices of B2 an input primitive's geometry invocation owns
    uint32_t emulation_topology;          // what the vertex stage draws: 0 points, 1 lines, 4 triangles (lists; GL's numbers)
    uint32_t emulation_workgroup;         // input primitives a compute workgroup takes (workgroup x)
    // Vertex pulling (CgShaderStageInfo.vertex_pulling): the generic attributes the layout block must describe (bit k:
    // attribute k, read from the storage buffer of bank 254 at offset 0x100 + 16 k)
    uint32_t pulled_attributes;
    // Descriptor pools (CgShaderHost.texture_pools): the textures, storage images and texel buffers the stage reads
    // through the pools, each with the bank word its handle comes from where the translation traced it (bank
    // CG_SHADER_POOL_UNKNOWN_BANK where not); binding is the pool binding (set CG_SHADER_POOL_SET). None of them is in
    // resources. pools: the pool bindings the stage declares (bit b: binding b)
    const CgShaderResource *pooled;
    uint32_t pooled_count;
    uint32_t pools;
    uint32_t storage_table_cut;   // storage table entries not bound for the cap (CgShaderHost.max_storage_buffers)
    // mesh: the generics it writes per primitive (bit i: generic i; its primitive header's output map), which the pixel
    // stage after it reads per primitive (CgShaderStageInfo.per_primitive_generics)
    uint32_t mesh_primitive_generics;
} CgShaderReflection;

typedef struct CgShaderResult CgShaderResult;

// ---- calls

// The host the translations are for; once, before the first translation (a later call is ignored and returns 0).
// Without one, translations use the zero host.
int cg_shader_set_host(const CgShaderHost *host);

// Vertex pulling's format word for an NVN vertex format (NVNformat's number); 0 for one that is not a vertex format
uint32_t cg_shader_vertex_format(uint32_t nvn_format);
// The game's hooks (NULL: none), before the first translation as well
void cg_shader_set_hooks(const CgShaderHooks *hooks);
// The hooks that carry Grapnel's game-specific IR work for The Legend of Zelda: Ocarina of Time (NVN 2): PsychoV35
// for the scene tone map's programs when scene_tonemap is set, the meshlet-cull override for the task programs whose
// FNV keys mesh_nocull lists (comma-separated hex prefixes; NULL none)
const CgShaderHooks *cg_shader_hooks_grapnel(int scene_tonemap, const char *mesh_nocull);

// The stage's key: SHA-256 of its control section (its size, as CgShaderCode.control_size says) and its code area up
// to the control section's end (c1 included).
// 0 and no key when the control section is not NVN's or the area is shorter than it says.
int cg_shader_key(const CgShaderCode *code, uint8_t key[CG_SHADER_KEY_SIZE]);
// The stage's number (CgShaderStage), or -1 when the control section is not NVN's. NVN 2 has it in its control
// section; an NVN 1 stage's is read from its code area (code needed).
int cg_shader_stage(const CgShaderCode *code);
// What a cache of translations is good for: the translator's version, the host and the switches the translator reads
// (RX_VK_* / EDEN_NX2_* environment variables, read once). Changes when any of them does.
void cg_shader_stamp(uint8_t stamp[CG_SHADER_KEY_SIZE]);
// The variant's key: the stage's key, the stamp, the stage info (NULL: the defaults) and the answers (any order;
// zero of them: the base variant).
void cg_shader_variant_key(const uint8_t key[CG_SHADER_KEY_SIZE], const CgShaderStageInfo *info,
                           const CgShaderAnswer *answers, uint32_t answer_count, uint8_t out[CG_SHADER_KEY_SIZE]);

// Translates one stage. info NULL: the defaults; answers may be NULL. *out is always set (free it with
// cg_shader_free): the SPIR-V and reflection when CG_SHADER_OK, the reason otherwise (cg_shader_reason).
CgShaderStatus cg_shader_translate(const CgShaderCode *code, const CgShaderStageInfo *info, const CgShaderAnswer *answers,
                                   uint32_t answer_count, CgShaderResult **out);
CgShaderStatus cg_shader_status(const CgShaderResult *r);
const char *cg_shader_reason(const CgShaderResult *r);   // "" when OK
const uint32_t *cg_shader_spirv(const CgShaderResult *r, size_t *words);   // NULL unless OK
// NULL when the control section could not be read; filled as far as the translation went otherwise
const CgShaderReflection *cg_shader_reflection(const CgShaderResult *r);
// Evaluate a per-draw handle using known uniform words. Returns -1 if it needs unknown words, storage, or an array element.
int64_t cg_shader_handle_eval(const CgShaderReflection *r, int32_t index,
                              int64_t (*cbuf_word)(void *, uint32_t bank, uint32_t offset), void *user);
// Nanoseconds the translation took: lowering, IR, emit
uint64_t cg_shader_time_ns(const CgShaderResult *r);
void cg_shader_free(CgShaderResult *r);
const char *cg_shader_status_name(CgShaderStatus s);

// Derives a fragment stage's SPIR-V for integer colour targets (color_types: CG_SHADER_TYPE_FLOAT, _SINT or _UINT
// per target 0..7) from its base float SPIR-V without retranslating. Writes the rewritten module when out has at
// least capacity words (out NULL: returns the words needed without writing) and returns its word count; 0 when the
// module has a form that needs a full translation instead.
size_t cg_shader_int_outputs(const uint32_t *spirv, size_t words, const uint8_t color_types[8],
                             uint32_t *out, size_t capacity);

// The cooperative matrix order probe (CgShaderHost.mma_order_*): a compute stage of 32 lanes (local size 32, run
// with exactly 32 lanes a subgroup) over one storage buffer at set 0, binding 0, of CG_SHADER_MMA_PROBE_WORDS words,
// which cg_shader_mma_probe_input fills before the dispatch of one workgroup. cg_shader_mma_probe writes the SPIR-V
// (VK_KHR_cooperative_matrix, the Vulkan memory model, 16-bit floats) into spirv when capacity words suffice and
// returns its length in words. cg_shader_mma_probe_order reads the buffer after the dispatch: 1 when every lane holds
// the positions the console's fragments do (only their order differs), host->mma_order_* then set and
// mma_order_given 1; 0 when not, and the host's cooperative matrices cannot stand for HMMA (cooperative_matrix 0).
#define CG_SHADER_MMA_PROBE_WORDS 512
size_t cg_shader_mma_probe(uint32_t *spirv, size_t capacity);
void cg_shader_mma_probe_input(uint32_t data[CG_SHADER_MMA_PROBE_WORDS]);
int cg_shader_mma_probe_order(const uint32_t data[CG_SHADER_MMA_PROBE_WORDS], CgShaderHost *host);

// The command line (gfx/tests/x_shader_tool.cpp is its executable; gfx/shader/README.md has the usage): translates
// stages from folders and seed packs and reports each one: ok, failed with the reason, or truncated.
int cg_shader_tool_main(int argc, char **argv);

#ifdef __cplusplus
}
#endif

#endif
