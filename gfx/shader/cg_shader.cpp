// SPDX-License-Identifier: GPL-3.0-or-later
// The shader translator's C interface (include/cradlegfx/shader.h): an NVN 2 stage's Ampere code decoded by the native
// front end (eden/shader_recompiler/frontend/ampere), or an NVN 1 stage's Maxwell code by Eden's Maxwell front end
// (frontend/maxwell), into Eden's IR, optimised by Eden's passes and emitted as SPIR-V by sirit.
//
// After Grapnel's gpu/vk/vk_shader.cpp @ 44047b8 (parse_code, Env, make_profile, host_info, translate_into,
// translate_mesh_into, mesh_registers_of) and vk_bank.cpp (the compute c0 layout), with the draw state taken out:
// what Grapnel read from the bound textures and buffers is asked here as questions (CgShaderQuestion), answered from
// the caller's list or by default, and listed in the reflection. Eden's recompiler throws C++ exceptions; they end
// here, in cg_shader_translate.
#include "cradlegfx/shader.h"
#include "cradlegfx/nvn2_layout.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bitset>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <exception>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "cg_shader_int.h"
#include "cg_shader_cache.h"
#include "cg_shader_disk.h"
#include "longshot_env.h"
#include "common/assert.h"
#include "shader_recompiler/backend/bindings.h"
#include "shader_recompiler/backend/spirv/emit_spirv.h"
#include "shader_recompiler/backend/spirv/mma_layout.h"
#include "shader_recompiler/environment.h"
#include "shader_recompiler/exception.h"
#include "shader_recompiler/frontend/ampere/control_flow.h"
#include "shader_recompiler/frontend/ampere/decode.h"
#include "shader_recompiler/frontend/ampere/translate.h"
#include "shader_recompiler/frontend/ir/program.h"
#include "shader_recompiler/frontend/maxwell/control_flow.h"
#include "shader_recompiler/frontend/maxwell/translate_program.h"
#include "shader_recompiler/host_translate_info.h"
#include "shader_recompiler/ir_opt/fragment_output_guard.h"
#include "shader_recompiler/object_pool.h"
#include "shader_recompiler/profile.h"
#include "shader_recompiler/program_header.h"
#include "shader_recompiler/runtime_info.h"

#include "shader_recompiler/ir_opt/passes.h"
namespace Shader::Optimization {   // (the compute storage buffer table of the program being translated: its c0 layout)
extern thread_local u32 g_nvn2_compute_ssbo_base;
extern thread_local u32 g_nvn2_compute_ssbo_count;
extern thread_local u32 g_nvn2_compute_layout_end;
extern thread_local bool g_nvn2_miss_log_this;
} // namespace Shader::Optimization

// The translator's version: part of every stamp. Raise it with any change to what a translation gives.
#define CG_SHADER_TRANSLATOR "cradlekit-shader 39 (typed texel variants, NVN 1 Maxwell and native NVN 2 Ampere front ends, Eden via Grapnel 44047b8)"

using namespace cg_shader;

const char *const cg_shader::translation_switches[] = {
    "RX_VK_SHARED_NO_LDS_BARRIER", "EDEN_NX2_TENSOR",
    "RX_VK_MMA_NO_LDSM_BARRIER", "RX_VK_TASK_CAP", "RX_VK_MESH_NO_ZERO", "RX_VK_FOLD_PSEUDO",
    "RX_VK_PTR_SPLIT_FALLBACK", "EDEN_NX2_GM_LEGACY", "EDEN_NX2_GM_SPLIT", "RX_VK_NO_FOLLOW",
    "RX_VK_FOLLOW_STORES", "RX_VK_NO_CBUF_LOAD_RULE", "EDEN_NX2_UNDEF_ZERO", "RX_VK_MESH_FIRST",
    "EDEN_NX2_LOCAL_ZERO", "RX_VK_GP_TEST", "RX_VK_FOLLOW_GRAPHICS", "RX_VK_MESH_G3", "RX_VK_MESH_NOINLINE_ABOVE",
    "EDEN_NX2_GM_INLINE", "RX_VK_MESH_NOINLINE", "RX_VK_MESH_NO_DEFAULTS", "RX_VK_NATIVE_NARROW",
    "EDEN_NX2_GM_NATIVE", "RX_VK_NO_DRAW_PARAMS", "RX_VK_SHARED_48K", "EDEN_NX2_GM_PORT",
    "EDEN_NX2_GM_COMPETING", "CG_SHADER_TEXEL_SPECIALIZE",
    "RX_VK_PTR_DIAG", "RX_VK_MISS_LOG", "RX_VK_BLOCK_PROBE", "RX_VK_LOG_BRX", nullptr};

namespace {

static bool specialize_texels() {
    static const bool on = [] {
        const char *s = getenv("CG_SHADER_TEXEL_SPECIALIZE");
        return s && !strcmp(s, "1");
    }();
    return on;
}

constexpr uint32_t kMagic = 0x98761234;
constexpr uint32_t kNvn2Version = 0xc9;   // (+4 of an NVN 2 control section; anything else there is NVN 1's)
constexpr uint32_t kHeader = CG_SHADER_HEADER_SIZE;
// NVN 1: the control section's own length (+0x20, when it is shorter than 0x880: SDK 10's 0x850), the code area's
// GPU code header (graphics 0x12345678, compute 0x12345679; a compute area in memory may come without it) and the
// Maxwell program header after it (nxnative dm/gfx/tools/shader_split.py)
constexpr uint32_t kNvn1Control = 0x880, kNvn1MinControl = 0x760;
constexpr uint32_t kNvn1GpuHeader = 0x30, kNvn1GraphicsMagic = 0x12345678, kNvn1ComputeMagic = 0x12345679;
constexpr uint32_t kNvn1Sph = 0x50;
constexpr uint32_t kMaxArea = 16u << 20;   // (as Grapnel's control_end: no program is larger)

// ---- the host

std::mutex host_mu;
bool host_frozen = false;          // (the first translation freezes it)
CgShaderHost host_desc{};
CgShaderHooks hooks{};
bool hooks_set = false;

uint32_t subgroup_of(const CgShaderHost& h) { return h.subgroup_size ? h.subgroup_size : 32; }

Shader::Profile make_profile(const CgShaderHost& h, bool pinned) {
    // (Grapnel's make_profile, its device queries as the host's fields)
    Shader::Profile p{};
    p.supported_spirv = h.spirv_version ? h.spirv_version : 0x00010600;
    p.unified_descriptor_binding = true;
    p.support_descriptor_aliasing = true;
    p.support_int8 = h.int8;
    p.support_int16 = h.int16;
    p.support_int64 = true;
    p.support_uniform_and_storage_buffer_8bit = p.support_storage_buffer_8bit = true;
    p.support_uniform_and_storage_buffer_16bit = p.support_storage_buffer_16bit = true;
    p.support_vertex_instance_id = false;
    p.support_float_controls = true;
    p.support_separate_denorm_behavior = p.support_separate_rounding_mode = true;
    p.support_fp32_denorm_preserve = !h.no_denorm_preserve32;
    p.support_fp32_denorm_flush = !h.no_denorm_flush32;
    p.support_fp16_signed_zero_nan_preserve = !h.no_signed_zero16;
    p.support_fp32_signed_zero_nan_preserve = !h.no_signed_zero32;
    p.support_vote = true;
    p.supported_subgroup_stages = 0x7fffffff;
    p.support_viewport_index_layer_non_geometry = true;
    p.support_typeless_image_loads = true;
    p.support_demote_to_helper_invocation = true;
    p.support_int64_atomics = true;
    // (64-bit shared atomics: an explicit layout for the programs that use them, EmitContext::DefineSharedMemory)
    p.support_explicit_workgroup_layout = p.support_shared_int64_atomics = h.shared_int64_atomics != 0;
    p.support_image_int64_atomics = h.image_int64_atomics != 0;
    p.support_fragment_barycentric = h.fragment_barycentric != 0;
    p.support_float32_atomic_add = h.float32_atomic_add;
    p.support_native_narrow_global_store = !(getenv("RX_VK_NATIVE_NARROW") && atoi(getenv("RX_VK_NATIVE_NARROW")) == 0);
    p.support_derivative_control = true;
    p.support_native_ndc = false;   // (the stage converts NVN's -1..1 depth: CgShaderStageInfo.depth_minus_one_to_one)
    p.support_scaled_attributes = false;
    p.support_multi_viewport = true;
    p.support_sampled_image_array_nonuniform_indexing = true;
    p.support_storage_image_array_nonuniform_indexing = h.storage_image_nonuniform;
    p.support_uniform_texel_buffer_array_nonuniform_indexing = h.uniform_texel_nonuniform;
    p.support_storage_texel_buffer_array_nonuniform_indexing = h.storage_texel_nonuniform;
    p.warp_size_potentially_larger_than_guest = !pinned && subgroup_of(h) > 32;
    p.lower_left_origin_mode = false;
    p.need_declared_frag_colors = false;
    p.max_subgroup_size = p.warp_size_potentially_larger_than_guest ? subgroup_of(h) : 32;
    p.has_broken_spirv_fragment_shuffle = h.broken_fragment_shuffle;
    p.need_gather_subpixel_offset = h.gather_subpixel_offset;
    if (h.min_gather_offset || h.max_gather_offset) {
        p.min_gather_offset = h.min_gather_offset;
        p.max_gather_offset = h.max_gather_offset;
    }
    p.min_ssbo_alignment = std::max<uint32_t>(h.storage_alignment, 16);
    p.texture_pools = h.texture_pools != 0;
    p.access_diagnostics = h.access_diagnostics;
    p.access_bounds = h.access_bounds != 0;
    p.no_guest_pages = h.no_guest_pages != 0;
    p.position_invariant = h.position_invariant != 0;
    return p;
}

Shader::HostTranslateInfo make_host_info(const CgShaderHost& h) {
    Shader::HostTranslateInfo i{};
    i.support_handle_table_arrays = h.handle_tables && !h.texture_pools;   // (the pools take every handle as it is)
    i.texture_pools = h.texture_pools != 0;
    i.storage_tables = h.texture_pools != 0;
    i.max_storage = h.max_storage_buffers;
    i.support_float64 = h.float64;
    i.support_float16 = h.float16;
    i.support_int64 = true;
    i.needs_demote_reorder = false;
    i.support_snorm_render_buffer = true;
    i.support_viewport_index_layer = true;
    i.min_ssbo_alignment = std::max<uint32_t>(h.storage_alignment, 16);
    i.support_geometry_shader_passthrough = false;
    i.support_conditional_barrier = true;
    return i;
}

struct Frozen {
    CgShaderHost h;
    Shader::Profile profile, pinned;
    Shader::HostTranslateInfo info;
    CgShaderHooks hooks;
    std::vector<std::optional<std::string>> switches;
    uint8_t stamp[32];
    uint8_t disk_stamps[CG_SHADER_MESH + 1][32];
    uint8_t geometry_compute_stamp[32], geometry_draw_stamp[32];
};

CgShaderHost disk_host(CgShaderHost host, int stage, int emitted_stage) {
    // The bank stores the declarations for all five of these toggles. Loading filters them for the target.
    host.position_invariant = 1;
    host.no_denorm_flush32 = host.no_denorm_preserve32 = host.no_signed_zero16 = host.no_signed_zero32 = 0;
    if (stage != CG_SHADER_FRAGMENT) host.nan_guard = host.broken_fragment_shuffle = 0;
    if (stage != CG_SHADER_GEOMETRY) host.no_geometry_stages = 0;
    if ((host.pinned_stages >> emitted_stage & 1) || subgroup_of(host) <= 32) host.subgroup_size = 32;
    host.pinned_stages = 0;   // the stage's effective width has already been selected
    return host;
}

// The host as the translations see it, frozen at the first one (Eden's back end reads some of it as globals)
const Frozen& frozen() {
    static const Frozen* f = [] {
        std::lock_guard lk(host_mu);
        host_frozen = true;
        auto* z = new Frozen{};
        z->h = host_desc;
        z->profile = make_profile(host_desc, false);
        z->pinned = make_profile(host_desc, true);
        z->info = make_host_info(host_desc);
        z->hooks = hooks_set ? hooks : CgShaderHooks{};
        using namespace Shader::Backend::SPIRV;
        frag_nan_guard = false;   // (the guard is the IR pass's alone, GuardFragmentOutputs, per target: not twice)
        fetch_bounds = host_desc.fetch_bounds;
        fetch_bounds_buffers = host_desc.fetch_bounds_buffers;
        nan_bits = host_desc.nan_bits;
        global_table_loop = host_desc.global_table_loop;
        mma_software = false;
        static_assert(Shader::Backend::SPIRV::GUEST_PAGES_PUSH_OFFSET == CG_SHADER_PUSH_GUEST_PAGES);
        for (size_t e = 0; e < 8; ++e) mma_order_a[e] = host_desc.mma_order_given ? host_desc.mma_order_a[e] : e;
        for (size_t e = 0; e < 4; ++e) mma_order_b[e] = host_desc.mma_order_given ? host_desc.mma_order_b[e] : e;
        for (size_t e = 0; e < 4; ++e) mma_order_c[e] = host_desc.mma_order_given ? host_desc.mma_order_c[e] : e;
        z->switches = read_translation_switches();
        shader_description_stamp(host_desc, z->switches, z->stamp);
        for (int stage = 0; stage <= CG_SHADER_MESH; stage++)
            shader_description_stamp(disk_host(host_desc, stage, stage), z->switches, z->disk_stamps[stage]);
        shader_description_stamp(disk_host(host_desc, CG_SHADER_GEOMETRY, CG_SHADER_COMPUTE),
                                 z->switches, z->geometry_compute_stamp);
        shader_description_stamp(disk_host(host_desc, CG_SHADER_GEOMETRY, CG_SHADER_VERTEX),
                                 z->switches, z->geometry_draw_stamp);
        return z;
    }();
    return *f;
}

// ---- the stage's bytes

struct Control {
    uint32_t size = 0, len = 0, c1o = 0, end = 0;
    uint16_t stage = 0;
    uint8_t generation = 2;   // NVN 1 (Maxwell code) or NVN 2 (Ampere)
    bool early_fragment_tests = false;   // pixel stage's control byte (NVN 1 +0x718, NVN 2 +0x5b)
};

uint32_t word_at(const uint8_t* p, uint32_t at) {
    uint32_t v;
    std::memcpy(&v, p + at, 4);
    return v;
}

// An NVN 1 stage's number: compute by its code header (or none: a compute area as it is in memory), a graphics stage
// by its program header's shader type (word 0 bits 10..13: 1 vertex, 2 tessellation control, 3 evaluation,
// 4 geometry, 5 fragment). A type of 0 in a VTG header (word 0 type bits 1) is a vertex stage: Catherine: Full Body's
// compiler writes it so (nxnative shader_split.py sph_stage). -1: not a stage.
int nvn1_stage(const uint8_t* area, uint32_t size) {
    if (size < 4) return -1;
    const uint32_t magic = word_at(area, 0);
    if (magic == kNvn1ComputeMagic || magic != kNvn1GraphicsMagic) return CG_SHADER_COMPUTE;
    if (size < kNvn1GpuHeader + 4) return -1;
    const uint32_t w0 = word_at(area, kNvn1GpuHeader);
    switch (w0 >> 10 & 15) {
    case 0: return (w0 & 0x1f) == 1 ? CG_SHADER_VERTEX : -1;
    case 1: return CG_SHADER_VERTEX;
    case 2: return CG_SHADER_TESS_CONTROL;
    case 3: return CG_SHADER_TESS_EVAL;
    case 4: return CG_SHADER_GEOMETRY;
    case 5: return CG_SHADER_FRAGMENT;
    default: return -1;
    }
}

const char* read_control(const CgShaderCode* c, Control* out) {
    if (!c || !c->control) return "no control section";
    if (c->control_size && c->control_size < 8) return "control section size out of range";
    const uint32_t magic = word_at(c->control, 0);
    if (magic != kMagic) return "not an NVN control section (magic)";
    if (word_at(c->control, 4) == kNvn2Version) {
        out->generation = 2;
        out->size = c->control_size ? c->control_size : cg_shader_nvn2_control_size(c->control);
        if (out->size < 0xc0 || out->size > CG_SHADER_CONTROL_SIZE) return "control section size out of range";
        out->len = word_at(c->control, 0x38);
        out->c1o = word_at(c->control, 0x40);
        out->end = word_at(c->control, 0x44);
        std::memcpy(&out->stage, c->control + 0x56, 2);
        if (!out->len || out->end > kMaxArea || out->c1o > out->end || out->len > out->end || out->stage > 7)
            return "control section sizes out of range";
        out->early_fragment_tests = out->stage == CG_SHADER_FRAGMENT && c->control[0x5b] != 0;
        return nullptr;
    }
    // NVN 1: +0x700 the program's constants (c1) in the code area, +0x704 the code area's length; both from the area's
    // start. The instructions run from the program's start to c1.
    out->generation = 1;
    if (c->control_size) {
        out->size = c->control_size;
    } else {
        const uint32_t own = word_at(c->control, 0x20);
        out->size = own >= kNvn1MinControl && own < kNvn1Control ? own : kNvn1Control;
    }
    if (out->size < kNvn1MinControl || out->size > kNvn1Control) return "NVN 1 control section size out of range";
    out->c1o = word_at(c->control, 0x700);
    out->end = word_at(c->control, 0x704);
    out->len = out->c1o;
    if (!out->end || out->end > kMaxArea || out->c1o > out->end) return "control section sizes out of range";
    if (!c->code || c->code_size < 4) return nullptr;   // (the stage is read with the code: cg_shader_translate)
    const int st = nvn1_stage(c->code, std::min(c->code_size, out->end));
    if (st < 0) return "NVN 1 code area: no stage in its program header";
    out->stage = static_cast<uint16_t>(st);
    out->early_fragment_tests = out->stage == CG_SHADER_FRAGMENT && c->control[0x718] != 0;
    if (out->stage == CG_SHADER_COMPUTE && out->size < 0x758) return "NVN 1 compute control section too short";
    return nullptr;
}

uint64_t fnv64(const void* p, size_t n, uint64_t h = 0xcbf29ce484222325ull) {
    const uint8_t* b = static_cast<const uint8_t*>(p);
    for (size_t i = 0; i < n; i++) h = (h ^ b[i]) * 0x100000001b3ull;
    return h;
}

// NVN 2 compute's c0: the workgroup counts, the push blocks, then the uniform buffer, storage buffer and handle tables,
// as many entries as the control section says (cradlegfx/nvn2_layout.h, the same computation the front end packs the
// bank with)
using CsLayout = CgNvn2C0Layout;
CsLayout cs_layout_of(const uint8_t* ctl) {
    CsLayout l;
    cg_nvn2_c0_layout(ctl, &l);
    return l;
}

// A task / mesh stage's control section fields (+0x58 threads and payload bytes, +0x60 primitives and vertices,
// +0x5f the output topology)
struct MeshControl {
    uint32_t threads = 0, payload_bytes = 0, max_vertices = 0, max_primitives = 0, topology = 0;
};
MeshControl mesh_control_of(const uint8_t* ctl) {
    MeshControl m;
    uint32_t w58, w60;
    std::memcpy(&w58, ctl + 0x58, 4), std::memcpy(&w60, ctl + 0x60, 4);
    m.threads = w58 & 0xFFFF, m.payload_bytes = w58 >> 16;
    m.max_primitives = w60 & 0xFFFF, m.max_vertices = w60 >> 16;
    m.topology = ctl[0x5f];
    return m;
}

// The mesh registers of a task / mesh pair as the Switch 2 driver sets them (clc597.h SET_MESH_SHADER_A / B,
// SET_MESH_INIT_SHADER): Grapnel's mesh_registers_of, its comments there
std::array<u32, 3> mesh_registers_of(const MeshControl* task, const MeshControl& mesh) {
    const uint32_t topology = mesh.topology == 3 ? 4 : mesh.topology == 1 ? 0 : mesh.topology;
    const uint32_t lines = task ? (task->payload_bytes + 127) / 128 : 0;
    const uint32_t most = std::max(mesh.max_vertices, mesh.max_primitives);
    return {(topology & 0xF) | (std::min(most, 0x100u) << 4) | (std::min(most, 0x100u) << 13),
            std::min(mesh.threads, 0x3Fu) << 20,
            (task ? std::min(task->threads, 0x3Fu) : 0) | (std::min(lines, 0x1FFu) << 12) | (std::min(lines, 0x1FFu) << 22)};
}

// A stage as the front end reads it
struct Prepared {
    CgShaderStage stage{};
    uint8_t generation = 2;
    bool graphics = false, header_only = false, scene_fit = false;
    std::vector<uint64_t> code;   // the code area's words: the program header (graphics), then the instructions
    size_t code_limit = 0;        // words the decoder may read: up to the control section's code length
    uint32_t start = 0;           // the first instruction's byte address
    std::vector<uint8_t> c1;
    uint32_t local[3]{}, shared_memory = 0, local_memory = 0, native_bytes = 0;
    uint8_t sph[sizeof(Shader::ProgramHeader)]{};
    CsLayout cs{};
};

struct Fail {
    CgShaderStatus status;
    std::string why;
};

// The stage's code as it is: the header (graphics) and the Ampere instructions, which the native front end decodes
// from the program's start as its control flow reaches them (a read past the code length is CG_SHADER_TRUNCATED)
// NVN 1: Maxwell's 8-byte instructions in bundles of three behind a scheduling word, every bundle 32-byte aligned
// from the stream's start. The decoder's addresses are laid out so the first instruction's bundle is at a multiple of
// 32: a graphics area as it is (its 0x30-byte code header, the 0x50-byte program header, the stream at 0x80), a
// compute area from its first bundle (after the code header when it has one).
bool prepare_nvn1(const CgShaderCode& in, const Control& ctl, Prepared& p, Fail& fail) {
    const uint8_t* area = in.code;
    p.generation = 1;
    p.stage = static_cast<CgShaderStage>(ctl.stage);
    p.graphics = ctl.stage != CG_SHADER_COMPUTE;
    const bool has_header = word_at(area, 0) == kNvn1GraphicsMagic || word_at(area, 0) == kNvn1ComputeMagic;
    const uint32_t base = has_header ? kNvn1GpuHeader : 0;   // (the area's offset of the decoder's address 0, compute)
    if (p.graphics) {
        if (ctl.end < kNvn1GpuHeader + kNvn1Sph) {
            fail = {CG_SHADER_FORMAT, "NVN 1 graphics area shorter than its headers"};
            return false;
        }
        std::memcpy(p.sph, area + kNvn1GpuHeader, std::min<size_t>(sizeof p.sph, kNvn1Sph));
        p.start = kNvn1GpuHeader + kNvn1Sph;
        if (ctl.c1o <= p.start) {   // (a header alone)
            p.header_only = true;
            return true;
        }
        p.code.assign((ctl.c1o + 7) / 8, 0);
        std::memcpy(p.code.data(), area, ctl.c1o);
        p.code_limit = ctl.c1o / 8;
    } else {
        if (ctl.c1o <= base) {
            fail = {CG_SHADER_FORMAT, "NVN 1 compute area without instructions"};
            return false;
        }
        const uint32_t n = ctl.c1o - base;
        p.start = 0;
        p.code.assign((n + 7) / 8, 0);
        std::memcpy(p.code.data(), area + base, n);
        p.code_limit = n / 8;
        const uint8_t* c = in.control;
        std::memcpy(p.local, c + 0x748, 12);
        p.shared_memory = word_at(c, 0x754);
    }
    p.native_bytes = static_cast<uint32_t>(p.code_limit * 8) - p.start;
    p.c1.assign(area + ctl.c1o, area + ctl.end);
    return true;
}

bool prepare(const CgShaderCode& in, const Control& ctl, Prepared& p, Fail& fail) {
    if (ctl.generation == 1) return prepare_nvn1(in, ctl, p, fail);
    const uint8_t* area = in.code;
    const uint32_t end = ctl.end;
    p.stage = static_cast<CgShaderStage>(ctl.stage);
    p.graphics = ctl.stage != CG_SHADER_COMPUTE;
    const uint32_t hdr = p.graphics ? kHeader : 0;
    if (p.graphics) std::memcpy(p.sph, area, std::min<size_t>(sizeof p.sph, end));
    if (p.graphics && ctl.len <= hdr + 16) {   // (a header alone)
        p.header_only = true;
        return true;
    }
    if (ctl.stage == CG_SHADER_FRAGMENT) {   // (Grapnel: the ACES fit's five constants, for a scene tone map hook)
        static constexpr float kFit[] = {2.51f, 0.03f, 2.43f, 0.59f, 0.14f};
        p.scene_fit = true;
        for (const float f : kFit) {
            uint8_t bits[4];
            std::memcpy(bits, &f, 4);
            p.scene_fit = p.scene_fit && std::search(area, area + end, bits, bits + 4) != area + end;
        }
    }
    Shader::Ampere::cooperative_matrix = frozen().h.cooperative_matrix && !p.graphics;
    Shader::Ampere::host_float64 = frozen().h.float64 != 0;
    Shader::Ampere::fused_fma = frozen().h.fused_fma != 0;
    Shader::Ampere::host_rounding = frozen().h.host_rounding != 0;
    p.start = hdr;
    p.native_bytes = ctl.len - hdr;
    p.code.assign((ctl.len + 15) / 16 * 2, 0);
    std::memcpy(p.code.data(), area, ctl.len);
    p.code_limit = ctl.len / 16 * 2;   // (whole instructions)
    p.c1.assign(area + ctl.c1o, area + end);
    if (!p.graphics) {
        const uint8_t* c = in.control;
        std::memcpy(p.local, c + 0x58, 12);
        std::memcpy(&p.shared_memory, c + 0x64, 4);
        std::memcpy(&p.local_memory, c + 0x68, 4);
        uint32_t warp_local = 0;   // (+0x50: the same times 32, a warp's; a size that does not match it is not trusted)
        std::memcpy(&warp_local, c + 0x50, 4);
        if (p.local_memory && (uint64_t{p.local_memory} * 32 != warp_local || p.local_memory > (64u << 10)))
            p.local_memory = 0;
        p.cs = cs_layout_of(c);
    }
    return true;
}

// ---- the environment: the recompiler's questions

// The decoder read past the program's last instruction: what it read there was not part of the program
struct PastEnd : std::exception {
    const char* what() const noexcept override { return "the decoder read past the program's last instruction"; }
};

class Answers {
public:
    Answers(const CgShaderAnswer* a, uint32_t n) {
        for (uint32_t i = 0; a && i < n; i++) given[key(a[i].question, a[i].bank, a[i].offset)] = a[i].value;
    }
    uint32_t ask(uint8_t q, uint32_t bank, uint32_t offset, uint32_t def) {
        const uint64_t k = key(q, bank, offset);
        auto it = given.find(k);
        const uint32_t v = it != given.end() ? it->second : def;
        if (asked_keys.emplace(k, 1).second)
            asked.push_back(CgShaderAnswer{q, static_cast<uint8_t>(bank), 0, offset, v});
        return v;
    }
    std::vector<CgShaderAnswer> asked;

private:
    static uint64_t key(uint8_t q, uint32_t bank, uint32_t offset) {
        return uint64_t{q} << 56 | uint64_t{bank & 0xff} << 32 | offset;
    }
    std::map<uint64_t, uint32_t> given;
    std::map<uint64_t, uint8_t> asked_keys;
};

class Env final : public Shader::Environment {
public:
    Env(const Prepared& p, Shader::Stage st, Answers& a) : nvn{p}, answers{a} {
        stage = st;
        start_address = p.start;
        if (st != Shader::Stage::Compute) {
            std::memcpy(&sph, p.sph, sizeof sph);
            local_memory = static_cast<uint32_t>(sph.LocalMemorySize()) + sph.common3.shader_local_memory_crs_size;
        } else {
            local_memory = p.local_memory;
        }
        is_proprietary_driver = true;
    }
    bool nvn1() const { return nvn.generation == 1; }
    u64 ReadInstruction(u32 address) override {
        if (address / 8 >= nvn.code_limit) throw PastEnd{};
        return nvn.code[address / 8];
    }
    u32 TranslateProgramAddress(u32 address) const override { return address; }
    u32 ConstantBuffer1Size() const override { return static_cast<u32>(nvn.c1.size()); }
    u32 ReadCbufValue(u32 index, u32 offset) override {
        if (index == 1) {   // (the program's own constants)
            uint32_t v = 0;
            if (static_cast<size_t>(offset) + 4 <= nvn.c1.size()) std::memcpy(&v, nvn.c1.data() + offset, 4);
            return v;
        }
        if (asking_cbuf) return 0;   // (a texture handle: its question names the slot, not this word)
        return answers.ask(CG_SHADER_Q_CBUF_WORD, index, offset, 0);
    }
    Shader::TextureType ReadTextureType(u32) override {
        if (!asking_cbuf) return Shader::TextureType::Color2D;
        return static_cast<Shader::TextureType>(answers.ask(CG_SHADER_Q_TEXTURE_TYPE, asking_cbuf->index, asking_cbuf->offset,
                                                            static_cast<uint32_t>(Shader::TextureType::Color2D)));
    }
    Shader::TexturePixelFormat ReadTexturePixelFormat(u32) override {
        if (!asking_cbuf) return Shader::TexturePixelFormat{};
        return static_cast<Shader::TexturePixelFormat>(
            answers.ask(CG_SHADER_Q_TEXTURE_FORMAT, asking_cbuf->index, asking_cbuf->offset, 0));
    }
    u32 TexelBufferType(u32 fallback) override {
        if (!asking_cbuf || (fallback == ~0U && !specialize_texels())) return fallback;
        return answers.ask(CG_SHADER_Q_TEXEL_TYPE, asking_cbuf->index, asking_cbuf->offset, fallback);
    }
    bool IsTexturePixelFormatInteger(u32) override {
        if (!asking_cbuf) return false;
        return answers.ask(CG_SHADER_Q_TEXTURE_INTEGER, asking_cbuf->index, asking_cbuf->offset, 0) != 0;
    }
    u32 ReadViewportTransformState() override { return 1; }
    u32 TextureBoundBuffer() const override {
        // (NVN 1: the texture handles are in c2 in every stage, compute too (nxnative's c2 handle tables); NVN 2: the
        // front end names each handle's bank itself)
        return nvn1() || stage != Shader::Stage::Compute ? 2 : 0;
    }
    u32 LocalMemorySize() const override { return local_memory; }
    u32 SharedMemorySize() const override {
        static const bool old = env_on("RX_VK_SHARED_48K");
        return old ? 48u << 10 : nvn.shared_memory;
    }
    std::array<u32, 3> WorkgroupSize() const override {
        return {std::max(1u, nvn.local[0]), std::max(1u, nvn.local[1]), std::max(1u, nvn.local[2])};
    }
    // NVN's draw macros put the draw's base vertex, base instance and draw index in the vertex stage's c0 at 0x640,
    // 0x644 and 0x648 (Grapnel's Env, its comment there)
    bool HasHLEMacroState() const override {
        static const bool off = env_on("RX_VK_NO_DRAW_PARAMS");
        return !off && (stage == Shader::Stage::VertexA || stage == Shader::Stage::VertexB);
    }
    bool HasNativeInstructions() const override { return !nvn1(); }
    bool IsNativeProgram() const override { return !nvn1(); }
    bool IsCbufStorageBufferPointer(u32 index, u32 offset) override {
        if (index == 1) return false;
        if (nvn1())   // (NVN 1's storage buffer addresses: c0 0x100..0x700, as Eden's nvn_bias)
            return answers.ask(CG_SHADER_Q_STORAGE_POINTER, index, offset,
                               index == 0 && offset >= 0x100 && offset < 0x700 && !(offset & 15) ? 1 : 0) != 0;
        // (default: compute c0's buffer table entries, which the control section lays out; nothing else. Grapnel asked
        // the bound memory pools; its offline seed answered so)
        bool def = false;
        if (stage == Shader::Stage::Compute && index == 0 && !(offset & 15)) {
            const CsLayout& l = nvn.cs;
            const auto in = [offset](uint32_t at, uint32_t n) { return offset >= at && offset < at + 16 * std::min(n, 16u); };
            def = in(l.ubo_at, l.ubos) || in(l.ssbo_at, l.ssbos);
        }
        return answers.ask(CG_SHADER_Q_STORAGE_POINTER, index, offset, def ? 1 : 0) != 0;
    }
    std::optional<Shader::ReplaceConstant> GetReplaceConstBuffer(u32 bank, u32 offset) override {
        if (bank != 0 || !HasHLEMacroState()) return std::nullopt;
        switch (offset) {
        case 0x640: return Shader::ReplaceConstant::BaseVertex;
        case 0x644: return Shader::ReplaceConstant::BaseInstance;
        case 0x648: return Shader::ReplaceConstant::DrawID;
        default: return std::nullopt;
        }
    }
    void Dump(u64, u64) override {}
    // A passthrough geometry stage (its header's geometry_passthrough) forwards the position and the generics the
    // previous stage writes (all of them when the stage info does not say), not the system values: the mask's set bits
    // are the attributes it does not forward (Environment::GpPassthroughMask)
    void set_passthrough(uint32_t previous_generics) {
        for (u32 i = 0; i < 256; i++) {
            const bool position = i >= 28 && i < 32;
            const bool generic = i >= 32 && i < 160 && (!previous_generics || ((previous_generics >> ((i - 32) / 4)) & 1));
            if (!position && !generic) gp_passthrough_mask[i / 32] |= 1u << (i % 32);
        }
    }
    void set_mesh(const std::array<u32, 3>& registers, const uint8_t* primitive_sph) {
        mesh_registers = registers;
        if (primitive_sph) std::memcpy(&mesh_primitive_header, primitive_sph, sizeof mesh_primitive_header);
    }

private:
    const Prepared& nvn;
    Answers& answers;
    uint32_t local_memory = 0;
};

// The pools a translation's IR lives in (Grapnel's Pools: small block chunks)
struct Pools {
    Shader::ObjectPool<Shader::IR::Inst> insts{8192};
    Shader::ObjectPool<Shader::IR::Block> blocks{32};
    Shader::ObjectPool<Shader::Maxwell::Flow::Block> flow_blocks{32};
};

Shader::Stage eden_stage(CgShaderStage s) {
    switch (s) {
    case CG_SHADER_VERTEX: return Shader::Stage::VertexB;
    case CG_SHADER_FRAGMENT: return Shader::Stage::Fragment;
    case CG_SHADER_GEOMETRY: return Shader::Stage::Geometry;
    case CG_SHADER_TESS_CONTROL: return Shader::Stage::TessellationControl;
    case CG_SHADER_TESS_EVAL: return Shader::Stage::TessellationEval;
    case CG_SHADER_COMPUTE: return Shader::Stage::Compute;
    case CG_SHADER_TASK: return Shader::Stage::Task;
    default: return Shader::Stage::Mesh;
    }
}

bool control_ok(const uint8_t* ctl) {
    uint32_t magic;
    std::memcpy(&magic, ctl, 4);
    return magic == kMagic;
}

Shader::RuntimeInfo runtime_info(const CgShaderStageInfo& si, CgShaderStage st, const Shader::IR::Program& prog,
                                 bool ctl_early_z) {
    Shader::RuntimeInfo rt{};
    rt.previous_stage_stores.mask.set();
    rt.convert_depth_mode = si.depth_minus_one_to_one != 0;
    switch (st) {
    case CG_SHADER_VERTEX:
        for (int i = 0; i < 32; i++) rt.generic_input_types[i] = static_cast<Shader::AttributeType>(si.attribute_types[i]);
        break;
    case CG_SHADER_FRAGMENT:
        if (si.previous_generics) {
            for (size_t g = 0; g < 32; g++)
                if (!(si.previous_generics >> g & 1))
                    for (size_t c = 0; c < 4; c++)
                        rt.previous_stage_stores.mask.reset(static_cast<size_t>(Shader::IR::Attribute::Generic0X) + g * 4 + c);
        }
        rt.per_primitive_generics = std::bitset<32>(si.per_primitive_generics);
        rt.point_coord_generics = std::bitset<32>(si.point_coord_generics);
        for (int i = 0; i < 8; i++) rt.color_output_types[i] = static_cast<Shader::AttributeType>(si.color_types[i]);
        if (si.alpha_test) {
            rt.alpha_test_func = static_cast<Shader::CompareFunction>((si.alpha_test - 1) & 7);
            rt.alpha_test_reference = si.alpha_reference;
        }
        // Early fragment tests: the caller's flag or the pixel stage's control byte (NVN 1 +0x718, NVN 2 +0x5b;
        // nxnative shaders.md, "Early fragment tests from the control section"). Left off when the stage writes depth,
        // since an early test would not use the computed depth (and SPIR-V forbids EarlyFragmentTests with DepthReplacing)
        rt.force_early_z = (si.early_fragment_tests != 0 || ctl_early_z) && !prog.info.stores_frag_depth;
        break;
    case CG_SHADER_GEOMETRY: rt.input_topology = static_cast<Shader::InputTopology>(si.input_topology); break;
    case CG_SHADER_TESS_EVAL:
        rt.tess_primitive = si.tess_primitive == CG_SHADER_TESS_ISOLINES ? Shader::TessPrimitive::Isolines
                            : si.tess_primitive == CG_SHADER_TESS_QUADS  ? Shader::TessPrimitive::Quads
                                                                         : Shader::TessPrimitive::Triangles;
        rt.tess_spacing = static_cast<Shader::TessSpacing>(si.tess_spacing);
        rt.tess_clockwise = si.tess_clockwise != 0;
        break;
    default: break;
    }
    if (st == CG_SHADER_VERTEX || st == CG_SHADER_GEOMETRY || st == CG_SHADER_TESS_EVAL || st == CG_SHADER_MESH)
        if (!prog.info.stores[Shader::IR::Attribute::PointSize] && !(si.point_size < 0))
            rt.fixed_state_point_size = si.point_size > 0 ? si.point_size : 1.0f;
    return rt;
}

uint64_t now_ns() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
}

void clear_assert() { Common::assert_file = nullptr, Common::assert_what = nullptr, Common::assert_line = 0; }
bool assert_failed(std::string& why) {
    if (!Common::assert_file) return false;
    const char* f = strrchr(Common::assert_file, '/');
    why = std::string("assertion failed at ") + (f ? f + 1 : Common::assert_file) + ":" + std::to_string(Common::assert_line) +
          ": " + (Common::assert_what ? Common::assert_what : "");
    clear_assert();
    return true;
}

} // namespace

// ---- calls

std::vector<std::optional<std::string>> cg_shader::read_translation_switches() {
    std::vector<std::optional<std::string>> switches;
    for (auto key = translation_switches; *key; ++key) {
        if (const char *value = getenv(*key)) switches.emplace_back(value);
        else switches.emplace_back();
    }
    return switches;
}

void cg_shader::shader_description_stamp(const CgShaderHost &desc, const std::vector<std::optional<std::string>> &switches,
                                        uint8_t out[CG_SHADER_KEY_SIZE]) {
    Sha256 hash;
    hash.add(CG_SHADER_TRANSLATOR, sizeof CG_SHADER_TRANSLATOR);
    DiskWriter host;
    host_fields(host, desc);
    hash.add(host.bytes.data(), host.bytes.size());
    for (size_t i = 0; i < switches.size(); i++) {
        if (const auto &value = switches[i]) {
            const char *key = translation_switches[i];
            hash.add(key, strlen(key)), hash.add("=", 1), hash.add(value->c_str(), value->size() + 1);
        }
    }
    hash.finish(out);
}

void cg_shader::shader_target(CgShaderHost &host, std::vector<std::optional<std::string>> &switches) {
    const auto &target = frozen();
    host = target.h;
    switches = target.switches;
}

bool cg_shader::shader_has_hooks() { return frozen().hooks.ir != nullptr; }

bool cg_shader::frozen_host(CgShaderHost *out) {
    std::lock_guard lk(host_mu);
    if (!host_frozen) return false;
    *out = host_desc;
    return true;
}

extern "C" {

uint32_t cg_shader_vertex_format(uint32_t f) {
    enum { U = CG_SHADER_VFMT_UNORM, S = CG_SHADER_VFMT_SNORM, UI = CG_SHADER_VFMT_UINT, I = CG_SHADER_VFMT_SINT,
           F = CG_SHADER_VFMT_FLOAT, US = CG_SHADER_VFMT_USCALED, SS = CG_SHADER_VFMT_SSCALED };
    // NVN's vertex formats: per component count c (1-4) a run of 12 from 0x01 (0x19 for three): 8-bit unorm, snorm,
    // uint, sint; 16-bit float, unorm, snorm, uint, sint; 32-bit float, uint, sint (the RGBA run at 0x25)
    static const uint8_t kRun[12][2] = {{CG_SHADER_VFMT_8, U},   {CG_SHADER_VFMT_8, S},   {CG_SHADER_VFMT_8, UI},
                                        {CG_SHADER_VFMT_8, I},   {CG_SHADER_VFMT_16, F},  {CG_SHADER_VFMT_16, U},
                                        {CG_SHADER_VFMT_16, S},  {CG_SHADER_VFMT_16, UI}, {CG_SHADER_VFMT_16, I},
                                        {CG_SHADER_VFMT_32, F},  {CG_SHADER_VFMT_32, UI}, {CG_SHADER_VFMT_32, I}};
    if (f >= 0x01 && f <= 0x30) {
        const uint32_t c = (f - 1) / 12 + 1, k = (f - 1) % 12;
        return CG_SHADER_VFMT(kRun[k][0], kRun[k][1], c, 0);
    }
    if (f >= 0x51 && f <= 0x68) {   // scaled: per component count a run of 6: 8-bit, 16-bit, 32-bit; unsigned, signed
        const uint32_t c = (f - 0x51) / 6 + 1, k = (f - 0x51) % 6;
        return CG_SHADER_VFMT(CG_SHADER_VFMT_8 + k / 2, k % 2 ? SS : US, c, 0);
    }
    switch (f) {
    case 0x3d: return CG_SHADER_VFMT(CG_SHADER_VFMT_10_10_10_2, U, 4, 0);
    case 0x3e: return CG_SHADER_VFMT(CG_SHADER_VFMT_10_10_10_2, UI, 4, 0);
    case 0x3f: return CG_SHADER_VFMT(CG_SHADER_VFMT_11_11_10, F, 3, 0);
    case 0x69: return CG_SHADER_VFMT(CG_SHADER_VFMT_10_10_10_2, S, 4, 0);
    case 0x6a: return CG_SHADER_VFMT(CG_SHADER_VFMT_10_10_10_2, I, 4, 0);
    case 0x99: return CG_SHADER_VFMT(CG_SHADER_VFMT_8, U, 3, 1);   // BGRX8: alpha 1.0
    case 0x9a: return CG_SHADER_VFMT(CG_SHADER_VFMT_8, U, 4, 1);   // BGRA8
    default: return 0;
    }
}

int cg_shader_set_host(const CgShaderHost* h) {
    std::lock_guard lk(host_mu);
    if (host_frozen || !h) return 0;
    host_desc = *h;
    return 1;
}

void cg_shader_set_hooks(const CgShaderHooks* h) {
    std::lock_guard lk(host_mu);
    if (host_frozen) return;
    hooks_set = h != nullptr;
    if (h) hooks = *h;
}

int cg_shader_key(const CgShaderCode* code, uint8_t key[CG_SHADER_KEY_SIZE]) {
    Control c;
    if (read_control(code, &c) || !code->code || code->code_size < c.end) return 0;
    Sha256 s;
    s.add(code->control, c.size);
    s.add(code->code, c.end);
    s.finish(key);
    return 1;
}

int cg_shader_stage(const CgShaderCode* code) {
    Control c;
    if (read_control(code, &c)) return -1;
    if (c.generation == 1 && (!code->code || code->code_size < 4)) return -1;
    return c.stage;
}

void cg_shader_stamp(uint8_t stamp[CG_SHADER_KEY_SIZE]) { std::memcpy(stamp, frozen().stamp, 32); }

static void variant_key(const uint8_t *key, const uint8_t *stamp, const CgShaderStageInfo *info,
                        const CgShaderAnswer *answers, uint32_t answer_count, uint8_t *out) {
    Sha256 s;
    s.add(key, 32);
    s.add(stamp, 32);
    CgShaderStageInfo z{};
    const CgShaderStageInfo& si = info ? *info : z;
    // (the info's values, not its pointers: the partner control sections and header by content)
    s.add(si.attribute_types, sizeof si.attribute_types);
    s.add(si.color_types, sizeof si.color_types);
    const uint32_t words[] = {si.previous_generics, si.per_primitive_generics, si.point_coord_generics,
                              uint32_t{si.alpha_test} | uint32_t{si.early_fragment_tests} << 8 | uint32_t{si.depth_minus_one_to_one} << 16 |
                                  uint32_t{si.input_topology} << 24,
                              uint32_t{si.tess_primitive} | uint32_t{si.tess_spacing} << 8 | uint32_t{si.tess_clockwise} << 16 |
                                  uint32_t{si.geometry_emulation} << 24};
    s.add(words, sizeof words);
    s.add(&si.point_size, 4), s.add(&si.alpha_reference, 4);
    const uint8_t none = 0;
    s.add(si.task_control ? si.task_control : &none, si.task_control ? 0xc0 : 1);
    s.add(si.mesh_control ? si.mesh_control : &none, si.mesh_control ? 0xc0 : 1);
    s.add(si.primitive_header ? si.primitive_header : &none, si.primitive_header ? CG_SHADER_HEADER_SIZE : 1);
    s.add(&si.local_memory, 4);
    s.add(&si.vertex_pulling, 1);
    if (si.nan_guard_masked) {   // (keys of stages without it unchanged)
        const uint8_t g[2] = {si.nan_guard_masked, si.nan_guard_targets};
        s.add(g, sizeof g);
    }
    // (the answers in a canonical order)
    std::vector<CgShaderAnswer> a;
    if (answers && answer_count) a.assign(answers, answers + answer_count);
    // Preserve order within duplicate keys. The translator uses the last answer for a repeated question.
    std::stable_sort(a.begin(), a.end(), [](const CgShaderAnswer& x, const CgShaderAnswer& y) {
        return std::tie(x.question, x.bank, x.offset) < std::tie(y.question, y.bank, y.offset);
    });
    for (const CgShaderAnswer& e : a) {
        const uint32_t w[] = {uint32_t{e.question} | uint32_t{e.bank} << 8, e.offset, e.value};
        s.add(w, sizeof w);
    }
    s.finish(out);
}

void cg_shader_variant_key(const uint8_t key[CG_SHADER_KEY_SIZE], const CgShaderStageInfo *info, const CgShaderAnswer *answers,
                           uint32_t count, uint8_t out[CG_SHADER_KEY_SIZE]) {
    variant_key(key, frozen().stamp, info, answers, count, out);
}

static CgShaderStatus translate_stage(const CgShaderCode *code, const CgShaderStageInfo *info, const CgShaderAnswer *answers,
                                      uint32_t answer_count, CgShaderResult **out, bool portable) {
    auto* r = new (std::nothrow) CgShaderResult{};
    if (!out) {
        delete r;
        return CG_SHADER_INVALID;
    }
    *out = r;
    if (!r) return CG_SHADER_INVALID;
    const uint64_t t0 = now_ns();
    const auto done = [&](CgShaderStatus st, std::string why) {
        r->status = st, r->reason = std::move(why), r->ns = now_ns() - t0;
        return st;
    };
    const Frozen& fz = frozen();
    Control ctl;
    if (const char* why = read_control(code, &ctl)) return done(CG_SHADER_FORMAT, why);
    if (!code->code) return done(CG_SHADER_INVALID, "no code area");
    if (code->code_size < ctl.end) {
        char why[128];
        snprintf(why, sizeof why, "the code area has %#x bytes, the control section says %#x", code->code_size, ctl.end);
        return done(CG_SHADER_TRUNCATED, why);
    }
    CgShaderStageInfo zero{};
    const CgShaderStageInfo& si = info ? *info : zero;
    CgShaderReflection& rf = r->refl;
    rf.stage = static_cast<CgShaderStage>(ctl.stage);
    cg_shader_key(code, rf.key);
    rf.fnv_key = fnv64(code->code, ctl.end, fnv64(code->control, ctl.size));
    r->has_reflection = true;

    Prepared p;
    Fail fail{};
    Answers ask{answers, answer_count};
    std::string phase = "preparing";
    try {
        clear_assert();
        if (!prepare(*code, ctl, p, fail)) return done(fail.status, fail.why);
        rf.native_bytes = p.native_bytes;   // (until the control flow is known: the code length)
        if (p.header_only) {
            reflect_header(p.sph, rf);
            return done(CG_SHADER_HEADER_ONLY, "a program header and no code");
        }
        const CgShaderStage st = p.stage;
        std::array<u32, 3> mesh_regs{};
        if (p.generation == 1 && st == CG_SHADER_COMPUTE) p.local_memory = si.local_memory;
        if (st == CG_SHADER_TASK || st == CG_SHADER_MESH) {
            const uint8_t* partner = st == CG_SHADER_TASK ? si.mesh_control : si.task_control;
            if (st == CG_SHADER_TASK && !partner)
                return done(CG_SHADER_UNSUPPORTED, "a task stage needs its mesh stage's control section (mesh_control)");
            if (partner && !control_ok(partner)) return done(CG_SHADER_INVALID, "the partner control section is not NVN 2's");
            const MeshControl own = mesh_control_of(code->control);
            if (st == CG_SHADER_TASK) {
                const MeshControl mesh = mesh_control_of(partner);
                mesh_regs = mesh_registers_of(&own, mesh);
            } else {
                MeshControl task;
                if (partner) task = mesh_control_of(partner);
                mesh_regs = mesh_registers_of(partner ? &task : nullptr, own);
            }
        }
        Env env{p, eden_stage(st), ask};
        if (st == CG_SHADER_TASK || st == CG_SHADER_MESH)
            env.set_mesh(mesh_regs, st == CG_SHADER_MESH ? si.primitive_header : nullptr);
        if (st == CG_SHADER_GEOMETRY) env.set_passthrough(si.previous_generics);
        // (compute: where the storage buffer table is in c0, from the control section; Grapnel's compute_ssbo_table)
        struct ResetTable {
            ~ResetTable() {
                Shader::Optimization::g_nvn2_compute_ssbo_base = 0, Shader::Optimization::g_nvn2_compute_ssbo_count = 16;
                Shader::Optimization::g_nvn2_compute_layout_end = 0;
            }
        } reset_table;
        Shader::Optimization::g_nvn2_miss_log_this = false;
        // (geometry emulation, geometry_emulation_pass.cpp: which part of it this translation is)
        using Shader::Optimization::GeometryEmulation;
        struct ResetEmulation {
            ~ResetEmulation() { Shader::Optimization::g_gs_emulation_mode = GeometryEmulation::None; }
        } reset_emulation;
        GeometryEmulation emulation = GeometryEmulation::None;
        if (st == CG_SHADER_VERTEX && si.geometry_emulation == 1) {
            emulation = GeometryEmulation::StoreVertex;
        } else if (st == CG_SHADER_TESS_EVAL && si.geometry_emulation == 1) {
            return done(CG_SHADER_UNSUPPORTED, "geometry emulation after a tessellation stage");
        } else if (st == CG_SHADER_GEOMETRY) {
            if (si.geometry_emulation > 2) return done(CG_SHADER_INVALID, "geometry_emulation is 0, 1 or 2");
            if (si.input_topology > CG_SHADER_TRIANGLES_ADJACENCY) return done(CG_SHADER_INVALID, "no such input topology");
            emulation = si.geometry_emulation == 2                               ? GeometryEmulation::Draw
                        : si.geometry_emulation == 1 || fz.h.no_geometry_stages ? GeometryEmulation::Compute
                                                                                 : GeometryEmulation::None;
            static constexpr u32 kInputVertices[] = {1, 2, 4, 3, 6};
            Shader::Optimization::g_gs_emulation_input_vertices = kInputVertices[si.input_topology];
        }
        Shader::Optimization::g_gs_emulation_mode = emulation;
        struct ResetPulling {
            ~ResetPulling() { Shader::Optimization::g_vertex_pulling = false; }
        } reset_pulling;
        if (si.vertex_pulling > 1) return done(CG_SHADER_INVALID, "vertex_pulling is 0 or 1");
        Shader::Optimization::g_vertex_pulling = st == CG_SHADER_VERTEX && si.vertex_pulling;
        if (st == CG_SHADER_COMPUTE) {
            Shader::Optimization::g_nvn2_compute_ssbo_base = p.cs.ssbos ? p.cs.ssbo_at : 0;
            Shader::Optimization::g_nvn2_compute_ssbo_count = p.cs.ssbos ? p.cs.ssbos : 16;
            Shader::Optimization::g_nvn2_compute_layout_end = p.cs.ssbos ? p.cs.end : 0;
        }
        phase = "decoding";
        Pools pools;
        const bool one_exit = st == CG_SHADER_TASK || st == CG_SHADER_MESH;
        std::optional<Shader::Maxwell::Flow::CFG> cfg;
        if (p.generation == 1) {
            cfg.emplace(env, pools.flow_blocks, Shader::Maxwell::Location{p.start}, false);
        } else {
            cfg.emplace(Shader::Maxwell::Flow::CFG::External{}, env, pools.flow_blocks, one_exit);
            Shader::Ampere::BuildCFG(*cfg, env, pools.flow_blocks, p.start);
        }
        {   // (the program's length: the end of the last instruction its control flow reaches)
            u32 last = p.start;
            for (const auto& function : cfg->Functions())
                for (const auto& block : function.blocks)
                    if (&block != cfg->DispatchBlock()) last = std::max(last, block.end.Offset());
            rf.native_bytes = last - p.start;
        }
        phase = "translating";
        Shader::IR::Program program =
            p.generation == 1 ? Shader::Maxwell::TranslateProgram(pools.insts, pools.blocks, env, *cfg, fz.info)
                              : Shader::Ampere::TranslateProgram(pools.insts, pools.blocks, env, *cfg, fz.info);
        std::string why;
        if (assert_failed(why)) return done(CG_SHADER_TRANSLATE_FAILED, why);
        // (NVN 1 compute: where its control section keeps the local memory size is not known; without the stage info's
        // size a local access would read zeros, so the stage is not translated)
        if (p.generation == 1 && st == CG_SHADER_COMPUTE && program.info.uses_local_memory && !si.local_memory)
            return done(CG_SHADER_UNSUPPORTED, "an NVN 1 compute stage with local memory needs its size (local_memory)");
        if (program.info.uses_cooperative_matrix && !fz.h.float16)
            return done(CG_SHADER_UNSUPPORTED, "a matrix network needs 16-bit floats (CgShaderHost.float16)");
        // (the hooks: game-specific IR passes, before the NaN guard, which then guards what they wrote)
        if (fz.hooks.ir) {
            CgShaderHookInfo hi{rf.key, rf.fnv_key, st, static_cast<uint8_t>(p.scene_fit), program.info.uses_cooperative_matrix};
            const char* hook_why = nullptr;
            if (!fz.hooks.ir(fz.hooks.user, &hi, &program, &hook_why))
                return done(CG_SHADER_REFUSED, hook_why ? hook_why : "refused by the game's hook");
        }
        const bool ctl_early_z = st == CG_SHADER_FRAGMENT && ctl.early_fragment_tests && !env.SPH().ps.omap.depth;
        Shader::RuntimeInfo rt = runtime_info(si, st, program, ctl_early_z);
        if (emulation == GeometryEmulation::Compute) rt.fixed_state_point_size.reset();   // (no vertex output)
        if (st == CG_SHADER_FRAGMENT && fz.h.nan_guard) {
            uint32_t float_targets = 0;
            for (int i = 0; i < 8; i++)
                if (si.color_types[i] == CG_SHADER_TYPE_FLOAT) float_targets |= 1u << i;
            if (si.nan_guard_masked) float_targets &= si.nan_guard_targets;
            if (float_targets) Shader::Optimization::GuardFragmentOutputs(program, float_targets);
        }
        phase = "emitting";
        Shader::Backend::Bindings bindings{};
        const CgShaderStage emitted_stage = emulation == GeometryEmulation::Compute ? CG_SHADER_COMPUTE
                                           : emulation == GeometryEmulation::Draw ? CG_SHADER_VERTEX : st;
        const bool pinned = (fz.h.pinned_stages >> emitted_stage & 1) != 0;
        Shader::Profile profile = pinned ? fz.pinned : fz.profile;
        if (portable) {
            profile.position_invariant = true;
            profile.support_fp32_denorm_flush = profile.support_fp32_denorm_preserve = true;
            profile.support_fp16_signed_zero_nan_preserve = profile.support_fp32_signed_zero_nan_preserve = true;
        }
        r->spirv = Shader::Backend::SPIRV::EmitSPIRV(profile, rt, program, bindings);
        if (assert_failed(why)) return done(CG_SHADER_EMIT_FAILED, why);
        reflect_program(program, r);
        for (const auto& d : program.info.storage_buffers_descriptors)   // (vertex pulling's attribute buffers)
            if (d.cbuf_index == Shader::GS_EMULATION_BANK && d.cbuf_offset >= 0x100 && d.cbuf_offset < 0x300)
                rf.pulled_attributes |= 1u << ((d.cbuf_offset - 0x100) / 16);
        if (emulation == GeometryEmulation::Compute || emulation == GeometryEmulation::Draw) {
            const auto& layout = Shader::Optimization::g_gs_emulation_result;
            rf.stage = emitted_stage;
            rf.geometry_output = static_cast<uint32_t>(program.output_topology);
            rf.geometry_max_vertices = program.output_vertices;
            rf.geometry_invocations = std::max<uint32_t>(program.invocations, 1);
            rf.emulation_input_vertices = layout.input_vertices;
            rf.emulation_region_vertices = layout.region_vertices;
            rf.emulation_topology = layout.list == 1 ? 0 : layout.list == 2 ? 1 : 4;
            rf.emulation_workgroup = Shader::Optimization::GS_EMULATION_WORKGROUP;
        }
        r->questions = std::move(ask.asked);
        rf.questions = r->questions.data();
        rf.question_count = static_cast<uint32_t>(r->questions.size());
        if (specialize_texels() && (pinned ? fz.pinned : fz.profile).texture_pools && !program.info.texture_buffer_descriptors.empty()) {
            unsigned typed = 0, tagged = 0;
            for (const auto& d : program.info.texture_buffer_descriptors) {
                if (d.numeric_type <= 2) ++typed;
                else ++tagged;
            }
            fprintf(stderr, "shader: translated pooled texel bindings: %u specialized, %u runtime tag\n", typed, tagged);
        }
        return done(CG_SHADER_OK, "");
    } catch (const PastEnd& e) {
        r->spirv.clear();
        return done(CG_SHADER_TRUNCATED, std::string(phase) + ": " + e.what());
    } catch (const std::bad_alloc&) {
        r->spirv.clear();
        return done(phase == "emitting" ? CG_SHADER_EMIT_FAILED : CG_SHADER_TRANSLATE_FAILED, phase + ": out of memory");
    } catch (const std::exception& e) {
        r->spirv.clear();
        clear_assert();
        const CgShaderStatus st = phase == "emitting" ? CG_SHADER_EMIT_FAILED : CG_SHADER_TRANSLATE_FAILED;
        return done(st, phase + ": " + e.what());
    }
}

CgShaderStatus cg_shader_translate(const CgShaderCode *code, const CgShaderStageInfo *info, const CgShaderAnswer *answers,
                                   uint32_t count, CgShaderResult **out) {
    return translate_stage(code, info, answers, count, out, false);
}

CgShaderStatus cg_shader_status(const CgShaderResult* r) { return r ? r->status : CG_SHADER_INVALID; }
const char* cg_shader_reason(const CgShaderResult* r) { return r ? r->reason.c_str() : "no result"; }
const uint32_t* cg_shader_spirv(const CgShaderResult* r, size_t* words) {
    const bool ok = r && r->status == CG_SHADER_OK;
    if (words) *words = ok ? r->spirv.size() : 0;
    return ok ? r->spirv.data() : nullptr;
}
const CgShaderReflection* cg_shader_reflection(const CgShaderResult* r) { return r && r->has_reflection ? &r->refl : nullptr; }
uint64_t cg_shader_time_ns(const CgShaderResult* r) { return r ? r->ns : 0; }
void cg_shader_free(CgShaderResult* r) { delete r; }

const char* cg_shader_status_name(CgShaderStatus s) {
    switch (s) {
    case CG_SHADER_OK: return "ok";
    case CG_SHADER_HEADER_ONLY: return "header-only";
    case CG_SHADER_FORMAT: return "format";
    case CG_SHADER_TRUNCATED: return "truncated";
    case CG_SHADER_LOWER_FAILED: return "lower-failed";
    case CG_SHADER_TRANSLATE_FAILED: return "translate-failed";
    case CG_SHADER_EMIT_FAILED: return "emit-failed";
    case CG_SHADER_UNSUPPORTED: return "unsupported";
    case CG_SHADER_REFUSED: return "refused";
    case CG_SHADER_INVALID: return "invalid";
    }
    return "?";
}

} // extern "C"


void cg_shader::shader_disk_key(const uint8_t *stage_key, CgShaderStage stage, const CgShaderStageInfo *info,
                                const CgShaderAnswer *answers, uint32_t count, uint8_t *key) {
    const auto &fz = frozen();
    const uint8_t *stamp = fz.disk_stamps[stage];
    if (stage == CG_SHADER_GEOMETRY) {
        const int emulation = info ? info->geometry_emulation : 0;
        if (emulation == 2) stamp = fz.geometry_draw_stamp;
        else if (emulation == 1 || fz.h.no_geometry_stages) stamp = fz.geometry_compute_stamp;
    }
    variant_key(stage_key, stamp, info, answers, count, key);
}

CgShaderStatus cg_shader::shader_disk_translate(const CgShaderCode *code, const CgShaderStageInfo *info,
                                                 const CgShaderAnswer *answers, uint32_t count, CgShaderResult **out) {
    return translate_stage(code, info, answers, count, out, true);
}

bool cg_shader::shader_materialize(CgShaderResult &result) {
    return materialize(result.spirv, frozen().h);
}

bool cg_shader::shader_host_nan_guard() {
    return frozen().h.nan_guard != 0;
}
