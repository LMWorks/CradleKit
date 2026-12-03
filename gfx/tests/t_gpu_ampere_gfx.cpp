// SPDX-License-Identifier: GPL-3.0-or-later
// The native Ampere front end's graphics-only instructions run on a GPU: hand-assembled NVN 2 stages (the control section
// and code area with its program header, as the console's driver hands them) translated by cg_shader_translate, drawn
// through Vulkan (dynamic rendering) into an 8 x 8 RGBA32_UINT target (and a D32_SFLOAT depth target), read back and
// compared with a model of each instruction from its documented semantics (nxnative's Ryujinx, Mesa NAK, Eden's
// Maxwell; no hardware: CUDA has no graphics, so these are the definitions' results, not the console's).
//
// The geometry: one triangle (-1, -1), (3, -1), (-1, 3) covering the target, w = 1, each vertex with a generic of its
// own position (x, y, 0.25, 1) and one of (10 + v, 20 + v, 30 + v, 40 + v); for the geometry stage a point the stage
// expands into a quad over the target's left half. An interpolated value is compared within 2^-16 (the rasteriser's
// interpolation, the only inexact step); everything else exactly. The y axis is taken from the first pixel (the model
// does not know whether the translator's position flips it), and has to hold for the whole image.
//
//   CG_TEST_VK_DEVICE=<name part>   the device (default: every one)
//   CG_TEST_SPV_DIR=<dir>           the stages' SPIR-V written there
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "cradlegfx/shader.h"
#include "gpu_harness.h"

namespace {

const char *TEST = "t_gpu_ampere_gfx";
constexpr uint32_t W = 8, H = 8, CLEAR = 0xdeadbeefu;
constexpr uint64_t G7 = 7ull << 12, RZ = 255;

struct Insn {
    uint64_t lo, hi;
};
Insn exit_() { return {0x94d | G7, 7ull << 23}; }
Insn bra_self() { return {0x947 | G7 | 0xfffffffffff0ull << 32, 0x0383ffffull}; }
// ALD Rd, a[addr] (count words, vertex in Rb) / AST a[addr], Rb (count words, vertex in Rc)
Insn ald(uint64_t rd, uint64_t addr, uint64_t count, uint64_t vtx = RZ, bool output = false) {
    return {0x321 | G7 | rd << 16 | RZ << 24 | vtx << 32 | addr << 40, (count - 1) << 10 | (output ? 1ull << 15 : 0)};
}
Insn ast(uint64_t addr, uint64_t rb, uint64_t count, uint64_t vtx = RZ) {
    return {0x322 | G7 | RZ << 24 | rb << 32 | addr << 40, vtx | (count - 1) << 10};
}
// IPA Rd, a[addr] at the location (0 default, 1 centroid, 2 offset in Rb) and frequency (0 pass, 1 constant)
Insn ipa(uint64_t rd, uint64_t addr, uint64_t loc = 0, uint64_t freq = 0, uint64_t rb = RZ) {
    return {0x326 | G7 | rd << 16 | RZ << 24 | rb << 32, addr / 4 | loc << 12 | freq << 14};
}
Insn mov_imm(uint64_t rd, uint32_t imm) { return {0x802 | G7 | rd << 16 | (uint64_t)imm << 32, 0xfull << 8}; }
Insn pixld(uint64_t rd, uint64_t mode) { return {0x925 | G7 | rd << 16, mode << 14 | 7ull << 17}; }
Insn ldtram(uint64_t rd, uint64_t addr, bool c) { return {0x3ad | G7 | rd << 16 | 63ull << 24, addr / 4 | (c ? 1ull << 8 : 0)}; }
Insn s2r(uint64_t rd, uint64_t sr) { return {0x919 | G7 | rd << 16, sr << 8}; }
Insn out(uint64_t rd, uint64_t mode) { return {0x924 | G7 | rd << 16 | RZ << 24, mode << 14}; }   // OUT Rd, RZ, 0
// FSETP.LT.AND P0, PT, Ra, 0, PT; @P0 KILL
Insn fsetp_lt0(uint64_t ra) { return {0x80b | G7 | ra << 24, 1ull << 12 | 7ull << 20 | 7ull << 23 | 0ull << 17}; }
Insn kill_p0() { return {0x95b | 0ull << 12, 7ull << 23}; }
// AST.P a[addr], Rb (a patch word); ALD / AST at a uniform register's address (0x521 / 0x522); UMOV URd, imm
Insn ast_patch(uint64_t addr, uint64_t rb) { return {0x322 | G7 | RZ << 24 | rb << 32 | addr << 40, RZ | 1ull << 12}; }
Insn ald_ur(uint64_t rd, uint64_t ur, uint64_t off, uint64_t count) {
    return {0x521 | G7 | rd << 16 | ur << 24 | RZ << 32 | off << 40, (count - 1) << 10};
}
Insn ast_ur(uint64_t ur, uint64_t off, uint64_t rb, uint64_t count) {
    return {0x522 | G7 | ur << 24 | rb << 32 | off << 40, RZ | (count - 1) << 10};
}
Insn umov(uint64_t urd, uint32_t imm) { return {0x882 | G7 | urd << 16 | (uint64_t)imm << 32, 0}; }
// FADD Rd, Ra, Rb (b negated with nb); FADD Rd, -Ra, imm; FFMA Rd, Ra, Rb, Rc
Insn fadd(uint64_t rd, uint64_t ra, uint64_t rb, bool nb = false) {
    return {0x221 | G7 | rd << 16 | ra << 24 | rb << 32 | (nb ? 1ull << 63 : 0), 0};
}
Insn fadd_neg_imm(uint64_t rd, uint64_t ra, float imm) {
    uint32_t u;
    memcpy(&u, &imm, 4);
    return {0x421 | G7 | rd << 16 | ra << 24 | (uint64_t)u << 32, 1ull << 8};
}
Insn fmul(uint64_t rd, uint64_t ra, uint64_t rb) { return {0x220 | G7 | rd << 16 | ra << 24 | rb << 32, 4ull << 20}; }   // (84-86: no scale)
Insn ffma(uint64_t rd, uint64_t ra, uint64_t rb, uint64_t rc) { return {0x223 | G7 | rd << 16 | ra << 24 | rb << 32, rc}; }

// ---- the stages' bytes: control section and code area (the program header, then the instructions)
struct Stage {
    std::vector<uint8_t> ctl, code;
};
Stage make_stage(CgShaderStage stage, const uint8_t *sph, const std::vector<Insn> &insns) {
    Stage s;
    s.ctl.assign(CG_SHADER_CONTROL_SIZE, 0);
    s.code.assign(0x80, 0);
    memcpy(s.code.data(), sph, 0x80);
    std::vector<Insn> all = insns;
    all.push_back(exit_());
    all.push_back(bra_self());
    for (const Insn &i : all) {
        uint8_t b[16];
        memcpy(b, &i.lo, 8), memcpy(b + 8, &i.hi, 8);
        s.code.insert(s.code.end(), b, b + 16);
    }
    auto put32 = [&](uint32_t at, uint32_t v) { memcpy(s.ctl.data() + at, &v, 4); };
    put32(0, 0x98761234), put32(4, 0xc9);
    put32(0x38, (uint32_t)s.code.size()), put32(0x40, (uint32_t)s.code.size()), put32(0x44, (uint32_t)s.code.size());
    const uint16_t st = (uint16_t)stage;
    memcpy(s.ctl.data() + 0x56, &st, 2);
    return s;
}

// Program headers (Eden's program_header.h): word 0 the header type (1 VTG, 2 PS), version 3, the shader type
struct Sph {
    uint8_t b[0x80] = {};
    explicit Sph(CgShaderStage stage) {
        static const uint32_t kType[] = {1, 5, 4, 2, 3};
        const uint32_t w0 = (stage == CG_SHADER_FRAGMENT ? 2u : 1u) | 3u << 5 | kType[stage] << 10;
        memcpy(b, &w0, 4);
    }
    void word(uint32_t i, uint32_t v) { memcpy(b + 4 * i, &v, 4); }
    // VTG: generic i's four components read / written; the position read / written
    void vtg_in(uint32_t i) { b[0x18 + i / 2] |= (uint8_t)(0xf << (i % 2 * 4)); }
    void vtg_out(uint32_t i) { b[0x36 + i / 2] |= (uint8_t)(0xf << (i % 2 * 4)); }
    void vtg_pos_in() { b[0x17] |= 0xf0; }
    void vtg_pos_out() { b[0x35] |= 0xf0; }
    // PS: generic i's components interpolated (2 perspective, 1 constant), the position read, target 0, depth
    void ps_in(uint32_t i, uint8_t mode) { b[0x18 + i] = (uint8_t)(mode | mode << 2 | mode << 4 | mode << 6); }
    void ps_pos() { b[0x17] |= 0xf0; }
    void ps_target0() { b[0x48] |= 0xf; }
    void ps_depth() { b[0x4c] |= 2; }
};

// ---- the device

#define T_DEV_FNS(X)                  \
    X(vkCreateShaderModule)           \
    X(vkCmdBindIndexBuffer)           \
    X(vkCmdDrawIndexed)               \
    X(vkDestroyShaderModule)          \
    X(vkCreateDescriptorSetLayout)    \
    X(vkDestroyDescriptorSetLayout)   \
    X(vkCreatePipelineLayout)         \
    X(vkDestroyPipelineLayout)        \
    X(vkCreateGraphicsPipelines)      \
    X(vkDestroyPipeline)              \
    X(vkCreateDescriptorPool)         \
    X(vkDestroyDescriptorPool)        \
    X(vkAllocateDescriptorSets)       \
    X(vkUpdateDescriptorSets)         \
    X(vkCmdBindPipeline)              \
    X(vkCmdBindDescriptorSets)        \
    X(vkCmdPushConstants)             \
    X(vkCmdBindVertexBuffers)         \
    X(vkCmdBeginRendering)            \
    X(vkCmdEndRendering)              \
    X(vkCmdDraw)                      \
    X(vkCreateComputePipelines)       \
    X(vkCmdDispatch)                  \
    X(vkCmdDrawIndirect)

struct Dev {
#define T_MEMBER(n) PFN_##n n;
    T_DEV_FNS(T_MEMBER)
#undef T_MEMBER
    bool geometry = false, tessellation = false, barycentric = false, vertex_stores = false, output_layer = false;
    VkDriverId driver = (VkDriverId)0;
    CgShaderHost host{};
};

// Like gh_open, with every feature the device has (Vulkan 1.3's dynamic rendering among them) and the fragment
// barycentrics' extension where there is one
bool open_device(Gh *g, uint32_t i, Dev *d) {
    g->pd = g->phys[i];
    g->vk.vkGetPhysicalDeviceProperties(g->pd, &g->props);
    g->vk.vkGetPhysicalDeviceMemoryProperties(g->pd, &g->mem);
    g->dev_api = g->props.apiVersion < g->api ? g->props.apiVersion : g->api;
    const char *want = getenv("CG_TEST_VK_DEVICE");
    if (want && *want && !strstr(g->props.deviceName, want)) return false;
    if (g->dev_api < VK_API_VERSION_1_3) {
        printf("%s: %s: skipped: Vulkan 1.3 needed (dynamic rendering)\n", TEST, g->props.deviceName);
        return false;
    }
    uint32_t nq = 0;
    g->vk.vkGetPhysicalDeviceQueueFamilyProperties(g->pd, &nq, NULL);
    VkQueueFamilyProperties qf[16];
    if (nq > 16) nq = 16;
    g->vk.vkGetPhysicalDeviceQueueFamilyProperties(g->pd, &nq, qf);
    g->family = UINT32_MAX;
    for (uint32_t q = 0; q < nq && g->family == UINT32_MAX; q++)
        if (qf[q].queueFlags & VK_QUEUE_GRAPHICS_BIT) g->family = q;
    if (g->family == UINT32_MAX) return false;
    uint32_t n = 0;
    g->vk.vkEnumerateDeviceExtensionProperties(g->pd, NULL, &n, NULL);
    std::vector<VkExtensionProperties> e(n ? n : 1);
    g->vk.vkEnumerateDeviceExtensionProperties(g->pd, NULL, &n, e.data());
    static const char *exts[4];
    uint32_t ne = 0;
    const bool bary_ext = gh_has_ext(e.data(), n, "VK_KHR_fragment_shader_barycentric");
    if (bary_ext) exts[ne++] = "VK_KHR_fragment_shader_barycentric";
    if (gh_has_ext(e.data(), n, "VK_KHR_portability_subset")) exts[ne++] = "VK_KHR_portability_subset";
    auto f2fn = (PFN_vkGetPhysicalDeviceFeatures2)g->vk.vkGetInstanceProcAddr(g->instance, "vkGetPhysicalDeviceFeatures2");
    if (!f2fn) return false;
    VkPhysicalDeviceFragmentShaderBarycentricFeaturesKHR bary = {
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADER_BARYCENTRIC_FEATURES_KHR};
    VkPhysicalDeviceVulkan13Features f13 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    VkPhysicalDeviceVulkan12Features f12 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceVulkan11Features f11 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    VkPhysicalDeviceFeatures2 f2 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    f2.pNext = &f11, f11.pNext = &f12, f12.pNext = &f13;
    if (bary_ext) f13.pNext = &bary;
    f2fn(g->pd, &f2);
    f2.features.robustBufferAccess = VK_FALSE;
    f13.robustImageAccess = VK_FALSE;
    if (!f13.dynamicRendering) {
        printf("%s: %s: skipped: no dynamic rendering\n", TEST, g->props.deviceName);
        return false;
    }
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qi = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, NULL, 0, g->family, 1, &prio};
    VkDeviceCreateInfo di = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &f2, 0, 1, &qi, 0, NULL, ne, exts, NULL};
    if (g->vk.vkCreateDevice(g->pd, &di, NULL, &g->dev) != VK_SUCCESS) return false;
#define GH_LOADD(n) g->vk.n = (PFN_##n)g->vk.vkGetDeviceProcAddr(g->dev, #n);
    GH_DEVICE_FNS(GH_LOADD)
#undef GH_LOADD
#define T_LOADD(n) d->n = (PFN_##n)g->vk.vkGetDeviceProcAddr(g->dev, #n);
    T_DEV_FNS(T_LOADD)
#undef T_LOADD
    g->vk.vkGetDeviceQueue(g->dev, g->family, 0, &g->queue);
    VkCommandPoolCreateInfo pi = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, NULL,
                                  VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, g->family};
    g->vk.vkCreateCommandPool(g->dev, &pi, NULL, &g->pool);
    VkCommandBufferAllocateInfo ai = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, NULL, g->pool,
                                      VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
    g->vk.vkAllocateCommandBuffers(g->dev, &ai, &g->cmd);
    d->geometry = f2.features.geometryShader, d->tessellation = f2.features.tessellationShader;
    d->barycentric = bary_ext && bary.fragmentShaderBarycentric;
    d->vertex_stores = f2.features.vertexPipelineStoresAndAtomics;
    if (auto p2 = (PFN_vkGetPhysicalDeviceProperties2)g->vk.vkGetInstanceProcAddr(g->instance, "vkGetPhysicalDeviceProperties2")) {
        VkPhysicalDeviceVulkan12Properties p12 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES};
        VkPhysicalDeviceProperties2 pp = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &p12};
        p2(g->pd, &pp);
        d->driver = p12.driverID;
        d->host.no_denorm_flush32 = !p12.shaderDenormFlushToZeroFloat32;
        d->host.no_denorm_preserve32 = !p12.shaderDenormPreserveFloat32;
        d->host.no_signed_zero16 = !p12.shaderSignedZeroInfNanPreserveFloat16;
        d->host.no_signed_zero32 = !p12.shaderSignedZeroInfNanPreserveFloat32;
    }
    d->output_layer = f12.shaderOutputLayer;
    CgShaderHost &h = d->host;
    h.spirv_version = 0x00010600;
    h.storage_alignment = (uint32_t)g->props.limits.minStorageBufferOffsetAlignment;
    h.float16 = f12.shaderFloat16, h.int8 = f12.shaderInt8, h.int16 = f2.features.shaderInt16;
    h.float64 = f2.features.shaderFloat64;
    h.fragment_barycentric = d->barycentric;
    printf("%s: device %s (Vulkan %u.%u): geometry %d tessellation %d barycentrics %d\n", TEST, g->props.deviceName,
           VK_VERSION_MAJOR(g->dev_api), VK_VERSION_MINOR(g->dev_api), d->geometry, d->tessellation, d->barycentric);
    return true;
}

// ---- a draw

struct Translated {
    std::vector<uint32_t> spv;
    std::vector<CgShaderResource> res;
    uint32_t push = 0;
    std::string why;
    // geometry emulation (CgShaderReflection.emulation_*)
    uint32_t region = 0, list = 0, input_vertices = 0, invocations = 0, workgroup = 0;
};

Translated translate(const Stage &s, const CgShaderStageInfo &info, const char *name) {
    Translated t;
    CgShaderCode c = {s.ctl.data(), s.code.data(), (uint32_t)s.code.size(), CG_SHADER_CONTROL_SIZE};
    CgShaderResult *r = NULL;
    const CgShaderStatus st = cg_shader_translate(&c, &info, NULL, 0, &r);
    if (st != CG_SHADER_OK) {
        t.why = std::string(cg_shader_status_name(st)) + ": " + cg_shader_reason(r);
        cg_shader_free(r);
        return t;
    }
    size_t words = 0;
    const uint32_t *spv = cg_shader_spirv(r, &words);
    t.spv.assign(spv, spv + words);
    const CgShaderReflection *rf = cg_shader_reflection(r);
    t.res.assign(rf->resources, rf->resources + rf->resource_count);
    t.push = rf->push_constant_bytes;
    t.region = rf->emulation_region_vertices, t.list = rf->emulation_topology;
    t.input_vertices = rf->emulation_input_vertices, t.invocations = rf->geometry_invocations;
    t.workgroup = rf->emulation_workgroup;
    if (const char *dir = getenv("CG_TEST_SPV_DIR")) {
        std::string p = std::string(dir) + "/" + name + ".spv";
        if (FILE *f = fopen(p.c_str(), "wb")) fwrite(spv, 4, words, f), fclose(f);
    }
    cg_shader_free(r);
    return t;
}

struct Draw {
    std::vector<std::pair<VkShaderStageFlagBits, Stage>> stages;
    CgShaderStageInfo fs_info{};
    VkPrimitiveTopology topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    uint32_t patch_points = 0;
    std::vector<float> vertices;   // three vec4 locations a vertex: position, generic 1, generic 2
    uint32_t vertex_count = 3;
    bool depth = false;
    uint8_t gs_input = CG_SHADER_POINTS;   // the geometry stage's input topology (a list: the draw's topology)
    uint32_t gs_previous_generics = 0;     // CgShaderStageInfo.previous_generics of the geometry stage
    uint32_t layers = 1;                   // the colour target's layers (Image.color: one after the other)
    float vs_point_size = 0;               // CgShaderStageInfo.point_size of the vertex stage
};

struct Image {
    std::vector<uint32_t> color;   // W * H * 4
    std::vector<float> depth;      // W * H
};

// The colour target: RGBA32_UINT, W x H, `layers` layers
struct Target {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    uint32_t layers = 1;
};

bool target_create(Gh *g, Target *t, uint32_t layers) {
    t->layers = layers;
    VkImageCreateInfo ci = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ci.imageType = VK_IMAGE_TYPE_2D, ci.format = VK_FORMAT_R32G32B32A32_UINT, ci.extent = {W, H, 1};
    ci.mipLevels = 1, ci.arrayLayers = layers, ci.samples = VK_SAMPLE_COUNT_1_BIT, ci.tiling = VK_IMAGE_TILING_OPTIMAL;
    ci.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    if (g->vk.vkCreateImage(g->dev, &ci, NULL, &t->image) != VK_SUCCESS) return false;
    VkMemoryRequirements req;
    g->vk.vkGetImageMemoryRequirements(g->dev, t->image, &req);
    VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, NULL, req.size,
                               gh_memtype(g, req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
    if (g->vk.vkAllocateMemory(g->dev, &ai, NULL, &t->memory) != VK_SUCCESS) return false;
    g->vk.vkBindImageMemory(g->dev, t->image, t->memory, 0);
    VkImageViewCreateInfo vi = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vi.image = t->image, vi.viewType = layers > 1 ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
    vi.format = ci.format, vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, layers};
    return g->vk.vkCreateImageView(g->dev, &vi, NULL, &t->view) == VK_SUCCESS;
}

void target_free(Gh *g, Target *t) {
    if (t->view) g->vk.vkDestroyImageView(g->dev, t->view, NULL);
    if (t->image) g->vk.vkDestroyImage(g->dev, t->image, NULL);
    if (t->memory) g->vk.vkFreeMemory(g->dev, t->memory, NULL);
}

void target_barrier(Gh *g, VkCommandBuffer cmd, const Target &t, VkImageLayout from, VkImageLayout to) {
    VkImageMemoryBarrier b = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT, b.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    b.oldLayout = from, b.newLayout = to;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = t.image, b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, t.layers};
    g->vk.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, NULL, 0,
                               NULL, 1, &b);
}

// Every layer, from GENERAL, into out (W * H * 4 words a layer)
bool target_download(Gh *g, const Target &t, std::vector<uint32_t> &out) {
    GhBuffer s;
    const VkDeviceSize bytes = (VkDeviceSize)W * H * 16 * t.layers;
    if (!gh_buffer(g, &s, bytes, 0)) return false;
    VkCommandBuffer cmd = gh_begin(g);
    target_barrier(g, cmd, t, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    VkBufferImageCopy c = {};
    c.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, t.layers};
    c.imageExtent = {W, H, 1};
    g->vk.vkCmdCopyImageToBuffer(cmd, t.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, s.buffer, 1, &c);
    const bool ok = gh_submit(g);
    if (ok) out.assign((const uint32_t *)s.map, (const uint32_t *)s.map + bytes / 4);
    gh_buffer_free(g, &s);
    return ok;
}

CgShaderStage stage_of(VkShaderStageFlagBits s) {
    switch (s) {
    case VK_SHADER_STAGE_VERTEX_BIT: return CG_SHADER_VERTEX;
    case VK_SHADER_STAGE_FRAGMENT_BIT: return CG_SHADER_FRAGMENT;
    case VK_SHADER_STAGE_GEOMETRY_BIT: return CG_SHADER_GEOMETRY;
    case VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT: return CG_SHADER_TESS_CONTROL;
    default: return CG_SHADER_TESS_EVAL;
    }
}

// Translates the stages, draws, reads the targets back; "" or why not
std::string run(Gh *g, Dev *d, const Draw &dr, const char *name, Image &img) {
    std::vector<Translated> ts;
    for (const auto &[flag, st] : dr.stages) {
        CgShaderStageInfo info{};
        if (flag == VK_SHADER_STAGE_FRAGMENT_BIT) info = dr.fs_info;
        if (flag == VK_SHADER_STAGE_VERTEX_BIT) info.point_size = dr.vs_point_size;
        if (flag == VK_SHADER_STAGE_GEOMETRY_BIT) info.input_topology = dr.gs_input, info.previous_generics = dr.gs_previous_generics;
        if (flag == VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT)
            info.tess_primitive = CG_SHADER_TESS_TRIANGLES, info.tess_spacing = CG_SHADER_SPACING_EQUAL;
        const std::string n = std::string(name) + "_" + std::to_string((int)stage_of(flag));
        ts.push_back(translate(st, info, n.c_str()));
        if (!ts.back().why.empty()) return "translation: " + ts.back().why;
    }
    // the bindings: every stage's uniform buffers as zeros (the programs read none they need)
    std::vector<VkDescriptorSetLayoutBinding> lb;
    uint32_t push = 0;
    for (const Translated &t : ts) {
        push = t.push > push ? t.push : push;
        for (const CgShaderResource &r : t.res) {
            if (r.kind != CG_SHADER_RES_UNIFORM) return "a resource other than a uniform buffer";
            bool have = false;
            for (auto &b : lb) have |= b.binding == r.binding;
            if (!have) lb.push_back({r.binding, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_ALL_GRAPHICS, NULL});
        }
    }
    GhBuffer ubo, vbo;
    if (!gh_buffer(g, &ubo, 65536, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT) ||
        !gh_buffer(g, &vbo, dr.vertices.size() * 4 + 16, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT))
        return "buffers";
    memset(ubo.map, 0, 65536);
    memcpy(vbo.map, dr.vertices.data(), dr.vertices.size() * 4);
    Target color;
    if (!target_create(g, &color, dr.layers)) return "colour target";
    // the depth target (D32_SFLOAT, cleared to 1)
    VkImage dimg = VK_NULL_HANDLE;
    VkImageView dview = VK_NULL_HANDLE;
    VkDeviceMemory dmem = VK_NULL_HANDLE;
    if (dr.depth) {
        VkImageCreateInfo ci = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ci.imageType = VK_IMAGE_TYPE_2D, ci.format = VK_FORMAT_D32_SFLOAT, ci.extent = {W, H, 1};
        ci.mipLevels = ci.arrayLayers = 1, ci.samples = VK_SAMPLE_COUNT_1_BIT, ci.tiling = VK_IMAGE_TILING_OPTIMAL;
        ci.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        g->vk.vkCreateImage(g->dev, &ci, NULL, &dimg);
        VkMemoryRequirements req;
        g->vk.vkGetImageMemoryRequirements(g->dev, dimg, &req);
        VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, NULL, req.size,
                                   gh_memtype(g, req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
        g->vk.vkAllocateMemory(g->dev, &ai, NULL, &dmem);
        g->vk.vkBindImageMemory(g->dev, dimg, dmem, 0);
        VkImageViewCreateInfo vi = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vi.image = dimg, vi.viewType = VK_IMAGE_VIEW_TYPE_2D, vi.format = VK_FORMAT_D32_SFLOAT;
        vi.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
        g->vk.vkCreateImageView(g->dev, &vi, NULL, &dview);
    }
    // the pipeline
    std::vector<VkShaderModule> mods;
    std::vector<VkPipelineShaderStageCreateInfo> psci;
    for (size_t i = 0; i < ts.size(); i++) {
        VkShaderModuleCreateInfo mi = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, NULL, 0, ts[i].spv.size() * 4,
                                       ts[i].spv.data()};
        VkShaderModule m = VK_NULL_HANDLE;
        d->vkCreateShaderModule(g->dev, &mi, NULL, &m);
        mods.push_back(m);
        VkPipelineShaderStageCreateInfo s = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        s.stage = dr.stages[i].first, s.module = m, s.pName = "main";
        psci.push_back(s);
    }
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkDescriptorSetLayoutCreateInfo li = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, NULL, 0,
                                          (uint32_t)lb.size(), lb.data()};
    d->vkCreateDescriptorSetLayout(g->dev, &li, NULL, &dsl);
    VkPushConstantRange pcr = {VK_SHADER_STAGE_ALL_GRAPHICS, 0, push};
    VkPipelineLayoutCreateInfo pli = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, NULL, 0, 1, &dsl, push ? 1u : 0u, &pcr};
    VkPipelineLayout pl = VK_NULL_HANDLE;
    d->vkCreatePipelineLayout(g->dev, &pli, NULL, &pl);
    VkVertexInputBindingDescription vb = {0, 48, VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription va[3];
    for (uint32_t k = 0; k < 3; k++) va[k] = {k, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 16 * k};
    VkPipelineVertexInputStateCreateInfo vis = {VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO, NULL, 0, 1, &vb,
                                                3, va};
    VkPipelineInputAssemblyStateCreateInfo ias = {VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, NULL, 0,
                                                  dr.topology, VK_FALSE};
    VkPipelineTessellationStateCreateInfo tss = {VK_STRUCTURE_TYPE_PIPELINE_TESSELLATION_STATE_CREATE_INFO, NULL, 0,
                                                 dr.patch_points};
    VkViewport vp = {0, 0, (float)W, (float)H, 0, 1};
    VkRect2D sc = {{0, 0}, {W, H}};
    VkPipelineViewportStateCreateInfo vps = {VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, NULL, 0, 1, &vp, 1, &sc};
    VkPipelineRasterizationStateCreateInfo rs = {VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rs.polygonMode = VK_POLYGON_MODE_FILL, rs.cullMode = VK_CULL_MODE_NONE, rs.lineWidth = 1;
    VkPipelineMultisampleStateCreateInfo ms = {VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineDepthStencilStateCreateInfo ds = {VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    ds.depthTestEnable = ds.depthWriteEnable = dr.depth, ds.depthCompareOp = VK_COMPARE_OP_ALWAYS;
    VkPipelineColorBlendAttachmentState cba = {};
    cba.colorWriteMask = 0xf;
    VkPipelineColorBlendStateCreateInfo cbs = {VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    cbs.attachmentCount = 1, cbs.pAttachments = &cba;
    const VkFormat cf = VK_FORMAT_R32G32B32A32_UINT;
    VkPipelineRenderingCreateInfo pri = {VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO, NULL, 0, 1, &cf,
                                         dr.depth ? VK_FORMAT_D32_SFLOAT : VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED};
    VkGraphicsPipelineCreateInfo gpi = {VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &pri};
    gpi.stageCount = (uint32_t)psci.size(), gpi.pStages = psci.data();
    gpi.pVertexInputState = &vis, gpi.pInputAssemblyState = &ias, gpi.pTessellationState = dr.patch_points ? &tss : NULL;
    gpi.pViewportState = &vps, gpi.pRasterizationState = &rs, gpi.pMultisampleState = &ms;
    gpi.pDepthStencilState = &ds, gpi.pColorBlendState = &cbs, gpi.layout = pl;
    VkPipeline pipe = VK_NULL_HANDLE;
    std::string why;
    if (d->vkCreateGraphicsPipelines(g->dev, VK_NULL_HANDLE, 1, &gpi, NULL, &pipe) != VK_SUCCESS) why = "pipeline creation";
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VkDescriptorSet set = VK_NULL_HANDLE;
    if (why.empty() && !lb.empty()) {
        VkDescriptorPoolSize ps = {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, (uint32_t)lb.size()};
        VkDescriptorPoolCreateInfo dpi = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, NULL, 0, 1, 1, &ps};
        d->vkCreateDescriptorPool(g->dev, &dpi, NULL, &pool);
        VkDescriptorSetAllocateInfo dai = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, NULL, pool, 1, &dsl};
        d->vkAllocateDescriptorSets(g->dev, &dai, &set);
        VkDescriptorBufferInfo bi = {ubo.buffer, 0, 65536};
        for (auto &b : lb) {
            VkWriteDescriptorSet wr = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, set, b.binding, 0, 1,
                                       VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, NULL, &bi, NULL};
            d->vkUpdateDescriptorSets(g->dev, 1, &wr, 0, NULL);
        }
    }
    if (why.empty()) {
        VkCommandBuffer cmd = gh_begin(g);
        target_barrier(g, cmd, color, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
        if (dr.depth) {
            VkImageMemoryBarrier b = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
            b.dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
            b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, b.newLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
            b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b.image = dimg, b.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
            g->vk.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0,
                                       NULL, 0, NULL, 1, &b);
        }
        VkRenderingAttachmentInfo ca = {VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        ca.imageView = color.view, ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        ca.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        for (int k = 0; k < 4; k++) ca.clearValue.color.uint32[k] = CLEAR;
        VkRenderingAttachmentInfo da = {VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        da.imageView = dview, da.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
        da.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, da.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        da.clearValue.depthStencil.depth = 1.0f;
        VkRenderingInfo ri = {VK_STRUCTURE_TYPE_RENDERING_INFO, NULL, 0, sc, dr.layers, 0, 1, &ca, dr.depth ? &da : NULL, NULL};
        d->vkCmdBeginRendering(cmd, &ri);
        d->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        if (set) d->vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pl, 0, 1, &set, 0, NULL);
        if (push) {
            std::vector<uint8_t> zeros(push, 0);
            d->vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_ALL_GRAPHICS, 0, push, zeros.data());
        }
        VkDeviceSize off = 0;
        d->vkCmdBindVertexBuffers(cmd, 0, 1, &vbo.buffer, &off);
        d->vkCmdDraw(cmd, dr.vertex_count, 1, 0, 0);
        d->vkCmdEndRendering(cmd);
        target_barrier(g, cmd, color, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL);
        if (!gh_submit(g)) why = "device lost";
    }
    if (why.empty()) {
        if (!target_download(g, color, img.color)) why = "readback";
    }
    if (why.empty() && dr.depth) {
        GhBuffer s;
        gh_buffer(g, &s, W * H * 4, 0);
        VkCommandBuffer cmd = gh_begin(g);
        VkImageMemoryBarrier b = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        b.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT, b.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        b.oldLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = dimg, b.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
        g->vk.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, NULL,
                                   0, NULL, 1, &b);
        VkBufferImageCopy c = {};
        c.imageSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1};
        c.imageExtent = {W, H, 1};
        g->vk.vkCmdCopyImageToBuffer(cmd, dimg, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, s.buffer, 1, &c);
        if (gh_submit(g)) img.depth.assign((float *)s.map, (float *)s.map + W * H);
        else why = "depth readback";
        gh_buffer_free(g, &s);
    }
    if (pool) d->vkDestroyDescriptorPool(g->dev, pool, NULL);
    if (pipe) d->vkDestroyPipeline(g->dev, pipe, NULL);
    d->vkDestroyPipelineLayout(g->dev, pl, NULL);
    d->vkDestroyDescriptorSetLayout(g->dev, dsl, NULL);
    for (VkShaderModule m : mods) d->vkDestroyShaderModule(g->dev, m, NULL);
    if (dview) g->vk.vkDestroyImageView(g->dev, dview, NULL);
    if (dimg) g->vk.vkDestroyImage(g->dev, dimg, NULL);
    if (dmem) g->vk.vkFreeMemory(g->dev, dmem, NULL);
    target_free(g, &color);
    gh_buffer_free(g, &ubo);
    gh_buffer_free(g, &vbo);
    return why;
}

// ---- a draw through the geometry emulation (gfx/shader/README.md, "Geometry emulation"): the vertex stage stores
// its outputs (B0) in a pass of its own with the rasteriser off, the geometry stage's compute program writes the list
// (B2) and the draw's arguments (B3) for the primitives B1 lists, the draw stage and the pixel stage draw it indirectly

// One pipeline's descriptor set: uniform buffers zeros, the emulation's storage buffers (bank 254) by their offset
struct Bound {
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VkDescriptorSet set = VK_NULL_HANDLE;
    uint32_t push = 0;
    VkShaderStageFlags stages = 0;
};

// (storage: bank 254's buffers by their offset: the geometry emulation's and vertex pulling's)
std::string bind(Gh *g, Dev *d, const std::vector<const Translated *> &ts, VkShaderStageFlags stages, VkBuffer ubo,
                 const std::vector<std::pair<uint32_t, VkBuffer>> &storage, VkDescriptorPool pool, Bound &b) {
    std::vector<VkDescriptorSetLayoutBinding> lb;
    std::vector<VkDescriptorBufferInfo> infos;
    std::vector<VkDescriptorType> types;
    infos.reserve(64);
    b.stages = stages;
    for (const Translated *t : ts) {
        b.push = t->push > b.push ? t->push : b.push;
        for (const CgShaderResource &r : t->res) {
            VkDescriptorType type;
            VkDescriptorBufferInfo bi;
            if (r.kind == CG_SHADER_RES_UNIFORM) type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, bi = {ubo, 0, 65536};
            else if (r.kind == CG_SHADER_RES_STORAGE && r.bank == 254) {
                VkBuffer buf = VK_NULL_HANDLE;
                for (auto &[off, sb] : storage)
                    if (off == r.offset) buf = sb;
                if (!buf) return "a bank 254 storage buffer the draw has none for";
                type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, bi = {buf, 0, VK_WHOLE_SIZE};
            } else return "a resource other than a uniform buffer or bank 254's";
            bool have = false;
            for (size_t k = 0; k < lb.size(); k++)
                if (lb[k].binding == r.binding) {
                    if (types[k] != type || infos[k].buffer != bi.buffer) return "two stages' resources at one binding";
                    have = true;
                }
            if (!have) lb.push_back({r.binding, type, 1, stages, NULL}), infos.push_back(bi), types.push_back(type);
        }
    }
    VkDescriptorSetLayoutCreateInfo li = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, NULL, 0, (uint32_t)lb.size(),
                                          lb.data()};
    d->vkCreateDescriptorSetLayout(g->dev, &li, NULL, &b.dsl);
    VkPushConstantRange pcr = {stages, 0, b.push};
    VkPipelineLayoutCreateInfo pli = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, NULL, 0, 1, &b.dsl, b.push ? 1u : 0u, &pcr};
    d->vkCreatePipelineLayout(g->dev, &pli, NULL, &b.pl);
    VkDescriptorSetAllocateInfo dai = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, NULL, pool, 1, &b.dsl};
    if (d->vkAllocateDescriptorSets(g->dev, &dai, &b.set) != VK_SUCCESS) return "descriptor set";
    for (size_t k = 0; k < lb.size(); k++) {
        VkWriteDescriptorSet wr = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, b.set, lb[k].binding, 0, 1, types[k], NULL,
                                   &infos[k], NULL};
        d->vkUpdateDescriptorSets(g->dev, 1, &wr, 0, NULL);
    }
    return "";
}

VkShaderModule module_of(Gh *g, Dev *d, const Translated &t) {
    VkShaderModuleCreateInfo mi = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, NULL, 0, t.spv.size() * 4, t.spv.data()};
    VkShaderModule m = VK_NULL_HANDLE;
    d->vkCreateShaderModule(g->dev, &mi, NULL, &m);
    return m;
}

// A graphics pipeline of the given stages: the harness's vertex buffer layout when vertex_input, else none
VkPipeline graphics(Gh *g, Dev *d, const std::vector<std::pair<VkShaderStageFlagBits, VkShaderModule>> &stages,
                    bool vertex_input, VkPrimitiveTopology topology, bool discard, VkPipelineLayout pl,
                    const VkPipelineVertexInputStateCreateInfo *custom_input = nullptr) {
    std::vector<VkPipelineShaderStageCreateInfo> psci;
    for (auto [flag, m] : stages) {
        VkPipelineShaderStageCreateInfo s = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        s.stage = flag, s.module = m, s.pName = "main";
        psci.push_back(s);
    }
    VkVertexInputBindingDescription vb = {0, 48, VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription va[3];
    for (uint32_t k = 0; k < 3; k++) va[k] = {k, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 16 * k};
    VkPipelineVertexInputStateCreateInfo vis = {VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO, NULL, 0,
                                                vertex_input ? 1u : 0u, &vb, vertex_input ? 3u : 0u, va};
    VkPipelineInputAssemblyStateCreateInfo ias = {VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, NULL, 0,
                                                  topology, VK_FALSE};
    VkViewport vp = {0, 0, (float)W, (float)H, 0, 1};
    VkRect2D sc = {{0, 0}, {W, H}};
    VkPipelineViewportStateCreateInfo vps = {VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, NULL, 0, 1, &vp, 1, &sc};
    VkPipelineRasterizationStateCreateInfo rs = {VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rs.polygonMode = VK_POLYGON_MODE_FILL, rs.cullMode = VK_CULL_MODE_NONE, rs.lineWidth = 1;
    rs.rasterizerDiscardEnable = discard;
    VkPipelineMultisampleStateCreateInfo ms = {VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineDepthStencilStateCreateInfo ds = {VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    VkPipelineColorBlendAttachmentState cba = {};
    cba.colorWriteMask = 0xf;
    VkPipelineColorBlendStateCreateInfo cbs = {VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    cbs.attachmentCount = 1, cbs.pAttachments = &cba;
    const VkFormat cf = VK_FORMAT_R32G32B32A32_UINT;
    VkPipelineRenderingCreateInfo pri = {VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO, NULL, 0, 1, &cf,
                                         VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED};
    VkGraphicsPipelineCreateInfo gpi = {VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &pri};
    gpi.stageCount = (uint32_t)psci.size(), gpi.pStages = psci.data();
    gpi.pVertexInputState = custom_input ? custom_input : &vis, gpi.pInputAssemblyState = &ias;
    gpi.pViewportState = &vps, gpi.pRasterizationState = &rs, gpi.pMultisampleState = &ms;
    gpi.pDepthStencilState = &ds, gpi.pColorBlendState = &cbs, gpi.layout = pl;
    VkPipeline pipe = VK_NULL_HANDLE;
    if (d->vkCreateGraphicsPipelines(g->dev, VK_NULL_HANDLE, 1, &gpi, NULL, &pipe) != VK_SUCCESS) return VK_NULL_HANDLE;
    return pipe;
}

void memory_barrier(Gh *g, VkCommandBuffer cmd, VkPipelineStageFlags from, VkPipelineStageFlags to, VkAccessFlags dst) {
    VkMemoryBarrier mb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL, VK_ACCESS_SHADER_WRITE_BIT, dst};
    g->vk.vkCmdPipelineBarrier(cmd, from, to, 0, 1, &mb, 0, NULL, 0, NULL);
}

// dr.stages: vertex, geometry, fragment
std::string run_emulated(Gh *g, Dev *d, const Draw &dr, const char *name, Image &img) {
    if (dr.stages.size() != 3 || dr.stages[1].first != VK_SHADER_STAGE_GEOMETRY_BIT) return "not a vertex-geometry-pixel draw";
    if (!d->vertex_stores) return "not run: no vertexPipelineStoresAndAtomics";
    if (dr.layers > 1 && !d->output_layer) return "not run: no shaderOutputLayer";
    const std::string n = name;
    CgShaderStageInfo vi{}, ci{}, di{};
    vi.geometry_emulation = 1;
    ci.geometry_emulation = 1, ci.input_topology = dr.gs_input, ci.previous_generics = dr.gs_previous_generics;
    di.geometry_emulation = 2, di.input_topology = dr.gs_input, di.previous_generics = dr.gs_previous_generics;
    const Translated vs = translate(dr.stages[0].second, vi, (n + "_vs_store").c_str());
    const Translated cs = translate(dr.stages[1].second, ci, (n + "_gs_compute").c_str());
    const Translated ds = translate(dr.stages[1].second, di, (n + "_gs_draw").c_str());
    const Translated fs = translate(dr.stages[2].second, dr.fs_info, (n + "_fs").c_str());
    for (const Translated *t : {&vs, &cs, &ds, &fs})
        if (!t->why.empty()) return "translation: " + t->why;
    const uint32_t v = cs.input_vertices, inv = cs.invocations ? cs.invocations : 1;
    const uint32_t prims = dr.vertex_count / v, groups = (prims + cs.workgroup - 1) / cs.workgroup;
    const VkPrimitiveTopology draw_topology = ds.list == 0   ? VK_PRIMITIVE_TOPOLOGY_POINT_LIST
                                              : ds.list == 1 ? VK_PRIMITIVE_TOPOLOGY_LINE_LIST
                                                             : VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    GhBuffer ubo, vbo, emu[4];
    const VkBufferUsageFlags st = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    if (!gh_buffer(g, &ubo, 65536, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT) ||
        !gh_buffer(g, &vbo, dr.vertices.size() * 4 + 16, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT) ||
        !gh_buffer(g, &emu[0], (VkDeviceSize)dr.vertex_count * 1024, st) ||
        !gh_buffer(g, &emu[1], (VkDeviceSize)groups * cs.workgroup * v * 4, st) ||
        !gh_buffer(g, &emu[2], ((VkDeviceSize)groups * cs.workgroup * inv * cs.region + 3) * 1024, st) ||
        !gh_buffer(g, &emu[3], 32, st | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT))
        return "buffers";
    memset(ubo.map, 0, 65536);
    memcpy(vbo.map, dr.vertices.data(), dr.vertices.size() * 4);
    memset(emu[0].map, 0, emu[0].size), memset(emu[2].map, 0xcd, emu[2].size), memset(emu[3].map, 0, 32);
    // B1: a list's primitives, each its vertices' slots (gl_VertexIndex), the last workgroup's spare lanes slot 0
    uint32_t *list = (uint32_t *)emu[1].map;
    memset(list, 0, emu[1].size);
    for (uint32_t k = 0; k < prims * v; k++) list[k] = k;
    ((uint32_t *)emu[3].map)[4] = prims;
    ((uint32_t *)emu[3].map)[5] = dr.vertex_count;
    ((uint32_t *)emu[3].map)[6] = 1;
    Target color;
    if (!target_create(g, &color, dr.layers)) return "colour target";
    VkDescriptorPoolSize ps[2] = {{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 32}, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 32}};
    VkDescriptorPoolCreateInfo dpi = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, NULL, 0, 3, 2, ps};
    VkDescriptorPool pool = VK_NULL_HANDLE;
    d->vkCreateDescriptorPool(g->dev, &dpi, NULL, &pool);
    Bound bs, bc, bd;
    const std::vector<std::pair<uint32_t, VkBuffer>> sb = {
        {0x00, emu[0].buffer}, {0x10, emu[1].buffer}, {0x20, emu[2].buffer}, {0x30, emu[3].buffer}};
    std::string why = bind(g, d, {&vs}, VK_SHADER_STAGE_VERTEX_BIT, ubo.buffer, sb, pool, bs);
    if (why.empty()) why = bind(g, d, {&cs}, VK_SHADER_STAGE_COMPUTE_BIT, ubo.buffer, sb, pool, bc);
    if (why.empty()) why = bind(g, d, {&ds, &fs}, VK_SHADER_STAGE_ALL_GRAPHICS, ubo.buffer, sb, pool, bd);
    const VkShaderModule mv = module_of(g, d, vs), mc = module_of(g, d, cs), md = module_of(g, d, ds), mf = module_of(g, d, fs);
    VkPipeline ps_store = VK_NULL_HANDLE, ps_draw = VK_NULL_HANDLE, ps_compute = VK_NULL_HANDLE;
    if (why.empty()) {
        ps_store = graphics(g, d, {{VK_SHADER_STAGE_VERTEX_BIT, mv}}, true, VK_PRIMITIVE_TOPOLOGY_POINT_LIST, true, bs.pl);
        ps_draw = graphics(g, d, {{VK_SHADER_STAGE_VERTEX_BIT, md}, {VK_SHADER_STAGE_FRAGMENT_BIT, mf}}, false, draw_topology,
                           false, bd.pl);
        VkComputePipelineCreateInfo cpi = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpi.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0, VK_SHADER_STAGE_COMPUTE_BIT, mc, "main"};
        cpi.layout = bc.pl;
        d->vkCreateComputePipelines(g->dev, VK_NULL_HANDLE, 1, &cpi, NULL, &ps_compute);
        if (!ps_store || !ps_draw || !ps_compute) why = "pipeline creation";
    }
    if (why.empty()) {
        VkCommandBuffer cmd = gh_begin(g);
        target_barrier(g, cmd, color, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
        VkRenderingAttachmentInfo ca = {VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        ca.imageView = color.view, ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        ca.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        for (int k = 0; k < 4; k++) ca.clearValue.color.uint32[k] = CLEAR;
        const VkRect2D sc = {{0, 0}, {W, H}};
        VkRenderingInfo ri = {VK_STRUCTURE_TYPE_RENDERING_INFO, NULL, 0, sc, dr.layers, 0, 1, &ca, NULL, NULL};
        const auto push = [&](const Bound &b) {
            if (!b.push) return;
            std::vector<uint8_t> zeros(b.push, 0);
            d->vkCmdPushConstants(cmd, b.pl, b.stages, 0, b.push, zeros.data());
        };
        // the vertex stage's outputs to B0
        d->vkCmdBeginRendering(cmd, &ri);
        d->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, ps_store);
        d->vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, bs.pl, 0, 1, &bs.set, 0, NULL);
        push(bs);
        VkDeviceSize off = 0;
        d->vkCmdBindVertexBuffers(cmd, 0, 1, &vbo.buffer, &off);
        d->vkCmdDraw(cmd, dr.vertex_count, 1, 0, 0);
        d->vkCmdEndRendering(cmd);
        memory_barrier(g, cmd, VK_PIPELINE_STAGE_VERTEX_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                       VK_ACCESS_SHADER_READ_BIT);
        // the geometry stage: B2 and B3
        d->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ps_compute);
        d->vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, bc.pl, 0, 1, &bc.set, 0, NULL);
        push(bc);
        d->vkCmdDispatch(cmd, groups, inv, 1);
        memory_barrier(g, cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                       VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT,
                       VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_SHADER_READ_BIT);
        // the draw
        ca.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        d->vkCmdBeginRendering(cmd, &ri);
        d->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, ps_draw);
        d->vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, bd.pl, 0, 1, &bd.set, 0, NULL);
        push(bd);
        d->vkCmdDrawIndirect(cmd, emu[3].buffer, 0, 1, 16);
        d->vkCmdEndRendering(cmd);
        target_barrier(g, cmd, color, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL);
        if (!gh_submit(g)) why = "device lost";
    }
    if (why.empty()) {
        const uint32_t *args = (const uint32_t *)emu[3].map;
        if (args[0] != prims * inv * cs.region || args[1] != 1) why = "the draw's arguments";
    }
    if (why.empty()) {
        if (!target_download(g, color, img.color)) why = "readback";
    }
    for (VkPipeline p : {ps_store, ps_draw, ps_compute})
        if (p) d->vkDestroyPipeline(g->dev, p, NULL);
    for (Bound *b : {&bs, &bc, &bd}) {
        if (b->pl) d->vkDestroyPipelineLayout(g->dev, b->pl, NULL);
        if (b->dsl) d->vkDestroyDescriptorSetLayout(g->dev, b->dsl, NULL);
    }
    d->vkDestroyDescriptorPool(g->dev, pool, NULL);
    for (VkShaderModule m : {mv, mc, md, mf}) d->vkDestroyShaderModule(g->dev, m, NULL);
    target_free(g, &color);
    gh_buffer_free(g, &ubo);
    gh_buffer_free(g, &vbo);
    for (GhBuffer &b : emu) gh_buffer_free(g, &b);
    return why;
}

// ---- drivers' known defects: an op that is not exact on that driver is reported as a known driver issue and does not
// fail the test; anything else not exact (or not run for a reason other than a missing feature) still fails
struct KnownIssue {
    VkDriverId driver;
    const char *op, *reason;
};
const KnownIssue kKnownIssues[] = {
    {VK_DRIVER_ID_MOLTENVK, "ldtram",
     "MoltenVK advertises fragmentShaderBarycentric, but SPIRV-Cross has no PerVertexKHR in MSL (pipeline creation fails)"},
    {VK_DRIVER_ID_MOLTENVK, "ipa_offset",
     "SPIRV-Cross passes offset + 0.4375 to MSL's interpolate_at_offset (from the pixel's corner): 1/16 pixel low in x and y"},
    {VK_DRIVER_ID_MOLTENVK, "tcs_vs_point_size",
     "a vertex stage that writes a point size before a tessellation control stage that reads none: the control stage "
     "reads its inputs at the wrong place (glslang's shaders do the same)"},
};
const char *known_issue(VkDriverId driver, const std::string &op) {
    for (const KnownIssue &k : kKnownIssues)
        if (k.driver == driver && op == k.op) return k.reason;
    return nullptr;
}

// Vertex input against vertex pulling: the kinds of difference a driver's own vertex fetch is known for (the pulled
// words are the model's on every driver; what differs is the driver's conversion)
const KnownIssue kVertexInputIssues[] = {
    {VK_DRIVER_ID_MESA_LLVMPIPE, "normalized 1 ulp", "its unorm / snorm fetch is not correctly rounded (c times 1 / d)"},
    {VK_DRIVER_ID_MESA_LLVMPIPE, "nan payload", "its half-float fetch quiets a signalling NaN"},
    {VK_DRIVER_ID_MESA_KOSMICKRISP, "normalized 1 ulp", "its unorm / snorm fetch is not correctly rounded"},
    {VK_DRIVER_ID_MESA_KOSMICKRISP, "nan payload", "its half and 11 / 10-bit float fetch gives the canonical NaN"},
    {VK_DRIVER_ID_MOLTENVK, "normalized 1 ulp", "its unorm / snorm fetch is not correctly rounded"},
    {VK_DRIVER_ID_MOLTENVK, "nan payload", "its half and 11 / 10-bit float fetch gives the canonical NaN"},
    {VK_DRIVER_ID_INTEL_PROPRIETARY_WINDOWS, "nan payload", "its half-float fetch gives the canonical NaN"},
    {VK_DRIVER_ID_INTEL_PROPRIETARY_WINDOWS, "integer w 1.0",
     "a three-component integer format's missing w is float 1.0, not the integer 1 Vulkan requires"},
};

// Every class of a result's differences known for the driver: the reasons, else ""
std::string known_classes(VkDriverId driver, const std::vector<std::string> &classes) {
    std::string why;
    for (const std::string &c : classes) {
        const char *r = nullptr;
        for (const KnownIssue &k : kVertexInputIssues)
            if (k.driver == driver && c == k.op) r = k.reason;
        if (!r) return "";
        why += (why.empty() ? "" : "; ") + c + ": " + r;
    }
    return why;
}

// ---- the stages and the models

// The vertex stage: position from location 0, generics 0 and 1 from locations 1 and 2
Stage vertex_stage() {
    Sph s(CG_SHADER_VERTEX);
    s.vtg_in(0), s.vtg_in(1), s.vtg_in(2), s.vtg_out(0), s.vtg_out(1), s.vtg_pos_out();
    return make_stage(CG_SHADER_VERTEX, s.b,
                      {ald(0, 0x80, 4), ast(0x70, 0, 4), ald(4, 0x90, 4), ast(0x80, 4, 4), ald(8, 0xa0, 4), ast(0x90, 8, 4)});
}

// The same with location 1 copied by ALD / AST at a uniform register's address (UR4 = 0x90: a[UR4] is location 1,
// a[UR4 - 0x10] generic 0)
Stage vertex_stage_ur() {
    Sph s(CG_SHADER_VERTEX);
    s.vtg_in(0), s.vtg_in(1), s.vtg_in(2), s.vtg_out(0), s.vtg_out(1), s.vtg_pos_out();
    return make_stage(CG_SHADER_VERTEX, s.b,
                      {ald(0, 0x80, 4), ast(0x70, 0, 4), umov(4, 0x90), ald_ur(4, 4, 0, 4), ast_ur(4, 0x7f0, 4, 4),
                       ald(8, 0xa0, 4), ast(0x90, 8, 4)});
}

std::vector<float> big_triangle() {
    const float p[3][2] = {{-1, -1}, {3, -1}, {-1, 3}};
    std::vector<float> v;
    for (int k = 0; k < 3; k++) {
        const float row[12] = {p[k][0], p[k][1], 0, 1, p[k][0], p[k][1], 0.25f, 1,
                               10.0f + k, 20.0f + k, 30.0f + k, 40.0f + k};
        v.insert(v.end(), row, row + 12);
    }
    return v;
}

float f32(uint32_t u) {
    float f;
    memcpy(&f, &u, 4);
    return f;
}
uint32_t bits(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    return u;
}

// ---- vertex pulling (CgShaderStageInfo.vertex_pulling): the same vertices through vertex input and through the
// storage buffers, each output word compared, and against a model of the formats' conversions

struct VertexFormat {
    uint32_t nvn;
    VkFormat vk;
    uint8_t type;   // CgShaderStageInfo.attribute_types for vertex input
    const char *name;
};
const VertexFormat kVertexFormats[] = {
#define VF(n, vk, t, name) {n, VK_FORMAT_##vk, CG_SHADER_TYPE_##t, name}
    VF(0x01, R8_UNORM, FLOAT, "r8_unorm"), VF(0x02, R8_SNORM, FLOAT, "r8_snorm"), VF(0x03, R8_UINT, UINT, "r8_uint"),
    VF(0x04, R8_SINT, SINT, "r8_sint"), VF(0x05, R16_SFLOAT, FLOAT, "r16_float"), VF(0x06, R16_UNORM, FLOAT, "r16_unorm"),
    VF(0x07, R16_SNORM, FLOAT, "r16_snorm"), VF(0x08, R16_UINT, UINT, "r16_uint"), VF(0x09, R16_SINT, SINT, "r16_sint"),
    VF(0x0a, R32_SFLOAT, FLOAT, "r32_float"), VF(0x0b, R32_UINT, UINT, "r32_uint"), VF(0x0c, R32_SINT, SINT, "r32_sint"),
    VF(0x0d, R8G8_UNORM, FLOAT, "rg8_unorm"), VF(0x0e, R8G8_SNORM, FLOAT, "rg8_snorm"), VF(0x0f, R8G8_UINT, UINT, "rg8_uint"),
    VF(0x10, R8G8_SINT, SINT, "rg8_sint"), VF(0x11, R16G16_SFLOAT, FLOAT, "rg16_float"),
    VF(0x12, R16G16_UNORM, FLOAT, "rg16_unorm"), VF(0x13, R16G16_SNORM, FLOAT, "rg16_snorm"),
    VF(0x14, R16G16_UINT, UINT, "rg16_uint"), VF(0x15, R16G16_SINT, SINT, "rg16_sint"),
    VF(0x16, R32G32_SFLOAT, FLOAT, "rg32_float"), VF(0x17, R32G32_UINT, UINT, "rg32_uint"),
    VF(0x18, R32G32_SINT, SINT, "rg32_sint"), VF(0x19, R8G8B8_UNORM, FLOAT, "rgb8_unorm"),
    VF(0x1a, R8G8B8_SNORM, FLOAT, "rgb8_snorm"), VF(0x1b, R8G8B8_UINT, UINT, "rgb8_uint"),
    VF(0x1c, R8G8B8_SINT, SINT, "rgb8_sint"), VF(0x1d, R16G16B16_SFLOAT, FLOAT, "rgb16_float"),
    VF(0x1e, R16G16B16_UNORM, FLOAT, "rgb16_unorm"), VF(0x1f, R16G16B16_SNORM, FLOAT, "rgb16_snorm"),
    VF(0x20, R16G16B16_UINT, UINT, "rgb16_uint"), VF(0x21, R16G16B16_SINT, SINT, "rgb16_sint"),
    VF(0x22, R32G32B32_SFLOAT, FLOAT, "rgb32_float"), VF(0x23, R32G32B32_UINT, UINT, "rgb32_uint"),
    VF(0x24, R32G32B32_SINT, SINT, "rgb32_sint"), VF(0x25, R8G8B8A8_UNORM, FLOAT, "rgba8_unorm"),
    VF(0x26, R8G8B8A8_SNORM, FLOAT, "rgba8_snorm"), VF(0x27, R8G8B8A8_UINT, UINT, "rgba8_uint"),
    VF(0x28, R8G8B8A8_SINT, SINT, "rgba8_sint"), VF(0x29, R16G16B16A16_SFLOAT, FLOAT, "rgba16_float"),
    VF(0x2a, R16G16B16A16_UNORM, FLOAT, "rgba16_unorm"), VF(0x2b, R16G16B16A16_SNORM, FLOAT, "rgba16_snorm"),
    VF(0x2c, R16G16B16A16_UINT, UINT, "rgba16_uint"), VF(0x2d, R16G16B16A16_SINT, SINT, "rgba16_sint"),
    VF(0x2e, R32G32B32A32_SFLOAT, FLOAT, "rgba32_float"), VF(0x2f, R32G32B32A32_UINT, UINT, "rgba32_uint"),
    VF(0x30, R32G32B32A32_SINT, SINT, "rgba32_sint"), VF(0x3d, A2B10G10R10_UNORM_PACK32, FLOAT, "rgb10a2_unorm"),
    VF(0x3e, A2B10G10R10_UINT_PACK32, UINT, "rgb10a2_uint"), VF(0x3f, B10G11R11_UFLOAT_PACK32, FLOAT, "r11g11b10_float"),
    VF(0x51, R8_USCALED, FLOAT, "r8_uscaled"), VF(0x52, R8_SSCALED, FLOAT, "r8_sscaled"),
    VF(0x53, R16_USCALED, FLOAT, "r16_uscaled"), VF(0x54, R16_SSCALED, FLOAT, "r16_sscaled"),
    VF(0x55, UNDEFINED, FLOAT, "r32_uscaled"), VF(0x56, UNDEFINED, FLOAT, "r32_sscaled"),
    VF(0x57, R8G8_USCALED, FLOAT, "rg8_uscaled"), VF(0x58, R8G8_SSCALED, FLOAT, "rg8_sscaled"),
    VF(0x59, R16G16_USCALED, FLOAT, "rg16_uscaled"), VF(0x5a, R16G16_SSCALED, FLOAT, "rg16_sscaled"),
    VF(0x5d, R8G8B8_USCALED, FLOAT, "rgb8_uscaled"), VF(0x5e, R8G8B8_SSCALED, FLOAT, "rgb8_sscaled"),
    VF(0x5f, R16G16B16_USCALED, FLOAT, "rgb16_uscaled"), VF(0x60, R16G16B16_SSCALED, FLOAT, "rgb16_sscaled"),
    VF(0x63, R8G8B8A8_USCALED, FLOAT, "rgba8_uscaled"), VF(0x64, R8G8B8A8_SSCALED, FLOAT, "rgba8_sscaled"),
    VF(0x65, R16G16B16A16_USCALED, FLOAT, "rgba16_uscaled"), VF(0x66, R16G16B16A16_SSCALED, FLOAT, "rgba16_sscaled"),
    VF(0x67, UNDEFINED, FLOAT, "rgba32_uscaled"), VF(0x68, UNDEFINED, FLOAT, "rgba32_sscaled"),
    VF(0x69, A2B10G10R10_SNORM_PACK32, FLOAT, "rgb10a2_snorm"), VF(0x6a, A2B10G10R10_SINT_PACK32, SINT, "rgb10a2_sint"),
    VF(0x9a, B8G8R8A8_UNORM, FLOAT, "bgra8_unorm"),
#undef VF
};

uint32_t small_float(uint32_t raw, uint32_t mbits, bool sign) {
    const uint32_t m = raw & ((1u << mbits) - 1), e = (raw >> mbits) & 31, sbit = sign ? (raw >> (mbits + 5)) & 1 : 0;
    uint32_t mag;
    if (e == 0) mag = bits((float)m * std::ldexp(1.0f, -(int)(14 + mbits)));
    else if (e == 31) mag = 0x7f800000u | m << (23 - mbits);
    else mag = (e + 112) << 23 | m << (23 - mbits);
    return mag | sbit << 31;
}

// The words the console's fetch gives for an element (the format word's conversions, gfx/shader/README.md)
void model_fetch(uint32_t fw, const uint8_t *el, uint32_t out[4]) {
    const uint32_t size = fw & 15, type = fw >> 4 & 15, count = fw >> 8 & 7;
    const bool integer = type == CG_SHADER_VFMT_UINT || type == CG_SHADER_VFMT_SINT;
    for (uint32_t j = 0; j < 4; j++) {
        if (j >= count) {
            out[j] = j == 3 ? (integer ? 1u : 0x3f800000u) : 0;
            continue;
        }
        uint32_t w = 0, off = 0, width = 0;
        uint32_t words[4];
        memcpy(words, el, 16);
        if (size == CG_SHADER_VFMT_10_10_10_2) w = words[0], off = j * 10, width = j == 3 ? 2 : 10;
        else if (size == CG_SHADER_VFMT_11_11_10) w = words[0], off = j * 11, width = j == 2 ? 10 : 11;
        else {
            width = size == CG_SHADER_VFMT_8 ? 8 : size == CG_SHADER_VFMT_16 ? 16 : 32;
            w = words[j * width / 32], off = j * width % 32;
        }
        const uint32_t ru = width == 32 ? w >> off : (w >> off) & ((1u << width) - 1);
        const int32_t rs = width == 32 ? (int32_t)ru : (int32_t)(ru << (32 - width)) >> (32 - width);
        uint32_t v = 0;
        switch (type) {
        case CG_SHADER_VFMT_FLOAT:
            v = size == CG_SHADER_VFMT_11_11_10 ? small_float(ru, width - 5, false)
                : size == CG_SHADER_VFMT_16      ? small_float(ru, 10, true)
                                                 : ru;
            break;
        case CG_SHADER_VFMT_UNORM: v = bits((float)((double)ru / (double)((1u << width) - 1))); break;
        case CG_SHADER_VFMT_SNORM: {
            const double q = (double)rs / (double)((1u << (width - 1)) - 1);
            v = bits((float)(q < -1 ? -1 : q));
            break;
        }
        case CG_SHADER_VFMT_UINT: v = ru; break;
        case CG_SHADER_VFMT_SINT: v = (uint32_t)rs; break;
        case CG_SHADER_VFMT_USCALED: v = bits((float)ru); break;
        default: v = bits((float)rs); break;
        }
        out[j] = v;
    }
    if (fw >> 12 & 1) std::swap(out[0], out[2]);
}

// The vertex stage: generic 0 from attribute 0 (all four words), the position (0, 0, 0, 1); a second form also
// placing the point by attribute 1 (an instance's pixel) for the instance tests
Stage pull_vertex_stage(bool position_from_attribute) {
    Sph s(CG_SHADER_VERTEX);
    s.vtg_in(0), s.vtg_out(0), s.vtg_pos_out();
    if (position_from_attribute) s.vtg_in(1);
    std::vector<Insn> code = {ald(0, 0x80, 4), ast(0x80, 0, 4)};
    if (position_from_attribute) code.push_back(ald(4, 0x90, 4)), code.push_back(ast(0x70, 4, 4));
    else code.push_back(mov_imm(4, 0)), code.push_back(mov_imm(5, 0)), code.push_back(mov_imm(6, 0)),
        code.push_back(mov_imm(7, bits(1.0f))), code.push_back(ast(0x70, 4, 4));
    return make_stage(CG_SHADER_VERTEX, s.b, code);
}

constexpr uint32_t PULL_VERTICES = 16384, PULL_STRIDE = 16;

// The test's vertex data: vertex v's 16 bytes are the 16-bit values 8 v .. 8 v + 7 (every 16-bit value over the
// draw, every byte value as their halves), the odd vertices' last word a hash (32-bit floats and words of all kinds)
std::vector<uint8_t> pull_data() {
    std::vector<uint8_t> d(PULL_VERTICES * PULL_STRIDE);
    for (uint32_t v = 0; v < PULL_VERTICES; v++) {
        uint16_t h[8];
        for (uint32_t k = 0; k < 8; k++) h[k] = (uint16_t)(8 * v + k);
        memcpy(&d[v * PULL_STRIDE], h, 16);
        if (v & 1) {
            uint32_t x = v * 2654435761u;
            x ^= x >> 13, x *= 0x5bd1e995u, x ^= x >> 15;
            memcpy(&d[v * PULL_STRIDE + 12], &x, 4);
        }
    }
    return d;
}

// A draw of a vertex stage translated in its storing form (geometry_emulation 1), the rasteriser off: the stage's
// outputs to B0, vertex gl_VertexIndex at byte 1024 gl_VertexIndex; `generics` words of B0's first `slots` vertices
// from generic 0 read back (slot v's at 4 v ...). Bank 254's other buffers are `storage`; vertex input is `vis`
// with the buffers `vbufs` at `voffs`; indexed when `indices` is not empty
struct StoredDraw {
    std::vector<std::pair<uint32_t, VkBuffer>> storage;
    VkPipelineVertexInputStateCreateInfo vis = {VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    std::vector<VkBuffer> vbufs;
    std::vector<VkDeviceSize> voffs;
    std::vector<uint32_t> indices;
    uint32_t count = 0, first_vertex = 0;
    int32_t vertex_offset = 0;
    uint32_t slots = 0, generics = 1;
};

std::string stored_draw(Gh *g, Dev *d, const Translated &t, const StoredDraw &sd, std::vector<uint32_t> &words) {
    GhBuffer ubo, b0, b3, ib;
    if (!gh_buffer(g, &ubo, 65536, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT) ||
        !gh_buffer(g, &b0, (VkDeviceSize)sd.slots * 1024, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT) ||
        !gh_buffer(g, &b3, 32, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT) ||
        !gh_buffer(g, &ib, std::max<size_t>(sd.indices.size(), 1) * 4, VK_BUFFER_USAGE_INDEX_BUFFER_BIT))
        return "buffers";
    memset(ubo.map, 0, 65536), memset(b0.map, 0, b0.size), memset(b3.map, 0, 32);
    ((uint32_t *)b3.map)[5] = sd.slots, ((uint32_t *)b3.map)[6] = 1;
    if (!sd.indices.empty()) memcpy(ib.map, sd.indices.data(), sd.indices.size() * 4);
    VkDescriptorPoolSize ps[2] = {{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 16}, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 40}};
    VkDescriptorPoolCreateInfo dpi = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, NULL, 0, 1, 2, ps};
    VkDescriptorPool pool = VK_NULL_HANDLE;
    d->vkCreateDescriptorPool(g->dev, &dpi, NULL, &pool);
    std::vector<std::pair<uint32_t, VkBuffer>> storage = sd.storage;
    storage.push_back({0x00, b0.buffer});
    storage.push_back({0x30, b3.buffer});
    Bound b;
    std::string why = bind(g, d, {&t}, VK_SHADER_STAGE_VERTEX_BIT, ubo.buffer, storage, pool, b);
    const VkShaderModule m = module_of(g, d, t);
    VkPipeline pipe = VK_NULL_HANDLE;
    if (why.empty()) {
        pipe = graphics(g, d, {{VK_SHADER_STAGE_VERTEX_BIT, m}}, false, VK_PRIMITIVE_TOPOLOGY_POINT_LIST, true, b.pl,
                        &sd.vis);
        if (!pipe) why = "pipeline creation";
    }
    GhImage color = {};
    if (why.empty() && !gh_image(g, &color, VK_FORMAT_R32G32B32A32_UINT, W, H, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT))
        why = "colour target";
    if (why.empty()) {
        VkCommandBuffer cmd = gh_begin(g);
        gh_barrier(g, cmd, color.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
        VkRenderingAttachmentInfo ca = {VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        ca.imageView = color.view, ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        ca.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        const VkRect2D sc = {{0, 0}, {W, H}};
        VkRenderingInfo ri = {VK_STRUCTURE_TYPE_RENDERING_INFO, NULL, 0, sc, 1, 0, 1, &ca, NULL, NULL};
        d->vkCmdBeginRendering(cmd, &ri);
        d->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        d->vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, b.pl, 0, 1, &b.set, 0, NULL);
        if (b.push) {
            std::vector<uint8_t> zeros(b.push, 0);
            d->vkCmdPushConstants(cmd, b.pl, b.stages, 0, b.push, zeros.data());
        }
        if (!sd.vbufs.empty())
            d->vkCmdBindVertexBuffers(cmd, 0, (uint32_t)sd.vbufs.size(), sd.vbufs.data(), sd.voffs.data());
        if (sd.indices.empty()) d->vkCmdDraw(cmd, sd.count, 1, sd.first_vertex, 0);
        else {
            d->vkCmdBindIndexBuffer(cmd, ib.buffer, 0, VK_INDEX_TYPE_UINT32);
            d->vkCmdDrawIndexed(cmd, (uint32_t)sd.indices.size(), 1, 0, sd.vertex_offset, 0);
        }
        d->vkCmdEndRendering(cmd);
        memory_barrier(g, cmd, VK_PIPELINE_STAGE_VERTEX_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
        if (!gh_submit(g)) why = "device lost";
    }
    if (why.empty()) {
        words.resize((size_t)sd.slots * 4 * sd.generics);
        for (uint32_t v = 0; v < sd.slots; v++)
            memcpy(&words[(size_t)v * 4 * sd.generics], (uint8_t *)b0.map + (size_t)v * 1024 + 0x80, 16 * sd.generics);
    }
    if (pipe) d->vkDestroyPipeline(g->dev, pipe, NULL);
    if (b.pl) d->vkDestroyPipelineLayout(g->dev, b.pl, NULL);
    if (b.dsl) d->vkDestroyDescriptorSetLayout(g->dev, b.dsl, NULL);
    d->vkDestroyDescriptorPool(g->dev, pool, NULL);
    d->vkDestroyShaderModule(g->dev, m, NULL);
    if (color.image) gh_image_free(g, &color);
    for (GhBuffer *x : {&ubo, &b0, &b3, &ib}) gh_buffer_free(g, x);
    return why;
}

// One format: the vertices drawn through the stage native (vertex input of the format) or pulling; generic 0's words,
// 4 a vertex
std::string pull_run(Gh *g, Dev *d, const Stage &vs, uint32_t nvn, VkFormat vk, uint8_t type, bool pulling,
                     const std::vector<uint8_t> &data, std::vector<uint32_t> &words) {
    CgShaderStageInfo info{};
    info.geometry_emulation = 1, info.vertex_pulling = pulling;
    info.attribute_types[0] = type;
    const std::string tn = std::string(pulling ? "pull_vs_" : "pull_native_vs_") + std::to_string(nvn);
    const Translated t = translate(vs, info, tn.c_str());
    if (!t.why.empty()) return "translation: " + t.why;
    GhBuffer vbo, layout;
    if (!gh_buffer(g, &vbo, data.size(), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT) ||
        !gh_buffer(g, &layout, 1024, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT))
        return "buffers";
    memcpy(vbo.map, data.data(), data.size()), memset(layout.map, 0, 1024);
    const uint32_t lw[8] = {cg_shader_vertex_format(nvn), 0, PULL_STRIDE, 0, (uint32_t)data.size(), 0, 0, 0};
    memcpy(layout.map, lw, sizeof lw);
    StoredDraw sd;
    VkVertexInputBindingDescription vb = {0, PULL_STRIDE, VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription va = {0, 0, vk, 0};
    if (pulling) sd.storage = {{0x40, layout.buffer}, {0x100, vbo.buffer}};
    else {
        sd.vis.vertexBindingDescriptionCount = 1, sd.vis.pVertexBindingDescriptions = &vb;
        sd.vis.vertexAttributeDescriptionCount = 1, sd.vis.pVertexAttributeDescriptions = &va;
        sd.vbufs = {vbo.buffer}, sd.voffs = {0};
    }
    sd.count = PULL_VERTICES, sd.slots = PULL_VERTICES;
    const std::string why = stored_draw(g, d, t, sd, words);
    gh_buffer_free(g, &vbo), gh_buffer_free(g, &layout);
    return why;
}

// The vertex stage of the layout draw: generics 0 to n - 1 from attributes 0 to n - 1, to the outputs
Stage pull_layout_stage(uint32_t n) {
    Sph s(CG_SHADER_VERTEX);
    std::vector<Insn> code;
    for (uint32_t k = 0; k < n; k++) {
        s.vtg_in(k), s.vtg_out(k);
        code.push_back(ald(4 * k, 0x80 + 16 * k, 4)), code.push_back(ast(0x80 + 16 * k, 4 * k, 4));
    }
    s.vtg_pos_out();
    code.push_back(mov_imm(20, 0)), code.push_back(mov_imm(21, 0)), code.push_back(mov_imm(22, 0));
    code.push_back(mov_imm(23, bits(1.0f))), code.push_back(ast(0x70, 20, 4));
    return make_stage(CG_SHADER_VERTEX, s.b, code);
}

// A draw's whole layout: two streams, an indexed draw with a vertex offset, three attributes from them and one with
// no format. Stream A (stride 20): attribute 0 RGBA8_UNORM at 0, attribute 1 RG16_SINT at 8; stream B (stride 12,
// bound from byte 4 of its buffer, the remainder a storage buffer cannot be bound at given in the layout's offset):
// attribute 2 RGBA16_SNORM at 4; attribute 3 none (pulling only: (0, 0, 0, 1.0)). Generics 0 to 3 (0 to 2 native) of
// the slots 0 .. PULL_LAYOUT_SLOTS - 1
constexpr uint32_t PULL_LAYOUT_SLOTS = 1003, PULL_LAYOUT_OFFSET = 5;

struct PullLayout {
    std::vector<uint8_t> a, b;      // the streams' buffers
    std::vector<uint32_t> indices;  // 0 .. 997
    PullLayout() : a(PULL_LAYOUT_SLOTS * 20 + 32), b(4 + PULL_LAYOUT_SLOTS * 12 + 32) {
        uint32_t x = 0x12345678u;
        for (auto *v : {&a, &b})
            for (uint8_t &c : *v) x = x * 1664525u + 1013904223u, c = (uint8_t)(x >> 24);
        for (uint32_t i = 0; i < 1000; i++) indices.push_back(i * 7919u % 998u);
    }
};

std::string pull_layout(Gh *g, Dev *d, const PullLayout &pl, bool pulling, std::vector<uint32_t> &words) {
    const uint32_t n = pulling ? 4 : 3;
    CgShaderStageInfo info{};
    info.geometry_emulation = 1, info.vertex_pulling = pulling;
    info.attribute_types[1] = CG_SHADER_TYPE_SINT;
    const Translated t = translate(pull_layout_stage(n), info, pulling ? "pull_layout_vs" : "pull_layout_native_vs");
    if (!t.why.empty()) return "translation: " + t.why;
    GhBuffer a, b, layout;
    const VkBufferUsageFlags u = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    if (!gh_buffer(g, &a, pl.a.size(), u) || !gh_buffer(g, &b, pl.b.size(), u) ||
        !gh_buffer(g, &layout, 1024, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT))
        return "buffers";
    memcpy(a.map, pl.a.data(), pl.a.size()), memcpy(b.map, pl.b.data(), pl.b.size()), memset(layout.map, 0, 1024);
    const uint32_t sa = (uint32_t)pl.a.size(), sb = (uint32_t)pl.b.size();
    const uint32_t lw[32] = {cg_shader_vertex_format(0x25), 0, 20, 0, sa, 0, 0, 0,
                             cg_shader_vertex_format(0x15), 8, 20, 0, sa, 0, 0, 0,
                             cg_shader_vertex_format(0x2b), 4 + 4, 12, 0, sb, 0, 0, 0,
                             0, 0, 0, 0, 0, 0, 0, 0};
    memcpy(layout.map, lw, sizeof lw);
    StoredDraw sd;
    VkVertexInputBindingDescription vb[2] = {{0, 20, VK_VERTEX_INPUT_RATE_VERTEX}, {1, 12, VK_VERTEX_INPUT_RATE_VERTEX}};
    VkVertexInputAttributeDescription va[3] = {{0, 0, VK_FORMAT_R8G8B8A8_UNORM, 0}, {1, 0, VK_FORMAT_R16G16_SINT, 8},
                                               {2, 1, VK_FORMAT_R16G16B16A16_SNORM, 4}};
    if (pulling)
        sd.storage = {{0x40, layout.buffer}, {0x100, a.buffer}, {0x110, a.buffer}, {0x120, b.buffer}, {0x130, b.buffer}};
    else {
        sd.vis.vertexBindingDescriptionCount = 2, sd.vis.pVertexBindingDescriptions = vb;
        sd.vis.vertexAttributeDescriptionCount = 3, sd.vis.pVertexAttributeDescriptions = va;
        sd.vbufs = {a.buffer, b.buffer}, sd.voffs = {0, 4};
    }
    sd.indices = pl.indices, sd.vertex_offset = PULL_LAYOUT_OFFSET;
    sd.slots = PULL_LAYOUT_SLOTS, sd.generics = 4;
    const std::string why = stored_draw(g, d, t, sd, words);
    for (GhBuffer *x : {&a, &b, &layout}) gh_buffer_free(g, x);
    return why;
}

// The layout draw's model: slot v's generics 0 to 3 (16 words)
void pull_layout_model(const PullLayout &pl, uint32_t v, uint32_t out[16]) {
    model_fetch(cg_shader_vertex_format(0x25), &pl.a[v * 20], out);
    model_fetch(cg_shader_vertex_format(0x15), &pl.a[v * 20 + 8], out + 4);
    model_fetch(cg_shader_vertex_format(0x2b), &pl.b[4 + v * 12 + 4], out + 8);
    out[12] = out[13] = out[14] = 0, out[15] = bits(1.0f);
}

// Per-instance attributes: 64 instances of one point from firstInstance 5, attribute 0 (RGBA32_UINT, every `divisor`
// instances; the words 1000 e .. 1000 e + 3 for element e) into generic 0, attribute 1 (RGBA32_SFLOAT, every instance)
// the position of instance i's pixel; the pixel stage writes generic 0 (flat). Vertex input only for divisor 1
constexpr uint32_t PULL_FIRST_INSTANCE = 5;

std::string pull_instances(Gh *g, Dev *d, bool pulling, uint32_t divisor, Image &img) {
    Sph s(CG_SHADER_VERTEX);
    s.vtg_in(0), s.vtg_in(1), s.vtg_out(0), s.vtg_pos_out();
    const Stage vs = make_stage(CG_SHADER_VERTEX, s.b, {ald(0, 0x80, 4), ast(0x80, 0, 4), ald(4, 0x90, 4), ast(0x70, 4, 4)});
    Sph ps(CG_SHADER_FRAGMENT);
    ps.ps_in(0, 1), ps.ps_target0();
    const Stage fs = make_stage(CG_SHADER_FRAGMENT, ps.b, {ipa(0, 0x80, 0, 1), ipa(1, 0x84, 0, 1), ipa(2, 0x88, 0, 1), ipa(3, 0x8c, 0, 1)});
    CgShaderStageInfo vi{}, fi{};
    vi.vertex_pulling = pulling, vi.attribute_types[0] = CG_SHADER_TYPE_UINT;
    fi.color_types[0] = CG_SHADER_TYPE_UINT;
    const Translated tv = translate(vs, vi, pulling ? "pull_inst_vs" : "pull_inst_native_vs");
    const Translated tf = translate(fs, fi, "pull_inst_fs");
    if (!tv.why.empty() || !tf.why.empty()) return "translation: " + tv.why + tf.why;
    constexpr uint32_t COUNT = W * H, ELEMENTS = PULL_FIRST_INSTANCE + COUNT;
    GhBuffer ubo, a0, a1, layout;
    const VkBufferUsageFlags u = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    if (!gh_buffer(g, &ubo, 65536, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT) || !gh_buffer(g, &a0, ELEMENTS * 16, u) ||
        !gh_buffer(g, &a1, ELEMENTS * 16, u) || !gh_buffer(g, &layout, 1024, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT))
        return "buffers";
    memset(ubo.map, 0, 65536), memset(layout.map, 0, 1024);
    for (uint32_t e = 0; e < ELEMENTS; e++) {
        const uint32_t w[4] = {1000 * e, 1000 * e + 1, 1000 * e + 2, 1000 * e + 3};
        memcpy((uint8_t *)a0.map + e * 16, w, 16);
        const uint32_t i = e >= PULL_FIRST_INSTANCE ? e - PULL_FIRST_INSTANCE : 0;
        const float p[4] = {((i % W) + 0.5f) / (W / 2.0f) - 1, ((i / W) + 0.5f) / (H / 2.0f) - 1, 0, 1};
        memcpy((uint8_t *)a1.map + e * 16, p, 16);
    }
    const uint32_t lw[16] = {cg_shader_vertex_format(0x2f), 0, 16, divisor, ELEMENTS * 16, 0, 0, 0,
                             cg_shader_vertex_format(0x2e), 0, 16, 1, ELEMENTS * 16, 0, 0, 0};
    memcpy(layout.map, lw, sizeof lw);
    VkDescriptorPoolSize dps[2] = {{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 16}, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 16}};
    VkDescriptorPoolCreateInfo dpi = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, NULL, 0, 1, 2, dps};
    VkDescriptorPool pool = VK_NULL_HANDLE;
    d->vkCreateDescriptorPool(g->dev, &dpi, NULL, &pool);
    Bound b;
    std::string why = bind(g, d, {&tv, &tf}, VK_SHADER_STAGE_ALL_GRAPHICS, ubo.buffer,
                           {{0x40, layout.buffer}, {0x100, a0.buffer}, {0x110, a1.buffer}}, pool, b);
    const VkShaderModule mv = module_of(g, d, tv), mf = module_of(g, d, tf);
    VkVertexInputBindingDescription vb[2] = {{0, 16, VK_VERTEX_INPUT_RATE_INSTANCE}, {1, 16, VK_VERTEX_INPUT_RATE_INSTANCE}};
    VkVertexInputAttributeDescription va[2] = {{0, 0, VK_FORMAT_R32G32B32A32_UINT, 0}, {1, 1, VK_FORMAT_R32G32B32A32_SFLOAT, 0}};
    VkPipelineVertexInputStateCreateInfo vis = {VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO, NULL, 0,
                                                pulling ? 0u : 2u, vb, pulling ? 0u : 2u, va};
    VkPipeline pipe = VK_NULL_HANDLE;
    if (why.empty() && !pulling && divisor != 1) why = "vertex input with a divisor other than 1 is not tested";
    if (why.empty()) {
        pipe = graphics(g, d, {{VK_SHADER_STAGE_VERTEX_BIT, mv}, {VK_SHADER_STAGE_FRAGMENT_BIT, mf}}, false,
                        VK_PRIMITIVE_TOPOLOGY_POINT_LIST, false, b.pl, &vis);
        if (!pipe) why = "pipeline creation";
    }
    Target color;
    if (why.empty() && !target_create(g, &color, 1)) why = "colour target";
    if (why.empty()) {
        VkCommandBuffer cmd = gh_begin(g);
        target_barrier(g, cmd, color, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
        VkRenderingAttachmentInfo ca = {VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        ca.imageView = color.view, ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        ca.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        for (int k = 0; k < 4; k++) ca.clearValue.color.uint32[k] = CLEAR;
        const VkRect2D sc = {{0, 0}, {W, H}};
        VkRenderingInfo ri = {VK_STRUCTURE_TYPE_RENDERING_INFO, NULL, 0, sc, 1, 0, 1, &ca, NULL, NULL};
        d->vkCmdBeginRendering(cmd, &ri);
        d->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        d->vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, b.pl, 0, 1, &b.set, 0, NULL);
        if (b.push) {
            std::vector<uint8_t> zeros(b.push, 0);
            d->vkCmdPushConstants(cmd, b.pl, b.stages, 0, b.push, zeros.data());
        }
        if (!pulling) {
            const VkBuffer bufs[2] = {a0.buffer, a1.buffer};
            const VkDeviceSize offs[2] = {0, 0};
            d->vkCmdBindVertexBuffers(cmd, 0, 2, bufs, offs);
        }
        d->vkCmdDraw(cmd, 1, COUNT, 0, PULL_FIRST_INSTANCE);
        d->vkCmdEndRendering(cmd);
        target_barrier(g, cmd, color, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL);
        if (!gh_submit(g)) why = "device lost";
    }
    if (why.empty() && !target_download(g, color, img.color)) why = "readback";
    if (pipe) d->vkDestroyPipeline(g->dev, pipe, NULL);
    if (b.pl) d->vkDestroyPipelineLayout(g->dev, b.pl, NULL);
    if (b.dsl) d->vkDestroyDescriptorSetLayout(g->dev, b.dsl, NULL);
    d->vkDestroyDescriptorPool(g->dev, pool, NULL);
    d->vkDestroyShaderModule(g->dev, mv, NULL), d->vkDestroyShaderModule(g->dev, mf, NULL);
    target_free(g, &color);
    for (GhBuffer *x : {&ubo, &a0, &a1, &layout}) gh_buffer_free(g, x);
    return why;
}

struct Result {
    std::string name, status;
    uint32_t bad = 0, total = 0;
    std::vector<std::string> classes;   // (what kinds of difference the bad words are: known_issue matches them)
};

// Vertex input's word against the pulled one (vertex v, component j of a format word fw), the difference classified
// for kVertexInputIssues
void compare_native(Result &rn, uint32_t fw, uint32_t v, uint32_t j, uint32_t native, uint32_t pulled) {
    rn.total++;
    if (native == pulled) return;
    const uint32_t ftype = fw >> 4 & 15;
    const bool normalized = ftype == CG_SHADER_VFMT_UNORM || ftype == CG_SHADER_VFMT_SNORM;
    const auto nan = [](uint32_t u) { return (u & 0x7f800000u) == 0x7f800000u && (u & 0x7fffffu); };
    const uint32_t a = native, b = pulled;
    const char *cls = nan(a) && nan(b)                                                          ? "nan payload"
                      : normalized && (a ^ b) < 0x80000000u && (a - b == 1 || b - a == 1)    ? "normalized 1 ulp"
                      : (fw >> 8 & 7) == 3 && j == 3 && b == 1 && a == 0x3f800000u          ? "integer w 1.0"
                                                                                             : "other";
    if (std::find(rn.classes.begin(), rn.classes.end(), cls) == rn.classes.end()) rn.classes.push_back(cls);
    if (rn.bad < 3) printf("    %s vertex %u[%u]: pulled %08x, vertex input %08x\n", rn.name.c_str(), v, j, b, a);
    rn.bad++;
}

// A pixel's expected value: true = exact words, with tol the interpolated components' tolerance (in floats)
using Model = bool (*)(uint32_t x, uint32_t y, int flip, uint32_t want[4], float *tol);

void check(Result &r, const Image &img, Model m) {
    // the y axis: from pixel (0, 0)'s generic y where the model is an interpolated position, else none
    int flip = 1;
    {
        uint32_t want[4];
        float tol = -1;
        m(0, 0, 1, want, &tol);
        if (tol > 0) {
            uint32_t w2[4];
            m(0, 0, -1, w2, &tol);
            if (std::fabs(f32(img.color[1]) - f32(w2[1])) < std::fabs(f32(img.color[1]) - f32(want[1]))) flip = -1;
        }
    }
    for (uint32_t y = 0; y < H; y++)
        for (uint32_t x = 0; x < W; x++) {
            uint32_t want[4];
            float tol = -1;
            m(x, y, flip, want, &tol);
            const uint32_t *got = &img.color[(y * W + x) * 4];
            for (int k = 0; k < 4; k++) {
                r.total++;
                const bool ok = tol >= 0 && want[k] != CLEAR ? std::fabs(f32(got[k]) - f32(want[k])) <= tol
                                                             : got[k] == want[k];
                if (!ok) {
                    if (r.bad < 3)
                        printf("    %s (%u, %u)[%d]: %08x, the model %08x\n", r.name.c_str(), x, y, k, got[k], want[k]);
                    r.bad++;
                }
            }
        }
}

// check() with the y axis the model's either way, whichever matches better (a model of a y-dependent shape)
void check_flip(Result &r, const Image &img, Model m) {
    Result a = r, b = r;
    const auto one = [&](Result &res, int flip) {
        for (uint32_t y = 0; y < H; y++)
            for (uint32_t x = 0; x < W; x++) {
                uint32_t want[4];
                float tol = -1;
                m(x, y, flip, want, &tol);
                for (int k = 0; k < 4; k++) res.total++, res.bad += img.color[(y * W + x) * 4 + k] != want[k];
            }
    };
    one(a, 1), one(b, -1);
    r = a.bad <= b.bad ? a : b;
    if (r.bad) printf("    %s: %u of %u words differ from the model\n", r.name.c_str(), r.bad, r.total);
}

// check_flip of layer 0 by m and, where the target has a second, of layer 1 by m1
void check_layers(Result &r, const Image &img, Model m, Model m1) {
    Image one;
    one.color.assign(img.color.begin(), img.color.begin() + W * H * 4);
    check_flip(r, one, m);
    if (!m1) return;
    Result r1 = r;
    r1.bad = r1.total = 0;
    one.color.assign(img.color.begin() + W * H * 4, img.color.begin() + W * H * 8);
    check_flip(r1, one, m1);
    r.bad += r1.bad, r.total += r1.total;
}

// the pixel centre's NDC, the y axis by flip
float ndc_x(uint32_t x, float dx = 0) { return (x + 0.5f + dx) / (W / 2.0f) - 1; }
float ndc_y(uint32_t y, int flip, float dy = 0) { return flip * ((y + 0.5f + dy) / (H / 2.0f) - 1); }

constexpr float TOL = 1.0f / 65536;

}  // namespace

int main() {
    Gh g;
    if (!gh_init(&g, TEST)) return 0;
    int failed = 0;
    for (uint32_t i = 0; i < g.nphys; i++) {
        Dev d;
        if (!open_device(&g, i, &d)) continue;
        static bool host_set = false;
        if (!host_set) {   // (the first device's: the host is per process; LDTRAM's barycentrics on, as only a device
                           // that has them runs it)
            CgShaderHost h = d.host;
            h.fragment_barycentric = 1;
            cg_shader_set_host(&h), host_set = true;
        }
        std::vector<Result> results;
        const Stage vs = vertex_stage();
        auto fragment = [&](const char *name, Sph ps, std::vector<Insn> code, Model model, bool depth = false,
                            bool needs_bary = false, const Stage *vertex = nullptr) {
            Result r;
            r.name = name;
            if (needs_bary && !d.barycentric) {
                r.status = "not run: no fragment barycentrics";
                results.push_back(r);
                return;
            }
            Draw dr;
            dr.stages = {{VK_SHADER_STAGE_VERTEX_BIT, vertex ? *vertex : vs},
                         {VK_SHADER_STAGE_FRAGMENT_BIT, make_stage(CG_SHADER_FRAGMENT, ps.b, code)}};
            dr.fs_info.color_types[0] = CG_SHADER_TYPE_UINT;
            dr.vertices = big_triangle();
            dr.depth = depth;
            Image img;
            r.status = run(&g, &d, dr, name, img);
            if (r.status.empty()) {
                check(r, img, model);
                if (depth)
                    for (uint32_t k = 0; k < W * H; k++) r.total++, r.bad += img.depth[k] != 0.375f;
                r.status = "run";
            }
            results.push_back(r);
        };
        auto ps_with = [](std::initializer_list<std::pair<uint32_t, uint8_t>> generics) {
            Sph s(CG_SHADER_FRAGMENT);
            for (auto [i, m] : generics) s.ps_in(i, m);
            s.ps_target0();
            return s;
        };
        // IPA.PASS of generic 0 (the position: x, y, 0.25, 1), perspective with w = 1: the pixel centre's NDC
        fragment("ipa_pass", ps_with({{0, 2}}), {ipa(0, 0x80), ipa(1, 0x84), ipa(2, 0x88), ipa(3, 0x8c)},
                 [](uint32_t x, uint32_t y, int flip, uint32_t w[4], float *tol) {
                     w[0] = bits(ndc_x(x)), w[1] = bits(ndc_y(y, flip)), w[2] = bits(0.25f), w[3] = bits(1.0f), *tol = TOL;
                     return true;
                 });
        // IPA.PASS.CENTROID: one sample, a pixel covered whole: the centre
        fragment("ipa_centroid", ps_with({{0, 2}}), {ipa(0, 0x80, 1), ipa(1, 0x84, 1), mov_imm(2, 0), mov_imm(3, 0)},
                 [](uint32_t x, uint32_t y, int flip, uint32_t w[4], float *tol) {
                     w[0] = bits(ndc_x(x)), w[1] = bits(ndc_y(y, flip)), w[2] = 0, w[3] = 0, *tol = TOL;
                     return true;
                 });
        // IPA.OFFSET: x + 0.25, y - 0.125 pixels (s4.12: 0x0400, 0xfe00 in R8)
        fragment("ipa_offset", ps_with({{0, 2}}),
                 {mov_imm(8, 0xfe000400u), ipa(0, 0x80, 2, 0, 8), ipa(1, 0x84, 2, 0, 8), mov_imm(2, 0), mov_imm(3, 0)},
                 [](uint32_t x, uint32_t y, int flip, uint32_t w[4], float *tol) {
                     w[0] = bits(ndc_x(x, 0.25f)), w[1] = bits(ndc_y(y, flip, -0.125f)), w[2] = 0, w[3] = 0, *tol = TOL;
                     return true;
                 });
        // IPA.CONSTANT of generic 1 (flat): the provoking vertex's, vertex 0 (10, 20, 30, 40)
        fragment("ipa_constant", ps_with({{1, 1}}), {ipa(0, 0x90, 0, 1), ipa(1, 0x94, 0, 1), ipa(2, 0x98, 0, 1), ipa(3, 0x9c, 0, 1)},
                 [](uint32_t, uint32_t, int, uint32_t w[4], float *) {
                     w[0] = bits(10), w[1] = bits(20), w[2] = bits(30), w[3] = bits(40);
                     return true;
                 });
        // LDTRAM.AB R0, R1 of generic 1's x (vertices 0, 1: 10, 11); LDTRAM.C R2 (vertex 2: 12); R3 = 7
        fragment("ldtram", ps_with({}), {ldtram(0, 0x90, false), ldtram(2, 0x90, true), mov_imm(3, 7)},
                 [](uint32_t, uint32_t, int, uint32_t w[4], float *) {
                     w[0] = bits(10), w[1] = bits(11), w[2] = bits(12), w[3] = 7;
                     return true;
                 }, false, true);
        // PIXLD: COVMASK 1, MY_INDEX 0, CENTROID_OFFSET 0, INNER_COVERAGE 1
        fragment("pixld", ps_with({}), {pixld(0, 1), pixld(1, 3), pixld(2, 2), pixld(3, 4)},
                 [](uint32_t, uint32_t, int, uint32_t w[4], float *) {
                     w[0] = 1, w[1] = 0, w[2] = 0, w[3] = 1;
                     return true;
                 });
        // FSET / FSETP with .FTZ on subnormal operands (nxnative shaders.md, "Comparisons with .FTZ"): KosmicKrisp
        // has no DenormFlushToZero mode, so comparisons must flush subnormals explicitly. PIXLD COVMASK = 1 (the
        // smallest positive subnormal, 1.4e-45f, runtime value so constant propagation cannot fold it); R5 = -subnormal,
        // R6 = +normal (0x00800001). R0: FSET.NEU.FTZ(R4, 0) = 0; R1: FSET.EQ.FTZ(R5, 0) = 1.0f;
        // R2: FSET.GT.FTZ(R6, 0) = 1.0f; R3: FSETP.NEU.FTZ(R4, 0) false -> 2 (not 1).
        {
            auto iadd3_imm = [](uint64_t rd, uint64_t ra, uint32_t imm) -> Insn {
                return {0x810 | G7 | rd << 16 | ra << 24 | (uint64_t)imm << 32, RZ | 7ull << 17 | 7ull << 20 | 7ull << 23};
            };
            auto fset_ftz = [](uint64_t rd, uint64_t ra, uint64_t cmp) -> Insn {
                return {0x20a | G7 | rd << 16 | ra << 24 | RZ << 32, cmp << 12 | 1ull << 16 | 7ull << 23};
            };
            const Insn fsetp_neu_ftz = {0x20b | G7 | 4ull << 24 | RZ << 32,
                                        13ull << 12 | 1ull << 16 | 0ull << 17 | 7ull << 20 | 7ull << 23};
            const Insn mov_p0_1 = {0x802 | 0ull << 12 | 3ull << 16 | 1ull << 32, 0xfull << 8};
            fragment("fset_ftz", ps_with({}),
                     {pixld(4, 1), iadd3_imm(5, 4, 0x80000000u), iadd3_imm(6, 4, 0x00800000u),
                      fset_ftz(0, 4, 13 /* NEU */), fset_ftz(1, 5, 2 /* EQ */), fset_ftz(2, 6, 4 /* GT */),
                      fsetp_neu_ftz, mov_imm(3, 2), mov_p0_1},
                     [](uint32_t, uint32_t, int, uint32_t w[4], float *) {
                         w[0] = 0, w[1] = bits(1.0f), w[2] = bits(1.0f), w[3] = 2;
                         return true;
                     });
        }
        // KILL where generic 0's x < 0 (FSETP.LT P0, R4, 0; @P0 KILL): the left half keeps the clear value; R0-R3 1-4
        fragment("kill", ps_with({{0, 2}}),
                 {ipa(4, 0x80), fsetp_lt0(4), kill_p0(), mov_imm(0, 1), mov_imm(1, 2), mov_imm(2, 3), mov_imm(3, 4)},
                 [](uint32_t x, uint32_t, int, uint32_t w[4], float *) {
                     for (int k = 0; k < 4; k++) w[k] = ndc_x(x) < 0 ? CLEAR : (uint32_t)k + 1;
                     return true;
                 });
        // The depth output (R5, after the sample mask's slot): 0.375 everywhere, the colour 5, 6, 7, 8
        {
            Sph ps = ps_with({});
            ps.ps_depth();
            fragment("frag_depth", ps, {mov_imm(0, 5), mov_imm(1, 6), mov_imm(2, 7), mov_imm(3, 8), mov_imm(5, bits(0.375f))},
                     [](uint32_t, uint32_t, int, uint32_t w[4], float *) {
                         w[0] = 5, w[1] = 6, w[2] = 7, w[3] = 8;
                         return true;
                     }, true);
        }
        // ALD / AST at a uniform register's address in the vertex stage: generic 0 is location 1's (flat: vertex 0's)
        {
            const Stage vur = vertex_stage_ur();
            fragment("ald_ast_uniform", ps_with({{0, 1}}),
                     {ipa(0, 0x80, 0, 1), ipa(1, 0x84, 0, 1), ipa(2, 0x88, 0, 1), ipa(3, 0x8c, 0, 1)},
                     [](uint32_t, uint32_t, int, uint32_t w[4], float *) {
                         w[0] = bits(-1), w[1] = bits(-1), w[2] = bits(0.25f), w[3] = bits(1);
                         return true;
                     }, false, false, &vur);
        }
        // Front facing (IPA of a[0x3fc]: ~0 for a front face, 0 for a back one, Eden's): the triangle in both orders
        // gives one of each, the same at every pixel of a draw
        {
            Result r;
            r.name = "front_facing";
            uint32_t seen[2] = {1, 1};
            for (int order = 0; order < 2 && r.status.empty(); order++) {
                Draw dr;
                const Sph ps = ps_with({});
                dr.stages = {{VK_SHADER_STAGE_VERTEX_BIT, vs},
                             {VK_SHADER_STAGE_FRAGMENT_BIT,
                              make_stage(CG_SHADER_FRAGMENT, ps.b, {ipa(0, 0x3fc, 0, 1), mov_imm(1, 0), mov_imm(2, 0), mov_imm(3, 0)})}};
                dr.fs_info.color_types[0] = CG_SHADER_TYPE_UINT;
                dr.vertices = big_triangle();
                if (order) std::swap_ranges(dr.vertices.begin() + 12, dr.vertices.begin() + 24, dr.vertices.begin() + 24);
                Image img;
                r.status = run(&g, &d, dr, order ? "front_facing_b" : "front_facing_a", img);
                if (!r.status.empty()) break;
                seen[order] = img.color[0];
                for (uint32_t k = 0; k < W * H; k++) {
                    r.total++;
                    r.bad += img.color[4 * k] != seen[order] || (seen[order] != 0 && seen[order] != ~0u);
                }
            }
            if (r.status.empty()) r.status = "run", r.total++, r.bad += seen[0] != ~seen[1];
            results.push_back(r);
        }
        // The primitive id (IPA of a[0x60]): a first triangle of no area, then the covering one: 1 everywhere
        {
            Result r;
            r.name = "primitive_id";
            Draw dr;
            const Sph ps = ps_with({});
            dr.stages = {{VK_SHADER_STAGE_VERTEX_BIT, vs},
                         {VK_SHADER_STAGE_FRAGMENT_BIT,
                          make_stage(CG_SHADER_FRAGMENT, ps.b, {ipa(0, 0x60, 0, 1), mov_imm(1, 0), mov_imm(2, 0), mov_imm(3, 0)})}};
            dr.fs_info.color_types[0] = CG_SHADER_TYPE_UINT;
            std::vector<float> t = big_triangle();
            dr.vertices.assign(36, 0.0f);
            for (int k = 0; k < 3; k++) dr.vertices[12 * k + 3] = 1;
            dr.vertices.insert(dr.vertices.end(), t.begin(), t.end());
            dr.vertex_count = 6;
            Image img;
            r.status = run(&g, &d, dr, "primitive_id", img);
            if (r.status.empty()) {
                check(r, img, [](uint32_t, uint32_t, int, uint32_t w[4], float *) {
                    w[0] = 1, w[1] = w[2] = w[3] = 0;
                    return true;
                });
                r.status = "run";
            }
            results.push_back(r);
        }
        // Tessellation: a patch of the triangle's three vertices; the control stage writes its invocation id (S2R
        // SR 17) to generic 0, reads it back with ALD.O (its own output of that vertex) into generic 1, copies the
        // position and sets every level to 1 (AST.P a[0x0-0x14]); the evaluation stage places the vertex by the
        // coordinates (u, v, 1 - u - v) and passes vertex 1's generic 1 on: the pixel stage reads 1 (flat). The
        // vertex stage writes no point size (point_size < 0, as for a stage another follows); tcs_vs_point_size is
        // the same draw with the vertex stage writing one (the default)
        for (int variant = 0; variant < 2; variant++) {
            Result r;
            r.name = variant ? "tcs_vs_point_size" : "tcs_ald_output";
            if (!d.tessellation) r.status = "not run: no tessellation";
            else {
                Sph tcs(CG_SHADER_TESS_CONTROL);
                tcs.vtg_pos_in(), tcs.vtg_in(0), tcs.vtg_out(0), tcs.vtg_out(1), tcs.vtg_pos_out();
                tcs.word(1, 6u << 24);   // (per-patch attributes: the levels)
                tcs.word(2, 3u << 24);   // (output vertices)
                std::vector<Insn> tc = {s2r(8, 17), ald(0, 0x70, 4, 8), ast(0x70, 0, 4, 8), ast(0x80, 8, 1, 8),
                                        ald(9, 0x80, 1, 8, true), ast(0x90, 9, 1, 8), mov_imm(10, bits(1.0f))};
                for (uint64_t a = 0; a < 0x18; a += 4) tc.push_back(ast_patch(a, 10));
                Sph tes(CG_SHADER_TESS_EVAL);
                tes.vtg_pos_in(), tes.vtg_in(1), tes.vtg_out(1), tes.vtg_pos_out();
                std::vector<Insn> te = {ald(8, 0x2f0, 2),                  // u, v
                                        fadd_neg_imm(10, 8, 1.0f), fadd(10, 10, 9, true),   // w = 1 - u - v
                                        mov_imm(11, 0), mov_imm(12, 1), mov_imm(13, 2)};
                // position = u P0 + v P1 + w P2 (x and y; z 0, w 1)
                for (uint64_t c = 0; c < 2; c++) {
                    te.push_back(ald(20, 0x70 + 4 * c, 1, 11)), te.push_back(ald(21, 0x70 + 4 * c, 1, 12));
                    te.push_back(ald(22, 0x70 + 4 * c, 1, 13));
                    te.push_back(fmul(23 + c, 8, 20)), te.push_back(ffma(23 + c, 9, 21, 23 + c));
                    te.push_back(ffma(23 + c, 10, 22, 23 + c));
                }
                te.push_back(mov_imm(25, 0)), te.push_back(mov_imm(26, bits(1.0f)));
                te.push_back(ast(0x70, 23, 4)), te.push_back(ald(27, 0x90, 1, 12)), te.push_back(ast(0x90, 27, 1));
                Sph ps = ps_with({{1, 1}});
                Draw dr;
                dr.stages = {{VK_SHADER_STAGE_VERTEX_BIT, vs},
                             {VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT, make_stage(CG_SHADER_TESS_CONTROL, tcs.b, tc)},
                             {VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT, make_stage(CG_SHADER_TESS_EVAL, tes.b, te)},
                             {VK_SHADER_STAGE_FRAGMENT_BIT,
                              make_stage(CG_SHADER_FRAGMENT, ps.b, {ipa(0, 0x90, 0, 1), mov_imm(1, 0), mov_imm(2, 0), mov_imm(3, 0)})}};
                dr.fs_info.color_types[0] = CG_SHADER_TYPE_UINT;
                dr.topology = VK_PRIMITIVE_TOPOLOGY_PATCH_LIST;
                dr.patch_points = 3;
                dr.vertices = big_triangle();
                dr.vs_point_size = variant ? 0.0f : -1.0f;
                Image img;
                r.status = run(&g, &d, dr, r.name.c_str(), img);
                if (r.status.empty()) {
                    check(r, img, [](uint32_t, uint32_t, int, uint32_t w[4], float *) {
                        w[0] = 1, w[1] = w[2] = w[3] = 0;
                        return true;
                    });
                    r.status = "run";
                }
            }
            results.push_back(r);
        }
        // The geometry stages, each drawn natively where the device has geometry stages and through the emulation
        // (forced, on any device): both against the model, and the emulation's image against the native one
        auto geometry = [&](const char *name, Draw dr, Model model, Model model1 = nullptr) {
            Image native, emul;
            Result rn, re, rc;
            rn.name = name, re.name = std::string(name) + "_emul", rc.name = std::string(name) + "_emul=native";
            if (!d.geometry) rn.status = "not run: no geometry stages";
            else {
                rn.status = run(&g, &d, dr, name, native);
                if (rn.status.empty()) check_layers(rn, native, model, model1), rn.status = "run";
            }
            re.status = run_emulated(&g, &d, dr, re.name.c_str(), emul);
            if (re.status.empty()) check_layers(re, emul, model, model1), re.status = "run";
            if (rn.status == "run" && re.status == "run") {
                rc.status = "run";
                for (size_t k = 0; k < native.color.size(); k++) {
                    rc.total++;
                    if (native.color[k] != emul.color[k]) {
                        if (rc.bad < 3)
                            printf("    %s word %zu: %08x, native %08x\n", rc.name.c_str(), k, emul.color[k], native.color[k]);
                        rc.bad++;
                    }
                }
            } else rc.status = "not run: one of the two not run";
            results.push_back(rn), results.push_back(re), results.push_back(rc);
        };
        auto gs_draw = [&](const Sph &gs, const std::vector<Insn> &code) {
            Sph ps = ps_with({{0, 1}});
            Draw dr;
            dr.stages = {{VK_SHADER_STAGE_VERTEX_BIT, vs},
                         {VK_SHADER_STAGE_GEOMETRY_BIT, make_stage(CG_SHADER_GEOMETRY, gs.b, code)},
                         {VK_SHADER_STAGE_FRAGMENT_BIT,
                          make_stage(CG_SHADER_FRAGMENT, ps.b,
                                     {ipa(0, 0x80, 0, 1), ipa(1, 0x84, 0, 1), ipa(2, 0x88, 0, 1), ipa(3, 0x8c, 0, 1)})}};
            dr.fs_info.color_types[0] = CG_SHADER_TYPE_UINT;
            return dr;
        };
        // A vertex: the position (x, y, 0, 1) and generic 0 from R24-R27
        auto emit = [](std::vector<Insn> &code, float x, float y) {
            code.push_back(mov_imm(20, bits(x))), code.push_back(mov_imm(21, bits(y)));
            code.push_back(mov_imm(22, 0)), code.push_back(mov_imm(23, bits(1.0f)));
            code.push_back(ast(0x70, 20, 4)), code.push_back(ast(0x80, 24, 4));
            code.push_back(out(RZ, 1));   // OUT.EMIT
        };
        // A point at the origin expanded into a quad over the left half (four OUT.EMIT, OUT.CUT); generic 0 the
        // invocation id (S2R SR 17: 0), the input point's x (ALD a[0x70] of vertex 0: 0), 9, 9
        {
            Sph gs(CG_SHADER_GEOMETRY);
            gs.vtg_pos_in(), gs.vtg_out(0), gs.vtg_pos_out();
            gs.word(3, 7u << 24);   // (output topology: triangle strip)
            gs.word(4, 4u);         // (output vertices at most)
            std::vector<Insn> code = {s2r(24, 17), ald(25, 0x70, 1, RZ), mov_imm(26, 9), mov_imm(27, 9)};
            const float q[4][2] = {{-1, -1}, {0, -1}, {-1, 1}, {0, 1}};
            for (auto &p : q) emit(code, p[0], p[1]);
            code.push_back(out(RZ, 2));   // OUT.CUT
            Draw dr = gs_draw(gs, code);
            dr.topology = VK_PRIMITIVE_TOPOLOGY_POINT_LIST, dr.gs_input = CG_SHADER_POINTS;
            dr.vertices = {0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0};
            dr.vertex_count = 1;
            geometry("geometry_emit", dr, [](uint32_t x, uint32_t, int, uint32_t w[4], float *) {
                const bool in = ndc_x(x) < 0;
                w[0] = in ? 0 : CLEAR, w[1] = in ? 0 : CLEAR, w[2] = in ? 9 : CLEAR, w[3] = in ? 9 : CLEAR;
                return true;
            });
        }
        // A triangle in, two strips of four vertices out (the left and the right half; OUT.CUT after each) and a strip
        // of one (no primitive). Generic 0: the vertex's number k (0-3, 4-7; flat: the provoking vertex's, the first of
        // each triangle in Vulkan's strip order), the invocation id, input vertex 2's x (-1), 9
        {
            Sph gs(CG_SHADER_GEOMETRY);
            gs.vtg_pos_in(), gs.vtg_out(0), gs.vtg_pos_out();
            gs.word(3, 7u << 24), gs.word(4, 9u);
            std::vector<Insn> code = {s2r(25, 17), mov_imm(16, 2), ald(26, 0x70, 1, 16), mov_imm(27, 9)};
            const float q[4][2] = {{-1, -1}, {0, -1}, {-1, 1}, {0, 1}};
            uint32_t k = 0;
            for (float dx : {0.0f, 1.0f}) {
                for (auto &p : q) code.push_back(mov_imm(24, k++)), emit(code, p[0] + dx, p[1]);
                code.push_back(out(RZ, 2));
            }
            code.push_back(mov_imm(24, k)), emit(code, 0, 0), code.push_back(out(RZ, 2));
            Draw dr = gs_draw(gs, code);
            dr.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, dr.gs_input = CG_SHADER_TRIANGLES;
            dr.vertices = big_triangle();
            geometry("geometry_strips", dr, [](uint32_t x, uint32_t y, int flip, uint32_t w[4], float *) {
                const float nx = ndc_x(x), ny = ndc_y(y, flip);
                const float lx = nx < 0 ? nx : nx - 1;   // (the quad's own x: -1..0)
                w[0] = (nx < 0 ? 0 : 4) + (2 * lx + ny + 1 < 0 ? 0 : 1), w[1] = 0, w[2] = bits(-1.0f), w[3] = 9;
                return true;
            });
        }
        // Two invocations (the header's threads per input primitive) of a line: invocation i reads input vertex i's
        // x (ALD a[0x70] at R24 = the invocation id: -1, 0) and draws the quad from it one unit right; generic 0 the
        // invocation id, 5, 6, 7
        {
            Sph gs(CG_SHADER_GEOMETRY);
            gs.vtg_pos_in(), gs.vtg_out(0), gs.vtg_pos_out();
            gs.word(2, 2u << 24), gs.word(3, 7u << 24), gs.word(4, 4u);
            std::vector<Insn> code = {s2r(24, 17), mov_imm(25, 5), mov_imm(26, 6), mov_imm(27, 7),
                                      ald(0, 0x70, 1, 24), mov_imm(5, bits(1.0f)), fadd(1, 0, 5)};
            const uint64_t xs[4] = {0, 1, 0, 1};
            const float ys[4] = {-1, -1, 1, 1};
            for (int v = 0; v < 4; v++) {
                code.push_back(fadd(20, xs[v], RZ)), code.push_back(mov_imm(21, bits(ys[v])));
                code.push_back(mov_imm(22, 0)), code.push_back(mov_imm(23, bits(1.0f)));
                code.push_back(ast(0x70, 20, 4)), code.push_back(ast(0x80, 24, 4)), code.push_back(out(RZ, 1));
            }
            Draw dr = gs_draw(gs, code);
            dr.topology = VK_PRIMITIVE_TOPOLOGY_LINE_LIST, dr.gs_input = CG_SHADER_LINES;
            dr.vertices = {-1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0};
            dr.vertex_count = 2;
            geometry("geometry_invocations", dr, [](uint32_t x, uint32_t, int, uint32_t w[4], float *) {
                w[0] = ndc_x(x) < 0 ? 0 : 1, w[1] = 5, w[2] = 6, w[3] = 7;
                return true;
            });
        }
        // Two points in (x -1 and 0), each expanded into the quad from its x one unit right; generic 0 the primitive
        // id (ALD a[0x60]: 0, 1), the point's x, 3, 4
        {
            Sph gs(CG_SHADER_GEOMETRY);
            gs.vtg_pos_in(), gs.vtg_out(0), gs.vtg_pos_out();
            gs.b[0x17] |= 1;   // (imap_systemb: the primitive id read)
            gs.word(3, 7u << 24), gs.word(4, 4u);
            std::vector<Insn> code = {ald(24, 0x60, 1, RZ), ald(0, 0x70, 1, RZ), mov_imm(26, 3), mov_imm(27, 4),
                                      fadd(25, 0, RZ), mov_imm(5, bits(1.0f)), fadd(1, 0, 5)};
            const uint64_t xs[4] = {0, 1, 0, 1};
            const float ys[4] = {-1, -1, 1, 1};
            for (int v = 0; v < 4; v++) {
                code.push_back(fadd(20, xs[v], RZ)), code.push_back(mov_imm(21, bits(ys[v])));
                code.push_back(mov_imm(22, 0)), code.push_back(mov_imm(23, bits(1.0f)));
                code.push_back(ast(0x70, 20, 4)), code.push_back(ast(0x80, 24, 4)), code.push_back(out(RZ, 1));
            }
            Draw dr = gs_draw(gs, code);
            dr.topology = VK_PRIMITIVE_TOPOLOGY_POINT_LIST, dr.gs_input = CG_SHADER_POINTS;
            dr.vertices = {-1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0};
            dr.vertex_count = 2;
            geometry("geometry_primitives", dr, [](uint32_t x, uint32_t, int, uint32_t w[4], float *) {
                const bool right = ndc_x(x) >= 0;
                w[0] = right, w[1] = bits(right ? 0.0f : -1.0f), w[2] = 3, w[3] = 4;
                return true;
            });
        }
        // A passthrough geometry stage (the header's geometry_passthrough, no code of its own): the triangle as it
        // came, the pixel stage reading generic 1 flat (vertex 0's 10, 20, 30, 40)
        {
            Sph gs(CG_SHADER_GEOMETRY);
            gs.b[3] |= 1;   // (common0 bit 24: geometry_passthrough)
            gs.vtg_pos_in(), gs.vtg_in(0), gs.vtg_in(1), gs.vtg_out(0), gs.vtg_out(1), gs.vtg_pos_out();
            gs.word(3, 7u << 24), gs.word(4, 3u);
            Draw dr = gs_draw(gs, {});
            Sph ps = ps_with({{1, 1}});
            dr.stages[2].second = make_stage(CG_SHADER_FRAGMENT, ps.b,
                                             {ipa(0, 0x90, 0, 1), ipa(1, 0x94, 0, 1), ipa(2, 0x98, 0, 1), ipa(3, 0x9c, 0, 1)});
            dr.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, dr.gs_input = CG_SHADER_TRIANGLES;
            dr.gs_previous_generics = 3;
            dr.vertices = big_triangle();
            geometry("geometry_passthrough", dr, [](uint32_t, uint32_t, int, uint32_t w[4], float *) {
                w[0] = bits(10), w[1] = bits(20), w[2] = bits(30), w[3] = bits(40);
                return true;
            });
        }
        // The layer (AST a[0x64], the header's rt_array_index output): a point in, the whole of layer 0 (7, 0, 1, 2)
        // and the left half of layer 1 (8, 1, 1, 2), each strip's vertices of one layer
        {
            Sph gs(CG_SHADER_GEOMETRY);
            gs.vtg_pos_in(), gs.vtg_out(0), gs.vtg_pos_out();
            gs.b[0x35] |= 2;   // (omap_systemb: the layer written)
            gs.word(3, 7u << 24), gs.word(4, 8u);
            std::vector<Insn> code = {mov_imm(26, 1), mov_imm(27, 2)};
            for (uint32_t layer = 0; layer < 2; layer++) {
                const float right = layer ? 0.0f : 1.0f;
                const float q[4][2] = {{-1, -1}, {right, -1}, {-1, 1}, {right, 1}};
                code.push_back(mov_imm(24, 7 + layer)), code.push_back(mov_imm(25, layer));
                for (auto &p : q) code.push_back(ast(0x64, 25, 1)), emit(code, p[0], p[1]);
                code.push_back(out(RZ, 2));
            }
            Draw dr = gs_draw(gs, code);
            dr.topology = VK_PRIMITIVE_TOPOLOGY_POINT_LIST, dr.gs_input = CG_SHADER_POINTS;
            dr.vertices = {0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0};
            dr.vertex_count = 1, dr.layers = 2;
            geometry("geometry_layer", dr,
                     [](uint32_t, uint32_t, int, uint32_t w[4], float *) {
                         w[0] = 7, w[1] = 0, w[2] = 1, w[3] = 2;
                         return true;
                     },
                     [](uint32_t x, uint32_t, int, uint32_t w[4], float *) {
                         const bool in = ndc_x(x) < 0;
                         w[0] = in ? 8 : CLEAR, w[1] = in ? 1 : CLEAR, w[2] = in ? 1 : CLEAR, w[3] = in ? 2 : CLEAR;
                         return true;
                     });
        }
        // Vertex pulling: every NVN vertex format, 16,384 vertices, the pulled words against the model and against
        // vertex input's (where the device has the format as a vertex format)
        if (!d.vertex_stores) {
            Result r;
            r.name = "vertex_formats", r.status = "not run: no vertexPipelineStoresAndAtomics";
            results.push_back(r);
        } else {
            const std::vector<uint8_t> data = pull_data();
            const Stage pvs = pull_vertex_stage(false);
            for (const VertexFormat &f : kVertexFormats) {
                Result rp, rn;
                rp.name = std::string("vfmt_") + f.name, rn.name = rp.name + "=native";
                std::vector<uint32_t> pulled, native;
                rp.status = pull_run(&g, &d, pvs, f.nvn, f.vk, f.type, true, data, pulled);
                if (rp.status.empty()) {
                    rp.status = "run";
                    const uint32_t fw = cg_shader_vertex_format(f.nvn);
                    for (uint32_t v = 0; v < PULL_VERTICES; v++) {
                        uint32_t want[4];
                        model_fetch(fw, &data[v * PULL_STRIDE], want);
                        for (int k = 0; k < 4; k++) {
                            rp.total++;
                            if (pulled[v * 4 + k] != want[k]) {
                                if (rp.bad < 3)
                                    printf("    %s vertex %u[%d]: %08x, the model %08x\n", rp.name.c_str(), v, k,
                                           pulled[v * 4 + k], want[k]);
                                rp.bad++;
                            }
                        }
                    }
                }
                VkFormatProperties fp = {};
                if (f.vk != VK_FORMAT_UNDEFINED) g.vk.vkGetPhysicalDeviceFormatProperties(g.pd, f.vk, &fp);
                if (!(fp.bufferFeatures & VK_FORMAT_FEATURE_VERTEX_BUFFER_BIT)) rn.status = "not run: not a vertex format here";
                else if (rp.status != "run") rn.status = "not run: pulling not run";
                else {
                    rn.status = pull_run(&g, &d, pvs, f.nvn, f.vk, f.type, false, data, native);
                    if (rn.status.empty()) {
                        rn.status = "run";
                        const uint32_t fw = cg_shader_vertex_format(f.nvn);
                        for (size_t k = 0; k < native.size(); k++)
                            compare_native(rn, fw, (uint32_t)(k / 4), (uint32_t)(k % 4), native[k], pulled[k]);
                    }
                }
                results.push_back(rp), results.push_back(rn);
            }
            // a whole layout: two streams, attribute and binding offsets, an indexed draw with a vertex offset, an
            // attribute with no format
            const PullLayout pl;
            Result rp, rn;
            rp.name = "pull_layout", rn.name = "pull_layout=native";
            std::vector<uint32_t> pulled, native;
            std::vector<bool> used(PULL_LAYOUT_SLOTS);
            for (uint32_t i : pl.indices) used[i + PULL_LAYOUT_OFFSET] = true;
            rp.status = pull_layout(&g, &d, pl, true, pulled);
            if (rp.status.empty()) {
                rp.status = "run";
                for (uint32_t v = 0; v < PULL_LAYOUT_SLOTS; v++) {
                    if (!used[v]) continue;
                    uint32_t want[16];
                    pull_layout_model(pl, v, want);
                    for (uint32_t k = 0; k < 16; k++) {
                        rp.total++;
                        if (pulled[v * 16 + k] != want[k]) {
                            if (rp.bad < 3)
                                printf("    %s vertex %u[%u]: %08x, the model %08x\n", rp.name.c_str(), v, k,
                                       pulled[v * 16 + k], want[k]);
                            rp.bad++;
                        }
                    }
                }
                rn.status = pull_layout(&g, &d, pl, false, native);
                if (rn.status.empty()) {
                    rn.status = "run";
                    const uint32_t fws[3] = {cg_shader_vertex_format(0x25), cg_shader_vertex_format(0x15),
                                             cg_shader_vertex_format(0x2b)};
                    for (uint32_t v = 0; v < PULL_LAYOUT_SLOTS; v++)
                        for (uint32_t k = 0; used[v] && k < 12; k++)
                            compare_native(rn, fws[k / 4], v, k, native[v * 16 + k], pulled[v * 16 + k]);
                }
            } else rn.status = "not run: pulling not run";
            results.push_back(rp), results.push_back(rn);
        }
        // Vertex pulling of per-instance attributes (a divisor of 1 against vertex input too; 3 against the model)
        for (uint32_t divisor : {1u, 3u}) {
            Result rp, rn;
            rp.name = "pull_instances_" + std::to_string(divisor), rn.name = rp.name + "=native";
            Image pi, ni;
            // (the pixels' values in any order: where each instance's point lands is not what is tested)
            const auto sorted = [](const Image &img) {
                std::vector<std::array<uint32_t, 4>> px(W * H);
                for (uint32_t p = 0; p < W * H; p++) memcpy(px[p].data(), &img.color[p * 4], 16);
                std::sort(px.begin(), px.end());
                return px;
            };
            rp.status = pull_instances(&g, &d, true, divisor, pi);
            if (rp.status.empty()) {
                rp.status = "run";
                std::vector<std::array<uint32_t, 4>> want(W * H);
                for (uint32_t i = 0; i < W * H; i++) {
                    const uint32_t e = PULL_FIRST_INSTANCE + i / divisor;
                    want[i] = {1000 * e, 1000 * e + 1, 1000 * e + 2, 1000 * e + 3};
                }
                std::sort(want.begin(), want.end());
                const auto got = sorted(pi);
                for (uint32_t p = 0; p < W * H; p++) {
                    rp.total++;
                    if (got[p] != want[p]) {
                        if (rp.bad < 3)
                            printf("    %s pixel value %u: %08x, the model %08x\n", rp.name.c_str(), p, got[p][0], want[p][0]);
                        rp.bad++;
                    }
                }
            }
            if (divisor != 1) rn.status = "not run: vertex input without a divisor";
            else if (rp.status != "run") rn.status = "not run: pulling not run";
            else if ((rn.status = pull_instances(&g, &d, false, divisor, ni)).empty()) {
                rn.status = "run";
                for (uint32_t k = 0; k < W * H * 4; k++) {
                    rn.total++;
                    if (ni.color[k] != pi.color[k]) {
                        if (rn.bad < 3)
                            printf("    %s word %u: pulled %08x, vertex input %08x\n", rn.name.c_str(), k, pi.color[k], ni.color[k]);
                        rn.bad++;
                    }
                }
            }
            results.push_back(rp);
            if (divisor == 1) results.push_back(rn);
        }
        for (const Result &r : results) {
            const bool exact = r.status == "run" && !r.bad;
            const bool failed_here = !exact && (r.status == "run" || r.status.compare(0, 8, "not run:") != 0);
            const char *known = failed_here ? known_issue(d.driver, r.name) : nullptr;
            const std::string kc = failed_here && !r.classes.empty() ? known_classes(d.driver, r.classes) : "";
            if (!kc.empty()) known = kc.c_str();
            if (failed_here && !known) failed = 1;
            std::string what = r.status == "run" ? (r.bad ? "DIFFERS " : "exact ") + std::to_string(r.total - r.bad) + "/" +
                                                       std::to_string(r.total)
                                                 : r.status;
            if (known) what = "known driver issue: " + std::string(known) + " (" + what + ")";
            printf("OP %-16s %s: %s\n", r.name.c_str(), g.props.deviceName, what.c_str());
        }
        gh_close(&g);
    }
    gh_fini(&g);
    printf("%s: %s\n", TEST, failed ? "FAILED" : "done");
    return failed;
}
