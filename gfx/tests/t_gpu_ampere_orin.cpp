// SPDX-License-Identifier: GPL-3.0-or-later
// Ground truth for the native Ampere front end: nxnative's recordings on a real Ampere GPU (Jetson Orin, sm_87;
// dm/gfx/tests/ampere_orin/, packed by ampere_orin_pack.py into the file CG_TEST_AMPERE_ORIN names). Each of the 193
// recorded ops is the GPU compiler's code for one PTX operation, rewritten so that thread t's W words (inputs, then
// outputs) lie in shared memory at word t * W, with 1,024 rows of inputs and the outputs the Orin computed.
//
// Here each op becomes a compute stage for cg_shader_translate: a prologue loads the thread's row from a storage
// buffer (LDG through the NVN 2 compute storage buffer table at c0 + 0x10) into shared memory, then the op's program
// runs with every EXIT turned into a branch to an epilogue, which copies the outputs back (STG). The SPIR-V runs on
// one Vulkan device (CG_TEST_VK_DEVICE picks it by name; the first that opens otherwise) and every output word is
// compared with the Orin's, bit for bit: a NaN against a NaN counts as equal unless the op's result is raw bits
// (integer kinds, and the packs nxnative marks exact). nxnative's APPROX ops report their largest ULP difference.
//
// This is a report, not a pass / fail: it exits non-zero only when it cannot run what it set out to (a broken pack, a
// lost device). Skips cleanly without the pack or without a device.
//   CG_TEST_AMPERE_ORIN       the pack
//   CG_TEST_AMPERE_ORIN_ONLY  comma-separated op names or families to run
//   CG_TEST_AMPERE_ORIN_DUMP  a folder: each op's SPIR-V as <op>.spv
//   CG_TEST_AMPERE_ORIN_SHOW  mismatching rows printed per op (default 3)
//   CG_TEST_AMPERE_ORIN_REPEAT  each op's dispatch timed: this many more in one command buffer, GPU time a dispatch
//   CG_TEST_NO_FUSED_FMA, CG_TEST_HOST_ROUNDING  the host's fused_fma off, host_rounding on
#include <math.h>

#include <map>
#include <string>
#include <vector>

#include "cradlegfx/shader.h"
#include "gpu_harness.h"

namespace {

const char *const TEST = "t_gpu_ampere_orin";

// ---- the pack

struct Op {
    std::string name, family, ins, outs, note;
    uint32_t flags = 0, cases = 0;
    std::vector<uint8_t> prog;
    std::vector<uint32_t> rows;   // cases * W
    uint32_t w() const { return (uint32_t)(ins.size() + outs.size()); }
};
enum { EXACT_BITS = 1, APPROX = 2 };

bool load_pack(const char *path, std::vector<Op> &ops) {
    FILE *f = fopen(path, "rb");
    if (!f) return false;
    std::vector<uint8_t> b;
    uint8_t buf[65536];
    size_t n;
    while ((n = fread(buf, 1, sizeof buf, f)) > 0) b.insert(b.end(), buf, buf + n);
    fclose(f);
    size_t at = 0;
    bool ok = true;
    auto u32 = [&]() {
        uint32_t v = 0;
        if (at + 4 > b.size()) ok = false;
        else memcpy(&v, &b[at], 4), at += 4;
        return v;
    };
    auto str = [&]() {
        std::string s;
        if (at + 2 > b.size()) return ok = false, s;
        uint16_t len;
        memcpy(&len, &b[at], 2), at += 2;
        if (at + len > b.size()) return ok = false, s;
        s.assign((const char *)&b[at], len), at += len;
        return s;
    };
    if (b.size() < 12 || memcmp(b.data(), "CGAO", 4)) return false;
    at = 4;
    if (u32() != 1) return false;
    uint32_t count = u32();
    for (uint32_t i = 0; i < count && ok; i++) {
        Op o;
        o.name = str(), o.family = str(), o.ins = str(), o.outs = str(), o.note = str();
        o.flags = u32(), o.cases = u32();
        uint32_t pb = u32();
        if (!ok || at + pb > b.size()) return false;
        o.prog.assign(&b[at], &b[at] + pb), at += pb;
        size_t words = (size_t)o.cases * o.w();
        if (at + words * 4 > b.size()) return false;
        o.rows.resize(words);
        memcpy(o.rows.data(), &b[at], words * 4), at += words * 4;
        ops.push_back(std::move(o));
    }
    return ok;
}

// ---- the stage

struct Insn {
    uint64_t lo, hi;
};
constexpr uint64_t G7 = 7ull << 12;   // guard PT
constexpr uint32_t RTID = 250, RCTA = 248, RROW = 249, RSH = 251, RGL = 247, RTMP = 246, UBASE = 60, RZ = 255;

Insn s2r(uint32_t rd, uint32_t sr) { return {0x919 | G7 | (uint64_t)rd << 16, (uint64_t)sr << 8}; }
Insn imad_imm(uint32_t rd, uint32_t ra, uint32_t imm, uint32_t rc) {
    return {0x824 | G7 | (uint64_t)rd << 16 | (uint64_t)ra << 24 | (uint64_t)imm << 32, (uint64_t)rc | 7ull << 17};
}
Insn uldc64(uint32_t urd, uint32_t off) { return {0xab9 | G7 | (uint64_t)urd << 16 | (uint64_t)off << 38, 5ull << 9}; }
Insn ldg(uint32_t rd, uint32_t ra, uint32_t ur, uint32_t off) {
    return {0x981 | G7 | (uint64_t)rd << 16 | (uint64_t)ra << 24 | (uint64_t)ur << 32 | (uint64_t)off << 40,
            1ull << 8 | 4ull << 9 | 1ull << 27};
}
Insn stg(uint32_t ra, uint32_t ur, uint32_t rs, uint32_t off) {
    return {0x986 | G7 | (uint64_t)ra << 24 | (uint64_t)rs << 32 | (uint64_t)off << 40,
            (uint64_t)ur | 1ull << 8 | 4ull << 9 | 1ull << 27};
}
Insn sts(uint32_t ra, uint32_t rs, uint32_t off) {
    return {0x388 | G7 | (uint64_t)ra << 24 | (uint64_t)rs << 32 | (uint64_t)off << 40, 4ull << 9};
}
Insn lds(uint32_t rd, uint32_t ra, uint32_t off) {
    return {0x984 | G7 | (uint64_t)rd << 16 | (uint64_t)ra << 24 | (uint64_t)off << 40, 4ull << 9};
}
Insn exit_() { return {0x94d | G7, 7ull << 23}; }

// The code: prologue, the op's program (EXIT -> BRA to the epilogue, keeping its guard and condition), epilogue.
// *exits: how many EXITs were turned.
std::vector<uint8_t> build_code(const Op &o, int *exits) {
    const uint32_t ni = (uint32_t)o.ins.size(), no = (uint32_t)o.outs.size(), stride = o.w() * 4;
    std::vector<Insn> pro = {s2r(RTID, 33), s2r(RCTA, 37), imad_imm(RROW, RCTA, 32, RTID), imad_imm(RSH, RTID, stride, RZ),
                             imad_imm(RGL, RROW, stride, RZ), uldc64(UBASE, 0x10)};
    for (uint32_t k = 0; k < ni; k++) pro.push_back(ldg(RTMP, RGL, UBASE, 4 * k)), pro.push_back(sts(RSH, RTMP, 4 * k));
    std::vector<Insn> body(o.prog.size() / 16);
    memcpy(body.data(), o.prog.data(), o.prog.size());
    const uint64_t epi = (pro.size() + body.size()) * 16;
    *exits = 0;
    for (size_t i = 0; i < body.size(); i++) {
        Insn &x = body[i];
        if ((x.lo & 0xfff) != 0x94d) continue;
        const uint64_t pc = (pro.size() + i) * 16;
        const int64_t words = ((int64_t)epi - (int64_t)(pc + 16)) / 4;
        const uint64_t off = (uint64_t)words & ((1ull << 48) - 1);
        x.lo = (x.lo & 0xf000) | 0x947 | (off & ((1ull << 30) - 1)) << 34;
        x.hi = (x.hi & (0x1ffull << 18)) | (off >> 30) | (x.hi & ~((1ull << 41) - 1));
        ++*exits;
    }
    std::vector<Insn> all = pro;
    all.insert(all.end(), body.begin(), body.end());
    for (uint32_t k = 0; k < no; k++)
        all.push_back(lds(RTMP, RSH, 4 * (ni + k))), all.push_back(stg(RGL, UBASE, RTMP, 4 * (ni + k)));
    all.push_back(exit_());
    std::vector<uint8_t> code(all.size() * 16);
    memcpy(code.data(), all.data(), code.size());
    return code;
}

void build_control(uint8_t *c, uint32_t code_len, uint32_t shared) {
    memset(c, 0, CG_SHADER_CONTROL_SIZE);
    auto put32 = [&](uint32_t at, uint32_t v) { memcpy(c + at, &v, 4); };
    put32(0, 0x98761234u);
    put32(4, 0xc9);   // NVN 2's version: anything else is read as an NVN 1 control section
    put32(0x38, code_len), put32(0x40, code_len), put32(0x44, code_len);
    uint16_t stage = CG_SHADER_COMPUTE;
    memcpy(c + 0x56, &stage, 2);
    put32(0x58, 32), put32(0x5c, 1), put32(0x60, 1);
    put32(0x64, shared), put32(0x68, 0), put32(0x50, 0);
    c[0xa9] = 0, c[0xb1] = 0, c[0xb2] = 1, c[0xb3] = 0, c[0xb6] = 0;
}

// ---- the device

#define T_DEV_FNS(X)                  \
    X(vkCreateShaderModule)           \
    X(vkDestroyShaderModule)          \
    X(vkCreateDescriptorSetLayout)    \
    X(vkDestroyDescriptorSetLayout)   \
    X(vkCreatePipelineLayout)         \
    X(vkDestroyPipelineLayout)        \
    X(vkCreateComputePipelines)       \
    X(vkDestroyPipeline)              \
    X(vkCreateDescriptorPool)         \
    X(vkDestroyDescriptorPool)        \
    X(vkAllocateDescriptorSets)       \
    X(vkUpdateDescriptorSets)         \
    X(vkCmdBindPipeline)              \
    X(vkCmdBindDescriptorSets)        \
    X(vkCmdPushConstants)             \
    X(vkCmdDispatch)                  \
    X(vkCreateQueryPool)              \
    X(vkDestroyQueryPool)             \
    X(vkCmdResetQueryPool)            \
    X(vkCmdWriteTimestamp)            \
    X(vkGetQueryPoolResults)

struct Dev {
#define T_MEMBER(n) PFN_##n n;
    T_DEV_FNS(T_MEMBER)
#undef T_MEMBER
    CgShaderHost host{};
    bool pin32 = false;
    uint32_t sg_min = 0, sg_max = 0;
};

// The host's cooperative matrix element order (cg_shader_mma_probe): false when its lanes do not hold the console's
// fragment positions (HMMA then expanded per lane)
bool measure_mma_order(Gh *g, Dev *d) {
    std::vector<uint32_t> spv(cg_shader_mma_probe(NULL, 0));
    if (spv.empty() || cg_shader_mma_probe(spv.data(), spv.size()) != spv.size()) return false;
    GhBuffer buf;
    if (!gh_buffer(g, &buf, CG_SHADER_MMA_PROBE_WORDS * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT)) return false;
    cg_shader_mma_probe_input((uint32_t *)buf.map);
    VkShaderModuleCreateInfo mi = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, NULL, 0, spv.size() * 4, spv.data()};
    VkShaderModule mod = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VkPipeline pipe = VK_NULL_HANDLE;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VkDescriptorSet set = VK_NULL_HANDLE;
    VkDescriptorSetLayoutBinding b = {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL};
    VkDescriptorSetLayoutCreateInfo li = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, NULL, 0, 1, &b};
    VkPipelineLayoutCreateInfo pli = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, NULL, 0, 1, &dsl, 0, NULL};
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo rs = {
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO, NULL, 32};
    VkComputePipelineCreateInfo ci = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    VkDescriptorPoolSize ps = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1};
    VkDescriptorPoolCreateInfo dpi = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, NULL, 0, 1, 1, &ps};
    VkResult vr = d->vkCreateShaderModule(g->dev, &mi, NULL, &mod);
    if (vr == VK_SUCCESS) vr = d->vkCreateDescriptorSetLayout(g->dev, &li, NULL, &dsl);
    if (vr == VK_SUCCESS) vr = d->vkCreatePipelineLayout(g->dev, &pli, NULL, &pl);
    ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    ci.stage.pNext = d->pin32 ? &rs : NULL;
    ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    ci.stage.module = mod;
    ci.stage.pName = "main";
    ci.layout = pl;
    if (vr == VK_SUCCESS) vr = d->vkCreateComputePipelines(g->dev, VK_NULL_HANDLE, 1, &ci, NULL, &pipe);
    if (vr == VK_SUCCESS) vr = d->vkCreateDescriptorPool(g->dev, &dpi, NULL, &pool);
    VkDescriptorSetAllocateInfo dai = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, NULL, pool, 1, &dsl};
    if (vr == VK_SUCCESS) vr = d->vkAllocateDescriptorSets(g->dev, &dai, &set);
    bool ok = false;
    if (vr == VK_SUCCESS) {
        VkDescriptorBufferInfo bi = {buf.buffer, 0, CG_SHADER_MMA_PROBE_WORDS * 4};
        VkWriteDescriptorSet wr = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, set, 0, 0, 1,
                                   VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &bi, NULL};
        d->vkUpdateDescriptorSets(g->dev, 1, &wr, 0, NULL);
        VkCommandBuffer cmd = gh_begin(g);
        d->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        d->vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &set, 0, NULL);
        d->vkCmdDispatch(cmd, 1, 1, 1);
        gh_buffer_barrier(g, cmd);
        ok = gh_submit(g) && cg_shader_mma_probe_order((const uint32_t *)buf.map, &d->host);
    }
    printf("%s: cooperative matrix order: %s", TEST, ok ? "A" : vr == VK_SUCCESS ? "not the console's positions\n" : "probe failed\n");
    if (ok) {
        for (int e = 0; e < 8; e++) printf(" %u", d->host.mma_order_a[e]);
        printf(", B");
        for (int e = 0; e < 4; e++) printf(" %u", d->host.mma_order_b[e]);
        printf(", C");
        for (int e = 0; e < 4; e++) printf(" %u", d->host.mma_order_c[e]);
        printf("\n");
    }
    if (pool) d->vkDestroyDescriptorPool(g->dev, pool, NULL);
    if (pipe) d->vkDestroyPipeline(g->dev, pipe, NULL);
    if (pl) d->vkDestroyPipelineLayout(g->dev, pl, NULL);
    if (dsl) d->vkDestroyDescriptorSetLayout(g->dev, dsl, NULL);
    if (mod) d->vkDestroyShaderModule(g->dev, mod, NULL);
    gh_buffer_free(g, &buf);
    return ok;
}

// Like gh_open, with every feature the device has enabled (16-bit and 8-bit types and storage, 64-bit, subgroups,
// cooperative matrices, float atomics) and the host the translations are for.
bool open_device(Gh *g, uint32_t i, Dev *d) {
    g->pd = g->phys[i];
    g->vk.vkGetPhysicalDeviceProperties(g->pd, &g->props);
    g->vk.vkGetPhysicalDeviceMemoryProperties(g->pd, &g->mem);
    g->dev_api = g->props.apiVersion < g->api ? g->props.apiVersion : g->api;
    const char *want = getenv("CG_TEST_VK_DEVICE");
    if (want && *want && !strstr(g->props.deviceName, want)) return false;
    if (g->dev_api < VK_API_VERSION_1_2) {
        printf("%s: %s: skipped: Vulkan 1.2 needed\n", TEST, g->props.deviceName);
        return false;
    }
    uint32_t nq = 0;
    g->vk.vkGetPhysicalDeviceQueueFamilyProperties(g->pd, &nq, NULL);
    VkQueueFamilyProperties qf[16];
    if (nq > 16) nq = 16;
    g->vk.vkGetPhysicalDeviceQueueFamilyProperties(g->pd, &nq, qf);
    g->family = UINT32_MAX;
    for (uint32_t q = 0; q < nq && g->family == UINT32_MAX; q++)
        if (qf[q].queueFlags & VK_QUEUE_COMPUTE_BIT) g->family = q;
    if (g->family == UINT32_MAX) return false;
    uint32_t n = 0;
    g->vk.vkEnumerateDeviceExtensionProperties(g->pd, NULL, &n, NULL);
    std::vector<VkExtensionProperties> e(n ? n : 1);
    g->vk.vkEnumerateDeviceExtensionProperties(g->pd, NULL, &n, e.data());
    static const char *exts[8];
    uint32_t ne = 0;
    const bool coop_ext = gh_has_ext(e.data(), n, "VK_KHR_cooperative_matrix") && !getenv("CG_TEST_NO_COOP");
    const bool af_ext = gh_has_ext(e.data(), n, "VK_EXT_shader_atomic_float");
    if (coop_ext) exts[ne++] = "VK_KHR_cooperative_matrix";
    if (af_ext) exts[ne++] = "VK_EXT_shader_atomic_float";
    if (gh_has_ext(e.data(), n, "VK_KHR_portability_subset")) exts[ne++] = "VK_KHR_portability_subset";
    // (the optional features the 64-bit shared atomics need: CgShaderHost.shared_int64_atomics)
    const bool wg_ext = gh_has_ext(e.data(), n, "VK_KHR_workgroup_memory_explicit_layout");
    if (wg_ext) exts[ne++] = "VK_KHR_workgroup_memory_explicit_layout";
    // (and the 64-bit image atomics': CgShaderHost.image_int64_atomics)
    const bool i64_ext = gh_has_ext(e.data(), n, "VK_EXT_shader_image_atomic_int64");
    if (i64_ext) exts[ne++] = "VK_EXT_shader_image_atomic_int64";

    auto f2fn = (PFN_vkGetPhysicalDeviceFeatures2)g->vk.vkGetInstanceProcAddr(g->instance, "vkGetPhysicalDeviceFeatures2");
    auto p2fn =
        (PFN_vkGetPhysicalDeviceProperties2)g->vk.vkGetInstanceProcAddr(g->instance, "vkGetPhysicalDeviceProperties2");
    if (!f2fn || !p2fn) return false;
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR coop = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
    VkPhysicalDeviceShaderAtomicFloatFeaturesEXT af = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT};
    VkPhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR wg = {
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_FEATURES_KHR};
    VkPhysicalDeviceShaderImageAtomicInt64FeaturesEXT i64 = {
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_IMAGE_ATOMIC_INT64_FEATURES_EXT};
    VkPhysicalDeviceVulkan13Features f13 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    VkPhysicalDeviceVulkan12Features f12 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceVulkan11Features f11 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    VkPhysicalDeviceFeatures2 f2 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    f2.pNext = &f11, f11.pNext = &f12;
    void **tail = &f12.pNext;
    if (g->dev_api >= VK_API_VERSION_1_3) *tail = &f13, tail = &f13.pNext;
    if (coop_ext) *tail = &coop, tail = &coop.pNext;
    if (af_ext) *tail = &af, tail = &af.pNext;
    if (wg_ext) *tail = &wg, tail = &wg.pNext;
    if (i64_ext) *tail = &i64, tail = &i64.pNext;
    f2fn(g->pd, &f2);
    f2.features.robustBufferAccess = VK_FALSE;   // (what the program does out of bounds is not under test)
    f13.robustImageAccess = VK_FALSE;

    VkPhysicalDeviceVulkan13Properties p13 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES};
    VkPhysicalDeviceVulkan12Properties p12 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES};
    VkPhysicalDeviceVulkan11Properties p11 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES};
    VkPhysicalDeviceProperties2 p2 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    p2.pNext = &p11, p11.pNext = &p12;
    if (g->dev_api >= VK_API_VERSION_1_3) p12.pNext = &p13;
    p2fn(g->pd, &p2);

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qi = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, NULL, 0, g->family, 1, &prio};
    VkDeviceCreateInfo di = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &f2, 0, 1, &qi, 0, NULL, ne, exts, NULL};
    VkResult r = g->vk.vkCreateDevice(g->pd, &di, NULL, &g->dev);
    if (r != VK_SUCCESS) {
        printf("%s: %s: skipped: vkCreateDevice failed (%d)\n", TEST, g->props.deviceName, (int)r);
        return false;
    }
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

    // the host
    CgShaderHost &h = d->host;
    h.spirv_version = g->dev_api >= VK_API_VERSION_1_3 ? 0x00010600 : 0x00010500;
    d->sg_min = d->sg_max = p11.subgroupSize;
    if (g->dev_api >= VK_API_VERSION_1_3 && f13.subgroupSizeControl)
        d->sg_min = p13.minSubgroupSize, d->sg_max = p13.maxSubgroupSize;
    d->pin32 = g->dev_api >= VK_API_VERSION_1_3 && f13.subgroupSizeControl && d->sg_min <= 32 && 32 <= d->sg_max &&
               (p13.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT) && d->sg_min != d->sg_max;
    h.subgroup_size = d->sg_max;
    if (d->pin32) h.pinned_stages = 1u << CG_SHADER_COMPUTE;
    h.storage_alignment = (uint32_t)g->props.limits.minStorageBufferOffsetAlignment;
    h.float16 = f12.shaderFloat16, h.int8 = f12.shaderInt8, h.int16 = f2.features.shaderInt16;
    h.float64 = f2.features.shaderFloat64;
    h.float32_atomic_add = af_ext && af.shaderBufferFloat32AtomicAdd;
    // (fused unless CG_TEST_NO_FUSED_FMA: the recorded directed roundings say whether it is; CG_TEST_HOST_ROUNDING:
    // the fast, inexact directed roundings)
    h.fused_fma = !getenv("CG_TEST_NO_FUSED_FMA");
    h.host_rounding = getenv("CG_TEST_HOST_ROUNDING") != NULL;
    h.cooperative_matrix = coop_ext && coop.cooperativeMatrix;
    h.shared_int64_atomics = wg_ext && wg.workgroupMemoryExplicitLayout && f12.shaderSharedInt64Atomics &&
                             !getenv("CG_TEST_NO_SHARED_INT64");
    h.image_int64_atomics = i64_ext && i64.shaderImageInt64Atomics &&
                            gh_format_ok(g, VK_FORMAT_R64_UINT, VK_FORMAT_FEATURE_STORAGE_IMAGE_ATOMIC_BIT) &&
                            !getenv("CG_TEST_NO_IMAGE_INT64");
    if (h.cooperative_matrix && !measure_mma_order(g, d)) h.cooperative_matrix = 0;
    printf("%s: device %s (driver %u.%u, Vulkan %u.%u): subgroup %u..%u%s, f16 %d i8 %d i16 %d f64 %d coopmat %d, "
           "f32 denorm preserve %d flush %d, f16 denorm preserve %d, rte f32 %d, rtz f32 %d\n",
           TEST, g->props.deviceName, VK_VERSION_MAJOR(g->props.driverVersion), VK_VERSION_MINOR(g->props.driverVersion),
           VK_VERSION_MAJOR(g->dev_api), VK_VERSION_MINOR(g->dev_api), d->sg_min, d->sg_max, d->pin32 ? " (pinned 32)" : "",
           h.float16, h.int8, h.int16, h.float64, h.cooperative_matrix, p12.shaderDenormPreserveFloat32,
           p12.shaderDenormFlushToZeroFloat32, p12.shaderDenormPreserveFloat16, p12.shaderRoundingModeRTEFloat32,
           p12.shaderRoundingModeRTZFloat32);
    return true;
}

// ---- the comparison

bool is_nan(uint32_t v, char k) {
    return k == 'f' ? (v & 0x7f800000u) == 0x7f800000u && (v & 0x7fffffu)
         : k == 'h' ? (v & 0x7c00u) == 0x7c00u && (v & 0x3ffu)
         : k == 'b' ? (v & 0x7f80u) == 0x7f80u && (v & 0x7fu)
                    : false;
}
bool is_denorm32(uint32_t v) { return !(v & 0x7f800000u) && (v & 0x7fffffu); }
uint64_t ulps(uint32_t a, uint32_t b, int bits) {
    const uint32_t s = 1u << (bits - 1);
    auto o = [&](uint32_t v) { return v & s ? -(int64_t)(v & (s - 1)) : (int64_t)v; };
    int64_t d = o(a) - o(b);
    return (uint64_t)(d < 0 ? -d : d);
}

struct Result {
    std::string status;   // "run", or why not
    uint32_t matched = 0, cases = 0;
    uint64_t worst_ulp = 0;
    double us = 0;   // CG_TEST_AMPERE_ORIN_REPEAT: GPU microseconds a dispatch
    std::map<std::string, uint32_t> causes;
};

float f32_of(uint32_t u) {
    float f;
    memcpy(&f, &u, 4);
    return f;
}
uint32_t bits_of(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    return u;
}

// A directed-rounding op's round-to-nearest result for the row (to tell "the rounding mode was not applied"), or
// false when the op is not one
bool rn_reference(const Op &o, const uint32_t *in, uint32_t *out) {
    const std::string &n = o.name;
    const size_t us = n.rfind('_');
    const std::string mode = us == std::string::npos ? "" : n.substr(us + 1);
    if (mode != "rz" && mode != "rm" && mode != "rp") return false;
    const std::string stem = n.substr(0, us);
    if (stem == "fadd") *out = bits_of((float)((double)f32_of(in[0]) + (double)f32_of(in[1])));
    else if (stem == "fmul") *out = bits_of((float)((double)f32_of(in[0]) * (double)f32_of(in[1])));
    else if (stem == "ffma") *out = bits_of(fmaf(f32_of(in[0]), f32_of(in[1]), f32_of(in[2])));
    else if (stem == "i2f_s32") *out = bits_of((float)(int32_t)in[0]);
    else if (stem == "f2f_f16") *out = gh_half(f32_of(in[0]));
    else return false;
    return true;
}

// Compares one op's rows; prints the first mismatches
void compare(const Op &o, const uint32_t *got, Result &res, int show) {
    const uint32_t ni = (uint32_t)o.ins.size(), w = o.w();
    const bool exact = o.flags & EXACT_BITS;
    int shown = 0;
    for (uint32_t r = 0; r < o.cases; r++) {
        const uint32_t *in = &o.rows[(size_t)r * w], *gpu = in + ni, *us = got + (size_t)r * w + ni;
        bool din = false;
        for (uint32_t k = 0; k < ni; k++)
            if ((o.ins[k] == 'f' || o.ins[k] == 'F') && is_denorm32(in[k])) din = true;
        bool row_ok = true;
        for (uint32_t k = 0; k < o.outs.size(); k++) {
            const char kind = o.outs[k];
            const int lanes = kind == 'h' || kind == 'b' ? 2 : 1, bits = lanes == 2 ? 16 : 32;
            for (int l = 0; l < lanes; l++) {
                const uint32_t a = lanes == 2 ? (gpu[k] >> (16 * l)) & 0xffff : gpu[k];
                const uint32_t b = lanes == 2 ? (us[k] >> (16 * l)) & 0xffff : us[k];
                if (a == b) continue;
                const char *cause;
                if (kind == 'u') cause = din ? "denorm-in" : "bits";
                else if (is_nan(a, kind) && is_nan(b, kind)) {
                    if (!exact) {
                        res.causes["nan-bits(ok)"]++;
                        continue;
                    }
                    cause = "nan-bits";
                } else if (din) cause = "denorm-in";
                else if (is_nan(a, kind) || is_nan(b, kind)) cause = "nan-one";
                else if (kind == 'f' && (is_denorm32(a) || is_denorm32(b))) cause = "denorm-out";
                else if (((a | b) & ~(1u << (bits - 1))) == 0) cause = "zero-sign";
                else if (uint32_t rn; o.outs.size() == 1 && rn_reference(o, in, &rn) && rn == us[k]) cause = "rn-result";
                else {
                    cause = "other";
                    uint64_t u = ulps(a, b, bits);
                    if (u > res.worst_ulp) res.worst_ulp = u;
                }
                res.causes[cause]++;
                row_ok = false;
            }
        }
        if (row_ok) {
            res.matched++;
            continue;
        }
        if (shown++ < show) {
            printf("    row %u (lane %u): in", r, r % 32);
            for (uint32_t k = 0; k < ni; k++) printf(" %08x", in[k]);
            printf(" | orin");
            for (uint32_t k = 0; k < o.outs.size(); k++) printf(" %08x", gpu[k]);
            printf(" | got");
            for (uint32_t k = 0; k < o.outs.size(); k++) printf(" %08x", us[k]);
            printf("\n");
        }
    }
}

bool selected(const Op &o, const char *only) {
    if (!only || !*only) return true;
    std::string s = only;
    size_t a = 0;
    while (a <= s.size()) {
        size_t b = s.find(',', a);
        if (b == std::string::npos) b = s.size();
        std::string t = s.substr(a, b - a);
        if (t == o.name || t == o.family) return true;
        a = b + 1;
    }
    return false;
}

// ---- one op

struct Run {
    Gh *g;
    Dev *d;
    int show;
    int repeat;   // CG_TEST_AMPERE_ORIN_REPEAT
    const char *dump;
};

void run_op(Run &x, const Op &o, Result &res) {
    Gh *g = x.g;
    Dev *d = x.d;
    res.cases = o.cases;
    if (o.cases % 32 || o.prog.size() % 16 || !o.cases) {
        res.status = "bad op in the pack";
        return;
    }
    int exits = 0;
    std::vector<uint8_t> code = build_code(o, &exits);
    uint8_t ctl[CG_SHADER_CONTROL_SIZE];
    build_control(ctl, (uint32_t)code.size(), 32 * o.w() * 4);
    CgShaderCode sc = {ctl, code.data(), (uint32_t)code.size(), CG_SHADER_CONTROL_SIZE};
    CgShaderResult *tr = NULL;
    CgShaderStatus st = cg_shader_translate(&sc, NULL, NULL, 0, &tr);
    if (st != CG_SHADER_OK) {
        res.status = std::string(cg_shader_status_name(st)) + ": " + cg_shader_reason(tr);
        cg_shader_free(tr);
        return;
    }
    size_t nwords = 0;
    const uint32_t *spv = cg_shader_spirv(tr, &nwords);
    const CgShaderReflection *rf = cg_shader_reflection(tr);
    if (x.dump && *x.dump) {
        std::string p = std::string(x.dump) + "/" + o.name + ".spv";
        if (FILE *f = fopen(p.c_str(), "wb")) fwrite(spv, 4, nwords, f), fclose(f);
    }
    // the bindings: the c0 uniform buffer and the storage buffer of the table's entry at c0 + 0x10
    std::vector<VkDescriptorSetLayoutBinding> lb;
    int ubo_binding = -1, ssbo_binding = -1, image_binding = -1;
    std::string bad;
    for (uint32_t i = 0; i < rf->resource_count; i++) {
        const CgShaderResource &r = rf->resources[i];
        if (r.kind == CG_SHADER_RES_UNIFORM && r.bank == 0 && r.count == 1) ubo_binding = (int)r.binding;
        else if (r.kind == CG_SHADER_RES_STORAGE && r.bank == 0 && r.offset == 0x10 && r.count == 1)
            ssbo_binding = (int)r.binding;
        else if (r.kind == CG_SHADER_RES_IMAGE && r.format == CG_SHADER_FMT_R64_UINT && r.count == 1)
            image_binding = (int)r.binding;   // (a 64-bit atomic's image: one texel a row, 1,024 x 1 R64_UINT)
        else {
            char t[96];
            snprintf(t, sizeof t, " resource kind %u bank %u offset %#x count %u;", r.kind, r.bank, r.offset, r.count);
            bad += t;
            continue;
        }
        VkDescriptorSetLayoutBinding b = {r.binding, r.kind == CG_SHADER_RES_UNIFORM ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER
                                                     : r.kind == CG_SHADER_RES_IMAGE ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
                                                                                     : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                          1, VK_SHADER_STAGE_COMPUTE_BIT, NULL};
        lb.push_back(b);
    }
    if (!bad.empty() || ssbo_binding < 0 || (rf->features & CG_SHADER_F_GLOBAL_MEMORY)) {
        res.status = "unexpected bindings:" + bad + (ssbo_binding < 0 ? " no storage buffer for c0+0x10;" : "") +
                     ((rf->features & CG_SHADER_F_GLOBAL_MEMORY) ? " global memory pointers;" : "");
        cg_shader_free(tr);
        return;
    }
    if ((rf->features & CG_SHADER_F_COOPERATIVE_MATRIX) && !d->host.cooperative_matrix) {
        res.status = "needs cooperative matrices";
        cg_shader_free(tr);
        return;
    }
    GhImage image64;
    memset(&image64, 0, sizeof image64);
    if (image_binding >= 0 && (o.cases > 1024 || !gh_image(g, &image64, VK_FORMAT_R64_UINT, 1024, 1, VK_IMAGE_USAGE_STORAGE_BIT))) {
        res.status = "64-bit image allocation failed";
        cg_shader_free(tr);
        return;
    }
    // buffers
    const VkDeviceSize data_bytes = (VkDeviceSize)o.cases * o.w() * 4, c0_bytes = 65536;
    GhBuffer data, c0;
    if (!gh_buffer(g, &data, data_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT) ||
        !gh_buffer(g, &c0, c0_bytes, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT)) {
        res.status = "buffer allocation failed";
        cg_shader_free(tr);
        return;
    }
    uint32_t *rows = (uint32_t *)data.map;
    const uint32_t ni = (uint32_t)o.ins.size(), w = o.w();
    for (uint32_t r = 0; r < o.cases; r++)
        for (uint32_t k = 0; k < w; k++) rows[(size_t)r * w + k] = k < ni ? o.rows[(size_t)r * w + k] : 0xdeadbeefu;
    memset(c0.map, 0, c0_bytes);
    const uint32_t wg[4] = {o.cases / 32, 1, 1, 0};
    memcpy(c0.map, wg, sizeof wg);
    const uint64_t base = 0;
    const uint32_t size = (uint32_t)data_bytes;
    memcpy((uint8_t *)c0.map + 0x10, &base, 8);
    memcpy((uint8_t *)c0.map + 0x18, &size, 4);

    VkShaderModuleCreateInfo mi = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, NULL, 0, nwords * 4, spv};
    VkShaderModule mod = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VkPipeline pipe = VK_NULL_HANDLE;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VkDescriptorSet set = VK_NULL_HANDLE;
    VkResult vr = d->vkCreateShaderModule(g->dev, &mi, NULL, &mod);
    VkDescriptorSetLayoutCreateInfo li = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, NULL, 0,
                                          (uint32_t)lb.size(), lb.data()};
    if (vr == VK_SUCCESS) vr = d->vkCreateDescriptorSetLayout(g->dev, &li, NULL, &dsl);
    VkPushConstantRange pcr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, rf->push_constant_bytes};
    VkPipelineLayoutCreateInfo pli = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, NULL, 0, 1, &dsl,
                                      rf->push_constant_bytes ? 1u : 0u, &pcr};
    if (vr == VK_SUCCESS) vr = d->vkCreatePipelineLayout(g->dev, &pli, NULL, &pl);
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo rs = {
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO, NULL, 32};
    VkComputePipelineCreateInfo ci = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    ci.stage.pNext = d->pin32 ? &rs : NULL;
    ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    ci.stage.module = mod;
    ci.stage.pName = "main";
    ci.layout = pl;
    if (vr == VK_SUCCESS) vr = d->vkCreateComputePipelines(g->dev, VK_NULL_HANDLE, 1, &ci, NULL, &pipe);
    VkDescriptorPoolSize ps[3] = {{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1}, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1},
                                  {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1}};
    VkDescriptorPoolCreateInfo dpi = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, NULL, 0, 1, 3, ps};
    if (vr == VK_SUCCESS) vr = d->vkCreateDescriptorPool(g->dev, &dpi, NULL, &pool);
    VkDescriptorSetAllocateInfo dai = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, NULL, pool, 1, &dsl};
    if (vr == VK_SUCCESS) vr = d->vkAllocateDescriptorSets(g->dev, &dai, &set);
    if (vr != VK_SUCCESS) {
        char t[64];
        snprintf(t, sizeof t, "pipeline creation failed (%d)", (int)vr);
        res.status = t;
    } else {
        VkDescriptorBufferInfo bi[2] = {{c0.buffer, 0, c0_bytes}, {data.buffer, 0, data_bytes}};
        VkWriteDescriptorSet wr[3];
        VkDescriptorImageInfo ii = {VK_NULL_HANDLE, image64.view, VK_IMAGE_LAYOUT_GENERAL};
        uint32_t nw = 0;
        if (ubo_binding >= 0)
            wr[nw++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, set, (uint32_t)ubo_binding, 0, 1,
                        VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, NULL, &bi[0], NULL};
        wr[nw++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, set, (uint32_t)ssbo_binding, 0, 1,
                    VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &bi[1], NULL};
        if (image_binding >= 0)
            wr[nw++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, set, (uint32_t)image_binding, 0, 1,
                        VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &ii, NULL, NULL};
        d->vkUpdateDescriptorSets(g->dev, nw, wr, 0, NULL);
        VkCommandBuffer cmd = gh_begin(g);
        if (image_binding >= 0) {   // (the general layout; the program sets each texel first)
            gh_barrier(g, cmd, image64.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
        }
        d->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        d->vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &set, 0, NULL);
        if (rf->push_constant_bytes) {
            std::vector<uint8_t> zeros(rf->push_constant_bytes, 0);
            d->vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, rf->push_constant_bytes, zeros.data());
        }
        d->vkCmdDispatch(cmd, o.cases / 32, 1, 1);
        gh_buffer_barrier(g, cmd);
        if (!gh_submit(g)) res.status = "LOST";
        else {
            res.status = "run";
            compare(o, rows, res, x.show);
            if (x.repeat > 0) {   // (the same dispatch again, between two timestamps)
                VkQueryPoolCreateInfo qi = {VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, NULL, 0, VK_QUERY_TYPE_TIMESTAMP, 2, 0};
                VkQueryPool qp = VK_NULL_HANDLE;
                if (d->vkCreateQueryPool(g->dev, &qi, NULL, &qp) == VK_SUCCESS) {
                    VkCommandBuffer c2 = gh_begin(g);
                    d->vkCmdResetQueryPool(c2, qp, 0, 2);
                    d->vkCmdBindPipeline(c2, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
                    d->vkCmdBindDescriptorSets(c2, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &set, 0, NULL);
                    if (rf->push_constant_bytes) {
                        std::vector<uint8_t> zeros(rf->push_constant_bytes, 0);
                        d->vkCmdPushConstants(c2, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, rf->push_constant_bytes, zeros.data());
                    }
                    d->vkCmdWriteTimestamp(c2, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0);
                    for (int k = 0; k < x.repeat; k++) d->vkCmdDispatch(c2, o.cases / 32, 1, 1);
                    d->vkCmdWriteTimestamp(c2, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 1);
                    uint64_t ts[2] = {0, 0};
                    if (gh_submit(g) && d->vkGetQueryPoolResults(g->dev, qp, 0, 2, sizeof ts, ts, 8,
                                                                 VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS)
                        res.us = (double)(ts[1] - ts[0]) * g->props.limits.timestampPeriod / 1000.0 / x.repeat;
                    d->vkDestroyQueryPool(g->dev, qp, NULL);
                }
            }
        }
    }
    if (pool) d->vkDestroyDescriptorPool(g->dev, pool, NULL);
    if (pipe) d->vkDestroyPipeline(g->dev, pipe, NULL);
    if (pl) d->vkDestroyPipelineLayout(g->dev, pl, NULL);
    if (dsl) d->vkDestroyDescriptorSetLayout(g->dev, dsl, NULL);
    if (mod) d->vkDestroyShaderModule(g->dev, mod, NULL);
    gh_buffer_free(g, &data);
    gh_buffer_free(g, &c0);
    if (image64.image) gh_image_free(g, &image64);
    cg_shader_free(tr);
}

}  // namespace

int main() {
    setvbuf(stdout, NULL, _IOLBF, 0);
    const char *pack = getenv("CG_TEST_AMPERE_ORIN");
    if (!pack || !*pack) {
        printf("%s: skipped: CG_TEST_AMPERE_ORIN (the pack ampere_orin_pack.py makes) is not set\n", TEST);
        return 0;
    }
    std::vector<Op> ops;
    if (!load_pack(pack, ops)) {
        fprintf(stderr, "%s: %s: not a readable pack\n", TEST, pack);
        return 1;
    }
    Gh g;
    if (!gh_init(&g, TEST)) return 0;
    Dev d;
    bool opened = false;
    for (uint32_t i = 0; i < g.nphys && !opened; i++) opened = open_device(&g, i, &d);
    if (!opened) {
        printf("%s: skipped: no device opened\n", TEST);
        gh_fini(&g);
        return 0;
    }
    cg_shader_set_host(&d.host);
    const char *show_env = getenv("CG_TEST_AMPERE_ORIN_SHOW");
    const char *repeat_env = getenv("CG_TEST_AMPERE_ORIN_REPEAT");
    Run x = {&g, &d, show_env ? atoi(show_env) : 3, repeat_env ? atoi(repeat_env) : 0, getenv("CG_TEST_AMPERE_ORIN_DUMP")};
    const char *only = getenv("CG_TEST_AMPERE_ORIN_ONLY");
    struct Fam {
        uint32_t ops = 0, exact = 0, rows = 0, matched = 0, not_run = 0;
    };
    std::map<std::string, Fam> fams;
    std::vector<std::string> order;
    int lost = 0;
    for (const Op &o : ops) {
        if (!selected(o, only)) continue;
        Result res;
        if (lost) res.status = "LOST (an earlier op lost the device)";
        else run_op(x, o, res);
        if (res.status.rfind("LOST", 0) == 0) lost = 1;
        if (!fams.count(o.family)) order.push_back(o.family);
        Fam &f = fams[o.family];
        f.ops++;
        f.rows += o.cases;
        const char *tag = (o.flags & APPROX) ? " [approx]" : "";
        if (res.status != "run") {
            f.not_run++;
            printf("OP %-22s %-12s %s: NOT RUN: %s%s%s%s\n", o.name.c_str(), o.family.c_str(), g.props.deviceName,
                   res.status.c_str(), tag, o.note.empty() ? "" : " | nxnative: ", o.note.c_str());
            continue;
        }
        f.matched += res.matched;
        if (res.matched == res.cases) f.exact++;
        std::string why;
        for (auto &c : res.causes) why += " " + c.first + "=" + std::to_string(c.second);
        printf("OP %-22s %-12s %s: %u/%u%s%s", o.name.c_str(), o.family.c_str(), g.props.deviceName, res.matched,
               res.cases, res.matched == res.cases ? " exact" : "", tag);
        if (!why.empty()) printf(" |%s", why.c_str());
        if (res.worst_ulp) printf(" | max ulp %llu", (unsigned long long)res.worst_ulp);
        if (res.us > 0) printf(" | %.1f us a dispatch", res.us);
        if (!o.note.empty()) printf(" | nxnative: %s", o.note.c_str());
        printf("\n");
    }
    printf("%s: %s: per family (ops exact / ops, rows matched / rows, ops not run)\n", TEST, g.props.deviceName);
    Fam all;
    for (auto &n : order) {
        Fam &f = fams[n];
        printf("FAM %-12s %u/%u ops exact, %u/%u rows, %u not run\n", n.c_str(), f.exact, f.ops, f.matched, f.rows,
               f.not_run);
        all.ops += f.ops, all.exact += f.exact, all.rows += f.rows, all.matched += f.matched, all.not_run += f.not_run;
    }
    printf("FAM %-12s %u/%u ops exact, %u/%u rows, %u not run\n", "all", all.exact, all.ops, all.matched, all.rows,
           all.not_run);
    gh_fini(&g);
    return lost ? 1 : 0;
}
