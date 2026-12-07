// SPDX-License-Identifier: GPL-3.0-or-later
// The Vulkan back end of the core: what its files share. It makes buffers and images, shader objects from the
// translations, encodes the schedule (dynamic rendering, dynamic state, push descriptors), submits, fences and presents.
// Everything above the schedule is the core's (core_int.h).
#pragma once
#define VK_NO_PROTOTYPES
#include "platform_discard.h"
#include <vulkan/vulkan.h>

#include <atomic>
#include <memory>
#include <map>
#include <list>
#include <set>
#include <unordered_map>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

#include "../core_int.h"   // (relative to this folder: the tests include it as core/vk/vk_int.h)
#include "../manifest.h"
#include "../pipeline.h"
#include "platform.h"
#include "../program.h"

namespace cg {

// ---- the entry points, loaded at run time (vk_dev.cpp)
#define CG_VK_GLOBAL(X) X(vkCreateInstance) X(vkEnumerateInstanceExtensionProperties)
#define CG_VK_INSTANCE(X)                                                                                              \
    X(vkDestroyInstance) X(vkEnumeratePhysicalDevices) X(vkGetPhysicalDeviceProperties2)                               \
    X(vkGetPhysicalDeviceProperties) X(vkGetPhysicalDeviceMemoryProperties) X(vkGetPhysicalDeviceQueueFamilyProperties) \
    X(vkGetPhysicalDeviceFeatures2) X(vkCreateDevice) X(vkGetDeviceProcAddr) X(vkEnumerateDeviceExtensionProperties)   \
    X(vkGetPhysicalDeviceFormatProperties) X(vkDestroySurfaceKHR) X(vkGetPhysicalDeviceSurfaceCapabilitiesKHR)         \
    X(vkGetPhysicalDeviceSurfaceFormatsKHR) X(vkGetPhysicalDeviceSurfacePresentModesKHR)                              \
    X(vkGetPhysicalDeviceSurfaceSupportKHR) X(vkCreateDebugUtilsMessengerEXT) X(vkDestroyDebugUtilsMessengerEXT)
#define CG_VK_DEVICE(X)                                                                                                \
    X(vkDestroyDevice) X(vkGetDeviceQueue) X(vkDeviceWaitIdle) X(vkQueueSubmit2) X(vkQueueWaitIdle)                    \
    X(vkCreateBuffer) X(vkDestroyBuffer) X(vkGetBufferMemoryRequirements) X(vkBindBufferMemory)                        \
    X(vkCreateImage) X(vkDestroyImage) X(vkGetImageMemoryRequirements) X(vkBindImageMemory)                            \
    X(vkCreateImageView) X(vkDestroyImageView) X(vkCreateSampler) X(vkDestroySampler)                                  \
    X(vkAllocateMemory) X(vkFreeMemory) X(vkMapMemory) X(vkUnmapMemory)                                                \
    X(vkCreateCommandPool) X(vkDestroyCommandPool) X(vkAllocateCommandBuffers) X(vkResetCommandPool)                   \
    X(vkBeginCommandBuffer) X(vkEndCommandBuffer)                                                                      \
    X(vkCreateSemaphore) X(vkDestroySemaphore) X(vkWaitSemaphores) X(vkGetSemaphoreCounterValue) X(vkSignalSemaphore)  \
    X(vkCreateDescriptorSetLayout) X(vkDestroyDescriptorSetLayout) X(vkCreatePipelineLayout)                           \
    X(vkDestroyPipelineLayout)                                                                                         \
    X(vkCmdPipelineBarrier2) X(vkCmdCopyBuffer) X(vkCmdCopyBufferToImage) X(vkCmdCopyImageToBuffer)                    \
    X(vkCmdCopyImage) X(vkCmdBlitImage) X(vkCmdResolveImage) X(vkCmdUpdateBuffer) X(vkCmdFillBuffer) X(vkCmdClearColorImage) \
    X(vkCmdClearDepthStencilImage) X(vkCmdBeginRendering) X(vkCmdEndRendering) X(vkCmdClearAttachments)                \
    X(vkCmdBindVertexBuffers2) X(vkCmdBindIndexBuffer) X(vkCmdDraw) X(vkCmdDrawIndexed) X(vkCmdDrawIndexedIndirect)    \
    X(vkCmdSetViewportWithCount) X(vkCmdSetScissorWithCount) X(vkCmdSetCullMode) X(vkCmdSetFrontFace)                  \
    X(vkCmdSetPrimitiveTopology) X(vkCmdSetDepthTestEnable) X(vkCmdSetDepthWriteEnable) X(vkCmdSetDepthCompareOp)      \
    X(vkCmdSetDepthBoundsTestEnable) X(vkCmdSetStencilTestEnable) X(vkCmdSetStencilOp) X(vkCmdSetRasterizerDiscardEnable) \
    X(vkCmdSetDepthBiasEnable) X(vkCmdSetPrimitiveRestartEnable) X(vkCmdSetStencilCompareMask)                         \
    X(vkCmdSetStencilWriteMask) X(vkCmdSetStencilReference) X(vkCmdSetBlendConstants) X(vkCmdSetDepthBias)             \
    X(vkCmdSetLineWidth)                                                                                               \
    X(vkCreateShadersEXT) X(vkDestroyShaderEXT) X(vkCmdBindShadersEXT) X(vkCmdSetVertexInputEXT)                       \
    X(vkGetShaderBinaryDataEXT)                                                                                        \
    X(vkCmdSetPolygonModeEXT) X(vkCmdSetRasterizationSamplesEXT) X(vkCmdSetSampleMaskEXT)                              \
    X(vkCmdSetAlphaToCoverageEnableEXT) X(vkCmdSetColorBlendEnableEXT) X(vkCmdSetColorBlendEquationEXT)                \
    X(vkCmdSetColorWriteMaskEXT) X(vkCmdSetLogicOpEnableEXT) X(vkCmdSetDepthClampEnableEXT)                            \
    X(vkCmdPushDescriptorSetKHR) X(vkCmdPushConstants) X(vkCreateComputePipelines) X(vkCmdDispatch)                    \
    X(vkCmdDrawIndirect)                                                                                               \
    X(vkCreateSwapchainKHR) X(vkDestroySwapchainKHR) X(vkGetSwapchainImagesKHR) X(vkAcquireNextImageKHR)               \
    X(vkQueuePresentKHR) X(vkCreateFence) X(vkDestroyFence) X(vkWaitForFences) X(vkResetFences)                       \
    X(vkCreateQueryPool) X(vkDestroyQueryPool) X(vkGetQueryPoolResults) X(vkCmdResetQueryPool) X(vkCmdWriteTimestamp2) X(vkCmdBeginQuery) X(vkCmdEndQuery) \
    X(vkCreateShaderModule) X(vkDestroyShaderModule) X(vkCreateGraphicsPipelines) X(vkDestroyPipeline)                \
    X(vkCreatePipelineBinariesKHR) X(vkDestroyPipelineBinaryKHR) X(vkGetPipelineBinaryDataKHR) X(vkGetPipelineKeyKHR) \
    X(vkReleaseCapturedPipelineDataKHR)                                                                                 \
    X(vkCreatePipelineCache) X(vkDestroyPipelineCache) X(vkGetPipelineCacheData) X(vkCmdBindPipeline)                \
    X(vkCreateDescriptorPool) X(vkDestroyDescriptorPool) X(vkResetDescriptorPool) X(vkAllocateDescriptorSets)          \
    X(vkUpdateDescriptorSets)                                                                                          \
    X(vkCmdBindDescriptorSets) X(vkCreateBufferView) X(vkDestroyBufferView) X(vkCmdDispatchIndirect)                \
    X(vkGetBufferDeviceAddress)                                                                                        \
    X(vkCmdDrawMeshTasksEXT) X(vkCmdDrawMeshTasksIndirectEXT) X(vkCmdDrawMeshTasksIndirectCountEXT)

#define CG_VK_DECL(n) extern PFN_##n n;
CG_VK_GLOBAL(CG_VK_DECL) CG_VK_INSTANCE(CG_VK_DECL) CG_VK_DEVICE(CG_VK_DECL)
#undef CG_VK_DECL

// ---- formats (vk_format.cpp)
VkFormat vk_format(uint32_t nvn_format);              // VK_FORMAT_UNDEFINED: none
VkFormat vk_vertex_format(uint32_t nvn_format);
VkImageAspectFlags vk_aspects(uint32_t nvn_format);
struct Vk;

enum MirrorWriteKind { MW_OTHER, MW_STORAGE, MW_STORAGE_END, MW_STORAGE_BOUNDED, MW_PHYSICAL, MW_TEXEL, MW_TEXEL_DYNAMIC, MW_COPY, MW_FILL, MW_UPDATE, MW_COUNT };
struct MirrorSource {
    MirrorWriteKind kind = MW_OTHER;
    const Program *program = nullptr;
    int stage = -1;
    uint32_t binding = 0;
};
struct MirrorReport {
    uint64_t pages = 0, bytes = 0;
    uint64_t pool = 0, addr = 0, size = 0;
    int stage = -1;
    uint32_t binding = 0;
    uint8_t hash[8] = {};
};
struct SubmitRecorder;
struct GuestSnapshot;
struct EncodeJob;
VkFormat vk_format_dev(const Vk *v, uint32_t nvn_format);   // vk_format with the device's stand-ins (no D24 on Apple)

// ---- device memory (sub-allocated from per-kind blocks in vk_dev.cpp, dedicated above threshold)
struct Alloc {
    VkDeviceMemory mem = VK_NULL_HANDLE;
    void *map = nullptr;
    uint64_t off = 0, size = 0;
    int32_t block = -1;   // index into Vk::mem_blocks, or -1 for a dedicated vkAllocateMemory
};

// A pool's buffer (vk_mem.cpp): its device-local copy (registered on pool_add, VkBuffer allocated lazily on first
// buffer use unless the guest page table needs it at once), or (CG_MEM_IMPORT) the guest pages themselves, made at
// pool_add
enum { POOL_COPY = 0, POOL_IMPORTED, POOL_PLACED };
struct PoolBuf {
    uint64_t addr = 0, size = 0;
    int cpu_visible = 0;
    int texture_only = 0;
    int no_cpu_write = 0;   // CG_POOL_NO_CPU_WRITE: its pages are not asked for after the first upload
    VkBuffer buf = VK_NULL_HANDLE;
    Alloc a;             // a copy: from vk_alloc; imported or placed: a dedicated allocation of its own (a.block -1,
                         // not counted by the sub-allocator: never through vk_free)
    int need_full = 0;   // every page goes up once buf is materialized (a copy only)
    int kind = POOL_COPY;     // POOL_*: a copy, or the guest pages (imported, or a placed map over them)
    PlatDiscardPin *discard_pin = nullptr;  // held through retirement and spare caching
    uint64_t lo = 0, hi = 0;  // imported or placed: the host pages [lo, hi) the memory covers (buf bound at addr - lo)
    // Its copy could not be made at Vk::mem_free_gen == fail_gen - 1 (0: never failed): not tried again until memory
    // is freed (an image destroyed, a pool removed, device memory returned), so a pool that does not fit does not
    // repeat the wait and the eviction at every command that names it
    uint64_t fail_gen = 0;
    uint64_t watch_id = 0;
    bool mirror_tracked = false;
    mutable std::vector<CgRange> mirror_gpu_ranges;
};

// A removed pool whose buffer and memory are kept for a pool made again over the same storage (vk_mem.cpp, "Spare
// pools"): Unreal's Bink planes are pools made and finalized every movie frame over a few recurring addresses
struct SparePool {
    PoolBuf p;
    uint64_t at_ns = 0;   // when it was removed
};

// An image the core made for a CgImage (vk_img.cpp)
struct Img {
    CgImage d;
    uint64_t key;
    VkImage img = VK_NULL_HANDLE;
    Alloc a;
    VkFormat fmt;
    VkImageAspectFlags aspects;
    uint32_t layers;
    int dirty;           // its storage was written by the CPU: upload before use
    uint32_t dirty_levels = 0;   // dirty 1: only these levels (bits), 0 every level
    int gpu_written = 0; // drawn into or copied into by the GPU
    uint32_t gpu_levels = 0;     // the levels the GPU wrote (bits; storage writes: all)
    // its storage is older than what the GPU drew (vk_img_write_back's to copy; cleared once copied, or when the CPU
    // writes the storage, whose bytes are then the newest), and the batch that last drew it
    uint8_t wb_stale = 0, wb_indexed = 0;
    uint64_t wb_fence = 0;
    uint64_t last_frame = 0;   // Vk::frame_seq when last referenced (for idle eviction)
    uint64_t pool_view_serial = 0;  // identity of this image's Vulkan views, assigned on first pool registration
    uint32_t pool_ref = 0;     // number of descriptor-pool slots currently pointing to this image
    uint8_t astc_bw = 0, astc_bh = 0, astc_srgb = 0;   // ASTC transcoded (the device has no ASTC): the block size
    uint8_t astc_bc = 0;                               // ... kept as BC3 (3) or BC7 (7); 0: as RGBA8
    uint8_t storage = 0;                               // usable as a storage image (its format, single-sampled)
    VkImageUsageFlags usage = 0;                       // what it was made for
    std::unordered_map<uint64_t, VkImageView> views;
};

struct MirrorBindingWrite { std::vector<CgRange> ranges; bool whole = false; };
struct MirrorStageWrites {
    std::unordered_map<uint32_t, MirrorBindingWrite> bindings;
    bool complete = false, physical = false;
};
MirrorStageWrites vk_mirror_stage_writes(const StageBin &stage);
inline bool storage_readonly_reflection(const CgShaderResource &res) {
    return res.kind == CG_SHADER_RES_STORAGE && res.count == 1 &&
           (res.flags & CG_SHADER_RES_READ) && !(res.flags & CG_SHADER_RES_WRITTEN);
}
inline bool vk_storage_readonly(const CgShaderResource &res, const MirrorStageWrites &writes) {
    return storage_readonly_reflection(res) && writes.complete && !writes.bindings.count(res.binding);
}

// A built program (vk_prog.cpp)
struct VkProg {
    VkShaderEXT sh[CG_STAGES] = {};
    VkShaderModule mod[CG_STAGES] = {};   // the pipeline path's (pipeline.h): the stages as modules
    VkShaderStageFlagBits bits[CG_STAGES] = {};
    VkDescriptorSetLayout set[CG_STAGES] = {};
    int set_of[CG_STAGES];   // 0 for a stage the program has (every stage is in set 0), -1 none
    int use_desc_set = 0;    // 1 when set 0 exceeds maxPushDescriptors and uses per-frame VkDescriptorSet allocation
    bool mirror_storage_writes = false, mirror_global_writes = false, mirror_texel_writes = false;
    MirrorStageWrites mirror_stage[CG_STAGES];
    std::vector<uint32_t> readonly_storage[CG_STAGES];
    struct MirrorTexelWrite { const CgShaderResource *resource; int stage; };
    std::vector<MirrorTexelWrite> mirror_texels;
    uint32_t binding_base[CG_STAGES] = {};   // where the stage's bindings start in set 0
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkBuffer c1 = VK_NULL_HANDLE;   // the stages' compiler constants, one after the other
    Alloc c1a;
    uint64_t c1_off[CG_STAGES];
    uint32_t push_bytes = 0;
    VkShaderStageFlags push_stages = 0;
    const StageBin *bin[CG_STAGES] = {};   // the translation in each slot
    int state_of[CG_STAGES];               // whose bound state a slot reads (the emulation's slots: the geometry stage's)
    // A program with a geometry stage: per input topology t (CG_SHADER_POINTS...) the set drawn, topo[t] (the program's
    // stages with that geometry stage). With the geometry emulation (Program::emulated) this set is the storing vertex
    // stage, topo[t] the draw stage with the pixel stage, and emu_cs[t] the compute program (its cs_pipe)
    VkProg *topo[5] = {}, *emu_cs[5] = {};
    VkPipeline cs_pipe = VK_NULL_HANDLE;
    // Constant banks a stage reads inline (CG_REC_CONST): bit b of a stage's word, so its descriptors are pushed again
    // when the bytes change (they go through the staging ring)
    uint32_t inline_banks[CG_STAGES] = {};
    // The stand-in's set (Program::vs_pull; gfx/core/README.md, "Stand-in pipelines"): the pulling vertex stage with
    // the pixel stage, or with the emulation the pulling storing vertex stage alone. NULL: no stand-in
    VkProg *pull = nullptr;
    // The mesh set (a program with a mesh stage, the device with VK_EXT_mesh_shader): its task stage (if any), mesh
    // stage and pixel stage, which CG_REC_DRAW_MESH draws; this set is the vertex stage's (none when it has no vertex
    // stage). NULL: none
    VkProg *mesh = nullptr;
    // The pixel stage translated for colour targets of other classes than float (vk_fs_typed), by the classes'
    // key; a null module: that translation failed (not tried again). Under Vk::typed_lock
    std::vector<std::pair<uint64_t, VkShaderModule>> fs_typed;
};

struct Frame {   // one batch in flight: what lives until its fence (its command buffers are Vk::cmds')
    uint64_t fence = 0;          // the timeline value it signals
    VkBuffer watch_mirror = VK_NULL_HANDLE;
    Alloc watch_mirror_alloc;
    VkBuffer mirror_uniform_readback = VK_NULL_HANDLE;
    Alloc mirror_uniform_alloc;
    struct UniformSeed { uint64_t addr, revision; };
    std::vector<UniformSeed> mirror_uniform_pending;
    struct RetiredBuf { VkBuffer buf; Alloc a; };
    std::vector<RetiredBuf> retired;   // grown scratch buffers freed once this frame's fence completes
    std::vector<VkDescriptorPool> desc_pools;   // per-frame pools for programs whose set 0 exceeds maxPushDescriptors
    uint32_t desc_pool_cur = 0;
    struct IndirectBuffer { VkBuffer buf; Alloc allocation; VkDeviceSize size, used; };
    std::vector<IndirectBuffer> indirect;
};

struct IndirectDraws {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceSize offset = 0;
    uint32_t draws = 0, stride = 0;
    bool counted = false;   // the count word precedes the first record
};

// A command buffer of a batch's (a part: a batch is split into parts at vk_mem_split) with its own pool and its two
// timestamps. Every part's submit signals Vk::seq_tl with its seq; it is free again (and its staging bytes) once that
// value passed. At most Vk::CMD_MAX exist: a new part waits for the oldest only when all are in use.
struct WatchWork {
    const Program *program;
    uint32_t op;
    uint32_t args[8] = {};
    uint64_t address = 0, index = 0, count = 0;
    uint64_t index_limit = 0;
};

enum class WatchWriteKind : uint8_t { Initial, Dirty, Explicit, Update, Copy, Fill, ImageCopy, Shader, Readback, Count };
struct WatchWrite {
    uint64_t order = 0, batch = 0, part = 0, offset = 0, size = 0, source = 0;
    uint32_t pass = UINT32_MAX, dispatch = 0, program = 0, binding = 0;
    WatchWriteKind kind{};
    VkBuffer buffer = VK_NULL_HANDLE;
};

struct WatchHistory {
    struct Upload { uint64_t order; uint32_t words[5]; };
    std::vector<WatchWrite> writes;
    std::unordered_map<uint64_t, Upload> uploads;
    size_t next = 0;
};

struct WatchSpan {
    struct Target { int slot; uint64_t address; uint32_t format, level, layer, load; };
    struct Indirect {
        uint64_t address, pool, size, pool_id, buffer_offset, order;
        VkBuffer buffer;
        uint32_t bytes, offset, kind, table;
        bool guest_valid, frozen_valid;
        const uint32_t *mirror = nullptr;
        WatchHistory::Upload upload{};
        uint32_t guest[5] = {}, frozen[5] = {};
        std::vector<WatchWrite> writes;
    };
    uint32_t pass, width = 0, height = 0;
    std::vector<Target> targets;
    std::vector<WatchWork> work;
    std::vector<Indirect> indirect;
    uint64_t seen_start = 0;
    bool reported = false;
    bool checked_indirect = false;
};

struct Cmd {
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    VkQueryPool qp = VK_NULL_HANDLE;   // two timestamps: the part's GPU time
    uint64_t seq = 0;                  // the value its submit signals on seq_tl (0: not submitted since begun)
    uint64_t fence = 0;                // the batch it belongs to
    uint64_t staging_start = 0, staging_end = 0;   // the staging ring's bytes it reads: [start, end) of the head count
    uint8_t timed = 0;                 // qp holds its timestamps, not read yet
    VkCommandBuffer layout_repair = VK_NULL_HANDLE;
    std::vector<VkImageMemoryBarrier2> initial_layouts;   // transitions needed even if the part is dropped
    uint8_t last = 0;                  // the batch's last part (it signals the batch's fence)
    // The pass profiler's (CG_VK_PASS_PROF): pairs of timestamps round each pass and dispatch, pq_label[i] the pair i's
    VkQueryPool pq = VK_NULL_HANDLE;
    std::vector<uint32_t> pq_label;
    VkQueryPool watch_queries = VK_NULL_HANDLE;
    VkBuffer watch_args = VK_NULL_HANDLE;
    Alloc watch_alloc;
    uint32_t watch_bytes = 0;
    uint64_t watch_submitted = 0;
    bool watch_open = false, watch_pending_logged = false;
    std::vector<WatchSpan> watch;
    uint8_t pq_half = 0;               // the last pair has its start only
};

struct ShaderAccessRecord {
    uint32_t count, stage_width, program, pass;
    uint64_t address, reserved;
};
static_assert(sizeof(ShaderAccessRecord) == 32);

struct PartTrace {
    struct Work { uint32_t pass; const Program *program; };
    std::vector<Work> work;
    uint64_t seq = 0, batch = 0, start = 0, end = 0, copy_bytes = 0;
    uint32_t copies = 0, regions = 0, readbacks = 0, textures = 0, compute = 0, passes = 0, pool = 0;
    uint32_t staging_refused = 0, descriptor_flushes = 0;
    bool flushed = false;
};

struct Vk {
    const CgCoreConfig *cfg;
    CgCoreHost host;
    void *lib = nullptr;
    VkInstance inst = VK_NULL_HANDLE;
    int inst_kept = 0;   // inst is the process's kept instance (vk_dev.cpp): never destroyed by this core
    VkPhysicalDevice pd = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue q = VK_NULL_HANDLE;
    bool staging_fast = true, mirror_batch = true, pending_transfers = false;
    PFN_vkCmdSetCheckpointNV checkpoint = nullptr;
    PFN_vkGetQueueCheckpointDataNV checkpoint_data = nullptr;
    PFN_vkGetDeviceFaultInfoEXT fault_info = nullptr;
    int fault_reported = 0;
    bool trace_loss = false, trace_draws = false;
    PFN_vkCmdCopyQueryPoolResults copy_watch_queries = nullptr;
    PFN_vkCmdDrawIndexedIndirectCount draw_indexed_indirect_count = nullptr;
    PFN_vkCmdDrawIndirectCount draw_indirect_count = nullptr;
    bool multi_draw_indirect = false, has_draw_indirect_count = false, full_indirect_count = false;
    VkDescriptorSetLayout indirect_set = VK_NULL_HANDLE;
    VkPipelineLayout indirect_layout = VK_NULL_HANDLE;
    VkPipeline indirect_pipeline = VK_NULL_HANDLE;
    bool indirect_init = false;
    PlatThread *watch_thread = nullptr;
    PlatMutex watch_lock{};
    PlatMutex watch_history_lock{};
    uint64_t watch_order = 0, watch_pool_id = 0;
    bool watch_bad_indirect = false, watch_pointer_indirect = false;
    std::unordered_map<uint64_t, WatchHistory> watch_history;
    std::map<uint64_t, uint64_t> watch_pool_ranges;
    std::vector<uint64_t> watch_index_args;
    std::unordered_map<uint64_t, std::pair<VkBuffer, uint32_t>> watch_mirror_inputs;
    std::atomic<bool> watch_stop{false};
    std::vector<Cmd *> watch_pending;
    uint32_t timestamp_bits = 0;
    PartTrace recording, recent[64];
    unsigned slow_parts = 0, slow_passes = 0;
    uint32_t qfam = 0;
    VkQueue vq = VK_NULL_HANDLE;   // video decode (io/media), UINT32_MAX family: none
    uint32_t vfam = UINT32_MAX;
    VkPhysicalDeviceProperties props;
    VkPhysicalDeviceTexelBufferAlignmentProperties texel_alignment{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TEXEL_BUFFER_ALIGNMENT_PROPERTIES};
    VkPhysicalDeviceMemoryProperties mp;
    char name[256];
    int has_uint8_index = 0, has_geometry = 0, has_anisotropy = 0;
    int has_multi_viewport = 0;          // viewport counts above 1 (multiViewport)
    // Mesh draws (CG_REC_DRAW_MESH): VK_EXT_mesh_shader's mesh stage (has_mesh) and task stage (has_task), not taken with
    // CgCoreConfig.no_mesh_shaders; the workgroup limits of a direct draw (x with a task stage, x without, the totals)
    int has_mesh = 0, has_task = 0;
    int has_load_none = 0;   // VK_KHR/EXT_load_store_op_none: LOAD_OP_NONE
    uint32_t mesh_max_task_x = 0, mesh_max_task_total = 0, mesh_max_mesh_x = 0, mesh_max_mesh_total = 0;
    int emulate_gs = 0;                  // geometry stages through the emulation (CgCoreConfig.geometry_emulation)
    // The pipeline path (pipeline.h, vk_pipe.cpp): no shader objects, or CgCoreConfig.pipelines. statics: the PS_* the
    // device cannot set dynamically (they are in the key)
    int pipe_mode = 0, has_portability = 0;
    int nan_guard_blend = 0;   // the NaN guard on the blended float targets only (vk_fs_typed): Metal, pipelines
    uint32_t statics = 0;
    Pipelines *pipes = nullptr;
    PipeFront *pipe_front = nullptr, *standin_front = nullptr;   // the drawing thread's (vk_exec.cpp pipe_get)
    // Stand-ins (gfx/core/README.md, "Stand-in pipelines"): the pipeline path with the vertex layout in the key, and
    // shaderDrawParameters (and vertexPipelineStoresAndAtomics: vk_dev.cpp); their own Pipelines and build thread
    int standins = 0, has_draw_params = 0;
    int has_divisor = 0;   // instance-rate divisors above 1 (vertexAttributeInstanceRateDivisor)
    Pipelines *standin_pipes = nullptr;
    uint32_t max_push_descriptors = 32;
    bool push_set0_delta = true;
    int force_desc_set = 0;   // CG_VK_NO_PUSH_DESC=1: use per-frame VkDescriptorSets for set 0 even below maxPushDescriptors
    Programs *progs_ref = nullptr;      // the core's programs (the pipeline builds look their modules up)
    // Shader objects' binaries (vk_prog.cpp): <cache_dir>/shaders-<shaderBinaryUUID>-<version>/, the driver's own
    // compiled code, made again from it on the next start (or on the device a prebuild was for); "" none
    std::string sobin_dir;
    std::atomic<uint64_t> sobin_load_ns{0}, sobin_load_max_ns{0}, sobin_load_sets{0};
    uint64_t sobin_hits = 0, sobin_compiled = 0, sobin_written = 0, sobin_refused = 0;   // (the build threads: atomics)
    VkPipelineCache pcache = VK_NULL_HANDLE;
    bool residency = false;
    std::string pipeline_store, pipeline_binary_key;
    bool pipeline_binary = false, residency_report = false;
    std::list<std::string> pipeline_usage;   // oldest observation first
    std::unordered_map<std::string_view, std::list<std::string>::iterator> pipeline_history;
    std::unordered_set<uint64_t> pipeline_usage_seen;
    size_t pipeline_usage_bytes = 0;
    bool pipeline_usage_dirty = false;
    uint64_t pipeline_usage_saved_at = 0;
    unsigned cold_report_samples = 0;
    char device_id[96] = "";
    VkSemaphore timeline = VK_NULL_HANDLE;
    uint64_t submitted = 0;
    // CG_VK_WAIT_STATS=1: time in vk_wait / vk_wait_seq's Vulkan calls, by the caller's wait_why, every 60 presents.
    enum { WAIT_OTHER, WAIT_POOL, WAIT_RING, WAIT_THROTTLE, WAIT_CMD, WAIT_STAGING, WAIT_READBACK, WAIT_KINDS };
    int wait_stats = 0, wait_why = WAIT_OTHER;
    uint64_t prof_present_batch = 0;
    int heavy_passes = 0;   // the throttle holds back a batch of many passes too (Metal-backed drivers), not only a long one
    uint64_t wait_n[WAIT_KINDS] = {}, wait_ns[WAIT_KINDS] = {}, wait_presents = 0;
    // The parts (Cmd): seq_tl counts their submits (seq_submitted the last), cmds the command buffers (at most CMD_MAX,
    // cur_cmd the one being recorded, -1 none); cmd_waits: a part had to wait for the oldest (all in use), cmd_peak:
    // the most parts in flight seen. gpu_acc: the GPU time of the parts read so far of batch gpu_acc_fence
    static const int CMD_MAX = 24;   // (above NBATCH: a batch of several parts still finds one free)
    VkSemaphore seq_tl = VK_NULL_HANDLE;
    uint64_t seq_submitted = 0;
    std::vector<Cmd> cmds;
    int cur_cmd = -1;
    int has_timestamps = 0;
    uint64_t cmd_waits = 0, cmd_peak = 0;
    uint64_t gpu_acc = 0, gpu_acc_fence = 0;
    uint64_t prof_part_seq = 0, prof_part_end = 0;
    uint64_t last_batch_ns = 0;   // GPU duration of the most recent timed batch (adaptive in-flight throttle)
    // The pass profiler (diagnosis, CG_VK_PASS_PROF=<seconds between reports>, 0 off): each pass and dispatch is timed
    // on the GPU and counted under its place in the frame (prof_ord: the work's ordinal since the last present), the
    // totals logged per frame, most costly first. prof_open: the label of the interval open (-1 none), opened again
    // in the next part when a part is submitted with it open
    struct ProfAcc { uint64_t ns = 0, n = 0, bad = 0; std::string desc; };
    int prof = 0;
    uint32_t prof_ord = 0;
    uint32_t pass_causes_every = 0, upscale_paths_seen = 0;
    uint64_t prof_presents = 0, prof_seen = 0, prof_frames = 0, prof_t0 = 0, prof_gpu = 0;
    int64_t prof_open = -1;
    std::unordered_map<uint32_t, ProfAcc> prof_acc;
    SubmitRecorder *submit_recorder = nullptr;
    bool async_parts = false, async_encode = false;
    EncodeJob *encode_job = nullptr;
    const GuestSnapshot *encode_bytes = nullptr, *encode_words = nullptr;
    GuestSnapshot *encode_readbacks = nullptr;   // under ReadbackOwner
    SubmitTrace *submit_trace = nullptr;
    PlatMutex submit_fail_lock = PLAT_MUTEX_INIT;
    std::unordered_map<uint64_t, uint64_t> failed_batches;   // ticket -> first dropped part
    std::atomic<bool> has_failed_batches{false}, submit_oom{false};
    std::atomic<uint64_t> completed{0};
    std::atomic<VkResult> submit_error{VK_SUCCESS};
    std::atomic<bool> device_lost{false};
    PlatMutex qlock;             // the queue: submits, presents, device idle waits and the build thread's c1 uploads
    // A GPU write into a CPU-visible pool's copy (MIRROR) on its way to the guest pages (vk_mem.cpp, "readbacks"): the
    // bytes (map: the staging ring's, or fill's value), and snap, the guest's bytes when the batch was recorded: a guest
    // byte that differs from it when the readback lands was stored by the CPU since, and is kept (newer CPU writes win)
    struct Readback {
        uint64_t dst, size, fence;
        uint64_t seq;   // the part (seq_tl value) whose submit carries it (UINT64_MAX: the fence only)
        void *map;
        uint32_t fill;
        int is_fill;
        std::vector<uint8_t> snap;
        std::vector<uint8_t> deferred;   // completed GPU bytes detached from the staging ring
        uint64_t watch_pool_id = 0, watch_offset = 0;
        VkBuffer watch_buffer = VK_NULL_HANDLE;
        std::vector<CgRange> pending;    // after a partial merge, only these guest bytes remain
    };
    struct ReadbackIndex {
        struct Range { uint64_t dst, end, fence; };
        std::vector<Range> ranges;
        uint64_t max_size = 0, first_fence = 0, first_seq = 0;
    };
    bool fast_readback = true;
    PlatMutex rblock;
    PlatCond rb_changed;
    bool rb_owned = false;
    std::shared_ptr<const ReadbackIndex> rb_index;
    std::atomic<uint64_t> rb_invalidate_mask{0};   // coarse overlapping-address precheck without taking ownership
    std::vector<Readback> readbacks;   // ordered by batch and part, under ReadbackOwner
    std::vector<CgRange> rb_ready_scratch, rb_waiting_scratch;   // under ReadbackOwner
    std::vector<std::vector<uint8_t>> snap_free;   // snapshots' buffers for reuse (under rblock)
    volatile int32_t has_readbacks = 0;
    uint64_t readbacks_dropped = 0, readback_bytes_kept = 0;   // never queued (no buffer, no staging); CPU bytes kept
    // NFRAMES: the presents in flight (their semaphores and command buffers). The batches in flight (frames: each one's
    // descriptor pools and retired buffers, waited for when the ring comes round) are NBATCH: an Unreal frame sends
    // ~13 batches, and a ring of 3 made the CPU wait for the batch 3 back, before the GPU ran this frame's work
    static const int NFRAMES = 3, NBATCH = 16;
    Frame frames[NBATCH];
    int cur = 0;
    int cur_frame = -1;            // frame slot currently being encoded (-1 outside vk_execute)
    uint64_t flush_gen = 0;        // incremented by flush_midbatch so vk_execute re-binds dynamic/pipeline state
    // memory
    std::vector<PoolBuf> pools;   // by address
    struct RetiredPool {
        PoolBuf pool;
        uint64_t fence;
        bool mapped;
        std::vector<VkBufferView> views;
        std::vector<Img *> images;
    };
    std::vector<RetiredPool> retired_pools;
    PoolRetireStats pool_retire_stats{};
    bool defer_pool_retire = true;
    // spare pools (vk_mem.cpp): under spare_lock, as the guest's mapping changes reach them from any thread;
    // spare_n read without it. Counted: kept, taken again, dropped
    PlatMutex spare_lock;
    PlatMutex typed_lock;        // every VkProg::fs_typed (pipeline builds run on the build thread and, sync, the drawing one)
    std::vector<SparePool> spares;
    uint64_t spare_bytes = 0, spare_kept = 0, spare_hits = 0, spare_dropped = 0;
    int spare_n = 0, no_spares = 0, spare_ready = 0;   // (spare_ready: spare_lock made)
    int lazy_pools = 1;           // CG_VK_LAZY_POOLS=0 disables lazy PoolBuf materialization (copies only)
    // The memory mode in effect (vk_dev.cpp mem_mode_pick): CG_MEM_MIRROR or CG_MEM_IMPORT. IMPORT: host-pointer
    // imports (has_host_import, their pointer and size alignment) and placed maps (has_placed, theirs)
    int mem_mode = CG_MEM_MIRROR;
    int has_host_import = 0, has_placed = 0;
    uint64_t import_align = 0, placed_align = 0;
    PFN_vkGetMemoryHostPointerPropertiesEXT host_props = nullptr;
    PFN_vkMapMemory2KHR map2 = nullptr;
    PFN_vkUnmapMemory2KHR unmap2 = nullptr;
    uint64_t pools_backed = 0;    // pools that have a live VkBuffer allocation
    VkBuffer staging = VK_NULL_HANDLE;
    Alloc staging_a;
    uint64_t staging_size = 0, staging_head = 0;   // a ring: head counts up, offset = head % size
    uint64_t mirror_upload_ranges = 0, mirror_untracked = 0;
    MirrorReport mirror_published[MW_COUNT];
    std::set<std::pair<MirrorWriteKind, uint32_t>> mirror_reported;
    std::map<std::pair<MirrorWriteKind, uint32_t>, MirrorReport> mirror_recent;
    struct MirrorUniformWord {
        uint64_t requested, revision;
        uint32_t value = 0;
        bool known = false, pending = false;
    };
    std::atomic<bool> mirror_has_uniform_texel{false};
    std::map<uint64_t, MirrorUniformWord> mirror_uniform_words;
    std::vector<uint64_t> mirror_uniform_candidates;
    uint64_t mirror_uniform_revision = 0;
    uint64_t mirror_texel_dynamic_uses = 0, mirror_texel_uniform_hits = 0, mirror_texel_uniform_misses = 0;
    uint64_t mirror_pool_epoch = 1, mirror_global_epoch = 0, mirror_texel_epoch = 1, mirror_texel_marked = 0;
    uint64_t staging_base = 0, staging_limit = 0;   // current lap and proven free contiguous end (absolute)
    uint64_t batch_start = 0;                      // the head when the batch being encoded began (or last flushed)
    VkCommandBuffer cur_cb = VK_NULL_HANDLE;       // the batch being encoded (cmds[cur_cmd].cb)
    int cur_in_pass = 0;                           // inside dynamic rendering: no mid-batch flush possible
    std::vector<uint64_t> pages;   // written pages from the host's query
    unsigned fail_mirror_staging = 0;   // tests: reject this many MIRROR staging reservations
    std::vector<uint8_t> mirror_tags;   // provenance paired with this pool's dirty-page query
    std::vector<uint8_t> mirror_publish_bytes;   // aligned update chunks captured before a first GPU write
    VkBuffer mirror_publish_scratch = VK_NULL_HANDLE;   // byte copies around a native writer's unaligned edges
    Alloc mirror_publish_alloc;
    std::set<uint64_t> span_pending;   // reset by a span and not yet delivered to a pool
    std::vector<uint64_t> span_pages;   // a span's written pages (vk_mem_upload: one query for neighbouring pools)
    std::vector<CgRange> host_written;   // cg_core_written since the last batch
    std::vector<CgRange> host_texels;    // mark images whose exact writes are tracked separately
    // ASTC on a device without it (vk_img.cpp): gfx/post's transcoder decodes the blocks to RGBA8 in astc_out
    void *transcoder = nullptr;   // AstcTranscoder (vk_astc.h)
    int transcoder_failed = 0;
    VkBuffer astc_out = VK_NULL_HANDLE;
    Alloc astc_out_a;
    uint64_t astc_out_size = 0;
    VkBuffer astc_bc = VK_NULL_HANDLE;   // the BC blocks before their copy into the image
    Alloc astc_bc_a;
    uint64_t astc_bc_size = 0;
    int astc_policy = -1;                // Grapnel's policy (vk_img.cpp): 1 every large texture as BC (a small VRAM budget)
    int bc_ok = -1;                      // the device samples BC3 and BC7
    int no_d24 = 0;                      // no 24-bit depth attachments (Apple GPUs): D32 float in their place
    uint64_t astc_bytes[2] = {};         // image memory of transcoded ASTC: as RGBA8, as BC
    uint64_t astc_images[2] = {};
    std::string astc_cache;              // <cache_dir>/astc, empty: no disk cache
    struct AstcWrite { VkBuffer buf; Alloc a; uint64_t bytes, fence, seq; std::string path; };
    std::vector<AstcWrite> astc_writes;  // transcoded levels on their way back to the CPU, then to the cache
    VkBuffer zero = VK_NULL_HANDLE;   // 64 KiB of zeros: unbound uniform banks, c0
    Alloc zero_a;
    // images
    std::unordered_map<uint64_t, Img *> imgs;
    // imgs by guest address, for the write tracking's lookups (vk_img_mark_written): rebuilt when imgs_gen moves
    // (an image added or removed). img_span_max: the largest image, how far before an address a start may lie
    struct ImgSpan { uint64_t addr; Img *im; };
    std::vector<ImgSpan> img_spans;
    uint64_t imgs_gen = 1, img_spans_gen = 0, img_span_max = 0;
    std::unordered_map<uint64_t, VkSampler> samplers;
    // the window
    VkSurfaceKHR surface = VK_NULL_HANDLE;
    VkSwapchainKHR swapchain = VK_NULL_HANDLE;
    VkFormat sc_format = VK_FORMAT_UNDEFINED;
    VkExtent2D sc_extent = {0, 0};
    std::vector<VkImage> sc_images;
    VkSemaphore sc_acquire[NFRAMES] = {}, sc_release[8] = {};
    VkCommandPool present_pools[NFRAMES] = {};
    VkCommandBuffer present_cbs[NFRAMES] = {};
    PFN_vkWaitForPresentKHR wait_present = nullptr;
    PFN_vkGetRefreshCycleDurationGOOGLE refresh_cycle = nullptr;
    PFN_vkGetPastPresentationTimingGOOGLE past_timing = nullptr;
    uint32_t sc_generation = 0;
    uint64_t present_id = 0, previous_id = 0, last_id = 0, observed_id = 0;
    uint64_t refresh_ns = 0, displayed_id = 0, displayed_ns = 0;
    struct PresentSample { uint64_t id, frame, queued_ns; };
    PresentSample present_samples[32] = {};
    int present_slot = 0;
    uint32_t sc_index = 0;   // the swapchain image vk_present_acquire took (sc_acquired 1) for the next present
    int sc_acquired = 0;
    int present_pending = 0;   // a successful submit owns present_fence (under the same lock as sc_acquired)
    VkFence present_fence = VK_NULL_HANDLE;
    VkImage present_src = VK_NULL_HANDLE;   // protected by present_fence, independent of the batch timeline
    int window = 0;
    // the last present, for reading back
    CgImage last_present;
    int has_present = 0;
    // counts of the batch being encoded
    Batch *batch = nullptr;
    Backend *owner = nullptr;
    void *exec_state = nullptr;   // the bound state carried over batches (vk_exec.cpp)
    void *queries = nullptr;      // the samples-passed counter (vk_query.cpp); NULL until the first counter record
    int has_precise_occlusion = 0;
    int dlss = 0;                 // CG_REC_UPSCALE runs DLSS (vk_dlss.cpp)
    Img *dummy = nullptr;         // 1x1 for unbound texture slots
    // The descriptor pools (vk_pool.cpp; gfx/core/README.md "Descriptor pools"): set CG_SHADER_POOL_SET of every
    // pipeline layout, one runtime array a binding (cradlegfx/shader.h CG_SHADER_POOL_*), update after bind, every
    // element written (stand-ins where nothing is registered); pool_n texture elements an array
    VkDescriptorSetLayout pool_layout = VK_NULL_HANDLE;
    VkDescriptorPool pool_pool = VK_NULL_HANDLE;
    VkDescriptorSet pool_set = VK_NULL_HANDLE;   // the set the next batch binds: pool_sets[pool_cur]
    // A ring of copies of the set (CG_VK_POOL_SETS, default 4): a change to an element that a batch in flight may read
    // goes to the next copy whose batches are done (it catches up on the writes it missed first, from pool_log) instead
    // of waiting for the GPU; other writes go to the current copy alone. fence: the last batch that bound the copy;
    // applied: the writes of pool_log (absolute index, pool_log_base the first kept) it has
    // Binding fixes descriptor type and layout. The serial also distinguishes handles recycled by the driver.
    struct PoolValue {
        uint64_t handle = 0, serial = 0;
        bool operator==(const PoolValue &rhs) const { return handle == rhs.handle && serial == rhs.serial; }
    };
    static constexpr unsigned POOL_VALUE_PAGE = 64;
    struct PoolSet {
        VkDescriptorSet set = VK_NULL_HANDLE;
        uint64_t applied = 0, fence = 0;
        // An untouched page, or a zero entry in a page, holds that binding's initial stand-in.
        std::vector<std::unique_ptr<PoolValue[]>> values[CG_SHADER_POOL_BINDINGS];
    };
    struct PoolLogW {
        uint32_t binding, element;
        VkDescriptorType type;
        VkImageView view;
        VkSampler sampler;
        VkBufferView texel;
        uint64_t serial;
        uint64_t key() const { return (uint64_t)binding << 32 | element; }
        bool is_texel() const {
            return type == VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER || type == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER;
        }
        PoolValue value() const {
            return {texel ? (uint64_t)texel : view ? (uint64_t)view : (uint64_t)sampler, serial};
        }
    };
    PoolValue pool_defaults[CG_SHADER_POOL_BINDINGS];
    uint64_t pool_view_serial = 0;
    std::vector<PoolSet> pool_sets;
    uint32_t pool_cur = 0;
    std::vector<PoolLogW> pool_log;
    bool pool_reset_pending = false;
    uint64_t pool_log_base = 0, pool_switches = 0;
    // Purges may append and replay outside a profiled submission. Carry those counts into the next pool sync.
    struct PoolReplayProfile {
        uint64_t appended, replayed[POOL_SET_LIMIT], unique, same, default_skips, elements, writes, rotations, ns;
    } pool_replay_profile = {};
    uint32_t pool_n = 0, pool_guest_limit = 0;
    bool shader_bounds = false;
    int pool_filled = 0;                         // the stand-ins written (the first batch)
    Img *pool_dummy[CG_SHADER_POOL_VIEWS] = {};  // a stand-in image per sampled view type
    VkBuffer pool_dummy_buf = VK_NULL_HANDLE;    // the texel buffers' stand-in
    Alloc pool_dummy_a;
    Alloc pool_tag_alloc{};
    VkBuffer pool_tag_buf = VK_NULL_HANDLE;
    VkBufferView pool_tags[CG_SHADER_TEXEL_CLASS_VIEWS]{};
    VkBufferView pool_dummy_texel = VK_NULL_HANDLE, pool_dummy_storage_texel = VK_NULL_HANDLE;
    struct TexelViewKey {
        uint64_t addr, size;
        uint32_t format;
        bool storage;
        bool operator==(const TexelViewKey &) const = default;
    };
    struct TexelViewHash {
        size_t operator()(const TexelViewKey &key) const {
            uint64_t h = key.addr ^ (key.size * 0x9e3779b97f4a7c15ull);
            h ^= (uint64_t)key.format * 0xbf58476d1ce4e5b9ull;
            if (key.storage) h ^= 0x94d049bb133111ebull;
            return (size_t)(h ^ (h >> 32));
        }
    };
    std::vector<Img *> pool_img;                 // the image of each texture id written (prepared every batch)
    std::vector<uint64_t> pool_texel_addr;       // guest address of buffer texture id written (0 if none)
    std::vector<uint64_t> pool_texel_size;       // byte size of buffer texture id written
    std::vector<uint64_t> pool_texel_write_size; // actual storage view range, zero when bound to the dummy
    // buffer texture ids written and the range their addresses span (vk_pool_purge_range skips a pool outside it)
    uint64_t pool_texel_count = 0, pool_texel_lo = UINT64_MAX, pool_texel_hi = 0;
    std::vector<uint8_t> pool_used_tex;          // 1 when texture id holds a live descriptor
    uint8_t pool_used_samp[4096] = {};           // 1 when sampler id holds a live descriptor
    // What each element holds, so that an entry registered again unchanged is not written again: texture id's entry
    // (pool_entry_key; 0 the stand-ins), sampler id's VkSampler (NULL the stand-in)
    std::vector<uint8_t> texel_classes;   // class + 1 of a live sampled buffer view
    std::vector<uint64_t> pool_tex_key;
    VkSampler pool_samp_cur[4096] = {};
    int pool_sync_all = 0;   // every change of the table waits for the GPU (KosmicKrisp), not only a live one's
    struct TexelView {
        VkBufferView view = VK_NULL_HANDLE;
        uint64_t serial = 0;   // the lifetime of this view, distinct even if Vulkan recycles the handle
    };
    std::unordered_map<TexelViewKey, TexelView, TexelViewHash> texel_views;
    uint64_t pool_writes = 0, pool_overflow = 0, pool_unsupported = 0;
    // Two-level 4 KiB guest page table (vk_mem.cpp; CgCoreConfig.guest_pages) covering [0, 1 TiB):
    // L1: 262,144 u64 entries (2 MiB, indexed by addr >> 22) -> device address of an 8 KiB L2 table, or 0.
    // L2: 1,024 u64 entries (8 KiB, indexed by (addr >> 12) & 0x3ff) -> device address of the 4 KiB page, or 0.
    // L2 tables are allocated on demand from 1 MiB host-visible BDA slabs; L1's address is pushed at
    // CG_SHADER_PUSH_GUEST_PAGES. has_bda: buffer device addresses (pools made with them)
    static constexpr uint64_t GPAGES_LIMIT = 1ull << 40;
    static constexpr uint32_t GPAGES_L1_ENTRIES = 1u << 18;   // 262,144 entries (2 MiB)
    static constexpr uint32_t GPAGES_L2_ENTRIES = 1u << 10;   // 1,024 entries (8 KiB)
    static constexpr uint64_t GPAGES_L1_BYTES = (uint64_t)GPAGES_L1_ENTRIES * 8;
    static constexpr uint64_t GPAGES_L2_BYTES = (uint64_t)GPAGES_L2_ENTRIES * 8;
    static constexpr uint32_t GPAGES_SLAB_TABLES = 128;       // 1 MiB per slab (covers 512 MiB)
    static constexpr uint64_t GPAGES_SLAB_BYTES = (uint64_t)GPAGES_SLAB_TABLES * GPAGES_L2_BYTES;
    struct GPagesSlab {
        VkBuffer buf = VK_NULL_HANDLE;
        Alloc a;
        uint64_t dev = 0;
        uint32_t used = 0;
    };
    int has_bda = 0;
    VkBuffer gpages = VK_NULL_HANDLE;   // L1 root table (2 MiB)
    Alloc gpages_a;
    uint64_t gpages_addr = 0, gpages_mapped = 0;
    VkBuffer shader_access = VK_NULL_HANDLE;
    Alloc shader_access_alloc;
    uint64_t shader_access_address = 0;
    uint32_t shader_access_seen = 0, shader_access_presents = 0;
    uint64_t shader_access_counts[CG_SHADER_ACCESS_KINDS] = {};
    std::vector<GPagesSlab> gpages_slabs;
    struct GPagesRoot { VkBuffer buf; Alloc a; uint64_t dev, fence; };
    struct GPagesL2 { uint64_t *cpu; uint64_t dev, generation; };
    struct GPagesOldL2 { GPagesL2 page; uint64_t fence; };
    std::vector<GPagesRoot> gpages_old_roots;
    std::vector<GPagesOldL2> gpages_old_l2;
    std::unordered_map<uint32_t, GPagesL2> gpages_l2;
    uint64_t gpages_generation = 0, gpages_old_readers = 0, gpages_done = 0;
    const VirtMap *virt = nullptr;   // the core's virtual pools (vk_mem_virt_map): their pages in the table too
    // Block sub-allocator (vk_dev.cpp) and image memory budget / eviction stats (vk_img.cpp)
    struct MemSpan { uint64_t off, size; };
    struct MemBlock {
        VkDeviceMemory mem = VK_NULL_HANDLE;
        void *map = nullptr;
        uint64_t size = 0, used = 0;
        uint32_t mem_type = 0;
        uint8_t bda = 0, mapped = 0, optimal = 0;
        std::vector<MemSpan> free;   // sorted by off, coalesced on vk_free
    };
    PlatMutex mem_lock;
    int mem_lock_init = 0;
    std::vector<MemBlock> mem_blocks;
    uint64_t mem_allocated = 0, mem_used = 0, mem_allocs = 0, mem_peak_allocs = 0;
    uint64_t img_bytes = 0, img_budget = 0, img_evicted = 0, img_evicted_bytes = 0;
    // Memory freed so far (an image destroyed, a pool removed, a VkDeviceMemory returned): an allocation that failed
    // is tried again only once this moved (PoolBuf::fail_gen, img_failed: image key -> mem_free_gen + 1 at failure)
    uint64_t mem_free_gen = 0, alloc_retries_skipped = 0;
    std::unordered_map<uint64_t, uint64_t> img_failed;
    int fail_pool_upload = 0;   // (tests: CG_VK_FAIL_POOL_UPLOAD=1, a copy's first upload buffer cannot be made)
    uint64_t frame_seq = 0;   // incremented each batch for image LRU tracking
    // Where an image the GPU wrote and the CPU may read back lies (vk_img_write_back's candidates), in 1 MiB granules of
    // the guest's first TiB, set before each batch is submitted and never cleared: a CPU read outside them needs no
    // write-back and no lock (vk_may_write_back)
    static constexpr uint32_t WB_SHIFT = 20;
    static constexpr uint64_t WB_LIMIT = 1ull << 40;
    uint64_t wb_bits[(WB_LIMIT >> WB_SHIFT) / 64] = {};
    uint64_t wb_next[(WB_LIMIT >> WB_SHIFT) / 64] = {};   // (vk_img_write_back_mark builds the next wb_bits here)
    bool incremental_writeback = true;
    std::multimap<uint64_t, Img *> wb_stale_images;
    std::unordered_map<uint64_t, size_t> wb_refs;
    std::set<uint64_t> wb_hints;
    int wb_any = 0;                                       // a bit of wb_bits is set
    std::set<uint64_t> traced_pages;   // (diagnosis: the pages uploaded at the traced batch's start)
    VkDebugUtilsMessengerEXT dbg_messenger = VK_NULL_HANDLE;
};

// vk_dev.cpp
int vk_dev_init(Vk *v, const char **why);
void vk_dev_destroy(Vk *v);
void vk_log(Vk *v, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
// The pipeline path (vk_pipe.cpp)
int vk_pipe_init(Vk *v);
void vk_pipe_free(Vk *v);
void vk_pipeline_store_init(Vk *v);
void vk_pipeline_usage_load(Vk *v);
void vk_pipeline_usage_save(Vk *v);
VkResult vk_create_cached_pipeline(Vk *v, const Program *p, const VkGraphicsPipelineCreateInfo &ci,
                                   const PipeDesc &desc, VkPipeline *out, int *hit);
VkResult vk_create_cached_pipeline(Vk *v, const Program *p, const VkComputePipelineCreateInfo &ci,
                                   unsigned variant, VkPipeline *out);
VkPipeline vk_pipe_for(Vk *v, const PipeDesc &d, int sync);
bool vk_prebuild_draw(void *self, Program *p, const DrawKey &k, int sync, bool cold);   // Backend.prebuild_draw
void vk_pipe_stats(void *self, PipeStats *real, PipeStats *standins);
void vk_img_transcoder_destroy(Vk *v);
void vk_img_astc_poll(Vk *v, int wait);   // the transcoded levels the GPU finished into the disk cache
PFN_vkGetInstanceProcAddr vk_gipa(void);   // the loader's, for the libraries handed this device (gfx/post)
int vk_alloc(Vk *v, VkMemoryRequirements req, VkMemoryPropertyFlags want, VkMemoryPropertyFlags avoid, Alloc *a,
             int bda = 0, int optimal = 0);
void vk_free(Vk *v, Alloc *a);
VkBuffer vk_buffer(Vk *v, uint64_t size, VkBufferUsageFlags usage, VkMemoryPropertyFlags want, Alloc *a);
// The queue and its mutable baselines have one owner. Range readers use published metadata.
struct ReadbackOwner {
    Vk *v;
    explicit ReadbackOwner(Vk *v, bool try_only = false) : v(v) {
        plat_mutex_lock(&v->rblock);
        if (!v->fast_readback) return;
        while (v->rb_owned) {
            if (try_only) {
                plat_mutex_unlock(&v->rblock);
                this->v = nullptr;
                return;
            }
            plat_cond_wait(&v->rb_changed, &v->rblock);
        }
        v->rb_owned = true;
        plat_mutex_unlock(&v->rblock);
    }
    ReadbackOwner(const ReadbackOwner &) = delete;
    ReadbackOwner &operator=(const ReadbackOwner &) = delete;
    ~ReadbackOwner() { release(); }
    explicit operator bool() const { return v; }
    void release() {
        if (!v) return;
        if (v->fast_readback) {
            plat_mutex_lock(&v->rblock);
            v->rb_owned = false;
            plat_cond_broadcast(&v->rb_changed);
        }
        plat_mutex_unlock(&v->rblock);
        v = nullptr;
    }
};

// A command buffer of its own, submitted and waited for (uploads off the batch path: c1 constants, readbacks)
VkCommandBuffer vk_once_begin(Vk *v, VkCommandPool *pool);
VkResult vk_once_end(Vk *v, VkCommandPool pool, VkCommandBuffer cb);
enum Checkpoint { CP_PART = 1, CP_MIRROR, CP_POOL, CP_PREPARE, CP_PASS, CP_COMPUTE, CP_TRANSFER, CP_END, CP_DRAW, CP_INDIRECT, CP_MESH, CP_COMPUTE_INDIRECT };
inline void vk_checkpoint(Vk *v, Checkpoint kind, uint32_t detail = 0) {
    if (!v->checkpoint || !v->batch) return;
    uint64_t marker = (((v->seq_submitted + 1) & 0xfffffff) << 36) | ((uint64_t)kind << 32) | detail;
    v->checkpoint(v->cur_cb, reinterpret_cast<const void *>((uintptr_t)marker));
}
void vk_device_lost(Vk *v, VkResult result);
void vk_log_shader_program(Vk *v, const Program *p);
enum class ReadbackScope { CompletedParts, ThroughBatch };
VkResult vk_wait(Vk *v, uint64_t value, const char *site, uint64_t observed = 0, bool retired_mapping = false,
                 ReadbackScope scope = ReadbackScope::CompletedParts);   // true: the upload's poll found it pending
VkResult vk_wait_seq(Vk *v, uint64_t seq, const char *site, uint64_t batch = 0, uint64_t observed = 0);   // the parts up to seq (seq_tl) done, then their readbacks land
void vk_wait_all(Vk *v, const char *site);                 // every batch and part submitted done
void vk_idle(Vk *v, const char *site);   // vkDeviceWaitIdle under qlock (external sync of every queue), then the readbacks land
void vk_barrier_all(VkCommandBuffer cb);   // every earlier command before every later one, memory included
void vk_present_acquire(Vk *v, CgCorePresentTiming *timing = nullptr);   // the present's waits (fence, swapchain image), outside the submit lock
void vk_present_feedback(Vk *v);
void vk_present(Vk *v, Img *src, const int crop[4], const CgCorePresentRequest *request, CgCorePresentTiming *timing);

// vk_mem.cpp
void vk_mem_pool_add(Vk *v, uint64_t addr, uint64_t size, uint32_t flags, PoolBuf *prepared = nullptr);
// A CPU-visible pool's guest pages placed or imported ahead of its add (any thread; NULL: nothing to do ahead)
PoolBuf *vk_mem_pool_prepare(Vk *v, uint64_t addr, uint64_t size, uint32_t flags);
void vk_mem_pool_remove(Vk *v, uint64_t addr, uint64_t fence);   // fence UINT64_MAX: all work submitted
const PoolBuf *vk_mem_find(Vk *v, uint64_t addr, uint64_t size);
const PoolBuf *vk_mem_handle_pool(Vk *v, uint64_t addr, uint64_t size, SubmitSample &profile);   // metadata lookup only (never allocates VkBuffer)
const PoolBuf *vk_mem_buf(Vk *v, uint64_t addr, uint64_t size);    // buffer lookup (materializes VkBuffer on first use)
// staging bytes for this batch, n bytes aligned 16: the mapped pointer and the offset in v->staging
inline VkResult vk_timeline_poll(VkDevice dev, VkSemaphore sem, uint64_t *value) {
    submit_count(SM_POLLS);
    return vkGetSemaphoreCounterValue(dev, sem, value);
}
uint8_t *vk_staging(Vk *v, uint64_t n, uint64_t *off, SubmitMetric caller);
// Submit what the current command buffer has recorded so far (outside a pass), wait for idle, and restart the same
// command buffer (callers may hold it): the staging ring's way out when this batch alone fills it
int vk_mem_flush_midbatch(Vk *v);
// Submit the part recorded so far (outside a pass) without waiting, and record on in a command buffer of its own
// (Vk::cur_cb changes: only for vk_execute, which takes it again)
int vk_mem_split(Vk *v);
// The pass profiler (Vk::prof): the label of the work about to be recorded (its ordinal in the frame) and its
// description, then the interval's start and end in the command buffer being recorded
uint32_t vk_prof_label(Vk *v);
void vk_prof_desc(Vk *v, uint32_t label, const char *desc);
void vk_prof_begin(Vk *v, uint32_t label);
void vk_prof_end(Vk *v);
// The parts: a command buffer for the next part begun (cur_cmd, cur_cb), and the current one ended and submitted,
// signalling seq_tl and, fence non-zero, the batch's fence (the last part)
void vk_cmd_begin(Vk *v);
VkResult vk_cmd_submit(Vk *v, uint64_t fence, bool inline_part = false);
void vk_watch_start(Vk *v);
void vk_watch_stop(Vk *v);
void vk_watch_idle(Vk *v);
void vk_watch_submit(Vk *v, Cmd &c);
void vk_watch_checkpoint(Vk *v, uint64_t seq, uint32_t pass);
WatchSpan *vk_watch_begin(Vk *v, uint32_t pass, const Pass *p = nullptr);
void vk_watch_mark(Vk *v);
void vk_watch_end(Vk *v);
void vk_watch_indirect(Vk *v, uint64_t address, VkBuffer buf, VkDeviceSize offset, uint32_t bytes);
void vk_watch_mirror(Vk *v, bool after);
void vk_watch_work(Vk *v, const WatchWork &work);
void vk_watch_write(Vk *v, const PoolBuf &pool, WatchWriteKind kind, uint64_t offset, uint64_t size,
                    uint64_t source = 0, uint32_t pass = UINT32_MAX, uint32_t dispatch = 0,
                    uint32_t program = 0, uint32_t binding = 0, uint64_t batch = 0, uint64_t part = 0,
                    const uint8_t *upload = nullptr);
void vk_submit_start(Vk *v);
void vk_submit_stop(Vk *v);
void vk_submit_drain(Vk *v);
void vk_submit_encode(Vk *v, void (*run)(Vk *, void *), void *job);
VkResult vk_submit_part(Vk *v, Cmd &cmd, uint64_t fence, bool inline_part);
void vk_initial_layout(Vk *v, VkCommandBuffer cb, const VkImageMemoryBarrier2 &barrier);
bool vk_submit_failed(Vk *v, uint64_t batch);
bool vk_submit_part_failed(Vk *v, uint64_t batch, uint64_t seq);
uint64_t vk_submit_completed(Vk *v, uint64_t done);
bool vk_submit_terminal(Vk *v);
void vk_submit_reclaim(Vk *v);
// the pages the CPU wrote go up (start of a batch); the images over them are marked dirty
void vk_mem_upload(Vk *v, VkCommandBuffer cb);
struct MirrorPublish {
    VkBuffer buffer;
    uint64_t addr, offset, size, watch_id;
    MirrorSource source{};
    uint64_t source_addr = 0, source_size = 0;
};
void vk_mem_gpu_written(Vk *v, const PoolBuf &p, uint64_t addr, uint64_t size, std::vector<MirrorPublish> &uploads,
                        MirrorSource source = {});
inline bool vk_mem_mirror_mapped_pending(const Vk *v, const VkProg *vp) {
    return vp->mirror_global_writes && v->gpages && v->mirror_global_epoch != v->mirror_pool_epoch;
}
void vk_mem_mirror_queue_mapped(Vk *v, const Program *program, const VkProg *vp, std::vector<MirrorPublish> &ranges);
void vk_mem_mirror_queue_texel(Vk *v, int32_t id, MirrorSource source, std::vector<MirrorPublish> &ranges);
void vk_mem_mirror_watch_uniform(Vk *v, uint64_t addr);
void vk_mem_mirror_seed_uniforms(Vk *v, VkCommandBuffer cb, Frame &frame);
void vk_mem_mirror_reap_uniforms(Vk *v, Frame &frame, bool complete);
const uint8_t *vk_mem_mirror_uniform_word(Vk *v, const PoolBuf &pool, uint64_t addr);
void vk_mem_mirror_report(Vk *v);
void vk_mem_mirror_collect(Vk *v, std::vector<MirrorPublish> &ranges, std::vector<MirrorPublish> &uploads);
void vk_mem_mirror_publish(Vk *v, VkCommandBuffer cb, std::vector<MirrorPublish> &uploads);
// GPU writes into cpu_visible pools copied back to guest RAM once their fence completes
void vk_mem_readback_copy(Vk *v, VkCommandBuffer cb, VkBuffer src, uint64_t src_off, uint64_t dst_addr, uint64_t size,
                          uint64_t fence);
void vk_mem_readback_staged(Vk *v, uint64_t dst_addr, void *map, uint64_t size, uint64_t fence);
void vk_mem_readback_fill(Vk *v, uint64_t dst_addr, uint64_t size, uint32_t val, uint64_t fence);
void vk_mem_readback_drain(Vk *v, uint64_t done, ReadbackScope scope = ReadbackScope::CompletedParts);
bool vk_mem_may_readback(Vk *v, uint64_t addr, uint64_t size);
void vk_mem_readback_invalidate(Vk *v, uint64_t addr, uint64_t size);
void vk_mem_reclaim_pools(Vk *v, uint64_t done, bool edit_pending = true);
// A GPU write into a CPU-visible pool that will not reach the guest pages (no buffer for the pool, no staging bytes):
// counted (CgCoreFrameStats.readbacks_dropped) and logged
void vk_mem_readback_dropped(Vk *v, uint64_t dst, uint64_t size, const char *why);
// IMPORT: the batch's writes made available to the host (the CPU reads the guest pages after the fence)
void vk_mem_host_barrier(Vk *v, VkCommandBuffer cb);
void vk_mem_spares_drop(Vk *v, uint64_t addr, uint64_t size, const char *why);   // any thread: those over the range
void vk_mem_spares_age(Vk *v);   // the ones kept too long
void vk_mem_free(Vk *v);   // every pool (the device is idle): placed maps undone
// The guest page table's entries of virtual pages [vaddr, vaddr + size) as m maps them now: each mapped page the device
// address of the page it maps (its pool's copy made first unless the virtual pool is texture-only), else 0
void vk_mem_virt_map(Vk *v, const VirtMap *m, uint64_t vaddr, uint64_t size);
// An address the GPU found in memory (a storage buffer's in uniform data), in a virtual pool's mapped page: the page it
// maps, *size (0: unknown) cut to the run; otherwise addr
uint64_t vk_mem_virt_resolve(Vk *v, uint64_t addr, uint32_t *size);

// vk_img.cpp
Img *vk_img_get(Vk *v, const CgImage *d, int for_attachment);   // made (and uploaded) on first use; NULL unsupported
VkImageView vk_img_view(Vk *v, Img *im, const CgView *view, int attachment);
uint32_t vk_img_view_layers(const Img *im, const CgView *view, int attachment);
VkSampler vk_sampler(Vk *v, const CgSampler *s);
void vk_img_prepare(Vk *v, VkCommandBuffer cb, Img *im);   // upload when dirty
// the CPU wrote [addr, addr + size): images there are uploaded again before use; of one the GPU wrote, the levels the
// GPU did not write (every level when host)
void vk_img_mark_written(Vk *v, uint64_t addr, uint64_t size, int host);
// The images over [addr, addr + size), through the address index (appended to out)
void vk_img_in_range(Vk *v, uint64_t addr, uint64_t size, std::vector<Img *> &out);
int vk_img_read(Vk *v, const CgImage *d, const CgView *view, const CgRegion *r, uint8_t *dst, uint64_t row, uint64_t img);
void vk_img_destroy_all(Vk *v);
void vk_img_purge_range(Vk *v, uint64_t addr, uint64_t size, std::vector<Img *> *retired);
void vk_img_destroy(Vk *v, Img *im);
uint64_t vk_img_evict(Vk *v, uint64_t target_bytes, int aggressive);   // evict idle mirrored images to reclaim VRAM
// The GPU draws or copies into level of im (-1: any level) in the batch being recorded: vk_img_write_back copies it
// into its storage before the CPU reads there (after that batch)
void vk_img_write_back_add(Vk *v, Img *im);
void vk_img_write_back_forget(Vk *v, Img *im);
void vk_img_write_back_pools_changed(Vk *v, uint64_t lo, uint64_t hi);
inline void vk_img_gpu_wrote(Vk *v, Img *im, int level = -1) {
    im->gpu_written = 1;
    if (!im->wb_stale) vk_img_write_back_add(v, im);
    im->gpu_levels |= level < 0 || level > 31 ? ~0u : 1u << level;
    if (v->batch) im->wb_fence = v->batch->fence;
}
void vk_img_write_back_hint(Vk *v, const CgImage &img);   // before handing a potential writer to the encoder
void vk_img_write_back_mark(Vk *v);                            // the images vk_img_write_back may copy, into wb_bits
int vk_may_write_back(const Vk *v, uint64_t addr, uint64_t size);   // 0: no such image there (any thread, no lock)
void vk_img_write_back(Vk *v, uint64_t addr, uint64_t size);   // GPU-written colour images into their storage
// cg_core_gpu_images and cg_core_restore_image
uint64_t vk_img_gpu_images(Vk *v, CgCoreImageFn fn, void *u, uint64_t *skipped);
int vk_img_restore(Vk *v, const CgImage *d, uint32_t levels, const uint8_t *texels, uint64_t n);
// cg_core_gpu_pools and cg_core_pool_restore
uint64_t vk_mem_gpu_pools(Vk *v, CgCorePoolFn fn, void *u);
int vk_mem_pool_restore(Vk *v, uint64_t pool, uint64_t offset, const uint8_t *bytes, uint64_t n);
// A stage's stores into storage images through the descriptor pools (r->pooled: CG_SHADER_RES_IMAGE written): those
// images marked gpu_written (never evicted, never uploaded again over the GPU's texels by the page tracking).
// handle(u, res, k): the k-th handle of res (array element k) as the CPU sees it, -1 not known there: then every
// registered image with a storage view, as the stage may reach any of them
void vk_img_storage_writes(Vk *v, const CgShaderReflection *r, int64_t (*handle)(void *u, const CgShaderResource &res, uint32_t k),
                           void *u);

// vk_query.cpp: the samples-passed counter (CG_REC_COUNTER) through occlusion queries, one around each counted draw
void vk_query_batch_begin(Vk *v, const Schedule &s, VkCommandBuffer cb);   // the batch's first commands (outside a pass)
void vk_query_op(Vk *v, int op);                                         // a CG_REC_COUNTER, in command order
void vk_query_draw(Vk *v, VkCommandBuffer cb, int end);                  // right before (0) and after (1) a draw
void vk_query_batch_end(Vk *v, uint64_t fence);                          // after the batch's submit
uint32_t vk_query_results(Vk *v, uint64_t fence, uint64_t *out, uint32_t max);   // cg_core_counter_results
void vk_query_free(Vk *v);                                               // (the device idle)

// vk_dlss.cpp: NVIDIA DLSS through Streamline (Windows) for CG_REC_UPSCALE
PFN_vkGetInstanceProcAddr vk_dlss_preinit(Vk *v, PFN_vkGetInstanceProcAddr loader);   // Streamline's entry point, NULL: the loader's
void vk_dlss_device(Vk *v);                          // after the device: v->dlss when DLSS runs on it
int vk_dlss_evaluate(Vk *v, VkCommandBuffer cb, const CgRecUpscale *u);   // outside passes; 1 recorded, 0 not (copy)
int vk_dlss_sizes(Vk *v, int method, uint32_t w, uint32_t h, uint32_t out[6]);   // cg_core_upscale_sizes
const char *vk_dlss_name(Vk *v);                     // cg_core_upscaler

// vk_prog.cpp
int vk_program_build(void *self, Program *p);
// The pipeline path: set's pixel stage as a module for a pass whose colour targets have these formats (NVN numbers,
// 0: none): the set's own when every target is float (or it has no pixel stage), else the stage translated with the
// integer targets' outputs typed (made on first use, kept with the set). NVN writes a pixel stage's register bits to
// an integer target whatever the stage computed; a float output into an integer attachment is undefined in Vulkan
// (KosmicKrisp writes zeros). A translation that fails is logged and draws with the set's own stage
VkShaderModule vk_fs_typed(Vk *v, Program *p, VkProg *set, const uint32_t color_fmt[CG_MAX_COLOR], uint32_t blend_en);
void vk_program_release(void *self, Program *p);

// vk_pool.cpp: the descriptor pools
int vk_pool_init(Vk *v, const char **why);   // the layout and the set (device creation)
// At a batch's start, outside any pass: the stand-ins (first batch), the changed entries of the table written, every
// registered texture's image made and its texels uploaded when its storage changed
void vk_pool_sync(Vk *v, VkCommandBuffer cb, Bindless &bt);
void vk_pool_purge_range(Vk *v, uint64_t addr, uint64_t size, std::vector<VkBufferView> *retired);
void vk_pool_free(Vk *v);
void pool_apply(Vk *v, uint32_t s);

// vk_exec.cpp
bool vk_execute(Vk *v, Batch &b);
void vk_exec_free(Vk *v);
void vk_exec_pass_frame(void *self, uint64_t frame);
IndirectDraws vk_normalize_indirect(Vk *v, VkCommandBuffer cb, uint64_t args, uint32_t draws, uint32_t stride,
                                   uint32_t bytes, uint64_t count);

}   // namespace cg
