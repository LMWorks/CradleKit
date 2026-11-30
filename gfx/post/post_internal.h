// SPDX-License-Identifier: GPL-3.0-or-later
// The post-process library's insides: the dispatch table, the context, a pass, device memory, barriers and the push
// constant blocks of every shader (checked against the SPIR-V by gfx/tests/t_post_consts.cpp).
#pragma once

#include <stddef.h>
#include <stdint.h>

#include "cradlegfx/post.h"
#include "cradlegfx/transcode.h"

// ---- dispatch table: every Vulkan function the library calls, loaded through the caller's vkGetInstanceProcAddr

#define CG_VK_INSTANCE_FNS(X)                    \
    X(vkGetDeviceProcAddr)                       \
    X(vkGetPhysicalDeviceProperties)             \
    X(vkGetPhysicalDeviceMemoryProperties)       \
    X(vkGetPhysicalDeviceFormatProperties)       \
    X(vkGetPhysicalDeviceFeatures)               \
    X(vkEnumerateDeviceExtensionProperties)

#define CG_VK_DEVICE_FNS(X)                      \
    X(vkCreateShaderModule)                      \
    X(vkDestroyShaderModule)                     \
    X(vkCreateComputePipelines)                  \
    X(vkDestroyPipeline)                         \
    X(vkCreatePipelineLayout)                    \
    X(vkDestroyPipelineLayout)                   \
    X(vkCreateDescriptorSetLayout)               \
    X(vkDestroyDescriptorSetLayout)              \
    X(vkCreateSampler)                           \
    X(vkDestroySampler)                          \
    X(vkCreateImage)                             \
    X(vkDestroyImage)                            \
    X(vkCreateImageView)                         \
    X(vkDestroyImageView)                        \
    X(vkCreateBuffer)                            \
    X(vkDestroyBuffer)                           \
    X(vkGetImageMemoryRequirements)              \
    X(vkGetBufferMemoryRequirements)             \
    X(vkAllocateMemory)                          \
    X(vkFreeMemory)                              \
    X(vkBindImageMemory)                         \
    X(vkBindBufferMemory)                        \
    X(vkMapMemory)                               \
    X(vkUnmapMemory)                             \
    X(vkCmdBindPipeline)                         \
    X(vkCmdPushConstants)                        \
    X(vkCmdDispatch)                             \
    X(vkCmdPipelineBarrier)                      \
    X(vkCmdCopyBufferToImage)                    \
    X(vkCmdClearColorImage)

struct CgVk {
#define CG_VK_MEMBER(name) PFN_##name name;
    CG_VK_INSTANCE_FNS(CG_VK_MEMBER)
    CG_VK_DEVICE_FNS(CG_VK_MEMBER)
#undef CG_VK_MEMBER
    PFN_vkCmdPushDescriptorSetKHR vkCmdPushDescriptorSetKHR;   // or 1.4's vkCmdPushDescriptorSet
};

// ---- device memory

struct CgAlloc {
    VkDeviceMemory memory;
    VkDeviceSize offset, size;
    void *mapped;
};

struct CgImg {
    VkImage image;
    VkImageView view;
    VkFormat format;
    uint32_t width, height;
    CgAlloc mem;
};

struct CgBuf {
    VkBuffer buffer;
    VkDeviceSize size;
    CgAlloc mem;
};

// ---- the context

enum CgSampler { CG_SAMPLER_LINEAR, CG_SAMPLER_NEAREST, CG_SAMPLER_LINEAR_BLACK, CG_SAMPLER_NEAREST_BLACK, CG_SAMPLERS };
// Descriptor-set layouts (push descriptors) shared by the passes:
//  IMAGE: 0 sampled, 1 storage image, 2 sampled (HDR's menu)
//  SMAA:  0, 1, 2 sampled, 3 storage image
//  BUFFER: 0, 1, 2 storage buffers (the transcoder)
enum CgLayout { CG_LAYOUT_IMAGE, CG_LAYOUT_SMAA, CG_LAYOUT_BUFFER, CG_LAYOUTS };
enum { CG_PUSH_BYTES = 128 };   // every pipeline layout takes the guaranteed 128 bytes

struct CgPostContext {
    CgPostDeviceDesc desc;
    CgDeviceMemoryCallbacks memory_copy;
    VkAllocationCallbacks host_alloc_copy;
    CgLibraryLoader loader_copy;
    VkDevice device;
    CgVk vk;
    VkPhysicalDeviceProperties props;
    VkPhysicalDeviceMemoryProperties memprops;
    int push_descriptor, write_without_format;
    VkSampler sampler[CG_SAMPLERS];
    VkDescriptorSetLayout dsl[CG_LAYOUTS];
    VkPipelineLayout layout[CG_LAYOUTS];
    char why[256];
};

// ---- helpers (context.cpp)

void cg_log(const CgPostContext *ctx, const char *fmt, ...)
#if defined(__GNUC__)
    __attribute__((format(printf, 2, 3)))
#endif
    ;
int cg_has(const CgPostContext *ctx, uint64_t opt);   // the optimisation is on (not in desc.disable)
VkResult cg_alloc(CgPostContext *ctx, const VkMemoryRequirements *req, VkMemoryPropertyFlags want, CgAlloc *out);
void cg_free(CgPostContext *ctx, CgAlloc *a);
// An image of w x h with its view; usage as given. VK_SUCCESS, or an error with nothing left behind.
VkResult cg_img_create(CgPostContext *ctx, CgImg *img, VkFormat format, uint32_t w, uint32_t h, VkImageUsageFlags usage);
void cg_img_destroy(CgPostContext *ctx, CgImg *img);
VkResult cg_buf_create(CgPostContext *ctx, CgBuf *buf, VkDeviceSize size, VkBufferUsageFlags usage, int host);
void cg_buf_destroy(CgPostContext *ctx, CgBuf *buf);
VkPipeline cg_pipeline(CgPostContext *ctx, CgLayout layout, const uint32_t *code, size_t bytes);

// ---- a pass

enum { CG_MAX_PIPES = 12, CG_MAX_WORK = 4 };

struct CgPass {
    CgPostContext *ctx;
    CgPassDesc desc;
    VkPipeline pipe[CG_MAX_PIPES];
    uint32_t pipes;
    CgImg work[CG_MAX_WORK];      // made by resize
    CgImg fixed[2];               // made by create (SMAA's lookup textures)
    CgBuf staging;                // their bytes
    int uploaded;
    CgExtent max_in, max_out;
    CgPassMemory mem;
    CgPassStats stats;
};

// Barriers of one record, collected and recorded in one vkCmdPipelineBarrier.
struct CgBarriers {
    VkImageMemoryBarrier b[8];
    uint32_t n;
    VkPipelineStageFlags src, dst;
};
void cg_barrier_add(CgBarriers *bs, VkImage image, VkImageLayout from, VkImageLayout to, VkAccessFlags src_access,
                    VkAccessFlags dst_access);
void cg_barrier_flush(CgPass *pass, VkCommandBuffer cmd, CgBarriers *bs);
// A compute write -> compute read barrier on the library's own image (same layout GENERAL).
void cg_barrier_work(CgPass *pass, VkCommandBuffer cmd, VkImage image);

// The resolved rectangle (0 x 0 = the whole image).
CgRect cg_rect(const CgImage *img);
// The layout a sampled input is read in, and the barriers around a record (pass.cpp).
VkImageLayout cg_read_layout(const CgImage *img);
void cg_io_begin(CgPass *pass, VkCommandBuffer cmd, const CgPassIO *io, int use_ui);
void cg_io_end(CgPass *pass, VkCommandBuffer cmd, const CgPassIO *io, int use_ui);
// Binds the pipeline, pushes the descriptors and constants and dispatches gx x gy groups.
struct CgBind {
    uint32_t binding;
    VkDescriptorType type;
    VkSampler sampler;
    VkImageView view;
    VkImageLayout layout;
};
void cg_dispatch(CgPass *pass, VkCommandBuffer cmd, CgLayout layout, VkPipeline pipe, const CgBind *binds, uint32_t n,
                 const void *push, uint32_t push_bytes, uint32_t gx, uint32_t gy);
static inline CgBind cg_sampled(uint32_t binding, VkSampler s, VkImageView v, VkImageLayout l) {
    return CgBind{binding, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, s, v, l};
}
static inline CgBind cg_storage(uint32_t binding, VkImageView v) {
    return CgBind{binding, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_NULL_HANDLE, v, VK_IMAGE_LAYOUT_GENERAL};
}
// The library's own image to GENERAL at the start of a record, its old content dropped (the previous frame's compute
// reads of it are done first).
void cg_barrier_discard(CgPass *pass, VkCommandBuffer cmd, const VkImage *images, uint32_t n);

// ---- per kind (fsr1.cpp, smaa.cpp, crt.cpp, color.cpp, hdr.cpp)

CgResult cg_fsr1_create(CgPass *p);
CgResult cg_fsr1_resize(CgPass *p);
CgResult cg_fsr1_record(CgPass *p, VkCommandBuffer cmd, const CgPassIO *io, const CgFsr1Params *params);
CgResult cg_scale_create(CgPass *p);
CgResult cg_scale_record(CgPass *p, VkCommandBuffer cmd, const CgPassIO *io, const CgScaleParams *params);
CgResult cg_smaa_create(CgPass *p);
CgResult cg_smaa_resize(CgPass *p);
CgResult cg_smaa_record(CgPass *p, VkCommandBuffer cmd, const CgPassIO *io, const CgSmaaParams *params);
CgResult cg_crt_create(CgPass *p);
CgResult cg_crt_resize(CgPass *p);
CgResult cg_crt_record(CgPass *p, VkCommandBuffer cmd, const CgPassIO *io, const CgCrtParams *params);
CgResult cg_color_create(CgPass *p);
CgResult cg_color_record(CgPass *p, VkCommandBuffer cmd, const CgPassIO *io, const CgColorParams *params);
CgResult cg_hdr_create(CgPass *p);
CgResult cg_hdr_record(CgPass *p, VkCommandBuffer cmd, const CgPassIO *io, const CgHdrParams *params);

// ---- push constant blocks, one per shader (t_post_consts.cpp checks each against its SPIR-V)

struct CgPushEasu {
    uint32_t con[16];
    int32_t dst_rect[4];
};
struct CgPushRcas {
    uint32_t con[4];
    int32_t src_rect[4];
    int32_t dst_offset[2], pad[2];
};
struct CgPushScale {
    int32_t crop[4];
    int32_t dst[4];
    int32_t mode;
    float sharp;
    int32_t pad0, pad1;
};
struct CgPushCopy {
    int32_t src_rect[4];
    int32_t dst_offset[2], pad[2];
};
struct CgPushSmaa {
    float metrics[4];
    int32_t dst_offset[2], pad[2];
};
struct CgPushCrtDown {
    int32_t src_rect[4];
    int32_t dst_size[2], pad[2];
};
struct CgPushCrt {
    float source[4], output[4];
    uint32_t style, pad0;
    float uv_scale[2];
    int32_t dst_offset[2], pad1[2];
};
struct CgPushColor {
    int32_t offset[2], size[2];
    float adj[4];
    int32_t dst_offset[2], pad[2];
};
struct CgPushHdr {
    float uv[4];
    int32_t dst[4];
    float white, peak, knee, contrast, exposure, ui_white, tm_gain;
    uint32_t input_kind, lift, tonemap, out_kind, flags;
    int32_t ui_offset[2], pad[2];
};
struct CgPushAstc {
    uint32_t in_base, out_base, width, height, bw, bh, bx, bslice, srgb;
};
struct CgPushBc {
    uint32_t in_base, out_base, width, height, bx, bslice;
};

// The table t_post_consts.cpp walks: each shader's SPIR-V, its block's size and member offsets.
struct CgPushLayout {
    const char *shader;
    const uint32_t *spv;
    size_t spv_bytes;
    uint32_t size;
    uint32_t members;
    uint32_t offsets[24];
};
extern const CgPushLayout cg_push_layouts[];
extern const uint32_t cg_push_layout_count;

// ---- SPIR-V of every shader (spirv.cpp includes the generated headers once)

struct CgSpv {
    const uint32_t *code;
    size_t bytes;
};
enum CgShader {
    CG_SH_FSR_EASU, CG_SH_FSR_RCAS, CG_SH_SCALE, CG_SH_COPY,
    CG_SH_SMAA_EDGES_LOW, CG_SH_SMAA_EDGES_MEDIUM, CG_SH_SMAA_EDGES_HIGH, CG_SH_SMAA_EDGES_ULTRA,
    CG_SH_SMAA_WEIGHTS_LOW, CG_SH_SMAA_WEIGHTS_MEDIUM, CG_SH_SMAA_WEIGHTS_HIGH, CG_SH_SMAA_WEIGHTS_ULTRA,
    CG_SH_SMAA_BLEND, CG_SH_CRT_DOWNSAMPLE, CG_SH_CRT_LOTTES, CG_SH_CRT_HYLLIAN, CG_SH_CRT_ZFAST, CG_SH_COLOR_GRADE,
    CG_SH_HDR_ENCODE, CG_SH_ASTC_DECODE, CG_SH_BC1_ENCODE, CG_SH_BC3_ENCODE, CG_SH_BC7_ENCODE, CG_SHADERS
};
extern const CgSpv cg_spv[CG_SHADERS];
