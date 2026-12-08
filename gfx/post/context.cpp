// SPDX-License-Identifier: GPL-3.0-or-later
// The post-process context: the dispatch table from the caller's vkGetInstanceProcAddr, the device's capabilities,
// the samplers and descriptor-set layouts every pass shares, device memory, and the requirement queries a runtime
// makes before it creates its device.
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "post/post_internal.h"

const char *cg_result_name(CgResult r) {
    switch (r) {
    case CG_OK: return "ok";
    case CG_NOOP: return "noop";
    case CG_ERR_INVALID: return "invalid argument";
    case CG_ERR_UNSUPPORTED: return "unsupported by the device";
    case CG_ERR_VULKAN: return "Vulkan error";
    case CG_ERR_DEVICE_MEMORY: return "out of device memory";
    case CG_ERR_HOST_MEMORY: return "out of host memory";
    case CG_ERR_SIZE: return "larger than the last resize";
    case CG_ERR_NOT_IMPLEMENTED: return "not implemented";
    }
    return "?";
}

void cg_log(const CgPostContext *ctx, const char *fmt, ...) {
    if (!ctx || !ctx->desc.log) return;
    char line[512];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(line, sizeof line, fmt, ap);
    va_end(ap);
    ctx->desc.log(ctx->desc.log_user, line);
}

int cg_has(const CgPostContext *ctx, uint64_t opt) { return !(ctx->desc.disable & opt); }

// ---- device memory

static int memory_type(const CgPostContext *ctx, uint32_t bits, VkMemoryPropertyFlags want) {
    for (uint32_t i = 0; i < ctx->memprops.memoryTypeCount; i++)
        if ((bits & (1u << i)) && (ctx->memprops.memoryTypes[i].propertyFlags & want) == want) return (int)i;
    return -1;
}

VkResult cg_alloc(CgPostContext *ctx, const VkMemoryRequirements *req, VkMemoryPropertyFlags want, CgAlloc *out) {
    *out = CgAlloc{};
    out->size = req->size;
    if (ctx->desc.memory && ctx->desc.memory->alloc)
        return ctx->desc.memory->alloc(ctx->desc.memory->user, req, want, &out->memory, &out->offset, &out->mapped);
    int type = memory_type(ctx, req->memoryTypeBits, want);
    if (type < 0 && (want & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))   // (an integrated GPU may lack a plain device type)
        type = memory_type(ctx, req->memoryTypeBits, want & ~VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (type < 0) return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, NULL, req->size, (uint32_t)type};
    VkResult r = ctx->vk.vkAllocateMemory(ctx->device, &ai, ctx->desc.host_allocator, &out->memory);
    if (r != VK_SUCCESS) return r;
    if (want & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) {
        r = ctx->vk.vkMapMemory(ctx->device, out->memory, 0, VK_WHOLE_SIZE, 0, &out->mapped);
        if (r != VK_SUCCESS) {
            ctx->vk.vkFreeMemory(ctx->device, out->memory, ctx->desc.host_allocator);
            *out = CgAlloc{};
        }
    }
    return r;
}

void cg_free(CgPostContext *ctx, CgAlloc *a) {
    if (!a->memory) return;
    if (ctx->desc.memory && ctx->desc.memory->free) ctx->desc.memory->free(ctx->desc.memory->user, a->memory, a->offset);
    else ctx->vk.vkFreeMemory(ctx->device, a->memory, ctx->desc.host_allocator);   // (unmapped with it)
    *a = CgAlloc{};
}

VkResult cg_img_create(CgPostContext *ctx, CgImg *img, VkFormat format, uint32_t w, uint32_t h, VkImageUsageFlags usage) {
    *img = CgImg{};
    VkImageCreateInfo ci = {};
    ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ci.imageType = VK_IMAGE_TYPE_2D;
    ci.format = format;
    ci.extent = {w, h, 1};
    ci.mipLevels = ci.arrayLayers = 1;
    ci.samples = VK_SAMPLE_COUNT_1_BIT;
    ci.tiling = VK_IMAGE_TILING_OPTIMAL;
    ci.usage = usage;
    ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkResult r = ctx->vk.vkCreateImage(ctx->device, &ci, ctx->desc.host_allocator, &img->image);
    if (r != VK_SUCCESS) {
        img->image = VK_NULL_HANDLE;
        return r;
    }
    VkMemoryRequirements req;
    ctx->vk.vkGetImageMemoryRequirements(ctx->device, img->image, &req);
    r = cg_alloc(ctx, &req, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &img->mem);
    if (r == VK_SUCCESS) r = ctx->vk.vkBindImageMemory(ctx->device, img->image, img->mem.memory, img->mem.offset);
    if (r == VK_SUCCESS) {
        VkImageViewCreateInfo vi = {};
        vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        vi.image = img->image;
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = format;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        r = ctx->vk.vkCreateImageView(ctx->device, &vi, ctx->desc.host_allocator, &img->view);
    }
    if (r != VK_SUCCESS) {
        img->view = VK_NULL_HANDLE;
        cg_img_destroy(ctx, img);
        return r;
    }
    img->format = format;
    img->width = w;
    img->height = h;
    return VK_SUCCESS;
}

void cg_img_destroy(CgPostContext *ctx, CgImg *img) {
    if (img->view) ctx->vk.vkDestroyImageView(ctx->device, img->view, ctx->desc.host_allocator);
    if (img->image) ctx->vk.vkDestroyImage(ctx->device, img->image, ctx->desc.host_allocator);
    cg_free(ctx, &img->mem);
    *img = CgImg{};
}

VkResult cg_buf_create(CgPostContext *ctx, CgBuf *buf, VkDeviceSize size, VkBufferUsageFlags usage, int host) {
    *buf = CgBuf{};
    VkBufferCreateInfo bi = {};
    bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.size = size;
    bi.usage = usage;
    VkResult r = ctx->vk.vkCreateBuffer(ctx->device, &bi, ctx->desc.host_allocator, &buf->buffer);
    if (r != VK_SUCCESS) {
        buf->buffer = VK_NULL_HANDLE;
        return r;
    }
    VkMemoryRequirements req;
    ctx->vk.vkGetBufferMemoryRequirements(ctx->device, buf->buffer, &req);
    r = cg_alloc(ctx, &req,
                 host ? VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
                      : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                 &buf->mem);
    if (r == VK_SUCCESS && host && !buf->mem.mapped) r = VK_ERROR_MEMORY_MAP_FAILED;
    if (r == VK_SUCCESS) r = ctx->vk.vkBindBufferMemory(ctx->device, buf->buffer, buf->mem.memory, buf->mem.offset);
    if (r != VK_SUCCESS) {
        cg_buf_destroy(ctx, buf);
        return r;
    }
    buf->size = size;
    return VK_SUCCESS;
}

void cg_buf_destroy(CgPostContext *ctx, CgBuf *buf) {
    if (buf->buffer) ctx->vk.vkDestroyBuffer(ctx->device, buf->buffer, ctx->desc.host_allocator);
    cg_free(ctx, &buf->mem);
    *buf = CgBuf{};
}

VkPipeline cg_pipeline(CgPostContext *ctx, CgLayout layout, const uint32_t *code, size_t bytes) {
    VkShaderModuleCreateInfo mi = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, NULL, 0, bytes, code};
    VkShaderModule m = VK_NULL_HANDLE;
    if (ctx->vk.vkCreateShaderModule(ctx->device, &mi, ctx->desc.host_allocator, &m) != VK_SUCCESS) return VK_NULL_HANDLE;
    VkComputePipelineCreateInfo ci = {};
    ci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    ci.stage.module = m;
    ci.stage.pName = "main";
    ci.layout = ctx->layout[layout];
    VkPipeline p = VK_NULL_HANDLE;
    if (ctx->desc.cache_only) ci.flags |= VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT;
    if (ctx->vk.vkCreateComputePipelines(ctx->device, ctx->desc.pipeline_cache, 1, &ci, ctx->desc.host_allocator, &p) !=
        VK_SUCCESS)
        p = VK_NULL_HANDLE;
    ctx->vk.vkDestroyShaderModule(ctx->device, m, ctx->desc.host_allocator);
    return p;
}

// ---- the context

static int listed(const CgPostDeviceDesc *d, const char *name) {
    for (uint32_t i = 0; i < d->device_extension_count; i++)
        if (d->device_extensions[i] && !strcmp(d->device_extensions[i], name)) return 1;
    return 0;
}

static CgResult make_shared(CgPostContext *ctx) {
    const VkAllocationCallbacks *ha = ctx->desc.host_allocator;
    static const struct { VkFilter filter; VkSamplerAddressMode mode; } S[CG_SAMPLERS] = {
        {VK_FILTER_LINEAR, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE},
        {VK_FILTER_NEAREST, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE},
        {VK_FILTER_LINEAR, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER},    // CRT: the tube's edge is black (Hookshot)
        {VK_FILTER_NEAREST, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER}};
    for (int i = 0; i < CG_SAMPLERS; i++) {
        VkSamplerCreateInfo si = {};
        si.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        si.magFilter = si.minFilter = S[i].filter;
        si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        si.addressModeU = si.addressModeV = si.addressModeW = S[i].mode;
        si.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK;
        si.maxLod = 0.0f;
        if (ctx->vk.vkCreateSampler(ctx->device, &si, ha, &ctx->sampler[i]) != VK_SUCCESS) return CG_ERR_VULKAN;
    }
    VkDescriptorSetLayoutBinding image[3] = {
        {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL}};
    VkDescriptorSetLayoutBinding smaa[4] = {
        {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {3, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL}};
    VkDescriptorSetLayoutBinding buffer[3] = {
        {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL}};
    const VkDescriptorSetLayoutBinding *b[CG_LAYOUTS] = {image, smaa, buffer};
    const uint32_t n[CG_LAYOUTS] = {3, 4, 3};
    for (int i = 0; i < CG_LAYOUTS; i++) {
        VkDescriptorSetLayoutCreateInfo dci = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, NULL,
                                               VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR, n[i], b[i]};
        if (ctx->vk.vkCreateDescriptorSetLayout(ctx->device, &dci, ha, &ctx->dsl[i]) != VK_SUCCESS) return CG_ERR_VULKAN;
        VkPushConstantRange pr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, CG_PUSH_BYTES};
        VkPipelineLayoutCreateInfo li = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, NULL, 0, 1, &ctx->dsl[i], 1, &pr};
        if (ctx->vk.vkCreatePipelineLayout(ctx->device, &li, ha, &ctx->layout[i]) != VK_SUCCESS) return CG_ERR_VULKAN;
    }
    return CG_OK;
}

CgResult cg_post_context_create(const CgPostDeviceDesc *desc, CgPostContext **out) {
    if (!out) return CG_ERR_INVALID;
    *out = NULL;
    if (!desc || !desc->instance || !desc->physical_device || !desc->device || !desc->get_instance_proc_addr)
        return CG_ERR_INVALID;
    CgPostContext *ctx = (CgPostContext *)calloc(1, sizeof *ctx);
    if (!ctx) return CG_ERR_HOST_MEMORY;
    ctx->desc = *desc;
    if (desc->memory) ctx->memory_copy = *desc->memory, ctx->desc.memory = &ctx->memory_copy;
    if (desc->host_allocator) ctx->host_alloc_copy = *desc->host_allocator, ctx->desc.host_allocator = &ctx->host_alloc_copy;
    if (desc->loader) ctx->loader_copy = *desc->loader, ctx->desc.loader = &ctx->loader_copy;
    ctx->device = desc->device;
    PFN_vkGetInstanceProcAddr gipa = desc->get_instance_proc_addr;
    int missing = 0;
#define CG_LOAD_I(name)                                                                  \
    ctx->vk.name = (PFN_##name)gipa(desc->instance, #name);                              \
    if (!ctx->vk.name) missing++, cg_log(ctx, "post: %s is missing", #name);
    CG_VK_INSTANCE_FNS(CG_LOAD_I)
#undef CG_LOAD_I
    if (missing) {
        free(ctx);
        return CG_ERR_UNSUPPORTED;
    }
    PFN_vkGetDeviceProcAddr gdpa = ctx->vk.vkGetDeviceProcAddr;
#define CG_LOAD_D(name)                                                                  \
    ctx->vk.name = (PFN_##name)gdpa(desc->device, #name);                                \
    if (!ctx->vk.name) missing++, cg_log(ctx, "post: %s is missing", #name);
    CG_VK_DEVICE_FNS(CG_LOAD_D)
#undef CG_LOAD_D
    if (missing) {
        free(ctx);
        return CG_ERR_UNSUPPORTED;
    }
    ctx->vk.vkGetPhysicalDeviceProperties(desc->physical_device, &ctx->props);
    ctx->vk.vkGetPhysicalDeviceMemoryProperties(desc->physical_device, &ctx->memprops);

    // Push descriptors: the extension when it was enabled (or the list is not given), else 1.4's core command
    int ext = !desc->device_extensions || listed(desc, VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME);
    if (ext)
        ctx->vk.vkCmdPushDescriptorSetKHR = (PFN_vkCmdPushDescriptorSetKHR)gdpa(desc->device, "vkCmdPushDescriptorSetKHR");
    if (!ctx->vk.vkCmdPushDescriptorSetKHR && desc->api_version >= VK_MAKE_API_VERSION(0, 1, 4, 0))
        ctx->vk.vkCmdPushDescriptorSetKHR = (PFN_vkCmdPushDescriptorSetKHR)gdpa(desc->device, "vkCmdPushDescriptorSet");
    ctx->push_descriptor = ctx->vk.vkCmdPushDescriptorSetKHR != NULL;
    VkPhysicalDeviceFeatures have;
    ctx->vk.vkGetPhysicalDeviceFeatures(desc->physical_device, &have);
    ctx->write_without_format = desc->enabled_features ? desc->enabled_features->shaderStorageImageWriteWithoutFormat
                                                       : have.shaderStorageImageWriteWithoutFormat;
    if (!ctx->push_descriptor)
        snprintf(ctx->why, sizeof ctx->why, "no VK_KHR_push_descriptor: every pass pushes its descriptors");
    else if (!ctx->write_without_format)
        snprintf(ctx->why, sizeof ctx->why,
                 "shaderStorageImageWriteWithoutFormat is off: the passes write outputs of any format");
    CgResult r = ctx->push_descriptor ? make_shared(ctx) : CG_OK;
    if (r != CG_OK) {
        cg_post_context_destroy(ctx);
        return r;
    }
    cg_log(ctx, "post: %s, push descriptors %s, write without format %s", ctx->props.deviceName,
           ctx->push_descriptor ? "yes" : "no", ctx->write_without_format ? "yes" : "no");
    *out = ctx;
    return CG_OK;
}

void cg_post_context_destroy(CgPostContext *ctx) {
    if (!ctx) return;
    const VkAllocationCallbacks *ha = ctx->desc.host_allocator;
    for (int i = 0; i < CG_LAYOUTS; i++) {
        if (ctx->layout[i]) ctx->vk.vkDestroyPipelineLayout(ctx->device, ctx->layout[i], ha);
        if (ctx->dsl[i]) ctx->vk.vkDestroyDescriptorSetLayout(ctx->device, ctx->dsl[i], ha);
    }
    for (int i = 0; i < CG_SAMPLERS; i++)
        if (ctx->sampler[i]) ctx->vk.vkDestroySampler(ctx->device, ctx->sampler[i], ha);
    free(ctx);
}

// ---- capabilities

static const uint64_t PART1 = CG_PASS_BIT(CG_PASS_FSR1) | CG_PASS_BIT(CG_PASS_SCALE) | CG_PASS_BIT(CG_PASS_SMAA) |
                              CG_PASS_BIT(CG_PASS_CRT) | CG_PASS_BIT(CG_PASS_COLOR) | CG_PASS_BIT(CG_PASS_HDR);

void cg_post_caps(const CgPostContext *ctx, CgPostCaps *out) {
    *out = CgPostCaps{};
    out->push_descriptor = (uint32_t)ctx->push_descriptor;
    out->write_without_format = (uint32_t)ctx->write_without_format;
    if (ctx->push_descriptor && ctx->write_without_format) out->supported = PART1;
    snprintf(out->why, sizeof out->why, "%s%s", ctx->why,
             ctx->why[0] ? "; the part 2 passes are not implemented" : "the part 2 passes are not implemented");
}

int cg_post_output_format_ok(const CgPostContext *ctx, VkFormat format) {
    if (!ctx->write_without_format) return 0;
    VkFormatProperties fp;
    ctx->vk.vkGetPhysicalDeviceFormatProperties(ctx->desc.physical_device, format, &fp);
    return (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) != 0;
}

// ---- requirements before the device exists

static uint32_t put(const char **names, uint32_t cap, uint32_t n, const char *name) {
    for (uint32_t i = 0; i < n && i < cap; i++)
        if (!strcmp(names[i], name)) return n;
    if (n < cap) names[n] = name;
    return n + 1;
}

uint32_t cg_post_instance_extensions(uint64_t kinds, PFN_vkGetInstanceProcAddr gipa, const char **names, uint32_t cap) {
    (void)gipa;
    uint32_t n = 0;
    // part 2: NGX (DLSS, DLSS-G) and XeSS ask for VK_KHR_get_physical_device_properties2 at least
    if (kinds & (CG_PASS_BIT(CG_PASS_DLSS) | CG_PASS_BIT(CG_PASS_DLSS_FG) | CG_PASS_BIT(CG_PASS_XESS)))
        n = put(names, cap, n, VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME);
    return n;
}

uint32_t cg_post_device_extensions(uint64_t kinds, PFN_vkGetInstanceProcAddr gipa, VkInstance instance,
                                   VkPhysicalDevice phys, const char **names, uint32_t cap) {
    (void)gipa, (void)instance, (void)phys;
    uint32_t n = 0;
    if (kinds & (PART1 | CG_PASS_BIT(CG_PASS_FSR3) | CG_PASS_BIT(CG_PASS_FSR3_FI) | CG_PASS_BIT(CG_PASS_FRAMEGEN)))
        n = put(names, cap, n, VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME);
    // part 2 (the names the runtimes enable today; NGX and XeSS add theirs from their own queries)
    if (kinds & CG_PASS_BIT(CG_PASS_DLSS)) {
        n = put(names, cap, n, "VK_NVX_binary_import");
        n = put(names, cap, n, "VK_NVX_image_view_handle");
    }
    if (kinds & CG_PASS_BIT(CG_PASS_ANTILAG2)) n = put(names, cap, n, "VK_AMD_anti_lag");
    if (kinds & CG_PASS_BIT(CG_PASS_REFLEX)) {
        n = put(names, cap, n, "VK_NV_low_latency2");
        n = put(names, cap, n, VK_KHR_PRESENT_ID_EXTENSION_NAME);
    }
    return n;
}

uint32_t cg_post_device_features(uint64_t kinds, VkPhysicalDeviceFeatures2 *chain) {
    if (!chain) return 1;
    if (kinds & (PART1 | CG_PASS_BIT(CG_PASS_FSR3) | CG_PASS_BIT(CG_PASS_FSR3_FI) | CG_PASS_BIT(CG_PASS_FRAMEGEN))) {
        chain->features.shaderStorageImageWriteWithoutFormat = VK_TRUE;
        if (kinds & CG_PASS_BIT(CG_PASS_FSR3)) chain->features.shaderStorageImageExtendedFormats = VK_TRUE;
    }
    return 0;
}

// ---- small pure helpers

CgExtent cg_crt_raster(uint32_t w, uint32_t h, uint32_t lines) {
    // DKB vk_crt.c raster_size: lines capped at half the output, the width keeping the output's aspect
    if (lines != 480 && lines != 720) lines = 240;
    uint32_t cap = h / 2 > 1 ? h / 2 : 1;
    uint32_t rh = lines < cap ? lines : cap;
    uint32_t rw = h ? (uint32_t)(((uint64_t)w * rh + h / 2) / h) : 1;
    return CgExtent{rw ? rw : 1, rh};
}

void cg_hdr_metadata(float display_peak, float paper_white, float content_peak, VkHdrMetadataEXT *m) {
    float peak = content_peak > 0 && content_peak < display_peak ? content_peak : display_peak;
    *m = VkHdrMetadataEXT{};
    m->sType = VK_STRUCTURE_TYPE_HDR_METADATA_EXT;
    m->displayPrimaryRed = {0.708f, 0.292f};
    m->displayPrimaryGreen = {0.170f, 0.797f};
    m->displayPrimaryBlue = {0.131f, 0.046f};
    m->whitePoint = {0.3127f, 0.3290f};
    m->maxLuminance = peak;
    m->minLuminance = 0.0f;
    m->maxContentLightLevel = peak;
    m->maxFrameAverageLightLevel = paper_white;
}

CgExtent cg_upscaler_render_size(CgUpscalerQuality q, CgExtent d) {
    static const float ratio[5] = {1.0f, 1.5f, 1.7f, 2.0f, 3.0f};
    float r = (int)q >= 0 && (int)q < 5 ? ratio[q] : 1.0f;
    CgExtent e = {(uint32_t)((float)d.width / r), (uint32_t)((float)d.height / r)};
    if (!e.width) e.width = 1;
    if (!e.height) e.height = 1;
    return e;
}

uint32_t cg_jitter_phases(const CgJitterRule *rule, CgExtent render, CgExtent display) {
    if (!render.width || !render.height) return rule && rule->min_phases ? rule->min_phases : 1;
    // 8 x the area ratio (DKB vk_dlss.c:479 writes it as (ow / w)^2, Grapnel dlss_math.h:47 as the area ratio: the same
    // for a uniform scale)
    double v = 8.0 * ((double)display.width * display.height) / ((double)render.width * render.height);
    uint32_t n = (uint32_t)(rule && rule->round_up ? ceil(v - 1e-9) : floor(v + 0.5));
    if (rule && n < rule->min_phases) n = rule->min_phases;
    if (rule && rule->max_phases && n > rule->max_phases) n = rule->max_phases;
    return n ? n : 1;
}

static float halton(uint64_t i, uint32_t base) {
    float f = 1.0f, r = 0.0f;
    for (; i; i /= base) {
        f /= (float)base;
        r += f * (float)(i % base);
    }
    return r;
}

void cg_jitter_offset(uint64_t index, uint32_t phases, float out[2]) {
    uint64_t i = (index % (phases ? phases : 1)) + 1;   // (Halton from 1, as FSR's ffxFsr3GetJitterOffset)
    out[0] = halton(i, 2) - 0.5f;
    out[1] = halton(i, 3) - 0.5f;
}

// ---- part 2, declared

CgResult cg_pace_game_frame(CgPaceState *s, const CgPaceRule *rule, double now_ms, double *present_at_ms, uint32_t cap,
                            uint32_t *count) {
    (void)s, (void)rule, (void)now_ms, (void)present_at_ms, (void)cap;
    if (count) *count = 0;
    return CG_ERR_NOT_IMPLEMENTED;
}

CgResult cg_latency_create(CgPostContext *ctx, CgLatencyKind kind, CgLatency **out) {
    (void)ctx, (void)kind;
    if (out) *out = NULL;
    return CG_ERR_NOT_IMPLEMENTED;
}
CgResult cg_latency_swapchain(CgLatency *l, VkSwapchainKHR swapchain) {
    (void)l, (void)swapchain;
    return CG_ERR_NOT_IMPLEMENTED;
}
CgResult cg_latency_mark(CgLatency *l, uint64_t frame_id, CgLatencyMarker marker) {
    (void)l, (void)frame_id, (void)marker;
    return CG_ERR_NOT_IMPLEMENTED;
}
CgResult cg_latency_sleep(CgLatency *l, uint64_t frame_id) {
    (void)l, (void)frame_id;
    return CG_ERR_NOT_IMPLEMENTED;
}
void cg_latency_destroy(CgLatency *l) { (void)l; }
