// SPDX-License-Identifier: GPL-3.0-or-later
// Images, views and samplers of the Vulkan back end. An image is made the first time a batch uses a CgImage (by its
// key) and kept in GENERAL layout for its life (attachments, sampling and transfers alike; finer layouts are a later
// optimisation). Its texels come from its storage when the storage is CPU-visible: block-linear decoded on the CPU into
// the staging ring, then copied by the batch; again whenever the CPU writes the storage's pages. Depth and stencil
// images are not uploaded (their packed console layouts are not decoded yet); images in GPU-only memory start cleared.
#include "vk_int.h"
#include "vk_astc.h"

namespace cg {

static uint64_t fnv(const void *p, size_t n, uint64_t h = 0xcbf29ce484222325ull) {
    const uint8_t *b = (const uint8_t *)p;
    for (size_t i = 0; i < n; i++) h = (h ^ b[i]) * 0x100000001b3ull;
    return h;
}

static uint32_t mip_w(uint32_t s, uint32_t l) { return s >> l ? s >> l : 1; }

static VkImageViewType view_type(uint32_t target, uint32_t layers) {
    switch (target) {
    case 0: return VK_IMAGE_VIEW_TYPE_1D;
    case 3: return VK_IMAGE_VIEW_TYPE_1D_ARRAY;
    case 2: return VK_IMAGE_VIEW_TYPE_3D;
    case 4: case 6: return VK_IMAGE_VIEW_TYPE_2D_ARRAY;
    case 8: return layers > 6 ? VK_IMAGE_VIEW_TYPE_CUBE_ARRAY : VK_IMAGE_VIEW_TYPE_CUBE;
    case 9: return VK_IMAGE_VIEW_TYPE_CUBE_ARRAY;
    default: return VK_IMAGE_VIEW_TYPE_2D;
    }
}

Img *vk_img_get(Vk *v, const CgImage *d, int for_attachment) {
    uint64_t key = cg_image_key(d);
    auto it = v->imgs.find(key);
    if (it != v->imgs.end()) return it->second;
    VkFormat fmt = vk_format(d->format);
    static uint32_t told[8];
    static int ntold;
    if (fmt == VK_FORMAT_UNDEFINED || d->target == 10) {
        int seen = 0;
        for (int i = 0; i < ntold; i++) seen |= told[i] == d->format;
        if (!seen && ntold < 8) told[ntold++] = d->format, vk_log(v, "core: no image for NVN format %#x target %u", d->format, d->target);
        return nullptr;
    }
    VkFormatProperties fp;
    vkGetPhysicalDeviceFormatProperties(v->pd, fmt, &fp);
    VkFormatFeatureFlags ff = fp.optimalTilingFeatures;
    uint8_t astc_bw = 0, astc_bh = 0, astc_srgb = 0;
    if (d->format >= 0x79 && d->format <= 0x94 && !(ff & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT)) {
        // ASTC on a device without it (desktop GPUs): kept as RGBA8, decoded on upload by gfx/post's transcoder
        FormatInfo af = format_info(d->format);
        astc_bw = af.bw, astc_bh = af.bh, astc_srgb = d->format >= 0x87;
        fmt = astc_srgb ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM;
        vkGetPhysicalDeviceFormatProperties(v->pd, fmt, &fp);
        ff = fp.optimalTilingFeatures;
    }
    if (!(ff & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) && !(ff & (VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT | VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT))) {
        vk_log(v, "core: the device has no NVN format %#x (Vulkan %d)", d->format, (int)fmt);
        return nullptr;
    }
    (void)for_attachment;
    Img *im = new Img;
    im->d = *d, im->key = key, im->fmt = fmt, im->aspects = vk_aspects(d->format);
    im->astc_bw = astc_bw, im->astc_bh = astc_bh, im->astc_srgb = astc_srgb;
    uint32_t layers = d->layers ? d->layers : 1;
    int is3d = d->target == 2, is1d = d->target == 0 || d->target == 3;
    if (d->target == 3) layers = d->height ? d->height : 1;
    im->layers = layers;
    VkImageUsageFlags usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if (ff & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) usage |= VK_IMAGE_USAGE_SAMPLED_BIT;
    if (ff & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT) usage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    if (ff & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT) usage |= VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
    VkImageCreateInfo ci = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ci.flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
    if ((d->target == 8 || d->target == 9) && layers % 6 == 0) ci.flags |= VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
    ci.imageType = is3d ? VK_IMAGE_TYPE_3D : is1d ? VK_IMAGE_TYPE_1D : VK_IMAGE_TYPE_2D;
    ci.format = fmt;
    ci.extent = {d->width ? d->width : 1, is1d ? 1 : (d->height ? d->height : 1), is3d ? (d->depth ? d->depth : 1) : 1};
    ci.mipLevels = d->levels ? d->levels : 1;
    ci.arrayLayers = is3d ? 1 : layers;
    ci.samples = d->samples > 1 ? (VkSampleCountFlagBits)d->samples : VK_SAMPLE_COUNT_1_BIT;
    ci.tiling = VK_IMAGE_TILING_OPTIMAL, ci.usage = usage, ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (vkCreateImage(v->dev, &ci, nullptr, &im->img)) {
        vk_log(v, "core: vkCreateImage failed for %ux%u format %#x", d->width, d->height, d->format);
        delete im;
        return nullptr;
    }
    VkMemoryRequirements req;
    vkGetImageMemoryRequirements(v->dev, im->img, &req);
    if (!vk_alloc(v, req, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, &im->a)) {
        vkDestroyImage(v->dev, im->img, nullptr);
        delete im;
        return nullptr;
    }
    vkBindImageMemory(v->dev, im->img, im->a.mem, 0);
    im->dirty = 2;   // 2: new (a layout to set), then its texels
    v->imgs[key] = im;
    return im;
}

void vk_img_mark_written(Vk *v, uint64_t addr, uint64_t size, int host) {
    for (auto &kv : v->imgs) {
        Img *im = kv.second;
        if (addr < im->d.addr + im->d.size && im->d.addr < addr + size && !im->dirty && (host || !im->gpu_written))
            im->dirty = 1;
    }
}

static void barrier_img(VkCommandBuffer cb, Img *im, VkImageLayout from) {
    VkImageMemoryBarrier2 ib = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2, nullptr, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT, from, VK_IMAGE_LAYOUT_GENERAL,
                                VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, im->img,
                                {im->aspects, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS}};
    VkDependencyInfo di = {VK_STRUCTURE_TYPE_DEPENDENCY_INFO, nullptr, 0, 0, nullptr, 0, nullptr, 1, &ib};
    vkCmdPipelineBarrier2(cb, &di);
}

// gfx/post's transcoder on this device, made at the first ASTC upload; NULL when it cannot be
static AstcTranscoder *transcoder(Vk *v) {
    if (v->transcoder || v->transcoder_failed) return (AstcTranscoder *)v->transcoder;
    const char *why = "";
    AstcTranscoder *t = vk_astc_create(v->inst, v->pd, v->dev, v->qfam, vk_gipa(), &why);
    if (!t) {
        vk_log(v, "core: no ASTC transcoder (%s): ASTC textures stay unset", why);
        v->transcoder_failed = 1;
        return nullptr;
    }
    v->transcoder = t;
    vk_log(v, "core: ASTC textures are decoded to RGBA8 on upload (gfx/post transcoder)");
    return t;
}

void vk_img_transcoder_destroy(Vk *v) {
    vk_astc_destroy((AstcTranscoder *)v->transcoder);
    if (v->astc_out) vkDestroyBuffer(v->dev, v->astc_out, nullptr), vkFreeMemory(v->dev, v->astc_out_a.mem, nullptr);
    v->transcoder = nullptr, v->astc_out = VK_NULL_HANDLE, v->astc_out_size = 0;
}

// One level's ASTC blocks (at staging offset so, tight rows of blocks) decoded into astc_out and copied into the image
static int upload_astc(Vk *v, VkCommandBuffer cb, Img *im, uint32_t level, uint32_t nlayer, uint64_t so, uint64_t bytes) {
    AstcTranscoder *t = transcoder(v);
    if (!t) return 0;
    uint32_t w = mip_w(im->d.width, level), h = mip_w(im->d.height, level);
    uint64_t need = (uint64_t)w * h * nlayer * 4;
    if (need > v->astc_out_size) {   // grows; the old one may still be read by batches in flight: wait for them
        if (v->astc_out) {
            vkDeviceWaitIdle(v->dev);
            vkDestroyBuffer(v->dev, v->astc_out, nullptr), vkFreeMemory(v->dev, v->astc_out_a.mem, nullptr);
        }
        uint64_t size = need < (16ull << 20) ? 16ull << 20 : (need + 0xfffff) & ~0xfffffull;
        v->astc_out = vk_buffer(v, size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &v->astc_out_a);
        v->astc_out_size = v->astc_out ? size : 0;
        if (!v->astc_out) return 0;
    }
    vk_barrier_all(cb);   // the staging writes (host) and the last reads of astc_out
    if (!vk_astc_decode(t, cb, v->staging, so, bytes, v->astc_out, need, w, h, nlayer, im->astc_bw, im->astc_bh, im->astc_srgb))
        return 0;
    vk_barrier_all(cb);
    VkBufferImageCopy c = {0, w, h, {im->aspects, level, 0, nlayer}, {0, 0, 0}, {w, h, 1}};
    vkCmdCopyBufferToImage(cb, v->astc_out, im->img, VK_IMAGE_LAYOUT_GENERAL, 1, &c);
    v->batch->astc_uploads++;
    return 1;
}

// Outside any pass: a new image gets its layout; a written one its texels from its storage
void vk_img_prepare(Vk *v, VkCommandBuffer cb, Img *im) {
    if (!im->dirty) return;
    if (im->dirty == 2) barrier_img(cb, im, VK_IMAGE_LAYOUT_UNDEFINED);
    const PoolBuf *p = vk_mem_find(v, im->d.addr, im->d.size);
    int color = im->aspects == VK_IMAGE_ASPECT_COLOR_BIT;
    if (!p || !p->cpu_visible || !color) {
        if (im->dirty == 2 && color) {   // GPU-only storage: no texels to take; start cleared
            VkClearColorValue z = {};
            VkImageSubresourceRange all = {im->aspects, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS};
            vkCmdClearColorImage(cb, im->img, VK_IMAGE_LAYOUT_GENERAL, &z, 1, &all);
        } else if (im->dirty == 2) {
            VkClearDepthStencilValue z = {1.0f, 0};
            VkImageSubresourceRange all = {im->aspects, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS};
            vkCmdClearDepthStencilImage(cb, im->img, VK_IMAGE_LAYOUT_GENERAL, &z, 1, &all);
        }
        im->dirty = 0;
        vk_barrier_all(cb);
        return;
    }
    const uint8_t *base = (const uint8_t *)(uintptr_t)im->d.addr;
    uint32_t levels = im->d.levels ? im->d.levels : 1;
    int is3d = im->d.target == 2;
    uint64_t bytes = 0;
    for (uint32_t l = 0; l < levels; l++) {
        LevelLayout L;
        if (!level_layout(&im->d, l, &L)) break;
        uint32_t nlayer = is3d ? 1 : im->layers, nz = is3d ? L.d : 1;
        uint64_t slice = (uint64_t)L.row_bytes * L.h, need = slice * nz * nlayer, so;
        uint8_t *dst = vk_staging(v, need, &so);
        if (!dst) break;
        for (uint32_t layer = 0; layer < nlayer; layer++)
            deswizzle(&im->d, L, base + (uint64_t)layer * im->d.layer_size + L.offset, 0, nz,
                      dst + slice * nz * layer, L.row_bytes, slice);
        FormatInfo f = format_info(im->d.format);
        int is1d = im->d.target == 0 || im->d.target == 3;
        if (im->astc_bw) {   // decoded to RGBA8 on the GPU
            upload_astc(v, cb, im, l, nlayer, so, need);
            bytes += need;
            continue;
        }
        VkBufferImageCopy c = {so, L.w * f.bw, L.h * f.bh, {im->aspects, l, 0, nlayer}, {0, 0, 0},
                               {mip_w(im->d.width, l), is1d ? 1 : mip_w(im->d.height, l), is3d ? L.d : 1}};
        vkCmdCopyBufferToImage(cb, v->staging, im->img, VK_IMAGE_LAYOUT_GENERAL, 1, &c);
        bytes += need;
    }
    v->batch->texture_uploads++;
    v->batch->texture_upload_bytes += bytes;
    im->dirty = 0;
    vk_barrier_all(cb);
}

VkImageView vk_img_view(Vk *v, Img *im, const CgView *view, int attachment) {
    CgView vw;
    if (view) vw = *view;
    else memset(&vw, 0, sizeof vw), vw.target = 0xff;
    uint64_t k = fnv(&vw, sizeof vw, (uint64_t)attachment + 1);
    auto it = im->views.find(k);
    if (it != im->views.end()) return it->second;
    uint32_t target = vw.target != 0xff ? vw.target : im->d.target;
    uint32_t levels = im->d.levels ? im->d.levels : 1;
    uint32_t nl = vw.levels ? vw.levels : levels - vw.base_level;
    uint32_t na = vw.layers ? vw.layers : im->layers - vw.base_layer;
    if (attachment) nl = 1;
    VkImageViewCreateInfo ci = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    ci.image = im->img;
    ci.viewType = attachment ? (na > 1 ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D) : view_type(target, na);
    if (im->d.target == 2 && attachment) ci.viewType = VK_IMAGE_VIEW_TYPE_3D;
    ci.format = vw.format ? vk_format(vw.format) : im->fmt;
    if (ci.format == VK_FORMAT_UNDEFINED || im->astc_bw) ci.format = im->fmt;   // (ASTC kept as RGBA8: its format)
    static const VkComponentSwizzle sw[6] = {VK_COMPONENT_SWIZZLE_ZERO, VK_COMPONENT_SWIZZLE_ONE, VK_COMPONENT_SWIZZLE_R,
                                             VK_COMPONENT_SWIZZLE_G, VK_COMPONENT_SWIZZLE_B, VK_COMPONENT_SWIZZLE_A};
    int ident = !vw.swizzle[0] && !vw.swizzle[1] && !vw.swizzle[2] && !vw.swizzle[3];
    if (!attachment && !ident)
        ci.components = {sw[vw.swizzle[0] % 6], sw[vw.swizzle[1] % 6], sw[vw.swizzle[2] % 6], sw[vw.swizzle[3] % 6]};
    uint32_t f = vw.format ? vw.format : im->d.format;
    if (!attachment && (f == 0x6d || f == 0x71 || f == 0x76 || f == 0x37 || f == 0x99 || f == 0x9b))   // RGBX: alpha one
        ci.components.a = VK_COMPONENT_SWIZZLE_ONE;
    VkImageAspectFlags asp = im->aspects;
    if (!attachment && asp == (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT))
        asp = vw.ds_mode == 1 ? VK_IMAGE_ASPECT_STENCIL_BIT : VK_IMAGE_ASPECT_DEPTH_BIT;
    ci.subresourceRange = {asp, vw.base_level, nl, im->d.target == 2 ? 0u : vw.base_layer, im->d.target == 2 ? 1u : na};
    VkImageView out = VK_NULL_HANDLE;
    if (vkCreateImageView(v->dev, &ci, nullptr, &out)) vk_log(v, "core: vkCreateImageView failed");
    im->views[k] = out;
    return out;
}

VkSampler vk_sampler(Vk *v, const CgSampler *s) {
    uint64_t k = fnv(s, sizeof *s);
    auto it = v->samplers.find(k);
    if (it != v->samplers.end()) return it->second;
    static const VkSamplerAddressMode wrap[8] = {
        VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, VK_SAMPLER_ADDRESS_MODE_REPEAT, VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT,
        VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT, VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT,
        VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER, VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE};
    VkSamplerCreateInfo ci = {VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    ci.magFilter = s->mag_filter == 1 ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
    uint8_t m = s->min_filter;
    ci.minFilter = (m == 1 || m == 3 || m == 5) ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
    ci.mipmapMode = (m == 4 || m == 5) ? VK_SAMPLER_MIPMAP_MODE_LINEAR : VK_SAMPLER_MIPMAP_MODE_NEAREST;
    ci.addressModeU = wrap[s->wrap[0] & 7], ci.addressModeV = wrap[s->wrap[1] & 7], ci.addressModeW = wrap[s->wrap[2] & 7];
    ci.mipLodBias = s->lod_bias;
    ci.anisotropyEnable = s->max_anisotropy > 1 ? VK_TRUE : VK_FALSE;
    ci.maxAnisotropy = s->max_anisotropy > 16 ? 16 : s->max_anisotropy;
    ci.compareEnable = s->compare_mode ? VK_TRUE : VK_FALSE;
    ci.compareOp = (VkCompareOp)(s->compare_func ? s->compare_func - 1 : 7);
    ci.minLod = s->lod_min < 0 ? 0 : s->lod_min;
    ci.maxLod = m <= 1 ? 0.25f : s->lod_max;   // no mipmapping: level 0 only
    if (ci.maxLod < ci.minLod) ci.maxLod = ci.minLod;
    int white = s->border[0] > 0.5f, alpha = s->border[3] > 0.5f;
    ci.borderColor = alpha ? (white ? VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE : VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK)
                           : VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
    VkSampler out = VK_NULL_HANDLE;
    vkCreateSampler(v->dev, &ci, nullptr, &out);
    v->samplers[k] = out;
    return out;
}

// Reads a region back for the CPU (shots, ReadTexels): a copy to a host buffer on a command buffer of its own after
// everything submitted, then the rows packed
int vk_img_read(Vk *v, const CgImage *d, const CgView *view, const CgRegion *r, uint8_t *dst, uint64_t row, uint64_t img) {
    auto it = v->imgs.find(cg_image_key(d));
    if (it == v->imgs.end() || it->second->dirty == 2) return 0;
    Img *im = it->second;
    FormatInfo f = format_info(d->format);
    if (!f.bpb || im->aspects != VK_IMAGE_ASPECT_COLOR_BIT) return 0;
    uint32_t level = view ? view->base_level : 0, layer = view ? view->base_layer : 0;
    uint32_t w = (uint32_t)(r->w > 0 ? r->w : 1), h = (uint32_t)(r->h > 0 ? r->h : 1), nz = (uint32_t)(r->d > 0 ? r->d : 1);
    uint64_t bw = (w + f.bw - 1) / f.bw, bh = (h + f.bh - 1) / f.bh, tight = bw * f.bpb, need = tight * bh * nz;
    Alloc a;
    VkBuffer b = vk_buffer(v, need, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                           VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, &a);
    if (!b) b = vk_buffer(v, need, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, &a);
    if (!b) return 0;
    vk_wait(v, v->submitted);
    VkCommandPool pool;
    VkCommandBuffer cb = vk_once_begin(v, &pool);
    vk_barrier_all(cb);
    int is3d = d->target == 2;
    VkBufferImageCopy c = {0, 0, 0, {im->aspects, level, is3d ? 0 : layer + (uint32_t)r->z, is3d ? 1 : nz},
                           {r->x, r->y, is3d ? r->z : 0}, {w, h, is3d ? nz : 1}};
    vkCmdCopyImageToBuffer(cb, im->img, VK_IMAGE_LAYOUT_GENERAL, b, 1, &c);
    vk_barrier_all(cb);
    vk_once_end(v, pool, cb);
    const uint8_t *s = (const uint8_t *)a.map;
    for (uint32_t z = 0; z < nz; z++)
        for (uint64_t y = 0; y < bh; y++) memcpy(dst + z * img + y * row, s + (z * bh + y) * tight, tight);
    vkDestroyBuffer(v->dev, b, nullptr);
    vkFreeMemory(v->dev, a.mem, nullptr);
    return 1;
}

void vk_img_write_back(Vk *v, uint64_t addr, uint64_t size) {
    std::vector<uint8_t> tmp;
    for (auto &kv : v->imgs) {
        Img *im = kv.second;
        if (!im->gpu_written || im->dirty || im->aspects != VK_IMAGE_ASPECT_COLOR_BIT) continue;
        if (!(addr < im->d.addr + im->d.size && im->d.addr < addr + size)) continue;
        const PoolBuf *p = vk_mem_find(v, im->d.addr, im->d.size);
        FormatInfo f = format_info(im->d.format);
        if (!p || !p->cpu_visible || !f.bpb || f.bw != 1) continue;
        int is3d = im->d.target == 2;
        for (uint32_t l = 0; l < (im->d.levels ? im->d.levels : 1); l++) {
            LevelLayout L;
            if (!level_layout(&im->d, l, &L)) break;
            uint32_t nz = is3d ? L.d : im->layers;
            uint64_t row = (uint64_t)L.w * f.bpb, slice = row * L.h;
            tmp.resize(slice * nz);
            CgView vw;
            memset(&vw, 0, sizeof vw);
            vw.base_level = (uint16_t)l, vw.target = 0xff;
            CgRegion r = {0, 0, 0, (int)L.w, (int)L.h, (int)nz};
            if (!vk_img_read(v, &im->d, &vw, &r, tmp.data(), row, slice)) break;
            cg_image_write_texels((uint8_t *)(uintptr_t)im->d.addr, &im->d, &vw, &r, tmp.data(), row, slice);
        }
    }
}

void vk_img_destroy_all(Vk *v) {
    for (auto &kv : v->imgs) {
        Img *im = kv.second;
        for (auto &vv : im->views) vkDestroyImageView(v->dev, vv.second, nullptr);
        vkDestroyImage(v->dev, im->img, nullptr);
        vkFreeMemory(v->dev, im->a.mem, nullptr);
        delete im;
    }
    v->imgs.clear();
    for (auto &kv : v->samplers) vkDestroySampler(v->dev, kv.second, nullptr);
    v->samplers.clear();
}

}   // namespace cg
