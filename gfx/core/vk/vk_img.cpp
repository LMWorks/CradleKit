// SPDX-License-Identifier: GPL-3.0-or-later
// Images, views and samplers of the Vulkan back end. An image is made the first time a batch uses a CgImage (by its
// key) and kept in GENERAL layout for its life (attachments, sampling and transfers alike; finer layouts are a later
// optimisation). Its texels come from its storage when the storage is CPU-visible: block-linear decoded on the CPU into
// the staging ring, then copied by the batch; again whenever the CPU writes the storage's pages. Depth and stencil
// images are not uploaded (their packed console layouts are not decoded yet); images in GPU-only memory start cleared.
#include <algorithm>

#include "vk_int.h"
#include "vk_snapshot.h"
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

// ASTC on a device without it: which textures are re-encoded as BC after the decode, by Grapnel's measured policy
// (Grapnel gpu/vk/astc_bc_policy.h and vk_texture.cpp's create path, Copyright the Grapnel authors, GPL-3.0-or-later):
// 2D textures (arrays and cubes too) of 6x6 blocks or coarser (2.25 bits a texel or less: BC's 8 keep what they have)
// from 2 MB as RGBA8; the finer ones (UI, characters) only from 64 MB, unless the driver gives the process under
// 8.5 GB of VRAM (Grapnel issue 519: an RTX 3050 Laptop, 3.3 GB allowed, paged 1.75 GB of decoded ASTC at 4 fps; an
// RX 7700S, 7.1 GB allowed, held 2.5 GB of it, 1.3 GB as BC3) or it is an integrated GPU (system RAM: a 7900X's
// graphics, 2510 -> 1579 MB at the same GPU time): then every one from 2 MB. The budget here is the largest
// device-local heap (an upper bound of what the driver allows; an 8 GB card is under 8.5 GB either way).
static int astc_bc_for(Vk *v, const CgImage *d, uint32_t bw, uint32_t bh) {
    if (v->cfg->astc == 1) return 0;
    int bc = v->cfg->astc == 7 ? 7 : 3;
    if (v->bc_ok < 0) {
        VkFormatProperties p3, p7;
        vkGetPhysicalDeviceFormatProperties(v->pd, VK_FORMAT_BC3_UNORM_BLOCK, &p3);
        vkGetPhysicalDeviceFormatProperties(v->pd, VK_FORMAT_BC7_UNORM_BLOCK, &p7);
        v->bc_ok = (p3.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) &&
                   (p7.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT);
        uint64_t heap = 0;
        for (uint32_t i = 0; i < v->mp.memoryHeapCount; i++)
            if ((v->mp.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) && v->mp.memoryHeaps[i].size > heap)
                heap = v->mp.memoryHeaps[i].size;
        int integrated = v->props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;
        v->astc_policy = integrated || heap < (8704ull << 20) || v->cfg->astc_all;
        vk_log(v, "core: ASTC policy: %s; %s textures as BC%d from 2 MB%s (%llu MB of device-local memory%s)",
               v->bc_ok ? "BC available" : "no BC: every ASTC texture as RGBA8", v->astc_policy ? "all large" : "coarse",
               bc, v->astc_policy ? "" : ", the finer ones from 64 MB", (unsigned long long)(heap >> 20),
               integrated ? ", integrated" : "");
    }
    if (!v->bc_ok) return 0;
    uint32_t t = d->target;   // 2D, 2D array, cube, cube array; single-sampled
    if (!(t == 1 || t == 4 || t == 8 || t == 9) || d->samples > 1) return 0;
    uint64_t px = 0;
    uint32_t layers = d->layers ? d->layers : 1;
    for (uint32_t l = 0; l < (d->levels ? d->levels : 1); l++) px += (uint64_t)mip_w(d->width, l) * mip_w(d->height, l);
    uint64_t rgba8 = px * layers * 4, from = (bw * bh >= 36 || v->astc_policy) ? 2ull << 20 : 64ull << 20;
    return rgba8 >= from ? bc : 0;
}

Img *vk_img_get(Vk *v, const CgImage *d, int for_attachment) {
    uint64_t key = cg_image_key(d);
    auto it = v->imgs.find(key);
    if (it != v->imgs.end()) {
        it->second->last_frame = v->frame_seq;
        return it->second;
    }
    VkFormat fmt = vk_format_dev(v, d->format);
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
    uint8_t astc_bw = 0, astc_bh = 0, astc_srgb = 0, astc_bc = 0;
    if (d->format >= 0x79 && d->format <= 0x94 && !(ff & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT)) {
        // ASTC on a device without it (desktop GPUs): kept as RGBA8, decoded on upload by gfx/post's transcoder
        FormatInfo af = format_info(d->format);
        astc_bw = af.bw, astc_bh = af.bh, astc_srgb = d->format >= 0x87;
        astc_bc = (uint8_t)astc_bc_for(v, d, af.bw, af.bh);
        fmt = astc_bc == 7 ? (astc_srgb ? VK_FORMAT_BC7_SRGB_BLOCK : VK_FORMAT_BC7_UNORM_BLOCK)
            : astc_bc == 3 ? (astc_srgb ? VK_FORMAT_BC3_SRGB_BLOCK : VK_FORMAT_BC3_UNORM_BLOCK)
            : astc_srgb ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM;
        vkGetPhysicalDeviceFormatProperties(v->pd, fmt, &fp);
        ff = fp.optimalTilingFeatures;
    }
    if (!(ff & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) && !(ff & (VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT | VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT))) {
        vk_log(v, "core: the device has no NVN format %#x (Vulkan %d)", d->format, (int)fmt);
        return nullptr;
    }
    (void)for_attachment;
    {   // its memory could not be had and none was freed since: not tried again (no wait, no eviction)
        auto f = v->img_failed.find(key);
        if (f != v->img_failed.end()) {
            if (f->second == v->mem_free_gen + 1) {
                v->alloc_retries_skipped++;
                if (v->batch) v->batch->alloc_retries_skipped++;
                return nullptr;
            }
            v->img_failed.erase(f);
        }
    }
    Img *im = new Img;
    im->d = *d, im->key = key, im->fmt = fmt, im->aspects = vk_aspects(d->format);
    im->storage = (ff & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) && d->samples <= 1 && !astc_bw;
    im->astc_bw = astc_bw, im->astc_bh = astc_bh, im->astc_srgb = astc_srgb, im->astc_bc = astc_bc;
    uint32_t layers = d->layers ? d->layers : 1;
    int is3d = d->target == 2, is1d = d->target == 0 || d->target == 3;
    if (d->target == 3) layers = d->height ? d->height : 1;
    im->layers = layers;
    VkImageUsageFlags usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if (ff & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) usage |= VK_IMAGE_USAGE_SAMPLED_BIT;
    if (ff & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT) usage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    if (ff & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT) usage |= VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
    // (a stage may read or write it as a storage image through the pools: NVN 2's images)
    if ((ff & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) && d->samples <= 1 && !astc_bw) usage |= VK_IMAGE_USAGE_STORAGE_BIT;
    im->usage = usage;
    VkImageCreateInfo ci = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ci.flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
    if ((d->target == 8 || d->target == 9) && layers % 6 == 0) ci.flags |= VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
    if (is3d) ci.flags |= VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT;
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
    if (!vk_alloc(v, req, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, &im->a, 0, 1)) {
        // Out of device memory: when outside a render pass, wait for in-flight work, evict idle images, and retry once
        if (!v->cur_in_pass) vk_img_evict(v, req.size > (128ull << 20) ? req.size : (128ull << 20), 1);
        if (!vk_alloc(v, req, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, &im->a, 0, 1)) {
            vkDestroyImage(v->dev, im->img, nullptr);
            delete im;
            if (v->img_failed.size() >= 4096) v->img_failed.clear();   // (stale ones: kept only until memory is freed)
            v->img_failed[key] = v->mem_free_gen + 1;
            static int told;
            if (told++ < 8)
                vk_log(v, "core: memory: no device memory for an image of %.1f MiB (%ux%u format %#x; not tried again until "
                       "memory is freed)", req.size / 1048576.0, d->width, d->height, d->format);
            return nullptr;
        }
    }
    vkBindImageMemory(v->dev, im->img, im->a.mem, im->a.off);
    v->img_bytes += im->a.size;
    im->last_frame = v->frame_seq;
    if (astc_bw) {
        v->astc_bytes[astc_bc ? 1 : 0] += req.size, v->astc_images[astc_bc ? 1 : 0]++;
        if ((v->astc_images[0] + v->astc_images[1]) % 8 == 1)   // the memory they take, now and then
            vk_log(v, "core: ASTC images so far: %llu as RGBA8 (%.1f MB), %llu as BC (%.1f MB)",
                   (unsigned long long)v->astc_images[0], v->astc_bytes[0] / 1048576.0,
                   (unsigned long long)v->astc_images[1], v->astc_bytes[1] / 1048576.0);
    }
    im->dirty = 2;   // 2: new (a layout to set), then its texels
    v->imgs[key] = im;
    v->imgs_gen++;
    return im;
}

// The address index of imgs, rebuilt when an image came or went
static void spans_sync(Vk *v) {
    if (v->img_spans_gen == v->imgs_gen) return;
    v->img_spans.clear();
    v->img_span_max = 0;
    for (auto &kv : v->imgs) {
        v->img_spans.push_back({kv.second->d.addr, kv.second});
        if (kv.second->d.size > v->img_span_max) v->img_span_max = kv.second->d.size;
    }
    std::sort(v->img_spans.begin(), v->img_spans.end(), [](const Vk::ImgSpan &a, const Vk::ImgSpan &b) { return a.addr < b.addr; });
    v->img_spans_gen = v->imgs_gen;
}

template <class F> static void each_in_range(Vk *v, uint64_t addr, uint64_t size, F f) {
    if (!size) return;
    spans_sync(v);
    const uint64_t end = size > UINT64_MAX - addr ? UINT64_MAX : addr + size;
    const uint64_t from = addr > v->img_span_max ? addr - v->img_span_max : 0;
    auto it = std::lower_bound(v->img_spans.begin(), v->img_spans.end(), from,
                               [](const Vk::ImgSpan &s, uint64_t a) { return s.addr < a; });
    for (; it != v->img_spans.end() && it->addr < end; ++it)
        if (addr < it->im->d.addr + it->im->d.size) f(it->im);
}

void vk_img_in_range(Vk *v, uint64_t addr, uint64_t size, std::vector<Img *> &out) {
    each_in_range(v, addr, size, [&](Img *im) { out.push_back(im); });
}

// The levels of im (bits) whose bytes in some layer meet [addr, addr + size)
static uint32_t levels_in(const Img *im, uint64_t addr, uint64_t size) {
    const uint32_t levels = im->d.levels ? im->d.levels : 1;
    const uint32_t nlayer = im->d.target == 2 ? 1 : im->layers;
    uint32_t bits = 0;
    for (uint32_t l = 0; l < levels && l < 32; l++) {
        LevelLayout L;
        if (!level_layout(&im->d, l, &L)) return bits | ~0u << l;   // (unknown: the rest)
        for (uint32_t layer = 0; layer < nlayer; layer++) {
            const uint64_t a = im->d.addr + (uint64_t)layer * im->d.layer_size + L.offset;
            if (a < addr + size && addr < a + L.size) {
                bits |= 1u << l;
                break;
            }
        }
    }
    return bits;
}

// The images over [addr, addr + size): uploaded again. Through the address index, not every image: the upload asks
// this for each run of written pages of every pool before every submit (a scan of all images was 4% of the render
// thread with a few thousand of them)
void vk_img_mark_written(Vk *v, uint64_t addr, uint64_t size, int host) {
    UploadTiming timing(UD_MARK);
    each_in_range(v, addr, size, [&](Img *im) {
        if (host || !im->gpu_written) {   // (every level)
            if (im->dirty == 1) im->dirty_levels = 0;
            else if (!im->dirty) im->dirty = 1, im->dirty_levels = 0;
            return;
        }
        // A GPU-written image: the pages the tracking reports may be the GPU's own bytes copied back (a write-back),
        // so its GPU levels stay. Its other levels are the storage's: Unreal's mip streaming copies a texture's old
        // mips into the new one on the GPU and writes the new top level with the CPU, which stayed unseen (Orbitals'
        // faces and signs drew garbled blocks)
        const uint32_t cpu = levels_in(im, addr, size) & ~im->gpu_levels;
        if (!cpu || im->dirty == 2 || (im->dirty == 1 && !im->dirty_levels)) return;
        if (!im->dirty) im->dirty = 1, im->dirty_levels = 0;
        im->dirty_levels |= cpu;
    });
}

static void barrier_img(Vk *v, VkCommandBuffer cb, Img *im, VkImageLayout from) {
    VkImageMemoryBarrier2 ib = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2, nullptr, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT, from, VK_IMAGE_LAYOUT_GENERAL,
                                VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, im->img,
                                {im->aspects, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS}};
    vk_initial_layout(v, cb, ib);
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
    if (v->cfg->cache_dir && *v->cfg->cache_dir && !v->cfg->no_astc_cache) {
        v->astc_cache = std::string(v->cfg->cache_dir) + "/astc";
        plat_file_mkdir_p(v->astc_cache.c_str());
        vk_log(v, "core: transcoded ASTC levels are cached in %s", v->astc_cache.c_str());
    }
    vk_log(v, "core: ASTC textures are decoded to RGBA8 on upload (gfx/post transcoder)");
    return t;
}

void vk_img_transcoder_destroy(Vk *v) {
    vk_img_astc_poll(v, 1);
    if (v->astc_images[0] + v->astc_images[1])
        vk_log(v, "core: ASTC images: %llu as RGBA8 (%.1f MB), %llu as BC (%.1f MB)", (unsigned long long)v->astc_images[0],
               v->astc_bytes[0] / 1048576.0, (unsigned long long)v->astc_images[1], v->astc_bytes[1] / 1048576.0);
    vk_astc_destroy((AstcTranscoder *)v->transcoder);
    if (v->astc_bc) vkDestroyBuffer(v->dev, v->astc_bc, nullptr), vk_free(v, &v->astc_bc_a);
    v->astc_bc = VK_NULL_HANDLE, v->astc_bc_size = 0;
    if (v->astc_out) vkDestroyBuffer(v->dev, v->astc_out, nullptr), vk_free(v, &v->astc_out_a);
    v->transcoder = nullptr, v->astc_out = VK_NULL_HANDLE, v->astc_out_size = 0;
}

// A device buffer of at least need bytes (grown: defer destruction of the old buffer until the current batch's fence
// completes, because earlier commands in the currently-recording command buffer may still reference it).
static int ensure_buf(Vk *v, VkBuffer *b, Alloc *a, uint64_t *size, uint64_t need, VkBufferUsageFlags usage) {
    if (need <= *size) return 1;
    VkBuffer old_b = *b;
    Alloc old_a = *a;
    uint64_t s = need < (16ull << 20) ? 16ull << 20 : (need + 0xfffff) & ~0xfffffull;
    Alloc na = {};
    VkBuffer nb = vk_buffer(v, s, usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &na);
    if (!nb) return 0;
    if (old_b) {
        if (v->cur_frame >= 0 && v->cur_frame < Vk::NBATCH) {
            v->frames[v->cur_frame].retired.push_back({old_b, old_a});
        } else {
            vk_idle(v, "image_destroy_current");
            vkDestroyBuffer(v->dev, old_b, nullptr), vk_free(v, &old_a);
        }
    }
    *b = nb, *a = na, *size = s;
    return 1;
}

// The disk cache of transcoded levels (CgCoreConfig.cache_dir, no_astc_cache): <cache_dir>/astc/<key>.bin holds a
// level's RGBA8 texels or BC blocks as the transcoder made them; the key hashes the level's ASTC bytes as the guest
// keeps them (all its layers), its size, block size, GOB order, sRGB, the output and the transcoder's version (its
// shaders), so a changed texture or a changed transcoder misses. Written when the GPU is done (vk_img_astc_poll).
static std::string astc_key(Vk *v, const Img *im, uint32_t level, const LevelLayout &L, uint32_t nlayer) {
    uint64_t h1 = 0xcbf29ce484222325ull, h2 = 0x84222325cbf29ce4ull;
    auto mix = [&](uint64_t x) {
        for (int i = 0; i < 8; i++, x >>= 8) h1 = (h1 ^ (x & 0xff)) * 0x100000001b3ull, h2 = (h2 ^ (x & 0xff)) * 0x1000193ull;
    };
    const uint8_t *base = vk_encode_bytes(v, im->d.addr, im->d.size);
    for (uint32_t layer = 0; layer < nlayer; layer++) {
        const uint8_t *p = base + (uint64_t)layer * im->d.layer_size + L.offset;
        for (uint64_t k = 0; k < L.size / 8; k++) {
            uint64_t block;
            memcpy(&block, p + k * sizeof block, sizeof block);
            h1 = (h1 ^ block) * 0x100000001b3ull;
            h2 = (h2 ^ (block >> 7)) * 0x9e3779b97f4a7c15ull;
        }
    }
    mix(im->d.format), mix(im->d.width), mix(im->d.height), mix(level), mix(nlayer), mix(im->d.tile_h);
    if (im->d.gob_order) mix(0x60b0000ull | im->d.gob_order);   // (only then: the Tegra X1 order keeps its old keys)
    mix(vk_astc_version());
    // <content and transcoder>-<w>x<h>x<layers>-<rgba8|bc3|bc7>: one texture's outputs side by side (their cost compared)
    char name[96];
    snprintf(name, sizeof name, "/%016llx%016llx-%ux%ux%u-%s.bin", (unsigned long long)h1, (unsigned long long)h2,
             mip_w(im->d.width, level), mip_w(im->d.height, level), nlayer,
             im->astc_bc == 7 ? "bc7" : im->astc_bc == 3 ? "bc3" : "rgba8");
    return v->astc_cache + name;
}

// Writes the levels whose transcode the GPU has finished into the cache (all of them with wait)
void vk_img_astc_poll(Vk *v, int wait) {
    if (v->astc_writes.empty()) return;
    WaitTiming timing("astc_cache_poll");
    uint64_t done = 0;
    vk_timeline_poll(v->dev, v->timeline, &done);
    size_t k = 0;
    for (size_t i = 0; i < v->astc_writes.size(); i++) {
        Vk::AstcWrite &w = v->astc_writes[i];
        if (!wait && w.fence > done) {
            v->astc_writes[k++] = w;
            continue;
        }
        const bool ready = w.fence <= done || vk_wait(v, w.fence, "astc_cache_read", done) == VK_SUCCESS;
        if (ready && !vk_submit_part_failed(v, w.fence, w.seq)) {
            std::string tmp = w.path + ".tmp";
            if (FILE *f = fopen(tmp.c_str(), "wb")) {
                size_t n = fwrite(w.a.map, 1, w.bytes, f);
                fclose(f);
                if (n == w.bytes) rename(tmp.c_str(), w.path.c_str());
                else remove(tmp.c_str());
            }
        }
        vkDestroyBuffer(v->dev, w.buf, nullptr), vk_free(v, &w.a);
    }
    v->astc_writes.resize(k);
}

// One level's ASTC blocks (at staging offset so, tight rows of blocks) into the image: from the disk cache, or decoded
// (into astc_out) and, for a BC image, re-encoded (into astc_bc), then copied into the image
static int upload_astc(Vk *v, VkCommandBuffer cb, Img *im, uint32_t level, uint32_t nlayer, uint64_t so, uint64_t bytes,
                       const LevelLayout &L) {
    uint64_t t0 = plat_now_ns();
    AstcTranscoder *t = transcoder(v);
    if (!t) return 0;
    uint32_t w = mip_w(im->d.width, level), h = mip_w(im->d.height, level);
    uint64_t rgba = (uint64_t)w * h * nlayer * 4, bc = (uint64_t)((w + 3) / 4) * ((h + 3) / 4) * 16 * nlayer;
    uint64_t out = im->astc_bc ? bc : rgba;
    uint32_t row = im->astc_bc ? (w + 3) & ~3u : w, rows = im->astc_bc ? (h + 3) & ~3u : h;
    VkBufferImageCopy c = {0, row, rows, {im->aspects, level, 0, nlayer}, {0, 0, 0}, {w, h, 1}};
    std::string path;
    if (!v->astc_cache.empty()) {
        path = astc_key(v, im, level, L, nlayer);
        if (FILE *f = fopen(path.c_str(), "rb")) {   // a hit: the cached bytes through the staging ring
            uint64_t o;
            uint8_t *dst = vk_staging(v, out, &o, SM_STAGE_ASTC);
            size_t n = dst ? fread(dst, 1, out, f) : 0;
            int extra = fgetc(f) != EOF;
            fclose(f);
            if (n == out && !extra) {
                c.bufferOffset = o;
                vkCmdCopyBufferToImage(cb, v->staging, im->img, VK_IMAGE_LAYOUT_GENERAL, 1, &c);
                v->batch->astc_uploads++, v->batch->astc_cache_hits++, v->batch->astc_bc_uploads += im->astc_bc != 0;
                v->batch->astc_upload_ns += plat_now_ns() - t0;
                return 1;
            }
        }
    }
    if (!ensure_buf(v, &v->astc_out, &v->astc_out_a, &v->astc_out_size, rgba,
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT))
        return 0;
    if (im->astc_bc && !ensure_buf(v, &v->astc_bc, &v->astc_bc_a, &v->astc_bc_size, bc,
                                   VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT))
        return 0;
    vk_barrier_all(cb);   // the staging writes (host) and the last reads of the scratch buffers
    VkBuffer res = im->astc_bc ? v->astc_bc : v->astc_out;
    int ok = im->astc_bc
                 ? vk_astc_to_bc(t, cb, v->staging, so, bytes, v->astc_out, rgba, v->astc_bc, bc, w, h, nlayer, im->astc_bw,
                                 im->astc_bh, im->astc_srgb, im->astc_bc)
                 : vk_astc_decode(t, cb, v->staging, so, bytes, v->astc_out, rgba, w, h, nlayer, im->astc_bw, im->astc_bh,
                                  im->astc_srgb);
    if (!ok) return 0;
    vk_barrier_all(cb);
    vkCmdCopyBufferToImage(cb, res, im->img, VK_IMAGE_LAYOUT_GENERAL, 1, &c);
    if (!path.empty()) {   // the result back to a host buffer, written to the cache once the batch is done
        Vk::AstcWrite wr = {VK_NULL_HANDLE, {}, out, v->batch->fence, v->seq_submitted + 1, path};
        wr.buf = vk_buffer(v, out, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                           VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, &wr.a);
        if (wr.buf) {
            VkBufferCopy bc2 = {0, 0, out};
            vkCmdCopyBuffer(cb, res, wr.buf, 1, &bc2);
            v->astc_writes.push_back(wr);
            v->batch->astc_cache_misses++;
        }
    }
    v->batch->astc_uploads++, v->batch->astc_bc_uploads += im->astc_bc != 0;
    v->batch->astc_upload_ns += plat_now_ns() - t0;
    return 1;
}

// Outside any pass: a new image gets its layout; a written one its texels from its storage
void vk_img_prepare(Vk *v, VkCommandBuffer cb, Img *im) {
    if (!im->dirty) return;
    if (im->dirty == 2) barrier_img(v, cb, im, VK_IMAGE_LAYOUT_UNDEFINED);
    const PoolBuf *p = vk_mem_find(v, im->d.addr, im->d.size);
    int color = im->aspects == VK_IMAGE_ASPECT_COLOR_BIT;
    if (!p || !p->cpu_visible || !color) {
        if (im->dirty == 2 && color) {   // GPU-only storage: no texels to take; start cleared
            VkClearColorValue z = {};
            VkImageSubresourceRange all = {im->aspects, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS};
            vkCmdClearColorImage(cb, im->img, VK_IMAGE_LAYOUT_GENERAL, &z, 1, &all);
        } else if (im->dirty == 2) {   // depth and stencil: zero too, as the console's new memory reads (a GEQUAL
                                       // test against a depth target the game never clears passes)
            VkClearDepthStencilValue z = {0.0f, 0};
            VkImageSubresourceRange all = {im->aspects, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS};
            vkCmdClearDepthStencilImage(cb, im->img, VK_IMAGE_LAYOUT_GENERAL, &z, 1, &all);
        }
        im->dirty = 0;
        vk_barrier_all(cb);
        return;
    }
    const uint8_t *base = vk_encode_bytes(v, im->d.addr, im->d.size);
    uint32_t levels = im->d.levels ? im->d.levels : 1;
    int is3d = im->d.target == 2;
    uint64_t bytes = 0;
    const uint32_t only = im->dirty == 1 ? im->dirty_levels : 0;   // (0: every level)
    for (uint32_t l = 0; l < levels; l++) {
        if (only && (l > 31 || !(only >> l & 1))) continue;
        LevelLayout L;
        if (!level_layout(&im->d, l, &L)) break;
        uint32_t nlayer = is3d ? 1 : im->layers, nz = is3d ? L.d : 1;
        uint64_t slice = (uint64_t)L.row_bytes * L.h, need = slice * nz * nlayer, so;
        uint8_t *dst = vk_staging(v, need, &so, SM_STAGE_TEXTURE);
        if (!dst) break;
        for (uint32_t layer = 0; layer < nlayer; layer++)
            deswizzle(&im->d, L, base + (uint64_t)layer * im->d.layer_size + L.offset, 0, nz,
                      dst + slice * nz * layer, L.row_bytes, slice);
        FormatInfo f = format_info(im->d.format);
        int is1d = im->d.target == 0 || im->d.target == 3;
        if (im->astc_bw) {   // decoded to RGBA8 on the GPU
            upload_astc(v, cb, im, l, nlayer, so, need, L);
            bytes += need;
            continue;
        }
        VkBufferImageCopy c = {so, L.w * f.bw, L.h * f.bh, {im->aspects, l, 0, nlayer}, {0, 0, 0},
                               {mip_w(im->d.width, l), is1d ? 1 : mip_w(im->d.height, l), is3d ? L.d : 1}};
        vkCmdCopyBufferToImage(cb, v->staging, im->img, VK_IMAGE_LAYOUT_GENERAL, 1, &c);
        bytes += need;
    }
    if (v->trace_loss) v->recording.textures++;
    v->batch->texture_uploads++;
    v->batch->texture_upload_bytes += bytes;
    im->dirty = 0, im->dirty_levels = 0;
    vk_barrier_all(cb);
}

uint32_t vk_img_view_layers(const Img *im, const CgView *view, int attachment) {
    uint32_t levels = im->d.levels ? im->d.levels : 1;
    uint32_t base_level = !view ? 0 : view->base_level < levels ? view->base_level : levels - 1;
    int is3d = im->d.target == 2;
    uint32_t avail = is3d && attachment == 1 ? mip_w(im->d.depth ? im->d.depth : 1, base_level) : im->layers;
    uint32_t base_layer = !view ? 0 : view->base_layer < avail ? view->base_layer : avail - 1;
    uint32_t na = view && view->layers ? view->layers : avail - base_layer;
    if (na > avail - base_layer) na = avail - base_layer;
    return na ? na : 1;
}

// attachment: 1 a render target's view (one level, 2D or 2D array), 2 a storage image's (one level, no swizzle; none
// for a format without storage), 0 a sampled one
VkImageView vk_img_view(Vk *v, Img *im, const CgView *view, int attachment) {
    if (attachment == 2 && !im->storage) return VK_NULL_HANDLE;
    CgView vw;
    memset(&vw, 0, sizeof vw);
    if (view) {
        vw = *view;
        vw.pad_[0] = vw.pad_[1] = 0;
    } else {
        vw.target = 0xff;
    }
    uint64_t k = fnv(&vw, sizeof vw, (uint64_t)attachment + 1);
    auto it = im->views.find(k);
    if (it != im->views.end()) return it->second;
    uint32_t target = vw.target != 0xff ? vw.target : im->d.target;
    uint32_t levels = im->d.levels ? im->d.levels : 1;
    uint32_t base_level = vw.base_level < levels ? vw.base_level : levels - 1;
    uint32_t nl = vw.levels ? vw.levels : levels - base_level;
    if (nl > levels - base_level) nl = levels - base_level;
    if (attachment) nl = 1;
    int is3d = im->d.target == 2;
    uint32_t avail_layers = is3d && attachment == 1 ? mip_w(im->d.depth ? im->d.depth : 1, base_level) : im->layers;
    uint32_t base_layer = vw.base_layer < avail_layers ? vw.base_layer : avail_layers - 1;
    uint32_t na = vk_img_view_layers(im, &vw, attachment);
    VkImageViewCreateInfo ci = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    ci.image = im->img;
    ci.viewType = attachment == 1 ? (na > 1 ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D) : view_type(target, na);
    ci.format = vw.format ? vk_format_dev(v, vw.format) : im->fmt;
    if (ci.format == VK_FORMAT_UNDEFINED || im->astc_bw) ci.format = im->fmt;   // (ASTC kept as RGBA8: its format)
    if (attachment == 2) {   // (a storage view: the view's format only when it can be one)
        VkFormatProperties fp;
        vkGetPhysicalDeviceFormatProperties(v->pd, ci.format, &fp);
        if (!(fp.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT)) ci.format = im->fmt;
    }
    static const VkComponentSwizzle sw[6] = {VK_COMPONENT_SWIZZLE_ZERO, VK_COMPONENT_SWIZZLE_ONE, VK_COMPONENT_SWIZZLE_R,
                                             VK_COMPONENT_SWIZZLE_G, VK_COMPONENT_SWIZZLE_B, VK_COMPONENT_SWIZZLE_A};
    int ident = !vw.swizzle[0] && !vw.swizzle[1] && !vw.swizzle[2] && !vw.swizzle[3];
    if (attachment != 1 && attachment != 2 && !ident)
        ci.components = {sw[vw.swizzle[0] % 6], sw[vw.swizzle[1] % 6], sw[vw.swizzle[2] % 6], sw[vw.swizzle[3] % 6]};
    uint32_t f = vw.format ? vw.format : im->d.format;
    if (attachment != 1 && attachment != 2 && (f == 0x6d || f == 0x71 || f == 0x76 || f == 0x37 || f == 0x99 || f == 0x9b))   // RGBX: alpha one
        ci.components.a = VK_COMPONENT_SWIZZLE_ONE;
    VkImageAspectFlags asp = im->aspects;
    if (!attachment && asp == (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT))
        asp = vw.ds_mode == 1 ? VK_IMAGE_ASPECT_STENCIL_BIT : VK_IMAGE_ASPECT_DEPTH_BIT;
    ci.subresourceRange = {asp, base_level, nl, is3d && attachment != 1 ? 0u : base_layer, is3d && attachment != 1 ? 1u : na};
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
    ci.anisotropyEnable = v->has_anisotropy && s->max_anisotropy > 1 ? VK_TRUE : VK_FALSE;
    float max_a = v->props.limits.maxSamplerAnisotropy;
    if (max_a < 1.0f) max_a = 1.0f;
    float a = s->max_anisotropy < 1.0f ? 1.0f : s->max_anisotropy;
    if (a > max_a) a = max_a;
    if (a > 16.0f) a = 16.0f;
    ci.maxAnisotropy = a;
    ci.compareEnable = s->compare_mode ? VK_TRUE : VK_FALSE;
    ci.compareOp = s->compare_func >= 1 && s->compare_func <= 8 ? (VkCompareOp)(s->compare_func - 1) : VK_COMPARE_OP_ALWAYS;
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
    if (im->astc_bw) return 0;   // transcoded ASTC is stored as RGBA8/BC on the GPU, not raw ASTC blocks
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
    vk_wait_all(v, "image_readback");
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
        for (uint64_t y = 0; y < bh; y++) {
            uint8_t *out = dst + z * img + y * row;
            const int token = plat_mirror_prewrite(out, tight);
            memcpy(out, s + (z * bh + y) * tight, tight);
            plat_mirror_native_end(token, out, tight);
        }
    vkDestroyBuffer(v->dev, b, nullptr);
    vk_free(v, &a);
    return 1;
}

// The 1 MiB granules [a, a + n) covers, in bits
static void wb_set(uint64_t *bits, uint64_t a, uint64_t n) {
    if (!n || a >= Vk::WB_LIMIT) return;
    const uint64_t e = a + n > Vk::WB_LIMIT || a + n < a ? Vk::WB_LIMIT : a + n;
    for (uint64_t g = a >> Vk::WB_SHIFT; g <= (e - 1) >> Vk::WB_SHIFT; g++) bits[g / 64] |= 1ull << (g % 64);
}

static bool wb_eligible(Vk *v, const CgImage &img) {
    if (!img.size || img.addr >= Vk::WB_LIMIT) return false;
    const PoolBuf *p = vk_mem_find(v, img.addr, img.size);
    return p && p->cpu_visible && !p->no_cpu_write;
}

static void wb_bit_set(Vk *v, uint64_t g) {
    const uint64_t bit = 1ull << (g % 64);
    if (!(__atomic_load_n(v->wb_bits + g / 64, __ATOMIC_RELAXED) & bit))
        __atomic_fetch_or(v->wb_bits + g / 64, bit, __ATOMIC_RELEASE);
}

static void wb_bit_clear(Vk *v, uint64_t g) {
    __atomic_fetch_and(v->wb_bits + g / 64, ~(1ull << (g % 64)), __ATOMIC_RELEASE);
}

static void wb_refresh_any(Vk *v) {
    __atomic_store_n(&v->wb_any, !v->wb_refs.empty() || !v->wb_hints.empty(), __ATOMIC_RELEASE);
}

static void wb_ref_image(Vk *v, Img *im, bool mark) {
    if (im->wb_indexed == mark) return;
    const uint64_t end = im->d.addr + std::min(im->d.size, Vk::WB_LIMIT - im->d.addr);
    for (uint64_t g = im->d.addr >> Vk::WB_SHIFT; g <= (end - 1) >> Vk::WB_SHIFT; ++g) {
        if (mark) {
            if (++v->wb_refs[g] == 1) wb_bit_set(v, g);
        } else {
            auto it = v->wb_refs.find(g);
            if (--it->second == 0) {
                v->wb_refs.erase(it);
                if (!v->wb_hints.count(g)) wb_bit_clear(v, g);
            }
        }
    }
    im->wb_indexed = mark;
    wb_refresh_any(v);
}

void vk_img_write_back_add(Vk *v, Img *im) {
    im->wb_stale = 1;
    if (!v->incremental_writeback || im->aspects != VK_IMAGE_ASPECT_COLOR_BIT ||
        !im->d.size || im->d.addr >= Vk::WB_LIMIT) return;
    v->wb_stale_images.emplace(im->d.addr, im);
    wb_ref_image(v, im, wb_eligible(v, im->d));
}

void vk_img_write_back_forget(Vk *v, Img *im) {
    if (v->incremental_writeback && im->wb_stale && im->aspects == VK_IMAGE_ASPECT_COLOR_BIT) {
        wb_ref_image(v, im, false);
        const auto [first, last] = v->wb_stale_images.equal_range(im->d.addr);
        for (auto it = first; it != last; ++it) {
            if (it->second == im) {
                v->wb_stale_images.erase(it);
                break;
            }
        }
    }
    im->wb_stale = 0;
}

void vk_img_write_back_pools_changed(Vk *v, uint64_t lo, uint64_t hi) {
    if (!v->incremental_writeback) return;
    for (auto it = v->wb_stale_images.lower_bound(lo); it != v->wb_stale_images.end() && it->first < hi; ++it)
        wb_ref_image(v, it->second, wb_eligible(v, it->second->d));
}

void vk_img_write_back_hint(Vk *v, const CgImage &img) {
    if (vk_aspects(img.format) != VK_IMAGE_ASPECT_COLOR_BIT || !wb_eligible(v, img)) return;
    const uint64_t end = img.addr + std::min(img.size, Vk::WB_LIMIT - img.addr);
    for (uint64_t g = img.addr >> Vk::WB_SHIFT; g <= (end - 1) >> Vk::WB_SHIFT; g++) {
        if (v->incremental_writeback) v->wb_hints.insert(g);
        wb_bit_set(v, g);
    }
    __atomic_store_n(&v->wb_any, 1, __ATOMIC_RELEASE);
}

// Before a batch is submitted: where a stale image (one this batch or an earlier one drew, not copied back yet) lies.
// The next map is built aside and stored a word at a time, so a reader never sees a word cleared that stays set.
void vk_img_write_back_mark(Vk *v) {
    WaitTiming timing("image_writeback_marks");
    if (v->incremental_writeback) {
        if (v->wb_hints.empty()) return;
        for (uint64_t g : v->wb_hints)
            if (!v->wb_refs.count(g)) wb_bit_clear(v, g);
        v->wb_hints.clear();
        wb_refresh_any(v);
        return;
    }
    memset(v->wb_next, 0, sizeof v->wb_next);
    int any = 0;
    for (auto &kv : v->imgs) {
        const Img *im = kv.second;
        if (!im->wb_stale || im->aspects != VK_IMAGE_ASPECT_COLOR_BIT) continue;
        // (not in a pool the guest does not access, NVN CPU_NO_ACCESS: no CPU read there needs the GPU's texels, and
        // marking its 1 MiB granules made every guest memcpy near one, Orbitals' audio threads' too, take the submit
        // lock and wait out a whole batch's recording)
        const PoolBuf *p = vk_mem_find(v, im->d.addr, im->d.size);
        if (p && p->cpu_visible && !p->no_cpu_write) wb_set(v->wb_next, im->d.addr, im->d.size), any = 1;
    }
    if (!any && !__atomic_load_n(&v->wb_any, __ATOMIC_RELAXED)) return;
    for (size_t i = 0; i < sizeof v->wb_bits / sizeof v->wb_bits[0]; i++)
        if (__atomic_load_n(&v->wb_bits[i], __ATOMIC_RELAXED) != v->wb_next[i])
            __atomic_store_n(&v->wb_bits[i], v->wb_next[i], __ATOMIC_RELEASE);
    __atomic_store_n(&v->wb_any, any, __ATOMIC_RELEASE);
}

int vk_may_write_back(const Vk *v, uint64_t addr, uint64_t size) {
    if (!size || addr >= Vk::WB_LIMIT || !__atomic_load_n(&v->wb_any, __ATOMIC_ACQUIRE)) return 0;
    const uint64_t e = addr + size > Vk::WB_LIMIT || addr + size < addr ? Vk::WB_LIMIT : addr + size;
    for (uint64_t g = addr >> Vk::WB_SHIFT; g <= (e - 1) >> Vk::WB_SHIFT; g++)
        if (__atomic_load_n(&v->wb_bits[g / 64], __ATOMIC_ACQUIRE) >> (g % 64) & 1) return 1;
    return 0;
}

// The CPU reads [addr, addr + size): every stale colour image there is copied into its storage, after the batch that
// last drew it (not the whole queue), and is not stale any more. An image whose storage the CPU wrote since keeps the
// CPU's bytes, which are newer (the earlier Orbitals port's vk_be_guest_read: TotK reused a grass map's storage for new
// data and memcpy'd that on; copying the old image back first handed the copy stale bytes).
void vk_img_write_back(Vk *v, uint64_t addr, uint64_t size) {
    std::vector<Img *> todo;
    uint64_t fence = 0;
    for (auto &kv : v->imgs) {
        Img *im = kv.second;
        if (!im->wb_stale || im->aspects != VK_IMAGE_ASPECT_COLOR_BIT) continue;
        if (!(addr < im->d.addr + im->d.size && im->d.addr < addr + size)) continue;
        if (im->dirty && !im->dirty_levels) {   // (the CPU wrote the storage after the GPU drew: its bytes are the newest)
            vk_img_write_back_forget(v, im);
            continue;
        }
        const PoolBuf *p = vk_mem_find(v, im->d.addr, im->d.size);
        FormatInfo f = format_info(im->d.format);
        if (!p || !p->cpu_visible || p->no_cpu_write || !f.bpb || f.bw != 1) continue;
        todo.push_back(im);
        if (im->wb_fence > fence) fence = im->wb_fence;
    }
    if (todo.empty()) return;
    vk_wait(v, fence, "image_writeback");   // the newest batch that drew one of them
    std::vector<uint8_t> tmp;
    for (Img *im : todo) {
        FormatInfo f = format_info(im->d.format);
        int is3d = im->d.target == 2, ok = 1;
        for (uint32_t l = 0; l < (im->d.levels ? im->d.levels : 1) && ok; l++) {
            if (l < 32 && !(im->gpu_levels >> l & 1)) continue;   // (a level the GPU never wrote is the storage's)
            LevelLayout L;
            if (!level_layout(&im->d, l, &L)) break;
            uint32_t nz = is3d ? L.d : im->layers;
            uint64_t row = (uint64_t)L.w * f.bpb, slice = row * L.h;
            tmp.resize(slice * nz);
            CgView vw;
            memset(&vw, 0, sizeof vw);
            vw.base_level = (uint16_t)l, vw.target = 0xff;
            CgRegion r = {0, 0, 0, (int)L.w, (int)L.h, (int)nz};
            if (!vk_img_read(v, &im->d, &vw, &r, tmp.data(), row, slice)) ok = 0;
            else ok = image_writeback_texels((uint8_t *)(uintptr_t)im->d.addr, &im->d, &vw, &r, tmp.data(), row, slice);
        }
        if (ok) vk_img_write_back_forget(v, im);
    }
}

// The levels of an image (bits) whose texels cg_core_gpu_images gives and cg_core_restore_image takes, and their
// bytes; 0 for an image they leave out
// Depth and stencil images: each aspect's texels as the device copies them (depth: 2 bytes for D16, 4 for the others;
// stencil: 1), depth first, level by level
static uint32_t ds_bytes(const Img *im, VkImageAspectFlagBits a) {
    if (a == VK_IMAGE_ASPECT_STENCIL_BIT) return 1;
    return im->fmt == VK_FORMAT_D16_UNORM || im->fmt == VK_FORMAT_D16_UNORM_S8_UINT ? 2 : 4;
}
static const VkImageAspectFlagBits DS_ASPECTS[2] = {VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_ASPECT_STENCIL_BIT};

static uint32_t snap_levels(const Img *im, uint32_t want, uint64_t *bytes) {
    const CgImage &d = im->d;
    FormatInfo f = format_info(d.format);
    const int color = im->aspects == VK_IMAGE_ASPECT_COLOR_BIT;
    *bytes = 0;
    if (im->astc_bw || d.samples > 1 || (color && !f.bpb) || d.target == 0 || d.target == 3) return 0;
    uint32_t levels = d.levels ? d.levels : 1, bits = 0;
    for (uint32_t l = 0; l < levels && l < 32; l++) {
        if (!(want >> l & 1)) continue;
        LevelLayout L;
        if (!level_layout(&d, l, &L)) break;
        const uint64_t nz = d.target == 2 ? L.d : im->layers;
        if (color) *bytes += (uint64_t)L.w * f.bpb * L.h * nz;
        else
            for (VkImageAspectFlagBits a : DS_ASPECTS)
                if (im->aspects & a) *bytes += (uint64_t)mip_w(d.width, l) * mip_w(d.height, l) * nz * ds_bytes(im, a);
        bits |= 1u << l;
    }
    return bits;
}

// The depth and stencil texels of levels (bits) between im and a buffer (to_image: into the image), on a command
// buffer of their own, the GPU idle before
static void ds_copy(Vk *v, Img *im, uint32_t levels, VkBuffer b, int to_image) {
    VkCommandPool pool;
    VkCommandBuffer cb = vk_once_begin(v, &pool);
    if (to_image && im->dirty == 2) barrier_img(v, cb, im, VK_IMAGE_LAYOUT_UNDEFINED);
    else vk_barrier_all(cb);
    const int is3d = im->d.target == 2;
    uint64_t at = 0;
    for (uint32_t l = 0; l < 32; l++) {
        if (!(levels >> l & 1)) continue;
        LevelLayout L;
        level_layout(&im->d, l, &L);
        const uint32_t nz = is3d ? L.d : im->layers, w = mip_w(im->d.width, l), h = mip_w(im->d.height, l);
        for (VkImageAspectFlagBits a : DS_ASPECTS) {
            if (!(im->aspects & a)) continue;
            VkBufferImageCopy c = {at, 0, 0, {(VkImageAspectFlags)a, l, 0, is3d ? 1 : nz}, {0, 0, 0}, {w, h, is3d ? nz : 1}};
            if (to_image) vkCmdCopyBufferToImage(cb, b, im->img, VK_IMAGE_LAYOUT_GENERAL, 1, &c);
            else vkCmdCopyImageToBuffer(cb, im->img, VK_IMAGE_LAYOUT_GENERAL, b, 1, &c);
            at += (uint64_t)w * h * nz * ds_bytes(im, a);
        }
    }
    vk_barrier_all(cb);
    vk_once_end(v, pool, cb);
}

static int is_dummy_img(const Vk *v, const Img *im);

uint64_t vk_img_gpu_images(Vk *v, CgCoreImageFn fn, void *u, uint64_t *skipped) {
    vk_wait_all(v, "image_snapshot");
    std::vector<Img *> list;
    for (auto &kv : v->imgs)
        if (kv.second->gpu_written && !is_dummy_img(v, kv.second)) list.push_back(kv.second);
    uint64_t got = 0, skip = 0;
    std::vector<uint8_t> buf;
    for (Img *im : list) {
        uint64_t bytes;
        const uint32_t bits = snap_levels(im, im->gpu_levels, &bytes);
        if (!bits || im->dirty == 2) {
            skip++;
            continue;
        }
        if (im->aspects != VK_IMAGE_ASPECT_COLOR_BIT) {   // depth, stencil: through a host buffer
            Alloc a;
            VkBuffer b = vk_buffer(v, bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                   VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, &a);
            if (!b) {
                skip++;
                continue;
            }
            ds_copy(v, im, bits, b, 0);
            fn(u, &im->d, bits, (const uint8_t *)a.map, bytes);
            vkDestroyBuffer(v->dev, b, nullptr), vk_free(v, &a);
            got++;
            continue;
        }
        buf.resize(bytes);
        FormatInfo f = format_info(im->d.format);
        uint64_t at = 0;
        int ok = 1;
        for (uint32_t l = 0; l < 32 && ok; l++) {
            if (!(bits >> l & 1)) continue;
            LevelLayout L;
            level_layout(&im->d, l, &L);
            const uint32_t nz = im->d.target == 2 ? L.d : im->layers;
            const uint64_t row = (uint64_t)L.w * f.bpb, slice = row * L.h;
            CgView vw;
            memset(&vw, 0, sizeof vw);
            vw.base_level = (uint16_t)l, vw.target = 0xff;
            CgRegion r = {0, 0, 0, (int)mip_w(im->d.width, l), (int)mip_w(im->d.height, l), (int)nz};
            ok = vk_img_read(v, &im->d, &vw, &r, buf.data() + at, row, slice);
            at += slice * nz;
        }
        if (!ok) {
            skip++;
            continue;
        }
        fn(u, &im->d, bits, buf.data(), bytes);
        got++;
    }
    if (skipped) *skipped = skip;
    return got;
}

int vk_img_restore(Vk *v, const CgImage *d, uint32_t levels, const uint8_t *texels, uint64_t n) {
    Img *im = vk_img_get(v, d, 0);
    if (!im) return 0;
    uint64_t bytes;
    if (snap_levels(im, levels, &bytes) != levels || !levels || bytes != n) return 0;
    Alloc a;
    VkBuffer b = vk_buffer(v, n, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                           VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, &a);
    if (!b) return 0;
    memcpy(a.map, texels, n);
    vk_wait_all(v, "image_restore");
    if (im->aspects != VK_IMAGE_ASPECT_COLOR_BIT) {
        ds_copy(v, im, levels, b, 1);
        vkDestroyBuffer(v->dev, b, nullptr);
        vk_free(v, &a);
        im->dirty = 0, im->dirty_levels = 0;   // (depth and stencil are never taken from the storage)
        im->gpu_written = 1, im->gpu_levels |= levels;
        vk_img_write_back_forget(v, im);
        return 1;
    }
    VkCommandPool pool;
    VkCommandBuffer cb = vk_once_begin(v, &pool);
    if (im->dirty == 2) barrier_img(v, cb, im, VK_IMAGE_LAYOUT_UNDEFINED);
    else vk_barrier_all(cb);
    FormatInfo f = format_info(d->format);
    const int is3d = d->target == 2;
    uint64_t at = 0;
    for (uint32_t l = 0; l < 32; l++) {
        if (!(levels >> l & 1)) continue;
        LevelLayout L;
        level_layout(d, l, &L);
        const uint32_t nz = is3d ? L.d : im->layers;
        VkBufferImageCopy c = {at, L.w * f.bw, L.h * f.bh, {im->aspects, l, 0, is3d ? 1 : nz}, {0, 0, 0},
                               {mip_w(d->width, l), mip_w(d->height, l), is3d ? L.d : 1}};
        vkCmdCopyBufferToImage(cb, b, im->img, VK_IMAGE_LAYOUT_GENERAL, 1, &c);
        at += (uint64_t)L.w * f.bpb * L.h * nz;
    }
    vk_barrier_all(cb);
    vk_once_end(v, pool, cb);
    vkDestroyBuffer(v->dev, b, nullptr);
    vk_free(v, &a);
    // the other levels are the storage's (uploaded before use); the restored ones are the GPU's, and are not written
    // back over the storage (an image of a texture the game has let go may lie over memory it reused)
    const uint32_t all = (d->levels ? d->levels : 1) >= 32 ? ~0u : (1u << (d->levels ? d->levels : 1)) - 1;
    const uint32_t rest = all & ~levels;
    if (rest) im->dirty = 1, im->dirty_levels = rest;
    else im->dirty = 0, im->dirty_levels = 0;
    im->gpu_written = 1, im->gpu_levels |= levels;
    vk_img_write_back_forget(v, im);
    return 1;
}

void vk_img_storage_writes(Vk *v, const CgShaderReflection *r, int64_t (*handle)(void *u, const CgShaderResource &res, uint32_t k),
                           void *u) {
    if (!r) return;
    for (uint32_t i = 0; i < r->pooled_count; i++) {
        const CgShaderResource &res = r->pooled[i];
        if (res.kind != CG_SHADER_RES_IMAGE || !(res.flags & CG_SHADER_RES_WRITTEN)) continue;
        const uint32_t n = res.count ? res.count : 1;
        int any = n > 64;   // (a long array: any of them)
        for (uint32_t k = 0; k < n && !any; k++) {
            const int64_t h = handle(u, res, k);
            if (h < 0) {
                any = 1;
                break;
            }
            const uint32_t id = handle_tex((uint64_t)h);
            if (id < v->pool_img.size() && v->pool_img[id]) vk_img_gpu_wrote(v, v->pool_img[id]);
        }
        if (any) {   // the handle is not known on the CPU: every image a storage view of which the pools hold
            for (Img *im : v->pool_img)
                if (im && im->storage) vk_img_gpu_wrote(v, im);
            static int told;
            if (told++ < 4)
                vk_log(v, "core: a stage stores into a storage image whose handle (c%u+%#x) the CPU does not see: every "
                       "registered storage image taken as written by the GPU", res.bank, res.offset);
        }
    }
}

static int is_dummy_img(const Vk *v, const Img *im) {
    if (im == v->dummy) return 1;
    for (const Img *d : v->pool_dummy)
        if (im == d) return 1;
    return 0;
}

void vk_img_destroy(Vk *v, Img *im) {
    vk_img_write_back_forget(v, im);
    if (v->present_src == im->img && v->present_fence) {
        // Presentation reads the source in a separate submit after the guest batch.
        VkResult r = vkWaitForFences(v->dev, 1, &v->present_fence, VK_TRUE, UINT64_MAX);
        vk_device_lost(v, r);
        v->present_src = VK_NULL_HANDLE;
    }
    for (auto &vv : im->views) vkDestroyImageView(v->dev, vv.second, nullptr);
    vkDestroyImage(v->dev, im->img, nullptr);
    if (v->img_bytes >= im->a.size) v->img_bytes -= im->a.size;
    else v->img_bytes = 0;
    vk_free(v, &im->a);
    delete im;
    v->mem_free_gen++;   // (a pool or image that did not fit may now)
}

void vk_img_purge_range(Vk *v, uint64_t addr, uint64_t size, std::vector<Img *> *retired) {
    if (!size) return;
    const uint64_t end = size > UINT64_MAX - addr ? UINT64_MAX : addr + size;
    for (auto it = v->imgs.begin(); it != v->imgs.end(); ) {
        Img *im = it->second;
        const uint64_t iend = im->d.size > UINT64_MAX - im->d.addr ? UINT64_MAX : im->d.addr + im->d.size;
        if (!is_dummy_img(v, im) && im->d.addr < end && addr < iend) {
            if (retired) {
                vk_img_write_back_forget(v, im);
                retired->push_back(im);
            } else vk_img_destroy(v, im);
            it = v->imgs.erase(it);
            v->imgs_gen++;
        } else {
            ++it;
        }
    }
}

// Evict idle CPU-mirrored images (oldest last_frame first) until at least target_bytes are freed.
// Only images no descriptor-pool slot points to (pool_ref == 0) and the GPU never wrote: a registered texture is in
// use for as long as the guest keeps it registered (draws sample it through the pools without touching last_frame),
// and evicting one would leave its slots on the stand-in for good. Waits for in-flight GPU work only when there is
// something to evict (the candidates may be attachments or copy sources of submitted batches).
uint64_t vk_img_evict(Vk *v, uint64_t target_bytes, int aggressive) {
    if (!target_bytes) return 0;
    const uint64_t min_age = aggressive ? 1 : 60;
    std::vector<Img *> cands;
    for (auto &kv : v->imgs) {
        Img *im = kv.second;
        if (is_dummy_img(v, im) || im->gpu_written || im->pool_ref > 0) continue;
        if (v->frame_seq < im->last_frame || v->frame_seq - im->last_frame < min_age) continue;
        const PoolBuf *pb = vk_mem_find(v, im->d.addr, im->d.size);
        if (!pb || !pb->cpu_visible) continue;
        cands.push_back(im);
    }
    if (cands.empty()) return 0;
    vk_wait_all(v, "image_eviction");   // (the parts in flight of the batch being recorded too)
    std::sort(cands.begin(), cands.end(), [](const Img *a, const Img *b) { return a->last_frame < b->last_frame; });
    uint64_t freed = 0, count = 0;
    for (Img *im : cands) {
        if (freed >= target_bytes) break;
        const uint64_t sz = im->a.size;
        v->imgs.erase(im->key);
        v->imgs_gen++;
        vk_img_destroy(v, im);
        freed += sz, count++;
    }
    if (count) {
        v->img_evicted += count, v->img_evicted_bytes += freed;
        vk_log(v, "core: memory: evicted %llu idle images (%.1f MiB); now %.1f MiB images, %.1f MiB allocated (%llu allocs)",
               (unsigned long long)count, freed / 1048576.0, v->img_bytes / 1048576.0,
               v->mem_allocated / 1048576.0, (unsigned long long)v->mem_allocs);
    }
    return freed;
}

void vk_img_destroy_all(Vk *v) {
    for (auto &kv : v->imgs) vk_img_destroy(v, kv.second);
    v->imgs.clear();
    v->imgs_gen++;
    v->img_bytes = 0;
    for (auto &kv : v->samplers) vkDestroySampler(v->dev, kv.second, nullptr);
    v->samplers.clear();
}

}   // namespace cg
