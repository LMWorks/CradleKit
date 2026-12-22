// SPDX-License-Identifier: GPL-3.0-or-later
// Images, views and samplers of the Vulkan back end. An image is made the first time a batch uses a CgImage (by its
// key) and kept in GENERAL layout for its life (attachments, sampling and transfers alike; finer layouts are a later
// optimisation). Guest block-linear storage usually goes through CPU staging. Strict IMPORT can detile a pending
// GPU writer's storage directly into a transfer buffer, in queue order. Depth and stencil
// images are not uploaded (their packed console layouts are not decoded yet); images in GPU-only memory start cleared.
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <map>
#include <numeric>

#include "vk_int.h"
#include "vk_snapshot.h"
#include "vk_mirror_hash.h"
#include "vk_astc.h"
#include "shaders/import_detile_spv.h"
#include "shaders/import_retile_spv.h"

namespace cg {

void img_cache_layouts(const Img *im) {
    const uint32_t count = std::clamp(im->d.levels, 1u, 32u);
    std::unique_ptr<LevelLayout[]> table(new LevelLayout[count]);
    if (level_layouts(&im->d, count, table.get()))
        im->level_layout_cache = std::move(table);
    im->level_layout_count = count;
}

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

static bool pool_span_unshadowed(const Vk *v, const PoolBuf *p, uint64_t addr, uint64_t bytes) {
    const PoolBuf *next = p + 1;
    return next == v->pools.data() + v->pools.size() || bytes <= next->addr - addr;
}

template <class F> static bool each_pool_span(const Vk *v, uint64_t addr, uint64_t size, const F &fn) {
    const uint64_t end = addr + std::min(size, UINT64_MAX - addr);
    if (end == addr) return true;
    const PoolBuf *p = vk_mem_find(const_cast<Vk *>(v), addr, end - addr);
    if (p && pool_span_unshadowed(v, p, addr, end - addr)) return fn(addr, end - addr, p);

    // Match pool_locate: the last pool starting at or below the address hides earlier pools.
    const auto &pools = v->pools;
    auto next = std::upper_bound(pools.begin(), pools.end(), addr,
                                 [](uint64_t a, const PoolBuf &pool) { return a < pool.addr; });
    for (uint64_t a = addr; a < end;) {
        const uint64_t stop = next == pools.end() ? end : std::min(end, next->addr);
        p = next == pools.begin() ? nullptr : &*(next - 1);
        if (p && a - p->addr < p->size) {
            const uint64_t covered = std::min(stop - a, p->size - (a - p->addr));
            if (!fn(a, covered, p)) return false;
            if (covered < stop - a && !fn(a + covered, stop - a - covered, nullptr)) return false;
        } else if (!fn(a, stop - a, nullptr)) {
            return false;
        }
        a = stop;
        while (next != pools.end() && next->addr == a) ++next;
    }
    return true;
}

static void resolve_runs(Vk *v, Img *im) {
    auto &runs = *im->runs;
    runs.clear();
    for (uint64_t off = 0; off < im->d.size;) {
        uint64_t pa, n;
        if (v->virt->segment(im->d.addr + off, im->d.size - off, &pa, &n) != VirtMap::SEG_MAPPED || !n) {
            runs.clear();
            return;
        }
        each_pool_span(v, pa, n, [&](uint64_t sa, uint64_t sn, const PoolBuf *) {
            runs.push_back({off + (sa - pa), sa, sn});
            return true;
        });
        off += n;
    }
}

static bool write_owned_storage(Vk *v, std::vector<CgRange> ranges, bool collect = true, CgRange *owned = nullptr,
                                VkCommandBuffer gpu_cb = VK_NULL_HANDLE);

bool vk_img_remap(Vk *v, uint64_t addr, uint64_t size) {
    std::vector<CgRange> old;
    for (const auto &[key, im] : v->imgs) {
        if (!im->runs || !im->owned || im->owned->empty() || im->d.addr >= addr + size ||
            im->d.addr + im->d.size <= addr) continue;
        for (const auto &r : *im->runs) old.push_back({r.addr, r.size});
    }
    if (!write_owned_storage(v, std::move(old))) return false;
    for (const auto &[key, im] : v->imgs) {
        if (!im->runs || im->d.addr >= addr + size || im->d.addr + im->d.size <= addr) continue;
        vk_img_write_back_forget(v, im);
        resolve_runs(v, im);
        im->gpu_written = 0;
        im->gpu_levels = im->dirty_levels = im->uncertain_levels = im->raw_hash_valid = 0;
        im->refresh_causes = 0;
        im->dirty = 2;
        if (im->pool_ref) vk_pool_queue_dirty(v, im);
        ++v->imgs_gen;
    }
    return true;
}

// Physical storage is contiguous within a run. Split transfers walk the run list without a second image-sized copy.
template <class F> static bool image_storage(const Img *im, uint64_t off, uint64_t n, const F &fn) {
    if (off > im->d.size || n > im->d.size - off) return false;
    if (!im->runs) return fn(im->d.addr + off, n);
    const auto &runs = *im->runs;
    auto it = std::upper_bound(runs.begin(), runs.end(), off,
        [](uint64_t offset, const Img::Run &r) { return offset < r.offset + r.size; });
    for (; n && it != runs.end(); ++it) {
        const uint64_t skip = off - it->offset, take = std::min(n, it->size - skip);
        if (!fn(it->addr + skip, take)) return false;
        off += take;
        n -= take;
    }
    return !n;
}

static bool all_cpu_visible(const Vk *v, uint64_t addr, uint64_t size) {
    return each_pool_span(v, addr, size, [](uint64_t, uint64_t, const PoolBuf *p) {
        return p && p->cpu_visible;
    });
}

bool vk_img_has_any_guest_storage(const Vk *v, uint64_t addr, uint64_t size) {
    return !each_pool_span(v, addr, size, [](uint64_t, uint64_t, const PoolBuf *p) {
        return !p || !p->cpu_visible;
    });
}

template <class F>
static bool each_writable_span(const Vk *v, uint64_t addr, uint64_t size, bool clamp_wb, const F &fn) {
    return each_pool_span(v, addr, size, [&](uint64_t sa, uint64_t sn, const PoolBuf *p) {
        if (!p || !p->cpu_visible || p->no_cpu_write) return true;
        if (clamp_wb) {
            if (sa >= Vk::WB_LIMIT) return true;
            sn = std::min(sn, Vk::WB_LIMIT - sa);
        }
        return fn(sa, sn);
    });
}

static void img_track_unpinned(Vk *v, Img *im) {
    im->unpinned_idx = (int32_t)v->unpinned_imgs.size();
    v->unpinned_imgs.push_back(im);
}

static void img_untrack_unpinned(Vk *v, Img *im) {
    if (im->unpinned_idx < 0) return;
    auto &images = v->unpinned_imgs;
    Img *last = images.back();
    images[im->unpinned_idx] = last;
    last->unpinned_idx = im->unpinned_idx;
    images.pop_back();
    im->unpinned_idx = -1;
}

void vk_img_set_pool_ref(Vk *v, Img *im, int delta) {
    const bool was_pinned = im->pool_ref != 0;
    im->pool_ref += delta;
    if (!was_pinned && im->pool_ref) img_untrack_unpinned(v, im);
    else if (was_pinned && !im->pool_ref) img_track_unpinned(v, im);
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
    if (v->strict_import && v->virt && v->virt->has(d->addr)) {
        im->runs = std::make_unique<std::vector<Img::Run>>();
        resolve_runs(v, im);
    }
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
    if (v->strict_import && v->host.written) {
        vk_mem_import_drain_cpu(v);
        vk_img_collect_image_marks(v, im);
    }
    v->imgs[key] = im;
    img_track_unpinned(v, im);
    v->imgs_gen++;
    return im;
}

// The address index of imgs, rebuilt when an image came or went
static void spans_sync(Vk *v) {
    if (v->img_spans_gen == v->imgs_gen) return;
    v->img_spans.clear();
    v->img_run_spans.clear();
    v->img_span_max = 0;
    v->img_run_max = 0;
    for (auto &kv : v->imgs) {
        if (const auto &runs = kv.second->runs) {
            for (const Img::Run &r : *runs) {
                v->img_run_spans.push_back({&r, kv.second});
                v->img_run_max = std::max(v->img_run_max, r.size);
            }
            continue;
        }
        v->img_spans.push_back({kv.second->d.addr, kv.second});
        if (kv.second->d.size > v->img_span_max) v->img_span_max = kv.second->d.size;
    }
    std::sort(v->img_spans.begin(), v->img_spans.end(), [](const Vk::ImgSpan &a, const Vk::ImgSpan &b) { return a.addr < b.addr; });
    std::sort(v->img_run_spans.begin(), v->img_run_spans.end(),
              [](const Vk::ImgRunSpan &a, const Vk::ImgRunSpan &b) { return a.run->addr < b.run->addr; });
    v->img_spans_gen = v->imgs_gen;
}

template <class F> static void each_run_in_range(Vk *v, uint64_t addr, uint64_t end, const F &fn) {
    if (v->img_run_spans.empty()) return;
    const uint64_t from = addr > v->img_run_max ? addr - v->img_run_max : 0;
    auto it = std::lower_bound(v->img_run_spans.begin(), v->img_run_spans.end(), from,
                               [](const Vk::ImgRunSpan &s, uint64_t a) { return s.run->addr < a; });
    for (; it != v->img_run_spans.end() && it->run->addr < end; ++it) {
        const auto &r = *it->run;
        const uint64_t run_end = r.size > UINT64_MAX - r.addr ? UINT64_MAX : r.addr + r.size;
        const uint64_t a = std::max(addr, r.addr), e = std::min(end, run_end);
        if (a < e) fn(it->im, it->im->d.addr + r.offset + (a - r.addr), e - a, a, &r);
    }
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

void vk_img_collect_marks(Vk *v) {
    ImportFrameTimer collect(v->batch ? v->batch->import_time(IF_MARKS) : nullptr);
    ImportDetailScope timing(v->batch, IF_MARK_DETAIL);
    spans_sync(v);
    auto &ranges = v->img_mark_ranges;
    if (v->img_mark_gen != v->imgs_gen || v->img_mark_pool_gen != v->pool_generation) {
        ranges.clear();
        auto add = [&](uint64_t addr, uint64_t size) {
            each_writable_span(v, addr, size, false, [&](uint64_t sa, uint64_t sn) {
                const uint64_t first = sa & ~4095ull;
                const uint64_t end = sa + sn;
                const uint64_t rounded_end = end > UINT64_MAX - 4095 ? UINT64_MAX : (end + 4095) & ~4095ull;
                ranges.push_back({first, rounded_end - first});
                return true;
            });
        };
        for (const auto &span : v->img_spans) add(span.addr, span.im->d.size);
        for (const auto &span : v->img_run_spans) add(span.run->addr, span.run->size);
        std::sort(ranges.begin(), ranges.end(), [](const CgRange &a, const CgRange &b) { return a.addr < b.addr; });
        size_t count = 0;
        for (const auto r : ranges) {
            if (count && r.addr <= ranges[count - 1].addr + ranges[count - 1].size) {
                auto &last = ranges[count - 1];
                last.size = std::max(last.size, r.addr + r.size - last.addr);
            } else ranges[count++] = r;
        }
        ranges.resize(count);
        v->img_mark_gen = v->imgs_gen;
        v->img_mark_pool_gen = v->pool_generation;
    }
    if (v->batch) v->batch->import_count(IF_MARK_RANGES, ranges.size());
    for (const CgRange &r : ranges) vk_mem_collect_image_marks(v, r.addr, r.size);
}

void vk_img_collect_image_marks(Vk *v, const Img *im) {
    image_storage(im, 0, im->d.size, [&](uint64_t addr, uint64_t size) {
        return each_writable_span(v, addr, size, false, [&](uint64_t sa, uint64_t sn) {
            vk_mem_collect_image_marks(v, sa, sn);
            return true;
        });
    });
}

void vk_img_in_range(Vk *v, uint64_t addr, uint64_t size, std::vector<Img *> &out) {
    each_in_range(v, addr, size, [&](Img *im) { out.push_back(im); });
    each_run_in_range(v, addr, addr + size, [&](Img *im, uint64_t, uint64_t, uint64_t, const Img::Run *) {
        if (std::find(out.begin(), out.end(), im) == out.end()) out.push_back(im);
    });
}

// The levels of im (bits) whose bytes in some layer meet [addr, addr + size)
static uint32_t levels_in(const Img *im, uint64_t addr, uint64_t size) {
    const uint32_t levels = im->d.levels ? im->d.levels : 1;
    const uint32_t nlayer = im->d.target == 2 ? 1 : im->layers;
    uint32_t bits = 0;
    for (uint32_t l = 0; l < levels && l < 32; l++) {
        LevelLayout L;
        if (!img_level_layout(im, l, &L)) return bits | ~0u << l;   // (unknown: the rest)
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

static const Img::Owned *find_owned(const Img *im, uint32_t level, uint32_t layer) {
    if (!im->owned) return nullptr;
    for (const Img::Owned &s : *im->owned)
        if (s.level == level && s.layer == layer) return &s;
    return nullptr;
}

static bool owns_layer(const Img *im, uint32_t level, uint32_t layer) {
    return find_owned(im, level, layer) != nullptr;
}

bool vk_img_owns_all(const Img *im, uint32_t level, uint32_t first, uint32_t count) {
    if (!count) return true;
    if (im->d.target == 2) return owns_layer(im, level, 0);
    if (count == 1) return owns_layer(im, level, first);
    if (!im->owned || im->owned->size() < count) return false;
    uint32_t found = 0;
    for (const Img::Owned &sub : *im->owned)
        if (sub.level == level && sub.layer >= first && sub.layer - first < count && ++found == count) return true;
    return false;
}

static uint32_t storage_levels_in(const Img *im, uint64_t addr, uint64_t size) {
    if (!im->gpu_written) return im->d.levels <= 1 ? 1 : levels_in(im, addr, size);
    if (im->aspects != VK_IMAGE_ASPECT_COLOR_BIT) return 0;
    if (!im->owned) return levels_in(im, addr, size) & ~im->gpu_levels;
    const uint32_t levels = im->d.levels ? im->d.levels : 1;
    const uint32_t layers = im->d.target == 2 ? 1 : im->layers;
    uint32_t bits = 0;
    for (uint32_t l = 0; l < levels && l < 32; ++l) {
        LevelLayout L;
        if (!img_level_layout(im, l, &L)) break;
        for (uint32_t layer = 0; layer < layers; ++layer) {
            const uint64_t a = im->d.addr + (uint64_t)layer * im->d.layer_size + L.offset;
            if (a < addr + size && addr < a + L.size && !owns_layer(im, l, layer)) {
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
            im->uncertain_levels = 0;
            if (im->dirty == 1) im->dirty_levels = 0;
            else if (!im->dirty) {
                im->dirty = 1, im->dirty_levels = 0;
                if (im->pool_ref) vk_pool_queue_dirty(v, im);
            }
            return;
        }
        // A GPU-written image: the pages the tracking reports may be the GPU's own bytes copied back (a write-back),
        // so its GPU levels stay. Its other levels are the storage's: Unreal's mip streaming copies a texture's old
        // mips into the new one on the GPU and writes the new top level with the CPU, which stayed unseen (Orbitals'
        // faces and signs drew garbled blocks)
        const uint32_t cpu = levels_in(im, addr, size) & ~im->gpu_levels;
        if (!cpu || im->dirty == 2 || (im->dirty == 1 && !im->dirty_levels)) return;
        im->uncertain_levels &= ~cpu;
        if (!im->dirty) {
            im->dirty = 1, im->dirty_levels = 0;
            if (im->pool_ref) vk_pool_queue_dirty(v, im);
        }
        im->dirty_levels |= cpu;
    });
}

static void remember_storage_write(Img::Owned &own, uint64_t addr, uint64_t size) {
    if (!own.changed) own.changed = std::make_unique<std::vector<CgRange>>();
    auto &ranges = *own.changed;
    uint64_t end = addr + size;
    auto first = std::lower_bound(ranges.begin(), ranges.end(), addr,
                                 [](const CgRange &r, uint64_t a) { return r.addr + r.size < a; });
    auto last = first;
    while (last != ranges.end() && last->addr <= end) {
        addr = std::min(addr, last->addr);
        end = std::max(end, last->addr + last->size);
        ++last;
    }
    if (first == last) ranges.insert(first, {addr, end - addr});
    else {
        *first = {addr, end - addr};
        ranges.erase(first + 1, last);
    }
}

static bool owned_changed_contains(const Img::Owned &own, uint64_t addr, uint64_t size) {
    if (!own.changed || !size || size > UINT64_MAX - addr) return false;
    const auto &ranges = *own.changed;
    const auto it = std::lower_bound(ranges.begin(), ranges.end(), addr,
                                     [](const CgRange &r, uint64_t p) { return r.addr + r.size <= p; });
    return it != ranges.end() && it->addr <= addr && it->addr + it->size >= addr + size;
}

static inline uint64_t vk_written_grain(const Vk *v) {
    const uint64_t g = v->host.written_grain;
    return g >= 4096ull && !(g & (g - 1)) ? g : 4096ull;
}

// Snapshot partial write-watch head/tail slices of an owned subresource so page-granularity CPU
// marks can tell whether the subresource itself changed or only a neighbor on the same watch unit.
static void capture_owned_boundaries(const Vk *v, const Img *im, uint32_t level, uint32_t layer, Img::Owned &own) {
    own.boundaries.reset();
    LevelLayout L;
    if (!img_level_layout(im, level, &L)) return;
    const uint64_t grain = vk_written_grain(v), mask = grain - 1;
    const uint64_t off = (uint64_t)layer * im->d.layer_size + L.offset;
    image_storage(im, off, L.size, [&](uint64_t a, uint64_t n) {
        return each_writable_span(v, a, n, false, [&](uint64_t pa, uint64_t pn) {
            if (!pn) return true;
            const uint64_t pe = pn > UINT64_MAX - pa ? UINT64_MAX : pa + pn;
            const uint64_t full_lo = pa > UINT64_MAX - mask ? UINT64_MAX : (pa + mask) & ~mask;
            const uint64_t full_hi = pe & ~mask;
            auto add = [&](uint64_t ba, uint64_t bn, bool crosses_hi, bool crosses_lo) {
                if (!bn) return;
                if (!own.boundaries) own.boundaries = std::make_unique<std::vector<Img::Owned::Boundary>>();
                const uint64_t hash = vk_mirror_page_hash(reinterpret_cast<const void *>(uintptr_t(ba)), bn);
                own.boundaries->push_back({ba, (uint32_t)bn, hash, crosses_hi, crosses_lo});
            };
            if (pa < full_lo) {
                const uint64_t end = std::min(pe, full_lo);
                add(pa, end - pa, pe > full_lo, false);
            }
            if (pe > full_hi && full_hi >= full_lo) add(full_hi, pe - full_hi, false, pa < full_hi);
            return true;
        });
    });
}

static bool mark_owned_boundaries(const Vk *v, Img::Owned &own, uint64_t physical, uint64_t n) {
    if (!own.boundaries) return false;
    const uint64_t phys_end = n > UINT64_MAX - physical ? UINT64_MAX : physical + n;
    bool recorded = false;
    for (const Img::Owned::Boundary &b : *own.boundaries) {
        if (owned_changed_contains(own, b.addr, b.size)) continue;
        if (!(physical < b.addr + b.size && b.addr < phys_end)) continue;
        const bool crossed_hi = b.crosses_hi && phys_end > b.addr + b.size;
        const bool crossed_lo = b.crosses_lo && physical < b.addr;
        if (crossed_hi || crossed_lo ||
            (all_cpu_visible(v, b.addr, b.size) &&
             vk_mirror_page_hash(reinterpret_cast<const void *>(uintptr_t(b.addr)), b.size) != b.hash)) {
            remember_storage_write(own, b.addr, b.size);
            recorded = true;
        }
    }
    return recorded;
}

static void recheck_owned_boundaries(const Vk *v, Img::Owned &own) {
    if (!own.boundaries) return;
    for (const Img::Owned::Boundary &b : *own.boundaries) {
        if (owned_changed_contains(own, b.addr, b.size)) continue;
        if (all_cpu_visible(v, b.addr, b.size) &&
            vk_mirror_page_hash(reinterpret_cast<const void *>(uintptr_t(b.addr)), b.size) != b.hash) {
            remember_storage_write(own, b.addr, b.size);
        }
    }
}

// A flat segment tree over the sorted spans. A subtree whose maximum end is
// before the query contributes to the gap boundary without visiting its spans.
template <class Span, class Address, class Size>
static void shader_image_index(const std::vector<Span> &spans, std::vector<uint64_t> &ends, Address address, Size size) {
    if (spans.empty()) {
        ends.clear();
        return;
    }
    const size_t base = std::bit_ceil(spans.size());
    ends.resize(base * 2);
    for (size_t i = 0; i < spans.size(); ++i) {
        const uint64_t start = address(spans[i]), bytes = size(spans[i]);
        ends[base + i] = bytes ? start + std::min(bytes, UINT64_MAX - start) : 0;
    }
    std::fill(ends.begin() + base + spans.size(), ends.end(), 0);
    for (size_t i = base; --i;) ends[i] = std::max(ends[i * 2], ends[i * 2 + 1]);
}

template <class Span, class Address, class Visit>
static bool shader_image_search(const std::vector<Span> &spans, const std::vector<uint64_t> &ends,
                                uint64_t addr, uint64_t end, uint64_t &lo, uint64_t &hi,
                                uint64_t &candidates, uint64_t &nodes, Address address, Visit visit) {
    if (spans.empty()) return false;
    const auto last = std::lower_bound(spans.begin(), spans.end(), end,
                                       [&](const Span &span, uint64_t a) { return address(span) < a; });
    const size_t limit = last - spans.begin(), base = ends.size() / 2;
    if (last != spans.end()) hi = std::min(hi, address(*last));
    bool hit = false;
    auto walk = [&](auto &self, size_t node, size_t start, size_t length) -> void {
        if (start >= limit) return;
        ++nodes;
        const uint64_t max_end = ends[node];
        if (max_end <= addr) {
            lo = std::max(lo, max_end);
            return;
        }
        if (node >= base) {
            const uint64_t a = std::max(addr, address(spans[start]));
            const uint64_t b = std::min(end, max_end);
            if (a < b) {
                ++candidates;
                hit = true;
                visit(spans[start], a, b);
            }
            return;
        }
        const size_t half = length / 2;
        self(self, node * 2, start, half);
        self(self, node * 2 + 1, start + half, half);
    };
    walk(walk, 1, 0, base);
    return hit;
}

static bool mark_shader_overlap(Vk *v, Img *im, uint64_t a, uint64_t n) {
    const uint32_t levels = storage_levels_in(im, a, n);
    if (!levels) return false;
    const bool sampled = im->pool_ref != 0;
    const uint32_t known = im->dirty ? (im->dirty_levels ? im->dirty_levels : UINT32_MAX) : 0;
    im->uncertain_levels |= levels & ~known;
    im->refresh_causes |= 1u << TEX_SHADER;
    const bool clean = !im->dirty;
    if (clean) {
        im->dirty = 1;
        im->dirty_levels = levels;
    } else if (im->dirty_levels) im->dirty_levels |= levels;
    if (im->pool_ref && clean) vk_pool_queue_dirty(v, im);
    return sampled;
}

static void sync_shader_image_index(Vk *v) {
    spans_sync(v);
    if (v->img_shader_index_gen == v->imgs_gen) return;
    const size_t capacity = v->img_span_ends.capacity() + v->img_run_ends.capacity();
    shader_image_index(v->img_spans, v->img_span_ends, [](const Vk::ImgSpan &s) { return s.addr; },
                       [](const Vk::ImgSpan &s) { return s.im->d.size; });
    shader_image_index(v->img_run_spans, v->img_run_ends, [](const Vk::ImgRunSpan &s) { return s.run->addr; },
                       [](const Vk::ImgRunSpan &s) { return s.run->size; });
    v->img_shader_index_gen = v->imgs_gen;
    if (v->batch) {
        v->batch->import_count(IF_INDEX_REBUILDS);
        if (v->img_span_ends.capacity() + v->img_run_ends.capacity() > capacity)
            v->batch->import_count(IF_INDEX_GROWTH);
    }
}

// Use an index query when its search work fits in one visit per span. Shader overlap
// queries also walk the tree after the binary search. A single range spanning all
// starts can visit every leaf, so use the linear sweep in that case.
template <typename Spans, typename Address>
static bool prefer_texel_query(const Spans &spans, std::span<const CgRange> ranges,
                               Address address, size_t searches) {
    const size_t levels = std::bit_width(spans.size());
    if (!levels || ranges.size() > spans.size() / (searches * levels)) return false;
    const CgRange &r = ranges.front();
    return ranges.size() != 1 || r.addr > address(spans.front()) || address(spans.back()) - r.addr >= r.size;
}

template <typename Spans, typename Address, typename Emit>
static void query_overlaps(const Spans &spans, const std::vector<uint64_t> &ends,
                           std::span<const CgRange> ranges, Address address, Emit emit) {
    for (const CgRange &r : ranges) {
        if (!r.size || r.size > UINT64_MAX - r.addr) continue;
        uint64_t lo = 0, hi = UINT64_MAX, candidates = 0, nodes = 0;
        shader_image_search(spans, ends, r.addr, r.addr + r.size, lo, hi, candidates, nodes, address, emit);
    }
}

// The ranges arrive sorted and merged, so they are disjoint and ascending, and each index is sorted by address
// too. One walk of an index against them visits exactly the overlapping pairs the query above visits, in image
// order instead of range order. The marks do not tell the two apart: a mark only unions levels into the image
// it names, and for one image the union is the same whichever pair lands first. The ends come from the array
// the index builds its tree over, so a pair's bounds are identical either way.
template <typename Spans, typename Address, typename Emit>
static void sweep_overlaps(const Spans &spans, const std::vector<uint64_t> &ends,
                           std::span<const CgRange> ranges, Address address, Emit emit) {
    if (spans.empty() || ends.empty()) return;
    const size_t base = ends.size() / 2;
    size_t first = 0;
    for (size_t i = 0; i < spans.size(); ++i) {
        const uint64_t addr = address(spans[i]), end = base + i < ends.size() ? ends[base + i] : 0;
        if (end <= addr) continue;
        while (first < ranges.size() && ranges[first].addr + ranges[first].size <= addr) ++first;
        for (size_t j = first; j < ranges.size() && ranges[j].addr < end; ++j) {
            const uint64_t a = std::max(ranges[j].addr, addr);
            const uint64_t b = std::min(ranges[j].addr + ranges[j].size, end);
            if (a < b) emit(spans[i], a, b);
        }
    }
}

// The owner preflight asks a different question from the shader marks above: it only needs to know which images
// can meet a writable range at all, because the visitor then measures each owned subresource against the whole
// table itself. So this reports existence, not pairs -- at most one candidate a span, no inner loop over the
// ranges, and the walk stops outright once the ranges are spent, since no later span can start earlier. It also
// needs less of its input than the pair sweep: the ranges have to start in order, but they may overlap and their
// ends need not be sorted.
template <typename Spans, typename Address, typename Emit>
static void sweep_candidates(const Spans &spans, const std::vector<uint64_t> &ends,
                             std::span<const CgRange> ranges, Address address, Emit emit) {
    if (spans.empty() || ends.empty() || ranges.empty()) return;
    const size_t base = ends.size() / 2;
    size_t first = 0;
    for (size_t i = 0; i < spans.size(); ++i) {
        const uint64_t addr = address(spans[i]), end = base + i < ends.size() ? ends[base + i] : 0;
        if (end <= addr) continue;
        while (first < ranges.size() && ranges[first].addr + ranges[first].size <= addr) ++first;
        if (first == ranges.size()) return;
        if (ranges[first].addr < end) emit(spans[i]);
    }
}

void vk_img_collect_shader_overlaps(Vk *v, std::span<const CgRange> ranges, std::vector<Vk::TexelImageOverlap> &out) {
    out.clear();
    if (ranges.empty()) return;
    sync_shader_image_index(v);
    // reference: the other path of each choice, for CG_VK_SWEEP_CHECK
    auto collect = [&](auto &result, bool reference) {
        auto select = [&](const auto &spans, const auto &ends, auto address, auto emit) {
            if (spans.empty()) return;
            const bool query = !v->sweep_shader_overlaps ||
                               (v->adapt_texel_overlaps && prefer_texel_query(spans, ranges, address, 2));
            if (query != reference) query_overlaps(spans, ends, ranges, address, emit);
            else sweep_overlaps(spans, ends, ranges, address, emit);
        };
        select(v->img_spans, v->img_span_ends, [](const Vk::ImgSpan &s) { return s.addr; },
               [&](const Vk::ImgSpan &s, uint64_t a, uint64_t b) { result.push_back({s.im, a, b - a, a}); });
        select(v->img_run_spans, v->img_run_ends, [](const Vk::ImgRunSpan &s) { return s.run->addr; },
               [&](const Vk::ImgRunSpan &s, uint64_t a, uint64_t b) {
                   result.push_back({s.im, s.im->d.addr + s.run->offset + a - s.run->addr, b - a, a});
               });
    };
    collect(out, false);
    if (!v->sweep_overlaps_check) return;
    // Report the pair that differs, not a count: a set that matches except in order is not a difference.
    const auto key = [](const Vk::TexelImageOverlap &o) {
        return std::tuple((const void *)o.im, o.logical_addr, o.size, o.physical_addr);
    };
    const auto order = [&](const Vk::TexelImageOverlap &a, const Vk::TexelImageOverlap &b) {
        return key(a) < key(b);
    };
    std::vector<Vk::TexelImageOverlap> swept = out, walked;
    collect(walked, true);
    std::sort(swept.begin(), swept.end(), order);
    std::sort(walked.begin(), walked.end(), order);
    if (swept.size() != walked.size()) {
        vk_log(v, "core: sweep overlaps check: selected path found %zu pairs, reference %zu", swept.size(), walked.size());
        return;
    }
    for (size_t i = 0; i < swept.size(); ++i)
        if (key(swept[i]) != key(walked[i])) {
            vk_log(v, "core: sweep overlaps check: pair %zu selected %p %llx+%llx reference %p %llx+%llx", i,
                   (void *)swept[i].im, (unsigned long long)swept[i].logical_addr,
                   (unsigned long long)swept[i].size, (void *)walked[i].im,
                   (unsigned long long)walked[i].logical_addr, (unsigned long long)walked[i].size);
            return;
        }
}

bool vk_img_mark_shader_overlaps(Vk *v, std::span<const Vk::TexelImageOverlap> overlaps) {
    bool sampled = false;
    for (const auto &o : overlaps)
        sampled |= mark_shader_overlap(v, o.im, o.logical_addr, o.size);
    return sampled;
}

bool vk_img_mark_storage(Vk *v, uint64_t addr, uint64_t size, TextureRefreshCause cause, const Img *skip,
                         bool page_granularity) {
    if (!size || size > UINT64_MAX - addr) return false;
    const uint64_t end = addr + size;
    const bool shader = v->strict_import && cause == TEX_SHADER;
    if (shader && v->img_gap_gen == v->imgs_gen) {
        for (const CgRange &gap : v->img_gaps) {
            if (addr < gap.addr || end > gap.addr + gap.size) continue;
            if (v->batch) v->batch->import_count(IF_IMAGE_GAP_HITS);
            return false;
        }
    }
    bool sampled = false;
    auto mark = [&](Img *im, uint64_t a, uint64_t n, uint64_t physical, const Img::Run *run) {
        if (im == skip) return;
        uint32_t levels = storage_levels_in(im, a, n);
        if ((cause == TEX_CPU_MARK || cause == TEX_GPU_WRITE) && im->owned) {
            for (Img::Owned &own : *im->owned) {
                LevelLayout L;
                if (!img_level_layout(im, own.level, &L)) continue;
                const uint64_t off = (uint64_t)own.layer * im->d.layer_size + L.offset;
                const uint64_t sub = im->d.addr + off;
                const uint64_t lo = std::max(sub, a), hi = std::min(sub + L.size, a + n);
                if (lo >= hi) continue;
                if (cause == TEX_CPU_MARK && page_granularity) {
                    // Record wholly interior watch units, and partial boundary slices only when
                    // their bytes changed or a contiguous dirty run crossed into the subresource.
                    uint64_t pa = sub, pn = L.size;
                    if (run) {
                        const uint64_t run_lo = std::max(off, run->offset);
                        const uint64_t run_hi = std::min(off + L.size, run->offset + run->size);
                        pa = run->addr + (run_lo - run->offset), pn = run_hi - run_lo;
                    }
                    const uint64_t grain = vk_written_grain(v), mask = grain - 1;
                    const uint64_t pe = pn > UINT64_MAX - pa ? UINT64_MAX : pa + pn;
                    const uint64_t full_lo = pa > UINT64_MAX - mask ? UINT64_MAX : (pa + mask) & ~mask;
                    const uint64_t full_hi = pe & ~mask;
                    const uint64_t mark_lo = std::max(full_lo, physical);
                    const uint64_t mark_hi = std::min(full_hi, physical + n);
                    bool recorded = false;
                    if (mark_lo < mark_hi) {
                        remember_storage_write(own, mark_lo, mark_hi - mark_lo);
                        recorded = true;
                    }
                    recorded |= mark_owned_boundaries(v, own, physical, n);
                    if (!recorded) continue;
                } else {
                    remember_storage_write(own, physical + (lo - a), hi - lo);
                }
                if (!v->import_merge_pending) ++v->pool_dirty_gen;
                v->import_merge_pending = sampled = true;
                if (v->strict_import) v->import_images_pending = true;
                if (own.level < 32) levels |= 1u << own.level;
            }
        }
        if (!levels) return;
        sampled |= im->pool_ref != 0;
        if (cause == TEX_SHADER) {
            const uint32_t known = im->dirty ? (im->dirty_levels ? im->dirty_levels : UINT32_MAX) : 0;
            im->uncertain_levels |= levels & ~known;
        } else im->uncertain_levels &= ~levels;
        im->refresh_causes |= 1u << cause;
        const bool clean = !im->dirty;
        if (clean) {
            im->dirty = 1;
            im->dirty_levels = levels;
        } else if (im->dirty_levels) im->dirty_levels |= levels;
        if (im->pool_ref && clean) vk_pool_queue_dirty(v, im);
    };
    if (shader) {
        Batch *batch = v->batch;
        const bool timed = batch && batch->import_scope && batch->import_scope->metric == IF_WRITE_RECORD;
        if (timed) batch->import_count(IF_INDEX_SAMPLES);
        ImportDetailScope timing(timed ? batch : nullptr, IF_INDEX_TIME);
        sync_shader_image_index(v);
        const auto span_address = [](const Vk::ImgSpan &s) { return s.addr; };
        const auto run_address = [](const Vk::ImgRunSpan &s) { return s.run->addr; };
        uint64_t lo = 0, hi = UINT64_MAX, candidates = 0, nodes = 0;
        const bool direct = shader_image_search(v->img_spans, v->img_span_ends, addr, end, lo, hi, candidates, nodes,
            span_address, [&](const Vk::ImgSpan &s, uint64_t a, uint64_t b) { mark(s.im, a, b - a, a, nullptr); });
        const bool split = shader_image_search(v->img_run_spans, v->img_run_ends, addr, end, lo, hi, candidates, nodes,
            run_address, [&](const Vk::ImgRunSpan &s, uint64_t a, uint64_t b) {
                mark(s.im, s.im->d.addr + s.run->offset + (a - s.run->addr), b - a, a, s.run);
            });
        if (!direct && !split) {
            if (v->img_gap_gen != v->imgs_gen) {
                v->img_gap_gen = v->imgs_gen;
                std::fill(std::begin(v->img_gaps), std::end(v->img_gaps), CgRange{});
                v->img_gap_next = 0;
            }
            v->img_gaps[v->img_gap_next++ % std::size(v->img_gaps)] = {lo, hi - lo};
        }
        if (v->batch) {
            v->batch->import_count(IF_IMAGE_SEARCHES);
            v->batch->import_count(IF_IMAGE_CANDIDATES, candidates);
            v->batch->import_count(IF_INDEX_NODES, nodes);
            if (v->batch->profile_import) {
                auto &peak = v->batch->import_frame[IF_INDEX_BYTES];
                peak = std::max<uint64_t>(peak, (v->img_span_ends.capacity() + v->img_run_ends.capacity()) * sizeof(uint64_t));
            }
        }
    } else {
        each_in_range(v, addr, size, [&](Img *im) { mark(im, addr, size, addr, nullptr); });
        each_run_in_range(v, addr, end, mark);
    }
    return sampled;
}

static void barrier_img(Vk *v, VkCommandBuffer cb, Img *im, VkImageLayout from) {
    VkImageMemoryBarrier2 ib = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2, nullptr, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT, from, VK_IMAGE_LAYOUT_GENERAL,
                                VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, im->img,
                                {im->aspects, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS}};
    vk_initial_layout(v, cb, ib);
}

// Use the core's device dispatch resolver when handing this device to gfx/post.
static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL astc_gipa(VkInstance inst, const char *name) {
    if (!strcmp(name, "vkGetDeviceProcAddr")) return (PFN_vkVoidFunction)vkGetDeviceProcAddr;
    return vk_gipa()(inst, name);
}

static AstcTranscoder *transcoder(Vk *v) {
    if (v->transcoder || v->transcoder_unsupported) return (AstcTranscoder *)v->transcoder;
    if (v->batch && v->transcoder_retry_frame == v->frame_seq) return nullptr;
    const char *why = "";
    AstcTranscoder *t = vk_astc_create(v->inst, v->pd, v->dev, v->qfam, astc_gipa, VK_NULL_HANDLE, v->cache_only,
                                     &why, &v->transcoder_unsupported);
    if (!t) {
        if (v->transcoder_unsupported || !v->transcoder_retry_logged)
            vk_log(v, "core: ASTC transcoder creation failed (%s)%s", why,
                   v->transcoder_unsupported ? "" : "; will retry");
        v->transcoder_retry_logged = true;
        if (v->batch) v->transcoder_retry_frame = v->frame_seq;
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
    if (v->import_detile_pipeline) vkDestroyPipeline(v->dev, v->import_detile_pipeline, nullptr);
    if (v->import_retile_pipeline) vkDestroyPipeline(v->dev, v->import_retile_pipeline, nullptr);
    if (v->import_detile_layout) vkDestroyPipelineLayout(v->dev, v->import_detile_layout, nullptr);
    if (v->import_detile_set) vkDestroyDescriptorSetLayout(v->dev, v->import_detile_set, nullptr);
    if (v->import_detile_buf)
        vkDestroyBuffer(v->dev, v->import_detile_buf, nullptr), vk_free(v, &v->import_detile_a);
    if (v->astc_bc) vkDestroyBuffer(v->dev, v->astc_bc, nullptr), vk_free(v, &v->astc_bc_a);
    v->astc_bc = VK_NULL_HANDLE, v->astc_bc_size = 0;
    if (v->astc_out) vkDestroyBuffer(v->dev, v->astc_out, nullptr), vk_free(v, &v->astc_out_a);
    v->transcoder = nullptr, v->astc_out = VK_NULL_HANDLE, v->astc_out_size = 0;
}

// A device buffer of at least need bytes (grown: defer destruction of the old buffer until the current batch's fence
// completes, because earlier commands in the currently-recording command buffer may still reference it).
static int ensure_buf(Vk *v, VkBuffer *b, Alloc *a, uint64_t *size, uint64_t need, VkBufferUsageFlags usage,
                      uint64_t minimum = 16ull << 20) {
    if (need <= *size) return 1;
    VkBuffer old_b = *b;
    Alloc old_a = *a;
    const uint64_t granule = std::min<uint64_t>(minimum, 1ull << 20);
    uint64_t s = std::max(minimum, (need + granule - 1) & ~(granule - 1));
    Alloc na = {};
    VkBuffer nb = vk_buffer(v, s, usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &na);
    if (!nb) return 0;
    if (old_b) {
        if (v->cur_frame >= 0 && v->cur_frame < Vk::NBATCH) {
            v->frames[v->cur_frame].retired.push_back({old_b, old_a});
        } else {
            if (vk_idle(v, "image_destroy_current") != VK_SUCCESS) {
                vkDestroyBuffer(v->dev, nb, nullptr), vk_free(v, &na);   // never used by the GPU
                return 0;
            }
            vkDestroyBuffer(v->dev, old_b, nullptr), vk_free(v, &old_a);
        }
    }
    *b = nb, *a = na, *size = s;
    return 1;
}

// The disk cache of transcoded levels (CgCoreConfig.cache_dir, no_astc_cache): <cache_dir>/astc/<key>.bin holds a
// level's RGBA8 texels or BC blocks as the transcoder made them; the key hashes the level's ASTC bytes as the guest
// keeps them (all its layers), its size, block size, GOB order, sRGB, the output and the transcoder's version (its
// shaders), so a changed texture or a changed transcoder misses. Written when the GPU is done (vk_img_astc_poll):
// "CGASTC01", the hash of the bytes, the bytes. A file of the bytes alone is one from before the header and still a hit;
// any other is transcoded and written again.
constexpr char ASTC_MAGIC[] = "CGASTC01";
constexpr size_t ASTC_HEADER = 16;
static std::string astc_key(Vk *v, const Img *im, uint32_t level, const LevelLayout &L, uint32_t nlayer, uint32_t depth,
                            uint64_t so, uint64_t bytes, bool split_storage, bool present) {
    uint64_t h1 = 0xcbf29ce484222325ull, h2 = 0x84222325cbf29ce4ull;
    auto mix = [&](uint64_t x) {
        for (int i = 0; i < 8; i++, x >>= 8) h1 = (h1 ^ (x & 0xff)) * 0x100000001b3ull, h2 = (h2 ^ (x & 0xff)) * 0x1000193ull;
    };
    auto hash = [&](const uint8_t *p, uint64_t n) {
        for (uint64_t k = 0; k < n / 8; k++) {
            uint64_t block;
            memcpy(&block, p + k * sizeof block, sizeof block);
            h1 = (h1 ^ block) * 0x100000001b3ull;
            h2 = (h2 ^ (block >> 7)) * 0x9e3779b97f4a7c15ull;
        }
    };
    if (split_storage) {
        // Split layouts already supplied their packed blocks to staging.
        mix(0x53504c4954ull);
        hash(static_cast<const uint8_t *>(present ? v->present_staging_alloc.map : v->staging_a.map) + so, bytes);
    } else {
        const uint8_t *base = vk_encode_bytes(v, im->d.addr, im->d.size);
        if (!base) return {};
        for (uint32_t layer = 0; layer < nlayer; layer++)
            hash(base + (uint64_t)layer * im->d.layer_size + L.offset, L.size);
    }
    mix(im->d.format), mix(im->d.width), mix(im->d.height), mix(level), mix(nlayer), mix(im->d.tile_h);
    if (im->d.gob_order) mix(0x60b0000ull | im->d.gob_order);   // (only then: the Tegra X1 order keeps its old keys)
    if (im->d.target == 2) mix(depth);
    mix(vk_astc_version());
    // <content and transcoder>-<w>x<h>x<layers>-<rgba8|bc3|bc7>: one texture's outputs side by side (their cost compared)
    char name[96];
    snprintf(name, sizeof name, "/%016llx%016llx-%ux%ux%u-%s.bin", (unsigned long long)h1, (unsigned long long)h2,
             mip_w(im->d.width, level), mip_w(im->d.height, level), nlayer * depth,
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
            std::vector<uint8_t> f(ASTC_HEADER + w.bytes);
            memcpy(f.data() + ASTC_HEADER, w.a.map, w.bytes);
            const uint64_t hash = vk_mirror_page_hash(f.data() + ASTC_HEADER, w.bytes);
            memcpy(f.data(), ASTC_MAGIC, 8), memcpy(f.data() + 8, &hash, 8);
            plat_file_write_cache(w.path.c_str(), f.data(), f.size());
        }
        vkDestroyBuffer(v->dev, w.buf, nullptr), vk_free(v, &w.a);
    }
    v->astc_writes.resize(k);
}

// One level's ASTC blocks (at staging offset so, tight rows of blocks) into the image: from the disk cache, or decoded
// (into astc_out) and, for a BC image, re-encoded (into astc_bc), then copied into the image
static int upload_astc(Vk *v, VkCommandBuffer cb, Img *im, uint32_t level, uint32_t layers, uint32_t depth,
                       uint64_t so, uint64_t bytes, const LevelLayout &L, VkBuffer staging, bool split_storage,
                       bool present, AstcTranscoder *t) {
    uint64_t t0 = plat_now_ns();
    uint32_t w = mip_w(im->d.width, level), h = mip_w(im->d.height, level);
    const uint32_t nlayer = layers * depth;
    uint64_t rgba = (uint64_t)w * h * nlayer * 4, bc = (uint64_t)((w + 3) / 4) * ((h + 3) / 4) * 16 * nlayer;
    uint64_t out = im->astc_bc ? bc : rgba;
    uint32_t row = im->astc_bc ? (w + 3) & ~3u : w, rows = im->astc_bc ? (h + 3) & ~3u : h;
    VkBufferImageCopy c = {0, row, rows, {im->aspects, level, 0, layers}, {0, 0, 0}, {w, h, depth}};
    std::string path;
    if (!present && !v->astc_cache.empty()) {
        path = astc_key(v, im, level, L, layers, depth, so, bytes, split_storage, present);
        if (path.empty()) return 0;
        uint64_t n = 0;
        if (uint8_t *f = plat_file_read(path.c_str(), &n)) {   // a hit: the cached bytes through the staging ring
            uint64_t o = 0, hash = 0;
            uint8_t *dst = nullptr;
            const uint8_t *texels = nullptr;
            if (n == ASTC_HEADER + out && !memcmp(f, ASTC_MAGIC, 8)) {
                memcpy(&hash, f + 8, 8);
                if (hash == vk_mirror_page_hash(f + ASTC_HEADER, out)) texels = f + ASTC_HEADER;
            } else if (n == out) {
                texels = f;
            }
            if (texels && (dst = vk_staging(v, out, &o, SM_STAGE_ASTC))) memcpy(dst, texels, out);
            free(f);
            if (dst) {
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
    ++v->push_const_gen;
    int ok = im->astc_bc
                 ? vk_astc_to_bc(t, cb, staging, so, bytes, v->astc_out, rgba, v->astc_bc, bc, w, h, nlayer, im->astc_bw,
                                 im->astc_bh, im->astc_srgb, im->astc_bc)
                 : vk_astc_decode(t, cb, staging, so, bytes, v->astc_out, rgba, w, h, nlayer, im->astc_bw, im->astc_bh,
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
    if (v->batch) {
        v->batch->astc_uploads++, v->batch->astc_bc_uploads += im->astc_bc != 0;
        v->batch->astc_upload_ns += plat_now_ns() - t0;
    }
    return 1;
}

// Write only bytes still owned by the rendered subresource. The exclusions use physical addresses.
template <class F>
static void each_unmarked_span(uint64_t addr, uint64_t size, const std::vector<CgRange> &changed, const F &fn) {
    const uint64_t end = addr + size;
    auto it = std::lower_bound(changed.begin(), changed.end(), addr,
                               [](const CgRange &r, uint64_t p) { return r.addr + r.size <= p; });
    for (; it != changed.end() && it->addr < end; ++it) {
        if (addr < it->addr) fn(addr, it->addr - addr);
        addr = it->addr + it->size;
    }
    if (addr < end) fn(addr, end - addr);
}

static void copy_unmarked(uint64_t addr, const uint8_t *src, uint64_t size, const std::vector<CgRange> &changed) {
    each_unmarked_span(addr, size, changed, [&](uint64_t a, uint64_t n) {
        memcpy(reinterpret_cast<void *>(uintptr_t(a)), src + (a - addr), n);
    });
}

struct GpuWriteBatch {
    struct GpuCopy { VkBuffer dst; VkDeviceSize dst_off; uint64_t src_off, size; };
    std::vector<GpuCopy> copies;
    std::vector<uint8_t> data;

    void append(VkBuffer dst, VkDeviceSize dst_off, const uint8_t *src, uint64_t size) {
        const uint64_t src_off = data.size();
        data.insert(data.end(), src, src + size);
        if (!copies.empty() && copies.back().dst == dst && copies.back().dst_off + copies.back().size == dst_off)
            copies.back().size += size;
        else
            copies.push_back({dst, dst_off, src_off, size});
    }

    bool flush(Vk *v) {
        if (copies.empty()) return true;
        Alloc a;
        VkBuffer b = vk_buffer(v, data.size(), VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                               VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, &a);
        if (!b) return false;
        memcpy(a.map, data.data(), data.size());
        VkCommandPool pool;
        VkCommandBuffer cb = vk_once_begin(v, &pool);
        if (!cb) {
            vkDestroyBuffer(v->dev, b, nullptr);
            vk_free(v, &a);
            return false;
        }
        vk_barrier_all(cb);
        std::unordered_map<VkBuffer, std::map<VkDeviceSize, VkDeviceSize>> pending;
        for (const GpuCopy &copy : copies) {
            const VkDeviceSize end = copy.dst_off + copy.size;
            auto &ranges = pending[copy.dst];
            const auto next = ranges.lower_bound(copy.dst_off);
            // Aliased runs can write the same bytes. Keep their writeback order.
            if ((next != ranges.end() && next->first < end) ||
                (next != ranges.begin() && std::prev(next)->second > copy.dst_off)) {
                vk_barrier_all(cb);
                pending.clear();
            }
            pending[copy.dst].emplace(copy.dst_off, end);
            const VkBufferCopy region{copy.src_off, copy.dst_off, copy.size};
            vkCmdCopyBuffer(cb, b, copy.dst, 1, &region);
        }
        vk_barrier_all(cb);
        // A failed wait can leave the staging buffer in use until device teardown.
        if (vk_once_end(v, pool, cb, IMPORT_WAIT_IMAGE_OWNER) != VK_SUCCESS) return false;
        vkDestroyBuffer(v->dev, b, nullptr);
        vk_free(v, &a);
        return true;
    }
};

static void copy_from_host_backing(Vk *v, uint64_t addr, uint8_t *dst, uint64_t bytes) {
    each_pool_span(v, addr, bytes, [&](uint64_t sa, uint64_t sn, const PoolBuf *p) {
        if (p && p->cpu_visible) memcpy(dst + (sa - addr), reinterpret_cast<const void *>(uintptr_t(sa)), sn);
        else memset(dst + (sa - addr), 0, sn);
        return true;
    });
}

static bool copy_to_host_backing(Vk *v, uint64_t addr, const uint8_t *src, uint64_t bytes,
                                 const std::vector<CgRange> *changed, GpuWriteBatch *gpu_writes) {
    return each_pool_span(v, addr, bytes, [&](uint64_t sa, uint64_t sn, const PoolBuf *p) {
        const uint8_t *in = src + (sa - addr);
        if (p && p->cpu_visible) {
            if (changed) copy_unmarked(sa, in, sn, *changed);
            else memcpy(reinterpret_cast<void *>(uintptr_t(sa)), in, sn);
            return true;
        }
        if (!gpu_writes) return false;
        if (!p) return true;
        const PoolBuf *bp = vk_mem_buf(v, sa, sn);
        if (!bp || !bp->buf) return false;
        const auto append = [&](uint64_t a, uint64_t n) {
            gpu_writes->append(bp->buf, a - bp->addr, src + (a - addr), n);
        };
        if (changed) each_unmarked_span(sa, sn, *changed, append);
        else append(sa, sn);
        return true;
    });
}

static bool split_texels(Vk *v, const Img *im, const CgView *view, const CgRegion *r, uint8_t *lin,
                         uint64_t row, uint64_t slice, bool to_storage, const std::vector<CgRange> *changed = nullptr,
                         GpuWriteBatch *gpu_writes = nullptr) {
    struct Transfer {
        Vk *v;
        const Img *im;
        bool write;
        const Img::Run *last;
        const std::vector<CgRange> *changed;
        GpuWriteBatch *gpu_writes;
    } x{v, im, to_storage, nullptr, changed, gpu_writes};
    CgImage array;
    const CgImage *layout = &im->d;
    if (layout->target == 3) {
        array = *layout;
        array.layers = im->layers;
        layout = &array;
    }
    return image_visit_texels(layout, view, r, lin, row, slice,
        [](void *user, uint64_t at, uint64_t packed, uint64_t n) -> int {
            auto &x = *static_cast<Transfer *>(user);
            auto *p = reinterpret_cast<uint8_t *>(packed);
            auto copy = [&](uint64_t addr, uint64_t bytes) {
                auto *guest = reinterpret_cast<uint8_t *>(uintptr_t(addr));
                if (x.write && x.v) {
                    if (!copy_to_host_backing(x.v, addr, p, bytes, x.changed, x.gpu_writes)) return false;
                } else if (!x.write && x.v) copy_from_host_backing(x.v, addr, p, bytes);
                else if (x.changed) copy_unmarked(addr, p, bytes, *x.changed);
                else if (x.write) memcpy(guest, p, bytes);
                else memcpy(p, guest, bytes);
                p += bytes;
                return true;
            };
            if (!x.im->runs) return copy(x.im->d.addr + at, n);
            const auto *last = x.last;
            if (!last || at - last->offset >= last->size) {
                const auto &runs = *x.im->runs;
                auto it = std::upper_bound(runs.begin(), runs.end(), at,
                    [](uint64_t off, const Img::Run &r) { return off < r.offset + r.size; });
                if (it == runs.end()) return 0;
                last = x.last = &*it;
            }
            const uint64_t off = at - last->offset;
            if (n <= last->size - off) return copy(last->addr + off, n);
            return image_storage(x.im, at, n, copy);
        }, &x);
}

static bool image_guest_storage(Vk *v, const Img *im, bool writeback = false) {
    return image_storage(im, 0, im->d.size, [&](uint64_t a, uint64_t n) {
        return each_pool_span(v, a, n, [&](uint64_t, uint64_t, const PoolBuf *p) {
            return p && p->cpu_visible && (!writeback || !p->no_cpu_write);
        });
    });
}

static bool image_any_guest_storage(Vk *v, const Img *im) {
    bool found = false;
    image_storage(im, 0, im->d.size, [&](uint64_t a, uint64_t n) {
        found = vk_img_has_any_guest_storage(v, a, n);
        return !found;
    });
    return found;
}

bool vk_img_has_writable_storage(Vk *v, const Img *im) {
    return image_guest_storage(v, im, true);
}

static bool img_writeback_capable(const Img *im) {
    return im->aspects == VK_IMAGE_ASPECT_COLOR_BIT && !im->astc_bw && im->d.samples <= 1 && im->d.size != 0;
}

template <class F> static void subresource_storage(const Img *im, uint32_t level, uint32_t first, uint32_t last,
                                                  const F &fn) {
    LevelLayout L;
    if (img_level_layout(im, level, &L)) {
        for (uint32_t layer = first; layer < last; ++layer)
            image_storage(im, (uint64_t)layer * im->d.layer_size + L.offset, L.size, fn);
    } else {
        image_storage(im, 0, im->d.size, fn);
    }
}

static bool has_writable_subresource(Vk *v, const Img *im, uint32_t level_first, uint32_t level_end,
                                     uint32_t first, uint32_t last) {
    bool any = false;
    for (uint32_t l = level_first; l < level_end && !any; ++l)
        subresource_storage(im, l, first, last, [&](uint64_t a, uint64_t n) {
            return !any && each_writable_span(v, a, n, false, [&](uint64_t, uint64_t) {
                any = true;
                return false;
            });
        });
    return any;
}

bool vk_img_has_writable_subresource(Vk *v, const Img *im, uint32_t level, uint32_t first, uint32_t count) {
    const uint32_t levels = im->d.levels ? im->d.levels : 1;
    const uint32_t total = im->d.target == 2 ? 1 : im->layers;
    const uint32_t layer_first = im->d.target == 2 ? 0 : first;
    if (!count || level >= levels || layer_first >= total) return false;
    const uint32_t last = layer_first + std::min(count, total - layer_first);
    return has_writable_subresource(v, im, level, level + 1, layer_first, last);
}

static void wb_ref_range(Vk *v, uint64_t a, uint64_t n, bool mark);
static void wb_refresh_any(Vk *v);

static void owner_ref_range(Vk *v, uint64_t a, uint64_t n, bool mark) {
    if (!n || a >= Vk::WB_LIMIT) return;
    const uint64_t end = a + std::min(n, Vk::WB_LIMIT - a);
    for (uint64_t g = a >> Vk::OWNER_SHIFT; g <= (end - 1) >> Vk::OWNER_SHIFT; ++g) {
        const uint64_t bit = 1ull << (g % 64);
        if (mark) {
            ++v->owner_granules[g];
            v->owner_bits[g / 64] |= bit;
        } else if (auto it = v->owner_granules.find(g); it != v->owner_granules.end() && !--it->second) {
            v->owner_bits[g / 64] &= ~bit;
            v->owner_granules.erase(it);
        }
    }
}

static void owner_clear_image(Vk *v, Img *im) {
    for (const CgRange &r : im->owner_tracked) owner_ref_range(v, r.addr, r.size, false);
    im->owner_tracked.clear();
}

static void owner_sync_image(Vk *v, Img *im) {
    std::vector<CgRange> want;
    if (im->owned)
        for (const Img::Owned &s : *im->owned)
            subresource_storage(im, s.level, s.layer, s.layer + 1, [&](uint64_t a, uint64_t n) {
                if (n && a < Vk::WB_LIMIT) want.push_back({a, n});
                return true;
            });
    if (std::equal(want.begin(), want.end(), im->owner_tracked.begin(), im->owner_tracked.end(),
                   [](const CgRange &a, const CgRange &b) { return a.addr == b.addr && a.size == b.size; }))
        return;
    for (const CgRange &r : want) owner_ref_range(v, r.addr, r.size, true);
    owner_clear_image(v, im);
    im->owner_tracked = std::move(want);
}

static bool vk_may_have_owner(const Vk *v, uint64_t addr, uint64_t size) {
    if (!size || !v->owned_subresources || v->owner_granules.empty() || addr >= Vk::WB_LIMIT) return false;
    const uint64_t end = addr + std::min(size, Vk::WB_LIMIT - addr);
    for (uint64_t g = addr >> Vk::OWNER_SHIFT; g <= (end - 1) >> Vk::OWNER_SHIFT; ++g)
        if (v->owner_bits[g / 64] >> (g % 64) & 1) return true;
    return false;
}

void vk_img_own_storage(Vk *v, Img *im, int level, uint32_t first, uint32_t count) {
    const uint32_t levels = im->d.levels ? im->d.levels : 1;
    const uint32_t layers = im->d.target == 2 ? 1 : im->layers;
    if (!img_writeback_capable(im) || !count || first >= layers || (level >= 0 && (uint32_t)level >= levels)) return;
    const uint32_t last = first + std::min(count, layers - first);
    const uint32_t level_first = level < 0 ? 0 : (uint32_t)level;
    const uint32_t level_end = level < 0 ? levels : (uint32_t)level + 1;
    if ((!im->owned || im->owned->empty()) && !has_writable_subresource(v, im, level_first, level_end, first, last)) return;
    if (!im->wb_stale) vk_img_write_back_add(v, im);
    // Publish the page masks and coarse bits before wb_any and the CPU drain.
    if (v->strict_import) {
        bool published = false;
        for (uint32_t l = level_first; l < level_end; ++l)
            for (uint32_t layer = first; layer < last; ++layer) {
                if (owns_layer(im, l, layer)) continue;
                subresource_storage(im, l, layer, layer + 1, [&](uint64_t a, uint64_t n) {
                    return each_writable_span(v, a, n, true, [&](uint64_t sa, uint64_t sn) {
                        if (v->incremental_writeback) {
                            wb_ref_range(v, sa, sn, true);
                            im->wb_tracked.push_back({sa, sn});
                        } else {
                            const uint64_t end = sa + sn;
                            for (uint64_t g = sa >> Vk::WB_SHIFT; g <= (end - 1) >> Vk::WB_SHIFT; ++g)
                                writeback_publish_bit(v->wb_bits, g, true);
                        }
                        published = true;
                        return true;
                    });
                });
            }
        if (published) {
            if (v->incremental_writeback) {
                im->wb_indexed = !im->wb_tracked.empty();
                wb_refresh_any(v);
            } else {
                __atomic_store_n(&v->wb_any, 1, __ATOMIC_RELEASE);
            }
        }
    }
    if (v->strict_import && v->host.written) {
        bool drained = false;
        for (uint32_t l = level_first; l < level_end; ++l) {
            for (uint32_t layer = first; layer < last; ++layer) {
                if (owns_layer(im, l, layer)) continue;
                if (!drained) {
                    // The image hazard blocks new fast-path copies. Drain copies admitted
                    // in the previous epoch before consuming marks and installing owners.
                    vk_mem_import_drain_cpu(v);
                    drained = true;
                }
                subresource_storage(im, l, layer, layer + 1, [&](uint64_t a, uint64_t n) {
                    return each_writable_span(v, a, n, false, [&](uint64_t sa, uint64_t sn) {
                        vk_mem_collect_image_marks(v, sa, sn);
                        return true;
                    });
                });
            }
        }
    }
    if (!im->owned) im->owned = std::make_unique<std::vector<Img::Owned>>();
    const uint64_t order = ++v->img_write_order;
    std::vector<Img *> hits;
    for (uint32_t l = level_first; l < level_end; ++l) {
        LevelLayout L;
        const bool have_layout = v->strict_import && img_level_layout(im, l, &L);
        for (uint32_t layer = first; layer < last; ++layer) {
            auto &list = *im->owned;
            auto it = std::find_if(list.begin(), list.end(), [&](const Img::Owned &s) {
                return s.level == l && s.layer == layer;
            });
            Img::Owned state{l, layer, order, im->wb_fence, nullptr, nullptr};
            if (v->strict_import) capture_owned_boundaries(v, im, l, layer, state);
            if (it == list.end()) {
                list.push_back(std::move(state));
                ++v->owned_subresources;
                ++v->img_owner_gen;
            } else *it = std::move(state);
            if (v->strict_import) {
                ++v->img_refresh_gen;
                if (have_layout) {
                    const uint64_t off = (uint64_t)layer * im->d.layer_size + L.offset;
                    image_storage(im, off, L.size, [&](uint64_t a, uint64_t n) {
                        v->import_images_pending |= vk_img_mark_storage(v, a, n, TEX_OTHER, im);
                        // Older GPU-owned aliases overlapping [a, a + n) are skipped by storage_levels_in;
                        // mark their superseded levels dirty so reading them materializes in write order.
                        if (v->owned_subresources > im->owned->size()) {
                            hits.clear();
                            vk_img_in_range(v, a, n, hits);
                            for (Img *other : hits) {
                                if (other == im || !other->owned || other->owned->empty()) continue;
                                uint32_t dirty_bits = 0;
                                bool all_levels = false;
                                for (const Img::Owned &sub : *other->owned) {
                                    if (sub.order >= order) continue;
                                    LevelLayout OL;
                                    if (!img_level_layout(other, sub.level, &OL)) continue;
                                    const uint64_t ooff = (uint64_t)sub.layer * other->d.layer_size + OL.offset;
                                    bool overlaps = false;
                                    image_storage(other, ooff, OL.size, [&](uint64_t oa, uint64_t on) {
                                        if (a < oa + on && oa < a + n) overlaps = true;
                                        return !overlaps;
                                    });
                                    if (!overlaps) continue;
                                    if (sub.level < 32) dirty_bits |= 1u << sub.level;
                                    else all_levels = true;
                                }
                                if (!dirty_bits && !all_levels) continue;
                                other->uncertain_levels &= all_levels ? 0u : ~dirty_bits;
                                other->refresh_causes |= 1u << TEX_OTHER;
                                if (!other->dirty) {
                                    other->dirty = 1;
                                    other->dirty_levels = all_levels ? 0 : dirty_bits;
                                } else if (all_levels) {
                                    other->dirty_levels = 0;
                                } else if (other->dirty_levels) {
                                    other->dirty_levels |= dirty_bits;
                                }
                                if (other->pool_ref) vk_pool_queue_dirty(v, other);
                            }
                        }
                        return true;
                    });
                }
            }
        }
    }
    owner_sync_image(v, im);
}

// Pack only layers whose latest contents live in guest backing.
template <class F> static bool guest_layers(const Img *im, uint32_t level, uint32_t layers, const F &fn) {
    if (!im->owned) return fn(0, layers);
    for (uint32_t first = 0; first < layers;) {
        if (owns_layer(im, level, first)) { ++first; continue; }
        uint32_t end = first + 1;
        while (end < layers && !owns_layer(im, level, end)) ++end;
        if (!fn(first, end - first)) return false;
        first = end;
    }
    return true;
}

bool vk_img_virtual_texels(Vk *v, const CgImage *d, const CgView *view, const CgRegion *r, uint8_t *lin,
                           uint64_t row, uint64_t slice, bool write) {
    if (!v->strict_import || !v->virt || !v->virt->has(d->addr)) return false;
    Img im{};
    im.d = *d;
    im.layers = d->target == 3 ? d->height : d->layers ? d->layers : 1;
    im.runs = std::make_unique<std::vector<Img::Run>>();
    resolve_runs(v, &im);
    CgRange range;
    if (!cg_image_texel_storage_span(d, view, r, &range)) return false;
    if (write && !image_storage(&im, range.addr, range.size, [&](uint64_t addr, uint64_t size) {
            return all_cpu_visible(v, addr, size);
        })) return false;
    bool guest = false;
    if (!image_storage(&im, range.addr, range.size, [&](uint64_t addr, uint64_t size) {
            return each_pool_span(v, addr, size, [&](uint64_t sa, uint64_t sn, const PoolBuf *p) {
                if (!p || !p->cpu_visible) return true;
                guest = true;
                return vk_mem_import_cpu_access(v, sa, sn, write) && write_owned_storage(v, {{sa, sn}});
            });
        }) || !guest || !split_texels(v, &im, view, r, lin, row, slice, write, nullptr, nullptr)) return false;
    if (write) image_storage(&im, range.addr, range.size, [&](uint64_t addr, uint64_t size) {
        vk_img_mark_storage(v, addr, size, TEX_OTHER);
        return true;
    });
    return true;
}

// Shader notifications give a possible byte range. Compare the raw guest layers before
// spending staging space or converting them. Rendered layers have a separate source of truth.
static bool hash_guest_level(Vk *v, const Img *im, const uint8_t *base, uint32_t l, uint32_t layers,
                             const LevelLayout &L, uint64_t &hash) {
    hash = 0xcbf29ce484222325ull;
    return guest_layers(im, l, layers, [&](uint32_t first, uint32_t count) {
        for (uint32_t layer = first; layer < first + count; ++layer) {
            const uint64_t offset = (uint64_t)layer * im->d.layer_size + L.offset;
            if (offset > im->d.size || L.size > im->d.size - offset) return false;
            hash = (hash ^ layer) * 0x100000001b3ull;
            if (base) hash = (hash ^ vk_mirror_page_hash(base + offset, L.size)) * 0x100000001b3ull;
            else if (!image_storage(im, offset, L.size, [&](uint64_t a, uint64_t size) {
                return each_pool_span(v, a, size, [&](uint64_t sa, uint64_t sn, const PoolBuf *p) {
                    const uint64_t span_hash = p && p->cpu_visible
                        ? vk_mirror_page_hash(reinterpret_cast<const void *>(uintptr_t(sa)), sn)
                        : sn ^ 0x9e3779b97f4a7c15ull;
                    hash = (hash ^ span_hash) * 0x100000001b3ull;
                    return true;
                });
            })) return false;
        }
        return true;
    });
}

// With the writer in this part, a plain pitch image can consume the import directly in queue order.
static uint64_t copy_import_image(Vk *v, VkCommandBuffer cb, Img *im) {
    const CgImage &d = im->d;
    if (d.target != 1 || !d.linear || d.levels > 1 || im->layers != 1 || d.samples > 1 ||
        im->runs || im->astc_bw || (im->owned && !im->owned->empty()))
        return 0;
    const FormatInfo f = format_info(d.format);
    if (f.bw != 1 || f.bh != 1) return 0;
    LevelLayout l;
    if (!level_layout(&d, 0, &l) || l.w != d.width || l.h != d.height || !l.bpb ||
        !l.size || l.size > d.size) return 0;
    const uint32_t stride = d.stride ? d.stride : l.row_bytes;
    if (stride < l.row_bytes || stride % l.bpb) return 0;
    const PoolBuf *pool = vk_mem_find(v, d.addr, l.size);
    if (!pool || pool->kind != POOL_IMPORTED || !pool->cpu_visible || !pool->buf) return 0;
    const uint64_t offset = d.addr - pool->addr;
    if (offset % 4 || offset % l.bpb) return 0;
    if (im->dirty == 2) barrier_img(v, cb, im, VK_IMAGE_LAYOUT_UNDEFINED);
    else vk_barrier_all(cb);
    const VkBufferImageCopy copy = {offset, stride / l.bpb, 0, {im->aspects, 0, 0, 1},
                                   {0, 0, 0}, {d.width, d.height, 1}};
    vkCmdCopyBufferToImage(cb, pool->buf, im->img, VK_IMAGE_LAYOUT_GENERAL, 1, &copy);
    im->raw_hash_valid = 0;
    if (v->batch) v->batch->import_count(IF_GPU_IMAGE_COPIES);
    return (uint64_t)l.row_bytes * l.h;
}

struct DetileParams {
    uint32_t source_word, row_bytes, rows, columns, block_height, switch2;
};

static bool ensure_import_tile_layout(Vk *v) {
    if (v->import_detile_layout) return true;
    const VkDescriptorSetLayoutBinding bindings[] = {
        {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT},
    };
    const VkDescriptorSetLayoutCreateInfo set = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr,
        VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR, 2, bindings};
    if (!v->import_detile_set &&
        vkCreateDescriptorSetLayout(v->dev, &set, nullptr, &v->import_detile_set) != VK_SUCCESS) return false;
    const VkPushConstantRange push = {VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(DetileParams)};
    const VkPipelineLayoutCreateInfo layout = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1,
                                               &v->import_detile_set, 1, &push};
    return vkCreatePipelineLayout(v->dev, &layout, nullptr, &v->import_detile_layout) == VK_SUCCESS;
}

static bool create_import_tile_pipeline(Vk *v, const char *name, const uint32_t *code, size_t code_bytes,
                                        bool prebuild, VkPipeline *out) {
    if (!ensure_import_tile_layout(v)) return false;
    const VkShaderModuleCreateInfo shader = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, code_bytes, code};
    VkShaderModule mod = VK_NULL_HANDLE;
    if (vkCreateShaderModule(v->dev, &shader, nullptr, &mod) != VK_SUCCESS) return false;
    const VkPipelineShaderStageCreateInfo stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
                                                   VK_SHADER_STAGE_COMPUTE_BIT, mod, "main", nullptr};
    const VkComputePipelineCreateInfo pipe = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0,
                                              stage, v->import_detile_layout};
#ifdef __PROSPERO__
    prebuild = true;
#endif
    const VkResult result = prebuild ? vk_create_builtin_pipeline(v, name, pipe, out)
        : vkCreateComputePipelines(v->dev, v->pcache, 1, &pipe, nullptr, out);
    vkDestroyShaderModule(v->dev, mod, nullptr);
    if (result != VK_SUCCESS) vk_log(v, "core: %s pipeline creation failed (%d)", name, (int)result);
    return result == VK_SUCCESS;
}

bool vk_import_detile_init(Vk *v, bool prebuild) {
    if (v->import_detile_init) return v->import_detile_pipeline != VK_NULL_HANDLE;
    v->import_detile_init = true;
    return create_import_tile_pipeline(v, "import-detile", import_detile_spv, sizeof(import_detile_spv),
                                       prebuild, &v->import_detile_pipeline);
}

bool vk_import_retile_init(Vk *v, bool prebuild) {
    if (v->import_retile_init) return v->import_retile_pipeline != VK_NULL_HANDLE;
    v->import_retile_init = true;
    return create_import_tile_pipeline(v, "import-retile", import_retile_spv, sizeof(import_retile_spv),
                                       prebuild, &v->import_retile_pipeline);
}

static constexpr uint64_t detile_chunk_bytes = 1ull << 20;

static bool plan_import_detile(Vk *v, const Img *im, const LevelLayout &l, uint32_t layer, DetileSource &src) {
    const auto &limits = v->props.limits;
    // Each shader lane loads a word. A short mip row may use only part of its
    // last word; the rest is in the same GOB and Vulkan skips the padding.
    const uint64_t pitch = (l.row_bytes + 3ull) & ~3ull;
    const uint64_t bytes = pitch * l.h;
    if (!bytes || !l.bpb || pitch % l.bpb || l.td ||
        (layer && im->d.layer_size > UINT64_MAX / layer) ||
        bytes > limits.maxStorageBufferRange || bytes > UINT32_MAX ||
        (l.row_bytes + 63ull) / 64 > limits.maxComputeWorkGroupCount[0] ||
        (l.h + 3ull) / 4 > limits.maxComputeWorkGroupCount[1]) return false;
    const uint64_t layer_base = (uint64_t)layer * im->d.layer_size;
    if (layer_base > im->d.size || l.offset > im->d.size - layer_base ||
        l.size > im->d.size - layer_base - l.offset) return false;
    const uint64_t addr = im->d.addr + layer_base + l.offset;
    const PoolBuf *pool = vk_mem_find(v, addr, l.size);
    if (!pool || pool->kind != POOL_IMPORTED || !pool->buf) return false;
    const uint64_t offset = addr - pool->addr, alignment = limits.minStorageBufferOffsetAlignment;
    const uint64_t start = offset & ~(alignment - 1), prefix = offset - start;
    if ((offset & 3) || prefix + l.size > limits.maxStorageBufferRange || prefix + l.size > UINT32_MAX) return false;
    if (!vk_import_detile_init(v, false)) return false;
    constexpr VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                         VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    // Reserve before queuing. A failed larger allocation can still use a smaller scratch buffer.
    if (bytes > v->import_detile_size &&
        !ensure_buf(v, &v->import_detile_buf, &v->import_detile_a, &v->import_detile_size, bytes, usage, detile_chunk_bytes) &&
        !ensure_buf(v, &v->import_detile_buf, &v->import_detile_a, &v->import_detile_size, bytes, usage, 64ull << 10))
        return false;
    const uint32_t row_length = pitch == l.row_bytes ? 0 : (uint32_t)(pitch / l.bpb) * format_info(im->d.format).bw;
    src = {{pool->buf, start, prefix + l.size}, (uint32_t)(prefix / 4), (uint32_t)pitch, row_length};
    return true;
}

uint64_t DetileBatch::append(Vk *v, VkCommandBuffer cb, Img *im, uint32_t level, uint32_t layer,
                             const LevelLayout &l, const DetileSource &src, bool speculative) {
    static const bool batch_detiles = [] {
        const char *setting = getenv("CG_VK_BATCH_IMPORT_DETILE");
        return !setting || atoi(setting) != 0;
    }();
    const uint64_t bytes = (uint64_t)src.row_bytes * l.h;
    const uint64_t align = std::lcm(std::max<uint64_t>(256, v->props.limits.minStorageBufferOffsetAlignment),
                                    (uint64_t)l.bpb);
    const uint64_t cap = std::min(v->import_detile_size, std::max(detile_chunk_bytes, bytes));
    uint64_t offset = ((scratch_used + align - 1) / align) * align;
    if (!batch_detiles || offset + bytes > cap) {
        flush(v, cb);
        offset = 0;
    }
    jobs.push_back({im, level, layer, l, src, offset, bytes, speculative});
    scratch_used = offset + bytes;
    return bytes;
}

void DetileBatch::flush(Vk *v, VkCommandBuffer cb) {
    if (jobs.empty()) return;
    const bool profile = v->prof && v->prof_open < 0;
    if (profile) vk_prof_begin(v, VK_PROF_IMPORT_DETILE, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
    vk_barrier_all(cb);   // imported writes and earlier transfers reading scratch
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, v->import_detile_pipeline);
    for (const Job &job : jobs) {
        const auto &src = job.src;
        const auto &l = job.layout;
        const DetileParams push = {src.word, src.row_bytes, l.h, l.gx, l.th, l.gob == CG_GOB_SWITCH2};
        const VkDescriptorBufferInfo dst = {v->import_detile_buf, job.scratch_off, job.bytes};
        const VkWriteDescriptorSet writes[] = {
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 0, 0, 1,
             VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &src.desc},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 1, 0, 1,
             VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dst},
        };
        vkCmdPushDescriptorSetKHR(cb, VK_PIPELINE_BIND_POINT_COMPUTE, v->import_detile_layout, 0, 2, writes);
        vkCmdPushConstants(cb, v->import_detile_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof push, &push);
        vkCmdDispatch(cb, (src.row_bytes + 63) / 64, (l.h + 3) / 4, 1);
    }
    ++v->push_const_gen;
    vk_barrier_all(cb);
    for (size_t i = 0; i < jobs.size();) {
        const Img *im = jobs[i].im;
        regions.clear();
        do {
            const Job &job = jobs[i++];
            regions.push_back({job.scratch_off, job.src.row_length, 0, {im->aspects, job.level, job.layer, 1},
                               {0, 0, 0}, {mip_w(im->d.width, job.level), mip_w(im->d.height, job.level), 1}});
            if (v->import_stats) {
                ++v->import_detile_mips;
                v->import_detile_bytes += job.bytes;
                v->import_detile_padded += job.src.row_length != 0;
                v->import_detile_exact += !job.speculative;
            }
        } while (i < jobs.size() && jobs[i].im == im);
        vkCmdCopyBufferToImage(cb, v->import_detile_buf, im->img, VK_IMAGE_LAYOUT_GENERAL,
                               static_cast<uint32_t>(regions.size()), regions.data());
    }
    if (profile) vk_prof_end(v, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
    jobs.clear();
    scratch_used = 0;
}

void DetileBatch::finish(Vk *v, VkCommandBuffer cb) {
    if (jobs.empty()) return;
    flush(v, cb);
    vk_barrier_all(cb);   // publish the image copies before their readers
}

// Return true if another image owns physical storage that is newer than (or authoritative for)
// any dirty subresource of im. When out is non-null, append the intersecting physical ranges.
static bool find_alias_owners(Vk *v, const Img *im, uint32_t levels, uint32_t only, uint32_t nlayer,
                              std::vector<CgRange> *out) {
    if (!v->owned_subresources) return false;
    std::vector<Img *> hits;
    bool found = false;
    for (uint32_t l = 0; l < levels; ++l) {
        if (only && (l > 31 || !(only >> l & 1))) continue;
        LevelLayout L;
        if (!img_level_layout(im, l, &L)) continue;
        for (uint32_t layer = 0; layer < nlayer; ++layer) {
            const Img::Owned *im_own = find_owned(im, l, layer);
            const uint64_t off = (uint64_t)layer * im->d.layer_size + L.offset;
            image_storage(im, off, L.size, [&](uint64_t a, uint64_t n) {
                if (a < Vk::WB_LIMIT && n <= Vk::WB_LIMIT - a && !vk_may_have_owner(v, a, n))
                    return true;
                hits.clear();
                vk_img_in_range(v, a, n, hits);
                for (Img *other : hits) {
                    if (other == im || !other->owned || other->owned->empty()) continue;
                    for (const Img::Owned &sub : *other->owned) {
                        if (im_own && sub.order <= im_own->order) continue;
                        LevelLayout OL;
                        if (!img_level_layout(other, sub.level, &OL)) continue;
                        const uint64_t ooff = (uint64_t)sub.layer * other->d.layer_size + OL.offset;
                        image_storage(other, ooff, OL.size, [&](uint64_t oa, uint64_t on) {
                            const uint64_t lo = std::max(a, oa), hi = std::min(a + n, oa + on);
                            if (lo < hi) {
                                found = true;
                                if (out) out->push_back({lo, hi - lo});
                            }
                            return out != nullptr || !found;
                        });
                        if (!out && found) return false;
                    }
                }
                return true;
            });
            if (!out && found) return true;
        }
    }
    return found;
}

// Outside any pass: a new image gets its layout; a written one its texels from its storage
static bool prepare_image(Vk *v, VkCommandBuffer cb, Img *im, bool present,
                          bool no_wait = false, uint64_t *budget_bytes = nullptr,
                          bool allow_speculative_detile = true, DetileBatch *detiles = nullptr) {
    if (v->import_merge_pending) {
        if (no_wait || !vk_img_merge_pending(v)) return false;
    }
    if (!im->dirty) return true;
    if (no_wait && im->astc_bw) return false;
    if (im->runs && im->runs->empty()) return false;
    const bool full_guest = image_guest_storage(v, im);
    const bool split_storage = im->runs != nullptr || !full_guest;
    // (a multisampled image never takes its storage: a buffer copy wants a single-sampled image)
    const bool guest = im->d.size && im->d.samples <= 1 && (full_guest || image_any_guest_storage(v, im));
    if (v->strict_import && guest && __atomic_load_n(&v->has_readbacks, __ATOMIC_ACQUIRE)) {
        if (!image_storage(im, 0, im->d.size, [&](uint64_t a, uint64_t n) {
            return each_pool_span(v, a, n, [&](uint64_t sa, uint64_t sn, const PoolBuf *p) {
                if (!p || !p->cpu_visible) return true;
                return no_wait ? !vk_mem_readback_pending(v, sa, sn) : vk_mem_readback_invalidate(v, sa, sn);
            });
        })) return false;
    }
    int color = im->aspects == VK_IMAGE_ASPECT_COLOR_BIT;
    const uint32_t levels = im->d.levels ? im->d.levels : 1;
    const bool is3d = im->d.target == 2;
    uint32_t only = im->dirty == 1 ? im->dirty_levels : 0;   // (0: every level)
    const uint32_t nlayer = is3d ? 1 : im->layers;
    if (v->strict_import && guest && color) {
        std::vector<CgRange> alias_owners;
        if (find_alias_owners(v, im, levels, only, nlayer, no_wait ? nullptr : &alias_owners)) {
            if (no_wait) return false;
            if (detiles) detiles->finish(v, cb);
            const VkCommandBuffer gpu_cb = (!present && !v->cur_in_pass && v->cur_cb == cb && v->cur_frame >= 0)
                ? cb : VK_NULL_HANDLE;
            if (!write_owned_storage(v, std::move(alias_owners), true, nullptr, gpu_cb)) return false;
            if (!im->dirty) return true;
            only = im->dirty == 1 ? im->dirty_levels : 0;
        }
    }
    uint64_t direct_bytes = 0, detile_bytes = 0;
    uint32_t detile = 0;
    struct DetileLayer { DetileSource src; uint32_t layer; };
    std::vector<DetileLayer> detile_layers;
    uint32_t detile_begin[32] = {}, detile_count[32] = {};
    if (v->strict_import && guest && color && v->import_write_seq > v->import_cpu_done) {
        uint64_t writer = 0;
        unsigned wait_kinds = 0;
        const bool record_copy = !split_storage && !present && !v->cur_in_pass && v->cur_cb == cb;
        const bool tiled_copy = record_copy && v->cur_frame >= 0 && v->import_gpu_detile &&
                                (im->d.target == 1 || im->d.target == 4 || im->d.target == 8 || im->d.target == 9) &&
                                !im->d.linear && im->d.samples <= 1 && !im->astc_bw;
        for (uint32_t l = 0; l < levels; ++l) {
            if (only && (l > 31 || !(only >> l & 1))) continue;
            LevelLayout L;
            if (!img_level_layout(im, l, &L)) return false;
            uint64_t mip_writer = 0;
            if (!guest_layers(im, l, nlayer, [&](uint32_t first, uint32_t count) {
                for (uint32_t layer = first; layer < first + count; ++layer) {
                    const uint64_t off = (uint64_t)layer * im->d.layer_size + L.offset;
                    if (!image_storage(im, off, L.size, [&](uint64_t a, uint64_t n) {
                        return each_pool_span(v, a, n, [&](uint64_t sa, uint64_t sn, const PoolBuf *p) {
                            if (p && p->cpu_visible)
                                mip_writer = std::max(mip_writer, vk_mem_import_writer(v, sa, sn, p));
                            return true;
                        });
                    })) return false;
                }
                return true;
            })) return false;
            if (mip_writer <= v->import_cpu_done) continue;
            const uint32_t bit = l < 32 ? 1u << l : 0;
            const bool speculative = (im->uncertain_levels & bit) != 0;
            if (tiled_copy && bit && (!no_wait || allow_speculative_detile || !speculative)) {
                const size_t mark = detile_layers.size();
                uint64_t level_detile_bytes = 0;
                const bool all_ok = guest_layers(im, l, nlayer, [&](uint32_t first, uint32_t count) {
                    for (uint32_t layer = first; layer < first + count; ++layer) {
                        DetileSource src;
                        if (!plan_import_detile(v, im, L, layer, src)) return false;
                        level_detile_bytes += (uint64_t)src.row_bytes * L.h;
                        detile_layers.push_back({src, layer});
                    }
                    return true;
                });
                if (all_ok) {
                    detile |= bit;
                    detile_begin[l] = (uint32_t)mark;
                    detile_count[l] = (uint32_t)(detile_layers.size() - mark);
                    detile_bytes += level_detile_bytes;
                    continue;
                }
                detile_layers.resize(mark);
            }
            if (no_wait) return false;
            // Attribute the blocking marker, including ties among mips that share it.
            if (mip_writer > writer) wait_kinds = 0;
            if (mip_writer >= writer) wait_kinds |= speculative ? 1 : 2;
            writer = std::max(writer, mip_writer);
        }
        if (writer > v->seq_submitted && record_copy)
            direct_bytes = copy_import_image(v, cb, im);
        if (!direct_bytes) {
            if (writer > v->seq_submitted && v->batch && v->batch->profile_import &&
                !v->batch->import_frame[IF_IMAGE_CUTS])
                vk_log(v, "core: import image upload cut addr=%#llx format=%u target=%u linear=%u split=%u "
                          "extent=%ux%u layers=%u detiled=%#x dirty=%#x speculative=%#x writer-part=%llu",
                       (unsigned long long)im->d.addr, (unsigned)im->d.format, (unsigned)im->d.target,
                       (unsigned)im->d.linear, (unsigned)(im->runs != nullptr), im->d.width, im->d.height,
                       nlayer, detile, only, im->uncertain_levels, (unsigned long long)writer);
            const ImportWaitSite site = wait_kinds == 1 ? IMPORT_WAIT_IMAGE_SHADER :
                                        wait_kinds == 2 ? IMPORT_WAIT_IMAGE_EXACT : IMPORT_WAIT_IMAGE_MIXED;
            if (!vk_mem_wait_image_writer(v, writer, site)) return false;
        }
    }
    if (no_wait && guest && color) {
        uint64_t need_staging = 0;
        for (uint32_t l = 0; l < levels; ++l) {
            if (only && (l > 31 || !(only >> l & 1))) continue;
            const uint32_t bit = l < 32 ? 1u << l : 0;
            if (detile & bit) continue;
            LevelLayout L;
            if (!img_level_layout(im, l, &L)) return false;
            const uint32_t nz = is3d ? L.d : 1;
            const uint64_t slice = (uint64_t)L.row_bytes * L.h;
            guest_layers(im, l, nlayer, [&](uint32_t, uint32_t count) {
                need_staging += ((slice * nz * count) + 15) & ~15ull;
                return true;
            });
        }
        if (budget_bytes && need_staging + detile_bytes > *budget_bytes) return false;
        if (need_staging && need_staging > vk_mem_staging_free(v)) return false;
    }
    if (v->observe_images)
        image_storage(im, 0, im->d.size, [&](uint64_t a, uint64_t n) {
            vk_img_observe(v, 1u << IMG_OBS_GPU, a, n, im);
            return true;
        });
    if (v->strict_import) ++v->img_refresh_gen;
    AstcTranscoder *astc = nullptr;
    if (im->astc_bw && guest && color) {
        astc = transcoder(v);
        if (!astc) return false;
    }
    if (present && guest && color) {
        uint64_t size = 0;
        for (uint32_t l = 0; l < levels; ++l) {
            if (only && (l > 31 || !(only >> l & 1))) continue;
            LevelLayout L;
            if (!img_level_layout(im, l, &L)) return false;
            guest_layers(im, l, nlayer, [&](uint32_t, uint32_t count) {
                size += ((uint64_t)L.row_bytes * L.h * (is3d ? L.d : 1) * count + 15) & ~15ull;
                return true;
            });
        }
        if (size > v->present_staging_size) {
            Alloc alloc;
            VkBuffer buf = vk_buffer(v, size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, &alloc);
            if (!buf) return false;
            // The acquire fence wait already retired the previous present's staging.
            if (v->present_staging) {
                vkDestroyBuffer(v->dev, v->present_staging, nullptr);
                vk_free(v, &v->present_staging_alloc);
            }
            v->present_staging = buf, v->present_staging_alloc = alloc, v->present_staging_size = size;
        }
    }
    const bool new_layout = im->dirty == 2 && !direct_bytes;
    if (new_layout) barrier_img(v, cb, im, VK_IMAGE_LAYOUT_UNDEFINED);
    if (!guest || !color) {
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
        im->dirty = 0, im->dirty_levels = 0;
        im->uncertain_levels = im->raw_hash_valid = 0;
        im->refresh_causes = 0;
        vk_barrier_all(cb);
        return true;
    }
    // The layout is now GENERAL even when a level will need another upload.
    im->dirty = 1;
    const uint8_t *base = split_storage ? nullptr : v->strict_import
        ? reinterpret_cast<const uint8_t *>(uintptr_t(im->d.addr)) : vk_encode_bytes(v, im->d.addr, im->d.size);
    if (!split_storage && !base) return false;
    uint32_t remaining = only ? only : levels >= 32 ? UINT32_MAX : (1u << levels) - 1;
    bool ok = true;
    uint64_t bytes = direct_bytes, queued_bytes = 0, present_head = 0;
    DetileBatch local_detiles;
    DetileBatch &batch = detiles ? *detiles : local_detiles;
    bool changed = false;
    if (v->diag_watch_ranges && im->diag_level_hash.size() != levels) im->diag_level_hash.resize(levels);
    VkBuffer staging = present ? v->present_staging : v->staging;
    for (uint32_t l = 0; !direct_bytes && l < levels; l++) {
        if (only && (l > 31 || !(only >> l & 1))) continue;
        LevelLayout L;
        if (!img_level_layout(im, l, &L)) {
            ok = false;
            break;
        }
        const uint32_t bit = l < 32 ? 1u << l : 0;
        if (detile & bit) {
            for (uint32_t i = 0; i < detile_count[l]; ++i) {
                const auto &dl = detile_layers[detile_begin[l] + i];
                queued_bytes += batch.append(v, cb, im, l, dl.layer, L, dl.src, im->uncertain_levels & bit);
            }
            im->raw_hash_valid &= ~bit;
            remaining &= ~bit;
            continue;
        }
        uint64_t input_hash = 0;
        bool hashed = false;
        if (v->strict_import && bit) {
            ImportFrameTimer hash(v->batch ? v->batch->import_time(IF_HASH) : nullptr);
            if (v->batch) {
                v->batch->import_count(IF_HASH_MIPS);
                v->batch->import_count(IF_SPECULATIVE_MIPS, (im->uncertain_levels & bit) != 0);
            }
            hashed = hash_guest_level(v, im, base, l, nlayer, L, input_hash);
        }
        if (hashed && (im->uncertain_levels & im->raw_hash_valid & bit) && im->raw_level_hash[l] == input_hash) {
            remaining &= ~bit;
            if (v->batch) ++v->batch->texture_unchanged;
            continue;
        }
        uint32_t nz = is3d ? L.d : 1;
        uint64_t slice = (uint64_t)L.row_bytes * L.h;
        const bool uploaded = guest_layers(im, l, nlayer, [&](uint32_t first, uint32_t count) {
            uint64_t need = slice * nz * count, so;
            uint8_t *dst;
            if (present) {
                so = present_head;
                dst = static_cast<uint8_t *>(v->present_staging_alloc.map) + so;
                present_head += (need + 15) & ~15ull;
            } else {
                dst = vk_staging(v, need, &so, SM_STAGE_TEXTURE, !no_wait);
            }
            if (!dst) return false;
            if (split_storage) {
                const FormatInfo f = format_info(im->d.format);
                const CgRegion r = {0, 0, 0, int(L.w * f.bw), int(L.h * f.bh), int(nz * count)};
                CgView vw{};
                vw.base_level = (uint16_t)l;
                vw.base_layer = (uint16_t)first;
                if (!f.bpb || !split_texels(v, im, &vw, &r, dst, L.row_bytes, slice, false)) return false;
            } else {
                for (uint32_t layer = 0; layer < count; layer++)
                    deswizzle(&im->d, L, base + (uint64_t)(first + layer) * im->d.layer_size + L.offset, 0, nz,
                              dst + slice * nz * layer, L.row_bytes, slice);
            }
            const uint64_t digest = v->diag_watch_ranges ? vk_mirror_page_hash(dst, need) : 0;
            FormatInfo f = format_info(im->d.format);
            int is1d = im->d.target == 0 || im->d.target == 3;
            if (im->astc_bw) {   // decoded to RGBA8 on the GPU
                if (!upload_astc(v, cb, im, l, count, nz, so, need, L, staging, split_storage, present, astc)) return false;
            } else {
                VkBufferImageCopy c = {so, L.w * f.bw, L.h * f.bh, {im->aspects, l, first, count}, {0, 0, 0},
                                       {mip_w(im->d.width, l), is1d ? 1 : mip_w(im->d.height, l), is3d ? L.d : 1}};
                vkCmdCopyBufferToImage(cb, staging, im->img, VK_IMAGE_LAYOUT_GENERAL, 1, &c);
            }
            if (digest) {
                uint64_t &previous = im->diag_level_hash[l];
                changed |= previous && previous != digest;
                previous = digest;
            }
            bytes += need;
            return true;
        });
        if (!uploaded) { ok = false; im->raw_hash_valid &= ~bit; continue; }
        if (hashed) {
            if (!im->raw_level_hash) im->raw_level_hash = std::make_unique<uint64_t[]>(std::min(levels, 32u));
            im->raw_level_hash[l] = input_hash;
            im->raw_hash_valid |= bit;
        } else im->raw_hash_valid &= ~bit;
        remaining &= ~bit;
    }
    if (!detiles && queued_bytes) local_detiles.finish(v, cb);
    else if (bytes || (new_layout && !queued_bytes) || !v->strict_import) vk_barrier_all(cb);
    bytes += queued_bytes;
    if (v->diag_watch_ranges) vk_watch_account_image_upload(v, im, bytes, changed);
    if (v->trace_loss) v->recording.textures++;
    if (v->batch && (!v->strict_import || bytes)) {
        v->batch->texture_uploads++;
        v->batch->texture_upload_bytes += bytes;
        if (v->strict_import) {
            const unsigned cause = im->refresh_causes ? std::bit_width((unsigned)im->refresh_causes) - 1 : TEX_OTHER;
            auto &refresh = v->batch->texture_refresh[cause];
            ++refresh.count;
            refresh.bytes += bytes;
        }
    }
    im->dirty = !ok;
    im->dirty_levels = !ok && levels <= 32 ? remaining : 0;
    im->uncertain_levels &= im->dirty_levels;
    if (ok) im->refresh_causes = 0;
    if (ok && budget_bytes) *budget_bytes -= std::min(*budget_bytes, bytes);
    return ok;
}

bool vk_img_prepare(Vk *v, VkCommandBuffer cb, Img *im, bool pool_walk) {
    const bool ok = prepare_image(v, cb, im, false);
    if (ok && !pool_walk && im->pool_ref) vk_pool_clear_dirty(v, im);
    return ok;
}

bool vk_img_prepare_ready(Vk *v, VkCommandBuffer cb, Img *im, uint64_t *budget_bytes,
                          bool allow_speculative_detile, DetileBatch *detiles) {
    return prepare_image(v, cb, im, false, true, budget_bytes, allow_speculative_detile, detiles);
}

void vk_img_prepare_overwrite(Vk *v, VkCommandBuffer cb, Img *im) {
    if (im->dirty != 2) return;
    if (im->d.samples > 1 || !image_guest_storage(v, im) || im->aspects != VK_IMAGE_ASPECT_COLOR_BIT) {
        vk_img_prepare(v, cb, im);
        return;
    }
    barrier_img(v, cb, im, VK_IMAGE_LAYOUT_UNDEFINED);
    im->dirty = 1;
}

void vk_img_retire_upload(Vk *v, Img *im, uint32_t level) {
    if (!vk_img_upload_pending(im, level) || level >= 32) return;
    if (v->strict_import) ++v->img_refresh_gen;
    const uint32_t levels = im->d.levels ? im->d.levels : 1;
    const uint32_t all = levels >= 32 ? UINT32_MAX : (1u << levels) - 1;
    im->dirty_levels = (im->dirty_levels ? im->dirty_levels : all) & ~(1u << level);
    im->dirty = im->dirty_levels != 0;
    im->uncertain_levels &= im->dirty_levels;
    if (!im->dirty) {
        im->refresh_causes = 0;
        if (im->pool_ref) vk_pool_clear_dirty(v, im);
    }
}

bool vk_img_prepare_present(Vk *v, VkCommandBuffer cb, Img *im) {
    if (im->runs) vk_img_collect_image_marks(v, im);
    else if (v->strict_import &&
        vk_mem_refresh_image_watch(v, im->d) == ImageWatch::Failed) return false;
    if (im->dirty) vk_barrier_all(cb);
    const bool ok = prepare_image(v, cb, im, true);
    if (ok && im->pool_ref) vk_pool_clear_dirty(v, im);
    return ok;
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
void vk_img_drawn(Vk *v, Img *im, uint32_t nvn_format) {
    if (im->drawn_order || !vk_format_order(v, nvn_format)) return;
    im->drawn_order = true;
    im->cached_view[0] = VK_NULL_HANDLE;   // (its sampled views are others from here on)
    static std::atomic<bool> told{false};
    if (!told.exchange(true))
        vk_log(v, "core: NVN format %#x is drawn to as Vulkan %d, whose components are in other places: texels the guest "
               "writes there or reads back have their channels exchanged", nvn_format, (int)vk_format_dev(v, nvn_format));
}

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
    const int slot = attachment / 2;
    if (attachment != 1 && im->cached_view[slot] && !memcmp(&vw, &im->cached_view_key[slot], sizeof vw))
        return im->cached_view[slot];
    if (attachment == 1 || attachment == 2) vk_img_drawn(v, im, vw.format ? vw.format : im->d.format);
    uint64_t k = fnv(&vw, sizeof vw, (uint64_t)attachment + 1 + (im->drawn_order ? 8 : 0));
    auto cache_view = [&](VkImageView handle) {
        if (attachment != 1) {
            im->cached_view_key[slot] = vw;
            im->cached_view[slot] = handle;
        }
        return handle;
    };
    auto it = im->views.find(k);
    if (it != im->views.end()) return cache_view(it->second);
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
    // (a 16-bit packed format's stand-in: its components are in other places)
    const bool own_format = vw.format && !im->astc_bw && vk_format_dev(v, vw.format) != VK_FORMAT_UNDEFINED;
    const uint8_t *order = im->drawn_order ? nullptr : vk_format_order(v, own_format ? vw.format : im->d.format);
    if (attachment != 1 && attachment != 2 && (!ident || order)) {
        VkComponentSwizzle c[4];
        for (uint32_t i = 0; i < 4; i++) {
            uint32_t s = ident ? 2 + i : vw.swizzle[i] % 6u;
            if (order && s >= 2) s = order[s - 2];
            c[i] = sw[s];
        }
        ci.components = {c[0], c[1], c[2], c[3]};
    }
    uint32_t f = vw.format ? vw.format : im->d.format;
    if (attachment != 1 && attachment != 2 && (f == 0x6d || f == 0x71 || f == 0x76 || f == 0x37 || f == 0x3a || f == 0x99 || f == 0x9b))   // RGBX, RGB5: alpha one
        ci.components.a = VK_COMPONENT_SWIZZLE_ONE;
    VkImageAspectFlags asp = im->aspects;
    if (!attachment && asp == (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT))
        asp = vw.ds_mode == 1 ? VK_IMAGE_ASPECT_STENCIL_BIT : VK_IMAGE_ASPECT_DEPTH_BIT;
    ci.subresourceRange = {asp, base_level, nl, is3d && attachment != 1 ? 0u : base_layer, is3d && attachment != 1 ? 1u : na};
    VkImageView out = VK_NULL_HANDLE;
    if (vkCreateImageView(v->dev, &ci, nullptr, &out) != VK_SUCCESS) {
        vk_log(v, "core: vkCreateImageView failed");
        return VK_NULL_HANDLE;
    }
    im->views.emplace(k, out);
    return cache_view(out);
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
int vk_img_read(Vk *v, const CgImage *d, const CgView *view, const CgRegion *r, uint8_t *dst, uint64_t row, uint64_t img,
                bool refresh_watch, bool backing_writeback) {
    if (!backing_writeback && vk_wait_all(v, "image_readback") != VK_SUCCESS) return 0;
    auto it = v->imgs.find(cg_image_key(d));
    if (it == v->imgs.end()) return vk_img_virtual_texels(v, d, view, r, dst, row, img, false);
    Img *im = it->second;
    if (d->samples > 1) return 0;   // (no copy to a buffer from a multisampled image)
    if (im->astc_bw) return im->runs && vk_img_virtual_texels(v, d, view, r, dst, row, img, false);
    FormatInfo f = format_info(d->format);
    if (!f.bpb || im->aspects != VK_IMAGE_ASPECT_COLOR_BIT) return 0;
    uint32_t level = view ? view->base_level : 0, layer = view ? view->base_layer : 0;
    if (refresh_watch) {
        if (im->runs) vk_img_collect_image_marks(v, im);
        else if (v->strict_import &&
                 vk_mem_refresh_image_watch(v, *d) == ImageWatch::Failed) return 0;
        if (!vk_img_merge_pending(v)) return 0;
    }
    if (!backing_writeback && v->strict_import && vk_img_upload_pending(im, level) && image_any_guest_storage(v, im)) {
        std::vector<CgRange> alias_owners;
        const uint32_t levels = im->d.levels ? im->d.levels : 1;
        const uint32_t nlayer = d->target == 2 ? 1 : im->layers;
        const uint32_t only = level < 32 ? 1u << level : 0;
        if (find_alias_owners(v, im, levels, only, nlayer, &alias_owners) &&
            !write_owned_storage(v, std::move(alias_owners), true))
            return 0;
    }
    if (vk_img_upload_pending(im, level) && im->owned && d->target != 2 && r->d > 1) {
        const uint32_t first = layer + (uint32_t)r->z;
        bool gpu = false, cpu = false;
        for (uint32_t i = 0; i < (uint32_t)r->d; ++i)
            if (owns_layer(im, level, first + i)) gpu = true; else cpu = true;
        if (gpu && cpu) {
            CgRegion part = *r;
            part.d = 1;
            for (int i = 0; i < r->d; ++i) {
                part.z = r->z + i;
                if (!vk_img_read(v, d, view, &part, dst + i * img, row, img)) return 0;
            }
            return 1;
        }
    }
    if (vk_img_upload_pending(im, level) && !owns_layer(im, level, d->target == 2 ? 0 : layer + (uint32_t)r->z)) {
        if (!image_any_guest_storage(v, im)) return 0;
        if (im->runs || !image_guest_storage(v, im))
            return split_texels(v, im, view, r, dst, row, img, false);
        return cg_image_read_texels((const uint8_t *)(uintptr_t)d->addr, d, view, r, dst, row, img);
    }
    uint32_t w = (uint32_t)(r->w > 0 ? r->w : 1), h = (uint32_t)(r->h > 0 ? r->h : 1), nz = (uint32_t)(r->d > 0 ? r->d : 1);
    uint64_t bw = (w + f.bw - 1) / f.bw, bh = (h + f.bh - 1) / f.bh, tight = bw * f.bpb, need = tight * bh * nz;
    Alloc a;
    VkBuffer b = vk_buffer(v, need, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                           VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, &a);
    if (!b) b = vk_buffer(v, need, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, &a);
    if (!b) return 0;
    VkCommandPool pool;
    VkCommandBuffer cb = vk_once_begin(v, &pool);
    if (!cb) {
        vkDestroyBuffer(v->dev, b, nullptr);
        vk_free(v, &a);
        return 0;
    }
    vk_barrier_all(cb);
    int is3d = d->target == 2;
    VkBufferImageCopy c = {0, 0, 0, {im->aspects, level, is3d ? 0 : layer + (uint32_t)r->z, is3d ? 1 : nz},
                           {r->x, r->y, is3d ? r->z : 0}, {w, h, is3d ? nz : 1}};
    vkCmdCopyImageToBuffer(cb, im->img, VK_IMAGE_LAYOUT_GENERAL, b, 1, &c);
    vk_barrier_all(cb);
    if (vk_once_end(v, pool, cb, backing_writeback ? IMPORT_WAIT_IMAGE_OWNER : IMPORT_WAIT_COUNT) != VK_SUCCESS)
        return 0;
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

// Bitmap granules covered by [a, a + n).
static void wb_set(uint64_t *bits, uint64_t a, uint64_t n) {
    if (!n || a >= Vk::WB_LIMIT) return;
    const uint64_t e = a + n > Vk::WB_LIMIT || a + n < a ? Vk::WB_LIMIT : a + n;
    for (uint64_t g = a >> Vk::WB_SHIFT; g <= (e - 1) >> Vk::WB_SHIFT; g++) bits[g / 64] |= 1ull << (g % 64);
}

static bool image_overlaps(const Img *im, uint64_t addr, uint64_t end) {
    auto overlaps = [&](uint64_t a, uint64_t n) { return a < end && addr < a + n; };
    if (!im->runs) return overlaps(im->d.addr, im->d.size);
    for (const auto &r : *im->runs) if (overlaps(r.addr, r.size)) return true;
    return false;
}

static void wb_refresh_any(Vk *v) {
    __atomic_store_n(&v->wb_any, !v->wb_granules.empty(), __ATOMIC_RELEASE);
}

static void wb_ref_range(Vk *v, uint64_t a, uint64_t n, bool mark) {
    if (!n || a >= Vk::WB_LIMIT) return;
    const uint64_t end = a + std::min(n, Vk::WB_LIMIT - a);
    for (uint64_t g = a >> Vk::WB_SHIFT; g <= (end - 1) >> Vk::WB_SHIFT; ++g) {
        auto it = mark ? v->wb_granules.try_emplace(g).first : v->wb_granules.find(g);
        if (!mark && (it == v->wb_granules.end() || !it->second.image_refs)) continue;
        Vk::WbGranule &gr = it->second;
#ifdef __PROSPERO__
        gr.ref_image(v->strict_import ? &v->wb_cpu_pages : nullptr, v->wb_bits, g, a, end, mark);
#else
        if (mark) ++gr.image_refs;
        else --gr.image_refs;
        writeback_publish_bit(v->wb_bits, g, gr.image_refs || gr.hint_mask);
#endif
        if (!gr.image_refs && !gr.hint_mask) v->wb_granules.erase(it);
    }
}

static void wb_sync_image(Vk *v, Img *im) {
    std::vector<CgRange> want;
    if (im->wb_stale && img_writeback_capable(im)) {
        const auto collect = [&](uint64_t a, uint64_t n) {
            return each_writable_span(v, a, n, true, [&](uint64_t sa, uint64_t sn) {
                want.push_back({sa, sn});
                return true;
            });
        };
        if (v->strict_import) {
            if (im->owned)
                for (const Img::Owned &sub : *im->owned)
                    subresource_storage(im, sub.level, sub.layer, sub.layer + 1, collect);
        } else {
            image_storage(im, 0, im->d.size, collect);
        }
    }
    if (want.size() == im->wb_tracked.size() &&
        std::equal(want.begin(), want.end(), im->wb_tracked.begin(), [](const CgRange &a, const CgRange &b) {
            return a.addr == b.addr && a.size == b.size;
        })) {
        im->wb_indexed = !im->wb_tracked.empty();
        return;
    }
    // Publish the new refs first so retained spans stay marked throughout.
    for (const CgRange &r : want) wb_ref_range(v, r.addr, r.size, true);
    for (const CgRange &r : im->wb_tracked) wb_ref_range(v, r.addr, r.size, false);
    im->wb_tracked = std::move(want);
    im->wb_indexed = !im->wb_tracked.empty();
    wb_refresh_any(v);
}

void vk_img_write_back_add(Vk *v, Img *im) {
    if (im->wb_stale || !img_writeback_capable(im)) return;
    im->wb_stale = 1;
    if (!v->incremental_writeback) return;
    if (im->runs) {
        v->wb_stale_virtual_images.insert(im);
    } else {
        v->wb_stale_images.emplace(im->d.addr, im);
    }
    wb_sync_image(v, im);
}

void vk_img_write_back_forget(Vk *v, Img *im) {
    if (v->incremental_writeback && im->wb_stale && img_writeback_capable(im)) {
        for (const CgRange &r : im->wb_tracked) wb_ref_range(v, r.addr, r.size, false);
        im->wb_tracked.clear();
        im->wb_indexed = 0;
        auto erase = [im](auto &index, uint64_t addr) {
            const auto [first, last] = index.equal_range(addr);
            for (auto it = first; it != last;) {
                if (it->second == im) it = index.erase(it);
                else ++it;
            }
        };
        if (im->runs) {
            v->wb_stale_virtual_images.erase(im);
        } else {
            erase(v->wb_stale_images, im->d.addr);
        }
        wb_refresh_any(v);
    }
    im->wb_stale = 0;
}

void vk_img_write_back_pools_changed(Vk *v, uint64_t lo, uint64_t hi) {
    if (!v->incremental_writeback || lo >= hi) return;
    for (auto it = v->wb_stale_images.begin(); it != v->wb_stale_images.end() && it->first < hi; ++it) {
        Img *im = it->second;
        if (im->d.size && (it->first >= lo || im->d.size > lo - it->first)) wb_sync_image(v, im);
    }
    for (Img *im : v->wb_stale_virtual_images)
        if (image_overlaps(im, lo, hi)) wb_sync_image(v, im);
}

static void wb_hint_range(Vk *v, uint64_t a, uint64_t n) {
    if (!n || a >= Vk::WB_LIMIT) return;
    const uint64_t end = a + std::min(n, Vk::WB_LIMIT - a);
    for (uint64_t g = a >> Vk::WB_SHIFT; g <= (end - 1) >> Vk::WB_SHIFT; g++) {
        if (!v->incremental_writeback) {
            writeback_publish_bit(v->wb_bits, g, true);
            continue;
        }
        Vk::WbGranule &gr = v->wb_granules[g];
        if (!gr.hint_mask) v->wb_hinted_granules.push_back(g);
#ifdef __PROSPERO__
        gr.add_hint(v->strict_import ? &v->wb_cpu_pages : nullptr, v->wb_bits, g, a, end);
#else
        gr.hint_mask = 1;
        writeback_publish_bit(v->wb_bits, g, true);
#endif
    }
    __atomic_store_n(&v->wb_any, 1, __ATOMIC_RELEASE);
}

void vk_img_write_back_hint_subresource(Vk *v, const Img *im, uint32_t level, uint32_t first, uint32_t count) {
    if (!img_writeback_capable(im)) return;
    const uint32_t levels = im->d.levels ? im->d.levels : 1;
    const uint32_t total = im->d.target == 2 ? 1 : im->layers;
    const uint32_t layer_first = im->d.target == 2 ? 0 : first;
    if (!count || level >= levels || layer_first >= total) return;
    const uint32_t last = layer_first + std::min(count, total - layer_first);
    subresource_storage(im, level, layer_first, last, [&](uint64_t a, uint64_t n) {
        return each_writable_span(v, a, n, true, [&](uint64_t sa, uint64_t sn) {
            wb_hint_range(v, sa, sn);
            return true;
        });
    });
}

static void wb_hint(Vk *v, const CgImage &img) {
    if (img.samples > 1 || vk_aspects(img.format) != VK_IMAGE_ASPECT_COLOR_BIT) return;
    each_writable_span(v, img.addr, img.size, true, [&](uint64_t sa, uint64_t sn) {
        wb_hint_range(v, sa, sn);
        return true;
    });
}

void vk_img_write_back_hint(Vk *v, const CgImage &img) {
    if (v->strict_import && v->virt && v->virt->has(img.addr)) {
        for (uint64_t off = 0; off < img.size;) {
            uint64_t pa, n;
            const int kind = v->virt->segment(img.addr + off, img.size - off, &pa, &n);
            if (!n) break;
            if (kind == VirtMap::SEG_MAPPED) {
                CgImage part = img;
                part.addr = pa;
                part.size = n;
                wb_hint(v, part);
            }
            off += n;
        }
        return;
    }
    wb_hint(v, img);
}

// Before a batch is submitted: where a stale image (one this batch or an earlier one drew, not copied back yet) lies.
// The next map is built aside and stored a word at a time, so a reader never sees a word cleared that stays set.
void vk_img_write_back_mark(Vk *v) {
    WaitTiming timing("image_writeback_marks");
    if (v->incremental_writeback) {
        if (v->wb_hinted_granules.empty()) return;
        for (uint64_t g : v->wb_hinted_granules) {
            auto it = v->wb_granules.find(g);
            if (it == v->wb_granules.end()) continue;
            Vk::WbGranule &gr = it->second;
#ifdef __PROSPERO__
            gr.clear_hint(v->strict_import ? &v->wb_cpu_pages : nullptr, v->wb_bits, g);
#else
            gr.hint_mask = 0;
            writeback_publish_bit(v->wb_bits, g, gr.image_refs != 0);
#endif
            if (!gr.image_refs) v->wb_granules.erase(it);
        }
        v->wb_hinted_granules.clear();
        wb_refresh_any(v);
        return;
    }
#ifdef __PROSPERO__
    v->wb_next.assign(std::size(v->wb_bits), 0);
    uint64_t *next = v->wb_next.data();
#else
    memset(v->wb_next, 0, sizeof v->wb_next);
    uint64_t *next = v->wb_next;
#endif
    int any = 0;
    for (auto &kv : v->imgs) {
        const Img *im = kv.second;
        if (!im->wb_stale || !img_writeback_capable(im)) continue;
        const auto mark = [&](uint64_t a, uint64_t n) {
            // Marking ineligible spans makes unrelated guest copies in the same granule take the submit lock.
            return each_writable_span(v, a, n, true, [&](uint64_t sa, uint64_t sn) {
                wb_set(next, sa, sn);
                any = 1;
                return true;
            });
        };
        if (v->strict_import) {
            if (im->owned)
                for (const Img::Owned &sub : *im->owned)
                    subresource_storage(im, sub.level, sub.layer, sub.layer + 1, mark);
        } else {
            image_storage(im, 0, im->d.size, mark);
        }
    }
    if (!any && !__atomic_load_n(&v->wb_any, __ATOMIC_RELAXED)) return;
    for (size_t i = 0; i < sizeof v->wb_bits / sizeof v->wb_bits[0]; i++)
        if (__atomic_load_n(&v->wb_bits[i], __ATOMIC_RELAXED) != next[i])
            __atomic_store_n(&v->wb_bits[i], next[i], __ATOMIC_RELEASE);
    __atomic_store_n(&v->wb_any, any, __ATOMIC_RELEASE);
}

int vk_may_write_back(const Vk *v, uint64_t addr, uint64_t size) {
    if (!size || addr >= Vk::WB_LIMIT || !__atomic_load_n(&v->wb_any, __ATOMIC_ACQUIRE)) return 0;
    const uint64_t e = addr + size > Vk::WB_LIMIT || addr + size < addr ? Vk::WB_LIMIT : addr + size;
    for (uint64_t g = addr >> Vk::WB_SHIFT; g <= (e - 1) >> Vk::WB_SHIFT; g++)
        if (__atomic_load_n(&v->wb_bits[g / 64], __ATOMIC_ACQUIRE) >> (g % 64) & 1) return 1;
    return 0;
}

int vk_img_native_copy_hazard(const Vk *v, uint64_t addr, uint64_t size, [[maybe_unused]] bool detailed) {
#ifdef __PROSPERO__
    if (v->incremental_writeback) {
        if (!size || addr >= Vk::WB_LIMIT || !__atomic_load_n(&v->wb_any, __ATOMIC_ACQUIRE)) return 0;
        const uint64_t end = addr + std::min(size, Vk::WB_LIMIT - addr);
        return detailed ? v->wb_cpu_pages.probe_range<true>(v->wb_bits, addr, end)
                        : v->wb_cpu_pages.probe_range<false>(v->wb_bits, addr, end);
    }
#endif
    return vk_may_write_back(v, addr, size) ? 2 : 0;
}

struct RetilePlan {
    bool linear = false;
    const PoolBuf *pool = nullptr;
    uint64_t addr = 0, size = 0;
    uint64_t offset = 0;
    uint32_t row_length = 0;
    VkExtent3D extent = {};
    VkDescriptorBufferInfo dst = {};
    uint32_t word = 0, row_bytes = 0, rows = 0, columns = 0, block_height = 0, switch2 = 0;
    uint64_t bytes = 0;
};

static bool plan_import_retile(Vk *v, const Img *im, const LevelLayout &l, uint32_t level, uint32_t layer,
                               RetilePlan &plan) {
    if (im->aspects != VK_IMAGE_ASPECT_COLOR_BIT || im->astc_bw || im->d.samples > 1 ||
        im->d.target == 2 || im->runs || !l.bpb || !l.size) return false;
    if (layer && im->d.layer_size > UINT64_MAX / layer) return false;
    const uint64_t layer_base = (uint64_t)layer * im->d.layer_size;
    if (layer_base > im->d.size || l.offset > im->d.size - layer_base ||
        l.size > im->d.size - layer_base - l.offset) return false;
    const uint64_t addr = im->d.addr + layer_base + l.offset;
    if (addr < im->d.addr) return false;
    const PoolBuf *pool = vk_mem_find(v, addr, l.size);
    if (!pool || pool->kind != POOL_IMPORTED || !pool->buf) return false;
    const uint64_t offset = addr - pool->addr;
    const bool is1d = im->d.target == 0 || im->d.target == 3;
    const VkExtent3D extent = {mip_w(im->d.width, level), is1d ? 1u : mip_w(im->d.height, level), 1u};
    if (im->d.linear) {
        const FormatInfo f = format_info(im->d.format);
        if (f.bw != 1 || f.bh != 1) return false;
        const uint32_t stride = im->d.stride ? im->d.stride : l.row_bytes;
        const uint64_t linear_bytes = (uint64_t)(extent.height - 1) * stride + (uint64_t)extent.width * l.bpb;
        if (stride < l.row_bytes || (stride % l.bpb) || (offset & 3) || (offset % l.bpb) ||
            linear_bytes > l.size) return false;
        plan = {};
        plan.linear = true;
        plan.pool = pool;
        plan.addr = addr;
        plan.size = l.size;
        plan.offset = offset;
        plan.row_length = stride / l.bpb;
        plan.extent = extent;
        return true;
    }
    const auto &limits = v->props.limits;
    const uint64_t bytes = (uint64_t)l.row_bytes * l.h;
    if (l.td || !bytes || (l.row_bytes & 3) || bytes > limits.maxStorageBufferRange || bytes > UINT32_MAX ||
        (l.row_bytes + 63ull) / 64 > limits.maxComputeWorkGroupCount[0] ||
        (l.h + 3ull) / 4 > limits.maxComputeWorkGroupCount[1]) return false;
    const uint64_t alignment = limits.minStorageBufferOffsetAlignment;
    const uint64_t start = offset & ~(alignment - 1), prefix = offset - start;
    if ((offset & 3) || prefix + l.size > limits.maxStorageBufferRange || prefix + l.size > UINT32_MAX) return false;
    if (!vk_import_retile_init(v, false)) return false;
    constexpr VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                         VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    if (bytes > v->import_detile_size &&
        !ensure_buf(v, &v->import_detile_buf, &v->import_detile_a, &v->import_detile_size, bytes, usage, detile_chunk_bytes) &&
        !ensure_buf(v, &v->import_detile_buf, &v->import_detile_a, &v->import_detile_size, bytes, usage, 64ull << 10))
        return false;
    plan = {};
    plan.pool = pool;
    plan.addr = addr;
    plan.size = l.size;
    plan.extent = extent;
    plan.dst = {pool->buf, start, prefix + l.size};
    plan.word = (uint32_t)(prefix / 4);
    plan.row_bytes = l.row_bytes;
    plan.rows = l.h;
    plan.columns = l.gx;
    plan.block_height = l.th;
    plan.switch2 = l.gob == CG_GOB_SWITCH2;
    plan.bytes = bytes;
    return true;
}

static bool write_owned_storage(Vk *v, std::vector<CgRange> ranges, bool collect, CgRange *owned,
                                VkCommandBuffer gpu_cb) {
    struct Job { Img *im; Img::Owned *sub; LevelLayout layout; bool read = false; };
    std::vector<Job> todo;
    std::unordered_set<const Img::Owned *> selected;
    std::vector<Img *> hits, images;
    // Add every intersecting record's full footprint. A request for one side of an image
    // must retire older records on the other side before publishing the newer pixels.
    for (size_t i = 0; i < ranges.size(); ++i) {
        const CgRange range = ranges[i];
        hits.clear();
        vk_img_in_range(v, range.addr, range.size, hits);
        for (Img *im : hits) {
            if (!im->owned || im->owned->empty()) continue;
            for (auto &sub : *im->owned) {
                if (selected.count(&sub)) continue;
                LevelLayout L;
                if (!img_level_layout(im, sub.level, &L)) return false;
                const uint64_t off = (uint64_t)sub.layer * im->d.layer_size + L.offset;
                bool overlaps = false;
                if (!image_storage(im, off, L.size, [&](uint64_t a, uint64_t n) {
                    if (a < range.addr + range.size && range.addr < a + n) {
                        overlaps = true;
                        if (owned && !owned->size) *owned = {a, n};
                    }
                    return true;
                })) return false;
                if (!overlaps) continue;
                selected.insert(&sub);
                todo.push_back({im, &sub, L});
                images.push_back(im);
                image_storage(im, off, L.size, [&](uint64_t a, uint64_t n) {
                    // This search already covers contained ranges.
                    if (a < range.addr || a + n > range.addr + range.size) ranges.push_back({a, n});
                    return true;
                });
            }
        }
    }
    if (todo.empty()) return true;
    ++v->img_refresh_gen;
    ++v->import_write_gen;
    vk_mem_import_drain_cpu(v);
    uint64_t writer = 0;
    for (auto &job : todo) {
        const auto &s = *job.sub;
        const auto &L = job.layout;
        image_storage(job.im, (uint64_t)s.layer * job.im->d.layer_size + L.offset, L.size, [&](uint64_t a, uint64_t n) {
            writer = std::max(writer, vk_mem_import_writer(v, a, n));
            if (v->host.written)
                each_writable_span(v, a, n, false, [&](uint64_t sa, uint64_t sn) {
                    vk_mem_collect_image_marks(v, sa, sn);
                    return true;
                });
            return true;
        });
    }
    for (auto &job : todo) {
        recheck_owned_boundaries(v, *job.sub);
        const auto &s = *job.sub;
        const auto &L = job.layout;
        image_storage(job.im, (uint64_t)s.layer * job.im->d.layer_size + L.offset, L.size, [&](uint64_t a, uint64_t n) {
            if (!s.changed) job.read = true;
            else {
                const auto it = std::lower_bound(s.changed->begin(), s.changed->end(), a,
                                                  [](const CgRange &r, uint64_t p) { return r.addr + r.size <= p; });
                job.read |= it == s.changed->end() || it->addr > a || it->addr + it->size < a + n;
            }
            return true;
        });
        if (!job.read) continue;
        if (v->batch && s.fence == v->batch->fence && v->cur_cb) writer = v->seq_submitted + 1;
    }
    std::sort(todo.begin(), todo.end(), [](const Job &a, const Job &b) { return a.sub->order < b.sub->order; });
    const size_t publish_begin = ranges.size();
    const Img *unchanged = todo.size() == 1 && !todo.front().sub->changed ? todo.front().im : nullptr;
    bool gpu_ordered = gpu_cb && v->strict_import && v->import_gpu_retile &&
                       v->cur_frame >= 0 && !v->cur_in_pass && v->cur_cb == gpu_cb;
    std::vector<RetilePlan> plans;
    if (gpu_ordered) {
        plans.resize(todo.size());
        for (size_t i = 0; i < todo.size(); ++i) {
            const Job &job = todo[i];
            if (!job.read) continue;
            if (job.sub->changed ||
                !plan_import_retile(v, job.im, job.layout, job.sub->level, job.sub->layer, plans[i])) {
                gpu_ordered = false;
                break;
            }
        }
    }
    if (gpu_ordered) {
        bool any_copy = false;
        for (size_t i = 0; i < todo.size(); ++i) {
            const Job &job = todo[i];
            const auto &s = *job.sub;
            const auto &L = job.layout;
            const uint64_t off = (uint64_t)s.layer * job.im->d.layer_size + L.offset;
            image_storage(job.im, off, L.size, [&](uint64_t a, uint64_t n) {
                ranges.push_back({a, n});
                return true;
            });
            if (!job.read) continue;
            if (!any_copy) {
                vk_barrier_all(gpu_cb);
                any_copy = true;
            }
            const RetilePlan &plan = plans[i];
            if (plan.linear) {
                const VkBufferImageCopy copy = {plan.offset, plan.row_length, 0,
                                                {job.im->aspects, s.level, s.layer, 1},
                                                {0, 0, 0}, plan.extent};
                vkCmdCopyImageToBuffer(gpu_cb, job.im->img, VK_IMAGE_LAYOUT_GENERAL, plan.pool->buf, 1, &copy);
                vk_barrier_all(gpu_cb);
            } else {
                const VkBufferImageCopy copy = {0, 0, 0,
                                                {job.im->aspects, s.level, s.layer, 1},
                                                {0, 0, 0}, plan.extent};
                vkCmdCopyImageToBuffer(gpu_cb, job.im->img, VK_IMAGE_LAYOUT_GENERAL, v->import_detile_buf, 1, &copy);
                vk_barrier_all(gpu_cb);
                vkCmdBindPipeline(gpu_cb, VK_PIPELINE_BIND_POINT_COMPUTE, v->import_retile_pipeline);
                const VkDescriptorBufferInfo src = {v->import_detile_buf, 0, plan.bytes};
                const VkWriteDescriptorSet writes[] = {
                    {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 0, 0, 1,
                     VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &src},
                    {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 1, 0, 1,
                     VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &plan.dst},
                };
                const DetileParams push = {plan.word, plan.row_bytes, plan.rows, plan.columns,
                                           plan.block_height, plan.switch2};
                vkCmdPushDescriptorSetKHR(gpu_cb, VK_PIPELINE_BIND_POINT_COMPUTE, v->import_detile_layout, 0, 2, writes);
                vkCmdPushConstants(gpu_cb, v->import_detile_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof push, &push);
                vkCmdDispatch(gpu_cb, (plan.row_bytes + 63) / 64, (plan.rows + 3) / 4, 1);
                ++v->push_const_gen;
                vk_barrier_all(gpu_cb);
            }
            vk_mem_import_written(v, plan.pool, plan.addr, plan.size, false, false);
        }
    } else {
        // Close a recording writer on the current command buffer. The ordered copy
        // already waits for submitted writers and readers of its imported destination.
        if (writer > v->seq_submitted) {
            if (v->batch && v->batch->profile_import && !v->batch->import_frame[IF_IMAGE_CUTS])
                vk_log(v, "core: import image ownership writeback cut subresources=%llu writer-part=%llu",
                       (unsigned long long)todo.size(), (unsigned long long)writer);
            if (!vk_mem_wait_image_writer(v, writer, IMPORT_WAIT_IMAGE_OWNER)) return false;
        }
        std::vector<uint8_t> tmp;
        std::vector<uint64_t> pre_hashes;
        GpuWriteBatch gpu_writes;
        bool wrote_guest = false;
        for (const Job &job : todo) {
            Img *im = job.im;
            const auto &s = *job.sub;
            const auto &L = job.layout;
            const uint64_t off = (uint64_t)s.layer * im->d.layer_size + L.offset;
            image_storage(im, off, L.size, [&](uint64_t a, uint64_t n) {
                ranges.push_back({a, n});
                return true;
            });
            if (!job.read) continue;
            const uint32_t slices = im->d.target == 2 ? L.d : 1;
            const uint64_t row = L.row_bytes, slice = row * L.h;
            tmp.resize(slice * slices);
            CgView vw{};
            vw.base_level = (uint16_t)s.level, vw.base_layer = (uint16_t)s.layer, vw.target = 0xff;
            const int is1d = im->d.target == 0 || im->d.target == 3;
            CgRegion r = {0, 0, 0, (int)mip_w(im->d.width, s.level), is1d ? 1 : (int)mip_w(im->d.height, s.level), (int)slices};
            const uint64_t addr = im->d.addr + off;
            pre_hashes.clear();
            if (s.boundaries) {
                pre_hashes.reserve(s.boundaries->size());
                for (const Img::Owned::Boundary &b : *s.boundaries)
                    pre_hashes.push_back(all_cpu_visible(v, b.addr, b.size)
                        ? vk_mirror_page_hash(reinterpret_cast<const void *>(uintptr_t(b.addr)), b.size)
                        : b.hash);
            }
            // The readback submits on the graphics queue and waits for its fence. This
            // also completes every earlier part before we write the guest backing.
            if (!vk_img_read(v, &im->d, &vw, &r, tmp.data(), row, slice, false, true)) return false;
            // Re-collect CPU writes that landed while waiting on the GPU readback fence
            // (skip page marks once an earlier job in this batch has written guest memory).
            if (!wrote_guest && v->host.written) {
                image_storage(im, off, L.size, [&](uint64_t a, uint64_t n) {
                    each_writable_span(v, a, n, false, [&](uint64_t sa, uint64_t sn) {
                        vk_mem_collect_image_marks(v, sa, sn);
                        return true;
                    });
                    return true;
                });
            }
            if (s.boundaries) {
                for (size_t bi = 0; bi < s.boundaries->size(); ++bi) {
                    const Img::Owned::Boundary &b = (*s.boundaries)[bi];
                    if (owned_changed_contains(s, b.addr, b.size)) continue;
                    if (all_cpu_visible(v, b.addr, b.size) &&
                        vk_mirror_page_hash(reinterpret_cast<const void *>(uintptr_t(b.addr)), b.size) != pre_hashes[bi])
                        remember_storage_write(*job.sub, b.addr, b.size);
                }
            }
            bool still_needed = false;
            image_storage(im, off, L.size, [&](uint64_t a, uint64_t n) {
                if (!s.changed) still_needed = true;
                else still_needed |= !owned_changed_contains(s, a, n);
                return true;
            });
            if (!still_needed) continue;
            const bool full_host = !im->runs && !s.changed && all_cpu_visible(v, addr, L.size);
            const bool ok = full_host
                ? image_writeback_texels((uint8_t *)(uintptr_t)im->d.addr, &im->d, &vw, &r, tmp.data(), row, slice, false)
                : split_texels(v, im, &vw, &r, tmp.data(), row, slice, true, s.changed.get(), &gpu_writes);
            if (!ok) return false;
            wrote_guest = true;
        }
        if (!gpu_writes.flush(v)) return false;
    }
    std::sort(images.begin(), images.end(), std::less<Img *>{});
    images.erase(std::unique(images.begin(), images.end()), images.end());
    for (Img *im : images) {
        auto &owned = *im->owned;
        const size_t removed = std::erase_if(owned, [&](const Img::Owned &o) {
            return selected.count(&o) != 0;
        });
        v->owned_subresources = v->owned_subresources >= removed ? v->owned_subresources - (uint32_t)removed : 0;
        im->gpu_levels = 0;
        for (const auto &left : owned)
            if (left.level < 32) im->gpu_levels |= 1u << left.level;
        if (owned.empty()) {
            owner_clear_image(v, im);
            im->gpu_written = 0;
            vk_img_write_back_forget(v, im);
        } else {
            owner_sync_image(v, im);
            if (v->strict_import && v->incremental_writeback) wb_sync_image(v, im);
        }
    }
    for (size_t i = publish_begin; i < ranges.size(); ++i)
        v->import_images_pending |= vk_img_mark_storage(v, ranges[i].addr, ranges[i].size,
                                                        collect ? TEX_WRITEBACK : TEX_MERGE, unchanged);
    return true;
}

// Sample current physical footprints, without staging, waiting, or changing image ownership.
void vk_img_observe(Vk *v, unsigned observers, uint64_t addr, uint64_t size, const Img *skip) {
    struct Span { uint64_t addr, end; unsigned kind; };
    constexpr size_t limit = 4096;
    if (size && (size > UINT64_MAX - addr ||
                 (addr < Vk::WB_LIMIT && size <= Vk::WB_LIMIT - addr && !vk_may_have_owner(v, addr, size)))) return;
    std::vector<Span> spans;
    uint64_t jobs[3]{}, bytes[3]{};
    bool truncated = false;
    auto visit = [&](const Img *im) {
        if (im == skip || !im->owned || truncated) return;
        for (const auto &sub : *im->owned) {
            LevelLayout l;
            if (!img_level_layout(im, sub.level, &l)) continue;
            const uint64_t offset = (uint64_t)sub.layer * im->d.layer_size + l.offset;
            const size_t first = spans.size();
            const bool supported = image_storage(im, offset, l.size, [&](uint64_t a, uint64_t n) {
                if (spans.size() == limit) { truncated = true; return false; }
                spans.push_back({a, a + n, 2});
                return true;
            });
            if (!supported || (size && std::none_of(spans.begin() + first, spans.end(), [&](const Span &s) {
                    return s.addr < addr + size && addr < s.end;
                }))) {
                spans.resize(first);
                continue;
            }
            unsigned kind = 2;   // fallback when an ordered GPU write into the import needs more than one span
            if (spans.size() == first + 1) {
                const PoolBuf *p = vk_mem_find(v, spans[first].addr, l.size);
                const auto f = format_info(im->d.format);
                if (p && p->kind == POOL_IMPORTED && f.bpb && !(spans[first].addr & 3)) {
                    if (im->d.linear && im->d.stride && im->d.stride % f.bpb == 0) kind = 0;
                    else if (!im->d.linear && !l.td && !(l.row_bytes & 3)) kind = 1;
                }
            }
            if (first != spans.size()) {
                ++jobs[kind];
                for (size_t i = first; i < spans.size(); ++i) spans[i].kind = kind;
            }
            if (truncated) break;
        }
    };
    if (size) {
        std::vector<Img *> images;
        vk_img_in_range(v, addr, size, images);
        for (const Img *im : images) visit(im);
    } else if (v->incremental_writeback) {
        for (const auto &[a, im] : v->wb_stale_images) visit(im);
        for (const Img *im : v->wb_stale_virtual_images) visit(im);
    } else {
        for (const auto &[key, im] : v->imgs) visit(im);
    }
    // Classify an overlapping physical byte to the most expensive route that covers it.
    // Jobs are owned mip/layer records, visited once per point.
    struct Edge { uint64_t addr; unsigned kind; int delta; };
    std::vector<Edge> edges;
    edges.reserve(spans.size() * 2);
    for (const Span &s : spans) {
        edges.push_back({s.addr, s.kind, 1});
        edges.push_back({s.end, s.kind, -1});
    }
    std::sort(edges.begin(), edges.end(), [](const Edge &a, const Edge &b) { return a.addr < b.addr; });
    int live[3]{};
    uint64_t prior = 0;
    for (const Edge &edge : edges) {
        const int kind = live[2] ? 2 : live[1] ? 1 : live[0] ? 0 : -1;
        if (kind >= 0) bytes[kind] += edge.addr - prior;
        prior = edge.addr;
        live[edge.kind] += edge.delta;
    }
    for (unsigned i = 0; i < IMG_OBS_COUNT; ++i) {
        if (!(observers >> i & 1)) continue;
        auto &o = v->image_observations[i];
        ++o.points;
        if (truncated) { ++o.truncated; continue; }
        for (unsigned kind = 0; kind < 3; ++kind) o.jobs[kind] += jobs[kind], o.bytes[kind] += bytes[kind];
    }
}

bool vk_img_import_has_owner(Vk *v, uint64_t addr, uint64_t size) {
    if (!size || size > UINT64_MAX - addr || !v->owned_subresources) return false;
    if (addr < Vk::WB_LIMIT && size <= Vk::WB_LIMIT - addr && !vk_may_have_owner(v, addr, size))
        return false;
    static thread_local std::vector<Img *> images;
    images.clear();
    vk_img_in_range(v, addr, size, images);
    for (const Img *im : images) {
        if (!im->owned) continue;
        for (const Img::Owned &sub : *im->owned) {
            LevelLayout l;
            if (!img_level_layout(im, sub.level, &l)) continue;
            bool hit = false;
            image_storage(im, (uint64_t)sub.layer * im->d.layer_size + l.offset, l.size, [&](uint64_t a, uint64_t n) {
                hit |= a < addr + size && addr < a + n;
                return !hit;
            });
            if (hit) return true;
        }
    }
    return false;
}

// The legacy lookup starts at addr - max_span, so a long span can cause many
// unrelated spans to be examined. Share a span-count budget across all ranges,
// including the binary searches when there is more than one range.
template <typename Spans, typename Address>
static bool query_owner_candidates(const Spans &spans, const std::vector<uint64_t> &ends,
                                   uint64_t max_span, std::span<const CgRange> ranges,
                                   Address address, std::vector<Img *> &out) {
    size_t remaining = spans.size();
    if (ranges.size() > 1) remaining -= ranges.size() * std::bit_width(spans.size());
    const size_t base = ends.size() / 2;
    for (const auto &r : ranges) {
        const uint64_t end = r.addr + r.size;
        const uint64_t from = r.addr > max_span ? r.addr - max_span : 0;
        const auto first = std::lower_bound(spans.begin(), spans.end(), from,
                                           [&](const auto &s, uint64_t a) { return address(s) < a; });
        if (remaining < size_t(spans.end() - first) && address(first[remaining]) < end) return false;
        auto it = first;
        for (; it != spans.end() && address(*it) < end; ++it) {
            const uint64_t start = address(*it), span_end = ends[base + (it - spans.begin())];
            if (start < span_end && r.addr < span_end) out.push_back(it->im);
        }
        remaining -= it - first;
    }
    return true;
}

void vk_img_import_texel_owners(Vk *v, std::vector<CgRange> &hits) {
    if (!v->owned_subresources) return;
    const auto ranges = vk_mem_import_texel_ranges(v);
    if (ranges.empty()) return;
    auto visit = [&](const Img *im) {
        if (!im->owned) return;
        for (const Img::Owned &sub : *im->owned) {
            LevelLayout l;
            if (!img_level_layout(im, sub.level, &l)) continue;
            image_storage(im, (uint64_t)sub.layer * im->d.layer_size + l.offset, l.size, [&](uint64_t a, uint64_t n) {
                if (v->batch) v->batch->import_count(IF_OWNER_TEXEL_PROBES);
                const auto &ends = v->import_writable_texel_ends;
                const size_t i = std::lower_bound(ends.begin(), ends.end(), a,
                    [](uint64_t end, uint64_t addr) { return end <= addr; }) - ends.begin();
                if (i < ranges.size() && ranges[i].physical.addr < a + n) hits.push_back({a, n});
                return true;
            });
        }
    };
    // Only images whose storage meets a writable range can own subresources
    // that meet it. The summary below WB_LIMIT rejects ranges with no owner.
    static thread_local std::vector<Img *> cands;
    static thread_local std::vector<CgRange> probe;
    cands.clear();
    probe.clear();
    for (const auto &r : ranges) {
        const uint64_t addr = r.physical.addr, size = r.physical.size;
        if (!size || size > UINT64_MAX - addr) continue;
        if (addr < Vk::WB_LIMIT && size <= Vk::WB_LIMIT - addr && !vk_may_have_owner(v, addr, size)) continue;
        probe.push_back({addr, size});
    }
    if (probe.empty()) return;
    if (v->sweep_owner_images) {
        sync_shader_image_index(v);
        auto select = [&](const auto &spans, const auto &ends, uint64_t max_span, auto address) {
            if (spans.empty()) return;
            if (v->adapt_texel_owners && prefer_texel_query(spans, probe, address, 1)) {
                const size_t begin = cands.size();
                if (query_owner_candidates(spans, ends, max_span, probe, address, cands)) return;
                cands.resize(begin);   // over its budget: the sweep instead
            }
            sweep_candidates(spans, ends, probe, address, [&](const auto &s) { cands.push_back(s.im); });
        };
        select(v->img_spans, v->img_span_ends, v->img_span_max, [](const Vk::ImgSpan &s) { return s.addr; });
        select(v->img_run_spans, v->img_run_ends, v->img_run_max, [](const Vk::ImgRunSpan &s) { return s.run->addr; });
    } else {
        spans_sync(v);
        for (const CgRange &r : probe) vk_img_in_range(v, r.addr, r.size, cands);
    }
    std::sort(cands.begin(), cands.end());
    cands.erase(std::unique(cands.begin(), cands.end()), cands.end());
    if (v->sweep_owners_check) {
        std::vector<Img *> expect;
        for (const CgRange &r : probe) vk_img_in_range(v, r.addr, r.size, expect);
        std::sort(expect.begin(), expect.end());
        expect.erase(std::unique(expect.begin(), expect.end()), expect.end());
        if (expect != cands) {
            vk_log(v, "core: owner candidates differ: the selected path gives %zu, the per-range queries %zu",
                   cands.size(), expect.size());
            for (size_t i = 0; i < std::max(cands.size(), expect.size()); ++i)
                if (i >= cands.size() || i >= expect.size() || cands[i] != expect[i]) {
                    vk_log(v, "core: owner candidate %zu is %p, the per-range queries give %p", i,
                           i < cands.size() ? (void *)cands[i] : nullptr,
                           i < expect.size() ? (void *)expect[i] : nullptr);
                    break;
                }
        }
    }
    for (Img *im : cands)
        if (!v->incremental_writeback || im->wb_stale) visit(im);
}

bool vk_img_import_seed(Vk *v, std::vector<CgRange> ranges) {
    // Raw buffer access needs current bytes from the full owned footprint.
    const VkCommandBuffer gpu_cb = (!v->cur_in_pass && v->cur_cb && v->cur_frame >= 0) ? v->cur_cb : VK_NULL_HANDLE;
    if (write_owned_storage(v, std::move(ranges), true, nullptr, gpu_cb)) return true;
    vk_sync_failed(v, VK_ERROR_INITIALIZATION_FAILED, "imported image ownership seed");
    return false;
}

bool vk_img_merge_pending(Vk *v) {
    if (!v->import_merge_pending) return true;
    if (v->cur_in_pass) return false;
    for (;;) {
        std::vector<CgRange> changed;
        for (const auto &[key, im] : v->imgs) {
            if (!im->owned) continue;
            for (const auto &s : *im->owned)
                if (s.changed) changed.insert(changed.end(), s.changed->begin(), s.changed->end());
        }
        if (changed.empty()) {
            v->import_merge_pending = false;
            ++v->pool_dirty_gen;
            return true;
        }
        if (!write_owned_storage(v, std::move(changed), false)) {
            vk_sync_failed(v, VK_ERROR_INITIALIZATION_FAILED, "image backing merge");
            return false;
        }
    }
}

// Materialize stale colour images after their last GPU writer, preserving newer CPU bytes.
bool vk_img_write_back(Vk *v, uint64_t addr, uint64_t size, CgRange *owned) {
    if (v->strict_import) {
        if (write_owned_storage(v, {{addr, size}}, true, owned)) return true;
        vk_sync_failed(v, VK_ERROR_INITIALIZATION_FAILED, "image writeback");
        return false;
    }
    struct Job { Img *im; std::vector<CgRange> writable_ranges; };
    std::vector<Job> todo;
    uint64_t fence = 0;
    for (auto &kv : v->imgs) {
        Img *im = kv.second;
        if (!im->wb_stale || im->aspects != VK_IMAGE_ASPECT_COLOR_BIT) continue;
        if (!image_overlaps(im, addr, addr + size)) continue;
        if (im->dirty && !im->dirty_levels) {   // (the CPU wrote the storage after the GPU drew: its bytes are the newest)
            vk_img_write_back_forget(v, im);
            continue;
        }
        FormatInfo f = format_info(im->d.format);
        if (!f.bpb || im->astc_bw || im->d.samples > 1 || im->runs) continue;
        std::vector<CgRange> writable_ranges;
        each_writable_span(v, im->d.addr, im->d.size, false, [&](uint64_t sa, uint64_t sn) {
            if (!writable_ranges.empty() && writable_ranges.back().addr + writable_ranges.back().size == sa)
                writable_ranges.back().size += sn;
            else
                writable_ranges.push_back({sa, sn});
            return true;
        });
        if (writable_ranges.empty()) continue;
        todo.push_back({im, std::move(writable_ranges)});
        if (im->wb_fence > fence) fence = im->wb_fence;
    }
    if (todo.empty()) return true;
    if (vk_wait(v, fence, "image_writeback") != VK_SUCCESS) return false;
    std::vector<uint8_t> tmp;
    bool success = true;
    for (const Job &job : todo) {
        Img *im = job.im;
        const bool full_host = image_guest_storage(v, im, true);
        FormatInfo f = format_info(im->d.format);
        int is3d = im->d.target == 2, ok = 1;
        for (uint32_t l = 0; l < (im->d.levels ? im->d.levels : 1) && ok; l++) {
            if (l < 32 && !(im->gpu_levels >> l & 1)) continue;   // (a level the GPU never wrote is the storage's)
            LevelLayout L;
            if (!img_level_layout(im, l, &L)) {
                ok = 0;
                break;
            }
            uint32_t nz = is3d ? L.d : im->layers;
            uint64_t row = (uint64_t)L.w * f.bpb, slice = row * L.h;
            tmp.resize(slice * nz);
            CgView vw;
            memset(&vw, 0, sizeof vw);
            vw.base_level = (uint16_t)l, vw.target = 0xff;
            const int is1d = im->d.target == 0 || im->d.target == 3;
            CgRegion r = {0, 0, 0, (int)mip_w(im->d.width, l), is1d ? 1 : (int)mip_w(im->d.height, l), (int)nz};
            if (!vk_img_read(v, &im->d, &vw, &r, tmp.data(), row, slice)) ok = 0;
            else ok = image_writeback_texels((uint8_t *)(uintptr_t)im->d.addr, &im->d, &vw, &r,
                                             tmp.data(), row, slice, true,
                                             full_host ? nullptr : job.writable_ranges.data(),
                                             full_host ? 0 : job.writable_ranges.size());
        }
        if (ok) vk_img_write_back_forget(v, im);
        else success = false;
    }
    return success;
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

// Each aspect of levels (bits): fn(level, slices, aspect, its offset in the snapshot, its offset in the device buffer,
// its bytes). The snapshot is packed; a buffer copy of depth or stencil starts at a multiple of 4. The buffer's size.
template <class F> static uint64_t ds_each(Img *im, uint32_t levels, const F &fn) {
    uint64_t packed = 0, at = 0;
    for (uint32_t l = 0; l < 32; l++) {
        if (!(levels >> l & 1)) continue;
        LevelLayout L;
        img_level_layout(im, l, &L);
        const uint32_t nz = im->d.target == 2 ? L.d : im->layers;
        for (VkImageAspectFlagBits a : DS_ASPECTS) {
            if (!(im->aspects & a)) continue;
            const uint64_t n = (uint64_t)mip_w(im->d.width, l) * mip_w(im->d.height, l) * nz * ds_bytes(im, a);
            fn(l, nz, a, packed, at, n);
            packed += n, at = (at + n + 3) & ~3ull;
        }
    }
    return at;
}

// The depth and stencil texels of levels (bits) between im and a buffer (to_image: into the image), on a command
// buffer of their own, the GPU idle before
static void ds_copy(Vk *v, VkCommandBuffer cb, Img *im, uint32_t levels, VkBuffer b, int to_image) {
    if (to_image && im->dirty == 2) barrier_img(v, cb, im, VK_IMAGE_LAYOUT_UNDEFINED);
    else vk_barrier_all(cb);
    const int is3d = im->d.target == 2;
    ds_each(im, levels, [&](uint32_t l, uint32_t nz, VkImageAspectFlagBits a, uint64_t, uint64_t at, uint64_t) {
        VkBufferImageCopy c = {at, 0, 0, {(VkImageAspectFlags)a, l, 0, is3d ? 1 : nz}, {0, 0, 0},
                               {mip_w(im->d.width, l), mip_w(im->d.height, l), is3d ? nz : 1}};
        if (to_image) vkCmdCopyBufferToImage(cb, b, im->img, VK_IMAGE_LAYOUT_GENERAL, 1, &c);
        else vkCmdCopyImageToBuffer(cb, im->img, VK_IMAGE_LAYOUT_GENERAL, b, 1, &c);
    });
    vk_barrier_all(cb);
}

static int is_dummy_img(const Vk *v, const Img *im);

uint64_t vk_img_gpu_images(Vk *v, CgCoreImageFn fn, void *u, uint64_t *skipped) {
    if (vk_wait_all(v, "image_snapshot") != VK_SUCCESS) return 0;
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
            const uint64_t size = ds_each(im, bits, [](uint32_t, uint32_t, VkImageAspectFlagBits, uint64_t, uint64_t, uint64_t) {});
            VkBuffer b = vk_buffer(v, size, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                   VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, &a);
            if (!b) {
                skip++;
                continue;
            }
            VkCommandPool pool;
            VkCommandBuffer cb = vk_once_begin(v, &pool);
            if (!cb) {
                vkDestroyBuffer(v->dev, b, nullptr), vk_free(v, &a);
                skip++;
                continue;
            }
            ds_copy(v, cb, im, bits, b, 0);
            if (vk_once_end(v, pool, cb) != VK_SUCCESS) {
                skip++;
                break;
            }
            buf.resize(bytes);
            ds_each(im, bits, [&](uint32_t, uint32_t, VkImageAspectFlagBits, uint64_t packed, uint64_t at, uint64_t n) {
                memcpy(buf.data() + packed, (const uint8_t *)a.map + at, n);
            });
            fn(u, &im->d, bits, buf.data(), bytes);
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
            img_level_layout(im, l, &L);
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
    if (vk_wait_all(v, "image_restore") != VK_SUCCESS) return 0;
    Img *im = vk_img_get(v, d, 0);
    if (!im) return 0;
    uint64_t bytes;
    if (snap_levels(im, levels, &bytes) != levels || !levels || bytes != n) return 0;
    const bool ds = im->aspects != VK_IMAGE_ASPECT_COLOR_BIT;
    const uint64_t size = ds
        ? ds_each(im, levels, [](uint32_t, uint32_t, VkImageAspectFlagBits, uint64_t, uint64_t, uint64_t) {}) : n;
    Alloc a;
    VkBuffer b = vk_buffer(v, size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                           VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, &a);
    if (!b) return 0;
    if (ds)
        ds_each(im, levels, [&](uint32_t, uint32_t, VkImageAspectFlagBits, uint64_t packed, uint64_t at, uint64_t bytes) {
            memcpy((uint8_t *)a.map + at, texels + packed, bytes);
        });
    else memcpy(a.map, texels, n);
    VkCommandPool pool;
    VkCommandBuffer cb = vk_once_begin(v, &pool);
    if (!cb) {
        vkDestroyBuffer(v->dev, b, nullptr);
        vk_free(v, &a);
        return 0;
    }
    if (ds) {
        ds_copy(v, cb, im, levels, b, 1);
        if (vk_once_end(v, pool, cb) != VK_SUCCESS) return 0;
        vkDestroyBuffer(v->dev, b, nullptr);
        vk_free(v, &a);
        im->dirty = 0, im->dirty_levels = 0;   // (depth and stencil are never taken from the storage)
        im->gpu_written = 1, im->gpu_levels |= levels;
        vk_img_write_back_forget(v, im);
        if (im->owned && !im->owned->empty()) {
            const size_t n = im->owned->size();
            v->owned_subresources = v->owned_subresources >= n ? v->owned_subresources - (uint32_t)n : 0;
            owner_clear_image(v, im);
            im->owned->clear();
        }
        return 1;
    }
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
    if (vk_once_end(v, pool, cb) != VK_SUCCESS) return 0;
    vkDestroyBuffer(v->dev, b, nullptr);
    vk_free(v, &a);
    // the other levels are the storage's (uploaded before use); the restored ones are the GPU's, and are not written
    // back over the storage (an image of a texture the game has let go may lie over memory it reused)
    const uint32_t all = (d->levels ? d->levels : 1) >= 32 ? ~0u : (1u << (d->levels ? d->levels : 1)) - 1;
    const uint32_t rest = all & ~levels;
    if (rest) {
        if (!im->dirty && im->pool_ref) {
            im->uncertain_levels = 0;
            vk_pool_queue_dirty(v, im);
        }
        im->dirty = 1, im->dirty_levels = rest;
    } else {
        im->dirty = 0, im->dirty_levels = 0;
        if (im->pool_ref) vk_pool_clear_dirty(v, im);
    }
    im->gpu_written = 1, im->gpu_levels |= levels;
    vk_img_write_back_forget(v, im);
    if (im->owned && !im->owned->empty()) {
        const size_t n = im->owned->size();
        v->owned_subresources = v->owned_subresources >= n ? v->owned_subresources - (uint32_t)n : 0;
        owner_clear_image(v, im);
        im->owned->clear();
    }
    if (v->strict_import) ++v->img_refresh_gen;
    im->raw_hash_valid = im->uncertain_levels = 0;
    im->refresh_causes = 0;
    return 1;
}

void vk_img_storage_writes(Vk *v, const CgShaderReflection *r, int64_t (*handle)(void *u, const CgShaderResource &res, uint32_t k),
                           void *u) {
    if (!r) return;
    auto written = [&](uint32_t id, Img *im) {
        if (v->strict_import && v->batch && v->batch->bt) {
            if (const TexEntry *t = v->batch->bt->texture(id)) {
                vk_img_gpu_wrote(v, im, t->view.base_level, im->d.target == 2 ? 0 : t->view.base_layer,
                                 vk_img_view_layers(im, &t->view, 0));
                return;
            }
        }
        vk_img_gpu_wrote(v, im);
    };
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
            if (id < v->pool_img.size() && v->pool_img[id] &&
                (v->pool_unready.empty() || !v->pool_unready.count(id)))
                written(id, v->pool_img[id]);
        }
        if (any) {   // the handle is not known on the CPU: every image a storage view of which the pools hold
            for (uint32_t id = 0; id < v->pool_img.size(); ++id) {
                Img *im = v->pool_img[id];
                if (im && im->storage && (v->pool_unready.empty() || !v->pool_unready.count(id))) written(id, im);
            }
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
        VkResult r = vkWaitForFences(v->dev, 1, &v->present_fence, VK_TRUE, v->retire_timeout_ns);
        if (vk_sync_failed(v, r, "retire present source")) return;
        v->present_src = VK_NULL_HANDLE;
    }
    if (im->owned) {
        const size_t n = im->owned->size();
        v->owned_subresources = v->owned_subresources >= n ? v->owned_subresources - (uint32_t)n : 0;
    }
    owner_clear_image(v, im);
    img_untrack_unpinned(v, im);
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
                if (im->owned) {
                    const size_t n = im->owned->size();
                    v->owned_subresources = v->owned_subresources >= n ? v->owned_subresources - (uint32_t)n : 0;
                    owner_clear_image(v, im);
                    im->owned->clear();
                }
                img_untrack_unpinned(v, im);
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
    const bool batch_reclaims = v->img_evict_batching && !aggressive;
    if (batch_reclaims) {
        if (v->frame_seq < v->img_next_evict) return 0;
        v->img_next_evict = v->frame_seq + 8;
    }
    const uint64_t min_age = aggressive ? 1 : 60;
    std::vector<Img *> cands;
    uint64_t candidate_bytes = 0;
    {
        ImportDetailScope timing(v->batch, IF_EVICT_SCAN);
        const bool profile = v->batch && v->batch->profile_import;
        if (profile) {
            v->batch->import_count(IF_EVICT_SCANS);
            v->batch->import_count(IF_EVICT_VISITED, aggressive ? v->imgs.size() : v->unpinned_imgs.size());
        }
        auto consider = [&](Img *im) {
            if (is_dummy_img(v, im) || im->gpu_written || im->pool_ref > 0) return;
            if (v->frame_seq < im->last_frame || v->frame_seq - im->last_frame < min_age) return;
            if ((!im->runs || !im->runs->empty()) && !image_guest_storage(v, im)) return;
            cands.push_back(im);
            candidate_bytes += im->a.size;
        };
        if (aggressive)
            for (const auto &kv : v->imgs) consider(kv.second);
        else
            for (Img *im : v->unpinned_imgs) consider(im);
        if (profile) {
            v->batch->import_count(IF_EVICT_CANDIDATES, cands.size());
            v->batch->import_count(IF_EVICT_CANDIDATE_BYTES, candidate_bytes);
        }
    }
    // Collect small reclaims together so sub-MiB returns do not drain the queue.
    // Allocation pressure still scans and reclaims immediately.
    if (cands.empty() || (batch_reclaims && candidate_bytes < (1u << 20))) return 0;
    {
        ImportDetailScope timing(v->batch, IF_EVICT_DRAIN);
        if (v->batch) v->batch->import_count(IF_EVICT_DRAINS);
        if (vk_wait_all(v, "image_eviction") != VK_SUCCESS) return 0;
    }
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
