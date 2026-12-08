// SPDX-License-Identifier: GPL-3.0-or-later
#include <algorithm>
#include <array>
#include "vk_int.h"

namespace cg {

enum WatchClass { ImportedBuffer, MirrorBuffer, QuietTexture, ChangingTexture, GpuImage, Other, WatchClassCount };
static_assert(WatchClassCount == 6);
static const char *const class_names[] = {
    "imported-buffer", "mirror-buffer", "texture-quiet", "texture-changing", "gpu-image", "other"
};

static WatchClass image_class(const Img &im, const PoolBuf *pool) {
    const uint32_t levels = std::max(im.d.levels, 1u);
    const uint32_t mask = levels >= 32 ? UINT32_MAX : (1u << levels) - 1;
    if (!pool || !pool->cpu_visible || pool->no_cpu_write || im.aspects != VK_IMAGE_ASPECT_COLOR_BIT ||
        (im.gpu_written && (im.gpu_levels & mask) == mask && !im.diag_updates)) return GpuImage;
    return im.diag_updates ? ChangingTexture : QuietTexture;
}

static void add(Vk *v, uint64_t addr, const Img *img, WatchMetric metric, uint64_t count) {
    const PoolBuf *pool = vk_mem_find(v, addr, 1);
    const WatchClass cls = img ? image_class(*img, pool) :
        !pool ? Other : pool->kind == POOL_IMPORTED ? ImportedBuffer :
        pool->cpu_visible ? MirrorBuffer : Other;
    v->watch_diag_totals[cls][metric] += count;

    const uint64_t key = img ? img->d.addr : pool ? pool->addr : addr & ~65535ull;
    const uint64_t size = img ? img->d.size : pool ? pool->size : 65536;
    const uint64_t image = img ? img->key : 0;
    auto &ranges = v->watch_diag_ranges;
    const auto id = std::make_tuple(key, image, cls);
    auto it = ranges.find(id);
    if (it == ranges.end()) {
        if (ranges.size() == 8192) {
            ++v->watch_diag_range_dropped;
            return;
        }
        it = ranges.try_emplace(id).first;
    }
    auto &range = it->second;
    range.size = size;
    range.count[metric] += count;
    if (img) {
        range.width = img->d.width;
        range.height = img->d.height;
        range.format = img->d.format;
        range.levels = img->d.levels;
        range.gpu_levels = img->gpu_levels;
        range.updates = img->diag_updates;
        range.interval = img->diag_updates > 1 ?
            double(img->diag_last_update - img->diag_first_update) / (img->diag_updates - 1) : 0.0;
    }
}

static const Img *owner(Vk *v, const std::vector<Img *> &images, uint64_t addr) {
    const PoolBuf *pool = vk_mem_find(v, addr, 1);
    const Img *best = nullptr;
    for (const Img *im : images) {
        if (addr < im->d.addr || addr - im->d.addr >= im->d.size) continue;
        // On an alias, prefer an image whose CPU storage may still be tracked.
        const auto cls = image_class(*im, pool);
        if (!best || std::make_pair(cls == GpuImage, im->key) <
                     std::make_pair(image_class(*best, pool) == GpuImage, best->key)) best = im;
    }
    return best;
}

void vk_watch_account(Vk *v, uint64_t addr, uint64_t size, WatchMetric metric, uint64_t count, const Img *img) {
    if (!v->diag_watch_ranges || !count || !size || size > UINT64_MAX - addr) return;
    if (img) {
        add(v, addr, img, metric, count);
        return;
    }
    std::vector<Img *> images;
    const bool bytes = metric == WATCH_MIRROR_UPLOAD_BYTES || metric == WATCH_QUERY_BYTES;
    vk_img_in_range(v, addr, bytes ? size : 1, images);
    if (!bytes) {
        add(v, addr, owner(v, images, addr), metric, count);
        return;
    }
    std::vector<uint64_t> boundaries{addr, addr + size};
    for (const Img *im : images) {
        boundaries.push_back(std::max(addr, im->d.addr));
        boundaries.push_back(std::min(addr + size, im->d.addr + im->d.size));
    }
    if (metric == WATCH_QUERY_BYTES)
        for (const PoolBuf &p : v->pools) {
            if (p.addr >= addr + size) break;
            if (p.addr + p.size <= addr) continue;
            boundaries.push_back(std::max(addr, p.addr));
            boundaries.push_back(std::min(addr + size, p.addr + p.size));
        }
    std::sort(boundaries.begin(), boundaries.end());
    for (size_t i = 1; i < boundaries.size(); ++i)
        if (boundaries[i] != boundaries[i - 1])
            add(v, boundaries[i - 1], owner(v, images, boundaries[i - 1]), metric, boundaries[i] - boundaries[i - 1]);
}

void vk_watch_account_image_upload(Vk *v, Img *im, uint64_t bytes, bool changed) {
    if (!v->diag_watch_ranges || !bytes) return;
    const uint64_t present = v->watch_diag_present + 1;
    if (changed && im->diag_last_update != present) {
        if (!im->diag_updates) im->diag_first_update = present;
        ++im->diag_updates;
        im->diag_last_update = present;
    }
    vk_watch_account(v, im->d.addr, im->d.size, WATCH_IMAGE_UPLOAD_BYTES, bytes, im);
}

static void log_counts(Vk *v, const char *prefix, const uint64_t *n) {
    vk_log(v, "%s query-starts=%llu queried-bytes=%llu hashes=%llu "
              "mirror-upload-bytes=%llu texture-upload-bytes=%llu", prefix,
           (unsigned long long)n[WATCH_QUERY], (unsigned long long)n[WATCH_QUERY_BYTES],
           (unsigned long long)n[WATCH_HASH], (unsigned long long)n[WATCH_MIRROR_UPLOAD_BYTES],
           (unsigned long long)n[WATCH_IMAGE_UPLOAD_BYTES]);
}

void vk_watch_diag_present(Vk *v, uint64_t present) {
    if (!v->diag_watch_ranges) return;
    v->watch_diag_present = present;
    if (present % 120) return;
    vk_log(v, "core: watch ranges present=%llu dropped-range-samples=%llu",
           (unsigned long long)present, (unsigned long long)v->watch_diag_range_dropped);
    for (unsigned i = 0; i < WatchClassCount; ++i) {
        char name[96];
        snprintf(name, sizeof name, "core: watch class=%s", class_names[i]);
        log_counts(v, name, v->watch_diag_totals[i]);
    }
    // A live GPU target can have no CPU-watch events at all.
    const Img *gpu_example = nullptr;
    for (const auto &[key, im] : v->imgs) {
        if (!im->gpu_written || image_class(*im, vk_mem_find(v, im->d.addr, 1)) != GpuImage) continue;
        if (!gpu_example || std::make_pair(im->d.size, key) > std::make_pair(gpu_example->d.size, gpu_example->key))
            gpu_example = im;
    }
    if (gpu_example) add(v, gpu_example->d.addr, gpu_example, WATCH_IMAGE_UPLOAD_BYTES, 0);

    using Range = decltype(v->watch_diag_ranges)::const_iterator;
    const unsigned limits[] = {1, 1, 2, 2, 1, 1};
    std::array<std::array<Range, 2>, WatchClassCount> top;
    unsigned counts[WatchClassCount]{};
    const auto score = [](Range it) {
        const auto &n = it->second.count;
        return n[WATCH_QUERY] + n[WATCH_HASH] +
               (n[WATCH_MIRROR_UPLOAD_BYTES] + n[WATCH_IMAGE_UPLOAD_BYTES]) / 4096;
    };
    for (auto it = v->watch_diag_ranges.cbegin(); it != v->watch_diag_ranges.cend(); ++it) {
        const unsigned cls = std::get<2>(it->first);
        if (!score(it) && cls != GpuImage) continue;
        auto &ranges = top[cls];
        unsigned &count = counts[cls];
        unsigned pos = 0;
        while (pos < count && score(ranges[pos]) >= score(it)) ++pos;
        if (pos == limits[cls]) continue;
        if (count < limits[cls]) ++count;
        for (unsigned i = count - 1; i > pos; --i) ranges[i] = ranges[i - 1];
        ranges[pos] = it;
    }
    for (unsigned c = 0; c < WatchClassCount; ++c)
        for (unsigned i = 0; i < counts[c]; ++i) {
            const Range it = top[c][i];
            const auto &[addr, key, cls] = it->first;
            const auto &r = it->second;
            char name[320];
            snprintf(name, sizeof name, "core: watch range [%#llx,+%#llx) class=%s image=%#llx %ux%u "
                     "format=%#x levels=%u gpu-levels=%#x update-presents=%llu mean-update-interval=%.2f",
                     (unsigned long long)addr, (unsigned long long)r.size, class_names[cls],
                     (unsigned long long)key, r.width, r.height, r.format, r.levels, r.gpu_levels,
                     (unsigned long long)r.updates, r.interval);
            log_counts(v, name, r.count);
        }
    v->watch_diag_ranges.clear();
    v->watch_diag_range_dropped = 0;
    memset(v->watch_diag_totals, 0, sizeof v->watch_diag_totals);
}

} // namespace cg
