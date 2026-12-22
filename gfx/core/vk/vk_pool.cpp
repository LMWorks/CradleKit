// SPDX-License-Identifier: GPL-3.0-or-later
// The descriptor pools of the Vulkan back end (gfx/core/README.md, "Descriptor pools"): NVN's texture and sampler pools
// mirrored as runtime descriptor arrays in one set (CG_SHADER_POOL_SET of every pipeline layout), which the stages index
// with the handle they load (texture id the low 20 bits, sampler id the next 12). Sampled and storage images have an
// array per view type, each texture written into every view type it can be read as (a 2D texture as 2D and as a
// one-layer 2D array, a cube as cube, cube array and 2D array...), so a stage whose instruction names another view type
// than the texture's reads the same texels instead of an undefined descriptor. Every element is written: stand-ins
// (1x1 images, a 16-byte texel buffer, the default sampler) wherever nothing is registered. The set is update after
// bind and partially bound; entries are written at the start of the batch after they were registered, as the console's
// GPU reads its pools when it runs (a game does not rewrite an entry the GPU still uses).
#include <stdio.h>
#include <stdlib.h>

#include <algorithm>
#include <unordered_set>

#include "vk_int.h"

namespace cg {

namespace {

// The NVN texture target a view type is made from (vk_img.cpp view_type), and its layer count (0: the view's own)
struct ViewOf { uint8_t target; uint16_t layers; };

// The sampled view types a texture of NVN target t (with layers) is written into: the first its own, the rest what a
// stage may read it as. n returned
int sampled_views(uint32_t t, uint32_t layers, int has_cube_array, int out[4], ViewOf vo[4]) {
    int n = 0;
    auto add = [&](int view, uint8_t target, uint16_t nl) { out[n] = view, vo[n] = ViewOf{target, nl}, n++; };
    switch (t) {
    case 0: add(CG_SHADER_POOL_VIEW_1D, 0, 1), add(CG_SHADER_POOL_VIEW_1D_ARRAY, 3, 1); break;
    case 3: add(CG_SHADER_POOL_VIEW_1D_ARRAY, 3, 0), add(CG_SHADER_POOL_VIEW_1D, 0, 1); break;
    case 2: add(CG_SHADER_POOL_VIEW_3D, 2, 0); break;
    case 4: add(CG_SHADER_POOL_VIEW_2D_ARRAY, 4, 0), add(CG_SHADER_POOL_VIEW_2D, 1, 1); break;
    case 5: add(CG_SHADER_POOL_VIEW_2D_MS, 5, 1), add(CG_SHADER_POOL_VIEW_2D_MS_ARRAY, 6, 1); break;
    case 6: add(CG_SHADER_POOL_VIEW_2D_MS_ARRAY, 6, 0), add(CG_SHADER_POOL_VIEW_2D_MS, 5, 1); break;
    case 8:
        add(CG_SHADER_POOL_VIEW_CUBE, 8, 6), add(CG_SHADER_POOL_VIEW_2D_ARRAY, 4, 6);
        if (has_cube_array) add(CG_SHADER_POOL_VIEW_CUBE_ARRAY, 9, 0);
        break;
    case 9:
        if (has_cube_array) add(CG_SHADER_POOL_VIEW_CUBE_ARRAY, 9, 0);
        add(CG_SHADER_POOL_VIEW_CUBE, 8, 6), add(CG_SHADER_POOL_VIEW_2D_ARRAY, 4, 0);
        break;
    default:   // 2D, rectangle
        add(CG_SHADER_POOL_VIEW_2D, 1, 1), add(CG_SHADER_POOL_VIEW_2D_ARRAY, 4, 1);
        break;
    }
    (void)layers;
    return n;
}

// The stand-in images' descriptions: 1x1 RGBA8 in no pool (made cleared), one per sampled view type
CgImage dummy_desc(int view) {
    CgImage d;
    memset(&d, 0, sizeof d);
    static const uint8_t target[CG_SHADER_POOL_VIEWS] = {0, 3, 1, 4, 2, 8, 9, 5, 6};
    d.addr = 0x7fffffe00000ull + (uint64_t)view * 0x1000, d.size = 4 * 6, d.layer_size = 4, d.format = 0x25;
    d.target = target[view], d.width = d.height = d.depth = 1, d.levels = 1, d.layers = 1;
    if (d.target == 8 || d.target == 9) d.layers = 6, d.depth = 6;
    if (d.target == 5 || d.target == 6) d.samples = 4;
    return d;
}

// One batch's writes into the pool set.
struct PoolWrites {
    std::vector<Vk::PoolLogW> w;
    void image(Vk *, uint32_t binding, uint32_t element, VkDescriptorType type, VkImageView view, VkSampler s,
               uint64_t serial = 0) {
        w.push_back({binding, element, type, view, s, VK_NULL_HANDLE, serial});
    }
    void texel(Vk *, uint32_t binding, uint32_t element, VkDescriptorType type, VkBufferView view, uint64_t serial = 0) {
        if (!view) return;
        w.push_back({binding, element, type, VK_NULL_HANDLE, VK_NULL_HANDLE, view, serial});
    }
    void enqueue(Vk *v) {
        if (submit_profile_enabled) v->pool_replay_profile.appended += w.size();
        for (const auto &entry : w) pool_append(v, entry);
        w.clear();
    }
    // Apply the log to the current copy of the set, including the writes it missed.
    bool flush(Vk *v) {
        enqueue(v);
        return v->pool_sets.empty() || pool_apply(v, v->pool_cur);
    }
};

}   // namespace

static uint64_t pool_log_end(const Vk *v) {
    return v->pool_log_base + (v->pool_log.size() - v->pool_log_head);
}

void pool_append(Vk *v, const Vk::PoolLogW &entry) {
    auto &pages = v->pool_latest_seq[entry.binding];
    const uint32_t page = entry.element / Vk::POOL_VALUE_PAGE, slot = entry.element % Vk::POOL_VALUE_PAGE;
    if (page >= pages.size()) pages.resize(page + 1);
    if (!pages[page]) pages[page] = std::make_unique<uint64_t[]>(Vk::POOL_VALUE_PAGE);
    pages[page][slot] = pool_log_end(v);
    v->pool_log.push_back(entry);
}

// An absent entry represents pool_fill's initial value.
static Vk::PoolValue pool_value(const Vk *v, const Vk::PoolSet &ps, const Vk::PoolLogW &l) {
    const auto &pages = ps.values[l.binding];
    const uint32_t page = l.element / Vk::POOL_VALUE_PAGE, slot = l.element % Vk::POOL_VALUE_PAGE;
    if (page < pages.size() && pages[page] && pages[page][slot].handle) return pages[page][slot];
    return v->pool_defaults[l.binding];
}

static void pool_store_values(const Vk *v, Vk::PoolSet &ps, const std::vector<const Vk::PoolLogW *> &pending) {
    uint64_t last_page = UINT64_MAX;
    Vk::PoolValue *values = nullptr;
    for (const auto *entry : pending) {
        const auto &l = *entry;
        const uint32_t page = l.element / Vk::POOL_VALUE_PAGE;
        const uint64_t page_key = (uint64_t)l.binding << 32 | page;
        if (page_key != last_page) {
            auto &pages = ps.values[l.binding];
            if (page >= pages.size()) pages.resize(page + 1);
            if (!pages[page]) pages[page] = std::make_unique<Vk::PoolValue[]>(Vk::POOL_VALUE_PAGE);
            last_page = page_key, values = pages[page].get();
        }
        const auto value = l.value();
        values[l.element % Vk::POOL_VALUE_PAGE] = value == v->pool_defaults[l.binding] ? Vk::PoolValue{} : value;
    }
}

static bool pool_replay_delta() {
    static const bool enabled = [] {
        const char *setting = getenv("CG_VK_POOL_REPLAY_DELTA");
        return !setting || atoi(setting);
    }();
    return enabled;
}

// Copy s of the set up to date with the log; then the log's start that every copy has dropped. A copy left behind by
// more than POOL_LOG_MAX writes is brought up to date at once (after its batches, which it waits for: rare, a copy
// unused for that long)
enum { POOL_LOG_MAX = 1 << 18 };
bool pool_apply(Vk *v, uint32_t s) {
    Vk::PoolSet &ps = v->pool_sets[s];
    const uint64_t end = pool_log_end(v);
    if (ps.applied < end) {
        Batch *const stats = v->batch && v->batch->profile_import ? v->batch : nullptr;
        const uint64_t replay_start = stats ? plat_now_ns() : 0;
        // Only each element's last write: an earlier one may name a view destroyed since (its image went, and the
        // write after it put the stand-in back), which the driver must not be given
        static thread_local std::vector<VkWriteDescriptorSet> out;
        static thread_local std::vector<VkDescriptorImageInfo> ii;
        static thread_local std::vector<VkBufferView> bv;
        static thread_local std::vector<const Vk::PoolLogW *> pending;
        static thread_local std::unordered_set<uint64_t> seen;
        out.clear(), ii.clear(), bv.clear(), pending.clear();
        const bool delta = pool_replay_delta();
        const size_t count = end - ps.applied;
        uint64_t unique = 0, same = 0, default_skips = 0;
        auto entry_at = [&](uint64_t i) -> const Vk::PoolLogW & {
            return v->pool_log[v->pool_log_head + (i - v->pool_log_base)];
        };
        auto emit = [&](const Vk::PoolLogW &l, bool adjacent) {
            const bool texel = l.is_texel();
            if (texel && delta) bv.push_back(l.texel);
            if (!texel) ii.push_back({l.sampler, l.view, VK_IMAGE_LAYOUT_GENERAL});
            if (adjacent) {
                out.back().descriptorCount++;
                return;
            }
            VkWriteDescriptorSet o = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ps.set, l.binding, l.element, 1, l.type};
            if (texel) o.pTexelBufferView = delta ? &bv.back() : &l.texel;
            else o.pImageInfo = &ii.back();
            out.push_back(o);
        };
        if (delta) {
            bool sorted = true;
            uint64_t prev_key = 0;
            for (uint64_t i = ps.applied; i < end; i++) {
                const auto &l = entry_at(i);
                const auto &pages = v->pool_latest_seq[l.binding];
                if (pages[l.element / Vk::POOL_VALUE_PAGE][l.element % Vk::POOL_VALUE_PAGE] != i) continue;
                unique++;
                const auto value = l.value();
                if (value == pool_value(v, ps, l)) {
                    same++;
                    default_skips += value == v->pool_defaults[l.binding];
                    continue;
                }
                const uint64_t key = l.key();
                sorted &= key >= prev_key;
                prev_key = key;
                pending.push_back(&l);
            }
            if (!sorted)
                std::sort(pending.begin(), pending.end(), [](const auto *a, const auto *b) { return a->key() < b->key(); });
            ii.reserve(pending.size());
            bv.reserve(pending.size());
            for (const auto *entry : pending) {
                const auto &l = *entry;
                const bool adjacent = !out.empty() && out.back().dstBinding == l.binding &&
                    out.back().descriptorType == l.type && out.back().dstArrayElement + out.back().descriptorCount == l.element;
                emit(l, adjacent);
            }
        } else {
            ii.reserve(count);
            seen.clear();
            for (uint64_t i = end; i-- > ps.applied;) {
                const auto &l = entry_at(i);
                if (!seen.insert(l.key()).second) continue;
                unique++;
                emit(l, false);
            }
        }
        const uint64_t emitted = unique - same;
        v->pool_writes += emitted;
        if (submit_profile_enabled) {
            auto &profile = v->pool_replay_profile;
            profile.replayed[s] += count;
            profile.unique += unique;
            profile.default_skips += default_skips;
            profile.same += same;
            profile.elements += emitted;
            profile.writes += out.size();
        }
        if (stats) {
            stats->import_count(IF_POOL_REPLAYED, count);
            stats->import_count(IF_POOL_UNIQUE, unique);
            stats->import_count(IF_POOL_EMITTED, emitted);
            stats->import_count(IF_POOL_REPLAY, plat_now_ns() - replay_start);
        }
        if (!out.empty()) {
            // Serialize with queued driver work that references this copy.
            const VkResult drained = v->pool_targeted_drain ? vk_submit_drain_pool(v, ps) : vk_submit_drain(v);
            if (drained != VK_SUCCESS) return false;
            const uint64_t start = stats || submit_profile_enabled ? plat_now_ns() : 0;
            vkUpdateDescriptorSets(v->dev, (uint32_t)out.size(), out.data(), 0, nullptr);
            if (start) {
                const uint64_t elapsed = plat_now_ns() - start;
                if (stats) stats->import_count(IF_POOL_DRIVER, elapsed);
                if (submit_profile_enabled) v->pool_replay_profile.ns += elapsed;
            }
            if (delta) {
                const uint64_t start_store = stats ? plat_now_ns() : 0;
                pool_store_values(v, ps, pending);
                if (stats) stats->import_count(IF_POOL_REPLAY, plat_now_ns() - start_store);
            }
        }
        ps.applied = end;
    }
    uint64_t lo = end;
    for (const Vk::PoolSet &q : v->pool_sets) lo = q.applied < lo ? q.applied : lo;
    // A descriptor version used earlier in the current batch has no submitted fence yet.
    if (end - lo > POOL_LOG_MAX &&
        std::none_of(v->pool_sets.begin(), v->pool_sets.end(), [v](const auto &set) { return set.fence > v->submitted; })) {
        uint64_t done = 0;
        if (v->submitted && vk_sync_failed(v, vk_timeline_poll(v->dev, v->timeline, &done))) return false;
        for (uint32_t k = 0; k < (uint32_t)v->pool_sets.size(); k++)
            if (k != s && v->pool_sets[k].applied < end) {
                const uint64_t fence = v->pool_sets[k].fence;
                if ((fence > done && vk_wait(v, fence, "descriptor_log_catchup", done) != VK_SUCCESS) ||
                    !pool_apply(v, k)) return false;
            }
        lo = end;
    }
    if (lo > v->pool_log_base) {
        v->pool_log_head += lo - v->pool_log_base;
        v->pool_log_base = lo;
        if (v->pool_log_head >= 1024 && v->pool_log_head >= v->pool_log.size() - v->pool_log_head) {
            v->pool_log.erase(v->pool_log.begin(), v->pool_log.begin() + (ptrdiff_t)v->pool_log_head);
            v->pool_log_head = 0;
        }
    }
    return true;
}

// The view of a buffer texture's texels (NVN_TEXTURE_TARGET_BUFFER) as a texel buffer (storage: a storage texel
// buffer, NULL when the format cannot be one); kept for the device's life, by address, size, format and kind.
// retry: set, and nothing kept, when there is no view only for want of a backing pool or of memory
static Vk::TexelView texel_view(Vk *v, const CgImage &img, int storage, bool *retry) {
    FormatInfo f = format_info(img.format);
    // (the device's format; a stand-in with its components in other places has no buffer view: views have no swizzle)
    VkFormat fmt = vk_format_order(v, img.format) ? VK_FORMAT_UNDEFINED : vk_format_dev(v, img.format);
    uint64_t bytes = (uint64_t)img.width * (f.bpb ? f.bpb : 4);
    if (fmt == VK_FORMAT_UNDEFINED || !bytes) return {};
    const Vk::TexelViewKey key{img.addr, bytes, img.format, storage != 0};
    auto it = v->texel_views.find(key);
    if (it != v->texel_views.end()) return it->second;
    VkFormatProperties fp;
    vkGetPhysicalDeviceFormatProperties(v->pd, fmt, &fp);
    VkBufferView bv = VK_NULL_HANDLE;
    const PoolBuf *pb = vk_mem_buf(v, img.addr, bytes);
    // Vulkan 1.3 permits format-dependent offsets. The backing pool buffer carries both texel usage bits,
    // so creating either view must satisfy both effective alignments.
    const auto &a = v->texel_alignment;
    uint64_t align = v->props.limits.minTexelBufferOffsetAlignment;
    if (a.uniformTexelBufferOffsetAlignmentBytes && a.storageTexelBufferOffsetAlignmentBytes && f.bpb) {
        const uint64_t texel = f.bpb % 3 == 0 ? f.bpb / 3 : f.bpb;
        const uint64_t uniform = a.uniformTexelBufferOffsetSingleTexelAlignment
            ? std::min(texel, a.uniformTexelBufferOffsetAlignmentBytes) : a.uniformTexelBufferOffsetAlignmentBytes;
        const uint64_t storage_align = a.storageTexelBufferOffsetSingleTexelAlignment
            ? std::min(texel, a.storageTexelBufferOffsetAlignmentBytes) : a.storageTexelBufferOffsetAlignmentBytes;
        align = std::max(uniform, storage_align);
    }
    if (!align) align = 16;
    int ok = storage ? (fp.bufferFeatures & VK_FORMAT_FEATURE_STORAGE_TEXEL_BUFFER_BIT) != 0
                     : (fp.bufferFeatures & VK_FORMAT_FEATURE_UNIFORM_TEXEL_BUFFER_BIT) != 0;
    const uint64_t offset = pb ? img.addr - pb->addr : 0;
    uint64_t range = 0;
    if (ok && !pb && img.addr) {
        *retry = true;
        return {};
    }
    if (ok && pb && offset % align == 0) {
        uint64_t maxb = (uint64_t)v->props.limits.maxTexelBufferElements * (f.bpb ? f.bpb : 4);
        range = std::min(bytes, maxb);
        VkBufferViewCreateInfo ci = {VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO, nullptr, 0, pb->buf, fmt, offset, range};
        const VkResult made = vkCreateBufferView(v->dev, &ci, nullptr, &bv);
        if (made != VK_SUCCESS) bv = VK_NULL_HANDLE;
        if (made == VK_ERROR_OUT_OF_HOST_MEMORY || made == VK_ERROR_OUT_OF_DEVICE_MEMORY) {
            *retry = true;
            return {};
        }
    }
    const Vk::TexelView view = bv ? Vk::TexelView{bv, ++v->pool_view_serial, pb->buf, range} : Vk::TexelView{};
    v->texel_views.emplace(key, view);
    return view;
}

// A buffer texture whose pool is not registered or could not get its copy yet (vk_mem_buf tries again once memory
// was freed)
static bool texel_unbacked(Vk *v, const CgImage &img) {
    const FormatInfo f = format_info(img.format);
    const uint64_t bytes = (uint64_t)img.width * (f.bpb ? f.bpb : 4);
    return img.addr && bytes && !vk_format_order(v, img.format) && vk_format_dev(v, img.format) != VK_FORMAT_UNDEFINED &&
           !vk_mem_buf(v, img.addr, bytes);
}

int vk_pool_init(Vk *v, const char **why) {
    // the texture arrays' size: asked for (65536 by default), within the device's update-after-bind limits for one
    // stage and one set (nine sampled view types and the texel buffers count as sampled images; five storage view
    // types and the storage texel buffers as storage images), a power of two
    VkPhysicalDeviceVulkan12Properties p12 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES};
    p12.pNext = &v->texel_alignment;
    VkPhysicalDeviceProperties2 pp = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &p12};
    vkGetPhysicalDeviceProperties2(v->pd, &pp);
    v->pool_sync_all = p12.driverID == VK_DRIVER_ID_MESA_KOSMICKRISP;   // (vk_pool_sync)
    if (const char *e = getenv("CG_VK_POOL_SYNC_ALL")) v->pool_sync_all = atoi(e) != 0;
    const uint64_t want = v->cfg->pool_textures ? v->cfg->pool_textures : 65536;
    uint64_t lim = want;
    auto cap = [&](uint64_t limit, uint64_t arrays) {
        if (limit / arrays < lim) lim = limit / arrays;
    };
    cap(p12.maxPerStageDescriptorUpdateAfterBindSampledImages, CG_SHADER_POOL_VIEWS + 2);
    cap(p12.maxDescriptorSetUpdateAfterBindSampledImages, CG_SHADER_POOL_VIEWS + 2);
    cap(p12.maxPerStageDescriptorUpdateAfterBindStorageImages, 6);
    cap(p12.maxDescriptorSetUpdateAfterBindStorageImages, 6);
    cap(p12.maxPerStageUpdateAfterBindResources > 4096 ? p12.maxPerStageUpdateAfterBindResources - 4096 : 0,
        CG_SHADER_POOL_BINDINGS - 1);
    uint32_t n = 1;
    while ((uint64_t)n * 2 <= lim && n < (1u << 20)) n *= 2;
    uint32_t nsamp = 4096;
    if (p12.maxPerStageDescriptorUpdateAfterBindSamplers < nsamp) nsamp = p12.maxPerStageDescriptorUpdateAfterBindSamplers;
    if (n < 1024 || nsamp < 4096) {
        static char b[160];
        snprintf(b, sizeof b, "the device's descriptor indexing limits allow %u textures and %u samplers in the pools", n, nsamp);
        *why = b;
        return 0;
    }
    v->pool_n = n;
    v->pool_guest_limit = n - (v->shader_bounds ? 1u : 0u);
    VkDescriptorSetLayoutBinding bl[CG_SHADER_POOL_BINDINGS];
    VkDescriptorBindingFlags bf[CG_SHADER_POOL_BINDINGS];
    VkDescriptorPoolSize ps[5] = {{VK_DESCRIPTOR_TYPE_SAMPLER, nsamp},
                                  {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, n * CG_SHADER_POOL_VIEWS},
                                  {VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 2 * n},
                                  {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, n * 5},
                                  {VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, n}};
    for (uint32_t b = 0; b < CG_SHADER_POOL_BINDINGS; b++) {
        VkDescriptorType t = b == CG_SHADER_POOL_SAMPLERS ? VK_DESCRIPTOR_TYPE_SAMPLER
                           : b < CG_SHADER_POOL_TEXEL     ? VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE
                           : b == CG_SHADER_POOL_TEXEL || b == CG_SHADER_POOL_TEXEL_CLASS ? VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER
                           : b < CG_SHADER_POOL_STORAGE_TEXEL ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
                                                              : VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER;
        bl[b] = {b, t, b == CG_SHADER_POOL_SAMPLERS ? nsamp : n, VK_SHADER_STAGE_ALL, nullptr};
        bf[b] = VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT | VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT |
                VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT;
    }
    VkDescriptorSetLayoutBindingFlagsCreateInfo fi = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO, nullptr,
                                                      CG_SHADER_POOL_BINDINGS, bf};
    VkDescriptorSetLayoutCreateInfo li = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, &fi,
                                          VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT, CG_SHADER_POOL_BINDINGS, bl};
    if (vkCreateDescriptorSetLayout(v->dev, &li, nullptr, &v->pool_layout)) {
        *why = "no descriptor set layout for the pools";
        return 0;
    }
    // the ring's copies: as many as the pool holds, down to one (which waits for the GPU on a live change, as before).
    // 8 (16 batches in flight: Orbitals' 3D area takes ~3 a frame, and 4 came round onto a batch still running on
    // Windows); 4 on KosmicKrisp (~40 MiB a copy, and its GPU-bound frames never wait for one)
    uint32_t copies = v->pool_sync_all ? 4 : 8;
    if (const char *e = getenv("CG_VK_POOL_SETS")) copies = (uint32_t)atoi(e);
    if (copies < 1) copies = 1;
    if (copies > POOL_SET_LIMIT) copies = POOL_SET_LIMIT;
    for (; copies >= 1; copies--) {
        VkDescriptorPoolSize psk[5];
        for (int i = 0; i < 5; i++) psk[i] = {ps[i].type, ps[i].descriptorCount * copies};
        VkDescriptorPoolCreateInfo pi = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr,
                                         VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT, copies, 5, psk};
        if (vkCreateDescriptorPool(v->dev, &pi, nullptr, &v->pool_pool)) continue;
        v->pool_sets.resize(copies);
        uint32_t got = 0;
        for (; got < copies; got++) {
            VkDescriptorSetAllocateInfo ai = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, v->pool_pool, 1,
                                              &v->pool_layout};
            if (vkAllocateDescriptorSets(v->dev, &ai, &v->pool_sets[got].set)) break;
        }
        if (got == copies) break;
        vkDestroyDescriptorPool(v->dev, v->pool_pool, nullptr);
        v->pool_pool = VK_NULL_HANDLE, v->pool_sets.clear();
    }
    if (!copies) {
        *why = "the pools' descriptor set could not be allocated";
        return 0;
    }
    // The tag view carries both numeric classes and the presence of a real storage view.
    v->pool_tag_buf = vk_buffer(v, sizeof(uint32_t) * std::size(v->pool_tags), VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT,
                                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &v->pool_tag_alloc);
    if (!v->pool_tag_buf) { *why = "no texel class buffer"; return 0; }
    for (unsigned i = 0; i < std::size(v->pool_tags); ++i) {
        VkBufferViewCreateInfo ci = {VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO, nullptr, 0,
                                     v->pool_tag_buf, VK_FORMAT_R32_UINT, 0, 4ull * (i + 1)};
        if (vkCreateBufferView(v->dev, &ci, nullptr, &v->pool_tags[i])) {
            *why = "no texel class view";
            return 0;
        }
    }
    v->pool_cur = 0, v->pool_set = v->pool_sets[0].set;
    vk_log(v, "core: descriptor pools: %u textures (each sampled and storage view type), %u samplers, %u copies", n, nsamp,
           copies);
    return 1;
}

// The stand-ins in every element (the first batch): images made cleared, the texel buffer zeros
static void pool_fill(Vk *v, VkCommandBuffer cb, PoolWrites &wr) {
    CgSampler ds;
    memset(&ds, 0, sizeof ds);
    ds.max_anisotropy = 1;
    VkSampler sampler = vk_sampler(v, &ds);
    VkImageView sampled[CG_SHADER_POOL_VIEWS] = {}, storage[5] = {};
    for (int k = 0; k < CG_SHADER_POOL_VIEWS; k++) {
        CgImage d = dummy_desc(k);
        v->pool_dummy[k] = vk_img_get(v, &d, 0);
        if (!v->pool_dummy[k] || !vk_img_prepare(v, cb, v->pool_dummy[k])) continue;
        if (getenv("CG_DIAG_DUMMY_MAGENTA") && v->pool_dummy[k]->d.samples <= 1) {   // (diagnosis: stand-ins visible)
            VkClearColorValue m = {{1, 0, 1, 1}};
            VkImageSubresourceRange all = {VK_IMAGE_ASPECT_COLOR_BIT, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS};
            vkCmdClearColorImage(cb, v->pool_dummy[k]->img, VK_IMAGE_LAYOUT_GENERAL, &m, 1, &all);
            vk_barrier_all(cb);
        }
        sampled[k] = vk_img_view(v, v->pool_dummy[k], nullptr, 0);
        if (k < 5) storage[k] = vk_img_view(v, v->pool_dummy[k], nullptr, 2);
    }
    v->pool_dummy_buf = vk_buffer(v, 256, VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT,
                                  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, &v->pool_dummy_a);
    if (v->pool_dummy_buf) {
        memset(v->pool_dummy_a.map, 0, 256);
        VkBufferViewCreateInfo ci = {VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO, nullptr, 0, v->pool_dummy_buf,
                                     VK_FORMAT_R8G8B8A8_UNORM, 0, 256};
        vkCreateBufferView(v->dev, &ci, nullptr, &v->pool_dummy_texel);
        ci.format = VK_FORMAT_R32_UINT;
        vkCreateBufferView(v->dev, &ci, nullptr, &v->pool_dummy_storage_texel);
    }
    // one write an array, its infos all the same stand-in
    std::vector<VkDescriptorImageInfo> ii;
    std::vector<VkBufferView> bv;
    std::vector<VkWriteDescriptorSet> w;
    ii.reserve((size_t)CG_SHADER_POOL_BINDINGS * v->pool_n);
    bv.reserve(3 * (size_t)v->pool_n);
    for (uint32_t b = 0; b < CG_SHADER_POOL_BINDINGS; b++) {
        uint32_t cnt = b == CG_SHADER_POOL_SAMPLERS ? 4096 : v->pool_n;
        VkWriteDescriptorSet x = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, b, 0, cnt};
        if (b == CG_SHADER_POOL_TEXEL || b == CG_SHADER_POOL_STORAGE_TEXEL || b == CG_SHADER_POOL_TEXEL_CLASS) {
            VkBufferView view = b == CG_SHADER_POOL_TEXEL_CLASS ? v->pool_tags[0] : b == CG_SHADER_POOL_TEXEL ? v->pool_dummy_texel : v->pool_dummy_storage_texel;
            if (!view) continue;
            size_t at = bv.size();
            bv.insert(bv.end(), cnt, view);
            x.descriptorType = b != CG_SHADER_POOL_STORAGE_TEXEL ? VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER;
            x.pTexelBufferView = &bv[at];
        } else {
            VkDescriptorImageInfo info = {VK_NULL_HANDLE, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_GENERAL};
            if (b == CG_SHADER_POOL_SAMPLERS) info.sampler = sampler, x.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
            else if (b < CG_SHADER_POOL_TEXEL) info.imageView = sampled[b - CG_SHADER_POOL_SAMPLED], x.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
            else info.imageView = storage[b - CG_SHADER_POOL_STORAGE], x.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            if (!info.sampler && !info.imageView) continue;
            size_t at = ii.size();
            ii.insert(ii.end(), cnt, info);
            x.pImageInfo = &ii[at];
        }
        if (x.pTexelBufferView) v->pool_defaults[b] = {(uint64_t)*x.pTexelBufferView, 0};
        else {
            const auto &info = *x.pImageInfo;
            v->pool_defaults[b] = {info.imageView ? (uint64_t)info.imageView : (uint64_t)info.sampler, 0};
        }
        w.push_back(x);
    }
    for (const Vk::PoolSet &ps : v->pool_sets) {   // (every copy: the stand-ins, then the log from its start)
        for (VkWriteDescriptorSet &x : w) x.dstSet = ps.set;
        vkUpdateDescriptorSets(v->dev, (uint32_t)w.size(), w.data(), 0, nullptr);
    }
    (void)wr;
    v->pool_filled = 1;
}

static void pool_reset_bindings(Vk *v, uint32_t id, PoolWrites &wr, uint32_t bindings) {
    if (!bindings) return;
    auto has = [&](uint32_t binding) { return (bindings >> binding) & 1; };
    {
        ImportFrameTimer timing(v->batch ? v->batch->import_time(IF_POOL_VIEWS) : nullptr);
        for (int k = 0; k < CG_SHADER_POOL_VIEWS; k++)
            if (v->pool_dummy[k]) {
                if (has(CG_SHADER_POOL_SAMPLED + k))
                    wr.image(v, CG_SHADER_POOL_SAMPLED + k, id, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                             vk_img_view(v, v->pool_dummy[k], nullptr, 0), VK_NULL_HANDLE);
                if (k < 5 && has(CG_SHADER_POOL_STORAGE + k))
                    wr.image(v, CG_SHADER_POOL_STORAGE + k, id, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                             vk_img_view(v, v->pool_dummy[k], nullptr, 2), VK_NULL_HANDLE);
            }
    }
    if (has(CG_SHADER_POOL_TEXEL_CLASS))
        wr.texel(v, CG_SHADER_POOL_TEXEL_CLASS, id, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, v->pool_tags[0]);
    if (has(CG_SHADER_POOL_TEXEL) && v->pool_dummy_texel)
        wr.texel(v, CG_SHADER_POOL_TEXEL, id, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, v->pool_dummy_texel);
    if (has(CG_SHADER_POOL_STORAGE_TEXEL) && v->pool_dummy_storage_texel)
        wr.texel(v, CG_SHADER_POOL_STORAGE_TEXEL, id, VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, v->pool_dummy_storage_texel);
}

// Strict IMPORT also needs reverse links for demand preparation during a draw.
static bool sparse_pool(const Vk *v) { return v->strict_import || v->sparse_pool; }

void vk_pool_queue_dirty(Vk *v, const Img *im) {
    if (sparse_pool(v)) {
        for (uint32_t id : im->pool_slots) v->pool_dirty_images.insert(id);
        if (v->strict_import && !im->pool_slots.empty()) v->import_images_pending = true;
        ++v->pool_dirty_gen;
        ++v->pool_dirty_add_gen;
    }
}

void vk_pool_clear_dirty(Vk *v, const Img *im) {
    if (sparse_pool(v) && !v->pool_dirty_images.empty())
        for (uint32_t id : im->pool_slots) v->pool_dirty_gen += v->pool_dirty_images.erase(id);
}

static void pool_unlink_image(Vk *v, uint32_t id) {
    Img *im = v->pool_img[id];
    if (!im) return;
    if (sparse_pool(v)) {
        auto &slots = im->pool_slots;
        auto it = std::find(slots.begin(), slots.end(), id);
        *it = slots.back();
        slots.pop_back();
        v->pool_dirty_gen += v->pool_dirty_images.erase(id);
    }
    vk_img_set_pool_ref(v, im, -1);
    v->pool_img[id] = nullptr;
}

static void pool_clear_slot_metadata(Vk *v, uint32_t id) {
    if (id < v->texel_classes.size()) v->texel_classes[id] = 0;
    if (id < v->pool_tex_key.size()) v->pool_tex_key[id] = 0;
    if (!v->pool_unready.empty()) v->pool_unready.erase(id);
    if (id / 64 < v->pool_live_slots.size()) v->pool_live_slots[id / 64] &= ~(1ull << (id % 64));
}

static void pool_reset_slot(Vk *v, uint32_t id, PoolWrites &wr) {
    pool_clear_slot_metadata(v, id);
    if (!sparse_pool(v)) {
        pool_reset_bindings(v, id, wr, UINT32_MAX);
    } else if (id < v->pool_live_bindings.size()) {
        pool_reset_bindings(v, id, wr, v->pool_live_bindings[id]);
        v->pool_live_bindings[id] = 0;
    }
}

// A table entry's identity: its image and view (never 0, which stands for the stand-ins)
static uint64_t pool_entry_key(const TexEntry *t) {
    uint64_t h = t->key ^ 0x9e3779b97f4a7c15ull;
    const uint8_t *b = (const uint8_t *)&t->view;
    for (size_t i = 0; i < offsetof(CgView, pad_); i++) h = (h ^ b[i]) * 0x100000001b3ull;
    return h ? h : 1;
}

static bool pool_view_ready(const Img *im, const CgView &view) {
    if (!im->dirty) return true;
    if (im->dirty == 2 || !im->dirty_levels) return false;
    const uint32_t levels = im->d.levels ? im->d.levels : 1;
    const uint32_t base = std::min<uint32_t>(view.base_level, levels - 1);
    const uint32_t count = view.levels ? std::min<uint32_t>(view.levels, levels - base) : levels - base;
    for (uint32_t level = base; level < base + count; ++level)
        if (vk_img_upload_pending(im, level)) return false;
    return true;
}

static void pool_writable_texel(Vk *v, uint32_t id, bool writable) {
    if (!v->strict_import && !v->fast_texel_writes) return;
    auto &bits = v->pool_writable_texels;
    const uint64_t bit = 1ull << (id % 64);
    if (writable && bits.size() <= id / 64) bits.resize(id / 64 + 1);
    if (id / 64 < bits.size()) {
        if (writable) bits[id / 64] |= bit;
        else bits[id / 64] &= ~bit;
    }
}

// Texture id's elements from its table entry (or the stand-ins when it went)
static void pool_texture_views(Vk *v, VkCommandBuffer cb, const TexEntry *t, uint64_t key, uint32_t id, PoolWrites &wr,
                               bool prepare, bool defer) {
    if (id >= v->pool_guest_limit) {
        if (t) v->pool_overflow++;
        return;
    }
    if (v->pool_img.size() <= id) v->pool_img.resize((size_t)id + 1, nullptr);
    if (v->pool_texel_addr.size() <= id) {
        v->pool_texel_addr.resize((size_t)id + 1, 0);
        v->pool_texel_size.resize((size_t)id + 1, 0);
        v->pool_texel_write_buffer.resize((size_t)id + 1, VK_NULL_HANDLE);
        v->pool_texel_write_size.resize((size_t)id + 1, 0);
    }
    if (v->pool_tex_key.size() <= id) v->pool_tex_key.resize((size_t)id + 1, 0);
    pool_unlink_image(v, id);
    const uint64_t old_texel_addr = v->pool_texel_addr[id], old_write_size = v->pool_texel_write_size[id];
    const VkBuffer old_write_buf = v->pool_texel_write_buffer[id];
    if (v->pool_texel_addr[id] && v->pool_texel_count) v->pool_texel_count--;
    v->pool_texel_addr[id] = v->pool_texel_size[id] = v->pool_texel_write_size[id] = 0;
    if (old_write_buf) pool_writable_texel(v, id, false);
    v->pool_texel_write_buffer[id] = VK_NULL_HANDLE;
    static const int has_cube_array = 1;
    int views[4];
    ViewOf vo[4];

    if (!t) {
        if (old_write_buf) ++v->mirror_texel_epoch;
        return;   // gone: the stand-ins again
    }
    if (t->img.target == 10) {   // a buffer texture: its texels as a texel buffer and, where the format can be, a storage one
        FormatInfo f = format_info(t->img.format);
        bool retry = false;
        const auto tv = texel_view(v, t->img, 0, &retry), sv = texel_view(v, t->img, 1, &retry);
        if (retry && !tv.view && !sv.view) {   // the stand-ins, with no key: vk_pool_sync tries again
            if (old_write_buf) ++v->mirror_texel_epoch;
            v->pool_unsupported++;
            return;
        }
        const uint64_t bpb = f.bpb ? f.bpb : 4;
        v->pool_texel_addr[id] = t->img.addr;
        v->pool_texel_size[id] = t->img.width * bpb;
        v->pool_texel_write_buffer[id] = sv.buffer;
        v->pool_texel_write_size[id] = sv.size;
        if (sv.buffer) pool_writable_texel(v, id, true);
        if (old_write_buf != sv.buffer || (sv.buffer && (old_texel_addr != t->img.addr || old_write_size != sv.size)))
            ++v->mirror_texel_epoch;
        if (t->img.addr) {
            v->pool_texel_count++;
            if (t->img.addr < v->pool_texel_lo) v->pool_texel_lo = t->img.addr;
            const uint64_t te = t->img.addr + v->pool_texel_size[id];
            if (te > v->pool_texel_hi) v->pool_texel_hi = te;
        }
        if (tv.view || !v->strict_import)
            wr.texel(v, CG_SHADER_POOL_TEXEL, id, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
                     tv.view ? tv.view : v->pool_dummy_texel, tv.serial);
        if (sv.view || !v->strict_import)
            wr.texel(v, CG_SHADER_POOL_STORAGE_TEXEL, id, VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER,
                     sv.view ? sv.view : v->pool_dummy_storage_texel, sv.serial);
        const uint32_t type = vk_format(t->img.format) == VK_FORMAT_S8_UINT ? 2 : format_color_type(t->img.format);
        const uint32_t tag = (tv.view ? type : 0) | (sv.view ? (type + 1) << CG_SHADER_TEXEL_CLASS_SHIFT : 0);
        if (tag) wr.texel(v, CG_SHADER_POOL_TEXEL_CLASS, id, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, v->pool_tags[tag]);
        if (tv.view) {
            if (id >= v->texel_classes.size()) v->texel_classes.resize(id + 1);
            v->texel_classes[id] = (uint8_t)(1 + type);
        }
        if (!tv.view) v->pool_unsupported++;
        v->pool_tex_key[id] = key;
        return;
    }
    if (old_write_buf) ++v->mirror_texel_epoch;
    Img *im = vk_img_get(v, &t->img, 0);
    if (!im) {
        v->pool_unsupported++;
        return;
    }
    v->pool_tex_key[id] = key;
    v->pool_img[id] = im;
    vk_img_set_pool_ref(v, im, 1);
    if (!im->pool_view_serial) im->pool_view_serial = ++v->pool_view_serial;
    if (prepare) vk_img_prepare(v, cb, im);
    if (sparse_pool(v)) {
        im->pool_slots.push_back(id);
        if (im->dirty) {
            v->pool_dirty_images.insert(id);
            if (v->strict_import) v->import_images_pending = true;
            ++v->pool_dirty_gen;
            ++v->pool_dirty_add_gen;
        }
    }
    // Initial registration installs the view. Its consumer prepares the image before access.
    if (!defer && !pool_view_ready(im, t->view)) {
        v->pool_unready.insert(id);
        return;
    }
    uint32_t layers = t->view.layers ? t->view.layers : im->layers;
    uint32_t target = t->view.target != 0xff ? t->view.target : t->img.target;
    int n = sampled_views(target, layers, has_cube_array, views, vo);
    ImportFrameTimer timing(v->batch ? v->batch->import_time(IF_POOL_VIEWS) : nullptr);
    for (int i = 0; i < n; i++) {
        CgView cv = t->view;
        cv.target = vo[i].target;
        if (vo[i].layers) cv.layers = vo[i].layers;
        if ((vo[i].target == 8 || vo[i].target == 9) && im->layers % 6) continue;   // (not cube compatible)
        VkImageView view = vk_img_view(v, im, &cv, 0);
        if (view) wr.image(v, CG_SHADER_POOL_SAMPLED + views[i], id, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                           view, VK_NULL_HANDLE, im->pool_view_serial);
        // the storage view types (1D, 1D array, 2D, 2D array, 3D) the same, without swizzle, the first level
        if (views[i] <= CG_SHADER_POOL_VIEW_3D && im->storage) {
            CgView sv = cv;
            memset(sv.swizzle, 0, sizeof sv.swizzle);
            VkImageView s = vk_img_view(v, im, &sv, 2);
            if (s) wr.image(v, CG_SHADER_POOL_STORAGE + views[i], id, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                            s, VK_NULL_HANDLE, im->pool_view_serial);
        }
    }
}

static void pool_texture(Vk *v, VkCommandBuffer cb, const TexEntry *t, uint64_t key, uint32_t id, PoolWrites &wr,
                         bool prepare, bool defer = false) {
    const bool compact = sparse_pool(v) && id < v->pool_guest_limit;
    if (compact) pool_clear_slot_metadata(v, id);
    else if (id < v->pool_guest_limit) pool_reset_slot(v, id, wr);
    const size_t first = wr.w.size();
    pool_texture_views(v, cb, t, key, id, wr, prepare, defer);
    if (v->strict_import && id < v->pool_guest_limit && (v->pool_img[id] || v->pool_texel_addr[id])) {
        if (v->pool_live_slots.size() <= id / 64) v->pool_live_slots.resize(id / 64 + 1);
        v->pool_live_slots[id / 64] |= 1ull << (id % 64);
    }
    if (!compact) return;

    // Each copy starts with stand-ins. Restore only the bindings that lost a live view.
    static_assert(CG_SHADER_POOL_BINDINGS <= 32);
    if (v->pool_live_bindings.size() <= id) v->pool_live_bindings.resize((size_t)id + 1);
    uint32_t live = 0;
    for (size_t i = first; i < wr.w.size(); ++i) live |= 1u << wr.w[i].binding;
    pool_reset_bindings(v, id, wr, v->pool_live_bindings[id] & ~live);
    v->pool_live_bindings[id] = live;
}

uint32_t vk_pool_update_copy(const std::vector<Vk::PoolSet> &sets, uint32_t current, uint64_t batch, uint64_t done) {
    auto idle = [batch, done](const Vk::PoolSet &set) {
        return set.fence <= done && (!batch || set.fence != batch);
    };
    if (idle(sets[current])) return current;
    const uint32_t copies = (uint32_t)sets.size();
    uint32_t oldest = (current + 1) % copies, freshest = copies;
    for (uint32_t i = 1; i < copies; ++i) {
        const uint32_t at = (current + i) % copies;
        const auto &q = sets[at];
        if (q.fence < sets[oldest].fence) oldest = at;
        if (!idle(q)) continue;
        if (freshest == copies || q.applied > sets[freshest].applied ||
            (q.applied == sets[freshest].applied && q.fence < sets[freshest].fence))
            freshest = at;
    }
    return freshest == copies ? oldest : freshest;
}

static bool pool_wait_update(Vk *v, VkCommandBuffer *recording = nullptr) {
    if (vk_submit_terminal(v)) return false;
    const uint64_t batch = v->batch ? v->batch->fence : 0;
    const bool current_reader = batch && v->pool_sets[v->pool_cur].fence == batch;
    if (!current_reader && !v->submitted && !v->seq_submitted) return true;
    v->wait_why = Vk::WAIT_POOL;
    if (v->pool_sets.size() > 1) {
        uint64_t done = 0;
        const VkResult status = vk_timeline_poll(v->dev, v->timeline, &done);
        if (vk_sync_failed(v, status)) {
            v->wait_why = Vk::WAIT_OTHER;
            return false;
        }
        const uint32_t next = vk_pool_update_copy(v->pool_sets, v->pool_cur, batch, done);
        if (next == v->pool_cur) {
            v->wait_why = Vk::WAIT_OTHER;
            return true;
        }
        if (batch && v->pool_sets[next].fence == batch) {
            // The batch cannot complete until recording ends. Retire its recorded readers by part instead.
            const bool retired = vk_mem_split(v) && vk_wait_seq(v, v->seq_submitted, "descriptor_rotation", batch) == VK_SUCCESS;
            if (retired) {
                for (auto &copy : v->pool_sets)
                    if (copy.fence == batch) copy.fence = 0;
                if (recording) *recording = v->cur_cb;
            }
            v->wait_why = Vk::WAIT_OTHER;
            return retired;
        }
        if (v->pool_sets[next].fence > done) {
            submit_count(SM_POOL_ROTATION_WAIT);
            if (vk_wait(v, v->pool_sets[next].fence, "descriptor_rotation", done) != VK_SUCCESS) {
                v->wait_why = Vk::WAIT_OTHER;
                return false;
            }
        }
        v->pool_cur = next, v->pool_set = v->pool_sets[next].set;
        v->pool_switches++;
        if (submit_profile_enabled) v->pool_replay_profile.rotations++;
    } else {
        const VkResult ready = current_reader
            ? (vk_mem_split(v) ? vk_wait_seq(v, v->seq_submitted, "descriptor_single_copy", batch) : VK_ERROR_DEVICE_LOST)
            : vk_wait_all(v, "descriptor_single_copy");
        if (current_reader && ready == VK_SUCCESS) {
            v->pool_sets[v->pool_cur].fence = 0;
            if (recording) *recording = v->cur_cb;
        }
        v->wait_why = Vk::WAIT_OTHER;
        return ready == VK_SUCCESS;
    }
    v->wait_why = Vk::WAIT_OTHER;
    return true;
}

static void sweep_ready_dirty_images(Vk *v, VkCommandBuffer cb, bool allow_speculative_detile) {
    if (!v->strict_import || !v->eager_ready_images || v->import_merge_pending ||
        v->pool_dirty_images.empty() || !v->pool_unready.empty()) return;
    constexpr size_t MAX_SLOTS = 128;
    if (v->pool_dirty_images.size() > MAX_SLOTS) return;
    uint64_t budget = 4ull << 20;
    DetileBatch detiles;
    auto &pending = v->pool_dirty_images;
    for (auto it = pending.begin(); it != pending.end();) {
        const uint32_t id = *it;
        Img *im = v->pool_img[id];
        if (im->dirty) vk_img_prepare_ready(v, cb, im, &budget, allow_speculative_detile, &detiles);
        if (!im->dirty) {
            it = pending.erase(it);
            ++v->pool_dirty_gen;
        }
        else ++it;
    }
    detiles.finish(v, cb);
}

void vk_pool_sweep_ready(Vk *v, VkCommandBuffer cb, Bindless &bt, bool allow_speculative_detile) {
    (void)bt;
    if (!v->strict_import || !v->eager_ready_images || v->import_merge_pending ||
        v->pool_dirty_images.empty() || !v->pool_unready.empty()) return;
    ImportDetailScope detail(v->batch, IF_IMAGE_DETAIL);
    ImportFrameTimer scan(v->batch ? v->batch->import_time(IF_IMAGE_SCAN) : nullptr);
    if (v->batch) v->batch->import_count(IF_SCAN_SLOTS, v->pool_dirty_images.size());
    sweep_ready_dirty_images(v, cb, allow_speculative_detile);
    if (!v->import_merge_pending && v->pool_dirty_images.empty()) v->import_images_pending = false;
}

void vk_pool_sync(Vk *v, VkCommandBuffer cb, Bindless &bt, const std::vector<uint32_t> *sampled,
                  bool allow_eager, bool allow_speculative_detile) {
    ImportDetailScope detail(v->strict_import ? v->batch : nullptr, IF_IMAGE_DETAIL);
    static thread_local PoolWrites wr;
    static thread_local std::vector<std::pair<uint32_t, uint64_t>> textures;
    static thread_local std::vector<uint32_t> samp_ids;
    static thread_local std::vector<VkSampler> samp_new;
    static thread_local std::vector<uint32_t> texel_retry;   // buffer textures left on the stand-ins for now
    if (v->import_merge_pending && !vk_img_merge_pending(v)) return;
    if (!v->pool_filled) pool_fill(v, cb, wr);
    // The entries that changed since they were last written (a game registering the same texture again every frame
    // writes nothing). Vulkan forbids updating an element an earlier batch still executing may use, update after bind
    // or not: an element that held a registered texture or sampler (any of the batches in flight may read it) waits for
    // the GPU first; an element on its stand-in is not used and is written at once (update unused while pending). On
    // KosmicKrisp (Metal 4) any change waits: writing new MTLTexture/MTLBuffer views into an argument buffer in flight
    // can expose non-resident resources to the command buffers using it.
    textures.clear(), samp_ids.clear(), samp_new.clear(), texel_retry.clear();
    if (v->batch) v->batch->import_count(IF_POOL_DIRTY_IDS, bt.dirty_tex.size() + bt.dirty_samp.size());
    int live = v->pool_reset_pending;
    v->pool_reset_pending = false;
    CgSampler ds;
    memset(&ds, 0, sizeof ds);
    ds.max_anisotropy = 1;
    for (uint32_t id : bt.dirty_samp) {
        if (id < bt.samp.size()) bt.samp[id].queued = 0;
        if (id >= 4096) continue;
        const SampEntry *s = bt.sampler(id);
        VkSampler sm = s ? vk_sampler(v, &s->s) : VK_NULL_HANDLE;
        if (sm == v->pool_samp_cur[id]) continue;   // (unchanged)
        live |= v->pool_used_samp[id];
        samp_ids.push_back(id), samp_new.push_back(sm);
    }
    bt.dirty_samp.clear();
    for (uint32_t id : bt.dirty_tex) {
        if (id < bt.tex.size()) bt.tex[id].queued = 0;
        const TexEntry *t = bt.texture(id);
        uint64_t key = 0;
        if (id < v->pool_guest_limit) {
            key = t ? pool_entry_key(t) : 0;
            const uint64_t cur = id < v->pool_tex_key.size() ? v->pool_tex_key[id] : 0;
            const int used = id < v->pool_used_tex.size() && v->pool_used_tex[id];
            if (key == cur && (key || !used)) continue;   // (unchanged; the stand-ins where it was never written)
            if (t && !cur && !used && t->img.target == 10 && texel_unbacked(v, t->img)) {
                texel_retry.push_back(id);
                continue;
            }
            live |= used;
        }
        textures.emplace_back(id, key);
    }
    if (v->batch) v->batch->import_count(IF_POOL_CHANGED_IDS, textures.size() + samp_ids.size());
    // Handles loaded through an import can select slots that still hold stand-ins.
    const bool version_all = v->pool_sync_all || v->strict_import;
    if (live || (version_all && (!samp_ids.empty() || !textures.empty()))) {
        ImportDetailScope stats(v->batch, IF_POOL_VERSION);
        if (!pool_wait_update(v, &cb)) return;
    }
    {
        ImportDetailScope stats(v->batch, IF_POOL_DESCRIPTORS);
        for (size_t i = 0; i < samp_ids.size(); i++) {
            const uint32_t id = samp_ids[i];
            v->pool_used_samp[id] = samp_new[i] ? 1 : 0;
            v->pool_samp_cur[id] = samp_new[i];
            wr.image(v, CG_SHADER_POOL_SAMPLERS, id, VK_DESCRIPTOR_TYPE_SAMPLER, VK_NULL_HANDLE,
                     samp_new[i] ? samp_new[i] : vk_sampler(v, &ds));
        }
        for (auto [id, key] : textures) {
            const TexEntry *t = bt.texture(id);
            pool_texture(v, cb, t, key, id, wr, !v->strict_import, v->strict_import);
            if (id < v->pool_guest_limit) {   // (live: what was written is more than the stand-ins)
                if (v->pool_used_tex.size() <= id) v->pool_used_tex.resize((size_t)id + 1, 0);
                v->pool_used_tex[id] = v->pool_tex_key[id] != 0;
                if (t && t->img.target == 10 && !v->pool_tex_key[id]) texel_retry.push_back(id);
            }
        }
        bt.dirty_tex.clear();
        for (uint32_t id : texel_retry) bt.tex[id].queued = 1, bt.dirty_tex.push_back(id);
        if (!wr.flush(v)) return;
    }
    // every registered texture's texels as its storage has them now (the CPU wrote its pages since): any stage may
    // read any of them
    auto *profile = submit_profiler();
    if (profile) {
        auto &counts = v->pool_replay_profile;
        profile->value[SM_POOL_LOG_APPENDED] += counts.appended;
        for (uint32_t copy = 0; copy < v->pool_sets.size(); copy++) {
            profile->value[SM_POOL_LOG_REPLAYED] += counts.replayed[copy];
            profile->pool_replayed_by_copy[copy] += counts.replayed[copy];
        }
        profile->value[SM_POOL_REPLAY_UNIQUE] += counts.unique;
        profile->value[SM_POOL_REPLAY_DEFAULT_SKIPS] += counts.default_skips;
        profile->value[SM_POOL_REPLAY_SAME] += counts.same;
        profile->value[SM_POOL_REPLAY_ELEMENTS] += counts.elements;
        profile->value[SM_POOL_REPLAY_WRITES] += counts.writes;
        profile->value[SM_POOL_ROTATIONS] += counts.rotations;
        profile->value[SM_POOL_UPDATE_NS] += counts.ns;
        counts = {};
        const size_t slots = sparse_pool(v)
            ? (sampled ? sampled->size() : v->pool_dirty_images.size())
            : v->pool_img.size();
        profile->pool_scan_lengths.push_back(slots);
        profile->value[SM_POOL_SCAN_SUBMITS]++;
        profile->value[SM_POOL_SCAN_SLOTS] += slots;
        profile->value[SM_POOL_SCAN_PEAK] = std::max<uint64_t>(profile->value[SM_POOL_SCAN_PEAK], slots);
    }
    static thread_local std::vector<uint32_t> retry_ids;
    {
        WaitTiming timing("pool_image_prepare", v->batch ? v->batch->fence : 0);
        ImportFrameTimer scan(v->batch ? v->batch->import_time(IF_IMAGE_SCAN) : nullptr);
        if (v->batch)
            v->batch->import_count(IF_SCAN_SLOTS, sparse_pool(v)
                ? (sampled ? (sampled->empty() && allow_eager && v->eager_ready_images ? v->pool_dirty_images.size() : sampled->size())
                           : v->pool_dirty_images.size())
                : v->pool_img.size());
        retry_ids.clear();
        const bool has_unready = !v->pool_unready.empty();
        auto prepare_slot = [&](uint32_t id, Img *im) {
            if (profile) profile->value[SM_POOL_SCAN_DIRTY]++;
            if (vk_img_prepare(v, cb, im, true) || (has_unready && v->pool_unready.count(id))) return;
            const TexEntry *t = bt.texture(id);
            if (t && !pool_view_ready(im, t->view)) retry_ids.push_back(id);
        };
        if (sparse_pool(v)) {
            auto visit = [&](std::set<uint32_t> &pending) {
                for (auto it = pending.begin(); it != pending.end();) {
                    const uint32_t id = *it;
                    Img *im = v->pool_img[id];
                    if (im->dirty) prepare_slot(id, im);
                    if (!im->dirty) {
                        it = pending.erase(it);
                        ++v->pool_dirty_gen;
                    }
                    else ++it;
                }
            };
            if (!sampled) visit(v->pool_dirty_images);
            else if (sampled->empty() && allow_eager && v->eager_ready_images)
                sweep_ready_dirty_images(v, cb, allow_speculative_detile);
            else for (uint32_t slot : *sampled) {
                Img *im = v->pool_img[slot];
                if (!im || !im->dirty) continue;
                prepare_slot(slot, im);
                if (!im->dirty) vk_pool_clear_dirty(v, im);
            }
            if (v->strict_import)
                v->import_images_pending = !v->pool_dirty_images.empty() || v->import_merge_pending;
        } else if (sampled) {
            for (uint32_t id : *sampled)
                if (Img *im = v->pool_img[id]; im && im->dirty) prepare_slot(id, im);
            v->import_images_pending |= std::any_of(v->pool_img.begin(), v->pool_img.end(),
                                                     [](const Img *im) { return im && im->dirty; });
        } else {
            for (uint32_t id = 0; id < v->pool_img.size(); ++id)
                if (Img *im = v->pool_img[id]; im && im->dirty) {
                    prepare_slot(id, im);
                }
        }
        // A later alias of an image can finish preparing the levels an earlier slot needs.
        for (uint32_t id : v->pool_unready) {
            const TexEntry *t = bt.texture(id);
            if (t && pool_view_ready(v->pool_img[id], t->view)) retry_ids.push_back(id);
        }
    }
    // Switch failed uploads to stand-ins and restore the live descriptors after a retry.
    if (!retry_ids.empty()) {
        if (!pool_wait_update(v, &cb)) return;
        for (uint32_t id : retry_ids) {
            const TexEntry *t = bt.texture(id);
            if (pool_view_ready(v->pool_img[id], t->view) == (v->pool_unready.count(id) != 0))
                pool_texture(v, cb, t, pool_entry_key(t), id, wr, false);
        }
        if (!wr.flush(v)) return;
    }
    static uint64_t told_overflow;
    if (v->pool_overflow > told_overflow) {
        told_overflow = v->pool_overflow;
        vk_log(v, "core: descriptor pools: %llu textures registered past the %u the arrays hold (not sampled)",
               (unsigned long long)v->pool_overflow, v->pool_guest_limit);
    }
}

// Only called after a failed upload's pending levels can have changed during encoding.
bool vk_pool_restore(Vk *v, Bindless &bt) {
    static thread_local std::vector<uint32_t> ready;
    ready.clear();
    for (uint32_t id : v->pool_unready) {
        const TexEntry *t = bt.texture(id);
        if (t && pool_view_ready(v->pool_img[id], t->view)) ready.push_back(id);
    }
    if (ready.empty() || vk_submit_terminal(v)) return false;

    // Earlier commands in this batch keep the old descriptors, including the stand-ins.
    const uint64_t fence = v->batch->fence;
    v->pool_sets[v->pool_cur].fence = fence;
    uint32_t next = v->pool_cur;
    uint64_t oldest = fence;
    for (uint32_t i = 0; i < v->pool_sets.size(); ++i) {
        if (v->pool_sets[i].fence < oldest) {
            oldest = v->pool_sets[i].fence;
            next = i;
        }
    }
    if (next == v->pool_cur) {
        // A one-copy pool, or every copy used by this batch. Finish earlier commands before changing it.
        if (!vk_mem_split(v) || vk_wait_seq(v, v->seq_submitted, "descriptor_restore", fence) != VK_SUCCESS)
            return false;
    } else {
        if (oldest && vk_wait(v, oldest, "descriptor_restore") != VK_SUCCESS) return false;
        v->pool_cur = next;
        v->pool_set = v->pool_sets[next].set;
        v->pool_switches++;
        if (submit_profile_enabled) v->pool_replay_profile.rotations++;
    }
    static thread_local PoolWrites wr;
    for (uint32_t id : ready) {
        const TexEntry *t = bt.texture(id);
        pool_texture(v, v->cur_cb, t, t ? pool_entry_key(t) : 0, id, wr, false);
    }
    return wr.flush(v);
}

void vk_pool_purge_range(Vk *v, uint64_t addr, uint64_t size, std::vector<VkBufferView> *retired,
                         std::vector<uint32_t> *rebind) {
    if (!size) return;
    const uint64_t end = size > UINT64_MAX - addr ? UINT64_MAX : addr + size;
    static thread_local PoolWrites wr;
    if (v->pool_filled) {
        // The slots pointing at images over the range: as many as those images' pool_ref, found by a scan that ends
        // once they all are (a pool going without textures in it, most of them in a cutscene's churn, costs no scan)
        static thread_local std::vector<Img *> over;
        over.clear();
        vk_img_in_range(v, addr, size, over);
        uint64_t refs = 0;
        for (Img *im : over) refs += im->pool_ref;
        for (uint32_t id = 0; refs && id < (uint32_t)v->pool_img.size(); id++) {
            Img *im = v->pool_img[id];
            if (!im) continue;
            const uint64_t iend = im->d.size > UINT64_MAX - im->d.addr ? UINT64_MAX : im->d.addr + im->d.size;
            if (im->d.addr < end && addr < iend) {
                if (rebind) rebind->push_back(id);
                refs--;
                pool_unlink_image(v, id);
                if (id < v->pool_used_tex.size()) v->pool_used_tex[id] = 0;
                pool_reset_slot(v, id, wr);
            }
        }
        if (v->pool_texel_count && v->pool_texel_lo < end && addr < v->pool_texel_hi) {
            for (uint32_t id = 0; id < (uint32_t)v->pool_texel_addr.size(); id++) {
                const uint64_t ta = v->pool_texel_addr[id], ts = v->pool_texel_size[id];
                if (!ta || !ts) continue;
                const uint64_t tend = ts > UINT64_MAX - ta ? UINT64_MAX : ta + ts;
                if (ta < end && addr < tend) {
                    if (rebind) rebind->push_back(id);
                    v->pool_texel_addr[id] = v->pool_texel_size[id] = v->pool_texel_write_size[id] = 0;
                    if (v->pool_texel_write_buffer[id]) {
                        pool_writable_texel(v, id, false);
                        ++v->mirror_texel_epoch;
                    }
                    v->pool_texel_write_buffer[id] = VK_NULL_HANDLE;
                    if (v->pool_texel_count) v->pool_texel_count--;
                    if (id < v->pool_used_tex.size()) v->pool_used_tex[id] = 0;
                    pool_reset_slot(v, id, wr);
                }
            }
            if (!v->pool_texel_count) v->pool_texel_lo = UINT64_MAX, v->pool_texel_hi = 0;
        }
        // A later batch can still use this set even after the retired pool's own work finished.
        if (!wr.w.empty()) {
            if (retired) {
                wr.enqueue(v);
                v->pool_reset_pending = true;
            } else {
                if (!pool_wait_update(v)) return;
                if (!wr.flush(v)) return;
                v->pool_reset_pending = false;
            }
        }
    }
    for (auto it = v->texel_views.begin(); it != v->texel_views.end(); ) {
        const auto &[key, texel] = *it;
        const uint64_t tend = key.size > UINT64_MAX - key.addr ? UINT64_MAX : key.addr + key.size;
        if (key.addr < end && addr < tend) {
            if (texel.view) {
                if (retired) retired->push_back(texel.view);
                else vkDestroyBufferView(v->dev, texel.view, nullptr);
            }
            it = v->texel_views.erase(it);
        } else {
            ++it;
        }
    }
}

void vk_pool_free(Vk *v) {
    for (const auto &[key, texel] : v->texel_views)
        if (texel.view) vkDestroyBufferView(v->dev, texel.view, nullptr);
    v->texel_views.clear();
    for (auto &tag : v->pool_tags) {
        if (tag) vkDestroyBufferView(v->dev, tag, nullptr);
        tag = VK_NULL_HANDLE;
    }
    if (v->pool_tag_buf) vkDestroyBuffer(v->dev, v->pool_tag_buf, nullptr), vk_free(v, &v->pool_tag_alloc);
    v->pool_tag_buf = VK_NULL_HANDLE;
    if (v->pool_dummy_texel) vkDestroyBufferView(v->dev, v->pool_dummy_texel, nullptr);
    if (v->pool_dummy_storage_texel) vkDestroyBufferView(v->dev, v->pool_dummy_storage_texel, nullptr);
    if (v->pool_dummy_buf) vkDestroyBuffer(v->dev, v->pool_dummy_buf, nullptr), vk_free(v, &v->pool_dummy_a);
    v->pool_dummy_texel = v->pool_dummy_storage_texel = VK_NULL_HANDLE, v->pool_dummy_buf = VK_NULL_HANDLE;
    if (v->pool_pool) vkDestroyDescriptorPool(v->dev, v->pool_pool, nullptr);
    if (v->pool_layout) vkDestroyDescriptorSetLayout(v->dev, v->pool_layout, nullptr);
    v->pool_pool = VK_NULL_HANDLE, v->pool_layout = VK_NULL_HANDLE, v->pool_set = VK_NULL_HANDLE;
    v->pool_sets.clear(), v->pool_cur = 0, v->pool_log.clear(), v->pool_log_base = 0, v->pool_log_head = 0;
    for (auto &pages : v->pool_latest_seq) pages.clear();
    for (auto &value : v->pool_defaults) value = {};
    v->pool_replay_profile = {};
    v->pool_img.clear();
    v->pool_live_slots.clear();
    if (!v->pool_dirty_images.empty()) ++v->pool_dirty_gen;
    v->pool_dirty_images.clear();
    v->pool_writable_texels.clear();
    v->import_writable_texels.clear();
    ++v->mirror_texel_epoch;
    v->pool_unready.clear();
    v->pool_texel_addr.clear();
    v->pool_texel_size.clear();
    v->pool_texel_write_size.clear();
    v->pool_texel_write_buffer.clear();
    v->pool_texel_count = 0, v->pool_texel_lo = UINT64_MAX, v->pool_texel_hi = 0;
    v->pool_used_tex.clear();
    v->pool_live_bindings.clear();
    memset(v->pool_used_samp, 0, sizeof v->pool_used_samp);
    v->texel_classes.clear();
    v->pool_tex_key.clear();
    memset(v->pool_samp_cur, 0, sizeof v->pool_samp_cur);
    for (Img *&d : v->pool_dummy) d = nullptr;   // (the images themselves go with every other, vk_img_destroy_all)
    v->pool_filled = 0;
}

}   // namespace cg
