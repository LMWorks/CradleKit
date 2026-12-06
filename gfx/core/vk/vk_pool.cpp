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

// One batch's writes into the pool set (the infos kept by index until the vectors stop growing)
struct PoolWrites {
    struct W { uint32_t binding, element; VkDescriptorType type; size_t at; uint64_t serial; };
    std::vector<W> w;
    std::vector<VkDescriptorImageInfo> ii;
    std::vector<VkBufferView> bv;
    void image(Vk *, uint32_t binding, uint32_t element, VkDescriptorType type, VkImageView view, VkSampler s,
               uint64_t serial = 0) {
        ii.push_back({s, view, VK_IMAGE_LAYOUT_GENERAL});
        w.push_back({binding, element, type, ii.size() - 1, serial});
    }
    void texel(Vk *, uint32_t binding, uint32_t element, VkDescriptorType type, VkBufferView view, uint64_t serial = 0) {
        if (!view) return;
        bv.push_back(view);
        w.push_back({binding, element, type, bv.size() - 1, serial});
    }
    void enqueue(Vk *v) {
        if (submit_profile_enabled) v->pool_replay_profile.appended += w.size();
        for (const W &x : w) {
            Vk::PoolLogW l = {x.binding, x.element, x.type, VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE, x.serial};
            if (l.is_texel())
                l.texel = bv[x.at];
            else
                l.view = ii[x.at].imageView, l.sampler = ii[x.at].sampler;
            v->pool_log.push_back(l);
        }
        w.clear(), ii.clear(), bv.clear();
    }
    // Apply the log to the current copy of the set, including the writes it missed.
    void flush(Vk *v) {
        enqueue(v);
        if (!v->pool_sets.empty()) pool_apply(v, v->pool_cur);
    }
};

}   // namespace

// Record what this copy will hold after the write. An absent entry represents pool_fill's initial value.
static bool pool_value_changed(Vk *v, Vk::PoolSet &ps, const Vk::PoolLogW &l, bool &standin) {
    auto &pages = ps.values[l.binding];
    const uint32_t page = l.element / Vk::POOL_VALUE_PAGE, slot = l.element % Vk::POOL_VALUE_PAGE;
    Vk::PoolValue *values = page < pages.size() ? pages[page].get() : nullptr;
    const auto fallback = v->pool_defaults[l.binding];
    const auto applied = values && values[slot].handle ? values[slot] : fallback;
    const auto value = l.value();
    standin = value == fallback;
    if (value == applied) return false;
    if (!values) {
        if (page >= pages.size()) pages.resize(page + 1);
        pages[page] = std::make_unique<Vk::PoolValue[]>(Vk::POOL_VALUE_PAGE);
        values = pages[page].get();
    }
    values[slot] = standin ? Vk::PoolValue{} : value;
    return true;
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
void pool_apply(Vk *v, uint32_t s) {
    Vk::PoolSet &ps = v->pool_sets[s];
    const uint64_t end = v->pool_log_base + v->pool_log.size();
    if (ps.applied < end) {
        // Keep the driver-side update after any queued command-buffer ends that can name this set.
        vk_submit_drain(v);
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
        ii.reserve(count);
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
            pending.reserve(count);
            for (uint64_t i = ps.applied; i < end; i++) pending.push_back(&v->pool_log[i - v->pool_log_base]);
            std::sort(pending.begin(), pending.end(), [](const auto *a, const auto *b) {
                return a->key() != b->key() ? a->key() < b->key() : a > b;  // newest first at each element
            });
            bv.reserve(count);
            uint64_t last = UINT64_MAX;
            for (const auto *entry : pending) {
                const auto &l = *entry;
                if (l.key() == last) continue;
                last = l.key();
                unique++;
                bool standin;
                if (!pool_value_changed(v, ps, l, standin)) {
                    same++;
                    default_skips += standin;
                    continue;
                }
                const bool adjacent = !out.empty() && out.back().dstBinding == l.binding &&
                    out.back().descriptorType == l.type && out.back().dstArrayElement + out.back().descriptorCount == l.element;
                emit(l, adjacent);
            }
        } else {
            seen.clear();
            for (uint64_t i = end; i-- > ps.applied;) {
                const auto &l = v->pool_log[i - v->pool_log_base];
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
        if (!out.empty()) {
            const uint64_t start = submit_profile_enabled ? plat_now_ns() : 0;
            vkUpdateDescriptorSets(v->dev, (uint32_t)out.size(), out.data(), 0, nullptr);
            if (submit_profile_enabled) v->pool_replay_profile.ns += plat_now_ns() - start;
        }
        ps.applied = end;
    }
    uint64_t lo = end;
    for (const Vk::PoolSet &q : v->pool_sets) lo = q.applied < lo ? q.applied : lo;
    if (v->pool_log.size() - (lo - v->pool_log_base) > (size_t)POOL_LOG_MAX) {   // (lo far behind: catch them all up)
        for (uint32_t k = 0; k < (uint32_t)v->pool_sets.size(); k++)
            if (k != s && v->pool_sets[k].applied < end) {
                vk_wait(v, v->pool_sets[k].fence, "descriptor_log_catchup");
                pool_apply(v, k);
            }
        lo = end;
    }
    if (lo > v->pool_log_base) {
        v->pool_log.erase(v->pool_log.begin(), v->pool_log.begin() + (ptrdiff_t)(lo - v->pool_log_base));
        v->pool_log_base = lo;
    }
}

// The view of a buffer texture's texels (NVN_TEXTURE_TARGET_BUFFER) as a texel buffer (storage: a storage texel
// buffer, NULL when the format cannot be one); kept for the device's life, by address, size, format and kind
static Vk::TexelView texel_view(Vk *v, const CgImage &img, int storage) {
    FormatInfo f = format_info(img.format);
    VkFormat fmt = vk_format(img.format);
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
    if (ok && pb && offset % align == 0) {
        uint64_t maxb = (uint64_t)v->props.limits.maxTexelBufferElements * (f.bpb ? f.bpb : 4);
        VkBufferViewCreateInfo ci = {VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO, nullptr, 0, pb->buf, fmt, offset,
                                     bytes < maxb ? bytes : maxb};
        if (vkCreateBufferView(v->dev, &ci, nullptr, &bv) != VK_SUCCESS) bv = VK_NULL_HANDLE;
    }
    const Vk::TexelView view{bv, bv ? ++v->pool_view_serial : 0};
    v->texel_views.emplace(key, view);
    return view;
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
        if (!v->pool_dummy[k]) continue;
        vk_img_prepare(v, cb, v->pool_dummy[k]);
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

static void pool_reset_slot(Vk *v, uint32_t id, PoolWrites &wr) {
    if (id < v->texel_classes.size()) v->texel_classes[id] = 0;
    if (id < v->pool_tex_key.size()) v->pool_tex_key[id] = 0;
    for (int k = 0; k < CG_SHADER_POOL_VIEWS; k++)
        if (v->pool_dummy[k]) {
            wr.image(v, CG_SHADER_POOL_SAMPLED + k, id, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                     vk_img_view(v, v->pool_dummy[k], nullptr, 0), VK_NULL_HANDLE);
            if (k < 5)
                wr.image(v, CG_SHADER_POOL_STORAGE + k, id, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                         vk_img_view(v, v->pool_dummy[k], nullptr, 2), VK_NULL_HANDLE);
        }
    wr.texel(v, CG_SHADER_POOL_TEXEL_CLASS, id, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, v->pool_tags[0]);
    if (v->pool_dummy_texel) wr.texel(v, CG_SHADER_POOL_TEXEL, id, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, v->pool_dummy_texel);
    if (v->pool_dummy_storage_texel)
        wr.texel(v, CG_SHADER_POOL_STORAGE_TEXEL, id, VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, v->pool_dummy_storage_texel);
}

// A table entry's identity: its image and view (never 0, which stands for the stand-ins)
static uint64_t pool_entry_key(const TexEntry *t) {
    uint64_t h = cg_image_key(&t->img) ^ 0x9e3779b97f4a7c15ull;
    const uint8_t *b = (const uint8_t *)&t->view;
    for (size_t i = 0; i < offsetof(CgView, pad_); i++) h = (h ^ b[i]) * 0x100000001b3ull;
    return h ? h : 1;
}

// Texture id's elements from its table entry (or the stand-ins when it went)
static void pool_texture(Vk *v, VkCommandBuffer cb, const TexEntry *t, uint32_t id, PoolWrites &wr) {
    if (id >= v->pool_guest_limit) {
        if (t) v->pool_overflow++;
        return;
    }
    if (v->pool_img.size() <= id) v->pool_img.resize((size_t)id + 1, nullptr);
    if (v->pool_texel_addr.size() <= id) {
        v->pool_texel_addr.resize((size_t)id + 1, 0);
        v->pool_texel_size.resize((size_t)id + 1, 0);
        v->pool_texel_write_size.resize((size_t)id + 1, 0);
    }
    if (v->pool_tex_key.size() <= id) v->pool_tex_key.resize((size_t)id + 1, 0);
    if (v->pool_img[id]) {
        if (v->pool_img[id]->pool_ref) v->pool_img[id]->pool_ref--;
        v->pool_img[id] = nullptr;
    }
    if (v->pool_texel_addr[id] && v->pool_texel_count) v->pool_texel_count--, ++v->mirror_texel_epoch;
    v->pool_texel_addr[id] = v->pool_texel_size[id] = v->pool_texel_write_size[id] = 0;
    static const int has_cube_array = 1;
    int views[4];
    ViewOf vo[4];
    // the stand-ins first (the writes apply in order): no element keeps a view of what the slot held before, whose
    // image is no longer counted as pointed to (pool_ref) and may go
    pool_reset_slot(v, id, wr);
    if (!t) return;   // gone: the stand-ins again
    if (t->img.target == 10) {   // a buffer texture: its texels as a texel buffer and, where the format can be, a storage one
        FormatInfo f = format_info(t->img.format);
        const auto tv = texel_view(v, t->img, 0), sv = texel_view(v, t->img, 1);
        const uint64_t bpb = f.bpb ? f.bpb : 4;
        v->pool_texel_addr[id] = t->img.addr;
        v->pool_texel_size[id] = t->img.width * bpb;
        if (sv.view) v->pool_texel_write_size[id] = std::min(t->img.width, v->props.limits.maxTexelBufferElements) * bpb;
        if (t->img.addr) {
            v->pool_texel_count++;
            ++v->mirror_texel_epoch;
            if (t->img.addr < v->pool_texel_lo) v->pool_texel_lo = t->img.addr;
            const uint64_t te = t->img.addr + v->pool_texel_size[id];
            if (te > v->pool_texel_hi) v->pool_texel_hi = te;
        }
        wr.texel(v, CG_SHADER_POOL_TEXEL, id, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
                 tv.view ? tv.view : v->pool_dummy_texel, tv.serial);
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
        v->pool_tex_key[id] = pool_entry_key(t);
        return;
    }
    Img *im = vk_img_get(v, &t->img, 0);
    if (!im) {
        v->pool_unsupported++;
        return;
    }
    v->pool_tex_key[id] = pool_entry_key(t);
    v->pool_img[id] = im;
    im->pool_ref++;
    if (!im->pool_view_serial) im->pool_view_serial = ++v->pool_view_serial;
    vk_img_prepare(v, cb, im);
    uint32_t layers = t->view.layers ? t->view.layers : im->layers;
    uint32_t target = t->view.target != 0xff ? t->view.target : t->img.target;
    int n = sampled_views(target, layers, has_cube_array, views, vo);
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

static void pool_wait_update(Vk *v) {
    if (!v->submitted && !v->seq_submitted) return;
    v->wait_why = Vk::WAIT_POOL;
    if (v->pool_sets.size() > 1) {   // the next copy (after its batches: by then, normally, long done)
        const uint32_t copies = (uint32_t)v->pool_sets.size();
        uint32_t next = (v->pool_cur + 1) % copies;
        uint64_t done = 0;
        const VkResult status = vk_timeline_poll(v->dev, v->timeline, &done);
        if (status != VK_SUCCESS) vk_device_lost(v, status);
        for (uint32_t i = 2; i < copies && v->pool_sets[next].fence > done; i++) {
            const uint32_t candidate = (v->pool_cur + i) % copies;
            if (v->pool_sets[candidate].fence < v->pool_sets[next].fence) next = candidate;
        }
        if (v->pool_sets[next].fence > done) vk_wait(v, v->pool_sets[next].fence, "descriptor_rotation", done);
        v->pool_cur = next, v->pool_set = v->pool_sets[next].set;
        v->pool_switches++;
        if (submit_profile_enabled) v->pool_replay_profile.rotations++;
    } else {
        vk_wait_all(v, "descriptor_single_copy");
    }
    v->wait_why = Vk::WAIT_OTHER;
}

void vk_pool_sync(Vk *v, VkCommandBuffer cb, Bindless &bt) {
    static thread_local PoolWrites wr;
    static thread_local std::vector<uint32_t> tex_ids, samp_ids;
    static thread_local std::vector<VkSampler> samp_new;
    if (!v->pool_filled) pool_fill(v, cb, wr);
    // The entries that changed since they were last written (a game registering the same texture again every frame
    // writes nothing). Vulkan forbids updating an element an earlier batch still executing may use, update after bind
    // or not: an element that held a registered texture or sampler (any of the batches in flight may read it) waits for
    // the GPU first; an element on its stand-in is not used and is written at once (update unused while pending). On
    // KosmicKrisp (Metal 4) any change waits: writing new MTLTexture/MTLBuffer views into an argument buffer in flight
    // can expose non-resident resources to the command buffers using it.
    tex_ids.clear(), samp_ids.clear(), samp_new.clear();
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
        if (id < v->pool_guest_limit) {
            const uint64_t key = t ? pool_entry_key(t) : 0, cur = id < v->pool_tex_key.size() ? v->pool_tex_key[id] : 0;
            const int used = id < v->pool_used_tex.size() && v->pool_used_tex[id];
            if (key == cur && (key || !used)) continue;   // (unchanged; the stand-ins where it was never written)
            live |= used;
        }
        tex_ids.push_back(id);
    }
    if (live || (v->pool_sync_all && (!samp_ids.empty() || !tex_ids.empty()))) pool_wait_update(v);
    for (size_t i = 0; i < samp_ids.size(); i++) {
        const uint32_t id = samp_ids[i];
        v->pool_used_samp[id] = samp_new[i] ? 1 : 0;
        v->pool_samp_cur[id] = samp_new[i];
        wr.image(v, CG_SHADER_POOL_SAMPLERS, id, VK_DESCRIPTOR_TYPE_SAMPLER, VK_NULL_HANDLE,
                 samp_new[i] ? samp_new[i] : vk_sampler(v, &ds));
    }
    for (uint32_t id : tex_ids) {
        const TexEntry *t = bt.texture(id);
        pool_texture(v, cb, t, id, wr);
        if (id < v->pool_guest_limit) {   // (live: what was written is more than the stand-ins)
            if (v->pool_used_tex.size() <= id) v->pool_used_tex.resize((size_t)id + 1, 0);
            v->pool_used_tex[id] = v->pool_tex_key[id] != 0;
        }
    }
    bt.dirty_tex.clear();
    wr.flush(v);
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
        profile->pool_scan_lengths.push_back(v->pool_img.size());
        profile->value[SM_POOL_SCAN_SUBMITS]++;
        profile->value[SM_POOL_SCAN_SLOTS] += v->pool_img.size();
        profile->value[SM_POOL_SCAN_PEAK] = std::max<uint64_t>(profile->value[SM_POOL_SCAN_PEAK], v->pool_img.size());
    }
    for (Img *im : v->pool_img)
        if (im && im->dirty) {
            if (profile) profile->value[SM_POOL_SCAN_DIRTY]++;
            vk_img_prepare(v, cb, im);
        }
    static uint64_t told_overflow;
    if (v->pool_overflow > told_overflow) {
        told_overflow = v->pool_overflow;
        vk_log(v, "core: descriptor pools: %llu textures registered past the %u the arrays hold (not sampled)",
               (unsigned long long)v->pool_overflow, v->pool_guest_limit);
    }
}

void vk_pool_purge_range(Vk *v, uint64_t addr, uint64_t size, std::vector<VkBufferView> *retired) {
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
                if (im->pool_ref) im->pool_ref--;
                refs--;
                v->pool_img[id] = nullptr;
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
                    v->pool_texel_addr[id] = v->pool_texel_size[id] = v->pool_texel_write_size[id] = 0;
                    ++v->mirror_texel_epoch;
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
                pool_wait_update(v);
                wr.flush(v);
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
    v->pool_sets.clear(), v->pool_cur = 0, v->pool_log.clear(), v->pool_log_base = 0;
    for (auto &value : v->pool_defaults) value = {};
    v->pool_replay_profile = {};
    v->pool_img.clear();
    v->pool_texel_addr.clear();
    v->pool_texel_size.clear();
    v->pool_texel_write_size.clear();
    v->pool_texel_count = 0, v->pool_texel_lo = UINT64_MAX, v->pool_texel_hi = 0;
    v->pool_used_tex.clear();
    memset(v->pool_used_samp, 0, sizeof v->pool_used_samp);
    v->texel_classes.clear();
    v->pool_tex_key.clear();
    memset(v->pool_samp_cur, 0, sizeof v->pool_samp_cur);
    for (Img *&d : v->pool_dummy) d = nullptr;   // (the images themselves go with every other, vk_img_destroy_all)
    v->pool_filled = 0;
}

}   // namespace cg
