// SPDX-License-Identifier: GPL-3.0-or-later
// Memory of the Vulkan back end, mode CG_MEM_MIRROR (gfx/core/README.md, "Memory"): every pool has a device-local copy
// at the same offsets; GPU work reads and writes the copy. At the start of each batch the pages the CPU wrote since the
// last one (the host's write tracking: CgCoreHost.written, and cg_core_written) are copied into a host-visible staging
// ring and from there into the copy by the batch's own command buffer, so they land in GPU order: work submitted
// before still sees the old bytes. The images whose storage those pages hold are marked to be uploaded again.
#include <stdlib.h>

#include "vk_int.h"

namespace cg {

// Returns the CPU pointer to the 8 KiB L2 table for l1_idx (each L1 entry covers 4 MiB), allocating from 1 MiB
// host-visible BDA slabs on demand when create is non-zero.
static uint64_t *gpages_l2_get(Vk *v, uint32_t l1_idx, int create) {
    auto it = v->gpages_l2.find(l1_idx);
    if (it != v->gpages_l2.end()) return it->second;
    if (!create) return nullptr;
    if (v->gpages_slabs.empty() || v->gpages_slabs.back().used >= Vk::GPAGES_SLAB_TABLES) {
        Vk::GPagesSlab s{};
        s.buf = vk_buffer(v, Vk::GPAGES_SLAB_BYTES,
                          VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, &s.a);
        if (!s.buf) {
            vk_log(v, "core: no device memory for guest page table L2 slab");
            return nullptr;
        }
        memset(s.a.map, 0, Vk::GPAGES_SLAB_BYTES);
        VkBufferDeviceAddressInfo ai = {VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, nullptr, s.buf};
        s.dev = vkGetBufferDeviceAddress(v->dev, &ai);
        v->gpages_slabs.push_back(s);
    }
    Vk::GPagesSlab &s = v->gpages_slabs.back();
    const uint64_t off = (uint64_t)s.used++ * Vk::GPAGES_L2_BYTES;
    uint64_t *l2_cpu = (uint64_t *)((uint8_t *)s.a.map + off);
    const uint64_t l2_dev = s.dev + off;
    v->gpages_l2.emplace(l1_idx, l2_cpu);
    // Publish L1 pointer after the L2 slab is zeroed so in-flight GPU work never reads uninitialized entries
    __atomic_store_n((uint64_t *)v->gpages_a.map + l1_idx, l2_dev, __ATOMIC_RELEASE);
    return l2_cpu;
}

// The two-level guest page table's entries of [addr, addr + size) within [0, 1 TiB): the pool's device address per
// whole 4 KiB page (buf from base), or 0 when unmapping
static void pages_map(Vk *v, uint64_t addr, uint64_t size, VkBuffer buf) {
    if (!v->gpages || addr >= Vk::GPAGES_LIMIT || !size) return;
    uint64_t hi = size > Vk::GPAGES_LIMIT - addr ? Vk::GPAGES_LIMIT : addr + size;
    const uint64_t lo = (addr + 4095) & ~4095ull;   // (whole 4 KiB pages of the pool only)
    hi &= ~4095ull;
    if (lo >= hi) return;
    uint64_t dev = 0;
    if (buf) {
        VkBufferDeviceAddressInfo ai = {VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, nullptr, buf};
        dev = vkGetBufferDeviceAddress(v->dev, &ai);
    }
    for (uint64_t a = lo; a < hi; ) {
        const uint32_t l1_idx = (uint32_t)(a >> 22);
        const uint64_t chunk_end = (uint64_t)(l1_idx + 1) << 22;
        const uint64_t end = hi < chunk_end ? hi : chunk_end;
        uint64_t *l2 = gpages_l2_get(v, l1_idx, buf != VK_NULL_HANDLE);
        if (l2) {
            for (; a < end; a += 4096) {
                const uint32_t l2_idx = (uint32_t)((a >> 12) & 0x3ffu);
                const uint64_t val = buf ? dev + (a - addr) : 0;
                if (val && !l2[l2_idx]) v->gpages_mapped++;
                else if (!val && l2[l2_idx]) v->gpages_mapped--;
                __atomic_store_n(&l2[l2_idx], val, __ATOMIC_RELEASE);
            }
        } else {
            a = end;
        }
    }
}

static void copy_run(Vk *v, VkCommandBuffer cb, const PoolBuf &p, uint64_t off, uint64_t n, int mark);

// Allocates device-local VkBuffer backing for pool p on first GPU buffer/transfer use (lazy pool materialization).
// Uploads initial guest bytes immediately if cpu_visible and maps the pool into the 2-level guest page table.
static int materialize_pool(Vk *v, PoolBuf &p) {
    if (p.buf) return 1;
    VkBufferUsageFlags u = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                           VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                           VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
                           VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
                           // (buffer textures and images in the pools: texel buffer views of the pool's bytes)
                           VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT;
    if (v->has_bda) u |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;   // (the guest page table's entries)
    p.buf = vk_buffer(v, p.size, u, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &p.a);
    if (!p.buf && !v->cur_in_pass) {
        vk_img_evict(v, p.size > (128ull << 20) ? p.size : (128ull << 20), 1);
        p.buf = vk_buffer(v, p.size, u, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &p.a);
    }
    if (!p.buf) {
        vk_log(v, "core: no device memory for a pool of %.1f MiB at %#llx", p.size / 1048576.0, (unsigned long long)p.addr);
        return 0;
    }
    int uploaded = 0;
    if (p.cpu_visible && p.need_full) {
        // Upload initial guest bytes via a self-contained one-shot command buffer so materialization never touches
        // v->cur_cb or triggers vk_mem_flush_midbatch() while a batch or render pass is mid-record.
        uint64_t chunk = p.size < (16ull << 20) ? p.size : (16ull << 20);
        Alloc ta;
        VkBuffer tb = vk_buffer(v, chunk, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, &ta);
        if (!tb && chunk > (1ull << 20)) {
            chunk = 1ull << 20;
            tb = vk_buffer(v, chunk, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                           VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, &ta);
        }
        if (tb) {
            for (uint64_t off = 0; off < p.size; off += chunk) {
                const uint64_t part = p.size - off < chunk ? p.size - off : chunk;
                memcpy(ta.map, (const void *)(uintptr_t)(p.addr + off), part);
                VkCommandPool pool;
                VkCommandBuffer cb = vk_once_begin(v, &pool);
                VkBufferCopy c = {0, off, part};
                vkCmdCopyBuffer(cb, tb, p.buf, 1, &c);
                vk_barrier_all(cb);
                vk_once_end(v, pool, cb);
            }
            vkDestroyBuffer(v->dev, tb, nullptr), vk_free(v, &ta);
            p.need_full = 0;
            uploaded = 1;
        }
    }
    // Wait for submitted GPU work before publishing new BDA pointers into live L1/L2 page tables: on Metal 4
    // (KosmicKrisp), in-flight command buffers carry an earlier MTLResidencySet snapshot that excludes new buffers.
    // (vk_once_end already drained the queue when uploaded != 0.)
    if (v->gpages && v->submitted && !uploaded) vk_wait(v, v->submitted);
    pages_map(v, p.addr, p.size, p.buf);
    v->pools_backed++;
    return 1;
}

void vk_mem_pool_add(Vk *v, uint64_t addr, uint64_t size, uint32_t flags) {
    for (const PoolBuf &p : v->pools)
        if (p.addr == addr) return;
    PoolBuf p{};
    p.addr = addr, p.size = size;
    p.cpu_visible = (flags & CG_POOL_CPU_VISIBLE) != 0;
    p.texture_only = (flags & CG_POOL_TEXTURE_ONLY) != 0;
    p.need_full = p.cpu_visible;
    size_t i = 0;
    while (i < v->pools.size() && v->pools[i].addr < addr) i++;
    v->pools.insert(v->pools.begin() + (ptrdiff_t)i, p);
    // By default (v->lazy_pools), defer VkBuffer allocation until a buffer/transfer command actually uses the pool,
    // so texture/render-target pools never duplicate their backing storage on unified-memory GPUs. Not with the guest
    // page table: a shader reaches a pool through pointers it reads from memory, without any command naming the pool,
    // and an unmaterialized pool has no table entries (its reads would give zeros, its writes would be lost).
    if ((!v->lazy_pools || v->gpages) && !v->pools[i].texture_only) materialize_pool(v, v->pools[i]);
}

void vk_mem_pool_remove(Vk *v, uint64_t addr) {
    for (size_t i = 0; i < v->pools.size(); i++)
        if (v->pools[i].addr == addr) {
            const uint64_t p_addr = v->pools[i].addr, p_size = v->pools[i].size;
            vkDeviceWaitIdle(v->dev);   // rare: a pool goes when the game is done with it
            vk_mem_readback_drain(v, UINT64_MAX);
            vk_pool_purge_range(v, p_addr, p_size);
            vk_img_purge_range(v, p_addr, p_size);
            if (v->pools[i].buf) {
                pages_map(v, p_addr, p_size, VK_NULL_HANDLE);
                vkDestroyBuffer(v->dev, v->pools[i].buf, nullptr);
                vk_free(v, &v->pools[i].a);
                if (v->pools_backed) v->pools_backed--;
            }
            v->pools.erase(v->pools.begin() + (ptrdiff_t)i);
            return;
        }
}

static PoolBuf *pool_locate(Vk *v, uint64_t addr, uint64_t size) {
    size_t l = 0, r = v->pools.size();   // the last pool starting at or below addr
    while (l < r) {
        size_t m = (l + r) / 2;
        if (v->pools[m].addr <= addr) l = m + 1;
        else r = m;
    }
    if (!l) return nullptr;
    PoolBuf &p = v->pools[l - 1];
    return addr - p.addr < p.size && size <= p.size - (addr - p.addr) ? &p : nullptr;
}

const PoolBuf *vk_mem_find(Vk *v, uint64_t addr, uint64_t size) { return pool_locate(v, addr, size); }

const PoolBuf *vk_mem_buf(Vk *v, uint64_t addr, uint64_t size) {
    PoolBuf *p = pool_locate(v, addr, size);
    if (!p) return nullptr;
    if (!p->buf && !materialize_pool(v, *p)) return nullptr;
    return p;
}

// Submits what the batch has recorded so far and waits for it, so that its staging bytes are free again and oversized
// frames stay split into bounded GPU submissions. Outside passes only.
int vk_mem_flush_midbatch(Vk *v) {
    if (!v->cur_cb || v->cur_in_pass) return 0;
    VkQueryPool qp = (v->cur_frame >= 0 && v->cur_frame < Vk::NFRAMES) ? v->frames[v->cur_frame].qp : VK_NULL_HANDLE;
    if (qp) vkCmdWriteTimestamp2(v->cur_cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, qp, 1);
    vkEndCommandBuffer(v->cur_cb);
    VkCommandBufferSubmitInfo cbi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, v->cur_cb, 0};
    VkSubmitInfo2 si = {VK_STRUCTURE_TYPE_SUBMIT_INFO_2, nullptr, 0, 0, nullptr, 1, &cbi, 0, nullptr};
    plat_mutex_lock(&v->qlock);
    VkResult r = vkQueueSubmit2(v->q, 1, &si, VK_NULL_HANDLE);
    vkQueueWaitIdle(v->q);
    plat_mutex_unlock(&v->qlock);
    if (r) vk_log(v, "core: flush_midbatch vkQueueSubmit2 failed (%d)", (int)r);
    if (qp && v->batch) {
        uint64_t ts[2];
        if (!vkGetQueryPoolResults(v->dev, qp, 0, 2, sizeof ts, ts, 8, VK_QUERY_RESULT_64_BIT) && ts[1] > ts[0]) {
            uint64_t ns = (uint64_t)((double)(ts[1] - ts[0]) * v->props.limits.timestampPeriod);
            v->batch->gpu_ns += ns;
            v->last_batch_ns = ns;
        }
    }
    vk_mem_readback_drain(v, UINT64_MAX);   // every GPU copy recorded so far completed; flush staging before reuse
    vkResetCommandPool(v->dev, v->cur_pool, 0);
    VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    vkBeginCommandBuffer(v->cur_cb, &bi);
    if (qp) {
        vkCmdResetQueryPool(v->cur_cb, qp, 0, 2);
        vkCmdWriteTimestamp2(v->cur_cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, qp, 0);
    }
    v->batch_start = v->staging_head;
    for (Frame &f : v->frames) {
        f.staging_start = f.staging_end = v->staging_head;   // the queue is idle
        for (auto &rb : f.retired) vkDestroyBuffer(v->dev, rb.buf, nullptr), vk_free(v, &rb.a);
        f.retired.clear();
        for (VkDescriptorPool dp : f.desc_pools) vkResetDescriptorPool(v->dev, dp, 0);
        f.desc_pool_cur = 0;
    }
    v->flush_gen++;
    return 1;
}

uint8_t *vk_staging(Vk *v, uint64_t n, uint64_t *off) {
    n = (n + 15) & ~15ull;
    if (n > v->staging_size) return nullptr;
    for (;;) {
        uint64_t at = v->staging_head % v->staging_size;
        uint64_t head = at + n > v->staging_size ? v->staging_head + (v->staging_size - at) : v->staging_head;   // after a wrap
        // the oldest bytes still to be read: the oldest batch in flight's, else this batch's own
        uint64_t done = 0, live = v->batch_start;
        const Frame *of = nullptr;
        vkGetSemaphoreCounterValue(v->dev, v->timeline, &done);
        vk_mem_readback_drain(v, done);
        for (const Frame &f : v->frames)
            if (f.fence > done && f.staging_end > f.staging_start && f.staging_start < live) live = f.staging_start, of = &f;
        if (head + n - live <= v->staging_size) {
            v->staging_head = head + n;
            *off = head % v->staging_size;
            return (uint8_t *)v->staging_a.map + *off;
        }
        if (of) vk_wait(v, of->fence);           // an older batch still reads the bytes: wait for it
        else if (!vk_mem_flush_midbatch(v)) return nullptr;   // this batch alone fills the ring
    }
}

// mark: the images over these bytes are uploaded again. Not for a pool's first upload (its images are new anyway),
// and not over an image the GPU drew or copied into unless the host said it wrote those bytes (cg_core_written):
// the page tracking also reports pages whose other bytes the CPU wrote.
static void copy_run(Vk *v, VkCommandBuffer cb, const PoolBuf &p, uint64_t off, uint64_t n, int mark) {
    while (n) {
        uint64_t part = n > (64ull << 20) ? 64ull << 20 : n, so;
        uint8_t *s = vk_staging(v, part, &so);
        if (!s) return;
        memcpy(s, (const void *)(uintptr_t)(p.addr + off), part);
        VkBufferCopy c = {so, off, part};
        vkCmdCopyBuffer(cb, v->staging, p.buf, 1, &c);
        if (v->batch) {
            v->batch->upload_bytes += part;
            v->batch->upload_pages += (part + 4095) / 4096;
        }
        if (mark) vk_img_mark_written(v, p.addr + off, part, mark == 2);
        off += part, n -= part;
    }
}

void vk_mem_readback_drain(Vk *v, uint64_t done) {
    if (!__atomic_load_n(&v->has_readbacks, __ATOMIC_ACQUIRE)) return;
    plat_mutex_lock(&v->rblock);
    size_t keep = 0;
    for (size_t i = 0; i < v->readbacks.size(); i++) {
        const Vk::Readback &rb = v->readbacks[i];
        if (rb.fence <= done) {
            if (rb.is_fill) {
                uint32_t *d = (uint32_t *)(uintptr_t)rb.dst;
                for (uint64_t k = 0; k < rb.size / 4; k++) d[k] = rb.fill;
            } else {
                memcpy((void *)(uintptr_t)rb.dst, rb.map, rb.size);
            }
        } else {
            if (keep != i) v->readbacks[keep] = rb;
            keep++;
        }
    }
    v->readbacks.resize(keep);
    __atomic_store_n(&v->has_readbacks, keep ? 1 : 0, __ATOMIC_RELEASE);
    plat_mutex_unlock(&v->rblock);
}

void vk_mem_readback_copy(Vk *v, VkCommandBuffer cb, VkBuffer src, uint64_t src_off, uint64_t dst_addr, uint64_t size,
                          uint64_t fence) {
    while (size) {
        uint64_t part = size > (16ull << 20) ? (16ull << 20) : size, so;
        uint8_t *m = vk_staging(v, part, &so);
        if (!m) return;
        VkBufferCopy c = {src_off, so, part};
        vkCmdCopyBuffer(cb, src, v->staging, 1, &c);
        plat_mutex_lock(&v->rblock);
        v->readbacks.push_back(Vk::Readback{dst_addr, part, fence, m, 0, 0});
        __atomic_store_n(&v->has_readbacks, 1, __ATOMIC_RELEASE);
        plat_mutex_unlock(&v->rblock);
        src_off += part, dst_addr += part, size -= part;
    }
}

void vk_mem_readback_staged(Vk *v, uint64_t dst_addr, void *map, uint64_t size, uint64_t fence) {
    if (!size || !map) return;
    plat_mutex_lock(&v->rblock);
    v->readbacks.push_back(Vk::Readback{dst_addr, size, fence, map, 0, 0});
    __atomic_store_n(&v->has_readbacks, 1, __ATOMIC_RELEASE);
    plat_mutex_unlock(&v->rblock);
}

void vk_mem_readback_fill(Vk *v, uint64_t dst_addr, uint64_t size, uint32_t val, uint64_t fence) {
    size &= ~3ull;
    if (!size) return;
    plat_mutex_lock(&v->rblock);
    v->readbacks.push_back(Vk::Readback{dst_addr, size, fence, nullptr, val, 1});
    __atomic_store_n(&v->has_readbacks, 1, __ATOMIC_RELEASE);
    plat_mutex_unlock(&v->rblock);
}

// Wait for any in-flight GPU readback overlapping [lo, hi) so uploading those pages from guest RAM does not clobber
// pending GPU writes into the mirror.
static void drain_overlapping(Vk *v, uint64_t lo, uint64_t hi) {
    if (!__atomic_load_n(&v->has_readbacks, __ATOMIC_ACQUIRE)) return;
    uint64_t wait_f = 0;
    plat_mutex_lock(&v->rblock);
    for (const Vk::Readback &rb : v->readbacks)
        if (rb.dst < hi && rb.dst + rb.size > lo && rb.fence > wait_f) wait_f = rb.fence;
    plat_mutex_unlock(&v->rblock);
    if (wait_f) vk_wait(v, wait_f);
}

void vk_mem_upload(Vk *v, VkCommandBuffer cb) {
    uint64_t done = 0;
    vkGetSemaphoreCounterValue(v->dev, v->timeline, &done);
    vk_mem_readback_drain(v, done);
    for (PoolBuf &p : v->pools) {
        if (!p.cpu_visible) continue;
        uint64_t npages = (p.size + 4095) / 4096;
        if (v->pages.size() < npages) v->pages.resize(npages);
        uint64_t got = v->host.written ? v->host.written(v->host.user, p.addr, p.size, v->pages.data(), npages) : UINT64_MAX;
        static const int all = getenv("CG_DIAG_UPLOAD_ALL") != nullptr;   // (diagnosis: every page every batch)
        if (all) got = UINT64_MAX;
        if (!p.buf) {
            // Unbacked lazy pool (e.g. texture-only pool): no VkBuffer mirror exists, so skip staging copies and only
            // mark overlapping images dirty when the CPU modified pages. Keep p.need_full = 1 for future materialization.
            if (got == UINT64_MAX) {
                vk_img_mark_written(v, p.addr, p.size, 0);
            } else {
                for (uint64_t i = 0; i < got;) {
                    uint64_t a = v->pages[i], e = a + 4096;
                    uint64_t j = i + 1;
                    while (j < got && v->pages[j] == e) e += 4096, j++;
                    if (a < p.addr) a = p.addr;
                    if (e > p.addr + p.size) e = p.addr + p.size;
                    if (e > a) vk_img_mark_written(v, a, e - a, 0);
                    i = j;
                }
            }
            continue;
        }
        if (p.need_full || got == UINT64_MAX) {
            int first = p.need_full;
            if (got == UINT64_MAX && !first) {
                static int told;
                if (!told++) vk_log(v, "core: a pool without write tracking (%#llx): it goes up whole every batch", (unsigned long long)p.addr);
            }
            p.need_full = 0;
            if (!first) drain_overlapping(v, p.addr, p.addr + p.size);
            copy_run(v, cb, p, 0, p.size, got == UINT64_MAX && !first ? 1 : 0);
            continue;
        }
        if (v->batch && v->batch->trace) {   // (diagnosis: which pages went up for the traced batch)
            for (uint64_t i = 0; i < got && i < npages; i++) v->traced_pages.insert(v->pages[i]);
        }
        for (uint64_t i = 0; i < got;) {   // runs of consecutive pages
            uint64_t a = v->pages[i], e = a + 4096;
            uint64_t j = i + 1;
            while (j < got && v->pages[j] == e) e += 4096, j++;
            if (a < p.addr) a = p.addr;
            if (e > p.addr + p.size) e = p.addr + p.size;
            if (e > a) {
                drain_overlapping(v, a, e);
                copy_run(v, cb, p, a - p.addr, e - a, 1);
            }
            i = j;
        }
    }
    for (const CgRange &r : v->host_written) {
        const PoolBuf *p = vk_mem_find(v, r.addr, r.size);
        if (p && p->cpu_visible && p->buf) {
            drain_overlapping(v, r.addr, r.addr + r.size);
            copy_run(v, cb, *p, r.addr - p->addr, r.size, 2);
        } else {
            vk_img_mark_written(v, r.addr, r.size, 1);
        }
    }
    v->host_written.clear();
}

}   // namespace cg
