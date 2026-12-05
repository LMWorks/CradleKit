// SPDX-License-Identifier: GPL-3.0-or-later
// Memory of the Vulkan back end (gfx/core/README.md, "Memory"). Two modes (vk_dev.cpp mem_mode_pick):
// - CG_MEM_MIRROR: every pool has a device-local copy at the same offsets; GPU work reads and writes the copy. At the
//   start of each batch the pages the CPU wrote since the last one (the host's write tracking: CgCoreHost.written, and
//   cg_core_written) are copied into a host-visible staging ring and from there into the copy by the batch's own
//   command buffer, so they land in GPU order: work submitted before still sees the old bytes. The images whose
//   storage those pages hold are marked to be uploaded again. GPU writes into a CPU-visible pool's copy are read back
//   into the guest pages after their fence (vk_mem_readback_*), merged so that a byte the CPU stored after the batch
//   was recorded keeps the CPU's value. A copy is made lazily on first buffer use, or at pool_add when the guest page
//   table needs it (every non-texture pool), from the block sub-allocator (vk_alloc); one that cannot be made is not
//   tried again until memory is freed (PoolBuf::fail_gen).
// - CG_MEM_IMPORT (unified memory): a CPU-visible pool's buffer is bound to the guest pages themselves, through a
//   placed map (the pool's pages replaced by the driver's memory, mapped at the same address) or a host-pointer import
//   (the driver wraps the pages as they are), made at pool_add, each a dedicated allocation outside the
//   sub-allocator. Nothing is uploaded or read back for buffers; the write tracking still marks the images over
//   written pages, whose texels (block-linear on the console) are uploaded again. A pool that cannot be backed so
//   gets a copy, as in MIRROR. GPU-only and texture-only pools are copies in both modes.
// A removed copied pool leaves the live mappings. Its old tables and objects remain through the last submitted
// reader. Imported and placed pools wait for their backing to be returned; placed maps copy the pool's last bytes back.
// Spare pools: a removed placed or imported pool of up to SPARE_MAX_POOL keeps its buffer and memory, out of the page
// table and with no descriptor or image over it, so a pool made again over the same storage, size and kind takes them
// back instead of mapping or importing the pages again (Unreal's Bink planes: three pools made and finalized every movie
// frame over a few recurring addresses, about 26 a second in Orbitals' cutscenes). A spare stays only while the guest
// pages under it stay as they are: one goes before the guest's memory is committed or decommitted over it (the host's
// cg_core_memory_changing), when another pool is made over part of it, after SPARE_MAX_NS unused, past SPARE_MAX_N or
// SPARE_MAX_BYTES (the oldest first), when device memory runs out, and with the device. Off unless CG_VK_POOL_SPARES=1:
// Orbitals' Unreal decommits a plane's pages when it frees it and commits them again before the next pool there, so the
// spare goes before it is taken (12% taken back in its cutscene, 2026-12-03), and dropping a placed one copies its bytes.
#include <stdlib.h>
#include <algorithm>
#include <string.h>

#include "vk_int.h"
#include "vk_snapshot.h"

namespace cg {

// Completed tables can be reused. When a root is forked, its untouched L2 tables are shared
// until an edit replaces one of them or the old readers finish.
static Vk::GPagesL2 gpages_l2_alloc(Vk *v) {
    for (size_t i = 0; i < v->gpages_old_l2.size(); i++) {
        auto &old = v->gpages_old_l2[i];
        if (old.fence > v->gpages_done) continue;
        Vk::GPagesL2 page = old.page;
        old = v->gpages_old_l2.back();
        v->gpages_old_l2.pop_back();
        page.generation = v->gpages_generation;
        return page;
    }
    if (v->gpages_slabs.empty() || v->gpages_slabs.back().used >= Vk::GPAGES_SLAB_TABLES) {
        Vk::GPagesSlab s{};
        s.buf = vk_buffer(v, Vk::GPAGES_SLAB_BYTES,
                          VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, &s.a);
        if (!s.buf) {
            vk_log(v, "core: no device memory for guest page table L2 slab");
            return {};
        }
        VkBufferDeviceAddressInfo ai = {VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, nullptr, s.buf};
        s.dev = vkGetBufferDeviceAddress(v->dev, &ai);
        v->gpages_slabs.push_back(s);
    }
    Vk::GPagesSlab &s = v->gpages_slabs.back();
    const uint64_t off = (uint64_t)s.used++ * Vk::GPAGES_L2_BYTES;
    return {(uint64_t *)((uint8_t *)s.a.map + off), s.dev + off, v->gpages_generation};
}

static bool gpages_wait_readers(Vk *v, uint64_t fence) {
    const uint64_t start = submit_profile_enabled ? plat_now_ns() : 0;
    const VkResult result = vk_wait(v, fence, "page_table_readers");
    if (start) {
        v->pool_retire_stats.mapping_waits++;
        v->pool_retire_stats.mapping_wait_ns += plat_now_ns() - start;
    }
    if (result != VK_SUCCESS) return false;
    v->gpages_done = std::max(v->gpages_done, fence);
    return true;
}

// A destructive host edit occurs between batches. The old root stays valid through the
// latest submitted batch; the next submission pushes the new root.
static bool gpages_begin_edit(Vk *v) {
    const uint64_t fence = v->submitted;
    if (fence <= std::max(v->gpages_old_readers, v->gpages_done)) return true;
    uint64_t done = 0;
    const VkResult status = vk_timeline_poll(v->dev, v->timeline, &done);
    if (status != VK_SUCCESS) {
        vk_device_lost(v, status);
        return false;
    }
    v->gpages_done = std::max(v->gpages_done, done);
    if (fence <= v->gpages_done) return true;

    Vk::GPagesRoot root{};
    for (size_t i = 0; i < v->gpages_old_roots.size(); i++) {
        auto &old = v->gpages_old_roots[i];
        if (old.fence > v->gpages_done) continue;
        root = old;
        old = v->gpages_old_roots.back();
        v->gpages_old_roots.pop_back();
        break;
    }
    if (!root.buf) {
        root.buf = vk_buffer(v, Vk::GPAGES_L1_BYTES,
                             VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                             VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, &root.a);
        if (!root.buf) return gpages_wait_readers(v, fence);
        VkBufferDeviceAddressInfo ai = {VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, nullptr, root.buf};
        root.dev = vkGetBufferDeviceAddress(v->dev, &ai);
    }
    memcpy(root.a.map, v->gpages_a.map, Vk::GPAGES_L1_BYTES);
    v->gpages_old_roots.push_back({v->gpages, v->gpages_a, v->gpages_addr, fence});
    v->gpages = root.buf;
    v->gpages_a = root.a;
    v->gpages_addr = root.dev;
    v->gpages_old_readers = fence;
    v->gpages_generation++;
    if (v->trace_loss)
        vk_log(v, "core: GPU page table root %#llx replaced with %#llx, old readers through batch %llu",
               (unsigned long long)v->gpages_old_roots.back().dev, (unsigned long long)v->gpages_addr,
               (unsigned long long)fence);
    return true;
}

static uint64_t *gpages_l2_get(Vk *v, uint32_t l1_idx, bool create, bool edit = false) {
    auto it = v->gpages_l2.find(l1_idx);
    if (it != v->gpages_l2.end()) {
        auto &old = it->second;
        if (!edit || old.generation == v->gpages_generation || v->gpages_old_readers <= v->gpages_done) return old.cpu;
        Vk::GPagesL2 page = gpages_l2_alloc(v);
        if (!page.cpu) return gpages_wait_readers(v, v->gpages_old_readers) ? old.cpu : nullptr;
        memcpy(page.cpu, old.cpu, Vk::GPAGES_L2_BYTES);
        v->gpages_old_l2.push_back({old, v->gpages_old_readers});
        old = page;
        __atomic_store_n((uint64_t *)v->gpages_a.map + l1_idx, page.dev, __ATOMIC_RELEASE);
        return page.cpu;
    }
    if (!create) return nullptr;
    Vk::GPagesL2 page = gpages_l2_alloc(v);
    if (!page.cpu) return nullptr;
    memset(page.cpu, 0, Vk::GPAGES_L2_BYTES);
    v->gpages_l2.emplace(l1_idx, page);
    __atomic_store_n((uint64_t *)v->gpages_a.map + l1_idx, page.dev, __ATOMIC_RELEASE);
    return page.cpu;
}

// The two-level guest page table's entries of [addr, addr + size) within [0, 1 TiB): the pool's device address per
// whole 4 KiB page (buf from base), or 0 when unmapping
static bool pages_map(Vk *v, uint64_t addr, uint64_t size, VkBuffer buf, VkBuffer unmap = VK_NULL_HANDLE,
                      bool edit = false) {
    if (!v->gpages || addr >= Vk::GPAGES_LIMIT || !size) return true;
    uint64_t hi = size > Vk::GPAGES_LIMIT - addr ? Vk::GPAGES_LIMIT : addr + size;
    const uint64_t lo = (addr + 4095) & ~4095ull;   // (whole 4 KiB pages of the pool only)
    hi &= ~4095ull;
    if (lo >= hi) return true;
    uint64_t dev = 0;
    if (buf || unmap) {
        VkBufferDeviceAddressInfo ai = {VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, nullptr, buf ? buf : unmap};
        dev = vkGetBufferDeviceAddress(v->dev, &ai);
    }
    if (v->trace_loss)
        vk_log(v, "core: GPU mapping guest %#llx size %#llx GPU %#llx after batch %llu",
               (unsigned long long)addr, (unsigned long long)size, buf ? (unsigned long long)dev : 0ull,
               (unsigned long long)v->submitted);
    for (uint64_t a = lo; a < hi; ) {
        const uint32_t l1_idx = (uint32_t)(a >> 22);
        const uint64_t chunk_end = (uint64_t)(l1_idx + 1) << 22;
        const uint64_t end = hi < chunk_end ? hi : chunk_end;
        uint64_t *l2 = gpages_l2_get(v, l1_idx, buf != VK_NULL_HANDLE);
        if (l2 && edit) {
            l2 = gpages_l2_get(v, l1_idx, false, true);
            if (!l2) return false;
        }
        if (l2) {
            for (; a < end; a += 4096) {
                const uint32_t l2_idx = (uint32_t)((a >> 12) & 0x3ffu);
                if (unmap && l2[l2_idx] != dev + (a - addr)) continue;
                const uint64_t val = buf ? dev + (a - addr) : 0;
                if (val && !l2[l2_idx]) v->gpages_mapped++;
                else if (!val && l2[l2_idx]) v->gpages_mapped--;
                __atomic_store_n(&l2[l2_idx], val, __ATOMIC_RELEASE);
            }
        } else {
            a = end;
        }
    }
    return true;
}

// Whether any whole 4 KiB page of [addr, addr + size) has a guest page table entry (what work in flight may read)
static int pages_any(Vk *v, uint64_t addr, uint64_t size) {
    if (!v->gpages || addr >= Vk::GPAGES_LIMIT || !size) return 0;
    uint64_t hi = size > Vk::GPAGES_LIMIT - addr ? Vk::GPAGES_LIMIT : addr + size;
    const uint64_t lo = (addr + 4095) & ~4095ull;
    hi &= ~4095ull;
    for (uint64_t a = lo; a < hi;) {
        const uint32_t l1_idx = (uint32_t)(a >> 22);
        const uint64_t chunk_end = (uint64_t)(l1_idx + 1) << 22, end = hi < chunk_end ? hi : chunk_end;
        if (const uint64_t *l2 = gpages_l2_get(v, l1_idx, 0))
            for (; a < end; a += 4096)
                if (__atomic_load_n(&l2[(a >> 12) & 0x3ffu], __ATOMIC_ACQUIRE)) return 1;
        a = end;
    }
    return 0;
}

static VkBufferUsageFlags pool_usage(const Vk *v) {
    VkBufferUsageFlags u = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                           VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                           VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
                           VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
                           // (buffer textures and images in the pools: texel buffer views of the pool's bytes)
                           VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT;
    if (v->has_bda) u |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;   // (the guest page table's entries)
    return u;
}

// A memory type among bits the host sees coherently: device-local and cached preferred. UINT32_MAX: none
static uint32_t host_type(const Vk *v, uint32_t bits) {
    const VkMemoryPropertyFlags need = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    uint32_t best = UINT32_MAX;
    int best_score = -1;
    for (uint32_t i = 0; i < v->mp.memoryTypeCount; i++) {
        VkMemoryPropertyFlags f = v->mp.memoryTypes[i].propertyFlags;
        if (!(bits >> i & 1) || (f & need) != need) continue;
        int score = (f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT ? 2 : 0) + (f & VK_MEMORY_PROPERTY_HOST_CACHED_BIT ? 1 : 0);
        if (score > best_score) best = i, best_score = score;
    }
    return best;
}

static VkResult alloc_mem(Vk *v, uint64_t n, uint32_t type, const void *chain, VkDeviceMemory *mem) {
    // (buffer device addresses: the guest page table's entries)
    VkMemoryAllocateFlagsInfo fl = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, chain, VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT, 0};
    VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, v->has_bda ? (const void *)&fl : chain, n, type};
    return vkAllocateMemory(v->dev, &ai, nullptr, mem);
}

// [a, a + n) is committed read-write in the platform's guest memory (what a placed map may replace and protect again)
static int guest_rw(uint64_t a, uint64_t n) {
    for (uint64_t e, end = a + n; a < end; a = e)
        if (plat_mem_state(a, end, &e) != PLAT_PROT_RW || e <= a) return 0;
    return 1;
}

// A placed map (VK_EXT_map_memory_placed): an allocation of the pool's size filled with its bytes, then mapped by the
// driver over the pool's pages, which it replaces: the game's pages ARE the buffer's memory. Only a pool of whole
// host pages (placed_align), so that no neighbour's bytes move (another thread could write them in between); a write
// into the pool itself between the copy and the map would be lost (a game does not use a pool it is still
// registering). The platform's write watch (page protection on macOS) is told the pages are written: the next query
// re-arms them over the new mapping.
static int back_placed(Vk *v, PoolBuf &p) {
    if (!v->has_placed || p.addr % v->placed_align || p.size % v->placed_align || !guest_rw(p.addr, p.size)) return 0;
    VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, p.size, pool_usage(v), VK_SHARING_MODE_EXCLUSIVE};
    VkBuffer b = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    const char *why = nullptr;
    if (vkCreateBuffer(v->dev, &bi, nullptr, &b)) return 0;
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(v->dev, b, &req);
    uint32_t type = host_type(v, req.memoryTypeBits);
    void *m = nullptr;
    if (type == UINT32_MAX) why = "no host-visible coherent memory type";
    else if (req.size > p.size) why = "the buffer needs more than the pool's bytes";
    else if (alloc_mem(v, p.size, type, nullptr, &mem)) why = "no memory", mem = VK_NULL_HANDLE;
    else if (vkBindBufferMemory(v->dev, b, mem, 0)) why = "bind failed";
    else if (vkMapMemory(v->dev, mem, 0, VK_WHOLE_SIZE, 0, &m) || !m) why = "map failed";
    if (!why) {
        memcpy(m, (const void *)(uintptr_t)p.addr, p.size);
        vkUnmapMemory(v->dev, mem);
        VkMemoryMapPlacedInfoEXT pl = {VK_STRUCTURE_TYPE_MEMORY_MAP_PLACED_INFO_EXT, nullptr, (void *)(uintptr_t)p.addr};
        VkMemoryMapInfoKHR mi = {VK_STRUCTURE_TYPE_MEMORY_MAP_INFO_KHR, &pl, VK_MEMORY_MAP_PLACED_BIT_EXT, mem, 0, VK_WHOLE_SIZE};
        void *at = nullptr;
        VkResult r = v->map2(v->dev, &mi, &at);
        if (r || at != (void *)(uintptr_t)p.addr) {
            // the pages may be gone: fresh ones with the bytes back from the allocation
            if (!r) {
                VkMemoryUnmapInfoKHR ui = {VK_STRUCTURE_TYPE_MEMORY_UNMAP_INFO_KHR, nullptr, 0, mem};
                v->unmap2(v->dev, &ui);
            }
            if (!guest_rw(p.addr, p.size) || !plat_mem_replace_anon(p.addr, p.size) ||
                vkMapMemory(v->dev, mem, 0, VK_WHOLE_SIZE, 0, &m)) {
                vk_log(v, "core: pool %#llx: a failed placed map lost its pages", (unsigned long long)p.addr);
                abort();
            }
            plat_mem_prewrite(p.addr, p.size);
            memcpy((void *)(uintptr_t)p.addr, m, p.size);
            vkUnmapMemory(v->dev, mem);
            why = "placed map failed";
        }
    }
    if (why) {
        static int told;
        if (told++ < 4) vk_log(v, "core: pool %#llx (%.1f MiB) not placed: %s", (unsigned long long)p.addr, p.size / 1048576.0, why);
        if (mem) vkFreeMemory(v->dev, mem, nullptr);
        vkDestroyBuffer(v->dev, b, nullptr);
        return 0;
    }
    // The write watch over the driver's pages, which are writable: its state made to match (armed host pages taken
    // as written); the next query of written pages re-arms them
    plat_mem_prewrite(p.addr, p.size);
    p.buf = b, p.a.mem = mem, p.a.map = (void *)(uintptr_t)p.addr, p.kind = POOL_PLACED;
    p.lo = p.addr, p.hi = p.addr + p.size;
    return 1;
}

// A host-pointer import (VK_EXT_external_memory_host) of the host pages the pool touches ([lo, hi), import_align: a
// pool of 4 KiB guest pages shares its edge pages with its neighbours, which an import leaves as they are; two
// imports may cover the same page). The buffer is the pool's size, bound at the pool's offset in the import. The
// pages must be writable when they are imported: KosmicKrisp (Metal) imports a read-only page, such as one the write
// watch armed, as one whose GPU writes never reach the CPU (2026-12-01, M4). Protection changed after the import is
// fine (the watch arms and disarms them as before), so the watch is disarmed over them first: they count as written
// once, and the next query arms them again.
static int back_imported(Vk *v, PoolBuf &p) {
    if (!v->has_host_import) return 0;
    uint64_t al = v->import_align, lo = p.addr & ~(al - 1), hi = (p.addr + p.size + al - 1) & ~(al - 1), off = p.addr - lo;
    VkMemoryHostPointerPropertiesEXT hp = {VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT};
    const char *why = nullptr;
    uint64_t e;
    if (plat_mem_state(p.addr, p.addr + p.size, &e) != PLAT_MEM_FREE && !guest_rw(p.addr, p.size)) {
        static int told;
        if (told++ < 4) vk_log(v, "core: pool %#llx (%.1f MiB) not imported: its guest pages are not all read-write",
                               (unsigned long long)p.addr, p.size / 1048576.0);
        return 0;
    }
    plat_mem_prewrite(lo, hi - lo);
    VkExternalMemoryBufferCreateInfo eb = {VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO, nullptr,
                                           VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT};
    VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, &eb, 0, p.size, pool_usage(v), VK_SHARING_MODE_EXCLUSIVE};
    VkBuffer b = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkMemoryRequirements req = {};
    uint32_t type = UINT32_MAX;
    if (v->host_props(v->dev, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, (void *)(uintptr_t)lo, &hp) ||
        !hp.memoryTypeBits)
        why = "the pages cannot be imported";
    else if (vkCreateBuffer(v->dev, &bi, nullptr, &b))
        why = "no buffer", b = VK_NULL_HANDLE;
    if (!why) {
        vkGetBufferMemoryRequirements(v->dev, b, &req);
        type = host_type(v, req.memoryTypeBits & hp.memoryTypeBits);
        if (type == UINT32_MAX) why = "no host-visible coherent memory type for the import";
        else if (off % (req.alignment ? req.alignment : 1)) why = "the pool's offset in its host page breaks the buffer's alignment";
        else if (req.size > hi - lo - off) why = "the buffer needs more than the import holds";
    }
    if (!why) {
        VkImportMemoryHostPointerInfoEXT im = {VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT, nullptr,
                                               VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, (void *)(uintptr_t)lo};
        if (alloc_mem(v, hi - lo, type, &im, &mem)) why = "the import failed", mem = VK_NULL_HANDLE;
        else if (vkBindBufferMemory(v->dev, b, mem, off)) why = "bind failed";
    }
    if (why) {
        static int told;
        if (told++ < 4) vk_log(v, "core: pool %#llx (%.1f MiB) not imported: %s", (unsigned long long)p.addr, p.size / 1048576.0, why);
        if (mem) vkFreeMemory(v->dev, mem, nullptr);
        if (b) vkDestroyBuffer(v->dev, b, nullptr);
        return 0;
    }
    p.buf = b, p.a.mem = mem, p.a.map = (void *)(uintptr_t)lo, p.kind = POOL_IMPORTED, p.lo = lo, p.hi = hi;
    return 1;
}

// Publishes a pool's buffer in the guest page table. Waits for submitted GPU work first: on Metal 4 (KosmicKrisp),
// in-flight command buffers carry an earlier MTLResidencySet snapshot that excludes new buffers.
static void virt_refresh(Vk *v, uint64_t plo, uint64_t phi, bool edit);
// Publish into the current page table. A retired pool was already unmapped in this version. Overlapping a still-live
// physical registration waits before replacing its entries.
static void pool_publish(Vk *v, PoolBuf &p, int idle, bool edit = false) {
    if (v->gpages && pages_any(v, p.addr, p.size) && !idle) vk_wait_all(v, "pool_release");
    pages_map(v, p.addr, p.size, p.buf);
    v->pools_backed++;
    if (v->virt) virt_refresh(v, p.addr, p.addr + p.size, edit);   // (virtual pages mapped to it)
}

// A copy or an image not made for want of memory: counted, and logged for the first ones
static void alloc_failed(Vk *v, const char *what, uint64_t size, uint64_t addr) {
    vk_mem_spares_drop(v, 0, UINT64_MAX, "device memory ran out");   // (the next try finds their memory)
    static int told;
    if (told++ < 8)
        vk_log(v, "core: memory: no device memory for %s of %.1f MiB at %#llx (not tried again until memory is freed)",
               what, size / 1048576.0, (unsigned long long)addr);
}

// ---- spare pools (the file's header)
static const uint64_t SPARE_MAX_POOL = 16ull << 20, SPARE_MAX_BYTES = 128ull << 20, SPARE_MAX_NS = 250000000ull;
static const size_t SPARE_MAX_N = 32;

static void pool_release(Vk *v, PoolBuf &p);

// Frees spare i (spare_lock held)
static void spare_free_locked(Vk *v, size_t i) {
    SparePool &sp = v->spares[i];
    v->spare_bytes -= sp.p.size;
    pool_release(v, sp.p);
    v->spares.erase(v->spares.begin() + (ptrdiff_t)i);
    __atomic_store_n(&v->spare_n, (int)v->spares.size(), __ATOMIC_RELEASE);
    __atomic_add_fetch(&v->mem_free_gen, 1, __ATOMIC_RELAXED);   // (a pool or image that did not fit may now)
    v->spare_dropped++;
}

void vk_mem_spares_drop(Vk *v, uint64_t addr, uint64_t size, const char *why) {
    if (!__atomic_load_n(&v->spare_ready, __ATOMIC_ACQUIRE) || !__atomic_load_n(&v->spare_n, __ATOMIC_ACQUIRE)) return;
    const uint64_t end = size > UINT64_MAX - addr ? UINT64_MAX : addr + size;
    plat_mutex_lock(&v->spare_lock);
    for (size_t i = v->spares.size(); i--;) {
        const PoolBuf &q = v->spares[i].p;
        if (q.lo < end && addr < q.hi) {   // (the host pages it holds: a placed map's or an import's)
            static int told;
            if (told++ < 4) vk_log(v, "core: spare pool %#llx dropped: %s", (unsigned long long)q.addr, why);
            spare_free_locked(v, i);
        }
    }
    plat_mutex_unlock(&v->spare_lock);
}

void vk_mem_spares_age(Vk *v) {
    if (!__atomic_load_n(&v->spare_n, __ATOMIC_ACQUIRE)) return;
    const uint64_t now = plat_now_ns();
    plat_mutex_lock(&v->spare_lock);
    for (size_t i = v->spares.size(); i--;)
        if (now - v->spares[i].at_ns > SPARE_MAX_NS) spare_free_locked(v, i);
    plat_mutex_unlock(&v->spare_lock);
}

// A removed pool kept (1), or not one to keep (0: the caller frees it)
static int spare_keep(Vk *v, const PoolBuf &p) {
    if (v->no_spares || p.kind == POOL_COPY || !p.buf || p.size > SPARE_MAX_POOL) return 0;
    plat_mutex_lock(&v->spare_lock);
    while (!v->spares.empty() && (v->spares.size() >= SPARE_MAX_N || v->spare_bytes + p.size > SPARE_MAX_BYTES))
        spare_free_locked(v, 0);   // (the oldest)
    SparePool sp;
    sp.p = p, sp.at_ns = plat_now_ns();
    v->spares.push_back(sp);
    v->spare_bytes += p.size;
    v->spare_kept++;
    __atomic_store_n(&v->spare_n, (int)v->spares.size(), __ATOMIC_RELEASE);
    plat_mutex_unlock(&v->spare_lock);
    return 1;
}

// The spare for a pool made over [addr, addr + size) of this kind, taken (1 and *out), or none (0); spares over part
// of the range go (the new pool's own map or import would cover their pages)
static int spare_take(Vk *v, uint64_t addr, uint64_t size, const PoolBuf &want, PoolBuf *out) {
    if (!__atomic_load_n(&v->spare_n, __ATOMIC_ACQUIRE)) return 0;
    int got = 0;
    plat_mutex_lock(&v->spare_lock);
    for (size_t i = v->spares.size(); i--;) {
        const PoolBuf &q = v->spares[i].p;
        if (!got && q.addr == addr && q.size == size && q.cpu_visible == want.cpu_visible &&
            q.texture_only == want.texture_only) {
            *out = q;
            v->spare_bytes -= q.size;
            v->spares.erase(v->spares.begin() + (ptrdiff_t)i);
            __atomic_store_n(&v->spare_n, (int)v->spares.size(), __ATOMIC_RELEASE);
            v->spare_hits++;
            got = 1;
        } else if (q.lo < addr + size && addr < q.hi) {
            spare_free_locked(v, i);
        }
    }
    plat_mutex_unlock(&v->spare_lock);
    return got;
}

// The device-local copy of pool p, made on first buffer use (or at pool_add, CG_VK_LAZY_POOLS=0 or the guest page
// table): a CPU-visible pool's bytes go up at once through a command buffer of its own, and only then is the copy
// published (its buffer set, its pages in the guest page table): no command ever sees it without its bytes. A copy
// that cannot be made (its buffer, or the buffer its bytes go up through) is remembered: not tried again (no wait, no
// eviction) until memory is freed (Vk::mem_free_gen)
static int materialize_pool(Vk *v, PoolBuf &p, bool edit = false) {
    if (p.buf) return 1;
    if (p.fail_gen && p.fail_gen == v->mem_free_gen + 1) {
        v->alloc_retries_skipped++;
        if (v->batch) v->batch->alloc_retries_skipped++;
        return 0;
    }
    const VkBufferUsageFlags u = pool_usage(v);
    Alloc pa;
    VkBuffer pb = vk_buffer(v, p.size, u, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &pa);
    if (!pb && !v->retired_pools.empty()) {
        uint64_t done = 0;
        const VkResult status = vk_timeline_poll(v->dev, v->timeline, &done);
        if (status == VK_SUCCESS) {
            const size_t pending = v->retired_pools.size();
            vk_mem_reclaim_pools(v, done, false);
            if (v->retired_pools.size() < pending)
                pb = vk_buffer(v, p.size, u, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &pa);
        } else {
            vk_device_lost(v, status);
        }
    }
    if (!pb && !v->cur_in_pass) {
        vk_img_evict(v, p.size > (128ull << 20) ? p.size : (128ull << 20), 1);
        pb = vk_buffer(v, p.size, u, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &pa);
    }
    if (!pb) {
        p.fail_gen = v->mem_free_gen + 1;
        alloc_failed(v, "a pool", p.size, p.addr);
        return 0;
    }
    int uploaded = 0;
    if (p.cpu_visible && p.need_full) {
        // Upload initial guest bytes via a self-contained one-shot command buffer so materialization never touches
        // v->cur_cb or triggers vk_mem_flush_midbatch() while a batch or render pass is mid-record.
        uint64_t chunk = p.size < (16ull << 20) ? p.size : (16ull << 20);
        Alloc ta;
        VkBuffer tb = VK_NULL_HANDLE;
        if (v->fail_pool_upload > 0) v->fail_pool_upload--;   // (tests: as if no memory for it)
        else {
            tb = vk_buffer(v, chunk, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                           VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, &ta);
            if (!tb && chunk > (1ull << 20)) {
                chunk = 1ull << 20;
                tb = vk_buffer(v, chunk, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                               VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, &ta);
            }
        }
        if (!tb) {   // its bytes cannot go up: not published (its contents would be undefined for the batch)
            vkDestroyBuffer(v->dev, pb, nullptr), vk_free(v, &pa);
            p.fail_gen = v->mem_free_gen + 1;
            alloc_failed(v, "a pool's first upload", chunk, p.addr);
            return 0;
        }
        for (uint64_t off = 0; off < p.size; off += chunk) {
            const uint64_t part = p.size - off < chunk ? p.size - off : chunk;
            memcpy(ta.map, vk_encode_bytes(v, p.addr + off, part), part);
            VkCommandPool pool;
            VkCommandBuffer cb = vk_once_begin(v, &pool);
            VkBufferCopy c = {0, off, part};
            vkCmdCopyBuffer(cb, tb, pb, 1, &c);
            vk_barrier_all(cb);
            if (vk_once_end(v, pool, cb) != VK_SUCCESS) {
                vkDestroyBuffer(v->dev, tb, nullptr), vk_free(v, &ta);
                vkDestroyBuffer(v->dev, pb, nullptr), vk_free(v, &pa);
                return 0;
            }
            if (v->watch_thread) {
                PoolBuf backing = p;
                backing.buf = pb;
                vk_watch_write(v, backing, WatchWriteKind::Initial, off, part,
                               v->encode_bytes && v->encode_bytes->find(p.addr + off, part) ? 1 : 0,
                               UINT32_MAX, 0, 0, 0, 0, 0, (const uint8_t *)ta.map);
            }
        }
        vkDestroyBuffer(v->dev, tb, nullptr), vk_free(v, &ta);
        p.need_full = 0;
        uploaded = 1;
    }
    p.buf = pb, p.a = pa, p.fail_gen = 0;
    pool_publish(v, p, uploaded, edit);   // (vk_once_end already drained the queue when uploaded != 0)
    return 1;
}

// (no shared state: new objects, the platform's memory calls and Vk's fixed fields; vk_mem_pool_prepare's thread may
// be any. The told counters are racy logging only)
PoolBuf *vk_mem_pool_prepare(Vk *v, uint64_t addr, uint64_t size, uint32_t flags) {
    if (!(flags & CG_POOL_CPU_VISIBLE) || (flags & CG_POOL_TEXTURE_ONLY) || v->mem_mode != CG_MEM_IMPORT || !v->no_spares)
        return nullptr;   // (spares are taken at the add, under the lock)
    PoolBuf *p = new PoolBuf();
    p->addr = addr, p->size = size, p->cpu_visible = 1;
    if (back_placed(v, *p) || back_imported(v, *p)) return p;
    delete p;
    return nullptr;
}

// A capture's start and its replay (cradlegfx/core.h cg_core_gpu_pools): the device copies of the pools the CPU cannot
// see, which only GPU work fills, through a host buffer of 16 MiB
static const uint64_t GPU_POOL_PIECE = 16ull << 20;
static VkBuffer host_piece(Vk *v, VkBufferUsageFlags usage, Alloc *a) {
    VkBuffer b = vk_buffer(v, GPU_POOL_PIECE, usage, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                           VK_MEMORY_PROPERTY_HOST_CACHED_BIT, a);
    if (!b) b = vk_buffer(v, GPU_POOL_PIECE, usage, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, a);
    return b;
}

uint64_t vk_mem_gpu_pools(Vk *v, CgCorePoolFn fn, void *u) {
    vk_wait_all(v, "pool_snapshot");
    Alloc ta;
    VkBuffer tb = host_piece(v, VK_BUFFER_USAGE_TRANSFER_DST_BIT, &ta);
    if (!tb) return 0;
    uint64_t bytes = 0;
    for (const PoolBuf &p : v->pools) {
        if (p.cpu_visible || p.kind != POOL_COPY || !p.buf) continue;
        for (uint64_t off = 0; off < p.size; off += GPU_POOL_PIECE) {
            const uint64_t part = p.size - off < GPU_POOL_PIECE ? p.size - off : GPU_POOL_PIECE;
            VkCommandPool pool;
            VkCommandBuffer cb = vk_once_begin(v, &pool);
            vk_barrier_all(cb);
            VkBufferCopy c = {off, 0, part};
            vkCmdCopyBuffer(cb, p.buf, tb, 1, &c);
            vk_barrier_all(cb);
            vk_once_end(v, pool, cb);
            fn(u, p.addr, off, (const uint8_t *)ta.map, part);
            bytes += part;
        }
    }
    vkDestroyBuffer(v->dev, tb, nullptr), vk_free(v, &ta);
    return bytes;
}

int vk_mem_pool_restore(Vk *v, uint64_t pool, uint64_t offset, const uint8_t *bytes, uint64_t n) {
    PoolBuf *p = nullptr;
    for (PoolBuf &q : v->pools)
        if (q.addr == pool) p = &q;
    if (!p || p->cpu_visible || p->kind != POOL_COPY || offset > p->size || n > p->size - offset) return 0;
    if (!p->buf && !materialize_pool(v, *p)) return 0;
    Alloc ta;
    VkBuffer tb = host_piece(v, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, &ta);
    if (!tb) return 0;
    vk_wait_all(v, "pool_restore");
    for (uint64_t at = 0; at < n; at += GPU_POOL_PIECE) {
        const uint64_t part = n - at < GPU_POOL_PIECE ? n - at : GPU_POOL_PIECE;
        memcpy(ta.map, bytes + at, part);
        VkCommandPool cp;
        VkCommandBuffer cb = vk_once_begin(v, &cp);
        vk_barrier_all(cb);
        VkBufferCopy c = {0, offset + at, part};
        vkCmdCopyBuffer(cb, tb, p->buf, 1, &c);
        vk_barrier_all(cb);
        vk_once_end(v, cp, cb);
    }
    vkDestroyBuffer(v->dev, tb, nullptr), vk_free(v, &ta);
    return 1;
}

void vk_mem_pool_add(Vk *v, uint64_t addr, uint64_t size, uint32_t flags, PoolBuf *prepared) {
    for (const PoolBuf &p : v->pools)
        if (p.addr == addr) {
            if (prepared) pool_release(v, *prepared), delete prepared;   // (a placed map undone: the bytes kept)
            return;
        }
    PoolBuf p{};
    p.addr = addr, p.size = size;
    p.cpu_visible = (flags & CG_POOL_CPU_VISIBLE) != 0;
    p.texture_only = (flags & CG_POOL_TEXTURE_ONLY) != 0;
    p.need_full = p.cpu_visible;
    // IMPORT: a CPU-visible pool backed by its guest pages now, while the game does not use it yet (a placed map
    // copies the bytes, then maps over them). Texture-only pools stay lazy copies.
    PoolBuf sp;
    const int spared = !prepared && p.cpu_visible && !p.texture_only && v->mem_mode == CG_MEM_IMPORT &&
                       spare_take(v, addr, size, p, &sp);
    if (spared) p = sp;   // (its buffer over the same pages: placed or imported as before)
    if (prepared) p = *prepared, p.texture_only = (flags & CG_POOL_TEXTURE_ONLY) != 0, delete prepared;
    p.no_cpu_write = p.cpu_visible && (flags & CG_POOL_NO_CPU_WRITE) != 0;
    if (v->trace_loss) p.watch_id = ++v->watch_pool_id;
    if (v->watch_thread) {
        plat_mutex_lock(&v->watch_history_lock);
        v->watch_pool_ranges[addr] = size;
        plat_mutex_unlock(&v->watch_history_lock);
    }
    const int backed = spared || prepared || (p.cpu_visible && !p.texture_only && v->mem_mode == CG_MEM_IMPORT &&
                                              (back_placed(v, p) || back_imported(v, p)));
    if (backed) p.need_full = 0;
    size_t i = 0;
    while (i < v->pools.size() && v->pools[i].addr < addr) i++;
    v->pools.insert(v->pools.begin() + (ptrdiff_t)i, p);
    vk_img_write_back_pools_changed(v, addr, i + 1 < v->pools.size() ? v->pools[i + 1].addr : UINT64_MAX);
    if (backed) pool_publish(v, v->pools[i], 0);
    else if (p.cpu_visible && !p.texture_only && v->mem_mode == CG_MEM_IMPORT) {
        static int told;
        if (told++ < 4) vk_log(v, "core: pool %#llx (%.1f MiB): a device-local copy instead", (unsigned long long)addr, size / 1048576.0);
    }
    // By default (v->lazy_pools), defer VkBuffer allocation until a buffer/transfer command actually uses the pool,
    // so texture/render-target pools never duplicate their backing storage on unified-memory GPUs. Not with the guest
    // page table: a shader reaches a pool through pointers it reads from memory, without any command naming the pool,
    // and an unmaterialized pool has no table entries (its reads would give zeros, its writes would be lost).
    if (!backed && (!v->lazy_pools || v->gpages) && !v->pools[i].texture_only) materialize_pool(v, v->pools[i]);
    static const int diag = getenv("CG_DIAG_POOLS") != nullptr;   // (diagnosis: every pool as it comes)
    if (diag) {
        const PoolBuf &q = v->pools[i];
        vk_log(v, "core: pool %#llx + %.2f MiB %s%s%s: %s%s", (unsigned long long)addr, size / 1048576.0,
               q.cpu_visible ? "CPU-visible" : "GPU-only", q.texture_only ? ", texture-only" : "",
               q.no_cpu_write ? ", not written by the CPU" : "",
               q.kind == POOL_PLACED ? "placed" : q.kind == POOL_IMPORTED ? "imported" : q.buf ? "copy" : "copy (lazy, not made yet)",
               spared ? " (a spare)" : "");
    }
}

// Undoes a placed map (the GPU done with the pool): the driver's map leaves the range reserved and inaccessible, fresh
// pages replace it (the platform protects them again for its write watch) and get the pool's last bytes back, so the
// game's memory outlives the pool as on the console.
static void placed_undo(Vk *v, PoolBuf &p) {
    VkMemoryUnmapInfoKHR ui = {VK_STRUCTURE_TYPE_MEMORY_UNMAP_INFO_KHR, nullptr, VK_MEMORY_UNMAP_RESERVE_BIT_EXT, p.a.mem};
    void *m = nullptr;
    if (v->unmap2(v->dev, &ui) || !plat_mem_replace_anon(p.lo, p.hi - p.lo) ||
        vkMapMemory(v->dev, p.a.mem, 0, VK_WHOLE_SIZE, 0, &m) || !m) {
        vk_log(v, "core: pool %#llx: its placed map could not be undone", (unsigned long long)p.addr);
        abort();
    }
    plat_mem_prewrite(p.lo, p.hi - p.lo);   // (one disarm, not a write fault per host page)
    memcpy((void *)(uintptr_t)p.lo, m, p.hi - p.lo);
    vkUnmapMemory(v->dev, p.a.mem);
}

// A pool's buffer and memory freed (the device idle): a placed map undone first. Imported and placed memory is a
// dedicated allocation of the pool's own, never the sub-allocator's.
static void pool_release(Vk *v, PoolBuf &p) {
    if (p.kind == POOL_PLACED) placed_undo(v, p);
    vkDestroyBuffer(v->dev, p.buf, nullptr);
    if (p.kind == POOL_COPY) vk_free(v, &p.a);
    else vkFreeMemory(v->dev, p.a.mem, nullptr), p.a = {};
    p.buf = VK_NULL_HANDLE;
}

void vk_mem_free(Vk *v) {
    if (v->spare_kept)
        vk_log(v, "core: spare pools: %llu kept, %llu taken again, %llu dropped", (unsigned long long)v->spare_kept,
               (unsigned long long)v->spare_hits, (unsigned long long)v->spare_dropped);
    vk_mem_spares_drop(v, 0, UINT64_MAX, "the device goes");
    for (PoolBuf &p : v->pools)
        if (p.buf) pool_release(v, p);
    v->pools.clear(), v->pools_backed = 0;
}

void vk_mem_host_barrier(Vk *v, VkCommandBuffer cb) {
    if (v->mem_mode != CG_MEM_IMPORT) return;
    // The batch's writes into the guest pages made available to the host: the CPU reads them after the fence (the
    // memory is host-coherent: no invalidate). The host's own writes before the submit need no barrier: a queue
    // submission makes them visible to the work it submits.
    VkMemoryBarrier2 mb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, nullptr, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                           VK_ACCESS_2_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_2_HOST_BIT,
                           VK_ACCESS_2_HOST_READ_BIT | VK_ACCESS_2_HOST_WRITE_BIT};
    VkDependencyInfo di = {VK_STRUCTURE_TYPE_DEPENDENCY_INFO, nullptr, 0, 1, &mb, 0, nullptr, 0, nullptr};
    vkCmdPipelineBarrier2(cb, &di);
}

void vk_mem_reclaim_pools(Vk *v, uint64_t done, bool edit_pending) {
    v->gpages_done = std::max(v->gpages_done, done);
    auto &retired = v->retired_pools;
    auto released = std::remove_if(retired.begin(), retired.end(), [&](Vk::RetiredPool &r) {
        if (r.fence > done) return false;
        if (r.mapped) {
            if (!edit_pending || !gpages_begin_edit(v) || !pages_map(v, r.pool.addr, r.pool.size, VK_NULL_HANDLE, r.pool.buf, true))
                return false;
            r.mapped = false;
        }
        for (const Img *im : r.images)
            if (im->img == v->present_src && v->present_fence) {
                const VkResult status = vkWaitForFences(v->dev, 1, &v->present_fence, VK_TRUE, 0);
                if (status != VK_SUCCESS) {
                    if (status == VK_ERROR_DEVICE_LOST) vk_device_lost(v, status);
                    return false;
                }
                v->present_src = VK_NULL_HANDLE;
            }
        for (VkBufferView view : r.views) vkDestroyBufferView(v->dev, view, nullptr);
        for (Img *im : r.images) vk_img_destroy(v, im);
        if (r.pool.buf) pool_release(v, r.pool), v->mem_free_gen++;
        return true;
    });
    retired.erase(released, retired.end());
    v->pool_retire_stats.pending = retired.size();
}

static void readbacks_retire(Vk *v, uint64_t addr, uint64_t size, uint64_t done);

void vk_mem_pool_remove(Vk *v, uint64_t addr, uint64_t fence) {
    auto it = std::lower_bound(v->pools.begin(), v->pools.end(), addr,
                               [](const PoolBuf &p, uint64_t at) { return p.addr < at; });
    if (it == v->pools.end() || it->addr != addr) return;
    PoolBuf &p = *it;
    const bool backed = p.buf != VK_NULL_HANDLE;
    static const int diag = getenv("CG_DIAG_POOLS") != nullptr;
    if (diag) vk_log(v, "core: pool %#llx removed", (unsigned long long)addr);

    // Core maintenance can use the pool after the guest's last use. Cover every submitted batch.
    if (fence != UINT64_MAX && fence > v->submitted)
        vk_log(v, "core: pool %#llx removal names unsubmitted batch %llu (latest %llu)",
               (unsigned long long)addr, (unsigned long long)fence, (unsigned long long)v->submitted);
    fence = v->submitted;
    uint64_t done = 0;
    const VkResult status = vk_timeline_poll(v->dev, v->timeline, &done);
    if (status != VK_SUCCESS) vk_device_lost(v, status);
    else v->gpages_done = std::max(v->gpages_done, done);
    if (p.kind == POOL_COPY && v->defer_pool_retire) {
        readbacks_retire(v, addr, p.size, done);
        const bool mapped = p.buf && pages_any(v, addr, p.size);
        const bool pending_clear = mapped &&
            (!gpages_begin_edit(v) || !pages_map(v, addr, p.size, VK_NULL_HANDLE, p.buf, true));
        Vk::RetiredPool r{p, fence, pending_clear, {}, {}};
        vk_pool_purge_range(v, addr, p.size, &r.views);
        vk_img_purge_range(v, addr, p.size, &r.images);
        if (p.buf || !r.views.empty() || !r.images.empty()) {
            v->retired_pools.push_back(std::move(r));
            auto &stats = v->pool_retire_stats;
            stats.deferred++;
            stats.pending = v->retired_pools.size();
            stats.peak = std::max(stats.peak, stats.pending);
        } else {
            v->mem_free_gen++;   // a removed registration can unblock a retry even if it never acquired backing
        }
    } else {
        const bool pending = submit_profile_enabled && fence > done;
        const uint64_t start = pending ? plat_now_ns() : 0;
        if (fence > done) vk_wait(v, fence, "pool_retire", done);
        else vk_mem_readback_drain(v, done);
        if (pending) {
            v->pool_retire_stats.waits++;
            v->pool_retire_stats.wait_ns += plat_now_ns() - start;
        }
        vk_pool_purge_range(v, addr, p.size, nullptr);
        vk_img_purge_range(v, addr, p.size, nullptr);
        if (p.buf) {
            pages_map(v, addr, p.size, VK_NULL_HANDLE, p.buf);
            if (!spare_keep(v, p)) pool_release(v, p);
        }
        v->mem_free_gen++;
    }
    if (backed && v->pools_backed) v->pools_backed--;
    if (v->watch_thread) {
        plat_mutex_lock(&v->watch_history_lock);
        v->watch_history.erase(it->watch_id);
        v->watch_pool_ranges.erase(it->addr);
        plat_mutex_unlock(&v->watch_history_lock);
    }
    auto next = v->pools.erase(it);
    vk_img_write_back_pools_changed(v, addr, next != v->pools.end() ? next->addr : UINT64_MAX);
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

const PoolBuf *vk_mem_handle_pool(Vk *v, uint64_t addr, uint64_t size, SubmitSample &profile) {
    const PoolBuf *p = pool_locate(v, addr, size);
    profile.value[SM_HANDLE_SEARCHES]++;
    if (p && p->addr == profile.previous_handle_pool) profile.value[SM_HANDLE_LOCAL]++;
    profile.previous_handle_pool = p ? p->addr : UINT64_MAX;
    return p;
}

const PoolBuf *vk_mem_buf(Vk *v, uint64_t addr, uint64_t size) {
    PoolBuf *p = pool_locate(v, addr, size);
    if (!p) return nullptr;
    if (!p->buf && !materialize_pool(v, *p)) return nullptr;
    return p;
}

// ---- the parts: a batch's command buffers (Vk::cmds). Each submit signals seq_tl with the next value; a part's command
// buffer, query pool and staging bytes are free again once its value passed. The batch's last part also signals the
// batch's fence. (vk_execute splits a long batch into parts between passes, vk_mem_split: no wait, the GPU runs the
// parts while the next one is recorded.)

static uint64_t seq_done(Vk *v) {
    uint64_t d = 0;
    if (v->seq_tl) vk_timeline_poll(v->dev, v->seq_tl, &d);
    return d;
}

// The watchdog polls the mapped query results. A driver call made during a stall may return only after the reset.
struct WatchStamp { uint64_t value, ready; };
static constexpr uint32_t WATCH_SPANS = 2048, WATCH_BYTES = 128 * 1024;
static constexpr uint32_t WATCH_STAMPS_BYTES = WATCH_SPANS * 2 * sizeof(WatchStamp);
static constexpr uint64_t WATCH_NS = 250000000;

void vk_watch_write(Vk *v, const PoolBuf &pool, WatchWriteKind kind, uint64_t offset, uint64_t size,
                    uint64_t source, uint32_t pass, uint32_t dispatch, uint32_t program, uint32_t binding,
                    uint64_t batch, uint64_t part, const uint8_t *upload) {
    if (!v->watch_thread || !pool.watch_id || !size) return;
    plat_mutex_lock(&v->watch_history_lock);
    auto &history = v->watch_history[pool.watch_id];
    if (!batch && v->cur_cmd >= 0) batch = v->cmds[(size_t)v->cur_cmd].fence, part = v->seq_submitted + 1;
    const WatchWrite entry{++v->watch_order, batch, part, offset, size, source, pass, dispatch, program, binding, kind, pool.buf};
    constexpr size_t limit = 1024;
    if (history.writes.size() < limit) history.writes.push_back(entry);
    else history.writes[history.next] = entry, history.next = (history.next + 1) % limit;
    if (upload && size >= 20) {
        const uint64_t start = pool.addr + offset;
        auto end = v->watch_index_args.end();
        auto it = std::lower_bound(v->watch_index_args.begin(), end, start);
        for (; it != end && *it - start <= size - 20; ++it) {
            if (history.uploads.size() >= limit && !history.uploads.count(*it)) history.uploads.clear();
            auto &sample = history.uploads[*it];
            sample.order = entry.order;
            memcpy(sample.words, upload + (*it - start), sizeof sample.words);
        }
    }
    plat_mutex_unlock(&v->watch_history_lock);
}

static void watch_writes(Vk *v, WatchSpan::Indirect &copy) {
    plat_mutex_lock(&v->watch_history_lock);
    copy.order = ++v->watch_order;
    auto found = v->watch_history.find(copy.pool_id);
    if (found != v->watch_history.end()) {
        const auto &history = found->second;
        auto sample = history.uploads.find(copy.address);
        if (sample != history.uploads.end()) copy.upload = sample->second;
        const size_t n = history.writes.size();
        uint32_t seen = 0;
        for (size_t i = 0; i < n; ++i) {
            const auto &write = history.writes[(history.next + n - i - 1) % n];
            if (write.offset >= copy.buffer_offset + copy.bytes || copy.buffer_offset >= write.offset + write.size)
                continue;
            const uint32_t bit = 1u << (unsigned)write.kind;
            if (seen & bit) continue;
            copy.writes.push_back(write);
            seen |= bit;
        }
    }
    plat_mutex_unlock(&v->watch_history_lock);
}

static uint64_t watch_pointer_pool(Vk *v, uint64_t address) {
    plat_mutex_lock(&v->watch_history_lock);
    const auto &ranges = v->watch_pool_ranges;
    auto it = ranges.upper_bound(address);
    uint64_t base = 0;
    if (it != ranges.begin()) {
        --it;
        if (address - it->first < it->second) base = it->first;
    }
    plat_mutex_unlock(&v->watch_history_lock);
    return base;
}

static void watch_bad_index(Vk *v, Cmd &c, WatchSpan &span) {
    if (span.checked_indirect || (v->watch_bad_indirect && v->watch_pointer_indirect)) return;
    span.checked_indirect = true;
    for (const auto &work : span.work) {
        if (!work.index_limit) continue;
        uint32_t draws = work.op == CG_REC_DRAW_IDX_IND ? 1 : work.args[2];
        const uint32_t stride = work.args[3] ? work.args[3] : sizeof(VkDrawIndexedIndirectCommand);
        if (work.count) {
            auto count = std::find_if(span.indirect.begin(), span.indirect.end(), [&](const WatchSpan::Indirect &a) {
                return a.address == work.count && a.bytes == 4;
            });
            uint32_t active = 0;
            if (count != span.indirect.end()) memcpy(&active, (const uint8_t *)c.watch_alloc.map + count->offset, 4);
            draws = std::min(draws, active);
        }
        for (const auto &copy : span.indirect) {
            if (copy.address < work.address || copy.bytes != sizeof(VkDrawIndexedIndirectCommand)) continue;
            const uint64_t delta = copy.address - work.address;
            if (delta % stride || delta / stride >= draws) continue;
            const auto *arg = &copy;
            uint32_t gpu[5];
            memcpy(gpu, (const uint8_t *)c.watch_alloc.map + arg->offset, sizeof gpu);
            const uint64_t pointer = (uint64_t)gpu[2] << 32 | gpu[1];
            const uint64_t pointer_pool = !gpu[0] && !v->watch_pointer_indirect ? watch_pointer_pool(v, pointer) : 0;
            const bool bounds = !v->watch_bad_indirect && gpu[0] && gpu[1] && (uint64_t)gpu[0] + gpu[2] > work.index_limit;
            if (!bounds && !pointer_pool) continue;
            v->watch_bad_indirect |= bounds;
            v->watch_pointer_indirect |= pointer_pool != 0;
            vk_log(v, "core: first indirect %s: batch %llu part %llu pass %u draw %zu program %u "
                      "args %#llx index %#llx capacity %llu GPU words %08x %08x %08x %08x %08x",
                   bounds ? "index range violation" : "empty record with guest pointer", (unsigned long long)c.fence,
                   (unsigned long long)c.seq, span.pass, (size_t)(&work - span.work.data()),
                   work.program ? work.program->id : 0, (unsigned long long)arg->address, (unsigned long long)work.index,
                   (unsigned long long)work.index_limit, gpu[0], gpu[1], gpu[2], gpu[3], gpu[4]);
            if (pointer_pool)
                vk_log(v, "core: indirect provenance: unused instance/firstIndex words form %#llx in current pool %#llx",
                       (unsigned long long)pointer, (unsigned long long)pointer_pool);
            vk_log(v, "core: indirect provenance: order %llu pool %llu [%#llx,+%#llx) buffer %#llx offset %#llx "
                      "kind %u table %u guest %s %08x %08x %08x %08x %08x snapshot %s %08x %08x %08x %08x %08x",
                   (unsigned long long)arg->order, (unsigned long long)arg->pool_id, (unsigned long long)arg->pool,
                   (unsigned long long)arg->size, (unsigned long long)(uintptr_t)arg->buffer,
                   (unsigned long long)arg->buffer_offset, arg->kind, arg->table, arg->guest_valid ? "live" : "unavailable",
                   arg->guest[0], arg->guest[1], arg->guest[2], arg->guest[3], arg->guest[4],
                   arg->frozen_valid ? "captured" : "absent", arg->frozen[0], arg->frozen[1], arg->frozen[2], arg->frozen[3], arg->frozen[4]);
            static const char *const names[] = {"initial CPU upload", "dirty-page CPU upload", "explicit CPU upload",
                "inline update", "buffer copy", "fill", "image copy", "shader writable binding (candidate)", "guest readback merge"};
            for (const auto &write : arg->writes)
                vk_log(v, "core: indirect provenance: last %s order %llu batch %llu part %llu pass %u dispatch %u "
                          "program %u binding %u buffer %#llx offset %#llx bytes %#llx source %#llx",
                       names[(unsigned)write.kind], (unsigned long long)write.order, (unsigned long long)write.batch,
                       (unsigned long long)write.part, write.pass, write.dispatch, write.program, write.binding,
                       (unsigned long long)(uintptr_t)write.buffer, (unsigned long long)write.offset,
                       (unsigned long long)write.size, (unsigned long long)write.source);
            if (arg->writes.empty()) vk_log(v, "core: indirect provenance: no recorded overlapping writes");
            if (arg->upload.order) {
                const auto &w = arg->upload.words;
                vk_log(v, "core: indirect provenance: sampled CPU upload order %llu words %08x %08x %08x %08x %08x",
                       (unsigned long long)arg->upload.order, w[0], w[1], w[2], w[3], w[4]);
            }
            if (arg->mirror) {
                uint32_t words[10];
                memcpy(words, arg->mirror, sizeof words);
                vk_log(v, "core: indirect provenance: GPU before mirror %08x %08x %08x %08x %08x "
                          "after mirror %08x %08x %08x %08x %08x",
                       words[0], words[1], words[2], words[3], words[4], words[5], words[6], words[7], words[8], words[9]);
            }
            if (v->watch_bad_indirect && v->watch_pointer_indirect) return;
        }
    }
}

static void watch_report(Vk *v, const Cmd &c, const WatchSpan &span, uint32_t ordinal, const char *status,
                         double ms, bool indirect_ready) {
    char duration[48] = {};
    if (ms >= 0) snprintf(duration, sizeof duration, " %.1f ms", ms);
    vk_log(v, "core: GPU watchdog batch %llu part %llu %s %u ordinal %u %s%s size %ux%u work %zu",
           (unsigned long long)c.fence, (unsigned long long)c.seq, span.pass == UINT32_MAX ? "dispatch" : "pass",
           span.pass == UINT32_MAX ? ordinal : span.pass, ordinal, status, duration, span.width, span.height, span.work.size());
    for (const auto &a : span.targets)
        vk_log(v, "core: GPU attachment slot %d address %#llx format %u level %u layer %u load %u",
               a.slot, (unsigned long long)a.address, a.format, a.level, a.layer, a.load);
    std::vector<const Program *> seen;
    for (const auto &w : span.work) {
        if (w.program && std::find(seen.begin(), seen.end(), w.program) == seen.end()) {
            seen.push_back(w.program);
            vk_log_shader_program(v, w.program);
        }
        vk_log(v, "core: GPU work %s program %u args %u %u %u %u %u %u %u %u indirect %#llx index %#llx",
               cg_rec_op_name(w.op), w.program ? w.program->id : 0, w.args[0], w.args[1], w.args[2], w.args[3],
               w.args[4], w.args[5], w.args[6], w.args[7], (unsigned long long)w.address, (unsigned long long)w.index);
        if (!indirect_ready) continue;
        for (uint64_t address : {w.address, w.count}) {
            if (!address) continue;
            auto copy = std::find_if(span.indirect.begin(), span.indirect.end(), [&](const WatchSpan::Indirect &a) {
                return a.address == address;
            });
            if (copy == span.indirect.end()) continue;
            uint32_t args[5] = {};
            memcpy(args, (const uint8_t *)c.watch_alloc.map + copy->offset, copy->bytes);
            vk_log(v, "core: GPU indirect at %#llx before work: %u %u %u %u %u (%u words)",
                   (unsigned long long)address, args[0], args[1], args[2], args[3], args[4], copy->bytes / 4);
        }
    }
}

static bool watch_poll(Vk *v, Cmd &c, uint64_t now) {
    if (c.watch.empty()) return true;
    const bool old = now - c.watch_submitted >= WATCH_NS;
    const auto *stamps = (const WatchStamp *)c.watch_alloc.map;
    auto ready = [&](uint32_t i) { return __atomic_load_n(&stamps[i].ready, __ATOMIC_ACQUIRE) != 0; };
    const uint64_t mask = UINT64_MAX >> (64 - v->timestamp_bits);
    uint32_t finished = 0;
    for (uint32_t i = 0; i < c.watch.size(); i++) {
        auto &span = c.watch[i];
        const bool end_ready = ready(2 * i + 1), start_ready = ready(2 * i);
        if (start_ready && finished == i) watch_bad_index(v, c, span);
        if (start_ready && end_ready) {
            if (finished == i) finished++;
            if (span.reported || !old) continue;
            const double ns = ((stamps[2 * i + 1].value - stamps[2 * i].value) & mask) * (double)v->props.limits.timestampPeriod;
            if (ns >= WATCH_NS) watch_report(v, c, span, i, "GPU duration", ns / 1e6, true), span.reported = true;
        } else if (start_ready && !span.reported && old) {
            if (!span.seen_start) span.seen_start = now;
            // Subsequent start markers can run ahead. Attribute an open interval only after earlier work finishes.
            if (finished == i && now - span.seen_start >= WATCH_NS)
                watch_report(v, c, span, i, "still pending after", (now - span.seen_start) / 1e6, true), span.reported = true;
        }
    }
    if (finished < c.watch.size() && !ready(2 * finished) && !c.watch_pending_logged &&
        now - c.watch_submitted >= 2 * WATCH_NS) {
        c.watch_pending_logged = true;
        vk_log(v, "core: GPU watchdog batch %llu part %llu reached %u of %zu work ends, next start unavailable",
               (unsigned long long)c.fence, (unsigned long long)c.seq, finished, c.watch.size());
    }
    return finished == c.watch.size();
}

// Compare a completed split part with a slow occurrence even when it falls below the watchdog threshold.
static void watch_indirect_part(Vk *v, const Cmd &c, uint64_t ns) {
    const PartTrace &part = v->recent[c.seq % 64];
    if (part.seq != c.seq || (c.last && v->gpu_acc_fence != c.fence)) return;
    uint32_t first = UINT32_MAX, last = 0, empty = 0, max_instances = 0, max_pass = 0;
    for (const WatchSpan &span : c.watch) {
        if (span.pass == UINT32_MAX) continue;
        for (const WatchWork &work : span.work) {
            if (work.op != CG_REC_DRAW_IDX_IND && work.op != CG_REC_DRAW_INDIRECT) continue;
            first = std::min(first, span.pass), last = std::max(last, span.pass);
            for (const auto &copy : span.indirect) {
                if (copy.address != work.address || copy.bytes < 8) continue;
                uint32_t args[2];
                memcpy(args, (const uint8_t *)c.watch_alloc.map + copy.offset, sizeof args);
                if (args[0] || !args[1]) break;
                empty++;
                if (max_instances < args[1]) max_instances = args[1], max_pass = span.pass;
                break;
            }
        }
    }
    if (first == UINT32_MAX) return;
    vk_log(v, "core: GPU indirect part batch %llu part %llu %.3f ms passes %u compute %u readbacks %u "
           "indirect passes %u..%u empty records %u max empty instances %u at pass %u",
           (unsigned long long)c.fence, (unsigned long long)c.seq, ns / 1e6, part.passes, part.compute,
           part.readbacks, first, last, empty, max_instances, max_pass);
}

static void watch_main(void *arg) {
    Vk *v = (Vk *)arg;
    while (!v->watch_stop.load(std::memory_order_acquire) && !v->device_lost.load(std::memory_order_acquire)) {
        plat_sleep_ms(25);
        plat_mutex_lock(&v->watch_lock);
        const uint64_t now = plat_now_ns();
        for (Cmd *c : v->watch_pending)
            if (!watch_poll(v, *c, now)) break;
        plat_mutex_unlock(&v->watch_lock);
    }
}

void vk_watch_start(Vk *v) {
    if (!v->trace_loss) return;
    if (!v->copy_watch_queries) {
        vk_log(v, "core: GPU watchdog unavailable (requires timestamp query copies)");
        return;
    }
    plat_mutex_init(&v->watch_lock);
    plat_mutex_init(&v->watch_history_lock);
    v->cmds.reserve(Vk::CMD_MAX);
    v->watch_pending.reserve(Vk::CMD_MAX);
    v->watch_thread = plat_thread_new(watch_main, v, "cg-gpu-watch");
    vk_log(v, "core: GPU watchdog %s", v->watch_thread ? "enabled (250 ms)" : "thread creation failed");
}

void vk_watch_stop(Vk *v) {
    if (!v->watch_thread) return;
    v->watch_stop.store(true, std::memory_order_release);
    plat_thread_join(v->watch_thread);
    v->watch_thread = nullptr;
}

void vk_watch_idle(Vk *v) {
    if (!v->watch_thread) return;
    plat_mutex_lock(&v->watch_lock);
    const uint64_t now = plat_now_ns();
    for (Cmd *c : v->watch_pending) {
        watch_poll(v, *c, now);
        c->watch_submitted = 0;
    }
    v->watch_pending.clear();
    plat_mutex_unlock(&v->watch_lock);
}

void vk_watch_submit(Vk *v, Cmd &c) {
    if (c.watch.empty()) return;
    plat_mutex_lock(&v->watch_lock);
    c.watch_submitted = plat_now_ns();
    v->watch_pending.push_back(&c);
    plat_mutex_unlock(&v->watch_lock);
}

static void watch_retire(Vk *v, Cmd &c) {
    if (!v->watch_thread) return;
    plat_mutex_lock(&v->watch_lock);
    if (c.watch_submitted) {
        watch_poll(v, c, plat_now_ns());
        const auto at = std::find(v->watch_pending.begin(), v->watch_pending.end(), &c);
        if (at != v->watch_pending.end()) v->watch_pending.erase(at);
        c.watch_submitted = 0;
    }
    plat_mutex_unlock(&v->watch_lock);
}

void vk_watch_checkpoint(Vk *v, uint64_t seq, uint32_t pass) {
    if (!v->watch_thread) return;
    plat_mutex_lock(&v->watch_lock);
    for (Cmd *c : v->watch_pending) {
        if (c->seq != seq) continue;
        for (uint32_t i = 0; i < c->watch.size(); i++) {
            auto &span = c->watch[i];
            if (span.pass != pass || span.reported) continue;
            watch_report(v, *c, span, i, "at device-loss checkpoint", -1, span.seen_start != 0);
            span.reported = true;
        }
    }
    plat_mutex_unlock(&v->watch_lock);
}

WatchSpan *vk_watch_begin(Vk *v, uint32_t pass, const Pass *p) {
    if (!v->watch_thread || v->cur_cmd < 0) return nullptr;
    Cmd &c = v->cmds[(size_t)v->cur_cmd];
    if (!c.watch_queries || !c.watch_args || c.watch.size() == WATCH_SPANS) return nullptr;
    auto &span = c.watch.emplace_back();
    span.pass = pass;
    if (p) {
        span.width = p->w, span.height = p->h;
        for (uint32_t i = 0; i < p->ncolor; ++i) {
            const Attach &a = p->color[i];
            if (p->has_color[i]) span.targets.push_back({(int)i, a.img.addr, a.view.format ? a.view.format : a.img.format,
                                                        a.view.base_level, a.view.base_layer, p->load[i]});
        }
        const Attach &a = p->depth;
        if (p->has_depth) span.targets.push_back({-1, a.img.addr, a.view.format ? a.view.format : a.img.format,
                                                  a.view.base_level, a.view.base_layer, p->load_depth});
    }
    c.watch_open = true;
    return &span;
}

void vk_watch_mirror(Vk *v, bool after) {
    // This storage lives through the batch, even if mirror upload or graphics encoding splits the commands.
    constexpr uint32_t max_records = 1024, record_bytes = sizeof(VkDrawIndexedIndirectCommand);
    auto &inputs = v->watch_mirror_inputs;
    if (!after) inputs.clear();
    if (v->mem_mode != CG_MEM_MIRROR || v->watch_index_args.empty()) return;
    Frame &frame = v->frames[v->cur_frame];
    if (!frame.watch_mirror)
        frame.watch_mirror = vk_buffer(v, 2 * max_records * record_bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                      &frame.watch_mirror_alloc);
    if (!frame.watch_mirror) return;
    if (!after) {
        for (const uint64_t address : v->watch_index_args) {
            const PoolBuf *pool = vk_mem_find(v, address, record_bytes);
            if (!pool || !pool->buf || !pool->cpu_visible || pool->kind != POOL_COPY || (address - pool->addr) % 4)
                continue;
            const uint32_t offset = (uint32_t)inputs.size() * (2 * record_bytes);
            inputs.emplace(address, std::make_pair(pool->buf, offset));
            if (inputs.size() == max_records) break;
        }
        if (!inputs.empty()) vk_barrier_all(v->cur_cb);
    }
    for (auto it = inputs.begin(); it != inputs.end();) {
        const PoolBuf *pool = vk_mem_find(v, it->first, record_bytes);
        const auto [buffer, offset] = it->second;
        if (!pool || pool->buf != buffer) {
            it = inputs.erase(it);
            continue;
        }
        const VkBufferCopy region{it->first - pool->addr, offset + (after ? record_bytes : 0), record_bytes};
        vkCmdCopyBuffer(v->cur_cb, buffer, frame.watch_mirror, 1, &region);
        ++it;
    }
    if (after && !inputs.empty()) vk_barrier_all(v->cur_cb);
}

void vk_watch_indirect(Vk *v, uint64_t address, VkBuffer buf, VkDeviceSize offset, uint32_t bytes) {
    Cmd &c = v->cmds[(size_t)v->cur_cmd];
    if (!c.watch_open || !c.watch_args || (offset & 3) || c.watch_bytes + bytes > WATCH_BYTES) return;
    auto &copies = c.watch.back().indirect;
    if (std::any_of(copies.begin(), copies.end(), [=](const WatchSpan::Indirect &a) { return a.address == address; })) return;
    VkBufferCopy copy{offset, c.watch_bytes, bytes};
    if (copies.empty()) {
        VkMemoryBarrier2 mb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, nullptr, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                               VK_ACCESS_2_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT};
        VkDependencyInfo di = {VK_STRUCTURE_TYPE_DEPENDENCY_INFO, nullptr, 0, 1, &mb};
        vkCmdPipelineBarrier2(c.cb, &di);
    }
    vkCmdCopyBuffer(c.cb, buf, c.watch_args, 1, &copy);
    WatchSpan::Indirect &arg = copies.emplace_back();
    arg.address = address, arg.bytes = bytes, arg.offset = c.watch_bytes, arg.buffer = buf, arg.buffer_offset = offset;
    if (const PoolBuf *pool = vk_mem_find(v, address, bytes); pool && pool->buf == buf) {
        arg.pool = pool->addr, arg.size = pool->size, arg.pool_id = pool->watch_id, arg.kind = pool->kind, arg.table = v->pool_cur;
        if (pool->cpu_visible) {
            memcpy(arg.guest, (const void *)(uintptr_t)address, bytes);
            arg.guest_valid = true;
            if (const uint8_t *frozen = v->encode_bytes ? v->encode_bytes->find(address, bytes) : nullptr)
                memcpy(arg.frozen, frozen, bytes), arg.frozen_valid = true;
        }
        auto mirror = v->watch_mirror_inputs.find(address);
        if (mirror != v->watch_mirror_inputs.end() && mirror->second.first == buf)
            arg.mirror = (const uint32_t *)((const uint8_t *)v->frames[v->cur_frame].watch_mirror_alloc.map + mirror->second.second);
        watch_writes(v, arg);
    }
    c.watch_bytes += bytes;
}

static void watch_mark(Vk *v, Cmd &c, bool end) {
    if (!c.watch_open) return;
    const uint32_t query = (uint32_t)(c.watch.size() - 1) * 2 + end;
    vkCmdWriteTimestamp2(c.cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, c.watch_queries, query);
    v->copy_watch_queries(c.cb, c.watch_queries, query, 1, c.watch_args, query * sizeof(WatchStamp),
                          sizeof(WatchStamp), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT |
                                              VK_QUERY_RESULT_WAIT_BIT);
    VkMemoryBarrier2 mb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, nullptr, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                           VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT};
    VkDependencyInfo di = {VK_STRUCTURE_TYPE_DEPENDENCY_INFO, nullptr, 0, 1, &mb};
    vkCmdPipelineBarrier2(c.cb, &di);
    if (end) c.watch_open = false;
}

void vk_watch_mark(Vk *v) {
    if (v->watch_thread && v->cur_cmd >= 0) watch_mark(v, v->cmds[(size_t)v->cur_cmd], false);
}

void vk_watch_end(Vk *v) {
    if (v->watch_thread && v->cur_cmd >= 0) watch_mark(v, v->cmds[(size_t)v->cur_cmd], true);
}

void vk_watch_work(Vk *v, const WatchWork &work) {
    Cmd &c = v->cmds[(size_t)v->cur_cmd];
    if (c.watch_open) c.watch.back().work.push_back(work);
}

// ---- The pass profiler (Vk::prof, diagnosis): a part's pairs of timestamps, read with its two (cmd_harvest), are
// added to their labels' totals; every prof seconds the costliest are logged per frame and the totals start again
static const uint32_t PROF_PAIRS = 2048;
static void prof_harvest(Vk *v, Cmd &c) {
    const uint32_t n = (uint32_t)c.pq_label.size();
    if (!c.pq || !n) return;
    std::vector<uint64_t> ts((size_t)n * 2);
    if (vkGetQueryPoolResults(v->dev, c.pq, 0, n * 2, ts.size() * 8, ts.data(), 8, VK_QUERY_RESULT_64_BIT)) return;
    for (uint32_t i = 0; i < n; i++) {
        Vk::ProfAcc &a = v->prof_acc[c.pq_label[i]];
        const uint64_t ns = ts[2 * i + 1] > ts[2 * i] ? (uint64_t)((double)(ts[2 * i + 1] - ts[2 * i]) * v->props.limits.timestampPeriod) : 0;
        if (v->trace_loss && ns >= 250000000 && v->props.vendorID == 0x10de) {
            unsigned count = ++v->slow_passes;
            if (count <= 16 || !(count & (count - 1)))
                vk_log(v, "core: slow GPU pass batch %llu part %llu label %u %.1f ms %s (count %u)",
                       (unsigned long long)c.fence, (unsigned long long)c.seq, c.pq_label[i], ns / 1e6, a.desc.c_str(), count);
        }
        if (ns > 100000000ull) { a.bad++; continue; }   // (a start the device did not time: KosmicKrisp's outside encoders)
        a.ns += ns, a.n++;
    }
    c.pq_label.clear();
    const uint64_t now = plat_now_ns();
    if (!v->prof_t0) v->prof_t0 = now, v->prof_frames = 0;
    if (now - v->prof_t0 < (uint64_t)v->prof * 1000000000ull || !v->prof_frames) return;
    std::vector<std::pair<uint32_t, const Vk::ProfAcc *>> all;
    uint64_t total = 0;
    for (const auto &kv : v->prof_acc) all.push_back({kv.first, &kv.second}), total += kv.second.ns;
    std::sort(all.begin(), all.end(), [](const auto &x, const auto &y) { return x.second->ns > y.second->ns; });
    const double fr = (double)v->prof_frames;
    vk_log(v, "core: pass profile: %.0f frames, %.2f ms GPU per frame (the parts'), %.2f ms in its %zu passes", fr,
           v->prof_gpu / 1e6 / fr, total / 1e6 / fr, all.size());
    v->prof_gpu = 0;
    for (size_t i = 0; i < all.size() && i < 25; i++)
        vk_log(v, "core: pass profile: #%u %.3f ms (x%.2f, %llu untimed) %s", all[i].first, all[i].second->ns / 1e6 / fr,
               all[i].second->n / fr, (unsigned long long)all[i].second->bad, all[i].second->desc.c_str());
    v->prof_acc.clear();
    v->prof_t0 = now, v->prof_frames = 0;
}

uint32_t vk_prof_label(Vk *v) {
    const uint64_t pr = __atomic_load_n(&v->prof_presents, __ATOMIC_RELAXED);
    if (pr != v->prof_seen) v->prof_seen = pr, v->prof_ord = 0, v->prof_frames++;
    return v->prof_ord++;
}

void vk_prof_desc(Vk *v, uint32_t label, const char *desc) { v->prof_acc[label].desc = desc; }

static void prof_write(Vk *v, Cmd &c, int end, VkPipelineStageFlags2 stage = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT) {
    if (!c.pq) return;
    if (!end) {
        if (c.pq_half || c.pq_label.size() >= PROF_PAIRS) return;
        vkCmdWriteTimestamp2(c.cb, stage, c.pq, (uint32_t)c.pq_label.size() * 2);
        c.pq_label.push_back((uint32_t)v->prof_open);
        c.pq_half = 1;
    } else if (c.pq_half) {
        vkCmdWriteTimestamp2(c.cb, stage, c.pq, (uint32_t)c.pq_label.size() * 2 - 1);
        c.pq_half = 0;
    }
}

// Inside a pass (just after its start, just before its end): a device that times at its encoders' stages
// (KosmicKrisp: Metal 4's timestamps after a render stage) times the pass's own encoder, which timestamps outside
// passes (in its compute encoders around them) do not
void vk_prof_begin(Vk *v, uint32_t label) {
    if (!v->prof || v->cur_cmd < 0) return;
    if (v->prof_open >= 0) prof_write(v, v->cmds[(size_t)v->cur_cmd], 1);
    v->prof_open = label;
    prof_write(v, v->cmds[(size_t)v->cur_cmd], 0, VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT);
}

void vk_prof_end(Vk *v) {
    if (!v->prof || v->cur_cmd < 0 || v->prof_open < 0) return;
    prof_write(v, v->cmds[(size_t)v->cur_cmd], 1, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT);
    v->prof_open = -1;
}

// The GPU time of the parts done (in submit order): counted with the batch being recorded, and a batch's whole time
// (its parts') for the throttle once its last part is read
static void cmd_harvest(Vk *v, uint64_t sdone) {
    for (;;) {
        Cmd *c = nullptr;
        for (Cmd &k : v->cmds)
            if (k.timed && k.seq && k.seq <= sdone && (!c || k.seq < c->seq)) c = &k;
        if (!c) return;
        c->timed = 0;
        watch_retire(v, *c);
        if (vk_submit_part_failed(v, c->fence, c->seq)) continue;
        uint64_t ts[2], ns = 0;
        if (!vkGetQueryPoolResults(v->dev, c->qp, 0, 2, sizeof ts, ts, 8, VK_QUERY_RESULT_64_BIT) && ts[1] >= ts[0]) {
            const double period = v->props.limits.timestampPeriod;
            ns = (uint64_t)((ts[1] - ts[0]) * period);
            if (submit_profile_enabled) {
                if (v->prof_part_seq + 1 == c->seq && v->gpu_acc_fence == c->fence) {
                    if (ts[0] > v->prof_part_end) submit_count(SM_GPU_GAP_NS, (uint64_t)((ts[0] - v->prof_part_end) * period));
                    submit_count(SM_GPU_GAPS);
                }
                v->prof_part_seq = c->seq;
                v->prof_part_end = ts[1];
            }
        }
        if (v->trace_loss && ns >= 250000000) {
            const auto &p = v->recent[c->seq % 64];
            unsigned count = ++v->slow_parts;
            if (p.seq == c->seq && (count <= 16 || !(count & (count - 1))))
                vk_log(v, "core: slow GPU part batch %llu part %llu %.1f ms mirror %u/%u readbacks %u textures %u "
                       "compute %u passes %u flush %d refused %u descriptor flush %u (count %u)",
                       (unsigned long long)c->fence, (unsigned long long)c->seq, ns / 1e6, p.copies, p.regions,
                       p.readbacks, p.textures, p.compute, p.passes, p.flushed, p.staging_refused, p.descriptor_flushes, count);
        }
        if (!c->watch.empty()) watch_indirect_part(v, *c, ns);
        if (v->batch) v->batch->gpu_ns += ns;
        v->prof_gpu += ns;
        if (c->fence != v->gpu_acc_fence) v->gpu_acc = 0, v->gpu_acc_fence = c->fence;
        v->gpu_acc += ns;
        if (c->last) v->last_batch_ns = v->gpu_acc, v->gpu_acc = 0;
        prof_harvest(v, *c);
    }
}

static void cmd_start(Vk *v, Cmd &c) {
    watch_retire(v, c);
    c.watch.clear();
    c.watch_open = c.watch_pending_logged = false;
    c.watch_bytes = WATCH_STAMPS_BYTES;
    if (c.watch_args) memset(c.watch_alloc.map, 0, WATCH_STAMPS_BYTES);
    c.initial_layouts.clear();
    vkResetCommandPool(v->dev, c.pool, 0);
    VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    vkBeginCommandBuffer(c.cb, &bi);
    if (c.watch_queries && c.watch_args) vkCmdResetQueryPool(c.cb, c.watch_queries, 0, WATCH_SPANS * 2);
    if (c.qp) {
        vkCmdResetQueryPool(c.cb, c.qp, 0, 2);
        vkCmdWriteTimestamp2(c.cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, c.qp, 0);
    }
    if (c.pq) {
        vkCmdResetQueryPool(c.cb, c.pq, 0, PROF_PAIRS * 2);
        c.pq_label.clear(), c.pq_half = 0;
        if (v->prof_open >= 0) prof_write(v, c, 0);   // (the interval a part's submit cut goes on here)
    }
    if (v->trace_loss) v->recording = {};
    c.seq = 0, c.fence = v->batch ? v->batch->fence : 0, c.timed = 0, c.last = 0;
    c.staging_start = c.staging_end = 0;
}

void vk_cmd_begin(Vk *v) {
    SubmitPhase phase(SM_SUBMIT);
    WaitTiming poll("command_part_poll");
    uint64_t sd = seq_done(v);
    poll.stop();
    {
        WaitTiming harvest("command_query_harvest");
        cmd_harvest(v, sd);
    }
    if ((v->wait_stats || submit_profile_enabled) && v->cmd_peak < Vk::CMD_MAX) {
        uint64_t live = 0;
        for (const Cmd &k : v->cmds) live += k.seq > sd;
        if (live > v->cmd_peak) {
            v->cmd_peak = live;
            vk_log(v, "core: parts: %llu command buffers pending at reuse (the most so far)", (unsigned long long)live);
        }
    }
    int pick = -1;
    for (size_t i = 0; i < v->cmds.size() && pick < 0; i++)
        if (v->cmds[i].seq && v->cmds[i].seq <= sd) pick = (int)i;
    if (pick < 0 && v->cmds.size() < (size_t)Vk::CMD_MAX) {
        Cmd c;
        VkCommandPoolCreateInfo pci = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, VK_COMMAND_POOL_CREATE_TRANSIENT_BIT, v->qfam};
        vkCreateCommandPool(v->dev, &pci, nullptr, &c.pool);
        VkCommandBufferAllocateInfo ai = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, c.pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
        vkAllocateCommandBuffers(v->dev, &ai, &c.cb);
        if (v->has_timestamps) {   // the parts' GPU time (CgCoreFrameStats.gpu_ns)
            VkQueryPoolCreateInfo qi = {VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, nullptr, 0, VK_QUERY_TYPE_TIMESTAMP, 2, 0};
            vkCreateQueryPool(v->dev, &qi, nullptr, &c.qp);
            if (v->prof) {
                VkQueryPoolCreateInfo pi = {VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, nullptr, 0, VK_QUERY_TYPE_TIMESTAMP, PROF_PAIRS * 2, 0};
                vkCreateQueryPool(v->dev, &pi, nullptr, &c.pq);
            }
        }
        if (v->watch_thread) {
            VkQueryPoolCreateInfo qi = {VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, nullptr, 0, VK_QUERY_TYPE_TIMESTAMP,
                                        WATCH_SPANS * 2, 0};
            if (vkCreateQueryPool(v->dev, &qi, nullptr, &c.watch_queries) == VK_SUCCESS)
                c.watch_args = vk_buffer(v, WATCH_BYTES, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                         &c.watch_alloc);
            if (!c.watch_args) vk_log(v, "core: GPU watchdog could not allocate timestamp readback");
        }
        v->cmds.push_back(std::move(c));
        pick = (int)v->cmds.size() - 1;
    }
    if (pick < 0) {   // all in use: the oldest part's
        for (size_t i = 0; i < v->cmds.size(); i++)
            if (pick < 0 || v->cmds[i].seq < v->cmds[(size_t)pick].seq) pick = (int)i;
        v->cmd_waits++;
        if (v->cmd_waits <= 4 || (v->cmd_waits & (v->cmd_waits - 1)) == 0)
            vk_log(v, "core: all %d command buffers in flight: waiting for the oldest (%llu waits so far)", Vk::CMD_MAX,
                   (unsigned long long)v->cmd_waits);
        v->wait_why = Vk::WAIT_CMD;
        const Cmd &oldest = v->cmds[(size_t)pick];
        vk_wait_seq(v, oldest.seq, "command_slot", oldest.fence, sd);
        v->wait_why = Vk::WAIT_OTHER;
        WaitTiming harvest("command_query_harvest");
        cmd_harvest(v, v->cmds[(size_t)pick].seq);
    }
    Cmd &c = v->cmds[(size_t)pick];
    {
        WaitTiming timing("command_reset_begin");
        cmd_start(v, c);
    }
    v->cur_cmd = pick, v->cur_cb = c.cb;
    vk_checkpoint(v, CP_PART);
}

VkResult vk_cmd_submit(Vk *v, uint64_t fence, bool inline_part) {
    SubmitPhase phase(SM_SUBMIT);
    SubmitSample *profile = phase.sample;
    if (profile) {
        uint64_t *counts = profile->value;
        counts[SM_PARTS]++;
        counts[SM_PART_WORK] += profile->part_work;
        counts[SM_PART_WORK_PEAK] = std::max(counts[SM_PART_WORK_PEAK], (uint64_t)profile->part_work);
        counts[SM_PART_ENCODE_PEAK] = std::max(counts[SM_PART_ENCODE_PEAK], counts[SM_ENCODE] - profile->part_encode_start);
        profile->part_work = 0;
        profile->part_encode_start = counts[SM_ENCODE];
    }
    Cmd &c = v->cmds[(size_t)v->cur_cmd];
    vk_watch_end(v);
    vk_checkpoint(v, CP_END);
    prof_write(v, c, 1);
    if (c.qp) vkCmdWriteTimestamp2(c.cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, c.qp, 1), c.timed = 1;
    c.seq = ++v->seq_submitted, c.last = fence != 0;
    c.fence = v->batch ? v->batch->fence : fence;
    c.staging_start = v->batch_start, c.staging_end = v->staging_head;
    v->batch_start = v->staging_head;
    if (v->trace_loss) {
        plat_mutex_lock(&v->qlock);
        PartTrace &p = v->recording;
        p.seq = c.seq, p.batch = c.fence, p.start = c.staging_start, p.end = c.staging_end, p.pool = v->pool_cur;
        v->recent[c.seq % 64] = p;
        plat_mutex_unlock(&v->qlock);
    }
    VkResult r = vk_submit_part(v, c, fence, inline_part || (v->batch && v->batch->trace));
    v->cur_cmd = -1, v->cur_cb = VK_NULL_HANDLE;
    return r;
}

// Submits what the batch has recorded so far and waits for it, so that its staging bytes are free again; recording
// goes on in the same command buffer (its callers may hold it). Outside passes only: the staging ring's way out when
// this batch alone fills it.
int vk_mem_flush_midbatch(Vk *v) {
    SubmitPhase phase(SM_SUBMIT);
    if (!v->cur_cb || v->cur_in_pass || v->cur_cmd < 0) return 0;
    int k = v->cur_cmd;
    if (vk_submit_terminal(v)) return 0;
    if (v->trace_loss) v->recording.flushed = true;
    if (phase.sample) {
        phase.sample->value[SM_STAGING_CUTS]++;
        for (uint32_t &work : phase.sample->cut_work) work = 0;
    }
    vk_cmd_submit(v, 0, true);
    plat_mutex_lock(&v->qlock);
    {
        WaitTiming timing("staging_flush_idle", v->batch ? v->batch->fence : 0, v->submitted, 0, v->seq_submitted);
        vkQueueWaitIdle(v->q);
    }
    plat_mutex_unlock(&v->qlock);
    cmd_harvest(v, v->seq_submitted);
    vk_mem_readback_drain(v, UINT64_MAX);   // every GPU copy recorded so far completed; flush staging before reuse
    Cmd &c = v->cmds[(size_t)k];
    cmd_start(v, c);
    v->cur_cmd = k, v->cur_cb = c.cb;
    vk_checkpoint(v, CP_PART);
    for (Cmd &o : v->cmds) o.staging_start = o.staging_end = 0;   // (the queue is idle)
    for (Frame &f : v->frames) {
        for (auto &rb : f.retired) vkDestroyBuffer(v->dev, rb.buf, nullptr), vk_free(v, &rb.a);
        f.retired.clear();
        for (VkDescriptorPool dp : f.desc_pools) vkResetDescriptorPool(v->dev, dp, 0);
        f.desc_pool_cur = 0;
    }
    v->flush_gen++;
    return 1;
}

// Submits the part recorded so far without waiting for it and goes on in a command buffer of its own; what the part
// holds (its command buffer, staging bytes, readbacks) is retired by its seq_tl value. Outside passes only.
int vk_mem_split(Vk *v) {
    if (!v->cur_cb || v->cur_in_pass || v->cur_cmd < 0) return 0;
    vk_cmd_submit(v, 0);
    vk_cmd_begin(v);
    v->flush_gen++;
    return 1;
}

static void rb_drain(Vk *v, uint64_t done, uint64_t sdone, bool try_only = false);

uint8_t *vk_staging(Vk *v, uint64_t n, uint64_t *off, SubmitMetric caller) {
    if (!v->staging_size || n > v->staging_size) return nullptr;
    n = (n + 15) & ~15ull;
    if (n > v->staging_size) return nullptr;
    if (v->staging_fast && n <= v->staging_limit - v->staging_head) {
        *off = v->staging_head - v->staging_base;
        v->staging_head += n;
        submit_count(caller);
        submit_count(SM_STAGE_FAST);
        return (uint8_t *)v->staging_a.map + *off;
    }
    for (;;) {
        if (vk_submit_terminal(v)) return nullptr;
        uint64_t head = v->staging_head;
        uint64_t base = head - head % v->staging_size;
        if (head - base + n > v->staging_size) {
            base += v->staging_size;
            head = base;
        }
        uint64_t sdone = seq_done(v), live = v->batch_start, wait_seq = 0, wait_batch = 0;
        // A completed part's readbacks must consume their bytes before we reclaim them.
        if (!v->staging_fast || __atomic_load_n(&v->has_readbacks, __ATOMIC_ACQUIRE)) {
            uint64_t done = 0;
            vk_timeline_poll(v->dev, v->timeline, &done);
            rb_drain(v, done, sdone);
        }
        for (const Cmd &c : v->cmds)
            if (c.seq > sdone && c.staging_end > c.staging_start && c.staging_start < live)
                live = c.staging_start, wait_seq = c.seq, wait_batch = c.fence;
        // An empty ring can discard the unused end of its previous lap, even for a full-ring request.
        if (!wait_seq && v->batch_start == v->staging_head) v->batch_start = live = head;
        if (head + n - live <= v->staging_size) {
            v->staging_base = base;
            v->staging_limit = std::min(base, live) + v->staging_size;
            v->staging_head = head + n;
            *off = head - base;
            submit_count(caller);
            return (uint8_t *)v->staging_a.map + *off;
        }
        if (wait_seq) {   // an older part still reads the bytes: wait for it
            v->wait_why = Vk::WAIT_STAGING;
            vk_wait_seq(v, wait_seq, "staging_slot", wait_batch, sdone);
            v->wait_why = Vk::WAIT_OTHER;
        }
        else if (!vk_mem_flush_midbatch(v)) {   // this batch alone fills the ring
            if (v->trace_loss) v->recording.staging_refused++;
            return nullptr;
        }
    }
}

// Sorted dirty runs within one pool. Issue pending reads before an allocation can submit or reuse the ring.
struct MirrorCopies {
    VkBufferCopy regions[64];
    uint32_t count = 0;
    bool started = false;
    void flush(Vk *v, VkCommandBuffer cb, VkBuffer dst) {
        if (!count) return;
        if (!started) {
            // A previous batch can end with pending buffer transfers. The ordinary batch-start barrier follows the upload.
            VkMemoryBarrier2 mb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, nullptr, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                VK_ACCESS_2_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT};
            VkDependencyInfo dep = {VK_STRUCTURE_TYPE_DEPENDENCY_INFO, nullptr, 0, 1, &mb};
            vkCmdPipelineBarrier2(cb, &dep);
        }
        started = true;
        if (v->trace_loss) {
            v->recording.copies++, v->recording.regions += count;
            for (uint32_t i = 0; i < count; i++) v->recording.copy_bytes += regions[i].size;
        }
        {
            UploadTiming timing(UD_RECORD);
            vkCmdCopyBuffer(cb, v->staging, dst, count, regions);
        }
        submit_count(SM_COPY_CALLS);
        submit_count(SM_COPY_REGIONS, count);
        count = 0;
    }
};

// mark: the images over these bytes are uploaded again. Not for a pool's first upload (its images are new anyway),
// and not over an image the GPU drew or copied into unless the host said it wrote those bytes (cg_core_written):
// the page tracking also reports pages whose other bytes the CPU wrote.
// A pool backed by the guest pages (IMPORT) has nothing to copy: only the marks.
static void copy_run(Vk *v, VkCommandBuffer cb, PoolBuf &p, uint64_t off, uint64_t n, int mark, MirrorCopies &copies) {
    if (p.kind != POOL_COPY) {
        if (mark) vk_img_mark_written(v, p.addr + off, n, mark == 2);
        return;
    }
    submit_count(SM_UPLOAD_RUNS);
    while (n) {
        uint64_t part = n > (64ull << 20) ? 64ull << 20 : n, so;
        if (((part + 15) & ~15ull) > v->staging_limit - v->staging_head || copies.count == 64)
            copies.flush(v, cb, p.buf);
        uint8_t *s;
        {
            UploadTiming timing(UD_STAGE);
            s = vk_staging(v, part, &so, SM_STAGE_MIRROR);
        }
        if (!s) return;
        {
            UploadTiming timing(UD_COPY);
            memcpy(s, (const void *)(uintptr_t)(p.addr + off), part);
        }
        if (v->watch_thread)
            vk_watch_write(v, p, mark == 2 ? WatchWriteKind::Explicit : mark == 1 ? WatchWriteKind::Dirty : WatchWriteKind::Initial,
                           off, part, 0, UINT32_MAX, 0, 0, 0, 0, 0, s);
        VkBufferCopy *last = copies.count ? &copies.regions[copies.count - 1] : nullptr;
        if (last && last->srcOffset + last->size == so && last->dstOffset + last->size == off)
            last->size += part;
        else
            copies.regions[copies.count++] = {so, off, part};
        if (!v->mirror_batch) copies.flush(v, cb, p.buf);
        submit_count(SM_COPY_BYTES, part);
        if (v->batch) {
            v->batch->upload_bytes += part;
            v->batch->upload_pages += (part + 4095) / 4096;
        }
        if (mark) vk_img_mark_written(v, p.addr + off, part, mark == 2);
        off += part, n -= part;
    }
}

// ---- the readbacks (MIRROR): a GPU write into a CPU-visible pool's copy (an update, a buffer copy, a fill) reaches
// the guest pages once its batch's fence has passed, at the first fence observation at or past it: vk_wait, the core's
// fence wait and poll (cg_core_fence_wait, cg_core_fence_done, on whatever thread asks), a staging ring allocation,
// a batch's start, an upload over its pages (drain_overlapping), a pool's removal. Newer CPU writes win: the guest's
// bytes were taken when the batch was recorded (Readback::snap), and a byte that differs from them now was stored by
// the CPU since, after the GPU's write in the guest's order (the game wrote without waiting for the batch), and keeps
// the CPU's value; the others get the GPU's. Each guest word is merged with a compare-and-swap, so a CPU store racing
// the merge is never lost either. (A CPU store of the very value the batch was recorded with is not seen as one.)

static uint8_t rb_byte(const Vk::Readback &rb, uint64_t k) {
    return rb.is_fill ? (uint8_t)(rb.fill >> (8 * (k & 3))) : ((const uint8_t *)rb.map)[k];
}

// Expand a per-byte difference to a mask without carrying between bytes.
static uint64_t rb_keep(uint64_t current, uint64_t baseline) {
    constexpr uint64_t low = 0x7f7f7f7f7f7f7f7full, high = ~low;
    const uint64_t diff = current ^ baseline;
    return (((diff | ((diff & low) + low)) & high) >> 7) * 0xff;
}

static uint64_t rb_word(const Vk::Readback &rb, uint64_t offset) {
    uint64_t word;
    if (!rb.is_fill) memcpy(&word, static_cast<const uint8_t *>(rb.map) + offset, sizeof word);
    else {
        const uint32_t shift = (offset & 3) * 8;
        const uint32_t fill = shift ? (rb.fill >> shift) | (rb.fill << (32 - shift)) : rb.fill;
        word = ((uint64_t)fill << 32) | fill;
    }
    return word;
}

static void rb_rebase(const Vk::Readback &rb, uint64_t dst, uint64_t size, uint8_t *snap, bool wide) {
    const uint64_t a = std::max(dst, rb.dst), e = std::min(dst + size, rb.dst + rb.size);
    uint64_t b = a;
    for (; wide && b < e && e - b >= sizeof(uint64_t); b += sizeof(uint64_t)) {
        uint64_t current, baseline;
        memcpy(&current, snap + (b - dst), sizeof current);
        memcpy(&baseline, rb.snap.data() + (b - rb.dst), sizeof baseline);
        const uint64_t keep = rb_keep(current, baseline);
        const uint64_t next = (current & keep) | (rb_word(rb, b - rb.dst) & ~keep);
        memcpy(snap + (b - dst), &next, sizeof next);
    }
    for (; b < e; b++)
        if (snap[b - dst] == rb.snap[b - rb.dst]) snap[b - dst] = rb_byte(rb, b - rb.dst);
}

// rb's bytes into the guest pages, merged; the later readbacks (in GPU order after it) see its bytes as no CPU store
static void rb_apply(Vk *v, Vk::Readback &rb, size_t i) {
    const uint64_t lo = rb.dst, hi = rb.dst + rb.size;
    uint64_t kept = 0;
    for (uint64_t w = lo & ~7ull; w < hi; w += 8) {
        uint64_t *word = (uint64_t *)(uintptr_t)w;
        const uint64_t b0 = w < lo ? lo : w, b1 = w + 8 > hi ? hi : w + 8;
        uint64_t cur = __atomic_load_n(word, __ATOMIC_RELAXED), next;
        if (v->fast_readback && b0 == w && b1 - b0 == sizeof cur) {
            uint64_t baseline;
            memcpy(&baseline, rb.snap.data() + (w - lo), sizeof baseline);
            const uint64_t incoming = rb_word(rb, w - lo);
            for (;;) {
                const uint64_t keep = rb_keep(cur, baseline);
                next = (cur & keep) | (incoming & ~keep);
                if (next == cur || __atomic_compare_exchange_n(word, &cur, next, 0, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
                    kept += __builtin_popcountll(keep & 0x0101010101010101ull);
                    break;
                }
            }
            continue;
        }
        for (;;) {
            next = cur;
            uint64_t k_kept = 0;
            for (uint64_t b = b0; b < b1; b++) {
                const unsigned sh = (unsigned)(b - w) * 8;
                const uint8_t now = (uint8_t)(cur >> sh);
                if (now == rb.snap[b - lo]) next = (next & ~(0xffull << sh)) | (uint64_t)rb_byte(rb, b - lo) << sh;
                else k_kept++;
            }
            if (next == cur) {   // (nothing to change: no store, so no write fault on a watched page either)
                kept += k_kept;
                break;
            }
            if (__atomic_compare_exchange_n(word, &cur, next, 0, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
                kept += k_kept;
                break;
            }
        }
    }
    v->readback_bytes_kept += kept;
    if (rb.watch_pool_id) {
        PoolBuf pool;
        pool.watch_id = rb.watch_pool_id, pool.buf = rb.watch_buffer;
        vk_watch_write(v, pool, WatchWriteKind::Readback, rb.watch_offset, rb.size, kept,
                       UINT32_MAX, 0, 0, 0, rb.fence, rb.seq);
    }
    if (kept) {
        static int told;
        if (told++ < 4)
            vk_log(v, "core: readback %#llx (%llu bytes): %llu bytes the CPU stored after the batch was recorded kept",
                   (unsigned long long)rb.dst, (unsigned long long)rb.size, (unsigned long long)kept);
    }
    // A later readback recorded when the guest held what this one was recorded with: this one's bytes are not a CPU
    // store for it (the GPU wrote them before its own, in order)
    for (size_t j = i + 1; j < v->readbacks.size(); j++) {
        Vk::Readback &l = v->readbacks[j];
        rb_rebase(rb, l.dst, l.size, l.snap.data(), v->fast_readback);
    }
    if (GuestSnapshot *pending = v->encode_readbacks)
        for (const auto &s : pending->spans)
            rb_rebase(rb, s.addr, s.end - s.addr, pending->bytes.data() + s.offset, v->fast_readback);
}

// Publish only immutable metadata. The owner keeps all entries indexed until their bytes are merged.
static void rb_publish(Vk *v) {
    if (v->fast_readback) {
        std::shared_ptr<const Vk::ReadbackIndex> index;
        if (!v->readbacks.empty()) {
            auto next = std::make_shared<Vk::ReadbackIndex>();
            next->first_fence = v->readbacks.front().fence;
            next->first_seq = v->readbacks.front().seq;
            next->ranges.reserve(v->readbacks.size());
            for (const auto &rb : v->readbacks) {
                next->max_size = std::max(next->max_size, rb.size);
                next->ranges.push_back({rb.dst, rb.dst + rb.size, rb.fence});
            }
            std::sort(next->ranges.begin(), next->ranges.end(),
                      [](const auto &a, const auto &b) { return a.dst < b.dst; });
            index = std::move(next);
        }
        std::atomic_store_explicit(&v->rb_index, std::move(index), std::memory_order_release);
    }
    __atomic_store_n(&v->has_readbacks, !v->readbacks.empty(), __ATOMIC_RELEASE);
}

// The readbacks due: their batch's fence passed (done) or the part that carries them did (sdone, seq_tl)
static void rb_drain(Vk *v, uint64_t done, uint64_t sdone, bool try_only) {
    if (!__atomic_load_n(&v->has_readbacks, __ATOMIC_ACQUIRE)) return;
    if (v->fast_readback) {
        const auto index = std::atomic_load_explicit(&v->rb_index, std::memory_order_acquire);
        if (!index || (index->first_fence > done && index->first_seq > sdone)) return;
    }
    UploadTiming upload(UD_MERGE);
    WaitTiming lock("readback_lock", done);
    ReadbackOwner owner(v, try_only);
    lock.stop();
    if (!owner) return;
    WaitTiming timing("readback_merge", done);
    size_t n = 0;   // (in record order, both fence and seq rising, so the due ones come first)
    while (n < v->readbacks.size() && (v->readbacks[n].fence <= done || v->readbacks[n].seq <= sdone)) {
        if (!vk_submit_part_failed(v, v->readbacks[n].fence, v->readbacks[n].seq)) rb_apply(v, v->readbacks[n], n);
        ++n;
    }
    for (size_t i = 0; i < n; i++)
        if (v->snap_free.size() < 64) v->readbacks[i].snap.clear(), v->snap_free.push_back(std::move(v->readbacks[i].snap));
    v->readbacks.erase(v->readbacks.begin(), v->readbacks.begin() + (ptrdiff_t)n);
    if (n) rb_publish(v);
}

void vk_mem_readback_drain(Vk *v, uint64_t done, ReadbackScope scope) {
    if (!__atomic_load_n(&v->has_readbacks, __ATOMIC_ACQUIRE)) return;
    const uint64_t sdone = scope == ReadbackScope::ThroughBatch ? 0 : done == UINT64_MAX ? UINT64_MAX : seq_done(v);
    rb_drain(v, done, sdone);
}

// Finalize hands the range back to the guest. Deliver completed writes in order, then cancel
// pending writes to that range before its pages can be released or reused.
static void readbacks_retire(Vk *v, uint64_t addr, uint64_t size, uint64_t done) {
    vk_mem_readback_drain(v, done);
    if (!__atomic_load_n(&v->has_readbacks, __ATOMIC_ACQUIRE)) return;
    ReadbackOwner owner(v);
    auto &rbs = v->readbacks;
    auto removed = std::remove_if(rbs.begin(), rbs.end(), [&](const Vk::Readback &rb) {
        return rb.dst >= addr && rb.dst - addr < size;
    });
    rbs.erase(removed, rbs.end());
    rb_publish(v);
}

// A readback queued: the guest's bytes at dst now (the batch is being recorded) kept with it
static void rb_push(Vk *v, uint64_t dst, uint64_t size, uint64_t fence, void *map, uint32_t fill, int is_fill) {
    if (v->trace_loss && v->cur_cb) v->recording.readbacks++;
    ReadbackOwner owner(v);
    // (recorded into the part being recorded: due when that part is done, the seq_tl value its submit signals)
    Vk::Readback rb{dst, size, fence, v->cur_cb ? v->seq_submitted + 1 : UINT64_MAX, map, fill, is_fill, {}};
    if (v->watch_thread)
        if (const PoolBuf *pool = vk_mem_find(v, dst, size)) {
            rb.watch_pool_id = pool->watch_id, rb.watch_offset = dst - pool->addr, rb.watch_buffer = pool->buf;
        }
    if (!v->snap_free.empty()) rb.snap = std::move(v->snap_free.back()), v->snap_free.pop_back();
    rb.snap.resize(size);
    const uint8_t *before = v->encode_readbacks ? v->encode_readbacks->find(dst, size) : (const uint8_t *)(uintptr_t)dst;
    if (!before) {
        vk_log(v, "core: missing encoding readback baseline at %#llx (%llu bytes)",
               (unsigned long long)dst, (unsigned long long)size);
        abort();
    }
    memcpy(rb.snap.data(), before, size);
    v->readbacks.push_back(std::move(rb));
    rb_publish(v);
}

void vk_mem_readback_dropped(Vk *v, uint64_t dst, uint64_t size, const char *why) {
    v->readbacks_dropped++;
    if (v->batch) v->batch->readbacks_dropped++;
    static uint64_t told;
    if (told < 8 || (v->readbacks_dropped & (v->readbacks_dropped - 1)) == 0) {   // (the first ones, then at powers of 2)
        told++;
        vk_log(v, "core: a GPU write into CPU-visible memory at %#llx (%llu bytes) will not reach the guest: %s (%llu so far)",
               (unsigned long long)dst, (unsigned long long)size, why, (unsigned long long)v->readbacks_dropped);
    }
}

void vk_mem_readback_copy(Vk *v, VkCommandBuffer cb, VkBuffer src, uint64_t src_off, uint64_t dst_addr, uint64_t size,
                          uint64_t fence) {
    while (size) {
        uint64_t part = size > (16ull << 20) ? (16ull << 20) : size, so;
        uint8_t *m = vk_staging(v, part, &so, SM_STAGE_READBACK);
        if (!m) {
            vk_mem_readback_dropped(v, dst_addr, size, "no staging bytes for its readback");
            return;
        }
        VkBufferCopy c = {src_off, so, part};
        vkCmdCopyBuffer(cb, src, v->staging, 1, &c);
        rb_push(v, dst_addr, part, fence, m, 0, 0);
        src_off += part, dst_addr += part, size -= part;
    }
}

void vk_mem_readback_staged(Vk *v, uint64_t dst_addr, void *map, uint64_t size, uint64_t fence) {
    if (!size || !map) return;
    rb_push(v, dst_addr, size, fence, map, 0, 0);
}

void vk_mem_readback_fill(Vk *v, uint64_t dst_addr, uint64_t size, uint32_t val, uint64_t fence) {
    size &= ~3ull;
    if (!size) return;
    rb_push(v, dst_addr, size, fence, nullptr, val, 1);
}

// Wait for any in-flight GPU readback overlapping [lo, hi) so uploading those pages from guest RAM does not clobber
// pending GPU writes into the mirror.
static void drain_overlapping(Vk *v, uint64_t lo, uint64_t hi, uint64_t done) {
    if (!__atomic_load_n(&v->has_readbacks, __ATOMIC_ACQUIRE)) return;
    uint64_t wait_f = 0;
    {
        UploadTiming timing(UD_OVERLAP);
        if (v->fast_readback) {
            const auto index = std::atomic_load_explicit(&v->rb_index, std::memory_order_acquire);
            if (!index) return;
            const uint64_t from = lo > index->max_size ? lo - index->max_size : 0;
            auto it = std::lower_bound(index->ranges.begin(), index->ranges.end(), from,
                                       [](const auto &r, uint64_t addr) { return r.dst < addr; });
            for (; it != index->ranges.end() && it->dst < hi; ++it)
                if (it->end > lo) wait_f = std::max(wait_f, it->fence);
        } else {
            ReadbackOwner owner(v);
            for (const auto &rb : v->readbacks)
                if (rb.dst < hi && rb.dst + rb.size > lo) wait_f = std::max(wait_f, rb.fence);
        }
    }
    if (v->fast_readback && wait_f && wait_f <= done) {
        SubmitPhase phase(SM_SUBMIT);
        vk_mem_readback_drain(v, wait_f, ReadbackScope::ThroughBatch);
    } else if (wait_f) {
        v->wait_why = Vk::WAIT_READBACK;
        vk_wait(v, wait_f, "upload_readback_overlap", done, false,
                v->fast_readback ? ReadbackScope::ThroughBatch : ReadbackScope::CompletedParts);
        v->wait_why = Vk::WAIT_OTHER;
    }
}

// The images over the first got pages of the write tracking's answer (v->pages) in pool p: uploaded again
static void mark_pages(Vk *v, const PoolBuf &p, uint64_t got) {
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

static uint64_t written(Vk *v, uint64_t addr, uint64_t size, uint64_t *pages, uint64_t max) {
    SubmitPhase phase(SM_WATCH);
    submit_count(SM_WATCH_CALLS);
    submit_count(SM_WATCH_BYTES, size);
    return v->host.written(v->host.user, addr, size, pages, max);
}

// A write-watch query resets whole pages. Keep the pages a later pool can also cover until its turn.
static uint64_t share_written_pages(Vk *v, size_t pi, uint64_t got, std::set<uint64_t> &shared) {
    const PoolBuf &p = v->pools[pi];
    const uint64_t first_page = p.addr & ~4095ull, end = p.addr + p.size;
    shared.erase(shared.begin(), shared.lower_bound(first_page));
    const uint64_t next_page = pi + 1 < v->pools.size() ? v->pools[pi + 1].addr & ~4095ull : UINT64_MAX;
    if (shared.empty() && next_page >= end) return got;
    if (got == UINT64_MAX) {
        for (uint64_t page = next_page; page < end; page += 4096) shared.insert(page);
        return got;
    }
    const auto last = shared.lower_bound(end);
    const size_t n = std::distance(shared.begin(), last);
    if (n) {
        if (v->pages.size() < got + n) v->pages.resize(got + n);
        std::copy(shared.begin(), last, v->pages.begin() + got);
        std::inplace_merge(v->pages.begin(), v->pages.begin() + got, v->pages.begin() + got + n);
        got = std::unique(v->pages.begin(), v->pages.begin() + got + n) - v->pages.begin();
    }
    if (next_page < end) {
        const auto stop = v->pages.begin() + got;
        shared.insert(std::lower_bound(v->pages.begin(), stop, next_page), stop);
    }
    return got;
}

void vk_mem_upload(Vk *v, VkCommandBuffer cb) {
    MirrorCopies copies;
    uint64_t done = 0;
    vk_timeline_poll(v->dev, v->timeline, &done);
    // Normally removal already published the new table. Retry an edit that failed at removal.
    uint64_t mapped_fence = done;
    for (const Vk::RetiredPool &r : v->retired_pools)
        if (r.mapped) mapped_fence = std::max(mapped_fence, r.fence);
    if (mapped_fence > done) {
        vk_wait(v, mapped_fence, "upload_retired_mapping", done, true);
        vk_timeline_poll(v->dev, v->timeline, &done);
    }
    if (v->fast_readback && __atomic_load_n(&v->has_readbacks, __ATOMIC_ACQUIRE))
        rb_drain(v, done, seq_done(v), true);
    else if (!v->fast_readback)
        vk_mem_readback_drain(v, done);
    {
        UploadTiming timing(UD_RECLAIM);
        vk_mem_reclaim_pools(v, done);
    }
    {
        UploadTiming timing(UD_SPARES);
        vk_mem_spares_age(v);
    }
    // a pool the guest does not write: its first upload only (an unbacked one: its images upload their own texels)
    auto watch = [](const PoolBuf &p) { return p.cpu_visible && !(p.no_cpu_write && (!p.buf || !p.need_full)); };
    // A host that supports resetting across pool boundaries can trade a larger scan for fewer queries.
    const uint64_t gap = v->cfg->written_span_gap_bytes;
    const bool spans = gap && v->host.written && v->host.written_spans && v->host.written_spans(v->host.user);
    size_t span_end = 0;   // pools [.., span_end) had their pages from the span query (span_pages, span_got)
    uint64_t span_got = UINT64_MAX;
    std::set<uint64_t> shared_pages;
    uint64_t queried_end = 0;
    auto query = [&](uint64_t addr, uint64_t end, uint64_t *pages, uint64_t max, bool span) {
        // Query each page once per upload. A write after that query stays visible to all its pools next time.
        addr = std::max(addr, queried_end);
        if (addr >= end) return uint64_t{0};
        uint64_t got = written(v, addr, end - addr, pages, max);
        if (!span || got != UINT64_MAX) queried_end = (end + 4095) & ~4095ull;
        return got;
    };
    for (size_t pi = 0; pi < v->pools.size(); pi++) {
        PoolBuf &p = v->pools[pi];
        if (!watch(p)) continue;
        uint64_t npages = ((p.addr & 4095) + p.size + 4095) / 4096;
        if (v->pages.size() < npages) v->pages.resize(npages);
        uint64_t got = UINT64_MAX;
        if (spans && pi >= span_end) {   // a new span from this pool: include its neighbours up to the first gap past the limit
            size_t m = pi + 1;
            uint64_t hi = p.addr + p.size;
            for (; m < v->pools.size(); m++) {
                const PoolBuf &q = v->pools[m];
                if (q.addr < hi || q.addr - hi > gap) break;
                if (watch(q)) hi = q.addr + q.size;
            }
            while (m > pi + 1 && !watch(v->pools[m - 1])) m--;
            span_got = UINT64_MAX;
            if (m > pi + 1) {
                const uint64_t n = (hi - (p.addr & ~4095ull) + 4095) / 4096;
                if (v->span_pages.size() < n) v->span_pages.resize(n);
                span_got = query(p.addr, hi, v->span_pages.data(), n, true);
            }
            if (span_got != UINT64_MAX)
                v->span_pending.insert(v->span_pages.begin(), v->span_pages.begin() + span_got);
            span_end = span_got == UINT64_MAX ? pi : m;
        }
        if (pi < span_end) {   // this pool's pages from the span's (ascending)
            got = 0;
        } else if (v->host.written) {
            got = query(p.addr, p.addr + p.size, v->pages.data(), npages, false);
        }
        if (!v->span_pending.empty()) {
            auto first = v->span_pending.lower_bound(p.addr & ~4095ull);
            auto last = first;
            while (last != v->span_pending.end() && *last < p.addr + p.size) ++last;
            if (first != last && got != UINT64_MAX) {
                size_t n = (size_t)std::distance(first, last);
                if (v->pages.size() < got + n) v->pages.resize(got + n);
                std::copy(first, last, v->pages.begin() + got);
                if (got) std::inplace_merge(v->pages.begin(), v->pages.begin() + got, v->pages.begin() + got + n);
                got = std::unique(v->pages.begin(), v->pages.begin() + got + n) - v->pages.begin();
            }
            v->span_pending.erase(first, last);
        }
        got = share_written_pages(v, pi, got, shared_pages);
        static const int all = getenv("CG_DIAG_UPLOAD_ALL") != nullptr;   // (diagnosis: every page every batch)
        if (all) got = UINT64_MAX;
        if (!p.buf) {
            // Unbacked lazy pool (e.g. texture-only pool): no VkBuffer mirror exists, so skip staging copies and only
            // mark overlapping images dirty when the CPU modified pages. Keep p.need_full = 1 for future materialization.
            if (got == UINT64_MAX) vk_img_mark_written(v, p.addr, p.size, 0);
            else mark_pages(v, p, got);
            continue;
        }
        if (p.need_full || got == UINT64_MAX) {
            int first = p.need_full;
            if (got == UINT64_MAX && !first) {
                static int told;
                if (!told++) vk_log(v, "core: a pool without write tracking (%#llx): %s every batch", (unsigned long long)p.addr,
                                    p.kind == POOL_COPY ? "it goes up whole" : "its images are uploaded again");
            }
            p.need_full = 0;
            if (!first && p.kind == POOL_COPY) drain_overlapping(v, p.addr, p.addr + p.size, done);
            copy_run(v, cb, p, 0, p.size, got == UINT64_MAX && !first ? 1 : 0, copies);
            copies.flush(v, cb, p.buf);
            if (first && got != UINT64_MAX) mark_pages(v, p, got);   // (the query reset them: their images still)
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
                drain_overlapping(v, a, e, done);
                copy_run(v, cb, p, a - p.addr, e - a, 1, copies);
            }
            i = j;
        }
        copies.flush(v, cb, p.buf);
    }
    // Explicit writes may repeat a watched range, or each other. Keep increasing ranges of one buffer together.
    VkBuffer explicit_dst = VK_NULL_HANDLE;
    uint64_t explicit_end = 0;
    for (const CgRange &r : v->host_written) {
        PoolBuf *p = pool_locate(v, r.addr, r.size);
        if (p && p->cpu_visible && p->buf) {
            if (p->kind == POOL_COPY && (explicit_dst != p->buf || r.addr < explicit_end)) {
                copies.flush(v, cb, explicit_dst);
                VkMemoryBarrier2 barrier = {VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, nullptr, VK_PIPELINE_STAGE_2_COPY_BIT,
                    VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT};
                VkDependencyInfo dep = {VK_STRUCTURE_TYPE_DEPENDENCY_INFO, nullptr, 0, 1, &barrier};
                vkCmdPipelineBarrier2(cb, &dep);
                explicit_dst = p->buf;
            }
            drain_overlapping(v, r.addr, r.addr + r.size, done);
            copy_run(v, cb, *p, r.addr - p->addr, r.size, 2, copies);
            if (p->kind == POOL_COPY) explicit_end = r.addr + r.size;
        } else {
            vk_img_mark_written(v, r.addr, r.size, 1);
        }
    }
    copies.flush(v, cb, explicit_dst);
    v->host_written.clear();
}

// ---- virtual pools in the guest page table (core_int.h VirtMap; gfx/core/README.md, "Virtual pools")

// One run of virtual pages [a, a + n) mapped to [pa, pa + n): their entries the device address of those bytes of the
// pool holding them (a pool without its copy yet gets it first, unless make is 0), or 0
static void virt_run(Vk *v, uint64_t a, uint64_t pa, uint64_t n, int make, bool edit = false) {
    while (n) {
        PoolBuf *p = pa ? pool_locate(v, pa, 1) : nullptr;
        uint64_t len = n;
        if (p && pa - p->addr + len > p->size) len = p->size - (pa - p->addr);   // (the rest: the next pool's)
        if (p && !p->buf && make) materialize_pool(v, *p, edit);
        if (p && p->buf) {
            VkBufferDeviceAddressInfo ai = {VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, nullptr, p->buf};
            const uint64_t dev = vkGetBufferDeviceAddress(v->dev, &ai) + (pa - p->addr);
            for (uint64_t k = 0; k < len; k += 4096) {
                const uint64_t va = a + k;
                if (va >= Vk::GPAGES_LIMIT) break;
                uint64_t *l2 = gpages_l2_get(v, (uint32_t)(va >> 22), true, edit);
                if (!l2) break;
                uint64_t &e = l2[(va >> 12) & 0x3ffu];
                if (!e) v->gpages_mapped++;
                __atomic_store_n(&e, dev + k, __ATOMIC_RELEASE);
            }
        } else {
            for (uint64_t k = 0; k < len; k += 4096) {
                const uint64_t va = a + k;
                if (va >= Vk::GPAGES_LIMIT) break;
                uint64_t *l2 = gpages_l2_get(v, (uint32_t)(va >> 22), false, edit);
                if (!l2) { k = ((va >> 22) + 1) * (4ull << 20) - a - 4096; continue; }   // (no table: nothing there)
                uint64_t &e = l2[(va >> 12) & 0x3ffu];
                if (e) v->gpages_mapped--;
                __atomic_store_n(&e, 0, __ATOMIC_RELEASE);
            }
        }
        a += len, pa = pa ? pa + len : 0, n -= len;
    }
}

void vk_mem_virt_map(Vk *v, const VirtMap *m, uint64_t vaddr, uint64_t size) {
    v->virt = m;
    if (!v->gpages || !gpages_begin_edit(v)) return;
    const VirtMap::Pool *vp = m->pool_of(vaddr);
    const int make = vp && !(vp->flags & CG_POOL_TEXTURE_ONLY);   // (buffers there: the shaders' pointers reach them)
    for (uint64_t off = 0; off < size;) {
        uint64_t pa, len;
        const int k = m->segment(vaddr + off, size - off, &pa, &len);
        if (!len) break;
        virt_run(v, vaddr + off, k == VirtMap::SEG_MAPPED ? pa : 0, len, make, true);
        off += len;
    }
}

uint64_t vk_mem_virt_resolve(Vk *v, uint64_t addr, uint32_t *size) {
    uint64_t pa, len;
    if (v->virt->segment(addr, *size ? *size : 1, &pa, &len) != VirtMap::SEG_MAPPED) return addr;
    if (*size && len < *size) *size = (uint32_t)len;
    return pa;
}

// A pool got its copy: the virtual pages mapped to [plo, phi) reach it now
static void virt_refresh(Vk *v, uint64_t plo, uint64_t phi, bool edit) {
    if (!v->gpages) return;
    for (const auto &r : v->virt->runs) {
        const uint64_t len = r.second.vhi - r.first, p0 = r.second.plo, p1 = p0 + len;
        if (p1 <= plo || p0 >= phi) continue;
        const uint64_t a = p0 > plo ? p0 : plo, b = p1 < phi ? p1 : phi;
        virt_run(v, r.first + (a - p0), a, b - a, 0, edit);
    }
}

}   // namespace cg
