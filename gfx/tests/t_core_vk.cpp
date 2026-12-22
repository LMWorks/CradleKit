// SPDX-License-Identifier: GPL-3.0-or-later
// The graphics core's Vulkan back end without a game and without shaders: clears as load actions read back, buffer
// updates, copies and fills in command order, and versions (gfx/core/pass.cpp) on the GPU: the scratch pool, the copies
// that make and write back versions, and the real bytes after the pass, the same with versions on and off.
// Runs on any Vulkan 1.3 device with VK_KHR_push_descriptor (on the Mac: lavapipe with
// VK_DRIVER_FILES=/opt/homebrew/share/vulkan/icd.d/lvp_icd.aarch64.json, KosmicKrisp or MoltenVK); without one it skips.
#include <stdio.h>
#include <stdlib.h>
#ifdef _WIN32
#include <malloc.h>
#include <process.h>
#elif !defined(__PROSPERO__)
#include <errno.h>
#include <spawn.h>
#include <sys/mman.h>
#include <sys/wait.h>
#endif
#include <string.h>
#include <unistd.h>

#include <bit>
#ifndef __PROSPERO__
#include <filesystem>
#endif
#include <initializer_list>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <tuple>
#include <utility>
#include <thread>
#include <type_traits>
#include <vector>

#include "t.h"
#include "core/manifest.h"
#include "shader/cg_shader_cache.h"
#include "core/vk/vk_int.h"   // (storage_writes_test: the back end's images, white-box)
#include "core/vk/vk_wb_pages.h"
#include "core/vk/vk_vertex.h"
#include "core/vk/vk_mirror_hash.h"
#include "core/vk/vk_snapshot.h"
#include "core/vk/vk_translation.h"
#include "cradlegfx/core.h"
#include "cradlegfx/shader.h"
#include "cradleio/cio_window.h"
#include "platform.h"

#include "core_window_stubs.h"

#if !defined(_WIN32) && !defined(__PROSPERO__)
extern "C" char **environ;
#endif

namespace {

const uint64_t MEM_BYTES = 4 << 20, IMG_OFF = 1 << 20;
uint8_t *mem;
int dirty = 1;   // the test wrote guest memory since the core last asked

uint64_t watch_addr, watch_asks;   // (the queries of the pool at watch_addr: no_cpu_write_test)
uint64_t written(void *user, uint64_t addr, uint64_t size, uint64_t *pages, uint64_t max) {
    (void)user;
    if (watch_addr && addr == watch_addr) watch_asks++;
    if (!dirty) return 0;
    uint64_t n = 0;
    for (uint64_t a = addr & ~4095ull; a < addr + size && n < max; a += 4096) pages[n++] = a;
    dirty = 0;
    return n;
}
void quiet(void *user, const char *line) { (void)user, (void)line; }
static void set_env(const char *name, const char *val);

uint64_t A(uint64_t off) { return (uint64_t)(uintptr_t)mem + off; }

// The exact MIRROR journal indexes absolute guest addresses below PLAT_WIN_DEFAULT_SPAN.
// An executable's static data can land above it under ASLR. Reuse a bounded guest reservation.
static void *mirror_guest_memory(size_t size) {
    constexpr uint64_t alignment = 64 << 10;
    constexpr uint64_t capacity = (16 << 20) + alignment;
    static uint64_t addr;
    if (!addr && !plat_mem_reserve_in(1ull << 36, PLAT_WIN_DEFAULT_SPAN, capacity, alignment, 0, &addr)) {
        T_CHECK(addr != 0);
        return nullptr;
    }
    const size_t bytes = (size + alignment - 1) & ~(alignment - 1);
    const bool ready = bytes <= capacity && plat_mem_commit(addr, bytes);
    T_CHECK(ready);
    if (!ready) return nullptr;
    plat_mark_discard(addr, size);
    return memset(reinterpret_cast<void *>(addr), 0, size);
}

CgImage image() {
    CgImage i;
    memset(&i, 0, sizeof i);
    i.addr = A(IMG_OFF), i.width = 64, i.height = 64, i.depth = 1, i.levels = 1, i.layers = 1;
    i.format = 0x25, i.target = 1, i.linear = 1, i.stride = 256, i.size = 64 * 256, i.layer_size = i.size;   // RGBA8
    return i;
}
CgView whole() {
    CgView v;
    memset(&v, 0, sizeof v);
    v.target = 0xff;
    return v;
}

struct Rec {
    uint8_t buf[1 << 16] __attribute__((aligned(8)));
    CgRecWriter w;
    void start() { w = CgRecWriter{buf, sizeof buf, 0, 0}; }
    template <class T> T *put(uint32_t op, size_t extra = 0) { return (T *)cg_rec_put(&w, op, sizeof(T) + extra); }
};
Rec r;

CgRecTargets *targets() {
    CgRecTargets *t = r.put<CgRecTargets>(CG_REC_TARGETS);
    CgImage i = image();
    t->ncolor = 1, t->has_color[0] = 1, t->color[0] = i, t->color_view[0] = whole();
    return t;
}
void update(uint64_t off, uint64_t n, uint8_t fill) {
    CgRecUpdate *u = r.put<CgRecUpdate>(CG_REC_UPDATE, (n + 7) & ~7ull);
    u->dst = A(off), u->size = n;
    memset(u + 1, fill, n);
}
void draw() {
    CgRecDraw *d = r.put<CgRecDraw>(CG_REC_DRAW);
    d->prim = 4, d->count = 3, d->instances = 1;
}

CgCore *make(int no_version, int no_narrow = 0, CgMemMode mode = CG_MEM_AUTO) {
    CgCoreConfig cfg;
    memset(&cfg, 0, sizeof cfg);
    cfg.device = CG_DEVICE_VULKAN, cfg.no_version = no_version, cfg.no_narrow_barriers = no_narrow, cfg.mem_mode = mode;
    CgCoreHost h = {nullptr, written, quiet};
    const char *why = "";
    CgCore *c = cg_core_create(&cfg, &h, &why);
    if (c) cg_core_pool_add(c, A(0), MEM_BYTES, 1);
    return c;
}

void submit(CgCore *c) {
    cg_rec_end(&r.w);
    const void *recs[1] = {r.buf};
    size_t n[1] = {r.w.used};
    cg_core_submit(c, recs, n, 1);
    cg_core_finish(c);
    cg_core_present(c, nullptr, nullptr);   // ends the frame: its counters
}

void skip_window_test() {
    std::vector<std::string> lines;
    const CgCoreHost host{&lines, written, [](void *user, const char *line) {
        if (strstr(line, "core: last 600 frames:"))
            static_cast<std::vector<std::string> *>(user)->push_back(line);
    }};
    CgCoreConfig cfg{};
    cfg.device = CG_DEVICE_VULKAN, cfg.mem_mode = CG_MEM_MIRROR;
    const char *why = "";
    CgCore *c = cg_core_create(&cfg, &host, &why);
    if (!c) return;
    cg_core_pool_add(c, A(0), MEM_BYTES, CG_POOL_CPU_VISIBLE);
    for (unsigned i = 0; i < 2; ++i) {
        r.start();
        if (i == 0) {
            targets();
            draw();
        }
        auto *work = r.put<CgRecDispatch>(CG_REC_DISPATCH);
        work->x = work->y = work->z = 1;
        cg_rec_end(&r.w);
        const void *recs[] = {r.buf};
        const size_t sizes[] = {r.w.used};
        cg_core_submit(c, recs, sizes, 1);
    }
    for (unsigned i = 0; i < 599; ++i) cg_core_present(c, nullptr, nullptr);
    T_CHECK(lines.empty());
    cg_core_present(c, nullptr, nullptr);
    T_EQ_U64(lines.size(), 1);
    if (!lines.empty()) T_CHECK(lines[0] == "core: last 600 frames: 1 draws skipped, 2 dispatches skipped");
    for (unsigned i = 0; i < 600; ++i) cg_core_present(c, nullptr, nullptr);
    T_EQ_U64(lines.size(), 2);
    if (lines.size() == 2) T_CHECK(lines[1] == "core: last 600 frames: 0 draws skipped, 0 dispatches skipped");
    cg_core_destroy(c);
}

// a clear before any draw is the pass's load action; the picture reads back
void clear_readback() {
    CgCore *c = make(0);
    r.start();
    targets();
    CgRecClearColor *k = r.put<CgRecClearColor>(CG_REC_CLEAR_COLOR);
    k->slot = 0, k->mask = 0xf, k->c.f[0] = 1.0f, k->c.f[1] = 0.5f, k->c.f[2] = 0.0f, k->c.f[3] = 1.0f;
    submit(c);
    CgCoreFrameStats last;
    cg_core_stats(c, &last, nullptr);
    T_EQ_U64(last.passes, 1);
    T_EQ_U64(last.clears_load, 1);
    static uint8_t px[64 * 64 * 4];
    CgImage i = image();
    CgView v = whole();
    CgRegion rg = {0, 0, 0, 64, 64, 1};
    T_CHECK(cg_core_read_image(c, &i, &v, &rg, px, 256, sizeof px));
    T_EQ_U64(px[0], 255);
    T_CHECK(px[1] == 127 || px[1] == 128);
    T_EQ_U64(px[2], 0);
    T_EQ_U64(px[4 * (64 * 64 - 1) + 3], 255);
    cg_core_destroy(c);
}

// What only the GPU holds, for a capture: a target drawn in a pool the CPU does not see comes out of
// cg_core_gpu_images with its texels, and cg_core_restore_image puts them into another core's image (a replay's), which
// then reads back the same and is not taken from the (zero) storage
std::vector<uint8_t> snap_px;
uint32_t snap_levels;
void snap_fn(void *u, const CgImage *img, uint32_t levels, const uint8_t *texels, uint64_t n) {
    (void)u;
    if (img->addr != A(IMG_OFF)) return;
    snap_levels = levels;
    snap_px.assign(texels, texels + n);
}
void gpu_image_snapshot_test() {
    CgCoreConfig cfg;
    memset(&cfg, 0, sizeof cfg);
    cfg.device = CG_DEVICE_VULKAN;
    CgCoreHost h = {nullptr, written, quiet};
    const char *why = "";
    CgCore *c = cg_core_create(&cfg, &h, &why);
    T_CHECK(c && cg_core_pool_add(c, A(0), MEM_BYTES, 0));
    if (!c) return;
    r.start();
    targets();
    CgRecClearColor *k = r.put<CgRecClearColor>(CG_REC_CLEAR_COLOR);
    k->slot = 0, k->mask = 0xf, k->c.f[0] = 1.0f, k->c.f[1] = 0.0f, k->c.f[2] = 1.0f, k->c.f[3] = 1.0f;
    submit(c);
    uint64_t skipped = 0;
    T_CHECK(cg_core_gpu_images(c, snap_fn, nullptr, &skipped) >= 1);
    T_EQ_U64(snap_levels, 1);
    T_EQ_U64(snap_px.size(), 64 * 64 * 4);
    const uint8_t want[4] = {255, 0, 255, 255};
    T_CHECK(snap_px.size() == 64 * 64 * 4 && !memcmp(snap_px.data(), want, 4) && !memcmp(snap_px.data() + 64 * 64 * 4 - 4, want, 4));
    cg_core_destroy(c);
    c = cg_core_create(&cfg, &h, &why);
    T_CHECK(c && cg_core_pool_add(c, A(0), MEM_BYTES, 0));
    if (!c) return;
    CgImage i = image();
    T_CHECK(!cg_core_restore_image(c, &i, 1, snap_px.data(), snap_px.size() - 4));   // (not the size it had)
    T_CHECK(cg_core_restore_image(c, &i, 1, snap_px.data(), snap_px.size()));
    static uint8_t px[64 * 64 * 4];
    CgView v = whole();
    CgRegion rg = {0, 0, 0, 64, 64, 1};
    T_CHECK(cg_core_read_image(c, &i, &v, &rg, px, 256, sizeof px));
    T_CHECK(!memcmp(px, snap_px.data(), sizeof px));
    // the pool's own bytes: an update the GPU made there comes out of cg_core_gpu_pools, and goes back into another core
    r.start();
    update(0x1000, 256, 0x5a);
    submit(c);
    struct P { std::vector<uint8_t> b; } got;
    auto pool_fn = [](void *u, uint64_t pool, uint64_t off, const uint8_t *bytes, uint64_t n) {
        P *g = (P *)u;
        if (pool != A(0)) return;
        if (g->b.size() < off + n) g->b.resize(off + n);
        memcpy(g->b.data() + off, bytes, n);
    };
    T_EQ_U64(cg_core_gpu_pools(c, pool_fn, &got), MEM_BYTES);
    T_CHECK(got.b.size() == MEM_BYTES && got.b[0x1000] == 0x5a && got.b[0x10ff] == 0x5a && mem[0x1000] == 0);
    cg_core_destroy(c);
    c = cg_core_create(&cfg, &h, &why);
    T_CHECK(c && cg_core_pool_add(c, A(0), MEM_BYTES, 0));
    if (!c) return;
    T_CHECK(cg_core_pool_restore(c, A(0), 0, got.b.data(), got.b.size()));
    T_CHECK(!cg_core_pool_restore(c, A(0), 16, got.b.data(), got.b.size()));   // (past its end)
    P again;
    cg_core_gpu_pools(c, pool_fn, &again);
    T_CHECK(again.b == got.b);
    cg_core_destroy(c);
    printf("t_core_vk: gpu image snapshot: a target in a GPU-only pool read out and put back (%llu left out)\n",
           (unsigned long long)skipped);
}

// The same with a D24S8 depth target (Unity's): a device without 24-bit depth attachments (Apple's GPUs) takes D32S8 in its
// place: the depth image is made (none, before: the pass ran without it and pipelines named a format the device lacks)
int no_image_lines;
void count_no_image(void *user, const char *line) {
    (void)user;
    no_image_lines += strstr(line, "no NVN format") != nullptr || strstr(line, "no image for") != nullptr;
}
void clear_d24s8() {
    CgCoreConfig cfg;
    memset(&cfg, 0, sizeof cfg);
    cfg.device = CG_DEVICE_VULKAN;
    CgCoreHost h = {nullptr, written, count_no_image};
    const char *why = "";
    CgCore *c = cg_core_create(&cfg, &h, &why);
    T_CHECK(c != nullptr);
    if (!c) return;
    cg_core_pool_add(c, A(0), MEM_BYTES, 1);
    r.start();
    CgRecTargets *t = r.put<CgRecTargets>(CG_REC_TARGETS);
    t->ncolor = 1, t->has_color[0] = 1, t->color[0] = image(), t->color_view[0] = whole();
    CgImage d;
    memset(&d, 0, sizeof d);
    d.addr = A(IMG_OFF + (64 << 10)), d.width = 64, d.height = 64, d.depth = 1, d.levels = 1, d.layers = 1;
    d.format = 0x35, d.target = 1, d.tile_h = 1, d.size = 64 << 10, d.layer_size = d.size;
    t->has_depth = 1, t->depth = d, t->depth_view = whole();
    CgRecClearDs *z = r.put<CgRecClearDs>(CG_REC_CLEAR_DS);
    z->depth = 0.5f, z->depth_mask = 1, z->stencil = 7, z->stencil_mask = 0xff;
    CgRecClearColor *k = r.put<CgRecClearColor>(CG_REC_CLEAR_COLOR);
    k->slot = 0, k->mask = 0xf, k->c.f[0] = 0.0f, k->c.f[1] = 1.0f, k->c.f[2] = 0.0f, k->c.f[3] = 1.0f;
    submit(c);
    CgCoreFrameStats last;
    cg_core_stats(c, &last, nullptr);
    T_EQ_U64(last.passes, 1);
    static uint8_t px[64 * 64 * 4];
    CgImage i = image();
    CgView v = whole();
    CgRegion rg = {0, 0, 0, 64, 64, 1};
    T_CHECK(cg_core_read_image(c, &i, &v, &rg, px, 256, sizeof px));
    T_EQ_U64(no_image_lines, 0);   // the depth image was made
    T_EQ_U64(px[0], 0);
    T_EQ_U64(px[1], 255);
    T_EQ_U64(px[4 * (64 * 64 - 1) + 3], 255);
    // its depth and stencil for a capture (cg_core_gpu_images): 0.5 and 7 everywhere, and the same after a restore into
    // another core
    struct DS { uint64_t addr; std::vector<uint8_t> b; } ds = {d.addr, {}};
    auto ds_fn = [](void *u, const CgImage *img, uint32_t levels, const uint8_t *texels, uint64_t n) {
        DS *k = (DS *)u;
        if (img->addr == k->addr && levels == 1) k->b.assign(texels, texels + n);
    };
    cg_core_gpu_images(c, ds_fn, &ds, nullptr);
    T_EQ_U64(ds.b.size(), 64 * 64 * 5);   // (4 bytes of depth, 1 of stencil)
    auto ds_check = [](const std::vector<uint8_t> &b) {
        if (b.size() != 64 * 64 * 5) return 0;
        for (int i = 0; i < 64 * 64; i++) {
            uint32_t w;
            memcpy(&w, &b[(size_t)i * 4], 4);
            float f;
            memcpy(&f, &w, 4);
            // D32 (a device without D24: 0.5f) or D24 in the low bits
            if (!(f == 0.5f || ((w & 0xffffff) >= 0x7ffff0 && (w & 0xffffff) <= 0x800010))) return 0;
            if (b[64 * 64 * 4 + (size_t)i] != 7) return 0;
        }
        return 1;
    };
    T_CHECK(ds_check(ds.b));
    cg_core_destroy(c);
    c = cg_core_create(&cfg, &h, &why);
    T_CHECK(c != nullptr);
    if (!c) return;
    cg_core_pool_add(c, A(0), MEM_BYTES, 1);
    std::vector<uint8_t> saved = ds.b;
    T_CHECK(cg_core_restore_image(c, &d, 1, saved.data(), saved.size()));
    ds.b.clear();
    cg_core_gpu_images(c, ds_fn, &ds, nullptr);
    T_CHECK(ds.b == saved);
    cg_core_destroy(c);
}

// Updates read by draws (Unity's per-draw uniforms): one pass with versions, three without; the real bytes end the
// same (the version written back after the pass). A copy and a fill land in command order. The draws have no program (skipped on the GPU); the builder takes
// them as reading every bound uniform range.
void transfers_versions(int no_version) {
    memset(mem, 0x11, 4096);
    dirty = 1;
    CgCore *c = make(no_version);
    r.start();
    targets();
    CgRecBuf *b = r.put<CgRecBuf>(CG_REC_UBO);
    b->stage = CG_STAGE_FS, b->index = 0, b->r = CgRange{A(0), 256};
    draw();
    update(64, 32, 1);
    draw();
    update(64, 32, 2);
    draw();
    CgRecCopyBuf *cp = r.put<CgRecCopyBuf>(CG_REC_COPY_BUF);
    cp->src = A(64), cp->dst = A(512), cp->size = 16;
    CgRecFillBuf *f = r.put<CgRecFillBuf>(CG_REC_FILL_BUF);
    f->dst = A(1024), f->size = 16, f->value = 0xabcdabcd;
    submit(c);
    CgCoreFrameStats last;
    cg_core_stats(c, &last, nullptr);
    T_EQ_U64(last.passes, no_version ? 3 : 1);
    T_EQ_U64(last.versions, no_version ? 0 : 2);
    T_EQ_U64(last.version_writebacks, no_version ? 0 : 1);
    // what the GPU's copy of the pool holds: rows of the (linear RGBA8) image, copied from the buffer and read back
    r.start();
    CgRecCopyBufImage *bi = r.put<CgRecCopyBufImage>(CG_REC_COPY_B2I);
    bi->buf = A(0), bi->row_stride = 256, bi->img = image(), bi->view = whole(), bi->r = CgRegion{0, 0, 0, 64, 5, 1};
    submit(c);
    static uint8_t px[64 * 64 * 4];
    CgImage i = image();
    CgView v = whole();
    CgRegion rg = {0, 0, 0, 64, 64, 1};
    T_CHECK(cg_core_read_image(c, &i, &v, &rg, px, 256, sizeof px));
    memcpy(mem, px, 4096);
    T_EQ_U64(mem[0], 0x11);
    T_EQ_U64(mem[63], 0x11);
    T_EQ_U64(mem[64], 2);
    T_EQ_U64(mem[95], 2);
    T_EQ_U64(mem[96], 0x11);
    T_EQ_U64(mem[512], 2);
    T_EQ_U64(mem[527], 2);
    uint32_t fv;
    memcpy(&fv, mem + 1024, 4);
    T_EQ_U64(fv, 0xabcdabcd);
    cg_core_destroy(c);
}

// GPU-to-CPU buffer readback in CG_MEM_MIRROR: GPU-ordered UPDATE, COPY_BUF, and FILL_BUF into a CPU-visible pool
// land in guest RAM when the batch's fence completes.
void buffer_readback() {
    memset(mem, 0, 4096);
    for (int i = 0; i < 16; i++) mem[i] = (uint8_t)(0x40 + i);
    dirty = 1;
    CgCore *c = make(0, 0, CG_MEM_MIRROR);
    r.start();
    // 1. COPY_BUF from [0, 16) -> [256, 272)
    CgRecCopyBuf *cp = r.put<CgRecCopyBuf>(CG_REC_COPY_BUF);
    cp->src = A(0), cp->dst = A(256), cp->size = 16;
    // 2. UPDATE [256, 260) in-band on top of the copy (must land after COPY_BUF in GPU order)
    CgRecUpdate *u = (CgRecUpdate *)cg_rec_put(&r.w, CG_REC_UPDATE, sizeof *u + 4);
    u->dst = A(256), u->size = 4;
    const uint32_t uv = 0x11223344u;
    memcpy(u + 1, &uv, 4);
    // 3. FILL_BUF [512, 528) and COPY_BUF [512, 520) -> [768, 776)
    CgRecFillBuf *fl = r.put<CgRecFillBuf>(CG_REC_FILL_BUF);
    fl->dst = A(512), fl->size = 16, fl->value = 0xdeadbeefu;
    cp = r.put<CgRecCopyBuf>(CG_REC_COPY_BUF);
    cp->src = A(512), cp->dst = A(768), cp->size = 8;
    cg_rec_end(&r.w);
    const void *recs[] = {r.buf};
    const size_t sizes[] = {r.w.used};
    T_CHECK(!cg_core_may_invalidate(c, A(256), 16));
    cg_core_submit(c, recs, sizes, 1);
    T_CHECK(cg_core_may_invalidate(c, A(256), 16));
    cg_core_write_back(c, A(256), 16);   // explicit invalidation before a fence poll or a present
    uint32_t w0 = 0, w1 = 0, w2 = 0;
    memcpy(&w0, mem + 256, 4);
    memcpy(&w1, mem + 512, 4);
    memcpy(&w2, mem + 768, 4);
    T_EQ_U64(w0, 0x11223344u);
    T_EQ_U64(mem[260], 0x44);
    T_EQ_U64(mem[271], 0x4f);
    T_EQ_U64(w1, 0xdeadbeefu);
    T_EQ_U64(w2, 0xdeadbeefu);
    cg_core_destroy(c);
}

PFN_vkCmdPipelineBarrier2 saved_barrier;
unsigned mirror_barriers;
VKAPI_ATTR void VKAPI_CALL observe_mirror_barrier(VkCommandBuffer cb, const VkDependencyInfo *dep) {
    for (uint32_t i = 0; i < dep->memoryBarrierCount; i++) {
        const auto &m = dep->pMemoryBarriers[i];
        if (m.srcStageMask == VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT && m.dstStageMask == VK_PIPELINE_STAGE_2_COPY_BIT &&
            m.dstAccessMask == VK_ACCESS_2_TRANSFER_WRITE_BIT) mirror_barriers++;
    }
    saved_barrier(cb, dep);
}

// Narrow barriers: a chain of copies (each reads what the one before wrote) keeps its order, a copy and a fill of
// other bytes go without a barrier of their own; the bytes are those of the full-barrier schedule.
void narrow_barriers(int no_narrow) {
    memset(mem, 0, 4096);
    for (int i = 0; i < 16; i++) mem[i] = (uint8_t)(i + 1);
    dirty = 1;
    CgCore *c = make(0, no_narrow, CG_MEM_MIRROR);
    r.start();
    CgRecCopyBuf *k = r.put<CgRecCopyBuf>(CG_REC_COPY_BUF);
    k->src = A(0), k->dst = A(256), k->size = 16;
    k = r.put<CgRecCopyBuf>(CG_REC_COPY_BUF);   // reads what the copy before wrote
    k->src = A(256), k->dst = A(512), k->size = 16;
    k = r.put<CgRecCopyBuf>(CG_REC_COPY_BUF);   // other bytes
    k->src = A(0), k->dst = A(768), k->size = 8;
    CgRecFillBuf *f = r.put<CgRecFillBuf>(CG_REC_FILL_BUF);
    f->dst = A(1024), f->size = 16, f->value = 0x01020304;
    k = r.put<CgRecCopyBuf>(CG_REC_COPY_BUF);   // writes what an earlier copy read
    k->src = A(1024), k->dst = A(0), k->size = 4;
    submit(c);
    CgCoreFrameStats last;
    cg_core_stats(c, &last, nullptr);
    if (no_narrow) T_EQ_U64(last.barriers_saved, 0);
    else T_CHECK(last.barriers_saved == 5 && last.barriers <= 2);   // a barrier before the 2nd and the 5th only
    r.start();
    CgRecCopyBufImage *bi = r.put<CgRecCopyBufImage>(CG_REC_COPY_B2I);
    bi->buf = A(0), bi->row_stride = 256, bi->img = image(), bi->view = whole(), bi->r = CgRegion{0, 0, 0, 64, 5, 1};
    dirty = 1;   // mirror uploads precede the normal barrier at the next batch's start
    saved_barrier = cg::vkCmdPipelineBarrier2;
    cg::vkCmdPipelineBarrier2 = observe_mirror_barrier;
    mirror_barriers = 0;
    submit(c);
    cg::vkCmdPipelineBarrier2 = saved_barrier;
    if (!no_narrow) T_EQ_U64(mirror_barriers, 1);
    static uint8_t px[64 * 64 * 4];
    CgImage i = image();
    CgView v = whole();
    CgRegion rg = {0, 0, 0, 64, 64, 1};
    T_CHECK(cg_core_read_image(c, &i, &v, &rg, px, 256, sizeof px));
    T_EQ_U64(px[256], 1);
    T_EQ_U64(px[512 + 15], 16);
    T_EQ_U64(px[768 + 7], 8);
    T_EQ_U64(px[0], 4);        // the last copy, after the fill
    T_EQ_U64(px[4], 5);
    cg_core_destroy(c);
}

// ASTC: the device's own when it has it, else decoded to RGBA8 on upload (gfx/post's transcoder). An 8x8 4x4-block
// texture of void-extent blocks (one colour each) is copied into an RGBA8 image and read back.
static int astc_native;   // the device samples ASTC: nothing is transcoded (astc_bc does not apply)
void astc() {
    memset(mem, 0, MEM_BYTES);
    dirty = 1;
    CgCore *c = make(0);
    CgImage t;
    memset(&t, 0, sizeof t);
    t.addr = A(2 << 20), t.width = 8, t.height = 8, t.depth = 1, t.levels = 1, t.layers = 1, t.format = 0x79;   // ASTC 4x4
    t.target = 1, t.size = 512, t.layer_size = 512;   // one GOB, block-linear
    uint8_t blocks[4][16];
    const uint16_t rgba[4][4] = {{0xffff, 0x8000, 0, 0xffff}, {0, 0xffff, 0, 0xffff}, {0, 0, 0xffff, 0xffff}, {0x4040, 0x4040, 0x4040, 0xffff}};
    for (int b = 0; b < 4; b++) {
        static const uint8_t head[8] = {0xfc, 0xfd, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff};   // void extent, LDR
        memcpy(blocks[b], head, 8), memcpy(blocks[b] + 8, rgba[b], 8);
    }
    CgView v = whole();
    CgRegion all = {0, 0, 0, 8, 8, 1};
    T_CHECK(cg_image_write_texels((uint8_t *)(uintptr_t)t.addr, &t, &v, &all, &blocks[0][0], 32, 64));
    cg_core_written(c, t.addr, t.size);
    dirty = 1;
    r.start();
    CgRecCopyImage *k = r.put<CgRecCopyImage>(CG_REC_COPY_I2I);
    k->src = t, k->dst = image(), k->sv = whole(), k->dv = whole();
    k->sr = CgRegion{0, 0, 0, 8, 8, 1}, k->dr = CgRegion{0, 0, 0, 8, 8, 1};
    submit(c);
    CgCoreFrameStats last;
    cg_core_stats(c, &last, nullptr);
    astc_native = !last.astc_uploads;
    printf("t_core_vk: ASTC %s\n", last.astc_uploads ? "decoded by the transcoder" : "native");
    static uint8_t px[64 * 64 * 4];
    CgImage i = image();
    CgRegion rg = {0, 0, 0, 64, 64, 1};
    T_CHECK(cg_core_read_image(c, &i, &v, &rg, px, 256, sizeof px));
    const uint8_t want[4][4] = {{255, 128, 0, 255}, {0, 255, 0, 255}, {0, 0, 255, 255}, {64, 64, 64, 255}};
    for (int b = 0; b < 4; b++) {
        int x = (b & 1) * 4 + 1, y = (b >> 1) * 4 + 2;
        const uint8_t *p = px + (uint64_t)y * 256 + (uint64_t)x * 4;
        for (int ch = 0; ch < 4; ch++) T_CHECK(p[ch] == want[b][ch] || p[ch] + 1 == want[b][ch] || p[ch] == want[b][ch] + 1);
    }
    cg_core_destroy(c);
}

// Block-linear upload in both GOB orders: one GOB of RGBA8 (16x8 texels) written at offsets computed here by hand
// (not through the core's bl_offset), copied into the linear image and read back. Each texel holds its own x and y.
void gob_order_upload_test() {
    memset(mem, 0, MEM_BYTES);
    CgCore *c = make(0);
    for (int order = 0; order < 2; order++) {
        CgImage t;
        memset(&t, 0, sizeof t);
        t.addr = A((2 << 20) + (uint64_t)order * 4096), t.width = 16, t.height = 8, t.depth = 1, t.levels = 1;
        t.layers = 1, t.format = 0x25, t.target = 1, t.size = 512, t.layer_size = 512, t.gob_order = (uint8_t)order;
        uint8_t *g = (uint8_t *)(uintptr_t)t.addr;
        for (uint32_t y = 0; y < 8; y++)
            for (uint32_t xb = 0; xb < 64; xb++) {
                uint32_t o = order ? (xb % 64 / 32) * 256 + (y % 8 / 4) * 128 + (xb % 32 / 16) * 64 + (y % 4 / 2) * 32 +
                                         (y % 2) * 16 + xb % 16
                                   : (xb % 64 / 32) * 256 + (y % 8 / 2) * 64 + (xb % 32 / 16) * 32 + (y % 2) * 16 + xb % 16;
                uint32_t x = xb / 4, ch = xb % 4;
                g[o] = (uint8_t)(ch == 0 ? x : ch == 1 ? y : ch == 2 ? 0x40 + order : 0xff);
            }
        dirty = 1;
        r.start();
        CgRecCopyImage *k = r.put<CgRecCopyImage>(CG_REC_COPY_I2I);
        k->src = t, k->dst = image(), k->sv = whole(), k->dv = whole();
        k->sr = CgRegion{0, 0, 0, 16, 8, 1}, k->dr = CgRegion{0, 0, 0, 16, 8, 1};
        submit(c);
        static uint8_t px[64 * 64 * 4];
        CgImage i = image();
        CgView v = whole();
        CgRegion rg = {0, 0, 0, 64, 64, 1};
        T_CHECK(cg_core_read_image(c, &i, &v, &rg, px, 256, sizeof px));
        int ok = 1;
        for (uint32_t y = 0; y < 8; y++)
            for (uint32_t x = 0; x < 16; x++) {
                const uint8_t *p = px + (uint64_t)y * 256 + x * 4;
                ok &= p[0] == x && p[1] == y && p[2] == 0x40 + order && p[3] == 0xff;
            }
        if (!ok) printf("t_core_vk: GOB order %d: texels out of place\n", order);
        T_CHECK(ok);
    }
    cg_core_destroy(c);
}

// A mip chain whose lower level the GPU wrote and whose top level the CPU then wrote (Unreal's mip streaming: the old
// mips copied on the GPU, the new top level by the CPU): the CPU's level is uploaded again, the GPU's level stays
void streamed_mip_test() {
    memset(mem, 0, MEM_BYTES);
    CgCore *c = make(0);
    CgImage t;   // 16x16 RGBA8, 2 levels, block-linear (GOB-high blocks): both levels in one 4 KiB page
    memset(&t, 0, sizeof t);
    t.addr = A(2 << 20), t.width = 16, t.height = 16, t.depth = 1, t.levels = 2, t.layers = 1, t.format = 0x25;
    t.target = 1, t.size = 4096, t.layer_size = 4096;
    CgImage s = t;   // the level's source: 8x8, one level
    s.addr = A((2 << 20) + 8192), s.width = 8, s.height = 8, s.levels = 1;
    memset(mem + (2 << 20), 0x11, 4096);
    memset(mem + (2 << 20) + 8192, 0x22, 4096);
    dirty = 1;
    r.start();
    CgRecCopyImage *k = r.put<CgRecCopyImage>(CG_REC_COPY_I2I);   // the old mip, on the GPU, into level 1
    k->src = s, k->dst = t, k->sv = whole(), k->dv = whole(), k->dv.base_level = 1;
    k->sr = CgRegion{0, 0, 0, 8, 8, 1}, k->dr = CgRegion{0, 0, 0, 8, 8, 1};
    submit(c);
    memset(mem + (2 << 20), 0x33, 4096);   // the new top level by the CPU (its page holds level 1's bytes too)
    dirty = 1;
    r.start();   // the top level used (copied into the linear image): uploaded first
    k = r.put<CgRecCopyImage>(CG_REC_COPY_I2I);
    k->src = t, k->dst = image(), k->sv = whole(), k->dv = whole();
    k->sr = CgRegion{0, 0, 0, 16, 16, 1}, k->dr = CgRegion{0, 0, 0, 16, 16, 1};
    submit(c);
    static uint8_t px[64 * 64 * 4];
    CgImage li = image();
    CgView v = whole();
    CgRegion rg = {0, 0, 0, 16, 16, 1};
    T_CHECK(cg_core_read_image(c, &li, &v, &rg, px, 64, 16 * 64));
    T_EQ_U64(px[0], 0x33);
    T_EQ_U64(px[16 * 64 - 1], 0x33);
    v.base_level = 1;
    rg = CgRegion{0, 0, 0, 8, 8, 1};
    T_CHECK(cg_core_read_image(c, &t, &v, &rg, px, 32, 8 * 32));
    T_EQ_U64(px[0], 0x22);
    T_EQ_U64(px[8 * 32 - 1], 0x22);
    cg_core_destroy(c);
    memset(mem, 0, MEM_BYTES);
}

// ASTC re-encoded as BC (the policy's large textures; astc_all lowers the finer blocks' threshold to 2 MB) and the
// disk cache: a 1024x1024 4x4-block texture of four void-extent quadrants, copied into the RGBA8 image and read back;
// the second core finds every level in the cache and draws the same.
static uint8_t astc_px[2][64 * 64 * 4];
void astc_bc(int pass, const char *cache) {
    memset(mem, 0, MEM_BYTES);
    dirty = 1;
    CgCoreConfig cfg;
    memset(&cfg, 0, sizeof cfg);
    cfg.device = CG_DEVICE_VULKAN, cfg.astc = 3, cfg.astc_all = 1, cfg.cache_dir = cache;
    CgCoreHost hst = {nullptr, written, quiet};
    const char *why = "";
    CgCore *c = cg_core_create(&cfg, &hst, &why);
    T_CHECK(c != nullptr);
    if (!c) return;
    cg_core_pool_add(c, A(0), MEM_BYTES, 1);
    CgImage t;
    memset(&t, 0, sizeof t);
    t.addr = A(2 << 20), t.width = 1024, t.height = 1024, t.depth = 1, t.levels = 1, t.layers = 1, t.format = 0x79;
    t.target = 1, t.tile_h = 4, t.size = 1 << 20, t.layer_size = 1 << 20;   // 256x256 blocks of 16 bytes, block-linear
    static uint8_t blocks[256 * 256][16];
    const uint16_t q[4][4] = {{0xffff, 0x8000, 0, 0xffff}, {0, 0xffff, 0, 0xffff}, {0, 0, 0xffff, 0xffff}, {0x4040, 0x4040, 0x4040, 0xffff}};
    for (int by = 0; by < 256; by++)
        for (int bx = 0; bx < 256; bx++) {
            static const uint8_t head[8] = {0xfc, 0xfd, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff};
            memcpy(blocks[by * 256 + bx], head, 8), memcpy(blocks[by * 256 + bx] + 8, q[(by >= 128) * 2 + (bx >= 128)], 8);
        }
    CgView v = whole();
    CgRegion all = {0, 0, 0, 1024, 1024, 1};
    T_CHECK(cg_image_write_texels((uint8_t *)(uintptr_t)t.addr, &t, &v, &all, &blocks[0][0], 256 * 16, 256 * 256 * 16));
    cg_core_written(c, t.addr, t.size);
    dirty = 1;
    r.start();
    CgRecCopyImage *k = r.put<CgRecCopyImage>(CG_REC_COPY_I2I);
    k->src = t, k->dst = image(), k->sv = whole(), k->dv = whole();
    k->sr = CgRegion{0, 0, 0, 1024, 1024, 1}, k->dr = CgRegion{0, 0, 0, 64, 64, 1};   // scaled down: each quadrant 32x32
    submit(c);
    CgCoreFrameStats last;
    cg_core_stats(c, &last, nullptr);
    T_EQ_U64(last.astc_bc_uploads, 1);
    T_EQ_U64(last.astc_cache_hits, pass ? 1 : 0);
    T_EQ_U64(last.astc_cache_misses, pass ? 0 : 1);
    CgImage i = image();
    CgRegion rg = {0, 0, 0, 64, 64, 1};
    T_CHECK(cg_core_read_image(c, &i, &v, &rg, astc_px[pass], 256, sizeof astc_px[pass]));
    const uint8_t want[4][4] = {{255, 128, 0, 255}, {0, 255, 0, 255}, {0, 0, 255, 255}, {64, 64, 64, 255}};
    for (int b = 0; b < 4; b++) {
        const uint8_t *p = astc_px[pass] + (uint64_t)((b >> 1) * 32 + 16) * 256 + (uint64_t)((b & 1) * 32 + 16) * 4;
        for (int ch = 0; ch < 4; ch++) T_CHECK(p[ch] + 3 >= want[b][ch] && p[ch] <= want[b][ch] + 3);
    }
    if (pass) T_CHECK(memcmp(astc_px[0], astc_px[1], sizeof astc_px[0]) == 0);
    cg_core_destroy(c);
}

}   // namespace

namespace {

// ---- geometry stages, natively and through the emulation (gfx/shader/README.md, "Geometry emulation")
// Hand-assembled NVN 2 stages, encoded as gfx/tests/t_gpu_ampere_gfx.cpp encodes them (its Insn, Sph, make_stage)
struct Insn { uint64_t lo, hi; };
const uint64_t G7 = 7ull << 12, RZ = 255;
Insn ald(uint64_t rd, uint64_t addr, uint64_t count, uint64_t vtx = RZ) {
    return {0x321 | G7 | rd << 16 | RZ << 24 | vtx << 32 | addr << 40, (count - 1) << 10};
}
Insn ast(uint64_t addr, uint64_t rb, uint64_t count) { return {0x322 | G7 | RZ << 24 | rb << 32 | addr << 40, RZ | (count - 1) << 10}; }
Insn ipa(uint64_t rd, uint64_t addr) { return {0x326 | G7 | rd << 16 | RZ << 24 | RZ << 32, addr / 4 | 1ull << 14}; }   // constant
Insn mov_imm(uint64_t rd, float f) {
    uint32_t imm;
    memcpy(&imm, &f, 4);
    return {0x802 | G7 | rd << 16 | (uint64_t)imm << 32, 0xfull << 8};
}
Insn mov_int(uint64_t rd, uint32_t imm) { return {0x802 | G7 | rd << 16 | (uint64_t)imm << 32, 0xfull << 8}; }
Insn out(uint64_t mode) { return {0x924 | G7 | RZ << 16 | RZ << 24, mode << 14}; }   // OUT RZ, RZ: 1 EMIT, 2 CUT
struct Stage { std::vector<uint8_t> ctl, code; };
Stage make_stage(uint32_t stage, const uint8_t *sph, std::vector<Insn> insns) {
    Stage s;
    s.ctl.assign(CG_SHADER_CONTROL_SIZE, 0);
    s.code.assign(sph, sph + 0x80);
    insns.push_back({0x94d | G7, 7ull << 23});                                // EXIT
    insns.push_back({0x947 | G7 | 0xfffffffffff0ull << 32, 0x0383ffffull});   // BRA self
    for (const Insn &i : insns) {
        uint8_t b[16];
        memcpy(b, &i.lo, 8), memcpy(b + 8, &i.hi, 8);
        s.code.insert(s.code.end(), b, b + 16);
    }
    auto put32 = [&](uint32_t at, uint32_t v) { memcpy(s.ctl.data() + at, &v, 4); };
    put32(0, 0x98761234), put32(4, 0xc9);
    put32(0x38, (uint32_t)s.code.size()), put32(0x40, (uint32_t)s.code.size()), put32(0x44, (uint32_t)s.code.size());
    const uint16_t st = (uint16_t)stage;
    memcpy(s.ctl.data() + 0x56, &st, 2);
    return s;
}
struct Sph {   // program headers (Eden's program_header.h)
    uint8_t b[0x80] = {};
    explicit Sph(uint32_t stage) {
        static const uint32_t kType[] = {1, 5, 4, 2, 3};
        const uint32_t w0 = (stage == CG_SHADER_FRAGMENT ? 2u : 1u) | 3u << 5 | kType[stage] << 10;
        memcpy(b, &w0, 4);
    }
    void word(uint32_t i, uint32_t v) { memcpy(b + 4 * i, &v, 4); }
    void vtg_in(uint32_t i) { b[0x18 + i / 2] |= (uint8_t)(0xf << (i % 2 * 4)); }
    void vtg_out(uint32_t i) { b[0x36 + i / 2] |= (uint8_t)(0xf << (i % 2 * 4)); }
    void vtg_pos_in() { b[0x17] |= 0xf0; }
    void vtg_pos_out() { b[0x35] |= 0xf0; }
};

// An NVN 2 compute stage (no program header): its c0 layout counts (+0xb2 storage entries, +0xba the layout's end)
Stage make_compute(std::vector<Insn> insns, uint8_t ssbos) {
    Stage s;
    s.ctl.assign(CG_SHADER_CONTROL_SIZE, 0);
    insns.push_back({0x94d | G7, 7ull << 23});                                // EXIT
    insns.push_back({0x947 | G7 | 0xfffffffffff0ull << 32, 0x0383ffffull});   // BRA self
    for (const Insn &i : insns) {
        uint8_t b[16];
        memcpy(b, &i.lo, 8), memcpy(b + 8, &i.hi, 8);
        s.code.insert(s.code.end(), b, b + 16);
    }
    auto put32 = [&](uint32_t at, uint32_t v) { memcpy(s.ctl.data() + at, &v, 4); };
    put32(0, 0x98761234), put32(4, 0xc9);
    put32(0x38, (uint32_t)s.code.size()), put32(0x40, (uint32_t)s.code.size()), put32(0x44, (uint32_t)s.code.size());
    const uint16_t st = CG_SHADER_COMPUTE, end = (uint16_t)(0x10 + 16 * ssbos);
    memcpy(s.ctl.data() + 0x56, &st, 2);
    put32(0x58, 1), put32(0x5c, 1), put32(0x60, 1);   // workgroup 1 x 1 x 1
    s.ctl[0xb2] = ssbos;
    memcpy(s.ctl.data() + 0xba, &end, 2);
    return s;
}
Insn ldc(uint64_t rd, uint64_t bank, uint64_t off, int wide) {
    return {0xb82 | G7 | rd << 16 | RZ << 24 | off << 38 | bank << 54, (wide ? 5ull : 4ull) << 9};
}
Insn stg(uint64_t ra, uint64_t rs, uint64_t off) { return {0x386 | G7 | ra << 24 | rs << 32 | off << 40, 1ull << 8 | 4ull << 9}; }

// NVN 2 compute reads its workgroup counts at c0 + 4 (nxnative shaders.md "NVN2 compute reads its workgroup counts at
// c0 + 4"): a stage stores c0 + 4, + 8 and + 12 through its storage entry (c0 + 0x10). A direct dispatch's come with the
// inline bank; an indirect dispatch's are copied there by the GPU from its arguments (CgRecDispatch.ind_c0), which a
// copy earlier in the same batch wrote
void nvn2_dispatch_counts_test(bool bounds) {
    memset(mem, 0, MEM_BYTES);
    dirty = 1;
    CgCoreConfig cfg;
    memset(&cfg, 0, sizeof cfg);
    cfg.device = CG_DEVICE_VULKAN, cfg.sync_pipelines = 1;
    CgCoreHost hst = {nullptr, written, quiet};
    const char *why = "";
    CgCore *c = cg_core_create(&cfg, &hst, &why);
    if (!c) return;
    cg_core_pool_add(c, A(0), MEM_BYTES, 1);
    Stage cs = make_compute({ldc(0, 0, 0x4, 0), ldc(1, 0, 0x8, 0), ldc(2, 0, 0xc, 0), ldc(4, 0, 0x10, 1), stg(4, 0, 0),
                             stg(4, 1, 4), stg(4, 2, 8)},
                            1);
    CgStageCode sc = {CG_STAGE_CS, cs.ctl.data(), cs.code.data(), (uint32_t)cs.code.size(), (uint32_t)cs.ctl.size()};
    const uint32_t prog = cg_core_program(c, &sc, 1);
    const uint64_t OUT = 3 << 20, IND_SRC = OUT + 4096, IND = OUT + 8192;
    const uint32_t ind[3] = {2, 3, 4};
    memcpy(mem + IND_SRC, ind, sizeof ind);
    dirty = 1;
    for (int mode = 0; mode < (bounds ? 3 : 2); mode++) {
        const bool indirect = mode == 1, short_range = mode == 2;
        memset(mem + OUT, 0xee, 16), memset(mem + OUT + 0x800, 0xee, 16);
        dirty = 1;
        cg_core_written(c, A(OUT), 0x810);
        r.start();
        CgRecProgram *pr = r.put<CgRecProgram>(CG_REC_PROGRAM);
        pr->program = prog, pr->stages = CG_PROGRAM_COMPUTE;
        if (indirect) {   // (the arguments written by the GPU in the same batch)
            CgRecCopyBuf *cp = r.put<CgRecCopyBuf>(CG_REC_COPY_BUF);
            cp->src = A(IND_SRC), cp->dst = A(IND), cp->size = sizeof ind;
        }
        CgRecConst *k = r.put<CgRecConst>(CG_REC_CONST, 0x20);
        k->stage = CG_STAGE_CS, k->bank = 0, k->size = 0x20;
        uint8_t *b = (uint8_t *)(k + 1);
        memset(b, 0, 0x20);
        const uint32_t direct[3] = {5, 6, 7};
        if (!indirect) memcpy(b + 4, direct, 12);
        const uint64_t out = A(OUT);
        const uint32_t out_size = short_range ? 8 : 16;
        memcpy(b + 0x10, &out, 8), memcpy(b + 0x18, &out_size, 4);
        CgRecDispatch *d = r.put<CgRecDispatch>(CG_REC_DISPATCH);
        if (indirect) d->ind = A(IND), d->ind_c0 = 4;
        else d->x = d->y = d->z = 1;
        CgRecCopyBuf *back = r.put<CgRecCopyBuf>(CG_REC_COPY_BUF);   // (a copy's bytes come back in every memory mode)
        back->src = A(OUT), back->dst = A(OUT + 0x800), back->size = 16;
        submit(c);
        uint32_t got[3];
        memcpy(got, mem + OUT + 0x800, sizeof got);
        printf("t_core_vk: nvn2_dispatch_counts (%s): %u %u %u\n", indirect ? "indirect" : short_range ? "short storage range" : "direct", got[0], got[1], got[2]);
        T_EQ_U64(got[0], indirect ? 2 : 5);
        T_EQ_U64(got[1], indirect ? 3 : 6);
        T_EQ_U64(got[2], indirect ? 4 : short_range ? 0xeeeeeeeeu : 7);
    }
    cg_core_destroy(c);
}

// A game barrier between two dispatches is one Vulkan barrier (the second dispatch's), not one of its own as well:
// three dispatches, a barrier only before the third, each storing its c0 + 4 word; the copy back after them
void dispatch_barrier_test() {
    memset(mem, 0, MEM_BYTES);
    dirty = 1;
    CgCoreConfig cfg;
    memset(&cfg, 0, sizeof cfg);
    cfg.device = CG_DEVICE_VULKAN, cfg.sync_pipelines = 1;
    CgCoreHost hst = {nullptr, written, quiet};
    const char *why = "";
    CgCore *c = cg_core_create(&cfg, &hst, &why);
    if (!c) return;
    cg_core_pool_add(c, A(0), MEM_BYTES, 1);
    Stage cs = make_compute({ldc(0, 0, 0x4, 0), ldc(4, 0, 0x10, 1), stg(4, 0, 0)}, 1);
    CgStageCode sc = {CG_STAGE_CS, cs.ctl.data(), cs.code.data(), (uint32_t)cs.code.size(), (uint32_t)cs.ctl.size()};
    const uint32_t prog = cg_core_program(c, &sc, 1);
    const uint64_t OUT = 3 << 20;
    memset(mem + OUT, 0xee, 0x810);
    dirty = 1;
    cg_core_written(c, A(OUT), 0x810);
    r.start();
    CgRecProgram *pr = r.put<CgRecProgram>(CG_REC_PROGRAM);
    pr->program = prog, pr->stages = CG_PROGRAM_COMPUTE;
    for (int i = 0; i < 3; i++) {
        if (i == 2) r.put<CgRecBarrier>(CG_REC_BARRIER)->bits = 1;
        CgRecConst *k = r.put<CgRecConst>(CG_REC_CONST, 0x20);
        k->stage = CG_STAGE_CS, k->bank = 0, k->size = 0x20;
        uint8_t *b = (uint8_t *)(k + 1);
        memset(b, 0, 0x20);
        const uint32_t v = 0x100 + (uint32_t)i, out_size = 4;
        const uint64_t out = A(OUT + 4 * (uint64_t)i);
        memcpy(b + 4, &v, 4), memcpy(b + 0x10, &out, 8), memcpy(b + 0x18, &out_size, 4);
        CgRecDispatch *d = r.put<CgRecDispatch>(CG_REC_DISPATCH);
        d->x = d->y = d->z = 1;
    }
    CgRecCopyBuf *back = r.put<CgRecCopyBuf>(CG_REC_COPY_BUF);
    back->src = A(OUT), back->dst = A(OUT + 0x800), back->size = 12;
    submit(c);
    CgCoreFrameStats last;
    cg_core_stats(c, &last, nullptr);
    uint32_t got[3];
    memcpy(got, mem + OUT + 0x800, sizeof got);
    printf("t_core_vk: dispatch_barrier: %#x %#x %#x, barriers %llu (%llu left out)\n", got[0], got[1], got[2],
           (unsigned long long)last.barriers, (unsigned long long)last.barriers_saved);
    T_EQ_U64(got[0], 0x100);
    T_EQ_U64(got[1], 0x101);
    T_EQ_U64(got[2], 0x102);
    // given: before the first dispatch, the game's (before the third), after the third (the copy waits for it); left
    // out: between the first two, the game's own, the copy's (it meets no pending transfer)
    T_EQ_U64(last.barriers, 3);
    T_EQ_U64(last.barriers_saved, 3);
    cg_core_destroy(c);
}

// Replay into two fake set copies. A driver callback observes the grouped writes and the final contents.
struct PoolReplayProbe {
    uint64_t values[2][CG_SHADER_POOL_BINDINGS][cg::Vk::POOL_VALUE_PAGE + 2] = {};
    unsigned writes = 0, elements = 0;
};
PoolReplayProbe *pool_probe;

VKAPI_ATTR void VKAPI_CALL pool_replay_update(VkDevice, uint32_t n, const VkWriteDescriptorSet *w,
                                             uint32_t, const VkCopyDescriptorSet *) {
    pool_probe->writes += n;
    for (uint32_t k = 0; k < n; k++) {
        const auto &x = w[k];
        const size_t copy = (uintptr_t)x.dstSet - 1;
        pool_probe->elements += x.descriptorCount;
        for (uint32_t j = 0; j < x.descriptorCount; j++) {
            auto &value = pool_probe->values[copy][x.dstBinding][x.dstArrayElement + j];
            value = x.pTexelBufferView ? (uintptr_t)x.pTexelBufferView[j] :
                    x.descriptorType == VK_DESCRIPTOR_TYPE_SAMPLER ? (uintptr_t)x.pImageInfo[j].sampler :
                    (uintptr_t)x.pImageInfo[j].imageView;
        }
    }
}

void pool_mru_idle_test() {
    std::vector<cg::Vk::PoolSet> sets(8);
    sets[0].applied = 10, sets[0].fence = 4;
    sets[1].applied = 6, sets[1].fence = 1;
    sets[2].applied = 9, sets[2].fence = 3;
    sets[3].applied = 9, sets[3].fence = 2;
    sets[4].applied = 11, sets[4].fence = 5;
    T_EQ_U64(cg::vk_pool_update_copy(sets, 0, 0, 4), 0);
    T_EQ_U64(cg::vk_pool_update_copy(sets, 4, 0, 3), 3);
    T_EQ_U64(cg::vk_pool_update_copy(sets, 0, 4, 4), 3);
    sets[3].fence = 6, sets[3].applied = 12;
    T_EQ_U64(cg::vk_pool_update_copy(sets, 3, 6, 3), 2);
    sets[2].fence = 6, sets[2].applied = 13;
    T_EQ_U64(cg::vk_pool_update_copy(sets, 2, 6, 3), 1);
    for (uint32_t i = 0; i < sets.size(); ++i) sets[i].fence = 10 + i;
    T_EQ_U64(cg::vk_pool_update_copy(sets, 6, 0, 9), 0);
    for (auto &set : sets) set.fence = 20;
    T_EQ_U64(cg::vk_pool_update_copy(sets, 6, 20, 19), 7);
}

void pool_replay_test() {
    const char *switch_value = getenv("CG_VK_POOL_REPLAY_DELTA");
    const bool delta = !switch_value || atoi(switch_value);
    const uint32_t image = CG_SHADER_POOL_SAMPLED, texel = CG_SHADER_POOL_TEXEL;
    auto v = std::make_unique<cg::Vk>();
    v->pool_sets.resize(2);
    PoolReplayProbe probe;
    for (unsigned i = 0; i < 2; i++) {
        v->pool_sets[i].set = (VkDescriptorSet)(uintptr_t)(i + 1);
        for (unsigned slot = 0; slot < 4; slot++) {
            probe.values[i][image][slot] = 11;
            probe.values[i][texel][slot] = 21;
        }
    }
    v->pool_defaults[image] = {11, 0};
    v->pool_defaults[texel] = {21, 0};
    pool_probe = &probe;
    const auto saved_update = cg::vkUpdateDescriptorSets;
    cg::vkUpdateDescriptorSets = pool_replay_update;
    auto img = [&](unsigned slot, uintptr_t handle, uint64_t serial) {
        cg::pool_append(v.get(), {image, slot, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                               (VkImageView)handle, VK_NULL_HANDLE, VK_NULL_HANDLE, serial});
    };
    auto buf = [&](unsigned slot, uintptr_t handle, uint64_t serial) {
        cg::pool_append(v.get(), {texel, slot, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
                               VK_NULL_HANDLE, VK_NULL_HANDLE, (VkBufferView)handle, serial});
    };
    img(1, 12, 1), img(2, 13, 2), img(3, 11, 0);
    cg::pool_apply(v.get(), 0);
    T_EQ_U64(probe.writes, delta ? 1 : 3);
    T_EQ_U64(probe.elements, delta ? 2 : 3);
    T_EQ_U64(probe.values[0][image][1], 12);
    T_EQ_U64(probe.values[0][image][2], 13);
    T_EQ_U64(probe.values[1][image][1], 11);

    probe.writes = probe.elements = 0;
    img(1, 11, 0), img(2, 11, 0);   // unregister both images
    img(1, 12, 3);                 // re-register with a recycled handle
    buf(2, 22, 4);                 // the second slot switches to a buffer texture
    cg::pool_apply(v.get(), 0);
    T_EQ_U64(probe.elements, 3);
    T_EQ_U64(probe.values[0][image][2], 11);
    T_EQ_U64(probe.values[0][texel][2], 22);

    probe.writes = probe.elements = 0;
    cg::pool_apply(v.get(), 1);     // missed both applications and must ignore the superseded views
    T_EQ_U64(probe.elements, delta ? 2 : 4);
    T_EQ_U64(probe.values[1][image][1], 12);
    T_EQ_U64(probe.values[1][image][2], 11);
    T_EQ_U64(probe.values[1][texel][2], 22);
    T_EQ_U64(v->pool_log_head, v->pool_log.size());
    T_EQ_U64(v->pool_log_base, 7);
    // Keep a suffix while dropping a short prefix, then compact a long prefix with that suffix still live.
    img(0, 14, 5);
    T_CHECK(cg::pool_apply(v.get(), 0) && cg::pool_apply(v.get(), 1));
    T_EQ_U64(v->pool_log_head, 8);
    for (uint64_t serial = 6; serial < 1030; ++serial) img(0, 14, serial);
    img(0, 11, 0);
    probe.writes = probe.elements = 0;
    T_CHECK(cg::pool_apply(v.get(), 0));
    T_EQ_U64(probe.elements, 1);
    T_EQ_U64(probe.values[0][image][0], 11);
    img(0, 15, 1030);
    T_CHECK(cg::pool_apply(v.get(), 1));
    T_EQ_U64(probe.values[1][image][0], 15);
    T_EQ_U64(v->pool_log_head, 0);
    T_EQ_U64(v->pool_log.size(), 1);
    T_CHECK(cg::pool_apply(v.get(), 0));
    T_EQ_U64(probe.values[0][image][0], 15);
    T_EQ_U64(v->pool_log_head, 1);
    for (uint64_t serial = 0; serial <= (1u << 18); ++serial) img(0, 16, 1031 + serial);
    const uint64_t end = v->pool_log_base + v->pool_log.size() - v->pool_log_head;
    T_CHECK(cg::pool_apply(v.get(), 0));
    T_EQ_U64(v->pool_sets[0].applied, end);
    T_EQ_U64(v->pool_sets[1].applied, end);
    T_EQ_U64(v->pool_log_base, end);
    T_EQ_U64(v->pool_log_head, 0);
    T_CHECK(v->pool_log.empty());
    T_EQ_U64(probe.values[0][image][0], 16);
    T_EQ_U64(probe.values[1][image][0], 16);
    const uint32_t sampler = CG_SHADER_POOL_SAMPLERS;
    v->pool_defaults[sampler] = {31, 0};
    auto samp = [&](uintptr_t handle) {
        cg::pool_append(v.get(), {sampler, 1, VK_DESCRIPTOR_TYPE_SAMPLER, VK_NULL_HANDLE,
                                 (VkSampler)handle, VK_NULL_HANDLE, 0});
    };
    samp(32);
    buf(2, 21, 0);
    img(0, 16, 1040 + (1u << 18));   // Same view handle, new serial.
    probe.elements = 0;
    T_CHECK(cg::pool_apply(v.get(), 0));
    T_EQ_U64(probe.elements, 3);
    T_EQ_U64(probe.values[0][sampler][1], 32);
    T_EQ_U64(probe.values[0][texel][2], 21);
    samp(31);
    probe.values[1][sampler][1] = 31;
    T_CHECK(cg::pool_apply(v.get(), 0) && cg::pool_apply(v.get(), 1));
    T_EQ_U64(probe.values[0][sampler][1], 31);
    T_EQ_U64(probe.values[1][sampler][1], 31);
    T_EQ_U64(probe.values[1][texel][2], 21);
    const unsigned edge = cg::Vk::POOL_VALUE_PAGE - 1;
    for (unsigned copy = 0; copy < 2; ++copy) {
        for (unsigned i = 0; i < 3; ++i) {
            const unsigned slot = copy ? 2 - i : i;
            img(edge + slot, 41 + slot, 1);
        }
        probe.writes = probe.elements = 0;
        T_CHECK(cg::pool_apply(v.get(), copy));
        T_EQ_U64(probe.writes, delta ? 1 : 3);
        T_EQ_U64(probe.elements, 3);
        for (unsigned slot = 0; slot < 3; ++slot) T_EQ_U64(probe.values[copy][image][edge + slot], 41 + slot);
    }
    img(edge, 41, 1), img(edge + 2, 43, 1);
    for (unsigned copy = 0; copy < 2; ++copy) {
        probe.writes = probe.elements = 0;
        T_CHECK(cg::pool_apply(v.get(), copy));
        T_EQ_U64(probe.elements, delta ? 0 : (copy ? 2 : 3));
    }
    cg::vkUpdateDescriptorSets = saved_update;
    pool_probe = nullptr;
}

void shader_written_storage_descriptor_test() {
    memset(mem, 0, MEM_BYTES);
    dirty = 1;
    CgCoreConfig cfg{};
    cfg.device = CG_DEVICE_VULKAN, cfg.sync_pipelines = 1, cfg.mem_mode = CG_MEM_MIRROR;
    CgCoreHost host = {nullptr, written, quiet};
    const char *why = "";
    CgCore *c = cg_core_create(&cfg, &host, &why);
    if (!c) return;
    cg_core_pool_add(c, A(0), MEM_BYTES, 1);
    const uint64_t descriptors[] = {4096, 8192}, outputs[] = {12288, 16384}, readback = 20480, redirected = 24576;
    const uint32_t value = 0x234567;
    for (unsigned i = 0; i < 2; ++i) {
        const uint64_t addr = A(outputs[i]);
        const uint32_t size = 4;
        memcpy(mem + descriptors[i], &addr, 8);
        memcpy(mem + descriptors[i] + 8, &size, 4);
    }
    auto program = [&](uint32_t bank, uint32_t offset, uint32_t word) {
        Stage cs = make_compute({mov_int(0, word), ldc(4, bank, offset, 1), stg(4, 0, 0)}, bank == 0);
        CgStageCode code = {CG_STAGE_CS, cs.ctl.data(), cs.code.data(), (uint32_t)cs.code.size(), (uint32_t)cs.ctl.size()};
        return cg_core_program(c, &code, 1);
    };
    const uint64_t target = A(redirected);
    Stage cs = make_compute({ldc(4, 0, 0x10, 1), mov_int(0, (uint32_t)target), stg(4, 0, 0),
                             mov_int(0, (uint32_t)(target >> 32)), stg(4, 0, 4)}, 1);
    const CgStageCode code{CG_STAGE_CS, cs.ctl.data(), cs.code.data(), (uint32_t)cs.code.size(), (uint32_t)cs.ctl.size()};
    const uint32_t producer = cg_core_program(c, &code, 1), consumer = program(3, 0, value);
    auto bind = [&](uint32_t id) {
        auto *pr = r.put<CgRecProgram>(CG_REC_PROGRAM);
        pr->program = id, pr->stages = CG_PROGRAM_COMPUTE;
    };
    auto dispatch = [&] {
        auto *d = r.put<CgRecDispatch>(CG_REC_DISPATCH);
        d->x = d->y = d->z = 1;
    };
    r.start();
    bind(producer);
    auto *k = r.put<CgRecConst>(CG_REC_CONST, 0x20);
    k->stage = CG_STAGE_CS, k->bank = 0, k->size = 0x20;
    auto *bank = (uint8_t *)(k + 1);
    memset(bank, 0, 0x20);
    const uint64_t dst = A(descriptors[0]);
    const uint32_t size = 4;
    memcpy(bank + 0x10, &dst, 8), memcpy(bank + 0x18, &size, 4);
    dispatch();
    bind(consumer);
    for (uint64_t descriptor : descriptors) {
        auto *ubo = r.put<CgRecBuf>(CG_REC_UBO);
        ubo->stage = CG_STAGE_CS, ubo->index = 0, ubo->r = {A(descriptor), 16};
        dispatch();
    }
    const uint64_t sources[] = {redirected, outputs[0], outputs[1]};
    for (unsigned i = 0; i < 3; ++i) {
        auto *copy = r.put<CgRecCopyBuf>(CG_REC_COPY_BUF);
        copy->src = A(sources[i]), copy->dst = A(readback + 4 * i), copy->size = 4;
    }
    submit(c);
    uint32_t got[3];
    memcpy(got, mem + readback, sizeof got);
    T_EQ_U64(got[0], value);   // The consumer used the descriptor written by the GPU.
    T_EQ_U64(got[1], 0);       // The stale guest descriptor's target was untouched.
    T_EQ_U64(got[2], value);   // The disjoint descriptor still worked.
    cg_core_destroy(c);
}

// The first draw changes a storage descriptor without changing the program or UBO bindings.
void mirror_draw_descriptor_overwrite_test() {
    memset(mem, 0, MEM_BYTES);
    dirty = 1;
    CgCoreConfig cfg{};
    cfg.device = CG_DEVICE_VULKAN, cfg.sync_pipelines = 1, cfg.mem_mode = CG_MEM_MIRROR;
    cfg.no_hoist = 1;
    const CgCoreHost host{nullptr, written, quiet};
    const char *why = "";
    CgCore *c = cg_core_create(&cfg, &host, &why);
    T_CHECK(c);
    if (!c) return;
    cg_core_pool_add(c, A(0), MEM_BYTES, 1);
    constexpr uint64_t desc = 4096, writer = 8192, first = 12288, second = 16384, result = 20480;
    constexpr uint32_t value = 0xabc123;
    const uint64_t guest_first = A(first), guest_desc = A(desc), guest_second = A(second);
    constexpr uint32_t size = 8;
    memcpy(mem + desc, &guest_first, 8);
    memcpy(mem + desc + 8, &size, 4);
    memcpy(mem + writer, &guest_desc, 8);
    memcpy(mem + writer + 8, &size, 4);
    Sph vh(CG_SHADER_VERTEX), fh(CG_SHADER_FRAGMENT);
    vh.vtg_in(0), vh.vtg_pos_out();
    fh.b[0x48] |= 0xf;
    Stage vs = make_stage(CG_SHADER_VERTEX, vh.b, {ald(0, 0x80, 4), ast(0x70, 0, 4)});
    Stage fs = make_stage(CG_SHADER_FRAGMENT, fh.b,
        {mov_int(0, value), ldc(4, 3, 0, 1), stg(4, 0, 0), ldc(6, 4, 0, 1),
         mov_int(0, uint32_t(guest_second)), stg(6, 0, 0), mov_int(0, uint32_t(guest_second >> 32)), stg(6, 0, 4)});
    const CgStageCode code[] = {
        {CG_STAGE_VS, vs.ctl.data(), vs.code.data(), (uint32_t)vs.code.size(), (uint32_t)vs.ctl.size()},
        {CG_STAGE_FS, fs.ctl.data(), fs.code.data(), (uint32_t)fs.code.size(), (uint32_t)fs.ctl.size()},
    };
    const uint32_t prog = cg_core_program(c, code, 2);
    const float verts[3][4] = {{-1, -1, 0, 1}, {3, -1, 0, 1}, {-1, 3, 0, 1}};
    memcpy(mem, verts, sizeof verts);
    r.start();
    targets();
    auto *viewport = r.put<CgRecViewports>(CG_REC_VIEWPORTS);
    viewport->first = 0, viewport->n = 1, viewport->v[0][2] = viewport->v[0][3] = 8;
    auto *scissor = r.put<CgRecScissors>(CG_REC_SCISSORS);
    scissor->first = 0, scissor->n = 1, scissor->r[0][2] = scissor->r[0][3] = 1;
    auto *va = r.put<CgRecVattr>(CG_REC_VATTR);
    va->first = 0, va->n = 1, va->a[0] = {0x2e, 0, 0};
    auto *stream = r.put<CgRecVstream>(CG_REC_VSTREAM);
    stream->first = 0, stream->n = 1, stream->stride[0] = 16;
    auto *vb = r.put<CgRecVbuf>(CG_REC_VBUF);
    vb->first = 0, vb->n = 1, vb->r[0] = {A(0), sizeof verts};
    auto *pr = r.put<CgRecProgram>(CG_REC_PROGRAM);
    pr->program = prog, pr->stages = 1 | 2;
    for (uint32_t i = 0; i < 2; ++i) {
        auto *ubo = r.put<CgRecBuf>(CG_REC_UBO);
        ubo->stage = CG_STAGE_FS, ubo->index = i, ubo->r = {A(i ? writer : desc), 16};
    }
    draw();
    draw();
    for (uint32_t i = 0; i < 2; ++i) {
        auto *copy = r.put<CgRecCopyBuf>(CG_REC_COPY_BUF);
        copy->src = A(i ? second : first), copy->dst = A(result + 4 * i), copy->size = 4;
    }
    submit(c);
    uint32_t got[2];
    memcpy(got, mem + result, sizeof got);
    T_EQ_U64(got[0], value);
    T_EQ_U64(got[1], value);
    cg_core_destroy(c);
}

// Bindless constant buffer reads (cx[UR][offset], LDC 0x582) through a plain GPU address (as the front end's c0
// entries hold) and through a handle in the hardware's layout ((address >> 4) | (size >> 4) << 45, as games build
// them): both read the buffer. The stage stores what it read through its storage entry
void bindless_cbuf_test() {
    memset(mem, 0, MEM_BYTES);
    dirty = 1;
    CgCoreConfig cfg;
    memset(&cfg, 0, sizeof cfg);
    cfg.device = CG_DEVICE_VULKAN, cfg.sync_pipelines = 1, cfg.guest_pages = 1;
    CgCoreHost hst = {nullptr, written, quiet};
    const char *why = "";
    CgCore *c = cg_core_create(&cfg, &hst, &why);
    if (!c) return;
    cg_core_pool_add(c, A(0), MEM_BYTES, 1);
    auto uldc64 = [](uint64_t urd, uint64_t off) -> Insn { return {0xab9 | G7 | urd << 16 | off << 38, 5ull << 9}; };
    auto ldcx = [](uint64_t rd, uint64_t ur, uint64_t off) -> Insn {
        return {0x582 | G7 | rd << 16 | ur << 24 | off << 38, RZ | 4ull << 9 | 1ull << 27};
    };
    Stage cs = make_compute({uldc64(4, 0x20), ldcx(0, 4, 4), uldc64(6, 0x28), ldcx(1, 6, 8), ldc(4, 0, 0x10, 1),
                             stg(4, 0, 0), stg(4, 1, 4)},
                            1);
    CgStageCode sc = {CG_STAGE_CS, cs.ctl.data(), cs.code.data(), (uint32_t)cs.code.size(), (uint32_t)cs.ctl.size()};
    const uint32_t prog = cg_core_program(c, &sc, 1);
    const uint64_t OUT = 3 << 20, SRC = OUT + 4096;
    const uint32_t src[4] = {0x10, 0x11, 0x12, 0x13};
    memcpy(mem + SRC, src, sizeof src);
    memset(mem + OUT, 0xee, 16);
    dirty = 1;
    r.start();
    CgRecProgram *pr = r.put<CgRecProgram>(CG_REC_PROGRAM);
    pr->program = prog, pr->stages = CG_PROGRAM_COMPUTE;
    CgRecConst *k = r.put<CgRecConst>(CG_REC_CONST, 0x30);
    k->stage = CG_STAGE_CS, k->bank = 0, k->size = 0x30;
    uint8_t *b = (uint8_t *)(k + 1);
    memset(b, 0, 0x30);
    const uint64_t out = A(OUT), plain = A(SRC), handle = A(SRC) >> 4 | (uint64_t)(sizeof src >> 4) << 45;
    const uint32_t out_size = 16;
    memcpy(b + 0x10, &out, 8), memcpy(b + 0x18, &out_size, 4);
    memcpy(b + 0x20, &plain, 8), memcpy(b + 0x28, &handle, 8);
    CgRecDispatch *d = r.put<CgRecDispatch>(CG_REC_DISPATCH);
    d->x = d->y = d->z = 1;
    CgRecCopyBuf *back = r.put<CgRecCopyBuf>(CG_REC_COPY_BUF);   // (a copy's bytes come back in every memory mode)
    back->src = A(OUT), back->dst = A(OUT + 0x800), back->size = 16;
    submit(c);
    uint32_t got[2];
    memcpy(got, mem + OUT + 0x800, sizeof got);
    printf("t_core_vk: bindless_cbuf: plain %#x, handle %#x\n", got[0], got[1]);
    T_EQ_U64(got[0], 0x11);
    T_EQ_U64(got[1], 0x12);
    cg_core_destroy(c);
}

// Two programs with the same vertex stage (position from attribute 0) and pixel stage (colour: generic 0, flat), each
// with a geometry stage: a point into a quad over the left half (1, 0.5, 0.25, 1); a triangle passed through (0, 1, 0, 1)
// drawn as an indexed triangle strip of two triangles over the right half (base vertex 1). out: the 64x64 picture; the
// emulation's counters into gs_draws; pipelines: the pipeline path where the device has shader objects. 0: not drawn (the device has neither geometry stages nor vertex stage stores)
// many: the point drawn many times instead (an indexed draw of that many index 0s), and the draws skipped into skipped
// batched: the draws made before their pass (CgCoreFrameStats.gs_batched) into it
uint64_t submit_nowait(CgCore *c);

uint64_t execute_records(cg::Backend *be, cg::Bindless &bindless, uint64_t fence, cg::Programs *programs = nullptr,
                         cg::Batch *stats = nullptr, bool profile_import = false,
                         VkResult expected = VK_SUCCESS, const cg::VirtMap *virt = nullptr, bool *deferred = nullptr);

enum class GeometryFailure { None, DescriptorStaging, IndexRecovery };

struct GeometryReopen {
    cg::Vk *device;
    GeometryFailure failure;
    PFN_vkCmdEndRendering end = cg::vkCmdEndRendering;
    PFN_vkBeginCommandBuffer begin = cg::vkBeginCommandBuffer;
    PFN_vkCmdBeginRendering render = cg::vkCmdBeginRendering;
    PFN_vkCmdPipelineBarrier2 barrier = cg::vkCmdPipelineBarrier2;
    PFN_vkCmdDraw draw = cg::vkCmdDraw;
    PFN_vkCmdCopyBuffer copy = cg::vkCmdCopyBuffer;
    bool armed = false, failed = false;
    unsigned draws = 0, recovery_copies = 0, recorded_after_failure = 0;
};
static GeometryReopen *geometry_reopen;

int geometry(int emulate, int pipelines, uint8_t *px, uint64_t *gs_draws, int standin_only = 0, uint64_t *standins = nullptr,
             int many = 0, uint64_t *skipped = nullptr, uint64_t *batched = nullptr, int import_indices = 0,
             GeometryFailure failure = GeometryFailure::None, bool cold_mirror = false) {
    const bool fail_reopen = failure != GeometryFailure::None;
    const bool fail_staging = failure == GeometryFailure::DescriptorStaging;
    memset(mem, 0, MEM_BYTES);
    dirty = 1;
    CgCoreConfig cfg;
    memset(&cfg, 0, sizeof cfg);
    cfg.device = CG_DEVICE_VULKAN, cfg.sync_pipelines = 1, cfg.geometry_emulation = emulate, cfg.pipelines = pipelines;
    cfg.standin_only = standin_only;
    const bool shader_indices = import_indices == 4;
    const bool dropped_readback = import_indices == 5, texel_indices = import_indices == 6;
    const bool direct_backend = dropped_readback || texel_indices || fail_reopen || cold_mirror;
    // 7: disjoint in the same pool. 8: strict overlap. 9/10: different pool (strict/ordinary).
    const bool strict_indices = import_indices == 8 || import_indices == 9;
    const bool other_pool = import_indices == 9 || import_indices == 10;
    const bool disjoint = import_indices == 7 || other_pool;
    const bool copy_indices = import_indices >= 3 && import_indices <= 6;
    if (import_indices || direct_backend)
        cfg.mem_mode = shader_indices || direct_backend ? CG_MEM_MIRROR : CG_MEM_IMPORT, cfg.mem_no_placed = 1;
    if (strict_indices) cfg.mem_mode = CG_MEM_IMPORT_STRICT;
    const uint64_t VB = 3 << 20, IB = VB + (import_indices ? 65536 : 4096);
    CgCoreHost hst = {nullptr, written, quiet};
    const char *why = "";
    CgCore *c = direct_backend ? nullptr : cg_core_create(&cfg, &hst, &why);
    cg::Backend *be = direct_backend ? cg::vk_backend_new(&cfg, &hst, &why) : nullptr;
    if (!c && !be) return 0;
    auto *vk = be ? static_cast<cg::Vk *>(be->self) : nullptr;
    cg::Programs *programs = nullptr;
    cg::Bindless bindless;
    uint64_t fence = 0;
    if (be) {
        cg::ProgramsConfig pc{};
        pc.sync = pc.emulate_geometry = 1;
        pc.build = be->program_build, pc.release = be->program_release, pc.be_self = vk;
        programs = cg::programs_new(pc);
        if (cold_mirror) cg::programs_stop(programs);   // Require the synchronous batch to build the programs.
        be->set_programs(vk, programs);
    }
    auto add_pool = [&](uint64_t addr, uint64_t size, uint32_t flags) {
        if (be) be->pool_add(vk, addr, size, flags, nullptr);
        else cg_core_pool_add_flags(c, addr, size, flags);
    };
    auto add_program = [&](const CgStageCode *code, int count) {
        if (!be) return cg_core_program(c, code, count);
        const uint32_t id = cg::programs_add(programs, code, count);
        T_CHECK(cg::programs_ready(programs, cg::programs_get(programs, id), !cold_mirror) == !cold_mirror);
        return id;
    };
    if (import_indices) {
        add_pool(A(0), VB, CG_POOL_CPU_VISIBLE | CG_POOL_TEXTURE_ONLY);
        add_pool(A(VB), IB - VB, CG_POOL_CPU_VISIBLE);
        add_pool(A(IB), 65536, CG_POOL_CPU_VISIBLE | (copy_indices ? CG_POOL_TEXTURE_ONLY : 0));
        if (!copy_indices) {
            CgCoreMemInfo memory{};
            cg_core_mem_info(c, &memory);
            if (memory.pools_imported != 2) {
                cg_core_destroy(c);
                return 0;
            }
        }
    } else {
        add_pool(A(0), MEM_BYTES, CG_POOL_CPU_VISIBLE);
    }
    Sph vh(CG_SHADER_VERTEX);
    vh.vtg_in(0), vh.vtg_pos_out();
    Stage vs = make_stage(CG_SHADER_VERTEX, vh.b, {ald(0, 0x80, 4), ast(0x70, 0, 4)});
    Sph ph(CG_SHADER_FRAGMENT);
    ph.b[0x18] = 0x55, ph.b[0x48] |= 0xf;   // generic 0 constant; target 0
    Stage fs = make_stage(CG_SHADER_FRAGMENT, ph.b, {ipa(0, 0x80), ipa(1, 0x84), ipa(2, 0x88), ipa(3, 0x8c)});
    auto emit = [](std::vector<Insn> &k, float x, float y) {
        k.insert(k.end(), {mov_imm(20, x), mov_imm(21, y), mov_imm(22, 0), mov_imm(23, 1), ast(0x70, 20, 4), ast(0x80, 24, 4), out(1)});
    };
    Sph g1(CG_SHADER_GEOMETRY);
    g1.vtg_pos_in(), g1.vtg_out(0), g1.vtg_pos_out(), g1.word(3, 7u << 24), g1.word(4, 4);   // a triangle strip, 4 at most
    std::vector<Insn> k1 = {mov_imm(24, 1), mov_imm(25, 0.5f), mov_imm(26, 0.25f), mov_imm(27, 1)};
    if (fail_staging) k1.push_back(ldc(27, 0, 0, 0));
    for (auto q : {std::pair<float, float>{-1, -1}, {0, -1}, {-1, 1}, {0, 1}}) emit(k1, q.first, q.second);
    k1.push_back(out(2));
    Sph g2(CG_SHADER_GEOMETRY);
    g2.vtg_pos_in(), g2.vtg_out(0), g2.vtg_pos_out(), g2.word(3, 7u << 24), g2.word(4, 3);
    std::vector<Insn> k2 = {mov_imm(24, 0), mov_imm(25, 1), mov_imm(26, 0), mov_imm(27, 1)};
    for (uint32_t v = 0; v < 3; v++)
        k2.insert(k2.end(), {mov_int(16, v), ald(20, 0x70, 4, 16), ast(0x70, 20, 4), ast(0x80, 24, 4), out(1)});
    k2.push_back(out(2));
    Stage gs1 = make_stage(CG_SHADER_GEOMETRY, g1.b, k1), gs2 = make_stage(CG_SHADER_GEOMETRY, g2.b, k2);
    uint32_t prog[2];
    for (int i = 0; i < 2; i++) {
        const Stage &g = i ? gs2 : gs1;
        CgStageCode sc[3] = {{CG_STAGE_VS, vs.ctl.data(), vs.code.data(), (uint32_t)vs.code.size(), (uint32_t)vs.ctl.size()},
                             {CG_STAGE_GS, g.ctl.data(), g.code.data(), (uint32_t)g.code.size(), (uint32_t)g.ctl.size()},
                             {CG_STAGE_FS, fs.ctl.data(), fs.code.data(), (uint32_t)fs.code.size(), (uint32_t)fs.ctl.size()}};
        prog[i] = add_program(sc, 3);
    }
    // vertex 0: the point; 1-4: the strip over the right half; indices 0-3 (u16) with base vertex 1
    const float vtx[5][4] = {{0, 0, 0, 1}, {0, -1, 0, 1}, {1, -1, 0, 1}, {0, 1, 0, 1}, {1, 1, 0, 1}};
    memcpy(mem + VB, vtx, sizeof vtx);
    const uint16_t idx[4] = {0, 1, 2, 3};
    if (!import_indices || disjoint) memcpy(mem + IB, idx, sizeof idx);
    const uint64_t index = IB + (texel_indices ? 4096 : 0);
    if (shader_indices || texel_indices) memcpy(mem + index + 4, idx + 2, 4);
    if (dropped_readback) memcpy(mem + IB + 4096, idx, sizeof idx);
    const uint64_t IB0 = IB + 1024;   // (many index 0s: zeros already)
    dirty = 1;
    r.start();
    if (shader_indices) {
        Stage cs = make_compute({mov_int(0, 0x00010000), ldc(4, 0, 0x10, 1), stg(4, 0, 0)}, 1);
        CgStageCode sc = {CG_STAGE_CS, cs.ctl.data(), cs.code.data(), (uint32_t)cs.code.size(), (uint32_t)cs.ctl.size()};
        auto *pr = r.put<CgRecProgram>(CG_REC_PROGRAM);
        pr->program = add_program(&sc, 1), pr->stages = CG_PROGRAM_COMPUTE;
        auto *k = r.put<CgRecConst>(CG_REC_CONST, 0x20);
        k->stage = CG_STAGE_CS, k->bank = 0, k->size = 0x20;
        auto *b = (uint8_t *)(k + 1);
        memset(b, 0, 0x20);
        const uint64_t dst = A(IB);
        const uint32_t size = 4;
        memcpy(b + 0x10, &dst, 8), memcpy(b + 0x18, &size, 4);
        auto *dispatch = r.put<CgRecDispatch>(CG_REC_DISPATCH);
        dispatch->x = dispatch->y = dispatch->z = 1;
    } else if (dropped_readback) {
        vk->fail_readback_staging = 1;
        auto *copy = r.put<CgRecCopyBuf>(CG_REC_COPY_BUF);
        copy->src = A(IB + 4096), copy->dst = A(index), copy->size = sizeof idx;
    } else if (texel_indices) {
        constexpr uint32_t slot = 21;
        CgImage texel{};
        texel.addr = A(index), texel.size = 16, texel.format = 0x0b, texel.target = 10;
        texel.width = 4, texel.height = texel.depth = texel.layers = texel.levels = 1;
        const auto view = whole();
        bindless.set_texture(slot, &texel, &view);
        execute_records(be, bindless, ++fence, programs);
        const VkBuffer backing = cg::vk_mem_find(vk, A(index), 16)->buf;
        T_CHECK(backing && vk->pool_texel_write_buffer.size() > slot &&
                vk->pool_texel_write_buffer[slot] == backing);
        if (vk->fast_texel_writes)
            T_CHECK(vk->pool_writable_texels.size() > slot / 64 &&
                    (vk->pool_writable_texels[slot / 64] & (1ull << (slot % 64))));
        add_pool(A(index), 4096, CG_POOL_CPU_VISIBLE);
        const auto *overlay = cg::vk_mem_buf(vk, A(index), 16);
        T_CHECK(overlay && overlay->buf && overlay->buf != backing);
        Stage cs = make_compute({mov_int(4, 0), mov_int(5, 0x00010000),
            {0x595ull | G7 | RZ << 24 | 4ull << 32 | (0x30ull / 4) << 40 | 1ull << 61, 7ull << 17}}, 0);
        const CgStageCode sc{CG_STAGE_CS, cs.ctl.data(), cs.code.data(), (uint32_t)cs.code.size(), (uint32_t)cs.ctl.size()};
        r.start();
        auto *pr = r.put<CgRecProgram>(CG_REC_PROGRAM);
        pr->program = add_program(&sc, 1), pr->stages = CG_PROGRAM_COMPUTE;
        auto *bank = r.put<CgRecConst>(CG_REC_CONST, 0x40);
        bank->stage = CG_STAGE_CS, bank->bank = 0, bank->size = 0x40;
        memcpy((uint8_t *)(bank + 1) + 0x30, &slot, sizeof slot);
        auto *work = r.put<CgRecDispatch>(CG_REC_DISPATCH);
        work->x = work->y = work->z = 1;
        execute_records(be, bindless, ++fence, programs);
        T_CHECK(!cg::vk_mem_copy_cpu_stale(vk, A(index), 4));
        be->pool_remove(vk, A(index), UINT64_MAX);
        T_CHECK(cg::vk_mem_copy_cpu_stale(vk, A(index), 4));
        T_CHECK(!cg::vk_mem_copy_cpu_stale(vk, A(IB0), 2));
        r.start();
    } else if (import_indices) {
        auto *update = r.put<CgRecUpdate>(CG_REC_UPDATE, sizeof idx);
        // Both import modes may track writes at pool granularity.
        const uint64_t base = other_pool ? VB : IB;
        update->dst = A(base + (disjoint ? 4096 : 0)), update->size = sizeof idx;
        memcpy(update + 1, idx, sizeof idx);
        if (import_indices == 2) {
            T_CHECK(submit_nowait(c));
            r.start();
        }
    }
    targets();
    CgRecClearColor *k = r.put<CgRecClearColor>(CG_REC_CLEAR_COLOR);
    k->slot = 0, k->mask = 0xf, k->c.f[2] = 1.0f, k->c.f[3] = 1.0f;
    CgRecViewports *vp = r.put<CgRecViewports>(CG_REC_VIEWPORTS);
    vp->first = 0, vp->n = 1, vp->v[0][0] = 0, vp->v[0][1] = 0, vp->v[0][2] = 64, vp->v[0][3] = 64;
    CgRecVattr *va = r.put<CgRecVattr>(CG_REC_VATTR);
    va->first = 0, va->n = 1, va->a[0] = CgVattr{0x2e, 0, 0};   // RGBA32F
    CgRecVstream *vst = r.put<CgRecVstream>(CG_REC_VSTREAM);
    vst->first = 0, vst->n = 1, vst->stride[0] = 16;
    CgRecVbuf *vb = r.put<CgRecVbuf>(CG_REC_VBUF);
    vb->first = 0, vb->n = 1, vb->r[0] = CgRange{A(VB), sizeof vtx};
    CgRecProgram *pr = r.put<CgRecProgram>(CG_REC_PROGRAM);
    pr->program = prog[0], pr->stages = 1 | 2 | 4;
    if (fail_staging) {
        auto *ubo = r.put<CgRecConst>(CG_REC_CONST, 16);
        ubo->stage = CG_STAGE_GS, ubo->bank = 0, ubo->size = 16;
        const float alpha[4] = {1.f, 0.f, 0.f, 0.f};
        memcpy(ubo + 1, alpha, sizeof alpha);
    }
    if (many) {
        CgRecDrawIdx *dm = r.put<CgRecDrawIdx>(CG_REC_DRAW_IDX);
        dm->prim = 0, dm->index_type = 1, dm->count = many, dm->instances = 1, dm->ibuf = A(IB0);
    } else {
        CgRecDraw *d = r.put<CgRecDraw>(CG_REC_DRAW);
        d->prim = 0, d->first = 0, d->count = 1, d->instances = 1;
    }
    pr = r.put<CgRecProgram>(CG_REC_PROGRAM);
    pr->program = prog[1], pr->stages = 1 | 2 | 4;
    CgRecDrawIdx *di = r.put<CgRecDrawIdx>(CG_REC_DRAW_IDX);
    di->prim = 5, di->index_type = 1, di->count = 4, di->base_vertex = 1, di->instances = 1, di->ibuf = A(index);
    if (shader_indices) {
        auto *back = r.put<CgRecCopyBuf>(CG_REC_COPY_BUF);
        back->src = A(IB), back->dst = A(IB + 2048), back->size = 4;
    }
    cg::Batch batch{};
    if (fail_reopen) {
        GeometryReopen probe{vk, failure};
        geometry_reopen = &probe;
        cg::vkCmdEndRendering = +[](VkCommandBuffer cb) {
            auto &p = *geometry_reopen;
            p.end(cb);
            // Force the geometry compute stage's inline descriptor to exhaust this part's staging.
            if (p.armed) return;
            p.armed = true;
            if (p.failure == GeometryFailure::DescriptorStaging) {
                p.device->staging_head = p.device->batch_start + p.device->staging_size;
                p.device->staging_limit = p.device->staging_head;
            }
        };
        cg::vkCmdDraw = +[](VkCommandBuffer cb, uint32_t count, uint32_t instances, uint32_t first, uint32_t base) {
            auto &p = *geometry_reopen;
            if (p.failed) ++p.recorded_after_failure;
            else ++p.draws, p.draw(cb, count, instances, first, base);
        };
        cg::vkCmdCopyBuffer = +[](VkCommandBuffer cb, VkBuffer src, VkBuffer dst, uint32_t n, const VkBufferCopy *copies) {
            auto &p = *geometry_reopen;
            if (p.failed) ++p.recorded_after_failure;
            else {
                if (p.armed && dst == p.device->staging && n == 1 && copies[0].size == 8) ++p.recovery_copies;
                p.copy(cb, src, dst, n, copies);
            }
        };
        cg::vkBeginCommandBuffer = +[](VkCommandBuffer cb, const VkCommandBufferBeginInfo *bi) {
            auto &p = *geometry_reopen;
            if (!p.armed) return p.begin(cb, bi);
            p.failed = true;
            return VK_ERROR_OUT_OF_HOST_MEMORY;
        };
        cg::vkCmdBeginRendering = +[](VkCommandBuffer cb, const VkRenderingInfo *info) {
            auto &p = *geometry_reopen;
            if (p.failed) ++p.recorded_after_failure;
            else p.render(cb, info);
        };
        cg::vkCmdPipelineBarrier2 = +[](VkCommandBuffer cb, const VkDependencyInfo *info) {
            auto &p = *geometry_reopen;
            if (p.failed) ++p.recorded_after_failure;
            else p.barrier(cb, info);
        };
        execute_records(be, bindless, ++fence, programs, &batch, false, VK_ERROR_OUT_OF_HOST_MEMORY);
        cg::vkCmdEndRendering = probe.end;
        cg::vkBeginCommandBuffer = probe.begin;
        cg::vkCmdBeginRendering = probe.render;
        cg::vkCmdPipelineBarrier2 = probe.barrier;
        cg::vkCmdDraw = probe.draw;
        cg::vkCmdCopyBuffer = probe.copy;
        geometry_reopen = nullptr;
        T_CHECK(probe.failed && cg::vk_submit_terminal(vk));
        T_EQ_U64(probe.recorded_after_failure, 0);
        if (failure == GeometryFailure::IndexRecovery) {
            T_EQ_U64(probe.draws, 1);
            T_EQ_U64(probe.recovery_copies, 1);
        }
        T_EQ_U64(batch.draws_skipped, 1);
        cg::programs_stop(programs);
        cg::programs_free(programs);
        be->destroy(vk);
        return 1;
    }
    if (be) execute_records(be, bindless, ++fence, programs, &batch);
    else submit(c);
    if (shader_indices) {
        uint32_t gpu_indices;
        memcpy(&gpu_indices, mem + IB + 2048, sizeof gpu_indices);
        T_EQ_U64(gpu_indices, 0x00010000);
        T_EQ_U64(mem[IB + 2], 0);
    }
    CgCoreFrameStats last{};
    if (c) cg_core_stats(c, &last, nullptr);
    *gs_draws = be ? batch.gs_draws : last.gs_draws;
    if (batched) *batched = be ? batch.gs_batched : last.gs_batched;
    if (standins) *standins = be ? batch.standin_draws : last.standin_draws;
    const uint64_t draws_skipped = be ? batch.draws_skipped : last.draws_skipped;
    if (skipped) *skipped = draws_skipped;
    else T_EQ_U64(draws_skipped, 0);
    CgImage i = image();
    CgView v = whole();
    CgRegion rg = {0, 0, 0, 64, 64, 1};
    if (be) {
        T_CHECK(be->read_image(vk, &i, &v, &rg, px, 256, 64 * 256));
        if (import_indices) T_EQ_U64(mem[index + 2], 0);
        if (dropped_readback) {
            T_EQ_U64(batch.readbacks_dropped, 1);
            T_CHECK(cg::vk_mem_copy_cpu_stale(vk, A(index), sizeof idx));
            memcpy(mem + index + 2, idx + 1, 2);
            be->written(vk, A(index + 2), 2, false);
            r.start();
            execute_records(be, bindless, ++fence, programs);
            T_CHECK(cg::vk_mem_copy_cpu_stale(vk, A(index), 2));
            T_CHECK(!cg::vk_mem_copy_cpu_stale(vk, A(index + 2), 2));
            T_CHECK(cg::vk_mem_copy_cpu_stale(vk, A(index + 4), 4));
        }
        cg::programs_stop(programs);
        cg::programs_free(programs);
        be->destroy(vk);
    } else {
        T_CHECK(cg_core_read_image(c, &i, &v, &rg, px, 256, 64 * 256));
        cg_core_destroy(c);
    }
    return 1;
}

// ---- NVN 2's mesh draws (CG_REC_DRAW_MESH): task and mesh stages as gfx/tests/t_shader_mesh.cpp makes them
// ISBEWR [RZ + offset], Rb: region 3 the attributes (.32), 0 the map (.32 or a byte); the output region
Insn isbewr(uint32_t offset, uint64_t rb, int attr, int is32) {
    return {0x927 | G7 | RZ << 16 | RZ << 24 | rb << 32 | (uint64_t)offset << 40,
            (is32 ? 1ull << 11 : 0) | (attr ? 3ull << 12 : 0) | 1ull << 15};
}
void mesh_fields(Stage &s, uint32_t threads, uint32_t payload, uint32_t prims, uint32_t verts, int corners) {
    const uint32_t w58 = threads | payload << 16, w60 = prims | verts << 16;
    memcpy(s.ctl.data() + 0x58, &w58, 4), memcpy(s.ctl.data() + 0x60, &w60, 4);
    s.ctl[0x5f] = (uint8_t)corners;
}
// One triangle over the target, generic 0 (0, 1, 0, 1) at its vertices; alpha >= 0: generic 1's w per primitive too
// (the header-only stage's output map names generic 1)
Stage mesh_stage(float alpha) {
    Sph h(CG_SHADER_VERTEX);
    h.vtg_pos_out(), h.vtg_out(0);
    std::vector<Insn> k = {mov_int(0, 1), isbewr(3, 0, 0, 1)};   // the primitive count
    for (uint32_t i = 0; i < 3; i++) k.push_back(mov_int(1, i)), k.push_back(isbewr(4 + i, 1, 0, 0));   // its indices
    const float pos[3][4] = {{-1, -1, 0, 1}, {3, -1, 0, 1}, {-1, 3, 0, 1}}, col[4] = {0, 1, 0, 1};
    for (uint32_t v = 0; v < 3; v++)
        for (uint32_t l = 0; l < 8; l++) k.push_back(mov_imm(2, l < 4 ? pos[v][l] : col[l - 4])), k.push_back(isbewr(0x80 * l + 4 * v, 2, 1, 1));
    // the primitive lines after the vertex blocks (8 lines of 32 vertices): generic 1's x y z w, w at line 3
    if (alpha >= 0) k.push_back(mov_imm(3, alpha)), k.push_back(isbewr(0x80 * 8 + 0x80 * 3, 3, 1, 1));
    Stage s = make_stage(CG_SHADER_MESH, h.b, k);
    mesh_fields(s, 1, 0, 1, 3, 3);
    return s;
}
Stage task_stage(uint32_t launches) {   // starts `launches` mesh workgroups (the payload's word 1)
    Sph h(CG_SHADER_VERTEX);
    Stage s = make_stage(CG_SHADER_TASK, h.b, {mov_int(0, launches), isbewr(4, 0, 1, 1)});
    mesh_fields(s, 1, 16, 0, 0, 0);
    return s;
}
Stage primitive_stage() {   // the header-only stage: generic 1 per primitive
    Sph h(CG_SHADER_VERTEX);
    h.vtg_out(1);
    Stage s;
    s.ctl.assign(CG_SHADER_CONTROL_SIZE, 0);
    s.code.assign(h.b, h.b + 0x80);
    const uint64_t exit_[2] = {0x94d | G7, 7ull << 23};
    s.code.insert(s.code.end(), (const uint8_t *)exit_, (const uint8_t *)exit_ + 16);
    auto put32 = [&](uint32_t at, uint32_t v) { memcpy(s.ctl.data() + at, &v, 4); };
    put32(0, 0x98761234), put32(4, 0xc9), put32(0x38, 0x90), put32(0x40, 0x90), put32(0x44, 0x90);
    const uint16_t st = CG_SHADER_FRAGMENT;
    memcpy(s.ctl.data() + 0x56, &st, 2);
    return s;
}
CgStageCode code_of(uint32_t stage, const Stage &s) {
    return CgStageCode{stage, s.ctl.data(), s.code.data(), (uint32_t)s.code.size(), (uint32_t)s.ctl.size()};
}

// Hold two independent builds while a synchronous draw claims the third queued program.
void program_workers_test() {
    struct State {
        PlatEvent entered[2], release;
        int32_t calls[4]{};
    } state{};
    for (auto &event : state.entered) plat_event_init(&event, 1, 0);
    plat_event_init(&state.release, 1, 0);
    cg::ProgramsConfig cfg{};
    cfg.workers = 2;
    cfg.be_self = &state;
    cfg.build = +[](void *user, cg::Program *p) -> int {
        auto &s = *static_cast<State *>(user);
        if (!p->id || p->id > 4) return 0;
        plat_inc32(&s.calls[p->id - 1]);
        if (p->id <= 2) {
            plat_event_set(&s.entered[p->id - 1]);
            if (!plat_event_wait_ns(&s.release, 10000000000ull)) return 0;
        }
        return 1;
    };
    auto *ps = cg::programs_new(cfg);
    auto add = [&](uint32_t word) {
        auto cs = make_compute({mov_int(0, word)}, 0);
        const auto code = code_of(CG_STAGE_CS, cs);
        return cg::programs_add(ps, &code, 1);
    };
    for (unsigned id = 1; id <= 3; ++id) T_EQ_U64(add(id), id);
    for (auto &event : state.entered) T_CHECK(plat_event_wait_ns(&event, 2000000000ull));
    T_EQ_U64(add(1), 1);
    T_CHECK(!cg::programs_ready(ps, cg::programs_get(ps, 1), 0));
    T_CHECK(cg::programs_ready(ps, cg::programs_get(ps, 3), 1));
    plat_event_set(&state.release);
    T_EQ_U64(add(4), 4);
    for (unsigned id = 1; id <= 4; ++id)
        T_CHECK(cg::programs_ready(ps, cg::programs_get(ps, id), 1));
    cg::programs_stop(ps);
    uint64_t ready, pending, failed;
    cg::programs_counts(ps, &ready, &pending, &failed);
    T_CHECK(ready == 4 && !pending && !failed);
    for (auto calls : state.calls) T_EQ_U64(calls, 1);
    cg::programs_free(ps);
}

void program_replay_test() {
    struct State {
        PlatEvent second, guest;
        std::atomic<bool> started{false}, failed{false};
    } state{};
    plat_event_init(&state.second, 1, 0);
    plat_event_init(&state.guest, 1, 0);
    cg::ProgramsConfig cfg{};
    cfg.workers = 2;
    cfg.be_self = &state;
    cfg.build = +[](void *user, cg::Program *) -> int {
        auto &s = *static_cast<State *>(user);
        s.started = true;
        plat_event_set(&s.guest);
        return 1;
    };
    auto *ps = cg::programs_new(cfg);
    auto cs = make_compute({mov_int(0, 77)}, 0);
    const auto code = code_of(CG_STAGE_CS, cs);
    int32_t calls[8]{};
    cg::programs_replay(ps, 8, [&](size_t i) {
        plat_inc32(&calls[i]);
        if (i == 0) {
            if (!plat_event_wait_ns(&state.second, 2000000000ull)) state.failed = true;
            cg::programs_add(ps, &code, 1);
        } else if (i == 1) {
            // Leave only the first worker free to choose between the guest and index 2.
            plat_event_set(&state.second);
            if (!plat_event_wait_ns(&state.guest, 5000000000ull)) state.failed = true;
        } else if (!state.started) state.failed = true;
    });
    T_CHECK(state.started && !state.failed);
    cg::programs_replay(ps, 8, [&](size_t i) { plat_inc32(&calls[i]); });
    for (auto count : calls) T_EQ_U64(count, 2);
    cg::programs_free(ps);
}

// One mesh draw into the 64x64 target cleared blue; out: its middle pixel
void mesh_scene(CgCore *c, uint32_t prog, const CgRecDrawMesh &d, uint8_t out[4]) {
    r.start();
    targets();
    CgRecClearColor *k = r.put<CgRecClearColor>(CG_REC_CLEAR_COLOR);
    k->slot = 0, k->mask = 0xf, k->c.f[2] = 1.0f, k->c.f[3] = 1.0f;
    CgRecViewports *vp = r.put<CgRecViewports>(CG_REC_VIEWPORTS);
    vp->first = 0, vp->n = 1, vp->v[0][2] = 64, vp->v[0][3] = 64;
    CgRecProgram *pr = r.put<CgRecProgram>(CG_REC_PROGRAM);
    pr->program = prog, pr->stages = CG_PROGRAM_TASK | CG_PROGRAM_MESH | 2;
    *r.put<CgRecDrawMesh>(CG_REC_DRAW_MESH) = d;
    submit(c);
    static uint8_t px[64 * 256];
    CgImage i = image();
    CgView v = whole();
    CgRegion rg = {0, 0, 0, 64, 64, 1};
    memset(px, 0, sizeof px);
    T_CHECK(cg_core_read_image(c, &i, &v, &rg, px, 256, sizeof px));
    memcpy(out, px + 32 * 256 + 32 * 4, 4);
}

int device_mesh;   // the core said it draws mesh draws through VK_EXT_mesh_shader
void mesh_log(void *user, const char *line) {
    (void)user;
    if (strstr(line, "core: mesh draws through")) device_mesh = 1;
}

// Task and mesh draws, direct, 3D, indirect ({count, first} records converted) and with a draw count; no_mesh: as on
// a device without VK_EXT_mesh_shader (every one skipped and counted, the target left as cleared), which a device
// without it is anyway
void mesh_tests(int pipelines, int no_mesh) {
    memset(mem, 0, MEM_BYTES);
    dirty = 1;
    CgCoreConfig cfg;
    memset(&cfg, 0, sizeof cfg);
    cfg.device = CG_DEVICE_VULKAN, cfg.sync_pipelines = 1, cfg.pipelines = pipelines, cfg.no_mesh_shaders = no_mesh;
    CgCoreHost hst = {nullptr, written, mesh_log};
    const char *why = "";
    device_mesh = 0;
    CgCore *c = cg_core_create(&cfg, &hst, &why);
    if (!c) return;
    if (!no_mesh && !device_mesh) {
        printf("t_core_vk: %s has no mesh shaders: mesh draws as skipped\n", cg_core_device_name(c));
        no_mesh = 1;
    }
    cg_core_pool_add(c, A(0), MEM_BYTES, 1);
    Sph fh(CG_SHADER_FRAGMENT);
    fh.b[0x18] = 0x55, fh.b[0x48] |= 0xf;   // generic 0 constant; target 0
    Stage fs = make_stage(CG_SHADER_FRAGMENT, fh.b, {ipa(0, 0x80), ipa(1, 0x84), ipa(2, 0x88), ipa(3, 0x8c)});
    Sph ah(CG_SHADER_FRAGMENT);
    ah.b[0x18] = 0x55, ah.b[0x19] = 0x55, ah.b[0x48] |= 0xf;   // generics 0 and 1; alpha from generic 1's w
    Stage fa = make_stage(CG_SHADER_FRAGMENT, ah.b, {ipa(0, 0x80), ipa(1, 0x84), ipa(2, 0x88), ipa(3, 0x9c)});
    Stage ms = mesh_stage(-1), ma = mesh_stage(0.5f), t1 = task_stage(1), t0 = task_stage(0), ph = primitive_stage();
    CgStageCode p1[3] = {code_of(CG_STAGE_TASK, t1), code_of(CG_STAGE_MESH, ms), code_of(CG_STAGE_FS, fs)};
    CgStageCode p0[3] = {code_of(CG_STAGE_TASK, t0), code_of(CG_STAGE_MESH, ms), code_of(CG_STAGE_FS, fs)};
    CgStageCode pm[3] = {code_of(CG_STAGE_MESH, ma), code_of(CG_STAGE_FS, fa), code_of(CG_STAGE_MESH_PRIMITIVES, ph)};
    const uint32_t task1 = cg_core_program(c, p1, 3), task0 = cg_core_program(c, p0, 3), alone = cg_core_program(c, pm, 3);
    // indirect records: {1, 0} at R (raw, {x 1, y 0, z ...} would draw nothing), and draw counts 0 and 1
    const uint64_t R = 3 << 20, N0 = R + 256, N1 = R + 260, N2 = R + 264, M = R + 512;
    const uint32_t rec[2] = {1, 0}, one = 1, two = 2;
    memcpy(mem + R, rec, 8), memcpy(mem + N1, &one, 4), memcpy(mem + N2, &two, 4);
    // A zero in any dimension makes a 3D record empty. Other words may retain old data.
    const uint32_t mesh_args[][4] = {{0, UINT32_MAX, UINT32_MAX}, {UINT32_MAX, 0, UINT32_MAX},
                                     {UINT32_MAX, UINT32_MAX, 0}, {1, 1, 1}};
    memcpy(mem + M, mesh_args, sizeof mesh_args);
    dirty = 1;
    const uint8_t green[4] = {0, 255, 0, 255}, blue[4] = {0, 0, 255, 255};
    auto same = [](const uint8_t *a, const uint8_t *b, int alpha_tol) {
        return a[0] == b[0] && a[1] == b[1] && a[2] == b[2] && (int)a[3] + alpha_tol >= b[3] && a[3] <= b[3] + alpha_tol;
    };
    uint8_t px[4];
    struct Case { uint32_t prog; CgRecDrawMesh d; int drawn; uint8_t alpha; } cases[] = {
        {task1, {CG_MESH_DIRECT, 0, 1, 1, 1, 0, 0, 0}, 1, 255},     // DrawMeshTasks(0, 1): the task starts one
        {task0, {CG_MESH_DIRECT, 0, 1, 1, 1, 0, 0, 0}, 0, 255},     // the task starts none
        {alone, {CG_MESH_DIRECT_3D, 1, 1, 1, 1, 0, 0, 0}, 1, 128},  // no task stage; alpha per primitive
        {alone, {CG_MESH_INDIRECT, 0, 0, 0, 1, 0, A(R), 0}, 1, 128},
        {alone, {CG_MESH_INDIRECT, 0, 0, 0, 4, 8, A(R), A(N0)}, 0, 255},   // a draw count of 0
        {alone, {CG_MESH_INDIRECT, 0, 0, 0, 4, 8, A(R), A(N1)}, 1, 128},   // and of 1
        {task1, {CG_MESH_DIRECT, 0, 0, 1, 1, 0, 0, 0}, 0, 255},     // no workgroups
        {alone, {CG_MESH_INDIRECT_3D, 0, 0, 0, 1, 0, A(M), 0}, 0, 255},
        {task1, {CG_MESH_INDIRECT_3D, 0, 0, 0, 1, 0, A(M + 16), 0}, 0, 255},
        {alone, {CG_MESH_INDIRECT_3D, 0, 0, 0, 1, 0, A(M + 32), 0}, 0, 255},
        {alone, {CG_MESH_INDIRECT_3D, 0, 0, 0, 4, 16, A(M), A(N2)}, 0, 255},
        {alone, {CG_MESH_INDIRECT_3D, 0, 0, 0, 4, 16, A(M), 0}, 1, 128},
    };
    uint64_t drawn = 0, made = 0;
    for (const Case &k : cases) {
        mesh_scene(c, k.prog, k.d, px);
        const uint8_t want[4] = {0, (uint8_t)(k.drawn && !no_mesh ? 255 : 0), (uint8_t)(k.drawn && !no_mesh ? 0 : 255),
                                 k.drawn && !no_mesh ? k.alpha : (uint8_t)255};
        const int ok = same(px, want, 2);
        T_CHECK(ok);
        if (!ok)
            fprintf(stderr, "t_core_vk: mesh case %d (kind %d, pipelines %d, no mesh %d): %u %u %u %u\n", (int)(&k - cases),
                    k.d.kind, pipelines, no_mesh, px[0], px[1], px[2], px[3]);
        CgCoreFrameStats last;
        cg_core_stats(c, &last, nullptr);
        made += last.mesh_draws, drawn += k.d.y || k.d.kind != CG_MESH_DIRECT;
        if (no_mesh) {
            T_EQ_U64(last.mesh_skipped, 1);
            T_EQ_U64(last.mesh_draws, 0);
        } else {
            T_EQ_U64(last.mesh_skipped, 0);
        }
    }
    (void)green, (void)blue;
    if (!no_mesh) T_EQ_U64(made, drawn);
    printf("t_core_vk: mesh%s: %s\n", pipelines ? " (pipelines)" : "",
           no_mesh ? "every draw skipped and counted, the target as cleared" : "task, mesh, 3D, indirect and draw-count pictures checked");
    cg_core_destroy(c);
}

void geometry_tests(int pipelines) {
    static uint8_t native[64 * 256], emul[64 * 256];
    uint64_t n_native = 0, n_emul = 0;
    uint64_t batched = 0;
    int have_native = geometry(0, pipelines, native, &n_native),
        have_emul = geometry(1, pipelines, emul, &n_emul, 0, nullptr, 0, nullptr, &batched);
    if (!have_emul) {
        printf("t_core_vk: geometry: skipped (no device)\n");
        return;
    }
    T_EQ_U64(n_emul, 2);   // both draws through the emulation
    T_EQ_U64(batched, 2);  // their vertex stores and dispatches made before the pass (one program change between them)
    if (!pipelines) {
        static uint8_t cold[64 * 256];
        uint64_t draws = 0, prepared = 0;
        T_CHECK(geometry(1, pipelines, cold, &draws, 0, nullptr, 0, nullptr, &prepared, 0, GeometryFailure::None, true));
        T_EQ_U64(draws, 2);
        T_EQ_U64(prepared, 2);
        T_CHECK(memcmp(cold, emul, sizeof cold) == 0);
    }
    {   // CG_VK_GS_BATCH=0: each draw breaks the pass around its dispatch; the same picture
        static uint8_t single[64 * 256];
        uint64_t n_single = 0, b_single = 0;
        set_env("CG_VK_GS_BATCH", "0");
        T_CHECK(geometry(1, pipelines, single, &n_single, 0, nullptr, 0, nullptr, &b_single));
        set_env("CG_VK_GS_BATCH", nullptr);
        T_EQ_U64(n_single, 2);
        T_EQ_U64(b_single, 0);
        T_CHECK(memcmp(single, emul, sizeof emul) == 0);
    }
    for (int producer : {1, 2, 7, 8, 9, 10}) {
        static uint8_t imported[64 * 256];
        uint64_t draws = 0, prep = 0;
        if (!geometry(1, pipelines, imported, &draws, 0, nullptr, 0, nullptr, &prep, producer)) {
            printf("t_core_vk: geometry imported indices: skipped (no host imports)\n");
            break;
        }
        T_EQ_U64(draws, 2);
        const char *ranges = getenv("CG_VK_IMPORT_RANGES");
        const bool independent = producer == 9 || producer == 10 || (producer == 7 && ranges && atoi(ranges));
        T_EQ_U64(prep, independent ? 2 : 0);
        T_CHECK(memcmp(imported, emul, sizeof imported) == 0);
    }
    {
        static uint8_t mirrored[64 * 256];
        uint64_t draws = 0, prep = 0;
        T_CHECK(geometry(1, pipelines, mirrored, &draws, 0, nullptr, 0, nullptr, &prep, 3));
        T_EQ_U64(draws, 2);
        T_EQ_U64(prep, 0);
        T_CHECK(memcmp(mirrored, emul, sizeof emul) == 0);
    }
    {
        static uint8_t mirrored[64 * 256];
        uint64_t draws = 0, skipped = 0;
        // The first indexed draw reads a disjoint range of the same copy.
        for (int source : {4, 5, 6}) {
            T_CHECK(geometry(1, pipelines, mirrored, &draws, 0, nullptr, 1, &skipped, nullptr, source));
            if (draws != 2 || skipped || memcmp(mirrored, emul, sizeof emul) != 0)
                fprintf(stderr, "t_core_vk: geometry index recovery case %d (pipelines %d)\n", source, pipelines);
            T_EQ_U64(draws, 2);
            T_EQ_U64(skipped, 0);
            T_CHECK(memcmp(mirrored, emul, sizeof emul) == 0);
        }
    }
    const uint8_t left[4] = {255, 128, 64, 255}, right[4] = {0, 255, 0, 255};
    for (int y = 0; y < 64; y += 9)
        for (int x = 0; x < 64; x += 7) {
            const uint8_t *p = emul + y * 256 + x * 4, *w = x < 32 ? left : right;
            int ok = 1;
            for (int ch = 0; ch < 4; ch++) ok &= p[ch] == w[ch] || p[ch] + 1 == w[ch];
            if (!ok) printf("t_core_vk: geometry emulated (%d, %d): %d %d %d %d\n", x, y, p[0], p[1], p[2], p[3]);
            T_CHECK(ok);
        }
    // the emulation's storing draws through the stand-in (its vertex stage pulling, and storing): the same picture
    static uint8_t pulled[64 * 256];
    uint64_t n_pulled = 0, standins = 0;
    if (geometry(1, pipelines, pulled, &n_pulled, 1, &standins) && standins) {
        T_EQ_U64(standins, 2);
        T_CHECK(memcmp(pulled, emul, sizeof emul) == 0);
        printf("t_core_vk: geometry%s: the emulation's storing draws through stand-ins: the same picture\n",
               pipelines ? " (pipelines)" : "");
    }
    if (have_native && n_native == 0) {   // a device with geometry stages: the native picture is the same
        T_CHECK(memcmp(native, emul, sizeof native) == 0);
        printf("t_core_vk: geometry%s: native and emulated pictures compared\n", pipelines ? " (pipelines)" : "");
    } else {
        printf("t_core_vk: geometry: through the emulation only (the device has no geometry stages)\n");
    }
}

// The emulation's dispatch within the device's workgroup counts (CG_VK_MAX_WORKGROUPS stands in for a device with 1 a
// dimension): 40 points are 2 workgroups of 32, so that draw is skipped (counted), the strip's 1 drawn; without the
// limit both draw (the points over the same vertex: B0, not cleared, holds what the storing stage wrote)
void geometry_limits_test(int pipelines) {
    static uint8_t px[64 * 256];
    uint64_t gs = 0, skipped = 0;
    set_env("CG_VK_MAX_WORKGROUPS", "1");
    int ok = geometry(1, pipelines, px, &gs, 0, nullptr, 40, &skipped);
    set_env("CG_VK_MAX_WORKGROUPS", nullptr);
    if (!ok) return;
    T_EQ_U64(skipped, 1);
    T_EQ_U64(gs, 1);
    const uint8_t clear[4] = {0, 0, 255, 255}, left[4] = {255, 128, 64, 255}, right[4] = {0, 255, 0, 255};
    auto near = [](const uint8_t *p, const uint8_t *w) {
        int ok = 1;
        for (int ch = 0; ch < 4; ch++) ok &= p[ch] == w[ch] || p[ch] + 1 == w[ch];
        return ok;
    };
    T_CHECK(near(px + 32 * 256 + 8 * 4, clear) && near(px + 32 * 256 + 56 * 4, right));
    T_CHECK(geometry(1, pipelines, px, &gs, 0, nullptr, 40, &skipped));
    T_EQ_U64(skipped, 0);
    T_EQ_U64(gs, 2);
    T_CHECK(near(px + 32 * 256 + 8 * 4, left) && near(px + 32 * 256 + 56 * 4, right));
    printf("t_core_vk: geometry_limits%s: a dispatch past the workgroup counts skipped, within them drawn\n",
           pipelines ? " (pipelines)" : "");
}

// Instanced layered draw into a 16x16x8 3D colour target (Orbitals' 32x32x32 LUT / volumetric fog pattern):
// the vertex stage writes only Position.xy (relying on default Position.zw = (0, 1)) and passes InstanceId;
// the geometry stage reads InvocationInfo (expects 3 << 16 for triangles), emits Position.xyzw, routes Layer
// to InstanceId, and encodes both Layer and InvocationInfo into the fragment colour across all 8 slices.
void geometry_layered_test(int pipelines) {
    memset(mem, 0, MEM_BYTES);
    dirty = 1;
    CgCoreConfig cfg;
    memset(&cfg, 0, sizeof cfg);
    cfg.device = CG_DEVICE_VULKAN, cfg.sync_pipelines = 1, cfg.geometry_emulation = 1, cfg.pipelines = pipelines;
    CgCoreHost hst = {nullptr, written, quiet};
    const char *why = "";
    CgCore *c = cg_core_create(&cfg, &hst, &why);
    if (!c) return;
    cg_core_pool_add(c, A(0), MEM_BYTES, 1);
    auto s2r = [](uint64_t rd, uint64_t sr) -> Insn { return {0x919 | G7 | rd << 16, sr << 8}; };
    auto lop3_or = [](uint64_t rd, uint64_t ra, uint32_t imm) -> Insn {
        return {0x812 | G7 | rd << 16 | ra << 24 | (uint64_t)imm << 32, RZ | 0xfcull << 8 | 7ull << 17};
    };
    auto imad_imm = [](uint64_t rd, uint64_t ra, uint32_t imm, uint64_t rc) -> Insn {
        return {0x824 | G7 | rd << 16 | ra << 24 | (uint64_t)imm << 32, rc};
    };
    Sph vh(CG_SHADER_VERTEX);
    vh.vtg_in(0), vh.vtg_pos_out(), vh.vtg_out(0);
    Stage vs = make_stage(CG_SHADER_VERTEX, vh.b,
                          {ald(0, 0x80, 2), ald(4, 0x2f8, 1), ast(0x70, 0, 2), ast(0x80, 4, 1)});
    Sph gh(CG_SHADER_GEOMETRY);
    gh.vtg_pos_in(), gh.vtg_in(0), gh.vtg_pos_out(), gh.vtg_out(0);
    gh.b[0x34] |= 0x2;   // omap_systemb.rt_array_index (Layer)
    gh.word(3, 7u << 24), gh.word(4, 3);
    // R10 = InvocationInfo() (0x00030000 for triangles), R11 = 0x3f000000 | R10 (~0.5117 -> u8 130; stub 0xff -> 255)
    // R12 = 0x3f000000; per vertex: R24 = layer * 0x00080000 + 0x3f000000 (0.500..0.71875 -> u8 128..183)
    std::vector<Insn> kg = {s2r(10, 29), lop3_or(11, 10, 0x3f000000u), mov_int(12, 0x3f000000u),
                            mov_imm(26, 0.25f), mov_imm(27, 1.0f)};
    for (uint32_t v = 0; v < 3; v++) {
        kg.insert(kg.end(),
                  {mov_int(16, v), ald(20, 0x70, 4, 16), ald(18, 0x80, 1, 16),
                   imad_imm(24, 18, 0x00080000u, 12), lop3_or(25, 11, 0u),
                   ast(0x70, 20, 4), ast(0x80, 24, 4), ast(0x64, 18, 1), out(1)});
    }
    kg.push_back(out(2));
    Stage gs = make_stage(CG_SHADER_GEOMETRY, gh.b, kg);
    Sph ph(CG_SHADER_FRAGMENT);
    ph.b[0x18] = 0x55, ph.b[0x48] |= 0xf;
    Stage fs = make_stage(CG_SHADER_FRAGMENT, ph.b, {ipa(0, 0x80), ipa(1, 0x84), ipa(2, 0x88), ipa(3, 0x8c)});
    CgStageCode sc[3] = {{CG_STAGE_VS, vs.ctl.data(), vs.code.data(), (uint32_t)vs.code.size(), (uint32_t)vs.ctl.size()},
                         {CG_STAGE_GS, gs.ctl.data(), gs.code.data(), (uint32_t)gs.code.size(), (uint32_t)gs.ctl.size()},
                         {CG_STAGE_FS, fs.ctl.data(), fs.code.data(), (uint32_t)fs.code.size(), (uint32_t)fs.ctl.size()}};
    uint32_t prog = cg_core_program(c, sc, 3);
    CgImage img3d;
    memset(&img3d, 0, sizeof img3d);
    img3d.addr = A(2 << 20), img3d.size = 16 * 16 * 8 * 4, img3d.layer_size = 16 * 16 * 4;
    img3d.width = 16, img3d.height = 16, img3d.depth = 8, img3d.layers = 1, img3d.levels = 1;
    img3d.format = 0x25, img3d.target = 2, img3d.samples = 1, img3d.linear = 1, img3d.stride = 16 * 4;
    CgView vw;
    memset(&vw, 0, sizeof vw);
    vw.target = 0xff, vw.layers = 8;
    const uint64_t VB = 3 << 20;
    const float vtx[4][2] = {{-1, -1}, {1, -1}, {-1, 1}, {1, 1}};
    memcpy(mem + VB, vtx, sizeof vtx);
    dirty = 1;
    r.start();
    CgRecTargets *tg = r.put<CgRecTargets>(CG_REC_TARGETS);
    tg->ncolor = 1, tg->has_color[0] = 1, tg->color[0] = img3d, tg->color_view[0] = vw;
    CgRecClearColor *k = r.put<CgRecClearColor>(CG_REC_CLEAR_COLOR);
    k->slot = 0, k->mask = 0xf;
    CgRecViewports *vp = r.put<CgRecViewports>(CG_REC_VIEWPORTS);
    vp->first = 0, vp->n = 1, vp->v[0][0] = 0, vp->v[0][1] = 0, vp->v[0][2] = 16, vp->v[0][3] = 16;
    CgRecVattr *va = r.put<CgRecVattr>(CG_REC_VATTR);
    va->first = 0, va->n = 1, va->a[0] = CgVattr{0x16, 0, 0};   // RG32F
    CgRecVstream *vst = r.put<CgRecVstream>(CG_REC_VSTREAM);
    vst->first = 0, vst->n = 1, vst->stride[0] = 8;
    CgRecVbuf *vb = r.put<CgRecVbuf>(CG_REC_VBUF);
    vb->first = 0, vb->n = 1, vb->r[0] = CgRange{A(VB), sizeof vtx};
    CgRecProgram *pr = r.put<CgRecProgram>(CG_REC_PROGRAM);
    pr->program = prog, pr->stages = 1 | 2 | 4;
    CgRecDraw *d = r.put<CgRecDraw>(CG_REC_DRAW);
    d->prim = 5, d->first = 0, d->count = 4, d->instances = 8;   // 2 triangles * 8 instances -> 8 layers
    submit(c);
    CgCoreFrameStats last;
    cg_core_stats(c, &last, nullptr);
    T_EQ_U64(last.draws_skipped, 0);
    T_EQ_U64(last.gs_draws, 1);
    T_EQ_U64(last.gs_primitives, 16);
    uint8_t vol[8 * 16 * 16 * 4] = {};
    CgRegion rg = {0, 0, 0, 16, 16, 8};
    T_CHECK(cg_core_read_image(c, &img3d, &vw, &rg, vol, 16 * 4, 16 * 16 * 4));
    for (int z = 0; z < 8; z++) {
        const uint8_t *p = vol + z * 16 * 16 * 4 + (8 * 16 + 8) * 4;
        uint32_t rb = 0x3f000000u + (uint32_t)z * 0x00080000u;
        float rf;
        memcpy(&rf, &rb, 4);
        int want_r = (int)(rf * 255.0f + 0.5f), want_g = 130, want_b = 64, want_a = 255;
        int ok = abs((int)p[0] - want_r) <= 1 && abs((int)p[1] - want_g) <= 1 &&
                 abs((int)p[2] - want_b) <= 1 && abs((int)p[3] - want_a) <= 1;
        if (!ok)
            printf("t_core_vk: geometry_layered%s slice %d: got %d %d %d %d want %d %d %d %d\n",
                   pipelines ? " (pipelines)" : "", z, p[0], p[1], p[2], p[3], want_r, want_g, want_b, want_a);
        T_CHECK(ok);
    }
    printf("t_core_vk: geometry_layered%s: 8 slices of 3D target verified\n", pipelines ? " (pipelines)" : "");
    cg_core_destroy(c);
}

// NVN 2 stage reading compiler constants from bank c1 (control +0x40..+0x44): without c1 extraction for NVN 2,
// bank 1 fell back to the zero buffer and shaders reading c1 jump tables or constants saw zeros.
void nvn2_c1_test() {
    memset(mem, 0, MEM_BYTES);
    dirty = 1;
    CgCoreConfig cfg;
    memset(&cfg, 0, sizeof cfg);
    cfg.device = CG_DEVICE_VULKAN, cfg.sync_pipelines = 1;
    CgCoreHost hst = {nullptr, written, quiet};
    const char *why = "";
    CgCore *c = cg_core_create(&cfg, &hst, &why);
    if (!c) return;
    cg_core_pool_add(c, A(0), MEM_BYTES, 1);
    Sph vh(CG_SHADER_VERTEX);
    vh.vtg_in(0), vh.vtg_pos_out();
    Stage vs = make_stage(CG_SHADER_VERTEX, vh.b, {ald(0, 0x80, 4), ast(0x70, 0, 4)});
    auto mov_c1 = [](uint64_t rd, uint32_t word) -> Insn {
        return {0xa02 | G7 | rd << 16 | (uint64_t)word << 40 | 1ull << 54, 0xfull << 8};
    };
    Sph ph(CG_SHADER_FRAGMENT);
    ph.b[0x48] |= 0xf;
    Stage fs = make_stage(CG_SHADER_FRAGMENT, ph.b, {mov_c1(0, 0), mov_c1(1, 1), mov_c1(2, 2), mov_c1(3, 3)});
    const float c1[4] = {0.25f, 0.5f, 0.75f, 1.0f};
    const uint32_t c1_off = (uint32_t)fs.code.size(), c1_end = c1_off + sizeof c1;
    fs.code.resize(c1_end);
    memcpy(fs.code.data() + c1_off, c1, sizeof c1);
    memcpy(fs.ctl.data() + 0x40, &c1_off, 4);
    memcpy(fs.ctl.data() + 0x44, &c1_end, 4);
    CgStageCode sc[2] = {{CG_STAGE_VS, vs.ctl.data(), vs.code.data(), (uint32_t)vs.code.size(), (uint32_t)vs.ctl.size()},
                         {CG_STAGE_FS, fs.ctl.data(), fs.code.data(), (uint32_t)fs.code.size(), (uint32_t)fs.ctl.size()}};
    uint32_t prog = cg_core_program(c, sc, 2);
    const uint64_t VB = 3 << 20;
    const float vtx[3][4] = {{-1, -1, 0, 1}, {3, -1, 0, 1}, {-1, 3, 0, 1}};
    memcpy(mem + VB, vtx, sizeof vtx);
    dirty = 1;
    r.start();
    targets();
    CgRecClearColor *k = r.put<CgRecClearColor>(CG_REC_CLEAR_COLOR);
    k->slot = 0, k->mask = 0xf;
    CgRecViewports *vp = r.put<CgRecViewports>(CG_REC_VIEWPORTS);
    vp->first = 0, vp->n = 1, vp->v[0][0] = 0, vp->v[0][1] = 0, vp->v[0][2] = 64, vp->v[0][3] = 64;
    CgRecVattr *va = r.put<CgRecVattr>(CG_REC_VATTR);
    va->first = 0, va->n = 1, va->a[0] = CgVattr{0x2e, 0, 0};
    CgRecVstream *vst = r.put<CgRecVstream>(CG_REC_VSTREAM);
    vst->first = 0, vst->n = 1, vst->stride[0] = 16;
    CgRecVbuf *vb = r.put<CgRecVbuf>(CG_REC_VBUF);
    vb->first = 0, vb->n = 1, vb->r[0] = CgRange{A(VB), sizeof vtx};
    CgRecProgram *pr = r.put<CgRecProgram>(CG_REC_PROGRAM);
    pr->program = prog, pr->stages = 1 | 2;
    draw();
    submit(c);
    static uint8_t px[64 * 64 * 4];
    CgImage im = image();
    CgView vw = whole();
    CgRegion rg = {0, 0, 0, 64, 64, 1};
    T_CHECK(cg_core_read_image(c, &im, &vw, &rg, px, 256, sizeof px));
    const uint8_t *p = px + (32 * 64 + 32) * 4;
    T_CHECK(abs((int)p[0] - 64) <= 1 && abs((int)p[1] - 128) <= 1 && abs((int)p[2] - 191) <= 1 && p[3] == 255);
    printf("t_core_vk: nvn2_c1: %u %u %u %u\n", p[0], p[1], p[2], p[3]);
    cg_core_destroy(c);
}

// A graphics stage's driver bank c0 given inline (hos/nvn gfx_c0_fill: the largest point size at 0x610, the pixel
// stage's sample position rows at 0x620 / 0x630): a pixel stage reads c0 + 0x600, 0x610, 0x620 and 0x630 as its
// colour, from the bytes given (the core stages only those up to the last it reads)
void graphics_c0_test(bool compact) {
    memset(mem, 0, MEM_BYTES);
    dirty = 1;
    CgCoreConfig cfg;
    memset(&cfg, 0, sizeof cfg);
    cfg.device = CG_DEVICE_VULKAN, cfg.sync_pipelines = 1;
    CgCoreHost hst = {nullptr, written, quiet};
    const char *why = "";
    CgCore *c = cg_core_create(&cfg, &hst, &why);
    if (!c) return;
    cg_core_pool_add(c, A(0), MEM_BYTES, 1);
    Sph vh(CG_SHADER_VERTEX);
    vh.vtg_in(0), vh.vtg_pos_out();
    Stage vs = make_stage(CG_SHADER_VERTEX, vh.b, {ald(0, 0x80, 4), ast(0x70, 0, 4)});
    Sph ph(CG_SHADER_FRAGMENT);
    ph.b[0x48] |= 0xf;
    auto ldc0 = [](uint64_t rd, uint64_t off) -> Insn { return {0xb82 | G7 | rd << 16 | RZ << 24 | off << 38, 4ull << 9}; };
    Stage fs = make_stage(CG_SHADER_FRAGMENT, ph.b, {ldc0(0, 0x600), ldc0(1, 0x610), ldc0(2, 0x620), ldc0(3, 0x630)});
    CgStageCode sc[2] = {{CG_STAGE_VS, vs.ctl.data(), vs.code.data(), (uint32_t)vs.code.size(), (uint32_t)vs.ctl.size()},
                         {CG_STAGE_FS, fs.ctl.data(), fs.code.data(), (uint32_t)fs.code.size(), (uint32_t)fs.ctl.size()}};
    uint32_t prog = cg_core_program(c, sc, 2);
    const uint64_t VB = 3 << 20;
    const float vtx[3][4] = {{-1, -1, 0, 1}, {3, -1, 0, 1}, {-1, 3, 0, 1}};
    memcpy(mem + VB, vtx, sizeof vtx);
    dirty = 1;
    r.start();
    targets();
    CgRecClearColor *k = r.put<CgRecClearColor>(CG_REC_CLEAR_COLOR);
    k->slot = 0, k->mask = 0xf;
    CgRecViewports *vp = (CgRecViewports *)cg_rec_put(&r.w, CG_REC_VIEWPORTS,
        compact ? offsetof(CgRecViewports, v) + sizeof(((CgRecViewports *)nullptr)->v[0]) : sizeof(CgRecViewports));
    vp->first = 0, vp->n = 1, vp->v[0][0] = 0, vp->v[0][1] = 0, vp->v[0][2] = 64, vp->v[0][3] = 64;
    CgRecVattr *va = (CgRecVattr *)cg_rec_put(&r.w, CG_REC_VATTR,
        compact ? offsetof(CgRecVattr, a) + sizeof(((CgRecVattr *)nullptr)->a[0]) : sizeof(CgRecVattr));
    va->first = 0, va->n = 1, va->a[0] = CgVattr{0x2e, 0, 0};
    CgRecVstream *vst = r.put<CgRecVstream>(CG_REC_VSTREAM);
    vst->first = 0, vst->n = 1, vst->stride[0] = 16;
    CgRecVbuf *vb = (CgRecVbuf *)cg_rec_put(&r.w, CG_REC_VBUF,
        compact ? offsetof(CgRecVbuf, r) + sizeof(((CgRecVbuf *)nullptr)->r[0]) : sizeof(CgRecVbuf));
    vb->first = 0, vb->n = 1, vb->r[0] = CgRange{A(VB), sizeof vtx};
    auto *scissor = (CgRecScissors *)cg_rec_put(&r.w, CG_REC_SCISSORS,
        compact ? offsetof(CgRecScissors, r) + sizeof(int32_t[4]) : sizeof(CgRecScissors));
    scissor->n = 1, scissor->r[0][2] = scissor->r[0][3] = 64;
    auto *dr = (CgRecDepthRanges *)cg_rec_put(&r.w, CG_REC_DEPTH_RANGES,
        compact ? offsetof(CgRecDepthRanges, r) + sizeof(float[2]) : sizeof(CgRecDepthRanges));
    dr->n = 1, dr->r[0][1] = 1;
    CgRecProgram *pr = r.put<CgRecProgram>(CG_REC_PROGRAM);
    pr->program = prog, pr->stages = 1 | 2;
    CgRecConst *bank = r.put<CgRecConst>(CG_REC_CONST, 0x800);
    bank->stage = CG_STAGE_FS, bank->bank = 0, bank->size = 0x800;
    uint8_t *b = (uint8_t *)(bank + 1);
    memset(b, 0, 0x800);
    const float words[4] = {1.0f, 0.25f, 0.5f, 0.75f};
    for (int i = 0; i < 4; i++) memcpy(b + 0x600 + 0x10 * i, &words[i], 4);
    draw();
    submit(c);
    static uint8_t px[64 * 64 * 4];
    CgImage im = image();
    CgView vw = whole();
    CgRegion rg = {0, 0, 0, 64, 64, 1};
    T_CHECK(cg_core_read_image(c, &im, &vw, &rg, px, 256, sizeof px));
    const uint8_t *p = px + (32 * 64 + 32) * 4;
    T_CHECK(p[0] == 255 && abs((int)p[1] - 64) <= 1 && abs((int)p[2] - 128) <= 1 && abs((int)p[3] - 191) <= 1);
    printf("t_core_vk: graphics_c0: %u %u %u %u\n", p[0], p[1], p[2], p[3]);
    cg_core_destroy(c);
}

// Integer colour targets: a pixel stage's outputs are register bits, and the target's format says what they are (the
// console writes an integer target the bits whatever the stage computed). The stage is translated again with the
// pass's targets' classes for such a pass: a float output into an integer attachment is undefined in Vulkan (Metal
// left Orbitals' lighting channels, an R8UI copy of the stencil, at zero, and every deferred light unlit). A stage
// writing 5, 6, 7, 8 as integers into R8UI, RGBA8UI and R32I targets, then as floats' bits into RGBA8.
static size_t count_translation_entries(const std::string &dir) {
    size_t count = 0;
    plat_file_list((dir + "/" + cg_shader::translation_bank_dir).c_str(), ".bin", [](const char *, void *user) {
        ++*static_cast<size_t *>(user);
        return 1;
    }, &count);
    return count;
}

static void remove_dir_tree(const char *path) {
#ifndef __PROSPERO__
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
#else
    (void)path;
#endif
}

void integer_targets_test(int pipelines) {
    const char *tmp = getenv("TMPDIR") ? getenv("TMPDIR") : "/tmp";
    const unsigned long long id = (unsigned long long)plat_now_ns();
    char rec_rw[256], rec_fb[256], pre_dir[256];
    snprintf(rec_rw, sizeof rec_rw, "%s/t_core_vk_int_rw_%d_%d_%llx", tmp, pipelines, (int)getpid(), id);
    snprintf(rec_fb, sizeof rec_fb, "%s/t_core_vk_int_fb_%d_%d_%llx", tmp, pipelines, (int)getpid(), id);
    snprintf(pre_dir, sizeof pre_dir, "%s/t_core_vk_int_pre_%d_%d_%llx", tmp, pipelines, (int)getpid(), id);
    remove_dir_tree(rec_rw), remove_dir_tree(rec_fb), remove_dir_tree(pre_dir);

    Sph vh(CG_SHADER_VERTEX);
    vh.vtg_in(0), vh.vtg_pos_out();
    Stage vs = make_stage(CG_SHADER_VERTEX, vh.b, {ald(0, 0x80, 4), ast(0x70, 0, 4)});
    Sph ph(CG_SHADER_FRAGMENT);
    ph.b[0x48] |= 0xf;
    // Use >127 byte values and -5 (0xfffffffb) so signed/unsigned mismatches and dropped retypes cannot pass.
    Stage fi_u = make_stage(CG_SHADER_FRAGMENT, ph.b, {mov_int(0, 0xd5u), mov_int(1, 0x86u), mov_int(2, 0x07u), mov_int(3, 0xfeu)});
    Stage fi_s = make_stage(CG_SHADER_FRAGMENT, ph.b, {mov_int(0, 0xfffffffbu), mov_int(1, 0), mov_int(2, 0), mov_int(3, 0)});
    Stage ff = make_stage(CG_SHADER_FRAGMENT, ph.b, {mov_imm(0, 1.0f), mov_imm(1, 0.0f), mov_imm(2, 1.0f), mov_imm(3, 1.0f)});
    Sph ph2(CG_SHADER_FRAGMENT);
    ph2.b[0x48] |= 0xff;
    Stage fm = make_stage(CG_SHADER_FRAGMENT, ph2.b,
                          {mov_imm(0, 1.0f), mov_imm(1, 0.0f), mov_imm(2, 1.0f), mov_imm(3, 1.0f),
                           mov_int(4, 0xd5u), mov_int(5, 0), mov_int(6, 0), mov_int(7, 0)});

    auto run_once = [&](const char *cache_dir) -> bool {
        memset(mem, 0, MEM_BYTES);
        dirty = 1;
        CgCoreConfig cfg;
        memset(&cfg, 0, sizeof cfg);
        cfg.device = CG_DEVICE_VULKAN, cfg.sync_pipelines = 1, cfg.pipelines = pipelines, cfg.no_standins = 1, cfg.cache_dir = cache_dir;
        CgCoreHost hst = {nullptr, written, quiet};
        const char *why = "";
        CgCore *c = cg_core_create(&cfg, &hst, &why);
        if (!c) return false;
        cg_core_pool_add(c, A(0), MEM_BYTES, 1);
        CgStageCode su[2] = {{CG_STAGE_VS, vs.ctl.data(), vs.code.data(), (uint32_t)vs.code.size(), (uint32_t)vs.ctl.size()},
                             {CG_STAGE_FS, fi_u.ctl.data(), fi_u.code.data(), (uint32_t)fi_u.code.size(), (uint32_t)fi_u.ctl.size()}};
        CgStageCode ss[2] = {su[0], {CG_STAGE_FS, fi_s.ctl.data(), fi_s.code.data(), (uint32_t)fi_s.code.size(), (uint32_t)fi_s.ctl.size()}};
        CgStageCode sf[2] = {su[0], {CG_STAGE_FS, ff.ctl.data(), ff.code.data(), (uint32_t)ff.code.size(), (uint32_t)ff.ctl.size()}};
        CgStageCode sm[2] = {su[0], {CG_STAGE_FS, fm.ctl.data(), fm.code.data(), (uint32_t)fm.code.size(), (uint32_t)fm.ctl.size()}};
        const uint32_t prog_u = cg_core_program(c, su, 2), prog_s = cg_core_program(c, ss, 2);
        const uint32_t prog_f = cg_core_program(c, sf, 2), prog_m = cg_core_program(c, sm, 2);
        const uint64_t VB = 3 << 20;
        const float vtx[3][4] = {{-1, -1, 0, 1}, {3, -1, 0, 1}, {-1, 3, 0, 1}};
        memcpy(mem + VB, vtx, sizeof vtx);
        dirty = 1;

        static const struct { uint32_t format, bpp, is_int, kind; } cases[] = {
            {0x03, 1, 1, 0}, {0x27, 4, 1, 0}, {0x0c, 4, 1, 1}, {0x25, 4, 0, 2}};
        uint32_t got[4] = {};
        for (int k = 0; k < 4; k++) {
            CgImage im = image();
            im.addr = A(IMG_OFF + (uint64_t)k * 0x10000), im.format = cases[k].format;
            im.stride = 64 * cases[k].bpp, im.size = 64 * im.stride, im.layer_size = im.size;
            r.start();
            CgRecTargets *t = r.put<CgRecTargets>(CG_REC_TARGETS);
            t->ncolor = 1, t->has_color[0] = 1, t->color[0] = im, t->color_view[0] = whole();
            CgRecClearColor *cl = r.put<CgRecClearColor>(CG_REC_CLEAR_COLOR);
            cl->slot = 0, cl->mask = 0xf, cl->is_int = cases[k].is_int;
            cl->c.u[0] = cl->c.u[1] = cl->c.u[2] = cl->c.u[3] = cases[k].is_int ? 0x33 : 0;
            CgRecViewports *vp = r.put<CgRecViewports>(CG_REC_VIEWPORTS);
            vp->first = 0, vp->n = 1, vp->v[0][0] = 0, vp->v[0][1] = 0, vp->v[0][2] = 64, vp->v[0][3] = 64;
            CgRecVattr *va = r.put<CgRecVattr>(CG_REC_VATTR);
            va->first = 0, va->n = 1, va->a[0] = CgVattr{0x2e, 0, 0};
            CgRecVstream *vst = r.put<CgRecVstream>(CG_REC_VSTREAM);
            vst->first = 0, vst->n = 1, vst->stride[0] = 16;
            CgRecVbuf *vb = r.put<CgRecVbuf>(CG_REC_VBUF);
            vb->first = 0, vb->n = 1, vb->r[0] = CgRange{A(VB), sizeof vtx};
            CgRecProgram *pr = r.put<CgRecProgram>(CG_REC_PROGRAM);
            pr->program = cases[k].kind == 0 ? prog_u : cases[k].kind == 1 ? prog_s : prog_f, pr->stages = 1 | 2;
            draw();
            submit(c);
            CgCoreFrameStats last;
            cg_core_stats(c, &last, nullptr);
            T_EQ_U64(last.draws_skipped, 0);
            static uint8_t px[64 * 64 * 4];
            memset(px, 0xee, sizeof px);
            CgView vw = whole();
            CgRegion rg = {0, 0, 0, 64, 64, 1};
            T_CHECK(cg_core_read_image(c, &im, &vw, &rg, px, im.stride, sizeof px));
            memcpy(&got[k], px + (32 * 64 + 32) * cases[k].bpp, cases[k].bpp);
        }
        T_EQ_U64(got[0], 0xd5u);          // R8UI: >127 byte value
        T_EQ_U64(got[1], 0xfe0786d5u);    // RGBA8UI: four registers' bits
        T_EQ_U64(got[2], 0xfffffffbu);    // R32I: -5
        T_EQ_U64(got[3], 0xffff00ffu);    // RGBA8: floats as before

        // Mixed MRT (RGBA8 float + R8UI uint), then the same program back into pure float (verifies shader-object rebind).
        uint32_t mrt0 = 0, mrt1 = 0, pure0 = 0;
        for (int pass = 0; pass < 2; pass++) {
            CgImage im0 = image(), im1 = image();
            im0.addr = A(IMG_OFF + (uint64_t)(4 + pass * 2) * 0x10000), im0.format = 0x25;
            im0.stride = 64 * 4, im0.size = 64 * im0.stride, im0.layer_size = im0.size;
            im1.addr = A(IMG_OFF + (uint64_t)(5 + pass * 2) * 0x10000), im1.format = pass == 0 ? 0x03 : 0x25;
            const uint32_t bpp1 = pass == 0 ? 1 : 4;
            im1.stride = 64 * bpp1, im1.size = 64 * im1.stride, im1.layer_size = im1.size;
            r.start();
            CgRecTargets *t = r.put<CgRecTargets>(CG_REC_TARGETS);
            t->ncolor = 2, t->has_color[0] = t->has_color[1] = 1;
            t->color[0] = im0, t->color_view[0] = whole();
            t->color[1] = im1, t->color_view[1] = whole();
            for (int slot = 0; slot < 2; slot++) {
                CgRecClearColor *cl = r.put<CgRecClearColor>(CG_REC_CLEAR_COLOR);
                cl->slot = slot, cl->mask = 0xf, cl->is_int = pass == 0 && slot == 1;
                cl->c.u[0] = cl->c.u[1] = cl->c.u[2] = cl->c.u[3] = cl->is_int ? 0x33 : 0;
            }
            CgRecViewports *vp = r.put<CgRecViewports>(CG_REC_VIEWPORTS);
            vp->first = 0, vp->n = 1, vp->v[0][0] = 0, vp->v[0][1] = 0, vp->v[0][2] = 64, vp->v[0][3] = 64;
            CgRecVattr *va = r.put<CgRecVattr>(CG_REC_VATTR);
            va->first = 0, va->n = 1, va->a[0] = CgVattr{0x2e, 0, 0};
            CgRecVstream *vst = r.put<CgRecVstream>(CG_REC_VSTREAM);
            vst->first = 0, vst->n = 1, vst->stride[0] = 16;
            CgRecVbuf *vb = r.put<CgRecVbuf>(CG_REC_VBUF);
            vb->first = 0, vb->n = 1, vb->r[0] = CgRange{A(VB), sizeof vtx};
            CgRecProgram *pr = r.put<CgRecProgram>(CG_REC_PROGRAM);
            pr->program = prog_m, pr->stages = 1 | 2;
            draw();
            submit(c);
            CgCoreFrameStats last;
            cg_core_stats(c, &last, nullptr);
            T_EQ_U64(last.draws_skipped, 0);
            static uint8_t px[64 * 64 * 4];
            CgView vw = whole();
            CgRegion rg = {0, 0, 0, 64, 64, 1};
            memset(px, 0xee, sizeof px);
            T_CHECK(cg_core_read_image(c, &im0, &vw, &rg, px, im0.stride, sizeof px));
            memcpy(pass == 0 ? &mrt0 : &pure0, px + (32 * 64 + 32) * 4, 4);
            if (pass == 0) {
                memset(px, 0xee, sizeof px);
                T_CHECK(cg_core_read_image(c, &im1, &vw, &rg, px, im1.stride, sizeof px));
                memcpy(&mrt1, px + (32 * 64 + 32) * bpp1, bpp1);
            }
        }
        T_EQ_U64(mrt0, 0xffff00ffu);
        T_EQ_U64(mrt1, 0xd5u);
        T_EQ_U64(pure0, 0xffff00ffu);
        if (cache_dir == rec_rw)
            printf("t_core_vk: integer_targets%s: R8UI %#x, RGBA8UI %#x, R32I %#x, RGBA8 %#x, MRT %#x+%#x\n",
                   pipelines ? " (pipelines)" : "", got[0], got[1], got[2], got[3], mrt0, mrt1);
        cg_core_destroy(c);
        return true;
    };

    set_env("CG_SHADER_NO_INT_REWRITE", nullptr);
    if (!run_once(rec_rw)) return;
    const size_t rw_entries = count_translation_entries(rec_rw);
    T_EQ_U64(rw_entries, 5);   // 5 base stages only: VS, fi_u, fi_s, ff, fm (no typed retranslations)

    set_env("CG_SHADER_NO_INT_REWRITE", "1");
    T_CHECK(run_once(rec_fb));
    set_env("CG_SHADER_NO_INT_REWRITE", nullptr);
    const size_t fb_entries = count_translation_entries(rec_fb);
    T_EQ_U64(fb_entries, 8);   // +3 retranslated variants: fi_u(uint), fi_s(sint), fm(float+uint)

    // Prebuild shader-object integer draws into sobin and verify the second prebuild compiles nothing.
    if (!pipelines) {
        CgCoreConfig cfg{};
        cfg.device = CG_DEVICE_VULKAN, cfg.sync_pipelines = 1, cfg.pipelines = 0, cfg.cache_dir = pre_dir;
        CgCoreHost hst = {nullptr, written, quiet};
        const char *why = "";
        CgCore *c = cg_core_create(&cfg, &hst, &why);
        if (c) {
            CgCorePrebuildStats p1{}, p2{};
            const std::string manifest = std::string(rec_rw) + "/manifest.txt";
            T_CHECK(cg_core_prebuild(c, manifest.c_str(), 1, &p1));
            cg_core_destroy(c);
            if (p1.objects_compiled > 0) {
                T_EQ_U64(p1.draws, 6);
                T_EQ_U64(p1.skipped, 2);   // only the 2 pure-float draws skip; 4 integer draws warm typed shader objects
                c = cg_core_create(&cfg, &hst, &why);
                T_CHECK(c != nullptr);
                if (c) {
                    T_CHECK(cg_core_prebuild(c, manifest.c_str(), 1, &p2));
                    cg_core_destroy(c);
                    T_EQ_U64(p2.objects_compiled, 0);
                    T_EQ_U64(p2.objects_cached, p1.objects_compiled);
                }
            }
        }
    }
    remove_dir_tree(rec_rw), remove_dir_tree(rec_fb), remove_dir_tree(pre_dir);
}

// Colour outputs outside the pixel stage's output map are not written (nxnative's rendering.md, "No writes to colour
// outputs the shader does not write", "No writes to colour components outside the shader's output map"): a stage
// writing target 0's red, green and blue only, drawn with every channel enabled into two targets. Target 0's alpha and
// all of target 1 keep their clear value, as on the console (Vulkan leaves them undefined)
void color_outputs_test(int pipelines) {
    memset(mem, 0, MEM_BYTES);
    dirty = 1;
    CgCoreConfig cfg;
    memset(&cfg, 0, sizeof cfg);
    cfg.device = CG_DEVICE_VULKAN, cfg.sync_pipelines = 1, cfg.pipelines = pipelines;
    CgCoreHost hst = {nullptr, written, quiet};
    const char *why = "";
    CgCore *c = cg_core_create(&cfg, &hst, &why);
    if (!c) return;
    cg_core_pool_add(c, A(0), MEM_BYTES, 1);
    Sph vh(CG_SHADER_VERTEX);
    vh.vtg_in(0), vh.vtg_pos_out();
    Stage vs = make_stage(CG_SHADER_VERTEX, vh.b, {ald(0, 0x80, 4), ast(0x70, 0, 4)});
    Sph ph(CG_SHADER_FRAGMENT);
    ph.b[0x48] = 0x7;   // (output map: target 0's red, green and blue)
    Stage fs = make_stage(CG_SHADER_FRAGMENT, ph.b, {mov_imm(0, 1.0f), mov_imm(1, 0.0f), mov_imm(2, 1.0f)});
    CgStageCode sc[2] = {{CG_STAGE_VS, vs.ctl.data(), vs.code.data(), (uint32_t)vs.code.size(), (uint32_t)vs.ctl.size()},
                         {CG_STAGE_FS, fs.ctl.data(), fs.code.data(), (uint32_t)fs.code.size(), (uint32_t)fs.ctl.size()}};
    const uint32_t prog = cg_core_program(c, sc, 2);
    const uint64_t VB = 3 << 20;
    const float vtx[3][4] = {{-1, -1, 0, 1}, {3, -1, 0, 1}, {-1, 3, 0, 1}};
    memcpy(mem + VB, vtx, sizeof vtx);
    dirty = 1;
    CgImage im[2] = {image(), image()};
    im[1].addr = A(IMG_OFF + 0x10000);
    r.start();
    CgRecTargets *t = r.put<CgRecTargets>(CG_REC_TARGETS);
    t->ncolor = 2;
    for (int k = 0; k < 2; k++) t->has_color[k] = 1, t->color[k] = im[k], t->color_view[k] = whole();
    for (int k = 0; k < 2; k++) {
        CgRecClearColor *cl = r.put<CgRecClearColor>(CG_REC_CLEAR_COLOR);
        cl->slot = k, cl->mask = 0xf;
        for (int ch = 0; ch < 4; ch++) cl->c.f[ch] = 0.5f;
    }
    CgRecViewports *vp = r.put<CgRecViewports>(CG_REC_VIEWPORTS);
    vp->first = 0, vp->n = 1, vp->v[0][0] = 0, vp->v[0][1] = 0, vp->v[0][2] = 64, vp->v[0][3] = 64;
    CgRecVattr *va = r.put<CgRecVattr>(CG_REC_VATTR);
    va->first = 0, va->n = 1, va->a[0] = CgVattr{0x2e, 0, 0};
    CgRecVstream *vst = r.put<CgRecVstream>(CG_REC_VSTREAM);
    vst->first = 0, vst->n = 1, vst->stride[0] = 16;
    CgRecVbuf *vb = r.put<CgRecVbuf>(CG_REC_VBUF);
    vb->first = 0, vb->n = 1, vb->r[0] = CgRange{A(VB), sizeof vtx};
    CgRecProgram *pr = r.put<CgRecProgram>(CG_REC_PROGRAM);
    pr->program = prog, pr->stages = 1 | 2;
    draw();
    submit(c);
    CgCoreFrameStats last;
    cg_core_stats(c, &last, nullptr);
    T_EQ_U64(last.draws_skipped, 0);
    uint8_t got[2][4];
    for (int k = 0; k < 2; k++) {
        static uint8_t px[64 * 64 * 4];
        memset(px, 0xee, sizeof px);
        CgView vw = whole();
        CgRegion rg = {0, 0, 0, 64, 64, 1};
        T_CHECK(cg_core_read_image(c, &im[k], &vw, &rg, px, 256, sizeof px));
        memcpy(got[k], px + (32 * 64 + 32) * 4, 4);
    }
    auto half = [](uint8_t x) { return x == 127 || x == 128; };
    T_CHECK(got[0][0] == 255 && got[0][1] == 0 && got[0][2] == 255);
    T_CHECK(half(got[0][3]));   // (no alpha output)
    T_CHECK(half(got[1][0]) && half(got[1][1]) && half(got[1][2]) && half(got[1][3]));   // (no output for target 1)
    printf("t_core_vk: color_outputs%s: target 0 %u %u %u %u, target 1 %u %u %u %u\n", pipelines ? " (pipelines)" : "",
           got[0][0], got[0][1], got[0][2], got[0][3], got[1][0], got[1][1], got[1][2], got[1][3]);
    cg_core_destroy(c);
}

// Whether the SPIR-V decorates its BuiltIn Position variable Invariant (OpDecorate 71: BuiltIn 11 Position 0, Invariant 18)
int position_is_invariant(const uint32_t *spv, size_t words) {
    std::vector<uint32_t> pos, inv;
    for (size_t at = 5; spv && at < words;) {
        const uint32_t len = spv[at] >> 16;
        if (!len) break;
        if ((spv[at] & 0xffff) == 71 && len >= 3) {
            if (spv[at + 2] == 11 && len >= 4 && spv[at + 3] == 0) pos.push_back(spv[at + 1]);
            if (spv[at + 2] == 18) inv.push_back(spv[at + 1]);
        }
        at += len;
    }
    for (uint32_t p : pos)
        for (uint32_t i : inv)
            if (p == i) return 1;
    return 0;
}

// Position invariance (nxnative's shaders.md, "Position invariance across shaders"): a depth pre-pass and a later pass
// with other vertex code and depth EQUAL rely on the same position math giving the same depth, as on Maxwell; Metal
// gives it only for a position marked invariant. The core's translator host (from the device) decorates gl_Position
// Invariant on every device but NVIDIA's, whose GPUs evaluate the same math the same way
void position_invariant_test() {
    CgCore *c = make(0);   // (the translator's host is the device's from here on)
    if (!c) return;
    const int nvidia = strstr(cg_core_device_name(c), "NVIDIA") != nullptr;
    Sph vh(CG_SHADER_VERTEX);
    vh.vtg_in(0), vh.vtg_pos_out();
    Stage vs = make_stage(CG_SHADER_VERTEX, vh.b, {ald(0, 0x80, 4), ast(0x70, 0, 4)});
    CgShaderCode code = {vs.ctl.data(), vs.code.data(), (uint32_t)vs.code.size(), 0};
    CgShaderResult *res = nullptr;
    T_EQ_U64(cg_shader_translate(&code, nullptr, nullptr, 0, &res), CG_SHADER_OK);
    size_t words = 0;
    const uint32_t *spv = cg_shader_spirv(res, &words);
    const int invariant = position_is_invariant(spv, words);
    T_EQ_U64(invariant, !nvidia);
    cg_shader_free(res);
    cg_core_destroy(c);
    printf("t_core_vk: position_invariant: gl_Position %s\n", invariant ? "invariant" : "not invariant");
}

// A NaN colour under a zero blend weight (nxnative's shaders.md, "A NaN colour under a zero blend weight"): NVN turns
// on the blender's "zero times anything is zero", so a pixel stage writing NaN with alpha 0 (here a flat generic's, so
// that no compiler folds it) under SRC_ALPHA / ONE_MINUS_SRC_ALPHA adds nothing; Apple's blender stores the NaN. On
// Metal devices the translator's NaN guard writes such a float output as 0, and the target keeps its value. An integer
// target's bits go as they are (its typed outputs are not guarded): a NaN's bits into R32I come out unchanged. A float
// target the pipeline does not blend is not guarded either (the console stores the NaN there too): its red is a NaN
void nan_guard_test(int pipelines) {
    memset(mem, 0, MEM_BYTES);
    dirty = 1;
    CgCoreConfig cfg;
    memset(&cfg, 0, sizeof cfg);
    cfg.device = CG_DEVICE_VULKAN, cfg.sync_pipelines = 1, cfg.pipelines = pipelines;
    CgCoreHost hst = {nullptr, written, quiet};
    const char *why = "";
    CgCore *c = cg_core_create(&cfg, &hst, &why);
    if (!c) return;
    const int apple = strstr(cg_core_device_name(c), "Apple") != nullptr;   // (KosmicKrisp, MoltenVK: the guard)
    cg_core_pool_add(c, A(0), MEM_BYTES, 1);
    Sph vh(CG_SHADER_VERTEX);
    vh.vtg_in(0), vh.vtg_in(1), vh.vtg_pos_out(), vh.vtg_out(0);
    Stage vs = make_stage(CG_SHADER_VERTEX, vh.b, {ald(0, 0x80, 4), ast(0x70, 0, 4), ald(4, 0x90, 4), ast(0x80, 4, 4)});
    Sph ph(CG_SHADER_FRAGMENT);
    ph.b[0x48] |= 0xf;
    Sph fh = ph;
    fh.b[0x18] = 0x55;   // generic 0 constant: the colour the vertices carry, NaN red and alpha 0 (known only at run time)
    Stage fs = make_stage(CG_SHADER_FRAGMENT, fh.b, {ipa(0, 0x80), ipa(1, 0x84), ipa(2, 0x88), ipa(3, 0x8c)});
    Stage fi = make_stage(CG_SHADER_FRAGMENT, ph.b, {mov_int(0, 0xffc00001u), mov_int(1, 0), mov_int(2, 0), mov_int(3, 0)});
    CgStageCode sf[2] = {{CG_STAGE_VS, vs.ctl.data(), vs.code.data(), (uint32_t)vs.code.size(), (uint32_t)vs.ctl.size()},
                         {CG_STAGE_FS, fs.ctl.data(), fs.code.data(), (uint32_t)fs.code.size(), (uint32_t)fs.ctl.size()}};
    CgStageCode si[2] = {sf[0], {CG_STAGE_FS, fi.ctl.data(), fi.code.data(), (uint32_t)fi.code.size(), (uint32_t)fi.ctl.size()}};
    const uint32_t prog_f = cg_core_program(c, sf, 2), prog_i = cg_core_program(c, si, 2);
    const uint64_t VB = 3 << 20;
    float vtx[3][8] = {{-1, -1, 0, 1, 0, 1, 0.25f, 0}, {3, -1, 0, 1, 0, 1, 0.25f, 0}, {-1, 3, 0, 1, 0, 1, 0.25f, 0}};
    const uint32_t nan_bits = 0x7fc00000u;
    for (auto &v : vtx) memcpy(&v[4], &nan_bits, 4);
    memcpy(mem + VB, vtx, sizeof vtx);
    dirty = 1;
    // RGBA32F blended, R32I blended, RGBA32F not blended
    static const struct { uint32_t format, bpp, is_int, blend; } cases[] = {{0x2e, 16, 0, 1}, {0x0c, 4, 1, 1}, {0x2e, 16, 0, 0}};
    uint32_t got[3][4] = {};
    for (int k = 0; k < 3; k++) {
        CgImage im = image();
        im.addr = A(IMG_OFF + (uint64_t)k * 0x40000), im.format = cases[k].format;
        im.stride = 64 * cases[k].bpp, im.size = 64 * im.stride, im.layer_size = im.size;
        r.start();
        CgRecTargets *t = r.put<CgRecTargets>(CG_REC_TARGETS);
        t->ncolor = 1, t->has_color[0] = 1, t->color[0] = im, t->color_view[0] = whole();
        CgRecClearColor *cl = r.put<CgRecClearColor>(CG_REC_CLEAR_COLOR);
        cl->slot = 0, cl->mask = 0xf, cl->is_int = cases[k].is_int;
        for (int ch = 0; ch < 4; ch++) {
            if (cases[k].is_int) cl->c.u[ch] = 0x33;
            else cl->c.f[ch] = 0.5f;
        }
        CgRecViewports *vp = r.put<CgRecViewports>(CG_REC_VIEWPORTS);
        vp->first = 0, vp->n = 1, vp->v[0][0] = 0, vp->v[0][1] = 0, vp->v[0][2] = 64, vp->v[0][3] = 64;
        CgRecVattr *va = r.put<CgRecVattr>(CG_REC_VATTR);
        va->first = 0, va->n = 2, va->a[0] = CgVattr{0x2e, 0, 0}, va->a[1] = CgVattr{0x2e, 16, 0};
        CgRecVstream *vst = r.put<CgRecVstream>(CG_REC_VSTREAM);
        vst->first = 0, vst->n = 1, vst->stride[0] = 32;
        CgRecVbuf *vb = r.put<CgRecVbuf>(CG_REC_VBUF);
        vb->first = 0, vb->n = 1, vb->r[0] = CgRange{A(VB), sizeof vtx};
        CgRecState *bl = r.put<CgRecState>(CG_REC_STATE);   // SRC_ALPHA, ONE_MINUS_SRC_ALPHA, ADD for both
        bl->kind = CG_STATE_BLEND, bl->v[0] = 0, bl->v[1] = 5, bl->v[2] = 6, bl->v[3] = 5, bl->v[4] = 6, bl->v[5] = 1, bl->v[6] = 1;
        CgRecState *co = r.put<CgRecState>(CG_REC_STATE);
        co->kind = CG_STATE_COLOR, co->v[0] = cases[k].blend, co->v[1] = 3, co->v[2] = 8;   // (blending for target 0)
        CgRecProgram *pr = r.put<CgRecProgram>(CG_REC_PROGRAM);
        pr->program = cases[k].is_int ? prog_i : prog_f, pr->stages = 1 | 2;
        draw();
        CgRecState *off = r.put<CgRecState>(CG_REC_STATE);
        off->kind = CG_STATE_COLOR, off->v[0] = 0, off->v[1] = 3, off->v[2] = 8;   // (the next tests' state: no blending)
        submit(c);
        CgCoreFrameStats last;
        cg_core_stats(c, &last, nullptr);
        T_EQ_U64(last.draws_skipped, 0);
        static uint8_t px[64 * 64 * 16];
        memset(px, 0xee, sizeof px);
        CgView vw = whole();
        CgRegion rg = {0, 0, 0, 64, 64, 1};
        T_CHECK(cg_core_read_image(c, &im, &vw, &rg, px, im.stride, sizeof px));
        memcpy(got[k], px + (32 * 64 + 32) * cases[k].bpp, cases[k].bpp);
    }
    float f[4];
    memcpy(f, got[0], sizeof f);
    if (apple)   // (other devices' blenders: printed, not checked; they get no guard)
        for (int ch = 0; ch < 4; ch++) T_CHECK(f[ch] == 0.5f);
    T_EQ_U64(got[1][0], 0xffc00001u);   // R32I: the register's bits, a NaN's as a float, not guarded
    float u[4];
    memcpy(u, got[2], sizeof u);
    if (apple) T_CHECK(u[0] != u[0]);   // not blended: the NaN stored (Apple devices draw through pipelines)
    printf("t_core_vk: nan_guard%s: RGBA32F %g %g %g %g (0.5 kept: %s), R32I %#x, unblended red %g\n",
           pipelines ? " (pipelines)" : "", f[0], f[1], f[2], f[3], f[0] == 0.5f ? "yes" : "no", got[1][0], u[0]);
    cg_core_destroy(c);
}

// Store actions (gfx/core/pass.cpp): a pass that loads the target and never writes it (channel mask 0) is not stored
// (STORE_OP_NONE), and the target keeps what an earlier pass drew; the next pass that writes it is stored again.
void store_keep_test() {
    memset(mem, 0, MEM_BYTES);
    dirty = 1;
    CgCoreConfig cfg;
    memset(&cfg, 0, sizeof cfg);
    cfg.device = CG_DEVICE_VULKAN, cfg.sync_pipelines = 1;
    CgCoreHost hst = {nullptr, written, quiet};
    const char *why = "";
    CgCore *c = cg_core_create(&cfg, &hst, &why);
    if (!c) return;
    cg_core_pool_add(c, A(0), MEM_BYTES, 1);
    Sph vh(CG_SHADER_VERTEX);
    vh.vtg_in(0), vh.vtg_pos_out();
    Stage vs = make_stage(CG_SHADER_VERTEX, vh.b, {ald(0, 0x80, 4), ast(0x70, 0, 4)});
    Sph ph(CG_SHADER_FRAGMENT);
    ph.b[0x48] |= 0xf;
    auto ldc0 = [](uint64_t rd, uint64_t off) -> Insn { return {0xb82 | G7 | rd << 16 | RZ << 24 | off << 38, 4ull << 9}; };
    Stage fs = make_stage(CG_SHADER_FRAGMENT, ph.b, {ldc0(0, 0x600), ldc0(1, 0x610), ldc0(2, 0x620), ldc0(3, 0x630)});
    CgStageCode sc[2] = {{CG_STAGE_VS, vs.ctl.data(), vs.code.data(), (uint32_t)vs.code.size(), (uint32_t)vs.ctl.size()},
                         {CG_STAGE_FS, fs.ctl.data(), fs.code.data(), (uint32_t)fs.code.size(), (uint32_t)fs.ctl.size()}};
    uint32_t prog = cg_core_program(c, sc, 2);
    const uint64_t VB = 3 << 20;
    const float vtx[3][4] = {{-1, -1, 0, 1}, {3, -1, 0, 1}, {-1, 3, 0, 1}};
    memcpy(mem + VB, vtx, sizeof vtx);
    dirty = 1;
    r.start();
    targets();
    CgRecClearColor *k = r.put<CgRecClearColor>(CG_REC_CLEAR_COLOR);
    k->slot = 0, k->mask = 0xf;
    CgRecViewports *vp = r.put<CgRecViewports>(CG_REC_VIEWPORTS);
    vp->first = 0, vp->n = 1, vp->v[0][0] = 0, vp->v[0][1] = 0, vp->v[0][2] = 64, vp->v[0][3] = 64;
    CgRecVattr *va = r.put<CgRecVattr>(CG_REC_VATTR);
    va->first = 0, va->n = 1, va->a[0] = CgVattr{0x2e, 0, 0};
    CgRecVstream *vst = r.put<CgRecVstream>(CG_REC_VSTREAM);
    vst->first = 0, vst->n = 1, vst->stride[0] = 16;
    CgRecVbuf *vb = r.put<CgRecVbuf>(CG_REC_VBUF);
    vb->first = 0, vb->n = 1, vb->r[0] = CgRange{A(VB), sizeof vtx};
    CgRecProgram *pr = r.put<CgRecProgram>(CG_REC_PROGRAM);
    pr->program = prog, pr->stages = 1 | 2;
    CgRecConst *bank = r.put<CgRecConst>(CG_REC_CONST, 0x800);
    bank->stage = CG_STAGE_FS, bank->bank = 0, bank->size = 0x800;
    uint8_t *b = (uint8_t *)(bank + 1);
    memset(b, 0, 0x800);
    const float words[4] = {1.0f, 0.25f, 0.5f, 0.75f};
    for (int i = 0; i < 4; i++) memcpy(b + 0x600 + 0x10 * i, &words[i], 4);
    draw();
    submit(c);
    static uint8_t px[64 * 64 * 4];
    CgImage im = image();
    CgView vw = whole();
    CgRegion rg = {0, 0, 0, 64, 64, 1};
    // a pass with channel mask 0: loaded, not written, kept
    r.start();
    targets();
    CgRecState *m = r.put<CgRecState>(CG_REC_STATE);
    m->kind = CG_STATE_CHMASK, m->v[0] = 0;
    draw();
    submit(c);
    CgCoreFrameStats last;
    cg_core_stats(c, &last, nullptr);
    T_CHECK(last.stores_kept >= 1);
    T_CHECK(cg_core_read_image(c, &im, &vw, &rg, px, 256, sizeof px));
    const uint8_t *p = px + (32 * 64 + 32) * 4;
    T_CHECK(p[0] == 255 && abs((int)p[1] - 64) <= 1 && abs((int)p[2] - 128) <= 1 && abs((int)p[3] - 191) <= 1);
    // a pass that clears it: stored
    r.start();
    targets();
    m = r.put<CgRecState>(CG_REC_STATE);
    m->kind = CG_STATE_CHMASK, m->v[0] = 0xffffffffu;
    CgRecClearColor *k2 = r.put<CgRecClearColor>(CG_REC_CLEAR_COLOR);
    k2->slot = 0, k2->mask = 0xf;
    submit(c);
    T_CHECK(cg_core_read_image(c, &im, &vw, &rg, px, 256, sizeof px));
    T_CHECK(p[0] == 0 && p[1] == 0 && p[2] == 0 && p[3] == 0);
    printf("t_core_vk: store_keep: an unwritten loaded target kept its pixels (%llu kept), a cleared one stored\n",
           (unsigned long long)last.stores_kept);
    cg_core_destroy(c);
}

// Rule 6 on the GPU (gfx/core/pass.cpp): NVN 2's handles read from the uniform bytes. A pixel stage that fetches
// texel (0, 0) of the texture whose handle is c3[0] (TLD, LOD zero), the handles in uniform slot 0. Continue: two
// draws either side of a barrier, scissored to the left and right halves, fetch another texture (blue): one pass, the
// target all blue, as with the rule off (two passes). Split: a green draw, a barrier, then the right half fetches the
// target itself: the pass ends at the barrier, so the fetch reads the green the first draw stored (with the rule off
// the draws stay in one pass and the fetch is a feedback read the device need not order).
Insn tld_c3(uint64_t rd, uint64_t word = 0) {   // TLD.LZ Rd, RZ (coordinates 0, 0), c[3][word], 2D
    return {0xb66 | G7 | rd << 16 | RZ << 24 | RZ << 32 | word << 40 | 3ull << 54 | 1ull << 61,
            RZ | 0xfull << 8 | 7ull << 17 | 1ull << 23};
}
void handles_case(int no_handles, int split, uint8_t *px, uint64_t *passes, uint64_t *splits,
                  bool import_change = false) {
    memset(mem, 0, MEM_BYTES);
    const uint64_t TX = IMG_OFF + (64 << 10), HB = 2 << 20, VB = 3 << 20;
    for (int i = 0; i < 64 * 64; i++) mem[TX + 4 * i + 2] = 255, mem[TX + 4 * i + 3] = 255;   // blue
    dirty = 1;
    CgCoreConfig cfg;
    memset(&cfg, 0, sizeof cfg);
    cfg.device = CG_DEVICE_VULKAN, cfg.sync_pipelines = 1, cfg.no_handles = no_handles;
    CgCoreHost hst = {nullptr, written, quiet};
    const char *why = "";
    if (import_change) cfg.mem_mode = CG_MEM_IMPORT, cfg.mem_no_placed = 1, cfg.guest_pages = 1;
    CgCore *c = import_change ? nullptr : cg_core_create(&cfg, &hst, &why);
    cg::Backend *be = import_change ? cg::vk_backend_new(&cfg, &hst, &why) : nullptr;
    if (!c && !be) return;
    cg::Vk *vk = be ? static_cast<cg::Vk *>(be->self) : nullptr;
    cg::Bindless bt;
    cg::Programs *programs = nullptr;
    if (be) {
        be->pool_add(vk, A(0), MEM_BYTES, CG_POOL_CPU_VISIBLE, nullptr);
        if (!vk->gpages || vk->pools.empty() || vk->pools[0].kind != cg::POOL_IMPORTED) {
            puts("t_core_vk: in-pass refresh skipped (no host import with guest addresses)");
            be->destroy(vk);
            return;
        }
        vk->strict_import = vk->import_stats = true;
        cg::ProgramsConfig pc{};
        pc.sync = 1;
        pc.build = be->program_build, pc.release = be->program_release, pc.be_self = vk;
        programs = cg::programs_new(pc);
        be->set_programs(vk, programs);
    } else cg_core_pool_add(c, A(0), MEM_BYTES, 1);
    CgImage rt = image(), tx = image();
    tx.addr = A(TX);
    CgView vw = whole();
    if (be) {
        bt.set_texture(21, &tx, &vw);
        CgImage cold = tx;
        cold.addr = A(TX + 65536);
        bt.set_texture(23, &cold, &vw);
    }
    else {
        cg_core_texture(c, 21, &tx, &vw);
        cg_core_texture(c, 22, &rt, &vw);
    }
    const uint32_t ids[2] = {21, 22};
    memcpy(mem + HB, &ids[0], 4), memcpy(mem + HB + 0x100, &ids[1], 4);
    const uint64_t store = A(TX);
    if (be) memcpy(mem + HB + 8, &store, sizeof store);
    Sph vh(CG_SHADER_VERTEX);
    vh.vtg_in(0), vh.vtg_pos_out();
    Stage vs = make_stage(CG_SHADER_VERTEX, vh.b, {ald(0, 0x80, 4), ast(0x70, 0, 4)});
    Sph ph(CG_SHADER_FRAGMENT);
    ph.b[0x48] |= 0xf;
    Stage fs_tld = make_stage(CG_SHADER_FRAGMENT, ph.b, {tld_c3(0)});
    Stage fs_green = be
        ? make_stage(CG_SHADER_FRAGMENT, ph.b, {ldc(4, 3, 8, 1), mov_int(0, 0xff00ff00), stg(4, 0, 0),
                                               mov_imm(0, 1), mov_imm(1, 0), mov_imm(2, 0), mov_imm(3, 1)})
        : make_stage(CG_SHADER_FRAGMENT, ph.b, {mov_imm(0, 0), mov_imm(1, 1), mov_imm(2, 0), mov_imm(3, 1)});
    uint32_t prog[2];
    for (int i = 0; i < 2; i++) {
        const Stage &f = i ? fs_green : fs_tld;
        CgStageCode sc[2] = {{CG_STAGE_VS, vs.ctl.data(), vs.code.data(), (uint32_t)vs.code.size(), (uint32_t)vs.ctl.size()},
                             {CG_STAGE_FS, f.ctl.data(), f.code.data(), (uint32_t)f.code.size(), (uint32_t)f.ctl.size()}};
        prog[i] = be ? cg::programs_add(programs, sc, 2) : cg_core_program(c, sc, 2);
        if (be) T_CHECK(cg::programs_ready(programs, cg::programs_get(programs, prog[i]), 1));
    }
    const float vtx[3][4] = {{-1, -1, 0, 1}, {3, -1, 0, 1}, {-1, 3, 0, 1}};
    memcpy(mem + VB, vtx, sizeof vtx);
    dirty = 1;
    auto use = [&](int p) {
        CgRecProgram *pr = r.put<CgRecProgram>(CG_REC_PROGRAM);
        pr->program = prog[p], pr->stages = 1 | 2;
    };
    auto handles = [&](int k) {
        CgRecBuf *b = r.put<CgRecBuf>(CG_REC_UBO);
        b->stage = CG_STAGE_FS, b->index = 0, b->r = CgRange{A(HB + 0x100 * (uint64_t)k), 256};
    };
    auto scissor = [&](int x) {
        CgRecScissors *k = r.put<CgRecScissors>(CG_REC_SCISSORS);
        k->first = 0, k->n = 1, k->r[0][0] = x, k->r[0][1] = 0, k->r[0][2] = x ? 32 : 64, k->r[0][3] = 64;
    };
    // Fresh images upload on admission. The synthetic host callback must not claim the rendered target was CPU-written.
    if (be) {
        dirty = 0;
        r.start();
        T_EQ_U64(execute_records(be, bt, 1, programs), 0);
        const char *defer = getenv("CG_VK_DEFER_IDLE_POOL_SYNC");
        if (!defer || atoi(defer)) {
            T_EQ_U64(bt.dirty_tex.size(), 2);
            T_CHECK(vk->pool_img.size() <= 21 || !vk->pool_img[21]);
        }
    }
    // (twice: the first frame translates the programs, which the builder then knows as ready)
    uint64_t view_words = 0;
    for (int frame = 0; frame < (be ? 3 : 2); frame++) {
        // The second shader store is in the same imported pool, but outside the sampled image.
        if (be && frame) {
            const uint64_t unrelated = A(TX + 65536);
            memcpy(mem + HB + 8, &unrelated, sizeof unrelated);
            if (frame == 2) {
                const uint32_t cold = 23;
                memcpy(mem + HB, &cold, sizeof cold);
            }
        }
        r.start();
        targets();
        CgRecClearColor *k = r.put<CgRecClearColor>(CG_REC_CLEAR_COLOR);
        k->slot = 0, k->mask = 0xf, k->c.f[0] = 1.0f, k->c.f[3] = 1.0f;   // red
        CgRecViewports *vp = r.put<CgRecViewports>(CG_REC_VIEWPORTS);
        vp->first = 0, vp->n = 1, vp->v[0][0] = 0, vp->v[0][1] = 0, vp->v[0][2] = 64, vp->v[0][3] = 64;
        CgRecVattr *va = r.put<CgRecVattr>(CG_REC_VATTR);
        va->first = 0, va->n = 1, va->a[0] = CgVattr{0x2e, 0, 0};
        CgRecVstream *vst = r.put<CgRecVstream>(CG_REC_VSTREAM);
        vst->first = 0, vst->n = 1, vst->stride[0] = 16;
        CgRecVbuf *vb = r.put<CgRecVbuf>(CG_REC_VBUF);
        vb->first = 0, vb->n = 1, vb->r[0] = CgRange{A(VB), sizeof vtx};
        if (be) {
            use(1), handles(0), scissor(0), draw();
            use(0), scissor(32), draw();
            if (frame == 1) draw(), draw();
        } else if (!split) {
            use(0), handles(0), scissor(0), draw();
            r.put<CgRecBarrier>(CG_REC_BARRIER)->bits = 0xf;
            scissor(32), draw();
        } else {
            use(1), handles(0), scissor(0), draw();
            r.put<CgRecBarrier>(CG_REC_BARRIER)->bits = 0xf;
            use(0), handles(1), scissor(32), draw();
        }
        if (be) {
            cg::Batch batch{};
            T_EQ_U64(execute_records(be, bt, frame + 2, programs, &batch, true), 0);
            T_CHECK(bt.dirty_tex.empty());
            const auto &m = batch.import_frame;
            view_words += m[cg::IF_VIEW_WORDS];
            T_EQ_U64(m[cg::IF_RECORDS], frame == 1 ? 4 : 2);
            T_EQ_U64(m[cg::IF_SAMPLED_RECORDS], 1);
            T_CHECK(m[cg::IF_SET0_BUILDS] > 0 && m[cg::IF_SET0_WRITES] > 0);
            T_CHECK(vk->import_write_seq && vk->seq_submitted > 1);
            if (frame == 1) {
                T_CHECK(m[cg::IF_VIEW_CHECKS] >= 3);
                T_CHECK(m[cg::IF_VIEW_WORDS] > 0 && m[cg::IF_VIEW_WORDS] <= 2);
                printf("t_core_vk: unchanged imported texture after unrelated shader store: %llu uploads, %llu bytes, %llu validated mips\n",
                       (unsigned long long)batch.texture_uploads, (unsigned long long)batch.texture_upload_bytes,
                       (unsigned long long)batch.texture_unchanged);
                T_EQ_U64(batch.texture_upload_bytes, 0);
                T_CHECK(batch.texture_unchanged <= 1);
                T_CHECK(vk->pool_img.size() > 23 && vk->pool_img[23] && vk->pool_img[23]->dirty);
            } else {
                T_EQ_U64(batch.texture_refresh[cg::TEX_SHADER].bytes, tx.size);
            }
        } else submit(c);
    }
    CgRegion rg = {0, 0, 0, 64, 64, 1};
    if (be) {
        T_CHECK(view_words > 0);
        T_EQ_U64(mem[TX + 1], 255);
        T_EQ_U64(mem[TX + 65536 + 1], 255);
        T_CHECK(be->read_image(vk, &rt, &vw, &rg, px, 256, 64 * 256));
        T_CHECK(px[0] == 255 && px[1] == 0 && px[2] == 0);
        T_CHECK(px[32 * 4] == 0 && px[32 * 4 + 1] == 255 && px[32 * 4 + 2] == 0);
        cg::programs_stop(programs);
        cg::programs_free(programs);
        be->destroy(vk);
        return;
    }
    CgCoreFrameStats last;
    cg_core_stats(c, &last, nullptr);
    *passes = last.passes, *splits = last.splits_barrier;
    T_CHECK(cg_core_read_image(c, &rt, &vw, &rg, px, 256, 64 * 256));
    cg_core_destroy(c);
}
void handles_test() {
    static uint8_t on[64 * 64 * 4], off[64 * 64 * 4];
    uint64_t p_on = 0, p_off = 0, s_on = 0, s_off = 0;
    handles_case(0, 0, on, &p_on, &s_on);
    handles_case(1, 0, off, &p_off, &s_off);
    printf("t_core_vk: handles: continue %llu passes (%llu with the rule off), pixel %u %u %u %u\n", (unsigned long long)p_on,
           (unsigned long long)p_off, on[0], on[1], on[2], on[3]);
    T_EQ_U64(p_on, 1);
    T_EQ_U64(p_off, 2);
    T_EQ_U64(s_off, 1);
    int all_blue = 1;
    for (int i = 0; i < 64 * 64; i++) all_blue &= on[4 * i] == 0 && on[4 * i + 1] == 0 && on[4 * i + 2] == 255 && on[4 * i + 3] == 255;
    T_CHECK(all_blue);
    T_CHECK(!memcmp(on, off, sizeof on));
    handles_case(0, 1, on, &p_on, &s_on);
    printf("t_core_vk: handles: split %llu passes, %llu after the barrier, right half %u %u %u %u\n", (unsigned long long)p_on,
           (unsigned long long)s_on, on[4 * 40], on[4 * 40 + 1], on[4 * 40 + 2], on[4 * 40 + 3]);
    T_EQ_U64(p_on, 2);
    T_EQ_U64(s_on, 1);
    int all_green = 1;
    for (int i = 0; i < 64 * 64; i++) all_green &= on[4 * i] == 0 && on[4 * i + 1] == 255 && on[4 * i + 2] == 0 && on[4 * i + 3] == 255;
    T_CHECK(all_green);
    handles_case(0, 0, on, &p_on, &s_on, true);
}

// CG_POOL_NO_CPU_WRITE (NVN CPU_NO_ACCESS): the pool's bytes go up with the first batch (a copy out of it reads them),
// and later batches no longer ask for its written pages
void no_cpu_write_test() {
    memset(mem, 0, MEM_BYTES);
    const uint64_t HALF = MEM_BYTES / 2;
    for (int i = 0; i < 64; i++) mem[HALF + i] = (uint8_t)(0xa0 + i);
    dirty = 1;
    CgCoreConfig cfg;
    memset(&cfg, 0, sizeof cfg);
    cfg.device = CG_DEVICE_VULKAN;
    CgCoreHost hst = {nullptr, written, quiet};
    const char *why = "";
    CgCore *c = cg_core_create(&cfg, &hst, &why);
    if (!c) return;
    T_CHECK(cg_core_pool_add_flags(c, A(0), HALF, CG_POOL_CPU_VISIBLE));
    T_CHECK(cg_core_pool_add_flags(c, A(HALF), HALF, CG_POOL_CPU_VISIBLE | CG_POOL_NO_CPU_WRITE));
    watch_addr = A(HALF), watch_asks = 0;
    uint64_t asks_first = 0;
    for (int b = 0; b < 3; b++) {
        r.start();
        CgRecCopyBuf *k = r.put<CgRecCopyBuf>(CG_REC_COPY_BUF);
        k->src = A(HALF), k->dst = A(0x1000 + 0x100 * (uint64_t)b), k->size = 64;
        submit(c);
        if (!b) asks_first = watch_asks;
    }
    int same = 1;
    for (int b = 0; b < 3; b++) same &= !memcmp(mem + 0x1000 + 0x100 * b, mem + HALF, 64);
    printf("t_core_vk: no_cpu_write: copies %s, its pages asked %llu times in the first batch, %llu after\n",
           same ? "have its bytes" : "WRONG", (unsigned long long)asks_first, (unsigned long long)(watch_asks - asks_first));
    T_CHECK(same);
    T_EQ_U64(watch_asks - asks_first, 0);
    watch_addr = 0;
    cg_core_destroy(c);
}

// Resetting the page for the first pool must leave the second pool's mirror up to date.
void shared_watch_page_test() {
    constexpr uint64_t half = 2048;
    for (int spans : {0, 1}) {
        unsigned asks = 0;
        CgCoreHost host = {&asks, [](void *user, uint64_t addr, uint64_t size, uint64_t *pages, uint64_t max) {
            ++*static_cast<unsigned *>(user);
            return written(nullptr, addr, size, pages, max);
        }, quiet, spans ? +[](void *) { return 1; } : nullptr};
        memset(mem, 0, 4096);
        CgCoreConfig cfg{};
        cfg.device = CG_DEVICE_VULKAN, cfg.mem_mode = CG_MEM_MIRROR;
        const char *why = "";
        CgCore *c = cg_core_create(&cfg, &host, &why);
        T_CHECK(c != nullptr);
        if (!c) return;
        T_CHECK(cg_core_pool_add_flags(c, A(0), half, CG_POOL_CPU_VISIBLE));
        T_CHECK(cg_core_pool_add_flags(c, A(half), half, CG_POOL_CPU_VISIBLE));
        for (int batch = 0; batch < 2; batch++) {
            if (batch) memset(mem + half, 0x5a, 64);
            dirty = 1;
            r.start();
            for (uint64_t off : {uint64_t{0}, half}) {
                CgRecCopyBuf *k = r.put<CgRecCopyBuf>(CG_REC_COPY_BUF);
                k->src = A(off), k->dst = A(off + 256), k->size = 64;
            }
            submit(c);
        }
        T_EQ_U64(asks, 2);   // one reset per batch, even when using per-pool queries
        T_CHECK(mem[half + 256] == 0x5a);
        T_CHECK(!memcmp(mem + half + 256, mem + half, 64));
        cg_core_destroy(c);
    }
}

// CgCoreHost.written_spans: two CPU-visible pools 64 KiB apart are asked for their written pages in one query, and
// the bytes the CPU wrote into each go up (a copy inside each pool reads them)
uint64_t span_asks;
uint64_t written_counted(void *user, uint64_t addr, uint64_t size, uint64_t *pages, uint64_t max) {
    span_asks++;
    uint64_t n = 0;
    for (uint64_t a = addr & ~4095ull; a < addr + size && n < max; a += 4096) pages[n++] = a;
    (void)user;
    return n;
}
int spans_yes(void *user) { (void)user; return 1; }
void span_query_test(uint64_t gap, bool adjacent = false, uint64_t page_gap = 0) {
    memset(mem, 0, MEM_BYTES);
    CgCoreConfig cfg;
    memset(&cfg, 0, sizeof cfg);
    cfg.device = CG_DEVICE_VULKAN;
    if (adjacent) cfg.mem_mode = CG_MEM_MIRROR;
    cfg.written_span_gap_bytes = gap;
    CgCoreHost hst = {nullptr, written_counted, quiet, spans_yes};
    const char *why = "";
    CgCore *c = cg_core_create(&cfg, &hst, &why);
    if (!c) return;
    const uint64_t SZ = 512 << 10, P1 = 0, P2 = adjacent ? SZ + page_gap : (1 << 20) + (64 << 10);
    T_CHECK(cg_core_pool_add_flags(c, A(P1), SZ, CG_POOL_CPU_VISIBLE));
    T_CHECK(cg_core_pool_add_flags(c, A(P2), SZ, CG_POOL_CPU_VISIBLE));
    for (int b = 0; b < 2; b++) {   // (the first batch: each pool's first upload; the second: the CPU's writes)
        for (int i = 0; i < 64; i++) mem[P1 + i] = (uint8_t)(0x10 * b + i), mem[P2 + i] = (uint8_t)(0x80 + 0x10 * b + i);
        span_asks = 0;
        r.start();
        CgRecCopyBuf *k = r.put<CgRecCopyBuf>(CG_REC_COPY_BUF);
        k->src = A(P1), k->dst = A(P1 + 0x10000), k->size = 64;
        k = r.put<CgRecCopyBuf>(CG_REC_COPY_BUF);
        k->src = A(P2), k->dst = A(P2 + 0x10000), k->size = 64;
        submit(c);
    }
    const int same = !memcmp(mem + P1 + 0x10000, mem + P1, 64) && !memcmp(mem + P2 + 0x10000, mem + P2, 64);
    printf("t_core_vk: span_query: %llu queries for two pools, copies %s\n", (unsigned long long)span_asks,
           same ? "have the CPU's bytes" : "STALE");
    T_CHECK(same);
    T_EQ_U64(span_asks, gap ? 1 : 2);
    cg_core_destroy(c);
}

void shared_watch_attribution_test() {
    if (!cg::submit_profile_enabled) return;
    constexpr uint64_t half = 2048;
    uint64_t result = 0;
    CgCoreHost host{&result, [](void *u, uint64_t addr, uint64_t, uint64_t *pages, uint64_t) -> uint64_t {
        const auto got = *static_cast<uint64_t *>(u);
        if (got == 1) pages[0] = addr & ~4095ull;
        return got;
    }, quiet};
    CgCoreConfig cfg{};
    cfg.device = CG_DEVICE_VULKAN, cfg.mem_mode = CG_MEM_MIRROR;
    const char *why = "";
    cg::Backend *be = cg::vk_backend_new(&cfg, &host, &why);
    T_CHECK(be);
    if (!be) return;
    auto *v = static_cast<cg::Vk *>(be->self);
    for (uint64_t off : {uint64_t{0}, half}) {
        be->pool_add(v, A(off), half, CG_POOL_CPU_VISIBLE, nullptr);
        T_CHECK(cg::vk_mem_buf(v, A(off), half));
    }
    cg::vk_cmd_begin(v);
    for (uint64_t got : {uint64_t{0}, uint64_t{1}, UINT64_MAX}) {
        result = got;
        cg::SubmitSample sample{};
        auto *previous = cg::submit_sample;
        cg::submit_sample = &sample;
        cg::vk_mem_upload(v, v->cur_cb);
        cg::submit_sample = previous;
        T_EQ_U64(sample.value[cg::SM_WATCH_CALLS], 1);
        T_EQ_U64(sample.watch_upload_pools, got == UINT64_MAX ? 1 : 2);
        T_EQ_U64(sample.watch_upload_bytes, got == 1 ? 4096 : 0);
    }
    cg::vk_cmd_submit(v, 1, true);
    be->destroy(v);
}

uint64_t execute_records(cg::Backend *be, cg::Bindless &bindless, uint64_t fence, cg::Programs *programs,
                         cg::Batch *stats, bool profile_import, VkResult expected, const cg::VirtMap *virt, bool *deferred) {
    cg_rec_end(&r.w);
    const void *recs[] = {r.buf};
    size_t sizes[] = {r.w.used};
    cg::BuildEnv env{};
    env.bt = &bindless, env.no_hoist = 1, env.no_clear_fold = 1;
    std::vector<std::vector<uint64_t>> rewritten;
    if (virt) {
        cg::VirtStats st{};
        cg::virt_resolve_recs(*virt, recs, sizes, 1, &rewritten, &st);
        env.virt = virt;
    }
    std::vector<const cg::ProgramSummary *> summaries;
    uint64_t revision = 0;
    if (programs) {
        cg::programs_summaries(programs, summaries, revision);
        env.progs = summaries.data(), env.nprogs = summaries.size();
    }
    cg::BuildState state;
    cg::Schedule schedule;
    cg::build_passes(env, &state, recs, sizes, 1, &schedule);
    cg::Batch batch{};
    batch.s = &schedule, batch.bt = &bindless, batch.fence = fence, batch.progs = programs;
    const auto *vk = static_cast<const cg::Vk *>(be->self);
    batch.sync = stats != nullptr || (vk && vk->cfg && vk->cfg->sync_pipelines);
    batch.profile_import = profile_import;
    const bool queued = be->execute(be->self, batch);
    if (queued) be->drain_encode(be->self);
    if (deferred) *deferred = queued;
    T_EQ_U64(cg::vk_wait(static_cast<cg::Vk *>(be->self), fence, "test_records"), expected);
    if (stats) *stats = batch;
    return batch.draws_skipped;
}

void copy_image_slice_pitch_test() {
    CgCoreConfig cfg{};
    cfg.device = CG_DEVICE_VULKAN, cfg.mem_mode = CG_MEM_MIRROR;
    CgCoreHost host{nullptr, nullptr, quiet};
    const char *why = "";
    CgCore *c = cg_core_create(&cfg, &host, &why);
    T_CHECK(c);
    if (!c) return;
    CgImage d = image();
    d.width = 24, d.height = 1, d.depth = 2, d.layers = 2, d.target = 4;
    d.stride = 96, d.layer_size = 96, d.size = 192;
    CgView view = whole();
    const CgRegion region{0, 0, 0, 24, 1, 2};
    T_CHECK(cg_core_pool_add(c, A(0), 8192, CG_POOL_CPU_VISIBLE));
    T_CHECK(cg_core_pool_add(c, d.addr, 4096, 0));
    for (uint64_t stride : {4096, 4097}) {
        memset(mem, 0, 8192);
        memset(mem, 0x21, 96);
        memset(mem + stride, 0x93, 96);
        cg_core_written(c, A(0), 8192);
        r.start();
        auto *copy = r.put<CgRecCopyBufImage>(CG_REC_COPY_B2I);
        copy->img = d, copy->view = view, copy->r = region;
        copy->buf = A(0), copy->row_stride = 96, copy->img_stride = stride;
        submit(c);
        uint8_t pixels[192]{};
        T_CHECK(cg_core_read_image(c, &d, &view, &region, pixels, 96, 96));
        for (unsigned i = 0; i < sizeof pixels; ++i)
            T_EQ_U64(pixels[i], i < 96 ? 0x21 : 0x93);
    }
    cg_core_destroy(c);
}

void attachment_retry_test() {
    CgCoreHost host{nullptr, nullptr, quiet};
    CgCoreConfig cfg{};
    cfg.device = CG_DEVICE_VULKAN, cfg.mem_mode = CG_MEM_MIRROR;
    const char *why = "";
    cg::Backend *be = cg::vk_backend_new(&cfg, &host, &why);
    T_CHECK(be);
    if (!be) return;
    auto *v = static_cast<cg::Vk *>(be->self);
    const CgImage color = image();
    CgImage depth = color;
    depth.addr += 65536, depth.format = 0x34, depth.linear = 0;
    auto *im = cg::vk_img_get(v, &color, 1);
    T_CHECK(im);
    if (!im) {
        be->destroy(v);
        return;
    }
    static PFN_vkCreateImage create_image;
    static PFN_vkCreateImageView create_view;
    static unsigned failures;
    create_image = cg::vkCreateImage;
    create_view = cg::vkCreateImageView;
    cg::Bindless bindless;
    for (uint64_t fence = 1; fence <= 3; ++fence) {
        failures = 0;
        if (fence == 1) cg::vkCreateImage = +[](VkDevice dev, const VkImageCreateInfo *info,
                                               const VkAllocationCallbacks *alloc, VkImage *out) {
            if (info->usage & VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT) {
                ++failures;
                return VK_ERROR_OUT_OF_DEVICE_MEMORY;
            }
            return create_image(dev, info, alloc, out);
        };
        if (fence == 2) cg::vkCreateImageView = +[](VkDevice dev, const VkImageViewCreateInfo *info,
                                                   const VkAllocationCallbacks *alloc, VkImageView *out) {
            if (info->subresourceRange.aspectMask & VK_IMAGE_ASPECT_DEPTH_BIT) {
                ++failures;
                return VK_ERROR_OUT_OF_DEVICE_MEMORY;
            }
            return create_view(dev, info, alloc, out);
        };
        r.start();
        auto *t = r.put<CgRecTargets>(CG_REC_TARGETS);
        t->ncolor = t->has_color[0] = t->has_depth = 1;
        t->color[0] = color, t->depth = depth, t->color_view[0] = t->depth_view = whole();
        auto *clear = r.put<CgRecClearColor>(CG_REC_CLEAR_COLOR);
        clear->slot = 0, clear->mask = 0xf, clear->c.f[0] = clear->c.f[3] = 1;
        execute_records(be, bindless, fence);
        cg::vkCreateImage = create_image;
        cg::vkCreateImageView = create_view;
        T_EQ_U64(!!failures, fence != 3);
        T_EQ_U64(im->gpu_written, fence == 3);
        const CgView view = whole();
        const CgRegion region{0, 0, 0, 1, 1, 1};
        uint8_t pixel[4]{};
        T_CHECK(cg::vk_img_read(v, &color, &view, &region, pixel, 4, 4));
        T_EQ_U64(pixel[0], fence == 3 ? 255 : 0);
    }
    be->destroy(v);
}

void pool_image_retry_alias_test() {
    CgCoreHost host{nullptr, nullptr, quiet};
    CgCoreConfig cfg{};
    cfg.device = CG_DEVICE_VULKAN, cfg.mem_mode = CG_MEM_MIRROR;
    const char *why = "";
    cg::Backend *be = cg::vk_backend_new(&cfg, &host, &why);
    T_CHECK(be);
    if (!be) return;
    auto *v = static_cast<cg::Vk *>(be->self);
    const CgImage d = image();
    const CgView view = whole();
    constexpr uint32_t first = 63, alias = 1023;
    if (alias >= v->pool_guest_limit) {
        be->destroy(v);
        return;
    }
    memset(mem + IMG_OFF, 0x7a, d.size);
    be->pool_add(v, d.addr, d.size, CG_POOL_CPU_VISIBLE | CG_POOL_TEXTURE_ONLY, nullptr);
    cg::Bindless bt;
    bt.set_texture(first, &d, &view);
    bt.set_texture(alias, &d, &view);
    auto submit_empty = [&](uint64_t fence) {
        r.start();
        r.put<CgRecBarrier>(CG_REC_BARRIER);
        cg::SubmitSample sample{};
        auto *previous = cg::submit_sample;
        if (cg::submit_profile_enabled) cg::submit_sample = &sample;
        execute_records(be, bt, fence);
        cg::submit_sample = previous;
        if (cg::submit_profile_enabled) {
            // Admission prepares both aliases. On failure both need attention, then only the survivor.
            const uint64_t dirty_slots = fence == 1 ? 0 : fence == 2 ? 2 : 1;
            T_EQ_U64(sample.value[cg::SM_POOL_SCAN_SLOTS], v->sparse_pool ? dirty_slots : alias + 1);
        }
    };
    submit_empty(1);
    auto *im = v->pool_img[first];
    T_CHECK(im && v->pool_img[alias] == im && !im->dirty);
    if (!im) {
        be->destroy(v);
        return;
    }

    const uint64_t staging_size = v->staging_size;
    v->staging_size = 0;
    memset(mem + IMG_OFF, 0x9b, d.size);
    cg::vk_img_mark_written(v, d.addr, d.size, 0);
    if (v->sparse_pool) {
        T_CHECK(v->pool_dirty_images.count(first) && v->pool_dirty_images.count(alias));
        T_CHECK(v->pool_live_bindings[first] && v->pool_live_bindings[alias]);
    }
    submit_empty(2);
    T_CHECK(im->dirty && v->pool_unready.count(first) && v->pool_unready.count(alias));

    v->staging_size = staging_size;
    bt.set_texture(first, nullptr, nullptr);
    submit_empty(3);
    if (v->sparse_pool) {
        T_CHECK(v->pool_dirty_images.empty());
        T_CHECK(!v->pool_live_bindings[first] && v->pool_live_bindings[alias]);
    }
    T_CHECK(!im->dirty && !v->pool_img[first] && v->pool_img[alias] == im && v->pool_unready.empty());
    const CgRegion region{0, 0, 0, 1, 1, 1};
    uint8_t pixel[4]{};
    T_CHECK(cg::vk_img_read(v, &d, &view, &region, pixel, 4, 4));
    T_EQ_U64(pixel[0], 0x9b);
    be->destroy(v);
}

// ClearTexture and ClearColor write only the rectangle and the channels asked for.
void clear_region_mask_test(bool pipelines) {
    CgCoreHost host{nullptr, nullptr, quiet};
    CgCoreConfig cfg{};
    cfg.device = CG_DEVICE_VULKAN, cfg.mem_mode = CG_MEM_MIRROR, cfg.sync_pipelines = 1, cfg.pipelines = pipelines;
    const char *why = "";
    cg::Backend *be = cg::vk_backend_new(&cfg, &host, &why);
    T_CHECK(be);
    if (!be) return;
    auto *v = static_cast<cg::Vk *>(be->self);
    const CgImage d = image();
    memset(mem + IMG_OFF, 0, d.size);
    be->pool_add(v, d.addr, d.size, CG_POOL_CPU_VISIBLE | CG_POOL_TEXTURE_ONLY, nullptr);
    r.start();
    auto *all = r.put<CgRecClearImage>(CG_REC_CLEAR_IMAGE);   // every texel red
    all->img = d, all->view = whole(), all->r = {0, 0, 0, (int)d.width, (int)d.height, 1}, all->mask = 0xf;
    all->c.f[0] = all->c.f[3] = 1;
    auto *part = r.put<CgRecClearImage>(CG_REC_CLEAR_IMAGE);  // a rectangle's green
    part->img = d, part->view = whole(), part->r = {4, 4, 0, 8, 8, 1}, part->mask = 0x2, part->c.f[1] = 1;
    targets();
    auto *scissor = r.put<CgRecScissors>(CG_REC_SCISSORS);
    scissor->first = 0, scissor->n = 1, scissor->r[0][0] = 32, scissor->r[0][2] = 32, scissor->r[0][3] = 64;
    auto *half = r.put<CgRecClearColor>(CG_REC_CLEAR_COLOR);  // inside a pass: the right half's blue
    half->slot = 0, half->mask = 0x4, half->c.f[2] = 1;
    cg::Bindless bindless;
    execute_records(be, bindless, 1);
    const CgView view = whole();
    const struct { int x, y; uint8_t want[4]; } probes[] = {
        {0, 0, {255, 0, 0, 255}}, {4, 4, {255, 255, 0, 255}}, {11, 11, {255, 255, 0, 255}}, {12, 12, {255, 0, 0, 255}},
        {31, 5, {255, 0, 0, 255}}, {32, 5, {255, 0, 255, 255}}, {63, 63, {255, 0, 255, 255}},
    };
    for (const auto &probe : probes) {
        const CgRegion region{probe.x, probe.y, 0, 1, 1, 1};
        uint8_t pixel[4]{};
        T_CHECK(be->read_image(v, &d, &view, &region, pixel, 4, 4));
        T_CHECK(!memcmp(pixel, probe.want, 4));
    }
    be->destroy(v);
}

void clear_after_failed_upload_test(bool attachment) {
    CgCoreHost host{nullptr, nullptr, quiet};
    CgCoreConfig cfg{};
    cfg.device = CG_DEVICE_VULKAN, cfg.mem_mode = CG_MEM_MIRROR;
    const char *why = "";
    cg::Backend *be = cg::vk_backend_new(&cfg, &host, &why);
    T_CHECK(be);
    if (!be) return;
    auto *v = static_cast<cg::Vk *>(be->self);
    const CgImage d = image();
    memset(mem + IMG_OFF, 0x73, d.size);
    be->pool_add(v, d.addr, d.size, CG_POOL_CPU_VISIBLE | CG_POOL_TEXTURE_ONLY, nullptr);
    auto *im = cg::vk_img_get(v, &d, 0);
    T_CHECK(im);
    if (!im) {
        be->destroy(v);
        return;
    }
    const uint64_t staging_size = v->staging_size;
    VkCommandPool pool;
    auto cb = cg::vk_once_begin(v, &pool);
    T_CHECK(cg::vk_img_prepare(v, cb, im));
    T_EQ_U64(cg::vk_once_end(v, pool, cb), VK_SUCCESS);
    v->staging_size = 0;
    memset(mem + IMG_OFF, 0xa6, d.size);
    cg::vk_img_mark_written(v, d.addr, d.size, 0);
    cb = cg::vk_once_begin(v, &pool);
    T_CHECK(!cg::vk_img_prepare(v, cb, im));
    T_EQ_U64(cg::vk_once_end(v, pool, cb), VK_SUCCESS);
    const CgView view = whole();
    const CgRegion region{0, 0, 0, 1, 1, 1};
    uint8_t pixel[4]{};
    T_CHECK(be->read_image(v, &d, &view, &region, pixel, 4, 4));
    T_EQ_U64(pixel[0], 0xa6);

    r.start();
    if (attachment) {
        targets();
        auto *clear = r.put<CgRecClearColor>(CG_REC_CLEAR_COLOR);
        clear->slot = 0, clear->mask = 0xf, clear->c.f[0] = clear->c.f[3] = 1;
    } else {
        auto *clear = r.put<CgRecClearImage>(CG_REC_CLEAR_IMAGE);
        clear->img = d, clear->view = whole(), clear->c.f[0] = clear->c.f[3] = 1;
        clear->r = {0, 0, 0, (int)d.width, (int)d.height, 1}, clear->mask = 0xf;
    }
    cg::Bindless bindless;
    execute_records(be, bindless, 1);
    v->staging_size = staging_size;

    cb = cg::vk_once_begin(v, &pool);
    T_CHECK(cg::vk_img_prepare_present(v, cb, im));
    T_EQ_U64(cg::vk_once_end(v, pool, cb), VK_SUCCESS);
    T_EQ_U64(im->dirty, 0);
    T_CHECK(cg::vk_img_read(v, &d, &view, &region, pixel, sizeof pixel, sizeof pixel));
    T_CHECK(pixel[0] == 255 && pixel[1] == 0 && pixel[2] == 0 && pixel[3] == 255);
#ifdef _WIN32
    // Exercise the Windows readback path without a real window or a swapchain.
    if (attachment) {
        auto caps = cg::vkGetPhysicalDeviceSurfaceCapabilitiesKHR;
        auto formats = cg::vkGetPhysicalDeviceSurfaceFormatsKHR;
        cg::vkGetPhysicalDeviceSurfaceCapabilitiesKHR = [](VkPhysicalDevice, VkSurfaceKHR, VkSurfaceCapabilitiesKHR *out) {
            *out = {};
            out->currentExtent = {64, 64};
            return VK_SUCCESS;
        };
        cg::vkGetPhysicalDeviceSurfaceFormatsKHR = [](VkPhysicalDevice, VkSurfaceKHR, uint32_t *n, VkSurfaceFormatKHR *) {
            *n = 0;
            return VK_SUCCESS;
        };
        static int blits;
        blits = 0;
        window_test_blit = [](const void *pixels, int w, int h) {
            const auto *bgra = static_cast<const uint8_t *>(pixels);
            T_CHECK(w == 64 && h == 64 && bgra[0] == 0 && bgra[1] == 0 && bgra[2] == 255);
            return ++blits == 1 ? 1 : 0;
        };
        VkFenceCreateInfo fi = {VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        T_EQ_U64(cg::vkCreateFence(v->dev, &fi, nullptr, &v->present_fence), VK_SUCCESS);
        window_test_keepalives = 0;
        v->window = v->gdi_present = v->display_keepalive = true;
        cg::vk_present(v, im, nullptr, nullptr, nullptr);
        T_CHECK(blits == 1 && v->gdi_present && !v->present_pending && !v->sc_acquired);
        cg::vk_present(v, im, nullptr, nullptr, nullptr);
        T_CHECK(blits == 2 && !v->gdi_present && !v->present_pending && !v->sc_acquired);
        T_CHECK(window_test_keepalives == 0);   // neither blit presented through a swapchain
        window_test_blit = nullptr;
        cg::vkGetPhysicalDeviceSurfaceCapabilitiesKHR = caps;
        cg::vkGetPhysicalDeviceSurfaceFormatsKHR = formats;
    }
#endif
    be->destroy(v);
}

// Exercise the transcoder even on devices that can sample ASTC directly.
static PFN_vkGetPhysicalDeviceFormatProperties astc_format_properties;
static void VKAPI_CALL force_astc_transcode(VkPhysicalDevice pd, VkFormat format, VkFormatProperties *props) {
    astc_format_properties(pd, format, props);
    if (format == VK_FORMAT_ASTC_4x4_UNORM_BLOCK) props->optimalTilingFeatures = 0;
}

void astc_creation_retry_test(bool volume) {
    CgCoreHost host{nullptr, nullptr, quiet};
    CgCoreConfig cfg{};
    cfg.device = CG_DEVICE_VULKAN, cfg.mem_mode = CG_MEM_MIRROR, cfg.astc = 1;
    const char *why = "";
    cg::Backend *be = cg::vk_backend_new(&cfg, &host, &why);
    T_CHECK(be);
    if (!be) return;
    auto *v = static_cast<cg::Vk *>(be->self);
    CgImage d{};
    d.addr = A(0), d.size = d.layer_size = 512, d.format = 0x79, d.target = 1;
    d.width = d.height = 4, d.depth = volume ? 2 : 1, d.levels = d.layers = 1;
    if (volume) d.target = 2, d.size = d.layer_size = 1024;
    const uint64_t pixel_bytes = 64 * d.depth;
    const uint8_t blocks[] = {
        0xfc, 0xfd, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0, 0, 0, 0, 0xff, 0xff,
        0xfc, 0xfd, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0, 0, 0xff, 0xff, 0, 0, 0xff, 0xff,
    };
    const CgView view = whole();
    const CgRegion region{0, 0, 0, 4, 4, (int32_t)d.depth};
    memset(mem, 0, 4096);
    T_CHECK(cg_image_write_texels(mem, &d, &view, &region, blocks, 16, 16));
    be->pool_add(v, A(0), 4096, CG_POOL_CPU_VISIBLE, nullptr);

    astc_format_properties = cg::vkGetPhysicalDeviceFormatProperties;
    cg::vkGetPhysicalDeviceFormatProperties = force_astc_transcode;
    auto *im = cg::vk_img_get(v, &d, 0);
    cg::vkGetPhysicalDeviceFormatProperties = astc_format_properties;
    T_CHECK(im && im->astc_bw == 4 && im->fmt == VK_FORMAT_R8G8B8A8_UNORM);
    if (!im || !im->astc_bw) {
        be->destroy(v);
        return;
    }

    static PFN_vkGetDeviceProcAddr device_proc;
    static PFN_vkCmdPushConstants push_constants;
    static const uint64_t *push_gen;
    static uint64_t expected_gen;
    static unsigned pushes;
    static bool failed;
    device_proc = cg::vkGetDeviceProcAddr;
    failed = false;
    push_gen = &v->push_const_gen;
    pushes = 0;
    cg::vkGetDeviceProcAddr = +[](VkDevice dev, const char *name) -> PFN_vkVoidFunction {
        if (!strcmp(name, "vkCmdPushConstants")) {
            push_constants = (PFN_vkCmdPushConstants)device_proc(dev, name);
            return (PFN_vkVoidFunction)+[](VkCommandBuffer cb, VkPipelineLayout layout, VkShaderStageFlags stages,
                                         uint32_t offset, uint32_t size, const void *values) {
                T_EQ_U64(*push_gen, expected_gen);
                ++pushes;
                push_constants(cb, layout, stages, offset, size, values);
            };
        }
        if (strcmp(name, "vkCreateDescriptorSetLayout")) return device_proc(dev, name);
        return (PFN_vkVoidFunction)+[](VkDevice dev, const VkDescriptorSetLayoutCreateInfo *info,
                                     const VkAllocationCallbacks *alloc, VkDescriptorSetLayout *layout) {
            if (!failed) {
                failed = true;
                return VK_ERROR_OUT_OF_DEVICE_MEMORY;
            }
            return ((PFN_vkCreateDescriptorSetLayout)device_proc(dev, "vkCreateDescriptorSetLayout"))(dev, info, alloc, layout);
        };
    };
    VkCommandPool pool;
    auto cb = cg::vk_once_begin(v, &pool);
    cg::Bindless bindless;
    constexpr uint32_t slot = 3;
    bindless.set_texture(slot, &d, &view);
    cg::Batch batch{};
    v->batch = &batch;
    cg::vk_pool_sync(v, cb, bindless);
    v->batch = nullptr;
    T_CHECK(failed && im->dirty && !v->transcoder && !v->transcoder_unsupported);
    T_EQ_U64(v->pool_unready.count(slot), 1);
    T_EQ_U64(cg::vk_once_end(v, pool, cb), VK_SUCCESS);

    cg::Alloc readback{};
    VkBuffer buffer = cg::vk_buffer(v, pixel_bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, &readback);
    T_CHECK(buffer);
    cb = cg::vk_once_begin(v, &pool);
    expected_gen = v->push_const_gen + 1;
    T_CHECK(cg::vk_img_prepare_present(v, cb, im));
    cg::vkGetDeviceProcAddr = device_proc;
    T_CHECK(pushes > 0);
    T_EQ_U64(v->push_const_gen, expected_gen);
    T_CHECK(v->transcoder && !im->dirty);
    cg::vk_pool_sync(v, cb, bindless);
    T_EQ_U64(v->pool_unready.count(slot), 0);
    if (buffer && !im->dirty) {
        VkBufferImageCopy copy = {0, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {4, 4, d.depth}};
        cg::vkCmdCopyImageToBuffer(cb, im->img, VK_IMAGE_LAYOUT_GENERAL, buffer, 1, &copy);
        cg::vk_barrier_all(cb);
    }
    T_EQ_U64(cg::vk_once_end(v, pool, cb), VK_SUCCESS);
    if (buffer) {
        const auto *pixels = static_cast<const uint8_t *>(readback.map);
        for (unsigned i = 0; i < pixel_bytes; i += 4)
            T_CHECK(pixels[i] == (i < 64 ? 255 : 0) && pixels[i + 1] == (i < 64 ? 0 : 255) &&
                    pixels[i + 2] == 0 && pixels[i + 3] == 255);
        cg::vkDestroyBuffer(v->dev, buffer, nullptr);
        cg::vk_free(v, &readback);
    }
    be->destroy(v);
}

void astc_guest_push_constants_test() {
    CgCoreConfig cfg{};
    cfg.device = CG_DEVICE_VULKAN, cfg.mem_mode = CG_MEM_MIRROR, cfg.astc = 1, cfg.guest_pages = 1;
    const CgCoreHost host{nullptr, written, quiet};
    const char *why = nullptr;
    cg::Backend *be = cg::vk_backend_new(&cfg, &host, &why);
    T_CHECK(be);
    if (!be) return;
    auto *v = static_cast<cg::Vk *>(be->self);
    if (!v->gpages_addr) {
        puts("t_core_vk: ASTC guest push constants skipped (no guest page table)");
        be->destroy(v);
        return;
    }

    CgImage astc{};
    astc.addr = A(0), astc.size = astc.layer_size = 512, astc.format = 0x79, astc.target = 1;
    astc.width = astc.height = 4, astc.depth = astc.levels = astc.layers = 1;
    CgImage rgba = astc;
    rgba.addr = A(4096), rgba.format = 0x25;
    CgView view = whole();
    const CgRegion region{0, 0, 0, 4, 4, 1};
    const uint8_t block[] = {0xfc, 0xfd, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0, 0, 0, 0, 0xff, 0xff};
    memset(mem, 0, 16384);
    T_CHECK(cg_image_write_texels(mem, &astc, &view, &region, block, 16, 16));
    dirty = 1;
    be->pool_add(v, A(0), 16384, CG_POOL_CPU_VISIBLE, nullptr);
    astc_format_properties = cg::vkGetPhysicalDeviceFormatProperties;
    cg::vkGetPhysicalDeviceFormatProperties = force_astc_transcode;
    auto *im = cg::vk_img_get(v, &astc, 0);
    cg::vkGetPhysicalDeviceFormatProperties = astc_format_properties;
    T_CHECK(im && im->astc_bw == 4);
    if (!im || !im->astc_bw) {
        be->destroy(v);
        return;
    }

    // A bindless constant read needs the guest page-table address in push constants.
    Stage cs = make_compute({{0xab9 | G7 | 4ull << 16 | 0x20ull << 38, 5ull << 9},
                             {0x582 | G7 | 4ull << 24, RZ | 4ull << 9 | 1ull << 27},
                             ldc(4, 0, 0x10, 1), stg(4, 0, 0)}, 1);
    cg::ProgramsConfig pc{};
    pc.sync = 1, pc.build = be->program_build, pc.release = be->program_release, pc.be_self = v;
    auto *programs = cg::programs_new(pc);
    be->set_programs(v, programs);
    const CgStageCode code{CG_STAGE_CS, cs.ctl.data(), cs.code.data(), (uint32_t)cs.code.size(), (uint32_t)cs.ctl.size()};
    const uint32_t id = cg::programs_add(programs, &code, 1);
    auto *program = cg::programs_get(programs, id);
    const bool ready = cg::programs_ready(programs, program, 1);
    T_CHECK(ready);
    if (!ready) {
        cg::programs_free(programs);
        be->destroy(v);
        return;
    }
    const auto &vp = *static_cast<const cg::VkProg *>(program->be);
    T_CHECK(vp.push_bytes >= CG_SHADER_PUSH_GUEST_PAGES + 8);

    struct Event {
        char kind;
        VkCommandBuffer cb;
        VkPipelineLayout layout;
    };
    static std::vector<Event> events;
    static PFN_vkGetDeviceProcAddr device_proc;
    static PFN_vkCmdPushConstants astc_push, guest_push;
    static PFN_vkCmdDispatch guest_dispatch;
    static bool needs_guest_push;
    events.clear();
    needs_guest_push = false;
    device_proc = cg::vkGetDeviceProcAddr;
    guest_push = cg::vkCmdPushConstants;
    guest_dispatch = cg::vkCmdDispatch;
    cg::vkGetDeviceProcAddr = +[](VkDevice dev, const char *name) -> PFN_vkVoidFunction {
        if (strcmp(name, "vkCmdPushConstants")) return device_proc(dev, name);
        astc_push = (PFN_vkCmdPushConstants)device_proc(dev, name);
        return (PFN_vkVoidFunction)+[](VkCommandBuffer cb, VkPipelineLayout layout, VkShaderStageFlags stages,
                                      uint32_t offset, uint32_t size, const void *values) {
            events.push_back({'A', cb, layout});
            needs_guest_push = true;
            astc_push(cb, layout, stages, offset, size, values);
        };
    };
    cg::vkCmdPushConstants = +[](VkCommandBuffer cb, VkPipelineLayout layout, VkShaderStageFlags stages,
                                 uint32_t offset, uint32_t size, const void *values) {
        events.push_back({'P', cb, layout});
        needs_guest_push = false;
        guest_push(cb, layout, stages, offset, size, values);
    };
    cg::vkCmdDispatch = +[](VkCommandBuffer cb, uint32_t x, uint32_t y, uint32_t z) {
        events.push_back({'D', cb, VK_NULL_HANDLE});
        // Avoid executing with the transcoder's page-table bytes if the test catches a missing push.
        if (!needs_guest_push) guest_dispatch(cb, x, y, z);
    };

    r.start();
    auto *pr = r.put<CgRecProgram>(CG_REC_PROGRAM);
    pr->program = id, pr->stages = CG_PROGRAM_COMPUTE;
    auto *bank = r.put<CgRecConst>(CG_REC_CONST, 0x28);
    bank->stage = CG_STAGE_CS, bank->bank = 0, bank->size = 0x28;
    const uint64_t out = A(8192), in = A(12288);
    const uint32_t size = 16;
    auto *bytes = reinterpret_cast<uint8_t *>(bank + 1);
    memcpy(bytes + 0x10, &out, 8), memcpy(bytes + 0x18, &size, 4), memcpy(bytes + 0x20, &in, 8);
    auto dispatch = [] {
        auto *d = r.put<CgRecDispatch>(CG_REC_DISPATCH);
        d->x = d->y = d->z = 1;
    };
    dispatch();
    dispatch();   // same layout and generation: the push is cached
    auto *copy = r.put<CgRecCopyImage>(CG_REC_COPY_I2I);
    copy->src = astc, copy->dst = rgba, copy->sv = copy->dv = view, copy->sr = copy->dr = region;
    dispatch();
    cg::Bindless bt;
    cg::Batch batch{};
    execute_records(be, bt, 1, programs, &batch, false, VK_SUCCESS);
    cg::vkCmdDispatch = guest_dispatch;
    cg::vkCmdPushConstants = guest_push;
    cg::vkGetDeviceProcAddr = device_proc;

    T_EQ_U64(batch.astc_uploads, 1);
    T_EQ_U64(batch.dispatches_skipped, 0);
    std::string order;
    for (const auto &event : events) {
        order += event.kind;
        T_CHECK(event.cb == events.front().cb);
        if (event.kind == 'P') T_CHECK(event.layout == vp.layout);
        if (event.kind == 'A') T_CHECK(event.layout != vp.layout);
    }
    T_CHECK(order == "PDDAPD");
    cg::programs_free(programs);
    be->destroy(v);
}

void shader_object_push_constants_test() {
    memset(mem, 0, MEM_BYTES);
    dirty = 1;
    CgCoreConfig cfg{};
    cfg.device = CG_DEVICE_VULKAN, cfg.mem_mode = CG_MEM_MIRROR, cfg.guest_pages = 1, cfg.sync_pipelines = 1;
    const CgCoreHost host{nullptr, written, quiet};
    const char *why = nullptr;
    cg::Backend *be = cg::vk_backend_new(&cfg, &host, &why);
    T_CHECK(be);
    if (!be) return;
    auto *v = static_cast<cg::Vk *>(be->self);
    if (v->pipe_mode || !v->gpages_addr) {
        puts("t_core_vk: shader-object push constants skipped (pipeline mode or no guest page table)");
        be->destroy(v);
        return;
    }
    v->push_range_reuse = true;

    const uint64_t VB = 3 << 20, UBO = VB + 4096, COL_A = UBO + 4096, COL_B = COL_A + 4096;
    const uint64_t PTR_A = COL_B + 4096, PTR_B = PTR_A + 4096;
    const float vtx[3][4] = {{-1, -1, 0, 1}, {3, -1, 0, 1}, {-1, 3, 0, 1}};
    const float col_a[4] = {1.0f, 0.25f, 0.5f, 1.0f};
    const float col_b[4] = {0.25f, 0.75f, 1.0f, 1.0f};
    const uint64_t ptr_a = A(COL_A), ptr_b = A(COL_B);
    const uint64_t ubo_words[4] = {A(PTR_A), 0, A(PTR_B), 0};
    memcpy(mem + VB, vtx, sizeof vtx);
    memcpy(mem + COL_A, col_a, sizeof col_a);
    memcpy(mem + COL_B, col_b, sizeof col_b);
    memcpy(mem + PTR_A, &ptr_a, sizeof ptr_a);
    memcpy(mem + PTR_B, &ptr_b, sizeof ptr_b);
    memcpy(mem + UBO, ubo_words, sizeof ubo_words);
    dirty = 1;
    be->pool_add(v, A(0), MEM_BYTES, CG_POOL_CPU_VISIBLE, nullptr);

    Sph vh(CG_SHADER_VERTEX);
    vh.vtg_in(0), vh.vtg_pos_out();
    Stage vs = make_stage(CG_SHADER_VERTEX, vh.b, {ald(0, 0x80, 4), ast(0x70, 0, 4)});
    Sph ph(CG_SHADER_FRAGMENT);
    ph.b[0x48] |= 0xf;
    // Two hops (c3 -> pointer -> color) force global-memory lookup through the guest page-table push constant.
    auto make_fs = [&](uint64_t off) {
        return make_stage(CG_SHADER_FRAGMENT, ph.b, {
            {0xb82ull | G7 | 4ull << 16 | RZ << 24 | off << 38 | 3ull << 54, 5ull << 9},
            {0x381ull | G7 | 4ull << 16 | 4ull << 24, 1ull << 8 | 5ull << 9},
            {0x381ull | G7 | 0ull << 16 | 4ull << 24, 1ull << 8 | 6ull << 9},
        });
    };
    Stage fs_a = make_fs(0x0), fs_b = make_fs(0x10);

    cg::ProgramsConfig pc{};
    pc.sync = 1, pc.build = be->program_build, pc.release = be->program_release, pc.be_self = v;
    auto *programs = cg::programs_new(pc);
    be->set_programs(v, programs);
    const CgStageCode sc_a[2] = {
        {CG_STAGE_VS, vs.ctl.data(), vs.code.data(), (uint32_t)vs.code.size(), (uint32_t)vs.ctl.size()},
        {CG_STAGE_FS, fs_a.ctl.data(), fs_a.code.data(), (uint32_t)fs_a.code.size(), (uint32_t)fs_a.ctl.size()},
    };
    const CgStageCode sc_b[2] = {
        {CG_STAGE_VS, vs.ctl.data(), vs.code.data(), (uint32_t)vs.code.size(), (uint32_t)vs.ctl.size()},
        {CG_STAGE_FS, fs_b.ctl.data(), fs_b.code.data(), (uint32_t)fs_b.code.size(), (uint32_t)fs_b.ctl.size()},
    };
    const uint32_t id_a = cg::programs_add(programs, sc_a, 2);
    const uint32_t id_b = cg::programs_add(programs, sc_b, 2);
    T_CHECK(id_a != id_b);
    auto *prog_a = cg::programs_get(programs, id_a);
    auto *prog_b = cg::programs_get(programs, id_b);
    const bool ready_a = cg::programs_ready(programs, prog_a, 1);
    const bool ready_b = cg::programs_ready(programs, prog_b, 1);
    T_CHECK(ready_a && ready_b);
    if (!ready_a || !ready_b) {
        cg::programs_free(programs);
        be->destroy(v);
        return;
    }
    const auto &vp_a = *static_cast<const cg::VkProg *>(prog_a->be);
    const auto &vp_b = *static_cast<const cg::VkProg *>(prog_b->be);
    T_CHECK(vp_a.push_bytes >= CG_SHADER_PUSH_GUEST_PAGES + 8);
    T_EQ_U64(vp_a.push_bytes, vp_b.push_bytes);
    T_EQ_U64(vp_a.push_stages, vp_b.push_stages);
    T_CHECK((vp_a.push_stages & VK_SHADER_STAGE_ALL_GRAPHICS) == VK_SHADER_STAGE_ALL_GRAPHICS);

    struct Event {
        char kind;
        VkCommandBuffer cb;
    };
    static std::vector<Event> events;
    static PFN_vkCmdBindShadersEXT real_bind;
    static PFN_vkCmdPushConstants real_push;
    static PFN_vkCmdDraw real_draw;
    events.clear();
    real_bind = cg::vkCmdBindShadersEXT;
    real_push = cg::vkCmdPushConstants;
    real_draw = cg::vkCmdDraw;
    cg::vkCmdBindShadersEXT = +[](VkCommandBuffer cb, uint32_t count, const VkShaderStageFlagBits *stages,
                                   const VkShaderEXT *shaders) {
        events.push_back({'B', cb});
        real_bind(cb, count, stages, shaders);
    };
    cg::vkCmdPushConstants = +[](VkCommandBuffer cb, VkPipelineLayout layout, VkShaderStageFlags stages,
                                 uint32_t offset, uint32_t size, const void *values) {
        events.push_back({'P', cb});
        real_push(cb, layout, stages, offset, size, values);
    };
    cg::vkCmdDraw = +[](VkCommandBuffer cb, uint32_t count, uint32_t instances, uint32_t first, uint32_t base) {
        events.push_back({'D', cb});
        real_draw(cb, count, instances, first, base);
    };

    r.start();
    targets();
    CgRecClearColor *k = r.put<CgRecClearColor>(CG_REC_CLEAR_COLOR);
    k->slot = 0, k->mask = 0xf, k->c.f[0] = 0.0f, k->c.f[1] = 0.0f, k->c.f[2] = 0.0f, k->c.f[3] = 1.0f;
    CgRecViewports *vp = r.put<CgRecViewports>(CG_REC_VIEWPORTS);
    vp->first = 0, vp->n = 1, vp->v[0][0] = 0, vp->v[0][1] = 0, vp->v[0][2] = 64, vp->v[0][3] = 64;
    CgRecVattr *va = r.put<CgRecVattr>(CG_REC_VATTR);
    va->first = 0, va->n = 1, va->a[0] = CgVattr{0x2e, 0, 0};
    CgRecVstream *vst = r.put<CgRecVstream>(CG_REC_VSTREAM);
    vst->first = 0, vst->n = 1, vst->stride[0] = 16;
    CgRecVbuf *vb = r.put<CgRecVbuf>(CG_REC_VBUF);
    vb->first = 0, vb->n = 1, vb->r[0] = CgRange{A(VB), sizeof vtx};
    CgRecBuf *ub = r.put<CgRecBuf>(CG_REC_UBO);
    ub->stage = CG_STAGE_FS, ub->index = 0, ub->r = CgRange{A(UBO), 256};
    CgRecProgram *pr = r.put<CgRecProgram>(CG_REC_PROGRAM);
    pr->program = id_a, pr->stages = 1 | 2;
    draw();
    draw();
    pr = r.put<CgRecProgram>(CG_REC_PROGRAM);
    pr->program = id_b, pr->stages = 1 | 2;
    draw();

    cg::Bindless bt;
    cg::Batch batch{};
    execute_records(be, bt, 1, programs, &batch, false, VK_SUCCESS);
    cg::vkCmdDraw = real_draw;
    cg::vkCmdPushConstants = real_push;
    cg::vkCmdBindShadersEXT = real_bind;

    T_EQ_U64(batch.draws_skipped, 0);
    T_CHECK(!events.empty());
    std::string order;
    for (const auto &event : events) {
        order += event.kind;
        T_CHECK(event.cb == events.front().cb);
    }
    T_CHECK(order == "BPDDBPD");

    static uint8_t px[64 * 64 * 4];
    CgImage im = image();
    CgView vw = whole();
    CgRegion rg = {0, 0, 0, 64, 64, 1};
    T_CHECK(be->read_image(v, &im, &vw, &rg, px, 256, sizeof px));
    const uint8_t *p = px + (32 * 64 + 32) * 4;
    T_CHECK(abs((int)p[0] - 64) <= 1 && abs((int)p[1] - 191) <= 1 && abs((int)p[2] - 255) <= 1 && p[3] == 255);

    cg::programs_free(programs);
    be->destroy(v);
}

// The reflected bank-2 word is 7, but the instruction evaluates 7 + 1.
void computed_pooled_refresh_test() {
    constexpr uint64_t bank = 0x20, vertex = 0, rt_off = IMG_OFF, tex_a = 2 << 20, tex_b = 3 << 20;
    constexpr uint64_t unrelated = 512 << 10, size = 64 << 10, texel = unrelated + size;
    struct Track {
        uint64_t pending = 0;
        unsigned queries = 0;
    } track;
    CgCoreHost host{&track, [](void *u, uint64_t addr, uint64_t size, uint64_t *pages, uint64_t) -> uint64_t {
        auto &t = *static_cast<Track *>(u);
        ++t.queries;
        if (!t.pending || t.pending < addr || t.pending >= addr + size) return 0;
        pages[0] = t.pending;
        t.pending = 0;
        return 1;
    }, quiet};
    CgCoreConfig cfg{};
    cfg.device = CG_DEVICE_VULKAN, cfg.mem_mode = CG_MEM_MIRROR, cfg.sync_pipelines = 1;
    cfg.written_span_gap_bytes = 0;
    const char *why = "";
    CgCore *c = cg_core_create(&cfg, &host, &why);
    T_CHECK(c);
    if (!c) return;
    memset(mem, 0, MEM_BYTES);
    const float vtx[3][4] = {{-1, -1, 0, 1}, {3, -1, 0, 1}, {-1, 3, 0, 1}};
    memcpy(mem + vertex, vtx, sizeof vtx);
    for (uint64_t off : {vertex, rt_off, tex_a, tex_b, texel, unrelated})
        T_CHECK(cg_core_pool_add(c, A(off), size, CG_POOL_CPU_VISIBLE));
    CgImage a = image(), b = image();
    a.addr = A(tex_a), b.addr = A(tex_b);
    CgView view = whole();
    cg_core_texture(c, 7, &a, &view);
    cg_core_texture(c, 8, &b, &view);
    CgImage buffer{};
    buffer.addr = A(texel), buffer.size = 16, buffer.format = 0x0b, buffer.target = 10;
    buffer.width = 4, buffer.height = buffer.depth = buffer.layers = buffer.levels = 1;
    cg_core_texture(c, 9, &buffer, &view);
    Sph vh(CG_SHADER_VERTEX);
    vh.vtg_in(0), vh.vtg_pos_out();
    Stage vs = make_stage(CG_SHADER_VERTEX, vh.b, {ald(0, 0x80, 4), ast(0x70, 0, 4)});
    Sph ph(CG_SHADER_FRAGMENT);
    ph.b[0x48] |= 0xf;
    // TLD.B.LZ fetches texel (0,0), with the handle in R5.
    Stage fs = make_stage(CG_SHADER_FRAGMENT, ph.b, {ldc(4, 2, bank, 0),
        {0x810ull | G7 | 5ull << 16 | 4ull << 24 | 1ull << 32, RZ | 7ull << 17 | 7ull << 20 | 0xfull << 23},
        {0x367ull | G7 | RZ << 24 | 5ull << 32 | 1ull << 61, RZ | 0xfull << 8 | 7ull << 17 | 1ull << 23}});
    CgStageCode sc[2] = {{CG_STAGE_VS, vs.ctl.data(), vs.code.data(), (uint32_t)vs.code.size(), (uint32_t)vs.ctl.size()},
                         {CG_STAGE_FS, fs.ctl.data(), fs.code.data(), (uint32_t)fs.code.size(), (uint32_t)fs.ctl.size()}};
    const uint32_t prog = cg_core_program(c, sc, 2);
    for (int i = 0; i < 2; ++i) {
        if (i) {
            memset(mem + tex_b, 0x6d, 4096);
            track.pending = A(tex_b);
        }
        r.start();
        targets();
        auto *vp = r.put<CgRecViewports>(CG_REC_VIEWPORTS);
        vp->first = 0, vp->n = 1, vp->v[0][2] = vp->v[0][3] = 64;
        auto *va = r.put<CgRecVattr>(CG_REC_VATTR);
        va->first = 0, va->n = 1, va->a[0] = CgVattr{0x2e, 0, 0};
        auto *vst = r.put<CgRecVstream>(CG_REC_VSTREAM);
        vst->first = 0, vst->n = 1, vst->stride[0] = 16;
        auto *vb = r.put<CgRecVbuf>(CG_REC_VBUF);
        vb->first = 0, vb->n = 1, vb->r[0] = CgRange{A(vertex), sizeof vtx};
        auto *pr = r.put<CgRecProgram>(CG_REC_PROGRAM);
        pr->program = prog, pr->stages = 1 | 2;
        auto *words = r.put<CgRecConst>(CG_REC_CONST, bank + 4);
        words->stage = CG_STAGE_FS, words->bank = 2, words->size = bank + 4;
        const uint32_t id = 7;
        memcpy(reinterpret_cast<uint8_t *>(words + 1) + bank, &id, sizeof id);
        draw();
        track.queries = 0;
        submit(c);
    }
    printf("t_core_vk: computed pooled refresh queried %u of 6 pools\n", track.queries);
    T_EQ_U64(track.queries, 6);
    T_EQ_U64(track.pending, 0);
    // Change the test RAM without reporting another write so this checks the Vulkan copy.
    memset(mem + tex_b, 0xbc, 4);
    const CgRegion region{0, 0, 0, 1, 1, 1};
    uint8_t pixel[4]{};
    T_CHECK(cg_core_read_image(c, &b, &view, &region, pixel, sizeof pixel, sizeof pixel));
    T_EQ_U64(pixel[0], 0x6d);
    cg_core_destroy(c);
}

// A reset span can include a written page with no current pool.
void span_gap_test() {
    constexpr uint64_t page = 4096;
    uint64_t pending = A(page);
    auto take = [](void *user, uint64_t addr, uint64_t size, uint64_t *out, uint64_t max) -> uint64_t {
        auto &p = *static_cast<uint64_t *>(user);
        if (!max || !p || p < addr || p - addr >= size) return 0;
        out[0] = p;
        p = 0;
        return 1;
    };
    CgCoreConfig cfg{};
    cfg.device = CG_DEVICE_VULKAN, cfg.mem_mode = CG_MEM_MIRROR;
    cfg.written_span_gap_bytes = page;
    CgCoreHost host = {&pending, take, quiet, spans_yes};
    const char *why = "";
    cg::Backend *be = cg::vk_backend_new(&cfg, &host, &why);
    T_CHECK(be != nullptr);
    if (!be) return;
    auto *v = static_cast<cg::Vk *>(be->self);
    be->pool_add(v, A(0), page, CG_POOL_CPU_VISIBLE, nullptr);
    be->pool_add(v, A(2 * page), page, CG_POOL_CPU_VISIBLE, nullptr);
    cg::vk_cmd_begin(v);
    cg::vk_mem_upload(v, v->cur_cb);
    T_EQ_U64(pending, 0);
    T_EQ_U64(v->span_pending.count(A(page)), 1);
    be->pool_add(v, A(page), page, CG_POOL_CPU_VISIBLE, nullptr);
    cg::vk_mem_upload(v, v->cur_cb);
    T_CHECK(v->span_pending.empty());
    cg::vk_cmd_submit(v, 1, true);
    T_EQ_U64(v->submit_error.load(), VK_SUCCESS);
    be->destroy(v);
}

void span_staging_retry_test(bool whole_pool) {
    constexpr uint64_t page = 4096;
    struct Track {
        cg::Vk *v = nullptr;
        uint64_t pending = 0;
        bool whole_pool;
    } track{nullptr, 0, whole_pool};
    CgCoreHost host{&track, [](void *user, uint64_t addr, uint64_t size, uint64_t *out, uint64_t max) -> uint64_t {
        auto &t = *static_cast<Track *>(user);
        if (!max || !t.pending || t.pending < addr || t.pending - addr >= size) return 0;
        if (t.whole_pool) {
            T_EQ_U64(addr, A(page));
            T_EQ_U64(size, page);
            t.pending = 0;
            t.v->fail_mirror_staging = 1;
            return UINT64_MAX;
        }
        // The span resets both pools. Only the second has a dirty page to stage.
        T_EQ_U64(addr, A(0));
        T_EQ_U64(size, 2 * page);
        out[0] = t.pending;
        t.pending = 0;
        t.v->fail_mirror_staging = 1;
        return 1;
    }, quiet, spans_yes};
    CgCoreConfig cfg{};
    cfg.device = CG_DEVICE_VULKAN, cfg.mem_mode = CG_MEM_MIRROR;
    cfg.written_span_gap_bytes = whole_pool ? 0 : page;
    if (whole_pool) host.written_spans = nullptr;
    const char *why = "";
    cg::Backend *be = cg::vk_backend_new(&cfg, &host, &why);
    T_CHECK(be);
    if (!be) return;
    auto *v = track.v = static_cast<cg::Vk *>(be->self);
    memset(mem, 0, 3 * page);
    for (uint64_t off : {uint64_t{0}, page}) {
        be->pool_add(v, A(off), page, CG_POOL_CPU_VISIBLE, nullptr);
        T_CHECK(cg::vk_mem_buf(v, A(off), page));
    }
    cg::vk_cmd_begin(v);
    T_CHECK(cg::vk_mem_upload(v, v->cur_cb));
    T_EQ_U64(cg::vk_cmd_submit(v, 1, true), VK_SUCCESS);

    CgImage d = image();
    d.addr = A(page), d.height = 1, d.size = d.layer_size = d.stride;
    auto *im = cg::vk_img_get(v, &d, 0);
    T_CHECK(im);
    VkCommandPool pool;
    auto cb = cg::vk_once_begin(v, &pool);
    if (im) T_CHECK(cg::vk_img_prepare(v, cb, im));
    T_EQ_U64(cg::vk_once_end(v, pool, cb), VK_SUCCESS);

    memset(mem + page, 0x6d, page);
    track.pending = A(page);
    cg::vk_cmd_begin(v);
    T_CHECK(!cg::vk_mem_upload(v, v->cur_cb));
    T_EQ_U64(track.pending, 0);
    if (!whole_pool) T_EQ_U64(v->span_pending.count(A(page)), 1);
    T_CHECK(cg::vk_mem_upload(v, v->cur_cb));
    T_CHECK(v->span_pending.empty());
    if (im) T_CHECK(cg::vk_img_upload_pending(im, 0));
    const cg::PoolBuf *p = cg::vk_mem_find(v, A(page), page);
    T_CHECK(p && p->buf);
    if (p && p->buf) {
        cg::vk_barrier_all(v->cur_cb);
        cg::vk_mem_readback_copy(v, p->buf, 0, A(2 * page), page, 2);
    }
    T_EQ_U64(cg::vk_cmd_submit(v, 2, true), VK_SUCCESS);
    T_CHECK(be->fence_wait(v, 2, UINT64_MAX));
    T_CHECK(!memcmp(mem + page, mem + 2 * page, page));
    be->destroy(v);
}

// The pools' copies (vk_pool.cpp): texture id 21 points at another texture before each of seven batches sent without
// waiting between them, each batch copying texel (0, 0) of id 21 into a target of its own. Each target holds the
// colour of the texture id 21 named when its batch was sent: a live slot's change goes to another copy of the set, and
// a copy taken again (the ring has fewer copies than batches) first catches up on the writes it missed
void pool_ring_test() {
    memset(mem, 0, MEM_BYTES);
    const uint64_t TX = IMG_OFF + (512 << 10), HB = 2 << 20, VB = 3 << 20;
    const uint8_t col[3][4] = {{0, 0, 255, 255}, {0, 255, 0, 255}, {255, 255, 255, 255}};
    for (int t = 0; t < 3; t++)
        for (int i = 0; i < 64 * 64; i++) memcpy(mem + TX + (uint64_t)t * (16 << 10) + 4 * i, col[t], 4);
    const uint32_t id = 21;
    memcpy(mem + HB, &id, 4);
    dirty = 1;
    CgCoreConfig cfg;
    memset(&cfg, 0, sizeof cfg);
    cfg.device = CG_DEVICE_VULKAN, cfg.sync_pipelines = 1;
    CgCoreHost hst = {nullptr, written, quiet};
    const char *why = "";
    CgCore *c = cg_core_create(&cfg, &hst, &why);
    if (!c) return;
    cg_core_pool_add(c, A(0), MEM_BYTES, 1);
    Sph vh(CG_SHADER_VERTEX);
    vh.vtg_in(0), vh.vtg_pos_out();
    Stage vs = make_stage(CG_SHADER_VERTEX, vh.b, {ald(0, 0x80, 4), ast(0x70, 0, 4)});
    Sph ph(CG_SHADER_FRAGMENT);
    ph.b[0x48] |= 0xf;
    Stage fs = make_stage(CG_SHADER_FRAGMENT, ph.b, {tld_c3(0)});
    CgStageCode sc[2] = {{CG_STAGE_VS, vs.ctl.data(), vs.code.data(), (uint32_t)vs.code.size(), (uint32_t)vs.ctl.size()},
                         {CG_STAGE_FS, fs.ctl.data(), fs.code.data(), (uint32_t)fs.code.size(), (uint32_t)fs.ctl.size()}};
    const uint32_t prog = cg_core_program(c, sc, 2);
    const float vtx[3][4] = {{-1, -1, 0, 1}, {3, -1, 0, 1}, {-1, 3, 0, 1}};
    memcpy(mem + VB, vtx, sizeof vtx);
    dirty = 1;
    CgView vw = whole();
    enum { N = 7 };
    CgImage rt[N];
    for (int b = -1; b < N; b++) {   // (b -1: the program translated, the builder then knows it as ready)
        const int k = b < 0 ? 0 : b;
        CgImage tx = image();
        tx.addr = A(TX + (uint64_t)(k % 3) * (16 << 10));
        cg_core_texture(c, id, &tx, &vw);
        rt[k] = image();
        rt[k].addr = A(IMG_OFF + (uint64_t)k * (16 << 10));
        r.start();
        CgRecTargets *t = r.put<CgRecTargets>(CG_REC_TARGETS);
        t->ncolor = 1, t->has_color[0] = 1, t->color[0] = rt[k], t->color_view[0] = vw;
        CgRecViewports *vp = r.put<CgRecViewports>(CG_REC_VIEWPORTS);
        vp->first = 0, vp->n = 1, vp->v[0][0] = 0, vp->v[0][1] = 0, vp->v[0][2] = 64, vp->v[0][3] = 64;
        CgRecVattr *va = r.put<CgRecVattr>(CG_REC_VATTR);
        va->first = 0, va->n = 1, va->a[0] = CgVattr{0x2e, 0, 0};
        CgRecVstream *vst = r.put<CgRecVstream>(CG_REC_VSTREAM);
        vst->first = 0, vst->n = 1, vst->stride[0] = 16;
        CgRecVbuf *vb = r.put<CgRecVbuf>(CG_REC_VBUF);
        vb->first = 0, vb->n = 1, vb->r[0] = CgRange{A(VB), sizeof vtx};
        CgRecProgram *pr = r.put<CgRecProgram>(CG_REC_PROGRAM);
        pr->program = prog, pr->stages = 1 | 2;
        CgRecBuf *ub = r.put<CgRecBuf>(CG_REC_UBO);
        ub->stage = CG_STAGE_FS, ub->index = 0, ub->r = CgRange{A(HB), 256};
        draw();
        submit(c);
    }
    CgRegion rg = {0, 0, 0, 64, 64, 1};
    static uint8_t px[64 * 64 * 4];
    int good = 0;
    for (int k = 0; k < N; k++) {
        T_CHECK(cg_core_read_image(c, &rt[k], &vw, &rg, px, 256, sizeof px));
        const uint8_t *p = px + (32 * 64 + 32) * 4;
        good += !memcmp(p, col[k % 3], 4);
        if (memcmp(p, col[k % 3], 4))
            printf("t_core_vk: pool_ring: batch %d read %u %u %u %u, not texture %d\n", k, p[0], p[1], p[2], p[3], k % 3);
    }
    printf("t_core_vk: pool_ring: %d of %d batches read the texture of their time\n", good, (int)N);
    T_EQ_U64(good, N);
    cg_core_destroy(c);
}

template<auto &Command, class Pointer = std::remove_reference_t<decltype(Command)>>
struct DynamicCalls;

template<auto &Command, class... Args>
struct DynamicCalls<Command, void (VKAPI_PTR *)(Args...)> {
    static inline DynamicCalls *active = nullptr;
    void (VKAPI_PTR *original)(Args...) = Command;
    void (*observe)(Args...);
    unsigned count = 0;

    explicit DynamicCalls(void (*observer)(Args...) = nullptr) : observe(observer) {
        active = this;
        Command = record;
    }
    ~DynamicCalls() { Command = original; }
    static VKAPI_ATTR void VKAPI_CALL record(Args... args) {
        ++active->count;
        if (active->observe) active->observe(args...);
        active->original(args...);
    }
};

void barrier_elide_test() {
    const char *setting = getenv("CG_VK_BARRIER_ELIDE");
    const std::string saved = setting ? setting : "";
    const bool had_setting = setting != nullptr;
    const char *scoped_setting = getenv("CG_VK_SCOPED_BARRIERS");
    const std::string saved_scoped = scoped_setting ? scoped_setting : "";
    const bool had_scoped = scoped_setting != nullptr;
    set_env("CG_VK_SCOPED_BARRIERS", "0");
    const char *diag_setting = getenv("CG_VK_DEVICE_DIAG");
    const std::string saved_diag = diag_setting ? diag_setting : "";
    const bool had_diag = diag_setting != nullptr;
    set_env("CG_VK_DEVICE_DIAG", "0");
    for (bool enabled : {true, false}) {
        set_env("CG_VK_BARRIER_ELIDE", enabled ? "1" : "0");
        CgCoreConfig cfg{};
        cfg.device = CG_DEVICE_VULKAN, cfg.mem_mode = CG_MEM_MIRROR;
        const CgCoreHost host{nullptr, nullptr, quiet};
        const char *why = nullptr;
        auto *be = cg::vk_backend_new(&cfg, &host, &why);
        T_CHECK(be);
        if (!be) continue;
        auto *v = static_cast<cg::Vk *>(be->self);
        T_EQ_U64(v->barrier_elide, enabled);
        be->pool_add(v, A(0), 65536, 0, nullptr);
        cg::ProgramsConfig pc{};
        pc.sync = 1, pc.build = be->program_build, pc.release = be->program_release, pc.be_self = v;
        auto *programs = cg::programs_new(pc);
        be->set_programs(v, programs);
        auto cs = make_compute({mov_int(0, 1)}, false);
        const auto code = code_of(CG_STAGE_CS, cs);
        const uint32_t id = cg::programs_add(programs, &code, 1);
        T_CHECK(cg::programs_ready(programs, cg::programs_get(programs, id), 1));

        r.start();
        cg::Schedule schedule{};
        schedule.passes.resize(2);
        auto rec = [&] { schedule.items.push_back({cg::IT_REC, 0, reinterpret_cast<const CgRecHdr *>(r.buf + r.w.used)}); };
        auto barrier = [&] { rec(); r.put<CgRecBarrier>(CG_REC_BARRIER)->bits = 1; };
        for (unsigned i = 0; i < 2; ++i) {
            schedule.items.push_back({cg::IT_BEGIN, i, nullptr});
            schedule.items.push_back({cg::IT_END, i, nullptr});
        }
        barrier();
        rec();
        *r.put<CgRecFillBuf>(CG_REC_FILL_BUF) = {A(0), 4, 42};
        barrier();
        rec();
        *r.put<CgRecProgram>(CG_REC_PROGRAM) = {id, CG_PROGRAM_COMPUTE};
        rec();
        auto *d = r.put<CgRecDispatch>(CG_REC_DISPATCH);
        d->x = d->y = d->z = 1;

        cg::Bindless bindless;
        cg::Batch batch{};
        batch.s = &schedule, batch.bt = &bindless, batch.fence = 1, batch.progs = programs, batch.sync = true;
        {
            static std::string commands;
            commands.clear();
            DynamicCalls<cg::vkCmdPipelineBarrier2> full(+[](VkCommandBuffer, const VkDependencyInfo *dep) {
                if (dep->memoryBarrierCount == 1 && !dep->imageMemoryBarrierCount && !dep->bufferMemoryBarrierCount &&
                    dep->pMemoryBarriers->srcStageMask == VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT &&
                    dep->pMemoryBarriers->dstStageMask == VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT)
                    commands += 'B';
            });
            DynamicCalls<cg::vkCmdBeginRendering> begin(+[](VkCommandBuffer, const VkRenderingInfo *) { commands += 'R'; });
            DynamicCalls<cg::vkCmdEndRendering> end(+[](VkCommandBuffer) { commands += 'E'; });
            DynamicCalls<cg::vkCmdDispatch> dispatch(+[](VkCommandBuffer, uint32_t, uint32_t, uint32_t) { commands += 'D'; });
            DynamicCalls<cg::vkCmdFillBuffer> fill(
                +[](VkCommandBuffer, VkBuffer, VkDeviceSize, VkDeviceSize, uint32_t) { commands += 'F'; });
            if (be->execute(v, batch) && be->drain_encode) be->drain_encode(v);
            T_EQ_U64(cg::vk_wait(v, 1, "barrier_elide"), VK_SUCCESS);
            T_EQ_U64(begin.count, 2);
            const size_t render = commands.find('R');
            T_CHECK(render != std::string::npos && render > 0 && commands[render - 1] == 'B');
            const char *expected = enabled ? "REBREBFBDB" : "REBBREBBFBBDB";
            const bool ordered = render != std::string::npos && commands.compare(render, strlen(expected), expected) == 0;
            if (!ordered) fprintf(stderr, "t_core_vk: barrier elision %d: recorded %s, expected %s\n",
                                  enabled, commands.c_str(), expected);
            T_CHECK(ordered);
        }
        // Both render passes, the fill and the dispatch need a barrier after their work.
        T_EQ_U64(batch.barriers, enabled ? 5 : 8);
        T_EQ_U64(batch.barriers_saved, enabled ? 4 : 1);
        cg::programs_free(programs);
        be->destroy(v);
    }
    set_env("CG_VK_SCOPED_BARRIERS", had_scoped ? saved_scoped.c_str() : nullptr);
    set_env("CG_VK_BARRIER_ELIDE", had_setting ? saved.c_str() : nullptr);
    set_env("CG_VK_DEVICE_DIAG", had_diag ? saved_diag.c_str() : nullptr);
}

#ifndef __PROSPERO__
void scoped_barriers_test(bool instrumented = false) {
    struct EnvBackup {
        const char *name;
        std::optional<std::string> value;
        explicit EnvBackup(const char *key) : name(key) {
            if (const char *setting = getenv(name)) value = setting;
        }
        ~EnvBackup() { set_env(name, value ? value->c_str() : nullptr); }
    };
    const EnvBackup scoped("CG_VK_SCOPED_BARRIERS"), prof("CG_VK_PASS_PROF"), diag("CG_VK_DEVICE_DIAG"),
        bounds("CG_VK_SHADER_BOUNDS"), access("CG_VK_SHADER_ACCESS_DIAG"), split("CG_VK_SPLIT_DRAWS"),
        keep("CG_VK_STORE_KEEP");
    const bool store_keep = instrumented || !keep.value || atoi(keep.value->c_str()) != 0;
    if (instrumented) set_env(keep.name, "1");
    set_env(prof.name, "0");
    set_env(diag.name, "0");
    set_env(bounds.name, instrumented ? "1" : "0");
    set_env(access.name, instrumented ? "1" : "0");
    set_env(split.name, "3");
    constexpr uint64_t gpu_pool = 2 << 20, vertex = gpu_pool, draw_args = gpu_pool + 4096;
    constexpr uint64_t groups = draw_args + 64, storage = draw_args + 128, uniform = 4096;
    constexpr uint32_t tex_id = 21;
    const float vertices[][4] = {{-1, -1, 0, 1}, {3, -1, 0, 1}, {-1, 3, 0, 1}};
    CgImage source = image(), target = source, depth = source, depth_copy;
    target.addr += 65536;
    depth.addr += 2 * 65536;
    depth.format = 0x34;   // D32F
    depth_copy = depth;
    depth_copy.addr += 65536;
    const CgView view = whole();
    const CgRegion region{0, 0, 0, 64, 64, 1};

    Sph vh(CG_SHADER_VERTEX), ph(CG_SHADER_FRAGMENT);
    vh.vtg_in(0), vh.vtg_pos_out();
    ph.b[0x48] |= 0xf;
    auto vs = make_stage(CG_SHADER_VERTEX, vh.b, {ald(0, 0x80, 4), ast(0x70, 0, 4)});
    auto sample = make_stage(CG_SHADER_FRAGMENT, ph.b, {tld_c3(0)});
    auto store = make_stage(CG_SHADER_FRAGMENT, ph.b, {ldc(4, 3, 8, 1), mov_int(0, 42), stg(4, 0, 0),
                                                      mov_imm(0, 1), mov_imm(1, 0), mov_imm(2, 0), mov_imm(3, 1)});
    auto cs = make_compute({ldc(4, 0, 0x10, 1), mov_int(0, 3), stg(4, 0, 0), mov_int(0, 1), stg(4, 0, 4),
                            mov_int(0, 0), stg(4, 0, 8), stg(4, 0, 12)}, true);
    auto noop = make_compute({mov_int(0, 1)}, false);
    const CgStageCode sample_code[] = {code_of(CG_STAGE_VS, vs), code_of(CG_STAGE_FS, sample)};
    const CgStageCode store_code[] = {code_of(CG_STAGE_VS, vs), code_of(CG_STAGE_FS, store)};
    const auto cs_code = code_of(CG_STAGE_CS, cs), noop_code = code_of(CG_STAGE_CS, noop);

    for (const char *mode : {static_cast<const char *>(nullptr), "0", "1"}) {
        if (instrumented && (!mode || strcmp(mode, "1"))) continue;
        const bool enabled = !mode || !strcmp(mode, "1");
        set_env(scoped.name, mode);
        CgCoreConfig cfg{};
        cfg.device = CG_DEVICE_VULKAN, cfg.mem_mode = CG_MEM_MIRROR, cfg.sync_pipelines = 1;
        const CgCoreHost host{nullptr, nullptr, quiet};
        const char *why = nullptr;
        auto *be = cg::vk_backend_new(&cfg, &host, &why);
        T_CHECK(be);
        if (!be) continue;
        auto *v = static_cast<cg::Vk *>(be->self);
        T_EQ_U64(v->scoped_barriers, enabled);
        if (instrumented) {
            T_CHECK(v->shader_bounds);
            if (!v->shader_access_address) puts("t_core_vk: scoped shader access diagnostics unavailable");
        } else {
            T_EQ_U64(v->shader_access_address, 0);
        }
        memset(mem, 0, MEM_BYTES);
        memcpy(mem, vertices, sizeof vertices);
        memcpy(mem + uniform, &tex_id, sizeof tex_id);
        const uint64_t store_addr = A(storage), args_addr = A(draw_args);
        const uint32_t store_size = sizeof(uint32_t);
        memcpy(mem + uniform + 8, &store_addr, sizeof store_addr);
        memcpy(mem + uniform + 16, &store_size, sizeof store_size);
        be->pool_add(v, A(0), gpu_pool, CG_POOL_CPU_VISIBLE, nullptr);
        be->pool_add(v, A(gpu_pool), MEM_BYTES - gpu_pool, 0, nullptr);
        cg::ProgramsConfig pc{};
        pc.sync = 1, pc.build = be->program_build, pc.release = be->program_release, pc.be_self = v;
        auto *programs = cg::programs_new(pc);
        be->set_programs(v, programs);
        auto program = [&](const CgStageCode *code, unsigned count) {
            const uint32_t id = cg::programs_add(programs, code, count);
            T_CHECK(cg::programs_ready(programs, cg::programs_get(programs, id), 1));
            return id;
        };
        const uint32_t sample_id = program(sample_code, 2), store_id = program(store_code, 2);
        const auto *sample_prog = cg::programs_get(programs, sample_id);
        const auto *sample_vk = sample_prog ? static_cast<const cg::VkProg *>(sample_prog->be) : nullptr;
        T_CHECK(sample_vk && !sample_vk->has_shader_writes);
        const uint32_t compute_id = program(&cs_code, 1), noop_id = program(&noop_code, 1);
        cg::Bindless bindless;
        bindless.set_texture(tex_id, &source, &view);
        cg::Schedule schedule{};
        auto attach = [&](const CgImage &im) {
            return cg::Attach{im, view, cg_image_key(&im), im.addr, im.addr + im.size, im.width, im.height};
        };
        auto begin = [&] {
            schedule.items.push_back({cg::IT_BEGIN, (uint32_t)schedule.passes.size(), nullptr});
            auto &pass = schedule.passes.emplace_back();
            pass.w = pass.h = 64;
            pass.gs_scan_unneeded = 1;
            return &pass;
        };
        auto end = [&] { schedule.items.push_back({cg::IT_END, (uint32_t)schedule.passes.size() - 1, nullptr}); };
        auto rec = [&] { schedule.items.push_back({cg::IT_REC, 0, reinterpret_cast<const CgRecHdr *>(r.buf + r.w.used)}); };
        auto barrier = [&] { rec(); r.put<CgRecBarrier>(CG_REC_BARRIER)->bits = 1; };
        auto color_pass = [&](const CgImage &im) {
            auto &p = *begin();
            p.ncolor = p.has_color[0] = p.wrote[0] = 1;
            p.color[0] = attach(im);
            p.load[0] = cg::LOAD_CLEAR;
            return &p;
        };

        r.start();
        auto *color = color_pass(source);
        color->clear[0].f[1] = color->clear[0].f[3] = 1;
        end();
        auto *ds = begin();
        ds->has_depth = ds->wrote_depth = 1;
        ds->depth = attach(depth);
        ds->load_depth = cg::LOAD_CLEAR;
        ds->clear_depth = 0.5f;
        end();
        auto *kept = begin();
        kept->has_depth = kept->read_ds = 1;
        kept->depth = attach(depth);
        kept->load_depth = kept->load_stencil = cg::LOAD_LOAD;
        end();
        rec();
        *r.put<CgRecCopyImage>(CG_REC_COPY_I2I) = {depth, depth_copy, view, view, region, region};

        rec();
        *r.put<CgRecFillBuf>(CG_REC_FILL_BUF) = {A(draw_args), sizeof(VkDrawIndirectCommand), 0};
        rec();
        *r.put<CgRecFillBuf>(CG_REC_FILL_BUF) = {A(groups), 12, 1};
        barrier();
        rec();
        *r.put<CgRecCopyBuf>(CG_REC_COPY_BUF) = {A(0), A(vertex), sizeof vertices};
        barrier();
        rec();
        *r.put<CgRecProgram>(CG_REC_PROGRAM) = {noop_id, CG_PROGRAM_COMPUTE};
        rec();
        r.put<CgRecDispatch>(CG_REC_DISPATCH)->ind = A(groups);
        barrier();
        rec();
        *r.put<CgRecProgram>(CG_REC_PROGRAM) = {compute_id, CG_PROGRAM_COMPUTE};
        rec();
        auto *bank = r.put<CgRecConst>(CG_REC_CONST, 0x20);
        bank->stage = CG_STAGE_CS, bank->bank = 0, bank->size = 0x20;
        const uint32_t arg_size = sizeof(VkDrawIndirectCommand);
        auto *bytes = reinterpret_cast<uint8_t *>(bank + 1);
        memcpy(bytes + 0x10, &args_addr, sizeof args_addr);
        memcpy(bytes + 0x18, &arg_size, sizeof arg_size);
        rec();
        auto *dispatch = r.put<CgRecDispatch>(CG_REC_DISPATCH);
        dispatch->x = dispatch->y = dispatch->z = 1;
        auto *draw_pass = color_pass(target);
        draw_pass->indirect = cg::PASS_INDIRECT_ARRAYS;
        draw_pass->draws = 1;
        rec();
        auto *vp = r.put<CgRecViewports>(CG_REC_VIEWPORTS);
        vp->n = 1, vp->v[0][2] = vp->v[0][3] = 64;
        rec();
        auto *va = r.put<CgRecVattr>(CG_REC_VATTR);
        va->n = 1, va->a[0] = CgVattr{0x2e, 0, 0};
        rec();
        auto *stream = r.put<CgRecVstream>(CG_REC_VSTREAM);
        stream->n = 1, stream->stride[0] = 16;
        rec();
        auto *vb = r.put<CgRecVbuf>(CG_REC_VBUF);
        vb->n = 1, vb->r[0] = {A(vertex), sizeof vertices};
        rec();
        auto *ub = r.put<CgRecBuf>(CG_REC_UBO);
        ub->stage = CG_STAGE_FS, ub->index = 0, ub->r = {A(uniform), 256};
        rec();
        *r.put<CgRecProgram>(CG_REC_PROGRAM) = {sample_id, 3};
        rec();
        *r.put<CgRecDrawIndirect>(CG_REC_DRAW_INDIRECT) = {4, -1, 1, 0, 0, args_addr, 0};
        end();
        barrier();
        color_pass(source)->draws = 1;
        rec();
        auto *scissor = r.put<CgRecScissors>(CG_REC_SCISSORS);
        scissor->n = 1, scissor->r[0][2] = scissor->r[0][3] = 1;
        rec();
        *r.put<CgRecProgram>(CG_REC_PROGRAM) = {store_id, 3};
        rec();
        draw();
        end();
        schedule.draws = 2;

        cg::Batch batch{};
        batch.s = &schedule, batch.bt = &bindless, batch.fence = 1, batch.progs = programs, batch.sync = true;
        enum { PASS, DIRECT, INDIRECT, FILL, COPY, SPLIT, WORK_KINDS };
        static std::vector<VkMemoryBarrier2> after[WORK_KINDS];
        static std::vector<VkRenderingAttachmentInfo> depth_attachments;
        static VkCommandBuffer pass_cb;
        static int pending;
        static VkPipeline compute_pipeline, bound_compute;
        const auto *compute_prog = cg::programs_get(programs, compute_id);
        const auto *compute_vk = compute_prog ? static_cast<const cg::VkProg *>(compute_prog->be) : nullptr;
        compute_pipeline = compute_vk ? compute_vk->cs_pipe : VK_NULL_HANDLE;
        bound_compute = VK_NULL_HANDLE;
        for (auto &list : after) list.clear();
        depth_attachments.clear();
        pass_cb = VK_NULL_HANDLE;
        pending = -1;
        {
            DynamicCalls<cg::vkCmdBeginRendering> render(+[](VkCommandBuffer, const VkRenderingInfo *info) {
                if (info->pDepthAttachment) depth_attachments.push_back(*info->pDepthAttachment);
            });
            DynamicCalls<cg::vkCmdEndRendering> pass(+[](VkCommandBuffer cb) { pending = PASS, pass_cb = cb; });
            DynamicCalls<cg::vkCmdBindPipeline> bind(
                +[](VkCommandBuffer, VkPipelineBindPoint point, VkPipeline pipeline) {
                    if (point == VK_PIPELINE_BIND_POINT_COMPUTE) bound_compute = pipeline;
                });
            DynamicCalls<cg::vkCmdDispatch> direct(+[](VkCommandBuffer, uint32_t, uint32_t, uint32_t) {
                if (compute_pipeline && bound_compute == compute_pipeline) pending = DIRECT;
            });
            DynamicCalls<cg::vkCmdDispatchIndirect> indirect(+[](VkCommandBuffer, VkBuffer, VkDeviceSize) { pending = INDIRECT; });
            DynamicCalls<cg::vkCmdFillBuffer> fill(
                +[](VkCommandBuffer, VkBuffer, VkDeviceSize, VkDeviceSize size, uint32_t) { if (size == 12) pending = FILL; });
            DynamicCalls<cg::vkCmdCopyBuffer> copy(
                +[](VkCommandBuffer, VkBuffer, VkBuffer, uint32_t count, const VkBufferCopy *regions) {
                    if (count == 1 && regions->size == sizeof vertices) pending = COPY;
                });
            DynamicCalls<cg::vkCmdPipelineBarrier2> barriers(+[](VkCommandBuffer cb, const VkDependencyInfo *dep) {
                if (dep->memoryBarrierCount != 1 || dep->bufferMemoryBarrierCount || dep->imageMemoryBarrierCount ||
                    dep->pMemoryBarriers->dstStageMask != VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT) return;
                if (after[PASS].size() == 4 && cb != pass_cb && after[SPLIT].empty())
                    after[SPLIT].push_back(*dep->pMemoryBarriers);
                if (pending >= 0) {
                    after[pending].push_back(*dep->pMemoryBarriers);
                    pending = -1;
                }
            });
            if (be->execute(v, batch) && be->drain_encode) be->drain_encode(v);
            T_EQ_U64(cg::vk_wait(v, 1, "scoped_barriers"), VK_SUCCESS);
        }
        auto check = [&](int kind, size_t index, VkPipelineStageFlags2 stage, VkAccessFlags2 access) {
            T_CHECK(index < after[kind].size());
            if (index >= after[kind].size()) return;
            const auto &mb = after[kind][index];
            const auto memory = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
            T_EQ_U64(mb.srcStageMask, enabled ? stage : VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
            T_EQ_U64(mb.srcAccessMask, enabled ? access : memory);
            T_EQ_U64(mb.dstStageMask, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
            T_EQ_U64(mb.dstAccessMask, memory | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);
        };
        constexpr auto graphics = VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT, compute = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        constexpr auto draw_indirect = VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT, transfer = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
        constexpr auto color_write = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, shader_write = VK_ACCESS_2_SHADER_WRITE_BIT;
        constexpr auto memory = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
        T_EQ_U64(depth_attachments.size(), 2);
        if (depth_attachments.size() == 2) {
            T_EQ_U64(depth_attachments[1].loadOp, VK_ATTACHMENT_LOAD_OP_LOAD);
            T_EQ_U64(depth_attachments[1].storeOp,
                     store_keep ? VK_ATTACHMENT_STORE_OP_NONE : VK_ATTACHMENT_STORE_OP_STORE);
        }
        T_EQ_U64(after[PASS].size(), 5);
        check(PASS, 0, graphics, color_write);
        check(PASS, 1, graphics, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
        check(PASS, 2, graphics, store_keep ? VkAccessFlags2{0} : VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
        check(PASS, 3, graphics | draw_indirect, color_write | (v->shader_access_address ? shader_write : 0));
        check(PASS, 4, graphics, color_write | shader_write);
        check(SPLIT, 0, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, memory);
        for (int kind : {DIRECT, INDIRECT, FILL, COPY}) T_EQ_U64(after[kind].size(), 1);
        check(DIRECT, 0, compute, shader_write);
        check(INDIRECT, 0, compute | draw_indirect, shader_write);
        check(FILL, 0, transfer, VK_ACCESS_2_TRANSFER_WRITE_BIT);
        check(COPY, 0, transfer, VK_ACCESS_2_TRANSFER_WRITE_BIT);
        T_EQ_U64(batch.draws_skipped, 0);
        T_EQ_U64(batch.dispatches_skipped, 0);

        const CgRegion center{32, 32, 0, 1, 1, 1};
        uint8_t pixel[4]{};
        const uint8_t green[] = {0, 255, 0, 255};
        T_CHECK(be->read_image(v, &target, &view, &center, pixel, sizeof pixel, sizeof pixel));
        T_CHECK(!memcmp(pixel, green, sizeof pixel));
        struct DepthResult { uint64_t addr; float value; } result{depth_copy.addr, 0};
        be->gpu_images(v, +[](void *user, const CgImage *im, uint32_t, const uint8_t *data, uint64_t size) {
            auto &out = *static_cast<DepthResult *>(user);
            if (im->addr == out.addr && size >= sizeof out.value) memcpy(&out.value, data, sizeof out.value);
        }, &result, nullptr);
        T_CHECK(result.value == 0.5f);
        uint32_t stored = 0;
        be->gpu_pools(v, +[](void *user, uint64_t pool, uint64_t offset, const uint8_t *data, uint64_t size) {
            if (pool == A(gpu_pool) && offset <= storage - gpu_pool && offset + size >= storage - gpu_pool + sizeof(uint32_t))
                memcpy(user, data + (storage - gpu_pool - offset), sizeof(uint32_t));
        }, &stored);
        T_EQ_U64(stored, 42);
        cg::programs_free(programs);
        be->destroy(v);
    }
}

bool scoped_barriers_diag_test(char *exe) {
    // The translator freezes the host profile on its first translation.
    char prog[] = "t_core_vk";
    char mode[] = "--scoped-barriers-diag";
    char *args[] = {prog, mode, nullptr};
#ifdef _WIN32
    return _spawnvp(_P_WAIT, exe, args) == 0;
#else
    pid_t child;
    if (posix_spawnp(&child, exe, nullptr, nullptr, args, environ)) return false;
    int status;
    pid_t waited;
    do {
        waited = waitpid(child, &status, 0);
    } while (waited < 0 && errno == EINTR);
    return waited == child && WIFEXITED(status) && WEXITSTATUS(status) == 0;
#endif
}
#endif

void dynamic_emit_diff_test() {
    CgCoreConfig cfg{};
    cfg.device = CG_DEVICE_VULKAN, cfg.mem_mode = CG_MEM_MIRROR, cfg.pipelines = 1, cfg.sync_pipelines = 1, cfg.geometry_emulation = 1;
    const CgCoreHost host{nullptr, nullptr, quiet};
    const char *why = nullptr;
    const char *diff_env = getenv("CG_VK_DYNAMIC_DIFF");
    const std::string saved_diff = diff_env ? diff_env : "";
    const bool had_diff = diff_env != nullptr;
    set_env("CG_VK_DYNAMIC_DIFF", "0");
    cg::Backend *be = cg::vk_backend_new(&cfg, &host, &why);
    set_env("CG_VK_DYNAMIC_DIFF", had_diff ? saved_diff.c_str() : nullptr);
    T_CHECK(be);
    if (!be) return;
    auto *v = static_cast<cg::Vk *>(be->self);
    T_CHECK(!v->dynamic_diff);
    v->dynamic_diff = true;
    be->pool_add(v, A(0), MEM_BYTES, CG_POOL_CPU_VISIBLE, nullptr);
    cg::ProgramsConfig pc{};
    pc.emulate_geometry = v->emulate_gs;
    pc.sync = 1, pc.build = be->program_build, pc.release = be->program_release, pc.be_self = v;
    auto *programs = cg::programs_new(pc);
    be->set_programs(v, programs);
    Sph vh(CG_SHADER_VERTEX);
    vh.vtg_in(0), vh.vtg_pos_out();
    uint32_t ids[2]{};
    bool ready = true;
    for (unsigned i = 0; i < 2; ++i) {
        Stage vs = make_stage(CG_SHADER_VERTEX, vh.b, {ald(0, 0x80, 4), ast(0x70, 0, 4), mov_int(5, i)});
        const auto code = code_of(CG_STAGE_VS, vs);
        ids[i] = cg::programs_add(programs, &code, 1);
        ready &= cg::programs_ready(programs, cg::programs_get(programs, ids[i]), 1);
    }
    T_CHECK(ready);
    if (ready) {
        const bool multi = v->has_multi_viewport && v->props.limits.maxViewports >= 2;
        if (multi) static_cast<cg::VkProg *>(cg::programs_get(programs, ids[1])->be)->viewports = 2;
        CgImage normal = image(), integer = normal;
        integer.addr += 65536, integer.format = 0x27;
        auto target = [](const CgImage &im) { targets()->color[0] = im; };
        auto state = [](uint32_t kind, uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
            auto *s = r.put<CgRecState>(CG_REC_STATE);
            s->kind = kind, s->v[0] = a, s->v[1] = b, s->v[2] = c, s->v[3] = d;
        };
        auto program = [&](unsigned i) {
            auto *pr = r.put<CgRecProgram>(CG_REC_PROGRAM);
            pr->program = ids[i], pr->stages = 1;
        };
        static std::vector<VkBool32> blend;
        blend.clear();
        cg::Bindless bt;
        const char *split = getenv("CG_VK_SPLIT_DRAWS");
        const std::string saved_split = split ? split : "";
        const bool had_split = split != nullptr;
        {
            DynamicCalls<cg::vkCmdSetViewportWithCount> viewport;
            DynamicCalls<cg::vkCmdSetScissorWithCount> scissor;
            DynamicCalls<cg::vkCmdSetCullMode> cull;
            DynamicCalls<cg::vkCmdSetFrontFace> front;
            DynamicCalls<cg::vkCmdSetPolygonModeEXT> polygon;
            DynamicCalls<cg::vkCmdSetDepthBiasEnable> bias_enable;
            DynamicCalls<cg::vkCmdSetDepthBias> bias;
            DynamicCalls<cg::vkCmdSetColorBlendEnableEXT> enable(
                +[](VkCommandBuffer, uint32_t, uint32_t, const VkBool32 *values) { blend.push_back(values[0]); });
            DynamicCalls<cg::vkCmdSetColorBlendEquationEXT> equation;
            DynamicCalls<cg::vkCmdSetBlendConstants> constant;
            DynamicCalls<cg::vkCmdSetRasterizerDiscardEnable> discard;
            DynamicCalls<cg::vkCmdSetDepthClampEnableEXT> clamp;
            DynamicCalls<cg::vkCmdSetRasterizationSamplesEXT> samples;
            DynamicCalls<cg::vkCmdSetSampleMaskEXT> sample_mask;
            DynamicCalls<cg::vkCmdSetAlphaToCoverageEnableEXT> a2c;
            DynamicCalls<cg::vkCmdSetPrimitiveRestartEnable> restart;
            set_env("CG_VK_SPLIT_DRAWS", "0");
            r.start();
            program(0);
            target(normal);
            state(CG_STATE_POLY, 0, 0, 2, 0);
            state(CG_STATE_MS, 0, 0, 0, 0);
            state(CG_STATE_COLOR, 1, 0, 8, 0);
            r.put<CgRecBlendColor>(CG_REC_BLEND_COLOR)->rgba[0] = 0.0f;
            auto vp = r.put<CgRecViewports>(CG_REC_VIEWPORTS);
            vp->first = 0, vp->n = 1, vp->v[0][2] = vp->v[0][3] = 64;
            auto sc = r.put<CgRecScissors>(CG_REC_SCISSORS);
            sc->first = 0, sc->n = 1, sc->r[0][2] = sc->r[0][3] = 64;
            draw();

            state(CG_STATE_POLY, 4, 0, 2, 0);
            state(CG_STATE_MS, 0, 0, 0, 1);
            state(CG_STATE_COLOR, 1, 1, 8, 0);
            *r.put<CgRecPrimRestart>(CG_REC_PRIM_RESTART) = {1, 0};
            *r.put<CgRecPrimRestart>(CG_REC_PRIM_RESTART) = {0, 0};
            vp = r.put<CgRecViewports>(CG_REC_VIEWPORTS);
            vp->first = 1, vp->n = 1, vp->v[0][2] = vp->v[0][3] = 32;
            sc = r.put<CgRecScissors>(CG_REC_SCISSORS);
            sc->first = 1, sc->n = 1, sc->r[0][2] = sc->r[0][3] = 32;
            r.put<CgRecBlendColor>(CG_REC_BLEND_COLOR)->rgba[0] = -0.0f;
            draw();
            *r.put<CgRecFlag>(CG_REC_FLAG) = {CG_FLAG_RASTER_DISCARD, 1};
            r.put<CgRecPolyOffset>(CG_REC_POLY_OFFSET)->units = 1;
            draw();
            if (multi) {
                program(1);
                draw();
                program(0);
                draw();
            }
            target(integer);
            draw();
            target(normal);
            draw();
            cg::Batch batch{};
            T_EQ_U64(execute_records(be, bt, 1, programs, &batch), 0);
            T_EQ_U64(viewport.count, multi ? 3 : 1);
            T_EQ_U64(scissor.count, multi ? 3 : 1);
            T_EQ_U64(cull.count, 1);
            T_EQ_U64(front.count, 1);
            T_EQ_U64(polygon.count, !(v->statics & cg::PS_POLYGON));
            T_EQ_U64(bias_enable.count, 1);
            T_EQ_U64(bias.count, 2);
            T_EQ_U64(equation.count, !(v->statics & cg::PS_BLEND));
            if (!(v->statics & cg::PS_BLEND)) T_CHECK((blend == std::vector<VkBool32>{VK_TRUE, VK_FALSE, VK_TRUE}));
            T_EQ_U64(constant.count, 2);
            T_EQ_U64(discard.count, 2);
            T_EQ_U64(clamp.count, !(v->statics & cg::PS_DEPTH_CLAMP));
            T_EQ_U64(samples.count, !(v->statics & cg::PS_SAMPLES));
            T_EQ_U64(sample_mask.count, samples.count);
            T_EQ_U64(a2c.count, !(v->statics & cg::PS_A2C));
            T_EQ_U64(restart.count, 1);

            const unsigned viewport_before = viewport.count, cull_before = cull.count, constant_before = constant.count;
            const unsigned discard_before = discard.count, restart_before = restart.count, equation_before = equation.count;
            set_env("CG_VK_SPLIT_DRAWS", "1");
            r.start();
            target(normal);
            draw();
            target(integer);
            draw();   // Same state on a new command buffer.
            T_EQ_U64(execute_records(be, bt, 2, programs, &batch), 0);
            T_EQ_U64(viewport.count - viewport_before, 2);
            T_EQ_U64(cull.count - cull_before, 2);
            T_EQ_U64(constant.count - constant_before, 2);
            T_EQ_U64(discard.count - discard_before, 2);
            T_EQ_U64(restart.count - restart_before, 2);
            T_EQ_U64(equation.count - equation_before, v->statics & cg::PS_BLEND ? 0 : 2);
        }
        if (!(v->statics & cg::PS_VERTEX)) {
            auto attr = [](int slot, uint32_t format, uint32_t offset) {
                auto *a = r.put<CgRecVattr>(CG_REC_VATTR);
                a->first = slot, a->n = 1, a->a[0] = {format, offset, 0};
            };
            auto stream = [](uint32_t stride, uint32_t divisor) {
                auto *s = r.put<CgRecVstream>(CG_REC_VSTREAM);
                s->first = 0, s->n = 1, s->stride[0] = stride, s->divisor[0] = divisor;
            };
            uint64_t fence = 3;
            for (bool diff : {true, false}) {
                v->dynamic_diff = diff;
                set_env("CG_VK_SPLIT_DRAWS", "0");
                DynamicCalls<cg::vkCmdSetVertexInputEXT> input;
                r.start();
                program(0);
                target(normal);
                *r.put<CgRecFlag>(CG_REC_FLAG) = {CG_FLAG_RASTER_DISCARD, 1};
                auto *vb = r.put<CgRecVbuf>(CG_REC_VBUF);
                vb->first = 0, vb->n = 1, vb->r[0] = {A(0), 256};
                stream(32, 0);
                attr(0, 0x2e, 0);
                draw();
                attr(0, 0x2e, 0);   // Same guest state.
                draw();
                attr(1, 0x2e, diff ? 4 : 8);   // Dirty guest state, same shader inputs.
                draw();
                attr(0, 0x2e, 4);
                draw();
                attr(0, 0x29, 4);   // RGBA16 float.
                draw();
                stream(24, 0);
                draw();
                stream(24, 1);
                draw();
                cg::Batch batch{};
                T_EQ_U64(execute_records(be, bt, fence++, programs, &batch), 0);
                T_CHECK(diff ? input.count == 5 : input.count >= 6);
            }
            v->dynamic_diff = true;
            set_env("CG_VK_SPLIT_DRAWS", "1");
            {
                DynamicCalls<cg::vkCmdSetVertexInputEXT> input;
                r.start();
                target(normal);
                draw();
                target(integer);
                draw();
                cg::Batch batch{};
                T_EQ_U64(execute_records(be, bt, fence++, programs, &batch), 0);
                T_EQ_U64(input.count, 2);
            }

            static std::vector<uint32_t> attribute_counts;
            DynamicCalls<cg::vkCmdSetVertexInputEXT> input(
                +[](VkCommandBuffer, uint32_t, const VkVertexInputBindingDescription2EXT *, uint32_t na,
                    const VkVertexInputAttributeDescription2EXT *) { attribute_counts.push_back(na); });
            set_env("CG_VK_SPLIT_DRAWS", "0");
            auto before_override = [&] {
                attribute_counts.clear();
                r.start();
                target(normal);
                program(0);
                attr(0, 0x2e, 0);
                stream(16, 0);
                draw();
            };
            auto after_override = [&] {
                program(0);
                draw();
                cg::Batch batch{};
                T_EQ_U64(execute_records(be, bt, fence++, programs, &batch), 0);
                return batch;
            };
            auto *regular = static_cast<cg::VkProg *>(cg::programs_get(programs, ids[0])->be);
            auto *alternate = static_cast<cg::VkProg *>(cg::programs_get(programs, ids[1])->be);
            if (v->standins && alternate->pull) {
                // Force the alternate through its stand-in while the regular program uses its pipeline.
                auto *saved_pull = regular->pull;
                regular->pull = nullptr;
                cfg.standin_only = 1;
                before_override();
                program(1);
                draw();
                T_EQ_U64(after_override().standin_draws, 1);
                T_CHECK((attribute_counts == std::vector<uint32_t>{1, 0, 1}));
                cfg.standin_only = 0;
                regular->pull = saved_pull;
            }
            if (v->has_mesh) {
                auto mesh = mesh_stage(-1);
                const auto code = code_of(CG_STAGE_MESH, mesh);
                const uint32_t mesh_id = cg::programs_add(programs, &code, 1);
                T_CHECK(cg::programs_ready(programs, cg::programs_get(programs, mesh_id), 1));
                before_override();
                *r.put<CgRecProgram>(CG_REC_PROGRAM) = {mesh_id, CG_PROGRAM_MESH};
                *r.put<CgRecDrawMesh>(CG_REC_DRAW_MESH) = {CG_MESH_DIRECT_3D, 1, 1, 1, 1, 0, 0, 0};
                T_EQ_U64(after_override().mesh_draws, 1);
                T_CHECK((attribute_counts == std::vector<uint32_t>{1, 1}));
            }
            if (v->emulate_gs) {
                Sph gh(CG_SHADER_GEOMETRY);
                gh.vtg_pos_in(), gh.vtg_pos_out(), gh.word(3, 7u << 24), gh.word(4, 3);
                auto vs = make_stage(CG_SHADER_VERTEX, vh.b, {ald(0, 0x80, 4), ast(0x70, 0, 4)});
                auto gs = make_stage(CG_SHADER_GEOMETRY, gh.b,
                                     {ald(0, 0x70, 4), ast(0x70, 0, 4), out(1), out(2)});
                const CgStageCode codes[] = {code_of(CG_STAGE_VS, vs), code_of(CG_STAGE_GS, gs)};
                const uint32_t gs_id = cg::programs_add(programs, codes, 2);
                T_CHECK(cg::programs_ready(programs, cg::programs_get(programs, gs_id), 1));
                before_override();
                *r.put<CgRecProgram>(CG_REC_PROGRAM) = {gs_id, 1 | 4};
                auto *d = r.put<CgRecDraw>(CG_REC_DRAW);
                d->prim = 0, d->count = d->instances = 1;
                T_EQ_U64(after_override().gs_draws, 1);
                T_CHECK(attribute_counts.size() >= 3 &&
                        attribute_counts[attribute_counts.size() - 2] == 0 && attribute_counts.back() == 1);
            }
        }
        set_env("CG_VK_SPLIT_DRAWS", had_split ? saved_split.c_str() : nullptr);
    }
    cg::programs_free(programs);
    be->destroy(v);
}

void descriptor_pool_hint_test(bool strict) {
    auto v_owner = std::make_unique<cg::Vk>();
    cg::Vk &v = *v_owner;
    v.strict_import = strict;
    v.fast_descriptor_inputs = true;
    constexpr uint64_t source = 0x10000, target = 0x30000, shadow = source + 4096;
    auto pool = [](uint64_t addr, uint64_t size) {
        cg::PoolBuf p{};
        p.addr = addr, p.size = size;
        return p;
    };
    v.pools = {pool(source, 8192), pool(target, 8192)};
    const cg::PoolBuf *original = cg::vk_mem_descriptor_pool(&v, source, 12);
    T_CHECK(original == &v.pools[0]);
    T_CHECK(cg::vk_mem_find(&v, target, 1) == &v.pools[1]);
    T_CHECK(v.pool_hints[2].pool == original);
    T_CHECK(cg::vk_mem_descriptor_pool(&v, shadow, 12) == original);

    v.pools.insert(v.pools.begin() + 1, pool(shadow, 16));
    ++v.pool_generation;
    T_CHECK(cg::vk_mem_descriptor_pool(&v, shadow, 12) == &v.pools[1]);
    T_CHECK(!cg::vk_mem_descriptor_pool(&v, shadow + 8, 12));
    T_CHECK(!cg::vk_mem_descriptor_pool(&v, shadow + 16, 12));

    v.pools.erase(v.pools.begin() + 1);
    ++v.pool_generation;
    T_CHECK(cg::vk_mem_descriptor_pool(&v, shadow + 16, 12) == &v.pools[0]);
    v.fast_descriptor_inputs = false;
    T_CHECK(cg::vk_mem_descriptor_pool(&v, shadow + 16, 12) == &v.pools[0]);
    if (strict) T_CHECK(v.pool_hints[0].pool == &v.pools[0]);
    else T_CHECK(v.pool_hints[0].generation != v.pool_generation);
}

void storage_descriptor_cache_test(bool strict) {
    auto v = std::make_unique<cg::Vk>();
    v->strict_import = v->fast_descriptor_inputs = strict;
    v->props.limits.maxStorageBufferRange = 65536;
    constexpr uint64_t physical = 0x10000, shadow = physical + 4096, virtual_base = 0x40000;
    auto pool = [](uint64_t addr, uint64_t size, uintptr_t handle) {
        cg::PoolBuf p{};
        p.addr = addr, p.size = size, p.buf = (VkBuffer)handle;
        return p;
    };
    v->pools = {pool(physical, 8192, 1)};
    cg::StorageDescriptorCache cache;
    auto descriptor = [&](uint64_t addr, uint64_t n) { return cache.descriptor_pool(v.get(), CG_STAGE_FS, 0, addr, n); };
    T_CHECK(descriptor(shadow, 12) == &v->pools[0]);
    T_CHECK(cache.ubo_desc_pool[CG_STAGE_FS][0].covers(physical + 16, 12));
    v->pool_hints[2] = {};
    T_CHECK(descriptor(physical + 16, 12) == &v->pools[0]);
    T_CHECK(!v->pool_hints[2].pool);
    T_CHECK(cache.descriptor_pool(v.get(), CG_STAGE_FS, 1, physical, 12) == &v->pools[0]);
    T_CHECK(cache.descriptor_pool(v.get(), CG_STAGE_VS, 0, physical, 12) == &v->pools[0]);

    v->pools.insert(v->pools.begin() + 1, pool(shadow, 32, 2));
    ++v->pool_generation;
    T_CHECK(descriptor(shadow, 12) == &v->pools[1]);
    T_CHECK(!cache.ubo_desc_pool[CG_STAGE_FS][1].pool && !cache.ubo_desc_pool[CG_STAGE_VS][0].pool);
    T_CHECK(!descriptor(shadow + 24, 12));
    T_CHECK(!descriptor(shadow + 32, 12));
    T_CHECK(descriptor(shadow - 4, 12) == &v->pools[0]);
    T_CHECK(!cache.ubo_desc_pool[CG_STAGE_FS][0].covers(shadow - 4, 12));
    T_CHECK(descriptor(shadow - 12, 12) == &v->pools[0]);
    T_CHECK(descriptor(shadow, 12) == &v->pools[1]);

    cg::VirtMap virt;
    virt.pool_add(virtual_base, 8192, CG_POOL_VIRTUAL);
    virt.runs.emplace(virtual_base, cg::VirtMap::Run{virtual_base + 4096, physical});
    virt.runs.emplace(virtual_base + 4096, cg::VirtMap::Run{virtual_base + 8192, physical});
    v->virt = &virt;
    auto target = [&](uint64_t guest, uint32_t bytes, uint32_t resolved_size, VkBuffer buffer, bool hit) {
        for (auto &hint : v->storage_hints) hint = {};
        uint8_t word[12];
        memcpy(word, &guest, 8);
        memcpy(word + 8, &bytes, 4);
        uint64_t addr = 0, reported_guest = 0;
        uint32_t size = 0;
        VkDescriptorBufferInfo info{};
        const auto *p = cg::vk_storage_target(v.get(), word, true, false, &cache, info, addr, size, nullptr, &reported_guest);
        T_CHECK(p && p->buf == buffer && info.buffer == buffer);
        T_EQ_U64(reported_guest, guest);
        T_EQ_U64(addr, physical + 16);
        T_EQ_U64(size, resolved_size);
        T_EQ_U64(info.offset, 16);
        T_EQ_U64(info.range, resolved_size);
        T_EQ_U64(!v->storage_hints[0].pool, hit);
    };
    for (uint32_t n : {32u, 96u, 160u, 224u}) target(physical + 16, n, n, (VkBuffer)1, false);
    for (uint32_t n : {32u, 96u, 160u, 224u}) target(physical + 16, n, n, (VkBuffer)1, true);
    for (uint64_t guest : {virtual_base + 16, virtual_base + 4096 + 16}) {
        target(guest, 4096, 4080, (VkBuffer)1, false);
        target(guest, 4096, 4080, (VkBuffer)1, true);
    }
    // The cache outlives a batch. The same twelve descriptor bytes must follow every virtual map edit made through
    // the production entry (vk_mem_virt_map): a remap to another pool, a shortened run and an unmap.
    T_CHECK(cache.descriptor_pool(v.get(), CG_STAGE_FS, 1, physical, 12) == &v->pools[0]);
    constexpr uint64_t other = 0x20000;
    v->pools.push_back(pool(other, 8192, 5));
    ++v->pool_generation;
    auto resolve = [&](uint64_t guest, uint32_t bytes, VkDescriptorBufferInfo &info) {
        for (auto &hint : v->storage_hints) hint = {};
        uint8_t word[12];
        memcpy(word, &guest, 8);
        memcpy(word + 8, &bytes, 4);
        uint64_t addr = 0;
        uint32_t size = 0;
        info = {};
        return cg::vk_storage_target(v.get(), word, true, false, &cache, info, addr, size);
    };
    VkDescriptorBufferInfo info{};
    T_CHECK(resolve(virtual_base + 16, 4096, info) == &v->pools[0]);
    T_CHECK(info.buffer == (VkBuffer)1 && info.offset == 16 && info.range == 4080);
    T_CHECK(cache.descriptor_pool(v.get(), CG_STAGE_FS, 1, physical, 12) == &v->pools[0]);
    virt.runs[virtual_base] = {virtual_base + 4096, other};
    T_CHECK(cg::vk_mem_virt_map(v.get(), &virt, virtual_base, 4096));
    T_CHECK(cache.descriptor_pool(v.get(), CG_STAGE_FS, 0, physical, 12) == &v->pools[0]);   // (another slot)
    T_CHECK(!cache.ubo_desc_pool[CG_STAGE_FS][1].pool);   // the warmed span went with the map edit
    T_CHECK(resolve(virtual_base + 16, 4096, info) == &v->pools[2]);
    T_CHECK(info.buffer == (VkBuffer)5 && info.offset == 16 && info.range == 4080);
    virt.runs[virtual_base] = {virtual_base + 2048, other};
    T_CHECK(cg::vk_mem_virt_map(v.get(), &virt, virtual_base, 4096));
    T_CHECK(resolve(virtual_base + 16, 4096, info) == &v->pools[2]);
    T_CHECK(info.buffer == (VkBuffer)5 && info.offset == 16 && info.range == 2032);
    virt.runs.erase(virtual_base);
    T_CHECK(cg::vk_mem_virt_map(v.get(), &virt, virtual_base, 4096));
    const auto *gone = resolve(virtual_base + 16, 4096, info);
    T_CHECK(gone != &v->pools[2] && info.buffer != (VkBuffer)5);
    virt.runs[virtual_base] = {virtual_base + 4096, physical};
    T_CHECK(cg::vk_mem_virt_map(v.get(), &virt, virtual_base, 4096));
    T_CHECK(resolve(virtual_base + 16, 4096, info) == &v->pools[0]);
    T_CHECK(info.buffer == (VkBuffer)1 && info.offset == 16 && info.range == 4080);
    v->pools.pop_back();
    ++v->pool_generation;
    // Same hash, distinct size. Cache entries must compare all twelve bytes.
    target(physical + 16, 288, 288, (VkBuffer)1, false);
    target(physical + 16, 32, 32, (VkBuffer)1, false);
    v->pools[0].buf = (VkBuffer)3;
    ++v->pool_generation;
    for (uint32_t n : {32u, 96u, 160u, 224u}) target(physical + 16, n, n, (VkBuffer)3, false);
    target(virtual_base + 16, 4096, 4080, (VkBuffer)3, false);
    v->pools.erase(v->pools.begin() + 1);
    ++v->pool_generation;
    T_CHECK(descriptor(shadow + 32, 12) == &v->pools[0]);
}

void index_pool_span_test(bool strict) {
    auto v = std::make_unique<cg::Vk>();
    v->strict_import = v->fast_descriptor_inputs = strict;
    auto pool = [](uint64_t addr, uint64_t size, uintptr_t handle) {
        cg::PoolBuf p{};
        p.addr = addr, p.size = size, p.buf = (VkBuffer)handle;
        return p;
    };
    v->pools = {pool(0x10000, 8192, 1), pool(0x20000, 4096, 2)};
    cg::IndexPoolSpan span;
    T_CHECK(span.find(v.get(), 0x10000, 6) == &v->pools[0]);
    T_EQ_U64(span.end, 0x12000);
    v->pool_hints[3] = {};
    T_CHECK(span.find(v.get(), 0x10002, 6) == &v->pools[0]);
    T_CHECK(!v->pool_hints[3].pool);   // no backend lookup on the second draw

    v->pools.insert(v->pools.begin() + 1, pool(0x11000, 16, 3));
    ++v->pool_generation;
    T_CHECK(span.find(v.get(), 0x11000, 6) == &v->pools[1]);
    T_CHECK(!span.find(v.get(), 0x1100e, 6));
    T_CHECK(span.find(v.get(), 0x10000, 6) == &v->pools[0]);
    T_EQ_U64(span.end, 0x11000);
    T_CHECK(span.find(v.get(), 0x11000, 6) == &v->pools[1]);
    T_CHECK(!span.find(v.get(), 0x11010, 6));
    v->pools.erase(v->pools.begin() + 1);
    ++v->pool_generation;
    T_CHECK(span.find(v.get(), 0x11000, 6) == &v->pools[0]);
    T_EQ_U64(span.generation, v->pool_generation);
}

void vertex_pool_span_test() {
    auto v = std::make_unique<cg::Vk>();
    constexpr uint64_t base = 0x10000, shadow = base + 4096, other = 0x20000;
    auto pool = [](uint64_t addr, uint64_t size, uintptr_t handle) {
        cg::PoolBuf p{};
        p.addr = addr, p.size = size, p.buf = (VkBuffer)handle;
        return p;
    };
    for (bool strict : {false, true}) {
        ++v->pool_generation;
        v->strict_import = v->fast_descriptor_inputs = strict;
        v->pools = {pool(base, 8192, 1), pool(other, 4096, 2)};
        cg::IndexPoolSpan streams[2]{};
        T_CHECK(streams[0].find(v.get(), base, 1) == &v->pools[0]);
        T_CHECK(streams[1].find(v.get(), other, 1) == &v->pools[1]);
        v->pool_hints[3] = {};
        T_CHECK(streams[0].find(v.get(), base + 32, 1) == &v->pools[0]);
        T_CHECK(streams[1].find(v.get(), other + 16, 1) == &v->pools[1]);
        T_CHECK(!v->pool_hints[3].pool);
        T_EQ_U64(streams[0].end, base + 8192);
        T_EQ_U64(streams[1].end, other + 4096);

        v->pools.insert(v->pools.begin() + 1, pool(shadow, 16, 3));
        ++v->pool_generation;
        T_CHECK(streams[0].find(v.get(), shadow - 1, 1) == &v->pools[0]);
        T_EQ_U64(streams[0].end, shadow);
        T_CHECK(streams[0].find(v.get(), shadow, 1) == &v->pools[1]);
        T_CHECK(!streams[0].find(v.get(), shadow + 16, 1));
        T_CHECK(streams[1].find(v.get(), other + 16, 1) == &v->pools[2]);
        T_EQ_U64(streams[1].generation, v->pool_generation);

        v->pools.erase(v->pools.begin() + 1);
        ++v->pool_generation;
        T_CHECK(streams[0].find(v.get(), shadow, 1) == &v->pools[0]);
    }
}

void image_level_layout_cache_test() {
    for (uint32_t kind = 0; kind < 9; ++kind) {
        cg::Img im{};
        im.d = image();
        im.d.width = 513, im.d.height = 259, im.d.depth = 17;
        im.d.levels = 10, im.d.tile_h = 4, im.d.tile_d = 2;
        im.d.target = kind == 0 ? 0 : kind == 1 ? 2 : kind == 7 ? 10 : 1;
        im.d.linear = kind == 2 || kind == 3;
        im.d.stride = kind == 2 ? 4096 : 0;
        if (kind == 4) {
            im.d.flags = 0x20, im.d.tile_d = 0, im.d.gob_order = CG_GOB_SWITCH2;
        } else if (kind == 5) {
            im.d.format = 0x42;   // BC1
        } else if (kind == 6) {
            im.d.levels = 0, im.d.samples = 4;
        } else if (kind == 8) {
            im.d.format = UINT32_MAX;
        }
        T_CHECK(!im.level_layout_cache);
        const uint32_t count = im.d.levels ? im.d.levels : 1;
        for (uint32_t l = count + 1; l-- > 0;) {
            cg::LevelLayout ref{}, cached{};
            const bool valid = cg::level_layout(&im.d, l, &ref);
            T_EQ_U64(cg::img_level_layout(&im, l, &cached), valid);
            T_EQ_U64(valid, kind < 7 && l < count);
            T_EQ_U64(ref.offset, cached.offset);
            T_EQ_U64(ref.size, cached.size);
            T_EQ_U64(ref.w, cached.w);
            T_EQ_U64(ref.h, cached.h);
            T_EQ_U64(ref.d, cached.d);
            T_EQ_U64(ref.row_bytes, cached.row_bytes);
            T_EQ_U64(ref.gx, cached.gx);
            T_EQ_U64(ref.th, cached.th);
            T_EQ_U64(ref.td, cached.td);
            T_EQ_U64(ref.bpb, cached.bpb);
            T_EQ_U64(ref.gob, cached.gob);
        }
        T_EQ_U64(im.level_layout_count, count);
        T_CHECK(bool(im.level_layout_cache) == (kind < 7));
    }
}

void storage_pool_mru_test() {
    CgCoreConfig cfg{};
    cfg.device = CG_DEVICE_VULKAN, cfg.mem_mode = CG_MEM_MIRROR;
    CgCoreHost host{nullptr, nullptr, quiet};
    const char *why = nullptr;
    cg::Backend *be = cg::vk_backend_new(&cfg, &host, &why);
    T_CHECK(be);
    if (!be) return;
    auto *v = static_cast<cg::Vk *>(be->self);
    v->strict_import = true;
    constexpr uint64_t stride = 128 << 10, size = stride / 2;
    for (size_t i = 0; i < 4; ++i) be->pool_add(v, A(i * stride), size, 0, nullptr);
    T_EQ_U64(v->pools.size(), 4);
    if (v->pools.size() == 4) {
        for (size_t lap = 0; lap < 3; ++lap)
            for (size_t i = 0; i < 4; ++i) {
                const uint64_t addr = A(i * stride + 64);
                const auto *pool = cg::vk_mem_storage_buf(v, addr, 32);
                T_CHECK(pool == &v->pools[i] && pool->buf);
                T_CHECK(v->storage_hints[0].pool == pool);
            }
        for (size_t i = 0; i < 4; ++i) T_CHECK(v->storage_hints[i].pool == &v->pools[3 - i]);
        T_CHECK(!cg::vk_mem_storage_buf(v, A(size - 8), 16));
        cg::vk_mem_pool_remove(v, A(stride), 0);
        T_EQ_U64(v->pools.size(), 3);
        T_CHECK(!cg::vk_mem_storage_buf(v, A(stride + 64), 32));
        T_CHECK(cg::vk_mem_storage_buf(v, A(2 * stride + 64), 32) == &v->pools[1]);
        T_EQ_U64(v->storage_hints[0].generation, v->pool_generation);
    }
    be->destroy(v);
}

void import_descriptor_coverage_test() {
    CgCoreConfig cfg{};
    cfg.device = CG_DEVICE_VULKAN, cfg.mem_mode = CG_MEM_IMPORT, cfg.mem_no_placed = 1;
    const CgCoreHost host{nullptr, nullptr, quiet};
    const char *why = nullptr;
    cg::Backend *be = cg::vk_backend_new(&cfg, &host, &why);
    T_CHECK(be);
    if (!be) return;
    auto *v = static_cast<cg::Vk *>(be->self);
    be->pool_add(v, A(0), MEM_BYTES, CG_POOL_CPU_VISIBLE, nullptr);
    if (v->pools.empty() || v->pools[0].kind != cg::POOL_IMPORTED) {
        puts("t_core_vk: IMPORT descriptor coverage skipped (no host import)");
        be->destroy(v);
        return;
    }
    v->strict_import = v->import_stats = v->fast_descriptor_inputs = true;
    cg::ProgramsConfig pc{};
    pc.sync = 1, pc.build = be->program_build, pc.release = be->program_release, pc.be_self = v;
    auto *programs = cg::programs_new(pc);
    be->set_programs(v, programs);
    constexpr uint32_t value = 0x234567;
    Stage cs = make_compute({mov_int(0, value), ldc(4, 3, 0, 1), stg(4, 0, 0)}, false);
    const CgStageCode code{CG_STAGE_CS, cs.ctl.data(), cs.code.data(), (uint32_t)cs.code.size(), (uint32_t)cs.ctl.size()};
    const uint32_t prog = cg::programs_add(programs, &code, 1);
    auto *program = cg::programs_get(programs, prog);
    T_CHECK(cg::programs_ready(programs, program, 1));
    const auto &vp = *static_cast<const cg::VkProg *>(program->be);
    const auto &writes = vp.mirror_stage[CG_STAGE_CS].bindings;
    T_CHECK(!writes.empty());
    for (const auto &entry : writes) {
        const auto &bindings = vp.binding_meta[CG_STAGE_CS];
        const auto meta = std::find_if(bindings.begin(), bindings.end(), [&](const auto &binding) {
            return binding.binding == vp.binding_base[CG_STAGE_CS] + entry.first;
        });
        T_CHECK(meta != bindings.end() && meta->write == &entry.second && meta->writable && !meta->readonly);
    }
    cg::Bindless bt;
    constexpr uint64_t desc = 4096, first = 8192, second = 12288, unrelated = 16384;
    for (uint64_t frame = 1; frame <= 2; ++frame) {
        if (frame == 2) {
            v->coarse_ledger = true;
            auto &pool = v->pools[0];
            const uint64_t a = pool.addr;
            auto &promos = v->import_promotions;
            promos[((a >> 12) ^ (a >> 20) ^ (a >> 26)) % std::size(promos)] = {a, v->seq_submitted, pool.buf};
            T_CHECK(v->seq_submitted && (v->seq_submitted + 1) % 64 != 1);
        }
        memset(mem, 0, 32768);
        const uint64_t initial = A(first), replacement = A(second);
        const uint32_t size = 4;
        memcpy(mem + desc, &initial, 8);
        memcpy(mem + desc + 8, &size, 4);
        r.start();
        auto *pr = r.put<CgRecProgram>(CG_REC_PROGRAM);
        pr->program = prog, pr->stages = CG_PROGRAM_COMPUTE;
        auto *ubo = r.put<CgRecBuf>(CG_REC_UBO);
        ubo->stage = CG_STAGE_CS, ubo->index = 0, ubo->r = {A(desc), 16};
        auto dispatch = [&] {
            auto *d = r.put<CgRecDispatch>(CG_REC_DISPATCH);
            d->x = d->y = d->z = 1;
        };
        update(unrelated, 4, 0xa5);
        dispatch();
        dispatch();   // Same live descriptor bytes, before the recorded update changes the target.
        auto *u = r.put<CgRecUpdate>(CG_REC_UPDATE, sizeof replacement);
        u->dst = A(desc), u->size = sizeof replacement;
        memcpy(u + 1, &replacement, sizeof replacement);
        dispatch();
        cg::Batch stats{};
        T_EQ_U64(execute_records(be, bt, frame, programs, &stats, true), 0);
        T_EQ_U64(stats.dispatches_skipped, 0);
        T_CHECK(stats.import_frame[cg::IF_STORAGE_LIVE_READS] > 0);
        uint32_t result[2];
        memcpy(&result[0], mem + first, 4);
        memcpy(&result[1], mem + second, 4);
        T_EQ_U64(result[0], value);
        T_EQ_U64(result[1], value);
    }
    cg::programs_free(programs);
    be->destroy(v);
}

void import_storage_bank_preflight_test() {
    CgCoreConfig cfg{};
    cfg.device = CG_DEVICE_VULKAN, cfg.mem_mode = CG_MEM_IMPORT, cfg.mem_no_placed = 1;
    const CgCoreHost host{nullptr, nullptr, quiet};
    const char *why = nullptr;
    cg::Backend *be = cg::vk_backend_new(&cfg, &host, &why);
    T_CHECK(be);
    if (!be) return;
    auto *v = static_cast<cg::Vk *>(be->self);
    constexpr uint64_t page = 65536, desc = 4096, second = 8192, output = 2 * page, stride = 256;
    for (uint64_t off : {uint64_t{0}, page, output}) be->pool_add(v, A(off), page, CG_POOL_CPU_VISIBLE, nullptr);
    const bool imported = v->pools.size() == 3 && v->pools[0].kind == cg::POOL_IMPORTED && v->pools[1].kind == cg::POOL_IMPORTED;
    T_CHECK(imported);
    if (!imported) {
        be->destroy(v);
        return;
    }
    v->strict_import = v->import_stats = true;
    cg::ProgramsConfig pc{};
    pc.sync = 1, pc.build = be->program_build, pc.release = be->program_release, pc.be_self = v;
    auto *programs = cg::programs_new(pc);
    be->set_programs(v, programs);
    Stage cs = make_compute({mov_int(0, 17), ldc(4, 3, 16, 1), stg(4, 0, 0),
                             ldc(4, 4, 32, 1), stg(4, 0, 0), ldc(4, 4, 48, 1), stg(4, 0, 0)}, 0);
    const auto code = code_of(CG_STAGE_CS, cs);
    const uint32_t prog = cg::programs_add(programs, &code, 1);
    auto *program = cg::programs_get(programs, prog);
    const bool ready = cg::programs_ready(programs, program, 1);
    T_CHECK(ready);
    if (ready) {
        const auto &vp = *static_cast<const cg::VkProg *>(program->be);
        T_EQ_U64(vp.storage_bank_mask[CG_STAGE_CS], 3);
        T_EQ_U64(vp.storage_bank_lo[CG_STAGE_CS][0], 16);
        T_EQ_U64(vp.storage_bank_hi[CG_STAGE_CS][0], 28);
        T_EQ_U64(vp.storage_bank_lo[CG_STAGE_CS][1], 32);
        T_EQ_U64(vp.storage_bank_hi[CG_STAGE_CS][1], 60);
        auto descriptor = [](uint8_t *word, uint64_t addr) {
            const uint64_t handle = (addr >> 4) | (1ull << 45);   // One 16-byte unit, including high host addresses.
            memcpy(word, &handle, sizeof handle);
            memset(word + sizeof handle, 0, 4);
        };
        descriptor(mem + desc + 16, A(output));
        descriptor(mem + second + 32, A(output + stride));
        descriptor(mem + second + 48, A(output + 2 * stride));
        cg::Bindless bt;
        uint64_t fence = 0;
        enum Case { Clean, Pending, Truncated, Inline };
        for (Case scenario : {Clean, Pending, Truncated, Inline}) {
            CgRange slow{};
            uint64_t slow_lookups = 0;
            for (bool fast : {false, true}) {
                v->fast_descriptor_inputs = fast;
                memset(mem + output, 0, 2 * stride + 16);
                r.start();
                auto *pr = r.put<CgRecProgram>(CG_REC_PROGRAM);
                pr->program = prog, pr->stages = CG_PROGRAM_COMPUTE;
                auto *ub = r.put<CgRecBuf>(CG_REC_UBO);
                ub->stage = CG_STAGE_CS, ub->index = 0, ub->r = {A(desc), 64};
                ub = r.put<CgRecBuf>(CG_REC_UBO);
                ub->stage = CG_STAGE_CS, ub->index = 1, ub->r = {A(second), scenario == Truncated ? 56u : 64u};
                if (scenario == Inline) {
                    auto *inline_bank = r.put<CgRecConst>(CG_REC_CONST, 64);
                    inline_bank->stage = CG_STAGE_CS, inline_bank->bank = 4, inline_bank->size = 64;
                    auto *bytes = reinterpret_cast<uint8_t *>(inline_bank + 1);
                    memcpy(bytes, mem + second, 64);
                }
                update(page + 64, 4, 0xa5);
                // Force a wait only when the pending write touches a descriptor.
                if (scenario == Pending) {
                    auto *u = r.put<CgRecUpdate>(CG_REC_UPDATE, 8);
                    u->dst = A(second + 32 + 8), u->size = 4;
                    memset(u + 1, 0, 4);
                }
                auto *d = r.put<CgRecDispatch>(CG_REC_DISPATCH);
                d->x = d->y = d->z = 1;
                const auto calls = v->import_cpu_stats[cg::IMPORT_WAIT_ENCODE].calls;
                const auto lookups = [&] { return v->import_ledger_stats.ready + v->import_ledger_stats.pending; };
                const uint64_t lookups_before = lookups();
                cg::Batch stats{};
                execute_records(be, bt, ++fence, programs, &stats, true);
                const uint64_t descriptor_lookups = lookups() - lookups_before;
                if (!fast) slow_lookups = descriptor_lookups;
                if (fast && scenario == Clean) T_EQ_U64(descriptor_lookups + 3, slow_lookups);
                const CgRange watch = v->import_inputs_watch;
                const uint64_t end = scenario == Inline ? A(desc + 28) : A(second + (scenario == Truncated ? 44 : 60));
                T_EQ_U64(watch.addr, A(desc + 16));
                T_EQ_U64(watch.size, end - A(desc + 16));
                if (fast) {
                    T_EQ_U64(watch.addr, slow.addr);
                    T_EQ_U64(watch.size, slow.size);
                } else slow = watch;
                if (scenario == Pending) T_CHECK(v->import_cpu_stats[cg::IMPORT_WAIT_ENCODE].calls > calls);
                T_CHECK(cg::vk_mem_import_cpu(v, v->seq_submitted, cg::IMPORT_WAIT_CPU_READ));
                T_EQ_U64(stats.dispatches_skipped, 0);
                for (uint64_t off : {uint64_t{0}, stride, 2 * stride}) {
                    uint32_t value;
                    memcpy(&value, mem + output + off, sizeof value);
                    T_EQ_U64(value, off == 2 * stride && scenario == Truncated ? 0 : 17);
                }
            }
        }
    }
    cg::programs_free(programs);
    be->destroy(v);
}

void import_handle_readback_test(bool eager) {
    CgCoreConfig cfg{};
    cfg.device = CG_DEVICE_VULKAN, cfg.mem_mode = CG_MEM_IMPORT, cfg.mem_no_placed = 1;
    const CgCoreHost host{nullptr, nullptr, quiet};
    const char *why = nullptr;
    cg::Backend *be = cg::vk_backend_new(&cfg, &host, &why);
    T_CHECK(be);
    if (!be) return;
    auto *v = static_cast<cg::Vk *>(be->self);
    be->pool_add(v, A(0), MEM_BYTES, CG_POOL_CPU_VISIBLE, nullptr);
    if (v->pools.empty() || v->pools[0].kind != cg::POOL_IMPORTED) {
        puts("t_core_vk: IMPORT handle readback skipped (no host import)");
        be->destroy(v);
        return;
    }
    v->strict_import = v->coarse_ledger = v->import_stats = true;
    v->eager_ready_images = eager;
    cg::ProgramsConfig pc{};
    pc.sync = 1, pc.build = be->program_build, pc.release = be->program_release, pc.be_self = v;
    auto *programs = cg::programs_new(pc);
    be->set_programs(v, programs);
    Sph vh(CG_SHADER_VERTEX), ph(CG_SHADER_FRAGMENT);
    vh.vtg_in(0), vh.vtg_pos_out();
    ph.b[0x48] |= 0xf;
    Stage vs = make_stage(CG_SHADER_VERTEX, vh.b, {ald(0, 0x80, 4), ast(0x70, 0, 4)});
    auto program = [&](uint32_t word) {
        Stage fs = make_stage(CG_SHADER_FRAGMENT, ph.b, {tld_c3(0, word)});
        const CgStageCode codes[] = {code_of(CG_STAGE_VS, vs), code_of(CG_STAGE_FS, fs)};
        const uint32_t id = cg::programs_add(programs, codes, 2);
        T_CHECK(cg::programs_ready(programs, cg::programs_get(programs, id), 1));
        return id;
    };
    const uint32_t prog = program(0);
    const CgView view = whole();
    CgImage before = image(), after = image(), first = image(), second = image();
    after.addr += 65536, first.addr += 2 * 65536, second.addr += 3 * 65536;
    cg::Bindless bt;
    constexpr uint32_t slot = 21;
    bt.set_texture(slot, &first, &view);
    bt.set_texture(slot + 1, &second, &view);
    memset(reinterpret_cast<void *>(first.addr), 0x41, first.size);
    memset(reinterpret_cast<void *>(second.addr), 0x82, second.size);
    const float verts[3][4] = {{-1, -1, 0, 1}, {3, -1, 0, 1}, {-1, 3, 0, 1}};
    memcpy(mem, verts, sizeof verts);
    memcpy(mem + 256, &slot, sizeof slot);
    r.start();
    auto *vp = r.put<CgRecViewports>(CG_REC_VIEWPORTS);
    vp->first = 0, vp->n = 1, vp->v[0][2] = vp->v[0][3] = 64;
    auto *va = r.put<CgRecVattr>(CG_REC_VATTR);
    va->first = 0, va->n = 1, va->a[0] = CgVattr{0x2e, 0, 0};
    auto *vsb = r.put<CgRecVstream>(CG_REC_VSTREAM);
    vsb->first = 0, vsb->n = 1, vsb->stride[0] = 16;
    auto *vb = r.put<CgRecVbuf>(CG_REC_VBUF);
    vb->first = 0, vb->n = 1, vb->r[0] = {A(0), sizeof verts};
    auto *pr = r.put<CgRecProgram>(CG_REC_PROGRAM);
    pr->program = prog, pr->stages = 1 | 2;
    auto *ub = r.put<CgRecBuf>(CG_REC_UBO);
    ub->stage = CG_STAGE_FS, ub->index = 0, ub->r = {A(256), 256};
    auto targets = [&](const CgImage &d) {
        auto *t = r.put<CgRecTargets>(CG_REC_TARGETS);
        t->ncolor = 1, t->has_color[0] = 1, t->color[0] = d, t->color_view[0] = view;
    };
    targets(before);
    draw();
    draw();
    targets(after);
    draw();

    // Publish a copied readback after two draws that share their preflight. This
    // destination is imported and has no entry in the direct writer ledger.
    static cg::Vk *device;
    static PFN_vkCmdDraw real_draw;
    static uint32_t draws;
    device = v, draws = 0;
    real_draw = cg::vkCmdDraw;
    cg::vkCmdDraw = +[](VkCommandBuffer cb, uint32_t vertices, uint32_t instances,
                        uint32_t first, uint32_t first_instance) {
        real_draw(cb, vertices, instances, first, first_instance);
        if (++draws == 2) {
            cg::vk_mem_readback_fill(device, A(256), 4, slot + 1, device->batch->fence);
        }
    };
    cg::Batch stats{};
    const uint64_t skipped = execute_records(be, bt, 1, programs, &stats, true);
    cg::vkCmdDraw = real_draw;
    T_EQ_U64(draws, 3);
    T_EQ_U64(skipped, 0);
    T_EQ_U64(stats.import_frame[cg::IF_VIEW_CHECKS], eager ? 1 : 3);
    T_EQ_U64(stats.import_frame[cg::IF_VIEW_UNKNOWN], 1);
    T_EQ_U64(stats.import_frame[cg::IF_VIEW_DIRTY], eager ? 0 : 1);
    T_EQ_U64(stats.import_frame[cg::IF_IMAGE_CUTS], 1);
    const CgRegion pixel{32, 32, 0, 1, 1, 1};
    uint8_t rgba[4]{};
    T_CHECK(cg::vk_img_read(v, &before, &view, &pixel, rgba, 4, 4));
    T_EQ_U64(rgba[0], 0x41);
    T_CHECK(cg::vk_img_read(v, &after, &view, &pixel, rgba, 4, 4));
    T_EQ_U64(rgba[0], 0x82);
    cg::programs_stop(programs);
    cg::programs_free(programs);
    be->destroy(v);
}

// A second GPU write to an already-dirty pool in the same command part does not advance import_write_epoch,
// but can widen the written span over a texture-handle UBO and must invalidate the clean-view cache.
void import_clean_views_same_part_write_test() {
    CgCoreConfig cfg{};
    cfg.device = CG_DEVICE_VULKAN, cfg.mem_mode = CG_MEM_IMPORT, cfg.mem_no_placed = 1;
    const CgCoreHost host{nullptr, nullptr, quiet};
    const char *why = nullptr;
    cg::Backend *be = cg::vk_backend_new(&cfg, &host, &why);
    T_CHECK(be);
    if (!be) return;
    auto *v = static_cast<cg::Vk *>(be->self);
    be->pool_add(v, A(0), MEM_BYTES, CG_POOL_CPU_VISIBLE, nullptr);
    if (v->pools.empty() || v->pools[0].kind != cg::POOL_IMPORTED) {
        be->destroy(v);
        return;
    }
    v->strict_import = v->import_stats = true;
    v->coarse_ledger = false;
    v->eager_ready_images = false;  // Keep a deferred view for preflight.
    cg::ProgramsConfig pc{};
    pc.sync = 1, pc.build = be->program_build, pc.release = be->program_release, pc.be_self = v;
    auto *programs = cg::programs_new(pc);
    be->set_programs(v, programs);
    Sph vh(CG_SHADER_VERTEX), ph(CG_SHADER_FRAGMENT);
    vh.vtg_in(0), vh.vtg_pos_out();
    ph.b[0x48] |= 0xf;
    Stage vs = make_stage(CG_SHADER_VERTEX, vh.b, {ald(0, 0x80, 4), ast(0x70, 0, 4)});
    Stage fs = make_stage(CG_SHADER_FRAGMENT, ph.b, {tld_c3(0, 0)});
    const CgStageCode codes[] = {code_of(CG_STAGE_VS, vs), code_of(CG_STAGE_FS, fs)};
    const uint32_t prog = cg::programs_add(programs, codes, 2);
    T_CHECK(cg::programs_ready(programs, cg::programs_get(programs, prog), 1));
    const CgView view = whole();
    CgImage before = image(), after = image(), first = image(), second = image();
    after.addr += 65536, first.addr += 2 * 65536, second.addr += 3 * 65536;
    cg::Bindless bt;
    constexpr uint32_t slot = 21;
    bt.set_texture(slot, &first, &view);
    bt.set_texture(slot + 1, &second, &view);
    memset(reinterpret_cast<void *>(first.addr), 0x41, first.size);
    memset(reinterpret_cast<void *>(second.addr), 0x82, second.size);
    const float verts[3][4] = {{-1, -1, 0, 1}, {3, -1, 0, 1}, {-1, 3, 0, 1}};
    memcpy(mem, verts, sizeof verts);
    memcpy(mem + 256, &slot, sizeof slot);

    auto setup = [&] {
        r.start();
        auto *vp = r.put<CgRecViewports>(CG_REC_VIEWPORTS);
        vp->first = 0, vp->n = 1, vp->v[0][2] = vp->v[0][3] = 64;
        auto *va = r.put<CgRecVattr>(CG_REC_VATTR);
        va->first = 0, va->n = 1, va->a[0] = CgVattr{0x2e, 0, 0};
        auto *vsb = r.put<CgRecVstream>(CG_REC_VSTREAM);
        vsb->first = 0, vsb->n = 1, vsb->stride[0] = 16;
        auto *vb = r.put<CgRecVbuf>(CG_REC_VBUF);
        vb->first = 0, vb->n = 1, vb->r[0] = {A(0), sizeof verts};
        auto *pr = r.put<CgRecProgram>(CG_REC_PROGRAM);
        pr->program = prog, pr->stages = 1 | 2;
        auto *ub = r.put<CgRecBuf>(CG_REC_UBO);
        ub->stage = CG_STAGE_FS, ub->index = 0, ub->r = {A(256), 256};
    };
    auto targets = [&](const CgImage &d) {
        auto *t = r.put<CgRecTargets>(CG_REC_TARGETS);
        t->ncolor = 1, t->has_color[0] = 1, t->color[0] = d, t->color_view[0] = view;
    };
    // Seed first as clean while leaving second dirty so import_images_pending stays active.
    setup();
    targets(before);
    draw();
    cg::Batch seed_stats{};
    T_EQ_U64(execute_records(be, bt, 1, programs, &seed_stats, true), 0);

    // Mark second dirty, record an unrelated write on the same pool on draw 1, then widen that pool's written span
    // over A(256) on draw 2 in the same command part without bumping import_write_epoch. Draw 3 must not reuse
    // clean_views and must observe slot+1 (0x82).
    memset(reinterpret_cast<void *>(second.addr), 0x82, second.size);
    cg::vk_img_mark_storage(v, second.addr, second.size, cg::TEX_CPU_MARK);
    setup();
    targets(before);
    draw();
    draw();
    targets(after);
    draw();
    static cg::Vk *device;
    static PFN_vkCmdDraw real_draw;
    static PFN_vkCmdEndRendering real_end;
    static uint32_t draws;
    static bool filled;
    static uint64_t epoch_before, gen_before;
    device = v, draws = 0, filled = false, epoch_before = 0, gen_before = 0;
    real_draw = cg::vkCmdDraw;
    real_end = cg::vkCmdEndRendering;
    cg::vkCmdDraw = +[](VkCommandBuffer cb, uint32_t vertices, uint32_t instances,
                        uint32_t first_v, uint32_t first_instance) {
        real_draw(cb, vertices, instances, first_v, first_instance);
        if (++draws == 1) {
            cg::vk_mem_import_written(device, &device->pools[0], A(4 * 65536), 16, true);
            epoch_before = device->import_write_epoch;
            gen_before = device->import_write_gen;
        }
    };
    cg::vkCmdEndRendering = +[](VkCommandBuffer cb) {
        real_end(cb);
        if (!filled && draws == 2) {
            filled = true;
            VkMemoryBarrier2 war = {VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, nullptr, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                                    0, VK_PIPELINE_STAGE_2_TRANSFER_BIT, 0};
            VkDependencyInfo war_di = {VK_STRUCTURE_TYPE_DEPENDENCY_INFO, nullptr, 0, 1, &war};
            cg::vkCmdPipelineBarrier2(cb, &war_di);
            cg::vkCmdFillBuffer(cb, device->pools[0].buf, 256, 4, slot + 1);
            VkMemoryBarrier2 mb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, nullptr, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                                   VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                   VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT};
            VkDependencyInfo di = {VK_STRUCTURE_TYPE_DEPENDENCY_INFO, nullptr, 0, 1, &mb};
            cg::vkCmdPipelineBarrier2(cb, &di);
            cg::vk_mem_import_written(device, &device->pools[0], A(256), 4, true);
            T_EQ_U64(device->import_write_epoch, epoch_before);
            T_CHECK(device->import_write_gen > gen_before);
        }
    };
    cg::Batch stats{};
    const uint64_t skipped = execute_records(be, bt, 2, programs, &stats, true);
    cg::vkCmdDraw = real_draw;
    cg::vkCmdEndRendering = real_end;
    T_CHECK(filled);
    T_EQ_U64(draws, 3);
    T_EQ_U64(skipped, 0);
    T_EQ_U64(stats.import_frame[cg::IF_VIEW_UNKNOWN], 1);
    const CgRegion pixel{32, 32, 0, 1, 1, 1};
    uint8_t rgba[4]{};
    T_CHECK(cg::vk_img_read(v, &before, &view, &pixel, rgba, 4, 4));
    T_EQ_U64(rgba[0], 0x41);
    T_CHECK(cg::vk_img_read(v, &after, &view, &pixel, rgba, 4, 4));
    T_EQ_U64(rgba[0], 0x82);

    // 2. Ownership writeback into guest backing (e.g., from LOAD attachment preparation of an unpooled alias
    // whose owner's writer was already submitted) must invalidate clean_views via import_write_gen even with
    // no recording flush, no pool_dirty_gen change, and no import_write_epoch change.
    const uint64_t ubo_page = A(IMG_OFF + 6 * 65536);
    CgImage h_owner = image(), h_att = image();
    h_owner.addr = h_att.addr = ubo_page;
    h_owner.width = h_owner.height = h_att.width = h_att.height = 16;
    h_owner.stride = h_att.stride = 64;
    h_owner.size = h_owner.layer_size = h_att.size = h_att.layer_size = 1024;
    h_att.format = 0x99;   // unpooled alias sharing ubo_page
    memset(reinterpret_cast<void *>(uintptr_t(ubo_page)), 0, h_owner.size);
    const uint32_t next_slot = slot + 1;
    memcpy(reinterpret_cast<void *>(uintptr_t(ubo_page)), &next_slot, sizeof next_slot);
    cg::Img *im_h_owner = cg::vk_img_get(v, &h_owner, 0);
    cg::Img *im_h_att = cg::vk_img_get(v, &h_att, 0);
    T_CHECK(im_h_owner && im_h_att);
    if (im_h_owner && im_h_att) {
        // Upload h_owner (containing next_slot in pixel 0) and h_att in a completed prior batch.
        cg::vk_cmd_begin(v);
        T_CHECK(cg::vk_img_prepare(v, v->cur_cb, im_h_owner));
        T_CHECK(cg::vk_img_prepare(v, v->cur_cb, im_h_att));
        T_EQ_U64(cg::vk_cmd_submit(v, 3, true), VK_SUCCESS);
        T_CHECK(cg::vk_mem_import_cpu(v, v->seq_submitted, cg::IMPORT_WAIT_CPU_READ));
        im_h_owner->wb_fence = 3;

        // Place clean `slot` in guest ubo_page and dirty `second` (slot+1) with 0x93.
        // Disable eager sweep and use a no-op host.written so `first` stays clean (priming clean_views
        // on Pass 1 without cutting) while `second` stays dirty across Pass 2 with pool_dirty_gen unchanged.
        v->eager_ready_images = false;
        v->host.written = [](void *, uint64_t, uint64_t, uint64_t *, uint64_t) -> uint64_t { return 0; };
        memcpy(reinterpret_cast<void *>(uintptr_t(ubo_page)), &slot, sizeof slot);
        memset(reinterpret_cast<void *>(second.addr), 0x93, second.size);
        cg::vk_img_mark_storage(v, second.addr, second.size, cg::TEX_CPU_MARK);

        r.start();
        auto *vp2 = r.put<CgRecViewports>(CG_REC_VIEWPORTS);
        vp2->first = 0, vp2->n = 1, vp2->v[0][2] = vp2->v[0][3] = 64;
        auto *va2 = r.put<CgRecVattr>(CG_REC_VATTR);
        va2->first = 0, va2->n = 1, va2->a[0] = CgVattr{0x2e, 0, 0};
        auto *vsb2 = r.put<CgRecVstream>(CG_REC_VSTREAM);
        vsb2->first = 0, vsb2->n = 1, vsb2->stride[0] = 16;
        auto *vb2 = r.put<CgRecVbuf>(CG_REC_VBUF);
        vb2->first = 0, vb2->n = 1, vb2->r[0] = {A(0), sizeof verts};
        auto *pr2 = r.put<CgRecProgram>(CG_REC_PROGRAM);
        pr2->program = prog, pr2->stages = 1 | 2;
        auto *ub2 = r.put<CgRecBuf>(CG_REC_UBO);
        ub2->stage = CG_STAGE_FS, ub2->index = 0, ub2->r = {ubo_page, 256};
        targets(before);
        draw();   // primes clean_views with clean `slot` (0x41) while `second` (slot+1) is dirty
        targets(h_att);   // Pass 2: LOAD unpooled h_att -> prepares h_att -> writes next_slot to ubo_page!
        auto *sc2 = r.put<CgRecScissors>(CG_REC_SCISSORS);
        sc2->first = 0, sc2->n = 1, sc2->r[0][0] = 8, sc2->r[0][1] = 8, sc2->r[0][2] = 4, sc2->r[0][3] = 4;
        auto *cl2 = r.put<CgRecClearColor>(CG_REC_CLEAR_COLOR);
        cl2->slot = 0, cl2->mask = 0xf;
        targets(after);   // Pass 3: same program & UBO, must NOT reuse clean_views -> samples updated second (0x93)!
        auto *sc3 = r.put<CgRecScissors>(CG_REC_SCISSORS);
        sc3->first = 0, sc3->n = 1, sc3->r[0][0] = 0, sc3->r[0][1] = 0, sc3->r[0][2] = 64, sc3->r[0][3] = 64;
        draw();

        static cg::Img *hook_owner;
        static uint64_t flush_before, dirty_before, epoch_b, wgen_b, flush_at_p2, dirty_at_p2;
        static uint32_t p2_w;
        static bool armed_wb, check_p2;
        static PFN_vkCmdBeginRendering real_begin;
        hook_owner = im_h_owner;
        armed_wb = true, check_p2 = false, p2_w = 0;
        real_end = cg::vkCmdEndRendering;
        real_begin = cg::vkCmdBeginRendering;
        cg::vkCmdEndRendering = +[](VkCommandBuffer cb) {
            real_end(cb);
            if (armed_wb) {
                armed_wb = false;
                check_p2 = true;
                flush_before = device->flush_gen;
                dirty_before = device->pool_dirty_gen;
                epoch_b = device->import_write_epoch;
                wgen_b = device->import_write_gen;
                cg::vk_img_gpu_wrote(device, hook_owner, 0);
                // Keep the owner's writer in the already-submitted batch (fence 3) so write_owned_storage
                // completes without cutting/flushing the current recording batch.
                hook_owner->wb_fence = 3;
                if (hook_owner->owned && !hook_owner->owned->empty()) hook_owner->owned->back().fence = 3;
            }
        };
        cg::vkCmdBeginRendering = +[](VkCommandBuffer cb, const VkRenderingInfo *info) {
            if (check_p2) {
                check_p2 = false;
                flush_at_p2 = device->flush_gen;
                dirty_at_p2 = device->pool_dirty_gen;
                p2_w = info->renderArea.extent.width;
            }
            real_begin(cb, info);
        };
        cg::Batch wb_stats{};
        const uint64_t wb_skipped = execute_records(be, bt, 4, programs, &wb_stats, true);
        cg::vkCmdEndRendering = real_end;
        cg::vkCmdBeginRendering = real_begin;
        T_CHECK(!armed_wb && !check_p2);
        T_EQ_U64(wb_skipped, 0);
        T_EQ_U64(p2_w, 16);
        T_EQ_U64(wb_stats.import_frame[cg::IF_VIEW_CHECKS], 2);
        T_EQ_U64(wb_stats.import_frame[cg::IF_VIEW_UNKNOWN], 0);
        T_EQ_U64(wb_stats.import_frame[cg::IF_VIEW_DIRTY], 1);
        T_EQ_U64(flush_at_p2, flush_before);
        T_EQ_U64(dirty_at_p2, dirty_before);
        T_EQ_U64(v->import_write_epoch, epoch_b);
        T_CHECK(v->import_write_gen > wgen_b);
        T_CHECK(cg::vk_img_read(v, &after, &view, &pixel, rgba, 4, 4));
        T_EQ_U64(rgba[0], 0x93);
    }
    cg::programs_stop(programs);
    cg::programs_free(programs);
    be->destroy(v);
}

void pool_restore_after_clear_test() {
    CgCoreHost host{nullptr, nullptr, quiet};
    CgCoreConfig cfg{};
    cfg.device = CG_DEVICE_VULKAN, cfg.mem_mode = CG_MEM_MIRROR, cfg.sync_pipelines = 1;
    const char *why = "";
    cg::Backend *be = cg::vk_backend_new(&cfg, &host, &why);
    T_CHECK(be);
    if (!be) return;
    auto *v = static_cast<cg::Vk *>(be->self);
    cg::ProgramsConfig pc{};
    pc.sync = 1, pc.build = be->program_build, pc.release = be->program_release, pc.be_self = v;
    auto *programs = cg::programs_new(pc);
    be->set_programs(v, programs);
    Sph vh(CG_SHADER_VERTEX);
    vh.vtg_in(0), vh.vtg_pos_out();
    Stage vs = make_stage(CG_SHADER_VERTEX, vh.b, {ald(0, 0x80, 4), ast(0x70, 0, 4)});
    Sph ph(CG_SHADER_FRAGMENT);
    ph.b[0x48] |= 0xf;
    Stage fs = make_stage(CG_SHADER_FRAGMENT, ph.b, {tld_c3(0)});
    CgStageCode sc[2] = {{CG_STAGE_VS, vs.ctl.data(), vs.code.data(), (uint32_t)vs.code.size(), (uint32_t)vs.ctl.size()},
                         {CG_STAGE_FS, fs.ctl.data(), fs.code.data(), (uint32_t)fs.code.size(), (uint32_t)fs.ctl.size()}};
    const uint32_t prog = cg::programs_add(programs, sc, 2);
    T_CHECK(cg::programs_ready(programs, cg::programs_get(programs, prog), 1));

    CgImage tx = image(), before = image(), after = image();
    tx.addr = A(2 << 20), after.addr += 65536;
    tx.levels = 2, tx.linear = 0, tx.size = tx.layer_size = 20 << 10;
    const CgView view = whole();
    CgView top_level = view;
    top_level.levels = 1;
    cg::Bindless bindless;
    constexpr uint32_t id = 21;
    bindless.set_texture(id, &tx, &top_level);
    memset(mem + (2 << 20), 0x83, tx.size);
    be->pool_add(v, tx.addr, tx.size, CG_POOL_CPU_VISIBLE | CG_POOL_TEXTURE_ONLY, nullptr);
    be->pool_add(v, A(0), 4096, 0, nullptr);

    // Allow small buffer updates while refusing both texture mips.
    const uint64_t staging_size = v->staging_size;
    v->staging_size = 1024;
    r.start();
    const float verts[3][4] = {{-1, -1, 0, 1}, {3, -1, 0, 1}, {-1, 3, 0, 1}};
    auto *u = r.put<CgRecUpdate>(CG_REC_UPDATE, sizeof verts);
    u->dst = A(0), u->size = sizeof verts;
    memcpy(u + 1, verts, sizeof verts);
    u = r.put<CgRecUpdate>(CG_REC_UPDATE, 8);
    u->dst = A(256), u->size = sizeof id;
    memcpy(u + 1, &id, sizeof id);
    auto *vp = r.put<CgRecViewports>(CG_REC_VIEWPORTS);
    vp->first = 0, vp->n = 1, vp->v[0][2] = vp->v[0][3] = 64;
    auto *va = r.put<CgRecVattr>(CG_REC_VATTR);
    va->first = 0, va->n = 1, va->a[0] = CgVattr{0x2e, 0, 0};
    auto *vst = r.put<CgRecVstream>(CG_REC_VSTREAM);
    vst->first = 0, vst->n = 1, vst->stride[0] = 16;
    auto *vb = r.put<CgRecVbuf>(CG_REC_VBUF);
    vb->first = 0, vb->n = 1, vb->r[0] = {A(0), sizeof verts};
    auto *pr = r.put<CgRecProgram>(CG_REC_PROGRAM);
    pr->program = prog, pr->stages = 1 | 2;
    auto *ub = r.put<CgRecBuf>(CG_REC_UBO);
    ub->stage = CG_STAGE_FS, ub->index = 0, ub->r = {A(256), 256};
    auto draw_to = [&](const CgImage &d) {
        auto *t = r.put<CgRecTargets>(CG_REC_TARGETS);
        t->ncolor = t->has_color[0] = 1, t->color[0] = d, t->color_view[0] = view;
        draw();
    };
    draw_to(before);
    auto *clear = r.put<CgRecClearImage>(CG_REC_CLEAR_IMAGE);
    clear->img = tx, clear->view = view, clear->c.f[1] = clear->c.f[3] = 1;
    clear->r = {0, 0, 0, (int)tx.width, (int)tx.height, 1}, clear->mask = 0xf;
    draw_to(after);
    T_EQ_U64(execute_records(be, bindless, 1, programs), 0);
    v->staging_size = staging_size;
    T_EQ_U64(v->pool_unready.count(id), 0);
    auto *texture = cg::vk_img_get(v, &tx, 0);
    T_CHECK(texture && cg::vk_img_upload_pending(texture, 1));
    const CgRegion region{32, 32, 0, 1, 1, 1};
    uint8_t first[4]{}, second[4]{};
    T_CHECK(cg::vk_img_read(v, &before, &view, &region, first, 4, 4));
    T_CHECK(cg::vk_img_read(v, &after, &view, &region, second, 4, 4));
    T_CHECK(first[1] == 0);
    T_CHECK(second[0] == 0 && second[1] == 255 && second[2] == 0 && second[3] == 255);
    cg::programs_stop(programs);
    cg::programs_free(programs);
    be->destroy(v);
}

// Rule 9 on the GPU: target A cleared red in a pass of its own, then a draw into B, then A's left half drawn green:
// A's clear becomes the last pass's load action (two passes; three with the rule off), and A reads back the same:
// green on the left, red on the right
void fold_case(int no_fold, uint8_t *px, uint64_t *passes, uint64_t *folded) {
    memset(mem, 0, MEM_BYTES);
    const uint64_t B = IMG_OFF + (64 << 10), VB = 3 << 20;
    dirty = 1;
    CgCoreConfig cfg;
    memset(&cfg, 0, sizeof cfg);
    cfg.device = CG_DEVICE_VULKAN, cfg.sync_pipelines = 1, cfg.no_clear_fold = no_fold;
    CgCoreHost hst = {nullptr, written, quiet};
    const char *why = "";
    CgCore *c = cg_core_create(&cfg, &hst, &why);
    if (!c) return;
    cg_core_pool_add(c, A(0), MEM_BYTES, 1);
    CgImage ia = image(), ib = image();
    ib.addr = A(B);
    CgView vw = whole();
    Sph vh(CG_SHADER_VERTEX);
    vh.vtg_in(0), vh.vtg_pos_out();
    Stage vs = make_stage(CG_SHADER_VERTEX, vh.b, {ald(0, 0x80, 4), ast(0x70, 0, 4)});
    Sph ph(CG_SHADER_FRAGMENT);
    ph.b[0x48] |= 0xf;
    Stage fs = make_stage(CG_SHADER_FRAGMENT, ph.b, {mov_imm(0, 0), mov_imm(1, 1), mov_imm(2, 0), mov_imm(3, 1)});
    CgStageCode sc[2] = {{CG_STAGE_VS, vs.ctl.data(), vs.code.data(), (uint32_t)vs.code.size(), (uint32_t)vs.ctl.size()},
                         {CG_STAGE_FS, fs.ctl.data(), fs.code.data(), (uint32_t)fs.code.size(), (uint32_t)fs.ctl.size()}};
    const uint32_t prog = cg_core_program(c, sc, 2);
    const float vtx[3][4] = {{-1, -1, 0, 1}, {3, -1, 0, 1}, {-1, 3, 0, 1}};
    memcpy(mem + VB, vtx, sizeof vtx);
    dirty = 1;
    auto bind = [&](const CgImage &i) {
        CgRecTargets *t = r.put<CgRecTargets>(CG_REC_TARGETS);
        t->ncolor = 1, t->has_color[0] = 1, t->color[0] = i, t->color_view[0] = vw;
    };
    auto scissor = [&](int w) {
        CgRecScissors *k = r.put<CgRecScissors>(CG_REC_SCISSORS);
        k->first = 0, k->n = 1, k->r[0][0] = 0, k->r[0][1] = 0, k->r[0][2] = w, k->r[0][3] = 64;
    };
    for (int frame = 0; frame < 2; frame++) {   // (the second with the program ready)
        r.start();
        CgRecViewports *vp = r.put<CgRecViewports>(CG_REC_VIEWPORTS);
        vp->first = 0, vp->n = 1, vp->v[0][0] = 0, vp->v[0][1] = 0, vp->v[0][2] = 64, vp->v[0][3] = 64;
        CgRecVattr *va = r.put<CgRecVattr>(CG_REC_VATTR);
        va->first = 0, va->n = 1, va->a[0] = CgVattr{0x2e, 0, 0};
        CgRecVstream *vst = r.put<CgRecVstream>(CG_REC_VSTREAM);
        vst->first = 0, vst->n = 1, vst->stride[0] = 16;
        CgRecVbuf *vb = r.put<CgRecVbuf>(CG_REC_VBUF);
        vb->first = 0, vb->n = 1, vb->r[0] = CgRange{A(VB), sizeof vtx};
        CgRecProgram *pr = r.put<CgRecProgram>(CG_REC_PROGRAM);
        pr->program = prog, pr->stages = 1 | 2;
        scissor(64);
        bind(ia);
        CgRecClearColor *k = r.put<CgRecClearColor>(CG_REC_CLEAR_COLOR);
        k->slot = 0, k->mask = 0xf, k->c.f[0] = 1.0f, k->c.f[3] = 1.0f;   // red
        bind(ib), draw();
        bind(ia), scissor(32), draw();
        submit(c);
    }
    CgCoreFrameStats last;
    cg_core_stats(c, &last, nullptr);
    *passes = last.passes, *folded = last.clears_folded;
    CgRegion rg = {0, 0, 0, 64, 64, 1};
    T_CHECK(cg_core_read_image(c, &ia, &vw, &rg, px, 256, 64 * 256));
    cg_core_destroy(c);
}
void fold_test() {
    static uint8_t on[64 * 64 * 4], off[64 * 64 * 4];
    uint64_t p_on = 0, p_off = 0, f_on = 0, f_off = 0;
    fold_case(0, on, &p_on, &f_on);
    fold_case(1, off, &p_off, &f_off);
    printf("t_core_vk: clear fold: %llu passes (%llu with the rule off), %llu folded; left %u %u %u %u, right %u %u %u %u\n",
           (unsigned long long)p_on, (unsigned long long)p_off, (unsigned long long)f_on, on[0], on[1], on[2], on[3],
           on[4 * 63], on[4 * 63 + 1], on[4 * 63 + 2], on[4 * 63 + 3]);
    T_EQ_U64(p_on, 2);
    T_EQ_U64(p_off, 3);
    T_EQ_U64(f_on, 1);
    T_EQ_U64(f_off, 0);
    int ok = 1;
    for (int y = 0; y < 64; y++)
        for (int x = 0; x < 64; x++) {
            const uint8_t *q = on + 4 * (64 * y + x);
            ok &= x < 32 ? q[0] == 0 && q[1] == 255 && q[2] == 0 && q[3] == 255 : q[0] == 255 && q[1] == 0 && q[2] == 0 && q[3] == 255;
        }
    T_CHECK(ok);
    T_CHECK(!memcmp(on, off, sizeof on));
}

// The samples-passed counter (CG_REC_COUNTER, vk_query.cpp): a full-target triangle passes 64 x 64 samples. Reports
// in command order over batches: counts since the last reset, the carry over batches, and the first report past draws
// that were not counted (a batch's trailing draws, while the game has always reset first) unknown, the later ones not.
void occlusion_test() {
    memset(mem, 0, MEM_BYTES);
    dirty = 1;
    CgCoreConfig cfg;
    memset(&cfg, 0, sizeof cfg);
    cfg.device = CG_DEVICE_VULKAN, cfg.sync_pipelines = 1;
    CgCoreHost hst = {nullptr, written, quiet};
    const char *why = "";
    CgCore *c = cg_core_create(&cfg, &hst, &why);
    if (!c) return;
    cg_core_pool_add(c, A(0), MEM_BYTES, 1);
    Sph vh(CG_SHADER_VERTEX);
    vh.vtg_in(0), vh.vtg_pos_out();
    Stage vs = make_stage(CG_SHADER_VERTEX, vh.b, {ald(0, 0x80, 4), ast(0x70, 0, 4)});
    Sph ph(CG_SHADER_FRAGMENT);
    ph.b[0x48] |= 0xf;
    Stage fs = make_stage(CG_SHADER_FRAGMENT, ph.b, {mov_imm(0, 1.0f), mov_imm(1, 0.0f), mov_imm(2, 0.0f), mov_imm(3, 1.0f)});
    CgStageCode sc[2] = {{CG_STAGE_VS, vs.ctl.data(), vs.code.data(), (uint32_t)vs.code.size(), (uint32_t)vs.ctl.size()},
                         {CG_STAGE_FS, fs.ctl.data(), fs.code.data(), (uint32_t)fs.code.size(), (uint32_t)fs.ctl.size()}};
    uint32_t prog = cg_core_program(c, sc, 2);
    const uint64_t VB = 3 << 20;
    const float vtx[3][4] = {{-1, -1, 0, 1}, {3, -1, 0, 1}, {-1, 3, 0, 1}};
    memcpy(mem + VB, vtx, sizeof vtx);
    dirty = 1;
    auto counter = [](int op) { r.put<CgRecCounter>(CG_REC_COUNTER)->op = op; };
    auto batch = [&](int first, const char *ops) {   // 'd' a draw, 'r' a reset, 'p' a report; the batch's reports
        r.start();
        targets();
        if (first) {
            CgRecViewports *vp = r.put<CgRecViewports>(CG_REC_VIEWPORTS);
            vp->first = 0, vp->n = 1, vp->v[0][0] = 0, vp->v[0][1] = 0, vp->v[0][2] = 64, vp->v[0][3] = 64;
            CgRecVattr *va = r.put<CgRecVattr>(CG_REC_VATTR);
            va->first = 0, va->n = 1, va->a[0] = CgVattr{0x2e, 0, 0};
            CgRecVstream *vst = r.put<CgRecVstream>(CG_REC_VSTREAM);
            vst->first = 0, vst->n = 1, vst->stride[0] = 16;
            CgRecVbuf *vb = r.put<CgRecVbuf>(CG_REC_VBUF);
            vb->first = 0, vb->n = 1, vb->r[0] = CgRange{A(VB), sizeof vtx};
            CgRecProgram *pr = r.put<CgRecProgram>(CG_REC_PROGRAM);
            pr->program = prog, pr->stages = 1 | 2;
        }
        for (const char *o = ops; *o; o++)
            if (*o == 'd') draw();
            else if (*o == 't') counter(CG_COUNTER_TIMESTAMP);
            else if (*o == 'T') counter(CG_COUNTER_TIMESTAMP_TOP);
            else counter(*o == 'r' ? CG_COUNTER_RESET : CG_COUNTER_REPORT);
        cg_rec_end(&r.w);
        const void *recs[1] = {r.buf};
        size_t n[1] = {r.w.used};
        uint64_t f = cg_core_submit(c, recs, n, 1);
        cg_core_finish(c);
        std::vector<uint64_t> v(16);
        v.resize(cg_core_counter_results(c, f, v.data(), 16));
        return v;
    };
    const uint64_t S = 64 * 64, U = CG_COUNTER_UNKNOWN;
    std::vector<std::vector<uint64_t>> got = {batch(1, "drdpdprp"), batch(0, "dp"), batch(0, "d"), batch(0, "pdp"),
                                              batch(0, "d"), batch(0, "p")};
    std::vector<std::vector<uint64_t>> want = {{S, 2 * S, 0}, {S}, {}, {U, 2 * S}, {}, {3 * S}};
    // (a device without precise occlusion queries may give any nonzero number for a nonzero count)
    int exact = 1, ok = got.size() == want.size();
    for (size_t b = 0; ok && b < got.size(); b++) {
        ok &= got[b].size() == want[b].size();
        for (size_t i = 0; ok && i < got[b].size(); i++) {
            exact &= got[b][i] == want[b][i];
            ok &= (got[b][i] == 0) == (want[b][i] == 0) && (got[b][i] == U) == (want[b][i] == U);
        }
    }
    for (size_t b = 0; b < got.size(); b++) {
        printf("t_core_vk: occlusion batch %zu:", b);
        for (uint64_t x : got[b]) printf(x == U ? " unknown" : " %llu", (unsigned long long)x);
        printf("\n");
    }
    T_CHECK(ok);
    if (!exact) printf("t_core_vk: occlusion: counts not exact (no precise occlusion queries?)\n");
    // Timestamp reports interleaved with draws leave both the count and its carry intact.
    auto mixed = batch(0, "rTdtpdtp");
    T_CHECK(mixed.size() == 5);
    if (mixed.size() == 5) {
        T_CHECK(mixed[2] != U && mixed[2] && mixed[4] != U && mixed[4]);
        if (exact) T_CHECK(mixed[2] == S && mixed[4] == 2 * S);
        if (mixed[0] != U && mixed[1] != U && mixed[3] != U)
            T_CHECK(mixed[0] <= mixed[1] && mixed[1] <= mixed[3]);
    }
    auto times = batch(0, "TTttt");
    T_EQ_U64(times.size(), 5);
    const char *reuse = getenv("CG_VK_REUSE_TIMESTAMPS");
    if (times.size() == 5 && (!reuse || atoi(reuse))) {
        T_EQ_U64(times[0], times[1]);
        T_EQ_U64(times[2], times[3]);
        T_EQ_U64(times[3], times[4]);
    }
    auto carry = batch(0, "tp");
    T_CHECK(carry.size() == 2 && carry[1] != U && carry[1] && (!exact || carry[1] == 2 * S));
    // Wrap the submission ring before reading back. Include a request larger than a shared slice.
    std::vector<uint64_t> tickets;
    for (int i = 0; i < 40; ++i) {
        r.start();
        counter(CG_COUNTER_RESET);
        const int count = i == 17 ? 257 : 2 + i % 7;
        for (int j = 0; j < count; ++j)
            counter(j & 1 ? CG_COUNTER_TIMESTAMP : CG_COUNTER_TIMESTAMP_TOP);
        counter(CG_COUNTER_REPORT);
        tickets.push_back(submit_nowait(c));
    }
    cg_core_finish(c);
    for (size_t i = 0; i < tickets.size(); ++i) {
        std::vector<uint64_t> results(i == 17 ? 258 : 3 + i % 7, U);
        T_EQ_U64(cg_core_counter_results(c, tickets[i], results.data(), (uint32_t)results.size()), results.size());
        T_EQ_U64(results.back(), 0);
        for (size_t j = 1; j + 1 < results.size(); ++j)
            if (results[j - 1] != U && results[j] != U) T_CHECK(results[j - 1] <= results[j]);
    }
    cg_core_destroy(c);
}

// Two-level 4 KiB guest page table covering [0, 1 TiB): a fragment shader loads a 64-bit guest address from UBO c3 and
// reads four floats through LDG.E.128 (untraced -> guest_lookup). Verifies a 4 KiB-aligned (non-64 KiB-aligned) pool at
// a high alias-like offset crossing a 4 MiB L1 boundary, unmapped L2/L1 misses, >= 1 TiB misses, and pool removal.
void guest_pages_2level_test() {
    memset(mem, 0, MEM_BYTES);
    dirty = 1;
    CgCoreConfig cfg;
    memset(&cfg, 0, sizeof cfg);
    cfg.device = CG_DEVICE_VULKAN, cfg.sync_pipelines = 1, cfg.guest_pages = 1;
    CgCoreHost h = {nullptr, written, nullptr};
    const char *why = "";
    CgCore *c = cg_core_create(&cfg, &h, &why);
    if (!c) {
        printf("t_core_vk: guest_pages_2level: skipped (%s)\n", why);
        return;
    }
    T_CHECK(cg_core_pool_add(c, A(0), MEM_BYTES, 1));
    const uint64_t HI_POOL = 0x7a343fe000ull;       // 4 KiB-aligned (not 64 KiB), spans 4 MiB boundary at 0x7a34400000
    const uint64_t HI_SIZE = 0x4000ull;             // 4 pages: 0x7a343fe000, 3ff000 (L1 0x1e8d0) + 400000, 401000 (L1 0x1e8d1)
    const uint64_t OVER_1TIB = 0x100000000000000ull;
    T_CHECK(cg_core_pool_add(c, HI_POOL, HI_SIZE, 0));
    T_CHECK(cg_core_pool_add(c, OVER_1TIB, 0x10000ull, 0));

    Sph vh(CG_SHADER_VERTEX);
    vh.vtg_in(0), vh.vtg_pos_out();
    Stage vs = make_stage(CG_SHADER_VERTEX, vh.b, {ald(0, 0x80, 4), ast(0x70, 0, 4)});
    Sph ph(CG_SHADER_FRAGMENT);
    ph.b[0x48] |= 0xf;
    // LDC.64 R4, c[3][0x00]; LDG.E.128 R0, [R4.64]
    Stage fs = make_stage(CG_SHADER_FRAGMENT, ph.b, {
        {0xb82ull | G7 | 4ull << 16 | RZ << 24 | 0x0ull << 38 | 3ull << 54, 5ull << 9},
        {0x381ull | G7 | 0ull << 16 | 4ull << 24, 1ull << 8 | 6ull << 9},
    });
    CgStageCode sc[2] = {{CG_STAGE_VS, vs.ctl.data(), vs.code.data(), (uint32_t)vs.code.size(), (uint32_t)vs.ctl.size()},
                         {CG_STAGE_FS, fs.ctl.data(), fs.code.data(), (uint32_t)fs.code.size(), (uint32_t)fs.ctl.size()}};
    uint32_t prog = cg_core_program(c, sc, 2);

    const uint64_t VB = 3 << 20, UBO = VB + 4096;
    const float vtx[3][4] = {{-1, -1, 0, 1}, {3, -1, 0, 1}, {-1, 3, 0, 1}};
    memcpy(mem + VB, vtx, sizeof vtx);
    const float col_lo[4] = {1.0f, 0.25f, 0.5f, 1.0f};
    const float col_hi[4] = {0.25f, 0.75f, 1.0f, 1.0f};
    // Populate the two pages on opposite sides of the 4 MiB L1 boundary via GPU-ordered UPDATE
    r.start();
    CgRecUpdate *u1 = (CgRecUpdate *)cg_rec_put(&r.w, CG_REC_UPDATE, sizeof *u1 + sizeof col_lo);
    u1->dst = 0x7a343ff000ull, u1->size = sizeof col_lo;
    memcpy(u1 + 1, col_lo, sizeof col_lo);
    CgRecUpdate *u2 = (CgRecUpdate *)cg_rec_put(&r.w, CG_REC_UPDATE, sizeof *u2 + sizeof col_hi);
    u2->dst = 0x7a34400000ull, u2->size = sizeof col_hi;
    memcpy(u2 + 1, col_hi, sizeof col_hi);
    submit(c);

    auto probe = [&](uint64_t ptr, uint8_t out[4]) {
        uint64_t ubo_words[4] = {ptr, 0, 0, 0};
        memcpy(mem + UBO, ubo_words, sizeof ubo_words);
        dirty = 1;
        cg_core_written(c, A(UBO), sizeof ubo_words);   // (written() reports pages to the first pool it is asked for)
        r.start();
        targets();
        CgRecClearColor *k = r.put<CgRecClearColor>(CG_REC_CLEAR_COLOR);
        k->slot = 0, k->mask = 0xf, k->c.f[0] = 0.5f, k->c.f[1] = 0.5f, k->c.f[2] = 0.5f, k->c.f[3] = 1.0f;
        CgRecViewports *vp = r.put<CgRecViewports>(CG_REC_VIEWPORTS);
        vp->first = 0, vp->n = 1, vp->v[0][0] = 0, vp->v[0][1] = 0, vp->v[0][2] = 64, vp->v[0][3] = 64;
        CgRecVattr *va = r.put<CgRecVattr>(CG_REC_VATTR);
        va->first = 0, va->n = 1, va->a[0] = CgVattr{0x2e, 0, 0};
        CgRecVstream *vst = r.put<CgRecVstream>(CG_REC_VSTREAM);
        vst->first = 0, vst->n = 1, vst->stride[0] = 16;
        CgRecVbuf *vb = r.put<CgRecVbuf>(CG_REC_VBUF);
        vb->first = 0, vb->n = 1, vb->r[0] = CgRange{A(VB), sizeof vtx};
        CgRecBuf *ub = r.put<CgRecBuf>(CG_REC_UBO);
        ub->stage = CG_STAGE_FS, ub->index = 0, ub->r = CgRange{A(UBO), 256};
        CgRecProgram *pr = r.put<CgRecProgram>(CG_REC_PROGRAM);
        pr->program = prog, pr->stages = 1 | 2;
        draw();
        submit(c);
        static uint8_t px[64 * 64 * 4];
        CgImage im = image();
        CgView vw = whole();
        CgRegion rg = {0, 0, 0, 64, 64, 1};
        T_CHECK(cg_core_read_image(c, &im, &vw, &rg, px, 256, sizeof px));
        memcpy(out, px + (32 * 64 + 32) * 4, 4);
    };

    uint8_t p[4];
    probe(0x7a343ff000ull, p);   // last 4 KiB page of L1 0x1e8d0
    T_CHECK(abs((int)p[0] - 255) <= 1 && abs((int)p[1] - 64) <= 1 && abs((int)p[2] - 128) <= 1 && p[3] == 255);
    probe(0x7a34400000ull, p);   // first 4 KiB page of L1 0x1e8d1
    T_CHECK(abs((int)p[0] - 64) <= 1 && abs((int)p[1] - 191) <= 1 && abs((int)p[2] - 255) <= 1 && p[3] == 255);
    probe(0x7a34402000ull, p);   // same L2 table, unmapped page -> zeros
    T_CHECK(p[0] == 0 && p[1] == 0 && p[2] == 0 && p[3] == 0);
    probe(0x7a35000000ull, p);   // unmapped L1 entry -> zeros
    T_CHECK(p[0] == 0 && p[1] == 0 && p[2] == 0 && p[3] == 0);
    probe(OVER_1TIB, p);         // >= 1 TiB -> zeros
    T_CHECK(p[0] == 0 && p[1] == 0 && p[2] == 0 && p[3] == 0);

    cg_core_pool_remove(c, HI_POOL);
    cg_core_pool_remove(c, OVER_1TIB);
    probe(0x7a343ff000ull, p);   // removed pool -> unmapped -> zeros
    T_CHECK(p[0] == 0 && p[1] == 0 && p[2] == 0 && p[3] == 0);

    // A CPU-visible pool no command ever names, reached only through a pointer the shader reads from memory (two hops:
    // c3 -> a pointer in the main pool -> the pool): it must be in the table from cg_core_pool_add on, not only once a
    // command materializes it. LDC.64 R4, c[3][0x00]; LDG.E.64 R4, [R4.64]; LDG.E.128 R0, [R4.64]
    {
        Stage fs2 = make_stage(CG_SHADER_FRAGMENT, ph.b, {
            {0xb82ull | G7 | 4ull << 16 | RZ << 24 | 0x0ull << 38 | 3ull << 54, 5ull << 9},
            {0x381ull | G7 | 4ull << 16 | 4ull << 24, 1ull << 8 | 5ull << 9},
            {0x381ull | G7 | 0ull << 16 | 4ull << 24, 1ull << 8 | 6ull << 9},
        });
        CgStageCode sc2[2] = {
            {CG_STAGE_VS, vs.ctl.data(), vs.code.data(), (uint32_t)vs.code.size(), (uint32_t)vs.ctl.size()},
            {CG_STAGE_FS, fs2.ctl.data(), fs2.code.data(), (uint32_t)fs2.code.size(), (uint32_t)fs2.ctl.size()}};
        prog = cg_core_program(c, sc2, 2);
        const size_t PSZ = 64 * 1024;
#ifdef _WIN32
        uint8_t *far_mem = (uint8_t *)_aligned_malloc(PSZ, 65536);
#else
        uint8_t *far_mem = (uint8_t *)aligned_alloc(65536, PSZ);
#endif
        memset(far_mem, 0, PSZ);
        memcpy(far_mem + 0x100, col_lo, sizeof col_lo);
        const uint64_t FAR = (uint64_t)(uintptr_t)far_mem;
        T_CHECK(cg_core_pool_add_flags(c, FAR, PSZ, CG_POOL_CPU_VISIBLE));
        const uint64_t PTR = UBO + 1024, far_ptr = FAR + 0x100;
        memcpy(mem + PTR, &far_ptr, sizeof far_ptr);
        cg_core_written(c, A(PTR), sizeof far_ptr);   // (the far pool may be asked for written pages before mem's)
        probe(A(PTR), p);
        T_CHECK(abs((int)p[0] - 255) <= 1 && abs((int)p[1] - 64) <= 1 && abs((int)p[2] - 128) <= 1 && p[3] == 255);
        cg_core_pool_remove(c, FAR);
#ifdef _WIN32
        _aligned_free(far_mem);
#else
        free(far_mem);
#endif
    }

    printf("t_core_vk: guest_pages_2level: ok (L1 boundary + L2/L1/>=1TiB misses + unmap + unnamed pool)\n");
    cg_core_destroy(c);
}

// Removing a memory pool destroys cached VkImages and descriptor-pool entries overlapping that pool so GPU memory is
// reclaimed and re-adding a pool at the same address gets fresh image state instead of stale cached pixels.
void pool_remove_purges_images_test() {
    memset(mem, 0, MEM_BYTES);
    dirty = 1;
    CgCore *c = make(0);
    CgImage im = image();
    CgView vw = whole();
    // Register texture id 7 in the bindless pool and render a bright colour into it
    cg_core_texture(c, 7, &im, &vw);
    r.start();
    targets();
    CgRecClearColor *k = r.put<CgRecClearColor>(CG_REC_CLEAR_COLOR);
    k->slot = 0, k->mask = 0xf, k->c.f[0] = 1.0f, k->c.f[1] = 0.0f, k->c.f[2] = 0.5f, k->c.f[3] = 1.0f;
    submit(c);
    static uint8_t px[64 * 64 * 4];
    CgRegion rg = {0, 0, 0, 64, 64, 1};
    T_CHECK(cg_core_read_image(c, &im, &vw, &rg, px, 256, sizeof px));
    T_EQ_U64(px[0], 255);
    T_CHECK(px[2] == 127 || px[2] == 128);   // (0.5 in UNORM8: 127.5, which devices round either way)
    // Remove the pool (must purge im + reset bindless slot 7 to stand-ins), zero guest RAM, and re-add the pool
    cg_core_pool_remove(c, A(0));
    memset(mem, 0, MEM_BYTES);
    dirty = 1;
    T_CHECK(cg_core_pool_add(c, A(0), MEM_BYTES, 1));
    cg_core_texture(c, 7, &im, &vw);
    // Reading im now must upload fresh zeroed guest RAM instead of returning stale GPU pixels (255, 0, 128, 255)
    r.start();
    submit(c);
    T_CHECK(cg_core_read_image(c, &im, &vw, &rg, px, 256, sizeof px));
    T_EQ_U64(px[0], 0);
    T_EQ_U64(px[2], 0);
    T_EQ_U64(px[3], 0);
    printf("t_core_vk: pool_remove_purges_images: ok\n");
    cg_core_destroy(c);
}

void texel_view_cache_identity_test() {
    CgCoreConfig cfg{};
    cfg.device = CG_DEVICE_VULKAN, cfg.mem_mode = CG_MEM_MIRROR;
    CgCoreHost host = {nullptr, written, quiet};
    const char *why = "";
    cg::Backend *be = cg::vk_backend_new(&cfg, &host, &why);
    T_CHECK(be);
    if (!be) return;
    auto *v = (cg::Vk *)be->self;
    if (!v->pool_guest_limit || v->props.limits.minTexelBufferOffsetAlignment > 256) {
        be->destroy(v);
        return;
    }
    constexpr uint64_t pool_size = 16384, first_size = 8192, second_size = 256, distance = 256;
    static_assert(first_size == distance * 31 + second_size);
    memset(mem, 0, pool_size);
    be->pool_add(v, A(0), pool_size, CG_POOL_CPU_VISIBLE, nullptr);
    T_CHECK(cg::vk_mem_buf(v, A(0), pool_size));

    // The former arithmetic key gave these views the same identity, even though
    // they start at different bytes and have different element counts.
    CgImage a{};
    a.addr = A(0), a.format = 0x0b, a.target = 10;
    a.height = a.depth = a.layers = a.levels = 1;
    a.size = first_size, a.width = first_size / 4;
    CgImage b = a;
    b.addr += distance, b.size = second_size, b.width = second_size / 4;
    cg::Bindless bindings;
    const CgView view = whole();
    bindings.set_texture(7, &a, &view);
    bindings.set_texture(8, &b, &view);
    const auto &alignment = v->texel_alignment;
    const bool single_texel = alignment.uniformTexelBufferOffsetSingleTexelAlignment &&
                              alignment.storageTexelBufferOffsetSingleTexelAlignment;
    if (single_texel) {
        // Exercise a real R32 view at an offset a legacy 16-byte check would reject.
        v->props.limits.minTexelBufferOffsetAlignment = 16;
        CgImage unaligned = b;
        unaligned.addr += 4;
        bindings.set_texture(9, &unaligned, &view);
    }
    VkCommandPool commands;
    VkCommandBuffer cb = cg::vk_once_begin(v, &commands);
    cg::vk_pool_sync(v, cb, bindings);
    T_EQ_U64(cg::vk_once_end(v, commands, cb), VK_SUCCESS);
    T_EQ_U64(v->pool_unsupported, 0);
    T_EQ_U64(v->texel_views.size(), single_texel ? 6 : 4);
    if (single_texel) T_EQ_U64(v->texel_classes[9], 3);
    be->destroy(v);
}

static void set_split_env(const char *val) {
#ifdef _WIN32
    _putenv_s("CG_VK_SPLIT_DRAWS", val ? val : "");
#else
    if (val) setenv("CG_VK_SPLIT_DRAWS", val, 1);
    else unsetenv("CG_VK_SPLIT_DRAWS");
#endif
}

// Mid-batch splitting (CG_VK_SPLIT_DRAWS): drawing across both an in-pass split (>= 2*N draws in one pass) and a
// pass-boundary split (>= N draws across passes) produces the exact same pixels as an unsplit batch.
void split_batch_test() {
    static uint8_t ref[64 * 64 * 4], split[64 * 64 * 4];
    const uint64_t VB = 3 << 20;
    struct V { float x, y, z, w; uint8_t c[4]; };
    // 6 distinct vertical strips covering x = -1..+1 in a single pass, each a different colour
    const uint8_t cols[6][4] = {{255, 0, 0, 255}, {0, 255, 0, 255}, {0, 0, 255, 255},
                                {255, 255, 0, 255}, {255, 0, 255, 255}, {0, 255, 255, 255}};
    V vtx[6 * 6];
    for (int s = 0; s < 6; s++) {
        float x0 = -1.0f + s * (2.0f / 6.0f), x1 = -1.0f + (s + 1) * (2.0f / 6.0f);
        V q[6] = {{x0, -1, 0, 1, {}}, {x1, -1, 0, 1, {}}, {x0, 1, 0, 1, {}},
                  {x1, -1, 0, 1, {}}, {x1, 1, 0, 1, {}}, {x0, 1, 0, 1, {}}};
        for (int k = 0; k < 6; k++) memcpy(q[k].c, cols[s], 4), vtx[s * 6 + k] = q[k];
    }
    auto run_once = [&](const char *env, uint8_t *out, int reps) {
        set_split_env(env);
        memset(mem, 0, MEM_BYTES);
        memcpy(mem + VB, vtx, sizeof vtx);
        dirty = 1;
        CgCoreConfig cfg;
        memset(&cfg, 0, sizeof cfg);
        cfg.device = CG_DEVICE_VULKAN, cfg.sync_pipelines = 1;
        CgCoreHost ch = {nullptr, written, quiet};
        const char *why = "";
        CgCore *c = cg_core_create(&cfg, &ch, &why);
        T_CHECK(c != nullptr);
        T_CHECK(cg_core_pool_add(c, A(0), MEM_BYTES, 1));
        Sph vh(CG_SHADER_VERTEX);
        vh.vtg_in(0), vh.vtg_in(1), vh.vtg_pos_out(), vh.vtg_out(0);
        Stage vs = make_stage(CG_SHADER_VERTEX, vh.b, {ald(0, 0x80, 4), ald(4, 0x90, 4), ast(0x70, 0, 4), ast(0x80, 4, 4)});
        Sph ph(CG_SHADER_FRAGMENT);
        ph.b[0x18] = 0x55, ph.b[0x48] |= 0xf;
        Stage fs = make_stage(CG_SHADER_FRAGMENT, ph.b, {ipa(0, 0x80), ipa(1, 0x84), ipa(2, 0x88), ipa(3, 0x8c)});
        CgStageCode sc[2] = {{CG_STAGE_VS, vs.ctl.data(), vs.code.data(), (uint32_t)vs.code.size(), (uint32_t)vs.ctl.size()},
                             {CG_STAGE_FS, fs.ctl.data(), fs.code.data(), (uint32_t)fs.code.size(), (uint32_t)fs.ctl.size()}};
        uint32_t prog = cg_core_program(c, sc, 2);
        r.start();
        targets();
        CgRecClearColor *k = r.put<CgRecClearColor>(CG_REC_CLEAR_COLOR);
        k->slot = 0, k->mask = 0xf, k->c.f[3] = 1.0f;
        CgRecViewports *vp = r.put<CgRecViewports>(CG_REC_VIEWPORTS);
        vp->first = 0, vp->n = 1, vp->v[0][2] = 64, vp->v[0][3] = 64;
        CgRecVattr *va = r.put<CgRecVattr>(CG_REC_VATTR);
        va->first = 0, va->n = 2, va->a[0] = CgVattr{0x2e, 0, 0}, va->a[1] = CgVattr{0x25, 16, 0};
        CgRecVstream *vst = r.put<CgRecVstream>(CG_REC_VSTREAM);
        vst->first = 0, vst->n = 1, vst->stride[0] = sizeof(V);
        CgRecVbuf *vb = r.put<CgRecVbuf>(CG_REC_VBUF);
        vb->first = 0, vb->n = 1, vb->r[0] = CgRange{A(VB), sizeof vtx};
        CgRecProgram *pr = r.put<CgRecProgram>(CG_REC_PROGRAM);
        pr->program = prog, pr->stages = 1 | 2;
        // 5 draws in pass 1 (triggers in-pass split at 2*2=4 draws), barrier splits into pass 2 (1 draw)
        for (int k = 0; k < reps; k++)   // (reps > 1: the same strips again, many parts)
            for (int s = 0; s < 5; s++) {
                CgRecDraw *d = r.put<CgRecDraw>(CG_REC_DRAW);
                d->prim = 4, d->first = s * 6, d->count = 6, d->instances = 1;
            }
        r.put<CgRecBarrier>(CG_REC_BARRIER)->bits = 0xffffffffu;
        CgRecDraw *d = r.put<CgRecDraw>(CG_REC_DRAW);
        d->prim = 4, d->first = 5 * 6, d->count = 6, d->instances = 1;
        submit(c);
        CgImage im = image();
        CgView vw = whole();
        CgRegion rg = {0, 0, 0, 64, 64, 1};
        T_CHECK(cg_core_read_image(c, &im, &vw, &rg, out, 256, 64 * 64 * 4));
        cg_core_destroy(c);
    };
    run_once("0", ref, 1);
    run_once("2", split, 1);
    T_CHECK(memcmp(ref, split, sizeof ref) == 0);
    // More parts than command buffers (Vk::CMD_MAX): 40 draws split every 2, parts in flight retired by their value
    static uint8_t many[64 * 64 * 4];
    run_once("1", many, 8);
    set_split_env(nullptr);
    T_CHECK(memcmp(ref, many, sizeof ref) == 0);
    // Verify all 6 strips drew their exact colours across the in-pass and pass-boundary splits
    for (int s = 0; s < 6; s++) {
        int x = (int)((s + 0.5f) * (64.0f / 6.0f));
        const uint8_t *px = split + (32 * 64 + x) * 4;
        T_EQ_U64(px[0], cols[s][0]);
        T_EQ_U64(px[1], cols[s][1]);
        T_EQ_U64(px[2], cols[s][2]);
        T_EQ_U64(px[3], cols[s][3]);
    }
    printf("t_core_vk: split_batch: ok (in-pass + pass-boundary split matches unsplit byte-for-byte)\n");
}

static void set_budget_env(const char *val) {
#ifdef _WIN32
    _putenv_s("CG_VK_IMG_BUDGET_MB", val ? val : "");
#else
    if (val) setenv("CG_VK_IMG_BUDGET_MB", val, 1);
    else unsetenv("CG_VK_IMG_BUDGET_MB");
#endif
}

// Block sub-allocator and idle image eviction: allocate > 1 MiB of CPU-mirrored images under a 1 MiB budget, advance
// past the idle window so eviction reclaims old images and detaches pool slots, then verify evicted images re-upload
// their exact guest bytes cleanly when accessed again.
void suballoc_and_evict_test() {
    set_budget_env("1");
    memset(mem, 0, MEM_BYTES);
    dirty = 1;
    CgCore *c = make(0);
    set_budget_env(nullptr);
    CgView vw = whole();
    // Place 12 distinct 256x256 RGBA8 images (256 KiB each = 3 MiB > 1 MiB budget) inside mem
    const int N = 12;
    CgImage imgs[N];
    for (int i = 0; i < N; i++) {
        memset(&imgs[i], 0, sizeof imgs[i]);
        const uint64_t off = (uint64_t)i * (256u * 1024u);
        imgs[i].addr = A(off), imgs[i].width = 256, imgs[i].height = 256, imgs[i].depth = 1;
        imgs[i].levels = 1, imgs[i].layers = 1, imgs[i].format = 0x25, imgs[i].target = 1;
        imgs[i].linear = 1, imgs[i].stride = 256 * 4, imgs[i].size = 256u * 1024u, imgs[i].layer_size = imgs[i].size;
        uint8_t *p = mem + off;
        for (size_t k = 0; k < 256u * 256u; k++) p[k * 4 + 0] = (uint8_t)(i * 20 + 5), p[k * 4 + 1] = (uint8_t)(250 - i * 15), p[k * 4 + 2] = 0x42, p[k * 4 + 3] = 255;
        cg_core_texture(c, (uint32_t)(10 + i), &imgs[i], &vw);
    }
    r.start();
    submit(c);
    // Unregister the first 8 images so Pass 1 eviction can reclaim them after 60 batches; keep the last 4 registered
    for (int i = 0; i < 8; i++) cg_core_texture(c, (uint32_t)(10 + i), nullptr, nullptr);
    for (int f = 0; f < 65; f++) {
        r.start();
        submit(c);
    }
    // Verify image 0 was genuinely evicted while retained image 11 stayed intact, then re-register image 0 and verify
    // it re-creates and re-uploads its exact guest RAM pixels cleanly.
    static uint8_t px[256 * 256 * 4];
    CgRegion rg = {0, 0, 0, 256, 256, 1};
    T_EQ_U64(cg_core_read_image(c, &imgs[0], &vw, &rg, px, 256 * 4, sizeof px), 0);
    T_CHECK(cg_core_read_image(c, &imgs[11], &vw, &rg, px, 256 * 4, sizeof px));
    T_EQ_U64(px[0], 11 * 20 + 5);
    T_EQ_U64(px[1], 250 - 11 * 15);
    T_EQ_U64(px[2], 0x42);
    cg_core_texture(c, 10, &imgs[0], &vw);
    r.start();
    submit(c);
    T_CHECK(cg_core_read_image(c, &imgs[0], &vw, &rg, px, 256 * 4, sizeof px));
    T_EQ_U64(px[0], 5);
    T_EQ_U64(px[1], 250);
    T_EQ_U64(px[2], 0x42);
    // Still registered after far more than any idle window (draws sample through the pools without touching the
    // image's last use): registered textures are never evicted, or their slots would stay on the stand-in for good.
    for (int f = 0; f < 200; f++) {
        r.start();
        submit(c);
    }
    for (int i = 8; i < N; i++) {
        T_CHECK(cg_core_read_image(c, &imgs[i], &vw, &rg, px, 256 * 4, sizeof px));
        T_EQ_U64(px[0], (uint64_t)(i * 20 + 5));
    }
    printf("t_core_vk: suballoc_and_evict: ok (12x256KiB under 1 MiB budget, evicted + re-uploaded cleanly)\n");
    cg_core_destroy(c);
}

static void set_nopush_env(const char *val) {
#ifdef _WIN32
    _putenv_s("CG_VK_NO_PUSH_DESC", val ? val : "");
#else
    if (val) setenv("CG_VK_NO_PUSH_DESC", val, 1);
    else unsetenv("CG_VK_NO_PUSH_DESC");
#endif
}

PFN_vkCmdPushDescriptorSetKHR original_push_set;
std::vector<uint32_t> graphics_push_sizes;

VKAPI_ATTR void VKAPI_CALL track_graphics_push(VkCommandBuffer cb, VkPipelineBindPoint point, VkPipelineLayout layout,
                                               uint32_t set, uint32_t count, const VkWriteDescriptorSet *writes) {
    if (point == VK_PIPELINE_BIND_POINT_GRAPHICS && set == 0) graphics_push_sizes.push_back(count);
    original_push_set(cb, point, layout, set, count, writes);
}

PFN_vkCmdBindVertexBuffers2 original_vertex_bind;
unsigned vertex_bind_calls;

VKAPI_ATTR void VKAPI_CALL track_vertex_bind(VkCommandBuffer cb, uint32_t first, uint32_t count,
                                             const VkBuffer *buffers, const VkDeviceSize *offsets,
                                             const VkDeviceSize *sizes, const VkDeviceSize *strides) {
    ++vertex_bind_calls;
    original_vertex_bind(cb, first, count, buffers, offsets, sizes, strides);
}

// Compare full, changed-only, and allocated set 0 updates across layout changes and command-buffer splits.
void desc_set_fallback_test(CgMemMode mode) {
    static uint8_t ref[64 * 64 * 4], delta[64 * 64 * 4], dset[64 * 64 * 4];
    constexpr uint64_t VB = 3 << 20, UBO = 2 << 20, BANK = 4096;
    static const uint8_t cols[6][4] = {{220, 40, 40, 255}, {40, 220, 40, 255}, {40, 40, 220, 255},
                                       {220, 220, 40, 255}, {220, 40, 220, 255}, {40, 220, 220, 255}};
    float vtx[6 * 6][4];
    for (int s = 0; s < 6; s++) {
        float x0 = -1.0f + s * (2.0f / 6.0f), x1 = -1.0f + (s + 1) * (2.0f / 6.0f);
        const float q[6][4] = {{x0, -1, 0, 1}, {x1, -1, 0, 1}, {x0, 1, 0, 1},
                               {x1, -1, 0, 1}, {x1, 1, 0, 1}, {x0, 1, 0, 1}};
        memcpy(vtx + s * 6, q, sizeof q);
    }
    const char *initial_delta = getenv("CG_VK_PUSH_SET0_DELTA");
    const std::string saved = initial_delta ? initial_delta : "";
    auto run_once = [&](const char *nopush, const char *changed_only, uint8_t *out) {
        set_nopush_env(nopush);
        set_env("CG_VK_PUSH_SET0_DELTA", changed_only);
        set_split_env("2");
        memset(mem, 0, MEM_BYTES);
        memcpy(mem + VB, vtx, sizeof vtx);
        for (int s = 0; s < 6; s++) {
            const float rgb[] = {cols[s][0] / 255.0f, cols[s][1] / 255.0f, cols[s][2] / 255.0f};
            memcpy(mem + UBO + BANK * s, rgb, sizeof rgb);
        }
        const float alpha = 1, alternate_blue = cols[3][2] / 255.0f;
        memcpy(mem + UBO + BANK * 6, &alpha, sizeof alpha);
        memcpy(mem + UBO + BANK * 7, &alternate_blue, sizeof alternate_blue);
        dirty = 1;
        CgCoreConfig cfg{};
        cfg.device = CG_DEVICE_VULKAN, cfg.sync_pipelines = 1, cfg.mem_mode = mode;
        CgCoreHost ch = {nullptr, written, quiet};
        const char *why = "";
        CgCore *c = cg_core_create(&cfg, &ch, &why);
        T_CHECK(c != nullptr);
        if (!c) return std::vector<uint32_t>{};
        T_CHECK(cg_core_pool_add(c, A(0), MEM_BYTES, 1));
        Sph vh(CG_SHADER_VERTEX);
        vh.vtg_in(0), vh.vtg_pos_out();
        Stage vs = make_stage(CG_SHADER_VERTEX, vh.b, {ald(0, 0x80, 4), ast(0x70, 0, 4)});
        Sph ph(CG_SHADER_FRAGMENT);
        ph.b[0x18] = 0x55, ph.b[0x48] |= 0xf;
        const Stage fs[] = {
            make_stage(CG_SHADER_FRAGMENT, ph.b, {ldc(0, 3, 0, 0), ldc(1, 3, 4, 0), ldc(2, 3, 8, 0), ldc(3, 4, 0, 0)}),
            make_stage(CG_SHADER_FRAGMENT, ph.b, {ldc(0, 3, 0, 0), ldc(1, 3, 4, 0), ldc(2, 5, 0, 0), ldc(3, 4, 0, 0)})
        };
        uint32_t prog[2];
        for (unsigned i = 0; i < 2; i++) {
            CgStageCode sc[2] = {
                {CG_STAGE_VS, vs.ctl.data(), vs.code.data(), (uint32_t)vs.code.size(), (uint32_t)vs.ctl.size()},
                {CG_STAGE_FS, fs[i].ctl.data(), fs[i].code.data(), (uint32_t)fs[i].code.size(), (uint32_t)fs[i].ctl.size()}
            };
            prog[i] = cg_core_program(c, sc, 2);
        }
        r.start();
        targets();
        CgRecClearColor *cl = r.put<CgRecClearColor>(CG_REC_CLEAR_COLOR);
        cl->slot = 0, cl->mask = 0xf, cl->c.f[3] = 1.0f;
        CgRecViewports *vp = r.put<CgRecViewports>(CG_REC_VIEWPORTS);
        vp->first = 0, vp->n = 1, vp->v[0][2] = 64, vp->v[0][3] = 64;
        CgRecVattr *va = r.put<CgRecVattr>(CG_REC_VATTR);
        va->first = 0, va->n = 1, va->a[0] = CgVattr{0x2e, 0, 0};
        CgRecVstream *vst = r.put<CgRecVstream>(CG_REC_VSTREAM);
        vst->first = 0, vst->n = 1, vst->stride[0] = sizeof vtx[0];
        auto uniform = [&](int bank, int slot) {
            CgRecBuf *u = r.put<CgRecBuf>(CG_REC_UBO);
            u->stage = CG_STAGE_FS, u->index = bank - 3, u->r = CgRange{A(UBO + BANK * slot), 16};
        };
        uniform(4, 6);
        uniform(5, 7);
        for (int s : {0, 0, 1, 2, 2, 3, 4, 5}) {
            CgRecProgram *pr = r.put<CgRecProgram>(CG_REC_PROGRAM);
            pr->program = prog[s == 3], pr->stages = 1 | 2;
            auto *vbr = r.put<CgRecVbuf>(CG_REC_VBUF);
            vbr->first = 0, vbr->n = 1, vbr->r[0] = CgRange{A(VB), sizeof vtx};
            uniform(3, s);
            CgRecDraw *d = r.put<CgRecDraw>(CG_REC_DRAW);
            d->prim = 4, d->first = s * 6, d->count = 6, d->instances = 1;
        }
        graphics_push_sizes.clear();
        original_push_set = cg::vkCmdPushDescriptorSetKHR;
        cg::vkCmdPushDescriptorSetKHR = track_graphics_push;
        vertex_bind_calls = 0;
        original_vertex_bind = cg::vkCmdBindVertexBuffers2;
        cg::vkCmdBindVertexBuffers2 = track_vertex_bind;
        submit(c);
        cg::vkCmdBindVertexBuffers2 = original_vertex_bind;
        T_EQ_U64(vertex_bind_calls, 2);   // One bind per command buffer across eight identical records.
        cg::vkCmdPushDescriptorSetKHR = original_push_set;
        auto sizes = graphics_push_sizes;
        CgImage im = image();
        CgView vw = whole();
        CgRegion rg = {0, 0, 0, 64, 64, 1};
        T_CHECK(cg_core_read_image(c, &im, &vw, &rg, out, 256, 64 * 64 * 4));
        cg_core_destroy(c);
        return sizes;
    };
    const auto full_sizes = run_once("0", "0", ref);
    const auto delta_sizes = run_once("0", "1", delta);
    const auto allocated_sizes = run_once("1", "1", dset);
    set_env("CG_VK_PUSH_SET0_DELTA", saved.empty() ? nullptr : saved.c_str());
    set_nopush_env(nullptr);
    set_split_env(nullptr);
    if (!full_sizes.empty()) {
        T_CHECK(full_sizes == std::vector<uint32_t>({2, 2, 2, 2, 2, 3, 2, 2}));
        T_CHECK(delta_sizes == std::vector<uint32_t>({2, 1, 1, 2, 3, 2, 1}));
    }
    T_CHECK(allocated_sizes.empty());
    T_CHECK(memcmp(ref, delta, sizeof ref) == 0);
    T_CHECK(memcmp(ref, dset, sizeof ref) == 0);
    for (int s = 0; s < 6; s++) {
        int x = (int)((s + 0.5f) * (64.0f / 6.0f));
        const uint8_t *px = dset + (32 * 64 + x) * 4;
        for (int ch = 0; ch < 4; ch++) T_EQ_U64(px[ch], cols[s][ch]);
    }
    printf("t_core_vk: set 0 full pushes, deltas and allocated sets match\n");
}

PFN_vkCmdSetBlendConstants original_blend_constants;
PFN_vkCmdSetColorBlendEquationEXT original_blend_equation;
unsigned blend_constant_calls, blend_equation_calls;

#define TRACK_DYNAMIC(name, params, args) \
    PFN_vkCmdSet##name original_##name; \
    unsigned calls_##name; \
    VKAPI_ATTR void VKAPI_CALL track_##name params { \
        ++calls_##name; \
        original_##name args; \
    }
TRACK_DYNAMIC(DepthTestEnable, (VkCommandBuffer cb, VkBool32 value), (cb, value))
TRACK_DYNAMIC(DepthWriteEnable, (VkCommandBuffer cb, VkBool32 value), (cb, value))
TRACK_DYNAMIC(DepthCompareOp, (VkCommandBuffer cb, VkCompareOp value), (cb, value))
TRACK_DYNAMIC(StencilTestEnable, (VkCommandBuffer cb, VkBool32 value), (cb, value))
TRACK_DYNAMIC(StencilOp, (VkCommandBuffer cb, VkStencilFaceFlags face, VkStencilOp fail,
                         VkStencilOp pass, VkStencilOp depth_fail, VkCompareOp cmp),
                        (cb, face, fail, pass, depth_fail, cmp))
TRACK_DYNAMIC(StencilCompareMask, (VkCommandBuffer cb, VkStencilFaceFlags face, uint32_t value), (cb, face, value))
TRACK_DYNAMIC(StencilWriteMask, (VkCommandBuffer cb, VkStencilFaceFlags face, uint32_t value), (cb, face, value))
TRACK_DYNAMIC(StencilReference, (VkCommandBuffer cb, VkStencilFaceFlags face, uint32_t value), (cb, face, value))
#undef TRACK_DYNAMIC

void track_depth_stencil(bool enable) {
#define HOOK_DYNAMIC(name) \
    if (enable) { original_##name = cg::vkCmdSet##name; cg::vkCmdSet##name = track_##name; calls_##name = 0; } \
    else cg::vkCmdSet##name = original_##name;
    HOOK_DYNAMIC(DepthTestEnable)
    HOOK_DYNAMIC(DepthWriteEnable)
    HOOK_DYNAMIC(DepthCompareOp)
    HOOK_DYNAMIC(StencilTestEnable)
    HOOK_DYNAMIC(StencilOp)
    HOOK_DYNAMIC(StencilCompareMask)
    HOOK_DYNAMIC(StencilWriteMask)
    HOOK_DYNAMIC(StencilReference)
#undef HOOK_DYNAMIC
}

VKAPI_ATTR void VKAPI_CALL track_blend_constants(VkCommandBuffer cb, const float value[4]) {
    ++blend_constant_calls;
    original_blend_constants(cb, value);
}

VKAPI_ATTR void VKAPI_CALL track_blend_equation(VkCommandBuffer cb, uint32_t first, uint32_t count,
                                                const VkColorBlendEquationEXT *equations) {
    ++blend_equation_calls;
    original_blend_equation(cb, first, count, equations);
}

cg::Vk *pool_generation_probe;
PFN_vkCmdDraw original_generation_draw;

VKAPI_ATTR void VKAPI_CALL bump_pool_generation_draw(VkCommandBuffer cb, uint32_t count, uint32_t instances,
                                                     uint32_t first, uint32_t base_instance) {
    original_generation_draw(cb, count, instances, first, base_instance);
    if (pool_generation_probe) {
        ++pool_generation_probe->pool_generation;
        pool_generation_probe = nullptr;
    }
}

static void *import_guest_memory(size_t size) {
    constexpr uint64_t alignment = 64 << 10;
    constexpr uint64_t capacity = (16 << 20) + alignment;
    constexpr uint64_t descriptor_limit = 1ull << 45;
    static uint64_t addr;
    const uint64_t lo = plat_win_base() ? plat_win_base() : (1ull << 36);
    const uint64_t hi = plat_win_limit() ? std::min(plat_win_limit(), descriptor_limit) : descriptor_limit;
    if (!addr && !plat_mem_reserve_in(lo, hi, capacity, alignment, 0, &addr)) {
        T_CHECK(addr != 0);
        return nullptr;
    }
    const size_t bytes = (size + alignment - 1) & ~(alignment - 1);
    const bool ready = bytes <= capacity && plat_mem_commit(addr, bytes);
    T_CHECK(ready);
    if (!ready) return nullptr;
    return memset(reinterpret_cast<void *>(addr), 0, size);
}

void import_set0_banks_test() {
    auto *const guest = static_cast<uint8_t *>(import_guest_memory(MEM_BYTES));
    if (!guest) return;
    const auto address = [guest](uint64_t offset) { return reinterpret_cast<uint64_t>(guest + offset); };
    CgCoreConfig cfg{};
    cfg.device = CG_DEVICE_VULKAN, cfg.mem_mode = CG_MEM_IMPORT, cfg.mem_no_placed = 1, cfg.sync_pipelines = 1;
    const CgCoreHost host{nullptr, nullptr, quiet};
    const char *why = nullptr;
    cg::Backend *be = cg::vk_backend_new(&cfg, &host, &why);
    T_CHECK(be);
    if (!be) return;
    auto *v = static_cast<cg::Vk *>(be->self);
    be->pool_add(v, address(0), MEM_BYTES, CG_POOL_CPU_VISIBLE, nullptr);
    if (v->pools.empty() || v->pools[0].kind != cg::POOL_IMPORTED || !cg::vkCmdPushDescriptorSetKHR) {
        puts("t_core_vk: IMPORT set 0 banks skipped (requires host import and push descriptors)");
        be->destroy(v);
        return;
    }
    v->strict_import = v->fast_descriptor_inputs = v->import_stats = true;
    cg::ProgramsConfig pc{};
    pc.sync = 1, pc.build = be->program_build, pc.release = be->program_release, pc.be_self = v;
    auto *programs = cg::programs_new(pc);
    be->set_programs(v, programs);
    Sph vh(CG_SHADER_VERTEX), ph(CG_SHADER_FRAGMENT);
    vh.vtg_in(0), vh.vtg_pos_out();
    ph.b[0x18] = 0x55, ph.b[0x48] |= 0xf;
    Stage vs = make_stage(CG_SHADER_VERTEX, vh.b, {ald(0, 0x80, 4), ast(0x70, 0, 4)});
    Stage fs = make_stage(CG_SHADER_FRAGMENT, ph.b, {
        ldc(0, 3, 0, 0), ldc(1, 3, 4, 0), ldc(4, 5, 0, 1),
        {0x381ull | G7 | 2ull << 16 | 4ull << 24, 1ull << 8 | 4ull << 9},   // LDG.E R2, [R4.64]
        ldc(3, 4, 0, 0)});
    const CgStageCode code[] = {code_of(CG_STAGE_VS, vs), code_of(CG_STAGE_FS, fs)};
    const uint32_t program = cg::programs_add(programs, code, 2);
    auto *p = cg::programs_get(programs, program);
    if (!cg::programs_ready(programs, p, 1)) {
        T_CHECK(false);
        cg::programs_free(programs);
        be->destroy(v);
        return;
    }
    const auto *vp = static_cast<const cg::VkProg *>(p->be);
    if (vp->use_desc_set) {
        puts("t_core_vk: IMPORT set 0 banks skipped (program uses allocated descriptors)");
        cg::programs_free(programs);
        be->destroy(v);
        return;
    }

    const auto &resources = vp->storage_resources[CG_STAGE_FS];
    T_CHECK(resources.size() == 1 && resources[0]->bank == 5);
    T_CHECK(std::any_of(vp->binding_meta[CG_STAGE_FS].begin(), vp->binding_meta[CG_STAGE_FS].end(),
                        [](const auto &binding) { return binding.readonly; }));
    const float verts[3][4] = {{-1, -1, 0, 1}, {3, -1, 0, 1}, {-1, 3, 0, 1}};
    // Avoid the UNORM8 rounding tie at 0.5 while checking exact descriptor results.
    constexpr float mid = 128.0f / 255.0f;
    const float red[2] = {1, 0}, green[2] = {0, 1}, blue = mid, brighter = 0.75f;
    memcpy(guest, verts, sizeof verts);
    memcpy(guest + 4096, red, sizeof red), memcpy(guest + 8192, green, sizeof green);
    memcpy(guest + 12288, &blue, sizeof blue);
    memcpy(guest + 16384, &brighter, sizeof brighter);
    constexpr uint64_t live_bank = 20480;
    const uint64_t blue_address = address(12288), brighter_address = address(16384);
    const uint32_t storage_bytes = 4;
    CgImage target = image();
    target.addr = address(IMG_OFF);
    cg::Bindless bt;
    static uint8_t pixels[5][64 * 64 * 4];
    const char *split = getenv("CG_VK_SPLIT_DRAWS");
    const bool had_split = split != nullptr;
    const std::string saved_split = split ? split : "";
    for (unsigned mode : {0u, 1u, 2u, 3u, 4u}) {
        const bool delta = mode != 0, cut = mode == 2, live = mode == 3, remap = mode == 4;
        memcpy(guest + live_bank, &blue_address, 8);
        memcpy(guest + live_bank + 8, &storage_bytes, 4);
        v->push_set0_delta = delta;
        set_env("CG_VK_SPLIT_DRAWS", cut ? "1" : "0");
        r.start();
        auto *attachments = targets();
        attachments->color[0] = target;
        attachments->has_depth = 1, attachments->depth = target, attachments->depth_view = whole();
        attachments->depth.addr += 65536, attachments->depth.format = 0x36;
        attachments->depth.stride = 512;
        attachments->depth.size = attachments->depth.layer_size = 64 * 64 * 8;
        auto *ds_clear = r.put<CgRecClearDs>(CG_REC_CLEAR_DS);
        ds_clear->depth = 1.0f, ds_clear->depth_mask = 1, ds_clear->stencil_mask = 0xff;
        const CgRecState ds_state = {CG_STATE_DS, 0, {{1, 1, 8, 1, 8, 8, 1, 1, 3, 1, 1, 3}}};
        *r.put<CgRecState>(CG_REC_STATE) = ds_state;
        *r.put<CgRecStencil>(CG_REC_STENCIL) = {3, 2, 0, 0};
        auto *pr = r.put<CgRecProgram>(CG_REC_PROGRAM);
        pr->program = program, pr->stages = 1 | 2;
        auto *viewports = r.put<CgRecViewports>(CG_REC_VIEWPORTS);
        viewports->n = 1, viewports->v[0][2] = 64, viewports->v[0][3] = 64;
        auto *va = r.put<CgRecVattr>(CG_REC_VATTR);
        va->n = 1, va->a[0] = {0x2e, 0, 0};
        auto *streams = r.put<CgRecVstream>(CG_REC_VSTREAM);
        streams->n = 1, streams->stride[0] = sizeof verts[0];
        auto *vb = r.put<CgRecVbuf>(CG_REC_VBUF);
        vb->n = 1, vb->r[0] = {address(0), sizeof verts};
        auto ubo = [&](int bank, uint64_t off) {
            auto *u = r.put<CgRecBuf>(CG_REC_UBO);
            u->stage = CG_STAGE_FS, u->index = bank - 3, u->r = {address(off), 16};
        };
        auto alpha = [&](float value) {
            auto *k = r.put<CgRecConst>(CG_REC_CONST, 16);
            k->stage = CG_STAGE_FS, k->bank = 4, k->size = 16;
            memcpy(k + 1, &value, sizeof value);
        };
        auto storage = [&](uint64_t addr) {
            auto *k = r.put<CgRecConst>(CG_REC_CONST, 16);
            k->stage = CG_STAGE_FS, k->bank = 5, k->size = 16;
            memcpy(k + 1, &addr, 8);
            memcpy(reinterpret_cast<uint8_t *>(k + 1) + 8, &storage_bytes, 4);
        };
        alpha(1);
        if (live) {
            auto *evict = r.put<CgRecConst>(CG_REC_CONST, 16);
            evict->stage = CG_STAGE_FS, evict->bank = 6, evict->size = 16;
            ubo(5, live_bank);
        } else {
            storage(blue_address);
        }
        r.put<CgRecBlendColor>(CG_REC_BLEND_COLOR)->rgba[0] = 0;
        auto *initial_blend = r.put<CgRecState>(CG_REC_STATE);
        initial_blend->kind = CG_STATE_BLEND;
        initial_blend->v[1] = 2;
        for (int column = 0; column < 4; ++column) {
            auto *scissor = r.put<CgRecScissors>(CG_REC_SCISSORS);
            scissor->n = 1;
            scissor->r[0][0] = column * 16, scissor->r[0][2] = 16, scissor->r[0][3] = 64;
            if (column == 0) ubo(3, 4096);
            if (column == 1) {
                ubo(3, 8192);
                r.put<CgRecBlendColor>(CG_REC_BLEND_COLOR)->rgba[0] = 0.5f;
                *r.put<CgRecStencil>(CG_REC_STENCIL) = {3, 2, 7, 0};
            }
            if (column == 2) {
                alpha(mid);
                if (!live) storage(brighter_address);
                auto *blend = r.put<CgRecState>(CG_REC_STATE);
                blend->kind = CG_STATE_BLEND, blend->v[1] = 0x61;
            }
            if (column == 3) {
                if (live) {
                    auto *overwrite = r.put<CgRecUpdate>(CG_REC_UPDATE, sizeof brighter_address);
                    overwrite->dst = address(live_bank), overwrite->size = sizeof brighter_address;
                    memcpy(overwrite + 1, &brighter_address, sizeof brighter_address);
                }
                ubo(3, 4096);
                auto *ds = r.put<CgRecState>(CG_REC_STATE);
                *ds = ds_state;
                ds->v[1] = 0;
            }
            draw();
        }
        original_push_set = cg::vkCmdPushDescriptorSetKHR;
        original_blend_constants = cg::vkCmdSetBlendConstants;
        original_blend_equation = cg::vkCmdSetColorBlendEquationEXT;
        graphics_push_sizes.clear();
        blend_constant_calls = blend_equation_calls = 0;
        cg::vkCmdPushDescriptorSetKHR = track_graphics_push;
        cg::vkCmdSetBlendConstants = track_blend_constants;
        if (original_blend_equation) cg::vkCmdSetColorBlendEquationEXT = track_blend_equation;
        track_depth_stencil(true);
        if (remap) {
            pool_generation_probe = v;
            original_generation_draw = cg::vkCmdDraw;
            cg::vkCmdDraw = bump_pool_generation_draw;
        }
        cg::Batch stats{};
        T_EQ_U64(execute_records(be, bt, mode + 1, programs, &stats, true), 0);
        if (remap) {
            cg::vkCmdDraw = original_generation_draw;
            T_CHECK(!pool_generation_probe);
        }
        track_depth_stencil(false);
        cg::vkCmdPushDescriptorSetKHR = original_push_set;
        cg::vkCmdSetBlendConstants = original_blend_constants;
        cg::vkCmdSetColorBlendEquationEXT = original_blend_equation;
        if (!live) {
            const unsigned initial = cut ? 2 : 1;
            T_EQ_U64(calls_DepthTestEnable, initial);
            T_EQ_U64(calls_DepthWriteEnable, initial + 1);
            T_EQ_U64(calls_DepthCompareOp, initial);
            T_EQ_U64(calls_StencilTestEnable, initial);
            T_EQ_U64(calls_StencilOp, 2 * initial);
            T_EQ_U64(calls_StencilCompareMask, 2 * initial);
            T_EQ_U64(calls_StencilWriteMask, 2 * initial);
            T_EQ_U64(calls_StencilReference, 2 * initial + 2);
            T_EQ_U64(blend_constant_calls, 2 + cut);
            if (original_blend_equation && !(v->statics & cg::PS_BLEND)) T_EQ_U64(blend_equation_calls, 2);
            const auto expected_pushes = cut ? std::vector<uint32_t>{4, 1, 4, 1} :
                                         delta ? std::vector<uint32_t>{4, 1, 3, 1} : std::vector<uint32_t>{4, 4, 4, 4};
            if (graphics_push_sizes != expected_pushes) {
                fprintf(stderr, "t_core_vk: set 0 mode %u pushes:", mode);
                for (uint32_t size : graphics_push_sizes) fprintf(stderr, " %u", size);
                fputc('\n', stderr);
            }
            T_CHECK(graphics_push_sizes == expected_pushes);
            T_EQ_U64(stats.import_frame[cg::IF_DESCRIPTOR_INLINE], !delta ? 4 : remap ? 3 : 2);
        } else {
            T_CHECK(stats.import_frame[cg::IF_STORAGE_LIVE_READS] > 0);
            T_EQ_U64(stats.import_frame[cg::IF_DESCRIPTOR_INLINE], 0);
        }
        T_CHECK(stats.import_frame[cg::IF_MEM_UPLOAD] > 0);
        // Not the batch tail: the figure is the tail's own time with its children's taken off, and in a batch this
        // small that is under the clock's step, so zero is a true reading and the check was flaky (it failed about
        // one run in three here).

        CgView view = whole();
        CgRegion region{0, 0, 0, 64, 64, 1};
        T_CHECK(be->read_image(v, &target, &view, &region, pixels[mode], 256, sizeof pixels[mode]));
        if (!live && !remap) {
            struct DepthStencilReadback { uint64_t addr; bool seen = false; } readback{attachments->depth.addr};
            auto check_depth_stencil = [](void *user, const CgImage *img, uint32_t levels,
                                          const uint8_t *bytes, uint64_t size) {
                auto &out = *static_cast<DepthStencilReadback *>(user);
                if (img->addr != out.addr) return;
                out.seen = true;
                T_EQ_U64(levels, 1);
                T_EQ_U64(size, 64 * 64 * 5);
                if (size != 64 * 64 * 5) return;
                for (unsigned column = 0; column < 4; ++column) {
                    const unsigned texel = 32 * 64 + column * 16 + 8;
                    float depth;
                    memcpy(&depth, bytes + texel * sizeof depth, sizeof depth);
                    // Guest clip-space Z of zero maps to the middle of the depth range.
                    T_EQ_U64(std::bit_cast<uint32_t>(depth),
                             std::bit_cast<uint32_t>(column == 3 || getenv("CG_DIAG_NO_DEPTH") ? 1.0f : 0.5f));
                    T_EQ_U64(bytes[64 * 64 * 4 + texel], column == 0 ? 0 : 7);
                }
            };
            be->gpu_images(v, check_depth_stencil, &readback, nullptr);
            T_CHECK(readback.seen);
        }
    }
    set_env("CG_VK_SPLIT_DRAWS", had_split ? saved_split.c_str() : nullptr);
    T_CHECK(!memcmp(pixels[0], pixels[1], sizeof pixels[0]));
    T_CHECK(!memcmp(pixels[0], pixels[2], sizeof pixels[0]));
    T_CHECK(!memcmp(pixels[0], pixels[4], sizeof pixels[0]));
    for (int col = 0; col < 4; ++col) {
        const uint8_t *px = pixels[1] + (32 * 64 + col * 16 + 8) * 4;
        T_EQ_U64(px[0], col == 0 || col == 3 ? 255 : 0);
        T_EQ_U64(px[1], col == 1 || col == 2 ? 255 : 0);
        T_EQ_U64(px[2], col < 2 ? 128 : 191);
        const uint8_t *live_px = pixels[3] + (32 * 64 + col * 16 + 8) * 4;
        T_EQ_U64(live_px[2], col < 3 ? 128 : 191);
        T_EQ_U64(px[3], col < 2 ? 255 : 128);
    }
    cg::programs_free(programs);
    be->destroy(v);
}

// Lazy pool materialization: a texture-only pool tracks CPU image writes without backing a VkBuffer, and a lazy
// buffer pool materializes cleanly inside an open render pass on first draw while preserving its initial guest bytes.
static void set_env(const char *name, const char *val) {
#ifdef _WIN32
    _putenv_s(name, val ? val : "");
#else
    if (val) setenv(name, val, 1);
    else unsetenv(name);
#endif
}

// A linear image in guest memory at off: w x h texels of bpp bytes, depth slices (target 2) or layers
CgImage lin_image(uint64_t off, uint32_t w, uint32_t h, uint32_t depth, uint32_t layers, uint32_t target, uint32_t format,
                  uint32_t bpp, uint32_t samples = 1) {
    CgImage i;
    memset(&i, 0, sizeof i);
    i.addr = A(off), i.width = w, i.height = h, i.depth = depth, i.layers = layers, i.levels = 1;
    i.format = format, i.target = target, i.samples = samples, i.linear = 1, i.stride = w * bpp;
    i.layer_size = (uint64_t)w * h * bpp * samples;
    i.size = i.layer_size * (depth > layers ? depth : layers);
    return i;
}
void copy_image(const CgImage &src, const CgImage &dst, CgRegion sr, CgRegion dr, int flags = 0) {
    CgRecCopyImage *c = r.put<CgRecCopyImage>(CG_REC_COPY_I2I);
    c->src = src, c->dst = dst, c->sv = whole(), c->dv = whole(), c->sr = sr, c->dr = dr, c->flags = flags;
}

// Copies between a 3D image and a 2D array (a LUT baked into layers, and back): each slice is a layer, the layered
// side's first layer the region's z. The same format copies; another format blits slice by slice
void copy_3d_layers_test() {
    memset(mem, 0, MEM_BYTES);
    const uint64_t VOL = 2 << 20, ARR = VOL + 0x10000, VOL2 = VOL + 0x20000, VOL3 = VOL + 0x30000, ARR16 = VOL + 0x40000;
    CgImage vol = lin_image(VOL, 8, 8, 4, 1, 2, 0x25, 4), arr = lin_image(ARR, 8, 8, 1, 4, 4, 0x25, 4);
    CgImage vol2 = lin_image(VOL2, 8, 8, 4, 1, 2, 0x25, 4), vol3 = lin_image(VOL3, 8, 8, 4, 1, 2, 0x25, 4);
    CgImage arr16 = lin_image(ARR16, 8, 8, 1, 4, 4, 0x29, 8);   // RGBA16F
    auto texel = [](uint32_t k) { return (uint32_t)(k * 40 + 10) | (uint32_t)(255 - k * 40) << 8 | k << 16 | 255u << 24; };
    for (uint32_t k = 0; k < 4; k++)
        for (uint32_t t = 0; t < 64; t++) {
            uint32_t a = texel(k), b = ((k & 1) ? 0xffu : 0) | ((k & 2) ? 0xff00u : 0) | 0xffff0000u;
            memcpy(mem + VOL + (k * 64 + t) * 4, &a, 4), memcpy(mem + VOL3 + (k * 64 + t) * 4, &b, 4);
        }
    dirty = 1;
    CgCore *c = make(0);
    r.start();
    copy_image(vol, arr, CgRegion{0, 0, 0, 8, 8, 4}, CgRegion{0, 0, 0, 8, 8, 4});      // the 4 slices to 4 layers
    copy_image(arr, vol2, CgRegion{0, 0, 1, 8, 8, 2}, CgRegion{0, 0, 2, 8, 8, 2});     // layers 1-2 to slices 2-3
    copy_image(vol3, arr16, CgRegion{0, 0, 0, 8, 8, 4}, CgRegion{0, 0, 0, 8, 8, 4});   // another format: blits
    submit(c);
    static uint32_t px[4 * 64];
    CgView vw = whole();
    CgRegion all = {0, 0, 0, 8, 8, 4};
    T_CHECK(cg_core_read_image(c, &arr, &vw, &all, (uint8_t *)px, 32, 256));
    int ok = 1;
    for (uint32_t k = 0; k < 4; k++) ok &= px[k * 64 + 9] == texel(k) && px[k * 64 + 63] == texel(k);
    if (!ok) printf("t_core_vk: copy_3d_layers: 3D -> array layers %08x %08x %08x %08x\n", px[9], px[64 + 9], px[128 + 9], px[192 + 9]);
    T_CHECK(ok);
    T_CHECK(cg_core_read_image(c, &vol2, &vw, &all, (uint8_t *)px, 32, 256));
    ok = px[9] == 0 && px[64 + 9] == 0 && px[128 + 9] == texel(1) && px[192 + 9] == texel(2);
    if (!ok) printf("t_core_vk: copy_3d_layers: array -> 3D slices %08x %08x %08x %08x\n", px[9], px[64 + 9], px[128 + 9], px[192 + 9]);
    T_CHECK(ok);
    static uint16_t h[4 * 64 * 4];
    T_CHECK(cg_core_read_image(c, &arr16, &vw, &all, (uint8_t *)h, 64, 512));
    ok = 1;
    for (uint32_t k = 0; k < 4; k++) {
        const uint16_t *q = h + (k * 64 + 9) * 4;
        ok &= q[0] == ((k & 1) ? 0x3c00 : 0) && q[1] == ((k & 2) ? 0x3c00 : 0) && q[2] == 0x3c00 && q[3] == 0x3c00;
        if (!ok) printf("t_core_vk: copy_3d_layers: blit slice %u: %04x %04x %04x %04x\n", k, q[0], q[1], q[2], q[3]);
    }
    T_CHECK(ok);
    printf("t_core_vk: copy_3d_layers: 3D <-> 2D array copies and blits by slice\n");
    cg_core_destroy(c);
}

// A multisampled colour target into single-sampled images of another format or size (the resolve wants both alike):
// into its sRGB twin (the bits as they are), a larger image (scaled) and a half-float one (converted)
void msaa_resolve_test() {
    memset(mem, 0, MEM_BYTES);
    dirty = 1;
    CgCore *c = make(0);
    CgImage ms;   // in no pool: GPU-only (a multisampled target's texels never come from the CPU)
    memset(&ms, 0, sizeof ms);
    ms.addr = 0x7fff00000000ull, ms.width = 16, ms.height = 16, ms.depth = 1, ms.layers = 1, ms.levels = 1;
    ms.format = 0x25, ms.target = 5, ms.samples = 4, ms.size = 16 * 16 * 4 * 4, ms.layer_size = ms.size;
    const uint64_t D0 = 2 << 20;
    CgImage srgb = lin_image(D0, 16, 16, 1, 1, 1, 0x38, 4), big = lin_image(D0 + 0x10000, 32, 32, 1, 1, 1, 0x25, 4);
    CgImage half = lin_image(D0 + 0x20000, 16, 16, 1, 1, 1, 0x29, 8);
    r.start();
    CgRecTargets *t = r.put<CgRecTargets>(CG_REC_TARGETS);
    t->ncolor = 1, t->has_color[0] = 1, t->color[0] = ms, t->color_view[0] = whole();
    CgRecClearColor *k = r.put<CgRecClearColor>(CG_REC_CLEAR_COLOR);
    k->slot = 0, k->mask = 0xf, k->c.f[0] = 0.2f, k->c.f[1] = 0.4f, k->c.f[2] = 0.6f, k->c.f[3] = 1.0f;
    r.put<CgRecBarrier>(CG_REC_BARRIER)->bits = 0xffffffffu;
    copy_image(ms, srgb, CgRegion{0, 0, 0, 16, 16, 1}, CgRegion{0, 0, 0, 16, 16, 1});
    copy_image(ms, big, CgRegion{0, 0, 0, 16, 16, 1}, CgRegion{0, 0, 0, 32, 32, 1}, 1);
    copy_image(ms, half, CgRegion{0, 0, 0, 16, 16, 1}, CgRegion{0, 0, 0, 16, 16, 1});
    submit(c);
    CgView vw = whole();
    static uint8_t px[32 * 32 * 4];
    CgRegion r16 = {0, 0, 0, 16, 16, 1}, r32 = {0, 0, 0, 32, 32, 1};
    const uint8_t want[4] = {51, 102, 153, 255};
    T_CHECK(cg_core_read_image(c, &srgb, &vw, &r16, px, 64, 1024));
    int ok = !memcmp(px + (5 * 16 + 7) * 4, want, 4) && !memcmp(px + (15 * 16 + 15) * 4, want, 4);
    if (!ok) printf("t_core_vk: msaa_resolve: into sRGB %u %u %u %u\n", px[28], px[29], px[30], px[31]);
    T_CHECK(ok);
    T_CHECK(cg_core_read_image(c, &big, &vw, &r32, px, 128, 4096));
    ok = !memcmp(px, want, 4) && !memcmp(px + (20 * 32 + 30) * 4, want, 4) && !memcmp(px + (31 * 32 + 31) * 4, want, 4);
    if (!ok) printf("t_core_vk: msaa_resolve: scaled %u %u %u %u\n", px[0], px[1], px[2], px[3]);
    T_CHECK(ok);
    static uint16_t hx[16 * 16 * 4];
    T_CHECK(cg_core_read_image(c, &half, &vw, &r16, (uint8_t *)hx, 128, 2048));
    const uint16_t *q = hx + (8 * 16 + 8) * 4;   // 0.2: 0x3266, 0.4: 0x3666, 0.6: 0x38cd (rounded either way)
    ok = q[0] >= 0x3265 && q[0] <= 0x3267 && q[1] >= 0x3665 && q[1] <= 0x3667 && q[2] >= 0x38cc && q[2] <= 0x38ce && q[3] == 0x3c00;
    if (!ok) printf("t_core_vk: msaa_resolve: into half floats %04x %04x %04x %04x\n", q[0], q[1], q[2], q[3]);
    T_CHECK(ok);
    printf("t_core_vk: msaa_resolve: 4x into sRGB, a 2x larger image and half floats\n");
    cg_core_destroy(c);
}

// Vertex input past the device's limits (CG_VK_MAX_VERTEX_INPUTS stands in for a device with 8 attributes and 8
// streams, as Metal-based drivers have 31): a draw whose attributes come from stream 9 is skipped (counted), never
// given to the device; the same draw from stream 1 draws
void vertex_limits_test(int pipelines) {
    const uint64_t VB = 3 << 20;
    struct V { float x, y, z, w; uint8_t c[4]; };
    const V vtx[3] = {{-1, -1, 0, 1, {0, 255, 0, 255}}, {3, -1, 0, 1, {0, 255, 0, 255}}, {-1, 3, 0, 1, {0, 255, 0, 255}}};
    memset(mem, 0, MEM_BYTES);
    memcpy(mem + VB, vtx, sizeof vtx);
    dirty = 1;
    set_env("CG_VK_MAX_VERTEX_INPUTS", "8");
    CgCoreConfig cfg;
    memset(&cfg, 0, sizeof cfg);
    cfg.device = CG_DEVICE_VULKAN, cfg.sync_pipelines = 1, cfg.pipelines = pipelines;
    CgCoreHost ch = {nullptr, written, quiet};
    const char *why = "";
    CgCore *c = cg_core_create(&cfg, &ch, &why);
    set_env("CG_VK_MAX_VERTEX_INPUTS", nullptr);
    T_CHECK(c != nullptr);
    if (!c) return;
    T_CHECK(cg_core_pool_add(c, A(0), MEM_BYTES, 1));
    Sph vh(CG_SHADER_VERTEX);
    vh.vtg_in(0), vh.vtg_in(1), vh.vtg_pos_out(), vh.vtg_out(0);
    Stage vs = make_stage(CG_SHADER_VERTEX, vh.b, {ald(0, 0x80, 4), ald(4, 0x90, 4), ast(0x70, 0, 4), ast(0x80, 4, 4)});
    Sph ph(CG_SHADER_FRAGMENT);
    ph.b[0x18] = 0x55, ph.b[0x48] |= 0xf;
    Stage fs = make_stage(CG_SHADER_FRAGMENT, ph.b, {ipa(0, 0x80), ipa(1, 0x84), ipa(2, 0x88), ipa(3, 0x8c)});
    CgStageCode sc[2] = {{CG_STAGE_VS, vs.ctl.data(), vs.code.data(), (uint32_t)vs.code.size(), (uint32_t)vs.ctl.size()},
                         {CG_STAGE_FS, fs.ctl.data(), fs.code.data(), (uint32_t)fs.code.size(), (uint32_t)fs.ctl.size()}};
    uint32_t prog = cg_core_program(c, sc, 2);
    static uint8_t px[64 * 64 * 4];
    for (uint32_t stream : {9u, 1u}) {
        r.start();
        targets();
        CgRecClearColor *k = r.put<CgRecClearColor>(CG_REC_CLEAR_COLOR);
        k->slot = 0, k->mask = 0xf, k->c.f[0] = 1.0f, k->c.f[3] = 1.0f;
        CgRecViewports *vp = r.put<CgRecViewports>(CG_REC_VIEWPORTS);
        vp->first = 0, vp->n = 1, vp->v[0][2] = 64, vp->v[0][3] = 64;
        CgRecVattr *va = r.put<CgRecVattr>(CG_REC_VATTR);
        va->first = 0, va->n = 2, va->a[0] = CgVattr{0x2e, 0, stream}, va->a[1] = CgVattr{0x25, 16, stream};
        CgRecVstream *vst = r.put<CgRecVstream>(CG_REC_VSTREAM);
        vst->first = 0, vst->n = 10, vst->stride[stream] = sizeof(V);
        CgRecVbuf *vb = r.put<CgRecVbuf>(CG_REC_VBUF);
        vb->first = 0, vb->n = 10, vb->r[stream] = CgRange{A(VB), sizeof vtx};
        CgRecProgram *pr = r.put<CgRecProgram>(CG_REC_PROGRAM);
        pr->program = prog, pr->stages = 1 | 2;
        CgRecDraw *d = r.put<CgRecDraw>(CG_REC_DRAW);
        d->prim = 4, d->count = 3, d->instances = 1;
        submit(c);
        CgCoreFrameStats last;
        cg_core_stats(c, &last, nullptr);
        T_EQ_U64(last.draws_skipped, stream >= 8 ? 1 : 0);
        CgImage im = image();
        CgView vw = whole();
        CgRegion rg = {0, 0, 0, 64, 64, 1};
        T_CHECK(cg_core_read_image(c, &im, &vw, &rg, px, 256, sizeof px));
        const uint8_t *p = px + (32 * 64 + 32) * 4;
        if (stream >= 8) T_CHECK(p[0] == 255 && p[1] == 0);   // (the clear only)
        else T_CHECK(p[0] == 0 && p[1] == 255);
    }
    printf("t_core_vk: vertex_limits%s: a draw from stream 9 of 8 skipped, from stream 1 drawn\n", pipelines ? " (pipelines)" : "");
    cg_core_destroy(c);
}

void lazy_pool_test() {
    memset(mem, 0, MEM_BYTES);
    dirty = 1;
    CgCoreConfig cfg;
    memset(&cfg, 0, sizeof cfg);
    cfg.device = CG_DEVICE_VULKAN, cfg.sync_pipelines = 1;
    CgCoreHost ch = {nullptr, written, quiet};
    const char *why = "";
    CgCore *c = cg_core_create(&cfg, &ch, &why);
    T_CHECK(c != nullptr);
    T_CHECK(cg_core_pool_add(c, A(0), MEM_BYTES, 1));
    const size_t PSZ = 256 * 1024;
#ifdef _WIN32
    uint8_t *tex_mem = (uint8_t *)_aligned_malloc(PSZ, 65536);
    uint8_t *vb_mem = (uint8_t *)_aligned_malloc(PSZ, 65536);
#else
    uint8_t *tex_mem = (uint8_t *)aligned_alloc(65536, PSZ);
    uint8_t *vb_mem = (uint8_t *)aligned_alloc(65536, PSZ);
#endif
    memset(tex_mem, 0, PSZ);
    memset(vb_mem, 0, PSZ);
    const uint64_t TA = (uint64_t)(uintptr_t)tex_mem;
    const uint64_t VA = (uint64_t)(uintptr_t)vb_mem;
    T_CHECK(cg_core_pool_add_flags(c, TA, PSZ, CG_POOL_CPU_VISIBLE | CG_POOL_TEXTURE_ONLY));
    T_CHECK(cg_core_pool_add_flags(c, VA, PSZ, CG_POOL_CPU_VISIBLE));

    // 1. Texture-only lazy pool: upload initial guest texels, overwrite in CPU RAM, and verify updated texels upload.
    CgImage tim = {};
    tim.addr = TA, tim.width = 64, tim.height = 64, tim.depth = 1, tim.levels = 1, tim.layers = 1;
    tim.format = 0x25, tim.target = 1, tim.linear = 1, tim.stride = 64 * 4, tim.size = 64 * 64 * 4, tim.layer_size = tim.size;
    CgView vw = whole();
    CgRegion rg = {0, 0, 0, 64, 64, 1};
    for (size_t k = 0; k < 64u * 64u; k++)
        tex_mem[k * 4 + 0] = 10, tex_mem[k * 4 + 1] = 200, tex_mem[k * 4 + 2] = 150, tex_mem[k * 4 + 3] = 255;
    cg_core_texture(c, 9, &tim, &vw);
    r.start();
    submit(c);
    static uint8_t px[64 * 64 * 4];
    T_CHECK(cg_core_read_image(c, &tim, &vw, &rg, px, 256, sizeof px));
    T_EQ_U64(px[0], 10);
    T_EQ_U64(px[1], 200);
    T_EQ_U64(px[2], 150);

    for (size_t k = 0; k < 64u * 64u; k++)
        tex_mem[k * 4 + 0] = 240, tex_mem[k * 4 + 1] = 30, tex_mem[k * 4 + 2] = 90, tex_mem[k * 4 + 3] = 255;
    cg_core_written(c, TA, 64 * 64 * 4);
    r.start();
    submit(c);
    T_CHECK(cg_core_read_image(c, &tim, &vw, &rg, px, 256, sizeof px));
    T_EQ_U64(px[0], 240);
    T_EQ_U64(px[1], 30);
    T_EQ_U64(px[2], 90);

    // 2. Lazy buffer pool: vb_mem survived the two batches above unbacked (keeping need_full=1). Populate vertices in it
    //    and draw inside an open render pass to force in-pass lazy materialization + initial guest upload.
    struct V { float x, y, z, w; uint8_t col[4]; };
    const V tri[3] = {{-1, -1, 0, 1, {80, 160, 240, 255}}, {3, -1, 0, 1, {80, 160, 240, 255}}, {-1, 3, 0, 1, {80, 160, 240, 255}}};
    memcpy(vb_mem, tri, sizeof tri);
    cg_core_written(c, VA, sizeof tri);   // (eager copies, CG_VK_LAZY_POOLS=0: the copy was made at pool_add)
    Sph vh(CG_SHADER_VERTEX);
    vh.vtg_in(0), vh.vtg_in(1), vh.vtg_pos_out(), vh.vtg_out(0);
    Stage vs = make_stage(CG_SHADER_VERTEX, vh.b, {ald(0, 0x80, 4), ald(4, 0x90, 4), ast(0x70, 0, 4), ast(0x80, 4, 4)});
    Sph ph(CG_SHADER_FRAGMENT);
    ph.b[0x18] = 0x55, ph.b[0x48] |= 0xf;
    Stage fs = make_stage(CG_SHADER_FRAGMENT, ph.b, {ipa(0, 0x80), ipa(1, 0x84), ipa(2, 0x88), ipa(3, 0x8c)});
    CgStageCode sc[2] = {{CG_STAGE_VS, vs.ctl.data(), vs.code.data(), (uint32_t)vs.code.size(), (uint32_t)vs.ctl.size()},
                         {CG_STAGE_FS, fs.ctl.data(), fs.code.data(), (uint32_t)fs.code.size(), (uint32_t)fs.ctl.size()}};
    uint32_t prog = cg_core_program(c, sc, 2);
    r.start();
    targets();
    CgRecClearColor *cl = r.put<CgRecClearColor>(CG_REC_CLEAR_COLOR);
    cl->slot = 0, cl->mask = 0xf, cl->c.f[3] = 1.0f;
    CgRecViewports *vp = r.put<CgRecViewports>(CG_REC_VIEWPORTS);
    vp->first = 0, vp->n = 1, vp->v[0][2] = 64, vp->v[0][3] = 64;
    CgRecVattr *va = r.put<CgRecVattr>(CG_REC_VATTR);
    va->first = 0, va->n = 2, va->a[0] = CgVattr{0x2e, 0, 0}, va->a[1] = CgVattr{0x25, 16, 0};
    CgRecVstream *vst = r.put<CgRecVstream>(CG_REC_VSTREAM);
    vst->first = 0, vst->n = 1, vst->stride[0] = sizeof(V);
    CgRecVbuf *vbr = r.put<CgRecVbuf>(CG_REC_VBUF);
    vbr->first = 0, vbr->n = 1, vbr->r[0] = CgRange{VA, sizeof tri};
    CgRecProgram *pr = r.put<CgRecProgram>(CG_REC_PROGRAM);
    pr->program = prog, pr->stages = 1 | 2;
    draw();
    submit(c);
    CgImage rt = image();
    T_CHECK(cg_core_read_image(c, &rt, &vw, &rg, px, 256, sizeof px));
    const uint8_t *mid = px + (32 * 64 + 32) * 4;
    T_EQ_U64(mid[0], 80);
    T_EQ_U64(mid[1], 160);
    T_EQ_U64(mid[2], 240);
    T_EQ_U64(mid[3], 255);

    // 3. Remove both the unbacked texture-only pool and the lazily-backed buffer pool cleanly.
    cg_core_pool_remove(c, TA);
    cg_core_pool_remove(c, VA);
    cg_core_destroy(c);
#ifdef _WIN32
    _aligned_free(tex_mem);
    _aligned_free(vb_mem);
#else
    free(tex_mem);
    free(vb_mem);
#endif
    printf("t_core_vk: lazy_pool: ok (texture-only dirty tracking + in-pass buffer materialization)\n");
}

// ---- stand-in pipelines (gfx/core/README.md, "Stand-in pipelines") and the prebuild ("Offline prebuild")

// A vertex stage reading its position (attribute 0) and colour (attribute 1, out as generic 0) and the flat pixel stage
// of the geometry test
uint32_t pull_program(CgCore *c) {
    Sph vh(CG_SHADER_VERTEX);
    vh.vtg_in(0), vh.vtg_in(1), vh.vtg_pos_out(), vh.vtg_out(0);
    Stage vs = make_stage(CG_SHADER_VERTEX, vh.b, {ald(0, 0x80, 4), ald(4, 0x90, 4), ast(0x70, 0, 4), ast(0x80, 4, 4)});
    Sph ph(CG_SHADER_FRAGMENT);
    ph.b[0x18] = 0x55, ph.b[0x48] |= 0xf;
    Stage fs = make_stage(CG_SHADER_FRAGMENT, ph.b, {ipa(0, 0x80), ipa(1, 0x84), ipa(2, 0x88), ipa(3, 0x8c)});
    CgStageCode sc[2] = {{CG_STAGE_VS, vs.ctl.data(), vs.code.data(), (uint32_t)vs.code.size(), (uint32_t)vs.ctl.size()},
                         {CG_STAGE_FS, fs.ctl.data(), fs.code.data(), (uint32_t)fs.code.size(), (uint32_t)fs.ctl.size()}};
    return cg_core_program(c, sc, 2);
}

// Two draws with two vertex layouts over the 64x64 target cleared blue: a triangle list over the left half from one
// interleaved stream (RGB32F position, its w the default 1; RGBA8 unorm colour at 12; stride 16) bound 4 bytes past an
// aligned address, each triangle its own colour; an indexed list over the right half (base vertex 6), two instances
// over each other, whose colour comes from a second stream per instance with divisor 2 and base instance 1: both read
// element 1 (element 2, a third colour, shows a divisor taken as 1)
const uint8_t kLeft[2][4] = {{255, 128, 64, 255}, {10, 200, 30, 255}}, kRight[4] = {40, 80, 160, 255};
enum PullMode { PULL_DIRECT, PULL_INDEXED_INDIRECT, PULL_ARRAYS_INDIRECT, PULL_INDIRECT_COUNT, PULL_ARRAYS_INDIRECT_COUNT };
void pull_scene(CgCore *c, uint32_t prog, PullMode mode = PULL_DIRECT) {
    const uint64_t VB = 3 << 20, IB = VB + 2048, IN = VB + 1024;
    struct V { float x, y, z; uint8_t c[4]; };
    V vtx[10] = {{-1, -1, 0, {}}, {0, -1, 0, {}}, {-1, 1, 0, {}}, {0, -1, 0, {}}, {0, 1, 0, {}}, {-1, 1, 0, {}},
                 {0, -1, 0, {}}, {1, -1, 0, {}}, {0, 1, 0, {}}, {1, 1, 0, {}}};
    for (int i = 0; i < 6; i++) memcpy(vtx[i].c, kLeft[i / 3], 4);
    for (int i = 6; i < 10; i++) memset(vtx[i].c, 0x7f, 4);   // (not read: the right half's colour is per instance)
    memcpy(mem + VB + 4, vtx, sizeof vtx);
    const uint8_t inst[3][4] = {{1, 2, 3, 4}, {kRight[0], kRight[1], kRight[2], kRight[3]}, {200, 10, 10, 255}};
    memcpy(mem + IN, inst, sizeof inst);
    const uint16_t idx[6] = {0, 1, 2, 1, 3, 2};
    memcpy(mem + IB, idx, sizeof idx);
    dirty = 1;
    r.start();
    targets();
    CgRecClearColor *k = r.put<CgRecClearColor>(CG_REC_CLEAR_COLOR);
    k->slot = 0, k->mask = 0xf, k->c.f[2] = 1.0f, k->c.f[3] = 1.0f;
    CgRecViewports *vp = r.put<CgRecViewports>(CG_REC_VIEWPORTS);
    vp->first = 0, vp->n = 1, vp->v[0][2] = 64, vp->v[0][3] = 64;
    CgRecProgram *pr = r.put<CgRecProgram>(CG_REC_PROGRAM);
    pr->program = prog, pr->stages = 1 | 2;
    CgRecVattr *va = r.put<CgRecVattr>(CG_REC_VATTR);
    va->first = 0, va->n = 2, va->a[0] = CgVattr{0x22, 0, 0}, va->a[1] = CgVattr{0x25, 12, 0};
    CgRecVstream *vst = r.put<CgRecVstream>(CG_REC_VSTREAM);
    vst->first = 0, vst->n = 2, vst->stride[0] = 16, vst->stride[1] = 4, vst->divisor[1] = 2;
    CgRecVbuf *vb = r.put<CgRecVbuf>(CG_REC_VBUF);
    vb->first = 0, vb->n = 2, vb->r[0] = CgRange{A(VB + 4), sizeof vtx}, vb->r[1] = CgRange{A(IN), sizeof inst};
    if (mode == PULL_ARRAYS_INDIRECT || mode == PULL_ARRAYS_INDIRECT_COUNT) {
        const uint64_t args = IB + 256, count = IB + 512;
        const VkDrawIndirectCommand commands[] = {{0, 1472790528, 0, 0}, {6, 1, 0, 0}, {3, 1, 2, 0}};
        CgRecUpdate *update = r.put<CgRecUpdate>(CG_REC_UPDATE, sizeof commands);
        update->dst = A(args), update->size = sizeof commands;
        memcpy(update + 1, commands, sizeof commands);
        if (mode == PULL_ARRAYS_INDIRECT_COUNT) {
            *r.put<CgRecFillBuf>(CG_REC_FILL_BUF) = {A(count), 4, 2, 0};
            *r.put<CgRecDrawIndirect>(CG_REC_DRAW_INDIRECT) = {4, -1, 3, 0, 0, A(args), A(count)};
        } else {
            for (uint32_t i = 0; i < 2; ++i)
                *r.put<CgRecDrawIndirect>(CG_REC_DRAW_INDIRECT) = {4, -1, 1, 0, 0, A(args + i * sizeof commands[0]), 0};
        }
    } else {
        CgRecDraw *d = r.put<CgRecDraw>(CG_REC_DRAW);
        d->prim = 4, d->first = 0, d->count = 6, d->instances = 1;
    }
    va = r.put<CgRecVattr>(CG_REC_VATTR);
    va->first = 1, va->n = 1, va->a[0] = CgVattr{0x25, 0, 1};
    if (mode == PULL_INDEXED_INDIRECT) {
        const uint64_t args = IB + 256;
        const VkDrawIndexedIndirectCommand commands[] = {{0, 1472790528, 15, 1048576, 0}, {6, 2, 0, 6, 0}};
        // Base instance zero with the binding advanced one element is the same as the direct draw below.
        CgRecVbuf *instances = r.put<CgRecVbuf>(CG_REC_VBUF);
        instances->first = 1, instances->n = 1, instances->r[0] = {A(IN + 4), sizeof inst - 4};
        CgRecUpdate *upload = r.put<CgRecUpdate>(CG_REC_UPDATE, sizeof commands);
        upload->dst = A(args), upload->size = sizeof commands;
        memcpy(upload + 1, commands, sizeof commands);
        for (uint32_t i = 0; i < 2; i++) {
            auto *idx = r.put<CgRecDrawIdxInd>(CG_REC_DRAW_IDX_IND);
            *idx = {4, 1, A(IB), A(args + i * sizeof commands[0])};
        }
    } else if (mode == PULL_INDIRECT_COUNT) {
        const uint64_t args = IB + 260, count = IB + 512;
        struct Padded { VkDrawIndexedIndirectCommand cmd; uint32_t pad[3]; };
        const Padded commands[] = {{{0, 1472790528, 15, 1048576, 0}, {}}, {{6, 2, 0, 6, 0}, {}},
                                   {{6, 1, 0, 0, 0}, {}}};
        CgRecVbuf *instances = r.put<CgRecVbuf>(CG_REC_VBUF);
        instances->first = 1, instances->n = 1, instances->r[0] = {A(IN + 4), sizeof inst - 4};
        CgRecUpdate *upload = r.put<CgRecUpdate>(CG_REC_UPDATE, sizeof commands);
        upload->dst = A(args), upload->size = sizeof commands;
        memcpy(upload + 1, commands, sizeof commands);
        *r.put<CgRecFillBuf>(CG_REC_FILL_BUF) = {A(count), 4, 2, 0};
        *r.put<CgRecDrawIndirect>(CG_REC_DRAW_INDIRECT) = {4, 1, 3, sizeof(Padded), A(IB), A(args), A(count)};
    } else {
        CgRecDrawIdx *di = r.put<CgRecDrawIdx>(CG_REC_DRAW_IDX);
        di->prim = 4, di->index_type = 1, di->count = 6, di->base_vertex = 6, di->base_instance = 1, di->instances = 2;
        di->ibuf = A(IB);
    }
    submit(c);
}

CgCore *pull_core(int pipelines, int only, int sync, const char *cache,
                  CgPrebuildMode prebuild = CG_PREBUILD_DEFAULT, uint64_t until_ms = 0, bool collect_manifest = true,
                  bool collect_draws = true) {
    CgCoreConfig cfg;
    memset(&cfg, 0, sizeof cfg);
    cfg.device = CG_DEVICE_VULKAN, cfg.sync_pipelines = sync, cfg.pipelines = pipelines, cfg.standin_only = only;
    cfg.cache_dir = cache;
    cfg.no_manifest = !collect_manifest;
    cfg.no_draw_manifest = !collect_draws;
    cfg.prebuild = prebuild, cfg.prebuild_until_ms = until_ms;
    CgCoreHost hst = {nullptr, written, quiet};
    const char *why = "";
    CgCore *c = cg_core_create(&cfg, &hst, &why);
    if (c) cg_core_pool_add(c, A(0), MEM_BYTES, 1);
    return c;
}

// The scene through a core; its picture and the frame's counters
int pull_run(CgCore *c, uint8_t *px, CgCoreFrameStats *st, PullMode mode = PULL_DIRECT) {
    memset(mem, 0, MEM_BYTES);
    dirty = 1;
    pull_scene(c, pull_program(c), mode);
    cg_core_stats(c, st, nullptr);
    CgImage i = image();
    CgView v = whole();
    CgRegion rg = {0, 0, 0, 64, 64, 1};
    return cg_core_read_image(c, &i, &v, &rg, px, 256, 64 * 256);
}

static std::atomic<uint32_t> raw_indirect_draws;
static VKAPI_ATTR void VKAPI_CALL observe_raw_indirect(VkCommandBuffer, VkBuffer, VkDeviceSize, uint32_t, uint32_t) {
    raw_indirect_draws++;
}
void indirect_zero_index_test() {
    CgCore *c = pull_core(0, 0, 1, nullptr);
    if (!c) return;
    CgCoreVulkan backend{};
    if (cg_core_vulkan(c, &backend)) {
        const auto physical = (VkPhysicalDevice)backend.physical_device;
        VkPhysicalDeviceProperties props{};
        cg::vkGetPhysicalDeviceProperties(physical, &props);
        VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
        VkPhysicalDeviceFeatures2 f{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f12};
        cg::vkGetPhysicalDeviceFeatures2(physical, &f);
        uint8_t direct[64 * 256], indirect[64 * 256];
        CgCoreFrameStats st{};
        T_CHECK(pull_run(c, direct, &st));
        T_CHECK(pull_run(c, indirect, &st, PULL_ARRAYS_INDIRECT));
        T_EQ_U64(memcmp(direct, indirect, sizeof direct), 0);
        if (f.features.multiDrawIndirect)
            for (PullMode mode : {PULL_INDIRECT_COUNT, PULL_ARRAYS_INDIRECT_COUNT}) {
                T_CHECK(pull_run(c, indirect, &st, mode));
                T_EQ_U64(memcmp(direct, indirect, sizeof direct), 0);
                T_EQ_U64(st.draws_skipped, 0);
            }
        if (f12.drawIndirectCount && props.limits.maxDrawIndirectCount == UINT32_MAX) {
            const auto draw = cg::vkCmdDrawIndexedIndirect;
            raw_indirect_draws = 0;
            cg::vkCmdDrawIndexedIndirect = observe_raw_indirect;
            const int ok = pull_run(c, indirect, &st, PULL_INDEXED_INDIRECT);
            cg::vkCmdDrawIndexedIndirect = draw;
            T_CHECK(ok);
            T_EQ_U64(raw_indirect_draws.load(), 0);
            T_EQ_U64(memcmp(direct, indirect, sizeof direct), 0);
            printf("t_core_vk: zero-index indirect draw preserves the target with a large instance count\n");
        }
    }
    cg_core_destroy(c);
}

int near(const uint8_t *a, const uint8_t *b) {   // equal, or 1 apart (unorm conversions: gfx/shader/README.md)
    for (int ch = 0; ch < 4; ch++)
        if (a[ch] != b[ch] && a[ch] + 1 != b[ch] && a[ch] != b[ch] + 1) return 0;
    return 1;
}

// Stand-ins against the real pipelines: the same picture (within the drivers' 1-ulp fetches), every draw made
void standin_tests(int pipelines) {
    static uint8_t real[64 * 256], pull[64 * 256];
    CgCoreFrameStats sr, sp;
    CgCore *c = pull_core(pipelines, 0, 1, nullptr);
    if (!c) return;
    int ok = pull_run(c, real, &sr);
    cg_core_destroy(c);
    c = pull_core(pipelines, 1, 1, nullptr);
    ok &= pull_run(c, pull, &sp);
    cg_core_destroy(c);
    T_CHECK(ok);
    T_EQ_U64(sr.draws_skipped, 0);
    T_EQ_U64(sr.standin_draws, 0);
    T_EQ_U64(sp.draws_skipped, 0);
    if (!sp.standin_draws) {   // (shader objects without pipelines asked for, or no shaderDrawParameters)
        printf("t_core_vk: stand-ins: none on this device%s\n", pipelines ? "" : " (shader objects)");
        return;
    }
    T_EQ_U64(sp.standin_draws, 2);
    int same = 1, diff = 0;
    for (int y = 0; y < 64; y++)
        for (int x = 0; x < 64; x++) {
            const uint8_t *a = real + y * 256 + x * 4, *b = pull + y * 256 + x * 4;
            same &= near(a, b), diff += memcmp(a, b, 4) != 0;
        }
    T_CHECK(same);
    // and both are the scene: left half's two triangles, the right half the second instance's colour
    const uint8_t *tl = pull + 50 * 256 + 4 * 4, *br = pull + 10 * 256 + 28 * 4, *rh = pull + 32 * 256 + 48 * 4;
    int left = (near(tl, kLeft[0]) || near(tl, kLeft[1])) && (near(br, kLeft[0]) || near(br, kLeft[1])) && memcmp(tl, br, 4);
    T_CHECK(left);
    T_CHECK(near(rh, kRight));
    if (!left || !near(rh, kRight))
        printf("t_core_vk: stand-ins: %d %d %d %d / %d %d %d %d / %d %d %d %d\n", tl[0], tl[1], tl[2], tl[3], br[0], br[1],
               br[2], br[3], rh[0], rh[1], rh[2], rh[3]);
    printf("t_core_vk: stand-ins%s: 2 draws, the picture the real pipelines draw (%d of 4096 texels 1 apart)\n",
           pipelines ? " (pipelines asked for)" : "", diff);
}

// The prebuild: a run records its manifest; a prebuild from it into a fresh cache dir builds its programs and
// pipelines; a second prebuild from that cache dir finds every pipeline in the driver's cache (nothing compiled, the
// cache file the same size) and a run drawing from that cache dir draws the same picture
int64_t size_of(const std::string &path) { return plat_file_size(path.c_str()); }
// The cache folders' names: the process id alone is reused (often on Windows), and a folder an earlier run left behind
// would hand this run its caches (the ASTC transcode found where a miss is checked)
unsigned long long run_id() {
    static unsigned long long id = plat_now_ns();
    return id;
}

PFN_vkGetShaderBinaryDataEXT get_shader_binary;
VKAPI_ATTR VkResult VKAPI_CALL check_shader_binary_output(VkDevice dev, VkShaderEXT shader, size_t *size, void *data) {
    if (data) T_CHECK((uintptr_t(data) & 15) == 0);
    return get_shader_binary(dev, shader, size, data);
}

PFN_vkCreateShadersEXT create_shaders;
VKAPI_ATTR VkResult VKAPI_CALL check_shader_binary_input(VkDevice dev, uint32_t count, const VkShaderCreateInfoEXT *info,
                                                        const VkAllocationCallbacks *alloc, VkShaderEXT *shaders) {
    for (uint32_t i = 0; i < count; i++)
        if (info[i].codeType == VK_SHADER_CODE_TYPE_BINARY_EXT) T_CHECK((uintptr_t(info[i].pCode) & 15) == 0);
    return create_shaders(dev, count, info, alloc, shaders);
}

void prebuild_tests(int pipelines) {
    CgCoreConfig invalid{};
    invalid.prebuild = CG_PREBUILD_OPENING;
    const char *why = nullptr;
    CgCore *rejected = cg_core_create(&invalid, nullptr, &why);
    T_CHECK(!rejected && why && strstr(why, "cutoff"));
    cg_core_destroy(rejected);

    char base[256];
    snprintf(base, sizeof base, "%s/t_core_vk_prebuild_%d_%llx_%d", getenv("TMPDIR") ? getenv("TMPDIR") : "/tmp",
             (int)getpid(), run_id(), pipelines);
    std::string run = std::string(base) + "/run", pre = std::string(base) + "/pre";
    static uint8_t first[64 * 256], last[64 * 256];
    CgCoreFrameStats st;
    CgCore *c = pull_core(pipelines, 0, 1, run.c_str());
    if (!c) return;
    T_CHECK(pull_run(c, first, &st));
    std::string id = cg_core_device_id(c);
    cg_core_destroy(c);
    cg::ManifestData md;
    T_EQ_U64(cg::manifest_read((run + "/manifest.txt").c_str(), &md), 1);
    T_EQ_U64(md.programs.size(), 1);
    T_EQ_U64(md.draws.size(), 2);   // the two vertex layouts
    CgCorePrebuildStats p1{}, p2{};
    auto wait_for_prebuild = [](CgCore *core) {
        CgCorePrebuildStats stats{};
        for (int i = 0; i < 10000; i++) {
            cg_core_prebuild_stats(core, &stats);
            if (stats.done) break;
            plat_sleep_ms(1);
        }
        return stats;
    };
    // Replay a mixed manifest, including recovery after an interrupted parallel run.
    const std::string multi = std::string(base) + "/parallel", source = run + "/manifest.txt";
    const char *input = source.c_str();
    T_EQ_U64(cg::manifest_merge(multi.c_str(), &input, 1, nullptr), 3);
    cg::ProgramsConfig cfg{};
    cfg.manifest = cg::manifest_open(multi.c_str(), nullptr);
    auto *ps = cg::programs_new(cfg);
    for (int i = 1; i <= 8; ++i) {
        auto cs = make_compute({mov_int(0, i)}, 0);
        const auto code = code_of(CG_STAGE_CS, cs);
        T_CHECK(cg::programs_prebuild(ps, &code, 1, 0, i, false));
    }
    cg::programs_free(ps);
    cg::manifest_close(cfg.manifest);
    const std::string marker = multi + "/prebuild-parallel-" + id + ".txt";
    const char *workers = getenv("CG_CORE_PROGRAM_WORKERS");
    const std::string saved = workers ? workers : "";
    plat_setenv("CG_CORE_PROGRAM_WORKERS", "2");
    for (int pass = 0; pass < 3; ++pass) {
        if (pass == 1) T_CHECK(plat_file_write(marker.c_str(), "1", 1));
        if (pass == 2) plat_setenv("CG_VK_PREBUILD_RESIDENCY", "1");
        c = pull_core(pipelines, 0, 0, multi.c_str(), CG_PREBUILD_DEFAULT, 0, false);
        T_CHECK(c != nullptr);
        if (!c) break;
        const auto stats = wait_for_prebuild(c);
        T_CHECK(stats.done && stats.programs_built == 9 && stats.draws == 2);
        T_CHECK(!stats.programs_failed && !stats.programs_faulted && !plat_file_exists(marker.c_str()));
        cg_core_destroy(c);
    }
    plat_setenv("CG_VK_PREBUILD_RESIDENCY", "0");
    plat_setenv("CG_CORE_PROGRAM_WORKERS", saved.c_str());
    c = pull_core(pipelines, 0, 1, run.c_str(), CG_PREBUILD_DEFAULT, 0, false);
    T_CHECK(c != nullptr);
    if (c) {
        const auto stats = wait_for_prebuild(c);
        T_CHECK(stats.done && stats.programs_built == 1 && stats.draws == 2);
        cg_core_destroy(c);
    }
    // A fresh programs-only run seeds the next startup without collecting a draw key.
    const std::string programs = std::string(base) + "/programs";
    for (int pass = 0; pass < 2; ++pass) {
        c = pull_core(pipelines, 0, 1, programs.c_str(), CG_PREBUILD_DEFAULT, 0, true, false);
        T_CHECK(c != nullptr);
        if (!c) break;
        if (pass) {
            const auto stats = wait_for_prebuild(c);
            T_CHECK(stats.done && stats.programs_built == 1 && !stats.draws);
        }
        T_CHECK(pull_run(c, last, &st));
        T_CHECK(!memcmp(first, last, sizeof first));
        cg_core_destroy(c);
        cg::ManifestData recorded;
        T_EQ_U64(cg::manifest_read((programs + "/manifest.txt").c_str(), &recorded), 1);
        T_CHECK(recorded.programs.size() == 1 && recorded.draws.empty());
    }
    // Existing draw states still replay, without being copied to a programs-only destination.
    c = pull_core(pipelines, 0, 1, programs.c_str(), CG_PREBUILD_OFF, 0, true, false);
    T_CHECK(c != nullptr);
    if (c) {
        CgCorePrebuildStats stats{};
        T_CHECK(cg_core_prebuild(c, (run + "/manifest.txt").c_str(), 1, &stats));
        T_CHECK(stats.done && stats.draws == 2);
        cg_core_destroy(c);
        cg::ManifestData recorded;
        T_EQ_U64(cg::manifest_read((programs + "/manifest.txt").c_str(), &recorded), 1);
        T_CHECK(recorded.programs.size() == 1 && recorded.draws.empty());
    }
    // Add an untimed legacy state. The background opening replay uses only the two observed layouts.
    if (md.draws.size() == 2 && md.programs.size() == 1) {
        std::string opening = std::string(base) + "/opening", source = run + "/manifest.txt";
        const char *input = source.c_str();
        T_CHECK(cg::manifest_merge(opening.c_str(), &input, 1, nullptr) == 3);
        cg::DrawKey legacy = md.draws[0].k;
        legacy.prim = 99;
        cg::Manifest *manifest = cg::manifest_open(opening.c_str(), nullptr);
        cg::manifest_import_draw(manifest, md.programs[0].hash, legacy, UINT64_MAX);
        cg::manifest_close(manifest);
        c = pull_core(pipelines, 0, 1, opening.c_str(), CG_PREBUILD_OPENING, UINT64_MAX);
        T_CHECK(c != nullptr);
        if (c) {
            const auto stats = wait_for_prebuild(c);
            T_CHECK(stats.done && stats.programs_built == 1 && stats.draws == 2);
            T_CHECK(pull_run(c, last, &st));
            T_CHECK(memcmp(first, last, sizeof first) == 0);
            cg_core_destroy(c);
        }
    }
    c = pull_core(pipelines, 0, 0, pre.c_str(), CG_PREBUILD_OFF);
    get_shader_binary = cg::vkGetShaderBinaryDataEXT;
    if (get_shader_binary) cg::vkGetShaderBinaryDataEXT = check_shader_binary_output;
    T_CHECK(cg_core_prebuild(c, (run + "/manifest.txt").c_str(), 1, &p1));
    cg::vkGetShaderBinaryDataEXT = get_shader_binary;
    cg_core_destroy(c);
    T_EQ_U64(p1.programs_built, 1);
    T_EQ_U64(p1.programs_failed + p1.programs_missing + p1.programs_faulted, 0);
    if (p1.skipped == 2) {   // shader objects: no pipelines; their binaries kept, and taken by the second prebuild
        T_CHECK(p1.objects_compiled > 0);
        c = pull_core(pipelines, 0, 0, pre.c_str(), CG_PREBUILD_OFF);
        create_shaders = cg::vkCreateShadersEXT;
        cg::vkCreateShadersEXT = check_shader_binary_input;
        T_CHECK(cg_core_prebuild(c, (pre + "/manifest.txt").c_str(), 1, &p2));
        cg::vkCreateShadersEXT = create_shaders;
        cg_core_destroy(c);
        T_EQ_U64(p2.objects_compiled, 0);
        T_EQ_U64(p2.objects_cached, p1.objects_compiled);
        c = pull_core(pipelines, 0, 1, pre.c_str());
        T_CHECK(pull_run(c, last, &st));
        cg_core_destroy(c);
        T_CHECK(memcmp(first, last, sizeof first) == 0);
        printf("t_core_vk: prebuild: 1 program (shader objects: %llu stages compiled, then all from the kept binaries)\n",
               (unsigned long long)p1.objects_compiled);
        return;
    }
    // one pipeline per vertex layout where the layout is in the key, one for both where it is dynamic (lavapipe)
    T_CHECK(p1.pipelines_built == 1 || p1.pipelines_built == 2);
    T_EQ_U64(p1.pipelines_failed, 0);
    std::string bin = pre + "/pipelines-" + id + ".bin";
    int64_t blob = size_of(bin);
    c = pull_core(pipelines, 0, 0, pre.c_str(), CG_PREBUILD_OFF);
    T_CHECK(cg_core_prebuild(c, (pre + "/manifest.txt").c_str(), 1, &p2));   // (its own manifest: the same lines)
    cg_core_destroy(c);
    T_EQ_U64(p2.pipelines_built, p1.pipelines_built);
    T_EQ_U64(p2.standins_built, p1.standins_built);
    // A driver whose cache keeps pipelines (more than Vulkan's 32-byte header: MoltenVK and lavapipe keep none) finds
    // them all, compiling nothing where it says so, and the cache file does not grow (KosmicKrisp writes an entry it
    // loaded a few bytes shorter than the one it compiled: smaller is fine)
    int keeps = blob > 32, feedback = p2.pipelines_cached + p2.pipelines_compiled == p2.pipelines_built;
    if (keeps && feedback) T_EQ_U64(p2.pipelines_compiled, 0);
    if (keeps) T_CHECK(size_of(bin) <= blob);
    c = pull_core(pipelines, 0, 1, pre.c_str());
    T_CHECK(pull_run(c, last, &st));
    cg_core_destroy(c);
    T_CHECK(memcmp(first, last, sizeof first) == 0);
    printf("t_core_vk: prebuild: 1 program, %llu pipelines and %llu stand-ins built; again from its cache: %s, %lld bytes\n",
           (unsigned long long)p1.pipelines_built, (unsigned long long)p1.standins_built,
           !keeps ? "the driver's cache keeps no pipelines" : feedback ? "0 compiled" : "the driver does not say what it compiled",
           (long long)blob);
}

// The residency default follows the memory mode: on for IMPORT (unified memory), off for MIRROR; the variable forces it.
static void residency_default_test() {
    CgCoreConfig cfg{};
    cfg.cache_dir = "/nonexistent-cache";
    plat_setenv("CG_VK_PREBUILD_RESIDENCY", "");
    T_CHECK(cg::residency_enabled(cfg, CG_MEM_IMPORT));
    T_CHECK(!cg::residency_enabled(cfg, CG_MEM_MIRROR));
    auto vk = std::make_unique<cg::Vk>();
    vk->cfg = &cfg;
    vk->mem_mode = CG_MEM_MIRROR;
    T_CHECK(cg::vk_pipeline_store_enabled(vk.get()));
    cfg.no_object_cache = 1;
    T_CHECK(!cg::vk_pipeline_store_enabled(vk.get()));
    cfg.no_object_cache = 0;
    vk->pipe_mode = 1;
    T_CHECK(!cg::vk_pipeline_store_enabled(vk.get()));
    vk->mem_mode = CG_MEM_IMPORT;
    T_CHECK(cg::vk_pipeline_store_enabled(vk.get()));
    plat_setenv("CG_VK_PREBUILD_RESIDENCY", "1");
    T_CHECK(cg::residency_enabled(cfg, CG_MEM_MIRROR));
    plat_setenv("CG_VK_PREBUILD_RESIDENCY", "0");
    T_CHECK(!cg::residency_enabled(cfg, CG_MEM_IMPORT));
    plat_setenv("CG_VK_PREBUILD_RESIDENCY", "");
    cfg.cache_dir = nullptr;
    T_CHECK(!cg::residency_enabled(cfg, CG_MEM_IMPORT));
    vk->pipe_mode = 0;
    T_CHECK(!cg::vk_pipeline_store_enabled(vk.get()));
}

void residency_tests(int pipelines) {
    residency_default_test();
    char path[256];
    snprintf(path, sizeof path, "%s/t_core_vk_residency_%d_%llx_%d", getenv("TMPDIR") ? getenv("TMPDIR") : "/tmp",
             (int)getpid(), run_id(), pipelines);
    const std::string source = std::string(path) + "/source", cache = std::string(path) + "/cache";
    static uint8_t expected[64 * 256], recreated[64 * 256];
    CgCoreFrameStats frame{};
    plat_setenv("CG_VK_PREBUILD_RESIDENCY", "0");
    CgCore *c = pull_core(pipelines, 0, 1, source.c_str(), CG_PREBUILD_OFF);
    if (!c) {
        plat_setenv("CG_VK_PREBUILD_RESIDENCY", "1");
        return;
    }
    T_CHECK(pull_run(c, expected, &frame));
    const std::string device = cg_core_device_id(c);
    cg_core_destroy(c);

    plat_setenv("CG_VK_PREBUILD_RESIDENCY", "1");
    plat_setenv("CG_VK_HISTORY_HEADROOM_MB", "0");
    c = pull_core(pipelines, 0, 0, cache.c_str(), CG_PREBUILD_OFF, 0, false);
    T_CHECK(c != nullptr);
    if (c) {
        CgCorePrebuildStats cold{};
        T_CHECK(cg_core_prebuild(c, (source + "/manifest.txt").c_str(), 1, &cold));
        T_EQ_U64(cold.programs_built, 1);
        T_EQ_U64(cold.pipelines_failed + cold.programs_failed, 0);
        cg_core_present(c, nullptr, nullptr);
        cg_core_stats(c, &frame, nullptr);
        T_EQ_U64(frame.pipelines_ready, 0);
        T_CHECK(pull_run(c, recreated, &frame));
        T_CHECK(memcmp(expected, recreated, sizeof expected) == 0);
        cg_core_destroy(c);
    }
    cg::ManifestData observed;
    const std::string used = cache + "/pipeline-use-v1-" + device + ".txt";
    T_EQ_U64(cg::manifest_read(used.c_str(), &observed), 1);
    T_EQ_U64(observed.programs.size(), 1);
    T_EQ_U64(observed.draws.size(), 2);
    c = pull_core(pipelines, 0, 1, cache.c_str(), CG_PREBUILD_OFF, 0, false);
    T_CHECK(c != nullptr);
    if (c) {
        CgCorePrebuildStats warm{};
        T_CHECK(cg_core_prebuild(c, (cache + "/manifest.txt").c_str(), 1, &warm));   // only the usage manifest exists
        T_EQ_U64(warm.programs_built, 1);
        cg_core_present(c, nullptr, nullptr);
        cg_core_stats(c, &frame, nullptr);
        T_EQ_U64(frame.pipelines_ready, 1);
        T_CHECK(pull_run(c, recreated, &frame));
        T_CHECK(memcmp(expected, recreated, sizeof expected) == 0);
        cg_core_destroy(c);
    }
    plat_setenv("CG_VK_HISTORY_HEADROOM_MB", "4294967294");
    c = pull_core(pipelines, 0, 0, cache.c_str(), CG_PREBUILD_OFF, 0, false);
    T_CHECK(c != nullptr);
    if (c) {
        T_CHECK(cg_core_prebuild(c, (cache + "/manifest.txt").c_str(), 1, nullptr));
        cg_core_present(c, nullptr, nullptr);
        cg_core_stats(c, &frame, nullptr);
        T_EQ_U64(frame.pipelines_ready, 0);
        T_CHECK(pull_run(c, recreated, &frame));
        T_CHECK(memcmp(expected, recreated, sizeof expected) == 0);
        cg_core_destroy(c);
    }
    plat_setenv("CG_VK_PREBUILD_RESIDENCY", "");
    plat_setenv("CG_VK_HISTORY_HEADROOM_MB", "");
}

// ---- memory modes (gfx/core/README.md, "Memory")

// The AUTO rule as the README states it, from the device the core made: unified memory (an integrated GPU, or a single
// device-local heap with a host-visible coherent type) and an import (host pointers, or placed maps on macOS)
int device_ext(CgCore *c, const char *name) {
    CgCoreVulkan vk;
    if (!cg_core_vulkan(c, &vk)) return 0;
    auto gipa = (PFN_vkGetInstanceProcAddr)vk.get_instance_proc_addr;
    auto exts = (PFN_vkEnumerateDeviceExtensionProperties)gipa((VkInstance)vk.instance, "vkEnumerateDeviceExtensionProperties");
    uint32_t n = 0;
    exts((VkPhysicalDevice)vk.physical_device, nullptr, &n, nullptr);
    std::vector<VkExtensionProperties> ex(n);
    exts((VkPhysicalDevice)vk.physical_device, nullptr, &n, ex.data());
    for (const auto &e : ex)
        if (!strcmp(e.extensionName, name)) return 1;
    return 0;
}

int auto_expect_import(CgCore *c) {
    CgCoreVulkan vk;
    if (!cg_core_vulkan(c, &vk)) return 0;
    auto gipa = (PFN_vkGetInstanceProcAddr)vk.get_instance_proc_addr;
    VkInstance inst = (VkInstance)vk.instance;
    VkPhysicalDevice pd = (VkPhysicalDevice)vk.physical_device;
    auto props = (PFN_vkGetPhysicalDeviceProperties)gipa(inst, "vkGetPhysicalDeviceProperties");
    auto memp = (PFN_vkGetPhysicalDeviceMemoryProperties)gipa(inst, "vkGetPhysicalDeviceMemoryProperties");
    VkPhysicalDeviceProperties p;
    VkPhysicalDeviceMemoryProperties mp;
    props(pd, &p), memp(pd, &mp);
    int unified = p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;
    if (mp.memoryHeapCount == 1 && (mp.memoryHeaps[0].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT))
        for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
            if ((mp.memoryTypes[i].propertyFlags & 7) == 7) unified = 1;   // device-local, host-visible, host-coherent
    int can = device_ext(c, "VK_EXT_external_memory_host");
#ifdef __APPLE__
    can |= device_ext(c, "VK_EXT_map_memory_placed");
#endif
    return unified && can;
}

CgCore *make_mem(CgMemMode mode, int no_placed, uint64_t (*wr)(void *, uint64_t, uint64_t, uint64_t *, uint64_t),
                 bool journal = false) {
    CgCoreConfig cfg;
    memset(&cfg, 0, sizeof cfg);
    cfg.device = CG_DEVICE_VULKAN, cfg.mem_mode = mode, cfg.mem_no_placed = no_placed;
    CgCoreHost h = {nullptr, wr, quiet};
    if (journal) h.mirror_tracking = [](void *, uint64_t, uint64_t) { return 1; };
    const char *why = "";
    return cg_core_create(&cfg, &h, &why);
}

// The host's write watch over platform memory (plat_mem_reserve with watch): what a game's pools are in
uint64_t watched_written(void *user, uint64_t addr, uint64_t size, uint64_t *pages, uint64_t max) {
    (void)user;
    return plat_mem_written(addr, size, pages, max, 1);
}
// every written page of [a, a + n) reset (armed again), none reported
void watch_drain(uint64_t a, uint64_t n) {
    static uint64_t pg[4096];
    while (plat_mem_written(a, n, pg, 4096, 1) == 4096) {}
}

// The image (linear RGBA8, 64x64) at base + IMG_OFF copied by the GPU into a second one at base + IMG_OFF + 64 KiB:
// the first is uploaded from its storage when its pages were written
void image_to_image(uint8_t *base) {
    r.start();
    CgRecCopyImage *ci = r.put<CgRecCopyImage>(CG_REC_COPY_I2I);
    ci->src = image(), ci->src.addr = (uint64_t)(uintptr_t)base + IMG_OFF;
    ci->dst = ci->src, ci->dst.addr += 64 << 10;
    ci->sv = ci->dv = whole(), ci->sr = ci->dr = CgRegion{0, 0, 0, 64, 64, 1};
}

// CPU write -> GPU read -> GPU write -> CPU read through one pool at base: the CPU writes a pattern, the GPU copies it
// (and fills bytes) within the pool; after the fence the CPU sees what the GPU wrote (IMPORT: in the guest pages
// themselves; MIRROR: read back from the device's copy into them). Then an image over CPU-written pages: the
// write tracking uploads its texels again in both modes. Returns 1 when the GPU's writes reached the guest pages.
int round_trip(CgCore *c, uint8_t *base, int *upload_seen) {
    for (int i = 0; i < 256; i++) base[8192 + i] = (uint8_t)(i * 7 + 1);
    memset(base + 16384, 0, 512);
    dirty = 1;
    r.start();
    CgRecCopyBuf *cp = r.put<CgRecCopyBuf>(CG_REC_COPY_BUF);
    cp->src = (uint64_t)(uintptr_t)base + 8192, cp->dst = (uint64_t)(uintptr_t)base + 16384, cp->size = 256;
    CgRecFillBuf *f = r.put<CgRecFillBuf>(CG_REC_FILL_BUF);
    f->dst = (uint64_t)(uintptr_t)base + 16384 + 256, f->size = 256, f->value = 0x5a5a5a5a;
    submit(c);
    CgCoreFrameStats last;
    cg_core_stats(c, &last, nullptr);
    *upload_seen = last.upload_bytes > 0;
    int gpu_wrote = 1;
    for (int i = 0; i < 256; i++) gpu_wrote &= base[16384 + i] == (uint8_t)(i * 7 + 1) && base[16384 + 256 + i] == 0x5a;
    // the image's texels: two values in turn, each copied by the GPU into a second image after the CPU wrote them
    for (int round = 0; round < 2; round++) {
        memset(base + IMG_OFF, 0x30 + round, 64 * 256);
        dirty = 1;
        image_to_image(base);
        submit(c);
        static uint8_t px[64 * 64 * 4];
        CgImage i = image();
        i.addr = (uint64_t)(uintptr_t)base + IMG_OFF + (64 << 10);
        CgView v = whole();
        CgRegion rg = {0, 0, 0, 64, 64, 1};
        T_CHECK(cg_core_read_image(c, &i, &v, &rg, px, 256, sizeof px));
        T_EQ_U64(px[0], 0x30 + round);   // (the copy holds the CPU's latest texels)
        T_EQ_U64(px[sizeof px - 1], 0x30 + round);
    }
    return gpu_wrote;
}

void mem_modes() {
    // AUTO: the README's rule
    CgCore *c = make_mem(CG_MEM_AUTO, 0, written);
    T_CHECK(c != nullptr);
    if (!c) return;
    CgCoreMemInfo mi;
    cg_core_mem_info(c, &mi);
    const bool host_import = device_ext(c, "VK_EXT_external_memory_host");
    int expect = auto_expect_import(c);
    T_EQ_U64(mi.mode, expect ? CG_MEM_IMPORT : CG_MEM_MIRROR);
    printf("t_core_vk: memory: AUTO is %s on this device\n", mi.mode == CG_MEM_IMPORT ? "import" : "mirror");
    cg_core_destroy(c);

    // Explicit strict import must publish CPU access from the first pool and never fall back.
    c = make_mem(CG_MEM_IMPORT_STRICT, 0, written);
    T_CHECK((c != nullptr) == host_import);
    if (c) {
        T_CHECK(cg_core_import_access_enabled(c));
        T_CHECK(cg_core_pool_add(c, A(0), MEM_BYTES, 1));
        cg_core_mem_info(c, &mi);
        T_EQ_U64(mi.mode, CG_MEM_IMPORT);
        T_EQ_U64(mi.pools_imported, 1);
        T_EQ_U64(mi.pools_placed + mi.pools_copied, 0);
        T_CHECK(cg_core_may_access_import(c, A(0), 4));
        int uploads = 0;
        T_CHECK(round_trip(c, mem, &uploads));
        T_EQ_U64(uploads, 0);
        cg_core_pool_remove(c, A(0));
        T_CHECK(!cg_core_may_access_import(c, A(0), 4));
        T_CHECK(!cg_core_pool_add(c, UINT64_MAX - 15, 32, 1));
        T_CHECK(cg_core_fence_failed(c, 0));
        cg_core_mem_info(c, &mi);
        T_EQ_U64(mi.pools_copied, 0);
        cg_core_destroy(c);
    }

    // MIRROR asked for (the override): a copy; the CPU's writes go up, the GPU's come back through the readbacks
    c = make_mem(CG_MEM_MIRROR, 0, written);
    cg_core_pool_add(c, A(0), MEM_BYTES, 1);
    cg_core_mem_info(c, &mi);
    T_EQ_U64(mi.mode, CG_MEM_MIRROR);
    T_EQ_U64(mi.pools_imported + mi.pools_placed, 0);
    int up = 0;
    T_EQ_U64(round_trip(c, mem, &up), 1);   // (the copy made on first use, with the pool's bytes)
    T_EQ_U64(round_trip(c, mem, &up), 1);
    T_CHECK(up);   // (the pattern written again went up through the staging ring)
    cg_core_destroy(c);

    // IMPORT asked for: heap memory (not the platform's) is imported, never placed
    c = make_mem(CG_MEM_IMPORT, 0, written);
    T_CHECK(!cg_core_import_access_enabled(c));
    cg_core_mem_info(c, &mi);
    if (mi.mode != CG_MEM_IMPORT) {
        printf("t_core_vk: memory: no import on this device (mirror taken)\n");
        cg_core_destroy(c);
        return;
    }
    cg_core_pool_add(c, A(0), MEM_BYTES, 1);
    cg_core_mem_info(c, &mi);
    T_EQ_U64(mi.pools_imported, 1);
    T_EQ_U64(mi.pools_placed, 0);
    T_EQ_U64(round_trip(c, mem, &up), 1);
    T_EQ_U64(up, 0);   // (no buffer uploads)
    // a pool that does not start on a host page (4 KiB in): imported over the host pages around it
    cg_core_pool_add(c, A(MEM_BYTES / 2 + 4096), MEM_BYTES / 4, 1);
    cg_core_mem_info(c, &mi);
    T_EQ_U64(mi.pools_imported, 2);
    // lazy only for copies: a texture-only CPU-visible pool and a GPU-only one (no guest page table here) are not made
    // at pool_add, and neither is imported (counted from here: the core has a GPU-only scratch pool of its own)
    const uint64_t unbacked0 = mi.pools_unbacked, copied0 = mi.pools_copied;
    T_CHECK(cg_core_pool_add_flags(c, A(MEM_BYTES * 7 / 8), MEM_BYTES / 16, CG_POOL_CPU_VISIBLE | CG_POOL_TEXTURE_ONLY));
    T_CHECK(cg_core_pool_add(c, 0x7000000000ull, 1 << 20, 0));
    cg_core_mem_info(c, &mi);
    T_EQ_U64(mi.pools_imported, 2);
    T_EQ_U64(mi.pools_unbacked, unbacked0 + 2);
    T_EQ_U64(mi.pools_copied, copied0);
    cg_core_pool_remove(c, A(MEM_BYTES * 7 / 8));
    cg_core_pool_remove(c, 0x7000000000ull);
    // release: a deferred imported pool removed while the GPU still works in it drains before guest mapping changes;
    // once drained, its pages hold what the GPU wrote last
    cg_core_pool_remove(c, A(0));
    uint8_t *big = mem + MEM_BYTES / 2 + 4096;
    r.start();
    for (int i = 0; i < 64; i++) {
        CgRecFillBuf *f = r.put<CgRecFillBuf>(CG_REC_FILL_BUF);
        f->dst = (uint64_t)(uintptr_t)big, f->size = MEM_BYTES / 4, f->value = 0x01010101u * (uint32_t)(i + 1);
    }
    cg_rec_end(&r.w);
    const void *recs[1] = {r.buf};
    size_t nb[1] = {r.w.used};
    uint64_t fence = cg_core_submit(c, recs, nb, 1);
    cg_core_pool_remove(c, (uint64_t)(uintptr_t)big);
    cg_core_memory_changing(c, (uint64_t)(uintptr_t)big, MEM_BYTES / 4);
    T_CHECK(cg_core_fence_done(c) >= fence);
    T_EQ_U64(big[0], 64);
    T_EQ_U64(big[MEM_BYTES / 4 - 1], 64);
    cg_core_mem_info(c, &mi);
    T_EQ_U64(mi.pools_imported, 0);
    cg_core_destroy(c);

    // Placed maps (macOS): platform memory with the write watch on, the pool on whole host pages
    const uint64_t PN = 8 << 20;
    uint64_t at = 0;
    if (!plat_mem_reserve_in(1ull << 39, 1ull << 40, PN, 1 << 16, 1, &at) || !plat_mem_commit(at, PN)) {
        printf("t_core_vk: memory: no watched platform memory: placed maps not tried\n");
        return;
    }
    uint8_t *g = (uint8_t *)(uintptr_t)at;
    memset(g, 0x22, PN);
    uint64_t pg[8];
    watch_drain(at, PN);   // (the watch armed over all of it)
    for (int policy = 0; policy < (host_import ? 3 : 2); ++policy) {
        const bool strict = policy == 2;
        watch_drain(at, PN);   // (every page armed, read-only, when the pool comes: an import must still see GPU writes)
        c = make_mem(strict ? CG_MEM_IMPORT_STRICT : CG_MEM_IMPORT, policy == 1, watched_written);
        T_CHECK(c != nullptr);
        if (!c) continue;
        T_CHECK(cg_core_pool_add(c, at, PN, 1));
        cg_core_mem_info(c, &mi);
#ifdef __APPLE__
        if (device_ext(c, "VK_EXT_map_memory_placed")) T_EQ_U64(mi.pools_placed, policy == 0 ? 1 : 0);
#endif
        T_EQ_U64(mi.pools_placed + mi.pools_imported, 1);
        T_EQ_U64(cg_core_may_access_import(c, at, 4), strict);
        T_EQ_U64(g[PN - 1], 0x22);   // (the bytes moved into the placed memory)
        T_EQ_U64(round_trip(c, g, &up), 1);   // (the image test needs the watch to see the CPU's writes)
        T_EQ_U64(up, 0);
        // the watch sees a write into the pool's pages
        watch_drain(at, PN);
        g[PN / 2] = 9;   // (the guest pages of its host page: 1 on 4 KiB pages, 4 on 16 KiB ones)
        uint64_t n = plat_mem_written(at, PN, pg, 8, 1);
        T_CHECK(n >= 1 && n <= 4);
        int seen = 0;
        for (uint64_t k = 0; k < n && k < 8; k++) seen |= pg[k] == at + PN / 2;
        T_CHECK(seen);
        g[PN - 5] = 0x77;
        cg_core_pool_remove(c, at);   // (a placed map undone: the pages keep the pool's bytes)
        T_EQ_U64(g[PN - 5], 0x77);
        T_EQ_U64(g[16384], (uint8_t)1);   // (the GPU's copy of the pattern, round_trip)
        watch_drain(at, PN);
        g[4096 * 3] = 1;   // (and the watch still sees writes after it)
        n = plat_mem_written(at, PN, pg, 8, 1);
        T_CHECK(n >= 1 && n <= 4);
        cg_core_destroy(c);
        printf("t_core_vk: memory: watched platform memory %s: the write watch kept, the bytes kept on removal\n",
               mi.pools_placed ? "placed" : "imported");
    }
    // a pool placed at destruction: the core's end undoes it
    c = make_mem(CG_MEM_IMPORT, 0, watched_written);
    cg_core_pool_add(c, at, PN, 1);
    g[100] = 0x44;
    cg_core_destroy(c);
    T_EQ_U64(g[100], 0x44);
    g[101] = 0x45;   // (writable)
}

// Spare pools (vk_mem.cpp): a removed placed or imported pool is taken back by a pool made again over the same storage,
// its pages still the game's to use in between; it goes when the guest's memory under it changes, when another pool is
// made over part of it, and when it is kept too long. The pool taken back works (round_trip), and a placed one undone
// at the end gives the pages their last bytes.
void spare_pools() {
    const uint64_t PN = 2 << 20;
    uint64_t at = 0;
    if (!plat_mem_reserve_in(1ull << 39, 1ull << 40, PN, 1 << 16, 1, &at) || !plat_mem_commit(at, PN)) {
        printf("t_core_vk: spare pools: no watched platform memory: not tried\n");
        return;
    }
    plat_setenv("CG_VK_POOL_SPARES", "1");   // (off by default; the cores below read it when they are made)
    plat_setenv("CG_VK_DEFER_POOL_RETIRE", "0");
    uint8_t *g = (uint8_t *)(uintptr_t)at;
    for (int no_placed = 0; no_placed < 2; no_placed++) {
        memset(g, 0x22, PN);
        watch_drain(at, PN);
        CgCore *c = make_mem(CG_MEM_IMPORT, no_placed, watched_written);
        CgCoreMemInfo mi;
        memset(&mi, 0, sizeof mi);
        cg_core_mem_info(c, &mi);
        if (mi.mode != CG_MEM_IMPORT) {
            printf("t_core_vk: spare pools: import not taken on this device\n");
            cg_core_destroy(c);
            break;
        }
        cg_core_pool_add(c, at, PN, 1);
        memset(&mi, 0, sizeof mi), cg_core_mem_info(c, &mi);
        if (mi.pools_placed + mi.pools_imported != 1) {
            printf("t_core_vk: spare pools: the pool was not %s\n", no_placed ? "imported" : "placed");
            cg_core_destroy(c);
            continue;
        }
        int up = 0;
        T_EQ_U64(round_trip(c, g, &up), 1);
        cg_core_pool_remove(c, at);   // kept
        memset(&mi, 0, sizeof mi), cg_core_mem_info(c, &mi);
        T_EQ_U64(mi.spares, 1);
        g[100] = 0x31;   // (the game's pages in between)
        cg_core_pool_add(c, at, PN, 1);   // taken back
        memset(&mi, 0, sizeof mi), cg_core_mem_info(c, &mi);
        T_EQ_U64(mi.spares, 0);
        T_EQ_U64(mi.spare_hits, 1);
        T_EQ_U64(mi.pools_placed + mi.pools_imported, 1);
        T_EQ_U64(g[100], 0x31);
        T_EQ_U64(round_trip(c, g, &up), 1);   // (the GPU reaches the pages through it, and sees the CPU's bytes)
        // the guest's memory under it changes: dropped (a placed map undone first: the pages keep their bytes)
        cg_core_pool_remove(c, at);
        g[200] = 0x32;
        cg_core_memory_changing(c, at + 4096, 4096);
        memset(&mi, 0, sizeof mi), cg_core_mem_info(c, &mi);
        T_EQ_U64(mi.spares, 0);
        T_EQ_U64(mi.spare_dropped, 1);
        T_EQ_U64(g[200], 0x32);
        g[201] = 0x33;   // (writable)
        // another pool over part of it: dropped, the new one made as usual
        cg_core_pool_add(c, at, PN, 1);
        cg_core_pool_remove(c, at);
        cg_core_pool_add(c, at, PN / 2, 1);
        memset(&mi, 0, sizeof mi), cg_core_mem_info(c, &mi);
        T_EQ_U64(mi.spares, 0);
        T_EQ_U64(mi.spare_hits, 1);
        T_EQ_U64(mi.pools_placed + mi.pools_imported, 1);
        cg_core_pool_remove(c, at);
        // kept too long: dropped at the next batch
        plat_sleep_ms(300);
        r.start();
        submit(c);
        memset(&mi, 0, sizeof mi), cg_core_mem_info(c, &mi);
        T_EQ_U64(mi.spares, 0);
        // one kept at the end: the core's end lets it go (a placed map undone: the bytes kept)
        cg_core_pool_add(c, at, PN, 1);
        cg_core_pool_remove(c, at);
        g[300] = 0x34;
        cg_core_destroy(c);
        T_EQ_U64(g[300], 0x34);
        g[301] = 0x35;   // (writable)
        printf("t_core_vk: spare pools (%s): kept, taken back, dropped on a mapping change, an overlap, age and the end\n",
               no_placed ? "imported" : "placed");
    }
    plat_setenv("CG_VK_POOL_SPARES", "");
    plat_setenv("CG_VK_DEFER_POOL_RETIRE", "");
}


// A pool prepared ahead (cg_core_pool_prepare: its pages placed or imported on the calling thread, no lock), then added
// from the front end's queue: the game's writes between the two are in it, and the GPU reaches them. (A preparation over a
// live pool's pages would replace its map: NVN never makes a pool over one, and the front end prepares new pools only.)
void prepared_pool_test() {
    const uint64_t PN = 2 << 20;
    uint64_t at = 0;
    if (!plat_mem_reserve_in(1ull << 39, 1ull << 40, PN, 1 << 16, 1, &at) || !plat_mem_commit(at, PN)) {
        printf("t_core_vk: prepared pools: no watched platform memory: not tried\n");
        return;
    }
    uint8_t *g = (uint8_t *)(uintptr_t)at;
    for (int no_placed = 0; no_placed < 2; no_placed++) {
        memset(g, 0x22, PN);
        watch_drain(at, PN);
        CgCore *c = make_mem(CG_MEM_IMPORT, no_placed, watched_written);
        CgCoreMemInfo mi;
        memset(&mi, 0, sizeof mi), cg_core_mem_info(c, &mi);
        if (mi.mode != CG_MEM_IMPORT) {
            printf("t_core_vk: prepared pools: import not taken on this device\n");
            cg_core_destroy(c);
            break;
        }
        void *prep = cg_core_pool_prepare(c, at, PN, CG_POOL_CPU_VISIBLE);
        if (!prep) {
            printf("t_core_vk: prepared pools: nothing prepared (%s)\n", no_placed ? "import" : "placed");
            cg_core_destroy(c);
            continue;
        }
        g[100] = 0x41;   // (the game's write after the preparation, before the add)
        cg_core_pool_add_prepared(c, at, PN, CG_POOL_CPU_VISIBLE, prep);
        memset(&mi, 0, sizeof mi), cg_core_mem_info(c, &mi);
        T_EQ_U64(mi.pools_placed + mi.pools_imported, 1);
        T_EQ_U64(g[100], 0x41);
        int up = 0;
        T_EQ_U64(round_trip(c, g, &up), 1);
        cg_core_pool_remove(c, at);
        T_EQ_U64(g[100], 0x41);
        cg_core_destroy(c);
        printf("t_core_vk: prepared pools (%s): the writes between preparation and add kept, the GPU reaches them\n",
               no_placed ? "imported" : "placed");
    }
}

// ---- the readbacks' order against the CPU (gfx/core/README.md, "Memory"): newer CPU writes win

uint64_t submit_nowait(CgCore *c) {
    cg_rec_end(&r.w);
    const void *recs[1] = {r.buf};
    size_t n[1] = {r.w.used};
    return cg_core_submit(c, recs, n, 1);
}

std::atomic<bool> recorder_release, recorder_entered, recorder_tail_release;
std::vector<uint64_t> recorder_submits;
std::vector<uint64_t> recorder_signals;
bool recorder_fail;
unsigned recorder_unbounded_waits;

VKAPI_ATTR VkResult VKAPI_CALL recorder_end(VkCommandBuffer cb) {
    const uintptr_t id = (uintptr_t)cb;
    if (id <= 2) {
        if (id == 1) recorder_entered.store(true, std::memory_order_release);
        const auto &release = id == 1 ? recorder_release : recorder_tail_release;
        const uint64_t deadline = plat_now_ns() + 2000000000ull;
        while (!release.load(std::memory_order_acquire) && plat_now_ns() < deadline) plat_sleep_ns(100000);
    }
    return recorder_fail && (uintptr_t)cb == 3 ? VK_ERROR_OUT_OF_HOST_MEMORY : VK_SUCCESS;
}
VKAPI_ATTR VkResult VKAPI_CALL recorder_submit(VkQueue, uint32_t n, const VkSubmitInfo2 *si, VkFence) {
    if (n == 1) recorder_submits.push_back(si->pSignalSemaphoreInfos[0].value);
    return VK_SUCCESS;
}
VKAPI_ATTR VkResult VKAPI_CALL recorder_wait(VkDevice, const VkSemaphoreWaitInfo *, uint64_t ns) {
    if (ns == UINT64_MAX) {
        ++recorder_unbounded_waits;
        plat_sleep_ms(5);
    }
    return VK_SUCCESS;
}
VKAPI_ATTR VkResult VKAPI_CALL recorder_signal(VkDevice, const VkSemaphoreSignalInfo *info) {
    recorder_signals.push_back(info->value);
    return VK_SUCCESS;
}

#ifndef __PROSPERO__
static VkResult retirement_wait_result;
static unsigned retirement_waits;

VKAPI_ATTR VkResult VKAPI_CALL retirement_poll(VkDevice, VkSemaphore, uint64_t *value) {
    *value = 0;
    return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL retirement_wait(VkDevice, const VkSemaphoreWaitInfo *, uint64_t ns) {
    retirement_waits++;
    if (retirement_wait_result == VK_TIMEOUT) plat_sleep_ns(ns);
    return retirement_wait_result;
}

void command_slot_failure_test() {
    const auto create = cg::vkCreateCommandPool;
    const auto allocate = cg::vkAllocateCommandBuffers;
    const auto reset = cg::vkResetCommandPool;
    const auto begin = cg::vkBeginCommandBuffer;
    const auto destroy = cg::vkDestroyCommandPool;
    const auto poll = cg::vkGetSemaphoreCounterValue;
    static unsigned fail, calls, destroyed;
    cg::vkCreateCommandPool = +[](VkDevice, const VkCommandPoolCreateInfo *, const VkAllocationCallbacks *,
                                  VkCommandPool *pool) -> VkResult {
        T_EQ_U64(++calls, 1);
        if (fail == 1) return VK_ERROR_OUT_OF_HOST_MEMORY;
        *pool = (VkCommandPool)(uintptr_t)1;
        return VK_SUCCESS;
    };
    cg::vkAllocateCommandBuffers = +[](VkDevice, const VkCommandBufferAllocateInfo *info, VkCommandBuffer *cb) -> VkResult {
        T_EQ_U64(++calls, 2);
        T_CHECK(info->commandPool);
        if (fail == 2) return VK_ERROR_OUT_OF_HOST_MEMORY;
        *cb = (VkCommandBuffer)(uintptr_t)1;
        return VK_SUCCESS;
    };
    cg::vkResetCommandPool = +[](VkDevice, VkCommandPool pool, VkCommandPoolResetFlags) -> VkResult {
        T_EQ_U64(++calls, 3);
        T_CHECK(pool);
        return fail == 3 ? VK_ERROR_OUT_OF_HOST_MEMORY : VK_SUCCESS;
    };
    cg::vkBeginCommandBuffer = +[](VkCommandBuffer cb, const VkCommandBufferBeginInfo *) -> VkResult {
        T_EQ_U64(++calls, 4);
        T_CHECK(cb);
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    };
    cg::vkDestroyCommandPool = +[](VkDevice, VkCommandPool pool, const VkAllocationCallbacks *) {
        T_CHECK(pool);
        ++destroyed;
    };
    cg::vkGetSemaphoreCounterValue = +[](VkDevice, VkSemaphore, uint64_t *value) -> VkResult {
        *value = 1;
        return VK_SUCCESS;
    };
    const CgCoreConfig cfg{};
    for (bool reuse : {false, true}) {
        for (fail = reuse ? 3 : 1; fail <= 4; ++fail) {
            auto v_owner = std::make_unique<cg::Vk>();
            cg::Vk &v = *v_owner;
            v.cfg = &cfg;
            v.strict_import = true;
            v.host.log = quiet;
            calls = reuse ? 2 : 0;
            destroyed = 0;
            if (reuse) {
                v.seq_tl = (VkSemaphore)(uintptr_t)1;
                auto &cmd = v.cmds.emplace_back();
                cmd.seq = 1;
                cmd.pool = (VkCommandPool)(uintptr_t)1;
                cmd.cb = (VkCommandBuffer)(uintptr_t)1;
            }
            cg::vk_cmd_begin(&v);
            T_EQ_U64(calls, fail);
            T_EQ_U64(destroyed, !reuse && fail > 1);
            T_EQ_U64(v.cmds.size(), reuse);
            T_CHECK(!v.cur_cb && v.cur_cmd == -1);
            T_CHECK(v.submit_error.load() == VK_ERROR_OUT_OF_HOST_MEMORY);
            T_CHECK(cg::vk_submit_terminal(&v));
        }
    }
    cg::vkCreateCommandPool = create;
    cg::vkAllocateCommandBuffers = allocate;
    cg::vkResetCommandPool = reset;
    cg::vkBeginCommandBuffer = begin;
    cg::vkDestroyCommandPool = destroy;
    cg::vkGetSemaphoreCounterValue = poll;
}

void retirement_failure_test() {
    const auto poll = cg::vkGetSemaphoreCounterValue;
    const auto wait = cg::vkWaitSemaphores;
    cg::vkGetSemaphoreCounterValue = retirement_poll;
    cg::vkWaitSemaphores = retirement_wait;
    for (VkResult result : {VK_TIMEOUT, VK_ERROR_OUT_OF_HOST_MEMORY}) {
        auto v_owner = std::make_unique<cg::Vk>();
        cg::Vk &v = *v_owner;
        v.submitted = 1;
        v.strict_import = true;
        v.defer_pool_retire = false;
        v.retire_timeout_ns = UINT64_C(25000000);
        const uint64_t free_gen = v.mem_free_gen;
        cg::PoolBuf pool{};
        pool.addr = 4096, pool.size = 4096, pool.kind = cg::POOL_IMPORTED;
        pool.buf = (VkBuffer)(uintptr_t)1;
        pool.discard_pin = (PlatDiscardPin *)(uintptr_t)1;
        v.pools.push_back(pool);
        v.retired_pools.push_back({pool, 1, 0, false, {}, {}});
        v.cur_cb = (VkCommandBuffer)(uintptr_t)1;
        v.cur_cmd = 0;
        retirement_wait_result = result;
        retirement_waits = 0;
        const uint64_t start = plat_now_ns();
        cg::vk_mem_pool_remove(&v, pool.addr, 1);
        T_CHECK(plat_now_ns() - start < UINT64_C(1000000000));
        T_CHECK(retirement_waits >= 1);
        if (result != VK_TIMEOUT) T_EQ_U64(retirement_waits, 1);
        T_CHECK(cg::vk_submit_terminal(&v));
        T_CHECK(v.submit_error.load() == result);
        T_EQ_U64(cg::vk_mem_flush_midbatch(&v), 0);
        cg::vk_mem_reclaim_pools(&v, 1);
        T_EQ_U64(v.pools.size(), 1);
        T_EQ_U64(v.retired_pools.size(), 1);
        T_CHECK(v.pools.front().buf == pool.buf && v.pools.front().discard_pin == pool.discard_pin);
        T_EQ_U64(v.mem_free_gen, free_gen);
    }
    cg::vkGetSemaphoreCounterValue = poll;
    cg::vkWaitSemaphores = wait;
}
#endif

void submit_recorder_handoff_test() {
    auto end = cg::vkEndCommandBuffer;
    auto submit = cg::vkQueueSubmit2;
    auto wait = cg::vkWaitSemaphores;
    auto signal = cg::vkSignalSemaphore;
    cg::vkEndCommandBuffer = recorder_end;
    cg::vkQueueSubmit2 = recorder_submit;
    cg::vkWaitSemaphores = recorder_wait;
    cg::vkSignalSemaphore = recorder_signal;
    recorder_release = false, recorder_entered = false, recorder_tail_release = false;
    recorder_fail = true;
    recorder_submits.clear();
    recorder_signals.clear();
    recorder_unbounded_waits = 0;

    cg::Cmd parts[5];
    for (unsigned i = 0; i < 5; i++) {
        parts[i].cb = (VkCommandBuffer)(uintptr_t)(i + 1);
        parts[i].seq = i + 1;
        parts[i].fence = i < 2 ? 1 : i < 4 ? 2 : i - 1;
    }
    auto v_owner = std::make_unique<cg::Vk>();
    cg::Vk &v = *v_owner;
    v.mem_mode = CG_MEM_MIRROR;
    v.pool_sets.resize(3);
    v.pool_targeted_drain = true;
    v.retire_timeout_ns = 1000000;
    parts[0].pool_bindings = 1;
    parts[1].pool_bindings = 2;
    plat_mutex_init(&v.qlock);
    set_env("CG_VK_ASYNC_SUBMIT", nullptr);
    const char *depth_env = getenv("CG_VK_ASYNC_SUBMIT_DEPTH");
    const std::string saved_depth = depth_env ? depth_env : "";
    set_env("CG_VK_ASYNC_SUBMIT_DEPTH", "2");
    cg::vk_submit_start(&v);
    set_env("CG_VK_ASYNC_SUBMIT_DEPTH", saved_depth.empty() ? nullptr : saved_depth.c_str());
    T_CHECK(v.submit_recorder);
    if (v.submit_recorder) {
        cg::vk_submit_part(&v, parts[0], 0, false);
        for (unsigned i = 0; i < 2000 && !recorder_entered.load(std::memory_order_acquire); ++i) plat_sleep_ms(1);
        T_CHECK(recorder_entered.load(std::memory_order_acquire));
        cg::vk_submit_part(&v, parts[1], 1, false);
        T_EQ_U64(v.pool_sets[0].recorder_use, 1);
        T_EQ_U64(v.pool_sets[1].recorder_use, 2);
        cg::vk_submit_drain_pool(&v, v.pool_sets[2]);
        T_EQ_U64(v.issued_part.load(), 0);
        recorder_release.store(true, std::memory_order_release);
        cg::vk_submit_drain_pool(&v, v.pool_sets[0]);
        T_EQ_U64(v.issued_part.load(), 1);
        recorder_tail_release.store(true, std::memory_order_release);
        cg::vk_submit_drain_pool(&v, v.pool_sets[1]);
        T_CHECK((recorder_submits == std::vector<uint64_t>{1, 2}));
        cg::vk_submit_part(&v, parts[2], 0, false);
        cg::vk_submit_part(&v, parts[3], 2, false);
        cg::vk_submit_part(&v, parts[4], 3, false);
        cg::vk_submit_drain(&v);
        T_CHECK(!cg::vk_submit_failed(&v, 0));
        T_CHECK(!cg::vk_submit_failed(&v, 1));
        T_CHECK(cg::vk_submit_failed(&v, 2));
        T_CHECK(!cg::vk_submit_failed(&v, 3));
        T_CHECK(cg::vk_submit_part_failed(&v, 2, 3));
        T_CHECK(cg::vk_submit_part_failed(&v, 2, 4));
        T_EQ_U64(cg::vk_submit_completed(&v, 2), 1);
        T_EQ_U64(cg::vk_submit_completed(&v, 3), 3);
        T_CHECK((recorder_submits == std::vector<uint64_t>{1, 2, 5}));
        T_CHECK((recorder_signals == std::vector<uint64_t>{3, 4, 2}));
        T_EQ_U64(recorder_unbounded_waits, 2);
        cg::vk_device_lost(&v, VK_ERROR_DEVICE_LOST);
        T_CHECK(cg::vk_submit_failed(&v, 0));
        T_CHECK(!cg::vk_submit_failed(&v, 3));
        T_CHECK(cg::vk_submit_failed(&v, 4));
        cg::vk_submit_stop(&v);
    }
    auto inline_owner = std::make_unique<cg::Vk>();
    cg::Vk &inline_device = *inline_owner;
    inline_device.mem_mode = CG_MEM_MIRROR;
    plat_mutex_init(&inline_device.qlock);
    set_env("CG_VK_ASYNC_SUBMIT", "0");
    cg::vk_submit_start(&inline_device);
    T_CHECK(!inline_device.submit_recorder);
    parts[1].seq = 1;
    cg::vk_submit_part(&inline_device, parts[1], 1, false);
    T_EQ_U64(recorder_submits.back(), 1);

    auto imported_owner = std::make_unique<cg::Vk>();
    cg::Vk &imported = *imported_owner;
    imported.mem_mode = CG_MEM_IMPORT;
    imported.strict_import = true;
    plat_mutex_init(&imported.qlock);
    set_env("CG_VK_ASYNC_SUBMIT", "1");
    set_env("CG_VK_ASYNC_IMPORT_PARTS", nullptr);
    cg::vk_submit_start(&imported);
    T_CHECK(!imported.submit_recorder);
    parts[1].seq = 1;
    cg::vk_submit_part(&imported, parts[1], 1, false);
    T_EQ_U64(imported.issued_part.load(), 1);
    set_env("CG_VK_ASYNC_SUBMIT", "0");
    cg::vkEndCommandBuffer = end;
    cg::vkQueueSubmit2 = submit;
    cg::vkWaitSemaphores = wait;
    cg::vkSignalSemaphore = signal;
}

// Reuse the input buffer immediately and put more batches through than there
// are command and descriptor rings. A later copy observes the earlier update.
#ifndef __PROSPERO__
static PlatEvent import_issue_entered, import_issue_release;
static VkResult import_issue_result;
static unsigned import_issue_entries;

VKAPI_ATTR VkResult VKAPI_CALL import_recorder_end(VkCommandBuffer) { return VK_SUCCESS; }

VKAPI_ATTR VkResult VKAPI_CALL stalled_import_submit(VkQueue, uint32_t, const VkSubmitInfo2 *, VkFence) {
    ++import_issue_entries;
    plat_event_set(&import_issue_entered);
    plat_event_wait_ns(&import_issue_release, 2000000000);
    return import_issue_result;
}

void import_async_failure_test() {
    const auto end = cg::vkEndCommandBuffer;
    const auto submit = cg::vkQueueSubmit2;
    cg::vkEndCommandBuffer = import_recorder_end;
    cg::vkQueueSubmit2 = stalled_import_submit;
    plat_event_init(&import_issue_entered, 1, 0);
    plat_event_init(&import_issue_release, 1, 0);
    set_env("CG_VK_ASYNC_IMPORT_PARTS", "1");
    const char *env_depth = getenv("CG_VK_ASYNC_SUBMIT_DEPTH");
    const std::string old_depth = env_depth ? env_depth : "";
    set_env("CG_VK_ASYNC_SUBMIT_DEPTH", "1");

    // Three calls reach the same terminal state: FIFO full, present draining
    // issue, and a driver's returned error while a producer is draining.
    for (unsigned mode = 0; mode < 3; ++mode) {
        auto v_owner = std::make_unique<cg::Vk>();
        cg::Vk &v = *v_owner;
        v.mem_mode = CG_MEM_IMPORT, v.strict_import = true;
        v.retire_timeout_ns = 50000000;
        v.pool_sets.resize(1);
        plat_mutex_init(&v.qlock);
        cg::Cmd first{}, next{};
        first.seq = first.fence = 1, first.pool_bindings = 1;
        next.seq = next.fence = 2;
        cg::PoolBuf pool{};
        pool.addr = 4096, pool.size = 4096, pool.kind = cg::POOL_IMPORTED;
        pool.buf = (VkBuffer)(uintptr_t)1;
        pool.discard_pin = (PlatDiscardPin *)(uintptr_t)1;
        v.pools.push_back(pool);
        v.retired_pools.push_back({pool, 1, 0, false, {}, {}});
        plat_event_reset(&import_issue_entered);
        plat_event_reset(&import_issue_release);
        import_issue_entries = 0;
        import_issue_result = mode == 2 ? VK_ERROR_OUT_OF_DEVICE_MEMORY : VK_SUCCESS;
        cg::vk_submit_start(&v);
        T_CHECK(v.async_parts);
        if (!v.async_parts) continue;
        T_EQ_U64(cg::vk_submit_part(&v, first, 1, false), VK_SUCCESS);
        T_CHECK(plat_event_wait_ns(&import_issue_entered, 1000000000));
        T_EQ_U64(v.pool_sets[0].recorder_use, 1);
        T_EQ_U64(cg::vk_submit_wait_issue(&v, 1, true, 0), VK_NOT_READY);
        T_CHECK(!cg::vk_fence_wait(&v, 1, 0));
        const uint64_t start = plat_now_ns();
        if (!mode) {
            T_EQ_U64(cg::vk_submit_part(&v, next, 2, false), VK_TIMEOUT);
        } else if (mode == 1) {
            cg::Img im{};
            v.window = true;
            cg::vk_present(&v, &im, nullptr, nullptr, nullptr);
            T_EQ_U64(v.submit_error.load(), VK_TIMEOUT);
        } else {
            PlatThread *release = plat_thread_new([](void *) {
                plat_sleep_ms(5);
                plat_event_set(&import_issue_release);
            }, nullptr, "submit error");
            T_EQ_U64(cg::vk_submit_drain_pool(&v, v.pool_sets[0]), VK_ERROR_OUT_OF_DEVICE_MEMORY);
            if (release) plat_thread_join(release);
        }
        const uint64_t elapsed = plat_now_ns() - start;
        printf("t_core_vk: strict IMPORT %s failed after %.2f ms\n",
               mode == 0 ? "FIFO full" : mode == 1 ? "present issue drain" : "driver error", elapsed / 1e6);
        T_CHECK(elapsed < 1000000000);
        T_EQ_U64(v.issued_part.load(), 0);
        T_EQ_U64(v.issued_fence.load(), 0);
        T_CHECK(cg::vk_submit_failed(&v, first.fence));
        T_CHECK(!cg::vk_fence_wait(&v, first.fence, UINT64_MAX));
        cg::vk_mem_pool_remove(&v, pool.addr, 1);
        cg::vk_mem_reclaim_pools(&v, 1);
        T_EQ_U64(v.pools.size(), 1);
        T_EQ_U64(v.retired_pools.size(), 1);
        T_CHECK(v.pools[0].discard_pin == pool.discard_pin);
        T_EQ_U64(v.pool_sets[0].recorder_use, 1);
        cg::vk_submit_stop(&v);
        T_CHECK(v.quarantine);
        if (mode < 2) T_CHECK(v.submit_recorder);
        plat_event_set(&import_issue_release);
        for (unsigned i = 0; v.submit_recorder && i < 1000; ++i) {
            plat_sleep_ms(1);
            cg::vk_submit_stop(&v);
        }
        T_CHECK(!v.submit_recorder);
        T_EQ_U64(import_issue_entries, 1);
    }
    set_env("CG_VK_ASYNC_IMPORT_PARTS", nullptr);
    set_env("CG_VK_ASYNC_SUBMIT_DEPTH", old_depth.empty() ? nullptr : old_depth.c_str());
    cg::vkEndCommandBuffer = end;
    cg::vkQueueSubmit2 = submit;
}
#endif

static PFN_vkQueueSubmit2 import_real_submit;
static VkSemaphore import_gate, import_batch_marker;
VKAPI_ATTR VkResult VKAPI_CALL gated_import_submit(VkQueue queue, uint32_t count, const VkSubmitInfo2 *submits, VkFence fence) {
    if (count != 1 || submits->waitSemaphoreInfoCount || submits->signalSemaphoreInfoCount != 2 ||
        submits->pSignalSemaphoreInfos[1].semaphore != import_batch_marker)
        return import_real_submit(queue, count, submits, fence);
    const VkSemaphoreSubmitInfo wait = {VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, import_gate, 1,
                                        VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0};
    VkSubmitInfo2 blocked = *submits;
    blocked.waitSemaphoreInfoCount = 1;
    blocked.pWaitSemaphoreInfos = &wait;
    return import_real_submit(queue, count, &blocked, fence);
}

void import_async_order_test() {
    CgCoreConfig cfg{};
    cfg.device = CG_DEVICE_VULKAN;
    cfg.mem_mode = CG_MEM_IMPORT, cfg.mem_no_placed = 1;
    CgCoreHost host{nullptr, nullptr, quiet};
    const char *why = "";
    cg::Backend *be = cg::vk_backend_new(&cfg, &host, &why);
    T_CHECK(be);
    if (!be) return;
    auto *v = static_cast<cg::Vk *>(be->self);
    be->pool_add(v, A(0), MEM_BYTES, CG_POOL_CPU_VISIBLE, nullptr);
    if (v->pools.empty() || v->pools[0].kind != cg::POOL_IMPORTED) {
        puts("t_core_vk: strict IMPORT async order skipped (no host import)");
        be->destroy(v);
        return;
    }
    v->strict_import = true;
    set_env("CG_VK_ASYNC_IMPORT_PARTS", "1");
    cg::vk_submit_start(v);
    set_env("CG_VK_ASYNC_IMPORT_PARTS", nullptr);
    T_CHECK(v->async_parts);
    cg::vk_mem_import_drain_cpu(v);   // the fixture enabled strict import after pool registration

    const auto &pool = v->pools[0];
    cg::Batch batch{};
    batch.fence = 1;
    v->batch = &batch;
    cg::vk_cmd_begin(v);
    const uint64_t addr = A(0x4000);
    cg::vkCmdFillBuffer(v->cur_cb, pool.buf, addr - pool.addr, 4, 0x31313131);
    cg::vk_mem_import_written(v, &pool, addr, 4);
    const uint64_t writer = v->seq_submitted + 1;
    T_EQ_U64(cg::vk_mem_import_writer(v, addr, 4), writer);
    T_EQ_U64(cg::vk_mem_import_writer(v, addr + 4, 4), 0);
    T_CHECK(cg::vk_mem_import_cpu_access(v, addr, 4, false));
    T_EQ_U64(v->seq_submitted, writer);
    T_EQ_U64(v->issued_part.load(), writer);
    T_EQ_U64(v->import_cpu_done, writer);
    T_EQ_U64(mem[0x4000], 0x31);
    T_CHECK(!be->fence_wait(v, batch.fence, 0));
    const auto part = std::find_if(v->cmds.begin(), v->cmds.end(), [writer](const cg::Cmd &c) { return c.seq == writer; });
    if (part != v->cmds.end()) {
        T_EQ_U64(part->import_writes.size(), 1);
        if (!part->import_writes.empty()) T_EQ_U64(part->import_writes[0].addr, addr);
    }

    CgImage d = image();
    memset(mem + IMG_OFF, 0, d.size);
    auto *im = cg::vk_img_get(v, &d, 0);
    T_CHECK(im);
    if (im) {
        T_CHECK(cg::vk_img_prepare(v, v->cur_cb, im));
        const VkClearColorValue clear = {{0.0f, 1.0f, 0.0f, 1.0f}};
        const VkImageSubresourceRange all = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        cg::vkCmdClearColorImage(v->cur_cb, im->img, VK_IMAGE_LAYOUT_GENERAL, &clear, 1, &all);
        cg::vk_img_gpu_wrote(v, im, 0);
    }
    v->submitted = batch.fence;
    const VkSemaphoreTypeCreateInfo timeline = {VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO, nullptr,
                                                  VK_SEMAPHORE_TYPE_TIMELINE, 0};
    const VkSemaphoreCreateInfo sem = {VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &timeline};
    T_EQ_U64(cg::vkCreateSemaphore(v->dev, &sem, nullptr, &import_gate), VK_SUCCESS);
    import_real_submit = cg::vkQueueSubmit2;
    import_batch_marker = v->timeline;
    if (import_gate) cg::vkQueueSubmit2 = gated_import_submit;
    if (!v->pool_sets.empty()) {
        v->cmds[v->cur_cmd].pool_bindings = 1;
        v->pool_sets[0].fence = batch.fence;
    }
    T_EQ_U64(cg::vk_cmd_submit(v, batch.fence), VK_SUCCESS);
    if (!v->pool_sets.empty()) T_EQ_U64(cg::vk_submit_drain_pool(v, v->pool_sets[0]), VK_SUCCESS);
    T_EQ_U64(cg::vk_submit_wait_issue(v, batch.fence, true), VK_SUCCESS);
    cg::vkQueueSubmit2 = import_real_submit;
    if (import_gate) {
        T_CHECK(!be->fence_wait(v, batch.fence, 0));
        T_EQ_U64(be->fence_done(v), 0);
        if (!v->pool_sets.empty()) {
            T_EQ_U64(v->pool_sets[0].fence, batch.fence);
            T_CHECK(v->pool_sets[0].recorder_use);
        }
        T_CHECK(!v->pools.empty() && v->pools[0].buf == pool.buf);
        const VkSemaphoreSignalInfo ready = {VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO, nullptr, import_gate, 1};
        T_EQ_U64(cg::vkSignalSemaphore(v->dev, &ready), VK_SUCCESS);
    }
    v->batch = nullptr;
    if (im) {
        CgRange owned{};
        cg::vk_mem_readback_invalidate(v, d.addr + 4, 4);
        cg::vk_img_write_back(v, d.addr + 4, 4, &owned);
        T_EQ_U64(owned.addr, d.addr);
        T_EQ_U64(owned.size, d.size);
        T_EQ_U64(mem[IMG_OFF + 1], 255);
        T_CHECK(!im->wb_stale);
    }
    T_CHECK(be->fence_wait(v, batch.fence, 1000000000));
    T_EQ_U64(v->issued_fence.load(), batch.fence);
    if (import_gate) cg::vkDestroySemaphore(v->dev, import_gate, nullptr);
    import_gate = VK_NULL_HANDLE;
    be->pool_remove(v, A(0), batch.fence);
    T_CHECK(v->pools.empty());
    puts("t_core_vk: strict IMPORT async writer, owner readback, fence and pool retirement ordered");
    be->destroy(v);
}

void submit_recorder_test(bool enable) {
    set_env("CG_VK_ASYNC_SUBMIT", enable ? "1" : "0");
    CgCore *c = make_mem(CG_MEM_MIRROR, 0, written);
    T_CHECK(c != nullptr);
    if (!c) return;
    memset(mem, 0, MEM_BYTES);
    dirty = 1;
    cg_core_pool_add(c, A(0), MEM_BYTES, 1);
    T_EQ_U64(cg_core_fence_done(c), 0);
    T_CHECK(!cg_core_fence_wait(c, 1, 0));
    uint64_t ticket = 0;
    for (unsigned i = 1; i <= 48; ++i) {
        r.start();
        update(0, 64, (uint8_t)i);
        auto *copy = r.put<CgRecCopyBuf>(CG_REC_COPY_BUF);
        copy->src = A(0), copy->dst = A(4096 * i), copy->size = 64;
        const uint64_t next = submit_nowait(c);
        T_EQ_U64(next, ticket + 1);
        ticket = next;
        memset(r.buf, 0xcd, r.w.used);
        T_CHECK(cg_core_fence_done(c) <= ticket);
    }
    T_CHECK(cg_core_fence_wait(c, 1, 5000000000ull));
    T_CHECK(cg_core_fence_wait(c, ticket, 5000000000ull));
    T_EQ_U64(cg_core_fence_done(c), ticket);
    T_CHECK(!cg_core_fence_wait(c, ticket + 1, 0));
    T_CHECK(!cg_core_fence_failed(c, ticket));
    cg_core_pool_remove_after(c, A(0), ticket);
    for (unsigned i = 1; i <= 48; ++i)
        for (unsigned b = 0; b < 64; ++b) T_EQ_U64(mem[4096 * i + b], i);
    cg_core_destroy(c);
    printf("t_core_vk: submit recorder %s: order, fence and retirement\n", enable ? "on" : "off");
}

PFN_vkCmdFillBuffer encode_fill;
std::atomic<bool> encode_entered, encode_release;
std::atomic<uint32_t> encode_thread;

VKAPI_ATTR void VKAPI_CALL hold_encode(VkCommandBuffer cb, VkBuffer dst, VkDeviceSize off, VkDeviceSize bytes, uint32_t word) {
    if (word == 0x12345678) {
        encode_thread = plat_thread_id();
        encode_entered.store(true, std::memory_order_release);
        for (unsigned i = 0; i < 2000 && !encode_release.load(std::memory_order_acquire); i++) plat_sleep_ms(1);
    }
    encode_fill(cb, dst, off, bytes, word);
}

void encode_snapshot_test(bool enable, bool journal = false) {
    const bool deferred = enable && !journal;
    uint8_t *const saved_mem = mem;
    if (journal) {
        auto *guest = static_cast<uint8_t *>(mirror_guest_memory(MEM_BYTES));
        if (!guest) return;
        mem = guest;
        plat_mark_host_enable(PLAT_WIN_DEFAULT_SPAN);
        plat_mirror_enable(1);
    }
    set_env("CG_VK_ASYNC_ENCODE", enable ? "1" : "0");
    set_env("CG_VK_ASYNC_SUBMIT", journal ? "1" : "0");
    CgCore *c = make_mem(CG_MEM_MIRROR, 0, written, journal);
    T_CHECK(c);
    if (!c) {
        if (journal) plat_mirror_enable(0);
        mem = saved_mem;
        return;
    }
    memset(mem, 0, MEM_BYTES);
    const CgImage source = image();
    CgImage dest = source;
    dest.addr += 64 << 10;
    memset(mem + IMG_OFF, 0x3b, source.size);
    dirty = 1;
    cg_core_pool_add(c, A(0), MEM_BYTES, 1);
    // A registered texture-only pool may exceed the entire handoff budget.
    // The batch uses neither its texels nor a buffer backed by it.
    cg_core_pool_add_flags(c, A(MEM_BYTES + 65536), 64ull << 20,
                           CG_POOL_CPU_VISIBLE | CG_POOL_TEXTURE_ONLY | CG_POOL_NO_CPU_WRITE);

    encode_fill = cg::vkCmdFillBuffer;
    cg::vkCmdFillBuffer = hold_encode;
    encode_entered = false;
    encode_release = !deferred;
    encode_thread = 0;
    const uint32_t producer = plat_thread_id();
    r.start();
    auto *fill = r.put<CgRecFillBuf>(CG_REC_FILL_BUF);
    fill->dst = A(0), fill->size = 4, fill->value = 0x12345678;
    update(4096, 64, 0xca);
    auto *copy = r.put<CgRecCopyBuf>(CG_REC_COPY_BUF);
    copy->src = A(4096), copy->dst = A(8192), copy->size = 64;
    auto *texels = r.put<CgRecCopyImage>(CG_REC_COPY_I2I);
    const CgRegion area = {0, 0, 0, 64, 64, 1};
    texels->src = source, texels->dst = dest, texels->sv = texels->dv = whole();
    texels->sr = texels->dr = area;
    const uint64_t ticket = submit_nowait(c);
    if (journal) {
        T_CHECK(plat_mirror_gpu_page(A(0)));
        const int token = plat_mirror_prewrite(mem, 4);
        T_CHECK(token);
        memset(mem, 0, 4);   // A same-value CPU write after submit must survive the readback.
        plat_mirror_native_end(token, mem, 4);
    }
    for (unsigned i = 0; i < 2000 && !encode_entered.load(std::memory_order_acquire); i++) plat_sleep_ms(1);
    T_CHECK(encode_entered.load(std::memory_order_acquire));
    T_CHECK((encode_thread.load() != producer) == deferred);
    if (deferred) {
        T_CHECK(!cg_core_fence_wait(c, ticket, 0));
        T_EQ_U64(cg_core_fence_done(c), 0);
        // The producer can recycle the input stream and write over a readback destination.
        T_CHECK(cg_core_may_write_back(c, dest.addr, dest.size));
        memset(r.buf, 0xdc, r.w.used);
        memset(mem + 8192, 0x77, 16);
        memset(mem + IMG_OFF, 0x94, source.size);
    }
    encode_release.store(true, std::memory_order_release);
    T_CHECK(cg_core_fence_wait(c, ticket, 5000000000ull));
    CgView view = whole();
    uint8_t pixels[64 * 64 * 4] = {};
    T_CHECK(cg_core_read_image(c, &dest, &view, &area, pixels, 64 * 4, sizeof pixels));
    T_EQ_U64(pixels[0], 0x3b);
    T_EQ_U64(pixels[sizeof pixels - 1], 0x3b);
    cg_core_pool_remove_after(c, A(0), ticket);   // also joins the CPU encoder and retires its generation
    cg::vkCmdFillBuffer = encode_fill;
    for (unsigned b = 0; b < 64; b++) T_EQ_U64(mem[8192 + b], deferred && b < 16 ? 0x77 : 0xca);
    if (journal)
        for (unsigned b = 0; b < 4; ++b) T_EQ_U64(mem[b], 0);
    cg_core_destroy(c);
    if (journal) plat_mirror_enable(0);
    mem = saved_mem;
    printf("t_core_vk: async encode %s: record ownership and readback baseline\n",
           journal ? "with exact MIRROR writes" : enable ? "on" : "off");
}

// A page mark reaches its overlapping guest views without giving up rendered subresources.
void import_image_mark_fanout_test() {
    auto v_owner = std::make_unique<cg::Vk>();
    cg::Vk &v = *v_owner;
    v.mem_mode = CG_MEM_IMPORT;
    v.strict_import = true;
    cg::PoolBuf pool{};
    pool.addr = 0x10000;
    pool.size = 65536;
    pool.cpu_visible = 1;
    pool.kind = cg::POOL_IMPORTED;
    v.pools.push_back(pool);
    cg::Img left{}, right{};
    left.d = image();
    left.d.addr = pool.addr;
    left.d.size = 32768;
    left.d.linear = 0;
    left.d.levels = 2;
    left.layers = 1;
    left.aspects = VK_IMAGE_ASPECT_COLOR_BIT;
    left.gpu_written = 1;
    left.gpu_levels = 3;
    left.owned = std::make_unique<std::vector<cg::Img::Owned>>();
    left.owned->push_back({0, 0, 1, 0, nullptr});
    left.owned->push_back({1, 0, 2, 0, nullptr});
    right.d.addr = pool.addr + 4080, right.d.size = 32;
    v.imgs.emplace(1, &left);
    v.imgs.emplace(2, &right);
    struct Marks { uint64_t page; int polls; } marks{pool.addr, 0};
    v.host.user = &marks;
    v.host.written = [](void *user, uint64_t addr, uint64_t size, uint64_t *pages, uint64_t max) -> uint64_t {
        auto &m = *static_cast<Marks *>(user);
        ++m.polls;
        if (!max || m.page < addr || m.page >= addr + size) return 0;
        pages[0] = m.page;
        m.page = 0;
        return 1;
    };
    cg::vk_img_collect_marks(&v);
    T_EQ_U64(marks.polls, 1);
    T_CHECK(left.dirty && right.dirty && !marks.page);
    T_CHECK((*left.owned)[0].changed && !(*left.owned)[1].changed);
    T_EQ_U64(left.gpu_levels, 3);
    left.dirty = right.dirty = 0;
    cg::vk_img_collect_marks(&v);
    T_CHECK(!left.dirty && !right.dirty && marks.polls == 2);

    // A renderer writeback invalidates other views of storage without overruling an image's GPU-owned level.
    cg::LevelLayout mip;
    T_CHECK(cg::level_layout(&left.d, 1, &mip));
    cg::vk_img_mark_storage(&v, left.d.addr + mip.offset, mip.size, cg::TEX_WRITEBACK, &right);
    T_CHECK(!left.dirty && left.gpu_levels == 3);

    // A precise fill and a later shader write to the whole pool share one part marker.
    cg::vk_mem_import_written(&v, &v.pools[0], pool.addr, 16);
    T_EQ_U64(left.gpu_levels, 3);
    T_CHECK(!right.dirty);
    cg::vk_mem_import_written(&v, &v.pools[0]);
    T_EQ_U64(v.import_write_epoch, 1);
    T_CHECK(right.dirty && left.dirty && left.gpu_levels == 3 && !(*left.owned)[1].changed);
    right.dirty = 0;
    cg::vk_mem_import_written(&v, &v.pools[0], right.d.addr, 1);
    T_CHECK(right.dirty && left.dirty);
}

void import_standin_descriptor_test() {
    CgCoreConfig cfg{};
    cfg.device = CG_DEVICE_VULKAN;
    cfg.mem_mode = CG_MEM_MIRROR;
    CgCoreHost host{nullptr, nullptr, quiet};
    const char *why = "";
    cg::Backend *be = cg::vk_backend_new(&cfg, &host, &why);
    T_CHECK(be);
    if (!be) return;
    auto *v = static_cast<cg::Vk *>(be->self);
    if (v->pool_sets.size() < 2) { be->destroy(v); return; }
    v->strict_import = true;
    v->pool_sync_all = false;
    cg::Bindless bt;
    cg::vk_cmd_begin(v);
    cg::vk_pool_sync(v, v->cur_cb, bt);
    const uint32_t first = v->pool_cur;
    v->pool_sets[first].fence = 1;
    T_EQ_U64(cg::vk_cmd_submit(v, 1, true), VK_SUCCESS);

    // Slot 3 is still the stand-in in the first descriptor copy.
    T_CHECK(!v->pool_used_samp[3]);
    CgSampler s{};
    s.max_anisotropy = 2;
    bt.set_sampler(3, &s);
    cg::vk_cmd_begin(v);
    static PFN_vkUpdateDescriptorSets update;
    static VkDescriptorSet old;
    static bool rewrote_old;
    update = cg::vkUpdateDescriptorSets;
    old = v->pool_sets[first].set;
    rewrote_old = false;
    cg::vkUpdateDescriptorSets = +[](VkDevice dev, uint32_t n, const VkWriteDescriptorSet *w,
                                     uint32_t copies, const VkCopyDescriptorSet *cp) {
        for (uint32_t i = 0; i < n; ++i) rewrote_old |= w[i].dstSet == old;
        update(dev, n, w, copies, cp);
    };
    cg::vk_pool_sync(v, v->cur_cb, bt);
    cg::vkUpdateDescriptorSets = update;
    T_CHECK(v->pool_cur != first && v->pool_used_samp[3]);
    T_CHECK(!rewrote_old);
    T_EQ_U64(v->pool_sets[first].fence, 1);

    // Exhaust the copies during one recording, as several late descriptor recoveries can do.
    cg::Batch batch{};
    batch.fence = 2;
    v->batch = &batch;
    for (auto &copy : v->pool_sets) {
        copy.fence = batch.fence;
        v->cmds[(size_t)v->cur_cmd].pool_bindings |= 1u << (&copy - v->pool_sets.data());
    }
    const uint64_t seq = v->seq_submitted;
    bt.set_sampler(4, &s);
    cg::vk_pool_sync(v, v->cur_cb, bt);
    T_CHECK(v->seq_submitted > seq && v->pool_used_samp[4]);
    for (const auto &copy : v->pool_sets) T_EQ_U64(copy.fence, 0);
    T_EQ_U64(cg::vk_cmd_submit(v, batch.fence, true), VK_SUCCESS);
    v->batch = nullptr;
    be->destroy(v);
}

static void import_copy_coverage_test() {
    auto pages = std::make_unique<cg::WritebackPages>();
    static_assert(cg::WritebackPages::capacity == 65536);
    uint64_t granules[5] = {53};
    for (size_t i = 1; i < std::size(granules); ++i) {
        granules[i] = granules[i - 1] + 1;
        while (pages->bucket(granules[i]) != pages->bucket(granules[0])) ++granules[i];
    }
    for (uint64_t g : granules) {
        const uint64_t base = g << cg::WritebackPages::shift;
        pages->add(g, base + 4095, base + 4097, false);
    }
    for (size_t i = 0; i < 4; ++i) {
        const uint64_t g = granules[i], base = g << cg::WritebackPages::shift;
        T_EQ_U64(pages->probe(g, base, base + 1), 1);
        T_EQ_U64(pages->probe(g, base + 4096, base + 4097), 1);
        T_EQ_U64(pages->probe(g, base + 8192, base + 8193), 0);
    }
    const uint64_t fifth = granules[4], base = fifth << cg::WritebackPages::shift;
    T_EQ_U64(pages->probe(fifth, base + 8192, base + 8193), 2);
    T_CHECK(pages->hits(fifth, base + 8192, base + 8193));
    pages->clear(granules[0]);
    pages->add(fifth, base + 4096, base + 4097, true);
    T_EQ_U64(pages->probe(fifth, base, base + 1), 2);

    const uint64_t fourth = granules[3], other = fourth << cg::WritebackPages::shift;
    pages->add(fourth, other + 8192, other + 8193, true);
    T_EQ_U64(pages->probe(fourth, other, other + 1), 1);
    T_EQ_U64(pages->probe(fourth, other + 8192, other + 8193), 1);

    pages->clear(fifth);
    pages->add(fifth, base + 4096, base + 4097, false);
    T_CHECK(!pages->hits(fifth, base, base + 1));
    T_EQ_U64(pages->probe(fifth, base + 4096, base + 4097), 1);

    constexpr uint64_t page = 4096;
    const auto probe_page = [&](unsigned p) { return pages->probe(fifth, base + p * page, base + p * page + 1); };
    // A full bucket falls back to the coarse bit until a complete mask can be inserted.
    pages->set_mask(fifth, 0);
    pages->set_mask(granules[0], 1);
    pages->set_mask(fifth, 3);
    T_EQ_U64(probe_page(0), 2);
    pages->set_mask(granules[0], 0);
    pages->set_mask(fifth, 3);
    T_EQ_U64(probe_page(0), 1);
    T_EQ_U64(probe_page(1), 1);
    T_EQ_U64(probe_page(2), 0);

    constexpr uint64_t boundary = 1ull << cg::WritebackPages::shift;
    const uint64_t marked = 3;
    for (uint64_t tracked : {0, 1}) {
        pages->add(tracked, boundary - 1, boundary + 1, false);
        T_EQ_U64(pages->probe_range<false>(&marked, boundary - 1, boundary + 1), tracked ? 2 : 1);
        T_EQ_U64(pages->probe_range<true>(&marked, boundary - 1, boundary + 1), 3);
        pages->clear(tracked);
    }

    constexpr uint64_t tracked = 7, start = tracked * boundary;
    const auto probe = [&](unsigned p) { return pages->probe(tracked, start + p * page, start + (p + 1) * page); };
    cg::WritebackGranule tracker;
    uint64_t bits = 0;
    tracker.ref_image(pages.get(), &bits, tracked, start, start + 2 * page, true);
    tracker.ref_image(pages.get(), &bits, tracked, start + page, start + 3 * page, true);
    T_EQ_U64(bits, 1ull << tracked);
    T_EQ_U64(probe(0), 1);
    T_EQ_U64(probe(1), 1);
    T_EQ_U64(probe(2), 1);
    tracker.ref_image(pages.get(), &bits, tracked, start, start + 2 * page, false);
    T_EQ_U64(probe(0), 0);
    T_EQ_U64(probe(1), 1);
    T_EQ_U64(probe(2), 1);
    tracker.add_hint(pages.get(), &bits, tracked, start + 3 * page, start + 4 * page);
    T_EQ_U64(probe(3), 1);
    tracker.clear_hint(pages.get(), &bits, tracked);
    T_EQ_U64(probe(3), 0);
    T_EQ_U64(probe(1), 1);
    T_EQ_U64(probe(2), 1);
    tracker.ref_image(pages.get(), &bits, tracked, start + page, start + 3 * page, false);
    T_EQ_U64(bits, 0);
    T_EQ_U64(probe(1), 2);
}

static void desktop_import_ranges_test() {
    auto holder = std::make_unique<cg::Vk>();
    auto *v = holder.get();
    v->mem_mode = CG_MEM_IMPORT;
    v->desktop_import_ranges = v->import_stats = true;
    v->pools.resize(2);
    auto &p = v->pools[0], &alias = v->pools[1];
    p.addr = 0x20000, p.size = 0x20000, p.kind = cg::POOL_IMPORTED, p.cpu_visible = true;
    alias.addr = 0x30000, alias.size = 0x20000, alias.kind = cg::POOL_IMPORTED, alias.cpu_visible = true;
    v->import_direct_overlap = true;
    cg::vk_mem_import_written(v, &p, alias.addr + 8, 4, true);
    T_EQ_U64(cg::vk_mem_import_writer(v, alias.addr, 8, &alias), 0);
    T_EQ_U64(cg::vk_mem_import_writer(v, alias.addr, 9, &alias), 1);
    T_CHECK(cg::vk_mem_import_word_ready(v, alias, alias.addr + 12));
    T_CHECK(!cg::vk_mem_import_word_ready(v, alias, alias.addr + 11));

    p.buf = (VkBuffer)(uintptr_t)1;
    v->pool_writable_texels = {1};
    v->pool_texel_addr = {p.addr + 64};
    v->pool_texel_write_size = {16};
    v->pool_texel_write_buffer = {p.buf};
    cg::vk_mem_import_texel_written(v, -1);
    T_EQ_U64(cg::vk_mem_import_writer(v, p.addr + 79, 4), 1);
    T_EQ_U64(cg::vk_mem_import_writer(v, p.addr + 80, 4), 0);
    cg::vk_mem_import_written(v, nullptr);
    T_EQ_U64(cg::vk_mem_import_writer(v, p.addr + 80, 4), 1);

    v->seq_submitted = v->import_cpu_done = 1;
    T_EQ_U64(cg::vk_mem_import_writer(v, p.addr + 80, 4), 0);
    v->import_ledger_cap = 1;
    for (unsigned i = 0; i < 16; ++i) cg::vk_mem_import_written(v, &p, p.addr + i * 16, 4);
    T_CHECK(v->import_ledger_stats.cap_hits);
    T_CHECK(!cg::vk_mem_import_word_ready(v, alias, alias.addr + 128));
    v->seq_submitted = v->import_cpu_done = 2;
    v->desktop_import_ranges = false;
    cg::vk_mem_import_written(v, &p, p.addr, 4);
    T_EQ_U64(cg::vk_mem_import_writer(v, p.addr + 80, 4), 3);
}

#ifndef __PROSPERO__
static void desktop_import_submit_test() {
    CgCoreConfig cfg{};
    cfg.device = CG_DEVICE_VULKAN, cfg.mem_mode = CG_MEM_IMPORT, cfg.mem_no_placed = 1;
    CgCoreHost host{nullptr, nullptr, quiet};
    const char *why = nullptr;
    cg::Backend *be = cg::vk_backend_new(&cfg, &host, &why);
    T_CHECK(be);
    if (!be) return;
    auto *v = static_cast<cg::Vk *>(be->self);
    be->pool_add(v, A(0), MEM_BYTES, CG_POOL_CPU_VISIBLE, nullptr);
    if (v->pools.empty() || v->pools[0].kind != cg::POOL_IMPORTED) {
        puts("t_core_vk: desktop IMPORT submission skipped (no host import)");
        be->destroy(v);
        return;
    }
    const auto &p = v->pools[0];
    const char *setting = getenv("CG_VK_IMPORT_RANGES");
    T_CHECK(v->desktop_import_ranges == (setting && atoi(setting) != 0));
    v->desktop_import_ranges = true;
    const uint64_t word = A(0x4000);
    uint8_t saved[4];
    memcpy(saved, mem + 0x4000, sizeof saved);
    for (uint64_t fence = 1; fence <= 2; ++fence) {
        cg::vk_cmd_begin(v);
        const uint64_t seq = v->seq_submitted + 1;
        if (fence == 2) v->import_ledger_cap = 1;
        cg::vkCmdFillBuffer(v->cur_cb, p.buf, word - p.addr, 4, (uint32_t)fence * 0x01010101);
        cg::vk_mem_import_written(v, &p, word, 4);
        T_EQ_U64(cg::vk_cmd_submit(v, fence, true), VK_SUCCESS);
        T_EQ_U64(cg::vk_mem_import_writer(v, word, 4), seq);
        T_EQ_U64(cg::vk_mem_import_writer(v, word + 4, 4), fence == 1 ? 0 : seq);
        T_CHECK(cg::vk_mem_import_cpu(v, seq, cg::IMPORT_WAIT_ENCODE));
        T_EQ_U64(mem[0x4000], fence);
        T_CHECK(cg::vk_mem_import_word_ready(v, p, word));
    }
    be->destroy(v);
    memcpy(mem + 0x4000, saved, sizeof saved);
}
#endif

static void import_coarse_ledger_test() {
    auto holder = std::make_unique<cg::Vk>();
    auto *v = holder.get();
    v->strict_import = v->coarse_ledger = v->import_stats = true;
    v->mem_mode = CG_MEM_IMPORT;
    v->pools.resize(2);
    auto &p = v->pools[0], &alias = v->pools[1];
    p.addr = A(0x20000), p.size = 0x20000, p.kind = cg::POOL_IMPORTED, p.cpu_visible = true;
    alias.addr = A(0x30000), alias.size = 0x20000, alias.kind = cg::POOL_IMPORTED, alias.cpu_visible = true;
    v->seq_submitted = 63;
    cg::vk_mem_import_written(v, &p, p.addr, 4, false);
    T_EQ_U64(v->import_write_ranges.size(), 0);
    T_EQ_U64(cg::vk_mem_import_writer(v, p.addr + 8, 4, &p), 64);
    v->seq_submitted = 64;
    cg::vk_mem_import_written(v, &p, p.addr, 4, false);
    T_EQ_U64(cg::vk_mem_import_writer(v, p.addr + 8, 4, &p), 65);
    T_EQ_U64(v->import_ledger_stats.promotions, 1);
    T_EQ_U64(v->import_ledger_stats.possible_extra_cuts, 1);
    v->seq_submitted = v->import_cpu_done = 65;
    cg::vk_mem_import_written(v, &p, p.addr, 4, false);
    T_EQ_U64(cg::vk_mem_import_writer(v, p.addr + 8, 4, &p), 65);
    T_EQ_U64(cg::vk_mem_import_writer(v, p.addr, 4, &p), 66);
    v->import_direct_overlap = true;
    cg::vk_mem_import_written(v, &alias, alias.addr, 4, false);
    T_EQ_U64(cg::vk_mem_import_writer(v, alias.addr, 4, &p), 66);
    v->import_ledger_cap = v->import_ledger_stats.peak + sizeof(CgRange) * 2;
    for (uint64_t i = 1; i < 32; ++i) cg::vk_mem_import_written(v, &p, p.addr + i * 16, 4, false);
    T_EQ_U64(v->import_global_coarse_seq, 66);
    T_EQ_U64(v->import_write_ranges.size(), 0);
    T_CHECK(v->import_ledger_stats.cap_hits);
    T_CHECK(v->import_ledger_stats.peak <= v->import_ledger_cap);
    T_EQ_U64(cg::vk_mem_import_writer(v, alias.addr + alias.size - 4, 4, &alias), 66);
    v->seq_submitted = v->import_cpu_done = 66;
    T_CHECK(cg::vk_mem_import_word_ready(v, alias, alias.addr));
}

void import_scaled_writer_test() {
    CgCoreConfig cfg{};
    cfg.device = CG_DEVICE_VULKAN;
    cfg.mem_mode = CG_MEM_IMPORT, cfg.mem_no_placed = 1;
    CgCoreHost host{nullptr, written, quiet};
    const char *why = "";
    cg::Backend *be = cg::vk_backend_new(&cfg, &host, &why);
    T_CHECK(be);
    if (!be) return;
    auto *v = static_cast<cg::Vk *>(be->self);
    be->pool_add(v, A(0), MEM_BYTES, CG_POOL_CPU_VISIBLE, nullptr);
    if (v->pools.empty() || v->pools[0].kind != cg::POOL_IMPORTED) {
        puts("t_core_vk: scaled writer skipped (no host import)");
        be->destroy(v);
        return;
    }
    v->strict_import = true;
    CgImage small = image();
    small.width = small.height = 32;
    small.stride = 128;
    small.size = small.layer_size = 4096;
    for (uint64_t i = 0; i < 128; ++i) {
        small.addr = A(i * 4096);
        T_CHECK(cg::vk_img_get(v, &small, 0));
    }
    small.addr = A(IMG_OFF);
    T_CHECK(cg::vk_img_get(v, &small, 0));
    CgImage large = image();
    large.addr = A(2 * IMG_OFF);
    large.width = 1024, large.height = 512;
    large.stride = 4096;
    large.size = large.layer_size = 2 * IMG_OFF;
    T_CHECK(cg::vk_img_get(v, &large, 0));

    cg::Batch batch{};
    batch.profile_import = true;
    batch.fence = 1;
    v->batch = &batch;
    cg::vk_cmd_begin(v);
    constexpr uint64_t count = 8193, a = 0xc0000, b = 0x140000;
    const auto &pool = v->pools[0];
    const uint64_t seq = v->seq_submitted + 1;
    for (uint64_t i = count; i--;) {
        cg::vk_mem_import_written(v, &pool, A(a + i * 16), 4, true);
        cg::vk_mem_import_written(v, &pool, A(b + i * 16), 4, true);
    }
    // Query both a sorted run and the pending tail before sealing. The four-byte
    // writes deliberately leave neighbouring bytes and pages in the same import.
    T_EQ_U64(cg::vk_mem_import_writer(v, A(a + (count - 1) * 16), 4), seq);
    T_EQ_U64(cg::vk_mem_import_writer(v, A(b), 4), seq);
    T_CHECK(!cg::vk_mem_import_word_ready(v, pool, A(b + 1)));
    T_CHECK(cg::vk_mem_import_word_ready(v, pool, A(b + 4)));
    T_EQ_U64(cg::vk_mem_import_writer(v, A(b + 4), 12), 0);
    T_EQ_U64(cg::vk_mem_import_writer(v, A(b + 4), 13), seq);
    T_EQ_U64(cg::vk_cmd_submit(v, batch.fence, true), VK_SUCCESS);
    T_EQ_U64(cg::vk_mem_import_writer(v, A(b), 4), seq);
    T_EQ_U64(cg::vk_mem_import_writer(v, A(b + 4), 4), 0);
    v->batch = nullptr;
    const auto &m = batch.import_frame;
    printf("t_core_vk: IMPORT scaled writer: %llu searches, %llu candidates, %llu intervals moved, %llu sealed\n",
           (unsigned long long)m[cg::IF_IMAGE_SEARCHES], (unsigned long long)m[cg::IF_IMAGE_CANDIDATES],
           (unsigned long long)m[cg::IF_INTERVAL_MOVED], (unsigned long long)m[cg::IF_INTERVAL_SEALED]);
    T_EQ_U64(m[cg::IF_INTERVAL_SEALED], count * 2);
    T_EQ_U64(m[cg::IF_IMAGE_SEARCHES], 2);
    T_EQ_U64(m[cg::IF_IMAGE_CANDIDATES], 0);
    T_CHECK(m[cg::IF_INTERVAL_MOVED] <= 32768);
    printf("t_core_vk: IMPORT scaled writer: %llu tree nodes, %llu interval bytes, %llu index bytes, "
           "%llu sort entries, %llu scratch bytes, %.3f ms sort/merge\n",
           (unsigned long long)m[cg::IF_INDEX_NODES], (unsigned long long)m[cg::IF_INTERVAL_BYTES],
           (unsigned long long)m[cg::IF_INDEX_BYTES], (unsigned long long)m[cg::IF_SORT_ENTRIES],
           (unsigned long long)m[cg::IF_LEDGER_SCRATCH], m[cg::IF_INTERVAL_SORT] / 1e6);
    T_CHECK(m[cg::IF_LEDGER_SCRATCH] <= (cg::Vk::IMPORT_WRITE_RUNS - 1) * cg::Vk::IMPORT_WRITE_RUN * sizeof(CgRange));
    T_EQ_U64(m[cg::IF_INDEX_GROWTH], 1);

    cg::Batch visibility{};
    visibility.profile_import = true;
    v->batch = &visibility;
    T_CHECK(cg::vk_mem_import_cpu(v, seq, cg::IMPORT_WAIT_SNAPSHOT));
    cg::vk_cmd_begin(v);
    // Put the word across a page boundary outside the earlier recording's ranges.
    const uint64_t word = A(0x17fffe);
    T_CHECK(cg::vk_mem_import_word_ready(v, pool, word));
    T_EQ_U64(visibility.import_frame[cg::IF_WORD_CACHE_MISS], 0);   // the completed-part fast path skips the cache
    cg::vk_mem_import_written(v, &pool, word + 4, 4);
    T_CHECK(cg::vk_mem_import_word_ready(v, pool, word));   // prime the cache while this part has a writer
    cg::vk_mem_import_written(v, &pool, word + 12, 4);
    for (unsigned i = 0; i < 1000; ++i) T_CHECK(cg::vk_mem_import_word_ready(v, pool, word));
    cg::vk_mem_import_written(v, &pool, word + 3, 1);
    T_CHECK(!cg::vk_mem_import_word_ready(v, pool, word));
    T_CHECK(cg::vk_mem_import_word_ready(v, pool, word + 16));
    cg::vk_mem_import_written(v, nullptr);
    T_CHECK(!cg::vk_mem_import_word_ready(v, pool, word + 16));
    T_EQ_U64(cg::vk_cmd_submit(v, 2, true), VK_SUCCESS);
    T_CHECK(cg::vk_mem_import_cpu(v, v->seq_submitted, cg::IMPORT_WAIT_SNAPSHOT));
    T_CHECK(cg::vk_mem_import_word_ready(v, pool, word));
    T_EQ_U64(visibility.import_frame[cg::IF_WORD_CACHE_HIT], 1000);
    T_EQ_U64(visibility.import_frame[cg::IF_WORD_CACHE_MISS], 4);
    T_EQ_U64(visibility.import_frame[cg::IF_INDEX_GROWTH], 0);
    printf("t_core_vk: IMPORT word visibility: %llu hits, %llu misses\n",
           (unsigned long long)visibility.import_frame[cg::IF_WORD_CACHE_HIT],
           (unsigned long long)visibility.import_frame[cg::IF_WORD_CACHE_MISS]);
    v->batch = nullptr;
    // Stable bindings alternate between four nonadjacent address ranges in one part.
    constexpr unsigned publications = 4096;
    for (bool use_memo : {false, true}) {
        cg::Batch repeated{};
        repeated.profile_import = true;
        const uint64_t fence = use_memo ? 4 : 3;
        v->batch = &repeated;
        cg::vk_cmd_begin(v);
        const uint64_t begin = plat_now_ns();
        for (unsigned i = 0; i < publications; ++i) {
            if (!use_memo) v->import_memo_part = 0;
            cg::vk_mem_import_written(v, &pool, A(0x190000 + (i & 3) * 64), 4, true);
        }
        const double ms = (plat_now_ns() - begin) / 1e6;
        T_EQ_U64(cg::vk_mem_import_writer(v, A(0x190000 + 2 * 64), 4), v->seq_submitted + 1);
        T_EQ_U64(cg::vk_mem_import_writer(v, A(0x190004), 4), v->import_cpu_done);
        T_EQ_U64(cg::vk_cmd_submit(v, fence, true), VK_SUCCESS);
        T_EQ_U64(repeated.import_frame[cg::IF_INTERVAL_SEALED], 4);
        const uint64_t repeats = repeated.import_frame[cg::IF_SHADER_REPEAT];
        T_EQ_U64(repeats, use_memo ? publications - 4 : 0);
        printf("t_core_vk: strict IMPORT stable bindings %s: %llu publications, 4 sealed, %.3f ms\n",
               use_memo ? "cached" : "control", (unsigned long long)(publications - repeats), ms);
        v->batch = nullptr;
    }
    // Overlapping ranges and gaps from dynamically indexed writable texel slots.
    constexpr unsigned slots = 8192, groups = 64;
    constexpr uint64_t texel_base = 0x1a0000, texel_step = 128, span = 32;
    v->pool_texel_addr.resize(slots);
    v->pool_texel_write_size.resize(slots, span / 2);
    v->pool_texel_write_buffer.resize(slots, pool.buf);
    v->pool_writable_texels.resize(slots / 64, UINT64_MAX);
    for (unsigned slot = 0; slot < slots; ++slot)
        v->pool_texel_addr[slot] = A(texel_base + (slot % groups) * texel_step + ((slot / groups) & 1) * (span / 2));
    for (unsigned trial = 0; trial < 3; ++trial) {
        const bool grouped = trial != 0;
        const uint64_t fence = 5 + trial;
        cg::Batch sweep{};
        sweep.profile_import = true;
        v->batch = &sweep;
        cg::vk_cmd_begin(v);
        const uint64_t start = plat_now_ns();
        if (grouped) cg::vk_mem_import_texel_written(v, -1);
        else for (unsigned slot = 0; slot < slots; ++slot) cg::vk_mem_import_texel_written(v, slot);
        const double ms = (plat_now_ns() - start) / 1e6;
        uint64_t writer = v->seq_submitted + 1;
        T_EQ_U64(cg::vk_mem_import_writer(v, A(texel_base + span - 1), 1, &pool), writer);
        T_EQ_U64(cg::vk_mem_import_writer(v, A(texel_base + span), 1, &pool), v->import_cpu_done);
        T_CHECK(cg::vk_mem_import_pending(v, &pool));
        cg::PoolBuf independent{};
        T_CHECK(!cg::vk_mem_import_pending(v, &independent));
        v->import_direct_overlap = true;
        T_CHECK(cg::vk_mem_import_pending(v, &independent));
        v->import_direct_overlap = false;
        T_EQ_U64(cg::vk_cmd_submit(v, fence, true), VK_SUCCESS);
        T_EQ_U64(sweep.import_frame[cg::IF_INTERVAL_SEALED], groups);
        T_EQ_U64(sweep.import_frame[cg::IF_SHADER_RANGES], grouped ? groups : slots);
        printf("t_core_vk: strict IMPORT dynamic texels %s: %llu publications, %u sealed, %.3f ms\n",
               trial == 0 ? "control" : trial == 1 ? "cold cache" : "warm cache", (unsigned long long)sweep.import_frame[cg::IF_SHADER_RANGES], groups, ms);
        // A batch wait observes completion without an import_cpu wait. The normal
        // command harvest must then advance CPU visibility independently of readbacks.
        T_EQ_U64(cg::vk_wait(v, fence, "dynamic_texel_fixture"), VK_SUCCESS);
        cg::vk_cmd_begin(v);
        T_CHECK(v->import_cpu_done >= writer);
        T_CHECK(!cg::vk_mem_import_pending(v, &pool));
        T_EQ_U64(cg::vk_cmd_submit(v, 0, true), VK_SUCCESS);
        v->batch = nullptr;
    }
    v->pool_writable_texels.front() = 0;
    v->pool_writable_texels[1] = 0;
    ++v->mirror_texel_epoch;
    T_EQ_U64(cg::vk_mem_import_texel_ranges(v).size(), groups);
    v->pool_writable_texels.resize(1);
    v->pool_writable_texels.front() = 1;
    ++v->mirror_texel_epoch;
    auto remaining = cg::vk_mem_import_texel_ranges(v);
    T_EQ_U64(remaining.size(), 1);
    if (!remaining.empty()) T_EQ_U64(remaining.front().physical.size, span / 2);
    // C65 checked each possible writable span on a descriptor rebind. Compare
    // that control with checking the actual owned footprints once instead.
    small.addr = A(texel_base);
    cg::Img *owner = cg::vk_img_get(v, &small, 0);
    T_CHECK(owner);
    if (owner) {
        cg::vk_img_gpu_wrote(v, owner, 0);
        for (unsigned slot = 0; slot < slots; ++slot)
            v->pool_texel_addr[slot] = A(texel_base + slot * 32);
        v->pool_writable_texels.assign(slots / 64, UINT64_MAX);
        ++v->mirror_texel_epoch;
        const auto occupied = cg::vk_mem_import_texel_ranges(v);
        T_EQ_U64(occupied.size(), slots);
        constexpr unsigned rebinds = 256;
        uint64_t old_hits = 0, new_hits = 0;
        const auto start = plat_now_ns();
        for (unsigned i = 0; i < rebinds; ++i)
            for (const auto &range : occupied)
                old_hits += cg::vk_img_import_has_owner(v, range.physical.addr, range.physical.size);
        const auto middle = plat_now_ns();
        std::vector<CgRange> hits;
        for (unsigned i = 0; i < rebinds; ++i) {
            hits.clear();
            cg::vk_img_import_texel_owners(v, hits);
            new_hits += hits.size();
        }
        const auto end = plat_now_ns();
        T_CHECK(old_hits > rebinds);
        T_EQ_U64(new_hits, rebinds);
        printf("t_core_vk: texel ownership over %u binds: C65 %.3f ms, reverse %.3f ms\n",
               rebinds, (middle - start) / 1e6, (end - middle) / 1e6);
    }
    be->destroy(v);
}

void import_shader_image_gap_test() {
    CgCoreConfig cfg{};
    cfg.device = CG_DEVICE_VULKAN;
    cfg.mem_mode = CG_MEM_IMPORT, cfg.mem_no_placed = 1;
    CgCoreHost host{nullptr, written, quiet};
    const char *why = "";
    cg::Backend *be = cg::vk_backend_new(&cfg, &host, &why);
    T_CHECK(be);
    if (!be) return;
    auto *v = static_cast<cg::Vk *>(be->self);
    be->pool_add(v, A(0), 262144, CG_POOL_CPU_VISIBLE, nullptr);
    if (v->pools.empty() || v->pools[0].kind != cg::POOL_IMPORTED) {
        puts("t_core_vk: shader image gap skipped (no host import)");
        be->destroy(v);
        return;
    }
    v->strict_import = true;
    v->coarse_ledger = false;  // Check exact byte ranges.
    const auto *pool = &v->pools[0];
    auto write = [&](uint64_t addr) { cg::vk_mem_import_written(v, pool, addr, 4, true); };
    auto *first = [&] {
        CgImage d = image();
        d.addr = A(0);
        return cg::vk_img_get(v, &d, 0);
    }();
    T_CHECK(first);
    CgImage distant = image();
    distant.addr = A(131072);
    distant.width = distant.height = 128;
    distant.stride = 512;
    distant.size = distant.layer_size = 65536;
    T_CHECK(cg::vk_img_get(v, &distant, 0));

    cg::Batch cold{}, warm{};
    cold.profile_import = warm.profile_import = true;
    v->batch = &cold;
    for (unsigned i = 0; i < 256; ++i) {
        v->img_gap_gen = 0;
        write(A(32768 + i * 16));
    }
    v->img_gap_gen = 0;
    v->import_memo_part = 0;
    v->batch = &warm;
    for (unsigned i = 0; i < 256; ++i) write(A(32768 + i * 16));
    T_EQ_U64(cold.import_frame[cg::IF_IMAGE_SEARCHES], 256);
    T_EQ_U64(warm.import_frame[cg::IF_IMAGE_SEARCHES], 1);
    T_EQ_U64(warm.import_frame[cg::IF_IMAGE_GAP_HITS], 255);
    T_EQ_U64(cold.import_frame[cg::IF_IMAGE_CANDIDATES], 0);
    T_EQ_U64(warm.import_frame[cg::IF_IMAGE_CANDIDATES], 0);
    T_EQ_U64(cg::vk_mem_import_writer(v, A(32768), 4), v->seq_submitted + 1);
    T_EQ_U64(cg::vk_mem_import_writer(v, A(32768 + 4), 4), 0);
    printf("t_core_vk: IMPORT image gap: %llu -> %llu searches, %llu -> %llu candidates for 256 writes (%llu gap hits)\n",
           (unsigned long long)cold.import_frame[cg::IF_IMAGE_SEARCHES], (unsigned long long)warm.import_frame[cg::IF_IMAGE_SEARCHES],
           (unsigned long long)cold.import_frame[cg::IF_IMAGE_CANDIDATES],
           (unsigned long long)warm.import_frame[cg::IF_IMAGE_CANDIDATES],
           (unsigned long long)warm.import_frame[cg::IF_IMAGE_GAP_HITS]);

    CgImage d = image();
    d.addr = A(32768);
    auto *added = cg::vk_img_get(v, &d, 0);
    T_CHECK(added);
    if (added) {
        cg::vk_img_retire_upload(v, added, 0);  // model the pending upload consumed by an overwrite
        write(d.addr);
        T_EQ_U64(added->dirty_levels, 1);
        cg::vk_img_retire_upload(v, added, 0);
        T_CHECK(!added->dirty);
        write(d.addr);                         // same bytes and same recording part
        T_EQ_U64(added->dirty_levels, 1);
    }

    const uint64_t va = 0x6f00000000ull;
    cg::VirtMap map;
    map.pool_add(va, 65536, CG_POOL_VIRTUAL);
    map.map({va, A(65536), 8192});
    map.map({va + 8192, A(81920), 8192});
    be->pool_map(v, &map, va, 16384);
    d.addr = va;
    auto *split = cg::vk_img_get(v, &d, 0);
    T_CHECK(split && split->runs && split->runs->size() == 2);
    if (split && split->runs && split->runs->size() == 2) {
        write(A(98304));                        // caches a gap beyond the current split runs
        T_CHECK(v->img_gap_gen == v->imgs_gen && std::any_of(std::begin(v->img_gaps), std::end(v->img_gaps), [](const CgRange &g) {
            return A(98304) >= g.addr && A(98304) + 4 <= g.addr + g.size;
        }));
        map.map({va + 8192, A(98304), 8192});
        be->pool_map(v, &map, va + 8192, 8192);
        cg::vk_img_retire_upload(v, split, 0);
        write(A(98304));
        T_EQ_U64(split->dirty_levels, 1);
    }
    v->batch = nullptr;
    be->destroy(v);
}

#ifndef __PROSPERO__
void layout_failure_test(bool strict) {
    CgCoreConfig cfg{};
    cfg.device = CG_DEVICE_VULKAN;
    CgCoreHost host{nullptr, nullptr, quiet};
    const char *why = "";
    cg::Backend *be = cg::vk_backend_new(&cfg, &host, &why);
    T_CHECK(be);
    if (!be) return;
    auto *v = static_cast<cg::Vk *>(be->self);
    v->strict_import = strict;
    v->push_range_reuse = true;
    v->has_mesh = v->has_task = true;
    cg::Program p{};
    CgShaderReflection refl{};
    refl.push_constant_bytes = 4;
    p.st[CG_STAGE_TASK].present = p.st[CG_STAGE_MESH].present = true;
    p.st[CG_STAGE_TASK].refl = p.st[CG_STAGE_MESH].refl = &refl;

    const auto create = cg::vkCreatePipelineLayout;
    const auto destroy = cg::vkDestroyDescriptorSetLayout;
    static VkDescriptorSetLayout set0;
    static VkShaderStageFlags stages;
    static unsigned destroys;
    set0 = VK_NULL_HANDLE;
    destroys = 0;
    cg::vkCreatePipelineLayout = +[](VkDevice, const VkPipelineLayoutCreateInfo *info,
                                     const VkAllocationCallbacks *, VkPipelineLayout *) -> VkResult {
        T_EQ_U64(info->pushConstantRangeCount, 1);
        stages = info->pPushConstantRanges[0].stageFlags;
        if (set0) T_CHECK(info->pSetLayouts[0] == set0);
        set0 = info->pSetLayouts[0];
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    };
    cg::vkDestroyDescriptorSetLayout = +[](VkDevice, VkDescriptorSetLayout, const VkAllocationCallbacks *) {
        ++destroys;
    };
    const size_t before = v->interned_set_layouts.size();
    for (int attempt = 0; attempt < 2; ++attempt) {
        stages = 0;
        T_CHECK(!cg::vk_program_build(v, &p));
        T_EQ_U64(stages, VK_SHADER_STAGE_ALL_GRAPHICS | VK_SHADER_STAGE_TASK_BIT_EXT | VK_SHADER_STAGE_MESH_BIT_EXT);
        T_EQ_U64(v->interned_set_layouts.size(), before + 1);
        T_EQ_U64(destroys, 0);
    }
    cg::vkDestroyDescriptorSetLayout = destroy;
    cg::vkCreatePipelineLayout = create;
    p.st[CG_STAGE_TASK].refl = p.st[CG_STAGE_MESH].refl = nullptr;
    be->destroy(v);
}
#endif

void import_ordered_image_copy_test() {
    CgCoreConfig cfg{};
    cfg.device = CG_DEVICE_VULKAN;
    cfg.mem_mode = CG_MEM_IMPORT, cfg.mem_no_placed = 1;
    CgCoreHost host{nullptr, written, quiet};
    const char *why = "";
    cg::Backend *be = cg::vk_backend_new(&cfg, &host, &why);
    T_CHECK(be);
    if (!be) return;
    auto *v = static_cast<cg::Vk *>(be->self);
    be->pool_add(v, A(0), MEM_BYTES, CG_POOL_CPU_VISIBLE, nullptr);
    if (v->pools.empty() || v->pools[0].kind != cg::POOL_IMPORTED) {
        puts("t_core_vk: ordered image copy skipped (no host import)");
        be->destroy(v);
        return;
    }
    v->strict_import = true;
    CgImage d = image();
    d.stride += 32;
    d.size = d.layer_size = (uint64_t)d.stride * d.height;
    auto *im = cg::vk_img_get(v, &d, 0);
    T_CHECK(im);
    if (im) {
        cg::Batch batch{};
        batch.profile_import = true;
        v->batch = &batch;
        const auto &pool = v->pools[0];
        cg::vk_cmd_begin(v);
        const uint64_t submitted = v->seq_submitted;
        cg::vkCmdFillBuffer(v->cur_cb, pool.buf, d.addr - pool.addr, d.size, 0x34343434);
        cg::vk_barrier_all(v->cur_cb);
        cg::vkCmdFillBuffer(v->cur_cb, pool.buf, d.addr - pool.addr + d.stride, 4, 0x68686868);
        cg::vk_mem_import_written(v, &pool, d.addr, d.size);
        T_CHECK(cg::vk_img_prepare(v, v->cur_cb, im));
        T_EQ_U64(v->seq_submitted, submitted);
        T_EQ_U64(batch.import_frame[cg::IF_GPU_IMAGE_COPIES], 1);
        T_EQ_U64(batch.import_frame[cg::IF_IMAGE_CUTS], 0);
        T_EQ_U64(cg::vk_cmd_submit(v, 1, true), VK_SUCCESS);
        v->batch = nullptr;
        CgView view = whole();
        CgRegion region = {0, 0, 0, 64, 64, 1};
        uint8_t pixels[16384];
        T_CHECK(be->read_image(v, &d, &view, &region, pixels, 256, sizeof pixels));
        T_EQ_U64(pixels[0], 0x34);
        T_EQ_U64(pixels[256], 0x68);
        T_EQ_U64(pixels[260], 0x34);
    }
    be->destroy(v);
}

void import_tiled_image_refresh_test() {
    CgCoreConfig cfg{};
    cfg.device = CG_DEVICE_VULKAN;
    cfg.mem_mode = CG_MEM_IMPORT, cfg.mem_no_placed = 1;
    cfg.log_every = 1;
    CgCoreHost host{nullptr, written, [](void *, const char *line) {
        if (strstr(line, "import reasons frame=")) puts(line);
    }};
    const char *why = "";
    cg::Backend *be = cg::vk_backend_new(&cfg, &host, &why);
    T_CHECK(be);
    if (!be) return;
    auto *v = static_cast<cg::Vk *>(be->self);
    be->pool_add(v, A(0), MEM_BYTES, CG_POOL_CPU_VISIBLE, nullptr);
    if (v->pools.empty() || v->pools[0].kind != cg::POOL_IMPORTED) {
        puts("t_core_vk: tiled image refresh skipped (no host import)");
        be->destroy(v);
        return;
    }
    v->strict_import = v->import_stats = true;
    v->cur_frame = 0;
    const auto &pool = v->pools[0];

    uint64_t fence = 1;
    for (uint32_t format : {0x45u, 0x4eu, 0x01u}) {
        CgImage d = image();
        d.addr += format == 0x45 ? 12 : 256 * 1024 + 12;
        d.format = format;
        d.linear = 0;
        d.width = d.height = format == 0x45 ? 256 : 128;
        d.levels = format == 0x45 ? 2 : format == 0x01 ? 8 : 1;
        d.tile_h = 3;
        d.gob_order = format == 0x45 ? CG_GOB_SWITCH2 : CG_GOB_TX1;
        cg::LevelLayout layout[8];
        std::vector<uint8_t> expected[8];
        d.size = 0;
        for (unsigned l = 0; l < d.levels; ++l) {
            T_CHECK(cg::level_layout(&d, l, &layout[l]));
            const auto &L = layout[l];
            d.size += L.size;
            auto &want = expected[l];
            want.resize((size_t)L.row_bytes * L.h);
            for (size_t i = 0; i < want.size(); i++) want[i] = (uint8_t)((i * 73 + (i >> 7) + l * 19) % 251);
            cg::swizzle(&d, L, reinterpret_cast<uint8_t *>(uintptr_t(d.addr + L.offset)), 0, 1,
                        want.data(), L.row_bytes, want.size());
        }
        d.layer_size = d.size;
        auto *im = cg::vk_img_get(v, &d, 0);
        T_CHECK(im);
        if (!im) continue;
        cg::vk_cmd_begin(v);
        T_CHECK(cg::vk_img_prepare(v, v->cur_cb, im));
        T_EQ_U64(cg::vk_cmd_submit(v, fence++, true), VK_SUCCESS);
        T_CHECK(cg::vk_mem_import_cpu(v, v->seq_submitted, cg::IMPORT_WAIT_CPU_READ));

        // Exercise the same bytes first through the CPU hash path, then the ordered GPU refresh.
        for (unsigned mode = 0; mode < 3; ++mode) {
            v->import_gpu_detile = mode != 0;
            cg::Batch batch{};
            batch.profile_import = mode != 2;
            v->batch = &batch;
            cg::vk_cmd_begin(v);
            const uint64_t start = v->seq_submitted;
            for (unsigned l = 0; l < d.levels; ++l) {
                const auto &L = layout[l];
                const uint32_t x = std::min(mode == 1 ? 40u : 20u, (L.row_bytes - 1) & ~3u);
                const uint32_t y = std::min(11u, L.h - 1);
                const uint8_t value = 0xa0 + 8 * mode + l;
                const uint64_t off = L.offset + cg::bl_offset(L, x, y, 0);
                cg::vkCmdFillBuffer(v->cur_cb, pool.buf, d.addr - pool.addr + off, 4, 0x01010101u * value);
                memset(expected[l].data() + y * L.row_bytes + x, value, std::min(4u, L.row_bytes - x));
            }
            cg::vk_mem_import_written(v, &pool, d.addr, d.size, true);
            if (mode == 2) cg::vk_img_mark_storage(v, d.addr, layout[0].size, cg::TEX_CPU_MARK);
            T_CHECK(cg::vk_img_prepare(v, v->cur_cb, im));
            T_EQ_U64(v->seq_submitted - start, mode == 0);
            if (batch.profile_import) T_EQ_U64(batch.import_frame[cg::IF_HASH_MIPS], mode == 0 ? d.levels : 0);
            T_EQ_U64(v->import_detile_mips, mode == 0 ? 0 : d.levels);
            T_EQ_U64(v->import_detile_padded, mode != 0 && format == 0x01 ? 2 : 0);
            T_EQ_U64(v->import_detile_exact, mode == 2);
            T_EQ_U64(v->import_cpu_frame[cg::IMPORT_WAIT_IMAGE_SHADER].cuts, mode == 0);
            T_EQ_U64(v->import_cpu_frame[cg::IMPORT_WAIT_IMAGE_EXACT].cuts, 0);
            if (mode != 0) {
                T_EQ_U64(v->import_cpu_frame[cg::IMPORT_WAIT_IMAGE_SHADER].calls, 0);
                T_EQ_U64(v->import_cpu_frame[cg::IMPORT_WAIT_IMAGE_EXACT].calls, 0);
            }
            const uint64_t frame = fence;
            T_EQ_U64(cg::vk_cmd_submit(v, fence++, true), VK_SUCCESS);
            v->batch = nullptr;
            cg::vk_mem_import_stats_present(v, frame);
            for (unsigned l = 0; l < d.levels; ++l) {
                const auto &L = layout[l];
                CgView view = whole();
                view.base_level = l;
                CgRegion region = {0, 0, 0, int(d.width >> l), int(d.height >> l), 1};
                std::vector<uint8_t> actual(expected[l].size());
                T_CHECK(cg::vk_img_read(v, &d, &view, &region, actual.data(), L.row_bytes, actual.size(), false));
                T_CHECK(actual == expected[l]);
            }
        }
    }
    // 2D_ARRAY (target == 4, multi-layer) must also GPU-detile without cutting or waiting.
    {
        CgImage d = image();
        d.addr += 768 * 1024;
        d.target = 4;
        d.format = 0x25;   // RGBA8
        d.linear = 0;
        d.width = d.height = 4;
        d.depth = d.layers = 3;
        d.levels = 1;
        d.tile_h = 0;
        d.gob_order = CG_GOB_SWITCH2;
        cg::LevelLayout L{};
        T_CHECK(cg::level_layout(&d, 0, &L));
        d.layer_size = L.size;
        d.size = (uint64_t)d.layers * d.layer_size;
        std::vector<uint8_t> expected[3];
        for (uint32_t layer = 0; layer < 3; ++layer) {
            expected[layer].resize((size_t)L.row_bytes * L.h);
            for (size_t i = 0; i < expected[layer].size(); ++i)
                expected[layer][i] = (uint8_t)((layer * 53 + i * 17 + 9) & 0xff);
            cg::swizzle(&d, L, reinterpret_cast<uint8_t *>(uintptr_t(d.addr + (uint64_t)layer * d.layer_size)),
                        0, 1, expected[layer].data(), L.row_bytes, expected[layer].size());
        }
        auto *im = cg::vk_img_get(v, &d, 0);
        T_CHECK(im);
        if (im) {
            cg::vk_cmd_begin(v);
            T_CHECK(cg::vk_img_prepare(v, v->cur_cb, im));
            T_EQ_U64(cg::vk_cmd_submit(v, fence++, true), VK_SUCCESS);
            T_CHECK(cg::vk_mem_import_cpu(v, v->seq_submitted, cg::IMPORT_WAIT_CPU_READ));
            v->import_gpu_detile = true;
            cg::Batch batch{};
            batch.profile_import = true;
            v->batch = &batch;
            cg::vk_cmd_begin(v);
            const uint64_t start = v->seq_submitted;
            for (uint32_t layer = 0; layer < 3; ++layer) {
                const uint8_t val = (uint8_t)(0xc0 + layer * 13);
                const uint64_t off = (uint64_t)layer * d.layer_size + cg::bl_offset(L, 4, 1, 0);
                cg::vkCmdFillBuffer(v->cur_cb, pool.buf, d.addr - pool.addr + off, 4, 0x01010101u * val);
                memset(expected[layer].data() + L.row_bytes + 4, val, 4);
            }
            cg::vk_mem_import_written(v, &pool, d.addr, d.size, false);
            T_CHECK(cg::vk_img_prepare(v, v->cur_cb, im));
            T_EQ_U64(v->seq_submitted - start, 0);
            T_EQ_U64(v->import_detile_mips, 3);
            T_EQ_U64(v->import_detile_exact, 3);
            T_EQ_U64(v->import_cpu_frame[cg::IMPORT_WAIT_IMAGE_EXACT].cuts, 0);
            T_EQ_U64(v->import_cpu_frame[cg::IMPORT_WAIT_IMAGE_EXACT].calls, 0);
            const uint64_t frame = fence;
            T_EQ_U64(cg::vk_cmd_submit(v, fence++, true), VK_SUCCESS);
            v->batch = nullptr;
            cg::vk_mem_import_stats_present(v, frame);
            for (uint32_t layer = 0; layer < 3; ++layer) {
                CgView view = whole();
                view.target = 4, view.base_layer = layer, view.layers = 1;
                CgRegion region = {0, 0, 0, 4, 4, 1};
                std::vector<uint8_t> actual(expected[layer].size());
                T_CHECK(cg::vk_img_read(v, &d, &view, &region, actual.data(), L.row_bytes, actual.size(), false));
                T_CHECK(actual == expected[layer]);
            }
        }
    }
    // A ready sweep shares a scratch chunk across images and copies every mip.
    {
        CgImage images[2] = {image(), image()};
        cg::LevelLayout layouts[2][2]{};
        cg::Bindless bt;
        CgView view = whole();
        for (uint32_t i = 0; i < 2; ++i) {
            CgImage &d = images[i];
            d.addr += (1024 + i * 64) * 1024;
            d.levels = 2;
            d.linear = 0;
            d.size = 0;
            for (uint32_t l = 0; l < d.levels; ++l) {
                auto &L = layouts[i][l];
                T_CHECK(cg::level_layout(&d, l, &L));
                d.size += L.size;
            }
            d.layer_size = d.size;
            bt.set_texture(12 + i, &d, &view);
        }
        v->eager_ready_images = v->import_gpu_detile = true;
        cg::vk_cmd_begin(v);
        const std::vector<uint32_t> none;
        cg::vk_pool_sync(v, v->cur_cb, bt, &none, false);
        const uint64_t gen = v->push_const_gen;
        for (uint32_t i = 0; i < 2; ++i) {
            const CgImage &d = images[i];
            for (uint32_t l = 0; l < d.levels; ++l) {
                const auto &L = layouts[i][l];
                const uint32_t word = 0x01010101u * (0x41 + i * 2 + l);
                cg::vkCmdFillBuffer(v->cur_cb, pool.buf, d.addr - pool.addr + L.offset, L.size, word);
            }
            cg::vk_mem_import_written(v, &pool, d.addr, d.size);
        }
        cg::vk_pool_sweep_ready(v, v->cur_cb, bt);
        const char *batching = getenv("CG_VK_BATCH_IMPORT_DETILE");
        T_EQ_U64(v->push_const_gen - gen, batching && !atoi(batching) ? 4 : 1);
        T_CHECK(v->pool_dirty_images.empty());
        T_EQ_U64(cg::vk_cmd_submit(v, fence++, true), VK_SUCCESS);
        for (uint32_t i = 0; i < 2; ++i) {
            const CgImage &d = images[i];
            for (uint32_t l = 0; l < d.levels; ++l) {
                const auto &L = layouts[i][l];
                view.base_level = l;
                CgRegion region = {0, 0, 0, int(d.width >> l), int(d.height >> l), 1};
                std::vector<uint8_t> pixels((size_t)L.row_bytes * L.h);
                T_CHECK(cg::vk_img_read(v, &d, &view, &region, pixels.data(), L.row_bytes, pixels.size(), false));
                T_CHECK(std::all_of(pixels.begin(), pixels.end(), [&](uint8_t x) { return x == 0x41 + i * 2 + l; }));
            }
        }
    }
    v->cur_frame = -1;
    be->destroy(v);
}

void import_texture_consumer_test(bool eager) {
    CgCoreConfig cfg{};
    cfg.device = CG_DEVICE_VULKAN;
    cfg.mem_mode = CG_MEM_IMPORT, cfg.mem_no_placed = 1;
    CgCoreHost host{nullptr, nullptr, quiet};
    const char *why = "";
    cg::Backend *be = cg::vk_backend_new(&cfg, &host, &why);
    T_CHECK(be);
    if (!be) return;
    auto *v = static_cast<cg::Vk *>(be->self);
    be->pool_add(v, A(0), MEM_BYTES, CG_POOL_CPU_VISIBLE, nullptr);
    if (v->pools.empty() || v->pools[0].kind != cg::POOL_IMPORTED || v->pool_sets.empty()) {
        puts("t_core_vk: IMPORT texture consumer skipped (no imported bindless pools)");
        be->destroy(v);
        return;
    }
    v->strict_import = v->incremental_writeback = true;
    v->eager_ready_images = eager;
    auto d = image(), unused = d;
    unused.addr += 65536;
    memset(mem + IMG_OFF, 0x17, d.size);
    memset(mem + IMG_OFF + 65536, 0xb3, unused.size);
    CgView view = whole();
    cg::Bindless bt;
    bt.set_texture(12, &d, &view);
    bt.set_texture(13, &unused, &view);
    cg::Batch batch{};
    batch.fence = 1;
    v->batch = &batch;
    cg::vk_cmd_begin(v);
    const std::vector<uint32_t> none, selected = {12};
    cg::vk_pool_sync(v, v->cur_cb, bt, &none);
    auto *im = v->pool_img[12], *other = v->pool_img[13];
    T_CHECK(im && other);
    if (im && other) {
        const int initial = eager ? 0 : 2;
        T_CHECK(im->dirty == initial && other->dirty == initial);
        T_CHECK(v->pool_unready.empty());
        T_CHECK(!!v->import_geometry_pending() == !eager);
        memset(mem + IMG_OFF + 65536, 0x72, unused.size / 2);
        cg::vk_mem_readback_fill(v, d.addr, 4, 0x42424242, batch.fence);
        T_CHECK(im->dirty && v->import_images_pending);
        cg::vk_pool_sync(v, v->cur_cb, bt, &selected);
        T_CHECK(!im->dirty && other->dirty == initial);
        T_EQ_U64(v->seq_submitted, 1);  // finish the readback in the part that produced it
    }
    T_EQ_U64(cg::vk_cmd_submit(v, batch.fence, true), VK_SUCCESS);
    v->batch = nullptr;
    if (im && other) {
        CgRegion region = {0, 0, 0, 64, 64, 1};
        std::vector<uint8_t> pixels(d.size);
        T_CHECK(cg::vk_img_read(v, &d, &view, &region, pixels.data(), 256, d.size, false));
        T_EQ_U64(pixels[0], 0x42);
        T_EQ_U64(pixels[4], 0x17);

        // A possible writer may touch as few as four bytes. Seed only the intersecting owner.
        std::fill(pixels.begin(), pixels.end(), 0x65);
        T_CHECK(cg::vk_img_restore(v, &d, 1, pixels.data(), d.size));
        T_CHECK(cg::vk_img_restore(v, &unused, 1, pixels.data(), unused.size));
        cg::vk_img_gpu_wrote(v, im, 0);
        cg::vk_img_gpu_wrote(v, other, 0);
        T_CHECK(cg::vk_img_import_seed(v, {{d.addr + 8, 4}}));
        T_CHECK(!cg::vk_img_import_has_owner(v, d.addr, d.size));
        T_CHECK(cg::vk_img_import_has_owner(v, unused.addr, unused.size));
        cg::vk_cmd_begin(v);
        const auto &pool = v->pools[0];
        cg::vkCmdFillBuffer(v->cur_cb, pool.buf, d.addr - pool.addr + 8, 4, 0x36363636);
        cg::vk_mem_import_written(v, &pool, d.addr, d.size, true);
        T_CHECK(cg::vk_img_prepare(v, v->cur_cb, im));
        T_EQ_U64(cg::vk_cmd_submit(v, 3, true), VK_SUCCESS);
        T_CHECK(cg::vk_img_read(v, &d, &view, &region, pixels.data(), 256, d.size, false));
        T_EQ_U64(pixels[4], 0x65);
        T_EQ_U64(pixels[8], 0x36);
        T_EQ_U64(pixels[12], 0x65);
    }
    be->destroy(v);
}

void import_split_image_test() {
    CgCoreConfig cfg{};
    cfg.device = CG_DEVICE_VULKAN;
    cfg.mem_mode = CG_MEM_IMPORT, cfg.mem_no_placed = 1;
    cfg.astc = 1;
    uint64_t mark = 0;
    CgCoreHost host{&mark, [](void *u, uint64_t addr, uint64_t size, uint64_t *pages, uint64_t max) -> uint64_t {
        auto &page = *static_cast<uint64_t *>(u);
        if (!max || page < addr || page - addr >= size) return 0;
        pages[0] = page;
        page = 0;
        return 1;
    }, quiet};
    const char *why = "";
    cg::Backend *be = cg::vk_backend_new(&cfg, &host, &why);
    T_CHECK(be);
    if (!be) return;
    auto *v = static_cast<cg::Vk *>(be->self);
    be->pool_add(v, A(0), 65536, CG_POOL_CPU_VISIBLE, nullptr);
    v->strict_import = true;
    const uint64_t va = 0x6f00000000ull;
    cg::VirtMap map;
    map.pool_add(va, 65536, CG_POOL_VIRTUAL);
    map.map({va, A(0), 8192});
    map.map({va + 8192, A(16384), 8192});
    be->pool_map(v, &map, va, 16384);
    memset(mem, 0x31, 8192);
    memset(mem + 16384, 0x52, 8192);
    memset(mem + 32768, 0x73, 8192);
    CgImage d = image();
    d.addr = va;
    CgView vw = whole();
    CgRegion region = {0, 0, 0, 64, 64, 1};
    auto *im = cg::vk_img_get(v, &d, 0);
    T_CHECK(im && im->runs && im->runs->size() == 2);
    if (im) {
        uint8_t px[16384];
        auto check = [&](uint64_t fence, uint8_t top, uint8_t bottom) {
            cg::vk_cmd_begin(v);
            T_CHECK(cg::vk_img_prepare(v, v->cur_cb, im));
            T_EQ_U64(cg::vk_cmd_submit(v, fence, true), VK_SUCCESS);
            T_CHECK(be->read_image(v, &d, &vw, &region, px, 256, sizeof px));
            T_CHECK(std::all_of(px, px + 8192, [top](uint8_t b) { return b == top; }));
            T_CHECK(std::all_of(px + 8192, px + sizeof px, [bottom](uint8_t b) { return b == bottom; }));
        };
        check(1, 0x31, 0x52);
        // A contiguous alias over an unchanged run must retire before the newer split image.
        CgImage alias = image();
        alias.addr = A(0), alias.width = alias.height = 16, alias.stride = 64, alias.size = alias.layer_size = 1024;
        if (auto *older = cg::vk_img_get(v, &alias, 0)) {
            memset(px, 0x44, 1024);
            T_CHECK(cg::vk_img_restore(v, &alias, 1, px, 1024));
            cg::vk_img_gpu_wrote(v, older, 0);
        } else T_CHECK(false);
        memset(px, 0x65, sizeof px);
        T_CHECK(cg::vk_img_restore(v, &d, 1, px, sizeof px));
        cg::vk_img_gpu_wrote(v, im, 0);
        map.map({va + 8192, A(32768), 8192});
        be->pool_map(v, &map, va + 8192, 8192);
        check(2, 0x65, 0x73);
        cg::vk_img_write_back(v, A(0), 1);
        T_EQ_U64(mem[0], 0x65);
        memset(px, 0xb5, sizeof px);
        T_CHECK(cg::vk_img_restore(v, &d, 1, px, sizeof px));
        cg::vk_img_gpu_wrote(v, im, 0);
        memset(mem + 32768, 0x94, 4096);
        mark = A(32768);
        cg::vk_img_collect_marks(v);
        T_CHECK(im->dirty && !mark);
        cg::vk_cmd_begin(v);
        T_CHECK(cg::vk_img_prepare(v, v->cur_cb, im));
        T_EQ_U64(cg::vk_cmd_submit(v, 3, true), VK_SUCCESS);
        T_CHECK(be->read_image(v, &d, &vw, &region, px, 256, sizeof px));
        T_EQ_U64(px[0], 0xb5);
        T_EQ_U64(px[8192], 0x94);
        T_EQ_U64(px[12288], 0xb5);
        T_CHECK(!im->wb_stale);

        memset(px, 0xb5, sizeof px);
        T_CHECK(cg::vk_img_restore(v, &d, 1, px, sizeof px));
        cg::vk_img_gpu_wrote(v, im, 0);
        cg::vk_img_write_back(v, A(32768), 1);
        T_CHECK(!im->wb_stale);
        T_EQ_U64(mem[0], 0xb5);
        T_EQ_U64(mem[32768], 0xb5);
        T_EQ_U64(mem[16384], 0x65);

        if (!v->pools.empty() && v->pools[0].kind == cg::POOL_IMPORTED) {
            T_CHECK(cg::vk_img_restore(v, &d, 1, px, sizeof px));
            cg::Batch batch{};
            batch.fence = 4;
            v->batch = &batch;
            cg::vk_cmd_begin(v);
            cg::vk_img_gpu_wrote(v, im, 0);
            const auto &pool = v->pools[0];
            cg::vkCmdFillBuffer(v->cur_cb, pool.buf, A(0) - pool.lo, 4, 0xdededede);
            cg::vk_mem_import_written(v, &pool, A(0), 4);
            T_CHECK(cg::vk_img_prepare(v, v->cur_cb, im));
            T_EQ_U64(cg::vk_cmd_submit(v, batch.fence, true), VK_SUCCESS);
            v->batch = nullptr;
            T_CHECK(be->read_image(v, &d, &vw, &region, px, 256, sizeof px));
            T_EQ_U64(px[0], 0xde);
            T_EQ_U64(px[4], 0xb5);
            T_EQ_U64(px[12288], 0xb5);
        } else puts("t_core_vk: exact fill merge skipped (no host import)");

        CgRegion edge = {0, 31, 0, 64, 2, 1};
        memset(px, 0xc6, 256);
        memset(px + 256, 0xd7, 256);
        T_CHECK(cg::vk_img_virtual_texels(v, &d, &vw, &edge, px, 256, 512, true));
        T_EQ_U64(mem[8192 - 1], 0xc6);
        T_EQ_U64(mem[32768], 0xd7);
        T_CHECK(be->read_image(v, &d, &vw, &edge, px, 256, 512));
        T_EQ_U64(px[0], 0xc6);
        T_EQ_U64(px[256], 0xd7);

        // Admit the native edit, then validate a possibly written split image with identical backing.
        uint64_t fence = v->submitted + 1;
        cg::vk_cmd_begin(v);
        T_CHECK(cg::vk_img_prepare(v, v->cur_cb, im));
        T_EQ_U64(cg::vk_cmd_submit(v, fence, true), VK_SUCCESS);
        cg::vk_img_mark_storage(v, A(32768), 4, cg::TEX_SHADER);
        cg::Batch verify{};
        verify.fence = ++fence;
        v->batch = &verify;
        cg::vk_cmd_begin(v);
        T_CHECK(cg::vk_img_prepare(v, v->cur_cb, im));
        T_EQ_U64(verify.texture_upload_bytes, 0);
        T_EQ_U64(verify.texture_unchanged, 1);
        T_EQ_U64(cg::vk_cmd_submit(v, fence, true), VK_SUCCESS);
        v->batch = nullptr;

        // A subresource can start mid-page in one run and own a full page in the next.
        CgImage boundary = d;
        boundary.addr += 8192 - 512;
        boundary.height = 18;
        boundary.size = boundary.layer_size = (uint64_t)boundary.stride * boundary.height;
        auto *edge_owner = cg::vk_img_get(v, &boundary, 0);
        T_CHECK(edge_owner && edge_owner->runs && edge_owner->runs->size() == 2);
        if (edge_owner) {
            T_CHECK(cg::vk_img_restore(v, &boundary, 1, px, boundary.size));
            cg::vk_img_gpu_wrote(v, edge_owner, 0);
            mark = A(4096);
            cg::vk_mem_collect_image_marks(v, A(8192 - 512), 512);
            T_CHECK(!mark && !v->import_merge_pending);
            memset(mem + 32768, 0x68, 4096);
            mark = A(32768);
            T_CHECK(cg::vk_mem_upload(v, VK_NULL_HANDLE));
            T_CHECK(!mark && !v->import_merge_pending && edge_owner->owned && edge_owner->owned->empty());
            T_CHECK(!memcmp(mem + 8192 - 512, px, 512));
            T_CHECK(std::all_of(mem + 32768, mem + 32768 + 4096, [](uint8_t b) { return b == 0x68; }));
        }
    }

    CgImage astc{};
    astc.addr = va + 8192 - 512;
    astc.size = astc.layer_size = 1024;
    astc.width = astc.height = 4, astc.depth = 2;
    astc.layers = astc.levels = 1;
    astc.format = 0x79, astc.target = 2;
    const CgRegion blocks{0, 0, 0, 4, 4, 2};
    uint8_t raw[32], got[32];
    memset(raw, 0x41, 16);
    memset(raw + 16, 0x92, 16);
    T_CHECK(cg::vk_img_virtual_texels(v, &astc, &vw, &blocks, raw, 16, 16, true));
    static PFN_vkGetPhysicalDeviceFormatProperties format_properties;
    format_properties = cg::vkGetPhysicalDeviceFormatProperties;
    cg::vkGetPhysicalDeviceFormatProperties = +[](VkPhysicalDevice pd, VkFormat format, VkFormatProperties *props) {
        format_properties(pd, format, props);
        if (format == VK_FORMAT_ASTC_4x4_UNORM_BLOCK) props->optimalTilingFeatures = 0;
    };
    auto *cached = cg::vk_img_get(v, &astc, 0);
    cg::vkGetPhysicalDeviceFormatProperties = format_properties;
    T_CHECK(cached && cached->astc_bw && cached->runs && cached->runs->size() == 2);
    T_CHECK(be->read_image(v, &astc, &vw, &blocks, got, 16, 16));
    T_CHECK(!memcmp(raw, got, sizeof raw));
    const size_t count = v->imgs.size();
    v->frame_seq += 2;
    T_CHECK(cg::vk_img_evict(v, UINT64_MAX, 1));
    T_CHECK(v->imgs.size() < count);

    // A's last write is newer than B, but its first mip must reach their shared backing first.
    CgImage a = image();
    a.addr = A(49152), a.width = 16, a.height = 8, a.linear = 0, a.levels = 2;
    a.size = a.layer_size = 1024;
    CgImage b = a;
    b.width = 8, b.levels = 1, b.linear = 1, b.stride = 32, b.size = b.layer_size = 256;
    auto *ai = cg::vk_img_get(v, &a, 0);
    auto *bi = cg::vk_img_get(v, &b, 0);
    T_CHECK(ai && bi && ai != bi);
    if (ai && bi) {
        uint8_t contents[512];
        memset(contents, 0x11, sizeof contents);
        T_CHECK(cg::vk_img_restore(v, &a, 1, contents, sizeof contents));
        cg::vk_img_gpu_wrote(v, ai, 0);
        memset(contents, 0x22, sizeof contents);
        T_CHECK(cg::vk_img_restore(v, &b, 1, contents, 256));
        cg::vk_img_gpu_wrote(v, bi, 0);
        memset(contents, 0x33, sizeof contents);
        T_CHECK(cg::vk_img_restore(v, &a, 2, contents, 128));
        cg::vk_img_gpu_wrote(v, ai, 1);
        cg::vk_img_write_back(v, a.addr, a.size);
        T_EQ_U64(mem[49152], 0x22);
        T_EQ_U64(mem[49152 + 512], 0x33);

        memset(contents, 0x44, sizeof contents);
        T_CHECK(cg::vk_img_restore(v, &b, 1, contents, 256));
        cg::vk_img_gpu_wrote(v, bi, 0);
        memset(contents, 0x55, sizeof contents);
        T_CHECK(cg::vk_img_restore(v, &a, 1, contents, sizeof contents));
        cg::vk_img_gpu_wrote(v, ai, 0);
        cg::vk_img_write_back(v, a.addr + 384, 1);
        T_EQ_U64(mem[49152], 0x55);
        cg::vk_img_write_back(v, a.addr, 1);
        T_EQ_U64(mem[49152], 0x55);
    }
    be->destroy(v);
}

// A directly backed pool returns its pages only after the GPU's writes reach them.
void import_idle_eviction_test() {
    CgCoreConfig cfg{};
    cfg.device = CG_DEVICE_VULKAN, cfg.mem_mode = CG_MEM_IMPORT, cfg.mem_no_placed = 1;
    CgCoreHost host{nullptr, nullptr, quiet};
    const char *why = nullptr;
    cg::Backend *be = cg::vk_backend_new(&cfg, &host, &why);
    T_CHECK(be);
    if (!be) return;
    auto *v = static_cast<cg::Vk *>(be->self);
    be->pool_add(v, A(0), MEM_BYTES, CG_POOL_CPU_VISIBLE, nullptr);
    v->strict_import = v->img_evict_batching = true;
    auto d = image();
    auto *im = cg::vk_img_get(v, &d, 0);
    T_CHECK(im && im->a.size && im->a.size < (1u << 20));
    if (im && im->a.size && im->a.size < (1u << 20)) {
        T_CHECK(im->unpinned_idx >= 0 && v->unpinned_imgs[im->unpinned_idx] == im);
        cg::vk_img_set_pool_ref(v, im, 1);
        cg::vk_img_set_pool_ref(v, im, 1);
        T_EQ_U64(std::count(v->unpinned_imgs.begin(), v->unpinned_imgs.end(), im), 0);
        cg::vk_img_set_pool_ref(v, im, -1);
        T_EQ_U64(std::count(v->unpinned_imgs.begin(), v->unpinned_imgs.end(), im), 0);
        cg::vk_img_set_pool_ref(v, im, -1);
        T_CHECK(im->unpinned_idx >= 0 && v->unpinned_imgs[im->unpinned_idx] == im);
        cg::Batch batch{};
        batch.profile_import = true;
        v->batch = &batch;
        v->frame_seq += 60;
        const uint64_t size = im->a.size;
        const uint64_t key = im->key;
        T_EQ_U64(cg::vk_img_evict(v, 1u << 20, 0), 0);
        T_EQ_U64(batch.import_frame[cg::IF_EVICT_SCANS], 1);
        T_EQ_U64(batch.import_frame[cg::IF_EVICT_CANDIDATE_BYTES], size);
        ++v->frame_seq;
        T_EQ_U64(cg::vk_img_evict(v, 1u << 20, 0), 0);
        T_EQ_U64(batch.import_frame[cg::IF_EVICT_SCANS], 1);
        T_EQ_U64(batch.import_frame[cg::IF_EVICT_DRAINS], 0);
        T_EQ_U64(v->imgs.count(key), 1);
        T_EQ_U64(cg::vk_img_evict(v, 1u << 20, 1), size);
        T_EQ_U64(batch.import_frame[cg::IF_EVICT_SCANS], 2);
        T_EQ_U64(batch.import_frame[cg::IF_EVICT_DRAINS], 1);
        T_EQ_U64(v->imgs.count(key), 0);
        printf("t_core_vk: IMPORT idle eviction held %llu bytes across normal scans and reclaimed on pressure\n",
               (unsigned long long)size);
        T_CHECK(v->unpinned_imgs.empty());
        auto *recreated = cg::vk_img_get(v, &d, 0);
        T_CHECK(recreated);
        if (recreated) {
            cg::vk_img_set_pool_ref(v, recreated, 1);
            v->frame_seq += 60;
            T_EQ_U64(cg::vk_img_evict(v, size, 0), 0);
            T_EQ_U64(v->imgs.count(key), 1);
            cg::vk_img_set_pool_ref(v, recreated, -1);
            cg::vk_img_purge_range(v, d.addr, d.size, nullptr);
            T_EQ_U64(v->imgs.count(key), 0);
            T_CHECK(v->unpinned_imgs.empty());
        }
        v->batch = nullptr;
    }
    be->destroy(v);
}

void idle_pool_sync_test(CgMemMode memory, bool strict) {
    CgCoreConfig cfg{};
    cfg.device = CG_DEVICE_VULKAN, cfg.mem_mode = memory, cfg.mem_no_placed = 1;
    CgCoreHost host{nullptr, nullptr, quiet};
    // Without write tracking every CPU-visible page is conservatively dirty on every submit.
    host.written = [](void *, uint64_t, uint64_t, uint64_t *, uint64_t) -> uint64_t { return 0; };
    const char *why = nullptr;
    cg::Backend *be = cg::vk_backend_new(&cfg, &host, &why);
    T_CHECK(be);
    if (!be) return;
    auto *v = static_cast<cg::Vk *>(be->self);
    v->strict_import = strict;
    be->pool_add(v, A(0), MEM_BYTES, CG_POOL_CPU_VISIBLE, nullptr);
    const uint64_t budget = v->img_budget;
    const CgImage d = image();
    const CgView view = whole();
    constexpr uint32_t slot = 3;
    cg::Bindless bt;
    uint64_t fence = 1;
    enum { TRANSFER, CLEAR, IMAGE_PRESSURE, ALLOCATION_PRESSURE };
    v->img_evict_batching = false;   // the test image is smaller than the batching threshold
    for (int mode : {TRANSFER, CLEAR, IMAGE_PRESSURE, ALLOCATION_PRESSURE}) {
        v->img_budget = 0;
        bt.set_texture(slot, &d, &view);
        r.start();
        update(64, 16, 1);
        execute_records(be, bt, fence++, nullptr, nullptr, false, VK_SUCCESS);
        cg::Img *im = slot < v->pool_img.size() ? v->pool_img[slot] : nullptr;
        T_CHECK(im && im->pool_ref == 1);
        if (!im) break;

        // A clean idle submit can skip the scan even when registrations cannot be deferred.
        const char *defer = getenv("CG_VK_DEFER_IDLE_POOL_SYNC");
        const bool enabled = !defer || atoi(defer);
        cg::SubmitSample sample{};
        auto *previous = cg::submit_sample;
        if (cg::submit_profile_enabled) cg::submit_sample = &sample;
        r.start();
        execute_records(be, bt, fence++, nullptr, nullptr, false, VK_SUCCESS);
        cg::submit_sample = previous;
        if (cg::submit_profile_enabled)
            T_EQ_U64(sample.value[cg::SM_POOL_SCAN_SUBMITS], enabled && (strict || v->sparse_pool) ? 0 : 1);
        T_CHECK(v->pool_img[slot] == im && im->pool_ref == 1);

        bt.set_texture(slot, nullptr, nullptr);
        r.start();
        if (mode == IMAGE_PRESSURE || mode == ALLOCATION_PRESSURE) {
            T_CHECK(v->img_bytes > 1);
            v->img_budget = mode == IMAGE_PRESSURE ? 1 : v->img_bytes;
            if (mode == ALLOCATION_PRESSURE) T_CHECK(v->mem_allocated > 3 * v->img_budget);
            v->frame_seq += 60;   // old enough for the normal eviction scan
        } else {
            // A genuinely idle submit may leave the unbind queued.
            execute_records(be, bt, fence++, nullptr, nullptr, false, VK_SUCCESS);
            if (strict && enabled) {
                T_CHECK(v->pool_img[slot] == im && im->pool_ref == 1);
            } else {
                T_CHECK(!v->pool_img[slot] && bt.dirty_tex.empty());
            }
            r.start();
            if (mode == CLEAR) {
                auto *t = r.put<CgRecTargets>(CG_REC_TARGETS);
                t->ncolor = t->has_color[0] = 1;
                t->color[0] = d, t->color_view[0] = view;
                t->color[0].addr += 65536;
                auto *clear = r.put<CgRecClearColor>(CG_REC_CLEAR_COLOR);
                clear->slot = 0, clear->mask = 0xf, clear->c.f[0] = 1;
            } else {
                update(64, 16, 2);
            }
        }
        execute_records(be, bt, fence++, nullptr, nullptr, false, VK_SUCCESS);
        T_CHECK(bt.dirty_tex.empty() && !v->pool_img[slot]);
        if (mode == IMAGE_PRESSURE || mode == ALLOCATION_PRESSURE)
            T_EQ_U64(v->imgs.count(cg_image_key(&d)), 0);
        else if (const auto it = v->imgs.find(cg_image_key(&d)); it != v->imgs.end())
            T_EQ_U64(it->second->pool_ref, 0);
    }
    v->img_budget = budget;
    be->destroy(v);
}

// Placed maps wait during removal; deferred imported pools drain before guest mapping changes.
void import_pool_remove_after_test() {
    CgCore *c = make_mem(CG_MEM_IMPORT, 0, written);
    T_CHECK(c != nullptr);
    if (!c) return;
    CgCoreMemInfo mi;
    memset(&mi, 0, sizeof mi), cg_core_mem_info(c, &mi);
    if (mi.mode != CG_MEM_IMPORT) {
        cg_core_destroy(c);
        return;
    }
    memset(mem, 0, 64 << 10);
    dirty = 1;
    cg_core_pool_add(c, A(0), MEM_BYTES, 1);
    cg_core_mem_info(c, &mi);
    T_EQ_U64(mi.pools_imported + mi.pools_placed, 1);
    r.start();
    update(4096, 64, 0x6b);
    uint64_t f = submit_nowait(c);
    cg_core_pool_remove_after(c, A(0), f);
    if (mi.pools_imported) cg_core_memory_changing(c, A(0), 64 << 10);
    int ok = 1;
    for (int i = 0; i < 64; i++) ok &= mem[4096 + i] == 0x6b;
    T_CHECK(ok);
    T_CHECK(cg_core_fence_done(c) >= f);
    cg_core_destroy(c);
    puts("t_core_vk: IMPORT retirement waited for the GPU writes");
}

// MIRROR: the GPU's update of bytes the CPU stores into after the submit, before the fence: the CPU's bytes stay, the
// GPU's others land. Two batches over the same bytes: the later one's. A CPU store on the page of a pending readback
// before the next batch: the upload there waits for the readback, and the GPU's copy holds both (a later GPU copy of
// those bytes shows them). IMPORT: the GPU writes the pages themselves (its order against a store after the submit is
// the GPU's); only the GPU's bytes no CPU store meets are checked.
void readback_order(CgMemMode mode) {
    CgCore *c = make_mem(mode, 0, written);
    T_CHECK(c != nullptr);
    if (!c) return;
    CgCoreMemInfo mi;
    cg_core_mem_info(c, &mi);
    if (mi.mode != mode) {
        printf("t_core_vk: readback_order: %s not taken on this device\n", mode == CG_MEM_IMPORT ? "import" : "mirror");
        cg_core_destroy(c);
        return;
    }
    const int mirror = mode == CG_MEM_MIRROR;
    memset(mem, 0, 64 << 10);
    dirty = 1;
    cg_core_pool_add(c, A(0), MEM_BYTES, 1);
    // 1. a store after the submit into some of the bytes the batch updates
    r.start();
    update(8192, 16, 0xaa);
    submit_nowait(c);
    memset(mem + 8196, 0x55, 4);   // (the batch was recorded with zeros there)
    cg_core_finish(c);
    T_EQ_U64(mem[8192], 0xaa);
    T_EQ_U64(mem[8203], 0xaa);
    if (mirror) {
        T_EQ_U64(mem[8196], 0x55);
        T_EQ_U64(mem[8199], 0x55);
    }
    // 2. two batches over the same bytes, neither waited for: the later one's bytes
    r.start();
    update(12288, 32, 1);
    submit_nowait(c);
    r.start();
    update(12288, 16, 2);
    CgRecFillBuf *f = r.put<CgRecFillBuf>(CG_REC_FILL_BUF);
    f->dst = A(12288 + 24), f->size = 8, f->value = 0x03030303u;
    submit_nowait(c);
    cg_core_finish(c);
    T_EQ_U64(mem[12288], 2);
    T_EQ_U64(mem[12288 + 15], 2);
    T_EQ_U64(mem[12288 + 16], 1);
    T_EQ_U64(mem[12288 + 24], 3);
    T_EQ_U64(mem[12288 + 31], 3);
    // 3. a store on the page of a pending readback, then a batch: its upload of the page keeps the GPU's bytes and the
    // CPU's, and a GPU copy of them (and the store into the updated bytes themselves) shows what the CPU sees
    r.start();
    update(16384, 8, 0x77);
    submit_nowait(c);
    mem[16384 + 100] = 0x66;
    mem[16384 + 2] = 0x44;   // (into the update's own bytes: the CPU's store is the newer)
    dirty = 1;
    r.start();
    CgRecCopyBuf *k = r.put<CgRecCopyBuf>(CG_REC_COPY_BUF);
    k->src = A(16384), k->dst = A(20480), k->size = 128;
    submit_nowait(c);
    cg_core_finish(c);
    T_EQ_U64(mem[20480], 0x77);
    T_EQ_U64(mem[20480 + 7], 0x77);
    T_EQ_U64(mem[20480 + 100], 0x66);
    if (mirror) {
        T_EQ_U64(mem[16384 + 2], 0x44);
        T_EQ_U64(mem[20480 + 2], 0x44);
    }
    cg_core_destroy(c);
    printf("t_core_vk: readback_order (%s): ok\n", mirror ? "mirror" : "import");
}

// A copy that cannot be made (here: its first upload's buffer, CG_VK_FAIL_POOL_UPLOAD=1) is not published (no command
// sees it without its bytes): the update into it is counted as dropped, the next batch does not try again (no memory
// was freed), its images still follow the CPU's writes; once memory is freed (a pool removed) it is made with the
// pool's bytes as the CPU has them.
void pool_fail_test() {
    set_env("CG_VK_FAIL_POOL_UPLOAD", "1");
    CgCore *c = make_mem(CG_MEM_MIRROR, 0, written);
    set_env("CG_VK_FAIL_POOL_UPLOAD", nullptr);
    T_CHECK(c != nullptr);
    if (!c) return;
    memset(mem, 0, MEM_BYTES);
    cg_core_pool_add(c, A(0), 1 << 20, 1);   // (a lazy copy too: the first one made is P's, which fails)
    const uint64_t P = A(2 << 20), PN = 1 << 20;
    for (uint64_t i = 0; i < 256; i++) mem[(2 << 20) + i] = (uint8_t)(i + 1);
    cg_core_pool_add(c, P, PN, 1);
    dirty = 1;
    CgCoreMemInfo mi;
    cg_core_mem_info(c, &mi);
    const uint64_t unbacked0 = mi.pools_unbacked;
    r.start();
    update(2 << 20, 4, 0x77);
    submit(c);
    CgCoreFrameStats last;
    cg_core_stats(c, &last, nullptr);
    T_EQ_U64(last.readbacks_dropped, 1);
    cg_core_mem_info(c, &mi);
    T_EQ_U64(mi.pools_unbacked, unbacked0);   // (still no buffer: not published)
    // an image in it, its texels written by the CPU while the pool has no copy
    CgImage im = image();
    im.addr = P + (64 << 10);
    CgView vw = whole();
    memset(mem + (2 << 20) + (64 << 10), 0x21, 64 * 256);
    cg_core_texture(c, 5, &im, &vw);
    r.start();
    update(2 << 20, 4, 0x77);
    submit(c);
    cg_core_stats(c, &last, nullptr);
    T_CHECK(last.alloc_retries_skipped >= 1);
    T_EQ_U64(last.readbacks_dropped, 1);
    static uint8_t px[64 * 64 * 4];
    CgRegion rg = {0, 0, 0, 64, 64, 1};
    T_CHECK(cg_core_read_image(c, &im, &vw, &rg, px, 256, sizeof px));
    T_EQ_U64(px[0], 0x21);
    memset(mem + (2 << 20) + (64 << 10), 0x42, 64 * 256);
    cg_core_written(c, P + (64 << 10), 64 * 256);
    r.start();
    submit(c);
    T_CHECK(cg_core_read_image(c, &im, &vw, &rg, px, 256, sizeof px));
    T_EQ_U64(px[0], 0x42);
    // memory freed: made now, with the CPU's bytes, then the update and a copy out of it
    T_CHECK(cg_core_pool_add(c, 0x7100000000ull, 1 << 20, 0));
    cg_core_pool_remove(c, 0x7100000000ull);
    r.start();
    update(2 << 20, 4, 0x77);
    CgRecCopyBuf *k = r.put<CgRecCopyBuf>(CG_REC_COPY_BUF);
    k->src = P, k->dst = A(4096), k->size = 16;
    submit(c);
    cg_core_stats(c, &last, nullptr);
    T_EQ_U64(last.readbacks_dropped, 0);
    T_EQ_U64(mem[4096], 0x77);
    T_EQ_U64(mem[4096 + 3], 0x77);
    T_EQ_U64(mem[4096 + 4], 5);
    T_EQ_U64(mem[4096 + 15], 16);
    T_EQ_U64(mem[2 << 20], 0x77);
    cg_core_texture(c, 5, nullptr, nullptr);
    cg_core_destroy(c);
    printf("t_core_vk: pool_fail: ok (not published, not retried until memory is freed, then made with its bytes)\n");
}

// Storage images written through the pools (white-box, the back end's own objects): the image a written storage
// image's handle names is marked written by the GPU, an unknown handle marks every registered storage image, and the
// eviction leaves those alone.
int64_t handle_2(void *u, const CgShaderResource &res, uint32_t k) { return (void)u, (void)res, (void)k, 2 | (7 << 20); }
int64_t handle_unknown(void *u, const CgShaderResource &res, uint32_t k) { return (void)u, (void)res, (void)k, -1; }
// Virtual pools (gfx/core/README.md, "Virtual pools"): a virtual pool's pages are a CPU-visible physical pool's pages,
// mapped in two runs apart. Through the virtual addresses: a texture's texels (the CPU's, uploaded from the physical
// pages, and again when the CPU writes them), an image copy, storage reads through the guest page table, a vertex
// buffer, an update across both runs landing in the physical pages; then a remap and an unmap.
void virtual_pool_test(CgMemMode mode) {
    memset(mem, 0, MEM_BYTES);
    dirty = 1;
    CgCoreConfig cfg;
    memset(&cfg, 0, sizeof cfg);
    cfg.device = CG_DEVICE_VULKAN, cfg.sync_pipelines = 1, cfg.guest_pages = 1, cfg.mem_mode = mode;
    CgCoreHost h = {nullptr, written, quiet};
    const char *why = "";
    CgCore *c = cg_core_create(&cfg, &h, &why);
    if (!c) {
        printf("t_core_vk: virtual_pool: skipped (%s)\n", why);
        return;
    }
    CgCoreMemInfo mi;
    cg_core_mem_info(c, &mi);
    if (mi.mode != mode) {
        printf("t_core_vk: virtual_pool: no %s here: skipped\n", mode == CG_MEM_IMPORT ? "import" : "mirror");
        cg_core_destroy(c);
        return;
    }
    T_CHECK(cg_core_pool_add(c, A(0), MEM_BYTES, 1));
    const uint64_t PSZ = 1 << 20, K64 = 64 << 10, K256 = 256 << 10;
#ifdef _WIN32
    uint8_t *phys = (uint8_t *)_aligned_malloc(PSZ, 65536);
#else
    uint8_t *phys = (uint8_t *)aligned_alloc(65536, PSZ);
#endif
    memset(phys, 0, PSZ);
    const uint64_t PH = (uint64_t)(uintptr_t)phys, VA = 0x8000000000ull;   // (the virtual pool: no CPU address)
    T_CHECK(cg_core_pool_add_flags(c, PH, PSZ, CG_POOL_CPU_VISIBLE));
    T_CHECK(cg_core_pool_add_flags(c, VA, PSZ, CG_POOL_VIRTUAL));
    // [VA, VA + 256 KiB) -> PH; [VA + 256 KiB, VA + 512 KiB) -> PH + 512 KiB
    CgPoolMapping mp[2] = {{VA, PH, K256}, {VA + K256, PH + 2 * K256, K256}};
    T_CHECK(cg_core_pool_map(c, mp, 2));
    T_EQ_U64(cg_core_pool_resolve(c, VA + K256 + 8, 8), PH + 2 * K256 + 8);

    // 1. a texture at VA + 64 KiB: the CPU's texels in the physical pages, then written again
    CgImage vt = image();
    vt.addr = VA + K64;
    CgView vw = whole();
    CgRegion rg = {0, 0, 0, 64, 64, 1};
    auto fill = [&](uint64_t off, uint8_t r0, uint8_t g0, uint8_t b0) {
        for (size_t k = 0; k < 64u * 64u; k++)
            phys[off + k * 4] = r0, phys[off + k * 4 + 1] = g0, phys[off + k * 4 + 2] = b0, phys[off + k * 4 + 3] = 255;
        cg_core_written(c, PH + off, 64 * 64 * 4);
    };
    fill(K64, 10, 200, 150);
    cg_core_texture(c, 4, &vt, &vw);
    r.start();
    submit(c);
    static uint8_t px[64 * 64 * 4];
    T_CHECK(cg_core_read_image(c, &vt, &vw, &rg, px, 256, sizeof px));
    T_CHECK(px[0] == 10 && px[1] == 200 && px[2] == 150);
    fill(K64, 240, 30, 90);
    r.start();
    submit(c);
    T_CHECK(cg_core_read_image(c, &vt, &vw, &rg, px, 256, sizeof px));
    T_CHECK(px[0] == 240 && px[1] == 30 && px[2] == 90 && px[64 * 64 * 4 - 4] == 240);

    // 2. copied by the GPU from the virtual address into the render target
    r.start();
    CgRecCopyImage *ci = r.put<CgRecCopyImage>(CG_REC_COPY_I2I);
    ci->src = vt, ci->dst = image(), ci->sv = whole(), ci->dv = whole();
    ci->sr = CgRegion{0, 0, 0, 64, 64, 1}, ci->dr = CgRegion{0, 0, 0, 64, 64, 1};
    submit(c);
    CgImage rt = image();
    T_CHECK(cg_core_read_image(c, &rt, &vw, &rg, px, 256, sizeof px));
    T_CHECK(px[0] == 240 && px[1] == 30 && px[2] == 90);

    // 3. storage reads through the guest page table: LDC.64 R4, c[3][0x00]; LDG.E.128 R0, [R4.64]
    Sph vh(CG_SHADER_VERTEX);
    vh.vtg_in(0), vh.vtg_pos_out();
    Stage vs = make_stage(CG_SHADER_VERTEX, vh.b, {ald(0, 0x80, 4), ast(0x70, 0, 4)});
    Sph ph(CG_SHADER_FRAGMENT);
    ph.b[0x48] |= 0xf;
    Stage fs = make_stage(CG_SHADER_FRAGMENT, ph.b, {
        {0xb82ull | G7 | 4ull << 16 | RZ << 24 | 0x0ull << 38 | 3ull << 54, 5ull << 9},
        {0x381ull | G7 | 0ull << 16 | 4ull << 24, 1ull << 8 | 6ull << 9},
    });
    CgStageCode sc[2] = {{CG_STAGE_VS, vs.ctl.data(), vs.code.data(), (uint32_t)vs.code.size(), (uint32_t)vs.ctl.size()},
                         {CG_STAGE_FS, fs.ctl.data(), fs.code.data(), (uint32_t)fs.code.size(), (uint32_t)fs.ctl.size()}};
    uint32_t prog = cg_core_program(c, sc, 2);
    const uint64_t VB = 3 << 20, UBO = VB + 4096;
    const float vtx[3][4] = {{-1, -1, 0, 1}, {3, -1, 0, 1}, {-1, 3, 0, 1}};
    memcpy(mem + VB, vtx, sizeof vtx);
    cg_core_written(c, A(VB), sizeof vtx);
    const float col_a[4] = {1.0f, 0.25f, 0.5f, 1.0f}, col_b[4] = {0.25f, 0.75f, 1.0f, 1.0f};
    memcpy(phys + 0x100, col_a, sizeof col_a);
    memcpy(phys + 2 * K256 + 0x100, col_b, sizeof col_b);
    memcpy(phys + 3 * K256 + 0x100, col_b, sizeof col_b);
    cg_core_written(c, PH, PSZ);
    auto probe = [&](uint64_t ptr, uint8_t out[4]) {
        uint64_t ubo_words[4] = {ptr, 0, 0, 0};
        memcpy(mem + UBO, ubo_words, sizeof ubo_words);
        cg_core_written(c, A(UBO), sizeof ubo_words);
        r.start();
        targets();
        CgRecClearColor *k = r.put<CgRecClearColor>(CG_REC_CLEAR_COLOR);
        k->slot = 0, k->mask = 0xf, k->c.f[0] = 0.5f, k->c.f[1] = 0.5f, k->c.f[2] = 0.5f, k->c.f[3] = 1.0f;
        CgRecViewports *vp = r.put<CgRecViewports>(CG_REC_VIEWPORTS);
        vp->first = 0, vp->n = 1, vp->v[0][0] = 0, vp->v[0][1] = 0, vp->v[0][2] = 64, vp->v[0][3] = 64;
        CgRecVattr *va = r.put<CgRecVattr>(CG_REC_VATTR);
        va->first = 0, va->n = 1, va->a[0] = CgVattr{0x2e, 0, 0};
        CgRecVstream *vst = r.put<CgRecVstream>(CG_REC_VSTREAM);
        vst->first = 0, vst->n = 1, vst->stride[0] = 16;
        CgRecVbuf *vb = r.put<CgRecVbuf>(CG_REC_VBUF);
        vb->first = 0, vb->n = 1, vb->r[0] = CgRange{A(VB), sizeof vtx};
        CgRecBuf *ub = r.put<CgRecBuf>(CG_REC_UBO);
        ub->stage = CG_STAGE_FS, ub->index = 0, ub->r = CgRange{A(UBO), 256};
        CgRecProgram *pr = r.put<CgRecProgram>(CG_REC_PROGRAM);
        pr->program = prog, pr->stages = 1 | 2;
        draw();
        submit(c);
        CgImage im = image();
        T_CHECK(cg_core_read_image(c, &im, &vw, &rg, px, 256, sizeof px));
        memcpy(out, px + (32 * 64 + 32) * 4, 4);
    };
    auto is_a = [](const uint8_t *p) {
        return abs((int)p[0] - 255) <= 1 && abs((int)p[1] - 64) <= 1 && abs((int)p[2] - 128) <= 1 && p[3] == 255;
    };
    auto is_b = [](const uint8_t *p) {
        return abs((int)p[0] - 64) <= 1 && abs((int)p[1] - 191) <= 1 && abs((int)p[2] - 255) <= 1 && p[3] == 255;
    };
    auto is_0 = [](const uint8_t *p) { return !p[0] && !p[1] && !p[2] && !p[3]; };
    uint8_t p4[4];
    probe(VA + 0x100, p4);
    T_CHECK(is_a(p4));
    probe(VA + K256 + 0x100, p4);
    T_CHECK(is_b(p4));
    probe(VA + 2 * K256 + 0x100, p4);   // (the virtual pool's pages not mapped)
    T_CHECK(is_0(p4));
    // the same through a pointer the shader reads from memory (two hops: c3 -> a pointer in the main pool -> the
    // virtual pool), which only the guest page table resolves. LDC.64 R4, c[3][0x00]; LDG.E.64 R4, [R4.64];
    // LDG.E.128 R0, [R4.64]
    Stage fs3 = make_stage(CG_SHADER_FRAGMENT, ph.b, {
        {0xb82ull | G7 | 4ull << 16 | RZ << 24 | 0x0ull << 38 | 3ull << 54, 5ull << 9},
        {0x381ull | G7 | 4ull << 16 | 4ull << 24, 1ull << 8 | 5ull << 9},
        {0x381ull | G7 | 0ull << 16 | 4ull << 24, 1ull << 8 | 6ull << 9},
    });
    CgStageCode sc3[2] = {{CG_STAGE_VS, vs.ctl.data(), vs.code.data(), (uint32_t)vs.code.size(), (uint32_t)vs.ctl.size()},
                          {CG_STAGE_FS, fs3.ctl.data(), fs3.code.data(), (uint32_t)fs3.code.size(), (uint32_t)fs3.ctl.size()}};
    const uint32_t prog_direct = prog, prog_hops = cg_core_program(c, sc3, 2);
    auto hops = [&](uint64_t vptr, uint8_t out[4]) {
        const uint64_t PTR = UBO + 1024;
        memcpy(mem + PTR, &vptr, sizeof vptr);
        cg_core_written(c, A(PTR), sizeof vptr);
        prog = prog_hops;
        probe(A(PTR), out);
        prog = prog_direct;
    };
    hops(VA + 0x100, p4);
    T_CHECK(is_a(p4));
    hops(VA + K256 + 0x100, p4);
    T_CHECK(is_b(p4));
    hops(VA + 2 * K256 + 0x100, p4);
    T_CHECK(is_0(p4));

    // 4. a vertex buffer in the virtual pool (VA + 128 KiB -> PH + 128 KiB), colours from it
    {
        struct V { float x, y, z, w; uint8_t col[4]; };
        const V tri[3] = {{-1, -1, 0, 1, {80, 160, 240, 255}}, {3, -1, 0, 1, {80, 160, 240, 255}}, {-1, 3, 0, 1, {80, 160, 240, 255}}};
        memcpy(phys + 2 * K64, tri, sizeof tri);
        cg_core_written(c, PH + 2 * K64, sizeof tri);
        Sph vh2(CG_SHADER_VERTEX);
        vh2.vtg_in(0), vh2.vtg_in(1), vh2.vtg_pos_out(), vh2.vtg_out(0);
        Stage vs2 = make_stage(CG_SHADER_VERTEX, vh2.b, {ald(0, 0x80, 4), ald(4, 0x90, 4), ast(0x70, 0, 4), ast(0x80, 4, 4)});
        Sph ph2(CG_SHADER_FRAGMENT);
        ph2.b[0x18] = 0x55, ph2.b[0x48] |= 0xf;
        Stage fs2 = make_stage(CG_SHADER_FRAGMENT, ph2.b, {ipa(0, 0x80), ipa(1, 0x84), ipa(2, 0x88), ipa(3, 0x8c)});
        CgStageCode sc2[2] = {
            {CG_STAGE_VS, vs2.ctl.data(), vs2.code.data(), (uint32_t)vs2.code.size(), (uint32_t)vs2.ctl.size()},
            {CG_STAGE_FS, fs2.ctl.data(), fs2.code.data(), (uint32_t)fs2.code.size(), (uint32_t)fs2.ctl.size()}};
        uint32_t prog2 = cg_core_program(c, sc2, 2);
        r.start();
        targets();
        CgRecClearColor *cl = r.put<CgRecClearColor>(CG_REC_CLEAR_COLOR);
        cl->slot = 0, cl->mask = 0xf, cl->c.f[3] = 1.0f;
        CgRecViewports *vp = r.put<CgRecViewports>(CG_REC_VIEWPORTS);
        vp->first = 0, vp->n = 1, vp->v[0][2] = 64, vp->v[0][3] = 64;
        CgRecVattr *va = r.put<CgRecVattr>(CG_REC_VATTR);
        va->first = 0, va->n = 2, va->a[0] = CgVattr{0x2e, 0, 0}, va->a[1] = CgVattr{0x25, 16, 0};
        CgRecVstream *vst = r.put<CgRecVstream>(CG_REC_VSTREAM);
        vst->first = 0, vst->n = 1, vst->stride[0] = sizeof(V);
        CgRecVbuf *vbr = r.put<CgRecVbuf>(CG_REC_VBUF);
        vbr->first = 0, vbr->n = 1, vbr->r[0] = CgRange{VA + 2 * K64, sizeof tri};
        CgRecProgram *pr = r.put<CgRecProgram>(CG_REC_PROGRAM);
        pr->program = prog2, pr->stages = 1 | 2;
        draw();
        submit(c);
        T_CHECK(cg_core_read_image(c, &rt, &vw, &rg, px, 256, sizeof px));
        const uint8_t *mid = px + (32 * 64 + 32) * 4;
        T_CHECK(mid[0] == 80 && mid[1] == 160 && mid[2] == 240 && mid[3] == 255);
    }

    // 5. an update across both runs: its halves land in the two physical places
    r.start();
    CgRecUpdate *u = r.put<CgRecUpdate>(CG_REC_UPDATE, 32);
    u->dst = VA + K256 - 16, u->size = 32;
    for (int i = 0; i < 32; i++) ((uint8_t *)(u + 1))[i] = (uint8_t)(0xa0 + i);
    submit(c);
    T_EQ_U64(phys[K256 - 16], 0xa0);
    T_EQ_U64(phys[K256 - 1], 0xaf);
    T_EQ_U64(phys[2 * K256], 0xb0);
    T_EQ_U64(phys[2 * K256 + 15], 0xbf);
    T_EQ_U64(phys[K256], 0);   // (the bytes after the first run's end: not written)

    // 6. remap: [VA, VA + 64 KiB) -> PH + 768 KiB (col_b), the texture's page -> PH + 832 KiB (new texels)
    fill(13 * K64, 7, 77, 177);
    CgPoolMapping re[2] = {{VA, PH + 3 * K256, K64}, {VA + K64, PH + 13 * K64, K64}};
    T_CHECK(cg_core_pool_map(c, re, 2));
    probe(VA + 0x100, p4);
    T_CHECK(is_b(p4));
    hops(VA + 0x100, p4);
    T_CHECK(is_b(p4));
    T_CHECK(cg_core_read_image(c, &vt, &vw, &rg, px, 256, sizeof px));
    T_CHECK(px[0] == 7 && px[1] == 77 && px[2] == 177);
    // 7. unmap: reads through it give zeros
    CgPoolMapping un = {VA, 0, K64};
    T_CHECK(cg_core_pool_map(c, &un, 1));
    probe(VA + 0x100, p4);
    T_CHECK(is_0(p4));
    hops(VA + 0x100, p4);
    T_CHECK(is_0(p4));
    // 8. the physical pool goes first: the virtual pages mapped to it reach nothing
    cg_core_pool_remove(c, PH);
    probe(VA + K256 + 0x100, p4);
    T_CHECK(is_0(p4));
    hops(VA + K256 + 0x100, p4);
    T_CHECK(is_0(p4));
    cg_core_pool_remove(c, VA);
    cg_core_destroy(c);
#ifdef _WIN32
    _aligned_free(phys);
#else
    free(phys);
#endif
    printf("t_core_vk: virtual_pool (%s): ok\n", mode == CG_MEM_IMPORT ? "import" : "mirror");
}

// The ring has four pages here. Five dirty pages force the last copy into a new part.
uint64_t sparse_pages(void *, uint64_t addr, uint64_t, uint64_t *pages, uint64_t max) {
    if (max < 8) return UINT64_MAX;
    int n = 0;
    for (int i : {0, 1, 3, 5, 7}) pages[n++] = addr + 4096 * i;
    return n;
}

PFN_vkCmdCopyBuffer saved_copy;
std::vector<std::vector<VkBufferCopy>> mirror_commands;
VKAPI_ATTR void VKAPI_CALL observe_copy(VkCommandBuffer cb, VkBuffer src, VkBuffer dst, uint32_t count, const VkBufferCopy *r) {
    mirror_commands.emplace_back(r, r + count);
    saved_copy(cb, src, dst, count, r);
}

PFN_vkGetSemaphoreCounterValue saved_poll;
int staging_polls;
VKAPI_ATTR VkResult VKAPI_CALL observe_poll(VkDevice dev, VkSemaphore sem, uint64_t *value) {
    staging_polls++;
    return saved_poll(dev, sem, value);
}

PFN_vkWaitSemaphores staging_wait;
VkSemaphore observed_timeline;
uint64_t observed_wait;
VKAPI_ATTR VkResult VKAPI_CALL observe_wait(VkDevice device, const VkSemaphoreWaitInfo *info, uint64_t timeout) {
    for (uint32_t i = 0; i < info->semaphoreCount; i++)
        if (info->pSemaphores[i] == observed_timeline) observed_wait = std::max(observed_wait, info->pValues[i]);
    return staging_wait(device, info, timeout);
}

PFN_vkWaitForFences saved_fence_wait;
VkFence observed_present;
unsigned present_waits;
VKAPI_ATTR VkResult VKAPI_CALL observe_present_wait(VkDevice device, uint32_t count, const VkFence *fences, VkBool32 all, uint64_t ns) {
    if (ns)
        for (uint32_t i = 0; i < count; i++) present_waits += fences[i] == observed_present;
    return saved_fence_wait(device, count, fences, all, ns);
}

VKAPI_ATTR VkResult VKAPI_CALL before_batch_two(VkDevice dev, VkSemaphore sem, uint64_t *value) {
    if (sem != observed_timeline) return saved_poll(dev, sem, value);
    *value = 1;
    return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL hide_readback_progress(VkDevice, VkSemaphore, uint64_t *value) {
    *value = 0;
    return VK_SUCCESS;
}

uint64_t write_one_page(void *, uint64_t addr, uint64_t size, uint64_t *pages, uint64_t max) {
    const uint64_t page = A(4096);
    if (!max || page < addr || page - addr >= size) return 0;
    pages[0] = page;
    return 1;
}

void upload_readback_range_test() {
    CgCoreConfig cfg{};
    cfg.device = CG_DEVICE_VULKAN;
    cfg.mem_mode = CG_MEM_MIRROR;
    CgCoreHost host = {nullptr, write_one_page, quiet};
    const char *why = "";
    cg::Backend *be = cg::vk_backend_new(&cfg, &host, &why);
    T_CHECK(be);
    if (!be) return;
    auto *v = static_cast<cg::Vk *>(be->self);
    if (!v->fast_readback) { be->destroy(v); return; }
    memset(mem, 0, 4 * 4096);
    be->pool_add(v, A(0), 4 * 4096, CG_POOL_CPU_VISIBLE, nullptr);
    cg::vk_cmd_begin(v);
    T_CHECK(cg::vk_mem_buf(v, A(0), 4 * 4096));
    cg::vk_mem_upload(v, v->cur_cb);
    cg::vk_mem_readback_fill(v, A(4096 + 3), 20, 0x44332211, 1);
    T_EQ_U64(cg::vk_cmd_submit(v, 1, true), VK_SUCCESS);
    cg::vk_cmd_begin(v);
    cg::vk_mem_readback_fill(v, A(8192), 16, 0x11111111, 2);
    T_EQ_U64(cg::vk_cmd_submit(v, 2, true), VK_SUCCESS);
    v->submitted = 2;
    cg::vk_cmd_begin(v);
    mem[4096 + 10] = 0xee;

    observed_timeline = v->seq_tl;
    observed_wait = 0;
    staging_wait = cg::vkWaitSemaphores;
    saved_poll = cg::vkGetSemaphoreCounterValue;
    cg::vkWaitSemaphores = observe_wait;
    cg::vkGetSemaphoreCounterValue = hide_readback_progress;
    cg::vk_mem_upload(v, v->cur_cb);
    cg::vkGetSemaphoreCounterValue = saved_poll;
    cg::vkWaitSemaphores = staging_wait;
    T_EQ_U64(observed_wait, 1);
    const uint8_t pattern[] = {0x11, 0x22, 0x33, 0x44};
    for (unsigned i = 0; i < 20; ++i)
        T_EQ_U64(mem[4096 + 3 + i], i == 7 ? 0xee : pattern[i % 4]);
    T_EQ_U64(mem[8192], 0);
    cg::vk_mem_readback_drain(v, 2, cg::ReadbackScope::ThroughBatch);
    T_EQ_U64(mem[8192], 0x11);
    T_EQ_U64(cg::vk_cmd_submit(v, 0, true), VK_SUCCESS);
    be->destroy(v);
}

uint64_t *readback_store;
constexpr uint64_t readback_store_value = 0xf1e2d3c4b5a69788ull;

VKAPI_ATTR VkResult VKAPI_CALL store_during_readback_wait(VkDevice device, const VkSemaphoreWaitInfo *info,
                                                        uint64_t timeout) {
    if (readback_store) {
        __atomic_store_n(readback_store, readback_store_value, __ATOMIC_RELAXED);
        readback_store = nullptr;
    }
    return observe_wait(device, info, timeout);
}

void upload_readback_gpu_order_test(bool mixed) {
    CgCoreConfig cfg{};
    cfg.device = CG_DEVICE_VULKAN, cfg.mem_mode = CG_MEM_MIRROR;
    std::string overlap_event;
    const auto clean = +[](void *, uint64_t, uint64_t, uint64_t *, uint64_t) { return uint64_t{0}; };
    CgCoreHost host = {&overlap_event, mixed ? write_one_page : clean, [](void *user, const char *line) {
        if (strstr(line, "pool upload-readback-wait")) *static_cast<std::string *>(user) = line;
    }};
    const char *why = "";
    cg::Backend *be = cg::vk_backend_new(&cfg, &host, &why);
    T_CHECK(be);
    if (!be) return;
    auto *v = static_cast<cg::Vk *>(be->self);
    if (!v->seq_tl) { be->destroy(v); return; }
    v->readback_gpu_order = true;
    v->diag_pools = true;
    constexpr uint64_t offset = 4096 + 64;
    memset(mem, 0, 8192);
    be->pool_add(v, A(0), 8192, CG_POOL_CPU_VISIBLE, nullptr);
    cg::vk_cmd_begin(v);
    const cg::PoolBuf *p = cg::vk_mem_buf(v, A(0), 8192);
    T_CHECK(p && p->buf);
    if (!p || !p->buf) { be->destroy(v); return; }
    const uint64_t size = mixed ? 4 : 16;
    cg::vk_barrier_all(v->cur_cb);
    cg::vkCmdFillBuffer(v->cur_cb, p->buf, offset, size, 0x44444444);
    cg::vk_mem_readback_fill(v, A(offset), size, 0x44444444, 1, p->buf);
    T_EQ_U64(cg::vk_cmd_submit(v, 1, true), VK_SUCCESS);
    v->submitted = 1;
    cg::vk_cmd_begin(v);
    be->written(v, A(offset), mixed ? 8 : size, false);

    observed_timeline = v->seq_tl;
    observed_wait = 0;
    staging_wait = cg::vkWaitSemaphores;
    saved_poll = cg::vkGetSemaphoreCounterValue;
    if (mixed) readback_store = reinterpret_cast<uint64_t *>(mem + offset);
    cg::vkWaitSemaphores = store_during_readback_wait;
    cg::vkGetSemaphoreCounterValue = hide_readback_progress;
    T_CHECK(cg::vk_mem_upload(v, v->cur_cb));
    T_EQ_U64(observed_wait, mixed ? 1 : 0);
    T_EQ_U64(p->diag_initial_bytes, 8192);
    T_EQ_U64(p->diag_waits, mixed ? 1 : 0);
    if (mixed) {
        T_CHECK(!readback_store);
        readback_store = nullptr;
        T_EQ_U64(p->diag_mirror_bytes, 4096 + 8);
        T_CHECK(overlap_event.find("overlap=") != std::string::npos);
    } else {
        T_CHECK(overlap_event.empty());
        T_EQ_U64(p->diag_mirror_bytes, 0);
        T_EQ_U64(mem[offset], 0);
        T_CHECK(cg::vk_mem_readback_cpu(v, A(offset), 4));
        T_EQ_U64(observed_wait, 1);
        T_EQ_U64(mem[offset], 0x44);
    }
    cg::vkGetSemaphoreCounterValue = saved_poll;
    cg::vkWaitSemaphores = staging_wait;

    cg::Alloc read;
    const VkBuffer dst = cg::vk_buffer(v, 16, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, &read);
    T_CHECK(dst);
    if (dst) {
        cg::vk_barrier_all(v->cur_cb);
        const VkBufferCopy copy{offset, 0, 16};
        cg::vkCmdCopyBuffer(v->cur_cb, p->buf, dst, 1, &copy);
    }
    T_EQ_U64(cg::vk_cmd_submit(v, 2, true), VK_SUCCESS);
    v->submitted = 2;
    T_EQ_U64(cg::vk_wait(v, 2, "test_gpu_order"), VK_SUCCESS);
    if (dst) {
        uint64_t word;
        memcpy(&word, read.map, sizeof word);
        T_EQ_U64(word, mixed ? readback_store_value : 0x4444444444444444ull);
        cg::vkDestroyBuffer(v->dev, dst, nullptr), cg::vk_free(v, &read);
    }
    be->destroy(v);
}

void cpu_readback_newest_writer_test() {
    CgCoreConfig cfg{};
    cfg.device = CG_DEVICE_VULKAN, cfg.mem_mode = CG_MEM_MIRROR;
    CgCoreHost host = {nullptr, [](void *, uint64_t, uint64_t, uint64_t *, uint64_t) { return uint64_t{0}; }, quiet};
    const char *why = "";
    cg::Backend *be = cg::vk_backend_new(&cfg, &host, &why);
    T_CHECK(be);
    if (!be) return;
    auto *v = static_cast<cg::Vk *>(be->self);
    if (!v->seq_tl) { be->destroy(v); return; }
    v->readback_gpu_order = true;
    memset(mem, 0, 8192);
    be->pool_add(v, A(0), 8192, CG_POOL_CPU_VISIBLE, nullptr);
    const cg::PoolBuf *p = cg::vk_mem_buf(v, A(0), 8192);
    T_CHECK(p && p->buf);
    if (!p || !p->buf) { be->destroy(v); return; }
    CgRange clean{};
    T_CHECK(be->cpu_handle_range(v, A(4096), 4, clean));
    T_EQ_U64(clean.addr, A(0));
    T_EQ_U64(clean.size, 8192);
    for (uint64_t fence = 1; fence <= 2; ++fence) {
        cg::vk_cmd_begin(v);
        const uint32_t value = fence == 1 ? 0x11111111 : 0x22222222;
        const uint64_t offset = fence == 1 ? 4088 : 4096, size = fence == 1 ? 16 : 4;
        cg::vk_barrier_all(v->cur_cb);
        cg::vkCmdFillBuffer(v->cur_cb, p->buf, offset, size, value);
        cg::vk_mem_readback_fill(v, A(offset), size, value, fence, p->buf);
        T_EQ_U64(cg::vk_cmd_submit(v, fence, true), VK_SUCCESS);
        v->submitted = fence;
    }
    cg::vk_cmd_begin(v);
    be->written(v, A(4088), 8, false);
    observed_timeline = v->seq_tl;
    observed_wait = 0;
    staging_wait = cg::vkWaitSemaphores;
    saved_poll = cg::vkGetSemaphoreCounterValue;
    cg::vkWaitSemaphores = observe_wait;
    cg::vkGetSemaphoreCounterValue = hide_readback_progress;
    T_CHECK(cg::vk_mem_upload(v, v->cur_cb));
    T_EQ_U64(observed_wait, 0);
    T_EQ_U64(v->readbacks.size(), 2);
    T_EQ_U64(cg::vk_wait_seq(v, 1, "test_intervening_drain", 1, 0, true), VK_SUCCESS);
    T_EQ_U64(v->readbacks.size(), 1);
    T_EQ_U64(mem[4096], 0x11);
    observed_wait = 0;
    CgRange reusable{};
    T_CHECK(be->cpu_handle_range(v, A(4096), 4, reusable));
    T_EQ_U64(observed_wait, 2);
    T_EQ_U64(mem[4096], 0x22);
    T_EQ_U64(reusable.size, 0);
    cg::vkGetSemaphoreCounterValue = saved_poll;
    cg::vkWaitSemaphores = staging_wait;
    T_EQ_U64(cg::vk_cmd_submit(v, 0, true), VK_SUCCESS);
    be->destroy(v);
}

void invalidate_readback_part_test() {
    CgCoreConfig cfg{};
    cfg.device = CG_DEVICE_VULKAN, cfg.mem_mode = CG_MEM_MIRROR;
    CgCoreHost host = {nullptr, written, quiet};
    const char *why = "";
    cg::Backend *be = cg::vk_backend_new(&cfg, &host, &why);
    T_CHECK(be);
    if (!be) return;
    auto *v = static_cast<cg::Vk *>(be->self);
    memset(mem, 0, 4096);
    be->pool_add(v, A(0), 4096, CG_POOL_CPU_VISIBLE, nullptr);
    cg::vk_cmd_begin(v);
    cg::vk_mem_readback_fill(v, A(256), 16, 0x11223344, 1);
    T_EQ_U64(cg::vk_cmd_submit(v, 0, true), VK_SUCCESS);   // first part, batch fence stays unsignaled
    T_CHECK(be->may_readback(v, A(256), 16));
    T_CHECK(!be->may_readback(v, A(256) ^ (1ull << 20), 16));
    cg::vk_cmd_begin(v);
    T_EQ_U64(cg::vk_cmd_submit(v, 1, true), VK_SUCCESS);

    observed_timeline = v->seq_tl;
    observed_wait = 0;
    staging_wait = cg::vkWaitSemaphores;
    cg::vkWaitSemaphores = observe_wait;
    be->write_back(v, A(256), 16);
    cg::vkWaitSemaphores = staging_wait;
    T_EQ_U64(observed_wait, 1);
    T_EQ_U64(mem[256], 0x44);
    T_CHECK(!be->may_readback(v, A(256), 16));
    v->submitted = 1;
    be->destroy(v);
}

void writeback_granules_test() {
    CgCoreConfig cfg{};
    cfg.device = CG_DEVICE_VULKAN;
    CgCoreHost host = {nullptr, nullptr, quiet};
    const char *why = "";
    cg::Backend *be = cg::vk_backend_new(&cfg, &host, &why);
    T_CHECK(be);
    if (!be) return;
    auto *v = static_cast<cg::Vk *>(be->self);
    if (!v->incremental_writeback) { be->destroy(v); return; }
    v->strict_import = false;
    const uint64_t base = 0x20000000, granule = 1ull << cg::Vk::WB_SHIFT;
    constexpr uint32_t flags = CG_POOL_CPU_VISIBLE | CG_POOL_TEXTURE_ONLY;
    be->pool_add(v, base, 3 * granule, flags, nullptr);
    cg::Img a{}, b{};
    a.aspects = b.aspects = VK_IMAGE_ASPECT_COLOR_BIT;
    a.d = b.d = image();
    a.d.addr = base + granule / 2, a.d.size = granule;
    b.d.addr = base + granule, b.d.size = 4096;
    cg::vk_img_write_back_hint(v, a.d);
    T_CHECK(cg::vk_may_write_back(v, base, 1));
    cg::vk_img_write_back_mark(v);
    T_CHECK(!cg::vk_may_write_back(v, base, 1));

    cg::vk_img_gpu_wrote(v, &a);
    cg::vk_img_gpu_wrote(v, &b);
    cg::vk_img_gpu_wrote(v, &b);
    cg::vk_img_write_back_mark(v);
    T_CHECK(cg::vk_may_write_back(v, base, 1));
    cg::vk_img_write_back_forget(v, &a);
    T_CHECK(!cg::vk_may_write_back(v, base, 1));
    T_CHECK(cg::vk_may_write_back(v, b.d.addr, 1));
    be->pool_add(v, b.d.addr, 4096, flags | CG_POOL_NO_CPU_WRITE, nullptr);
    T_CHECK(!cg::vk_may_write_back(v, b.d.addr, 1));
    T_CHECK(!cg::vk_mem_find(v, b.d.addr + 4096, 1));
    be->pool_remove(v, b.d.addr, 0);
    T_CHECK(cg::vk_may_write_back(v, b.d.addr, 1));
    cg::vk_img_write_back_forget(v, &b);
    T_CHECK(!cg::vk_may_write_back(v, b.d.addr, 1));

    cg::Img virt{};
    virt.aspects = VK_IMAGE_ASPECT_COLOR_BIT;
    virt.d = b.d;
    virt.d.addr = base - granule;
    virt.d.size = 3072;
    virt.runs = std::make_unique<std::vector<cg::Img::Run>>();
    virt.runs->push_back({0, b.d.addr, 1024});
    virt.runs->push_back({1024, b.d.addr + 2048, 2048});
    be->pool_add(v, b.d.addr, b.d.size, flags | CG_POOL_NO_CPU_WRITE, nullptr);
    cg::vk_img_gpu_wrote(v, &virt);
    T_CHECK(!cg::vk_may_write_back(v, b.d.addr, 1));
    be->pool_remove(v, b.d.addr, 0);
    T_CHECK(cg::vk_may_write_back(v, b.d.addr, 1));
    T_CHECK(!cg::vk_may_write_back(v, virt.d.addr, 1));
    be->pool_add(v, b.d.addr, b.d.size, flags | CG_POOL_NO_CPU_WRITE, nullptr);
    T_CHECK(!cg::vk_may_write_back(v, b.d.addr, 1));
    cg::vk_img_write_back_forget(v, &virt);
    be->pool_remove(v, b.d.addr, 0);
    T_CHECK(!cg::vk_may_write_back(v, b.d.addr, 1));

    v->strict_import = true;
    const uint64_t run_a = base, run_b = base + 2 * granule;
    cg::Img split{};
    split.aspects = VK_IMAGE_ASPECT_COLOR_BIT;
    split.d = image();
    split.d.addr = base - granule;
    split.d.target = 4, split.d.layers = split.layers = 2;
    split.d.layer_size = granule, split.d.size = 2 * granule;
    split.runs = std::make_unique<std::vector<cg::Img::Run>>(
        std::initializer_list<cg::Img::Run>{{0, run_a, granule}, {granule, run_b, granule}});
    cg::vk_img_gpu_wrote(v, &split, 0, 0, 1);
    const auto check_spans = [&] {
        T_CHECK(split.wb_indexed);
        T_CHECK(cg::vk_may_write_back(v, run_a, 1));
        T_CHECK(!cg::vk_may_write_back(v, run_b, 1));
        T_EQ_U64(v->wb_granules.size(), 1);
        const auto it = v->wb_granules.find(run_a >> cg::Vk::WB_SHIFT);
        T_CHECK(it != v->wb_granules.end() && it->second.image_refs == 1);
    };
    check_spans();
    be->pool_add(v, run_b, granule, flags | CG_POOL_NO_CPU_WRITE, nullptr);
    const auto *shadow = cg::vk_mem_find(v, run_b, granule);
    T_CHECK(shadow && shadow->no_cpu_write);
    check_spans();
    cg::vk_img_write_back_hint_subresource(v, &split, 0, 0, 2);
    const auto hinted = v->wb_granules.find(run_a >> cg::Vk::WB_SHIFT);
    T_CHECK(hinted != v->wb_granules.end() && hinted->second.hint_mask);
    check_spans();
    cg::vk_img_write_back_mark(v);

    // Register the synthetic image for the rebuild, which scans the image cache.
    v->imgs.emplace(split.d.addr, &split);
    v->incremental_writeback = false;
    cg::vk_img_write_back_mark(v);
    check_spans();
    v->incremental_writeback = true;
    v->imgs.erase(split.d.addr);
    be->pool_remove(v, run_b, 0);
    check_spans();
    cg::vk_img_write_back_forget(v, &split);
    T_CHECK(split.wb_tracked.empty() && !split.wb_indexed);
    T_CHECK(v->wb_granules.empty() && !v->wb_any);
    v->owned_subresources -= (uint32_t)split.owned->size();

    const uint64_t layer1 = base + granule;
    for (bool virtual_image : {false, true}) {
        cg::Img im{};
        im.d = image();
        im.d.addr = virtual_image ? base - granule : base;
        im.d.target = 4, im.d.layers = im.layers = 2;
        im.d.layer_size = granule, im.d.size = 2 * granule;
        im.aspects = VK_IMAGE_ASPECT_COLOR_BIT;
        if (virtual_image) {
            im.runs = std::make_unique<std::vector<cg::Img::Run>>();
            im.runs->push_back({0, base, im.d.size});
        }
        T_CHECK(cg::vk_img_has_writable_subresource(v, &im, 0, 0, 1));
        T_CHECK(cg::vk_img_has_writable_subresource(v, &im, 0, 1, 1));
        cg::vk_img_gpu_wrote(v, &im, 0, 0, 1);
        for (int cycle = 0; cycle < 2; ++cycle) {
            be->pool_add(v, layer1, granule, flags | CG_POOL_NO_CPU_WRITE, nullptr);
            T_CHECK(!cg::vk_img_has_writable_subresource(v, &im, 0, 1, 1));
            T_CHECK(!cg::vk_may_write_back(v, layer1, 1));
            cg::vk_img_gpu_wrote(v, &im, 0, 1, 1);
            T_CHECK(im.owned && im.owned->size() == 2);
            T_CHECK(cg::vk_may_write_back(v, base, 1));
            T_CHECK(!cg::vk_may_write_back(v, layer1, 1));
            T_EQ_U64(v->wb_granules.size(), 1);

            be->pool_remove(v, layer1, 0);
            T_CHECK(cg::vk_may_write_back(v, base, 1));
            T_CHECK(cg::vk_may_write_back(v, layer1, 1));
            T_EQ_U64(v->wb_granules.size(), 2);
            for (const auto &[g, ref] : v->wb_granules) T_EQ_U64(ref.image_refs, 1);
        }
        cg::vk_img_write_back_forget(v, &im);
        T_CHECK(v->wb_granules.empty() && !v->wb_any);
        if (im.owned) v->owned_subresources -= (uint32_t)im.owned->size();
    }
    be->destroy(v);
}

void writeback_capability_test() {
    auto v = std::make_unique<cg::Vk>();
    v->incremental_writeback = true;
    cg::Img im{};
    im.d = image();
    im.d.addr = 1ull << cg::Vk::WB_SHIFT;
    im.aspects = VK_IMAGE_ASPECT_COLOR_BIT;
    im.layers = 1;
    v->pools.emplace_back();
    auto &pool = v->pools.back();
    pool.addr = im.d.addr, pool.size = im.d.size, pool.cpu_visible = 1;
    const auto bit_word = (im.d.addr >> cg::Vk::WB_SHIFT) / 64;
    const auto check_untracked = [&] {
        T_CHECK(!im.wb_stale && !im.wb_indexed && !im.owned);
        T_CHECK(v->wb_granules.empty());
        T_EQ_U64(v->wb_bits[bit_word], 0);
        T_EQ_U64(v->wb_any, 0);
    };
    for (bool strict : {false, true}) {
        v->strict_import = strict;
        for (bool astc : {false, true}) {
            im.astc_bw = astc ? 4 : 0;
            im.d.samples = astc ? 1 : 4;
            cg::vk_img_gpu_wrote(v.get(), &im, 0);
            check_untracked();
            cg::vk_img_write_back_add(v.get(), &im);
            check_untracked();
            cg::vk_img_write_back_hint_subresource(v.get(), &im, 0, 0, 1);
            if (!astc) cg::vk_img_write_back_hint(v.get(), im.d);
            check_untracked();
        }
    }
}

void strict_writeback_pool_reindex_test() {
    auto v = std::make_unique<cg::Vk>();
    v->strict_import = v->incremental_writeback = true;
    constexpr uint64_t granule = 1ull << cg::Vk::WB_SHIFT, base = 4 * granule;
    constexpr uint64_t split = 4096, second_run = base + 2 * granule;
    v->pools.emplace_back();
    auto &pool = v->pools.back();
    pool.addr = base, pool.size = 4 * granule, pool.cpu_visible = 1;
    for (bool runs : {false, true}) {
        cg::Img im{};
        im.d = image();
        im.d.addr = runs ? base - granule : base;
        im.d.layer_size = granule;
        im.d.size = 2 * granule;
        im.d.target = 4, im.d.layers = im.layers = 2;
        im.aspects = VK_IMAGE_ASPECT_COLOR_BIT;
        if (runs) im.runs = std::make_unique<std::vector<cg::Img::Run>>(
            std::initializer_list<cg::Img::Run>{{0, base, split}, {split, second_run, im.d.size - split}});
        // Use the first whole granule after the owned bytes on the second run.
        const uint64_t unowned_page = (runs ? second_run : base) + granule;
        const auto check_index = [&] {
            T_CHECK(im.wb_stale && im.wb_indexed);
            T_EQ_U64(v->wb_granules.size(), runs ? 2 : 1);
            for (const auto &[g, ref] : v->wb_granules) T_EQ_U64(ref.image_refs, 1);
            T_CHECK(cg::vk_may_write_back(v.get(), base, 1));
            T_CHECK(!cg::vk_may_write_back(v.get(), unowned_page, 1));
            if (runs) {
                T_CHECK(cg::vk_may_write_back(v.get(), second_run, 1));
                T_CHECK(!cg::vk_may_write_back(v.get(), im.d.addr, 1));
            }
        };
        cg::vk_img_gpu_wrote(v.get(), &im, 0, 0, 1);
        cg::vk_img_gpu_wrote(v.get(), &im, 0, 0, 1);
        check_index();
#ifdef __PROSPERO__
        if (!runs) {
            CgImage hint = image();
            hint.addr = base + hint.size, hint.size = 4096;
            T_EQ_U64(cg::vk_img_native_copy_hazard(v.get(), base, 1), 1);
            T_EQ_U64(cg::vk_img_native_copy_hazard(v.get(), hint.addr, 1), 0);
            cg::vk_img_write_back_hint(v.get(), hint);
            T_EQ_U64(cg::vk_img_native_copy_hazard(v.get(), hint.addr, 1), 1);
            cg::vk_img_write_back_mark(v.get());
            T_EQ_U64(cg::vk_img_native_copy_hazard(v.get(), hint.addr, 1), 0);
            T_EQ_U64(cg::vk_img_native_copy_hazard(v.get(), base, 1), 1);
        }
#endif
        for (int cycle = 0; cycle < 2; ++cycle) {
            pool.no_cpu_write = 1;
            cg::vk_img_write_back_pools_changed(v.get(), base, base + pool.size);
            T_CHECK(im.wb_stale && !im.wb_indexed);
            T_CHECK(v->wb_granules.empty() && !v->wb_any);
            T_CHECK(!cg::vk_may_write_back(v.get(), base, 1));
            pool.no_cpu_write = 0;
            cg::vk_img_write_back_pools_changed(v.get(), base, base + pool.size);
            check_index();
        }
        cg::vk_img_write_back_forget(v.get(), &im);
        T_CHECK(!im.wb_stale && !im.wb_indexed);
        T_CHECK(v->wb_granules.empty() && !v->wb_any);
        v->owned_subresources -= (uint32_t)im.owned->size();
    }
}

PFN_vkQueueSubmit2 real_queue_submit;
VkResult forced_submit_error;
VKAPI_ATTR VkResult VKAPI_CALL fail_ticket_submit(VkQueue queue, uint32_t n, const VkSubmitInfo2 *si, VkFence fence) {
    if (n == 1 && si->signalSemaphoreInfoCount == 2 && forced_submit_error != VK_SUCCESS) {
        const VkResult error = forced_submit_error;
        forced_submit_error = VK_SUCCESS;
        return error;
    }
    return real_queue_submit(queue, n, si, fence);
}

void failed_batch_submit_test() {
    CgCoreConfig cfg{};
    cfg.device = CG_DEVICE_VULKAN;
    const char *why = "";
    CgCoreHost host = {nullptr, nullptr, quiet};
    cg::Backend *be = cg::vk_backend_new(&cfg, &host, &why);
    T_CHECK(be != nullptr);
    if (!be) return;
    auto *v = (cg::Vk *)be->self;
    cg::vk_cmd_begin(v);
    T_EQ_U64(cg::vk_cmd_submit(v, 0, true), VK_SUCCESS);
    cg::vk_cmd_begin(v);
    CgImage desc = image();
    cg::Img *im = cg::vk_img_get(v, &desc, 0);
    T_CHECK(im != nullptr);
    if (im) cg::vk_img_prepare(v, v->cur_cb, im);
    uint64_t readback = 0;
    cg::vk_mem_readback_fill(v, (uintptr_t)&readback, sizeof readback, 0xaaaaaaaa, 1);
    observed_timeline = v->seq_tl;
    observed_wait = 0;
    staging_wait = cg::vkWaitSemaphores;
    real_queue_submit = cg::vkQueueSubmit2;
    cg::vkWaitSemaphores = observe_wait;
    cg::vkQueueSubmit2 = fail_ticket_submit;
    forced_submit_error = VK_ERROR_OUT_OF_DEVICE_MEMORY;
    T_CHECK(cg::vk_cmd_submit(v, 1, true) == VK_ERROR_OUT_OF_DEVICE_MEMORY);
    cg::vkWaitSemaphores = staging_wait;
    T_EQ_U64(observed_wait, 0);   // layout repair retires on the GPU
    T_EQ_U64(be->fence_done(v), 0);
    T_EQ_U64(readback, 0);
    T_CHECK(be->fence_failed(v, 1));
    T_CHECK(!be->fence_wait(v, 1, 0));
    T_CHECK(!be->fence_failed(v, 0));
    cg::vk_cmd_begin(v);
    forced_submit_error = VK_ERROR_UNKNOWN;
    T_CHECK(cg::vk_cmd_submit(v, 2, true) == VK_ERROR_UNKNOWN);
    cg::vkQueueSubmit2 = real_queue_submit;

    cg::vk_cmd_begin(v);
    if (im) {
        const VkClearColorValue color = {};
        const VkImageSubresourceRange all = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        cg::vkCmdClearColorImage(v->cur_cb, im->img, VK_IMAGE_LAYOUT_GENERAL, &color, 1, &all);
    }
    cg::vk_mem_readback_fill(v, (uintptr_t)&readback, sizeof readback, 0xbbbbbbbb, 3);
    T_EQ_U64(cg::vk_cmd_submit(v, 3, true), VK_SUCCESS);
    T_CHECK(be->fence_wait(v, 3, 1000000000));
    T_EQ_U64(be->fence_done(v), 3);
    T_EQ_U64(readback, 0xbbbbbbbbbbbbbbbbull);
    T_CHECK(be->fence_failed(v, 1));
    T_CHECK(be->fence_failed(v, 2));
    T_CHECK(!be->fence_wait(v, 1, 0));
    be->destroy(v);
}


void mirror_journal_test() {
    constexpr uint64_t page = 4096, overflow_pages = 4097;
    using Guest = uint32_t[overflow_pages * page / 4];
    auto *storage = static_cast<Guest *>(mirror_guest_memory(sizeof(Guest)));
    if (!storage) return;
    auto &guest = *storage;
    const uint64_t addr = (uintptr_t)guest;
    CgCoreConfig cfg{};
    cfg.device = CG_DEVICE_VULKAN;
    cfg.mem_mode = CG_MEM_MIRROR;
    plat_mark_host_enable(PLAT_WIN_DEFAULT_SPAN);
    struct Published {
        uint64_t first, last, queries;
        bool checking;
    } published{addr, addr + sizeof guest - page, 0, false};
    auto take = [](void *user, uint64_t a, uint64_t n, uint64_t *pages, uint64_t max) {
        auto &p = *static_cast<Published *>(user);
        if (p.checking) {
            T_CHECK(plat_mirror_gpu_page(p.first));
            T_CHECK(plat_mirror_gpu_page(p.last));
            PlatMirrorStats journal;
            plat_mirror_measure(&journal);
            T_EQ_U64(journal.heavy_barriers, plat_mirror_store_fence_required ? 0 : 1);
            ++p.queries;
        }
        return plat_mark_collect(a, n, pages, max, 1);
    };
    const CgCoreHost host = {&published, take, quiet, nullptr, [](void *, uint64_t, uint64_t) { return 1; }};
    const char *why = nullptr;
    cg::Backend *be = cg::vk_backend_new(&cfg, &host, &why);
    T_CHECK(be != nullptr);
    if (!be) return;
    auto *v = (cg::Vk *)be->self;
    plat_mirror_enable(1);
    cg::vk_mem_pool_add(v, addr, sizeof guest, CG_POOL_CPU_VISIBLE, nullptr);
    const cg::PoolBuf *p = cg::vk_mem_buf(v, addr, sizeof guest);
    T_CHECK(p != nullptr);
    if (!p) { plat_mirror_enable(0); be->destroy(v); return; }
    auto store = [](uint32_t *dst, uint32_t value) {
        int token = plat_mirror_prewrite(dst, sizeof value);
        T_CHECK(token);
        *dst = value;
        plat_mirror_native_end(token, dst, sizeof value);
    };
    cg::vk_cmd_begin(v);
    // First interleaving: the second CPU check finishes before the publisher sets the bit.
    const uint8_t *bits = plat_mirror_write_bitmap;
    T_CHECK(!plat_mirror_test(bits, addr, 4));
    guest[18] = 6;
    plat_mark_host_write(guest + 18, 4);
    plat_mirror_finish(bits, 0, addr + 18 * 4, 4);
    // Second interleaving: the first check is clear and the store completes after the publisher queried.
    T_CHECK(!plat_mirror_test(bits, addr + 19 * 4, 4));
    std::vector<cg::MirrorPublish> publications, uploads;
    cg::vk_mem_gpu_written(v, *p, addr, page, publications);
    cg::vk_mem_gpu_written(v, *p, addr + page, sizeof guest - page, publications);
    T_EQ_U64(publications.size(), 2);
    T_CHECK(!plat_mirror_gpu_page(published.first));
    T_CHECK(!plat_mirror_gpu_page(published.last));
    published.checking = true;
    cg::vk_mem_mirror_collect(v, publications, uploads);
    published.checking = false;
    T_CHECK(published.queries > 1);
    T_EQ_U64(uploads.size(), 1);
    cg::vk_mem_mirror_publish(v, v->cur_cb, uploads);
    cg::vkCmdFillBuffer(v->cur_cb, p->buf, 0, 8, 1);
    cg::vkCmdFillBuffer(v->cur_cb, p->buf, page, sizeof guest - page, 1);
    T_EQ_U64(cg::vk_cmd_submit(v, 1, true), VK_SUCCESS);
    guest[19] = 13;
    plat_win_mark_value(addr + 19 * 4, 4, PLAT_MIRROR_FAST_MARK);
    // Suspend the writer between its mark and its recheck across another batch's dirty scan.
    cg::vk_cmd_begin(v);
    cg::vk_mem_upload(v, v->cur_cb);
    T_EQ_U64(cg::vk_cmd_submit(v, 2, true), VK_SUCCESS);
    T_EQ_U64(v->mirror_untracked, 0);
    plat_mirror_finish(bits, 0, addr + 19 * 4, 4);
    store(guest + 16, 7);
    store(guest + 17, 8);
    be->written(v, addr, 2 * page, true);   // the wider image invalidation must not upload its other pages
    cg::vk_cmd_begin(v);
    cg::vk_mem_upload(v, v->cur_cb);
    T_EQ_U64(cg::vk_cmd_submit(v, 3, true), VK_SUCCESS);
    T_EQ_U64(v->mirror_upload_ranges, 2);
    auto check = [&](uint32_t first, uint32_t neighbour, uint32_t second = 1, uint64_t offset = 0, uint32_t late = 13) {
        cg::Alloc out;
        VkBuffer buffer = cg::vk_buffer(v, page, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, &out);
        T_CHECK(buffer != VK_NULL_HANDLE);
        if (!buffer) return;
        VkCommandPool pool;
        VkCommandBuffer cb = cg::vk_once_begin(v, &pool);
        cg::vk_barrier_all(cb);
        VkBufferCopy copy{offset, 0, page};
        cg::vkCmdCopyBuffer(cb, p->buf, buffer, 1, &copy);
        T_EQ_U64(cg::vk_once_end(v, pool, cb), VK_SUCCESS);
        const auto *words = (const uint32_t *)out.map;
        T_EQ_U64(words[0], first);
        T_EQ_U64(words[1], second);
        T_EQ_U64(words[16], neighbour);
        T_EQ_U64(words[17], offset ? 1 : 8);
        T_EQ_U64(words[18], offset ? 1 : 6);
        T_EQ_U64(words[19], offset ? 1 : late);
        cg::vkDestroyBuffer(v->dev, buffer, nullptr);
        cg::vk_free(v, &out);
    };
    check(1, 7);   // the neighbour upload leaves the GPU-owned words intact
    check(1, 1, 1, page);
    cg::vk_cmd_begin(v);
    cg::vk_barrier_all(v->cur_cb);
    cg::vkCmdFillBuffer(v->cur_cb, p->buf, 0, 4, 9);
    cg::vk_mem_readback_fill(v, addr, 4, 9, 4);
    store(guest, 0);   // equal to the pre-GPU value
    T_EQ_U64(cg::vk_cmd_submit(v, 4, true), VK_SUCCESS);
    T_CHECK(be->fence_wait(v, 4, UINT64_MAX));
    T_EQ_U64(guest[0], 0);
    cg::vk_cmd_begin(v);
    cg::vk_mem_upload(v, v->cur_cb);
    T_EQ_U64(cg::vk_cmd_submit(v, 5, true), VK_SUCCESS);
    check(0, 7);
    // Explicitly flushing clean GPU-written pages must not stage stale guest bytes.
    be->written(v, addr, sizeof guest, false);
    const uint64_t staging_before = v->staging_head;
    cg::vk_cmd_begin(v);
    cg::vk_mem_upload(v, v->cur_cb);
    T_EQ_U64(v->staging_head, staging_before);
    T_EQ_U64(cg::vk_cmd_submit(v, 6, true), VK_SUCCESS);
    check(1, 1, 1, page);

    // An allocation failure after the dirty query must keep both adjacent pages and the exact provenance.
    store(guest + 16, 21);
    store(guest + page / 4 + 16, 23);
    v->fail_mirror_staging = 1;
    cg::vk_cmd_begin(v);
    cg::vk_mem_upload(v, v->cur_cb);
    T_EQ_U64(cg::vk_cmd_submit(v, 7, true), VK_SUCCESS);
    check(0, 7);
    check(1, 1, 1, page);
    cg::vk_cmd_begin(v);
    cg::vk_mem_upload(v, v->cur_cb);
    T_EQ_U64(cg::vk_cmd_submit(v, 8, true), VK_SUCCESS);
    check(0, 21);
    check(1, 23, 1, page);

    // The fence exposes stable bytes even inside the same word as an active native writer.
    auto *unwritten = (uint8_t *)(guest + 24) + 1;
    const int pending = plat_mirror_prewrite(unwritten, 5);
    T_CHECK(pending);
    cg::vk_cmd_begin(v);
    cg::vkCmdFillBuffer(v->cur_cb, p->buf, 24 * 4, 8, 17);
    cg::vk_mem_readback_fill(v, addr + 24 * 4, 8, 17, 9);
    cg::vk_mem_readback_fill(v, addr + 26 * 4, 4, 29, 9);
    T_EQ_U64(cg::vk_cmd_submit(v, 9, true), VK_SUCCESS);
    T_CHECK(be->fence_wait(v, 9, UINT64_MAX));
    T_EQ_U64(guest[24], 17);  // byte 0 is outside the reservation
    T_EQ_U64(guest[25], 0);
    T_EQ_U64(guest[26], 29);
    std::atomic<bool> fetching{false}, fetched{false};
    uint32_t fetched_word = 0;
    v->submitted = 9;
    std::thread fetch([&] {
        fetching.store(true, std::memory_order_release);
        const uint8_t *bytes = cg::vk_encode_bytes(v, addr + 25 * 4, 4);
        T_CHECK(bytes);
        if (bytes) memcpy(&fetched_word, bytes, 4);
        fetched.store(true, std::memory_order_release);
    });
    while (!fetching.load(std::memory_order_acquire)) plat_sleep_ms(1);
    plat_sleep_ms(20);
    T_CHECK(!fetched.load(std::memory_order_acquire));
    *unwritten = 19;
    plat_mirror_native_end(pending, unwritten, 1);
    fetch.join();
    T_EQ_U64(fetched_word, 17);
    T_EQ_U64(guest[24], 17 + (19u << 8));
    T_EQ_U64(guest[25], 17);

    // The old slot limit now grows sparse masks, with no GPU wait or modification to guest memory.
    // Suspend a first-publication fast store after the data write on the first journaled page.
    guest[19] = 31;
    for (uint64_t i = 0; i < overflow_pages; ++i) store(guest + i * page / 4 + 16, 11);
    PlatMirrorStats journal;
    plat_mirror_measure(&journal);
    T_EQ_U64(journal.overflows, 1);
    T_EQ_U64(guest[19], 31);
    check(0, 21);
    plat_win_mark_value(addr + 19 * 4, 4, PLAT_MIRROR_FAST_MARK);
    plat_mirror_finish(bits, 0, addr + 19 * 4, 4);
    const int attempt = plat_mirror_prewrite(guest + 1, sizeof guest[1]);
    T_CHECK(attempt);
    plat_mirror_native_end(attempt, guest + 1, 0);   // a reservation without a completed store records no bytes
    guest[1] = 12;
    // The exact neighbour and page-only update coexist even when the exact marker was written last.
    plat_mark_host_write(guest + 1, sizeof guest[1]);
    store(guest + 16, 11);
    cg::vk_cmd_begin(v);
    cg::vk_mem_upload(v, v->cur_cb);
    T_EQ_U64(cg::vk_cmd_submit(v, 10, true), VK_SUCCESS);
    T_EQ_U64(v->mirror_untracked, 1);
    check(0, 11, 12, 0, 31);
    const uint32_t texels[2] = {22, 33};
    CgImage image{};
    image.addr = addr, image.size = page, image.width = 2, image.height = image.depth = 1;
    image.format = 0x25, image.levels = image.layers = 1, image.linear = 1, image.stride = sizeof texels;
    const CgRegion region{0, 0, 0, 2, 1, 1};
    store(guest + 1, 12);
    T_CHECK(cg::image_writeback_texels((uint8_t *)guest, &image, nullptr, &region,
                                     (uint8_t *)texels, sizeof texels, sizeof texels));
    T_EQ_U64(guest[0], 22);
    T_EQ_U64(guest[1], 12);
    plat_mirror_enable(0);
    be->destroy(v);
}

void subgroup_spirv_test() {
    const std::vector<uint32_t> header{0x07230203, 0x00010300, 0, 16, 0};
    auto words = header;
    const auto emit = [&](uint32_t op, std::initializer_list<uint32_t> operands) {
        words.push_back((uint32_t(operands.size() + 1) << 16) | op);
        words.insert(words.end(), operands);
    };
    uint64_t local_size = 1;
    const auto uses_subgroup = [&] {
        return cg::vk_spirv_uses_subgroup(words.data(), words.size(), &local_size);
    };
    emit(17, {1});   // OpCapability Shader
    emit(16, {1, 17, 8, 4, 2});   // OpExecutionMode LocalSize
    T_CHECK(!uses_subgroup());
    T_EQ_U64(local_size, 64);
    emit(339, {5, 6, 7, 8});   // OpGroupNonUniformBallot
    T_CHECK(uses_subgroup());
    T_EQ_U64(local_size, 64);

    for (uint32_t builtin : {41u, 4416u}) {   // SubgroupLocalInvocationId and SubgroupEqMask
        words = header;
        emit(71, {1, 11, builtin});
        T_CHECK(uses_subgroup());
        T_EQ_U64(local_size, 0);
        words = header;
        emit(72, {1, 0, 11, builtin});   // OpMemberDecorate BuiltIn
        T_CHECK(uses_subgroup());
    }
    for (uint32_t cap : {61u, 68u, 4423u, 4431u, 5297u, 5357u, 6022u, 6026u}) {
        words = header;
        emit(17, {cap});
        T_CHECK(uses_subgroup());
        emit(16, {1, 17, 32, 1, 1});
        T_CHECK(uses_subgroup());
        T_EQ_U64(local_size, 32);
    }
    for (uint32_t mode : {0u, 16u, 331u}) {
        words = header;
        emit(17, {5357});   // OpCapability CooperativeMatrixNV
        if (mode == 16) emit(16, {1, 17, 4, 1, 1});        // LocalSize
        if (mode == 331) emit(331, {1, 38, 3, 3, 3});      // LocalSizeId
        emit(71, {5, 11, 25});   // BuiltIn WorkgroupSize overrides both execution modes
        emit(21, {2, 32, 0});
        emit(43, {2, 3, 2});
        emit(43, {2, 4, UINT32_MAX});
        emit(44, {6, 5, 4, 4, 4});   // OpConstantComposite
        T_CHECK(uses_subgroup());
        T_EQ_U64(local_size, UINT64_MAX);
    }
    // Unresolved BuiltIn WorkgroupSize (OpSpecConstantComposite) overrides literal LocalSize and yields 0.
    words = header;
    emit(17, {61});
    emit(16, {1, 17, 32, 1, 1});
    emit(71, {5, 11, 25});
    emit(21, {2, 32, 0});
    emit(43, {2, 3, 4});
    emit(51, {6, 5, 3, 3, 3});   // OpSpecConstantComposite
    T_CHECK(uses_subgroup());
    T_EQ_U64(local_size, 0);
    // LocalSizeId resolves when BuiltIn WorkgroupSize is absent.
    words = header;
    emit(17, {61});
    emit(331, {1, 38, 3, 3, 3});
    emit(21, {2, 32, 0});
    emit(43, {2, 3, 2});
    T_CHECK(uses_subgroup());
    T_EQ_U64(local_size, 8);
    // Multi-entry-point module: match execution mode to the requested stage's "main" entry point
    // (place the unrelated oversized mode after "main" to catch last-mode-wins regressions).
    words = header;
    emit(17, {61});
    emit(15, {5, 10, 0x6568746f, 0x72});      // GLCompute "othe" + "r\0" (id 10)
    emit(15, {5, 11, 0x6e69616d, 0});         // GLCompute "main\0" (id 11)
    emit(16, {11, 17, 32, 1, 1});             // valid mode on main
    emit(16, {10, 17, 4096, 1, 1});           // oversized mode on non-main entry point
    T_CHECK(cg::vk_spirv_uses_subgroup(words.data(), words.size(), &local_size, CG_STAGE_CS));
    T_EQ_U64(local_size, 32);
    // Wrong execution model for "main" does not match CG_STAGE_TASK.
    T_CHECK(cg::vk_spirv_uses_subgroup(words.data(), words.size(), &local_size, CG_STAGE_TASK));
    T_EQ_U64(local_size, 0);
    // Four-word OpEntryPoint ("foo\0" with no interface IDs) must not match "main".
    words = header;
    emit(17, {61});
    emit(15, {5, 10, 0x006f6f66});            // GLCompute "foo\0" (4 words, id 10)
    emit(16, {10, 17, 32, 1, 1});
    T_CHECK(cg::vk_spirv_uses_subgroup(words.data(), words.size(), &local_size, CG_STAGE_CS));
    T_EQ_U64(local_size, 0);
    for (uint32_t signedness : {0u, 1u}) {
        words = header;
        emit(21, {1, 32, signedness});   // OpTypeInt
        emit(43, {1, 3, 2});            // Workgroup scope with result ID 3
        emit(43, {1, 4, 3});            // Subgroup scope with result ID 4
        const auto constants_end = words.size();
        emit(224, {3, 3, 4});   // Workgroup control barrier, subgroup ID in the semantics operand
        emit(225, {3, 4});      // Workgroup memory barrier
        T_CHECK(!uses_subgroup());
        words.resize(constants_end);
        emit(224, {4, 3, 5});
        T_CHECK(uses_subgroup());
        words.resize(constants_end);
        emit(224, {3, 4, 5});
        T_CHECK(uses_subgroup());
        words.resize(constants_end);
        emit(225, {4, 5});
        T_CHECK(uses_subgroup());
    }
    words = header;
    emit(22, {1, 32});   // OpTypeFloat
    emit(43, {1, 4, 3});
    emit(225, {4, 5});
    T_CHECK(!uses_subgroup());
    words = header;
    words.push_back((4u << 16) | 224u);   // Truncated instruction
    T_CHECK(!uses_subgroup());
}

void check_pipeline_subgroup_size(const VkPipelineShaderStageCreateInfo &stage, bool pin) {
    const auto *rss = static_cast<const VkPipelineShaderStageRequiredSubgroupSizeCreateInfo *>(stage.pNext);
    T_EQ_U64(rss != nullptr, pin);
    if (rss) {
        T_EQ_U64(rss->sType, VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO);
        T_CHECK(!rss->pNext);
        T_EQ_U64(rss->requiredSubgroupSize, 32);
    }
}

PFN_vkCreateComputePipelines create_subgroup_compute;
PFN_vkCreatePipelineCache create_compute_cache;
bool expect_wave32, expect_compute_cache;
size_t compute_seed_size;

VKAPI_ATTR VkResult VKAPI_CALL check_compute_seed(VkDevice dev, const VkPipelineCacheCreateInfo *info,
                                                 const VkAllocationCallbacks *alloc, VkPipelineCache *out) {
    compute_seed_size = info->initialDataSize;
    return create_compute_cache(dev, info, alloc, out);
}
uint32_t subgroup_compute_calls;

VKAPI_ATTR VkResult VKAPI_CALL check_subgroup_compute(VkDevice dev, VkPipelineCache cache, uint32_t count,
                                                     const VkComputePipelineCreateInfo *info,
                                                     const VkAllocationCallbacks *alloc, VkPipeline *out) {
    if (expect_compute_cache) {
        T_CHECK(cache != VK_NULL_HANDLE);
        T_CHECK(info->pNext && static_cast<const VkBaseInStructure *>(info->pNext)->sType ==
                                  VK_STRUCTURE_TYPE_PIPELINE_CREATION_FEEDBACK_CREATE_INFO);
    }
    subgroup_compute_calls += count;
    if (subgroup_compute_calls > 1) return VK_ERROR_UNKNOWN;
    for (uint32_t i = 0; i < count; ++i) check_pipeline_subgroup_size(info[i].stage, expect_wave32);
    return create_subgroup_compute(dev, cache, count, info, alloc, out);
}

void subgroup_pipeline_test() {
    for (bool pin : {false, true})
        check_pipeline_subgroup_size(cg::vk_pipeline_stage_info(VK_SHADER_STAGE_COMPUTE_BIT, VK_NULL_HANDLE, pin), pin);

    VkShaderCreateInfoEXT unpinned = cg::vk_shader_object_info(false), pinned = cg::vk_shader_object_info(true);
    T_CHECK(!unpinned.pNext);
    const auto *rss = static_cast<const VkShaderRequiredSubgroupSizeCreateInfoEXT *>(pinned.pNext);
    T_CHECK(rss);
    if (rss) {
        T_EQ_U64(rss->sType, VK_STRUCTURE_TYPE_SHADER_REQUIRED_SUBGROUP_SIZE_CREATE_INFO_EXT);
        T_CHECK(!rss->pNext);
        T_EQ_U64(rss->requiredSubgroupSize, 32);
    }
    const uint32_t code_word = 0x07230203;
    pinned.stage = unpinned.stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    pinned.codeSize = unpinned.codeSize = sizeof code_word;
    pinned.pCode = unpinned.pCode = &code_word;

    CgCoreConfig cfg{};
    cfg.device = CG_DEVICE_VULKAN;
    char dir[256];
    snprintf(dir, sizeof dir, "%s/t_core_vk_compute_%d_%llx", getenv("TMPDIR") ? getenv("TMPDIR") : "/tmp",
             (int)getpid(), run_id());
    cfg.mem_mode = CG_MEM_MIRROR;
    cfg.cache_dir = dir;
    bool size_control_enabled = false;
    CgCoreHost host{&size_control_enabled, written, [](void *user, const char *line) {
        if (strstr(line, "core: subgroups ") && strstr(line, "size control on"))
            *static_cast<bool *>(user) = true;
    }};
    const char *why = "";
    cg::Backend *be = cg::vk_backend_new(&cfg, &host, &why);
    T_CHECK(be != nullptr);
    if (!be) return;
    auto *v = static_cast<cg::Vk *>(be->self);
    be->set_programs(v, nullptr);
    expect_compute_cache = !v->pipe_mode && !v->residency;
    if (expect_compute_cache) T_CHECK(!v->pipeline_store.empty() && !v->pcache && !v->pipes);
    T_CHECK(cg::vk_sobin_path(v, {&unpinned, 1}, {}, {}) != cg::vk_sobin_path(v, {&pinned, 1}, {}, {}));
    VkPhysicalDeviceVulkan13Features f13 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    VkPhysicalDeviceFeatures2 features = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f13};
    cg::vkGetPhysicalDeviceFeatures2(v->pd, &features);
    T_EQ_U64(size_control_enabled, !!f13.subgroupSizeControl);
    VkPhysicalDeviceVulkan13Properties p13 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES};
    VkPhysicalDeviceVulkan11Properties p11 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES, &p13};
    VkPhysicalDeviceProperties2 props = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &p11};
    cg::vkGetPhysicalDeviceProperties2(v->pd, &props);
    if ((p11.subgroupSupportedStages & VK_SHADER_STAGE_COMPUTE_BIT) && (p11.subgroupSupportedOperations & VK_SUBGROUP_FEATURE_BASIC_BIT)) {
        // A compute entry point running OpGroupNonUniformElect in a 32-invocation workgroup.
        constexpr uint32_t code[] = {
            0x07230203, 0x00010300, 0, 9, 0,
            (2u << 16) | 17, 1, (2u << 16) | 17, 61,
            (3u << 16) | 14, 0, 1,
            (5u << 16) | 15, 5, 1, 0x6e69616d, 0,
            (6u << 16) | 16, 1, 17, 32, 1, 1,
            (2u << 16) | 19, 2, (3u << 16) | 33, 3, 2,
            (2u << 16) | 20, 4, (4u << 16) | 21, 5, 32, 0,
            (4u << 16) | 43, 5, 6, 3,
            (5u << 16) | 54, 2, 1, 0, 3, (2u << 16) | 248, 7,
            (4u << 16) | 333, 4, 8, 6, (1u << 16) | 253, (1u << 16) | 56,
        };
        CgShaderReflection refl{};
        refl.stage = CG_SHADER_COMPUTE;
        cg::Program program{};
        auto &stage = program.st[CG_STAGE_CS];
        stage.present = true;
        stage.stage = CG_STAGE_CS;
        stage.spirv = code;
        stage.words = std::size(code);
        stage.refl = &refl;
        const bool pin = f13.subgroupSizeControl && p13.minSubgroupSize <= 32 && p13.maxSubgroupSize >= 32 &&
                         p13.minSubgroupSize != p13.maxSubgroupSize && p13.maxComputeWorkgroupSubgroups >= 32 &&
                         (p13.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT);
        T_EQ_U64(v->max_compute_workgroup_subgroups, p13.maxComputeWorkgroupSubgroups);
        T_EQ_U64(v->pinned_stages >> CG_STAGE_CS & 1, pin);
        create_subgroup_compute = cg::vkCreateComputePipelines;
        cg::vkCreateComputePipelines = check_subgroup_compute;
        expect_wave32 = pin;
        subgroup_compute_calls = 0;
        const bool built = cg::vk_program_build(v, &program);
        if (!built) fprintf(stderr, "t_core_vk: subgroup compute pipeline: %s\n", program.why);
        T_CHECK(built);
        if (built) {
            const auto *vp = static_cast<const cg::VkProg *>(program.be);
            T_CHECK(vp->cs_pipe != VK_NULL_HANDLE);
            T_EQ_U64(vp->stage_pin32 >> CG_STAGE_CS & 1, pin);
            cg::vk_program_release(v, &program);
        }
        T_EQ_U64(subgroup_compute_calls, 1);

        // Drivers that export more than the header must seed the next compute build from the store.
        if (built && expect_compute_cache) {
            const std::string zero(32, '0');
            const auto bytes = size_of(v->pipeline_store + "/" + zero + "-" + zero + "-c0.bin");
            subgroup_compute_calls = 0;
            compute_seed_size = 0;
            create_compute_cache = cg::vkCreatePipelineCache;
            cg::vkCreatePipelineCache = check_compute_seed;
            const bool restored = cg::vk_program_build(v, &program);
            cg::vkCreatePipelineCache = create_compute_cache;
            T_CHECK(restored);
            if (restored) cg::vk_program_release(v, &program);
            T_EQ_U64(subgroup_compute_calls, 1);
            if (bytes > 0) T_CHECK(compute_seed_size > 32);
        }

        // Force the pin for rejection checks even on devices that cannot run wave32.
        const uint32_t saved_pins = v->pinned_stages;
        v->pinned_stages |= 1u << CG_STAGE_CS;
        std::vector<uint32_t> bad(std::begin(code), std::end(code));
        auto mode = std::find(bad.begin() + 5, bad.end(), (6u << 16) | 16);
        mode[3] = mode[4] = UINT32_MAX;
        const auto rejects = [&](const char *why) {
            stage.spirv = bad.data();
            stage.words = bad.size();
            const bool built = cg::vk_program_build(v, &program);
            T_CHECK(!built);
            if (strcmp(program.why, why))
                fprintf(stderr, "t_core_vk: subgroup compute pipeline: expected '%s', got '%s'\n", why, program.why);
            T_CHECK(!strcmp(program.why, why));
            if (built) cg::vk_program_release(v, &program);
        };
        rejects("wave32 stage workgroup size exceeds device subgroup limit");
        bad[1] = 0x00010600;
        bad[3] = 11;
        const uint32_t local_size_id[] = {(6u << 16) | 331, 1, 38, 9, 10, 10};
        std::copy(std::begin(local_size_id), std::end(local_size_id), mode);
        const auto function = std::find(mode + 6, bad.end(), (5u << 16) | 54);
        bad.insert(function, {(4u << 16) | 50, 5, 9, 32, (4u << 16) | 43, 5, 10, 1});   // OpSpecConstant, OpConstant
        rejects("wave32 stage workgroup size could not be resolved");
        T_EQ_U64(subgroup_compute_calls, 1);
        v->pinned_stages = saved_pins;
        cg::vkCreateComputePipelines = create_subgroup_compute;
        printf("t_core_vk: subgroup compute pipeline (%u..%u, wave32 pin %s)\n",
               p13.minSubgroupSize, p13.maxSubgroupSize, pin ? "on" : "off");
    } else {
        printf("t_core_vk: subgroup compute pipeline skipped (%u..%u, size control %s)\n",
               p13.minSubgroupSize, p13.maxSubgroupSize, f13.subgroupSizeControl ? "on" : "off");
    }
    be->destroy(v);
}

void mirror_spirv_ranges_test() {
    CgShaderReflection reflection{};
    reflection.features = CG_SHADER_F_GLOBAL_MEMORY;
    std::vector<uint32_t> w{0x07230203, 0x00010600, 0, 80, 0};
    auto emit = [&](uint32_t opcode, std::initializer_list<uint32_t> operands) {
        w.push_back(((uint32_t)(operands.size() + 1) << 16) | opcode);
        w.insert(w.end(), operands.begin(), operands.end());
    };
    emit(15, {5, 20, 0});             // compute entry point
    emit(71, {3, 6, 4});              // four bytes per runtime-array element
    emit(72, {4, 0, 35, 0});          // block member zero at offset zero
    for (uint32_t id = 10; id < 13; ++id) {
        emit(71, {id, 33, id - 10});  // bindings 0, 1, 2 in set zero
        emit(71, {id, 34, 0});
    }
    emit(19, {1});                    // void
    emit(21, {2, 32, 0});             // uint
    emit(29, {3, 2});
    emit(30, {4, 3});
    emit(32, {5, 12, 4});             // storage block pointer
    emit(32, {6, 12, 2});             // storage element pointer
    emit(32, {7, 5349, 2});           // physical element pointer
    emit(43, {2, 8, 0});
    emit(43, {2, 9, 3072});
    emit(43, {2, 15, 7});
    emit(43, {2, 16, 16384});
    emit(50, {2, 13, 0});             // specialization constant is not a fixed bound
    emit(33, {14, 1});
    for (uint32_t id = 10; id < 13; ++id) emit(59, {5, id, 12});
    emit(54, {1, 20, 0, 14});
    emit(248, {21});
    emit(65, {6, 22, 10, 8, 9});
    emit(62, {22, 8});
    emit(199, {2, 24, 13, 15});      // unknown index masked to [0, 7]
    emit(128, {2, 25, 24, 16});      // a second, disjoint range
    emit(65, {6, 26, 10, 8, 25});
    emit(62, {26, 8});
    emit(65, {6, 23, 12, 8, 13});
    emit(62, {23, 8});
    const size_t call = w.size();
    emit(253, {});
    emit(56, {});
    emit(54, {1, 30, 0, 14});         // unreachable until called from the entry point
    emit(248, {31});
    emit(120, {7, 32, 8});
    emit(62, {32, 8});
    emit(253, {});
    emit(56, {});
    auto analyze = [&] {
        cg::StageBin stage{};
        stage.spirv = w.data(), stage.words = w.size(), stage.refl = &reflection;
        return cg::vk_mirror_stage_writes(stage);
    };
    const auto bounded = analyze();
    T_CHECK(bounded.complete);
    T_CHECK(!bounded.physical);
    T_EQ_U64(bounded.bindings.size(), 2);
    const auto known = bounded.bindings.find(0);
    if (known != bounded.bindings.end()) {
        T_CHECK(!known->second.whole);
        const auto &ranges = known->second.ranges;
        T_EQ_U64(ranges.size(), 2);
        if (ranges.size() == 2) {
            T_EQ_U64(ranges[0].addr, 12288);
            T_EQ_U64(ranges[0].size, 4);
            T_EQ_U64(ranges[1].addr, 65536);
            T_EQ_U64(ranges[1].size, 32);
        }
    } else T_CHECK(false);
    T_CHECK(!bounded.bindings.count(1));
    CgShaderResource sink{};
    sink.kind = CG_SHADER_RES_STORAGE;
    sink.count = 1;
    sink.binding = 1;
    sink.flags = CG_SHADER_RES_READ;
    T_CHECK(cg::vk_storage_readonly(sink, bounded));
    T_CHECK(!cg::vk_storage_readonly(sink, {}));     // incomplete analysis
    sink.flags |= CG_SHADER_RES_WRITTEN;
    T_CHECK(!cg::vk_storage_readonly(sink, bounded)); // reflection says it may write
    sink.flags = CG_SHADER_RES_READ;
    sink.count = 2;
    T_CHECK(!cg::vk_storage_readonly(sink, bounded));
    sink.count = 1;
    sink.binding = 0;
    T_CHECK(!cg::vk_storage_readonly(sink, bounded)); // actual store despite the reflection
    sink.binding = 2;
    T_CHECK(!cg::vk_storage_readonly(sink, bounded)); // unbounded actual store
    const auto dynamic = bounded.bindings.find(2);
    T_CHECK(dynamic != bounded.bindings.end() && dynamic->second.whole);

    w.insert(w.begin() + (ptrdiff_t)call, {(4u << 16) | 57u, 1, 33, 30});
    T_CHECK(!cg::vk_no_buffer_stores(bounded));   // writes through descriptors
    auto reachable = analyze();
    T_CHECK(reachable.physical);
    T_CHECK(!cg::vk_no_buffer_stores(reachable));
    auto readonly = bounded;
    readonly.bindings.clear();
    T_CHECK(cg::vk_no_buffer_stores(readonly));
    readonly.complete = false;
    T_CHECK(!cg::vk_no_buffer_stores(readonly));
}

void typeless_storage_texels_test() {
    memset(mem, 0, MEM_BYTES);
    dirty = 1;
    CgCoreConfig cfg{};
    cfg.device = CG_DEVICE_VULKAN, cfg.sync_pipelines = 1;
    const CgCoreHost host{nullptr, written, quiet};
    const char *why = nullptr;
    CgCore *c = cg_core_create(&cfg, &host, &why);
    T_CHECK(c);
    if (!c) return;
    T_CHECK(cg_core_pool_add(c, A(0), MEM_BYTES, CG_POOL_CPU_VISIBLE));
    constexpr uint32_t formats[] = {0xa, 0xb, 0xc};   // R32F, R32UI, R32I
    constexpr uint32_t values[] = {0x3fc00000, 0xfedcba98, 0xf1234567};
    constexpr uint64_t base = 3 << 20, stride = 256;
    for (uint32_t i = 0; i < std::size(formats); ++i) {
        memcpy(mem + base + 2 * i * stride, &values[i], sizeof values[i]);
        for (unsigned dst = 0; dst < 2; ++dst) {
            CgImage texel{};
            texel.addr = A(base + (2 * i + dst) * stride);
            texel.size = 16, texel.format = formats[i], texel.target = 10;
            texel.width = 4, texel.height = texel.depth = texel.layers = texel.levels = 1;
            const auto view = whole();
            cg_core_texture(c, 16 + 2 * i + dst, &texel, &view);
        }
    }
    // SULD.P.1D_BUFFER.R R0, [RZ], c[0][0x30]; SUST.P.1D_BUFFER.R [RZ], R0, c[0][0x34].
    Stage cs = make_compute({
        {0xb97ull | G7 | RZ << 24 | (0x30ull / 4) << 40 | 1ull << 61, 1ull << 8 | 7ull << 17},
        {0xb9bull | G7 | RZ << 24 | (0x34ull / 4) << 40 | 1ull << 61, 1ull << 8},
    }, 0);
    const uint32_t one = 1;
    memcpy(cs.ctl.data() + 0x58, &one, sizeof one);
    const CgStageCode code{CG_STAGE_CS, cs.ctl.data(), cs.code.data(), (uint32_t)cs.code.size(), (uint32_t)cs.ctl.size()};
    const uint32_t program = cg_core_program(c, &code, 1);
    T_CHECK(program);
    r.start();
    auto *p = r.put<CgRecProgram>(CG_REC_PROGRAM);
    p->program = program, p->stages = CG_PROGRAM_COMPUTE;
    for (uint32_t i = 0; i < std::size(formats); ++i) {
        auto *bank = r.put<CgRecConst>(CG_REC_CONST, 0x40);
        bank->stage = CG_STAGE_CS, bank->bank = 0, bank->size = 0x40;
        const uint32_t handles[] = {16 + 2 * i, 17 + 2 * i};
        memcpy((uint8_t *)(bank + 1) + 0x30, handles, sizeof handles);
        auto *d = r.put<CgRecDispatch>(CG_REC_DISPATCH);
        d->x = d->y = d->z = 1;
        auto *copy = r.put<CgRecCopyBuf>(CG_REC_COPY_BUF);
        copy->src = A(base + (2 * i + 1) * stride);
        copy->dst = A(base + 6 * stride + i * sizeof(uint32_t));
        copy->size = sizeof(uint32_t);
    }
    submit(c);
    for (uint32_t i = 0; i < std::size(formats); ++i) {
        uint32_t actual;
        memcpy(&actual, mem + base + 6 * stride + i * sizeof actual, sizeof actual);
        T_EQ_U64(actual, values[i]);
    }
    cg_core_destroy(c);
}

void import_texel_refresh_test() {
    constexpr uint32_t count = 32, target = 17;
    constexpr uint64_t bytes = 65536, base = 65536;
    CgCoreConfig cfg{};
    cfg.device = CG_DEVICE_VULKAN, cfg.mem_mode = CG_MEM_IMPORT, cfg.mem_no_placed = 1;
    const CgCoreHost host{nullptr, written, quiet};
    const char *why = nullptr;
    cg::Backend *be = cg::vk_backend_new(&cfg, &host, &why);
    if (!be) return;
    auto *v = static_cast<cg::Vk *>(be->self);
    be->pool_add(v, A(0), MEM_BYTES, CG_POOL_CPU_VISIBLE, nullptr);
    if (v->pools.empty() || v->pools[0].kind != cg::POOL_IMPORTED) {
        puts("t_core_vk: texel refresh skipped (no host import)");
        be->destroy(v);
        return;
    }
    v->strict_import = true;
    v->coarse_ledger = false;  // Check exact byte ranges.
    cg::ProgramsConfig pc{};
    pc.sync = 1, pc.build = be->program_build, pc.release = be->program_release, pc.be_self = v;
    auto *programs = cg::programs_new(pc);
    be->set_programs(v, programs);
    cg::Bindless bt;
    const auto view = whole();
    memset(mem, 0, MEM_BYTES);
    dirty = 0;
    for (uint32_t i = 0; i < count; ++i) {
        CgImage d = image();
        d.addr = A(base + i * bytes);
        bt.set_texture(i + 32, &d, &view);
    }
    CgImage texel{};
    texel.addr = A(base), texel.size = 16, texel.format = 0xb, texel.target = 10;
    texel.width = 4, texel.height = texel.depth = texel.layers = texel.levels = 1;
    bt.set_texture(target, &texel, &view);
    texel.addr = A(base + bytes);
    bt.set_texture(target + 1, &texel, &view);
    memcpy(mem, &target, sizeof target);
    // SUST.P.1D_BUFFER.R [RZ], R0, c[3][0].
    constexpr uint32_t value = 0xaabbccdd;
    Stage cs = make_compute({mov_int(0, value),
        {0xb9bull | G7 | RZ << 24 | 3ull << 54 | 1ull << 61, 1ull << 8}}, 0);
    const uint32_t one = 1;
    memcpy(cs.ctl.data() + 0x58, &one, sizeof one);
    const CgStageCode code{CG_STAGE_CS, cs.ctl.data(), cs.code.data(), (uint32_t)cs.code.size(), (uint32_t)cs.ctl.size()};
    const uint32_t prog = cg::programs_add(programs, &code, 1);
    T_CHECK(cg::programs_ready(programs, cg::programs_get(programs, prog), 1));

    uint64_t fence = 0;
    for (uint32_t frame = 1; frame <= 3; ++frame) {
        if (frame == 3) {
            CgImage rendered = image();
            rendered.addr = A(base + bytes);
            std::vector<uint8_t> pixels(rendered.size, 0x71);
            T_CHECK(cg::vk_img_restore(v, &rendered, 1, pixels.data(), pixels.size()));
            auto *im = cg::vk_img_get(v, &rendered, 0);
            T_CHECK(im);
            if (im) cg::vk_img_gpu_wrote(v, im, 0);
        }
        r.start();
        auto *p = r.put<CgRecProgram>(CG_REC_PROGRAM);
        p->program = prog, p->stages = CG_PROGRAM_COMPUTE;
        auto *ubo = r.put<CgRecBuf>(CG_REC_UBO);
        ubo->stage = CG_STAGE_CS, ubo->index = 0, ubo->r = {A(0), 16};
        if (frame == 3) {
            // A preceding GPU write makes the uniform handle unavailable to the CPU. The
            // fallback covers both writable views and none of the sampled-only views.
            auto *fill = r.put<CgRecFillBuf>(CG_REC_FILL_BUF);
            fill->dst = A(0), fill->size = 4, fill->value = target + 1;
        }
        for (unsigned i = 0; i < 8; ++i) {
            auto *d = r.put<CgRecDispatch>(CG_REC_DISPATCH);
            d->x = d->y = d->z = 1;
        }
        cg::Batch work{};
        T_EQ_U64(execute_records(be, bt, ++fence, programs, &work), 0);
        T_EQ_U64(work.dispatches_skipped, 0);
        T_EQ_U64(work.texture_uploads, 0);   // this shader writes a texel buffer; it samples none of the images
        T_EQ_U64(cg::vk_mem_import_writer(v, A(base + 10 * bytes), 4), v->import_cpu_done);
        if (frame < 3)
            T_CHECK(cg::vk_mem_import_writer(v, A(base), 4) > v->import_cpu_done);

        // Model a consumer whose sampled texture handle cannot be resolved on the CPU.
        cg::Batch check{};
        check.fence = ++fence;
        v->batch = &check;
        cg::vk_cmd_begin(v);
        cg::vk_pool_sync(v, v->cur_cb, bt);
        T_EQ_U64(cg::vk_cmd_submit(v, fence, true), VK_SUCCESS);
        v->batch = nullptr;
        T_EQ_U64(cg::vk_wait(v, fence, "texel_refresh"), VK_SUCCESS);
        printf("t_core_vk: strict IMPORT texel frame %u: %llu unchanged mips, %llu uploads (%llu bytes)\n",
               frame, (unsigned long long)check.texture_unchanged, (unsigned long long)check.texture_uploads,
               (unsigned long long)check.texture_upload_bytes);
        T_EQ_U64(check.texture_unchanged, frame == 1 ? 0 : 1);
        T_EQ_U64(check.texture_uploads, frame == 1 ? count : frame == 2 ? 0 : 1);
        uint32_t written_value;
        memcpy(&written_value, mem + base + (frame == 3 ? bytes : 0), sizeof written_value);
        T_EQ_U64(written_value, value);
        if (frame == 3) T_EQ_U64(mem[base + bytes + 4], 0x71);
    }
    cg::programs_stop(programs);
    cg::programs_free(programs);
    be->destroy(v);
}

void mirror_texel_dispatch_test() {
    constexpr uint64_t page = 4096;
    using Guest = uint8_t[8 * page];
    auto *storage = static_cast<Guest *>(mirror_guest_memory(sizeof(Guest)));
    if (!storage) return;
    auto &guest = *storage;
    const uint64_t addr = (uintptr_t)guest;
    CgCoreConfig cfg{};
    cfg.device = CG_DEVICE_VULKAN;
    cfg.sync_pipelines = 1;
    cfg.mem_mode = CG_MEM_MIRROR;
    plat_mark_host_enable(PLAT_WIN_DEFAULT_SPAN);
    const CgCoreHost host{nullptr,
        [](void *, uint64_t a, uint64_t n, uint64_t *pages, uint64_t max) {
            return plat_mark_collect(a, n, pages, max, 1);
        }, quiet, nullptr, [](void *, uint64_t, uint64_t) { return 1; }};
    const char *why = nullptr;
    CgCore *c = cg_core_create(&cfg, &host, &why);
    T_CHECK(c);
    if (!c) return;

    plat_mirror_enable(1);
    T_CHECK(cg_core_pool_add(c, addr, sizeof guest, CG_POOL_CPU_VISIBLE));
    const auto view = whole();
    auto register_view = [&](uint32_t i) {
        CgImage texel{};
        texel.addr = addr + i * page, texel.size = 16, texel.format = 0x0b, texel.target = 10;
        texel.width = 4, texel.height = texel.depth = texel.layers = texel.levels = 1;
        cg_core_texture(c, i + 21, &texel, &view);
    };
    for (uint32_t i = 0; i < 4; ++i) register_view(i);
    // SUATOM.CAS.1D_BUFFER R0, [RZ], R4, c[0][0x30].
    Stage cs = make_compute({{0x595ull | G7 | RZ << 24 | 4ull << 32 | (0x30ull / 4) << 40 | 1ull << 61, 7ull << 17}}, 0);
    const CgStageCode code{CG_STAGE_CS, cs.ctl.data(), cs.code.data(), (uint32_t)cs.code.size(), (uint32_t)cs.ctl.size()};
    const uint32_t program = cg_core_program(c, &code, 1);
    T_CHECK(program);
    // The register form uses an exact expression, c[0][0x30] + 1, as its actual handle.
    Stage computed = make_compute({ldc(0, 0, 0x30, 0),
        {0x810ull | G7 | 1ull << 16 | 1ull << 32, RZ | 7ull << 17 | 7ull << 20 | 0xfull << 23},
        {0x396ull | G7 | RZ << 24 | 4ull << 32 | 1ull << 61, 1ull | 7ull << 17}}, 0);
    const CgStageCode computed_code{CG_STAGE_CS, computed.ctl.data(), computed.code.data(),
                                    (uint32_t)computed.code.size(), (uint32_t)computed.ctl.size()};
    const uint32_t computed_program = cg_core_program(c, &computed_code, 1);
    T_CHECK(computed_program);
    const uint32_t counts[3] = {24, 1, 1};
    memcpy(guest + 4 * page, counts, sizeof counts);

    auto dispatch = [&](uint32_t shader, uint32_t handle, bool indirect, uint32_t second = 0) {
        r.start();
        auto *p = r.put<CgRecProgram>(CG_REC_PROGRAM);
        p->program = shader, p->stages = CG_PROGRAM_COMPUTE;
        auto *bank = r.put<CgRecConst>(CG_REC_CONST, 0x40);
        bank->stage = CG_STAGE_CS, bank->bank = 0, bank->size = 0x40;
        const uint32_t handles[] = {handle, second};
        memcpy((uint8_t *)(bank + 1) + 0x30, handles, sizeof handles);
        auto *work = r.put<CgRecDispatch>(CG_REC_DISPATCH);
        if (indirect) work->ind = addr + 4 * page, work->ind_c0 = 0x30;
        else work->x = work->y = work->z = 1;
        submit(c);
    };
    dispatch(program, 21, false);
    T_CHECK(plat_mirror_gpu_page(addr));
    T_CHECK(!plat_mirror_gpu_page(addr + page));
    T_CHECK(!plat_mirror_gpu_page(addr + 2 * page));

    dispatch(program, 22, false);
    T_CHECK(plat_mirror_gpu_page(addr + page));
    T_CHECK(!plat_mirror_gpu_page(addr + 2 * page));

    dispatch(computed_program, 22, false);
    T_CHECK(plat_mirror_gpu_page(addr + 2 * page));
    T_CHECK(!plat_mirror_gpu_page(addr + 3 * page));

    // An indirect dispatch overwrites the inline handle on the GPU. The CPU's inline word is stale.
    dispatch(program, 21, true);
    T_CHECK(plat_mirror_gpu_page(addr + 3 * page));
    const Insn tid_x{0x919ull | G7, 33ull << 8};
    const Insn atomic{0x396ull | G7 | RZ << 24 | 4ull << 32 | 1ull << 61, 1ull | 7ull << 17};
    auto two_lanes = [&](Stage &stage) {
        const uint32_t lanes = 2;
        memcpy(stage.ctl.data() + 0x58, &lanes, sizeof lanes);
        const CgStageCode code{CG_STAGE_CS, stage.ctl.data(), stage.code.data(),
                               (uint32_t)stage.code.size(), (uint32_t)stage.ctl.size()};
        return cg_core_program(c, &code, 1);
    };

    // Each branch loads a different handle. The atomic uses their Phi at the merge.
    Stage phi = make_compute({tid_x,
        {0x20cull | G7 | RZ << 32, 5ull << 12 | 7ull << 20 | 7ull << 23},   // ISETP.NE P0, R0, RZ
        {0x947ull | 8ull << 34, 7ull << 23},   // @P0 BRA to the second load
        ldc(1, 0, 0x30, 0),
        {0x947ull | G7 | 4ull << 34, 7ull << 23},   // BRA to the merge
        ldc(1, 0, 0x34, 0), atomic}, 0);
    const uint32_t phi_program = two_lanes(phi);
    T_CHECK(phi_program);
    register_view(5);
    register_view(6);
    dispatch(phi_program, 21, false, 26);
    T_CHECK(plat_mirror_gpu_page(addr + 5 * page));
    T_CHECK(plat_mirror_gpu_page(addr + 6 * page));   // the unrelated view establishes registry-wide fallback

    // Two lanes index different elements of c[0][0x30 + 4 * tid.x].
    constexpr Insn double_index{0x210ull | G7, RZ | 7ull << 17 | 7ull << 20};
    Stage indexed = make_compute({tid_x, double_index, double_index,
        {0xb82ull | G7 | 1ull << 16 | 0x30ull << 38, 4ull << 9}, atomic}, 0);
    const uint32_t indexed_program = two_lanes(indexed);
    T_CHECK(indexed_program);
    register_view(7);
    T_CHECK(!plat_mirror_gpu_page(addr + 7 * page));
    dispatch(indexed_program, 21, false, 28);
    T_CHECK(plat_mirror_gpu_page(addr + 7 * page));

    cg_core_destroy(c);
    plat_mirror_enable(0);
    plat_mark_discard(addr, sizeof guest);
}

void mirror_texel_uniform_test() {
    constexpr uint64_t page = 4096;
    using Guest = uint8_t[9 * page];
    auto *storage = static_cast<Guest *>(mirror_guest_memory(sizeof(Guest)));
    if (!storage) return;
    auto &guest = *storage;
    const uint64_t addr = (uintptr_t)guest;
    CgCoreConfig cfg{};
    cfg.device = CG_DEVICE_VULKAN;
    cfg.sync_pipelines = 1;
    cfg.mem_mode = CG_MEM_MIRROR;
    plat_mark_host_enable(PLAT_WIN_DEFAULT_SPAN);
    const CgCoreHost host{nullptr,
        [](void *, uint64_t a, uint64_t n, uint64_t *pages, uint64_t max) {
            return plat_mark_collect(a, n, pages, max, 1);
        }, quiet, nullptr, [](void *, uint64_t, uint64_t) { return 1; }};
    const char *why = nullptr;
    CgCore *c = cg_core_create(&cfg, &host, &why);
    T_CHECK(c);
    if (!c) return;

    plat_mirror_enable(1);
    T_CHECK(cg_core_pool_add(c, addr, sizeof guest, CG_POOL_CPU_VISIBLE));
    // SUATOM.CAS.1D_BUFFER R0, [RZ], R4, c[3][0].
    Stage cs = make_compute({{0x595ull | G7 | RZ << 24 | 4ull << 32 | 3ull << 54 | 1ull << 61, 7ull << 17}}, 0);
    const CgStageCode code{CG_STAGE_CS, cs.ctl.data(), cs.code.data(), (uint32_t)cs.code.size(), (uint32_t)cs.ctl.size()};
    const uint32_t program = cg_core_program(c, &code, 1);
    T_CHECK(program);
    const auto view = whole();
    auto register_view = [&](uint32_t id, uint64_t dst) {
        CgImage texel{};
        texel.addr = dst, texel.size = 16, texel.format = 0x0b, texel.target = 10;
        texel.width = 4, texel.height = texel.depth = texel.layers = texel.levels = 1;
        cg_core_texture(c, id, &texel, &view);
    };

    auto dispatch = [&] {
        auto *work = r.put<CgRecDispatch>(CG_REC_DISPATCH);
        work->x = work->y = work->z = 1;
        submit(c);
    };
    auto bind = [&](uint64_t base) {
        auto *ubo = r.put<CgRecBuf>(CG_REC_UBO);
        ubo->stage = CG_STAGE_CS, ubo->index = 0, ubo->r = {base, 16};
    };
    auto set_word = [&](uint64_t base, uint32_t value, bool dirty_word) {
        memcpy((void *)(uintptr_t)base, &value, sizeof value);
        if (dirty_word) plat_win_mark_value(base, sizeof value, 1);
    };

    // Compile the stage and materialize the pool before the buffer-backed UBO is first used.
    register_view(21, addr + 3 * page);
    register_view(22, addr + 4 * page);
    set_word(addr + page, 23, false);   // included in the initial pool upload, before the cache watches it
    r.start();
    auto *p = r.put<CgRecProgram>(CG_REC_PROGRAM);
    p->program = program, p->stages = CG_PROGRAM_COMPUTE;
    auto *bank = r.put<CgRecConst>(CG_REC_CONST, 16);
    bank->stage = CG_STAGE_CS, bank->bank = 3, bank->size = 16;
    dispatch();

    set_word(addr, 21, true);
    r.start();
    bank = r.put<CgRecConst>(CG_REC_CONST);
    bank->stage = CG_STAGE_CS, bank->bank = 3, bank->size = 0;
    bind(addr);
    dispatch();
    T_CHECK(plat_mirror_gpu_page(addr + 3 * page));
    T_CHECK(!plat_mirror_gpu_page(addr + 4 * page));

    // Guest RAM can be newer than the actual upload. Only the tracked upload changes the chosen view.
    set_word(addr, 22, false);
    r.start();
    dispatch();
    T_CHECK(!plat_mirror_gpu_page(addr + 4 * page));
    plat_win_mark_value(addr, 4, 1);
    r.start();
    dispatch();
    T_CHECK(plat_mirror_gpu_page(addr + 4 * page));

    // The cold word was uploaded before it was watched. Let a batch copy it back asynchronously.
    set_word(addr + page, 24, false);
    r.start();
    bind(addr + page);
    dispatch();
    register_view(23, addr + 5 * page);
    register_view(24, addr + 6 * page);
    r.start();
    dispatch();
    T_CHECK(plat_mirror_gpu_page(addr + 5 * page));
    T_CHECK(!plat_mirror_gpu_page(addr + 6 * page));

    // A GPU overwrite invalidates the UBO proof. An unrelated new view is published conservatively.
    register_view(25, addr + 7 * page);
    set_word(addr + 2 * page, 24, true);
    r.start();
    auto *copy = r.put<CgRecCopyBuf>(CG_REC_COPY_BUF);
    copy->src = addr + 2 * page, copy->dst = addr + page, copy->size = 4;
    dispatch();
    T_CHECK(plat_mirror_gpu_page(addr + 6 * page));
    T_CHECK(plat_mirror_gpu_page(addr + 7 * page));

    // A view that can overwrite the handle for a different invocation is also unresolved.
    register_view(26, addr);
    register_view(27, addr + 8 * page);
    set_word(addr, 26, true);
    r.start();
    bind(addr);
    dispatch();
    T_CHECK(plat_mirror_gpu_page(addr));
    T_CHECK(plat_mirror_gpu_page(addr + 8 * page));

    cg_core_destroy(c);
    plat_mirror_enable(0);
    plat_mark_discard(addr, sizeof guest);
}

void mirror_thread_log_test() {
    constexpr uint64_t page = 4096;
    using Guest = uint8_t[2 * page];
    auto *storage = static_cast<Guest *>(mirror_guest_memory(sizeof(Guest)));
    if (!storage) return;
    auto &guest = *storage;
    const uint64_t addr = (uintptr_t)guest;
    plat_mark_host_enable(PLAT_WIN_DEFAULT_SPAN);
    plat_mirror_enable(1);
    T_EQ_U64(plat_mirror_gpu_write(addr, page), 1);
    T_EQ_U64(plat_mirror_gpu_write(addr, page), 0);
    // An unrelated set bit can send a lifted store here without granting a reservation.
    T_EQ_U64(plat_mirror_begin(addr + page, 1), 0);
    std::atomic<unsigned> inside{0}, shared{0};
    std::atomic<bool> release{false};
    auto writer = [&](unsigned offset) {
        const int token = plat_mirror_begin(addr + offset, 1);
        if (token == 2) ++shared;
        ++inside;
        while (!release.load(std::memory_order_acquire)) std::this_thread::yield();
        guest[offset] = 1;
        plat_win_mark_value(addr + offset, 1, PLAT_MIRROR_FAST_MARK);
        plat_mirror_end(token, addr + offset, 1);
        const int next = plat_mirror_begin(addr + offset + 1, 1);
        guest[offset + 1] = 2;
        plat_win_mark_value(addr + offset + 1, 1, PLAT_MIRROR_FAST_MARK);
        plat_mirror_end(next, addr + offset + 1, 1);
    };
    std::thread first(writer, 0), second(writer, 8);
    const uint64_t deadline = plat_now_ns() + 1000000000ull;
    while (inside.load() != 2 && plat_now_ns() < deadline) std::this_thread::yield();
    T_EQ_U64(inside.load(), 2);
    release = true;
    first.join();
    second.join();
    T_EQ_U64(shared.load(), 2);
    plat_mirror_lock();
    T_EQ_U64(plat_mirror_keep(addr), 3);
    T_EQ_U64(plat_mirror_keep(addr + 8), 3);
    plat_mirror_unlock();
    PlatMirrorStats stats;
    plat_mirror_measure(&stats);
    T_EQ_U64(stats.thread_ranges, 2);
    T_EQ_U64(stats.thread_folded, 2);
    for (uint64_t i = 0; i < 130; ++i) {
        const uint64_t off = 256 + i * 8;
        const int token = plat_mirror_begin(addr + off, 1);
        guest[off] = 3;
        plat_win_mark_value(addr + off, 1, PLAT_MIRROR_FAST_MARK);
        plat_mirror_end(token, addr + off, 1);
    }
    plat_mirror_measure(&stats);
    T_EQ_U64(stats.thread_fallbacks, 1);
    plat_mirror_lock();
    for (uint64_t i = 0; i < 130; ++i) T_EQ_U64(plat_mirror_keep(addr + 256 + i * 8), 1);
    plat_mirror_unlock();
    // Runtime thread teardown must merge the exiting thread's entries and return its slot.
    struct Store { uint8_t *dst; int token; } store;
    for (unsigned i = 0; i < 300; ++i) {
        store = {guest + 2048 + i, 0};
        PlatThread *thread = plat_thread_new([](void *arg) {
            auto &store = *(Store *)arg;
            const uint64_t dst = (uintptr_t)store.dst;
            store.token = plat_mirror_begin(dst, 1);
            *store.dst = 4;
            plat_win_mark_value(dst, 1, PLAT_MIRROR_FAST_MARK);
            plat_mirror_end(store.token, dst, 1);
        }, &store, "mirror log test");
        T_CHECK(thread);
        if (!thread) break;
        plat_thread_join(thread);
        T_EQ_U64(store.token, 2);
    }
    plat_mirror_measure(&stats);
    T_EQ_U64(stats.thread_fallbacks, 1);
    plat_mirror_lock();
    for (uint64_t off = 2048; off < 2348; ++off)
        T_CHECK(plat_mirror_keep((addr + off) & ~7ull) & (1ull << (off & 7)));
    plat_mirror_unlock();
    plat_mirror_forget(addr, page);
    plat_mark_discard(addr, page);
    plat_mirror_enable(0);
}

void mirror_mapped_epochs_test() {
    constexpr uint64_t page = 4096;
    using Guest = uint8_t[5 * page];
    auto *storage = static_cast<Guest *>(mirror_guest_memory(sizeof(Guest)));
    if (!storage) return;
    auto &guest = *storage;
    const uint64_t addr = (uintptr_t)guest;
    CgCoreConfig cfg{};
    cfg.device = CG_DEVICE_VULKAN;
    cfg.mem_mode = CG_MEM_MIRROR;
    cfg.guest_pages = 1;
    plat_mark_host_enable(PLAT_WIN_DEFAULT_SPAN);
    const CgCoreHost host{nullptr,
        [](void *, uint64_t a, uint64_t n, uint64_t *pages, uint64_t max) {
            return plat_mark_collect(a, n, pages, max, 1);
        }, quiet, nullptr, [](void *, uint64_t, uint64_t) { return 1; }};
    const char *why = nullptr;
    cg::Backend *be = cg::vk_backend_new(&cfg, &host, &why);
    T_CHECK(be);
    if (!be) return;
    auto *v = (cg::Vk *)be->self;
    plat_mirror_enable(1);
    cg::vk_mem_pool_add(v, addr, page, CG_POOL_CPU_VISIBLE, nullptr);
    v->fail_pool_upload = 1;
    cg::vk_mem_pool_add(v, addr + page, page, CG_POOL_CPU_VISIBLE, nullptr);
    cg::vk_mem_pool_add(v, addr + 2 * page, 3 * page, CG_POOL_CPU_VISIBLE, nullptr);

    std::vector<cg::MirrorPublish> ranges, uploads;
    auto publish = [&](const cg::VkProg &vp) {
        cg::vk_mem_mirror_queue_mapped(v, nullptr, &vp, ranges);
        cg::vk_mem_mirror_collect(v, ranges, uploads);
        cg::vk_mem_mirror_publish(v, v->cur_cb, uploads);
        T_CHECK(!cg::vk_mem_mirror_mapped_pending(v, &vp));
    };
    cg::vk_cmd_begin(v);
    v->pool_guest_limit = 3;
    v->pool_texel_addr = {addr + 2 * page, addr + 3 * page};
    const auto *texel_pool = cg::vk_mem_buf(v, addr + 2 * page, 3 * page);
    T_CHECK(texel_pool);
    v->pool_texel_write_buffer = {texel_pool->buf, texel_pool->buf};
    v->pool_texel_write_size = {4, 4};
    v->pool_writable_texels = {3};
    auto texel = [&](int id, cg::MirrorWriteKind kind) {
        cg::vk_mem_mirror_queue_texel(v, id, {kind}, ranges);
        cg::vk_mem_mirror_collect(v, ranges, uploads);
        cg::vk_mem_mirror_publish(v, v->cur_cb, uploads);
    };
    texel(0, cg::MW_TEXEL);
    T_CHECK(plat_mirror_gpu_page(addr + 2 * page));
    T_CHECK(!plat_mirror_gpu_page(addr + 3 * page));
    T_EQ_U64(v->mirror_published[cg::MW_TEXEL].pages, 1);
    texel(-1, cg::MW_TEXEL_DYNAMIC);
    T_EQ_U64(v->mirror_published[cg::MW_TEXEL_DYNAMIC].pages, 1);
    T_CHECK(plat_mirror_gpu_page(addr + 3 * page));
    texel(-1, cg::MW_TEXEL_DYNAMIC);
    T_EQ_U64(v->mirror_published[cg::MW_TEXEL_DYNAMIC].pages, 1);
    T_EQ_U64(v->mirror_texel_dynamic_uses, 2);

    // Publishing pages alone does not cover the recorder's byte-level copy tracking.
    cg::vk_mem_mirror_queue_texel(v, -1, {cg::MW_TEXEL_DYNAMIC}, ranges, true);
    T_CHECK(cg::vk_mem_copy_cpu_stale(*texel_pool, addr + 3 * page, 4));
    T_CHECK(!cg::vk_mem_copy_cpu_stale(*texel_pool, addr + 3 * page + 4, 4));
    uint32_t pushed[CG_STAGES] = {1};
    v->desktop_pushed_gen = pushed;
    v->import_inputs_watch = {addr + 3 * page, 4};
    cg::vk_mem_mirror_queue_texel(v, 0, {cg::MW_TEXEL}, ranges, true);
    T_EQ_U64(pushed[0], 1);
    cg::vk_mem_mirror_queue_texel(v, 1, {cg::MW_TEXEL}, ranges, true);
    if constexpr (!cg::ps5_submit_optimizations) T_EQ_U64(pushed[0], 0);
    v->desktop_pushed_gen = nullptr;
    v->import_inputs_watch = {};

    v->pool_texel_addr[1] = addr + 4 * page;
    ++v->mirror_texel_epoch;
    texel(-1, cg::MW_TEXEL_DYNAMIC);
    T_EQ_U64(v->mirror_published[cg::MW_TEXEL_DYNAMIC].pages, 2);
    T_CHECK(plat_mirror_gpu_page(addr + 4 * page));

    if (v->gpages) {
        cg::VkProg physical{};
        physical.mirror_global_writes = true;
        publish(physical);
        T_CHECK(plat_mirror_gpu_page(addr));
        T_CHECK(!plat_mirror_gpu_page(addr + page));
        // A previously unbacked pool becomes available between two issues of the same program.
        ++v->mem_free_gen;
        T_CHECK(cg::vk_mem_buf(v, addr + page, page));
        T_CHECK(cg::vk_mem_mirror_mapped_pending(v, &physical));
        publish(physical);
        T_CHECK(plat_mirror_gpu_page(addr + page));
    } else {
        printf("t_core_vk: physical MIRROR epoch check skipped (no guest page table)\n");
    }
    T_EQ_U64(cg::vk_cmd_submit(v, 1, true), VK_SUCCESS);
    be->destroy(v);
    plat_mirror_enable(0);
    plat_mark_discard(addr, sizeof guest);
}

void mirror_native_progress_test() {
    constexpr uint64_t page = 4096;
    using Guest = uint8_t[4 * page];
    auto *storage = static_cast<Guest *>(mirror_guest_memory(sizeof(Guest)));
    if (!storage) return;
    auto &guest = *storage;
    const uint64_t addr = (uintptr_t)guest;
    CgCoreConfig cfg{};
    cfg.device = CG_DEVICE_VULKAN;
    cfg.mem_mode = CG_MEM_MIRROR;
    plat_mark_host_enable(PLAT_WIN_DEFAULT_SPAN);
    const CgCoreHost host{nullptr,
        [](void *, uint64_t a, uint64_t n, uint64_t *pages, uint64_t max) {
            return plat_mark_collect(a, n, pages, max, 1);
        }, quiet, nullptr, [](void *, uint64_t, uint64_t) { return 1; }};
    const char *why = nullptr;
    cg::Backend *be = cg::vk_backend_new(&cfg, &host, &why);
    T_CHECK(be);
    if (!be) return;
    auto *v = (cg::Vk *)be->self;
    plat_mirror_enable(1);
    cg::vk_mem_pool_add(v, addr, sizeof guest, CG_POOL_CPU_VISIBLE, nullptr);
    const cg::PoolBuf *p = cg::vk_mem_buf(v, addr, sizeof guest);
    T_CHECK(p);
    if (!p) { plat_mirror_enable(0); be->destroy(v); return; }

    std::vector<cg::MirrorPublish> publication, uploads;
    cg::vk_cmd_begin(v);
    cg::vk_mem_upload(v, v->cur_cb);
    cg::vk_mem_gpu_written(v, *p, addr, page, publication, {cg::MW_FILL});
    cg::vk_mem_gpu_written(v, *p, addr + 3 * page + 16, 4, publication, {cg::MW_STORAGE_END});
    cg::vk_mem_mirror_collect(v, publication, uploads);
    T_EQ_U64(v->mirror_published[cg::MW_FILL].pages, 1);
    T_EQ_U64(v->mirror_published[cg::MW_STORAGE_END].bytes, page);
    cg::vk_mem_mirror_publish(v, v->cur_cb, uploads);
    T_EQ_U64(cg::vk_cmd_submit(v, 1, true), VK_SUCCESS);

    auto store = [&](uint64_t offset, uint8_t value, bool owned) {
        int token = plat_mirror_native_begin(guest + offset, 1);
        T_EQ_U64(token, owned);
        guest[offset] = value;
        plat_mirror_native_end(token, guest + offset, 1);
    };
    PlatMirrorStats before, after;
    plat_mirror_measure(&before);
    store(page + 1, 41, false);
    PlatMirrorSpan spans[] = {{guest + 2 * page + 3000, 1}, {guest + 2 * page + 3002, 1}};
    int unowned = plat_mirror_native_begin_many(spans, 2);
    T_EQ_U64(unowned, 0);
    guest[2 * page + 3000] = 43;
    guest[2 * page + 3002] = 45;
    plat_mirror_native_end_many(unowned, spans, 2);
    uint8_t packed[512] = {};
    packed[0] = 47;
    CgImage image{};
    image.size = page, image.width = 16, image.height = 8, image.depth = 1;
    image.format = 0x25, image.levels = image.layers = image.target = 1;
    const CgRegion region{0, 0, 0, 16, 8, 1};
    T_CHECK(cg_image_write_texels(guest + 2 * page, &image, nullptr, &region, packed, 64, sizeof packed));
    plat_mirror_measure(&after);
    T_EQ_U64(after.native_locks, before.native_locks);
    T_CHECK(cg_image_write_texels(guest + 3 * page, &image, nullptr, &region, packed, 64, sizeof packed));
    plat_mirror_measure(&after);
    T_EQ_U64(after.native_locks, before.native_locks + 2);

    // Writeback uses the same lock-free path on an unowned tile and one gate on an owned tile.
    before = after;
    T_CHECK(cg::image_writeback_texels(guest + 2 * page, &image, nullptr, &region, packed, 64, sizeof packed));
    plat_mirror_measure(&after);
    T_EQ_U64(after.native_locks, before.native_locks);
    store(0, 59, true);
    packed[1] = 61;
    plat_mirror_measure(&before);
    T_CHECK(cg::image_writeback_texels(guest, &image, nullptr, &region, packed, 64, sizeof packed));
    plat_mirror_measure(&after);
    T_EQ_U64(after.native_locks, before.native_locks + 1);
    T_EQ_U64(guest[0], 59);
    T_EQ_U64(guest[1], 61);
    const int tile_writer = plat_mirror_prewrite(guest + 16, 1);
    T_CHECK(tile_writer);
    packed[1] = 62;
    T_CHECK(!cg::image_writeback_texels(guest, &image, nullptr, &region, packed, 64, sizeof packed));
    T_EQ_U64(guest[1], 61);
    plat_mirror_native_end(tile_writer, guest + 16, 0);

    // The writer covers byte zero of a newly published page but not its already-dirty neighbour.
    store(3000, 13, true);
    store(3 * page + 3000, 53, true);
    const int across = plat_mirror_prewrite(guest + page - 1, 2);
    T_CHECK(across);
    cg::vk_cmd_begin(v);
    cg::vk_mem_gpu_written(v, *p, addr + page, page, publication);
    cg::vk_mem_mirror_collect(v, publication, uploads);
    T_EQ_U64(uploads.size(), 1);
    cg::vk_mem_mirror_publish(v, v->cur_cb, uploads);
    cg::vk_mem_upload(v, v->cur_cb);
    T_EQ_U64(cg::vk_cmd_submit(v, 2, true), VK_SUCCESS);

    cg::Alloc out;
    VkBuffer buffer = cg::vk_buffer(v, sizeof guest, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                   VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, &out);
    T_CHECK(buffer);
    auto download = [&] {
        VkCommandPool pool;
        VkCommandBuffer cb = cg::vk_once_begin(v, &pool);
        cg::vk_barrier_all(cb);
        VkBufferCopy copy{0, 0, sizeof guest};
        cg::vkCmdCopyBuffer(cb, p->buf, buffer, 1, &copy);
        T_EQ_U64(cg::vk_once_end(v, pool, cb), VK_SUCCESS);
        return (const uint8_t *)out.map;
    };
    if (buffer) {
        const auto *device = download();
        T_EQ_U64(device[3000], 0);
        T_EQ_U64(device[page + 1], 41);   // visible in the publication batch, before the native write completes
        T_EQ_U64(device[2 * page], 47);
        T_EQ_U64(device[2 * page + 3000], 43);
        T_EQ_U64(device[3 * page + 3000], 53);
    }
    guest[page - 1] = 23;
    plat_mirror_native_end(across, guest + page - 1, 1);
    cg::vk_cmd_begin(v);
    cg::vk_mem_upload(v, v->cur_cb);
    T_EQ_U64(cg::vk_cmd_submit(v, 3, true), VK_SUCCESS);
    if (buffer) {
        const auto *device = download();
        T_EQ_U64(device[3000], 13);
        T_EQ_U64(device[page - 1], 23);
        T_EQ_U64(device[page + 1], 41);
        cg::vkDestroyBuffer(v->dev, buffer, nullptr);
        cg::vk_free(v, &out);
    }

    // Both suffixes contain aligned 64-bit merges, at offsets relative to the original readback.
    v->fast_readback = true;
    constexpr uint64_t filled = 256, copied = 512, independent = 768;
    PlatMirrorSpan held[] = {{guest + filled, 5}, {guest + copied + 6, 5}};
    const int split_writer = plat_mirror_native_begin_many(held, 2);
    T_CHECK(split_writer);
    alignas(4) uint8_t input[32];
    const uint8_t pattern[] = {0x11, 0x22, 0x33, 0x44};
    for (unsigned i = 0; i < sizeof input; ++i) input[i] = (uint8_t)(100 + i);
    cg::vk_cmd_begin(v);
    cg::vkCmdFillBuffer(v->cur_cb, p->buf, filled, sizeof input, 0x44332211);
    cg::vkCmdUpdateBuffer(v->cur_cb, p->buf, copied, sizeof input, input);
    cg::vk_barrier_all(v->cur_cb);
    cg::vk_mem_readback_fill(v, addr + filled, sizeof input, 0x44332211, 4);
    cg::vk_mem_readback_copy(v, p->buf, copied, addr + copied, sizeof input, 4);
    cg::vk_mem_readback_fill(v, addr + independent, 8, 0x5a5a5a5a, 4);
    T_EQ_U64(cg::vk_cmd_submit(v, 4, true), VK_SUCCESS);
    T_CHECK(be->fence_wait(v, 4, UINT64_MAX));
    for (unsigned i = 0; i < sizeof input; ++i) {
        T_EQ_U64(guest[filled + i], i < 5 ? 0 : pattern[i % 4]);
        T_EQ_U64(guest[copied + i], i >= 6 && i < 11 ? 0 : input[i]);
    }
    T_EQ_U64(guest[independent], 0x5a);
    plat_mirror_native_end_many(split_writer, nullptr, 0);
    cg::vk_mem_readback_drain(v, UINT64_MAX);
    for (unsigned i = 0; i < sizeof input; ++i) {
        T_EQ_U64(guest[filled + i], pattern[i % 4]);
        T_EQ_U64(guest[copied + i], input[i]);
    }

    const int reservation = plat_mirror_prewrite(guest + 101, 2);
    T_CHECK(reservation);
    uint8_t staging[] = {0x45, 0x46, 0x47, 0x48};
    cg::vk_cmd_begin(v);
    cg::vk_mem_readback_fill(v, addr + 100, 4, 0x38373635, 5, p->buf);
    cg::vk_mem_readback_staged(v, addr + 100, staging, sizeof staging, 5, p->buf);
    T_EQ_U64(cg::vk_cmd_submit(v, 5, true), VK_SUCCESS);
    T_CHECK(be->fence_wait(v, 5, UINT64_MAX));
    T_EQ_U64(guest[100], 0x45);
    T_EQ_U64(guest[101], 0);
    T_EQ_U64(guest[103], 0x48);
    memset(staging, 0, sizeof staging);   // completed deferred bytes must survive staging reuse
    v->defer_pool_retire = true;
    std::atomic<bool> retired{false};
    std::thread retire([&] {
        cg::vk_mem_pool_remove(v, addr, 5);
        retired.store(true, std::memory_order_release);
    });
    const uint64_t until = plat_now_ns() + 1000000000ull;
    do {
        plat_mirror_measure(&after);
        if (after.retire_waits || retired.load(std::memory_order_acquire)) break;
        std::this_thread::yield();
    } while (plat_now_ns() < until);
    T_EQ_U64(after.retire_waits, 1);
    T_CHECK(!retired.load(std::memory_order_acquire));
    guest[101] = 61;
    plat_mirror_native_end(reservation, guest + 101, 1);
    retire.join();
    T_EQ_U64(guest[101], 61);
    T_EQ_U64(guest[102], 0x47);
    plat_mirror_enable(0);
    be->destroy(v);
}

void mirror_publication_batch_test() {
    constexpr uint64_t page = 4096;
    using Guest = uint32_t[2 * page / 4];
    auto *storage = static_cast<Guest *>(mirror_guest_memory(sizeof(Guest)));
    if (!storage) return;
    auto &guest = *storage;
    const uint64_t addr = (uintptr_t)guest;
    struct Observed { uint64_t addr, queries; } observed{addr, 0};
    auto written = [](void *user, uint64_t addr, uint64_t size, uint64_t *pages, uint64_t max) {
        auto &o = *static_cast<Observed *>(user);
        if (plat_mirror_gpu_page(addr)) {
            T_CHECK(plat_mirror_gpu_page(o.addr));
            T_CHECK(plat_mirror_gpu_page(o.addr + page));
            ++o.queries;
        }
        return plat_mark_collect(addr, size, pages, max, 1);
    };
    CgCoreConfig cfg{};
    cfg.device = CG_DEVICE_VULKAN;
    cfg.mem_mode = CG_MEM_MIRROR;
    const CgCoreHost host{&observed, written, quiet, nullptr, [](void *, uint64_t, uint64_t) { return 1; }};
    const char *why = nullptr;
    CgCore *c = cg_core_create(&cfg, &host, &why);
    T_CHECK(c);
    if (!c) return;
    plat_mirror_enable(1);
    cg_core_pool_add(c, addr, sizeof guest, 1);
    r.start();
    *r.put<CgRecFillBuf>(CG_REC_FILL_BUF) = {addr, 4, 13, 0};
    *r.put<CgRecFillBuf>(CG_REC_FILL_BUF) = {addr + page, 4, 27, 0};
    submit(c);
    T_EQ_U64(guest[0], 13);
    T_EQ_U64(guest[page / 4], 27);
    T_CHECK(observed.queries >= 1);
    PlatMirrorStats journal;
    plat_mirror_measure(&journal);
    T_EQ_U64(journal.heavy_barriers, plat_mirror_store_fence_required ? 0 : 1);
    plat_mirror_enable(0);
    cg_core_destroy(c);
}

void wait_stats_test() {
    CgCoreConfig cfg{};
    cfg.device = CG_DEVICE_VULKAN;
    CgCoreHost host = {nullptr, nullptr, quiet};
    const char *why = "";
    cg::Backend *be = cg::vk_backend_new(&cfg, &host, &why);
    T_CHECK(be != nullptr);
    if (!be) return;
    auto *v = (cg::Vk *)be->self;
    cg::vk_cmd_begin(v);
    T_EQ_U64(cg::vk_cmd_submit(v, 1, true), VK_SUCCESS);
    saved_poll = cg::vkGetSemaphoreCounterValue;
    staging_polls = 0;
    cg::vkGetSemaphoreCounterValue = observe_poll;
    for (int enabled : {0, 1}) {
        v->wait_stats = enabled;
        v->wait_why = cg::Vk::WAIT_RING;
        T_EQ_U64(cg::vk_wait(v, 1, "test_retirement", 0, enabled != 0), VK_SUCCESS);
        v->wait_why = cg::Vk::WAIT_CMD;
        T_EQ_U64(cg::vk_wait_seq(v, v->seq_submitted, "test_retirement_part"), VK_SUCCESS);
    }
    cg::vkGetSemaphoreCounterValue = saved_poll;
    T_EQ_U64(staging_polls, 0);
    T_EQ_U64(v->wait_n[cg::Vk::WAIT_RING], 1);
    T_EQ_U64(v->wait_n[cg::Vk::WAIT_CMD], 1);
    T_EQ_U64(v->pool_retire_stats.upload_waits, cg::submit_profile_enabled ? 1 : 0);
    be->destroy(v);
}

void import_gpu_retile_test() {
    CgCoreConfig cfg{};
    cfg.device = CG_DEVICE_VULKAN;
    cfg.mem_mode = CG_MEM_IMPORT, cfg.mem_no_placed = 1;
    CgCoreHost host{nullptr, written, quiet};
    const char *why = "";
    cg::Backend *be = cg::vk_backend_new(&cfg, &host, &why);
    T_CHECK(be);
    if (!be) return;
    auto *v = static_cast<cg::Vk *>(be->self);
    be->pool_add(v, A(0), MEM_BYTES, CG_POOL_CPU_VISIBLE, nullptr);
    if (v->pools.empty() || v->pools[0].kind != cg::POOL_IMPORTED) {
        puts("t_core_vk: import gpu retile skipped (no host import)");
        be->destroy(v);
        return;
    }
    v->strict_import = v->import_stats = v->import_gpu_retile = v->import_gpu_detile = true;
    v->cur_frame = 0;

    uint64_t fence = 1;
    struct Case { uint32_t offset, linear, width, height, levels, stride, tile_h, gob; };
    const Case cases[] = {
        {0, 1, 37, 19, 1, 0, 0, CG_GOB_TX1},
        {64 * 1024, 1, 37, 19, 1, 64 * 4, 0, CG_GOB_TX1},
        {128 * 1024, 0, 37, 19, 3, 0, 2, CG_GOB_TX1},
        {256 * 1024 + 12, 0, 37, 19, 3, 0, 3, CG_GOB_SWITCH2},
    };
    for (const Case &c : cases) {
        CgImage d = image();
        d.addr = A(c.offset);
        d.format = 0x25;   // RGBA8
        d.linear = c.linear;
        d.width = c.width;
        d.height = c.height;
        d.levels = c.levels;
        d.stride = c.stride;
        d.tile_h = c.tile_h;
        d.gob_order = c.gob;
        cg::LevelLayout layout[4]{};
        std::vector<uint8_t> src_texels[4];
        d.size = 0;
        for (uint32_t l = 0; l < d.levels; ++l) {
            T_CHECK(cg::level_layout(&d, l, &layout[l]));
            const auto &L = layout[l];
            d.size = std::max(d.size, L.offset + L.size);
            src_texels[l].resize((size_t)L.row_bytes * L.h);
            for (size_t i = 0; i < src_texels[l].size(); ++i)
                src_texels[l][i] = (uint8_t)((i * 53 + l * 29 + c.offset + 7) & 0xff);
        }
        d.layer_size = d.size;
        std::vector<uint8_t> ref(d.size, 0x5a);
        uint8_t *guest = (uint8_t *)(uintptr_t)d.addr;
        memset(guest, 0x5a, d.size);
        for (uint32_t l = 0; l < d.levels; ++l) {
            const auto &L = layout[l];
            CgView vw = whole();
            vw.base_level = l;
            CgRegion r = {0, 0, 0, (int)L.w, (int)L.h, 1};
            T_CHECK(cg_image_write_texels(guest, &d, &vw, &r, src_texels[l].data(), L.row_bytes, src_texels[l].size()));
            T_CHECK(cg_image_write_texels(ref.data(), &d, &vw, &r, src_texels[l].data(), L.row_bytes, src_texels[l].size()));
        }
        cg::Img *im = cg::vk_img_get(v, &d, 0);
        T_CHECK(im);
        if (!im) continue;
        cg::vk_cmd_begin(v);
        T_CHECK(cg::vk_img_prepare(v, v->cur_cb, im));
        T_EQ_U64(cg::vk_cmd_submit(v, fence++, true), VK_SUCCESS);
        T_CHECK(cg::vk_mem_import_cpu(v, v->seq_submitted, cg::IMPORT_WAIT_CPU_READ));

        memset(guest, 0x5a, d.size);
        const uint64_t owner_before = v->import_cpu_frame[cg::IMPORT_WAIT_IMAGE_OWNER].calls;
        cg::vk_cmd_begin(v);
        const uint64_t start = v->seq_submitted;
        for (uint32_t l = 0; l < d.levels; ++l) cg::vk_img_gpu_wrote(v, im, l);
        T_CHECK(cg::vk_img_import_seed(v, {{d.addr, d.size}}));
        T_EQ_U64(v->seq_submitted, start);
        T_EQ_U64(v->import_cpu_frame[cg::IMPORT_WAIT_IMAGE_OWNER].calls, owner_before);
        T_EQ_U64(cg::vk_cmd_submit(v, fence++, true), VK_SUCCESS);
        T_CHECK(cg::vk_mem_import_cpu(v, v->seq_submitted, cg::IMPORT_WAIT_CPU_READ));
        T_CHECK(!memcmp(guest, ref.data(), d.size));
    }

    // CPU-changed subrange must fall back and preserve the CPU bytes.
    {
        CgImage d = image();
        d.addr = A(512 * 1024);
        d.format = 0x25;
        d.linear = 0;
        d.width = d.height = 16;
        d.levels = 1;
        d.tile_h = 1;
        d.gob_order = CG_GOB_SWITCH2;
        cg::LevelLayout L{};
        T_CHECK(cg::level_layout(&d, 0, &L));
        d.size = d.layer_size = L.size;
        uint8_t *guest = (uint8_t *)(uintptr_t)d.addr;
        std::vector<uint8_t> init(L.row_bytes * L.h, 0x33);
        CgView vw = whole();
        CgRegion r = {0, 0, 0, 16, 16, 1};
        memset(guest, 0x5a, d.size);
        T_CHECK(cg_image_write_texels(guest, &d, &vw, &r, init.data(), L.row_bytes, init.size()));
        cg::Img *im = cg::vk_img_get(v, &d, 0);
        T_CHECK(im);
        cg::vk_cmd_begin(v);
        T_CHECK(cg::vk_img_prepare(v, v->cur_cb, im));
        T_EQ_U64(cg::vk_cmd_submit(v, fence++, true), VK_SUCCESS);
        T_CHECK(cg::vk_mem_import_cpu(v, v->seq_submitted, cg::IMPORT_WAIT_CPU_READ));
        cg::vk_cmd_begin(v);
        cg::vk_img_gpu_wrote(v, im, 0);
        const uint8_t cpu_bytes[4] = {0xde, 0xad, 0xbe, 0xef};
        memcpy(guest, cpu_bytes, 4);
        cg::vk_img_mark_storage(v, d.addr, 4, cg::TEX_CPU_MARK);
        T_CHECK(cg::vk_img_import_seed(v, {{d.addr, d.size}}));
        T_EQ_U64(cg::vk_cmd_submit(v, fence++, true), VK_SUCCESS);
        T_CHECK(cg::vk_mem_import_cpu(v, v->seq_submitted, cg::IMPORT_WAIT_CPU_READ));
        T_CHECK(!memcmp(guest, cpu_bytes, 4));
    }

    // prepare_image alias-owner writeback + GPU detile with zero IMAGE_OWNER waits.
    {
        CgImage da = image();
        da.addr = A(768 * 1024);
        da.format = 0x25;   // RGBA8
        da.linear = 0;
        da.width = da.height = 32;
        da.levels = 1;
        da.tile_h = 2;
        da.gob_order = CG_GOB_SWITCH2;
        cg::LevelLayout L{};
        T_CHECK(cg::level_layout(&da, 0, &L));
        da.size = da.layer_size = L.size;
        CgImage db = da;
        db.format = 0x38;   // RGBA8_SRGB alias with same byte layout
        std::vector<uint8_t> want(L.row_bytes * L.h);
        for (size_t i = 0; i < want.size(); ++i) want[i] = (uint8_t)((i * 37 + 11) & 0xff);
        uint8_t *guest = (uint8_t *)(uintptr_t)da.addr;
        memset(guest, 0x5a, da.size);
        CgView vw = whole();
        CgRegion r = {0, 0, 0, 32, 32, 1};
        T_CHECK(cg_image_write_texels(guest, &da, &vw, &r, want.data(), L.row_bytes, want.size()));
        cg::Img *ia = cg::vk_img_get(v, &da, 0);
        cg::Img *ib = cg::vk_img_get(v, &db, 0);
        T_CHECK(ia && ib && ia != ib);
        cg::vk_cmd_begin(v);
        T_CHECK(cg::vk_img_prepare(v, v->cur_cb, ia));
        T_EQ_U64(cg::vk_cmd_submit(v, fence++, true), VK_SUCCESS);
        T_CHECK(cg::vk_mem_import_cpu(v, v->seq_submitted, cg::IMPORT_WAIT_CPU_READ));
        memset(guest, 0x5a, da.size);
        const uint64_t owner_before = v->import_cpu_frame[cg::IMPORT_WAIT_IMAGE_OWNER].calls;
        cg::vk_cmd_begin(v);
        const uint64_t start = v->seq_submitted;
        cg::vk_img_gpu_wrote(v, ia, 0);
        T_CHECK(cg::vk_img_prepare(v, v->cur_cb, ib));
        T_EQ_U64(v->seq_submitted, start);
        T_EQ_U64(v->import_cpu_frame[cg::IMPORT_WAIT_IMAGE_OWNER].calls, owner_before);
        T_EQ_U64(cg::vk_cmd_submit(v, fence++, true), VK_SUCCESS);
        std::vector<uint8_t> got(want.size());
        T_CHECK(cg::vk_img_read(v, &db, &vw, &r, got.data(), L.row_bytes, got.size(), false));
        T_CHECK(got == want);
    }

    be->destroy(v);
}

void imported_pool_deferred_retire_test() {
    CgCoreConfig cfg{};
    cfg.device = CG_DEVICE_VULKAN;
    cfg.mem_mode = CG_MEM_IMPORT;
    cfg.guest_pages = 1;
    CgCoreHost host = {nullptr, nullptr, quiet};
    const char *why = "";
    cg::Backend *be = cg::vk_backend_new(&cfg, &host, &why);
    T_CHECK(be != nullptr);
    if (!be) return;
    auto *v = (cg::Vk *)be->self;
    if (!v->has_host_import || v->mem_mode != CG_MEM_IMPORT) {
        printf("t_core_vk: imported_pool_deferred_retire: skipped (no host import)\n");
        be->destroy(v);
        return;
    }
    constexpr uint64_t kSize = 512u << 10;
    const uint64_t kAlign = std::max<uint64_t>(v->import_align, 65536);
#ifdef _WIN32
    auto *raw = (uint8_t *)_aligned_malloc(kSize, kAlign);
#else
    auto *raw = (uint8_t *)aligned_alloc(kAlign, kSize);
#endif
    T_CHECK(raw != nullptr);
    if (!raw) { be->destroy(v); return; }
    memset(raw, 0, kSize);
    const uint64_t addr = (uint64_t)(uintptr_t)raw;
    v->defer_pool_retire = true;
    v->no_spares = 1;
    be->pool_add(v, addr, kSize, CG_POOL_CPU_VISIBLE, nullptr);
    const cg::PoolBuf *p0 = cg::vk_mem_find(v, addr, 1);
    if (!p0 || p0->kind != cg::POOL_IMPORTED || !p0->buf) {
        printf("t_core_vk: imported_pool_deferred_retire: skipped (pool not imported)\n");
        be->destroy(v);
#ifdef _WIN32
        _aligned_free(raw);
#else
        free(raw);
#endif
        return;
    }
    const VkBuffer orig_buf = p0->buf;
    cg::vk_cmd_begin(v);
    T_EQ_U64(cg::vk_cmd_submit(v, 1, true), VK_SUCCESS);
    v->submitted = 1;
    T_EQ_U64(cg::vkQueueWaitIdle(v->q), VK_SUCCESS);
    T_CHECK(v->submitted > 0);

    // 1. Deferred removal skips synchronous fence wait and keeps entry in retired_pools.
    T_EQ_U64(be->pool_remove_fence(v, addr), 0);
    const uint64_t waits_before = v->pool_retire_stats.waits;
    const uint64_t deferred_before = v->pool_retire_stats.deferred;
    be->pool_remove(v, addr, v->submitted);
    T_EQ_U64(v->retired_imported_n, 1);
    T_CHECK(v->retired_pools.size() == 1);
    T_CHECK(v->pool_retire_stats.deferred >= deferred_before + 1);
    T_EQ_U64(v->pool_retire_stats.waits, waits_before);

    // 2. Exact-match re-add while fence is uncompleted re-adopts the original buffer.
    v->retired_pools.back().fence = v->submitted + 100;
    be->pool_add(v, addr, kSize, CG_POOL_CPU_VISIBLE, nullptr);
    const cg::PoolBuf *p1 = cg::vk_mem_find(v, addr, 1);
    T_CHECK(p1 && p1->kind == cg::POOL_IMPORTED && p1->buf == orig_buf);
    T_EQ_U64(v->retired_imported_n, 0);
    T_EQ_U64(v->pool_retire_stats.waits, waits_before);
    // Clean out the empty retired shell from step 1.
    cg::vk_mem_reclaim_pools(v, v->submitted + 100);
    T_CHECK(v->retired_pools.empty());

    // 3. memory_changing ignores non-overlapping ranges and drains overlapping retired imports.
    be->pool_remove(v, addr, v->submitted);
    T_EQ_U64(v->retired_imported_n, 1);
    be->memory_changing(v, addr + kSize + (1u << 20), 4096);
    T_EQ_U64(v->retired_imported_n, 1);
    be->memory_changing(v, addr, 4096);
    T_EQ_U64(v->retired_imported_n, 0);
    cg::vk_mem_reclaim_pools(v, v->submitted);
    T_CHECK(v->retired_pools.empty());

    // 4. Reclaim drains completed retired imports.
    be->pool_add(v, addr, kSize, CG_POOL_CPU_VISIBLE, nullptr);
    const cg::PoolBuf *p2 = cg::vk_mem_find(v, addr, 1);
    T_CHECK(p2 && p2->kind == cg::POOL_IMPORTED && p2->buf);
    be->pool_remove(v, addr, v->submitted);
    T_EQ_U64(v->retired_imported_n, 1);
    cg::vk_mem_reclaim_pools(v, v->submitted);
    T_EQ_U64(v->retired_imported_n, 0);
    T_CHECK(v->retired_pools.empty());

    // 5. defer_pool_retire = false restores synchronous removal fence.
    be->pool_add(v, addr, kSize, CG_POOL_CPU_VISIBLE, nullptr);
    const cg::PoolBuf *p3 = cg::vk_mem_find(v, addr, 1);
    T_CHECK(p3 && p3->kind == cg::POOL_IMPORTED && p3->buf);
    v->defer_pool_retire = false;
    T_EQ_U64(be->pool_remove_fence(v, addr), v->submitted);
    be->pool_remove(v, addr, v->submitted);
    T_EQ_U64(v->retired_imported_n, 0);

    be->destroy(v);
#ifdef _WIN32
    _aligned_free(raw);
#else
    free(raw);
#endif
}

void page_table_retirement_test() {
    constexpr uint64_t page = 4096, address = 0x10000000, alias = 0x10400000;
    CgCoreConfig cfg{};
    cfg.device = CG_DEVICE_VULKAN;
    cfg.mem_mode = CG_MEM_MIRROR;
    cfg.guest_pages = 1;
    CgCoreHost host = {nullptr, nullptr, quiet};
    const char *why = "";
    cg::Backend *be = cg::vk_backend_new(&cfg, &host, &why);
    T_CHECK(be != nullptr);
    if (!be) return;
    auto *v = (cg::Vk *)be->self;
    if (!v->gpages) { be->destroy(v); return; }
    be->pool_add(v, address, 2 * page, 0, nullptr);
    be->pool_add(v, address + page, page, 0, nullptr);
    cg::VirtMap virtual_pages{};
    virtual_pages.pool_add(alias, page, CG_POOL_VIRTUAL);
    virtual_pages.map({alias, address, page});
    cg::vk_mem_virt_map(v, &virtual_pages, alias, page);

    auto *old_root = (uint64_t *)v->gpages_a.map;
    const auto old_phy = v->gpages_l2.at(address >> 22);
    const auto old_virt = v->gpages_l2.at(alias >> 22);
    const uint64_t retired = old_phy.cpu[0], neighbor = old_phy.cpu[1];
    T_CHECK(retired && neighbor);
    T_EQ_U64(old_virt.cpu[0], retired);
    T_EQ_U64(v->gpages_l1_shadow.size(), cg::Vk::GPAGES_L1_ENTRIES);
    T_EQ_U64(v->gpages_l1_shadow[address >> 22], old_phy.dev);
    T_EQ_U64(v->gpages_l1_shadow[alias >> 22], old_virt.dev);
    T_EQ_U64(v->gpages_l2_shadow.at(address >> 22)[0], retired);
    T_EQ_U64(v->gpages_l2_shadow.at(address >> 22)[1], neighbor);
    T_EQ_U64(v->gpages_l2_shadow.at(alias >> 22)[0], retired);
    cg::vk_cmd_begin(v);
    T_EQ_U64(cg::vk_cmd_submit(v, 2, true), VK_SUCCESS);
    v->submitted = 2;
    T_EQ_U64(cg::vkQueueWaitIdle(v->q), VK_SUCCESS);

    // Make the recorder see the old batch as pending even though it is idle in the test.
    observed_timeline = v->timeline;
    observed_wait = 0;
    staging_wait = cg::vkWaitSemaphores;
    saved_poll = cg::vkGetSemaphoreCounterValue;
    cg::vkWaitSemaphores = observe_wait;
    cg::vkGetSemaphoreCounterValue = before_batch_two;
    virtual_pages.map({alias, address + page, page});
    cg::vk_mem_virt_map(v, &virtual_pages, alias, page);
    be->pool_remove(v, address, 1);

    auto *new_root = (uint64_t *)v->gpages_a.map;
    T_CHECK(new_root != old_root);
    T_EQ_U64(v->gpages_old_roots.size(), 1);
    T_EQ_U64(v->gpages_old_l2.size(), 2);
    T_EQ_U64(old_root[address >> 22], old_phy.dev);
    T_EQ_U64(old_root[alias >> 22], old_virt.dev);
    T_EQ_U64(old_phy.cpu[0], retired);
    T_EQ_U64(old_phy.cpu[1], neighbor);
    T_EQ_U64(old_virt.cpu[0], retired);
    const auto &new_phy = v->gpages_l2.at(address >> 22);
    T_EQ_U64(new_phy.cpu[0], 0);
    T_EQ_U64(new_phy.cpu[1], neighbor);
    T_EQ_U64(v->gpages_l2.at(alias >> 22).cpu[0], neighbor);
    T_EQ_U64(v->gpages_l1_shadow[address >> 22], new_phy.dev);
    T_EQ_U64(v->gpages_l1_shadow[alias >> 22], v->gpages_l2.at(alias >> 22).dev);
    T_EQ_U64(v->gpages_l2_shadow.at(address >> 22)[0], 0);
    T_EQ_U64(v->gpages_l2_shadow.at(address >> 22)[1], neighbor);
    T_EQ_U64(v->gpages_l2_shadow.at(alias >> 22)[0], neighbor);
    T_EQ_U64(v->retired_pools.size(), 1);
    be->pool_add(v, address, page, 0, nullptr);
    const uint64_t replacement = new_phy.cpu[0];
    T_CHECK(replacement && replacement != retired);
    T_EQ_U64(old_phy.cpu[0], retired);
    T_EQ_U64(v->gpages_l2_shadow.at(address >> 22)[0], replacement);

    cg::vk_cmd_begin(v);
    cg::vk_mem_upload(v, v->cur_cb);
    T_EQ_U64(observed_wait, 0);
    T_EQ_U64(v->retired_pools.size(), 1);
    T_EQ_U64(cg::vk_cmd_submit(v, 0, true), VK_SUCCESS);
    cg::vkGetSemaphoreCounterValue = saved_poll;
    cg::vkWaitSemaphores = staging_wait;
    cg::vk_mem_reclaim_pools(v, 2);
    T_CHECK(v->retired_pools.empty());
    be->destroy(v);
}

void pool_upload_reuse_test(bool reuse, bool group = false) {
    CgCoreConfig cfg{};
    cfg.device = CG_DEVICE_VULKAN, cfg.mem_mode = CG_MEM_MIRROR;
    CgCoreHost host = {nullptr, sparse_pages, quiet};
    const char *why = "";
    auto *be = cg::vk_backend_new(&cfg, &host, &why);
    T_CHECK(be != nullptr);
    if (!be) return;
    auto *v = (cg::Vk *)be->self;
    v->reuse_pool_upload = reuse;
    constexpr unsigned stride = 64 << 10;
    const unsigned sizes[] = {4096, stride, 8192, stride};
    VkBuffer buffers[4]{}, large = VK_NULL_HANDLE;
    CgRange ranges[5]{};
    for (unsigned i = 0; i < 4; ++i) {
        memset(mem + i * stride, 0x30 + i, sizes[i]);
        ranges[i] = {A(i * stride), sizes[i]};
    }
    if (group) {
        v->lazy_pools = false;
        v->group_pool_upload = true;
        ranges[4] = {A(stride + 4096), 4096};   // overlaps the second pool
        const auto before = v->pools.size();
        static PFN_vkCreateBuffer create;
        static unsigned allocations, waits;
        create = cg::vkCreateBuffer;
        allocations = waits = 0;
        cg::vkCreateBuffer = [](VkDevice d, const VkBufferCreateInfo *info, const VkAllocationCallbacks *a, VkBuffer *b) {
            if ((info->usage & VK_BUFFER_USAGE_TRANSFER_DST_BIT) && ++allocations == 2)
                return VK_ERROR_OUT_OF_DEVICE_MEMORY;
            return create(d, info, a, b);
        };
        T_EQ_U64(cg::vk_mem_pool_add_group(v, ranges, 5, CG_POOL_CPU_VISIBLE), 0);
        cg::vkCreateBuffer = create;
        T_EQ_U64(allocations, 2);
        T_EQ_U64(v->pools.size(), before);
        saved_fence_wait = cg::vkWaitForFences;
        cg::vkWaitForFences = [](VkDevice d, uint32_t count, const VkFence *f, VkBool32 all, uint64_t ns) {
            ++waits;
            return saved_fence_wait(d, count, f, all, ns);
        };
        T_EQ_U64(cg::vk_mem_pool_add_group(v, ranges, 5, CG_POOL_CPU_VISIBLE), 4);
        cg::vkWaitForFences = saved_fence_wait;
        T_EQ_U64(waits, 1);
        T_EQ_U64(cg::vk_mem_pool_add_group(v, ranges, 4, CG_POOL_CPU_VISIBLE), 0);
        T_EQ_U64(v->pools.size(), before + 4);
    }
    for (unsigned i = 0; i < 4; ++i) {
        if (!group) be->pool_add(v, A(i * stride), sizes[i], CG_POOL_CPU_VISIBLE, nullptr);
        const auto *p = cg::vk_mem_buf(v, A(i * stride), sizes[i]);
        T_CHECK(p && p->buf);
        if (!p || !p->buf) { be->destroy(v); return; }
        buffers[i] = p->buf;
        T_CHECK(!!v->pool_upload.buf == reuse);
        if (reuse) {
            if (i == 1) large = v->pool_upload.buf;
            if (i >= 2) T_CHECK(v->pool_upload.buf == large);
            T_EQ_U64(v->pool_upload.capacity, group ? 2 * stride + 12288 : (i ? stride : sizes[0]));
        }
    }
    // Read every device copy after reusing the same staging bytes for different contents.
    memset(mem + 4 * stride, 0, 4 * stride);
    cg::vk_cmd_begin(v);
    for (unsigned i = 0; i < 4; ++i)
        cg::vk_mem_readback_copy(v, buffers[i], 0, A((i + 4) * stride), sizes[i], 1);
    T_EQ_U64(cg::vk_cmd_submit(v, 1, true), VK_SUCCESS);
    T_EQ_U64(cg::vkQueueWaitIdle(v->q), VK_SUCCESS);
    cg::vk_mem_readback_drain(v, UINT64_MAX);
    for (unsigned i = 0; i < 4; ++i)
        T_CHECK(!memcmp(mem + i * stride, mem + (i + 4) * stride, sizes[i]));
    be->destroy(v);
}

void staging_mirror_test(bool fast, bool batch) {
    constexpr int page = 4096, bytes = 8 * page;
    CgCoreConfig cfg{};
    cfg.device = CG_DEVICE_VULKAN, cfg.mem_mode = CG_MEM_MIRROR;
    CgCoreHost host = {nullptr, sparse_pages, quiet};
    const char *why = "";
    cg::Backend *be = cg::vk_backend_new(&cfg, &host, &why);
    T_CHECK(be != nullptr);
    if (!be) return;
    cg::Vk *v = (cg::Vk *)be->self;
    memset(mem, 0x13, bytes);
    be->pool_add(v, A(0), bytes, CG_POOL_CPU_VISIBLE, nullptr);
    const cg::PoolBuf *pool = cg::vk_mem_buf(v, A(0), bytes);
    T_CHECK(pool && pool->buf);
    if (!pool || !pool->buf) { be->destroy(v); return; }
    v->staging_size = 4 * page;
    v->staging_fast = fast, v->mirror_batch = batch;
    cg::vk_cmd_begin(v);
    for (int i = 0; i < 8; i++) memset(mem + i * page, 0x20 + i, page);
    mirror_commands.clear();
    saved_copy = cg::vkCmdCopyBuffer;
    cg::vkCmdCopyBuffer = observe_copy;
    cg::vk_mem_upload(v, v->cur_cb);
    cg::vkCmdCopyBuffer = saved_copy;
    T_EQ_U64(mirror_commands.size(), batch ? 2 : 4);
    if (!batch) for (const auto &cmd : mirror_commands) T_EQ_U64(cmd.size(), 1);
    if (mirror_commands.size() == 2) {
        T_EQ_U64(mirror_commands[0].size(), 3);
        T_EQ_U64(mirror_commands[1].size(), 1);
        const int starts[] = {0, 3, 5, 7}, sources[] = {0, 2, 3, 0};
        unsigned i = 0;
        for (const auto &cmd : mirror_commands) for (const VkBufferCopy &r : cmd) {
            if (i < 4) {
                T_EQ_U64(r.srcOffset, sources[i] * page);
                T_EQ_U64(r.dstOffset, starts[i] * page);
                T_EQ_U64(r.size, (i == 0 ? 2 : 1) * page);
            }
            i++;
        }
    }
    cg::vk_barrier_all(v->cur_cb);
    // Read all eight pages from the actual mirror. The gaps still have the initial upload.
    for (int i = 0; i < 8; i++)
        cg::vk_mem_readback_copy(v, pool->buf, i * page, A(bytes + i * page), page, 1);
    cg::vk_cmd_submit(v, 1, true);
    T_EQ_U64(v->submit_error.load(), VK_SUCCESS);
    cg::vk_cmd_begin(v);
    // Finish the GPU part without observing a guest fence. Reuse alone must deliver its last readback.
    cg::vkQueueWaitIdle(v->q);
    T_CHECK(v->has_readbacks);
    uint64_t off = UINT64_MAX;
    uint8_t *all = cg::vk_staging(v, 4 * page, &off, cg::SM_STAGE_UPDATE);
    T_CHECK(all != nullptr);
    T_EQ_U64(off, 0);
    if (all) memset(all, 0xf1, 4 * page);
    T_CHECK(!v->has_readbacks);
    for (int i = 0; i < 8; i++) {
        int value = i == 2 || i == 4 || i == 6 ? 0x13 : 0x20 + i;
        const uint8_t *got = mem + bytes + i * page;
        int ok = 1;
        for (int j = 0; j < page; j++) ok &= got[j] == value;
        T_CHECK(ok);
    }
    v->cur_in_pass = 1;
    T_CHECK(!cg::vk_staging(v, 1, &off, cg::SM_STAGE_UPDATE));
    v->cur_in_pass = 0;
    T_CHECK(cg::vk_staging(v, 1, &off, cg::SM_STAGE_UPDATE) != nullptr);
    T_EQ_U64(off, 0);
    saved_poll = cg::vkGetSemaphoreCounterValue;
    cg::vkGetSemaphoreCounterValue = observe_poll;
    staging_polls = 0;
    T_CHECK(cg::vk_staging(v, 1, &off, cg::SM_STAGE_UPDATE) != nullptr);
    T_EQ_U64(off, 16);
    T_EQ_U64(staging_polls, fast ? 0 : 2);
    cg::vkGetSemaphoreCounterValue = saved_poll;
    T_CHECK(!cg::vk_staging(v, v->staging_size + 1, &off, cg::SM_STAGE_UPDATE));
    // Adjacent explicit writes coalesce, a gap is preserved, and a repeated destination starts a new command.
    dirty = 0;
    v->host.written = written;
    for (int at : {0, 16, 64, 16}) v->host_written.push_back({A(at), 16});
    mirror_commands.clear();
    cg::vkCmdCopyBuffer = observe_copy;
    cg::vk_mem_upload(v, v->cur_cb);
    cg::vkCmdCopyBuffer = saved_copy;
    T_EQ_U64(mirror_commands.size(), batch ? 2 : 4);
    if (!batch) for (const auto &cmd : mirror_commands) T_EQ_U64(cmd.size(), 1);
    if (mirror_commands.size() == 2) {
        T_EQ_U64(mirror_commands[0].size(), 2);
        T_EQ_U64(mirror_commands[1].size(), 1);
        if (mirror_commands[0].size() == 2 && mirror_commands[1].size() == 1) {
            T_EQ_U64(mirror_commands[0][0].size, 32);
            T_EQ_U64(mirror_commands[0][1].dstOffset, 64);
            T_EQ_U64(mirror_commands[1][0].dstOffset, 16);
        }
    }
    // Fill all 64 slots, then start a new command. Each gap stays outside the copy.
    cg::Batch upload{};
    upload.fence = 2;
    v->batch = &upload;
    for (int i = 0; i < 65; i++) v->host_written.push_back({A(32 * i), 16});
    mirror_commands.clear();
    cg::vkCmdCopyBuffer = observe_copy;
    cg::vk_mem_upload(v, v->cur_cb);
    cg::vkCmdCopyBuffer = saved_copy;
    T_EQ_U64(mirror_commands.size(), batch ? 2 : 65);
    unsigned nr = 0;
    for (const auto &cmd : mirror_commands) {
        T_EQ_U64(cmd.size(), batch && nr == 0 ? 64 : 1);
        for (const auto &r : cmd) {
            T_CHECK(r.dstOffset == 32 * nr++ && r.size == 16 && r.srcOffset + r.size <= v->staging_size);
        }
    }
    T_EQ_U64(nr, 65);
    CgImage desc = image();
    be->pool_add(v, desc.addr, desc.size, CG_POOL_CPU_VISIBLE | CG_POOL_TEXTURE_ONLY, nullptr);
    be->pool_add(v, desc.addr + desc.size, page, CG_POOL_TEXTURE_ONLY, nullptr);
    cg::Img *im = cg::vk_img_get(v, &desc, 0);
    T_CHECK(im != nullptr);
    if (im) cg::vk_img_prepare(v, v->cur_cb, im);
    cg::vk_cmd_submit(v, 2, true);
    T_EQ_U64(v->submit_error.load(), VK_SUCCESS);
    v->submitted = 2;
    v->batch = nullptr;
    cg::vkQueueWaitIdle(v->q);
    const VkBuffer old_buf = cg::vk_mem_find(v, A(0), bytes)->buf;
    const VkImage old_img = im ? im->img : VK_NULL_HANDLE;
    // Keep the observations at batch 1 while removing a pool with work in batch 2.
    staging_wait = cg::vkWaitSemaphores;
    cg::vkWaitSemaphores = observe_wait;
    observed_timeline = v->timeline, observed_wait = 0;
    saved_poll = cg::vkGetSemaphoreCounterValue;
    cg::vkGetSemaphoreCounterValue = before_batch_two;
    memset(mem, 0, 16);
    cg::vk_mem_readback_fill(v, A(0), 4, 0x11111111, 2, old_buf);
    cg::vk_mem_readback_fill(v, A(bytes), 4, 0x22222222, 2);
    cg::vk_mem_readback_fill(v, A(bytes), 4, 0x33333333, 2);

    be->pool_remove(v, A(0), 1);
    T_CHECK(!cg::vk_mem_find(v, A(0), bytes));
    T_EQ_U64(v->retired_pools.size(), 1);
    cg::vk_mem_reclaim_pools(v, 1);
    T_EQ_U64(v->retired_pools.size(), 1);

    // The presented image also has an independent fence. Poll it during reclamation.
    VkFenceCreateInfo fi = {VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    T_EQ_U64(cg::vkCreateFence(v->dev, &fi, nullptr, &v->present_fence), VK_SUCCESS);
    v->present_src = old_img;
    observed_present = v->present_fence, present_waits = 0;
    saved_fence_wait = cg::vkWaitForFences;
    cg::vkWaitForFences = observe_present_wait;
    be->pool_remove(v, desc.addr, 1);
    be->pool_remove(v, desc.addr + desc.size, 1);
    T_EQ_U64(observed_wait, 0);
    T_EQ_U64(present_waits, 0);
    T_CHECK(v->imgs.find(cg_image_key(&desc)) == v->imgs.end());

    be->pool_add(v, A(0), bytes, CG_POOL_CPU_VISIBLE, nullptr);
    const cg::PoolBuf *replacement = cg::vk_mem_buf(v, A(0), bytes);
    T_CHECK(replacement && replacement->buf && replacement->buf != old_buf);
    be->pool_add(v, desc.addr, desc.size, CG_POOL_CPU_VISIBLE | CG_POOL_TEXTURE_ONLY, nullptr);
    const cg::Img *new_img = cg::vk_img_get(v, &desc, 0);
    T_CHECK(new_img && new_img->img != old_img);
    memset(mem, 0x19, 4);

    cg::vk_mem_reclaim_pools(v, 1);
    T_EQ_U64(v->retired_pools.size(), 2);
    cg::vkGetSemaphoreCounterValue = saved_poll;
    T_EQ_U64(be->fence_done(v), 2);
    T_EQ_U64(mem[0], 0x19);
    T_EQ_U64(mem[bytes], 0x33);
    cg::vk_mem_reclaim_pools(v, 2);
    T_EQ_U64(v->retired_pools.size(), 1);
    T_EQ_U64(present_waits, 0);
    T_EQ_U64(cg::vkQueueSubmit2(v->q, 0, nullptr, v->present_fence), VK_SUCCESS);
    T_EQ_U64(cg::vkQueueWaitIdle(v->q), VK_SUCCESS);
    cg::vk_mem_reclaim_pools(v, 2);
    T_CHECK(v->retired_pools.empty());
    T_CHECK(cg::vk_mem_find(v, A(0), bytes) == replacement);
    T_CHECK(v->imgs.at(cg_image_key(&desc)) == new_img);
    cg::vkWaitForFences = saved_fence_wait;
    cg::vkWaitSemaphores = staging_wait;
    be->destroy(v);
    printf("t_core_vk: staging ring and sparse mirror copies checked\n");
}

// Two windows: 112 frames with one query and eight with two, then 120 empty presents.
void submit_profile_test() {
    struct Log { std::vector<std::string> lines, tickets, waits; } log;
    auto collect = [](void *u, const char *line) {
        if (strstr(line, "core: submit profile frames")) ((Log *)u)->lines.emplace_back(line);
        if (strstr(line, "core: async ")) ((Log *)u)->tickets.emplace_back(line);
        if (strstr(line, "core: descriptor waits through frame") || strstr(line, "core: readback overlap through frame"))
            ((Log *)u)->waits.emplace_back(line);
    };
    CgCoreConfig cfg{};
    cfg.device = CG_DEVICE_VULKAN, cfg.mem_mode = CG_MEM_MIRROR, cfg.no_version = 1;
    CgCoreHost h = {&log, written, collect};
    const char *why = "";
    CgCore *c = cg_core_create(&cfg, &h, &why);
    T_CHECK(c != nullptr);
    if (!c) return;
    cg_core_pool_add(c, A(0), 4096, 1);
    r.start();
    auto *copy = r.put<CgRecCopyBuf>(CG_REC_COPY_BUF);
    copy->src = A(0), copy->dst = A(4), copy->size = 4;
    cg_rec_end(&r.w);
    const void *rec = r.buf;
    size_t bytes = r.w.used;
    for (int i = 0; i < 240; i++) {
        if (i < 120) cg_core_submit(c, &rec, &bytes, 1);
        if (i < 8) cg_core_submit(c, &rec, &bytes, 1);
        cg_core_present(c, nullptr, nullptr);
        if (i == 118) T_CHECK(log.lines.empty() && log.tickets.empty() && log.waits.empty());
    }
    cg_core_destroy(c);
    if (cg_core_async_profile_enabled()) {
        bool first = false, second = false, admission = false;
        for (const auto &line : log.tickets) {
            first |= line.find("core: async frames 1-120:") == 0;
            second |= line.find("core: async frames 121-240:") == 0;
            admission |= line.find("core: async admission_to_owned ms: n 128 ") == 0;
        }
        T_CHECK(first && second && admission);
    } else T_CHECK(log.tickets.empty());
    T_EQ_U64(log.lines.size(), cg::submit_profile_enabled ? 2 * cg::SM_POOL_RECORDER_READY : 0);
    T_EQ_U64(log.waits.size(), cg::submit_profile_enabled ? 4 : 0);
    if (log.waits.size() == 4) {
        T_CHECK(log.waits[0].find("descriptor waits through frame 120") != std::string::npos);
        T_CHECK(log.waits[1].find("readback overlap through frame 120") != std::string::npos);
        T_CHECK(log.waits[2].find("descriptor waits through frame 240") != std::string::npos);
        T_CHECK(log.waits[3].find("readback overlap through frame 240") != std::string::npos);
    }
    if (cg::submit_profile_enabled) {
        bool first = false, second = false;
        for (const auto &line : log.lines) {
            first |= line.find("1-120: watch_calls mean 1.067 median 1.000 p95 2.000 max 2.000") != std::string::npos;
            second |= line.find("121-240: watch_calls mean 0.000 median 0.000 p95 0.000 max 0.000") != std::string::npos;
        }
        T_CHECK(first && second);
    }
}

void storage_writes_test() {
    CgCoreConfig cfg;
    memset(&cfg, 0, sizeof cfg);
    cfg.device = CG_DEVICE_VULKAN;
    CgCoreHost h = {nullptr, written, quiet};
    const char *why = "";
    cg::Backend *be = cg::vk_backend_new(&cfg, &h, &why);
    T_CHECK(be != nullptr);
    if (!be) return;
    cg::Vk *v = (cg::Vk *)be->self;
    be->pool_add(be->self, A(0), MEM_BYTES, CG_POOL_CPU_VISIBLE, nullptr);
    cg::Img *im[3];
    for (int i = 0; i < 3; i++) {
        CgImage d = image();
        d.addr = A(IMG_OFF + (uint64_t)i * (64 << 10));
        im[i] = cg::vk_img_get(v, &d, 0);
        T_CHECK(im[i] != nullptr);
        if (!im[i]) return;
    }
    if (!im[0]->storage) {
        printf("t_core_vk: storage_writes: RGBA8 is no storage image here: skipped\n");
        be->destroy(be->self);
        return;
    }
    v->pool_img.assign(4, nullptr);
    v->pool_img[1] = im[0], v->pool_img[2] = im[1];   // (registered; im[2] is not)
    CgShaderResource res;
    memset(&res, 0, sizeof res);
    res.kind = CG_SHADER_RES_IMAGE, res.flags = CG_SHADER_RES_READ, res.count = 1, res.bank = 3;
    CgShaderReflection rf;
    memset(&rf, 0, sizeof rf);
    rf.pooled = &res, rf.pooled_count = 1;
    cg::vk_img_storage_writes(v, &rf, handle_2, nullptr);   // (read only)
    T_EQ_U64(im[1]->gpu_written, 0);
    res.flags |= CG_SHADER_RES_WRITTEN;
    cg::vk_img_storage_writes(v, &rf, handle_2, nullptr);
    T_EQ_U64(im[0]->gpu_written, 0);
    T_EQ_U64(im[1]->gpu_written, 1);
    T_EQ_U64(im[2]->gpu_written, 0);
    // idle for long: the eviction takes the ones the GPU never wrote, never the written one
    v->frame_seq += 1000;
    const uint64_t k0 = im[0]->key, k1 = im[1]->key, k2 = im[2]->key;
    v->pool_img.assign(4, nullptr);   // (none registered now: only gpu_written keeps im[1])
    cg::vk_img_evict(v, UINT64_MAX / 2, 0);
    T_EQ_U64(v->imgs.count(k0), 0);
    T_EQ_U64(v->imgs.count(k1), 1);
    T_EQ_U64(v->imgs.count(k2), 0);
    // a handle the CPU cannot see: every registered storage image
    CgImage d = image();
    d.addr = A(IMG_OFF + (3 << 16));
    cg::Img *a = cg::vk_img_get(v, &d, 0);
    T_CHECK(a != nullptr);
    if (a) {
        v->pool_img[3] = a;
        T_EQ_U64(a->gpu_written, 0);
        cg::vk_img_storage_writes(v, &rf, handle_unknown, nullptr);
        T_EQ_U64(a->gpu_written, 1);
    }
    v->pool_img.clear();
    be->destroy(be->self);
    printf("t_core_vk: storage_writes: ok\n");
}

// A new depth or stencil image starts as zero, as the console's freshly mapped memory reads (nxnative's rendering.md,
// "New textures start as zero": a movie drawn with GEQUAL against a depth target the game never clears). Its depth
// and stencil read out after its first preparation, white-box: the image is taken as GPU-written so that
// cg_core_gpu_images's path gives its texels
// Gather (TLD4) with 6-bit offsets outside Metal's -8..7 range (nxnative shaders.md, "Runtime per-texel gathers wrap
// wide offsets on Metal"): runtime and constant per-texel offsets (PTP) and single offsets (AOFFI) on a 64x64 R32F
// ramp texture holding y*64 + x. Without coordinate-shift lowering, Metal wraps runtime offsets to 4 bits (+8 -> -8).
void gather_offsets_test(bool bounds) {
    memset(mem, 0, MEM_BYTES);
    const uint64_t TX = IMG_OFF + (256 << 10), UB = 2 << 20, VB = 3 << 20;
    float *ramp = (float *)(mem + TX);
    for (int y = 0; y < 64; y++)
        for (int x = 0; x < 64; x++) ramp[y * 64 + x] = (float)(y * 64 + x);
    dirty = 1;
    CgCoreConfig cfg;
    memset(&cfg, 0, sizeof cfg);
    cfg.device = CG_DEVICE_VULKAN, cfg.sync_pipelines = 1;
    CgCoreHost hst = {nullptr, written, quiet};
    const char *why = "";
    CgCore *c = cg_core_create(&cfg, &hst, &why);
    if (!c) return;
    cg_core_pool_add(c, A(0), MEM_BYTES, 1);
    CgImage rt = image(), tx;
    rt.format = 0x2e, rt.linear = 1, rt.stride = 64 * 16, rt.size = 64 * 64 * 16, rt.layer_size = rt.size;
    memset(&tx, 0, sizeof tx);
    tx.addr = A(TX), tx.width = 64, tx.height = 64, tx.depth = 1, tx.levels = 1, tx.layers = 1;
    tx.format = 0x0a, tx.target = 1, tx.linear = 1, tx.stride = 64 * 4, tx.size = 64 * 64 * 4, tx.layer_size = tx.size;
    CgView vw = whole();
    cg_core_texture(c, 21, &tx, &vw);
    CgSampler smp;
    memset(&smp, 0, sizeof smp);
    smp.wrap[0] = smp.wrap[1] = smp.wrap[2] = 2, smp.lod_max = 1000.0f;
    cg_core_sampler(c, 1, &smp);

    auto pack4 = [](int x0, int y0, int x1, int y1) -> uint32_t {
        return (uint32_t)(x0 & 0x3f) | ((uint32_t)(y0 & 0x3f) << 8) | ((uint32_t)(x1 & 0x3f) << 16) |
               ((uint32_t)(y1 & 0x3f) << 24);
    };
    const uint32_t p0 = pack4(8, 0, -9, 0), p1 = pack4(0, 10, 0, -11), aoffi = pack4(8, -9, 0, 0);
    const float uv = 32.75f / 64.0f;
    uint32_t ubo_words[8] = {21u | (1u << 20), 0, 0, 0, p0, p1, aoffi, 0};
    memcpy(&ubo_words[1], &uv, 4), memcpy(&ubo_words[2], &uv, 4);
    memcpy(mem + UB, ubo_words, sizeof ubo_words);
    const float vtx[3][4] = {{-1, -1, 0, 1}, {3, -1, 0, 1}, {-1, 3, 0, 1}};
    memcpy(mem + VB, vtx, sizeof vtx);
    dirty = 1;

    auto mov_u32 = [](uint64_t rd, uint32_t imm) -> Insn {
        return {0x802ull | G7 | rd << 16 | (uint64_t)imm << 32, 0xfull << 8};
    };
    auto ldc3 = [](uint64_t rd, uint64_t off) -> Insn {
        return {0xb82ull | G7 | rd << 16 | RZ << 24 | off << 38 | 3ull << 54, 4ull << 9};
    };
    auto tld4_c3 = [](uint64_t off_mode) -> Insn {
        return {0xb63ull | G7 | 0ull << 16 | 4ull << 24 | 6ull << 32 | 0ull << 40 | 3ull << 54 | 1ull << 61,
                RZ | 0xfull << 8 | off_mode << 12 | 7ull << 17};
    };
    Sph vh(CG_SHADER_VERTEX);
    vh.vtg_in(0), vh.vtg_pos_out();
    Stage vs = make_stage(CG_SHADER_VERTEX, vh.b, {ald(0, 0x80, 4), ast(0x70, 0, 4)});
    Sph ph(CG_SHADER_FRAGMENT);
    ph.b[0x48] |= 0xf;
    const std::vector<Insn> fscode[4] = {
        {ldc3(4, 4), ldc3(5, 8), ldc3(6, 16), ldc3(7, 20), tld4_c3(2)},        // runtime PTP
        {ldc3(4, 4), ldc3(5, 8), mov_u32(6, p0), mov_u32(7, p1), tld4_c3(2)},  // constant PTP
        {ldc3(4, 4), ldc3(5, 8), ldc3(6, 24), tld4_c3(1)},                     // runtime AOFFI
        {ldc3(4, 4), ldc3(5, 8), mov_u32(6, aoffi), tld4_c3(1)},               // constant AOFFI
    };
    const float want[5][4] = {
        {32 * 64 + 40, 32 * 64 + 23, 42 * 64 + 32, 21 * 64 + 32},
        {32 * 64 + 40, 32 * 64 + 23, 42 * 64 + 32, 21 * 64 + 32},
        {24 * 64 + 40, 24 * 64 + 41, 23 * 64 + 41, 23 * 64 + 40},
        {24 * 64 + 40, 24 * 64 + 41, 23 * 64 + 41, 23 * 64 + 40},
    };
    const char *names[5] = {"runtime_ptp", "const_ptp", "runtime_aoffi", "const_aoffi", "invalid texture id"};
    for (int k = 0; k < (bounds ? 5 : 4); k++) {
        if (k == 4) {
            const uint32_t bad_handle = 0xfffff | (1u << 20);
            memcpy(mem + UB, &bad_handle, sizeof bad_handle);
            cg_core_written(c, A(UB), sizeof bad_handle);
        }
        Stage fs = make_stage(CG_SHADER_FRAGMENT, ph.b, fscode[k == 4 ? 0 : k]);
        CgStageCode sc[2] = {{CG_STAGE_VS, vs.ctl.data(), vs.code.data(), (uint32_t)vs.code.size(), (uint32_t)vs.ctl.size()},
                             {CG_STAGE_FS, fs.ctl.data(), fs.code.data(), (uint32_t)fs.code.size(), (uint32_t)fs.ctl.size()}};
        uint32_t prog = cg_core_program(c, sc, 2);
        r.start();
        CgRecTargets *t = r.put<CgRecTargets>(CG_REC_TARGETS);
        t->ncolor = 1, t->has_color[0] = 1, t->color[0] = rt, t->color_view[0] = vw;
        CgRecClearColor *cl = r.put<CgRecClearColor>(CG_REC_CLEAR_COLOR);
        cl->slot = 0, cl->mask = 0xf;
        CgRecViewports *vp = r.put<CgRecViewports>(CG_REC_VIEWPORTS);
        vp->first = 0, vp->n = 1, vp->v[0][0] = 0, vp->v[0][1] = 0, vp->v[0][2] = 64, vp->v[0][3] = 64;
        CgRecVattr *va = r.put<CgRecVattr>(CG_REC_VATTR);
        va->first = 0, va->n = 1, va->a[0] = CgVattr{0x2e, 0, 0};
        CgRecVstream *vst = r.put<CgRecVstream>(CG_REC_VSTREAM);
        vst->first = 0, vst->n = 1, vst->stride[0] = 16;
        CgRecVbuf *vb = r.put<CgRecVbuf>(CG_REC_VBUF);
        vb->first = 0, vb->n = 1, vb->r[0] = CgRange{A(VB), sizeof vtx};
        CgRecBuf *ub = r.put<CgRecBuf>(CG_REC_UBO);
        ub->stage = CG_STAGE_FS, ub->index = 0, ub->r = CgRange{A(UB), 256};
        CgRecProgram *pr = r.put<CgRecProgram>(CG_REC_PROGRAM);
        pr->program = prog, pr->stages = 1 | 2;
        draw();
        submit(c);
        CgCoreFrameStats last;
        cg_core_stats(c, &last, nullptr);
        T_EQ_U64(last.draws_skipped, 0);
        static float px[64 * 64 * 4];
        memset(px, 0, sizeof px);
        CgRegion rg = {0, 0, 0, 64, 64, 1};
        T_CHECK(cg_core_read_image(c, &rt, &vw, &rg, (uint8_t *)px, rt.stride, sizeof px));
        const float *got = px + (32 * 64 + 32) * 4;
        int ok = 1;
        for (int ch = 0; ch < 4; ch++) ok &= got[ch] == want[k][ch];
        if (!ok)
            printf("t_core_vk: gather_offsets %s: got (%g %g %g %g), want (%g %g %g %g)\n", names[k], got[0], got[1],
                   got[2], got[3], want[k][0], want[k][1], want[k][2], want[k][3]);
        T_CHECK(ok);
    }
    printf("t_core_vk: gather_offsets: ok\n");
    cg_core_destroy(c);
}

void new_depth_zero_test() {
    CgCoreConfig cfg;
    memset(&cfg, 0, sizeof cfg);
    cfg.device = CG_DEVICE_VULKAN;
    CgCoreHost h = {nullptr, written, quiet};
    const char *why = "";
    cg::Backend *be = cg::vk_backend_new(&cfg, &h, &why);
    T_CHECK(be != nullptr);
    if (!be) return;
    cg::Vk *v = (cg::Vk *)be->self;
    be->pool_add(be->self, A(0), MEM_BYTES, CG_POOL_CPU_VISIBLE, nullptr);
    struct DS { uint64_t addr; std::vector<uint8_t> b; };
    auto ds_fn = [](void *u, const CgImage *img, uint32_t levels, const uint8_t *texels, uint64_t n) {
        DS *k = (DS *)u;
        if (img->addr == k->addr && levels == 1) k->b.assign(texels, texels + n);
    };
    const uint32_t fmts[2] = {0x34, 0x36};   // D32F, D32F_S8
    for (int f = 0; f < 2; f++) {
        CgImage d;
        memset(&d, 0, sizeof d);
        d.addr = A(IMG_OFF + (uint64_t)f * (128 << 10)), d.width = 64, d.height = 64, d.depth = 1, d.levels = 1;
        d.layers = 1, d.format = fmts[f], d.target = 1, d.tile_h = 1, d.size = 128 << 10, d.layer_size = d.size;
        cg::Img *im = cg::vk_img_get(v, &d, 1);
        T_CHECK(im != nullptr);
        if (!im) continue;
        VkCommandPool pool;
        VkCommandBuffer cb = cg::vk_once_begin(v, &pool);
        cg::vk_img_prepare(v, cb, im);
        cg::vk_once_end(v, pool, cb);
        im->gpu_written = 1, im->gpu_levels = 1;
        DS ds = {d.addr, {}};
        cg::vk_img_gpu_images(v, ds_fn, &ds, nullptr);
        const size_t want = 64 * 64 * (fmts[f] == 0x36 ? 5 : 4);   // (4 bytes of depth, 1 of stencil)
        T_EQ_U64(ds.b.size(), want);
        size_t nonzero = 0;
        for (uint8_t b : ds.b) nonzero += b != 0;
        T_EQ_U64(nonzero, 0);
    }
    be->destroy(be->self);
    printf("t_core_vk: new_depth_zero: ok\n");
}

void watch_range_report_test() {
    const char *diag = getenv("CG_DIAG_WATCH_RANGES");
    if (!diag || strcmp(diag, "1")) return;
    CgCoreConfig cfg{};
    cfg.device = CG_DEVICE_VULKAN;
    unsigned reports = 0;
    CgCoreHost host{};
    host.user = &reports;
    host.log = [](void *user, const char *line) {
        if (strstr(line, "core: watch ranges present=")) ++*static_cast<unsigned *>(user);
    };
    const char *why = "";
    CgCore *core = cg_core_create(&cfg, &host, &why);
    T_CHECK(core != nullptr);
    if (!core) return;
    for (unsigned i = 0; i < 119; ++i) cg_core_present(core, nullptr, nullptr);
    T_EQ_U64(reports, 0);
    cg_core_present(core, nullptr, nullptr);
    T_EQ_U64(reports, 1);
    for (unsigned i = 0; i < 120; ++i) cg_core_present(core, nullptr, nullptr);
    T_EQ_U64(reports, 2);
    cg_core_destroy(core);
}

// The clean-scan record of the strict import precheck is keyed on the set it was taken from, not only on the program:
// each topology set of a geometry-stage program reads its own stage's bindings. Needs no imported pool and no native
// geometry stages, so the key is checked wherever a Vulkan device builds the program.
void precheck_clean_key_test() {
    CgCoreConfig cfg{};
    cfg.device = CG_DEVICE_VULKAN, cfg.sync_pipelines = 1, cfg.geometry_emulation = 1;
    const CgCoreHost host{nullptr, nullptr, quiet};
    const char *why = nullptr;
    cg::Backend *be = cg::vk_backend_new(&cfg, &host, &why);
    if (!be) return;
    auto *v = static_cast<cg::Vk *>(be->self);
    cg::ProgramsConfig pc{};
    pc.sync = 1, pc.build = be->program_build, pc.release = be->program_release, pc.be_self = v;
    pc.emulate_geometry = v->emulate_gs;
    auto *programs = cg::programs_new(pc);
    be->set_programs(v, programs);
    Sph vh(CG_SHADER_VERTEX);
    vh.vtg_in(0), vh.vtg_pos_out();
    Stage vs = make_stage(CG_SHADER_VERTEX, vh.b, {ald(0, 0x80, 4), ast(0x70, 0, 4)});
    Sph gh(CG_SHADER_GEOMETRY);
    gh.vtg_pos_in(), gh.vtg_pos_out();
    gh.word(3, 7u << 24), gh.word(4, 3);
    std::vector<Insn> kg;
    for (uint32_t i = 0; i < 3; i++)
        kg.insert(kg.end(), {mov_int(16, i), ald(4, 0x70, 4, 16), ast(0x70, 4, 4), out(1)});
    kg.push_back(out(2));
    Stage gs = make_stage(CG_SHADER_GEOMETRY, gh.b, kg);
    Sph ph(CG_SHADER_FRAGMENT);
    ph.b[0x18] = 0x55, ph.b[0x48] |= 0xf;
    Stage fs = make_stage(CG_SHADER_FRAGMENT, ph.b, {mov_imm(0, 1.0f)});
    const CgStageCode sc[3] = {code_of(CG_STAGE_VS, vs), code_of(CG_STAGE_GS, gs), code_of(CG_STAGE_FS, fs)};
    const uint32_t id = cg::programs_add(programs, sc, 3);
    auto *p = cg::programs_get(programs, id);
    if (p && cg::programs_ready(programs, p, 1) && p->be) {
        const auto *base = static_cast<const cg::VkProg *>(p->be);
        const cg::VkProg *first = nullptr, *second = nullptr;
        for (int t = 0; t < 5 && !second; t++)
            if (const cg::VkProg *q = base->topo[t]) (first ? second : first) = q;
        T_CHECK(first && second);
        if (first && second) {
            T_CHECK(cg::vk_clean_views_reused(p, first, first, v));    // the same set: reused
            T_CHECK(!cg::vk_clean_views_reused(p, first, second, v));  // another topology of the same program
            T_CHECK(!cg::vk_clean_views_reused(p, first, base, v));    // the base set, without the geometry stage
        }
    }
    cg::programs_stop(programs), cg::programs_free(programs);
    be->destroy(v);
}

// A texture only the geometry stage samples. The base set is built without that stage, so a precheck that scans the
// base set finds no candidate and the draw samples whatever the image last held; the draw must bind and scan the
// topology set instead. Needs a device with native geometry stages (emulation moves the sampling elsewhere).
void gs_sampled_refresh_test() {
    CgCoreConfig cfg{};
    cfg.device = CG_DEVICE_VULKAN, cfg.mem_mode = CG_MEM_IMPORT, cfg.mem_no_placed = 1, cfg.sync_pipelines = 1;
    const CgCoreHost host{nullptr, nullptr, quiet};
    const char *why = nullptr;
    cg::Backend *be = cg::vk_backend_new(&cfg, &host, &why);
    T_CHECK(be);
    if (!be) return;
    auto *v = static_cast<cg::Vk *>(be->self);
    be->pool_add(v, A(0), MEM_BYTES, CG_POOL_CPU_VISIBLE, nullptr);
    if (v->pools.empty() || v->pools[0].kind != cg::POOL_IMPORTED || v->pool_sets.empty() || v->emulate_gs ||
        !v->has_geometry) {
        puts("t_core_vk: GS sampled refresh skipped (needs host import and native geometry stages)");
        be->destroy(v);
        return;
    }
    v->strict_import = v->incremental_writeback = true;
    cg::ProgramsConfig pc{};
    pc.sync = 1, pc.build = be->program_build, pc.release = be->program_release, pc.be_self = v;
    auto *programs = cg::programs_new(pc);
    be->set_programs(v, programs);

    Sph vh(CG_SHADER_VERTEX);
    vh.vtg_in(0), vh.vtg_pos_out();
    Stage vs = make_stage(CG_SHADER_VERTEX, vh.b, {ald(0, 0x80, 4), ast(0x70, 0, 4)});
    Sph gh(CG_SHADER_GEOMETRY);
    gh.vtg_pos_in(), gh.vtg_pos_out(), gh.vtg_out(0);
    gh.word(3, 7u << 24), gh.word(4, 3);
    // The geometry stage alone samples c[3][0] into R20..R23 and passes it on as the only varying.
    std::vector<Insn> kg = {tld_c3(20, 0)};
    for (uint32_t i = 0; i < 3; i++)
        kg.insert(kg.end(), {mov_int(16, i), ald(4, 0x70, 4, 16), ast(0x70, 4, 4), ast(0x80, 20, 4), out(1)});
    kg.push_back(out(2));
    Stage gs = make_stage(CG_SHADER_GEOMETRY, gh.b, kg);
    Sph ph(CG_SHADER_FRAGMENT);
    ph.b[0x18] = 0x55, ph.b[0x48] |= 0xf;
    Stage fs = make_stage(CG_SHADER_FRAGMENT, ph.b, {ipa(0, 0x80), ipa(1, 0x84), ipa(2, 0x88), ipa(3, 0x8c)});
    const CgStageCode sc[3] = {code_of(CG_STAGE_VS, vs), code_of(CG_STAGE_GS, gs), code_of(CG_STAGE_FS, fs)};
    const uint32_t prog = cg::programs_add(programs, sc, 3);
    auto *p = cg::programs_get(programs, prog);
    T_CHECK(cg::programs_ready(programs, p, 1));
    if (!p || p->emulated) {   // the program was emulated after all: nothing native to check
        puts("t_core_vk: GS sampled refresh skipped (the geometry stage was emulated)");
        cg::programs_stop(programs), cg::programs_free(programs);
        be->destroy(v);
        return;
    }

    constexpr uint32_t slot_a = 24, slot_b = 25;
    const uint64_t VB = 3 << 20, UB = (3 << 20) + 4096;
    const CgView vw = whole();
    CgImage tex_a = image(), tex_b = image(), rt = image();
    tex_a.addr = A(IMG_OFF + 20 * 65536), tex_b.addr = A(IMG_OFF + 21 * 65536);
    rt.addr = A(IMG_OFF + 22 * 65536);
    cg::Bindless bt;
    bt.set_texture(slot_a, &tex_a, &vw);
    bt.set_texture(slot_b, &tex_b, &vw);
    const auto fill = [](const CgImage &im, uint8_t r8, uint8_t g8, uint8_t b8) {
        auto *px = reinterpret_cast<uint8_t *>(uintptr_t(im.addr));
        for (uint32_t i = 0; i < 64 * 64; i++) px[i * 4] = r8, px[i * 4 + 1] = g8, px[i * 4 + 2] = b8,
                                              px[i * 4 + 3] = 255;
    };
    // Six vertices: the first three cover the target, and with adjacency input (another topology set) the geometry
    // stage still reads vertices 0, 1 and 2 of its primitive.
    const float verts[6][4] = {{-1, -1, 0, 1}, {3, -1, 0, 1}, {-1, 3, 0, 1},
                               {-1, -1, 0, 1}, {3, -1, 0, 1}, {-1, 3, 0, 1}};
    memcpy(mem + VB, verts, sizeof verts);

    // The sampled colour the draw must see, after the image was dirtied and guest RAM rewritten.
    uint64_t fence = 0;
    const auto run = [&](uint32_t slot, uint8_t r8, uint8_t g8, uint8_t b8, int prim, int count) {
        const uint32_t handle = slot;
        memcpy(mem + UB, &handle, sizeof handle);
        r.start();
        auto *tg = r.put<CgRecTargets>(CG_REC_TARGETS);
        tg->ncolor = 1, tg->has_color[0] = 1, tg->color[0] = rt, tg->color_view[0] = vw;
        auto *cl = r.put<CgRecClearColor>(CG_REC_CLEAR_COLOR);
        cl->slot = 0, cl->mask = 0xf;
        auto *vp = r.put<CgRecViewports>(CG_REC_VIEWPORTS);
        vp->n = 1, vp->v[0][2] = vp->v[0][3] = 64;
        auto *va = r.put<CgRecVattr>(CG_REC_VATTR);
        va->n = 1, va->a[0] = CgVattr{0x2e, 0, 0};
        auto *vst = r.put<CgRecVstream>(CG_REC_VSTREAM);
        vst->n = 1, vst->stride[0] = 16;
        auto *vb = r.put<CgRecVbuf>(CG_REC_VBUF);
        vb->n = 1, vb->r[0] = {A(VB), sizeof verts};
        auto *ub = r.put<CgRecBuf>(CG_REC_UBO);
        ub->stage = CG_STAGE_GS, ub->index = 0, ub->r = {A(UB), 256};
        auto *pr = r.put<CgRecProgram>(CG_REC_PROGRAM);
        pr->program = prog, pr->stages = 1 | 2 | 4;
        auto *d = r.put<CgRecDraw>(CG_REC_DRAW);
        d->prim = prim, d->count = count, d->instances = 1;
        cg::Batch batch{};
        T_EQ_U64(execute_records(be, bt, ++fence, programs, &batch, true), 0);
        T_EQ_U64(batch.draws_skipped, 0);
        uint8_t px[4]{};
        const CgRegion one{32, 32, 0, 1, 1, 1};
        T_CHECK(be->read_image(v, &rt, &vw, &one, px, 4, 4));
        const int ok = abs((int)px[0] - r8) <= 1 && abs((int)px[1] - g8) <= 1 && abs((int)px[2] - b8) <= 1;
        if (!ok)
            printf("t_core_vk: GS sampled refresh slot %u prim %d: got %d %d %d, want %d %d %d\n", slot, prim,
                   px[0], px[1], px[2], r8, g8, b8);
        T_CHECK(ok);
    };
    // Make both images known to the device, then take their bytes back to the GPU so a later CPU write dirties them.
    fill(tex_a, 255, 0, 0), fill(tex_b, 255, 0, 0);
    cg::vk_cmd_begin(v);
    static const std::vector<uint32_t> both = {slot_a, slot_b};
    cg::vk_pool_sync(v, v->cur_cb, bt, &both, false);
    T_EQ_U64(cg::vk_cmd_submit(v, ++fence, true), VK_SUCCESS);
    T_CHECK(cg::vk_mem_import_cpu(v, v->seq_submitted, cg::IMPORT_WAIT_CPU_READ));
    T_CHECK(!v->pool_img[slot_a]->dirty && !v->pool_img[slot_b]->dirty);

    // 1. Cold cache: the first draw of this program samples a dirty image from its geometry stage alone.
    cg::vk_mem_import_written(v, &v->pools[0], tex_b.addr, tex_b.size, false);
    fill(tex_b, 0, 255, 0);
    T_CHECK(v->pool_img[slot_b]->dirty != 0);
    run(slot_b, 0, 255, 0, 4, 3);

    // 2. Warm on one topology, then another: the cached clean scan belongs to the set it was taken from.
    run(slot_a, 255, 0, 0, 4, 3);
    cg::vk_mem_import_written(v, &v->pools[0], tex_b.addr, tex_b.size, false);
    fill(tex_b, 0, 0, 255);
    T_CHECK(v->pool_img[slot_b]->dirty != 0);
    run(slot_b, 0, 0, 255, 12, 6);   // triangles with adjacency: another topology, so another set

    cg::programs_stop(programs), cg::programs_free(programs);
    be->destroy(v);
}

// The strict import precheck scans the set the draw will bind: a native geometry-stage program's topology set (the
// base set has no geometry stage), and nothing it can stand behind when the draw's choice is not known yet.
void precheck_set_test() {
    cg::VkProg base{}, topo[5]{};
    for (int t = 0; t < 5; t++) base.topo[t] = &topo[t];
    cg::Program p{};
    p.be = &base;
    T_CHECK(cg::vk_precheck_set(&p, false, 4) == &base);   // no geometry stage: the base set
    T_CHECK(cg::vk_precheck_set(&p, true, -1) == &base);
    {   // without a geometry stage: a pending texel specialization or a possible stand-in leaves the set unknown
        p.texel_slots.resize(1);
        T_CHECK(cg::vk_precheck_set(&p, false, 4) == nullptr);   // graphics
        T_CHECK(cg::vk_precheck_set(&p, true, -1) == nullptr);   // compute
        p.texel_slots.clear();
        cg::VkProg pull{};
        base.pull = &pull;
        T_CHECK(cg::vk_precheck_set(&p, false, 4) == nullptr);   // the draw may bind the stand-in's set
        T_CHECK(cg::vk_precheck_set(&p, true, -1) == &base);     // (a dispatch has no stand-in)
        base.pull = nullptr;
    }
    p.st[CG_STAGE_GS].present = 1;
    for (int prim : {0, 1, 4, 10}) {   // points, lines, triangles, triangles with adjacency
        const int t = cg::gs_input(prim);
        T_CHECK(cg::vk_precheck_set(&p, false, prim) == (t >= 0 ? &topo[t] : nullptr));
    }
    T_CHECK(cg::vk_precheck_set(&p, false, 4) != &base);
    T_CHECK(cg::vk_precheck_set(&p, false, -1) == nullptr);   // no draw record: unknown
    T_CHECK(cg::vk_precheck_set(&p, true, -1) == &base);      // (a dispatch has no geometry stage)
    base.topo[cg::gs_input(4)] = nullptr;
    T_CHECK(cg::vk_precheck_set(&p, false, 4) == nullptr);    // a topology the program has no set for
    base.topo[cg::gs_input(4)] = &topo[cg::gs_input(4)];
    p.texel_slots.resize(1);                                  // a texel specialization not chosen yet
    T_CHECK(cg::vk_precheck_set(&p, false, 4) == nullptr);
    p.be = nullptr;
}

void vertex_binding_test() {
    struct Binding { VkBuffer buffer; VkDeviceSize offset, size; };
    Binding separate[CG_MAX_VERTEX] = {}, grouped[CG_MAX_VERTEX] = {}, desired[CG_MAX_VERTEX] = {};
    cg::VertexBuffers cache;
    const uint32_t masks[] = {0xffffffffu, 0u, 1u, 0x72u, 0x80000001u, 0x55555555u, 0xffffffffu};
    const bool resets[] = {false, false, false, false, false, false, true};
    const uint32_t expected_calls[] = {1, 0, 1, 2, 2, 16, 1};
    for (uint32_t step = 0; step < sizeof masks / sizeof *masks; step++) {
        if (resets[step]) {
            cache.valid = 0;
            memset(grouped, 0, sizeof grouped);
            memset(separate, 0, sizeof separate);
        }
        uint32_t changed = 0;
        for (uint32_t i = 0; i < CG_MAX_VERTEX; i++) {
            Binding &b = desired[i];
            if (!resets[step] && (masks[step] & (1u << i))) {
                switch (step % 3) {
                case 0: b.buffer = (VkBuffer)(uintptr_t)(1 + i + step * CG_MAX_VERTEX); break;
                case 1: b.offset += 4; break;
                case 2: b.size += 16; break;
                }
            }
            separate[i] = b;
            if (cache.update(i, b.buffer, b.offset, b.size)) changed |= 1u << i;
        }
        uint32_t calls = 0;
        cache.bind(changed, true, [&](uint32_t first, uint32_t count, const VkBuffer *buffers,
                                      const VkDeviceSize *offsets, const VkDeviceSize *sizes) {
            calls++;
            for (uint32_t i = 0; i < count; i++) grouped[first + i] = {buffers[i], offsets[i], sizes[i]};
        });
        T_EQ_U64(calls, expected_calls[step]);
        for (uint32_t i = 0; i < CG_MAX_VERTEX; i++) {
            T_EQ_U64((uintptr_t)grouped[i].buffer, (uintptr_t)separate[i].buffer);
            T_EQ_U64(grouped[i].offset, separate[i].offset);
            T_EQ_U64(grouped[i].size, separate[i].size);
        }
    }

    // Bridging: one call spans a single valid unchanged slot between two changed runs, and the bridged slot is sent
    // with its emitted binding; an invalid, unchanged-but-not-bridgeable or two-slot gap splits the call.
    struct Case { uint32_t valid, changed, bridge, calls; } cases[] = {
        {0x7u, 0x5u, 0x2u, 1},          // 0 and 2 change, 1 bridged
        {0x5u, 0x5u, 0x2u, 2},          // 1 never bound: not valid
        {0x7u, 0x5u, 0x0u, 2},          // 1 not in the current streams / unresolved
        {0xfu, 0x9u, 0x6u, 2},          // two-slot gap
        {0x1fu, 0x15u, 0xau, 1},        // 0, 2, 4 with 1 and 3 bridged
        {0xc0000001u, 0x80000001u, 0x40000000u, 2},   // 30 bridged into 31, 0 alone
        {0x7u, 0x7u, 0x2u, 1},          // a changed slot is never a bridge
        {0xe0000000u, 0xa0000000u, 0x40000000u, 1},   // 29 and 31 change, 30 bridged up to the last slot
    };
    for (const Case &k : cases) {
        cg::VertexBuffers vb;
        vb.valid = k.valid;
        for (uint32_t i = 0; i < CG_MAX_VERTEX; i++)
            vb.buffers[i] = (VkBuffer)(uintptr_t)(100 + i), vb.offsets[i] = 8 * i, vb.sizes[i] = 64 + i;
        uint32_t calls = 0, sent = 0;
        vb.bind(k.changed, true, [&](uint32_t first, uint32_t count, const VkBuffer *buffers,
                                     const VkDeviceSize *offsets, const VkDeviceSize *sizes) {
            calls++;
            for (uint32_t i = 0; i < count; i++) {
                const uint32_t slot = first + i;
                sent |= 1u << slot;
                T_EQ_U64((uintptr_t)buffers[i], 100 + slot);
                T_EQ_U64(offsets[i], 8 * slot);
                T_EQ_U64(sizes[i], 64 + slot);
                T_CHECK((k.changed >> slot & 1) || ((k.bridge & k.valid) >> slot & 1));
            }
        }, k.bridge);
        T_EQ_U64(calls, k.calls);
        T_CHECK((sent & k.changed) == k.changed);
        if (k.changed == 0xa0000000u) T_EQ_U64(sent, 0xe0000000u);   // one call: first 29, count 3
        uint32_t separate = 0;
        vb.bind(k.changed, false, [&](uint32_t, uint32_t, const VkBuffer *, const VkDeviceSize *,
                                      const VkDeviceSize *) { separate++; }, k.bridge);
        T_EQ_U64(separate, (uint64_t)std::popcount(k.changed));   // without grouping nothing is bridged
    }
}

}   // namespace

namespace {

struct StrictImageTest {
    CgCoreConfig cfg{};
    std::set<uint64_t> pages;
    cg::Backend *be = nullptr;
    cg::Vk *v = nullptr;
    uint64_t fence = 0;

    bool init(uint64_t addr = A(0), uint64_t size = MEM_BYTES, uint64_t written_grain = 0) {
        cfg.device = CG_DEVICE_VULKAN, cfg.mem_mode = CG_MEM_IMPORT, cfg.mem_no_placed = 1;
        const CgCoreHost host{&pages, [](void *user, uint64_t addr, uint64_t size, uint64_t *out, uint64_t max) {
            auto &marks = *static_cast<std::set<uint64_t> *>(user);
            uint64_t n = 0;
            for (auto it = marks.lower_bound(addr); it != marks.end() && *it < addr + size && n < max;)
                out[n++] = *it, it = marks.erase(it);
            return n;
        }, quiet, nullptr, nullptr, nullptr, written_grain};
        const char *why = nullptr;
        be = cg::vk_backend_new(&cfg, &host, &why);
        T_CHECK(be);
        if (!be) return false;
        v = static_cast<cg::Vk *>(be->self);
        be->pool_add(v, addr, size, CG_POOL_CPU_VISIBLE, nullptr);
        if (v->pools.empty() || v->pools[0].kind != cg::POOL_IMPORTED) {
            puts("t_core_vk: strict image ownership skipped (no host import)");
            return false;
        }
        v->strict_import = v->incremental_writeback = true;
        return true;
    }

    ~StrictImageTest() { if (be) be->destroy(v); }

    void submit() {
        T_EQ_U64(cg::vk_cmd_submit(v, ++fence, true), VK_SUCCESS);
        T_CHECK(cg::vk_mem_import_cpu(v, v->seq_submitted, cg::IMPORT_WAIT_CPU_READ));
    }

    void prepare(cg::Img *im) {
        cg::vk_cmd_begin(v);
        T_CHECK(cg::vk_img_prepare(v, v->cur_cb, im));
        submit();
    }

    void clear(cg::Img *im, uint32_t level, uint32_t layer = 0) {
        cg::vk_cmd_begin(v);
        const VkClearColorValue color{{1, 1, 1, 1}};
        const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, level, 1, layer, 1};
        cg::vkCmdClearColorImage(v->cur_cb, im->img, VK_IMAGE_LAYOUT_GENERAL, &color, 1, &range);
        cg::vk_img_gpu_wrote(v, im, level, layer, 1);
        submit();
    }

    void check_no_owners() const {
        T_EQ_U64(v->owned_subresources, 0);
        T_CHECK(v->owner_granules.empty());
        T_CHECK(std::all_of(std::begin(v->owner_bits), std::end(v->owner_bits), [](uint64_t bits) { return !bits; }));
    }
};

CgImage strict_linear_image(uint64_t addr, uint32_t width, uint32_t height, uint32_t depth = 1) {
    CgImage d = image();
    d.addr = addr, d.width = width, d.height = height, d.depth = depth, d.target = depth > 1 ? 2 : 1;
    d.stride = width * 4, d.size = d.layer_size = (uint64_t)d.stride * height * depth;
    return d;
}

uint8_t strict_image_pixel(cg::Vk *v, const CgImage &d, uint32_t level = 0, int z = 0) {
    CgView view = whole();
    view.base_level = level;
    const CgRegion region{0, 0, z, 1, 1, 1};
    uint8_t pixel[4]{};
    T_CHECK(cg::vk_img_read(v, &d, &view, &region, pixel, 4, 4));
    return pixel[0];
}

void core_read_into_owned_backing_test() {
    T_EQ_U64(cg_core_write_back(nullptr, A(IMG_OFF), 4), 1);
    CgCore *c = make(0, 0, CG_MEM_MIRROR);
    T_CHECK(c);
    if (!c) return;
    const CgView view = whole();
    const CgImage src = strict_linear_image(A(IMG_OFF), 8, 8);
    for (bool interior : {false, true}) {
        const CgImage dst = strict_linear_image(A(IMG_OFF + (interior ? 2 : 1) * 65536), 64, interior ? 48 : 2);
        const uint64_t offset = interior ? 4096 : 0;
        auto *out = (uint8_t *)(uintptr_t)(dst.addr + offset);
        memset((void *)(uintptr_t)dst.addr, 0, dst.size);
        r.start();
        for (const CgImage &d : {src, dst}) {
            auto *clear = r.put<CgRecClearImage>(CG_REC_CLEAR_IMAGE);
            clear->img = d, clear->view = view, clear->r = {0, 0, 0, (int)d.width, (int)d.height, 1};
            clear->mask = 0xf;
            clear->c.f[d.addr == src.addr ? 0 : 1] = 1;
            clear->c.f[3] = 1;
        }
        submit(c);
        T_EQ_U64(out[5], 0);
#ifndef __PROSPERO__
        const auto create_buffer = cg::vkCreateBuffer;
        cg::vkCreateBuffer = [](VkDevice, const VkBufferCreateInfo *, const VkAllocationCallbacks *, VkBuffer *) {
            return VK_ERROR_OUT_OF_HOST_MEMORY;
        };
        const int failed = cg_core_write_back(c, dst.addr + offset, 4);
        cg::vkCreateBuffer = create_buffer;
        T_EQ_U64(failed, 0);
        T_CHECK(!cg_core_fence_failed(c, 0));
#endif
        T_EQ_U64(cg_core_write_back(c, dst.addr + offset, 4), 1);
        const CgRegion pixel{0, 0, 0, 1, 1, 1};
        T_CHECK(cg_core_read_image(c, &src, &view, &pixel, out, 4, 4));
        cg_core_written(c, dst.addr + offset, 4);
        T_EQ_U64(cg_core_write_back(c, dst.addr, dst.size), 1);
        const uint8_t expected[]{255, 0, 0, 255, 0, 255, 0, 255};
        T_CHECK(!memcmp(out, expected, sizeof expected));
    }
    cg_core_destroy(c);
}

void strict_writeback_result_test() {
    StrictImageTest t;
    if (!t.init()) return;
    const CgImage d = strict_linear_image(A(IMG_OFF), 8, 8);
    auto *im = cg::vk_img_get(t.v, &d, 0);
    T_CHECK(im);
    if (!im) return;
    t.prepare(im);
    t.clear(im, 0);
    T_CHECK(cg::vk_img_write_back(t.v, d.addr, 4));
    T_CHECK(!cg::vk_img_import_has_owner(t.v, d.addr, d.size));

    // A readback in a recording pass cannot cut its writer until the pass ends.
    cg::vk_cmd_begin(t.v);
    cg::vk_mem_readback_fill(t.v, d.addr, 4, 0x32323232, t.fence + 1);
    t.v->cur_in_pass = true;
    T_EQ_U64(t.be->write_back(t.v, d.addr, 4), 0);
    T_CHECK(!cg::vk_submit_terminal(t.v));
    t.v->cur_in_pass = false;
    t.submit();
    T_EQ_U64(t.be->write_back(t.v, d.addr, 4), 1);
    T_EQ_U64(*(const uint8_t *)(uintptr_t)d.addr, 0x32);
}

void strict_writeback_mixed_pools_test() {
    constexpr uint64_t granule = 1ull << cg::Vk::WB_SHIFT;
    auto *guest = mirror_guest_memory(3 * granule);
    if (!guest) return;
    const uint64_t base = ((uint64_t)(uintptr_t)guest + granule - 1) & ~(granule - 1);
    StrictImageTest t;
    if (!t.init(base, granule)) return;
    const uint64_t layer1 = base + granule;
    t.be->pool_add(t.v, layer1, granule, CG_POOL_CPU_VISIBLE | CG_POOL_TEXTURE_ONLY | CG_POOL_NO_CPU_WRITE, nullptr);
    CgImage d = strict_linear_image(base, 64, 64);
    d.target = 4, d.layers = 2;
    d.layer_size = granule, d.size = 2 * granule;
    auto *im = cg::vk_img_get(t.v, &d, 0);
    T_CHECK(im);
    if (!im) return;
    T_CHECK(!cg::vk_img_has_writable_storage(t.v, im));
    T_CHECK(cg::vk_img_has_writable_subresource(t.v, im, 0, 0, 1));
    T_CHECK(!cg::vk_img_has_writable_subresource(t.v, im, 0, 1, 1));
    t.prepare(im);
    T_CHECK(!im->owned);
    for (int cycle = 0; cycle < 2; ++cycle) {
        t.clear(im, 0, 0);
        T_CHECK(im->owned && im->owned->size() == 1 && im->owned->front().layer == 0);
        T_CHECK(cg::vk_may_write_back(t.v, base, 1));
        T_CHECK(!cg::vk_may_write_back(t.v, layer1, 1));
        T_CHECK(cg::vk_img_write_back(t.v, base, 1));
        T_CHECK(im->owned && im->owned->empty());
        T_CHECK(!cg::vk_may_write_back(t.v, base, 1));
        T_EQ_U64(*(const uint8_t *)(uintptr_t)base, 255);
    }

    if (t.v->pool_sets.empty()) return;
    const CgImage alias = strict_linear_image(layer1, d.width, d.height);
    constexpr uint32_t slot = 9;
    cg::Bindless bt;
    const CgView view = whole();
    bt.set_texture(slot, &alias, &view);
    const std::vector<uint32_t> sampled{slot};
    cg::vk_cmd_begin(t.v);
    cg::vk_pool_sync(t.v, t.v->cur_cb, bt, &sampled);
    t.submit();
    T_CHECK(t.v->pool_img[slot] && !t.v->pool_img[slot]->dirty);

    t.clear(im, 0, 0);
    t.clear(im, 0, 1);
    T_CHECK(cg::vk_may_write_back(t.v, base, 1));
    T_CHECK(!cg::vk_may_write_back(t.v, layer1, 1));
    T_CHECK(cg::vk_img_import_has_owner(t.v, layer1, 1));
    const auto &observation = t.v->image_observations[cg::IMG_OBS_GPU];
    const uint64_t jobs = observation.jobs[2];
    cg::vk_img_observe(t.v, 1u << cg::IMG_OBS_GPU, layer1, 1);
    T_EQ_U64(observation.jobs[2], jobs + 1);
    T_EQ_U64(*(const uint8_t *)(uintptr_t)layer1, 0);

    cg::vk_cmd_begin(t.v);
    cg::vk_pool_sync(t.v, t.v->cur_cb, bt, &sampled);
    t.submit();
    T_CHECK(im->owned && im->owned->size() == 1 && im->owned->front().layer == 0);
    T_CHECK(!cg::vk_img_import_has_owner(t.v, layer1, 1));
    T_EQ_U64(*(const uint8_t *)(uintptr_t)layer1, 255);
    T_EQ_U64(strict_image_pixel(t.v, alias), 255);
    T_CHECK(cg::vk_img_write_back(t.v, base, 1));
    T_CHECK(t.v->wb_granules.empty() && !t.v->wb_any);
    t.check_no_owners();
}

void strict_writeback_gpu_only_run_test() {
    constexpr uint64_t granule = 1ull << cg::Vk::WB_SHIFT;
    constexpr uint64_t run_size = 64 << 10, run_b = 0x20000000, virt_addr = 0x8000000000ull;
    auto *guest = mirror_guest_memory(2 * granule);
    if (!guest) return;
    const uint64_t run_a = ((uint64_t)(uintptr_t)guest + granule - 1) & ~(granule - 1);
    cg::VirtMap virt{};
    StrictImageTest t;
    if (!t.init(run_a, granule)) return;
    t.be->pool_add(t.v, run_b, run_size, 0, nullptr);
    const auto *gpu_only = cg::vk_mem_find(t.v, run_b, run_size);
    T_CHECK(gpu_only && !gpu_only->cpu_visible);
    virt.pool_add(virt_addr, 2 * run_size, CG_POOL_VIRTUAL | CG_POOL_TEXTURE_ONLY);
    virt.map({virt_addr, run_a, run_size});
    virt.map({virt_addr + run_size, run_b, run_size});
    T_CHECK(cg::vk_mem_virt_map(t.v, &virt, virt_addr, 2 * run_size));
    const CgImage d = strict_linear_image(virt_addr, 4096, 8);
    auto *im = cg::vk_img_get(t.v, &d, 0);
    T_CHECK(im && im->runs && im->runs->size() == 2);
    if (!im) return;
    t.prepare(im);
    auto *bytes = reinterpret_cast<uint8_t *>(uintptr_t(run_a));
    cg::Bindless bt;
    for (bool shadowed : {false, true}) {
        if (shadowed) {
            r.start();
            *r.put<CgRecFillBuf>(CG_REC_FILL_BUF) = {run_b, run_size, 0, 0};
            execute_records(t.be, bt, ++t.fence);
            // The short shadow hides the earlier pool through the gap before the next pool.
            t.be->pool_add(t.v, run_a + 4096, 4096, 0, nullptr);
            t.be->pool_add(t.v, run_a + 12288, run_size, CG_POOL_CPU_VISIBLE | CG_POOL_TEXTURE_ONLY, nullptr);
        }
        memset(bytes, 0, run_size);
        t.clear(im, 0);
        T_CHECK(im->owned && im->owned->size() == 1 && im->owned->front().level == 0);
        T_CHECK(cg::vk_may_write_back(t.v, run_a, 1));
        T_CHECK(!cg::vk_may_write_back(t.v, run_b, 1));
        T_EQ_U64(t.v->wb_granules.size(), 1);
        T_CHECK(cg::vk_img_import_has_owner(t.v, run_b, 1));
#ifndef __PROSPERO__
        if (!shadowed && im->owned && !im->owned->empty()) {
            const auto order = im->owned->front().order;
            const auto owners = t.v->owner_granules;
            const auto wb_granule = run_a >> cg::Vk::WB_SHIFT;
            static PFN_vkCreateCommandPool create_pool;
            static unsigned setup_calls;
            create_pool = cg::vkCreateCommandPool;
            setup_calls = 0;
            cg::vkCreateCommandPool = +[](VkDevice dev, const VkCommandPoolCreateInfo *info,
                                         const VkAllocationCallbacks *alloc, VkCommandPool *pool) -> VkResult {
                // The first setup reads the image. The second writes the GPU-only run.
                if (++setup_calls == 2) return VK_ERROR_OUT_OF_HOST_MEMORY;
                return create_pool(dev, info, alloc, pool);
            };
            const bool written = cg::vk_img_write_back(t.v, run_a, 1);
            cg::vkCreateCommandPool = create_pool;
            T_CHECK(!written);
            T_EQ_U64(setup_calls, 2);
            VkResult expected = VK_ERROR_INITIALIZATION_FAILED;
            T_CHECK(t.v->submit_error.compare_exchange_strong(expected, VK_SUCCESS));
            T_CHECK(!cg::vk_submit_terminal(t.v));
            T_CHECK(im->owned && im->owned->size() == 1 && im->owned->front().order == order);
            T_EQ_U64(t.v->owned_subresources, 1);
            T_CHECK(!owners.empty() && t.v->owner_granules == owners);
            T_EQ_U64(t.v->wb_granules.size(), 1);
            T_CHECK(t.v->wb_granules.count(wb_granule) && cg::vk_may_write_back(t.v, run_a, 1));
        }
#endif
        T_CHECK(cg::vk_img_write_back(t.v, run_a, 1));
        T_CHECK(im->owned && im->owned->empty());
        T_CHECK(t.v->wb_granules.empty() && !t.v->wb_any);
        const uint64_t g = run_a >> cg::Vk::WB_SHIFT;
        T_EQ_U64(t.v->wb_bits[g / 64] >> (g % 64) & 1, 0);
        t.check_no_owners();
        T_EQ_U64(bytes[0], 255);
        T_EQ_U64(bytes[4096], shadowed ? 0 : 255);
        T_EQ_U64(bytes[8192], shadowed ? 0 : 255);
        T_EQ_U64(bytes[12288], 255);
        T_EQ_U64(bytes[run_size - 1], 255);

        if (shadowed) {
            t.be->pool_remove(t.v, run_a + 4096, 0);
            t.be->pool_remove(t.v, run_a + 12288, 0);
        }
        memset(bytes, 0, run_size);
        r.start();
        *r.put<CgRecCopyBuf>(CG_REC_COPY_BUF) = {run_b, run_a, run_size};
        execute_records(t.be, bt, ++t.fence);
        T_CHECK(cg::vk_mem_import_cpu(t.v, t.v->seq_submitted, cg::IMPORT_WAIT_CPU_READ));
        T_CHECK(std::all_of(bytes, bytes + run_size, [](uint8_t b) { return b == 255; }));
    }
}

void strict_writeback_gap_start_test() {
    constexpr uint64_t granule = 1ull << cg::Vk::WB_SHIFT, virt_addr = 0x8000000000ull;
    constexpr uint64_t page = 4096;
    auto *guest = mirror_guest_memory(3 * granule);
    if (!guest) return;
    const uint64_t base = ((uint64_t)(uintptr_t)guest + granule - 1) & ~(granule - 1);
    const uint64_t suffix = base + granule, gap = suffix - page;
    cg::VirtMap virt{};
    StrictImageTest t;
    if (!t.init(base, 2 * granule)) return;
    t.be->pool_add(t.v, gap - page, page, 0, nullptr);
    t.be->pool_add(t.v, suffix, page, CG_POOL_CPU_VISIBLE | CG_POOL_TEXTURE_ONLY, nullptr);
    T_CHECK(!cg::vk_mem_find(t.v, gap, 1));
    auto *bytes = reinterpret_cast<uint8_t *>(uintptr_t(gap));
    memset(bytes, 0x33, page);

    virt.pool_add(virt_addr, 2 * page, CG_POOL_VIRTUAL | CG_POOL_TEXTURE_ONLY);
    virt.map({virt_addr, gap, 2 * page});
    T_CHECK(cg::vk_mem_virt_map(t.v, &virt, virt_addr, 2 * page));
    constexpr uint8_t pattern = 0x5a;
    for (bool split : {true, false}) {
        const CgImage d = strict_linear_image(split ? virt_addr : gap, page / 4, 2);
        auto *im = cg::vk_img_get(t.v, &d, 0);
        T_CHECK(im && (split ? im->runs && im->runs->size() == 2 : !im->runs));
        if (!im || (split && (!im->runs || im->runs->size() != 2))) return;
        if (split) {
            const auto &prefix_run = (*im->runs)[0], &suffix_run = (*im->runs)[1];
            T_CHECK(prefix_run.offset == 0 && prefix_run.addr == gap && prefix_run.size == page);
            T_CHECK(suffix_run.offset == page && suffix_run.addr == suffix && suffix_run.size == page);
        }
        T_CHECK(!cg::vk_img_has_writable_storage(t.v, im));
        T_CHECK(cg::vk_img_has_writable_subresource(t.v, im, 0, 0, 1));
        memset(bytes + page, pattern, page);
        const CgView view = whole();
        const CgRegion region{0, 0, 0, int(d.width), int(d.height), 1};
        std::vector<uint8_t> read(2 * page);
        const auto check_texels = [&](uint8_t expected) {
            T_CHECK(std::all_of(read.begin(), read.begin() + page, [](uint8_t b) { return b == 0; }));
            T_CHECK(std::all_of(read.begin() + page, read.end(), [=](uint8_t b) { return b == expected; }));
        };
        if (split) {
            std::fill(read.begin(), read.end(), 0xff);
            T_CHECK(cg::vk_img_virtual_texels(t.v, &d, &view, &region, read.data(), page, 2 * page, false));
            check_texels(pattern);
            std::fill(read.begin(), read.end(), 0xff);
            T_CHECK(!cg::vk_img_virtual_texels(t.v, &d, &view, &region, read.data(), page, 2 * page, true));
        }
        const auto read_texels = [&](uint8_t expected, bool refresh_watch = false) {
            std::fill(read.begin(), read.end(), 0xff);
            T_CHECK(cg::vk_img_read(t.v, &d, &view, &region, read.data(), page, 2 * page, refresh_watch));
            check_texels(expected);
        };
        read_texels(pattern);
        t.prepare(im);
        T_CHECK(!im->dirty && (im->raw_hash_valid & 1));
        read_texels(pattern);
        if (!split) {
            memset(bytes + page, 0x7c, page);
            t.pages.insert(suffix);
            read_texels(0x7c, true);
            T_CHECK(t.pages.empty());
        }
        t.clear(im, 0);
        T_CHECK(im->owned && im->owned->size() == 1);
        T_CHECK(!cg::vk_may_write_back(t.v, gap, page));
        T_CHECK(cg::vk_may_write_back(t.v, suffix, page));
        T_CHECK(im->wb_tracked.size() == 1 && im->wb_tracked.front().addr == suffix &&
                im->wb_tracked.front().size == page);
        T_CHECK(cg::vk_img_write_back(t.v, suffix, page));
        T_CHECK(im->owned && im->owned->empty());
        t.check_no_owners();
        T_CHECK(t.v->wb_granules.empty() && !t.v->wb_any);
        T_CHECK(std::all_of(bytes, bytes + page, [](uint8_t b) { return b == 0x33; }));
        T_CHECK(std::all_of(bytes + page, bytes + 2 * page, [](uint8_t b) { return b == 255; }));
    }
}

void encode_split_texels_test() {
    set_env("CG_VK_ASYNC_ENCODE", "1");
    set_env("CG_VK_ASYNC_SUBMIT", "0");
    CgCoreConfig cfg{};
    cfg.device = CG_DEVICE_VULKAN, cfg.mem_mode = CG_MEM_MIRROR;
    const CgCoreHost host{nullptr, nullptr, quiet};
    const char *why = nullptr;
    auto *be = cg::vk_backend_new(&cfg, &host, &why);
    T_CHECK(be);
    if (!be) return;
    auto *v = static_cast<cg::Vk *>(be->self);
    T_CHECK(v->async_encode);
    constexpr uint64_t page = 4096;
    cg::Bindless bt;
    uint64_t fence = 0;
    for (bool shadowed : {false, true}) {
        const uint64_t offset = IMG_OFF + (shadowed ? 64 << 10 : 0);
        const CgImage src = strict_linear_image(A(offset), page / 4, 2);
        const CgImage dst = strict_linear_image(src.addr + 2 * page, src.width, src.height);
        memset(mem + offset, 0x33, page);
        memset(mem + offset + page, 0x5a, page);
        if (shadowed) be->pool_add(v, src.addr, src.size, 0, nullptr);
        be->pool_add(v, src.addr + page, page, CG_POOL_CPU_VISIBLE | CG_POOL_TEXTURE_ONLY | CG_POOL_NO_CPU_WRITE, nullptr);
        be->pool_add(v, dst.addr, dst.size, 0, nullptr);
        const auto *pool = cg::vk_mem_find(v, src.addr, src.size);
        T_CHECK(shadowed ? pool && !pool->cpu_visible : !pool);
        auto *im = cg::vk_img_get(v, &src, 0);
        T_CHECK(im && im->dirty && !im->runs);
        if (!im) break;
        const CgView view = whole();
        const CgRegion region{0, 0, 0, int(src.width), int(src.height), 1};
        for (bool clean : {false, true}) {
            r.start();
            auto *copy = r.put<CgRecCopyImage>(CG_REC_COPY_I2I);
            copy->src = src, copy->dst = dst, copy->sv = copy->dv = view;
            copy->sr = copy->dr = region;
            bool deferred = false;
            execute_records(be, bt, ++fence, nullptr, nullptr, false, VK_SUCCESS, nullptr, &deferred);
            T_CHECK(deferred == clean);
            T_CHECK(!im->dirty);
            std::vector<uint8_t> read(dst.size, 0xff);
            T_CHECK(cg::vk_img_read(v, &dst, &view, &region, read.data(), page, dst.size));
            T_CHECK(std::all_of(read.begin(), read.begin() + page, [](uint8_t b) { return b == 0; }));
            T_CHECK(std::all_of(read.begin() + page, read.end(), [](uint8_t b) { return b == 0x5a; }));
        }
    }
    be->destroy(v);
}

void astc_split_storage_cache_test(const char *cache) {
    CgCoreConfig cfg{};
    cfg.device = CG_DEVICE_VULKAN, cfg.mem_mode = CG_MEM_MIRROR, cfg.astc = 1, cfg.cache_dir = cache;
    const CgCoreHost host{nullptr, nullptr, quiet};
    const char *why = nullptr;
    auto *be = cg::vk_backend_new(&cfg, &host, &why);
    T_CHECK(be);
    if (!be) return;
    auto *v = static_cast<cg::Vk *>(be->self);
    constexpr uint64_t page = 4096;
    CgImage src = strict_linear_image(A(0), 64, 128);
    src.format = 0x79, src.size = src.layer_size = 2 * page;
    const CgImage dst = strict_linear_image(A(IMG_OFF), src.width, src.height);
    be->pool_add(v, src.addr + page, page, CG_POOL_CPU_VISIBLE | CG_POOL_TEXTURE_ONLY, nullptr);
    be->pool_add(v, dst.addr, dst.size, 0, nullptr);
    T_CHECK(!cg::vk_mem_find(v, src.addr, 1));
    constexpr uint8_t block[] = {0xfc, 0xfd, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0, 0, 0xff, 0xff, 0, 0, 0xff, 0xff};
    for (uint64_t i = page; i < src.size; i += sizeof block) memcpy(mem + i, block, sizeof block);
    astc_format_properties = cg::vkGetPhysicalDeviceFormatProperties;
    cg::vkGetPhysicalDeviceFormatProperties = force_astc_transcode;
    auto *im = cg::vk_img_get(v, &src, 0);
    cg::vkGetPhysicalDeviceFormatProperties = astc_format_properties;
    T_CHECK(im && im->astc_bw == 4 && !im->runs);
    if (im && im->astc_bw) {
        const CgView view = whole();
        const CgRegion region{0, 0, 0, int(src.width), int(src.height), 1};
        cg::Bindless bt;
        for (int pass = 0; pass < 2; ++pass) {
            memset(mem, pass ? 0x77 : 0x33, page);
            cg::vk_img_mark_written(v, src.addr + page, page, 1);
            r.start();
            auto *copy = r.put<CgRecCopyImage>(CG_REC_COPY_I2I);
            copy->src = src, copy->dst = dst, copy->sv = copy->dv = view;
            copy->sr = copy->dr = region;
            cg::Batch stats{};
            execute_records(be, bt, pass + 1, nullptr, &stats);
            T_EQ_U64(stats.astc_uploads, 1);
            T_EQ_U64(stats.astc_cache_misses, !pass);
            T_EQ_U64(stats.astc_cache_hits, pass);
            cg::vk_img_astc_poll(v, 1);
            const CgRegion suffix{0, int(src.height / 2), 0, 1, 1, 1};
            uint8_t pixel[4]{};
            T_CHECK(cg::vk_img_read(v, &dst, &view, &suffix, pixel, sizeof pixel, sizeof pixel));
            T_CHECK(pixel[0] == 0 && pixel[1] == 255 && pixel[2] == 0 && pixel[3] == 255);
        }
    }
    be->destroy(v);
}

void strict_writeback_writable_suffix_test() {
    constexpr uint64_t granule = 1ull << cg::Vk::WB_SHIFT, virt_addr = 0x8000000000ull;
    constexpr uint32_t flags = CG_POOL_CPU_VISIBLE | CG_POOL_TEXTURE_ONLY;
    auto *guest = mirror_guest_memory(5 * granule);
    if (!guest) return;
    const uint64_t base = ((uint64_t)(uintptr_t)guest + granule - 1) & ~(granule - 1);
    for (bool split : {false, true}) {
        const uint64_t prefix = base + granule, suffix = prefix + (split ? 2 : 1) * granule;
        cg::VirtMap virt{};
        StrictImageTest t;
        if (!t.init(base, 4 * granule)) return;
        t.be->pool_add(t.v, prefix, granule * (split ? 1 : 2), flags | CG_POOL_NO_CPU_WRITE, nullptr);
        t.be->pool_add(t.v, suffix, granule, flags, nullptr);
        memset((void *)(uintptr_t)prefix, 0, granule);
        auto *bytes = reinterpret_cast<uint8_t *>(uintptr_t(suffix));
        memset(bytes, 0, granule);
        virt.pool_add(virt_addr, 2 * granule, CG_POOL_VIRTUAL | CG_POOL_TEXTURE_ONLY);
        if (split) {
            virt.map({virt_addr, prefix, granule});
            virt.map({virt_addr + granule, suffix, granule});
        } else {
            virt.map({virt_addr, prefix, 2 * granule});
        }
        T_CHECK(cg::vk_mem_virt_map(t.v, &virt, virt_addr, 2 * granule));
        const CgImage d = strict_linear_image(virt_addr, 4096, 2 * granule / (4096 * 4));
        auto *im = cg::vk_img_get(t.v, &d, 0);
        T_CHECK(im && im->runs && im->runs->size() == 2);
        if (!im) return;
        t.prepare(im);
        T_CHECK(cg::vk_img_has_writable_subresource(t.v, im, 0, 0, 1));
        const auto check_hazard = [&] {
            T_CHECK(!cg::vk_may_write_back(t.v, prefix, 1));
            T_CHECK(cg::vk_may_write_back(t.v, suffix, 1));
        };
        cg::vk_img_write_back_hint(t.v, d);
        check_hazard();
        cg::vk_img_write_back_mark(t.v);
        cg::vk_img_write_back_hint_subresource(t.v, im, 0, 0, 1);
        check_hazard();
        cg::vk_img_write_back_mark(t.v);

        t.pages = {prefix, suffix};
        t.clear(im, 0);
        T_CHECK(im->owned && im->owned->size() == 1);
        T_CHECK(t.pages.size() == 1 && t.pages.count(prefix));
        check_hazard();
        T_CHECK(im->wb_tracked.size() == 1);
        if (im->wb_tracked.size() == 1) {
            T_EQ_U64(im->wb_tracked[0].addr, suffix);
            T_EQ_U64(im->wb_tracked[0].size, granule);
        }
        T_CHECK(cg::vk_img_write_back(t.v, suffix, 1));
        T_CHECK(std::all_of(bytes, bytes + granule, [](uint8_t b) { return b == 255; }));
        T_CHECK(!cg::vk_may_write_back(t.v, suffix, 1));
        t.check_no_owners();
    }
}

void non_strict_writeback_interior_shadow_test() {
    constexpr uint64_t page = 4096;
    constexpr uint32_t flags = CG_POOL_CPU_VISIBLE | CG_POOL_TEXTURE_ONLY;
    auto *bytes = static_cast<uint8_t *>(mirror_guest_memory(5 * page));
    if (!bytes) return;
    const uint64_t base = (uintptr_t)bytes;
    for (bool restricted : {false, true}) {
        StrictImageTest t;
        if (!t.init(base, restricted ? 5 * page : page)) return;
        t.v->strict_import = false;
        t.be->pool_add(t.v, base + page, 2 * page, flags | (restricted ? CG_POOL_NO_CPU_WRITE : 0), nullptr);
        t.be->pool_add(t.v, base + 3 * page, 2 * page, flags, nullptr);
        const CgImage d = strict_linear_image(base, 1600, 3);
        auto *im = cg::vk_img_get(t.v, &d, 0);
        T_CHECK(im);
        if (!im) return;
        memset(bytes, 0x32, d.size);
        t.prepare(im);
        t.clear(im, 0);
        T_CHECK(im->wb_stale);

        plat_mark_host_enable(PLAT_WIN_DEFAULT_SPAN);
        plat_mirror_enable(1);
        T_CHECK(plat_mirror_gpu_write(base, 5 * page));
        for (uint64_t offset : std::array<uint64_t, 3>{0, page + 1, 3 * page + 1}) {
            const int token = plat_mirror_native_begin(bytes + offset, 1);
            T_CHECK(token);
            bytes[offset] = 0x73;
            plat_mirror_native_end(token, bytes + offset, 1);
        }
        T_CHECK(cg::vk_img_write_back(t.v, base, 1));
        T_CHECK(!im->wb_stale);
        T_EQ_U64(bytes[0], 0x73);
        T_EQ_U64(bytes[1], 255);
        T_EQ_U64(bytes[page + 1], 0x73);
        T_EQ_U64(bytes[page], restricted ? 0x32 : 255);
        T_EQ_U64(bytes[3 * page - 1], restricted ? 0x32 : 255);
        T_EQ_U64(bytes[3 * page], 255);
        T_EQ_U64(bytes[3 * page + 1], 0x73);
        T_EQ_U64(bytes[d.size - 1], 255);
        plat_mirror_forget(base, 5 * page);
        plat_mirror_enable(0);
    }
}

void virtual_texels_gpu_only_shadow_test() {
    constexpr uint64_t size = 64 << 10, virt_addr = 0x8000000000ull;
    auto *bytes = static_cast<uint8_t *>(mirror_guest_memory(size));
    if (!bytes) return;
    const uint64_t base = (uintptr_t)bytes;
    cg::VirtMap virt{};
    StrictImageTest t;
    if (!t.init(base, size)) return;
    t.be->pool_add(t.v, base + size / 2, size / 2, 0, nullptr);
    virt.pool_add(virt_addr, size, CG_POOL_VIRTUAL | CG_POOL_TEXTURE_ONLY);
    virt.map({virt_addr, base, size});
    T_CHECK(cg::vk_mem_virt_map(t.v, &virt, virt_addr, size));
    const CgImage d = strict_linear_image(virt_addr, 4096, 4);
    const CgView view = whole();
    const CgRegion region{0, 0, 0, (int)d.width, (int)d.height, 1};
    std::vector<uint8_t> texels(size, 0x73);
    T_CHECK(!cg::vk_img_virtual_texels(t.v, &d, &view, &region, texels.data(), d.stride, size, true));
    T_CHECK(std::all_of(bytes, bytes + size, [](uint8_t b) { return b == 0; }));
    memset(bytes, 0x5a, size / 2);
    memset(bytes + size / 2, 0x33, size / 2);
    T_CHECK(cg::vk_img_virtual_texels(t.v, &d, &view, &region, texels.data(), d.stride, size, false));
    T_CHECK(std::all_of(texels.begin(), texels.begin() + size / 2, [](uint8_t b) { return b == 0x5a; }));
    T_CHECK(std::all_of(texels.begin() + size / 2, texels.end(), [](uint8_t b) { return b == 0; }));
    const CgRegion gpu_only{0, 2, 0, int(d.width), 2, 1};
    T_CHECK(!cg::vk_img_virtual_texels(t.v, &d, &view, &gpu_only, texels.data(), d.stride, size / 2, false));
}

void strict_writeback_subresources_test() {
    constexpr uint64_t granule = 1ull << cg::Vk::WB_SHIFT;
    auto *guest = mirror_guest_memory(MEM_BYTES + granule);
    if (!guest) return;
    const uint64_t base = ((uint64_t)(uintptr_t)guest + granule - 1) & ~(granule - 1);
    StrictImageTest t;
    if (!t.init(base)) return;
    CgImage d = image();
    d.addr = base, d.width = d.height = 512, d.levels = d.layers = 2;
    d.target = 4, d.linear = 0, d.stride = 0;
    d.layer_size = MEM_BYTES / d.layers, d.size = MEM_BYTES;
    auto *im = cg::vk_img_get(t.v, &d, 0);
    T_CHECK(im);
    if (!im) return;
    cg::LevelLayout mip1;
    const bool have_layout = cg::img_level_layout(im, 1, &mip1);
    T_CHECK(have_layout);
    if (!have_layout) return;
    const uint64_t mip0_layer1 = base + d.layer_size;
    const uint64_t mip1_layer0 = base + mip1.offset, mip1_layer1 = mip0_layer1 + mip1.offset;
    const auto marked = [&](uint64_t addr) { return cg::vk_may_write_back(t.v, addr, 1); };
    const auto no_marks = [&] {
        t.check_no_owners();
        T_CHECK(!im->wb_stale && !im->wb_indexed);
        T_CHECK(t.v->wb_granules.empty() && t.v->wb_hinted_granules.empty());
        T_EQ_U64(t.v->wb_any, 0);
        for (uint64_t a = base; a < base + d.size; a += granule) {
            const uint64_t g = a >> cg::Vk::WB_SHIFT;
            T_EQ_U64(t.v->wb_bits[g / 64] >> (g % 64) & 1, 0);
        }
    };
    const auto hint = [&] { cg::vk_img_write_back_hint_subresource(t.v, im, 1, 1, 1); };
    hint();
    T_CHECK(marked(mip1_layer1));
    T_CHECK(!marked(base) && !marked(mip1_layer0) && !marked(mip0_layer1));
    T_CHECK(!im->wb_stale);
    cg::vk_img_write_back_mark(t.v);
    no_marks();

    t.prepare(im);
    t.clear(im, 0);
    T_CHECK(marked(base));
    T_CHECK(!marked(mip1_layer0) && !marked(mip0_layer1) && !marked(mip1_layer1));
    hint();
    cg::vk_img_write_back_mark(t.v);
    T_CHECK(marked(base) && !marked(mip1_layer1));
    hint();
    t.clear(im, 1, 1);
    cg::vk_img_write_back_mark(t.v);
    T_CHECK(marked(base) && marked(mip1_layer1));
    T_CHECK(!marked(mip1_layer0) && !marked(mip0_layer1));

    T_CHECK(cg::vk_img_write_back(t.v, base, 1));
    T_CHECK(!marked(base) && marked(mip1_layer1) && im->wb_stale);
    T_EQ_U64(t.v->owned_subresources, 1);
    T_EQ_U64(*(const uint8_t *)(uintptr_t)base, 255);
    T_CHECK(cg::vk_img_write_back(t.v, mip1_layer1, 1));
    T_EQ_U64(*(const uint8_t *)(uintptr_t)mip1_layer1, 255);
    T_EQ_U64(t.v->owned_subresources, 0);
    no_marks();

    t.v->incremental_writeback = false;
    t.clear(im, 1, 1);
    T_EQ_U64(t.v->wb_any, 1);
    T_CHECK(marked(mip1_layer1));
    T_CHECK(cg::vk_img_import_has_owner(t.v, mip1_layer1, 1));
    T_CHECK(!marked(base));
    const std::vector<uint64_t> before(std::begin(t.v->wb_bits), std::end(t.v->wb_bits));
    cg::vk_img_write_back_mark(t.v);
    T_EQ_U64(t.v->wb_any, 1);
    T_CHECK(std::equal(before.begin(), before.end(), std::begin(t.v->wb_bits)));
    T_CHECK(marked(mip1_layer1));
    T_CHECK(!marked(base) && !marked(mip1_layer0) && !marked(mip0_layer1));
    T_CHECK(cg::vk_img_write_back(t.v, mip1_layer1, 1));
    cg::vk_img_write_back_mark(t.v);
    no_marks();
    t.v->incremental_writeback = true;

    t.clear(im, 1, 1);
    const std::vector<uint8_t> restored((size_t)mip1.row_bytes * mip1.h * d.layers, 0);
    T_CHECK(cg::vk_img_restore(t.v, &d, 1u << 1, restored.data(), restored.size()));
    T_EQ_U64(t.v->owned_subresources, 0);
    T_CHECK(im->owned && im->owned->empty());
    no_marks();

    t.clear(im, 1, 1);
    T_CHECK(marked(mip1_layer1) && t.v->owned_subresources == 1);
    std::vector<cg::Img *> retired;
    cg::vk_img_purge_range(t.v, d.addr, d.size, &retired);
    T_EQ_U64(retired.size(), 1);
    T_EQ_U64(t.v->owned_subresources, 0);
    no_marks();
    for (auto *image : retired) cg::vk_img_destroy(t.v, image);
}

void strict_attachment_load_drain_test(bool partial_clear) {
    StrictImageTest t;
    if (!t.init()) return;
    const CgImage d = strict_linear_image(A(IMG_OFF), 64, partial_clear ? 64 : 16);
    const CgImage small = strict_linear_image(A(IMG_OFF + 65536), 32, 32);
    const int preserved_x = partial_clear ? 32 : 1;
    auto *bytes = (uint8_t *)(uintptr_t)d.addr;
    memset(bytes, 0, d.size);
    auto *im = cg::vk_img_get(t.v, &d, 1);
    T_CHECK(im);
    if (!im) return;
    t.prepare(im);
    T_CHECK(!im->dirty && !im->wb_stale && !im->owned);
    if (partial_clear) {
        // Image creation itself drains CPU copies, so prepare both attachments before admitting one.
        memset((void *)(uintptr_t)small.addr, 0, small.size);
        auto *other = cg::vk_img_get(t.v, &small, 1);
        T_CHECK(other);
        if (!other) return;
        t.prepare(other);
    }

    // Initialize the encoder's fallback image before the test copy enters its epoch.
    cg::Bindless bt;
    cg::Batch warmup{};
    r.start();
    T_EQ_U64(execute_records(t.be, bt, ++t.fence, nullptr, &warmup), 0);

    r.start();
    const CgView view = whole();
    auto *target = r.put<CgRecTargets>(CG_REC_TARGETS);
    target->ncolor = 1, target->has_color[0] = 1, target->color[0] = d, target->color_view[0] = view;
    if (partial_clear) {
        target->ncolor = 2, target->has_color[1] = 1;
        target->color[1] = small;
        target->color_view[1] = view;
    }
    auto *scissor = r.put<CgRecScissors>(CG_REC_SCISSORS);
    scissor->n = 1, scissor->r[0][2] = partial_clear ? d.width : 1, scissor->r[0][3] = partial_clear ? d.height : 1;
    auto *clear = r.put<CgRecClearColor>(CG_REC_CLEAR_COLOR);
    clear->mask = 0xf, clear->c.f[0] = clear->c.f[3] = 1;

    cg_rec_end(&r.w);
    const void *recs[] = {r.buf};
    const size_t sizes[] = {r.w.used};
    cg::BuildEnv env{};
    env.bt = &bt, env.no_hoist = 1, env.no_clear_fold = 1;
    cg::BuildState state;
    cg::Schedule schedule;
    cg::build_passes(env, &state, recs, sizes, 1, &schedule);
    T_EQ_U64(schedule.passes.size(), 1);
    if (schedule.passes.size() != 1) return;
    T_EQ_U64(schedule.passes[0].load[0], partial_clear ? cg::LOAD_CLEAR : cg::LOAD_LOAD);
    if (partial_clear) {
        T_EQ_U64(schedule.passes[0].w, 32);
        T_EQ_U64(schedule.passes[0].h, 32);
    }

    // Hold a CPU copy in the previous epoch until the attachment publishes its hazard.
    const uint64_t epoch = cg::vk_mem_import_begin(t.v);
    std::atomic<bool> finished{false};
    std::thread cpu([&] {
        while (t.v->import_epoch.load() == epoch && !finished.load()) plat_yield();
        if (!finished.load()) {
            memset(bytes + preserved_x * 4, 0x65, 4);
            t.pages.insert(d.addr);
        }
        cg::vk_mem_import_end(t.v, epoch);
    });
    cg::Batch batch{};
    batch.s = &schedule, batch.bt = &bt, batch.fence = ++t.fence, batch.sync = 1;
    if (t.be->execute(t.v, batch)) t.be->drain_encode(t.v);
    T_EQ_U64(cg::vk_wait(t.v, t.fence, "test_attachment_load_drain"), VK_SUCCESS);
    T_EQ_U64(batch.draws_skipped, 0);
    finished = true;
    cpu.join();
    T_CHECK(t.pages.empty() && cg::vk_img_owns_all(im, 0, 0, 1));
    uint8_t pixels[8]{};
    const CgRegion pair{preserved_x - 1, 0, 0, 2, 1, 1};
    T_CHECK(cg::vk_img_read(t.v, &d, &view, &pair, pixels, sizeof pixels, sizeof pixels));
    const uint8_t expected[]{255, 0, 0, 255, 0x65, 0x65, 0x65, 0x65};
    T_CHECK(!memcmp(pixels, expected, sizeof pixels));
}

void strict_pre_own_dirty_mark_test() {
    StrictImageTest t;
    if (!t.init()) return;
    for (uint32_t depth : {1u, 4u}) {
        // The first page is fully within the new owner. Its last page is shared.
        const CgImage d = strict_linear_image(A(IMG_OFF + depth * 65536), 64, 17, depth);
        const uint64_t shared = (d.addr + d.size) & ~4095ull;
        const CgImage neighbor = strict_linear_image(d.addr + d.size, 4, 4);
        memset((void *)(uintptr_t)d.addr, 0, d.size);
        memset((void *)(uintptr_t)neighbor.addr, 0, neighbor.size);
        auto *other = cg::vk_img_get(t.v, &neighbor, 0);
        T_CHECK(other);
        if (!other) return;
        t.prepare(other);

        memset((void *)(uintptr_t)neighbor.addr, 0x51, neighbor.size);
        t.pages = {d.addr, shared};
        auto *im = cg::vk_img_get(t.v, &d, 0);
        T_CHECK(im && t.pages.empty() && other->dirty);
        if (!im) return;
        t.prepare(other);
        t.prepare(im);

        memset((void *)(uintptr_t)neighbor.addr, 0x72, neighbor.size);
        t.pages = {d.addr, shared};
        t.clear(im, 0);
        T_CHECK(t.pages.empty() && other->dirty);
        T_CHECK(cg::vk_mem_upload(t.v, VK_NULL_HANDLE));
        T_CHECK(im->owned && im->owned->size() == 1 && !im->owned->front().changed);
        T_EQ_U64(strict_image_pixel(t.v, d, 0, depth - 1), 255);
        T_CHECK(*(uint8_t *)(uintptr_t)d.addr == 0);
        t.prepare(other);
        T_EQ_U64(strict_image_pixel(t.v, neighbor), 0x72);
    }
}

void strict_shared_page_cpu_mark_test() {
    StrictImageTest t;
    if (!t.init()) return;
    cg::Vk *v = t.v;
    const uint64_t page = A(IMG_OFF);
    CgImage small = strict_linear_image(page, 1, 1);
    small.linear = 0, small.format = 0x2e, small.size = small.layer_size = 512;   // RGBA32F
    const CgImage neighbor = strict_linear_image(page + small.size, 4, 4);
    memset((void *)(uintptr_t)page, 0, 4096);
    auto *im = cg::vk_img_get(v, &small, 0);
    auto *other = cg::vk_img_get(v, &neighbor, 0);
    T_CHECK(im && other);
    if (!im || !other) return;
    t.prepare(im);
    t.prepare(other);
    t.clear(im, 0);
    memset((void *)(uintptr_t)neighbor.addr, 0x67, neighbor.size);
    t.pages.insert(page);
    cg::vk_mem_collect_image_marks(v, neighbor.addr, neighbor.size);
    T_CHECK(other->dirty && !im->dirty && !v->import_merge_pending);
    T_CHECK(im->owned && im->owned->size() == 1 && !im->owned->front().changed);
    T_CHECK(cg::vk_mem_upload(v, VK_NULL_HANDLE));
    t.prepare(other);
    T_EQ_U64(strict_image_pixel(v, neighbor), 0x67);

    const CgView view = whole();
    const CgRegion pixel{0, 0, 0, 1, 1, 1};
    float rgba[4]{};
    T_CHECK(cg::vk_img_read(v, &small, &view, &pixel, (uint8_t *)rgba, sizeof rgba, sizeof rgba));
    T_CHECK(rgba[0] == 1 && rgba[3] == 1);

    // Flush and texel-span notifications can cover bytes the CPU did not write.
    for (bool texels : {false, true}) {
        t.clear(im, 0);
        const float red = 0.25f;
        memcpy((void *)(uintptr_t)page, &red, sizeof red);
        if (texels) v->host_texels.push_back({page, small.size});
        else t.be->written(v, page, small.size, false);
        T_CHECK(cg::vk_mem_upload(v, VK_NULL_HANDLE));
        T_CHECK(im->owned && im->owned->size() == 1 && !im->owned->front().changed);
        T_CHECK(!v->import_merge_pending);
        T_CHECK(cg::vk_img_read(v, &small, &view, &pixel, (uint8_t *)rgba, sizeof rgba, sizeof rgba));
        T_CHECK(rgba[0] == 1 && rgba[1] == 1 && rgba[2] == 1 && rgba[3] == 1);
    }

    // Exact buffer writes merge only the bytes supplied by the writer.
    for (auto cause : {cg::TEX_GPU_WRITE, cg::TEX_CPU_MARK}) {
        t.clear(im, 0);
        const float red = 0.25f;
        memcpy((void *)(uintptr_t)page, &red, sizeof red);
        T_CHECK(cg::vk_img_mark_storage(v, page, sizeof red, cause, nullptr, false));
        T_CHECK(im->owned && !im->owned->empty() && im->owned->front().changed);
        if (im->owned && !im->owned->empty()) {
            const auto &changed = im->owned->front().changed;
            T_CHECK(changed && changed->size() == 1 && changed->front().addr == page &&
                    changed->front().size == sizeof red);
        }
        T_CHECK(cg::vk_mem_upload(v, VK_NULL_HANDLE));
        T_CHECK(im->owned && im->owned->empty() && !v->import_merge_pending);
        memcpy(rgba, (void *)(uintptr_t)page, sizeof rgba);
        T_CHECK(rgba[0] == red && rgba[1] == 1 && rgba[2] == 1 && rgba[3] == 1);
    }

    CgImage mips = strict_linear_image(page + 65536, 16, 16);
    mips.linear = 0, mips.levels = 3;
    cg::LevelLayout top{}, tail{};
    T_CHECK(cg::level_layout(&mips, 0, &top) && cg::level_layout(&mips, 2, &tail));
    mips.size = mips.layer_size = tail.offset + tail.size;
    T_CHECK(mips.size <= 4096);
    memset((void *)(uintptr_t)mips.addr, 0, mips.size);
    auto *mip_im = cg::vk_img_get(v, &mips, 0);
    T_CHECK(mip_im);
    if (!mip_im) return;
    t.prepare(mip_im);
    t.clear(mip_im, 1);
    t.clear(mip_im, 2);
    memset((void *)(uintptr_t)mips.addr, 0x49, top.size);
    t.pages.insert(mips.addr);
    T_CHECK(cg::vk_mem_upload(v, VK_NULL_HANDLE));
    T_EQ_U64(mip_im->dirty_levels, 1);
    T_CHECK(mip_im->owned && mip_im->owned->size() == 2);
    t.prepare(mip_im);
    T_EQ_U64(strict_image_pixel(v, mips), 0x49);
    T_EQ_U64(strict_image_pixel(v, mips, 1), 255);
    T_EQ_U64(strict_image_pixel(v, mips, 2), 255);

    for (uint64_t offset : {0u, 512u}) {
        const uint64_t base = page + (offset ? 3 : 2) * 65536;
        const CgImage large = strict_linear_image(base + offset, 64, 48);
        auto *bytes = (uint8_t *)(uintptr_t)large.addr;
        memset(bytes, 0, large.size);
        auto *owner = cg::vk_img_get(v, &large, 0);
        T_CHECK(owner);
        if (!owner) return;
        t.prepare(owner);
        t.clear(owner, 0);
        if (offset) {
            t.pages.insert(base);
            cg::vk_mem_collect_image_marks(v, large.addr, large.size);
            T_CHECK(!v->import_merge_pending && owner->owned && !owner->owned->empty() &&
                    !owner->owned->front().changed);
        }
        memset((void *)(uintptr_t)(base + 4096), 0x83, 4096);
        t.pages.insert(base + 4096);
        cg::vk_mem_collect_image_marks(v, large.addr, large.size);
        T_CHECK(v->import_merge_pending && owner->owned && owner->owned->size() == 1);
        if (owner->owned && !owner->owned->empty()) {
            const auto &changed = owner->owned->front().changed;
            T_CHECK(changed && changed->size() == 1 && changed->front().addr == base + 4096 &&
                    changed->front().size == 4096);
        }
        T_CHECK(cg::vk_mem_upload(v, VK_NULL_HANDLE));
        T_CHECK(!v->import_merge_pending && owner->owned && owner->owned->empty());
        const uint8_t *start = bytes, *interior = start + 4096 - offset;
        T_CHECK(std::all_of(start, interior, [](uint8_t b) { return b == 0xff; }));
        T_CHECK(std::all_of(interior, interior + 4096, [](uint8_t b) { return b == 0x83; }));
        T_CHECK(std::all_of(interior + 4096, start + large.size, [](uint8_t b) { return b == 0xff; }));
    }
}

void strict_unaligned_boundary_overwrite_test() {
    StrictImageTest t;
    if (!t.init()) return;
    cg::Vk *v = t.v;
    const uint64_t base = A(IMG_OFF) + 4 * 65536;

    // 1. Unaligned owned subresource (partial head + full interior + partial tail) reused on CPU.
    const CgImage unaligned = strict_linear_image(base + 512, 64, 48);   // 12288 bytes: [base+512, base+12800)
    auto *bytes = (uint8_t *)(uintptr_t)unaligned.addr;
    memset(bytes, 0, unaligned.size);
    auto *owner = cg::vk_img_get(v, &unaligned, 0);
    T_CHECK(owner);
    if (!owner) return;
    t.prepare(owner);
    t.clear(owner, 0);   // GPU owns 0xff everywhere; guest backing is still 0x00.

    // CPU overwrites the entire unaligned footprint with live buffer data (including boundary slices).
    for (uint64_t i = 0; i < unaligned.size; ++i) bytes[i] = (uint8_t)((i * 37 + 11) & 0xff);
    for (uint64_t p = base; p < base + 16384; p += 4096) t.pages.insert(p);
    T_CHECK(cg::vk_mem_upload(v, VK_NULL_HANDLE));
    T_CHECK(!v->import_merge_pending && owner->owned && owner->owned->empty());
    for (uint64_t i = 0; i < unaligned.size; ++i)
        T_EQ_U64(bytes[i], (uint8_t)((i * 37 + 11) & 0xff));

    // 2. Contiguous zero-over-zero CPU overwrite across head + interior + tail preserves zeros.
    memset(bytes, 0, unaligned.size);
    t.clear(owner, 0);   // GPU owns 0xff again while backing is 0x00.
    memset(bytes, 0, unaligned.size);
    for (uint64_t p = base; p < base + 16384; p += 4096) t.pages.insert(p);
    T_CHECK(cg::vk_mem_upload(v, VK_NULL_HANDLE));
    T_CHECK(!v->import_merge_pending && owner->owned && owner->owned->empty());
    T_CHECK(std::all_of(bytes, bytes + unaligned.size, [](uint8_t b) { return b == 0; }));

    // 3. Unaligned 4 KiB subresource spanning 2 partial pages (zero interior pages) reused on CPU.
    const uint64_t base2 = base + 65536;
    const CgImage two_half = strict_linear_image(base2 + 512, 64, 16);   // 4096 bytes: [base2+512, base2+4608)
    auto *b2 = (uint8_t *)(uintptr_t)two_half.addr;
    memset(b2, 0, two_half.size);
    auto *im2 = cg::vk_img_get(v, &two_half, 0);
    T_CHECK(im2);
    if (!im2) return;
    t.prepare(im2);
    t.clear(im2, 0);
    memset(b2, 0x5a, two_half.size);
    t.pages.insert(base2);
    t.pages.insert(base2 + 4096);
    T_CHECK(cg::vk_img_import_seed(v, {{two_half.addr, two_half.size}}));
    T_CHECK(im2->owned && im2->owned->empty());
    T_CHECK(std::all_of(b2, b2 + two_half.size, [](uint8_t b) { return b == 0x5a; }));

    // 4. Sub-4KiB owned subresource inside a single page overwritten on CPU (not neighbor).
    const uint64_t base3 = base2 + 65536;
    const CgImage small = strict_linear_image(base3 + 512, 16, 8);   // 512 bytes: [base3+512, base3+1024)
    auto *b3 = (uint8_t *)(uintptr_t)small.addr;
    memset(b3, 0, small.size);
    auto *im3 = cg::vk_img_get(v, &small, 0);
    T_CHECK(im3);
    if (!im3) return;
    t.prepare(im3);
    t.clear(im3, 0);
    memset(b3, 0x3c, small.size);
    t.pages.insert(base3);
    T_CHECK(cg::vk_img_import_seed(v, {{small.addr, small.size}}));
    T_CHECK(im3->owned && im3->owned->empty());
    T_CHECK(std::all_of(b3, b3 + small.size, [](uint8_t b) { return b == 0x3c; }));
}

void strict_host_grain_boundary_test() {
    StrictImageTest t;
    if (!t.init(A(0), MEM_BYTES, 16384)) return;
    cg::Vk *v = t.v;
    const uint64_t base = (A(IMG_OFF) + 6 * 65536) & ~16383ull;

    // 1. Live 4 KiB-aligned texture inside a 16 KiB host watch unit must survive a neighbor fault.
    const CgImage inside = strict_linear_image(base + 4096, 64, 32);   // 8 KiB: [base+4K, base+12K)
    auto *bytes = (uint8_t *)(uintptr_t)inside.addr;
    memset((void *)(uintptr_t)base, 0, 16384);
    auto *owner = cg::vk_img_get(v, &inside, 0);
    T_CHECK(owner);
    if (!owner) return;
    t.prepare(owner);
    t.clear(owner, 0);   // GPU owns 0xff; neighbor at [base, base+4K) writes and faults the 16 KiB page.
    memset((void *)(uintptr_t)base, 0x2a, 4096);
    for (uint64_t p = base; p < base + 16384; p += 4096) t.pages.insert(p);
    cg::vk_mem_collect_image_marks(v, base, 16384);
    T_CHECK(!v->import_merge_pending && owner->owned && owner->owned->size() == 1 && !owner->owned->front().changed);
    T_EQ_U64(strict_image_pixel(v, inside), 0xff);

    // CPU reusing the same 8 KiB range changes its bytes and preserves them across upload.
    memset(bytes, 0x7d, inside.size);
    for (uint64_t p = base; p < base + 16384; p += 4096) t.pages.insert(p);
    T_CHECK(cg::vk_mem_upload(v, VK_NULL_HANDLE));
    T_CHECK(!v->import_merge_pending && owner->owned && owner->owned->empty());
    T_CHECK(std::all_of(bytes, bytes + inside.size, [](uint8_t b) { return b == 0x7d; }));

    // 2. 32 KiB texture spanning head [4K, 16K), interior [16K, 32K), tail [32K, 36K) under 16 KiB grain.
    const uint64_t base2 = base + 65536;
    const CgImage span = strict_linear_image(base2 + 4096, 64, 128);   // 32 KiB: [base2+4K, base2+36K)
    auto *b2 = (uint8_t *)(uintptr_t)span.addr;
    memset((void *)(uintptr_t)base2, 0, 49152);
    auto *im2 = cg::vk_img_get(v, &span, 0);
    T_CHECK(im2);
    if (!im2) return;
    t.prepare(im2);
    t.clear(im2, 0);
    // Neighbor write faults only the first 16 KiB page [0, 16K) -> head [4K, 16K) stays untouched.
    memset((void *)(uintptr_t)base2, 0x4b, 4096);
    for (uint64_t p = base2; p < base2 + 16384; p += 4096) t.pages.insert(p);
    cg::vk_mem_collect_image_marks(v, base2, 49152);
    T_CHECK(!v->import_merge_pending && im2->owned && im2->owned->size() == 1 && !im2->owned->front().changed);
    // Contiguous zero-over-zero CPU overwrite across all three 16 KiB host pages preserves zeros everywhere.
    memset(b2, 0, span.size);
    for (uint64_t p = base2; p < base2 + 49152; p += 4096) t.pages.insert(p);
    T_CHECK(cg::vk_mem_upload(v, VK_NULL_HANDLE));
    T_CHECK(!v->import_merge_pending && im2->owned && im2->owned->empty());
    T_CHECK(std::all_of(b2, b2 + span.size, [](uint8_t b) { return b == 0; }));
}

void strict_image_range_limits_test() {
    StrictImageTest t;
    if (!t.init()) return;
    const uint64_t last_page = UINT64_MAX & ~4095ull;
    t.pages = {last_page - 4096, last_page};
    cg::vk_mem_collect_image_marks(t.v, last_page - 8192, 16384);
    T_EQ_U64(t.pages.size(), 2);
    cg::vk_mem_collect_image_marks(t.v, last_page - (2 << 20), (2 << 20) + 64);
    T_CHECK(t.pages.empty());

    const CgImage d = strict_linear_image(A(IMG_OFF), 8, 8);
    auto *im = cg::vk_img_get(t.v, &d, 0);
    T_CHECK(im);
    if (!im) return;
    t.prepare(im);
    t.clear(im, 0);
    const uint64_t high = cg::Vk::WB_LIMIT;
    // Move the indexed image above the bitmap limit to test the owner lookup.
    im->d.addr = high;
    ++t.v->imgs_gen;
    T_CHECK(!cg::vk_may_write_back(t.v, high, d.size));
    T_CHECK(cg::vk_img_import_has_owner(t.v, high, d.size));
    T_CHECK(!cg::vk_img_import_has_owner(t.v, high, UINT64_MAX));
    im->d.addr = d.addr;
    ++t.v->imgs_gen;
}

#if !defined(_WIN32) && !defined(__PROSPERO__)
void strict_writeback_above_bitmap_test() {
    constexpr uint64_t alignment = 64 << 10;
    constexpr size_t mapped_bytes = 3 * alignment;
    // The platform reservation API is limited to the guest window.
    void *mapped = mmap((void *)(uintptr_t)cg::Vk::WB_LIMIT, mapped_bytes, PROT_READ | PROT_WRITE,
                        MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    T_CHECK(mapped != MAP_FAILED);
    if (mapped == MAP_FAILED) return;
    const std::unique_ptr<void, decltype([](void *p) { munmap(p, mapped_bytes); })> mapping(mapped);
    const uint64_t base = ((uint64_t)(uintptr_t)mapped + alignment - 1) & ~(alignment - 1);
    T_CHECK(base >= cg::Vk::WB_LIMIT);
    if (base < cg::Vk::WB_LIMIT) return;

    StrictImageTest t;
    if (!t.init(base, 2 * alignment)) return;
    const CgImage d = strict_linear_image(base + alignment, 8, 8);
    auto *im = cg::vk_img_get(t.v, &d, 0);
    T_CHECK(im);
    if (!im) return;
    t.prepare(im);
    T_CHECK(!im->owned);
    T_CHECK(cg::vk_img_has_writable_subresource(t.v, im, 0, 0, 1));
    for (int cycle = 0; cycle < 2; ++cycle) {
        t.clear(im, 0);
        T_CHECK(cg::vk_img_owns_all(im, 0, 0, 1));
        T_CHECK(t.v->wb_any == 0 && t.v->wb_granules.empty());
        T_CHECK(cg::vk_img_write_back(t.v, d.addr, d.size));
        T_CHECK(im->owned && im->owned->empty());
    }
    t.be->pool_add(t.v, d.addr, alignment, CG_POOL_CPU_VISIBLE | CG_POOL_TEXTURE_ONLY | CG_POOL_NO_CPU_WRITE, nullptr);
    T_CHECK(!cg::vk_img_has_writable_subresource(t.v, im, 0, 0, 1));
}
#endif

void strict_partial_copy_drain_test(bool image_source) {
    StrictImageTest t;
    if (!t.init()) return;
    const CgImage source = strict_linear_image(A(IMG_OFF), 8, 8);
    const CgImage d = strict_linear_image(source.addr + (image_source ? source.size : 0), 8, 8);
    auto *bytes = (uint8_t *)(uintptr_t)d.addr;
    memset(bytes, 0, d.size);
    auto *im = cg::vk_img_get(t.v, &d, 0);
    T_CHECK(im);
    if (!im) return;
    t.prepare(im);
    cg::Img *si = nullptr;
    if (image_source) {
        memset((void *)(uintptr_t)source.addr, 0, source.size);
        si = cg::vk_img_get(t.v, &source, 0);
        T_CHECK(si);
        if (!si) return;
        t.prepare(si);
    }

    cg::Bindless bt;
    cg::Batch batch{};
    r.start();
    execute_records(t.be, bt, ++t.fence, nullptr, &batch);
    T_CHECK(!im->dirty && !im->wb_stale && !im->owned);
    if (si) T_CHECK(!si->dirty && !si->wb_stale && !si->owned);

    const CgView view = whole();
    const uint8_t red[]{255, 0, 0, 255};
    r.start();
    if (image_source) {
        auto *copy = r.put<CgRecCopyImage>(CG_REC_COPY_I2I);
        copy->src = source, copy->sv = view, copy->sr = {7, 7, 0, 1, 1, 1};
        copy->dst = d, copy->dv = view, copy->dr = {0, 0, 0, 1, 1, 1};
    } else {
        const uint64_t src = A(IMG_OFF + 65536);
        memcpy((void *)(uintptr_t)src, red, sizeof red);
        auto *copy = r.put<CgRecCopyBufImage>(CG_REC_COPY_B2I);
        copy->img = d, copy->view = view, copy->r = {0, 0, 0, 1, 1, 1}, copy->buf = src;
    }

    // Release the admitted CPU copy when the destination drains its epoch.
    const uint64_t epoch = cg::vk_mem_import_begin(t.v);
    std::atomic<bool> finished{false};
    std::thread cpu([&] {
        while (t.v->import_epoch.load() == epoch && !finished.load()) plat_yield();
        if (!finished.load()) {
            if (image_source) {
                const uint8_t update[]{255, 0, 0, 255, 0x53, 0x53, 0x53, 0x53, 0x65, 0x65, 0x65, 0x65};
                memcpy(bytes - sizeof red, update, sizeof update);
            } else {
                memset(bytes + 4, 0x65, 4);
            }
            t.pages.insert(d.addr & ~4095ull);
        }
        cg::vk_mem_import_end(t.v, epoch);
    });
    execute_records(t.be, bt, ++t.fence, nullptr, &batch);
    finished = true;
    cpu.join();
    T_CHECK(t.pages.empty() && cg::vk_img_owns_all(im, 0, 0, 1));
    uint8_t pixels[8]{};
    const CgRegion pair{0, 0, 0, 2, 1, 1};
    T_CHECK(cg::vk_img_read(t.v, &d, &view, &pair, pixels, sizeof pixels, sizeof pixels));
    const uint8_t expected[]{255, 0, 0, 255, 0x65, 0x65, 0x65, 0x65};
    T_CHECK(!memcmp(pixels, expected, sizeof pixels));
}

void strict_copy_source_seed_test() {
    cg::VirtMap map;
    StrictImageTest t;
    const uint64_t base = (uintptr_t)mirror_guest_memory(65536);
    if (!base || !t.init(base, 65536)) return;
    const CgImage src = strict_linear_image(base, 8, 8);
    const CgImage dst = strict_linear_image(base + 8192, 8, 8);
    const CgRegion region{0, 0, 0, 8, 8, 1};
    cg::Bindless bt;
    for (bool to_image : {false, true}) {
        memset((void *)(uintptr_t)base, 0, 65536);
        r.start();
        auto *clear = r.put<CgRecClearImage>(CG_REC_CLEAR_IMAGE);
        clear->img = src, clear->view = whole(), clear->r = region, clear->mask = 0xf;
        for (float &value : clear->c.f) value = 1;
        if (to_image) {
            auto *copy = r.put<CgRecCopyBufImage>(CG_REC_COPY_B2I);
            copy->img = dst, copy->view = whole(), copy->r = region;
            copy->buf = src.addr, copy->row_stride = src.stride, copy->img_stride = src.size;
        } else {
            auto *copy = r.put<CgRecCopyBuf>(CG_REC_COPY_BUF);
            copy->src = src.addr, copy->dst = dst.addr, copy->size = src.size;
        }
        cg::Batch batch{};
        execute_records(t.be, bt, ++t.fence, nullptr, &batch);
        const std::vector<uint8_t> expected(src.size, 255);
        T_CHECK(!memcmp((void *)(uintptr_t)src.addr, expected.data(), expected.size()));
        if (to_image) {
            const CgView view = whole();
            std::vector<uint8_t> pixels(dst.size);
            T_CHECK(cg::vk_img_read(t.v, &dst, &view, &region, pixels.data(), dst.stride, dst.size));
            T_CHECK(pixels == expected);
        } else {
            T_CHECK(cg::vk_mem_import_cpu_access(t.v, dst.addr, dst.size, false));
            T_CHECK(!memcmp((void *)(uintptr_t)dst.addr, expected.data(), expected.size()));
        }
    }

    constexpr uint64_t va = 0x6f00000000ull;
    const CgImage first = strict_linear_image(base, 64, 16);
    const CgImage second = strict_linear_image(base + 16384, 64, 16);
    const CgImage target = strict_linear_image(base + 32768, 64, 32);
    map.pool_add(va, target.size, CG_POOL_VIRTUAL);
    map.map({va, first.addr, first.size});
    map.map({va + first.size, second.addr, second.size});
    t.be->pool_map(t.v, &map, va, target.size);
    memset((void *)(uintptr_t)base, 0, 65536);
    auto *target_image = cg::vk_img_get(t.v, &target, 0);
    T_CHECK(target_image);
    if (!target_image) return;
    t.prepare(target_image);
    const CgImage sources[]{first, second};
    const uint8_t colors[][4]{{255, 0, 0, 255}, {0, 255, 0, 255}};
    r.start();
    for (int i = 0; i < 2; ++i) {
        auto *clear = r.put<CgRecClearImage>(CG_REC_CLEAR_IMAGE);
        clear->img = sources[i], clear->view = whole(), clear->r = {0, 0, 0, 64, 16, 1}, clear->mask = 0xf;
        clear->c.f[i] = clear->c.f[3] = 1;
    }
    auto *copy = r.put<CgRecCopyBufImage>(CG_REC_COPY_B2I);
    copy->img = target, copy->view = whole(), copy->r = {0, 0, 0, 64, 32, 1};
    copy->buf = va, copy->row_stride = target.stride, copy->img_stride = target.size;
    cg::Batch batch{};
    execute_records(t.be, bt, ++t.fence, nullptr, &batch, false, VK_SUCCESS, &map);
    T_CHECK(cg::vk_img_import_has_owner(t.v, target.addr, target.size));
    const CgView view = whole();
    for (int i = 0; i < 2; ++i) {
        const CgImage &src = sources[i];
        const auto *bytes = (const uint8_t *)(uintptr_t)src.addr;
        T_CHECK(!cg::vk_img_import_has_owner(t.v, src.addr, src.size));
        std::vector<uint8_t> expected(src.size);
        for (size_t off = 0; off < expected.size(); off += sizeof colors[i])
            memcpy(expected.data() + off, colors[i], sizeof colors[i]);
        T_CHECK(!memcmp(bytes, expected.data(), expected.size()));
        uint8_t pixel[4]{};
        const CgRegion region{0, i * 16, 0, 1, 1, 1};
        T_CHECK(cg::vk_img_read(t.v, &target, &view, &region, pixel, sizeof pixel, sizeof pixel));
        T_CHECK(!memcmp(pixel, colors[i], sizeof pixel));
    }
}

#ifndef __PROSPERO__
void deferred_split_copy_test(bool adjacent) {
    constexpr uint64_t va = 0x6f00000000ull, page = 4096, ring = 1024;
    constexpr uint32_t width = 32, height = 32, layers = 2, tight = width * 4;
    constexpr uint32_t row = tight + 4, slice = row * height + 1;
    const uint64_t second_off = adjacent ? page : 2 * page;
    const uint64_t second = A(second_off);
    cg::VirtMap map;
    map.pool_add(va, 3 * page, CG_POOL_VIRTUAL);
    map.map({va, A(0), page});
    map.map({va + page, second, 2 * page});
    if (adjacent) T_EQ_U64(map.resolve(va, 3 * page), A(0));

    const char *env = getenv("CG_VK_ASYNC_ENCODE");
    const bool had_env = env != nullptr;
    const std::string saved = had_env ? env : "";
    set_env("CG_VK_ASYNC_ENCODE", "1");
    CgCoreConfig cfg{};
    cfg.device = CG_DEVICE_VULKAN, cfg.mem_mode = CG_MEM_MIRROR;
    const CgCoreHost host{nullptr, nullptr, quiet};
    const char *why = nullptr;
    cg::Backend *be = cg::vk_backend_new(&cfg, &host, &why);
    set_env("CG_VK_ASYNC_ENCODE", had_env ? saved.c_str() : nullptr);
    T_CHECK(be);
    if (!be) return;
    auto *v = static_cast<cg::Vk *>(be->self);
    T_CHECK(v->async_encode);
    std::vector<uint8_t> expected(layers * height * tight);
    for (uint32_t z = 0; z < layers; ++z) {
        for (uint32_t y = 0; y < height; ++y) {
            for (uint32_t x = 0; x < tight; ++x) {
                const uint64_t offset = z * slice + y * row + x;
                const uint8_t value = (uint8_t)(83 * z + 11 * y + x);
                expected[(z * height + y) * tight + x] = value;
                mem[offset < page ? offset : second_off + offset - page] = value;
            }
        }
    }
    be->pool_add(v, A(0), page, CG_POOL_CPU_VISIBLE, nullptr);
    be->pool_add(v, second, 2 * page, CG_POOL_CPU_VISIBLE, nullptr);
    be->pool_map(v, &map, va, 3 * page);
    for (const uint64_t addr : {A(0), second}) {
        const cg::PoolBuf *p = cg::vk_mem_find(v, addr, 1);
        T_CHECK(p && p->cpu_visible && !p->buf && p->need_full);
    }

    v->staging_size = ring;
    v->staging_fast = false;
    CgImage d = strict_linear_image(A(IMG_OFF), width, height);
    d.target = 4, d.depth = d.layers = layers, d.size *= layers;
    const CgView view = whole();
    const CgRegion region{0, 0, 0, width, height, layers};
    r.start();
    auto *copy = r.put<CgRecCopyBufImage>(CG_REC_COPY_B2I);
    copy->img = d, copy->view = view, copy->r = region;
    copy->buf = va, copy->row_stride = row, copy->img_stride = slice;
    T_CHECK(cg::buffer_image_footprint(*copy, cg::format_info(d.format)).bytes > ring);
    cg::Bindless bt;
    bool deferred = false;
    execute_records(be, bt, 1, nullptr, nullptr, false, VK_SUCCESS, &map, &deferred);
    T_CHECK(deferred);
    std::vector<uint8_t> pixels(expected.size());
    T_CHECK(cg::vk_img_read(v, &d, &view, &region, pixels.data(), tight, height * tight));
    T_CHECK(pixels == expected);
    be->destroy(v);
}
#endif

}   // namespace

void import_eager_ready_sweep_test() {
    CgCoreConfig cfg{};
    cfg.device = CG_DEVICE_VULKAN, cfg.mem_mode = CG_MEM_IMPORT, cfg.mem_no_placed = 1;
    const CgCoreHost host{nullptr, nullptr, quiet};
    const char *why = nullptr;
    cg::Backend *be = cg::vk_backend_new(&cfg, &host, &why);
    T_CHECK(be);
    if (!be) return;
    auto *v = static_cast<cg::Vk *>(be->self);
    be->pool_add(v, A(0), MEM_BYTES, CG_POOL_CPU_VISIBLE, nullptr);
    if (v->pools.empty() || v->pools[0].kind != cg::POOL_IMPORTED) {
        be->destroy(v);
        return;
    }
    v->strict_import = v->coarse_ledger = v->import_stats = v->eager_ready_images = true;
    CgImage img = image();
    img.addr += 2 * 65536;
    memset(reinterpret_cast<void *>(img.addr), 0x5a, img.size);
    const CgView view = whole();
    cg::Bindless bt;
    bt.set_texture(9, &img, &view);
    static const std::vector<uint32_t> empty;

    // 1. CPU-ready dirty image sweeps cleanly at batch start and clears import_images_pending.
    cg::vk_cmd_begin(v);
    cg::vk_pool_sync(v, v->cur_cb, bt, &empty);
    T_CHECK(!v->import_images_pending);
    T_CHECK(v->pool_dirty_images.empty());
    T_EQ_U64(cg::vk_cmd_submit(v, 1, true), VK_SUCCESS);
    T_CHECK(cg::vk_mem_import_cpu(v, v->seq_submitted, cg::IMPORT_WAIT_CPU_READ));
    const CgRegion px{0, 0, 0, 1, 1, 1};
    uint8_t rgba[4]{};
    T_CHECK(cg::vk_img_read(v, &img, &view, &px, rgba, 4, 4));
    T_EQ_U64(rgba[0], 0x5a);

    // 2. A pending readback over the image leaves it deferred without cutting or waiting.
    memset(reinterpret_cast<void *>(img.addr), 0x7b, img.size);
    cg::vk_img_mark_storage(v, img.addr, img.size, cg::TEX_CPU_MARK);
    T_CHECK(!v->pool_dirty_images.empty());
    cg::vk_cmd_begin(v);
    cg::vk_mem_readback_fill(v, img.addr, 4, 0x7b7b7b7bu, 2);
    const uint64_t seq_before = v->seq_submitted;
    cg::vk_pool_sync(v, v->cur_cb, bt, &empty);
    T_CHECK(v->import_images_pending);
    T_CHECK(!v->pool_dirty_images.empty());
    T_EQ_U64(v->seq_submitted, seq_before);
    // Disabling eager_ready_images also preserves deferred behavior after the readback finishes.
    T_EQ_U64(cg::vk_cmd_submit(v, 2, true), VK_SUCCESS);
    T_CHECK(cg::vk_mem_import_cpu(v, v->seq_submitted, cg::IMPORT_WAIT_CPU_READ));
    v->eager_ready_images = false;
    cg::vk_cmd_begin(v);
    cg::vk_pool_sync(v, v->cur_cb, bt, &empty);
    T_CHECK(v->import_images_pending);
    T_CHECK(!v->pool_dirty_images.empty());
    T_EQ_U64(cg::vk_cmd_submit(v, 3, true), VK_SUCCESS);
    be->destroy(v);
}

// The writable-texel table's address order, at a scale that reaches the counting passes (the fixture above holds
// three slots, far below the threshold where they take over from the comparison sort). The order itself is not the
// contract: what the consumers read is the per-buffer coverage and the prefix maximum, so this compares those
// against a reference built in the test, and against the comparison sort on the same slots.
void import_texel_order_test() {
    CgCoreConfig cfg{};
    cfg.device = CG_DEVICE_VULKAN, cfg.mem_mode = CG_MEM_IMPORT, cfg.mem_no_placed = 1;
    const CgCoreHost host{nullptr, nullptr, quiet};
    const char *why = nullptr;
    cg::Backend *be = cg::vk_backend_new(&cfg, &host, &why);
    T_CHECK(be);
    if (!be) return;
    auto *v = static_cast<cg::Vk *>(be->self);
    v->strict_import = true;

    // Two buffer identities, so the merge has somewhere it must not cross, and a slot layout whose addresses are
    // deliberately unrelated to the slot order.
    auto handle = [](uintptr_t n) { return (VkBuffer)(void *)(n * 64 + 64); };
    const size_t slots = 4096;
    struct Ref { uint64_t addr, size; VkBuffer buf; };
    std::vector<Ref> want;
    auto fill = [&](uint64_t base, uint64_t span, bool ascending) {
        want.clear();
        v->pool_writable_texels.assign((slots + 63) / 64, 0);
        v->pool_texel_addr.assign(slots, 0);
        v->pool_texel_write_size.assign(slots, 0);
        v->pool_texel_write_buffer.assign(slots, VK_NULL_HANDLE);
        uint64_t state = 0x9e3779b97f4a7c15ull;
        for (size_t i = 0; i < slots; ++i) {
            state = state * 6364136223846793005ull + 1442695040888963407ull;
            const uint64_t off = ascending ? span / slots * i : (state >> 11) % span;
            const uint64_t addr = base + (off & ~63ull);
            uint64_t size = (i % 97 == 0) ? 0 : (uint64_t)((state >> 3) % 8192 + 1);   // some slots carry nothing
            VkBuffer buf = handle(i % 2);
            if (i % 521 == 0) { size = UINT64_MAX; }                                   // addr + size overflows
            v->pool_writable_texels[i / 64] |= 1ull << (i % 64);
            v->pool_texel_addr[i] = addr;
            v->pool_texel_write_size[i] = size;
            v->pool_texel_write_buffer[i] = buf;
            if (size && size <= UINT64_MAX - addr) want.push_back({addr, size, buf});
        }
        ++v->mirror_texel_epoch;
    };
    // Canonical coverage: the union of the byte ranges each buffer is written through, independent of how the
    // table happened to group them.
    auto coverage = [](std::vector<Ref> r) {
        std::sort(r.begin(), r.end(), [](const Ref &a, const Ref &b) {
            return std::tuple((uintptr_t)a.buf, a.addr, a.size) < std::tuple((uintptr_t)b.buf, b.addr, b.size);
        });
        std::vector<Ref> out;
        for (const Ref &x : r) {
            if (!out.empty() && out.back().buf == x.buf && x.addr <= out.back().addr + out.back().size) {
                out.back().size = std::max(out.back().addr + out.back().size, x.addr + x.size) - out.back().addr;
                continue;
            }
            out.push_back(x);
        }
        return out;
    };
    auto table_coverage = [&](std::span<const cg::Vk::WritableTexelRange> t) {
        std::vector<Ref> r;
        for (const auto &e : t) r.push_back({e.physical.addr, e.physical.size, e.buffer});
        return coverage(std::move(r));
    };
    auto same = [](const std::vector<Ref> &a, const std::vector<Ref> &b) {
        if (a.size() != b.size()) return false;
        for (size_t i = 0; i < a.size(); ++i)
            if (a[i].addr != b[i].addr || a[i].size != b[i].size || a[i].buf != b[i].buf) return false;
        return true;
    };
    auto check_table = [&](const char *what) {
        v->import_writable_texel_epoch = 0;
        ++v->mirror_texel_epoch;
        const auto table = cg::vk_mem_import_texel_ranges(v);
        T_CHECK(!table.empty());
        uint64_t prefix = 0;
        bool sorted = true, prefix_ok = true;
        const bool ends_sized = v->import_writable_texel_ends.size() == table.size();
        for (size_t i = 0; i < table.size(); ++i) {
            if (i && table[i].physical.addr < table[i - 1].physical.addr) sorted = false;
            prefix = std::max(prefix, table[i].physical.addr + table[i].physical.size);
            if (ends_sized && v->import_writable_texel_ends[i] != prefix) prefix_ok = false;
        }
        prefix_ok = prefix_ok && ends_sized;
        T_CHECK(sorted);
        T_CHECK(prefix_ok);
        const bool covered = same(table_coverage(table), coverage(want));
        T_CHECK(covered);
        if (!sorted || !prefix_ok || !covered)
            printf("t_core_vk: texel order %s: %zu entries, sorted=%d prefix=%d covered=%d\n", what, table.size(),
                   (int)sorted, (int)prefix_ok, (int)covered);
        return std::vector<Ref>(table_coverage(table));
    };

    // Scattered inside a 4 MiB span: three counting passes.
    fill(1ull << 24, 4ull << 20, false);
    const auto counted = check_table("scattered");
    v->texel_radix_order = false;
    const auto compared = check_table("scattered, comparison sort");
    T_CHECK(same(counted, compared));
    v->texel_radix_order = true;

    // Already in order: the walk's own order is kept, and nothing is moved.
    fill(1ull << 24, 4ull << 20, true);
    check_table("ascending");

    // A span wider than the counting passes cover, which must fall back to the comparison sort.
    fill(0, ~0ull >> 1, false);
    check_table("wide span");

    // CPU-visible ranges from adjacent backing buffers must merge in address order.
    // Synthetic pool handles suffice because this path only records CPU-side metadata.
    v->mem_mode = CG_MEM_IMPORT;
    v->coarse_ledger = v->fast_texel_writes = v->texel_order_check = true;
    v->seq_submitted = 2;
    v->pools.resize(3);
    const uint64_t base = 1ull << 24;
    for (size_t i = 0; i < v->pools.size(); ++i) {
        auto &p = v->pools[i];
        p.addr = base + (i == 0 ? 0 : 64 + (i - 1) * 256);
        p.size = i == 0 ? 64 : 256;
        p.buf = handle(i);
        p.kind = cg::POOL_IMPORTED;
        p.cpu_visible = i < 2;
    }
    v->pool_writable_texels = {15};
    v->pool_texel_addr = {base + 256, base + 64, base, base + 320};
    v->pool_texel_write_size = {32, 64, 64, 32};
    v->pool_texel_write_buffer = {handle(1), handle(1), handle(0), handle(2)};
    // Skipping the sort gives the same per-pool ranges as sorting (the order check logs any visible range out of order).
    std::vector<CgRange> sorted_ranges;
    for (bool skip_sort : {false, true}) {
        v->skip_visible_texel_sort = skip_sort;
        ++v->mirror_texel_epoch;
        cg::vk_mem_import_texel_written(v, -1);
        T_EQ_U64(v->import_texel_pools.size(), 3);
        if (!skip_sort) sorted_ranges = v->import_texel_pool_ranges;
        else {
            T_EQ_U64(v->import_texel_pool_ranges.size(), sorted_ranges.size());
            for (size_t i = 0; i < sorted_ranges.size() && i < v->import_texel_pool_ranges.size(); ++i)
                T_CHECK(v->import_texel_pool_ranges[i].addr == sorted_ranges[i].addr &&
                        v->import_texel_pool_ranges[i].size == sorted_ranges[i].size);
        }
    }
    v->pools.clear();

    v->pool_writable_texels.clear();
    v->pool_texel_addr.clear();
    v->pool_texel_write_size.clear();
    v->pool_texel_write_buffer.clear();
    be->destroy(v);
}

// One long run makes the second per-range lookup exceed the work budget.
void import_texel_index_selection_test() {
    constexpr uint64_t base = cg::Vk::WB_LIMIT;
    constexpr uint64_t direct_addr = base + 0x10080;
    constexpr uint64_t long_run = 0x20000;
    auto v = std::make_unique<cg::Vk>();
    std::vector<cg::Img> images(65);
    v->owned_subresources = images.size();
    for (size_t i = 0; i < images.size(); ++i) {
        auto &im = images[i];
        const uint64_t size = i == 1 ? long_run : 64;
        im.d.addr = i ? base + long_run + i * long_run : direct_addr;
        im.d.size = size;
        if (i) {
            im.runs = std::make_unique<std::vector<cg::Img::Run>>();
            im.runs->push_back({0, base + (i - 1) * 256, size});
        }
        im.owned = std::make_unique<std::vector<cg::Img::Owned>>(1);
        im.level_layout_count = 1;
        im.level_layout_cache = std::make_unique<cg::LevelLayout[]>(1);
        im.level_layout_cache[0].size = size;
        v->imgs.emplace(i, &im);
    }
    const CgRange ranges[] = {{base + 32, 8}, {direct_addr, 8}};
    for (const auto &r : ranges) {
        v->import_writable_texels.push_back({r, VK_NULL_HANDLE});
        v->import_writable_texel_ends.push_back(r.addr + r.size);
    }
    v->import_writable_texel_epoch = v->mirror_texel_epoch;
    v->incremental_writeback = false;
    v->sweep_shader_overlaps = v->sweep_owner_images = true;
    v->sweep_overlaps_check = v->sweep_owners_check = true;
    unsigned mismatches = 0;
    v->host.user = &mismatches;
    v->host.log = [](void *user, const char *) { ++*static_cast<unsigned *>(user); };
    // The checks run each choice's other path too and log any difference (mismatches).
    std::vector<cg::Vk::TexelImageOverlap> pairs;
    cg::vk_img_collect_shader_overlaps(v.get(), ranges, pairs);
    T_EQ_U64(pairs.size(), 3);
    std::vector<CgRange> hits;
    cg::vk_img_import_texel_owners(v.get(), hits);
    T_EQ_U64(hits.size(), 2);
    T_CHECK(std::any_of(hits.begin(), hits.end(), [](const auto &r) { return r.addr == direct_addr && r.size == 64; }));
    T_CHECK(std::any_of(hits.begin(), hits.end(), [](const auto &r) { return r.addr == base && r.size == long_run; }));
    T_EQ_U64(mismatches, 0);
}

void import_fast_texel_writes_test() {
    CgCoreConfig cfg{};
    cfg.device = CG_DEVICE_VULKAN, cfg.mem_mode = CG_MEM_IMPORT, cfg.mem_no_placed = 1;
    const CgCoreHost host{nullptr, nullptr, quiet};
    const char *why = nullptr;
    cg::Backend *be = cg::vk_backend_new(&cfg, &host, &why);
    T_CHECK(be);
    if (!be) return;
    auto *v = static_cast<cg::Vk *>(be->self);
    be->pool_add(v, A(0), MEM_BYTES, CG_POOL_CPU_VISIBLE, nullptr);
    if (v->pools.empty() || v->pools[0].kind != cg::POOL_IMPORTED) {
        be->destroy(v);
        return;
    }
    v->strict_import = v->coarse_ledger = v->fast_texel_writes = true;
    const auto &pool = v->pools[0];
    CgImage hit = image(), miss = image();
    hit.addr += 2 * 65536;
    miss.addr += 4 * 65536;
    cg::Img *im_hit = cg::vk_img_get(v, &hit, 0);
    cg::Img *im_miss = cg::vk_img_get(v, &miss, 0);
    T_CHECK(im_hit && im_miss);
    if (!im_hit || !im_miss) { be->destroy(v); return; }
    im_hit->dirty = im_miss->dirty = 0;
    im_hit->dirty_levels = im_miss->dirty_levels = 0;

    // Register writable texel slots: one overlapping im_hit and several outside both images.
    v->pool_writable_texels.assign(1, 0);
    v->pool_texel_addr.assign(4, 0);
    v->pool_texel_write_size.assign(4, 0);
    v->pool_texel_write_buffer.assign(4, VK_NULL_HANDLE);
    auto set_slot = [&](size_t s, uint64_t addr, uint64_t sz, VkBuffer buf) {
        v->pool_writable_texels[0] |= 1ull << s;
        v->pool_texel_addr[s] = addr;
        v->pool_texel_write_size[s] = sz;
        v->pool_texel_write_buffer[s] = buf;
        ++v->mirror_texel_epoch;
    };
    set_slot(0, A(64), 256, pool.buf);
    set_slot(1, hit.addr, 4096, pool.buf);
    set_slot(2, A(65536), 1024, pool.buf);

    v->seq_submitted = 2;   // seq = 3 (coarse, not 1-in-64 probe)
    v->import_inputs_watch = {A(128), 16};
    const uint64_t epoch_before = v->import_write_epoch;
    cg::vk_mem_import_texel_written(v, -1);
    T_EQ_U64(pool.import_write_seq, 3);
    T_CHECK(v->import_write_epoch > epoch_before);
    T_EQ_U64(v->import_inputs_watch.size, 0);
    T_CHECK(im_hit->dirty != 0);
    T_EQ_U64(im_miss->dirty, 0);
    T_EQ_U64(v->import_texel_pools.size(), 1);
    T_EQ_U64(v->import_texel_overlaps.size(), 1);

    // Renderer-owned image changes (without imgs_gen bump) must still be respected dynamically.
    im_hit->dirty = 0, im_hit->dirty_levels = 0;
    cg::vk_img_gpu_wrote(v, im_hit, 0);
    v->seq_submitted = 3;   // seq = 4
    cg::vk_mem_import_texel_written(v, -1);
    T_EQ_U64(im_hit->dirty, 0);   // level 0 is GPU-written so shader overlap does not re-dirty it

    // Adding a slot overlapping im_miss invalidates cache via mirror_texel_epoch.
    set_slot(3, miss.addr, 1024, pool.buf);
    v->seq_submitted = 4;   // seq = 5
    cg::vk_mem_import_texel_written(v, -1);
    T_CHECK(im_miss->dirty != 0);
    T_EQ_U64(v->import_texel_overlaps.size(), 2);

    // 1-in-64 exact probe part records exact ranges.
    v->seq_submitted = 64;   // seq = 65 (65 % 64 == 1)
    cg::vk_mem_import_texel_written(v, -1);
    T_EQ_U64(v->import_exact_seq, 65);
    T_CHECK(v->import_write_ranges.size() >= 4);

    // Off switch falls back cleanly.
    im_miss->dirty = 0, im_miss->dirty_levels = 0;
    v->fast_texel_writes = false;
    v->seq_submitted = 65;
    cg::vk_mem_import_texel_written(v, -1);
    T_CHECK(im_miss->dirty != 0);
    be->destroy(v);
}

void import_bc_writeback_full_extent_test() {
    CgCoreConfig cfg{};
    cfg.device = CG_DEVICE_VULKAN, cfg.mem_mode = CG_MEM_IMPORT, cfg.mem_no_placed = 1;
    const CgCoreHost host{nullptr, nullptr, quiet};
    const char *why = nullptr;
    cg::Backend *be = cg::vk_backend_new(&cfg, &host, &why);
    T_CHECK(be);
    if (!be) return;
    auto *v = static_cast<cg::Vk *>(be->self);
    be->pool_add(v, A(0), MEM_BYTES, CG_POOL_CPU_VISIBLE, nullptr);
    if (v->pools.empty() || v->pools[0].kind != cg::POOL_IMPORTED) {
        be->destroy(v);
        return;
    }
    v->strict_import = v->incremental_writeback = true;
    CgImage d = image();
    d.addr += 2 * 65536;
    d.format = 0x45;   // BC1 RGBA (4x4 blocks -> 256x256 texels = 64x64 blocks)
    d.linear = 0;
    d.width = d.height = 256;
    d.levels = 1;
    d.tile_h = 3;
    d.gob_order = CG_GOB_SWITCH2;
    cg::LevelLayout L{};
    T_CHECK(cg::level_layout(&d, 0, &L));
    d.size = d.layer_size = L.size;
    std::vector<uint8_t> want((size_t)L.row_bytes * L.h);
    for (size_t i = 0; i < want.size(); ++i) want[i] = (uint8_t)(((i * 37 + (i >> 6) * 13) % 251) + 1);
    cg::swizzle(&d, L, reinterpret_cast<uint8_t *>(uintptr_t(d.addr)), 0, 1, want.data(), L.row_bytes, want.size());

    cg::Img *im = cg::vk_img_get(v, &d, 0);
    T_CHECK(im);
    if (!im) { be->destroy(v); return; }
    cg::vk_cmd_begin(v);
    T_CHECK(cg::vk_img_prepare(v, v->cur_cb, im));
    T_EQ_U64(cg::vk_cmd_submit(v, 1, true), VK_SUCCESS);
    T_CHECK(cg::vk_mem_import_cpu(v, v->seq_submitted, cg::IMPORT_WAIT_CPU_READ));

    auto check_full_mip = [&](const char *label) {
        std::vector<uint8_t> got(want.size(), 0);
        cg::deswizzle(&d, L, reinterpret_cast<const uint8_t *>(uintptr_t(d.addr)), 0, 1,
                      got.data(), L.row_bytes, got.size());
        size_t bad = 0;
        for (size_t i = 0; i < want.size(); ++i) bad += got[i] != want[i];
        if (bad) printf("t_core_vk: bc_writeback %s: %zu/%zu mismatched bytes\n", label, bad, want.size());
        T_EQ_U64(bad, 0);
    };

    // 1. Strict write_owned_storage path (vk_img_import_seed): full 256x256 BC1 extent must survive.
    memset(reinterpret_cast<void *>(uintptr_t(d.addr)), 0, d.size);
    cg::vk_img_gpu_wrote(v, im, 0);
    T_CHECK(cg::vk_img_import_seed(v, {{d.addr, d.size}}));
    check_full_mip("strict_seed");

    // 2. Strict partial CPU write + vk_img_merge_pending: CPU bytes are preserved while full 256x256 GPU BC1 extent merges back.
    memset(reinterpret_cast<void *>(uintptr_t(d.addr)), 0, d.size);
    cg::vk_img_gpu_wrote(v, im, 0);
    const uint64_t cpu_off = cg::bl_offset(L, 0, 0, 0);
    uint8_t cpu_block[8] = {0xfe, 0xdc, 0xba, 0x98, 0x76, 0x54, 0x32, 0x10};
    memcpy(reinterpret_cast<uint8_t *>(uintptr_t(d.addr + cpu_off)), cpu_block, sizeof cpu_block);
    std::vector<uint8_t> want_merge = want;
    memcpy(want_merge.data(), cpu_block, sizeof cpu_block);
    cg::vk_img_mark_storage(v, d.addr + cpu_off, sizeof cpu_block, cg::TEX_CPU_MARK);
    T_CHECK(v->import_merge_pending);
    T_CHECK(cg::vk_img_merge_pending(v));
    {
        std::vector<uint8_t> got(want_merge.size(), 0);
        cg::deswizzle(&d, L, reinterpret_cast<const uint8_t *>(uintptr_t(d.addr)), 0, 1,
                      got.data(), L.row_bytes, got.size());
        T_CHECK(got == want_merge);
    }

    // 3. Non-strict vk_img_write_back path: directly readable BC1 must write back the full 256x256 extent.
    v->strict_import = false;
    cg::swizzle(&d, L, reinterpret_cast<uint8_t *>(uintptr_t(d.addr)), 0, 1, want.data(), L.row_bytes, want.size());
    cg::vk_cmd_begin(v);
    im->dirty = 1, im->dirty_levels = 1;
    T_CHECK(cg::vk_img_prepare(v, v->cur_cb, im));
    T_EQ_U64(cg::vk_cmd_submit(v, 2, true), VK_SUCCESS);
    T_CHECK(cg::vk_mem_import_cpu(v, v->seq_submitted, cg::IMPORT_WAIT_CPU_READ));
    memset(reinterpret_cast<void *>(uintptr_t(d.addr)), 0, d.size);
    cg::vk_img_gpu_wrote(v, im, 0);
    cg::vk_img_write_back_mark(v);
    cg::vk_img_write_back(v, d.addr, d.size);
    check_full_mip("nonstrict_writeback");

    be->destroy(v);
}

void import_pending_and_merge_rearm_test() {
    struct CascadeWritten {
        cg::Vk *v = nullptr;
        uint64_t trigger_addr = 0;
        uint64_t cascade_addr = 0;
        bool armed = false;
    } cascade;
    CgCoreConfig cfg{};
    cfg.device = CG_DEVICE_VULKAN, cfg.mem_mode = CG_MEM_IMPORT, cfg.mem_no_placed = 1;
    const CgCoreHost host{
        &cascade,
        [](void *u, uint64_t addr, uint64_t size, uint64_t *pages, uint64_t max) -> uint64_t {
            auto *c = static_cast<CascadeWritten *>(u);
            if (!c->armed || !max) return 0;
            const uint64_t page = c->cascade_addr & ~4095ull;
            if (addr <= c->trigger_addr && c->trigger_addr - addr < size && page >= addr && page - addr < size) {
                c->armed = false;
                // Simulate an exact write to the other owner alongside the shared-page mark.
                memset((void *)(uintptr_t)c->cascade_addr, 0x88, 16);
                cg::vk_img_mark_storage(c->v, c->cascade_addr, 16, cg::TEX_CPU_MARK);
                pages[0] = page;
                return 1;
            }
            return 0;
        },
        quiet};
    const char *why = nullptr;
    cg::Backend *be = cg::vk_backend_new(&cfg, &host, &why);
    T_CHECK(be);
    if (!be) return;
    auto *v = static_cast<cg::Vk *>(be->self);
    be->pool_add(v, A(0), MEM_BYTES, CG_POOL_CPU_VISIBLE, nullptr);
    if (v->pools.empty() || v->pools[0].kind != cg::POOL_IMPORTED || v->pool_sets.empty()) {
        be->destroy(v);
        return;
    }
    v->strict_import = v->incremental_writeback = true;
    v->eager_ready_images = false;
    cascade.v = v;
    CgImage img = image(), img2 = image(), alias2 = image();
    img.addr += 2 * 65536;
    img.width = img.height = 16, img.stride = 64, img.size = img.layer_size = 1024;
    img2.addr = img.addr + 2048;   // same 4096-byte page as img, disjoint storage
    img2.width = img2.height = 16, img2.stride = 64, img2.size = img2.layer_size = 1024;
    alias2 = img2;
    alias2.format = 0x99;          // BGRA8_UNORM: distinct Img sharing img2's bytes only
    memset(reinterpret_cast<void *>(uintptr_t(img.addr)), 0x33, img.size);
    memset(reinterpret_cast<void *>(uintptr_t(img2.addr)), 0x44, img2.size);
    const CgView view = whole();
    cg::Bindless bt;
    bt.set_texture(9, &img, &view);
    bt.set_texture(10, &img2, &view);
    bt.set_texture(11, &alias2, &view);
    static const std::vector<uint32_t> empty, all = {9, 10, 11};

    cg::vk_cmd_begin(v);
    cg::vk_pool_sync(v, v->cur_cb, bt, &all);
    T_CHECK(!v->import_images_pending);
    T_CHECK(v->pool_dirty_images.empty());
    T_EQ_U64(cg::vk_cmd_submit(v, 1, true), VK_SUCCESS);
    T_CHECK(cg::vk_mem_import_cpu(v, v->seq_submitted, cg::IMPORT_WAIT_CPU_READ));
    cg::Img *im = v->pool_img[9], *im2 = v->pool_img[10], *im_alias2 = v->pool_img[11];
    T_CHECK(im && im2 && im_alias2);
    if (!im || !im2 || !im_alias2) { be->destroy(v); return; }

    // 1. vk_pool_queue_dirty re-arms import_images_pending unconditionally.
    v->import_images_pending = false;
    cg::vk_pool_queue_dirty(v, im);
    T_CHECK(v->import_images_pending);
    cg::vk_pool_clear_dirty(v, im);
    v->import_images_pending = false;

    // 2. Registering a newly dirty texture keeps import_images_pending armed after a deferred sync.
    CgImage img3 = image();
    img3.addr += 6 * 65536;
    memset(reinterpret_cast<void *>(uintptr_t(img3.addr)), 0x55, img3.size);
    bt.set_texture(12, &img3, &view);
    cg::vk_cmd_begin(v);
    cg::vk_pool_sync(v, v->cur_cb, bt, &empty);
    T_CHECK(v->import_images_pending);
    T_CHECK(v->pool_dirty_images.count(12) != 0);
    T_EQ_U64(cg::vk_cmd_submit(v, 2, true), VK_SUCCESS);
    T_CHECK(cg::vk_mem_import_cpu(v, v->seq_submitted, cg::IMPORT_WAIT_CPU_READ));
    cg::vk_pool_clear_dirty(v, v->pool_img[12]);
    v->pool_img[12]->dirty = 0;

    // 3. Cascading 2-owner merge: owner1's merge collects a host mark touching owner2 (disjoint from owner1).
    // vk_img_merge_pending must loop until owner2 is also drained and alias2 (clean before merge) is dirtied.
    cg::vk_img_gpu_wrote(v, im, 0);
    cg::vk_img_gpu_wrote(v, im2, 0);
    // Clean alias2 so only owner2's cascaded merge can dirty it.
    im_alias2->dirty = 0, im_alias2->dirty_levels = 0;
    cg::vk_pool_clear_dirty(v, im_alias2);
    v->import_images_pending = false;
    memset(reinterpret_cast<void *>(uintptr_t(img.addr)), 0x77, 16);
    cg::vk_img_mark_storage(v, img.addr, 16, cg::TEX_CPU_MARK);
    T_CHECK(v->import_merge_pending);
    T_CHECK(v->import_images_pending);
    T_EQ_U64(im_alias2->dirty, 0);

    cascade.trigger_addr = img.addr;
    cascade.cascade_addr = img2.addr;
    cascade.armed = true;
    v->import_images_pending = false;
    T_CHECK(cg::vk_img_merge_pending(v));
    T_CHECK(!cascade.armed);
    T_CHECK(!v->import_merge_pending);
    T_CHECK(!im->owned || im->owned->empty());
    T_CHECK(!im2->owned || im2->owned->empty());
    T_CHECK(im_alias2->dirty != 0);
    T_CHECK(v->import_images_pending);
    be->destroy(v);
}

void import_alias_owner_authority_test() {
    CgCoreConfig cfg{};
    cfg.device = CG_DEVICE_VULKAN, cfg.mem_mode = CG_MEM_IMPORT, cfg.mem_no_placed = 1;
    const CgCoreHost host{nullptr, nullptr, quiet};
    const char *why = nullptr;
    cg::Backend *be = cg::vk_backend_new(&cfg, &host, &why);
    T_CHECK(be);
    if (!be) return;
    auto *v = static_cast<cg::Vk *>(be->self);
    be->pool_add(v, A(0), MEM_BYTES, CG_POOL_CPU_VISIBLE, nullptr);
    if (v->pools.empty() || v->pools[0].kind != cg::POOL_IMPORTED || v->pool_sets.empty()) {
        be->destroy(v);
        return;
    }
    v->strict_import = v->incremental_writeback = v->eager_ready_images = true;

    // Two overlapping BC1 images with different dimensions sharing one physical allocation.
    CgImage small = image(), big = image();
    small.addr = big.addr = A(IMG_OFF + 4 * 65536);
    small.format = big.format = 0x45;   // BC1 RGBA
    small.linear = big.linear = 0;
    small.width = small.height = 128;
    big.width = big.height = 256;
    small.levels = big.levels = 1;
    small.tile_h = 2, big.tile_h = 3;
    small.gob_order = big.gob_order = CG_GOB_SWITCH2;
    cg::LevelLayout Ls{}, Lb{};
    T_CHECK(cg::level_layout(&small, 0, &Ls));
    T_CHECK(cg::level_layout(&big, 0, &Lb));
    small.size = small.layer_size = Ls.size;
    big.size = big.layer_size = Lb.size;

    // 1. Register big FIRST with a distinct initial pattern (0x55) so we prove GPU texels actually update.
    memset(reinterpret_cast<void *>(uintptr_t(big.addr)), 0x55, big.size);
    const CgView view = whole();
    cg::Bindless bt;
    bt.set_texture(12, &big, &view);
    static const std::vector<uint32_t> empty, slot12 = {12};
    cg::vk_cmd_begin(v);
    cg::vk_pool_sync(v, v->cur_cb, bt, &slot12);
    T_EQ_U64(cg::vk_cmd_submit(v, 1, true), VK_SUCCESS);
    T_CHECK(cg::vk_mem_import_cpu(v, v->seq_submitted, cg::IMPORT_WAIT_CPU_READ));
    cg::Img *im_big = v->pool_img[12];
    T_CHECK(im_big && !im_big->dirty);
    if (!im_big) { be->destroy(v); return; }

    // Upload small with pattern small_want onto GPU.
    std::vector<uint8_t> small_want((size_t)Ls.row_bytes * Ls.h);
    for (size_t i = 0; i < small_want.size(); ++i) small_want[i] = (uint8_t)(((i * 29 + 7) % 240) + 1);
    cg::swizzle(&small, Ls, reinterpret_cast<uint8_t *>(uintptr_t(small.addr)), 0, 1,
                small_want.data(), Ls.row_bytes, small_want.size());
    cg::Img *im_small = cg::vk_img_get(v, &small, 0);
    T_CHECK(im_small);
    if (!im_small) { be->destroy(v); return; }
    cg::vk_cmd_begin(v);
    T_CHECK(cg::vk_img_prepare(v, v->cur_cb, im_small));
    T_EQ_U64(cg::vk_cmd_submit(v, 2, true), VK_SUCCESS);
    T_CHECK(cg::vk_mem_import_cpu(v, v->seq_submitted, cg::IMPORT_WAIT_CPU_READ));

    // Compute expected linear BC1 bytes of big after small's swizzled backing replaces [0, small.size).
    std::vector<uint8_t> expected_backing(big.size, 0x55);
    cg::swizzle(&small, Ls, expected_backing.data(), 0, 1, small_want.data(), Ls.row_bytes, small_want.size());
    std::vector<uint8_t> big_want((size_t)Lb.row_bytes * Lb.h);
    cg::deswizzle(&big, Lb, expected_backing.data(), 0, 1, big_want.data(), Lb.row_bytes, big_want.size());

    // Clobber guest backing with stale 0xee and declare small GPU-owned: clean alias big must be dirtied.
    memset(reinterpret_cast<void *>(uintptr_t(small.addr)), 0xee, small.size);
    v->import_images_pending = false;
    cg::vk_img_gpu_wrote(v, im_small, 0);
    T_CHECK(im_big->dirty != 0);
    T_CHECK(v->pool_dirty_images.count(12) != 0);
    T_CHECK(v->import_images_pending);

    // 2. Eager no-wait sweep must DEFER big with incremental_writeback enabled.
    cg::vk_cmd_begin(v);
    cg::vk_pool_sync(v, v->cur_cb, bt, &empty, true);
    T_CHECK(im_big->dirty != 0);
    T_CHECK(im_small->owned && !im_small->owned->empty());
    T_CHECK(v->import_images_pending);
    T_EQ_U64(cg::vk_cmd_submit(v, 3, true), VK_SUCCESS);
    T_CHECK(cg::vk_mem_import_cpu(v, v->seq_submitted, cg::IMPORT_WAIT_CPU_READ));

    // 3. Demand prepare must materialize small first, then upload big's GPU texels from materialized bytes.
    cg::vk_cmd_begin(v);
    cg::vk_pool_sync(v, v->cur_cb, bt, &slot12, false);
    T_CHECK(!im_big->dirty);
    T_CHECK(!im_small->owned || im_small->owned->empty());
    T_EQ_U64(cg::vk_cmd_submit(v, 4, true), VK_SUCCESS);
    T_CHECK(cg::vk_mem_import_cpu(v, v->seq_submitted, cg::IMPORT_WAIT_CPU_READ));

    std::vector<uint8_t> big_gpu(big_want.size(), 0);
    const CgRegion big_r{0, 0, 0, (int)big.width, (int)big.height, 1};
    T_CHECK(cg::vk_img_read(v, &big, &view, &big_r, big_gpu.data(), Lb.row_bytes, big_gpu.size(), false));
    T_CHECK(big_gpu == big_want);

    // 3b. The coarse hazard publishes immediately. Alias lookup must still defer with wb_any forced to zero.
    v->incremental_writeback = false;
    cg::vk_img_write_back_mark(v);
    T_EQ_U64(__atomic_load_n(&v->wb_any, __ATOMIC_RELAXED), 0);
    memset(reinterpret_cast<void *>(uintptr_t(small.addr)), 0xdd, small.size);
    cg::vk_img_gpu_wrote(v, im_small, 0);
    T_EQ_U64(__atomic_load_n(&v->wb_any, __ATOMIC_RELAXED), 1);
    T_CHECK(cg::vk_may_write_back(v, small.addr, 1));
    __atomic_store_n(&v->wb_any, 0, __ATOMIC_RELAXED);
    T_CHECK(im_big->dirty != 0);
    cg::vk_cmd_begin(v);
    cg::vk_pool_sync(v, v->cur_cb, bt, &empty, true);
    T_CHECK(im_big->dirty != 0);
    T_CHECK(im_small->owned && !im_small->owned->empty());
    T_EQ_U64(cg::vk_cmd_submit(v, 5, true), VK_SUCCESS);
    T_CHECK(cg::vk_mem_import_cpu(v, v->seq_submitted, cg::IMPORT_WAIT_CPU_READ));
    cg::vk_cmd_begin(v);
    cg::vk_pool_sync(v, v->cur_cb, bt, &slot12, false);
    T_CHECK(!im_big->dirty);
    T_CHECK(!im_small->owned || im_small->owned->empty());
    T_EQ_U64(cg::vk_cmd_submit(v, 6, true), VK_SUCCESS);
    T_CHECK(cg::vk_mem_import_cpu(v, v->seq_submitted, cg::IMPORT_WAIT_CPU_READ));
    v->incremental_writeback = true;

    // 4. Simultaneous GPU-owned aliases A (order 1) and B (order 2): sampling A must observe B's newer bytes.
    CgImage img_a = image(), img_b = image();
    img_a.addr = img_b.addr = A(IMG_OFF + 6 * 65536);
    img_b.format = 0x99;   // BGRA8_UNORM alias over same physical bytes as RGBA8_UNORM img_a
    bt.set_texture(13, &img_a, &view);
    bt.set_texture(14, &img_b, &view);
    static const std::vector<uint32_t> slot13 = {13}, both1314 = {13, 14};
    memset(reinterpret_cast<void *>(uintptr_t(img_a.addr)), 0x11, img_a.size);
    cg::vk_cmd_begin(v);
    cg::vk_pool_sync(v, v->cur_cb, bt, &both1314, false);
    T_EQ_U64(cg::vk_cmd_submit(v, 7, true), VK_SUCCESS);
    T_CHECK(cg::vk_mem_import_cpu(v, v->seq_submitted, cg::IMPORT_WAIT_CPU_READ));
    cg::Img *im_a = v->pool_img[13], *im_b = v->pool_img[14];
    T_CHECK(im_a && im_b);
    if (!im_a || !im_b) { be->destroy(v); return; }
    std::vector<uint8_t> aa_texels(img_a.size, 0xaa), bb_texels(img_b.size, 0xbb);
    T_CHECK(cg::vk_img_restore(v, &img_a, 1, aa_texels.data(), aa_texels.size()));
    T_CHECK(cg::vk_img_restore(v, &img_b, 1, bb_texels.data(), bb_texels.size()));
    cg::vk_img_gpu_wrote(v, im_a, 0);   // A owns with order 1
    v->import_images_pending = false;
    cg::vk_img_gpu_wrote(v, im_b, 0);   // B owns with order 2 without retiring A first
    T_CHECK(im_a->owned && !im_a->owned->empty());
    T_CHECK(im_b->owned && !im_b->owned->empty());
    T_CHECK(im_a->dirty != 0);
    T_CHECK(v->pool_dirty_images.count(13) != 0);
    T_CHECK(v->import_images_pending);

    cg::vk_cmd_begin(v);
    cg::vk_pool_sync(v, v->cur_cb, bt, &slot13, false);
    T_CHECK(!im_a->dirty);
    T_EQ_U64(cg::vk_cmd_submit(v, 8, true), VK_SUCCESS);
    T_CHECK(cg::vk_mem_import_cpu(v, v->seq_submitted, cg::IMPORT_WAIT_CPU_READ));
    uint8_t px_a[4]{};
    const CgRegion r1{0, 0, 0, 1, 1, 1};
    T_CHECK(cg::vk_img_read(v, &img_a, &view, &r1, px_a, 4, 4, false));
    T_EQ_U64(px_a[0], 0xbb);
    T_EQ_U64(px_a[3], 0xbb);

    // 5. Deferred pool retirement must not double-decrement owned_subresources and hide a surviving owner.
    CgImage doomed = image(), keeper = image(), keeper_alias = image();
    doomed.addr = A(IMG_OFF + 10 * 65536);
    keeper.addr = keeper_alias.addr = A(IMG_OFF + 12 * 65536);
    keeper_alias.format = 0x99;
    memset(reinterpret_cast<void *>(uintptr_t(doomed.addr)), 0x22, doomed.size);
    memset(reinterpret_cast<void *>(uintptr_t(keeper.addr)), 0x66, keeper.size);
    bt.set_texture(15, &keeper_alias, &view);
    static const std::vector<uint32_t> slot15 = {15};
    cg::Img *im_doomed = cg::vk_img_get(v, &doomed, 0);
    cg::Img *im_keeper = cg::vk_img_get(v, &keeper, 0);
    T_CHECK(im_doomed && im_keeper);
    if (im_doomed && im_keeper) {
        cg::vk_cmd_begin(v);
        T_CHECK(cg::vk_img_prepare(v, v->cur_cb, im_doomed));
        T_CHECK(cg::vk_img_prepare(v, v->cur_cb, im_keeper));
        cg::vk_pool_sync(v, v->cur_cb, bt, &slot15, false);
        T_EQ_U64(cg::vk_cmd_submit(v, 9, true), VK_SUCCESS);
        T_CHECK(cg::vk_mem_import_cpu(v, v->seq_submitted, cg::IMPORT_WAIT_CPU_READ));
        cg::vk_img_gpu_wrote(v, im_doomed, 0);
        cg::vk_img_gpu_wrote(v, im_keeper, 0);
        T_EQ_U64(v->owned_subresources, 2);
        std::vector<cg::Img *> retired;
        cg::vk_img_purge_range(v, doomed.addr, doomed.size, &retired);
        T_EQ_U64(retired.size(), 1);
        T_EQ_U64(v->owned_subresources, 1);
        for (cg::Img *dead : retired) cg::vk_img_destroy(v, dead);
        T_EQ_U64(v->owned_subresources, 1);   // must NOT drop to 0 on reclamation!
        memset(reinterpret_cast<void *>(uintptr_t(keeper.addr)), 0xee, keeper.size);
        cg::vk_cmd_begin(v);
        cg::vk_pool_sync(v, v->cur_cb, bt, &empty, true);
        T_CHECK(v->pool_img[15]->dirty != 0);
        cg::vk_pool_sync(v, v->cur_cb, bt, &slot15, false);
        T_CHECK(!v->pool_img[15]->dirty);
        T_EQ_U64(cg::vk_cmd_submit(v, 10, true), VK_SUCCESS);
        T_CHECK(cg::vk_mem_import_cpu(v, v->seq_submitted, cg::IMPORT_WAIT_CPU_READ));
        uint8_t px_k[4]{};
        T_CHECK(cg::vk_img_read(v, &keeper_alias, &view, &r1, px_k, 4, 4, false));
        T_EQ_U64(px_k[0], 0x66);
    }
    be->destroy(v);
}

void import_overlap_attachment_load_test() {
    CgCoreConfig cfg{};
    cfg.device = CG_DEVICE_VULKAN, cfg.mem_mode = CG_MEM_IMPORT, cfg.mem_no_placed = 1;
    const CgCoreHost host{nullptr, nullptr, quiet};
    const char *why = nullptr;
    cg::Backend *be = cg::vk_backend_new(&cfg, &host, &why);
    T_CHECK(be);
    if (!be) return;
    auto *v = static_cast<cg::Vk *>(be->self);
    be->pool_add(v, A(0), MEM_BYTES, CG_POOL_CPU_VISIBLE, nullptr);
    if (v->pools.empty() || v->pools[0].kind != cg::POOL_IMPORTED) {
        be->destroy(v);
        return;
    }
    v->strict_import = v->incremental_writeback = true;
    // Two distinct render-target images sharing the same physical bytes (RGBA8_UNORM vs BGRA8_UNORM).
    CgImage rt_a = image(), rt_b = image();
    rt_a.addr = rt_b.addr = A(IMG_OFF + 8 * 65536);
    rt_b.format = 0x99;
    memset(reinterpret_cast<void *>(uintptr_t(rt_a.addr)), 0, rt_a.size);
    const CgView vw = whole();

    // Two passes in a single batch: Pass 1 clears A (taking GPU ownership and dirtying B);
    // Pass 2 starts on B with LOAD (no clear) and scissored clear, verifying B is prepared rather than skipped.
    r.start();
    CgRecTargets *t1 = r.put<CgRecTargets>(CG_REC_TARGETS);
    t1->ncolor = 1, t1->has_color[0] = 1, t1->color[0] = rt_a, t1->color_view[0] = vw;
    CgRecClearColor *cl = r.put<CgRecClearColor>(CG_REC_CLEAR_COLOR);
    cl->slot = 0, cl->mask = 0xf, cl->c.f[0] = 0.25f, cl->c.f[1] = 0.5f, cl->c.f[2] = 0.75f, cl->c.f[3] = 1.0f;

    CgRecTargets *t2 = r.put<CgRecTargets>(CG_REC_TARGETS);
    t2->ncolor = 1, t2->has_color[0] = 1, t2->color[0] = rt_b, t2->color_view[0] = vw;
    CgRecScissors *sc = r.put<CgRecScissors>(CG_REC_SCISSORS);
    sc->first = 0, sc->n = 1, sc->r[0][0] = 0, sc->r[0][1] = 0, sc->r[0][2] = 16, sc->r[0][3] = 16;
    CgRecClearColor *cl2 = r.put<CgRecClearColor>(CG_REC_CLEAR_COLOR);
    cl2->slot = 0, cl2->mask = 0xf, cl2->c.f[0] = 0.0f, cl2->c.f[1] = 0.0f, cl2->c.f[2] = 1.0f, cl2->c.f[3] = 1.0f;

    cg::Bindless bt;
    cg::Batch batch{};
    T_EQ_U64(execute_records(be, bt, 1, nullptr, &batch, true), 0);
    T_EQ_U64(batch.draws_skipped, 0);

    std::vector<uint8_t> px(rt_b.size, 0);
    const CgRegion all{0, 0, 0, 64, 64, 1};
    T_CHECK(be->read_image(v, &rt_b, &vw, &all, px.data(), rt_b.stride, px.size()));
    // Top-left (0,0) was cleared by Pass 2 on BGRA8 (B=255, G=0, R=0, A=255); outside scissor (32,32) retains Pass 1's bytes!
    T_EQ_U64(px[0], 255);
    T_EQ_U64(px[1], 0);
    T_EQ_U64(px[2], 0);
    const uint8_t *p32 = px.data() + (32 * 64 + 32) * 4;
    T_CHECK(p32[0] >= 60 && p32[0] <= 68);    // byte 0 = 0.25 * 255 = 64
    T_CHECK(p32[1] >= 124 && p32[1] <= 132);  // byte 1 = 0.50 * 255 = 128
    T_CHECK(p32[2] >= 188 && p32[2] <= 196);  // byte 2 = 0.75 * 255 = 191
    T_EQ_U64(p32[3], 255);

    // 2. Two-attachment LOAD pass: attachment 0 (A) is clean when first checked; preparing attachment 1 (B)
    // materializes B's alias owner on the same 4096-byte page and collects a page mark that dirties A.
    // Re-checking attachments must refresh A rather than retiring A's upload and keeping stale pixels.
    const uint64_t shared_page = A(IMG_OFF + 18 * 65536);
    CgImage att_a = image(), att_b_owner = image(), att_b = image();
    att_a.addr = shared_page;
    att_a.width = att_a.height = 16, att_a.stride = 64, att_a.size = att_a.layer_size = 1024;
    att_b_owner = att_a;
    att_b_owner.addr = shared_page + 2048;   // same 4096-byte page, disjoint from att_a
    att_b = att_b_owner;
    att_b.format = 0x99;                     // alias sharing att_b_owner's physical bytes

    // Prepare att_a (RED) and att_b_owner (BLUE) + att_b initially so att_a is clean on GPU.
    for (uint32_t i = 0; i < 16 * 16; ++i) {
        uint8_t *pa = reinterpret_cast<uint8_t *>(uintptr_t(att_a.addr)) + i * 4;
        pa[0] = 255, pa[1] = 0, pa[2] = 0, pa[3] = 255;
        uint8_t *pb = reinterpret_cast<uint8_t *>(uintptr_t(att_b_owner.addr)) + i * 4;
        pb[0] = 0, pb[1] = 0, pb[2] = 255, pb[3] = 255;
    }
    cg::Img *im_att_a = cg::vk_img_get(v, &att_a, 0);
    cg::Img *im_att_b_owner = cg::vk_img_get(v, &att_b_owner, 0);
    cg::Img *im_att_b = cg::vk_img_get(v, &att_b, 0);
    T_CHECK(im_att_a && im_att_b_owner && im_att_b);
    if (im_att_a && im_att_b_owner && im_att_b) {
        cg::vk_cmd_begin(v);
        T_CHECK(cg::vk_img_prepare(v, v->cur_cb, im_att_a));
        T_CHECK(cg::vk_img_prepare(v, v->cur_cb, im_att_b_owner));
        T_CHECK(cg::vk_img_prepare(v, v->cur_cb, im_att_b));
        T_EQ_U64(cg::vk_cmd_submit(v, 2, true), VK_SUCCESS);
        T_CHECK(cg::vk_mem_import_cpu(v, v->seq_submitted, cg::IMPORT_WAIT_CPU_READ));
        T_EQ_U64(im_att_a->dirty, 0);
        T_EQ_U64(im_att_b->dirty, 0);

        // Leave att_a and att_b clean through batch-wide prepare_images; Pass 1's clear of att_b_owner
        // creates the owner and dirties att_b right before Pass 2 begins!
        // Update att_a's guest backing to GREEN; deliver the page mark only when Pass 2's begin_rendering
        // prepares att_b (slot 1) after already checking clean att_a (slot 0).
        for (uint32_t i = 0; i < 16 * 16; ++i) {
            uint8_t *pa = reinterpret_cast<uint8_t *>(uintptr_t(att_a.addr)) + i * 4;
            pa[0] = 0, pa[1] = 255, pa[2] = 0, pa[3] = 255;
        }
        // Pass 1 clears att_b_owner (making att_b dirty AFTER prepare_images, right before Pass 2);
        // Pass 2 has 2 LOAD attachments: att_a (slot 0, clean at entry) and att_b (slot 1, dirty at entry).
        // Scissored clear on slot 0 touches (0..4, 0..4) only so slot 0 is stored and pixel (12, 12) is untouched.
        r.start();
        CgRecTargets *tp1 = r.put<CgRecTargets>(CG_REC_TARGETS);
        tp1->ncolor = 1, tp1->has_color[0] = 1, tp1->color[0] = att_b_owner, tp1->color_view[0] = vw;
        CgRecClearColor *cp1 = r.put<CgRecClearColor>(CG_REC_CLEAR_COLOR);
        cp1->slot = 0, cp1->mask = 0xf, cp1->c.f[0] = 0.0f, cp1->c.f[1] = 0.0f, cp1->c.f[2] = 1.0f, cp1->c.f[3] = 1.0f;

        CgRecTargets *tp2 = r.put<CgRecTargets>(CG_REC_TARGETS);
        tp2->ncolor = 2;
        tp2->has_color[0] = 1, tp2->color[0] = att_a, tp2->color_view[0] = vw;
        tp2->has_color[1] = 1, tp2->color[1] = att_b, tp2->color_view[1] = vw;
        CgRecScissors *sc3 = r.put<CgRecScissors>(CG_REC_SCISSORS);
        sc3->first = 0, sc3->n = 1, sc3->r[0][0] = 0, sc3->r[0][1] = 0, sc3->r[0][2] = 4, sc3->r[0][3] = 4;
        CgRecClearColor *cp2 = r.put<CgRecClearColor>(CG_REC_CLEAR_COLOR);
        cp2->slot = 0, cp2->mask = 0xf, cp2->c.f[0] = 0.0f, cp2->c.f[1] = 0.0f, cp2->c.f[2] = 1.0f, cp2->c.f[3] = 1.0f;

        struct AttPageMark { uint64_t page; uint32_t seen; bool armed; } apm{shared_page, 0, true};
        v->host.user = &apm;
        v->host.written = [](void *u, uint64_t addr, uint64_t size, uint64_t *pages, uint64_t max) -> uint64_t {
            auto *m = static_cast<AttPageMark *>(u);
            if (!m->armed || !max) return 0;
            if (addr <= m->page && m->page < addr + size) {
                if (++m->seen < 2) return 0;
                m->armed = false;
                pages[0] = m->page;
                return 1;
            }
            return 0;
        };
        cg::Batch batch2{};
        T_EQ_U64(execute_records(be, bt, 3, nullptr, &batch2, true), 0);
        T_CHECK(!apm.armed);
        uint8_t px_a[16 * 16 * 4]{};
        const CgRegion r16{0, 0, 0, 16, 16, 1};
        T_CHECK(be->read_image(v, &att_a, &vw, &r16, px_a, att_a.stride, sizeof px_a));
        // Inside scissor (0, 0) must be BLUE (confirming Pass 2 executed); untouched (12, 12) must be GREEN!
        T_EQ_U64(px_a[0], 0);
        T_EQ_U64(px_a[1], 0);
        T_EQ_U64(px_a[2], 255);
        T_EQ_U64(px_a[3], 255);
        const uint8_t *p12 = px_a + (12 * 16 + 12) * 4;
        T_EQ_U64(p12[0], 0);
        T_EQ_U64(p12[1], 255);
        T_EQ_U64(p12[2], 0);
        T_EQ_U64(p12[3], 255);
    }
    be->destroy(v);
}

void import_demand_prep_convergence_test() {
    struct PageMark {
        uint64_t page = 0;
        bool armed = false;
    } mark;
    CgCoreConfig cfg{};
    cfg.device = CG_DEVICE_VULKAN, cfg.mem_mode = CG_MEM_IMPORT, cfg.mem_no_placed = 1, cfg.sync_pipelines = 1;
    const CgCoreHost host{
        &mark,
        [](void *u, uint64_t addr, uint64_t size, uint64_t *pages, uint64_t max) -> uint64_t {
            auto *m = static_cast<PageMark *>(u);
            if (!m->armed || !max) return 0;
            if (addr <= m->page && m->page < addr + size) {
                m->armed = false;
                pages[0] = m->page;
                return 1;
            }
            return 0;
        },
        quiet};
    const char *why = nullptr;
    cg::Backend *be = cg::vk_backend_new(&cfg, &host, &why);
    T_CHECK(be);
    if (!be) return;
    auto *v = static_cast<cg::Vk *>(be->self);
    be->pool_add(v, A(0), MEM_BYTES, CG_POOL_CPU_VISIBLE, nullptr);
    if (v->pools.empty() || v->pools[0].kind != cg::POOL_IMPORTED || v->pool_sets.empty()) {
        be->destroy(v);
        return;
    }
    v->strict_import = v->incremental_writeback = true;
    v->eager_ready_images = false;
    cg::ProgramsConfig pc{};
    pc.sync = 1, pc.build = be->program_build, pc.release = be->program_release, pc.be_self = v;
    cg::Programs *programs = cg::programs_new(pc);
    be->set_programs(v, programs);

    Sph vh(CG_SHADER_VERTEX);
    vh.vtg_in(0), vh.vtg_pos_out();
    Stage vs = make_stage(CG_SHADER_VERTEX, vh.b, {ald(0, 0x80, 4), ast(0x70, 0, 4)});
    Sph ph(CG_SHADER_FRAGMENT);
    ph.b[0x48] |= 0xf;
    // Sample handle c[3][0] (dirty alias_a) into R4..R7, and c[3][4] (clean tex_b) into output R0..R3.
    Stage fs = make_stage(CG_SHADER_FRAGMENT, ph.b, {tld_c3(4, 0), tld_c3(0, 1)});
    CgStageCode sc[2] = {{CG_STAGE_VS, vs.ctl.data(), vs.code.data(), (uint32_t)vs.code.size(), (uint32_t)vs.ctl.size()},
                         {CG_STAGE_FS, fs.ctl.data(), fs.code.data(), (uint32_t)fs.code.size(), (uint32_t)fs.ctl.size()}};
    const uint32_t prog = cg::programs_add(programs, sc, 2);
    T_CHECK(cg::programs_ready(programs, cg::programs_get(programs, prog), 1));

    const uint64_t page = A(IMG_OFF + 14 * 65536);
    CgImage owner_a = image(), alias_a = image(), tex_b = image(), rt = image();
    owner_a.addr = alias_a.addr = page;
    owner_a.width = owner_a.height = alias_a.width = alias_a.height = 16;
    owner_a.stride = alias_a.stride = 64;
    owner_a.size = owner_a.layer_size = alias_a.size = alias_a.layer_size = 1024;
    alias_a.format = 0x99;
    tex_b = owner_a;
    tex_b.addr = page + 2048;   // same 4096-byte page as owner_a, disjoint bytes
    rt.addr = A(IMG_OFF + 16 * 65536);

    // Fill owner_a with blue and tex_b with RED initially; prepare all three so tex_b is clean on GPU.
    for (uint32_t i = 0; i < 16 * 16; ++i) {
        uint8_t *pa = reinterpret_cast<uint8_t *>(uintptr_t(owner_a.addr)) + i * 4;
        pa[0] = 0, pa[1] = 0, pa[2] = 255, pa[3] = 255;
        uint8_t *pb = reinterpret_cast<uint8_t *>(uintptr_t(tex_b.addr)) + i * 4;
        pb[0] = 255, pb[1] = 0, pb[2] = 0, pb[3] = 255;
    }
    const CgView vw = whole();
    cg::Bindless bt;
    // Put initially clean tex_b in LOWER slot (19) and dirty alias_a in HIGHER slot (20) so full-pool
    // ascending-order walks also verify re-walking when preparing slot 20 dirties lower slot 19.
    constexpr uint32_t slot_b = 19, slot_a = 20;
    bt.set_texture(slot_b, &tex_b, &vw);
    bt.set_texture(slot_a, &alias_a, &vw);
    static const std::vector<uint32_t> both = {slot_b, slot_a};
    cg::Img *im_owner_a = cg::vk_img_get(v, &owner_a, 0);
    T_CHECK(im_owner_a);
    if (!im_owner_a) { cg::programs_stop(programs); cg::programs_free(programs); be->destroy(v); return; }
    cg::vk_cmd_begin(v);
    T_CHECK(cg::vk_img_prepare(v, v->cur_cb, im_owner_a));
    cg::vk_pool_sync(v, v->cur_cb, bt, &both, false);
    T_EQ_U64(cg::vk_cmd_submit(v, 1, true), VK_SUCCESS);
    T_CHECK(cg::vk_mem_import_cpu(v, v->seq_submitted, cg::IMPORT_WAIT_CPU_READ));
    T_CHECK(!v->pool_img[slot_a]->dirty && !v->pool_img[slot_b]->dirty);

    // Give owner_a GPU ownership -> dirties alias_a (slot_a), while tex_b (slot_b) stays clean.
    cg::vk_img_gpu_wrote(v, im_owner_a, 0);
    T_CHECK(v->pool_img[slot_a]->dirty != 0);
    T_EQ_U64(v->pool_img[slot_b]->dirty, 0);

    // Update tex_b to GREEN in guest RAM; the page mark will only be delivered during owner_a's writeback!
    for (uint32_t i = 0; i < 16 * 16; ++i) {
        uint8_t *pb = reinterpret_cast<uint8_t *>(uintptr_t(tex_b.addr)) + i * 4;
        pb[0] = 0, pb[1] = 255, pb[2] = 0, pb[3] = 255;
    }
    const uint64_t VB = 3 << 20, UB = (3 << 20) + 4096;
    const float verts[3][4] = {{-1, -1, 0, 1}, {3, -1, 0, 1}, {-1, 3, 0, 1}};
    memcpy(mem + VB, verts, sizeof verts);
    const uint32_t handles[2] = {slot_a, slot_b};
    memcpy(mem + UB, handles, sizeof handles);

    r.start();
    CgRecTargets *t = r.put<CgRecTargets>(CG_REC_TARGETS);
    t->ncolor = 1, t->has_color[0] = 1, t->color[0] = rt, t->color_view[0] = vw;
    CgRecClearColor *cl = r.put<CgRecClearColor>(CG_REC_CLEAR_COLOR);
    cl->slot = 0, cl->mask = 0xf;
    CgRecViewports *vp = r.put<CgRecViewports>(CG_REC_VIEWPORTS);
    vp->first = 0, vp->n = 1, vp->v[0][2] = vp->v[0][3] = 64;
    CgRecVattr *va = r.put<CgRecVattr>(CG_REC_VATTR);
    va->first = 0, va->n = 1, va->a[0] = CgVattr{0x2e, 0, 0};
    CgRecVstream *vst = r.put<CgRecVstream>(CG_REC_VSTREAM);
    vst->first = 0, vst->n = 1, vst->stride[0] = 16;
    CgRecVbuf *vb = r.put<CgRecVbuf>(CG_REC_VBUF);
    vb->first = 0, vb->n = 1, vb->r[0] = {A(VB), sizeof verts};
    CgRecBuf *ub = r.put<CgRecBuf>(CG_REC_UBO);
    ub->stage = CG_STAGE_FS, ub->index = 0, ub->r = {A(UB), 256};
    CgRecProgram *pr = r.put<CgRecProgram>(CG_REC_PROGRAM);
    pr->program = prog, pr->stages = 1 | 2;
    draw();

    // Arm the page mark ONLY for demand writeback inside execute_records (suppress initial vk_img_collect_marks).
    mark.page = page;
    mark.armed = false;
    // Note: execute_records runs vk_img_collect_marks at submit start; arm via a write-back mark on owner_a's page
    // after preparing rt? Instead, check direct refresh by arming mark right after owner_a's page is skipped at start:
    // Use a separate page check: vk_img_collect_marks queries the coalesced image range starting at page,
    // whereas write_owned_storage queries exact [owner_a.addr, owner_a.addr + owner_a.size) with size == 1024!
    cg::Batch batch{};
    // Skip the batch-start vk_img_collect_marks query on `page` (call 1), then report `page`
    // on call 2 when demand preparation of alias_a runs write_owned_storage inside the draw.
    struct ExactWritebackMark {
        uint64_t page;
        uint32_t seen;
        bool armed;
    } exact{page, 0, true};
    v->host.user = &exact;
    v->host.written = [](void *u, uint64_t addr, uint64_t size, uint64_t *pages, uint64_t max) -> uint64_t {
        auto *m = static_cast<ExactWritebackMark *>(u);
        if (!m->armed || !max) return 0;
        if (addr <= m->page && m->page < addr + size) {
            if (++m->seen < 2) return 0;
            m->armed = false;
            pages[0] = m->page;
            return 1;
        }
        return 0;
    };
    T_EQ_U64(execute_records(be, bt, 2, programs, &batch, true), 0);
    T_CHECK(!exact.armed);
    uint8_t px[4]{};
    const CgRegion r1{32, 32, 0, 1, 1, 1};
    T_CHECK(be->read_image(v, &rt, &vw, &r1, px, 4, 4));
    // Same draw MUST have converged and sampled GREEN (0, 255, 0, 255) from tex_b, NOT stale RED!
    T_EQ_U64(px[0], 0);
    T_EQ_U64(px[1], 255);
    T_EQ_U64(px[2], 0);
    T_EQ_U64(px[3], 255);

    // 2. Unresolved-handle (!known) full-pool walk: mark the program as having storage writes so
    // import_program_views returns false (!known); preparing higher slot 20 triggers write_owned_storage
    // and dirties lower slot 19 (tex_b -> YELLOW), so full-pool walk must re-walk before the draw.
    cg::vk_img_gpu_wrote(v, im_owner_a, 0);
    T_CHECK(v->pool_img[slot_a]->dirty != 0);
    T_EQ_U64(v->pool_img[slot_b]->dirty, 0);
    for (uint32_t i = 0; i < 16 * 16; ++i) {
        uint8_t *pb = reinterpret_cast<uint8_t *>(uintptr_t(tex_b.addr)) + i * 4;
        pb[0] = 255, pb[1] = 255, pb[2] = 0, pb[3] = 255;   // YELLOW
    }
    r.start();
    CgRecTargets *t2 = r.put<CgRecTargets>(CG_REC_TARGETS);
    t2->ncolor = 1, t2->has_color[0] = 1, t2->color[0] = rt, t2->color_view[0] = vw;
    CgRecClearColor *cl2 = r.put<CgRecClearColor>(CG_REC_CLEAR_COLOR);
    cl2->slot = 0, cl2->mask = 0xf;
    CgRecViewports *vp2 = r.put<CgRecViewports>(CG_REC_VIEWPORTS);
    vp2->first = 0, vp2->n = 1, vp2->v[0][2] = vp2->v[0][3] = 64;
    CgRecVattr *va2 = r.put<CgRecVattr>(CG_REC_VATTR);
    va2->first = 0, va2->n = 1, va2->a[0] = CgVattr{0x2e, 0, 0};
    CgRecVstream *vst2 = r.put<CgRecVstream>(CG_REC_VSTREAM);
    vst2->first = 0, vst2->n = 1, vst2->stride[0] = 16;
    CgRecVbuf *vb2 = r.put<CgRecVbuf>(CG_REC_VBUF);
    vb2->first = 0, vb2->n = 1, vb2->r[0] = {A(VB), sizeof verts};
    CgRecBuf *ub2 = r.put<CgRecBuf>(CG_REC_UBO);
    ub2->stage = CG_STAGE_FS, ub2->index = 0, ub2->r = {A(UB), 256};
    CgRecProgram *pr2 = r.put<CgRecProgram>(CG_REC_PROGRAM);
    pr2->program = prog, pr2->stages = 1 | 2;
    draw();

    exact = {page, 0, true};
    auto *vp_obj = static_cast<cg::VkProg *>(cg::programs_get(programs, prog)->be);
    vp_obj->mirror_storage_writes = 1;
    cg::Batch batch2{};
    T_EQ_U64(execute_records(be, bt, 3, programs, &batch2, true), 0);
    vp_obj->mirror_storage_writes = 0;
    T_CHECK(!exact.armed);
    T_CHECK(be->read_image(v, &rt, &vw, &r1, px, 4, 4));
    // Full-pool walk (!known) MUST re-walk after slot 20 dirtied lower slot 19 and render YELLOW (255, 255, 0, 255)!
    T_EQ_U64(px[0], 255);
    T_EQ_U64(px[1], 255);
    T_EQ_U64(px[2], 0);
    T_EQ_U64(px[3], 255);
    cg::programs_stop(programs);
    cg::programs_free(programs);
    be->destroy(v);
}

int main(int argc, char **argv) {
    if (argc == 2 && !strcmp(argv[1], "--subgroup-only")) {
        subgroup_spirv_test();
        subgroup_pipeline_test();
        return T_DONE();
    }
#ifndef __PROSPERO__
    if (argc == 2 && !strcmp(argv[1], "--scoped-barriers-diag")) {
        mem = static_cast<uint8_t *>(mirror_guest_memory(MEM_BYTES));
        if (mem) scoped_barriers_test(true);
        return T_DONE();
    }
#endif
    const bool import_only = argc == 2 && !strcmp(argv[1], "--ps5-import-only");
    if (argc == 2 && !strcmp(argv[1], "--pool-replay-only")) {
        pool_replay_test();
        return T_DONE();
    }
    for (bool strict : {false, true}) {
        descriptor_pool_hint_test(strict);
        index_pool_span_test(strict);
        storage_descriptor_cache_test(strict);
    }
    vertex_pool_span_test();
    image_level_layout_cache_test();
    writeback_capability_test();
    strict_writeback_pool_reindex_test();
    import_copy_coverage_test();
    desktop_import_ranges_test();
    import_texel_order_test();   // needs no imported pool: it drives the slot arrays directly
    import_texel_index_selection_test();
#ifndef __PROSPERO__
    command_slot_failure_test();
    if (!import_only) retirement_failure_test();
#endif
    const char *shader_bounds = getenv("CG_VK_SHADER_BOUNDS");
    const bool bounds = shader_bounds && atoi(shader_bounds) != 0;
    if (!import_only) {
        subgroup_spirv_test();
        vertex_binding_test();
        precheck_set_test();
        precheck_clean_key_test();
        pool_mru_idle_test();
        pool_replay_test();
    }
    setvbuf(stdout, nullptr, _IONBF, 0);   // (a run that hangs still shows how far it got)
#ifdef _WIN32   // (MinGW's C runtime has no aligned_alloc)
    mem = (uint8_t *)_aligned_malloc(MEM_BYTES, 65536);
#else
    mem = (uint8_t *)aligned_alloc(65536, MEM_BYTES);
#endif
    memset(mem, 0, MEM_BYTES);
    CgCore *probe = make(0, 0, import_only ? CG_MEM_IMPORT : CG_MEM_AUTO);
    if (!probe) {
        if (import_only) {
            fputs("t_core_vk: PS5 import check requires a working Vulkan device\n", stderr);
            return 1;
        }
        printf("t_core_vk: no Vulkan device for the core: skipped\n");
        return T_DONE();
    }
#ifndef __PROSPERO__
    set_env("CG_VK_GS_BATCH", "0");
    T_CHECK(geometry(1, 1, nullptr, nullptr, 0, nullptr, 0, nullptr, nullptr, 0, GeometryFailure::DescriptorStaging));
    set_env("CG_VK_GS_BATCH", "1");
    T_CHECK(geometry(1, 1, nullptr, nullptr, 0, nullptr, 0, nullptr, nullptr, 5, GeometryFailure::IndexRecovery));
    set_env("CG_VK_GS_BATCH", nullptr);
#endif
    printf("t_core_vk: on %s\n", cg_core_device_name(probe));
    if (!import_only) {
        program_workers_test();   // Translation freezes the host profile, so create the device first.
        program_replay_test();
        subgroup_pipeline_test();
    }
    storage_pool_mru_test();
    barrier_elide_test();
#ifndef __PROSPERO__
    scoped_barriers_test();
    T_CHECK(scoped_barriers_diag_test(argv[0]));
#endif
    dynamic_emit_diff_test();
#ifndef __PROSPERO__
    desktop_import_submit_test();
    layout_failure_test(false);
    layout_failure_test(true);
#endif
    if (import_only) {
        CgCoreMemInfo info{};
        cg_core_mem_info(probe, &info);
        cg_core_destroy(probe);
        if (!info.pools_imported) {
            fputs("t_core_vk: PS5 import check requires VK_EXT_external_memory_host backing\n", stderr);
            return 1;
        }
        set_env("CG_VK_ASYNC_ENCODE", "0");
#ifndef __PROSPERO__
        import_async_failure_test();
#endif
        import_async_order_test();
        writeback_granules_test();
        import_image_mark_fanout_test();
        core_read_into_owned_backing_test();
        strict_writeback_result_test();
        strict_writeback_mixed_pools_test();
        strict_writeback_gpu_only_run_test();
        strict_writeback_gap_start_test();
        strict_writeback_writable_suffix_test();
        virtual_texels_gpu_only_shadow_test();
        strict_writeback_subresources_test();
        strict_attachment_load_drain_test(false);
        strict_attachment_load_drain_test(true);
        strict_pre_own_dirty_mark_test();
        strict_shared_page_cpu_mark_test();
        strict_image_range_limits_test();
        strict_partial_copy_drain_test(false);
        strict_partial_copy_drain_test(true);
#ifndef __PROSPERO__
        deferred_split_copy_test(false);
        deferred_split_copy_test(true);
#endif
        strict_copy_source_seed_test();
        import_standin_descriptor_test();
        import_coarse_ledger_test();
        import_scaled_writer_test();
        import_shader_image_gap_test();
        import_ordered_image_copy_test();
        import_tiled_image_refresh_test();
        for (bool eager : {false, true}) import_texture_consumer_test(eager);
        uint8_t pixels[64 * 64 * 4];
        uint64_t passes, splits;
        handles_case(0, 0, pixels, &passes, &splits, true);
        import_storage_bank_preflight_test();
        import_descriptor_coverage_test();
        import_set0_banks_test();
        for (bool eager : {false, true}) import_handle_readback_test(eager);
        import_clean_views_same_part_write_test();
        import_eager_ready_sweep_test();
        import_fast_texel_writes_test();
        import_bc_writeback_full_extent_test();
        import_pending_and_merge_rearm_test();
        import_alias_owner_authority_test();
        import_overlap_attachment_load_test();
        import_demand_prep_convergence_test();
        gs_sampled_refresh_test();
        import_split_image_test();
        import_idle_eviction_test();
        idle_pool_sync_test(CG_MEM_IMPORT, true);
        import_pool_remove_after_test();
        import_texel_refresh_test();
        return T_DONE();
    }
    cg_core_destroy(probe);
    watch_range_report_test();
    if (argc == 2 && !strcmp(argv[1], "--readback-order-only")) {
        upload_readback_gpu_order_test(false);
        upload_readback_gpu_order_test(true);
        cpu_readback_newest_writer_test();
        return T_DONE();
    }
    if (const char *access = getenv("CG_VK_SHADER_ACCESS_DIAG");
        (!access || atoi(access) == 0) && !cg::submit_profile_enabled && !getenv("CG_VK_DEVICE_DIAG")) {
        CgCoreConfig cfg{};
        cfg.device = CG_DEVICE_VULKAN;
        cg::VkTranslationTarget target{};
        const char *why = "";
        T_CHECK(cg::vk_query_translation(cfg, target, &why));
        T_EQ_U64(target.profile.host.access_diagnostics, 0);
    }
    const char *async_env = getenv("CG_VK_ASYNC_SUBMIT");
    const std::string saved_async = async_env ? async_env : "";
    const char *encode_env = getenv("CG_VK_ASYNC_ENCODE");
    const std::string saved_encode = encode_env ? encode_env : "";
    set_env("CG_VK_ASYNC_ENCODE", "0");
    submit_recorder_handoff_test();
#ifndef __PROSPERO__
    import_async_failure_test();
#endif
    import_async_order_test();
    set_env("CG_VK_ASYNC_ENCODE", saved_encode.empty() ? nullptr : saved_encode.c_str());
    submit_recorder_test(false);
    submit_recorder_test(true);
    encode_snapshot_test(false);
    encode_snapshot_test(true);
    encode_snapshot_test(true, true);
    encode_split_texels_test();
    set_env("CG_VK_ASYNC_ENCODE", saved_encode.empty() ? nullptr : saved_encode.c_str());
    set_env("CG_VK_ASYNC_SUBMIT", saved_async.empty() ? nullptr : saved_async.c_str());
    memset(mem, 0, MEM_BYTES);
    dirty = 1;
    clear_readback();
    gpu_image_snapshot_test();
    clear_d24s8();
    geometry_tests(0);
    geometry_tests(1);
    mesh_tests(0, 0);
    mesh_tests(1, 0);
    mesh_tests(0, 1);
    geometry_layered_test(0);
    geometry_layered_test(1);
    geometry_limits_test(0);
    geometry_limits_test(1);
    nvn2_c1_test();
    nvn2_dispatch_counts_test(bounds);
    shader_written_storage_descriptor_test();
    mirror_draw_descriptor_overwrite_test();
    skip_window_test();
    dispatch_barrier_test();
    pool_ring_test();
    pool_restore_after_clear_test();
    no_cpu_write_test();
    span_query_test(0);
    span_query_test(1 << 20);
    span_query_test(0, true);
    span_query_test(0, true, 256);
    shared_watch_page_test();
    span_gap_test();
    span_staging_retry_test(false);
    span_staging_retry_test(true);
    shared_watch_attribution_test();
    pool_image_retry_alias_test();
    clear_region_mask_test(false);
    clear_region_mask_test(true);
    clear_after_failed_upload_test(false);
    clear_after_failed_upload_test(true);
    attachment_retry_test();
    copy_image_slice_pitch_test();
    astc_creation_retry_test(false);
    astc_creation_retry_test(true);
    astc_guest_push_constants_test();
    shader_object_push_constants_test();
    computed_pooled_refresh_test();
    pool_upload_reuse_test(false);
    pool_upload_reuse_test(true);
    pool_upload_reuse_test(true, true);
    pool_upload_reuse_test(false, true);
    for (bool fast : {false, true})
        for (bool batch : {false, true}) staging_mirror_test(fast, batch);
    submit_profile_test();
    bindless_cbuf_test();
    graphics_c0_test(false);
    graphics_c0_test(true);
    integer_targets_test(0);
    integer_targets_test(1);
    position_invariant_test();
    nan_guard_test(0);
    nan_guard_test(1);
    color_outputs_test(0);
    color_outputs_test(1);
    store_keep_test();
    handles_test();
    fold_test();
    occlusion_test();
    guest_pages_2level_test();
    pool_remove_purges_images_test();
    texel_view_cache_identity_test();
    split_batch_test();
    suballoc_and_evict_test();
    desc_set_fallback_test(CG_MEM_MIRROR);
    desc_set_fallback_test(CG_MEM_IMPORT);
    import_set0_banks_test();
    lazy_pool_test();
    set_env("CG_VK_LAZY_POOLS", "0");   // (the eager copies: made at pool_add)
    lazy_pool_test();
    set_env("CG_VK_LAZY_POOLS", nullptr);
    vertex_limits_test(0);
    vertex_limits_test(1);
    copy_3d_layers_test();
    msaa_resolve_test();
    standin_tests(0);
    standin_tests(1);
    indirect_zero_index_test();
    plat_setenv("CG_VK_PREBUILD_RESIDENCY", "0");   // exercise the shared driver cache
    prebuild_tests(0);
    prebuild_tests(1);
    residency_tests(0);
    residency_tests(1);
    transfers_versions(0);
    transfers_versions(1);
    buffer_readback();
    narrow_barriers(0);
    narrow_barriers(1);
    astc();
    gob_order_upload_test();
    streamed_mip_test();
    mem_modes();
    spare_pools();
    prepared_pool_test();
    readback_order(CG_MEM_MIRROR);
    readback_order(CG_MEM_IMPORT);
    upload_readback_range_test();
    upload_readback_gpu_order_test(false);
    upload_readback_gpu_order_test(true);
    cpu_readback_newest_writer_test();
    invalidate_readback_part_test();
    writeback_granules_test();
    import_image_mark_fanout_test();
    core_read_into_owned_backing_test();
    strict_writeback_result_test();
    strict_writeback_mixed_pools_test();
    strict_writeback_gpu_only_run_test();
    strict_writeback_gap_start_test();
    strict_writeback_writable_suffix_test();
    non_strict_writeback_interior_shadow_test();
    virtual_texels_gpu_only_shadow_test();
    strict_writeback_subresources_test();
    strict_attachment_load_drain_test(false);
    strict_attachment_load_drain_test(true);
    strict_pre_own_dirty_mark_test();
    strict_shared_page_cpu_mark_test();
    strict_unaligned_boundary_overwrite_test();
    strict_host_grain_boundary_test();
    strict_image_range_limits_test();
#if !defined(_WIN32) && !defined(__PROSPERO__)
    strict_writeback_above_bitmap_test();
#endif
    strict_partial_copy_drain_test(false);
    strict_partial_copy_drain_test(true);
#ifndef __PROSPERO__
    deferred_split_copy_test(false);
    deferred_split_copy_test(true);
#endif
    strict_copy_source_seed_test();
    import_standin_descriptor_test();
    import_coarse_ledger_test();
    import_scaled_writer_test();
    import_shader_image_gap_test();
    import_ordered_image_copy_test();
    import_tiled_image_refresh_test();
    for (bool eager : {false, true}) import_texture_consumer_test(eager);
    import_descriptor_coverage_test();
    for (bool eager : {false, true}) import_handle_readback_test(eager);
    import_bc_writeback_full_extent_test();
    import_pending_and_merge_rearm_test();
    import_alias_owner_authority_test();
    import_overlap_attachment_load_test();
    import_demand_prep_convergence_test();
    gs_sampled_refresh_test();
    import_split_image_test();
    import_idle_eviction_test();
    idle_pool_sync_test(CG_MEM_IMPORT, true);
    idle_pool_sync_test(CG_MEM_IMPORT, false);
    idle_pool_sync_test(CG_MEM_MIRROR, false);
    import_pool_remove_after_test();
    pool_fail_test();
    storage_writes_test();
    new_depth_zero_test();
    gather_offsets_test(bounds);
    virtual_pool_test(CG_MEM_MIRROR);
    virtual_pool_test(CG_MEM_IMPORT);
    page_table_retirement_test();
    failed_batch_submit_test();
    mirror_journal_test();
    mirror_spirv_ranges_test();
    typeless_storage_texels_test();
    import_texel_refresh_test();
    mirror_texel_dispatch_test();
    mirror_texel_uniform_test();
    mirror_thread_log_test();
    mirror_mapped_epochs_test();
    mirror_native_progress_test();
    mirror_publication_batch_test();
    wait_stats_test();
    import_gpu_retile_test();
    imported_pool_deferred_retire_test();
    {   // a fresh cache folder per run
        char dir[256];
        snprintf(dir, sizeof dir, "%s/t_core_vk_cache_%d_%llx", getenv("TMPDIR") ? getenv("TMPDIR") : "/tmp", (int)getpid(),
                 run_id());
        if (!astc_native) astc_bc(0, dir), astc_bc(1, dir);
        astc_split_storage_cache_test(dir);
    }
    return T_DONE();
}
