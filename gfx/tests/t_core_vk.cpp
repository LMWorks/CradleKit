// SPDX-License-Identifier: GPL-3.0-or-later
// The graphics core's Vulkan back end without a game and without shaders: clears as load actions read back, buffer
// updates, copies and fills in command order, and versions (gfx/core/pass.cpp) on the GPU: the scratch pool, the copies
// that make and write back versions, and the real bytes after the pass, the same with versions on and off.
// Runs on any Vulkan 1.3 device with VK_KHR_push_descriptor (on the Mac: lavapipe with
// VK_DRIVER_FILES=/opt/homebrew/share/vulkan/icd.d/lvp_icd.aarch64.json, KosmicKrisp or MoltenVK); without one it skips.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "t.h"
#include "cradlegfx/core.h"
#include "cradleio/cio_window.h"

// The gfx tests are not linked with io/ (tools/build.py): the core draws offscreen here (CgCoreConfig.window 0), and
// these weak stand-ins for io/window satisfy the link; when io/ is linked its own definitions win.
extern "C" {
__attribute__((weak)) int cio_window_init(const CioWindowConfig *cfg) { (void)cfg; return 0; }
__attribute__((weak)) int cio_window_main_thread(void) { return 0; }
__attribute__((weak)) int cio_window_vk_extensions(const char **out, int max) { (void)out, (void)max; return 0; }
__attribute__((weak)) int cio_window_open(void) { return 0; }
__attribute__((weak)) VkSurfaceKHR cio_window_surface(VkInstance i, VkPhysicalDevice p, uint32_t f) {
    (void)i, (void)p, (void)f;
    return VK_NULL_HANDLE;
}
__attribute__((weak)) void cio_window_size(int *w, int *h) { *w = 0, *h = 0; }
__attribute__((weak)) void cio_window_mark_dirty(void) {}
__attribute__((weak)) int cio_window_take_dirty(void) { return 0; }
__attribute__((weak)) void cio_window_presented(void) {}
}

namespace {

const uint64_t MEM_BYTES = 4 << 20, IMG_OFF = 1 << 20;
uint8_t *mem;
int dirty = 1;   // the test wrote guest memory since the core last asked

uint64_t written(void *user, uint64_t addr, uint64_t size, uint64_t *pages, uint64_t max) {
    (void)user;
    if (!dirty) return 0;
    uint64_t n = 0;
    for (uint64_t a = addr & ~4095ull; a < addr + size && n < max; a += 4096) pages[n++] = a;
    dirty = 0;
    return n;
}
void quiet(void *user, const char *line) { (void)user, (void)line; }

uint64_t A(uint64_t off) { return (uint64_t)(uintptr_t)mem + off; }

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

void targets() {
    CgRecTargets *t = r.put<CgRecTargets>(CG_REC_TARGETS);
    CgImage i = image();
    t->ncolor = 1, t->has_color[0] = 1, t->color[0] = i, t->color_view[0] = whole();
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

CgCore *make(int no_version, int no_narrow = 0) {
    CgCoreConfig cfg;
    memset(&cfg, 0, sizeof cfg);
    cfg.device = CG_DEVICE_VULKAN, cfg.no_version = no_version, cfg.no_narrow_barriers = no_narrow;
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

// Narrow barriers: a chain of copies (each reads what the one before wrote) keeps its order, a copy and a fill of
// other bytes go without a barrier of their own; the bytes are those of the full-barrier schedule.
void narrow_barriers(int no_narrow) {
    memset(mem, 0, 4096);
    for (int i = 0; i < 16; i++) mem[i] = (uint8_t)(i + 1);
    dirty = 1;
    CgCore *c = make(0, no_narrow);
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
    submit(c);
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

int main(void) {
    mem = (uint8_t *)aligned_alloc(65536, MEM_BYTES);
    memset(mem, 0, MEM_BYTES);
    CgCore *probe = make(0);
    if (!probe) {
        printf("t_core_vk: no Vulkan device for the core: skipped\n");
        return 0;
    }
    printf("t_core_vk: on %s\n", cg_core_device_name(probe));
    cg_core_destroy(probe);
    clear_readback();
    clear_d24s8();
    transfers_versions(0);
    transfers_versions(1);
    narrow_barriers(0);
    narrow_barriers(1);
    astc();
    {   // a fresh cache folder per run
        char dir[256];
        snprintf(dir, sizeof dir, "%s/t_core_vk_cache_%d", getenv("TMPDIR") ? getenv("TMPDIR") : "/tmp", (int)getpid());
        if (!astc_native) astc_bc(0, dir), astc_bc(1, dir);
    }
    return T_DONE();
}
