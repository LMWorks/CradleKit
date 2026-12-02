// SPDX-License-Identifier: GPL-3.0-or-later
// CG_REC_UPSCALE (NVN 2's DLSS evaluation) on a synthetic frame: a 640x360 input colour (a horizontal gradient), its
// depth and zero motion vectors, upscaled onto a 1280x720 output. With DLSS (Windows, an RTX GPU, the Streamline DLLs in
// CG_TEST_DLSS_DIR or next to the test) the evaluation goes through Streamline; anywhere else the filtered copy does.
// Either way the output's 1280x720 must hold the picture: not empty, not black, darker on the left than on the right.
// A process of its own: Streamline is started with the process's first core (vk_dlss.cpp).
#include <stdio.h>
#include <stdlib.h>
#ifdef _WIN32
#include <malloc.h>
#endif
#include <string.h>

#include <vector>

#include "t.h"
#include "cradlegfx/core.h"
#include "cradleio/cio_window.h"
#include "platform.h"

extern "C" {   // (the gfx tests are not linked with io/: offscreen, as t_core_vk)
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

const uint64_t MEM_BYTES = 16 << 20;
uint8_t *mem;
int dirty = 1;
uint64_t written(void *user, uint64_t addr, uint64_t size, uint64_t *pages, uint64_t max) {
    (void)user;
    if (!dirty) return 0;
    uint64_t n = 0;
    for (uint64_t a = addr & ~4095ull; a < addr + size && n < max; a += 4096) pages[n++] = a;
    dirty = 0;
    return n;
}
void log_line(void *user, const char *line) {
    (void)user;
    if (strstr(line, "DLSS") || strstr(line, "streamline")) printf("t_core_dlss: %s\n", line);
}

CgImage image(uint64_t off, uint32_t w, uint32_t h, uint32_t format, uint32_t bpp) {
    CgImage i;
    memset(&i, 0, sizeof i);
    i.addr = (uint64_t)(uintptr_t)mem + off, i.width = w, i.height = h, i.depth = 1, i.levels = 1, i.layers = 1;
    i.format = format, i.target = 1, i.linear = 1, i.stride = w * bpp, i.size = (uint64_t)w * h * bpp, i.layer_size = i.size;
    return i;
}

}   // namespace

int main(void) {
#ifdef _WIN32
    mem = (uint8_t *)_aligned_malloc(MEM_BYTES, 65536);
#else
    mem = (uint8_t *)aligned_alloc(65536, MEM_BYTES);
#endif
    memset(mem, 0, MEM_BYTES);
    const uint32_t IW = 640, IH = 360, OW = 1280, OH = 720;
    CgImage color = image(0, IW, IH, 0x25, 4), depth = image(1 << 20, IW, IH, 0x34, 4);
    CgImage motion = image(2 << 20, IW, IH, 0x11, 4), out = image(4 << 20, OW, OH, 0x25, 4);
    for (uint32_t y = 0; y < IH; y++)   // the colour: red rising left to right, green 128, blue 64
        for (uint32_t x = 0; x < IW; x++) {
            uint8_t *p = mem + (size_t)y * IW * 4 + x * 4;
            p[0] = (uint8_t)(x * 255 / (IW - 1)), p[1] = 128, p[2] = 64, p[3] = 255;
        }
    for (uint32_t i = 0; i < IW * IH; i++) {   // depth 0.5
        float d = 0.5f;
        memcpy(mem + (1 << 20) + 4 * (size_t)i, &d, 4);
    }
    CgCoreConfig cfg;
    memset(&cfg, 0, sizeof cfg);
    cfg.device = CG_DEVICE_VULKAN, cfg.sync_pipelines = 1;
    cfg.upscaler = getenv("CG_TEST_DLSS_OFF") ? CG_UPSCALER_OFF : CG_UPSCALER_AUTO;
    cfg.upscaler_dir = getenv("CG_TEST_DLSS_DIR");
    CgCoreHost h = {nullptr, written, log_line};
    const char *why = "";
    CgCore *c = cg_core_create(&cfg, &h, &why);
    if (!c) {
        printf("t_core_dlss: no Vulkan device for the core: skipped\n");
        return 0;
    }
    const char *up = cg_core_upscaler(c);
    printf("t_core_dlss: on %s, %s\n", cg_core_device_name(c), up ? up : "the filtered copy");
    cg_core_pool_add(c, (uint64_t)(uintptr_t)mem, MEM_BYTES, 1);
    if (up) {   // DLSS's sizes for a 1280x720 output at NVN's method 0 (half): the optimal within the range
        uint32_t s[6] = {};
        T_CHECK(cg_core_upscale_sizes(c, 0, OW, OH, s));
        printf("t_core_dlss: method 0 at %ux%u: optimal %ux%u, %ux%u to %ux%u\n", OW, OH, s[0], s[1], s[2], s[3], s[4], s[5]);
        T_CHECK(s[2] <= s[0] && s[0] <= s[4] && s[3] <= s[1] && s[1] <= s[5] && s[4] <= OW);
    }
    static uint8_t buf[4096] __attribute__((aligned(8)));
    std::vector<uint8_t> px((size_t)OW * OH * 4);
    for (int frame = 0; frame < 4; frame++) {   // (a few frames: the history fills)
        CgRecWriter w = {buf, sizeof buf, 0, 0};
        CgRecUpscale *u = (CgRecUpscale *)cg_rec_put(&w, CG_REC_UPSCALE, sizeof *u);
        u->color = color, u->depth = depth, u->motion = motion, u->out = out;
        u->in = CgRegion{0, 0, 0, (int32_t)IW, (int32_t)IH, 1}, u->dst = CgRegion{0, 0, 0, (int32_t)OW, (int32_t)OH, 1};
        u->jitter[0] = frame & 1 ? 0.25f : -0.25f, u->jitter[1] = frame & 2 ? 0.25f : -0.25f;
        u->mv_scale[0] = u->mv_scale[1] = 1, u->pre_exposure = 1, u->reset = frame == 0, u->network = 1;
        cg_rec_end(&w);
        const void *recs[1] = {buf};
        size_t n[1] = {w.used};
        cg_core_submit(c, recs, n, 1);
        cg_core_finish(c);
    }
    CgView whole;
    memset(&whole, 0, sizeof whole);
    whole.target = 0xff;
    CgRegion rg = {0, 0, 0, (int32_t)OW, (int32_t)OH, 1};
    T_CHECK(cg_core_read_image(c, &out, &whole, &rg, px.data(), OW * 4, px.size()));
    uint64_t lit = 0, left = 0, right = 0;
    for (uint32_t y = 0; y < OH; y++)
        for (uint32_t x = 0; x < OW; x++) {
            const uint8_t *p = &px[((size_t)y * OW + x) * 4];
            lit += p[0] + p[1] + p[2] > 16;
            if (x < OW / 4) left += p[0];
            if (x >= OW * 3 / 4) right += p[0];
        }
    const uint8_t *mid = &px[((size_t)(OH / 2) * OW + OW / 2) * 4];
    printf("t_core_dlss: %llu of %u pixels lit; the middle %u %u %u %u; red left %.1f, right %.1f\n",
           (unsigned long long)lit, OW * OH, mid[0], mid[1], mid[2], mid[3], left / (double)(OW / 4 * OH),
           right / (double)(OW / 4 * OH));
    T_CHECK(lit > (uint64_t)OW * OH * 9 / 10);   // the whole output written, not black
    T_CHECK(left < right);                       // the gradient kept
    T_CHECK(mid[1] > 64 && mid[1] < 192);        // green about 128
    cg_core_destroy(c);
    return T_DONE();
}
