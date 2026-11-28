// SPDX-License-Identifier: GPL-3.0-or-later
// GPU time of each pass and transcode on every Vulkan device (20 back-to-back records, barriers included), with each optimisation on and off where one applies. Not run by --run; `tools/build.py --lib gfx
// --bench` runs it. The numbers in gfx/post/README.md come from it.
#include <math.h>

#include <chrono>
#include <functional>
#include <vector>

#include "cradlegfx/post.h"
#include "cradlegfx/transcode.h"
#include "gpu_harness.h"

namespace {

constexpr int REPS = 20;

struct Bench {
    Gh *g;
    VkQueryPool pool;
    double period_ns;
};

// ms per record of `record`: REPS records in one submission, the best of five, timed on the CPU from submit to the
// queue's idle, less the same for an empty submission. (Timestamps are unreliable on Apple's tile GPUs: MoltenVK and
// KosmicKrisp both answer 0 for most of these.)
double submit_ms(Bench &b, const std::function<void(VkCommandBuffer)> &record, int reps) {
    double best = 1e30;
    for (int run = 0; run < 5; run++) {
        VkCommandBuffer cmd = gh_begin(b.g);
        for (int i = 0; i < reps; i++) record(cmd);
        b.g->vk.vkEndCommandBuffer(cmd);
        VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO, NULL, 0, NULL, NULL, 1, &cmd, 0, NULL};
        auto t0 = std::chrono::steady_clock::now();
        b.g->vk.vkQueueSubmit(b.g->queue, 1, &si, VK_NULL_HANDLE);
        b.g->vk.vkQueueWaitIdle(b.g->queue);
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        best = ms < best ? ms : best;
    }
    return best;
}

template <class F> double time_ms(Bench &b, F &&record) {
    submit_ms(b, record, 1);   // (a warm-up: first-use uploads, caches)
    static double empty = -1;
    if (empty < 0) empty = submit_ms(b, [](VkCommandBuffer) {}, 1);
    return (submit_ms(b, record, REPS) - empty) / REPS;
}

CgImage cg_image(const GhImage &im, CgRect rect, VkImageLayout layout) {
    CgImage i = {};
    i.image = im.image, i.view = im.view, i.format = im.format, i.width = im.w, i.height = im.h, i.rect = rect;
    i.layout = layout;
    i.final_layout = layout;
    return i;
}

void line(const char *what, double ms) { printf("  %-58s %7.3f ms\n", what, ms); }

void bench_post(Bench &b, CgPostContext *post, const char *label) {
    Gh *g = b.g;
    GhImage in1080, in4k, out4k, out1080;
    const uint16_t grey[4] = {gh_half(0.4f), gh_half(0.5f), gh_half(0.6f), gh_half(1.0f)};
    if (!gh_image(g, &in1080, VK_FORMAT_R16G16B16A16_SFLOAT, 1920, 1080, VK_IMAGE_USAGE_SAMPLED_BIT) ||
        !gh_image(g, &in4k, VK_FORMAT_R16G16B16A16_SFLOAT, 3840, 2160, VK_IMAGE_USAGE_SAMPLED_BIT) ||
        !gh_image(g, &out4k, VK_FORMAT_R16G16B16A16_SFLOAT, 3840, 2160, VK_IMAGE_USAGE_STORAGE_BIT) ||
        !gh_image(g, &out1080, VK_FORMAT_R16G16B16A16_SFLOAT, 1920, 1080, VK_IMAGE_USAGE_STORAGE_BIT))
        return;
    gh_fill(g, &in1080, grey, 8, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    gh_fill(g, &in4k, grey, 8, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    gh_fill(g, &out4k, grey, 8, VK_IMAGE_LAYOUT_GENERAL);
    gh_fill(g, &out1080, grey, 8, VK_IMAGE_LAYOUT_GENERAL);
    const CgRect whole = {0, 0, 0, 0};
    CgPassIO up = {}, same4k = {}, same1080 = {};
    up.input = cg_image(in1080, whole, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    up.output = cg_image(out4k, whole, VK_IMAGE_LAYOUT_GENERAL);
    same4k.input = cg_image(in4k, whole, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    same4k.output = cg_image(out4k, whole, VK_IMAGE_LAYOUT_GENERAL);
    same1080.input = cg_image(in1080, whole, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    same1080.output = cg_image(out1080, whole, VK_IMAGE_LAYOUT_GENERAL);
    char name[128];
    auto make = [&](CgPassKind k, CgExtent mi, CgExtent mo) {
        CgPassDesc d = {k, mi, mo, 0, 0, VK_FORMAT_UNDEFINED};
        CgPass *p = NULL;
        cg_pass_create(post, &d, &p);
        return p;
    };
    printf(" %s\n", label);
    CgPass *p = make(CG_PASS_FSR1, {1920, 1080}, {3840, 2160});
    CgFsr1Params f = {CG_PASS_FSR1, -1.0f};
    line("FSR 1 EASU 1080p -> 4K", time_ms(b, [&](VkCommandBuffer c) { cg_pass_record(p, c, &up, &f); }));
    f.sharpness = 0.2f;
    line("FSR 1 EASU + RCAS 1080p -> 4K", time_ms(b, [&](VkCommandBuffer c) { cg_pass_record(p, c, &up, &f); }));
    line("FSR 1 at 1:1 4K (RCAS; EASU too with CG_OPT_EASU_SKIP_1X off)",
         time_ms(b, [&](VkCommandBuffer c) { cg_pass_record(p, c, &same4k, &f); }));
    cg_pass_destroy(p);
    p = make(CG_PASS_SCALE, {0, 0}, {0, 0});
    for (int m = 0; m < 3; m++) {
        CgScaleParams s = {CG_PASS_SCALE, (CgScaleFilter)m, 0.5f};
        snprintf(name, sizeof name, "scale %s, sharpened, 1080p -> 4K", m == 0 ? "linear" : m == 1 ? "Catmull-Rom" : "Lanczos 2");
        line(name, time_ms(b, [&](VkCommandBuffer c) { cg_pass_record(p, c, &up, &s); }));
    }
    cg_pass_destroy(p);
    p = make(CG_PASS_SMAA, {3840, 2160}, {3840, 2160});
    for (int q = 0; q < 4; q++) {
        CgSmaaParams s = {CG_PASS_SMAA, (CgSmaaPreset)q};
        snprintf(name, sizeof name, "SMAA %s 4K (input read in place unless CG_OPT_SMAA_DIRECT off)",
                 q == 0 ? "low" : q == 1 ? "medium" : q == 2 ? "high" : "ultra");
        line(name, time_ms(b, [&](VkCommandBuffer c) { cg_pass_record(p, c, &same4k, &s); }));
    }
    cg_pass_destroy(p);
    p = make(CG_PASS_CRT, {0, 0}, {3840, 2160});
    for (int k = 1; k <= 4; k++) {
        CgCrtParams s = {CG_PASS_CRT, (CgCrtFilter)k, 480};
        snprintf(name, sizeof name, "CRT %s, 480 lines, 1080p -> 4K",
                 k == 1 ? "Lottes grille" : k == 2 ? "Lottes TV" : k == 3 ? "Hyllian" : "zfast");
        line(name, time_ms(b, [&](VkCommandBuffer c) { cg_pass_record(p, c, &up, &s); }));
    }
    cg_pass_destroy(p);
    p = make(CG_PASS_COLOR, {0, 0}, {0, 0});
    CgColorParams col = {CG_PASS_COLOR, 0.05f, 1.1f, 0.9f, 1.1f};
    line("colour 1080p", time_ms(b, [&](VkCommandBuffer c) { cg_pass_record(p, c, &same1080, &col); }));
    cg_pass_destroy(p);
    p = make(CG_PASS_HDR, {0, 0}, {0, 0});
    CgHdrParams h = {CG_PASS_HDR, CG_HDR_IN_SDR, CG_HDR_LIFT_MAX_CHANNEL, CG_HDR_TONEMAP_CLIP, CG_HDR_OUT_PQ, 203, 1000, 0.8f, 1, 1, 203, 1};
    line("HDR SDR lift -> PQ 4K", time_ms(b, [&](VkCommandBuffer c) { cg_pass_record(p, c, &same4k, &h); }));
    h.input = CG_HDR_IN_LINEAR, h.tonemap = CG_HDR_TONEMAP_PSYCHOV35;
    line("HDR linear, PsychoV35 -> PQ 4K", time_ms(b, [&](VkCommandBuffer c) { cg_pass_record(p, c, &same4k, &h); }));
    h.input = CG_HDR_IN_PQ, h.tonemap = CG_HDR_TONEMAP_CLIP;
    line("HDR native PQ -> PQ 4K (codes copied unless CG_OPT_HDR_PASSTHROUGH off)",
         time_ms(b, [&](VkCommandBuffer c) { cg_pass_record(p, c, &same4k, &h); }));
    cg_pass_destroy(p);
    gh_image_free(g, &in1080), gh_image_free(g, &in4k), gh_image_free(g, &out4k), gh_image_free(g, &out1080);
}

void bench_transcode(Bench &b, CgPostContext *post) {
    Gh *g = b.g;
    CgTranscoder *t = NULL;
    if (cg_transcoder_create(post, &t) != CG_OK) return;
    const CgTexSize s = {2048, 2048, 1};
    GhBuffer astc, rgba, bc;
    if (!gh_buffer(g, &astc, cg_astc_size(s, 4, 4), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT) ||
        !gh_buffer(g, &rgba, cg_rgba8_size(s), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT) ||
        !gh_buffer(g, &bc, cg_bc_size(s, CG_BC7), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT))
        return;
    uint32_t x = 1;
    for (VkDeviceSize i = 0; i < astc.size; i += 4) {
        x ^= x << 13, x ^= x >> 17, x ^= x << 5;
        memcpy((uint8_t *)astc.map + i, &x, 4);
    }
    for (VkDeviceSize i = 0; i < rgba.size; i += 4) {
        uint32_t v = (uint32_t)(i * 2654435761u);
        memcpy((uint8_t *)rgba.map + i, &v, 4);
    }
    printf(" transcode, 2048 x 2048 (4 Mtexels)\n");
    for (uint32_t f : {4u, 6u, 8u, 12u}) {
        CgAstcDecode d = {{astc.buffer, 0, cg_astc_size(s, f, f)}, {rgba.buffer, 0, rgba.size}, s, f, f, 0};
        char name[96];
        snprintf(name, sizeof name, "ASTC %ux%u decode", f, f);
        line(name, time_ms(b, [&](VkCommandBuffer c) { cg_transcode_astc(t, c, &d); }));
    }
    for (CgBcFormat f : {CG_BC1, CG_BC3, CG_BC7}) {
        CgBcEncode e = {{rgba.buffer, 0, rgba.size}, {bc.buffer, 0, cg_bc_size(s, f)}, s, f};
        char name[96];
        snprintf(name, sizeof name, "BC%d encode", (int)f);
        line(name, time_ms(b, [&](VkCommandBuffer c) { cg_transcode_bc(t, c, &e); }));
    }
    gh_buffer_free(g, &astc), gh_buffer_free(g, &rgba), gh_buffer_free(g, &bc);
    cg_transcoder_destroy(t);
}

}   // namespace

int main(void) {
    Gh g;
    if (!gh_init(&g, "b_gpu_post")) return 0;
    for (uint32_t i = 0; i < g.nphys; i++) {
        if (!gh_open(&g, i, "b_gpu_post")) continue;
        printf("b_gpu_post: %s (Vulkan %u.%u, driver 0x%x)\n", g.props.deviceName, VK_API_VERSION_MAJOR(g.props.apiVersion),
               VK_API_VERSION_MINOR(g.props.apiVersion), g.props.driverVersion);
        if (!g.props.limits.timestampComputeAndGraphics) {
            printf("  skipped: no timestamps\n");
            gh_close(&g);
            continue;
        }
        Bench b = {&g, VK_NULL_HANDLE, g.props.limits.timestampPeriod};
        VkQueryPoolCreateInfo qi = {VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, NULL, 0, VK_QUERY_TYPE_TIMESTAMP, 2, 0};
        g.vk.vkCreateQueryPool(g.dev, &qi, NULL, &b.pool);
        CgPostDeviceDesc desc = GH_POST_DESC(&g);
        CgPostContext *on = NULL, *off = NULL;
        cg_post_context_create(&desc, &on);
        desc.disable = ~0ull;
        cg_post_context_create(&desc, &off);
        if (on) bench_post(b, on, "optimisations on");
        if (off) bench_post(b, off, "optimisations off (CgPostDeviceDesc.disable = all)");
        if (on) bench_transcode(b, on);
        cg_post_context_destroy(on);
        cg_post_context_destroy(off);
        g.vk.vkDestroyQueryPool(g.dev, b.pool, NULL);
        gh_close(&g);
    }
    gh_fini(&g);
    return 0;
}
