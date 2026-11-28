// SPDX-License-Identifier: GPL-3.0-or-later
// The post-process interface without a GPU: the record's contract (cg_post_validate) case by case, the arguments
// create refuses, the requirement queries a runtime makes before its device exists, the small pure helpers, and the
// part 2 entries answering CG_ERR_NOT_IMPLEMENTED. Written in C: the header is C.
#include <stdlib.h>
#include <string.h>

#include "cradlegfx/post.h"
#include "cradlegfx/transcode.h"
#include "t.h"

#define VIEW(n) ((VkImageView)(uintptr_t)(n))
#define IMAGE(n) ((VkImage)(uintptr_t)(n))

static CgImage img(uintptr_t id, uint32_t w, uint32_t h, CgRect r, VkImageLayout layout) {
    CgImage i;
    memset(&i, 0, sizeof i);
    i.image = IMAGE(id);
    i.view = VIEW(id);
    i.format = VK_FORMAT_R16G16B16A16_SFLOAT;
    i.width = w, i.height = h, i.rect = r, i.layout = layout;
    return i;
}

static int valid(CgPassKind kind, const CgPassIO *io, const void *params) {
    char why[160];
    CgResult r = cg_post_validate(kind, io, params, why, sizeof why);
    if (r != CG_OK && getenv("CG_TEST_VERBOSE")) printf("  (%s)\n", why);
    return r == CG_OK;
}

static void test_validate(void) {
    CgPassIO io;
    memset(&io, 0, sizeof io);
    const CgRect whole = {0, 0, 0, 0};
    io.input = img(1, 64, 48, (CgRect){4, 4, 32, 24}, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    io.output = img(2, 128, 96, (CgRect){0, 0, 64, 48}, VK_IMAGE_LAYOUT_UNDEFINED);
    CgFsr1Params fsr = {CG_PASS_FSR1, 0.2f};
    T_CHECK(valid(CG_PASS_FSR1, &io, &fsr));
    // the params' kind, missing pieces
    T_CHECK(!valid(CG_PASS_SMAA, &io, &fsr));
    T_CHECK(!valid(CG_PASS_FSR1, NULL, &fsr));
    T_CHECK(!valid(CG_PASS_FSR1, &io, NULL));
    T_CHECK(!valid((CgPassKind)99, &io, &fsr));
    // rectangles
    CgPassIO bad = io;
    bad.input.rect = (CgRect){40, 4, 32, 24};   // past the right edge
    T_CHECK(!valid(CG_PASS_FSR1, &bad, &fsr));
    bad = io;
    bad.input.rect = (CgRect){-1, 0, 8, 8};
    T_CHECK(!valid(CG_PASS_FSR1, &bad, &fsr));
    bad = io;
    bad.output.rect = whole;   // the whole output: 128 x 96 from 32 x 24, still an upscale
    T_CHECK(valid(CG_PASS_FSR1, &bad, &fsr));
    bad.output.rect = (CgRect){0, 0, 16, 16};   // FSR 1 does not downscale
    T_CHECK(!valid(CG_PASS_FSR1, &bad, &fsr));
    bad = io;
    bad.output.view = VK_NULL_HANDLE;
    T_CHECK(!valid(CG_PASS_FSR1, &bad, &fsr));
    bad = io;
    bad.output.image = bad.input.image;   // in place
    T_CHECK(!valid(CG_PASS_FSR1, &bad, &fsr));
    bad = io;
    bad.output.format = VK_FORMAT_B8G8R8A8_SRGB;   // no storage
    T_CHECK(!valid(CG_PASS_FSR1, &bad, &fsr));
    bad = io;
    bad.input.layout = VK_IMAGE_LAYOUT_UNDEFINED;   // an input with no content
    T_CHECK(!valid(CG_PASS_FSR1, &bad, &fsr));
    // CG_IO_CALLER_SYNC: GENERAL or SHADER_READ_ONLY in, GENERAL out
    bad = io;
    bad.flags = CG_IO_CALLER_SYNC;
    T_CHECK(!valid(CG_PASS_FSR1, &bad, &fsr));
    bad.output.layout = VK_IMAGE_LAYOUT_GENERAL;
    T_CHECK(valid(CG_PASS_FSR1, &bad, &fsr));
    bad.input.layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    T_CHECK(!valid(CG_PASS_FSR1, &bad, &fsr));

    // scale: any size, filter and sharpness ranges
    CgScaleParams sc = {CG_PASS_SCALE, CG_SCALE_LANCZOS2, 0.5f};
    bad = io;
    bad.output.rect = (CgRect){0, 0, 10, 10};
    T_CHECK(valid(CG_PASS_SCALE, &bad, &sc));
    sc.sharpness = 1.5f;
    T_CHECK(!valid(CG_PASS_SCALE, &bad, &sc));
    sc.sharpness = 0.5f, sc.filter = (CgScaleFilter)7;
    T_CHECK(!valid(CG_PASS_SCALE, &bad, &sc));

    // SMAA and colour: the same size in and out
    CgSmaaParams sm = {CG_PASS_SMAA, CG_SMAA_ULTRA};
    T_CHECK(!valid(CG_PASS_SMAA, &io, &sm));
    bad = io;
    bad.output.rect = (CgRect){5, 5, 32, 24};
    T_CHECK(valid(CG_PASS_SMAA, &bad, &sm));
    sm.preset = (CgSmaaPreset)4;
    T_CHECK(!valid(CG_PASS_SMAA, &bad, &sm));
    CgColorParams co = {CG_PASS_COLOR, 0.0f, 1.0f, 1.0f, 1.0f};
    T_CHECK(valid(CG_PASS_COLOR, &bad, &co));
    co.gamma = 0.0f;
    T_CHECK(!valid(CG_PASS_COLOR, &bad, &co));

    // CRT
    CgCrtParams crt = {CG_PASS_CRT, CG_CRT_ZFAST, 240};
    T_CHECK(valid(CG_PASS_CRT, &io, &crt));
    crt.filter = (CgCrtFilter)0;
    T_CHECK(!valid(CG_PASS_CRT, &io, &crt));

    // HDR
    CgHdrParams h = {CG_PASS_HDR, CG_HDR_IN_SDR, CG_HDR_LIFT_MAX_CHANNEL, CG_HDR_TONEMAP_CLIP, CG_HDR_OUT_PQ,
                     203, 1000, 0.8f, 1, 1, 203, 1};
    T_CHECK(valid(CG_PASS_HDR, &io, &h));
    h.knee = 1.0f;   // a lift needs a knee below 1
    T_CHECK(!valid(CG_PASS_HDR, &io, &h));
    h.knee = 0.8f, h.peak = 0.0f;
    T_CHECK(!valid(CG_PASS_HDR, &io, &h));
    h.peak = 1000, h.output = (CgHdrOutput)2;
    T_CHECK(!valid(CG_PASS_HDR, &io, &h));
    h.output = CG_HDR_OUT_SCRGB;
    bad = io;
    bad.ui = img(3, 64, 48, whole, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);   // the menu: the output's size
    T_CHECK(valid(CG_PASS_HDR, &bad, &h));
    bad.ui.rect = (CgRect){0, 0, 32, 32};
    T_CHECK(!valid(CG_PASS_HDR, &bad, &h));

    // part 2 shapes: the upscalers need depth, motion and the frame; frame generation its outputs
    CgFrame fr;
    memset(&fr, 0, sizeof fr);
    CgUpscaleParams up = {CG_PASS_DLSS, &fr};
    T_CHECK(!valid(CG_PASS_DLSS, &io, &up));
    bad = io;
    bad.depth = img(4, 32, 24, whole, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    bad.motion = img(5, 32, 24, whole, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    T_CHECK(valid(CG_PASS_DLSS, &bad, &up));
    up.frame = NULL;
    T_CHECK(!valid(CG_PASS_DLSS, &bad, &up));
    CgFramegenParams fg = {CG_PASS_FRAMEGEN, &fr, NULL};
    T_CHECK(!valid(CG_PASS_FRAMEGEN, &io, &fg));
    CgImage outs[2] = {io.output, io.output};
    bad = io;
    bad.outputs = outs, bad.output_count = 2;
    T_CHECK(valid(CG_PASS_FRAMEGEN, &bad, &fg));
}

static void test_refusals(void) {
    CgPostContext *ctx = (CgPostContext *)1;
    T_CHECK(cg_post_context_create(NULL, &ctx) == CG_ERR_INVALID && ctx == NULL);
    CgPostDeviceDesc d;
    memset(&d, 0, sizeof d);
    T_CHECK(cg_post_context_create(&d, &ctx) == CG_ERR_INVALID);
    CgPass *p = (CgPass *)1;
    CgPassDesc pd = {CG_PASS_FSR1, {0, 0}, {0, 0}, 0, 0, VK_FORMAT_UNDEFINED};
    T_CHECK(cg_pass_create(NULL, &pd, &p) == CG_ERR_INVALID && p == NULL);
    T_CHECK(cg_pass_record(NULL, NULL, NULL, NULL) == CG_ERR_INVALID);
    T_CHECK(cg_pass_resize(NULL, (CgExtent){1, 1}, (CgExtent){1, 1}) == CG_ERR_INVALID);
    cg_pass_destroy(NULL);
    cg_post_context_destroy(NULL);
    CgPassStats st = cg_pass_stats(NULL);
    T_EQ_U64(st.records, 0);
    CgTranscoder *t = (CgTranscoder *)1;
    T_CHECK(cg_transcoder_create(NULL, &t) == CG_ERR_INVALID && t == NULL);
    // part 2
    CgLatency *l = (CgLatency *)1;
    T_CHECK(cg_latency_create(NULL, CG_LATENCY_REFLEX, &l) == CG_ERR_NOT_IMPLEMENTED && l == NULL);
    T_CHECK(cg_latency_mark(NULL, 1, CG_LATENCY_INPUT) == CG_ERR_NOT_IMPLEMENTED);
    uint32_t n = 7;
    CgPaceState ps;
    memset(&ps, 0, sizeof ps);
    T_CHECK(cg_pace_game_frame(&ps, NULL, 0.0, NULL, 0, &n) == CG_ERR_NOT_IMPLEMENTED && n == 0);
    for (int r = CG_ERR_NOT_IMPLEMENTED; r <= CG_NOOP; r++) T_CHECK(strcmp(cg_result_name((CgResult)r), "?") != 0);
}

static int has(const char **names, uint32_t n, const char *name) {
    for (uint32_t i = 0; i < n; i++)
        if (!strcmp(names[i], name)) return 1;
    return 0;
}

static void test_requirements(void) {
    const char *names[16];
    uint64_t part1 = CG_PASS_BIT(CG_PASS_FSR1) | CG_PASS_BIT(CG_PASS_SMAA) | CG_PASS_BIT(CG_PASS_HDR);
    uint32_t n = cg_post_device_extensions(part1, NULL, VK_NULL_HANDLE, VK_NULL_HANDLE, names, 16);
    T_EQ_U64(n, 1);
    T_CHECK(has(names, n, VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME));
    n = cg_post_device_extensions(part1 | CG_PASS_BIT(CG_PASS_REFLEX) | CG_PASS_BIT(CG_PASS_ANTILAG2), NULL,
                                  VK_NULL_HANDLE, VK_NULL_HANDLE, names, 16);
    T_CHECK(n == 4 && has(names, n, "VK_NV_low_latency2") && has(names, n, "VK_AMD_anti_lag") &&
            has(names, n, VK_KHR_PRESENT_ID_EXTENSION_NAME));
    T_EQ_U64(cg_post_device_extensions(part1 | CG_PASS_BIT(CG_PASS_REFLEX), NULL, VK_NULL_HANDLE, VK_NULL_HANDLE, names, 1), 3);
    T_EQ_U64(cg_post_instance_extensions(part1, NULL, names, 16), 0);
    T_EQ_U64(cg_post_instance_extensions(CG_PASS_BIT(CG_PASS_DLSS), NULL, names, 16), 1);
    VkPhysicalDeviceFeatures2 f;
    memset(&f, 0, sizeof f);
    f.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    T_EQ_U64(cg_post_device_features(part1, &f), 0);
    T_CHECK(f.features.shaderStorageImageWriteWithoutFormat == VK_TRUE);
}

static void test_helpers(void) {
    // the CRT raster (Grapnel tests/test_crt_policy.py: 1920 x 1080 at 240 lines is 427 x 240)
    CgExtent r = cg_crt_raster(1920, 1080, 240);
    T_CHECK(r.width == 427 && r.height == 240);
    r = cg_crt_raster(1920, 1080, 999);   // (others count as 240)
    T_CHECK(r.height == 240);
    r = cg_crt_raster(300, 200, 720);     // capped at half the output
    T_CHECK(r.width == 150 && r.height == 100);
    // the vendors' render sizes
    CgExtent d = {3840, 2160};
    r = cg_upscaler_render_size(CG_UPSCALE_QUALITY, d);
    T_CHECK(r.width == 2560 && r.height == 1440);
    r = cg_upscaler_render_size(CG_UPSCALE_PERFORMANCE, d);
    T_CHECK(r.width == 1920 && r.height == 1080);
    r = cg_upscaler_render_size(CG_UPSCALE_ULTRA_PERFORMANCE, d);
    T_CHECK(r.width == 1280 && r.height == 720);
    // jitter phases: DKB ceil(8 r^2) in [16, 72], Grapnel round(8 r^2) in [8, 64]
    CgJitterRule dkb = {16, 72, 1}, grapnel = {8, 64, 0};
    T_EQ_U64(cg_jitter_phases(&dkb, (CgExtent){1280, 720}, (CgExtent){2560, 1440}), 32);
    T_EQ_U64(cg_jitter_phases(&dkb, (CgExtent){1280, 720}, (CgExtent){1280, 720}), 16);
    T_EQ_U64(cg_jitter_phases(&dkb, (CgExtent){640, 360}, (CgExtent){3840, 2160}), 72);
    T_EQ_U64(cg_jitter_phases(&grapnel, (CgExtent){2293, 960}, (CgExtent){3440, 1440}), 18);
    T_EQ_U64(cg_jitter_phases(&grapnel, (CgExtent){1280, 720}, (CgExtent){1280, 720}), 8);
    float j[2];
    cg_jitter_offset(0, 8, j);   // Halton(2, 3) from 1: 1/2 and 1/3, centred
    T_CHECK(j[0] == 0.0f && j[1] > -0.1667f && j[1] < -0.1666f);
    cg_jitter_offset(8, 8, j);   // the sequence repeats after its phases
    T_CHECK(j[0] == 0.0f);
    cg_jitter_offset(1, 8, j);   // 1/4, 2/3
    T_CHECK(j[0] == -0.25f && j[1] > 0.1666f && j[1] < 0.1667f);
    // HDR10 metadata as DKB sends it
    VkHdrMetadataEXT m;
    cg_hdr_metadata(1000.0f, 203.0f, 0.0f, &m);
    T_CHECK(m.maxLuminance == 1000.0f && m.maxFrameAverageLightLevel == 203.0f && m.displayPrimaryRed.x == 0.708f);
    cg_hdr_metadata(1000.0f, 203.0f, 800.0f, &m);   // the game's own peak caps it
    T_CHECK(m.maxLuminance == 800.0f && m.maxContentLightLevel == 800.0f);
    // the transcoder's sizes
    CgTexSize s = {37, 29, 2};
    T_EQ_U64(cg_astc_size(s, 8, 8), 5 * 4 * 2 * 16);
    T_EQ_U64(cg_rgba8_size(s), 37 * 29 * 2 * 4);
    T_EQ_U64(cg_bc_size(s, CG_BC1), 10 * 8 * 2 * 8);
    T_EQ_U64(cg_bc_size(s, CG_BC7), 10 * 8 * 2 * 16);
    T_CHECK(cg_astc_footprint_ok(12, 12) && cg_astc_footprint_ok(6, 5) && !cg_astc_footprint_ok(6, 4));
}

int main(void) {
    test_validate();
    test_refusals();
    test_requirements();
    test_helpers();
    return T_DONE();
}
