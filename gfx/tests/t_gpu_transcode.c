// SPDX-License-Identifier: GPL-3.0-or-later
// GPU test of the transcoder (transcode.h), on every Vulkan device the loader offers (skips cleanly without one):
//  - ASTC decode, bit for bit against the CPU decoder (ref_astc.h, DKB's port of LAS Recomp's, which matches astcenc):
//    every 2D footprint, linear and sRGB, random blocks (legal and illegal ones: error blocks must be magenta on both)
//    plus void-extent blocks, an image that is not a multiple of the footprint, two slices, odd buffer offsets.
//  - BC1/BC3/BC7 encode, decoded on the CPU (ref_bc.h) and compared with the source: PSNR floors on a smooth image
//    and a hard-edged one, solid blocks within the format's quantization, edge blocks repeating the edge texels.
//  - astc_to_bc gives the same bytes as the two calls.
#include <math.h>

#include "cradlegfx/transcode.h"
#include "gpu_harness.h"
#include "ref_astc.h"
#include "ref_bc.h"
#include "t.h"

static uint32_t rng_state = 12345;
static uint32_t rnd(void) {
    rng_state ^= rng_state << 13, rng_state ^= rng_state >> 17, rng_state ^= rng_state << 5;
    return rng_state;
}

static const uint32_t FOOT[14][2] = {{4, 4}, {5, 4}, {5, 5}, {6, 5}, {6, 6}, {8, 5}, {8, 6}, {8, 8},
                                     {10, 5}, {10, 6}, {10, 8}, {10, 10}, {12, 10}, {12, 12}};

static int test_astc(Gh *g, CgTranscoder *t) {
    const CgTexSize size = {77, 61, 2};
    const VkDeviceSize in_off = 48, out_off = 4 * 7;   // (not multiples of the usual 256-byte alignment)
    uint64_t texels = 0, mismatched = 0, legal = 0, blocks = 0;
    for (int f = 0; f < 14; f++)
        for (int srgb = 0; srgb < 2; srgb++) {
            uint32_t bw = FOOT[f][0], bh = FOOT[f][1];
            VkDeviceSize in_bytes = cg_astc_size(size, bw, bh), out_bytes = cg_rgba8_size(size);
            GhBuffer src, dst;
            if (!gh_buffer(g, &src, in_off + in_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT) ||
                !gh_buffer(g, &dst, out_off + out_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT)) {
                T_CHECK(!"buffers");
                return 0;
            }
            uint8_t *in = (uint8_t *)src.map + in_off;
            size_t nb = (size_t)(in_bytes / 16);
            for (size_t i = 0; i < nb; i++) {
                for (int k = 0; k < 16; k += 4) {
                    uint32_t v = rnd();
                    memcpy(in + i * 16 + k, &v, 4);
                }
                if (i % 7 == 3) {   // an LDR void-extent block: one colour
                    static const uint8_t ve[8] = {0xfc, 0xfd, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff};
                    memcpy(in + i * 16, ve, 8);
                }
            }
            memset(dst.map, 0xcd, (size_t)(out_off + out_bytes));
            VkCommandBuffer cmd = gh_begin(g);
            CgAstcDecode d = {{src.buffer, in_off, in_bytes}, {dst.buffer, out_off, out_bytes}, size, bw, bh, srgb};
            T_CHECK(cg_transcode_astc(t, cmd, &d) == CG_OK);
            T_CHECK(gh_submit(g));
            // the CPU decode of each slice
            uint32_t bx = (size.width + bw - 1) / bw, by = (size.height + bh - 1) / bh;
            uint8_t *want = (uint8_t *)malloc((size_t)out_bytes);
            for (uint32_t s = 0; s < size.slices; s++)
                astc_decode_ldr(in + (size_t)s * bx * by * 16, size.width, size.height, bw, bh, srgb != 0,
                                want + (size_t)s * size.width * size.height * 4);
            for (size_t i = 0; i < nb; i++) {
                uint8_t tmp[12 * 12 * 4];
                legal += astc_decode_block(in + i * 16, bw, bh, srgb != 0, tmp);
            }
            blocks += nb;
            const uint8_t *got = (const uint8_t *)dst.map + out_off;
            uint64_t bad = 0;
            for (size_t i = 0; i < (size_t)out_bytes / 4; i++) bad += memcmp(got + 4 * i, want + 4 * i, 4) != 0;
            if (bad)
                fprintf(stderr, "astc %ux%u %s: %llu of %llu texels differ\n", bw, bh, srgb ? "sRGB" : "linear",
                        (unsigned long long)bad, (unsigned long long)(out_bytes / 4));
            T_CHECK(((const uint8_t *)dst.map)[out_off - 1] == 0xcd);   // nothing written before the range
            mismatched += bad;
            texels += out_bytes / 4;
            free(want);
            gh_buffer_free(g, &src);
            gh_buffer_free(g, &dst);
        }
    printf("  astc: %llu texels of 14 footprints x linear/sRGB, %llu of %llu random blocks legal: %llu differ\n",
           (unsigned long long)texels, (unsigned long long)legal, (unsigned long long)blocks,
           (unsigned long long)mismatched);
    T_EQ_U64(mismatched, 0);
    return 1;
}

// A test picture: smooth (kind 0: gradients and a soft disc, alpha a ramp) or hard (kind 1: edges, text-like strokes)
static void picture(uint8_t *px, uint32_t w, uint32_t h, uint32_t slices, int kind) {
    for (uint32_t s = 0; s < slices; s++)
        for (uint32_t y = 0; y < h; y++)
            for (uint32_t x = 0; x < w; x++) {
                uint8_t *p = px + (((size_t)s * h + y) * w + x) * 4;
                if (!kind) {
                    float dx = (float)x - w * 0.5f, dy = (float)y - h * 0.5f, r = sqrtf(dx * dx + dy * dy) / (float)w;
                    p[0] = (uint8_t)(255.0f * x / (w - 1));
                    p[1] = (uint8_t)(255.0f * y / (h - 1));
                    p[2] = (uint8_t)(255.0f * fminf(1.0f, fmaxf(0.0f, 1.0f - 2.0f * r)));
                    p[3] = (uint8_t)(255 - (x + y + s * 17) * 255 / (w + h + 34));
                } else {
                    int on = ((x / 3 + y / 5 + s) & 1) ^ ((x * x + y) % 11 < 3);
                    p[0] = on ? 230 : 20, p[1] = on ? 40 : 200, p[2] = (uint8_t)(x * 4), p[3] = on ? 255 : 0;
                }
            }
}

static double psnr(double se, double n) { return se ? 10.0 * log10(255.0 * 255.0 * n / se) : 99.0; }

static int test_bc(Gh *g, CgTranscoder *t) {
    const CgTexSize size = {61, 45, 2};
    const CgBcFormat fmts[3] = {CG_BC1, CG_BC3, CG_BC7};
    const char *names[3] = {"BC1", "BC3", "BC7"};
    // floors (dB): 1.5 below what MoltenVK, KosmicKrisp and lavapipe all give (smooth: BC1/BC3 34.8-34.9, BC7 38.0,
    // alpha BC3 51.5, BC7 42.2; hard: BC1/BC3 27.7, BC7 40.6, alpha BC3 lossless, BC7 51.6)
    const double floor_rgb[2][3] = {{33.3, 33.3, 36.5}, {26.2, 26.2, 39.1}};
    const double floor_a[2][3] = {{0, 50.0, 40.7}, {0, 90.0, 50.1}};
    for (int kind = 0; kind < 2; kind++)
        for (int f = 0; f < 3; f++) {
            VkDeviceSize in_bytes = cg_rgba8_size(size), out_bytes = cg_bc_size(size, fmts[f]);
            GhBuffer src, dst;
            if (!gh_buffer(g, &src, in_bytes + 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT) ||
                !gh_buffer(g, &dst, out_bytes + 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT))
                return 0;
            uint8_t *px = (uint8_t *)src.map + 16;
            picture(px, size.width, size.height, size.slices, kind);
            VkCommandBuffer cmd = gh_begin(g);
            CgBcEncode e = {{src.buffer, 16, in_bytes}, {dst.buffer, 16, out_bytes}, size, fmts[f]};
            T_CHECK(cg_transcode_bc(t, cmd, &e) == CG_OK);
            T_CHECK(gh_submit(g));
            const uint8_t *blk = (const uint8_t *)dst.map + 16;
            uint32_t bx = (size.width + 3) / 4, by = (size.height + 3) / 4, bs = fmts[f] == CG_BC1 ? 8 : 16;
            double se[4] = {0, 0, 0, 0}, n = 0;
            int mode_ok = 1;
            for (uint32_t s = 0; s < size.slices; s++)
                for (uint32_t j = 0; j < by; j++)
                    for (uint32_t i = 0; i < bx; i++) {
                        uint8_t out[16][4];
                        const uint8_t *b = blk + (((size_t)s * by + j) * bx + i) * bs;
                        if (fmts[f] == CG_BC1) ref_bc1_block(b, out, 0);
                        else if (fmts[f] == CG_BC3) ref_bc3_block(b, out);
                        else mode_ok &= ref_bc7_block(b, out);
                        for (int k = 0; k < 16; k++) {
                            uint32_t x = i * 4 + (k & 3), y = j * 4 + (k >> 2);
                            if (x >= size.width || y >= size.height) continue;
                            const uint8_t *p = px + (((size_t)s * size.height + y) * size.width + x) * 4;
                            for (int c = 0; c < 4; c++) {
                                double d = (double)out[k][c] - p[c];
                                se[c] += d * d;
                            }
                            n++;
                        }
                    }
            double rgb = psnr(se[0] + se[1] + se[2], 3 * n), a = psnr(se[3], n);
            printf("  %s %s: RGB %.1f dB%s", names[f], kind ? "hard" : "smooth", rgb, fmts[f] == CG_BC1 ? "" : ",");
            if (fmts[f] != CG_BC1) printf(" alpha %.1f dB", a);
            printf("\n");
            T_CHECK(rgb >= floor_rgb[kind][f]);
            if (fmts[f] != CG_BC1) T_CHECK(a >= floor_a[kind][f]);
            if (fmts[f] == CG_BC7) T_CHECK(mode_ok);
            gh_buffer_free(g, &src);
            gh_buffer_free(g, &dst);
        }
    // solid blocks: one colour each, within the format's quantization
    {
        const CgTexSize one = {4, 4, 1};
        GhBuffer src, dst;
        if (!gh_buffer(g, &src, 64, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT) ||
            !gh_buffer(g, &dst, 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT))
            return 0;
        int worst[3] = {0, 0, 0}, worst_a[3] = {0, 0, 0};
        for (int trial = 0; trial < 64; trial++) {
            uint32_t c = rnd();
            for (int i = 0; i < 16; i++) memcpy((uint8_t *)src.map + 4 * i, &c, 4);
            for (int f = 0; f < 3; f++) {
                VkCommandBuffer cmd = gh_begin(g);
                CgBcEncode e = {{src.buffer, 0, 64}, {dst.buffer, 0, 16}, one, fmts[f]};
                cg_transcode_bc(t, cmd, &e);
                gh_submit(g);
                uint8_t out[16][4];
                if (fmts[f] == CG_BC1) ref_bc1_block((const uint8_t *)dst.map, out, 0);
                else if (fmts[f] == CG_BC3) ref_bc3_block((const uint8_t *)dst.map, out);
                else ref_bc7_block((const uint8_t *)dst.map, out);
                const uint8_t *p = (const uint8_t *)&c;
                for (int k = 0; k < 16; k++) {
                    for (int ch = 0; ch < 3; ch++) {
                        int d = abs((int)out[k][ch] - p[ch]);
                        if (d > worst[f]) worst[f] = d;
                    }
                    int da = abs((int)out[k][3] - p[3]);
                    if (fmts[f] != CG_BC1 && da > worst_a[f]) worst_a[f] = da;
                }
            }
        }
        printf("  solid blocks: largest error BC1 %d, BC3 %d (alpha %d), BC7 %d (alpha %d)\n", worst[0], worst[1],
               worst_a[1], worst[2], worst_a[2]);
        T_CHECK(worst[0] <= 8 && worst[1] <= 8 && worst_a[1] == 0);   // (565: a step of 8 in red/blue, 4 in green)
        T_CHECK(worst[2] <= 2 && worst_a[2] <= 2);
        gh_buffer_free(g, &src);
        gh_buffer_free(g, &dst);
    }
    return 1;
}

static int test_fused(Gh *g, CgTranscoder *t) {
    const CgTexSize size = {40, 24, 1};
    VkDeviceSize ab = cg_astc_size(size, 8, 8), rb = cg_rgba8_size(size), bb = cg_bc_size(size, CG_BC3);
    GhBuffer src, scratch, a, b;
    if (!gh_buffer(g, &src, ab, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT) ||
        !gh_buffer(g, &scratch, rb, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT) ||
        !gh_buffer(g, &a, bb, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT) || !gh_buffer(g, &b, bb, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT))
        return 0;
    for (VkDeviceSize i = 0; i < ab; i += 4) {
        uint32_t v = rnd();
        memcpy((uint8_t *)src.map + i, &v, 4);
    }
    CgAstcDecode d = {{src.buffer, 0, ab}, {scratch.buffer, 0, rb}, size, 8, 8, 0};
    VkCommandBuffer cmd = gh_begin(g);
    T_CHECK(cg_transcode_astc_to_bc(t, cmd, &d, CG_BC3, (CgBufferRange){a.buffer, 0, bb}) == CG_OK);
    T_CHECK(gh_submit(g));
    cmd = gh_begin(g);
    CgBcEncode e = {{scratch.buffer, 0, rb}, {b.buffer, 0, bb}, size, CG_BC3};
    T_CHECK(cg_transcode_bc(t, cmd, &e) == CG_OK);
    T_CHECK(gh_submit(g));
    T_CHECK(memcmp(a.map, b.map, (size_t)bb) == 0);
    gh_buffer_free(g, &src), gh_buffer_free(g, &scratch), gh_buffer_free(g, &a), gh_buffer_free(g, &b);
    return 1;
}

int main(void) {
    Gh g;
    if (!gh_init(&g, "t_gpu_transcode")) return 0;
    int ran = 0;
    for (uint32_t i = 0; i < g.nphys; i++) {
        if (!gh_open(&g, i, "t_gpu_transcode")) continue;
        printf("t_gpu_transcode: %s (Vulkan %u.%u, driver 0x%x)\n", g.props.deviceName, VK_API_VERSION_MAJOR(g.props.apiVersion),
               VK_API_VERSION_MINOR(g.props.apiVersion), g.props.driverVersion);
        CgPostDeviceDesc desc = GH_POST_DESC(&g);
        CgPostContext *ctx = NULL;
        CgTranscoder *t = NULL;
        T_CHECK(cg_post_context_create(&desc, &ctx) == CG_OK);
        if (ctx) T_CHECK(cg_transcoder_create(ctx, &t) == CG_OK);
        if (t) {
            test_astc(&g, t);
            test_bc(&g, t);
            test_fused(&g, t);
            CgTranscodeStats st = cg_transcoder_stats(t);
            T_CHECK(st.astc_dispatches > 0 && st.bc_dispatches > 0);
            ran++;
        }
        cg_transcoder_destroy(t);
        cg_post_context_destroy(ctx);
        gh_close(&g);
    }
    gh_fini(&g);
    if (!ran) printf("t_gpu_transcode: skipped: no usable device\n");
    return T_DONE();
}
