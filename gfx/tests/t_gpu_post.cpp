// SPDX-License-Identifier: GPL-3.0-or-later
// GPU test of the post-process passes (post.h), on every Vulkan device the loader offers (skips cleanly without one).
// Synthetic pictures (RGBA16F, a crop of a larger image) go through each pass into a rectangle of a larger RGBA32F
// image whose rest holds a sentinel colour, and come back for comparison:
//  - FSR 1 EASU, EASU + RCAS, RCAS alone at 1:1, the window filter (3 filters, sharpened or not, up and down), the
//    colour adjustment and the HDR encode (every input, lift, tone map, output, the grade, the menu, A2B10G10R10 out)
//    against CPU implementations of the same formulas (ref_post.h), within a tolerance printed per case;
//  - SMAA (4 presets): flat areas untouched, stair edges blended, the in-place and the copied input agreeing;
//  - CRT (4 filters, 3 raster heights): values in range, scanlines, the raster's black margin when it is smaller than
//    its image;
//  - the sentinel outside every output rectangle untouched, CG_NOOP where nothing is to be done, CG_ERR_SIZE without a
//    resize, layouts other than the defaults and CG_IO_CALLER_SYNC, the switches (CgPostDeviceDesc.disable) giving
//    the same pictures.
#include <math.h>

#include <vector>

#include "cradlegfx/post.h"
#include "gpu_harness.h"
#include "post/fsr1_con.h"
#include "ref_post.h"
#include "t.h"

namespace {

constexpr float SENTINEL[4] = {0.25f, 0.5f, 0.75f, 1.0f};

struct Ctx {
    Gh *g;
    CgPostContext *post;
    VkFormat out_fmt;
};

// A picture of w x h, values in 0..1 (hard edges, gradients, a disc); hdr scales it up to `hdr`.
static std::vector<float> picture(int w, int h, float hdr = 1.0f) {
    std::vector<float> px((size_t)w * h * 4);
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            float *p = &px[((size_t)y * w + x) * 4];
            float dx = x - w * 0.4f, dy = y - h * 0.55f;
            bool disc = dx * dx + dy * dy < (w * 0.22f) * (w * 0.22f);
            bool stripe = ((x + 2 * y) / 7) % 2 == 0;
            p[0] = disc ? 0.9f : (float)x / (w - 1);
            p[1] = stripe ? 0.8f : 0.15f + 0.5f * (float)y / (h - 1);
            p[2] = (x > w / 2) != (y > h / 3) ? 0.05f : 0.7f;
            p[3] = 1.0f;
            for (int c = 0; c < 3; c++) p[c] *= hdr;
        }
    return px;
}

// The picture into an RGBA16F image (a larger one with the picture at ox, oy when pad), in SHADER_READ_ONLY_OPTIMAL;
// q: the picture as the GPU sees it (fp16-rounded), at the image's size.
static bool make_input(Ctx &c, GhImage &im, const std::vector<float> &pic, int w, int h, int pad, std::vector<float> &q) {
    int iw = w + 2 * pad, ih = h + 2 * pad;
    if (!gh_image(c.g, &im, VK_FORMAT_R16G16B16A16_SFLOAT, (uint32_t)iw, (uint32_t)ih, VK_IMAGE_USAGE_SAMPLED_BIT))
        return false;
    std::vector<uint16_t> half((size_t)iw * ih * 4);
    q.assign((size_t)iw * ih * 4, 0.0f);
    for (int y = 0; y < ih; y++)
        for (int x = 0; x < iw; x++)
            for (int k = 0; k < 4; k++) {
                int px = x - pad, py = y - pad;
                float v = px >= 0 && py >= 0 && px < w && py < h ? pic[((size_t)py * w + px) * 4 + k] : (k == 3 ? 1.0f : 0.3f);
                size_t i = ((size_t)y * iw + x) * 4 + k;
                half[i] = gh_half(v);
                q[i] = gh_float(half[i]);
            }
    return gh_upload(c.g, &im, half.data(), 8, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
}

static bool make_output(Ctx &c, GhImage &im, int w, int h, VkFormat f = VK_FORMAT_UNDEFINED) {
    if (f == VK_FORMAT_UNDEFINED) f = c.out_fmt;
    if (!gh_image(c.g, &im, f, (uint32_t)w, (uint32_t)h, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT))
        return false;
    if (f == VK_FORMAT_R32G32B32A32_SFLOAT) return gh_fill(c.g, &im, SENTINEL, 16, VK_IMAGE_LAYOUT_GENERAL);
    if (f == VK_FORMAT_R16G16B16A16_SFLOAT) {
        uint16_t h4[4];
        for (int k = 0; k < 4; k++) h4[k] = gh_half(SENTINEL[k]);
        return gh_fill(c.g, &im, h4, 8, VK_IMAGE_LAYOUT_GENERAL);
    }
    uint32_t packed = 0;   // A2B10G10R10
    return gh_fill(c.g, &im, &packed, 4, VK_IMAGE_LAYOUT_GENERAL);
}

static std::vector<float> read_output(Ctx &c, GhImage &im) {
    std::vector<float> out((size_t)im.w * im.h * 4);
    if (im.format == VK_FORMAT_R32G32B32A32_SFLOAT) gh_download(c.g, &im, VK_IMAGE_LAYOUT_GENERAL, out.data(), 16);
    else if (im.format == VK_FORMAT_R16G16B16A16_SFLOAT) {
        std::vector<uint16_t> h(out.size());
        gh_download(c.g, &im, VK_IMAGE_LAYOUT_GENERAL, h.data(), 8);
        for (size_t i = 0; i < h.size(); i++) out[i] = gh_float(h[i]);
    } else {
        std::vector<uint32_t> p((size_t)im.w * im.h);
        gh_download(c.g, &im, VK_IMAGE_LAYOUT_GENERAL, p.data(), 4);
        for (size_t i = 0; i < p.size(); i++) {
            out[i * 4 + 0] = (float)(p[i] & 1023) / 1023.0f;
            out[i * 4 + 1] = (float)(p[i] >> 10 & 1023) / 1023.0f;
            out[i * 4 + 2] = (float)(p[i] >> 20 & 1023) / 1023.0f;
            out[i * 4 + 3] = (float)(p[i] >> 30) / 3.0f;
        }
    }
    return out;
}

static CgImage cg_image(const GhImage &im, CgRect rect, VkImageLayout layout) {
    CgImage i = {};
    i.image = im.image;
    i.view = im.view;
    i.format = im.format;
    i.width = im.w;
    i.height = im.h;
    i.rect = rect;
    i.layout = layout;
    return i;
}

static CgResult run(Ctx &c, CgPass *p, const CgPassIO &io, const void *params) {
    VkCommandBuffer cmd = gh_begin(c.g);
    CgResult r = cg_pass_record(p, cmd, &io, params);
    if (!gh_submit(c.g)) return CG_ERR_VULKAN;
    return r;
}

// Outside `rect` the sentinel is untouched (tolerance for the output format), and `ref` matches inside: the largest
// difference of the colour channels.
static float compare(const std::vector<float> &out, int ow, CgRect rect, const std::vector<float> &want, float sentinel_tol,
                     int *outside_bad) {
    float worst = 0.0f;
    int bad = 0;
    int oh = (int)(out.size() / 4 / ow);
    for (int y = 0; y < oh; y++)
        for (int x = 0; x < ow; x++) {
            const float *o = &out[((size_t)y * ow + x) * 4];
            bool in = x >= rect.x && y >= rect.y && x < rect.x + (int)rect.width && y < rect.y + (int)rect.height;
            if (!in) {
                for (int k = 0; k < 3; k++) bad += fabsf(o[k] - SENTINEL[k]) > sentinel_tol;
                continue;
            }
            const float *w = &want[((size_t)(y - rect.y) * rect.width + (x - rect.x)) * 3];
            for (int k = 0; k < 3; k++) {
                float d = fabsf(o[k] - w[k]);
                if (!(d <= worst)) {   // (a NaN is the worst)
                    worst = d;
                    if (getenv("CG_TEST_VERBOSE"))
                        printf("    worst so far at %d,%d channel %d: got %.7g, want %.7g\n", x - rect.x, y - rect.y, k,
                               (double)o[k], (double)w[k]);
                }
            }
        }
    if (outside_bad) *outside_bad = bad;
    return worst;
}

#define CASE(name, worst, tol, bad)                                                                                   \
    do {                                                                                                              \
        printf("  %-44s max diff %.2e (tolerance %.0e)%s\n", name, (double)(worst), (double)(tol),                   \
               (bad) ? "  OUTSIDE THE RECTANGLE WRITTEN" : "");                                                      \
        T_CHECK((worst) <= (tol));                                                                                    \
        T_CHECK((bad) == 0);                                                                                          \
    } while (0)

// ---- FSR 1 and the window filter

static void test_fsr1(Ctx &c) {
    const int w = 64, h = 48, pad = 5;
    std::vector<float> q;
    GhImage in, out;
    auto pic = picture(w, h);
    if (!make_input(c, in, pic, w, h, pad, q) || !make_output(c, out, 160, 120)) { T_CHECK(!"images"); return; }
    const ref::Img img{q.data(), w + 2 * pad, h + 2 * pad};
    const CgRect irect = {pad, pad, (uint32_t)w, (uint32_t)h}, orect = {10, 6, 128, 96};
    CgPassDesc d = {CG_PASS_FSR1, {(uint32_t)w, (uint32_t)h}, {128, 96}, 0, 0, VK_FORMAT_UNDEFINED};
    CgPass *p = NULL;
    T_CHECK(cg_pass_create(c.post, &d, &p) == CG_OK);
    if (!p) return;
    T_CHECK(cg_pass_memory(p).resize_bytes >= 128 * 96 * 8);
    CgPassIO io = {};
    io.input = cg_image(in, irect, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    io.output = cg_image(out, orect, VK_IMAGE_LAYOUT_GENERAL);
    uint32_t con[16];
    cg_fsr1_easu_con(con, (float)w, (float)h, (float)img.w, (float)img.h, 128.0f, 96.0f, (float)pad, (float)pad);
    std::vector<float> easu((size_t)128 * 96 * 3), easu4((size_t)128 * 96 * 4);
    for (int y = 0; y < 96; y++)
        for (int x = 0; x < 128; x++) {
            float o[3];
            ref::easu(img, con, x, y, o);
            for (int k = 0; k < 3; k++) {
                easu[((size_t)y * 128 + x) * 3 + k] = o[k];
                easu4[((size_t)y * 128 + x) * 4 + k] = gh_float(gh_half(o[k]));   // (the work image is RGBA16F)
            }
        }
    int bad = 0;
    CgFsr1Params fp = {CG_PASS_FSR1, -1.0f};
    T_CHECK(run(c, p, io, &fp) == CG_OK);
    CASE("FSR 1 EASU 64x48 crop -> 128x96 at 10,6", compare(read_output(c, out), 160, orect, easu, 1e-6f, &bad), 1e-3f, bad);

    fp.sharpness = 0.2f;
    T_CHECK(run(c, p, io, &fp) == CG_OK);
    const ref::Img eimg{easu4.data(), 128, 96};
    std::vector<float> rc((size_t)128 * 96 * 3);
    for (int y = 0; y < 96; y++)
        for (int x = 0; x < 128; x++) ref::rcas(eimg, 0, 0, 128, 96, 0.2f, x, y, &rc[((size_t)y * 128 + x) * 3]);
    // (EASU and RCAS each match to ~1e-7 above and below; between them is the RGBA16F work image, whose rounding of
    // EASU's result the drivers do their own way (truncating comes closer than round-to-even on all three tested),
    // and RCAS's negative lobe amplifies that half-float step by up to 1 / (1 + 4 lobe), about 4x)
    CASE("FSR 1 EASU + RCAS (0.2 stops)", compare(read_output(c, out), 160, orect, rc, 1e-6f, &bad), 6e-3f, bad);

    // 1:1: RCAS alone, on the input
    GhImage out2;
    if (!make_output(c, out2, 80, 60)) { T_CHECK(!"image"); return; }
    CgRect o2 = {7, 5, (uint32_t)w, (uint32_t)h};
    io.output = cg_image(out2, o2, VK_IMAGE_LAYOUT_GENERAL);
    uint64_t skipped = cg_pass_stats(p).skipped;
    fp.sharpness = 0.0f;
    T_CHECK(run(c, p, io, &fp) == CG_OK);
    T_CHECK(cg_pass_stats(p).skipped == skipped + 1);
    std::vector<float> r1((size_t)w * h * 3);
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) ref::rcas(img, pad, pad, w, h, 0.0f, x, y, &r1[((size_t)y * w + x) * 3]);
    CASE("FSR 1 at 1:1: RCAS alone (0 stops)", compare(read_output(c, out2), 80, o2, r1, 1e-6f, &bad), 2e-3f, bad);
    fp.sharpness = -1.0f;
    T_CHECK(run(c, p, io, &fp) == CG_NOOP);   // nothing to do

    // no resize: the EASU image is missing
    T_CHECK(cg_pass_resize(p, CgExtent{0, 0}, CgExtent{0, 0}) == CG_OK);
    io.output = cg_image(out, orect, VK_IMAGE_LAYOUT_GENERAL);
    fp.sharpness = 0.5f;
    T_CHECK(run(c, p, io, &fp) == CG_ERR_SIZE);
    // without RCAS no image is needed; other layouts: the input in TRANSFER_DST, left in SHADER_READ_ONLY
    fp.sharpness = -1.0f;
    {
        VkCommandBuffer cmd = gh_begin(c.g);
        gh_barrier(c.g, cmd, in.image, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        gh_submit(c.g);
    }
    io.input.layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    io.input.final_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    io.output.layout = VK_IMAGE_LAYOUT_GENERAL;
    io.output.final_layout = VK_IMAGE_LAYOUT_GENERAL;
    T_CHECK(run(c, p, io, &fp) == CG_OK);
    CASE("FSR 1 EASU, input from TRANSFER_DST", compare(read_output(c, out), 160, orect, easu, 1e-6f, &bad), 1e-3f, bad);
    // CG_IO_CALLER_SYNC: the caller's barriers, the images in GENERAL
    {
        VkCommandBuffer cmd = gh_begin(c.g);
        gh_barrier(c.g, cmd, in.image, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL);
        CgPassIO s = io;
        s.flags = CG_IO_CALLER_SYNC;
        s.input.layout = VK_IMAGE_LAYOUT_GENERAL;
        s.input.final_layout = VK_IMAGE_LAYOUT_UNDEFINED;
        uint64_t barriers = cg_pass_stats(p).barriers;
        T_CHECK(cg_pass_record(p, cmd, &s, &fp) == CG_OK);
        T_CHECK(cg_pass_stats(p).barriers == barriers);
        gh_barrier(c.g, cmd, out.image, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL);
        gh_barrier(c.g, cmd, in.image, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        gh_submit(c.g);
    }
    CASE("FSR 1 EASU, CG_IO_CALLER_SYNC", compare(read_output(c, out), 160, orect, easu, 1e-6f, &bad), 1e-3f, bad);
    cg_pass_destroy(p);

    // the window filter
    d.kind = CG_PASS_SCALE;
    T_CHECK(cg_pass_create(c.post, &d, &p) == CG_OK);
    if (!p) return;
    io = CgPassIO{};
    io.input = cg_image(in, irect, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    static const char *names[3] = {"linear", "Catmull-Rom", "Lanczos 2"};
    const CgRect sizes[2] = {orect, {3, 4, 40, 30}};
    for (int s = 0; s < 2; s++)
        for (int m = 0; m < 3; m++)
            for (int sh = 0; sh < 2; sh++) {
                CgRect r = sizes[s];
                gh_image_free(c.g, &out);
                make_output(c, out, 160, 120);
                io.output = cg_image(out, r, VK_IMAGE_LAYOUT_GENERAL);
                CgScaleParams sp = {CG_PASS_SCALE, (CgScaleFilter)m, sh ? 0.6f : 0.0f};
                T_CHECK(run(c, p, io, &sp) == CG_OK);
                ref::Scale ref{img, pad, pad, w, h, (int)r.width, (int)r.height, m, sp.sharpness};
                std::vector<float> want((size_t)r.width * r.height * 3);
                for (uint32_t y = 0; y < r.height; y++)
                    for (uint32_t x = 0; x < r.width; x++) ref.at((int)x, (int)y, &want[((size_t)y * r.width + x) * 3]);
                char name[96];
                snprintf(name, sizeof name, "scale %s%s to %ux%u", names[m], sh ? " sharpened" : "", r.width, r.height);
                CASE(name, compare(read_output(c, out), 160, r, want, 1e-6f, &bad), 2e-3f, bad);
            }
    io.output = cg_image(out2, CgRect{0, 0, (uint32_t)w, (uint32_t)h}, VK_IMAGE_LAYOUT_GENERAL);
    CgScaleParams same = {CG_PASS_SCALE, CG_SCALE_LINEAR, 0.0f};
    T_CHECK(run(c, p, io, &same) == CG_NOOP);
    cg_pass_destroy(p);
    gh_image_free(c.g, &in), gh_image_free(c.g, &out), gh_image_free(c.g, &out2);
}

// ---- colour and HDR

static void test_color(Ctx &c) {
    const int w = 50, h = 34;
    std::vector<float> q;
    GhImage in, out;
    if (!make_input(c, in, picture(w, h), w, h, 3, q) || !make_output(c, out, 64, 48)) { T_CHECK(!"images"); return; }
    CgPassDesc d = {CG_PASS_COLOR, {0, 0}, {0, 0}, 0, 0, VK_FORMAT_UNDEFINED};
    CgPass *p = NULL;
    T_CHECK(cg_pass_create(c.post, &d, &p) == CG_OK);
    if (!p) return;
    CgPassIO io = {};
    const CgRect irect = {3, 3, (uint32_t)w, (uint32_t)h}, orect = {9, 7, (uint32_t)w, (uint32_t)h};
    io.input = cg_image(in, irect, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    io.output = cg_image(out, orect, VK_IMAGE_LAYOUT_GENERAL);
    CgColorParams cp = {CG_PASS_COLOR, 0.05f, 1.2f, 0.7f, 1.1f};
    T_CHECK(run(c, p, io, &cp) == CG_OK);
    const ref::Img img{q.data(), w + 6, h + 6};
    std::vector<float> want((size_t)w * h * 3);
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++)
            ref::color(img.at(x + 3, y + 3), cp.brightness, cp.contrast, cp.saturation, cp.gamma, &want[((size_t)y * w + x) * 3]);
    int bad = 0;
    CASE("colour: +5%, contrast 1.2, saturation 0.7, gamma 1.1", compare(read_output(c, out), 64, orect, want, 1e-6f, &bad),
         1e-3f, bad);
    CgColorParams neutral = {CG_PASS_COLOR, 0.0f, 1.0f, 1.0f, 1.0f};
    T_CHECK(run(c, p, io, &neutral) == CG_NOOP);
    cg_pass_destroy(p);
    gh_image_free(c.g, &in), gh_image_free(c.g, &out);
}

static void test_hdr(Ctx &c) {
    const int w = 40, h = 30;
    CgPassDesc d = {CG_PASS_HDR, {0, 0}, {0, 0}, 0, 0, VK_FORMAT_UNDEFINED};
    CgPass *p = NULL;
    T_CHECK(cg_pass_create(c.post, &d, &p) == CG_OK);
    if (!p) return;
    // the menu: premultiplied sRGB, a box of coverage 0.75 and a solid one
    std::vector<float> menu((size_t)w * h * 4, 0.0f);
    for (int y = 4; y < 16; y++)
        for (int x = 4; x < 30; x++) {
            float a = x < 18 ? 0.75f : 1.0f, *m = &menu[((size_t)y * w + x) * 4];
            m[0] = 0.9f * a, m[1] = 0.6f * a, m[2] = 0.2f * a, m[3] = a;
        }
    struct Case {
        const char *name;
        CgHdrParams prm;
        float scale;   // the picture's range
        int pq_input, ui;
        VkFormat fmt;
        float tol;
    } cases[] = {
        {"HDR: SDR, DKB lift, PQ", {CG_PASS_HDR, CG_HDR_IN_SDR, CG_HDR_LIFT_MAX_CHANNEL, CG_HDR_TONEMAP_CLIP, CG_HDR_OUT_PQ, 203, 1000, 0.8f, 1, 1, 203, 1}, 1, 0, 0, VK_FORMAT_UNDEFINED, 2e-3f},
        {"HDR: SDR, Grapnel Expanded, graded, scRGB", {CG_PASS_HDR, CG_HDR_IN_SDR, CG_HDR_LIFT_LUMINANCE, CG_HDR_TONEMAP_CLIP, CG_HDR_OUT_SCRGB, 200, 1000, 0.6f, 1.3f, 1.1f, 200, 1}, 1, 0, 0, VK_FORMAT_UNDEFINED, 2e-4f},
        {"HDR: linear, PsychoV35, PQ", {CG_PASS_HDR, CG_HDR_IN_LINEAR, CG_HDR_LIFT_NONE, CG_HDR_TONEMAP_PSYCHOV35, CG_HDR_OUT_PQ, 203, 1000, 0, 1, 1, 203, 1}, 12, 0, 0, VK_FORMAT_UNDEFINED, 2e-3f},
        {"HDR: linear, PsychoV35 gain 1.4, scRGB", {CG_PASS_HDR, CG_HDR_IN_LINEAR, CG_HDR_LIFT_NONE, CG_HDR_TONEMAP_PSYCHOV35, CG_HDR_OUT_SCRGB, 250, 800, 0, 1, 1, 250, 1.4f}, 30, 0, 0, VK_FORMAT_UNDEFINED, 2e-4f},
        {"HDR: linear, clipped, PQ", {CG_PASS_HDR, CG_HDR_IN_LINEAR, CG_HDR_LIFT_NONE, CG_HDR_TONEMAP_CLIP, CG_HDR_OUT_PQ, 203, 600, 0, 1, 1, 203, 1}, 6, 0, 0, VK_FORMAT_UNDEFINED, 2e-3f},
        {"HDR: native PQ passed through", {CG_PASS_HDR, CG_HDR_IN_PQ, CG_HDR_LIFT_NONE, CG_HDR_TONEMAP_CLIP, CG_HDR_OUT_PQ, 203, 1000, 0, 1, 1, 203, 1}, 1, 1, 0, VK_FORMAT_UNDEFINED, 0.0f},
        {"HDR: native PQ graded, PQ", {CG_PASS_HDR, CG_HDR_IN_PQ, CG_HDR_LIFT_NONE, CG_HDR_TONEMAP_CLIP, CG_HDR_OUT_PQ, 203, 1000, 0, 1.5f, 1, 203, 1}, 1, 1, 0, VK_FORMAT_UNDEFINED, 2e-3f},
        {"HDR: native PQ to scRGB", {CG_PASS_HDR, CG_HDR_IN_PQ, CG_HDR_LIFT_NONE, CG_HDR_TONEMAP_CLIP, CG_HDR_OUT_SCRGB, 203, 1000, 0, 1, 1, 203, 1}, 1, 1, 0, VK_FORMAT_UNDEFINED, 2e-4f},
        {"HDR: SDR, DKB lift, menu at 250 nits, PQ", {CG_PASS_HDR, CG_HDR_IN_SDR, CG_HDR_LIFT_MAX_CHANNEL, CG_HDR_TONEMAP_CLIP, CG_HDR_OUT_PQ, 203, 1000, 0.8f, 1, 1, 250, 1}, 1, 0, 1, VK_FORMAT_UNDEFINED, 2e-3f},
        {"HDR: SDR, DKB lift, A2B10G10R10", {CG_PASS_HDR, CG_HDR_IN_SDR, CG_HDR_LIFT_MAX_CHANNEL, CG_HDR_TONEMAP_CLIP, CG_HDR_OUT_PQ, 203, 1000, 0.8f, 1, 1, 203, 1}, 1, 0, 0, VK_FORMAT_A2B10G10R10_UNORM_PACK32, 1.5f / 1023.0f},
    };
    for (const Case &k : cases) {
        if (k.fmt == VK_FORMAT_A2B10G10R10_UNORM_PACK32 && !cg_post_output_format_ok(c.post, k.fmt)) {
            printf("  %-44s skipped: no A2B10G10R10 storage\n", k.name);
            continue;
        }
        std::vector<float> pic = picture(w, h, k.scale), q;
        if (k.pq_input)   // PQ codes of 0..1000 nits
            for (size_t i = 0; i < pic.size(); i++)
                if (i % 4 != 3) pic[i] = ref::pq(pic[i] * 1000.0f);
        GhImage in, out, ui;
        if (!make_input(c, in, pic, w, h, 2, q) || !make_output(c, out, w + 8, h + 6, k.fmt)) { T_CHECK(!"images"); return; }
        std::vector<float> uq;
        if (k.ui && !make_input(c, ui, menu, w, h, 0, uq)) { T_CHECK(!"menu"); return; }
        CgPassIO io = {};
        const CgRect orect = {4, 3, (uint32_t)w, (uint32_t)h};
        io.input = cg_image(in, CgRect{2, 2, (uint32_t)w, (uint32_t)h}, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        io.output = cg_image(out, orect, VK_IMAGE_LAYOUT_GENERAL);
        if (k.ui) io.ui = cg_image(ui, CgRect{0, 0, 0, 0}, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        T_CHECK(run(c, p, io, &k.prm) == CG_OK);
        ref::HdrRef r = {k.prm.input, k.prm.lift, k.prm.tonemap, k.prm.output, k.prm.paper_white, k.prm.peak,
                         k.prm.lift ? k.prm.knee : 1.0f, k.prm.contrast, k.prm.exposure, k.prm.ui_white,
                         k.prm.tonemap_gain, 1};
        const ref::Img img{q.data(), w + 4, h + 4};
        std::vector<float> want((size_t)w * h * 3);
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++) {
                const float *ut = k.ui ? &uq[((size_t)y * w + x) * 4] : NULL;
                r.at(img.at(x + 2, y + 2), ut, &want[((size_t)y * w + x) * 3]);
            }
        int bad = 0;
        float sent = k.fmt == VK_FORMAT_A2B10G10R10_UNORM_PACK32 ? 2.0f : 1e-6f;   // (the A2B10 image holds no sentinel)
        float worst = compare(read_output(c, out), w + 8, orect, want, sent, &bad);
        // scRGB is relative: its tolerance scales with the largest value (peak / 80)
        float tol = k.prm.output == CG_HDR_OUT_SCRGB ? k.tol * k.prm.peak / 80.0f : k.tol;
        CASE(k.name, worst, tol, bad);
        gh_image_free(c.g, &in), gh_image_free(c.g, &out);
        if (k.ui) gh_image_free(c.g, &ui);
    }
    CgPassStats st = cg_pass_stats(p);
    T_CHECK(st.skipped == 1);   // the passthrough case
    cg_pass_destroy(p);
}

// ---- SMAA

static void test_smaa(Ctx &c, CgPostContext *nodirect) {
    const int w = 72, h = 52;
    // a binary picture with stair edges (a slanted half plane and a rotated square)
    std::vector<float> pic((size_t)w * h * 4);
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            float u = x - 36.0f, v = y - 26.0f;
            bool on = (x * 3 + y * 7 < 260) != (fabsf(u * 0.8f + v * 0.6f) + fabsf(-u * 0.6f + v * 0.8f) < 14.0f);
            float *p = &pic[((size_t)y * w + x) * 4];
            p[0] = on ? 0.95f : 0.05f, p[1] = on ? 0.9f : 0.1f, p[2] = on ? 0.85f : 0.15f, p[3] = 1.0f;
            if (y >= 40) {   // low-contrast stairs (steps of 0.08): above the ultra preset's threshold (0.05), below low's (0.15)
                float v = 0.4f + 0.08f * (float)((x + (y - 40) * 3) / 9 % 2);
                p[0] = p[1] = p[2] = v;
            }
        }
    std::vector<float> q, q2;
    GhImage whole, padded, out;
    if (!make_input(c, whole, pic, w, h, 0, q) || !make_input(c, padded, pic, w, h, 6, q2) || !make_output(c, out, w + 10, h + 10))
        { T_CHECK(!"images"); return; }
    const CgRect orect = {5, 4, (uint32_t)w, (uint32_t)h};
    std::vector<float> first;
    float preset_diff = 0.0f;
    for (int preset = 0; preset < 4; preset++) {
        std::vector<float> results[3];
        CgPostContext *ctxs[3] = {c.post, c.post, nodirect};
        for (int k = 0; k < 3; k++) {   // in place, copied, copied by the switch
            if (!ctxs[k]) continue;
            CgPassDesc d = {CG_PASS_SMAA, {(uint32_t)w, (uint32_t)h}, {(uint32_t)w, (uint32_t)h}, 0, 0, VK_FORMAT_UNDEFINED};
            CgPass *p = NULL;
            T_CHECK(cg_pass_create(ctxs[k], &d, &p) == CG_OK);
            if (!p) return;
            CgPassIO io = {};
            io.input = k == 1 ? cg_image(padded, CgRect{6, 6, (uint32_t)w, (uint32_t)h}, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)
                              : cg_image(whole, CgRect{0, 0, 0, 0}, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            io.output = cg_image(out, orect, VK_IMAGE_LAYOUT_GENERAL);
            CgSmaaParams sp = {CG_PASS_SMAA, (CgSmaaPreset)preset};
            T_CHECK(run(c, p, io, &sp) == CG_OK);
            T_CHECK(cg_pass_stats(p).skipped == (k == 0 ? 1u : 0u));
            results[k] = read_output(c, out);
            if (k == 0) {   // another size than the resize's
                io.input.rect = CgRect{0, 0, (uint32_t)w - 2, (uint32_t)h};
                io.output.rect = CgRect{0, 0, (uint32_t)w - 2, (uint32_t)h};
                T_CHECK(run(c, p, io, &sp) == CG_ERR_SIZE);
            }
            cg_pass_destroy(p);
        }
        // flat areas (no other colour within 3 pixels) unchanged; pixels at edges blended; nothing outside
        int changed = 0, flat_bad = 0, outside = 0, edge_px = 0;
        float worst_flat = 0.0f;
        for (int y = 0; y < h + 10; y++)
            for (int x = 0; x < w + 10; x++) {
                const float *o = &results[0][((size_t)y * (w + 10) + x) * 4];
                int px = x - orect.x, py = y - orect.y;
                if (px < 0 || py < 0 || px >= w || py >= h) {
                    outside += fabsf(o[0] - SENTINEL[0]) > 1e-6f;
                    continue;
                }
                const float *s = &q[((size_t)py * w + px) * 4];
                bool flat = true;
                for (int dy = -3; dy <= 3 && flat; dy++)
                    for (int dx = -3; dx <= 3; dx++) {
                        int nx = std::clamp(px + dx, 0, w - 1), ny = std::clamp(py + dy, 0, h - 1);
                        if (q[((size_t)ny * w + nx) * 4] != s[0]) flat = false;
                    }
                float dmax = 0.0f;
                for (int k = 0; k < 3; k++) dmax = std::max(dmax, fabsf(o[k] - s[k]));
                if (flat) worst_flat = std::max(worst_flat, dmax), flat_bad += dmax > 1e-3f;
                else if (py < 37) edge_px++, changed += dmax > 0.02f;   // (the high-contrast part)
            }
        float agree = 0.0f, agree2 = 0.0f;
        for (size_t i = 0; i < results[0].size(); i++) {
            agree = std::max(agree, fabsf(results[0][i] - results[1][i]));
            if (nodirect) agree2 = std::max(agree2, fabsf(results[0][i] - results[2][i]));
        }
        printf("  SMAA %-6s: %d of %d edge pixels blended, flat areas max diff %.1e, in place vs copied %.1e / %.1e\n",
               preset == 0 ? "low" : preset == 1 ? "medium" : preset == 2 ? "high" : "ultra", changed, edge_px,
               (double)worst_flat, (double)agree, (double)agree2);
        T_CHECK(flat_bad == 0);
        T_CHECK(changed > edge_px / 8);
        T_CHECK(outside == 0);
        T_CHECK(agree <= 1e-3f && agree2 <= 1e-3f);
        if (preset == 0) first = results[0];
        else
            for (size_t i = 0; i < first.size(); i++) preset_diff = std::max(preset_diff, fabsf(first[i] - results[0][i]));
    }
    printf("  SMAA low vs the other presets: max diff %.2f (the thresholds and searches differ)\n", (double)preset_diff);
    T_CHECK(preset_diff > 0.01f);
    gh_image_free(c.g, &whole), gh_image_free(c.g, &padded), gh_image_free(c.g, &out);
}

// ---- CRT

static void test_crt(Ctx &c) {
    const int w = 96, h = 64;
    std::vector<float> q;
    GhImage in, out;
    if (!make_input(c, in, picture(w, h), w, h, 4, q) || !make_output(c, out, 300, 220)) { T_CHECK(!"images"); return; }
    CgPassDesc d = {CG_PASS_CRT, {0, 0}, {280, 210}, 0, 0, VK_FORMAT_UNDEFINED};
    CgPass *p = NULL;
    T_CHECK(cg_pass_create(c.post, &d, &p) == CG_OK);
    if (!p) return;
    const char *names[5] = {"", "Lottes grille", "Lottes TV", "Hyllian", "zfast"};
    const CgRect rects[2] = {{10, 5, 280, 210}, {20, 30, 200, 120}};
    for (int f = 1; f <= 4; f++)
        for (uint32_t lines : {240u, 480u, 720u})
            for (const CgRect &r : rects) {
                gh_image_free(c.g, &out);
                make_output(c, out, 300, 220);
                CgPassIO io = {};
                io.input = cg_image(in, CgRect{4, 4, (uint32_t)w, (uint32_t)h}, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
                io.output = cg_image(out, r, VK_IMAGE_LAYOUT_GENERAL);
                CgCrtParams cp = {CG_PASS_CRT, (CgCrtFilter)f, lines};
                T_CHECK(run(c, p, io, &cp) == CG_OK);
                auto o = read_output(c, out);
                int outside = 0, range = 0;
                double sum = 0, row_var = 0;
                std::vector<double> rows(r.height, 0.0);
                for (int y = 0; y < 220; y++)
                    for (int x = 0; x < 300; x++) {
                        const float *v = &o[((size_t)y * 300 + x) * 4];
                        bool inside = x >= r.x && y >= r.y && x < r.x + (int)r.width && y < r.y + (int)r.height;
                        if (!inside) {
                            outside += fabsf(v[0] - SENTINEL[0]) > 1e-6f || fabsf(v[2] - SENTINEL[2]) > 1e-6f;
                            continue;
                        }
                        for (int k = 0; k < 3; k++) range += !(v[k] >= 0.0f && v[k] <= 1.0f);
                        sum += v[1];
                        rows[y - r.y] += v[1];
                    }
                double mean = sum / ((double)r.width * r.height);
                for (uint32_t y = 0; y + 1 < r.height; y++) row_var += fabs(rows[y + 1] - rows[y]) / r.width;
                row_var /= r.height;
                CgExtent ras = cg_crt_raster(r.width, r.height, lines);
                if (lines == 240 && r.width == 280)
                    printf("  CRT %-13s %3u lines (raster %ux%u): mean %.3f, line-to-line change %.3f\n", names[f], lines,
                           ras.width, ras.height, mean, row_var);
                T_CHECK(outside == 0);
                T_CHECK(range == 0);
                T_CHECK(mean > 0.05 && mean < 0.9);
                T_CHECK(row_var > 1e-3);   // (scanlines or a mask: rows are not all alike)
            }
    // a larger output than the resize's
    CgPassIO io = {};
    io.input = cg_image(in, CgRect{4, 4, (uint32_t)w, (uint32_t)h}, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    io.output = cg_image(out, CgRect{0, 0, 300, 220}, VK_IMAGE_LAYOUT_GENERAL);
    CgCrtParams cp = {CG_PASS_CRT, CG_CRT_ZFAST, 720};
    T_CHECK(run(c, p, io, &cp) == CG_ERR_SIZE);
    cg_pass_destroy(p);
    gh_image_free(c.g, &in), gh_image_free(c.g, &out);
}

static void log_line(void *, const char *m) { printf("    [post] %s\n", m); }

}   // namespace

int main(void) {
    Gh g;
    if (!gh_init(&g, "t_gpu_post")) return 0;
    int ran = 0;
    for (uint32_t i = 0; i < g.nphys; i++) {
        if (!gh_open(&g, i, "t_gpu_post")) continue;
        printf("t_gpu_post: %s (Vulkan %u.%u, driver 0x%x)\n", g.props.deviceName, VK_API_VERSION_MAJOR(g.props.apiVersion),
               VK_API_VERSION_MINOR(g.props.apiVersion), g.props.driverVersion);
        CgPostDeviceDesc desc = GH_POST_DESC(&g);
        desc.log = log_line;
        CgPostContext *post = NULL, *nodirect = NULL;
        T_CHECK(cg_post_context_create(&desc, &post) == CG_OK);
        desc.disable = CG_OPT_SMAA_DIRECT;
        T_CHECK(cg_post_context_create(&desc, &nodirect) == CG_OK);
        if (post) {
            CgPostCaps caps;
            cg_post_caps(post, &caps);
            T_CHECK(caps.supported & CG_PASS_BIT(CG_PASS_FSR1));
            Ctx c = {&g, post, cg_post_output_format_ok(post, VK_FORMAT_R32G32B32A32_SFLOAT) ? VK_FORMAT_R32G32B32A32_SFLOAT
                                                                                            : VK_FORMAT_R16G16B16A16_SFLOAT};
            if (c.out_fmt != VK_FORMAT_R32G32B32A32_SFLOAT) printf("  (outputs RGBA16F: no RGBA32F storage)\n");
            test_fsr1(c);
            test_color(c);
            test_hdr(c);
            test_smaa(c, nodirect);
            test_crt(c);
            ran++;
        }
        cg_post_context_destroy(nodirect);
        cg_post_context_destroy(post);
        gh_close(&g);
    }
    gh_fini(&g);
    if (!ran) printf("t_gpu_post: skipped: no usable device\n");
    return T_DONE();
}
