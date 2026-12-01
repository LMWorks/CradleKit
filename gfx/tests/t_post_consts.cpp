// SPDX-License-Identifier: GPL-3.0-or-later
// The post-process library's constants without a GPU:
//  - every shader's push constant block, read from its SPIR-V (a small reflection of OpMemberDecorate Offset), against
//    the C struct the library pushes (gfx/post/post_internal.h): member count, offsets, size, at most 128 bytes;
//  - FSR 1's EASU and RCAS constants, as AMD's FsrEasuConOffset and FsrRcasCon pack them, against what they mean: the
//    output pixel centre's position in input pixels, the texel steps of the four gathers, 2^-stops;
//  - PsychoV35: the reduced form the HDR shader runs (ref_post.h, from Grapnel's psychov35.h) against RenoDX's path
//    as Grapnel's tests/test_psychov35.py ports it, on that test's 3000 random colours and its bound (2e-4);
//  - the HDR formulas' fixed points (PQ, DKB's lift, Grapnel's grade at 100%).
#include <math.h>
#include <stdio.h>

#include <vector>

#include "post/fsr1_con.h"
#include "post/post_internal.h"
#include "ref_post.h"
#include "t.h"

namespace {

// The push constant block of a SPIR-V module: its member offsets and its size.
struct Block {
    std::vector<uint32_t> offsets;
    uint32_t size = 0;
    bool found = false;
};

Block push_block(const uint32_t *w, size_t words) {
    Block b;
    // ids are below the header's bound (word 3): FSR's EASU has more than 17000
    const size_t bound = words > 3 ? w[3] : 0;
    std::vector<uint32_t> ptr_to(bound, 0), scalar_bytes(bound, 0), vec_of(bound, 0), vec_n(bound, 0), struct_members(bound, 0);
    std::vector<std::vector<uint32_t>> member_types(bound);
    std::vector<std::vector<int64_t>> offsets(bound);
    uint32_t pc_ptr = 0;
    for (size_t i = 5; i < words;) {
        uint32_t op = w[i] & 0xffff, n = w[i] >> 16;
        if (!n || i + n > words) break;
        const uint32_t *a = w + i + 1;
        if (op == 21 || op == 22) scalar_bytes[a[0]] = a[1] / 8;                  // OpTypeInt, OpTypeFloat
        else if (op == 23) vec_of[a[0]] = a[1], vec_n[a[0]] = a[2];               // OpTypeVector
        else if (op == 30) {                                                      // OpTypeStruct
            member_types[a[0]].assign(a + 1, a + n - 1);
            struct_members[a[0]] = n - 2;
        } else if (op == 32) ptr_to[a[0]] = a[2];                                 // OpTypePointer
        else if (op == 59 && a[2] == 9) pc_ptr = a[0];                            // OpVariable PushConstant
        else if (op == 72 && a[2] == 35) {                                        // OpMemberDecorate Offset
            if (offsets[a[0]].size() <= a[1]) offsets[a[0]].resize(a[1] + 1, -1);
            offsets[a[0]][a[1]] = a[3];
        }
        i += n;
    }
    if (!pc_ptr) return b;
    uint32_t st = ptr_to[pc_ptr];
    if (!st || !struct_members[st]) return b;
    b.found = true;
    for (int64_t o : offsets[st]) b.offsets.push_back((uint32_t)o);
    uint32_t last = member_types[st].back();
    uint32_t bytes = vec_of[last] ? scalar_bytes[vec_of[last]] * vec_n[last] : scalar_bytes[last];
    b.size = b.offsets.back() + bytes;
    return b;
}

void test_push_layouts() {
    for (uint32_t i = 0; i < cg_push_layout_count; i++) {
        const CgPushLayout &l = cg_push_layouts[i];
        Block b = push_block(l.spv, l.spv_bytes / 4);
        T_CHECK(b.found);
        bool same = b.offsets.size() == l.members;
        for (uint32_t m = 0; same && m < l.members; m++) same = b.offsets[m] == l.offsets[m];
        if (!same || b.size > l.size || l.size > CG_PUSH_BYTES) {
            fprintf(stderr, "%s: the shader's block has %zu members (size %u), the C struct %u (size %u)\n", l.shader,
                    b.offsets.size(), b.size, l.members, l.size);
            for (size_t m = 0; m < b.offsets.size() || m < l.members; m++)
                fprintf(stderr, "  member %zu: shader %d, C %d\n", m, m < b.offsets.size() ? (int)b.offsets[m] : -1,
                        m < l.members ? (int)l.offsets[m] : -1);
        }
        T_CHECK(same);
        T_CHECK(b.size <= l.size);   // (the C struct may round up)
        T_CHECK(l.size <= CG_PUSH_BYTES);
    }
    printf("push constants: %u shaders' blocks match their C structs\n", cg_push_layout_count);
}

void test_fsr1_constants() {
    struct Case { float in_w, in_h, img_w, img_h, out_w, out_h, x, y; } cases[] = {
        {1280, 720, 1280, 720, 2560, 1440, 0, 0}, {1280, 720, 1920, 1080, 3840, 2160, 320, 180},
        {64, 48, 74, 58, 128, 96, 5, 5}, {1600, 900, 1600, 900, 1600, 900, 0, 0}};
    float worst = 0.0f;
    for (const Case &c : cases) {
        uint32_t con[16];
        cg_fsr1_easu_con(con, c.in_w, c.in_h, c.img_w, c.img_h, c.out_w, c.out_h, c.x, c.y);
        // con0: the output pixel centre ip + 0.5 in input pixels, minus 0.5 (texel centres at integers), plus the crop
        for (float ip : {0.0f, 1.0f, 17.0f, c.out_w - 1.0f}) {
            float want_x = (ip + 0.5f) * c.in_w / c.out_w - 0.5f + c.x, got_x = ip * ref::f_of(con[0]) + ref::f_of(con[2]);
            float want_y = (ip + 0.5f) * c.in_h / c.out_h - 0.5f + c.y, got_y = ip * ref::f_of(con[1]) + ref::f_of(con[3]);
            worst = fmaxf(worst, fmaxf(fabsf(want_x - got_x), fabsf(want_y - got_y)));
        }
        // con1..con3: the gathers' positions in normalized coordinates of the whole image (texel steps)
        const float sx = 1.0f / c.img_w, sy = 1.0f / c.img_h;
        const float want[12] = {sx, sy, sx, -sy, -sx, 2 * sy, sx, 2 * sy, 0, 4 * sy, 0, 0};
        for (int k = 0; k < 12; k++) T_CHECK(fabsf(ref::f_of(con[4 + k]) - want[k]) <= 1e-7f * fmaxf(1.0f, fabsf(want[k])));
    }
    printf("FSR 1 EASU constants: output centres within %.1e input pixels of their position\n", (double)worst);
    T_CHECK(worst < 1e-3f);
    for (float stops : {0.0f, 0.2f, 1.0f, 2.0f}) {
        uint32_t con[4];
        cg_fsr1_rcas_con(con, stops);
        T_CHECK(fabsf(ref::f_of(con[0]) - exp2f(-stops)) < 1e-6f);
    }
}

void test_psychov35() {
    const ref::reno::M m;
    // Grapnel's cases: named ones, then 3000 random colours over seven decades, 10% with a zero channel
    struct C { double r, g, b, gain, peak; };
    std::vector<C> cases = {{.18, .18, .18, 1, 1000 / 203.0}, {1, 1, 1, 1, 1000 / 203.0}, {10, 10, 10, 1, 1000 / 203.0},
                            {5, 1, .2, 1, 4}, {0, 0, 0, 1, 5}, {0, 2, 0, 1.5, 5}, {100, 0, 0, .7, 10},
                            {1e-6, 2e-6, 0, 1, 5}, {2e3, 1e3, 5e3, 1, 20}};
    uint64_t s = 35;
    auto rnd = [&]() { s = s * 6364136223846793005ull + 1442695040888963407ull; return (double)(s >> 11) / 9007199254740992.0; };
    for (int i = 0; i < 3000; i++) {
        double scale = pow(10.0, -3 + rnd() * 5.5);
        C c = {pow(rnd(), 3) * scale, pow(rnd(), 3) * scale, pow(rnd(), 3) * scale, pow(10.0, -.5 + rnd() * 1.3),
               2 + rnd() * 48};
        if (rnd() < .1) (&c.r)[(int)(rnd() * 3) % 3] = 0.0;
        cases.push_back(c);
    }
    double worst = 0;
    int nan = 0;
    for (const C &c : cases) {
        const float in[3] = {(float)c.r, (float)c.g, (float)c.b};
        float got[3];
        ref::psychov35(in, (float)c.gain, (float)c.peak, got);
        const double ind[3] = {(double)in[0], (double)in[1], (double)in[2]};
        double want[3];
        ref::reno::scene_tonemap(m, ind, (float)c.gain, (float)c.peak, want);
        double big = fmax(1e-3, fmax(fabs(want[0]), fmax(fabs(want[1]), fabs(want[2])))), err = 0;
        for (int k = 0; k < 3; k++) {
            nan += isnan(got[k]);
            err = fmax(err, fabs(got[k] - want[k]) / big);
        }
        worst = fmax(worst, err);
    }
    // midgray: the game's (ACES(0.18), the tone map's anchor)
    float mid[3];
    const float g18[3] = {.18f, .18f, .18f};
    ref::psychov35(g18, 1.0f, 1000.0f / 203.0f, mid);
    double aces18 = ref::reno::aces(.18);
    printf("PsychoV35: the shader's reduced form vs RenoDX's path, %zu colours: worst relative difference %.2g; "
           "midgray %.6f (ACES %.6f)\n", cases.size(), worst, (double)mid[0], aces18);
    T_CHECK(nan == 0);
    T_CHECK(worst <= 2e-4);
    for (int k = 0; k < 3; k++) T_CHECK(fabs(mid[k] - aces18) < 1e-5);
}

void test_hdr_formulas() {
    // PQ: 203 nits (BT.2408's reference white) is code 0.5807, 10000 nits is 1, 0 is 0; decode inverts it
    T_CHECK(fabsf(ref::pq(203.0f) - 0.5807f) < 2e-4f);
    T_CHECK(fabsf(ref::pq(10000.0f) - 1.0f) < 1e-6f && ref::pq(0.0f) < 1e-6f);
    float worst = 0;
    for (float n = 0.01f; n < 10000.0f; n *= 1.37f) worst = fmaxf(worst, fabsf(ref::pq_decode(ref::pq(n)) - n) / n);
    T_CHECK(worst < 1e-3f);
    // DKB's lift: the SDR white reaches the peak, mid grey keeps the paper white's level, black stays black
    ref::HdrRef r = {0, 1, 0, 1, 200, 1000, 0.8f, 1, 1, 200, 1, 1};   // (scRGB out: light / 80)
    const float white[3] = {1, 1, 1}, grey[3] = {0.5f, 0.5f, 0.5f}, black[3] = {0, 0, 0};
    float o[3];
    r.at(white, NULL, o);
    T_CHECK(fabsf(o[1] * 80.0f - 1000.0f) < 1.0f);
    r.at(grey, NULL, o);
    T_CHECK(fabsf(o[1] * 80.0f - 200.0f * ref::srgb_to_linear(0.5f)) < 0.1f);
    r.at(black, NULL, o);
    T_CHECK(fabsf(o[0]) < 1e-6f);
    // Grapnel's grade: nothing at contrast and exposure 1 (shoulder(x, m, m) = x), the top onto the peak above it
    T_CHECK(ref::HdrRef::shoulder(0.7f, 3.0f, 3.0f) == 0.7f);
    T_CHECK(fabsf(ref::HdrRef::shoulder(6.0f, 6.0f, 5.0f) - 5.0f) < 1e-5f);
    printf("HDR formulas: PQ(203 nits) %.4f, the lifted white %.0f nits\n", (double)ref::pq(203.0f), 1000.0);
}

}   // namespace

int main(void) {
    test_push_layouts();
    test_fsr1_constants();
    test_psychov35();
    test_hdr_formulas();
    return T_DONE();
}
