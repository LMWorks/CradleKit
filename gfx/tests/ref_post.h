// SPDX-License-Identifier: GPL-3.0-or-later
// CPU references of the post-process shaders' formulas, for the tests: FSR 1 EASU and RCAS (ports of AMD's
// ffx_fsr1.h float paths, MIT, with the same bit-level approximations), DKB's window filter (scale.comp), the colour
// adjustment, the HDR encode (hdr_encode.comp), and PsychoV35 twice: the reduced form the shader uses (Grapnel's
// psychov35.h) and a port of the reference Grapnel tests it against (tests/test_psychov35.py, itself a line-by-line
// port of RenoDX's scene_tonemap.slangi and test35.hlsl; RenoDX: Copyright (c) 2025 Carlos Lopez Jr., MIT).
// Images are float RGBA, row-major, w * h * 4.
#pragma once

#include <math.h>
#include <stdint.h>
#include <string.h>

#include <algorithm>

namespace ref {

struct Img {
    const float *px;
    int w, h;
    const float *at(int x, int y) const {
        x = std::clamp(x, 0, w - 1);
        y = std::clamp(y, 0, h - 1);
        return px + ((size_t)y * w + x) * 4;
    }
};

static inline float f_of(uint32_t u) {
    float f;
    memcpy(&f, &u, 4);
    return f;
}
static inline uint32_t u_of(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    return u;
}
static inline float sat(float v) { return std::min(std::max(v, 0.0f), 1.0f); }
static inline float prx_lo_rcp(float a) { return f_of(0x7ef07ebbu - u_of(a)); }
static inline float prx_lo_rsq(float a) { return f_of(0x5f347d74u - (u_of(a) >> 1)); }
static inline float prx_med_rcp(float a) {
    float b = f_of(0x7ef19fffu - u_of(a));
    return b * (-b * a + 2.0f);
}

// ---- FSR 1 EASU (ffx_fsr1.h FsrEasuF; textureGather emulated on a clamp-to-edge image)

struct Gather {
    float v[4];   // x: (0, 1), y: (1, 1), z: (1, 0), w: (0, 0) of the 2x2 footprint
};
static inline Gather gather(const Img &im, float u, float v, int c) {
    int x = (int)floorf(u * (float)im.w - 0.5f), y = (int)floorf(v * (float)im.h - 0.5f);
    return Gather{{im.at(x, y + 1)[c], im.at(x + 1, y + 1)[c], im.at(x + 1, y)[c], im.at(x, y)[c]}};
}

static inline void easu_set(float dir[2], float &len, const float pp[2], int s, float lA, float lB, float lC, float lD,
                            float lE) {
    float w = s == 0 ? (1 - pp[0]) * (1 - pp[1]) : s == 1 ? pp[0] * (1 - pp[1]) : s == 2 ? (1 - pp[0]) * pp[1] : pp[0] * pp[1];
    float dc = lD - lC, cb = lC - lB;
    float lenX = std::max(fabsf(dc), fabsf(cb));
    lenX = prx_lo_rcp(lenX);
    float dirX = lD - lB;
    dir[0] += dirX * w;
    lenX = sat(fabsf(dirX) * lenX);
    lenX *= lenX;
    len += lenX * w;
    float ec = lE - lC, ca = lC - lA;
    float lenY = std::max(fabsf(ec), fabsf(ca));
    lenY = prx_lo_rcp(lenY);
    float dirY = lE - lA;
    dir[1] += dirY * w;
    lenY = sat(fabsf(dirY) * lenY);
    lenY *= lenY;
    len += lenY * w;
}

static inline void easu_tap(float aC[3], float &aW, float ox, float oy, const float dir[2], const float len[2], float lob,
                            float clp, const float c[3]) {
    float vx = ox * dir[0] + oy * dir[1], vy = ox * -dir[1] + oy * dir[0];
    vx *= len[0], vy *= len[1];
    float d2 = std::min(vx * vx + vy * vy, clp);
    float wB = 2.0f / 5.0f * d2 - 1.0f, wA = lob * d2 - 1.0f;
    wB *= wB, wA *= wA;
    wB = 25.0f / 16.0f * wB - (25.0f / 16.0f - 1.0f);
    float w = wB * wA;
    for (int i = 0; i < 3; i++) aC[i] += c[i] * w;
    aW += w;
}

static inline void easu(const Img &im, const uint32_t con[16], int ox, int oy, float out[3]) {
    float pp[2] = {(float)ox * f_of(con[0]) + f_of(con[2]), (float)oy * f_of(con[1]) + f_of(con[3])};
    float fp[2] = {floorf(pp[0]), floorf(pp[1])};
    pp[0] -= fp[0], pp[1] -= fp[1];
    float p0[2] = {fp[0] * f_of(con[4]) + f_of(con[6]), fp[1] * f_of(con[5]) + f_of(con[7])};
    float p1[2] = {p0[0] + f_of(con[8]), p0[1] + f_of(con[9])};
    float p2[2] = {p0[0] + f_of(con[10]), p0[1] + f_of(con[11])};
    float p3[2] = {p0[0] + f_of(con[12]), p0[1] + f_of(con[13])};
    Gather bczz[3], ijfe[3], klhg[3], zzon[3];
    for (int c = 0; c < 3; c++) {
        bczz[c] = gather(im, p0[0], p0[1], c);
        ijfe[c] = gather(im, p1[0], p1[1], c);
        klhg[c] = gather(im, p2[0], p2[1], c);
        zzon[c] = gather(im, p3[0], p3[1], c);
    }
    auto L = [](const Gather g[3], int k) { return g[2].v[k] * 0.5f + (g[0].v[k] * 0.5f + g[1].v[k]); };
    float bL = L(bczz, 0), cL = L(bczz, 1), iL = L(ijfe, 0), jL = L(ijfe, 1), fL = L(ijfe, 2), eL = L(ijfe, 3);
    float kL = L(klhg, 0), lL = L(klhg, 1), hL = L(klhg, 2), gL = L(klhg, 3), oL = L(zzon, 2), nL = L(zzon, 3);
    float dir[2] = {0, 0}, len = 0;
    easu_set(dir, len, pp, 0, bL, eL, fL, gL, jL);
    easu_set(dir, len, pp, 1, cL, fL, gL, hL, kL);
    easu_set(dir, len, pp, 2, fL, iL, jL, kL, nL);
    easu_set(dir, len, pp, 3, gL, jL, kL, lL, oL);
    float dirR = dir[0] * dir[0] + dir[1] * dir[1];
    bool zro = dirR < 1.0f / 32768.0f;
    dirR = prx_lo_rsq(dirR);
    dirR = zro ? 1.0f : dirR;
    dir[0] = zro ? 1.0f : dir[0];
    dir[0] *= dirR, dir[1] *= dirR;
    len = len * 0.5f;
    len *= len;
    float stretch = (dir[0] * dir[0] + dir[1] * dir[1]) * prx_lo_rcp(std::max(fabsf(dir[0]), fabsf(dir[1])));
    float len2[2] = {1.0f + (stretch - 1.0f) * len, 1.0f + -0.5f * len};
    float lob = 0.5f + (float)((1.0 / 4.0 - 0.04) - 0.5) * len;
    float clp = prx_lo_rcp(lob);
    float mn[3], mx[3];
    for (int c = 0; c < 3; c++) {
        float a = ijfe[c].v[2], b = klhg[c].v[3], d = ijfe[c].v[1], e = klhg[c].v[0];
        mn[c] = std::min(std::min(std::min(a, b), d), e);
        mx[c] = std::max(std::max(std::max(a, b), d), e);
    }
    float aC[3] = {0, 0, 0}, aW = 0;
    struct T { float x, y; const Gather *g; int k; } taps[12] = {
        {0, -1, bczz, 0}, {1, -1, bczz, 1}, {-1, 1, ijfe, 0}, {0, 1, ijfe, 1}, {0, 0, ijfe, 2}, {-1, 0, ijfe, 3},
        {1, 1, klhg, 0},  {2, 1, klhg, 1},  {2, 0, klhg, 2},  {1, 0, klhg, 3}, {1, 2, zzon, 2}, {0, 2, zzon, 3}};
    for (const T &t : taps) {
        float c[3] = {t.g[0].v[t.k], t.g[1].v[t.k], t.g[2].v[t.k]};
        easu_tap(aC, aW, t.x - pp[0], t.y - pp[1], dir, len2, lob, clp, c);
    }
    for (int c = 0; c < 3; c++) out[c] = std::min(mx[c], std::max(mn[c], aC[c] * (1.0f / aW)));
}

// ---- FSR 1 RCAS (FsrRcasF without denoise; loads clamped to the rectangle as fsr_rcas.comp does)

static inline void rcas(const Img &im, int rx, int ry, int rw, int rh, float sharp_stops, int x, int y, float out[3]) {
    auto ld = [&](int px, int py) { return im.at(rx + std::clamp(px, 0, rw - 1), ry + std::clamp(py, 0, rh - 1)); };
    const float *b = ld(x, y - 1), *d = ld(x - 1, y), *e = ld(x, y), *f = ld(x + 1, y), *h = ld(x, y + 1);
    const float con = exp2f(-sharp_stops);
    float lobe3[3];
    for (int c = 0; c < 3; c++) {
        float mn4 = std::min(std::min(std::min(b[c], d[c]), f[c]), h[c]);
        float mx4 = std::max(std::max(std::max(b[c], d[c]), f[c]), h[c]);
        float hitMin = std::min(mn4, e[c]) * (1.0f / (4.0f * mx4));
        float hitMax = (1.0f - std::max(mx4, e[c])) * (1.0f / (4.0f * mn4 - 4.0f));
        lobe3[c] = std::max(-hitMin, hitMax);
    }
    float lobe = std::max(-(0.25f - 1.0f / 16.0f), std::min(std::max(std::max(lobe3[0], lobe3[1]), lobe3[2]), 0.0f)) * con;
    float rcpL = prx_med_rcp(4.0f * lobe + 1.0f);
    for (int c = 0; c < 3; c++) out[c] = (lobe * b[c] + lobe * d[c] + lobe * h[c] + lobe * f[c] + e[c]) * rcpL;
}

// ---- colour adjustment (color_grade.comp)

static inline void color(const float in[3], float bri, float con, float sat_, float gamma, float out[3]) {
    float c[3];
    for (int i = 0; i < 3; i++) c[i] = (in[i] + bri - 0.5f) * con + 0.5f;
    float y = c[0] * 0.2126f + c[1] * 0.7152f + c[2] * 0.0722f;
    for (int i = 0; i < 3; i++) {
        float v = y + (c[i] - y) * sat_;
        out[i] = sat(powf(std::max(v, 0.0f), gamma));
    }
}

// ---- DKB's window filter (scale.comp)

struct Scale {
    const Img &im;
    int cx, cy, cw, ch, dw, dh, mode;
    float sharp;
    void pixel(int x, int y, float o[3]) const {
        const float *p = im.at(cx + std::clamp(x, 0, cw - 1), cy + std::clamp(y, 0, ch - 1));
        o[0] = p[0], o[1] = p[1], o[2] = p[2];
    }
    void bilinear(float u, float v, float o[3]) const {
        float px = u * cw - 0.5f, py = v * ch - 0.5f;
        int bx = (int)floorf(px), by = (int)floorf(py);
        float fx = px - bx, fy = py - by, a[3], b[3], c[3], d[3];
        pixel(bx, by, a), pixel(bx + 1, by, b), pixel(bx, by + 1, c), pixel(bx + 1, by + 1, d);
        for (int i = 0; i < 3; i++) {
            float t = a[i] + (b[i] - a[i]) * fx, s = c[i] + (d[i] - c[i]) * fx;
            o[i] = t + (s - t) * fy;
        }
    }
    static float lanczos2(float x) {
        x = fabsf(x);
        if (x < 1e-4f) return 1.0f;
        if (x >= 2.0f) return 0.0f;
        const float p = 3.14159265f * x;
        return 2.0f * sinf(p) * sinf(p * 0.5f) / (p * p);
    }
    static float catmull(float x) {
        x = fabsf(x);
        if (x < 1.0f) return 1.5f * x * x * x - 2.5f * x * x + 1.0f;
        if (x < 2.0f) return -0.5f * x * x * x + 2.5f * x * x - 4.0f * x + 2.0f;
        return 0.0f;
    }
    float kernel(float d) const { return mode == 2 ? lanczos2(d) : mode == 1 ? catmull(d) : std::max(1.0f - fabsf(d), 0.0f); }
    void filtered(float u, float v, float o[3]) const {
        float sx = std::clamp((float)cw / dw, 1.0f, 4.0f), sy = std::clamp((float)ch / dh, 1.0f, 4.0f);
        if (mode == 0 && sx == 1.0f && sy == 1.0f) return bilinear(u, v, o);
        float px = u * cw - 0.5f, py = v * ch - 0.5f, reach = mode == 0 ? 1.0f : 2.0f;
        int lx = (int)floorf(px - reach * sx) + 1, hx = (int)floorf(px + reach * sx);
        int ly = (int)floorf(py - reach * sy) + 1, hy = (int)floorf(py + reach * sy);
        float sum[3] = {0, 0, 0}, wsum = 0, c[3];
        for (int y = ly; y <= hy; y++) {
            float wy = kernel(((float)y - py) / sy);
            for (int x = lx; x <= hx; x++) {
                float w = kernel(((float)x - px) / sx) * wy;
                pixel(x, y, c);
                for (int i = 0; i < 3; i++) sum[i] += w * c[i];
                wsum += w;
            }
        }
        for (int i = 0; i < 3; i++) o[i] = sum[i] / wsum;
    }
    void at(int gx, int gy, float o[3]) const {
        float u = (gx + 0.5f) / dw, v = (gy + 0.5f) / dh;
        filtered(u, v, o);
        if (sharp > 0.0f) {
            float ex = std::max(1.0f / cw, 1.0f / dw), ey = std::max(1.0f / ch, 1.0f / dh);
            float n[3], s[3], w[3], e[3];
            bilinear(u, v - ey, n), bilinear(u, v + ey, s), bilinear(u - ex, v, w), bilinear(u + ex, v, e);
            float lo[3], hi[3], room = 1e30f, lo4[3];
            for (int i = 0; i < 3; i++) {
                lo4[i] = std::min(std::min(n[i], s[i]), std::min(w[i], e[i]));
                float hi4 = std::max(std::max(n[i], s[i]), std::max(w[i], e[i]));
                lo[i] = std::min(lo4[i], o[i]), hi[i] = std::max(hi4, o[i]);
                float tb = lo[i] / std::max(4.0f * hi[i], 1.0f / 1024.0f);
                float tw = (1.0f - hi[i]) / std::max(4.0f - 4.0f * lo4[i], 1.0f / 1024.0f);
                room = std::min(room, std::min(tb, tw));
            }
            float lobe = -std::clamp(room, 0.0f, 0.25f - 1.0f / 16.0f) * std::clamp(sharp, 0.0f, 1.0f);
            for (int i = 0; i < 3; i++)
                o[i] = std::clamp((o[i] + lobe * (n[i] + s[i] + w[i] + e[i])) / (1.0f + 4.0f * lobe), lo[i], hi[i]);
        }
    }
};

// ---- HDR (hdr_encode.comp)

static inline float srgb_to_linear(float c) { return c > 0.04045f ? powf((c + 0.055f) / 1.055f, 2.4f) : c / 12.92f; }
static inline float pq(float nits) {
    const float m1 = 0.1593017578125f, m2 = 78.84375f, c1 = 0.8359375f, c2 = 18.8515625f, c3 = 18.6875f;
    float l = powf(std::clamp(nits / 10000.0f, 0.0f, 1.0f), m1);
    return powf((c1 + c2 * l) / (1.0f + c3 * l), m2);
}
static inline float pq_decode(float e) {
    const float m1 = 0.1593017578125f, m2 = 78.84375f, c1 = 0.8359375f, c2 = 18.8515625f, c3 = 18.6875f;
    float p = powf(std::clamp(e, 0.0f, 1.0f), 1.0f / m2);
    return 10000.0f * powf(std::max(p - c1, 0.0f) / (c2 - c3 * p), 1.0f / m1);
}
static const float TO2020[3][3] = {{0.6274f, 0.3293f, 0.0433f}, {0.0691f, 0.9195f, 0.0114f}, {0.0164f, 0.0880f, 0.8956f}};
static const float TO709[3][3] = {{1.6605f, -0.5876f, -0.0728f}, {-0.1246f, 1.1329f, -0.0083f}, {-0.0182f, -0.1006f, 1.1187f}};
static inline void mul3(const float m[3][3], const float v[3], float o[3]) {
    for (int i = 0; i < 3; i++) o[i] = m[i][0] * v[0] + m[i][1] * v[1] + m[i][2] * v[2];
}

// PsychoV35's reduced form (Grapnel psychov35.h, floats)
static inline void psychov35(const float scene[3], float gain, float peak, float out[3]) {
    static const float kToRatio[3][3] = {{1.51324785f, 3.64325256f, 0.39905514f},
                                         {0.55073221f, 4.31962362f, 0.68519973f},
                                         {0.14901612f, 0.51444296f, 4.89209648f}};
    static const float kToBt2020[3][3] = {{3.09283412f, -2.19752558f, 0.10469146f},
                                          {-0.24194003f, 1.40626676f, -0.16432673f},
                                          {-0.05344957f, 0.03725273f, 1.01619683f}};
    static const float kToBt709[3][3] = {{5.28169094f, -4.47806552f, 0.19637458f},
                                         {-0.65886152f, 1.86655129f, -0.20768976f},
                                         {-0.09159885f, -0.05987826f, 1.15147711f}};
    static const float kLum[3] = {0.2126390059f, 0.7151686788f, 0.0721923154f};
    float u[3] = {scene[0], scene[1], scene[2]}, m[3], fit[3];
    for (int i = 0; i < 3; i++) {
        m[i] = fabsf(u[i]);
        fit[i] = std::clamp(m[i] * (m[i] * 2.51f + 0.03f) / (m[i] * (m[i] * 2.43f + 0.59f) + 0.14f), 0.0f, 1.0f);
    }
    float fmin = std::min(std::min(fit[0], fit[1]), fit[2]), frange = std::max(std::max(fit[0], fit[1]), fit[2]) - fmin;
    bool neutral = frange == 0.0f;
    float span = neutral ? 1.0f : frange, low = std::min(std::min(m[0], m[1]), m[2]);
    float wide = std::max(std::max(m[0], m[1]), m[2]) - low, bent[3];
    for (int i = 0; i < 3; i++) {
        float mv = (fit[i] - fmin) / span * wide + low;
        if (u[i] < 0) mv = -mv;
        if (neutral) mv = u[i];
        bent[i] = (mv - u[i]) * 0.5f + u[i];
    }
    float y = kLum[0] * u[0] + kLum[1] * u[1] + kLum[2] * u[2], by = kLum[0] * bent[0] + kLum[1] * bent[1] + kLum[2] * bent[2];
    if (y > 0 && by > 0)
        for (int i = 0; i < 3; i++) u[i] = bent[i] * (y / by);
    float anchor = std::clamp(gain * (0.18f * 1.4827717799416489f) / peak, 1e-6f, 0.95f), rest = 1.0f - anchor;
    float expo = 1.3355037565264822f / rest, off = log2f(anchor / rest);
    float ratio[3], resp[3], defi[3];
    mul3(kToRatio, u, ratio);
    for (int i = 0; i < 3; i++) {
        ratio[i] = std::max(ratio[i], 0.0f);
        if (ratio[i] > 0) {
            float lat = expo * log2f(ratio[i]) + off;
            resp[i] = 1.0f / (1.0f + exp2f(-lat));
            defi[i] = 1.0f / (1.0f + exp2f(lat));
        } else {
            resp[i] = 0.0f, defi[i] = 1.0f;
        }
    }
    float rm = (resp[0] + resp[1] + resp[2]) / 3.0f, dm = (defi[0] + defi[1] + defi[2]) / 3.0f, res[3], dir[3];
    for (int i = 0; i < 3; i++) res[i] = rm > 0.5f ? dm - defi[i] : resp[i] - rm;
    float radius = sqrtf(res[0] * res[0] + res[1] * res[1] + res[2] * res[2]);
    for (int i = 0; i < 3; i++) dir[i] = radius > 0 ? res[i] / radius : 0.0f;
    float rmean = (ratio[0] + ratio[1] + ratio[2]) / 3.0f, src[3];
    for (int i = 0; i < 3; i++) src[i] = ratio[i] - rmean;
    float sr = sqrtf(src[0] * src[0] + src[1] * src[1] + src[2] * src[2]);
    if (sr > 0 && radius > 0) {
        float mid[3];
        for (int i = 0; i < 3; i++) mid[i] = src[i] / sr + dir[i];
        float ml = sqrtf(mid[0] * mid[0] + mid[1] * mid[1] + mid[2] * mid[2]);
        if (ml > 0)
            for (int i = 0; i < 3; i++) dir[i] = mid[i] / ml;
    }
    float level = peak * rm, headroom = peak * dm, lms[3], tgt[3], scale = 1.0f, o[3];
    for (int i = 0; i < 3; i++) lms[i] = peak * radius * dir[i];
    mul3(kToBt2020, lms, tgt);
    for (int i = 0; i < 3; i++) {
        if (tgt[i] > 0) scale = std::min(scale, headroom / tgt[i]);
        else if (tgt[i] < 0) scale = std::min(scale, level / -tgt[i]);
    }
    for (int i = 0; i < 3; i++) lms[i] *= scale;
    mul3(kToBt709, lms, o);
    for (int i = 0; i < 3; i++) out[i] = std::max(level + o[i], 0.0f);
}

// RenoDX's path as Grapnel's tests/test_psychov35.py ports it (scene_tonemap, psychotm_test35), in double
namespace reno {
inline void mulm(const double m[3][3], const double v[3], double o[3]) {
    for (int i = 0; i < 3; i++) o[i] = m[i][0] * v[0] + m[i][1] * v[1] + m[i][2] * v[2];
}
inline void matmul(const double a[3][3], const double b[3][3], double o[3][3]) {
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) o[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
}
struct M {
    double to_lms[3][3], lms_to_709[3][3], lms_to_2020[3][3], white[3];
    M() {
        static const double B709_XYZ[3][3] = {{.4123907993, .3575843394, .1804807884}, {.2126390059, .7151686788, .0721923154},
                                              {.0193308187, .1191947798, .9505321522}};
        static const double XYZ_709[3][3] = {{3.2409699419, -1.5373831776, -.4986107603}, {-.9692436363, 1.8759675015, .0415550574},
                                             {.0556300797, -.2039769589, 1.0569715142}};
        static const double XYZ_2020[3][3] = {{1.7166511880, -.3556707838, -.2533662814}, {-.6666843518, 1.6164812366, .0157685458},
                                              {.0176398574, -.0427706133, .9421031212}};
        static const double XYZ_LMS[3][3] = {{.2670502842655792, .8471990148492798, -.03470416612462053},
                                             {-.38706882411220156, 1.165429935890458, .10302286696614202},
                                             {.026727793989083093, -.02729131667566509, .5333267257603284}};
        const double(*a)[3] = XYZ_LMS;
        double c0[3] = {a[1][1] * a[2][2] - a[1][2] * a[2][1], a[1][2] * a[2][0] - a[1][0] * a[2][2], a[1][0] * a[2][1] - a[1][1] * a[2][0]};
        double c1[3] = {a[2][1] * a[0][2] - a[2][2] * a[0][1], a[2][2] * a[0][0] - a[2][0] * a[0][2], a[2][0] * a[0][1] - a[2][1] * a[0][0]};
        double c2[3] = {a[0][1] * a[1][2] - a[0][2] * a[1][1], a[0][2] * a[1][0] - a[0][0] * a[1][2], a[0][0] * a[1][1] - a[0][1] * a[1][0]};
        double det = a[0][0] * c0[0] + a[0][1] * c0[1] + a[0][2] * c0[2];
        double inv[3][3];
        const double *cols[3] = {c0, c1, c2};
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++) inv[i][j] = cols[j][i] / det;
        matmul(XYZ_LMS, B709_XYZ, to_lms);
        matmul(XYZ_709, inv, lms_to_709);
        matmul(XYZ_2020, inv, lms_to_2020);
        double one[3] = {1, 1, 1};
        mulm(to_lms, one, white);
    }
};
inline double mean(const double v[3]) { return v[0] + ((v[1] - v[0]) + (v[2] - v[0])) / 3; }
inline double norm(const double v[3]) { return sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]); }
inline void response_logs(double log_q, double k, double n, double &lu, double &ld) {
    double latent = log(k) - log1p(-k) + n * log_q;
    double corr = log1p(exp(-fabs(latent)));
    lu = (std::min(latent, 0.0) - corr);
    double tail = -std::max(latent, 0.0) - corr;
    if (latent > 20) {
        ld = tail;
        return;
    }
    double d = fabs(lu) < .01 ? -lu * (1 + lu * (.5 + lu * (1.0 / 6 + lu / 24))) : 1 - exp(lu);
    ld = log(d);
}
inline void psychotm(const M &m, const double x[3], double peak, double cone, double a_in, double a_out, double out[3]) {
    double lms[3], ai[3], ao[3], xi[3] = {a_in, a_in, a_in}, xo[3] = {a_out, a_out, a_out};
    mulm(m.to_lms, x, lms), mulm(m.to_lms, xi, ai), mulm(m.to_lms, xo, ao);
    double sr[3], k[3], n[3];
    for (int i = 0; i < 3; i++) sr[i] = lms[i] / ai[i], k[i] = ao[i] / (m.white[i] * peak), n[i] = cone / (1 - k[i]);
    if (sr[0] == 0 && sr[1] == 0 && sr[2] == 0) {
        out[0] = out[1] = out[2] = 0;
        return;
    }
    double drive = std::max(std::max(fabs(sr[0]), fabs(sr[1])), fabs(sr[2])), ref[3], resp[3], defi[3];
    for (int i = 0; i < 3; i++) ref[i] = sr[i] / drive;
    double stops = log2(drive);
    for (int i = 0; i < 3; i++) {
        if (ref[i] == 0) resp[i] = 0, defi[i] = 1;
        else {
            double lu, ld;
            response_logs(log(ref[i]) + stops * log(2.0), k[i], n[i], lu, ld);
            resp[i] = exp(lu), defi[i] = exp(ld);
        }
    }
    double rm = mean(resp), rres[3];
    for (int i = 0; i < 3; i++) rres[i] = rm > .5 ? mean(defi) - defi[i] : resp[i] - rm;
    double scale = std::max(std::max(fabs(rres[0]), fabs(rres[1])), fabs(rres[2])), sres[3];
    for (int i = 0; i < 3; i++) sres[i] = scale > 0 ? rres[i] / scale : 0;
    double srad = norm(sres), radius = scale * srad, dir[3], src[3], mr = mean(ref);
    for (int i = 0; i < 3; i++) dir[i] = srad > 0 ? sres[i] / srad : 0, src[i] = ref[i] - mr;
    double sradius = norm(src);
    if (sradius > 0 && radius > 0) {
        double mid[3];
        for (int i = 0; i < 3; i++) mid[i] = src[i] / sradius + dir[i];
        double ml = norm(mid);
        if (ml > 0)
            for (int i = 0; i < 3; i++) dir[i] = mid[i] / ml;
    }
    double level = peak * rm, headroom = peak * mean(defi), res[3];
    for (int i = 0; i < 3; i++) res[i] = peak * radius * dir[i];
    if (res[0] == 0 && res[1] == 0 && res[2] == 0) {
        out[0] = out[1] = out[2] = level;
        return;
    }
    double t[3], s = 1.0;
    for (int i = 0; i < 3; i++) t[i] = res[i] * m.white[i];
    double td[3];
    mulm(m.lms_to_2020, t, td);
    for (int c = 0; c < 3; c++) {
        if (td[c] > 0) s = std::min(s, headroom / td[c]);
        else if (td[c] < 0) s = std::min(s, level / -td[c]);
    }
    for (int i = 0; i < 3; i++) t[i] = res[i] * s * m.white[i];
    double o[3];
    mulm(m.lms_to_709, t, o);
    for (int i = 0; i < 3; i++) out[i] = level + o[i];
}
inline double aces(double v) { return std::min(1.0, std::max(0.0, v * (2.51 * v + .03) / (v * (2.43 * v + .59) + .14))); }
inline void scene_tonemap(const M &mm, const double scene[3], double gain, double peak, double out[3]) {
    double u[3] = {scene[0], scene[1], scene[2]}, m[3], r[3];
    for (int i = 0; i < 3; i++) m[i] = fabs(u[i]), r[i] = aces(m[i]);
    double lo = std::min(std::min(r[0], r[1]), r[2]), rng = std::max(std::max(r[0], r[1]), r[2]) - lo;
    bool neutral = rng == 0;
    double mmin = std::min(std::min(m[0], m[1]), m[2]), mmax = std::max(std::max(m[0], m[1]), m[2]), t[3];
    for (int i = 0; i < 3; i++) {
        t[i] = mmin + (r[i] - lo) / (neutral ? 1 : rng) * (mmax - mmin);
        t[i] = copysign(t[i], u[i]);
        if (neutral) t[i] = u[i];
    }
    double bent[3], w[3] = {.2126390059, .7151686788, .0721923154};
    for (int i = 0; i < 3; i++) bent[i] = u[i] + (t[i] - u[i]) * .5;
    double y = w[0] * u[0] + w[1] * u[1] + w[2] * u[2], yb = w[0] * bent[0] + w[1] * bent[1] + w[2] * bent[2];
    if (y > 0 && yb > 0)
        for (int i = 0; i < 3; i++) u[i] = bent[i] * (y / yb);
    double a_out = .18 * gain * aces(.18) / .18;
    psychotm(mm, u, peak, 1.3355037565264822, .18, a_out, out);
    for (int i = 0; i < 3; i++) out[i] = std::max(0.0, out[i]);
}
}   // namespace reno

struct HdrRef {
    int input, lift, tonemap, output;   // CgHdr* values
    float white, peak, knee, contrast, exposure, ui_white, gain;
    int passthrough;
    float grade(float y) const { return powf(std::max(y * exposure / 0.18f, 0.0f), contrast) * 0.18f; }
    static float shoulder(float x, float m, float p) {
        float k = std::min(1.0f, 0.5f * std::min(m, p)), s = (m - k) / (p - k);
        if (x <= k || fabsf(s - 1.0f) < 1e-4f) return x;
        float t = (x - k) / (m - k);
        if (t >= 1.0f) return p + (x - m);
        float b = 1.0f / (s - 1.0f);
        return k + (p - k) * t * (1.0f + b) / (t + b);
    }
    // c: the sampled input; ui: premultiplied sRGB menu texel or NULL. Out: the stored value.
    void at(const float c[3], const float *ui, float o[3]) const {
        bool graded = contrast != 1.0f || exposure != 1.0f;
        if (input == 2 && output == 0 && !graded && !ui && passthrough) {
            o[0] = c[0], o[1] = c[1], o[2] = c[2];
            return;
        }
        float nits[3];
        if (input == 0) {
            float lin[3], gain_ = 1.0f;
            for (int i = 0; i < 3; i++) lin[i] = srgb_to_linear(sat(c[i]));
            if (lift == 1) {
                float headroom = std::max(peak / white, 1.0f), m = std::max(std::max(lin[0], lin[1]), lin[2]);
                if (m > knee) {
                    float s = (m - knee) / (1.0f - knee);
                    gain_ = (m + (headroom - 1.0f) * s * s) / m;
                }
            } else if (lift == 2) {
                float y = lin[0] * 0.2126f + lin[1] * 0.7152f + lin[2] * 0.0722f;
                float over = std::clamp((y - knee) / std::max(1.0f - knee, 1e-3f), 0.0f, 1.0f);
                gain_ = 1.0f + (peak / white - 1.0f) * over * over;
            }
            mul3(TO2020, lin, nits);
            for (int i = 0; i < 3; i++) nits[i] = std::max(nits[i], 0.0f) * white * gain_;
        } else if (input == 1) {
            float lin[3] = {c[0], c[1], c[2]};
            if (tonemap == 1) psychov35(c, gain, peak / white, lin);
            mul3(TO2020, lin, nits);
            for (int i = 0; i < 3; i++) nits[i] = std::max(nits[i], 0.0f) * white;
        } else {
            for (int i = 0; i < 3; i++) nits[i] = pq_decode(c[i]);
        }
        float y = (nits[0] * 0.2627f + nits[1] * 0.6780f + nits[2] * 0.0593f) / white;
        if (graded && y > 1e-6f) {
            float top = peak / white, f = shoulder(grade(y), grade(top), top) / y;
            for (int i = 0; i < 3; i++) nits[i] *= f;
        }
        if (input == 0 && lift == 2) {
            float yn = nits[0] * 0.2627f + nits[1] * 0.6780f + nits[2] * 0.0593f;
            if (yn > peak)
                for (int i = 0; i < 3; i++) nits[i] *= peak / yn;
        } else if (input != 2) {
            for (int i = 0; i < 3; i++) nits[i] = std::min(nits[i], peak);
        }
        float a = 0.0f, un[3] = {0, 0, 0};
        if (ui && ui[3] > 0.0f) {
            a = ui[3];
            float l[3];
            for (int i = 0; i < 3; i++) l[i] = srgb_to_linear(sat(ui[i] / a));
            mul3(TO2020, l, un);
            for (int i = 0; i < 3; i++) un[i] = std::max(un[i], 0.0f) * ui_white;
        }
        if (output == 0) {
            for (int i = 0; i < 3; i++) {
                o[i] = pq(std::max(nits[i], 0.0f));
                if (a > 0) o[i] = o[i] + (pq(un[i]) - o[i]) * a;
            }
        } else {
            if (a > 0)
                for (int i = 0; i < 3; i++) nits[i] = nits[i] + (un[i] - nits[i]) * a;
            mul3(TO709, nits, o);
            for (int i = 0; i < 3; i++) o[i] /= 80.0f;
        }
    }
};

}   // namespace ref
