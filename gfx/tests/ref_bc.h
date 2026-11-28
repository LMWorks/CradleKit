// SPDX-License-Identifier: GPL-3.0-or-later
// CPU decoders of the blocks the GPU encoders write (BC1, BC3, BC7 mode 6), for the round-trip tests
// (t_gpu_transcode.c). From the Khronos Data Format Specification 1.3, S3TC and BPTC chapters; BC1/BC3 interpolate
// with integer thirds and sevenths/fifths as the D3D reference decoder does.
#pragma once
#include <stdint.h>
#include <string.h>

static void ref_565(uint32_t c, int o[3]) {
    int r = (int)(c >> 11 & 31), g = (int)(c >> 5 & 63), b = (int)(c & 31);
    o[0] = r << 3 | r >> 2, o[1] = g << 2 | g >> 4, o[2] = b << 3 | b >> 2;
}

// One BC1 colour block (8 bytes) to 16 RGBA texels; alpha: 255, or 0 for the three-colour mode's black.
static void ref_bc1_block(const uint8_t *b, uint8_t out[16][4], int bc3) {
    uint32_t c0 = (uint32_t)b[0] | (uint32_t)b[1] << 8, c1 = (uint32_t)b[2] | (uint32_t)b[3] << 8;
    uint32_t idx = (uint32_t)b[4] | (uint32_t)b[5] << 8 | (uint32_t)b[6] << 16 | (uint32_t)b[7] << 24;
    int p[4][4];
    ref_565(c0, p[0]), ref_565(c1, p[1]);
    p[0][3] = p[1][3] = 255;
    for (int k = 0; k < 3; k++) {
        if (c0 > c1 || bc3) {
            p[2][k] = (2 * p[0][k] + p[1][k]) / 3;
            p[3][k] = (p[0][k] + 2 * p[1][k]) / 3;
        } else {
            p[2][k] = (p[0][k] + p[1][k]) / 2;
            p[3][k] = 0;
        }
    }
    p[2][3] = 255, p[3][3] = (c0 > c1 || bc3) ? 255 : 0;
    for (int i = 0; i < 16; i++) {
        int s = (int)(idx >> (2 * i) & 3);
        for (int k = 0; k < 4; k++) out[i][k] = (uint8_t)p[s][k];
    }
}

static void ref_bc3_block(const uint8_t *b, uint8_t out[16][4]) {
    ref_bc1_block(b + 8, out, 1);
    int a[8];
    a[0] = b[0], a[1] = b[1];
    if (a[0] > a[1])
        for (int i = 1; i < 7; i++) a[i + 1] = ((7 - i) * a[0] + i * a[1]) / 7;
    else {
        for (int i = 1; i < 5; i++) a[i + 1] = ((5 - i) * a[0] + i * a[1]) / 5;
        a[6] = 0, a[7] = 255;
    }
    uint64_t bits = 0;
    for (int i = 0; i < 6; i++) bits |= (uint64_t)b[2 + i] << (8 * i);
    for (int i = 0; i < 16; i++) out[i][3] = (uint8_t)a[bits >> (3 * i) & 7];
}

// n bits of the 128-bit block at *pos, least significant first.
static int ref_bits(const uint8_t *b, int *pos, int n) {
    int v = 0;
    for (int i = 0; i < n; i++, (*pos)++) v |= (b[*pos >> 3] >> (*pos & 7) & 1) << i;
    return v;
}

// BC7 mode 6 only; 0 when the block is another mode.
static int ref_bc7_block(const uint8_t *b, uint8_t out[16][4]) {
    static const int W4[16] = {0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64};
    if ((b[0] & 0x7f) != 0x40) return 0;
    int pos = 7, e[2][4];
    for (int c = 0; c < 4; c++)
        for (int k = 0; k < 2; k++) e[k][c] = ref_bits(b, &pos, 7);
    int p0 = ref_bits(b, &pos, 1), p1 = ref_bits(b, &pos, 1);
    for (int c = 0; c < 4; c++) e[0][c] = e[0][c] << 1 | p0, e[1][c] = e[1][c] << 1 | p1;
    for (int i = 0; i < 16; i++) {
        int w = W4[ref_bits(b, &pos, i == 0 ? 3 : 4)];
        for (int c = 0; c < 4; c++) out[i][c] = (uint8_t)(((64 - w) * e[0][c] + w * e[1][c] + 32) >> 6);
    }
    return pos == 128;
}
