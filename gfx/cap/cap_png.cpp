// SPDX-License-Identifier: GPL-3.0-or-later
// Images of the replay: an RGB PNG writer (deflate with the fixed Huffman codes and a greedy one-probe LZ77, our own
// code: rendered frames shrink to a fraction, and any PNG reader, Python's zlib included, reads them), and the
// per-pixel comparison the replay and the compare tool share.
#include <stdlib.h>

#include <vector>

#include "cap_int.h"

namespace {

struct Bits {
    std::vector<uint8_t> out;
    uint32_t acc = 0, n = 0;
    void put(uint32_t v, uint32_t bits) {   // LSB first
        acc |= v << n;
        n += bits;
        while (n >= 8) out.push_back((uint8_t)acc), acc >>= 8, n -= 8;
    }
    void huff(uint32_t code, uint32_t bits) {   // Huffman codes go most significant bit first
        uint32_t r = 0;
        for (uint32_t i = 0; i < bits; i++) r |= ((code >> i) & 1) << (bits - 1 - i);
        put(r, bits);
    }
    void flush() {
        if (n) out.push_back((uint8_t)acc), acc = 0, n = 0;
    }
};

const uint16_t LBASE[29] = {3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
                            131, 163, 195, 227, 258};
const uint8_t LEXTRA[29] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
const uint16_t DBASE[30] = {1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
                            2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577};
const uint8_t DEXTRA[30] = {0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13};

void lit(Bits &b, uint32_t v) {
    if (v < 144) b.huff(0x30 + v, 8);
    else if (v < 256) b.huff(0x190 + v - 144, 9);
    else if (v < 280) b.huff(v - 256, 7);
    else b.huff(0xc0 + v - 280, 8);
}

void match(Bits &b, uint32_t len, uint32_t dist) {
    int i = 28;
    while (LBASE[i] > len) i--;
    lit(b, 257 + (uint32_t)i);
    if (LEXTRA[i]) b.put(len - LBASE[i], LEXTRA[i]);
    int d = 29;
    while (DBASE[d] > dist) d--;
    b.huff((uint32_t)d, 5);
    if (DEXTRA[d]) b.put(dist - DBASE[d], DEXTRA[d]);
}

// A zlib stream of one fixed-Huffman deflate block.
std::vector<uint8_t> zlib(const uint8_t *src, size_t n) {
    Bits b;
    b.out.reserve(n / 2 + 64);
    b.out.push_back(0x78), b.out.push_back(0x01);
    b.put(1, 1), b.put(1, 2);   // final block, fixed codes
    std::vector<int32_t> head(1 << 15, -1);
    size_t i = 0;
    while (i < n) {
        uint32_t best = 0, dist = 0;
        if (i + 3 <= n) {
            uint32_t h = ((uint32_t)src[i] << 16 | (uint32_t)src[i + 1] << 8 | src[i + 2]) * 2654435761u >> 17;
            int32_t c = head[h];
            head[h] = (int32_t)i;
            if (c >= 0 && i - (size_t)c <= 32768 && i - (size_t)c > 0) {
                size_t max = n - i < 258 ? n - i : 258, k = 0;
                while (k < max && src[(size_t)c + k] == src[i + k]) k++;
                if (k >= 3) best = (uint32_t)k, dist = (uint32_t)(i - (size_t)c);
            }
        }
        if (best) {
            match(b, best, dist);
            i += best;
        } else {
            lit(b, src[i++]);
        }
    }
    lit(b, 256);
    b.flush();
    uint32_t s1 = 1, s2 = 0;   // Adler-32
    for (size_t k = 0; k < n; k++) s1 = (s1 + src[k]) % 65521, s2 = (s2 + s1) % 65521;
    uint32_t ad = s2 << 16 | s1;
    for (int k = 3; k >= 0; k--) b.out.push_back((uint8_t)(ad >> (8 * k)));
    return b.out;
}

void be32(std::vector<uint8_t> &v, uint32_t x) {
    for (int k = 3; k >= 0; k--) v.push_back((uint8_t)(x >> (8 * k)));
}

void chunk(std::vector<uint8_t> &png, const char *type, const uint8_t *data, size_t n) {
    be32(png, (uint32_t)n);
    size_t at = png.size();
    png.insert(png.end(), type, type + 4);
    if (n) png.insert(png.end(), data, data + n);
    be32(png, cap_crc32(0, &png[at], n + 4));
}

}   // namespace

int cap_png_encode(const CgCapImage *img, uint8_t **out, size_t *n) {
    if (!img || !img->pixels || !img->width || !img->height || !cap_image_fits(img)) return 0;
    int bgra = img->format == CG_CAP_IMG_BGRA8;
    size_t row = (size_t)img->width * 3 + 1;
    std::vector<uint8_t> raw(row * img->height);
    for (uint32_t y = 0; y < img->height; y++) {
        const uint8_t *s = img->pixels + (size_t)y * img->stride;
        uint8_t *d = &raw[y * row];
        d[0] = 1;   // filter Sub: each byte minus the one a pixel to the left
        for (uint32_t x = 0; x < img->width; x++) {
            uint8_t px[3] = {s[x * 4 + (bgra ? 2 : 0)], s[x * 4 + 1], s[x * 4 + (bgra ? 0 : 2)]};
            for (int c = 0; c < 3; c++) {
                uint8_t left = x ? (uint8_t)s[(x - 1) * 4 + (c == 1 ? 1 : (c == 0) == !bgra ? 0 : 2)] : 0;
                d[1 + x * 3 + c] = (uint8_t)(px[c] - left);
            }
        }
    }
    std::vector<uint8_t> z = zlib(raw.data(), raw.size());
    std::vector<uint8_t> png = {0x89, 'P', 'N', 'G', 0x0d, 0x0a, 0x1a, 0x0a};
    uint8_t ihdr[13];
    for (int k = 0; k < 4; k++) ihdr[k] = (uint8_t)(img->width >> (24 - 8 * k)), ihdr[4 + k] = (uint8_t)(img->height >> (24 - 8 * k));
    ihdr[8] = 8, ihdr[9] = 2, ihdr[10] = ihdr[11] = ihdr[12] = 0;   // 8-bit RGB
    chunk(png, "IHDR", ihdr, sizeof ihdr);
    chunk(png, "IDAT", z.data(), z.size());
    chunk(png, "IEND", nullptr, 0);
    *out = (uint8_t *)malloc(png.size());
    if (!*out) return 0;
    memcpy(*out, png.data(), png.size());
    *n = png.size();
    return 1;
}

int cg_cap_png_write(const char *path, const CgCapImage *img) {
    uint8_t *p = nullptr;
    size_t n = 0;
    if (!cap_png_encode(img, &p, &n)) return 0;
    int ok = plat_file_write(path, p, n);
    free(p);
    return ok;
}

int cg_cap_image_diff(const CgCapImage *a, const CgCapImage *b, int threshold, CgCapDiff *d) {
    memset(d, 0, sizeof *d);
    if (!a || !b || !a->pixels || !b->pixels || a->width != b->width || a->height != b->height ||
        !cap_image_fits(a) || !cap_image_fits(b))
        return 0;
    int sa = a->format == CG_CAP_IMG_BGRA8, sb = b->format == CG_CAP_IMG_BGRA8;
    uint64_t sum = 0;
    for (uint32_t y = 0; y < a->height; y++) {
        const uint8_t *p = a->pixels + (size_t)y * a->stride, *q = b->pixels + (size_t)y * b->stride;
        for (uint32_t x = 0; x < a->width; x++) {
            uint32_t worst = 0;
            for (int c = 0; c < 3; c++) {
                int ca = p[x * 4 + (c == 1 ? 1 : (c == 0) == !sa ? 0 : 2)];
                int cb = q[x * 4 + (c == 1 ? 1 : (c == 0) == !sb ? 0 : 2)];
                uint32_t dv = (uint32_t)(ca > cb ? ca - cb : cb - ca);
                sum += dv;
                if (dv > worst) worst = dv;
            }
            if (worst > d->max) d->max = worst;
            if ((int)worst > threshold) d->over++;
        }
    }
    d->pixels = (uint64_t)a->width * a->height;
    d->mean = d->pixels ? (double)sum / (3.0 * (double)d->pixels) : 0;
    return 1;
}
