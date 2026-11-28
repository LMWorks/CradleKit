// SPDX-License-Identifier: GPL-3.0-or-later
// The capture's codec: the LZ4 block format (the public format description at github.com/lz4/lz4, doc/
// lz4_Block_format.md; this is an implementation of our own, greedy with one hash probe, so no third-party code), a
// table CRC-32 (IEEE 802.3, as zlib's crc32), and the 128-bit page hash the recorder compares and deduplicates by.
#include "cap_int.h"

namespace {

constexpr int MINMATCH = 4, LASTLITERALS = 5, MFLIMIT = 12, HASH_BITS = 16;
constexpr size_t MAX_OFFSET = 65535;

inline uint32_t rd32(const uint8_t *p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}
inline uint32_t hash4(uint32_t v) { return (v * 2654435761u) >> (32 - HASH_BITS); }

uint8_t *put_len(uint8_t *op, size_t n) {   // the 255-runs of a length past 15
    for (; n >= 255; n -= 255) *op++ = 255;
    *op++ = (uint8_t)n;
    return op;
}

}   // namespace

size_t cap_lz_bound(size_t n) { return n + n / 255 + 16; }

size_t cap_lz_compress(const uint8_t *src, size_t n, uint8_t *dst, size_t cap) {
    if (cap < cap_lz_bound(n)) return 0;
    static thread_local uint32_t table[1 << HASH_BITS];   // positions + 1, 0: empty
    memset(table, 0, sizeof table);
    const uint8_t *ip = src, *anchor = src, *end = src + n;
    uint8_t *op = dst;
    if (n >= (size_t)MFLIMIT + 1) {
        const uint8_t *limit = end - MFLIMIT;
        uint32_t misses = 0;   // the longer nothing matches, the faster it skips (data that does not compress)
        while (ip < limit) {
            uint32_t h = hash4(rd32(ip));
            uint32_t cand = table[h];
            table[h] = (uint32_t)(ip - src) + 1;
            const uint8_t *ref = cand ? src + cand - 1 : nullptr;
            if (!ref || (size_t)(ip - ref) > MAX_OFFSET || rd32(ref) != rd32(ip)) {
                ip += 1 + (misses++ >> 5);
                continue;
            }
            misses = 0;
            // Extend the match forwards (it must end LASTLITERALS before the end) and backwards over literals.
            const uint8_t *mlimit = end - LASTLITERALS;
            const uint8_t *m = ip + MINMATCH, *r = ref + MINMATCH;
            while (m < mlimit && *m == *r) m++, r++;
            while (ip > anchor && ref > src && ip[-1] == ref[-1]) ip--, ref--;
            size_t lit = (size_t)(ip - anchor), mlen = (size_t)(m - ip) - MINMATCH;
            uint8_t *token = op++;
            *token = (uint8_t)((lit >= 15 ? 15 : lit) << 4 | (mlen >= 15 ? 15 : mlen));
            if (lit >= 15) op = put_len(op, lit - 15);
            memcpy(op, anchor, lit);
            op += lit;
            uint16_t off = (uint16_t)(ip - ref);
            *op++ = (uint8_t)off, *op++ = (uint8_t)(off >> 8);
            if (mlen >= 15) op = put_len(op, mlen - 15);
            ip = anchor = m;
        }
    }
    size_t lit = (size_t)(end - anchor);   // the last sequence: literals only
    *op++ = (uint8_t)((lit >= 15 ? 15 : lit) << 4);
    if (lit >= 15) op = put_len(op, lit - 15);
    memcpy(op, anchor, lit);
    op += lit;
    return (size_t)(op - dst);
}

int64_t cap_lz_decompress(const uint8_t *src, size_t n, uint8_t *dst, size_t cap) {
    const uint8_t *ip = src, *iend = src + n;
    uint8_t *op = dst, *oend = dst + cap;
    while (ip < iend) {
        uint8_t token = *ip++;
        size_t lit = token >> 4;
        if (lit == 15) {
            uint8_t b;
            do {
                if (ip >= iend) return -1;
                b = *ip++;
                lit += b;
            } while (b == 255);
        }
        if (lit > (size_t)(iend - ip) || lit > (size_t)(oend - op)) return -1;
        memcpy(op, ip, lit);
        op += lit, ip += lit;
        if (ip == iend) break;   // the last sequence has no match
        if (iend - ip < 2) return -1;
        size_t off = (size_t)ip[0] | (size_t)ip[1] << 8;
        ip += 2;
        if (!off || off > (size_t)(op - dst)) return -1;
        size_t mlen = token & 15;
        if (mlen == 15) {
            uint8_t b;
            do {
                if (ip >= iend) return -1;
                b = *ip++;
                mlen += b;
            } while (b == 255);
        }
        mlen += MINMATCH;
        if (mlen > (size_t)(oend - op)) return -1;
        const uint8_t *ref = op - off;
        for (size_t i = 0; i < mlen; i++) op[i] = ref[i];   // overlapping copies repeat the pattern
        op += mlen;
    }
    return (int64_t)(op - dst);
}

uint32_t cap_crc32(uint32_t crc, const void *p, size_t n) {
    static uint32_t table[8][256];
    static int ready;
    if (!__atomic_load_n(&ready, __ATOMIC_ACQUIRE)) {
        for (uint32_t i = 0; i < 256; i++) {
            uint32_t c = i;
            for (int k = 0; k < 8; k++) c = c & 1 ? 0xedb88320u ^ (c >> 1) : c >> 1;
            table[0][i] = c;
        }
        for (uint32_t i = 0; i < 256; i++)
            for (int t = 1; t < 8; t++) table[t][i] = (table[t - 1][i] >> 8) ^ table[0][table[t - 1][i] & 0xff];
        __atomic_store_n(&ready, 1, __ATOMIC_RELEASE);
    }
    const uint8_t *b = (const uint8_t *)p;
    crc = ~crc;
    while (n >= 8) {   // slicing by 8
        uint32_t lo, hi;
        memcpy(&lo, b, 4), memcpy(&hi, b + 4, 4);
        lo ^= crc;
        crc = table[7][lo & 0xff] ^ table[6][lo >> 8 & 0xff] ^ table[5][lo >> 16 & 0xff] ^ table[4][lo >> 24] ^
              table[3][hi & 0xff] ^ table[2][hi >> 8 & 0xff] ^ table[1][hi >> 16 & 0xff] ^ table[0][hi >> 24];
        b += 8, n -= 8;
    }
    while (n--) crc = table[0][(crc ^ *b++) & 0xff] ^ (crc >> 8);
    return ~crc;
}

const CapHash cap_zero_hash = {0x5a45524f50414745ull, 1};   // "ZEROPAGE": what every page of zeros hashes to

CapHash cap_hash_page(const void *page) {
    // Four multiply-xorshift lanes over the page's 512 words, folded into two: a page differing from another in any
    // bit hashes differently but for a 2^-128 chance, which is what lets the recorder store a page once.
    const uint64_t *w = (const uint64_t *)page;
    uint64_t a = 0x9e3779b97f4a7c15ull, b = 0xc2b2ae3d27d4eb4full, c = 0x165667b19e3779f9ull, d = 0x27d4eb2f165667c5ull,
             any = 0;
    for (int i = 0; i < 512; i += 4) {
        uint64_t p0, p1, p2, p3;
        memcpy(&p0, w + i, 8), memcpy(&p1, w + i + 1, 8), memcpy(&p2, w + i + 2, 8), memcpy(&p3, w + i + 3, 8);
        any |= p0 | p1 | p2 | p3;
        a = (a ^ p0) * 0xff51afd7ed558ccdull, a ^= a >> 29;
        b = (b ^ p1) * 0xc4ceb9fe1a85ec53ull, b ^= b >> 31;
        c = (c ^ p2) * 0xff51afd7ed558ccdull, c ^= c >> 27;
        d = (d ^ p3) * 0xc4ceb9fe1a85ec53ull, d ^= d >> 33;
    }
    if (!any) return cap_zero_hash;
    uint64_t x = a ^ (c << 1 | c >> 63) ^ 0x632be59bd9b4e019ull, y = b ^ (d << 1 | d >> 63) ^ 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 33)) * 0xff51afd7ed558ccdull, x ^= x >> 29;
    y = (y ^ (y >> 32)) * 0xc4ceb9fe1a85ec53ull, y ^= y >> 31;
    x ^= y * 0x9e3779b97f4a7c15ull;   // each half depends on all four lanes
    CapHash h = {x, y};
    if ((!h.a && !h.b) || cap_hash_eq(h, cap_zero_hash)) h.b ^= 2;
    return h;
}
