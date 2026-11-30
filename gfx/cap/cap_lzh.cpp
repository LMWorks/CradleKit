// SPDX-License-Identifier: GPL-3.0-or-later
// The capture's strong codec (CAP_CODEC_LZH, README "Format"): LZ77 over a 1 MiB window with hash chains and one step
// of lazy matching, then canonical Huffman codes per block of symbols. Our own implementation, as the LZ4 one is; for
// the start of a capture (its memory snapshot and GPU state: texture data, which LZ4 leaves at 0.6 of its size and
// this codec at about 0.35), where it is worth its lower speed.
//
// Stream: blocks, each: 1 bit "last", 4-bit code lengths of the 291 literal/length symbols and of the 42 distance
// symbols, then the symbols, the block ending with symbol 256. Literal/length symbols: 0-255 a byte, 256 the block's
// end, 257 + k a match whose length - 4 has code k; distance symbols: the code of distance - 1. Code of a value v:
// v when v < 4, else 2n + m with n = floor(log2 v) and m the bit below the top one, followed by the n - 1 bits under
// it. Bits are written from the least significant end of each byte; Huffman codes are canonical, bit-reversed.
#include <stdlib.h>

#include <algorithm>
#include <vector>

#include "cap_int.h"

namespace {

constexpr int NLIT = 256 + 1 + 34, NDIST = 42, MAXBITS = 15, MINMATCH = 4;
constexpr uint32_t MAXMATCH = 4 + 65535, WINDOW = 1u << 20, HASH_BITS = 17, CHAIN = 24, BLOCK_SYMS = 1u << 16;

inline int vcode(uint32_t v, int *nextra, uint32_t *extra) {
    if (v < 4) return *nextra = 0, *extra = 0, (int)v;
    int n = 31 - __builtin_clz(v);
    *nextra = n - 1, *extra = v & ((1u << (n - 1)) - 1);
    return 2 * n + (int)((v >> (n - 1)) & 1);
}
inline uint32_t vbase(int code, int *nextra) {
    if (code < 4) return *nextra = 0, (uint32_t)code;
    int n = code >> 1;
    *nextra = n - 1;
    return (uint32_t)(2 | (code & 1)) << (n - 1);
}

struct BitW {
    std::vector<uint8_t> *out;
    uint64_t acc = 0;
    int n = 0;
    void put(uint32_t v, int bits) {
        acc |= (uint64_t)v << n, n += bits;
        while (n >= 8) out->push_back((uint8_t)acc), acc >>= 8, n -= 8;
    }
    void end() {
        if (n) out->push_back((uint8_t)acc);
        acc = 0, n = 0;
    }
};

// Code lengths (at most MAXBITS) for the frequencies: Huffman's, then the longest codes shortened and the Kraft sum
// mended (as zlib's gen_bitlen does in spirit).
void lengths(const uint32_t *freq, int n, uint8_t *len) {
    struct Node { uint64_t f; int l, r; };
    std::vector<Node> t;
    std::vector<std::pair<uint64_t, int>> heap;
    for (int i = 0; i < n; i++) {
        len[i] = 0;
        if (freq[i]) t.push_back({freq[i], -1, i}), heap.push_back({freq[i], (int)t.size() - 1});
    }
    if (heap.empty()) return;
    if (heap.size() == 1) {
        len[t[0].r] = 1;
        return;
    }
    auto cmp = [](const std::pair<uint64_t, int> &a, const std::pair<uint64_t, int> &b) { return a.first > b.first; };
    std::make_heap(heap.begin(), heap.end(), cmp);
    while (heap.size() > 1) {
        std::pop_heap(heap.begin(), heap.end(), cmp);
        auto a = heap.back();
        heap.pop_back();
        std::pop_heap(heap.begin(), heap.end(), cmp);
        auto b = heap.back();
        heap.pop_back();
        t.push_back({a.first + b.first, a.second, b.second});
        heap.push_back({a.first + b.first, (int)t.size() - 1});
        std::push_heap(heap.begin(), heap.end(), cmp);
    }
    // depths
    std::vector<std::pair<int, int>> st{{(int)t.size() - 1, 0}};
    std::vector<int> depth_of(n, 0);
    while (!st.empty()) {
        auto [i, d] = st.back();
        st.pop_back();
        if (t[i].l < 0) depth_of[t[i].r] = d ? d : 1;
        else st.push_back({t[i].l, d + 1}), st.push_back({t[i].r, d + 1});
    }
    // limit: clamp to MAXBITS, then lengthen the longest codes under the limit until the Kraft sum fits
    std::vector<int> syms;
    for (int i = 0; i < n; i++)
        if (freq[i]) syms.push_back(i);
    uint64_t kraft = 0;   // in units of 2^-MAXBITS
    for (int s : syms) {
        if (depth_of[s] > MAXBITS) depth_of[s] = MAXBITS;
        kraft += 1ull << (MAXBITS - depth_of[s]);
    }
    std::sort(syms.begin(), syms.end(), [&](int a, int b) { return freq[a] < freq[b]; });
    while (kraft > (1ull << MAXBITS))
        for (int s : syms)
            if (depth_of[s] < MAXBITS) {
                kraft -= 1ull << (MAXBITS - depth_of[s] - 1);
                depth_of[s]++;
                if (kraft <= (1ull << MAXBITS)) break;
            }
    for (int s : syms) len[s] = (uint8_t)depth_of[s];
}

// Canonical codes, bit-reversed for an LSB-first stream.
void codes(const uint8_t *len, int n, uint16_t *code) {
    uint16_t count[MAXBITS + 1] = {0}, next[MAXBITS + 2] = {0};
    for (int i = 0; i < n; i++) count[len[i]]++;
    count[0] = 0;
    uint32_t c = 0;
    for (int b = 1; b <= MAXBITS; b++) c = (c + count[b - 1]) << 1, next[b] = (uint16_t)c;
    for (int i = 0; i < n; i++) {
        if (!len[i]) continue;
        uint32_t v = next[len[i]]++, r = 0;
        for (int b = 0; b < len[i]; b++) r = (r << 1) | ((v >> b) & 1);
        code[i] = (uint16_t)r;
    }
}

struct Sym { uint32_t lit_or_len, dist; };   // dist 0: a literal (lit_or_len the byte) or the end

void put_block(BitW &bw, const std::vector<Sym> &s, int last) {
    uint32_t fl[NLIT] = {0}, fd[NDIST] = {0};
    int ne;
    uint32_t ex;
    for (const Sym &x : s) {
        if (!x.dist) fl[x.lit_or_len]++;
        else fl[257 + vcode(x.lit_or_len - MINMATCH, &ne, &ex)]++, fd[vcode(x.dist - 1, &ne, &ex)]++;
    }
    fl[256]++;
    uint8_t ll[NLIT], dl[NDIST];
    uint16_t lc[NLIT] = {0}, dc[NDIST] = {0};
    lengths(fl, NLIT, ll), lengths(fd, NDIST, dl);
    codes(ll, NLIT, lc), codes(dl, NDIST, dc);
    bw.put((uint32_t)last, 1);
    for (int i = 0; i < NLIT; i++) bw.put(ll[i], 4);
    for (int i = 0; i < NDIST; i++) bw.put(dl[i], 4);
    for (const Sym &x : s) {
        if (!x.dist) {
            bw.put(lc[x.lit_or_len], ll[x.lit_or_len]);
            continue;
        }
        int c = vcode(x.lit_or_len - MINMATCH, &ne, &ex);
        bw.put(lc[257 + c], ll[257 + c]);
        if (ne) bw.put(ex, ne);
        c = vcode(x.dist - 1, &ne, &ex);
        bw.put(dc[c], dl[c]);
        if (ne) bw.put(ex, ne);
    }
    bw.put(lc[256], ll[256]);
}

inline uint32_t hash4(const uint8_t *p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return (v * 2654435761u) >> (32 - HASH_BITS);
}

}   // namespace

size_t cap_lzh_compress(const uint8_t *src, size_t n, std::vector<uint8_t> *out) {
    out->clear();
    BitW bw;
    bw.out = out;
    std::vector<int64_t> head((size_t)1 << HASH_BITS, -1);
    std::vector<int64_t> prev(n < WINDOW ? (n ? n : 1) : WINDOW, -1);
    auto insert = [&](size_t i) {
        if (i + MINMATCH > n) return;
        uint32_t h = hash4(src + i);
        prev[i % prev.size()] = head[h];
        head[h] = (int64_t)i;
    };
    auto best = [&](size_t i, uint32_t *dist) -> uint32_t {
        if (i + MINMATCH > n) return 0;
        int64_t c = head[hash4(src + i)];
        uint32_t bl = 0, lim = (uint32_t)std::min<size_t>(MAXMATCH, n - i);
        for (uint32_t k = 0; k < CHAIN && c >= 0 && i - (size_t)c <= WINDOW && (size_t)c < i; k++) {
            const uint8_t *a = src + c, *b = src + i;
            if (a[bl] == b[bl]) {
                uint32_t l = 0;
                while (l + 8 <= lim) {
                    uint64_t x, y;
                    memcpy(&x, a + l, 8), memcpy(&y, b + l, 8);
                    if (x != y) {
                        l += (uint32_t)__builtin_ctzll(x ^ y) >> 3;
                        goto done;
                    }
                    l += 8;
                }
                while (l < lim && a[l] == b[l]) l++;
            done:
                if (l > bl) {
                    bl = l, *dist = (uint32_t)(i - (size_t)c);
                    if (l == lim) break;
                }
            }
            c = prev[(size_t)c % prev.size()];
        }
        return bl >= MINMATCH ? bl : 0;
    };
    std::vector<Sym> syms;
    syms.reserve(BLOCK_SYMS);
    size_t i = 0;
    while (i < n) {
        uint32_t d = 0, l = best(i, &d);
        if (l && l < 64 && i + 1 < n) {   // lazy: a longer match one byte on wins over this one
            uint32_t d2 = 0, l2 = best(i + 1, &d2);
            if (l2 > l + 1) {
                syms.push_back({src[i], 0});
                insert(i);
                i++;
                l = l2, d = d2;
            }
        }
        if (l) {
            syms.push_back({l, d});
            for (uint32_t k = 0; k < l; k++) insert(i + k);
            i += l;
        } else {
            syms.push_back({src[i], 0});
            insert(i);
            i++;
        }
        if (syms.size() >= BLOCK_SYMS) put_block(bw, syms, 0), syms.clear();
    }
    put_block(bw, syms, 1);
    bw.end();
    return out->size();
}

namespace {
struct BitR {
    const uint8_t *p, *end;
    uint64_t acc = 0;
    int n = 0;
    int avail = 0;
    int bad = 0;
    void fill() {
        while (n <= 56 && p < end) {
            acc |= (uint64_t)(*p++) << n;
            n += 8, avail += 8;
        }
    }
    uint32_t get(int bits) {
        if (!bits) return 0;
        if (n < bits) fill();
        if (avail < bits) {
            bad = 1;
            return 0;
        }
        uint32_t v = (uint32_t)(acc & ((1ull << bits) - 1));
        acc >>= bits, n -= bits, avail -= bits;
        return v;
    }
};
struct Table {
    std::vector<uint16_t> sym;
    std::vector<uint8_t> len;
    int build(const uint8_t *l, int n) {   // a full MAXBITS lookup table; 0 when the lengths are no prefix code
        sym.assign(1u << MAXBITS, 0xffff), len.assign(1u << MAXBITS, 0);
        uint16_t code[NLIT] = {0};
        uint64_t kraft = 0;
        for (int i = 0; i < n; i++)
            if (l[i]) kraft += 1ull << (MAXBITS - l[i]);
        if (kraft > (1ull << MAXBITS)) return 0;
        codes(l, n, code);
        for (int i = 0; i < n; i++)
            if (l[i])
                for (uint32_t r = code[i]; r < (1u << MAXBITS); r += 1u << l[i]) sym[r] = (uint16_t)i, len[r] = l[i];
        return 1;
    }
    int decode(BitR &br) {
        if (br.n < MAXBITS) br.fill();
        uint32_t k = (uint32_t)(br.acc & ((1u << MAXBITS) - 1));
        if (!len[k] || br.avail < len[k]) {
            br.bad = 1;
            return -1;
        }
        br.acc >>= len[k], br.n -= len[k], br.avail -= len[k];
        return sym[k];
    }
};
}   // namespace

int64_t cap_lzh_decompress(const uint8_t *src, size_t n, uint8_t *dst, size_t cap) {
    BitR br{src, src + n};
    size_t o = 0;
    Table tl, td;
    for (;;) {
        int last = (int)br.get(1);
        uint8_t ll[NLIT], dl[NDIST];
        for (int i = 0; i < NLIT; i++) ll[i] = (uint8_t)br.get(4);
        for (int i = 0; i < NDIST; i++) dl[i] = (uint8_t)br.get(4);
        if (!tl.build(ll, NLIT) || !td.build(dl, NDIST)) return -1;
        for (;;) {
            int s = tl.decode(br);
            if (s < 0 || br.bad) return -1;
            if (s < 256) {
                if (o >= cap) return -1;
                dst[o++] = (uint8_t)s;
                continue;
            }
            if (s == 256) break;
            int ne;
            uint32_t l = vbase(s - 257, &ne);
            l += br.get(ne) + MINMATCH;
            int dsym = td.decode(br);
            if (dsym < 0) return -1;
            uint32_t d = vbase(dsym, &ne);
            d += br.get(ne) + 1;
            if (d > o || l > cap - o) return -1;
            for (uint32_t k = 0; k < l; k++, o++) dst[o] = dst[o - d];
        }
        if (last) break;
    }
    return br.bad ? -1 : (int64_t)o;
}
