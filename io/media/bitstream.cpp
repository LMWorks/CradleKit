// SPDX-License-Identifier: GPL-3.0-or-later
// Bitstream helpers: the MP4 configuration records (avcC, ISO/IEC 14496-15 5.3.3.1; hvcC, 8.3.3.1) to Annex B
// parameter sets, length-prefixed NAL units to Annex B, AAC AudioSpecificConfig (ISO/IEC 14496-3 1.6.2.1).
#include <stdlib.h>
#include <string.h>

#include "media/media_int.h"

namespace cio::media {

bool Bytes::reserve(size_t want) {
    if (want <= cap) return true;
    size_t c = cap ? cap : 256;
    while (c < want) {
        if (c > SIZE_MAX / 2) { c = want; break; }
        c *= 2;
    }
    uint8_t *q = (uint8_t *)realloc(p, c);
    if (!q) return false;
    p = q;
    cap = c;
    return true;
}
bool Bytes::append(const void *src, size_t len) {
    if (len > SIZE_MAX - n) return false;
    if (!reserve(n + len)) return false;
    if (len) memcpy(p + n, src, len);
    n += len;
    return true;
}
void Bytes::free_all() {
    free(p);
    p = nullptr;
    n = cap = 0;
}

static const uint8_t kStart[4] = {0, 0, 0, 1};

int is_annexb(const uint8_t *p, size_t n) {
    return (n >= 4 && !p[0] && !p[1] && !p[2] && p[3] == 1) || (n >= 3 && !p[0] && !p[1] && p[2] == 1);
}

int avcc_to_annexb(const uint8_t *p, size_t n, Bytes *out, int *nal_len) {
    if (n < 7 || p[0] != 1) return 0;
    *nal_len = (p[4] & 3) + 1;
    size_t at = 5;
    for (int kind = 0; kind < 2; kind++) {   // SPS, then PPS
        if (at >= n) return 0;
        int count = kind ? p[at] : p[at] & 31;
        at++;
        for (int i = 0; i < count; i++) {
            if (at + 2 > n) return 0;
            size_t len = (size_t)p[at] << 8 | p[at + 1];
            at += 2;
            if (at + len > n) return 0;
            if (!out->append(kStart, 4) || !out->append(p + at, len)) return 0;
            at += len;
        }
    }
    return 1;
}

int hvcc_to_annexb(const uint8_t *p, size_t n, Bytes *out, int *nal_len) {
    if (n < 23 || p[0] != 1) return 0;
    *nal_len = (p[21] & 3) + 1;
    int arrays = p[22];
    size_t at = 23;
    for (int a = 0; a < arrays; a++) {
        if (at + 3 > n) return 0;
        int count = p[at + 1] << 8 | p[at + 2];
        at += 3;
        for (int i = 0; i < count; i++) {
            if (at + 2 > n) return 0;
            size_t len = (size_t)p[at] << 8 | p[at + 1];
            at += 2;
            if (at + len > n) return 0;
            if (!out->append(kStart, 4) || !out->append(p + at, len)) return 0;
            at += len;
        }
    }
    return 1;
}

// Calls fn(nal, len) for each NAL unit of an Annex B blob
template <class F> static void annexb_each(const uint8_t *p, size_t n, F fn) {
    size_t i = 0, start = (size_t)-1;
    while (i + 3 <= n) {
        if (!p[i] && !p[i + 1] && p[i + 2] == 1) {
            if (start != (size_t)-1) {
                size_t end = i;
                while (end > start && !p[end - 1]) end--;   // trailing zero bytes of a 4-byte start code
                fn(p + start, end - start);
            }
            i += 3;
            start = i;
        } else {
            i++;
        }
    }
    if (start != (size_t)-1 && start < n) fn(p + start, n - start);
}

int annexb_split_h264(const uint8_t *p, size_t n, Bytes *sps, Bytes *pps) {
    int ok = 1;
    annexb_each(p, n, [&](const uint8_t *nal, size_t len) {
        if (!len) return;
        int type = nal[0] & 31;
        Bytes *to = type == 7 ? sps : type == 8 ? pps : nullptr;
        if (to && !(to->append(kStart, 4) && to->append(nal, len))) ok = 0;
    });
    return ok && sps->n && pps->n;
}

int lp_to_annexb(const uint8_t *p, size_t n, int nal_len, Bytes *out) {
    size_t at = 0;
    while (at < n) {
        if (at + (size_t)nal_len > n) return 0;
        size_t len = 0;
        for (int i = 0; i < nal_len; i++) len = len << 8 | p[at + i];
        at += (size_t)nal_len;
        if (len > n - at) return 0;
        if (!out->append(kStart, 4) || !out->append(p + at, len)) return 0;
        at += len;
    }
    return 1;
}

static const int kAacRates[13] = {96000, 88200, 64000, 48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000, 7350};

int aac_make_asc(int rate, int channels, uint8_t out[2]) {
    int fi = -1;
    for (int i = 0; i < 13; i++)
        if (kAacRates[i] == rate) fi = i;
    if (fi < 0 || channels < 1 || channels > 7) return 0;
    out[0] = (uint8_t)(2 << 3 | fi >> 1);   // object type 2, AAC LC
    out[1] = (uint8_t)((fi & 1) << 7 | channels << 3);
    return 1;
}

int aac_parse_asc(const uint8_t *p, size_t n, int *rate, int *channels, int *object_type) {
    if (n < 2) return 0;
    uint32_t bits = (uint32_t)p[0] << 24 | (uint32_t)p[1] << 16 | (n > 2 ? (uint32_t)p[2] << 8 : 0) | (n > 3 ? p[3] : 0);
    int at = 0;
    auto take = [&](int k) { uint32_t v = bits << at >> (32 - k); at += k; return (int)v; };
    int ot = take(5);
    if (ot == 31) ot = 32 + take(6);
    int fi = take(4);
    int r = fi == 15 ? -1 : fi < 13 ? kAacRates[fi] : 0;
    if (fi == 15) return 0;   // an explicit 24-bit rate: not met in movies
    int ch = take(4);
    *rate = r;
    *channels = ch == 7 ? 8 : ch;
    *object_type = ot;
    return r > 0;
}

}  // namespace cio::media
