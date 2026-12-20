// SPDX-License-Identifier: GPL-3.0-or-later
// x_oodle_batch: offline batch decompressor for raw Oodle streams (Kraken, Mermaid, Selkie, Leviathan) via ooz
// (third_party/ooz). Compiled only as a standalone tool under gfx/tests and never linked into libcradlekit.a or
// libcradlegfx.a.
//
//   x_oodle_batch IN OUT
//
// IN: sequence of little-endian records: u32 raw_size, u32 comp_size, comp_size bytes of one Oodle stream.
// OUT: one record per input record in order: i32 status (raw_size on success, -1 on failure), then raw_size bytes
// when status >= 0. Prints "x_oodle_batch: N streams, B bytes, F failed". Exit 0 on I/O success (malformed streams
// are reported per record as -1), 1 on I/O or truncation error, 2 on usage error.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wall"
#pragma clang diagnostic ignored "-Wextra"
#pragma clang diagnostic ignored "-Wsign-compare"
#pragma clang diagnostic ignored "-Wunused-function"
#pragma clang diagnostic ignored "-Wunused-variable"
#pragma clang diagnostic ignored "-Wunused-but-set-variable"
#elif defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wall"
#pragma GCC diagnostic ignored "-Wextra"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wunused-variable"
#pragma GCC diagnostic ignored "-Wunused-but-set-variable"
#endif

#include "../../third_party/ooz/ooz_compat.h"
#include "../../third_party/ooz/ooz.h"
#include "../../third_party/ooz/ooz_stubs.cpp"
#include "../../third_party/ooz/ooz_c.cpp"
#include "../../third_party/ooz/kraken.cpp"

#if defined(__clang__)
#pragma clang diagnostic pop
#elif defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

namespace {

constexpr uint32_t MAX_RAW = 64u << 20;

int rd32(FILE *f, uint32_t *v) {
    uint8_t b[4];
    if (fread(b, 1, 4, f) != 4) return 0;
    *v = (uint32_t)b[0] | (uint32_t)b[1] << 8 | (uint32_t)b[2] << 16 | (uint32_t)b[3] << 24;
    return 1;
}

int wr32(FILE *f, int32_t v) {
    uint8_t b[4] = {(uint8_t)v, (uint8_t)(v >> 8), (uint8_t)(v >> 16), (uint8_t)(v >> 24)};
    return fwrite(b, 1, 4, f) == 4;
}

}   // namespace

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: x_oodle_batch IN OUT\n");
        return 2;
    }
    FILE *in = fopen(argv[1], "rb");
    FILE *out = fopen(argv[2], "wb");
    if (!in || !out) {
        fprintf(stderr, "x_oodle_batch: cannot open %s\n", in ? argv[2] : argv[1]);
        if (in) fclose(in);
        if (out) fclose(out);
        return 1;
    }
    uint8_t *src = nullptr, *dst = nullptr;
    size_t src_cap = 0, dst_cap = 0;
    uint64_t n = 0, bytes = 0, failed = 0;
    uint32_t raw = 0, comp = 0;
    int rc = 0;
    while (rd32(in, &raw)) {
        if (!rd32(in, &comp) || raw > MAX_RAW || comp > MAX_RAW) {
            fprintf(stderr, "x_oodle_batch: bad record %llu (raw %u, compressed %u)\n",
                    (unsigned long long)n, raw, comp);
            rc = 1;
            break;
        }
        if ((size_t)comp + OOZ_SAFE_SPACE > src_cap) {
            src_cap = (size_t)comp + OOZ_SAFE_SPACE;
            uint8_t *next = static_cast<uint8_t *>(realloc(src, src_cap));
            if (!next) {
                fprintf(stderr, "x_oodle_batch: out of memory\n");
                rc = 1;
                break;
            }
            src = next;
        }
        if ((size_t)raw + OOZ_SAFE_SPACE > dst_cap) {
            dst_cap = (size_t)raw + OOZ_SAFE_SPACE;
            uint8_t *next = static_cast<uint8_t *>(realloc(dst, dst_cap));
            if (!next) {
                fprintf(stderr, "x_oodle_batch: out of memory\n");
                rc = 1;
                break;
            }
            dst = next;
        }
        if (comp && fread(src, 1, comp, in) != comp) {
            fprintf(stderr, "x_oodle_batch: record %llu is truncated\n", (unsigned long long)n);
            rc = 1;
            break;
        }
        memset(src + comp, 0, OOZ_SAFE_SPACE);
        const int got = raw ? ooz_decompress(src, comp, dst, raw) : 0;
        const bool ok = got == (int)raw;
        if (!wr32(out, ok ? (int32_t)raw : -1) || (ok && raw && fwrite(dst, 1, raw, out) != raw)) {
            fprintf(stderr, "x_oodle_batch: cannot write %s\n", argv[2]);
            rc = 1;
            break;
        }
        n++;
        bytes += ok ? raw : 0;
        failed += !ok;
    }
    free(src);
    free(dst);
    if (fclose(out)) rc = 1;
    fclose(in);
    printf("x_oodle_batch: %llu streams, %llu bytes, %llu failed\n",
           (unsigned long long)n, (unsigned long long)bytes, (unsigned long long)failed);
    return rc;
}
