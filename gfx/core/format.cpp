// SPDX-License-Identifier: GPL-3.0-or-later
// What the core needs to know of an NVN format, backend-neutral: its block size and bytes, and what kind of data it
// holds. NVN's numbers (nvn.h NVNformat); the back ends map them to their own (vk/vk_format.cpp).
#include "core_int.h"

namespace cg {

FormatInfo format_info(uint32_t f) {
    FormatInfo r = {0, 1, 1, FMT_COLOR_FLOAT};
    static const uint8_t astc[14][2] = {{4, 4}, {5, 4}, {5, 5}, {6, 5}, {6, 6}, {8, 5}, {8, 6},
                                        {8, 8}, {10, 5}, {10, 6}, {10, 8}, {10, 10}, {12, 10}, {12, 12}};
    if (f >= 0x79 && f <= 0x94) {
        int k = (int)(f - 0x79) % 14;
        return {16, astc[k][0], astc[k][1], FMT_COMPRESSED};
    }
    if (f >= 0x41 && f <= 0x50) {   // DXT, RGTC, BPTC: 4x4 blocks
        int b8 = f <= 0x42 || f == 0x45 || f == 0x46 || f == 0x49 || f == 0x4a;
        return {(uint8_t)(b8 ? 8 : 16), 4, 4, FMT_COMPRESSED};
    }
    switch (f) {
    case 0x31: return {1, 1, 1, FMT_STENCIL};
    case 0x32: return {2, 1, 1, FMT_DEPTH};
    case 0x33: return {4, 1, 1, FMT_DEPTH};
    case 0x34: return {4, 1, 1, FMT_DEPTH};
    case 0x35: return {4, 1, 1, FMT_DEPTH_STENCIL};
    case 0x36: return {8, 1, 1, FMT_DEPTH_STENCIL};
    default: break;
    }
    static const struct { uint8_t lo, hi, bpb; } t[] = {
        {0x01, 0x04, 1}, {0x05, 0x09, 2}, {0x0a, 0x0c, 4}, {0x0d, 0x10, 2}, {0x11, 0x15, 4}, {0x16, 0x18, 8},
        {0x19, 0x1c, 3}, {0x1d, 0x21, 6}, {0x22, 0x24, 12}, {0x25, 0x28, 4}, {0x29, 0x2d, 8}, {0x2e, 0x30, 16},
        {0x37, 0x38, 4}, {0x39, 0x3c, 2}, {0x3d, 0x40, 4}, {0x51, 0x52, 1}, {0x53, 0x54, 2}, {0x55, 0x56, 4},
        {0x57, 0x58, 2}, {0x59, 0x5a, 4}, {0x5b, 0x5c, 8}, {0x5d, 0x5e, 3}, {0x5f, 0x60, 6}, {0x61, 0x62, 12},
        {0x63, 0x64, 4}, {0x65, 0x66, 8}, {0x67, 0x68, 16}, {0x69, 0x6c, 4}, {0x6d, 0x70, 4}, {0x71, 0x75, 8},
        {0x76, 0x78, 16}, {0x95, 0x98, 2}, {0x99, 0x9c, 4},
    };
    for (const auto &e : t)
        if (f >= e.lo && f <= e.hi) {
            r.bpb = e.bpb;
            break;
        }
    // integer colour formats: the UI and I suffixes (not the UI2F / I2F conversions, which read as floats)
    static const uint32_t ints[] = {0x03, 0x04, 0x08, 0x09, 0x0b, 0x0c, 0x0f, 0x10, 0x14, 0x15, 0x17, 0x18, 0x1b, 0x1c,
                                    0x20, 0x21, 0x23, 0x24, 0x27, 0x28, 0x2c, 0x2d, 0x2f, 0x30, 0x3e, 0x6a, 0x6f, 0x70,
                                    0x74, 0x75, 0x77, 0x78};
    for (uint32_t i : ints)
        if (f == i) r.kind = FMT_COLOR_INT;
    return r;
}

BufferImageFootprint buffer_image_footprint(const CgRecCopyBufImage &c, FormatInfo f) {
    if (!f.bpb || c.r.w <= 0) return {};
    const uint64_t w = c.r.w, h = c.r.h > 0 ? c.r.h : 1, slices = c.r.d > 0 ? c.r.d : 1;
    const uint64_t rows = (h + f.bh - 1) / f.bh, tight = (w + f.bw - 1) / f.bw * f.bpb;
    const uint64_t row = c.row_stride > 0 ? (uint64_t)c.row_stride : tight;
    if (row < tight || row % f.bpb || row / f.bpb > UINT32_MAX / f.bw || row > UINT64_MAX / rows) return {};
    const uint64_t slice = c.img_stride > 0 && slices > 1 ? (uint64_t)c.img_stride : row * rows;
    const uint64_t last = row * (rows - 1) + tight;
    if (slice < last || slices - 1 > (UINT64_MAX - last) / slice) return {};
    const bool pitched = c.img_stride > 0 && slices > 1;
    const bool split = pitched && (slice % row || slice / row > UINT32_MAX / f.bh);
    return {slice * (slices - 1) + last, c.row_stride > 0 ? (uint32_t)(row / f.bpb * f.bw) : 0,
            pitched && !split ? (uint32_t)(slice / row * f.bh) : 0, split ? slice : 0};
}

int format_color_type(uint32_t f) {
    if (format_info(f).kind != FMT_COLOR_INT) return 0;
    // the I suffixes (R8I ... RGBA32I, RGB10A2I, RGBX8I, RGBX16I, RGBX32I); the others are the UI ones
    static const uint32_t sints[] = {0x04, 0x09, 0x0c, 0x10, 0x15, 0x18, 0x1c, 0x21, 0x24, 0x28, 0x2d, 0x30, 0x6a, 0x70, 0x75, 0x78};
    for (uint32_t i : sints)
        if (f == i) return 1;
    return 2;
}

}   // namespace cg
