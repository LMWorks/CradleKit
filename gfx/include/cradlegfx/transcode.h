// SPDX-License-Identifier: GPL-3.0-or-later
// GPU texture transcoding (gfx/post/transcode.cpp): ASTC LDR blocks decoded to RGBA8, and RGBA8 encoded to BC1, BC3 or
// BC7, by compute shaders between buffers. The renderer core calls it when it uploads a texture on a device without
// ASTC (DKB vk_astc.c, Orbitals vk_astc.c, Grapnel vk_texture.cpp upload_astc_gpu), not at present time; it shares
// the post-process context (post.h) for the device, the dispatch table and the memory callbacks.
//
// Buffers in, buffers out: the caller copies the blocks into a buffer and the result from a buffer into its image
// (vkCmdCopyBufferToImage with bufferRowLength = width for RGBA8, as DKB does), so the transcoder never touches an image
// layout. Each call records one dispatch per call (two for astc_to_bc, with the barrier between them); the caller
// orders its copies around it: before, a barrier from its writes of `src` to COMPUTE_SHADER reads; after, one from
// COMPUTE_SHADER writes of `dst` to its reads. Offsets are multiples of the element size (16 bytes for ASTC, BC3 and
// BC7 blocks, 8 for BC1, 4 for RGBA8 texels); the library rounds the descriptor's offset down to the device's
// alignment and passes the rest as an index.
//
// Layout of the data, slice after slice (an array layer or a 3D slice each, `slices` of them):
//   ASTC: blocks row by row, ceil(w / bw) x ceil(h / bh) per slice, 16 bytes each.
//   RGBA8: w x h texels per slice, R in the lowest byte.
//   BC: ceil(w / 4) x ceil(h / 4) blocks per slice; texels past the right or bottom edge repeat the edge.
// The decode matches ARM astcenc's 8-bit decode bit for bit (DKB's port of LAS Recomp's decoder): error blocks are
// magenta, HDR endpoint modes give magenta endpoints. sRGB decodes the sRGB variant's 16-bit endpoint expansion; the
// bytes stay sRGB-encoded, as an R8G8B8A8_SRGB or BCn_SRGB image expects them.
#ifndef CRADLEGFX_TRANSCODE_H
#define CRADLEGFX_TRANSCODE_H

#include "cradlegfx/post.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum CgBcFormat {
    CG_BC1 = 1,   // RGB, 4 bits a texel, alpha dropped (DKB's choice for an opaque texture)
    CG_BC3 = 3,   // RGBA, 8 bits a texel (DKB, Grapnel)
    CG_BC7 = 7,   // RGBA, 8 bits a texel, mode 6 only (Orbitals)
} CgBcFormat;

typedef struct CgBufferRange {
    VkBuffer buffer;
    VkDeviceSize offset;
    VkDeviceSize size;   // at least the data's size (cg_*_size)
} CgBufferRange;

typedef struct CgTexSize {
    uint32_t width, height, slices;
} CgTexSize;

// The bytes each layout takes.
VkDeviceSize cg_astc_size(CgTexSize s, uint32_t block_w, uint32_t block_h);
VkDeviceSize cg_rgba8_size(CgTexSize s);
VkDeviceSize cg_bc_size(CgTexSize s, CgBcFormat f);
// Whether ASTC has a block footprint (4x4 .. 12x12 of the 2D ones).
int cg_astc_footprint_ok(uint32_t block_w, uint32_t block_h);

typedef struct CgTranscoder CgTranscoder;

// Pipelines for the decoder and the three encoders, and the decoder's 1.2 KB table in host-visible memory.
CgResult cg_transcoder_create(CgPostContext *ctx, CgTranscoder **out);
void cg_transcoder_destroy(CgTranscoder *t);   // after the caller waited for the GPU

typedef struct CgAstcDecode {
    CgBufferRange src;    // the blocks
    CgBufferRange dst;    // the RGBA8 texels
    CgTexSize size;
    uint32_t block_w, block_h;
    int srgb;
} CgAstcDecode;
CgResult cg_transcode_astc(CgTranscoder *t, VkCommandBuffer cmd, const CgAstcDecode *d);

typedef struct CgBcEncode {
    CgBufferRange src;    // the RGBA8 texels
    CgBufferRange dst;    // the blocks
    CgTexSize size;
    CgBcFormat format;
} CgBcEncode;
CgResult cg_transcode_bc(CgTranscoder *t, VkCommandBuffer cmd, const CgBcEncode *e);

// Both: the blocks decoded into scratch (cg_rgba8_size bytes, the caller's), a barrier, then encoded into dst.
CgResult cg_transcode_astc_to_bc(CgTranscoder *t, VkCommandBuffer cmd, const CgAstcDecode *d, CgBcFormat format,
                                 CgBufferRange bc_dst);

typedef struct CgTranscodeStats {
    uint64_t astc_dispatches, bc_dispatches;
    uint64_t astc_texels, bc_texels;
} CgTranscodeStats;
CgTranscodeStats cg_transcoder_stats(const CgTranscoder *t);

#ifdef __cplusplus
}
#endif

#endif
