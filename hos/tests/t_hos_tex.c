// SPDX-License-Identifier: GPL-3.0-or-later
// hos/nvn/nvn_tex.c's sparse texture layout (SPARSE 0x20: 64 KiB tiles, the tile's block height, levels padded to
// whole tiles, the mip tail, 64 KiB storage) against nxnative's numbers (dm/gfx/nvn/nvn_tex.c @ fe138ad, the same
// descriptions run through its nvn_tex_layout, nvn_tex_level_offset and nvn_tex_sparse_tiles), and a texture without
// the flag unchanged. nvn_tex.c is built in (with the settings read as unset), so the test links without the rest of
// the library.
#include <stdio.h>
#include <string.h>

#include "t.h"
#include "nvn_tex.c"

const char *cfg_get(const char *name) { (void)name; return NULL; }

typedef struct {
    int target, format, flags;
    uint32_t w, h, z, levels;
    uint64_t size, layer_size;
    uint32_t align, tile_h, tile_d;
    int tiled_levels;
    uint32_t tw, th, td;
    uint64_t off[12];
} Case;

static const Case cases[] = {
    // 2D RGBA8: 128x128-texel tiles, levels 0-3 whole tiles, the tail from 64x64
    {1, 0x25, 0x20, 1024, 1024, 1, 11, 0x560000, 0x560000, 65536, 4, 0, 4, 128, 128, 1,
     {0, 0x400000, 0x500000, 0x540000, 0x550000, 0x554000, 0x555000, 0x555400, 0x555600, 0x555800, 0x555a00}},
    // 1350x270 BGRA8-sized: 85 GOBs padded to 88, three 16-GOB block rows (Yoshi's Crafted World)
    {1, 0x25, 0x20, 1350, 270, 1, 1, 0x210000, 0x210000, 65536, 4, 0, 1, 128, 128, 1, {0}},
    // DXT5 384x384: 8-GOB blocks (not the automatic 16)
    {1, 0x43, 0x20, 384, 384, 1, 1, 0x40000, 0x40000, 65536, 3, 0, 1, 256, 256, 1, {0}},
    // BC1 4096x2048 (OCTOPATH TRAVELER's world map): 8-GOB blocks
    {1, 0x42, 0x20, 4096, 2048, 1, 13, 0x560000, 0x560000, 65536, 3, 0, 4, 512, 256, 1,
     {0, 0x400000, 0x500000, 0x540000, 0x550000, 0x554000, 0x555000, 0x555400, 0x555600, 0x555800, 0x555a00, 0x555c00}},
    // ASTC 12x12
    {1, 0x86, 0x20, 1024, 1024, 1, 11, 0x50000, 0x50000, 65536, 3, 0, 1, 768, 768, 1,
     {0, 0x40000, 0x4b000, 0x4e000, 0x4ec00, 0x4f000, 0x4f200, 0x4f400, 0x4f600, 0x4f800, 0x4fa00}},
    // R8: 32-GOB blocks
    {1, 0x01, 0x20, 512, 512, 1, 10, 0x60000, 0x60000, 65536, 5, 0, 2, 256, 256, 1,
     {0, 0x40000, 0x50000, 0x54000, 0x55000, 0x55800, 0x55c00, 0x55e00, 0x56000, 0x56200}},
    // 2 bytes a texel, not a whole number of tiles wide
    {1, 0x0d, 0x20, 300, 200, 1, 9, 0x50000, 0x50000, 65536, 4, 0, 1, 256, 128, 1,
     {0, 0x40000, 0x4a000, 0x4d000, 0x4e000, 0x4e400, 0x4e600, 0x4e800, 0x4ea00}},
    // smaller than a tile: all mip tail, the automatic block height, still whole tiles of storage
    {1, 0x25, 0x20, 100, 100, 1, 7, 0x20000, 0x20000, 65536, 4, 0, 0, 128, 128, 1,
     {0, 0xe000, 0x12000, 0x13000, 0x13400, 0x13600, 0x13800}},
    // 2D array: each layer whole tiles
    {4, 0x25, 0x20, 512, 512, 6, 10, 0x840000, 0x160000, 65536, 4, 0, 3, 128, 128, 1,
     {0, 0x100000, 0x140000, 0x150000, 0x154000, 0x155000, 0x155400, 0x155600, 0x155800, 0x155a00}},
    // 3D BC1 and BC6H (Metroid Prime Remastered's lighting volumes): 2-GOB-high, 16-GOB-deep blocks
    {2, 0x42, 0x20, 512, 256, 368, 1, 0x1700000, 0x1700000, 65536, 1, 4, 1, 128, 64, 16, {0}},
    {2, 0x4f, 0x20, 512, 256, 368, 1, 0x2e00000, 0x2e00000, 65536, 1, 4, 1, 64, 64, 16, {0}},
    // 3D RGBA8: 32x32x16-texel tiles
    {2, 0x25, 0x20, 256, 256, 64, 9, 0x1250000, 0x1250000, 65536, 2, 4, 3, 32, 32, 16,
     {0, 0x1000000, 0x1200000, 0x1240000, 0x1248000, 0x1249000, 0x1249400, 0x1249600, 0x1249800}},
    // not sparse: the usual layout, no tiles
    {1, 0x25, 0x00, 1024, 1024, 1, 11, 0x555c00, 0x555c00, 512, 4, 0, 0, 0, 0, 0,
     {0, 0x400000, 0x500000, 0x540000, 0x550000, 0x554000, 0x555000, 0x555400, 0x555600, 0x555800, 0x555a00}},
};

int main(void) {
    for (size_t i = 0; i < sizeof cases / sizeof *cases; i++) {
        const Case *k = &cases[i];
        nvn_texdesc d;
        memset(&d, 0, sizeof d);
        d.target = k->target, d.format = k->format, d.flags = k->flags;
        d.width = k->w, d.height = k->h, d.depth = k->z, d.levels = k->levels;
        nvn_texlayout L;
        nvn_tex_layout(&d, &L);
        int ok = L.size == k->size && L.layer_size == k->layer_size && L.align == k->align && L.tileH == k->tile_h &&
                 L.tileD == k->tile_d;
        for (uint32_t l = 0; l < k->levels && l < 12; l++) ok &= nvn_tex_level_offset(&d, l) == k->off[l];
        uint32_t tw, th, td;
        int n = nvn_tex_sparse_tiles(&d, &tw, &th, &td);
        ok &= n == k->tiled_levels && tw == k->tw && th == k->th && td == k->td;
        if (!ok)
            printf("t_hos_tex: case %zu (%ux%ux%u format %#x): size %#llx layer %#llx align %u tile %u/%u, %d levels of "
                   "%ux%ux%u\n", i, k->w, k->h, k->z, k->format, (unsigned long long)L.size,
                   (unsigned long long)L.layer_size, L.align, L.tileH, L.tileD, n, tw, th, td);
        T_CHECK(ok);
    }
    // the padded width: 1350 BGRA8 texels are 85 GOBs, laid out in 88 (11 tiles of 8 GOB columns)
    nvn_texdesc d;
    memset(&d, 0, sizeof d);
    d.target = 1, d.format = 0x25, d.flags = 0x20, d.width = 1350, d.height = 270, d.depth = 1, d.levels = 1;
    T_EQ_U64(nvn_tex_level_gobs(&d, 0), 88);
    d.flags = 0;
    T_EQ_U64(nvn_tex_level_gobs(&d, 0), 85);
    return T_DONE();
}
