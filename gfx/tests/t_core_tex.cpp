// SPDX-License-Identifier: GPL-3.0-or-later
// The core's block-linear layout (gfx/core/blocklinear.cpp): GOB byte order by hand (Tegra X1 and Switch 2), level
// offsets against the driver's sizes for a few shapes, and swizzle / deswizzle / texel access round trips.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "t.h"
#include "core/core_int.h"

using namespace cg;

static CgImage img2d(uint32_t w, uint32_t h, uint32_t fmt, uint8_t th, uint32_t levels = 1) {
    CgImage i;
    memset(&i, 0, sizeof i);
    i.format = fmt, i.target = 1, i.width = w, i.height = h, i.depth = 1, i.levels = levels, i.layers = 1, i.tile_h = th;
    LevelLayout L;
    uint64_t total = 0;
    for (uint32_t l = 0; l < levels && level_layout(&i, l, &L); l++) total = L.offset + L.size;
    i.size = i.layer_size = total;
    return i;
}

// Compare both directions with individual byte addresses, including padding and untouched depth slices.
static void gob_strips() {
    for (int order : {CG_GOB_TX1, CG_GOB_SWITCH2})
        for (unsigned width : {1u, 15u, 16u, 17u, 31u, 32u, 49u, 135u})
            for (unsigned height : {7u, 8u, 9u, 31u, 64u, 71u}) {
                CgImage img = img2d(width, height, 0x25, 2);
                img.target = 2, img.depth = 7, img.tile_d = 2, img.gob_order = order;
                LevelLayout level{};
                T_CHECK(level_layout(&img, 0, &level));
                const uint64_t pitch = level.row_bytes + 13, slice = pitch * height + 7;
                std::vector<uint8_t> src(5 * slice, 0x55), dst(src), tiled(level.size, 0xaa), expected(tiled);
                for (unsigned z = 0; z < 5; ++z)
                    for (unsigned y = 0; y < height; ++y)
                        for (unsigned x = 0; x < level.row_bytes; ++x) {
                            const uint64_t i = z * slice + y * pitch + x;
                            expected[bl_offset(level, x, y, z + 1)] = src[i] = uint8_t(i * 2654435761u >> 13);
                        }
                swizzle(&img, level, tiled.data(), 1, 5, src.data(), pitch, slice);
                T_CHECK(tiled == expected);
                deswizzle(&img, level, expected.data(), 1, 5, dst.data(), pitch, slice);
                T_CHECK(dst == src);
            }
}

int main(void) {
    gob_strips();
    // One GOB: 64 bytes by 8 rows. Byte (x, y) goes to (x&32)<<3 | (y&6)<<5 | (x&16)<<1 | (y&1)<<4 | (x&15).
    CgImage g = img2d(16, 8, 0x25, 0);   // 16 RGBA8 texels = 64 bytes a row
    LevelLayout L;
    T_CHECK(level_layout(&g, 0, &L));
    T_EQ_U64(L.size, 512);
    T_EQ_U64(bl_offset(L, 0, 0, 0), 0);
    T_EQ_U64(bl_offset(L, 15, 0, 0), 15);
    T_EQ_U64(bl_offset(L, 16, 0, 0), 32);
    T_EQ_U64(bl_offset(L, 0, 1, 0), 16);
    T_EQ_U64(bl_offset(L, 32, 0, 0), 256);
    T_EQ_U64(bl_offset(L, 0, 2, 0), 64);
    T_EQ_U64(bl_offset(L, 63, 7, 0), 511);
    // Switch 2 (gob_order 1) swaps bits 5 and 6: (x&32)<<3 | (y&4)<<5 | (x&16)<<2 | (y&2)<<4 | (y&1)<<4 | (x&15)
    CgImage g2 = g;
    g2.gob_order = CG_GOB_SWITCH2;
    T_CHECK(level_layout(&g2, 0, &L));
    T_EQ_U64(L.size, 512);
    T_EQ_U64(bl_offset(L, 15, 0, 0), 15);
    T_EQ_U64(bl_offset(L, 0, 1, 0), 16);
    T_EQ_U64(bl_offset(L, 0, 2, 0), 32);
    T_EQ_U64(bl_offset(L, 16, 0, 0), 64);
    T_EQ_U64(bl_offset(L, 0, 4, 0), 128);
    T_EQ_U64(bl_offset(L, 32, 0, 0), 256);
    T_EQ_U64(bl_offset(L, 16, 3, 0), 64 + 32 + 16);
    T_EQ_U64(bl_offset(L, 63, 7, 0), 511);
    T_CHECK(cg_image_key(&g) != cg_image_key(&g2));
    {   // every byte of the GOB is hit once
        uint8_t hit[512] = {0};
        for (uint32_t y = 0; y < 8; y++)
            for (uint32_t x = 0; x < 64; x++) hit[bl_offset(L, x, y, 0)]++;
        int once = 1;
        for (int i = 0; i < 512; i++) once &= hit[i] == 1;
        T_CHECK(once);
    }
    // Blocks of 2^th GOBs high, row-major: a 128-byte-wide image, block height 2 (4 GOBs): GOB (1, 0) is the next block
    CgImage b = img2d(32, 64, 0x25, 2);
    T_CHECK(level_layout(&b, 0, &L));
    T_EQ_U64(L.th, 2);
    T_EQ_U64(L.size, 2ull * 2 * 4 * 512);       // 2 GOBs wide, 8 GOB rows = 2 blocks high
    T_EQ_U64(bl_offset(L, 64, 0, 0), 4 * 512);   // x GOB 1: the second block of the first block row
    T_EQ_U64(bl_offset(L, 0, 8, 0), 512);        // y GOB 1: the same block, its second GOB
    T_EQ_U64(bl_offset(L, 0, 32, 0), 2 * 4 * 512);   // the second block row
    // Levels: a level's block height shrinks with its rows (64 rows at th 4 -> 8 GOB rows: th 3)
    CgImage m = img2d(256, 64, 0x25, 4, 3);
    LevelLayout l0, l1, l2;
    T_CHECK(level_layout(&m, 0, &l0) && level_layout(&m, 1, &l1) && level_layout(&m, 2, &l2));
    T_EQ_U64(l0.th, 3);
    T_EQ_U64(l1.th, 2);
    T_EQ_U64(l1.offset, l0.size);
    T_EQ_U64(l2.offset, l0.size + l1.size);
    T_EQ_U64(l0.size, 16ull * 8 * 512);   // 16 GOBs wide, one block of 8 GOBs
    // Round trips: random bytes through swizzle and back, and a sub-region through the texel access
    CgImage r = img2d(100, 37, 0x25, 3);
    T_CHECK(level_layout(&r, 0, &L));
    uint64_t lin_bytes = (uint64_t)L.row_bytes * L.h;
    uint8_t *lin = (uint8_t *)malloc(lin_bytes), *back = (uint8_t *)malloc(lin_bytes), *st = (uint8_t *)calloc(1, r.size);
    for (uint64_t i = 0; i < lin_bytes; i++) lin[i] = (uint8_t)(i * 2654435761u >> 13);
    swizzle(&r, L, st, 0, 1, lin, L.row_bytes, lin_bytes);
    deswizzle(&r, L, st, 0, 1, back, L.row_bytes, lin_bytes);
    T_CHECK(!memcmp(lin, back, lin_bytes));
    CgRegion rg = {8, 5, 0, 20, 9, 1};
    uint8_t sub[20 * 9 * 4];
    T_CHECK(cg_image_read_texels(st, &r, nullptr, &rg, sub, 80, sizeof sub));
    int same = 1;
    for (int y = 0; y < 9; y++) same &= !memcmp(sub + y * 80, lin + (uint64_t)(5 + y) * L.row_bytes + 8 * 4, 80);
    T_CHECK(same);
    memset(sub, 0xab, sizeof sub);
    T_CHECK(cg_image_write_texels(st, &r, nullptr, &rg, sub, 80, sizeof sub));
    deswizzle(&r, L, st, 0, 1, back, L.row_bytes, lin_bytes);
    T_EQ_U64(back[(uint64_t)7 * L.row_bytes + 10 * 4], 0xab);
    T_EQ_U64(back[(uint64_t)4 * L.row_bytes + 10 * 4], lin[(uint64_t)4 * L.row_bytes + 10 * 4]);
    // The same round trips in Switch 2's order, and its storage differs from the X1 order's for the same texels
    {
        CgImage r2 = r;
        r2.gob_order = CG_GOB_SWITCH2;
        LevelLayout L2;
        T_CHECK(level_layout(&r2, 0, &L2));
        T_EQ_U64(L2.size, L.size);
        uint8_t *st2 = (uint8_t *)calloc(1, r2.size);
        for (uint64_t i = 0; i < lin_bytes; i++) lin[i] = (uint8_t)(i * 2654435761u >> 13);
        swizzle(&r2, L2, st2, 0, 1, lin, L2.row_bytes, lin_bytes);
        memset(back, 0, lin_bytes);
        deswizzle(&r2, L2, st2, 0, 1, back, L2.row_bytes, lin_bytes);
        T_CHECK(!memcmp(lin, back, lin_bytes));
        swizzle(&r, L, st, 0, 1, lin, L.row_bytes, lin_bytes);
        T_CHECK(memcmp(st, st2, r.size) != 0);
        uint8_t sub2[20 * 9 * 4];
        T_CHECK(cg_image_read_texels(st2, &r2, nullptr, &rg, sub2, 80, sizeof sub2));
        int same2 = 1;
        for (int y = 0; y < 9; y++) same2 &= !memcmp(sub2 + y * 80, lin + (uint64_t)(5 + y) * L.row_bytes + 8 * 4, 80);
        T_CHECK(same2);
        for (uint32_t i = 0; i < sizeof sub2; i++) sub2[i] = (uint8_t)(i * 7 + 1);
        T_CHECK(cg_image_write_texels(st2, &r2, nullptr, &rg, sub2, 80, sizeof sub2));
        uint8_t rb2[20 * 9 * 4];
        T_CHECK(cg_image_read_texels(st2, &r2, nullptr, &rg, rb2, 80, sizeof rb2));
        T_CHECK(!memcmp(sub2, rb2, sizeof sub2));
        deswizzle(&r2, L2, st2, 0, 1, back, L2.row_bytes, lin_bytes);
        T_EQ_U64(back[(uint64_t)7 * L.row_bytes + 10 * 4], sub2[2 * 80 + 2 * 4]);
        T_EQ_U64(back[(uint64_t)4 * L.row_bytes + 10 * 4], lin[(uint64_t)4 * L.row_bytes + 10 * 4]);
        free(st2);
    }
    // Sparse textures (NVN flag 0x20): the tiled levels padded to whole 64 KiB tiles, the mip tail packed; the level
    // offsets hos/nvn/nvn_tex.c gives (hos/tests/t_hos_tex.c, after nxnative)
    {
        struct { uint32_t w, h, z, fmt, target; uint8_t th, td; uint32_t levels; uint64_t off[12]; uint32_t gx0; } sp[] = {
            {1024, 1024, 1, 0x25, 1, 4, 0, 11, {0, 0x400000, 0x500000, 0x540000, 0x550000, 0x554000, 0x555000, 0x555400,
                                               0x555600, 0x555800, 0x555a00}, 64},
            {1350, 270, 1, 0x25, 1, 4, 0, 1, {0}, 88},
            {4096, 2048, 1, 0x42, 1, 3, 0, 12, {0, 0x400000, 0x500000, 0x540000, 0x550000, 0x554000, 0x555000, 0x555400,
                                               0x555600, 0x555800, 0x555a00, 0x555c00}, 128},
            {512, 512, 1, 0x01, 1, 5, 0, 10, {0, 0x40000, 0x50000, 0x54000, 0x55000, 0x55800, 0x55c00, 0x55e00, 0x56000,
                                             0x56200}, 8},
            {300, 200, 1, 0x0d, 1, 4, 0, 9, {0, 0x40000, 0x4a000, 0x4d000, 0x4e000, 0x4e400, 0x4e600, 0x4e800, 0x4ea00}, 16},
            {100, 100, 1, 0x25, 1, 4, 0, 7, {0, 0xe000, 0x12000, 0x13000, 0x13400, 0x13600, 0x13800}, 7},
            {256, 256, 64, 0x25, 2, 2, 4, 9, {0, 0x1000000, 0x1200000, 0x1240000, 0x1248000, 0x1249000, 0x1249400,
                                              0x1249600, 0x1249800}, 16},
        };
        for (auto &k : sp) {
            CgImage t;
            memset(&t, 0, sizeof t);
            t.format = k.fmt, t.target = k.target, t.width = k.w, t.height = k.h, t.depth = k.z, t.levels = k.levels;
            t.layers = 1, t.tile_h = k.th, t.tile_d = k.td, t.flags = 0x20;
            LevelLayout S;
            int ok = level_layout(&t, 0, &S) && S.gx == k.gx0;
            for (uint32_t l = 0; l < k.levels; l++) ok &= level_layout(&t, l, &S) && S.offset == k.off[l];
            if (!ok) printf("t_core_tex: sparse %ux%ux%u format %#x: level offsets or width differ\n", k.w, k.h, k.z, k.fmt);
            T_CHECK(ok);
        }
        // the 3D volumes' single level: 0x1700000 bytes (BC1 512x256x368, 2-GOB-high, 16-GOB-deep blocks)
        CgImage v;
        memset(&v, 0, sizeof v);
        v.format = 0x42, v.target = 2, v.width = 512, v.height = 256, v.depth = 368, v.levels = 1, v.layers = 1;
        v.tile_h = 1, v.tile_d = 4, v.flags = 0x20;
        LevelLayout S;
        T_CHECK(level_layout(&v, 0, &S));
        T_EQ_U64(S.size, 0x1700000);
        // round trip through a padded level: 1350x270 RGBA8 (85 GOBs of texels in 88)
        CgImage p;
        memset(&p, 0, sizeof p);
        p.format = 0x25, p.target = 1, p.width = 1350, p.height = 270, p.depth = 1, p.levels = 1, p.layers = 1;
        p.tile_h = 4, p.flags = 0x20, p.gob_order = CG_GOB_SWITCH2;
        T_CHECK(level_layout(&p, 0, &S));
        T_EQ_U64(S.size, 0x210000);
        p.size = p.layer_size = S.size;
        uint64_t pb = (uint64_t)S.row_bytes * S.h;
        uint8_t *pl = (uint8_t *)malloc(pb), *pk = (uint8_t *)malloc(pb), *ps = (uint8_t *)calloc(1, S.size);
        for (uint64_t i = 0; i < pb; i++) pl[i] = (uint8_t)(i * 2654435761u >> 11);
        swizzle(&p, S, ps, 0, 1, pl, S.row_bytes, pb);
        deswizzle(&p, S, ps, 0, 1, pk, S.row_bytes, pb);
        T_CHECK(!memcmp(pl, pk, pb));
        T_EQ_U64(bl_offset(S, 0, 128, 0), 88ull * 16 * 512);   // block row 1 starts after 88 GOB columns of 16-GOB blocks
        free(pl), free(pk), free(ps);
    }
    // Compressed blocks: BC1 64x64 is 16x16 blocks of 8 bytes
    CgImage c = img2d(64, 64, 0x42, 1);
    T_CHECK(level_layout(&c, 0, &L));
    T_EQ_U64(L.w, 16);
    T_EQ_U64(L.row_bytes, 128);
    T_EQ_U64(L.h, 16);
    // Records: the writer refuses past its capacity and says how much it needed; the checker takes only whole ones
    uint8_t rb[64] __attribute__((aligned(8)));
    CgRecWriter w = {rb, sizeof rb, 0, 0};
    T_CHECK(cg_rec_put(&w, CG_REC_DRAW, sizeof(CgRecDraw)) != nullptr);
    T_CHECK(cg_rec_put(&w, CG_REC_TARGETS, sizeof(CgRecTargets)) == nullptr);
    T_CHECK(cg_rec_put(&w, CG_REC_DRAW, 1) == nullptr);   // stays failed
    T_CHECK(w.need > sizeof rb);
    CgRecWriter w2 = {rb, sizeof rb, 0, 0};
    cg_rec_put(&w2, CG_REC_DRAW, sizeof(CgRecDraw));
    T_CHECK(!cg_rec_valid(rb, w2.used));   // no END
    cg_rec_end(&w2);
    T_CHECK(cg_rec_valid(rb, w2.used));
    ((CgRecHdr *)rb)->size = 12;
    T_CHECK(!cg_rec_valid(rb, w2.used));
    // Saved recordings name their layout: this one's taken, an older capture's (16 vertex slots) refused with why
    const char *why = nullptr;
    T_CHECK(cg_rec_saved_key_check(CG_REC_SAVED_KEY, (uint32_t)strlen(CG_REC_SAVED_KEY), &why));
    T_CHECK(!cg_rec_saved_key_check("CGRS1", 5, &why));
    T_CHECK(why && strstr(why, "layout 1") != nullptr);
    T_CHECK(!cg_rec_saved_key_check("XYZW", 4, &why));
    T_CHECK(!cg_rec_saved_key_check(nullptr, 0, nullptr));
    // ... and a record of the old layout's size (CgRecVstream with 16 streams) does not check
    static uint8_t old[512] __attribute__((aligned(8)));
    CgRecWriter w3 = {old, sizeof old, 0, 0};
    cg_rec_put(&w3, CG_REC_VSTREAM, 8 + 16 * 4 * 2);
    cg_rec_end(&w3);
    T_CHECK(!cg_rec_valid(old, w3.used));
    free(lin), free(back), free(st);
    return T_DONE();
}
