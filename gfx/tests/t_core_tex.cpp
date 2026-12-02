// SPDX-License-Identifier: GPL-3.0-or-later
// The core's block-linear layout (gfx/core/blocklinear.cpp): GOB byte order by hand, level offsets against the
// driver's sizes for a few shapes, and swizzle / deswizzle / texel access round trips.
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

int main(void) {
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
