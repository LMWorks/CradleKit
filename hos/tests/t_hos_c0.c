// SPDX-License-Identifier: GPL-3.0-or-later
// nvn/gfx_c0.c and nvn2_c0.h: the driver bank c0 the front end gives a stage. NVN 2 compute: the workgroup counts at
// 0x4, the push blocks each rounded to 16 bytes, the uniform and storage entries, then the texture, separate texture,
// separate sampler and image handles, where the program's control section lays them out.
#include <stdio.h>
#include <string.h>

#include "t.h"
#include "gfx_c0.h"
#include "nvn.h"

static uint32_t u32_at(const uint8_t *b, uint32_t at) {
    uint32_t v;
    memcpy(&v, b + at, 4);
    return v;
}
static uint64_t u64_at(const uint8_t *b, uint32_t at) {
    uint64_t v;
    memcpy(&v, b + at, 8);
    return v;
}

static void nvn2_compute(void) {
    uint8_t ctl[0xd8];
    memset(ctl, 0, sizeof ctl);
    ctl[0xa9] = 3, ctl[0xaa] = 5;   // push blocks 0 and 1: 0x10 and 0x20 bytes
    ctl[0xb1] = 1, ctl[0xb2] = 2, ctl[0xb3] = 1, ctl[0xb4] = 2, ctl[0xb5] = 3, ctl[0xb6] = 1;
    Nvn2C0Layout l;
    cg_nvn2_c0_layout(ctl, &l);
    static uint32_t blocks[NVN2_ROOT_TABLES][NVN2_ROOT_WORDS];
    for (int b = 0; b < 2; b++)
        for (int i = 0; i < 8; i++) blocks[b][i] = 0x100u * (b + 1) + (uint32_t)i;
    p_bind_buf ubo[16], ssbo[16];
    memset(ubo, 0, sizeof ubo), memset(ssbo, 0, sizeof ssbo);
    ubo[0].addr = 0x1000, ubo[0].size = 0x40;
    ssbo[0].addr = 0x2000, ssbo[0].size = 0x80;
    ssbo[1].addr = 0x3000, ssbo[1].size = 0x90;
    static uint64_t tex[NVN2_C0_HANDLES], septex[NVN2_C0_HANDLES], samp[NVN2_C0_HANDLES], img[NVN2_C0_IMAGES];
    tex[0] = 0x11, septex[0] = 0x21, septex[1] = 0x22, samp[0] = 1u << 20, samp[2] = 3u << 20, img[0] = 0x41;
    Nvn2C0Input in = {{0}, (const uint32_t (*)[NVN2_ROOT_WORDS])blocks, NULL, NULL, tex, septex, samp, img};
    const uint32_t dispatch[3] = {7, 8, 9};
    static uint8_t bank[GFX_C0_BYTES];
    memset(bank, 0xee, sizeof bank);
    T_CHECK(gfx_c0_fill(bank, NVN_SHADER_STAGE_COMPUTE, ssbo, ubo, dispatch, 0, &l, &in));
    T_EQ_U64(u32_at(bank, 0), 0);
    T_EQ_U64(u32_at(bank, 4), 7);   // the workgroup counts
    T_EQ_U64(u32_at(bank, 8), 8);
    T_EQ_U64(u32_at(bank, 12), 9);
    T_EQ_U64(u32_at(bank, 0x10), 0x100);   // push block 0: 3 words, then zeros to 0x20
    T_EQ_U64(u32_at(bank, 0x18), 0x102);
    T_EQ_U64(u32_at(bank, 0x1c), 0);
    T_EQ_U64(u32_at(bank, 0x20), 0x200);   // push block 1: 5 words
    T_EQ_U64(u32_at(bank, 0x30), 0x204);
    T_EQ_U64(u32_at(bank, 0x34), 0);
    T_EQ_U64(u64_at(bank, 0x40), 0x1000);  // the uniform entry
    T_EQ_U64(u32_at(bank, 0x48), 0x40);
    T_EQ_U64(u64_at(bank, 0x50), 0x2000);  // the storage entries
    T_EQ_U64(u64_at(bank, 0x60), 0x3000);
    T_EQ_U64(u32_at(bank, 0x68), 0x90);
    T_EQ_U64(u64_at(bank, 0x70), 0x11);    // texture 0
    T_EQ_U64(u64_at(bank, 0x78), 0x21);    // separate textures 0, 1
    T_EQ_U64(u64_at(bank, 0x80), 0x22);
    T_EQ_U64(u64_at(bank, 0x88), 1u << 20);   // separate samplers 0-2
    T_EQ_U64(u64_at(bank, 0x90), 0);
    T_EQ_U64(u64_at(bank, 0x98), 3u << 20);
    T_EQ_U64(u64_at(bank, 0xa0), 0x41);    // image 0
    T_EQ_U64(l.end, 0xa8);
    T_EQ_U64(bank[0xa8], 0);
    // a layout past the bank: refused
    ctl[0xb6] = 33;
    cg_nvn2_c0_layout(ctl, &l);
    T_CHECK(!nvn2_c0_valid(&l, GFX_C0_BYTES));
}

int main(void) {
    nvn2_compute();
    return T_DONE();
}
