// SPDX-License-Identifier: GPL-3.0-or-later
// NVN 2 compute's driver bank c0 as a program's control section lays it out: one computation for the translator
// (gfx/shader, which reads the buffer tables' entries) and the front end that fills the bank (hos/nvn nvn2_c0.h).
// nxnative docs/reference/shaders.md (MIT): "NVN2 compute reads its workgroup counts at c0 + 4", "NVN2 compute's
// separate handles in c[0]", "NVN2 compute's second push block holds buffer entries".
//   0x04            the dispatch's workgroup counts x, y, z (u32 each)
//   0x10            push blocks 0-7: control +0xa9 + b words each, each block rounded up to 16 bytes
//   then            uniform buffer entries (+0xb1), {u64 address, u32 size} in 16 bytes each
//   then            storage buffer entries (+0xb2), 16 bytes each
//   then            8-byte handles: textures (+0xb3), separate textures (+0xb4), separate samplers (+0xb5), images
//                   (+0xb6)
//   +0xba (u16)     the bytes of the whole layout, which the end above must equal (Star Fox's 1002069a331ceded: 13
//                   uniform entries, 4 textures, 32 separate textures, 13 separate samplers and 5 images, 0x290 bytes)
#pragma once
#include <stdint.h>
#include <string.h>

#define CG_NVN2_C0_DISPATCH 0x4u   // workgroup counts x, y, z
#define CG_NVN2_C0_HEAD 0x10u      // the first push block
#define CG_NVN2_C0_BLOCKS 8        // push blocks (control +0xa9 ..)
#define CG_NVN2_C0_BLOCK_WORDS 64  // a push block's most words (256 bytes)

typedef struct CgNvn2C0Layout {
    uint32_t block_at[CG_NVN2_C0_BLOCKS], block_words[CG_NVN2_C0_BLOCKS];
    uint32_t ubo_at, ubos;         // uniform buffer entries
    uint32_t ssbo_at, ssbos;       // storage buffer entries
    uint32_t tex_at, textures;     // texture handles
    uint32_t septex_at, septex;    // separate texture handles
    uint32_t samp_at, samplers;    // separate sampler handles
    uint32_t img_at, images;       // image handles
    uint32_t end;                  // the layout's end as computed
    uint32_t control_end;          // as the control section says (+0xba)
} CgNvn2C0Layout;

// The layout of an NVN 2 compute control section (at least 0xbc bytes)
static inline void cg_nvn2_c0_layout(const uint8_t *ctl, CgNvn2C0Layout *l) {
    memset(l, 0, sizeof *l);
    uint32_t at = CG_NVN2_C0_HEAD;
    for (int b = 0; b < CG_NVN2_C0_BLOCKS; b++) {
        l->block_at[b] = at, l->block_words[b] = ctl[0xa9 + b];
        at += (l->block_words[b] * 4u + 15u) & ~15u;
    }
    l->ubo_at = at, l->ubos = ctl[0xb1], at += 16u * l->ubos;
    l->ssbo_at = at, l->ssbos = ctl[0xb2], at += 16u * l->ssbos;
    l->tex_at = at, l->textures = ctl[0xb3], at += 8u * l->textures;
    l->septex_at = at, l->septex = ctl[0xb4], at += 8u * l->septex;
    l->samp_at = at, l->samplers = ctl[0xb5], at += 8u * l->samplers;
    l->img_at = at, l->images = ctl[0xb6], at += 8u * l->images;
    l->end = at;
    l->control_end = (uint32_t)ctl[0xba] | (uint32_t)ctl[0xbb] << 8;
}

// The computed end agrees with the control section's (+0xba). A section that leaves +0xba zero says nothing (an
// empty layout ends at the head)
static inline int cg_nvn2_c0_layout_agrees(const CgNvn2C0Layout *l) {
    return l->control_end == l->end || (!l->control_end && l->end == CG_NVN2_C0_HEAD);
}
