// SPDX-License-Identifier: GPL-3.0-or-later
// From DKB Recomp runtime/nvn2_c0.h @ 465a0f1 (CradleKit hos/nvn; its MacNativeGames and TotK Recomp parts MIT, NOTICE.md).
// NVN 2 compute parameter block: driver head (the workgroup counts), push blocks, buffer tables and handles, laid out
// as the program's control section says (cradlegfx/nvn2_layout.h, the translator's same computation).
#pragma once
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "cradlegfx/nvn2_layout.h"
#include "nvn_obj.h"

#define NVN2_C0_BYTES 0x800u
#define NVN2_ROOT_TABLES CG_NVN2_C0_BLOCKS
#define NVN2_ROOT_WORDS CG_NVN2_C0_BLOCK_WORDS
#define NVN2_C0_HANDLES 128   // texture, separate texture and separate sampler slots the front end keeps
#define NVN2_C0_IMAGES 32     // image slots

typedef CgNvn2C0Layout Nvn2C0Layout;

static inline int nvn2_c0_valid(const Nvn2C0Layout *l, size_t capacity) {
    if (l->ubos > 16 || l->ssbos > 16 || l->images > NVN2_C0_IMAGES || l->textures > NVN2_C0_HANDLES ||
        l->septex > NVN2_C0_HANDLES || l->samplers > NVN2_C0_HANDLES)
        return 0;
    for (unsigned i = 0; i < NVN2_ROOT_TABLES; i++) if (l->block_words[i] > NVN2_ROOT_WORDS) return 0;
    return l->end <= capacity;
}

// What the bank holds: the dispatch's workgroup counts (an indirect dispatch's are copied over them by the GPU), the
// push blocks' words, the 16 uniform and storage buffer slots and the handle slots (NULL: zeros)
typedef struct {
    uint32_t dispatch[3];
    const uint32_t (*blocks)[NVN2_ROOT_WORDS];
    const p_bind_buf *ubo, *ssbo;
    const uint64_t *tex, *septex, *samp;   // NVN2_C0_HANDLES each
    const uint64_t *img;                   // NVN2_C0_IMAGES
} Nvn2C0Input;

static inline void nvn2_c0_handles(uint8_t *at, const uint64_t *h, unsigned n) {
    if (h) memcpy(at, h, 8u * n);
}

// Shader control +0xa9..+0xb0 supplies the push blocks' sizes. SDK 5ebbb0 writes these words, each block padded to 16
// bytes, before its uniform/storage tables; shader 02c2ed10e8623721 reads block 0 at c0+0x10..0x2c. Unwritten push
// state starts at zero. Returns 0 (the bank untouched) when the layout does not fit
static inline int nvn2_c0_pack(uint8_t *bank, size_t capacity, const Nvn2C0Layout *l, const Nvn2C0Input *in) {
    if (!nvn2_c0_valid(l, capacity)) return 0;
    memset(bank, 0, capacity);
    memcpy(bank + CG_NVN2_C0_DISPATCH, in->dispatch, 12);
    for (unsigned i = 0; i < NVN2_ROOT_TABLES; i++)
        if (in->blocks) memcpy(bank + l->block_at[i], in->blocks[i], 4u * l->block_words[i]);
    for (unsigned k = 0; k < 2; k++) {
        const p_bind_buf *b = k ? in->ssbo : in->ubo;
        unsigned n = k ? l->ssbos : l->ubos, at = k ? l->ssbo_at : l->ubo_at;
        for (unsigned i = 0; b && i < n; i++, at += 16) {
            uint32_t bytes = (uint32_t)b[i].size;
            memcpy(bank + at, &b[i].addr, 8);
            memcpy(bank + at + 8, &bytes, 4);
        }
    }
    nvn2_c0_handles(bank + l->tex_at, in->tex, l->textures);
    nvn2_c0_handles(bank + l->septex_at, in->septex, l->septex);
    nvn2_c0_handles(bank + l->samp_at, in->samp, l->samplers);
    nvn2_c0_handles(bank + l->img_at, in->img, l->images);
    return 1;
}
