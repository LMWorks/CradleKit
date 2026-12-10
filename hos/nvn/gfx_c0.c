// SPDX-License-Identifier: GPL-3.0-or-later
// From DKB Recomp runtime/gfx_c0.c @ 465a0f1 (CradleKit hos/nvn; its MacNativeGames and TotK Recomp parts MIT, NOTICE.md).
// Driver data the translated shaders read (gfx_c0.h): the NVN driver's per-stage constant bank c0 and the translator's
// support buffer. Moved here from vk_exec_draw.c (vk_c0_fill, support_fill) so that every back end fills them with the
// same code; the Vulkan replay still decides when a new copy is needed and where it lives.
#include <stdint.h>
#include <string.h>

#include "gfx_c0.h"
#include "nvn.h"

enum { NVN_STAGE_VS = NVN_SHADER_STAGE_VERTEX, NVN_STAGE_FS = NVN_SHADER_STAGE_FRAGMENT,
       NVN_STAGE_GS = NVN_SHADER_STAGE_GEOMETRY, NVN_STAGE_CS = NVN_SHADER_STAGE_COMPUTE };

static int c0_ssbo_base(int stage) {
    return stage == NVN_STAGE_VS ? 0x110 : stage == NVN_STAGE_FS ? 0x510 : stage == NVN_STAGE_CS ? 0x310 :
           stage == NVN_STAGE_GS ? 0x410 : stage == GFX_C0_STAGE_TASK ? 0x670 : stage == GFX_C0_STAGE_MESH ? 0x770 : -1;
}

static unsigned c0_ssbo_slots(int base) {
    return base < 0 ? 0 : base + 0x100 <= (int)GFX_C0_BYTES ? 16 : ((int)GFX_C0_BYTES - base) / 16;
}

void (*gfx_c0_emit_hook)(int stage, const uint8_t *bank, uint32_t size);

int gfx_c0_ssbo_valid(const p_bind_buf *binding) {
    return (unsigned)binding->index < c0_ssbo_slots(c0_ssbo_base(binding->stage));
}

int gfx_c0_bind_ssbo(p_bind_buf table[16], const p_bind_buf *binding) {
    if (!gfx_c0_ssbo_valid(binding)) return 0;
    p_bind_buf *entry = &table[binding->index];
    const uint32_t size = (uint32_t)binding->size;
    if (entry->addr == binding->addr && (uint32_t)entry->size == size) return 0;
    entry->addr = binding->addr;
    entry->size = size;
    return 1;
}

int gfx_c0_unpack_ssbo(p_bind_buf table[16], int stage, const uint8_t *bank, uint32_t size) {
    const int base = c0_ssbo_base(stage);
    if (base < 0) return 1;
    const unsigned slots = c0_ssbo_slots(base);
    const unsigned avail = size > (uint32_t)base ? (size - (uint32_t)base) / 16 : 0;
    const unsigned n = avail < slots ? avail : slots;
    for (unsigned r = 0; r < n; r++) {
        uint64_t a = 0;
        uint32_t len = 0;
        memcpy(&a, bank + base + 16 * r, 8);
        memcpy(&len, bank + base + 16 * r + 8, 4);
        table[r].addr = a;
        table[r].size = len;
    }
    for (unsigned r = n; r < slots; r++) {
        table[r].addr = 0;
        table[r].size = 0;
    }
    return n == slots;
}

int gfx_c0_unpack_samples(const uint8_t *bank, uint32_t size, uint32_t *samples) {
    if (size < 0x638) return 0;
    uint32_t info[2];
    memcpy(info, bank + 0x630, sizeof info);
    const uint32_t n = info[0] + 1;
    if ((n != 1 && n != 2 && n != 4 && n != 8 && n != 16) || info[1] != (unsigned)__builtin_ctz(n)) return 0;
    *samples = n;
    return 1;
}

static void c0_table(uint8_t *at, const p_bind_buf b[16], int slots) {
    for (int r = 0; r < slots; r++) {
        uint64_t a = b[r].addr;
        uint32_t n = (uint32_t)b[r].size;
        memcpy(at + 16 * r, &a, 8);
        memcpy(at + 16 * r + 8, &n, 4);
    }
}

// The pixel stage's sample position table at 0x620 and its index words at 0x630 (nxnative shaders.md "Pixel c0 +
// 0x620"): GLSLC indexes the table with ((((y & w) << z) + (x & z)) << log2 samples) + (sample & mask), {mask, log2
// samples, z, w} at 0x630; a byte holds the sample's x (low nibble) and y (high nibble) in 1/16 pixel. The host
// rasterises at Vulkan's standard positions, the same for every pixel, so the grid masks are 0. NVN 1 keeps them from
// the pixel's corner (one sample: 0x88, the centre); NVN 2 as a signed offset from the centre, the corner form with
// bit 3 of each nibble flipped (one sample: 0x00; PRAGMATA's readers compute (byte ^ 0x88) / 16 - 0.5)
static void c0_sample_rows(uint8_t *bank, uint32_t samples, int nvn2) {
    static const uint8_t standard[5][16][2] = {   // (Vulkan's standard sample locations, in 1/16 pixel)
        {{8, 8}},
        {{12, 12}, {4, 4}},
        {{6, 2}, {14, 6}, {2, 10}, {10, 14}},
        {{9, 5}, {7, 11}, {13, 9}, {5, 3}, {3, 13}, {1, 7}, {11, 15}, {15, 1}},
        {{9, 9}, {7, 5}, {5, 10}, {12, 7}, {3, 6}, {10, 13}, {13, 11}, {11, 3}, {6, 14}, {8, 1}, {4, 2}, {2, 12}, {0, 8},
         {15, 4}, {14, 15}, {1, 0}}};
    if (samples != 2 && samples != 4 && samples != 8 && samples != 16) samples = 1;
    const unsigned log2 = (unsigned)__builtin_ctz(samples);
    for (uint32_t i = 0; i < samples; i++)
        bank[0x620 + i] = (uint8_t)((standard[log2][i][0] | standard[log2][i][1] << 4) ^ (nvn2 ? 0x88 : 0));
    const uint32_t info[4] = {samples - 1, log2, 0, 0};
    memcpy(bank + 0x630, info, sizeof info);
}

// The driver constant bank c0 as GLSLC-compiled shaders read it. Storage-buffer tables {u64 address, u32 size} every
// 16 bytes at 0x110 (vertex), 0x510 (fragment), 0x310 (compute), 0x410 (geometry), and NVN 2's task 0x670 and mesh
// 0x770 (8 slots below the bank's end; nxnative dm/gfx/nvn/dmsh_abi.h): Ryujinx's GlobalToStorage fallback loads each
// candidate base from here and compares the global pointer against it. Compute: dispatch size at 0x200, the uniform
// buffer table at 0x210 + 16 r (NVN 2: the dispatch size at 0x4, then the program's own layout, nvn2_c0.h). Graphics:
// the largest point size (Maxwell's limit, GLSLC clamps gl_PointSize to it) at 0x610, the base instance at 0x644, and
// the pixel stage's sample position rows at 0x620 / 0x630. Other stages: zeros. Unbound slots read zero, since the
// replay keeps them zero.
// Layout: nxnative dm/gfx/nvn/nvn_mtl.m (MIT).
int gfx_c0_fill(uint8_t bank[GFX_C0_BYTES], int stage, const p_bind_buf ssbo[16], const p_bind_buf ubo[16],
                const uint32_t dispatch[3], uint32_t base_instance, const Nvn2C0Layout *layout, const Nvn2C0Input *nvn2,
                uint32_t samples, int generation) {
    if (stage == NVN_STAGE_CS && layout) {
        Nvn2C0Input in = nvn2 ? *nvn2 : (Nvn2C0Input){0};
        in.ubo = ubo, in.ssbo = ssbo;
        memcpy(in.dispatch, dispatch, sizeof in.dispatch);
        return nvn2_c0_pack(bank, GFX_C0_BYTES, layout, &in);
    }
    memset(bank, 0, GFX_C0_BYTES);
    int base = c0_ssbo_base(stage);
    if (base < 0) return 1;
    c0_table(bank + base, ssbo, c0_ssbo_slots(base));
    if (stage == NVN_STAGE_CS) {
        memcpy(bank + 0x200, dispatch, 12);
        c0_table(bank + 0x210, ubo, 16);
        return 1;
    }
    const float max_point = 2047.0f;   // every graphics stage: the task and mesh tables start past it (0x670, 0x770)
    memcpy(bank + 0x610, &max_point, 4);
    memcpy(bank + 0x644, &base_instance, 4);
    if (stage == NVN_STAGE_FS) c0_sample_rows(bank, samples, generation == 2);
    return 1;
}

void gfx_support_fill(uint8_t *b, float w, float h, float point_size) {
    memset(b, 0, GFX_SUPPORT_BYTES);
    float inv[4] = {w > 0 ? 2.0f / w : 0, h > 0 ? 2.0f / h : 0, 0, 0}, size[4] = {w, h, 0, 0};
    memcpy(b + 144, inv, 16);
    memcpy(b + 160, size, 16);
    const float one = 1.0f;
    memcpy(b + 1392, &point_size, 4);   // point_size (translator patch 0008): vertex shaders that write none output it
    for (int i = 0; i < 73; i++) memcpy(b + 192 + 16 * i, &one, 4);   // render scale 1: the host renders at guest size
}
