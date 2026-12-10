// SPDX-License-Identifier: GPL-3.0-or-later
// From DKB Recomp runtime/gfx_c0.h @ 465a0f1 (CradleKit hos/nvn; its MacNativeGames and TotK Recomp parts MIT, NOTICE.md).
// Driver data the translated shaders read and a graphics back end has to supply (gfx_c0.c): the NVN driver's constant
// bank c0 of one stage, and the translator's support buffer. Both are plain bytes built from replay state, so every
// back end binds the same contents.
#pragma once
#include <stdint.h>

#include "nvn2_c0.h"
#include "nvn_obj.h"

#define GFX_C0_BYTES NVN2_C0_BYTES
#define GFX_C0_STAGE_TASK 6   // NVN 2's task and mesh stages (the translator's CG_SHADER_TASK / CG_SHADER_MESH)
#define GFX_C0_STAGE_MESH 7

// Update a table entry and report whether its packed bytes changed.
int gfx_c0_bind_ssbo(p_bind_buf table[16], const p_bind_buf *binding);
int gfx_c0_ssbo_valid(const p_bind_buf *binding);
// Unpack a stage's SSBO table from restored c0 bytes. Returns 1 when every slot was covered.
int gfx_c0_unpack_ssbo(p_bind_buf table[16], int stage, const uint8_t *bank, uint32_t size);
// Unpack the fragment stage's sample count from restored c0 bytes. Returns 1 when valid.
int gfx_c0_unpack_samples(const uint8_t *bank, uint32_t size, uint32_t *samples);
// Optional test observer invoked with emitted graphics c0 payload bytes.
extern void (*gfx_c0_emit_hook)(int stage, const uint8_t *bank, uint32_t size);
// The bytes of a graphics stage's bank the front end gives (gfx_core.c): the tables and words below 0x640, where the
// translator's replaced draw parameters start (base vertex, base instance, draw index)
#define GFX_C0_GRAPHICS_BYTES 0x640u
// c0 of one stage into bank. stage is an NVN shader stage (NVN_SHADER_STAGE_*: 0 vertex, 1 fragment, 2 geometry,
// 5 compute; GFX_C0_STAGE_TASK / _MESH), ssbo and ubo its 16 bound slots, dispatch the dispatch size (compute),
// base_instance the draw's (graphics), samples the pass's sample count and generation 1 or 2 (NVN 1 / 2: the pixel
// stage's sample position table). layout: the NVN 2 compute parameter block of the program being dispatched
// (cg_nvn2_c0_layout of its control section) with its push blocks and handles in nvn2 (its ubo, ssbo and dispatch are
// not read: the arguments are), or NULL for an NVN 1 program; it is read for the compute stage only. Returns 0 when
// that layout does not fit the bank (the bank is then unspecified), else 1.
int gfx_c0_fill(uint8_t bank[GFX_C0_BYTES], int stage, const p_bind_buf ssbo[16], const p_bind_buf ubo[16],
                const uint32_t dispatch[3], uint32_t base_instance, const Nvn2C0Layout *layout, const Nvn2C0Input *nvn2,
                uint32_t samples, int generation);

// Ryujinx SupportBuffer (std140): alpha_test, is_bgra[8], viewport_inverse, viewport_size, ...
#define GFX_SUPPORT_BYTES 1408u
// The support buffer for a w x h viewport (or pass) and an NVN point size, into b[GFX_SUPPORT_BYTES].
void gfx_support_fill(uint8_t *b, float w, float h, float point_size);
