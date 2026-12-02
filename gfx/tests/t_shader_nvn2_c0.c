// SPDX-License-Identifier: GPL-3.0-or-later
// NVN 2's driver banks on hand-made stages (no game code). The compute c0 layout (cradlegfx/nvn2_layout.h): every push
// block rounded to 16 bytes, then the uniform and storage entries and the four handle runs (textures, separate
// textures, separate samplers, images), the end checked against the control section's +0xba; a compute stage whose
// storage entry lies past a second push block is translated with that entry as its buffer's address. A bindless
// constant buffer read (cx[UR][offset]) takes its pair as a handle in the hardware's layout only when a bit at 45 or
// above is set, else as a plain address (a run-time choice: OpSelect). A pixel stage's push constants (bank 24) and its
// buffer bank (29, pixel stage 4's) are the push blocks 0 and 5 of bank 17.
// From C, so the interface is checked to be C.
#include <stdlib.h>
#include <string.h>

#include "t.h"
#include "cradlegfx/nvn2_layout.h"
#include "cradlegfx/shader.h"

static void put32(uint8_t *p, uint32_t at, uint32_t v) { memcpy(p + at, &v, 4); }
static void put16(uint8_t *p, uint32_t at, uint16_t v) { memcpy(p + at, &v, 2); }

// An instruction as four words, low first: lo and hi as Ampere's two 64-bit halves
#define INSN(lo, hi) {(uint32_t)(lo), (uint32_t)((lo) >> 32), (uint32_t)(hi), (uint32_t)((hi) >> 32)}
#define G7 (7ull << 12)
#define EXIT_BRA INSN(0x94dull | G7, 7ull << 23), {0x00007947, 0xfffffff0, 0x0383ffff, 0x000fc000}
// LDC Rd, c[bank][off] (64: LDC.64)
#define LDC(rd, bank, off, wide) INSN(0xb82ull | G7 | (uint64_t)(rd) << 16 | 255ull << 24 | (uint64_t)(off) << 38 | (uint64_t)(bank) << 54, (wide ? 5ull : 4ull) << 9)
// STG.E [Ra.64], Rs
#define STG(ra, rs) INSN(0x386ull | G7 | (uint64_t)(ra) << 24 | (uint64_t)(rs) << 32, 1ull << 8 | 4ull << 9)

// A compute stage's control section: the code's size, the workgroup 64 x 1 x 1 and the c0 counts
static void make_compute(uint8_t ctl[CG_SHADER_CONTROL_SIZE], uint32_t code_bytes) {
    memset(ctl, 0, CG_SHADER_CONTROL_SIZE);
    put32(ctl, 0, 0x98761234);
    put32(ctl, 4, 0xc9);
    put32(ctl, 0x38, code_bytes);
    put32(ctl, 0x40, code_bytes);
    put32(ctl, 0x44, code_bytes);
    put16(ctl, 0x56, CG_SHADER_COMPUTE);
    put32(ctl, 0x58, 64), put32(ctl, 0x5c, 1), put32(ctl, 0x60, 1);
}

// Push blocks 0 and 1 of 3 and 5 words (0x10 and 0x20 bytes from 0x10), one uniform entry, two storage entries, then
// handles: 1 texture, 2 separate textures, 3 separate samplers, 1 image
static void layout_counts(uint8_t *ctl) {
    ctl[0xa9] = 3, ctl[0xaa] = 5;
    ctl[0xb1] = 1, ctl[0xb2] = 2, ctl[0xb3] = 1, ctl[0xb4] = 2, ctl[0xb5] = 3, ctl[0xb6] = 1;
}

static void layout_tests(void) {
    uint8_t ctl[CG_SHADER_CONTROL_SIZE];
    make_compute(ctl, 32);
    layout_counts(ctl);
    ctl[0xb0] = 1;   // (block 7: one word, 16 bytes)
    put16(ctl, 0xba, 0xd8);
    CgNvn2C0Layout l;
    cg_nvn2_c0_layout(ctl, &l);
    T_EQ_U64(l.block_at[0], 0x10);
    T_EQ_U64(l.block_at[1], 0x20);
    T_EQ_U64(l.block_at[2], 0x40);
    T_EQ_U64(l.block_at[7], 0x40);
    T_EQ_U64(l.ubo_at, 0x50);
    T_EQ_U64(l.ssbo_at, 0x60);
    T_EQ_U64(l.tex_at, 0x80);
    T_EQ_U64(l.septex_at, 0x88);
    T_EQ_U64(l.samp_at, 0x98);
    T_EQ_U64(l.img_at, 0xb0);
    T_EQ_U64(l.end, 0xb8);
    T_CHECK(!cg_nvn2_c0_layout_agrees(&l));   // (+0xba says 0xd8)
    put16(ctl, 0xba, 0xb8);
    cg_nvn2_c0_layout(ctl, &l);
    T_CHECK(cg_nvn2_c0_layout_agrees(&l));
    make_compute(ctl, 32);   // nothing in c0: +0xba left zero agrees
    cg_nvn2_c0_layout(ctl, &l);
    T_EQ_U64(l.end, CG_NVN2_C0_HEAD);
    T_CHECK(cg_nvn2_c0_layout_agrees(&l));
}

// The storage entry 1 (c0 + 0x70: past push block 1 and the uniform entry) is the address of a buffer the stage stores
// to; with only push block 0 counted it lay past the table and was no buffer
static void storage_entry_test(void) {
    static const uint32_t prog[5][4] = {LDC(2, 0, 0x70, 1), LDC(6, 0, 0x10, 0), STG(2, 6), EXIT_BRA};
    uint8_t ctl[CG_SHADER_CONTROL_SIZE], code[sizeof prog];
    make_compute(ctl, sizeof code);
    layout_counts(ctl);
    memcpy(code, prog, sizeof code);
    const CgShaderCode c = {ctl, code, sizeof code, 0};
    CgShaderResult *r = NULL;
    const CgShaderStatus st = cg_shader_translate(&c, NULL, NULL, 0, &r);
    if (st != CG_SHADER_OK) printf("storage entry: %s\n", cg_shader_reason(r));
    T_EQ_U64(st, CG_SHADER_OK);
    const CgShaderReflection *rf = cg_shader_reflection(r);
    int found = 0;
    for (uint32_t i = 0; rf && i < rf->resource_count; i++) {
        const CgShaderResource *res = &rf->resources[i];
        if (res->kind == CG_SHADER_RES_STORAGE && res->bank == 0 && res->offset == 0x70) found = 1;
    }
    if (!found) printf("storage entry: no storage buffer at c0 + 0x70\n");
    T_CHECK(found);
    cg_shader_free(r);
}

static int has_op(const uint32_t *spv, size_t words, uint32_t opcode) {
    for (size_t at = 5; at < words;) {
        const uint32_t n = spv[at] >> 16;
        if ((spv[at] & 0xffff) == opcode) return 1;
        if (!n) break;
        at += n;
    }
    return 0;
}

// ULDC.64 UR4, c[0][0x20]; LDC R0, cx[UR4][RZ + 4] (0x582); LDC.64 R2, c[0][0x10]; STG [R2.64], R0; EXIT
static void bindless_cbuf_test(void) {
    static const uint32_t prog[6][4] = {
        INSN(0xab9ull | G7 | 4ull << 16 | 0x20ull << 38, 5ull << 9),
        INSN(0x582ull | G7 | 0ull << 16 | 4ull << 24 | 4ull << 38, 255ull | 4ull << 9 | 1ull << 27),
        LDC(2, 0, 0x10, 1), STG(2, 0), EXIT_BRA};
    uint8_t ctl[CG_SHADER_CONTROL_SIZE], code[sizeof prog];
    make_compute(ctl, sizeof code);
    ctl[0xb2] = 1;   // (the storage entry at 0x10)
    memcpy(code, prog, sizeof code);
    const CgShaderCode c = {ctl, code, sizeof code, 0};
    CgShaderResult *r = NULL;
    const CgShaderStatus st = cg_shader_translate(&c, NULL, NULL, 0, &r);
    if (st != CG_SHADER_OK) printf("bindless cbuf: %s\n", cg_shader_reason(r));
    T_EQ_U64(st, CG_SHADER_OK);
    size_t words = 0;
    const uint32_t *spv = cg_shader_spirv(r, &words);
    T_CHECK(spv && has_op(spv, words, 169 /* OpSelect */));
    cg_shader_free(r);
}

// A pixel stage: LDC R0, c[24][0x8]; LDC R1, c[29][0x10]; MOV R2, R3 = 0; EXIT (colour target 0)
static void push_block_test(void) {
    static const uint32_t prog[6][4] = {LDC(0, 24, 0x8, 0), LDC(1, 29, 0x10, 0), LDC(2, 1, 0, 0), LDC(3, 1, 0, 0), EXIT_BRA};
    uint8_t ctl[CG_SHADER_CONTROL_SIZE], code[0x80 + sizeof prog];
    const uint32_t bytes = 0x80 + sizeof prog;
    memset(ctl, 0, sizeof ctl);
    memset(code, 0, 0x80);
    put32(ctl, 0, 0x98761234);
    put32(ctl, 4, 0xc9);
    put32(ctl, 0x38, bytes), put32(ctl, 0x40, bytes), put32(ctl, 0x44, bytes);
    put16(ctl, 0x56, CG_SHADER_FRAGMENT);
    put32(code, 0, 2u | 3u << 5 | 5u << 10);   // (a pixel stage's header: colour target 0 written)
    put32(code, 0x48, 0xf);
    memcpy(code + 0x80, prog, sizeof prog);
    const CgShaderCode c = {ctl, code, bytes, 0};
    CgShaderResult *r = NULL;
    const CgShaderStatus st = cg_shader_translate(&c, NULL, NULL, 0, &r);
    if (st != CG_SHADER_OK) printf("push blocks: %s\n", cg_shader_reason(r));
    T_EQ_U64(st, CG_SHADER_OK);
    const CgShaderReflection *rf = cg_shader_reflection(r);
    T_CHECK(rf && (rf->constant_buffers >> 17 & 1));
    T_EQ_U64(rf ? rf->constant_buffer_sizes[17] : 0, 0x520);   // (block 5 + 0x10, 4 bytes, rounded to 16)
    cg_shader_free(r);
}

int main(void) {
    layout_tests();
    push_block_test();
    storage_entry_test();
    bindless_cbuf_test();
    return T_DONE();
}
