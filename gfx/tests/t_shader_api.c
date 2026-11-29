// SPDX-License-Identifier: GPL-3.0-or-later
// The shader translator's interface on hand-made NVN 2 stages (no game code): a compute stage of EXIT and the closing
// self-branch translates to SPIR-V with its reflection; the keys are stable and the answers part of the variant's;
// a code area shorter than the control section says, or one that ends before the program does, is truncated; a bad
// control section is refused. From C, so the interface is checked to be C.
#include <string.h>

#include "t.h"
#include "cradlegfx/shader.h"

static void put32(uint8_t *p, uint32_t at, uint32_t v) { memcpy(p + at, &v, 4); }
static void put16(uint8_t *p, uint32_t at, uint16_t v) { memcpy(p + at, &v, 2); }

// A compute stage: its control section and code (16-byte Ampere instructions)
static void make_compute(uint8_t ctl[CG_SHADER_CONTROL_SIZE], const uint32_t (*insns)[4], uint32_t n, uint8_t *code) {
    memset(ctl, 0, CG_SHADER_CONTROL_SIZE);
    put32(ctl, 0, 0x98761234);
    put32(ctl, 4, 0xc9);
    put32(ctl, 0x38, n * 16);   // code bytes
    put32(ctl, 0x40, n * 16);   // c1: none, so it starts and ends at the code's end
    put32(ctl, 0x44, n * 16);
    put16(ctl, 0x56, CG_SHADER_COMPUTE);
    put32(ctl, 0x58, 64), put32(ctl, 0x5c, 1), put32(ctl, 0x60, 1);   // workgroup 64 x 1 x 1
    memcpy(code, insns, n * 16);
}

int main(void) {
    // EXIT, then BRA to itself: how the compiler ends every program
    static const uint32_t exit_bra[2][4] = {{0x0000794d, 0x00000000, 0x03800000, 0x000fea00},
                                            {0x00007947, 0xfffffff0, 0x0383ffff, 0x000fc000}};
    static const uint32_t nop_only[1][4] = {{0x00007918, 0x00000000, 0x00000000, 0x000fc000}};
    uint8_t ctl[CG_SHADER_CONTROL_SIZE], code[64];
    make_compute(ctl, exit_bra, 2, code);
    CgShaderCode c = {ctl, code, 32, 0};

    uint8_t key[32], key2[32];
    T_CHECK(cg_shader_key(&c, key));
    T_CHECK(cg_shader_key(&c, key2) && !memcmp(key, key2, 32));

    CgShaderResult *r = NULL;
    const CgShaderStatus st = cg_shader_translate(&c, NULL, NULL, 0, &r);
    if (st != CG_SHADER_OK) printf("reason: %s\n", cg_shader_reason(r));
    T_EQ_U64(st, CG_SHADER_OK);
    size_t words = 0;
    const uint32_t *spv = cg_shader_spirv(r, &words);
    T_CHECK(spv && words > 5 && spv[0] == 0x07230203);
    const CgShaderReflection *rf = cg_shader_reflection(r);
    T_CHECK(rf != NULL);
    if (rf) {
        T_EQ_U64(rf->stage, CG_SHADER_COMPUTE);
        T_EQ_U64(rf->workgroup[0], 64);
        T_CHECK(!memcmp(rf->key, key, 32));
        T_EQ_U64(rf->native_bytes, 16);   // (the EXIT: the closing self-branch is the end marker, not code)
    }
    cg_shader_free(r);

    // the variant key: the base is stable, answers and stage info change it, their order does not
    uint8_t base[32], base2[32], v1[32], v2[32], vi[32];
    cg_shader_variant_key(key, NULL, NULL, 0, base);
    CgShaderStageInfo zero;
    memset(&zero, 0, sizeof zero);
    cg_shader_variant_key(key, &zero, NULL, 0, base2);
    T_CHECK(!memcmp(base, base2, 32));
    const CgShaderAnswer a[2] = {{CG_SHADER_Q_TEXTURE_TYPE, 0, 0, 0x30, CG_SHADER_TEX_3D},
                                 {CG_SHADER_Q_TEXTURE_INTEGER, 0, 0, 0x38, 1}};
    const CgShaderAnswer b[2] = {a[1], a[0]};
    cg_shader_variant_key(key, NULL, a, 2, v1);
    cg_shader_variant_key(key, NULL, b, 2, v2);
    T_CHECK(!memcmp(v1, v2, 32) && memcmp(v1, base, 32));
    CgShaderStageInfo info = zero;
    info.color_types[0] = CG_SHADER_TYPE_UINT;
    cg_shader_variant_key(key, &info, NULL, 0, vi);
    T_CHECK(memcmp(vi, base, 32) != 0);

    // a code area shorter than the control section says
    c.code_size = 16;
    T_EQ_U64(cg_shader_translate(&c, NULL, NULL, 0, &r), CG_SHADER_TRUNCATED);
    T_CHECK(cg_shader_spirv(r, &words) == NULL && words == 0);
    cg_shader_free(r);
    T_CHECK(!cg_shader_key(&c, key2));

    // code that ends before the program does: no EXIT in it
    make_compute(ctl, nop_only, 1, code);
    c.code_size = 16;
    T_EQ_U64(cg_shader_translate(&c, NULL, NULL, 0, &r), CG_SHADER_TRUNCATED);
    cg_shader_free(r);

    // not a control section; no result pointer
    make_compute(ctl, exit_bra, 2, code);
    c.code_size = 32;
    put32(ctl, 0, 0x12345678);
    T_EQ_U64(cg_shader_translate(&c, NULL, NULL, 0, &r), CG_SHADER_FORMAT);
    T_CHECK(cg_shader_reflection(r) == NULL);
    cg_shader_free(r);
    T_EQ_U64(cg_shader_translate(&c, NULL, NULL, 0, NULL), CG_SHADER_INVALID);
    T_CHECK(!strcmp(cg_shader_status_name(CG_SHADER_TRUNCATED), "truncated"));
    return T_DONE();
}
