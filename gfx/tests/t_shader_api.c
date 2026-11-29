// SPDX-License-Identifier: GPL-3.0-or-later
// The shader translator's interface on hand-made NVN 2 stages (no game code): a compute stage of EXIT and the closing
// self-branch translates to SPIR-V with its reflection; the keys are stable and the answers part of the variant's;
// a code area shorter than the control section says, or one that ends before the program does, is truncated; a bad
// control section is refused. Then NVN 1 (Maxwell) stages: compute with and without its code header (the same program
// either way), vertex and fragment stages read from their program headers, a header that names no stage refused.
// From C, so the interface is checked to be C.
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

static void put64(uint8_t *p, uint32_t at, uint64_t v) { memcpy(p + at, &v, 8); }

// Maxwell: a bundle of a scheduling word and three instructions: EXIT, the closing self-branch, NOP
static const uint64_t kMaxwellExit[4] = {0x001f8000fc0007e0ull, 0xe30000000007000full, 0xe2400fffff87000full,
                                         0x50b0000000070f00ull};

// An NVN 1 stage: control section (0x880 bytes) and code area. header: the 0x30-byte code header; sph_w0: a graphics
// stage's program header word 0 (0: compute). Returns the area's bytes.
static uint32_t make_nvn1(uint8_t *ctl, uint8_t *area, int header, uint32_t sph_w0) {
    memset(ctl, 0, CG_SHADER_NVN1_CONTROL_SIZE);
    put32(ctl, 0, 0x98761234);
    put32(ctl, 4, 0x12);   // (not NVN 2's version)
    uint32_t at = 0;
    if (header) put32(area, 0, sph_w0 ? 0x12345678 : 0x12345679), at = 0x30;
    if (sph_w0) {
        memset(area + at, 0, 0x50);
        put32(area, at, sph_w0);
        at += 0x50;
    }
    for (int i = 0; i < 4; i++) put64(area, at + 8 * i, kMaxwellExit[i]);
    at += 32;
    put32(ctl, 0x700, at), put32(ctl, 0x704, at);   // (no c1)
    put32(ctl, 0x748, 32), put32(ctl, 0x74c, 2), put32(ctl, 0x750, 1);
    return at;
}

static void nvn1_tests(void) {
    static uint8_t ctl[CG_SHADER_NVN1_CONTROL_SIZE], area[0x100];
    CgShaderResult *r = NULL;
    // compute: with its code header and without (as in GPU memory) the same program
    size_t words[2] = {0, 0};
    for (int header = 0; header < 2; header++) {
        CgShaderCode c = {ctl, area, make_nvn1(ctl, area, header, 0), 0};
        const CgShaderStatus st = cg_shader_translate(&c, NULL, NULL, 0, &r);
        if (st != CG_SHADER_OK) printf("NVN 1 compute (header %d): %s\n", header, cg_shader_reason(r));
        T_EQ_U64(st, CG_SHADER_OK);
        const uint32_t *spv = cg_shader_spirv(r, &words[header]);
        T_CHECK(spv && spv[0] == 0x07230203);
        const CgShaderReflection *rf = cg_shader_reflection(r);
        T_CHECK(rf && rf->stage == CG_SHADER_COMPUTE && rf->workgroup[0] == 32 && rf->workgroup[1] == 2);
        T_CHECK(rf && rf->native_bytes > 0 && rf->native_bytes <= 32);
        cg_shader_free(r);
    }
    T_CHECK(words[0] && words[0] == words[1]);
    {
        CgShaderCode no_code = {ctl, NULL, 0, 0};
        T_CHECK(cg_shader_stage(&no_code) == -1);   // (NVN 1: the stage is in the code)
    }
    // graphics: the stage from the program header (type 1 VTG version 3; shader type 1 vertex, 5 fragment with type 2)
    static const struct { uint32_t w0; CgShaderStage stage; } g[] = {{0x0461, CG_SHADER_VERTEX},
                                                                      {0x0061, CG_SHADER_VERTEX},
                                                                      {0x1462, CG_SHADER_FRAGMENT}};
    for (size_t i = 0; i < sizeof g / sizeof g[0]; i++) {
        CgShaderCode c = {ctl, area, make_nvn1(ctl, area, 1, g[i].w0), 0};
        uint8_t key[32];
        T_CHECK(cg_shader_key(&c, key));
        T_EQ_U64(cg_shader_stage(&c), g[i].stage);
        const CgShaderStatus st = cg_shader_translate(&c, NULL, NULL, 0, &r);
        if (st != CG_SHADER_OK) printf("NVN 1 stage %#x: %s\n", g[i].w0, cg_shader_reason(r));
        T_EQ_U64(st, CG_SHADER_OK);
        const CgShaderReflection *rf = cg_shader_reflection(r);
        T_CHECK(rf && rf->stage == g[i].stage && !memcmp(rf->key, key, 32));
        cg_shader_free(r);
    }
    // a program header that names no stage
    CgShaderCode c = {ctl, area, make_nvn1(ctl, area, 1, 0x3c61), 0};
    T_EQ_U64(cg_shader_translate(&c, NULL, NULL, 0, &r), CG_SHADER_FORMAT);
    cg_shader_free(r);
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
    nvn1_tests();
    return T_DONE();
}
