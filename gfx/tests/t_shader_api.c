// SPDX-License-Identifier: GPL-3.0-or-later
// The shader translator's interface on hand-made NVN 2 stages (no game code): a compute stage of EXIT and the closing
// self-branch translates to SPIR-V with its reflection; the keys are stable and the answers part of the variant's;
// a code area shorter than the control section says, or one that ends before the program does, is truncated; a bad
// control section is refused. Hand-assembled Ampere instructions translate to the SPIR-V they need. Then NVN 1 (Maxwell) stages: compute with and without its code header (the same program
// either way), vertex and fragment stages read from their program headers, a header that names no stage refused.
// From C, so the interface is checked to be C.
#include <stdlib.h>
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

// An instruction as four words, low first: lo and hi as Ampere's two 64-bit halves
#define INSN(lo, hi) {(uint32_t)(lo), (uint32_t)((lo) >> 32), (uint32_t)(hi), (uint32_t)((hi) >> 32)}
#define G7 (7ull << 12)

static unsigned count_op(const uint32_t *spv, size_t words, uint32_t opcode) {
    unsigned count = 0;
    for (size_t at = 5; at < words;) {
        const uint32_t n = spv[at] >> 16;
        if ((spv[at] & 0xffff) == opcode) ++count;
        if (!n) break;
        at += n;
    }
    return count;
}

static void dump_spv(const char *name, const uint32_t *spv, size_t words) {
    const char *dir = getenv("CG_TEST_SPV_DIR");
    if (dir && spv) {
        char path[512];
        snprintf(path, sizeof path, "%s/%s.spv", dir, name);
        FILE *f = fopen(path, "wb");
        if (f) {
            fwrite(spv, 4, words, f);
            fclose(f);
        }
    }
}

// Translates a compute stage of n instructions (16 bytes of shared memory) and checks that it gives SPIR-V with the
// opcode; returns the reflection's first resource flags of a texture or image, or -1
static int translate_has(const char *what, const uint32_t (*insns)[4], uint32_t n, uint32_t opcode) {
    uint8_t ctl[CG_SHADER_CONTROL_SIZE], code[256];
    make_compute(ctl, insns, n, code);
    put32(ctl, 0x64, 16);
    CgShaderCode c = {ctl, code, n * 16, 0};
    CgShaderResult *r = NULL;
    const CgShaderStatus st = cg_shader_translate(&c, NULL, NULL, 0, &r);
    if (st != CG_SHADER_OK) printf("%s: %s\n", what, cg_shader_reason(r));
    T_EQ_U64(st, CG_SHADER_OK);
    size_t words = 0;
    const uint32_t *spv = cg_shader_spirv(r, &words);
    const int found = spv && count_op(spv, words, opcode) != 0;
    if (!found) printf("%s: no SPIR-V opcode %u\n", what, opcode);
    T_CHECK(found);
    dump_spv(what, spv, words);
    int flags = -1;
    const CgShaderReflection *rf = cg_shader_reflection(r);
    for (uint32_t i = 0; rf && i < rf->resource_count && flags < 0; i++)
        if (rf->resources[i].kind == CG_SHADER_RES_TEXTURE || rf->resources[i].kind == CG_SHADER_RES_IMAGE)
            flags = rf->resources[i].flags;
    cg_shader_free(r);
    return flags;
}

static void check_compute_op(const char *name, const CgShaderCode *code, const CgShaderStageInfo *info,
                             uint32_t opcode, unsigned expected) {
    CgShaderResult *r = NULL;
    const CgShaderStatus status = cg_shader_translate(code, info, NULL, 0, &r);
    if (status != CG_SHADER_OK) printf("%s: %s\n", name, cg_shader_reason(r));
    T_EQ_U64(status, CG_SHADER_OK);
    size_t words = 0;
    const uint32_t *spv = cg_shader_spirv(r, &words);
    const unsigned actual = spv ? count_op(spv, words, opcode) : 0;
    if (actual != expected) printf("%s: expected %u of SPIR-V opcode %u, got %u\n", name, expected, opcode, actual);
    T_EQ_U64(actual, expected);
    dump_spv(name, spv, words);
    cg_shader_free(r);
}

static void check_guard_rewrite(const char *name, const uint32_t (*insns)[4], uint32_t n) {
    uint8_t ctl[CG_SHADER_CONTROL_SIZE], code[256];
    make_compute(ctl, insns, n, code);
    put32(ctl, 0x64, 16);
    const CgShaderCode input = {ctl, code, n * 16, 0};
    check_compute_op(name, &input, NULL, 250 /* OpBranchConditional */, 2);
}

#define SASS_EXIT INSN(0x94dull | G7, 7ull << 23)
#define SASS_END {0x00007947, 0xfffffff0, 0x0383ffff, 0x000fc000}
#define SASS_TID INSN(0x919ull | G7, 33ull << 8)
#define SASS_PNE(p, r) INSN(0x20cull | G7 | (r) << 24 | 255ull << 32, \
                            5ull << 12 | (p) << 17 | 7ull << 20 | 7ull << 23)
#define SASS_STS(guard, data, offset) INSN(0x388ull | (guard) << 12 | 255ull << 24 | (data) << 32 | (offset) << 40, 4ull << 9)

static void shared_load_barrier_tests(void) {
    for (unsigned neighbor = 0; neighbor < 2; ++neighbor) {
        // Address each lane's own word, or the next lane's word for the dependent case.
        const uint32_t insns[][4] = {
            SASS_TID,
            INSN(0x210ull | G7, 255ull | 7ull << 17 | 7ull << 20),
            INSN(0x210ull | G7, 255ull | 7ull << 17 | 7ull << 20),
            INSN(0x388ull | G7, 4ull << 9),
            INSN(0x984ull | G7 | 2ull << 16 | (4ull * neighbor) << 40, 4ull << 9),
            INSN(0x388ull | G7 | 2ull << 32 | 256ull << 40, 4ull << 9),
            SASS_EXIT, SASS_END,
        };
        uint8_t ctl[CG_SHADER_CONTROL_SIZE], code[sizeof insns];
        make_compute(ctl, insns, sizeof insns / sizeof insns[0], code);
        put32(ctl, 0x64, 512);
        const CgShaderCode input = {ctl, code, sizeof code, 0};
        check_compute_op(neighbor ? "shared_cross_lane" : "shared_lane_private", &input, NULL,
                         224 /* OpControlBarrier */, neighbor);
    }
}

static void control_predicate_tests(void) {
    // P0 and P1 depend on different inputs. A returning CALL executes its store only with both predicates true.
    static const uint32_t call[][4] = {
        SASS_TID, SASS_PNE(0ull, 0ull),
        INSN(0x919ull | G7 | 1ull << 16, 37ull << 8), SASS_PNE(1ull, 1ull),
        INSN(0x944ull | 32ull << 32, 1ull << 23 | 1ull << 22),
        SASS_STS(7ull, 0ull, 0ull), SASS_EXIT,
        SASS_STS(7ull, 0ull, 4ull), INSN(0x950ull | G7, 7ull << 23), SASS_END,
    };
    translate_has("call_guard_and_condition", call, sizeof call / sizeof call[0], 167 /* OpLogicalAnd */);

    // BRX and BRXU have a fallthrough store and a separate jump table target. Both require P0 && P1.
    static const uint32_t brx[][4] = {
        SASS_TID, SASS_PNE(0ull, 0ull),
        INSN(0x919ull | G7 | 1ull << 16, 37ull << 8), SASS_PNE(1ull, 1ull),
        INSN(0xb82ull | G7 | 2ull << 16 | 255ull << 24 | 1ull << 54, 4ull << 9),
        INSN(0x949ull | 2ull << 24, 1ull << 23),
        SASS_STS(7ull, 0ull, 0ull), SASS_EXIT, SASS_STS(7ull, 0ull, 4ull), SASS_EXIT, SASS_END,
    };
    uint8_t ctl[CG_SHADER_CONTROL_SIZE], code[sizeof brx + 4];
    CgShaderCode input = {ctl, code, sizeof code, 0};
    make_compute(ctl, brx, sizeof brx / sizeof brx[0], code);
    put32(ctl, 0x44, sizeof code);
    put32(ctl, 0x64, 16);
    put32(code, sizeof brx, 32);
    check_compute_op("brx_guard_and_condition", &input, NULL, 167 /* OpLogicalAnd */, 1);
    static const uint32_t uldc[] = INSN(0xabbull | G7 | 2ull << 16 | 63ull << 24 | 1ull << 54, 4ull << 9);
    static const uint32_t brxu[] = INSN(0x958ull | 2ull << 24, 1ull << 23 | 1ull << 27);
    memcpy(code + 4 * 16, uldc, sizeof uldc);
    memcpy(code + 5 * 16, brxu, sizeof brxu);
    check_compute_op("brxu_guard_and_condition", &input, NULL, 167 /* OpLogicalAnd */, 1);
}

static void predicate_rewrite_tests(void) {
    // P1 is live at the first guarded instruction. The transfer may clear it, so the store needs a fresh test.
    static const uint32_t lane_cbuf[][4] = {
        SASS_TID, SASS_PNE(1ull, 0ull),
        INSN(0xa04ull | 1ull << 12 | 255ull << 24, 0ull),
        SASS_STS(1ull, 0ull, 0ull), SASS_EXIT, SASS_END,
    };
    check_guard_rewrite("r2p_cbuf_rewrites_guard", lane_cbuf, sizeof lane_cbuf / sizeof lane_cbuf[0]);
    static const uint32_t lane_ureg[][4] = {
        INSN(0x882ull | G7 | 2ull << 32, 0ull), SASS_TID, SASS_PNE(1ull, 0ull),
        INSN(0xc04ull | 1ull << 12 | 255ull << 24, 0ull),
        SASS_STS(1ull, 0ull, 0ull), SASS_EXIT, SASS_END,
    };
    check_guard_rewrite("r2p_ureg_rewrites_guard", lane_ureg, sizeof lane_ureg / sizeof lane_ureg[0]);

    // Set UP1 from the workgroup ID. Clearing it must skip the following @UP1 UMOV.
    uint32_t uniform[][4] = {
        INSN(0x9c3ull | G7 | 1ull << 16, 37ull << 8),
        INSN(0x882ull | G7 | 3ull << 16 | 2ull << 32, 0ull),
        INSN(0x884ull | G7 | 1ull << 24 | 2ull << 32, 0ull),
        INSN(0x884ull | 1ull << 12 | 63ull << 24 | 2ull << 32, 0ull),
        INSN(0x882ull | 1ull << 12 | 2ull << 16 | 1ull << 32, 0ull),
        INSN(0xc02ull | G7 | 2ull << 32, 0ull),
        SASS_STS(7ull, 0ull, 0ull), SASS_EXIT, SASS_END,
    };
    check_guard_rewrite("ur2up_imm_rewrites_guard", uniform, sizeof uniform / sizeof uniform[0]);
    static const uint32_t ur2up_reg[] = INSN(0xc84ull | 1ull << 12 | 63ull << 24 | 3ull << 32, 0ull);
    memcpy(uniform[3], ur2up_reg, sizeof ur2up_reg);
    check_guard_rewrite("ur2up_reg_rewrites_guard", uniform, sizeof uniform / sizeof uniform[0]);
}

static void local_load_tests(void) {
    // Runtime byte offset, with a window of only one word for a two-word load.
    static const uint32_t ldl[][4] = {
        SASS_TID, INSN(0x983ull | G7 | 2ull << 16, 5ull << 9),
        SASS_STS(7ull, 2ull, 0ull), SASS_STS(7ull, 3ull, 4ull), SASS_EXIT, SASS_END,
    };
    uint8_t ctl[CG_SHADER_CONTROL_SIZE], code[sizeof ldl];
    make_compute(ctl, ldl, sizeof ldl / sizeof ldl[0], code);
    put32(ctl, 0x50, 4 * 32);
    put32(ctl, 0x64, 16);
    put32(ctl, 0x68, 4);
    CgShaderCode input = {ctl, code, sizeof code, 0};
    check_compute_op("ampere_ldl_bounds", &input, NULL, 245 /* OpPhi */, 1);

    // Maxwell S2R R0, SR_TID.X; LDL.32 R2, [R0]; STS.32 [RZ], R2; EXIT.
    uint8_t old_ctl[CG_SHADER_NVN1_CONTROL_SIZE], area[64];
    make_nvn1(old_ctl, area, 0, 0);
    put32(old_ctl, 0x700, sizeof area);
    put32(old_ctl, 0x704, sizeof area);
    put32(old_ctl, 0x754, 16);
    put64(area, 8, 0xf0c8000002170000ull);
    put64(area, 16, 0xef44000000070002ull);
    put64(area, 24, 0xef5c00000007ff02ull);
    put64(area, 32, kMaxwellExit[0]);
    put64(area, 40, kMaxwellExit[1]);
    put64(area, 48, kMaxwellExit[2]);
    put64(area, 56, kMaxwellExit[3]);
    CgShaderCode old_input = {old_ctl, area, sizeof area, 0};
    CgShaderStageInfo old_info = {0};
    old_info.local_memory = 4;
    check_compute_op("maxwell_ldl_bounds", &old_input, &old_info, 245 /* OpPhi */, 1);
}

#undef SASS_EXIT
#undef SASS_END
#undef SASS_TID
#undef SASS_PNE
#undef SASS_STS

// A graphics stage: its control section and code area (the 0x80-byte program header, then the instructions). The
// header: VTG or PS (sph_type 1 / 2), the shader type, and for a pixel stage generic 0 read perspective (and w),
// colour target 0 written; for the others every generic in and out and the position (read after the vertex stage),
// 3 vertices a patch
static uint32_t make_graphics(uint8_t ctl[CG_SHADER_CONTROL_SIZE], CgShaderStage stage, const uint32_t (*insns)[4],
                              uint32_t n, uint8_t *code) {
    memset(ctl, 0, CG_SHADER_CONTROL_SIZE);
    memset(code, 0, 0x80);
    const uint32_t bytes = 0x80 + n * 16;
    put32(ctl, 0, 0x98761234);
    put32(ctl, 4, 0xc9);
    put32(ctl, 0x38, bytes);
    put32(ctl, 0x40, bytes);
    put32(ctl, 0x44, bytes);
    put16(ctl, 0x56, (uint16_t)stage);
    static const uint32_t kType[] = {1, 5, 4, 2, 3};   // (Eden's shader types: vertex, pixel, geometry, TCS, TES)
    put32(code, 0, (stage == CG_SHADER_FRAGMENT ? 2u : 1u) | 3u << 5 | kType[stage] << 10);
    if (stage == CG_SHADER_FRAGMENT) {
        code[0x17] = 0x80;          // (imap: position w)
        code[0x18] = 0xaa;          // (generic 0: perspective)
        put32(code, 0x48, 0xf);     // (omap: colour target 0)
    } else {
        code[0xb] = 3;                    // (threads per input primitive: a control stage's output vertices)
        code[0x17] = stage == CG_SHADER_VERTEX ? 0 : 0xf0;   // (imap: the position, a later stage's)
        memset(code + 0x18, 0xff, 16);    // (imap: the generics)
        code[0x35] = 0xf0;                // (omap: the position)
        memset(code + 0x36, 0xff, 16);    // (omap: the generics)
    }
    memcpy(code + 0x80, insns, n * 16);
    return bytes;
}

// Translates a graphics stage and checks that its SPIR-V has the opcode (and, for OpExtInst, the GLSL instruction
// ext; for OpDecorate, the decoration ext); CG_TEST_SPV_DIR=<dir> writes the SPIR-V there as <what>.spv (for spirv-val)
static void translate_stage_has(const char *what, CgShaderStage stage, const uint32_t (*insns)[4], uint32_t n,
                                uint32_t opcode, uint32_t ext) {
    uint8_t ctl[CG_SHADER_CONTROL_SIZE], code[0x80 + 256];
    const uint32_t bytes = make_graphics(ctl, stage, insns, n, code);
    CgShaderCode c = {ctl, code, bytes, 0};
    CgShaderResult *r = NULL;
    const CgShaderStatus st = cg_shader_translate(&c, NULL, NULL, 0, &r);
    if (st != CG_SHADER_OK) printf("%s: %s\n", what, cg_shader_reason(r));
    T_EQ_U64(st, CG_SHADER_OK);
    size_t words = 0;
    const uint32_t *spv = cg_shader_spirv(r, &words);
    int found = 0;
    for (size_t at = 5; spv && at < words && !found;) {
        const uint32_t len = spv[at] >> 16;
        if ((spv[at] & 0xffff) == opcode && (opcode != 12 || (len > 4 && spv[at + 4] == ext)) &&
            (opcode != 71 || (len > 2 && spv[at + 2] == ext)))
            found = 1;
        if (!len) break;
        at += len;
    }
    if (!found) printf("%s: no SPIR-V opcode %u (%u)\n", what, opcode, ext);
    T_CHECK(found);
    dump_spv(what, spv, words);
    cg_shader_free(r);
}

// The instructions the native front end took on after its first version, translated (their results on a GPU are
// t_gpu_ampere_orin's, with the Orin pack and ampere_extra_pack.py's): TXQ's sample count, SUATOM.CAS, a RED.F16x2
// on a global address no storage buffer is found for (the run-time search's compare-exchange loop), ATOMS.CAS
static void ampere_tests(void) {
    // TXQ R0, c[2][0x28], the type query (62-63 = 1), z (the sample count); STS [RZ], R0; EXIT; BRA self
    static const uint32_t txq[4][4] = {
        INSN(0xb6full | G7 | 255ull << 24 | (0x28ull / 4) << 40 | 2ull << 54 | 1ull << 62, 0xffull | 4ull << 8),
        INSN(0x388ull | G7 | 255ull << 24 | 0ull << 32, 4ull << 9),
        INSN(0x94dull | G7, 7ull << 23),
        {0x00007947, 0xfffffff0, 0x0383ffff, 0x000fc000}};
    const int flags = translate_has("TXQ sample count", txq, 4, 107 /* OpImageQuerySamples */);
    T_CHECK(flags >= 0 && (flags & CG_SHADER_RES_MULTISAMPLE));
    // SUATOM.CAS R0, [RZ], R4 (expected), R5 (new), c[2][0x30] (1D); STS [RZ], R0
    static const uint32_t suatom[4][4] = {
        INSN(0x595ull | G7 | 255ull << 24 | 4ull << 32 | (0x30ull / 4) << 40 | 2ull << 54, 7ull << 17),
        INSN(0x388ull | G7 | 255ull << 24 | 0ull << 32, 4ull << 9),
        INSN(0x94dull | G7, 7ull << 23),
        {0x00007947, 0xfffffff0, 0x0383ffff, 0x000fc000}};
    translate_has("SUATOM.CAS", suatom, 4, 230 /* OpAtomicCompareExchange */);
    // LDS R2, [RZ]; LDS R3, [RZ + 4]; RED.E.ADD.F16x2 [R2.64], R4; EXIT: an address from memory, no buffer tracked
    static const uint32_t red[5][4] = {
        INSN(0x984ull | G7 | 2ull << 16 | 255ull << 24, 4ull << 9),
        INSN(0x984ull | G7 | 3ull << 16 | 255ull << 24 | 4ull << 40, 4ull << 9),
        INSN(0x98eull | G7 | 2ull << 24 | 4ull << 32, 1ull << 8 | 4ull << 9),
        INSN(0x94dull | G7, 7ull << 23),
        {0x00007947, 0xfffffff0, 0x0383ffff, 0x000fc000}};
    translate_has("RED.F16x2 on a global address", red, 5, 230);
    // ATOMS.CAS R0, [RZ], R4, R5; STS [RZ + 4], R0
    static const uint32_t atoms[4][4] = {
        INSN(0x38dull | G7 | 255ull << 24 | 4ull << 32, 5ull),
        INSN(0x388ull | G7 | 255ull << 24 | 0ull << 32 | 4ull << 40, 4ull << 9),
        INSN(0x94dull | G7, 7ull << 23),
        {0x00007947, 0xfffffff0, 0x0383ffff, 0x000fc000}};
    translate_has("ATOMS.CAS", atoms, 4, 230);
    // ULDC UR4, c[2][0x30]; SULD.P.1D R0, [RZ], UR4 (the uniform register form 0xf97, channel R); SUST.P.1D [RZ], R0,
    // UR4 with the mask R and B (0xf9b: a mask with a gap, the texel read and written back); EXIT
    static const uint32_t sur[5][4] = {
        INSN(0xab9ull | G7 | 4ull << 16 | 0x30ull << 38 | 2ull << 54, 4ull << 9),
        INSN(0xf97ull | G7 | 0ull << 16 | 255ull << 24 | 4ull << 40, 1ull << 8 | 7ull << 17),
        INSN(0xf9bull | G7 | 255ull << 24 | 0ull << 32 | 4ull << 40, 5ull << 8),
        INSN(0x94dull | G7, 7ull << 23),
        {0x00007947, 0xfffffff0, 0x0383ffff, 0x000fc000}};
    translate_has("suld_sust_uniform", sur, 5, 98 /* OpImageRead */);
    // LDS R0, [RZ]; ISETP.NE P0, R0, RZ; IADD3 R1, RZ, 1, RZ; @P0 SUATOM.D.1D.INC R1, [RZ], R0, c[2][0x30] (operation
    // 3 at 87-90; the wrapping increment, a compare-exchange loop inside the guarded block whose R1 a phi merges);
    // STS [RZ], R1; RED.E.DEC on an address from shared memory (the global fallback's loop); EXIT
    static const uint32_t wrap[10][4] = {
        INSN(0x984ull | G7 | 0ull << 16 | 255ull << 24, 4ull << 9),
        INSN(0x20cull | G7 | 0ull << 24 | 255ull << 32, 5ull << 12 | 7ull << 17 | 7ull << 20 | 7ull << 23),
        INSN(0x810ull | G7 | 1ull << 16 | 255ull << 24 | 1ull << 32, 255ull | 7ull << 17 | 7ull << 20 | 0xfull << 23),
        INSN(0x593ull | 0ull << 12 | 1ull << 16 | 255ull << 24 | 0ull << 32 | (0x30ull / 4) << 40 | 2ull << 54,
             7ull << 17 | 3ull << 23),
        INSN(0x388ull | G7 | 255ull << 24 | 1ull << 32, 4ull << 9),
        INSN(0x984ull | G7 | 2ull << 16 | 255ull << 24 | 4ull << 40, 4ull << 9),
        INSN(0x984ull | G7 | 3ull << 16 | 255ull << 24 | 8ull << 40, 4ull << 9),
        INSN(0x98eull | G7 | 2ull << 24 | 0ull << 32, 1ull << 8 | 4ull << 23),
        INSN(0x94dull | G7, 7ull << 23),
        {0x00007947, 0xfffffff0, 0x0383ffff, 0x000fc000}};
    translate_has("atomic_wrap_loops", wrap, 10, 246 /* OpLoopMerge */);
    // S2R R0, SR_TID.X; ISETP.NE P0, R0, RZ; LDG.32 R2, [RZ], !P0; STS [RZ], R2; EXIT.
    // The merge takes zero or the loaded word. A select after an unconditional load has no phi.
    static const uint32_t predicated_ldg[6][4] = {
        INSN(0x919ull | G7, 33ull << 8),
        INSN(0x20cull | G7 | 255ull << 32, 5ull << 12 | 7ull << 20 | 7ull << 23),
        INSN(0x981ull | G7 | 2ull << 16 | 255ull << 24 | 63ull << 32, 15ull | 4ull << 9),
        INSN(0x388ull | G7 | 255ull << 24 | 2ull << 32, 4ull << 9),
        INSN(0x94dull | G7, 7ull << 23),
        {0x00007947, 0xfffffff0, 0x0383ffff, 0x000fc000}};
    translate_has("predicated_ldg", predicated_ldg, 6, 245 /* OpPhi */);
    uint32_t predicated_ldg_register[6][4];
    memcpy(predicated_ldg_register, predicated_ldg, sizeof predicated_ldg_register);
    predicated_ldg_register[2][0] = (predicated_ldg_register[2][0] & ~0xfffu) | 0x381;
    predicated_ldg_register[2][1] = 0;
    predicated_ldg_register[2][2] |= 7u << 17;  // PT as the predicate destination
    translate_has("predicated_ldg_register", predicated_ldg_register, 6, 245 /* OpPhi */);


    // IPA.PASS.OFFSET R0, a[0x80], R4 (generic 0's x at the offset R4: 76-77 = 2), the same with an immediate offset
    // (0x926), then EXIT: R0 is colour target 0's red, GLSL's InterpolateAtOffset (78) of the generic
    static const uint32_t ipa_off[3][4] = {
        INSN(0x326ull | G7 | 0ull << 16 | 255ull << 24 | 4ull << 32, (0x80ull / 4) | 2ull << 12),
        INSN(0x94dull | G7, 7ull << 23),
        {0x00007947, 0xfffffff0, 0x0383ffff, 0x000fc000}};
    translate_stage_has("ipa_offset", CG_SHADER_FRAGMENT, ipa_off, 3, 12 /* OpExtInst */, 78);
    static const uint32_t ipa_imm[3][4] = {
        INSN(0x926ull | G7 | 0ull << 16 | 255ull << 24 | 0x08000800ull << 32, (0x80ull / 4) | 2ull << 12),
        INSN(0x94dull | G7, 7ull << 23),
        {0x00007947, 0xfffffff0, 0x0383ffff, 0x000fc000}};
    translate_stage_has("ipa_offset_imm", CG_SHADER_FRAGMENT, ipa_imm, 3, 12, 78);
    // A tessellation control stage: S2R R4, SR_INVOCATION_ID (17); ALD.O R0, a[0x80], R4 (its own output, 79);
    // AST a[0x84], R0, R4; EXIT: a load from the output array (OpLoad of the output variable: checked by spirv-val)
    static const uint32_t ald_o[5][4] = {
        INSN(0x919ull | G7 | 4ull << 16, 17ull << 8),
        INSN(0x321ull | G7 | 0ull << 16 | 255ull << 24 | 4ull << 32 | 0x80ull << 40, 1ull << 15),
        INSN(0x322ull | G7 | 255ull << 24 | 0ull << 32 | 0x84ull << 40, 4ull),
        INSN(0x94dull | G7, 7ull << 23),
        {0x00007947, 0xfffffff0, 0x0383ffff, 0x000fc000}};
    translate_stage_has("ald_output", CG_SHADER_TESS_CONTROL, ald_o, 5, 61 /* OpLoad */, 0);
    // A vertex stage: UMOV UR4, 0x80; ALD R0, a[UR4], RZ (0x521); AST a[UR4 + 0x10], R0 (0x522); EXIT: the indexed
    // attribute functions
    static const uint32_t ald_ur[5][4] = {
        INSN(0x882ull | G7 | 4ull << 16 | 0x80ull << 32, 0ull),
        INSN(0x521ull | G7 | 0ull << 16 | 4ull << 24 | 255ull << 32, 0ull),
        INSN(0x522ull | G7 | 4ull << 24 | 0ull << 32 | 0x10ull << 40, 255ull),
        INSN(0x94dull | G7, 7ull << 23),
        {0x00007947, 0xfffffff0, 0x0383ffff, 0x000fc000}};
    translate_stage_has("ald_ast_uniform", CG_SHADER_VERTEX, ald_ur, 5, 57 /* OpFunctionCall */, 0);
    // A pixel stage whose first instruction is guarded: @P0 KILL; EXIT (entered through a NOP in the header's last
    // word; 55 of the games' pixel programs start so)
    static const uint32_t guarded_first[3][4] = {
        INSN(0x95bull | 0ull << 12, 7ull << 23),
        INSN(0x94dull | G7, 7ull << 23),
        {0x00007947, 0xfffffff0, 0x0383ffff, 0x000fc000}};
    translate_stage_has("guarded_first", CG_SHADER_FRAGMENT, guarded_first, 3, 253 /* OpReturn */, 0);
    // LDTRAM.AB R4, a[0x80] (generic 0's x: vertex 0's to R4, vertex 1's to R5); LDTRAM.C R6, a[0x80] (vertex 2's);
    // FADD R0, R4, R5; FADD R0, R0, R6; EXIT: the generic as a PerVertexKHR (5285) input, nxnative's Ryujinx and NAK's
    // reading (the host has fragment_barycentric: main)
    static const uint32_t ldtram[6][4] = {
        INSN(0x3adull | G7 | 4ull << 16 | 63ull << 24, 0x80ull / 4),
        INSN(0x3adull | G7 | 6ull << 16 | 63ull << 24, 0x80ull / 4 | 1ull << 8),
        INSN(0x221ull | G7 | 0ull << 16 | 4ull << 24 | 5ull << 32, 0ull),
        INSN(0x221ull | G7 | 0ull << 16 | 0ull << 24 | 6ull << 32, 0ull),
        INSN(0x94dull | G7, 7ull << 23),
        {0x00007947, 0xfffffff0, 0x0383ffff, 0x000fc000}};
    translate_stage_has("ldtram", CG_SHADER_FRAGMENT, ldtram, 6, 71 /* OpDecorate */, 5285 /* PerVertexKHR */);
}

// TXQ of a handle the program also stores through as a 3D image (Unreal's RWTexture3D.GetDimensions in
// FMoveWholeIndirectionTextureCS): the query reads the descriptor as the 3D image it is, not as the 2D texture an
// unanswered type question gives (whose depth, 1, made the compute write only slice 0)
static void txq_of_image_test(void) {
    // TXQ R0, c[2][0x30] (dimensions, xyz, Rc RZ); SUST.P.3D [R4], R0, c[2][0x30] (RGBA); STS [RZ], R2; EXIT; BRA self
    static const uint32_t insns[5][4] = {
        INSN(0xb6full | G7 | 0ull << 16 | 255ull << 24 | (0x30ull / 4) << 40 | 2ull << 54, 0xffull | 7ull << 8),
        INSN(0xb9bull | G7 | 4ull << 24 | 0ull << 32 | (0x30ull / 4) << 40 | 2ull << 54 | 5ull << 61, 0xfull << 8),
        INSN(0x388ull | G7 | 255ull << 24 | 2ull << 32, 4ull << 9),
        INSN(0x94dull | G7, 7ull << 23),
        {0x00007947, 0xfffffff0, 0x0383ffff, 0x000fc000}};
    uint8_t ctl[CG_SHADER_CONTROL_SIZE], code[256];
    make_compute(ctl, insns, 5, code);
    put32(ctl, 0x64, 16);
    CgShaderCode c = {ctl, code, 5 * 16, 0};
    CgShaderResult *r = NULL;
    const CgShaderStatus st = cg_shader_translate(&c, NULL, NULL, 0, &r);
    if (st != CG_SHADER_OK) printf("txq_of_image: %s\n", cg_shader_reason(r));
    T_EQ_U64(st, CG_SHADER_OK);
    const CgShaderReflection *rf = cg_shader_reflection(r);
    int textures = 0, as_3d = 0;
    for (uint32_t i = 0; rf && i < rf->resource_count; i++)
        if (rf->resources[i].kind == CG_SHADER_RES_TEXTURE) textures++, as_3d += rf->resources[i].type == CG_SHADER_TEX_3D;
    for (uint32_t i = 0; rf && i < rf->pooled_count; i++)
        if (rf->pooled[i].kind == CG_SHADER_RES_TEXTURE) textures++, as_3d += rf->pooled[i].type == CG_SHADER_TEX_3D;
    T_CHECK(textures > 0);
    T_EQ_U64(as_3d, textures);
    cg_shader_free(r);
}

// TXQ of a 3D texture through a two-word handle (tex | samplerB) whose texture word is sampled as 3D with another
// sampler (tex | samplerA): the query must still get a 3D descriptor, while a 2D texture sharing samplerA stays 2D.
static void txq_two_word_test(void) {
    // ULDC UR4, c[3][0x20] (tex3d); UR5 = c[3][0x10] (sampA); UR6 = c[3][0x14] (sampB); UR7 = c[3][0x24] (tex2d)
    // ULOP3.LUT UR8 = UR4 | UR5; UR9 = UR4 | UR6; UR10 = UR7 | UR5 (0x292 form 1, lut=0xfc)
    // TEX.3D.LZ R0, R20, UR8; TEX.2D.LZ R4, R20, UR10
    // TXQ R12, RZ, UR9 (dimensions, xyz); TXQ R16, RZ, UR10 (dimensions, xy)
    // STS [RZ], R0; STS [RZ+4], R4; STS [RZ+8], R14; STS [RZ+12], R16; EXIT; BRA self
    static const uint32_t insns[17][4] = {
        INSN(0xab9ull | G7 | 4ull << 16 | 0x20ull << 38 | 3ull << 54, 4ull << 9),
        INSN(0xab9ull | G7 | 5ull << 16 | 0x10ull << 38 | 3ull << 54, 4ull << 9),
        INSN(0xab9ull | G7 | 6ull << 16 | 0x14ull << 38 | 3ull << 54, 4ull << 9),
        INSN(0xab9ull | G7 | 7ull << 16 | 0x24ull << 38 | 3ull << 54, 4ull << 9),
        INSN(0x292ull | G7 | 8ull << 16 | 4ull << 24 | 5ull << 32, 63ull | 0xfcull << 8 | 7ull << 17 | 7ull << 23),
        INSN(0x292ull | G7 | 9ull << 16 | 4ull << 24 | 6ull << 32, 63ull | 0xfcull << 8 | 7ull << 17 | 7ull << 23),
        INSN(0x292ull | G7 | 10ull << 16 | 7ull << 24 | 5ull << 32, 63ull | 0xfcull << 8 | 7ull << 17 | 7ull << 23),
        INSN(0xf60ull | G7 | 0ull << 16 | 20ull << 24 | 8ull << 40 | 2ull << 61, 0xffull | 1ull << 8 | 7ull << 17 | 1ull << 23),
        INSN(0xf60ull | G7 | 4ull << 16 | 20ull << 24 | 10ull << 40 | 1ull << 61, 0xffull | 1ull << 8 | 7ull << 17 | 1ull << 23),
        INSN(0xf6full | G7 | 12ull << 16 | 255ull << 24 | 9ull << 40, 0xffull | 7ull << 8),
        INSN(0xf6full | G7 | 16ull << 16 | 255ull << 24 | 10ull << 40, 0xffull | 3ull << 8),
        INSN(0x388ull | G7 | 255ull << 24 | 0ull << 32, 4ull << 9),
        INSN(0x388ull | G7 | 255ull << 24 | 4ull << 32 | 4ull << 40, 4ull << 9),
        INSN(0x388ull | G7 | 255ull << 24 | 14ull << 32 | 8ull << 40, 4ull << 9),
        INSN(0x388ull | G7 | 255ull << 24 | 16ull << 32 | 12ull << 40, 4ull << 9),
        INSN(0x94dull | G7, 7ull << 23),
        {0x00007947, 0xfffffff0, 0x0383ffff, 0x000fc000}};
    uint8_t ctl[CG_SHADER_CONTROL_SIZE], code[512];
    make_compute(ctl, insns, 17, code);
    put32(ctl, 0x64, 16);
    CgShaderCode c = {ctl, code, 17 * 16, 0};
    CgShaderResult *r = NULL;
    const CgShaderStatus st = cg_shader_translate(&c, NULL, NULL, 0, &r);
    if (st != CG_SHADER_OK) printf("txq_two_word: %s\n", cg_shader_reason(r));
    T_EQ_U64(st, CG_SHADER_OK);
    const CgShaderReflection *rf = cg_shader_reflection(r);
    int n3d_q = 0, n2d_q = 0;
    for (uint32_t i = 0; rf && i < rf->resource_count; i++) {
        const CgShaderResource *e = &rf->resources[i];
        if (e->kind != CG_SHADER_RES_TEXTURE) continue;
        // UR9 is (0x14, 0x20); UR10 is (0x10, 0x24)
        const int is_ur9 = (e->offset == 0x14 && (e->flags & CG_SHADER_RES_SECONDARY) && e->offset2 == 0x20) ||
                           (e->offset == 0x20 && (e->flags & CG_SHADER_RES_SECONDARY) && e->offset2 == 0x14);
        const int is_ur10 = (e->offset == 0x10 && (e->flags & CG_SHADER_RES_SECONDARY) && e->offset2 == 0x24) ||
                            (e->offset == 0x24 && (e->flags & CG_SHADER_RES_SECONDARY) && e->offset2 == 0x10);
        if (is_ur9) {
            T_EQ_U64(e->type, CG_SHADER_TEX_3D);
            n3d_q++;
        }
        if (is_ur10) {
            T_EQ_U64(e->type, CG_SHADER_TEX_2D);
            n2d_q++;
        }
    }
    T_EQ_U64(n3d_q, 1);
    T_EQ_U64(n2d_q, 1);
    cg_shader_free(r);
}

// Whether the SPIR-V has OpExecutionMode with the given execution mode
static int has_exec_mode(const uint32_t *spv, size_t words, uint32_t mode) {
    for (size_t at = 5; at < words;) {
        const uint32_t n = spv[at] >> 16;
        if ((spv[at] & 0xffff) == 16 /* OpExecutionMode */ && n >= 3 && spv[at + 2] == mode) return 1;
        if (!n) break;
        at += n;
    }
    return 0;
}

// Early fragment tests from the pixel stage's control byte (NVN 2 +0x5b, NVN 1 +0x718), left off when the stage
// writes depth (SPH word 19 bit 1, DepthReplacing)
static void early_fragment_tests_test(void) {
    static const uint32_t exit_bra[2][4] = {{0x0000794d, 0x00000000, 0x03800000, 0x000fea00},
                                            {0x00007947, 0xfffffff0, 0x0383ffff, 0x000fc000}};
    uint8_t ctl[CG_SHADER_CONTROL_SIZE], code[0x80 + 64];
    CgShaderResult *r = NULL;
    size_t words = 0;
    const uint32_t *spv;
    // NVN 2: off, on, and on with SPH depth write
    uint32_t bytes = make_graphics(ctl, CG_SHADER_FRAGMENT, exit_bra, 2, code);
    CgShaderCode c = {ctl, code, bytes, 0};
    T_EQ_U64(cg_shader_translate(&c, NULL, NULL, 0, &r), CG_SHADER_OK);
    spv = cg_shader_spirv(r, &words);
    T_CHECK(spv && !has_exec_mode(spv, words, 9 /* EarlyFragmentTests */));
    cg_shader_free(r);

    ctl[0x5b] = 1;
    T_EQ_U64(cg_shader_translate(&c, NULL, NULL, 0, &r), CG_SHADER_OK);
    spv = cg_shader_spirv(r, &words);
    T_CHECK(spv && has_exec_mode(spv, words, 9));
    cg_shader_free(r);

    put32(code, 0x4c, 2);   // SPH ps.omap.depth = 1
    T_EQ_U64(cg_shader_translate(&c, NULL, NULL, 0, &r), CG_SHADER_OK);
    spv = cg_shader_spirv(r, &words);
    T_CHECK(spv && has_exec_mode(spv, words, 12 /* DepthReplacing */) && !has_exec_mode(spv, words, 9));
    cg_shader_free(r);

    // NVN 1: off, on, and on with SPH depth write
    static uint8_t ctl1[CG_SHADER_NVN1_CONTROL_SIZE], area1[0x100];
    uint32_t bytes1 = make_nvn1(ctl1, area1, 1, 0x1462);
    CgShaderCode c1 = {ctl1, area1, bytes1, 0};
    T_EQ_U64(cg_shader_translate(&c1, NULL, NULL, 0, &r), CG_SHADER_OK);
    spv = cg_shader_spirv(r, &words);
    T_CHECK(spv && !has_exec_mode(spv, words, 9));
    cg_shader_free(r);

    ctl1[0x718] = 1;
    T_EQ_U64(cg_shader_translate(&c1, NULL, NULL, 0, &r), CG_SHADER_OK);
    spv = cg_shader_spirv(r, &words);
    T_CHECK(spv && has_exec_mode(spv, words, 9));
    cg_shader_free(r);

    put32(area1, 0x30 + 0x4c, 2);   // SPH ps.omap.depth = 1
    T_EQ_U64(cg_shader_translate(&c1, NULL, NULL, 0, &r), CG_SHADER_OK);
    spv = cg_shader_spirv(r, &words);
    T_CHECK(spv && has_exec_mode(spv, words, 12) && !has_exec_mode(spv, words, 9));
    cg_shader_free(r);
}

// Whether the SPIR-V has an OpConstant of a 32-bit word
static int has_u32_const(const uint32_t *spv, size_t words, uint32_t v) {
    for (size_t at = 5; at < words;) {
        const uint32_t n = spv[at] >> 16;
        if ((spv[at] & 0xffff) == 43 /* OpConstant */ && n == 4 && spv[at + 3] == v) return 1;
        if (!n) break;
        at += n;
    }
    return 0;
}

// .FTZ float comparisons flush subnormals explicitly (exponent mask 0x7f800000), since KosmicKrisp lacks
// DenormFlushToZero; non-.FTZ comparisons emit no flush (both Ampere and Maxwell).
static void compare_ftz_test(void) {
    // Ampere: LDS R4, [RZ]; FSET.NEU[.FTZ] R0, R4, RZ, PT; STS [RZ], R0; EXIT; BRA self
    for (int ftz = 0; ftz < 2; ftz++) {
        const uint32_t insns[5][4] = {
            INSN(0x984ull | G7 | 4ull << 16 | 255ull << 24, 4ull << 9),
            INSN(0x20aull | G7 | 0ull << 16 | 4ull << 24 | 255ull << 32,
                 13ull << 12 | ((uint64_t)ftz << 16) | 7ull << 23),
            INSN(0x388ull | G7 | 255ull << 24 | 0ull << 32, 4ull << 9),
            INSN(0x94dull | G7, 7ull << 23),
            {0x00007947, 0xfffffff0, 0x0383ffff, 0x000fc000}};
        uint8_t ctl[CG_SHADER_CONTROL_SIZE], code[256];
        make_compute(ctl, insns, 5, code);
        put32(ctl, 0x64, 16);
        CgShaderCode c = {ctl, code, 5 * 16, 0};
        CgShaderResult *r = NULL;
        T_EQ_U64(cg_shader_translate(&c, NULL, NULL, 0, &r), CG_SHADER_OK);
        size_t words = 0;
        const uint32_t *spv = cg_shader_spirv(r, &words);
        T_CHECK(spv && has_u32_const(spv, words, 0x7f800000u) == ftz);
        cg_shader_free(r);
    }
    // Maxwell (NVN 1 fragment): FSET.NEU[.FTZ] R0, RZ, c[3][0], PT; EXIT; BRA self
    for (int ftz = 0; ftz < 2; ftz++) {
        static uint8_t ctl1[CG_SHADER_NVN1_CONTROL_SIZE], area1[0x100];
        const uint32_t bytes1 = make_nvn1(ctl1, area1, 1, 0x1462);
        put32(area1, 0x30 + 0x48, 0xf);   // omap: colour target 0
        // Bundle at 0x80: sched, FSET_cbuf (0x480d | ftz<<7), EXIT, BRA self
        const uint64_t fset = ((0x480dull | ((uint64_t)ftz << 7)) << 48) | (7ull << 39) | (3ull << 34) |
                              (7ull << 16) | (255ull << 8);
        put64(area1, 0x80 + 8, fset);
        put64(area1, 0x80 + 16, kMaxwellExit[1]);
        put64(area1, 0x80 + 24, kMaxwellExit[2]);
        CgShaderCode c1 = {ctl1, area1, bytes1, 0};
        CgShaderResult *r = NULL;
        T_EQ_U64(cg_shader_translate(&c1, NULL, NULL, 0, &r), CG_SHADER_OK);
        size_t words = 0;
        const uint32_t *spv = cg_shader_spirv(r, &words);
        T_CHECK(spv && has_u32_const(spv, words, 0x7f800000u) == ftz);
        cg_shader_free(r);
    }
}

// Returns the output variable ID with Location `want_loc`, or 0 when absent.
static uint32_t find_output_var(const uint32_t *spv, size_t words, uint32_t want_loc) {
    for (size_t at = 5; at < words;) {
        const uint32_t n = spv[at] >> 16, op = spv[at] & 0xffff;
        if (op == 54 /* OpFunction */ || !n) break;
        if (op == 71 /* OpDecorate */ && n == 4 && spv[at + 2] == 30 /* Location */ && spv[at + 3] == want_loc) {
            const uint32_t id = spv[at + 1];
            for (size_t j = 5; j < words;) {
                const uint32_t jn = spv[j] >> 16, jop = spv[j] & 0xffff;
                if (jop == 54 || !jn) break;
                if (jop == 59 /* OpVariable */ && jn == 4 && spv[j + 2] == id && spv[j + 3] == 3 /* Output */)
                    return id;
                j += jn;
            }
        }
        at += n;
    }
    return 0;
}

static uint32_t find_scalar_const(const uint32_t *spv, size_t words, uint32_t f32_id) {
    for (size_t at = 5; at < words;) {
        const uint32_t n = spv[at] >> 16, op = spv[at] & 0xffff;
        if (op == 54 || !n) break;
        if (op == 43 /* OpConstant */ && n == 4 && spv[at + 1] == f32_id) return spv[at + 2];
        at += n;
    }
    return 0;
}

static uint32_t find_type_float32(const uint32_t *spv, size_t words) {
    for (size_t at = 5; at < words;) {
        const uint32_t n = spv[at] >> 16, op = spv[at] & 0xffff;
        if (op == 54 || !n) break;
        if (op == 22 /* OpTypeFloat */ && n == 3 && spv[at + 2] == 32) return spv[at + 1];
        at += n;
    }
    return 0;
}

static uint32_t find_type_vec4(const uint32_t *spv, size_t words, uint32_t elem_id) {
    for (size_t at = 5; at < words;) {
        const uint32_t n = spv[at] >> 16, op = spv[at] & 0xffff;
        if (op == 54 || !n) break;
        if (op == 23 /* OpTypeVector */ && n == 4 && spv[at + 2] == elem_id && spv[at + 3] == 4) return spv[at + 1];
        at += n;
    }
    return 0;
}

// Returns the pointee type ID of an Output OpVariable id, or 0.
static uint32_t output_var_pointee(const uint32_t *spv, size_t words, uint32_t var_id) {
    uint32_t ptr_id = 0;
    for (size_t at = 5; at < words;) {
        const uint32_t n = spv[at] >> 16, op = spv[at] & 0xffff;
        if (op == 54 || !n) break;
        if (op == 59 /* OpVariable */ && n == 4 && spv[at + 2] == var_id) ptr_id = spv[at + 1];
        at += n;
    }
    if (!ptr_id) return 0;
    for (size_t at = 5; at < words;) {
        const uint32_t n = spv[at] >> 16, op = spv[at] & 0xffff;
        if (op == 54 || !n) break;
        if (op == 32 /* OpTypePointer */ && n == 4 && spv[at + 1] == ptr_id) return spv[at + 3];
        at += n;
    }
    return 0;
}

static int is_vec4_float_or_int(const uint32_t *spv, size_t words, uint32_t vec_id, uint8_t want_type) {
    uint32_t elem = 0;
    for (size_t at = 5; at < words;) {
        const uint32_t n = spv[at] >> 16, op = spv[at] & 0xffff;
        if (op == 54 || !n) break;
        if (op == 23 /* OpTypeVector */ && n == 4 && spv[at + 1] == vec_id && spv[at + 3] == 4) elem = spv[at + 2];
        at += n;
    }
    if (!elem) return 0;
    for (size_t at = 5; at < words;) {
        const uint32_t n = spv[at] >> 16, op = spv[at] & 0xffff;
        if (op == 54 || !n) break;
        if (want_type == CG_SHADER_TYPE_FLOAT && op == 22 /* OpTypeFloat */ && n == 3 && spv[at + 1] == elem &&
            spv[at + 2] == 32)
            return 1;
        if (want_type == CG_SHADER_TYPE_UINT && op == 21 /* OpTypeInt */ && n == 4 && spv[at + 1] == elem &&
            spv[at + 2] == 32 && spv[at + 3] == 0)
            return 1;
        if (want_type == CG_SHADER_TYPE_SINT && op == 21 /* OpTypeInt */ && n == 4 && spv[at + 1] == elem &&
            spv[at + 2] == 32 && spv[at + 3] == 1)
            return 1;
        at += n;
    }
    return 0;
}

static size_t find_first_op(const uint32_t *spv, size_t words, uint32_t want_op) {
    for (size_t at = 5; at < words;) {
        const uint32_t n = spv[at] >> 16, op = spv[at] & 0xffff;
        if (op == want_op) return at;
        if (!n) break;
        at += n;
    }
    return words;
}

static void insert_words(uint32_t *dst, const uint32_t *src, size_t src_words, size_t at,
                         const uint32_t *ins, size_t ins_words) {
    memcpy(dst, src, at * sizeof(uint32_t));
    memcpy(dst + at, ins, ins_words * sizeof(uint32_t));
    memcpy(dst + at + ins_words, src + at, (src_words - at) * sizeof(uint32_t));
}

// Rewrites a 2-target fragment stage's base float SPIR-V to integer outputs without retranslating, checks equivalence
// against cg_shader_translate, checks no-op paths, and checks whitelist rejections and literal immunity.
static void int_outputs_rewrite_test(void) {
    const uint32_t insns[10][4] = {
        INSN(0x802ull | G7 | 0ull << 16 | 0x3f800000ull << 32, 0xfull << 8),
        INSN(0x802ull | G7 | 1ull << 16 | 0x00000000ull << 32, 0xfull << 8),
        INSN(0x802ull | G7 | 2ull << 16 | 0xbf800000ull << 32, 0xfull << 8),
        INSN(0x802ull | G7 | 3ull << 16 | 0x3f000000ull << 32, 0xfull << 8),
        INSN(0x802ull | G7 | 4ull << 16 | 0xd5ull << 32, 0xfull << 8),
        INSN(0x802ull | G7 | 5ull << 16 | 0x86ull << 32, 0xfull << 8),
        INSN(0x802ull | G7 | 6ull << 16 | 0x07ull << 32, 0xfull << 8),
        INSN(0x802ull | G7 | 7ull << 16 | 0xfe000001ull << 32, 0xfull << 8),
        INSN(0x94dull | G7, 7ull << 23),
        {0x00007947, 0xfffffff0, 0x0383ffff, 0x000fc000}};
    uint8_t ctl[CG_SHADER_CONTROL_SIZE], code[0x80 + 160];
    const uint32_t bytes = make_graphics(ctl, CG_SHADER_FRAGMENT, insns, 10, code);
    code[0x48] = 0xff;   // targets 0 and 1, all 4 components
    CgShaderCode c = {ctl, code, bytes, 0};
    CgShaderResult *base = NULL;
    T_EQ_U64(cg_shader_translate(&c, NULL, NULL, 0, &base), CG_SHADER_OK);
    size_t bwords = 0;
    const uint32_t *bspv = cg_shader_spirv(base, &bwords);
    T_CHECK(bspv && bwords > 5);
    dump_spv("int_rw_base", bspv, bwords);

    const uint8_t cases[2][8] = {
        {CG_SHADER_TYPE_FLOAT, CG_SHADER_TYPE_UINT, 0, 0, 0, 0, 0, 0},
        {CG_SHADER_TYPE_SINT, CG_SHADER_TYPE_UINT, 0, 0, 0, 0, 0, 0},
    };
    const char *names[2] = {"int_rw_fu", "int_rw_su"};
    for (int k = 0; k < 2; k++) {
        const size_t need = cg_shader_int_outputs(bspv, bwords, cases[k], NULL, 0);
        T_CHECK(need > bwords);
        uint32_t *buf = (uint32_t *)malloc(need * sizeof(uint32_t));
        T_CHECK(buf != NULL);
        T_EQ_U64(cg_shader_int_outputs(bspv, bwords, cases[k], buf, need - 1), 0);
        T_EQ_U64(cg_shader_int_outputs(bspv, bwords, cases[k], buf, need), need);
        dump_spv(names[k], buf, need);

        const uint32_t var0 = find_output_var(buf, need, 0);
        const uint32_t var1 = find_output_var(buf, need, 1);
        T_CHECK(var0 && var1);
        T_CHECK(is_vec4_float_or_int(buf, need, output_var_pointee(buf, need, var0), cases[k][0]));
        T_CHECK(is_vec4_float_or_int(buf, need, output_var_pointee(buf, need, var1), cases[k][1]));

        CgShaderStageInfo info;
        memset(&info, 0, sizeof info);
        memcpy(info.color_types, cases[k], 8);
        CgShaderResult *direct = NULL;
        T_EQ_U64(cg_shader_translate(&c, &info, NULL, 0, &direct), CG_SHADER_OK);
        size_t dwords = 0;
        const uint32_t *dspv = cg_shader_spirv(direct, &dwords);
        T_CHECK(dspv && dwords > 5);
        T_EQ_U64(count_op(buf, need, 59 /* OpVariable */), count_op(dspv, dwords, 59));
        T_EQ_U64(count_op(buf, need, 65 /* OpAccessChain */), count_op(dspv, dwords, 65));
        T_EQ_U64(count_op(buf, need, 124 /* OpBitcast */), count_op(dspv, dwords, 124));
        T_EQ_U64(count_op(buf, need, 62 /* OpStore */), count_op(dspv, dwords, 62));
        cg_shader_free(direct);
        free(buf);
    }

    // No-op: all float, or integer type on an undeclared target slot 2.
    const uint8_t all_float[8] = {0};
    const uint8_t undeclared[8] = {0, 0, CG_SHADER_TYPE_UINT, 0, 0, 0, 0, 0};
    uint32_t *same = (uint32_t *)malloc(bwords * sizeof(uint32_t));
    T_CHECK(same != NULL);
    T_EQ_U64(cg_shader_int_outputs(bspv, bwords, all_float, same, bwords), bwords);
    T_CHECK(!memcmp(same, bspv, bwords * sizeof(uint32_t)));
    T_EQ_U64(cg_shader_int_outputs(bspv, bwords, undeclared, same, bwords), bwords);
    T_CHECK(!memcmp(same, bspv, bwords * sizeof(uint32_t)));
    free(same);

    // Reject invalid color_types enum.
    const uint8_t bad_type[8] = {CG_SHADER_TYPE_DISABLED, 0, 0, 0, 0, 0, 0, 0};
    T_EQ_U64(cg_shader_int_outputs(bspv, bwords, bad_type, NULL, 0), 0);

    // Reject non-Fragment SPIR-V (compute stage).
    {
        static const uint32_t exit_bra[2][4] = {{0x0000794d, 0x00000000, 0x03800000, 0x000fea00},
                                                {0x00007947, 0xfffffff0, 0x0383ffff, 0x000fc000}};
        uint8_t cctl[CG_SHADER_CONTROL_SIZE], ccode[64];
        make_compute(cctl, exit_bra, 2, ccode);
        CgShaderCode cc = {cctl, ccode, 32, 0};
        CgShaderResult *cr = NULL;
        T_EQ_U64(cg_shader_translate(&cc, NULL, NULL, 0, &cr), CG_SHADER_OK);
        size_t cw = 0;
        const uint32_t *cs = cg_shader_spirv(cr, &cw);
        T_EQ_U64(cg_shader_int_outputs(cs, cw, cases[1], NULL, 0), 0);
        cg_shader_free(cr);
    }

    // Synthetic rejection and literal-immunity cases built from base SPIR-V.
    const uint32_t var0 = find_output_var(bspv, bwords, 0);
    const uint32_t f32 = find_type_float32(bspv, bwords);
    const uint32_t v4f = find_type_vec4(bspv, bwords, f32);
    const uint32_t fconst = find_scalar_const(bspv, bwords, f32);
    const size_t fn_at = find_first_op(bspv, bwords, 54 /* OpFunction */);
    const size_t label_at = find_first_op(bspv, bwords, 248 /* OpLabel */);
    const size_t mm_at = find_first_op(bspv, bwords, 14 /* OpMemoryModel */);
    T_CHECK(var0 && f32 && v4f && fconst && fn_at < bwords && label_at < bwords && mm_at < bwords);
    uint32_t *mod = (uint32_t *)malloc((bwords + 32) * sizeof(uint32_t));
    T_CHECK(mod != NULL);

    // Reject OpDecorate %var0 Index 0 (dual-source blend).
    {
        const uint32_t dec_index[4] = {(4u << 16) | 71, var0, 31 /* Index */, 0};
        insert_words(mod, bspv, bwords, fn_at, dec_index, 4);
        T_EQ_U64(cg_shader_int_outputs(mod, bwords + 4, cases[1], NULL, 0), 0);
    }
    // Reject OpDecorate %var0 RelaxedPrecision.
    {
        const uint32_t dec_rp[3] = {(3u << 16) | 71, var0, 0 /* RelaxedPrecision */};
        insert_words(mod, bspv, bwords, fn_at, dec_rp, 3);
        T_EQ_U64(cg_shader_int_outputs(mod, bwords + 3, cases[1], NULL, 0), 0);
    }
    // Reject OpLoad from %var0 (AlphaTest).
    {
        const uint32_t load_v[4] = {(4u << 16) | 61, v4f, bspv[3], var0};
        insert_words(mod, bspv, bwords, label_at + (bspv[label_at] >> 16), load_v, 4);
        mod[3] = bspv[3] + 1;
        T_EQ_U64(cg_shader_int_outputs(mod, bwords + 4, cases[1], NULL, 0), 0);
    }
    // Do not reject when an OpExtInst literal instruction number equals var0's ID.
    {
        const uint32_t ext_id = bspv[3];
        const uint32_t res_id = bspv[3] + 1;
        const uint32_t ext_imp[6] = {(6u << 16) | 11, ext_id, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u};
        const uint32_t ext_ins[6] = {(6u << 16) | 12, f32, res_id, ext_id, var0, fconst};
        uint32_t *tmp = (uint32_t *)malloc((bwords + 16) * sizeof(uint32_t));
        T_CHECK(tmp != NULL);
        insert_words(tmp, bspv, bwords, mm_at, ext_imp, 6);
        const size_t new_label = label_at + 6;
        insert_words(mod, tmp, bwords + 6, new_label + (tmp[new_label] >> 16), ext_ins, 6);
        mod[3] = bspv[3] + 2;
        T_CHECK(cg_shader_int_outputs(mod, bwords + 12, cases[1], NULL, 0) > bwords + 12);
        free(tmp);
    }
    free(mod);
    cg_shader_free(base);
}

int main(void) {
    // The host: every optional feature these translations need (LDTRAM's fragment barycentrics; the 64-bit atomics'
    // are run by t_gpu_ampere_orin on a device that has them)
    CgShaderHost host;
    memset(&host, 0, sizeof host);
    host.fragment_barycentric = 1;
    cg_shader_set_host(&host);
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
    // a 0xd0 section (+0x30): the key leaves out what lies past it; a 0xd8 one keeps its last 8 bytes
    put32(ctl, 0x30, 0xd0);
    T_CHECK(cg_shader_key(&c, key));
    memset(ctl + 0xd0, 0xa5, 8);
    T_CHECK(cg_shader_key(&c, key2) && !memcmp(key, key2, 32));
    put32(ctl, 0x30, 0xd8);
    T_CHECK(cg_shader_key(&c, key2) && memcmp(key, key2, 32));
    make_compute(ctl, exit_bra, 2, code);
    T_CHECK(cg_shader_key(&c, key));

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
    ampere_tests();
    control_predicate_tests();
    shared_load_barrier_tests();
    predicate_rewrite_tests();
    local_load_tests();
    txq_of_image_test();
    txq_two_word_test();
    early_fragment_tests_test();
    compare_ftz_test();
    int_outputs_rewrite_test();
    return T_DONE();
}
