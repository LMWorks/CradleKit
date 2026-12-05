// SPDX-License-Identifier: GPL-3.0-or-later
// The descriptor pools' storage tables (CgShaderHost.texture_pools) on a hand-made NVN 2 compute stage (no game code):
// LDC.64 R2, c[3][0x10] (an {address, size} entry); LDC R6, c[3][0x3c] (the bank used to 0x40); STG [R2.64], R6
// (traced to the entry); LDS R4, [RZ]; LDS R5, [RZ + 4]; STG [R4.64], R6 (an address the program computes: searched
// among the bound buffers at run time); EXIT. The bank's other entries (0x00, 0x20, 0x30) are bound as candidates,
// written; within max_storage_buffers, the rest counted as cut; without the pools, none. The host is frozen at a
// process's first translation, so each host runs in a child. CG_TEST_SPV_DIR=<dir> writes the pools' SPIR-V there as
// storage_table.spv (for spirv-val). From C, so the interface is checked to be C.
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <process.h>
#else
#include <sys/wait.h>
#include <unistd.h>
#endif

#include "t.h"
#include "cradlegfx/shader.h"

static void put32(uint8_t *p, uint32_t at, uint32_t v) { memcpy(p + at, &v, 4); }
static void put16(uint8_t *p, uint32_t at, uint16_t v) { memcpy(p + at, &v, 2); }

// An instruction as four words, low first: lo and hi as Ampere's two 64-bit halves
#define INSN(lo, hi) {(uint32_t)(lo), (uint32_t)((lo) >> 32), (uint32_t)(hi), (uint32_t)((hi) >> 32)}
#define G7 (7ull << 12)

static const uint32_t kProg[8][4] = {
    INSN(0xb82ull | G7 | 2ull << 16 | 255ull << 24 | 0x10ull << 38 | 3ull << 54, 5ull << 9),
    INSN(0xb82ull | G7 | 6ull << 16 | 255ull << 24 | 0x3cull << 38 | 3ull << 54, 4ull << 9),
    INSN(0x386ull | G7 | 2ull << 24 | 6ull << 32, 1ull << 8 | 4ull << 9),
    INSN(0x984ull | G7 | 4ull << 16 | 255ull << 24, 4ull << 9),
    INSN(0x984ull | G7 | 5ull << 16 | 255ull << 24 | 4ull << 40, 4ull << 9),
    INSN(0x386ull | G7 | 4ull << 24 | 6ull << 32, 1ull << 8 | 4ull << 9),
    INSN(0x94dull | G7, 7ull << 23),
    {0x00007947, 0xfffffff0, 0x0383ffff, 0x000fc000}};
#define N_INSNS 8

// The stage's bank 3 entries bound as single storage buffers: their count, and a bit per entry (offset / 16) below 0x40
static uint32_t table_entries(const CgShaderReflection *rf, uint32_t *seen) {
    uint32_t n = 0;
    *seen = 0;
    for (uint32_t i = 0; rf && i < rf->resource_count; i++) {
        const CgShaderResource *res = &rf->resources[i];
        if (res->kind != CG_SHADER_RES_STORAGE || res->bank != 3 || res->count != 1) continue;
        T_CHECK(res->flags & CG_SHADER_RES_WRITTEN);
        if (res->offset < 0x40 && res->offset % 16 == 0) *seen |= 1u << (res->offset / 16);
        n++;
    }
    return n;
}

static uint32_t storage_buffers(const CgShaderReflection *rf) {
    uint32_t n = 0;
    for (uint32_t i = 0; rf && i < rf->resource_count; i++) n += rf->resources[i].kind == CG_SHADER_RES_STORAGE;
    return n;
}

// A pooled 1D TLD becomes a sampled texel fetch. Check the actual declarations and dispatch.
static void pooled_texel_test(uint8_t *ctl) {
    static const uint32_t fetch[][4] = {
        INSN(0xb66ull | G7 | 255ull << 24 | 255ull << 32 | 3ull << 54, 255ull | 1ull << 8 | 7ull << 17 | 1ull << 23),
        INSN(0x388ull | G7 | 255ull << 24, 4ull << 9),   // STS [RZ], R0
        INSN(0x94dull | G7, 7ull << 23),
        {0x00007947, 0xfffffff0, 0x0383ffff, 0x000fc000}};
    put32(ctl, 0x38, sizeof fetch);
    put32(ctl, 0x40, sizeof fetch);
    put32(ctl, 0x44, sizeof fetch);
    CgShaderCode c = {ctl, (const uint8_t *)fetch, sizeof fetch, 0};
    CgShaderResult *r = NULL;
    T_EQ_U64(cg_shader_translate(&c, NULL, NULL, 0, &r), CG_SHADER_OK);
    size_t words = 0;
    const uint32_t *spv = cg_shader_spirv(r, &words);
    unsigned tag = 0, buffer = 0, dispatch = 0, floats = 0, fetches = 0;
    int shader_nonuniform = 0, texel_nonuniform = 0, decorated = 0;
    uint32_t f32_type = 0;
    for (size_t at = 5; spv && at < words;) {
        const uint32_t *op = spv + at;
        unsigned len = op[0] >> 16, code = op[0] & 0xffff;
        if (!len || len > words - at) break;
        if (code == 17 && len == 2) {   // OpCapability
            shader_nonuniform |= op[1] == 5301;   // ShaderNonUniform
            texel_nonuniform |= op[1] == 5311;    // UniformTexelBufferArrayNonUniformIndexing
        }
        if (code == 71 && len == 3 && op[2] == 5300) decorated = 1;   // NonUniform
        if (code == 22 && len == 3 && op[2] == 32) f32_type = op[1];   // OpTypeFloat
        if (code == 25 && len >= 9 && op[3] == 5) {   // OpTypeImage Buffer
            buffer++;
            floats += op[2] == f32_type;
        }
        if (code == 71 && len == 4 && op[2] == 33 && op[3] == 17) tag++;   // Binding 17
        if (code == 251) dispatch++;   // OpSwitch
        if (code == 95) fetches++;     // OpImageFetch
        at += len;
    }
    T_EQ_U64(buffer, 3);
    T_EQ_U64(floats, 1);
    T_EQ_U64(tag, 1);
    T_CHECK(dispatch > 0);
    T_EQ_U64(fetches, 3);
    T_CHECK(decorated && shader_nonuniform && texel_nonuniform);
    cg_shader_free(r);
}

// A pooled buffer atomic must tell the backend to publish its view as writable.
static void pooled_texel_atomic_test(uint8_t *ctl) {
    static const uint32_t atomic[][4] = {
        // SUATOM.CAS.1D_BUFFER R0, [RZ], R4, c[2][0x30]
        INSN(0x595ull | G7 | 255ull << 24 | 4ull << 32 | (0x30ull / 4) << 40 | 2ull << 54 | 1ull << 61, 7ull << 17),
        INSN(0x388ull | G7 | 255ull << 24, 4ull << 9),   // STS [RZ], R0
        INSN(0x94dull | G7, 7ull << 23),
        {0x00007947, 0xfffffff0, 0x0383ffff, 0x000fc000}};
    put32(ctl, 0x38, sizeof atomic);
    put32(ctl, 0x40, sizeof atomic);
    put32(ctl, 0x44, sizeof atomic);
    put32(ctl, 0x64, 16);
    CgShaderCode c = {ctl, (const uint8_t *)atomic, sizeof atomic, 0};
    CgShaderResult *r = NULL;
    T_EQ_U64(cg_shader_translate(&c, NULL, NULL, 0, &r), CG_SHADER_OK);
    size_t words = 0;
    const uint32_t *spv = cg_shader_spirv(r, &words);
    int has_pointer = 0;
    for (size_t at = 5; spv && at < words;) {
        const uint32_t len = spv[at] >> 16;
        if (!len) break;
        has_pointer |= (spv[at] & 0xffff) == 60;   // OpImageTexelPointer
        at += len;
    }
    T_CHECK(has_pointer);
    const CgShaderReflection *refl = cg_shader_reflection(r);
    unsigned flags = 0;
    for (uint32_t i = 0; refl && i < refl->pooled_count; ++i) {
        const CgShaderResource *res = &refl->pooled[i];
        if (res->kind == CG_SHADER_RES_IMAGE_BUFFER && res->binding == CG_SHADER_POOL_STORAGE_TEXEL) flags |= res->flags;
    }
    T_CHECK(flags & CG_SHADER_RES_WRITTEN);
    cg_shader_free(r);
}

// The per-command evaluator has no lane index. A legacy indexed program must not use element zero.
static void texel_handle_index_test(void) {
    static const uint32_t direct[] = {0, 21};   // HandleOp::Immediate
    static const uint32_t indexed[] = {0, 21, 36, 4};   // Immediate, Index, Add
    const uint32_t *const code[] = {direct, indexed};
    const uint32_t sizes[] = {sizeof direct / sizeof *direct, sizeof indexed / sizeof *indexed};
    CgShaderReflection refl = {0};
    refl.handle_programs = code;
    refl.handle_program_sizes = sizes;
    refl.handle_program_count = 2;
    T_EQ_U64(cg_shader_handle_eval(&refl, 0, NULL, NULL), 21);
    T_CHECK(cg_shader_handle_eval(&refl, 1, NULL, NULL) == -1);
}

// Address arithmetic must bind the pointer's bank entry, even when the index is a nearer bank word.
#define LDC(rd, bank, offset, size) \
    INSN(0xb82ull | G7 | (rd##ull << 16) | 255ull << 24 | (offset##ull << 38) | (bank##ull << 54), size##ull << 9)
#define ADD_INDEX \
    INSN(0x210ull | G7 | 4ull << 16 | 4ull << 24 | 6ull << 32, 255ull | 7ull << 17 | 7ull << 20)
#define SCALE_INDEX(stride, addend) \
    INSN(0x824ull | G7 | 6ull << 16 | 6ull << 24 | (stride##ull << 32), addend##ull)
#define STORE_AND_EXIT \
    INSN(0x386ull | G7 | 4ull << 24 | 255ull << 32, 1ull << 8 | 4ull << 9), \
    INSN(0x94dull | G7, 7ull << 23), \
    {0x00007947, 0xfffffff0, 0x0383ffff, 0x000fc000}

static void storage_base_test(uint8_t *ctl) {
    static const struct {
        const char *name;
        uint32_t binding_count;
        uint32_t code[8][4];
    } cases[] = {
        {"stride 704", 1, {
            LDC(4, 3, 0x28, 5), LDC(6, 4, 0x130, 4),
            SCALE_INDEX(704, 255), ADD_INDEX, STORE_AND_EXIT,
        }},
        {"stride 16", 1, {
            LDC(4, 3, 0x28, 5), LDC(6, 4, 0x130, 4),
            SCALE_INDEX(16, 255), ADD_INDEX, STORE_AND_EXIT,
        }},
        {"plain addend", 1, {
            LDC(4, 3, 0x28, 5), LDC(6, 4, 0x130, 4), ADD_INDEX, STORE_AND_EXIT,
        }},
        {"plain addend in an NVN slot", 1, {
            LDC(4, 3, 0x28, 5), LDC(6, 0, 0x100, 4), ADD_INDEX, STORE_AND_EXIT,
        }},
        {"bank-word stride", 1, {
            LDC(4, 3, 0x28, 5), LDC(6, 4, 0x130, 4), LDC(7, 4, 0x140, 4),
            INSN(0x224ull | G7 | 6ull << 16 | 6ull << 24 | 7ull << 32, 255ull), // IMAD R6, R6, R7, RZ
            ADD_INDEX, STORE_AND_EXIT,
        }},
        {"IMAD with a bank-word addend", 1, {
            LDC(4, 3, 0x28, 5), LDC(6, 4, 0x130, 4), LDC(7, 4, 0x140, 4),
            SCALE_INDEX(704, 7), ADD_INDEX, STORE_AND_EXIT,
        }},
        {"IMAD.WIDE", 1, {
            LDC(4, 3, 0x28, 5), LDC(6, 4, 0x130, 4),
            INSN(0x825ull | G7 | 4ull << 16 | 6ull << 24 | 704ull << 32, 4ull | 7ull << 17),
            STORE_AND_EXIT,
        }},
        {"separate pointer halves", 1, {
            LDC(4, 3, 0x28, 4), LDC(5, 3, 0x2c, 4), LDC(6, 4, 0x130, 4),
            ADD_INDEX, STORE_AND_EXIT,
        }},
        {"global pointer load", 0, {
            INSN(0x381ull | G7 | 4ull << 16 | 255ull << 24 | 0x100ull << 40, 5ull << 9), // LDG.64 R4, [0x100]
            LDC(6, 4, 0x130, 4), ADD_INDEX, STORE_AND_EXIT,
        }},
    };
    for (size_t i = 0; i < sizeof cases / sizeof cases[0]; i++) {
        const int failed_before = t_failed;
        const uint32_t bytes = sizeof cases[i].code;
        put32(ctl, 0x38, bytes);
        put32(ctl, 0x40, bytes);
        put32(ctl, 0x44, bytes);
        const CgShaderCode c = {ctl, (const uint8_t *)cases[i].code, bytes, 0};
        CgShaderResult *r = NULL;
        const CgShaderStatus st = cg_shader_translate(&c, NULL, NULL, 0, &r);
        T_EQ_U64(st, CG_SHADER_OK);
        if (st != CG_SHADER_OK) printf("%s: %s\n", cases[i].name, cg_shader_reason(r));
        const CgShaderReflection *rf = cg_shader_reflection(r);
        T_CHECK(rf != NULL);
        T_EQ_U64(storage_buffers(rf), cases[i].binding_count);
        if (rf) {
            T_EQ_U64(!!(rf->features & CG_SHADER_F_GLOBAL_MEMORY), cases[i].binding_count == 0);
            for (uint32_t j = 0; j < rf->resource_count; j++) {
                const CgShaderResource *res = &rf->resources[j];
                if (res->kind != CG_SHADER_RES_STORAGE) continue;
                T_EQ_U64(res->bank, 3);
                T_EQ_U64(res->offset, 0x28);
                T_CHECK(res->flags & CG_SHADER_RES_WRITTEN);
            }
        }
        cg_shader_free(r);
        if (t_failed != failed_before) fprintf(stderr, "storage base case: %s\n", cases[i].name);
    }
}

#undef LDC
#undef ADD_INDEX
#undef SCALE_INDEX
#undef STORE_AND_EXIT

// One host: pools on or off, the cap. Returns the child's checks' result (0: all passed)
static int run(int pools, uint32_t cap) {
    CgShaderHost host;
    memset(&host, 0, sizeof host);
    host.texture_pools = (uint8_t)pools;
    host.max_storage_buffers = cap;
    host.uniform_texel_nonuniform = 1;
    cg_shader_set_host(&host);
    uint8_t ctl[CG_SHADER_CONTROL_SIZE], code[N_INSNS * 16];
    memset(ctl, 0, sizeof ctl);
    put32(ctl, 0, 0x98761234);
    put32(ctl, 4, 0xc9);
    put32(ctl, 0x38, sizeof code);   // code bytes
    put32(ctl, 0x40, sizeof code);   // c1: none
    put32(ctl, 0x44, sizeof code);
    put16(ctl, 0x56, CG_SHADER_COMPUTE);
    put32(ctl, 0x58, 64), put32(ctl, 0x5c, 1), put32(ctl, 0x60, 1);   // workgroup 64 x 1 x 1
    put32(ctl, 0x64, 16);                                             // shared memory: the LDS's
    memcpy(code, kProg, sizeof code);
    const CgShaderCode c = {ctl, code, sizeof code, 0};
    const CgShaderAnswer ptr = {CG_SHADER_Q_STORAGE_POINTER, 3, 0, 0x10, 1};
    CgShaderResult *r = NULL;
    const CgShaderStatus st = cg_shader_translate(&c, NULL, &ptr, 1, &r);
    if (st != CG_SHADER_OK) printf("pools %d cap %u: %s\n", pools, cap, cg_shader_reason(r));
    T_EQ_U64(st, CG_SHADER_OK);
    const CgShaderReflection *rf = cg_shader_reflection(r);
    T_CHECK(rf != NULL);
    uint32_t seen = 0;
    const uint32_t n = table_entries(rf, &seen);
    T_CHECK(seen & 2);   // the traced entry always
    if (!pools) {
        T_EQ_U64(n, 1);
    } else if (!cap) {
        T_EQ_U64(n, 4);
        T_EQ_U64(seen, 0xf);   // the traced entry and the three others
        T_EQ_U64(rf ? rf->storage_table_cut : 99, 0);
        const char *dir = getenv("CG_TEST_SPV_DIR");
        size_t words = 0;
        const uint32_t *spv = cg_shader_spirv(r, &words);
        if (dir && spv) {
            char path[512];
            snprintf(path, sizeof path, "%s/storage_table.spv", dir);
            FILE *f = fopen(path, "wb");
            if (f) fwrite(spv, 4, words, f), fclose(f);
        }
    } else {
        // the stage's storage buffers within the cap, the entries left out counted
        T_CHECK(storage_buffers(rf) <= cap);
        T_EQ_U64(rf ? n + rf->storage_table_cut : 0, 4);
        T_CHECK(rf && rf->storage_table_cut > 0);
    }
    cg_shader_free(r);
    if (pools && !cap) {
        pooled_texel_test(ctl);
        pooled_texel_atomic_test(ctl);
        texel_handle_index_test();
    }
    if (!pools) storage_base_test(ctl);
    return t_report(pools ? "t_shader_tables (pools)" : "t_shader_tables (no pools)");
}

int main(int argc, char **argv) {
    static const struct { int pools; uint32_t cap; } kHosts[] = {{1, 0}, {1, 2}, {1, 3}, {0, 0}};
#ifdef _WIN32
    // Windows has no fork: each host runs in a copy of this program started with its index
    if (argc == 2) {
        const size_t i = (size_t)atoi(argv[1]);
        return i < sizeof kHosts / sizeof kHosts[0] ? run(kHosts[i].pools, kHosts[i].cap) : 2;
    }
    for (size_t i = 0; i < sizeof kHosts / sizeof kHosts[0]; i++) {
        fflush(stdout);
        char arg[8];
        snprintf(arg, sizeof arg, "%zu", i);
        const intptr_t code = _spawnl(_P_WAIT, argv[0], argv[0], arg, NULL);
        if (code != 0) printf("host %zu (pools %d, cap %u) failed\n", i, kHosts[i].pools, kHosts[i].cap);
        T_CHECK(code == 0);
    }
    return T_DONE();
#else
    (void)argc, (void)argv;
    for (size_t i = 0; i < sizeof kHosts / sizeof kHosts[0]; i++) {
        fflush(stdout);
        const pid_t pid = fork();
        if (pid == 0) {
            const int failed = run(kHosts[i].pools, kHosts[i].cap);
            fflush(stdout), fflush(stderr);
            _exit(failed);
        }
        int status = 0;
        T_CHECK(pid > 0 && waitpid(pid, &status, 0) == pid);
        if (!WIFEXITED(status) || WEXITSTATUS(status)) printf("host %zu (pools %d, cap %u) failed\n", i,
                                                              kHosts[i].pools, kHosts[i].cap);
        T_CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0);
    }
    return T_DONE();
#endif
}
