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

// One host: pools on or off, the cap. Returns the child's checks' result (0: all passed)
static int run(int pools, uint32_t cap) {
    CgShaderHost host;
    memset(&host, 0, sizeof host);
    host.texture_pools = (uint8_t)pools;
    host.max_storage_buffers = cap;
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
