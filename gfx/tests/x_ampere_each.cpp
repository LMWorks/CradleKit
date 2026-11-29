// SPDX-License-Identifier: GPL-3.0-or-later
// x_ampere_each IN.bin [FIRST_INDEX]: translates every 16-byte Ampere instruction of IN.bin on its own, as a compute
// program (a NOP, the instruction, EXIT, BRA to itself), and prints one line each: its index (from FIRST_INDEX), its
// opcode (bits 0-11), the translation's status and the reason of a refusal. A crash or a translation past 20 s prints
// CRASH with the signal (each instruction in a child process, where there is fork; in this process on Windows).
// ampere_opcode_table.py's table joins the lines to nvdisasm's names of the same encodings.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#ifndef _WIN32
#include <sys/wait.h>
#include <unistd.h>
#endif

#include "cradlegfx/shader.h"

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: x_ampere_each IN.bin [FIRST_INDEX]\n");
        return 2;
    }
    FILE *f = fopen(argv[1], "rb");
    if (!f) {
        perror(argv[1]);
        return 1;
    }
    const size_t off = argc > 2 ? strtoull(argv[2], 0, 0) : 0;
    std::vector<uint8_t> b;
    uint8_t buf[65536]; size_t n;
    while ((n = fread(buf, 1, sizeof buf, f)) > 0) b.insert(b.end(), buf, buf + n);
    CgShaderHost host{};   // (a host with every optional type)
    host.float16 = host.int8 = host.int16 = host.float64 = 1; host.fused_fma = 1; host.storage_alignment = 16;
    cg_shader_set_host(&host);
    for (size_t i = 0; i * 16 < b.size(); i++) {
        // NOP, the instruction, EXIT, BRA self (the NOP: a program may not start with a guarded instruction)
        uint8_t code[64];
        const uint32_t nop[4] = {0x00007918, 0, 0, 0x000fc000};
        memcpy(code, nop, 16);
        memcpy(code + 16, &b[i * 16], 16);
        const uint32_t exit_bra[2][4] = {{0x0000794d, 0x00000000, 0x03800000, 0x000fea00}, {0x00007947, 0xfffffff0, 0x0383ffff, 0x000fc000}};
        memcpy(code + 32, exit_bra, 32);
        uint8_t ctl[CG_SHADER_CONTROL_SIZE] = {};
        auto put32 = [&](uint32_t at, uint32_t v) { memcpy(ctl + at, &v, 4); };
        // (NVN 2's control section, shader.h: 64 code bytes, no constants of its own, a compute stage of 32 x 1 x 1
        // with 1 KiB of shared and 256 bytes of local memory, +0x50 a warp's)
        put32(0, 0x98761234); put32(4, 0xc9); put32(0x38, 64); put32(0x40, 64); put32(0x44, 64);
        uint16_t st = CG_SHADER_COMPUTE; memcpy(ctl + 0x56, &st, 2);
        put32(0x58, 32); put32(0x5c, 1); put32(0x60, 1); put32(0x64, 1024); put32(0x68, 256); put32(0x50, 256 * 32);
        CgShaderCode c = {ctl, code, 64, 0};
        uint64_t lo; memcpy(&lo, code + 16, 8);
        fflush(stdout);
#ifdef _WIN32
        {
#else
        pid_t pid = fork();
        if (pid == 0) {
            alarm(20);
#endif
            CgShaderResult *r = nullptr;
            CgShaderStatus s = cg_shader_translate(&c, nullptr, nullptr, 0, &r);
            printf("%zu\t%03llx\t%s\t%s\n", i + off, (unsigned long long)(lo & 0xfff), cg_shader_status_name(s), s ? cg_shader_reason(r) : "");
            fflush(stdout);
#ifdef _WIN32
        }
#else
            _exit(0);
        }
        int status = 0;
        waitpid(pid, &status, 0);
        if (!WIFEXITED(status)) printf("%zu\t%03llx\tCRASH\tsignal %d\n", i + off, (unsigned long long)(lo & 0xfff), WTERMSIG(status));
#endif
    }
}
