// SPDX-License-Identifier: GPL-3.0-or-later
// The second reference of the differential tests (tests/diff/native.py): the guest instructions executed by this
// machine's own AArch64 CPU (an Apple silicon Mac: the host ISA is the guest's), from the same states as Unicorn.
//
// argv: buf.bin cases.bin out.bin code.bin codebase tests.bin
// code.bin is the tests' code image at codebase; tests.bin has per test (pc, words, data address, data bytes). The
// code region is filled with BRK except the running test's words, so wherever its branches go, execution stops at
// the next instruction it would run (BRK, or a fault outside the region); a PC-relative load's data (data address,
// bytes) is copied from the image for its test.
//
// A case runs in a signal handler's context switch: BRK (enter) traps, the handler loads the case's registers (X0-X30,
// SP, NZCV, V0-V31, FPCR, FPSR) into the interrupted context and resumes at the test's pc; the instruction runs on the
// CPU; the next trap (the BRK after it, or a fault) stores the registers and resumes the runner where it entered.
// Records match harness.c's Out, with the signal that stopped the case in the last word.
//
// X18: macOS zeroes it on the way back to user mode, so the handler cannot set it; a trampoline at the end of the code
// region loads it (LDR literal from a data page after the region) and branches to the test.
#if !defined(__aarch64__) || !defined(__APPLE__)
#error "native.c runs AArch64 code natively: an Apple silicon Mac"
#endif
#define _XOPEN_SOURCE 700
#define _DARWIN_C_SOURCE
#include <libkern/OSCacheControl.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/time.h>
#include <sys/ucontext.h>
#include <unistd.h>

#define BUF 0x7200000000ull
#define BUF_SIZE 0x40000
#define BRK_STOP 0xD42AAAA0u   // brk #0x5555

struct In { uint64_t k, fpcr, x[32], sp, nzcv; __uint128_t v[32]; uint64_t memchk, stubs, fpsr, pcmode; };
struct Out { uint64_t x[32], sp, nzcv, pc, mem; __uint128_t v[32]; uint64_t fpsr, sig; };
struct Test { uint64_t pc, words, daddr, dbytes; };

static struct In g_in;
static struct Out g_out;
static enum { IDLE, RUN } g_phase;
static _STRUCT_MCONTEXT64 g_saved;
static uint64_t g_tramp;
static volatile uint64_t *g_x18;

static void handler(int sig, siginfo_t *si, void *ctx) {
    ucontext_t *uc = ctx;
    _STRUCT_MCONTEXT64 *m = uc->uc_mcontext;
    if (sig == SIGALRM && g_phase == IDLE) return;   // the watchdog between cases
    if (g_phase == IDLE) {
        if (sig != SIGTRAP) {   // a fault of the runner itself
            fprintf(stderr, "native: signal %d at %llx outside a case\n", sig, (unsigned long long)m->__ss.__pc);
            _exit(3);
        }
        g_saved = *m;
        for (int i = 0; i < 29; i++) m->__ss.__x[i] = g_in.x[i];
        m->__ss.__fp = g_in.x[29];
        m->__ss.__lr = g_in.x[30];
        m->__ss.__sp = g_in.sp;
        *g_x18 = g_in.x[18];
        m->__ss.__pc = g_tramp;   // ldr x18, [data]; b <test>
        m->__ss.__cpsr = (m->__ss.__cpsr & 0x0fffffffu) | (uint32_t)(g_in.nzcv & 0xf0000000u);
        memcpy(m->__ns.__v, g_in.v, sizeof g_in.v);
        m->__ns.__fpsr = (uint32_t)g_in.fpsr;
        m->__ns.__fpcr = (uint32_t)g_in.fpcr;
        g_phase = RUN;
        return;
    }
    for (int i = 0; i < 29; i++) g_out.x[i] = m->__ss.__x[i];
    g_out.x[29] = m->__ss.__fp;
    g_out.x[30] = m->__ss.__lr;
    g_out.sp = m->__ss.__sp;
    g_out.nzcv = m->__ss.__cpsr & 0xf0000000u;
    g_out.pc = m->__ss.__pc;
    if (sig == SIGSEGV || sig == SIGBUS) g_out.mem = (uint64_t)si->si_addr;   // where it faulted (main resets mem)
    memcpy(g_out.v, m->__ns.__v, sizeof g_out.v);
    g_out.fpsr = m->__ns.__fpsr;
    g_out.sig = (uint64_t)sig;
    *m = g_saved;
    m->__ss.__pc += 4;   // past the entering BRK
    g_phase = IDLE;
}

static void *map_at(uint64_t addr, size_t len, int prot) {
    void *p = mmap((void *)addr, len, prot, MAP_PRIVATE | MAP_ANON | MAP_FIXED, -1, 0);
    if (p != (void *)addr) {
        fprintf(stderr, "map %llx failed\n", (unsigned long long)addr);
        exit(1);
    }
    return p;
}

static void *slurp(const char *path, size_t *n) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    fseek(f, 0, SEEK_END);
    *n = (size_t)ftell(f);
    fseek(f, 0, SEEK_SET);
    void *p = malloc(*n + 1);
    if (fread(p, 1, *n, f) != *n) { perror(path); exit(1); }
    fclose(f);
    return p;
}

static uint32_t crc_tab[256];
static uint32_t crc32_buf(const uint8_t *p, size_t n) {
    uint32_t c = 0xffffffffu;
    for (size_t i = 0; i < n; i++) c = crc_tab[(c ^ p[i]) & 0xff] ^ (c >> 8);
    return c ^ 0xffffffffu;
}

int main(int argc, char **argv) {
    if (argc != 7) {
        fprintf(stderr, "usage: %s buf.bin cases.bin out.bin code.bin codebase tests.bin\n", argv[0]);
        return 2;
    }
    for (uint32_t i = 0; i < 256; i++) {
        uint32_t c = i;
        for (int k = 0; k < 8; k++) c = c & 1 ? (c >> 1) ^ 0xEDB88320u : c >> 1;
        crc_tab[i] = c;
    }
    size_t nbuf, ncode, ntests_b;
    uint8_t *buf0 = slurp(argv[1], &nbuf);
    uint32_t *image = slurp(argv[4], &ncode);
    struct Test *tests = slurp(argv[6], &ntests_b);
    uint64_t ntests = ntests_b / sizeof *tests, codebase = strtoull(argv[5], 0, 16);
    if (nbuf != BUF_SIZE) { fprintf(stderr, "buf.bin: %zu bytes\n", nbuf); return 1; }
    uint8_t *buf = map_at(BUF, BUF_SIZE, PROT_READ | PROT_WRITE);
    memcpy(buf, buf0, BUF_SIZE);
    size_t clen = (ncode + 64 + 0x3fff) & ~(size_t)0x3fff;
    uint32_t *code = map_at(codebase, clen, PROT_READ | PROT_WRITE);
    for (size_t i = 0; i < clen / 4; i++) code[i] = BRK_STOP;
    g_x18 = map_at(codebase + clen, 0x4000, PROT_READ | PROT_WRITE);
    g_tramp = codebase + clen - 16;
    uint32_t *tramp = &code[(g_tramp - codebase) / 4];
    tramp[0] = 0x58000000u | (uint32_t)(((codebase + clen - g_tramp) >> 2) << 5) | 18;   // ldr x18, <data page>
    mprotect(code, clen, PROT_READ | PROT_EXEC);

    static char altstack[1 << 16];
    stack_t ss = {.ss_sp = altstack, .ss_size = sizeof altstack};
    sigaltstack(&ss, 0);
    struct sigaction sa = {0};
    sa.sa_sigaction = handler;
    sa.sa_flags = SA_SIGINFO | SA_ONSTACK | SA_NODEFER | SA_RESTART;
    sigemptyset(&sa.sa_mask);
    sigaddset(&sa.sa_mask, SIGALRM);   // the watchdog never lands inside the handler's switch
    for (int s = 0; s < 3; s++) sigaction((int[]){SIGTRAP, SIGSEGV, SIGBUS}[s], &sa, 0);
    sigaction(SIGILL, &sa, 0);
    sigaction(SIGFPE, &sa, 0);
    // A watchdog: a branch to itself (b ., or a register branch that lands on its own word) would never reach a BRK.
    // SIGALRM stops such a case (its record says so); between cases it is ignored.
    sigaction(SIGALRM, &sa, 0);
    struct itimerval it = {{0, 100000}, {0, 100000}};
    setitimer(ITIMER_REAL, &it, 0);

    FILE *f = fopen(argv[2], "rb"), *o = fopen(argv[3], "wb");
    if (!f || !o) return 1;
    struct In in;
    uint64_t cur = ~0ull;
    while (fread(&in, sizeof in, 1, f) == 1) {
        if (in.k >= ntests) { fprintf(stderr, "bad test index\n"); return 1; }
        struct Test *t = &tests[in.k];
        if (in.k != cur) {   // the region back to BRK, then this test's words and data
            mprotect(code, clen, PROT_READ | PROT_WRITE);
            if (cur != ~0ull) {
                struct Test *p = &tests[cur];
                for (uint64_t i = 0; i < p->words; i++) code[(p->pc - codebase) / 4 + i] = BRK_STOP;
                for (uint64_t a = p->daddr & ~3ull; a < p->daddr + p->dbytes; a += 4) code[(a - codebase) / 4] = BRK_STOP;
            }
            for (uint64_t a = t->daddr & ~3ull; a < t->daddr + t->dbytes; a += 4)
                code[(a - codebase) / 4] = image[(a - codebase) / 4];
            for (uint64_t i = 0; i < t->words; i++) code[(t->pc - codebase) / 4 + i] = image[(t->pc - codebase) / 4 + i];
            code[(g_tramp - codebase) / 4 + 1] = 0x14000000u | (uint32_t)(((t->pc - (g_tramp + 4)) >> 2) & 0x3ffffff);
            mprotect(code, clen, PROT_READ | PROT_EXEC);
            sys_icache_invalidate(code, clen);
            cur = in.k;
        }
        g_in = in;
        // A kernel entry inside the case (a page fault on the code region's pages after mprotect: the trampoline,
        // the test, a branch target; or an interrupt) zeroes X18 on the way back to user mode: a case runs until two
        // runs in a row agree (at most 5), with the buffer as it was before each.
        static struct Out prev;
        for (int attempt = 0; attempt < 5; attempt++) {
            if (attempt) memcpy(buf, buf0, BUF_SIZE);
            memset(&g_out, 0, sizeof g_out);
            g_phase = IDLE;
            __builtin_debugtrap();   // the handler runs the case and comes back here
            if (attempt && !memcmp(&prev, &g_out, sizeof g_out)) break;
            prev = g_out;
        }
        uint64_t fault = g_out.mem;
        g_out.mem = in.memchk ? crc32_buf(buf, BUF_SIZE) : 0;
        if (g_out.sig == SIGSEGV || g_out.sig == SIGBUS) g_out.x[31] = fault;   // (X31 is not a register here)
        if (in.memchk) memcpy(buf, buf0, BUF_SIZE);
        fwrite(&g_out, sizeof g_out, 1, o);
    }
    fflush(o);
    fclose(o);
    return 0;
}
