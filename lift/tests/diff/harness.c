// SPDX-License-Identifier: GPL-3.0-or-later
// From DKB Recomp tests/diff/harness.c @ 465a0f1 (adapted from LAS Recomp, MIT).
// Runs lifted tests and writes the resulting CPU state per case.
// Shared by tests/diff/simd.py, atomic.py and intops.py; the expected state comes from Unicorn on the Python side.
//
// argv: buf.bin cases.bin out.bin image base [image base ...]
// Each image is mapped at its guest address (guest == host), the scratch buffer at BUF.
#include <stdio.h>
#include <stdlib.h>
#ifdef _WIN32
#include <windows.h>
#else
#include <sys/mman.h>
#endif

#define CPU_EXCL_DEFINE   // the exclusive monitor's table and stores (rt/excl.c in the game)
#include "cpu.h"

extern GuestFn tests[];
extern int ntests;

#define BUF 0x7200000000ull
#define BUF_SIZE 0x40000

#define PTR_LO (BUF + 0x8000)
#define PTR_SPAN 0x20000

#ifdef RT_DIRTY_MARKS
// options.dirty_marks: the dirty table of 2^20 pages (platform.h plat_win_mark masks guest addresses into it); after
// each case that checks memory, every page of the buffer whose bytes changed must be marked (a missed mark is reported
// as a memory difference). Marks on pages that did not change (a CAS that failed) are allowed.
#include "platform.h"
PLAT_WIN_DIRTY_TABLE(1ull << 32);
const uint8_t *plat_mirror_write_bitmap;
uint8_t plat_mirror_store_fence_required = 1;
PLAT_MIRROR_SLOW int plat_mirror_begin(uint64_t a, uint64_t n) { (void)a; (void)n; return 0; }
PLAT_MIRROR_SLOW void plat_mirror_end(int token, uint64_t a, uint64_t n) { (void)token; (void)a; (void)n; }
PLAT_MIRROR_SLOW void plat_mirror_late(uint64_t a, uint64_t n) { (void)a; (void)n; }
PLAT_MIRROR_SLOW void plat_mirror_complete(int token, uint64_t a, uint64_t n) { (void)token; (void)a; (void)n; }
int plat_mirror_touches(const uint8_t *bits, uint64_t a, uint64_t n) { (void)bits; (void)a; (void)n; return 0; }
uint64_t plat_win_dirty_mask = (1ull << 20) - 1;
#endif

static int g_stubs;            // In.stubs of the running case
static uint64_t g_stub_h;      // digest of every call's state so far
static int g_pcmode, g_pc_set; // In.pcmode: the case's PC is the first one rt_dispatch sees (tests/diff/backend.py)
static uint64_t g_pc;

static uint64_t splitmix(uint64_t z) {
    z += 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static uint64_t mix(uint64_t h, uint64_t w) { return (h ^ w) * 0x100000001B3ull; }

// The callee of every call in a function under test (DKB's tests/diff/func.py); Runner.stub there is the same function on the
// Unicorn side. Folds the target, X0-X30, SP and V0-V7 into a digest, so a register the caller left unwritten at the
// call changes it, then sets X0-X18, NZCV and V0-V7 from the digest, so a caller reading a register it held across
// the call sees a value the callee could have left. X0-X7 mostly get pointers into the scratch buffer. The digest
// and the call count go to the top of the scratch buffer, which the memory check covers.
static void rt_stub(Cpu *c, uint64_t target) {
    uint64_t h = mix(g_stub_h, target);
    for (int i = 0; i < 31; i++) h = mix(h, c->x[i]);
    h = mix(h, c->sp);
    for (int i = 0; i < 8; i++) h = mix(mix(h, (uint64_t)c->v[i]), (uint64_t)(c->v[i] >> 64));
    g_stub_h = h;
    for (int i = 0; i < 19; i++) {
        uint64_t s = splitmix(h + i);
        c->x[i] = i < 8 && (s & 3) ? PTR_LO + ((s >> 4) % (PTR_SPAN / 16)) * 16 : s;
    }
    c->nzcv = splitmix(h + 19) >> 60 << 28;
    for (int i = 0; i < 8; i++)
        c->v[i] = (__uint128_t)splitmix(h + 33 + 2 * i) << 64 | splitmix(h + 32 + 2 * i);
    uint64_t *slot = (uint64_t *)(uintptr_t)(BUF + BUF_SIZE - 16);
    slot[0]++;
    slot[1] = h;
}

void rt_dispatch(Cpu *c) {
    if (g_pcmode && !g_pc_set) {
        g_pc_set = 1;
        g_pc = c->pc;
    }
    if (g_stubs) rt_stub(c, c->pc);
}
#if RT_ABI_PINNED
// options.abi = 'pinned' (func.py --option abi=pinned; rt_abi.h is in its work folder): the lifted code's indirect
// branches, with the guest registers stored into the Cpu for the stub as rt/dispatch.c does for a host function
RT_PIN_FN(rt_dispatch_p) {
    RT_PIN_STORE(c);
    if (g_stubs) rt_stub(c, c->pc);
    return c->x[0];
}
#endif
void rt_stub_call(Cpu *c, uint64_t target) { rt_stub(c, target); }
void rt_spin_gate(Cpu *c, uint64_t head) { (void)c; (void)head; }
// gen.py lifts a setjmp call as rt_setjmp_arm then the host setjmp; nothing longjmps here, so arming is a no-op.
void rt_setjmp_arm(Cpu *c, void *jb) { (void)c; (void)jb; }
void rt_svc(Cpu *c, uint32_t imm, uint64_t pc) { (void)c; (void)imm; (void)pc; }
void rt_brk(Cpu *c, uint32_t imm, uint64_t pc) { (void)c; (void)imm; (void)pc; abort(); }
void rt_udf(Cpu *c, uint64_t pc) { (void)c; (void)pc; abort(); }
uint64_t rt_ticks(void) { return 0; }
uint32_t rt_tick_hz(void) { return 19200000u; }   // CNTFRQ_EL0 under options.cntfrq's default; Unicorn reads 0 or its own
void rt_sj_owner(Cpu *c, GuestFn body, uint64_t lo, uint64_t hi) { (void)lo; (void)hi; body(c); }
volatile int g_fnprof;
void fnprof_hit(uint64_t addr, uint64_t lr, uint64_t x0) { (void)addr; (void)lr; (void)x0; }

static void *map_at(uint64_t addr, size_t len) {
    len = (len + 0xffff) & ~(size_t)0xffff;
#ifdef _WIN32
    void *p = VirtualAlloc((void *)addr, len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
#else
    void *p = mmap((void *)addr, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON | MAP_FIXED, -1, 0);
#endif
    if (p != (void *)addr) {
        fprintf(stderr, "map %llx (+%zx) failed\n", (unsigned long long)addr, len);
        exit(1);
    }
    return p;
}

static void *load_at(const char *path, uint64_t addr) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    fseek(f, 0, SEEK_END);
    size_t size = (size_t)ftell(f);
    fseek(f, 0, SEEK_SET);
    void *p = map_at(addr, size);
    if (fread(p, 1, size, f) != size) { perror(path); exit(1); }
    fclose(f);
    return p;
}

static uint32_t crc_tab[256];
static uint32_t crc32_buf(const uint8_t *p, size_t n) {
    uint32_t c = 0xffffffffu;
    for (size_t i = 0; i < n; i++) c = crc_tab[(c ^ p[i]) & 0xff] ^ (c >> 8);
    return c ^ 0xffffffffu;
}

// Layouts match IN_FMT / OUT_FMT in tests/diff/common.py.
struct In { uint64_t k, fpcr, x[32], sp, nzcv; __uint128_t v[32]; uint64_t memchk, stubs, fpsr, pcmode; };
struct Out { uint64_t x[32], sp, nzcv, pc, mem; __uint128_t v[32]; uint64_t fpsr, pad; };

int main(int argc, char **argv) {
    if (argc < 6 || (argc - 4) % 2) {
        fprintf(stderr, "usage: %s buf.bin cases.bin out.bin image base [image base ...]\n", argv[0]);
        return 2;
    }
    for (uint32_t i = 0; i < 256; i++) {
        uint32_t c = i;
        for (int k = 0; k < 8; k++) c = c & 1 ? (c >> 1) ^ 0xEDB88320u : c >> 1;
        crc_tab[i] = c;
    }
    // host = guest + RT_MEM_BASE (options.mem_base; 0 by default): the lifted code adds it to every access
    for (int i = 4; i < argc; i += 2) load_at(argv[i], strtoull(argv[i + 1], 0, 16) + (uint64_t)RT_MEM_BASE);
    uint8_t *buf = map_at(BUF + (uint64_t)RT_MEM_BASE, BUF_SIZE);
    FILE *bf = fopen(argv[1], "rb");
    if (!bf || fread(buf, 1, BUF_SIZE, bf) != BUF_SIZE) { perror(argv[1]); return 1; }
    fclose(bf);
    uint8_t *pristine = malloc(BUF_SIZE);
    memcpy(pristine, buf, BUF_SIZE);

    FILE *f = fopen(argv[2], "rb"), *o = fopen(argv[3], "wb");
    if (!f || !o) return 1;
    // Keep the register copies aligned for 256-bit AVX moves. Under Rosetta, an unaligned move into this
    // static storage lost data when it straddled the end of the file-backed part of the data segment.
    _Alignas(32) static struct In in;
    _Alignas(32) static struct Out out;
    _Alignas(32) static Cpu c;
    // --ubsan (common.ubsan_reports): each case's test index on stderr before it runs, so a report names its test
    int mark = getenv("CRADLE_CASE_MARK") != NULL;
    while (fread(&in, sizeof in, 1, f) == 1) {
        if (in.k >= (uint64_t)ntests) { fprintf(stderr, "bad test index %llu\n", (unsigned long long)in.k); return 1; }
        if (mark) fprintf(stderr, "@case %llu\n", (unsigned long long)in.k);
        memset(&c, 0, sizeof c);
        memcpy(c.x, in.x, sizeof c.x);
        c.sp = in.sp;
        c.nzcv = in.nzcv;
        c.fpcr = in.fpcr;
        c.fpsr = in.fpsr;   // options.fpsr: the cumulative bits before the instruction
        rt_fpcr_sync(&c);
        memcpy(c.v, in.v, sizeof c.v);
        c.excl_addr = ~0ull;
        g_stubs = (int)in.stubs;
        g_stub_h = 0;
        g_pcmode = (int)in.pcmode;
        g_pc_set = 0;
#if RT_ABI_PINNED
        {   // as rt/dispatch.c's rt_dispatch enters lifted code: X0 is the value, the pinned callee-saved registers
            // are as they went in (AAPCS64; the lifted code does not store them at its return)
            Cpu *cp = &c;
            RT_PIN_KS_SAVE(cp);
            cp->x[0] = ((RtPinFn)tests[in.k])(cp, RT_PIN_ARGS(cp));
            RT_PIN_KS_RESTORE(cp);
        }
#else
        tests[in.k](&c);
#endif
        memcpy(out.x, c.x, sizeof out.x);
        out.sp = c.sp;
        out.nzcv = c.nzcv & 0xf0000000ull;
        // function-form tests (In.pcmode): where the function left to, ~0 when it returned
        out.pc = g_pcmode ? (g_pc_set ? g_pc : ~0ull) : c.pc;
        out.mem = 0;
        if (in.memchk) {
            out.mem = crc32_buf(buf, BUF_SIZE);
#ifdef RT_DIRTY_MARKS
            for (uint64_t off = 0; off < BUF_SIZE; off++) {
                uint64_t page = ((BUF + off) >> 12) & plat_win_dirty_mask;
                if (buf[off] != pristine[off] && !plat_win_dirty_table[page]) {
                    fprintf(stderr, "case %llu: page %llx written but not marked\n", (unsigned long long)in.k,
                            (unsigned long long)(BUF + off));
                    out.mem = ~out.mem;
                    break;
                }
            }
            for (uint64_t off = 0; off < BUF_SIZE; off += 4096) plat_win_dirty_table[((BUF + off) >> 12) & plat_win_dirty_mask] = 0;
#endif
            memcpy(buf, pristine, BUF_SIZE);
        }
        memcpy(out.v, c.v, sizeof out.v);
        out.fpsr = c.fpsr;
        fwrite(&out, sizeof out, 1, o);
        // Flushed per case so a crash leaves the completed cases readable.
        fflush(o);
    }
    fclose(o);
    return 0;
}
