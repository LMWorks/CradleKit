// SPDX-License-Identifier: GPL-3.0-or-later
// The Windows backend's virtual memory without a game: fixed reservations, commit, protection, decommit, the write
// watch, DKB's lazy heap, Orbitals' lazy hook, the probe, watch, fault and fault-return hooks, and the crash hook (in
// a child process, which the crash ends). Reservations sit at 16 TiB: the default link has high-entropy ASLR, which
// takes [512 GiB, 1 TiB) in about half of all launches.
#ifdef _WIN32
#include <stdlib.h>
#include <string.h>
#include <windows.h>

#include "platform.h"
#include "t.h"

#define BASE (16ull << 40)
#define PAGE 4096ull
#define KIB64 0x10000ull
#define MIB (1ull << 20)

static uint64_t rd64(uint64_t a) { return *(volatile uint64_t *)(uintptr_t)a; }
static void wr64(uint64_t a, uint64_t v) { *(volatile uint64_t *)(uintptr_t)a = v; }

// ---- reserve, commit, protect, decommit, state, write watch
static void basic(void) {
    const uint64_t n = 64 * MIB;
    T_CHECK(plat_mem_reserve(BASE, n, 1));
    T_CHECK(!plat_mem_reserve(BASE, n, 0));   // taken
    uint64_t end = 0;
    T_EQ_U64(plat_mem_state(BASE, BASE + n, &end), (uint64_t)(int64_t)PLAT_MEM_RESERVED);
    T_EQ_U64(end, BASE + n);
    T_CHECK(plat_mem_commit(BASE, KIB64));
    T_EQ_U64(plat_mem_state(BASE, BASE + n, &end), PLAT_PROT_RW);
    T_EQ_U64(end, BASE + KIB64);
    T_EQ_U64(plat_mem_state(BASE + KIB64, BASE + n, &end), (uint64_t)(int64_t)PLAT_MEM_RESERVED);
    wr64(BASE + 8, 0x1234);
    T_CHECK(plat_mem_protect(BASE, PAGE, PLAT_PROT_READ));
    T_EQ_U64(plat_mem_state(BASE, BASE + n, &end), PLAT_PROT_READ);
    T_EQ_U64(end, BASE + PAGE);
    T_EQ_U64(rd64(BASE + 8), 0x1234);
    T_CHECK(plat_mem_protect(BASE, PAGE, PLAT_PROT_NONE));
    T_EQ_U64(plat_mem_state(BASE, BASE + n, &end), PLAT_PROT_NONE);
    T_CHECK(!plat_mem_readable(BASE, 8));
    T_CHECK(plat_mem_protect(BASE, PAGE, PLAT_PROT_RW));
    T_CHECK(plat_mem_readable(BASE, KIB64));
    T_CHECK(!plat_mem_readable(BASE, KIB64 + 1));   // runs into the reserved page after
    uint64_t v = 0;
    T_CHECK(plat_mem_read(BASE + 8, &v, 8) && v == 0x1234);
    T_CHECK(!plat_mem_read(BASE + KIB64, &v, 8));
    T_CHECK(plat_mem_decommit(BASE, KIB64));
    T_EQ_U64(plat_mem_state(BASE, BASE + n, &end), (uint64_t)(int64_t)PLAT_MEM_RESERVED);
    T_CHECK(plat_mem_commit(BASE, KIB64));
    T_EQ_U64(rd64(BASE + 8), 0);   // decommitted pages read zero again
    T_EQ_U64(plat_mem_state(BASE + (64ull << 30), BASE + (65ull << 30), &end), (uint64_t)(int64_t)PLAT_MEM_FREE);

    // The write watch reports exactly the pages written, in address order, and starts over after a reset.
    T_CHECK(plat_mem_commit(BASE, 16 * PAGE));
    uint64_t pages[64];
    plat_mem_written(BASE, n, pages, 64, 1);   // reset
    T_EQ_U64(plat_mem_written(BASE, n, pages, 64, 0), 0);
    wr64(BASE + 7 * PAGE + 16, 1);
    wr64(BASE + 0 * PAGE, 1);
    wr64(BASE + 3 * PAGE + 4000, 1);
    uint64_t got = plat_mem_written(BASE, n, pages, 64, 1);
    T_EQ_U64(got, 3);
    if (got == 3) {
        T_EQ_U64(pages[0], BASE);
        T_EQ_U64(pages[1], BASE + 3 * PAGE);
        T_EQ_U64(pages[2], BASE + 7 * PAGE);
    }
    T_EQ_U64(plat_mem_written(BASE, n, pages, 64, 0), 0);
    T_EQ_U64(plat_mem_written(BASE, n, pages, 0, 0), 0);
    // An unwatched reservation is not tracked.
    T_CHECK(plat_mem_reserve(BASE + n, MIB, 0));
    T_EQ_U64(plat_mem_written(BASE + n, MIB, pages, 64, 0), UINT64_MAX);

    // reserve_in: the lowest free aligned range.
    uint64_t at = 0;
    T_CHECK(plat_mem_reserve_in(BASE, BASE + 256 * MIB, MIB, MIB, 0, &at));
    T_EQ_U64(at, BASE + n + MIB);
    T_CHECK(!plat_mem_reserve_in(BASE, BASE + n, MIB, MIB, 0, &at));   // all taken

    void *p = plat_mem_alloc(3 * PAGE);
    T_CHECK(p && ((volatile char *)p)[2 * PAGE + 5] == 0);
    void *q = plat_aligned_alloc(100, 256);
    T_CHECK(q && ((uintptr_t)q & 255) == 0);
    plat_aligned_free(q);
    T_EQ_U64(plat_mem_populated(BASE, PAGE, NULL, 0), UINT64_MAX);
    T_CHECK(!plat_mem_poke(BASE, &v, 8));
    T_CHECK(plat_mem_peek(&v, BASE + 8, 8) && v == 0);
    T_CHECK(!plat_mem_seal(BASE, PAGE, 1) && !plat_mem_access_hook(NULL));
    PlatVmStat st[PLAT_VM_N];
    plat_vm_stats(st);
    T_CHECK(st[PLAT_VM_STATE].calls >= 5 && st[PLAT_VM_PROTECT].calls >= 3 && st[PLAT_VM_READABLE].calls >= 3);
    plat_vm_stats(st);
    T_EQ_U64(st[PLAT_VM_STATE].calls, 0);
    T_CHECK(plat_mem_resident(BASE, 16 * PAGE) >= 3 * PAGE);
}

// ---- DKB's lazy heap: a fault on a reserved page of the range commits its chunk
#define LAZY (BASE + (1ull << 30))
#define LAZY_N (256 * MIB)

static volatile int commit_hook_pre, commit_hook_post;
static void lazy_commit_seen(uint64_t addr, uint64_t size, int post) {
    (void)addr, (void)size;
    if (post) commit_hook_post++;
    else commit_hook_pre++;
}

static void lazy_heap(void) {
    T_CHECK(plat_mem_reserve(LAZY, LAZY_N, 0));
    plat_mem_lazy_commit_hook(lazy_commit_seen);
    plat_mem_lazy(LAZY, LAZY_N);
    uint64_t f0 = plat_mem_lazy_faults(), end;
    int known = -1;
    T_EQ_U64(plat_mem_lazy_run(LAZY, LAZY + 4 * KIB64, &known), LAZY + 4 * KIB64);
    T_EQ_U64(known, 0);
    T_CHECK(plat_mem_readable(LAZY + 5 * MIB, 64));   // a reserved page of the lazy heap reads as zero
    T_EQ_U64(rd64(LAZY + KIB64 + 0x2340), 0);         // a read commits the chunk
    T_EQ_U64(plat_mem_lazy_faults(), f0 + 1);
    T_EQ_U64(plat_mem_state(LAZY + KIB64, LAZY + LAZY_N, &end), PLAT_PROT_RW);
    T_EQ_U64(end, LAZY + 2 * KIB64);
    T_CHECK(commit_hook_pre == 1 && commit_hook_post == 1);
    T_EQ_U64(plat_mem_lazy_run(LAZY + KIB64, LAZY + 4 * KIB64, &known), LAZY + 2 * KIB64);
    T_EQ_U64(known, 1);
    wr64(LAZY + 3 * KIB64 + 8, 77);   // a write too
    T_EQ_U64(rd64(LAZY + 3 * KIB64 + 8), 77);
    T_EQ_U64(plat_mem_lazy_faults(), f0 + 2);
    // A larger chunk commits a larger aligned run.
    plat_mem_lazy_chunk(MIB);
    T_EQ_U64(rd64(LAZY + 9 * MIB + 0x5000), 0);
    T_EQ_U64(plat_mem_state(LAZY + 9 * MIB, LAZY + LAZY_N, &end), PLAT_PROT_RW);
    T_EQ_U64(end, LAZY + 10 * MIB);
    plat_mem_lazy_chunk(0);   // clamped to 64 KiB
    // plat_mem_read commits what it reads in the heap.
    uint64_t v = 1;
    T_CHECK(plat_mem_read(LAZY + 20 * MIB, &v, 8) && v == 0);
    T_EQ_U64(plat_mem_state(LAZY + 20 * MIB, LAZY + LAZY_N, &end), PLAT_PROT_RW);
    plat_mem_lazy_mark(LAZY + 30 * MIB, LAZY + 30 * MIB + 2 * KIB64);
    T_EQ_U64(plat_mem_lazy_run(LAZY + 30 * MIB, LAZY + 31 * MIB, &known), LAZY + 30 * MIB + 2 * KIB64);
    T_EQ_U64(known, 1);
    uint64_t at;
    T_EQ_U64(plat_mem_lazy_failure(&at), 0);
    // A PAGE_NOACCESS committed page in the heap is not the heap's to fix: no hook takes it (checked by the crash child).
    plat_mem_lazy(LAZY, 0);   // the heap shrinks to nothing
    plat_mem_lazy_commit_hook(NULL);
}

// ---- Orbitals' lazy hook: reads and writes of a reserved page go to it first
#define OLAZY (BASE + (2ull << 30))
static volatile int olazy_calls;
static int olazy(uint64_t addr) {
    if (addr < OLAZY || addr >= OLAZY + 16 * MIB) return 0;
    olazy_calls++;
    return plat_mem_commit(addr & ~(KIB64 - 1), KIB64);
}

// ---- the write-fault hooks
#define HOOKED (BASE + (3ull << 30))
static volatile int fault_calls, watch_calls, ret_calls, probe_calls;
static volatile uint64_t watch_rip;
static int fault_fix(uint64_t addr) {
    if (addr < HOOKED || addr >= HOOKED + 16 * MIB) return 0;
    fault_calls++;
    return plat_mem_commit(addr & ~(PAGE - 1), PAGE);   // reserved-but-uncommitted: committed here
}
static int watch_fix(uint64_t addr, uint64_t rip) {
    if (addr < HOOKED + 8 * MIB || addr >= HOOKED + 16 * MIB) return 0;
    watch_calls++;
    watch_rip = rip;
    return plat_mem_protect(addr & ~(PAGE - 1), PAGE, PLAT_PROT_RW);
}
static void ret_seen(uint64_t *rip) { (void)rip, ret_calls++; }
static int probe_fix(uint64_t addr, int write, uint64_t rip) {
    (void)rip;
    if (addr < HOOKED + 12 * MIB || addr >= HOOKED + 13 * MIB) return 0;
    probe_calls++;
    (void)write;
    return plat_mem_protect(addr & ~(PAGE - 1), PAGE, PLAT_PROT_RW);
}
static int probe_marked(uint64_t addr, uint64_t n) { return addr >= HOOKED + 12 * MIB && addr + n <= HOOKED + 13 * MIB; }
static volatile int released;
static void probe_release(uint64_t addr, uint64_t n, uintptr_t caller) {
    (void)caller;
    if (probe_marked(addr, n)) released++, plat_mem_protect(addr & ~(PAGE - 1), PAGE, PLAT_PROT_RW);
}

static void hooks(void) {
    T_CHECK(plat_mem_reserve(OLAZY, 16 * MIB, 0));
    plat_mem_lazy_hook(olazy);
    T_EQ_U64(rd64(OLAZY + 0x30008), 0);   // read of a reserved page
    wr64(OLAZY + 5 * MIB, 9);              // write of a reserved page
    T_EQ_U64(rd64(OLAZY + 5 * MIB), 9);
    T_EQ_U64(olazy_calls, 2);
    plat_mem_lazy_hook(NULL);

    T_CHECK(plat_mem_reserve(HOOKED, 16 * MIB, 0));
    plat_mem_fault_hook(fault_fix);
    plat_mem_fault_ret_hook(ret_seen);
    wr64(HOOKED + 0x1008, 5);   // a write to a reserved, uncommitted page goes to the fault hook
    T_EQ_U64(rd64(HOOKED + 0x1008), 5);
    T_EQ_U64(fault_calls, 1);
    T_EQ_U64(ret_calls, 1);
    // A read-only page: the watch hook sees the write first, with the faulting instruction.
    T_CHECK(plat_mem_commit(HOOKED + 8 * MIB, PAGE) && plat_mem_protect(HOOKED + 8 * MIB, PAGE, PLAT_PROT_READ));
    plat_mem_watch_hook(watch_fix);
    wr64(HOOKED + 8 * MIB + 16, 6);
    T_EQ_U64(rd64(HOOKED + 8 * MIB + 16), 6);
    T_CHECK(watch_calls == 1 && watch_rip != 0 && fault_calls == 1);
    plat_mem_watch_hook(NULL);
    // DKB's probe hooks: a read of a guarded PAGE_NOACCESS page goes to the probe first; plat_mem_readable counts the
    // marked pages, and plat_mem_read releases them before the kernel reads.
    T_CHECK(plat_mem_commit(HOOKED + 12 * MIB, 2 * PAGE) && plat_mem_protect(HOOKED + 12 * MIB, 2 * PAGE, PLAT_PROT_NONE));
    T_CHECK(!plat_mem_readable(HOOKED + 12 * MIB, 8));
    plat_mem_probe_hooks(probe_fix, probe_marked, probe_release);
    T_CHECK(plat_mem_readable(HOOKED + 12 * MIB, 8));
    T_EQ_U64(rd64(HOOKED + 12 * MIB + 8), 0);
    T_EQ_U64(probe_calls, 1);
    uint64_t v;
    T_CHECK(plat_mem_read(HOOKED + 12 * MIB + PAGE, &v, 8) && v == 0);   // the release made it readable
    T_EQ_U64(released, 1);
    plat_mem_probe_hooks(NULL, NULL, NULL);
    plat_mem_fault_ret_hook(NULL);
    T_EQ_U64(ret_calls, 3);   // fault, watch and probe continues
}

// ---- crashes, in a child: the hook fires for a read of reserved, uncommitted memory, and for abort
static void on_crash(const PlatCrash *c) {
    printf("crash what=[%s] code=%#x access=%d addr=%#llx module=[%s] offset=%#llx nframes=%d\n", c->what, c->code,
           c->access, (unsigned long long)c->addr, c->module ? c->module : "(exe)", (unsigned long long)c->offset,
           c->nframes);
    uint64_t regs[16], stack[32];
    uint8_t insn[16];
    uint32_t ni = 0, ns = 0;
    int have = plat_crash_host_context(regs, insn, &ni, stack, &ns);
    printf("context=%d insn=%u stack=%u rsp_ok=%d\n", have, ni, ns, have && regs[4] != 0);
    const char *dump = getenv("CRADLEKIT_TEST_DUMP") ? plat_crash_dump() : NULL;
    if (dump) printf("dump=[%s]\n", dump);
    fflush(stdout);
    plat_exit(71);
}

static int crash_child(const char *mode) {
    plat_crash_hook(on_crash);
    if (!strcmp(mode, "read")) {
        T_CHECK(plat_mem_reserve(BASE + (4ull << 30), MIB, 0));
        printf("value %llu\n", (unsigned long long)rd64(BASE + (4ull << 30) + 0x40));
    } else if (!strcmp(mode, "abort")) {
        abort();
    } else if (!strcmp(mode, "wild")) {
        void (*volatile fn)(void) = (void (*)(void))(uintptr_t)(BASE + (5ull << 30));
        fn();
    }
    printf("not crashed\n");
    return 3;
}

static void crashes(void) {
    static char out[4096];
    int code = plat_run_self("CRADLEKIT_TEST_CRASH", "read", out, sizeof out, 30000);
    T_EQ_U64(code, 71);
    char want[128];
    snprintf(want, sizeof want, "access=0 addr=%#llx module=[(exe)]", (unsigned long long)(BASE + (4ull << 30) + 0x40));
    T_CHECK(strstr(out, "what=[access violation] code=0xc0000005") && strstr(out, want));
    T_CHECK(strstr(out, "context=1 insn=16 stack=32 rsp_ok=1"));
    if (code != 71 || !strstr(out, want) || !strstr(out, "context=1 insn=16 stack=32")) fprintf(stderr, "child said: %s\n", out);

    code = plat_run_self("CRADLEKIT_TEST_CRASH", "wild", out, sizeof out, 30000);
    T_EQ_U64(code, 71);
    T_CHECK(strstr(out, "access=8") && strstr(out, "module=[no module]"));
    if (code != 71) fprintf(stderr, "child said: %s\n", out);

    code = plat_run_self("CRADLEKIT_TEST_CRASH", "abort", out, sizeof out, 30000);
    T_EQ_U64(code, 71);
    T_CHECK(strstr(out, "what=[abort]") && strstr(out, "module=[(exe)]") && !strstr(out, "nframes=0"));
    T_CHECK(strstr(out, "context=0"));
    if (code != 71) fprintf(stderr, "child said: %s\n", out);

    // The minidump: written beside the executable in logs\, then removed with its folder.
    plat_setenv("CRADLEKIT_TEST_DUMP", "1");
    code = plat_run_self("CRADLEKIT_TEST_CRASH", "read", out, sizeof out, 60000);
    plat_setenv("CRADLEKIT_TEST_DUMP", NULL);
    T_EQ_U64(code, 71);
    const char *d = strstr(out, "dump=[");
    T_CHECK(d != NULL);
    if (d) {
        char path[1024];
        snprintf(path, sizeof path, "%s", d + 6);
        char *e = strchr(path, ']');
        if (e) *e = 0;
        T_CHECK(plat_file_size(path) > 1000);
        plat_file_delete(path);
        char *sep = plat_last_sep(path);
        if (sep) *sep = 0;
        T_EQ_U64(plat_fs_rmdir(path), PLAT_FS_OK);
    } else {
        fprintf(stderr, "child said: %s\n", out);
    }
}

int main(void) {
    char mode[16];
    if (plat_getenv("CRADLEKIT_TEST_CRASH", mode, sizeof mode)) return crash_child(mode);
    basic();
    lazy_heap();
    hooks();
    crashes();
    return T_DONE();
}
#else
int main(void) { return 0; }
#endif
