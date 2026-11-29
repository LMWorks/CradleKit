// SPDX-License-Identifier: GPL-3.0-or-later
// rt/dispatch.c against its contract: the flat table finds every function start of two modules, host functions
// registered outside the modules, the hostfn window, a setjmp owner's resume (RT_DISPATCH_SJLJ), and the fatal
// paths for a misaligned pc, a pc between functions and a pc outside every module. The runtime's side
// (dispatch_runtime.h) is stubbed here: plat_mem_* with mmap, the kernel calls as counters.
#include <setjmp.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>

#include "dispatch.h"
#include "dispatch_runtime.h"

static int checks, fails;
#define CHECK(c) do { checks++; if (!(c)) { fails++; fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #c); } } while (0)

void *plat_mem_alloc(size_t n) {
    void *p = mmap(0, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    return p == MAP_FAILED ? 0 : p;
}
int plat_mem_protect(uint64_t addr, uint64_t n, int prot) {
    return mprotect((void *)(uintptr_t)addr, n, prot == PLAT_PROT_READ ? PROT_READ : PROT_READ | PROT_WRITE) == 0;
}
static int checkpoints, resumes;
static int *pending;   // the running thread's preempt request, which the checkpoint serves
void kern_checkpoint(void) { checkpoints++; if (pending) *pending = 0; }
void rt_sj_resume(Cpu *c) { if (c->pc == 0x7000001230ull) { resumes++; longjmp(*(jmp_buf *)c->sj, 2); } }
static jmp_buf fatal_jb;
static char fatal_msg[256];
void rt_fatal(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(fatal_msg, sizeof fatal_msg, fmt, ap);
    va_end(ap);
    longjmp(fatal_jb, 1);
}
void rt_fatal_guest(Cpu *c, const char *fmt, ...) {
    (void)c;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(fatal_msg, sizeof fatal_msg, fmt, ap);
    va_end(ap);
    longjmp(fatal_jb, 1);
}

static int last;
#define F(n) static void f##n(Cpu *c) { (void)c; last = n; }
F(1) F(2) F(3) F(4) F(5) F(6)
static void hostfn(Cpu *c) { last = 100 + (int)((c->pc - RT_HOSTFN_BASE) >> 4); }

static const uint64_t main_addrs[] = {0x7000000000ull, 0x7000000040ull, 0x7000001000ull};
static const GuestFn main_fns[] = {f1, f2, f3};
static const uint64_t sdk_addrs[] = {0x7002000000ull, 0x7002000010ull};
static const GuestFn sdk_fns[] = {f4, f5};

static int run(uint64_t pc) {
    Cpu c;
    memset(&c, 0, sizeof c);
    int preempt = 0;
    c.thread = &preempt;
    c.pc = pc;
    last = 0;
    fatal_msg[0] = 0;
    jmp_buf sj;
    c.sj = &sj;
    if (setjmp(fatal_jb)) return -1;
    if (setjmp(sj) == 2) return -2;
    rt_dispatch(&c);
    return last;
}

int main(void) {
    static const RtModule mods[] = {
        {"sdk", 0x7002000000ull, 0x100000, sdk_addrs, sdk_fns, 2},   // out of order on purpose: init sorts them
        {"main", 0x7000000000ull, 0x2000000, main_addrs, main_fns, 3},
    };
    rt_register_host(0x7100000000ull, f6);
    rt_dispatch_init(mods, 2);
    rt_dispatch_set_hostfn(hostfn, 4);
    CHECK(run(0x7000000000ull) == 1);
    CHECK(run(0x7000000040ull) == 2);
    CHECK(run(0x7000001000ull) == 3);
    CHECK(run(0x7002000000ull) == 4);
    CHECK(run(0x7002000010ull) == 5);
    CHECK(run(0x7100000000ull) == 6);            // a registered host function
    CHECK(run(RT_HOSTFN_BASE + 0x30) == 103);     // the hostfn window
    CHECK(run(RT_HOSTFN_BASE + 0x40) == -1);      // past the window's 4 slots, nothing registered
    CHECK(run(0x7000000042ull) == -1 && strstr(fatal_msg, "misaligned"));
    CHECK(run(0x7000000044ull) == -1 && strstr(fatal_msg, "not a function start"));
    CHECK(run(0x7300000000ull) == -1 && strstr(fatal_msg, "outside every module"));
#ifdef RT_DISPATCH_SJLJ
    CHECK(run(0x7000001230ull) == -2 && resumes == 1);   // a longjmp back into a live setjmp owner
#endif
    CHECK(rt_dispatch_lookup(0x7000000040ull) == f2);
    CHECK(rt_dispatch_lookup(0x7000000044ull) == 0);
    RtDispatchStats s = rt_dispatch_stats();
    CHECK(s.functions == 5 && s.host_fns == 1 && s.lo == 0x7000000000ull);
    char buf[64];
    CHECK(!strcmp(rt_guest_name(0x7002000010ull, buf, sizeof buf), "0x7002000010 (sdk+0x10)"));
    // a pending preempt request goes through the kernel's checkpoint first
    Cpu c;
    memset(&c, 0, sizeof c);
    int preempt = 1;
    c.thread = &preempt;
    c.pc = 0x7000000000ull;
    checkpoints = 0;
    pending = &preempt;
    last = 0;
    if (!setjmp(fatal_jb)) rt_dispatch(&c);
    CHECK(checkpoints == 1 && last == 1);
    if (fails) fprintf(stderr, "dispatch_check: %d of %d checks failed\n", fails, checks);
    else printf("dispatch_check: %d checks passed\n", checks);
    return fails != 0;
}
