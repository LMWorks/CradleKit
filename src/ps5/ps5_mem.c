// SPDX-License-Identifier: GPL-3.0-or-later
// PS5 platform memory entry points for the shared guest window.
#include <pthread_np.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ucontext.h>
#include <unistd.h>

#include <ps5platform/kernel.h>
#include <ps5platform/shm.h>

#include "platform.h"
#include "ps5_int.h"

#define PG UINT64_C(4096)
#define UNIT PS5_UNIT

static int in_window(uint64_t addr) {
    return addr >= plat_win_base() && addr < plat_win_limit();
}

static int win_prot(int prot) {
    return prot == PLAT_PROT_RW ? PLAT_WIN_RW : prot == PLAT_PROT_READ ? PLAT_WIN_R : 0;
}

int plat_mem_reserve(uint64_t addr, uint64_t n, int watch) {
    (void)watch;
    return plat_win_reserve(addr, n);
}

int plat_mem_reserve_in(uint64_t lo, uint64_t hi, uint64_t n, uint64_t align, int watch, uint64_t *at) {
    if (lo < plat_win_base()) lo = plat_win_base();
    if (hi > plat_win_limit()) hi = plat_win_limit();
    if (!align) align = PG;
    if (!n || align & (align - 1) || hi <= lo || n > hi - lo) return 0;
    for (uint64_t a = (lo + align - 1) & ~(align - 1); a <= hi - n;) {
        uint64_t next;
        const int state = plat_win_state(a, NULL, &next);
        if (state == PLAT_WIN_FREE && next - a >= n) {
            if (plat_mem_reserve(a, n, watch)) {
                *at = a;
                return 1;
            }
            next = a + align;
        }
        a = (next + align - 1) & ~(align - 1);
    }
    return 0;
}

int plat_mem_commit(uint64_t addr, size_t n) { return !n || plat_win_commit(addr, n, PLAT_WIN_RW, 0); }
int plat_mem_decommit(uint64_t addr, uint64_t n) { return !n || plat_win_decommit(addr, n); }
int plat_mem_protect(uint64_t addr, uint64_t n, int prot) {
    if (!n) return 1;
    uint64_t lo, hi;
    const int span = ps5_protect_span(addr, n, plat_win_base(), plat_win_limit(), &lo, &hi);
    if (span < 0) return 0;
    if (span > 0) return plat_win_protect(addr, n, win_prot(prot));
    const int k = prot == PLAT_PROT_NONE ? 0 :
                  PS5_KERNEL_PROT_CPU_READ | (prot == PLAT_PROT_RW ? PS5_KERNEL_PROT_CPU_WRITE : 0);
    return !sceKernelMprotect((void *)(uintptr_t)lo, hi - lo, k);
}

int plat_mem_state(uint64_t addr, uint64_t limit, uint64_t *end) {
    if (!in_window(addr)) {
        const uint64_t base = plat_win_base();
        *end = addr < base && base < limit ? base : limit;
        return PLAT_MEM_FREE;
    }
    int prot;
    const int state = plat_win_state(addr, &prot, end);
    if (*end > limit) *end = limit;
    return state == PLAT_WIN_FREE ? PLAT_MEM_FREE : state == PLAT_WIN_RESERVED ? PLAT_MEM_RESERVED :
           prot & PLAT_WIN_W ? PLAT_PROT_RW : prot & PLAT_WIN_R ? PLAT_PROT_READ : PLAT_PROT_NONE;
}

int plat_mem_replace_anon(uint64_t addr, uint64_t n) {
    return plat_mem_decommit(addr, n) && plat_mem_commit(addr, (size_t)n);
}

uint64_t plat_mem_written(uint64_t addr, uint64_t n, uint64_t *pages, uint64_t max, int reset) {
    return plat_win_written(addr, n, pages, max, reset ? 0 : PLAT_WIN_PEEK);
}

int plat_mem_has_write_watch(void) { return 0; }

uint64_t plat_mem_populated(uint64_t addr, uint64_t n, uint64_t (*runs)[2], uint64_t max) {
    (void)addr; (void)n; (void)runs; (void)max;
    return UINT64_MAX;
}

void plat_mem_prewrite(uint64_t addr, uint64_t n) { (void)addr; (void)n; }
int plat_mem_seal(uint64_t addr, uint64_t n, int on) { (void)addr; (void)n; (void)on; return 0; }
int plat_mem_access_hook(int (*fn)(uint64_t addr)) { (void)fn; return 0; }
int plat_mem_poke(uint64_t addr, const void *src, size_t n) { (void)addr; (void)src; (void)n; return 0; }
int plat_mem_peek(void *dst, uint64_t addr, size_t n) { return plat_mem_read(addr, dst, n); }

int ps5_back_for_syscall(const void *buf, size_t n, int write) {
    const uint64_t addr = (uintptr_t)buf;
    if (!n) return 1;
    if (in_window(addr)) return plat_win_kernel_access(addr, n, write);
    return ps5_stack_preback(addr, n, (uint32_t)pthread_getthreadid_np());
}
void plat_mem_kernel_write(const void *buf, size_t n) {
    if (!ps5_back_for_syscall(buf, n, 1)) {
        fputs("FATAL: PS5 could not back a kernel output buffer\n", stderr);
        abort();
    }
}

uint64_t plat_mem_resident(uint64_t addr, uint64_t n) { return plat_win_resident(addr, n); }

// The top of the shared window provides space for runtime allocations.
static PlatMutex arena_lock = PLAT_MUTEX_INIT;
static uint64_t arena_hint;

static uint64_t arena_reserve(size_t size) {
    const uint64_t limit = plat_win_limit();
    if (!limit) return 0;
    const uint64_t first = limit - (limit - plat_win_base()) / 8;
    uint64_t at = 0;
    plat_mutex_lock(&arena_lock);
    if (!arena_hint) arena_hint = first;
    if (plat_mem_reserve_in(arena_hint, limit, size, UNIT, 0, &at) ||
        plat_mem_reserve_in(first, arena_hint, size, UNIT, 0, &at)) arena_hint = at + size;
    plat_mutex_unlock(&arena_lock);
    return at;
}

static void *direct_alloc(size_t size) {
    void *base = NULL;
    if (ps5_vrange_reserve(size, NULL, UNIT, &base)) return NULL;
    if (!ps5_vrange_commit(base, size, PS5_SHM_READ | PS5_SHM_WRITE)) {
        memset(base, 0, size);
        return base;
    }
    ps5_vrange_release(base, size);
    return NULL;
}

void *plat_mem_alloc(size_t n) {
    if (n > SIZE_MAX - UNIT) return NULL;
    const size_t size = (n ? n + UNIT - 1 : UNIT) & ~(size_t)(UNIT - 1);
    const uint64_t at = arena_reserve(size);
    if (at) {
        if (plat_win_commit(at, size, PLAT_WIN_RW, PLAT_WIN_ON_TOUCH)) return (void *)(uintptr_t)at;
        plat_win_release(at, size);
    }
    return direct_alloc(size);
}

void *plat_aligned_alloc(size_t size, size_t align) {
    void *p = NULL;
    return posix_memalign(&p, align < sizeof(void *) ? sizeof(void *) : align, size) ? NULL : p;
}

void plat_aligned_free(void *p) { free(p); }

static int other_readable(uint64_t a, uint64_t n) {
    if (n > UINT64_MAX - a) return 0;
    uint64_t end = a + n;
    for (uint64_t p = a & ~(PG - 1); p < end; p += PG) {
        void *s, *e;
        uint32_t prot = 0;
        if (sceKernelQueryMemoryProtection((void *)(uintptr_t)p, &s, &e, &prot) || !(prot & PS5_KERNEL_PROT_CPU_READ))
            return 0;
        if ((uint64_t)(uintptr_t)e > p + PG) {
            uint64_t next = (uint64_t)(uintptr_t)e & ~(PG - 1);
            if (next >= end) break;
            p = next - PG;
        }
        if (p > UINT64_MAX - PG) break;
    }
    return 1;
}

int plat_mem_readable(uint64_t addr, uint64_t n) {
    return in_window(addr) ? plat_win_readable(addr, n) : other_readable(addr, n ? n : 1);
}

int ps5_read_backed(uint64_t addr, void *out, size_t n) {
    if (!other_readable(addr, n)) return 0;
    memcpy(out, (const void *)(uintptr_t)addr, n);
    return 1;
}

int plat_mem_read(uint64_t addr, void *out, size_t n) {
    if (!n) return 1;
    return in_window(addr) ? plat_win_read(out, addr, n) : ps5_read_backed(addr, out, n);
}

static int (*fault_hook)(uint64_t addr);
static int (*watch_fn)(uint64_t addr, uint64_t rip);   // plat_mem_watch_hook: write watches set for diagnostics
static int (*lazy_fn)(uint64_t addr);
static void (*crash_fn)(const PlatCrash *c);

void plat_mem_watch_hook(int (*fn)(uint64_t addr, uint64_t rip)) { watch_fn = fn; }
void plat_mem_lazy_hook(int (*fn)(uint64_t addr)) { lazy_fn = fn; }
void plat_mem_lazy_commit_hook(void (*fn)(uint64_t addr, uint64_t size, int post)) { (void)fn; }   // Windows only

// The Windows-only lazy heap and guarded pages (platform.h): neither runtime's PS5 port had them (they were Windows'
// alone in its header); the merged header declares them everywhere, so here they do nothing and know nothing.
void plat_mem_lazy(uint64_t base, uint64_t size) { (void)base, (void)size; }
void plat_mem_lazy_chunk(uint64_t bytes) { (void)bytes; }
uint64_t plat_mem_lazy_run(uint64_t a, uint64_t e, int *known) {
    (void)a;
    *known = 0;
    return e;
}
void plat_mem_lazy_mark(uint64_t a, uint64_t e) { (void)a, (void)e; }
uint64_t plat_mem_lazy_faults(void) { return 0; }
uint32_t plat_mem_lazy_failure(uint64_t *addr) {
    if (addr) *addr = 0;
    return 0;
}
void plat_mem_probe_hooks(int (*fault)(uint64_t addr, int write, uint64_t rip), int (*marked)(uint64_t addr, uint64_t n),
                          void (*release)(uint64_t addr, uint64_t n, uintptr_t caller)) {
    (void)fault, (void)marked, (void)release;
}
void plat_mem_fault_ret_hook(void (*fn)(uint64_t *rip)) { (void)fn; }

// Keep the legacy symbols for linkage. PS5 fault callbacks receive context without emulated TLS.
_Thread_local int plat_fault_write;
_Thread_local uint64_t plat_fault_pc, plat_fault_ret;

extern char __executable_start[] __attribute__((weak)), _end[] __attribute__((weak));

static Ps5FaultRetry fault_retries[PS5_FAULT_RETRY_SLOTS];

void ps5_fault_retry_clear(uint32_t tid) {
    ps5_fault_retry(fault_retries, tid, 0, 1);
}

static void fault_handler(int sig, siginfo_t *si, void *uc) {
    ucontext_t *u = uc;
    uint64_t addr = (uint64_t)(uintptr_t)si->si_addr;
    int mem = sig == SIGSEGV || sig == SIGBUS;
    long err = (long)u->uc_mcontext.mc_err;
    uint64_t rip = (uint64_t)u->uc_mcontext.mc_rip, rsp = (uint64_t)u->uc_mcontext.mc_rsp;
    uint64_t ret = 0;
    int repeated = 0;
    if (mem) {
        uint64_t resume = rip;
        const int access = (err & 16) ? 8 : (err & 2) ? 1 : 0;
        const uint32_t tid = (uint32_t)pthread_getthreadid_np();
        int handled = in_window(addr) ? 0 : ps5_stack_fault(addr, access, tid);
        if (!handled) {
            if (addr - rsp >= sizeof ret) ps5_read_backed(rsp, &ret, sizeof ret);
            handled = ps5_win_fault(addr, access, rip, ret, &resume);
        }
        if (!handled) {
            if ((watch_fn && (err & 2) && watch_fn(addr, rip)) ||
                (lazy_fn && in_window(addr) && lazy_fn(addr)) || (fault_hook && fault_hook(addr))) handled = 2;
        }
        if (handled) {
            if (ps5_fault_retry(fault_retries, tid, addr, handled == 1)) {
                u->uc_mcontext.mc_rip = resume;
                return;
            }
            repeated = 1;
        }
    }
    if (crash_fn) {
        uintptr_t lo = (uintptr_t)__executable_start, hi = (uintptr_t)_end;
        int ours = lo && rip >= lo && (!hi || rip < hi);
        PlatCrash c = {.what = repeated ? "repeated VM fault"
                               : sig == SIGSEGV ? "access violation" : sig == SIGBUS ? "bus error"
                               : sig == SIGILL ? "illegal instruction" : "arithmetic exception",
                       .code = (uint32_t)sig, .rip = (uintptr_t)rip, .offset = ours ? rip - lo : rip, .access = -1,
                       .module = ours ? NULL : "no module"};
        if (!ours) c.ret = (uintptr_t)ret;   // a wild call left its return address at the stack top
        if (mem) c.access = (err & 16) ? 8 : (err & 2) ? 1 : 0, c.addr = addr;
        crash_fn(&c);
    }
    if (repeated) {
        static const char message[] = "FATAL: PS5 VM repeated a fault without progress\n";
        ps5_klog_write(message, sizeof message - 1);
    }
    _exit(128 + sig);
}

static void fault_install(void) {
    static int done;
    if (done) return;
    done = 1;
    ps5_alt_stack();
    struct sigaction sa = {.sa_sigaction = fault_handler, .sa_flags = SA_SIGINFO | SA_ONSTACK};
    // Keep preemption off the alternate stack while servicing a fault. A fault inside
    // this handler must terminate, rather than recursively exhausting that stack.
    sigfillset(&sa.sa_mask);
    if (sigaction(SIGSEGV, &sa, NULL) || sigaction(SIGBUS, &sa, NULL) ||
        sigaction(SIGILL, &sa, NULL) || sigaction(SIGFPE, &sa, NULL)) {
        fputs("FATAL: PS5 could not install memory fault handlers\n", stderr);
        abort();
    }
}
void ps5_fault_install(void) { fault_install(); }   // ps5_int.h: the new window's ck_os_fault_install

// The window's own fault handling is on from the start: a committed page is backed at its first touch whether or not
// the runtime installed a hook.
__attribute__((constructor(102))) static void fault_early(void) { fault_install(); }

void plat_mem_fault_hook(int (*fn)(uint64_t addr)) {
    fault_hook = fn;
    fault_install();
}

// Faults in other code (RADV, the C runtime) reach the same handler here: nothing to do (Windows only).
void plat_foreign_fault_hook(void (*fn)(const char *line)) { (void)fn; }

void plat_crash_hook(void (*fn)(const PlatCrash *c)) {
    crash_fn = fn;
    fault_install();
}

const char *plat_crash_dump(void) { return NULL; }   // no minidumps off Windows

// A title cannot start itself again: the address space here is one fixed window, so a layout that does not fit will
// not fit the next time either (memory.c reexec_or_fail).
void plat_reexec(void) {
    fputs("FATAL: the guest address space did not fit in the PS5 window\n", stderr);
    _exit(70);
}
