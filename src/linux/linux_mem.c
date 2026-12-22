// SPDX-License-Identifier: GPL-3.0-or-later
// From Orbitals runtime/platform/linux_mem.c @ c7036a4 (+ working tree of 2026-11-29) and DKB Recomp runtime/platform/linux.c @ 465a0f1; base TotK Recomp (MIT).
// Linux implementation of platform.h, virtual memory, the write watch and the fault handler (the parts: linux_int.h).
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#if defined(__aarch64__)
#include <asm/sigcontext.h>
#endif
#include <dlfcn.h>
#include <errno.h>
#include <execinfo.h>
#include <fcntl.h>
#include <linux/fs.h>
#include <linux/userfaultfd.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <unistd.h>

#include "platform.h"
#include "linux_int.h"
#include "mem_discard.h"

// The write-watch ABI of Linux 6.7 (uapi linux/fs.h and linux/userfaultfd.h), for headers older than it: the release
// builds against the Steam Runtime's 5.10 headers and runs on newer kernels. The kernel refuses what it lacks at run time.
#ifndef PAGEMAP_SCAN
struct page_region {
    __u64 start;
    __u64 end;
    __u64 categories;
};
struct pm_scan_arg {
    __u64 size;
    __u64 flags;
    __u64 start;
    __u64 end;
    __u64 walk_end;
    __u64 vec;
    __u64 vec_len;
    __u64 max_pages;
    __u64 category_inverted;
    __u64 category_mask;
    __u64 category_anyof_mask;
    __u64 return_mask;
};
#define PAGEMAP_SCAN _IOWR('f', 16, struct pm_scan_arg)
#define PAGE_IS_WRITTEN (1 << 1)
#define PAGE_IS_PRESENT (1 << 3)
#define PAGE_IS_SWAPPED (1 << 4)
#define PAGE_IS_PFNZERO (1 << 5)
#define PM_SCAN_WP_MATCHING (1 << 0)
#define PM_SCAN_CHECK_WPASYNC (1 << 1)
#endif
#ifndef UFFD_FEATURE_WP_ASYNC
#define UFFD_FEATURE_WP_UNPOPULATED (1 << 13)
#define UFFD_FEATURE_WP_ASYNC (1 << 15)
#endif
#ifndef UFFD_USER_MODE_ONLY
#define UFFD_USER_MODE_ONLY 1
#endif
#ifndef MAP_FIXED_NOREPLACE
#define MAP_FIXED_NOREPLACE 0x100000
#endif

// ---- virtual memory. Reservations are PROT_NONE MAP_NORESERVE mappings; commit is mprotect read-write, decommit
// MADV_DONTNEED (private anonymous pages read zero afterwards) and PROT_NONE. Linux keeps no committed/reserved
// distinction, so a byte per guest page records it (pstate, mapped lazily: only the pages touched cost memory).
//
// Write watch: a userfaultfd in asynchronous write-protect mode (Linux 6.7) over the watched reservations. The kernel
// clears a page's protection on the first write without a round trip to us, and PAGEMAP_SCAN lists the pages whose
// protection was cleared and protects them again. Without it (an older kernel), plat_mem_written reports the ranges as
// untracked and the back end uploads them in full.

#define PG 4096ull
// Both runtimes kept guest memory below 2^39; the shared guest window lies in [512 GiB, 1 TiB), so pstate covers up to
// 2^40 (256 MiB of address space, reserved without backing: only the bytes of pages that were reserved cost memory).
#define PS_LIMIT (1ull << 40)
enum { PS_FREE, PS_RESERVED, PS_NONE, PS_READ, PS_RW };   // PS_NONE.. are committed: PLAT_PROT_* + PS_NONE
static uint8_t *pstate;
static int ww_fd = -1, pm_fd = -1;   // userfaultfd and /proc/self/pagemap; -1 when write watch is unavailable
static int ww_probed, ww_errno, ww_said;   // probed; why it is unavailable; that was said
static const char *ww_lacks;               // what the probe could not get
static PlatMutex vm_lock = PLAT_MUTEX_INIT;

static void ps_set(uint64_t addr, uint64_t n, uint8_t v) {
    if (pstate && addr < PS_LIMIT) {
        uint64_t end = addr + n < PS_LIMIT ? addr + n : PS_LIMIT;
        memset(pstate + addr / PG, v, (size_t)((end - addr + PG - 1) / PG));
    }
}

// Says nothing itself: plat_mem_reserve does when a watched reservation goes untracked. vm_lock held.
static void ww_open(void) {
    ww_probed = 1;
    int fd = (int)syscall(SYS_userfaultfd, O_CLOEXEC | O_NONBLOCK | UFFD_USER_MODE_ONLY);
    struct uffdio_api api = {.api = UFFD_API,
                             .features = UFFD_FEATURE_WP_ASYNC | UFFD_FEATURE_WP_UNPOPULATED};
    if (fd < 0 || ioctl(fd, UFFDIO_API, &api)) {
        ww_errno = errno, ww_lacks = "asynchronous userfaultfd write protection";
        if (fd >= 0) close(fd);
        return;
    }
    pm_fd = open("/proc/self/pagemap", O_RDONLY | O_CLOEXEC);
    if (pm_fd < 0) {
        ww_errno = errno, ww_lacks = "/proc/self/pagemap";
        close(fd);
        return;
    }
    ww_fd = fd;
}

int plat_mem_reserve(uint64_t addr, uint64_t n, int watch) {
    plat_mutex_lock(&vm_lock);
    if (!pstate) {
        void *p = mmap(NULL, PS_LIMIT / PG, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        pstate = p == MAP_FAILED ? NULL : p;
    }
    if (watch && !ww_probed) ww_open();
    void *p = pstate && addr + n <= PS_LIMIT
                  ? mmap((void *)(uintptr_t)addr, n, PROT_NONE,
                         MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_FIXED_NOREPLACE, -1, 0)
                  : MAP_FAILED;
    int ok = p == (void *)(uintptr_t)addr;
    if (p != MAP_FAILED && !ok) munmap(p, n);   // a kernel without MAP_FIXED_NOREPLACE put it elsewhere
    if (ok) {
        ps_set(addr, n, PS_RESERVED);
        if (watch && ww_fd < 0 && !ww_said) {
            ww_said = 1;
            fprintf(stderr, "%s: no %s (%s): written memory is not tracked\n",
                    plat_config.app_name ? plat_config.app_name : "platform", ww_lacks, strerror(ww_errno));
        }
        // Transparent huge pages would populate (and count as written) 2 MiB at the first write of one page; writes are
        // tracked per 4 KiB page, as on Windows.
        if (watch) madvise(p, n, MADV_NOHUGEPAGE);
        struct uffdio_register reg = {.range = {addr, n}, .mode = UFFDIO_REGISTER_MODE_WP};
        if (watch && ww_fd >= 0 && ioctl(ww_fd, UFFDIO_REGISTER, &reg))
            fprintf(stderr, "%s: write watch over %#llx+%#llx failed (%s)\n",
                    plat_config.app_name ? plat_config.app_name : "platform", (unsigned long long)addr,
                    (unsigned long long)n, strerror(errno));
    }
    plat_mutex_unlock(&vm_lock);
    return ok;
}

// A linear scan from lo: an address is free when the fixed reservation there succeeds, so a candidate the system or
// another thread holds costs one failed mmap and the scan moves past it.
int plat_mem_reserve_in(uint64_t lo, uint64_t hi, uint64_t n, uint64_t align, int watch, uint64_t *at) {
    if (!n || hi <= lo || n > hi - lo) return 0;
    if (!align) align = PG;
    if (align & (align - 1)) return 0;
    for (uint64_t a = (lo + align - 1) & ~(align - 1); a <= hi - n; a += align)
        if (plat_mem_reserve(a, n, watch)) {
            *at = a;
            return 1;
        }
    return 0;
}

void *plat_mem_alloc(size_t n) {
    void *p = mmap(NULL, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    return p == MAP_FAILED ? NULL : p;
}

int plat_mem_commit(uint64_t addr, size_t n) {
    if (mprotect((void *)(uintptr_t)addr, n, PROT_READ | PROT_WRITE)) return 0;
    ps_set(addr, n, PS_RW);
    return 1;
}

int plat_mem_decommit(uint64_t addr, uint64_t n) {
    if (madvise((void *)(uintptr_t)addr, n, MADV_DONTNEED) || mprotect((void *)(uintptr_t)addr, n, PROT_NONE)) return 0;
    ps_set(addr, n, PS_RESERVED);
    return 1;
}

int plat_mem_protect(uint64_t addr, uint64_t n, int prot) {
    int p = prot == PLAT_PROT_RW ? PROT_READ | PROT_WRITE : prot == PLAT_PROT_READ ? PROT_READ : PROT_NONE;
    if (mprotect((void *)(uintptr_t)addr, n, p)) return 0;
    ps_set(addr, n, (uint8_t)(PS_NONE + prot));
    return 1;
}

// /proc/self/mem writes with FOLL_FORCE, so inaccessible pages of a private mapping take the bytes. A kernel built
// without that (proc_mem.force_override=never) refuses: checked once on a page of our own.
static int self_mem(void);

int plat_mem_poke(uint64_t addr, const void *src, size_t n) {
    int fd = self_mem();
    return fd >= 0 && pwrite(fd, src, n, (off_t)addr) == (ssize_t)n;
}

// Reads through the page protection, as plat_mem_poke writes: the runtime copying a page <env_prefix>EARLY_READ watches.
int plat_mem_peek(void *dst, uint64_t addr, size_t n) {
    int fd = self_mem();
    return fd >= 0 && pread(fd, dst, n, (off_t)addr) == (ssize_t)n;
}

static int self_mem(void) {   // /proc/self/mem, once: -1 when it cannot write through a no-access page
    static int fd = -2;
    if (__atomic_load_n(&fd, __ATOMIC_ACQUIRE) == -2) {
        int f = open("/proc/self/mem", O_RDWR | O_CLOEXEC);
        char *t = mmap(NULL, PG, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        int ok = f >= 0 && t != MAP_FAILED && pwrite(f, "x", 1, (off_t)(uintptr_t)t) == 1;
        if (t != MAP_FAILED) munmap(t, PG);
        if (!ok && f >= 0) close(f);
        __atomic_store_n(&fd, ok ? f : -1, __ATOMIC_RELEASE);
    }
    return fd;
}

int plat_mem_state(uint64_t addr, uint64_t limit, uint64_t *end) {
    if (!pstate || addr >= PS_LIMIT) {
        *end = limit;
        return PLAT_MEM_FREE;
    }
    uint64_t lim = limit < PS_LIMIT ? limit : PS_LIMIT, i = addr / PG;
    uint8_t v = pstate[i];
    while ((i + 1) * PG < lim && pstate[i + 1] == v) i++;
    *end = (i + 1) * PG < lim ? (i + 1) * PG : lim;
    return v == PS_FREE ? PLAT_MEM_FREE : v == PS_RESERVED ? PLAT_MEM_RESERVED : v - PS_NONE;
}

// The HOS caller holds its mapping lock throughout the scan and advice.
void plat_mem_discard_anon(uint64_t lo, uint64_t hi, uint64_t page, uint64_t *calls, uint64_t *bytes) {
    for (uint64_t end; lo < hi; lo = end) {
        int state = plat_mem_state(lo, hi, &end);
        uint64_t start = (lo + page - 1) & ~(page - 1), finish = end & ~(page - 1);
        if (state == PLAT_PROT_RW && start < finish &&
            !madvise((void *)(uintptr_t)start, (size_t)(finish - start), MADV_DONTNEED)) {
            ++*calls;
            *bytes += finish - start;
        }
    }
}

// The kernel's own writes into watched pages clear their write protection like ours (platform.h): nothing to do.
void plat_mem_kernel_write(const void *p, size_t n) { (void)p, (void)n; }

uint64_t plat_mem_written(uint64_t addr, uint64_t n, uint64_t *pages, uint64_t max, int reset) {
    if (!max || !n) return 0;
    if (ww_fd < 0) return UINT64_MAX;
    struct page_region r[256];
    uint64_t got = 0;
    for (uint64_t at = addr, end = addr + n; at < end && got < max;) {
        // Written means: write-protection cleared, on a populated page (present or swapped out) that is not the shared
        // zero page. A page never touched since its commit has no protection marker either and counts as written to
        // the kernel; a read maps the zero page there. Neither is a write, as on Windows.
        struct pm_scan_arg arg = {.size = sizeof arg,
                                  .flags = PM_SCAN_CHECK_WPASYNC | (reset ? PM_SCAN_WP_MATCHING : 0),
                                  .start = at, .end = end, .vec = (uint64_t)(uintptr_t)r, .vec_len = 256,
                                  .max_pages = max - got,
                                  .category_inverted = PAGE_IS_PFNZERO,
                                  .category_mask = PAGE_IS_WRITTEN | PAGE_IS_PFNZERO,
                                  .category_anyof_mask = PAGE_IS_PRESENT | PAGE_IS_SWAPPED,
                                  .return_mask = PAGE_IS_WRITTEN};
        long k = ioctl(pm_fd, PAGEMAP_SCAN, &arg);
        if (k < 0) return UINT64_MAX;
        for (long i = 0; i < k; i++)
            for (uint64_t p = r[i].start; p < r[i].end && got < max; p += PG) pages[got++] = p;
        if (arg.walk_end <= at) break;
        at = arg.walk_end;
    }
    return got;
}

int plat_mem_has_write_watch(void) {
    plat_mutex_lock(&vm_lock);
    if (!ww_probed) ww_open();
    int ok = ww_fd >= 0 && pm_fd >= 0;
    plat_mutex_unlock(&vm_lock);
    return ok;
}

void plat_mem_prewrite(uint64_t addr, uint64_t n) {
    if (ww_fd < 0 || !n) return;
    uint64_t lo = addr & ~(PG - 1), hi = (addr + n + PG - 1) & ~(PG - 1);
    struct uffdio_writeprotect wp = {.range = {lo, hi - lo}, .mode = 0};   // mode 0: protection off, as a write leaves it
    ioctl(ww_fd, UFFDIO_WRITEPROTECT, &wp);   // a failure (a range that is not watched) leaves the writes to fault as before
}

uint64_t plat_mem_populated(uint64_t addr, uint64_t n, uint64_t (*runs)[2], uint64_t max) {
    if (!max || !n) return 0;
    static int own = -1;   // not pm_fd: that one being open means write watch is on (plat_mem_reserve)
    if (pm_fd < 0 && own < 0) own = open("/proc/self/pagemap", O_RDONLY | O_CLOEXEC);
    int fd = pm_fd >= 0 ? pm_fd : own;
    if (fd < 0) return UINT64_MAX;
    struct page_region r[256];
    uint64_t got = 0;
    for (uint64_t at = addr, end = addr + n; at < end && got < max;) {
        struct pm_scan_arg arg = {.size = sizeof arg, .start = at, .end = end, .vec = (uint64_t)(uintptr_t)r,
                                  .vec_len = 256, .category_inverted = PAGE_IS_PFNZERO,
                                  .category_mask = PAGE_IS_PFNZERO,
                                  .category_anyof_mask = PAGE_IS_PRESENT | PAGE_IS_SWAPPED};
        long k = ioctl(fd, PAGEMAP_SCAN, &arg);
        if (k < 0) return UINT64_MAX;
        for (long i = 0; i < k && got < max; i++) {
            if (got && runs[got - 1][1] == r[i].start) runs[got - 1][1] = r[i].end;
            else runs[got][0] = r[i].start, runs[got][1] = r[i].end, got++;
        }
        if (arg.walk_end <= at) break;
        at = arg.walk_end;
    }
    return got;
}

// Fresh read-write anonymous pages over [addr, addr + n) of a reservation (a placed map undone, vk_memory.c), back
// under the write watch like the pages they replace.
int plat_mem_replace_anon(uint64_t addr, uint64_t n) {
    void *p = mmap((void *)(uintptr_t)addr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_FIXED,
                   -1, 0);
    if (p != (void *)(uintptr_t)addr) return 0;
    madvise(p, n, MADV_NOHUGEPAGE);
    struct uffdio_register reg = {.range = {addr, n}, .mode = UFFDIO_REGISTER_MODE_WP};
    if (ww_fd >= 0) ioctl(ww_fd, UFFDIO_REGISTER, &reg);
    ps_set(addr, n, PS_RW);
    return 1;
}

// ---- the fault handler. One handler for the synchronous faults; a SIGSEGV goes, in this order, to
//  1. the access hook (DKB Recomp vk_memory.c, sealed pages of the lazy write-back): a read or a write;
//  2. the watch hook (Orbitals nvn2.c, diagnostic write watches): writes, with the faulting instruction;
//  3. the fault hook (memory.c): a write thaws a frozen region, and any access fills a read-trapped page
//     (Orbitals' memory.c read traps; DKB's thaw hook declines an address it does not watch);
// and a fault none of them took goes to the crash hook (main.c) as platform.h says. Runs on the thread's signal stack.
static int (*fault_hook)(uint64_t addr);
static int (*access_hook)(uint64_t addr);
static int (*watch_fn)(uint64_t addr, uint64_t rip);   // plat_mem_watch_hook: write watches set for diagnostics
static void (*crash_fn)(const PlatCrash *c);

static void fault_install(void);

void plat_mem_watch_hook(int (*fn)(uint64_t addr, uint64_t rip)) {
    watch_fn = fn;
    if (fn) fault_install();   // the fault handler calls it: a watch set before any other hook works too
}
void plat_mem_lazy_hook(int (*fn)(uint64_t addr)) { (void)fn; }   // Linux commits on touch

_Thread_local int plat_fault_write;        // platform.h
_Thread_local uint64_t plat_fault_pc, plat_fault_ret;

#if defined(__aarch64__)
// x86's page fault error code from the ESR the kernel puts in the signal frame (an esr_context record): 2 a write
// (data abort with WnR), 16 an instruction fetch (instruction abort). A leaf's caller and a wild call's return address
// are in x30 there, not on the stack.
static long fault_err(const ucontext_t *u) {
    const unsigned char *p = u->uc_mcontext.__reserved, *end = p + sizeof u->uc_mcontext.__reserved;
    while (p + sizeof(struct _aarch64_ctx) <= end) {
        const struct _aarch64_ctx *h = (const struct _aarch64_ctx *)p;
        if (!h->magic || !h->size) break;
        if (h->magic == ESR_MAGIC) {
            uint64_t esr = ((const struct esr_context *)h)->esr, ec = esr >> 26;
            if (ec == 0x20 || ec == 0x21) return 16;
            if ((ec == 0x24 || ec == 0x25) && (esr & (1u << 6))) return 2;
            return 0;
        }
        p += h->size;
    }
    return 0;
}
#define UC_PC(u) ((u)->uc_mcontext.pc)
#define UC_SP(u) ((u)->uc_mcontext.sp)
static uint64_t uc_ret(const ucontext_t *u, uint64_t fault) { (void)fault; return (uint64_t)u->uc_mcontext.regs[30]; }
#else
static long fault_err(const ucontext_t *u) { return u->uc_mcontext.gregs[REG_ERR]; }
#define UC_PC(u) ((u)->uc_mcontext.gregs[REG_RIP])
#define UC_SP(u) ((u)->uc_mcontext.gregs[REG_RSP])
// The word at rsp, read in place unless the fault is in or next to rsp's page (see linux_window.c wuc_ret).
static uint64_t uc_ret(const ucontext_t *u, uint64_t fault) {
    uint64_t sp = (uint64_t)u->uc_mcontext.gregs[REG_RSP], ret = 0;
    if (!sp || (sp & 7)) return 0;
    uint64_t page = sp & ~(uint64_t)4095;
    if (fault + 4096 < page || fault >= page + 2 * 4096) return *(const uint64_t *)(uintptr_t)sp;
    return plat_mem_read(sp, &ret, sizeof ret) ? ret : 0;
}
#endif

// fname's leaf is plat_config.game_module + ".so" (no snprintf: this runs in the signal handler).
static int is_game_module(const char *fname) {
    const char *g = plat_config.game_module;
    if (!g || !*g || !fname) return 0;
    const char *base = strrchr(fname, '/');
    base = base ? base + 1 : fname;
    size_t n = strlen(g);
    return !strncmp(base, g, n) && !strcmp(base + n, ".so");
}

static void fault_handler(int sig, siginfo_t *si, void *uc) {
    ucontext_t *u = uc;
    long err = fault_err(u);
    uint64_t addr = (uint64_t)(uintptr_t)si->si_addr;
    // The guest window first (src/window_os.h): its first-touch commits, its PROTECT marks and its access hook
    if (lx_window_fault(sig, si, u, err)) return;
    if (sig == SIGSEGV && access_hook && access_hook(addr)) return;   // a sealed page
    if (sig == SIGSEGV && watch_fn && (err & 2) && watch_fn(addr, (uint64_t)UC_PC(u))) return;
    plat_fault_write = (err & 2) != 0, plat_fault_pc = (uint64_t)UC_PC(u);   // for the hook
    plat_fault_ret = uc_ret(u, addr);   // a leaf (libc memcpy): its caller
    if (sig == SIGSEGV && fault_hook && fault_hook(addr)) return;   // reads too: traps
    uintptr_t rip = (uintptr_t)UC_PC(u);
    Dl_info at = {0}, self = {0};
    // Ours: this executable, the game code library (plat_config.game_module), or no module at all (a jump to a wild
    // address)
    int in_module = dladdr((void *)rip, &at) != 0 && at.dli_fbase, ours_exe = 0, ours_game = 0;
    if (in_module && dladdr((void *)plat_crash_hook, &self)) {
        ours_exe = at.dli_fbase == self.dli_fbase;
        ours_game = is_game_module(at.dli_fname);
    }
    int ours = !in_module || ours_exe || ours_game;
    if (!ours) {
        // Outside this executable (a driver or system library): say where before anything else, with the host call
        // into the library (Orbitals).
        char line[512];
        int n = snprintf(line, sizeof line, "[host] fatal signal %d at %#lx (%s+%#lx, %s) addr %p err %#lx\n", sig,
                         (unsigned long)rip, at.dli_fname ? at.dli_fname : "?",
                         (unsigned long)(rip - (uintptr_t)at.dli_fbase), at.dli_sname ? at.dli_sname : "?",
                         si->si_addr, (unsigned long)err);
        if (n > 0) (void)!write(2, line, (size_t)n < sizeof line ? (size_t)n : sizeof line - 1);
        void *frames[32];
        backtrace_symbols_fd(frames, backtrace(frames, 32), 2);   // the host call into the library
    }
    if (crash_fn) {
        // A fault in another module (a driver, a Vulkan layer) is reported too, named by its file, like the Windows
        // last-chance filter does (DKB Recomp). Before, it took the default action at once and could end the process
        // while another thread was still writing its report; crash_fn makes such a thread wait for that report.
        // module: NULL in this executable (DKB's reporter looks up lifted functions only then), the game code
        // library's name, "no module", or the foreign module's file.
        PlatCrash c = {sig == SIGSEGV ? "access violation" : sig == SIGBUS ? "bus error"
                       : sig == SIGILL ? "illegal instruction" : "arithmetic exception",
                       (uint32_t)sig, rip, in_module ? rip - (uintptr_t)at.dli_fbase : rip, -1, 0};
        c.module = !in_module ? "no module" : ours_exe ? NULL : ours_game ? plat_config.game_module
                 : at.dli_fname ? at.dli_fname : "unknown module";
#if defined(__aarch64__)
        if (!in_module) c.ret = (uintptr_t)uc_ret(u, addr);   // a wild call left its return address in x30
#else
        uintptr_t sp = (uintptr_t)UC_SP(u);   // a wild call left its return address there
        if (!in_module && sp && !(sp & 7) && plat_mem_readable(sp, 8)) c.ret = *(const uintptr_t *)sp;
#endif
        if (sig == SIGSEGV || sig == SIGBUS) c.access = (err & 16) ? 8 : (err & 2) ? 1 : 0, c.addr = addr;
        crash_fn(&c);
    }
    signal(sig, SIG_DFL);   // returns into the faulting instruction, which faults again with the default action
}

void lx_fault_install(void) { fault_install(); }

static void fault_install(void) {
    static int done;
    if (__atomic_exchange_n(&done, 1, __ATOMIC_ACQ_REL)) return;
    lx_alt_stack();
    struct sigaction sa = {.sa_sigaction = fault_handler, .sa_flags = SA_SIGINFO | SA_ONSTACK | SA_NODEFER};
    sigemptyset(&sa.sa_mask);
    sigaction(SIGSEGV, &sa, NULL);
    sigaction(SIGBUS, &sa, NULL);
    sigaction(SIGILL, &sa, NULL);
    sigaction(SIGFPE, &sa, NULL);
}

int plat_mem_seal(uint64_t addr, uint64_t n, int on) {
    // pstate stays: see platform.h
    return !mprotect((void *)(uintptr_t)addr, n, on ? PROT_NONE : PROT_READ | PROT_WRITE);
}

int plat_mem_access_hook(int (*fn)(uint64_t addr)) {
    access_hook = fn;
    fault_install();
    return 1;
}

void plat_mem_fault_hook(int (*fn)(uint64_t addr)) {
    fault_hook = fn;
    fault_install();
}

void plat_foreign_fault_hook(void (*fn)(const char *line)) { (void)fn; }   // Linux signals reach the crash hook

const char *plat_crash_dump(void) { return NULL; }

void plat_crash_hook(void (*fn)(const PlatCrash *c)) {
    crash_fn = fn;
    fault_install();
}

// ---- Windows' lazy heap, guarded pages and fault return (platform.h: Windows only). Linux commits on touch and has
// none of them: the calls do nothing and the queries answer "nothing known".
void plat_mem_lazy_commit_hook(void (*fn)(uint64_t addr, uint64_t size, int post)) { (void)fn; }
void plat_mem_lazy(uint64_t base, uint64_t size) { (void)base, (void)size; }
void plat_mem_lazy_chunk(uint64_t bytes) { (void)bytes; }
uint64_t plat_mem_lazy_run(uint64_t a, uint64_t e, int *known) {
    (void)a;
    if (known) *known = 0;
    return e;
}
void plat_mem_lazy_mark(uint64_t a, uint64_t e) { (void)a, (void)e; }
uint64_t plat_mem_lazy_faults(void) { return 0; }
void plat_mem_probe_hooks(int (*fault)(uint64_t addr, int write, uint64_t rip), int (*marked)(uint64_t addr, uint64_t n),
                          void (*release)(uint64_t addr, uint64_t n, uintptr_t caller)) {
    (void)fault, (void)marked, (void)release;
}
void plat_mem_fault_ret_hook(void (*fn)(uint64_t *rip)) { (void)fn; }
uint32_t plat_mem_lazy_failure(uint64_t *addr) {
    if (addr) *addr = 0;
    return 0;
}

void plat_reexec(void) {
    static char args[16384];
    char *argv[256];
    int argc = 0;
    FILE *f = fopen("/proc/self/cmdline", "rb");
    size_t n = f ? fread(args, 1, sizeof args - 1, f) : 0;
    if (f) fclose(f);
    args[n] = 0;
    for (size_t i = 0; i < n && argc < 255; i += strlen(args + i) + 1) argv[argc++] = args + i;
    argv[argc] = NULL;
    fflush(stdout);
    fflush(stderr);
    execv("/proc/self/exe", argv);
    fprintf(stderr, "FATAL: re-running the process failed (%s)\n", strerror(errno));
    _exit(70);
}

int plat_mem_read(uint64_t addr, void *out, size_t n) {
    struct iovec local = {out, n}, remote = {(void *)(uintptr_t)addr, n};
    return process_vm_readv(getpid(), &local, 1, &remote, 1, 0) == (ssize_t)n;
}

int plat_mem_readable(uint64_t addr, uint64_t n) {
    uint8_t b;
    if (!n) n = 1;
    if (n > UINT64_MAX - addr) return 0;
    uint64_t end = addr + n;
    for (uint64_t a = addr; a < end; a = (a | 4095) + 1)
        if (!plat_mem_read(a, &b, 1)) return 0;
    return 1;
}

void *plat_aligned_alloc(size_t size, size_t align) {
    void *p = NULL;
    return posix_memalign(&p, align < sizeof(void *) ? sizeof(void *) : align, size) ? NULL : p;
}

void plat_aligned_free(void *p) { free(p); }

// No VirtualQuery-like scan here: nothing is counted.
void plat_vm_stats(PlatVmStat out[PLAT_VM_N]) { memset(out, 0, PLAT_VM_N * sizeof *out); }
// No walk of the address space on this host: mem_commit_report then sums nothing.
void plat_mem_walk(void (*fn)(uint64_t, uint64_t, int, void *), void *arg) { (void)fn, (void)arg; }
// Not implemented on this host (the commit report is Windows only): reports 0.
uint64_t plat_mem_resident(uint64_t base, uint64_t size) { (void)base, (void)size; return 0; }
