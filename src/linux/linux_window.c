// SPDX-License-Identifier: GPL-3.0-or-later
// New for CradleKit; the system calls are linux_mem.c's (userfaultfd write watch, PAGEMAP_SCAN, MAP_FIXED_NOREPLACE
// reservations) and Grapnel's memfd window (host/hos_main.c, gpu/vk/vk_memory.cpp).
// Linux primitives of the guest window (src/window_os.h; the core is src/window.c).
//
// The window is one mapping at its fixed address, PROT_NONE and MAP_NORESERVE: anonymous private memory by default, or
// (PLAT_WIN_CFG_LINUX_MEMFD, or <env_prefix>WIN_MEMFD=1) one memfd of the window's size mapped shared, file offset =
// address - base, so a range of guest memory can be exported as a dma-buf (udmabuf) without a copy. Either way the
// kernel backs a page when it is touched, so "commit" is only mprotect. Decommit gives the memory back so that the
// pages read zero: MADV_DONTNEED for private anonymous memory, a punched hole (fallocate) in the memfd, whose shared
// pages MADV_DONTNEED would only unmap. Transparent huge pages are off in the window (MADV_NOHUGEPAGE): THP would
// populate 2 MiB at the first touch of one page, the OS watch would see all of it written, and Grapnel measured
// re-pinned userptr imports collapsing at ~250 ms a submit.
//
// The OS write watch (OSWATCH, kernel 6.7+): a userfaultfd of this file's own in asynchronous write-protect mode
// (UFFD_FEATURE_WP_ASYNC, and WP_UNPOPULATED so that a range protected before its first touch counts too). The kernel
// clears a page's write protection at its first write without a round trip to us (no signal, no thread), and
// PAGEMAP_SCAN lists the pages whose protection is gone and protects them again in one call. Whether it works is not
// guessed from the kernel version: ck_os_info runs the whole cycle on two scratch pages of the window's kind (anonymous
// or memfd) once, and reports OSWATCH only when exactly the written page came back. Without it the source is PROTECT
// (mprotect and the fault), which is also the default then; <env_prefix>WIN_OSWATCH=0 turns the OS watch off (to test
// that fallback on a kernel that has it).
//
// Faults reach the core through linux_mem.c's one signal handler, which calls lx_window_fault before anything else of
// it and goes on to the old interface's hooks and the crash hook when the core declines.
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <errno.h>
#include <fcntl.h>
#include <linux/fs.h>
#include <linux/userfaultfd.h>
#include <signal.h>
#include <stdio.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/ucontext.h>
#include <unistd.h>

#include "platform.h"
#include "linux_int.h"
#include "window_os.h"

// The write-watch ABI of Linux 6.7, for headers older than it (as linux_mem.c; the kernel refuses what it lacks).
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
#ifndef MFD_CLOEXEC
#define MFD_CLOEXEC 1u
#define MFD_ALLOW_SEALING 2u
#endif
#ifndef F_ADD_SEALS
#define F_ADD_SEALS 1033
#define F_SEAL_SHRINK 0x0002
#define F_SEAL_GROW 0x0004
#endif
#ifndef FALLOC_FL_PUNCH_HOLE
#define FALLOC_FL_KEEP_SIZE 0x01
#define FALLOC_FL_PUNCH_HOLE 0x02
#endif

static uint64_t hp = 4096;          // host page
static int use_memfd;               // the window is the memfd's (decided in ck_os_info)
static int memfd = -1;              // ... and this is it, once reserved
static uint64_t win_base;
static int uffd = -1, pmfd = -1;    // the OS watch's userfaultfd and /proc/self/pagemap; -1 when there is no OS watch
static int resfd = -1;              // /proc/self/pagemap for ck_os_resident when there is no OS watch
static uint8_t *watched;            // memfd window only: one bit per host page under the OS watch (see ck_os_decommit)

static int os_prot(int prot) { return (prot & CK_R ? PROT_READ : 0) | (prot & CK_W ? PROT_READ | PROT_WRITE : 0); }

static int env_is(const char *suffix, const char *v) {
    const char *e = lx_env(suffix);
    return e && !strcmp(e, v);
}

// One PAGEMAP_SCAN pass over [lo, hi) (host-page aligned) for the pages written since the last reset, resetting them:
// written means write protection cleared on a populated page (present or swapped out) that is not the shared zero page
// (a read of an untouched anonymous page maps that one, and a page untouched since its commit has no protection marker
// either: neither is a write). fn gets each run. -1 when the kernel refused.
static long scan_written(uint64_t lo, uint64_t hi, void (*fn)(uint64_t s, uint64_t e, void *arg), void *arg) {
    struct page_region r[256];
    long runs = 0;
    for (uint64_t at = lo; at < hi;) {
        struct pm_scan_arg a = {.size = sizeof a, .flags = PM_SCAN_WP_MATCHING | PM_SCAN_CHECK_WPASYNC,
                                .start = at, .end = hi, .vec = (uint64_t)(uintptr_t)r, .vec_len = 256,
                                .category_inverted = PAGE_IS_PFNZERO,
                                .category_mask = PAGE_IS_WRITTEN | PAGE_IS_PFNZERO,
                                .category_anyof_mask = PAGE_IS_PRESENT | PAGE_IS_SWAPPED,
                                .return_mask = PAGE_IS_WRITTEN};
        long k = ioctl(pmfd, PAGEMAP_SCAN, &a);
        if (k < 0) return -1;
        for (long i = 0; i < k; i++) fn(r[i].start, r[i].end, arg);
        runs += k;
        if (a.walk_end <= at) break;
        at = a.walk_end;
    }
    return runs;
}

static int wp_range(uint64_t lo, uint64_t n, int on) {
    struct uffdio_writeprotect wp = {.range = {lo, n}, .mode = on ? UFFDIO_WRITEPROTECT_MODE_WP : 0};
    return !ioctl(uffd, UFFDIO_WRITEPROTECT, &wp);
}

static void probe_run(uint64_t s, uint64_t e, void *arg) {
    uint64_t *v = arg;   // {first start, last end, runs}
    if (!v[2]++) v[0] = s;
    v[1] = e;
}

// The OS watch, tried for real on two scratch host pages of the window's kind: protected, page 0 read, page 1 written;
// the scan must report page 1 alone, and nothing on a second scan. Leaves uffd and pmfd open when it worked.
static int oswatch_probe(void) {
    int fd = (int)syscall(SYS_userfaultfd, O_CLOEXEC | O_NONBLOCK | UFFD_USER_MODE_ONLY);
    struct uffdio_api api = {.api = UFFD_API, .features = UFFD_FEATURE_WP_ASYNC | UFFD_FEATURE_WP_UNPOPULATED};
    if (fd < 0 || ioctl(fd, UFFDIO_API, &api)) {
        if (fd >= 0) close(fd);
        return 0;
    }
    int pm = open("/proc/self/pagemap", O_RDONLY | O_CLOEXEC), mf = -1, ok = 0;
    void *p = MAP_FAILED;
    if (pm < 0) goto out;
    if (use_memfd) {
        mf = (int)syscall(SYS_memfd_create, "cradlekit-probe", MFD_CLOEXEC);
        if (mf < 0 || ftruncate(mf, (off_t)(2 * hp))) goto out;
        p = mmap(NULL, 2 * hp, PROT_READ | PROT_WRITE, MAP_SHARED, mf, 0);
    } else {
        p = mmap(NULL, 2 * hp, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    }
    if (p == MAP_FAILED) goto out;
    madvise(p, 2 * hp, MADV_NOHUGEPAGE);
    uint64_t a = (uint64_t)(uintptr_t)p;
    struct uffdio_register reg = {.range = {a, 2 * hp}, .mode = UFFDIO_REGISTER_MODE_WP};
    uffd = fd, pmfd = pm;   // scan_written and wp_range use them
    if (ioctl(fd, UFFDIO_REGISTER, &reg) || !wp_range(a, 2 * hp, 1)) goto out;
    (void)*(volatile uint8_t *)p;
    ((volatile uint8_t *)p)[hp] = 1;
    uint64_t v[3] = {0}, v2[3] = {0};
    long k1 = scan_written(a, a + 2 * hp, probe_run, v), k2 = scan_written(a, a + 2 * hp, probe_run, v2);
    ok = k1 == 1 && v[2] == 1 && v[0] == a + hp && v[1] == a + 2 * hp && k2 == 0;
    struct uffdio_range ur = {a, 2 * hp};
    ioctl(fd, UFFDIO_UNREGISTER, &ur);
out:
    if (p != MAP_FAILED) munmap(p, 2 * hp);
    if (mf >= 0) close(mf);
    if (!ok) {
        close(fd);
        if (pm >= 0) close(pm);
        uffd = pmfd = -1;
    }
    return ok;
}

void ck_os_info(CkOsInfo *o) {
    memset(o, 0, sizeof *o);
    // An arm64 kernel may run 16 KiB or 64 KiB pages; the core handles any power of two from 4 KiB
    long ps = sysconf(_SC_PAGESIZE);
    hp = ps >= 4096 ? (uint64_t)ps : 4096;
    o->host_page = o->pin_grain = o->chunk_min = hp;
    // Eager: the kernel backs a page on touch anyway, so a first-touch fault of ours would only add its cost
    o->eager_max = UINT64_MAX;
    o->chunk = 64 * 1024;
    const char *m = lx_env("WIN_MEMFD");
    use_memfd = m ? !strcmp(m, "1") : (plat_config.win_flags & PLAT_WIN_CFG_LINUX_MEMFD) != 0;
    o->sources = CK_SRC_MARKS | CK_SRC_PROTECT;
    if (!env_is("WIN_OSWATCH", "0") && oswatch_probe()) o->sources |= CK_SRC_OSWATCH;
    o->default_source = o->sources & CK_SRC_OSWATCH ? PLAT_WIN_SRC_OSWATCH : PLAT_WIN_SRC_PROTECT;
}

int ck_os_reserve(uint64_t base, uint64_t size, const char **why) {
    void *want = (void *)(uintptr_t)base, *p;
    win_base = base;
    if (use_memfd) {
        int fd = (int)syscall(SYS_memfd_create, "cradlekit-window", MFD_CLOEXEC | MFD_ALLOW_SEALING);
        if (fd < 0 || ftruncate(fd, (off_t)size)) {
            if (fd >= 0) close(fd);
            *why = "the window's memfd could not be made (memfd_create or ftruncate failed)";
            return 0;
        }
        // udmabuf wants the size sealed against shrinking (and the memfd writable: no F_SEAL_WRITE)
        fcntl(fd, F_ADD_SEALS, F_SEAL_SHRINK | F_SEAL_GROW);
        p = mmap(want, size, PROT_NONE, MAP_SHARED | MAP_NORESERVE | MAP_FIXED_NOREPLACE, fd, 0);
        if (p != want) {
            if (p != MAP_FAILED) munmap(p, size);   // a kernel without MAP_FIXED_NOREPLACE put it elsewhere
            close(fd);
            *why = "the window's address range is taken (mmap MAP_FIXED_NOREPLACE)";
            return 0;
        }
        // One bit per host page under the OS watch, lazily backed (16 MiB of address space for 512 GiB)
        void *w = mmap(NULL, (size_t)(size / hp / 8 + 1), PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (w == MAP_FAILED) {
            munmap(p, size);
            close(fd);
            *why = "no address space for the memfd window's watch bitmap";
            return 0;
        }
        watched = w;
        memfd = fd;
    } else {
        p = mmap(want, size, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_FIXED_NOREPLACE, -1, 0);
        if (p != want) {
            if (p != MAP_FAILED) munmap(p, size);
            *why = "the window's address range is taken (mmap MAP_FIXED_NOREPLACE)";
            return 0;
        }
    }
    madvise(p, size, MADV_NOHUGEPAGE);
    // The dirty table (the image's .bss): a mark costs a host page, not the 2 MiB a transparent huge page would populate
    // (t_window checks the table's cost)
    uint64_t t0 = ((uint64_t)(uintptr_t)plat_win_dirty_table + hp - 1) & ~(hp - 1);
    uint64_t t1 = ((uint64_t)(uintptr_t)plat_win_dirty_table + plat_win_dirty_table_bytes) & ~(hp - 1);
    if (t1 > t0) madvise((void *)(uintptr_t)t0, t1 - t0, MADV_NOHUGEPAGE);
    return 1;
}

void *ck_os_table(uint64_t size, const char **why) {
    size = (size + hp - 1) & ~(hp - 1);
    void *p = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (p == MAP_FAILED) {
        *why = "no address space for the window's tables";
        return NULL;
    }
    // A table costs a host page where it is touched, not 2 MiB
    madvise(p, size, MADV_NOHUGEPAGE);
    return p;
}

int ck_os_commit(uint64_t h, uint64_t n, int prot) { return !mprotect((void *)(uintptr_t)h, n, os_prot(prot)); }

static void watched_set(uint64_t addr, uint64_t n, int on) {
    if (!watched) return;
    for (uint64_t i = (addr - win_base) / hp, e = (addr + n - win_base) / hp; i < e; i++)
        if (on) watched[i >> 3] |= (uint8_t)(1u << (i & 7));
        else watched[i >> 3] &= (uint8_t)~(1u << (i & 7));
}

int ck_os_decommit(uint64_t h, uint64_t n) {
    if (mprotect((void *)(uintptr_t)h, n, PROT_NONE)) return 0;
    if (memfd < 0) return !madvise((void *)(uintptr_t)h, n, MADV_DONTNEED);
    // The memfd's pages: a hole punched (it reads zero, the memory is freed, the mappings are zapped)
    if (fallocate(memfd, FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE, (off_t)(h - win_base), (off_t)n)) return 0;
    // Shared memory has no zero page: the first read of the hole would map a fresh page, without write protection if
    // the zap dropped the uffd-wp marker, and the next scan would report it written. Protected again where watched.
    if (uffd >= 0 && watched)
        for (uint64_t a = h, e = h + n; a < e;) {
            uint64_t i = (a - win_base) / hp;
            int on = (watched[i >> 3] >> (i & 7)) & 1;
            uint64_t b = a + hp;
            while (b < e && (((watched[((b - win_base) / hp) >> 3] >> (((b - win_base) / hp) & 7)) & 1) == on)) b += hp;
            if (on) wp_range(a, b - a, 1);
            a = b;
        }
    return 1;
}

int ck_os_protect(uint64_t h, uint64_t n, int prot) { return !mprotect((void *)(uintptr_t)h, n, os_prot(prot)); }

int ck_os_fault_install(const char **why) {
    (void)why;
    lx_fault_install();
    return 1;
}

// The core asks per guest page (4 KiB); the kernel watches host pages: rounded out (on a 16 KiB-page arm64 kernel a
// neighbour guest page of another source shares the host page's watch).
int ck_os_watch(uint64_t addr, uint64_t n, int on) {
    if (uffd < 0) return 0;
    uint64_t lo = addr & ~(hp - 1), hi = (addr + n + hp - 1) & ~(hp - 1);
    if (on) {
        struct uffdio_register reg = {.range = {lo, hi - lo}, .mode = UFFDIO_REGISTER_MODE_WP};
        if (ioctl(uffd, UFFDIO_REGISTER, &reg)) return 0;
        // Nothing written yet: every page protected now, populated or not (WP_UNPOPULATED: none ptes get markers)
        if (!wp_range(lo, hi - lo, 1)) {
            struct uffdio_range ur = {lo, hi - lo};
            ioctl(uffd, UFFDIO_UNREGISTER, &ur);
            return 0;
        }
        watched_set(lo, hi - lo, 1);
        return 1;
    }
    struct uffdio_range ur = {lo, hi - lo};   // unregistering also drops the protection
    watched_set(lo, hi - lo, 0);
    return !ioctl(uffd, UFFDIO_UNREGISTER, &ur);
}

typedef struct {
    uint64_t lo, hi;
    uint8_t *dirty;
} Collect;
static void collect_run(uint64_t s, uint64_t e, void *arg) {
    Collect *c = arg;
    if (s < c->lo) s = c->lo;
    if (e > c->hi) e = c->hi;
    for (uint64_t a = s; a < e; a += 4096) __atomic_store_n(&c->dirty[(a - c->lo) >> 12], (uint8_t)1, __ATOMIC_RELEASE);
}

int ck_os_watch_collect(uint64_t addr, uint64_t n, uint8_t *dirty) {
    if (pmfd < 0) return 0;
    Collect c = {addr, addr + n, dirty};
    uint64_t lo = addr & ~(hp - 1), hi = (addr + n + hp - 1) & ~(hp - 1);
    return scan_written(lo, hi, collect_run, &c) >= 0;
}

// Nothing to keep apart: the GPU imports the pages as they are (userptr), or as dma-bufs of the memfd (udmabuf pins
// its pages itself).
int ck_os_pin(uint64_t addr, uint64_t n) {
    (void)addr, (void)n;
    return 1;
}

// PAGEMAP_SCAN for populated pages (present or swapped out) that are not the shared zero page; mincore on a kernel
// without PAGEMAP_SCAN (it counts zero-page reads too). A memfd page that is in the file but not mapped here (not yet
// faulted in, or reclaimed to swap) is not counted.
uint64_t ck_os_resident(uint64_t addr, uint64_t n) {
    uint64_t end = addr + n, got = 0, lo = addr & ~(hp - 1), hi = (end + hp - 1) & ~(hp - 1);
    int fd = pmfd >= 0 ? pmfd : resfd;
    if (fd < 0) {
        int f = open("/proc/self/pagemap", O_RDONLY | O_CLOEXEC), none = -1;
        if (f >= 0 && !__atomic_compare_exchange_n(&resfd, &none, f, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) close(f);
        fd = resfd;
    }
    struct page_region r[256];
    for (uint64_t at = lo; fd >= 0 && at < hi;) {
        struct pm_scan_arg a = {.size = sizeof a, .start = at, .end = hi, .vec = (uint64_t)(uintptr_t)r, .vec_len = 256,
                                .category_inverted = PAGE_IS_PFNZERO, .category_mask = PAGE_IS_PFNZERO,
                                .category_anyof_mask = PAGE_IS_PRESENT | PAGE_IS_SWAPPED,
                                .return_mask = PAGE_IS_PRESENT | PAGE_IS_SWAPPED};
        long k = ioctl(fd, PAGEMAP_SCAN, &a);
        if (k < 0) {
            fd = -1;
            break;
        }
        for (long i = 0; i < k; i++) {
            uint64_t s = r[i].start < addr ? addr : r[i].start, e = r[i].end > end ? end : r[i].end;
            if (e > s) got += e - s;
        }
        if (a.walk_end <= at) break;
        at = a.walk_end;
    }
    if (fd >= 0) return got;
    got = 0;   // no PAGEMAP_SCAN (before 6.7): mincore
    unsigned char v[256];
    for (uint64_t h = lo; h < hi;) {
        uint64_t k = (hi - h) / hp;
        if (k > sizeof v) k = sizeof v;
        if (mincore((void *)(uintptr_t)h, (size_t)(k * hp), v)) {
            if (errno != ENOMEM) return UINT64_MAX;
            if (k > 1 && !mincore((void *)(uintptr_t)h, (size_t)hp, v) && (v[0] & 1)) {
                uint64_t e = h + hp;
                got += (e > end ? end : e) - (h < addr ? addr : h);
            }
            h += hp;   // a hole in the address space: step past it one page at a time
            continue;
        }
        for (uint64_t i = 0; i < k; i++) {
            if (!(v[i] & 1)) continue;
            uint64_t s = h + i * hp, e = s + hp;
            got += (e > end ? end : e) - (s < addr ? addr : s);
        }
        h += k * hp;
    }
    return got;
}

int ck_os_memfd(void) { return memfd; }

#if defined(__aarch64__)
#define WUC_PC(u) ((u)->uc_mcontext.pc)
static uint64_t wuc_ret(const ucontext_t *u, uint64_t fault) { (void)fault; return (uint64_t)u->uc_mcontext.regs[30]; }
#else
#define WUC_PC(u) ((u)->uc_mcontext.gregs[REG_RIP])
// The word at rsp. A fault in the page of rsp or next to it may be the stack itself (an overflow into its guard):
// that word is read with a system call that cannot fault again; any other fault reads it in place, as nearly every
// window fault (first touches, PROTECT marks) is far from the stack and a system call each was measurable.
static uint64_t wuc_ret(const ucontext_t *u, uint64_t fault) {
    uint64_t sp = (uint64_t)u->uc_mcontext.gregs[REG_RSP], ret = 0;
    if (!sp || (sp & 7)) return 0;
    uint64_t page = sp & ~(uint64_t)4095;
    if (fault + 4096 < page || fault >= page + 2 * 4096) return *(const uint64_t *)(uintptr_t)sp;
    return plat_mem_read(sp, &ret, sizeof ret) ? ret : 0;
}
#endif

// From linux_mem.c's signal handler, before anything else of it: 1 when the window's core (or the access hook) took
// the fault. err is the handler's x86-style error code (2 a write, 16 an instruction fetch; derived from the ESR on
// arm64). x86-64: the leaf's return address is the word at rsp; arm64: x30.
int lx_window_fault(int sig, siginfo_t *si, ucontext_t *u, long err) {
    if (sig != SIGSEGV && sig != SIGBUS) return 0;
    uint64_t pc = (uint64_t)WUC_PC(u), resume = pc;
    uint64_t addr = (uint64_t)(uintptr_t)si->si_addr;
    CkFault f = {addr, pc, wuc_ret(u, addr), (err & 16) ? 8 : (err & 2) ? 1 : 0, &resume};
    if (!ck_win_fault(&f)) return 0;
    if (resume != pc) WUC_PC(u) = resume;
    return 1;
}
