// SPDX-License-Identifier: GPL-3.0-or-later
// New for CradleKit.
// The PS5 guest window's primitives (src/ps5/ps5_window.c) under the window's core (src/window.c), run on macOS over a
// stand-in of the console's calls: direct memory is an unlinked temporary file (allocated in 64 KiB blocks, filled with
// 0xa5 at each allocation as the console hands back what the memory last held), sceKernelMapDirectMemory maps it,
// sceKernelReserveVirtualRange and ps5_vrange_* are PROT_NONE mappings, sceKernelMprotect is mprotect (its GPU bits kept
// in a table for the checks). Both files are included with their exported names changed, so the host's own backend
// (src/darwin, linked in) is not involved; a SIGSEGV/SIGBUS handler hands faults to ps5_win_fault as ps5_mem.c's does.
// Covers reservation and lazy table backing, mixed 4 KiB guest permissions, overlapping imports,
// rollback, syscall backing, and mark consumption. The checks model the kernel calls.

#if defined(__APPLE__) && !defined(__PROSPERO__)
#define _DARWIN_C_SOURCE
#define CK_PS5_WINDOW_HOST
#include <errno.h>
#include <fcntl.h>
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <pthread.h>
#include <setjmp.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/ucontext.h>
#include <unistd.h>

// ---- the core's and the backend's exported names, changed (the library linked in has its own)
#define plat_win_dirty_table t5_plat_win_dirty_table
#define plat_win_dirty_table_bytes t5_plat_win_dirty_table_bytes
#define plat_win_dirty_mask t5_plat_win_dirty_mask
#define plat_win_init t5_plat_win_init
#define plat_win_base t5_plat_win_base
#define plat_win_span t5_plat_win_span
#define plat_win_limit t5_plat_win_limit
#define plat_win_host_page t5_plat_win_host_page
#define plat_win_reserve t5_plat_win_reserve
#define plat_win_release t5_plat_win_release
#define plat_win_commit t5_plat_win_commit
#define plat_win_decommit t5_plat_win_decommit
#define plat_win_protect t5_plat_win_protect
#define plat_win_state t5_plat_win_state
#define plat_win_commit_policy t5_plat_win_commit_policy
#define plat_win_mark_range t5_plat_win_mark_range
#define plat_win_watch t5_plat_win_watch
#define plat_win_written t5_plat_win_written
#define plat_win_access_hook t5_plat_win_access_hook
#define plat_win_resume_hook t5_plat_win_resume_hook
#define plat_win_kernel_access t5_plat_win_kernel_access
#define plat_win_read t5_plat_win_read
#define plat_win_readable t5_plat_win_readable
#define plat_win_import_hold t5_plat_win_import_hold
#define plat_win_import_release t5_plat_win_import_release
#define plat_win_gpu_pinned_any t5_plat_win_gpu_pinned_any
#define plat_win_stats t5_plat_win_stats
#define plat_win_resident t5_plat_win_resident
#define plat_win_memfd t5_plat_win_memfd
#define ck_win_fault t5_ck_win_fault
#define ck_win_host_prot t5_ck_win_host_prot
#define ck_win_contains t5_ck_win_contains
#define ck_win_resumed t5_ck_win_resumed
#define ck_os_info t5_ck_os_info
#define ck_os_reserve t5_ck_os_reserve
#define ck_os_table t5_ck_os_table
#define ck_os_commit t5_ck_os_commit
#define ck_os_decommit t5_ck_os_decommit
#define ck_os_protect t5_ck_os_protect
#define ck_os_fault_install t5_ck_os_fault_install
#define ck_os_watch t5_ck_os_watch
#define ck_os_watch_collect t5_ck_os_watch_collect
#define ck_os_pin t5_ck_os_pin
#define ck_os_pinned t5_ck_os_pinned
#define ck_os_unpin t5_ck_os_unpin
#define ck_os_resident t5_ck_os_resident
#define ck_os_memfd t5_ck_os_memfd

#include "platform.h"
#include "t.h"

// ---- the console's calls, stood in for
#define PS5_KERNEL_PROT_CPU_READ 0x01
#define PS5_KERNEL_PROT_CPU_WRITE 0x02
#define PS5_KERNEL_PROT_GPU_READ 0x10
#define PS5_KERNEL_PROT_GPU_WRITE 0x20
#define PS5_KERNEL_MAP_FIXED 0x10
#define PS5_KERNEL_DIRECT_TYPE_CPU 12
#define PS5_KERNEL_PAGE_SIZE ((size_t)0x4000)
#define PS5_SHM_NO_PLACE ((int)0x80ff0101)

#define FAKE_DM (512ull << 20)
#define BLK 0x10000ull
#define NBLK (FAKE_DM / BLK)
#define TRACK_LO 0x8000000000ull   // the default window's first 64 MiB: their host pages' protection is kept
#define TRACK_N 4096
static int dm_fd = -1;
static uint8_t *dm_view;
static uint8_t blk_used[NBLK];
static int64_t blocks_live, maps_scratch, maps_fixed;
static int kprot_of[TRACK_N];   // the last protection given to each tracked host page (GPU bits included)

static int host_prot(int p) {
    return (p & PS5_KERNEL_PROT_CPU_WRITE ? PROT_READ | PROT_WRITE : 0) | (p & PS5_KERNEL_PROT_CPU_READ ? PROT_READ : 0);
}
static void track(uint64_t a, uint64_t len, int p) {
    for (uint64_t h = a & ~0x3fffull; h < a + len; h += 0x4000)
        if (h >= TRACK_LO && h < TRACK_LO + TRACK_N * 0x4000ull) kprot_of[(h - TRACK_LO) / 0x4000] = p;
}
static int32_t sceKernelAllocateDirectMemory(int64_t lo, int64_t hi, size_t len, size_t align, int type, int64_t *out) {
    (void)lo, (void)hi, (void)align, (void)type;
    uint64_t n = (len + BLK - 1) / BLK;
    for (uint64_t i = 0; i + n <= NBLK; i++) {
        uint64_t k = 0;
        while (k < n && !blk_used[i + k]) k++;
        if (k < n) {
            i += k;
            continue;
        }
        memset(blk_used + i, 1, (size_t)n);
        memset(dm_view + i * BLK, 0xa5, (size_t)(n * BLK));   // what the memory last held
        blocks_live += (int64_t)n;
        *out = (int64_t)(i * BLK);
        return 0;
    }
    return -1;
}
static int64_t fail_release_start = -1;
static int32_t sceKernelReleaseDirectMemory(int64_t start, size_t len) {
    if (start == fail_release_start) return -1;
    uint64_t i = (uint64_t)start / BLK, n = (len + BLK - 1) / BLK;
    memset(blk_used + i, 0, (size_t)n);
    blocks_live -= (int64_t)n;
    return 0;
}
static uint64_t fail_map_at;
static uint64_t fail_restore_at;
static uint64_t fail_unmap_at;
static int32_t sceKernelMapDirectMemory(void **addr, size_t len, int prot, int flags, int64_t start, size_t align) {
    (void)align;
    int fixed = flags & PS5_KERNEL_MAP_FIXED;
    if (fixed && fail_map_at && (uintptr_t)*addr == fail_map_at) return -1;
    void *p = mmap(fixed ? *addr : NULL, len, host_prot(prot), MAP_SHARED | (fixed ? MAP_FIXED : 0), dm_fd, start);
    if (p == MAP_FAILED) return -1;
    if (fixed) maps_fixed++, track((uint64_t)(uintptr_t)p, len, prot);
    else maps_scratch++;
    *addr = p;
    return 0;
}
static int32_t sceKernelMunmap(void *a, size_t len) {
    return (uintptr_t)a == fail_unmap_at || munmap(a, len) ? -1 : 0;
}
static int ps5_vrange_reserve(size_t bytes, void *hint, size_t alignment, void **base);
static int32_t sceKernelReserveVirtualRange(void **addr, size_t len, int flags, size_t align) {
    if (!(flags & PS5_KERNEL_MAP_FIXED)) return ps5_vrange_reserve(len, *addr, align, addr);
    if ((uintptr_t)*addr == fail_restore_at) return -1;
    void *p = mmap(*addr, len, PROT_NONE, MAP_PRIVATE | MAP_ANON | MAP_FIXED, -1, 0);
    if (p == MAP_FAILED) return -1;
    track((uint64_t)(uintptr_t)p, len, 0);
    *addr = p;
    return 0;
}
static int32_t sceKernelMprotect(const void *a, size_t len, int prot) {
    if (mprotect((void *)(uintptr_t)a, len, host_prot(prot))) return -1;
    track((uint64_t)(uintptr_t)a, len, prot);
    return 0;
}
static int64_t sceKernelGetDirectMemorySize(void) { return (int64_t)FAKE_DM; }
static int vm_fixed(uint64_t at, uint64_t len) {   // PROT_NONE at exactly at, refused when anything is there
    mach_vm_address_t a = at;
    if (mach_vm_allocate(mach_task_self(), &a, len, VM_FLAGS_FIXED) != KERN_SUCCESS) return PS5_SHM_NO_PLACE;
    mach_vm_protect(mach_task_self(), a, len, FALSE, VM_PROT_NONE);
    return 0;
}
static int ps5_vrange_reserve_at(void *address, size_t bytes) {
    return (uintptr_t)address == fail_restore_at ? PS5_SHM_NO_PLACE : vm_fixed((uint64_t)(uintptr_t)address, bytes);
}
static int ps5_vrange_reserve(size_t bytes, void *hint, size_t alignment, void **base) {
    (void)hint;
    uint8_t *p = mmap(NULL, bytes + alignment, PROT_NONE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (p == MAP_FAILED) return -1;
    uint8_t *a = (uint8_t *)(((uintptr_t)p + alignment - 1) & ~(uintptr_t)(alignment - 1));
    if (a > p) munmap(p, (size_t)(a - p));
    if (a + bytes < p + bytes + alignment) munmap(a + bytes, (size_t)(p + bytes + alignment - (a + bytes)));
    *base = a;
    return 0;
}
static int ps5_vrange_release(void *base, size_t bytes) { return munmap(base, bytes); }

// ---- the rest of the backend, stood in for
// ps5_gametext.c's part: the image's dirty table (defined below) left reserved in .lazybss; lazy_state -1 stands for a
// table linked in .bss
static int lazy_state = 1, lazy_reserved;
int ps5_lazy_table(uint64_t *lo, uint64_t *hi);
static void fault_install_here(void);
void ps5_fault_install(void) { fault_install_here(); }

#include "../src/window.c"
#include "../src/ps5/ps5_window.c"
#include "../src/ps5/ps5_stack.c"

// The image's table, as a title's plat_config.c or src/window_table.c defines it (Mach-O zerofill here)
PLAT_WIN_DIRTY_TABLE(PLAT_WIN_DEFAULT_SPAN);
int ps5_lazy_table(uint64_t *lo, uint64_t *hi) {
    *lo = (uint64_t)(uintptr_t)plat_win_dirty_table, *hi = *lo + plat_win_dirty_table_bytes;
    if (lazy_state > 0 && !lazy_reserved) {   // reserved, no memory: what .preinit_array leaves
        lazy_reserved = mmap(plat_win_dirty_table, plat_win_dirty_table_bytes, PROT_NONE, MAP_PRIVATE | MAP_ANON | MAP_FIXED,
                             -1, 0) == (void *)plat_win_dirty_table;
    }
    return lazy_state;
}

// ---- faults: ps5_mem.c's order, reduced to the new window; a probe that faults for good jumps back
static sigjmp_buf probe_jb;
static volatile int probing, faults_seen;
static Ps5FaultRetry retries[PS5_FAULT_RETRY_SLOTS];
typedef struct {
    uint32_t tid;
    uint64_t addr;
    int succeeded;
} RetryContender;
static unsigned retry_start;

static void *claim_retry_slot(void *arg) {
    RetryContender *test = arg;
    while (!__atomic_load_n(&retry_start, __ATOMIC_ACQUIRE)) sched_yield();
    test->succeeded = ps5_fault_retry(retries, test->tid, test->addr, 0);
    return NULL;
}

static volatile uintptr_t injected_addr;
static void handler(int sig, siginfo_t *si, void *uc) {
    ucontext_t *u = uc;
    int access = 0;
#if defined(__aarch64__)
    uint64_t esr = (uint64_t)u->uc_mcontext->__es.__esr, ec = (esr >> 26) & 0x3f;
    access = (ec == 0x20 || ec == 0x21) ? 8 : ((ec == 0x24 || ec == 0x25) && (esr & (1u << 6))) ? 1 : 0;
    uint64_t pc = (uint64_t)__darwin_arm_thread_state64_get_pc(u->uc_mcontext->__ss);
    uint64_t sp = (uint64_t)__darwin_arm_thread_state64_get_sp(u->uc_mcontext->__ss);
#else
    access = (u->uc_mcontext->__es.__err & 2) ? 1 : 0;
    uint64_t pc = (uint64_t)u->uc_mcontext->__ss.__rip;
    uint64_t sp = (uint64_t)u->uc_mcontext->__ss.__rsp;
#endif
    uint64_t resume = pc;
    faults_seen++;
    uint64_t addr = (uintptr_t)si->si_addr;
    if (sig == SIGSEGV && injected_addr) {
        addr = injected_addr;
        injected_addr = 0;
        access = 1;
    }
    uint64_t tid;
    pthread_threadid_np(NULL, &tid);
    int handled = ps5_stack_fault(addr, access, (uint32_t)tid);
    if (!handled) {
        uint64_t ret = 0;
        mach_vm_size_t got;
        if (addr - sp >= sizeof ret)
            mach_vm_read_overwrite(mach_task_self(), sp, sizeof ret, (uintptr_t)&ret, &got);
        handled = ps5_win_fault(addr, access, pc, ret, &resume);
    }
    if (handled && ps5_fault_retry(retries, (uint32_t)tid, addr, handled == 1)) return;
    if (probing) siglongjmp(probe_jb, 1);
    signal(sig, SIG_DFL);
}
static void fault_install_here(void) {
    static uint8_t alt[64 * 1024];
    stack_t ss = {.ss_sp = alt, .ss_size = sizeof alt};
    sigaltstack(&ss, NULL);
    struct sigaction sa = {.sa_sigaction = handler, .sa_flags = SA_SIGINFO | SA_ONSTACK};
    sigfillset(&sa.sa_mask);
    sigaction(SIGSEGV, &sa, NULL);
    sigaction(SIGBUS, &sa, NULL);
}
// 1 when the access went through (after any number of faults the library answered)
static int try_write(uint64_t a, uint8_t v) {
    probing = 1;
    if (sigsetjmp(probe_jb, 1)) {
        probing = 0;
        return 0;
    }
    *(volatile uint8_t *)(uintptr_t)a = v;
    probing = 0;
    return 1;
}
static int try_read(uint64_t a, uint8_t *v) {
    probing = 1;
    if (sigsetjmp(probe_jb, 1)) {
        probing = 0;
        return 0;
    }
    *v = *(volatile uint8_t *)(uintptr_t)a;
    probing = 0;
    return 1;
}

// A Mesa-style pthread inherits this mask and never installs an alternate stack.
static void *foreign_store(void *p) {
    sigset_t mask;
    sigfillset(&mask);
    sigdelset(&mask, SIGSEGV);
    sigdelset(&mask, SIGSYS);
    if (pthread_sigmask(SIG_SETMASK, &mask, NULL)) return p;
    stack_t alt;
    if (sigaltstack(NULL, &alt) || !(alt.ss_flags & SS_DISABLE)) return p;
    lock();
    // Darwin uses SIGBUS for these VM mappings. Inject the PS5-style SIGSEGV first
    // with Mesa's exact mask, then exercise a real Darwin access fault on the next unit.
    injected_addr = (uintptr_t)p;
    if (raise(SIGSEGV) || injected_addr) {
        unlock();
        return p;
    }
    *(volatile uint8_t *)p = 0x37;
    sigdelset(&mask, SIGBUS);
    if (pthread_sigmask(SIG_SETMASK, &mask, NULL)) {
        unlock();
        return p;
    }
    *((volatile uint8_t *)p + BLK) = 0x38;
    unlock();
    return NULL;
}

#define KB 1024ull
#define MB (1024 * KB)
#define GB (1024 * MB)
#define PG 4096ull
#define CRW (PS5_KERNEL_PROT_CPU_READ | PS5_KERNEL_PROT_CPU_WRITE)
#define GRW (PS5_KERNEL_PROT_GPU_READ | PS5_KERNEL_PROT_GPU_WRITE)
static uint64_t B;
static int kp(uint64_t h) { return kprot_of[(h - TRACK_LO) / 0x4000]; }
static int all_zero(uint64_t a, uint64_t n) {
    for (uint64_t i = 0; i < n; i++)
        if (((volatile uint8_t *)(uintptr_t)a)[i]) return 0;
    return 1;
}
static int unit_backed(uint64_t a) { return (ustate(upeek(a & ~(UNIT - 1))) & U_BACKED) != 0; }

int main(void) {
    char name[1024];
    const char *tmp = getenv("TMPDIR");
    if (!tmp) tmp = "/tmp";
    if (snprintf(name, sizeof name, "%s/ck-ps5w-XXXXXX", tmp) >= (int)sizeof name) return 1;
    dm_fd = mkstemp(name);
    if (dm_fd < 0) {
        perror("mkstemp");
        return 1;
    }
    unlink(name);
    if (ftruncate(dm_fd, (off_t)FAKE_DM)) {
        perror("ftruncate");
        return 1;
    }
    dm_view = mmap(NULL, FAKE_DM, PROT_READ | PROT_WRITE, MAP_SHARED, dm_fd, 0);
    T_CHECK(dm_view != MAP_FAILED);

    // 0. refused: with the old plat_mem_* window reserved (never both on the console), and a window past 0xFC_0000_0000
    const char *why = NULL;
    T_CHECK(!ck_os_reserve(PLAT_WIN_DEFAULT_BASE, 512 * GB, &why) && strstr(why, "0xFC_0000_0000"));
    lazy_state = -1;   // a title whose linker script left the table in .bss
    T_CHECK(!ck_os_reserve(PLAT_WIN_DEFAULT_BASE, 496 * GB, &why) && strstr(why, ".lazybss"));
    lazy_state = 0;    // ... or with no .lazybss at all
    T_CHECK(!ck_os_reserve(PLAT_WIN_DEFAULT_BASE, 496 * GB, &why) && strstr(why, ".lazybss"));
    lazy_state = 1;
    T_EQ_U64(P.size, 0);

    // 1. init: the window [512 GiB, 1008 GiB), the tables reserved (the image's dirty table registered, not mapped)
    int up = plat_win_init(&why);
    T_CHECK(up);
    if (!up) {
        fprintf(stderr, "plat_win_init: %s\n", why ? why : "?");
        return T_DONE();
    }
    B = plat_win_base();
    T_EQ_U64(B, PLAT_WIN_DEFAULT_BASE);
    T_EQ_U64(plat_win_host_page(), 16384);
    T_EQ_U64(plat_win_span(), 512 * GB);
    T_EQ_U64(plat_win_limit(), 0xFC00000000ull);
    T_EQ_U64(P.base, B);
    T_EQ_U64(P.end, 0xFC00000000ull);
    T_EQ_U64(P.npieces, 31);                      // 496 GiB in 16 GiB pieces
    T_CHECK(lazy_reserved);
    T_EQ_U64(plat_win_dirty_table_bytes, 128 * MB);
    T_EQ_U64(P.nt, 4);                            // units, dirty, pages, host pages
    T_EQ_U64(P.t[1].lo, (uint64_t)(uintptr_t)plat_win_dirty_table);
    T_EQ_U64(P.t[1].size, 128 * MB);              // the span's table, though the window is 496 GiB
    T_EQ_U64(P.t[2].size, 124 * MB);              // the page table: the window's pages only
    T_CHECK(P.t[1].shift == 12 && P.t[2].shift == 12 && P.t[3].shift == 14 && P.t[0].shift == 16);
    T_EQ_U64(P.parts, 0);                         // nothing backed until touched
    CkOsInfo o;
    ck_os_info(&o);
    T_CHECK(!(o.sources & CK_SRC_PROTECT) && o.default_source == PLAT_WIN_SRC_MARKS && o.pin_grain == 65536);
    ck_os_info(&o);
    T_CHECK(!ck_os_reserve(B, plat_win_limit() - B, &why));   // once only

    // 2. eager commit: one unit, zeroed before it was placed (the allocation was filled with 0xa5)
    uint64_t r = B + 1 * MB;
    T_CHECK(plat_win_reserve(r, 32 * MB));
    int64_t scratch0 = maps_scratch, fixed0 = maps_fixed;
    T_CHECK(plat_win_commit(r, 64 * KB, PLAT_WIN_RW, 0));
    T_EQ_U64(P.units, 1);
    T_CHECK(unit_backed(r));
    // every placement (the unit, and the tables' parts the commit touched) zeroed at a scratch mapping first
    T_CHECK(maps_fixed - fixed0 >= 1);
    T_EQ_U64(maps_scratch - scratch0, maps_fixed - fixed0);
    T_CHECK(all_zero(r, 64 * KB));
    for (int k = 0; k < 4; k++) T_EQ_U64(kp(r + k * 16 * KB), CRW);
    T_CHECK(P.parts >= 1);   // the units' table's first part (and the core's tables, touched by faults)

    // 3. a unit backed for one host page: the others inaccessible
    uint64_t u2 = r + 64 * KB;
    T_CHECK(plat_win_commit(u2, 16 * KB, PLAT_WIN_R, 0));
    T_EQ_U64(P.units, 2);
    T_EQ_U64(kp(u2), PS5_KERNEL_PROT_CPU_READ);
    T_EQ_U64(kp(u2 + 16 * KB), 0);
    uint8_t v = 1;
    T_CHECK(try_read(u2, &v) && v == 0);
    T_CHECK(!try_write(u2, 1));                  // read-only for the guest
    T_CHECK(!try_write(u2 + 16 * KB, 1));        // not committed
    T_CHECK(plat_win_commit(u2 + 16 * KB, 16 * KB, PLAT_WIN_RW, 0));   // the same unit: no new one
    T_EQ_U64(P.units, 2);
    T_EQ_U64(kp(u2 + 16 * KB), CRW);
    T_CHECK(try_write(u2 + 16 * KB, 3));

    // 4. first touch: the 1 MiB chunk around it backed, 16 units
    uint64_t t0 = r + 4 * MB;
    T_CHECK(plat_win_commit(t0, 8 * MB, PLAT_WIN_RW, PLAT_WIN_ON_TOUCH));
    T_EQ_U64(P.units, 2);
    T_CHECK(!unit_backed(t0));
    int f0 = faults_seen;
    T_CHECK(try_write(t0 + 300 * KB, 7));
    T_CHECK(faults_seen > f0);
    T_EQ_U64(P.units, 18);
    PlatWinStats s;
    plat_win_stats(&s);
    T_EQ_U64(s.touch_faults, 1);
    T_EQ_U64(s.backed, 1 * MB + 96 * KB);   // 16 units, and the four host pages of 2. and two of 3.
    T_CHECK(all_zero(t0, 300 * KB) && all_zero(t0 + 300 * KB + 1, MB - 300 * KB - 1));

    // 5. decommit: whole units given back (their memory released), reading zero when committed again
    int64_t live = blocks_live;
    T_CHECK(plat_win_decommit(t0, 8 * MB));
    T_EQ_U64(P.units, 2);
    T_EQ_U64(live - blocks_live, 16);
    T_CHECK(!unit_backed(t0));
    T_EQ_U64(kp(t0), 0);
    T_CHECK(plat_win_commit(t0, 64 * KB, PLAT_WIN_RW, PLAT_WIN_EAGER));
    T_CHECK(all_zero(t0, 64 * KB));

    // 6. a unit partly decommitted: its host page zeroed in place and left inaccessible, the unit kept; given back when
    // its last host page goes
    uint64_t p0 = r + 16 * MB;
    T_CHECK(plat_win_commit(p0, 64 * KB, PLAT_WIN_RW, PLAT_WIN_EAGER));
    memset((void *)(uintptr_t)p0, 0x11, 64 * KB);
    uint64_t units = P.units;
    T_CHECK(plat_win_decommit(p0, 16 * KB));
    T_EQ_U64(P.units, units);
    T_CHECK(unit_backed(p0));
    T_EQ_U64(kp(p0), 0);
    T_CHECK(!try_read(p0, &v));
    T_EQ_U64(*(volatile uint8_t *)(uintptr_t)(p0 + 16 * KB), 0x11);
    T_CHECK(plat_win_commit(p0, 16 * KB, PLAT_WIN_RW, 0));
    T_CHECK(all_zero(p0, 16 * KB));
    T_CHECK(plat_win_decommit(p0 + 16 * KB, 48 * KB));   // the rest: the unit keeps p0's host page
    T_CHECK(unit_backed(p0));
    T_CHECK(plat_win_decommit(p0, 16 * KB));             // and now none
    T_CHECK(!unit_backed(p0));
    T_EQ_U64(P.units, units - 1);

    // 7. protection per host page: two guest pages straddling a host-page boundary
    uint64_t hb = r + 20 * MB + 16 * KB;   // a host page boundary
    T_CHECK(plat_win_commit(hb - PG, PG, PLAT_WIN_RW, 0));
    T_CHECK(plat_win_commit(hb, PG, PLAT_WIN_R, 0));
    T_EQ_U64(kp(hb - 16 * KB), CRW);
    T_EQ_U64(kp(hb), PS5_KERNEL_PROT_CPU_READ);
    T_CHECK(try_write(hb - 1, 1));
    T_CHECK(!try_write(hb, 1));
    T_CHECK(plat_win_protect(hb, PG, PLAT_WIN_RW));
    T_EQ_U64(kp(hb), CRW);
    T_CHECK(try_write(hb, 1));
    T_CHECK(plat_win_protect(hb - PG, PG, PLAT_WIN_R));
    T_EQ_U64(kp(hb - 16 * KB), PS5_KERNEL_PROT_CPU_READ);

    // Import a lazy range spanning two units and a second payload sharing the first host page.
    const uint64_t g0 = r + 24 * MB;
    const uint64_t page = 16 * KB;
    T_CHECK(plat_win_commit(g0 + PG, 128 * KB - PG, PLAT_WIN_RW, PLAT_WIN_ON_TOUCH));
    T_EQ_U64(plat_win_resident(g0, 128 * KB), 0);
    T_CHECK(plat_win_import_hold(g0, page * 2, g0 + PG, PG, 1) != NULL);
    fail_map_at = g0 + 64 * KB;
    T_CHECK(plat_win_import_hold(g0, 128 * KB, g0 + PG, 128 * KB - PG, 0) != NULL);
    T_EQ_U64(P.pinned, 0);
    T_EQ_U64(plat_win_resident(g0, 128 * KB), 0);
    fail_map_at = 0;
    T_CHECK(!plat_win_import_hold(g0, 128 * KB, g0 + PG, 128 * KB - PG, 0));
    T_EQ_U64(P.pinned, 2);
    T_EQ_U64(plat_win_resident(g0, 128 * KB), 128 * KB);
    T_EQ_U64(plat_win_state(g0, NULL, NULL), PLAT_WIN_RESERVED);
    *(uint8_t *)(uintptr_t)(g0 + PG) = 0x22;

    T_CHECK(!sceKernelMprotect((void *)(uintptr_t)g0, page, CRW | PS5_KERNEL_PROT_GPU_READ));
    const uint64_t calls = P.prot_calls;
    T_CHECK(!plat_win_import_hold(g0, page, g0 + PG, PG, 0));
    T_CHECK(plat_win_commit(g0, PG, PLAT_WIN_RW, PLAT_WIN_EAGER));
    T_CHECK(!plat_win_protect(g0 + 2 * PG, PG, PLAT_WIN_R));
    T_CHECK(!plat_win_decommit(g0 + 2 * PG, PG));
    T_EQ_U64(kp(g0), CRW | PS5_KERNEL_PROT_GPU_READ);
    T_EQ_U64(P.prot_calls, calls);
    plat_win_import_release(g0, 128 * KB, g0 + PG, 128 * KB - PG);
    uint64_t rounded_lo, rounded_hi;
    T_EQ_U64(ps5_protect_span(B - PG, 2 * PG, B, plat_win_limit(), &rounded_lo, &rounded_hi), (uint64_t)-1);
    T_EQ_U64(ps5_protect_span(plat_win_limit() - PG, 2 * PG, B, plat_win_limit(), &rounded_lo, &rounded_hi),
             (uint64_t)-1);
    T_EQ_U64(ps5_protect_span(UINT64_MAX - 15, 4, B, plat_win_limit(), &rounded_lo, &rounded_hi), (uint64_t)-1);
    T_EQ_U64(ps5_protect_span(g0 + PG, PG, B, plat_win_limit(), &rounded_lo, &rounded_hi), 1);
    T_EQ_U64(rounded_hi - rounded_lo, page);
    T_CHECK(plat_win_protect(g0 + page, PG, PLAT_WIN_R));
    T_CHECK(plat_win_decommit(g0 + page, page));
    T_CHECK(plat_win_commit(g0 + page, page, PLAT_WIN_RW, PLAT_WIN_EAGER));
    T_CHECK(all_zero(g0 + page, page));
    T_EQ_U64(kp(g0), CRW | PS5_KERNEL_PROT_GPU_READ);
    T_EQ_U64(plat_ps5_import_units(), 1);
    *(uint8_t *)(uintptr_t)g0 = 0x35;
    T_CHECK(plat_win_protect(g0, PG, PLAT_WIN_R));
    T_CHECK(plat_win_decommit(g0, PG));
    T_CHECK(plat_win_commit(g0, PG, PLAT_WIN_RW, PLAT_WIN_EAGER));
    T_CHECK(all_zero(g0, PG));
    T_CHECK(plat_win_release(g0, PG));
    T_CHECK(!plat_win_release(g0 + PG, PG));
    T_EQ_U64(kp(g0), CRW | PS5_KERNEL_PROT_GPU_READ);
    T_EQ_U64(*(uint8_t *)(uintptr_t)(g0 + PG), 0x22);
    plat_win_import_release(g0, page, g0 + PG, PG);
    T_EQ_U64(P.pinned, 0);
    T_CHECK(plat_win_protect(g0 + PG, PG, PLAT_WIN_R));
    T_CHECK(plat_win_decommit(g0 + PG, PG));

    T_CHECK(plat_win_commit(g0 + PG, PG, PLAT_WIN_RW, PLAT_WIN_EAGER));
    T_CHECK(!plat_win_import_hold(g0, 128 * KB, g0 + PG, 128 * KB - PG, 0));
    T_CHECK(!plat_win_import_hold(g0, page, g0 + PG, PG, 0));
    plat_win_import_release(g0, page, g0 + PG, PG);
    T_CHECK(!plat_win_release(g0 + PG, PG));
    plat_win_import_release(g0, 128 * KB, g0 + PG, 128 * KB - PG);
    T_CHECK(plat_win_decommit(g0 + PG, PG));
    T_EQ_U64(P.pinned, 0);

    // 9. kernel access before read(): a first-touch page is EFAULT to the kernel until it is backed
    uint64_t k0 = r + 28 * MB;
    T_CHECK(plat_win_commit(k0, 256 * KB, PLAT_WIN_RW, PLAT_WIN_ON_TOUCH));
    T_EQ_U64(plat_win_watch(k0, 256 * KB, PLAT_WIN_SRC_DEFAULT), PLAT_WIN_SRC_MARKS);
    int fds[2];
    T_CHECK(!pipe(fds));
    char msg[100];
    memset(msg, 'x', sizeof msg);
    T_CHECK(write(fds[1], msg, sizeof msg) == (ssize_t)sizeof msg);
    errno = 0;
    T_CHECK(read(fds[0], (void *)(uintptr_t)(k0 + 8 * KB), sizeof msg) < 0 && errno == EFAULT);
    T_CHECK(plat_win_kernel_access(k0 + 8 * KB, sizeof msg, 1));
    const ssize_t got = read(fds[0], (void *)(uintptr_t)(k0 + 8 * KB), sizeof msg);
    T_CHECK(got == (ssize_t)sizeof msg);
    if (got > 0) plat_win_mark_range(k0 + 8 * KB, (uint64_t)got);
    T_CHECK(!memcmp((void *)(uintptr_t)(k0 + 8 * KB), msg, sizeof msg));
    uint64_t pages[16];
    T_EQ_U64(plat_win_written(k0, 256 * KB, pages, 16, 0), 1);   // the kernel's write marked
    T_EQ_U64(pages[0], k0 + 8 * KB);
    void *source = (void *)(uintptr_t)(k0 + 128 * KB);
    T_CHECK(plat_win_kernel_access((uintptr_t)source, sizeof msg, 0));
    T_CHECK(write(fds[1], source, sizeof msg) == (ssize_t)sizeof msg);
    T_EQ_U64(plat_win_written(k0, 256 * KB, pages, 16, 0), 0);
    close(fds[0]), close(fds[1]);
    T_CHECK(!plat_win_kernel_access((uintptr_t)&msg, sizeof msg, 0));   // not the window's

    // 10. MARKS (the default): lifted code's stores into the table, which is backed by its first faults
    uint64_t m0 = B + 5 * GB;   // a GiB of its own: new parts of the tables
    uint64_t parts = P.parts;
    T_CHECK(plat_win_reserve(m0, MB) && plat_win_commit(m0, MB, PLAT_WIN_RW, PLAT_WIN_EAGER));
    T_CHECK(P.parts >= parts + 2);   // the page and dirty tables' parts of that GiB, backed by the core's own faults
    T_EQ_U64(plat_win_watch(m0, MB, PLAT_WIN_SRC_DEFAULT), PLAT_WIN_SRC_MARKS);
    T_EQ_U64(plat_win_watch(m0, MB, PLAT_WIN_SRC_OSWATCH), (uint64_t)-1);
    *(volatile uint8_t *)(uintptr_t)(m0 + 5 * PG) = 1;
    plat_win_mark(m0 + 5 * PG, 1);
    T_EQ_U64(plat_win_written(m0, MB, pages, 16, 0), 1);
    T_EQ_U64(pages[0], m0 + 5 * PG);
    T_EQ_U64(plat_win_written(m0, MB, pages, 16, 0), 0);
    uint64_t d0 = B + 9 * GB;   // a mark into a part of the dirty table nothing touched yet: backed by the fault
    parts = P.parts;
    f0 = faults_seen;
    plat_win_mark(d0, 1);
    T_CHECK(faults_seen > f0 && P.parts == parts + 1);
    T_EQ_U64(plat_win_dirty_table[(d0 >> 12) & plat_win_dirty_mask], 1);

    // 12. residency: the backed units of a range
    T_EQ_U64(plat_win_resident(g0, 128 * KB), 128 * KB);
    T_EQ_U64(plat_win_resident(B + 100 * GB, 4 * GB), 0);
    T_EQ_U64(plat_win_resident(B, plat_win_limit() - B), P.units * 64 * KB);

    // 13. a mark above the limit (lifted code does not check): its byte is in the table's last part, backed by the fault
    uint64_t above = plat_win_limit() + 8 * GB, parts2 = P.parts;
    uint8_t *mb = &plat_win_dirty_table[(above >> 12) & plat_win_dirty_mask];
    T_CHECK(try_write((uint64_t)(uintptr_t)mb, 1));
    T_EQ_U64(*mb, 1);
    T_EQ_U64(P.parts, parts2 + 1);
    *mb = 0;

    // 14. a fault outside the window and its tables: not the library's
    T_CHECK(!try_write(plat_win_limit() + 64 * KB, 1));
    // An actual protection fault in logically readable, backed memory cannot spin indefinitely.
    T_CHECK(!mprotect((void *)(uintptr_t)g0, page, PROT_NONE));
    f0 = faults_seen;
    T_CHECK(!try_read(g0 + 2 * PG, &v));
    T_EQ_U64(faults_seen - f0, PS5_FAULT_RETRY_LIMIT + 1);
    T_CHECK(!mprotect((void *)(uintptr_t)g0, page, PROT_READ | PROT_WRITE));

    const uint32_t tid = 991, other = tid + PS5_FAULT_RETRY_SLOTS;
    for (unsigned i = 0; i < PS5_FAULT_RETRY_LIMIT; ++i)
        T_CHECK(ps5_fault_retry(retries, tid, g0, 0));
    T_CHECK(!ps5_fault_retry(retries, tid, g0, 0));
    T_CHECK(ps5_fault_retry(retries, other, g0, 0));
    T_CHECK(ps5_fault_retry(retries, tid, g0 + PG, 0));
    T_CHECK(ps5_fault_retry(retries, tid, g0 + PG, 1));
    T_CHECK(ps5_fault_retry(retries, tid, g0 + PG, 0));

    // All claims hash to the same slot. Earlier short probe chains and CAS losers failed here.
    RetryContender contenders[24];
    pthread_t claimers[24];
    unsigned started = 0;
    for (unsigned i = 0; i < sizeof claimers / sizeof claimers[0]; ++i) {
        contenders[i] = (RetryContender){tid + (i + 2) * PS5_FAULT_RETRY_SLOTS, g0, 0};
        if (pthread_create(&claimers[i], NULL, claim_retry_slot, &contenders[i])) break;
        ++started;
    }
    T_EQ_U64(started, sizeof claimers / sizeof claimers[0]);
    __atomic_store_n(&retry_start, 1, __ATOMIC_RELEASE);
    for (unsigned i = 0; i < started; ++i) {
        T_CHECK(!pthread_join(claimers[i], NULL));
        T_CHECK(contenders[i].succeeded);
    }
    T_CHECK(ps5_fault_retry(retries, tid, g0, 1));   // a hole before the last claimant
    if (started) {
        const uint32_t tail = contenders[started - 1].tid;
        for (unsigned count = 1; count < PS5_FAULT_RETRY_LIMIT; ++count)
            T_CHECK(ps5_fault_retry(retries, tail, g0, 0));
        T_CHECK(!ps5_fault_retry(retries, tail, g0, 0));
    }

    const uint64_t stack_bytes = ps5_stack_backed_bytes();
    const uint64_t stack = (uintptr_t)ps5_stack_new(2 * MB);
    T_CHECK(stack);
    if (stack) {
        T_EQ_U64(ps5_stack_backed_bytes(), stack_bytes + BLK);
        T_CHECK(!try_read(stack, &v));
        T_CHECK(!ps5_stack_preback(stack, 1, tid));
        void *dest = (void *)(uintptr_t)(stack + 2 * BLK - PG);
        T_CHECK(ps5_stack_preback((uintptr_t)dest, 2 * PG, tid));
        T_EQ_U64(pread(dm_fd, dest, 2 * PG, 0), 2 * PG);
        pthread_t worker;
        void *status = dest;
        volatile uint8_t *remote = (volatile uint8_t *)(uintptr_t)(stack + 3 * BLK);
        const int started = !pthread_create(&worker, NULL, foreign_store, (void *)remote);
        T_CHECK(started);
        if (started) {
            T_CHECK(!pthread_join(worker, &status) && !status);
            T_EQ_U64(*remote, 0x37);
            T_EQ_U64(remote[BLK], 0x38);
            T_EQ_U64(ps5_stack_backed_bytes(), stack_bytes + 5 * BLK);
        }
        ps5_stack_free((void *)(uintptr_t)stack, 2 * MB);
        T_EQ_U64(ps5_stack_backed_bytes(), stack_bytes);
    }
    const uint64_t poisoned = (uintptr_t)ps5_stack_new(2 * BLK);
    T_CHECK(poisoned);
    if (poisoned) {
        NativeStack *entry = NULL;
        for (unsigned i = 0; i < stack_limit; ++i)
            if (stacks[i].base == poisoned && stacks[i].users == 0) entry = &stacks[i];
        T_CHECK(entry);
        if (entry) {
            fail_release_start = entry->direct[1];
            ps5_stack_free((void *)(uintptr_t)poisoned, 2 * BLK);
            T_CHECK(entry->users & STACK_CLOSED);
            T_EQ_U64(entry->direct[1], fail_release_start);
            T_EQ_U64(ps5_stack_backed_bytes(), stack_bytes + BLK);
            fail_release_start = -1;
        }
    }

    // Once reservation restoration fails, retain ownership and reject later commits and fixed maps.
    const uint64_t broken = r + 32 * MB;
    T_CHECK(plat_win_reserve(broken, BLK));
    T_CHECK(plat_win_commit(broken, BLK, PLAT_WIN_RW, PLAT_WIN_EAGER));
    const int64_t before_poison = blocks_live;
    fail_restore_at = broken;
    T_CHECK(!plat_win_release(broken, BLK));
    fail_restore_at = 0;
    T_CHECK(ps5_win_poisoned(broken, BLK));
    T_EQ_U64(blocks_live, before_poison);
    T_CHECK(!plat_win_reserve(broken, BLK));
    T_CHECK(!plat_win_commit(broken, BLK, PLAT_WIN_RW, PLAT_WIN_EAGER));
    const uint64_t unmap = broken + BLK;
    T_CHECK(plat_win_reserve(unmap, BLK));
    T_CHECK(plat_win_commit(unmap, BLK, PLAT_WIN_RW, PLAT_WIN_EAGER));
    fail_restore_at = fail_unmap_at = unmap;
    T_CHECK(!plat_win_release(unmap, BLK));
    fail_restore_at = fail_unmap_at = 0;
    T_CHECK(ps5_win_poisoned(unmap, BLK));
    T_CHECK(!plat_win_reserve(unmap, BLK));
    T_CHECK(!plat_win_commit(unmap, BLK, PLAT_WIN_RW, PLAT_WIN_EAGER));
    char line[300];
    ps5_win_report(line, sizeof line);
    printf("%s\n", line);
    T_EQ_U64(P.failures, 3);
    return T_DONE();
}

#else
int main(void) { return 0; }
#endif
