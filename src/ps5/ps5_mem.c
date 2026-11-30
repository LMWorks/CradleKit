// SPDX-License-Identifier: GPL-3.0-or-later
// Sources: Orbitals runtime/platform/ps5_mem.c @ c7036a4 + working tree of 2026-11-29 and DKB Recomp runtime/platform/ps5.c @ 465a0f1 (GPL-3.0-or-later); the guest window's method from PS5_Grapnel @ 1c1ef33 host/posix/ps5_window.c (GPL-3.0).
// PS5 implementation of platform.h, virtual memory and the fault handler (the parts: ps5_int.h). The guest window
// is DKB Recomp's PS5 port's, after Grapnel's host/posix/ps5_window.c (morpheus302/PS5_Grapnel 0.2.6, GPL-3.0), which
// proved the scheme on the console:
//
// A title has no anonymous mmap to speak of (PROT_NONE mappings are refused, every other one comes out of the 448 MiB
// to 1 GiB flexible pool), so the guest address space is one window reserved at load with sceKernelReserveVirtualRange
// and backed with direct memory in 64 KiB units: a unit gets memory of its own the first time a committed page of it
// is touched (the SIGSEGV handler) or when a small range is committed. One direct memory allocation per unit, mapped
// over the reservation; a spinlock per GiB held only across kernel calls, so the fault handler never waits for a thread
// that faulted; no allocation in the handler (a GiB's tables are made when a range of it is reserved); units the GPU
// imported are never given back and keep their GPU access through every later protection change (RADV grants the GPU a
// range by sceKernelMprotect with the GPU bits and keeps nothing else). Host pages are 16 KiB and guest pages 4 KiB: as
// in darwin_mem.c, a byte per guest page keeps the guest's state and a host page gets the strongest permission of its
// guest pages.
//
// The window's bounds, its 64 KiB units and the runtime's ranges at its top (stacks at 0x74_0000_0000, plat_mem_alloc
// at 0x7e_0000_0000) are the two runtimes' as they were merged here; a later step replaces the memory model of every
// backend.
//
// What the runtime sees differ from macOS and Linux:
// - Write watch (Orbitals; OFF unless <env_prefix>PS5_WRITE_WATCH is set and not 0: Orbitals' own build had it on
//   unless ORBITALS_PS5_WRITE_WATCH=0, DKB's port had none and plat_mem_written answered "untracked" for every range,
//   which is what an unset switch gives here. On 29/11/2026 the console powered off right after a title with the watch
//   armed on GPU-pinned units was killed; the build below no longer arms those, but the cause of the power-off is not
//   established, so a title turns the watch on itself.) By write protection, as darwin_mem.c (ww_fault): a watched host
//   page is armed read-only for the CPU,
//   its first write faults and marks the guest pages of that host page written, and plat_mem_written reports and
//   re-arms them. A unit given to the GPU (imported) is never armed: its pages are compared with their hash instead
//   (W_REHASH, ph), so no protection of an imported unit changes for the watch after the import. The GPU's own writes
//   are not seen (as on the other hosts). Why: without it plat_mem_written said "untracked" and textures the GPU wrote and the CPU then rewrote in
//   part (streamed mips) kept stale or unfilled blocks, the colored noise on the first 3D area's signs, floor and stall
//   (29/11/2026; the Mac showed the same until c7036a4). Nothing writes through a page's protection (plat_mem_poke: 0),
//   so memory.c keeps its read traps off; the Vulkan back end runs in import mode (unified memory), as on macOS.
// - plat_mem_kernel_write and ps5_back_for_syscall back the units of a buffer a system call is about to use (the kernel
//   answers EFAULT for a committed page that has no memory yet) and disarm its watched pages (a kernel write into an
//   armed page would fail instead of faulting), marking them written.
// - The runtime's own big sparse tables (plat_mem_alloc: the dispatch table, memory.c's and the write-back's per-page
//   maps, up to 1 GiB each and mostly never touched) are committed ranges of the window too, backed as touched: direct
//   memory backed at once would take them whole out of the console's budget. (DKB's port gave them direct memory
//   backed at once; outside the window, refused or full, they still are.)
#define _BSD_SOURCE
#include <errno.h>
#include <sched.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>
#include <sys/ucontext.h>
#include <unistd.h>

#include <ps5platform/kernel.h>
#include <ps5platform/shm.h>

#include "platform.h"
#include "ps5_int.h"

#define UNIT PS5_UNIT
#define PG 0x1000ull
#define HPG 0x4000ull
#define GIB_SHIFT 30
#define GIB (1ull << GIB_SHIFT)
// [WIN_LO, WIN_HI) holds every guest address the runtime hands out: the stack and heap block and the alias region from
// memory.c's LOW_SEARCH_FROM, the modules at 0x70_0000_0000 (recomp/layout.py), the kernel and host-function regions
// above them. Below WIN_LO are the platform's own heap (ps5platform/heap.h, 0x20_0000_0000, 16 GiB) and RADV's 32-bit
// window (0x2_0000_0000); RADV's device-memory region, which PS5_Mesa puts at 0x40_0000_0000, is moved above the window
// when the title is linked (the runtimes' link scripts: patch_radv_region.py, patch-radv-region.py). A reservation
// inside the window is bookkeeping only: the pages' state goes from free to reserved.
#define WIN_LO PS5_OLD_WIN_LO   // 0x24_0000_0000
#define WIN_HI PS5_OLD_WIN_HI   // 0x80_0000_0000
#define NGIB ((WIN_HI - WIN_LO) >> GIB_SHIFT)
#define GIB_PAGES (GIB / PG)
#define GIB_UNITS (GIB / UNIT)
#define PIECE (16ull << 30)
// The runtime's own ranges at the top of the window, above everything memory.c gives the guest (its alias region
// falls back to the space between the host-function window and these only when 16 GiB or more fit there, and a
// reservation never lands on a range already taken): thread and fiber stacks, then plat_mem_alloc.
#define STACK_LO 0x7400000000ull
#define ALLOC_LO 0x7e00000000ull
enum { PS_FREE, PS_RESERVED, PS_NONE, PS_READ, PS_RW };   // PS_NONE.. are committed: PLAT_PROT_* + PS_NONE

struct gmeta {
    uint8_t ps[GIB_PAGES];          // the guest state of each 4 KiB page
    int64_t start[GIB_UNITS];       // each unit's direct memory + 1 (0: none)
    uint8_t backed[GIB_UNITS / 8];  // a unit mapped with memory of its own
    uint8_t pinned[GIB_UNITS / 8];  // a unit the GPU was given: never given back, its GPU access kept
    uint8_t ws[GIB_PAGES];          // the write watch: W_* per guest page
    uint32_t *ph;                   // the write watch on pinned units: each page's hash when it was last reported
                                    // (GIB_PAGES entries, made at the GiB's first pin: 1 MiB a GiB, most have none)
    uint16_t *pe;                   // with ph: the frame (ww_frame) each page was last hashed in
};

// The frame a pinned page was last hashed in (plat_mem_watch_frame, at each present): a page hashed already in this
// frame counts unwritten until the next, so a texture's storage is hashed once a frame, not at each of the frame's
// checks. The texture checks ran once per submission, about ten a frame, and hashed the same pages each time: 16 ms
// of the replay thread's 44 a frame in the first 3D area (42,000 pages a frame, 29/11/2026). A write the CPU makes
// after a page's first check of the frame reaches the GPU at the next frame's first check.
static volatile uint32_t ww_frame = 1;

// Write watch, one byte per guest page: W_WATCH in a reservation made with watch, W_DIRTY written since it was last
// reported with reset; W_ARMED on the first guest page of a host page: that host page is write-protected for the
// watch, so its next CPU write faults (ww_fault). A unit the GPU was given (pinned) is never armed: its pages are
// compared with their hash instead (ph; W_REHASH: no hash yet, the page counts unwritten until it has one). Why: the
// console powered off right after a clean kill of the first build that armed imported units (29/11/2026), and DKB's
// PS5 port, whose kills were always clean, never changes an imported unit's protection after the import.
// W_NOCPU: storage of a pool the CPU has no access to (NVN's CPU_NO_ACCESS, plat_mem_watch_cpu_none): the game never
// writes it after the pool is made, so the watch reports none of its pages and hashes none (nxnative keeps such
// textures out of guest memory altogether, DKB gives such pools GPU addresses of their own). The runtime's write-backs
// of GPU results into it are the GPU's, stamped at their fence apart from this.
enum { W_WATCH = 1, W_DIRTY = 2, W_ARMED = 4, W_REHASH = 8, W_NOCPU = 16 };

// A guest page's content hash folded to 32 bits: what plat_mem_written compares on a pinned unit. A miss costs one
// upload too few, so 32 bits are plenty for one page against its own past. Eight independent multiply chains, each
// over every eighth word, so the core keeps eight multiplies in flight: one chain over the page was latency-bound and
// the hashing took 13 ms of every frame in the first 3D area (7.9 s per 600 frames, 29/11/2026).
static uint32_t page_hash(uint64_t a) {
    const uint64_t *w = (const uint64_t *)(uintptr_t)a;
    uint64_t h[8];
    for (int k = 0; k < 8; k++) h[k] = 0x9e3779b97f4a7c15ull * (uint64_t)(k + 1);
    for (int i = 0; i < (int)(PG / 8); i += 8)
        for (int k = 0; k < 8; k++) h[k] = (h[k] ^ w[i + k]) * 0xff51afd7ed558ccdull;
    uint64_t r = 0;
    for (int k = 0; k < 8; k++) r = (r ^ (h[k] ^ h[k] >> 29)) * 0xc4ceb9fe1a85ec53ull;
    return (uint32_t)(r ^ r >> 32);
}

static struct gmeta *gm[NGIB];
static volatile int glock[NGIB];
static int win_state;   // 0 not tried, 1 reserved, -1 refused, -2 not wanted (PLAT_WIN_CFG_PS5_NO_OLD_WINDOW)
static int32_t win_error;
static int64_t dm_total;
static PlatMutex vm_lock = PLAT_MUTEX_INIT;
static uint64_t fault_bytes = 1ull << 20;   // what a fault backs around its address (<env_prefix>PS5_FAULT_KB)
static uint64_t eager_bytes = 1ull << 20;   // commits up to this size are backed at once (<env_prefix>PS5_EAGER_KB)
static int ww_on;                            // <env_prefix>PS5_WRITE_WATCH=1: watched reservations tracked (see the top)
static volatile uint64_t st_backed, st_peak, st_faults, st_fault_fail, st_pinned;
// The write watch's costs (plat_ps5_watch_stats): its faults, the protection calls of every kind and their time, and
// plat_mem_written's calls and time
static volatile uint64_t st_ww_faults, st_ww_ns, st_prot_calls, st_prot_pages, st_prot_ns, st_wr_calls, st_wr_ns,
    st_hash_pages;
static volatile int32_t last_error;
static volatile uint64_t last_error_addr;

int ps5_window_reserved(void) { return win_state > 0; }
int32_t ps5_window_error(void) { return win_error; }

static int in_win(uint64_t a) { return a >= WIN_LO && a < WIN_HI; }
static uint64_t gib_of(uint64_t a) { return (a - WIN_LO) >> GIB_SHIFT; }
static uint64_t unit_in(uint64_t a) { return ((a - WIN_LO) & (GIB - 1)) / UNIT; }
static uint64_t page_in(uint64_t a) { return ((a - WIN_LO) & (GIB - 1)) / PG; }

static void lock_gib(uint64_t g) {
    unsigned spins = 0;
    while (__atomic_exchange_n(&glock[g], 1, __ATOMIC_ACQUIRE))
        while (__atomic_load_n(&glock[g], __ATOMIC_RELAXED)) {
            if (++spins < 128) __builtin_ia32_pause();
            else sched_yield();
        }
}
static void unlock_gib(uint64_t g) { __atomic_store_n(&glock[g], 0, __ATOMIC_RELEASE); }

static int bit_of(const uint8_t *b, uint64_t u) { return __atomic_load_n(&b[u >> 3], __ATOMIC_ACQUIRE) >> (u & 7) & 1; }
static void bit_set(uint8_t *b, uint64_t u, int on) {
    if (on) __atomic_fetch_or(&b[u >> 3], (uint8_t)(1u << (u & 7)), __ATOMIC_RELEASE);
    else __atomic_fetch_and(&b[u >> 3], (uint8_t)~(1u << (u & 7)), __ATOMIC_RELEASE);
}

static uint64_t env_kb(const char *suffix, uint64_t otherwise) {
    const char *e = ps5_getenv(suffix);
    uint64_t kb = e && *e ? strtoull(e, NULL, 0) : 0;
    return kb >= 64 && kb <= 65536 && !(kb & (kb - 1)) ? kb << 10 : otherwise;
}

// ---- direct memory outside the window: blocks mapped anywhere, backed at once (the window's tables; stacks when the
// window has no room). Never from the fault handler.
static void *dm_block(size_t size) {
    size = (size + UNIT - 1) & ~(size_t)(UNIT - 1);
    void *base = NULL;
    if (ps5_vrange_reserve(size, NULL, UNIT, &base)) return NULL;
    if (ps5_vrange_commit(base, size, PS5_SHM_READ | PS5_SHM_WRITE)) {
        ps5_vrange_release(base, size);
        return NULL;
    }
    return base;
}

// The window, reserved before anything else can take part of it: at load, ahead of every other constructor. In pieces
// of 16 GiB, the size the console was measured to grant at a fixed address (PS5_PayloadSDK platform/docs/PROBE.md).
// The settings are read once env.txt is (ps5_sys.c's start calls ps5_mem_settings): DKB's port read them here, before
// env.txt, where a title's environment is still empty.
// A title of the new interface (plat_win_*, PLAT_WIN_CFG_PS5_NO_OLD_WINDOW) gets no old window: it would overlap RADV's
// stock region and the new dirty table's fixed address (platform.h); plat_config is a const object, readable here.
__attribute__((constructor(101))) static void window_reserve(void) {
    if (win_state) return;
    if (plat_config.win_flags & PLAT_WIN_CFG_PS5_NO_OLD_WINDOW) {
        win_state = -2;
        return;
    }
    dm_total = sceKernelGetDirectMemorySize();
    for (uint64_t a = WIN_LO; a < WIN_HI; a += PIECE) {
        int32_t r = ps5_vrange_reserve_at((void *)(uintptr_t)a, (size_t)PIECE);
        if (r) {
            for (uint64_t b = WIN_LO; b < a; b += PIECE) ps5_vrange_release((void *)(uintptr_t)b, (size_t)PIECE);
            win_error = r;
            win_state = -1;
            fprintf(stderr, "platform: the guest window %#llx..%#llx was refused at %#llx (%#x)\n",
                    (unsigned long long)WIN_LO, (unsigned long long)WIN_HI, (unsigned long long)a, (unsigned)r);
            return;
        }
    }
    win_state = 1;
}

void ps5_mem_settings(void) {
    fault_bytes = env_kb("PS5_FAULT_KB", fault_bytes);
    eager_bytes = env_kb("PS5_EAGER_KB", eager_bytes);
    const char *w = ps5_getenv("PS5_WRITE_WATCH");
    ww_on = w && *w && strcmp(w, "0");
}

// The GiB's tables, made when a range of it is first reserved (vm_lock held; never in the fault handler).
static struct gmeta *meta_make(uint64_t g) {
    if (gm[g]) return gm[g];
    struct gmeta *m = dm_block(sizeof(struct gmeta));
    if (!m) return NULL;
    memset(m, 0, sizeof *m);
    __atomic_store_n(&gm[g], m, __ATOMIC_RELEASE);
    return m;
}

// The host protection of host page h (inside the window, its GiB's tables made): the strongest of its guest pages,
// with the GPU's access kept on a unit the GPU was given.
static int host_prot(const struct gmeta *m, uint64_t h) {
    uint64_t i = page_in(h);
    int best = PS_RESERVED;
    for (int k = 0; k < (int)(HPG / PG); k++)
        if (m->ps[i + k] > best) best = m->ps[i + k];
    if (best == PS_RW && (m->ws[i] & W_ARMED)) best = PS_READ;   // armed for the write watch
    int p = best == PS_RW ? PS5_KERNEL_PROT_CPU_READ | PS5_KERNEL_PROT_CPU_WRITE
          : best == PS_READ ? PS5_KERNEL_PROT_CPU_READ : 0;
    if (bit_of(m->pinned, unit_in(h))) p |= PS5_KERNEL_PROT_GPU_READ | PS5_KERNEL_PROT_GPU_WRITE;
    return p;
}

// Applies the guest state to the host pages of [a, e) that lie in backed units, one call per run of host pages with the
// same protection (GiB lock held). One call per host page made a re-arm of a texture's pages or a load's commits
// thousands of system calls.
static int32_t apply_prot(struct gmeta *m, uint64_t a, uint64_t e) {
    int32_t err = 0;
    uint64_t t0 = plat_now_ns(), calls = 0, pages = 0;
    for (uint64_t h = a & ~(HPG - 1); h < e;) {
        if (!bit_of(m->backed, unit_in(h))) {
            h += HPG;
            continue;
        }
        int p = host_prot(m, h);
        uint64_t r_end = h + HPG;
        while (r_end < e && bit_of(m->backed, unit_in(r_end)) && host_prot(m, r_end) == p) r_end += HPG;
        int32_t r = sceKernelMprotect((void *)(uintptr_t)h, (size_t)(r_end - h), p);
        if (r && !err) err = r;
        calls++, pages += (r_end - h) / HPG;
        h = r_end;
    }
    if (calls) {
        __atomic_add_fetch(&st_prot_calls, calls, __ATOMIC_RELAXED);
        __atomic_add_fetch(&st_prot_pages, pages, __ATOMIC_RELAXED);
        __atomic_add_fetch(&st_prot_ns, plat_now_ns() - t0, __ATOMIC_RELAXED);
    }
    return err;
}

// Backs unit ua with memory of its own, zeroed, and gives its host pages their guest protection. GiB lock held. Safe in
// the fault handler: kernel calls and the GiB's own tables only.
static int32_t back_unit(struct gmeta *m, uint64_t ua) {
    uint64_t u = unit_in(ua);
    if (bit_of(m->backed, u)) return 0;
    int64_t start = -1;
    int32_t r = sceKernelAllocateDirectMemory(0, dm_total, UNIT, UNIT, PS5_KERNEL_DIRECT_TYPE_CPU, &start);
    if (r) return r;
    // Direct memory comes back with what it last held, so it is zeroed, and at an address of its own before it is
    // mapped at the unit's place: once it is there, other threads write the unit without faulting (a fault block backs
    // its units one after the other), and zeroing it in place wiped what they wrote meanwhile. On the console that
    // zeroed the start of live game objects: a vtable read as 0 and DKB's game crashed calling through it (+0x10,
    // +0x262, +0x288) a minute or two into play. Grapnel's ps5_window.c back_unit zeroes the same way, for the same
    // reason.
    void *scratch = NULL;
    r = sceKernelMapDirectMemory(&scratch, UNIT, PS5_KERNEL_PROT_CPU_READ | PS5_KERNEL_PROT_CPU_WRITE, 0, start,
                                 PS5_KERNEL_PAGE_SIZE);
    if (r || !scratch) {
        sceKernelReleaseDirectMemory(start, UNIT);
        return r ? r : PS5_SHM_NO_PLACE;
    }
    memset(scratch, 0, UNIT);
    sceKernelMunmap(scratch, UNIT);
    void *placed = (void *)(uintptr_t)ua;
    r = sceKernelMapDirectMemory(&placed, UNIT, PS5_KERNEL_PROT_CPU_READ | PS5_KERNEL_PROT_CPU_WRITE,
                                 PS5_KERNEL_MAP_FIXED, start, PS5_KERNEL_PAGE_SIZE);
    if (r == 0 && placed != (void *)(uintptr_t)ua) sceKernelMunmap(placed, UNIT), r = PS5_SHM_NO_PLACE;
    if (r) {
        sceKernelReleaseDirectMemory(start, UNIT);
        return r;
    }
    m->start[u] = start + 1;
    bit_set(m->backed, u, 1);
    uint64_t now = __atomic_add_fetch(&st_backed, 1, __ATOMIC_RELAXED), peak = __atomic_load_n(&st_peak, __ATOMIC_RELAXED);
    while (now > peak && !__atomic_compare_exchange_n(&st_peak, &peak, now, 1, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {}
    for (uint64_t h = ua; h < ua + UNIT; h += HPG)   // mapped read-write: only a unit with other pages needs a call
        if (host_prot(m, h) != (PS5_KERNEL_PROT_CPU_READ | PS5_KERNEL_PROT_CPU_WRITE)) {
            apply_prot(m, ua, ua + UNIT);
            break;
        }
    return 0;
}

// Gives unit ua's memory back, its place a reservation again with no moment where the range is free. GiB lock held.
static int32_t unback_unit(struct gmeta *m, uint64_t ua) {
    uint64_t u = unit_in(ua);
    if (!bit_of(m->backed, u)) return 0;
    void *placed = (void *)(uintptr_t)ua;
    int32_t r = sceKernelReserveVirtualRange(&placed, UNIT, PS5_KERNEL_MAP_FIXED, UNIT);
    if (r == 0 && placed != (void *)(uintptr_t)ua) sceKernelMunmap(placed, UNIT), r = PS5_SHM_NO_PLACE;
    if (r) {
        r = sceKernelMunmap((void *)(uintptr_t)ua, UNIT);
        if (r) return r;
        placed = (void *)(uintptr_t)ua;
        r = sceKernelReserveVirtualRange(&placed, UNIT, PS5_KERNEL_MAP_FIXED, UNIT);
        if (r == 0 && placed != (void *)(uintptr_t)ua) sceKernelMunmap(placed, UNIT);
    }
    sceKernelReleaseDirectMemory(m->start[u] - 1, UNIT);
    m->start[u] = 0;
    bit_set(m->backed, u, 0);
    __atomic_sub_fetch(&st_backed, 1, __ATOMIC_RELAXED);
    return 0;
}

static int unit_committed(const struct gmeta *m, uint64_t ua) {
    uint64_t i = page_in(ua);
    for (uint64_t k = 0; k < UNIT / PG; k++)
        if (m->ps[i + k] >= PS_NONE) return 1;
    return 0;
}

// Backs every unit of [a, e) that holds a committed page (every unit when all is set). Not in the handler.
static int32_t back_range(uint64_t a, uint64_t e, int all) {
    int32_t err = 0;
    for (uint64_t u = a & ~(UNIT - 1); u < e && !err;) {
        uint64_t g = gib_of(u), ge = WIN_LO + ((g + 1) << GIB_SHIFT), stop = e < ge ? e : ge;
        struct gmeta *m = __atomic_load_n(&gm[g], __ATOMIC_ACQUIRE);
        if (!m) {
            u = ge;
            continue;
        }
        lock_gib(g);
        for (; u < stop && !err; u += UNIT)
            if (!bit_of(m->backed, unit_in(u)) && (all || unit_committed(m, u))) err = back_unit(m, u);
        unlock_gib(g);
    }
    return err;
}

// Clips [addr, addr + n) to the window and walks it GiB by GiB: fn(m, lo, hi) with the GiB's lock held. 0 when part of
// it lies outside the window or in a GiB without tables.
static int each_gib(uint64_t addr, uint64_t n, int (*fn)(struct gmeta *, uint64_t, uint64_t, void *), void *ctx) {
    if (!n || !in_win(addr) || n > WIN_HI - addr) return 0;
    int ok = 1;
    for (uint64_t a = addr, e = addr + n; a < e && ok;) {
        uint64_t g = gib_of(a), ge = WIN_LO + ((g + 1) << GIB_SHIFT), stop = e < ge ? e : ge;
        struct gmeta *m = __atomic_load_n(&gm[g], __ATOMIC_ACQUIRE);
        if (!m) return 0;
        lock_gib(g);
        ok = fn(m, a, stop, ctx);
        unlock_gib(g);
        a = stop;
    }
    return ok;
}

static void ps_fill(struct gmeta *m, uint64_t a, uint64_t e, uint8_t v) {
    uint64_t i = page_in(a), j = page_in(e - 1);
    memset(m->ps + i, v, (size_t)(j - i + 1));
}

// Watched pages: newly committed ones start unwritten and armed (as Linux's write-protected unpopulated pages), pages
// that stop being committed are no longer written. Before ps_fill, which it compares against. GiB lock held.
static void ws_commit(struct gmeta *m, uint64_t a, uint64_t e, uint8_t v) {
    uint64_t i = page_in(a), j = page_in(e - 1);
    if (!(m->ws[i] & W_WATCH) && !(m->ws[j] & W_WATCH)) return;
    for (uint64_t k = i; k <= j; k++)
        if (m->ws[k] & W_WATCH && (m->ps[k] < PS_NONE || v < PS_NONE)) m->ws[k] = (uint8_t)((m->ws[k] & ~W_DIRTY) | W_REHASH);
    if (v >= PS_NONE)
        for (uint64_t h = a & ~(HPG - 1); h < e; h += HPG)
            if (m->ws[page_in(h)] & W_WATCH && !bit_of(m->pinned, unit_in(h))) m->ws[page_in(h)] |= W_ARMED;
}

static int set_state(struct gmeta *m, uint64_t a, uint64_t e, void *ctx) {
    uint8_t v = (uint8_t)(uintptr_t)ctx;
    ws_commit(m, a, e, v);
    ps_fill(m, a, e, v);
    int32_t r = apply_prot(m, a, e);
    if (r) __atomic_store_n(&last_error, r, __ATOMIC_RELAXED), __atomic_store_n(&last_error_addr, a, __ATOMIC_RELAXED);
    return r == 0;
}

static int all_free(struct gmeta *m, uint64_t a, uint64_t e, void *ctx) {
    (void)ctx;
    for (uint64_t i = page_in(a), j = page_in(e - 1); i <= j; i++)
        if (m->ps[i] != PS_FREE) return 0;
    return 1;
}

static int none_free(struct gmeta *m, uint64_t a, uint64_t e, void *ctx) {
    (void)ctx;
    for (uint64_t i = page_in(a), j = page_in(e - 1); i <= j; i++)
        if (m->ps[i] == PS_FREE) return 0;
    return 1;
}

static int ws_mark(struct gmeta *m, uint64_t a, uint64_t e, void *ctx) {
    uint64_t i = page_in(a), j = page_in(e - 1);
    memset(m->ws + i, ctx ? W_WATCH : 0, (size_t)(j - i + 1));
    return 1;
}

// watch: writes into the reservation are tracked (plat_mem_written).
int plat_mem_reserve(uint64_t addr, uint64_t n, int watch) {
    if (win_state <= 0 || !n || (addr | n) & (PG - 1) || !in_win(addr) || n > WIN_HI - addr) return 0;
    plat_mutex_lock(&vm_lock);
    int ok = 1;
    for (uint64_t g = gib_of(addr); g <= gib_of(addr + n - 1) && ok; g++) ok = meta_make(g) != NULL;
    ok = ok && each_gib(addr, n, all_free, NULL) && each_gib(addr, n, ws_mark, (void *)(uintptr_t)(watch && ww_on)) &&
         each_gib(addr, n, set_state, (void *)(uintptr_t)PS_RESERVED);
    plat_mutex_unlock(&vm_lock);
    return ok;
}

// The lowest free range of n bytes at an align boundary in [lo, hi), clipped to the window (DKB).
int plat_mem_reserve_in(uint64_t lo, uint64_t hi, uint64_t n, uint64_t align, int watch, uint64_t *at) {
    if (!n || hi <= lo || n > hi - lo) return 0;
    if (!align) align = PG;
    if (align & (align - 1)) return 0;
    if (lo < WIN_LO) lo = WIN_LO;
    if (hi > WIN_HI) hi = WIN_HI;
    for (uint64_t a = (lo + align - 1) & ~(align - 1); a + n <= hi; a += align)
        if (plat_mem_reserve(a, n, watch)) {
            *at = a;
            return 1;
        }
    return 0;
}

// Committed pages read zero until written: a unit gets memory at its first touch (the fault handler), or here for a
// small range, so the many small commits of the runtime (thread-local regions, stacks' tops) take no fault each.
int plat_mem_commit(uint64_t addr, size_t n) {
    if (!n) return 1;
    uint64_t e = (addr + n + PG - 1) & ~(PG - 1);
    addr &= ~(PG - 1);
    if (!each_gib(addr, e - addr, none_free, NULL)) return 0;
    if (!each_gib(addr, e - addr, set_state, (void *)(uintptr_t)PS_RW)) return 0;
    if (e - addr <= eager_bytes) back_range(addr, e, 0);   // a failure leaves it to the fault handler
    return 1;
}

static int decommit_gib(struct gmeta *m, uint64_t a, uint64_t e, void *ctx) {
    (void)ctx;
    int ok = 1;
    ws_commit(m, a, e, PS_RESERVED);   // no longer written
    for (uint64_t u = a & ~(UNIT - 1); u < e; u += UNIT) {
        uint64_t lo = u > a ? u : a, hi = u + UNIT < e ? u + UNIT : e;
        int whole = lo == u && hi == u + UNIT;
        if (!bit_of(m->backed, unit_in(u))) {
            ps_fill(m, lo, hi, PS_RESERVED);
            continue;
        }
        if (whole && !bit_of(m->pinned, unit_in(u))) {
            ps_fill(m, lo, hi, PS_RESERVED);
            if (unback_unit(m, u)) ok = 0;
            continue;
        }
        // The part of a unit only partly inside, and a unit the GPU was given (the GPU reaches it at this address for as
        // long as any command names it): zeroed and kept. Made writable for the zeroing first.
        for (uint64_t h = lo & ~(HPG - 1); h < hi; h += HPG)
            sceKernelMprotect((void *)(uintptr_t)h, HPG, host_prot(m, h) | PS5_KERNEL_PROT_CPU_READ | PS5_KERNEL_PROT_CPU_WRITE);
        memset((void *)(uintptr_t)lo, 0, (size_t)(hi - lo));
        ps_fill(m, lo, hi, PS_RESERVED);
        if (apply_prot(m, lo, hi)) ok = 0;
    }
    return ok;
}

int plat_mem_decommit(uint64_t addr, uint64_t n) {
    if (!n) return 1;
    uint64_t e = (addr + n + PG - 1) & ~(PG - 1);
    addr &= ~(PG - 1);
    return each_gib(addr, e - addr, decommit_gib, NULL);
}

int plat_mem_protect(uint64_t addr, uint64_t n, int prot) {
    if (!n) return 1;
    if (!in_win(addr)) {   // memory of the runtime's own outside the window (plat_mem_alloc's): whole host pages
        uint64_t lo = addr & ~(HPG - 1), hi = (addr + n + HPG - 1) & ~(HPG - 1);
        int p = prot == PLAT_PROT_RW ? PS5_KERNEL_PROT_CPU_READ | PS5_KERNEL_PROT_CPU_WRITE
              : prot == PLAT_PROT_READ ? PS5_KERNEL_PROT_CPU_READ : 0;
        return sceKernelMprotect((void *)(uintptr_t)lo, (size_t)(hi - lo), p) == 0;
    }
    uint64_t e = (addr + n + PG - 1) & ~(PG - 1);
    addr &= ~(PG - 1);
    return each_gib(addr, e - addr, set_state, (void *)(uintptr_t)(PS_NONE + prot));
}

// Fresh read-write zero pages over a range of a reservation (a placed map undone, vk_memory.c): given back, then
// committed again.
int plat_mem_replace_anon(uint64_t addr, uint64_t n) {
    if (!n) return 1;
    return plat_mem_decommit(addr, n) && plat_mem_commit(addr, (size_t)n);
}

// Nothing writes through a page's protection here (no /proc/self/mem): memory.c then leaves its read traps off.
int plat_mem_poke(uint64_t addr, const void *src, size_t n) {
    (void)addr, (void)src, (void)n;
    return 0;
}

int plat_mem_peek(void *dst, uint64_t addr, size_t n) { return plat_mem_read(addr, dst, n); }

int plat_mem_state(uint64_t addr, uint64_t limit, uint64_t *end) {
    if (!in_win(addr)) {
        *end = addr < WIN_LO && limit > WIN_LO ? WIN_LO : limit;
        return PLAT_MEM_FREE;
    }
    uint64_t g = gib_of(addr), ge = WIN_LO + ((g + 1) << GIB_SHIFT), lim = limit < ge ? limit : ge;
    struct gmeta *m = __atomic_load_n(&gm[g], __ATOMIC_ACQUIRE);
    if (!m) {
        *end = lim;
        return PLAT_MEM_FREE;
    }
    uint8_t v = m->ps[page_in(addr)];
    uint64_t a = (addr & ~(PG - 1)) + PG;
    while (a < lim && m->ps[page_in(a)] == v) a += PG;
    *end = a < lim ? a : lim;
    return v == PS_FREE ? PLAT_MEM_FREE : v == PS_RESERVED ? PLAT_MEM_RESERVED : v - PS_NONE;
}

// The guest pages written since their last reset (ww_fault), in address order; reset clears them and arms their host
// pages again. UINT64_MAX when the range holds a committed page outside a watched reservation, or lies outside the
// window.
static uint64_t written(uint64_t addr, uint64_t n, uint64_t *pages, uint64_t max, int reset);
uint64_t plat_mem_written(uint64_t addr, uint64_t n, uint64_t *pages, uint64_t max, int reset) {
    uint64_t t0 = plat_now_ns(), got = written(addr, n, pages, max, reset);
    __atomic_add_fetch(&st_wr_calls, 1, __ATOMIC_RELAXED);
    __atomic_add_fetch(&st_wr_ns, plat_now_ns() - t0, __ATOMIC_RELAXED);
    return got;
}

static uint64_t written(uint64_t addr, uint64_t n, uint64_t *pages, uint64_t max, int reset) {
    if (!max || !n) return 0;
    if (!in_win(addr) || n > WIN_HI - addr) return UINT64_MAX;
    uint64_t g0 = addr & ~(PG - 1), g1 = (addr + n + PG - 1) & ~(PG - 1), got = 0;
    for (uint64_t a = g0; a < g1 && got < max;) {
        uint64_t g = gib_of(a), ge = WIN_LO + ((g + 1) << GIB_SHIFT), stop = g1 < ge ? g1 : ge;
        struct gmeta *m = __atomic_load_n(&gm[g], __ATOMIC_ACQUIRE);
        if (!m) {
            a = stop;
            continue;
        }
        // Pinned pages are hashed before the GiB's lock is taken (a fault elsewhere in the GiB waits on it), in chunks;
        // under the lock a page whose state changed meanwhile is hashed again there
        enum { CHUNK = 512 };
        uint32_t hb[CHUNK];
        uint8_t hv[CHUNK];
        uint16_t fr = (uint16_t)__atomic_load_n(&ww_frame, __ATOMIC_RELAXED);
        uint64_t cend = a + CHUNK * PG < stop ? a + CHUNK * PG : stop, pre = 0;
        for (uint64_t b = a; b < cend; b += PG) {
            uint64_t i = page_in(b), k = (b - a) / PG;
            hv[k] = m->ph && (m->ws[i] & (W_WATCH | W_NOCPU)) == W_WATCH && m->ps[i] >= PS_READ && bit_of(m->pinned, unit_in(b)) &&
                    (m->pe[i] != fr || (m->ws[i] & (W_DIRTY | W_REHASH)));
            if (hv[k]) hb[k] = page_hash(b), pre++;
        }
        __atomic_add_fetch(&st_hash_pages, pre, __ATOMIC_RELAXED);
        uint64_t a0 = a, lo = UINT64_MAX, hi = 0;
        stop = cend;
        lock_gib(g);
        for (; a < stop && got < max; a += PG) {
            uint64_t i = page_in(a);
            uint8_t w = m->ws[i];
            if (!(w & W_WATCH)) {
                if (m->ps[i] >= PS_NONE) {
                    got = UINT64_MAX;
                    break;
                }
                continue;
            }
            if (w & W_NOCPU) continue;   // a pool the CPU cannot access: never written by it
            if (bit_of(m->pinned, unit_in(a))) {   // compared with its hash, never armed
                if (m->ps[i] < PS_READ || !m->ph) continue;
                if (!hv[(a - a0) / PG] && m->pe[i] == fr && !(w & (W_DIRTY | W_REHASH))) continue;   // hashed this frame
                uint32_t hh = hv[(a - a0) / PG] ? hb[(a - a0) / PG] : page_hash(a);
                m->pe[i] = fr;
                if (w & W_DIRTY) {   // written while it was still armed, before the pin
                    pages[got++] = a;
                    if (reset) m->ph[i] = hh, m->ws[i] = (uint8_t)(w & ~(W_DIRTY | W_REHASH));
                    continue;
                }
                if (w & W_REHASH) {
                    m->ph[i] = hh, m->ws[i] = (uint8_t)(w & ~W_REHASH);
                    continue;
                }
                if (hh == m->ph[i]) continue;
                pages[got++] = a;
                if (reset) m->ph[i] = hh;
                continue;
            }
            if (!(w & W_DIRTY)) continue;
            pages[got++] = a;
            if (reset) {
                uint64_t h = a & ~(HPG - 1);
                m->ws[i] = (uint8_t)(w & ~W_DIRTY);
                m->ws[page_in(h)] |= W_ARMED;
                if (h < lo) lo = h;
                if (h + HPG > hi) hi = h + HPG;
            }
        }
        if (lo < hi && apply_prot(m, lo, hi)) got = UINT64_MAX;
        unlock_gib(g);
        if (got == UINT64_MAX) return got;
        a = stop > a ? a : stop;
    }
    return got;
}

// Disarms the watched host pages of [a, e) and marks their writable guest pages written. GiB lock held.
static int ws_disarm(struct gmeta *m, uint64_t a, uint64_t e, void *ctx) {
    (void)ctx;
    uint64_t lo = UINT64_MAX, hi = 0;
    for (uint64_t h = a & ~(HPG - 1); h < e; h += HPG) {
        uint64_t i = page_in(h);
        if ((m->ws[i] & (W_WATCH | W_ARMED)) != (W_WATCH | W_ARMED)) continue;
        m->ws[i] &= (uint8_t)~W_ARMED;
        for (uint64_t k = i; k < i + HPG / PG; k++)
            if (m->ps[k] == PS_RW && m->ws[k] & W_WATCH) m->ws[k] |= W_DIRTY;
        if (h < lo) lo = h;
        hi = h + HPG;
    }
    if (lo < hi) apply_prot(m, lo, hi);
    return 1;
}

// A write fault at addr on an armed host page of a watched reservation the guest may write: its guest pages written,
// the host page writable again; 1 when it was one (the write runs again). From the signal handler: the GiB's spinlock
// keeps it apart from plat_mem_written's reset (no thread holds it while it writes guest memory through an armed page).
static int ww_fault(uint64_t addr) {
    if (!in_win(addr) || win_state <= 0) return 0;
    uint64_t g = gib_of(addr);
    struct gmeta *m = __atomic_load_n(&gm[g], __ATOMIC_ACQUIRE);
    if (!m || !(m->ws[page_in(addr)] & W_WATCH) || m->ps[page_in(addr)] != PS_RW) return 0;
    if (bit_of(m->pinned, unit_in(addr))) return 0;   // never armed: a real fault, not the watch's
    uint64_t h = addr & ~(HPG - 1), t0 = plat_now_ns();
    lock_gib(g);
    int ok = 1;   // already disarmed by another thread: the write runs again
    if (m->ws[page_in(h)] & W_ARMED) {
        ws_disarm(m, h, h + HPG, NULL);
        ok = !(m->ws[page_in(h)] & W_ARMED);
    }
    unlock_gib(g);
    __atomic_add_fetch(&st_ww_faults, 1, __ATOMIC_RELAXED);
    __atomic_add_fetch(&st_ww_ns, plat_now_ns() - t0, __ATOMIC_RELAXED);
    return ok;
}

// What holds data is not tracked page by page: the capture reads whole ranges (platform.h).
uint64_t plat_mem_populated(uint64_t addr, uint64_t n, uint64_t (*runs)[2], uint64_t max) {
    (void)addr, (void)n, (void)runs, (void)max;
    return UINT64_MAX;
}

// A watched write costs one fault per host page, which the host's own writes take as the guest's do (DKB: a no-op).
void plat_mem_prewrite(uint64_t addr, uint64_t n) { (void)addr, (void)n; }

// No sealed pages here (DKB): vk_memory.c's lazy write-back keeps them off when the hook is refused.
int plat_mem_seal(uint64_t addr, uint64_t n, int on) {
    (void)addr, (void)n, (void)on;
    return 0;
}
int plat_mem_access_hook(int (*fn)(uint64_t addr)) {
    (void)fn;
    return 0;
}

// Guest buffers are backed before a system call writes (or reads) them: the kernel answers EFAULT for a committed page
// of a unit without memory, where a user-mode access would have faulted into the handler.
void ps5_back_for_syscall(const void *buf, size_t n) {
    uint64_t a = (uint64_t)(uintptr_t)buf;
    if (ps5_win_syscall(buf, n)) return;   // the new window's (plat_win_kernel_access)
    if (!n || !in_win(a)) return;
    uint64_t e = a + n < WIN_HI ? a + n : WIN_HI;
    back_range(a, e, 0);
    each_gib(a, e - a, ws_disarm, NULL);   // a GiB without tables ends the walk: nothing watched there
}

void plat_mem_kernel_write(const void *p, size_t n) { ps5_back_for_syscall(p, n); }

// Before the GPU is given [addr, addr + n) (vk_mem_back.c, the import of a guest range as host memory): every unit of it
// backed and marked, so no decommit gives it back and no protection change takes the GPU's access away. 1 on success;
// 0 when a unit could not be backed (the import must then not be made). Ranges outside the window: 1.
int plat_mem_gpu_pin(uint64_t addr, uint64_t n) {
    if (!n || !in_win(addr)) return 1;
    uint64_t e = addr + n;
    if (e > WIN_HI) return 0;
    for (uint64_t u = addr & ~(UNIT - 1); u < e;) {
        uint64_t g = gib_of(u), ge = WIN_LO + ((g + 1) << GIB_SHIFT), stop = e < ge ? e : ge;
        struct gmeta *m = __atomic_load_n(&gm[g], __ATOMIC_ACQUIRE);
        if (!m) return 0;
        // the GiB's first pin: its page hashes (never in the handler), only for the write watch: with it off no page is
        // watched, and DKB's port spent no direct memory here
        if (ww_on && !__atomic_load_n(&m->ph, __ATOMIC_ACQUIRE)) {
            plat_mutex_lock(&vm_lock);
            if (!m->ph) {
                uint32_t *ph = dm_block(GIB_PAGES * sizeof *ph);
                uint16_t *pe = ph ? dm_block(GIB_PAGES * sizeof *pe) : NULL;
                if (!pe) {
                    plat_mutex_unlock(&vm_lock);
                    return 0;
                }
                memset(pe, 0, GIB_PAGES * sizeof *pe);
                m->pe = pe;
                __atomic_store_n(&m->ph, ph, __ATOMIC_RELEASE);
            }
            plat_mutex_unlock(&vm_lock);
        }
        lock_gib(g);
        int32_t r = 0;
        for (; u < stop && !r; u += UNIT) {
            r = back_unit(m, u);
            if (!r && !bit_of(m->pinned, unit_in(u))) {
                // The write watch leaves it from now on: disarmed now, before the import (which sets the protection
                // itself), its pages compared by hash from what they hold at their first report
                int armed = 0;
                for (uint64_t k = page_in(u); k < page_in(u) + UNIT / PG; k++) {
                    armed |= m->ws[k] & W_ARMED;
                    if (m->ws[k] & W_WATCH) m->ws[k] = (uint8_t)((m->ws[k] & ~W_ARMED) | W_REHASH);
                }
                // CPU read-write again before the import, as an unwatched unit is, the GPU's bits left to the import:
                // the watch changes nothing of the unit after it
                if (armed) apply_prot(m, u, u + UNIT);
                bit_set(m->pinned, unit_in(u), 1);
                __atomic_add_fetch(&st_pinned, 1, __ATOMIC_RELAXED);
            }
        }
        unlock_gib(g);
        if (r) {
            __atomic_store_n(&last_error, r, __ATOMIC_RELAXED);
            return 0;
        }
    }
    return 1;
}

static int nocpu_mark(struct gmeta *m, uint64_t a, uint64_t e, void *ctx) {
    for (uint64_t i = page_in(a), j = page_in(e - 1); i <= j; i++)
        m->ws[i] = (uint8_t)(ctx ? m->ws[i] | W_NOCPU : m->ws[i] & ~W_NOCPU);
    return 1;
}

void plat_mem_watch_cpu_none(uint64_t addr, uint64_t n, int on) {
    uint64_t a = (addr + PG - 1) & ~(PG - 1), e = (addr + n) & ~(PG - 1);   // whole pages only: an edge page may be shared
    if (e <= a || !in_win(a) || e > WIN_HI) return;
    each_gib(a, e - a, nocpu_mark, (void *)(uintptr_t)(on != 0));
}

void plat_mem_watch_frame(void) {
    uint32_t f = __atomic_add_fetch(&ww_frame, 1, __ATOMIC_RELAXED);
    if (!(uint16_t)f) __atomic_add_fetch(&ww_frame, 1, __ATOMIC_RELAXED);   // 0 is "never hashed"
}

int plat_mem_gpu_pinned_any(uint64_t addr, uint64_t n) {
    if (!n || !in_win(addr)) return 0;
    uint64_t e = addr + n < WIN_HI ? addr + n : WIN_HI;
    for (uint64_t u = addr & ~(UNIT - 1); u < e; u += UNIT) {
        struct gmeta *m = __atomic_load_n(&gm[gib_of(u)], __ATOMIC_ACQUIRE);
        if (m && bit_of(m->pinned, unit_in(u))) return 1;
    }
    return 0;
}

void plat_ps5_window_stats(uint64_t *backed, uint64_t *peak, uint64_t *pinned, uint64_t *faults, uint64_t *fault_fail,
                           int32_t *error, uint64_t *error_addr) {
    *backed = st_backed * UNIT, *peak = st_peak * UNIT, *pinned = st_pinned * UNIT;
    *faults = st_faults, *fault_fail = st_fault_fail;
    *error = last_error, *error_addr = last_error_addr;
}

// A line of the window's and the write watch's counters since the last call (vk_mem_log.c vram_log).
void plat_ps5_watch_stats(char *out, size_t cap) {
    static uint64_t last[8];
    static uint64_t last_hash;
    uint64_t now[8] = {st_faults, st_ww_faults, st_ww_ns, st_prot_calls, st_prot_pages, st_prot_ns, st_wr_calls, st_wr_ns}, d[8];
    for (int i = 0; i < 8; i++) d[i] = now[i] - last[i], last[i] = now[i];
    uint64_t hp = st_hash_pages - last_hash;
    last_hash = st_hash_pages;
    snprintf(out, cap,
             "backed %.0f MiB (peak %.0f, pinned %.0f); since the last line: %llu backing faults; write watch %llu faults "
             "%.1f ms; protection %llu calls over %llu host pages %.1f ms; written %llu calls %.1f ms, %llu pinned pages hashed",
             st_backed * UNIT / 1048576.0, st_peak * UNIT / 1048576.0, st_pinned * UNIT / 1048576.0,
             (unsigned long long)d[0], (unsigned long long)d[1], d[2] / 1e6, (unsigned long long)d[3],
             (unsigned long long)d[4], d[5] / 1e6, (unsigned long long)d[6], d[7] / 1e6, (unsigned long long)hp);
}

uint64_t ps5_backed_bytes(void) { return __atomic_load_n(&st_backed, __ATOMIC_RELAXED) * UNIT; }

// Bytes of [base, base + size) backed in the window (DKB: the memory report's resident part of a range).
uint64_t plat_mem_resident(uint64_t base, uint64_t size) {
    uint64_t n = 0;
    for (uint64_t u = base & ~(UNIT - 1); u < base + size && in_win(u); u += UNIT) {
        struct gmeta *m = __atomic_load_n(&gm[gib_of(u)], __ATOMIC_ACQUIRE);
        if (m && bit_of(m->backed, unit_in(u))) n += UNIT;
    }
    return n;
}

// ---- the runtime's own ranges in the window: stacks and plat_mem_alloc

// Thread and fiber stacks in [STACK_LO, ALLOC_LO), above the modules' kernel and host-function regions, which the
// guest's address space never hands out (memory.c gives the game its stack and heap block and alias region below the
// modules). A stack there is backed as it is touched, like guest memory, so a guest thread's 256 MiB host stack
// (kernel.c HOST_STACK) costs what it uses; its top 1 MiB is backed at once, so the thread starts and installs its
// signal stack before its first fault, and its lowest unit stays reserved as the guard. Freed stacks are kept on a list
// by size and handed out again. (DKB's port took stacks of 4 MiB and more up to WIN_HI there, before plat_mem_alloc
// lived at the window's top; Orbitals' takes those of 1 MiB and more, below ALLOC_LO.)
#define STACK_TOP_BACKED (1ull << 20)
static uint64_t stack_next = STACK_LO;
static struct { uint64_t at, size; } stack_free_list[512];
static int stack_nfree;
static PlatMutex stack_lock = PLAT_MUTEX_INIT;

static void window_stack_free(uint64_t at, size_t size) {
    plat_mem_decommit(at, size);
    plat_mutex_lock(&stack_lock);
    if (stack_nfree < (int)(sizeof stack_free_list / sizeof *stack_free_list))
        stack_free_list[stack_nfree].at = at, stack_free_list[stack_nfree++].size = size;
    plat_mutex_unlock(&stack_lock);
}

static void *window_stack(size_t size) {
    if (win_state <= 0 || size < (1u << 20)) return NULL;
    uint64_t at = 0;
    plat_mutex_lock(&stack_lock);
    for (int i = 0; i < stack_nfree; i++)
        if (stack_free_list[i].size == size) {
            at = stack_free_list[i].at;
            stack_free_list[i] = stack_free_list[--stack_nfree];
            break;
        }
    if (!at && stack_next + size <= ALLOC_LO) {
        if (plat_mem_reserve(stack_next, size, 0)) at = stack_next;
        stack_next += size;
    }
    plat_mutex_unlock(&stack_lock);
    if (!at) return NULL;
    uint64_t top = size - UNIT < STACK_TOP_BACKED ? size - UNIT : STACK_TOP_BACKED;
    if (!plat_mem_commit(at + UNIT, size - UNIT) || back_range(at + size - top, at + size, 1)) {
        window_stack_free(at, size);
        return NULL;
    }
    return (void *)(uintptr_t)at;
}

// A stack: in the window, else direct memory reserved at its size and backed at its top only (8 MiB, or all of a
// smaller one but its guard unit): what a thread touches of a 16 MiB default is far less, and every byte backed is
// direct memory the game no longer has.
#define STACK_BACKED (8ull << 20)
void *ps5_stack_new(size_t size) {
    size = (size + UNIT - 1) & ~(size_t)(UNIT - 1);
    void *w = window_stack(size);
    if (w) return w;
    void *base = NULL;
    if (ps5_vrange_reserve(size, NULL, UNIT, &base)) return NULL;
    size_t top = size < STACK_BACKED + UNIT ? size - UNIT : STACK_BACKED;
    if (ps5_vrange_commit((char *)base + size - top, top, PS5_SHM_READ | PS5_SHM_WRITE)) {
        ps5_vrange_release(base, size);
        return NULL;
    }
    return base;
}

void ps5_stack_free(void *p, size_t size) {
    if (!p) return;
    uint64_t a = (uint64_t)(uintptr_t)p;
    size = (size + UNIT - 1) & ~(size_t)(UNIT - 1);
    if (a >= STACK_LO && a < ALLOC_LO) window_stack_free(a, size);
    else ps5_vrange_release(p, size);
}

// n bytes of read-write zero memory, kept until exit: a committed range of [ALLOC_LO, WIN_HI), backed as touched.
// Outside the window (refused, or full) a direct memory block backed at once.
static uint64_t alloc_next = ALLOC_LO;
static PlatMutex alloc_lock = PLAT_MUTEX_INIT;

void *plat_mem_alloc(size_t n) {
    if (!n) n = 1;
    uint64_t size = ((uint64_t)n + UNIT - 1) & ~(UNIT - 1), at = 0;
    if (win_state > 0) {
        plat_mutex_lock(&alloc_lock);
        if (size <= WIN_HI - alloc_next && plat_mem_reserve(alloc_next, size, 0)) at = alloc_next, alloc_next += size;
        plat_mutex_unlock(&alloc_lock);
        if (at && !plat_mem_commit(at, (size_t)size)) at = 0;
    }
    return at ? (void *)(uintptr_t)at : dm_block((size_t)size);
}

void *plat_aligned_alloc(size_t size, size_t align) {
    void *p = NULL;
    return posix_memalign(&p, align < sizeof(void *) ? sizeof(void *) : align, size) ? NULL : p;
}

void plat_aligned_free(void *p) { free(p); }

// ---- reads that never fault

// Whether the bytes [a, a + n) can be read without a fault the handler would not answer: in the window, committed
// readable pages (a unit without memory yet reads zero, and a read there is answered by backing it).
static int win_readable(uint64_t a, uint64_t n) {
    for (uint64_t p = a & ~(PG - 1); p < a + n; p += PG) {
        uint64_t end;
        int s = plat_mem_state(p, p + PG, &end);
        if (s != PLAT_PROT_READ && s != PLAT_PROT_RW) return 0;
    }
    return 1;
}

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
    if (!n) n = 1;
    if (in_win(addr)) return n <= WIN_HI - addr && win_readable(addr, n);
    return other_readable(addr, n);
}

int plat_mem_read(uint64_t addr, void *out, size_t n) {
    if (!n) return 1;
    if (!plat_mem_readable(addr, n)) return 0;
    memcpy(out, (const void *)(uintptr_t)addr, n);
    return 1;
}

// ---- faults. A fault on a committed page of a unit with no memory yet backs the block of fault_bytes around it (the
// units of it that hold committed pages), in its GiB: 1 when the access can be retried.
static int window_fault(uint64_t a) {
    if (!in_win(a) || win_state <= 0) return 0;
    uint64_t g = gib_of(a);
    struct gmeta *m = __atomic_load_n(&gm[g], __ATOMIC_ACQUIRE);
    if (!m || m->ps[page_in(a)] < PS_NONE) return 0;
    uint64_t ua = a & ~(UNIT - 1);
    if (bit_of(m->backed, unit_in(ua))) return 0;   // backed before this fault: a real protection fault
    lock_gib(g);
    if (bit_of(m->backed, unit_in(ua))) {   // another thread backed it between the fault and the lock: run it again
        unlock_gib(g);
        return 1;
    }
    int32_t r = back_unit(m, ua);
    if (!r) {
        uint64_t gb = WIN_LO + (g << GIB_SHIFT), lo = a & ~(fault_bytes - 1), hi = lo + fault_bytes;
        if (lo < gb) lo = gb;
        if (hi > gb + GIB) hi = gb + GIB;
        for (uint64_t u = lo; u < hi; u += UNIT)
            if (u != ua && !bit_of(m->backed, unit_in(u)) && unit_committed(m, u) && back_unit(m, u)) break;
    }
    unlock_gib(g);
    __atomic_add_fetch(r ? &st_fault_fail : &st_faults, 1, __ATOMIC_RELAXED);
    if (r) __atomic_store_n(&last_error, r, __ATOMIC_RELAXED), __atomic_store_n(&last_error_addr, a, __ATOMIC_RELAXED);
    return r == 0;
}

// A reserved, uncommitted page of the window: the lazy hook's (memory.c lazy_fault, which commits only where it keeps
// Windows-style lazy commit on).
static int reserved_page(uint64_t a) {
    if (!in_win(a)) return 0;
    struct gmeta *m = __atomic_load_n(&gm[gib_of(a)], __ATOMIC_ACQUIRE);
    return m && m->ps[page_in(a)] == PS_RESERVED;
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

_Thread_local int plat_fault_write;   // platform.h
_Thread_local uint64_t plat_fault_pc, plat_fault_ret;

extern char __executable_start[] __attribute__((weak)), _end[] __attribute__((weak));

// One handler for the synchronous faults: the window's own (a unit backed at first touch), the diagnostic write watch
// and the lazy hook, then the fault hook (memory.c thaws a frozen region), then the crash hook for a fault in the
// title's code or no module (a wild jump). Runs on the thread's signal stack. FreeBSD's machine context gives the page
// fault's error code (mc_err: bit 1 a write, bit 4 an instruction fetch) and the trap address in si_addr. The fault
// hook (memory.c thaws a frozen region) sees every access fault: it answers only for a page it made read-only, which a
// read cannot fault on, so the error code's write bit is not needed.
//
// PlatCrash.module is NULL for a fault in the title (one module: the runtime, RADV and the game code are linked into
// it) and "no module" for a wild jump. The two runtimes read it differently: DKB's crash report looks the address up
// among the lifted functions only when module is NULL, Orbitals' prints module, else its own executable's name, which
// is the name the title has (plat_config.exe_name). NULL in the title gives both what their own backend gave them.
static void fault_handler(int sig, siginfo_t *si, void *uc) {
    ucontext_t *u = uc;
    uint64_t addr = (uint64_t)(uintptr_t)si->si_addr;
    int mem = sig == SIGSEGV || sig == SIGBUS;
    long err = (long)u->uc_mcontext.mc_err;
    uint64_t rip = (uint64_t)u->uc_mcontext.mc_rip, rsp = (uint64_t)u->uc_mcontext.mc_rsp;
    if (mem && window_fault(addr)) return;
    if (mem && (err & 2) && ww_fault(addr)) return;   // the write watch's own fault
    // The new window (ps5_window.c, src/window.c): its tables' parts backed at their first touch, its first-touch commits
    // and PROTECT faults, then the application's plat_win_access_hook for any address. After the old window's own two
    // above, which take only faults of [WIN_LO, WIN_HI) that are theirs, so the access hook never sees those.
    if (mem) {
        uint64_t ret = plat_mem_readable(rsp, 8) ? *(const uint64_t *)(uintptr_t)rsp : 0, resume = rip;
        if (ps5_win_fault(addr, (err & 16) ? 8 : (err & 2) ? 1 : 0, rip, ret, &resume)) {
            if (resume != rip) u->uc_mcontext.mc_rip = (__typeof__(u->uc_mcontext.mc_rip))resume;
            return;
        }
    }
    if (mem && watch_fn && (err & 2) && watch_fn(addr, rip)) return;
    if (mem && lazy_fn && reserved_page(addr) && lazy_fn(addr)) return;
    plat_fault_write = (err & 2) != 0, plat_fault_pc = rip;   // for the hook
    plat_fault_ret = plat_mem_readable(rsp, 8) ? *(const uint64_t *)(uintptr_t)rsp : 0;   // a leaf: its caller
    if (mem && fault_hook && fault_hook(addr)) return;
    if (crash_fn) {
        uintptr_t lo = (uintptr_t)__executable_start, hi = (uintptr_t)_end;
        int ours = lo && rip >= lo && (!hi || rip < hi);
        PlatCrash c = {.what = sig == SIGSEGV ? "access violation" : sig == SIGBUS ? "bus error"
                               : sig == SIGILL ? "illegal instruction" : "arithmetic exception",
                       .code = (uint32_t)sig, .rip = (uintptr_t)rip, .offset = ours ? rip - lo : rip, .access = -1,
                       .module = ours ? NULL : "no module"};
        if (!ours) c.ret = (uintptr_t)plat_fault_ret;   // a wild call left its return address at the stack top
        if (mem) c.access = (err & 16) ? 8 : (err & 2) ? 1 : 0, c.addr = addr;
        crash_fn(&c);
    }
    signal(sig, SIG_DFL);   // returns into the faulting instruction, which faults again with the default action
}

static void fault_install(void) {
    static int done;
    if (done) return;
    done = 1;
    ps5_alt_stack();
    struct sigaction sa = {.sa_sigaction = fault_handler, .sa_flags = SA_SIGINFO | SA_ONSTACK | SA_NODEFER};
    sigemptyset(&sa.sa_mask);
    sigaction(SIGSEGV, &sa, NULL);
    sigaction(SIGBUS, &sa, NULL);
    sigaction(SIGILL, &sa, NULL);
    sigaction(SIGFPE, &sa, NULL);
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
    fprintf(stderr, "FATAL: the guest address space did not fit in the PS5 window (window %s, error %#x)\n",
            win_state > 0 ? "reserved" : win_state == -2 ? "not used (PLAT_WIN_CFG_PS5_NO_OLD_WINDOW)" : "refused",
            (unsigned)win_error);
    fflush(stderr);
    _exit(70);
}
