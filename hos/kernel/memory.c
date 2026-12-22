// SPDX-License-Identifier: GPL-3.0-or-later
// From DKB Recomp runtime/memory.c @ 465a0f1 (CradleKit hos/; its TotK Recomp and MacNativeGames parts MIT, NOTICE.md).
// Adapted from MacNativeGames games/totk/runtime/services.c and loader.c @ b75be8c (MIT, Copyright (c) 2026
// MacNativeGames contributors), and LAS Recomp runtime/main.c and platform/windows.c @ da35b83 (MIT, Copyright (c)
// 2026 Peiikai).
// Guest address space and the memory SVCs: heap, module data permissions, stack moves,
// QueryMemory, physical memory in the alias region, GetInfo memory ids, and the kernel-region allocator.
//
// Every region is a plain reservation; pages are committed and decommitted at 4 KiB granularity. Decommitted pages
// come back zeroed, so no stale-page bookkeeping is needed. The stack and heap block and the alias region are
// tracked by the platform or by instrumented stores: mem_written_pages reports the pages the CPU wrote, which
// the Vulkan back end uploads again.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if defined(__APPLE__) || defined(__linux__)
#include <unistd.h>
#endif

#include "cfg.h"
#include "host.h"
#include "cradlehos/hos.h"
#include "platform.h"
#include "platform_discard.h"

#ifdef __PROSPERO__
#include "ps5_fault_sync.h"
#endif

#define MOD_MAX 8   // modules in a layout (loader.c)
#define PAGE 0x1000ull
#define GiB (1ull << 30)
#ifdef __PROSPERO__
#define LOW_SEARCH_FROM plat_win_base()
#else
#define LOW_SEARCH_FROM 0x100000000ull
#endif
// The 39-bit address space's regions, as Horizon gives them to an application: the stack and heap block below the
// modules, the 64 GiB alias region above them. The heap cap is the Switch 2's, which holds the Switch's too; games size
// their heap from TotalMemorySize (GetInfo 6, the pool below). The heap is committed as the game asks (SetHeapSize),
// and Windows commit charge only grows with it.
#ifdef __APPLE__
// macOS maps nothing between 63 GiB and 448 GiB (a kernel guard region). Below 63 GiB the process image, dyld's shared
// region and libmalloc leave holes (12-27 GiB free in a fresh process on an M4, 2026-12-01); the 64 GiB from 448 GiB
// to 2^39 hold the module window and are otherwise free. The stack and heap block (the 768 MiB of stack and heap
// offset plus the 12 GiB heap cap: 13 GiB) goes into a hole below 63 GiB when there is one, so the alias region can
// take what is above the modules: Orbitals (Switch 2) reserves a 62 GiB address region in it (os::AllocateAddressRegion)
// before nnMain. Without such a hole the block goes above the modules too, and the alias region shrinks to fit.
#define LOW_SIZE (13 * GiB)
#define LOW_HOLES_END (63 * GiB)
// The alias region is where the game maps its pools, so it has to hold a pool-sized alias: ALIAS_MIN leaves room for
// the offsets those aliases are mapped at. mem_init takes the whole room above the host-function window (63.5 GiB from
// 2 MiB past it) when it is free, else steps down to the largest that fits, logging when it is under that room.
// Orbitals needs nearly all of it: its SDK (21.4.2) takes a ~1 GiB node area at the start of the alias region
// (AddressRegionManager) and Unreal then the 62 GiB region (orbitals-cradle runtime/core/memory/memory.c alias_above).
#define ALIAS_SIZE (64 * GiB)   // the cap; the room above the host-function window is less
#define ALIAS_MIN (10 * GiB)
#else
#define LOW_SIZE (16 * GiB)
#define ALIAS_SIZE (64 * GiB)
#endif
#define STACK_OFF 0x10000000ull
#define STACK_SIZE 0x10000000ull
#define HEAP_OFF (STACK_OFF + STACK_SIZE + 0x10000000ull)
#define HEAP_CAP (12 * GiB)
#ifdef __APPLE__
// The window above the modules is fragmented by libmalloc's own reservations, and a 4 GiB alignment would give back
// up to 4 GiB of every hole: the alias region needs only the 2 MiB of the module bases.
#define ALIAS_ALIGN (2u << 20)
#else
#define ALIAS_ALIGN (4 * GiB)
#endif
#define ALIAS_PAGES (ALIAS_SIZE / PAGE)
static uint64_t alias_page_count = ALIAS_PAGES;   // pages of the alias region actually reserved (macOS may take fewer)
// Application pool: hos_app_pool (the game's own, else the Switch's 0xCD500000 or the Switch 2's 9 GiB of 12, not
// measured on hardware); APP_POOL overrides.
#define SYSTEM_RESOURCE_BUDGET (32ull << 20)
#define MAX_STACK_MAPS 4096
#define REEXEC_LIMIT 20

// Horizon memory states, permissions, attributes and results used here.
enum { ST_FREE = 0, ST_CODE = 3, ST_CODEDATA = 4, ST_NORMAL = 5, ST_STACK = 0xB, ST_THREADLOCAL = 0xC,
       ST_INACCESSIBLE = 0x10 };
enum { PERM_NONE = 0, PERM_R = 1, PERM_RW = 3, PERM_RX = 5 };
enum { ATTR_PERMISSION_LOCKED = 16 };
#define R_OK 0u
#define R_INVALID_ADDRESS 0xcc01u   // misaligned address
#define R_INVALID_SIZE 0xca01u
#define R_OUT_OF_MEMORY 0xd001u
#define R_INVALID_NEW_PERM 0xd801u
#define R_INVALID_STATE 0xd401u     // InvalidCurrentMemory
#define R_INVALID_REGION 0xdc01u
#define R_LIMIT_REACHED 0x10801u

static RtGuestLayout L;
static uint64_t mods_lo, mods_hi;   // fixed module window
static PlatMutex lock = PLAT_MUTEX_INIT;
static uint64_t heap_size, alias_bytes;
#if defined(__APPLE__) || defined(__linux__)
static uint64_t discard_min;
#endif
static uint64_t discard_calls, discard_bytes;
static uint8_t *alias_pages;        // 1 per mapped 4 KiB page of the alias region
typedef struct { uint64_t dst, src, size; } StackMap;
static StackMap stack_maps[MAX_STACK_MAPS];
static unsigned nstack_maps;
static uint8_t *module_perm[MOD_MAX];   // per data page of each module: perm | ATTR_PERMISSION_LOCKED

static uint64_t align_up(uint64_t v, uint64_t a) { return (v + a - 1) & ~(a - 1); }

// The NVN capture (the capture host): while one may run, it resets the write watch itself and keeps the pages it took for the
// queries here (mem_cap_merge).
// Set by the capture when it is linked; NULL otherwise.
uint64_t (*mem_cap_merge)(uint64_t addr, uint64_t size, uint64_t *pages, uint64_t got, uint64_t max, int reset);

static int soft_watch;
static uint64_t verify_frame, watch_frame = 1;
static int profile_watch;
static uint64_t scan_calls[2], scan_bytes[2];
static uint64_t *audit_pending, audit_pending_n, audit_pending_cap, audit_late;
static uint64_t audit_pools, audit_pages, audit_missed, audit_boundary, audit_errors, audit_os;

static int reserve_at(uint64_t at, uint64_t size, int watch) { return plat_mem_reserve(at, size, watch); }

// ---- frozen regions
// A 2 MiB region of the watched reservations that nothing wrote for a while can be made read-only (mem_freeze), so the
// back end's write-watch queries skip it: no page of a frozen region changes before a thaw. The first write faults and
// thaw_handler makes the region writable again before the write retries. A kernel write into guest memory (a file
// read) fails on a read-only page instead of faulting, so file reads thaw their buffer first (mem_thaw), and so does
// every commit, decommit and protection change here. A region stays thawed for FRZ_HOLD_MS after a mem_thaw: a file
// read still in flight writes its buffer later. frz_lock is a leaf lock: nothing reads or writes guest memory under it,
// and the guarded pages below take it last (their lock order is written down there).
// frz[r] is FRZ_WHOLE for a region that was committed throughout at its freeze, FRZ_HOLES for one with reserved holes,
// and FRZ_EMPTY for an all-reserved region (no committed pages, frozen under FRZ_LAZY=1 with zero protection calls).
#define FRZ_SHIFT 21
#define FRZ_SIZE (1ull << FRZ_SHIFT)
#define FRZ_HOLD_MS 5000u
enum { FRZ_HOLES = 1, FRZ_WHOLE = 2, FRZ_EMPTY = 3 };
static volatile uint8_t frz[RT_ADDRESS_LIMIT >> FRZ_SHIFT];
static uint32_t thaw_ms[RT_ADDRESS_LIMIT >> FRZ_SHIFT];   // frz_lock: GetTickCount of the last thaw request, 0 never
static volatile int32_t nfrz;
static PlatMutex frz_lock = PLAT_MUTEX_INIT;
static volatile int64_t frz_count[4];   // freezes; thaws by a write fault, by mem_thaw, by a mapping change
// mem_freeze's refusals by reason (host.h MEM_FRZ_NO_N): a guarded page in the region (GPU-owned or the read probe's),
// a thaw less than FRZ_HOLD_MS ago, a region that never freezes (sealed pages), a page that is not committed read-write
// or a lazy-heap hole (or more runs than freeze_locked keeps, or a failed protection change).
enum { FRZ_NO_GUARD, FRZ_NO_HELD, FRZ_NO_NEVER, FRZ_NO_STATE };
static volatile int64_t frz_refused[MEM_FRZ_NO_N];
// FRZ_WHOLE=0 (an A/B of the thaw, TRACE=perf shows the difference): every region is thawed the way one with
// holes is, a query per read-only run, from the bottom up. Read at the first freeze (frz_lock), before which nothing
// is thawed.
static int frz_whole = -1;
// FRZ_LAZY=1 (default): allow freezing idle 2 MiB regions containing lazy-heap reserved holes as FRZ_HOLES
// (protecting only their committed pages, committing no new memory). lazy_commit_thaw thaws the region if a lazy-heap
// fault or mem_touch ever commits a hole inside it; frz_active serializes against a concurrent freeze_locked scan.
static int frz_lazy = -1;
static volatile int32_t frz_active;
// Regions that hold sealed pages (vk_memory.c, the lazy write-back) are never frozen: a freeze would make a sealed page
// readable. Set under frz_lock by mem_freeze_exclude and never cleared. thaw_hook is the back end's: it unseals the
// pages of a range before a kernel write into it (a file read), which fails on a sealed page as on a read-only one.
static volatile uint8_t frz_never[RT_ADDRESS_LIMIT >> FRZ_SHIFT];
static void (*thaw_hook)(uint64_t a, uint64_t n);
static void (*decommit_hook)(uint64_t a, uint64_t n);
static void (*map_hook)(uint64_t a, uint64_t n);

static int heap_lazy(void);

// frz_lock, with the time a thread waits for it recorded as an operation in flight (TRACE=perf): a thaw of a
// whole pool holds the lock while it runs, and every write fault into a frozen region and every file read waits for it.
static void frz_lock_take(void) {
    if (plat_mutex_trylock(&frz_lock)) return;
    int op = plat_op_begin(PLAT_OP_FRZ_WAIT, 0, 0);
    plat_mutex_lock(&frz_lock);
    plat_op_end(op, 0);
}

static int watched(uint64_t addr, uint64_t size) {
    const RtGuestLayout *g = &L;
    return (addr >= g->aslr.base && size <= LOW_SIZE && addr - g->aslr.base <= LOW_SIZE - size) ||
           (addr >= g->alias.base && size <= g->alias.size && addr - g->alias.base <= g->alias.size - size);
}

// frz_lock held exclusively. why: 1 a write fault or a GPU-owned page opened for its fetch (own_open), 2 mem_thaw
// (holds the region thawed), 3 a mapping change here.
// writable: the caller already made the region read-write (thaw_range_locked, a run of FRZ_WHOLE regions).
static void thaw_locked(uint64_t r, int why, int writable) {
    if (why == 2) thaw_ms[r] = (uint32_t)plat_now_ms() | 1;
    int f = frz[r];
    if (!f) return;
    uint64_t a = r << FRZ_SHIFT, end = a + FRZ_SIZE, b;
    // A region committed throughout at its freeze is still committed throughout and read-only: nothing decommits a page
    // or changes its protection without thawing first (commit, decommit and protect below), and the lazy heap's fault
    // handler and mem_touch thaw the region before they commit a reserved page (lazy_commit_thaw), which a region
    // committed throughout has none of anyway. A guard that makes one of its pages PAGE_NOACCESS (mem_guard_own, mem_probe_protect) marks the
    // region FRZ_HOLES under frz_lock first, so a FRZ_WHOLE region holds no guarded page. So one protection change
    // thaws it, with no query. A query would report the whole run of
    // read-only pages after the address, all the frozen regions above it, and on Windows its cost grows with that run:
    // with a query per region, a layer exit's thaw of the 450 MiB terrain pool (vk_pool_fini, 226 regions) took 50 to
    // 100 ms under frz_lock, and the replay thread's next write-watch query waited for all of it.
    if (writable || f == FRZ_EMPTY || (f == FRZ_WHOLE && plat_mem_protect(a, FRZ_SIZE, PLAT_PROT_RW))) a = end;
    // Otherwise the read-only runs only: freeze_locked left reserved holes (heap pages given back) as they were, and the
    // guarded pages, PAGE_NOACCESS, stay so. Every committed page of a frozen region was read-write at the freeze, and
    // mapping changes thaw before they run, so these are all ours.
    for (; a < end; a = b)
        if (plat_mem_state(a, end, &b) == PLAT_PROT_READ && !plat_mem_protect(a, b - a, PLAT_PROT_RW))
            rt_fatal("memory: thawing %#llx+%#llx failed", (unsigned long long)a, (unsigned long long)(b - a));
    __atomic_store_n(&frz[r], 0, __ATOMIC_RELEASE);
    plat_dec32(&nfrz);
    plat_inc64(&frz_count[why]);
}

// frz_lock held exclusively. From the top down: a region with holes still queries its runs (thaw_locked), and once
// the regions above it are writable, the read-only run its query reports ends inside it. Adjacent FRZ_WHOLE regions
// (up to FRZ_RUN of them) are made writable with one protection change: with one per 2 MiB region (30 to 40 us
// each), the terrain pool's 220 still made the replay's next write-watch query wait 5 to 9 ms, while with four calls of
// 1 to 2 ms it mostly got in between them. A run that the call refuses (one that crosses into another reservation) is
// thawed region by region.
#define FRZ_RUN 64
static void thaw_range_locked(uint64_t a, uint64_t n, int why) {
    if (!n || a >= RT_ADDRESS_LIMIT) return;
    uint64_t r0 = a >> FRZ_SHIFT, r1 = (a + n - 1 < RT_ADDRESS_LIMIT ? a + n - 1 : RT_ADDRESS_LIMIT - 1) >> FRZ_SHIFT;
    int op = -1;
    if (!frz_whole) {
        for (uint64_t r = r0; r <= r1; r++) {
            if (op < 0 && frz[r]) op = plat_op_begin(PLAT_OP_THAW, a, n);
            thaw_locked(r, why, 0);
        }
    } else {
        for (uint64_t r = r1 + 1; r-- > r0;) {
            if (op < 0 && frz[r]) op = plat_op_begin(PLAT_OP_THAW, a, n);
            uint64_t lo = r;
            while (frz[r] == FRZ_WHOLE && lo > r0 && frz[lo - 1] == FRZ_WHOLE && r - lo + 1 < FRZ_RUN) lo--;
            if (lo < r && plat_mem_protect(lo << FRZ_SHIFT, (r - lo + 1) << FRZ_SHIFT, PLAT_PROT_RW)) {
                for (uint64_t q = lo; q <= r; q++) thaw_locked(q, why, 1);
                r = lo;
                continue;
            }
            thaw_locked(r, why, 0);
        }
    }
    plat_op_end(op, 0);
}

static int never_frozen(uint64_t a, uint64_t n) {
    if (!n || a >= RT_ADDRESS_LIMIT) return 0;
    uint64_t r1 = (a + n - 1 < RT_ADDRESS_LIMIT ? a + n - 1 : RT_ADDRESS_LIMIT - 1) >> FRZ_SHIFT;
    for (uint64_t r = a >> FRZ_SHIFT; r <= r1; r++)
        if (__atomic_load_n(&frz_never[r], __ATOMIC_ACQUIRE)) return 1;
    return 0;
}

void mem_freeze_exclude(uint64_t a, uint64_t n) {
    if (!n || a >= RT_ADDRESS_LIMIT) return;
    uint64_t last = a + n - 1 < RT_ADDRESS_LIMIT ? a + n - 1 : RT_ADDRESS_LIMIT - 1;
    uint64_t r0 = a >> FRZ_SHIFT, r1 = last >> FRZ_SHIFT, r = r0;
    while (r <= r1 && __atomic_load_n(&frz_never[r], __ATOMIC_ACQUIRE)) r++;
    if (r > r1) return;   // the usual case: excluded since an earlier frame
    frz_lock_take();
    for (r = r0; r <= r1; r++) {
        thaw_locked(r, 3, 0);
        __atomic_store_n(&frz_never[r], 1, __ATOMIC_RELEASE);
    }
    plat_mutex_unlock(&frz_lock);
}

void mem_thaw_hook(void (*fn)(uint64_t a, uint64_t n)) { thaw_hook = fn; }

void mem_decommit_hook(void (*fn)(uint64_t a, uint64_t n)) {
    __atomic_store_n(&decommit_hook, fn, __ATOMIC_RELEASE);
}

void mem_map_hook(void (*fn)(uint64_t a, uint64_t n)) { __atomic_store_n(&map_hook, fn, __ATOMIC_RELEASE); }

// The graphics core lets go of what it still holds over the pages (a removed pool's spare) before they change
static void map_changing(uint64_t a, uint64_t n) {
    void (*fn)(uint64_t, uint64_t) = __atomic_load_n(&map_hook, __ATOMIC_ACQUIRE);
    if (n && fn) fn(a, n);
}

static int prb_mode;
static int (*volatile own_hook)(uint64_t page, int write, uint64_t rip, int kernel);
static void prb_release(uint64_t a, uint64_t n, uintptr_t caller, int counted);

// The kernel will write the range (a file read) or the host gives it back to the guest: the guarded pages there are
// settled first (prb_release: the read probe's opened, GPU-owned ones fetched from their VRAM mirror).
void mem_thaw(uint64_t a, uint64_t n) {
    if (prb_mode > 0 || own_hook) prb_release(a, n, (uintptr_t)__builtin_return_address(0), 1);
    mem_thaw_keep(a, n);
}

void mem_thaw_keep(uint64_t a, uint64_t n) {
    if (thaw_hook && never_frozen(a, n)) thaw_hook(a, n);   // before frz_lock: the hook takes its own lock only
    frz_lock_take();   // also when nothing is frozen: the hold keeps a read's buffer writable
    thaw_range_locked(a, n, 2);
    plat_mutex_unlock(&frz_lock);
}

static int prb_held(uint64_t a, uint64_t n);
static int prb_all_own(uint64_t a, uint64_t b);

// frz_lock held exclusively. Makes the committed read-write pages of region r read-only; reserved holes (heap pages
// given back, or lazy-heap holes under FRZ_LAZY=1) and settled GPU-owned PAGE_NOACCESS pages (under FRZ_LAZY=1)
// stay as they are, and thaw_locked restores only the read-only runs. Returns FRZ_WHOLE when the region is one
// committed run, FRZ_HOLES when it has holes or owned pages, FRZ_EMPTY when all reserved, 0 when refused. A region with
// a claimed (PRB_BUSY) or read-probe (PRB_ON) page is refused. Guards change protections under frz_lock only, so none
// lands between the query and the protection change here.
// *why (when 0 is returned): the FRZ_NO_ reason, for mem_freeze's counts.
static int freeze_locked(uint64_t r, int *why) {
#ifdef __PROSPERO__
    return *why = FRZ_NO_GUARD, 0;
#endif
    uint64_t a = r << FRZ_SHIFT, end = a + FRZ_SIZE, run[256][2];
    int n = 0;
    int held = prb_held(a, FRZ_SIZE);
    if (held == 2 || (held == 1 && !frz_lazy)) return *why = FRZ_NO_GUARD, 0;
    for (uint64_t x = a, y; x < end; x = y) {
        int st = plat_mem_state(x, end, &y);
        if (st == PLAT_PROT_RW) {
            // Cap fragmented PRB_OWN regions at 32 runs so freeze/thaw does not run hundreds of VirtualProtect calls
            // under frz_lock.
            if (n == 256 || (held && n == 32)) return *why = FRZ_NO_STATE, 0;
            run[n][0] = x, run[n][1] = y, n++;
        } else if (st == PLAT_PROT_NONE) {
            if (!frz_lazy || !held || !prb_all_own(x, y)) return *why = FRZ_NO_STATE, 0;
        } else if (st >= PLAT_PROT_NONE) {
            return *why = FRZ_NO_STATE, 0;
        } else if (st != PLAT_MEM_RESERVED || (!frz_lazy && heap_lazy() && x >= L.heap.base && x < L.heap.base + heap_size))
            return *why = FRZ_NO_STATE, 0;
        // (with FRZ_LAZY=1, lazy-heap holes stay reserved and lazy_commit_thaw / touch_query thaw the region if
        // any hole is later committed; settled PRB_OWN pages stay PAGE_NOACCESS and thaw_locked leaves them alone)
    }
    for (int i = 0; i < n; i++)
        if (!plat_mem_protect(run[i][0], run[i][1] - run[i][0], PLAT_PROT_READ)) {
            while (i--) plat_mem_protect(run[i][0], run[i][1] - run[i][0], PLAT_PROT_RW);
            return *why = FRZ_NO_STATE, 0;
        }
    if (!n) {
        if (!frz_lazy) return *why = FRZ_NO_STATE, 0;
        return held ? FRZ_HOLES : FRZ_EMPTY;
    }
    return n == 1 && run[0][0] == a && run[0][1] == end && frz_whole ? FRZ_WHOLE : FRZ_HOLES;
}

int mem_freeze(uint64_t a) {
    if ((a & (FRZ_SIZE - 1)) || !watched(a, FRZ_SIZE)) return 0;
    uint64_t r = a >> FRZ_SHIFT;
    int ok = 0, how;
    int op = plat_op_begin(PLAT_OP_FREEZE, a, FRZ_SIZE);
    frz_lock_take();
    if (frz_whole < 0) {
        const char *e = cfg_get("FRZ_WHOLE");
        frz_whole = !(e && !strcmp(e, "0"));
        if (!frz_whole) rt_log("mem: frozen regions are thawed with a query per read-only run (FRZ_WHOLE=0)");
    }
    if (frz_lazy < 0) {
        const char *e = cfg_get("FRZ_LAZY");
        frz_lazy = !(e && !strcmp(e, "0"));
        if (!frz_lazy) rt_log("mem: regions with lazy-heap reserved holes stay unfrozen (FRZ_LAZY=0)");
    }
    int why = -1;
    if (frz[r]) ok = 1;
    else if (frz_never[r]) why = FRZ_NO_NEVER;
    else if (thaw_ms[r] && (int32_t)((uint32_t)plat_now_ms() - thaw_ms[r]) < (int32_t)FRZ_HOLD_MS) why = FRZ_NO_HELD;   // |1 may be ahead
    else {
        __atomic_store_n(&frz_active, 1, __ATOMIC_SEQ_CST);
        how = freeze_locked(r, &why);
        if (how) {
            __atomic_store_n(&frz[r], (uint8_t)how, __ATOMIC_RELEASE);
            plat_inc32(&nfrz);
            plat_inc64(&frz_count[0]);
            ok = 1;
        }
        __atomic_store_n(&frz_active, 0, __ATOMIC_RELEASE);
    }
    if (!ok && why >= 0) plat_inc64(&frz_refused[why]);
    plat_mutex_unlock(&frz_lock);
    plat_op_end(op, 0);
    return ok;
}

int mem_frozen(uint64_t a) { return a < RT_ADDRESS_LIMIT && __atomic_load_n(&frz[a >> FRZ_SHIFT], __ATOMIC_ACQUIRE); }

// ---- read probe (STAGED_READ_PROBE=1, off by default; Windows only)
// Whether anything on the CPU reads the bytes the GPU writes into a staged pool (vk_memory.c staged mirror): once the
// completion thread has copied a submission's write-back bytes into guest memory (staged_wb_done), their pages become
// PAGE_NOACCESS (mem_probe_protect). The first access to such a page faults into probe_fault (win32.c fault_veh), which
// makes the page accessible again, counts the access (read or write, game or runtime thread, on the written bytes or on
// other bytes of the page) and lets it run again. Host paths that hand guest memory to the kernel or a driver, which
// would fail on such a page instead of faulting, release the pages first: mem_thaw (file reads, imports, pool
// finalize), mem_touch (file writes, imports) and win32.c plat_mem_read; plat_mem_readable counts the probe's pages
// as readable. Diagnostic only: protection changes cost time on every page of every write-back.
// Per page: 0 not protected; PRB_BUSY while a thread changes the page's protection (the others wait for it to end);
// PRB_ON | lo << 12 | (hi - 1), the bytes [lo, hi) of the page the write-backs wrote since it was protected; PRB_OWN,
// a page whose GPU-written bytes are only in a VRAM mirror (vk_memory.c staged mirror, STAGED_WB=fault, below).
#define PRB_CHUNK_SHIFT 28
#define PRB_PER_CHUNK (1u << (PRB_CHUNK_SHIFT - 12))
#define PRB_ON 0x80000000u
#define PRB_BUSY 0x40000000u
#define PRB_OWN 0x20000000u
#define PRB_LOG 32
static uint32_t *volatile prb[RT_ADDRESS_LIMIT >> PRB_CHUNK_SHIFT];
static uint8_t *volatile prb_seen[RT_ADDRESS_LIMIT >> PRB_CHUNK_SHIFT];   // pages that ever faulted
static PlatMutex prb_lock = PLAT_MUTEX_INIT;                            // chunk allocation
volatile uint64_t mem_probe_frame;                                     // vk_memory.c vk_mem_census
// Counters: [0] since the last line, [1] in all. f[write][guest], in[write][guest]: faults, and those on written bytes.
typedef struct { int64_t protected_pages, f[2][2], in[2][2], distinct, rel_calls, rel_pages, readable, own_reads, failed; } PrbAcc;
static PrbAcc prb_acc[2];
typedef struct { uint64_t frame, addr, rip; uint32_t v; int write, guest, kind; } PrbRec;   // kind 0 fault, 1 release
static PrbRec prb_rec[2][PRB_LOG];
static volatile int32_t prb_nrec[2], prb_logged[2];

static void prb_add(int64_t *field, int64_t v) {
    __atomic_add_fetch(field, v, __ATOMIC_RELAXED);
    __atomic_add_fetch((int64_t *)((char *)field + sizeof(PrbAcc)), v, __ATOMIC_RELAXED);   // the same field of [1]
}

static uint32_t *prb_slot(uint64_t a) {
    if (a >= RT_ADDRESS_LIMIT) return NULL;
    uint32_t *c = __atomic_load_n(&prb[a >> PRB_CHUNK_SHIFT], __ATOMIC_ACQUIRE);
    return c ? &c[(a >> 12) & (PRB_PER_CHUNK - 1)] : NULL;
}

// Whether a page of [a, a+n) (inside one chunk of states) is guarded or claimed (freeze_locked).
// Returns: 0 none, 1 only settled PRB_OWN pages, 2 a claimed (PRB_BUSY) or read-probe (PRB_ON) page.
static int prb_held(uint64_t a, uint64_t n) {
    if (a >= RT_ADDRESS_LIMIT) return 0;
    const uint32_t *c = __atomic_load_n(&prb[a >> PRB_CHUNK_SHIFT], __ATOMIC_ACQUIRE);
    if (!c) return 0;
    int own = 0;
    for (uint64_t p = a; p < a + n; p += PAGE) {
        uint32_t v = __atomic_load_n(&c[(p >> 12) & (PRB_PER_CHUNK - 1)], __ATOMIC_ACQUIRE);
        if (!v) continue;
        if (v != PRB_OWN) return 2;
        own = 1;
    }
    return own;
}

// Whether every page of [a, b) (inside one chunk of states) is a settled GPU-owned page (PRB_OWN).
static int prb_all_own(uint64_t a, uint64_t b) {
    if (a >= RT_ADDRESS_LIMIT) return 0;
    const uint32_t *c = __atomic_load_n(&prb[a >> PRB_CHUNK_SHIFT], __ATOMIC_ACQUIRE);
    if (!c) return 0;
    for (uint64_t p = a; p < b; p += PAGE)
        if (__atomic_load_n(&c[(p >> 12) & (PRB_PER_CHUNK - 1)], __ATOMIC_ACQUIRE) != PRB_OWN) return 0;
    return 1;
}

// Claims the page's state: waits out another thread's change, then swaps in PRB_BUSY. Returns the value it replaced.
static uint32_t prb_claim(uint32_t *s) {
    for (unsigned i = 0;; i++) {
        uint32_t v = __atomic_load_n(s, __ATOMIC_ACQUIRE);
        if (v == PRB_BUSY) {
            if (i > 1000) plat_yield();
            else plat_pause();
            continue;
        }
        if (__atomic_compare_exchange_n(s, &v, PRB_BUSY, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) return v;
    }
}

static void prb_record(int kind, uint64_t addr, uint32_t v, int write, int guest, uint64_t rip) {
    int32_t k = __atomic_fetch_add(&prb_nrec[kind], 1, __ATOMIC_RELAXED);
    if (k < PRB_LOG)
        prb_rec[kind][k] = (PrbRec){__atomic_load_n(&mem_probe_frame, __ATOMIC_RELAXED), addr, rip, v, write, guest, kind};
}

// The guarded pages and the frozen regions (frz_lock). A guarded page lies in a frozen region when its guard came after
// the freeze: mem_guard_own, mem_guard_own_range and mem_probe_protect make it PAGE_NOACCESS under frz_lock and mark a
// FRZ_WHOLE region FRZ_HOLES (frz_holes_locked), so the region's thaw queries its read-only runs and leaves the page
// alone instead of making the whole 2 MiB read-write; freeze_locked freezes a region that holds one only as FRZ_HOLES, under
// FRZ_LAZY=1 and with every guarded page settled (owned, not claimed nor read-probed), and refuses it otherwise. Every protection
// change of a guarded page is made under frz_lock, as thaws and freezes make their query and protection changes under
// it, so neither runs between the other's query and protection change:
// - a page the read probe opens goes back to what it would be without the probe (prb_unprotect): read-only in a
//   frozen region, read-write elsewhere;
// - a GPU-owned page opened for its fetch (own_open) thaws its region first: the fetch writes it, and so may the access
//   that faulted, and a frozen region's writes are not looked for (vk_memory.c skips frozen regions in its write-watch
//   queries);
// - mem_probe_copy's read-only window over an owned page is closed again under the lock, after any thaw that ran in it.
// Lock order: a page's claim (prb_claim, PRB_BUSY), then vk_memory.c own_lock (staged_fetch), then frz_lock.
// mem_guard_tryclaim's claim under own_lock never waits. frz_lock is a leaf: a thread that holds it waits for no claim
// and no other lock and touches no guest memory (only system calls on protections and commits), so the fault handler
// (probe_fault, thaw_fault), which takes it on whatever thread faulted, never finds it held by its own thread, and no
// thread that holds it can fault. The guards claim their pages first and take frz_lock only around the protection
// change, never the other way round.

// frz_lock held: the frozen FRZ_WHOLE regions over [a, a+n) become FRZ_HOLES, before a page of them is guarded.
static void frz_holes_locked(uint64_t a, uint64_t n) {
    for (uint64_t r = a >> FRZ_SHIFT; r <= (a + n - 1) >> FRZ_SHIFT && r < (RT_ADDRESS_LIMIT >> FRZ_SHIFT); r++)
        if (frz[r] == FRZ_WHOLE) __atomic_store_n(&frz[r], FRZ_HOLES, __ATOMIC_RELEASE);
}

// The page's protection back to what it would be without the probe: read-only in a frozen region, else read-write.
static void prb_unprotect(uint64_t page) {
    frz_lock_take();
    plat_mem_protect(page, PAGE, mem_frozen(page) ? PLAT_PROT_READ : PLAT_PROT_RW);
    plat_mutex_unlock(&frz_lock);
}

// A claimed GPU-owned page made read-write for its fetch, its region thawed first (above).
static void own_open(uint64_t page) {
    frz_lock_take();
    if (frz[page >> FRZ_SHIFT]) thaw_locked(page >> FRZ_SHIFT, 1, 0);
    plat_mem_protect(page, PAGE, PLAT_PROT_RW);
    plat_mutex_unlock(&frz_lock);
}

#ifdef _WIN32   // the read probe hooks into the Windows fault path only (plat_mem_probe_hooks)
static int probe_fault(uint64_t a, int write, uint64_t rip) {
    uint32_t *s = prb_slot(a);
    if (!s) return 0;
    uint64_t page = a & ~(PAGE - 1);
    uint32_t v = prb_claim(s);
    if (v == PRB_OWN) {   // GPU-owned: the hook fetches its bytes from the mirror and clears the state (mem_guard_clear)
        own_open(page);
        own_hook(page, write, rip, 0);
        return 1;
    }
    if (!(v & PRB_ON)) {   // not the probe's, or another thread made it accessible meanwhile
        __atomic_store_n(s, v, __ATOMIC_RELEASE);
        uint64_t end;
        int st = plat_mem_state(page, page + PAGE, &end);
        return st == PLAT_PROT_RW || (st == PLAT_PROT_READ && !write);
    }
    prb_unprotect(page);
    __atomic_store_n(s, 0, __ATOMIC_RELEASE);
    int guest = kern_cpu() != NULL;
    uint32_t off = (uint32_t)(a & (PAGE - 1)), lo = v >> 12 & 0xfff, hi = (v & 0xfff) + 1;
    prb_add(&prb_acc[0].f[write][guest], 1);
    if (off >= lo && off < hi) prb_add(&prb_acc[0].in[write][guest], 1);
    uint8_t *seen = __atomic_load_n(&prb_seen[a >> PRB_CHUNK_SHIFT], __ATOMIC_ACQUIRE);
    if (seen && !__atomic_exchange_n(&seen[(a >> 12) & (PRB_PER_CHUNK - 1)], 1, __ATOMIC_RELAXED))
        prb_add(&prb_acc[0].distinct, 1);
    prb_record(0, a, v, write, guest, rip);
    return 1;
}
#endif

#ifdef _WIN32   // the read probe hooks into the Windows fault path only (plat_mem_probe_hooks)
static int probe_marked(uint64_t a, uint64_t n) {
    for (uint64_t p = a & ~(PAGE - 1); p < a + n; p += PAGE) {
        uint32_t *s = prb_slot(p);
        if (!s || !__atomic_load_n(s, __ATOMIC_ACQUIRE)) return 0;
    }
    prb_add(&prb_acc[0].readable, 1);
    return 1;
}
#endif

// counted: a host path that hands the range to the kernel or a driver (logged with its caller); 0: the probe's own
// write-back about to write the pages (staged_wb_done), which is not an access to count.
static void prb_release(uint64_t a, uint64_t n, uintptr_t caller, int counted) {
    if (!n) return;
    int pages = 0;
    for (uint64_t p = a & ~(PAGE - 1); p < a + n; p += PAGE) {
        uint32_t *s = prb_slot(p);
        if (!s || !__atomic_load_n(s, __ATOMIC_ACQUIRE)) continue;
        uint32_t v = prb_claim(s);
        if (v == PRB_OWN) {   // fetched (counted by the hook), cleared there
            own_open(p);
            own_hook(p, 0, caller, 1);
            continue;
        }
        if (v & PRB_ON) prb_unprotect(p), pages++;
        __atomic_store_n(s, 0, __ATOMIC_RELEASE);
        if (counted && (v & PRB_ON) && pages == 1) prb_record(1, p, v, 0, kern_cpu() != NULL, caller);
    }
    if (counted && pages) prb_add(&prb_acc[0].rel_calls, 1), prb_add(&prb_acc[0].rel_pages, pages);
}

#ifdef _WIN32
static void probe_release(uint64_t a, uint64_t n, uintptr_t caller) { prb_release(a, n, caller, 1); }

static void probe_atexit(void) { mem_probe_log(__atomic_load_n(&mem_probe_frame, __ATOMIC_RELAXED), 1); }
#endif

int mem_probe_on(void) {
    if (!prb_mode) {
        int on = 0;
#ifdef _WIN32
        const char *e = cfg_get("STAGED_READ_PROBE");
        on = e && *e && strcmp(e, "0");
        if (on) {
            plat_mem_probe_hooks(probe_fault, probe_marked, probe_release);
            atexit(probe_atexit);   // the totals: vk_mem_shutdown does not run when the game exits on its own
            rt_log("mem: read probe: pages of staged write-backs are made PAGE_NOACCESS after the fence, and each first "
                   "access is counted (STAGED_READ_PROBE)");
        }
#endif
        prb_mode = on ? 1 : -1;
    }
    return prb_mode;
}

void mem_probe_release(uint64_t a, uint64_t n) {
    if (prb_mode > 0) prb_release(a, n, 0, 0);
}

static void prb_chunk(uint64_t p) {   // the page's chunk of states exists
    uint64_t ci = p >> PRB_CHUNK_SHIFT;
    if (__atomic_load_n(&prb[ci], __ATOMIC_ACQUIRE)) return;
    plat_mutex_lock(&prb_lock);
    if (!prb[ci]) {
        uint8_t *seen = calloc(PRB_PER_CHUNK, 1);
        uint32_t *c = calloc(PRB_PER_CHUNK, sizeof *c);
        if (!c || !seen) rt_fatal("memory: out of memory for the page guards");
        __atomic_store_n(&prb_seen[ci], seen, __ATOMIC_RELEASE);
        __atomic_store_n(&prb[ci], c, __ATOMIC_RELEASE);
    }
    plat_mutex_unlock(&prb_lock);
}

void mem_probe_protect(uint64_t a, uint64_t n) {
    if (prb_mode <= 0 || !n || a + n > RT_ADDRESS_LIMIT) return;
    for (uint64_t p = a & ~(PAGE - 1); p < a + n; p += PAGE) {
        prb_chunk(p);
        uint32_t lo = (uint32_t)((a > p ? a : p) - p), hi = (uint32_t)((a + n < p + PAGE ? a + n : p + PAGE) - p);
        uint32_t *s = prb_slot(p), v = prb_claim(s);
        if (v & PRB_ON) {
            uint32_t ol = v >> 12 & 0xfff, oh = (v & 0xfff) + 1;
            if (ol < lo) lo = ol;
            if (oh > hi) hi = oh;
        }
        // Protected every time, also a page marked already: a thread that made it accessible may have raced the mark.
        frz_lock_take();
        frz_holes_locked(p, PAGE);
        int ok = plat_mem_protect(p, PAGE, PLAT_PROT_NONE);
        plat_mutex_unlock(&frz_lock);
        if (!ok) prb_add(&prb_acc[0].failed, 1);
        static int checked;   // once: the page really is inaccessible now (a probe that never faults proves nothing else)
        if (!checked) {
            uint64_t end;
            checked = 1;
            rt_log("mem: read probe: the first protected page %#llx has state %d (%d: no access)", (unsigned long long)p,
                   plat_mem_state(p, p + PAGE, &end), PLAT_PROT_NONE);
        }
        if (!(v & PRB_ON)) prb_add(&prb_acc[0].protected_pages, 1);
        __atomic_store_n(s, PRB_ON | lo << 12 | (hi - 1), __ATOMIC_RELEASE);
    }
}

// A runtime read that should not lift the probe (vk_memory.c staged_upload's copy of re-sent pages): consecutive
// unguarded pages (and whole chunks with no guards) are copied in one memcpy; each guarded page is opened, copied and
// protected again, the other threads waiting meanwhile. Counted apart from the faults.
void mem_probe_copy(void *dst, uint64_t src, uint64_t n) {
    uint8_t *d = dst;
    uint64_t end = src + n;
    for (uint64_t a = src; a < end;) {
        uint64_t ci = a >> PRB_CHUNK_SHIFT;
        uint64_t cend = a < RT_ADDRESS_LIMIT ? ((ci + 1) << PRB_CHUNK_SHIFT) : end;
        if (cend > end) cend = end;
        uint32_t *c = a < RT_ADDRESS_LIMIT ? __atomic_load_n(&prb[ci], __ATOMIC_ACQUIRE) : NULL;
        if (!c) {
            memcpy(d, (const void *)(uintptr_t)a, cend - a);
            d += cend - a, a = cend;
            continue;
        }
        uint64_t run = a;
        while (a < cend) {
            uint64_t p = a & ~(PAGE - 1), e = p + PAGE < cend ? p + PAGE : cend;
            if (__atomic_load_n(&c[(p >> 12) & (PRB_PER_CHUNK - 1)], __ATOMIC_ACQUIRE)) break;
            a = e;
        }
        if (a > run) {
            memcpy(d, (const void *)(uintptr_t)run, a - run);
            d += a - run;
            continue;
        }
        uint64_t p = a & ~(PAGE - 1), e = p + PAGE < cend ? p + PAGE : cend;
        uint32_t *s = &c[(p >> 12) & (PRB_PER_CHUNK - 1)];
        uint32_t v = prb_claim(s);
        int g = (v & PRB_ON) || v == PRB_OWN;
        if (g) {
            frz_lock_take();
            plat_mem_protect(p, PAGE, PLAT_PROT_READ);
            plat_mutex_unlock(&frz_lock);
            prb_add(&prb_acc[0].own_reads, 1);
        }
        memcpy(d, (const void *)(uintptr_t)a, e - a);
        if (g) {   // under frz_lock: a thaw that ran meanwhile may have made the page read-write (above)
            frz_lock_take();
            plat_mem_protect(p, PAGE, PLAT_PROT_NONE);
            plat_mutex_unlock(&frz_lock);
        }
        __atomic_store_n(s, v, __ATOMIC_RELEASE);
        d += e - a, a = e;
    }
}

// ---- GPU-owned pages (vk_memory.c staged mirror, STAGED_WB=fault)
// The same page states and fault path as the read probe: an owned page is PAGE_NOACCESS, and its first access (or a
// kernel-path release) calls the hook with the page made read-write and its state PRB_BUSY; the hook copies the
// GPU's bytes in and calls mem_guard_clear. The callers keep their own lock around the state changes of a page that
// pair with their range lists (vk_memory.c own_lock).
static void guard_hooks(void) {
#ifdef _WIN32
    static int done;
    if (!done) done = 1, plat_mem_probe_hooks(probe_fault, probe_marked, probe_release);
#endif
}

void mem_guard_hook(int (*fetch)(uint64_t page, int write, uint64_t rip, int kernel)) {
    own_hook = fetch;
    guard_hooks();
}

int mem_guard_state(uint64_t a) {
    uint32_t *s = prb_slot(a);
    uint32_t v = s ? __atomic_load_n(s, __ATOMIC_ACQUIRE) : 0;
    return v == PRB_OWN ? 1 : v == PRB_BUSY ? 2 : 0;
}

int mem_guard_tryclaim(uint64_t p) {
    uint32_t *s = prb_slot(p), v = PRB_OWN;
    if (!s || !__atomic_compare_exchange_n(s, &v, PRB_BUSY, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) return 0;
    own_open(p);
    return 1;
}

void mem_guard_clear(uint64_t p) {
    uint32_t *s = prb_slot(p);
    if (s) __atomic_store_n(s, 0, __ATOMIC_RELEASE);
}

int mem_guard_own(uint64_t p) {
    prb_chunk(p);
    uint32_t *s = prb_slot(p), v = prb_claim(s);
    int made = 0;
    if (!v) {
        frz_lock_take();
        frz_holes_locked(p, PAGE);
        made = plat_mem_protect(p, PAGE, PLAT_PROT_NONE);
        plat_mutex_unlock(&frz_lock);
        v = made ? PRB_OWN : 0;
    }
    __atomic_store_n(s, v, __ATOMIC_RELEASE);
    return made;
}

// mem_guard_own over the pages of [a, a+n), with one protection change for each run of pages that were open: the first
// GPU writes into a new Surf Hills layer's terrain arena made about 6,000 pages owned within a few fences, and with one
// VirtualProtect a page vk_memory.c own_take took up to about 120 ms at one of them. The run's pages stay claimed
// during the call, so a thread that faults on one waits for it as for one page. Returns the pages made owned; *failed counts the pages left open because the
// protection failed.
int mem_guard_own_range(uint64_t a, uint64_t n, int *failed) {
    int made = 0;
    *failed = 0;
    if (!n || a >= RT_ADDRESS_LIMIT || n > RT_ADDRESS_LIMIT - a) return 0;
    uint64_t r0 = 0, r1 = 0;   // the run of claimed open pages
    for (uint64_t p = a & ~(PAGE - 1), end = a + n;; p += PAGE) {
        uint32_t *s = NULL, v = 1;
        if (p < end) {
            prb_chunk(p);
            s = prb_slot(p);
            v = prb_claim(s);
        }
        if (!v && r1 == p) {
            r1 += PAGE;
            continue;
        }
        if (r1 > r0) {   // the run ends here: protect it and publish its pages' states
            frz_lock_take();
            frz_holes_locked(r0, r1 - r0);
            int ok = plat_mem_protect(r0, r1 - r0, PLAT_PROT_NONE);
            plat_mutex_unlock(&frz_lock);
            for (uint64_t q = r0; q < r1; q += PAGE) __atomic_store_n(prb_slot(q), ok ? PRB_OWN : 0, __ATOMIC_RELEASE);
            int k = (int)((r1 - r0) / PAGE);
            if (ok) made += k;
            else *failed += k;
        }
        if (p >= end) return made;
        if (!v) r0 = p, r1 = p + PAGE;   // a new run
        else {
            __atomic_store_n(s, v, __ATOMIC_RELEASE);   // owned already, or the probe's: as it was
            r0 = r1 = 0;
        }
    }
}

// Only the owned pages nobody has claimed: a thread that faulted on one has claimed it and may be waiting for the lock
// the caller holds (vk_memory.c staged_forget holds own_lock, which staged_fetch takes), so waiting for the claim to
// end here could block both for good. That thread finds the pool gone and opens the page itself; a page that
// mem_probe_copy held stays owned until its next access, which finds no pool either.
int mem_guard_drop(uint64_t a, uint64_t n, int *claimed) {
    int opened = 0;
    *claimed = 0;
    if (!n || a >= RT_ADDRESS_LIMIT || n > RT_ADDRESS_LIMIT - a) return 0;
    for (uint64_t p = a & ~(PAGE - 1); p < a + n; p += PAGE) {
        uint32_t *s = prb_slot(p), v = PRB_OWN;
        if (!s || !__atomic_compare_exchange_n(s, &v, PRB_BUSY, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
            if (v == PRB_BUSY) ++*claimed;
            continue;
        }
        prb_unprotect(p);
        __atomic_store_n(s, 0, __ATOMIC_RELEASE);
        opened++;
    }
    return opened;
}

// One line of counts since the last (final: the totals instead), then the first PRB_LOG faults and kernel-path
// releases not logged yet, with the host rip (exe offset: look it up in the build's map, a lifted function's name is
// its guest address) or the caller of the release.
void mem_probe_log(uint64_t frame, int final) {
    if (prb_mode <= 0) return;
    PrbAcc a;
    PrbAcc *src = &prb_acc[final ? 1 : 0];
    int64_t *d = (int64_t *)&a, *s = (int64_t *)src;
    for (size_t i = 0; i < sizeof a / sizeof(int64_t); i++) d[i] = final ? __atomic_load_n(&s[i], __ATOMIC_RELAXED) : plat_xchg64(&s[i], 0);
    rt_log("mem: read probe %s %llu: pages protected %lld; faults: game threads read %lld (%lld on written bytes), "
           "write %lld (%lld), runtime threads read %lld (%lld), write %lld (%lld); distinct pages that faulted %lld; "
           "kernel-path releases %lld calls (%lld pages); readable checks answered %lld; runtime copies kept protected %lld; "
           "protection failures %lld",
           final ? "totals at exit, frame" : "frame", (unsigned long long)frame, (long long)a.protected_pages,
           (long long)a.f[0][1], (long long)a.in[0][1], (long long)a.f[1][1], (long long)a.in[1][1],
           (long long)a.f[0][0], (long long)a.in[0][0], (long long)a.f[1][0], (long long)a.in[1][0],
           (long long)a.distinct, (long long)a.rel_calls, (long long)a.rel_pages, (long long)a.readable,
           (long long)a.own_reads, (long long)a.failed);
    uintptr_t base = plat_exe_base();
    for (int kind = 0; kind < 2; kind++) {
        int32_t n = __atomic_load_n(&prb_nrec[kind], __ATOMIC_RELAXED);
        if (n > PRB_LOG) n = PRB_LOG;
        for (int32_t i = prb_logged[kind]; i < n; i++) {
            const PrbRec *r = &prb_rec[kind][i];
            uint32_t lo = r->v >> 12 & 0xfff, hi = (r->v & 0xfff) + 1, off = (uint32_t)(r->addr & (PAGE - 1));
            rt_log("mem: read probe %s %d: frame %llu, %s %#llx (page bytes %#x..%#x written, %s), %s thread, %s exe+%#llx",
                   kind ? "kernel-path release" : "fault", i, (unsigned long long)r->frame,
                   kind ? "page" : r->write ? "write" : "read", (unsigned long long)r->addr, lo, hi,
                   kind ? "-" : off >= lo && off < hi ? "on them" : "beside them", r->guest ? "game" : "runtime",
                   kind ? "caller" : "rip", (unsigned long long)(r->rip >= base ? r->rip - base : r->rip));
        }
        prb_logged[kind] = n;
    }
}

void mem_freeze_stats(uint64_t *frozen, uint64_t *freezes, uint64_t *fault_thaws, uint64_t *other_thaws) {
    *frozen = (uint64_t)__atomic_load_n(&nfrz, __ATOMIC_RELAXED);
    *freezes = (uint64_t)plat_xchg64(&frz_count[0], 0);
    *fault_thaws = (uint64_t)plat_xchg64(&frz_count[1], 0);
    *other_thaws = (uint64_t)plat_xchg64(&frz_count[2], 0) + (uint64_t)plat_xchg64(&frz_count[3], 0);
}

void mem_freeze_refusals(uint64_t out[MEM_FRZ_NO_N]) {
    for (int i = 0; i < MEM_FRZ_NO_N; i++) out[i] = (uint64_t)plat_xchg64(&frz_refused[i], 0);
}

// Called before (post == 0) and after (post == 1) fault_veh or lazy_fill commits a lazy-heap chunk [a, a+n).
// With FRZ_LAZY, a frozen FRZ_HOLES region may contain reserved holes: thawing before the commit prevents
// read-write pages from appearing inside a frozen region, and the post check (paired with frz_active's SEQ_CST store
// in mem_freeze) catches a concurrent freeze_locked that scanned the hole before the commit landed.
static void lazy_commit_thaw(uint64_t a, uint64_t n, int post) {
    if (!n || a >= RT_ADDRESS_LIMIT) return;
    if (post) __atomic_thread_fence(__ATOMIC_SEQ_CST);
    uint64_t r0 = a >> FRZ_SHIFT;
    uint64_t r1 = (a + n - 1 < RT_ADDRESS_LIMIT ? a + n - 1 : RT_ADDRESS_LIMIT - 1) >> FRZ_SHIFT;
    int need = post && __atomic_load_n(&frz_active, __ATOMIC_ACQUIRE) != 0;
    for (uint64_t r = r0; !need && r <= r1; r++)
        if (__atomic_load_n(&frz[r], __ATOMIC_ACQUIRE)) need = 1;
    if (!need) return;
    frz_lock_take();
    thaw_range_locked(a, n, 1);
    plat_mutex_unlock(&frz_lock);
}

// The first write into a frozen region thaws it and retries. A fault in a region another thread thawed meanwhile
// retries too; any other fault goes on to the crash handler.
// The platform's write-fault hook (plat_mem_fault_hook): 1 retries the write.
static int thaw_fault(uint64_t a) {
    if (a >= RT_ADDRESS_LIMIT || !watched(a, 1)) return 0;
#ifdef __PROSPERO__
    // A PS5 signal handler cannot enter the TLS-backed lock or operation profilers.
    ps5_fault_mutex_lock(&frz_lock);
#else
    int op = plat_op_begin(PLAT_OP_FAULT_THAW, a & ~(FRZ_SIZE - 1), FRZ_SIZE);
    frz_lock_take();
#endif
    int was = frz[a >> FRZ_SHIFT];
    thaw_locked(a >> FRZ_SHIFT, 1, 0);
#ifdef __PROSPERO__
    ps5_fault_mutex_unlock(&frz_lock);
#else
    plat_mutex_unlock(&frz_lock);
    plat_op_end(op, 0);
#endif
    if (was == FRZ_WHOLE || was == FRZ_HOLES) return 1;
    uint64_t end;
    return plat_mem_state(a & ~(PAGE - 1), (a & ~(PAGE - 1)) + PAGE, &end) == PLAT_PROT_RW;
}

// Counts commits and decommits (mem_map_generation): the NVN capture (the runtime's capture host for gfx/cap) walks the page states only after one.
static volatile uint64_t map_gen;
uint64_t mem_map_generation(void) { return __atomic_load_n(&map_gen, __ATOMIC_ACQUIRE); }

// Mapping changes thaw the regions they touch and run under frz_lock, so no freeze sees them half done.
static void commit(uint64_t a, uint64_t n, const char *what) {
    map_changing(a, n);
    frz_lock_take();
    thaw_range_locked(a, n, 3);
    __atomic_add_fetch(&map_gen, 1, __ATOMIC_RELEASE);
    int ok = !n || plat_mem_commit(a, n);
    plat_mutex_unlock(&frz_lock);
    if (!ok) rt_fatal("memory: commit %s %#llx+%#llx failed", what, (unsigned long long)a, (unsigned long long)n);
}

static void decommit(uint64_t a, uint64_t n, const char *what) {
    map_changing(a, n);
    if (thaw_hook && never_frozen(a, n)) thaw_hook(a, n);   // sealed pages become ordinary ones before they go
    frz_lock_take();
    thaw_range_locked(a, n, 3);
    __atomic_add_fetch(&map_gen, 1, __ATOMIC_RELEASE);
    int ok = !n || plat_mem_decommit(a, n);
    if (ok && soft_watch) plat_mark_discard(a, n);
    plat_mutex_unlock(&frz_lock);
    if (!ok) rt_fatal("memory: decommit %s %#llx+%#llx failed", what, (unsigned long long)a, (unsigned long long)n);
    void (*fn)(uint64_t, uint64_t) = __atomic_load_n(&decommit_hook, __ATOMIC_ACQUIRE);
    if (n && fn) fn(a, n);
}

static void protect(uint64_t a, uint64_t n, int prot, const char *what) {
    map_changing(a, n);
    frz_lock_take();
    thaw_range_locked(a, n, 3);
    int ok = !n || plat_mem_protect(a, n, prot);
    plat_mutex_unlock(&frz_lock);
    if (!ok) rt_fatal("memory: protect %s %#llx+%#llx failed", what, (unsigned long long)a, (unsigned long long)n);
}

// The process is re-run when a region is taken: Windows places DLLs, heaps and thread stacks at random addresses,
// and a fresh process gets a fresh layout.
static void reexec_or_fail(const char *what) {
    const char *e = cfg_get("REEXEC");
    int n = e ? atoi(e) : 0;
    if (n >= REEXEC_LIMIT) rt_fatal("memory: %s is not free after %d attempts", what, n);
    char var[128], buf[16];
    snprintf(var, sizeof var, "%sREEXEC", plat_config.env_prefix ? plat_config.env_prefix : "");
    snprintf(buf, sizeof buf, "%d", n + 1);
    plat_setenv(var, buf);
    plat_reexec();
}

void mem_init(void) {
    if (L.pool) return;
#ifdef __PROSPERO__
#if !defined(RT_SOFT_WATCH_MARKS) || RT_MEM_BASE != 0
    rt_fatal("memory: PS5 HOS requires a zero-based lift with soft-watch marks");
#endif
    const char *why;
    if (!plat_win_init(&why)) rt_fatal("memory: cannot initialize the PS5 window: %s", why);
    plat_gpu_mark_init(cfg_bool("MARK_BITMAP"));
    rt_log("mem: software marks, GPU page bitmap %s", plat_gpu_mark_bitmap ? "on" : "off");
#endif
#ifndef __PROSPERO__
    const char *mode = cfg_value("WRITE_WATCH");
    const char *profile = getenv("CG_CORE_SUBMIT_PROFILE");
    profile_watch = profile && atoi(profile);
    const int os_watch = plat_mem_has_write_watch();
    int want_soft = 0;
    if (mode && !strcmp(mode, "soft")) want_soft = 1;
    else if (!mode || !strcmp(mode, "auto")) {
#ifdef _WIN32
        want_soft = 1;
#elif defined(__linux__)
        want_soft = !os_watch;
#endif
    }
#if defined(RT_SOFT_WATCH_MARKS) && defined(RT_HOST_STORES_MARKED) && RT_MEM_BASE == 0
    if (plat_win_dirty_table_bytes != (RT_ADDRESS_LIMIT >> 12)) rt_fatal("memory: wrong dirty table size");
    plat_mark_host_enable(RT_ADDRESS_LIMIT);
    plat_gpu_mark_init(cfg_bool("MARK_BITMAP"));
    rt_log("mem: GPU page bitmap %s", plat_gpu_mark_bitmap ? "on" : "off");
    // The low heap and stacks can be handed to native libraries. Private NVN physical allocations in the alias
    // reservation have lifted and instrumented HOS writers. Capture/replay retains its independent OS consumer.
    soft_watch = want_soft && !cfg_get("CAPTURE") && !getenv("MEM_AT");
    if (soft_watch && os_watch && cfg_get("WATCH_VERIFY_FRAME"))
        verify_frame = strtoull(cfg_get("WATCH_VERIFY_FRAME"), NULL, 0);
#else
    if (want_soft && (cfg_is_set("WRITE_WATCH") || !os_watch))
        rt_log("mem: software marks unavailable in this build, using OS write watch");
#endif
    rt_log("mem: write tracking: %s",
           soft_watch ? (verify_frame ? "software with OS audit" : "software")
                      : (os_watch ? "OS" : "OS (unavailable)"));
#endif
    const char *ran = cfg_get("REEXEC");
    if (ran && *ran && atoi(ran)) rt_log("mem: re-ran the process %d time%s for a free address space", atoi(ran),
                                          atoi(ran) == 1 ? "" : "s");
    // Fixed window: modules, kernel region, host-function addresses. The window's ends come from rt_layout, never from
    // layout.h's MOD_<NAME>_BASE/_SIZE: modules.c is generated for the machine the game is installed on, while this
    // library is compiled ahead of it (tools/ci/stub does it without a dump), so a compile-time base would reserve the
    // space of a layout the process does not have. rt_layout is in layout order, base ascending (tools/build_game.py
    // module_glue), so its first entry is the window's bottom and its last the window's top.
    mods_lo = rt_layout[0].base;
    mods_hi = align_up(rt_layout[rt_layout_count - 1].base + rt_layout[rt_layout_count - 1].size, 0x10000);
    if (mods_hi > RT_KERNEL_BASE) rt_fatal("memory: modules end at %#llx, inside the kernel region",
                                           (unsigned long long)mods_hi);
    if (!reserve_at(mods_lo, mods_hi - mods_lo, 0)) reexec_or_fail("the module window");
    if (!reserve_at(RT_KERNEL_BASE, RT_KERNEL_SIZE, 0)) reexec_or_fail("the kernel region");
    if (!reserve_at(RT_HOSTFN_BASE, RT_HOSTFN_SIZE, 0)) reexec_or_fail("the host-function window");

    // Stack and heap block, then the alias region above it, both searched below the module window.
    uint64_t low = 0, alias = 0, asize = ALIAS_SIZE;
    // MEM_AT=<low>,<alias>,<alias size>: exactly there (a capture replay sets it from the capture, whose guest
    // pointers need the recorded layout)
    const char *fixed = getenv("MEM_AT");
    unsigned long long al = 0, aa = 0, as = 0;
    if (fixed && *fixed) {
        if (sscanf(fixed, "%llx,%llx,%llx", &al, &aa, &as) != 3) rt_fatal("memory: MEM_AT=%s: not <low>,<alias>,<size>", fixed);
        // (the system's own mappings move with each process on macOS: a fresh one may find the ranges free)
        int low_ok = reserve_at(al, LOW_SIZE, 1), alias_ok = low_ok && reserve_at(aa, as, !soft_watch || verify_frame);
        if (!low_ok || !alias_ok) {
            rt_log("mem: MEM_AT: the %s range %#llx + %#llx is not free", low_ok ? "alias" : "low",
                   low_ok ? aa : al, (unsigned long long)(low_ok ? as : LOW_SIZE));
            reexec_or_fail("MEM_AT's ranges (the capture's layout)");
        }
        low = al, alias = aa, asize = as;
        alias_page_count = asize / PAGE;
    } else {
#ifdef __APPLE__
    // The block first, in a hole below 63 GiB, else above the host-function window; then the alias region above the
    // host-function window. plat_mem_reserve_in walks the region list and skips whatever the system and libmalloc
    // already hold there, and a fresh process (reexec_or_fail) gets a fresh layout when this one's holes are too small.
    if (!plat_mem_reserve_in(LOW_SEARCH_FROM, LOW_HOLES_END, LOW_SIZE, GiB, 1, &low) &&
        !plat_mem_reserve_in(RT_HOSTFN_BASE + RT_HOSTFN_SIZE, RT_ADDRESS_LIMIT, LOW_SIZE, GiB, 1, &low))
        reexec_or_fail("a 13 GiB stack and heap block below 63 GiB or above the modules");
    // From the whole room above the host-function window down, in GiB steps.
    uint64_t room = (RT_ADDRESS_LIMIT - align_up(RT_HOSTFN_BASE + RT_HOSTFN_SIZE, ALIAS_ALIGN)) & ~(uint64_t)(ALIAS_ALIGN - 1);
    asize = 0;
    for (uint64_t s = room < ALIAS_SIZE ? room : ALIAS_SIZE; s >= ALIAS_MIN && !asize; s = (s - 1) & ~(GiB - 1))
        if (plat_mem_reserve_in(RT_HOSTFN_BASE + RT_HOSTFN_SIZE, RT_ADDRESS_LIMIT, s, ALIAS_ALIGN,
                                !soft_watch || verify_frame, &alias)) asize = s;
    if (!asize) reexec_or_fail("a 10 GiB alias region above the modules");
    if (asize != (room < ALIAS_SIZE ? room : ALIAS_SIZE))
        rt_log("mem: alias region %llu MiB: the holes above the modules hold no %llu MiB one",
               (unsigned long long)(asize >> 20), (unsigned long long)((room < ALIAS_SIZE ? room : ALIAS_SIZE) >> 20));
    alias_page_count = asize / PAGE;
#else
    for (uint64_t at = LOW_SEARCH_FROM; at + LOW_SIZE <= mods_lo && !low; at += GiB)
        if (reserve_at(at, LOW_SIZE, 1)) low = at;
    if (!low) reexec_or_fail("a 6 GiB stack and heap block below 2^39");
    for (uint64_t at = align_up(low + LOW_SIZE, ALIAS_ALIGN); at + ALIAS_SIZE <= mods_lo && !alias; at += ALIAS_ALIGN)
        if (reserve_at(at, ALIAS_SIZE, !soft_watch || verify_frame)) alias = at;
    if (!alias) reexec_or_fail("a 64 GiB alias region below 2^39");
#endif
    }

    plat_mem_fault_hook(thaw_fault);   // before the crash handler
    plat_mem_lazy_commit_hook(lazy_commit_thaw);
    alias_pages = calloc(alias_page_count, 1);
    if (!alias_pages) rt_fatal("memory: cannot allocate the alias page map");
    // The settings file was read before mem_init (hos_main, so that --set overrides it); cfg_init is a no-op then, and
    // reads it here for a caller that did not. The pool size below depends on APP_POOL and on the resolution settings
    // (resolution.c decides them once, on this first call).
    cfg_init();
#if defined(__APPLE__) || defined(__linux__)
    const char *discard = cfg_get("MEM_DISCARD"), *minimum = cfg_get("MEM_DISCARD_MIN");
    // On by default on macOS (measured: ~0.6 GB less footprint in Orbitals' ship transition). Linux needs MEM_DISCARD=1:
    // MADV_DONTNEED drops the PTEs that a userfaultfd/soft-dirty write watch relies on, unmeasured there.
#ifdef __APPLE__
    if (!discard || strcmp(discard, "0")) {
#else
    if (discard && !strcmp(discard, "1")) {
#endif
        discard_min = 1ull << 20;
        if (minimum && *minimum >= '0' && *minimum <= '9') {
            char *end;
            uint64_t value = strtoull(minimum, &end, 0);
            if (!*end && value) discard_min = value;
        }
    }
#endif
    const char *pool = cfg_get("APP_POOL");
    L = (RtGuestLayout){
        .aslr = {low, RT_ADDRESS_LIMIT - low},
        .stack = {low + STACK_OFF, STACK_SIZE},
        .heap = {low + HEAP_OFF, HEAP_CAP},
        .alias = {alias, asize},
        .kernel = {RT_KERNEL_BASE, RT_KERNEL_SIZE},
        .hostfn = {RT_HOSTFN_BASE, RT_HOSTFN_SIZE},
        .pool = pool ? strtoull(pool, NULL, 0) : hos_app_pool(),
    };
    if (!L.pool) rt_fatal("memory: APP_POOL is 0");
}

const RtGuestLayout *mem_layout(void) { return &L; }

// ---- commit report (MEM_REPORT=N, and once at exit from perf_summary_flush in perf.c)
// Says where the process's commit goes: one plat_mem_walk, each committed run added to the bucket of the address range
// it starts in. The bounds are the ones mem_init set (L, mods_lo, mods_hi never change afterwards), so no lock is
// taken; the walk itself takes none either, so a game thread holding frz_lock or lock cannot block it.
enum { B_LOW, B_ALIAS, B_MODS, B_KERNEL, B_PRIVATE, B_MAPPED, B_IMAGE, B_N };
static void report_run(uint64_t base, uint64_t size, int kind, void *arg) {
    uint64_t *sum = arg;
    int b = kind == 2 ? B_IMAGE : kind == 1 ? B_MAPPED
          : base >= L.aslr.base && base - L.aslr.base < LOW_SIZE ? B_LOW
          : base >= L.alias.base && base - L.alias.base < L.alias.size ? B_ALIAS
          : base >= mods_lo && base < mods_hi ? B_MODS
          : base >= L.kernel.base && base - L.kernel.base < L.kernel.size ? B_KERNEL : B_PRIVATE;
    sum[b] += size;
}

// The GPU side (vk_memory.c) overrides this; builds without the Vulkan back end add nothing.
__attribute__((weak)) void vk_mem_gpu_summary(char *out, size_t n) { if (n) *out = 0; }

void mem_commit_report(const char *when) {
    if (!L.pool) return;
    uint64_t s[B_N] = {0};
    plat_mem_walk(report_run, s);
    // How much of the committed heap+stack the game has touched: the same range the B_LOW bucket counts.
    uint64_t resident = plat_mem_resident(L.aslr.base, LOW_SIZE);
    double proc, used, limit, M = 1048576.0;
    plat_commit_info(&proc, &used, &limit);
    char gpu[256];
    vk_mem_gpu_summary(gpu, sizeof gpu);
#ifdef _WIN32
    if (heap_lazy()) rt_log("mem: lazy heap: %llu commit faults so far", (unsigned long long)plat_mem_lazy_faults());
#endif
    rt_log("mem: commit %s: guest heap+stack %.0f MiB, alias %.0f, modules %.0f, kernel %.0f, other private %.0f, mapped "
           "%.0f, image %.0f; process commit %.0f MiB (limit %.0f), guest heap+stack resident %.0f MiB%s", when, s[B_LOW] / M,
           s[B_ALIAS] / M, s[B_MODS] / M, s[B_KERNEL] / M, s[B_PRIVATE] / M, s[B_MAPPED] / M, s[B_IMAGE] / M, proc, limit,
           resident / M, gpu);
}

static int software_range(uint64_t addr, uint64_t size) {
#ifdef __PROSPERO__
    return addr >= plat_win_base() && addr < plat_win_limit() && size <= plat_win_limit() - addr;
#else
    return soft_watch && addr >= L.alias.base && size <= L.alias.size && addr - L.alias.base <= L.alias.size - size;
#endif
}

uint64_t mem_take_marks(uint64_t addr, uint64_t size, uint64_t *pages, uint64_t max, int reset) {
#ifdef __PROSPERO__
    return plat_win_written(addr, size, pages, max, reset ? 0 : PLAT_WIN_PEEK);
#else
    return software_range(addr, size) ? plat_mark_collect(addr, size, pages, max, reset) : plat_mem_written(addr, size, pages, max, reset);
#endif
}

// Called under the core submit lock after present.
void mem_watch_present(void) {
    if (!verify_frame && !profile_watch) return;
    if (profile_watch && watch_frame % 120 == 0) {
        rt_log("mem: watch totals 120 frames to %llu: OS %llu calls %llu bytes, software %llu calls %llu bytes",
               (unsigned long long)watch_frame, (unsigned long long)scan_calls[0], (unsigned long long)scan_bytes[0],
               (unsigned long long)scan_calls[1], (unsigned long long)scan_bytes[1]);
        memset(scan_calls, 0, sizeof scan_calls);
        memset(scan_bytes, 0, sizeof scan_bytes);
    }
    if ((verify_frame && watch_frame >= verify_frame && watch_frame - verify_frame < 16) || audit_missed) {
        rt_log("mem: watch audit frame %llu: %llu pools, %llu OS pages, %llu missed, %llu boundary, %llu errors, %llu fallback ranges",
               (unsigned long long)watch_frame, (unsigned long long)audit_pools, (unsigned long long)audit_pages,
               (unsigned long long)audit_missed, (unsigned long long)audit_boundary, (unsigned long long)audit_errors, (unsigned long long)audit_os);
    }
    if ((verify_frame && watch_frame >= verify_frame && watch_frame - verify_frame <= 16) || audit_late || audit_pending_n)
        rt_log("mem: watch reconciliation frame %llu: %llu late marks, %llu pending",
               (unsigned long long)watch_frame, (unsigned long long)audit_late, (unsigned long long)audit_pending_n);
    audit_late = 0;
    audit_pools = audit_pages = audit_missed = audit_boundary = audit_errors = audit_os = 0;
    watch_frame++;
}

static int page_order(const void *a, const void *b) {
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

// A range inside one watched reservation (stack and heap block, or alias region) only.
static uint64_t written_pages(uint64_t addr, uint64_t size, uint64_t *pages, uint64_t max, int reset) {
    if (!max || !size) return 0;
    if (!watched(addr, size) && !software_range(addr, size)) return UINT64_MAX;
    uint64_t ph = perf_ph_begin();   // TRACE=perf: a part of the replay (perf.c ph_frame)
    static _Thread_local uint64_t *ref;
    static _Thread_local uint64_t cap;
    int software = software_range(addr, size);
    if (profile_watch && reset) { scan_calls[software]++; scan_bytes[software] += size; }
    int audit = verify_frame && reset && watch_frame >= verify_frame && watch_frame - verify_frame < 16;
    int prime = verify_frame && reset && watch_frame + 1 == verify_frame;
    if ((audit || prime) && !software) {
        if (audit) audit_os++;
        audit = prime = 0;
    }
    uint64_t nref = 0;
    if (audit || prime) {
        if (cap < max) {
            uint64_t *grown = realloc(ref, max * sizeof *ref);
            if (!grown) rt_fatal("memory: write-watch audit allocation failed");
            ref = grown, cap = max;
        }
        nref = plat_mem_written(addr, size, ref, max, 1);
    }
    uint64_t n = mem_take_marks(addr, size, pages, max, reset);
    if (reset && software && audit_pending_n && n <= max) {
        uint64_t actual = n;
        for (uint64_t i = 0; i < audit_pending_n;) {
            uint64_t page = audit_pending[i];
            if (page < (addr & ~(PAGE - 1)) || page >= addr + size) { i++; continue; }
            if (bsearch(&page, pages, actual, sizeof *pages, page_order)) audit_late++;
            else {
                if (!audit_missed) rt_log("mem: watch audit missing deferred page %#llx", (unsigned long long)page);
                audit_missed++;
                if (n == max) rt_fatal("memory: write-watch journal exceeds range");
                pages[n++] = page;
            }
            audit_pending[i] = audit_pending[--audit_pending_n];
        }
        if (n != actual) qsort(pages, n, sizeof *pages, page_order);
    }
    if (audit) {
        audit_pools++;
        if (nref > max || n > max) audit_errors++;
        else {
            uint64_t actual = n;
            audit_pages += nref;
            for (uint64_t i = 0, j = 0; i < nref; i++) {
                while (j < actual && pages[j] < ref[i]) j++;
                if (j == actual || pages[j] != ref[i]) {
                    if (!audit_missed) rt_log("mem: watch audit missing page %#llx", (unsigned long long)ref[i]);
                    audit_missed++;
                    if (n == max) rt_fatal("memory: write-watch audit exceeds range");
                    pages[n++] = ref[i];
                }
            }
            if (n != actual) qsort(pages, n, sizeof *pages, page_order);
        }
    }
    // Writes racing the two snapshots are still in the software stream. Start the next OS interval after both.
    if (audit || prime) {
        uint64_t boundary = plat_mem_written(addr, size, ref, max, 1);
        if (boundary > max) audit_errors++;
        else {
            audit_boundary += boundary;
            uint64_t actual = n;
            for (uint64_t i = 0; i < boundary; i++) {
                uint64_t page = ref[i], live;
                if (audit && actual <= max && !bsearch(&page, pages, actual, sizeof *pages, page_order) &&
                    !plat_mark_collect(page, 1, &live, 1, 0)) {
                    // The writer can still be between its data and mark. Deliver the OS page now and check the
                    // independent mark on the next visit. A synthetic mark would invalidate that comparison.
                    if (audit_pending_n == audit_pending_cap) {
                        uint64_t cap2 = audit_pending_cap ? audit_pending_cap * 2 : 16;
                        uint64_t *grown = realloc(audit_pending, cap2 * sizeof *grown);
                        if (!grown) rt_fatal("memory: write-watch journal allocation failed");
                        audit_pending = grown, audit_pending_cap = cap2;
                    }
                    audit_pending[audit_pending_n++] = page;
                    if (n == max) rt_fatal("memory: write-watch boundary exceeds range");
                    pages[n++] = page;
                } else plat_mark_host_write((void *)(uintptr_t)page, 1);
            }
            if (n != actual) qsort(pages, n, sizeof *pages, page_order);
        }
    }
    perf_ph_end(PERF_PH_WW, ph);
    // An NVN capture running (the capture host) resets the table too: the pages it took are added
    uint64_t (*merge)(uint64_t, uint64_t, uint64_t *, uint64_t, uint64_t, int) = __atomic_load_n(&mem_cap_merge, __ATOMIC_ACQUIRE);
    if (n != UINT64_MAX && merge) n = merge(addr, size, pages, n, max, reset);
    return n;
}

// For the NVN capture's replay (the capture host): commits [a, a + n) of a region mem_init reserved.
int mem_commit_range(uint64_t a, uint64_t n) {
    if (!watched(a, n) && !(a >= mods_lo && a < mods_hi && n <= mods_hi - a)) return 0;
    commit(a, n, "for a capture replay");
    return 1;
}

uint64_t mem_written_pages(uint64_t addr, uint64_t size, uint64_t *pages, uint64_t max) {
    return written_pages(addr, size, pages, max, 1);
}

int mem_mirror_ready(void) {
#ifdef RT_SOFT_WATCH_MARKS
    // Validation uses a second independent collector and may synthesize ordinary marks.
    return soft_watch && !verify_frame;
#else
    return 0;
#endif
}

int mem_mirror_tracking(uint64_t addr, uint64_t size) {
    return mem_mirror_ready() && software_range(addr, size);
}

int mem_written_spans_ok(void) { return !soft_watch && __atomic_load_n(&mem_cap_merge, __ATOMIC_ACQUIRE) == NULL; }

uint64_t mem_written_grain(void) {
    if (soft_watch) return PAGE;
#if defined(__APPLE__) || defined(__linux__)
    long ps = sysconf(_SC_PAGESIZE);
    if (ps > (long)PAGE && !(ps & (ps - 1))) return (uint64_t)ps;
#endif
    return PAGE;
}

uint64_t mem_written_peek(uint64_t addr, uint64_t size, uint64_t *pages, uint64_t max) {
    return written_pages(addr, size, pages, max, 0);
}

static uint64_t image_bytes(void) {
    uint64_t n = 0;
    for (int i = 0; i < ldr_count(); i++) n += ldr_module(i)->size;
    return align_up(n, PAGE);
}

static int overlaps(uint64_t a, uint64_t n, uint64_t b, uint64_t m) { return a < b + m && b < a + n; }
static int inside(uint64_t a, uint64_t n, RtRange r) { return a >= r.base && n <= r.size && a - r.base <= r.size - n; }

void hos_mem_discard(uint64_t addr, uint64_t size) {
#if defined(__APPLE__) || defined(__linux__)
    if (!discard_min || size < discard_min) return;
    plat_mutex_lock_shared(&lock);
    if (inside(addr, size, (RtRange){L.heap.base, heap_size}) || inside(addr, size, L.alias)) {
        uint64_t calls, bytes;
        frz_lock_take();
        plat_mem_discard(addr, size, &calls, &bytes);
        plat_mutex_unlock(&frz_lock);
        __atomic_fetch_add(&discard_calls, calls, __ATOMIC_RELAXED);
        __atomic_fetch_add(&discard_bytes, bytes, __ATOMIC_RELAXED);
    }
    plat_mutex_unlock_shared(&lock);
#else
    (void)addr; (void)size;
#endif
}

void hos_mem_discard_reuse(uint64_t addr, uint64_t size) {
#ifdef __APPLE__
    if (discard_min) plat_mem_discard_reuse(addr, size);
#else
    (void)addr; (void)size;
#endif
}

void hos_mem_discard_stats(uint64_t *calls, uint64_t *bytes) {
    *calls = __atomic_load_n(&discard_calls, __ATOMIC_RELAXED);
    *bytes = __atomic_load_n(&discard_bytes, __ATOMIC_RELAXED);
}

// ---- 0x01 SetHeapSize
// HEAP_LAZY=1 (Windows only, ignored elsewhere): the heap stays reserved and its pages are committed when touched,
// so the commit charge follows what the game uses instead of what it asked for.
static int heap_lazy(void) {
#ifdef _WIN32
    static int on = -1;
    if (on < 0) on = cfg_bool("HEAP_LAZY");
    return on;
#else
    return 0;
#endif
}

// Commits the reserved pages of [s, e) (64 KiB aligned, inside the heap) after asking the system for their state.
// A commit that fails stops the game when the caller needs the pages (must: a kernel or driver access follows), and
// returns 0 with the rest of the range left as it was when it does not (the background commits of cl_thread, which
// only save later write-watch queries: such a range stays reserved, and the caller must not mark it committed).
static int touch_query(uint64_t s, uint64_t e, int must) {
    int op = plat_op_begin(PLAT_OP_TOUCH, s, e - s);
    frz_lock_take();
    for (uint64_t x = s, y; x < e; x = y) {
        int st = plat_mem_state(x, e, &y);
        if (st == PLAT_MEM_RESERVED) {
            thaw_range_locked(x, y - x, 3);   // FRZ_LAZY: thaw any frozen FRZ_HOLES region before committing
            __atomic_add_fetch(&map_gen, 1, __ATOMIC_RELEASE);
            if (!plat_mem_commit(x, y - x)) {
                plat_mutex_unlock(&frz_lock);
                if (must)
                    rt_fatal("memory: lazy heap commit %#llx+%#llx failed", (unsigned long long)x, (unsigned long long)(y - x));
                plat_op_end(op, 0);
                return 0;
            }
        }
    }
    plat_mutex_unlock(&frz_lock);
    plat_op_end(op, 0);
    return 1;
}

// TOUCH_MAP: 1 (default) lets mem_touch skip the chunks the platform's commit map knows to be committed
// (plat_mem_lazy_run), 0 queries every chunk as before, verify queries the known chunks as well and logs each one found
// reserved (then commits it). Windows only, like the lazy heap.
#ifdef _WIN32
static int touch_map(void) {
    static int mode = -1;
    if (mode < 0) {
        const char *e = cfg_get("TOUCH_MAP");
        int m = !e || !*e ? 1 : !strcmp(e, "verify") ? 2 : strcmp(e, "0") != 0;
        if (m != 1 && heap_lazy())
            rt_log("mem: mem_touch %s (TOUCH_MAP=%s)", m ? "checks the commit map against VirtualQuery" :
                   "queries every chunk", e);
        mode = m;
    }
    return mode;
}
#endif

// mem_touch since the start: calls, chunks the commit map answered, chunks queried, and known chunks verify found
// reserved (mem_touch_stats).
static volatile int64_t touch_n[4];

void mem_touch_stats(uint64_t out[4]) {
    for (int i = 0; i < 4; i++) out[i] = (uint64_t)__atomic_load_n(&touch_n[i], __ATOMIC_RELAXED);
}

// Commits the reserved pages of [a, a+n) that lie in the guest heap, in 64 KiB chunks, before something other than the
// CPU (a kernel file read, a driver importing host memory) accesses them: those accesses fail on a reserved page
// instead of faulting into fault_veh. Committed pages are left alone. No-op without HEAP_LAZY.
// Chunks the platform's commit map knows (every chunk the fault handler or an earlier mem_touch committed) are skipped
// without a system call; only the others are queried with plat_mem_state, whose VirtualQuery reports the whole run of
// like pages after the address and so costs more the longer the committed stretch around the pool (win32.c lazy_map).
// On the first frame of the Hilltop Layer of Surf Hills (3.2.0, RTX 5090, one run each) the touch of its ~280 first-use
// pool imports fell from 15.3 ms to 0.5 ms, but their vkAllocateMemory took about 9 ms longer, as if the driver's page
// pinning waited for what the queries had waited for: the imports took 36.4 ms instead of 40.0 and 40.3.
void mem_touch(uint64_t a, uint64_t n) {
    if (prb_mode > 0 || own_hook) prb_release(a, n, (uintptr_t)__builtin_return_address(0), 1);   // a kernel access
    mem_touch_keep(a, n);
}

static int touch_range(uint64_t a, uint64_t n, int must);

void mem_touch_keep(uint64_t a, uint64_t n) { touch_range(a, n, 1); }

// mem_touch_keep's work. must 0 is for cl_thread, which holds `lock` shared (so SetHeapSize cannot change heap_size
// under it, while QueryMemory and other shared readers stay unblocked) and may fail: it returns 0 at the first commit
// that fails, with that chunk and the ones after it neither committed nor marked in the commit map.
static int touch_range(uint64_t a, uint64_t n, int must) {
    if (!n || !heap_lazy()) return 1;
    uint64_t lo = L.heap.base, hi = lo + __atomic_load_n(&heap_size, __ATOMIC_RELAXED);
    uint64_t s = a & ~0xffffull, e = (a + n + 0xffff) & ~0xffffull;
    if (s < lo) s = lo;
    if (e > hi) e = hi;
    if (s >= e) return 1;
    plat_inc64(&touch_n[0]);
#ifdef _WIN32
    int map = touch_map();
#else
    int map = 0;
#endif
    for (uint64_t x = s, y; x < e; x = y) {
        int known = 0;
#ifdef _WIN32
        y = map ? plat_mem_lazy_run(x, e, &known) : e;
#else
        y = e;
#endif
        int64_t chunks = (int64_t)((y - x) >> 16);
        if (known) {
            plat_add64(&touch_n[1], chunks);
            if (map != 2) continue;
            // verify: the map said committed; a reserved page here would have failed the caller's kernel or driver access
            for (uint64_t u = x, v; u < y; u = v)
                if (plat_mem_state(u, y, &v) == PLAT_MEM_RESERVED) {
                    if (plat_inc64(&touch_n[3]) <= 16)
                        rt_log("mem: mem_touch: the commit map holds %#llx+%#llx, which is reserved", (unsigned long long)u,
                               (unsigned long long)(v - u));
                    if (!touch_query(u, v, must)) return 0;
                }
            continue;
        }
        plat_add64(&touch_n[2], chunks);
        if (!touch_query(x, y, must)) return 0;
#ifdef _WIN32
        if (map) plat_mem_lazy_mark(x, y);
#endif
    }
    return 1;
}

// ---- lazy-heap commits in the background (mem_commit_later)
// A staged pool (vk_memory.c, MIRROR_STAGED) is never imported, so the pages of it the CPU never touched stay
// reserved, where an imported pool's import commits them all (mem_touch). With FRZ_LAZY=0, freeze_locked never
// freezes a 2 MiB region with a lazy-heap hole (fault_veh may commit it at any moment), so the regions over such a pool
// are write-watch queried every frame: with MIRROR_STAGED=all on the Hilltop Layer of Surf Hills (3.2.0) about
// 300 MiB were frozen instead of about 730, and the queries covered 630 MiB a frame instead of 220. With FRZ_LAZY=1
// (default), freeze_locked freezes such regions as FRZ_HOLES, and committing their untouched holes in the background
// still lets them graduate to FRZ_WHOLE (single-call thaw). This thread commits those holes, as the import
// would have, CL_DELAY_MS after the pool's first use and CL_SLICE bytes at a time, so the frame that first uses the
// pools (the point of the staged mirror is that its first use costs no import) and the replay's queries meanwhile wait
// at most for one slice's frz_lock (touch_query). A commit leaves the page's bytes zero, as the fault handler's would,
// and is not a write for the write watch. The commit charge comes back to what the imports had; the pages stay out of
// the working set until something touches them. The queue keeps the ranges in the order they came, so every due range
// is at its head; one that finds the queue full is left for the fault handler, as without this.
// The commit comes long after the request, so the heap may have shrunk in between (mem_set_heap_size decommits the
// range it gives back and takes it out of the commit map). Each slice is therefore committed under `lock` shared, the
// lock that SetHeapSize holds exclusively from its check to the new heap_size: touch_range clamps to the heap_size it
// reads under it, so a slice either ends before the shrink (which then decommits it) or sees the smaller heap and
// commits nothing beyond it. Without that, a commit could land in the range after the decommit and be marked in the
// commit map, and a later mem_touch would skip pages the next shrink-and-grow left reserved. The order is `lock`
// (shared), then frz_lock (touch_query), as in mem_set_heap_size; CL.lock is never held with either. A commit that
// fails (the commit limit) ends the range: nothing needs these pages committed, and the fault handler or a mem_touch
// commits them when something does.
#define CL_DELAY_MS 2000u
#define CL_SLICE (2ull << 20)
#define CL_MAX 4096   // a layer's first frame makes a few hundred staged mirrors, a reload up to about 1,400
static struct {
    PlatMutex lock;
    PlatCond cv;
    PlatThread *t;
    int failed;
    struct { uint64_t a, n; uint64_t due; } q[CL_MAX];
    int head, n;
    uint64_t dropped;
} CL = {.lock = PLAT_MUTEX_INIT, .cv = PLAT_COND_INIT};
// Since the last mem_commit_later_stats: ranges taken, bytes looked at, time spent (ns); ranges dropped (queue full).
static volatile int64_t cl_ranges, cl_bytes, cl_ns, cl_dropped;
static volatile int64_t cl_failed;   // ranges ended early by a commit that failed, since the start

static void cl_thread(void *arg) {
    (void)arg;
    plat_mutex_lock(&CL.lock);
    for (;;) {
        while (!CL.n) plat_cond_wait(&CL.cv, &CL.lock);
        uint64_t now = plat_now_ms(), due = CL.q[CL.head].due;
        if (now < due) {   // the head is the earliest: wait for it (or for nothing new: the queue only grows behind it)
            plat_cond_wait_ms(&CL.cv, &CL.lock, (uint32_t)(due - now));
            continue;
        }
        uint64_t a = CL.q[CL.head].a, n = CL.q[CL.head].n;
        CL.head = (CL.head + 1) % CL_MAX, CL.n--;
        plat_mutex_unlock(&CL.lock);
        uint64_t t0 = plat_now_ns();
        for (uint64_t x = a; x < a + n; x += CL_SLICE) {
            plat_mutex_lock_shared(&lock);
            int ok = touch_range(x, a + n - x < CL_SLICE ? a + n - x : CL_SLICE, 0);
            plat_mutex_unlock_shared(&lock);
            // `lock` is not fair, and this loop would take it again at once: a guest thread waiting exclusively for it
            // in SetHeapSize or MapMemory could be passed over for a whole range (about 225 slices for the terrain
            // pool). Giving up the time slice lets an exclusive waiter in after one slice.
            plat_yield();
            if (!ok) {
                if (plat_inc64(&cl_failed) <= 4)
                    rt_log("mem: a background commit failed at %#llx: the rest of %#llx+%#llx stays reserved",
                           (unsigned long long)x, (unsigned long long)a, (unsigned long long)n);
                break;
            }
        }
        plat_inc64(&cl_ranges);
        plat_add64(&cl_bytes, (int64_t)n);
        plat_add64(&cl_ns, (int64_t)(plat_now_ns() - t0));
        plat_mutex_lock(&CL.lock);
    }
}

void mem_commit_later(uint64_t a, uint64_t n) {
    if (!n || !heap_lazy()) return;
    plat_mutex_lock(&CL.lock);
    if (!CL.t && !CL.failed && !(CL.t = plat_thread_new(cl_thread, NULL, "mem commit later"))) {
        CL.failed = 1;
        rt_log("mem: the background commit thread could not be started; staged pools' untouched pages stay reserved");
    }
    if (CL.failed || CL.n == CL_MAX) {
        if (!CL.failed) plat_inc64(&cl_dropped);
        plat_mutex_unlock(&CL.lock);
        return;
    }
    __typeof__(CL.q[0]) *tail = CL.n ? &CL.q[(CL.head + CL.n - 1) % CL_MAX] : NULL;
    if (tail && tail->a + tail->n == a) {   // pools made one after another often follow each other in the heap
        tail->n += n;   // committed with the range before it, a little earlier than its own due time
        plat_mutex_unlock(&CL.lock);
        return;
    }
    CL.q[(CL.head + CL.n) % CL_MAX].a = a, CL.q[(CL.head + CL.n) % CL_MAX].n = n;
    CL.q[(CL.head + CL.n) % CL_MAX].due = plat_now_ms() + CL_DELAY_MS;
    if (!CL.n++) plat_cond_signal(&CL.cv);
    plat_mutex_unlock(&CL.lock);
}

void mem_commit_later_stats(uint64_t out[4]) {
    out[0] = (uint64_t)plat_xchg64(&cl_ranges, 0), out[1] = (uint64_t)plat_xchg64(&cl_bytes, 0);
    out[2] = (uint64_t)plat_xchg64(&cl_ns, 0), out[3] = (uint64_t)plat_xchg64(&cl_dropped, 0);
}

#ifdef _WIN32
static void heap_lazy_chunk_init(void) {
    static int done;
    if (done) return;
    done = 1;
    const char *e = cfg_get("LAZY_CHUNK_KB");
    if (!e || !*e) return;
    uint64_t kb = strtoull(e, NULL, 0);
    if (!kb) return;
    if (kb < 64) kb = 64;
    if (kb > 4096) kb = 4096;
    uint64_t p = 64;
    while ((p << 1) <= kb) p <<= 1;
    plat_mem_lazy_chunk(p << 10);
    if (p != 64) rt_log("mem: lazy heap fault commit chunk %llu KiB (LAZY_CHUNK_KB)", (unsigned long long)p);
}
#endif

uint32_t mem_set_heap_size(uint64_t size, uint64_t *addr) {
    int op = plat_op_begin(PLAT_OP_HEAP_SIZE, L.heap.base, size);
    plat_mutex_lock(&lock);
    uint32_t r = R_OK;
    if (size < heap_size)
        for (unsigned i = 0; i < nstack_maps; i++)
            if (overlaps(L.heap.base + size, heap_size - size, stack_maps[i].src, stack_maps[i].size))
                r = R_INVALID_STATE;
    // The results of mesosphere's SetHeapSize: the SDK maps OutOfMemory and LimitReached to its recoverable
    // out-of-memory result, and no other.
    if (size % 0x200000) r = R_INVALID_SIZE;
    else if (size > HEAP_CAP) r = R_OUT_OF_MEMORY;
    else if (!r && size + image_bytes() + alias_bytes > L.pool) r = R_LIMIT_REACHED;
    if (r) {
        plat_mutex_unlock(&lock);
        plat_op_end(op, 0);
        return r;
    }
    // TRACE=perf: each change after the first, the first 64 (a shrink decommits, and thaws the frozen regions it
    // covers)
    static int changes;
    if ((rt_trace & RT_TRACE_PERF) && heap_size && size != heap_size && ++changes <= 64)
        rt_log("mem: SetHeapSize %#llx -> %#llx (%s %llu MiB)", (unsigned long long)heap_size, (unsigned long long)size,
               size < heap_size ? "shrinks by" : "grows by",
               (unsigned long long)((size < heap_size ? heap_size - size : size - heap_size) >> 20));
    // HEAP_LAZY: growing leaves the new range reserved; CradleKit's src/win32/win32_mem.c fault_veh commits it on
    // first touch and
    // mem_touch before a kernel or driver access. Shrinking decommits (a no-op on pages never committed).
    if (size > heap_size && !heap_lazy()) commit(L.heap.base + heap_size, size - heap_size, "heap");
#ifdef _WIN32
    if (heap_lazy()) heap_lazy_chunk_init();
    // On a shrink the handler's range drops first, so no fault recommits what decommit gives back.
    if (heap_lazy() && size < heap_size) plat_mem_lazy(L.heap.base, size);
#endif
    if (size < heap_size) decommit(L.heap.base + size, heap_size - size, "heap");
    __atomic_store_n(&heap_size, size, __ATOMIC_RELEASE);
#ifdef _WIN32
    if (heap_lazy()) plat_mem_lazy(L.heap.base, heap_size);
#endif
    plat_mutex_unlock(&lock);
    plat_op_end(op, 0);
    if (addr) *addr = L.heap.base;
    return R_OK;
}

// ---- module data permissions (0x02, 0x03) and module pages for QueryMemory
static int module_index(uint64_t a) {
    for (int i = 0; i < ldr_count(); i++) {
        const RtLoaded *m = ldr_module(i);
        if (a - m->base < m->size) return i;
    }
    return -1;
}

static uint8_t *perm_table(int i) {   // under lock
    if (!module_perm[i]) {
        const RtLoaded *m = ldr_module(i);
        size_t n = (m->size - m->data_off) / PAGE;
        module_perm[i] = malloc(n);
        if (!module_perm[i]) rt_fatal("memory: module permission table");
        memset(module_perm[i], PERM_RW, n);
    }
    return module_perm[i];
}

static unsigned module_page_perm(int i, uint64_t off) {   // under lock
    const RtLoaded *m = ldr_module(i);
    if (off < m->data_off) return off < align_up(m->text_end, PAGE) ? PERM_RX : PERM_R;
    return module_perm[i] ? module_perm[i][(off - m->data_off) / PAGE] : PERM_RW;
}

// The module whose data segment holds [a, a+n), or -1.
static int module_data(uint64_t a, uint64_t n) {
    int i = module_index(a);
    if (i < 0) return -1;
    const RtLoaded *m = ldr_module(i);
    uint64_t off = a - m->base;
    return off >= m->data_off && n <= m->size - off ? i : -1;
}

uint32_t mem_set_permission(uint64_t a, uint64_t n, uint32_t perm) {
    if (a & (PAGE - 1)) return R_INVALID_ADDRESS;
    if (!n || (n & (PAGE - 1))) return R_INVALID_SIZE;
    if (perm != PERM_NONE && perm != PERM_R && perm != PERM_RW) return R_INVALID_NEW_PERM;
    int i = module_data(a, n);
    if (i < 0) return R_INVALID_STATE;
    const RtLoaded *m = ldr_module(i);
    plat_mutex_lock(&lock);
    uint8_t *t = perm_table(i) + (a - m->base - m->data_off) / PAGE;
    for (uint64_t p = 0; p < n / PAGE; p++)
        if (t[p] & ATTR_PERMISSION_LOCKED) {
            plat_mutex_unlock(&lock);
            return R_INVALID_STATE;
        }
    memset(t, (int)perm, n / PAGE);
    protect(a, n, perm == PERM_RW ? PLAT_PROT_RW : perm == PERM_R ? PLAT_PROT_READ : PLAT_PROT_NONE, "module data");
    plat_mutex_unlock(&lock);
    rt_log("%s data permission +%#llx size %#llx perm %u", m->name, (unsigned long long)(a - m->base),
           (unsigned long long)n, perm);
    return R_OK;
}

// The only module attribute the SDK sets is the irreversible RELRO lock.
uint32_t mem_set_attribute(uint64_t a, uint64_t n, uint32_t mask, uint32_t at) {
    if (a & (PAGE - 1)) return R_INVALID_ADDRESS;
    if (!n || (n & (PAGE - 1))) return R_INVALID_SIZE;
    if (mask != ATTR_PERMISSION_LOCKED || at != ATTR_PERMISSION_LOCKED) return R_INVALID_NEW_PERM;
    int i = module_data(a, n);
    if (i < 0) return R_INVALID_STATE;
    const RtLoaded *m = ldr_module(i);
    plat_mutex_lock(&lock);
    uint8_t *t = perm_table(i) + (a - m->base - m->data_off) / PAGE;
    for (uint64_t p = 0; p < n / PAGE; p++) t[p] |= ATTR_PERMISSION_LOCKED;
    plat_mutex_unlock(&lock);
    return R_OK;
}

// ---- 0x04/0x05 MapMemory, UnmapMemory: thread stacks move from heap or alias into the stack region by copy; the
// source is inaccessible while moved and gets the contents back on unmap.
static int alias_all_mapped(uint64_t a, uint64_t n) {   // under lock
    uint64_t first = (a - L.alias.base) / PAGE;
    for (uint64_t i = 0; i < n / PAGE; i++)
        if (!alias_pages[first + i]) return 0;
    return 1;
}

static uint32_t stack_move(int unmap, uint64_t dst, uint64_t src, uint64_t n) {
    if (!n || ((dst | src | n) & (PAGE - 1))) return R_INVALID_ADDRESS;
    if (!inside(dst, n, L.stack)) return R_INVALID_REGION;
    uint64_t hs = __atomic_load_n(&heap_size, __ATOMIC_ACQUIRE);
    int in_heap = inside(src, n, (RtRange){L.heap.base, hs});
    int in_alias = inside(src, n, L.alias);
    if (!in_heap && !in_alias) return R_INVALID_REGION;
    if (!unmap && in_heap) mem_touch(src, n);   // before taking lock: mem_touch takes lock shared
    plat_mutex_lock(&lock);
    uint32_t r = R_OK;
    if (in_heap && !inside(src, n, (RtRange){L.heap.base, heap_size})) {
        r = R_INVALID_REGION;
        goto out;
    }
    if (in_alias && !alias_all_mapped(src, n)) {
        r = R_INVALID_REGION;
        goto out;
    }
    unsigned found = nstack_maps;
    for (unsigned i = 0; i < nstack_maps; i++)
        if (stack_maps[i].dst == dst && stack_maps[i].src == src && stack_maps[i].size == n) found = i;
    if (unmap) {
        if (found == nstack_maps) {
            r = R_INVALID_STATE;
            goto out;
        }
        protect(src, n, PLAT_PROT_RW, "moved stack source");
        memcpy((void *)(uintptr_t)src, (const void *)(uintptr_t)dst, n);
        hos_mark_output((void *)(uintptr_t)src, n);
        decommit(dst, n, "moved stack");
        stack_maps[found] = stack_maps[--nstack_maps];
    } else {
        if (nstack_maps == MAX_STACK_MAPS) {
            r = R_INVALID_STATE;
            goto out;
        }
        for (unsigned i = 0; i < nstack_maps; i++)
            if (overlaps(dst, n, stack_maps[i].dst, stack_maps[i].size) ||
                overlaps(src, n, stack_maps[i].src, stack_maps[i].size)) {
                r = R_INVALID_REGION;
                goto out;
            }
        commit(dst, n, "moved stack");
        memcpy((void *)(uintptr_t)dst, (const void *)(uintptr_t)src, n);
        hos_mark_output((void *)(uintptr_t)dst, n);
        protect(src, n, PLAT_PROT_NONE, "moved stack source");
        __atomic_add_fetch(&map_gen, 1, __ATOMIC_RELEASE);
        stack_maps[nstack_maps++] = (StackMap){dst, src, n};
    }
out:
    plat_mutex_unlock(&lock);
    return r;
}

uint32_t mem_map(uint64_t dst, uint64_t src, uint64_t n) { return stack_move(0, dst, src, n); }
uint32_t mem_unmap(uint64_t dst, uint64_t src, uint64_t n) { return stack_move(1, dst, src, n); }

// ---- 0x2C/0x2D MapPhysicalMemory, UnmapPhysicalMemory. Horizon maps only the still-unmapped pages of the range and
// leaves mapped pages and their contents alone; TotK's heaps grow by re-mapping ranges they partly own.
static void alias_runs(uint64_t first, uint64_t count, uint8_t want, int do_commit) {   // under lock
    uint64_t i = 0;
    while (i < count) {
        if (alias_pages[first + i] != want) { i++; continue; }
        uint64_t j = i;
        while (j < count && alias_pages[first + j] == want) j++;
        uint64_t a = L.alias.base + (first + i) * PAGE, n = (j - i) * PAGE;
        if (do_commit) commit(a, n, "physical memory");
        else decommit(a, n, "physical memory");
        memset(alias_pages + first + i, !want, j - i);
        i = j;
    }
}

static uint32_t alias_map(int unmap, uint64_t a, uint64_t n) {
    if (!n || ((a | n) & (PAGE - 1))) return R_INVALID_ADDRESS;
    if (!inside(a, n, L.alias)) return R_INVALID_REGION;
    uint64_t first = (a - L.alias.base) / PAGE, count = n / PAGE;
    plat_mutex_lock(&lock);
    uint32_t r = R_OK;
    if (unmap) {
        for (unsigned i = 0; i < nstack_maps; i++)
            if (overlaps(a, n, stack_maps[i].src, stack_maps[i].size)) {
                r = R_INVALID_REGION;
                goto out;
            }
        uint64_t released = 0;
        for (uint64_t i = 0; i < count; i++) released += alias_pages[first + i];
        alias_runs(first, count, 1, 0);
        alias_bytes -= released * PAGE;
    } else {
        uint64_t fresh = 0;
        for (uint64_t i = 0; i < count; i++) fresh += !alias_pages[first + i];
        if (fresh * PAGE + alias_bytes + heap_size + image_bytes() > L.pool) {
            r = R_LIMIT_REACHED;   // the SDK maps LimitReached to its recoverable out-of-memory result
            goto out;
        }
        alias_runs(first, count, 0, 1);
        alias_bytes += fresh * PAGE;
    }
out:
    plat_mutex_unlock(&lock);
    if (r) rt_log("%sMapPhysicalMemory %#llx+%#llx failed %#x (alias %#llx used, heap %#llx)", unmap ? "Un" : "",
                  (unsigned long long)a, (unsigned long long)n, r, (unsigned long long)alias_bytes,
                  (unsigned long long)heap_size);
    return r;
}

uint32_t mem_map_physical(uint64_t a, uint64_t n) { return alias_map(0, a, n); }
uint32_t mem_unmap_physical(uint64_t a, uint64_t n) { return alias_map(1, a, n); }

// ---- 0x06 QueryMemory
// The region around a that no known region covers: everything else below 2^39 belongs to the host and is reported
// as taken (Code, RX), so the SDK never picks it.
static void taken_gap(uint64_t a, uint64_t *base, uint64_t *size) {
    uint64_t lo = 0, hi = RT_ADDRESS_LIMIT;
    RtRange known[3 + MOD_MAX + 2];
    int n = 0;
    known[n++] = (RtRange){L.aslr.base, LOW_SIZE};
    known[n++] = L.alias;
    known[n++] = L.kernel;
    known[n++] = L.hostfn;
    for (int i = 0; i < ldr_count(); i++) known[n++] = (RtRange){ldr_module(i)->base, ldr_module(i)->size};
    for (int i = 0; i < n; i++) {
        uint64_t e = known[i].base + known[i].size;
        if (e <= a && e > lo) lo = e;
        if (known[i].base > a && known[i].base < hi) hi = known[i].base;
    }
    *base = lo;
    *size = hi - lo;
}

static uint64_t run_end(const uint8_t *p, uint64_t i, uint64_t n, uint8_t v) {
    while (i < n && (i & 7)) { if (p[i] != v) return i; i++; }
    uint64_t w = v ? 0x0101010101010101ull : 0;
    while (i + 8 <= n && *(const uint64_t *)(p + i) == w) i += 8;
    while (i < n && p[i] == v) i++;
    return i;
}

static uint64_t run_start(const uint8_t *p, uint64_t i, uint8_t v) {   // first index of the run that ends at i
    while (i > 0 && (i & 7)) { if (p[i - 1] != v) return i; i--; }
    uint64_t w = v ? 0x0101010101010101ull : 0;
    while (i >= 8 && *(const uint64_t *)(p + i - 8) == w) i -= 8;
    while (i > 0 && p[i - 1] == v) i--;
    return i;
}

uint32_t mem_query(uint64_t a, RtMemoryInfo *out) {
    RtMemoryInfo r = {.base = a & ~(PAGE - 1), .size = PAGE};
    uint64_t low = L.aslr.base;
    plat_mutex_lock_shared(&lock);
    int mi;
    if (a >= RT_ADDRESS_LIMIT) {
        r.base = RT_ADDRESS_LIMIT;
        r.size = 0 - RT_ADDRESS_LIMIT;
        r.state = ST_INACCESSIBLE;
    } else if ((mi = module_index(a)) >= 0) {
        const RtLoaded *m = ldr_module(mi);
        uint64_t off = (a - m->base) & ~(PAGE - 1), lo = off, hi = off + PAGE;
        unsigned perm = module_page_perm(mi, off);
        int data = off >= m->data_off;
        uint64_t limit = data ? m->data_off : 0, end = data ? m->size : m->data_off;
        while (lo > limit && module_page_perm(mi, lo - PAGE) == perm) lo -= PAGE;
        while (hi < end && module_page_perm(mi, hi) == perm) hi += PAGE;
        r = (RtMemoryInfo){.base = m->base + lo, .size = hi - lo, .state = data ? ST_CODEDATA : ST_CODE,
                           .perm = perm & 7, .attr = perm & ATTR_PERMISSION_LOCKED};
    } else if (a - L.kernel.base < L.kernel.size) {
        r = (RtMemoryInfo){.base = L.kernel.base, .size = L.kernel.size, .state = ST_THREADLOCAL, .perm = PERM_RW};
    } else if (a - L.hostfn.base < L.hostfn.size) {
        r = (RtMemoryInfo){.base = L.hostfn.base, .size = L.hostfn.size, .state = ST_INACCESSIBLE};
    } else if (a - L.alias.base < L.alias.size) {
        // Before the block: macOS has no room below the modules and can put the alias region under it.
        uint64_t p = (a - L.alias.base) / PAGE;
        uint8_t v = alias_pages[p];
        uint64_t s = run_start(alias_pages, p, v), e = run_end(alias_pages, p, alias_page_count, v);
        r = (RtMemoryInfo){.base = L.alias.base + s * PAGE, .size = (e - s) * PAGE, .state = v ? ST_NORMAL : ST_FREE,
                           .perm = v ? PERM_RW : PERM_NONE};
    } else if (a < low) {
        // Below the block. With none of our regions under a (always so on Windows, where the block is the lowest) this
        // is the free space at the bottom, up to the first region above a. On macOS the block lies above the modules,
        // the kernel and host-function areas and maybe the alias region; a gap between those is the host's, reported
        // taken like any other gap below 2^39 (taken_gap).
        taken_gap(a, &r.base, &r.size);
        if (r.base == 0) {
            r.state = ST_FREE;
        } else {
            r.state = ST_CODE;
            r.perm = PERM_RX;
        }
    } else if (a < low + LOW_SIZE) {
        uint64_t heap = L.heap.base;
        if (a >= heap && a < heap + heap_size) {
            r = (RtMemoryInfo){.base = heap, .size = heap_size, .state = ST_NORMAL, .perm = PERM_RW};
        } else if (a < heap) {
            r = (RtMemoryInfo){.base = low, .size = heap - low, .state = ST_FREE};
        } else {
            r = (RtMemoryInfo){.base = heap + heap_size, .size = low + LOW_SIZE - heap - heap_size, .state = ST_FREE};
        }
    } else {
        taken_gap(a, &r.base, &r.size);
        r.state = ST_CODE;
        r.perm = PERM_RX;
    }
    // Moved stacks: the destination is Stack, the source Normal without access; free and normal regions around them
    // are clipped (MNG services.c).
    for (unsigned i = 0; i < nstack_maps; i++) {
        const StackMap *m = &stack_maps[i];
        uint64_t end = m->dst + m->size, send = m->src + m->size;
        if (a >= m->dst && a < end) {
            r = (RtMemoryInfo){.base = m->dst, .size = m->size, .state = ST_STACK, .perm = PERM_RW};
            break;
        }
        if (a >= m->src && a < send) {
            r = (RtMemoryInfo){.base = m->src, .size = m->size, .state = ST_NORMAL, .perm = PERM_NONE, .attr = 4};
            break;
        }
        uint64_t lo = r.base, hi = r.base + r.size;
        uint64_t b = r.state == ST_FREE ? m->dst : r.state == ST_NORMAL ? m->src : 0;
        uint64_t e = b + m->size;
        if (!b) continue;
        if (e <= a && e > lo) lo = e;
        if (b > a && b < hi) hi = b;
        r.base = lo;
        r.size = hi - lo;
    }
    plat_mutex_unlock_shared(&lock);
    if (out) *out = r;
    return R_OK;
}

// Whether a read anywhere in [a, a + n) is sure to succeed, from this file's own map of the guest: 1 inside the
// heap's current size (committed, or in the lazy heap reserved until the first access commits it; frozen pages are
// read-only, still readable; a staged mirror's GPU-owned or the read probe's PAGE_NOACCESS pages fault into
// probe_fault, which fetches or opens them, as plat_mem_readable's probe_marked counts them) or on mapped alias pages,
// in both cases outside a moved stack's source; 0 inside the heap
// block or the alias region otherwise; -1 anywhere else (modules, the stack region, the kernel region, host memory),
// for the caller to ask the platform. No system call: on Windows plat_mem_readable's VirtualQuery reports the whole
// run of like pages around a, so a pointer in a long read-write stretch of a committed heap (HEAP_LAZY=0: all
// 9.8 GiB of it) cost milliseconds, and a GetWriteWatch over the same reservation waited for it (#317).
// A capture replay (mem_capture_replay): the guest memory is the capture's, which this map (the heap's size, the alias
// pages mapped) does not describe, as no game set it up: every range is the platform's to answer
static int capture_replay;
void mem_capture_replay(void) { capture_replay = 1; }

int mem_guest_readable(uint64_t a, uint64_t n) {
    if (!n) n = 1;
    if (a + n < a || capture_replay) return -1;
    int r = -1;
    plat_mutex_lock_shared(&lock);
    if (inside(a, n, (RtRange){L.aslr.base, LOW_SIZE}) && !inside(a, n, L.stack))
        r = inside(a, n, (RtRange){L.heap.base, heap_size});
    else if (inside(a, n, L.alias)) {
        uint64_t first = (a - L.alias.base) / PAGE, last = (a + n - 1 - L.alias.base) / PAGE;
        r = 1;
        for (uint64_t p = first; p <= last && r; p++) r = alias_pages[p] != 0;
    }
    for (unsigned i = 0; i < nstack_maps && r == 1; i++)
        if (overlaps(a, n, stack_maps[i].src, stack_maps[i].size)) r = 0;
    plat_mutex_unlock_shared(&lock);
    return r;
}

// A guest pointer the kernel reads or writes: the guest's map when it knows the range (no system call, and a lazily
// committed heap page counts), the platform elsewhere.
int mem_guest_ok(uint64_t a, uint64_t n) {
    if (a + (n ? n : 1) < a) return 0;   // wraps past the end of the address space
    int known = mem_guest_readable(a, n);
    return known > 0 || (known < 0 && plat_mem_readable(a, n ? n : 1));
}

// ---- GetInfo memory ids
int mem_info(uint32_t id, uint64_t *out) {
    uint64_t v;
    switch (id) {
    case 2: v = L.alias.base; break;
    case 3: v = L.alias.size; break;
    case 4: v = L.heap.base; break;
    case 5: v = L.heap.size; break;
    case 6: case 21: v = L.pool; break;
    case 7: case 22:
        plat_mutex_lock_shared(&lock);
        v = image_bytes() + heap_size + alias_bytes;
        plat_mutex_unlock_shared(&lock);
        break;
    case 12: v = L.aslr.base; break;
    case 13: v = L.aslr.size; break;
    case 14: v = L.stack.base; break;
    case 15: v = L.stack.size; break;
    case 16: v = SYSTEM_RESOURCE_BUDGET; break;
    case 17: v = sizeof stack_maps + alias_page_count; break;   // system resource in use: our bookkeeping
    case 28: v = 0; break;   // AliasRegionExtraSize: no kernel-owned extension
    default: return 0;
    }
    *out = v;
    return 1;
}

// ---- kernel region: power-of-two blocks, a free list per size, bump allocation with lazy commit.
#define KCLASSES 29          // 64 B .. 256 MiB
#define KMIN_SHIFT 6
#define KCOMMIT 0x10000ull
typedef struct KFree { struct KFree *next; } KFree;
static KFree *kfree_list[KCLASSES];
static uint64_t kbump, kcommitted;
static PlatMutex klock = PLAT_MUTEX_INIT;

static int kclass(uint64_t size) {
    int s = KMIN_SHIFT;
    while ((1ull << s) < size) s++;
    return s - KMIN_SHIFT;
}

void *mem_kernel_alloc(uint64_t size, uint64_t align) {
    if (!L.pool) rt_fatal("mem_kernel_alloc before mem_init");
    if (align > KCOMMIT || (align & (align - 1))) rt_fatal("mem_kernel_alloc: alignment %#llx", (unsigned long long)align);
    uint64_t want = size > align ? size : align;
    int k = kclass(want ? want : 1);
    if (k >= KCLASSES) rt_fatal("mem_kernel_alloc: %#llx bytes", (unsigned long long)size);
    uint64_t bytes = 1ull << (k + KMIN_SHIFT), al = bytes < KCOMMIT ? bytes : KCOMMIT;
    plat_mutex_lock(&klock);
    KFree *f = kfree_list[k];
    void *p;
    if (f) {
        kfree_list[k] = f->next;
        p = f;
    } else {
        uint64_t a = align_up(kbump ? kbump : RT_KERNEL_BASE, al);
        if (a + bytes > RT_KERNEL_BASE + RT_KERNEL_SIZE) rt_fatal("kernel region exhausted (%#llx bytes)",
                                                                  (unsigned long long)bytes);
        uint64_t need = align_up(a + bytes, KCOMMIT);
        if (!kcommitted) kcommitted = RT_KERNEL_BASE;
        if (need > kcommitted) {
            commit(kcommitted, need - kcommitted, "kernel region");
            kcommitted = need;
        }
        kbump = a + bytes;
        p = (void *)(uintptr_t)a;
    }
    plat_mutex_unlock(&klock);
    memset(p, 0, size ? size : 1);
    return p;
}

void mem_kernel_free(void *p, uint64_t size) {
    if (!p) return;
    uint64_t a = (uintptr_t)p;
    if (a - RT_KERNEL_BASE >= RT_KERNEL_SIZE) rt_fatal("mem_kernel_free(%p): not in the kernel region", p);
    int k = kclass(size ? size : 1);
    // A block allocated with a larger alignment sits in a larger class; freeing it into the smaller class only
    // wastes the rest.
    plat_mutex_lock(&klock);
    KFree *f = p;
    f->next = kfree_list[k];
    kfree_list[k] = f;
    plat_mutex_unlock(&klock);
}
