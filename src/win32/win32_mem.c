// SPDX-License-Identifier: GPL-3.0-or-later
// From Orbitals runtime/platform/win32_mem.c and DKB Recomp runtime/platform/win32.c (see NOTICE.md).
// Windows implementation of platform.h, virtual memory, the write watch, the lazy heap, the fault hooks and the crash
// handlers (the parts: win32_int.h).
#include "win32_int.h"

#include <psapi.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <wchar.h>

// ---- virtual memory: VirtualAlloc reservations, MEM_WRITE_WATCH for the watched ones.

int plat_mem_reserve(uint64_t addr, uint64_t n, int watch) {
    void *p = VirtualAlloc((void *)(uintptr_t)addr, n, MEM_RESERVE | (watch ? MEM_WRITE_WATCH : 0), PAGE_NOACCESS);
    if (p && p != (void *)(uintptr_t)addr) {
        VirtualFree(p, 0, MEM_RELEASE);
        p = NULL;
    }
    return p != NULL;
}

// A linear scan from lo: an address is free when the fixed reservation there succeeds, so a candidate another thread
// holds costs one failed VirtualAlloc and the scan moves past it.
int plat_mem_reserve_in(uint64_t lo, uint64_t hi, uint64_t n, uint64_t align, int watch, uint64_t *at) {
    if (!n || hi <= lo || n > hi - lo) return 0;
    if (!align) align = 4096;
    if (align & (align - 1)) return 0;
    for (uint64_t a = (lo + align - 1) & ~(align - 1); a <= hi - n; a += align)
        if (plat_mem_reserve(a, n, watch)) {
            *at = a;
            return 1;
        }
    return 0;
}

void *plat_mem_alloc(size_t n) { return VirtualAlloc(NULL, n, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE); }

int plat_mem_commit(uint64_t addr, size_t n) {
    int op = plat_op_begin(PLAT_OP_COMMIT, addr, n);
    int ok = VirtualAlloc((void *)(uintptr_t)addr, n, MEM_COMMIT, PAGE_READWRITE) != NULL;
    plat_op_end(op, 0);
    return ok;
}

// Decommitted pages come back zeroed when committed again.
int plat_mem_decommit(uint64_t addr, uint64_t n) {
    int op = plat_op_begin(PLAT_OP_DECOMMIT, addr, n);
    int ok = VirtualFree((void *)(uintptr_t)addr, n, MEM_DECOMMIT) != 0;
    plat_op_end(op, 0);
    return ok;
}

// plat_vm_stats: every VirtualQuery and VirtualProtect of the host goes through vm_query or plat_mem_protect, which
// time it (QueryPerformanceCounter, tens of ns against a call of a microsecond or more) and count it by kind.
static volatile int64_t vm_calls[PLAT_VM_N], vm_ticks[PLAT_VM_N], vm_max_ticks[PLAT_VM_N], vm_max_run[PLAT_VM_N];

static void vm_max(volatile int64_t *m, int64_t v) {
    int64_t o = __atomic_load_n(m, __ATOMIC_RELAXED);
    while (v > o && !__atomic_compare_exchange_n(m, &o, v, 1, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {}
}

static void vm_count(int kind, int64_t t0, uint64_t run) {
    LARGE_INTEGER t;
    QueryPerformanceCounter(&t);
    int64_t dt = t.QuadPart - t0;
    __atomic_add_fetch(&vm_calls[kind], 1, __ATOMIC_RELAXED);
    __atomic_add_fetch(&vm_ticks[kind], dt, __ATOMIC_RELAXED);
    vm_max(&vm_max_ticks[kind], dt);
    vm_max(&vm_max_run[kind], (int64_t)run);
}

// The PLAT_VM_* kinds are the PLAT_OP_VQ_* ones (platform.h), so a query is also an operation in flight.
static SIZE_T vm_query(uint64_t addr, MEMORY_BASIC_INFORMATION *mbi, int kind) {
    int op = plat_op_begin(kind, addr, 0x1000);
    LARGE_INTEGER t0;
    QueryPerformanceCounter(&t0);
    SIZE_T r = VirtualQuery((void *)(uintptr_t)addr, mbi, sizeof *mbi);
    vm_count(kind, t0.QuadPart, r ? mbi->RegionSize : 0);
    plat_op_end(op, r ? mbi->RegionSize : 0);
    return r;
}

void plat_vm_stats(PlatVmStat out[PLAT_VM_N]) {
    for (int k = 0; k < PLAT_VM_N; k++) {
        out[k].calls = (uint64_t)plat_xchg64(&vm_calls[k], 0);
        out[k].ns = plat_scaled(qpc_ns, (uint64_t)plat_xchg64(&vm_ticks[k], 0));
        out[k].max_ns = plat_scaled(qpc_ns, (uint64_t)plat_xchg64(&vm_max_ticks[k], 0));
        out[k].max_run = (uint64_t)plat_xchg64(&vm_max_run[k], 0);
    }
}

int plat_mem_protect(uint64_t addr, uint64_t n, int prot) {
    DWORD old;
    DWORD p = prot == PLAT_PROT_RW ? PAGE_READWRITE : prot == PLAT_PROT_READ ? PAGE_READONLY : PAGE_NOACCESS;
    int op = plat_op_begin(PLAT_OP_PROTECT, addr, n);
    LARGE_INTEGER t0;
    QueryPerformanceCounter(&t0);
    int ok = VirtualProtect((void *)(uintptr_t)addr, n, p, &old) != 0;
    vm_count(PLAT_VM_PROTECT, t0.QuadPart, 0);
    plat_op_end(op, 0);
    return ok;
}

int plat_mem_poke(uint64_t addr, const void *src, size_t n) { return (void)addr, (void)src, (void)n, 0; }
int plat_mem_peek(void *dst, uint64_t addr, size_t n) { return memcpy(dst, (const void *)(uintptr_t)addr, n), 1; }   // no read traps here

// Placed maps are Linux-only (vk_memory.c placed_pool): nothing to undo here.
int plat_mem_replace_anon(uint64_t addr, uint64_t n) { (void)addr, (void)n; return 0; }

int plat_mem_state(uint64_t addr, uint64_t limit, uint64_t *end) {
    MEMORY_BASIC_INFORMATION mbi;
    if (!vm_query(addr, &mbi, PLAT_VM_STATE)) {
        *end = limit;
        return PLAT_MEM_FREE;
    }
    uint64_t e = (uint64_t)(uintptr_t)mbi.BaseAddress + mbi.RegionSize;
    *end = e < limit ? e : limit;
    if (mbi.State == MEM_RESERVE) return PLAT_MEM_RESERVED;
    if (mbi.State != MEM_COMMIT) return PLAT_MEM_FREE;
    DWORD p = mbi.Protect & 0xff;
    return p == PAGE_READWRITE ? PLAT_PROT_RW : p == PAGE_READONLY ? PLAT_PROT_READ : PLAT_PROT_NONE;
}

void plat_mem_prewrite(uint64_t addr, uint64_t n) { (void)addr, (void)n; }   // a watched write costs nothing extra here
void plat_mem_kernel_write(const void *p, size_t n) { (void)p, (void)n; }   // the write watch takes the kernel's writes
// Not on this platform: the lazy write-back stays off.
int plat_mem_seal(uint64_t addr, uint64_t n, int on) { (void)addr, (void)n, (void)on; return 0; }
int plat_mem_access_hook(int (*fn)(uint64_t addr)) { (void)fn; return 0; }

// Windows cannot tell data pages from untouched ones without a scan (platform.h).
uint64_t plat_mem_populated(uint64_t addr, uint64_t n, uint64_t (*runs)[2], uint64_t max) {
    (void)addr, (void)n, (void)runs, (void)max;
    return UINT64_MAX;
}

// Adapted from LAS Recomp runtime/platform/windows.c:40-63 @ da35b83 (MIT, Copyright (c) 2026 Peiikai): GetWriteWatch
// with the reset flag.
uint64_t plat_mem_written(uint64_t addr, uint64_t n, uint64_t *pages, uint64_t max, int reset) {
    if (!max || !n) return 0;
    ULONG_PTR got = (ULONG_PTR)max;
    DWORD gran;
    _Static_assert(sizeof(PVOID) == sizeof(uint64_t), "page addresses are written straight into a uint64_t array");
    int op = plat_op_begin(PLAT_OP_WRITE_WATCH, addr, n);
    UINT r = GetWriteWatch(reset ? WRITE_WATCH_FLAG_RESET : 0, (void *)(uintptr_t)addr, (SIZE_T)n, (PVOID *)pages, &got,
                           &gran);
    plat_op_end(op, 0);
    return r ? UINT64_MAX : got;
}

int plat_mem_has_write_watch(void) { return 1; }

// ---- the lazy heap (DKB)

// The lazily committed heap range (memory.c mem_set_heap_size, <env_prefix>HEAP_LAZY): read by fault_veh without a lock.
static volatile uint64_t lazy_base, lazy_end, lazy_faults;

// The 64 KiB chunks of the lazy heap known to be wholly committed: one bit per chunk from lazy_base, set by lazy_commit
// when it leaves a whole chunk committed and by plat_mem_lazy_mark, read by plat_mem_lazy_run. memory.c mem_touch asks
// the map before it queries the pages itself: a VirtualQuery of a committed page reports the whole run of like pages
// after it, which in the lazy heap reaches tens of MiB, and on the first frame of the Hilltop Layer of Surf Hills the
// replay thread's mem_touch calls for 282 first-use pool imports were 10 of its 28 samples in those imports (a
// DKB_PROFILE_SLOW dump), while every page was already committed by the CPU writes that filled the pools.
// plat_mem_lazy clears the bits of a range that leaves the heap and again of one that joins it, before the new end is
// published: a fault in flight during a shrink may set a bit for a chunk the shrink then decommits, and the clear on
// growth drops it before any caller can ask for that chunk again. All commits in the lazy heap go through lazy_commit or
// mem_touch, which marks what it commits. The map covers 16 GiB from the heap base, the size of memory.c's stack and
// heap block; chunks beyond it are never known.
#define LAZY_CHUNK_SHIFT 16
#define LAZY_MAP_CHUNKS ((16ull << 30) >> LAZY_CHUNK_SHIFT)
static volatile uint64_t lazy_map[LAZY_MAP_CHUNKS / 64];

// Clears the bits of the chunks in [lo, hi), offsets from lazy_base, chunk-aligned.
static void lazy_map_clear(uint64_t lo, uint64_t hi) {
    uint64_t c0 = lo >> LAZY_CHUNK_SHIFT, c1 = hi >> LAZY_CHUNK_SHIFT;
    if (c1 > LAZY_MAP_CHUNKS) c1 = LAZY_MAP_CHUNKS;
    for (uint64_t c = c0; c < c1; c++) __atomic_fetch_and(&lazy_map[c >> 6], ~(1ull << (c & 63)), __ATOMIC_RELAXED);
}

void plat_mem_lazy(uint64_t base, uint64_t size) {
    uint64_t old_base = __atomic_load_n(&lazy_base, __ATOMIC_RELAXED), old_end = __atomic_load_n(&lazy_end, __ATOMIC_RELAXED);
    if (old_base != base) memset((void *)lazy_map, 0, sizeof lazy_map);   // the first call (memory.c never moves the heap)
    else if (base + size < old_end) lazy_map_clear(size, old_end - base);
    else if (base + size > old_end) lazy_map_clear(old_end - base, size);
    __atomic_store_n(&lazy_base, base, __ATOMIC_RELAXED);
    __atomic_store_n(&lazy_end, base + size, __ATOMIC_RELEASE);
    // DKB's runtime set its fault hook before the heap, which installed the handler; the heap needs it on its own too.
    fault_install();
}

// The chunk index of addr in lazy_map, or -1 when addr is outside the heap or the map.
static int64_t lazy_chunk(uint64_t addr) {
    uint64_t lo = __atomic_load_n(&lazy_base, __ATOMIC_RELAXED), hi = __atomic_load_n(&lazy_end, __ATOMIC_ACQUIRE);
    if ((lo & ((1ull << LAZY_CHUNK_SHIFT) - 1)) || addr < lo || addr >= hi) return -1;
    uint64_t c = (addr - lo) >> LAZY_CHUNK_SHIFT;
    return c < LAZY_MAP_CHUNKS ? (int64_t)c : -1;
}

static int lazy_known(int64_t c) {
    return c >= 0 && (__atomic_load_n(&lazy_map[c >> 6], __ATOMIC_ACQUIRE) >> (c & 63) & 1);
}

uint64_t plat_mem_lazy_run(uint64_t a, uint64_t e, int *known) {
    *known = lazy_known(lazy_chunk(a));
    uint64_t x = (a & ~((1ull << LAZY_CHUNK_SHIFT) - 1)) + (1ull << LAZY_CHUNK_SHIFT);
    while (x < e && lazy_known(lazy_chunk(x)) == *known) x += 1ull << LAZY_CHUNK_SHIFT;
    return x < e ? x : e;
}

void plat_mem_lazy_mark(uint64_t a, uint64_t e) {
    for (uint64_t x = a & ~((1ull << LAZY_CHUNK_SHIFT) - 1); x + (1ull << LAZY_CHUNK_SHIFT) <= e; x += 1ull << LAZY_CHUNK_SHIFT) {
        int64_t c = lazy_chunk(x);
        if (c >= 0 && x >= a) __atomic_fetch_or(&lazy_map[c >> 6], 1ull << (c & 63), __ATOMIC_RELEASE);
    }
}

uint64_t plat_mem_lazy_faults(void) { return __atomic_load_n(&lazy_faults, __ATOMIC_RELAXED); }

// The last lazy commit that failed (VirtualAlloc error and address), for the crash report: a failure here is the
// commit limit, and the guest only sees an access violation at a random PC.
static volatile uint64_t lazy_fail_addr;
static volatile uint32_t lazy_fail_err;

uint32_t plat_mem_lazy_failure(uint64_t *addr) {
    if (addr) *addr = __atomic_load_n(&lazy_fail_addr, __ATOMIC_RELAXED);
    return __atomic_load_n(&lazy_fail_err, __ATOMIC_RELAXED);
}

static volatile uint64_t lazy_chunk_sz = 0x10000ull;

void plat_mem_lazy_chunk(uint64_t bytes) {
    if (bytes < 0x10000ull) bytes = 0x10000ull;
    if (bytes > 0x400000ull) bytes = 0x400000ull;
    uint64_t p = 0x10000ull;
    while ((p << 1) <= bytes) p <<= 1;
    __atomic_store_n(&lazy_chunk_sz, p, __ATOMIC_RELEASE);
}

// Commits [x, x+n) as PAGE_READWRITE, retrying briefly on commit-limit failures while a system-managed page file
// grows asynchronously. 1 on success, 0 on failure (recording lazy_fail_addr / lazy_fail_err).
static int lazy_commit_retry(uint64_t x, size_t n) {
    DWORD err = 0;
    int ok = 0;
    for (int t = 0; t < 5 && !ok; t++) {
        if (t) Sleep(20);
        int op = plat_op_begin(PLAT_OP_COMMIT, x, n);
        ok = VirtualAlloc((void *)(uintptr_t)x, n, MEM_COMMIT, PAGE_READWRITE) != NULL;
        if (!ok) err = GetLastError();
        plat_op_end(op, 0);
    }
    if (!ok) {
        __atomic_store_n(&lazy_fail_addr, x, __ATOMIC_RELAXED);
        __atomic_store_n(&lazy_fail_err, (uint32_t)err, __ATOMIC_RELAXED);
        return 0;
    }
    return 1;
}

// Commits the reserved pages (only those: VirtualAlloc over a committed read-only page would make it writable) in the
// chunk around addr (lazy_chunk_sz on a fault, 64 KiB from lazy_fill), clipped to [lo, hi). When the caller already
// queried addr and mbi's reserved run covers the whole clipped chunk (r_lo <= a && r_hi >= e), commit it in one
// VirtualAlloc without another VirtualQuery; otherwise walk [a, e) by region state so lower reserved pages before a
// mid-chunk fault are committed too, and mark every whole 64 KiB chunk inside [a, e) in lazy_map. Check-then-commit is
// not atomic against mem_freeze: a run found reserved here could be frozen over before our VirtualAlloc makes it
// writable. memory.c freeze_locked freezes a region with a reserved hole in the lazy heap (FRZ_HOLES, under
// <env_prefix>FRZ_LAZY=1), so the commit calls lazy_commit_hook before and after it (memory.c lazy_commit_thaw):
// before, it thaws a frozen region over the chunk under frz_lock, and after, it thaws again if a freeze was scanning
// meanwhile (frz_active). The handler therefore takes frz_lock when a region is frozen or a freeze is running, and no
// lock otherwise.
static void (*lazy_commit_hook)(uint64_t addr, uint64_t size, int post);

void plat_mem_lazy_commit_hook(void (*fn)(uint64_t addr, uint64_t size, int post)) {
    __atomic_store_n(&lazy_commit_hook, fn, __ATOMIC_RELEASE);
}

static int lazy_commit_mbi(uint64_t addr, uint64_t lo, uint64_t hi, const MEMORY_BASIC_INFORMATION *mbi) {
    uint64_t chunk = mbi ? __atomic_load_n(&lazy_chunk_sz, __ATOMIC_ACQUIRE) : 0x10000ull;
    uint64_t a = addr & ~(chunk - 1), e = a + chunk;
    if (a < lo) a = lo;
    if (e > hi) e = hi;
    if (a >= e) return 0;
    void (*lch)(uint64_t, uint64_t, int) = __atomic_load_n(&lazy_commit_hook, __ATOMIC_ACQUIRE);
    if (mbi && mbi->State == MEM_RESERVE) {
        uint64_t r_lo = (uint64_t)(uintptr_t)mbi->BaseAddress, r_hi = r_lo + mbi->RegionSize;
        if (r_lo <= a && r_hi >= e) {
            if (lch) lch(a, e - a, 0);
            if (!lazy_commit_retry(a, (size_t)(e - a))) return 0;
            plat_mem_lazy_mark(a, e);
            if (lch) lch(a, e - a, 1);
            return 1;
        }
    }
    int committed = 0;
    for (uint64_t x = a, y; x < e; x = y) {
        MEMORY_BASIC_INFORMATION q;
        if (!vm_query(x, &q, PLAT_VM_LAZY)) return 0;
        y = (uint64_t)(uintptr_t)q.BaseAddress + q.RegionSize;
        if (y > e) y = e;
        if (q.State == MEM_COMMIT) continue;
        if (q.State != MEM_RESERVE) return 0;
        if (!committed && lch) lch(a, e - a, 0);
        if (!lazy_commit_retry(x, (size_t)(y - x))) return 0;
        committed = 1;
    }
    plat_mem_lazy_mark(a, e);
    if (committed && lch) lch(a, e - a, 1);
    return 1;
}

// Commits the reserved lazy-heap pages under [addr, addr + n) for host code that reads guest memory through the
// kernel (ReadProcessMemory fails on a reserved page).
static void lazy_fill(uint64_t addr, uint64_t n) {
    uint64_t hi = __atomic_load_n(&lazy_end, __ATOMIC_ACQUIRE), lo = __atomic_load_n(&lazy_base, __ATOMIC_RELAXED);
    if (!n || addr >= hi || (addr < lo && n <= lo - addr)) return;
    uint64_t start = addr < lo ? lo : addr;
    uint64_t end = n > hi - addr ? hi : addr + n;
    for (uint64_t c = start & ~0xffffull; c < end; c += 0x10000) lazy_commit_mbi(c < lo ? lo : c, lo, hi, NULL);
}

// ---- the fault hooks: both runtimes' families, side by side (platform.h)

static int (*fault_hook)(uint64_t addr);
static int (*lazy_hook)(uint64_t addr);   // plat_mem_lazy_hook (Orbitals): reads too
static int (*watch_fn)(uint64_t addr, uint64_t rip);   // plat_mem_watch_hook: write watches set for diagnostics
static int (*probe_fault)(uint64_t addr, int write, uint64_t rip);
static int (*probe_marked)(uint64_t addr, uint64_t n);
static void (*probe_release)(uint64_t addr, uint64_t n, uintptr_t caller);
static void (*fault_ret_hook)(uint64_t *rip);

_Thread_local int plat_fault_write;   // platform.h: not set here (no read traps on Windows)
_Thread_local uint64_t plat_fault_pc, plat_fault_ret;

void plat_mem_probe_hooks(int (*fault)(uint64_t addr, int write, uint64_t rip), int (*marked)(uint64_t addr, uint64_t n),
                          void (*release)(uint64_t addr, uint64_t n, uintptr_t caller)) {
    probe_marked = marked, probe_release = release;
    __atomic_store_n(&probe_fault, fault, __ATOMIC_RELEASE);
    if (fault) fault_install();
}

void plat_mem_fault_ret_hook(void (*fn)(uint64_t *rip)) {
    __atomic_store_n(&fault_ret_hook, fn, __ATOMIC_RELEASE);
}

// Every access the handler lets run again leaves through here: the fault-return hook (DKB) may send the thread
// elsewhere on its own stack instead of blocking inside the handler.
static LONG fault_continue(EXCEPTION_POINTERS *ep) {
    void (*fn)(uint64_t *) = __atomic_load_n(&fault_ret_hook, __ATOMIC_ACQUIRE);
    if (fn) {
        uint64_t rip = (uint64_t)ep->ContextRecord->Rip;
        fn(&rip);
        ep->ContextRecord->Rip = (DWORD64)rip;
    }
    return EXCEPTION_CONTINUE_EXECUTION;
}

// Registered first, before the crash handler (added with first = 0, so it stays behind this one whichever of the two
// is installed first); no lock. Each runtime installs only its own hooks, and the order keeps
// what each of them saw alone:
//  1. DKB's probe hook (memory.c's guarded PAGE_NOACCESS pages: GPU-owned pages and the read probe's), reads and
//     writes, before anything else: the lazy-heap path below lets a read on a committed page that is not readable go
//     to the crash handler.
//  2. Orbitals' lazy hook (memory.c lazy_fault), reads and writes, anywhere.
//  3. DKB's lazy heap: an access violation inside the lazy heap range on a page that is reserved, or that another
//     thread committed meanwhile, continues (read or write). A PAGE_NOACCESS page (the moved-stack source) still falls
//     through to the crash handler.
//  4. Writes only (ExceptionInformation[0] == 1): Orbitals' watch hook, which also gets the faulting instruction, then
//     the fault hook of both. Reads are not trapped there (plat_mem_poke cannot, so memory.c sets no read traps).
// Before all of them, the guest window (win32_window.c window_fault: its tables' commit on touch, the core's own faults,
// then the application's access hook), as platform.h orders the faults. It rewrites Rip itself through the window's
// resume hook, so a fault it takes does not also go through fault_continue (the old interface's fault-return hook).
// The sampler has a local SEH scope. Leave its read faults to that scope while its target is suspended.
static _Thread_local int sampling_unwind;
void plat_win32_sampling_unwind(int active) { sampling_unwind = active; }

static LONG CALLBACK fault_veh(EXCEPTION_POINTERS *ep) {
    if (sampling_unwind) return EXCEPTION_CONTINUE_SEARCH;
    const EXCEPTION_RECORD *er = ep->ExceptionRecord;
    if (er->ExceptionCode != EXCEPTION_ACCESS_VIOLATION || er->NumberParameters < 2) return EXCEPTION_CONTINUE_SEARCH;
    if (window_fault(ep)) return EXCEPTION_CONTINUE_EXECUTION;
    uint64_t a = (uint64_t)er->ExceptionInformation[1];
    ULONG_PTR kind = er->ExceptionInformation[0];   // 0 read, 1 write, 8 execute
    int (*pf)(uint64_t, int, uint64_t) = __atomic_load_n(&probe_fault, __ATOMIC_ACQUIRE);
    if (pf && kind <= 1 && pf(a, (int)kind, (uint64_t)ep->ContextRecord->Rip)) return fault_continue(ep);
    int (*lzh)(uint64_t) = __atomic_load_n(&lazy_hook, __ATOMIC_ACQUIRE);
    if (lzh && kind <= 1 && lzh(a)) return fault_continue(ep);
    uint64_t hi = __atomic_load_n(&lazy_end, __ATOMIC_ACQUIRE), lo = __atomic_load_n(&lazy_base, __ATOMIC_RELAXED);
    if (kind <= 1 && a >= lo && a < hi) {
        MEMORY_BASIC_INFORMATION mbi;
        if (vm_query(a, &mbi, PLAT_VM_LAZY)) {
            int ok = 0;
            if (mbi.State == MEM_RESERVE) {
                ok = lazy_commit_mbi(a, lo, hi, &mbi);
                __atomic_add_fetch(&lazy_faults, 1, __ATOMIC_RELAXED);
                if (ok) return fault_continue(ep);
                if (!vm_query(a, &mbi, PLAT_VM_LAZY)) mbi.State = 0;   // commit failed: check if a concurrent thread committed it
            }
            if (mbi.State == MEM_COMMIT && !(mbi.Protect & PAGE_GUARD)) {
                DWORD p = mbi.Protect & 0xff;
                if (p == PAGE_READWRITE || (p == PAGE_READONLY && kind == 0)) return fault_continue(ep);
            }
        }
    }
    if (kind != 1) return EXCEPTION_CONTINUE_SEARCH;
    int (*wf)(uint64_t, uint64_t) = __atomic_load_n(&watch_fn, __ATOMIC_ACQUIRE);
    if (wf && wf(a, (uint64_t)ep->ContextRecord->Rip)) return fault_continue(ep);
    int (*fh)(uint64_t) = __atomic_load_n(&fault_hook, __ATOMIC_ACQUIRE);
    return fh && fh(a) ? fault_continue(ep) : EXCEPTION_CONTINUE_SEARCH;
}

void fault_install(void) {
    static volatile LONG done;
    if (!InterlockedExchange(&done, 1)) AddVectoredExceptionHandler(1, fault_veh);
}

void plat_mem_lazy_hook(int (*fn)(uint64_t addr)) {
    __atomic_store_n(&lazy_hook, fn, __ATOMIC_RELEASE);
    fault_install();
}

void plat_mem_fault_hook(int (*fn)(uint64_t addr)) {
    __atomic_store_n(&fault_hook, fn, __ATOMIC_RELEASE);
    fault_install();
}

void plat_mem_watch_hook(int (*fn)(uint64_t addr, uint64_t rip)) {
    __atomic_store_n(&watch_fn, fn, __ATOMIC_RELEASE);
    fault_install();
}

// ---- crashes

static void (*crash_fn)(const PlatCrash *c);
static void (*foreign_fn)(const char *line);
static volatile LONG foreign_n;

// The game code library's module (plat_config.game_module + ".dll"), NULL when there is none or it is not loaded.
static HMODULE game_handle(void) {
    wchar_t w[256];
    if (!plat_config.game_module || !*plat_config.game_module) return NULL;
    _snwprintf(w, 256, L"%hs.dll", plat_config.game_module);
    w[255] = 0;
    return GetModuleHandleW(w);
}

// PlatCrash.module for a fault in module at (NULL: in none): NULL in this executable (DKB's runtime looks up the lifted
// function only then; Orbitals' prints its executable's name for NULL), plat_config.game_module in the game code
// library, "no module" in none, else the module's file name (into buf).
static const char *crash_module(HMODULE at, HMODULE exe, HMODULE game, char *buf, size_t cap) {
    if (!at) return "no module";
    if (at == exe) return NULL;
    if (game && at == game) return plat_config.game_module;
    char full[MAX_PATH];
    DWORD n = GetModuleFileNameA(at, full, sizeof full);
    const char *base = n ? strrchr(full, '\\') : NULL;
    snprintf(buf, cap, "%s", base ? base + 1 : n ? full : "unknown module");
    return buf;
}

// One line for a fault in another module (plat_foreign_fault_hook): where, what, and the first frame of ours below it.
static void foreign_fault(EXCEPTION_POINTERS *ep, const char *what, HMODULE at, HMODULE exe, HMODULE game) {
    if (!foreign_fn || InterlockedIncrement(&foreign_n) > 16) return;
    uintptr_t rip = (uintptr_t)ep->ContextRecord->Rip;
    char name[64] = "?";
    MODULEINFO mi = {0};
    GetModuleBaseNameA(GetCurrentProcess(), at, name, sizeof name);
    GetModuleInformation(GetCurrentProcess(), at, &mi, sizeof mi);
    char acc[64] = "";
    if (ep->ExceptionRecord->ExceptionCode == EXCEPTION_ACCESS_VIOLATION && ep->ExceptionRecord->NumberParameters >= 2)
        snprintf(acc, sizeof acc, ", %s %#llx", ep->ExceptionRecord->ExceptionInformation[0] ? "writing" : "reading",
                 (unsigned long long)ep->ExceptionRecord->ExceptionInformation[1]);
    // our first frame: the dispatcher's frames, then the faulting one and its callers (x64 unwinds through
    // KiUserExceptionDispatcher)
    void *frames[48];
    USHORT n = RtlCaptureStackBackTrace(0, 48, frames, NULL);
    char ours[96] = "none";
    for (USHORT i = 0; i < n; i++) {
        HMODULE m = NULL;
        uintptr_t pc = (uintptr_t)frames[i];
        if (pc == rip || !GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                                             GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, (LPCWSTR)pc, &m))
            continue;
        if (m != exe && (!game || m != game)) continue;
        MODULEINFO om = {0};
        GetModuleInformation(GetCurrentProcess(), m, &om, sizeof om);
        snprintf(ours, sizeof ours, "%s+%#llx", m == exe ? plat_config.exe_name : plat_config.game_module,
                 (unsigned long long)(pc - (uintptr_t)om.lpBaseOfDll));
        if (m == game) break;   // the game code's frame names the lifted function; an exe frame may be the VEH's
    }
    char line[320];
    snprintf(line, sizeof line, "crash: %s (%#lx) in %s+%#llx%s, thread %lu; first frame of ours %s (left to that "
             "module's handler: a process that ends here was this)", what, ep->ExceptionRecord->ExceptionCode, name,
             (unsigned long long)(rip - (uintptr_t)mi.lpBaseOfDll), acc, GetCurrentThreadId(), ours);
    foreign_fn(line);
}

void plat_foreign_fault_hook(void (*fn)(const char *line)) { foreign_fn = fn; }

// The handlers copy the faulting host context before calling runtime code. Kept thread-local: the crash reporter runs
// synchronously on the faulting thread and must not inspect a CONTEXT after the handler returns.
static _Thread_local uint64_t crash_host_regs[16];
static _Thread_local uint8_t crash_host_insn[16];
static _Thread_local uint32_t crash_host_insn_n;
static _Thread_local uint64_t crash_host_stack[32];
static _Thread_local uint32_t crash_host_stack_n;
static _Thread_local int crash_host_context_valid;

int plat_crash_host_context(uint64_t regs[16], uint8_t insn[16], uint32_t *insn_n,
                            uint64_t stack[32], uint32_t *stack_n) {
    if (!crash_host_context_valid) return 0;
    memcpy(regs, crash_host_regs, sizeof crash_host_regs);
    memcpy(insn, crash_host_insn, sizeof crash_host_insn);
    memcpy(stack, crash_host_stack, sizeof crash_host_stack);
    *insn_n = crash_host_insn_n;
    *stack_n = crash_host_stack_n;
    return 1;
}

static void capture_host_context(const CONTEXT *ctx) {
    uintptr_t rip = (uintptr_t)ctx->Rip;
    crash_host_regs[0] = ctx->Rax; crash_host_regs[1] = ctx->Rcx;
    crash_host_regs[2] = ctx->Rdx; crash_host_regs[3] = ctx->Rbx;
    crash_host_regs[4] = ctx->Rsp; crash_host_regs[5] = ctx->Rbp;
    crash_host_regs[6] = ctx->Rsi; crash_host_regs[7] = ctx->Rdi;
    crash_host_regs[8] = ctx->R8;  crash_host_regs[9] = ctx->R9;
    crash_host_regs[10] = ctx->R10; crash_host_regs[11] = ctx->R11;
    crash_host_regs[12] = ctx->R12; crash_host_regs[13] = ctx->R13;
    crash_host_regs[14] = ctx->R14; crash_host_regs[15] = ctx->R15;
    crash_host_insn_n = 0;
    SIZE_T insn_got = 0;
    if (ReadProcessMemory(GetCurrentProcess(), (const void *)rip, crash_host_insn, sizeof crash_host_insn, &insn_got))
        crash_host_insn_n = (uint32_t)insn_got;
    crash_host_stack_n = 0;
    SIZE_T stack_got = 0;
    if (ctx->Rsp && !(ctx->Rsp & 7) &&
        ReadProcessMemory(GetCurrentProcess(), (const void *)ctx->Rsp, crash_host_stack, sizeof crash_host_stack,
                          &stack_got))
        crash_host_stack_n = (uint32_t)(stack_got / sizeof(uint64_t));
    crash_host_context_valid = 1;
}

// ---- minidumps of crashes (DKB)
// logs\crash-<pid>-<tick>.dmp beside the executable: thread stacks, registers and the module list, no heap (a few MiB).
// MiniDumpWriteDump runs on a thread of its own, so a crash with a used-up stack (stack overflow) still gets one.
// dbghelp.dll is loaded when the crash handler is installed (plat_crash_hook), not at the crash: a crash under the
// loader lock (in a driver's DllMain, say) would block a LoadLibrary there. The dump holds stack memory with
// game-derived data: it stays on this machine like the logs, and is only ever sent privately, when asked for.
typedef BOOL(WINAPI *MiniDumpWriteDumpFn)(HANDLE, DWORD, HANDLE, int, void *, void *, void *);
static MiniDumpWriteDumpFn dump_write;   // MiniDumpWriteDump, or NULL when dbghelp.dll is missing
#define DUMP_WAIT_MS 5000                // how long the crashing thread waits for its dump before it exits
#define DUMP_KEEP 5                      // crash dumps kept in logs\ (the newest), counting the next one
typedef struct {
    DWORD thread_id;
    EXCEPTION_POINTERS *ep;    // NULL for abort and invalid parameter, which raise no exception
    wchar_t path[MAX_PATH];
    wchar_t partial[MAX_PATH];   // path + ".partial": the dump is written here and renamed to path when complete
    BOOL ok;
} DumpJob;
// MINIDUMP_EXCEPTION_INFORMATION (dbghelp.h), declared here to keep the header out. dbghelp.h declares it under
// pack(4), so the pointer is at offset 4: with natural alignment MiniDumpWriteDump fails with ERROR_NOACCESS.
#pragma pack(push, 4)
typedef struct {
    DWORD ThreadId;
    EXCEPTION_POINTERS *ExceptionPointers;
    BOOL ClientPointers;
} DumpExceptionInfo;
#pragma pack(pop)
_Static_assert(sizeof(DumpExceptionInfo) == 16, "MINIDUMP_EXCEPTION_INFORMATION is 16 bytes under pack(4)");
#define DUMP_TYPE (0x00000000 | 0x00000020 | 0x00001000)   // MiniDumpNormal | WithUnloadedModules | WithThreadInfo

static DWORD WINAPI dump_thread(void *arg) {
    DumpJob *j = arg;
    MiniDumpWriteDumpFn write = dump_write;
    if (!write) return 0;
    HANDLE f = CreateFileW(j->partial, GENERIC_WRITE, 0, NULL, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
    if (f == INVALID_HANDLE_VALUE) return 0;
    DumpExceptionInfo ei = {j->thread_id, j->ep, FALSE};
    j->ok = write(GetCurrentProcess(), GetCurrentProcessId(), f, DUMP_TYPE, j->ep ? &ei : NULL, NULL, NULL);
    CloseHandle(f);
    // A dump the crashing thread gave up waiting for keeps writing until exit: a .partial file never looks complete.
    if (j->ok) j->ok = MoveFileExW(j->partial, j->path, MOVEFILE_REPLACE_EXISTING);
    if (!j->ok) DeleteFileW(j->partial);
    return 0;
}

// Writes the minidump for the crash on the calling thread; its UTF-8 path, or NULL. Once per process.
static const char *write_crash_dump(EXCEPTION_POINTERS *ep) {
    static DumpJob job;
    static char path8[MAX_PATH * 3];
    static volatile LONG once;
    if (InterlockedExchange(&once, 1)) return NULL;
    wchar_t exe[MAX_PATH];
    DWORD n = GetModuleFileNameW(NULL, exe, MAX_PATH);
    if (!n || n >= MAX_PATH) return NULL;
    wchar_t *slash = wcsrchr(exe, L'\\');
    if (!slash) return NULL;
    *slash = 0;
    _snwprintf(job.path, MAX_PATH, L"%ls\\logs", exe);
    CreateDirectoryW(job.path, NULL);
    _snwprintf(job.path, MAX_PATH, L"%ls\\logs\\crash-%lu-%llu.dmp", exe, GetCurrentProcessId(),
               (unsigned long long)GetTickCount64());
    job.path[MAX_PATH - 1] = 0;
    _snwprintf(job.partial, MAX_PATH, L"%ls.partial", job.path);
    job.partial[MAX_PATH - 1] = 0;
    job.thread_id = GetCurrentThreadId();
    job.ep = ep;
    HANDLE t = CreateThread(NULL, 1 << 20, dump_thread, &job, 0, NULL);
    if (!t) return NULL;
    // A dump not written by then is given up; the report is already logged. If MiniDumpWriteDump suspends this waiting
    // thread, the timeout cannot fire and the process hangs, but only after the report is in the log.
    WaitForSingleObject(t, DUMP_WAIT_MS);
    CloseHandle(t);
    if (!job.ok || !WideCharToMultiByte(CP_UTF8, 0, job.path, -1, path8, sizeof path8, NULL, NULL)) return NULL;
    return path8;
}

// The exception of the crash being reported, for plat_crash_dump (NULL for abort and invalid parameter).
static _Thread_local EXCEPTION_POINTERS *crash_ep;   // per thread: two threads can crash at once

// The report is logged first and the dump written after: MiniDumpWriteDump suspends the other threads and can block on
// a lock one of them holds (a heap corruption inside HeapAlloc), and the report is what a player has to attach.
const char *plat_crash_dump(void) { return write_crash_dump(crash_ep); }

static const char *exception_name(DWORD code) {
    return code == EXCEPTION_ACCESS_VIOLATION ? "access violation"
         : code == EXCEPTION_ILLEGAL_INSTRUCTION ? "illegal instruction"
         : code == EXCEPTION_INT_DIVIDE_BY_ZERO ? "integer division by zero"
         : code == EXCEPTION_PRIV_INSTRUCTION ? "privileged instruction"
         : code == EXCEPTION_STACK_OVERFLOW ? "stack overflow"
         : code == EXCEPTION_IN_PAGE_ERROR ? "in-page error" : NULL;
}

// The last chance (DKB): an exception no handler took, in any module (a driver, a Vulkan layer, a C++ runtime throw
// nobody caught). Without this the process ends with the exception code and no report; with it the report names the
// module.
static LONG WINAPI crash_unhandled(EXCEPTION_POINTERS *ep) {
    DWORD code = ep->ExceptionRecord->ExceptionCode;
    uintptr_t rip = (uintptr_t)ep->ContextRecord->Rip;
    static char what[96], module[MAX_PATH];
    const char *name = exception_name(code);
    if (name) snprintf(what, sizeof what, "unhandled %s", name);
    else snprintf(what, sizeof what, "unhandled exception %#lx", (unsigned long)code);
    capture_host_context(ep->ContextRecord);
    HMODULE h = NULL;
    if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                            (LPCWSTR)rip, &h))
        h = NULL;
    PlatCrash c = {what, (uint32_t)code, rip, h ? rip - (uintptr_t)h : rip, -1, 0};
    c.module = crash_module(h, GetModuleHandleW(NULL), game_handle(), module, sizeof module);
    uintptr_t sp = (uintptr_t)ep->ContextRecord->Rsp;   // a wild call left its return address there
    if (!h && sp && !(sp & 7) && plat_mem_readable(sp, 8)) c.ret = *(const uintptr_t *)sp;
    if (code == EXCEPTION_ACCESS_VIOLATION && ep->ExceptionRecord->NumberParameters >= 2)
        c.access = (int)ep->ExceptionRecord->ExceptionInformation[0], c.addr = ep->ExceptionRecord->ExceptionInformation[1];
    crash_ep = ep;
    if (crash_fn) crash_fn(&c);
    return EXCEPTION_CONTINUE_SEARCH;
}

// First chance: a fault in this executable, the game code library or no module at all (a jump to a wild address) is
// reported at once. Faults in other modules (drivers) are left to the handler that expects them, with a line to the
// foreign-fault hook; one nobody handles reaches crash_unhandled.
static LONG CALLBACK crash_veh(EXCEPTION_POINTERS *ep) {
    if (sampling_unwind) return EXCEPTION_CONTINUE_SEARCH;
    DWORD code = ep->ExceptionRecord->ExceptionCode;
    const char *what = exception_name(code);
    if (!what) return EXCEPTION_CONTINUE_SEARCH;
    uintptr_t rip = (uintptr_t)ep->ContextRecord->Rip;
    capture_host_context(ep->ContextRecord);
    HMODULE at = NULL, exe = GetModuleHandleW(NULL), game = game_handle();
    int in_module = GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                                       (LPCWSTR)rip, &at);
    if (in_module && at != exe && (!game || at != game)) {
        foreign_fault(ep, what, at, exe, game);
        return EXCEPTION_CONTINUE_SEARCH;
    }
    MODULEINFO mi = {0};
    if (in_module) GetModuleInformation(GetCurrentProcess(), at, &mi, sizeof mi);
    PlatCrash c = {what, (uint32_t)code, rip, in_module ? rip - (uintptr_t)mi.lpBaseOfDll : rip, -1, 0};
    c.module = crash_module(in_module ? at : NULL, exe, game, NULL, 0);
    uintptr_t sp = (uintptr_t)ep->ContextRecord->Rsp;   // a wild call left its return address there
    if (!in_module && sp && !(sp & 7) && plat_mem_readable(sp, 8)) c.ret = *(const uintptr_t *)sp;
    if (code == EXCEPTION_ACCESS_VIOLATION && ep->ExceptionRecord->NumberParameters >= 2)
        c.access = (int)ep->ExceptionRecord->ExceptionInformation[0], c.addr = ep->ExceptionRecord->ExceptionInformation[1];
    crash_ep = ep;
    if (crash_fn) crash_fn(&c);
    return EXCEPTION_CONTINUE_SEARCH;
}

// abort() and an invalid parameter to a C runtime function raise no exception: the C runtime ends the process with
// 0xc0000409 after calling the SIGABRT or invalid-parameter handler (Orbitals #310 died in ucrtbase.dll with an empty
// log while warming up). The report names the host frames in this executable and the game code library; the innermost
// is the caller of abort (assert) or of the C runtime function, and rip, offset and module are that frame's. Skipped
// frames: this function and the handler that called it.
__attribute__((noinline)) static void crash_from_runtime(const char *what, uint32_t code) {
    PlatCrash c = {what, code, 0, 0, -1, 0};
    void *f[62];
    USHORT n = RtlCaptureStackBackTrace(2, 62, f, NULL);
    HMODULE exe = GetModuleHandleW(NULL), game = game_handle(), first = NULL;
    for (USHORT i = 0; i < n && c.nframes < (int)(sizeof c.frames / sizeof *c.frames); i++) {
        HMODULE at = NULL;
        if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                                (LPCWSTR)f[i], &at) || (at != exe && (!game || at != game)))
            continue;
        if (!c.nframes) first = at;
        c.frames[c.nframes++] = (uintptr_t)f[i];
    }
    if (c.nframes) {
        MODULEINFO mi = {0};
        GetModuleInformation(GetCurrentProcess(), first, &mi, sizeof mi);
        c.rip = c.frames[0], c.offset = c.rip - (uintptr_t)mi.lpBaseOfDll;
        c.module = crash_module(first, exe, game, NULL, 0);
    }
    crash_ep = NULL;
    crash_host_context_valid = 0;
    if (crash_fn) crash_fn(&c);
}

static void abort_signal(int sig) { crash_from_runtime("abort", (uint32_t)sig); }

// A time out of localtime_s's range, a null stream...
static void invalid_parameter(const wchar_t *expr, const wchar_t *func, const wchar_t *file, unsigned line,
                              uintptr_t reserved) {
    (void)expr, (void)func, (void)file, (void)line, (void)reserved;   // NULL and 0 in the release C runtime
    crash_from_runtime("C runtime invalid parameter", 0xc0000409u);
}

// Deletes the oldest crash-*.dmp in logs\ beside the executable until DUMP_KEEP - 1 are left (a leftover .partial
// counts), so the next crash's dump makes DUMP_KEEP. Run at start, never during a crash.
static void prune_crash_dumps(void) {
    wchar_t dir[MAX_PATH], pat[MAX_PATH], path[MAX_PATH];
    DWORD n = GetModuleFileNameW(NULL, dir, MAX_PATH);
    wchar_t *slash = n && n < MAX_PATH ? wcsrchr(dir, L'\\') : NULL;
    if (!slash) return;
    *slash = 0;
    _snwprintf(pat, MAX_PATH, L"%ls\\logs\\crash-*.dmp*", dir);
    pat[MAX_PATH - 1] = 0;
    for (;;) {
        WIN32_FIND_DATAW fd;
        HANDLE h = FindFirstFileW(pat, &fd);
        if (h == INVALID_HANDLE_VALUE) return;
        int count = 0;
        FILETIME oldest = {0};
        wchar_t name[MAX_PATH] = L"";
        do {
            if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) continue;
            count++;
            if (!name[0] || CompareFileTime(&fd.ftLastWriteTime, &oldest) < 0)
                oldest = fd.ftLastWriteTime, wcsncpy(name, fd.cFileName, MAX_PATH - 1), name[MAX_PATH - 1] = 0;
        } while (FindNextFileW(h, &fd));
        FindClose(h);
        if (count < DUMP_KEEP) return;
        _snwprintf(path, MAX_PATH, L"%ls\\logs\\%ls", dir, name);
        path[MAX_PATH - 1] = 0;
        if (!DeleteFileW(path)) return;
    }
}

void plat_crash_hook(void (*fn)(const PlatCrash *c)) {
    crash_fn = fn;
    static volatile LONG done;
    if (InterlockedExchange(&done, 1)) return;   // the handlers once; fn may change
    HMODULE dbg = LoadLibraryExW(L"dbghelp.dll", NULL, LOAD_LIBRARY_SEARCH_SYSTEM32);
    dump_write = dbg ? (MiniDumpWriteDumpFn)(void *)GetProcAddress(dbg, "MiniDumpWriteDump") : NULL;
    prune_crash_dumps();
    AddVectoredExceptionHandler(0, crash_veh);
    SetUnhandledExceptionFilter(crash_unhandled);
    signal(SIGABRT, abort_signal);
    _set_invalid_parameter_handler(invalid_parameter);
}

// A fresh process gets a fresh layout: Windows places DLLs, heaps and thread stacks at random addresses. The parent
// waits and exits with the child's code.
void plat_reexec(void) {
    fflush(stdout);
    fflush(stderr);
    STARTUPINFOW si = {.cb = sizeof si};
    PROCESS_INFORMATION pi;
    wchar_t *cmd = _wcsdup(GetCommandLineW());   // CreateProcessW may write its command line
    wchar_t exe[WPATH];   // this executable by its path: the command line's first word may name another
    DWORD len = GetModuleFileNameW(NULL, exe, WPATH);
    if (!cmd || !len || len >= WPATH || !CreateProcessW(exe, cmd, NULL, NULL, TRUE, 0, NULL, NULL, &si, &pi)) {
        fprintf(stderr, "FATAL: re-running the process failed (error %lu)\n", GetLastError());
        ExitProcess(70);
    }
    CloseHandle(pi.hThread);
    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD code = 70;
    GetExitCodeProcess(pi.hProcess, &code);
    ExitProcess(code);
}

int plat_mem_read(uint64_t addr, void *out, size_t n) {
    lazy_fill(addr, n);
    if (probe_release) probe_release(addr, n, (uintptr_t)__builtin_return_address(0));   // the kernel reads it
    SIZE_T got = 0;
    return ReadProcessMemory(GetCurrentProcess(), (const void *)(uintptr_t)addr, out, n, &got) && got == n;
}

int plat_mem_readable(uint64_t addr, uint64_t n) {
    if (n > UINT64_MAX - addr) return 0;
    for (uint64_t a = addr, end = addr + n; a < end || a == addr;) {
        MEMORY_BASIC_INFORMATION mbi;
        if (!vm_query(a, &mbi, PLAT_VM_READABLE)) return 0;
        // A reserved page of the lazy heap reads as zero: the CPU's first read commits it (fault_veh).
        int lazy = mbi.State == MEM_RESERVE && a >= __atomic_load_n(&lazy_base, __ATOMIC_RELAXED) &&
                   a < __atomic_load_n(&lazy_end, __ATOMIC_ACQUIRE);
        if (!lazy && mbi.State != MEM_COMMIT) return 0;
        if (!lazy && (mbi.Protect & (PAGE_NOACCESS | PAGE_GUARD))) {
            uint64_t re = (uint64_t)(uintptr_t)mbi.BaseAddress + mbi.RegionSize, e2 = re < end ? re : end;
            if ((mbi.Protect & PAGE_GUARD) || !probe_marked || !probe_marked(a, e2 > a ? e2 - a : 1)) return 0;
        }
        a = (uint64_t)(uintptr_t)mbi.BaseAddress + mbi.RegionSize;
        // A reserved region can run past the lazy heap's end; clip so the part beyond is judged on its own.
        if (lazy && a > __atomic_load_n(&lazy_end, __ATOMIC_ACQUIRE)) a = __atomic_load_n(&lazy_end, __ATOMIC_ACQUIRE);
        if (a >= end) return 1;
    }
    return 1;
}

void *plat_aligned_alloc(size_t size, size_t align) { return _aligned_malloc(size, align); }
void plat_aligned_free(void *p) { _aligned_free(p); }

// Faults go to the vectored handlers above, which run before any unhandled-exception filter a library sets: nothing to
// save or restore (platform.h).
PlatHandlers *plat_handlers_save(void) { return NULL; }
int plat_handlers_restore(PlatHandlers *h) { (void)h; return 0; }
