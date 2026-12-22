// SPDX-License-Identifier: GPL-3.0-or-later
// From Orbitals runtime/platform/darwin_mem.c @ c7036a4 (+ working tree 2026-11-29) and DKB Recomp runtime/platform/darwin.c @ 465a0f1.
// macOS implementation of platform.h, virtual memory and the fault handler (the parts: darwin_int.h).
//
// Two things differ from Linux in ways the rest of the runtime sees:
// - Host pages are 16 KiB, guest pages 4 KiB. pstate keeps one byte per guest page, and a change is applied to the
//   host pages it touches with the strongest permission among their guest pages, so nothing another guest page still
//   uses gets sealed. A guest page made read-only or inaccessible next to a read-write one stays writable: a frozen
//   region (memory.c) that shares a host page with a writable one is not seen thawing.
// - No userfaultfd and no PAGEMAP_SCAN: writes into watched reservations are tracked by write protection instead
//   (wstate, ww_fault): a host page is armed read-only, its first write faults and marks the guest pages of that host
//   page written, and plat_mem_written reports and re-arms them. Nothing writes through the page protection
//   (plat_mem_poke reports 0, so memory.c keeps its read traps off and copies GPU writes back at the fence).
#define _DARWIN_C_SOURCE
#include <crt_externs.h>
#include <dlfcn.h>
#include <errno.h>
#include <execinfo.h>
#include <limits.h>
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#include "platform.h"
#include "darwin_int.h"
#include "mem_discard.h"

// ---- virtual memory. Reservations are fixed-address Mach allocations made inaccessible; commit and protect change
// pstate and the host protection. Decommit gives whole host pages back (a fresh allocation over them reads zero) and
// zeroes the guest pages of the partly covered host pages at the ends in place.

#define PG 4096ull
#define HPG ((uint64_t)DARWIN_HOST_PAGE)
// The guest window is [512 GiB, 1 TiB) (shared-platform-plan.md: one host window for every OS); pstate and wstate
// cover everything below its end, 256 MiB each of address space, touched only where reservations are.
#define PS_LIMIT (1ull << 40)
enum { PS_FREE, PS_RESERVED, PS_NONE, PS_READ, PS_RW };   // PS_NONE.. are committed: PLAT_PROT_* + PS_NONE
static uint8_t *pstate;
static PlatMutex vm_lock = PLAT_MUTEX_INIT;

// Write watch, one byte per guest page: W_WATCH in a reservation made with watch, W_DIRTY written since it was last
// reported with reset; W_ARMED on the first guest page of a host page: that host page is write-protected for the
// watch, so its next write faults (ww_fault). Why: without it plat_mem_written said "untracked" and the back end hashed
// every texture's storage at each submission and copied whole shadow pools (62 GB per 600 frames at the title); in the
// first 3D area that read back the gigabytes of GPU pool storage macOS had swapped out, 4 fps (28/11/2026).
enum { W_WATCH = 1, W_DIRTY = 2, W_ARMED = 4, W_REUSABLE = 8 };
static uint8_t *wstate;
static int advised_reusable;
static void fault_install(void);   // below: the handler must be in place before a page is armed

static int vm_init(void) {   // vm_lock held
    if (pstate) return 1;
    void *p = mmap(NULL, (size_t)(PS_LIMIT / PG), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    void *w = mmap(NULL, (size_t)(PS_LIMIT / PG), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED || w == MAP_FAILED) {
        if (p != MAP_FAILED) munmap(p, (size_t)(PS_LIMIT / PG));
        if (w != MAP_FAILED) munmap(w, (size_t)(PS_LIMIT / PG));
        return 0;
    }
    wstate = w;   // anonymous memory reads zero, which is PS_FREE and no watch; mapped as touched
    __atomic_store_n(&pstate, (uint8_t *)p, __ATOMIC_RELEASE);
    return 1;
}

// The host protection of the host page at h: the strongest among its guest pages, without write while it is armed.
static vm_prot_t host_prot(uint64_t h) {
    uint8_t best = PS_NONE;
    for (uint64_t g = h; g < h + HPG; g += PG)
        if (pstate[g / PG] > best) best = pstate[g / PG];
    if (best == PS_RW && (wstate[h / PG] & W_ARMED)) best = PS_READ;
    return best == PS_RW ? VM_PROT_READ | VM_PROT_WRITE : best == PS_READ ? VM_PROT_READ : VM_PROT_NONE;
}

// Applies host_prot to the host pages [h0, h1), one call per run with the same protection. vm_lock held.
static int hp_apply(uint64_t h0, uint64_t h1) {
    for (uint64_t h = h0; h < h1;) {
        vm_prot_t p = host_prot(h);
        uint64_t e = h + HPG;
        while (e < h1 && host_prot(e) == p) e += HPG;
        if (mach_vm_protect(mach_task_self(), h, e - h, FALSE, p) != KERN_SUCCESS) return 0;
        h = e;
    }
    return 1;
}

// Sets the guest pages [addr, addr + n) to v and makes the host pages they touch match, one call per run of host
// pages that ends up with the same protection. vm_lock held.
static int ps_apply(uint64_t addr, uint64_t n, uint8_t v) {
    if (!pstate || addr >= PS_LIMIT || n > PS_LIMIT - addr) return 0;
    n = (n + (addr & (PG - 1)) + PG - 1) & ~(PG - 1);
    addr &= ~(PG - 1);
    uint64_t h0 = addr & ~(HPG - 1), h1 = (addr + n + HPG - 1) & ~(HPG - 1);
    // Watched pages: newly committed ones start unwritten and armed, as Linux's write-protected unpopulated pages;
    // pages that stop being committed are no longer written
    if (wstate[addr / PG] & W_WATCH || wstate[(addr + n - PG) / PG] & W_WATCH) {
        for (uint64_t g = addr; g < addr + n; g += PG)
            if (wstate[g / PG] & W_WATCH && (pstate[g / PG] < PS_NONE || v < PS_NONE))
                wstate[g / PG] &= (uint8_t)~W_DIRTY;
        if (v >= PS_NONE)
            for (uint64_t h = h0; h < h1; h += HPG)
                if (wstate[h / PG] & W_WATCH) wstate[h / PG] |= W_ARMED;
    }
    memset(pstate + addr / PG, v, (size_t)(n / PG));
    return hp_apply(h0, h1);
}

// A write fault at addr on an armed host page of a watched reservation that the guest may write: its guest pages
// written, the host page writable again; 1 when it was one (the write runs again). From the signal handler; vm_lock
// keeps it apart from plat_mem_written's reset (the faulting thread never holds vm_lock while it writes guest memory).
static int ww_fault(uint64_t addr) {
    if (!wstate || addr >= PS_LIMIT || !(wstate[addr / PG] & W_WATCH)) return 0;
    uint64_t h = addr & ~(HPG - 1);
    plat_mutex_lock(&vm_lock);
    int ok = 0;
    if (pstate[addr / PG] == PS_RW) {
        if (wstate[h / PG] & W_ARMED) {
            wstate[h / PG] &= (uint8_t)~W_ARMED;
            for (uint64_t g = h; g < h + HPG; g += PG)
                if (pstate[g / PG] == PS_RW && wstate[g / PG] & W_WATCH) wstate[g / PG] |= W_DIRTY;
            ok = mach_vm_protect(mach_task_self(), h, HPG, FALSE, host_prot(h)) == KERN_SUCCESS;
        } else {
            ok = 1;   // another thread disarmed it first: the write runs again
        }
    }
    plat_mutex_unlock(&vm_lock);
    return ok;
}

int plat_mem_reserve(uint64_t addr, uint64_t n, int watch) {
    if (!n || (addr | n) & (HPG - 1)) return 0;   // whole host pages: a reservation owns its Mach allocation alone
    plat_mutex_lock(&vm_lock);
    int ok = 0;
    if (vm_init() && addr < PS_LIMIT && n <= PS_LIMIT - addr) {
        mach_vm_address_t a = addr;
        kern_return_t kr = mach_vm_allocate(mach_task_self(), &a, n, VM_FLAGS_FIXED);
        if (kr == KERN_SUCCESS && a != addr) {
            mach_vm_deallocate(mach_task_self(), a, n);   // a fixed allocation stays put; never keep one elsewhere
        } else if (kr == KERN_SUCCESS) {
            if (watch) fault_install();
            memset(wstate + addr / PG, watch ? W_WATCH : 0, (size_t)(n / PG));
            ok = mach_vm_protect(mach_task_self(), addr, n, FALSE, VM_PROT_NONE) == KERN_SUCCESS &&
                 ps_apply(addr, n, PS_RESERVED);
            if (!ok) {
                memset(pstate + addr / PG, PS_FREE, (size_t)(n / PG));
                memset(wstate + addr / PG, 0, (size_t)(n / PG));
                mach_vm_deallocate(mach_task_self(), addr, n);
            }
        }
    }
    plat_mutex_unlock(&vm_lock);
    return ok;
}

// The lowest hole of [lo, hi) that holds size bytes at an align boundary and is not mapped by anyone (our own
// reservations included: mach_vm_region lists them). *at gets the candidate; 0 when none fits. vm_lock held.
static int find_hole(uint64_t lo, uint64_t hi, uint64_t size, uint64_t align, uint64_t *at) {
    uint64_t a = lo;
    while (a < hi) {
        mach_vm_address_t q = a;
        mach_vm_size_t sz = 0;
        vm_region_extended_info_data_t e;
        mach_msg_type_number_t cnt = VM_REGION_EXTENDED_INFO_COUNT;
        mach_port_t object = MACH_PORT_NULL;
        kern_return_t kr = mach_vm_region(mach_task_self(), &q, &sz, VM_REGION_EXTENDED_INFO, (vm_region_info_t)&e,
                                          &cnt, &object);
        if (object != MACH_PORT_NULL) mach_port_deallocate(mach_task_self(), object);
        uint64_t limit = kr == KERN_SUCCESS ? q : hi;
        if (limit > hi) limit = hi;
        if (limit > a) {
            uint64_t c = (a + align - 1) & ~(align - 1);
            if (c >= a && c <= limit && size <= limit - c) {
                *at = c;
                return 1;
            }
        }
        if (kr != KERN_SUCCESS || q + sz > hi) break;
        a = q + sz;
    }
    return 0;
}

// Says how the window above the modules is actually laid out when a reservation finds no room there: the size asked
// for and the largest hole that is left. Runs without vm_lock (a diagnostic: the list moving under it is harmless),
// and only for <env_prefix>MEM_HOLES, since memory.c steps down through several sizes on a normal boot.
static void hole_report(uint64_t lo, uint64_t hi, uint64_t size) {
    if (!darwin_env("MEM_HOLES")) return;
    uint64_t best = 0, best_at = 0, a = lo;
    while (a < hi) {
        mach_vm_address_t q = a;
        mach_vm_size_t sz = 0;
        vm_region_extended_info_data_t e;
        mach_msg_type_number_t cnt = VM_REGION_EXTENDED_INFO_COUNT;
        mach_port_t object = MACH_PORT_NULL;
        kern_return_t kr = mach_vm_region(mach_task_self(), &q, &sz, VM_REGION_EXTENDED_INFO, (vm_region_info_t)&e,
                                          &cnt, &object);
        if (object != MACH_PORT_NULL) mach_port_deallocate(mach_task_self(), object);
        uint64_t limit = kr == KERN_SUCCESS ? q : hi;
        if (limit > hi) limit = hi;
        if (limit > a && limit - a > best) best = limit - a, best_at = a;
        if (kr != KERN_SUCCESS || q + sz > hi) break;
        a = q + sz;
    }
    if (hi > a && hi - a > best) best = hi - a, best_at = a;
    fprintf(stderr, "%s: no %llu MiB hole above %#llx up to %#llx (the largest left is %llu MiB at %#llx)\n",
            plat_config.app_name, (unsigned long long)(size >> 20), (unsigned long long)lo, (unsigned long long)hi,
            (unsigned long long)(best >> 20), (unsigned long long)best_at);
}

// align is raised to the host page: plat_mem_reserve takes whole host pages only.
int plat_mem_reserve_in(uint64_t lo, uint64_t hi, uint64_t size, uint64_t align, int watch, uint64_t *at) {
    if (!size || hi <= lo || size > hi - lo || size & (HPG - 1)) return 0;
    if (!align) align = PG;
    if (align & (align - 1)) return 0;
    if (align < HPG) align = HPG;
    uint64_t a = lo;
    while (a < hi && size <= hi - a) {
        uint64_t c;
        plat_mutex_lock(&vm_lock);
        int found = find_hole(a, hi, size, align, &c);
        plat_mutex_unlock(&vm_lock);
        if (!found) {
            hole_report(a, hi, size);
            return 0;
        }
        if (plat_mem_reserve(c, size, watch)) {
            *at = c;
            return 1;
        }
        a = c + align;   // another thread took it between the walk and the reservation
    }
    return 0;
}

void *plat_mem_alloc(size_t n) {
    void *p = mmap(NULL, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    return p == MAP_FAILED ? NULL : p;
}

int plat_mem_commit(uint64_t addr, size_t n) {
    if (!n) return 1;
    plat_mutex_lock(&vm_lock);
    int ok = ps_apply(addr, n, PS_RW);
    plat_mutex_unlock(&vm_lock);
    return ok;
}

static void ww_disarm_locked(uint64_t addr, uint64_t n);

// Whole host pages inside the range get a fresh allocation in one call (VM_FLAGS_OVERWRITE replaces the mapping with
// no moment in which the range is unmapped and another thread's mapping could land there); the guest pages of the
// partly covered host pages at the ends keep their neighbours, so they are zeroed in place. vm_lock held.
static int zero_range(uint64_t addr, uint64_t n) {
    uint64_t end = addr + n, h0 = (addr + HPG - 1) & ~(HPG - 1), h1 = end & ~(HPG - 1);
    if (h1 > h0) {
        mach_vm_address_t a = h0;
        if (mach_vm_allocate(mach_task_self(), &a, h1 - h0, VM_FLAGS_FIXED | VM_FLAGS_OVERWRITE) != KERN_SUCCESS ||
            a != h0)
            return 0;
        for (uint64_t h = h0; h < h1; h += HPG) wstate[h / PG] &= (uint8_t)~W_REUSABLE;
    }
    if (addr >= h0 && end <= h1) return 1;
    // The edge host pages: writable for the memset, ps_apply sets their protection back afterwards. Another thread's
    // write to a neighbour takes no fault meanwhile, so an armed edge counts its committed pages written first.
    uint64_t e0 = addr & ~(HPG - 1), e1 = (end + HPG - 1) & ~(HPG - 1);
    if (addr < h0) ww_disarm_locked(e0, HPG);
    if (end > h1 && h1 >= h0) ww_disarm_locked(e1 - HPG, HPG);
    if (addr < h0 && mach_vm_protect(mach_task_self(), e0, HPG, FALSE, VM_PROT_READ | VM_PROT_WRITE)) return 0;
    if (end > h1 && h1 >= h0 && mach_vm_protect(mach_task_self(), e1 - HPG, HPG, FALSE, VM_PROT_READ | VM_PROT_WRITE))
        return 0;
    if (h1 < h0) memset((void *)(uintptr_t)addr, 0, (size_t)n);   // inside one host page
    else {
        if (addr < h0) memset((void *)(uintptr_t)addr, 0, (size_t)(h0 - addr));
        if (end > h1) memset((void *)(uintptr_t)h1, 0, (size_t)(end - h1));
    }
    return 1;
}

int plat_mem_decommit(uint64_t addr, uint64_t n) {
    if (!n) return 1;
    plat_mutex_lock(&vm_lock);
    int ok = 0;
    if (pstate && addr < PS_LIMIT && n <= PS_LIMIT - addr) {
        uint64_t a0 = addr & ~(PG - 1);
        uint64_t a1 = (addr + n + PG - 1) & ~(PG - 1);
        if (a1 >= a0 && a1 <= PS_LIMIT)
            ok = zero_range(a0, a1 - a0) && ps_apply(a0, a1 - a0, PS_RESERVED);
    }
    plat_mutex_unlock(&vm_lock);
    return ok;
}

int plat_mem_protect(uint64_t addr, uint64_t n, int prot) {
    if (!n) return 1;
    if (prot < PLAT_PROT_NONE || prot > PLAT_PROT_RW) return 0;
    plat_mutex_lock(&vm_lock);
    int ok = ps_apply(addr, n, (uint8_t)(PS_NONE + prot));
    plat_mutex_unlock(&vm_lock);
    return ok;
}

// Fresh read-write zero pages over [addr, addr + n) of a reservation (a placed map undone, vk_memory.c).
int plat_mem_replace_anon(uint64_t addr, uint64_t n) {
    if (!n) return 1;
    plat_mutex_lock(&vm_lock);
    int ok = pstate && addr < PS_LIMIT && n <= PS_LIMIT - addr && zero_range(addr, n) && ps_apply(addr, n, PS_RW);
    plat_mutex_unlock(&vm_lock);
    return ok;
}

// No /proc/self/mem: nothing writes through a page's protection here. memory.c then leaves its read traps off.
int plat_mem_poke(uint64_t addr, const void *src, size_t n) {
    (void)addr, (void)src, (void)n;
    return 0;
}

// Reads what the protection allows (Windows reads with memcpy): a no-access page reads as a failure, not a fault.
int plat_mem_peek(void *dst, uint64_t addr, size_t n) { return plat_mem_read(addr, dst, n); }

int plat_mem_state(uint64_t addr, uint64_t limit, uint64_t *end) {
    uint8_t *ps = __atomic_load_n(&pstate, __ATOMIC_ACQUIRE);
    if (!ps || addr >= PS_LIMIT) {
        *end = limit;
        return PLAT_MEM_FREE;
    }
    uint64_t lim = limit < PS_LIMIT ? limit : PS_LIMIT, i = addr / PG;
    uint8_t v = ps[i];
    while ((i + 1) * PG < lim && ps[i + 1] == v) i++;
    *end = (i + 1) * PG < lim ? (i + 1) * PG : lim;
    return v == PS_FREE ? PLAT_MEM_FREE : v == PS_RESERVED ? PLAT_MEM_RESERVED : v - PS_NONE;
}

// The armed host pages of watched reservations that [p, p + n) touches: their guest pages counted written and the
// host pages made writable, as their first write would. vm_lock taken here.
static void ww_disarm_locked(uint64_t addr, uint64_t n) {
    if (!wstate || !n || addr >= PS_LIMIT || n > PS_LIMIT - addr) return;
    uint64_t h0 = addr & ~(HPG - 1), h1 = (addr + n + HPG - 1) & ~(HPG - 1), lo = UINT64_MAX, hi = 0;
    for (uint64_t h = h0; h < h1; h += HPG) {
        if ((wstate[h / PG] & (W_WATCH | W_ARMED)) != (W_WATCH | W_ARMED)) continue;
        wstate[h / PG] &= (uint8_t)~W_ARMED;
        for (uint64_t g = h; g < h + HPG; g += PG)
            if (pstate[g / PG] == PS_RW) wstate[g / PG] |= W_DIRTY;
        if (h < lo) lo = h;
        hi = h + HPG;
    }
    if (lo < hi) hp_apply(lo, hi);
}

static void ww_disarm(uint64_t addr, uint64_t n) {
    plat_mutex_lock(&vm_lock);
    ww_disarm_locked(addr, n);
    plat_mutex_unlock(&vm_lock);
}

static int discardable(uint64_t h) {
    for (uint64_t g = h; g < h + HPG; g += PG)
        if (pstate[g / PG] != PS_RW) return 0;
    return 1;
}

void plat_mem_discard_anon(uint64_t lo, uint64_t hi, uint64_t page, uint64_t *calls, uint64_t *bytes) {
    if (page != HPG || hi > PS_LIMIT) return;
    plat_mutex_lock(&vm_lock);
    if (pstate) {
        while (lo < hi) {
            if (!discardable(lo)) { lo += HPG; continue; }
            uint64_t end = lo + HPG;
            while (end < hi && discardable(end)) end += HPG;
            // XNU requires writable mappings. Disarming preserves the write watch's dirty state.
            ww_disarm_locked(lo, end - lo);
            // XNU may apply advice to an initial portion before returning an error.
            for (uint64_t h = lo; h < end; h += HPG) wstate[h / PG] |= W_REUSABLE;
            __atomic_store_n(&advised_reusable, 1, __ATOMIC_RELEASE);
            if (!madvise((void *)(uintptr_t)lo, (size_t)(end - lo), MADV_FREE_REUSABLE)) {
                ++*calls;
                *bytes += end - lo;
            }
            lo = end;
        }
    }
    plat_mutex_unlock(&vm_lock);
}

void plat_mem_reuse_anon(uint64_t lo, uint64_t hi) {
    if (hi > PS_LIMIT || !__atomic_load_n(&advised_reusable, __ATOMIC_ACQUIRE)) return;
    plat_mutex_lock(&vm_lock);
    while (lo < hi) {
        if (!(wstate[lo / PG] & W_REUSABLE)) { lo += HPG; continue; }
        uint64_t end = lo + HPG;
        while (end < hi && (wstate[end / PG] & W_REUSABLE)) end += HPG;
        if (!madvise((void *)(uintptr_t)lo, (size_t)(end - lo), MADV_FREE_REUSE))
            for (uint64_t h = lo; h < end; h += HPG) wstate[h / PG] &= (uint8_t)~W_REUSABLE;
        lo = end;
    }
    plat_mutex_unlock(&vm_lock);
}


void plat_mem_kernel_write(const void *p, size_t n) { ww_disarm((uint64_t)(uintptr_t)p, n); }

// A watched write costs a fault per host page here (the write watch by write protection), so the host's bulk writes
// (vk_memory.c's lazy write-back copies) disarm their pages at once, as Linux's one ioctl does.
void plat_mem_prewrite(uint64_t addr, uint64_t n) { ww_disarm(addr, n); }

// The guest pages written since their last reset (ww_fault), in address order; reset clears them and arms their host
// pages again. UINT64_MAX when the range holds a committed page outside a watched reservation.
uint64_t plat_mem_written(uint64_t addr, uint64_t n, uint64_t *pages, uint64_t max, int reset) {
    if (!max || !n) return 0;
    if (!wstate || addr >= PS_LIMIT || n > PS_LIMIT - addr) return UINT64_MAX;
    uint64_t g0 = addr & ~(PG - 1), g1 = (addr + n + PG - 1) & ~(PG - 1), got = 0, lo = UINT64_MAX, hi = 0;
    plat_mutex_lock(&vm_lock);
    for (uint64_t g = g0; g < g1 && got < max; g += PG) {
        // 64 pages at a time while every one is watched and none written: the common case for a pool the CPU left
        // alone (the graphics core asks for each pool before every submit, 14 times a frame over hundreds of MiB)
        while (!(g & (64 * PG - 1)) && g1 - g >= 64 * PG) {
            const uint64_t ones = 0x0101010101010101ull * W_WATCH, dirt = 0x0101010101010101ull * W_DIRTY;
            uint64_t w8[8];
            memcpy(w8, wstate + g / PG, sizeof w8);
            int clean = 1;
            for (int k = 0; k < 8; k++) clean &= (w8[k] & ones) == ones && !(w8[k] & dirt);
            if (!clean) break;
            g += 64 * PG;
        }
        if (g >= g1) break;
        uint8_t w = wstate[g / PG];
        if (!(w & W_WATCH)) {
            if (pstate[g / PG] >= PS_NONE) { got = UINT64_MAX; break; }
            continue;
        }
        if (!(w & W_DIRTY)) continue;
        pages[got++] = g;
        if (reset) {
            uint64_t h = g & ~(HPG - 1);
            wstate[g / PG] = (uint8_t)(w & ~W_DIRTY);
            wstate[h / PG] |= W_ARMED;
            if (h < lo) lo = h;
            if (h + HPG > hi) hi = h + HPG;
        }
    }
    if (lo < hi && !hp_apply(lo, hi)) got = UINT64_MAX;
    plat_mutex_unlock(&vm_lock);
    return got;
}

int plat_mem_has_write_watch(void) { return 1; }

// mincore per host page: resident or compressed/swapped out holds data. macOS has no shared zero page for anonymous
// memory, so a page that was only read counts too. Runs are host pages clipped to the range.
uint64_t plat_mem_populated(uint64_t addr, uint64_t n, uint64_t (*runs)[2], uint64_t max) {
    if (!max || !n) return 0;
    uint64_t end = addr + n, got = 0;
    char v[256];
    for (uint64_t h = addr & ~(HPG - 1); h < end && got < max;) {
        uint64_t k = (end - h + HPG - 1) / HPG;
        if (k > sizeof v) k = sizeof v;
        if (mincore((void *)(uintptr_t)h, (size_t)(k * HPG), v)) return UINT64_MAX;
        for (uint64_t i = 0; i < k && got <= max; i++) {
            if (!(v[i] & (MINCORE_INCORE | MINCORE_PAGED_OUT))) continue;
            uint64_t lo = h + i * HPG, hi = lo + HPG;
            if (lo < addr) lo = addr;
            if (hi > end) hi = end;
            if (got && runs[got - 1][1] == lo) runs[got - 1][1] = hi;
            else if (got < max) runs[got][0] = lo, runs[got][1] = hi, got++;
            else break;
        }
        h += k * HPG;
    }
    return got;
}

// Not on this platform: the lazy write-back stays off.
int plat_mem_seal(uint64_t addr, uint64_t n, int on) {
    (void)addr, (void)n, (void)on;
    return 0;
}
int plat_mem_access_hook(int (*fn)(uint64_t addr)) {
    (void)fn;
    return 0;
}

// Windows' lazy heap, guarded pages and fault return: committed pages are never lazy here, as on Linux, so nothing
// is known, counted or failed.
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
uint32_t plat_mem_lazy_failure(uint64_t *addr) {
    if (addr) *addr = 0;
    return 0;
}
void plat_mem_probe_hooks(int (*fault)(uint64_t addr, int write, uint64_t rip), int (*marked)(uint64_t addr, uint64_t n),
                          void (*release)(uint64_t addr, uint64_t n, uintptr_t caller)) {
    (void)fault, (void)marked, (void)release;
}
void plat_mem_fault_ret_hook(void (*fn)(uint64_t *rip)) { (void)fn; }

// No walk of the address space on this host: mem_commit_report then sums nothing.
void plat_mem_walk(void (*fn)(uint64_t base, uint64_t size, int kind, void *arg), void *arg) { (void)fn, (void)arg; }
// Not implemented on this host (the commit report is Windows only): reports 0.
uint64_t plat_mem_resident(uint64_t base, uint64_t size) {
    (void)base, (void)size;
    return 0;
}
// No VirtualQuery-like scan here: nothing is counted.
void plat_vm_stats(PlatVmStat out[PLAT_VM_N]) { memset(out, 0, PLAT_VM_N * sizeof *out); }

// ---- faults. One handler for the synchronous faults. A fault goes to the write watch (writes only), the
// diagnostic watch hook (writes only) and the fault hook first (memory.c thaws a frozen region on a write); then a
// fault in this executable's code, the game code library or no module at all goes to the crash hook (main.c), and so
// does one in another module (a driver or system library), after a line saying where (no other handler expects it
// here); without a crash hook it gets the default action. Runs on the thread's signal stack. XNU reports an access to
// a mapped page the protection forbids as SIGBUS, an unmapped one as SIGSEGV.
static int (*fault_hook)(uint64_t addr);
static int (*watch_fn)(uint64_t addr, uint64_t rip);   // plat_mem_watch_hook: write watches set for diagnostics
static void (*crash_fn)(const PlatCrash *c);

void plat_mem_watch_hook(int (*fn)(uint64_t addr, uint64_t rip)) {
    watch_fn = fn;
    fault_install();
}
void plat_mem_lazy_hook(int (*fn)(uint64_t addr)) { (void)fn; }   // committed pages are never lazy here, as on Linux

_Thread_local int plat_fault_write;   // platform.h
_Thread_local uint64_t plat_fault_pc, plat_fault_ret;

// The exception syndrome the kernel saved: 2 a write (data abort with WnR), 16 an instruction fetch (instruction
// abort), as x86's page fault error code.
static long fault_err(const ucontext_t *u) {
    uint64_t esr = (uint64_t)u->uc_mcontext->__es.__esr, ec = (esr >> 26) & 0x3f;
    if (ec == 0x20 || ec == 0x21) return 16;
    if ((ec == 0x24 || ec == 0x25) && (esr & (1u << 6))) return 2;
    return 0;
}

#define UC_PC(u) ((uint64_t)__darwin_arm_thread_state64_get_pc((u)->uc_mcontext->__ss))
#define UC_RET(u) ((uint64_t)__darwin_arm_thread_state64_get_lr((u)->uc_mcontext->__ss))

// 1 when the file at path is the game code library, plat_config.game_module + ".dylib".
static int is_game_module(const char *path) {
    const char *gm = plat_config.game_module;
    if (!gm || !path) return 0;
    const char *base = strrchr(path, '/');
    base = base ? base + 1 : path;
    size_t n = strlen(gm);
    return !strncmp(base, gm, n) && !strcmp(base + n, ".dylib");
}

static void fault_handler(int sig, siginfo_t *si, void *uc) {
    ucontext_t *u = uc;
    long err = fault_err(u);
    int mem = sig == SIGSEGV || sig == SIGBUS;
    if (mem && (err & 2) && ww_fault((uint64_t)(uintptr_t)si->si_addr)) return;   // the write watch's own fault
    // The guest window (darwin_window.c: its own faults, then the access hook), then the old interface's hooks. The old
    // write watch above only answers for its own reservations, which lie outside the window: library-own handling
    // stays ahead of the application's hook.
    if (mem && darwin_window_fault(sig, si, u, err)) return;
    if (mem && watch_fn && (err & 2) && watch_fn((uint64_t)(uintptr_t)si->si_addr, UC_PC(u))) return;
    plat_fault_write = (err & 2) != 0, plat_fault_pc = UC_PC(u);   // for the hook
    plat_fault_ret = UC_RET(u);   // a leaf (libc memcpy): its caller
    if (mem && fault_hook && fault_hook((uint64_t)(uintptr_t)si->si_addr)) return;
    uintptr_t rip = (uintptr_t)UC_PC(u);
    Dl_info at = {0}, self = {0};
    // Ours: this executable, the game code library (plat_config.game_module), or no module at all (a jump to a wild
    // address)
    int in_module = dladdr((void *)rip, &at) != 0 && at.dli_fbase, ours_exe = 0, ours_game = 0;
    if (in_module && dladdr((void *)plat_crash_hook, &self)) {
        ours_exe = at.dli_fbase == self.dli_fbase;
        ours_game = !ours_exe && is_game_module(at.dli_fname);
    }
    int foreign = in_module && !ours_exe && !ours_game;
    if (!crash_fn || foreign) {
        // Outside our code (a driver or system library), or nobody to report to: say where before dying.
        char line[512];
        int n = snprintf(line, sizeof line, "%s: fatal signal %d at %#lx (%s+%#lx, %s) addr %p err %#lx\n",
                         plat_config.app_name, sig, (unsigned long)rip, at.dli_fname ? at.dli_fname : "?",
                         (unsigned long)(rip - (uintptr_t)at.dli_fbase), at.dli_sname ? at.dli_sname : "?",
                         si->si_addr, (unsigned long)err);
        if (n > 0) (void)!write(2, line, (size_t)n < sizeof line ? (size_t)n : sizeof line - 1);
        void *frames[32];
        backtrace_symbols_fd(frames, backtrace(frames, 32), 2);   // the host call into the library
    }
    if (crash_fn) {
        // module: NULL in this executable (DKB's crash handler looks the lifted function up only then), the game code
        // library's name, "no module" (offset is then rip), or the file of the other module the fault is in
        PlatCrash c = {sig == SIGSEGV ? "access violation" : sig == SIGBUS ? "bus error"
                       : sig == SIGILL ? "illegal instruction" : "arithmetic exception",
                       (uint32_t)sig, rip, in_module ? rip - (uintptr_t)at.dli_fbase : rip, -1, 0, 0, {0},
                       !in_module ? "no module" : ours_exe ? NULL : ours_game ? plat_config.game_module
                       : at.dli_fname ? at.dli_fname : "unknown module", 0};
        if (!in_module) c.ret = (uintptr_t)UC_RET(u);   // a wild call left its return address in x30
        if (mem) c.access = (err & 16) ? 8 : (err & 2) ? 1 : 0, c.addr = (uint64_t)(uintptr_t)si->si_addr;
        crash_fn(&c);
    }
    signal(sig, SIG_DFL);   // returns into the faulting instruction, which faults again with the default action
}

void darwin_fault_install(void) { fault_install(); }   // darwin_int.h

static void fault_install(void) {
    static int done;
    if (__atomic_exchange_n(&done, 1, __ATOMIC_ACQ_REL)) return;
    darwin_alt_stack();
    struct sigaction sa = {.sa_sigaction = fault_handler, .sa_flags = SA_SIGINFO | SA_ONSTACK | SA_NODEFER};
    sigemptyset(&sa.sa_mask);
    sigaction(SIGSEGV, &sa, NULL);
    sigaction(SIGBUS, &sa, NULL);
    sigaction(SIGILL, &sa, NULL);
    sigaction(SIGFPE, &sa, NULL);
}

void plat_mem_fault_hook(int (*fn)(uint64_t addr)) {
    fault_hook = fn;
    fault_install();
}

// Windows only: other modules' faults reach plat_crash_hook's handler here.
void plat_foreign_fault_hook(void (*fn)(const char *line)) { (void)fn; }

// No minidump off Windows.
const char *plat_crash_dump(void) { return NULL; }

void plat_crash_hook(void (*fn)(const PlatCrash *c)) {
    crash_fn = fn;
    fault_install();
}

// The arguments as main got them (_NSGetArgv), the executable by its path.
void plat_reexec(void) {
    char exe[PATH_MAX];
    fflush(stdout);
    fflush(stderr);
    if (plat_exe_path(exe, sizeof exe)) execv(exe, *_NSGetArgv());
    fprintf(stderr, "FATAL: re-running the process failed (%s)\n", strerror(errno));
    _exit(70);
}

// mach_vm_read_overwrite copies through the kernel: an unmapped or unreadable page fails the call, no fault.
int plat_mem_read(uint64_t addr, void *out, size_t n) {
    if (!n) return 1;
    mach_vm_size_t got = 0;
    if (mach_vm_read_overwrite(mach_task_self(), addr, n, (mach_vm_address_t)(uintptr_t)out, &got) != KERN_SUCCESS)
        return 0;
    return got == n;
}

int plat_mem_readable(uint64_t addr, uint64_t n) {
    uint8_t b;
    if (!n) n = 1;
    if (n > UINT64_MAX - addr) return 0;
    uint64_t end = addr + n;
    for (uint64_t a = addr; a < end; a = (a | (PG - 1)) + 1)
        if (!plat_mem_read(a, &b, 1)) return 0;
    return 1;
}

void *plat_aligned_alloc(size_t size, size_t align) {
    void *p = NULL;
    return posix_memalign(&p, align < sizeof(void *) ? sizeof(void *) : align, size) ? NULL : p;
}

void plat_aligned_free(void *p) { free(p); }
