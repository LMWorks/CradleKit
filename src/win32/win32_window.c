// SPDX-License-Identifier: GPL-3.0-or-later
// New for CradleKit; the VirtualAlloc, write-watch and commit-retry calls are win32_mem.c's (from Orbitals' and DKB's
// Windows backends).
// Windows x86-64 primitives of the guest window (src/window_os.h; the core is src/window.c).
//
// The window is ONE VirtualAlloc(MEM_RESERVE | MEM_WRITE_WATCH) reservation at its fixed address (allocation
// granularity 64 KiB; the window is aligned far beyond it); inside it the core commits, protects and decommits 4 KiB host
// pages. MEM_WRITE_WATCH can only be asked for at reservation, so it always is: it costs nothing while GetWriteWatch is
// not called on a range, and gives the OSWATCH source, Windows' default (platform.h: the program must be linked with
// -Wl,--disable-high-entropy-va, src/win32/link.txt; with high-entropy ASLR the window was taken in ~51% of launches,
// without it in 0 of 1,399).
//
// Dirty sources: MARKS (the core), OSWATCH (GetWriteWatch with WRITE_WATCH_FLAG_RESET, one call over the whole run:
// 2.3 ms clean, 7.6 ms with 1 page in 16 written, 30 ms all written over 2 GiB; 1,024 calls of 2 MiB were ~4 times
// slower), PROTECT (VirtualProtect through plat_mem_protect: 28-38 us per 2 MiB, but 43-48 ms to protect 2 GiB again,
// against 4-6 ms on the other OSes, which is why it is not the default here; the core re-protects only what was written).
//
// The tables (ck_os_table): reserved only, and committed 64 KiB at a time by the first access to them, through the
// same vectored handler. Committed memory counts against the commit limit even untouched, and the three tables of the
// default window are 384 MiB (the dirty table, one byte per guest page, and the core's page and host-page states), so
// committing them whole would cost a process 384 MiB of commit charge it never uses. A table fault costs one VirtualAlloc
// (16-20 us per 64 KiB measured for the lazy heap), at most once per 64 KiB of table (256 MiB of guest addresses for the
// dirty table). Table faults can nest: the core reads its tables inside the handler (a guest fault, the access hook),
// and the nested fault commits the table page without taking any lock.
//
// Faults: win32_mem.c's one vectored handler (fault_veh) asks window_fault first, which commits a table page, or hands
// the fault to ck_win_fault (the core's own faults, then the application's access hook) and writes the Rip the resume
// hook chose back into the context; when it declines, fault_veh goes on with the old interface's hooks and crash_veh
// (added behind it) reports the crash.
#include "win32_int.h"

#include <psapi.h>
#include <stdio.h>
#include <string.h>

#include "window_os.h"

#define HPG 4096ull
#define TAB_CHUNK 0x10000ull   // what a table fault commits: one allocation-granularity unit

// ---- committing, with the commit-limit retry of win32_mem.c lazy_commit_retry

static DWORD page_prot(int prot) {
    return prot & CK_W ? PAGE_READWRITE : prot & CK_R ? PAGE_READONLY : PAGE_NOACCESS;
}

// VirtualAlloc(MEM_COMMIT) of [a, a + n), retried while a system-managed page file grows: a commit refused with
// ERROR_COMMITMENT_LIMIT often succeeds tens of ms later (win32_mem.c lazy_commit_retry: 5 tries 20 ms apart; Grapnel's
// commit_wait went on in 50 ms steps up to 5 s). Safe in the vectored handler: system calls only.
static int commit_retry(uint64_t a, uint64_t n, DWORD prot) {
    for (int t = 0; t < 5; t++) {
        if (t) Sleep(20);
        int op = plat_op_begin(PLAT_OP_COMMIT, a, n);
        int ok = VirtualAlloc((void *)(uintptr_t)a, (SIZE_T)n, MEM_COMMIT, prot) != NULL;
        DWORD err = ok ? 0 : GetLastError();
        plat_op_end(op, 0);
        if (ok) return 1;
        if (err != ERROR_COMMITMENT_LIMIT && err != ERROR_NOT_ENOUGH_MEMORY) return 0;
    }
    return 0;
}

// ---- what sits in an address range, for the reasons plat_win_init gives

// 1 when this executable was linked with high-entropy ASLR (IMAGE_DLLCHARACTERISTICS_HIGH_ENTROPY_VA in its PE header).
static int high_entropy_exe(void) {
    const uint8_t *m = (const uint8_t *)GetModuleHandleW(NULL);
    const IMAGE_DOS_HEADER *dos = (const IMAGE_DOS_HEADER *)m;
    if (!m || dos->e_magic != IMAGE_DOS_SIGNATURE) return 0;
    const IMAGE_NT_HEADERS64 *nt = (const IMAGE_NT_HEADERS64 *)(m + dos->e_lfanew);
    return nt->Signature == IMAGE_NT_SIGNATURE &&
           (nt->OptionalHeader.DllCharacteristics & IMAGE_DLLCHARACTERISTICS_HIGH_ENTROPY_VA) != 0;
}

// "<what> at <address>" for the first region of [lo, hi) that is not free, into out; 0 when all of it is free.
static int describe_taken(uint64_t lo, uint64_t hi, char *out, size_t cap) {
    for (uint64_t a = lo; a < hi;) {
        MEMORY_BASIC_INFORMATION q;
        if (!VirtualQuery((void *)(uintptr_t)a, &q, sizeof q)) return 0;
        uint64_t rb = (uint64_t)(uintptr_t)q.BaseAddress, re = rb + q.RegionSize;
        if (q.State != MEM_FREE) {
            uint64_t ab = (uint64_t)(uintptr_t)q.AllocationBase;
            char file[MAX_PATH + 8] = "";
            if (q.Type == MEM_IMAGE || q.Type == MEM_MAPPED) {
                char full[MAX_PATH];
                DWORD k = GetMappedFileNameA(GetCurrentProcess(), (void *)(uintptr_t)a, full, sizeof full);
                const char *base = k ? strrchr(full, '\\') : NULL;
                if (k) snprintf(file, sizeof file, " (%s)", base ? base + 1 : full);
            }
            const char *what = q.Type == MEM_IMAGE ? "a module image"
                             : q.Type == MEM_MAPPED ? "a mapped file or section"
                             : "private memory (a heap, a thread stack or another reservation)";
            snprintf(out, cap, "%s%s at %#llx (allocation at %#llx, %s)", what, file, (unsigned long long)rb,
                     (unsigned long long)ab, q.State == MEM_COMMIT ? "committed" : "reserved");
            return 1;
        }
        if (re <= a) return 0;
        a = re;
    }
    return 0;
}

// The reason a fixed reservation of [lo, hi) failed: what is in the way, and the usual cause.
static const char *taken_why(const char *what, uint64_t lo, uint64_t hi, DWORD err) {
    static char why[1024];
    char in_way[384];
    if (!describe_taken(lo, hi, in_way, sizeof in_way))
        snprintf(in_way, sizeof in_way, "nothing found there (VirtualAlloc error %lu)", (unsigned long)err);
    snprintf(why, sizeof why,
             "%s [%#llx, %#llx) is taken: %s. High-entropy ASLR is the usual cause (the process's own heaps and stacks "
             "land anywhere below 6 TiB): %s",
             what, (unsigned long long)lo, (unsigned long long)hi, in_way,
             high_entropy_exe() ? "this executable has it on: link it with -Wl,--disable-high-entropy-va (MSVC "
                                  "/HIGHENTROPYVA:NO)"
                                : "it is off for this executable, so something was placed there on purpose (a module's "
                                  "fixed base, an injected DLL, an earlier reservation)");
    return why;
}

// ---- the tables: reserved here, committed on first touch by window_fault

static struct {
    volatile uint64_t lo, hi;
} tabs[4];
static volatile int ntabs;

// Commits the 64 KiB of a table around a (any access: a read of a table must see zeros, and the core reads before it
// writes). Several threads may commit the same chunk at once: committing committed pages again changes nothing.
static int table_fault(uint64_t a) {
    int n = __atomic_load_n(&ntabs, __ATOMIC_ACQUIRE);
    for (int i = 0; i < n; i++) {
        uint64_t lo = tabs[i].lo, hi = tabs[i].hi;
        if (a < lo || a >= hi) continue;
        uint64_t c = a & ~(TAB_CHUNK - 1), e = c + TAB_CHUNK;
        if (c < lo) c = lo;
        if (e > hi) e = hi;
        return commit_retry(c, e - c, PAGE_READWRITE);
    }
    return 0;
}

// ---- the primitives

void ck_os_info(CkOsInfo *o) {
    memset(o, 0, sizeof *o);
    o->host_page = o->pin_grain = o->chunk_min = HPG;
    // Eager: DKB and Orbitals commit eagerly; Grapnel's heap and DKB's <env_prefix>HEAP_LAZY ask for PLAT_WIN_ON_TOUCH.
    o->eager_max = UINT64_MAX;
    o->chunk = 64 * 1024;   // win32_mem.c lazy_chunk_sz; 64 KiB and 2 MiB chunks cost about the same overall
    o->default_source = PLAT_WIN_SRC_OSWATCH;
    o->sources = CK_SRC_MARKS | CK_SRC_OSWATCH | CK_SRC_PROTECT;
}

int ck_os_reserve(uint64_t base, uint64_t size, const char **why) {
    void *p = VirtualAlloc((void *)(uintptr_t)base, (SIZE_T)size, MEM_RESERVE | MEM_WRITE_WATCH, PAGE_NOACCESS);
    if (p == (void *)(uintptr_t)base) return 1;
    DWORD err = GetLastError();
    if (p) VirtualFree(p, 0, MEM_RELEASE);
    *why = taken_why("the window's address range", base, base + size, err);
    return 0;
}

void *ck_os_table(uint64_t at, uint64_t size, const char **why) {
    size = (size + TAB_CHUNK - 1) & ~(TAB_CHUNK - 1);
    int i = __atomic_load_n(&ntabs, __ATOMIC_RELAXED);
    if (i >= (int)(sizeof tabs / sizeof *tabs)) {
        *why = "too many window tables";
        return NULL;
    }
    void *p = VirtualAlloc(at ? (void *)(uintptr_t)at : NULL, (SIZE_T)size, MEM_RESERVE, PAGE_NOACCESS);
    if (!p || (at && p != (void *)(uintptr_t)at)) {
        DWORD err = GetLastError();
        if (p) VirtualFree(p, 0, MEM_RELEASE);
        *why = at ? taken_why("the dirty table's address range, right below the window,", at, at + size, err)
                  : "no address space for the window's tables";
        return NULL;
    }
    tabs[i].lo = (uint64_t)(uintptr_t)p, tabs[i].hi = (uint64_t)(uintptr_t)p + size;
    __atomic_store_n(&ntabs, i + 1, __ATOMIC_RELEASE);
    return p;
}

// Reserved pages only (the core commits a host page that has no memory): they come zero.
int ck_os_commit(uint64_t h, uint64_t n, int prot) { return commit_retry(h, n, page_prot(prot)); }

// MEM_DECOMMIT, not MEM_RESET: only a decommitted page is sure to read zero when committed again. Its write-watch state
// is reset too, so a write before the decommit is not reported after a commit again (a run decommitted is no longer
// accessible: nothing written in between is lost). Releasing 2 GiB of used memory took ~140 ms: not for a frame.
int ck_os_decommit(uint64_t h, uint64_t n) {
    int op = plat_op_begin(PLAT_OP_DECOMMIT, h, n);
    int ok = VirtualFree((void *)(uintptr_t)h, (SIZE_T)n, MEM_DECOMMIT) != 0;
    plat_op_end(op, 0);
    if (ok) ResetWriteWatch((void *)(uintptr_t)h, (SIZE_T)n);
    return ok;
}

// Through plat_mem_protect, which counts and times it (plat_vm_stats) and records it as an operation in flight.
int ck_os_protect(uint64_t h, uint64_t n, int prot) {
    return plat_mem_protect(h, n, prot & CK_W ? PLAT_PROT_RW : prot & CK_R ? PLAT_PROT_READ : PLAT_PROT_NONE);
}

int ck_os_fault_install(const char **why) {
    (void)why;
    fault_install();
    return 1;
}

// The watch is the reservation's and cannot be switched off: on = 1 forgets what was written before, on = 0 leaves it
// (the core just stops asking).
int ck_os_watch(uint64_t addr, uint64_t n, int on) {
    if (!on) return 1;
    return ResetWriteWatch((void *)(uintptr_t)addr, (SIZE_T)n) == 0;
}

// One GetWriteWatch with the reset flag over the whole run, in batches of 4,096 pages while the array fills. The core
// calls it with its lock held, from a thread that is not in a fault.
int ck_os_watch_collect(uint64_t addr, uint64_t n, uint8_t *dirty) {
    enum { BATCH = 4096 };
    PVOID got[BATCH];
    for (uint64_t a = addr, end = addr + n; a < end;) {
        ULONG_PTR k = BATCH;
        ULONG gran = 0;
        int op = plat_op_begin(PLAT_OP_WRITE_WATCH, a, end - a);
        UINT r = GetWriteWatch(WRITE_WATCH_FLAG_RESET, (void *)(uintptr_t)a, (SIZE_T)(end - a), got, &k, &gran);
        plat_op_end(op, 0);
        if (r) return 0;
        for (ULONG_PTR i = 0; i < k; i++) {
            uint64_t p = (uint64_t)(uintptr_t)got[i];
            if (p >= addr && p < end) __atomic_store_n(&dirty[(p - addr) >> 12], (uint8_t)1, __ATOMIC_RELEASE);
        }
        if (k < BATCH) break;
        a = (uint64_t)(uintptr_t)got[BATCH - 1] + HPG;
    }
    return 1;
}

// The GPU imports host memory as it is (VK_EXT_external_memory_host): nothing to keep apart.
int ck_os_pin(uint64_t addr, uint64_t n) { return (void)addr, (void)n, 1; }

// QueryWorkingSetEx per host page: the pages in the working set (a committed page that was never touched is not).
uint64_t ck_os_resident(uint64_t addr, uint64_t n) {
    enum { BATCH = 512 };
    PSAPI_WORKING_SET_EX_INFORMATION w[BATCH];
    uint64_t end = addr + n, got = 0;
    for (uint64_t h = addr & ~(HPG - 1); h < end;) {
        uint64_t k = (end - h + HPG - 1) / HPG;
        if (k > BATCH) k = BATCH;
        for (uint64_t i = 0; i < k; i++) w[i].VirtualAddress = (void *)(uintptr_t)(h + i * HPG);
        if (!QueryWorkingSetEx(GetCurrentProcess(), w, (DWORD)(k * sizeof *w))) return UINT64_MAX;
        for (uint64_t i = 0; i < k; i++) {
            if (!w[i].VirtualAttributes.Valid) continue;
            uint64_t lo = h + i * HPG, hi = lo + HPG;
            got += (hi > end ? end : hi) - (lo < addr ? addr : lo);
        }
        h += k * HPG;
    }
    return got;
}

int ck_os_memfd(void) { return -1; }

// ---- the vectored handler's window part (win32_mem.c fault_veh calls it first)

// The word at the stack top (a leaf function's return address, PlatWinFault.ret). Read directly when rsp is inside the
// thread's stack (a fiber's: SwitchToFiber moves the TEB's limits with it); else through ReadProcessMemory, which fails
// instead of faulting (a guest thread may run on a stack inside guest memory).
static uint64_t stack_top(uint64_t rsp) {
    ULONG_PTR lo = 0, hi = 0;
    uint64_t v = 0;
    if (!rsp || (rsp & 7)) return 0;
    GetCurrentThreadStackLimits(&lo, &hi);
    if (rsp >= lo && rsp + 8 <= hi) return *(const uint64_t *)(uintptr_t)rsp;
    SIZE_T k = 0;
    return ReadProcessMemory(GetCurrentProcess(), (const void *)(uintptr_t)rsp, &v, 8, &k) && k == 8 ? v : 0;
}

int window_fault(EXCEPTION_POINTERS *ep) {
    const EXCEPTION_RECORD *er = ep->ExceptionRecord;
    uint64_t a = (uint64_t)er->ExceptionInformation[1];
    ULONG_PTR kind = er->ExceptionInformation[0];   // 0 read, 1 write, 8 execute (DEP)
    CONTEXT *c = ep->ContextRecord;
    uint64_t pc = (uint64_t)c->Rip, resume = pc;
    // The tables first: the backend's own memory (window_os.h ck_os_table). The resume hook is offered here too: the
    // access may be lifted code's first mark into an untouched part of the dirty table, and a redirect asked for at that
    // moment must not be lost.
    if (kind <= 1 && table_fault(a)) {
        ck_win_resumed(&resume);
        if (resume != pc) c->Rip = (DWORD64)resume;
        return 1;
    }
    CkFault f = {a, pc, stack_top((uint64_t)c->Rsp), kind == 8 ? 8 : kind == 1 ? 1 : 0, &resume};
    if (!ck_win_fault(&f)) return 0;
    // The resume hook's redirect is applied here, to the context the dispatch returns to: a SetThreadContext from a
    // preempting thread while the thread is inside this dispatch would be lost (win32.c plat_intr_stop).
    if (resume != pc) c->Rip = (DWORD64)resume;
    return 1;
}
