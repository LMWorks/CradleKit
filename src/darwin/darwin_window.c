// SPDX-License-Identifier: GPL-3.0-or-later
// New for CradleKit; the Mach calls are darwin_mem.c's (from Orbitals' and DKB's darwin backends).
// macOS primitives of the guest window (src/window_os.h; the core is src/window.c).
//
// The window is one Mach allocation at its fixed address, made inaccessible: anonymous zero-fill memory, so a host page
// has memory as soon as it is touched and "commit" is only a protection change (mach_vm_protect). Decommit replaces the
// host pages with a fresh allocation in one call (VM_FLAGS_OVERWRITE: no moment in which the range is unmapped and
// another thread's mapping could land there), which reads zero. Host pages are 16 KiB (Apple silicon). No OS write
// watch: the PROTECT source and MARKS only. Faults reach the core through darwin_mem.c's one signal handler, which asks
// darwin_window_fault first and goes on to the old interface's hooks and the crash hook when it declines.
#define _DARWIN_C_SOURCE
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <signal.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/ucontext.h>
#include <unistd.h>

#include "platform.h"
#include "darwin_int.h"
#include "window_os.h"

static vm_prot_t vm_prot(int prot) {
    return (prot & CK_R ? VM_PROT_READ : 0) | (prot & CK_W ? VM_PROT_READ | VM_PROT_WRITE : 0);
}

void ck_os_info(CkOsInfo *o) {
    memset(o, 0, sizeof *o);
    o->host_page = DARWIN_HOST_PAGE;
    o->pin_grain = DARWIN_HOST_PAGE;
    o->chunk_min = DARWIN_HOST_PAGE;
    // Eager: the memory is the zero-fill allocation's either way, so a first-touch fault would only add 3-6 us. The
    // chunk applies to what a caller commits with PLAT_WIN_ON_TOUCH.
    o->eager_max = UINT64_MAX;
    o->chunk = 64 * 1024;
    o->default_source = PLAT_WIN_SRC_PROTECT;
    o->sources = CK_SRC_MARKS | CK_SRC_PROTECT;
}

int ck_os_reserve(uint64_t base, uint64_t size, const char **why) {
    mach_vm_address_t a = base;
    kern_return_t kr = mach_vm_allocate(mach_task_self(), &a, size, VM_FLAGS_FIXED);
    if (kr != KERN_SUCCESS || a != base) {
        if (kr == KERN_SUCCESS) mach_vm_deallocate(mach_task_self(), a, size);
        *why = kr == KERN_NO_SPACE ? "the window's address range is taken (mach_vm_allocate: no space)"
                                   : "mach_vm_allocate refused the window";
        return 0;
    }
    if (mach_vm_protect(mach_task_self(), base, size, FALSE, VM_PROT_NONE) != KERN_SUCCESS) {
        mach_vm_deallocate(mach_task_self(), base, size);
        *why = "mach_vm_protect refused the window";
        return 0;
    }
    return 1;
}

void *ck_os_table(uint64_t at, uint64_t size, const char **why) {
    size = (size + DARWIN_HOST_PAGE - 1) & ~(uint64_t)(DARWIN_HOST_PAGE - 1);
    if (!at) {
        void *p = mmap(NULL, (size_t)size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) *why = "no address space for the window's tables";
        return p == MAP_FAILED ? NULL : p;
    }
    mach_vm_address_t a = at;
    kern_return_t kr = mach_vm_allocate(mach_task_self(), &a, size, VM_FLAGS_FIXED);
    if (kr != KERN_SUCCESS || a != at) {
        if (kr == KERN_SUCCESS) mach_vm_deallocate(mach_task_self(), a, size);
        *why = "the dirty table's address range, right below the window, is taken";
        return NULL;
    }
    return (void *)(uintptr_t)at;
}

int ck_os_commit(uint64_t h, uint64_t n, int prot) {
    return mach_vm_protect(mach_task_self(), h, n, FALSE, vm_prot(prot)) == KERN_SUCCESS;
}

int ck_os_decommit(uint64_t h, uint64_t n) {
    mach_vm_address_t a = h;
    if (mach_vm_allocate(mach_task_self(), &a, n, VM_FLAGS_FIXED | VM_FLAGS_OVERWRITE) != KERN_SUCCESS || a != h)
        return 0;
    return mach_vm_protect(mach_task_self(), h, n, FALSE, VM_PROT_NONE) == KERN_SUCCESS;
}

int ck_os_protect(uint64_t h, uint64_t n, int prot) {
    return mach_vm_protect(mach_task_self(), h, n, FALSE, vm_prot(prot)) == KERN_SUCCESS;
}

int ck_os_fault_install(const char **why) {
    (void)why;
    darwin_fault_install();
    return 1;
}

// No OS write watch here (no userfaultfd, no GetWriteWatch).
int ck_os_watch(uint64_t addr, uint64_t n, int on) {
    (void)addr, (void)n, (void)on;
    return 0;
}
int ck_os_watch_collect(uint64_t addr, uint64_t n, uint8_t *dirty) {
    (void)addr, (void)n, (void)dirty;
    return 0;
}

// The GPU (KosmicKrisp, MoltenVK) imports host memory as it is: nothing to keep apart.
int ck_os_pin(uint64_t addr, uint64_t n) {
    (void)addr, (void)n;
    return 1;
}

// mincore per host page: resident or compressed/paged out. (macOS has no shared zero page for anonymous memory, so a
// page that was only read counts too.)
uint64_t ck_os_resident(uint64_t addr, uint64_t n) {
    uint64_t hp = DARWIN_HOST_PAGE, end = addr + n, got = 0;
    char v[256];
    for (uint64_t h = addr & ~(hp - 1); h < end;) {
        uint64_t k = (end - h + hp - 1) / hp;
        if (k > sizeof v) k = sizeof v;
        if (mincore((void *)(uintptr_t)h, (size_t)(k * hp), v)) return UINT64_MAX;
        for (uint64_t i = 0; i < k; i++) {
            if (!(v[i] & (MINCORE_INCORE | MINCORE_PAGED_OUT))) continue;
            uint64_t lo = h + i * hp, hi = lo + hp;
            got += (hi > end ? end : hi) - (lo < addr ? addr : lo);
        }
        h += k * hp;
    }
    return got;
}

int ck_os_memfd(void) { return -1; }

// From darwin_mem.c's signal handler, before anything else of it: 1 when the window's core (or the access hook) took
// the fault. err is the handler's syndrome (2 a write, 16 an instruction fetch).
int darwin_window_fault(int sig, siginfo_t *si, ucontext_t *u, long err) {
    if (sig != SIGSEGV && sig != SIGBUS) return 0;
    uint64_t pc = (uint64_t)__darwin_arm_thread_state64_get_pc(u->uc_mcontext->__ss), resume = pc;
    CkFault f = {(uint64_t)(uintptr_t)si->si_addr, pc,
                 (uint64_t)__darwin_arm_thread_state64_get_lr(u->uc_mcontext->__ss),
                 (err & 16) ? 8 : (err & 2) ? 1 : 0, &resume};
    if (!ck_win_fault(&f)) return 0;
    if (resume != pc) __darwin_arm_thread_state64_set_pc_fptr(u->uc_mcontext->__ss, (void *)(uintptr_t)resume);
    return 1;
}
