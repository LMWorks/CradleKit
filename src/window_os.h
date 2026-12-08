// SPDX-License-Identifier: GPL-3.0-or-later
// New for CradleKit: the contract between the guest window's OS-independent core (src/window.c) and each backend
// (src/<os>/<os>_window.c).
//
// The core keeps every guest page's state and protection, the host pages' bookkeeping, the dirty table and its query,
// the commit policy, the fault dispatch and the statistics. A backend only maps, protects and unmaps host pages, installs
// the fault handler, and (optionally) runs the OS's own write watch. A fix that is not about one OS's system calls
// belongs in the core.
//
// Rules for every primitive:
// - Addresses given to ck_os_commit / decommit / protect are host-page aligned and inside the window. The core calls them
//   with its lock held, never twice at once, and never from a thread that writes guest memory meanwhile: except from the
//   fault path, where the same calls are made for the faulting thread (so they must be safe in a signal handler or a
//   vectored handler: system calls only, no malloc, no stdio, no lock another thread may hold while it faults).
// - prot is a mix of CK_R and CK_W (never execute: guest code is never run from the window). 0 is inaccessible.
// - Return 1 on success, 0 on failure, unless the comment says otherwise.
#pragma once
#include <stddef.h>
#include <stdint.h>

enum { CK_R = 1, CK_W = 2 };
enum { CK_SRC_MARKS = 1u << 2, CK_SRC_OSWATCH = 1u << 3, CK_SRC_PROTECT = 1u << 4 };   // CkOsInfo.sources: 1 << PLAT_WIN_SRC_*

typedef struct {
    uint64_t host_page;     // 4096 or 16384
    uint64_t pin_grain;     // what plat_win_gpu_pin rounds to (PS5: the 64 KiB unit); at least host_page
    uint64_t chunk_min;     // the smallest first-touch chunk the backend can commit (PS5: the unit)
    uint64_t eager_max;     // default commit policy (platform.h lists them per OS)
    uint64_t chunk;
    int default_source;     // PLAT_WIN_SRC_* other than DEFAULT
    unsigned sources;       // CK_SRC_* the backend supports (MARKS is always there)
} CkOsInfo;

// What this OS offers. Called once, first; may read the environment (plat_getenv).
void ck_os_info(CkOsInfo *o);
// Reserves [base, base + size) exactly there (the usable window: size = limit - base), inaccessible, costing no
// memory. On failure *why gets a static string saying why ("taken", "not implemented on this OS yet").
int ck_os_reserve(uint64_t base, uint64_t size, const char **why);
// size bytes of read-write zero memory, anywhere, that cost nothing until touched (a lazily backed table: the core's
// page and host-page tables; the dirty table is the image's, platform.h). NULL with *why set on failure. If the OS can
// only back it on a fault (PS5), the backend's own fault handler does that before it calls ck_win_fault.
void *ck_os_table(uint64_t size, const char **why);
// Host pages [h, h + n): memory now (zero where it had none), with protection prot. 0 when the OS refused memory.
int ck_os_commit(uint64_t h, uint64_t n, int prot);
// Host pages [h, h + n): memory given back, inaccessible; they must read zero when committed again. A backend whose
// memory comes in bigger pieces (PS5's units) may zero and keep a piece that is only partly inside.
int ck_os_decommit(uint64_t h, uint64_t n);
// Host pages [h, h + n), all committed: protection prot. The PS5 caller excludes held pages.
int ck_os_protect(uint64_t h, uint64_t n, int prot);
// Installs the process's access-fault handler, which hands every access fault to ck_win_fault (below) before anything
// else of the backend, and goes on to the old interface's hooks and the crash hook when ck_win_fault returns 0.
int ck_os_fault_install(const char **why);
// OSWATCH (only when CkOsInfo.sources has CK_SRC_OSWATCH): on 1 the OS starts tracking writes to [addr, addr + n) with
// nothing written yet; on 0 it stops. 0 when it cannot (the core then falls back to PROTECT).
int ck_os_watch(uint64_t addr, uint64_t n, int on);
// OSWATCH: sets dirty[i] = 1 for every page i (from addr) of [addr, addr + n) the OS saw written since the last call,
// and resets the OS's state for them. dirty is the dirty table's byte for addr.
int ck_os_watch_collect(uint64_t addr, uint64_t n, uint8_t *dirty);
// The GPU is about to be given [addr, addr + n) (pin_grain aligned, every host page backed). PS5 keeps the unit
// and its GPU access until all its import references retire. The other hosts need no extra OS operation.
int ck_os_pin(uint64_t addr, uint64_t n);
#if defined(__PROSPERO__) || defined(CK_PS5_WINDOW_HOST)
void ck_os_unpin(uint64_t addr, uint64_t n);
int ck_os_pinned(uint64_t addr);
#endif
// Bytes of [addr, addr + n) resident; UINT64_MAX when unknown.
uint64_t ck_os_resident(uint64_t addr, uint64_t n);
// The memfd behind the window, -1 when none.
int ck_os_memfd(void);

// ---- provided by the core, for the backends

// One access fault. resume: the context's program counter, which the resume hook may rewrite (NULL when the backend
// cannot redirect the thread); the backend writes it back when it changed.
typedef struct {
    uint64_t addr, pc, ret;
    int access;   // 0 read, 1 write, 8 instruction fetch
    uint64_t *resume;
} CkFault;
// The core's fault path: 1 when the access may run again (the library or the access hook took it), 0 when the backend
// goes on with the fault. Safe in a signal handler; takes the core's spinlock only for faults that are its own.
int ck_win_fault(CkFault *f);
// For an access the backend let run again WITHOUT ck_win_fault (a fault on one of its own tables, taken by guest code's
// first mark into an untouched part of the dirty table): offers pc to the resume hook, as the core does for its own
// faults, so a redirect requested at that moment is not lost. pc as CkFault.resume.
void ck_win_resumed(uint64_t *pc);
// The protection the core wants for host page h now (CK_R | CK_W, 0 inaccessible), -1 when h has no memory in the core's
// view: for a backend that maps a bigger piece than the core asked for (PS5 backing a unit) and must give its other host
// pages their protection. Callable with the core's lock held (it is, during the primitives).
int ck_win_host_prot(uint64_t h);
int ck_win_contains(uint64_t addr);   // addr is inside the reserved window
