// SPDX-License-Identifier: GPL-3.0-or-later
// New for CradleKit.
// Windows primitives of the guest window (src/window_os.h; the core is src/window.c): NOT IMPLEMENTED YET. Every
// primitive fails cleanly, so plat_win_init returns 0 with "not implemented on this OS yet" and tests/t_window.c reports
// "skipped". The old plat_mem_* interface (win32_mem.c) is untouched and keeps working.
//
// For the agent who implements it. Read window_os.h's contract first; the core does all bookkeeping (guest page state,
// protection merging, the dirty table, the commit policy including first-touch commit, the fault order). The program
// must be linked with -Wl,--disable-high-entropy-va (src/win32/link.txt has it; README.md says why: with high-entropy
// ASLR the window was taken in ~51% of launches, without it 0 of 1,399). What to write here, and what to reuse:
//
// ck_os_info: host_page = pin_grain = 4096 (chunk_min 4096; VirtualAlloc commits 4 KiB pages; reservations are 64 KiB
//   aligned, which the window is), eager_max UINT64_MAX (DKB and Orbitals commit eagerly; Grapnel's heap and DKB's
//   <env_prefix>HEAP_LAZY ask for PLAT_WIN_ON_TOUCH), chunk 64 KiB (win32_mem.c lazy_chunk_sz; DKB_LAZY_CHUNK_KB took
//   64 KiB-4 MiB, Orbitals' lazy_fault 2 MiB), default_source PLAT_WIN_SRC_OSWATCH, sources MARKS | OSWATCH | PROTECT.
// ck_os_reserve: VirtualAlloc(base, size, MEM_RESERVE | MEM_WRITE_WATCH, PAGE_NOACCESS) as plat_mem_reserve does
//   (MEM_WRITE_WATCH can only be given at reservation, so always; it costs nothing while GetWriteWatch is not called on
//   a range). A different address back (or NULL): free it, *why = "the window's address range is taken (link with
//   --disable-high-entropy-va)".
// ck_os_table: at != 0: VirtualAlloc(at, size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) exactly there (commit charge,
//   no working set until touched); at == 0: the same anywhere.
// ck_os_commit: VirtualAlloc(MEM_COMMIT, PAGE_READWRITE / READONLY / NOACCESS), wrapped in plat_op_begin(PLAT_OP_COMMIT)
//   as plat_mem_commit is, and retried on ERROR_COMMITMENT_LIMIT while a system-managed page file grows
//   (lazy_commit_retry: 5 x 20 ms; Grapnel's commit_wait: 50 ms steps up to 5 s). Safe in the vectored handler: the
//   core calls it from the fault path for first-touch commits. Measured: 16-20 us per 64 KiB fault.
// ck_os_decommit: VirtualFree(MEM_DECOMMIT) (pages read zero when committed again); PLAT_OP_DECOMMIT. Releasing 2 GiB
//   of used memory took ~140 ms: not for a frame.
// ck_os_protect: VirtualProtect through the counted path of plat_mem_protect (vm_count, PLAT_OP_PROTECT). 28-38 us per
//   2 MiB; protecting 2 GiB again took 43-48 ms (other OSes 4-6 ms), which is why PROTECT is not Windows' default.
// ck_os_fault_install: AddVectoredExceptionHandler(1, ...) for EXCEPTION_ACCESS_VIOLATION: CkFault from
//   ExceptionInformation[0] (0 read, 1 write, 8 DEP) and [1], pc = Rip, ret = the word at Rsp, resume = &Rip-copy;
//   EXCEPTION_CONTINUE_EXECUTION when ck_win_fault returns 1 (write Rip back), else CONTINUE_SEARCH. It must run before
//   win32_mem.c's fault_veh and crash_veh whatever the order of the calls: simplest is to make fault_veh call the
//   window's handler first (as darwin_mem.c's handler calls darwin_window_fault), so one vectored handler serves both
//   interfaces and crash_veh (added with first = 0) comes after it; AddVectoredExceptionHandler(1, ...) alone puts the
//   LAST one added first. Rewriting the resume Rip is exactly what plat_mem_fault_ret_hook did
//   (fault_continue): the core calls the resume hook for every handled fault.
// ck_os_watch: on = 1 resets the range (GetWriteWatch with WRITE_WATCH_FLAG_RESET into a scratch array, or
//   ResetWriteWatch); on = 0 nothing (the watch cannot be switched off, the core just stops asking).
// ck_os_watch_collect: GetWriteWatch(WRITE_WATCH_FLAG_RESET) over [addr, addr + n) in batches into a page array (on the
//   stack, e.g. 4096 entries, looping while full), dirty[(p - addr) >> 12] = 1 for each. One call over the whole range,
//   not per 2 MiB: 1024 calls of 2 MiB were ~4 times slower. 2.3 ms clean / 7.6 ms 1-in-16 / 30 ms all over 2 GiB.
//   Wrap in plat_op_begin(PLAT_OP_WRITE_WATCH): a VirtualQuery elsewhere stalls it.
// ck_os_pin: nothing (1).
// ck_os_resident: QueryWorkingSetEx over the range (plat_mem_resident is a stub there today) or UINT64_MAX.
// ck_os_memfd: -1.
// Also: the tests (t_win32_mem.c) still reserve at 16 TiB because they were linked without the flag
// (shared-platform-deviations.md #3); with link.txt carrying it they can move to the window.
#include <stddef.h>
#include <string.h>

#include "platform.h"
#include "window_os.h"

static const char *const NOT_YET = "not implemented on this OS yet";

void ck_os_info(CkOsInfo *o) {
    memset(o, 0, sizeof *o);
    o->host_page = o->pin_grain = o->chunk_min = 4096;
    o->eager_max = UINT64_MAX;
    o->chunk = 64 * 1024;
    o->default_source = PLAT_WIN_SRC_MARKS;
    o->sources = CK_SRC_MARKS;
}
int ck_os_reserve(uint64_t base, uint64_t size, const char **why) {
    (void)base, (void)size;
    *why = NOT_YET;
    return 0;
}
void *ck_os_table(uint64_t at, uint64_t size, const char **why) {
    (void)at, (void)size;
    *why = NOT_YET;
    return NULL;
}
int ck_os_commit(uint64_t h, uint64_t n, int prot) { return (void)h, (void)n, (void)prot, 0; }
int ck_os_decommit(uint64_t h, uint64_t n) { return (void)h, (void)n, 0; }
int ck_os_protect(uint64_t h, uint64_t n, int prot) { return (void)h, (void)n, (void)prot, 0; }
int ck_os_fault_install(const char **why) {
    *why = NOT_YET;
    return 0;
}
int ck_os_watch(uint64_t addr, uint64_t n, int on) { return (void)addr, (void)n, (void)on, 0; }
int ck_os_watch_collect(uint64_t addr, uint64_t n, uint8_t *dirty) { return (void)addr, (void)n, (void)dirty, 0; }
int ck_os_pin(uint64_t addr, uint64_t n) { return (void)addr, (void)n, 0; }
uint64_t ck_os_resident(uint64_t addr, uint64_t n) { return (void)addr, (void)n, UINT64_MAX; }
int ck_os_memfd(void) { return -1; }
