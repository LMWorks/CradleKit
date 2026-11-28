// SPDX-License-Identifier: GPL-3.0-or-later
// New for CradleKit.
// PS5 primitives of the guest window (src/window_os.h; the core is src/window.c): NOT IMPLEMENTED YET. Every primitive
// fails cleanly, so plat_win_init returns 0 with "not implemented on this OS yet" and tests/t_window.c reports
// "skipped". The old plat_mem_* interface (ps5_mem.c) is untouched and keeps working.
//
// For the agent who implements it. Read window_os.h's contract first; the core keeps the guest pages' state and
// protection and decides what is committed when (eager up to 1 MiB, the 1 MiB chunk around a first touch: the old
// PS5_EAGER_KB / PS5_FAULT_KB are <env_prefix>WIN_EAGER_KB / WIN_CHUNK_KB now). The backend owns the 64 KiB
// direct-memory units and keeps EVERY safety measure of ps5_mem.c; reuse its code, do not rewrite it:
//
// ck_os_info: host_page 16 KiB, pin_grain = chunk_min = 64 KiB (PS5_UNIT), eager_max 1 MiB, chunk 1 MiB,
//   default_source PLAT_WIN_SRC_MARKS, sources MARKS, plus CK_SRC_PROTECT only when <env_prefix>WIN_PROTECT=1 (read it
//   with ps5_getenv after env.txt; ck_os_info runs at plat_win_init). Why off: on 2026-11-29 the console powered off
//   right after a title with the protection watch armed on GPU-pinned units was killed; the cause is not established.
// ck_os_reserve: window_reserve's method (sceKernelReserveVirtualRange via ps5_vrange_reserve_at in 16 GiB pieces, the
//   size the console was measured to grant at a fixed address; release the pieces on failure), at plat_win_init time
//   (not a constructor: the window's place comes from plat_config). The old window [0x24_0000_0000, 0x80_0000_0000) of
//   ps5_mem.c and the new one [0x80_0000_0000, 0x100_0000_0000) must not overlap: they do not by default. RADV's
//   device-memory region stays at its default 0x40_0000_0000 (shared-platform-plan.md 3.2). Grapnel also accepted a
//   shorter prefix of the window when the whole was refused (ps5_window.c:1070-1122); the core has no notion of a
//   window shorter than plat_config's, so fail with the error code in *why instead (or extend the core, not here).
// ck_os_table: the dirty table (128 MiB at base - 128 MiB) and the core's page tables must cost nothing until touched
//   and must not come out of the flexible pool (Grapnel moved its a64_dirty out of .bss for that, toolchain_ps5.py
//   408-432): reserve the range and back it in units on a fault, in the backend's fault handler BEFORE it calls
//   ck_win_fault (Grapnel's hos_ps5_dirty_fault backs 256 KiB parts, ps5_early.c:372-470). Lifted code marks from any
//   thread, so that fault path must take only the unit spinlock.
// ck_os_commit: back every unit overlapping [h, h + n) (back_unit: direct memory zeroed at a scratch mapping BEFORE it
//   is mapped at its place: zeroing in place wiped other threads' writes and DKB crashed calling through a zeroed
//   vtable), then give each host page of the unit ck_win_host_prot(h) (-1: inaccessible), with the GPU bits on pinned
//   units (host_prot / apply_prot). Runs in the fault path: kernel calls and the GiB's own tables only, per-GiB
//   spinlock (glock), never malloc or stdio; the per-GiB tables (start[], backed/pinned bits) made at reserve time.
// ck_os_decommit: decommit_gib: whole unpinned units unbacked (unback_unit: a reservation laid over the mapping, never a
//   moment the range is free; the direct memory released); a unit only partly inside, and every pinned unit, zeroed in
//   place (made CPU-writable for it first) and kept. Grapnel zeroes imported ranges in place for the same reason
//   ("decommitted pages under an import faulted the device").
// ck_os_protect: apply_prot over backed units, one sceKernelMprotect per run of host pages with the same protection
//   (one call per host page made re-arms thousands of system calls); pinned units keep PS5_KERNEL_PROT_GPU_READ |
//   GPU_WRITE on top. A host page of an unbacked unit needs no call.
// ck_os_fault_install: ps5_mem.c's fault_handler gets the core first (after window_fault / the table backing): CkFault
//   from si_addr, mc_err (bit 1 write, bit 4 fetch), mc_rip, the word at mc_rsp as ret, resume = &rip (write mc_rip
//   back when it changed). Expose fault_install as ps5_fault_install.
// ck_os_watch / ck_os_watch_collect: none (0).
// ck_os_pin: plat_mem_gpu_pin's unit marking (bit pinned, st_pinned), after the core backed every host page: pinned
//   units are never given back and their GPU access survives every protection change. (The old write watch hashed
//   pinned pages instead of arming them; the core reports pinned PROTECT pages written at every query instead - if a
//   title needs PROTECT on PS5 and that costs too much, port the hash comparison into the core, not here.)
// ck_os_resident: backed units * 64 KiB over the range (plat_mem_resident).
// ck_os_memfd: -1.
// Optional features of plan 3.8 to bring over later as core-visible options, not as hidden backend behaviour:
// Grapnel's zero reclaim (ps5_window.c:1603, units reading all zero given back to a shared zero unit) and cold units
// (parked, spilled or packed after 60 s). Both need the core to know a host page can lose its memory while committed.
#include <stddef.h>
#include <string.h>

#include "platform.h"
#include "window_os.h"

static const char *const NOT_YET = "not implemented on this OS yet";

void ck_os_info(CkOsInfo *o) {
    memset(o, 0, sizeof *o);
    o->host_page = 16384;
    o->pin_grain = o->chunk_min = 65536;
    o->eager_max = 1ull << 20;
    o->chunk = 1ull << 20;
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
