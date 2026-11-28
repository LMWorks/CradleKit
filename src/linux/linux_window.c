// SPDX-License-Identifier: GPL-3.0-or-later
// New for CradleKit.
// Linux primitives of the guest window (src/window_os.h; the core is src/window.c): NOT IMPLEMENTED YET. Every
// primitive fails cleanly, so plat_win_init returns 0 with "not implemented on this OS yet" and tests/t_window.c reports
// "skipped". The old plat_mem_* interface (linux_mem.c) is untouched and keeps working.
//
// For the agent who implements it. Read window_os.h's contract first; the core does all bookkeeping (guest page state,
// protection merging, the dirty table, the commit policy, the fault order). What to write here, and what to reuse:
//
// ck_os_info: host_page 4096 (x86-64; read sysconf(_SC_PAGESIZE): an arm64 kernel may have 16 KiB or 64 KiB pages, the
//   core handles any power of two), pin_grain = chunk_min = host page, eager_max UINT64_MAX (the kernel backs anonymous
//   memory on touch anyway), chunk 64 KiB, default_source PLAT_WIN_SRC_OSWATCH, sources MARKS | PROTECT | OSWATCH (the
//   last only when ww_open()'s probe succeeds; the core falls back to PROTECT for a DEFAULT range when ck_os_watch
//   fails).
// ck_os_reserve: mmap(base, size, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_FIXED_NOREPLACE) as
//   linux_mem.c plat_mem_reserve does (and its munmap when an old kernel placed it elsewhere), then
//   madvise(MADV_NOHUGEPAGE): THP would populate, and the OS watch count as written, 2 MiB at the first write of one
//   page (and Grapnel measured re-pinned userptr pages collapsing at ~250 ms a submit). With
//   plat_config.win_flags & PLAT_WIN_CFG_LINUX_MEMFD: memfd_create(MFD_CLOEXEC | MFD_ALLOW_SEALING), ftruncate(size),
//   F_ADD_SEALS F_SEAL_SHRINK | F_SEAL_GROW, and mmap it MAP_SHARED | MAP_FIXED_NOREPLACE | MAP_NORESERVE at base, file
//   offset = address - base (Grapnel host/hos_main.c:348-358; vk_memory.cpp:217-346 makes dma-bufs from it with
//   UDMABUF_CREATE). Until that is done, fail with a reason when the flag is set.
// ck_os_table: mmap MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, at `at` with MAP_FIXED_NOREPLACE when at != 0.
// ck_os_commit: mprotect(prot). Memory comes on touch.
// ck_os_decommit: MADV_DONTNEED (private anonymous pages read zero after it; MADV_REMOVE for the memfd window, which
//   needs the file's pages punched), then mprotect PROT_NONE (linux_mem.c plat_mem_decommit).
// ck_os_protect: mprotect.
// ck_os_fault_install: linux_mem.c's fault_handler must call the core first, as darwin_mem.c calls
//   darwin_window_fault (see src/darwin/darwin_window.c): build a CkFault from si_addr, fault_err (2 write, 16 fetch),
//   UC_PC, UC_RET (x86-64: the word at rsp; arm64: x30), resume = &pc, write REG_RIP / pc back when it changed; then
//   expose linux_mem.c's fault_install as lx_fault_install() and call it here.
// ck_os_watch / ck_os_watch_collect: linux_mem.c's write watch. ww_open (userfaultfd with UFFD_FEATURE_WP_ASYNC |
//   UFFD_FEATURE_WP_UNPOPULATED, UFFD_USER_MODE_ONLY, plus /proc/self/pagemap) once; on=1 UFFDIO_REGISTER the range
//   with UFFDIO_REGISTER_MODE_WP and write-protect it (UFFDIO_WRITEPROTECT mode WP), on=0 unregister. collect is
//   plat_mem_written's PAGEMAP_SCAN loop with PM_SCAN_WP_MATCHING | PM_SCAN_CHECK_WPASYNC (it reports and re-protects
//   in one call), the same category masks (written, present or swapped, not the zero page), setting
//   dirty[(page - addr) >> 12] = 1 for each page instead of listing addresses. Measured on the KVM test machine: 1.4 ms
//   of first writes + 0.5 ms of query for 2048 pages of 2 GiB. Note: decommit's MADV_DONTNEED keeps the uffd
//   registration, a re-mmap (memfd) does not: register again there.
// ck_os_pin: nothing (1).
// ck_os_resident: PAGEMAP_SCAN for present | swapped, not the zero page (plat_mem_populated), or mincore.
// ck_os_memfd: the memfd above, else -1.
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
