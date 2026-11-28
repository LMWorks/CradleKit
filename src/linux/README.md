# src/linux: Linux backend

Files the backend is expected to produce (Orbitals' split; port from the snapshots of Orbitals' `linux*.c` and DKB's
monolithic `linux.c`, taking every `plat_*` either implements):

| File | What it is |
|---|---|
| `linux_int.h` | What the `linux_*.c` parts share |
| `linux.c` | Threads, preemption through signals, fibers |
| `linux_sync.c` | Clock, locks and condition variables on futex, the lock profiler (`plat_mutex_lock_from`, `plat_lock_report`) |
| `linux_fs.c` | Files and file system (atomic write, rename without replace) |
| `linux_mem.c` | Virtual memory, write watching with userfaultfd (Linux 6.7+), fault handler and its hooks, `plat_mem_poke`/`peek` through `/proc/self/mem`, crash records |
| `linux_window.c` | The guest window's primitives (`src/window_os.h`): the reservation (anonymous, or a memfd with `PLAT_WIN_CFG_LINUX_MEMFD`), commit/decommit/protect, the OS write watch (userfaultfd async write protection + `PAGEMAP_SCAN`), residency, and the window's share of the fault handler |
| `linux_sys.c` | Process, child processes, desktop, libraries, signal handler save/restore, machine load (CPU, temperature, GPU), memory pressure (`include/linux_pressure.h`), desktop shortcut |

Not in the backend: `plat_clipboard_set` (common.c calls the application's `plat_clipboard_hook`; no SDL include), and
anything named after a game: environment switches are `plat_config.env_prefix` + name, module names come from
`plat_config.exe_name` and `plat_config.game_module` (+ `.so`).

## The guest window on Linux

- Host page: `sysconf(_SC_PAGESIZE)` (4 KiB on x86-64; an arm64 kernel with 16 KiB or 64 KiB pages works by
  construction but is not built or tested). Commit is `mprotect` (the kernel backs pages on touch), so the default
  commit policy is eager; transparent huge pages are off in the window and its tables (`MADV_NOHUGEPAGE`).
- Dirty sources: MARKS, PROTECT, and OSWATCH where it works. OSWATCH is not assumed from the kernel version:
  `ck_os_info` runs the whole cycle (register, protect, read one page, write another, scan twice) on two scratch pages
  of the window's kind and reports OSWATCH only when exactly the written page comes back. The default source is
  OSWATCH then, PROTECT otherwise (kernels before 6.7, or `<env_prefix>WIN_OSWATCH=0`).
- `PLAT_WIN_CFG_LINUX_MEMFD` (or `<env_prefix>WIN_MEMFD=1`; `=0` turns it off): the window is one memfd of the window's
  size (sealed against shrinking and growing, not against writes, as udmabuf wants) mapped `MAP_SHARED`, file offset =
  address - base; `plat_win_memfd` returns it. Decommit punches a hole (`fallocate`), so the memory is freed and reads
  zero, and protects the punched pages again when they are OS-watched (shared memory maps a fresh page at the first
  read of a hole, which would otherwise count as written). A memfd that cannot be made fails `plat_win_init` with the
  reason: it is not replaced by anonymous memory behind the caller's back.
- Measured on the KVM test machine (kernel 6.8, 2 GiB committed and resident, `tests/b_window.c`, medians of 5): with
  2048 pages written, MARKS 0.06 ms of marks + 0.12 ms of query; OSWATCH 1.1 ms of first writes + 2.4 ms of query (1.6
  ms of it `PAGEMAP_SCAN` walking 524288 present PTEs, the rest the core); PROTECT 10.8 ms of faults + 5.4 ms of
  protecting again, 2.9 us a fault. The memfd window costs the same within 10%.
- Known limits of OSWATCH on the memfd window: a written shared page that the kernel reclaims (swaps out) before the
  query loses its page table entry and with it the "written" bit, so that write goes unreported (anonymous memory keeps
  it in the swap entry). Pages pinned by udmabuf are not reclaimed.
