# src/win32: Windows backend

Files the backend is expected to produce (Orbitals' split; port from the snapshots of Orbitals' `win32*.c` and DKB's
monolithic `win32.c`, taking every `plat_*` either implements):

| File | What it is |
|---|---|
| `win32_int.h` | What the `win32_*.c` parts share |
| `win32.c` | Threads, preemption (`SuspendThread`, the `PLAT_INTR_*` reports), fibers, clock, locks, the lock profiler (`plat_mutex_lock_from`, `plat_lock_report`) |
| `win32_mem.c` | Virtual memory, write watching (`MEM_WRITE_WATCH`), lazy commit (`plat_mem_lazy*`), probe and fault hooks, the vectored fault handler, crash records and minidumps, foreign-fault lines |
| `win32_window.c` | The guest window's primitives (`src/window_os.h`) and the window's part of the vectored handler |
| `win32_fs.c` | Files and file system (UTF-16 paths) |
| `win32_sys.c` | Process, child processes, environment, desktop and libraries |
| `win32_load.c` | Machine load (CPU, PDH for temperature and GPU), commit and working-set queries, desktop shortcut |
| `link.txt` | The system libraries (and `-static`) a program linking the backend adds, one flag per line |

Not in the backend: `plat_clipboard_set` (common.c calls the application's `plat_clipboard_hook`), and anything named
after a game: environment switches are `plat_config.env_prefix` + name, module names come from `plat_config.exe_name` and
`plat_config.game_module` (+ `.dll`). The executable's manifest and `.rc` belong to the application.

## The guest window

- **Reservation**: one `VirtualAlloc(MEM_RESERVE | MEM_WRITE_WATCH)` of the whole window at `plat_config.win_base`; commits,
  protection changes and decommits inside it are per 4 KiB page. When the range is taken, `plat_win_init` names what is
  there (`VirtualQuery`; the file name of a module or mapped file) and says that high-entropy ASLR is the usual cause:
  every program using the window must link with `-Wl,--disable-high-entropy-va` (in `link.txt`; MSVC
  `/HIGHENTROPYVA:NO`). With it, 300 of 300 launches of the window test on rea-msi reserved the window.
- **Tables** (the core's page and host-page states: 248 MiB of address space for the default window) are only
  reserved; the first access to 64 KiB of one, read or write, from any code (the core inside the handler included),
  commits that 64 KiB in the vectored handler. Committing them whole would cost 248 MiB of commit charge even untouched.
  The dirty table is the image's `.bss` (`platform.h`): not stored in the file, committed at load (128 MiB of commit
  charge for the default span), memory only where touched. A query of `plat_win_state` whose run reaches far (a state
  query at a free address runs to the window's end) reads, and so commits, that much of the core's page table: 124 MiB
  for the whole free window.
- **Commit**: `MEM_COMMIT`, retried 5 times 20 ms apart on `ERROR_COMMITMENT_LIMIT` while a system-managed page file
  grows; first-touch commits run in the vectored handler. **Decommit**: `MEM_DECOMMIT` (reads zero when committed
  again; `MEM_RESET` would not), then `ResetWriteWatch` of the range.
- **Dirty sources**: MARKS; OSWATCH, the default (`GetWriteWatch` with the reset flag, one call over each run, 4,096
  pages per batch); PROTECT (`VirtualProtect` through `plat_mem_protect`, counted in `plat_vm_stats`). Windows reports a
  page's first touch after a commit as written even when it was a read (the zero-filled page is dirty): OSWATCH may
  report such a page once; it never misses a write, the kernel's included.
- **Faults**: `fault_veh` (win32_mem.c) asks `window_fault` first: a table page is committed; otherwise the fault goes
  to the core (`ck_win_fault`: first touch, PROTECT, then the application's access hook), and the Rip the resume hook
  chose is written into the context the dispatch returns to. When the window declines, the old interface's hooks
  follow, then `crash_veh`.

