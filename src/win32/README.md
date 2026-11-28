# src/win32: Windows backend

Files the backend is expected to produce (Orbitals' split; port from the snapshots of Orbitals' `win32*.c` and DKB's
monolithic `win32.c`, taking every `plat_*` either implements):

| File | What it is |
|---|---|
| `win32_int.h` | What the `win32_*.c` parts share |
| `win32.c` | Threads, preemption (`SuspendThread`, the `PLAT_INTR_*` reports), fibers, clock, locks, the lock profiler (`plat_mutex_lock_from`, `plat_lock_report`) |
| `win32_mem.c` | Virtual memory, write watching (`MEM_WRITE_WATCH`), lazy commit (`plat_mem_lazy*`), probe and fault hooks, the vectored fault handler, crash records and minidumps, foreign-fault lines |
| `win32_window.c` | The guest window's primitives (`src/window_os.h`): not implemented yet, its comment says how |
| `win32_fs.c` | Files and file system (UTF-16 paths) |
| `win32_sys.c` | Process, child processes, environment, desktop and libraries |
| `win32_load.c` | Machine load (CPU, PDH for temperature and GPU), commit and working-set queries, desktop shortcut |
| `link.txt` | The system libraries (and `-static`) a program linking the backend adds, one flag per line |

Not in the backend: `plat_clipboard_set` (common.c calls the application's `plat_clipboard_hook`), and anything named
after a game: environment switches are `plat_config.env_prefix` + name, module names come from `plat_config.exe_name` and
`plat_config.game_module` (+ `.dll`). The executable's manifest and `.rc` belong to the application.
