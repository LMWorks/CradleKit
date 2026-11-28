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
| `linux_window.c` | The guest window's primitives (`src/window_os.h`): not implemented yet, its comment says how |
| `linux_sys.c` | Process, child processes, desktop, libraries, signal handler save/restore, machine load (CPU, temperature, GPU), memory pressure (`include/linux_pressure.h`), desktop shortcut |

Not in the backend: `plat_clipboard_set` (common.c calls the application's `plat_clipboard_hook`; no SDL include), and
anything named after a game: environment switches are `plat_config.env_prefix` + name, module names come from
`plat_config.exe_name` and `plat_config.game_module` (+ `.so`).
