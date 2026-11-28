# src/darwin: macOS backend (Apple silicon)

Files the backend is expected to produce (Orbitals' split; port from the snapshots of Orbitals' `darwin*.c` and DKB's
monolithic `darwin.c`, taking every `plat_*` either implements):

| File | What it is |
|---|---|
| `darwin_int.h` | What the `darwin_*.c` parts share |
| `darwin.c` | Threads, preemption through Mach `thread_suspend`/`thread_set_state`, `plat_intr_return`, fibers |
| `darwin_sync.c` | Clock (`CLOCK_UPTIME_RAW`; timed waits on a `NOTE_CRITICAL` kqueue timer, `mach_wait_until` as fallback), locks and condition variables on `os_sync_wait_on_address` (macOS 14.4+), the lock profiler |
| `darwin_fs.c` | Files and file system (`F_FULLFSYNC`, rename without replace through `renamex_np`) |
| `darwin_mem.c` | Virtual memory on Mach at fixed addresses, 16 KiB host pages over 4 KiB guest pages, `plat_mem_reserve_in`, write watch by write protection, `plat_mem_kernel_write`, fault handler and its hooks, crash records |
| `darwin_window.c` | The guest window's primitives (`src/window_os.h`): one Mach allocation, commit by protection, decommit by `VM_FLAGS_OVERWRITE`; `darwin_mem.c`'s handler asks it first |
| `darwin_sys.c` | Process, child processes, desktop, libraries, machine load (Mach host statistics), desktop shortcut |
| `link.txt` | What a program linking the backend adds: Core Foundation (`plat_ui_language`, `plat_user_locale`) |

Not in the backend: `plat_clipboard_set` (common.c calls the application's `plat_clipboard_hook`; no SDL include), and
anything named after a game: environment switches are `plat_config.env_prefix` + name (DKB's `DKB_MEM_HOLES` becomes
`<env_prefix>MEM_HOLES`), module names come from `plat_config.exe_name` and `plat_config.game_module` (+ `.dylib`).
