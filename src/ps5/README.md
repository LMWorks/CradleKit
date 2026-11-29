# src/ps5: PS5 backend

Files the backend is expected to produce (Orbitals' split; port from the snapshots of Orbitals' `ps5*.c` and DKB's
monolithic `ps5.c`, taking every `plat_*` either implements):

| File | What it is |
|---|---|
| `ps5_int.h` | What the `ps5*.c` parts share |
| `ps5_sce.h` | The system calls the SDK's headers lack (Orbitals' copy: a superset of DKB's) |
| `ps5.c` | Threads made `SCHED_RR` with stacks from `ps5_mem.c`, the 8-byte cpuset affinity, preemption through SIGUSR2 with FreeBSD's machine context, fibers |
| `ps5_sync.c` | The clock from the time-stamp counter (`<env_prefix>PS5_CLOCK=syscall`: `clock_gettime`), locks on `_umtx_op`, the lock profiler |
| `ps5_mem.c` | The old guest window (`plat_mem_*`, [0x24_0000_0000, 0x80_0000_0000)) backed with direct memory in 64 KiB units, GPU pins, write watch, the fault handler (the old window's backing and watch, then the new window's `ps5_win_fault`, then the hooks and the crash hook) and its hooks, the PS5-only `plat_mem_*` and `plat_ps5_*` calls, crash records |
| `ps5_window.c` | The guest window's primitives (`src/window_os.h`, core `src/window.c`): the window reserved in 16 GiB pieces at `plat_win_init`, 64 KiB direct-memory units zeroed at a scratch mapping before they are placed, given back under a reservation, GPU-pinned units kept with their GPU bits; the tables (dirty, page, host-page, units) backed in 256 KiB parts at first touch, the dirty table being the image's (`.bss.plat_win_dirty_table`, which the title's linker script puts in `.lazybss`; `ps5_gametext.c` leaves it reserved at start); refused while the old window is reserved (a title sets `PLAT_WIN_CFG_PS5_NO_OLD_WINDOW` to use this interface: one or the other, never both); MARKS by default, PROTECT only with `<env_prefix>WIN_PROTECT=1`, no OS watch. Not run on a console yet: `tests/t_ps5_window.c` is the check to run there first; `tests/t_ps5_window_host.c` runs the logic on macOS over stand-ins of the console's calls |
| `ps5_fs.c` | Files under the data root (`<env_prefix>PS5_ROOT`, else `plat_config.ps5_data_dir`), the read-only mode `<env_prefix>PS5_READONLY=1` |
| `ps5_ramfs.c` | Read-only runs: the profile folder in memory (`<env_prefix>PS5_RAM_DIR`) |
| `ps5_sys.c` | `env.txt` read before `main`, stderr through a ring to the kernel log, the exits that drain it, process and system facts, the console's language (`<env_prefix>PS5_LANGUAGE`) |
| `ps5_gametext.c` | Maps `game_text.bin` from direct memory, first in `.preinit_array`; reads only `plat_config` (a const object) for its paths and log tag |
| `link.txt` | What a title linking `libcradlekit.a` must add: the `--wrap=` flags of `ps5_sys.c` (exit, _Exit, _exit, fopen, printf, vprintf, puts, putchar) and `-u hs_gametext_map`; the linker symbols `ps5_gametext.c` reads are listed in its header |

Not in the backend: `plat_clipboard_set` (common.c), `sdl_ps5.h` (the application's SDL subset), and anything named after
a game: log lines start with `plat_config.app_name`, the executable is `plat_config.exe_name`.
