# src/ps5: PS5 backend

| File | What it is |
|---|---|
| `ps5_int.h` | What the `ps5*.c` parts share |
| `ps5_sce.h` | Backend system call declarations |
| `ps5.c` | Threads made `SCHED_RR`, detached-thread stack reclamation, the 8-byte cpuset affinity, preemption through SIGUSR2 with FreeBSD's machine context, fibers |
| `ps5_sync.c` | The clock from the time-stamp counter (`<env_prefix>PS5_CLOCK=syscall`: `clock_gettime`), locks on `_umtx_op`, the lock profiler |
| `ps5_mem.c` | Platform memory entry points backed by the shared guest window and fault dispatch |
| `ps5_stack.c` | Native stack reservations and direct backing |
| `ps5_window.c` | Shared-window primitives for 64 KiB direct-memory backing, 16 KiB host protections, import lifetimes and sparse tables |
| `ps5_fs.c` | Files under the data root (`<env_prefix>PS5_ROOT`, else `plat_config.ps5_data_dir`), the read-only mode `<env_prefix>PS5_READONLY=1` |
| `ps5_ramfs.c` | Read-only runs: the profile folder in memory (`<env_prefix>PS5_RAM_DIR`) |
| `ps5_sys.c` | `env.txt` read before `main`, stderr through a ring to the kernel log, the exits that drain it, process and system facts, the console's language (`<env_prefix>PS5_LANGUAGE`) |
| `ps5_gametext.c` | Maps `game_text.bin` from direct memory, first in `.preinit_array`; reads only `plat_config` (a const object) for its paths and log tag |
| `link.txt` | What a title linking `libcradlekit.a` must add: the `--wrap=` flags of `ps5_sys.c` (exit, _Exit, _exit, fopen, printf, vprintf, puts, putchar) and `-u hs_gametext_map`; the linker symbols `ps5_gametext.c` reads are listed in its header |

Not in the backend: `plat_clipboard_set` (common.c), `sdl_ps5.h` (the application's SDL subset), and anything named after
a game: log lines start with `plat_config.app_name`, the executable is `plat_config.exe_name`.

## Guest memory

Initialize the shared guest window before reserving guest addresses. HOS uses identity-mapped guest
pointers. The title must choose a span and limit that contain its HOS module, heap, alias and kernel
ranges, and keep RADV's region disjoint. Put the dirty table and GPU bitmap in the title's unloaded
`.lazybss` section. The preinitializer reserves the dirty table for demand backing and maps the
bitmap from zeroed direct memory.

PS5 uses software marks. Lifted stores publish to the shared dirty table, and native producers
publish after writing their outputs. `WIN_EAGER_KB` and `WIN_CHUNK_KB` tune shared window backing.
Both default to 1024 on PS5 and follow the title's environment prefix.

The VM validates Vulkan's aligned import span and retains its 64 KiB backing units. RADV grants GPU access.
Protection of the mapped 16 KiB host pages stays fixed while held. Guest pages in aligned padding can be
released or have their logical protection changed. Other host pages in the unit can independently change
host protection or be decommitted without releasing the held backing.
The Vulkan backend releases the units after the last GPU completion marker and frees the buffer
binding before releasing its backing.

Native stacks reserve a guard and start with 64 KiB of direct backing. Faults find the affected stack
by address and add 64 KiB units independently of the guest-window lock. File I/O pre-backs syscall
buffers in registered stacks. A reaper joins detached pthreads before reclaiming their stacks, and
reclamation failures poison the entry. A fixed thread-ID table bounds same-address mapping retries
without emulated TLS or an extra signal. The memory handler masks preemption while handling faults.

`PS5_CPU_STATS_FRAMES` prints per-thread CPU and guest, host, wait, walk, encode and submit wall
times every specified number of HOS presents. The default is zero.
