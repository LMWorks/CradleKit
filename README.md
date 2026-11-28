# CradleKit

The operating-system layer shared by the Switch static-recompilation runtimes (DKB Recomp, Orbitals, and later
Grapnel): threads and preemption, fibers, clocks, locks, atomics, virtual memory and fault hooks, files, processes and
machine load, behind one C interface (`plat_*`) for Windows, Linux, macOS and PS5. Runtime code includes
`platform.h` instead of calling the OS.

## Layout

| Path | What it is |
|---|---|
| `include/platform.h` | The interface, with `PlatConfig`, the names the application links in |
| `include/fp_x86.h`, `include/fp_arm.h` | The FP control register, inline (lifted code touches it on every operation) |
| `include/linux_pressure.h` | Linux memory-pressure rule (`/proc/meminfo` parsing), shared with the renderer |
| `src/common.c` | What every OS shares: recursive mutexes, once, events, atomic-write clean-up, the clipboard hook, the operations-in-flight recorder |
| `src/window.c`, `src/window_os.h` | The guest window's OS-independent core, and the primitives each backend provides for it (`<os>_window.c`) |
| `src/win32/`, `src/linux/`, `src/darwin/`, `src/ps5/` | One backend per OS; each folder's `README.md` lists its files |
| `tests/` | Game-free tests (`t_*.c`), benchmarks (`b_*.c`), `t.h` (checks), `test_config.c` (the tests' `plat_config`) |
| `tools/build.py` | Builds the library and the tests |
| `tools/check_api.py` | Lists names the runtimes use that `platform.h` lacks |
| `gfx/` | The graphics library, built with `tools/build.py --lib gfx` (`gfx/README.md`) |

## Using it

The application defines the configuration once, as a constant (the backends read it before `main`):

```c
#include "platform.h"
const PlatConfig plat_config = {.env_prefix = "MYGAME_", .app_name = "mygame", .exe_name = "mygame",
                                .game_module = NULL, .ps5_data_dir = "/data/mygame"};
```

and hands its toolkit's clipboard over at start-up, e.g. a two-line wrapper around `SDL_SetClipboardText` given to
`plat_clipboard_hook`.
Compile with `include/` on the include path and link `build/<target>/libcradlekit.a`, with the flags in
`src/<target>/link.txt`. On Windows that includes `-Wl,--disable-high-entropy-va` (MSVC: `/HIGHENTROPYVA:NO`), which
every application using the guest window must link with too: with high-entropy ASLR the process's own heaps and stacks
land anywhere below 6 TiB, and the window [512 GiB, 1 TiB) was already taken in about 51% of 1,399 launches; with it
off, in none of 1,399.

## Memory model

Guest memory lives in one window per process, guest address == host address, reserved once by `plat_win_init`
(`plat_win_*` in `platform.h`; the older `plat_mem_*` group stays until the runtimes have moved, and both work in one
process). Guest pages are 4 KiB everywhere; each has a state (free, reserved, committed) and a protection, and a host
page (16 KiB on macOS and PS5) gets the strongest protection of its guest pages. Pages are committed eagerly or on
first touch, through the library's own fault path. Write tracking is one dirty table (a byte per guest page, right
below the window) and one query, `plat_win_written`; per range the table is filled by the application's lifted code
(`plat_win_mark`), the OS's write watch (Windows, Linux) or write protection and faults. Faults go to the library first,
then to the application's access hook, then to the crash hook. `src/window.c` holds all of that; a backend
(`src/<os>/<os>_window.c`) only reserves, commits, decommits and protects host pages, installs the handler and runs the
OS write watch (`src/window_os.h`). All four backends implement it; the PS5 one has only been compiled and run against a
host-side stand-in of the console's calls (`tests/t_ps5_window_host.c`), never on a console.

Build-time parameters, fields of the application's `plat_config` (0 takes the default):

| Field | Default | Meaning |
|---|---|---|
| `win_base` | `0x80_0000_0000` (512 GiB) | Where the window starts: a multiple of `win_size`. Lower it if a game cannot take pointers above 2^39 |
| `win_size` | `0x80_0000_0000` (512 GiB) | Its size: a power of two, at least 1 GiB. The dirty table is `win_size / 4096` bytes |
| `win_dirty_source` | per OS: Windows, Linux OS watch; macOS protection; PS5 marks | What fills the dirty table where a range asks for the default |
| `win_eager_max` | everything (PS5: 1 MiB) | Commits up to this size get memory at once, larger ones at first touch |
| `win_commit_chunk` | 64 KiB (PS5: 1 MiB) | What a first-touch fault commits around its address |
| `win_flags` | 0 | `PLAT_WIN_CFG_LINUX_MEMFD`: back the window by a memfd for dma-buf export (Linux; also `<env_prefix>WIN_MEMFD=1`) |

At run time `<env_prefix>WIN_DIRTY` (`marks`, `oswatch`, `protect`), `<env_prefix>WIN_EAGER_KB` and
`<env_prefix>WIN_CHUNK_KB` override them; on PS5 the protection source stays refused unless `<env_prefix>WIN_PROTECT=1`.
A lifter that knows the base and size at build time defines `PLAT_WIN_BASE_CONST` and `PLAT_WIN_SIZE_CONST`, and
`plat_win_mark` then stores to a constant address.

## Building and testing

```sh
python3 tools/build.py --target darwin --run      # macOS: library, tests, run them
python3 tools/build.py --target darwin --bench    # the benchmarks (b_*.c: write-tracking costs over 2 GiB)
python3 tools/build.py --target linux --tests     # cross: Linux x86-64 (hookshot-cross clang + sysroot)
python3 tools/build.py --target win32 --tests     # cross: x86_64-w64-mingw32-gcc
python3 tools/build.py --target ps5 --tests       # cross: LLVM 21 for x86_64-sie-ps5 (tests compiled, not linked)
python3 tools/check_api.py                        # the runtimes' uses against include/platform.h
```

C is built as `-std=gnu17 -O2 -g -Wall -fno-strict-aliasing`; the header also compiles as C++20. Python 3 standard
library only.

## Licence

GPL-3.0-or-later (`LICENSE`); see `NOTICE.md` for what came from where, including the MIT notices kept from TotK Recomp.
