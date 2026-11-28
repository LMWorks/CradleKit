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
| `src/win32/`, `src/linux/`, `src/darwin/`, `src/ps5/` | One backend per OS; each folder's `README.md` lists its files |
| `tests/` | Game-free tests (`t_*.c`), `t.h` (checks), `test_config.c` (the tests' `plat_config`) |
| `tools/build.py` | Builds the library and the tests |
| `tools/check_api.py` | Lists names the runtimes use that `platform.h` lacks |

## Using it

The application defines the configuration once, as a constant (the backends read it before `main`):

```c
#include "platform.h"
const PlatConfig plat_config = {.env_prefix = "MYGAME_", .app_name = "mygame", .exe_name = "mygame",
                                .game_module = NULL, .ps5_data_dir = "/data/mygame"};
```

and hands its toolkit's clipboard over at start-up, e.g. a two-line wrapper around `SDL_SetClipboardText` given to
`plat_clipboard_hook`.
Compile with `include/` on the include path and link `build/<target>/libcradlekit.a`.

## Building and testing

```sh
python3 tools/build.py --target darwin --run      # macOS: library, tests, run them
python3 tools/build.py --target linux --tests     # cross: Linux x86-64 (hookshot-cross clang + sysroot)
python3 tools/build.py --target win32 --tests     # cross: x86_64-w64-mingw32-gcc
python3 tools/build.py --target ps5 --tests       # cross: LLVM 21 for x86_64-sie-ps5 (tests compiled, not linked)
python3 tools/check_api.py                        # the runtimes' uses against include/platform.h
```

C is built as `-std=gnu17 -O2 -g -Wall -fno-strict-aliasing`; the header also compiles as C++20. Python 3 standard
library only.

## Licence

GPL-3.0-or-later (`LICENSE`); see `NOTICE.md` for what came from where, including the MIT notices kept from TotK Recomp.
