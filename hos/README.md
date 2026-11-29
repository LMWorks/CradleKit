# CradleKit HOS library

The Horizon side of a Switch static recompilation: the lifted modules run on it as they ran on the console's kernel
and system services. It is built as `libcradlehos.a` (`tools/build.py --lib hos`) on top of the OS layer
(`libcradlekit.a`, `platform.h`) and links with the lifter's guest model (`lift/rt`: `cpu.h`, `dispatch.c`, `excl.c`).

It began as the host runtime of DKB Recomp (`runtime/` @ `465a0f1`), which came from TotK Recomp's: the Switch 1
behaviour of TotK and the Switch 2 behaviour of Donkey Kong Bananza are both kept, and a game picks its generation at
run time (`HosGame.generation`), never by a build switch or a game-version constant. Raging Loop (Switch 1, SDK 7.3.2,
Unity 2018.3) is its first user.

## What a game provides

One definition of `hos_game` (`include/cradlehos/hos.h`) and `plat_config` (`platform.h`), and its module glue: a
`modules.c` the game's build writes from the lifter's output, with the layout (`rt_layout`), the linked function
tables (`rt_linked_modules`), the expected SHA-256 of each ExeFS file (`rt_exefs_sha256`), the patch sets of the
generated `patches.h` (`rt_patch_sets`, `rt_patch_on`, `rt_patch_page_addr`), the default paths and the version
strings (`rt_default_*`, `rt_game_*`, `rt_port_version`). Raging Loop's `tools/build_game.py` is an example.

| `HosGame` field | Default (Switch / Switch 2) | What |
|---|---|---|
| `generation` | `HOS_SWITCH` | Which console's values the fields left 0 take |
| `tick_hz` | 19.2 MHz / 31.25 MHz | CNTFRQ_EL0, the counter `rt_ticks` scales to |
| `cores` | 3 / 6 | Application cores the kernel models (GetInfo 0 says the same) |
| `app_pool` | 0xCD500000 / 9 GiB | The application pool (GetInfo 6); the `APP_POOL` setting overrides |
| `main_priority`, `main_core`, `main_stack` | not checked | What main.npdm must say; the kernel builds the main thread from the file |
| `modules` | none | Per module, the relocation counts, imports, DT_INIT and init_array size `--probe-loader` and the boot check |
| `settings_file` | `<exe_name>.ini` | The settings file next to the executable |

A per-generation choice that is not a field yet (NVN 1 or NVN 2, the timestamp unit of counter reports) reads
`hos_game.generation` where it is made.

## Layout

| Path | What it is |
|---|---|
| `include/cradlehos/hos.h` | The public interface: `HosGame`, `hos_main`, `hos_on_exit`, the per-generation values |
| `core/` | `hos_main.c` (the entry, logging, ticks, fatal errors, crash reports, `--selftest`), `boot.c` (the nn::init::Start driver, main.npdm), `hostfn.c` (host functions at synthetic guest addresses, `HOST_OVERRIDE` / `HOST_OBSERVER`), `patches.c` (the code patch sets), `cfg.c` (settings), `sha256.c`, `hooks.c` (weak defaults for parts not linked), `host.h` (the internal interface) |
| `kernel/` | `kernel.c` (threads on virtual cores, preemption, synchronisation objects), `svc.c` (the SVC entry), `memory.c` (the guest address space, heap, alias region, QueryMemory, write watch) |
| `loader/` | `loader.c`: NSO loading at the layout bases, dynamic linking with the overrides, `--probe-loader` |
| `ipc/` | `ipc.c`: in-process HIPC/CMIF/TIPC, `sm:`, the service table (`IPC_SERVICE`) |
| `services/` | `fs_host.c` (save data, cache storage, host files), `romfs.c` (the RomFS as the extracted folder), `ov_system.c` (oe, applet, account, time, settings, nifm, pl shared fonts, err, aoc, nfp, pctl as host overrides), `ov_hid.c` (nn::hid on `io/` input), `ov_crypto.c`, `ov_network.c` (offline sockets and ssl), `ov_gfx.c` (nv and vi bring-up, nvnBootstrapLoader) |

## Settings

`cfg.c`: `<env_prefix><KEY>` environment variables over the settings file over the rows of `cfg.c`'s table. The keys
the library reads: `TRACE` (svc, host, ipc, fs, sched, perf, all), `CONSOLE`, `TIMER_1MS`, `ASSUME_FOCUS`, `LANG`,
`LOCALE`, `OPERATION_MODE`, `APP_POOL`, `ASYNC_PREEMPT`, `FREE_CORES`, `STALL_DUMP`, `SPIN`, `SPIN_HANDOFF_US`,
`SCHED_HANDOFF`, `CORE_DIAG`, `CORE_WAITS`, `MUTEX_SPIN`, `HEAP_LAZY`, `FRZ_LAZY`, `REEXEC`, `SVC_SLOW`,
`HOSTFN_FAST`, `SHARED_FONTS`, `EXEFS`, `ROMFS`, `PROFILE_DIR`.

## Not here yet

From DKB Recomp's runtime, in the order they are needed: the NVN API implementation and the Vulkan back end (both
generations, NVN 1 the default), audio (`audren:u` on `io/`'s renderer, AudioOut),
the movie decoders, the software keyboard on `io/`, the probes that were game-free (kernel, IPC, the fs save
transactions) as `hos/tests/`. `engines/README.md` says how engine-wide fixes (Unity) will be found.
