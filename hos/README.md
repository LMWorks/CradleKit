# CradleKit HOS library

The Horizon side of a Switch static recompilation: the lifted modules run on it as they ran on the console's kernel
and system services. It is built as `libcradlehos.a` (`tools/build.py --lib hos`) on top of the OS layer
(`libcradlekit.a`, `platform.h`) and links with the lifter's guest model (`lift/rt`: `cpu.h`, `dispatch.c`, `excl.c`).

It began as the host runtime of DKB Recomp (`runtime/` @ `465a0f1`), which came from TotK Recomp's: the Switch 1
behaviour of TotK and the Switch 2 behaviour of Donkey Kong Bananza are both kept, and a game picks its generation at
run time (`HosGame.generation`), never by a build switch or a game-version constant. Raging Loop (Switch 1, SDK 7.3.2,
Unity 2018.3) is its first user; Orbitals (Switch 2, SDK 21.4.2, Unreal Engine) its first Switch 2 one.

## Process exit

Closing the window while the guest holds an `nn::oe` exit handling section posts one
`ExitRequest` (4), even if the notification queue is full. The window exit worker waits
up to 15 seconds for the outermost section to be released. Without a section, the
worker proceeds immediately. Scripted stops bypass the applet request.

Guest `ExitProcess`, window close, the bootstrap checkpoint and a timed stop share one exit
owner. Before flushing saves or releasing graphics resources, `kern_begin_exit` requests a
stop at guest checkpoints and outermost host returns. The window loop stays available for
synchronous requests. A blocked kernel wait, sleep or activity pause cannot return to guest
code after the stop. NVN sync waits check for termination while waiting, so a stopped
producer cannot strand the exit owner. Normal GPU failures still reach a running guest.

The OS reclaims the parked threads when the process exits. If an active guest fails to
reach a safe point within two seconds, the runtime reports its handle and aborts before
tearing down resources it might still use.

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
| `core/` | `hos_main.c` (the entry, logging, ticks, fatal errors, crash reports, `--selftest`), `boot.c` (the nn::init::Start driver, main.npdm), `hostfn.c` (host functions at synthetic guest addresses, `HOST_OVERRIDE` / `HOST_OBSERVER`), `patches.c` (the code patch sets), `cfg.c` (settings), `settings.c` (the settings window before the game: its rows from the table, what the player changed into the
store), `control.c` (the game's name and icon for the windows: the NACP and icon of the `.nup`, or
`control.nacp` / `icon.jpg` beside the RomFS or ExeFS), `sha256.c`, `hooks.c` (weak defaults for parts not linked), `engine_ue.c` (the engine facts a lifted module registers, and Unreal's console variables the settings ask for: hos/engines/README.md), `game_args.c` (`GAME_ARGS` to nn::os before nninitStartup), `host.h` (the internal interface) |
| `kernel/` | `kernel.c` (threads on virtual cores, preemption, synchronisation objects), `svc.c` (the SVC entry), `memory.c` (the guest address space, heap, alias region, QueryMemory, write watch) |
| `loader/` | `loader.c`: NSO loading at the layout bases, dynamic linking with the overrides, `--probe-loader` |
| `ipc/` | `ipc.c`: in-process HIPC/CMIF/TIPC, `sm:`, the service table (`IPC_SERVICE`) |
| `nvn/` | The NVN API (both generations; NVN 1 by default, NVN 2's procs and behaviour when `HosGame.generation` is `HOS_SWITCH2`): `nvn_api_core.c`, `nvn_api_obj.c`, `nvn_api_cmd.c` (command recording), `nvn_api_nvn2.c`, `nvn_ext.c`, `nvn_procs.c` with the proc tables, `nvn_tex.c` (block-linear layout), `gfx_c0.c`; `gfx_null.c` the back end without a GPU and the back-end choice; `gfx_core.c` the back end on CradleKit's graphics core (gfx/core: the recordings in its format at submit, the bindless table, programs, pools; `GPU=null` keeps the null one; `CORE_*` settings in its header); `present.c` (pacing, game clocks, --seconds and shots, the vsync clock without a window); `ov_gfx.c` (nv, vi, nvnBootstrapLoader); `cap_hos.c` (the NVN capture's recorder host and replay adapter: `CAPTURE=<file>`, `--replay`, `--cap`; gfx/cap); `gfx.h` the back-end interface |
| `services/` | `fs_host.c` (save data, cache storage, host files; one process per profile, held with `<profile>/instance.lock`), `romfs.c` (the RomFS as the extracted folder, or read in place from the game's `.nup` package: `--romfs game.nup`), `ov_system.c` (oe, applet, account, time, settings, nifm, pl shared fonts, err, aoc, nfp, pctl as host overrides), `ov_hid.c` (nn::hid on `io/` input), `audio.c` (audren:u, aud:u, audout:u and nn::audio's output streams on `io/` audio), `ov_opus.c` (the hardware Opus decoder on libopus; built with `HOS_OPUS=1` and libopus on the link), `ov_crypto.c`, `ov_network.c` (offline sockets and ssl), `ov_online.c` (friends, ldn, nsd, eShop and the rest of nifm and ssl, offline), `ov_chat.c` (GameChat never started), `ov_time2.c` (time zone and network clock calls, the C and C++ clocks, the Switch 2 SDK musl's clock pointers), `ov_movie.c` (`movie::Decoder` on `io/media`: H.264 to NV12 in the client's buffers and AAC to PCM16, a decode thread per decoder, on the renderer's Vulkan device; nxnative's protocol), `ov_codec_video.c` (the Switch 2's `nn::codec` video decoders, VP9 / AV1 / H.264 on `io/media` with NV12 and RGBA reads into the client's memory, VP8 black pictures; `nn::syncpt` sync point events for their sync handles; a decode thread per decoder; nxnative's protocol, every SDK 19 to 22 entry point) |

## Settings

`cfg.c`: `<env_prefix><KEY>` environment variables over `--set` over the player's store (`<profile>/settings.ini`:
what the settings window changed, and only that) over the settings file next to the executable over the rows of
`cfg.c`'s table, with the game's own rows (`HosGame.settings`: new keys, or another default for a library key) over
the library's. The keys
the library reads: `TRACE` (svc, host, ipc, fs, sched, perf, all), `CONSOLE`, `TIMER_1MS`, `ASSUME_FOCUS`, `MOUSE_CAMERA` (the mouse
camera's sensitivity, 0 = off: the cursor is never captured), `LANG`,
`LOCALE`, `OPERATION_MODE`, the window's `WINDOW_SIZE` (WxH; a resize by hand saves it), `WINDOW_MODE` (window or
fullscreen; F11 saves it), `WINDOW_DISPLAY` (the monitor, 0 the system's choice), `MUTE_BACKGROUND` (silent out of
focus), `PAD_BACKGROUND` (controllers count out of focus; 0 by default, as nxnative), `GRAPHICS_SCALE` (Switch 2 graphics scale tier, 0 the default), `APP_POOL`, `ASYNC_PREEMPT`, `FREE_CORES`, `STALL_DUMP`, `SPIN`, `SPIN_HANDOFF_US`,
`SCHED_HANDOFF`, `CORE_DIAG`, `CORE_WAITS`, `MUTEX_SPIN`, `HEAP_LAZY`, `FRZ_LAZY`, `REEXEC`, `SVC_SLOW`,
`HOSTFN_FAST`, `SHARED_FONTS`, `EXEFS`, `ROMFS` (a folder or a `.nup`), `PROFILE_DIR`, `MOVIE_DEVICE` (`own`: io/media picks its devices), `MOVIE_DECODER` (`software`: every video codec in software, for `movie::Decoder` and `nn::codec` alike), `UE_FPS`, `UE_TEXTURE_POOL` (Unreal's frame limit and texture pool, `core/engine_ue.c`), `GAME_ARGS` (the game's arguments, split at spaces, in place before nninitStartup: Unreal's `-NVNTempMemoryPageSize=` and other memory options); the capture's `CAPTURE`, `CAPTURE_AT`, `CAPTURE_FRAMES`,
`CAPTURE_IMAGE`, `CAPTURE_VERIFY`, `CAPTURE_GPU`, `CAPTURE_SCOPE`, `REPLAY_SERIAL` (`nvn/cap_hos.c`).

`<env_prefix>MIRROR_COVERAGE` names an output file for outlined MIRROR helper counts on Windows x86-64. Compile
the lifted chunks with `-DRT_MIRROR_COVERAGE` for the collection build. This selects separate counting helpers
and passes the original guest function entry through inlining and tail calls. Ordinary lifted builds use the
production helpers with no coverage probe. Start with an outlined lift, set the output path, run the workload,
and exit normally. The runtime writes every nonzero mapped count as `module+0xoffset calls` with NSO build IDs
in the v2 header and separate unmapped and dropped totals. The exit snapshot can exclude helper calls still
in flight. Already-inline stores make no outlined calls, so collect from the same starting lift when comparing
runs. Use the report with the lifter profile’s [`outline_coverage`](../lift/README.md) key.

### The settings window

A game run (no probe mode, a window) starts with the settings window (`core/settings.c` on `io/ui`), on the main thread
before the game's: the rows `settings.c` names, by group (Display, Game, Controls, Audio, Performance; `METAL_HUD` on
macOS only), then "Advanced settings" folded (its state kept as `LAUNCHER_ADVANCED`); a row the environment or `--set`
fixes is greyed with the reason. Play starts the game, Quit or closing the window ends the process; either way only the
values that differ from their base (the settings file's, else the row's default) are written to
`<profile>/settings.ini`, and "Reset to defaults" brings every row back to its base. "Show this window at launch" is
`LAUNCHER`; unticked, holding Option (macOS) or Shift (Windows) at launch or `--launcher` shows it again, and
`--no-launcher` skips it. It never shows with `--seconds` or `INPUT_SCRIPT` (tests, route scripts) or without a
window. A game names its own rows, regroups or hides the library's and changes their defaults through
`HosGame.settings` (`cradlehos/hos.h`). `LAUNCHER_TEST` runs the window's test commands (`cio_ui.h`). A windowed test run that must not take the
focus from the person at the machine sets SDL's `SDL_WINDOW_ACTIVATE_WHEN_SHOWN=0` and, on macOS, `SDL_MAC_BACKGROUND_APP=1`
(both windows then open without activating the process).

`NVN_SYNC_PARK` (default 1) lets `nvnSyncWait` sleep until the sync is published, with a 1 ms wake
interval to check shutdown and device loss. Requests shorter than 1 ms keep polling to avoid rounding
up on hosts with millisecond timers. Set it to 0 to poll all unpublished syncs. Once a fence is
published the backend handles completion as usual.

`DIAG_POOL_LOG` (unset by default) logs `pooldiag: init` and `pooldiag: fini` lines with pool size, flags, address, guest caller and host duration in milliseconds for `nvnMemoryPoolInitialize` and `nvnMemoryPoolFinalize`.

With `TRACE=perf`, `nvn: perf frame` reports the presenting guest thread, requested interval, wall time
between present returns, and time between requested display slots. The activity records contain the group,
guest thread handle, guest entry address, call count, and six durations in milliseconds. Calls are charged
to the interval in which they finish. Threads can overlap. The overflow row groups activity beyond 16 threads.
Timeline entries contain the group, thread, signed start offset from the frame timestamp in microseconds,
duration in microseconds, and submit or sync ticket (0 if unknown). Submit spans cover the core call, and
pace spans cover the movie tick. The timeline holds up to 128 spans per interval and reports any drops.

| Group | Durations in order (unused columns are zero) |
|---|---|
| `submit` | Lock entry and acquisition, pending operations, NVN walk, core submit, submit tail |
| `sync` | Total call, waiting for the sync to be signalled, completion observation, backend wait, ticket wait including readbacks (inside backend wait) |
| `acquire` | Total guest acquire, pacing inside acquire |
| `present` | Present lock, surface acquire, submit lock, pending operations, core present, bookkeeping and periodic reports |
| `wsi` | Prior blit fence, swapchain image acquire, queue present (subsets of the present timings) |
| `pace` | Movie tick, requested slot lead (deadline slack) |

The Vulkan submit profile also reports GPU timestamp intervals between consecutive recorded batches in
`batch_gpu_gap_ms`. Timestamp pairs are attributed when harvested. The interval can include present
copies and other queue work outside those batches.

## Not here yet

NVN 2's drawing on the graphics core is partial: textures, samplers and images go through the core's descriptor
pools (gfx/core/README.md), compute dispatches run with c0 packed per dispatch (`gfx_core.c` `put_c0`), graphics
stages get their c0 (`gfx_c0_fill`: storage buffer tables, point size, sample positions) whenever it changes
(`put_graphics_c0`), and storage buffers in graphics stages go through the guest page table. Orbitals (2026-12-01, M4 KosmicKrisp and RTX 4060) draws its
interface (the photosensitivity warning, the start prompt, the controller icons) but not the Unreal logo, the title
logo or the background; NVN 1's image slots are not given to the core yet. NVN 2's graphics push blocks go to the
graphics stages as bank 17 (`put_graphics_push`), where the translator reads banks 24 to 29.
From DKB Recomp's runtime, in the order they are needed: the Vulkan back end (with the window on `io/window` and the
shaders through `gfx/shader`),
the movie decoders beyond H.264 + AAC in CPU output (`services/ov_movie.c`: VP9, the native texture mode; `nn::codec`'s GPU route, `GetDecoderImagePoolNativeImageHandle`, in `services/ov_codec_video.c`), the software keyboard on `io/`, the probes that were game-free (kernel, IPC, the fs save
transactions) as `hos/tests/`. `engines/README.md` says how engine-wide fixes (Unity) will be found.

### Display measurements

`TRACE=perf` adds `display: queue` with the core frame, swapchain generation,
present ID, requested software target and host queue timestamp. Vulkan keeps its
normal FIFO depth and acquires the swapchain image at present.

On supported drivers, guest acquire opportunistically polls GOOGLE timing and
KHR completion after the software deadline. KHR polls use timeout zero. Missing
feedback never gates a frame. Set `CG_VK_DISPLAY_FEEDBACK=0` to keep only the
host queue markers. It defaults to `1` under `TRACE=perf`.

- `display: actual` reports driver display time, the adjacent interval and
  previous image's refresh count. Missing adjacency gives zero interval and hold.
- `display: completion` is when the host observed completion of a recent
  present ID. Use displayed-present ETW on Windows without GOOGLE timing.

### SDK libc imports and game entry hooks

`HLE_LIBC` defaults to `1`. Set `HLE_LIBC = 0` in the settings file or pass `--set HLE_LIBC=0` to use the lifted SDK
implementation. A HOS port regenerates its SDK and compiles its lifted code with `-DRT_HOS_LIBC` to link the hooks.
The lifter puts the fast paths in the SDK definitions of memcpy, memmove, memset, memcmp, memchr, strlen, strnlen,
strcmp, strncmp, strchr and strrchr. Calls through the PLT, function pointers and direct calls into those entries
all reach the same code. The loader writes the original guest address to JUMP_SLOT, GLOB_DAT and ABS64
relocations. Explicit host overrides, PLT observers and game-defined entry hooks keep precedence.

The hooks can fall through to lifted code. Comparisons that find a difference let the SDK return its exact
integer result. Explicit byte ranges outside the HOS guest address limits also fall through. Copies and fills over
256 KiB use the lifted implementation to keep its intermediate write marks and interrupt polls.

The handlers use `RT_HOST` on access and return guest addresses. Copy, move and fill mark the full guest destination
range after writing through `hos_mark_guest_write(dst, size)` (also available to game hooks in `cradlehos/hos.h`).
Zero-length operations touch no pages. The platform window uses `plat_win_mark_range`. When the zero-based
HOS soft-watch backend is present,
`PLAT_HAS_SOFT_WATCH` enables a second mark using the original guest destination. The HOS table indexes guest
addresses directly, including when `RT_MEM_BASE` is nonzero. Bulk marks cover all pages independently of the
GPU page filter for short lifted stores.

To supply game or engine replacements, add `hook` rows to the game's lifter table, regenerate the selected modules and link the matching
`RT_ENTRY_HOOK(name)` definitions from `lift/rt/entry_hook.h`. See the lifter README for the selector syntax and ABI.

The standalone loader relocation fixture links the loader directly. On macOS, after building the kit library:

```sh
clang -O1 -Wl,-dead_strip -Ihos/core -Ihos/include -Ilift/rt -Iinclude -Itests \
    hos/tests/standalone/t_hos_libc_bind.c \
    build/darwin/libcradlekit.a -framework CoreFoundation -o "$TMPDIR/t_hos_libc_bind"
"$TMPDIR/t_hos_libc_bind"
```


### NVN WaitSync index

`CG_NV_WAIT_INDEX=0` keeps the original WaitSync record scan. With the default
`1`, the recording tracker can store a bounded sequence of sync objects in a
finished command copy. The producer's current state and fence are still read
at submit time. Untracked or over-capacity recordings and async clones use the
original scan. `CG_NV_WAIT_INDEX_CHECK=1` checks the sequence against the
recording before resolving any fence.
### Hitch trace

Set `HOS_HITCH_MS=75` to dump an event window when the interval between guest
presents exceeds 75 ms. The default `0` disables tracing. The timed interval is
measured after each guest present returns from the graphics backend. A bounded
32,768-event ring keeps timestamps without writing during ordinary frames. A
background thread dumps the long frame, 50 ms of lead-in and 30 ms of follow-up.
The header gives the oldest retained timestamp, the per-window present count
(`frame`) and the cumulative backend count (`total_frame`). Use the latter to
match `nvn: perf frame` across window recreation. The writer reports
dropped windows if its 16-window queue fills.

Each event is `ns,host_tid,guest_tid,event,site,a,b`. Timestamps are host
monotonic nanoseconds and Windows uses QPC. Sort by timestamp when correlating
overlapping threads. The payloads are hexadecimal:

- `key_signal` records the signaling thread for a condition wait of at least
  10 ms. Its payload is the key and the selected guest thread handle. The
  selected thread may still need to reacquire the mutex before it resumes.
- Guest acquire, present, sync and submit entry events carry the lifted return
  address in `a`. Acquire deadline and wake carry the deadline in `a` and the
  image index in `b`. Acquire end follows re-entry to the guest core.
- `present_core_begin` and `present_end` bracket reacquiring the guest core
  after present callbacks. Both carry the guest frame number in `a`. On PS5,
  `flip_wait_begin` carries the requested flip in `a`. `flip_wait_end` carries
  the observed flip in `a` and the Vulkan result in `b`.
- Match `submit_wait`, `submit_owner` and `submit_release` by host TID and
  site. Pending operation pairs carry bytes and resource ID. Encode end
  carries recording bytes and submit ticket. Readback and invalidation carry
  backing address and bytes.
- Save mount, commit, worker, unmount and join spans identify the request,
  worker and waiting thread. File read pairs give offset and byte count
  requested or returned. Negative results appear as two's-complement values.
  RomFS request spans carry the logical handle and byte count.

Set the title's prefixed `SVC_SLOW=1` to log guest SVCs taking at least
100 ms. It is off by default. The line has timestamps on the hitch clock,
both thread IDs, the guest call site, input registers x0–x3 and output x0.

For gaps between recorded calls on Windows, use the host TIDs and timestamps
with a scheduling, sampled-stack, file I/O and hard-fault ETW recording.
Map lifted PCs with the game's symbol tools.

### Guest thread sampling on Windows x64

The sampler is off by default. Enable it with `--set HOT_SAMPLE=1`. Choose a start frame and duration with
`HOT_SAMPLE_FROM` and `HOT_SAMPLE_SECONDS` in the settings file or additional `--set` arguments.

`HOT_SAMPLE_FROM` defaults to 0 (start at boot), and `HOT_SAMPLE_SECONDS` defaults to 20. The start frame is a
threshold on the highest NVN present count seen. Duration is wall time. The default interval is 500 microseconds
between rounds, subject to timer and scheduler latency. If a round takes that long by itself, the sampler waits
one interval before starting again. On an orderly exit before the deadline it writes the available samples.
The filename is the log path plus `.hot-sample.txt`. When stderr goes to a file that path serves as the log, and
when neither log path is available the file goes beside the executable.

The sampler labels the guest main thread as game and other guest threads as workers. HOS assigns roles explicitly
to its graphics completion and audio output helpers. A game can supply `HosGame.sample_worker_role` to label a
guest worker from its entry address and initial argument.
Known ntdll wait and sleep syscalls count toward the wait share and are omitted from guest rankings.

The sampler uses x64 PE unwind metadata to attribute PCs. An entry without an unwind extent can match at the
entry address itself. Aliased entries, unrecognized lifted spans and out-of-line helpers can contribute to
runtime/image-unmapped. Inlined SIMD is part of the caller. The report shows mapping coverage, failed samples,
already-suspended targets and timing totals and a maximum for the suspend/context/unwind/resume attempts. The
current sampler runs on Windows x64. Mapping and report tests run on macOS as well. The final report section lists
every observed lifted entry with its exclusive and inclusive counts summed across roles, for deriving lift profiles.

### Native CPU sampling on Windows x64

Set the game's environment prefix plus `NATIVE_SAMPLE=1` before launch. The default is off. Native sampling
can run alongside `HOT_SAMPLE` and `MIRROR_COVERAGE`. The two samplers keep independent windows and reports and
serialize thread suspension when both run. Native sampling covers the NVN submit caller during flattening, render-core execution and state carry, and the Vulkan recorder
thread when present. `NATIVE_SAMPLE_PRESENT=1` also samples the presenting guest thread outside the submit scope.
Sampling guards each PE unwind step and leaves the loader's DLL reference counts alone. Unwinding past a
third-party DLL frame requires usable metadata and the bounded `RtlVirtualUnwind2` API on Windows 11.
On older Windows versions the frame is still counted as the last frame of its stack.

- `NATIVE_SAMPLE_FROM` defaults to 1. `NATIVE_SAMPLE_THROUGH` is inclusive and defaults to 0 (no frame limit).
  Frame N is the interval after present N−1, based on the cumulative NVN present count shared with the render timing log.
- `NATIVE_SAMPLE_SECONDS` is a safety limit after the start frame, default 60. `NATIVE_SAMPLE_US` sets the mean
  interval, default 750 microseconds. Scheduling and suspend costs can lower the achieved rate.
- `NATIVE_SAMPLE_WINDOW` defaults to 120 frames. Use 0 for only the whole-capture tables.

At orderly game exit the sampler writes `.native-sample.txt` beside the log with
self and inclusive counts, top leaf-to-root stacks, known wait counts and suspension diagnostics. Unstripped
GNU-mode LLD builds provide local PE/COFF function names. DbgHelp can use available local symbols or exports.
An unresolved frame retains the DLL name and RVA where available. Counts describe observed user-mode contexts.
Suspending a thread cannot identify every descheduled thread, so the non-wait percentages estimate CPU activity.

An arena can call `hos_mem_discard(addr, size)` while it exclusively owns a released block.
It advises writable anonymous pages in the heap and alias regions, keeping a full host page at
each end and excluding pages held by GPU mappings. `<env_prefix>MEM_DISCARD=0` disables the
feature (on by default on macOS; Linux needs `<env_prefix>MEM_DISCARD=1`, since `MADV_DONTNEED` interacts with the
OS write watch and is unmeasured there). `<env_prefix>MEM_DISCARD_MIN` sets the minimum block size in bytes (default 1048576).
Call `hos_mem_discard_reuse(addr, size)` before reissuing storage so macOS can restore its normal
accounting. Initial contents can be old bytes or zeros. Linux discards with `MADV_DONTNEED`.
Windows and other hosts leave the memory alone. The periodic core log reports cumulative bytes
advised and successful advice calls.

With `TRACE=perf`, the NVN core logs sampled resolution data every 120 presents. Rows show
the output texture and crop, bound render-target extents and formats, and viewport slots and
rectangles. For NVN2 evaluate calls they also show the scene color, depth, motion, output and
input/output rectangles with the selected upscale path. On a guest shader-based upscale path,
NVN exposes the render targets and viewport state; it has no player or motion-vector labels for
those shader resources.


### PS5 guest memory

PS5 HOS uses the shared platform window and requires a full zero-based lift with software store
marks. `MARK_BITMAP` defaults to `1` and gates lifted marks on GPU-visible mappings. Set it to `0`
to publish marks for every lifted store. Native HOS producers publish dirty ranges at completion.
CPU-visible buffer pools use ordinary IMPORT.

On desktop hosts, `WRITE_WATCH` accepts `auto` (default), `soft`, or `os`. With `auto`, Windows and
Linux without `uffd-wp` / `PAGEMAP_SCAN` (kernels older than 6.7) use software marks when the build
includes `RT_SOFT_WATCH_MARKS` and `RT_HOST_STORES_MARKED`; Linux 6.7+ and macOS default to OS write
tracking with `WRITE_WATCH=soft` available as opt-in.
