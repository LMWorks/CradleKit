# CradleKit lift: the lifter

The AArch64-to-C lifter shared by the Switch static-recompilation runtimes (DKB Recomp, Orbitals, and later Grapnel):
it reads a game's ExeFS (a folder or a `.nup` package), finds its functions, and writes one C function per guest
function, with guest addresses as host addresses, flags and the busiest registers in C locals, O(1) indirect
dispatch, run-time switchable code patches, and FP/SIMD lowered to portable C that builds for x86-64 and arm64 hosts.
`rt/` holds the guest model the emitted C compiles against. It is part of CradleKit (`lift/`, beside the OS layer in
`../include` and `../src`, which `rt/` and its tests use); it began as the separate repository CradleLift, merged in
with its history. This first version is DKB's and Orbitals' lifters merged into one: with a game's legacy profile it
writes their output byte for byte (see "Equivalence check").

## Layout

| Path | What it is |
|---|---|
| `cradlelift/` | The lifter: `gen.py` (discovery, chunking, emission), `lifter.py` and `simd_c.py` (instructions to C), `flags.py` and `regs.py` (local NZCV and registers), `jumptables.py`, `patches.py` (patch tables), `engines.py` (engine rules for `match` rows), `unreal.py` (Unreal facts for the runtime), `layout.py` (module bases), `module.py`, `nso.py`, `exefs.py` and `nup.py` (input), `options.py` (emit options), `profile.py` (a game's profile), `lz4block.py`, `hostmem.py`, `__main__.py` (command line) |
| `rt/` | The guest model: `cpu.h` (Cpu, flags, memory, exclusives, atomics), `simd.h` and `simd_fp.h` (the FP/SIMD lowering's helpers), `fp_x86.h`, `fp_arm.h`, `excl.c` (the exclusive monitor's shared state), `dispatch.c`, `dispatch.h` (the indirect-branch table), `dispatch_runtime.h` (what dispatch needs from a runtime) and `engine_facts.h` (the engine facts a module registers with its runtime) |
| `tests/` | Game-free tests (below); `tests/run.py` runs them all |
| `engines/` | Engine rules for `match` rows (`unity2018.toml`) |
| `tools/` | `equiv.py` (compares two outputs), `spin_waits.py` (spin-loop rows for a table), `lift_coverage.py` (what a game has that the lifter cannot lift), `peek_words.py`, `self_loops.py` (host branches to themselves beyond the guest's own: loads clang hoisted out of a wait; `--baseline` makes it a check) |
| `profiles/` | Game profiles and their patch tables: local only, ignored by git (`*.example.toml` are tracked templates) |

## Usage

Python 3.12 or later with NumPy; `lz4` is used when installed (otherwise a built-in decoder), a `.nup` whose ExeFS
is zstd-compressed (DKB's) needs Python 3.14's `compression.zstd` (or extract it to a folder), and an NSO whose
segments are ZBIC-compressed (firmware 22+'s zstd variant, OoT's main; Grapnel's nx2/zbic.py) needs the `zbic`
package (`pip install zbic`, GPL-2.0). Segments are checked against their SHA-256 when the NSO says so.

```sh
python3 -m cradlelift gen --exefs <dir|game.nup> --out <dir> --profile profiles/<game>.toml [--jobs N]
python3 -m cradlelift layout --exefs <dir|game.nup> [--profile ...]     # the module bases
python3 -m cradlelift options                                          # every option and its default
python3 -m cradlelift check --profile <file> [--exefs ...]             # a game's profile and table (below)
python3 -m cradlelift fingerprint --exefs <x> --module main <off> ...  # engine-rule blocks for these functions
```

`gen` writes `layout.h`, `layout.json`, `patches.h` and per module `<mod>_NNNN.c`, `<mod>_table.c` and `manifest.json`
(see `cradlelift/gen.py`). `--modules`, `--limit`, `--chunk-fns`, `--chunk-bytes`, `--big-fn` are the originals'
switches. `--jobs` defaults to the CPU count capped by free memory (1.5 GiB a worker). Generated sources and manifests
carry the profile's marker so a commit check can refuse them.

A successful lift publishes `lift-stamp.json` with the SHA-256 of the lifter source and rules, the profile and its
active patch and function lists, and the ExeFS modules and optional code mods. It records the effective layout and
emission options, including module selection. Worker count and local paths do not affect the stamp. Game builders
use `tools/cradle_build.py`'s `checked_lift` with the expected profile, ExeFS and any generation overrides before
compiling. The check rejects a missing or mismatched stamp and holds the generated directory stable during the build.
An interrupted lift leaves no valid stamp.

## Profiles and patch tables: the game's files, the lifter's formats

A game keeps its profile and its patch table **in its own repository** (DKB: `lift/dkb458752.toml` and
`recomp/patches-dkb458752.txt`); the lifter defines both formats and applies them. `profiles/` here holds only the
templates `dkb.example.toml` and `orbitals.example.toml`.

A profile (TOML, `cradlelift/profile.py`) is everything that is one game's: `name`, `patches` (its patch table, path
relative to the profile), `modules`, `[build_ids]` (the lift refuses another build), `[layout]` and `[options]`. A game
whose repository refuses files carrying its generated-code marker writes `marker = "@<file>:<NAME>"`: the value of the
assignment `NAME = "..."` (string literals joined by `+`) in that file, relative to the profile, read without running
it (DKB: `@../tools/check_content.py:GENERATED_MARKER`).

`python3 -m cradlelift check --profile <file> [--exefs <dir|file.nup>]` is what a game's CI runs: it parses the profile
and the table, and with the ExeFS also checks the build ids and every patched word against the game's code, without
lifting.

Set `hot_functions = "hot-functions.txt"` in the profile to collect listed entries into separate chunks. The list
contains one `module+0xoffset` per line, relative to that module's base. Blank lines and `#` comments are allowed.
The per-module manifest names those translation units in `hot_chunks`. Game builds compile them at `-O2` and use
their ordinary optimization level for the rest. Omit the list or pass `gen --no-hot-list` to disable the split.

On x86, the SIMD runtime uses packed host instructions for TBL/TBX, unsigned maximum reductions, signed
saturating narrows to 8 or 16 bits, and floating-point vector conversions from single precision to 32-bit
integers without a fixed-point scale. Define `RT_SIMD_PORTABLE` when compiling the lifted code to use the
portable implementations for those instructions. The packed narrow and conversion paths defer to portable
code when FPSR tracking is enabled.

`played_functions` accepts the same file format. With that list, `reg_locals` applies only to listed entries.
Registers required by the pinned calling convention still follow that convention. Without a list, or with
`gen --no-played-list`, the register budget applies to all eligible functions.
With full per-store dirty marking, the lifter outlines MIRROR tracking for unobserved functions in profiled modules.
Hot chunks and played functions use inline tracking. Set `outline_coverage = "mirror-coverage.txt"` at the top of the
profile to also keep functions with at least `[options]` `outline_min_calls` calls inline. Each row is
`module+0xoffset calls`, with a decimal call count. Blank lines and `#` comments are allowed. The v2 header records
the full NSO build ID for each module and the lifter checks it against the ExeFS. HOS can write this file on exit
using [`MIRROR_COVERAGE`](../hos/README.md). Coverage changes the inline set without affecting register locals or hot
chunks. `--no-played-list` disables outlining even when a coverage file is present. The lifter records the effective
coverage file in the lift stamp, so changing the data or threshold requires a relift.

Clang x86-64 Windows and Darwin builds use the helpers with the default constant guest span and built-in software
marks. The helper symbols require the
`preserve_all` ABI. ELF builds use inline tracking because lazy PLT binding can clobber preserved registers. A NULL
ownership bitmap uses inline dirty marking with no helper calls. Set `outline_unplayed_stores = false` in `[options]`
to keep tracking inline throughout.

Table rows (`cradlelift/patches.py`, which documents the format): `set`, `site` (replacement words behind a run-time
switch), `span` (Orbitals: words skipped whole behind a switch), `guard` (DKB: a run-time pointer check that branches
away), `spin` (spin-wait back-edges through `rt_spin_gate`), `match` (an engine rule's sites, found by function
fingerprint when the module is lifted: below). Code mods (Orbitals' `mods/*/mod.json` and `--image`)
need `code_mods = true`.

### Engine rules (`match` rows)

A fix of middleware code (CradleKit `hos/engines/README.md`) is written once, as a rule in `engines/<engine>.toml`
(`cradlelift/engines.py` documents the format): the engine version strings it applies to, its functions by size and
fingerprint (SHA-256 of the instruction words with what moves between builds masked: out-of-function branch targets,
ADRP pages and their low parts, ADR and literal targets outside the function), and per function the cuts (offset,
original word, replacement words, why). A game's table says `match <set> <module> <engine>:<rule> [require]`; `gen`
and `check --exefs` locate the rule among the discovered function starts and add its cuts as `site` rows of the set:
every function found exactly once with every original word in place, or the rule does not apply (a line in the log;
`require` makes it an error), and found in part stops the lift. `patches.h` and the module's manifest list where each
rule's sites landed. `python3 -m cradlelift fingerprint --exefs <x> --module main <offset> ...` prints the function
blocks (size, fingerprint, the cut words) for the functions holding the given offsets, the start of a new rule or a
new build's fingerprint.

| Rule | Functions | Checked on |
|---|---|---|
| `unity2018:threaded_stream_buffer` | ThreadedStreamBuffer's four handshake functions: eight `ldr` after a store-release become `ldar` (nxnative's rule) | Raging Loop 1.0.0 (Unity 2018.3.10f1): the same eight sites as its former offset rows |

### Engine facts

Some engine-wide fixes are not code rewrites but places the runtime writes or reads (CradleKit `hos/engines/README.md`,
"Engine facts"). `gen` looks for them in every lifted module by the engine's own code and names, never by a build's
addresses, logs each (`main: unreal: console variable t.MaxFPS at main+0x9cd50d0`), lists them in the module's
manifest (`engine_facts`) and writes `<mod>/<mod>_engine.c`, a table of `RtEngineFact` (`rt/engine_facts.h`: a name and
a guest address) that registers itself with the runtime's `rt_engine_facts_add` before `main`. The file is listed
among the module's chunks, so a game's build compiles it with the rest; a module with no facts gets none, and a
runtime that links a module with facts must define `rt_engine_facts_add` (CradleKit `hos/core/engine_ue.c`).

| Facts | Found by | Checked on |
|---|---|---|
| `unreal.cvar:t.MaxFPS`, `rhi.SyncInterval`, `nvn.SyncInterval`, `r.Streaming.PoolSize` (`cradlelift/unreal.py`) | Each TAutoConsoleVariable by its registered name (UTF-16 or UTF-32) and its static constructor's registration: the variable's own constructor (UE 4.18), the console manager's call with the value pointer stored at +0x10 (UE 4.2x, 5), or the inlined form from one page base (UE 4.18); a name registered at two objects gives none (nxnative's `dm/tools/ue_cvar.py`) | Orbitals 0.2.0 (UE 5.6.1): the three, at nxnative's offsets |

## Layout parameters

`[layout]`: `base` (the guest window), `module_offset` (first module from the window base), `align`, `limit` (the
address the modules must end below), `packing` (`aligned`, or `eden`: rtld first and every module right after the
previous one's page-aligned image, as Eden's loader places them; `rtld_args`, 0x9000 when the emulator passes program
arguments, follows rtld; rtld is placed, not lifted, unless `modules` names it). Defaults are DKB's and Orbitals'
current layout: base 0, modules from 0x70_0000_0000 (448 GiB), 2 MiB aligned, below 2^39. `layout.SHARED` is the
shared memory model's window [512 GiB, 1008 GiB) (CradleKit's default span 512 GiB, limit 0xFC_0000_0000) with the
modules at 0x800_0000 inside it; no game uses it yet. Grapnel's Eden-hosted build is `module_offset = 0x8000_0000`
plus the emulator's ASLR offset (`rng_seed << 12`) with `packing = "eden"` (`layout.EDEN`) and `options.mem_base` the
emulator's fast-memory base. The runtimes' host-function window (`RT_HOSTFN_BASE`, 0x70_2000_0000 in both) must stay
outside the modules when the layout moves.

## Options

What the generator emits differently per game is an option (`cradlelift/options.py`, each with its reasons). Defaults
are the fixes; a game's real choices are set in its profile.

| Option | Default | DKB now | Orbitals now | What it is |
|---|---|---|---|---|
| `restrict_simd_leaf` | false | | | In the C backend, qualify the CPU pointer with `__restrict` for SIMD leaves accessing guest memory. Guest memory and profiler callbacks must not alias the active CPU state. Disable for runtimes that expose that state. Calls, runtime transitions and the pinned ABI keep their ordinary signatures. |
| `reg_locals` | 10 | 10 | Game profile | Register budget for C locals, optionally restricted by a played-function list |
| `callee_saved_trust` | true | true | true | Trust AAPCS64 across calls (false: debugging) |
| `stlr` | `seq_cst` | `release` | `seq_cst` | STLR as a seq_cst store (XCHG on x86) so STLR;LDAR stays ordered as on ARM. A fix DKB lacks |
| `cntfrq` | `rt_tick_hz()` | `19200000ull` | `RT_TICK_HZ` | CNTFRQ_EL0. DKB's constant is Switch 1's rate, wrong for Bananza (31.25 MHz); Bananza 458752 never reads it |
| `setjmp` | `owner` | `callsite` | `owner` | How a guest longjmp comes back: per owning function (Orbitals' `sjlj.c`) or a host jmp_buf per call (DKB's `rt_setjmp_arm`); tied to each runtime |
| `lazy_fcmp` | true | true | false | FCMP operands kept in F and compared at the reader (DKB's optimisation; needs this `rt/`) |
| `loop_barrier` | true | false | true | Compiler barrier on call-free loop back-edges, so clang cannot hoist a load another thread changes. A fix DKB lacks |
| `loop_barrier_scope` | `wait` | — | `all` | Which call-free loops get the barrier. `all`: every loop with no call between its head and back-edge in address order (Orbitals' rule, kept as it was). `exit_load` and `wait` judge a loop by its call-free cycles instead (`gen.py` `call_free_loop`: the instructions on a path from the back-edge's target to the back-edge that passes no call), wherever the loop is entered: a call on a path out of the loop does not make it call-free, a loop entered in its middle (Orbitals main+0x377aa0: `yield; ldrb; tbnz -> yield`, entered at the `ldrb`) is judged by its own cycle, and a backward branch on no cycle is no loop. `exit_load`: only loops whose way out depends on a load at an address the loop does not move (`gen.py` `loop_reads_exit`). `wait`: of those, the waits: the exit depends on nothing else that changes from pass to pass, or the loop stores nothing (a spin with a pass limit). General, vector and jump-table registers are followed; a helper that writes vector registers by number, a runtime call, inline asm or a patched word keep the barrier. Reasons are counted in each module's manifest. Bananza 458752 main (its profile): `all` 72,824 (every call-free linear range), `exit_load` 25,675 and `wait` 11,964 of 60,597 loops with a call-free cycle (before the call-free cycles, by the natural loop: `wait` 8,175, which missed Orbitals' spin waits entered in their middle). Built without barriers, clang hoisted the load out of 30 spin loops (`tools/self_loops.py`); every scope kept all 30 (measured before the call-free cycles), and the scopes ran at the same frame rate
| `adrp_clobber_check` | true | false | true | ADRP+ADD pairing stops at a write to the register. A fix DKB lacks |
| `padded_starts` | true | false | true | Any instruction after padding is a function start (Orbitals main: 454 functions, a leaf thunk reached through a member-function pointer among them, beyond the PAC and BTI prologues). Coverage DKB lacks |
| `pac_branches` | `all` | `all` | `ret` | BRA*/BLRA*/RETA* lifted (DKB) or RETAA/RETAB only (Orbitals) |
| `pacga` | true | false | true | PACGA as `rt_pacga` (Orbitals) instead of a trap |
| `fp16_sign` | true | false | true | FP16 vector FABS/FNEG (Orbitals) instead of a trap |
| `marker`, `tool_name`, `env_prefix`, `code_mods` | | DKB's | Orbitals' | Naming in generated files; Orbitals' code mods |
| `loop_poll` | false | | | Grapnel's poll at loop back-edges (nx2/poll.py): one relaxed load of `c->poll` (rt/cpu.h `RT_POLL_PENDING`) and a predicted branch per pass; when set, the registers kept in locals are stored into the Cpu, `rt_poll(c)` runs, and they are reloaded: a safepoint with exact guest registers for a GC's stop (Raging Loop's Boehm), preemption without asynchronous interrupts, and the Eden-hosted build. Counted as `loop_polls` in the manifest |
| `loop_poll_scope` | `all` | | | `all`: every branch back to the function (and a jump table with such a case), as Grapnel; `call_free`: loops with a call-free cycle (as `loop_barrier_scope`'s); `barrier`: only the loops `loop_barrier` marks (its scope). Static cost on Bananza below ("Measurements") |
| `loop_poll_sync` | true | | | The poll's slow path stores and reloads the registers kept in locals (a safepoint); false: the call alone, Grapnel's form for preemption |
| `mem_base` | 0 | | | Host address = guest address + `mem_base` on every data access (rt/cpu.h `RT_HOST`; Grapnel's `A64_PTR` with `A64_HOST_BASE`): the Eden-hosted DLL's fast-memory arena, with `[layout] packing = "eden"`. A constant written into `layout.h` and each chunk (`RT_MEM_BASE`; a runtime built with another value stops at compile time); code addresses stay guest addresses. 0 is the originals' text |
| `dirty_marks` | false | | | Software dirty marks (the PS5's write-tracking source, `PLAT_WIN_SRC_MARKS`; Grapnel's `A64_MARK`): each guest store also marks its first and last byte's page in CradleKit's `plat_win_dirty_table` (rt/cpu.h `RT_MARK` = platform.h `plat_win_mark`), after the data: plain, pair, FP/SIMD and structure stores, STLR, store exclusives that succeed, CAS/CASP and LSE atomics, DC ZVA, guard stores. Needs CradleKit's `include/` |
| `dirty_marks_skip` | `frame` | | | Stores left unmarked: `none`; `frame` (constant-offset stores through SP, and through X29 when proven to be a frame pointer, counted as `dirty_marks_frame`). `frame` assumes the GPU never accesses the guest stack |
| `dirty_marks_group` | true | | | Grapnel's `mark_groups`: in a straight run, two or more stores through one base register plus constants within 4 KiB share one mark after the last; synchronization and helpers outside the non-synchronizing allow-list end the run (`dirty_mark_groups`, `dirty_marks_grouped`); false: a mark per store |
| `outline_unplayed_stores` | true | | | Outline MIRROR checks outside the inline set in profiled modules and regular chunks. Applies with full per-store dirty marking on Clang x86-64 Windows and Darwin |
| `outline_min_calls` | 1 | | | Minimum calls in `outline_coverage` required to add a function to the inline set |
| `fpsr` | false | | | FPSR's cumulative bits (IOC, DZC, OFC, UFC, IXC, IDC) and QC accumulated in `c->fpsr` as the ARM pseudocode raises them, as Grapnel's lifter keeps them: `MRS FPSR` reads what the guest's FP code raised. rt/simd.h under `RT_FPSR` (the chunks define it): each helper checks from its result that nothing but IXC, already set, can have been raised; otherwise a cold function decides (operands for IOC/DZC/IDC, the host's flags around the operation without flushing for OFC/IXC, tininess before rounding for UFC, FZ's flush raising UFC alone). Text changes: FCMPE/FCCMPE (`cmpe_*`, packed flags), vector FRECPE/FRSQRTE and SCVTF/UCVTF (the Q lanes), vector SQADD/UQADD/SQSUB/UQSUB (lane by lane for QC) |
| `fast_fp` | false | | | Grapnel's fast float regions (nx2/fastfp.py): a straight run of at least `fast_fp_min` (8) single-precision FADD/FSUB/FMUL/FDIV/FSQRT/FMADD family and vector FADD/FSUB/FMUL, with no store, call, branch, flag or other FP helper, is lifted twice: a fast copy of single host instructions (inline asm) whose exception flags are read once, and the exact copy. x86-64: the exact copy runs on an invalid, denormal or underflow flag (NaN results and ARM-only tininess cases raise invalid on purpose), with FPCR.RMode nearest; AArch64 hosts run the guest's FPCR and harvest its FPSR, so the fast copy is always exact. Needs `fpsr`. Counted as `fast_fp_regions`, `fast_fp_ops` |
| `barriers` | `seq_cst` | | | `typed`: DMB/DSB LD an acquire fence, DMB/DSB ST a release fence (compiler barriers only on x86-64), ISB a compiler barrier; full barriers stay seq_cst. `seq_cst` keeps every barrier an MFENCE / DMB ISH (the originals) |
| `abi` | `c` | | | The lifted functions' calling convention (below, "Calling convention"): `c`, `void f(Cpu *c)`; `pinned`, the first `abi_regs` registers of `regs.PIN_ORDER` also arguments and X0 the return value |
| `abi_regs` | 3 | | | Pinned registers under `abi = "pinned"`, a prefix of X0, X30, SP, X29, X19, X1, X20, X21, X2, X22, ... (`regs.PIN_ORDER`); with `abi_cc = "c"` 3 is what Win64 passes in registers (7 on AArch64, 5 System V), with `preserve_none` at most 10 on x86-64 |
| `abi_cc` | `c` | | | The host convention under `abi = "pinned"`: the platform's `c`, or clang's `preserve_none` (more argument registers, no callee-saved ones) |

## Calling convention (`abi`)

Stage 1 of the move to LLVM (shared-platform-plan.md 3.10): what an IR backend's own calling convention would give,
in the C. Under `abi = "pinned"` a lifted function is `uint64_t f(Cpu *c, px0, px30, psp, ...)` (`rt_abi.h`, which
`gen` writes beside `layout.h` and `rt/cpu.h` includes), returning X0; the pinned registers are its locals from the
start, pass to direct calls, tail calls (`musttail`) and `rt_dispatch_p` (the indirect branches) in host registers, and
reach the Cpu only where the runtime reads it: SVCs, traps, polls, setjmp arming, and a dispatch that leaves lifted code
(a host function, the preemption checkpoint, a setjmp resume, the fatal report: `rt/dispatch.c`). A return stores the
pinned caller-saved registers but X0 (the caller reloads them); pinned X19-X29 and SP are not stored (AAPCS64, as
`callee_saved_trust`), nor X30, which after a call is its return address. The runtime enters lifted code through
`rt_dispatch` as before (a GuestFn), which passes the pinned registers from the Cpu and puts X0 and the callee-saved
ones back. Host functions stay GuestFn; the module tables keep their type (the pinned functions cast). A runtime built
for the other convention does not link (`rt_dispatch_p` and `RT_ABI_TAG` are named after the configuration).
`cradlelift/regs.py` ("Pinned ABI") has the rules, `tests/unit/test_abi.py` and `tests/diff/func.py` check them.

Measured on DKB (Bananza 458752, its profile, main and sdk) on 2026-12-01. Static: 16 evenly spaced chunks of main
compiled -O1 for arm64 (macOS) and x86-64-v3 (MinGW), instructions and memory instructions by llvm-objdump; the first
pinned order was by Cpu stores (X0, X30, SP, X29, X19, X1, X20, X8, X21, X9, ...), the second (`regs.PIN_ORDER`) by
registers read before written, with X30 set after a call instead of reloaded:

| Configuration | arm64 instructions | arm64 memory | x86-64 instructions | x86-64 memory |
|---|---|---|---|---|
| `c` (the default) | 1,719,742 | 722,026 | 1,605,292 | 877,435 |
| pinned, `preserve_none`, 10, first order | +11.7% | +4.2% | +10.3% | +7.0% |
| pinned, `preserve_none`, 10 | +11.3% | +4.3% | +12.0% | +9.4% |
| pinned, `c`, 7 | +10.7% | -12.5% | +11.5% | -0.5% (4 on the stack) |
| pinned, `c`, 3 (X0, X30, SP) | +1.9% | -10.4% | +2.5% | -12.1% |

`preserve_none` leaves no callee-saved host register, so every value a caller needs after a call (the Cpu pointer, the
guest's X19-X29 and SP in locals) goes to the host stack around it: more memory operations than the C convention
without pinning. The C convention with X0, X30 and SP (in argument registers on every host, Win64's four included) is
the default under `abi = "pinned"`. Builds (whole game, `--jobs 3` lift; M4 Mac and rea-msi's i9-13900H):

| | `c` | `pinned` (c, 3) |
|---|---|---|
| Lift, Mac | 72.5 s, 645 MB of C | 73.0 s, 637 MB |
| Compile, Mac (Homebrew clang 23) | 128 s, `__text` 120.3 MiB | 130 s, 123.1 MiB |
| Compile, Windows (llvm-mingw 20261020) | 938.7 s, `.text` 158.2 MiB | 939.7 s, 156.3 MiB |

Frame time on Windows (rea-msi, i9-13900H, RTX 4060; DKB built with its own CradleKit 6b1682b and llvm-mingw 20261020;
headless, the new-game opening script, 180 game seconds a run, modes alternating; "fps" is the mean of the game's fps
lines). With the default 60 fps limit the scene sits under it with the render thread waiting for pacing half the time
(c 51.4, 53.4, 52.9 against pinned 54.0, 52.9, 53.2), so the runs that decide are without the limit
(`DKB_REALTIME=1 DKB_FPS_LIMIT=unlimited`, below its 120 fps hold): `c` 88.2, 87.0, 86.1 (mean 87.1) against pinned
(c, 3) 87.9, 87.7, 86.4 (87.3); frame interval after warm-up 15.8, 16.2, 17.8 ms against 15.8, 16.1, 16.8 ms. Then
`barriers`: `seq_cst` 86.2, 87.5, 87.8 (87.2) against `typed` 87.1, 87.2, 86.4 (86.9). Both differences are within
the run-to-run spread (about 1 fps). Startup through the scheduled-task desktop session stalled in the shader prewarm
on this machine (0 of 33,904 shaders in minutes, no translator started), while the same build from SSH, headless,
prewarmed in 2 s, hence headless runs.

On the Mac the game runs at its 30 fps whatever the build (three 120 s runs of the new-game opening each: frame interval
after warm-up 26.8/27.5/27.1 ms against 26.9/27.6/26.7 ms pinned, the render thread waiting for pacing 77-79% in both). Raging Loop (Mac, its 17-shot route): both modes match the
reference within 0.01-4.75/255 (one pinned run of five reached 5.66 at shot 3700, a timing variation that its other four
and the C runs did not show).

## Measurements

Static cost of the Grapnel options on Bananza 458752's lifted main (its profile; 16 of its chunks evenly spaced,
12,072 functions, 511,073 guest instructions), compiled with clang -O1 for x86-64 (-march=x86-64-v3) and arm64,
instructions counted with llvm-objdump (shared-platform-plan.md 4.4 measured Grapnel's forms the same way: polls
+8.4% / +5.5%, marks +34% / +46%, memory base +3.1% / +15.6%). Instruction counts, not run time:

| Option | Sites | x86-64 | arm64 |
|---|---|---|---|
| none (the profile's) | | 1,827,023 | 1,691,764 |
| `loop_poll`, scope `all` | 20,272 polls | +16.3% | +11.1% |
| `loop_poll`, scope `all`, `loop_poll_sync = false` | 20,272 | +9.5% | +7.2% |
| `loop_poll`, scope `call_free` | 3,532 | +4.6% | +3.0% |
| `loop_poll`, scope `call_free`, `loop_poll_sync = false` | 3,532 | +2.9% | +2.4% |
| `loop_poll`, scope `barrier` (`wait`) | 547 | +0.7% | +0.4% |
| `dirty_marks`, skip `none`, a mark per store | | +32.3% | +37.8% |
| `dirty_marks`, skip `sp`, a mark per store | | +17.0% | +20.4% |
| `dirty_marks`, skip `frame`, a mark per store | 3,628 frame stores unmarked | +15.0% | +17.9% |
| `dirty_marks` (defaults: skip `frame`, grouped) | 13,608 stores in 3,739 groups | +10.3% | +12.4% |
| `mem_base = 0x1000_0000_0000` | | +3.4% | +14.5% |
| `fpsr` | | +40.0% | +44.7% |
| `fpsr`, `fast_fp` | 9,937 operations in 502 regions | +57.6% | +18.7% |

The poll's own cost is the load and branch; the rest of `loop_poll_sync`'s difference is the cold path's stores and
reloads of the registers kept in locals. `fpsr` adds an inline check per FP operation (IXC set, nearest rounding
without FZ, a finite result above the smallest normal) and a cold call otherwise. With `fast_fp` an x86-64 region
keeps both copies; on arm64 the fast copy never falls back, so the compiler drops the exact one and its checks.

## Guest model

`rt/` is compiled into the game with the runtime's choices as macros:

| Macro | Default | Who | Meaning |
|---|---|---|---|
| `RT_EXCL_CAS` | off (versioned granules) | Orbitals sets it today | Exclusive monitor by value compare only; ABA goes unseen (`tests/excl_mt.py` shows it). The versioned monitor (DKB) is the fix |
| `RT_ARM_FPCR_GUEST` | off (FZ-only host FPCR) | DKB on arm64 hosts | The host FPCR is the guest's. It skips the directed-rounding slow paths and gets FRSQRTS wrong under RZ/RP/RM (`tests/diff/simd.py`), so the default is Orbitals' way |
| `RT_GLOBALS_HIDDEN` | off | Orbitals | `g_fnprof`, `rt_patch_on` hidden (game code in a library of its own) |
| `RT_DISPATCH_SJLJ` | off | Orbitals | `rt_dispatch` resumes a setjmp owner (`setjmp = "owner"`) |
| `RT_DISPATCH_HOOK(c)` | nothing | Orbitals | A runtime hook on every dispatch (its TLS trace) |
| `RT_MEM_BASE` | 0 | generated (`options.mem_base`) | Added to every guest data address (`RT_HOST`) |
| `RT_DIRTY_MARKS` | off | generated (`options.dirty_marks`) | `RT_MARK` is `plat_win_mark` (platform.h); a runtime may define `RT_MARK` itself |
| `RT_POLL_PENDING(c)` | `c->poll` | `options.loop_poll` | The poll flag a back-edge reads; `rt_poll(c)`, the runtime's, clears it |
| `RT_FPSR` | off | generated (`options.fpsr`) | The FP helpers accumulate FPSR's cumulative bits and QC in `c->fpsr` |
| `RT_FF_ON(c)` | RMode nearest (x86-64), always (AArch64) | `options.fast_fp` | When a fast float region may run its fast copy (a runtime may add its own switch) |

`rt/dispatch.c` needs from the runtime what `rt/dispatch_runtime.h` declares (fatal errors, the kernel's preemption
checkpoint, `plat_mem_alloc`/`plat_mem_protect` from CradleKit).

## Tests

All game-free; `python3 tests/run.py` runs every configuration this machine supports (about 15 minutes; `--quick`
about 2) and prints one line per run. On an Apple silicon Mac the x86-64 runs execute under Rosetta 2. Requirements:
`unicorn` 2.1.4, `capstone` 5.0.7, clang; the sample builds also need `ld.lld` and `llvm-objcopy` (PATH or Homebrew's
`lld@21`/`llvm@21`), the dispatch test CradleKit's `include/` (`../include`; `CRADLEKIT` names another checkout).

| Test | What it checks |
|---|---|
| `tests/diff/simd.py` | Every FP/SIMD and FP/SIMD load/store encoding pattern: which the lifter and Unicorn (Cortex-A57) accept, then 20 000 encodings x 8 random states (NaNs, denormals, FPCR DN/FZ/RMode/AHP): X, SP, NZCV, V0-V31, memory. `--model max` for the FP16 forms and UDOT/SDOT (ARMv8.2 DotProd, vector and by element: Orbitals' and OoT's main, the one instruction class Grapnel lifted and this lifter did not, `tools/lift_coverage.py` over the four games) |
| `tests/diff/intops.py` | The same for everything else: data processing (immediate, register: shifts, extends, carry, logic, bitfields, multiply, divide, conditional select/compare, CRC32), loads/stores of every size and mode (pairs, pre/post-index, literal, unscaled, register offset), LSE atomics, CAS/CASP, LDAR/STLR/LDAPR under both `stlr` values, branches with flags, the supported MRS/MSR, PAC; Unicorn "max" |
| `tests/diff/atomic.py` | Exclusive pairs and sequences, LSE atomics and CAS/CASP with matching compare values |
| `tests/diff/fastfp.py` | `options.fast_fp`'s regions: random runs of single-precision arithmetic lifted as regions (fast copy, exact copy), V0-V31 and FPSR against Unicorn |
| `tests/diff/func.py` | Whole functions of a game's ExeFS (`--exefs` or `CRADLELIFT_TEST_EXEFS`; the one test that needs a game, run by `tests/run.py` only when that variable is set) emitted by the generator against Unicorn from entry to return: loops, jump tables, SIMD, calls and tail calls to a stub that checks the registers at the call, under both `abi` values. From DKB's `tests/diff/func.py` |
| `tests/diff/lift_new.py` | Orbitals' check of the ARMv8.1+ classes (LSE, CAS/CASP, LDAPR, XPAC, RETAA/RETAB) |
| `tests/diff/native.c`, `native.py` | The second reference: the differential tests' cases on the host's own AArch64 CPU (`--native`, below) |
| `tests/flags_check.py` | The local-flag helpers against the packed ones, FCMP against ARM's rules with FZ |
| `tests/excl_mt.py` | The exclusive monitor under threads: ABA, contention |
| `tests/c/dispatch_check.py` | `rt/dispatch.c`: lookups, host functions, the hostfn window, setjmp resume, fatal paths, preemption |
| `tests/unit/` | Discovery and jump tables on hand-assembled samples, the generator end to end (every table row kind, both option sets, the C compiled for arm64 and x86-64), options, profiles, layouts, LZ4; `test_match.py`: engine rules; `test_unreal.py`: Unreal facts and `<mod>_engine.c`; `runner.py` runs lifted samples natively (`test_loop_poll.py`: the registers at a poll are exact; `test_dirty_marks.py`: the pages marked per variant; `test_abi.py`: calls, an indirect call, a tail call, an SVC and polls end in the same state under every `abi` configuration, with the Cpu exact at the SVC and the polls) |

Every test takes `--host x86_64` (cross-compiled; Rosetta on a Mac) and `--define` for the guest-model macros; the
differential tests take `--option NAME=VALUE` for lifter options (`mem_base`: the harness maps guest memory at the
base; `dirty_marks`: it checks every page a case changed is marked; `fpsr`: FPSR's cumulative bits and QC are compared
too, from random starting values).

### Accuracy of the backends

`python3 tests/run.py --accuracy [--quick]` decides between the C and the IR backend by accuracy: every differential
test with each backend side by side, the native cross-check of the reference and UBSan, one table each. The parts:

- `--backend` (all differential tests, `tests/diff/backend.py`): `c` (default, unchanged) pastes each instruction's C
  into a function body; `c-fn` lifts each test as a guest function of its own with the generator's Emitter (registers
  in locals, the flag plan, the sync at the exits: the C a game compiles); `ir` lifts the same functions through the IR
  backend, compiled by LLVM 21 (`LLVM_BIN`, else Homebrew's `llvm@21`) with the IR shims linked in. A function the IR
  backend leaves to C counts under "IR coverage", never as IR. A function leaves through `rt_dispatch`, whose first
  pc harness.c records (`In.pcmode`). Each test prints an `ACCURACY` line: cases and mismatches per class.
- `--native` (intops, simd, atomic; Apple silicon Mac, `tests/diff/native.c`): the same cases run on the host CPU
  (guest ISA = host ISA) from the same states, FPCR included: a signal handler swaps the case's registers in and out
  around the instruction, the code region is BRK except the running test. Where Unicorn and the CPU disagree it is a
  reference question (a Unicorn bug, an IMPLEMENTATION DEFINED choice, or an Apple core's own behaviour), so it is
  listed apart with which of the two the lifted code matched, never counted as a lifter failure. Not run natively:
  system registers, PAC, timers, exceptions. macOS zeroes X18 on every return to user mode: a trampoline loads it,
  and a case runs until two runs agree.
- `--ubsan` (C backends): the lifted C and the harness built with `-fsanitize=undefined`, every report listed with the
  instructions that reached its site (the harness runs again without them, as UBSan reports a site once).

Differences from Unicorn that are intended are reported apart: PAC as identity, the console's CNTFRQ/CNTPCT/DCZID/CTR
values, FPCR bits not modelled, CONSTRAINED UNPREDICTABLE writebacks, and Unicorn 2.1's unsigned LDSMIN/LDSMAX (the
ARM pseudocode is the reference there). `intops.py` found two lifter bugs both originals share, fixed here: `ret xN`
with N != 30 returned to X30 (now a jump to Xn), and RMIF/SETF8/SETF16 decoded as ADC (now unsupported); neither form
occurs in the two games' code, so their output is unchanged. With `RT_ARM_FPCR_GUEST`, `simd.py` finds FRSQRTS wrong
under directed rounding (an "info" run of `tests/run.py`). `flags_check.py` on x86-64 found Apple clang 21 folding
`FCMP Dn, #0.0` into a bit test that ignores MXCSR.DAZ; `rt/simd_fp.h` hides the operands from the folding.

## Equivalence check

`tools/equiv.py A B` compares two `gen` outputs file by file (manifests without timings), then function by function,
and sorts each differing function into the option or fix that explains it. Lift a game with its original lifter and
with this one and its legacy profile: the outputs must be identical. Game outputs never leave the machine they were
made on.

## Licence

GPL-3.0-or-later (CradleKit's `LICENSE`); CradleKit's `NOTICE.md`, section "The lifter", says what came from where,
with the MIT notices of LAS Recomp and TotK Recomp.

### Replacing a guest function at entry

A patch table can attach host code to selected function entries. For example, to instrument or replace the caller's
PLT stub for an imported function, add these rows to the game's patch table and regenerate its lifted C.

```text
set  scan SCAN_HOOK 0
hook scan main import:strlen empty_scan
```

Link a C or C++ definition in the game or engine. The header supplies the same C linkage and signature as the
generated declaration. For example, this hook returns the length of the empty string itself and delegates all
other strings to the original function.

```c
#include "entry_hook.h"

RT_ENTRY_HOOK(empty_scan) {
    if (LD8(c->x[0])) return 0;
    c->x[0] = 0;
    return 1;
}
```

The selector may also be a hexadecimal module offset or an engine rule such as `myengine:scan` from
`lift/engines/myengine.toml`. A hook rule describes one function. Give its discovered size and masked fingerprints
as produced by `cradlelift fingerprint`. A hook-only rule can omit `cuts`. Both generation and `check --exefs`
reject missing, ambiguous, interior or duplicate entries. An import selector hooks all discovered PLT stubs for
that undefined symbol in the specified module. A call through a function pointer that bypasses the stub also
bypasses its hook.

The enabled hook receives the Cpu before the guest prologue, with the entry in PC and the caller's return address
in X30. Return zero to execute the original with the updated registers and flags. Return nonzero after writing the
guest result to return directly to the caller. Observe the original function's calling convention, including its
callee-saved registers. Use the same address mapping and write tracking as other runtime writes. With the pinned
ABI, generated code publishes pinned arguments before calling the hook and reloads them on fallthrough. Each
selected entry tests its existing patch-set byte. Other functions emit their usual code.
