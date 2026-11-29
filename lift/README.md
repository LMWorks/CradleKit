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
| `cradlelift/` | The lifter: `gen.py` (discovery, chunking, emission), `lifter.py` and `simd_c.py` (instructions to C), `flags.py` and `regs.py` (local NZCV and registers), `jumptables.py`, `patches.py` (patch tables), `layout.py` (module bases), `module.py`, `nso.py`, `exefs.py` and `nup.py` (input), `options.py` (emit options), `profile.py` (a game's profile), `lz4block.py`, `hostmem.py`, `__main__.py` (command line) |
| `rt/` | The guest model: `cpu.h` (Cpu, flags, memory, exclusives, atomics), `simd.h` and `simd_fp.h` (the FP/SIMD lowering's helpers), `fp_x86.h`, `fp_arm.h`, `excl.c` (the exclusive monitor's shared state), `dispatch.c`, `dispatch.h` (the indirect-branch table) and `dispatch_runtime.h` (what dispatch needs from a runtime) |
| `tests/` | Game-free tests (below); `tests/run.py` runs them all |
| `tools/` | `equiv.py` (compares two outputs), `spin_waits.py` (spin-loop rows for a table), `lift_coverage.py` (what a game has that the lifter cannot lift), `peek_words.py`, `self_loops.py` (host branches to themselves beyond the guest's own: loads clang hoisted out of a wait; `--baseline` makes it a check) |
| `profiles/` | Game profiles and their patch tables: local only, ignored by git (`*.example.toml` are tracked templates) |

## Usage

Python 3.12 or later with NumPy; `lz4` is used when installed (otherwise a built-in decoder), and a `.nup` whose ExeFS
is zstd-compressed (DKB's) needs Python 3.14's `compression.zstd` (or extract it to a folder).

```sh
python3 -m cradlelift gen --exefs <dir|game.nup> --out <dir> --profile profiles/<game>.toml [--jobs N]
python3 -m cradlelift layout --exefs <dir|game.nup> [--profile ...]     # the module bases
python3 -m cradlelift options                                          # every option and its default
```

`gen` writes `layout.h`, `layout.json`, `patches.h` and per module `<mod>_NNNN.c`, `<mod>_table.c` and `manifest.json`
(see `cradlelift/gen.py`). `--modules`, `--limit`, `--chunk-fns`, `--chunk-bytes`, `--big-fn` are the originals'
switches; `--jobs` defaults to the CPU count capped by free memory (1.5 GiB a worker). Every generated file carries
the profile's marker so a commit check can refuse it.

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

Table rows (`cradlelift/patches.py`, which documents the format): `set`, `site` (replacement words behind a run-time
switch), `span` (Orbitals: words skipped whole behind a switch), `guard` (DKB: a run-time pointer check that branches
away), `spin` (spin-wait back-edges through `rt_spin_gate`). Code mods (Orbitals' `mods/*/mod.json` and `--image`)
need `code_mods = true`.

## Layout parameters

`[layout]`: `base` (the guest window), `module_offset` (first module from the window base), `align`, `limit`
(the address the modules must end below). Defaults are DKB's and Orbitals' current layout: base 0, modules from
0x70_0000_0000 (448 GiB), 2 MiB aligned, below 2^39. `layout.SHARED` is the shared memory model's window
[512 GiB, 1008 GiB) (CradleKit's default span 512 GiB, limit 0xFC_0000_0000) with the modules at 0x800_0000 inside
it; no game uses it yet. Grapnel's Eden-hosted build is `module_offset = 0x8000_0000`. The runtimes' host-function window (`RT_HOSTFN_BASE`, 0x70_2000_0000 in both) must stay
outside the modules when the layout moves.

## Options

What the generator emits differently per game is an option (`cradlelift/options.py`, each with its reasons). Defaults
are the fixes; a game's real choices are set in its profile.

| Option | Default | DKB now | Orbitals now | What it is |
|---|---|---|---|---|
| `reg_locals` | 10 | 10 | 6 | Registers in C locals; 10 measured faster on Bananza, Orbitals unmeasured at 10 |
| `callee_saved_trust` | true | true | true | Trust AAPCS64 across calls (false: debugging) |
| `stlr` | `seq_cst` | `release` | `seq_cst` | STLR as a seq_cst store (XCHG on x86) so STLR;LDAR stays ordered as on ARM. A fix DKB lacks |
| `cntfrq` | `rt_tick_hz()` | `19200000ull` | `RT_TICK_HZ` | CNTFRQ_EL0. DKB's constant is Switch 1's rate, wrong for Bananza (31.25 MHz); Bananza 458752 never reads it |
| `setjmp` | `owner` | `callsite` | `owner` | How a guest longjmp comes back: per owning function (Orbitals' `sjlj.c`) or a host jmp_buf per call (DKB's `rt_setjmp_arm`); tied to each runtime |
| `lazy_fcmp` | true | true | false | FCMP operands kept in F and compared at the reader (DKB's optimisation; needs this `rt/`) |
| `loop_barrier` | true | false | true | Compiler barrier on call-free loop back-edges, so clang cannot hoist a load another thread changes. A fix DKB lacks |
| `loop_barrier_scope` | `wait` | — | `all` | Which call-free loops get the barrier. `all`: every loop with no call between its head and back-edge in address order (Orbitals' rule, kept as it was). `exit_load` and `wait` judge a loop by its natural loop (the blocks that reach the back-edge without passing the head) instead: a call on a path out of the loop does not make it call-free. `exit_load`: only loops whose way out depends on a load at an address the loop does not move (`gen.py` `loop_reads_exit`). `wait`: of those, the waits: the exit depends on nothing else that changes from pass to pass, or the loop stores nothing (a spin with a pass limit). General, vector and jump-table registers are followed; a helper that writes vector registers by number, a runtime call, inline asm or a patched word keep the barrier. Reasons are counted in each module's manifest. Bananza 458752 main, of 72,824 call-free loops: `all` 72,824, `exit_load` 24,813, `wait` 13,278. Built without barriers, clang hoisted the load out of 30 spin loops (`tools/self_loops.py`); every scope keeps all 30, and the scopes ran at the same frame rate
| `adrp_clobber_check` | true | false | true | ADRP+ADD pairing stops at a write to the register. A fix DKB lacks |
| `padded_prologues` | true | false | true | PACIBSP/PACIASP/BTI c after padding is a function start. Coverage DKB lacks |
| `pac_branches` | `all` | `all` | `ret` | BRA*/BLRA*/RETA* lifted (DKB) or RETAA/RETAB only (Orbitals) |
| `pacga` | true | false | true | PACGA as `rt_pacga` (Orbitals) instead of a trap |
| `fp16_sign` | true | false | true | FP16 vector FABS/FNEG (Orbitals) instead of a trap |
| `marker`, `tool_name`, `env_prefix`, `code_mods` | | DKB's | Orbitals' | Naming in generated files; Orbitals' code mods |
| `loop_poll`, `mem_base`, `dirty_marks`, `fpsr`, `fast_fp` | off | | | Grapnel's, refused as "not implemented yet": loop-back-edge polls, a constant memory base (Eden-hosted), software dirty marks, FPSR accumulation, the fast FP path |

## Guest model

`rt/` is compiled into the game with the runtime's choices as macros:

| Macro | Default | Who | Meaning |
|---|---|---|---|
| `RT_EXCL_CAS` | off (versioned granules) | Orbitals sets it today | Exclusive monitor by value compare only; ABA goes unseen (`tests/excl_mt.py` shows it). The versioned monitor (DKB) is the fix |
| `RT_ARM_FPCR_GUEST` | off (FZ-only host FPCR) | DKB on arm64 hosts | The host FPCR is the guest's. It skips the directed-rounding slow paths and gets FRSQRTS wrong under RZ/RP/RM (`tests/diff/simd.py`), so the default is Orbitals' way |
| `RT_GLOBALS_HIDDEN` | off | Orbitals | `g_fnprof`, `rt_patch_on` hidden (game code in a library of its own) |
| `RT_DISPATCH_SJLJ` | off | Orbitals | `rt_dispatch` resumes a setjmp owner (`setjmp = "owner"`) |
| `RT_DISPATCH_HOOK(c)` | nothing | Orbitals | A runtime hook on every dispatch (its TLS trace) |

`rt/dispatch.c` needs from the runtime what `rt/dispatch_runtime.h` declares (fatal errors, the kernel's preemption
checkpoint, `plat_mem_alloc`/`plat_mem_protect` from CradleKit).

## Tests

All game-free; `python3 tests/run.py` runs every configuration this machine supports (about 15 minutes; `--quick`
about 2) and prints one line per run. On an Apple silicon Mac the x86-64 runs execute under Rosetta 2. Requirements:
`unicorn` 2.1.4, `capstone` 5.0.7, clang; the sample builds also need `ld.lld` and `llvm-objcopy` (PATH or Homebrew's
`lld@21`/`llvm@21`), the dispatch test CradleKit's `include/` (`../include`; `CRADLEKIT` names another checkout).

| Test | What it checks |
|---|---|
| `tests/diff/simd.py` | Every FP/SIMD and FP/SIMD load/store encoding pattern: which the lifter and Unicorn (Cortex-A57) accept, then 20 000 encodings x 8 random states (NaNs, denormals, FPCR DN/FZ/RMode/AHP): X, SP, NZCV, V0-V31, memory. `--model max` for the FP16 forms |
| `tests/diff/intops.py` | The same for everything else: data processing (immediate, register: shifts, extends, carry, logic, bitfields, multiply, divide, conditional select/compare, CRC32), loads/stores of every size and mode (pairs, pre/post-index, literal, unscaled, register offset), LSE atomics, CAS/CASP, LDAR/STLR/LDAPR under both `stlr` values, branches with flags, the supported MRS/MSR, PAC; Unicorn "max" |
| `tests/diff/atomic.py` | Exclusive pairs and sequences, LSE atomics and CAS/CASP with matching compare values |
| `tests/diff/lift_new.py` | Orbitals' check of the ARMv8.1+ classes (LSE, CAS/CASP, LDAPR, XPAC, RETAA/RETAB) |
| `tests/flags_check.py` | The local-flag helpers against the packed ones, FCMP against ARM's rules with FZ |
| `tests/excl_mt.py` | The exclusive monitor under threads: ABA, contention |
| `tests/c/dispatch_check.py` | `rt/dispatch.c`: lookups, host functions, the hostfn window, setjmp resume, fatal paths, preemption |
| `tests/unit/` | Discovery and jump tables on hand-assembled samples, the generator end to end (every table row kind, both option sets, the C compiled for arm64 and x86-64), options, profiles, layouts, LZ4 |

Every test takes `--host x86_64` (cross-compiled; Rosetta on a Mac) and `--define` for the guest-model macros.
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
