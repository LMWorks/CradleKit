# Notices

CradleLift is distributed under the GNU General Public License, version 3 or (at your option) any later version
(`LICENSE`). It merges two lifters that are GPL-3.0-or-later as a whole, so it can only be GPL-3.0-or-later; the code
both took from LAS Recomp and TotK Recomp keeps those projects' MIT notices, below.

## Where the code comes from

| What | Source | Licence | Here |
|---|---|---|---|
| The lifter, code generator, FP/SIMD lowering, NSO loader, module seeds, CPU headers and the differential tests' harness | LAS Recomp, https://github.com/peiikai/LASRecomp @ `da35b83a9611d046a9a681aae668d7085954d37f`, Copyright (c) 2026 Peiikai | MIT | `cradlelift/lifter.py`, `simd_c.py`, `nso.py`, `gen.py`, `module.py`; `rt/cpu.h`, `rt/simd.h`, `rt/simd_fp.h`; `tests/diff/common.py`, `harness.c`, `simd.py` |
| The base both games' lifters were forked from, with its flag and register plans, jump tables, patches, layout and dispatch | TotK Recomp, https://github.com/valentderah/totk-pc-recomp @ `f469c5a` (DKB's fork point, 0.2.8) and `c3b9a4e` (Orbitals' `recomp/`), Copyright (c) 2026 Valiantsin Dzerakh | MIT | throughout `cradlelift/` and `rt/` |
| DKB Recomp's lifter and guest model: `guard` rows, the setjmp call-site scheme, lazy FCMP flags, the versioned exclusive monitor, register locals at 10, PAC branches, the AArch64 guest-FPCR mode, the hostfn dispatch window; the differential tests (`atomic.py`, `flags_check`, `excl_mt.py`) | DKB Recomp, `recomp/`, `runtime/cpu.h`, `simd.h`, `simd_fp.h`, `fp_*.h`, `dispatch.c`, `dispatch.h`, `excl.c`, `tests/` @ `465a0f1` (with `tools/hostmem.py`) | GPL-3.0-or-later | `cradlelift/`, `rt/`, `tests/` |
| Orbitals' lifter and guest model: `.nup` input (`exefs.py`, and the reader part of `tools/prepare/nup.py`), padded prologues, the ADRP pairing fix, seq_cst STLR, PACGA, FP16 FABS/FNEG, loop back-edge barriers, the setjmp owner scheme, `span` rows and code mods, the CAS monitor, the FZ-only AArch64 FPCR mode; `lift_diff.py`, `lift_coverage.py`, `self_loops.py`, `spin_waits.py`, `peek_words.py` | Orbitals (pmocer-latibro), `recomp/`, `runtime/cpu/`, `tools/cpu/`, `tools/prepare/nup.py` @ `c7036a4` plus the uncommitted working tree of 2026-11-29 | GPL-3.0-or-later | `cradlelift/`, `rt/`, `tests/diff/lift_new.py`, `tools/` |
| The spin-wait search | nxnative, https://github.com/seedds/nxnative @ `6d349844880eb0527be77d7e0e4b8d999c0ae2f4` (`dm/tools/patch_nso.py`, "Spin waits"), Copyright (c) 2026 seedds, through TotK Recomp | MIT | `tools/spin_waits.py` |

DKB's and Orbitals' own `THIRD_PARTY_NOTICES.md` and `README.md` give the full
provenance of what TotK Recomp itself took from others; the rows above are the ones that reach the lifter.

## Test-only dependencies

| What | Licence | Use |
|---|---|---|
| Unicorn 2.1 (QEMU's AArch64) | GPL-2.0, Python bindings BSD | The reference the differential tests compare the lifted C with; never linked into anything the lifter produces |
| Capstone 5 | BSD-3-Clause | Disassembly in test reports and `tools/spin_waits.py` |
| NumPy | BSD-3-Clause | Function discovery and jump tables (a run-time dependency of the lifter) |

## MIT notice (LAS Recomp)

The source files cite "MIT, Copyright (c) 2026 Peiikai"; the permission notice is the standard MIT text below with
that copyright line.

## MIT notice (TotK Recomp)

DKB Recomp keeps it as `LICENSE-MIT`, Orbitals as `recomp/LICENSE.totk-pc-recomp`.

```
MIT License

Copyright (c) 2026 Valiantsin Dzerakh

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## MIT notice (Orbitals, code written before 17/11/2026)

Orbitals keeps this notice with the preamble "The code written before 17/11/2026 is also available under these
terms; from that date the project as a whole is distributed under the GNU GPL version 3 or later (LICENSE). This
notice is kept as the MIT license requires." The permission notice is the MIT text above with the line
"Copyright (c) 2026 Adrià".
