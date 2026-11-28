# Notices

nxplat is distributed under the GNU General Public License, version 3 or (at your option) any later version
(`LICENSE`). Its PS5 code derives from GPL-3.0 sources, so the library as a whole can only be GPL-3.0-or-later.

## Where the code comes from

| What | Source | Licence | Here |
|---|---|---|---|
| The platform interface and the OS-independent code: `platform.h`, `common.c`, `fp_x86.h`, `fp_arm.h`; the backends the per-OS folders are ported from | DKB Recomp, `runtime/platform/` @ `465a0f1` | GPL-3.0-or-later | `include/platform.h`, `include/fp_*.h`, `src/common.c`, `src/*/` |
| The same interface as Orbitals extended it, its split of each backend into `_mem`/`_sync`/`_fs`/`_sys` parts, the lock profiler, `plat_file_atomic_cleanup` | Orbitals (pmocer-latibro), `runtime/platform/` @ `c7036a4` plus the uncommitted working tree of 2026-11-29 | GPL-3.0-or-later | `include/platform.h`, `src/common.c`, the layout of `src/*/` |
| The base both descend from (fork at 0.2.8): the platform layer's design and every part of it that came from there | TotK Recomp, https://github.com/valentderah/totk-pc-recomp @ `f469c5a`, Copyright (c) 2026 Valiantsin Dzerakh | MIT (below) | throughout |
| Linux memory pressure: the `/proc/meminfo` reading, the two reserves and their defaults, the episode gate; rewritten in C by DKB Recomp | Hookshot, https://git.notrexed.dev/Hookshot/Hookshot @ `58ec158c` (`gpu/vk/linux_pressure.h`), Copyright 2026 Hookshot contributors | GPL-3.0-or-later | `include/linux_pressure.h`; `plat_mem_avail`, `plat_mem_trim` |
| Condition variables that count their waiters, so a signal with nobody waiting skips the futex call | Hookshot @ `d01e064e` (`host/posix/win32_posix.c`), Copyright 2026 Hookshot contributors | GPL-3.0-or-later | the POSIX backends' `plat_cond_*` (to be ported) |
| PS5 platform techniques: the guest window backed with direct memory in 64 KiB units and GPU pins, `SCHED_RR` threads, the 8-byte cpuset, `_umtx_op` futexes, the console language | PS5_Grapnel, https://github.com/morpheus302/PS5_Grapnel @ `1c1ef33` (0.2.6), and PS5_Longshot (`host/ps5/console_language.c`) | GPL-3.0 | `src/ps5/` |
| Mapping the lifted code's text from a file before the title's constructors run | Hookshot's PS5 port, `host/ps5/ps5_gametext.c` | GPL-3.0-or-later | `src/ps5/ps5_gametext.c` |
| `GetWriteWatch` use for the write watch | LAS Recomp `runtime/platform/windows.c:40-63` @ `da35b83`, Copyright (c) 2026 Peiikai | MIT | `src/win32/` (to be ported) |

The full provenance of the two runtimes (what TotK Recomp itself took from others) is in their own
`THIRD_PARTY_NOTICES.md`; the rows above are the ones that reach the platform layer.

## MIT notice (TotK Recomp)

Orbitals keeps the same notice with this preamble: "The code written before 17/11/2026 is also available under these
terms; from that date the project as a whole is distributed under the GNU GPL version 3 or later (LICENSE). This notice
is kept as the MIT license requires." Orbitals' own MIT notice carries "Copyright (c) 2026 Adrià".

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

```
MIT License

Copyright (c) 2026 Adrià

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

## MIT notice (LAS Recomp)

The source file cites "MIT, Copyright (c) 2026 Peiikai"; the permission notice is the standard MIT text above with
that copyright line.
