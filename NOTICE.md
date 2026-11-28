# Notices

CradleKit is distributed under the GNU General Public License, version 3 or (at your option) any later version
(`LICENSE`). Its PS5 code derives from GPL-3.0 sources, so the library as a whole can only be GPL-3.0-or-later.

## Where the code comes from

| What | Source | Licence | Here |
|---|---|---|---|
| The platform interface and the OS-independent code: `platform.h`, `common.c`, `fp_x86.h`, `fp_arm.h`; the backends the per-OS folders are ported from | DKB Recomp, `runtime/platform/` @ `465a0f1` | GPL-3.0-or-later | `include/platform.h`, `include/fp_*.h`, `src/common.c`, `src/*/` |
| The same interface as Orbitals extended it, its split of each backend into `_mem`/`_sync`/`_fs`/`_sys` parts, the lock profiler, `plat_file_atomic_cleanup` | Orbitals (pmocer-latibro), `runtime/platform/` @ `c7036a4` plus the uncommitted working tree of 2026-11-29 | GPL-3.0-or-later | `include/platform.h`, `src/common.c`, the layout of `src/*/` |
| The base both descend from (fork at 0.2.8): the platform layer's design and every part of it that came from there | TotK Recomp, https://github.com/valentderah/totk-pc-recomp @ `f469c5a`, Copyright (c) 2026 Valiantsin Dzerakh | MIT (below) | throughout |
| Linux memory pressure: the `/proc/meminfo` reading, the two reserves and their defaults, the episode gate; rewritten in C by DKB Recomp | Hookshot, https://git.notrexed.dev/Hookshot/Hookshot @ `58ec158c` (`gpu/vk/linux_pressure.h`), Copyright 2026 Hookshot contributors | GPL-3.0-or-later | `include/linux_pressure.h`; `plat_mem_avail`, `plat_mem_trim` |
| Condition variables that count their waiters, so a signal with nobody waiting skips the futex call | Hookshot @ `d01e064e` (`host/posix/win32_posix.c`), Copyright 2026 Hookshot contributors | GPL-3.0-or-later | `plat_cond_*` of `src/linux/linux_sync.c` |
| PS5 platform techniques: the guest window backed with direct memory in 64 KiB units and GPU pins, `SCHED_RR` threads, the 8-byte cpuset, `_umtx_op` futexes, the console language | PS5_Grapnel, https://github.com/morpheus302/PS5_Grapnel @ `1c1ef33` (0.2.6), and PS5_Longshot (`host/ps5/console_language.c`) | GPL-3.0 | `src/ps5/` |
| Mapping the lifted code's text from a file before the title's constructors run | Hookshot's PS5 port, `host/ps5/ps5_gametext.c` | GPL-3.0-or-later | `src/ps5/ps5_gametext.c` |
| `GetWriteWatch` use for the write watch | LAS Recomp `runtime/platform/windows.c:40-63` @ `da35b83`, Copyright (c) 2026 Peiikai | MIT | `src/win32/` |
| The host I/O library: window core and back ends, input system and mapping, scripted input, six-axis fusion, Switch 2 sessions and their BlueZ / WinRT transports, PS5 pads, the software keyboard, the audio renderer, mixer, effects, reverb and outputs | DKB Recomp `runtime/` @ `465a0f1` (`gfx_window*.c`, `input*.c`, `input_map.c`, `motion_fusion.c`, `switch_rumble.c`, `switch2*.c`, `swkbd*.c`, `audren.c`, `audio_*.c`, `vk_hdr.c`) and Orbitals `runtime/` @ `c7036a4` (`input/`, `audio/`, `sdk/swkbd/`, `gfx/nvn/host/gfx_window_sdl.c`, `gfx_hdr.c`) | GPL-3.0-or-later (their TotK Recomp parts MIT, above) | `io/` |
| Audio renderer, mixer, effects, motion fusion, software keyboard helpers, the window's focus and vsync behaviour | MacNativeGames, https://github.com/ly05010419/MacNativeGames @ `b75be8c`, Copyright (c) 2026 MacNativeGames contributors | MIT | `io/audio/`, `io/input/motion_fusion.cpp`, `io/swkbd/swkbd.cpp`, `io/window/window.cpp` |
| Voice lifetime, effect algorithms (delay, reverb, 3D reverb, compressor, limiter) | Ryujinx.Audio, Copyright (c) Ryujinx Team and Contributors | MIT | `io/audio/` |
| Switch 2 controller protocol and session | seedds/mkw-neo `dm/host/switch2_proto.h` @ `cfa62ddc` and adriadam10/mkw-recomp `runtime/input/switch2*` @ `eb8fe198`, Copyright (c) seedds, Copyright (c) 2026 Adrià | MIT | `io/input/switch2_proto.h`, `io/input/switch2.cpp` |
| Switch HD rumble amplitude tables and neutral value | SDL 3.4 `src/joystick/hidapi/SDL_hidapi_switch.c`, Copyright (C) 1997-2025 Sam Lantinga | zlib (kept in the file) | `io/input/switch_rumble.cpp` |
| SDL3's public headers, 3.4.18 (no SDL code; the application links SDL3) | https://github.com/libsdl-org/SDL, Copyright (C) 1997-2025 Sam Lantinga | zlib (`io/third_party/SDL3/LICENSE.txt`) | `io/third_party/SDL3/include/` |
| PS5 display surface, pads and audio output on the console | PS5_Grapnel / Grapnel `gpu/vk/vk_ps5.cpp`, `host/posix/hos_sdl_ps5.c` (after PS5_VulkanTemplate, MIT), through DKB Recomp | GPL-3.0 | `io/window/ps5/`, `io/input/ps5/`, `io/audio/audio_out.cpp` |

The full provenance of the two runtimes (what TotK Recomp itself took from others) is in their own
`THIRD_PARTY_NOTICES.md`; the rows above are the ones that reach the platform layer.

## The post-process library (`gfx/post/`)

The shaders are kept as sources under `gfx/post/shaders/` and compiled into `gfx/post/spv/*_spv.h`
(`gfx/tools/build_shaders.py`); the generated headers carry the licences of their sources.

| What | Source | Licence | Here |
|---|---|---|---|
| FidelityFX Super Resolution 1 (EASU, RCAS): `ffx_a.h`, `ffx_fsr1.h`, unmodified | AMD FidelityFX FSR 1, as vendored by DKB Recomp `runtime/shaders/ffx/` @ `465a0f1`, Copyright (c) 2021 Advanced Micro Devices, Inc. | MIT (`gfx/post/shaders/ffx/LICENSE.txt`) | `gfx/post/shaders/ffx/`, `fsr1_con.c`, `spv/fsr_*_spv.h` |
| SMAA 1x: `SMAA.hlsl`, `AreaTex.h`, `SearchTex.h`, unmodified | Jimenez et al., via DKB Recomp `runtime/shaders/smaa/` @ `465a0f1`, Copyright (C) 2013 Jorge Jimenez, Jose I. Echevarria, Belen Masia, Fernando Navarro, Diego Gutierrez | MIT (`gfx/post/shaders/smaa/LICENSE.txt`) | `gfx/post/shaders/smaa/`, `spv/smaa_*_spv.h`, `smaa.cpp` (lookup textures) |
| The compute wrappers of FSR 1, SMAA, the colour adjustment, the window filter (`win_scale.comp`), the HDR lift and menu (`hdr_encode.frag`, `hdr_ui.frag`), the ASTC decoder and the BC1/BC3 encoders, and the passes' C code they are rewritten from | DKB Recomp `runtime/` @ `465a0f1` (`vk_fsr.c`, `vk_smaa.c`, `vk_crt.c`, `vk_color.c`, `vk_hdr.c`, `vk_astc.c`, `shaders/*.comp`) | GPL-3.0-or-later | `gfx/post/` |
| The window filter's filters and sharpen; the CRT passes' compute ports and the area-weighted raster (`crt_downsample.comp`) | Hookshot, https://git.notrexed.dev/Hookshot/Hookshot, `gpu/vk/shaders/fg_scale.comp` @ `d6c5ec91` and `crt_*.comp` @ `709cbf8c`, Copyright 2026 Hookshot contributors (through DKB Recomp; identical in Grapnel) | GPL-3.0-or-later | `scale.comp`, `crt_*.comp`, `crt.cpp` |
| crt-lottes | Timothy Lottes, libretro/slang-shaders @ `2345ee91` `crt/shaders/crt-lottes.slang` | Public domain (the dedication is kept in the file) | `crt_lottes.comp` |
| crt-hyllian-fast | Copyright (C) 2011-2015 Hyllian, with cgwg's dotmask, ported by DariusG and hunterk; libretro/slang-shaders @ `2345ee91` | MIT (the notice is kept in the file) | `crt_hyllian.comp` |
| zfast_crt (finemask) | Copyright (C) 2017 Greg Hogan (SoltanGris42); libretro/slang-shaders @ `2345ee91` | GPL-2.0-or-later (the notice is kept in the file; combined here under GPL-3.0-or-later) | `crt_zfast.comp` |
| The HDR10 pass's Expanded and Native modes, the contrast/exposure grade and its shoulder | Grapnel (Longshot) `gpu/vk/shaders/hdr_encode.comp` @ `44047b8` | GPL-3.0 | `hdr_encode.comp` |
| PsychoV35, the scene tone mapper: Grapnel's reduced form, and the line-by-line reference port its test compares against | RenoDX, https://github.com/clshortfuse/renodx (`src/games/zelda-oot-oz/scene_tonemap.slangi`, `src/shaders/tonemap/psychov/test35.hlsl`), Copyright (c) 2025 Carlos Lopez Jr.; via Grapnel `gpu/vk/eden/shader_recompiler/ir_opt/psychov35.h` and `tests/test_psychov35.py` @ `44047b8` | MIT (`gfx/post/shaders/LICENSE-renodx.md`) | `psychov35.glsl`, `gfx/tests/ref_post.h` |
| ASTC LDR decode (tables, integer sequence decode, partitions, endpoints; matches astcenc's 8-bit decode) | LAS Recomp `runtime/nvn/astc.c` @ `da35b83a`, Copyright (c) 2026 Peiikai, as DKB Recomp ported it to compute (`runtime/shaders/astc_decode.comp`) and kept it on the CPU (`runtime/tex_astc.c`) | MIT (LAS Recomp) and GPL-3.0-or-later (DKB's compute port) | `astc_decode.comp`, `astc_tables.inc`, `gfx/tests/ref_astc.h` |
| BC7 mode 6 encoder | Orbitals (pmocer-latibro) `runtime/shaders/bc7_encode.comp` @ `c7036a4` | GPL-3.0-or-later | `bc7_encode.comp` |

The MIT notices of AMD, the SMAA authors and RenoDX are in the licence files named above, beside the sources they
cover; Hyllian's and the public-domain dedication of crt-lottes are at the top of their shaders, as upstream has them.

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
