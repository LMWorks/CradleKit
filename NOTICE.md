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
| NVIDIA Streamline's public headers, v2.14.16 (no Streamline code; the graphics core loads its DLLs at run time on Windows, never shipped here) | https://github.com/NVIDIA-RTX/Streamline, Copyright (c) 2023 NVIDIA CORPORATION | MIT (`gfx/third_party/nvidia_streamline/license.txt`) | `gfx/third_party/nvidia_streamline/include/` |
| xxHash 0.8.4, unchanged (XXH3 for MIRROR and PS5 hot write-watch pages) | https://github.com/Cyan4973/xxHash, Copyright (c) 2012–2023 Yann Collet | BSD-2-Clause (in the header) | `third_party/xxhash/xxhash.h` |
| ooz decompressor (Kraken, Mermaid, Selkie, Leviathan; `lzna.cpp`/`bitknit.cpp` omitted as unlicensed and stubbed in `ooz_stubs.cpp`; used only by the offline `x_oodle_batch` tool) | https://github.com/powzix/ooz @ `0503806` (via Orbitals `runtime/third_party/ooz/`), Copyright (C) 2016 Powzix | GPL-3.0-or-later (`third_party/ooz/LICENSE`) | `third_party/ooz/` |
| SDL3's public headers, 3.4.18 (no SDL code; the application links SDL3) | https://github.com/libsdl-org/SDL, Copyright (C) 1997-2025 Sam Lantinga | zlib (`io/third_party/SDL3/LICENSE.txt`) | `io/third_party/SDL3/include/` |
| Dear ImGui 1.91.9 with its SDL3 and SDL_Renderer back ends, unchanged (compiled through `io/ui/ui_vendor.cpp`) | https://github.com/ocornut/imgui, tag v1.91.9, Copyright (c) 2014-2025 Omar Cornut | MIT (`io/ui/imgui/LICENSE.txt`) | `io/ui/imgui/` |
| stb_image 2.34, unchanged (PNG and JPEG only: the game's icon) | https://github.com/nothings/stb @ `6b5799b`, Sean Barrett | public domain or MIT, the choice in the header | `io/ui/stb/stb_image.h` |
| The settings window's layout (basic settings, then Advanced folded and remembered, rows fixed by the environment greyed, Show at launch, Reset, Play / Quit) and the game's name and icon from its control data (the NACP's title area, compressed or not; a .nup's meta records, PR #20's shifted numbering) | nxnative, https://github.com/seedds/nxnative @ `fe138ad` (`docs/settings.md`, `dm/tools/nacp.py`, `scripts/pack_nup.py`), Copyright (c) 2026 seedds | MIT | `io/ui/ui_settings.cpp`, `hos/core/control.c` (written here, nothing copied) |
| PS5 display surface, pads and audio output on the console | PS5_Grapnel / Grapnel `gpu/vk/vk_ps5.cpp`, `host/posix/hos_sdl_ps5.c` (after PS5_VulkanTemplate, MIT), through DKB Recomp | GPL-3.0 | `io/window/ps5/`, `io/input/ps5/`, `io/audio/audio_out.cpp` |
| The movie decoder protocol io/media is shaped for (nn::movie's Decoder / Extractor calls, Android's csd-0 / csd-1 forms, the NV12 output layout games expect); nothing copied | nxnative, https://github.com/seedds/nxnative @ `fe138ad` (`dm/host/hle_movie.c`, `hle_movie_avc.c`), Copyright (c) 2026 seedds | MIT | `io/media/` (design) |
| Which Unreal console variables to write and how (the value pointer at +0x10 with the game and render threads' copies; the frame limit as a float, the present interval; the texture pool raised, -1 left) | nxnative, https://github.com/seedds/nxnative @ `fe138ad5` (`dm/host/hle_fpslock.c`, `dm/host/hle_uecvar.c`), Copyright (c) 2026 seedds | MIT | `hos/core/engine_ue.c` |
| nn::movie's Decoder protocol as the host serves it: the client's four events, input-index bookkeeping, output slots, end of stream and flush (ported) | nxnative, https://github.com/seedds/nxnative @ `fe138ad` (`dm/host/hle_movie.c`), Copyright (c) 2026 seedds | MIT | `hos/services/ov_movie.c` |
| nn::codec's video decoder protocol as the host serves it: image pools, registered / acquired / released buffers and their sync handles, the submission-ready event's rule, the decoder thread with its room for pictures, Stop / Flush, the SDK 19 and SDK 22 entry points (ported); nn::syncpt's sync point events for the decoders' handles | nxnative, https://github.com/seedds/nxnative @ `a41f0270` (`dm/host/hle_codec_video.c`), Copyright (c) 2026 seedds; DKB Recomp (dkb-cradle `runtime/ov_codec.c` @ `f6a54b0`: kernel-region events per object, the busy result, the NV12 read) | MIT; GPL-3.0-or-later | `hos/services/ov_codec_video.c` |

The full provenance of the two runtimes (what TotK Recomp itself took from others) is in their own
`THIRD_PARTY_NOTICES.md`; the rows above are the ones that reach the platform layer.

## Media decoding (`io/media/`)

io/media's own code is written for CradleKit. It links FFmpeg, dav1d and libvpx, which the application provides (built by
`io/media/deps/build_ffmpeg.sh` outside the repository; nothing of them is vendored, not even headers):

| What | Source | Licence | Use |
|---|---|---|---|
| FFmpeg 9.0.2: libavcodec, libavformat, libavutil (decoders h264, hevc, vp9, av1, aac, libdav1d; their parsers; demuxers mov, matroska, ivf, h264, hevc, aac; hwaccels Vulkan, D3D11VA, VA-API, VideoToolbox per target), configured with `--disable-everything` plus a game's list and without `--enable-gpl` / `--enable-nonfree` (the full line per target in `io/media/README.md` and each build's `ffmpeg-configure.txt`) | https://ffmpeg.org/releases/ffmpeg-9.0.2.tar.xz (sha256 `8c385028...02e`), Copyright (c) the FFmpeg developers | LGPL-2.1-or-later (combined here under GPL-3.0-or-later); its `COPYING.LGPLv2.1` is copied into each build as `FFMPEG-LICENSE.txt` | Linked: static (macOS, Linux, PS5) or DLLs (Windows) |
| dav1d 1.5.1 (AV1 in software) | https://downloads.videolan.org/pub/videolan/dav1d/1.5.1/ (sha256 `401813f1...be21`), Copyright (c) 2018-2025 VideoLAN and dav1d authors | BSD-2-Clause (`DAV1D-LICENSE.txt` in each build) | Linked into libavcodec |
| libvpx 1.15.2, its VP9 decoder only (CIO_MB_LIBVPX; built with vp9 in a game's list) | https://chromium.googlesource.com/webm/libvpx, tag v1.15.2 (`d168454e`), Copyright (c) 2010, The WebM Project authors | BSD-3-Clause, with the WebM project's patent grant (`LIBVPX-LICENSE.txt`, `LIBVPX-PATENTS.txt` in each build) | Linked statically |
| The PS5 video and audio decoder interfaces (libSceVideodec2, libSceAudiodec): structures, constants, call order, memory types | Facts read from the console SDK's headers and a sample; the declarations in `io/media/ps5/media_ps5.cpp` are written here, no SDK code or text | n/a | `io/media/ps5/` |

A shipped game carries the licence texts with its build (FFmpeg's, dav1d's, libvpx's and its patent grant), and
FFmpeg's source offer as the LGPL asks.

Code this component learned from (nothing copied unless the row says so):

| What | Source | Licence | Here |
|---|---|---|---|
| A VTDecompressionSession fed from H.264 parameter sets, 4-byte length-prefixed samples, display order restored by the stream's reorder bound | nxnative `dm/host/hle_movie_avc.c` @ `fe138ad` (see the movie protocol row above) | MIT | `io/media/darwin/media_vt.cpp` |
| The Media Foundation MFT handling (enumeration, synchronous MFTs, stream changes, draining) | Grapnel `host/mf_av1.c` @ `44047b8` | GPL-3.0 | `io/media/win32/media_mf.cpp` |
| libvpx's VP9 decoder set up as the runtimes run it (four threads, row multithreading) | DKB Recomp (dkb-cradle `runtime/ov_movie.c`), Orbitals (orbitals-cradle `runtime/sdk/ov/ov_codec.c`) | GPL-3.0-or-later | `io/media/media_vpx.cpp` |

## The lifter (`lift/`)

Paths in this section are below `lift/`.

| What | Source | Licence | Here |
|---|---|---|---|
| The lifter, code generator, FP/SIMD lowering, NSO loader, module seeds, CPU headers and the differential tests' harness | LAS Recomp, https://github.com/peiikai/LASRecomp @ `da35b83a9611d046a9a681aae668d7085954d37f`, Copyright (c) 2026 Peiikai | MIT | `cradlelift/lifter.py`, `simd_c.py`, `nso.py`, `gen.py`, `module.py`; `rt/cpu.h`, `rt/simd.h`, `rt/simd_fp.h`; `tests/diff/common.py`, `harness.c`, `simd.py` |
| The base both games' lifters were forked from, with its flag and register plans, jump tables, patches, layout and dispatch | TotK Recomp, https://github.com/valentderah/totk-pc-recomp @ `f469c5a` (DKB's fork point, 0.2.8) and `c3b9a4e` (Orbitals' `recomp/`), Copyright (c) 2026 Valiantsin Dzerakh | MIT | throughout `cradlelift/` and `rt/` |
| DKB Recomp's lifter and guest model: `guard` rows, the setjmp call-site scheme, lazy FCMP flags, the versioned exclusive monitor, register locals at 10, PAC branches, the AArch64 guest-FPCR mode, the hostfn dispatch window; the differential tests (`atomic.py`, `flags_check`, `excl_mt.py`) | DKB Recomp, `recomp/`, `runtime/cpu.h`, `simd.h`, `simd_fp.h`, `fp_*.h`, `dispatch.c`, `dispatch.h`, `excl.c`, `tests/` @ `465a0f1` (with `tools/hostmem.py`) | GPL-3.0-or-later | `cradlelift/`, `rt/`, `tests/` |
| Orbitals' lifter and guest model: `.nup` input (`exefs.py`, and the reader part of `tools/prepare/nup.py`), padded prologues, the ADRP pairing fix, seq_cst STLR, PACGA, FP16 FABS/FNEG, loop back-edge barriers, the setjmp owner scheme, `span` rows and code mods, the CAS monitor, the FZ-only AArch64 FPCR mode; `lift_diff.py`, `lift_coverage.py`, `self_loops.py`, `spin_waits.py`, `peek_words.py` | Orbitals (pmocer-latibro), `recomp/`, `runtime/cpu/`, `tools/cpu/`, `tools/prepare/nup.py` @ `c7036a4` plus the uncommitted working tree of 2026-11-29 | GPL-3.0-or-later | `cradlelift/`, `rt/`, `tests/diff/lift_new.py`, `tools/` |
| The spin-wait search | nxnative, https://github.com/seedds/nxnative @ `6d349844880eb0527be77d7e0e4b8d999c0ae2f4` (`dm/tools/patch_nso.py`, "Spin waits"), Copyright (c) 2026 seedds, through TotK Recomp | MIT | `tools/spin_waits.py` |
| Unreal console variables found by their registered names (the search and its test cases, ported) | nxnative, https://github.com/seedds/nxnative @ `fe138ad5c9a4a6a2ce93228f3a4d494cd53a29a1` (`dm/tools/ue_cvar.py`, `dm/tools/tests/test_ue_cvar.py`), Copyright (c) 2026 seedds | MIT | `cradlelift/unreal.py`, `tests/unit/test_unreal.py` |

DKB's and Orbitals' own `THIRD_PARTY_NOTICES.md` and `README.md` give the full
provenance of what TotK Recomp itself took from others; the rows above are the ones that reach the lifter.

### The lifter's test-only dependencies

| What | Licence | Use |
|---|---|---|
| Unicorn 2.1 (QEMU's AArch64) | GPL-2.0, Python bindings BSD | The reference the differential tests compare the lifted C with; never linked into anything the lifter produces |
| Capstone 5 | BSD-3-Clause | Disassembly in test reports and `tools/spin_waits.py` |
| NumPy | BSD-3-Clause | Function discovery and jump tables (a run-time dependency of the lifter) |

## The capture and replay component (`gfx/cap/`)

`gfx/cap/cap_procs.inc` is generated by `gfx/tools/gen_cap_procs.py` from the sources below; the code itself (including its
LZ4 block coder) is written for CradleKit.

| What | Source | Licence | Here |
|---|---|---|---|
| NVN 1 prototypes and struct sizes | `nvn.h` by h1k421, as the runtimes carry it (DKB Recomp `runtime/nvn.h` @ `465a0f1`) | MIT | `gfx/cap/cap_procs.inc` |
| NVN proc names | nxnative, https://github.com/seedds/nxnative, `names.txt`, Copyright (c) 2026 seedds | MIT | `gfx/cap/cap_procs.inc` |
| Sparse textures' layout (64 KiB tiles, the tile's block height, tiled levels padded to whole tiles, the mip tail, whole-tile storage) and their tile query (ported) | nxnative, https://github.com/seedds/nxnative @ `fe138ad` (`dm/gfx/nvn/nvn_tex.c`), Copyright (c) 2026 seedds | MIT | `hos/nvn/nvn_tex.c`, `gfx/core/blocklinear.cpp` |
| NVN 2 procs and their argument classes | Recompia, https://github.com/Dittobyte/Recompia, `runtime/src/gfx/nvn/nvn2_procs.tsv` | GPL-3.0 | `gfx/cap/cap_procs.inc` |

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

## The shader translator (`gfx/shader/`)

Paths in this section are below `gfx/shader/`. Changes made here are marked `(cradlekit)` in the files.

| What | Source | Licence | Here |
|---|---|---|---|
| Eden's shader recompiler: the Maxwell front end, the IR and its passes, the SPIR-V back end; with Longshot's, Hookshot's and Grapnel's changes (NVN 2 task and mesh programs, extended registers, storage buffer tables, HMMA as cooperative matrices, the NaN guard, handle tables) | Eden Emulator Project (yuzu lineage), as Grapnel carries it: `gpu/vk/eden/` @ `44047b8`, taken by Longshot from Eglantine build 181; Copyright 2021 yuzu Emulator Project, Copyright 2026 Eden Emulator Project, and those projects' contributors | GPL-2.0-or-later and GPL-3.0-or-later per file (the file headers) | `eden/shader_recompiler/` |
| The native Ampere (SM86) front end: the instruction semantics and field layouts it ports to Eden's IR (the operand forms, the uniform datapath, convergence barriers as no-ops, the jump-call rule, BRX's jump tables, the texture source blocks, IADD3 / LEA / IMAD carries, SHF, PRMT, BMSK, SGXT, F2FP, F2IP, FMNMX.NAN, the half-pair FTZ / RELU rules, directed rounding by stepping, LDSM / MOVM / HMMA per lane, REDUX, MATCH, the stage buffer modes) | nxnative's patched Ryujinx, https://github.com/seedds/nxnative @ `fe138ad5` (`dm/third_party/ryujinx/src/Ryujinx.Graphics.Shader/Decoders/DecoderAmpere.cs`, `AmpereOp.cs`, `Instructions/InstEmitAmpere*.cs`), Copyright (c) Ryujinx Team and Contributors, Copyright (c) 2026 seedds; field positions after Mesa NAK's `sm70_encode.rs` (MIT, Copyright 2022 Collabora, Ltd.) | MIT | `eden/shader_recompiler/frontend/ampere/` |
| Checks of the bound texture and surface forms against the open SM86 decode table | Orbitals (pmocer-latibro) `sm86/decode/sm86_open.json` @ `88319f9` | GPL-3.0-or-later | `eden/shader_recompiler/frontend/ampere/translate/textures.cpp`, `surfaces.cpp` |
| What the removed Ampere to Maxwell lowering knew and the front end keeps (bank 24 read as 17, MEMBAR's scopes, the subgroup barriers around LDS after STS and around LDSM, FSWZADD's lane codes, a[0x5c], SR_VARIABLE_RATE, CSMTEST false) | Eglantine via Grapnel `gpu/vk/eden/shader_recompiler/frontend/ampere/lower_to_maxwell.h` @ `44047b8` (Copyright 2026 Eden Emulator Project; DKB Recomp's fixes), nxnative's LDSM finding | GPL-3.0-or-later | `eden/shader_recompiler/frontend/ampere/` |
| The encodings of DADD / DMUL / DFMA / DSETP, FRND.F64 and F2F.F64's opcodes, IMMA, MUFU.TANH, the PRMT modes, ATOMS.CAS and SUATOM.CAS (its comparison and new value in a register pair, in NIR's image_atomic_swap order) | Mesa NAK `src/nouveau/compiler/nak/sm70_encode.rs`, `from_nir.rs` @ `75238ae4`, Copyright 2022 Collabora, Ltd. | MIT | `eden/shader_recompiler/frontend/ampere/translate/` |
| TXQ's type query (its z the sample count) | nxnative's patched Ryujinx `InstEmitAmpereMem.cs` (`ATxq`) @ `fe138ad5` (as the front end's row) | MIT | `eden/shader_recompiler/frontend/ampere/translate/textures.cpp` |
| The cooperative matrix order probe: the position-valued matrices, each lane's elements written out, the order found per lane | Grapnel `gpu/vk/vk_coopmat.cpp` (`measure_order`, `build_shader`) @ `44047b8` | GPL-3.0 | `cg_shader_mma.cpp` |
| The ground-truth fixtures the GPU test reads (not copied: the test packs them from an nxnative checkout) and nxnative's comparison rules | nxnative `dm/gfx/tests/ampere_orin/`, `test_dmsh_ampere_orin.py`, `dm/gfx/tools/ampere_orin/` @ `fe138ad5`, Copyright (c) 2026 seedds | MIT | `gfx/tests/t_gpu_ampere_orin.cpp`, `gfx/tests/ampere_orin_pack.py` |
| PsychoV35 and the scene tone map pass | RenoDX (MIT, `eden/shader_recompiler/ir_opt/LICENSE-renodx.md`, as in the post-process library's row) and Hookshot's pass, via Grapnel @ `44047b8` | MIT and GPL-3.0-or-later | `eden/shader_recompiler/ir_opt/psychov35.h`, `scene_tonemap_pass.h` |
| sirit 1.0.5 with Eden's mesh shader patch | https://github.com/ReinUsesLisp/sirit, Copyright (c) 2019 sirit, via Grapnel `gpu/vk/sirit/` @ `44047b8` | BSD-3-Clause (the files' headers); the folder carries Longshot's AGPL-3.0 `LICENSE` and GPL-3.0 `LICENSE.txt` as inherited | `sirit/` |
| Stand-ins for the emulator's `common/` (bit fields, alignment, hashes, assertions, settings), fmt on `std::format`, boost containers and intrusive lists, ankerl's map | Grapnel `gpu/vk/compat/`, `gpu/compat/` @ `44047b8` (TOTKPort / Rexcomp / mkw-recomp lineage); `bit_field.h` after Dolphin (2014 Tony Wasserka), suyu's headers | GPL-3.0-or-later and GPL-2.0-or-later per file (the files' headers); the rest Grapnel's own, GPL-3.0 | `compat/` |
| The environment, the control section and code area parsing, the profile and host info, the compute c0 layout, the mesh registers, the OoT hooks (`cg_shader.cpp`, `cg_shader_hooks.cpp` are rewritten from these) | Grapnel `gpu/vk/vk_shader.cpp`, `gpu/vk/vk_bank.cpp` @ `44047b8` | GPL-3.0 | `cg_shader.cpp`, `cg_shader_hooks.cpp` |

The SPIR-V headers (`spirv.hpp11`, the extended instruction sets) are not vendored: the build takes Homebrew's
`spirv-headers` keg (`SPIRV_INC`), as it takes the Vulkan headers.

## The HOS library (`hos/`)

Paths in this section are below `hos/`.

| What | Source | Licence | Here |
|---|---|---|---|
| The host runtime: entry, logging, ticks, fatal errors and crash reports, the boot driver, host functions and their dispatch window, code patch sets, settings, SHA-256, the kernel (threads on virtual cores, preemption, synchronisation, SVCs), guest memory, the loader, IPC and `sm:`, save data and host files, the RomFS interface, the system overrides (oe, applet, account, time, settings, nifm, pl, err, aoc, nfp, pctl) | DKB Recomp, `runtime/` @ `465a0f1` (`main.c`, `boot.c`, `hostfn.c`, `patches.c`, `cfg.c`, `sha256.c`, `kernel.c`, `svc.c`, `memory.c`, `loader.c`, `ipc.c`, `fs_host.c`, `romfs.c`, `romfs_path.h`, `ov_system.c`, `host.h`, `fs.h`, `kernel.h`, `ipc.h`, `ov.h`) | GPL-3.0-or-later (its TotK Recomp parts MIT, above) | `core/`, `kernel/`, `loader/`, `ipc/`, `services/` |
| What DKB Recomp's runtime took from TotK Recomp's, which took it from MacNativeGames and LAS Recomp: threads, IPC framing, the loader, services, fs host, RomFS paths, the boot callbacks | MacNativeGames, https://github.com/ly05010419/MacNativeGames @ `b75be8c` (`games/totk/runtime/`), Copyright (c) 2026 MacNativeGames contributors; LAS Recomp @ `da35b83` (`runtime/loader.c`, `main.c`, `hle.h`, `dispatch.c`), Copyright (c) 2026 Peiikai | MIT | throughout |
| The nn::hid answers on the host's controllers: one connected player, the npad state layouts, touch, six-axis and vibration handles (`services/ov_hid.c`, modelled on, not copied from) | nxnative, https://github.com/seedds/nxnative @ `fe138ad` (`dm/host/hle_hid.c`), Copyright (c) 2026 seedds, and DKB Recomp `runtime/ov_input.c` @ `465a0f1` | MIT; GPL-3.0-or-later | `services/ov_hid.c` |
| The NVN API: device, queue, pools, buffers, syncs, events, textures, samplers, programs, windows and pacing, state objects, command recording, the proc tables, the null back end | DKB Recomp `runtime/nvn_api_*.c`, `nvn_ext.c`, `nvn_procs.*`, `nvn_tex.*`, `gfx_null.c`, `gfx_c0.*`, `gfx.h`, `nvn*.h` @ `465a0f1`, ported there from MacNativeGames `games/totk/third_party/d2r_gfx/gfx/nvn/` @ `b75be8c` (Copyright (c) 2026 jhaizhou, origin d2r-mobile); `nvn.h` by h1k421; the block-linear layout after deko3d | GPL-3.0-or-later (MacNativeGames and `nvn.h` MIT, the layout zlib) | `nvn/` |
| The Switch 2 SDK services Orbitals calls: nn::time's location, rule and network-clock task, the C and C++ clocks and the SDK musl's two clock pointers; friends, ldn, nsd, ec, nifm and ssl offline; chat; mouse, keyboard, Jcms and Nmouse; the fs additions (cache storage, sizes, free space, fs context, MountRom without a cache); oe, aoc and account additions; nn::socket's typed forms | Orbitals (orbitals-cradle) `runtime/sdk/ov/ov_time2.c`, `ov_net.c`, `ov_chat.c`, `ov_input.c`, `ov_system.c`, `ov_socket.c`, `runtime/sdk/fs/fs_host.c`, `romfs.c` @ `410b44f` | GPL-3.0-or-later | `services/ov_time2.c`, `ov_online.c`, `ov_chat.c`, `ov_hid.c`, `ov_system.c`, `ov_network.c`, `fs_host.c`, `romfs.c` |
| nn::vi's frame history as the console answers it (capacity 8, the 40-byte FrameInfo, GetLatestFrameNumber's 0x1672 before a present, measured on a console), HDR and VRR answers | Orbitals (orbitals-cradle) `runtime/sdk/ov/ov_gfx.c` @ `410b44f` | GPL-3.0-or-later | `nvn/ov_gfx.c` |
| The hardware Opus decoder on libopus, direct and queued (HardwareOpusDecoderManager) | Orbitals (orbitals-cradle) `runtime/sdk/ov/ov_media.c` @ `410b44f`, adapted there from MacNativeGames `games/totk/runtime/opus_codec.c` @ `b75be8c` (Copyright (c) 2026 MacNativeGames contributors) | GPL-3.0-or-later (MacNativeGames MIT) | `services/ov_opus.c` |
| nn::audio's output streams: the virtual output device's name and properties (the shortest stream at +0x100), the stream states, the free and filled counts, the 24-byte statistics returned through x8 (ported onto io/audio streams); IAudioDevice's Switch 2 commands 19 and 20 | nxnative, https://github.com/seedds/nxnative @ `fe138ad` (`dm/host/hle_audio.c`), Copyright (c) 2026 seedds; Orbitals (orbitals-cradle) `runtime/audio/audren_sf.c` @ `410b44f` | MIT; GPL-3.0-or-later | `services/audio.c` |
| NVN 2's device answers (an API 231.39 driver's two query tables, read by the tool from the game's sdk: Orbitals 0.2.0's equal MKW 1.8.0's), the builder and pool getters, image registration at the texture index, the command buffer's fence sync | Orbitals (orbitals-cradle) `tools/gpu/gen_nvn2_devinfo.py`, `runtime/gfx/nvn/procs/nvn2.c`, `runtime/gfx/nvn/api/` @ `410b44f` | GPL-3.0-or-later | `nvn/nvn2_devinfo.inc`, `nvn/nvn_api_nvn2.c`, `nvn/nvn_api_cmd.c` |
| The design of engine-wide fixes matched by function (`engines/README.md`), and the Unity 2018 `ThreadedStreamBuffer` rule it describes | nxnative, https://github.com/seedds/nxnative @ `fe138ad` (`dm/tools/engine_patches.py`, `dm/tools/nso_match.py`), Copyright (c) 2026 seedds | MIT | `engines/README.md` |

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
