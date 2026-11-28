# Post-process library (`gfx/post/`)

The passes between the game's finished picture and the swapchain, and the GPU texture transcoder, shared by the
runtimes instead of each carrying its own copy. Part 1 (this) implements FSR 1 (EASU + RCAS), DKB's window filter,
SMAA, the CRT filters, the colour adjustment, the HDR encode (with PsychoV35) and the transcoder (ASTC decode, BC1/BC3/BC7
encode); it declares, with the shape they will have, the vendor passes part 2 adds.

| File | What it is |
|---|---|
| `include/cradlegfx/post.h` | The interface: device, context, passes, images, per-frame constants, capabilities, requirements; part 2 declared |
| `include/cradlegfx/transcode.h` | The transcoder's sub-interface (buffers in, buffers out) |
| `post_internal.h` | Dispatch table, context and pass structs, barriers, every shader's push constant block |
| `context.cpp` | Context (function pointers, samplers, layouts), device memory, capabilities, requirement queries, small pure helpers (jitter, render sizes, CRT raster, HDR metadata), part 2 stubs |
| `pass.cpp` | Pass life (create, resize, record, destroy), the record's contract (`cg_post_validate`), barriers, dispatch |
| `fsr1.cpp` | FSR 1 and the window filter |
| `smaa.cpp`, `crt.cpp`, `color.cpp`, `hdr.cpp` | One pass each |
| `transcode.cpp`, `astc_tables.inc` | The transcoder |
| `fsr1_con.c/.h` | FSR 1's constants by AMD's own CPU functions (`ffx_fsr1.h` with `A_CPU`) |
| `spirv.cpp` | The generated SPIR-V headers included once; the push-constant layout table the tests check |
| `shaders/` | The one source of truth: GLSL (and SMAA's HLSL-as-GLSL), upstream headers and licences (`ffx/`, `smaa/`, `LICENSE-renodx.md`) |
| `spv/` | Generated: `<shader>_spv.h` and `manifest.h` (by `gfx/tools/build_shaders.py`; checked in) |
| `../tools/build_shaders.py` | Compiles `shaders/` with glslc (`-O`, Vulkan 1.0 SPIR-V), validates with spirv-val, writes `spv/`; `--check` recompiles and compares |
| `../tests/t_post_api.c`, `t_post_consts.cpp`, `t_post_shaders.c` | No-GPU tests |
| `../tests/t_gpu_post.cpp`, `t_gpu_transcode.c`, `b_gpu_post.cpp` | GPU tests and the benchmark; `gpu_harness.h`, `ref_post.h`, `ref_astc.h`, `ref_bc.h` beside them |

## Design

**The device is the caller's.** `CgPostDeviceDesc` hands over `VkInstance`, `VkPhysicalDevice`, `VkDevice`, the queue
family and `vkGetInstanceProcAddr`; the library loads every function it calls through that (`CG_VK_*_FNS` in
`post_internal.h`) and never links a loader: the PS5 links RADV, macOS has MoltenVK or KosmicKrisp, Windows and Linux
the loader. It may also be given the enabled extension list and core features (else it asks `vkGetDeviceProcAddr` and
assumes `cg_post_device_features` was applied), host allocation callbacks, device-memory callbacks (else one
`vkAllocateMemory` per resource, a dozen at most), a pipeline cache, a log line callback, and `disable`, the
optimisation switches.

**Before the device exists.** The vendor runtimes of part 2 need extensions and features chosen before
`vkCreateDevice` (NGX: `VK_NVX_binary_import`, `VK_NVX_image_view_handle`; XeSS: `xessVKGetRequired*`; FSR 4 on Linux:
`VK_EXT_descriptor_buffer`; Reflex: `VK_NV_low_latency2`, `VK_KHR_present_id`; Anti-Lag: `VK_AMD_anti_lag`), so the
interface has `cg_post_instance_extensions`, `cg_post_device_extensions` and `cg_post_device_features` taking a mask of
every pass the runtime may turn on later. Part 1 needs `VK_KHR_push_descriptor` (or Vulkan 1.4) and
`shaderStorageImageWriteWithoutFormat`: DKB's passes already required push descriptors, and writing outputs without a
format qualifier lets one SPIR-V write RGBA8, BGRA8 (swapchains), RGBA16F, RGB10A2 or RGBA32F.

**Everything is compute, recorded into the caller's command buffer.** A pass reads sampled images and writes a storage
image at a rectangle (`CgImage.rect`), so FSR 1, the window filter, SMAA, CRT and HDR write straight into the swapchain
image between black bars. DKB copied the picture's rectangle out of the swapchain image and back for SMAA and CRT, and
blitted FSR 1's result in; those copies are gone. The caller asks for `STORAGE` usage on the swapchain where
`cg_post_output_format_ok` says the format allows it, and otherwise points the last pass at an image of its own and
copies.

**Lifetime** (the header's top comment has it in full): the context makes samplers and the three push-descriptor
layouts; `cg_pass_create` the pass's pipelines and constant resources (SMAA's lookup textures and their staging,
uploaded by the first record); `cg_pass_resize(max_input, max_output)` what depends on the size (FSR 1's EASU image,
SMAA's colour/edges/weights at exactly the input size, the CRT raster for any output up to the maximum); 0 x 0 hands it
back. `cg_pass_record` only records: no allocation, no object creation, no `vkDeviceWaitIdle` (DKB's passes waited for
the device on every size change, Grapnel's HDR and DLSS-G too); a frame larger than the resize is `CG_ERR_SIZE`, so the
runtime resizes after waiting for its own fences. `cg_pass_memory` reports what create and resize allocated.

**Synchronisation.** By default a record makes the input's earlier writes visible (from `ALL_COMMANDS` writes),
transitions inputs that are not `GENERAL`/`SHADER_READ_ONLY_OPTIMAL`, and leaves every image in the `final_layout` the
caller asks for with the writes available to `ALL_COMMANDS`; one `vkCmdPipelineBarrier` before and one after.
`CG_IO_CALLER_SYNC` drops them for a caller that already orders its own work.

**One record interface for every kind.** `cg_pass_record(pass, cmd, io, params)`: `CgPassIO` holds every image a kind
might take (input, output, the menu; for part 2 depth, motion, reactive, transparency, exposure, HUD-less, the
frame-generation outputs), `params` is the kind's `Cg*Params` whose first member is the kind (checked).
`cg_post_validate` checks the contract without a device (rectangles, layouts, formats, enumerations, sizes per kind) and
runs first in every record.

**Switches and counters.** Every optimisation has a bit in `CgPostDeviceDesc.disable`; `CgPassStats` counts records,
no-ops, dispatches, barriers and the dispatches an optimisation removed.

| Switch | What it does | Measured (Apple M4, MoltenVK / KosmicKrisp, `b_gpu_post`) |
|---|---|---|
| `CG_OPT_NOOP_SKIP` | Colour at neutral values, FSR 1 at 1:1 without RCAS, linear scaling at 1:1 without sharpening: `CG_NOOP`, nothing recorded (DKB's behaviour) | the whole pass (colour 0.18 ms at 1080p) |
| `CG_OPT_EASU_SKIP_1X` | FSR 1 at 1:1: RCAS alone, on the input | 4K: 0.68 vs 2.95 ms / 1.36 vs 3.33 ms |
| `CG_OPT_SMAA_DIRECT` | SMAA reads an input that is its whole image in place instead of copying it first | 4K: 2.05 vs 4.0 ms / 3.23 vs 4.52 ms |
| `CG_OPT_HDR_PASSTHROUGH` | Native PQ to PQ, ungraded: the codes copied, no decode/encode (Grapnel's path) | no difference (0.69 vs 0.68 ms): the pass is bound by memory, not ALU. Kept for the exact codes it guarantees whatever the maths |

## The passes

| Kind | From | Changes made on the way |
|---|---|---|
| `CG_PASS_FSR1` | DKB `runtime/vk_fsr.c`, `shaders/fsr_easu.comp`, `fsr_rcas.comp` (= Orbitals' `gfx/vk/device/vk_fsr.c`); AMD's `ffx_a.h`/`ffx_fsr1.h` unmodified | constants computed once on the CPU by AMD's `FsrEasuConOffset`/`FsrRcasCon` instead of by every invocation; RCAS loads clamped to the rectangle (AMD's sample reads past the image edge, undefined in Vulkan); output at an offset, any format; 1:1 runs RCAS alone |
| `CG_PASS_SCALE` | DKB `shaders/win_scale.comp` (from Hookshot `fg_scale.comp`; Grapnel's `fg_scale.comp` is the same family) | one source for DKB's SDR and PQ variants (format-less output); output rectangle |
| `CG_PASS_SMAA` | DKB `runtime/vk_smaa.c`, `shaders/smaa/` (SMAA.hlsl, MIT) | adds the ultra preset (Recompia has it); no copy in or out; the lookup textures uploaded by the first record |
| `CG_PASS_CRT` | DKB `runtime/vk_crt.c` and Grapnel `vk_framegen.cpp:773-870` (both Hookshot's port of libretro's crt-lottes, crt-hyllian-fast, zfast; the shaders differ in their header comment only) | the raster in the corner of a max-size image, the rest cleared to black and read through `uv_scale` (so no reallocation per output size); output clamped to 0..1 as the RGBA8 target clamped it; no copies |
| `CG_PASS_COLOR` | DKB `runtime/vk_color.c`, `color_grade.comp` | output at an offset; `CG_NOOP` at neutral values |
| `CG_PASS_HDR` | DKB `runtime/vk_hdr.c` (`hdr_encode.frag`, `hdr_ui.frag`: SDR lift by the largest channel, menu at its own white) and Grapnel `shaders/hdr_encode.comp` (Expanded: luminance lift; Native: PQ in; RenoDX's contrast/exposure grade with a shoulder) and Grapnel's PsychoV35 (`psychov35.h`, emitted in Grapnel as IR into the game's tone map) | one compute shader for all: input SDR / scene-linear / PQ, lift none / max channel / luminance, tone map clip / PsychoV35, output PQ (HDR10) or scRGB, menu blended in (PQ codes as DKB, light for scRGB); exact texel reads at 1:1 so native codes pass through bit for bit on every driver |

Not taken: DKB's `window_filter.h` plan (which of FSR 1, the window filter or a blit a frame needs) stays in the runtime:
it reads settings; the library is told what to run. The HDR swapchain format choice, `vk_hdr_metadata`'s change
tracking and `vk_hdr_to_srgb8` (thumbnails) stay too; `cg_hdr_metadata` gives the metadata's values.

**Transcoder** (`transcode.h`): DKB's `astc_decode.comp` (LAS Recomp's decoder ported to compute, bit-exact with
astcenc's 8-bit decode), DKB's `bc1_encode.comp` and `bc3_encode.comp`, Orbitals' `bc7_encode.comp` (mode 6). Buffers in,
buffers out with any offset (the descriptor is bound at the device's alignment below it, the rest passed as an index);
`cg_transcode_astc_to_bc` chains both with the barrier between. DKB's scratch chunking, timing and mode selection, and
Grapnel's block-linear-aware decoder and one-pass mode, stay in the upload paths (see Migration).

## Shaders

`shaders/` is the only source; `python3 gfx/tools/build_shaders.py` compiles what changed (glslc `-O`, target Vulkan
1.0, spirv-val) into `spv/<name>_spv.h`, each naming the SHA-256 of its sources and defines and the compiler version,
and rewrites `spv/manifest.h`. `t_post_shaders` recomputes every digest from the sources on each test run, so a source
edited without regenerating fails on any machine; `build_shaders.py --check` recompiles into a temporary folder and
compares the words (needs the same glslc: shaderc v2026.4 here). 23 headers, 1.0 MB. Licences: `NOTICE.md`, "The
post-process library"; the upstream notices are kept in the files and beside them.

## Tests

`python3 tools/build.py --target darwin --lib gfx --run` runs them all; `--bench` runs `b_gpu_post`.

| Test | Checks | Result on this Mac |
|---|---|---|
| `t_post_api` | the contract case by case (rectangles, layouts, sRGB outputs, in-place, kinds, ranges, the menu, part 2 shapes), refusals, requirement lists, CRT raster (Grapnel's 1920x1080 -> 427x240), render sizes, jitter phases under DKB's and Grapnel's rules and Halton offsets, HDR10 metadata, transcoder sizes, part 2 stubs | 85 checks |
| `t_post_consts` | every shader's push constant block reflected from its SPIR-V against the C struct (17 blocks, at most 128 bytes); FSR 1 constants against their meaning; PsychoV35's reduced form against RenoDX's path (Grapnel's 3009 colours and bound 2e-4); PQ and lift fixed points | worst PsychoV35 difference 2.4e-6, midgray = ACES(0.18) |
| `t_post_shaders` | the 23 headers are what the sources give (SHA-256) | 0 stale |
| `t_gpu_post` | each pass on synthetic pictures (a crop of a larger RGBA16F image into a rectangle of a larger RGBA32F image), against `ref_post.h` | see below |
| `t_gpu_transcode` | ASTC decode bit for bit against `ref_astc.h` (DKB's CPU decoder), every footprint, linear and sRGB, random and void-extent blocks, 2 slices, odd offsets; BC round trips; fused path | see below |

GPU tests are separate executables named `t_gpu_*`: they run under `--run`, on every device the loader offers
(`VK_DRIVER_FILES` picks one, `CG_TEST_VK_DEVICE` filters by name), and exit 0 printing "skipped" without a loader or
device. Results on the three drivers here (MoltenVK 1.3, KosmicKrisp 1.4, lavapipe 1.4), worst difference to the CPU
formula:

| Case | MoltenVK | KosmicKrisp | lavapipe | Tolerance |
|---|---|---|---|---|
| FSR 1 EASU 64x48 -> 128x96, crop at 5,5, output at 10,6 | 4.2e-7 | 3.0e-7 | 4.2e-7 | 1e-3 |
| FSR 1 RCAS alone at 1:1 | 1.2e-7 | 1.2e-7 | 1.8e-7 | 2e-3 |
| FSR 1 EASU + RCAS (through the RGBA16F work image: the drivers round it their own way) | 4.7e-3 | 4.7e-3 | 4.7e-3 | 6e-3 |
| Window filter, 3 filters x sharpened or not x up/down | 1.6e-6 | 1.6e-6 | 1.6e-6 | 2e-3 |
| Colour adjustment | 1.8e-7 | 1.8e-7 | 2.4e-7 | 1e-3 |
| HDR (10 cases: lifts, PsychoV35, clip, native pass-through/graded/scRGB, menu, A2B10G10R10) | <= 1.1e-5 (PQ), 7.8e-4 (scRGB, of 12.5) | same | <= 1.6e-5, 1.3e-3 | 2e-3 (PQ), 2e-4 x peak/80 (scRGB), exact (pass-through) |
| SMAA, 4 presets: flat areas unchanged, stair edges blended (156 of 915), in place = copied = copied by the switch | 0 / 0 | 0 / 0 | 0 / 0 | exact |
| CRT, 4 filters x 240/480/720 lines x 2 rectangles: in range, rows differ, nothing outside the rectangle | ok | ok | ok | |
| ASTC decode, 263,032 texels, ~1,600 legal blocks of 7,276 random | 0 differ | 0 differ | 0 differ | exact |
| BC1 / BC3 / BC7, smooth picture, RGB PSNR | 34.9 / 34.9 / 38.0 dB | same | 34.8 / 34.8 / 38.0 | 33.3 / 33.3 / 36.5 |
| BC1 / BC3 / BC7, hard edges, RGB PSNR | 27.7 / 27.7 / 40.6 dB | same | same | 26.2 / 26.2 / 39.1 |
| Alpha (BC3 / BC7), smooth / hard | 51.5 / 42.2, lossless / 51.6 dB | same | same | |
| Solid blocks, worst channel error | BC1 4, BC3 4 (alpha 0), BC7 1 (alpha 1) | same | same | 8 / 8 / 2 |

Cross-builds: `--target linux|win32|ps5 --lib gfx --tests` compile the library and the tests without warnings from
these files (PS5: compiled, not linked; the harness compiles to a "no loader" stub there). Not run on Windows, Linux or
a console.

## Costs

What the source projects recorded (nothing was recorded for FSR 1, SMAA, CRT, colour or HDR in any of the four trees,
their docs or git logs):

| Pass | Measurement | Reference |
|---|---|---|
| ASTC -> BC3 re-encode (DKB) | GTX 1650 4 GiB, Fire Temple: GPU time per frame 10-23 ms -> 3-12 ms (memory), 59-60 fps held | DKB commit `dd496bf` |
| ASTC -> BC3 (Grapnel, PS5) | 0.72 ms of GPU per texture (0.64-0.73 over six reports); a frame re-making 40-46 textures ~33 ms, ~60 ms frames; grouping levels cut barriers 30 -> 6 a texture "and gave nothing" | Grapnel `gpu/vk/vk_texture.cpp:1100-1105` |
| ASTC kept as BC3 by VRAM | RTX 3050 Laptop 3.3 GB: 1.75 GB of decoded ASTC, paged, 4 fps; RX 7700S: 2.5 -> 1.3 GB; 7900X iGPU: 2510 -> 1579 MB at the same GPU time | Grapnel `astc_bc_policy.h:8-19` |
| BC scratch (Grapnel) | Steam Deck OLED: median -139 MB, fps unchanged (24.34 vs 24.47) | Grapnel `docs/tested/2026-11-13-bc-scratch-p0lux-run01.md` |
| BC1 for opaque textures (Orbitals) | 660M: 230-285 MiB less at the same GPU time; GTX 1050 Ti 1080p: 17.6-18.3 -> 15.7 ms; image error 0.0039 -> 0.0063 | Orbitals `vk_tex_image.c:384-390` |
| BC7 (Orbitals) | RGBA8 copies had taken 2.3 GB of a 3.4 GB heap; offline BC7 (texpre) cost the render thread 3,088 vs 1,543 ms of uploads | Orbitals `vk_astc.c:318-319`, `vk_texpre.c` header |
| CPU ASTC (Recompia) | 1280x720 6x6 to RGBA8 in 4.92 ms, identical to astcenc | Recompia `docs/linux-port.md:176` |
| zfast | upstream: 60 fps on a Raspberry Pi 3 at 1080p | `crt_zfast.comp` header |
| Part 2, for reference | FSR 4 pipeline tuning 8.97 -> 4.04 ms (RX 6700 XT, 720p -> 1440p, Grapnel `vk_fsr4.cpp:177`); DLSS preset M 2.6-3.7 ms vs K 0.8 ms (RTX 5090, 1440p -> 4K, DKB `vk_dlss.c:612`, `docs/dkb-dlss.md:35`); DLSS first feature 2.3-2.6 s, later ~80 ms (DKB `vk_dlss.c:686-695`); XeSS 13.3 ms GPU vs native 15.1 (Arc B580, Grapnel `docs/tested/2026-11-14-xess-sr-*.md`); DKB frame generation at 46 fps on 165 Hz: 2x 94.5-95 shown/s (DKB `docs/dkb-framegen.md:40-45`); Grapnel present-ahead: frames had landed ~3 ms late before (`vk_framegen.cpp:934`) | |

Measured here (`b_gpu_post`, Apple M4, wall clock over 20 records less an empty submission; MoltenVK / KosmicKrisp; the
timestamps of both drivers read 0 for most passes, so wall clock):

| Pass | MoltenVK | KosmicKrisp |
|---|---|---|
| FSR 1 EASU 1080p -> 4K | 1.69 ms | 1.70 ms |
| FSR 1 EASU + RCAS 1080p -> 4K | 2.94 ms | 2.95 ms |
| Window filter linear / Catmull-Rom / Lanczos 2, sharpened, 1080p -> 4K | 1.38 / 3.33 / 5.11 ms | 1.47 / 3.72 / 5.33 ms |
| SMAA 4K (any preset) | 2.05 ms | 3.23 ms |
| CRT 1080p -> 4K, 480 lines: Lottes / Hyllian / zfast | 4.63 / 0.97 / 0.97 ms | 15.8 / 1.08 / 1.07 ms |
| Colour 1080p | 0.18 ms | 0.33 ms |
| HDR 4K: SDR lift / PsychoV35 / native | 0.70 / 1.31 / 0.69 ms | 1.30 / 1.49 / 1.29 ms |
| ASTC decode 2048x2048: 4x4 / 6x6 / 8x8 / 12x12 | 0.92 / 1.49 / 1.03 / 0.68 ms | 1.08 / 1.72 / 1.18 / 0.78 ms |
| BC1 / BC3 / BC7 encode 2048x2048 | 0.21 / 0.23 / 0.94 ms | 0.20 / 0.22 / 0.99 ms |

## What part 2 must add

The declarations are in `post.h` and return `CG_ERR_NOT_IMPLEMENTED` (create, latency, pacing) or pass validation
(`cg_post_validate` checks their shape now). Why each shape is what it is, from how the runtimes call them today:

- **Temporal upscalers** (`CG_PASS_FSR3`, `_FSR4`, `_DLSS`, `_XESS`; `CgUpscaleParams` + `CgFrame`). Both runtimes have
  one entry per frame taking colour, depth, motion and an output, with constants alongside: DKB
  `vk_X_record(cb, fence, in, out)` (`vk.h:652,705,720`, called only from `vk_exec_draw.c:5701-5702`), Grapnel's
  `TemporalEngine::prepare/evaluate(cmd, TemporalFrame)` (`vk_temporal.h:90-140`). What they disagree on became fields
  rather than code: depth convention (DKB FSR 3.1 forward, FSR 4 inverted and infinite; Grapnel FSR 3.1 inverted, FSR 4
  plain) -> `CG_FRAME_DEPTH_INVERTED`, `_INFINITE`; motion vectors at the display size (DKB) or render size (Grapnel)
  -> `CG_FRAME_MV_DISPLAY_SIZE` and `mv_scale`; HDR colour (Grapnel's `hdr()`) -> `CG_FRAME_HDR` in the desc;
  frame delta in ms (FSR 3.1's seconds converted inside); reactive/transparency masks (Grapnel only) optional images;
  camera near/far/fov and `view_from_clip` for FSR FI and DLSS-G. Context sizes and quality go in `CgPassDesc`
  (`max_input`, `max_output`, `quality`, `output_format`) because NGX, XeSS and FSR 4 make their context per size and
  quality; recreation is `cg_pass_resize`/re-create after the caller's fence, never a wait inside (DKB used fence-keyed
  graveyards, Grapnel `temporal_later`; both still have `vkDeviceWaitIdle` in frame generation resize and DLSS-G
  release). Jitter: DKB jitters its own draws (and must ask per draw), Grapnel's game patch jitters and is told the
  phase count -> `cg_jitter_phases` with the rule as data (DKB `ceil`, [16, 72]; Grapnel `round`, [8, 64]) and
  `cg_jitter_offset`, both implemented. The input preparation (DKB's per-engine prep passes, Grapnel's single
  normalisation into RGBA16F/R32F/RG16F) becomes one library prep pass, so each engine sees the same inputs.
- **Vendor runtimes**: `CgLibraryLoader` (FSR 4's `amd_fidelityfx_loader_vk.dll`/`amd_fidelityfx_upscaler_vk.so`, DKB's
  registry-located `_nvngx.dll` vs Grapnel's linked NGX SDK, `libxess.dll`); the extension/feature queries above, which
  part 2 fills from NGX's `NVSDK_NGX_VULKAN_GetFeatureDeviceExtensionRequirements` and XeSS's queries.
- **Frame generation** (`CG_PASS_FSR3_FI`, `_DLSS_FG`, `_FRAMEGEN`, `_LSFG`; `CgFramegenParams`): N outputs at positions
  `t` (DKB 2x-8x and auto, Grapnel's makers produce 1..3 frames at arbitrary t, LSFG snaps t to its chain), the
  previous frame kept by the pass (one history image from resize), HUD-less and UI images optional (DKB feeds FSR FI a
  HUD-less copy; Grapnel does not). Presentation stays with the runtime: `cg_pace_game_frame` is pure arithmetic over
  the caller's clock (DKB's `fg_pace.h` EMA 4-50 ms, 100 ms hitch rule, auto slots; Grapnel's present-ahead display
  thread uses its own timer), so DKB's present thread and Grapnel's display thread both call it.
- **Latency** (`CgLatency`): Anti-Lag 2 (`vkAntiLagUpdateAMD`, input stage after the game's present, present stage
  before the flip; Linux needs `ENABLE_LAYER_MESA_ANTI_LAG=1` before the instance, DKB `vk_device.c:106-117`) and
  Reflex (markers, sleep on a timeline semaphore, swapchain hooks). Generated frames carry no marker in either runtime,
  so markers take the game frame's id.
- Also: FSR 3.1's 17 FI passes and the FSR 3.1 upscaler's SPIR-V (FidelityFX SDK 1.1.4, MIT, ~800 KB in DKB
  `third_party/fidelityfx`) through `build_shaders.py`; the jitter/motion prep pass; DKB's and Orbitals' own optical
  flow interpolators (18% overlap: choose one).

## Migration

Line numbers at DKB `465a0f1` (dkb-ps5) and Grapnel `44047b8`. Each runtime makes one `CgPostContext` after its device
(with `cg_post_device_extensions`/`_features` applied at device creation), one `CgPass` per kind it offers, resizes
them on a swapchain or picture size change after its own fence wait, and calls `cg_pass_record` where the old function
was called.

**DKB** (`runtime/`):

| Delete | Call instead |
|---|---|
| `vk_fsr.c:1-309` (FSR 1, window filter, images, idle) and shaders `fsr_easu.comp`, `fsr_rcas.comp`, `win_scale.comp` (+ `_spv.h`, `win_scale_pq_spv.h`), `shaders/ffx/` | `vk_present.c:645`: `wf_plan` (kept, `window_filter.h`) picks `CG_PASS_FSR1` (`sharpness = (100 - s) / 50`, s = 0: -1) or `CG_PASS_SCALE` (`filter`, `s / 100`), output = the swapchain image's `to` rectangle; `CG_NOOP` = blit as before |
| `vk_smaa.c:1-306`, `shaders/smaa_*.comp`, `shaders/smaa/` | `vk_present.c:663`: `CG_PASS_SMAA` (`DKB_SMAA` -> preset); input and output must be different images: the scaled picture in an image of its own, or SMAA first on the game's image (then `CG_OPT_SMAA_DIRECT` reads it in place) |
| `vk_crt.c:1-326`, `shaders/crt_*.comp` | `vk_present.c:665`: `CG_PASS_CRT` (`DKB_CRT_FILTER`, `DKB_CRT_LINES`); `vk_crt_idle` (`:666`) becomes `cg_pass_resize(0x0)` if the memory matters |
| `vk_color.c:1-188`, `shaders/color_grade.comp` | `vk_present.c:637`: `CG_PASS_COLOR` (settings / 100) into an RGBA16F image of the runtime's; `CG_NOOP` = use the game's image |
| `vk_hdr.c:120-367` (present passes: images, pipelines, `vk_hdr_mid`, `vk_hdr_record`, `vk_hdr_ui_*`), `shaders/hdr_encode.frag`, `hdr_ui.frag`, `hdr_fullscreen.vert`; keep `:1-119` (settings, surface format, metadata, now with `cg_hdr_metadata`) and `:369-393` (`vk_hdr_to_srgb8`) | `vk_present.c:618,673,688,704`: `CG_PASS_HDR` with `CG_HDR_IN_SDR`, `CG_HDR_LIFT_MAX_CHANNEL`, knee 0.8 (`lift` 0: `CG_HDR_LIFT_NONE`), `CG_HDR_OUT_PQ`, the menu image as `io.ui` at `hdr_ui_nits` (one pass instead of encode + blended draw); native HDR (`DKB_HDR_NATIVE`) with `CG_HDR_IN_PQ` |
| `vk_astc.c:269-361` (pipelines), the dispatch and barrier parts of `vk_astc_record` (`:466-650`), `shaders/astc_decode.comp`, `bc1_encode.comp`, `bc3_encode.comp` | `cg_transcode_astc` / `cg_transcode_astc_to_bc` per region inside `vk_astc_record`'s chunk loop (`vk_texture.c:897`, `:1812`); keep chunking, timing (`:141-248`), `vk_astc_mode` and `astc_opaque.h` |
| releases `vk_present.c:841-847`, `vk_device.c:628` | `cg_pass_destroy`, `cg_transcoder_destroy`, `cg_post_context_destroy` |

**Grapnel** (`gpu/vk/`):

| Delete | Call instead |
|---|---|
| `vk_framegen.cpp:773-870` (`CrtState`, `init_crt`, `record_crt`), `crt_policy.h` (its `raster` is `cg_crt_raster`; `enabled` stays a rule of the runtime), `shaders/crt_*.comp` (+ `_spv.h`), `third_party/crt_shaders/` | `vk_framegen.cpp:1226`, `:1279`: `CG_PASS_CRT` (`opts.crt_filter` = `CgCrtFilter`, `opts.crt_lines` 0/1/2 = 240/480/720) |
| `vk_framegen.cpp:189-194` (`HdrState`), `:1290-1329` (`framegen_hdr`), `shaders/hdr_encode.comp` (+ `_spv.h`) | `vk_replay.cpp:5932-5933`: `CG_PASS_HDR` with `CG_HDR_IN_SDR` + `CG_HDR_LIFT_LUMINANCE`, knee 0.6 (Expanded) or `CG_HDR_IN_PQ` (Native), `hdr_white`, `hdr_peak`, `hdr_contrast / 100`, output its A2B10G10R10 image or the swapchain directly |
| (PsychoV35 stays an IR pass in the translator, `ir_opt/psychov35.h`; the HDR pass's `CG_HDR_TONEMAP_PSYCHOV35` is the same curve for a runtime whose game hands over scene-linear light) | |
| `vk_texture.cpp:850-1378` BC encode pipelines and dispatches (`bc_encode_into` `:1252`), `host_shaders/bc_encoder.comp`, `bc7_encoder.comp` | `cg_transcode_bc` at `vk_texture.cpp:1806/1808`, `:4082/4084`; the scratch layers, pitch and retry policy (`bc_levels.h`, `astc_bc_policy.h`) stay |
| ASTC decode `vk_texture.cpp:727-849` (Eden's `astc_decoder.comp`): not a drop-in | Eden's decoder reads the block-linear (swizzled) guest layout directly (`x_shift`, `tile_h`); ours takes linear blocks. Grapnel either deswizzles first (its `block_linear_unswizzle_2d.comp`, one more dispatch) and calls `cg_transcode_astc`, or keeps Eden's decoder; `test_bc_levels_gpu.py`'s byte-identity across settings is the gate |
| Grapnel's window scaler `fg_scale.comp` (Catmull-Rom/Lanczos/linear + RCAS-style sharpen) | `CG_PASS_SCALE` is DKB's adaptation of the same Hookshot pass; Grapnel's adds the ultrawide sides and the loading cover, which stay in Grapnel |

**Orbitals** (`runtime/gfx/`): `vk/device/vk_fsr.c:1-229` -> `CG_PASS_FSR1` at `nvn/host/gfx_present.c:685`;
`vk/tex/vk_astc.c` pipelines and `shaders/astc_decode.comp`, `bc7_encode.comp`, `bc1_encode.comp` -> the transcoder at
`vk_tex_upload.c:271,376`. Its HDR is a pass-through of the game's PQ with the menu composed (`vk_hdr_ui.c`):
`CG_PASS_HDR` with `CG_HDR_IN_PQ` and `io.ui`. **Recompia** (`runtime/src/gfx/extras/`): `fsr1_spatial.cpp`,
`smaa_scene.cpp` (on the HDR scene before tone mapping: give SMAA the FP16 scene), `output_pass.cpp` -> the same kinds;
not looked at line by line.

## Open points

- SMAA's work images are the input's size exactly (normalized addressing); every other pass takes maxima.
- The first SMAA record uploads its lookup textures: that command buffer must be submitted before later ones.
- `CG_OPT_HDR_PASSTHROUGH` saves nothing measurable on the M4; it is kept because it is Grapnel's path and costs nothing.
- Lottes on KosmicKrisp costs 3.4x MoltenVK (15.8 vs 4.6 ms at 4K): a KosmicKrisp compiler issue worth a look before
  Orbitals offers CRT on it.
- The BC encoders are DKB's and Orbitals' fast ones (bounding box, one-axis mode 6); the BC1 hard-edge PSNR (27.7 dB)
  is the price of that.
