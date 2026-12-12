# CradleKit graphics library

The graphics layer shared by the Switch static-recompilation runtimes: the game's NVN calls in, Vulkan out, on Windows,
Linux, macOS and PS5. It is built as its own library, `libcradlegfx.a`, next to the OS layer (`libcradlekit.a`), which
it uses and which never depends on it.

Work in progress. What exists today is listed per component below; everything else is still in the runtimes.

## Conventions

- Public headers are C (`include/cradlegfx/`), prefix `cg_`, so C and C++ runtimes call the same interface.
- The library is C++20 without exceptions or RTTI. Parts carried over from the runtimes may stay C. The exception is
  `shader/`, whose vendored translator throws: built with exceptions (its `build.txt`), it catches them in its entry points.
- No reference counting, virtual dispatch or allocation on the per-draw path.
- What differs per game is data the runtime hands over at start-up, never a compile-time constant.
- Every optimisation has a switch and a counter, so it can be measured on and off.

## Layout

| Path | What it is |
|---|---|
| `include/cradlegfx/` | The public interface |
| `<component>/` | One folder per component: its `*.c` / `*.cpp`, and per-target sources in `<component>/<target>/` |
| `tests/` | Game-free tests (`t_*`) and benchmarks (`b_*`), C or C++ |

| Component | What it is |
|---|---|
| `core/` | The graphics core: the recording format, the pass builder with byte-exact dependency tracking, the bindless table, programs and their background build, the memory layer, and the back ends below the formed pass stream (`vk/`); `include/cradlegfx/core.h`, `core/README.md` |
| `cap/` | NVN capture and replay: records a game's NVN calls and the memory they read, replays them into any renderer without the game, and compares the pictures (`cap/README.md`) |
| `driver/` | The driver kit: the PS5 RADV recipe and patches, the driver preset, the Vulkan trampolines, the display surface, the driver fault list (`driver/README.md`) |
| `shader/` | The shader translator: an NVN 2 stage (Ampere SM86 code) or an NVN 1 stage (Maxwell code) to SPIR-V and its reflection, with Eden's recompiler as Grapnel runs it, state independent, and its command line `tests/x_shader_tool` (`include/cradlegfx/shader.h`, `shader/README.md`). The one component built with C++ exceptions, caught inside it |
| `post/` | The post-process passes (FSR 1, the window filter, SMAA, CRT, colour, HDR encode; the vendor upscalers and frame generation declared) and the GPU texture transcoder (ASTC decode, BC1/BC3/BC7 encode): `include/cradlegfx/post.h`, `transcode.h`, `post/README.md` |

## Building

```sh
python3 tools/build.py --target darwin --lib gfx --run
```

builds the OS layer, then the graphics library and its tests, and runs them. Tests named `t_gpu_*` need a Vulkan device:
they open the system's loader at run time (on this Mac Homebrew's, with MoltenVK, KosmicKrisp and lavapipe; `VK_DRIVER_FILES`
picks one, `CG_TEST_VK_DEVICE` filters by name), run on every device it offers and skip, passing, where there is none. Vulkan's headers come from
`VULKAN_INC` (default: Homebrew's `vulkan-headers` keg), for every target.


### PS5 IMPORT development checks

On a Mac with a Vulkan ICD that supports host memory imports, run
`python3 tools/check_ps5_import.py` from the kit root. The check runs the
focused IMPORT, writer ledger and texture ownership cases in `t_core_vk`
and cross-builds the PS5 OS, graphics and HOS libraries. It keeps objects
whose compiler arguments and header dependencies are unchanged. The first
run builds the libraries in full.

Use `python3 tools/check_ps5_import.py --full` for the merge gate. This
rebuilds the libraries, runs all host graphics tests and cross-builds the
Linux and Windows OS, graphics and HOS libraries. Set `VK_DRIVER_FILES`
to select an explicit ICD if the system default lacks host memory imports.

`CG_VK_SKIP_VISIBLE_TEXEL_SORT=1` (default) uses the address order already
provided by the writable-texel table. Set it to `0` to use the comparison
sort. `CG_VK_TEXEL_ORDER_CHECK=1` also checks that the visibility filter
preserves address order.

`CG_VK_ADAPT_TEXEL_OVERLAPS=1` and `CG_VK_ADAPT_TEXEL_OWNERS=1` (defaults)
choose queries or a sweep independently for direct image spans and split
image runs. Set either to `0` to use a fixed sweep for that operation.
`CG_VK_SWEEP_OVERLAPS=0` or `CG_VK_SWEEP_OWNERS=0` takes precedence and
forces range queries. An owner query that exceeds its candidate budget falls
back to the sweep.
