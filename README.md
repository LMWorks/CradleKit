# CradleKit

**A shared runtime kit for running statically recompiled Nintendo Switch and Switch 2 games natively on Windows,
Linux, macOS and PS5.**

CradleKit has everything a static-recompilation port needs except the game:

- an AArch64-to-C lifter;
- a Horizon OS layer (kernel, services and NVN);
- a graphics core that translates NVN to Vulkan;
- host input and output;
- one portable platform layer underneath.

A port supplies its lift profile, its patch table and a short configuration. Everything else is shared, so a fix or
optimization made for one game helps every game built on the kit.

> [!NOTE]
> CradleKit is under active development. Interfaces change without notice, and each port pins the kit revision it
> builds against.
>
> The kit contains no game code or data. You need your own legally obtained copy of a game to build its port.

## Features

- **Lifter (`lift/`).**
  - Turns a game's ExeFS (an extracted folder or a `.nup` package) into one C function per guest function.
  - Guest addresses are host addresses.
  - Flags and hot registers live in C locals, and indirect branches use O(1) dispatch.
  - Code patches can be switched at run time.
  - FP/SIMD is lowered to portable C that builds for both x86-64 and arm64.
- **Horizon OS (`hos/`).**
  - The loader, kernel and SVCs, guest memory, IPC and system services, and NVN.
  - Covers both Switch generations. A game picks its generation at run time, not at build time.
- **Graphics (`gfx/`).**
  - Translates NVN to Vulkan, with a shader translator and a pipeline cache.
  - Supports memory mirroring for discrete GPUs and host-memory import for unified-memory GPUs.
  - Includes post-processing and frame capture.
- **Host I/O (`io/`).**
  - Window and Vulkan surface.
  - Controllers, including Switch 2 controllers with HD rumble.
  - Software keyboard.
  - The audio renderer with its mixer and effects.
  - Movie decoding, through FFmpeg, VideoToolbox, Media Foundation, Vulkan Video or the PS5 decoders.
- **Platform layer (`include/`, `src/`).**
  - A single C interface (`plat_*`) for threads, fibers, clocks, locks, files and virtual memory.
  - Guest memory has the same layout on every OS, so lifted code and captures are portable across OSes.

## Platform support

| Platform | Toolchain | Status |
|---|---|---|
| macOS (Apple silicon) | Apple clang; Vulkan through [KosmicKrisp](https://docs.mesa3d.org/drivers/kosmickrisp.html) or MoltenVK | Primary development host |
| Windows (x86-64) | `x86_64-w64-mingw32` cross build from macOS or Linux | Tested on NVIDIA and Intel GPUs |
| Linux (x86-64) | clang with a sysroot | Builds and runs the test suites |
| PS5 | LLVM for `x86_64-sie-ps5` with a RADV-based Mesa | In progress |

## Repository layout

| Path | Library | Contents |
|---|---|---|
| [`lift/`](lift/README.md) | Python package `cradlelift` | The lifter, plus the guest model (`lift/rt/`) that its output compiles against |
| [`hos/`](hos/README.md) | `libcradlehos.a` | The Horizon OS side: loader, kernel, services, NVN |
| [`gfx/`](gfx/README.md) | `libcradlegfx.a` | The graphics core, shader translator, post-processing and capture |
| [`io/`](io/README.md) | `libcradleio.a` | Window, input, keyboard, audio and media |
| `include/`, `src/` ([reference](docs/platform.md)) | `libcradlekit.a` | The platform layer, with one back end per OS |
| `tools/` | | Build and check scripts |
| `tests/` | | Game-free tests and benchmarks for the platform layer |

The libraries are layered. `libcradlekit.a` depends on nothing. `io` and `gfx` build on it. `hos` builds on all of
them and links with the lifter's guest model.

## Getting started

### Requirements

- Python 3.12 or later, with NumPy (required by the lifter).
- A C17/C++20 compiler (clang is recommended).
- Vulkan headers and a Vulkan driver.
- SDL3 (on Windows, Linux and macOS).
- Optional: ccache, and FFmpeg built by `io/media/deps/build_ffmpeg.sh`.

### Build and run the tests

```sh
python3 tools/build.py --target darwin --run              # platform layer: build and run the tests
python3 tools/build.py --target darwin --lib gfx --run    # one library: gfx, io or hos
python3 lift/tests/run.py                                 # lifter tests (from the repository root)
python3 tools/build.py --target win32 --tests             # cross-build for Windows
python3 tools/build.py --target ps5 --tests               # cross-build for PS5 (compiled, not linked)
```

### Building a game port

A port lives in its own repository and contains:

1. **A lift profile.** A `.toml` file (template: `lift/profiles/*.example.toml`) with the module build IDs, the patch
   table and the emit options.
2. **A game definition.** One `HosGame` (`hos/include/cradlehos/hos.h`) and one `PlatConfig` (`include/platform.h`).
   Game-specific defaults go in `HosGame.settings`.
3. **A build script.** It runs the lifter on the game's ExeFS and compiles the output with the kit libraries.
   `tools/cradle_build.py` provides the shared parts: Ninja rules, compile-job limits and ccache.

Check a profile against a game:

```sh
python3 -m cradlelift check --profile <profile.toml> --exefs <ExeFS folder or .nup>
```

## Configuration

Optimizations that measure as helpful are on by default. Each has a documented switch to turn it off.

Settings are resolved in this order, the first one found winning:

1. prefixed environment variables (`<PREFIX>_NAME`);
2. the command line;
3. player settings;
4. the settings file;
5. the game's `HosGame.settings`;
6. the kit default.

Each component's README lists its switches.

## Documentation

- [Platform layer](docs/platform.md): the memory model, write tracking, guest window layout and build parameters.
- [Lifter](lift/README.md): profiles, patch tables, engine rules and the equivalence check.
- [Horizon OS](hos/README.md): what a game provides, the kernel and service coverage.
- [Graphics](gfx/README.md) and [graphics core](gfx/core/README.md): memory modes, submission, residency and measurements.
- [Host I/O](io/README.md) and [media](io/media/README.md).
- [Contributor rules](AGENTS.md): what belongs in the kit and what belongs in a game, how switches work, and platform
  rules.

## Contributing

Read [`AGENTS.md`](AGENTS.md) before changing anything. In short:

- The kit holds general mechanisms with defaults that are right for every game. Game-specific tuning and hooks belong
  in the game's repository.
- Commits follow [Conventional Commits](https://www.conventionalcommits.org/), one finished topic per commit.
- Run the test suites for every platform your change touches.

## Acknowledgements

CradleKit builds on the work of many Switch recompilation and porting projects, including TotK Recomp, DKB Recomp,
Hookshot, PS5_Grapnel, PS5_Longshot, nxnative, MacNativeGames, LAS Recomp and Ryujinx. [`NOTICE.md`](NOTICE.md)
lists what came from each and under which licence.

## License

CradleKit is licensed under the [GNU General Public License v3.0 or later](LICENSE). Some vendored components keep
their own permissive licences, as listed in [`NOTICE.md`](NOTICE.md).
