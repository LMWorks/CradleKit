# gfx/shader: the shader translator

One translator for the three runtimes' NVN 2 shaders: a stage's control section and code area (Ampere SM86 machine
code behind a 128-byte program header, or bare compute code) in, SPIR-V and its reflection out. The interface is
`include/cradlegfx/shader.h`; the work is Eden's shader recompiler as Grapnel runs it.

| File | What it is |
|---|---|
| `cg_shader.cpp` | The C interface: the control section, the capture and lowering of the Ampere code, the environment that answers the recompiler's questions, the translation of one stage, the keys |
| `cg_shader_reflect.cpp` | `CgShaderReflection` from Eden's `Shader::Info` and the SPIR-V's decorations; SHA-256 |
| `cg_shader_hooks.cpp` | Grapnel's game-specific IR work for Ocarina of Time as a hook table (`cg_shader_hooks_grapnel`) |
| `cg_shader_tool.cpp` | `cg_shader_tool_main`, the command line (`gfx/tests/x_shader_tool`) |
| `cg_shader_int.h` | What those files share |
| `eden/shader_recompiler/` | Eden's recompiler with Eglantine's Ampere lowering (`frontend/ampere/`), as Grapnel carries it, changes marked `(cradlekit)` |
| `sirit/` | sirit, the SPIR-V emitter, with Eden's mesh shader patch, as Grapnel carries it |
| `compat/` | Grapnel's stand-ins for the emulator's `common/`, fmt, boost and ankerl headers, so nothing else is needed |
| `build.txt` | How `tools/build.py` builds the vendored code: its folders, exceptions, no debug info |

Taken from Grapnel @ `44047b8` (`gpu/vk/eden`, `gpu/vk/sirit`, `gpu/vk/compat`, `gpu/compat`; `cg_shader*.cpp` after
`gpu/vk/vk_shader.cpp` and `vk_bank.cpp`). Licences: `NOTICE.md`.

## Design

**One stage, no draw state.** Grapnel translated a program (vertex and fragment together, one descriptor set) with
its questions answered from the bound NVN state, so a program's SPIR-V depended on what was bound at its first draw.
Here a stage is translated alone, and everything it depends on is an argument:

| Input | What | Default |
|---|---|---|
| `CgShaderCode` | the control section and the code area | |
| `CgShaderHost` | the device: 16-bit types, subgroup size and pinning, descriptor indexing, the vendor fixes (NaN guard, invariant position, fetch bounds...) | nothing optional, 32 lanes |
| `CgShaderStageInfo` | link and fixed-function inputs: vertex attribute types, colour target types, the previous stage's generics, alpha test, early tests, depth mode, geometry input topology, tessellation mode, point size, a task / mesh stage's partner control section and the primitive header | float, all written, none |
| `CgShaderAnswer[]` | answers to the questions about bound state the translation asked | below |

The key (`cg_shader_key`) is SHA-256 of the stage's bytes: the same for every runtime and every draw, as Orbitals'
`nvn2_program_key` is (Orbitals hashes the code up to its first null word; this one hashes up to the control
section's end, c1 included, which is what the translation reads). `cg_shader_stamp` is the translator's version, the host and
the translator's environment switches; `cg_shader_variant_key` hashes key, stamp, stage info and answers.

**The answers a renderer provides.** The recompiler asks the environment about state it cannot see in the code.
Each question names a constant buffer word, the slot; the translation lists every question it asked with the answer it
used (`CgShaderReflection.questions`), so a renderer checks them against the bound state at draw time:

| Question | Asked when | Default (the base variant) |
|---|---|---|
| `CG_SHADER_Q_TEXTURE_TYPE` (bank, offset of the handle) | a texture size query (TXQ) whose type no sample in the program fixes; a 2D sample that may be a rectangle; a 1D fetch that may be a texel buffer | 2D |
| `CG_SHADER_Q_TEXTURE_INTEGER` | a storage image or fetch whose result type depends on the bound format | float |
| `CG_SHADER_Q_TEXTURE_FORMAT` | only on a host without typeless storage image reads (never with this profile) | 0 |
| `CG_SHADER_Q_STORAGE_POINTER` (bank, offset of 8 bytes) | the storage buffer pass meets a global access through a constant buffer address | compute c0's uniform and storage buffer table entries, as the control section lays them out (+0xa9, +0xb1, +0xb2); nothing else (Grapnel asked the memory pools; its offline seed answered this way) |
| `CG_SHADER_Q_CBUF_WORD` | a jump table or bound outside c1 | 0 |

Draw-state inputs that are not questions are the stage info's: Grapnel's per-draw ones (vertex attribute types, colour
target types) become rewrites of the base SPIR-V in the next milestone, as Orbitals' `gfx_spirv_io.c` /
`gfx_spirv_img.c` do, or variants by key.

**Nothing partial is reported translated.** The control section's end past the code area, a capture that runs out of
code before the program's end and a lowering that then fails, or the Maxwell decoder reading past the lowered
program's last instruction (`Env::ReadInstruction`) are `CG_SHADER_TRUNCATED`. Eden's soft assertions
(`ASSERT`, `UNIMPLEMENTED_*`), which printed and carried on, are noted per thread (`compat/common/assert.h`) and fail the
stage; `UNREACHABLE` throws instead of being undefined behaviour.

**Exceptions** stay inside: Eden's recompiler and sirit throw (`Shader::Exception`, `std::runtime_error`); the
component is built with `-fexceptions` (RTTI stays off) and `cg_shader_translate` catches everything. The rest of the
library is unchanged.

**Hooks.** Game-specific IR work runs through `CgShaderHooks.ir`, after the IR is optimised and before the NaN guard
and SPIR-V. `cg_shader_hooks_grapnel` carries Grapnel's two for Ocarina of Time: PsychoV35 in the scene mapping
programs (the HDR tone mapper row) and the meshlet-cull override for listed task programs (`RX_VK_MESH_NOCULL`).
Grapnel's other per-program policies (the networks left out on AMD, `RX_VK_NETWORK_KEEP`; the Deku web 128-bit load
inlining on NVIDIA; `RX_VK_REJECT_*`, `RX_VK_LOWER_SKIP`) are the runtime's to apply around the call. What is not game
specific came over as it is: the 249-GPR programs (the lowering's extended registers), the storage buffer tables, HMMA
as cooperative matrices (`CgShaderHost.cooperative_matrix`), the NaN guard (`CgShaderHost.nan_guard`).

## Changes to the vendored code

Marked `(cradlekit)` in the files:
- `environment.h`, `ir_opt/texture_pass.cpp`: `Environment::asking_cbuf`, the handle's slot while a texture question
  is asked, so questions are keyed by slot, not by a bound handle's value.
- `compat/common/assert.h`: failed assertions noted per thread, `UNREACHABLE` throws.
- `frontend/ampere/program_capture.h`, `lower_to_maxwell.h`: DKB Recomp's two capture fixes and its BRA fix: bit 32 of
  BRA is `.U`, not part of the offset; an EXIT ends the program only when both of its predicates are true.

## Differences from the runtimes' translators

- **Grapnel:** the same recompiler and lowering. Per stage instead of per program (each stage's bindings start at 0
  in set 0; Grapnel numbered a program's stages in one sequence), questions by slot instead of bound state, geometry
  and tessellation translated (Grapnel's glue dropped them), the DKB capture fixes above, its environment switches
  (`RX_VK_*`, `EDEN_NX2_*`) still read by the vendored code and part of the stamp. Not here: its mesh fallback for GPUs
  without mesh shaders (`RuntimeInfo::mesh_fallback`), the `noperspective` scaling across a vertex and fragment pair,
  `strip_float_controls`.
- **DKB:** Eglantine's lowering then Ryujinx's translator in a child process. The lowering here is Grapnel's (3,636 lines
  against DKB's 2,661: HMMA, extended registers, ISBE task / mesh, more forms); DKB's own lowering additions (LDC
  widths, S2R 19, 64-bit register pairs, F2F constant form, I2F uniform and byte forms, the TXD component mask) are not
  ported: the coverage run shows which of its stages need them. DKB's `GfxShaderRes` fields are all in
  `CgShaderResource` (binding, slot as bank + offset, type, format, flags, count, separate handles as `SECONDARY`).
- **Orbitals:** its own Python SM86 → GLSL → SPIR-V translator. Its key and state-independent cache are the model
  here; its reflection (`.res.json`: cbufs, sbufs with their c-bank address, textures with handle and second handle,
  images, queried types) maps to `CgShaderResource` and `questions`.

## Usage of the tool

```sh
python3 tools/build.py --target darwin --lib gfx --tests
build/darwin/gfx/tests/x_shader_tool --validate spirv-val --tsv out.tsv <seed pack or folder>...
```

Inputs: DKB's `seed-nvn2.bin` (`tools/dkb_shader_census.py --nup`), Grapnel's `HKSEED01` seed
(`nx2/shader_census.py`), a folder of `<key>.ctl` + `<key>.code` (Orbitals' `tools/shaders/iostore.py programs`, the
runtimes' dumps) or of `<key>.bin`. Options are in `cg_shader_tool.cpp`'s header. Validation runs `spirv-val
--target-env vulkan1.3 --uniform-buffer-standard-layout` (Eden's uniform buffers are word arrays, which need
Vulkan 1.2's `uniformBufferStandardLayout`).

## Coverage (2026-11-29, M4, `--host default`, 10 threads, spirv-val on every output)

| Game (input) | Stages | Translated | Failed | spirv-val errors | Median / p99 / max per stage |
|---|---|---|---|---|---|
| Ocarina of Time (Grapnel's `HKSEED01` seed, 38,809 programs) | 42,856 | 42,856 | 0 | 0 | 1.7 / 59 ms / 42 s |
| Donkey Kong Bananza v458752 (`dkb_shader_census.py --nup`) | 19,825 | 19,806 | 19 (lowering: 6 geometry 0x34e, 6 compute TLD 0xb66, 5 vertex F2I 0x305, 2 RED 0x98e) | 0 | 2.1 / 28 ms / 0.8 s |
| Orbitals v327680 (`iostore.py programs`) | 23,432 | 20,715 | 2,717 (lowering: SULD/SUST formatted, SUATOM, LDG modes, opcodes 0xf6c and 0x364, LEA carry...) | 0 | 2.4 / 47 ms / 2.3 s |

Without cooperative matrices (`--host nocoopmat`) OoT's 71 HMMA compute programs fail unless `EDEN_NX2_TENSOR=1`
expands them. The per-stage reports are `--tsv` files; no game data is kept.
