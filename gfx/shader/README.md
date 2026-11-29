# gfx/shader: the shader translator

One translator for both NVN generations: a stage's control section and code area in, SPIR-V and its reflection out.
The interface is `include/cradlegfx/shader.h`. NVN 2 (Switch 2: Ampere SM86 machine code behind a 128-byte program
header, or bare compute code) goes through a native Ampere front end straight into Eden's IR; NVN 1 (Switch 1: Maxwell
code) through Eden's own Maxwell front end. Eden's passes and SPIR-V back end, as Grapnel carries them, do the rest.

| File | What it is |
|---|---|
| `cg_shader.cpp` | The C interface: the control section, the code as the front end reads it, the environment that answers the recompiler's questions, the translation of one stage, the keys |
| `cg_shader_reflect.cpp` | `CgShaderReflection` from Eden's `Shader::Info` and the SPIR-V's decorations; SHA-256 |
| `cg_shader_hooks.cpp` | Grapnel's game-specific IR work for Ocarina of Time as a hook table (`cg_shader_hooks_grapnel`) |
| `cg_shader_tool.cpp` | `cg_shader_tool_main`, the command line (`gfx/tests/x_shader_tool`) |
| `cg_shader_int.h` | What those files share |
| `eden/shader_recompiler/` | Eden's recompiler as Grapnel carries it, changes marked `(cradlekit)` |
| `eden/shader_recompiler/frontend/ampere/` | The native Ampere front end (CradleKit's): `decode.h` the instruction, `control_flow.cpp` the CFG, `translate/*.cpp` the instructions by family |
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

**Nothing partial is reported translated.** The control section's end past the code area, or the front end reading an
instruction past the control section's code length (`Env::ReadInstruction`) are `CG_SHADER_TRUNCATED`; an instruction
or form the front end does not know fails the stage (`CG_SHADER_TRANSLATE_FAILED`, the reason names opcode, address
and the 128 bits). `CG_SHADER_LOWER_FAILED` is no longer returned. Eden's soft assertions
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
specific came over as it is: the storage buffer tables, HMMA as cooperative matrices (`CgShaderHost.cooperative_matrix`),
the NaN guard (`CgShaderHost.nan_guard`).

**Stack.** The translation recurses as deep as a program's calls nest (each is inlined) and its control flow is
structured: give the translating threads a few MiB of stack (the tool's have 32 MiB; a 512 KiB thread overflowed on
Orbitals).

## NVN 1 stages (Switch 1)

The control section tells the generations apart: NVN 2's has its version, 0xc9, at +4. An NVN 1 section is 0x880 bytes
(SDK 10's 0x850, its own length at +0x20); its +0x700 and +0x704 give the program's constants (c1) and the code area's
end, from the area's start, and compute's workgroup and shared memory are at +0x748 and +0x754 (the layout nxnative's
`dm/gfx/tools/shader_split.py` reads from 185 NVN 1 games). The code area starts with a 0x30-byte code header
(0x12345678 graphics, 0x12345679 compute), then a graphics stage's 0x50-byte Maxwell program header, then the
instructions up to c1. A compute area as it is in GPU memory can come without the code header; either form gives the
same program. NVN 1 has no stage number: a compute stage is known by its code header, a graphics stage by its program
header's shader type.

Maxwell's instructions come three to a bundle behind a scheduling word, the bundles 32-byte aligned from the stream's
start, and Eden's decoder skips the word at each multiple of 32: the decoder sees a graphics area as it is (the stream
at 0x80) and a compute area from its first bundle. Texture handles are in c2 in every stage, compute included; storage
buffer addresses in c0 0x100..0x700 (Eden's NVN bias). Where an NVN 1 compute control section keeps the local memory
size is not known: the renderer gives it (`CgShaderStageInfo.local_memory`), and a stage that uses local memory without
it is refused instead of reading zeros.

Checked on hand-made stages (`tests/t_shader_api.c`) and on Raging Loop 1.0.0's 467 stages (nxnative's
`shader_split.py` output as `.ctl` + `.code` pairs): all translate, spirv-val clean; not yet drawn with.

## The native Ampere front end (`eden/shader_recompiler/frontend/ampere/`)

**Decoder.** An instruction is 128 bits (`decode.h`): opcode 0-11 (ALU families by the low 9 bits, the operand form in
9-11), guard 12-15, Rd 16, Ra 24, the second source by the form at 32 (register, uniform register, 32-bit immediate,
`c[bank][offset]`, or `cx[UR]` bindless), Rc 64, the modifiers above. Field positions and semantics are nxnative's
patched Ryujinx (`DecoderAmpere.cs`, `InstEmitAmpere*.cs`, MIT; after Mesa NAK's `sm70_encode.rs`), where it and Eden
agree the semantics are Eden's Maxwell ones (rounding and denormal controls, F2I's bounds, the texture forms); each file
names its sources. The lowering's empirical rules that still apply (bank 24 read as 17, the LDS and LDSM subgroup
barriers, a[0x5c], CSMTEST false) are kept, named so in the code.

**Control flow** (`control_flow.cpp`): Eden's Maxwell analysis restructured for 16-byte instructions, building the
same `Flow::CFG` the structured control flow pass takes (`Location::Raw`). BRA / EXIT / KILL take guard AND the
condition predicate (87-90); BSSY, BSYNC, BREAK, WARPSYNC, BMOV of a barrier, DEPBAR, YIELD and NOP are no flow per
thread; CALL is a function (inlined where called) unless no RET is reachable from its target, then a branch; RET in the
main program ends it; BRX / BRXU read their jump table from the c1 words an LDC / ULDC loaded, each table ending at the
next. A guarded run of instructions with the same guard is one conditional block. The block's code goes through
`Ampere::Translate` (`BuildASL`'s `BlockTranslator`).

**IR extensions** (marked `(cradlekit)`): uniform registers and predicates as their own variables (`frontend/ir/ureg.h`:
`IR::UReg` UR0-UR62/URZ, `IR::UPred` UP0-UP6/UPT; value types `UReg`, `UPred`; opcodes `GetUniformRegister`,
`SetUniformRegister`, `GetUniformPred`, `SetUniformPred`, which the SSA rewrite removes like GPRs); an `IR::Condition`
may test a uniform predicate and AND a second predicate (a guard and a branch's own condition); `IMul64`; `Select` of
F16. No GPRs are reserved and nothing is renamed: the lowering's extended registers and scratch are gone.

**Fixes in Eden found on the way** (they affected every front end): `IsGeneric` stopped at Generic31X; stream 0 needs
no geometry streams (passthrough geometry stages emitted nothing); a 2-, 4- or 16 Ki-word workgroup array took a push
constant's or constant buffer's `ArrayStride`; 1D and buffer image capabilities now follow the descriptors.

**Not done yet:** TXQ's sample count (no IR op), SUATOM.CAS / ATOMS.CAS, PRMT's byte modes, I2I.SAT, the BF16 and TF32
forms, IMMA, DADD / DMUL, MUFU.TANH, FCHK, a global F16x2 atomic that no storage buffer is found for; HMMA through
cooperative matrices needs the host's fragment order (`mma_order_*`, which `CgShaderHost` cannot give yet).

## Changes to the vendored code

Marked `(cradlekit)` in the files:
- `environment.h`, `ir_opt/texture_pass.cpp`: `Environment::asking_cbuf`, the handle's slot while a texture question
  is asked, so questions are keyed by slot, not by a bound handle's value.
- `compat/common/assert.h`: failed assertions noted per thread, `UNREACHABLE` throws.
- `frontend/maxwell/structured_control_flow.*`, `translate_program.*`, `control_flow.*`, `location.h`: the block
  translator as a parameter, an externally built CFG, raw locations, a block that sets its indirect branch variable
  itself; `environment.h`: `ConstantBuffer1Size`.
- The IR extensions and Eden fixes above.

## Differences from the runtimes' translators

- **Grapnel:** the same recompiler, a native front end instead of the lowering. Per stage instead of per program (each stage's bindings start at 0
  in set 0; Grapnel numbered a program's stages in one sequence), questions by slot instead of bound state, geometry
  and tessellation translated (Grapnel's glue dropped them), the DKB capture fixes above, its environment switches
  (`RX_VK_*`, `EDEN_NX2_*`) still read by the vendored code and part of the stamp. Not here: its mesh fallback for GPUs
  without mesh shaders (`RuntimeInfo::mesh_fallback`), the `noperspective` scaling across a vertex and fragment pair,
  `strip_float_controls`.
- **DKB:** Eglantine's lowering then Ryujinx's translator in a child process; here no lowering at all. DKB's `GfxShaderRes` fields are all in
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

The native front end; the lowering's run of the same inputs (fe9cedf) in brackets.

| Game (input) | Stages | Translated | Failed | spirv-val errors | Median / p99 / max per stage |
|---|---|---|---|---|---|
| Ocarina of Time (Grapnel's `HKSEED01` seed, 38,809 programs) | 42,856 | 42,856 (42,856) | 0 | 0 | 1.1 / 20 ms / 5.6 s (1.7 / 59 ms / 42 s) |
| Donkey Kong Bananza v458752 (`dkb_shader_census.py --nup`) | 19,825 | 19,824 (19,806), the 6 geometry stages too | 1: a compute RED.ADD.F16x2 on an address no storage buffer is found for (the back end has no global F16x2 atomic) | 0 | 1.0 / 6.6 ms / 0.12 s (2.1 / 28 ms / 0.8 s) |
| Orbitals v327680 (`iostore.py programs`) | 23,432 | 23,430 (20,715), both geometry stages | 2: TXQ of the sample count (no IR op); a bindless handle read from local memory (failed before too) | 0 | 1.3 / 28 ms / 1.0 s (2.4 / 47 ms / 2.3 s) |
| Raging Loop 1.0.0, NVN 1 (nxnative `shader_split.py`) | 467 (227 vertex, 225 fragment, 15 compute) | 467 | 0 | 0 | 0.16 / 1.3 ms / 1.4 ms |

Where both translate, the SPIR-V is 0.87x (OoT), 1.09x (DKB) and 1.05x (Orbitals) the lowering's in words (median per
stage 0.95 / 1.10 / 1.08); the largest differences are compute programs whose global accesses now bind their c0 storage
buffers directly where the lowered address fell back to the run-time search, and the flushes FMNMX.FTZ now does.
Without cooperative matrices (`--host nocoopmat`) the HMMA compute programs fail unless `EDEN_NX2_TENSOR=1` expands
them per lane. The per-stage reports are `--tsv` files; no game data is kept.

## Ground truth (`gfx/tests/t_gpu_ampere_orin.cpp`)

nxnative's 193 ops recorded on a Jetson Orin (`dm/gfx/tests/ampere_orin/`), packed by `gfx/tests/ampere_orin_pack.py`,
each translated as a compute stage (a prologue loads the row through the c0 storage buffer table into shared memory, the
op's EXITs branch to an epilogue that stores the outputs) and run on a Vulkan device, every output word compared bit for
bit (NaN against NaN equal unless raw bits; nxnative's approximate ops by ULP).

```sh
python3 gfx/tests/ampere_orin_pack.py <nxnative>/dm/gfx/tests/ampere_orin /Volumes/Working/tmp/cradlekit_orin.bin
CG_TEST_AMPERE_ORIN=/Volumes/Working/tmp/cradlekit_orin.bin CG_TEST_VK_DEVICE=RTX build/<target>/gfx/tests/t_gpu_ampere_orin
```

2026-11-29: RTX 4060 (Ada, rea-msi) 157 of 193 ops exact; lavapipe 120 (it flushes f32 denormals and has 4-lane
subgroups). The differences are listed in the test's output; the ops not translated are those above under "Not done".
