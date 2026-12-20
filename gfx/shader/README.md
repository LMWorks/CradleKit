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
| `cg_shader_mma.cpp` | The cooperative matrix order probe (`cg_shader_mma_probe*`): where the host's matrices hold HMMA's fragment elements |
| `cg_shader_int.h` | What those files share |
| `eden/shader_recompiler/` | Eden's recompiler as Grapnel carries it, changes marked `(cradlekit)` |
| `eden/shader_recompiler/frontend/ampere/` | The native Ampere front end (CradleKit's): `decode.h` the instruction, `control_flow.cpp` the CFG, `translate/*.cpp` the instructions by family |
| `sirit/` | sirit, the SPIR-V emitter, with Eden's mesh shader patch, as Grapnel carries it |
| `compat/` | Grapnel's stand-ins for the emulator's `common/`, fmt, boost and ankerl headers, so nothing else is needed |
| `build.txt` | How `tools/build.py` builds the vendored code: its folders, exceptions, no debug info |

Taken from Grapnel @ `44047b8` (`gpu/vk/eden`, `gpu/vk/sirit`, `gpu/vk/compat`, `gpu/compat`; `cg_shader*.cpp` after
`gpu/vk/vk_shader.cpp` and `vk_bank.cpp`). Licences: `NOTICE.md`.

## Translation bank compatibility

The target profile records the whole `CgShaderHost`. The disk key uses the subset that can affect the stage's shared
SPIR-V and reflection. Loading an entry removes declarations the target's direct translation would omit. A stage
with matching body and interface inputs can therefore share an entry across drivers, even when their complete
target profiles differ. The shader and pipeline caches made by the Vulkan driver have separate compatibility rules.

| Host fields | Where the differences are handled |
|---|---|
| `position_invariant` | Load-time rewrite. Only the Invariant decoration on the position output changes. |
| `no_denorm_flush32`, `no_denorm_preserve32`, `no_signed_zero16`, `no_signed_zero32` | Load-time rewrite. Remove the unsupported width's execution mode and remove its capability only when no remaining mode uses it. The translator's explicit FTZ operations stay in the body. |
| `subgroup_size`, `pinned_stages` | Keyed by effective stage width. The long path emits different shuffle and vote algorithms, including width-dependent unrolling. A specialization constant alone cannot switch the paths. |
| `nan_guard`, `broken_fragment_shuffle` | Keyed only for fragments. The guard changes the IR and the shuffle workaround changes instructions. |
| `no_geometry_stages` | Keyed only for geometry. Its native, compute and draw forms have different interfaces and reflection. Vertex emulation remains in the stage options. |
| `storage_alignment` | Keyed. Some emitter masks could use specialization constants, but the storage lowering pass also uses alignment to build the address expression. |
| `fetch_bounds`, `fetch_bounds_buffers`, `gather_subpixel_offset`, `min_gather_offset`, `max_gather_offset` | Keyed. They affect bounds checks and the choice between native image operands and coordinate arithmetic. Literal-only cases can be specialized if the surrounding lowering is the same. |
| `fused_fma`, `host_rounding`, `nan_bits`, `global_table_loop` | Keyed. These select alternative arithmetic or control flow. Sharing the selection would require emitting and validating both paths. |
| `spirv_version` | Keyed. It affects the module version and which encodings or interface declarations the emitter can use. |
| `float16`, `float64`, `int8`, `int16`, `float32_atomic_add`, `fragment_barycentric`, `shared_int64_atomics`, `image_int64_atomics` | Keyed. Native and fallback operations can have different types, declarations and capabilities. Specialization cannot make unsupported capabilities valid. |
| `storage_image_nonuniform`, `uniform_texel_nonuniform`, `storage_texel_nonuniform`, `handle_tables`, `texture_pools`, `max_storage_buffers` | Keyed. Descriptor declarations, indexing, binding counts and reflection depend on them. A shared layout would need an interface and binding redesign. |
| `cooperative_matrix`, `mma_order_given`, `mma_order_a`, `mma_order_b`, `mma_order_c` | Keyed. Native and expanded matrix paths use different instructions, capabilities and fragment ordering. |
| `pad_` | Excluded from both keys and profiles. It has no translation meaning. |

The Vulkan configuration uses Invariant and explicit fetch bounds on non-NVIDIA drivers, selects the NaN guard for
Metal drivers such as KosmicKrisp, and queries float controls, descriptor limits and optional features from the
selected device. For example, missing float modes on KosmicKrisp can now be handled at load time. Its fragment
guard and gather limits can still require another translation. RADV uses the non-NVIDIA position and fetch policy
and its own queried capabilities. The backend does not pick a bank entry based on the vendor or operating system name.

## Design

**One stage, no draw state.** Grapnel translated a program (vertex and fragment together, one descriptor set) with
its questions answered from the bound NVN state, so a program's SPIR-V depended on what was bound at its first draw.
Here a stage is translated alone, and everything it depends on is an argument:

| Input | What | Default |
|---|---|---|
| `CgShaderCode` | the control section and the code area | |
| `CgShaderHost` | the device: 16-bit and 64-bit types, subgroup size and pinning, descriptor indexing, cooperative matrices and their element order (`mma_order_*`, which `cg_shader_mma_probe` measures), the vendor fixes (NaN guard, invariant position, fetch bounds...) | nothing optional, 32 lanes |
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
| `CG_SHADER_Q_TEXEL_TYPE` | numeric class of a sampled buffer at a direct bank word (float, signed or unsigned) | pooled: runtime class tag; non-pooled: float |
| `CG_SHADER_Q_TEXTURE_INTEGER` | a storage image or fetch whose result type depends on the bound format | float |
| `CG_SHADER_Q_TEXTURE_FORMAT` | only on a host without typeless storage image reads (never with this profile) | 0 |
| `CG_SHADER_Q_STORAGE_POINTER` (bank, offset of 8 bytes) | the storage buffer pass meets a global access through a constant buffer address | compute c0's uniform and storage buffer table entries, as the control section lays them out (+0xa9..+0xb0, +0xb1, +0xb2; `cradlegfx/nvn2_layout.h`); nothing else (Grapnel asked the memory pools; its offline seed answered this way) |
| `CG_SHADER_Q_CBUF_WORD` | a jump table or bound outside c1 | 0 |

Draw-state inputs that are not questions are the stage info's: fragment integer colour target types are derived from
the base float SPIR-V by `cg_shader_int_outputs` (`CG_SHADER_NO_INT_REWRITE=1` disables the rewrite in the core and
forces full retranslation); vertex attribute types and image types remain for a later milestone.

**Nothing partial is reported translated.** The control section's end past the code area, or the front end reading an
instruction past the control section's code length (`Env::ReadInstruction`) are `CG_SHADER_TRUNCATED`; an instruction
or form the front end does not know fails the stage (`CG_SHADER_TRANSLATE_FAILED`, the reason names opcode, address
and the 128 bits). `CG_SHADER_LOWER_FAILED` is no longer returned. Eden's soft assertions
(`ASSERT`, `UNIMPLEMENTED_*`), which printed and carried on, are noted per thread (`compat/common/assert.h`) and fail the
stage; `UNREACHABLE` throws instead of being undefined behaviour.

**Exceptions** stay inside: Eden's recompiler and sirit throw (`Shader::Exception`, `std::runtime_error`); the
component is built with `-fexceptions` (RTTI stays off) and `cg_shader_translate` catches everything. The rest of the
library is unchanged.

Pooled sampled texel buffers use the runtime class tag at binding 17. `CG_SHADER_TEXEL_SPECIALIZE=1` enables
an off-by-default optimization that specializes bindings whose numeric type can be resolved from a known constant-bank
value. Other bindings use the runtime class tag.

**Hooks.** Game-specific IR work runs through `CgShaderHooks.ir`, after the IR is optimised and before the NaN guard
and SPIR-V. `cg_shader_hooks_grapnel` carries Grapnel's two for Ocarina of Time: PsychoV35 in the scene mapping
programs (the HDR tone mapper row) and the meshlet-cull override for listed task programs (`RX_VK_MESH_NOCULL`).
Grapnel's other per-program policies (the networks left out on AMD, `RX_VK_NETWORK_KEEP`; the Deku web 128-bit load
inlining on NVIDIA; `RX_VK_REJECT_*`, `RX_VK_LOWER_SKIP`) are the runtime's to apply around the call. What is not game
specific came over as it is: the storage buffer tables, HMMA as cooperative matrices (`CgShaderHost.cooperative_matrix`),
the NaN guard (`CgShaderHost.nan_guard`, on every float target or, with `CgShaderStageInfo.nan_guard_masked`, on
the targets `nan_guard_targets` names).

**Stack.** The translation recurses as deep as a program's calls nest (each is inlined) and its control flow is
structured: give the translating threads at least 2 MiB of stack (`shader.h`). Every stage of the four sets below
translated with 1 MiB (`x_shader_tool --stack 1`, also 2, 4 and 8; the tool's default is 32); a 512 KiB thread had
overflowed on Orbitals. The recursion is Eden's (the structured control flow pass); it was left as it is.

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
it is refused instead of reading zeros. Known gap: an NVN 2 stage that reads or writes shared memory (LDS / STS) while
its control section declares none (0x64 zero) fails in the back end (Sirit asserts on `EmitLoadSharedU32` with no shared
variable) instead of being refused; the games' stages declare it, a hand-made test once did not.

Checked on hand-made stages (`tests/t_shader_api.c`) and on Raging Loop 1.0.0's 467 stages (nxnative's
`shader_split.py` output as `.ctl` + `.code` pairs): all translate, spirv-val clean; not yet drawn with.

## The native Ampere front end (`eden/shader_recompiler/frontend/ampere/`)

**Decoder.** An instruction is 128 bits (`decode.h`): opcode 0-11 (ALU families by the low 9 bits, the operand form in
9-11), guard 12-15, Rd 16, Ra 24, the second source by the form at 32 (register, uniform register, 32-bit immediate,
`c[bank][offset]`, or `cx[UR]` bindless: the pair a handle in the hardware's layout, address >> 4 in bits 0-44 and size
>> 4 above, when a bit at 45 or above is set, else a plain address), Rc 64, the modifiers above. Field positions and semantics are nxnative's
patched Ryujinx (`DecoderAmpere.cs`, `InstEmitAmpere*.cs`, MIT; after Mesa NAK's `sm70_encode.rs`), where it and Eden
agree the semantics are Eden's Maxwell ones (rounding and denormal controls, F2I's bounds, the texture forms); each file
names its sources. The lowering's empirical rules that still apply (bank 24 read as 17, the LDS and LDSM subgroup
barriers, a[0x5c], CSMTEST false) are kept, named so in the code. Banks 24 to 29 are the push blocks 0 to 5, all in
bank 17 at 0x100 apart: 24 the graphics stages' push constants, 25 + i graphics stage i's buffer entries (vertex 0,
hull or mesh 1, domain 2, geometry 3, pixel 4; nxnative shaders.md "NVN2 graphics stages' buffer banks").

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
F16; `FPTanh` (GLSL's Tanh, sirit's `OpTanh`); `ImageQuerySamples` (`OpImageQuerySamples` on a multisampled
descriptor, 1 on any other); `SharedAtomicCompareExchange32` and `ImageAtomicCompareExchange32`
(`OpAtomicCompareExchange`); `GetAttributeAtOffset` (GLSL's InterpolateAtOffset) and `GetOutputAttribute` (a
tessellation control program's own output of a vertex). The opcode tables are sized from `opcodes.inc`. No GPRs are reserved and nothing is
renamed: the lowering's extended registers, scratch and its pseudo-instructions in the Maxwell decoder are gone.

**Passes and back end** (marked `(cradlekit)`): constant propagation folds shifts of immediates (a local memory word's
index from a constant address); the texture pass first forwards a local memory word written once at a constant word
to the reads it dominates (`ForwardLocalStores`: a handle parked in local memory is tracked to its constant buffer
words); a global RED / ATOM of a half pair (add, min, max) that no storage buffer is found for runs a compare-exchange
loop on the 32-bit word through the run-time buffer search, as the f32 add's fallback does.

**Fixes in Eden found on the way** (they affected every front end): `IsGeneric` stopped at Generic31X; stream 0 needs
no geometry streams (passthrough geometry stages emitted nothing); a 2-, 4- or 16 Ki-word workgroup array took a push
constant's or constant buffer's `ArrayStride`; 1D and buffer image capabilities now follow the descriptors.

**The instructions taken on after the first version** (each file names its sources): MUFU.TANH (the host's tanh, x
itself below 2^-12, as the console), MUFU's .F16 results as the float result rounded toward zero, 2^16 and above
infinite, FCHK (the fast path for exponent fields 2 <= eb <= 251, ea >= 25, -124 <= ea - eb <= 126) and CALL.ABS into the CUDA driver's precise div / rcp / sqrt slow
paths (told apart by the FCHK, MUFU.RSQ or MUFU.RCP of its convergence region; results correctly rounded by an exact
comparison of the midpoints in double precision), I2I.SAT, PLOP3 of register signs (0x21f), every PRMT mode,
HMNMX2 .NAN / .XORSIGN and its order on the bits, the BF16 half-pair forms (one rounding of the exact result), DADD /
DMUL / DFMA / DSETP / FRND.F64 / F2F.F64 (0x110; directed roundings stepped as the single forms; NaN operands as the
Orin's), HMMA .BF16 / .TF32, IMMA (8-bit, per lane), ATOMS.CAS / .CAST and its uniform-register form (0x98c),
SUATOM.CAS, TXQ's type query. HMMA is computed per lane as the tensor core sums (each block of 8 products, 4 for tf32,
with the accumulator: the terms truncated toward zero to 2^(e - 24), e the largest of the products' exponents before
normalisation and the accumulator's, summed exactly, rounded once: a half to nearest, a float toward zero); with
cooperative matrices only HMMA.16816.F16 in compute stages, placed by the host's
`mma_order_*`. F2F.F16.F32 / F2FP's directed roundings are done on the bits (NVIDIA's compiler removed the half read
back the step was decided by), FMUL / FFMA's by the product's exact error (a fused Fma, or Dekker's product), an
overflow to the largest float where the rounding says so, and RZ as
FFMA's addend adds nothing (-0 kept).

**Measured on an RTX 4060 (Ada, sm_89) with CUDA** (mma.sync, the PTX approximations and div.rn compiled by nvrtc,
run through the driver API; scratch probes, not kept): Ada's HMMA (f32 accumulator, f16 / bf16 / tf32 sources) and
MUFU (EX2, LG2, RCP, RSQ, SQRT, SIN, COS, TANH, EX2.F16, TANH.F16) gave the Orin's results on every recorded row, so
Ada stood in for the Orin where the recordings do not reach. The HMMA rule above came from single-product probes on
Ada and gives every recorded Orin word; the .F16 rule from all 65,536 halves on Ada (agreeing with the Orin's 2,048
recorded lanes); FCHK's from every pair of exponent fields on Ada, read from div.rn's cubin with the fast path's
result replaced by a marker: it rests on Ada alone (the Orin recordings cannot show FCHK's predicate; their div.rn
rows agree).

**Not done:** the console's own approximations (MUFU's SIN / COS / EX2 / LG2 / RCP / RSQ / TANH) are the host's within
a few ULP, not bit for bit (NVIDIA's Vulkan gives MUFU's own for EX2 / LG2 / RCP / RSQ / SQRT, not for SIN / COS /
TANH); a host without double precision (`CgShaderHost.float64`) refuses the double arithmetic and the CUDA slow
paths with a reason, where the conversions from and to doubles take Eden's lossy `LowerFp64ToFp32`.

**Against the whole encoding space** (`gfx/tests/ampere_opcode_table.py`, its output `ampere_opcode_table.tsv`;
2026-11-30). CUDA 12.8's nvdisasm (`-b SM87`) was given generated encodings of every 12-bit opcode and mutations of
the valid ones (generated only: no game's code) until no round found more; 548 opcodes have valid encodings
(141,113 found), 522 of them with a name (159 mnemonics), 26 that nvdisasm accepts and prints no text for. Each valid encoding was then translated on its own
(`x_ampere_each`: a compute program of a NOP, the instruction, EXIT). The table keeps per opcode the mnemonics and
modifiers nvdisasm gave and the translator's counts and reasons, no text of NVIDIA's. Encodings nvdisasm prints
with an invalid sub-field (`INVALIDn`, `???n`) or with no text at all are counted apart: no compiler writes them.
Opcode 0x9a2, which Ryujinx's `DecoderAmpere.cs` lists as a store, has no valid SM87 encoding (20,104 candidates from
the store patterns all rejected): not an instruction of this GPU.

Taken on from the table (each with its source in the code): AL2P; the other forms of P2R / R2P (a constant or uniform
mask), UR2UP, UP2UR with a merge source, PLOP3 / UPLOP3 of signs (0x21d / 0x21e and the uniform 0x29d-0x29f),
UIADD3.64, UBMSK; IMAD's ignored 81-83, IMAD.WIDE / IMAD.HI with a negated C pair (two's complement, with .X the
bitwise not), FLO's predicate (a bit was found), VABSDIFF's predicate (the carry of the addition) and VABSDIFF4 (the
bytes' differences, with .ACC summed onto C), IDP's negated C, I2I's other forms, SGXT of a width known zero;
MUFU's operation field (74-77; 78-79 nothing), F2I from an immediate or constant double, I2F from 64 bits to a half,
F2F.BF16.F32, F2FP.SATFINITE (and .MERGE_C's half converted as PACK_AB's); HADD2 / HMUL2 without BF16 (bit 85 is
HFMA2's and HMNMX2's only); the texture residency predicate (TEX, TLD, TLD4, TXD: Eden's sparse forms), TEX's LOD
clamp (modes 4 and 5, the clamp in the array word's high half as NAK has it), TXD without a scalar form (its bit 60 is
nothing); the surface instructions' fault predicates (SULD: residency, SUATOM: false); ATOMS.EXCH.64; the remaining
no-op forms (WARPSYNC of a register, constant or uniform mask; BMOV.32 of a convergence barrier; NANOSLEEP; CCTL,
CCTLL, CCTLT; PMTRIG). FLO's, VABSDIFF's, IMAD's, IDP's and F2FP.SATFINITE's definitions are CUDA probes on Ada (the
instruction patched in an sm_89 kernel, against a model), checked by `ampere_extra_pack.py`'s rows: they rest on Ada
alone (no Orin recording has them). A program starting with a guarded instruction or a KILL is now refused with a
reason (it had aborted in the SPIR-V back end); an HMMA whose register tuples pass R254 too (it had taken minutes).

**With the host's optional features** (`cradlekit-shader 8`; `CgShaderHost.fragment_barycentric`,
`shared_int64_atomics`, `image_int64_atomics`, 0 refusing with a reason): LDTRAM (a generic as vertex 0 and 1 (.AB)
or 2 (.C) of the triangle wrote it, nxnative's Ryujinx's and NAK's reading: a vec4[3] PerVertexKHR input; a generic
the program also interpolates is refused; new IR `GetPerVertexAttribute`; translated and spirv-val'd in
`t_shader_api`, no GPU test: the test harnesses have no graphics pipeline); ATOMS.CAS.64 / .CAST.64 (.SPIN as .CAST) on
the 64-bit view an explicit workgroup layout gives the programs that need it, and SUATOM / SURED .64 on R64UI images
(`CG_SHADER_FMT_R64_UINT`; U64 ADD, MIN, MAX, AND, OR, XOR, EXCH, S64 MIN and MAX, SUATOM.CAS.64), with .BA's byte x.
CUDA probes on Ada fixed what exists: ptxas writes every 64-bit shared atomic as a loop of ATOMS.CAST.SPIN.64 and
ATOMS.CAS.64, and ATOMS.ADD / MIN / MAX / AND / OR / XOR .64 are illegal instructions there (refused); sured.b .u64 /
.s64 patched to each operation and to SUATOM on a CUDA surface gave the model of every legal one (INC / DEC .64 and
the other S64 operations illegal). `t_gpu_ampere_orin` runs them through Vulkan on a device with the features (the
RTX 4060: all 12 ops exact; `CG_TEST_NO_SHARED_INT64` / `CG_TEST_NO_IMAGE_INT64` show the refusals).

**The second round** (`cradlekit-shader 7`) took on the remaining forms NVN 2 programs can reach. CUDA probes on Ada
(the instruction patched into an sm_89 kernel, every valid variant against a model; `ampere_extra_pack.py` checks the
translations on the GPU, all of them exact; they rest on Ada alone): I2IP (every size, .SAT / no saturation /
.SATRELU, C's part), F2IP's forms (U8 / S8, .RELU, .NTZ, nearest even or toward zero, C's high half; a NaN is 0x80
without .NTZ), HFMA2.BF16_V2 .H0_NH1, HMNMX2.FTZ (a subnormal lane its sign's zero), MUFU.F16 and F2I.F16 of an
immediate (the immediate's low half), LDC .IL (Ra plus the offset across the banks) and .IS / .ISL (Ra's high half
added to the bank, 0 past 64 KiB; Eden's Maxwell .IS was the linear form). From nvdisasm's fields, NAK's sources and
hand tests (`t_shader_api`: translated, spirv-val clean; no GPU can run them here): IPA at an offset (0x326 / 0x926 /
0xb26: x and y signed 4.12 in B; GLSL's InterpolateAtOffset, the fragment's 1/w moved along its derivatives; new IR
`GetAttributeAtOffset`), ALD.O in a tessellation control program (its outputs of a vertex; new IR
`GetOutputAttribute`), ALD / AST at a uniform register's address (0x521 / 0x522), PIXLD's CENTROID_OFFSET (0: the
centre, exact for a pixel covered whole) and INNER_COVERAGE (as COVMASK, without conservative rasterisation), the
surface instructions' uniform register handles (0xf9x, read as the bound forms), SUST masks with gaps (the texel read
and written back), the image and global-fallback wrapping INC / DEC as compare-exchange loops inline (an IR block such a
loop splits records the label it ends in for the phis: `EmitContext::block_exit_labels`). A graphics program whose
first instruction is guarded or a KILL is entered through a NOP in its header's last word: the first round's refusal
had failed 55 of the games' pixel programs (1 OoT, 3 DKB, 51 Orbitals), all translated again.

Of the 522 named opcodes the translator now takes every valid form of 355 and some of 67 (422; 410 after the first
round); by encodings 79,469 taken, 12,012 refused. Still refused, with the reason none can be taken:
- TEX / TLD4 .SCR with more than four sources: NVIDIA's compiler writes .SCR only up to four (CUDA's texture objects
  and ptxas's independent-mode textures on Ada; none in the three NVN 2 games' 86,113 stages), so no program shows how more
  would be split (the enumeration's ones are bit-flip mutations; the first round's note that Orbitals has them was
  wrong).
- The texture .B forms with a constant handle (0xb62, 0xb65, 0xb68, 0xb6b, 0xb6e, 0xb71), the surface forms 0x79x
  (three immediates) and SUQUERY (whose only query is COMP_STATUS; ptxas answers suq with TXQ): ptxas writes none of
  them for any texture or surface PTX tried and no game has them, so their operands' meaning is unknown.
- TXQ's TEX_HEADER_SAMPLER_POS (2): no GLSL or SPIR-V query of a texture's sample positions, and nothing writes it to
  learn its result's layout.
- HFMA2.BF16_V2 .F32: Ada's results fit no lane model tried (the low half often C's); .BF16_V2.FTZ, HMNMX2 .F32 and
  .BF16_V2.FTZ, unsigned I2IP / F2IP .RELU and F2IP's roundings 1 and 2 are illegal instructions on Ada.
- PIXLD's mode 0 and its predicate, IPA's predicate, the special registers nvdisasm has no name for: no meaning known.
- BAR with a barrier id or count in a register, .ARV, .RED, .SCAN: named barriers and __syncthreads_count, which
  SPIR-V has no form for (listed with the CUDA-only ones below).

Refused as CUDA-only (no graphics or compute API of NVN 2 reaches them; for a later decision): LDGSTS, LDGDEPBAR,
ARRIVES (asynchronous copies to shared memory); BMMA, DMMA, IMMA's other shapes, HMMA's other sizes, LDSM / MOVM's
other modes (tensor core forms beyond those taken); LD / ST / ATOM on generic addresses and QSPC; CALL through a
register or a constant and CALL.REL / .ABS .NOINC, JMP, JMX, JMXU, BRX / BRXU with no table (function pointers);
RPCMOV, BMOV.64 ATEXIT_PC, BPT (the exception, exit-handler and trap machinery); GETLMEMBASE, SETLMEMBASE, SETCTAID,
B2R, R2B; BAR with a barrier id or count in a register, .ARV, .RED, .SCAN (named barriers and __syncthreads_count:
SPIR-V has no form for them); UCLEA, ULDC's absolute form (0x8b8), UF2FP, F2FP.RS; FOOTPRINT (no NVN API known).

## Descriptor pools (`CgShaderHost.texture_pools`)

The graphics core's binding model (gfx/core/README.md, "Descriptor pools"). With `texture_pools` set, no texture,
sampler, storage image or texel buffer gets a descriptor of its own in set 0: each is an element of a runtime array in
set `CG_SHADER_POOL_SET` (1), and the stage indexes the arrays with the handle it holds at run time.

- **The handle is a value of the program.** The texture pass (`ir_opt/texture_pass.cpp`) makes every texture and
  image instruction's operand the handle itself: for a bindless instruction the register value the program computed
  (NVN 2: whatever it read from its uniform data, OR-ed texture and sampler handles included, a handle parked in local
  memory or read from a storage buffer too), for a bound one (NVN 1's slots) a load of its bank word (`c2[0x20 + 8 i]`)
  inserted there. Nothing is resolved at translation; the pass still traces a handle to its bank word where it can,
  only to name it in the reflection and the questions (an untraced one is bank `CG_SHADER_POOL_UNKNOWN_BANK`, asked
  nothing, answered with the defaults). Handle tables and per-draw handle programs are not used then.
- **The SPIR-V** (`backend/spirv`, `PoolElement`, `EmitContext::PoolVariable`): a sampled texture is
  `OpSampledImage(images[h & 0xfffff], samplers[h >> 20])`, an image, texel buffer or storage texel buffer
  `array[h & 0xfffff]`, every index and loaded object `NonUniform`. The arrays (`cradlegfx/shader.h`
  `CG_SHADER_POOL_*`): binding 0 the samplers, 1-9 the sampled images by view type (1D, 1D array, 2D, 2D array, 3D,
  cube, cube array, 2D multisampled and its array: the instruction's type picks the binding), 10 the texel buffers,
  11-15 the storage images by view type (1D .. 3D), 16 the storage texel buffers. Several image types of one binding
  (a depth comparison's, an integer or formatted image's) are aliases of it, a variable each.
- **The reflection**: `resources` holds set 0 only (uniform and storage buffers); `pooled` lists what the stage reads
  through the pools with each handle's bank word, `pools` the pool bindings it declares.
- `x_shader_tool` translates for the pools unless `--no-pools`.
- The guest page table is a two-level 4 KiB table covering `[0, 1 TiB)` (L1: 262,144 u64 entries indexed by
  `addr >> 22`, L2: 1,024 u64 entries indexed by `(addr >> 12) & 0x3ff`); L1's device address is pushed at
  `CG_SHADER_PUSH_GUEST_PAGES` (48), or 0 to disable lookups.
- **Storage tables** (`translate_program.cpp` `AddStorageTables`): a global access the storage pass cannot trace (an
  address the program computes) is searched at run time among the bound storage buffers only, and a store none holds is
  lost. So a bank that holds a traced `{address, size}` entry (Unreal's uniform data: 16 bytes an entry) has every other
  entry up to the bank's used size bound too, as a candidate, written if the stage stores. At most
  `CgShaderHost.max_storage_buffers` storage buffers a stage (the graphics core: the device's per-stage storage buffers
  or push descriptors, less 16, so 16 on KosmicKrisp); the entries left out are counted in
  `CgShaderReflection.storage_table_cut` and logged by the core. Orbitals' culling compute programs 10 and 20 wrote their
  output through such addresses (`RX_VK_MISS_LOG`: every logged miss of program 10 and 27 of 30 checks of program 20
  in an entry of their c3 table); with the candidates none is missed. `t_shader_tables` checks it on a hand-made stage.

Coverage with `cradlekit-shader 14` (2026-12-01, M4, the five inputs below, `--host default --vertex-pulling
--geometry-emulation`, pools): every stage translated (OoT 74,560, DKB 37,471, Orbitals 30,546, Raging Loop 921,
AI: The Somnium Files 26,213), 0 failures, spirv-val clean on all 169,711.

## Changes to the vendored code

Marked `(cradlekit)` in the files:
- `environment.h`, `ir_opt/texture_pass.cpp`: `Environment::asking_cbuf`, the handle's slot while a texture question
  is asked, so questions are keyed by slot, not by a bound handle's value.
- `profile.h`, `host_translate_info.h`, `shader_info.h`, `ir_opt/texture_pass.cpp`, `backend/spirv/spirv_emit_context.*`,
  `emit_spirv_image.cpp`, `emit_spirv_image_atomic.cpp`: the descriptor pools (above).
- `compat/common/assert.h`: failed assertions noted per thread, `UNREACHABLE` throws.
- `frontend/maxwell/structured_control_flow.*`, `translate_program.*`, `control_flow.*`, `location.h`: the block
  translator as a parameter, an externally built CFG, raw locations, a block that sets its indirect branch variable
  itself; `environment.h`: `ConstantBuffer1Size`.
- The IR extensions and Eden fixes above.
- `ir_opt/geometry_emulation_pass.cpp` (new), hooked in `translate_program.cpp` after the storage buffer pass and at
  its end; `shader_info.h`: `GS_EMULATION_BANK`, whose descriptors the global memory searches in
  `spirv_emit_context.cpp` pass by (they have no constant buffer address).
- `ir_opt/vertex_pulling_pass.cpp` (new), hooked in `translate_program.cpp` after the geometry emulation pass: the
  vertex pulling variant (below), its buffers in `GS_EMULATION_BANK` too.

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

Before this round's instructions in brackets (the same inputs and build, `cradlekit-shader 3`). Times are on a loaded
machine (the runs shared it with builds) and vary by tens of percent between runs.

| Game (input) | Stages | Translated | Failed | spirv-val errors | Median / p99 / max per stage |
|---|---|---|---|---|---|
| Ocarina of Time (Grapnel's `HKSEED01` seed, 38,809 programs) | 42,856 | 42,856 (42,856) | 0 | 0 | 1.3 / 49 ms / 33 s (1.3 / 94 ms / 45 s) |
| Donkey Kong Bananza v458752 (`dkb_shader_census.py --nup`) | 19,825 | 19,825 (19,824), the 6 geometry stages too | 0 (1: a compute RED.ADD.F16x2 on an address no storage buffer is found for) | 0 | 1.2 / 9.3 ms / 0.58 s (1.1 / 17 ms / 0.86 s) |
| Orbitals v327680 (`iostore.py programs`) | 23,432 | 23,432 (23,430), both geometry stages | 0 (2: TXQ of the sample count; a bindless handle read from local memory) | 0 | 1.5 / 71 ms / 5.8 s (1.4 / 45 ms / 4.5 s) |
| Raging Loop 1.0.0, NVN 1 (nxnative `shader_split.py`) | 467 (227 vertex, 225 fragment, 15 compute) | 467 (467) | 0 | 0 | 0.15 / 1.6 ms / 2.8 ms |

With `cradlekit-shader 7`, `8` and `9` (2026-11-30, same inputs, `--host default`, 10 threads): every stage of the four
translated (OoT 42,856, DKB 19,825, Orbitals 23,432, Raging Loop 467), spirv-val clean on all of them.

With `cradlekit-shader 10` (2026-11-30, `--vertex-pulling`, which adds every vertex stage again in the pulling form,
`vs-pull`): the same four 0 failures and spirv-val clean, and every vertex stage pulling too (OoT 15,852, DKB 8,820,
Orbitals 3,556, Raging Loop 227, AI: The Somnium Files 6,571 of its 13,068 stages, all translated): 0 failures,
spirv-val clean. A pulling stage is larger: SPIR-V words of all vertex stages 2.1x (OoT), 3.9x (DKB), 1.6x (Orbitals),
6.0x (Raging Loop), 7.2x (Somnium), about 3,000 words an attribute read.

With `cradlekit-shader 11` (2026-11-30, the read-only bank-254 buffers decorated NonWritable; `--vertex-pulling
--geometry-emulation`): the same five inputs translated whole (OoT 74,560 stages with both forms, DKB 37,471, Orbitals
30,546, Raging Loop 921, AI: The Somnium Files 26,213), 0 failures, spirv-val clean.

**Directed roundings' cost.** The games' compiler writes FMUL.RZ by the hundred thousand (OoT 420,706 FMUL.RZ, 1,604
FADD.RM, 688 FFMA.RZ translated; DKB 242,055 / 3,464 / 1,366; Orbitals 144,624 / 16,673 / 7,104), mostly a
perspective-interpolated attribute (IPA) times a reciprocal (MUFU.RCP), and the integer division sequences (I2FP.RZ,
MUFU.RCP, FMUL.RZ, F2I). None has a power-of-two immediate or operands whose product can be shown exact at translation
(a quarter of OoT's and an eighth of DKB's have an immediate, 1/2pi before MUFU.SIN / COS among them; the rest
registers from IPA, MUFU and I2FP), no consumer of them discards the bits the rounding changes, and no stage has every
float operation in one rounding (float controls' RoundingModeRTZ is the stage's): what the rounding costs is its
error term. A host whose GLSL Fma without NoContraction is fused (`CgShaderHost.fused_fma`: NVIDIA's and lavapipe's
are, the decorated one NVIDIA computes as a multiply and an add, which is why fma(a, b, -p) was zero there) gets the
product's error in one instruction instead of Dekker's split; `host_rounding` leaves the directed roundings to the
host's nearest (inexact, for comparison; `x_shader_tool --rounding exact|split|host`). SPIR-V words of all stages
against the host's rounding: fused 1.14x (OoT), 1.23x (DKB), 1.10x (Orbitals); Dekker 1.24x, 1.40x, 1.18x; against
before this round (whose fma error NVIDIA folded) 1.05x, 1.07x, 1.04x. A chain of 1,024 FMUL.RZ over 32,768 threads
(`ampere_extra_pack.py`'s benchmark op, `CG_TEST_AMPERE_ORIN_REPEAT`) on the RTX 4060: 192 us a dispatch fused, 280 us
Dekker, 167 us the host's rounding (whose result matched 10 of the 32,768 rows). The Orin ops: fused 172 of 193 exact,
Dekker 173, the host's rounding 169; the difference between the two exact ones is in rows of subnormal operands, which
this driver flushes. The per-stage reports are `--tsv` files; no game data is kept.

## Graphics stages on a GPU (`gfx/tests/t_gpu_ampere_gfx.cpp`)

Hand-assembled NVN 2 stages (control section, program header, Ampere code) translated and drawn through Vulkan into an
8 x 8 RGBA32_UINT target (and D32_SFLOAT), read back against a model of each instruction from its documented semantics
(nxnative's Ryujinx, NAK, Eden's Maxwell). There is no hardware ground truth for these: CUDA has no graphics, so the
models are the definitions, not the console. One triangle covers the target, each vertex carrying its own position as
a generic: IPA.PASS, .CENTROID (one sample, so the centre) and .OFFSET (+0.25, -0.125 pixels) give the pixel's NDC
within 2^-16 (the rasteriser's interpolation, the only inexact step; the y axis read from the first pixel); IPA.CONSTANT
(the provoking vertex), LDTRAM (.AB vertices 0 and 1, .C vertex 2), PIXLD (COVMASK 1, MY_INDEX 0, CENTROID_OFFSET 0,
INNER_COVERAGE 1), KILL under FSETP (the left half keeps the clear value), the depth output (R5), ALD / AST at a uniform
register's address in the vertex stage, front facing (~0 / 0 for the two windings), the primitive id (1 after an empty
triangle), ALD.O in a tessellation control stage (its invocation id written and read back, passed through the
evaluation stage) and a geometry stage's OUT.EMIT / .CUT expanding a point into a half-target quad (S2R of its
invocation id, ALD of the point) exactly. 2026-11-30: every op as the model on the RTX 4060 (all 13), lavapipe and
KosmicKrisp on the M4 (12: no fragment barycentrics; KosmicKrisp 11: no geometry stages either) and the Iris Xe (12).

## Drivers' known defects (what the renderer should know)

Found with `t_gpu_ampere_gfx`, which reports these as "known driver issue: ..." (its `kKnownIssues`, by
`VkDriverId`) instead of failing; anything else not exact still fails the test. All three are MoltenVK's (SPIRV-Cross
inside it), on the M4 (2026-11-30); KosmicKrisp, lavapipe, the RTX 4060 and the Iris Xe draw the same ops exactly.

- **MoltenVK: no LDTRAM.** It advertises `fragmentShaderBarycentric`, but SPIRV-Cross cannot write a `PerVertexKHR`
  input in MSL ("PerVertexKHR decoration is not supported in MSL"): the pipeline is not created. A renderer must leave
  `CgShaderHost.fragment_barycentric` 0 on MoltenVK whatever the feature says; LDTRAM is then refused at translation
  with its reason.
- **MoltenVK: IPA.OFFSET (InterpolateAtOffset) 1/16 pixel low.** SPIRV-Cross passes `offset + 0.4375` to MSL's
  `interpolate_at_offset`, whose offset is from the pixel's corner (the centre is 0.5): x and y both 1/16 pixel low
  (an offset of (0.25, -0.125) gives (0.1875, -0.1875)). Our SPIR-V is the standard instruction; nothing to correct
  here (it is visible as a slightly shifted sample, not as a failure).
- **MoltenVK: a vertex stage that writes a point size before a tessellation control stage** (which reads none):
  the control stage reads its inputs from the wrong place, so the positions are garbage and nothing is drawn. Shown
  with glslang's own shaders too (`gl_PointSize = 1.0` in the vertex shader is enough), so it is the driver's. The
  translation wrote one because a stage writing no point size gets the fixed one (`CgShaderStageInfo.point_size`, 1.0
  by default) whether or not it is the last stage before the rasteriser. `point_size < 0` now means none is written:
  **a renderer should give a negative `point_size` for a vertex stage that a tessellation or geometry stage follows**
  (correct on every driver, needed on MoltenVK; translations with 0 or a positive size are unchanged).

## Geometry emulation (hosts without geometry stages)

KosmicKrisp and Metal have no geometry stages; DKB has 6, Orbitals 2, AI: The Somnium Files 3 (NVN 1).
`CgShaderHost.no_geometry_stages` (0, the default, is a host with them) makes a geometry stage translate as a compute
program, and `CgShaderStageInfo.geometry_emulation` asks for each part of the emulation on any host (the stage info's
variant key includes it):

| Stage translated | `geometry_emulation` | Result (reflection `stage`) |
|---|---|---|
| the vertex stage before the geometry stage | 1 | the vertex stage, which also stores every output word to B0 |
| the geometry stage | 0 (on a host without them) or 1 | the compute program (`CG_SHADER_COMPUTE`) |
| the geometry stage | 2 | the draw stage (`CG_SHADER_VERTEX`) that reads B2 |

A tessellation evaluation stage before a geometry stage is refused (`CG_SHADER_UNSUPPORTED`, "geometry emulation
after a tessellation stage"). Every geometry stage of the three games translates in both forms, and every vertex
stage of the five inputs in the storing form, spirv-val clean (`x_shader_tool --geometry-emulation`, which reports
them as `gs`, `gs-draw` and `vs-store`).

**Why the vertex stage writes a buffer** instead of the compute program running it per primitive vertex: a translation
stays one stage (the vertex stage's own constant buffers, textures and questions stay its own; a vertex shared by
several primitives runs once, as on the console), and the indexed attribute reads a geometry stage makes (ALD with a
register address) find their word at the same place. The cost is one extra vertex pass with the rasteriser off and
the device feature `vertexPipelineStoresAndAtomics`.

**The buffers** are storage buffers in each result's resources: `CG_SHADER_RES_STORAGE`, bank 254, offset 0x00 (B0),
0x10 (B1), 0x20 (B2), 0x30 (B3), at the bindings the reflection gives. A vertex's words are 1024 bytes, word i the
attribute at byte address 4 i (the position 0x70-0x7c, generic n at 0x80 + 16 n, the layer 0x64, the viewport 0x68, the
point size 0x6c).

| Buffer | Written by | Contents | Size |
|---|---|---|---|
| B0 | the storing vertex stage | vertex `(inst * vstride + gl_VertexIndex)` at byte `(inst * vstride + gl_VertexIndex) * 1024`, initialised to `Position = (0, 0, 0, 1)` and written generics `(0, 0, 0, 1)` | `(highest gl_VertexIndex + 1) * instances * 1024` |
| B1 | the renderer | for input primitive p, its `emulation_input_vertices` vertices' `gl_VertexIndex` values at u32 `p * V + k` (the draw's topology assembled into the list: strips, fans, restarts resolved by the renderer) | `ceil(P / 32) * 32 * V * 4` (the last workgroup's spare lanes read slot 0) |
| B2 | the compute program | the emitted primitives as a list, instance `z` primitive `p`'s invocation `i` in its region of `emulation_region_vertices` vertices from vertex `((z * P + p) * I + i) * R`; then a spare region (`max(R, 3)` vertices) at `P * instances * I * R` the draw leaves out | `(P * instances * I * R + max(R, 3)) * 1024` |
| B3 | the renderer (words 4-6), the compute program (words 0-3) | word 4: `P`, the input primitive count; word 5: `vstride` (`highest gl_VertexIndex + 1`); word 6: `instances` (0 treated as 1); words 0-3: `VkDrawIndirectCommand` `{P * instances * I * R, 1, 0, 0}` | 32 bytes |

P input primitives, V = `emulation_input_vertices` (1 points, 2 lines, 4 lines with adjacency, 3 triangles, 6 triangles
with adjacency, from `CgShaderStageInfo.input_topology`), I = `geometry_invocations` (the header's threads per input
primitive), R = `emulation_region_vertices` (the header's most vertices made into a list: `(n - 2) * 3` triangles,
`(n - 1) * 2` lines, `n` points).

**What the renderer does** for a draw with an emulated geometry stage:
1. Fill B1 and B3 words 4-6 (`P`, `vstride`, `instances`) for the draw.
2. Draw the storing vertex stage with the draw's own vertex, index and instance counts, the rasteriser off (no pixel
   stage), so every vertex of every instance is in B0.
3. Barrier (vertex shader writes → compute shader reads), then dispatch the compute program over (`ceil(P / 32)`, I,
   `instances`) workgroups (`emulation_workgroup` = 32 lanes in x; lane x of workgroup (gx, i, z) is primitive
   `gx * 32 + x` of instance `z`).
4. Barrier (compute shader writes → indirect command read and vertex shader reads), then draw with the draw stage and
   the pixel stage: no vertex input, topology `emulation_topology` (0 a point list, 1 a line list, 4 a triangle list:
   GL's numbers), `vkCmdDrawIndirect(B3, 0, 1, 16)`.

The compute program fills its region with primitives outside the view volume (position (2, 2, 2, 1)) before it runs,
so a region the stage leaves short draws nothing; it cuts each strip into its primitives in order, a triangle's
vertices in Vulkan's strip order (v<sub>i</sub>, v<sub>i+1</sub>, v<sub>i+2</sub>, the last two swapped for an odd i),
so the provoking vertex and the winding are the native stage's. What it emits on streams other than 0 is not drawn (as
without transform feedback). The primitive id it reads is p, the primitive's place in B1; the invocation id i. A
passthrough geometry stage (the header's `geometry_passthrough`) is lowered to an ordinary one first (Eden's
`LowerGeometryPassthrough`) and emulated as one. Outputs at a computed attribute address in a geometry stage are
refused (none of the games' stages have them).

**Checked on GPUs** (`t_gpu_ampere_gfx.cpp`, every geometry op drawn natively where the device has geometry stages
and through the emulation, forced, on every device, each against the model and the emulation's image word by word
against the native one): `geometry_emit` (a point into a quad), `geometry_strips` (a triangle in, two strips of four
and a strip of one, CUT after each; flat generics from the provoking vertex), `geometry_invocations` (two invocations
of a line, each reading the input vertex its invocation id names), `geometry_primitives` (two points, the primitive
id), `geometry_passthrough` (a passthrough stage), `geometry_layer` (two strips to the two layers of a layered target).
2026-11-30: every op exact, native and emulated, and the emulation equal to the native image, on the RTX 4060, the Iris
Xe and lavapipe; the emulation exact on KosmicKrisp (no geometry stages).

## Vertex pulling (stand-in pipelines without a vertex layout)

`CgShaderStageInfo.vertex_pulling` = 1 (vertex stages; other stages ignore it; in the variant key) makes the vertex
stage read its generic attributes from storage buffers by `gl_VertexIndex` / `gl_InstanceIndex` instead of vertex
input, so one pipeline per shader pair serves every vertex layout (shared-graphics-plan.md 2.9's stand-in). The stage
has no vertex input attributes; create its pipeline with an empty `VkPipelineVertexInputStateCreateInfo` and bind no
vertex buffers. It may be combined with `geometry_emulation` 1 (the storing form). It needs `shaderDrawParameters`
(the per-instance element uses `gl_BaseInstance`). The buffers it only reads (the streams, the layout block) are
decorated NonWritable, so it needs no `vertexPipelineStoresAndAtomics` (the storing form does, for B0).

**What to bind.** In the result's resources (`CG_SHADER_RES_STORAGE`, bank 254, at the bindings the reflection gives;
the geometry emulation's B0-B3 are offsets 0x00-0x30 of the same bank):

| Offset | Buffer | Contents |
|---|---|---|
| 0x40 | the layout block | 32 bytes for each generic attribute k at byte 32 k (1 KiB covers all 32; a draw may bind only up to the highest attribute the stage reads) |
| 0x100 + 16 k | A<sub>k</sub> | the vertex stream attribute k reads (several attributes of one stream bind the same buffer range) |

`CgShaderReflection.pulled_attributes` has bit k set for each attribute the stage reads; only those have an A<sub>k</sub>
and only their layout entries are read. A stage that reads no generic attribute has none of these resources.

**The layout block**, attribute k's eight 32-bit words at byte 32 k:

| Word | Meaning |
|---|---|
| 0 | the format word, `cg_shader_vertex_format(nvn_format)` (0: no attribute bound, read as (0, 0, 0, 1.0)) |
| 1 | the byte offset of element 0 in A<sub>k</sub>: the stream's offset from where A<sub>k</sub> is bound (a storage buffer binding must be aligned to `minStorageBufferOffsetAlignment`: bind the stream from the aligned address below it and put the remainder here) plus the attribute's relative offset |
| 2 | the stride in bytes |
| 3 | the divisor: 0 per vertex (element `gl_VertexIndex`, so index + vertexOffset when indexed, firstVertex + i when not); n > 0 per instance (element firstInstance + instance / n) |
| 4 | the bytes bound at A<sub>k</sub> (reads are kept inside it: an element past the end reads the last words, never out of bounds) |
| 5-7 | unused (0) |

One small storage buffer a draw (or a slice of a per-frame ring), written by the CPU from the draw's attribute and
stream state; with push descriptors the A<sub>k</sub> are the draw's stream ranges, nothing to copy. The format word:
bits 0-3 the component size (`CG_SHADER_VFMT_8`, `_16`, `_32`, `_10_10_10_2`, `_11_11_10`), 4-7 the type (`_FLOAT`,
`_UNORM`, `_SNORM`, `_UINT`, `_SINT`, `_USCALED`, `_SSCALED`), 8-10 the components, 12 B and R swapped (BGRA).

**What the stage gets** is the words the console's fetch gives for the format, whatever the stage's
`attribute_types`: floats for float, normalised and scaled formats (unorm c / (2^b - 1) and snorm max(c / (2^(b-1) - 1),
-1) correctly rounded, computed with integers alone; half and 11 / 10-bit floats exactly, NaN payloads kept), integers
for the integer ones, the missing components (0, 0, 0, 1) with 1 the integer 1 for integer formats and 1.0 otherwise.
Every format is one code path selected at run time by the format word, so the stand-in costs some ALU per attribute
(it is not meant to be the fast path). An attribute read at a computed address (ALD with a register) is refused
(`CG_SHADER_UNSUPPORTED`).

**Checked on GPUs** (`t_gpu_ampere_gfx.cpp`): `vfmt_<format>`, all 74 NVN vertex formats over 16,384 vertices whose
bytes cover every 16-bit value (and hashed 32-bit words), pulled, against a model of the conversions, and
`vfmt_<format>=native` the same vertices through vertex input of the Vulkan format (where the device has it as a vertex
format), word for word; `pull_layout`: an indexed draw with a vertex offset, two streams (strides 20 and 12, one bound
from byte 4), three attributes at offsets 0, 8 and 4 and one with no format, against the model and vertex input;
`pull_instances_1` / `_3`: per-instance attributes from firstInstance 5 with divisors 1 (and against vertex input)
and 3. 2026-11-30: pulled = the model on every device, every format. Vertex input = pulled on the RTX 4060 for every
format; elsewhere the differences are the drivers' fetch (`kVertexInputIssues`; the pulled words are the model's):

- lavapipe: unorm / snorm 1 ulp off (it multiplies by 1 / d, not correctly rounded); a half float's signalling NaN
  quieted.
- KosmicKrisp (M4): unorm / snorm 1 ulp off; half and 11 / 10-bit float NaNs replaced by the canonical NaN.
- MoltenVK (M4): RGB10A2 snorm 1 ulp off; half and 11 / 10-bit float NaNs canonical.
- Iris Xe (Windows): half float NaNs canonical; a three-component integer format's missing w is float 1.0 instead of
  the integer 1 Vulkan requires.

**The games' formats.** From nxnative's recorded pipeline keys (`pso_manifest.tsv` / `pso_user.tsv`, the NVN format
of each attribute the vertex stage reads): DKB 0x01, 0x03, 0x0d, 0x0e, 0x0f, 0x11, 0x12, 0x13, 0x16, 0x17, 0x22, 0x25,
0x26, 0x27, 0x29, 0x2a, 0x2e, 0x69 (2,030 pipelines); Orbitals 0x0b, 0x11, 0x14, 0x16, 0x22, 0x25, 0x26, 0x27, 0x29,
0x2e (588); AI: The Somnium Files 0x16, 0x22, 0x25, 0x2e (110); Raging Loop 0x16, 0x22, 0x25 (6 pipelines only: Unity's
UI vertices; more likely in a longer run). No game used a scaled, BGRA or RGB10A2 unorm format; all are in the test.

## Ground truth (`gfx/tests/t_gpu_ampere_orin.cpp`)

nxnative's 193 ops recorded on a Jetson Orin (`dm/gfx/tests/ampere_orin/`), packed by `gfx/tests/ampere_orin_pack.py`,
each translated as a compute stage (a prologue loads the row through the c0 storage buffer table into shared memory, the
op's EXITs branch to an epilogue that stores the outputs) and run on a Vulkan device, every output word compared bit for
bit (NaN against NaN equal unless raw bits; nxnative's approximate ops by ULP).

```sh
python3 gfx/tests/ampere_orin_pack.py <nxnative>/dm/gfx/tests/ampere_orin /Volumes/Working/tmp/cradlekit_orin.bin
CG_TEST_AMPERE_ORIN=/Volumes/Working/tmp/cradlekit_orin.bin CG_TEST_VK_DEVICE=RTX build/<target>/gfx/tests/t_gpu_ampere_orin
```

The ops the recordings lack are hand-made (`gfx/tests/ampere_extra_pack.py`: ATOMS.CAS / .CAST, DFMA in the four
roundings, DSETP, F2F.F16.F32 .RM / .RP; FLO's and VABSDIFF's predicates, VABSDIFF4, IMAD.WIDE / .HI and IDP with a
negated C, F2FP.SATFINITE, I2IP, F2IP's forms, HMNMX2.FTZ, HFMA2.BF16_V2 .H0_NH1), their outputs computed from the
definitions (IEEE 754 on exact rationals, PTX's atom.cas; the models CUDA probes on Ada agreed with), not recorded on
hardware: on the RTX 4060 all 77 ops exact (110,592 rows; the 64-bit atomics' among them), the Orin pack 176 of 193 as
before. With cooperative matrices the test measures their element order first
(`cg_shader_mma_probe`; the RTX 4060's: A 0 1 4 5 2 3 6 7, B and C as the console's); `CG_TEST_NO_COOP=1` runs HMMA
per lane instead.

```sh
python3 gfx/tests/ampere_extra_pack.py /Volumes/Working/tmp/cradlekit_extra.bin /Volumes/Working/tmp/cradlekit_orin.bin
```

2026-11-30, Windows builds with `-mno-ms-bitfields` (`tools/build.py`): the RTX 4060 (Ada, rea-msi) gives 176 of 193
recorded ops exact (196,400 of 197,632 rows), with and without cooperative matrices, and 14 of 14 hand-made ones;
before this work 158, 21 not translated (the same build flags; the earlier 157 was a MinGW build with MSVC's
bit-field layout). lavapipe: 129 of 193 (it flushes f32 and f64 subnormals and has 4-lane subgroups: no warp op
or HMMA can match there), 14 of 14. The 17 left on NVIDIA: 8 FADD / FMUL / FFMA / FABS / FNEG rows with subnormal
operands, which this driver flushes in single precision (no shaderDenormPreserveFloat32), as it does in div.rn /
rcp.rn / sqrt.rn's and BF16 FMA's rows; MUFU SIN / COS / TANH and TANH.F16 (the host's tanh under the truncation),
approximations within a few ULP.
