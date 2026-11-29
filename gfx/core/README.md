# gfx/core: the graphics core

An NVN front end's command recordings in, one GPU back end's work out (`include/cradlegfx/core.h`). Everything above
the formed pass stream is written once here, backend-neutral; a back end (`vk/` now, `metal/` later) only makes
buffers, images and heaps, builds shader objects or pipelines from shader binaries, encodes descriptors, draws,
dispatches, copies and barriers, submits, fences and presents. First user: Raging Loop through `hos/nvn/gfx_core.c`.

C++20 without exceptions or RTTI; the public interface is C. Per-game inputs (depth mode, the switches) are run-time
data in `CgCoreConfig`. A core can be destroyed and made again in the same process.

| File | What |
|---|---|
| `core.cpp` | The `CgCore` object: settings, bindless table, programs, one pass build per batch, the back end, fences, the frame counters and their periodic log line |
| `rec.cpp` | The recording format: writer, checker, op names, the image key |
| `pass.cpp` | The pass builder and its byte-exact dependency tracking (pure logic) |
| `blocklinear.cpp` | The Tegra block-linear layout (levels, GOB order, swizzle both ways, CPU texel access), the byte-range set, the bindless table |
| `format.cpp` | What the core needs of an NVN format (block size, bytes, kind) |
| `program.cpp`, `program.h` | Programs: stage copies, background translation through `gfx/shader`, the back end's build, the pipeline key |
| `core_int.h` | The internal interface, and the back-end boundary (`Backend`, one call per batch) |
| `vk/` | The Vulkan back end (`vk_int.h` lists its files) |

## Recording format

Fixed `{op, size}` records, 8-byte aligned, `CG_REC_END` last (`CgRecOp`). Images, views and samplers are by value
(`CgImage` is the storage's GPU address and layout), so a record never points at front-end objects; addresses are GPU
addresses. Values are NVN's numbers where NVN has one (formats, targets, primitives, blend, compare, filters...), so
both NVN generations copy them through. `hos/nvn/gfx_core.c` writes them at submit from the front end's own records
(a translation per submit; recording straight into this format is the next step).

## The pass builder (plan 2.4)

`build_passes` turns one batch's records into passes (`Pass`: attachments with their load actions and clear values)
and a schedule (`Item`: pass begin, pass end, record) that the back end encodes in order:

1. `SetRenderTargets` does not end a pass: the new targets are compared with the open pass's by image key and view
   fields, trailing empty slots ignored; an empty binding is pending until the next binding or real work.
2. Non-draw work (uniform updates, buffer copies and fills, texture copies and clears) does not end the pass unless
   its bytes meet the pass's: it is hoisted in front of the pass's begin. Barriers inside a pass are dropped (the
   builder's own tracking orders the work), kept between passes. Compute between draws still ends the pass.
3. Byte-exact dependencies: a draw reads the vertex streams its program's attributes use, the index range, the
   uniform ranges and texture images its program reads (from the translation's reflection: `ProgramSummary`); a pass
   writes its attachments' bytes (the view's layers). Ranges are kept in a fixed-size sorted set that, when full,
   joins the two closest neighbours (`range_merges`), never "everything". A program not translated yet reads every
   bound range of its stages.
4. A clear is the pass's load action when no work went into the pass yet, all channels are cleared and the scissor
   covers the attachment; otherwise it is recorded in the pass. A clear of targets replaced before any work still
   makes its pass.
5. A draw sampling an attachment of its own pass is counted (`feedback_draws`); the snapshot or feedback-loop path is
   not written yet.
7. Nothing is elided across passes: every attachment is stored.
8. Passes are dynamic rendering (no render pass objects).

Rules 6 (bindless handles from uniform data) does not arise in NVN 1 games, whose handles are bound per slot.

### Switches

Each rule with a switch is on by default; the core's settings turn it off for the A/B (in `hos`: `CORE_TARGET_MERGE=0`,
`CORE_HOIST=0`, `CORE_CLEAR_LOAD=0`), and `gfx/tests/t_core_pass.cpp` runs each rule both ways (a check fails when the
rule is off).

### Measured (Raging Loop, the M1 capture, 900 frames from the second present through the publisher logo)

`ragingloop.exe --replay first.cgcap` with `CORE_DEVICE=none` (no GPU: the core forms and counts the passes), per
frame on average:

| | passes | attachment bytes loaded | stored |
|---|---|---|---|
| all rules on | 7.86 | 116.5 MiB | 124.4 MiB |
| rules 1, 2 and 4 off | 10.79 | 170.7 MiB | 170.7 MiB |

for 9.8 draws and 6 render target bindings a frame. Most frames: 8 passes, 3 of 6 bindings merged, 6 of 25 transfers
hoisted, 7 passes split by a dependency. Unity's frame has about 12 buffer copies (`CopyBufferToBuffer`) and 5
`UpdateUniformBuffer` calls for its 6 draws; the splits are those that write bytes an earlier draw of the same pass
read. Versioned updates (the copy goes to fresh bytes and the later draws read those) are the next step of rule 2.

## Memory

Three modes in the interface (`CgMemMode`), chosen per platform at run time; one written so far:

- `CG_MEM_MIRROR` (discrete GPUs; the default): every pool has a device-local copy at the same offsets. At the start of
  each batch the pages the CPU wrote since the last one (the host's write tracking, `CgCoreHost.written`, plus
  `cg_core_written`) go through a host-visible staging ring and are copied into the copy by the batch's own command
  buffer, so they land in GPU order; images over those pages are uploaded again before use.
- `CG_MEM_SHADOW` and `CG_MEM_IMPORT`: declared, not written.

Why the mirror on a discrete GPU (rea-msi, RTX 4060 Laptop, Windows 11, 2026-11-29; an engine-only probe, 64 MiB
copied by the GPU into device-local memory, best of 5):

| GPU reads from | ms | GB/s |
|---|---|---|
| imported guest pages (`VK_EXT_external_memory_host`) | 5.40 | 11.6 |
| a host-visible shadow buffer | 5.40 | 11.6 |
| device-local memory | 0.58 | 107 |

Imported or host-visible memory is read across PCIe every time the GPU reads it: 9.3 times the cost of device-local
memory. With the mirror a page crosses PCIe once per CPU write (the CPU copy into the staging ring: 5.2 ms for 64 MiB;
into the BAR-mapped device-local heap 7.1 ms). The shadow mode stays for integrated GPUs and the import for unified
memory, where those numbers turn around.

## Programs and pipelines

`cg_core_program` copies the stages; a build thread translates them (`gfx/shader`, depth mode from
`cg_core_depth_mode`) and lets the back end build its object. The pipeline key is the stages' keys and nothing else:
the Vulkan back end uses shader objects (`VK_EXT_shader_object`) with every state dynamic, so no attachment format,
vertex layout or blend state enters it. A draw whose program is not ready is skipped and counted; `sync_pipelines`
builds on the submitting thread instead (replays, shots).

## Not done

Uniform versioning (rule 2's remaining splits), compute hoisting, feedback snapshots, write-back of GPU results to
guest memory, GPU-ordered events and counter reports (the front end does them at submit), the shadow and import
memory modes, ASTC transcoding, parallel replay, the submission scheduler, pipeline caches on disk.
