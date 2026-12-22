# gfx/core: the graphics core

An NVN front end's command recordings in, one GPU back end's work out (`include/cradlegfx/core.h`). Everything above
the formed pass stream is written once here, backend-neutral; a back end (`vk/` now, `metal/` later) only makes
buffers, images and heaps, builds shader objects or pipelines from shader binaries, encodes descriptors, draws,
dispatches, copies and barriers, submits, fences and presents. First user: Raging Loop through `hos/nvn/gfx_core.c`.

C++20 without exceptions or RTTI; the public interface is C. Per-game inputs (depth mode, the switches) are run-time
data in `CgCoreConfig`. A core can be destroyed and made again in the same process.

| File | What |
|---|---|
| `core.cpp` | The `CgCore` object: settings, the pools' table, programs, one pass build per batch, the back end, fences, the frame counters and their periodic log line |
| `rec.cpp` | The recording format: writer, checker, op names, the image key |
| `pass.cpp` | The pass builder and its byte-exact dependency tracking (pure logic) |
| `blocklinear.cpp` | The Tegra block-linear layout (levels, GOB order: the Tegra X1's or Switch 2's by `CgImage.gob_order`, swizzle both ways, CPU texel access), the byte-range set, the pools' table (texture and sampler entries by id) |
| `format.cpp` | What the core needs of an NVN format (block size, bytes, kind) |
| `program.cpp`, `program.h` | Programs: stage copies, background translation through `gfx/shader`, the back end's build, the pipeline key |
| `pipeline.cpp`, `pipeline.h` | Pipelines for devices without fully dynamic state: the key, the build thread, the disk cache, the fault table, the stand-ins' key (backend-neutral) |
| `manifest.cpp`, `manifest.h` | The manifest of programs and draw states for the offline prebuild: recording, reading, merging (backend-neutral) |
| `geometry.cpp` | The geometry emulation's backend-neutral half: input topologies, a draw's input primitives, the buffers' sizes |
| `core_int.h` | The internal interface, and the back-end boundary (`Backend`, one call per batch) |
| `vk/` | The Vulkan back end: `vk_dev.cpp` (loader, instance, device, swapchain, present), `vk_mem.cpp` (pools: copies, imports, placed maps; staging ring, readbacks), `vk_img.cpp` (images, views, samplers, readback, write-back), `vk_prog.cpp` (shader objects), `vk_pool.cpp` (the descriptor pools), `vk_exec.cpp` (the schedule into a command buffer), `vk_format.cpp`, `vk_core.cpp` (its `Backend`) |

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
   A transfer with a read or write range ends a pass with a split virtual attachment because it may touch one of
   the attachment's physical backing runs.
3. Byte-exact dependencies: a draw reads the vertex streams its program's attributes use, the index range, the
   uniform ranges and the texture images whose handles bank 2's slot words hold (NVN 1: the reflection's pooled
   textures traced to `c2[0x20 + 8 i]`, `ProgramSummary`, and the bank's bytes from `CG_REC_CONST`); a pass
   writes its attachments' bytes (the view's layers). Ranges are kept in a fixed-size sorted set that, when full,
   joins the two closest neighbours (`range_merges`), never "everything". A program not translated yet reads every
   bound range of its stages.
4. A clear is the pass's load action when no work went into the pass yet, all channels are cleared and the scissor
   covers the attachment; otherwise it is recorded in the pass. A clear of targets replaced before any work still
   makes its pass (rule 9 may then give that clear to a later pass).
5. A draw sampling an attachment of its own pass is counted (`feedback_draws`); the snapshot or feedback-loop path is
   not written yet.
7. Nothing is elided across passes: every attachment is stored.
8. Passes are dynamic rendering (no render pass objects).
9. A pass that only clears (load actions, no draw and no clear inside it) gives each cleared attachment to the next
   pass of the batch that attaches it with the same view, as that pass's load action, when nothing between them
   reads or writes its bytes (a draw's reads, a draw with textures the builder cannot name, a transfer, any dispatch,
   another pass over them) and both passes cover it whole (one layer; the attachment as large as each pass's render
   area, which a load action clears). A pass whose clears all went is left out (`Pass.elided`, no begin or end in the
   schedule). Passes with split virtual attachments keep their clears in place.
   Unreal clears its G-buffer targets one binding at a time and then binds them together: on Orbitals'
   cutscene 6 of 101 passes a frame. nxnative's lazy clears do the same on Metal (`lc_push`, "Lazy clears folded into
   the next pass").
6. A game barrier inside a pass does not end it by itself; it is pending. The next draw of the pass that may sample
   what the pass drew ends the pass there (`SPLIT_BARRIER`): one whose reads meet the pass's attachments, or one that
   reads textures the builder cannot name. A draw's textures through NVN 2's handles (its uniform data:
   `StageSummary.tex_dynamic`) are named by reading each handle where the translation traced it (`HandleRef`: a user
   uniform bank's word, or two ORed) from the bound uniform range: a version's bytes when the builder knows them, else
   CPU bytes no transfer wrote (`BuildEnv.cpu_bytes`; compute is not taken to write handles, which games write on the
   CPU: nxnative reads them so too). Handles it cannot read (another bank, computed per draw, a
   written image, bytes the GPU wrote) leave the draw's textures unknown, as does a program not translated yet. After
   the barrier the next transfer also ends the pass if a draw used unknown textures or could write storage buffers
   or global memory. Experimental `CG_VK_READONLY_VERTEX_GLOBALS=1` uses complete SPIR-V write analysis for the
   vertex stage and any pulling stand-in in programs without geometry or mesh stages. In color passes without
   depth writes, global pointer reads alone do not force a split before another read. Transfers and possible
   buffer writes after a barrier still end the pass. Defaults to 0 because global addresses may alias attachment
   memory even when the vertex shader only reads them. Counters: draws whose
   handles were all read and those that were not. nxnative does the same on Metal for its continued passes (its
   `draw_samples_rt`, which resolves vertex and fragment uniform handles; Orbitals' issue 2806).

### Versions

Unity writes every sprite's vertices to the same bytes of one vertex buffer (and its indices to one index range)
with a buffer copy before each draw, so under rule 2 alone almost every draw ended its pass. Such a transfer (a
uniform update, buffer copy or fill whose bytes only earlier draws of the open pass read) is written into a version
in scratch memory instead and hoisted like any other:

- The extent is the smallest bound uniform range that holds the write (at most 4 MiB), else the write itself
  (vertex bindings are not taken: Unity binds 1 MiB for a 96-byte sprite). The version first takes the extent's latest bytes (the real ones, or the extent's last version) unless the
  write covers it, then the write. Scratch is GPU-only memory the back end has as a pool at `1 << 56`: four 128 MiB
  windows, one per batch in turn, each reused once the batch that had it is done.
- The draws after it bind the version: builder-made `VBUF` / `UBO` records (and the real ranges again where a
  version was bound and is no longer read), and a copy of an indexed draw with its index address moved. The draws
  before it still read the real bytes.
- A read or a write across an extent's edge grows the extent (a new version: the real bytes around, the last
  version over them), within the 4 MiB.
- The Vulkan scratch slots get backing on first use, one 128 MiB slot at a time. A slot waits for its previous
  submission only when a new version uses it. If backing fails, the pass builder takes its ordinary split path.
  `CG_VK_LAZY_VERSION_SCRATCH=0` restores the eager 512 MiB reservation.
- When the pass ends every extent's last version is copied back to the real bytes and the real bindings are bound.
- What a version cannot express ends the pass as before: a texture or indirect buffer over an extent, a transfer
  that reads an extent, a write that meets an attachment, an extent past 4 MiB, scratch full (`version_full`).

- Rule 3 reads a draw's vertices exactly when it can: `[first, first + count)` of a draw, and of an indexed draw the
  range its indices name, when the builder knows the index bytes: a version's (the builder keeps a copy of a
  version's bytes up to 64 KiB when it knows them: an update's data, a copy from CPU bytes) or CPU bytes the GPU never
  wrote (`BuildEnv.cpu_bytes`; every transfer destination is remembered as GPU-written, and after any compute no CPU
  bytes are trusted). Each attribute's offset and size bound the last vertex's bytes; instanced streams and unknown
  indices read the whole binding. A version bound to a vertex binding is bound at the binding's mapped start.

Counters: versions, draws bound to versions, extents grown and written back, bytes copied for versions, refusals,
indexed draws bounded by their indices.

### Switches

Each rule with a switch is on by default; the core's settings turn it off for the A/B (in `hos`: `CORE_TARGET_MERGE=0`,
`CORE_HOIST=0`, `CORE_CLEAR_LOAD=0`, `CORE_VERSION=0`, `CORE_CLEAR_FOLD=0` (rule 9), `CORE_HANDLES=0` (rule 6 off: no handle is read and the
barrier ends a pass whose draws have such handles at once); the back end's `CORE_NARROW_BARRIERS=0`), and `gfx/tests/t_core_pass.cpp` runs each rule both ways (a check
fails when the rule is off). For versions it also runs both schedules on a model of memory and checks that every draw
read the same bytes and that the real bytes end the same; `t_core_vk` does the same on a GPU, and runs narrow
barriers both ways.

The NVN producer emits compact active ranges for vertex buffers, vertex attributes, viewports, scissors,
and depth ranges. The reader also accepts full-size records from earlier captures. By default,
`CG_NV_DEDUP_STATE=1` skips repeated binds when every affected slot already holds the same value.
Set it to `0` to emit repeated binds. Identical render-target binds are also skipped within a submit
when target merging is enabled. With `CG_NV_CARRY_DURING_WALK=0`, the producer tracks state
after the walk and emits every bind.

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
read; versions (above) took them out, see the Vulkan back end's measurements.

All back ends visit the active reflected bindings directly and reject draw ranges
outside the tracked address extent before searching its intervals.
`CG_PASS_SKIP_FEEDBACK` defaults to 1 on PS5 and 0 elsewhere. It skips the feedback statistic
and omits draw-read scans when the remaining transfers, barriers, clears and active versions do not
need them.

## Memory

Three modes in the interface (`CgMemMode`, `CgCoreConfig.mem_mode`), chosen per device at run time; two written:

- `CG_MEM_MIRROR` (discrete GPUs): every pool has a device-local copy at the same offsets. At the start of
  each batch the pages the CPU wrote since the last one (the host's write tracking, `CgCoreHost.written`, plus
  `cg_core_written`) go through a host-visible staging ring and are copied into the copy by the batch's own command
  buffer, so they land in GPU order; images over those pages are uploaded again before use. GPU writes into a
  CPU-visible pool's copy (updates, buffer copies, fills) are also staged back and copied into the guest pages once
  their batch's fence has passed (the readbacks, below).
- `CG_MEM_IMPORT` (unified memory): a CPU-visible pool's buffer is bound to the guest pages themselves. Nothing is
  uploaded or read back for buffers: the GPU reads what the CPU wrote and the CPU reads what the GPU wrote. The write
  tracking is still asked at each batch, only to mark the images over written pages (their texels are block-linear on
  the console, so the image is a separate object uploaded again). GPU-only and texture-only pools keep device-local
  copies, and a pool that cannot be backed by its pages (below) gets a copy as in MIRROR; the modes mix per pool.
- `CG_MEM_SHADOW`: declared, not written (taken as MIRROR).

The readbacks (MIRROR, and IMPORT's pools that got a copy): a readback lands at the first observation of a fence at
or past its batch's: `vk_wait`, `cg_core_fence_wait` and `cg_core_fence_done` (from whichever thread asks: hos's
completion thread and the guest's waits), a staging ring allocation, a batch's start, an upload that needs the
GPU bytes in guest memory, and a pool's removal. Newer CPU writes win:
the guest's bytes under a readback are kept when it is recorded, and a byte that differs from them when the readback
lands was stored by the CPU after the batch was recorded (the game wrote it without waiting for the batch, so in its
order after the GPU's write) and keeps the CPU's value; the other bytes get the GPU's. Each guest word is merged with
a compare-and-swap, so a CPU store racing the merge is not lost either, and a word the GPU did not change is not
written (no write fault on a watched page). Readbacks of later batches over the same bytes land in order, each over the
one before. Limit: a CPU store of the very value the guest held when the batch was recorded cannot be told from no
store, and the GPU's byte lands. A GPU write that cannot come back (no buffer for the pool, no staging bytes) is
counted (`CgCoreFrameStats.readbacks_dropped`) and logged. IMPORT's imported and placed pools have no readbacks (the
GPU writes the guest pages; a CPU store after the submit and the GPU's write meet in the GPU's order, as on the
console). hos/nvn copies a transfer into guest memory itself only with no GPU (`CORE_DEVICE=none`, gfx_fx.c); with
one the core's readbacks or the guest pages carry it. A shader's stores into storage buffers in a CPU-visible copy are
not read back into guest memory. When the encoder needs indices for geometry emulation or a storage descriptor
from a stale copy, it stages the required bytes from that backing and waits for the part marker. A stale image
handle used for write tracking is treated as unknown. A recorded CPU upload clears stale marks over its
overwritten bytes.

The core logs the counts of skipped draws and dispatches once per 600 presented frames, across all submits in
that window.

`CG_VK_READBACK_FAST` defaults to 1. Uploads look up pending writers by address. When guest bytes
are needed, the wait uses the newest part writing the intersecting bytes, or the batch marker when a
part marker is unavailable. The ordered readback owner keeps entries visible in the address index until
their guest bytes are merged. Fence observers and staging reuse still drain the covered entries before
publishing completion or releasing their staging bytes. Full words use a byte mask and atomic
compare-and-swap. Set `CG_VK_READBACK_FAST=0` to use the serialized scan and byte-by-byte merge.

PS5 strict IMPORT can omit a copy-backed dirty run when successful queue submissions cover the
whole run in the same buffer and guest bytes still match their readback baselines. Partial
coverage merges and stages the entire run. A CPU fetch synchronizes with the newest overlapping
readback. The exact-write journal has its own byte-range upload path. Desktop retains CPU
merge before staging an overlap.

`CG_VK_WRITEBACK_INCREMENTAL` defaults to 1. Stale color images in CPU-readable pools contribute to
the write-back bitmap until write-back, restore, or removal. Pool edits recheck the affected images,
and temporary encoder hints cover potential writes until the batch records its actual writes. Set
`CG_VK_WRITEBACK_INCREMENTAL=0` to rebuild the bitmap from the live images at every submit.

HOS picks the write tracking with `WRITE_WATCH=auto` by default: software marks on Windows, and on Linux without
`uffd-wp`, when the build has the marks; OS tracking on Linux 6.7+ and macOS ([hos](../../hos/README.md)). On Windows
the marks cover private physical allocations in the alias reservation; the low heap and stack retain Windows write
watch. An unmarked build, capture or fixed-layout replay falls back to the OS collector. Use `--set WRITE_WATCH=soft`
or `--set WRITE_WATCH=os` to select one explicitly. With software tracking,
`MARK_BITMAP=1` (the default) limits lifted marks to pages covered by GPU mappings and their preceding page. Bits stay set through
unmaps. Pool registration publishes them before its first upload, which reads existing contents. Set
`MARK_BITMAP=0` to mark every lifted store. Native code that writes GPU-visible guest memory must go through
[hostmark](../../tools/softwatch/README.md) or publish explicit marks. Set
`CgCoreConfig.written_span_gap_bytes` (HOS `CORE_SPAN_GAP_MB`, in MiB, default 0) to combine nearby pools
when the host collector supports span queries. A span query journals pages in pool gaps until a pool consumes them.

Verification is off by default. `WATCH_VERIFY_FRAME=N` reserves Windows write watch on the software range as well.
The frame before N primes the reference. The next 16 frames compare every software pool query against a fresh OS snapshot,
count missing pages before merging them, and report racing writes between snapshots separately. An OS-only
boundary page is delivered immediately and journaled. Its next independent software query distinguishes a late
store mark from a confirmed miss. The reconciliation log also reports outstanding journal entries. For timings use
a separate process without the verification switch. Submit profiling is off by default. `CG_CORE_SUBMIT_PROFILE=1`
reports per-frame statistics in 120-frame windows. This includes submit phase times, program mutex acquisitions,
OS and software collector calls and range bytes (excluding the two audit-only queries), vertex layout rebuilds,
resolved and changed streams, and Vulkan vertex bind calls. It samples Windows CPU time for the guest main thread
and the sum of live guest threads every 120 presents.

Submit profiling also reports Vulkan upload batches, pools queried by those batches, and bytes staged from
watch results over the 120-present profile window. With `CG_WAIT_PROFILE=1` the existing per-present upload
detail line includes the same counters. A shared query counts each covered pool once in its batch. Initial,
untracked fallback and explicit uploads are excluded from watch-result bytes.

The submit profile attributes program mutex acquisitions to their lookup or lock site. Layout rebuild causes
are exclusive in precedence order: reset, shader input mask, changed vertex state, identical state record,
then vertex-buffer-only. The vertex record counters compare attributes, strides and divisors as records are applied.
Pool image scan counters give the number of submits, aggregate slot visits, peak slots per submit and dirty
preparations. The window also reports the distribution across individual submits. Attachment lookup counters count
repeated image keys and view handles within a batch, including
rendering restarts. `begin_image_prepared` counts begin lookups whose image key was already seen in preparation.

The encoder retains its MIRROR publication vectors and attachment-profile scratch across batches.
`CG_VK_REUSE_ENCODE_SCRATCH=0` discards that capacity between batches. The submit profile counts
encoder scratch buffers that grew within a batch and readback scratch buffers that grew while merging.

`submit_wait_other_ms` is the measured default submit phase. It includes explicit waits and CPU work
between the named phases. `CG_WAIT_PROFILE=1` (default off) adds per-call durations for wait and command
submission sites, including surface acquire and present. With `CG_CORE_SUBMIT_PROFILE=1` it also emits the
exclusive submit phase durations and mirror upload costs per frame. Vulkan wait records use the existing
waits and completion observations, with no additional driver queries.

In `core: wait events`, each record contains the site, phase, nanoseconds, target batch, latest submitted
batch, last observed completion, and part sequence (or scratch slot for `scratch_slot`). For part waits the
completion observation is a part sequence. An unavailable field is zero. Phases 0–5 are pass, write watch,
upload, prepare, encode and submit respectively. The phase outside a core submit is listed separately.
The upload records list counts and total nanoseconds for each site inside the exclusive upload phase.
The readback merge can occur within staging allocation, so its time can also appear there.
HOS `nvn: sync detail` wait records (`W`) contain the NVNsync address, start and elapsed time, timeout,
target, newest and completed tickets, guest thread handle and entry, guest return address, initial and
final sync states, result, and time to observe publication, observe the fence, wait through the back end,
and wait for the GPU ticket within the back end. Times are in nanoseconds. Producer records (`A` and
`C`) identify window-acquire and command-buffer sync publications by object, time, and ticket. Events
are grouped by the present that drains them, and bounded buffers report any dropped records.

Set-0 statistics count all buffer writes, repeats of the previous payload at the same bind point and layout in the
current command buffer, and whole pushes or allocated sets that match. Update statistics cover scheduled
`CG_REC_UPDATE` copies and staged readbacks. A group is eligible when consecutive copies share one destination
buffer, staging lap and command buffer and no barrier intervenes. The handle counts cover word loads and physical
binary pool searches for scheduler and encoder handle reads. A same-pool observation counts a lookup returning
the same pool as the preceding handle lookup in that phase, including cached range hits.

Part statistics include recorded work and the largest part's work and encode time in each frame. A work unit is a
successful draw or dispatch, as used by the split policy. The profiler counts cuts between passes, restarts within
passes and staging flushes. The 240, 512 and 1,024 estimates replay the split policy at observed legal cut points
and leave staging flushes in place. First-queue time measures from the start of batch recording to entry into the
first queue submit. GPU gaps use the existing timestamps for adjacent parts of the same batch where available.

`CG_VK_COMPACT_PIPELINE_KEYS` defaults to 1 in every memory mode. With all
pipeline state dynamic and manifest and residency tracking off, the renderer
takes the attachment formats once per pass and looks up ready pipelines with
the remaining active fields. A miss uses the existing normalized descriptor
and pipeline backing table. Set it to 0 to use the full front cache.
The sampled pipeline scope covers compact lookups. The legacy per-lookup
wall-time total covers full lookups.

`CG_VK_PUSH_RANGE_REUSE` defaults to 1 in every memory mode. Graphics programs share
a push constant range when the device limit permits. The command buffer can keep the
values across pipeline layouts with identical ranges, stage masks and data. Access
logging still pushes the program and pass for each draw. Set to 0 to retain each
program's reflected range and reuse values only within the same layout. The shader
object cache key includes these ranges. A changed range requires a new binary on
first use or during prebuild.

`CG_VK_PUSH_SET0_DELTA` defaults to 1. For graphics push descriptors, set 0 updates keep
matching single-buffer bindings within a command buffer and pipeline layout. All modes reuse inline
uniform slices within a command buffer and skip repeated UBO bindings. Stage updates can retain unchanged
uniform banks and resolved read-only storage descriptors from unchanged inline banks. Outside strict IMPORT,
this stage reuse requires a program without shader writes or CPU buffer inputs, so writes still publish
their ranges and invalidate watched descriptors. Storage descriptors sourced from UBOs
still read the current 12 bytes after the required visibility checks. The encoder can reuse the decoded target
for identical bytes while the pool registrations stay unchanged. The submit profile reports the
original push count and write count alongside `set0_pushes_emitted` and `set0_push_writes_emitted`.
Set the switch to 0 to record full updates.

Unresolved storage bindings with a single, proven read-only descriptor use the shared 64 KiB zero buffer.
The encoder checks both reflection and storage writes in the selected SPIR-V variant. Possibly writable
bindings get isolated zero-initialized staging. The unresolved subset counts shared fallbacks for failures
beyond missing banks and explicit null addresses. Set `CG_VK_SHARED_STORAGE_ZERO=0`
to use isolated staging for every storage fallback. With submit profiling, `stage_emu_sink`, `stage_emu_pull`
and `stage_emu_gs` divide successful temporary allocations by caller. The profile also reports fallback
classification, shared bindings, actual zeroed bytes and the top misses by program, stage, bank and offset.

`CG_VK_FAST_DESCRIPTOR_INPUTS` defaults to 1 in every memory mode. It keeps separate
generation-checked pool hints for bindings, handles, descriptor sources and index buffers.
Set to 0 to disable these hints outside strict IMPORT. Strict IMPORT retains a shared
binding hint and a handle hint with the switch off. Strict IMPORT uses the four-entry
storage buffer cache with this switch on. Other modes use this cache while reusing
storage descriptors. Strict IMPORT's CPU input checks
preflight the descriptor span of each bank and skip per-resource writer lookups when all banks in a stage
are clean and covered. Per-stage masks skip map lookups for bindings with no analyzed writes.
All modes cache descriptor source
spans by uniform slot and decoded storage targets by their 12-byte handle within each batch, including
virtual targets. Pool registrations invalidate both caches.

`CG_VK_DYNAMIC_DIFF` defaults to 1. It skips redundant polygon, blend, multisample, rasterization,
vertex-input, primitive-restart, and single-viewport or single-scissor commands within a command buffer.
Set it to 0 to emit these states whenever their group is dirty.

`CG_VK_BARRIER_ELIDE` defaults to 1. It skips a barrier when no GPU work has been recorded
since the previous barrier in the same command buffer and counts it in `barriers_saved`.
Set it to 0 to disable this elision.

`CG_VK_SCOPED_BARRIERS` defaults to 1. It limits the source of a global barrier to known preceding
GPU work and keeps the destination scope broad. Set it to 0 to use full barriers.

The staging allocation fast path (`CG_VK_STAGING_FAST`) and batched mirror copies (`CG_VK_MIRROR_BATCH`) are on
by default. Set either to `0` to disable that optimization. Command-buffer high-water logging uses the reuse poll
with `CG_CORE_SUBMIT_PROFILE` or `CG_VK_WAIT_STATS` enabled (both off by default).

All modes filter draw reads against transfer destinations and track live texture slots.
`CG_CORE_DIRECT_TRANSFER_READS` defaults to 1. For up to eight distinct nonempty transfer
destinations in a submission, each pass records a bit per destination when a draw reads any
of its bytes. Adjacent and overlapping destinations retain independent bits. Larger sets and
`CG_CORE_DIRECT_TRANSFER_READS=0` use the general read range set. The submit profile counts
reads that bypass range insertion as `pass_readset_skipped`.

CPU handle reads reuse only visible ranges bounded by pool registrations and pending writes.
The Vulkan back end shares matching descriptor set and pipeline layouts per device, caches registered programs while
recording a submission and reuses vertex bindings within each command buffer. Vertex, index and
uniform buffer lookups cache spans until pool registrations change.

`CG_VK_SPARSE_POOL` defaults to 1. Images track all slots referencing them. Pool sync
visits dirty slots in descriptor order and restores stand-ins only for bindings that
lost a view. Set to 0 outside strict IMPORT to scan the full table and reset all bindings.
Strict IMPORT always tracks these slots for on-demand preparation. Other modes still
apply registrations on idle submits so a later overlapping pool cannot change the
buffer selected for an earlier texel view.

`CG_CORE_ASYNC_PROFILE=1` reports submission ticket timing and guest submit, sync, readback and acquire
latencies every 120 presents. It defaults to off. GPU completion is timed at the first CPU observation of the
timeline. The profile records command-buffer end and driver submit separately.

Command-buffer end and queue submission use one FIFO worker by default in MIRROR mode.
Set `CG_VK_ASYNC_SUBMIT=0` to submit inline.
NVN translation, guest-memory reads, uploads and Vulkan command encoding still run on the submitting thread.
PS5 strict IMPORT records inline and issues parts asynchronously by default.

NVN queue submission makes work eligible to execute. It gives the CPU no completion or snapshot of buffer
contents. A guest that needs the old value must keep those bytes available until the GPU has consumed them,
typically by waiting for an NVN sync or by using a different range. CPU-cached guest mappings still follow
NVN's mapped-range flush and invalidate rules. The worker acquires the posted part after the producer's
release. Vulkan submission orders those earlier host writes before device access. Access through the original
imported pointer relies on the platform's coherence for that mapping. An unsynchronized overwrite can change
what the GPU sees with either submission path. Delaying issue
can make such a race easier to hit. Raw CPU loads of GPU-written bytes also require guest synchronization.

`nvnQueueFlush` returns immediately because posting work already wakes the worker. Presents and direct
queue users wait for earlier work to reach the queue. PS5 copies against direct imported buffers
follow the guest's NVN fence ordering. The memcpy fast path checks for renderer-managed image
writebacks and copied-buffer readbacks. These accesses take submit ordering. A fast copy holds an
epoch until its bytes and software marks are published. Image writeback drains copies from before
ownership became visible, then collects marks before merging guest and GPU pixels. Strict IMPORT
keeps the image ownership index incremental so fast copies can see it during recording.
Texture transfers keep their range checks and virtual texture mappings resolve under submit ordering.
Buffer bindings and backing still live through GPU completion.

Imported GPU writes retain their physical ranges through command completion. CPU payload reads
wait for the latest intersecting writer, and image preparation checks the mip and layer ranges it
will read. Owned image writeback submits a recording writer when necessary and orders its copy and
host write under the readback fence. Guest-synchronized memcpy resolves renderer-owned images and
pending readbacks directly, while explicit CPU invalidation also waits for imported buffer writers.
With `CG_VK_IMPORT_STATS=1`, memcpy totals sample one in 64 calls and report guest return addresses ranked by
sampled wait time. The slowest locked sample for each reports the copy spans, the first intersecting image-owned
physical span for each operand when available, and the combined hazard bits before and under submit ordering.

`CG_VK_ASYNC_SUBMIT_DEPTH` sets the PS5 strict IMPORT CPU FIFO depth from 1 through 24, including work the worker is issuing.
The default is 8. Command and staging retirement use GPU completion markers, as do batch descriptor pools
and versioned guest mappings. The async profile reports age at worker pickup, separate full and drain
waits, and their combined producer time in total and per present. The submit-phase profile attributes driver time and first queue entry for inline parts only.
PS5 strict IMPORT descriptor writes drain the FIFO through the last queued part that bound the destination
set. Desktop drains the full FIFO before descriptor replay. The submit profile reports
targeted and full recorder waits, bypassed FIFO work, GPU rotation waits, and the number and reason of
readback overlaps every 120 presents. `CG_WAIT_PROFILE=1` includes individual wait timings. For
recorder drains, the target, latest, and completed fields are FIFO work indices.
Diagnostic frame dumps, staging flushes that immediately need queue idle, and HOS with `CORE_GPU_ORDER=0`
use inline submission. Strict IMPORT on PS5 issues parts asynchronously by default. Set
`CG_VK_ASYNC_IMPORT_PARTS=0` to issue inline. Other platforms retain their existing defaults.
Encoding stays inline. The worker uses the same ordered FIFO and publishes issue only after the
driver accepts a part. Guest waits and resource reuse still require the GPU markers. The retirement
deadline (`CG_VK_RETIRE_TIMEOUT_MS`, default 2000) also bounds lack of progress in the strict IMPORT
issue FIFO. A stalled worker or rejected submission leaves its live resources quarantined. Strict
IMPORT issue-worker counts and wall time are in the periodic `import reasons` line.

`CG_VK_ASYNC_ENCODE=1` moves attachment preparation and encoding of eligible MIRROR batches onto the same
ordered worker. It defaults to off and can be used independently of `CG_VK_ASYNC_SUBMIT`. The producer builds
passes, collects dirty pages into staging and applies the registered descriptor pools. The worker owns the
scheduled records, bank words and indices the encoder reads, late texels, reachable lazy buffer uploads and
readback baselines. Pass-builder vertex streams and the backend programs' binding plans narrow those reads.
The combined per-batch budget is `CgCoreConfig.async_snapshot_bytes` (0 uses the kit default of 16 MiB).
HOS uses `CORE_ASYNC_SNAPSHOT_MB` to override it. Oversized or unreadable snapshots, unresolved program variants,
GPU readbacks that can change the encoder's inputs, frame dumps and upscaling use inline encoding.
An active exact-write MIRROR journal also requires inline encoding. Some GPU write ranges only become known
during encoding, and their publication rechecks live CPU dirty marks and copies guest bytes. Inline encoding
keeps that recheck before submit returns. Part submission can still use the FIFO after publication and recording.

The worker holds the prepared batch's pool, mapping and descriptor generation. A later operation that changes or
inspects that state joins the CPU job, and GPU work retires through the existing markers. Presents join the
encoder before submitting the copy. The async profile reports snapshot cost and size percentiles, fallbacks,
queue age, worker preparation and encoding time, and drain waits.

Device memory for everything else (copies, images, staging, the page table's slabs) comes from a block
sub-allocator (`vk_alloc`/`vk_free`, vk_dev.cpp): objects up to half a block come from 16 MiB device-local or 4 MiB
host-visible blocks per memory type (and buffer-device-address, mapped, optimal-tiling kind), larger ones get a
dedicated allocation; an empty block is freed at once. Images have a budget (integrated GPUs: a quarter of the device
heap, at most 1 GiB on a heap up to 16 GiB, else 2 GiB; discrete: half, at most 4 GiB; `CG_VK_IMG_BUDGET_MB`
overrides, 0 turns it off): at a batch's start, over it (or with the sub-allocator's memory past three times it),
images over CPU-visible pools that no descriptor holds, the GPU never wrote and no batch used for 60 batches are
destroyed, oldest first (made again from their storage on next use); an allocation that fails evicts any such image
idle for a batch and tries again. A pool copy or an image that still does not fit is remembered (`PoolBuf::fail_gen`,
`Vk::img_failed`) and not tried again (no wait, no eviction) until memory is freed: an image destroyed, a pool removed,
a block or dedicated allocation returned (`Vk::mem_free_gen`); its commands are skipped meanwhile and counted
(`CgCoreFrameStats.alloc_retries_skipped`, the buffer writes into it in `readbacks_dropped`). An image the GPU wrote
(an attachment, a copy's or a clear's destination, or a storage image a stage stores into through the pools: the
image its handle names where the CPU sees the handle, every registered storage image where it does not) is never
evicted, and the write tracking's pages do not upload it again over the GPU's texels (only `cg_core_written` does).
Pools are never evicted. Imported and placed pools are a dedicated allocation of
their own, outside the sub-allocator's blocks and counts (and so outside the budget's sum).

When a pool's buffer is made: a copy lazily, on the first command that names the pool's bytes as a buffer (texture-only
pools, NVN's compressible ones, never need one; `CG_VK_LAZY_POOLS=0` makes every copy at `cg_core_pool_add`), except
that with the guest page table (below, "Global memory") every pool that is not texture-only is made at
`cg_core_pool_add`: a shader reaches it through pointers it reads, with no command naming it. A copy of a CPU-visible
pool gets its bytes at once through a command buffer of its own, before it is published (its buffer set, its pages in
the guest page table): when the buffer for that upload cannot be had either, the copy is freed and remembered as one
that does not fit (above), and the pool stays without one, its images still following the CPU's writes. IMPORT's pools are always made at `cg_core_pool_add`
(a placed map copies the bytes and maps over them, which assumes the game does not use the pool yet). Either way the
buffer's device address enters the guest page table only after the GPU finished the work submitted before (KosmicKrisp
gives a command buffer the residency set of its submission time, without buffers made since).

MIRROR and IMPORT pools that use device-local copies share one initial-upload staging buffer per device.
It grows on demand up to 16 MiB. Each copy still waits for its standalone fence before the next chunk or pool
can overwrite those bytes. This keeps initial uploads independent of the frame staging ring. A failed device-local
pool allocation releases the idle buffer before retrying. Set `CG_VK_REUSE_POOL_UPLOAD=0` to allocate and free
the staging buffer for each pool. Direct imports and placed mappings do not use it.

For eager MIRROR copies, `cg_core_pool_add_group` can register up to 32 independent, page-aligned pools
with the same flags and at most 16 MiB combined. Each destination has its own range in the upload buffer.
One command buffer copies the group and one fence covers all copies before any GPU address is published.
The NVN queue can group across descriptor edits, stopping at writes, prepared imports and virtual pools.
Overlapping ranges, lazy copies and allocation failures retain the individual registration path.
Set `CG_VK_GROUP_POOL_UPLOAD=0` to disable grouping independently of staging buffer reuse.

`CG_MEM_AUTO` (the default) takes IMPORT on a unified-memory device that can import, MIRROR otherwise. Unified memory:
the device type is `INTEGRATED_GPU`, or the device has a single memory heap, device-local, with a memory type that is
`DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT`. Can import: `VK_EXT_external_memory_host`, or (macOS)
`VK_EXT_map_memory_placed` with `memoryUnmapReserve`. Apple M4 with KosmicKrisp (integrated, one 12 GiB heap, one type
with all four host and device bits) and lavapipe (a CPU device, one such heap) take IMPORT; the RTX 4060 of rea-msi
(discrete, a heap of its own) keeps MIRROR. hos/nvn: `CORE_MEM=mirror|import` forces a mode (the A/B), `CORE_MEM_PLACED=0`
(`CgCoreConfig.mem_no_placed`) keeps IMPORT to host-pointer imports. The core's start line names the mode and why;
`cg_core_mem_info` gives it and the pools by kind.

On macOS, set `CORE_MEM=strict` before guest boot to request `CG_MEM_IMPORT_STRICT`.
The HOS loader installs ordered guest memcpy and texel access before loading modules.
The backend uses host-pointer imports only, including on devices that support placed maps.
It requires `VK_EXT_external_memory_host` and stops submission if an eligible pool cannot
be imported or its GPU address cannot be published. Texture-only and GPU-only pools remain
eligible for their usual backing. The effective mode is `CG_MEM_IMPORT`;
`cg_core_import_access_enabled` distinguishes strict access. Core callers must order guest
CPU accesses through the import callbacks. Submission runs inline by default on macOS.
`CG_VK_ASYNC_IMPORT_PARTS=1` enables asynchronous submission of recorded command buffers.
Automatic selection and `CORE_MEM=import` retain ordinary IMPORT with fallback.

PS5 uses strict host-pointer IMPORT for CPU-visible buffer pools. Texture-only pools can remain
image storage, and GPU-only pools retain device storage. The VM checks the pool payload and its
aligned host span before RADV binds its pages. A failed eligible import stops submission and
logs the range and cause.

Imported buffer contents are read directly by the GPU. The independent image refresh merges
physical page ranges and fans every consumed mark out to overlapping cached images. Buffer
commands with known write ranges also invalidate affected subresources. When guest memory changes under
a rendered mip and layer, writeback preserves marked guest pages and exact buffer-write ranges, copies
the surviving GPU contents, then uploads the merged result. Imprecise shader writes only invalidate
guest-owned storage. Writeback includes the closure of physical aliases and processes them in render
order, including before a virtual remap. In-pass sampling refreshes dirty backing before the consuming draw.

Possible storage-buffer writes use the bound byte range and the shader's proven index bounds.
Storage texel writes use the resolved writable view. A dynamic handle can reach the registered
writable texel views. Only an unbounded physical pointer write can reach every imported pool.
A submission part appends physical writes to a bounded tail and coalesces sorted runs for
visibility. Reads check those runs and the remaining tail, and submission seals one exact union.
The recording directory holds up to 16 runs. Consolidation sorts only the bounded suffix, then
merges it into the existing sorted union using up to 60 KiB of reusable scratch. A bounded cache
skips repeated byte ranges within one part while the image layout, ownership and freshness
generations match. Maximum-end trees prune contiguous and split image subtrees that cannot overlap. A small cache of physical address
gaps skips image lookups while still publishing visibility ranges. Image creation, remap and
eviction invalidate the gaps. Cached views validate speculative changes on demand after the writer
completes. Strict IMPORT defers dirty images that would require waiting or cutting to their next possible
reader. With `CG_VK_EAGER_READY_IMAGES` (default 1 on PS5 strict IMPORT, 0 disables it), batch-start
pool sync and pass boundaries opportunistically upload small sets of already CPU-ready or
GPU-detilable dirty images when they fit in free staging without waiting or cutting; clearing all
dirty images skips per-draw view preflight. A resolved reader checks its pending views, and an
unresolved reader checks all candidates. `CG_VK_EAGER_SPECULATIVE_MIN_PASSES` defaults to 1.
It sets the minimum scheduled pass count for speculative detiles in an eager sweep.

`CG_VK_BATCH_IMPORT_DETILE` defaults to 1 for strict IMPORT. Detile jobs share 1 MiB scratch
chunks, with larger jobs taking a chunk of their own. The sweep groups consecutive mip and layer
copies to the same image. `CG_VK_SKIP_IDLE_MARKS` defaults to 1 for strict IMPORT and defers
polling image marks on submits with no draws, dispatches, transfers or passes. Explicit host writes
and pending image merges still run. `CG_VK_DEFER_IDLE_POOL_SYNC` defaults to 1 in all modes.
On submits without draws, dispatches, transfers or passes, strict IMPORT can hold queued
bindless changes. Other modes skip only an initialized sparse pool with no queued changes,
dirty images, pending merges or resets. Recovery and eviction pressure always force a sync.
`CG_MARK_SCAN_AVX2` defaults to 1 in AVX2 builds and vectorizes the clean-block test. Individual
bytes are still consumed atomically.

`CG_VK_FAST_TEXEL_WRITES` defaults to 1 in all modes. Strict IMPORT caches deduplicated pool
spans and pre-intersected image overlaps across unchanged texel, image and pool generations.
Other modes visit writable slots in descriptor order for dynamic handles. Once those writes
cover all live views, exact handles still invalidate watched descriptor inputs but skip redundant
range tracking. CPU uploads that restore any tracked bytes rearm copy tracking. Set to 0 to
use the full slot scan and track each exact handle separately outside strict IMPORT.
Geometry pre-stepping defers to the ordinary draw path while images are pending. A handle word
with a possible pending readback is unknown during no-wait preflight. The recording path closes
and drains the applicable readback before resolving the handle outside rendering. Uploads drain
overlapping copied-buffer readbacks before accessing guest backing. Shader buffer output that intersects
owned texels first materializes the affected ownership records.
Unchanged mip bytes skip staging. A single-level, single-layer pitch image can take an ordered
Vulkan copy directly from its import when its writer is still recording and the image has
no renderer-owned subresources. When a guest-backed block-linear 2D, 2D-array, or cube mip has an
in-flight writer, the built-in detile shader gathers each guest layer's GOB words into reusable
device-local scratch.
The ordered copy handles BC blocks and sub-word rows. Mips without pending writers still use the
existing staging path. Renderer-owned mips retain their merge rules, and explicit CPU reads wait
for visibility. Watch diagnostics leave the same GPU detile path active.
The periodic frame line reports uploads by cause.

Set `CG_VK_IMPORT_STATS=1` (default off) for periodic import and CPU wait totals. On strict IMPORT,
use `CG_CORE_SUBMIT_PROFILE=1` as well to enable diagnostic pool-use estimation and per-pool totals.
Reporting frames include the submit front half and its pass builder, present acquisition and queue
issue, eviction scan and drain, and an estimate of time outside the named encode scopes.
The `core: import encode split` line reports sampled pipeline, descriptor, dynamic state, draw command,
and input fetch costs. It also reports full memory upload time excluding mark collection and the
command-buffer tail before submission.
The `core: import pool` line reports dirty and changed texture and sampler IDs, descriptor elements
replayed, unique and emitted, and time preparing views, replay CPU work and
`vkUpdateDescriptorSets`. Sampled record timing includes pipeline and descriptor work, draw commands,
and guest input fetches for storage, texels, handles, and program views. The HOS line reports a per-frame sample of mutex wait.
Its 600-frame memcpy caller table ranks sampled
mutex time by native thread ID and guest return address. The caller amounts are sampled and
bounded by the table's capacity. They are thread time and can overlap the renderer's wall time.

Ordinary IMPORT uses pool and global dependencies by default. Set `CG_VK_IMPORT_RANGES=1`
to track pending GPU writes by physical byte range. This can reduce CPU waits but increase
frame-time variation under GPU load. CPU descriptor and index reads check the current
recording and unretired submissions. Storage buffers use proven
shader write ranges or the full bound view. Storage texels cover all writable views, or use a
global dependency with `CG_VK_FAST_TEXEL_WRITES=0`. An unbounded write or pressure on the 3 MiB
ledger budget covers the whole command part conservatively. With `CG_VK_IMPORT_STATS=1`
the range counts, sort time, peak bytes, budget hits and cuts are reported every 600 presents.

PS5 strict IMPORT uses coarse pool writer sequences by default. A periodically recorded exact probe
promotes a pool when a read proves finer tracking could avoid a part cut. The earlier coarse sequence
remains valid through its GPU completion. The ledger caps retained interval buffers and temporary
growth at 3 MiB, falling back to a conservative sequence on pressure. Set `CG_VK_COARSE_LEDGER=0`
for the uncapped exact ledger used by other configurations.

PS5 strict IMPORT batches normal image eviction scans and waits until at least 1 MiB of idle
images can be reclaimed before draining the queue. The budget and immediate allocation-pressure
reclaim are unchanged. Set `CG_VK_IMPORT_EVICT_BATCHING=0` to use the original scan policy.

Strict IMPORT writes back eligible owned color images directly on the active command buffer
(linear image-to-buffer copy or `import_retile.comp` compute retile) instead of stalling for a
CPU readback when no CPU-changed subrange merge is pending. Set `CG_VK_IMPORT_GPU_RETILE=0` to
force the CPU writeback path.

IMPORT stats log ledger decisions every 240 presents. Pending dependencies can already be complete
at the driver poll. The sampled possible extra cuts compare only fully tracked probes, and the cuts
counter records the actual cuts. The same cadence reports one frame of eager-writeback observations.
Fence rows sample the batch completion points, including the tails that publish events and reports.
Explicit-read and GPU-alias rows sample observed backing accesses. Bytes are unique physical storage
footprints at each point, including layout padding, and jobs are distinct owned mip and layer records.
Direct, tiled, and CPU labels describe candidate copy routes. The observation issues no copies.
The strict IMPORT CPU report includes backend wall time, image preparation, hashing and writer waits.
The GPU total is harvested from completed command parts. The writer report counts timed parts,
including those from earlier batches. `CG_VK_PASS_PROF` also times strict IMPORT detile and transfer.
`import reasons` attributes cuts and actual waits to their caller on each reporting frame, including
speculative, exact, mixed and ownership image paths. It also reports tiled mips, scratch bytes and
capacity, and how many tiled mips used padded rows or came from exact invalidations.
Its companion detail line charges time to the innermost measured category. Recording and descriptor
fetches are timed on roughly one in sixteen draw and dispatch records of the logged frame. The
writer line independently samples about one in 64 writer publications, including those outside the
draw loop, and attributes nested image lookup and fan-out to a separate bucket. Run sort and merge,
submission phases, waits, marks, image sync and pool-use estimation are timed across the logged
frame. Capacity reports cover retained intervals, merge scratch and tree storage. Tree visits count
search work. Trees only rebuild after the image index changes, and reuse capacity. The writer line
reports tree rebuilds and capacity growth, entries passed to sorting, word visibility cache hits and
misses, and direct image copies. The first image cut on a profiled frame identifies an upload or
ownership writeback. The work line also reports exact interval growth copies and sealed entries,
handle reads and pool hint hits, inline and total descriptor reads, recovered descriptor hits,
and command parts and logical batches.

CPU encoder fetches wait for covering part markers and for overlapping copy readbacks to merge.
Transfers and bound storage writes track direct backing, including placed buffers and overlapping
imports. Imported handles can read a uniform word if no pending GPU writer can reach it. The
per-part cache stores that visibility decision. The encoder still reads the live bytes, and
overlapping GPU write publication invalidates the decision. If an encoder fetch needs the recording
part's results, it submits that part first.

`CG_DIAG_POOLS=1` enables Vulkan pool diagnostics (default off). Each physical pool registration logs its
guest address and size, requested and selected modes, buffer backing, and the host-import result or rejection reason.
Virtual pools resolve through physical registrations. In MIRROR, `host-import=candidate` means the allocator's
read-only eligibility checks, the host-pointer memory-type query and the external buffer's bind requirements passed.
The check creates and destroys an unbound Vulkan buffer without device-memory allocation, GPU pinning, page protection
changes or submission.

Pool traffic reports carry cumulative byte and wait counters for that registration. Initial materialization copies have
their own counter. `mirror-bytes` counts buffer refreshes, including exact writes. Overlap events name the upload pool
and the pending readback's intersecting range. The wait counters cover CPU waits for those overlaps. GPU ordering
that avoids a CPU wait leaves the counters unchanged. Every 120 batches and at shutdown, the report includes
up to eight changed pools, prioritizing pools with overlap waits, then mirror bytes copied in that window.
Individual overlap messages are limited to eight per window. Pool removal requests log final traffic. The totals count held imported
pool bytes and rounded span bytes, including any spares, and current and peak dedicated allocations for imported or
placed pools. The PS5 allocator reports the count of unique backing units held by live imports.

`CG_DIAG_WATCH_RANGES=1` reports dirty queries and image upload activity every 120 presents.
It prints class totals and up to eight ranges. Image cadence compares staged texels at each mip.
The diagnostic is off by default.

Sampling block-linear storage directly in translated shaders is a separate option. It would
require handling filtering, mip selection, image formats and image operations for those descriptors.

How a pool is backed (vk_mem.cpp), first that works:

1. A placed map (macOS only, the pool on whole host pages: address and size multiples of
   `minPlacedMemoryMapAlignment` and the host page, 16 KiB on the M4, and its guest pages committed read-write in the
   platform's memory): an allocation of the pool's size gets the pool's bytes, then the driver maps it over the
   pool's pages, which it replaces. Whole host pages only, so no neighbour's bytes move while another thread may write
   them. The write watch (page protection) is told the new pages are written (`plat_mem_prewrite`); its next query arms
   them again. Linux's watch (userfaultfd, PAGEMAP_SCAN) does not follow the driver's mapping, so placed maps are not
   taken there.
2. A host-pointer import of the host pages around the pool (`minImportedHostPointerAlignment`, at least the host
   page): the buffer is the pool's size, bound at the pool's offset in the import (an offset that breaks the
   buffer's alignment falls to 3). Pools sharing an edge page import it twice (allowed). The pages are made writable
   first (`plat_mem_prewrite`: the watch disarmed over them, counted written once): KosmicKrisp imports a page that is
   read-only at the time (an armed one) as one whose GPU writes never reach the CPU, while protection changed after the
   import works both ways (probed 2026-12-01, M4: 20 arm, write, GPU read, GPU write rounds).
3. A device-local copy, as in MIRROR.

Coherence (Vulkan's rules, though Apple's memory is coherent anyway): the pools' memory types are
`HOST_VISIBLE | HOST_COHERENT`. The CPU's writes before `cg_core_submit` need no barrier (a queue submission makes host
writes visible to the work it submits). Each IMPORT batch ends with a barrier from every command's writes to
`HOST_READ | HOST_WRITE`, so after its fence the CPU reads what the GPU wrote. Unlike MIRROR, a CPU write reaches work
already submitted that has not run yet: the console's own behaviour, which games order with their syncs.

Release (`cg_core_pool_remove`) covers the latest submitted batch, including core uploads and descriptor
preparation. A device copy leaves the live caches immediately. Its buffer, views and images stay on the
retirement list until the batch timeline passes the fence. A presented image also waits for the separate
presentation fence. Descriptor replacements go through the normal set rotation or wait before the next
batch uses them. A page-table unmap or virtual remap preserves the old root and any changed tables
while submitted batches can still read them. Later batches see the new mappings, and the old table
storage and retired pools are reusable after their completion marker. A failed snapshot allocation
falls back to waiting for the last already-submitted reader. Completed readbacks land in order.
Pending readbacks into the removed range are canceled when its guest storage is returned.

Placed maps wait for the fence before returning the guest pages; undoing a placed map restores the pool's last
bytes to fresh guest pages. `CG_VK_DEFER_POOL_RETIRE` defaults to 1 and defers retirement for both device copies
and imported pools. A deferred imported pool is re-adopted without waiting when re-added at the exact same
address, size, and flags while its guest pages are unchanged, and is drained and released before guest mapping
changes (`commit`, `decommit`, `protect`) or non-matching overlapping re-imports proceed. Set
`CG_VK_DEFER_POOL_RETIRE=0` to wait at removal for device copies and imported pools as well. The fence coverage
applies in either case. With `CG_CORE_SUBMIT_PROFILE=1`, the submit profile includes cumulative blocking retirement
waits and their time, cumulative deferred retirements, the current and peak retirement list length, and cumulative
GPU page-table snapshot fallback and upload retry waits.

Measured (M4, KosmicKrisp, 2026-12-01, a 64 MiB GPU copy, best of 5): from imported pages 1.87 ms, from placed memory
1.85 ms, from device-local memory into host-visible 1.83 ms: the same memory.

Raging Loop's route on the M4 (KosmicKrisp, 7201 frames, 120 s; measured before main's sub-allocator, lazy pools and
page table were merged in; the game paces itself at 60 fps, so the present interval is 16.7 ms in both modes;
`CG_DIAG_POOLS=1` logs every pool as it comes): 18 pools, 14 imported, 3 placed, 1 GPU-only copy; 10 removed during the
route. The pictures match: nxnative's reference frames against the closest shot give the same differences in both modes
(0.01 to 4.76 with a shot every 20 frames; with one every 40, mirror and import alike 0.01 to 6.07, the animated frame
360 between 2.6 and 3.7 from run to run).

| Mode | Buffer uploads | GPU time a frame | Frames over 25 ms | CPU (user + sys) |
|---|---|---|---|---|
| mirror (`CORE_MEM=mirror`, 2 runs) | 0.21 MiB a frame (2.1 GB in the run) | 0.81, 0.82 ms | 9, 19 | 21.8, 20.2 s |
| import (default, 4 runs) | none | 0.84 to 1.13 ms | 7 to 119 | 18.3 to 28.3 s |
| import, host-pointer imports only (`CORE_MEM_PLACED=0`) | none | 1.25 ms | 36 | 30.8 s |

Runs of one mode spread widely (other work on the same machine), more than the frame-time difference between the
modes: the import saves the uploads; its GPU time a frame tended higher (3 of 4 runs about 1.0 to 1.1 ms against 0.8),
not yet explained (the end-of-batch host barrier left out: 1.07 ms, no change), and the presents keep 60 fps in both.

Why the mirror on a discrete GPU (rea-msi, RTX 4060 Laptop, Windows 11, 2026-11-29; an engine-only probe, 64 MiB
copied by the GPU into device-local memory, best of 5):

| GPU reads from | ms | GB/s |
|---|---|---|
| imported guest pages (`VK_EXT_external_memory_host`) | 5.40 | 11.6 |
| a host-visible shadow buffer | 5.40 | 11.6 |
| device-local memory | 0.58 | 107 |

Imported or host-visible memory is read across PCIe every time the GPU reads it: 9.3 times the cost of device-local
memory. With the mirror a page crosses PCIe once per CPU write (the CPU copy into the staging ring: 5.2 ms for 64 MiB;
into the BAR-mapped device-local heap 7.1 ms). The import is for unified memory, where those numbers turn around.

`CG_VK_COMPACT_CACHE_IO=0` restores the old in-memory pipeline-cache input buffer and heap-backed cache saves.
By default the kit releases the input after Vulkan consumes it. Where writable file mappings are available, Vulkan
serializes directly into a temporary cache file, which replaces the previous file after a complete save.

### Keep-on-use prebuild

The policy is on by default for a configured cache directory when guest memory is imported (CG_MEM_IMPORT: unified-memory hosts such as macOS and PS5) and off for MIRROR, whose hosts keep the GPU copies in separate memory. `CG_VK_PREBUILD_RESIDENCY=1` or `=0` forces it either way.
Prebuild always retains compute programs. It warms graphics programs and pipelines drawn in previous
runs while there is memory headroom. Other graphics builds populate the cache and release their unpublished objects.
If the guest registers a program during prebuild, it adopts that program. A draw waiting for a concurrent prebuild
takes the pipeline it creates. A completed speculative build that already released its object is restored on first
demand, and the draw waits. Once the guest registers a program or requests a pipeline, it stays resident through
shutdown. Stand-ins still cover ordinary asynchronous requests for unseen graphics work.

`CG_VK_HISTORY_HEADROOM_MB` sets the floor for retaining more previously used graphics during prebuild.
It defaults to 4096 MiB of commit headroom on Windows and 2048 MiB of available memory on Mac and Linux.
Mac also stops when the system reports warning or critical pressure. Zero bypasses the check. The guard samples
every 32 history candidates and stops additional retention for that prebuild. Already retained objects, new
requests and compute programs continue as usual.

The use manifest keeps up to 8 MiB and 16,384 entries, evicting the least recently observed entries first.
It is saved periodically and at shutdown. On devices with `VK_KHR_pipeline_binary` the shader and pipeline identities key captured binaries. Otherwise each
graphics or compute pipeline file seeds a short-lived `VkPipelineCache`. Shader objects use the shader binary bank.
A pipeline file holds up to 16 MiB of checksummed data. A failed check or cache read is a cache miss.
Inactive pipeline-store directories are removed after 30 days without use.
`CG_VK_RESIDENCY_REPORT=1` adds distinct restore counts, cache-hit timings and macOS prebuild heap samples.

## Virtual pools

NVN's virtual pools have no memory of their own: `MemoryPoolMapVirtual` maps their 64 KiB pages to pages of physical
pools, and remaps or unmaps them at run time. Orbitals (Unreal, NVN 2) makes one physical pool of 200 MiB (flags
0x18c: CPU-visible, GPU_NO_ACCESS, COMPRESSIBLE) and maps it whole into a virtual pool. A virtual pool is added with
`CG_POOL_VIRTUAL` (the back end never sees it: no memory for it) and its mappings come with `cg_core_pool_map`.

The core keeps the map (`VirtMap`, virt.cpp: runs of virtual pages, neighbours that continue each other merged) and
resolves every GPU address that reaches it through it before anything else looks at it: the recordings of a submit
(copied only when they name a virtual address), the texture entries, presents and reads. So the pass builder's
dependencies, the back end's pools and images, the write tracking, the uploads, the readbacks and the write-backs all
see the physical pages' addresses, and a texture in a virtual pool is an image over the physical pool's CPU-visible
pages: the CPU's writes there upload it again, as for any image. Two virtual addresses of one page are one address.

- A virtual or physical pool registered again at the same base is one pool until its last owner is removed. It keeps
  the size and flags of its first registration; another size or flags is logged.
- A bound range (vertex, uniform, storage buffer) is cut to its run; an update, copy or fill over several runs becomes
  one record per run. An image across runs mapped apart, and any address in pages not mapped, keeps its virtual
  address: it is in no pool (as on the console, where nothing is there), counted and logged once.
- A texture entry over a virtual pool is kept as the front end gave it and given to the table again, resolved, when
  pages under it are mapped again. A bound range carried over batches keeps the address it was resolved to.
- The guest page table (below) maps each mapped virtual page to the device address of the page it maps, so pointers
  into a virtual pool that a shader follows reach the physical pool's memory (its copy made at the mapping, unless the
  virtual pool is texture-only). A pool removed unmaps the virtual pages mapped to it first.
- `cg_core_pool_resolve` gives a front end the physical address (hos/nvn: the CPU side effects of commands that name
  virtual addresses). hos/nvn logs the pools, the first MapVirtual requests and the textures registered in virtual
  pools.

Not done: sparse images whose pages are mapped apart (each image must lie in one run), a capture's record of the
mappings.

## Programs and pipelines

`cg_core_program` copies the stages. Background workers translate them (`gfx/shader`, depth mode from
`cg_core_depth_mode` as it was when the program was added) and ask the back end to build the program object. A program is known
by a hash of its stages' keys (`cg_shader_key`) and its depth mode: the same stages added again are the same program,
translated once. Where the device has shader objects
(`VK_EXT_shader_object`) with every state dynamic, that object is the whole pipeline: its key is the stages' keys and
nothing else. A draw whose program is not ready is skipped and counted; `sync_pipelines` builds on the submitting
thread instead (replays, shots). A vertex stage that tessellation or geometry follows is translated without a point
size (`CgShaderStageInfo.point_size < 0`; MoltenVK reads the control stage's inputs from the wrong place otherwise).

For asynchronous Vulkan builds, `CG_CORE_PROGRAM_WORKERS` sets the number of
background workers (1 to 8). The desktop default is one per four usable logical
processors, rounded down and limited to 1 through 4. PS5 defaults to one. Set it
to 1 for serial background builds. Synchronous cores retain a single worker.
Workers claim queued programs in registration order. A synchronous request can
take an unclaimed program or wait for its owner. The renderer joins the workers
before releasing program objects. If no worker starts, registration builds inline.

Devices without shader objects (KosmicKrisp and MoltenVK on the Mac; Metal later) take pipelines (`pipeline.h`,
plan 2.5 and 2.9), and so does any device with `CgCoreConfig.pipelines` (hos `CORE_PIPELINES=1`, the A/B):

- The key (`PipeDesc`) is the program, the topology class, the attachment formats and only the state the device
  cannot set dynamically (`PS_*`, from its extended dynamic state 3 and dynamic vertex input features): the vertex
  layout, blend, write masks, polygon mode, sample count, alpha to coverage, depth clamp. `pipe_normalize` clears what
  the device sets dynamically and what no live attachment or vertex input uses, so equivalent draws hash the same.
- One thread builds them in the order asked; the drawing thread only looks up and skips the draw (counted:
  `pipeline_waits`, `pipeline_wait_ns`) while its pipeline is being built, or with `sync_pipelines` builds it itself.
- The driver's pipeline cache is kept in `<cache_dir>/pipelines-<device>.bin` (vendor, device, driver version and the
  cache UUID in the name), written within 10 s of new builds and at the end, read at the start.
- The fault table: each build writes its key (the program's stage keys and the state, not the run's program id) to
  `pipeline-building-<device>.t<thread>.txt` first and removes it after. A file left at the start names a build the
  last run did not come back from: a driver crash, or the game closed meanwhile. The key goes into
  `pipeline-suspects-<device>.txt` until a build of it returns; left a second time, it goes into
  `pipeline-cold-faults-<device>.txt` and is never built again on that driver (the draws skip). A build asked for
  without the program's key is not covered, and older versions' `pipeline-faults-<device>.txt` (keys with run-local
  ids) is not read.
- The log line `core: pipelines (...)` counts the built, failed, faulted and waited-for ones and the build times.
- Stand-ins (below) draw while a pipeline builds when the device keeps the vertex layout in the key.
- Integer colour targets: NVN writes a pixel stage's register bits to an integer target whatever the stage computed,
  and the translation's outputs are float by default, which Vulkan leaves undefined into an integer attachment
  (KosmicKrisp wrote zeros: Orbitals' lighting channels, an R8UI copy of the stencil, stayed 0 and no deferred light
  lit anything). Both the pipeline path (`vk_fs_typed`) and the shader-object path (`vk_sh_typed`, rebuilding the
  linked `VkShaderEXT` set per colour-type mask and caching it in `sobin`, warmed by prebuild) derive the typed pixel
  SPIR-V by rewriting the base float SPIR-V (`cg_shader_int_outputs`, disabled by `CG_SHADER_NO_INT_REWRITE=1`) and
  fall back to `stage_typed` when NaN guards or unsupported forms require full translation (`format_color_type` gives
  a format's class).
- `gfx/tests/t_core_pipe.cpp` checks the policy without a GPU: normalisation, the asynchronous and synchronous
  builds, the cache blob, the fault table, the stand-ins' key and their Pipelines.
- The log line also says how many pipelines the driver found in its cache and how many it compiled (Vulkan 1.3's
  creation feedback; MoltenVK and lavapipe keep nothing in theirs).

Raging Loop's route (7200 frames: title, new game, tutorial, prologue; 2026-11-30), asynchronous builds, the 17
pictures against nxnative's reference frames within 40 frames each (mean absolute difference at 480x270, 0.01-4.7 of
255, the largest an animated date card), on every device below:

| device, path | pipelines built | slowest build (cold / warm cache) | draws skipped | GPU ms per frame (median) | frames over 25 ms |
|---|---|---|---|---|---|
| RTX 4060 Laptop, shader objects | - | - | 4 | 1.77 | 11, 13 (two runs) |
| RTX 4060 Laptop, pipelines (`CORE_PIPELINES=1`) | 7 | 39.4 / 4.2 ms | 7 | 1.77 | 12, 12 |
| M4, KosmicKrisp (pipelines) | 7 | 25.8 / 0.9 ms | 8 | 0.93 | 9, 12 |
| M4, MoltenVK 1.4 (pipelines) | 7 | 103 ms / (its cache saves no data) | 11 | 2.10 | - |

Raging Loop draws with seven pipelines, all in its first frames, so the path costs it nothing measurable; the long
frames are the same in every run (the title's load at frame ~1300 up to 139 ms, and the scene changes). The Mac was
shared with other builds: its times are not a measurement of the Mac. On the Mac the route runs at the 60 fps limit
(presents 16.7 ms apart on average). The skipped draws are the first frame's, before their pipelines or programs are
ready. Stand-ins do not change that (measured below: each of those draws is the first of its program and state, so its
stand-in is as new as its pipeline); a prebuild does.

### Stand-in pipelines

On the pipeline path of a device that keeps the vertex layout in the key (no `VK_EXT_vertex_input_dynamic_state`:
KosmicKrisp, MoltenVK), a draw whose pipeline is still being built draws with a stand-in instead of skipping: a pipeline
made for its program and key without the vertex layout (`pipe_standin`), whose vertex stage is the translator's
vertex-pulling form (`CgShaderStageInfo.vertex_pulling`; gfx/shader/README.md, "Vertex pulling"). One stand-in serves
every vertex layout of a program and state.

- Programs (`program.cpp`): with stand-ins on, a vertex stage that reads attributes is translated a second time,
  pulling (`Program::vs_pull`); the back end makes a second stage set from it (`VkProg::pull`: the pulling stage with
  the pixel stage, or with the geometry emulation the pulling storing stage alone). A set past the device's push
  descriptors or storage buffers a stage, or a refused translation, leaves the program without one
  (`Program::standin_why`); a native geometry stage has none (its draws skip as before).
- The draw (`vk_exec.cpp`): the real pipeline when it is ready; else its stand-in when that is (a Pipelines of its own,
  `Vk::standin_pipes`, with its own build thread and fault table, the driver's cache object shared, saved with the
  real ones'); else it skips. A stand-in draw binds no vertex buffers: each pulled attribute's stream goes to bank
  254's A<sub>k</sub> as a storage buffer, bound from the storage alignment below its start (the rest in the layout
  block's word 1), at most `maxStorageBufferRange` and never past its pool; the layout block (format word, offset,
  stride, divisor, bound bytes) is written per draw into the staging ring; descriptors are pushed every stand-in draw.
  The geometry emulation's storing draw takes the stand-in the same way.
- Device needs: the pipeline path and `shaderDrawParameters` (the per-instance element reads `gl_BaseInstance`).
  The translation decorates the pulled streams and the layout block NonWritable, so the vertex stage reads them
  without `vertexPipelineStoresAndAtomics`. Without them, no stand-ins.
- Instance-rate divisors above 1 go into the real pipelines and the dynamic vertex input too, where the device has
  `vertexAttributeInstanceRateDivisor` (`VK_KHR_vertex_attribute_divisor`, else the EXT); before, real pipelines
  advanced such a stream every instance while stand-ins honoured the divisor.
- Switches: `CgCoreConfig.no_standins` (hos `CORE_STANDIN=0`), `standin_only` (`CORE_STANDIN=only`: the real
  pipelines never asked for, every draw with a stand-in takes it, built on the drawing thread: the check that pulled
  draws are right).
- Counters: the frame line's "drawn by a stand-in", the `core: pipelines (...)` line's stand-ins built (compiled,
  failed) and draws drawn by one.
- Tests: `t_core_vk` draws two vertex layouts (an interleaved stream bound 4 bytes past an aligned address, RGB32F
  with its default w and RGBA8 unorm; an indexed draw with a base vertex and a per-instance colour from base instance
  1) through the real pipelines and through stand-ins only: the same picture, every texel, on KosmicKrisp, MoltenVK and
  lavapipe (with `pipelines`); and the geometry emulation's storing draws through stand-ins, the same picture as
  without. `t_core_pipe`: the key, one stand-in for two layouts, no cache file of their own, their counts.

Measured on Raging Loop's route on the M4 (KosmicKrisp, 7200 frames, 2026-11-30; pictures against nxnative's
within 0.01-4.75 of 255 in every run):

| run | first frame: draws skipped of 11 | pipelines built (compiled) | stand-ins built (compiled) | draws by a stand-in |
|---|---|---|---|---|
| cold cache, stand-ins off (`CORE_STANDIN=0`) | 10 | 7 (7) | - | - |
| cold cache, stand-ins on | 9 | 7 (7) | 7 (7) | 0 |
| warm cache, stand-ins on | 7 | 7 (0) | 7 (7) | 0 |
| `CORE_STANDIN=only` | 0 | - | 7 | every draw (median GPU 0.94 ms a frame against 0.85) |

Raging Loop draws each program with one vertex layout, so every stand-in is as new as its pipeline and none drew in
play; `CORE_STANDIN=only` shows the pulled draws right across the route. What empties the first frame is the prebuild
(next section).

## The manifest and the offline prebuild

The core records, on every device, what it was asked to build: `<cache_dir>/manifest.txt` (`manifest.h` has the
format: one line a program, its stages by content hash with the binaries in `<cache_dir>/stages/`, and its depth mode,
the one translation input that is not the host's; one line a draw state, the pipeline key before the device's
normalisation: only dead state cleared, with the primitive the stage set and topology class come from). It is
appended to, never rewritten, deduplicated within and across runs, versioned (`cradlegfx-manifest 1`), and merged by
taking the union of entries (`manifest_merge`, `x_core_prebuild merge`). A `#first-ms <ms> <entry>` comment
records milliseconds since the manifest opened, at guest program registration or first draw-state use. Only a new
minimum is appended. Older readers ignore the comments. Untimed entries acquire times when observed in play.
Replay preserves the recorded times, including unknown ones. Programs are written by the build workers,
draw states by the drawing thread when the bound state changed (a lookup), written at a present at most once a second.
`CgCoreConfig.no_manifest` disables collection for a direct core caller. HOS defaults to `CORE_MANIFEST=1` (programs and draws).
Use `CORE_MANIFEST=programs` or `CgCoreConfig.no_draw_manifest` to keep only program collection active. This
skips draw-key tracking and draw imports while preserving existing draw entries for replay. A first run with an
empty cache records stages for subsequent startups. Use `CORE_MANIFEST=0` to disable both kinds of collection.
Prebuild can still read an existing manifest. The translation and shader object caches operate independently. The submit profile counts draw-key checks and draw sites with collection disabled.

The translation cache stores successful SPIR-V and reflection under `<cache_dir>/translations-v2`. Entries are
keyed by the guest stage, translator version and switches, GPU capabilities, stage options and answers. Corrupt,
incomplete or missing entries translate again. The core writes at most 16 MiB per entry and keeps all valid entries
until the directory is removed. It is safe to remove while the game is closed. Set `CORE_TRANSLATION_CACHE=0`
(HOS) or `CgCoreConfig.no_translation_cache` to bypass reads and writes. Translations with custom IR hooks
bypass the cache because the hooks can depend on game state.

`cg_core_prebuild` builds a manifest's programs (translated with this device's host answers) and, for each draw state,
the pipelines and stand-ins this device's draw would ask for (normalised for it: `vk_prebuild_draw`). The results
populate the core's `pipelines-<device>.bin`, the driver's disk cache, and on a
device with shader objects the binaries the driver compiled them into: `<cache_dir>/shaders-<shaderBinaryUUID>-<version>/`
(`vkGetShaderBinaryDataEXT`; the core makes shader objects from them when it finds them, else from the SPIR-V and keeps
the result; `no_object_cache`, hos `CORE_OBJECT_CACHE=0`). That last one matters for RADV: its shader objects never go
through a cache (`radv_shader_object.c`), so with shader objects Mesa's disk cache stays empty and the binaries are
what a prebuild can hand over. A program whose build two runs did not come back from is never built again on that
driver (`prebuild-building-<device>.txt`, then `prebuild-suspects-<device>.txt` and `prebuild-faults-<device>.txt`: once
may be the game closed meanwhile), pipelines have their fault table as ever.

Full background replay shares the program workers with live builds. Each worker checks the guest queue before
taking another manifest program. Draw states replay in order after the programs are ready. With residency enabled,
only the initial retained compute programs run in parallel, keeping speculative graphics lifetimes and memory
checks ordered. Opening replay, blocking calls, custom shader hooks and single-worker configurations stay serial.
Set `CG_CORE_PROGRAM_WORKERS=1` to compare with serial replay.

Parallel replay requires a writable `prebuild-parallel-<device>.txt` marker in the cache directory. If a process
exits during parallel builds, the next full replay runs serially with per-program markers. This avoids blaming
every in-flight program for a single crash. A completed serial retry clears the parallel marker.

Shader objects cover graphics stages only. Compute programs and geometry emulation still create compute pipelines.
With a cache directory and shader objects, the core keeps these pipelines in the same per-device, per-shader store
as IMPORT. Without residency, compute uses a per-pipeline `VkPipelineCache` and `no_object_cache` disables this
store. With residency, a driver that accepts captured binaries but still requests compilation falls back to
the per-pipeline cache instead of repeatedly capturing the same binaries. Pipeline mode without residency
continues to use the shared driver cache.

- Offline (the point of it): `gfx/tests/x_core_prebuild build <manifest> <out-dir> [--icd <json> | --driver <library>]
  [--ps5] [--pipelines]` makes the core's device on the chosen driver and prebuilds into `<out-dir>`, which the title's
  core then takes as its cache dir. `--ps5` applies the console's driver preset (`gfx/driver/preset_ps5.txt`: the
  driver switches, `MESA_SHADER_CACHE_DIR=<out-dir>/mesa-cache`, the 4 GB limit) and `MESA_DISK_CACHE_DATABASE=1`,
  the console's format. It runs the prebuild in a child process and starts it again when it dies, the fault tables
  naming what it was building. A PS5 build with `--pipelines` also adds the indirect normalizer and IMPORT detiler
  to the target cache. Use `--builtins-only --once` with `--pipelines` to refresh just these helpers in an existing
  cache. Use the same residency setting and driver preset when preparing and using the cache. A second
  `--builtins-only --once` run with `CG_VK_CACHE_ONLY=1` checks that the target driver can load both helpers
  without compiling. `x_core_prebuild list` says what a manifest holds.
- Stage files are checked against their keys when recorded, copied, and loaded. To make a clean copy of a
  recording, run `x_core_prebuild sanitize <manifest> <out-dir> [<stage-hash>...]`. It drops programs with
  missing or mismatching stages, programs referring to any explicitly listed stage hashes, and their draws.
  Use explicit hashes for bad code from older recordings that was already corrupt when it was hashed.

- At startup, the core prebuilds the existing cache manifest on a low-priority background thread. Set
  `CgCoreConfig.prebuild` to `CG_PREBUILD_OFF` (HOS `CORE_PREBUILD=0`) to disable it.
  `CORE_PREBUILD=opening` selects entries first needed strictly before
  `CORE_PREBUILD_UNTIL_S` (required, positive whole seconds). An unset or invalid cutoff disables opening
  prebuild. Programs and draw states share one first-use order, with
  programs first on ties. Untimed entries stay eligible for full prebuild only. Run the opening once with manifest
  recording enabled to give an existing cache times. The cutoff selects entries from earlier runs and does not
  impose a deadline on this run. The startup worker runs below normal priority on Windows and macOS. The
  `core: prebuild of` line reports selected entries, programs built, draw states ready or skipped, and wall time.
  Shader-object devices can skip every draw state because the program build already prepares their shaders.
- Tests: `t_core_manifest` (no GPU: a draw key's text both ways, writing with deduplication within and across runs,
  reading with the stage binaries, another version refused, malformed lines skipped, merging two runs and merging
  again adds nothing); `t_core_vk` records a manifest, prebuilds into a fresh cache dir (1 program, 2 pipelines and a
  stand-in on KosmicKrisp), prebuilds again from that dir (nothing compiled, the cache file the same size; with shader
  objects on lavapipe: every stage from the kept binaries) and draws from it the same picture.

### Cross-host translation banks

The manifest and guest stage files can come from any host. A bank can share entries across targets that differ only
in declarations rewritten at load time or in capabilities irrelevant to the stage. The remaining lowering and
interface choices are keyed by the effective host description. Start with a named preset when the target device is
unavailable:

```text
x_core_prebuild presets
x_core_prebuild translate <recording>/manifest.txt <work-cache> --host steam-deck
x_core_prebuild export-bank <work-cache> <portable-dir>
x_core_prebuild import-bank <portable-dir> <target-cache>
```

Preset data and revisions live in `translation_presets.cpp`. Changing a translation field changes the profile stamp
and the affected stage keys. The preset name and revision identify the published data. Compatible named and live
profiles share entries through the same keys. Named presets use the translator's default switches. Add `--pipelines`
or `--no-standins` to `translate` when the target uses those settings.

| Preset | Reference |
|---|---|
| `nvidia-ada` | RTX 4060-class proprietary driver on Windows and Linux. The Windows laptop run confirms storage limits, shader objects and optional atomics/barycentrics. The Linux reference is the RTX 4060 [laptop](https://openbenchmarking.org/s/NVIDIA%2BGeForce%2BRTX%2B4060%2BLaptop%2BGPU%2B512MB) and [desktop](https://openbenchmarking.org/s/NVIDIA%2BGeForce%2BRTX%2B4060%2B4GB) Vulkan reports. |
| `radv-rdna2` | Desktop RDNA2 baseline from the Van Gogh and gfx1013 RADV translation capabilities. A desktop Navi 2x capability dump is still needed. |
| `radv-rdna3` | Navi 31, RX 7900 XTX with Mesa 26.0.6. [Vulkan capability dump](https://gist.github.com/Patola/27a40d67ab63e2128feb23ce055e0ee3). |
| `steam-deck` | Van Gogh with Mesa `5c65d4fc31`, the Steam Deck Vulkan capability dump in Hookshot's cross-host bake. |
| `apple-kosmickrisp` | Apple M4, using the recorded Metal pipeline and pool limits and [Mesa's feature table](https://chromium.googlesource.com/external/gitlab.freedesktop.org/mesa/mesa/%2B/ae820e242697ab7e8de3d3652cfd7188267a10b4/src/kosmickrisp/vulkan/kk_physical_device.c). |
| `apple-moltenvk` | Apple M4 with Metal argument buffers, using the recorded limits and [MoltenVK 1.4.2's feature table](https://github.com/KhronosGroup/MoltenVK/blob/v1.4.2/MoltenVK/MoltenVK/GPUObjects/MVKDevice.mm). |
| `intel-anv-dg2` | Intel Arc A770 on ANV Mesa 25.0.2. [Vulkan capability dump](https://bbs.archlinux.org/viewtopic.php?id=304625). |
| `ps5-radv` | gfx1013 from the macOS RADV host model, Mesa `0f86253f67`. |

`x_core_prebuild query` enumerates Vulkan physical devices, preferring a discrete GPU, and reports the candidate preset
for the device the core would select. It lists host fields, variant policy and translator switches that differ.
`query --capabilities` also prints the input fields used by the core. Use `--icd <json>` to choose a driver and
`--pipelines` or `--no-standins` to match that configuration. For a local bank, `translate --host query` (or `auto`)
uses the matching preset or the exact queried capabilities when a field differs or no preset exists. Only this
mode of `translate` loads Vulkan, and it needs no logical device.

For an exact portable profile, export from the target or matching host-model driver and pass the file instead of a
preset name:

```text
x_core_prebuild export-host target.cgprofile --icd <target-driver.json>
x_core_prebuild translate <recording>/manifest.txt <work-cache> --host target.cgprofile
```

Export uses the selected runtime device path. Use `--pipelines` or `--no-standins` at export when the target uses those
settings. To capture a title's effective configuration directly, set HOS `CORE_TRANSLATION_PROFILE=<file>`. The tool
applies the recorded translation switches in its own process and checks the resulting stamp before translating.
It prepares base stages, geometry and vertex-pulling variants selected by the target, and fragment output variants
it can derive from recorded pipeline draw states. Variants that depend on live bound resources can translate on demand.

Transfer the portable directory to the target before running `import-bank`. Import and export check entry names
and checksums, copy complete entries atomically and report rejected files. They transfer translations only. A single
bank can contain entries for several profiles. The core looks up compatible entries and applies the target's float
controls and position decoration. The older `translations-v1/` directory can be removed while the game is closed.
Copy the manifest and its `stages/` as well if the target needs a manifest for startup prebuild. Besides the HOS
switch, `x_core_prebuild build --no-translation-cache` runs the same build with the translation cache disabled.

### Translating standalone stages and UE5 IoStore archives

When individual NVN 2 shader stages are available in a game package (for example, Unreal Engine IoStore
`.utoc`/`.ucas` shader libraries inside a `.nup` package), you can warm `translations-v2/` and a compute-only
manifest without playing the game first:

```text
python3 gfx/tools/ue_shaders.py extract <game.nup | romfs-dir | file.utoc> --out <stages-dir>
x_core_prebuild translate-stages <stages-dir> <cache-dir> --host <preset | query | profile> \
    [--depth-mode zero | minus-one-to-one] [--shader-bounds] [--compute-manifest <cs-dir>]
x_core_prebuild build <cs-dir>/manifest.txt <cache-dir> [--driver <library> | --icd <json>] [--ps5]
```

`gfx/tools/ue_shaders.py` handles unencrypted IoStore containers (`None`, `Zlib`, and Oodle-compressed blocks or
shader groups via the standalone `gfx/tests/x_oodle_batch` tool backed by `third_party/ooz`). `--shader-bounds`
matches backends compiled with bounds checks enabled (for example, `--ps5` enables `CG_VK_SHADER_BOUNDS=1` and
`CG_VK_SHADER_ACCESS_DIAG=0` unless already overridden). Standalone stage archives do not record runtime VS+PS
pairings or draw states, so linked graphics shader objects and pipelines still come from a recorded `manifest.txt`.

### Preparing the PS5 driver cache on macOS

Use a macOS host-model build of the target RADV revision with the same effective GPU capabilities, driver preset,
build ID and cache format as the console build. A normal desktop RADV build is a different target. Use the same
shader-object or pipeline path as the title. For example, for a title using pipelines:

```text
x_core_prebuild translate <recording>/manifest.txt <work-cache> --host ps5-radv --pipelines
x_core_prebuild export-bank <work-cache> <portable-dir>
x_core_prebuild import-bank <portable-dir> <ps5-cache>
x_core_prebuild build <recording>/manifest.txt <ps5-cache> --driver <host-model-radv.dylib> --ps5 --pipelines
```

For a different RADV model revision or title settings, export the exact profile with
`export-host ps5.cgprofile --driver <host-model-radv.dylib> --ps5 --pipelines`.
The translation and bank export can run on another host. Transfer the exported bank back to the Mac for
import and the driver build. Copy the resulting cache to the title's configured locations, including `mesa-cache/` for
`MESA_SHADER_CACHE_DIR`, the core's pipeline-cache file or matching shader-object binary directory, and the
translation directory. Driver binaries are specific to the matching driver and device identity. The workflow
above prepares files on the Mac and needs no console run.

`t_translation_presets` checks the stored descriptions, policy and stamps against the Vulkan backend's derivation
from the reference capability fixtures. A Windows NVIDIA capability dump, desktop Navi 2x dump and fresh M4
dumps for both Metal drivers would complete the partial or source-based fixtures. Intel Windows, other Intel
generations, NVIDIA NVK and other GPU or driver generations use `export-host` until they have reference data.
Set `VK_DRIVER_FILES` to a usable local Vulkan ICD to exercise `t_core_prebuild_tool`'s device query, profile export,
and Vulkan prebuild as well as its CPU-only bank tests.

Measured 2026-11-30 on the M4:

- Raging Loop (KosmicKrisp): the manifest of a cold run holds 13 programs and 7 draw states (2 KB, 10 stage binaries).
  `x_core_prebuild` from it into a fresh cache dir: 13 programs, 7 pipelines and 7 stand-ins compiled in 0.76 s, a
  1,540,132-byte cache file. A run on that cache dir: 7 pipelines and 7 stand-ins made, all 14 from the driver's
  cache, 0 compiled, the cache file unchanged; its first frame still skips 7 draws (the builds are asynchronous). With
  `CORE_PREBUILD=1` besides: the start-up prebuild made them all from the cache in 0.03 s, before the first frame,
  which skips 0 of its 11 draws; the 17 pictures as before.
- For the PS5, on the M4: the host-model RADV (`radv_build.py host`, build id `b6df0e38...`) reports "PlayStation 5 GPU
  (RADV NAVI21)", device id `1002-0000-06802000-e6f42503a195e7a8`, shader objects. Raging Loop's manifest (recorded on
  KosmicKrisp): 13 programs translated for that device, 26 stages compiled, 13 sets' binaries kept (56 KB in
  `shaders-e6f42503a195e7a8a48de48ae2280e9d-1/`); a second prebuild makes all 26 from them, 0 compiled. Its 7 draw
  states are skipped there (shader objects need no pipelines). With `--pipelines` (the console's `CORE_PIPELINES=1`):
  7 pipelines (6 compiled, 1 found in the driver's memory), Mesa's database 7.6 KB, the core's cache file 14,856
  bytes. Nothing of it has run on a console: whether the console's driver takes the binaries (the same build id and
  `shaderBinaryUUID`) is not checked.

## Geometry stages without geometry stages (the emulation)

KosmicKrisp and MoltenVK (Metal) have no geometry stages; `gfx/shader` translates a geometry stage as a compute program
and a draw stage for them (gfx/shader/README.md, "Geometry emulation"), and the core makes the draw from them. The
device decides: a device without the `geometryShader` feature, or any MoltenVK or KosmicKrisp device whatever it
reports, sets the translator's `no_geometry_stages` and takes the emulation; `CgCoreConfig.geometry_emulation` (hos
`CORE_GEOMETRY_EMULATION=1`) takes it on a device with geometry stages too (the A/B). It needs
`vertexPipelineStoresAndAtomics`; a device with neither fails the programs with a geometry stage (their draws skip).

- Programs (`program.cpp`): a geometry stage is translated per input topology (points, lines, lines and triangles with
  adjacency, triangles: the draw's primitive names it), natively or, emulated, as the compute program and the draw stage;
  the vertex stage before it as the one that stores its outputs. The back end builds a stage set per input topology
  (`VkProg::topo`, and `emu_cs` with its compute pipeline); on the pipeline path the key's `variant` names the set.
- The backend-neutral half (`geometry.cpp`): the draw's vertices (non-indexed, or indexed from the CPU's copy of the
  indices, base vertex and restarts), its input primitives in Vulkan's vertex order (strips, fans, restarts resolved)
  for B1, and the buffers' sizes.
- A draw (`vk_exec.cpp`, `draw_emulated`): B0-B3 in the staging ring (B1 and B3's primitive count written by the CPU),
  the storing vertex stage with the draw's own vertex and index state and the rasteriser off, the rendering ended, a
  barrier, the compute program over (ceil(P / 32), invocations, 1) workgroups, a barrier, the rendering begun again with
  every attachment loaded, then the draw stage with the pixel stage, no vertex input, a list of the stage's output
  topology, `vkCmdDrawIndirect` from B3. Its pipelines (pipeline path) come first: none ready, nothing is recorded.
- A pass's emulated draws batched (`gs_prestep`, before the pass begins; `CG_VK_GS_BATCH=0` turns it off): the pass's
  records replayed onto the bound state in a render pass instance of its attachments (neither loaded nor stored), each
  emulated draw's storing draw made with the state at it, then one barrier, every draw's dispatch (with its state),
  one barrier, and the bound state as it was. The pass then makes only their third step, unbroken; a draw not made
  there (or after a mid-batch flush or a split, whose staging bytes are no longer the part's) goes the per-draw way.
  Both import modes can use this path with outstanding buffer writes if the CPU inputs are independent of them.
  Indexed draws then require CPU-visible imported indices with no pending writer or recorded readback for their
  range. Pool-level tracking may conservatively reject disjoint indices in the same pool.
- Not yet (counted as skipped draws and `gs_skipped`): instanced and indirect draws, indices only the GPU has (a
  version in scratch), more than 64 MiB of B0 or B2.
- Counters: `gs_draws`, `gs_primitives`, `gs_skipped` (the log line's "geometry emulated"), `gs_batched` (of
  `gs_draws`, those made before their pass).
- Tests: `t_core_geometry` (the neutral half without a GPU: topologies, vertices, strips, fans, restarts, sizes);
  `t_core_vk` draws two programs with geometry stages (a point made into a quad; an indexed strip with a base vertex
  passed through) natively and through the emulation, shader objects and pipelines, the pictures checked and, where the
  device has geometry stages, compared with the native ones byte for byte: lavapipe both, KosmicKrisp and MoltenVK
  through the emulation.

Measured 2026-11-30. Raging Loop's route on the M4 (KosmicKrisp, the emulation on; the game has no geometry stage):
the 17 pictures against nxnative's within 0.01-4.74 of 255 as before, 7 pipelines, the first frame's 8 draws skipped
as before. AI: The Somnium Files' route to the first investigation (14,400 frames, its tutorial at Bloom Park) on the
RTX 4060 natively and with `CORE_GEOMETRY_EMULATION=1`, and on the M4 (KosmicKrisp): no draw skipped in any run, the
pictures the scenes nxnative shows, native against forced emulation no further apart than two runs of the same
build (mean 2.3 against 1.2 of 255 over 231 shots, the difference animation timing). Its three geometry stages are
not drawn on that route (no program with one is made), so the games have not exercised the emulation yet; the tests
above have.

## Mesh draws (NVN 2's task and mesh stages)

NVN 2 has NVIDIA's task (stage 6, bit 0x40) and mesh (7, 0x80) stages; Mario Kart World and Ocarina of Time draw with
them, Orbitals does not. A program bound with them keeps them beside its vertex stages (`CG_STAGE_TASK`,
`CG_STAGE_MESH`); `CG_REC_DRAW_MESH` draws them, every other draw the vertex stages, so NVN's geometry processing mode
needs nothing. The header-only stage NVN binds with a mesh stage (a program header and no code: its per-primitive
output map) comes in as `CG_STAGE_MESH_PRIMITIVES`, a slot of the program that is never translated (`Program::st`,
`CG_PROG_SLOTS`; the manifest keeps it as stage 8). A program without these stages keeps its hash.

- Programs (`program.cpp`): the mesh stage is translated first, with its task stage's control section and the
  header-only stage's program header; the task stage with its mesh stage's control section; the pixel stage with the
  generics the mesh stage writes per primitive (`CgShaderReflection.mesh_primitive_generics`) and, for points, the
  point sprite's generics. The back end builds a second stage set, `VkProg::mesh` (task, mesh, pixel; shader objects
  linked, the mesh stage with `NO_TASK_SHADER` when there is no task stage), on the pipeline path a pipeline of key
  variant `PIPE_VARIANT_MESH` (no vertex input or assembly state, no topology or restart dynamic state).
- Draws (`vk_exec.cpp`, `draw_mesh`): `DrawMeshTasks(first, count)` is `vkCmdDrawMeshTasksEXT(count, 1, 1)` within
  the device's limits, the first logged (Vulkan has none: drawn from 0, as Grapnel and Eden do); `DrawMeshTasks3D`
  as given. The backend converts packed indirect records from `{count, first}` to `{count, 1, 1}`. A 3D record with
  a zero dimension becomes `{0, 0, 0}` before submission. A shader-object bind clears the stages of the other kind
  of draw.
- The pass builder takes a mesh draw as a draw with no vertex input (its uniform and texture reads as any draw's).
- Without `VK_EXT_mesh_shader` (KosmicKrisp, MoltenVK), or with `CgCoreConfig.no_mesh_shaders` (hos `CORE_MESH=0`), a
  mesh draw is skipped, counted in `draws_skipped` and `mesh_skipped`, and logged once; the programs still build.
- Counters: `mesh_draws`, `mesh_skipped` (hos's exit line "mesh draws").
- Not yet: a first workgroup other than 0 or mesh shader emulation on devices without mesh stages.
- Tests: `t_shader_mesh` (the translations without a GPU), `t_core_vk` `mesh_tests` (a task stage that starts one or
  no mesh workgroup, a mesh stage alone with an alpha per primitive, direct, 3D, indirect and indirect-count draws, shader
  objects and pipelines, and the fallback).

## Indirect draw arguments

Vulkan reads a single indexed or non-indexed draw's index or vertex count as its draw count where indirect counts
support the full 32-bit range. A zero word issues zero draws. Direct draws need no argument preparation. For mesh,
multi-draw, and counted indirect commands, a compute pass reads the arguments in GPU order and zeroes empty records.
The count word limits which records are active. Devices with indirect-count commands receive the clamped count on the
GPU. Empty records within that count keep their slots so draw IDs remain the original indices. The pass builder
splits at an indirect-data barrier when a later draw needs those bytes. Scratch
arguments live until the batch fence, including draws that resume in another command buffer.

## The Vulkan back end

On Windows hybrid graphics systems, try `CG_VK_DISPLAY_KEEPALIVE=1` if repeated half-second
stalls coincide with D3 requests on the adapter driving the display. This keeps the native
Vulkan swapchain and the selected rendering device. The window thread issues a 1x1 GDI
destination-preserving raster operation about every 16 ms, without reading back pixels.
It skips hidden or minimized windows and stops 250 ms after the last successful native
present. This driver-dependent workaround is off by default (`0`) because it can increase
power consumption. It applies across memory modes and does not run for GDI presents.

On Windows, `CG_VK_GDI_PRESENT=1` is an SDR workaround for recurring stalls in windowed
swapchain presentation. The default (`0`) uses the Vulkan FIFO swapchain. Rendering stays
on the selected Vulkan device in either case. The workaround crops and scales into a BGRA8
image, waits for the present fence, then copies the result to the window through GDI.
It adds a full-frame readback and CPU copy, and provides neither FIFO pacing nor swapchain
display timing. Use a frame limiter. The log reports `Windows GDI present` and the target
size. If allocation or the window blit fails, the backend returns to the swapchain.

Vulkan 1.3 (dynamic rendering, synchronization2, a timeline semaphore for fences) with `VK_KHR_push_descriptor`; a
device without it is refused. `VK_EXT_shader_object` where the device has it, pipelines otherwise (above); portability
devices (MoltenVK, KosmicKrisp) are enumerated. A device without 24-bit depth attachments (Apple's GPUs) gets 32-bit
float depth for NVN's D24 formats (`vk_format_dev`): depth images never leave the GPU, so only the depth bias's unit
differs. Driver self-reports get a correction table: MoltenVK advertises fragment barycentrics but its SPIR-V to MSL
conversion rejects `PerVertexKHR`, so the translator never gets them there. One batch is one command buffer, encoded on the
submitting thread:

- Every image stays in `GENERAL` layout (on the devices measured so far no layout costs less). Passes are ordered by
  a full memory barrier at their begin and end; between passes, buffer updates, copies and fills wait only for an
  earlier transfer whose bytes they meet (read after write, write after read or write: narrow barriers, counted as
  `barriers` and `barriers_saved`; `no_narrow_barriers` puts a full barrier after each again); other transfers keep
  a full barrier each.
- ASTC on a device without it (desktop GPUs): each level's blocks, deswizzled into the staging ring as for any
  compressed format, are decoded by gfx/post's transcoder (`cradlegfx/transcode.h`, astcenc-exact; `vk_astc.cpp`)
  and either kept as RGBA8 or re-encoded as BC3 or BC7 (`cg_transcode_astc_to_bc`), by Grapnel's measured policy
  (`gpu/vk/astc_bc_policy.h`, its issue 519): 2D textures of 6x6 blocks or coarser from 2 MB as RGBA8 go to BC, the
  finer ones (UI, characters) only from 64 MB, unless the VRAM budget is under 8.5 GB or the GPU is integrated, when
  every one from 2 MB does (an 8 GB RTX 4060 Laptop is such a card). `CgCoreConfig.astc` (hos `CORE_ASTC=rgba8|bc3|
  bc7`, BC3 by default: its alpha holds up better than BC7's mode 6, below), `astc_all`. The transcoded levels are kept
  on disk (`<cache_dir>/astc`, `no_astc_cache`, hos `CORE_ASTC_CACHE=0`, `CORE_CACHE_DIR`): keyed by the level's ASTC
  bytes as the guest has them, its size and format, and the transcoder's version (a hash of its shaders' SPIR-V), with
  the output in the name; read back to the CPU once the batch is done and written then. Counters: `astc_uploads`,
  `astc_bc_uploads`, `astc_cache_hits` / `_misses`, `astc_upload_ns`. `t_core_vk` checks void-extent blocks as RGBA8
  and as BC3 through it on lavapipe, and a second core that takes every level from the cache.
  Measured on AI: The Somnium Files (rea-msi, RTX 4060 Laptop, the route to the first investigation, 2026-11-30):
  33 ASTC images took 135.6 MB as RGBA8, 40.2 MB with the policy (16 as BC3, 34.8 MB; 17 small ones stay RGBA8,
  5.4 MB). BC against the RGBA8 decode, per level (`bcpsnr` over the cache's outputs): the large levels 33–44 dB RGB
  with BC3 (alpha 45–61 dB), 38–56 dB with BC7 (alpha 30–50 dB); small mip levels 21–30 dB with either. The cache
  took all 45 levels on the second run; recording them cost 28.5 ms against 26.1 ms transcoding (the key hashes the
  guest bytes), and the GPU's transcode work goes. Raging Loop has no ASTC texture.
- Each command part has a pair of timestamps in a shared pool. The recorder harvests completed parts before
  reusing their slots. The resulting `gpu_ns` can include work from earlier submissions.
- Guest timestamps use a separate pool with one slice per in-flight submission. Each slice is released after
  its fence completes and its results have been read. Larger requests and overflow use dedicated pools.
  Sharing limits pressure on drivers with few timestamp heaps (32 pools of up to 4096 slots on the tested M4).
- Adjacent timestamp reports at the same stage in a submission share one timestamp by default. Each report
  retains its place in the result stream. Set `CG_VK_REUSE_TIMESTAMPS=0` to issue each timestamp separately.
- Images are made on first use and get their texels from their storage, block-linear decoded on the
  CPU; again when the CPU writes their pages (`cg_core_written`, or the write tracking for images the GPU never wrote).
  `cg_core_write_back` puts GPU-written colour images back into their storage (a capture's start).
- All state is dynamic; a draw sets only what changed since the last one. A program is one set of linked shader
  objects. The channel mask a draw writes with (dynamic, or the pipeline key's) is the game's within the components its
  pixel stage writes (`StageSummary.colors`, the output map): NVN keeps a target's value where the stage has no
  output, Vulkan leaves it undefined (and KosmicKrisp could not build a pipeline writing a component the stage leaves
  unwritten); the pass builder counts such a target as not written (no store when nothing else writes it). A pipeline
  layout may hold one push-descriptor set only, so every stage shares set 0, its bindings moved up
  by the stages before it (a rewrite of the translation's Binding decorations); the set is pushed when any stage's
  bindings changed (descriptor generations). Constant bank 1 is the program's own buffer, banks 3 and up the bound
  uniform ranges in the pool copies, bank 0 the driver bank the front end gives inline (zeros where none is given).
- NVN's upper-left window origin keeps clip space's +y up with row 0 on top (as D3D and Metal), so viewports are
  flipped then (`CG_FLAG_ORIGIN_UPPER_LEFT`, which the front end sends with every batch).
- NVN state lasts across command buffers and submits (Unity sets its viewport once): the pass builder's and the
  encoder's bound state carry over batches, and `hos/nvn/gfx_core.c` hands the last state to captures.
- The staging ring is 256 MiB; a batch that needs more (the first one sends every pool whole) is submitted in parts.
  Buffer-to-image copies whose source offset is not a multiple of the texel size go through it too.
- The Vulkan backend uses the device's maximum subgroup width when size control is available and its default width
  otherwise. It requests 32 lanes for subgroup-using stages that can be pinned. Compute, task, and mesh pinning must
  accommodate 1024 invocations. A pinned shader fails to build if its workgroup size cannot be resolved or exceeds
  the device's subgroup limit. Unpinned stages on devices with a maximum width above 32 use the translator's
  wider-subgroup lowering. Sub-32 hardware widths on stages Vulkan cannot pin fall outside the translator's warp model.
- The translator's host is set from the device (16-bit types, subgroup width, storage alignment; gl_Position invariant on
  every device but NVIDIA's, for depth-equal passes after a pre-pass with other vertex code; on Metal devices the NaN
  guard on float colour outputs, as Apple's blender stores a NaN colour under a zero blend weight where NVN's adds
  nothing). On the pipeline path the guard covers only the float targets a pipeline blends: pixel stages are
  translated without it (`CgShaderStageInfo.nan_guard_masked`) and `vk_fs_typed` makes a variant per set of blended
  targets, as it does per set of integer targets; an unblended target stores a NaN as the console does, and the
  G-buffer's unblended targets pay no guard.

Diagnosis: `CORE_DUMP_FRAME=<n>` with `CORE_DUMP_DIR` (hos) logs every draw of frame n with its state and bindings,
the schedule, why each pass after a dependency split began (the work and the bytes that met the pass), and leaves the
colour attachments; the counter line also gives the host's present-to-present times over its window (average,
longest, frames over 25 ms, and those in the run); `CG_VK_SNAP_DIR` adds each pass's first attachment as that pass left
it; `CG_VK_DUMP_SPV=<dir>` keeps every stage's SPIR-V as the device gets it.

`CG_VK_DEVICE_DIAG` is off by default. Set it to `1` to capture recent submissions, including shader keys
for checkpointed passes, and collect GPU faults on drivers that support them. With timestamp query copies,
the GPU watchdog reports completed render passes and dispatches that took at least 250 ms, and work whose start is
visible and remains unfinished for 250 ms. Its report includes attachment formats and draw or dispatch arguments.
Indirect values are snapshots copied from the GPU buffers before the pass or dispatch when the source is available.
The first indexed indirect draw beyond the bound index range logs the argument pool, the guest and GPU words,
and recent overlapping uploads, transfers and readbacks. Writable shader bindings identify candidate writers.
With MIRROR memory, sampled records include the GPU words on each side of the batch's host uploads.
Completed split parts with indirect graphics draws also report their GPU duration and any empty records with
nonzero instance counts.
Set the diagnostic to `2` for per-draw checkpoints.

Set `CG_VK_SHADER_BOUNDS=1` before starting the process to enable additional shader storage, descriptor-index and
guest-address alignment checks on hosts other than PS5, where the checks are always enabled. The checks reserve the
last pooled texture slot for out-of-range reads and drop out-of-range writes. Set `CG_VK_SHADER_ACCESS_DIAG=1`
to sample rejected accesses. Sampling defaults to off on PS5. On desktop it defaults to on with submit profiling
or device diagnostics when shader bounds checks are enabled. Sampling requires buffer device addresses and
stage atomics and changes the shader translation profile and pipeline cache keys.
The first completed sample per class logs the shader, pass and address. Storage samples encode the shader's storage
descriptor ordinal and byte offset. Counts are capped per batch, and an in-flight batch may be unavailable after a device loss.

`CG_VK_WAIT_STATS=1` reports calls to the recorder's Vulkan timeline wait every 60 presents, with elapsed time by
reason. The counts include waits whose fences had already completed. The profiler is off by default.

Raging Loop, 2026-11-29 (rea-msi, RTX 4060 Laptop): the KEMCO and PQube publisher logos and the "Made with Unity"
splash draw as nxnative's reference frames show them (live run, `--shot`). A capture recorded on this back end
(300 frames from the second present, through the KEMCO logo) replays through it with pixel-identical pictures in all
300 frames. An earlier capture, made before texture swizzles and buffer-to-image copies were right, differed in 14 of
600 frames at the splash's transitions (a few presents behind); not seen since, not traced.

Tests: `gfx/tests/t_core_vk.cpp` runs the back end without a game or shaders on any device with the two extensions
(lavapipe on the Mac: `VK_DRIVER_FILES=/opt/homebrew/share/vulkan/icd.d/lvp_icd.aarch64.json`): a clear as load
action read back, uniform updates read by draws with versions on and off (one pass against three, the same bytes
after), a copy and a fill, read through a buffer-to-image copy. The gfx tests are not linked with io/, so the test
has weak stand-ins for io/window's entry points (the core draws offscreen there).

Raging Loop through the title, a new game, the tutorial and the prologue (2026-11-30, rea-msi, RTX 4060 Laptop;
the scripted route, 7200 frames; per frame on average from the periodic counter lines; pictures at frames 1000 and
6600 the same as nxnative's in every run):

| | passes | attachment MiB loaded + stored | barriers | GPU ms |
|---|---|---|---|---|
| title (frames 100-1300): all on | 1.0 | 20 | 8.6 | 1.10 |
| narrow barriers off | 1.0 | 20 | 39.0 | 1.36 |
| versions off | 8.6 | 261 | 32.4 | 1.78 |
| tutorial (1300-5900): all on | 1.0 | 16 | 32.1 | 1.82 |
| narrow barriers off | 1.0 | 16 | 106.7 | 1.81 |
| versions off | 26.1 | 810 | 102.4 | 2.56 |
| prologue (5900-7300): all on | 1.0 | 16 | 40.5 | 1.65 |
| narrow barriers off | 1.0 | 16 | 119.0 | 1.67 |
| versions off | 28.6 | 889 | 112.4 | 2.46 |

Over the whole route: 7213 passes for 7201 frames with versions, 163361 without. Versions copying whole 1 MiB vertex
extents (before index bounds) cost more than the splits they removed: 4.4 ms of GPU time in the prologue against 2.5.

## Descriptor pools (the binding model)

One binding model for both NVN generations: the game's texture pool and sampler pool, which both generations register
(`cg_core_texture`, `cg_core_sampler`), are mirrored as large descriptor arrays (descriptor indexing: runtime arrays,
update after bind, partially bound), and a stage indexes them with the handle it loads at run time, texture id (low
20 bits) and sampler id (next 12). Only where a stage finds its handle depends on the generation, and the translator
knows it (gfx/shader/README.md, "Descriptor pools"): NVN 1 loads it from its bank-2 slot words (`0x20 + 8 i`), which
hos/nvn gives the core inline (`CG_REC_CONST` of bank 2 whenever a texture bind changes them), NVN 2 from the stage's
own uniform data (bindless), or for compute from the driver bank c0, which hos/nvn packs at each dispatch
(`nvn2_c0_pack`: push blocks, uniform and storage buffer tables, texture, separate texture, separate sampler and image
handles, laid out by `cradlegfx/nvn2_layout.h`, which the translator reads too; `CG_REC_CONST` of bank 0).
There is no per-slot binding of textures, no generation switch in the core and no fallback.

- **The set** (`vk/vk_pool.cpp`): set `CG_SHADER_POOL_SET` (1) of every pipeline layout, set 0 staying each program's
  push descriptors. Bindings as `cradlegfx/shader.h` numbers them: 4,096 samplers; per sampled view type (1D, 1D array,
  2D, 2D array, 3D, cube, cube array, 2D multisampled and its array) an array of `pool_n` sampled images; the texel
  buffers; per storage view type (1D .. 3D) an array of storage images; the storage texel buffers. `pool_n` is
  `CgCoreConfig.pool_textures` (65,536 by default) within the device's update-after-bind limits for a stage and a set,
  a power of two. A texture registered past it is not sampled and is counted in the log.
- **Every element is written.** The first batch writes stand-ins everywhere (1x1 images per view type made cleared, a
  16-byte texel buffer, the default sampler), so a stage reading an id nothing was registered at, or a texture as
  another view type than the ones it is written as, reads zeros rather than an undefined descriptor. A registered
  texture is written into every view type it can be read as (a 2D texture as 2D and as a one-layer 2D array, a 2D
  array as 2D array and as its first layer, a cube as cube, cube array and six-layer 2D array, a multisampled one as
  both multisampled kinds), and where its format allows into the storage arrays of those view types (no swizzle, the
  first level); a buffer texture (target 10) as a texel buffer view of its pool's bytes and, where its format can be, a
  storage texel buffer. Images get `STORAGE` usage where their format has it (single-sampled, not transcoded ASTC).
- **When entries are written.** The table queues the ids that changed (`Bindless::dirty_tex`, `dirty_samp`); the back
  end writes them at the start of the next batch, outside any pass, and then makes every registered texture's image
  and uploads its texels when its storage changed (any stage may read any of them). The set is updated after bind and
  `UPDATE_UNUSED_WHILE_PENDING`, as the console's GPU reads its pools when it runs: a game does not rewrite an entry
  the GPU still reads.
- **A ring of copies of the set** (`CG_VK_POOL_SETS`, default 8, 4 on KosmicKrisp, 1 the old way). Vulkan forbids rewriting an element
  a batch in flight may read, and an Unreal frame re-points live texture ids between its batches (render targets,
  transient textures), so a single set had to wait for the GPU at each such change: on Windows (RTX 4060) 6-10 waits
  of ~200 ms every 60 presents in Orbitals' first 3D area, 21-33 ms a present. Now such a change, and on KosmicKrisp
  any change (a new view in an argument buffer in flight), moves the batch to the next copy, after that copy's last
  batch (`PoolSet.fence`, long done by then); every write goes into a log (`pool_log`) and into the current copy, and
  a copy taken again first catches up with each element's last write in the log (an earlier one may name a view
  destroyed since). Writes to elements on their stand-ins still go to the current copy at once. `t_core_vk`
  `pool_ring` re-points one id before each of seven batches sent without waiting; each reads the texture of its time.
- **Samplers are shared by state**: the sampler cache (`vk_sampler`) gives equal states one `VkSampler`, so the
  allocation limits (KosmicKrisp 4,096, NVIDIA 4,000) bound the distinct sampler states, not the pool.
- **Binding**: after set 0 is pushed with a layout the pools' set is bound with the same layout
  (`bind_pools`), again only when the layout changed (sets of layouts that differ in set 0 disturb each other).
- **Inline banks** (`CG_REC_CONST`): a stage's bank given as bytes (at most 2,048) instead of a bound uniform buffer,
  two per stage in the encoder's state (it lasts across batches); a stage reading it gets them through the staging
  ring at each push, up to the last byte its reflection reads (`constant_buffer_sizes`). A storage buffer whose address and size an inline bank holds (NVN 2 compute's c0 tables) is bound
  from its pool, aligned down to the storage alignment; one whose address is not known gets 64 KiB of zeros of its
  own in the staging ring (counted), never the shared zero buffer.
- **Compute** (`CG_REC_DISPATCH`): binding a program of the compute stage alone (`CgRecProgram.stages`
  `CG_PROGRAM_COMPUTE`, which hos/nvn sends for BindProgram's compute bit) leaves the draws' program bound, and the
  other way round. The back end builds such a program as a compute pipeline; a dispatch, outside any pass (the
  builder ends the pass before it), binds it, pushes its descriptors, dispatches (indirectly from a pool's bytes too)
  between two full barriers. An indirect dispatch with `CgRecDispatch.ind_c0` copies its 12 bytes of workgroup counts
  from the arguments into the stage's inline bank 0 at that offset on the GPU first (NVN 2 compute reads them at c0 +
  4; hos/nvn writes a direct dispatch's into the bank itself). A dispatch whose stage reads a c0 nobody gave (NVN 1's,
  which hos/nvn does not lay out) is skipped and counted, as before.
- **Checks** (2026-12-01): `t_core_vk` on KosmicKrisp (296 checks), lavapipe (332) and MoltenVK (292), every
  program's layout carrying the pools' set. Raging Loop's route, every texture through the pools: the 17 pictures
  against nxnative's within 0.01-4.76 of 255 on the M4 (KosmicKrisp, pipelines) and 0.01-4.70 on the RTX 4060 (shader
  objects), one pass a frame as before. AI: The Somnium Files to its first investigation on the M4 (KosmicKrisp): the
  scenes nxnative shows, no draw skipped (231 shots against an earlier run's: median 3.4 of 255 at the closest frame,
  the rest animation timing). Orbitals: its interface drawn, not yet its scenes (hos/README.md).

## Global memory (the guest page table)

A stage that reads memory through an address it found in its own data, which no bound buffer holds (NVN 2's storage
buffers in graphics stages: address and size in the game's uniform data; the pointers compute follows), goes through
the translator's two-level 4 KiB guest page table (gfx/shader/README.md) covering `[0, 1 TiB)` of guest GPU addresses.
`CgCoreConfig.guest_pages` enables it; hos/nvn turns it on unless `CORE_GUEST_PAGES=0`. The back end then makes every
pool with a buffer device address, allocates a 2 MiB host-visible L1 root table (262,144 u64 entries, one per 4 MiB
chunk), allocates 8 KiB L2 leaf tables (1,024 u64 entries, one per 4 KiB page) on demand from 1 MiB host-visible BDA
slabs as pools are added and removed (mapped page: its pool's device address; else 0, read as zeros), and pushes L1's
device address to every stage at `CG_SHADER_PUSH_GUEST_PAGES`. Because no host ASLR addresses are baked into translated
SPIR-V, disk caches stay valid across runs, and sparse alias regions at arbitrary offsets cost only ~8–10 MiB instead
of flat fixed windows. Stores through it stay off (the translator's `RX_VK_FOLLOW_STORES`).

What the devices offer the pools (2026-12-01, `VkPhysicalDeviceVulkan12Features` / `Properties`): every one has
runtime descriptor arrays, partially bound and variable-count bindings, non-uniform indexing and update after bind for
sampled images, storage images, storage buffers and both texel buffer kinds, and buffer device addresses.

| Device, driver | Update-after-bind descriptors a set: sampled images / samplers / storage images / storage buffers | In all pools | Samplers that may exist |
|---|---|---|---|
| Apple M4, KosmicKrisp (Mesa 26.3.1) | 1,048,576 / 1,048,576 / 1,048,576 / 1,048,576 | 2^32 - 1 | 4,096 |
| Apple M4, MoltenVK 1.4.2 (Metal argument buffers) | 1,000,000 / 500,000 / 1,000,000 / 1,000,000 | 2^30 | 500,000 |
| llvmpipe, lavapipe (Mesa 26.3.1, LLVM 23) | 1,015,808 each | 2^32 - 1 | 32,768 |
| NVIDIA GeForce RTX 4060 Laptop (Windows) | 1,048,576 each | 2^32 - 1 | 4,000 |
| PS5 GPU, RADV host model (Mesa 26.2.0, `RADV_FORCE_FAMILY=gfx1013`) | 8,388,606 each | 67,108,863 | 65,536 |

NVN's own maxima are 2^20 textures (a 20-bit id) and 4,096 samplers (12 bits). With nine sampled and five storage
view types an array, the per-stage limits divided among the arrays bound `pool_n` (65,536 on every device above: the
default); 2^20 a view type would be 9.4 M sampled images, past every device but the PS5's, and memory a descriptor on
lavapipe and MoltenVK, so the default stays at what the games register (ids far below it so far).

## Not done

Compute hoisting, NVN 1's dispatches (its c0), feedback snapshots, write-back on `MemoryPoolInvalidateMappedRange`, the
shadow memory mode, the import on the PS5 (its RADV's imports, GPU protection of the pages, bypass memory for what the
CPU polls: plan 3.12), ASTC kept compressed (BC re-encode), depth and stencil uploads, texture
arrays, quads and line loops, the fixed-function alpha test, finer barriers and layouts, parallel replay, the
submission scheduler, the Metal back end; a parallel offline prebuild (it builds one program at a time); stand-ins for
a native geometry stage; integer sampled images and storage images whose type depends on the bound format.
Pooled sampled texel buffers use the runtime class tag. `CG_SHADER_TEXEL_SPECIALIZE=1` enables the off-by-default
specialization on known constant-bank words at draw or dispatch time.
GPU-computed handles and buffer contents without a known upload use the pool class tag. A hoisted (not versioned) index write keeps no copy
of its bytes, so the first sprite of a pass reads its whole vertex binding.

### Vulkan render-pass cause counters

`CG_VK_PASS_CAUSES=1` enables counters at the Vulkan dynamic-rendering end and same-pass
restart sites. `CG_VK_PASS_CAUSES_EVERY` sets the summary interval in presents (default 120).
Each reason reports exact recorded ends and restarts, with up to 12 attachment rows ranked by
attachment pixels times layers, samples, and the applicable STORE or restart LOAD count. Rows show the guest attachment identity, mip/layers,
extent, VkFormat, sample count, and the submitted Vulkan load/store enums. The window retains at
most 1,024 keys per reason and counts attachment events that exceeded this limit separately.
The counters measure Vulkan command recording. Metal encoder transitions internal to the driver and
physical memory traffic require a driver capture.

### Vulkan retirement deadline

`CG_VK_RETIRE_TIMEOUT_MS` sets the positive millisecond budget in PS5 strict IMPORT for a GPU completion
marker to make progress. The default is 2000. Guest timed waits keep their original deadline.
Recovery from a failed queued part waits for the previous part's marker before signaling the discarded part. A failed retirement wait marks the back end
terminal and preserves work without proven completion. On PS5 the process logs
the failure and exits with nonzero status.
