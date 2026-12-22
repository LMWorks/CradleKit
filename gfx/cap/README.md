# gfx/cap: NVN API capture and replay

Records what a game does at the NVN API boundary over a few frames, then replays it, without the game, into any
renderer that implements NVN. Two renderers (or two settings of one) can then be compared on the same frames: their
CPU time per frame, their counters, their images. Public interface: `gfx/include/cradlegfx/cap.h`.

Captures contain game data (guest memory, shaders in pools, the presented images). They are written only where the
caller points them, never over an existing file, and never into a repository.

| File | What it is |
|---|---|
| `cap_record.cpp` | The recorder: thunks around the procs, the capture's records, guest memory changes, images |
| `cap_journal.cpp`, `cap_journal.h` | The journal: from start-up, the calls that built the objects alive now (captures that start mid-game) |
| `cap_track.cpp` | The objects and driver-owned memory that are never stored nor restored (shared by both sides) |
| `cap_mem.cpp` | Guest pages read without the tracked ranges, restored around them, window states matched |
| `cap_replay.cpp` | The replay: memory back, calls into an adapter's renderer, translations, stand-ins, per-thread mode |
| `cap_io.cpp` | The file: chunks, checksums, index, footer; the reader with its damage checks |
| `cap_lz.cpp` | LZ4 block codec, CRC-32, the 128-bit page hash |
| `cap_lzh.cpp` | The strong codec (LZ77 over 1 MiB, Huffman codes) for a capture's start |
| `cap_png.cpp` | PNG writer (deflate, fixed Huffman), image comparison |
| `cap_tool.cpp` | `cg_cap_tool_main` (info, verify, dump, images) and `cg_cap_replay_main` (the replay driver) |
| `cap_sig.cpp`, `cap_procs.inc` | The signature table of every NVN1 and NVN2 proc; `cap_procs.inc` is generated |
| `cap_int.h` | Internal interface, the record layouts |
| `../tools/gen_cap_procs.py`, `../tools/cap_sigs.txt` | The table's generator and its hand-written overrides |
| `../tests/t_cap_*.cpp`, `t_cap_mock.h`, `b_cap.cpp` | Game-free tests with a mock renderer, and the costs |

## How it works

### Interception

The runtimes hand the game an address per NVN proc name (`nvnBootstrapLoader`, `nvnDeviceGetProcAddress`); behind it
is a host function that reads its arguments from the guest CPU context: `void fn(Cpu *)` in DKB and Orbitals,
`void fn(Ctx *, void *user)` in Grapnel. With the recorder armed (`cg_cap_rec_init`, once, at start-up) the runtime's
lookup calls `cg_cap_rec_wrap(name, real_addr, fn, user)` and hands out what it returns: the address of a thunk that the
runtime registered through the host's `make_proc` (`hostfn_register`, `hos_hostcall`). The context-only style needs
one distinct function per proc, so the library has a table of 1,536 template-instantiated thunks; the `(ctx, user)`
style has one thunk and the slot in `user`. The thunk reads x0-x7 and v0-v7 through `CgCapCpuLayout` (offsets of the
runtime's registers), logs and forwards. Names the table does not know get a thunk too: recorded raw (all 16
registers) and flagged unknown.

Calls are seen as AAPCS64 passes them; no NVN proc has a ninth integer argument (stack arguments are not recorded).

### The signature table

`cap_procs.inc` has a row per proc (761: the union of the DKB, Orbitals, Grapnel and nxnative name lists): class,
flags, return kind and argument kinds. Argument kinds: value, bool, f32/f64 (v registers), object pointer (of a type,
with its size), object array, input (a pointer to bytes the call reads: fixed size, or a count argument times a
stride), output, string, unsized pointer, GPU address, handle (command, texture, image, separate texture/sampler),
callback. Sources, by precedence (`gen_cap_procs.py --check` fails when the committed table is stale):

1. `nvn.h` of the runtimes (h1k421, MIT): 478 prototypes; struct sizes measured by compiling against it;
2. `cap_sigs.txt`: array sizes nvn.h cannot say (viewports are 4 floats per count...), memory the driver owns,
   classes, waits, presents, the two prototypes NVN2 changed (recorded as the union of both), 11 NVN2 prototypes;
3. Recompia's `nvn2_procs.tsv` (GPL-3.0, read from Pokopia's SDK): 224 NVN2 procs, argument classes per register;
4. prototype comments in the runtimes' implementations (6), then their register use (`arg_x`, `U64`...) (11);
5. raw: 31 procs (DLSS, ray tracing, a few no-op stubs), recorded as all registers.

Classes drive the rest: `queue`, `data` and `init` calls (and a few flagged `sync`) bring guest memory up to date
before they run; `present` ends a frame; `beginrec`/`endrec` delimit recordings; getters are not journaled except the
ones that return a GPU address or a handle.

### Memory

Guest address == host address inside CradleKit's window, so pages are restored where they were. A runtime whose guest
memory is not in the window yet passes a `CgCapMem` (`CgCapRecHost.mem`, `CgCapAdapter.mem`): its range, page states,
reads, written pages, a generation that changes with the page states (the walk is skipped while it does not), and the
replay's commit and protect; DKB's (`runtime/cap_dkb.c`) covers its `plat_mem_*` reservations. At a capture's start
the recorder walks the window (`plat_win_state`) and stores every committed page (`REGION`, then `PAGES`/`ZERO`);
before each sync call it stores the pages whose 128-bit hash changed. Which pages are hashed:

- `CG_CAP_MEM_DIRTY` (default): the dirty table read with `PLAT_WIN_PEEK`, so a renderer that consumes it is left
  alone; in 2 MiB pieces, and a piece no source watches (`plat_win_written` = `UINT64_MAX`) is hashed whole. With
  `verify`, every present also hashes everything and counts the pages the table missed (`pages_missed`);
- `CG_CAP_MEM_OWN`: the table read and cleared (only when nothing else consumes it); `arm_watch` arms the window's
  default source first;
- `CG_CAP_MEM_HASH`: every committed page at every sync (complete on any OS, any renderer; 2.1 ms per 16 MiB here).

Pages are read with `plat_win_read` (an untouched first-touch page reads zero and stays untouched), 64 at a time.
A page whose bytes were stored before goes as a reference to that blob (`REFS`), across the snapshot and the frames;
zero pages as runs (`ZERO`, no bytes); once the frames run, a page stored before that changes again goes as its XOR
with the version the file holds (`PDELTA`: the uniform and vertex pages a game rewrites differ in a few bytes; the
recorder keeps up to 512 MiB of such versions; the replay keeps as much, and of further pages only where the file has
their last version, read back when a delta needs it).

NVN objects live in guest memory but their bytes are each renderer's private representation, often holding host
pointers; memory handed to the driver (command, control, queue memory) is the driver's. `cap_track.cpp` follows them
from the calls (the object a call acts on makes `[obj, obj + size)` live, another object argument only keeps one live that is already: one never acted on is a copy the game made by value, as Unity copies the window's textures into its surfaces, and its bytes stay in the capture; an input over it ends it; a finalizer ends it;
`cap_sigs.txt` `own` rules add driver memory): the recorder stores those bytes as zeros and the replay never writes
them. So a capture holds no renderer's state and a replay never overwrites its renderer's objects. Object sizes are
nvn.h's NVN1 sizes; a runtime that allocates more (NVN2) passes `obj_sizes` (Recompia's `nvn2_sizes.inc` lists them).

Which memory the capture holds (`CgCapRecConfig.mem_scope`):

- `CG_CAP_SCOPE_ALL` (default): every committed page;
- `CG_CAP_SCOPE_READ`: only what the replay's renderer can read of guest memory after the call that names it: the
  storage of the memory pools alive (`MemoryPoolBuilderSetStorage` + `MemoryPoolInitialize`, followed by
  `cap_track.cpp`) and the arrays of deferred binds and pushes (argument kind `defer`, read at the submit). Everything
  else a call reads is recorded with the call: its inputs, the bytes of builders and state objects it names, and the
  control sections its shader stages point to (`NVNshaderData.control`, `CAP_IN_PTRDATA`: an NVN 2 control's size is
  at +0x30, 0xd8 when 0; NVN 1: 0x880). A span that joins the scope (a new pool, a new deferred array) is hashed whole
  at the next sync. The argument that this is enough: a renderer reads guest memory only through pools (the GPU),
  through a call's arguments (inputs) or through pointers it keeps (deferred arrays). A call with a pointer argument
  the table has no size for is counted (`unsized_ptr_calls`, by proc in the `STATS` record): with none, the scope is
  complete for the calls the capture holds. DKB records with it; the A/B against `ALL` is in "Tests and numbers".

A renderer that writes GPU results into guest memory (a render target written back to its storage, a counter report,
an event) announces it: `cg_cap_rec_gpu_write_begin(addr, n)` before, which records what the game changed in those
pages until then and holds the recorder's lock, and `cg_cap_rec_gpu_wrote(addr, n)` after, which takes the pages as
known (not stored; the replay's renderer writes its own results). A page in which another thread changed bytes outside
the range meanwhile is stored whole at once (`gpu_wrote_raced`). Without this the GPU results of the recorded run came
back as restored memory at the next sync point and a renderer that mirrors guest memory uploaded them over its own
(Orbitals' black cacti; DKB's counter reports, which its conditional rendering reads).

The capture starts behind a gate: at the present that starts it, calls of other threads that may change state (all but
waits, getters and lookups) wait, the starting thread waits until those already running returned, then `flush_gpu`
and the start's records run and the gate opens. A submission of another thread can then fall neither between the GPU
snapshot and the journal's writing nor during them (`t_cap_scope`).

### What only the GPU holds

A capture that starts mid-game finds the game's memory and objects, but not what earlier frames left on the GPU:
render targets a later frame samples (temporal history, auto exposure, shadow maps, reflection probes), GPU-only pools
and any storage buffer the GPU wrote. A replay that starts without them draws the HUD over an empty or black scene
(DKB's first gameplay capture, 2026-11-29: every 3D pixel black; the same capture replayed with the GPU state below
restored matches the live frames, with pools only it stays black, with images only it matches). The contract, for
every adapter:

1. Recording: `CgCapRecHost.flush_gpu(self)` runs once per capture, just before its memory snapshot, on the thread
   that made the present that starts it (not while only armed: no cost outside captures). It waits for the GPU's
   submitted work, then
   - writes into guest memory what the GPU holds of CPU-visible pools (render targets the CPU could read back), so the
     snapshot has it;
   - gives each GPU-only pool's bytes to `cg_cap_rec_gpu_data(pool object, offset, bytes, n)` (any size; stored in
     16 MiB records);
   - gives each of its own GPU resources that a later frame may read and no call rebuilds to
     `cg_cap_rec_gpu_resource(key, key_len, offset, total, bytes, n)`: whole, or in parts in order. The key (at most
     `CG_CAP_RES_KEY_MAX` bytes) is the renderer's own: whatever lets its replay make the same resource again (DKB: the
     texture object's fields and the image's format and shape). The bytes are the renderer's representation too
     (DKB: the VkImage's texels, every aspect, level and layer).
   The recorder keeps both in memory until the journal is written (the objects must exist before their bytes come),
   then stores them as `GPUMEM` and `GPURES` records after `JOURNAL end`.
2. Replay: after the journal has run and before the capture's first frame, `CgCapAdapter.pool_write(pool, offset,
   bytes, n)` for each `GPUMEM` record and `resource_write(key, key_len, bytes, n)` once per resource, whole (the
   replay assembles the parts). `resource_write` returns 1 when it restored the resource; the replay counts restored,
   refused and bytes (`CgCapReplayStats.res_*`, `gpu_bytes`) and the driver prints them.
3. Keys and bytes are for the renderer that recorded them; another renderer's adapter refuses keys it does not know (a
   magic and version at the key's start, as DKB's `DKBT` 1).

What to give, per renderer: the resources whose content is produced by earlier frames and read by later ones. A
render target written every frame before it is read needs nothing, but the renderer usually cannot tell, so DKB gives
every image that is not mirrored from its storage (live, or released after the GPU wrote it: the game makes the same
texture again next frame and gets the old content back), and the physical pools' bytes.

### Journal (captures that start mid-game)

A capture can start at any present (`cg_cap_rec_start(path, frames, 0)`) because the recorder keeps, from start-up,
the calls that built the objects alive now. Calls are grouped in epochs: an object's from its Initialize or SetDefaults
to the next one or its Finalize; a command buffer's recording from BeginRecording to the next. An entry holds a
reference on the epochs of the other objects it reads (a texture's Initialize its builder, RegisterTexture its texture
and view, CallCommands other recordings). An epoch goes when it is superseded and nothing alive reads it, or, with
its readers, at Finalize (and a reader that is an Initialize takes its own object with it: a texture made in a pool
that is gone, a window whose texture is gone; such an object has no current epoch from then on, and its next call
starts a new one). An Initialize reads, besides its builder, the objects the builder names at that moment (per setter
proc, its last call that names objects), so a call on a builder that names a finalized object goes alone: Unreal sets
one texture builder's storage for each of its textures without SetDefaults, and a pool finalized used to end every
texture made from that builder, in any pool, and the window presenting some of them. A finished recording outlives its command buffer's
Finalize and stays, however long unused, until control memory starting at or before the one it was made in is added
again (its handle lives there; DKB records a worker's jobs on a buffer it finalizes after each and calls dormant
recordings minutes later); a recording whose control memory is unknown goes when its handle was not submitted for
`cmd_keep_frames` (4). Builders and state objects an argument names (not the one a call acts on) are recorded with
their bytes (`CAP_IN_OBJSTATE`): games copy these structs with their own code. Register calls
keep one entry per slot, getters one per question, and setters (calls of class other on a builder or state object, or
named `Set...`) one per distinct call: a setter replaces an earlier one of its object's epoch only when the proc and
every argument (registers and input bytes) are the same, so each field keeps its last writer and the kept calls, run
in order, leave the object as all of them did (DKB sets its state objects for every draw without SetDefaults: 4
million ChannelMask calls in a gameplay journal). Over 2,000 streamed textures and 300 frames of recordings the
journal keeps 63 of 8,105 calls; a state object set 100,000 times keeps 24 (`t_cap_units`, which also checks the
fields). At the start the recorder writes the live objects (`LIVE`), the
memory, then the journal's calls (between `JOURNAL begin/end`), which the replay runs first, their inputs written
where they were and put back after.

### Replay

`cg_cap_replay_open` reserves the window if needed and refuses a capture made with another window; then each
`cg_cap_replay_frame` runs up to the next present:

- calls go to the adapter's procs, looked up by name once per proc (`PROC` records); missing ones are counted;
- a recording the journal rebuilds is made in control memory of the replay's own (host memory, given with
  `AddControlMemory` just before its `BeginRecording`, of the size the buffer had last): in the recorded run it was
  made in a block the game added long before, after recordings since gone, so it cannot be made at the same place, and
  a renderer that retires recordings when their control memory is added again (DKB) would retire it at the journal's
  next `AddControlMemory` of that block (`journal_ctl`);
- inputs are written at their recorded addresses first (the stack mostly);
- values the renderer chose are translated: handles returned by the recorded run (EndRecording, GetTextureHandle...)
  map to the ones the replay's renderer returned, in arguments and in input arrays (submits, texture binds); GPU
  addresses learnt from GetBufferAddress (with the pool's size) move by range, also inside `NVNbufferRange` arrays;
- waits are capped (`wait_cap_ns`, 1 s); callbacks get stand-ins from the adapter's `make_callback`: a stand-in runs
  the calls the game made inside the original callback (the replay reads ahead to the call's `RET` and takes them
  out); if the renderer never calls back, they run right after the call (`nested_late`);
- results are compared with the recorded ones (`ret_mismatch`, `out_mismatch`);
- after a present: the adapter's `finish`, `read_present`, `counters`; the image is compared with the capture's own
  (`IMAGE`) and dumped as `<tag>-fNNNN.png` (or `.rgba`: 8 bytes width, height, then RGBA).

`per_thread`: one frame is read, then a worker per recorded thread runs its calls in order; a call waits for every
item before it unless it is a command buffer call or getter without handle arguments, which wait only for the last
such "serial" item (memory, queue work, object state). Frame 0 (with the journal) runs serially. `first_frame`
fast-forwards: earlier frames run without queue work and waits (state and memory only).

Measurement: each frame reports its calls, the CPU time spent inside them (`plat_self_cpu_ns`) and the wall time, the
wall time the recorded run spent in the same top-level calls (`rec_ns`, from the RET records), the
memory restored, and the adapter's `CgCapCounters` (passes, draws, dispatches, copies, GPU ns, named extras).
`cg_cap_replay_main` prints them and writes `<tag>-frames.tsv`.

## Format (version 1)

Little-endian. A file is:

```
header      32 bytes   "CGNVNCAP", u32 version (1), u32 header size (32), u64 created ns, u64 reserved
chunk...               u32 "CHNK", u32 codec (0 raw, 1 LZ4 block, 2 LZH), u32 raw length, u32 stored length,
                       u32 CRC-32 of the stored bytes, u32 records, u64 frame at its start; then the stored bytes
index chunk            the same header with "INDX", raw: per frame {u64 frame, u64 offset of its first chunk, u64 seq, u64 0}
footer      32 bytes   "CGCAPEND", u64 index offset, u64 frames, u32 CRC-32 of the 24 bytes before, u32 0
```

A chunk holds whole records and decompresses alone; the writer ends a chunk at every frame boundary, so the index
points a reader at any frame. A file without a valid footer and index (cut, or the recording did not end) is refused
unless salvaging, which replays the whole frames before the damage. Records: `{u16 type, u16 flags, u32 length}`
then the payload, padded to 8 bytes. Types (layouts in `cap_int.h`):

| Type | Payload |
|---|---|
| 1 META | text `key=value` lines: format, library, `win_base`, `win_size` (the usable window: limit - base, 496 GiB by default), `win_span` (what the dirty table covers, 512 GiB by default; 0 for a capture of the host's own memory), host page, recorder settings, the host's info |
| 2 PROC | u32 id, u32 flags, name: the ids CALL records use (written before the first use) |
| 3 THREAD | u32 id, u32 0, u64 OS thread id (0 when unknown), name |
| 4 OBJTYPE | u32 id, u32 size, name: the object sizes the capture kept out |
| 5 REGION | u64 address, u64 length, u32 state (`PLAT_WIN_*`), u32 protection |
| 6 PAGES | u64 address, u32 pages, u32 0, u64 first blob id; then the pages (blob ids count up from 0 in the file) |
| 7 REFS | u64 n; n × {u64 address, u64 blob id}: pages equal to a stored one |
| 8 ZERO | u64 address, u64 length |
| 9 LIVE | u64 n; n × {u64 address, u64 size, u32 object type, u32 kind (1 object, 2 driver memory)} |
| 10 CALL | u64 seq, u64 parent seq, u64 ns since the start, u32 proc, u16 thread, u8 depth, u8 flags (1 journal, 2 raw), u8 x count, u8 v count, u8 inputs, 5 bytes 0; x registers (8 each), v registers (16 each), inputs: {u8 argument (+0x80: the state of that object argument, +0x40: memory an element of that input points to), 3 bytes 0, u32 length, u64 address} + bytes padded |
| 11 RET | u64 seq, u64 ns spent, u64 x0, 16 bytes v0, u8 outputs, 7 bytes 0; outputs as inputs |
| 12 FRAME | u64 frame, u64 last seq, u64 ns: the frame ends (after its present's RET and IMAGE) |
| 13 IMAGE | u64 frame, u32 width, height, format (1 RGBA8, 2 BGRA8), stride; rows |
| 14 GPUMEM | u64 pool object, u64 offset, u64 length; bytes only the GPU held |
| 15 NOTE, 16 STATS | text (STATS: the recorder's counts, last) |
| 17 JOURNAL | `begin` or `end` around the journal's calls |
| 18 END | the last record |
| 19 GPURES | u64 offset, u64 total, u64 length, u32 key length, u32 0; the key padded to 8; length bytes: part of a renderer's resource only the GPU held |
| 20 PDELTA | as PAGES (first blob 0): each page XOR the file's last version of that page since the frames began (after `JOURNAL end`) |

CALL records are in global sequence order (written under the recorder's lock as each call starts); a RET follows
when the call returns, so calls of other threads, and calls made inside a callback (depth > 0, `parent`), may come
between a CALL and its RET. Memory records always precede the call that needs them. Readers skip unknown types.

Compression: the start of a capture (memory snapshot, journal, GPU state) goes through LZH (`cap_lzh.cpp`: LZ77 with
hash chains over a 1 MiB window, one step of lazy matching, canonical Huffman codes per 64 K symbols; 8 chunks at a
time on 8 threads; 0.47 of DKB's pool pages, where LZ4 leaves 0.59), the frames through LZ4 (our own implementation;
1.4 GB/s compress, 3.1 GB/s decompress on an M4); `fast_start` keeps LZ4 for the start too. No third-party code.
Python's standard library has neither; `cg_cap_tool_main info|dump|verify|images` reads captures (`info` also shares
out each chunk's stored bytes among its record types, for the start and for the frames, and lists the procs the
journal holds most of).

## Using it

Recording, in a runtime (sketch):

```c
CgCapRecHost h = {.self = rt, .cpu = {offsetof(Cpu, x), offsetof(Cpu, v), 16}, .call_style = CG_CAP_CALL_CTX,
                  .make_proc = my_hostfn_register, .read_present = my_readback, .info = "title=...\n"};
cg_cap_rec_init(&h, &(CgCapRecConfig){.verify = 1});   // at start-up, after plat_win_init, before the first lookup
...
uint64_t nvn_proc_address(const char *name) {           // the runtime's lookup
    uint64_t real = ...;  void *fn = ...;
    uint64_t t = cg_cap_rec_wrap(name, real, fn, NULL);
    return t ? t : real;
}
...
cg_cap_rec_start("/path/outside/any/repo/frame.cgcap", 3, 0);   // from a control command: the next 3 frames
```

Replay: a runtime's `--replay` calls `cg_cap_replay_main(argc, argv, &adapter)`:
`replay CAPTURE [--out DIR] [--tag T] [--threads] [--from N] [--frames N] [--raw] [--no-dump] [--threshold N]
[--wait-cap-ms N] [--salvage]`; exit 0, 3 when an image differs from the capture's, 1 on an error.
`gfx/tools/cap_compare.py A_DIR B_DIR` compares two replays' PNGs (two renderers, or a replay against
`cg_cap_tool_main images`).

## Adapters

What each renderer needs (file:line in the trees as of 2026-11-29). Common to all: the replay process must be the
runtime's own executable (its renderer, its shader provider, its `plat_config` window), started with the capture
instead of the game.

**DKB** (wired in `dkb-cradle/runtime/cap_dkb.c`, 2026-11-29: `DKB_CAPTURE`, `dkb --replay`, `dkb --cap`; notes below
are the original plan against `dkb-ps5/runtime`):
- Recording: wrap in `nvn_proc_address` (`nvn_procs.c:51`), which both `nvnBootstrapLoader` (`ov_gfx.c:235-258`) and
  `nvnDeviceGetProcAddress` (`nvn_procs.c:75`) use; `make_proc` = `hostfn_register` (`nvn_procs.c:45`, procs are
  `void nvnp_X(Cpu *)`, `nvn_api.h:13`); layout `{0, 512, 16}` (`cpu.h:8-31`). `read_present`: `vk_present_capture`
  / `vk_present_captured` (`vk_present.c:475-488`, the swapchain image) or `GfxBackend.read_texels` (`gfx.h:192`) on
  the presented texture. `flush_gpu` (done in `cap_dkb.c`): the write-back of mirrored render targets in CPU-visible
  pools (`GfxBackend.guest_read`), then `GfxBackend.cap_snapshot`: the physical pools' bytes to `cg_cap_rec_gpu_data`
  (`vk_memory.c` `vk_mem_cap_physical`) and every image that is not mirrored to `cg_cap_rec_gpu_resource`
  (`vk_texture.c` `vk_texture_cap_snapshot`, key `DKBT` 1: the texture object's fields and the image's format and
  shape); the replay's `pool_write` / `resource_write` call `vk_mem_cap_physical_write` / `vk_texture_cap_restore`.
  `DKB_CAPTURE_GPU=0|pools|images` in a replay restores none or one part (to compare). GPU results written into guest
  memory are announced (`cg_cap_rec_gpu_write_begin` / `cg_cap_rec_gpu_wrote`): render target write-backs
  (`vk_texture.c` `write_back`, `wb_land`), counter reports (`vk_exec_xfer.c` `write_counter_at`, `vk_sync.c`
  `gts_submission_cb`) and events (`event_cb`). Scope `CG_CAP_SCOPE_READ` (`DKB_CAPTURE_SCOPE=all` for every page);
  the module window has no write watch, so its pages in the scope are hashed at each sync. `obj_sizes`: `NVNprogram`
  0xa0. Conditional rendering (`vk_exec_xfer.c` `cond_enabled`) reads a counter report not done yet as 0, so it draws
  or not by how far the GPU got: `DKB_COND_WAIT=1` (the replay's default) waits for reports of issued submissions.
- Replay: `get_proc` = the `procs[]` bsearch (`nvn_procs.c:51`) returning the host function; `call` = fill a zeroed
  `Cpu` (`cg_cap_regs_to_ctx`), call `nvnp_X(&cpu)`, read back; a thread that runs NVN needs the runtime's
  per-thread state (a guest thread object for `NVN_BLOCKING`, `kern_core_away`). `make_callback`: a hostfn whose
  function calls `fn(user, regs)`. Present: `nvnQueuePresentTexture` (`nvn_api_obj.c:784`) then `finish`
  (`GfxBackend.finish`) and the capture hooks above; counters from `gfx_stats` / `exec_frame`.

**Orbitals** (`pmocer-latibro/runtime`):
- Recording: the same lookup (`gfx/nvn/procs/nvn_procs.c:57`, registered at `:48-56`, bootstrap `sdk/ov/ov_gfx.c:162`),
  same `Cpu` layout (`cpu/cpu.h:8-24`). The NVN2 `ProgramBuilder*` procs are the game SDK's own recompiled functions
  (`nvn2_use_sdk_proc`, `nvn_procs.c:62`): guest code, not host functions; leave them unwrapped (their effect is in
  guest memory) or wrap with a `make_proc` that can call guest code. `read_present`: `GfxBackend.read_texels` as
  `runtime/gfx/cap/cap_replay.c` `save_png` does, or `vk_present_screen_shot` (`gfx/nvn/host/gfx_present.c:558`).
  `flush_gpu`: what `cap_record.c` `write_gpu_textures` and `vk_mem_cap.c` already collect.
- Replay: as DKB; present `nvn_api_obj.c:766`; counters from `perf_gpu_stats` and `vk_pt_*` (the existing
  `--replay` prints them, `cap_replay.c`). Its back-end capture (`runtime/gfx/cap/`) stays useful below the API.

**Grapnel** (`Grapnel/host`):
- Recording: wrap in `nvn_native_proc` (`nvn_native.c:3251`), which `nvnBootstrapLoader` (`:3313`), the proc address
  and the SDK exports routed through `nvn2_dispatch` (`:3297`) all use; `make_proc` = `hos_hostcall` (`:3269`); procs
  are `void n_X(Ctx *, void *)` (`:36`): `CG_CAP_CALL_CTX_USER`; layout `{offsetof(Ctx, x), offsetof(Ctx, vreg), 16}`
  (the generated `GuestContext`, `nx2/rtgen.py`). Its guest pointers are `A64_MEM + address` (`nx2/rtgen.py:42`):
  the capture needs guest == host, so Grapnel must be on CradleKit's window first (`A64_MEM` 0).
- Replay: `get_proc` from the `impls[]` table, `call` through a `Ctx`; present `nvnQueuePresentTexture`
  (`nvn_native.c:2587`) reaches `rx_nvn_present` (`:2599`), the renderer behind `MkwVkHost` (`gpu/vk/vk_api.h`).

**Recompia**: wrap in `proc_address`, which `bootstrap_loader` (`runtime/src/gfx/nvn/nvn_loader.cpp:110`) and the
proc address use; its `::Ctx` keeps v registers as `v[i].d[]` (offsetof for the layout); its `nvn2_sizes.inc` gives
the NVN2 object sizes for `obj_sizes`.

## Tests and numbers

`t_cap_units` (codecs, CRC, hash, PNG decoded back by a small inflate, image diff, table consistency, tracker,
journal bounds and setter compaction, the `(ctx, user)` style), `t_cap_roundtrip` (from the first call and mid-game:
same calls with the same arguments, nested callback calls through the stand-in, memory equal at the same addresses,
objects and control memory untouched, images equal; fast-forward; the driver and the tool), `t_cap_scope`
(`CG_CAP_SCOPE_READ`: pools only, a page of the game's own never stored; a write-back not stored; a page rewritten
every frame as `PDELTA`; the start gate against another thread calling every 0.2 ms: without the gate 165 of its
calls fell between the snapshot and the capture), `t_cap_threads` (three recording threads: serial replay in the
recorded global order, per-thread replay in each thread's order on several OS threads), `t_cap_corrupt` (79 cut
lengths refused, salvage gives only intact frames; 160 byte flips refused or harmless; junk, empty, missing, other
version). Passing on macOS (M4); earlier also on Linux x86-64 (Ubuntu 24.04, kernel 6.8, OS write watch) and Windows
11 (mingw build); PS5 compiled only.

DKB, 30 frames from 175 s of Bananza's opening (480x270 images; `dkb --cap info` gives the breakdown):

| | before (2026-11-29, LZ4, every page) | after |
|---|---|---|
| file | 1,991 MiB | 545 MiB |
| start: memory pages | 1,004 MiB (1.17 M pages of 4.0 GiB committed) | 402 MiB (pools: 2.8 GiB followed, 217 K pages; LZH) |
| start: journal calls | 279 MiB (10.2 M calls) | 28 MiB (1.96 M calls) |
| start: GPU state | 99 MiB | 71 MiB |
| frames | 607 MiB (20.2 MiB a frame) | 43 MiB (1.4 MiB a frame, 6,634 pages as `PDELTA`) |
| replay of frame 0 (journal) | 10.15 M calls, CPU 2,046 ms, wall 5,686 ms | 1.99 M calls, CPU 969 ms, wall 1,375 ms |

The pool pages are compressed texture data: LZH stores them at 0.47 of their size (LZ4 0.59; Python's lzma at
preset 1 does 0.54 to 0.30 on the same pages), so the start cannot shrink much further without leaving out pool
contents the frames do not read, which the recorder cannot know.

Fidelity (`gfx/tools/cap_compare.py`, threshold 2; pixels over it per frame; the live run and the replays with
`DKB_COND_WAIT=1`):

| capture | replay 1 vs live | replay 2 vs live | replay 1 vs replay 2 |
|---|---|---|---|
| 30 frames from 175 s, before (2026-11-29) | 11 of 30 frames differ: 34 px (HUD) or 112-2,359 | | |
| the same, again, before (old build, conditions by timing) | 26 of 30: 10-6,315 | | 14 of 30: 34-6,197 |
| 30 frames from 175 s, after | 20 of 30: 2-2,709 | 21 of 30: 4-2,788 | 22 of 30: 12-2,822 |
| 30 frames from 60 s (loading), after | 4 of 30: 201-254 | 2 of 30: 197-254 | 2 of 30: 201-217 |
| 120 frames from 175 s, after (662 MiB: start 498, frames 164) | 120 of 120: 4,609-7,635 | 120 of 120: 4,575-30,463 | 89 of 120: 10-28,966 |

Every kind of difference against the live frames also occurs between two replays of the same file, at the same
places (the HUD icon at 46-51, 30-38: 34 px up to 23 a channel; a scene-wide pattern of about 2,500 px up to 30; the
lower-right spot of the loading screen): the renderer's run-to-run variation ("Not done / limits"), not missing input.
Not so the 120-frame capture: both replays differ from every live frame by 4,600-7,600 pixels (up to 36 a channel, the
scene's lit areas, from frame 0 on, not a frame offset) while agreeing with each other in its first frames; that
difference is not explained.
The 2,359 and 6,315-pixel frames of the captures made before came from conditional rendering decided by GPU timing:
with `DKB_COND_WAIT=1` the 631 conditions of a replay are decided the same in two replays (logged and compared).


`b_cap` (M4): page hash 14-20 GB/s; LZ4 1.4 GB/s compress, 3.1 GB/s decompress; a mock command buffer call
122 ns direct, 211 ns through the thunk while armed (journaling), 300 ns while capturing; a hashing sync of 16 MiB
2.1 ms.

## Not done / limits

- DKB is wired (dkb-cradle); so are the HOS library's games on the graphics core (`hos/nvn/cap_hos.c`,
  `gfx_core.c` `core_cap_snapshot`: the device copies of the pools the CPU cannot see, `cg_core_gpu_pools`, and every
  image the GPU drew or copied into, `cg_core_gpu_images`, colour, depth and stencil, restored by
  `cg_core_pool_restore` / `cg_core_restore_image`; Orbitals' first 3D area: 512 MiB of pools and about 590 images,
  735 MiB, 1.7 s); Grapnel is not. DKB's GPU state at a capture's start costs about 200 MiB of physical pool and
  165-330 MiB of images, held in memory until the journal is written, and 0.2-1.6 s.
- Orbitals (HOS, 2026-12-03): a capture of the first 3D area replays its 60 frames, but about 62,000 of the 129,600
  pixels of each 480x270 picture differ from the recorded ones (mean 7 a channel): the scene's static geometry writes
  its base colour into the G-buffer but not its normals and custom data (targets 1 and 4 of the base pass), so it is
  lit black. Programs, draws and memory (also with `CAPTURE_SCOPE=all`) are the recorded run's; what is left differs
  in the renderer: the graphics stages' storage buffers read through constant bank 3 come out at address 0 by the
  thousand in a replay's batch (`core: batch: ... storage buffers not found`), where the game's log has a handful (it
  logs its first batches only).
- Multisample images are not in DKB's GPU snapshot (`vk_texture_cap_snapshot` counts them as left out): Vulkan has
  no copy between a multisample image and a buffer, so they need a shader pass each way (a compute read of every
  sample, a per-sample fragment write back, depth through `gl_FragDepth`, stencil per bit); not written. None was
  live in Bananza's captures so far (the capture log says how many were left out).
- DKB does not replay deterministically, whatever the capture holds: two replays of one capture differ from each other
  as much as from the live frames ("Tests and numbers"). Conditional rendering decided by GPU timing was one cause and
  is gone (`DKB_COND_WAIT`); what is left also happens with the GPU idle after every submission
  (`DKB_REPLAY_SERIAL=1`), with the same conditions decided, and with the same uniform data: in a frame dump
  (`DKB_DUMP`) of two replays the first difference is a compute dispatch's output buffer, whose inputs compare equal.
  Not traced further (the depth input is compared at the dump's 8-bit precision only).
- `CG_CAP_SCOPE_READ` is complete only for calls whose pointer arguments the table sizes: the capture counts the
  others (`unsized_ptr_calls`, by proc in `STATS`); a renderer that reads guest memory outside pools, inputs and
  deferred arrays (none known) would need its ranges added.
- The journal keeps one entry per distinct setter call of every live state object, and every call of the recordings
  still in use: about 2 million entries after three minutes of Bananza, run at frame 0 (a few seconds).
- Values a renderer chose that the game stores in guest memory (bindless texture handles in a uniform buffer, GPU
  addresses inside indirect or descriptor data) are not translated: the replay renderers must agree on those
  encodings (DKB and Orbitals do: GPU address == guest address for CPU-visible pools, handle = sampler << 20 | id).
- A renderer's private state that is not rebuilt by calls (how much command memory it has left, which window texture
  it acquires) can differ in a mid-game replay; callbacks may then come at other times (`nested_late`).
- Stack arguments (a ninth integer argument) are not recorded; no NVN proc has one.
- Per-thread replay of frame 0 is serial; nested calls in per-thread mode run after their call.
- `ProgramBuilder` passthrough (Orbitals) and guest-code callbacks cannot run without the game.
