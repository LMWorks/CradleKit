// SPDX-License-Identifier: GPL-3.0-or-later
// The core's internal interface: the backend-neutral parts (formats, block-linear layout, byte ranges, the bindless
// table, program summaries, the pass builder and its schedule) and the back-end boundary below the schedule.
#pragma once
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include <map>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

#include "cradlegfx/core.h"
#include "platform.h"
#include "ps5_cpu_profile.h"

namespace cg {

#ifdef __PROSPERO__
inline constexpr bool ps5_submit_optimizations = true;
#else
inline constexpr bool ps5_submit_optimizations = false;
#endif

// Appends n bytes to a cache file (created when missing), its path UTF-8 as for plat_file_*; false: not all landed
inline bool file_append(const char *path, const void *data, size_t n) {
#if defined(_WIN32) || defined(__PROSPERO__)   // (fopen takes no UTF-8 path there, or misses the PS5's files in RAM)
    PlatFile *f = plat_fs_open(path, 1, nullptr);
    const int64_t end = f ? plat_file_size(path) : 0;
    if (!f) f = plat_fs_create(path, nullptr);
    if (!f) return false;
    size_t put = 0;
    while (end >= 0 && put < n) {
        const uint32_t part = (uint32_t)(n - put < (1u << 30) ? n - put : 1u << 30);
        const int64_t k = plat_file_pwrite(f, (const uint8_t *)data + put, part, (uint64_t)end + put);
        if (k <= 0) break;
        put += (size_t)k;
    }
    plat_file_close(f);
    return put == n;
#else   // (O_APPEND: whole against another process's appends)
    FILE *f = fopen(path, "ab");
    if (!f) return false;
    const bool ok = fwrite(data, 1, n, f) == n;
    return fclose(f) == 0 && ok;
#endif
}

// The slots a program keeps (Program::st): its stages, then the header-only stage NVN 2 binds with a mesh stage
// (CG_STAGE_MESH_PRIMITIVES: never translated, its program header read by the mesh stage's translation)
#define CG_PROG_SLOTS (CG_STAGES + 1)

// ---- formats (format.cpp)
enum { FMT_COLOR_FLOAT, FMT_COLOR_INT, FMT_DEPTH, FMT_STENCIL, FMT_DEPTH_STENCIL, FMT_COMPRESSED };
struct FormatInfo {
    uint8_t bpb, bw, bh;   // bytes a block, block width and height in texels (1 x 1 uncompressed); bpb 0: unknown
    uint8_t kind;          // FMT_*
};
FormatInfo format_info(uint32_t nvn_format);
struct BufferImageFootprint {
    uint64_t bytes;
    uint32_t row_length, image_height;   // in texels; 0 is tight
    uint64_t split_stride;   // byte pitch when Vulkan needs a region per slice
};
BufferImageFootprint buffer_image_footprint(const CgRecCopyBufImage &c, FormatInfo f);
// What a pixel stage's output is to a colour target of this format, as the translation names it (cradlegfx/shader.h
// CG_SHADER_TYPE_*): 0 float (every format that is not FMT_COLOR_INT), 1 a signed integer, 2 an unsigned one
int format_color_type(uint32_t nvn_format);

// ---- the Tegra block-linear layout (blocklinear.cpp)
struct LevelLayout {
    uint64_t offset, size;   // of the level inside one layer
    uint32_t w, h, d;        // in blocks (texels for uncompressed formats); d: 3D slices
    uint32_t row_bytes;      // w * bpb
    uint32_t gx;             // GOB columns it is laid out with (a sparse texture's tiled levels: whole 64 KiB tiles)
    uint8_t th, td;          // block height and depth (log2 GOBs) the level uses
    uint8_t bpb;
    uint8_t gob;             // the image's gob_order (CG_GOB_*)
};
// The level's place and shape; 0 when the format is unknown or the level is past the image's
int level_layout(const CgImage *img, uint32_t level, LevelLayout *out);
// Fill the first count levels in storage order.
int level_layouts(const CgImage *img, uint32_t count, LevelLayout *out);
// Byte offset of block (x, y, z) of a level, x in bytes, inside the level
uint64_t bl_offset(const LevelLayout &L, uint32_t xb, uint32_t y, uint32_t z);
// The level's slices z0 .. z0 + nz - 1 between block-linear (src: the level's first byte, size L.size) and tight
// rows (dst: row_pitch a row, slice_pitch a slice). Pitch images (img->linear) are row copies.
void deswizzle(const CgImage *img, const LevelLayout &L, const uint8_t *src, uint32_t z0, uint32_t nz, uint8_t *dst,
               uint64_t row_pitch, uint64_t slice_pitch);
void swizzle(const CgImage *img, const LevelLayout &L, uint8_t *dst, uint32_t z0, uint32_t nz, const uint8_t *src,
             uint64_t row_pitch, uint64_t slice_pitch);
// Allowed writeback ranges, when present, are sorted, disjoint guest addresses.
int image_writeback_texels(uint8_t *base, const CgImage *img, const CgView *view, const CgRegion *r,
                           uint8_t *src, uint64_t row, uint64_t slice, bool marks = true,
                           const CgRange *allowed = nullptr, size_t allowed_count = 0);
int image_visit_texels(const CgImage *img, const CgView *view, const CgRegion *r, uint8_t *lin,
                       uint64_t row, uint64_t slice, CgTexelSpanFn visit, void *user);

// ---- byte ranges (blocklinear.cpp): a set of [lo, hi) intervals, sorted and merged, of fixed capacity. When it is
// full the two closest neighbours merge (over the gap between them: never "everything"; the first such pair when gaps
// tie); merges counts that. An add finds its place by binary search; the gaps are kept in a heap once the set first
// fills, so a full set does not scan for the closest pair.
struct RangeSet {
    static const int CAP = 1024;
    uint64_t lo[CAP], hi[CAP];
    int n = 0;
    uint64_t merges = 0;
    void clear() { n = 0, last = 0, gaps_live = 0, gaps.clear(); }
    void add(uint64_t a, uint64_t b);
    int overlaps(uint64_t a, uint64_t b) const;
    bool clean_gap(uint64_t a, uint64_t b, uint64_t &begin, uint64_t &end) const;
    struct Gap { uint64_t size, left; };   // the gap after the interval that starts at left

  private:
    std::vector<Gap> gaps;                 // a min-heap by (size, left); stale entries are dropped when met
    int gaps_live = 0;                     // gaps holds every current gap (and maybe stale ones)
    int last = 0;                          // the interval the last add met or made
    int first_end(uint64_t a) const;       // the first interval that ends at or after a (n: none)
    void gap_push(int k);                  // the gap after interval k changed or appeared
    int closest();                         // the first interval of the closest pair
};

// ---- the descriptor pools' table (blocklinear.cpp): NVN's texture and sampler pools by id, which the back end
// mirrors into its pool arrays (gen: an entry's change since the back end last wrote it)
struct TexEntry {
    CgImage img;
    CgView view;
    uint64_t key;    // cg_image_key
    uint32_t gen;    // changes with the entry
    uint8_t valid;
    uint8_t queued;  // in dirty_tex
};
struct SampEntry {
    CgSampler s;
    uint32_t gen;
    uint8_t valid;
    uint8_t queued;  // in dirty_samp
};
struct Bindless {
    std::vector<TexEntry> tex;
    std::vector<uint64_t> live_tex;   // occupied texture ids, one bit per slot
    uint64_t live_tex_lo = UINT64_MAX, live_tex_hi = 0;
    std::vector<SampEntry> samp;
    uint64_t patches = 0;   // entries written (each a patch of the back end's table)
    // Entries changed since the back end last took them (it mirrors them into its pool arrays), each once
    std::vector<uint32_t> dirty_tex, dirty_samp;
    void set_texture(uint32_t id, const CgImage *img, const CgView *view);
    void set_sampler(uint32_t id, const CgSampler *s);
    const TexEntry *texture(uint32_t id) const { return id < tex.size() && tex[id].valid ? &tex[id] : nullptr; }
    const SampEntry *sampler(uint32_t id) const { return id < samp.size() && samp[id].valid ? &samp[id] : nullptr; }
};
static inline uint32_t handle_tex(uint64_t h) { return (uint32_t)(h & 0xfffff); }
static inline uint32_t handle_samp(uint64_t h) { return (uint32_t)((h >> 20) & 0xfff); }

// ---- virtual pools (virt.cpp; gfx/core/README.md, "Virtual pools"): which pages of which pool a virtual pool's pages
// are. The core resolves every GPU address of a submit, a texture entry, a present and a read through it, so that
// everything below (the pass builder, the back end's pools, images, write tracking and write-backs) sees the pages'
// own addresses; the back end's guest page table maps the virtual pages too (Backend.pool_map).
struct VirtMap {
    struct Pool { uint64_t addr, size; uint32_t flags, owners; };   // CG_POOL_* (CG_POOL_VIRTUAL among them); how
                                                            // many registrations of the same range hold it
    struct Run { uint64_t vhi, plo; };                      // [vlo, vhi) -> [plo, plo + vhi - vlo)
    std::vector<Pool> pools;                                // by address
    std::map<uint64_t, Run> runs;                           // by vlo; neighbours that continue each other are merged
    uint64_t lo = UINT64_MAX, hi = 0;                       // [lo, hi) holds every virtual pool (a quick no)
    mutable PlatMutex lock = PLAT_MUTEX_INIT;               // shared: resolves (any thread); exclusive: changes
    enum { SEG_NONE, SEG_MAPPED, SEG_UNMAPPED };
    const Pool *pool_of(uint64_t a) const;                  // the virtual pool holding a, or NULL
    int has(uint64_t a) const { return a - lo < hi - lo && pool_of(a); }
    // The segment of [a, a + n) that starts at a, up to where its mapping changes: SEG_NONE (a is in no virtual pool:
    // *pa a, *len n), SEG_MAPPED (*pa the other pool's address, *len up to the run's end) or SEG_UNMAPPED (*pa a, *len
    // up to the next mapped page or the pool's end)
    int segment(uint64_t a, uint64_t n, uint64_t *pa, uint64_t *len) const;
    // [a, a + n) as one range of another pool: its address when the whole range is one mapped run, else a; *how
    // (optional) the SEG_* of its first segment, SEG_MAPPED with the run shorter than n counted as SEG_UNMAPPED + 8
    uint64_t resolve(uint64_t a, uint64_t n, int *how = nullptr) const;
    // (no locking below: the caller holds lock exclusively)
    // A pool registered again is one pool until its last owner goes; false: it keeps the size and flags it had, which
    // are not these
    bool pool_add(uint64_t addr, uint64_t size, uint32_t flags);
    bool pool_remove(uint64_t addr);                        // true: the last owner's, its pages unmapped
    int check(const CgPoolMapping *m, int n) const;         // 1: every mapping inside a virtual pool, 4 KiB aligned
    void map(const CgPoolMapping &m);
    // Unmaps the virtual pages mapped into [plo, phi) of other pools (a pool removed); the virtual ranges into out
    void unmap_target(uint64_t plo, uint64_t phi, std::vector<CgRange> *out);
private:
    void cut(uint64_t vlo, uint64_t vhi);                   // [vlo, vhi) unmapped
};
// What resolving a batch's recordings did (counts, the core's log)
struct VirtStats { uint64_t resolved, images_split, ranges_cut, unmapped, records_split; };
// The recordings with every address in a virtual pool resolved: recs and bytes in place, a recording copied into
// bufs (kept for the next call) only when it has such an address. Writes into several runs (updates, copies, fills)
// become one record per run; a bound range longer than its run is cut to it; an image across runs, and anything over
// pages not mapped, keeps its virtual address (in no pool: as on the console, nothing there).
void virt_resolve_recs(const VirtMap &m, const void **recs, size_t *bytes, int n,
                       std::vector<std::vector<uint64_t>> *bufs, VirtStats *st);
// One image's address resolved (0: it stays as it is)
int virt_resolve_image(const VirtMap &m, CgImage *img, VirtStats *st);
// (tests: a core's texture table and virtual pool counts)
const Bindless &core_bindless(CgCore *c);
VirtStats core_virt_stats(CgCore *c);

// ---- what the core knows of a program's stages once translated (shaders.cpp fills it)
// A texture handle a stage reads from a user uniform bank at a fixed place (NVN 2's uniform data):
// word (bank, offset) << shift, ORed with word (bank2, offset2) << shift2 when two; count handles 1 << size_shift apart
struct HandleRef {
    uint8_t bank, bank2, shift, shift2, two, size_shift;
    uint16_t count;
    uint32_t offset, offset2;
};
static const int MAX_HANDLE_REFS = 24;
struct StageSummary {
    uint8_t present;
    uint8_t mem_write;   // may write storage buffers or through global pointers
    uint32_t ubo_mask;   // user uniform slots read (bit i: NVN uniform slot i = constant bank i + 3)
    uint32_t tex_mask;   // textures read through handles in bank 2's slot words (bit i: the word at 0x20 + 8 i; NVN 1)
    uint8_t tex_dynamic; // textures read through handles from elsewhere (NVN 2's uniform data): refs, which the builder
                         // reads from the bound uniform bytes when it knows them (rule 6)
    uint8_t tex_unknown; // of those, handles it cannot read (not in a user uniform bank, computed per draw, an image the
                         // stage writes, more than MAX_HANDLE_REFS)
    uint8_t nrefs;
    HandleRef refs[MAX_HANDLE_REFS];
    uint32_t inputs;     // vertex stage: attributes read
    uint32_t colors;     // pixel stage: the colour components it writes, 4 bits a target as a channel mask (its output map)
};
struct ProgramSummary {
    uint8_t ready, failed;
    uint8_t emulated;   // its geometry stage runs through the emulation (which reads the indices on the CPU)
    uint8_t vertex_global_readonly = 0;   // all vertex variants proved free of buffer stores
    // Derived by finalize_program_summary before the summary is published: the graphics stages (all but CS), whether
    // a graphics stage writes memory, and, over every present stage (CS included), dynamic and unknown textures
    uint8_t gfx_stage_mask = 0, gfx_mem_write = 0, any_tex_dynamic = 0, any_tex_unknown = 0;
    StageSummary st[CG_STAGES];
};
inline void finalize_program_summary(ProgramSummary &sum) {
    sum.gfx_stage_mask = sum.gfx_mem_write = sum.any_tex_dynamic = sum.any_tex_unknown = 0;
    for (int sg = 0; sg < CG_STAGES; ++sg) {
        const StageSummary &ss = sum.st[sg];
        if (!ss.present) continue;
        sum.any_tex_dynamic |= uint8_t(ss.tex_dynamic != 0);
        sum.any_tex_unknown |= uint8_t(ss.tex_unknown != 0);
        if (sg == CG_STAGE_CS) continue;
        sum.gfx_stage_mask |= uint8_t(1u << sg);
        sum.gfx_mem_write |= uint8_t(ss.mem_write != 0);
    }
}
// The colour components (4 bits a target, as a channel mask) a draw of the program may write: those its pixel stage
// writes, none without a pixel stage, all while it is not translated. NVN writes only the output map's components
// and keeps the target's value elsewhere; Vulkan leaves an attachment component the stage has no output for undefined
inline uint32_t program_colors(const ProgramSummary *ps) {
    if (!ps || !__atomic_load_n(&ps->ready, __ATOMIC_ACQUIRE)) return 0xffffffffu;
    return ps->st[CG_STAGE_FS].present ? ps->st[CG_STAGE_FS].colors : 0;
}

// ---- the pass builder (pass.cpp): one batch's records to passes and a schedule, pure logic
enum { LOAD_LOAD = 0, LOAD_CLEAR = 1 };
struct Attach {
    CgImage img;
    CgView view;
    uint64_t key;
    uint64_t lo, hi;         // the bytes it covers (the view's layers)
    uint32_t w, h;           // of the view's level
};
enum { SPLIT_NONE = 0, SPLIT_TARGETS, SPLIT_DEP, SPLIT_FEEDBACK, SPLIT_BARRIER, SPLIT_OTHER };
enum { PASS_INDIRECT_INDEXED = 1, PASS_INDIRECT_ARRAYS = 2, PASS_INDIRECT_NORMALIZE = 4 };
struct Pass {
    uint32_t ncolor;
    uint8_t has_color[CG_MAX_COLOR], has_depth;
    Attach color[CG_MAX_COLOR], depth;
    uint8_t load[CG_MAX_COLOR], load_depth, load_stencil;   // LOAD_*
    union { float f[4]; uint32_t u[4]; } clear[CG_MAX_COLOR];
    float clear_depth;
    uint32_t clear_stencil;
    uint32_t w, h;
    uint32_t draws, clears_in_pass;
    uint8_t indirect;        // PASS_INDIRECT_*
    uint8_t gs_scan_unneeded; // every direct draw has a known non-emulated program
    uint8_t elided;          // rule 9: its clears all went to later passes; not encoded (no IT_BEGIN / IT_END)
    // Attachments the pass may write (a draw's channel mask, depth or stencil writes, a clear): one loaded and never
    // written is stored with STORE_OP_NONE, its memory left as it was (pass.cpp, "Store actions")
    uint8_t wrote[CG_MAX_COLOR], wrote_depth, wrote_stencil;
    uint8_t read_ds;          // a draw may test depth or stencil (reads the depth attachment's tiles)
    uint8_t begun_by;        // SPLIT_*: why the pass before it ended (SPLIT_NONE: it is the batch's first)
    // SPLIT_DEP: the work that ended the pass before, the range of it that met that pass, and what it met
    uint16_t split_op;
    uint8_t split_met;       // 1: a draw's reads, 2: the attachments (written), 3: the attachments (read by it)
    uint64_t split_addr, split_size;
};
// Spans include any padding between records, through the last record.
inline uint64_t indirect_span(uint32_t draws, uint32_t stride, uint32_t bytes) {
    stride = stride ? stride : bytes;
    return draws && stride >= bytes && !(stride & 3) ? (uint64_t)(draws - 1) * stride + bytes : 0;
}

enum { IT_BEGIN, IT_END, IT_REC };
struct Item {
    uint32_t kind;           // IT_*
    uint32_t pass;           // IT_BEGIN / IT_END: the pass
    const CgRecHdr *rec;     // IT_REC
    uint32_t vertex_streams = 0;   // the draw bindings used, or all bits if its program was pending
    uint8_t end_reason = SPLIT_NONE;   // IT_END: what closed the scheduled pass
};
struct SubmitSample;
struct BuildEnv {
    const Bindless *bt;
    const ProgramSummary *const *progs;   // by program id; NULL entries: unknown
    size_t nprogs;
    int no_target_merge, no_hoist, no_clear_load;
    // Versions (pass.cpp "Versions"): transfers that would end a pass because its draws read their bytes are written
    // into [scratch_lo, scratch_hi) instead (GPU-only memory the back end has as a pool); 0, 0: no versions
    int no_version;
    uint64_t scratch_lo, scratch_hi;
    // The bytes the CPU sees at [addr, addr + size) (a CPU-visible pool's guest memory), or NULL: the builder reads
    // index data with it to bound the vertices a draw reads. What the GPU wrote is never read this way (BuildState
    // gpu_written). NULL: no CPU bytes.
    const uint8_t *(*cpu_bytes)(void *user, uint64_t addr, uint64_t size);
    void *cpu_user;
    int no_clear_fold;   // rule 9 off: a pass that only clears is kept
    int no_handles;   // rule 6 off: NVN 2's handles are not read, and a barrier ends a pass with a draw that has them
    SubmitSample *profile = nullptr;
    bool (*prepare_scratch)(void *user) = nullptr;
    void *scratch_user = nullptr;
    bool (*cpu_handle_range)(void *user, uint64_t addr, uint64_t size, CgRange &range) = nullptr;
    uint64_t *handle_words = nullptr;
    int skip_feedback_count = 0;
    const VirtMap *virt = nullptr;   // active mappings, held shared by the caller
    const size_t *const *transfer_offsets = nullptr;
    const size_t *transfer_counts = nullptr;
};
struct Schedule {
    std::vector<Pass> passes;
    std::vector<Item> items;
    std::vector<uint32_t> query_draws = {0};
    std::vector<int> query_ops;
    uint32_t timestamp_count = 0;
    // counts of this batch (added to the frame's)
    uint64_t draws, clears_load, clears_in_pass, dispatches, transfers, target_binds, target_merges, hoisted;
    uint64_t splits_dep, splits_feedback, splits_barrier, splits_other, feedback_draws, load_bytes, store_bytes;
    uint64_t stores_kept, store_kept_bytes;   // attachments loaded and not written: no store (STORE_OP_NONE)
    uint64_t range_merges;
    uint64_t versions, version_draws, version_writebacks, version_bytes, version_grows, version_full;
    uint64_t handle_draws, handle_unknown;   // draws with NVN 2's handles: all read (rule 6), and not all
    uint64_t clears_folded, passes_elided;   // rule 9: clears moved into a later pass, clear-only passes left out
    uint64_t index_bounds;   // indexed draws whose vertex reads were bounded by their indices   // transfers versioned, draws bound to
                                                                           // versions, extents written back, bytes copied
    uint64_t scratch_used;   // past scratch_lo
    void reset();
    // Records the builder makes (versions, their bindings): items point into these, valid until the next reset
    CgRecHdr *rec_alloc(uint32_t bytes);
    std::vector<std::unique_ptr<uint64_t[]>> chunks;
    size_t chunk = 0, chunk_used = 0;
};
// The bound state the rules read; NVN's state lasts across command buffers and submits, so it carries over batches
struct BuildScratch {
    struct Cleared {
        uint32_t pass, slot;   // slot CG_MAX_COLOR: depth and stencil
        Attach a;
    };
    RangeSet reads, writes, transfer_writes;
    std::vector<Cleared> cleared;

    void clear() {
        reads.clear();
        writes.clear();
        transfer_writes.clear();
        cleared.clear();
        reads.merges = writes.merges = transfer_writes.merges = 0;
    }
};
struct BuildState {
    BuildScratch scratch;
    uint32_t program = 0;
    CgVattr vattr[CG_MAX_VERTEX] = {};
    CgRange vbuf[CG_MAX_VERTEX] = {};
    CgRange ubo[CG_STAGES][CG_MAX_UBO] = {};
    uint64_t tex[CG_STAGES][CG_MAX_TEX] = {};   // the handles bank 2 holds (CG_REC_CONST of bank 2: NVN 1's slots)
    int32_t scissor[4] = {0, 0, 0x7fffffff, 0x7fffffff};
    uint32_t vstride[CG_MAX_VERTEX] = {}, vdivisor[CG_MAX_VERTEX] = {};
    int32_t restart = 0;
    uint32_t restart_index = 0;
    // Buffer bytes the GPU may have written (every transfer's destination, ever: a superset), whose CPU bytes may be
    // stale; gpu_unknown once compute ran (its writes are not tracked): no CPU bytes are trusted after it
    RangeSet gpu_written;
    int gpu_unknown = 0;
    // the write state the store actions follow (pass.cpp "Store actions"): channel masks, CG_STATE_DS's fields (ds_known
    // 0: not seen yet, a draw counts as writing depth and stencil), stencil write masks front, back, raster discard
    uint32_t chmask = 0xffffffffu, ds[12] = {}, stencil_wmask[2] = {0xff, 0xff};
    int ds_known = 0, raster_discard = 0;
};
// Forms the passes of n recordings run in order as one batch. The schedule's items point into the recordings.
size_t rec_min_payload(uint32_t op);
extern const size_t rec_min_payload_table[CG_REC_OP_COUNT];
bool rec_record_valid_complex(const CgRecHdr *h);
inline bool rec_record_valid_inline(const CgRecHdr *h, size_t avail) {
    if (avail < sizeof(CgRecHdr) || h->size < sizeof *h || (h->size & 7) || h->size > avail || h->op >= CG_REC_OP_COUNT)
        return false;
    if (h->size < sizeof *h + rec_min_payload_table[h->op]) return false;
    switch (h->op) {
    case CG_REC_VIEWPORTS: case CG_REC_SCISSORS: case CG_REC_DEPTH_RANGES:
    case CG_REC_VATTR: case CG_REC_VBUF: case CG_REC_UPDATE: case CG_REC_CONST:
        return rec_record_valid_complex(h);
    default: return true;
    }
}
bool rec_record_valid(const CgRecHdr *h, size_t avail);
void build_passes(const BuildEnv &env, BuildState *st, const void *const *recs, const size_t *bytes, int n, Schedule *out);
// Bytes of one attachment's level (load and store traffic)
uint64_t attach_bytes(const Attach &a);

// ---- the back end, below the schedule (vk/, and none): one call per batch, never per draw
struct Programs;
struct Program;
struct Manifest;
struct DrawKey;
struct PipeStats;
// Submit-thread diagnostics. Nested phases (a wait inside an upload, for example) are exclusive.
enum SubmitMetric {
    SM_PASS, SM_WATCH, SM_UPLOAD, SM_PREPARE, SM_ENCODE, SM_SUBMIT,
    SM_STAGE_INLINE, SM_STAGE_EMU, SM_STAGE_EMU_SINK, SM_STAGE_EMU_PULL, SM_STAGE_EMU_GS,
    SM_SINK_READ_ONLY, SM_SINK_POSSIBLY_WRITABLE, SM_SINK_SHARED, SM_SINK_SHARED_UNRESOLVED, SM_SINK_ZERO_BYTES,
    SM_STAGE_UPDATE, SM_STAGE_REALIGN, SM_STAGE_ASTC, SM_STAGE_TEXTURE,
    SM_STAGE_MIRROR, SM_STAGE_READBACK, SM_STAGE_FAST, SM_POLLS, SM_UPLOAD_RUNS, SM_COPY_CALLS,
    SM_COPY_REGIONS, SM_COPY_BYTES, SM_WATCH_CALLS, SM_WATCH_BYTES, SM_PROGRAM_LOCKS,
    SM_VERTEX_LAYOUTS, SM_VERTEX_RESOLVED, SM_VERTEX_CHANGED, SM_VERTEX_BINDS,
    SM_PUSH_SETS, SM_PUSH_WRITES, SM_PUSH_REPEATED, SM_PUSH_ELIDABLE, SM_PUSH_EMITTED, SM_PUSH_EMITTED_WRITES, SM_PUSH_SKIPPED,
    SM_POOL_LOG_APPENDED, SM_POOL_LOG_REPLAYED, SM_POOL_REPLAY_UNIQUE, SM_POOL_REPLAY_DEFAULT_SKIPS,
    SM_POOL_REPLAY_SAME, SM_POOL_REPLAY_ELEMENTS, SM_POOL_REPLAY_WRITES, SM_POOL_ROTATIONS, SM_POOL_UPDATE_NS,
    SM_ALLOC_SETS, SM_ALLOC_WRITES, SM_ALLOC_REPEATED, SM_ALLOC_IDENTICAL,
    SM_UPDATE_COPIES, SM_UPDATE_BYTES, SM_UPDATE_READBACKS, SM_UPDATE_GROUPS, SM_UPDATE_ELIDABLE,
    SM_MANIFEST_DRAW_CHECKS, SM_MANIFEST_DRAW_DISABLED,
    SM_UNIFORM_GAP_HIT, SM_UNIFORM_OVERLAP_SEARCH, SM_UNIFORM_GAP_INVALIDATED,
    SM_HANDLE_WORDS, SM_HANDLE_SEARCHES, SM_HANDLE_LOCAL,
    SM_PARTS, SM_PART_WORK, SM_PART_WORK_PEAK, SM_PART_ENCODE_PEAK,
    SM_READSET_ELIGIBLE, SM_READSET_SKIPPED, SM_READSET_ADDS, SM_WRITESET_ADDS, SM_GPU_WRITESET_ADDS,
    SM_READSET_CLOSEST, SM_WRITESET_CLOSEST, SM_GPU_WRITESET_CLOSEST,
    SM_PASS_CUTS, SM_IN_PASS_CUTS, SM_STAGING_CUTS, SM_CUT_240, SM_CUT_512, SM_CUT_1024,
    SM_QUEUE_NS, SM_FIRST_QUEUE_NS, SM_FIRST_QUEUE_COUNT, SM_GPU_GAP_NS, SM_GPU_GAPS, SM_GPU_BATCH_GAP_NS, SM_GPU_BATCH_GAPS,
    SM_LOOKUP_BIND, SM_LOOKUP_READY, SM_LOOKUP_DYNAMIC, SM_LOOKUP_GS_SCAN, SM_LOOKUP_GS_DRAW, SM_LOOKUP_DISPATCH,
    SM_LOOKUP_MESH, SM_LOOKUP_PASS_PROFILE, SM_LOOKUP_SNAPSHOT, SM_LOOKUP_WATCH, SM_LOOKUP_MIRROR_PREPARE,
    SM_LOOKUP_SHADER_ACCESS, SM_LOOKUP_PIPE_BUILD, SM_LOOKUP_OTHER, SM_LOCK_SUMMARIES, SM_LOCK_BUILD_WAIT,
    SM_LOCK_OTHER, SM_VATTR_SAME, SM_VATTR_CHANGED, SM_VSTREAM_SAME, SM_VSTREAM_CHANGED, SM_LAYOUT_RESET,
    SM_LAYOUT_INPUTS, SM_LAYOUT_CHANGED, SM_LAYOUT_IDENTICAL, SM_LAYOUT_VBUF_ONLY, SM_POOL_SCAN_SUBMITS,
    SM_POOL_SCAN_SLOTS, SM_POOL_SCAN_PEAK, SM_POOL_SCAN_DIRTY, SM_PREP_IMG_GET, SM_PREP_IMG_REPEAT,
    SM_PREP_IMG_ELIDED, SM_BEGIN_IMG_GET, SM_BEGIN_IMG_PREPARED, SM_BEGIN_IMG_REPEAT, SM_BEGIN_VIEW_GET,
    SM_BEGIN_VIEW_REPEAT,
    SM_GS_PRESTEP_SCANNED, SM_GS_PRESTEP_SKIPPED, SM_GS_PRESTEP_CANDIDATE,
    SM_ENCODER_MIRROR_SCRATCH_GROWTHS, SM_ENCODER_ATTACHMENT_SCRATCH_GROWTHS, SM_READBACK_SCRATCH_GROWTHS,
    SM_POOL_RECORDER_READY, SM_POOL_RECORDER_BYPASS, SM_POOL_RECORDER_WAIT, SM_POOL_RECORDER_FULL_WAIT, SM_POOL_ROTATION_WAIT,
    SM_RB_GPU_RUNS, SM_RB_GPU_BYTES, SM_RB_EXACT_PAGES, SM_RB_PART_WAIT, SM_RB_BATCH_WAIT, SM_RB_CPU_WAIT,
    SM_RB_CHANGED, SM_RB_UNORDERED, SM_RB_COARSE,
    SM_COUNT
};
struct WaitEvent {
    const char *site;
    uint64_t ns, target, newest, observed, part;
    SubmitMetric phase;
};
enum UploadDetail { UD_MERGE, UD_RECLAIM, UD_SPARES, UD_OVERLAP, UD_STAGE, UD_COPY, UD_MARK, UD_RECORD, UD_COUNT };
struct UploadCost { uint64_t count = 0, ns = 0; };
enum class StorageMiss {
    MissingBank, ShortBank, UnreadableBank, UnsupportedBank, NullAddress, VirtualUnmapped, NoBuffer
};
inline const char *storage_miss_name(StorageMiss miss) {
    static const char *const names[] = {"missing-bank", "short-bank", "unreadable-bank", "unsupported-bank",
                                        "null-address", "virtual-unmapped", "no-buffer"};
    return names[static_cast<unsigned>(miss)];
}
using SinkSite = std::tuple<uint32_t, int, uint32_t, uint32_t, StorageMiss, bool>;
struct SinkHit { uint64_t count = 0, address = 0; };

constexpr unsigned POOL_SET_LIMIT = 16;

struct SubmitSample {
    uint64_t pool_replayed_by_copy[POOL_SET_LIMIT] = {};
    std::map<SinkSite, SinkHit> sink_sites;
    uint64_t value[SM_COUNT] = {};
    uint64_t since = 0;
    std::vector<WaitEvent> waits;
    uint64_t dropped_waits = 0;
    UploadCost upload[UD_COUNT] = {};
    bool handle_search = false;
    uint64_t watch_upload_batches = 0, watch_upload_pools = 0, watch_upload_bytes = 0;
    CgRange readback_wait_range{}, readback_gpu_range{};
    uint64_t readback_wait_batch = 0, readback_wait_part = 0;
    uint64_t upload_total(uint64_t now) const {
        return value[SM_UPLOAD] + (phase == SM_UPLOAD ? now - since : 0);
    }
    void wait(const WaitEvent &event) {
        if (waits.size() < 512) waits.push_back(event);
        else dropped_waits++;
    }
    // Profile-only state for the sequence of work within a submitted batch.
    uint64_t previous_handle_pool = UINT64_MAX;
    std::vector<size_t> pool_scan_lengths;
    uint32_t cut_work[3] = {};
    uint32_t part_work = 0;
    uint64_t part_encode_start = 0, first_queue_start = 0;
    SubmitMetric phase = SM_SUBMIT;
    void enter(SubmitMetric next) {
        uint64_t now = plat_now_ns();
        value[phase] += now - since;
        since = now;
        phase = next;
    }
};
extern const bool uniform_gap_cache_enabled;
extern const bool submit_profile_enabled;
extern thread_local SubmitSample *submit_sample;
inline void submit_count(SubmitMetric metric, uint64_t n = 1) {
    if (submit_profile_enabled && submit_sample) submit_sample->value[metric] += n;
}
inline SubmitSample *submit_profiler() {
    return submit_profile_enabled ? submit_sample : nullptr;
}
struct SubmitPhase {
    SubmitSample *sample;
    SubmitMetric previous;
    explicit SubmitPhase(SubmitMetric phase) : sample(submit_profile_enabled ? submit_sample : nullptr) {
        if (sample) {
            previous = sample->phase;
            sample->enter(phase);
        }
    }
    ~SubmitPhase() { if (sample) sample->enter(previous); }
};

extern const bool wait_profile_enabled;
extern thread_local SubmitSample *present_wait_sample;

// Times an existing call. Ticket and part distances use values already available to the caller.
struct WaitTiming {
    SubmitSample *sample;
    WaitEvent event;
    uint64_t start;
    Ps5CpuScope cpu;
    WaitTiming(const char *site, uint64_t target = 0, uint64_t newest = 0,
               uint64_t observed = 0, uint64_t part = 0, bool blocking = false)
        : sample(wait_profile_enabled ? (submit_sample ? submit_sample : present_wait_sample) : nullptr),
          event{site, 0, target, newest, observed, part, sample && submit_sample ? sample->phase : SM_COUNT},
          start(sample ? plat_now_ns() : 0), cpu(blocking ? PS5_CPU_WAIT : 0) {}
    void stop() {
        cpu.stop();
        if (!sample) return;
        event.ns = plat_now_ns() - start;
        sample->wait(event);
        sample = nullptr;
    }
    ~WaitTiming() { stop(); }
};

// Charge only the portion spent in SM_UPLOAD, excluding nested waits and write watch.
struct UploadTiming {
    SubmitSample *sample;
    UploadDetail site;
    uint64_t start;
    explicit UploadTiming(UploadDetail site)
        : sample(wait_profile_enabled && submit_sample && submit_sample->phase == SM_UPLOAD ? submit_sample : nullptr),
          site(site), start(sample ? sample->upload_total(plat_now_ns()) : 0) {}
    ~UploadTiming() {
        if (sample) {
            auto &cost = sample->upload[site];
            cost.count++;
            cost.ns += sample->upload_total(plat_now_ns()) - start;
        }
    }
};

struct SubmitTrace;
enum TextureRefreshCause : uint8_t {
    TEX_OTHER, TEX_SHADER, TEX_CPU_MARK, TEX_GPU_WRITE, TEX_WRITEBACK, TEX_MERGE, TEX_CAUSE_COUNT
};
struct TextureRefresh {
    uint64_t count, bytes;
};
enum ImportFrameMetric {
    IF_ENCODE, IF_HASH, IF_IMAGE_SCAN, IF_MARKS, IF_WRITER_WAIT, IF_POOL_USE,
    IF_HASH_MIPS, IF_SPECULATIVE_MIPS, IF_SCAN_SLOTS, IF_MARK_RANGES, IF_PARTS,
    IF_IMAGE_CUTS, IF_SHADER_RANGES, IF_GLOBAL_PARTS, IF_DYNAMIC_TEXEL_PARTS,
    IF_IMAGE_GAP_HITS, IF_IMAGE_SEARCHES, IF_IMAGE_CANDIDATES, IF_INTERVAL_MOVED, IF_INTERVAL_SEALED,
    IF_HANDLE_READS, IF_HANDLE_CACHE_HITS, IF_DESCRIPTOR_READS, IF_DESCRIPTOR_CACHE_HITS, IF_BATCHES,
    IF_RECORDS, IF_SAMPLED_RECORDS, IF_DRAW_RECORD, IF_WRITE_RECORD,
    // Fetch timing of sampled records by function; each *_CALLS follows its time metric by IF_FETCH_KINDS.
    IF_FETCH_TEXEL, IF_FETCH_STORAGE_BIND, IF_FETCH_INPUTS, IF_FETCH_HANDLE, IF_FETCH_VIEWS,
    IF_FETCH_TEXEL_CALLS, IF_FETCH_STORAGE_BIND_CALLS, IF_FETCH_INPUTS_CALLS, IF_FETCH_HANDLE_CALLS,
    IF_FETCH_VIEWS_CALLS,
    IF_CMD_END, IF_QUEUE_LOCK, IF_QUEUE_ISSUE, IF_RETIRE, IF_MARK_DETAIL, IF_DIAGNOSTICS, IF_IMAGE_DETAIL,
    IF_WRITES, IF_WRITES_SAMPLED, IF_INTERVAL_SORT, IF_INTERVAL_BYTES, IF_INDEX_TIME, IF_INDEX_SAMPLES,
    IF_INDEX_NODES, IF_INDEX_BYTES, IF_DESCRIPTOR_INLINE, IF_SORT_ENTRIES, IF_INDEX_REBUILDS,
    IF_INDEX_GROWTH, IF_LEDGER_SCRATCH, IF_WORD_CACHE_HIT, IF_WORD_CACHE_MISS, IF_GPU_IMAGE_COPIES, IF_GPU_HARVEST_PARTS, IF_GPU_HARVEST_EARLIER, IF_SHADER_REPEAT, IF_OWNER_CHECK, IF_OWNER_PROBES, IF_OWNER_TEXEL_PROBES,
    IF_INDIRECT_NORMALIZE, IF_INDIRECT_CHECKS, IF_SUBMIT_FRONT, IF_BUILD_PASSES, IF_ATTACH_PREP,
    IF_EVICT_SCAN, IF_EVICT_SCANS, IF_EVICT_VISITED, IF_EVICT_CANDIDATES, IF_EVICT_CANDIDATE_BYTES,
    IF_EVICT_DRAIN, IF_EVICT_DRAINS, IF_PASS_EDGES, IF_STATE_APPLY, IF_STATE_RECORDS, IF_STATE_SAMPLES,
    IF_CMD_BEGIN, IF_PASS_HANDLE_WORDS, IF_POOL_VERSION, IF_POOL_DESCRIPTORS,
    IF_POOL_DIRTY_IDS, IF_POOL_CHANGED_IDS, IF_POOL_REPLAYED, IF_POOL_UNIQUE, IF_POOL_EMITTED,
    IF_POOL_VIEWS, IF_POOL_REPLAY, IF_POOL_DRIVER,
    IF_VIEW_CHECKS, IF_VIEW_UNKNOWN, IF_VIEW_DIRTY,
    IF_PIPELINE_RECORD, IF_DESC_PREP_RECORD, IF_DESC_EMIT_RECORD, IF_DYNAMIC_RECORD, IF_DRAW_COMMAND,
    IF_VIEW_FETCH, IF_STORAGE_FETCH, IF_VIEW_WORDS, IF_STORAGE_LIVE_READS, IF_SET0_BUILDS, IF_SET0_WRITES,
    IF_MEM_UPLOAD, IF_BATCH_TAIL,
    IF_COUNT
};
struct ImportFrameTimer {
    uint64_t *ns;
    uint64_t start;
    explicit ImportFrameTimer(uint64_t *ns) : ns(ns), start(ns ? plat_now_ns() : 0) {}
    ~ImportFrameTimer() { if (ns) *ns += plat_now_ns() - start; }
};
struct ImportDetailScope;
struct Batch {
    Schedule *s;
    Bindless *bt;            // the back end takes its changed entries (dirty_tex, dirty_samp) into its pools
    Programs *progs;
    Manifest *manifest;      // the draws' states are recorded there (NULL: none)
    int sync;                // build programs not ready on this thread instead of skipping their draws
    int trace;               // log every draw's state (the frame dump's frame)
    unsigned queue_observers;
    uint64_t fence;          // the value the batch signals
    // counts the back end adds
    uint64_t draws_skipped, dispatches_skipped, upload_bytes, upload_pages, texture_uploads, texture_upload_bytes;
    TextureRefresh texture_refresh[TEX_CAUSE_COUNT];
    uint64_t texture_unchanged;
    bool strict_texture_refresh;
    bool profile_import, sample_import_record;
    ImportDetailScope *import_scope;
    uint64_t import_frame[IF_COUNT];
    uint64_t *import_time(ImportFrameMetric site) { return profile_import ? &import_frame[site] : nullptr; }
    void import_count(ImportFrameMetric site, uint64_t n = 1) { if (profile_import) import_frame[site] += n; }
    uint64_t barriers, barriers_saved;   // full barriers the encoder put between items, and those narrowing left out
    uint64_t astc_uploads;               // ASTC levels transcoded on upload (a device without ASTC)
    uint64_t astc_bc_uploads, astc_cache_hits, astc_cache_misses, astc_upload_ns;
    uint64_t pipeline_waits, pipeline_wait_ns;   // the pipeline path: draws skipped for a pipeline being built; time looking up
                                                 // (and, sync, building) pipelines
    uint64_t gs_draws, gs_primitives, gs_skipped;   // the geometry emulation (CgCoreFrameStats)
    uint64_t gs_batched;                 // (CgCoreFrameStats)
    uint64_t standin_draws;              // draws a stand-in pipeline drew
    uint64_t readbacks_dropped;          // (CgCoreFrameStats)
    uint64_t alloc_retries_skipped;
    uint64_t mesh_draws, mesh_skipped;   // (CgCoreFrameStats)
    uint64_t gpu_ns;                     // GPU time of batches found done (an earlier batch's, not this one's)
    // The idle between those parts: within a batch, and over a batch boundary. A frame whose GPU idles waited for
    // the recorder, and one whose GPU does not is bound by the GPU itself.
    uint64_t gpu_gap_ns, gpu_batch_gap_ns, gpu_gaps, gpu_batch_gaps;
};
struct PoolRetireStats {
    uint64_t mapping_waits = 0, mapping_wait_ns = 0;
    uint64_t waits, wait_ns, deferred, upload_waits, upload_wait_ns;
    size_t pending, peak;
};

bool residency_enabled(const CgCoreConfig &cfg, CgMemMode mode);
std::string residency_usage_path(const CgCoreConfig &cfg, const char *device);

// Time is charged to the innermost scope. A wait or driver call reached by a
// sampled record is still counted with waits or submission, not recording.
struct ImportDetailScope {
    Batch *batch;
    ImportFrameMetric metric;
    ImportDetailScope *parent;
    uint64_t start, children = 0;
    ImportDetailScope(Batch *b, ImportFrameMetric site, bool record_only = false)
        : batch(b && b->profile_import && (!record_only || b->sample_import_record) ? b : nullptr),
          metric(site), parent(batch ? batch->import_scope : nullptr), start(batch ? plat_now_ns() : 0) {
        if (batch) batch->import_scope = this;
    }
    ~ImportDetailScope() {
        if (!batch) return;
        const uint64_t elapsed = plat_now_ns() - start;
        batch->import_frame[metric] += elapsed - children;
        if (parent) parent->children += elapsed;
        batch->import_scope = parent;
    }
};
constexpr int IF_FETCH_KINDS = IF_FETCH_TEXEL_CALLS - IF_FETCH_TEXEL;
// A fetch scope also counts the sampled calls it times.
struct ImportFetchScope : ImportDetailScope {
    ImportFetchScope(Batch *b, ImportFrameMetric site) : ImportDetailScope(b, site, true) {
        if (batch) batch->import_frame[site + IF_FETCH_KINDS]++;
    }
};
inline uint64_t import_fetch_ns(const uint64_t *m) {
    uint64_t n = 0;
    for (int i = 0; i < IF_FETCH_KINDS; ++i) n += m[IF_FETCH_TEXEL + i];
    return n;
}

struct Backend {
    const char *name;
    void *self;
    // the batch: encode the schedule and submit it, signalling b.fence
    bool (*execute)(void *self, Batch &b);   // true: drain_encode before using b's results
    void (*drain_encode)(void *self);
    uint64_t (*fence_done)(void *self);
    int (*fence_wait)(void *self, uint64_t value, uint64_t timeout_ns);
    int (*fence_failed)(void *self, uint64_t value);
    void (*set_submit_trace)(void *self, SubmitTrace *trace);
    void (*present)(void *self, const CgImage *img, const int crop[4], const CgCorePresentRequest *request, CgCorePresentTiming *timing);
    void (*present_feedback)(void *self);
    void (*frame_stats)(void *self, uint64_t frame);   // optional, after draining encoding
    void (*present_acquire)(void *self, CgCorePresentTiming *timing);   // the next present's waits (cg_core_present_acquire); NULL: none
    int (*read_image)(void *self, const CgImage *img, const CgView *view, const CgRegion *r, uint8_t *dst,
                      uint64_t row_bytes, uint64_t img_bytes);
    bool (*write_virtual_image)(void *self, const CgImage *img, const CgView *view, const CgRegion *r,
                                const uint8_t *src, uint64_t row_bytes, uint64_t img_bytes);
    void (*pool_add)(void *self, uint64_t addr, uint64_t size, uint32_t flags, void *prepared);   // prepared: NULL or pool_prepare's
    size_t (*pool_add_group)(void *self, const CgRange *ranges, size_t count, uint32_t flags);
    bool (*scratch_prepare)(void *self, uint64_t address, uint64_t size);
    void *(*pool_prepare)(void *self, uint64_t addr, uint64_t size, uint32_t flags);   // NULL: none
    uint64_t (*pool_remove_fence)(void *self, uint64_t addr);
    void (*pool_remove)(void *self, uint64_t addr, uint64_t fence);   // fence UINT64_MAX: all work submitted
    PoolRetireStats (*pool_retire_stats)(void *self);   // NULL: none
    void (*written)(void *self, uint64_t addr, uint64_t size, bool texels);
    void (*mirror_stats)(void *self, uint64_t *ranges, uint64_t *untracked);
    void (*memory_changing)(void *self, uint64_t addr, uint64_t size);   // NULL: nothing kept over guest pages
    int (*write_back)(void *self, uint64_t addr, uint64_t size);
    bool (*may_access_import)(void *self, uint64_t addr, uint64_t size);
    uint64_t (*import_begin)(void *self);
    void (*import_end)(void *self, uint64_t epoch);
    int (*import_probe)(void *self, uint64_t epoch, uint64_t addr, uint64_t size);
    bool (*import_cpu_access)(void *self, uint64_t addr, uint64_t size, bool write);
    uint64_t (*gpu_images)(void *self, CgCoreImageFn fn, void *u, uint64_t *skipped);   // NULL: none
    int (*restore_image)(void *self, const CgImage *img, uint32_t levels, const uint8_t *texels, uint64_t n);
    uint64_t (*gpu_pools)(void *self, CgCorePoolFn fn, void *u);   // NULL: none
    int (*pool_restore)(void *self, uint64_t pool, uint64_t offset, const uint8_t *bytes, uint64_t n);
    int (*may_write_back)(void *self, uint64_t addr, uint64_t size);   // NULL: always 1 (any thread, no lock)
    int (*import_copy_hazard)(void *self, uint64_t addr, uint64_t size);
    int (*import_copy_hazard_detail)(void *self, uint64_t addr, uint64_t size);   // optional sampled reason mask
    void (*import_copy_write_back)(void *self, uint64_t addr, uint64_t size, CgRange *owned);
    bool (*may_readback)(void *self, uint64_t addr, uint64_t size);    // published buffer readbacks (any thread)
    bool (*quiesce)(void *self);   // drain backend work before releasing program objects after a failure
    void (*destroy)(void *self);
    const char *(*device_name)(void *self);
    // on the core's build thread (or the submitting one when it waits): the program's object from its translations
    int (*program_build)(void *self, Program *p);
    int (*vulkan)(void *self, CgCoreVulkan *out);   // NULL: not a Vulkan back end
    void (*queue_lock)(void *self, int lock);
    void (*program_release)(void *self, Program *p);
    bool (*cpu_handle_range)(void *self, uint64_t addr, uint64_t size, CgRange &range);
    int (*cpu_visible)(void *self, uint64_t addr, uint64_t size);   // [addr, addr + size) is guest memory the CPU sees
    int emulate_geometry;   // geometry stages through the emulation (programs_new): the device has none, or asked for
    int standins;           // stand-in pipelines: programs also translate the vertex stage's pulling form
    int static_blend;      // pipeline variants key on the draw's blend enables
    int fs_guard_by_blend;  // pixel stages' NaN guard only on the targets a pipeline blends (ProgramsConfig)
    // The prebuild (core.cpp): the pipelines (and stand-ins) a draw of program p with state k asks for, built (sync)
    // or queued; counted into the stats. NULL: a back end without pipelines
    bool (*prebuild_builtins)(void *self);
    bool (*prebuild_draw)(void *self, Program *p, const DrawKey &k, int sync, bool cold);
    bool (*prebuild_shader_draw)(void *self, Program *p, const DrawKey &k);
    void (*pipe_stats)(void *self, PipeStats *real, PipeStats *standins);   // zeros where there are none
    const char *(*device_id)(void *self);   // the device and driver in cache file names
    void (*set_programs)(void *self, Programs *ps);   // the core's programs (the pipeline builds look them up)
    // shader objects: stages made from the core's kept binaries, compiled (NULL: none)
    void (*object_stats)(void *self, uint64_t *cached, uint64_t *compiled);
    void (*stop_programs)(void *self);
    void (*checkpoint_usage)(void *self);
    void (*mem_info)(void *self, CgCoreMemInfo *out);   // the memory mode in effect and the pools (cg_core_mem_info)
    // Virtual pools: [vaddr, vaddr + size) of m (the core's, which outlives the back end's use of it) changed its
    // mapping; the guest page table follows. NULL: none
    void (*pool_map)(void *self, const VirtMap *m, uint64_t vaddr, uint64_t size);
    // cg_core_counter_results (any thread); NULL: no counter results
    uint32_t (*counter_results)(void *self, uint64_t fence, uint64_t *out, uint32_t max);
    // cg_core_upscaler, cg_core_upscale_sizes; NULL: no upscaler
    const char *(*upscaler)(void *self);
    int (*upscale_sizes)(void *self, int method, uint32_t out_w, uint32_t out_h, uint32_t sizes[6]);
};
Backend *vk_backend_new(const CgCoreConfig *cfg, const CgCoreHost *host, const char **why);   // vk/vk_core.cpp

// ---- the geometry emulation's backend-neutral half (geometry.cpp; gfx/shader/README.md, "Geometry emulation")
// The geometry stage's input topology for an NVN primitive (CG_SHADER_POINTS...); -1: one the emulation does not
// assemble (triangle strips with adjacency, patches, quads, line loops, polygons)
int gs_input(int prim);
// The vertices a draw (CG_REC_DRAW, or CG_REC_DRAW_IDX with its indices as the CPU sees them) uses in order, as
// gl_VertexIndex values (restarts as ~0u), and the highest; 0: none, or another op
int gs_vertices(const CgRecHdr *h, const void *indices, int restart, std::vector<uint32_t> &vx, uint32_t *top);
// The input primitives (B1): each primitive's vertices in Vulkan's order, strips, fans and restarts resolved; 0: a
// primitive it does not assemble
int gs_assemble(int prim, const uint32_t *vx, size_t n, std::vector<uint32_t> &out, int restart = 1);
// The buffers' sizes for P input primitives, the highest vertex index top and the compute program's reflection
// (V emulation_input_vertices, I invocations, R emulation_region_vertices, WG emulation_workgroup)
struct GsSizes { uint32_t groups; uint64_t b0, b1, b2; };
GsSizes gs_sizes(uint32_t P, uint32_t top, uint32_t V, uint32_t I, uint32_t R, uint32_t WG, uint32_t instances = 1);

}   // namespace cg
