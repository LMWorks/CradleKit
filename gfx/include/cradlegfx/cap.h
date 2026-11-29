// SPDX-License-Identifier: GPL-3.0-or-later
// NVN API capture and replay (gfx/cap/, format and design in gfx/cap/README.md).
//
// The recorder sits between the game and a renderer's NVN procs: every proc the game asks for by name is handed out
// as a thunk that logs the call (proc, argument registers, the guest memory its pointer arguments name, return value,
// thread, time) and forwards it. Guest memory goes into the same file: a snapshot when the capture starts, then the
// pages that changed before each call that reaches the GPU or reads guest memory. The replay reserves the guest
// window, puts the memory back at the same addresses and calls the procs of ANY renderer that implements NVN, through
// an adapter (CgCapAdapter); it times each frame, collects the renderer's counters and writes or compares each
// presented image. Captures hold game data: they are written only where the caller points them.
//
// Calls are seen as the AArch64 procedure call standard passes them: integer and pointer arguments in x0-x7, float
// arguments in v0-v7, the result in x0 or v0. The runtimes keep these registers in a guest CPU context of their own;
// CgCapCpuLayout says where, so the library reads and writes them without knowing the runtime's types.
#ifndef CRADLEGFX_CAP_H
#define CRADLEGFX_CAP_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CG_CAP_FORMAT_VERSION 1u

// ---- registers and the runtime's CPU context
typedef struct CgCapRegs {
    uint64_t x[8];        // x0-x7
    uint8_t v[8][16];     // v0-v7, 128 bits each (a float argument in the low 32 bits)
} CgCapRegs;

// Where a runtime's guest context keeps x0.. and v0..: byte offsets from the context's start, and the distance from
// one v register to the next (16 for a __uint128_t or uint8_t[16] array). DKB and Orbitals: Cpu {x 0, v 512, 16}.
typedef struct CgCapCpuLayout {
    uint32_t x_off, v_off, v_stride;
} CgCapCpuLayout;
void cg_cap_regs_from_ctx(const CgCapCpuLayout *l, const void *ctx, CgCapRegs *r);
void cg_cap_regs_to_ctx(const CgCapCpuLayout *l, void *ctx, const CgCapRegs *r);

// How the runtime calls a proc's host implementation: fn(ctx) (DKB, Orbitals: void nvnp_X(Cpu *)) or fn(ctx, user)
// (Grapnel: void n_X(Ctx *, void *)).
enum { CG_CAP_CALL_CTX = 1, CG_CAP_CALL_CTX_USER = 2 };
typedef void (*CgCapFnCtx)(void *ctx);
typedef void (*CgCapFnCtxUser)(void *ctx, void *user);

// An image: 8-bit RGBA rows of stride bytes. Whoever fills one keeps the pixels valid until its next call.
enum { CG_CAP_IMG_RGBA8 = 1, CG_CAP_IMG_BGRA8 = 2 };
typedef struct CgCapImage {
    uint32_t width, height, stride, format;
    const uint8_t *pixels;
} CgCapImage;

// NVN object sizes a runtime allocates differently from nvn.h's NVN1 sizes (NVN2 titles): {"NVNtexture", 0x100}.
typedef struct CgCapObjSize {
    const char *type;
    uint32_t size;
} CgCapObjSize;

// Guest memory as the capture reads and restores it. NULL (the default): CradleKit's guest window (plat_win_*). A
// runtime whose guest memory is still in plat_mem_* reservations (DKB) gives its own; guest address == host address
// either way. States and protections are the window's (PLAT_WIN_FREE/RESERVED/COMMITTED, PLAT_WIN_R/W).
typedef struct CgCapMem {
    uint64_t base, size;        // the guest range a capture covers; the replay process must cover the same
    // The page at addr: its state, protection (prot may be NULL) and the end of the run in that state (end may be NULL).
    int (*state)(uint64_t addr, int *prot, uint64_t *end);
    int (*read)(void *dst, uint64_t addr, size_t n);    // 1 when every byte was read, without a fault
    // Optional: the pages of [addr, addr + n) written since they were last reported here, as plat_win_written (flags
    // PLAT_WIN_PEEK when the table is not the recorder's own); UINT64_MAX when not tracked (hashed whole). NULL: none.
    uint64_t (*written)(uint64_t addr, uint64_t n, uint64_t *pages, uint64_t max, int flags);
    // Optional: a number that changes whenever a page's state changes, so that the recorder walks the states only
    // then (NULL: at every sync point).
    uint64_t (*generation)(void);
    // Replay: free -> reserved, reserved -> committed (prot), protection; 1 on success. mark (optional): a CPU write
    // the renderer has to see (the window's marks; NULL when its write watch sees the copy itself).
    int (*reserve)(uint64_t addr, uint64_t n);
    int (*commit)(uint64_t addr, uint64_t n, int prot);
    int (*protect)(uint64_t addr, uint64_t n, int prot);
    void (*mark)(uint64_t addr, uint64_t n);
} CgCapMem;

// ---- recording
typedef struct CgCapRecHost {
    void *self;                 // passed back to every callback
    CgCapCpuLayout cpu;
    int call_style;             // CG_CAP_CALL_CTX or CG_CAP_CALL_CTX_USER
    // The guest-callable address of a host function (DKB: hostfn_register; Grapnel: hos_hostcall): the recorder's
    // thunk for the proc name, called by the game as fn(ctx) or fn(ctx, user). Required.
    uint64_t (*make_proc)(void *self, const char *name, void *fn, void *user);
    // Optional. Before the capture's memory snapshot, once per capture (never while only armed): write into guest
    // memory what only the GPU holds of CPU-visible pools (render targets later sampled), give GPU-only pool contents
    // to cg_cap_rec_gpu_data and the renderer's own GPU resources that later frames read (images of render targets,
    // history buffers, exposure...) to cg_cap_rec_gpu_resource. README "What only the GPU holds" has the contract.
    void (*flush_gpu)(void *self);
    // Optional. After each present of the capture: the presented image (the replay compares with it). 1 when filled.
    int (*read_present)(void *self, CgCapImage *img);
    const char *info;           // optional "key=value\n" lines stored in the capture (title, version, renderer)
    const CgCapObjSize *obj_sizes;
    uint32_t n_obj_sizes;
    const CgCapMem *mem;        // NULL: the guest window
} CgCapRecHost;

// Where the pages that changed come from (README "Memory"):
//   DIRTY: the window's dirty table read without clearing (PLAT_WIN_PEEK), so the renderer's own use of it is left
//     alone; ranges no source watches are hashed whole. The default.
//   OWN: the dirty table read and cleared: only when the renderer does not consume it.
//   HASH: every committed page hashed at every sync point (always complete, slow on large heaps).
enum { CG_CAP_MEM_DIRTY = 0, CG_CAP_MEM_OWN = 1, CG_CAP_MEM_HASH = 2 };
// Which guest memory the capture holds (README "Memory"):
//   ALL: every committed page (the default).
//   READ: only what a replay's renderer can read after the call that names it: the storage of the memory pools alive
//     and the arrays deferred binds point to. What a call reads at the call is recorded with it (its inputs, the
//     shader control sections its stages point to). Exact for a renderer that reads guest memory nowhere else: a call
//     with an unsized pointer argument the table cannot follow is counted (CgCapRecStats.unsized_ptr_calls).
enum { CG_CAP_SCOPE_ALL = 0, CG_CAP_SCOPE_READ = 1 };
typedef struct CgCapRecConfig {
    int mem_mode;               // CG_CAP_MEM_*
    int mem_scope;              // CG_CAP_SCOPE_*
    int verify;                 // with DIRTY/OWN: hash everything at each present too, and count pages the table missed
    int arm_watch;              // plat_win_watch(window, DEFAULT) at the start, so that the table covers everything
    int sync_all;               // bring memory up to date before every call, not only before the sync procs
    int no_journal_cmd;         // keep no command buffer recordings for captures that start mid-game
    uint32_t cmd_keep_frames;   // recordings submitted in the last N frames stay in the journal (0: 4)
    uint32_t chunk_kb;          // uncompressed bytes per chunk (0: 4096)
    int no_compress;            // store chunks uncompressed (measurement)
    int fast_start;             // the capture's start with LZ4 too (default: the strong codec, on several threads)
} CgCapRecConfig;

enum { CG_CAP_REC_OFF, CG_CAP_REC_ARMED, CG_CAP_REC_PENDING, CG_CAP_REC_CAPTURING, CG_CAP_REC_DONE, CG_CAP_REC_FAILED };

// Arms the recorder: from now on cg_cap_rec_wrap hands out thunks and the journal follows the objects. Call once at
// start-up, before the game asks for procs, so that a capture can begin at any later frame. 1 on success.
int cg_cap_rec_init(const CgCapRecHost *host, const CgCapRecConfig *cfg);
// The address the runtime returns to the game for proc name, whose implementation is fn(ctx[, user]). Unknown names
// get a thunk too (recorded raw and flagged). Returns 0 (hand out the real proc) when not armed or out of slots.
uint64_t cg_cap_rec_wrap(const char *name, uint64_t real_addr, void *fn, void *user);
// Starts a capture of frames presents into path (a new file) at the next present; frames 0: until cg_cap_rec_stop.
// now: at once instead (the game's first frame when called before any present). 1 when accepted.
int cg_cap_rec_start(const char *path, uint32_t frames, int now);
int cg_cap_rec_stop(void);            // ends the capture now (index and footer written); 1 when one was running
int cg_cap_rec_state(void);           // CG_CAP_REC_*
const char *cg_cap_rec_error(void);   // why the last capture failed (static), or NULL
// Around a write of GPU results into guest memory by the renderer (a write-back of a render target to its storage):
// not a change the game made, so the recorder takes those bytes as known instead of recording them (the replay's
// renderer has its own results). begin, on the writing thread, before the write: the pages' earlier changes are
// recorded and the recorder's lock is held; returns 1 when wrote must follow (0: no capture is running). wrote, after
// the write, with the same range, lets the lock go. A page another thread changed outside the range meanwhile is
// recorded whole. wrote without begin does nothing.
int cg_cap_rec_gpu_write_begin(uint64_t addr, uint64_t n);
void cg_cap_rec_gpu_wrote(uint64_t addr, uint64_t n);
// From flush_gpu: n bytes at offset of the pool object at pool, as only the GPU holds them.
void cg_cap_rec_gpu_data(uint64_t pool, uint64_t offset, const void *data, uint64_t n);
// From flush_gpu: part of a GPU resource the renderer keeps outside guest memory and pools (an image whose content
// earlier frames produced). key (key_len bytes, at most CG_CAP_RES_KEY_MAX) names the resource in the renderer's own
// terms; the replay hands it back to the adapter's resource_write with the whole content. Parts come in order:
// offset 0 first, each following the one before, until offset + n == total. The bytes are copied (the caller may
// reuse data at once).
#define CG_CAP_RES_KEY_MAX 1024u
void cg_cap_rec_gpu_resource(const void *key, uint32_t key_len, uint64_t offset, uint64_t total, const void *data,
                             uint64_t n);

typedef struct CgCapRecStats {
    uint64_t calls, frames, records, bytes_raw, bytes_file;
    uint64_t pages, pages_dedup, pages_zero, pages_missed, syncs, sync_ns, hash_bytes;
    uint64_t pages_delta;       // pages stored as their change from the file's last version of them (PDELTA)
    uint64_t journal_entries, journal_live, unknown_procs;
    uint64_t gpu_bytes, gpu_resources, gpu_res_bytes;   // flush_gpu: pool bytes, resources and their bytes stored
    uint64_t gpu_wrote_pages, gpu_wrote_raced;          // pages a renderer's write-back left known, or stored (raced)
    uint64_t scope_bytes;       // CG_CAP_SCOPE_READ: bytes of guest memory followed at the last sync
    uint64_t unsized_ptr_calls; // captured calls with a pointer argument of unknown size (not followed by READ)
} CgCapRecStats;
void cg_cap_rec_stats(CgCapRecStats *s);

// ---- replay
typedef struct CgCapCounters {
    uint64_t passes, draws, dispatches, copies;
    uint64_t gpu_ns;            // GPU time of the frame, 0 when unknown
    uint32_t n_extra;           // renderer-specific counters, named
    const char *const *extra_names;
    const uint64_t *extra;
} CgCapCounters;

// The stand-in for a callback the game gave NVN (the replay has no game code to run): regs hold the arguments.
typedef void (*CgCapCallbackFn)(void *user, CgCapRegs *regs);

typedef struct CgCapAdapter {
    void *self;
    const char *name;           // "dkb", "orbitals", "grapnel", "mock"...
    // The renderer's proc for name, as a handle call() understands; 0 when it has none (its calls are skipped).
    uint64_t (*get_proc)(void *self, const char *name);
    // Calls proc with regs (x0-x7, v0-v7) and leaves its results in regs (x0, v0). Required.
    void (*call)(void *self, uint64_t proc, CgCapRegs *regs);
    // Optional: a guest-callable address that runs fn(user, regs) when the renderer calls it. Without it callback
    // arguments are passed as 0.
    uint64_t (*make_callback)(void *self, CgCapCallbackFn fn, void *user);
    void (*finish)(void *self);   // optional: wait until the GPU is idle (before a readback, at the end)
    // Optional: after each present. The image presented (1 when filled); the frame's counters.
    int (*read_present)(void *self, CgCapImage *img);
    void (*counters)(void *self, CgCapCounters *c);
    // Optional: n bytes at offset of the pool object at pool, which only the GPU held when the capture began.
    void (*pool_write)(void *self, uint64_t pool, uint64_t offset, const void *data, uint64_t n);
    // Optional: a resource the recording renderer gave cg_cap_rec_gpu_resource, whole (n bytes), after the journal
    // rebuilt the objects and before the capture's first frame runs. 1 when restored (counted in res_restored).
    int (*resource_write)(void *self, const void *key, uint32_t key_len, const void *data, uint64_t n);
    const CgCapObjSize *obj_sizes;   // as in CgCapRecHost: the larger size of the two is kept out of memory restores
    uint32_t n_obj_sizes;
    const CgCapMem *mem;             // as in CgCapRecHost (NULL: the guest window, reserved when the process has not)
    // 1: before each call, write the recorded bytes of the builders and state objects it reads (games copy those
    // structs with their own code, which no call rebuilds). They are the recording renderer's representation: only
    // for a replay into the renderer that made the capture.
    int object_states;
} CgCapAdapter;

enum { CG_CAP_DUMP_NONE = 0, CG_CAP_DUMP_PNG = 1, CG_CAP_DUMP_RAW = 2 };
typedef struct CgCapReplayConfig {
    const char *path;           // the capture
    const char *out_dir;        // images and the per-frame report go here (NULL: none written)
    const char *tag;            // image name prefix (NULL: the adapter's name)
    int per_thread;             // 0: one thread, the recorded order; 1: a thread per recorded thread, ordered by edges
    uint64_t first_frame;       // frames before it are fast-forwarded: state and memory only, no queue work
    uint64_t frames;            // 0: all
    uint64_t wait_cap_ns;       // a wait's timeout is capped to this (0: 1 s)
    int dump;                   // CG_CAP_DUMP_*
    int threshold;              // per-channel difference that counts a pixel as different (0: 2)
    int salvage;                // replay what is readable of a truncated or damaged capture instead of refusing it
} CgCapReplayConfig;

typedef struct CgCapFrameStats {
    uint64_t frame;             // the capture's frame number
    uint64_t calls, calls_skipped, cpu_ns, wall_ns;   // the frame's calls and the CPU and wall time spent in them
    uint64_t rec_ns;            // the wall time the recorded run spent in the same top-level calls (RET records)
    uint64_t mem_bytes;         // guest memory restored during the frame
    uint64_t ret_mismatch, out_mismatch;   // results that differ from the recorded ones
    int has_image, has_diff;
    uint64_t diff_pixels;       // pixels differing from the capture's image by more than the threshold
    uint32_t diff_max;          // largest channel difference
    double diff_mean;           // mean absolute channel difference
    CgCapCounters counters;
} CgCapFrameStats;

typedef struct CgCapReplay CgCapReplay;
// Opens the capture: header, footer and index are checked (a capture without them, cut or unfinished, is refused
// unless cfg->salvage), each chunk's checksum as it is read; reserves the guest window when the process has not, and
// refuses a capture made with another window. NULL with *why set on failure.
CgCapReplay *cg_cap_replay_open(const CgCapReplayConfig *cfg, const CgCapAdapter *a, const char **why);
// Replays up to and including the next present: 1 with st filled, 0 at the end, -1 on an error (cg_cap_replay_error).
int cg_cap_replay_frame(CgCapReplay *r, CgCapFrameStats *st);
const char *cg_cap_replay_error(CgCapReplay *r);
// Totals: frames, calls, procs missing in the renderer, unknown procs, nested calls run by a stand-in or late.
typedef struct CgCapReplayStats {
    uint64_t frames, calls, skipped, missing_procs, raw_calls, nested_in_callback, nested_late, handle_unmapped;
    uint64_t gpuaddr_moved, wait_capped, mem_bytes, records, late_rets;
    uint64_t gpu_bytes;                     // GPU-only pool bytes given to pool_write
    uint64_t res_restored, res_failed, res_bytes;   // resources given to resource_write: restored, refused, bytes
    uint64_t journal_ctl;                   // journal recordings given control memory of the replay's own
} CgCapReplayStats;
void cg_cap_replay_stats(CgCapReplay *r, CgCapReplayStats *s);
void cg_cap_replay_close(CgCapReplay *r);

// The replay driver: `replay CAPTURE [--out DIR] [--tag T] [--threads] [--from N] [--frames N] [--raw] [--no-dump]
// [--threshold N] [--salvage]`, with the adapter's renderer. Returns the process exit code.
int cg_cap_replay_main(int argc, char **argv, const CgCapAdapter *a);
// Commands that need no renderer: info, verify, dump (calls as text), images (the capture's own images as PNG).
int cg_cap_tool_main(int argc, char **argv);
// The capture's META text (key=value lines, the recorder's and the host's info) into out, NUL-terminated: what a
// replay process needs before it lays out its memory. 1 on success.
int cg_cap_meta(const char *path, char *out, size_t n);

// ---- images
typedef struct CgCapDiff {
    uint64_t pixels, over;      // compared pixels, those over the threshold
    uint32_t max;
    double mean;
} CgCapDiff;
// 1 when both images have the same size and were compared (alpha ignored).
int cg_cap_image_diff(const CgCapImage *a, const CgCapImage *b, int threshold, CgCapDiff *d);
int cg_cap_png_write(const char *path, const CgCapImage *img);   // 1 on success (8-bit RGB, deflate)

#ifdef __cplusplus
}
#endif

#endif
