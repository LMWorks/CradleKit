// SPDX-License-Identifier: GPL-3.0-or-later
// From DKB Recomp runtime/cap_dkb.c (dkb-cradle cc69150): the NVN capture's recorder host and replay adapter for the
// HOS library (CradleKit gfx/cap, cradlegfx/cap.h).
//
// Recording, armed only by settings (nothing changes and nothing is wrapped without them; keys are named without the
// application's env prefix, cfg.h):
//   CAPTURE=<file>            arms the recorder at start-up (every NVN proc the game gets is the recorder's thunk);
//                             the file must not exist yet and belongs outside any repository (game data)
//   CAPTURE_AT=<n>|w<s>       the capture starts after the n-th present (default 600; 0: before the first frame), or
//                             the first present at or after s seconds of world clock
//   CAPTURE_FRAMES=<m>        presents captured (default 120)
//   CAPTURE_IMAGE=<w>x<h>|full  the picture kept per present to compare a replay with (default 480x270, box-filtered;
//                             full: the presented size)
//   CAPTURE_VERIFY=1          hash every committed page at each present too and count what the write watch missed
//   CAPTURE_GPU=0             take no GPU-only state at the start (flush_gpu); in a replay, 0, pools or images
//                             restores none or only that part of it (gpu_restore_mode)
// Replay: <exe> --replay <file> [--out DIR] [--frames N] ... (cg_cap_replay_main's options); <exe> --cap info|verify|
// dump|images ... (cg_cap_tool_main). The replay needs the capture's memory layout, which hos_main gives mem_init
// (hos_cap_replay_layout, MEM_AT) before anything else claims the address space.
//
// Guest memory is not yet CradleKit's window here: the capture reads the HOS library's own reservations (memory.c)
// through a CgCapMem: the module window, the stack and heap block and the alias region, guest address == host address.
// The// kernel region and the host-function window stay out (the runtime's own objects). The capture holds only what the
// replay's renderer can read (CG_CAP_SCOPE_READ: the pools' storage, deferred bind arrays; CAPTURE_SCOPE=all takes
// every committed page instead). The watched regions are followed by their write watch: the recorder resets the table
// itself and the back end's own queries get what it took (memory.c written_pages, mem_cap_merge); the module window
// has no write watch, so its pages in the scope are hashed at every sync point.
//   CAPTURE_SCOPE=all|read  which guest memory the capture holds (default read)
// The replay (--replay) is this renderer replaying what it recorded: it also writes the recorded bytes of builders
// and state objects (CgCapAdapter.object_states).
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cfg.h"
#include "cradlehos/hos.h"
#include "cradlegfx/cap.h"
#include "gfx.h"
#include "host.h"
#include "platform.h"

uint64_t mem_map_generation(void);               // memory.c
int mem_commit_range(uint64_t a, uint64_t n);     // memory.c
void nvn_procs_wrap(uint64_t (*wrap)(const char *name, uint64_t addr, GuestFn fn));   // nvn_procs.c
GuestFn nvn_proc_fn(const char *name);            // nvn_procs.c
int rt_present_rgba(uint8_t *out, uint32_t w, uint32_t h, uint32_t *fw, uint32_t *fh);   // present.c

#define PG 4096ull

// ---- the guest memory the capture covers
typedef struct { uint64_t lo, hi; int watched; } Region;
static Region regions[3];
static int nregions;
static CgCapMem mem;

static void regions_init(void) {
    if (nregions) return;
    const RtGuestLayout *L = mem_layout();
    uint64_t mods_lo = rt_layout[0].base;
    uint64_t mods_hi = (rt_layout[rt_layout_count - 1].base + rt_layout[rt_layout_count - 1].size + 0xffff) & ~0xffffull;
    Region r[3] = {{mods_lo, mods_hi, 0}, {L->aslr.base, L->heap.base + L->heap.size, 1},
                   {L->alias.base, L->alias.base + L->alias.size, 1}};
    for (int i = 1; i < 3; i++)   // by address
        for (int k = i; k > 0 && r[k - 1].lo > r[k].lo; k--) {
            Region t = r[k];
            r[k] = r[k - 1], r[k - 1] = t;
        }
    memcpy(regions, r, sizeof r);
    nregions = 3;
    // The lowest region to the top of the address space: the stack and heap block and the alias region lie below the
    // module window on some hosts (Windows), above it on others; a replay gets the recorded layout (MEM_AT), so the
    // same base and size.
    mem.base = regions[0].lo;
    mem.size = RT_ADDRESS_LIMIT - regions[0].lo;
}

static const Region *region_of(uint64_t a, uint64_t *next) {
    *next = mem.base + mem.size;
    for (int i = 0; i < nregions; i++) {
        if (a < regions[i].lo) {
            *next = regions[i].lo;
            return NULL;
        }
        if (a < regions[i].hi) return &regions[i];
    }
    return NULL;
}

// Committed pages count as read-write whatever their protection: frozen regions (memory.c) are read-only until their
// first write, which the replay's own memory.c handles the same way.
static int m_state(uint64_t addr, int *prot, uint64_t *end) {
    uint64_t next;
    const Region *r = region_of(addr, &next);
    if (prot) *prot = 0;
    if (!r) {
        if (end) *end = next;
        return PLAT_WIN_FREE;
    }
    uint64_t e;
    int st = plat_mem_state(addr, end ? r->hi : addr + PG, &e);   // one page when the run's end is not asked for
    int cls = st == PLAT_MEM_FREE ? PLAT_WIN_FREE : st == PLAT_MEM_RESERVED ? PLAT_WIN_RESERVED : PLAT_WIN_COMMITTED;
    if (end) {
        while (e < r->hi) {   // runs of committed pages of different protections are one run here
            uint64_t e2;
            int s2 = plat_mem_state(e, r->hi, &e2);
            int c2 = s2 == PLAT_MEM_FREE ? PLAT_WIN_FREE : s2 == PLAT_MEM_RESERVED ? PLAT_WIN_RESERVED : PLAT_WIN_COMMITTED;
            if (c2 != cls) break;
            e = e2;
        }
        *end = e;
    }
    if (prot && cls == PLAT_WIN_COMMITTED) *prot = PLAT_WIN_R | PLAT_WIN_W;
    return cls;
}

// Pages no one touched read zero without being touched: macOS has no shared zero page, and reading the committed
// heap whole would back every page of it.
static int m_read(void *dst, uint64_t addr, size_t n) {
    // Only committed guest memory reads (a pointer argument may be anything: a null field, a freed block)
    uint64_t next, e;
    const Region *r = region_of(addr, &next);
    if (!n) return 1;
    if (!r || addr + n > r->hi) return 0;
    for (uint64_t a = addr; a < addr + n; a = e) {
        int st = plat_mem_state(a, addr + n, &e);
        if (st == PLAT_MEM_FREE || st == PLAT_MEM_RESERVED || e <= a) return 0;
    }
    uint64_t runs[64][2];
    uint64_t k = plat_mem_populated(addr, n, runs, 64);
    if (k == UINT64_MAX || k == 64) return plat_mem_read(addr, dst, n);
    memset(dst, 0, n);
    for (uint64_t i = 0; i < k; i++) {
        uint64_t lo = runs[i][0] < addr ? addr : runs[i][0], hi = runs[i][1] > addr + n ? addr + n : runs[i][1];
        if (hi > lo && !plat_mem_read(lo, (uint8_t *)dst + (lo - addr), hi - lo)) return 0;
    }
    return 1;
}

// The write watch while a capture may run: the recorder takes the pages written from the table itself (a reset), and
// keeps what it took here, one bit per page of the two watched regions, for the back end's own queries (memory.c
// written_pages merges them in, mem_cap_merge). Reading the table without a reset instead would hash every page the
// back end never asks about (most of the heap) at each of the hundred sync points of a frame.
static uint64_t *dirty_bits[3];

static int cmp_u64(const void *a, const void *b) {
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return x < y ? -1 : x > y;
}

static uint64_t m_written(uint64_t addr, uint64_t n, uint64_t *pages, uint64_t max, int flags) {
    (void)flags;
    uint64_t next;
    const Region *r = region_of(addr, &next);
    if (!r) return UINT64_MAX;
    if (!r->watched) return UINT64_MAX;   // the module window: not watched, hashed
    uint64_t got = plat_mem_written(addr, n, pages, max, 1);
    uint64_t *bits = dirty_bits[r - regions];
    if (got != UINT64_MAX && bits)
        for (uint64_t i = 0; i < got; i++) {
            uint64_t p = (pages[i] - r->lo) / PG;
            __atomic_or_fetch(&bits[p / 64], 1ull << (p % 64), __ATOMIC_RELAXED);
        }
    return got;
}

// memory.c written_pages, a back-end query of [addr, addr + size) that found got pages: the pages the recorder took
// from the table meanwhile are added (and with reset, forgotten). Returns the new count, the pages in address order.
extern uint64_t (*mem_cap_merge)(uint64_t addr, uint64_t size, uint64_t *pages, uint64_t got, uint64_t max, int reset);
static uint64_t cap_merge(uint64_t addr, uint64_t size, uint64_t *pages, uint64_t got, uint64_t max, int reset) {
    uint64_t next;
    const Region *r = region_of(addr, &next);
    if (!r || !r->watched || !dirty_bits[r - regions] || addr + size > r->hi) return got;
    uint64_t *bits = dirty_bits[r - regions], before = got;
    uint64_t p0 = (addr - r->lo) / PG, p1 = (addr + size - r->lo + PG - 1) / PG;
    for (uint64_t wi = p0 / 64; wi * 64 < p1 && got < max; wi++) {
        uint64_t w = __atomic_load_n(&bits[wi], __ATOMIC_RELAXED);
        if (!w) continue;
        uint64_t lo = wi * 64 < p0 ? p0 - wi * 64 : 0, hi = p1 - wi * 64 < 64 ? p1 - wi * 64 : 64;
        uint64_t mask = (hi == 64 ? ~0ull : (1ull << hi) - 1) & ~((1ull << lo) - 1), take = w & mask, kept = 0;
        for (uint64_t b = lo; b < hi && take; b++) {
            if (!(take >> b & 1)) continue;
            uint64_t pa = r->lo + (wi * 64 + b) * PG;
            int dup = 0;
            for (uint64_t i = 0; i < before && !dup; i++) dup = pages[i] == pa;
            if (!dup && got < max) pages[got++] = pa;
            else if (!dup) kept |= 1ull << b;   // no room: the next query reports it
        }
        if (reset) __atomic_and_fetch(&bits[wi], ~(take & ~kept), __ATOMIC_RELAXED);
    }
    if (got != before) qsort(pages, got, sizeof *pages, cmp_u64);
    return got;
}

static uint64_t m_generation(void) { return mem_map_generation(); }
static int m_reserve(uint64_t addr, uint64_t n) { (void)addr, (void)n; return 0; }   // mem_init reserved the layout
static int m_commit(uint64_t addr, uint64_t n, int prot) { (void)prot; return mem_commit_range(addr, n); }
static int m_protect(uint64_t addr, uint64_t n, int prot) {
    return plat_mem_protect(addr, n, (prot & PLAT_WIN_W) ? PLAT_PROT_RW : (prot & PLAT_WIN_R) ? PLAT_PROT_READ : PLAT_PROT_NONE);
}

static const CgCapMem *mem_ops(void) {
    regions_init();
    mem.state = m_state, mem.read = m_read, mem.written = m_written, mem.generation = m_generation;
    mem.reserve = m_reserve, mem.commit = m_commit, mem.protect = m_protect, mem.mark = NULL;
    return &mem;
}

// ---- the presented picture, as the capture keeps it and the replay compares it
static uint32_t img_w = 480, img_h = 270;   // 0: the presented size
static uint8_t *img_px;
static size_t img_cap;

static void image_size(void) {
    const char *e = cfg_get("CAPTURE_IMAGE");
    unsigned w, h;
    if (e && !strcmp(e, "full")) img_w = img_h = 0;
    else if (e && sscanf(e, "%ux%u", &w, &h) == 2 && w && h && w <= 8192 && h <= 8192) img_w = w, img_h = h;
}

static int read_present(void *self, CgCapImage *img) {
    (void)self;
    uint32_t fw = 0, fh = 0;
    if (!rt_present_rgba(NULL, 0, 0, &fw, &fh) || !fw || !fh) return 0;
    uint32_t w = img_w ? img_w : fw, h = img_h ? img_h : fh;
    size_t need = 4ull * w * h;
    if (need > img_cap) {
        free(img_px);
        img_px = malloc(need);
        img_cap = img_px ? need : 0;
        if (!img_px) return 0;
    }
    if (!rt_present_rgba(img_px, w, h, NULL, NULL)) return 0;
    *img = (CgCapImage){w, h, w * 4, CG_CAP_IMG_RGBA8, img_px};
    return 1;
}

// NVN object sizes that differ from nvn.h's NVN1 ones, per generation: an NVN 2 game (Bananza) allocates its programs
// 0xa0 apart (nvn_obj.h prog_t), and the NVN1 0xc0 would make each program's range swallow the next one's start,
// leaving that one's bytes (host pointers of the recording process) in the capture's memory. NVN 1 games take nvn.h's.
static const CgCapObjSize obj_sizes[] = {{"NVNprogram", 0xa0}};
static int n_obj_sizes(void) { return hos_game.generation == HOS_SWITCH2 ? 1 : 0; }

// ---- recording
static int armed;
static const char *cap_path;
static unsigned long long cap_at = 600, cap_frames = 120;
static double cap_at_world = -1;
static int cap_started;

static uint64_t make_proc(void *self, const char *name, void *fn, void *user) {
    (void)self, (void)user;
    char *n = malloc(strlen(name) + 5);   // the host-function registry keeps the name
    if (!n) return 0;
    sprintf(n, "cap:%s", name);
    return hostfn_register(n, (GuestFn)fn);
}

// What only the GPU holds when the capture starts (CradleKit gfx/cap/README.md, "What only the GPU holds"):
// - mirrored textures the GPU rendered into go to their storage (the write-back a CPU read of the storage takes), so
//   the capture's first memory snapshot has them;
// - the bytes of the physical pools (device-local, the CPU never sees them) go to cg_cap_rec_gpu_data;
// - every image whose content only the GPU has (render targets, history and exposure targets, shadow maps) goes to
//   cg_cap_rec_gpu_resource, whole.
// The replay puts the last two back before the capture's first frame (pool_write, resource_write below). Without them
// every such image started empty in the replay: a gameplay capture showed the HUD over a black scene.
// CAPTURE_GPU=0 keeps the write-back alone (to compare); in a replay it leaves the GPU state out (gpu_restore_mode).
static void cap_pool(void *u, uint64_t pool, uint64_t off, const void *p, uint64_t n) {
    (void)u;
    cg_cap_rec_gpu_data(pool, off, p, n);
}
static void cap_res(void *u, const void *key, uint32_t key_len, const void *p, uint64_t n) {
    (void)u;
    cg_cap_rec_gpu_resource(key, key_len, 0, n, p, n);
}

static void flush_gpu(void *self) {
    (void)self;
    const char *g = cfg_get("CAPTURE_GPU");
    // A back end with cap_snapshot hands over what only the GPU holds itself (images and pools, not written into guest
    // memory): a read of every watched page would write back images it kept of textures the game let go, over memory
    // the game reused since (Orbitals' shader code)
    if ((g && !strcmp(g, "0")) || !gfx_backend()->cap_snapshot)
        for (int i = 0; i < nregions; i++)
            if (regions[i].watched) gfx_backend()->guest_read(regions[i].lo, regions[i].hi - regions[i].lo);
    if ((g && !strcmp(g, "0")) || !gfx_backend()->cap_snapshot) {
        rt_log("capture: GPU-only state not taken (CAPTURE_GPU=0 or a back end without it)");
        return;
    }
    uint64_t t0 = plat_now_ns();
    gfx_backend()->finish();   // every submitted frame's GPU work done
    GfxCapSink k = {.u = NULL, .pool = cap_pool, .res = cap_res};
    gfx_backend()->cap_snapshot(&k);
    rt_log("capture: GPU-only state taken in %.0f ms: %.1f MiB of physical pools, %llu images (%.1f MiB), %llu left "
           "out (multisample or unknown format)",
           (plat_now_ns() - t0) / 1e6, k.pool_bytes / 1048576.0, (unsigned long long)k.res_count,
           k.res_bytes / 1048576.0, (unsigned long long)k.res_skipped);
}

static int verify_on(void) {
    const char *v = cfg_get("CAPTURE_VERIFY");
    return v && *v && strcmp(v, "0");
}

static uint64_t wrap(const char *name, uint64_t addr, GuestFn fn) { return cg_cap_rec_wrap(name, addr, (void *)fn, NULL); }

void hos_cap_arm(void) {
    cap_path = cfg_get("CAPTURE");
    if (!cap_path || !*cap_path) return;
    const char *at = cfg_get("CAPTURE_AT"), *fr = cfg_get("CAPTURE_FRAMES");
    if (at && at[0] == 'w') cap_at_world = atof(at + 1);
    else if (at && *at) cap_at = strtoull(at, NULL, 0);
    if (fr && *fr) cap_frames = strtoull(fr, NULL, 0);
    image_size();
    const RtGuestLayout *L = mem_layout();
    static char info[256];
    snprintf(info, sizeof info, "title=%s\nport=%s\ngame=%s %s\nhos_mem_at=%llx,%llx,%llx\n", plat_config.exe_name,
             rt_port_version, hos_game.title_id, rt_game_display, (unsigned long long)L->aslr.base, (unsigned long long)L->alias.base,
             (unsigned long long)L->alias.size);
    CgCapRecHost h = {
        .self = NULL,
        .cpu = {offsetof(Cpu, x), offsetof(Cpu, v), 16},
        .call_style = CG_CAP_CALL_CTX,
        .make_proc = make_proc,
        .flush_gpu = flush_gpu,
        .read_present = read_present,
        .info = info,
        .obj_sizes = obj_sizes,
        .n_obj_sizes = n_obj_sizes(),
        .mem = mem_ops(),
    };
    const char *sc = cfg_get("CAPTURE_SCOPE");
    CgCapRecConfig c = {.mem_mode = CG_CAP_MEM_OWN, .verify = verify_on(),
                        .mem_scope = sc && !strcmp(sc, "all") ? CG_CAP_SCOPE_ALL : CG_CAP_SCOPE_READ};
    if (!cg_cap_rec_init(&h, &c)) {
        rt_log("capture: the recorder did not start; CAPTURE ignored");
        return;
    }
    nvn_procs_wrap(wrap);
    for (int i = 0; i < nregions; i++)
        if (regions[i].watched) {
            uint64_t pages = (regions[i].hi - regions[i].lo) / PG;
            dirty_bits[i] = calloc((pages + 63) / 64, 8);
            if (!dirty_bits[i]) rt_fatal("capture: out of memory for the dirty page bits");
        }
    armed = 1;
    if (cap_at_world >= 0)
        rt_log("capture: armed; %llu frames into %s from the first present at %.1f s of world clock", cap_frames,
               cap_path, cap_at_world);
    else
        rt_log("capture: armed; %llu frames into %s after present %llu", cap_frames, cap_path, cap_at);
}

// After each present (present.c rt_frame_presented, inside the present's proc): starts the capture when it is due, and
// says when it ended.
void hos_cap_presented(uint64_t n) {
    if (!armed) return;
    if (!cap_started) {
        int64_t w = cap_at_world >= 0 ? frame_step_world_us() : -1;
        if (cap_at_world >= 0 ? (w < 0 || (double)w < cap_at_world * 1e6) : n < cap_at) return;
        cap_started = 1;
        __atomic_store_n(&mem_cap_merge, cap_merge, __ATOMIC_RELEASE);
        if (cg_cap_rec_start(cap_path, (uint32_t)cap_frames, 0))
            rt_log("capture: starts after present %llu (%llu frames into %s)", (unsigned long long)n, cap_frames, cap_path);
        else
            rt_log("capture: cannot start: %s", cg_cap_rec_error() ? cg_cap_rec_error() : "recorder busy");
        return;
    }
    int st = cg_cap_rec_state();
    if (cap_started == 1 && (st == CG_CAP_REC_DONE || st == CG_CAP_REC_FAILED)) {
        cap_started = 2;
        // mem_cap_merge stays: the pages the recorder took are still owed to the back end's next queries
        CgCapRecStats s;
        cg_cap_rec_stats(&s);
        if (st == CG_CAP_REC_DONE)
            rt_log("capture: done at present %llu: %llu frames, %llu calls, %.1f MiB on disk (%.1f MiB raw), pages %llu "
                   "stored, %llu deduplicated, %llu zero, %llu missed by the write watch, %llu syncs in %.1f ms, "
                   "journal %llu live of %llu, %llu unknown procs; %.1f MiB followed, %llu calls with an unsized pointer, "
                   "write-backs: %llu pages known, %llu raced",
                   (unsigned long long)n, (unsigned long long)s.frames, (unsigned long long)s.calls,
                   s.bytes_file / 1048576.0, s.bytes_raw / 1048576.0, (unsigned long long)s.pages,
                   (unsigned long long)s.pages_dedup, (unsigned long long)s.pages_zero,
                   (unsigned long long)s.pages_missed, (unsigned long long)s.syncs, s.sync_ns / 1e6,
                   (unsigned long long)s.journal_live, (unsigned long long)s.journal_entries,
                   (unsigned long long)s.unknown_procs, s.scope_bytes / 1048576.0, (unsigned long long)s.unsized_ptr_calls,
                   (unsigned long long)s.gpu_wrote_pages, (unsigned long long)s.gpu_wrote_raced);
        else
            rt_log("capture: failed: %s", cg_cap_rec_error() ? cg_cap_rec_error() : "?");
    }
}

int hos_cap_tool(int argc, char **argv) { return cg_cap_tool_main(argc, argv); }

// ---- replay
// Before mem_init: the capture's layout (its META line hos_mem_at) for MEM_AT. 0 when argv is no replay.
int hos_cap_replay_layout(int argc, char **argv) {
    if (argc < 3 || strcmp(argv[1], "--replay")) return 0;
    // A process run again for a free address space (memory.c reexec_or_fail) has MEM_AT from the first: it claims the
    // ranges before anything else is allocated. Reading the capture's start allocates its index and first chunk, whose
    // freed large blocks macOS's allocator may keep mapped right where the recorded layout lies.
    const char *again = cfg_get("REEXEC"), *have = getenv("MEM_AT");
    if (again && atoi(again) > 0 && have && *have) return 1;
    static char meta[4096];
    if (!cg_cap_meta(argv[2], meta, sizeof meta)) {
        fprintf(stderr, "replay: %s is no readable capture\n", argv[2]);
        exit(1);
    }
    const char *m = strstr(meta, "hos_mem_at=");
    if (!m) {
        fprintf(stderr, "replay: %s was not recorded by a HOS game (no hos_mem_at)\n", argv[2]);
        exit(1);
    }
    char v[128];
    size_t k = strcspn(m + 11, "\n");
    snprintf(v, sizeof v, "%.*s", (int)(k < sizeof v - 1 ? k : sizeof v - 1), m + 11);
    plat_setenv("MEM_AT", v);
    return 1;
}

// Callback stand-ins: guest-callable host functions registered before hostfn_seal, each running the replay's fn.
#define NCB 8
static struct { CgCapCallbackFn fn; void *user; uint64_t addr; } cbs[NCB];
static int ncb_used;
static const CgCapCpuLayout CPU_LAYOUT = {offsetof(Cpu, x), offsetof(Cpu, v), 16};

static void cb_run(int i, Cpu *c) {
    CgCapRegs r;
    cg_cap_regs_from_ctx(&CPU_LAYOUT, c, &r);
    if (cbs[i].fn) cbs[i].fn(cbs[i].user, &r);
    cg_cap_regs_to_ctx(&CPU_LAYOUT, c, &r);
}
#define CB(i) static void cb##i(Cpu *c) { cb_run(i, c); }
CB(0) CB(1) CB(2) CB(3) CB(4) CB(5) CB(6) CB(7)
static const GuestFn cb_fns[NCB] = {cb0, cb1, cb2, cb3, cb4, cb5, cb6, cb7};

static uint64_t make_callback(void *self, CgCapCallbackFn fn, void *user) {
    (void)self;
    if (ncb_used == NCB) return 0;
    cbs[ncb_used].fn = fn, cbs[ncb_used].user = user;
    return cbs[ncb_used++].addr;
}

// The replay's procs by handle (an index here), so that a crash report can name the calls made last.
#define NPROC_MAX 1024
static struct { GuestFn fn; const char *name; int serial_kind; } rprocs[NPROC_MAX];
static int nrprocs;
static uint32_t last_calls[16];
static uint32_t ncalls_made;

static uint64_t get_proc(void *self, const char *name) {
    (void)self;
    GuestFn fn = nvn_proc_fn(name);
    if (!fn || nrprocs == NPROC_MAX) return 0;
    for (int i = 0; i < nrprocs; i++)
        if (rprocs[i].fn == fn) return (uint64_t)i + 1;
    rprocs[nrprocs].fn = fn, rprocs[nrprocs].name = strdup(name);
    rprocs[nrprocs].serial_kind = !strcmp(name, "nvnQueueSubmitCommands") || !strcmp(name, "nvnQueueFlush");
    return (uint64_t)++nrprocs;
}

void hos_cap_crash_note(void) {
    if (!ncalls_made) return;
    rt_logf("replay: %u NVN calls made; the last ones, oldest first:", ncalls_made);
    for (uint32_t i = ncalls_made > 16 ? ncalls_made - 16 : 0; i < ncalls_made; i++)
        rt_logf(" %s", rprocs[last_calls[i % 16]].name);
    rt_logf("\n");
}

// The guest main thread's context for the serial replay (its stack, thread object); other threads a zeroed one with a
// host stack of their own.
static _Thread_local Cpu *t_cpu;

static void call(void *self, uint64_t proc, CgCapRegs *regs) {
    (void)self;
    Cpu *c = t_cpu;
    if (!c) {
        c = plat_aligned_alloc(sizeof(Cpu), 64);
        memset(c, 0, sizeof *c);
        uint8_t *stack = malloc(1 << 20);
        c->sp = ((uint64_t)(uintptr_t)stack + (1 << 20)) & ~15ull;
        t_cpu = c;
    }
    cg_cap_regs_to_ctx(&CPU_LAYOUT, c, regs);
    last_calls[ncalls_made++ % 16] = (uint32_t)(proc - 1);
    rprocs[proc - 1].fn(c);
    cg_cap_regs_from_ctx(&CPU_LAYOUT, c, regs);
    // REPLAY_SERIAL=1: the GPU finishes each submission before the next call (a diagnosis of the replay's
    // determinism: no CPU write of a later call can meet GPU work still running)
    static int serial = -1;
    if (serial < 0) serial = cfg_get("REPLAY_SERIAL") && !strcmp(cfg_get("REPLAY_SERIAL"), "1");
    if (serial && rprocs[proc - 1].serial_kind) gfx_backend()->finish();
}

static void finish(void *self) {
    (void)self;
    gfx_backend()->finish();
}

// CAPTURE_GPU in a replay: 0 leaves the capture's GPU state out, pools or images puts back only that part (to see
// what each part does); anything else puts back both. Bit 1: pools, bit 2: images.
static int gpu_restore_mode(void) {
    static int mode = -1;
    if (mode < 0) {
        const char *g = cfg_get("CAPTURE_GPU");
        mode = !g ? 3 : !strcmp(g, "0") ? 0 : !strcmp(g, "pools") ? 1 : !strcmp(g, "images") ? 2 : 3;
        if (mode != 3)
            rt_log("replay: of the capture's GPU-only state only %s restored (CAPTURE_GPU=%s)",
                   mode == 0 ? "nothing is" : mode == 1 ? "the physical pools are" : "the images are", g);
    }
    return mode;
}

static void pool_write(void *self, uint64_t pool, uint64_t offset, const void *data, uint64_t n) {
    (void)self;
    static volatile int32_t n_bad;
    if (!(gpu_restore_mode() & 1)) return;
    if (gfx_backend()->cap_pool_write && !gfx_backend()->cap_pool_write(pool, offset, data, n) && plat_inc32(&n_bad) <= 8)
        rt_log("replay: GPU-only pool bytes at pool %#llx + %#llx not restored (no such pool the CPU cannot see)",
               (unsigned long long)pool, (unsigned long long)offset);
}

static int resource_write(void *self, const void *key, uint32_t key_len, const void *data, uint64_t n) {
    (void)self;
    if (!(gpu_restore_mode() & 2)) return 0;
    return gfx_backend()->cap_resource_write ? gfx_backend()->cap_resource_write(key, key_len, data, n) : 0;
}

static GfxExecFrame prev;
static const char *const extra_names[] = {"clears", "submits"};
static uint64_t extra[2];
static uint64_t delta(uint64_t now, uint64_t was) { return now >= was ? now - was : now; }

static void counters(void *self, CgCapCounters *c) {
    (void)self;
    const GfxExecFrame *f = gfx_backend()->exec_frame ? gfx_backend()->exec_frame() : NULL;
    memset(c, 0, sizeof *c);
    if (!f) return;
    GfxExecFrame now = *f;
    c->passes = delta(now.passes, prev.passes), c->draws = delta(now.draws, prev.draws);
    c->dispatches = delta(now.dispatches, prev.dispatches), c->copies = delta(now.copies, prev.copies);
    c->gpu_ns = delta(now.gpu_ns, prev.gpu_ns);   // after finish: every submission of the frame timed
    extra[0] = delta(now.clears, prev.clears), extra[1] = delta(now.submits, prev.submits);
    c->n_extra = 2, c->extra_names = extra_names, c->extra = extra;
    prev = now;
}

static int r_argc, r_code;
static char **r_argv;

static void replay_guest(Cpu *c) {
    t_cpu = c;
    CgCapAdapter a = {
        .self = NULL,
        .name = plat_config.exe_name,
        .get_proc = get_proc,
        .call = call,
        .make_callback = make_callback,
        .finish = finish,
        .read_present = read_present,
        .counters = counters,
        .pool_write = pool_write,
        .resource_write = resource_write,
        .obj_sizes = obj_sizes,
        .n_obj_sizes = n_obj_sizes(),
        .mem = mem_ops(),
        .object_states = 1,   // the replay is this renderer, which made the capture
    };
    r_code = cg_cap_replay_main(r_argc, r_argv, &a);
}

static void replay_thread(void *arg) {
    (void)arg;
    gfx_backend()->splash(GFX_SPLASH_START);   // the device and the window
    for (int i = 0; i < NCB; i++) cbs[i].addr = hostfn_register("<capture callback>", cb_fns[i]);
    hostfn_seal();
    gfx_backend()->boot_prewarm();   // what earlier runs recorded (pipelines), as the game's boot does
    gfx_backend()->splash(GFX_SPLASH_GUEST);
    kern_run_on_guest_main(replay_guest);
    fflush(stdout);
    gfx_exit_release();
    plat_exit(r_code);
}

// --replay CAPTURE [options]: mem_init already took the capture's layout (hos_cap_replay_layout). Pipelines are
// built on the drawing thread as --shot builds them, so that the pictures do not depend on build timing.
int hos_cap_replay(int argc, char **argv) {
    image_size();
    // Programs built when first drawn (gfx_core.c CORE_SYNC): a draw whose pipeline is still being built would be
    // skipped, and which draws are depends on build timing (a replay's first frames came out black)
    if (!cfg_get("CORE_SYNC")) cfg_set("CORE_SYNC", "1");
    // The guest memory is the capture's: the HOS map, which no game set up here, would call the heap and the alias
    // pages unreadable, and the NVN front end then read a shader's control section short (its last 0x18 bytes left
    // zero: every program differed from the recorded run's)
    mem_capture_replay();
    // Each program keeps its code as SetShaders had it (nvn_api_obj.c), which the capture recorded with the call
    extern int nvn_prog_own_code;
    nvn_prog_own_code = 1;
    r_argc = argc, r_argv = argv;
#ifdef __APPLE__
    // AppKit runs the window's events on the process's main thread only (boot.c rt_boot): with a window, the replay
    // runs on a thread of its own and the main thread runs them (the window library set up first, or its event loop
    // returns at once and the process ends before the replay starts); without one, on this thread
    if (rt_window_start()) {
        if (!plat_thread_spawn(replay_thread, NULL, "replay", 0)) rt_fatal("replay: cannot start the replay thread");
        gfx_window_main_thread();
        return 0;
    }
    replay_thread(NULL);
    return r_code;
#else
    replay_thread(NULL);
    return r_code;
#endif
}
