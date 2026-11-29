// SPDX-License-Identifier: GPL-3.0-or-later
// The recorder's guest memory and start, with the mock renderer (t_cap_mock.h):
//   1. CG_CAP_SCOPE_READ: a mid-game capture holds the memory pools' storage and nothing else of the game's memory (a
//      page the game writes every frame outside any pool is never stored), and its replay draws the same images and
//      leaves the pools as the game had them;
//   2. a renderer's write-back of GPU results into a pool page (cg_cap_rec_gpu_write_begin / cg_cap_rec_gpu_wrote) is
//      not stored, the game's own change to the same page before it is;
//   3. a pool page rewritten every frame goes as its change from the version before (PDELTA) and comes back whole;
//   4. the gate at the capture's start: another thread makes a state-changing call every 0.2 ms while flush_gpu
//      takes 30 ms; the first of its calls in the capture is the one right after the last one flush_gpu saw.
#include "t_cap_mock.h"

static uint64_t snap_last;   // the other thread's last call when flush_gpu ran
static void scope_flush_gpu(void *self) {
    (void)self;
    plat_sleep_ms(5);    // the wait for the GPU: what was submitted until now is in the snapshot
    snap_last = __atomic_load_n(&mock_unknown_last, __ATOMIC_SEQ_CST);
    plat_sleep_ms(30);   // the read-back, long enough for many of the other thread's calls without the gate
}

struct Other {
    Game *g;
    volatile int stop;
    uint64_t n;
};
static void other_thread(void *arg) {
    Other *o = (Other *)arg;
    while (!o->stop) {
        MockCpu c;
        memset(&c, 0, sizeof c);
        c.x[0] = 0x77ull << 32 | ++o->n;
        ((void (*)(void *))(uintptr_t)o->g->proc[P_UNKNOWN])(&c);
        plat_sleep_ns(200000);
    }
}

// x0 of the first nvnMockUnknownThing the capture holds outside its journal; 0 when none.
static uint64_t first_unknown(const char *path) {
    const char *why = nullptr;
    CapReader *r = cap_r_open(path, 0, &why);
    T_CHECK(r != nullptr);
    if (!r) return 0;
    uint32_t id = UINT32_MAX;
    uint64_t x0 = 0;
    CapRec rec;
    while (!x0 && cap_r_next(r, &rec) > 0) {
        if (rec.type == CAP_R_PROC && rec.len > sizeof(CapRProc) && !strcmp((const char *)rec.p + sizeof(CapRProc), "nvnMockUnknownThing"))
            memcpy(&id, rec.p, 4);
        if (rec.type == CAP_R_CALL && rec.len >= sizeof(CapRCall) + 8) {
            CapRCall c;
            memcpy(&c, rec.p, sizeof c);
            if (c.proc == id && !(c.flags & CAP_CALL_JOURNAL)) memcpy(&x0, rec.p + sizeof c, 8);
            if (x0 >> 32 != 0x77) x0 = 0;   // the game's own call of the proc
            else x0 &= 0xffffffffu;
        }
    }
    cap_r_close(r);
    return x0;
}

int main(void) {
    const char *why = nullptr;
    if (!plat_win_init(&why)) {
        fprintf(stderr, "plat_win_init: %s\n", why);
        return 1;
    }
    char path[700];
    snprintf(path, sizeof path, "%s/t_cap_scope.%u.cgcap", tmp_dir(), (unsigned)plat_thread_id());
    plat_file_delete(path);

    Mock a;
    mock_init(&a, "record", 0x10000000000ull, 1000, 0x5555);
    mock_active = &a;
    CgCapRecHost host;
    memset(&host, 0, sizeof host);
    host.self = &a, host.cpu = mock_layout, host.call_style = CG_CAP_CALL_CTX, host.make_proc = host_make_proc;
    host.read_present = host_read_present, host.flush_gpu = scope_flush_gpu;
    CgCapRecConfig cfg;
    memset(&cfg, 0, sizeof cfg);
    cfg.mem_mode = CG_CAP_MEM_HASH, cfg.mem_scope = CG_CAP_SCOPE_READ, cfg.chunk_kb = 64;
    T_CHECK(cg_cap_rec_init(&host, &cfg));
    Game g;
    memset(&g, 0, sizeof g);
    game_reserve(&g);
    game_lookup(&g, 1);
    game_boot(&g);
    // memory of the game's own: written every frame, read by no NVN call
    uint64_t priv = g.base + G_STORAGE + 0x500000;
    for (int f = 0; f < 3; f++) {
        memset((void *)(uintptr_t)priv, 0x40 + f, 4096);
        game_frame(&g);
    }
    Other o = {&g, 0, 0};
    PlatThread *th = plat_thread_new(other_thread, &o, "other");
    T_CHECK(th != nullptr);
    plat_sleep_ms(5);
    T_CHECK(cg_cap_rec_start(path, 3, 0));
    game_frame(&g);   // the capture starts at this present
    T_EQ_U64(cg_cap_rec_state(), CG_CAP_REC_CAPTURING);
    // A write-back into pool page 200 during the first captured frame: the game wrote the page's start just before.
    uint8_t *wb = (uint8_t *)(uintptr_t)(g.storage + 200 * 4096);
    memset(wb, 0x11, 16);
    T_EQ_U64(cg_cap_rec_gpu_write_begin(g.storage + 200 * 4096 + 256, 768), 1);
    memset(wb + 256, 0xee, 768);
    cg_cap_rec_gpu_wrote(g.storage + 200 * 4096 + 256, 768);
    uint8_t *ub = (uint8_t *)(uintptr_t)(g.storage + 300 * 4096);   // a "uniform" page rewritten a little each frame
    for (int f = 0; f < 3; f++) {
        memset((void *)(uintptr_t)priv, 0x50 + f, 4096);
        for (int i = 0; i < 4096; i++) ub[i] = (uint8_t)(i * 7);
        ub[64 * f] = (uint8_t)(0x80 + f);
        plat_sleep_ms(3);   // the other thread's calls land in the capture
        game_frame(&g);
    }
    o.stop = 1;
    plat_thread_join(th);
    T_EQ_U64(cg_cap_rec_state(), CG_CAP_REC_DONE);
    CgCapRecStats rs;
    cg_cap_rec_stats(&rs);
    T_EQ_U64(rs.scope_bytes, 0x400000);   // the one pool's storage
    T_EQ_U64(rs.gpu_wrote_pages, 1);
    T_EQ_U64(rs.gpu_wrote_raced, 0);
    T_EQ_U64(rs.unsized_ptr_calls, 0);
    T_CHECK(rs.pages_delta >= 2);   // the uniform page after its first store: as its change
    std::vector<uint8_t> pool((size_t)0x400000);
    memcpy(pool.data(), (const void *)(uintptr_t)g.storage, pool.size());
    uint64_t first = first_unknown(path);
    printf("scope: %llu calls, %llu pages stored, %.1f MiB followed; the other thread's calls: %llu at the snapshot, "
           "the capture's first %llu\n",
           (unsigned long long)rs.calls, (unsigned long long)rs.pages, rs.scope_bytes / 1048576.0,
           (unsigned long long)snap_last, (unsigned long long)first);
    T_CHECK(snap_last > 0);
    T_EQ_U64(first, snap_last + 1);   // none between the snapshot and the capture's first record

    // The replay: the same images, the pools as the game left them but for the write-back, the private page untouched.
    Mock b;
    mock_init(&b, "mock", 0x20000000000ull, 5000, 0x3333);
    CgCapAdapter ad = mock_adapter(&b);
    game_wipe(&g);
    CgCapReplayConfig rc;
    memset(&rc, 0, sizeof rc);
    rc.path = path;
    CgCapReplay *r = cg_cap_replay_open(&rc, &ad, &why);
    T_CHECK(r != nullptr);
    if (r) {
        CgCapFrameStats st;
        uint64_t frames = 0, diffs = 0;
        while (cg_cap_replay_frame(r, &st) > 0) frames++, diffs += !st.has_diff || st.diff_pixels;
        T_EQ_U64(frames, 3);
        T_EQ_U64(diffs, 0);
        cg_cap_replay_close(r);
    }
    T_EQ_U64(b.foreign, 0);
    T_EQ_U64(b.bad_handle, 0);
    const uint8_t *now = (const uint8_t *)(uintptr_t)g.storage;
    size_t wb_at = 200 * 4096 + 256;
    T_CHECK(!memcmp(now, pool.data(), wb_at));                                   // the pool before the write-back
    T_CHECK(!memcmp(now + wb_at + 768, pool.data() + wb_at + 768, pool.size() - wb_at - 768));   // and after it
    T_CHECK(now[200 * 4096] == 0x11);                                             // the game's change in that page
    T_CHECK(now[wb_at] != 0xee && now[wb_at + 767] != 0xee);                      // the GPU's bytes not restored
    uint64_t any = 0;
    for (int i = 0; i < 4096; i++) any |= ((const uint8_t *)(uintptr_t)priv)[i];
    T_EQ_U64(any, 0);   // the game's own page was never stored
    plat_file_delete(path);
    return T_DONE();
}
