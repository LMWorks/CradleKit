// SPDX-License-Identifier: GPL-3.0-or-later
// A capture made by three threads (two record command buffers at the same time, the main one submits and presents),
// replayed twice into the mock renderer:
//   - serially: the renderer receives the calls in exactly the recorded global order (the CALL records' order);
//   - per recorded thread: each command buffer receives its calls in its thread's order, the recordings are complete
//     before the submit that uses them, the calls arrive on more than one OS thread, and the images are the game's.
// Recorder: hashing mode (every committed page compared at every sync point).
#include "t_cap_mock.h"

namespace {

struct Worker {
    Game *g;
    uint64_t cmd, page, slot;
    uint64_t frame = 0;
    int quit = 0;
    PlatEvent go, done;
};

void worker_main(void *arg) {
    Worker *w = (Worker *)arg;
    for (;;) {
        plat_event_wait(&w->go);
        if (w->quit) break;
        Game *g = w->g;
        uint8_t *v = (uint8_t *)(uintptr_t)w->page;   // this thread's vertex data, new every frame
        for (int i = 0; i < 4096; i++) v[i] = (uint8_t)(w->frame * 17 + (uint64_t)i * (w->slot + 3));
        game_call(g, P_CMD_BEGIN, w->cmd);
        uint64_t range[2] = {g->gpu + (w->page - g->storage), 4096};
        uint64_t st = g->stack + 0x800 + w->slot * 0x100;   // this thread's stack
        memcpy((void *)(uintptr_t)st, range, sizeof range);
        for (int k = 0; k < 4; k++) {
            game_call(g, P_CMD_BIND_VB, w->cmd, 0, 1, st);
            game_call(g, P_CMD_LINEWIDTH, w->cmd, 0, 0, 0, 0, (float)(w->slot * 100 + w->frame * 10 + (uint64_t)k));
            game_call(g, P_CMD_DRAW, w->cmd, 4, (uint64_t)k, 3);
            plat_yield();   // let the other thread's calls interleave
        }
        uint64_t h = game_call(g, P_CMD_END, w->cmd);
        memcpy((void *)(uintptr_t)(g->stack + 0x300 + 8 * w->slot), &h, 8);
        w->frame++;
        plat_event_set(&w->done);
    }
}

// The capture's calls in file order: proc name and x0.
std::vector<std::pair<std::string, uint64_t>> capture_calls(const char *path, int depth0_only) {
    std::vector<std::pair<std::string, uint64_t>> out;
    std::vector<std::string> names;
    const char *why = nullptr;
    CapReader *r = cap_r_open(path, 0, &why);
    T_CHECK(r != nullptr);
    if (!r) return out;
    CapRec rec;
    while (cap_r_next(r, &rec) > 0) {
        if (rec.type == CAP_R_PROC) {
            CapRProc p;
            memcpy(&p, rec.p, sizeof p);
            if (p.id >= names.size()) names.resize(p.id + 1);
            names[p.id] = (const char *)rec.p + sizeof p;
        } else if (rec.type == CAP_R_CALL) {
            CapRCall c;
            memcpy(&c, rec.p, sizeof c);
            uint64_t x0 = 0;
            if (c.nx) memcpy(&x0, rec.p + sizeof c, 8);
            if (!depth0_only || !c.depth) out.push_back({names[c.proc], x0});
        }
    }
    cap_r_close(r);
    return out;
}

std::string first_word(const std::string &s) { return s.substr(0, s.find(' ')); }

}   // namespace

int main(void) {
    const char *why = nullptr;
    if (!plat_win_init(&why)) {
        fprintf(stderr, "plat_win_init: %s\n", why);
        return 1;
    }
    char dir[600], path[700];
    snprintf(dir, sizeof dir, "%s/t_cap_threads.%u", tmp_dir(), (unsigned)plat_thread_id());
    plat_file_mkdir_p(dir);
    snprintf(path, sizeof path, "%s/threads.cgcap", dir);
    plat_file_delete(path);

    Mock a;
    mock_init(&a, "record", 0x10000000000ull, 1000, 0x5555);
    mock_active = &a;
    CgCapRecHost host;
    memset(&host, 0, sizeof host);
    host.self = &a, host.cpu = mock_layout, host.call_style = CG_CAP_CALL_CTX, host.make_proc = host_make_proc;
    host.read_present = host_read_present;
    CgCapRecConfig cfg;
    memset(&cfg, 0, sizeof cfg);
    cfg.mem_mode = CG_CAP_MEM_HASH;
    T_CHECK(cg_cap_rec_init(&host, &cfg));
    Game g;
    memset(&g, 0, sizeof g);
    game_reserve(&g);
    game_lookup(&g, 1);
    const int FRAMES = 4;
    T_CHECK(cg_cap_rec_start(path, FRAMES, 1));
    game_boot(&g);
    Worker w[2];
    PlatThread *th[2];
    for (int i = 0; i < 2; i++) {
        w[i].g = &g, w[i].cmd = g.base + 0x9400 + 0x200 * (uint64_t)i, w[i].slot = (uint64_t)i;
        w[i].page = g.storage + (200 + (uint64_t)i) * 4096;
        plat_event_init(&w[i].go, 0, 0);
        plat_event_init(&w[i].done, 0, 0);
        game_call(&g, P_CMD_INIT, w[i].cmd, g.dev);
        game_call(&g, P_CMD_ADD_CMDMEM, w[i].cmd, g.pool, 0x320000 + 0x10000 * (uint64_t)i, 0x10000);
        th[i] = plat_thread_new(worker_main, &w[i], "game recorder");
        T_CHECK(th[i] != nullptr);
    }
    for (int f = 0; f < FRAMES; f++) {
        plat_event_set(&w[0].go), plat_event_set(&w[1].go);
        plat_event_wait(&w[0].done), plat_event_wait(&w[1].done);
        game_call(&g, P_Q_SUBMIT, g.queue, 2, g.stack + 0x300);
        game_call(&g, P_Q_ACQUIRE, g.queue, g.win, g.stack + 0x400);
        game_call(&g, P_Q_PRESENT, g.queue, g.win, 0);
    }
    for (int i = 0; i < 2; i++) {
        w[i].quit = 1;
        plat_event_set(&w[i].go);
        plat_thread_join(th[i]);
    }
    T_EQ_U64(cg_cap_rec_state(), CG_CAP_REC_DONE);
    CgCapRecStats rs;
    cg_cap_rec_stats(&rs);
    printf("capture: %llu calls on 3 threads, %llu syncs (%.2f ms hashing %llu MiB), %llu bytes on disk\n",
           (unsigned long long)rs.calls, (unsigned long long)rs.syncs, rs.sync_ns / 1e6,
           (unsigned long long)(rs.hash_bytes >> 20), (unsigned long long)rs.bytes_file);

    std::vector<std::pair<std::string, uint64_t>> calls = capture_calls(path, 1);
    // The recorded order interleaves the two recording threads (not a guarantee of the OS, so only reported).
    int switches = 0;
    uint64_t last = 0;
    for (auto &c : calls)
        if (c.first.find("CommandBuffer") != std::string::npos && c.first != "nvnCommandBufferInitialize") {
            if (last && c.second != last) switches++;
            last = c.second;
        }
    printf("capture: %d switches between the two command buffers in the recorded order\n", switches);

    for (int mode = 0; mode < 2; mode++) {
        Mock b;
        mock_init(&b, mode ? "threads" : "serial", 0x20000000000ull, 5000, 0x3333);
        CgCapAdapter ad = mock_adapter(&b);
        game_wipe(&g);
        CgCapReplayConfig rc;
        memset(&rc, 0, sizeof rc);
        rc.path = path, rc.per_thread = mode;
        CgCapReplay *r = cg_cap_replay_open(&rc, &ad, &why);
        T_CHECK(r != nullptr);
        if (!r) {
            fprintf(stderr, "replay: %s\n", why);
            continue;
        }
        CgCapFrameStats st;
        int got, frames = 0, same = 0;
        while ((got = cg_cap_replay_frame(r, &st)) > 0) frames++, same += st.has_diff && !st.diff_pixels;
        T_CHECK(got == 0);
        T_EQ_U64(frames, FRAMES);
        T_EQ_U64(same, FRAMES);
        cg_cap_replay_close(r);
        T_EQ_U64(b.bad_handle, 0);
        T_EQ_U64(b.foreign, 0);
        // The calls the renderer received, by proc name and object.
        std::vector<std::pair<std::string, uint64_t>> got_calls;
        for (const std::string &e : b.log) {
            std::string n = first_word(e);
            uint64_t x0 = 0;
            size_t sp = e.find(' ');
            if (sp != std::string::npos) x0 = strtoull(e.c_str() + sp + 1, nullptr, 0);
            got_calls.push_back({n, x0});
        }
        std::vector<std::pair<std::string, uint64_t>> want;
        for (auto &c : calls)
            if (c.first != "nvnMockUnknownThing") want.push_back(c);
        if (!mode) {
            T_EQ_U64(got_calls.size(), want.size());
            int same_order = got_calls.size() == want.size();
            for (size_t i = 0; same_order && i < want.size(); i++)
                if (got_calls[i].first != want[i].first) {
                    fprintf(stderr, "serial replay: call %zu is %s, recorded %s\n", i, got_calls[i].first.c_str(),
                            want[i].first.c_str());
                    same_order = 0;
                }
            T_CHECK(same_order);
        } else {
            for (int i = 0; i < 2; i++) {   // each command buffer: its thread's order
                std::vector<std::string> rec, rep;
                for (auto &c : want)
                    if (c.second == w[i].cmd) rec.push_back(c.first);
                for (auto &c : got_calls)
                    if (c.second == w[i].cmd) rep.push_back(c.first);
                T_CHECK(rec == rep);
            }
            T_CHECK(b.threads.size() >= 2);
            printf("per-thread replay: calls came on %zu threads\n", b.threads.size());
        }
    }
    plat_file_delete(path);
    plat_fs_rmdir(dir);
    return T_DONE();
}
