// SPDX-License-Identifier: GPL-3.0-or-later
// Record -> file -> replay with the mock renderer (t_cap_mock.h), on one thread:
//   1. a capture from the game's first call (3 frames), replayed into another mock instance: the same calls with the
//      same arguments (handles and GPU addresses translated), the callback's nested calls run by the stand-in, the
//      game's memory back at its addresses, objects and driver memory never written, the same images;
//   2. a capture started mid-game at a present (3 frames): the journal rebuilds the objects, the static recording
//      made at boot and the GPU address learnt at boot; then as in 1;
//   3. the same capture from its second frame (fast-forward), and through the replay driver and the tool.
// Recorder: dirty-table mode with the watch armed and the verification pass on.
#include "t_cap_mock.h"

// The GPU state the recorder's flush_gpu hands over at each capture's start, and what the replay must give back to the
// adapter before the capture's first frame: a GPU-only pool range, a resource larger than one record (split), one in
// three parts, an empty one.
static std::vector<uint8_t> gpu_pattern(size_t n, uint32_t seed) {
    std::vector<uint8_t> v(n);
    for (size_t i = 0; i < n; i++) v[i] = (uint8_t)((i * 2654435761u + seed) >> 13);
    return v;
}
static std::vector<std::pair<std::string, uint64_t>> gpu_expected;
static void test_flush_gpu(void *self) {
    (void)self;
    std::vector<uint8_t> pool = gpu_pattern(300, 1), big = gpu_pattern(20u << 20, 2), three = gpu_pattern(3005, 3);
    cg_cap_rec_gpu_data(0x4000, 0x40, pool.data(), pool.size());
    cg_cap_rec_gpu_resource("tex:big", 7, 0, big.size(), big.data(), big.size());
    cg_cap_rec_gpu_resource("tex:three", 9, 0, 3005, three.data(), 1000);
    cg_cap_rec_gpu_resource("tex:three", 9, 1000, 3005, three.data() + 1000, 2000);
    cg_cap_rec_gpu_resource("tex:three", 9, 3000, 3005, three.data() + 3000, 5);
    cg_cap_rec_gpu_resource("tex:empty", 9, 0, 0, nullptr, 0);
    gpu_expected = {{"pool 0x4000+0x40", fnv(pool.data(), pool.size())},
                    {"tex:big", fnv(big.data(), big.size())},
                    {"tex:three", fnv(three.data(), three.size())},
                    {"tex:empty", 0}};
}

static void check_replay(const char *what, const char *path, Game *g, const std::vector<std::string> &orig, size_t from,
                         size_t to, const std::vector<uint8_t> &mem, const char *skip, uint64_t first_frame,
                         uint64_t want_frames, CgCapReplayStats *out) {
    Mock b;
    mock_init(&b, "mock", 0x20000000000ull, 5000, 0x3333);
    CgCapAdapter a = mock_adapter(&b);
    game_wipe(g);
    CgCapReplayConfig cfg;
    memset(&cfg, 0, sizeof cfg);
    cfg.path = path, cfg.first_frame = first_frame;
    const char *why = nullptr;
    CgCapReplay *r = cg_cap_replay_open(&cfg, &a, &why);
    T_CHECK(r != nullptr);
    if (!r) {
        fprintf(stderr, "%s: %s\n", what, why);
        return;
    }
    CgCapFrameStats st;
    uint64_t frames = 0, diffs = 0, compared = 0;
    int got;
    while ((got = cg_cap_replay_frame(r, &st)) > 0) {
        frames++;
        compared += st.has_diff;
        diffs += st.has_diff && st.diff_pixels;
        T_CHECK(st.calls > 0);
    }
    T_CHECK(got == 0);
    if (got < 0) fprintf(stderr, "%s: %s\n", what, cg_cap_replay_error(r));
    T_EQ_U64(frames, want_frames);
    T_EQ_U64(compared, want_frames);
    T_EQ_U64(diffs, 0);
    cg_cap_replay_stats(r, out);
    cg_cap_replay_close(r);
    T_EQ_U64(out->late_rets, 0);    // every result arrived for a call that was made or skipped on purpose
    T_EQ_U64(out->missing_procs, 0);
    if (first_frame == 0) T_CHECK(log_tail_equal(orig, from, to, b.log, skip));
    T_EQ_U64(b.foreign, 0);      // no recorded object bytes reached the replay's objects
    T_EQ_U64(b.clobbered, 0);    // nor its control memory
    T_EQ_U64(b.bad_handle, 0);   // every submitted handle was one this instance made
    T_CHECK(b.gpu_restored == gpu_expected);   // the GPU state, whole and in order
    T_EQ_U64(out->res_restored, 3);
    T_EQ_U64(out->res_failed, 0);
    T_EQ_U64(out->gpu_bytes, 300);
    if (!mem.empty()) {
        std::vector<uint8_t> now = game_memory(g);
        T_CHECK(now == mem);
        if (now != mem)
            for (size_t i = 0; i < now.size(); i++)
                if (now[i] != mem[i]) {
                    fprintf(stderr, "%s: memory differs first at %#llx\n", what,
                            (unsigned long long)(g->base + G_STORAGE + i));
                    break;
                }
    }
    printf("%s: %llu frames, %llu calls, %llu nested in callbacks, %llu late, %llu GPU addresses moved, %llu raw\n",
           what, (unsigned long long)frames, (unsigned long long)out->calls, (unsigned long long)out->nested_in_callback,
           (unsigned long long)out->nested_late, (unsigned long long)out->gpuaddr_moved, (unsigned long long)out->raw_calls);
}

int main(void) {
    const char *why = nullptr;
    if (!plat_win_init(&why)) {
        fprintf(stderr, "plat_win_init: %s\n", why);
        return 1;
    }
    char dir[600], pa[700], pb[700], out[700];
    snprintf(dir, sizeof dir, "%s/t_cap_roundtrip.%u", tmp_dir(), (unsigned)plat_thread_id());
    plat_file_mkdir_p(dir);
    snprintf(pa, sizeof pa, "%s/boot.cgcap", dir);
    snprintf(pb, sizeof pb, "%s/mid.cgcap", dir);
    snprintf(out, sizeof out, "%s/out", dir);
    plat_file_delete(pa), plat_file_delete(pb);

    Mock a;
    mock_init(&a, "record", 0x10000000000ull, 1000, 0x5555);
    mock_active = &a;
    CgCapRecHost host;
    memset(&host, 0, sizeof host);
    host.self = &a, host.cpu = mock_layout, host.call_style = CG_CAP_CALL_CTX, host.make_proc = host_make_proc;
    host.read_present = host_read_present, host.info = "title=mock\n", host.flush_gpu = test_flush_gpu;
    CgCapRecConfig cfg;
    memset(&cfg, 0, sizeof cfg);
    cfg.mem_mode = CG_CAP_MEM_DIRTY, cfg.verify = 1, cfg.arm_watch = 1, cfg.chunk_kb = 64;
    T_CHECK(cg_cap_rec_init(&host, &cfg));
    Game g;
    memset(&g, 0, sizeof g);
    game_reserve(&g);
    game_lookup(&g, 1);

    // 1. From the first call.
    T_CHECK(cg_cap_rec_start(pa, 3, 1));
    T_EQ_U64(cg_cap_rec_state(), CG_CAP_REC_CAPTURING);
    size_t from_a = a.log.size();
    game_boot(&g);
    for (int f = 0; f < 3; f++) game_frame(&g);
    T_EQ_U64(cg_cap_rec_state(), CG_CAP_REC_DONE);
    size_t to_a = a.log.size();
    std::vector<uint8_t> mem_a = game_memory(&g);
    CgCapRecStats rs;
    cg_cap_rec_stats(&rs);
    T_EQ_U64(rs.frames, 3);
    T_EQ_U64(rs.gpu_bytes, 300);
    T_EQ_U64(rs.gpu_resources, 3);
    T_EQ_U64(rs.gpu_res_bytes, (20u << 20) + 3005);
    T_CHECK(rs.pages_dedup >= 1);    // pages 100 and 101 hold the same bytes
    T_CHECK(rs.unknown_procs >= 3);  // nvnMockUnknownThing, once a frame
    T_EQ_U64(rs.pages_missed, 0);    // the armed watch saw every write the verification pass found
    printf("capture 1: %llu calls, %llu pages stored, %llu deduplicated, %llu zero, %llu bytes on disk (%llu raw)\n",
           (unsigned long long)rs.calls, (unsigned long long)rs.pages, (unsigned long long)rs.pages_dedup,
           (unsigned long long)rs.pages_zero, (unsigned long long)rs.bytes_file, (unsigned long long)rs.bytes_raw);

    // 2. Mid-game: requested before frame 5, it starts at that frame's present.
    for (int f = 3; f < 5; f++) game_frame(&g);
    T_CHECK(cg_cap_rec_start(pb, 3, 0));
    T_EQ_U64(cg_cap_rec_state(), CG_CAP_REC_PENDING);
    game_frame(&g);
    T_EQ_U64(cg_cap_rec_state(), CG_CAP_REC_CAPTURING);
    size_t from_b = a.log.size();
    for (int f = 6; f < 9; f++) game_frame(&g);
    T_EQ_U64(cg_cap_rec_state(), CG_CAP_REC_DONE);
    size_t to_b = a.log.size();
    std::vector<uint8_t> mem_b = game_memory(&g);
    cg_cap_rec_stats(&rs);
    T_CHECK(rs.journal_live > 0);
    T_CHECK(rs.pages <= 64);   // the snapshot's few non-zero pages, then a page or two a frame
    printf("capture 2: %llu calls, %llu pages stored, journal %llu live of %llu, %llu bytes on disk\n",
           (unsigned long long)rs.calls, (unsigned long long)rs.pages, (unsigned long long)rs.journal_live,
           (unsigned long long)rs.journal_entries, (unsigned long long)rs.bytes_file);
    T_EQ_U64(a.foreign, 0);

    CgCapReplayStats st;
    check_replay("replay 1", pa, &g, a.log, from_a, to_a, mem_a, nullptr, 0, 3, &st);
    T_CHECK(st.nested_in_callback > 0);   // the stand-in ran the game's AddCommandMemory inside the draw
    T_EQ_U64(st.nested_late, 0);
    T_CHECK(st.gpuaddr_moved > 0);        // the two instances' GPU addresses differ
    T_CHECK(st.wait_capped > 0);
    T_CHECK(st.raw_calls >= 3);
    // Mid-game: when a renderer runs out of command memory is its own business (the journal does not replay every
    // recording ever made), so the AddCommandMemory calls are left out of the comparison.
    check_replay("replay 2", pb, &g, a.log, from_b, to_b, mem_b, "nvnCommandBufferAddCommandMemory", 0, 3, &st);
    T_CHECK(st.gpuaddr_moved > 0);        // learnt from the journal's GetBufferAddress made at boot
    check_replay("replay 2 from its frame 1", pb, &g, a.log, from_b, to_b, mem_b, nullptr, 1, 2, &st);

    // 3. The driver and the tool.
    {
        Mock d;
        mock_init(&d, "mock", 0x30000000000ull, 9000, 0x7777);
        CgCapAdapter ad = mock_adapter(&d);
        game_wipe(&g);
        char *argv[] = {pa, (char *)"--out", out, (char *)"--tag", (char *)"drv"};
        T_EQ_U64(cg_cap_replay_main(5, argv, &ad), 0);
        char png[800], tsv[800];
        snprintf(png, sizeof png, "%s/drv-f0002.png", out);
        snprintf(tsv, sizeof tsv, "%s/drv-frames.tsv", out);
        T_CHECK(plat_file_exists(png));
        T_CHECK(plat_file_exists(tsv));
        char *v[] = {(char *)"verify", pb};
        T_EQ_U64(cg_cap_tool_main(2, v), 0);
        char *im[] = {(char *)"images", pb, out};
        T_EQ_U64(cg_cap_tool_main(3, im), 0);
        snprintf(png, sizeof png, "%s/capture-f0001.png", out);
        T_CHECK(plat_file_exists(png));
        char *in[] = {(char *)"info", pb};
        T_EQ_U64(cg_cap_tool_main(2, in), 0);
        plat_file_delete(png);
        for (int f = 0; f < 3; f++) {
            snprintf(png, sizeof png, "%s/drv-f%04d.png", out, f);
            plat_file_delete(png);
            snprintf(png, sizeof png, "%s/capture-f%04d.png", out, f);
            plat_file_delete(png);
        }
        plat_file_delete(tsv);
    }
    // A capture over an existing file is refused.
    T_CHECK(cg_cap_rec_start(pa, 1, 1) == 0);
    T_EQ_U64(cg_cap_rec_state(), CG_CAP_REC_FAILED);
    plat_file_delete(pa), plat_file_delete(pb);
    plat_fs_rmdir(out);
    plat_fs_rmdir(dir);
    return T_DONE();
}
