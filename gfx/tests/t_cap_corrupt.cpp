// SPDX-License-Identifier: GPL-3.0-or-later
// Damaged captures are refused cleanly: a capture made with the mock renderer (recorder in OWN mode with the window
// watch armed) is cut at many lengths and has bytes flipped at many places; every copy must either be refused (at
// open, or by an error from a frame) or, where the byte flipped is one no reader needs, replay exactly as the
// original. Salvage mode replays the whole frames before a cut. Never a crash, never a wrong frame passed as good.
#include "t_cap_mock.h"

namespace {

struct Outcome {
    int opened = 0, error = 0;
    uint64_t frames = 0, good = 0;   // frames replayed, and those whose image matched the capture's
};

Outcome replay(const char *path, Game *g, int salvage) {
    Outcome o;
    Mock b;
    mock_init(&b, "mock", 0x20000000000ull, 5000, 0x3333);
    CgCapAdapter ad = mock_adapter(&b);
    game_wipe(g);
    CgCapReplayConfig rc;
    memset(&rc, 0, sizeof rc);
    rc.path = path, rc.salvage = salvage;
    const char *why = nullptr;
    CgCapReplay *r = cg_cap_replay_open(&rc, &ad, &why);
    if (!r) return o;
    o.opened = 1;
    CgCapFrameStats st;
    int got;
    while ((got = cg_cap_replay_frame(r, &st)) > 0) {
        o.frames++;
        o.good += st.has_diff && !st.diff_pixels;
    }
    o.error = got < 0;
    cg_cap_replay_close(r);
    return o;
}

int write_file(const char *path, const std::vector<uint8_t> &d, size_t n) {
    plat_file_delete(path);
    return plat_file_write(path, d.data(), n);
}

}   // namespace

int main(void) {
    const char *why = nullptr;
    if (!plat_win_init(&why)) {
        fprintf(stderr, "plat_win_init: %s\n", why);
        return 1;
    }
    char dir[600], path[700], bad[700];
    snprintf(dir, sizeof dir, "%s/t_cap_corrupt.%u", tmp_dir(), (unsigned)plat_thread_id());
    plat_file_mkdir_p(dir);
    snprintf(path, sizeof path, "%s/good.cgcap", dir);
    snprintf(bad, sizeof bad, "%s/bad.cgcap", dir);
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
    cfg.mem_mode = CG_CAP_MEM_OWN, cfg.arm_watch = 1, cfg.chunk_kb = 16;   // small chunks: many to damage
    T_CHECK(cg_cap_rec_init(&host, &cfg));
    Game g;
    memset(&g, 0, sizeof g);
    game_reserve(&g);
    game_lookup(&g, 1);
    T_CHECK(cg_cap_rec_start(path, 3, 1));
    game_boot(&g);
    for (int f = 0; f < 3; f++) game_frame(&g);
    T_EQ_U64(cg_cap_rec_state(), CG_CAP_REC_DONE);

    uint64_t size = 0;
    uint8_t *raw = plat_file_read(path, &size);
    T_CHECK(raw && size > 1024);
    if (!raw) return T_DONE();
    std::vector<uint8_t> good(raw, raw + size);
    free(raw);

    Outcome ok = replay(path, &g, 0);
    T_CHECK(ok.opened && !ok.error);
    T_EQ_U64(ok.frames, 3);
    T_EQ_U64(ok.good, 3);

    // Cuts: refused unless salvaging; salvaged, only intact frames come out.
    int cuts = 0, refused = 0, salvaged_frames = 0;
    for (uint64_t cut = 0; cut < size; cut += cut < 128 ? 7 : size / 61 + 1) {
        T_CHECK(write_file(bad, good, (size_t)cut));
        Outcome s = replay(bad, &g, 0);
        cuts++;
        refused += !s.opened;
        T_CHECK(!s.opened);
        Outcome v = replay(bad, &g, 1);
        T_EQ_U64(v.good, v.frames);   // whatever came out is right
        T_CHECK(v.frames <= 3);
        salvaged_frames += (int)v.frames;
    }
    char *verify[] = {(char *)"verify", bad};
    T_CHECK(cg_cap_tool_main(2, verify) != 0);
    printf("cuts: %d lengths, %d refused, %d whole frames salvaged in all\n", cuts, refused, salvaged_frames);

    // Flips: refused, or (a byte no reader needs) identical.
    uint64_t seed = 0x2545f4914f6cdd1dull;
    int flips = 0, detected = 0, harmless = 0;
    for (int i = 0; i < 160; i++) {
        seed ^= seed << 13, seed ^= seed >> 7, seed ^= seed << 17;
        size_t at = (size_t)(seed % size);
        std::vector<uint8_t> d = good;
        d[at] ^= (uint8_t)(1u << (seed >> 61));
        T_CHECK(write_file(bad, d, d.size()));
        Outcome s = replay(bad, &g, 0);
        flips++;
        if (!s.opened || s.error) detected++;
        else if (s.frames == 3 && s.good == 3) harmless++;
        else fprintf(stderr, "flip at %zu: %llu frames, %llu right, no error\n", at, (unsigned long long)s.frames,
                     (unsigned long long)s.good);
    }
    T_EQ_U64(detected + harmless, flips);
    T_CHECK(detected > flips * 3 / 4);
    printf("flips: %d, %d refused, %d in bytes no reader needs\n", flips, detected, harmless);

    // Not captures at all.
    std::vector<uint8_t> junk(4096);
    for (size_t i = 0; i < junk.size(); i++) junk[i] = (uint8_t)(i * 151 + 7);
    T_CHECK(write_file(bad, junk, junk.size()));
    T_CHECK(!replay(bad, &g, 1).opened);
    T_CHECK(write_file(bad, junk, 0));
    T_CHECK(!replay(bad, &g, 1).opened);
    plat_file_delete(bad);
    T_CHECK(!replay(bad, &g, 1).opened);   // missing
    std::vector<uint8_t> v2 = good;
    v2[8] = 99;   // another format version
    T_CHECK(write_file(bad, v2, v2.size()));
    T_CHECK(!replay(bad, &g, 1).opened);

    plat_file_delete(bad);
    plat_file_delete(path);
    plat_fs_rmdir(dir);
    return T_DONE();
}
