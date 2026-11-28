// SPDX-License-Identifier: GPL-3.0-or-later
// What the capture costs: a call through the recorder's thunk (armed, outside a capture: the price of keeping the
// option to capture; and capturing), the page hash and the codec over memory-like data, a sync over 256 MiB in
// hashing mode. Numbers for gfx/cap/README.md; run with `tools/build.py --lib gfx --bench`.
#include "t_cap_mock.h"

namespace {

double ns_per(uint64_t t0, uint64_t n) { return (double)(plat_now_ns() - t0) / (double)n; }

}   // namespace

int main(void) {
    const char *why = nullptr;
    if (!plat_win_init(&why)) {
        fprintf(stderr, "plat_win_init: %s\n", why);
        return 1;
    }
    // The page hash and the codec.
    const size_t N = 64u << 20;
    std::vector<uint8_t> buf(N), z(cap_lz_bound(N)), back(N);
    uint64_t s = 1;
    for (size_t i = 0; i < N; i += 8) {   // half random, half structured: like vertex and texture data
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        uint64_t v = (i / 4096) % 2 ? s : (i * 0x01000193ull) & 0x00ff00ff00ff00ffull;
        memcpy(&buf[i], &v, 8);
    }
    uint64_t t0 = plat_now_ns();
    CapHash acc = {0, 0};
    for (size_t i = 0; i < N; i += 4096) acc.a ^= cap_hash_page(&buf[i]).a;
    double hash_s = (double)(plat_now_ns() - t0) / 1e9;
    t0 = plat_now_ns();
    size_t zn = 0;
    for (size_t i = 0; i < N; i += 4u << 20) zn += cap_lz_compress(&buf[i], 4u << 20, z.data(), z.size());
    double comp_s = (double)(plat_now_ns() - t0) / 1e9;
    size_t z1 = cap_lz_compress(buf.data(), 4u << 20, z.data(), z.size());
    t0 = plat_now_ns();
    for (int k = 0; k < 16; k++) cap_lz_decompress(z.data(), z1, back.data(), 4u << 20);
    double dec_s = (double)(plat_now_ns() - t0) / 1e9;
    printf("b_cap: page hash %.2f GB/s, LZ4 compress %.0f MB/s to %.1f%%, decompress %.0f MB/s (%llx)\n",
           N / hash_s / 1e9, N / comp_s / 1e6, 100.0 * (double)zn / (double)N, 16.0 * (4u << 20) / dec_s / 1e6,
           (unsigned long long)acc.a);

    // Calls through the thunk.
    char dir[600], path[700];
    snprintf(dir, sizeof dir, "%s/b_cap.%u", tmp_dir(), (unsigned)plat_thread_id());
    plat_file_mkdir_p(dir);
    snprintf(path, sizeof path, "%s/bench.cgcap", dir);
    plat_file_delete(path);
    Mock a;
    mock_init(&a, "record", 0x10000000000ull, 1000, 0x5555);
    mock_active = &a;
    CgCapRecHost host;
    memset(&host, 0, sizeof host);
    host.self = &a, host.cpu = mock_layout, host.call_style = CG_CAP_CALL_CTX, host.make_proc = host_make_proc;
    CgCapRecConfig cfg;
    memset(&cfg, 0, sizeof cfg);
    cfg.mem_mode = CG_CAP_MEM_HASH;
    Game g;
    memset(&g, 0, sizeof g);
    game_reserve(&g);
    game_lookup(&g, 0);
    game_boot(&g);
    const uint64_t CALLS = 200000;
    auto draws = [&](uint64_t n) {
        game_call(&g, P_CMD_BEGIN, g.cmd2);
        for (uint64_t i = 0; i < n; i++) game_call(&g, P_CMD_LINEWIDTH, g.cmd2, 0, 0, 0, 0, 1.0f);
        game_call(&g, P_CMD_END, g.cmd2);
    };
    a.log.reserve(CALLS * 8);
    t0 = plat_now_ns();
    draws(CALLS);
    double direct = ns_per(t0, CALLS);
    T_CHECK(cg_cap_rec_init(&host, &cfg));
    game_lookup(&g, 1);
    t0 = plat_now_ns();
    draws(CALLS);
    double armed = ns_per(t0, CALLS);
    T_CHECK(cg_cap_rec_start(path, 0, 1));
    t0 = plat_now_ns();
    draws(CALLS);
    double capturing = ns_per(t0, CALLS);
    t0 = plat_now_ns();
    game_call(&g, P_Q_SUBMIT, g.queue, 0, g.stack);   // a sync point: every committed page hashed
    double sync_ms = (double)(plat_now_ns() - t0) / 1e6;
    cg_cap_rec_stop();
    CgCapRecStats rs;
    cg_cap_rec_stats(&rs);
    printf("b_cap: a command buffer call: %.0f ns direct, %.0f ns armed (journal), %.0f ns capturing; "
           "a hashing sync over %llu MiB committed: %.1f ms; %llu bytes for %llu calls\n",
           direct, armed, capturing, (unsigned long long)(G_SIZE >> 20), sync_ms, (unsigned long long)rs.bytes_file,
           (unsigned long long)rs.calls);
    plat_file_delete(path);
    plat_fs_rmdir(dir);
    return T_DONE();
}
