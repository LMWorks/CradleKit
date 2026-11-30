// SPDX-License-Identifier: GPL-3.0-or-later
// Unit tests for include/linux_pressure.h (pure C, runs on every host).
#include "linux_pressure.h"
#include "t.h"

static void test_parse_meminfo(void) {
    uint64_t avail = 1, swap_free = 1, total = 1;
    int has_swap = -1;

    const char *normal =
        "MemTotal:       16384000 kB\n"
        "MemFree:         2000000 kB\n"
        "MemAvailable:    4096000 kB\n"
        "SwapTotal:       8192000 kB\n"
        "SwapFree:        4096000 kB\n";
    T_CHECK(lp_parse_meminfo(normal, &avail, &swap_free, &total, &has_swap) == 1);
    T_EQ_U64(avail, 4096000ull << 10);
    T_EQ_U64(swap_free, 4096000ull << 10);
    T_EQ_U64(total, 16384000ull << 10);
    T_CHECK(has_swap == 1);

    const char *no_swap =
        "MemTotal:       16384000 kB\n"
        "MemAvailable:    1024000 kB\n"
        "SwapTotal:             0 kB\n"
        "SwapFree:              0 kB\n";
    T_CHECK(lp_parse_meminfo(no_swap, &avail, &swap_free, &total, &has_swap) == 1);
    T_EQ_U64(avail, 1024000ull << 10);
    T_EQ_U64(swap_free, 0);
    T_CHECK(has_swap == 0);

    // Missing SwapTotal line defaults has_swap = 1 (stricter commit check).
    const char *no_swap_line = "MemAvailable: 512000 kB\n";
    T_CHECK(lp_parse_meminfo(no_swap_line, &avail, &swap_free, NULL, &has_swap) == 1);
    T_EQ_U64(avail, 512000ull << 10);
    T_CHECK(has_swap == 1);

    // Missing MemAvailable returns 0.
    const char *old_kernel = "MemTotal: 16384000 kB\nMemFree: 1000000 kB\n";
    T_CHECK(lp_parse_meminfo(old_kernel, &avail, &swap_free, &total, &has_swap) == 0);
    T_EQ_U64(avail, 0);
}

static void test_reserve_bytes(void) {
    T_EQ_U64(lp_reserve_bytes(NULL, 1536), 1536ull << 20);
    T_EQ_U64(lp_reserve_bytes("", 1536), 1536ull << 20);
    T_EQ_U64(lp_reserve_bytes("0", 1536), 0);
    T_EQ_U64(lp_reserve_bytes("1024", 1536), 1024ull << 20);
    T_EQ_U64(lp_reserve_bytes("-10", 1536), 1536ull << 20);
    T_EQ_U64(lp_reserve_bytes("abc", 1536), 1536ull << 20);
    T_EQ_U64(lp_reserve_bytes("1024m", 1536), 1536ull << 20);
    // Overflow guard: values above (UINT64_MAX >> 20) MiB must fall back to default.
    T_EQ_U64(lp_reserve_bytes("99999999999999999999", 1536), 1536ull << 20);
    T_EQ_U64(lp_reserve_bytes("17592186044416", 1536), 1536ull << 20); // (UINT64_MAX >> 20) + 1
    T_EQ_U64(lp_reserve_bytes("17592186044415", 1536), (UINT64_MAX >> 20) << 20);
}

static void test_shortfall_and_uma(void) {
    uint64_t a_res = 1536ull << 20;
    uint64_t c_res = 2560ull << 20;

    // Above both reserves.
    T_EQ_U64(lp_shortfall(2000ull << 20, 2000ull << 20, a_res, c_res, 1), 0);
    // Physical shortfall dominates.
    T_EQ_U64(lp_shortfall(1000ull << 20, 4000ull << 20, a_res, c_res, 1), 536ull << 20);
    // Commit shortfall dominates when swap is configured.
    T_EQ_U64(lp_shortfall(1600ull << 20, 200ull << 20, a_res, c_res, 1), 760ull << 20);
    // Commit shortfall ignored when has_swap == 0.
    T_EQ_U64(lp_shortfall(1600ull << 20, 200ull << 20, a_res, c_res, 0), 0);
    // Overflow safety when avail + swap_free wraps UINT64_MAX.
    T_EQ_U64(lp_shortfall(UINT64_MAX - 10, 100, a_res, c_res, 1), 0);

    // UMA budget cap.
    T_EQ_U64(lp_uma_budget(2000ull << 20, 8000ull << 20, 1000ull << 20, 0), 8000ull << 20);
    T_EQ_U64(lp_uma_budget(2000ull << 20, 8000ull << 20, 3000ull << 20, 2560ull << 20), 2440ull << 20);
    T_EQ_U64(lp_uma_budget(2000ull << 20, 8000ull << 20, 1000ull << 20, 2560ull << 20), 2000ull << 20);
    // Overflow safety in used + room.
    T_EQ_U64(lp_uma_budget(UINT64_MAX - 10, 8000ull << 20, 4000ull << 20, 1000ull << 20), 8000ull << 20);
}

static void test_episode_and_sample(void) {
    LpEpisode ep = {0};

    // No pressure -> no trigger.
    T_CHECK(lp_episode_step(&ep, 0, 1000) == 0);
    T_CHECK(ep.active == 0);

    // First shortfall triggers immediately.
    T_CHECK(lp_episode_step(&ep, 100ull << 20, 2000) == 1);
    T_CHECK(ep.active == 1);
    T_EQ_U64(ep.deepest, 100ull << 20);

    // Gradual creep under LP_CLEAR_MARGIN (256 MiB) must NOT raise deepest until a trigger fires,
    // so cumulative growth >= 256 MiB past the last triggered deepest WILL fire.
    T_CHECK(lp_episode_step(&ep, 200ull << 20, 3000) == 0);
    T_EQ_U64(ep.deepest, 100ull << 20);
    T_CHECK(lp_episode_step(&ep, 300ull << 20, 4000) == 0);
    T_EQ_U64(ep.deepest, 100ull << 20);
    // Now at 356 MiB (100 + 256 MiB): must fire and update deepest.
    T_CHECK(lp_episode_step(&ep, 356ull << 20, 5000) == 1);
    T_EQ_U64(ep.deepest, 356ull << 20);

    // Steady shortfall retries after LP_RETRY_MS.
    T_CHECK(lp_episode_step(&ep, 356ull << 20, 5000 + LP_RETRY_MS - 1) == 0);
    T_CHECK(lp_episode_step(&ep, 356ull << 20, 5000 + LP_RETRY_MS) == 1);

    // Recovery resets the episode.
    T_CHECK(lp_episode_step(&ep, 0, 40000) == 0);
    T_CHECK(ep.active == 0);
    T_EQ_U64(ep.deepest, 0);

    // Sample cadence.
    uint64_t next_ms = 0;
    T_CHECK(lp_sample_due(500, &next_ms) == 1);
    T_EQ_U64(next_ms, 500 + LP_SAMPLE_MS);
    T_CHECK(lp_sample_due(500 + LP_SAMPLE_MS - 1, &next_ms) == 0);
    T_CHECK(lp_sample_due(500 + LP_SAMPLE_MS, &next_ms) == 1);
    T_EQ_U64(next_ms, 500 + 2 * LP_SAMPLE_MS);
}

int main(void) {
    test_parse_meminfo();
    test_reserve_bytes();
    test_shortfall_and_uma();
    test_episode_and_sample();
    return T_DONE();
}
