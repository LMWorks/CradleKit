// SPDX-License-Identifier: GPL-3.0-or-later
// What platform.h gives without an OS backend: the atomics, PlatScale, plat_last_sep, the FP control register and the
// link-time PlatConfig. common.c's functions are not called here: they take the backend's locks and thread ids, so a
// test of them links only once a backend exists.
#include <string.h>

#include "platform.h"
#include "t.h"

static void atomics(void) {
    volatile int32_t a = 5;
    T_CHECK(plat_inc32(&a) == 6);                 // new value
    T_CHECK(plat_dec32(&a) == 5);
    T_CHECK(plat_add32(&a, 10) == 15);
    T_CHECK(plat_xadd32(&a, 1) == 15 && a == 16);   // previous value
    T_CHECK(plat_xchg32(&a, -3) == 16 && a == -3);
    T_CHECK(plat_cas32(&a, 7, -3) == -3 && a == 7);   // matched: previous, swapped
    T_CHECK(plat_cas32(&a, 9, 0) == 7 && a == 7);     // no match: current, unchanged
    T_CHECK(plat_inc32(&a) == 8);

    volatile int64_t b = INT64_C(1) << 40;
    T_CHECK(plat_inc64(&b) == (INT64_C(1) << 40) + 1);
    T_CHECK(plat_dec64(&b) == INT64_C(1) << 40);
    T_CHECK(plat_add64(&b, -(INT64_C(1) << 40)) == 0);
    T_CHECK(plat_xadd64(&b, 3) == 0 && b == 3);
    T_CHECK(plat_xchg64(&b, INT64_MIN) == 3 && b == INT64_MIN);
    T_CHECK(plat_or64(&b, 1) == INT64_MIN && b == (INT64_MIN | 1));
    T_CHECK(plat_cas64(&b, 0, INT64_MIN | 1) == (INT64_MIN | 1) && b == 0);
    T_CHECK(plat_cas64(&b, 5, 1) == 0 && b == 0);

    int x, y;
    void *volatile p = &x;
    T_CHECK(plat_xchgp(&p, &y) == &x && p == &y);
    T_CHECK(plat_casp(&p, NULL, &x) == &y && p == &y);
    T_CHECK(plat_casp(&p, NULL, &y) == &y && p == NULL);
}

// plat_scaled is at most one below the exact quotient while t * (num % den) / den fits 64 bits.
static void scale_one(uint64_t num, uint64_t den, uint64_t t) {
    uint64_t exact = (uint64_t)((unsigned __int128)t * num / den);
    uint64_t got = plat_scaled(plat_scale(num, den), t);
    T_CHECK(got == exact || got + 1 == exact);
}

static void scale(void) {
    // The runtimes' uses: a 19.2 MHz guest counter from ns, ns from a QPC at 10 MHz, from a 24 MHz Apple timer.
    const uint64_t pairs[][2] = {{19200000, 1000000000}, {1000000000, 10000000}, {1000000000, 24000000},
                                 {125, 3}, {1, 1}, {1000000007, 999999937}};
    const uint64_t ts[] = {0, 1, 999, 1000000000ull, 3600ull * 1000000000ull, 1ull << 40, 123456789012345ull};
    for (size_t i = 0; i < sizeof pairs / sizeof *pairs; i++)
        for (size_t j = 0; j < sizeof ts / sizeof *ts; j++) scale_one(pairs[i][0], pairs[i][1], ts[j]);
    T_EQ_U64(plat_scaled(plat_scale(1000000000, 10000000), 7), 700);   // a whole ratio is exact
    // Monotonic in t across a stretch where the fraction carries.
    PlatScale s = plat_scale(19200000, 1000000000);
    uint64_t prev = 0;
    int mono = 1;
    for (uint64_t t = 0; t < 200000; t += 7) {
        uint64_t v = plat_scaled(s, t);
        mono &= v >= prev;
        prev = v;
    }
    T_CHECK(mono);
}

static void last_sep(void) {
    T_CHECK(plat_last_sep("name") == NULL);
    T_CHECK(plat_last_sep("") == NULL);
    const char *p = "a/b\\c/d.txt";
    T_CHECK(plat_last_sep(p) == p + 5);
    const char *w = "C:\\dir\\file";
    T_CHECK(plat_last_sep(w) == w + 6);
}

static void fp(void) {
    // The control register round-trips a rounding mode change, and is restored.
    uint32_t old = plat_fp_get();
    plat_fp_set((old & ~PLAT_FP_RC_MASK) | (PLAT_FP_RC_MASK & (PLAT_FP_RC_MASK >> 1)));
    T_CHECK((plat_fp_get() & PLAT_FP_RC_MASK) == (PLAT_FP_RC_MASK & (PLAT_FP_RC_MASK >> 1)));
    plat_fp_set(old);
    T_EQ_U64(plat_fp_get(), old);
}

static void config(void) {
    T_CHECK(plat_config.env_prefix && !strcmp(plat_config.env_prefix, "CRADLEKIT_TEST_"));
    T_CHECK(plat_config.app_name && plat_config.exe_name && plat_config.ps5_data_dir);
    T_CHECK(plat_config.game_module == NULL);
}

int main(void) {
    atomics();
    scale();
    last_sep();
    fp();
    config();
    plat_pause();
    (void)plat_cycles();
    return T_DONE();
}
