// SPDX-License-Identifier: GPL-3.0-or-later
// The HD rumble waveform synthesizer (input/haptic_synth.h): silence, the bands' frequencies in the output (Goertzel),
// clamping, continuity at value changes, the stale fade, stereo separation, gain, the s16 layout and the lock-free
// hand-over under a concurrent writer.
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "input/haptic_synth.h"
#include "platform.h"
#include "t.h"

enum { RATE = 48000 };
static float buf[RATE * 2 * 2];   // 2 s of stereo

// Power of frequency f in n samples taken every `stride` floats (Goertzel), normalised so a full-scale sine reads ~1.
static double goertzel(const float *x, int n, int stride, double f) {
    double w = 2 * 3.14159265358979323846 * f / RATE, c = 2 * cos(w), s1 = 0, s2 = 0;
    for (int i = 0; i < n; i++) {
        double s0 = x[(size_t)i * stride] + c * s1 - s2;
        s2 = s1, s1 = s0;
    }
    double p = s1 * s1 + s2 * s2 - c * s1 * s2;
    return 4 * p / ((double)n * n);
}

static float peak(const float *x, int n, int stride) {
    float m = 0;
    for (int i = 0; i < n; i++) m = fmaxf(m, fabsf(x[(size_t)i * stride]));
    return m;
}

static int all_zero(const float *x, int n, int stride) {
    for (int i = 0; i < n; i++)
        if (x[(size_t)i * stride] != 0.0f) return 0;
    return 1;
}

static void set1(CioHapticSynth *s, float al, float fl, float ah, float fh, float bl, float gl, float bh, float gh) {
    const float v[2][4] = {{al, fl, ah, fh}, {bl, gl, bh, gh}};
    cio_hsynth_set(s, v);
}

// The writer of the hand-over test: every value has all eight floats equal to its sequence number.
static volatile int32_t g_done;
static void writer(void *arg) {
    CioHapticSynth *s = (CioHapticSynth *)arg;
    for (int i = 1; i <= 200000; i++) {
        float v[2][4];
        for (int k = 0; k < 8; k++) v[k / 4][k % 4] = (float)i;
        cio_hsynth_set(s, (const float(*)[4])v);
    }
    __atomic_store_n(&g_done, 1, __ATOMIC_RELEASE);
}

static uint32_t lcg_state = 12345;
static float rnd(void) {   // 0..1
    lcg_state = lcg_state * 1664525u + 1013904223u;
    return (float)(lcg_state >> 8) / 16777216.0f;
}

int main(void) {
    static CioHapticSynth s;

    // silence: before any value, and for zero amplitudes, exact zeros
    cio_hsynth_init(&s, RATE, 0);
    T_CHECK(s.ramp_frames == 240);
    T_CHECK(cio_hsynth_render(&s, buf, 4800, 2, 0, 1) == 0 && all_zero(buf, 9600, 1) && cio_hsynth_silent(&s));
    set1(&s, 0, 160, 0, 320, 0, 160, 0, 320);
    T_CHECK(cio_hsynth_render(&s, buf, 4800, 2, 0, 1) == 0 && all_zero(buf, 9600, 1) && cio_hsynth_silent(&s));

    // one band: 160 Hz dominates (after the first ramp), 320 Hz and 250 Hz are absent. (Half-second windows: the
    // stale fade is off until its own check.)
    cio_hsynth_init(&s, RATE, 0);
    cio_hsynth_set_stale_ms(&s, 0);
    set1(&s, 0.5f, 160, 0, 320, 0.5f, 160, 0, 320);
    T_CHECK(cio_hsynth_render(&s, buf, 24480, 2, 0, 1) == 1);
    const float *x = buf + 480 * 2;   // skip 10 ms
    double p160 = goertzel(x, 24000, 2, 160), p320 = goertzel(x, 24000, 2, 320), p250 = goertzel(x, 24000, 2, 250);
    T_CHECK(fabs(p160 - 0.25) < 0.02 && p320 < 1e-4 && p250 < 1e-4);
    T_CHECK(fabsf(peak(x, 24000, 2) - 0.5f) < 0.01f);
    // both bands: both present at their amplitudes, nothing between
    set1(&s, 0.4f, 160, 0.4f, 320, 0.4f, 160, 0.4f, 320);
    cio_hsynth_render(&s, buf, 24480, 2, 0, 1);
    p160 = goertzel(x, 24000, 2, 160), p320 = goertzel(x, 24000, 2, 320), p250 = goertzel(x, 24000, 2, 240);
    T_CHECK(fabs(p160 - 0.16) < 0.02 && fabs(p320 - 0.16) < 0.02 && p250 < 1e-3);

    // clamping: 10 Hz low plays at 40.875 Hz, 5 kHz high at 1252 Hz; amplitudes over 1 are capped, NaN is silence
    cio_hsynth_init(&s, RATE, 0);
    cio_hsynth_set_stale_ms(&s, 0);
    set1(&s, 0.5f, 10, 0, 320, 0, 160, 0.5f, 5000);
    cio_hsynth_render(&s, buf, 24480, 2, 0, 1);
    T_CHECK(goertzel(x, 24000, 2, 40.875) > 0.2 && goertzel(x, 24000, 2, 10) < 1e-3 && goertzel(x, 24000, 2, 60) < 1e-3);
    T_CHECK(goertzel(x + 1, 24000, 2, 1252) > 0.2 && goertzel(x + 1, 24000, 2, 1000) < 1e-3);
    set1(&s, 5, 160, 5, 320, NAN, NAN, -1, 320);
    cio_hsynth_render(&s, buf, 24480, 2, 0, 1);
    T_CHECK(peak(x, 24000, 2) <= 1.0f && peak(x, 24000, 2) > 0.8f && all_zero(x + 1, 24000, 2));
    // capped at 1 together: two bands at 1 each play at 0.5 each
    T_CHECK(fabs(goertzel(x, 24000, 2, 160) - 0.25) < 0.03 && fabs(goertzel(x, 24000, 2, 320) - 0.25) < 0.03);

    // continuity: 400 random values 5 ms apart in the low band up to 200 Hz. The largest step between samples stays
    // under the sine's own slope plus one ramp step (2 pi 200 / 48000 + 1 / 240 = 0.030); a phase reset or an
    // unramped amplitude would jump by up to 1.
    cio_hsynth_init(&s, RATE, 0);
    float prev[2] = {0, 0}, worst = 0;
    for (int i = 0; i < 400; i++) {
        float a = rnd(), f = 40.875f + rnd() * 160, b = rnd(), g = 40.875f + rnd() * 160;
        if (i % 37 == 0) a = 0;   // some full stops and starts
        set1(&s, a, f, 0, 320, b, g, 0, 320);
        cio_hsynth_render(&s, buf, 240, 2, 0, 1);
        for (int k = 0; k < 480; k++) {
            float d = fabsf(buf[k] - prev[k & 1]);
            worst = fmaxf(worst, d);
            prev[k & 1] = buf[k];
        }
    }
    T_CHECK(worst < 0.031f);
    // both bands, the whole range, amplitudes summing to 1: under 2 pi 1252 / 48000 + 1 / 240 = 0.168
    worst = 0;
    for (int i = 0; i < 400; i++) {
        float a = rnd(), f = 40.875f + rnd() * 585, h = 81.75f + rnd() * 1170;
        set1(&s, a, f, 1 - a, h, 1 - a, f, a, h);
        cio_hsynth_render(&s, buf, 240, 2, 0, 1);
        for (int k = 0; k < 480; k++) {
            worst = fmaxf(worst, fabsf(buf[k] - prev[k & 1]));
            prev[k & 1] = buf[k];
        }
    }
    T_CHECK(worst < 0.17f);
    // a frequency step at constant amplitude: the phase goes on (no jump), the new frequency is there after the ramp
    cio_hsynth_init(&s, RATE, 0);
    cio_hsynth_set_stale_ms(&s, 0);
    set1(&s, 0.8f, 100, 0, 320, 0, 160, 0, 320);
    cio_hsynth_render(&s, buf, 1000, 2, 0, 1);
    float last = buf[999 * 2];
    set1(&s, 0.8f, 400, 0, 320, 0, 160, 0, 320);
    cio_hsynth_render(&s, buf, 24480, 2, 0, 1);
    T_CHECK(fabsf(buf[0] - last) < 2 * 3.1416f * 400 / RATE * 0.8f + 1e-3f);
    T_CHECK(goertzel(x, 24000, 2, 400) > 0.5 && goertzel(x, 24000, 2, 100) < 1e-3);

    // stale: no new value for 250 ms fades out (still on at 200 ms, exact zeros after the fade)
    cio_hsynth_init(&s, RATE, 0);
    set1(&s, 0.5f, 160, 0, 320, 0.5f, 160, 0, 320);
    cio_hsynth_render(&s, buf, 9600, 2, 0, 1);   // 200 ms
    T_CHECK(peak(buf + 9000 * 2, 600, 2) > 0.45f && !cio_hsynth_silent(&s));
    cio_hsynth_render(&s, buf, 9600, 2, 0, 1);   // to 400 ms
    T_CHECK(all_zero(buf + 4800 * 2, 4800 * 2, 1) && cio_hsynth_silent(&s));
    // the fade itself is smooth: from 250 ms over 20 ms, no step above the slope bound
    worst = 0;
    for (int k = 2400 * 2; k < 3600 * 2; k += 2) worst = fmaxf(worst, fabsf(buf[k] - buf[k - 2]));
    T_CHECK(worst < 0.03f);
    set1(&s, 0.5f, 160, 0, 320, 0.5f, 160, 0, 320);   // a new value plays again
    T_CHECK(cio_hsynth_render(&s, buf, 2400, 2, 0, 1) == 1);
    cio_hsynth_set_stale_ms(&s, 0);                    // never stale
    cio_hsynth_render(&s, buf, RATE, 2, 0, 1);
    T_CHECK(peak(buf + (RATE - 600) * 2, 600, 2) > 0.45f);

    // stereo separation: left only leaves the right exactly zero, and the other way round
    cio_hsynth_init(&s, RATE, 0);
    set1(&s, 0.6f, 160, 0.3f, 320, 0, 160, 0, 320);
    cio_hsynth_render(&s, buf, 4800, 2, 0, 1);
    T_CHECK(peak(buf, 4800, 2) > 0.5f && all_zero(buf + 1, 4800, 2));
    set1(&s, 0, 160, 0, 320, 0.6f, 160, 0.3f, 320);
    cio_hsynth_render(&s, buf, 4800, 2, 0, 1);
    T_CHECK(all_zero(buf + 480 * 2, 4320, 2) && peak(buf + 1, 4800, 2) > 0.5f);

    // gain halves the output
    cio_hsynth_init(&s, RATE, 0);
    cio_hsynth_set_gain(&s, 0.5f);
    set1(&s, 0.8f, 160, 0, 320, 0, 160, 0, 320);
    cio_hsynth_render(&s, buf, 4800, 2, 0, 1);
    T_CHECK(fabsf(peak(buf + 480 * 2, 4320, 2) - 0.4f) < 0.01f);

    // s16 into channels 3/4 of four (the DualSense's USB layout): channels 1/2 untouched
    static int16_t pcm[4800 * 4];
    for (int i = 0; i < 4800 * 4; i++) pcm[i] = 0x1234;
    cio_hsynth_init(&s, RATE, 0);
    set1(&s, 0.5f, 160, 0, 320, 0, 160, 0.25f, 320);
    T_CHECK(cio_hsynth_render_s16(&s, pcm, 4800, 4, 2, 3) == 1);
    int untouched = 1, lmax = 0, rmax = 0;
    for (int i = 0; i < 4800; i++) {
        untouched &= pcm[i * 4] == 0x1234 && pcm[i * 4 + 1] == 0x1234;
        lmax = abs(pcm[i * 4 + 2]) > lmax ? abs(pcm[i * 4 + 2]) : lmax;
        rmax = abs(pcm[i * 4 + 3]) > rmax ? abs(pcm[i * 4 + 3]) : rmax;
    }
    T_CHECK(untouched && abs(lmax - 16384) < 200 && abs(rmax - 8192) < 200);

    // hand-over: a concurrent writer; every value taken is whole (all eight floats alike) and never older than one
    // taken before
    cio_hsynth_init(&s, RATE, 0);
    PlatThread *t = plat_thread_new(writer, &s, "t-hsynth");
    T_CHECK(t != NULL);
    int torn = 0, backwards = 0, takes = 0;
    float seen = 0;
    while (t) {
        int done = __atomic_load_n(&g_done, __ATOMIC_ACQUIRE);
        float v[2][4];
        if (cio_hsynth_take(&s, v)) {
            takes++;
            for (int k = 1; k < 8; k++) torn |= v[k / 4][k % 4] != v[0][0];
            backwards |= v[0][0] < seen;
            seen = v[0][0];
        }
        if (done && !(__atomic_load_n(&s.mid, __ATOMIC_ACQUIRE) & 4)) break;
    }
    if (t) plat_thread_join(t);
    T_CHECK(!torn && !backwards && takes > 0 && seen == 200000.0f && s.sets == 200000);
    return T_DONE();
}
