// SPDX-License-Identifier: GPL-3.0-or-later
// The audio effects against reference outputs: the delay, the standard reverb, the compressor and the 3D reverb fed a
// fixed signal in 240-frame blocks. The references are the runtimes' own code (DKB Recomp @ 465a0f1 and Orbitals @
// c7036a4 runtime audio_effects.c / audio_reverb.c) compiled alone on an M4: the default ring is Orbitals' (one ring
// length), audio_effect_reference_delay = 1 DKB Recomp's reference DelayLine timing.
#include <math.h>
#include <string.h>

#include "audio/audio_effects.h"
#include "audio/audio_reverb.h"
#include "t.h"

#define FRAMES 4800
#define BLOCK 240
static float in[6][FRAMES], out[6][FRAMES];

typedef struct { const char *name; double sum, s100, s1000, last; } Ref;
static const Ref ref_dkb[] = {
    {"delay", 1737.14667, 0.0355512835, -0.101840533, 0.230735093},
    {"reverb", 2596.74037, 0.0399951935, -0.126368776, 0.271775365},
    {"compressor", 2526.72533, 0.0752084032, -0.207929611, 0.276820898},
};
static const Ref ref_orb[] = {
    {"delay", 1764.84854, 0.0355512835, -0.101840533, 0.243427932},
    {"reverb", 2601.4662, 0.0399951935, -0.126368776, 0.3604137},
    {"compressor", 2526.72533, 0.0752084032, -0.207929611, 0.276820898},
    {"reverb3d", 1523.7388, 0.0364045128, -0.104284704, 0.222327262},
};

static void make_signal(void) {
    unsigned s = 12345;
    for (int c = 0; c < 2; c++)
        for (int k = 0; k < FRAMES; k++) {
            s = s * 1103515245u + 12345u;
            in[c][k] = (float)(0.4 * sin(k * (0.031 + 0.007 * c)) + ((int)(s >> 16 & 0x7fff) - 16384) / 163840.0);
        }
}

static void check(const Ref *r) {
    double sum = 0;
    for (int c = 0; c < 2; c++)
        for (int k = 0; k < FRAMES; k++) sum += fabs(out[c][k]);
    int ok = fabs(sum - r->sum) <= r->sum * 2e-5 && fabs(out[0][100] - r->s100) < 2e-5 && fabs(out[0][1000] - r->s1000) < 2e-5 &&
             fabs(out[1][4321] - r->last) < 2e-5;
    if (!ok) fprintf(stderr, "%s: sum %.9g (want %.9g), %.9g %.9g %.9g\n", r->name, sum, r->sum, out[0][100], out[0][1000], out[1][4321]);
    T_CHECK(ok);
}

static void run_dsp(AudioEffectDsp *d) {
    memset(out, 0, sizeof out);
    for (int b = 0; b < FRAMES; b += BLOCK) {
        float *i6[6], *o6[6];
        for (int c = 0; c < 6; c++) i6[c] = in[c] + b, o6[c] = out[c] + b;
        audio_effect_process(d, i6, o6, BLOCK);
    }
}

static void effects(const Ref *refs) {
    AudrenDelayParam dp;
    memset(&dp, 0, sizeof dp);
    dp.channel_max = dp.channels = 2, dp.delay_max = 100, dp.delay = 37, dp.sample_rate = (48u << 14) * 1000u;
    dp.in_gain = 16384, dp.feedback = 8000, dp.out_gain = 12000, dp.dry_gain = 8000, dp.spread = 4000, dp.lowpass = 9000;
    dp.status = 1;
    for (int c = 0; c < 6; c++) dp.input[c] = dp.output[c] = (uint8_t)c;
    AudioEffectDsp *d = audio_effect_create(3, &dp, 11);
    run_dsp(d);
    check(&refs[0]);
    audio_effect_free(d);
    AudrenReverbParam rp;
    memset(&rp, 0, sizeof rp);
    rp.channel_max = rp.channels = 2, rp.sample_rate = 48 << 14, rp.early_mode = 1, rp.early_gain = 12000;
    rp.pre_delay = 16384 * 5, rp.late_mode = 1, rp.late_gain = 14000, rp.decay = 16384 * 2, rp.hf_decay = 12000;
    rp.coloration = 4000, rp.reverb_gain = 10000, rp.out_gain = 16384, rp.dry_gain = 9000, rp.status = 1;
    d = audio_effect_create(4, &rp, 11);
    run_dsp(d);
    check(&refs[1]);
    audio_effect_free(d);
    AudrenCompressorParam cp;
    memset(&cp, 0, sizeof cp);
    cp.channel_max = cp.channels = 2, cp.sample_rate = 48000, cp.threshold = -12, cp.ratio = 4, cp.input_gain = 0.05f;
    cp.attack = 0.1f, cp.release = 0.01f, cp.output_gain = 0, cp.status = 1, cp.makeup = 1;
    d = audio_effect_create(9, &cp, 11);
    run_dsp(d);
    check(&refs[2]);
    audio_effect_free(d);
}

int main(void) {
    make_signal();
    audio_effect_reference_delay = 0;
    effects(ref_orb);
    audio_effect_reference_delay = 1;
    effects(ref_dkb);
    Reverb3dParam p3;
    memset(&p3, 0, sizeof p3);
    p3.channel_max = p3.channels = 2, p3.sample_rate = 48000, p3.room_hf = -500, p3.hf_reference = 5000;
    p3.decay_time = 1.5f, p3.hf_decay_ratio = 0.8f, p3.room_gain = -1000, p3.reflections_gain = -800;
    p3.reverb_gain = -600, p3.diffusion = 80, p3.reflection_delay = 0.02f, p3.reverb_delay = 0.04f, p3.density = 70;
    p3.dry_gain = 0.5f, p3.status = 1;
    for (int c = 0; c < 6; c++) p3.input[c] = p3.output[c] = (uint8_t)c;
    Reverb3d *r = audio_reverb_create(&p3);
    memset(out, 0, sizeof out);
    for (int b = 0; b < FRAMES; b += BLOCK) {
        float *i6[6], *o6[6];
        for (int c = 0; c < 6; c++) i6[c] = in[c] + b, o6[c] = out[c] + b;
        audio_reverb_process(r, i6, o6, BLOCK);
    }
    check(&ref_orb[3]);
    audio_reverb_free(r);
    return T_DONE();
}
