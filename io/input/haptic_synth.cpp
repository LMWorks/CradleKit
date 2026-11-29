// SPDX-License-Identifier: GPL-3.0-or-later
// Switch HD rumble rendered as a two-actuator waveform (haptic_synth.h).
#include "input/haptic_synth.h"

#include <math.h>
#include <string.h>

namespace {

const double TAU = 6.283185307179586476925;

float clampf(float x, float lo, float hi) { return x > lo ? (x < hi ? x : hi) : lo; }   // NaN -> lo

float bits_float(int32_t b) {
    float f;
    memcpy(&f, &b, sizeof f);
    return f;
}

int32_t float_bits(float f) {
    int32_t b;
    memcpy(&b, &f, sizeof b);
    return b;
}

// Starts a ramp of n frames from where every oscillator is now to its target.
void ramp_start(CioHapticSynth *s, uint32_t n) {
    if (!n) n = 1;
    for (auto &side : s->osc)
        for (auto &o : side) {
            if (o.amp == 0.0f) {   // silent: the new frequency can start at once (nothing to glide from)
                o.inc = o.inc_target;
                o.inc_ratio = 1.0;
            } else {
                o.inc_ratio = pow(o.inc_target / o.inc, 1.0 / n);
            }
            o.amp_step = (o.amp_target - o.amp) / (float)n;
        }
    s->ramp_left = n;
}

void apply(CioHapticSynth *s, const float v[2][4]) {
    static const float neutral[2] = {160.0f, 320.0f};
    static const float fmin[2] = {CIO_HSYNTH_LOW_MIN, CIO_HSYNTH_HIGH_MIN}, fmax[2] = {CIO_HSYNTH_LOW_MAX, CIO_HSYNTH_HIGH_MAX};
    for (int side = 0; side < 2; side++) {
        float a[2], f[2];
        for (int b = 0; b < 2; b++) {
            a[b] = clampf(v[side][b * 2], 0.0f, 1.0f);
            float hz = v[side][b * 2 + 1];
            f[b] = clampf(hz == hz ? hz : neutral[b], fmin[b], fmax[b]);
        }
        float sum = a[0] + a[1];
        if (sum > s->cap) a[0] *= s->cap / sum, a[1] *= s->cap / sum;
        for (int b = 0; b < 2; b++) {
            s->osc[side][b].amp_target = a[b];
            s->osc[side][b].inc_target = (double)f[b] / s->rate;
        }
    }
    ramp_start(s, s->ramp_frames);
    s->since_value = 0;
    s->stale = 0;
}

float soft(float y, float knee) {   // soft knee above `knee`, never past 1
    float m = fabsf(y);
    if (m <= knee) return y;
    float w = 1.0f - knee;
    float r = knee + w * tanhf((m - knee) / w);
    return y < 0 ? -r : r;
}

// One block of frames with no new value taken inside it.
int render_block(CioHapticSynth *s, float *out, uint32_t frames, uint32_t channels, int ch_left, int ch_right,
                 float gain) {
    int any = 0;
    for (uint32_t k = 0; k < frames; k++) {
        if (s->stale_frames && !s->stale && ++s->since_value >= s->stale_frames) {
            s->stale = 1;   // the game stopped sending: fade out
            for (auto &side : s->osc)
                for (auto &o : side) o.amp_target = 0.0f;
            ramp_start(s, s->fade_frames);
        }
        float y[2];
        for (int side = 0; side < 2; side++) {
            double acc = 0;
            for (auto &o : s->osc[side]) {
                if (o.amp != 0.0f) acc += o.amp * sin(TAU * o.phase);
                o.phase += o.inc;
                o.phase -= floor(o.phase);
            }
            float x = soft((float)acc, s->knee) * gain;
            y[side] = clampf(x, -1.0f, 1.0f);
            any |= y[side] != 0.0f;
        }
        if (s->ramp_left && !--s->ramp_left) {
            for (auto &side : s->osc)
                for (auto &o : side) o.amp = o.amp_target, o.inc = o.inc_target, o.inc_ratio = 1.0, o.amp_step = 0;
        } else if (s->ramp_left) {
            for (auto &side : s->osc)
                for (auto &o : side) {
                    o.amp += o.amp_step;
                    if (o.amp < 0) o.amp = 0;
                    o.inc *= o.inc_ratio;
                }
        }
        float *f = out + (size_t)k * channels;
        if (ch_left >= 0) f[ch_left] = y[0];
        if (ch_right >= 0) f[ch_right] = y[1];
    }
    return any;
}

}  // namespace

extern "C" void cio_hsynth_init(CioHapticSynth *s, uint32_t rate, uint32_t ramp_frames) {
    memset(s, 0, sizeof *s);
    s->rate = rate ? rate : 48000;
    s->ramp_frames = ramp_frames ? ramp_frames : s->rate / 200;
    s->fade_frames = s->ramp_frames * 4;
    s->stale_frames = s->rate / 4;
    s->cap = 1.0f;
    s->knee = 0.9f;
    s->gain_bits = float_bits(1.0f);
    for (auto &side : s->osc) {
        side[0].inc = side[0].inc_target = 160.0 / s->rate;
        side[1].inc = side[1].inc_target = 320.0 / s->rate;
        side[0].inc_ratio = side[1].inc_ratio = 1.0;
    }
    s->back = 0;
    s->mid = 1;
    s->front = 2;
}

extern "C" void cio_hsynth_set_gain(CioHapticSynth *s, float gain) {
    __atomic_store_n(&s->gain_bits, float_bits(clampf(gain, 0.0f, 4.0f)), __ATOMIC_RELAXED);
}

extern "C" void cio_hsynth_set_stale_ms(CioHapticSynth *s, uint32_t ms) {
    s->stale_frames = (uint32_t)((uint64_t)s->rate * ms / 1000);
}

extern "C" void cio_hsynth_set(CioHapticSynth *s, const float v[2][4]) {
    memcpy(s->slot[s->back], v, sizeof s->slot[0]);
    int32_t old = __atomic_exchange_n(&s->mid, s->back | 4, __ATOMIC_ACQ_REL);   // publishes the slot
    s->back = old & 3;
    __atomic_add_fetch(&s->sets, 1, __ATOMIC_RELAXED);
}

extern "C" int cio_hsynth_take(CioHapticSynth *s, float v[2][4]) {
    if (!(__atomic_load_n(&s->mid, __ATOMIC_ACQUIRE) & 4)) return 0;
    int32_t old = __atomic_exchange_n(&s->mid, s->front, __ATOMIC_ACQ_REL);
    s->front = old & 3;
    memcpy(v, s->slot[s->front], sizeof s->slot[0]);
    return 1;
}

extern "C" int cio_hsynth_render(CioHapticSynth *s, float *out, uint32_t frames, uint32_t channels, int ch_left,
                                 int ch_right) {
    float gain = bits_float(__atomic_load_n(&s->gain_bits, __ATOMIC_RELAXED));
    int any = 0;
    uint32_t step = s->ramp_frames ? s->ramp_frames : 1;
    for (uint32_t done = 0; done < frames;) {   // a new value is looked for once per ramp's worth of frames
        float v[2][4];
        if (cio_hsynth_take(s, v)) apply(s, v);
        uint32_t n = frames - done < step ? frames - done : step;
        any |= render_block(s, out + (size_t)done * channels, n, channels, ch_left, ch_right, gain);
        done += n;
    }
    return any;
}

extern "C" int cio_hsynth_render_s16(CioHapticSynth *s, int16_t *out, uint32_t frames, uint32_t channels, int ch_left,
                                     int ch_right) {
    enum { BLOCK = 256 };
    float tmp[BLOCK * 2];
    int any = 0;
    for (uint32_t done = 0; done < frames;) {
        uint32_t n = frames - done < BLOCK ? frames - done : BLOCK;
        any |= cio_hsynth_render(s, tmp, n, 2, 0, 1);
        for (uint32_t k = 0; k < n; k++) {
            int16_t *f = out + (size_t)(done + k) * channels;
            if (ch_left >= 0) f[ch_left] = (int16_t)lrintf(tmp[k * 2] * 32767.0f);
            if (ch_right >= 0) f[ch_right] = (int16_t)lrintf(tmp[k * 2 + 1] * 32767.0f);
        }
        done += n;
    }
    return any;
}

extern "C" int cio_hsynth_silent(const CioHapticSynth *s) {
    if (s->ramp_left || (__atomic_load_n(&s->mid, __ATOMIC_ACQUIRE) & 4)) return 0;
    for (const auto &side : s->osc)
        for (const auto &o : side)
            if (o.amp != 0.0f) return 0;
    return 1;
}
