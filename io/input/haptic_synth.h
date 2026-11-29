// SPDX-License-Identifier: GPL-3.0-or-later
// Switch HD rumble as a waveform for two voice-coil actuators (the DualSense's): per side two sine oscillators, the
// low and the high band of nn::hid::VibrationValue {amp_low, freq_low, amp_high, freq_high}, rendered into one channel
// each of an interleaved stream (stereo on the PS5's vibration port, channels 3/4 of the DualSense's USB audio).
// OS-independent and allocation-free; internal to io/ (C linkage so the C tests use it).
//
// - Phases never reset: a new frequency changes the phase increment only. Each new value is reached over one ramp
//   (ramp_frames, 5 ms by default): the frequency glides linearly in log f, the amplitude linearly, so the coil does not
//   click.
// - Bands are clamped to what a Switch controller encodes (switch_rumble.cpp): low 40.875..626.5 Hz, high
//   81.75..1252 Hz; amplitudes to 0..1. Per side the two amplitudes together are capped at `cap` (the console's limit
//   is about 1), the sum goes through a soft knee above `knee`, then the gain, then a hard clamp to full scale.
// - No new value for stale_frames (250 ms by default) fades the side out; zero amplitudes give exact zeros.
// - Hand-over: cio_hsynth_set from one writer at a time (the input lock serialises writers) and cio_hsynth_render on
//   one render thread, through a triple buffer: lock-free, wait-free, nothing allocated.
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CIO_HSYNTH_LOW_MIN 40.875f
#define CIO_HSYNTH_LOW_MAX 626.5f
#define CIO_HSYNTH_HIGH_MIN 81.75f
#define CIO_HSYNTH_HIGH_MAX 1252.0f

typedef struct {
    double phase;      // 0..1
    double inc;        // phase step per frame
    double inc_ratio;  // per-frame multiplier of inc while gliding
    double inc_target;
    float amp, amp_step, amp_target;
} CioHsynthOsc;

typedef struct CioHapticSynth {
    // configuration (cio_hsynth_init; gain also cio_hsynth_set_gain)
    uint32_t rate, ramp_frames, stale_frames, fade_frames;
    float cap, knee;
    volatile int32_t gain_bits;   // float bits of the output gain
    // render state (render thread)
    CioHsynthOsc osc[2][2];       // [side][band]
    uint32_t ramp_left, since_value, stale;
    // hand-over: three slots of {v[2][4]}; mid holds a slot index, | 4 when it is newer than the reader's
    float slot[3][2][4];
    volatile int32_t mid;
    int32_t back, front;
    volatile int32_t sets;        // values handed over so far (statistics)
} CioHapticSynth;

// rate: frames per second; ramp_frames 0 = rate / 200 (5 ms). Starts silent.
void cio_hsynth_init(CioHapticSynth *s, uint32_t rate, uint32_t ramp_frames);
void cio_hsynth_set_gain(CioHapticSynth *s, float gain);          // any thread; 1 = full scale at amplitude sum 1
void cio_hsynth_set_stale_ms(CioHapticSynth *s, uint32_t ms);     // before rendering starts; 0 = never stale
// The game's value for both sides (writer side). v[side] = {amp_low, freq_low, amp_high, freq_high}; side 0 is left.
void cio_hsynth_set(CioHapticSynth *s, const float v[2][4]);
// Reader side of the hand-over (render uses it; tests too): 1 and the newest value when one came since the last take.
int cio_hsynth_take(CioHapticSynth *s, float v[2][4]);
// Renders frames into an interleaved buffer of `channels` channels, writing only channel ch_left and ch_right (either
// may be -1 for none; the caller clears the others). Returns 1 when any sample written is non-zero.
int cio_hsynth_render(CioHapticSynth *s, float *out, uint32_t frames, uint32_t channels, int ch_left, int ch_right);
int cio_hsynth_render_s16(CioHapticSynth *s, int16_t *out, uint32_t frames, uint32_t channels, int ch_left,
                          int ch_right);
// 1 while every oscillator is at zero amplitude with nothing pending (render thread).
int cio_hsynth_silent(const CioHapticSynth *s);

#ifdef __cplusplus
}
#endif
