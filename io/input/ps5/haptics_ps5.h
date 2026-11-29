// SPDX-License-Identifier: GPL-3.0-or-later
// A DualSense's actuators driven by a waveform (haptics_ps5.cpp): one AudioOut2 context, user and vibration port per
// pad and a feeder thread that renders the HD rumble synthesizer (input/haptic_synth.h) into it. Internal to
// ps5/input_ps5.cpp, which calls everything here with the input lock held.
#pragma once
#include <stdint.h>

namespace cio::input::ps5 {

struct Haptics;
// The vibration port of the pad of user_id (the id the pad was opened for) and its feeder; pad is the player slot for
// the log. NULL when any step failed (each return code logged; whatever was made is undone).
Haptics *haptics_start(int32_t user_id, int pad);
void haptics_set(Haptics *h, const float v[2][4]);   // every value the game sets
int haptics_failed(const Haptics *h);                 // 1 once the feeder gave up (repeated failures)
void haptics_stop(Haptics *h);                        // stops the feeder, destroys port, user, context; frees h
// The calls, rates and sizes the console path uses, for the probe program (tests/x_ps5_haptics.cpp).
constexpr int HAPTICS_RATE = 48000, HAPTICS_GRAIN = 256, HAPTICS_CHANNELS = 2;

}  // namespace cio::input::ps5
