// SPDX-License-Identifier: GPL-3.0-or-later
// services/ov_hid.c (nn::hid on io/input) against a stand-in input system: the test sets which players are connected
// and what they press, and calls the overrides as the guest would (arguments in x0..x2, host pointers as guest
// addresses). The kernel's system events, the settings and the logs are stand-ins too.
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ov_hid.c"
#include "t.h"

// ---- stand-ins for the HOS library and io/input
static int handheld;                      // OPERATION_MODE=handheld
static const char *players_cfg;           // INPUT_PLAYERS
static uint32_t mask = 1;                 // cio_input_player_mask
static uint64_t pressed[CIO_MAX_PLAYERS]; // cio_input_poll's buttons per player
static int started_max;                   // cio_input_start's max_players
static int signals;                       // kern_signal_system_event calls
static uint64_t last_signal;

int ov_handheld(void) { return handheld; }
const char *cfg_get(const char *name) { return !strcmp(name, "INPUT_PLAYERS") ? players_cfg : NULL; }
double cfg_double(const char *name) { (void)name; return 0; }
int cfg_bool(const char *name) { (void)name; return 0; }
void rt_log(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vprintf(fmt, ap);
    va_end(ap);
    putchar('\n');
}
void rt_fatal(const char *fmt, ...) {
    (void)fmt;
    abort();
}
void rt_fatal_guest(Cpu *c, const char *fmt, ...) {
    (void)c, (void)fmt;
    abort();
}
void kern_bind_system_event(Cpu *c, uint64_t ev, int autoclear) { (void)c, (void)ev, (void)autoclear; }
void kern_signal_system_event(uint64_t ev) { signals++, last_signal = ev; }
uint64_t frame_step_ticks(void) { return 0; }
int64_t frame_step_world_us(void) { return -1; }

void cio_set_hooks(const CioHooks *h) { (void)h; }
static int keep = -1;                     // cio_input_set_player1_keep's last value
int cio_input_start(const CioInputConfig *cfg) { started_max = cfg->max_players, keep = cfg->player1_keep; return 1; }
void cio_input_set_player1_keep(int k) { keep = k; }
void cio_input_options_default(CioInputOptions *o) { memset(o, 0, sizeof *o); }
void cio_input_set_options(const CioInputOptions *o) { (void)o; }
uint32_t cio_input_player_mask(void) { return mask; }
void cio_input_poll(int player, int flags, CioPoll *out) {
    (void)flags;
    memset(out, 0, sizeof *out);
    out->connected = (int)(mask >> player & 1);
    if (out->connected) out->buttons = pressed[player];
}
CioMotion *cio_input_motion(int player) { (void)player; return NULL; }
int cio_motion_read(CioMotion *m, CioSixAxis *out, int max, uint64_t now_ns) { (void)m, (void)out, (void)max, (void)now_ns; return 0; }
void cio_input_motion_start(void) {}
static int rumble_calls, stream_calls, rumble_player, stream_player;
static uint16_t rumble_low, rumble_high;
static uint32_t rumble_ms;
static float stream_v[2][4];
static float stream_curve, stream_strength;
int cio_input_rumble(int player, uint16_t low, uint16_t high, uint32_t ms) {
    rumble_calls++, rumble_player = player, rumble_low = low, rumble_high = high, rumble_ms = ms;
    return 1;
}
// the library's one entry point: the test stands in for it and records what the service handed over
int cio_input_rumble_value(int player, const float v[2][4], uint32_t ms, float curve, float strength) {
    stream_calls++, stream_player = player, stream_curve = curve, stream_strength = strength;
    memcpy(stream_v, v, sizeof stream_v);
    rumble_calls++, rumble_ms = ms;
    rumble_low = cio_rumble_motor(v[0][0] > v[1][0] ? v[0][0] : v[1][0], curve, strength);
    rumble_high = cio_rumble_motor(v[0][2] > v[1][2] ? v[0][2] : v[1][2], curve, strength);
    rumble_player = player;
    return 1;
}
uint16_t cio_rumble_motor(float a, float curve, float strength) { (void)curve, (void)strength; return (uint16_t)(a * 65535); }

// ---- calling the overrides
static uint64_t call(void (*fn)(Cpu *), uint64_t a0, uint64_t a1, uint64_t a2) {
    static Cpu c;
    memset(&c, 0, sizeof c);
    c.x[0] = a0, c.x[1] = a1, c.x[2] = a2;
    fn(&c);
    return c.x[0];
}
static uint64_t ptr(const void *p) { return (uint64_t)(uintptr_t)p; }
static uint64_t style_of(uint32_t id) { return call(ov_style_set, ptr(&id), 0, 0); }
// GetNpadStates(<State> *, 1, id) of the full-key or handheld overload: the buttons, or ~0 without a state
static uint64_t buttons_of(uint32_t id, int hh) {
    NpadState s;
    memset(&s, 0xff, sizeof s);
    call(hh ? ov_states_handheld : ov_states_full_key, ptr(&s), 1, ptr(&id));
    return s.attributes & ATTR_CONNECTED ? s.buttons : ~0ull;
}

int main(void) {
    // docked, one controller: full-key on No.1; one player, so a newly connected controller may take player 1 over
    T_EQ_U64(style_of(0), STYLE_FULL_KEY);
    T_CHECK(keep == 0);
    T_EQ_U64(style_of(1), 0);
    pressed[0] = 1;
    T_EQ_U64(buttons_of(0, 0), 1);

    // a supported style set without full-key: the controller still reports its style and its state (as before
    // multiple players)
    call(ov_set_styles, STYLE_HANDHELD, 0, 0);
    T_EQ_U64(style_of(0), STYLE_FULL_KEY);
    T_EQ_U64(buttons_of(0, 0), 1);
    call(ov_set_styles, STYLE_FULL_KEY | STYLE_HANDHELD, 0, 0);

    // the style-set update event: signalled when bound, then on every change of the connections only
    uint32_t id0 = 0, id1 = 1;
    call(ov_bind_style_event, ptr(&id0), 0x1234, 1);
    T_CHECK(signals == 1 && last_signal == 0x1234);
    call(ov_disconnect, ptr(&id1), 0, 0);
    T_CHECK(signals == 2 && last_signal == 0x1234);
    call(ov_disconnect, ptr(&id1), 0, 0);   // already disconnected
    T_EQ_U64(signals, 2);
    int8_t arg[8] = {1, 1};
    uint8_t res[8];
    call(ov_controller_support, ptr(res), ptr(arg), 0);   // the applet reconnects No.2
    T_CHECK(res[0] == 1 && signals == 3 && keep == 0);
    call(ov_controller_support, ptr(res), ptr(arg), 0);   // nothing changes
    T_EQ_U64(signals, 3);

    // DisconnectNpad on No.1: no state until the player presses a button (a stick does not count), then connected
    // again with an update event
    call(ov_disconnect, ptr(&id0), 0, 0);
    T_EQ_U64(signals, 4);
    pressed[0] = 0;
    T_EQ_U64(style_of(0), 0);
    T_EQ_U64(buttons_of(0, 0), ~0ull);
    pressed[0] = 1ull << CIO_B_SL_UP;
    T_EQ_U64(style_of(0), 0);
    pressed[0] = 1ull << CIO_B_B;
    T_EQ_U64(style_of(0), STYLE_FULL_KEY);
    T_EQ_U64(signals, 5);
    T_EQ_U64(buttons_of(0, 0), 1ull << CIO_B_B);

    // handheld: the handheld controller cannot be disconnected
    handheld = 1;
    uint32_t idh = ID_HANDHELD;
    T_EQ_U64(style_of(ID_HANDHELD), STYLE_HANDHELD);
    call(ov_disconnect, ptr(&idh), 0, 0);
    T_EQ_U64(signals, 5);
    pressed[0] = 0;
    T_EQ_U64(style_of(ID_HANDHELD), STYLE_HANDHELD);
    T_EQ_U64(buttons_of(ID_HANDHELD, 1), 0);
    T_EQ_U64(style_of(0), 0);   // No.1 is not connected in handheld mode
    handheld = 0;

    // a second gamepad: a single-player game (no applet, INPUT_PLAYERS unset) sees one controller only
    mask = 3, pressed[1] = 1ull << CIO_B_X;
    T_EQ_U64(style_of(1), 0);
    T_EQ_U64(buttons_of(1, 0), ~0ull);
    // the applet in single mode: one player, and a handheld configuration stays on the handheld id
    handheld = 1;
    int8_t single[8] = {1, 4, 0, 0, 0, 1};
    call(ov_controller_support, ptr(res), ptr(single), 0);
    T_CHECK(res[0] == 1 && *(uint32_t *)(res + 4) == ID_HANDHELD);
    T_EQ_U64(style_of(ID_HANDHELD), STYLE_HANDHELD);
    T_EQ_U64(style_of(1), 0);
    // the applet for up to four players: two connected, player 1 moves to No.1, an update event
    int sig = signals;
    int8_t four[8] = {1, 4};
    call(ov_controller_support, ptr(res), ptr(four), 0);
    T_CHECK(res[0] == 2 && *(uint32_t *)(res + 4) == 0 && signals == sig + 1);
    T_CHECK(keep == 1);   // player 1 keeps its controller: the next one joins as player 2
    T_EQ_U64(style_of(ID_HANDHELD), 0);
    T_EQ_U64(style_of(0), STYLE_FULL_KEY);
    T_EQ_U64(style_of(1), STYLE_FULL_KEY);
    T_EQ_U64(buttons_of(1, 0), 1ull << CIO_B_X);
    // single mode again: back to one player on the handheld id
    call(ov_controller_support, ptr(res), ptr(single), 0);
    T_CHECK(res[0] == 1 && *(uint32_t *)(res + 4) == ID_HANDHELD && signals == sig + 2);
    T_CHECK(keep == 0);
    T_EQ_U64(style_of(1), 0);
    handheld = 0;
    T_EQ_U64(style_of(1), 0);
    // INPUT_PLAYERS=2 shows player 2 without the applet; a value out of range keeps one player
    players_cfg = "9";
    start_once(NULL);
    T_EQ_U64(style_of(1), 0);
    T_CHECK(keep == 0);
    players_cfg = "2";
    start_once(NULL);
    T_CHECK(started_max == CIO_MAX_PLAYERS);
    T_EQ_U64(style_of(1), STYLE_FULL_KEY);
    T_EQ_U64(style_of(2), 0);
    T_CHECK(keep == 1);
    mask = 1;
    T_EQ_U64(style_of(1), 0);   // its gamepad left
    // a game that waits for its second player (Orbitals: the applet for 2-2 players with one connected, granted none)
    // keeps player 1's controller already, so the second one to connect joins as player 2
    players_cfg = NULL;
    start_once(NULL);
    T_CHECK(keep == 0);
    int8_t two[8] = {2, 2};
    call(ov_controller_support, ptr(res), ptr(two), 0);
    T_CHECK(res[0] == 0 && keep == 1);
    players_cfg = "2";
    start_once(NULL);

    // player LEDs, bit 0 the first: 1, 1-2, 1-3, 1-4, then 1+4, 1+3, 1+3+4, 2+3; handheld as player 1
    static const uint64_t led[8] = {0x1, 0x3, 0x7, 0xf, 0x9, 0x5, 0xd, 0x6};
    for (uint32_t i = 0; i < 8; i++) T_EQ_U64(call(ov_led, ptr(&i), 0, 0), led[i]);
    T_EQ_U64(call(ov_led, ptr(&idh), 0, 0), 0x1);
    uint32_t other = 0x10;
    T_EQ_U64(call(ov_led, ptr(&other), 0, 0), 0);

    // vibration: every value the game sets reaches the waveform stream with its two frequencies intact, while the two
    // motors keep taking the stronger side's amplitudes. Amplitudes are clamped, frequencies passed as they came.
    mask = 3;
    players_cfg = "2";
    start_once(NULL);
    uint32_t vid = 1;                                       // player 2's npad id
    uint32_t hl = handle_of(vid, 0), hr = handle_of(vid, 1);
    VibrationValue left = {0.5f, 180.0f, 0.25f, 400.0f};
    call(ov_vib_send, ptr(&hl), ptr(&left), 0);
    T_CHECK(stream_calls == 1 && rumble_calls == 1 && stream_player == 1 && rumble_player == 1);
    T_CHECK(stream_curve == 0.6f && stream_strength == 1.3f);   // the Switch feel, passed down, not applied here
    T_CHECK(stream_v[0][0] == 0.5f && stream_v[0][1] == 180.0f && stream_v[0][2] == 0.25f && stream_v[0][3] == 400.0f);
    T_CHECK(stream_v[1][0] == 0 && stream_v[1][2] == 0);    // the right side untouched
    T_EQ_U64(rumble_low, (uint16_t)(0.5f * 65535));
    T_EQ_U64(rumble_high, (uint16_t)(0.25f * 65535));
    T_EQ_U64(rumble_ms, 250);

    VibrationValue right = {1.5f, 90.0f, 0.125f, 1000.0f};  // an amplitude past full scale
    call(ov_vib_send, ptr(&hr), ptr(&right), 0);
    T_CHECK(stream_calls == 2 && stream_v[1][0] == 1.0f && stream_v[1][1] == 90.0f);
    T_CHECK(stream_v[1][2] == 0.125f && stream_v[1][3] == 1000.0f);
    T_CHECK(stream_v[0][0] == 0.5f && stream_v[0][3] == 400.0f);   // the left side still there
    T_EQ_U64(rumble_low, (uint16_t)(1.0f * 65535));         // the stronger side drives each motor
    T_EQ_U64(rumble_high, (uint16_t)(0.25f * 65535));

    VibrationValue off = {0, 160.0f, 0, 320.0f};            // both sides silent: the motors stop, the stream fades
    call(ov_vib_send, ptr(&hl), ptr(&off), 0);
    call(ov_vib_send, ptr(&hr), ptr(&off), 0);
    T_CHECK(stream_calls == 4 && rumble_calls == 4);
    T_EQ_U64(rumble_ms, 0);
    T_CHECK(stream_v[0][0] == 0 && stream_v[1][0] == 0 && stream_v[0][1] == 160.0f);

    return T_DONE();
}
