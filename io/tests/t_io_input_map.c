// SPDX-License-Identifier: GPL-3.0-or-later
// Bindings, bind lines, the remapping edits, sticks, mouse, rumble values and the input gates (cio_input.h, pure).
#include <string.h>

#include "cradleio/cio_input.h"
#include "t.h"

static uint64_t bit(int b) { return 1ull << b; }

int main(void) {
    CioInputMap def, m;
    cio_input_map_standard(&def);
    m = def;

    // keys: WASD left stick, mouse left Y, Tab Plus
    uint8_t keys[CIO_KEY_COUNT] = {0};
    keys[CIO_KEY_MOUSE_L] = keys[CIO_KEY_TAB] = 1;
    T_EQ_U64(cio_input_map_key_buttons(&m, keys), bit(CIO_B_Y) | bit(CIO_B_PLUS));
    memset(keys, 0, sizeof keys);
    keys[CIO_KEY_W] = keys[CIO_KEY_D] = 1;
    int32_t st[2];
    cio_input_map_key_stick(&m, keys, 0, st);
    T_CHECK(st[0] == 23170 && st[1] == 23170);   // a diagonal on the unit circle
    keys[CIO_KEY_A] = 1;                          // left and right cancel
    cio_input_map_key_stick(&m, keys, 0, st);
    T_CHECK(st[0] == 0 && st[1] == 32767);

    // pads: Nintendo by position (east A), Xbox by label (south A)
    uint8_t pad[CIO_PAD_COUNT] = {0};
    pad[CIO_PAD_EAST] = pad[CIO_PAD_ZR] = 1;
    T_EQ_U64(cio_input_map_pad_buttons(&m, pad, CIO_PAD_LAYOUT_NINTENDO), bit(CIO_B_A) | bit(CIO_B_ZR));
    T_EQ_U64(cio_input_map_pad_buttons(&m, pad, CIO_PAD_LAYOUT_XBOX), bit(CIO_B_B) | bit(CIO_B_ZR));
    T_CHECK(cio_input_pad_layout_pick("auto", 1) == CIO_PAD_LAYOUT_NINTENDO);
    T_CHECK(cio_input_pad_layout_pick(NULL, 0) == CIO_PAD_LAYOUT_XBOX);
    T_CHECK(cio_input_pad_layout_pick("XBOX", 1) == CIO_PAD_LAYOUT_XBOX);
    T_CHECK(cio_input_pad_layout_pick("xbox_prompts", 0) == CIO_PAD_LAYOUT_NINTENDO);
    char spec[5], faces[5];
    cio_input_map_face_spec(&m, CIO_PAD_LAYOUT_NINTENDO, spec);
    T_CHECK(!strcmp(spec, "esnw"));
    cio_input_map_face_spec(&m, CIO_PAD_LAYOUT_XBOX, spec);
    T_CHECK(!strcmp(spec, "sewn"));
    cio_input_map_face_keys("esnw", 1, faces);
    T_CHECK(!strcmp(faces, "ABXY"));
    cio_input_map_face_keys("esnw", 0, faces);
    T_CHECK(!strcmp(faces, "BAYX"));

    // bind lines: the defaults need no line; a line round-trips through cio_input_map_line
    char line[256];
    cio_input_map_line(&m, &def, CIO_B_A, line, sizeof line);
    T_CHECK(line[0] == 0);
    T_CHECK(cio_input_map_bind(&m, &def, "a", "key:space, pad:lpaddle1"));
    pad[CIO_PAD_EAST] = pad[CIO_PAD_ZR] = 0;
    pad[CIO_PAD_LPADDLE1] = 1;
    T_EQ_U64(cio_input_map_pad_buttons(&m, pad, CIO_PAD_LAYOUT_XBOX), bit(CIO_B_A));   // a physical button: every layout
    cio_input_map_line(&m, &def, CIO_B_A, line, sizeof line);
    T_CHECK(!strcmp(line, "key:space, pad:lpaddle1"));
    T_CHECK(cio_input_map_bind(&m, &def, "A", "key:default, pad:default"));
    cio_input_map_line(&m, &def, CIO_B_A, line, sizeof line);
    T_CHECK(line[0] == 0);
    T_CHECK(!cio_input_map_bind(&m, &def, "A", "key:nosuchkey"));   // nothing valid: kept
    T_CHECK(!cio_input_map_bind(&m, &def, "NOPE", "key:a"));
    T_CHECK(cio_input_map_bind(&m, &def, "LSTICK_UP", "pad:south, key:i"));   // stick directions take keys only
    uint8_t ks[8];
    T_CHECK(cio_input_map_keys_of(&m, CIO_B_SL_UP, ks, 8) == 1 && ks[0] == CIO_KEY_I);
    T_CHECK(cio_input_map_bind(&m, &def, "MINUS", "none"));
    cio_input_map_line(&m, &def, CIO_B_MINUS, line, sizeof line);
    T_CHECK(!strcmp(line, "none"));

    // remapping: a key moves from the action that had it; pad buttons swap and pin to every layout
    m = def;
    T_CHECK(cio_input_map_set_key(&m, CIO_B_A, 0, CIO_KEY_SPACE) == CIO_B_X);
    T_CHECK(cio_input_map_keys_of(&m, CIO_B_X, ks, 8) == 0);
    m = def;
    T_CHECK(cio_input_map_set_pad(&m, &def, CIO_B_A, CIO_PAD_LAYOUT_NINTENDO, CIO_PAD_SOUTH) == CIO_B_B);
    uint8_t ps[8];
    T_CHECK(cio_input_map_pads_of(&m, CIO_B_B, CIO_PAD_LAYOUT_NINTENDO, ps, 8) == 1 && ps[0] == CIO_PAD_EAST);
    T_CHECK(cio_input_map_pads_of(&m, CIO_B_A, CIO_PAD_LAYOUT_XBOX, ps, 8) == 1 && ps[0] == CIO_PAD_SOUTH);
    cio_input_map_set_pad(&m, &def, CIO_B_A, CIO_PAD_LAYOUT_NINTENDO, CIO_PAD_EAST);   // back: the defaults again
    T_CHECK(!memcmp(m.pads, def.pads, sizeof m.pads) && !memcmp(m.npads, def.npads, sizeof m.npads));

    // names
    T_CHECK(cio_input_key_id("PageDown") == CIO_KEY_PAGEDOWN && !strcmp(cio_input_key_name(CIO_KEY_GRAVE), "grave"));
    T_CHECK(cio_input_action_id("rstick_down") == CIO_B_SR_DOWN && cio_input_key_name(CIO_KEY_COUNT) == NULL);
    T_CHECK(!strcmp(cio_input_pad_name(CIO_PAD_TOUCHPAD), "touchpad"));

    // sticks: inside the dead zone 0, the rest rescaled; full tilt stays full; the square gate's corner is clamped
    int32_t o[2];
    cio_input_pad_stick(2000, 0, 0.1f, o);
    T_CHECK(o[0] == 0 && o[1] == 0);
    cio_input_pad_stick(32767, 0, 0.1f, o);
    T_CHECK(o[0] == 32767 && o[1] == 0);
    cio_input_pad_stick(16384, 0, 0.0f, o);
    T_CHECK(o[0] == 16384);
    cio_input_pad_stick(32767, 32767, 0.1f, o);
    T_CHECK(o[0] >= 23000 && o[0] <= 23300 && o[0] == o[1]);
    // mouse: 3000 counts/s at sensitivity 1 is full tilt; up (negative dy) is +y
    cio_input_mouse_stick(30, -15, 0.01, 1.0f, o);
    T_CHECK(o[0] > 29000 && o[1] > 14000 && o[1] < 15000);
    cio_input_mouse_stick(300, 0, 0.01, 1.0f, o);
    T_CHECK(o[0] == 32767);
    T_CHECK(cio_rumble_motor(1.0f, 1.0f, 1.0f) == 65535 && cio_rumble_motor(0.5f, 2.0f, 1.0f) == 16384);
    T_CHECK(cio_rumble_motor(-1.0f, 1.0f, 1.0f) == 0);

    // gates
    int held = 0;
    uint64_t b = bit(CIO_B_PLUS) | bit(CIO_B_MINUS) | bit(CIO_B_A);
    int32_t sticks[4] = {1, 2, 3, 4};
    T_CHECK(cio_gate_menu(&held, 0, &b, sticks) == 1 && b == bit(CIO_B_A));
    b = bit(CIO_B_PLUS);   // a partial release does not leak the other button
    T_CHECK(cio_gate_menu(&held, 0, &b, sticks) == 0 && b == 0);
    b = bit(CIO_B_A);
    T_CHECK(cio_gate_menu(&held, 1, &b, sticks) == 0 && b == 0 && sticks[0] == 0);
    held = 0;
    b = bit(CIO_B_STICK_L) | bit(CIO_B_STICK_R);
    T_CHECK(cio_gate_overlay(&held, &b) == 1 && b == 0);
    CioHoldGate g = {0};
    b = bit(CIO_B_PLUS) | bit(CIO_B_MINUS);
    T_CHECK(cio_gate_hold(&g, 7, 1000, &b) == 0 && b == 0);   // held at a new device: not a fresh shortcut
    uint64_t none = 0;
    cio_gate_hold(&g, 7, 2000, &none);                          // released
    b = bit(CIO_B_PLUS) | bit(CIO_B_MINUS);
    T_CHECK(cio_gate_hold(&g, 7, 10000000, &b) == 0);
    b = bit(CIO_B_PLUS) | bit(CIO_B_MINUS);
    T_CHECK(cio_gate_hold(&g, 7, 300000000, &b) == 0);
    b = bit(CIO_B_PLUS) | bit(CIO_B_MINUS);
    T_CHECK(cio_gate_hold(&g, 7, 510000001, &b) == 1 && b == 0);
    b = bit(CIO_B_PLUS) | bit(CIO_B_MINUS);
    T_CHECK(cio_gate_hold(&g, 7, 900000000, &b) == 0);           // once per hold
    int latch = 0;
    T_CHECK(cio_gate_background(&latch, 1, 0) == 1);
    T_CHECK(cio_gate_background(&latch, 0, 1) == 1);             // back in front: still dropped while held
    T_CHECK(cio_gate_background(&latch, 0, 0) == 0);

    // device choice with hot swap
    CioPadSelection sel = {0};
    CioPadDevice d[3] = {{11, "k11", "a"}, {12, "k12", "b"}, {13, "k13", "c"}};
    T_CHECK(cio_pad_choose(&sel, d, 2, "", 0) == 11 && sel.automatic);   // no preference: the first
    T_CHECK(cio_pad_choose(&sel, d, 2, "", 11) == 11);
    T_CHECK(cio_pad_choose(&sel, d, 3, "", 11) == 13);                   // an arrival takes over
    T_CHECK(cio_pad_choose(&sel, d, 2, "", 13) == 11);                   // its departure falls back
    T_CHECK(cio_pad_choose(&sel, d, 3, "k12", 11) == 12 && !sel.automatic);   // an explicit preference
    CioPadSelection keep = {0};
    keep.keep = 1;
    cio_pad_choose(&keep, d, 1, "", 0);
    T_CHECK(cio_pad_choose(&keep, d, 2, "", 11) == 11);                  // coop: the arrival is player 2's
    return T_DONE();
}
