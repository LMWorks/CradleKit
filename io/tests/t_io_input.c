// SPDX-License-Identifier: GPL-3.0-or-later
// The input system with virtual pads (cio_input.h): mapping by layout, sticks and dead zone, the keyboard and the
// mouse buttons, the menu chord, the text-entry block and its release, players and hot swap, rumble paths (two motors,
// Switch HD packets, a haptic stream and its fallback), scripts for two players on a clock of the test's, recording, remote keyboards, motion.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cradleio/cio_input.h"
#include "platform.h"
#include "t.h"

static uint64_t ticks;
static uint64_t clock_ticks(void *u) { (void)u; return ticks; }
static uint64_t clock_frames(void *u) { (void)u; return ticks; }
static int64_t clock_world(void *u) { (void)u; return -1; }

static uint64_t bit(int b) { return 1ull << b; }

static CioPoll poll_(int player) {
    CioPoll p;
    cio_input_poll(player, 0, &p);
    return p;
}

int main(void) {
    char dir[512], script[600], record[640];
    char tmp[512];
    if (!plat_getenv("TMPDIR", tmp, sizeof tmp)) strcpy(tmp, "/tmp");
    snprintf(dir, sizeof dir, "%s", tmp);
    snprintf(script, sizeof script, "%s/cio_t_input_%d.txt", dir, (int)plat_now_ns() & 0xffff);
    snprintf(record, sizeof record, "%s.rec", script);
    FILE *f = fopen(script, "w");
    T_CHECK(f != NULL);
    if (f) fputs("# test\n1000 X 10\n1020 LSTICK -32767 0 5\n", f), fclose(f);

    CioInputConfig c;
    memset(&c, 0, sizeof c);
    c.backends = CIO_INPUT_VIRTUAL, c.max_players = 2, c.player1_hot_swap = 1, c.player1_keep = 1;
    c.script_path = script, c.record_path = record;
    c.clock_ticks = clock_ticks, c.clock_frames = clock_frames, c.clock_world_us = clock_world;
    T_CHECK(cio_input_start(&c) == 0);   // no device back end: keyboard only (virtual pads still attach)
    CioInputOptions o;
    cio_input_options_default(&o);
    o.dead_zone = 0.1f;
    cio_input_set_options(&o);

    CioPoll p = poll_(0);
    T_CHECK(p.connected && p.buttons == 0);
    T_CHECK(cio_input_player_mask() == 1);

    // an Xbox-labelled pad: south is A; the stick up (SDL's y down) is +y and sets the direction bit
    uint32_t a = cio_input_virtual_attach("Pad A", 0x045e, 0x0b12, 0);
    uint8_t down[CIO_PAD_COUNT] = {0};
    int16_t axes[6] = {0, -32767, 0, 0, 0, 0};
    down[CIO_PAD_SOUTH] = 1;
    cio_input_virtual_set(a, down, axes);
    p = poll_(0);
    T_CHECK(p.buttons == (bit(CIO_B_A) | bit(CIO_B_SL_UP)) && p.stick[1] == 32767 && p.stick[0] == 0);
    T_CHECK(cio_input_pad_layout() == CIO_PAD_LAYOUT_XBOX && cio_input_pad_label(CIO_PAD_SOUTH) == CIO_PAD_LABEL_A);
    T_CHECK(cio_input_last_device() == CIO_LAST_PAD);
    axes[1] = 2000;   // inside the dead zone
    axes[5] = 30000;  // the right trigger: ZR
    cio_input_virtual_set(a, down, axes);
    p = poll_(0);
    T_CHECK(p.buttons == (bit(CIO_B_A) | bit(CIO_B_ZR)) && p.stick[1] == 0);
    strcpy(o.pad_layout, "nintendo");   // by position: south is B
    cio_input_set_options(&o);
    p = poll_(0);
    T_CHECK(p.buttons == (bit(CIO_B_B) | bit(CIO_B_ZR)));
    strcpy(o.pad_layout, "auto");
    cio_input_set_options(&o);

    // the menu chord (Minus+Plus) fires once and reaches the game as nothing
    memset(down, 0, sizeof down);
    memset(axes, 0, sizeof axes);
    down[CIO_PAD_START] = down[CIO_PAD_BACK] = 1;
    cio_input_virtual_set(a, down, axes);
    p = poll_(0);
    T_CHECK(p.actions == CIO_ACT_MENU && p.buttons == 0);
    p = poll_(0);
    T_CHECK(p.actions == 0 && p.buttons == 0);
    memset(down, 0, sizeof down);
    cio_input_virtual_set(a, down, axes);

    // the keyboard while the window is in front; mouse buttons only while the cursor is captured
    cio_input_focus_event(1);
    cio_input_key_event(CIO_KEY_E, 1);
    cio_input_mouse_button(CIO_KEY_MOUSE_L, 1);
    p = poll_(0);
    T_CHECK(p.buttons == bit(CIO_B_A) && cio_input_last_device() == CIO_LAST_KEYBOARD);
    cio_input_key_event(CIO_KEY_E, 0);
    cio_input_mouse_button(CIO_KEY_MOUSE_L, 0);
    cio_input_focus_event(0);
    cio_input_key_event(CIO_KEY_E, 1);   // out of focus: keys do not count
    p = poll_(0);
    T_CHECK(p.buttons == 0);
    cio_input_key_event(CIO_KEY_E, 0);
    cio_input_focus_event(1);

    // the text entry: nothing while open; after it closes, nothing until every input is released
    down[CIO_PAD_SOUTH] = 1;
    cio_input_virtual_set(a, down, axes);
    cio_input_block(1);
    p = poll_(0);
    T_CHECK(p.buttons == 0);
    cio_input_poll(0, CIO_POLL_UI, &p);
    T_CHECK(p.buttons == bit(CIO_B_A));   // host UI reads through the block
    cio_input_block(0);
    p = poll_(0);
    T_CHECK(p.buttons == 0);              // still held from before
    down[CIO_PAD_SOUTH] = 0;
    cio_input_virtual_set(a, down, axes);
    poll_(0);
    down[CIO_PAD_SOUTH] = 1;
    cio_input_virtual_set(a, down, axes);
    p = poll_(0);
    T_CHECK(p.buttons == bit(CIO_B_A));
    down[CIO_PAD_SOUTH] = 0;
    cio_input_virtual_set(a, down, axes);

    // a second pad joins as player 2 (co-op keeps player 1's)
    uint32_t b = cio_input_virtual_attach("Pad B", 0x057e, 0x2009, 1);   // a Switch Pro Controller: HD packets
    uint8_t down_b[CIO_PAD_COUNT] = {0};
    down_b[CIO_PAD_EAST] = 1;
    cio_input_virtual_set(b, down_b, axes);
    p = poll_(0);
    T_CHECK(cio_input_player_mask() == 3);
    p = poll_(1);
    T_CHECK(p.connected && p.buttons == bit(CIO_B_A));
    CioDeviceInfo info;
    T_CHECK(cio_input_device_of(1, &info) && info.id == b && info.hd_rumble);

    // rumble: two motors on pad A, an HD packet on pad B (which takes no plain motors)
    uint16_t lo, hi;
    uint8_t pkt[10];
    int count;
    T_CHECK(cio_input_rumble(0, 1000, 2000, 100) == 1);
    cio_input_virtual_rumble(a, &lo, &hi, NULL, NULL);
    T_CHECK(lo == 1000 && hi == 2000);
    const float v[2][4] = {{1, 160, 0, 320}, {0, 160, 0.5f, 320}};
    T_CHECK(cio_input_rumble(1, 1000, 2000, 100) == 0);
    T_CHECK(cio_input_rumble_hd(1, v, 100) == 1 && cio_input_rumble_hd(0, v, 100) == 0);
    cio_input_virtual_rumble(b, NULL, NULL, pkt, &count);
    T_CHECK(count == 1 && pkt[0] == 0x10 && pkt[5] == 0x72);
    T_CHECK(cio_input_rumble_stream(1, v) == 0);   // no Switch 2 pad here

    // pad A goes: player 1 falls back to pad B, and there is no player 2 any more
    cio_input_virtual_detach(a);
    p = poll_(0);
    T_CHECK(p.connected && p.buttons == bit(CIO_B_A) && cio_input_player_mask() == 1);
    T_CHECK(cio_input_pad_layout() == CIO_PAD_LAYOUT_NINTENDO);   // its east button is labelled A
    int n = 0;
    CioDeviceInfo list[4];
    n = cio_input_devices(list, 4);
    T_CHECK(n == 1 && list[0].player == 0);
    memset(down_b, 0, sizeof down_b);
    cio_input_virtual_set(b, down_b, axes);

    // a remote keyboard takes the free player 2
    int rp = cio_input_remote_attach();
    T_CHECK(rp == 1);
    cio_input_remote_key(rp, cio_input_key_of_usb(8), 1);   // usage 8: E, the keyboard's A
    p = poll_(1);
    T_CHECK(p.connected && p.buttons == bit(CIO_B_A) && cio_input_player_mask() == 3);
    cio_input_remote_detach(rp);

    // keep off (a single-player game): a new pad takes player 1 over and pad B moves to player 2; keep on again (the
    // game asks for two players): the next arrival joins as player 2 and player 1 keeps its pad
    cio_input_set_player1_keep(0);
    uint32_t c2 = cio_input_virtual_attach("Pad C", 0x045e, 0x0b12, 0);
    poll_(0);
    T_CHECK(cio_input_device_of(0, &info) && info.id == c2 && cio_input_device_of(1, &info) && info.id == b);
    cio_input_virtual_detach(c2);
    poll_(0);
    T_CHECK(cio_input_device_of(0, &info) && info.id == b && cio_input_player_mask() == 1);
    cio_input_set_player1_keep(1);
    c2 = cio_input_virtual_attach("Pad C", 0x045e, 0x0b12, 0);
    poll_(0);
    T_CHECK(cio_input_device_of(0, &info) && info.id == b && cio_input_device_of(1, &info) && info.id == c2);
    cio_input_virtual_detach(c2);
    poll_(0);
    T_CHECK(cio_input_player_mask() == 1);

    // the script on the test's clock: X for player 1 from tick 1000, then the left stick
    ticks = 1000;
    p = poll_(0);
    T_CHECK(p.buttons == bit(CIO_B_X));
    ticks = 1020;
    p = poll_(0);
    T_CHECK(p.buttons == (bit(CIO_B_SL_LEFT)) && p.stick[0] == -32767);
    T_CHECK(cio_input_script_inject("5 PLUS 3") == 1);
    ticks = 1026;
    p = poll_(0);
    T_CHECK(p.buttons & bit(CIO_B_PLUS));
    ticks = 1100;
    p = poll_(0);
    T_CHECK(p.buttons == 0);
    cio_input_script_report();

    // a DualSense as player 2: two motors until its stream starts, then the stream alone; rumble_haptics off or a
    // failed stream gives the motors back
    uint32_t pc = cio_input_virtual_attach("Pad C", 0x054c, 0x0ce6, 0);
    poll_(0);
    T_CHECK(cio_input_device_of(1, &info) && info.id == pc && info.haptics);
    T_CHECK(cio_input_rumble(1, 3000, 4000, 100) == 1);
    cio_input_virtual_rumble(pc, &lo, &hi, NULL, NULL);
    T_CHECK(lo == 3000 && hi == 4000);
    cio_input_rumble(1, 0, 0, 0);
    T_CHECK(cio_input_rumble_stream(1, v) == 1 && cio_input_rumble_stream(1, v) == 1);
    T_CHECK(cio_input_rumble(1, 5000, 6000, 100) == 0 && cio_input_rumble_hd(1, v, 100) == 0);
    cio_input_virtual_rumble(pc, &lo, &hi, NULL, NULL);
    T_CHECK(lo == 0 && hi == 0 && cio_input_virtual_stream(pc, -1) == 2);
    CioInputOptions o2 = o;
    o2.rumble_haptics = 0;
    cio_input_set_options(&o2);
    T_CHECK(cio_input_rumble_stream(1, v) == 0 && cio_input_rumble(1, 5000, 6000, 100) == 1);
    o2.rumble_haptics = 1;
    cio_input_set_options(&o2);
    T_CHECK(cio_input_rumble_stream(1, v) == 1 && cio_input_rumble(1, 5000, 6000, 100) == 0);
    cio_input_virtual_stream(pc, 1);   // the stream fails: the motors take over
    T_CHECK(cio_input_rumble_stream(1, v) == 0 && cio_input_rumble(1, 7000, 8000, 100) == 1);
    cio_input_virtual_rumble(pc, &lo, &hi, NULL, NULL);
    T_CHECK(lo == 7000 && hi == 8000 && cio_input_virtual_stream(pc, -1) == 3);

    // one value, every device: the same call reaches the waveform on this pad, the HD packet on the Switch pad and
    // the motors on the plain one, so a runtime needs no chain of its own. With the stream still failing here, the
    // value falls through to the motors, each band's stronger side through the curve.
    static const float two[2][4] = {{0.25f, 200, 0.5f, 400}, {0.75f, 180, 0.125f, 900}};
    T_CHECK(cio_input_rumble_value(1, two, 100, 0.6f, 1.3f) == 1);
    cio_input_virtual_rumble(pc, &lo, &hi, NULL, NULL);
    T_CHECK(lo == cio_rumble_motor(0.75f, 0.6f, 1.3f) && hi == cio_rumble_motor(0.5f, 0.6f, 1.3f));
    cio_input_virtual_stream(pc, 0);   // the stream works again: it takes the whole value, the motors stop
    cio_input_rumble(1, 0, 0, 0);
    int before = cio_input_virtual_stream(pc, -1);
    T_CHECK(cio_input_rumble_value(1, two, 100, 0.6f, 1.3f) == 1);
    T_CHECK(cio_input_virtual_stream(pc, -1) == before + 1);
    cio_input_virtual_rumble(pc, &lo, &hi, NULL, NULL);
    T_CHECK(lo == 0 && hi == 0);
    T_CHECK(cio_input_rumble_value(1, NULL, 100, 0.6f, 1.3f) == 0);
    cio_input_virtual_detach(pc);
    poll_(0);
    T_CHECK(cio_input_player_mask() == 1);

    // scripted player 2 connects without a physical pad and delivers its buttons
    T_CHECK(cio_input_script_inject("p2 1 Y 10") == 1);
    T_CHECK(cio_input_player_mask() == 3);
    ticks += 2;
    p = poll_(1);
    T_CHECK(p.connected && p.buttons == bit(CIO_B_Y));
    // its line ends: player 2 leaves the mask and its poll is no longer connected
    ticks += 10;
    p = poll_(1);
    T_CHECK(!p.connected && p.buttons == 0 && cio_input_player_mask() == 1);
    // a scripted player past max_players (2) is neither in the mask nor connected, and its lines reach nothing
    T_CHECK(cio_input_script_inject("p3 1 B 10") == 1);
    ticks += 2;
    p = poll_(2);
    T_CHECK(!p.connected && p.buttons == 0 && cio_input_player_mask() == 1);
    ticks += 10;

    // motion: the pad's sensors feed player 1's fusion at 250 Hz
    float acc[3] = {0, 9.80665f, 0}, gyro[3] = {0, 0, 0};
    cio_input_virtual_motion(b, acc, gyro);
    cio_input_motion_start();
    plat_sleep_ms(60);
    CioSixAxis s[2];
    T_CHECK(cio_motion_read(cio_input_motion(0), s, 2, plat_now_ns()) == 2 && s[0].acc[2] < -0.99f);
    cio_input_shutdown();

    // the recording replays as a script: the X line from tick 1000
    f = fopen(record, "r");
    char text[4096] = "";
    if (f) text[fread(text, 1, sizeof text - 1, f)] = 0, fclose(f);
    T_CHECK(strstr(text, "1000 X") != NULL);
    remove(script);
    remove(record);
    return T_DONE();
}
