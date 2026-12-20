// SPDX-License-Identifier: GPL-3.0-or-later
// Host input (io/input/): gamepads, keyboard and mouse merged into one controller state per player, the model the
// runtimes' HID services (nn::hid npad, six-axis sensor, vibration) read. Nothing here knows NVN or the game: the state
// is Switch npad button bits, stick axes and six-axis samples, and every per-game choice (default key table, players,
// the menu chord) is data in CioInputConfig / CioInputOptions.
//
// Devices come from back ends: SDL3 gamepads (Windows, Linux, macOS), the console's scePad (PS5), Switch 2 controllers
// over Bluetooth LE (Linux: BlueZ, Windows: WinRT), virtual pads (tests, the runtimes' test pad, remote players). The
// keyboard and mouse come from the window (cio_window.h feeds them while it runs its event loop).
//
// Threads: every call may come from any thread unless it says otherwise. Nothing allocates per poll.
#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ---- ids

// Switch actions: bits of libnx HidNpadButton (A=0 .. Down=15), then the stick directions 16..23 (derived from the
// sticks in a poll; keys drive them as stick deflection).
enum {
    CIO_B_A = 0, CIO_B_B, CIO_B_X, CIO_B_Y, CIO_B_STICK_L, CIO_B_STICK_R, CIO_B_L, CIO_B_R, CIO_B_ZL, CIO_B_ZR,
    CIO_B_PLUS, CIO_B_MINUS, CIO_B_LEFT, CIO_B_UP, CIO_B_RIGHT, CIO_B_DOWN,
    CIO_B_SL_LEFT = 16, CIO_B_SL_UP, CIO_B_SL_RIGHT, CIO_B_SL_DOWN, CIO_B_SR_LEFT, CIO_B_SR_UP, CIO_B_SR_RIGHT,
    CIO_B_SR_DOWN,
    CIO_ACTION_COUNT = 24
};

// Keys and mouse buttons, platform-neutral (the values of DKB Recomp's and Orbitals' input_map.h). F1, F8, F10, F11
// and Esc belong to the menu, the flight recorder and the window: no ids.
enum {
    CIO_KEY_NONE = 0,
    CIO_KEY_A, CIO_KEY_B, CIO_KEY_C, CIO_KEY_D, CIO_KEY_E, CIO_KEY_F, CIO_KEY_G, CIO_KEY_H, CIO_KEY_I, CIO_KEY_J,
    CIO_KEY_K, CIO_KEY_L, CIO_KEY_M, CIO_KEY_N, CIO_KEY_O, CIO_KEY_P, CIO_KEY_Q, CIO_KEY_R, CIO_KEY_S, CIO_KEY_T,
    CIO_KEY_U, CIO_KEY_V, CIO_KEY_W, CIO_KEY_X, CIO_KEY_Y, CIO_KEY_Z,
    CIO_KEY_0, CIO_KEY_1, CIO_KEY_2, CIO_KEY_3, CIO_KEY_4, CIO_KEY_5, CIO_KEY_6, CIO_KEY_7, CIO_KEY_8, CIO_KEY_9,
    CIO_KEY_SPACE, CIO_KEY_TAB, CIO_KEY_LSHIFT, CIO_KEY_LCTRL, CIO_KEY_UP, CIO_KEY_DOWN, CIO_KEY_LEFT, CIO_KEY_RIGHT,
    CIO_KEY_MOUSE_L, CIO_KEY_MOUSE_R, CIO_KEY_MOUSE_M, CIO_KEY_MOUSE_X1, CIO_KEY_MOUSE_X2,
    CIO_KEY_ENTER, CIO_KEY_BACKSPACE, CIO_KEY_RSHIFT, CIO_KEY_RCTRL, CIO_KEY_LALT, CIO_KEY_CAPSLOCK, CIO_KEY_INSERT,
    CIO_KEY_DELETE, CIO_KEY_HOME, CIO_KEY_END, CIO_KEY_PAGEUP, CIO_KEY_PAGEDOWN,
    CIO_KEY_F2, CIO_KEY_F3, CIO_KEY_F4, CIO_KEY_F5, CIO_KEY_F6, CIO_KEY_F7, CIO_KEY_F9, CIO_KEY_F12,
    CIO_KEY_NUM0, CIO_KEY_NUM1, CIO_KEY_NUM2, CIO_KEY_NUM3, CIO_KEY_NUM4, CIO_KEY_NUM5, CIO_KEY_NUM6, CIO_KEY_NUM7,
    CIO_KEY_NUM8, CIO_KEY_NUM9,
    CIO_KEY_NUM_ADD, CIO_KEY_NUM_SUB, CIO_KEY_NUM_MUL, CIO_KEY_NUM_DIV, CIO_KEY_NUM_DECIMAL,
    CIO_KEY_MINUS, CIO_KEY_EQUALS, CIO_KEY_LBRACKET, CIO_KEY_RBRACKET, CIO_KEY_SEMICOLON, CIO_KEY_APOSTROPHE,
    CIO_KEY_COMMA, CIO_KEY_PERIOD, CIO_KEY_SLASH, CIO_KEY_BACKSLASH, CIO_KEY_GRAVE,
    CIO_KEY_COUNT
};

// Gamepad inputs by position (SDL's names); ZL and ZR are the analog triggers past half travel.
enum {
    CIO_PAD_NONE = 0,
    CIO_PAD_SOUTH, CIO_PAD_EAST, CIO_PAD_WEST, CIO_PAD_NORTH, CIO_PAD_LSTICK, CIO_PAD_RSTICK, CIO_PAD_L, CIO_PAD_R,
    CIO_PAD_START, CIO_PAD_BACK, CIO_PAD_DPAD_LEFT, CIO_PAD_DPAD_UP, CIO_PAD_DPAD_RIGHT, CIO_PAD_DPAD_DOWN,
    CIO_PAD_ZL, CIO_PAD_ZR, CIO_PAD_LPADDLE1, CIO_PAD_RPADDLE1, CIO_PAD_LPADDLE2, CIO_PAD_RPADDLE2, CIO_PAD_TOUCHPAD,
    CIO_PAD_COUNT
};

// Which face button is Switch A: Nintendo by position (east A), Xbox by label (south A).
enum { CIO_PAD_LAYOUT_NINTENDO, CIO_PAD_LAYOUT_XBOX, CIO_PAD_LAYOUT_COUNT };
enum { CIO_PAD_LABEL_NONE, CIO_PAD_LABEL_A, CIO_PAD_LABEL_B, CIO_PAD_LABEL_X, CIO_PAD_LABEL_Y, CIO_PAD_LABEL_CROSS,
       CIO_PAD_LABEL_CIRCLE, CIO_PAD_LABEL_SQUARE, CIO_PAD_LABEL_TRIANGLE };
enum { CIO_STICK_MAX = 32767 };

// ---- bindings (input_map.cpp, pure)

enum { CIO_BINDING_MAX = 96, CIO_PAD_BINDING_MAX = 48 };
typedef struct { uint8_t key, action; } CioBinding;
typedef struct { uint8_t pad, action; } CioPadBinding;
typedef struct CioInputMap {
    CioBinding keys[CIO_BINDING_MAX];
    int nkeys;
    CioPadBinding pads[CIO_PAD_LAYOUT_COUNT][CIO_PAD_BINDING_MAX];
    int npads[CIO_PAD_LAYOUT_COUNT];
} CioInputMap;

// The standard tables: DKB Recomp's keyboard (WASD move, arrows camera, ...) and the Nintendo / Xbox pad tables. A game
// with other keys builds its own map (cio_input_map_set_keys) and hands it over as the defaults.
void cio_input_map_standard(CioInputMap *m);
void cio_input_map_set_keys(CioInputMap *m, const CioBinding *keys, int n);
// Names as the bind lines and scripts write them: actions A B X Y LCLICK RCLICK L R ZL ZR PLUS MINUS LEFT UP RIGHT
// DOWN LSTICK_LEFT ... RSTICK_DOWN; keys a-z 0-9 space ...; pads south east ... NULL for an id without one.
const char *cio_input_action_name(int action);
const char *cio_input_key_name(int key);
const char *cio_input_pad_name(int pad);
int cio_input_action_id(const char *name);   // any case; -1 for none
int cio_input_key_id(const char *name);      // CIO_KEY_NONE for none
// Replaces the bindings of action (a name) in m with list ("pad:<name>", "key:<name>", "key:default", "pad:default",
// "none", comma separated), defaults from defs. Invalid entries are logged and skipped; 1 when applied.
int cio_input_map_bind(CioInputMap *m, const CioInputMap *defs, const char *action, const char *list);
// The bind line that gives action its bindings of m: "" when they are defs' (no line needed).
void cio_input_map_line(const CioInputMap *m, const CioInputMap *defs, int action, char *out, size_t n);
int cio_input_map_keys_of(const CioInputMap *m, int action, uint8_t *out, int max);
int cio_input_map_pads_of(const CioInputMap *m, int action, int layout, uint8_t *out, int max);
int cio_input_map_set_key(CioInputMap *m, int action, int slot, int key);              // the action that lost key, -1
int cio_input_map_set_pad(CioInputMap *m, const CioInputMap *defs, int action, int layout, int pad);   // the swapped one
void cio_input_map_face_spec(const CioInputMap *m, int layout, char out[5]);   // "esnw" / "sewn" style
void cio_input_map_face_keys(const char spec[5], int nintendo_labels, char out[5]);
int cio_input_pad_layout_pick(const char *setting, int east_labelled_a);   // "nintendo", "xbox", "xbox_prompts", "auto"
uint64_t cio_input_map_pad_buttons(const CioInputMap *m, const uint8_t down[CIO_PAD_COUNT], int layout);
uint64_t cio_input_map_key_buttons(const CioInputMap *m, const uint8_t down[CIO_KEY_COUNT]);
void cio_input_map_key_stick(const CioInputMap *m, const uint8_t down[CIO_KEY_COUNT], int stick, int32_t out[2]);
// Mouse counts over dt seconds to right-stick deflection (full at 3000 / sens counts/s), up is +y.
void cio_input_mouse_stick(int32_t dx, int32_t dy, double dt_s, float sens, int32_t out[2]);
// A stick (y up) through a round dead zone of `dead` (0..0.5) with the rest rescaled to the full range.
void cio_input_pad_stick(int32_t x, int32_t y, float dead, int32_t out[2]);
// Motor value of a normalised amplitude: pow(a, curve) * strength, saturated to 0..65535.
uint16_t cio_rumble_motor(float a, float curve, float strength);

// ---- gates (pure; the input system uses them, the runtimes' tests check them)

// Minus+Plus once per hold (the menu); with menu_open every input is cleared. 1 in the poll the chord goes down.
int cio_gate_menu(int *held, int menu_open, uint64_t *buttons, int32_t sticks[4]);
int cio_gate_overlay(int *held, uint64_t *buttons);   // L3+R3 once per hold
typedef struct { uint64_t since_ns; uint32_t device; int timing, consumed, fired; } CioHoldGate;
// Minus+Plus held 500 ms on one device: 1 once per hold; the two buttons are consumed meanwhile.
int cio_gate_hold(CioHoldGate *g, uint32_t device, uint64_t now_ns, uint64_t *buttons);
// While background (the window not in front, pads not allowed there) and until nothing is held after: 1 = drop.
int cio_gate_background(int *latch, int background, int held);

// Device choice for player 1 with hot swap (DKB Recomp): a new arrival takes over, a disconnect falls back, an
// explicit preference (the device key) wins; keep = an arrival does not take over while the current one is there.
typedef struct { uint32_t id; char key[128], name[256]; } CioPadDevice;
typedef struct {
    uint32_t ids[16];
    int count, initialized, automatic, force, keep;
    uint32_t pending;
    char preferred[128];
} CioPadSelection;
uint32_t cio_pad_choose(CioPadSelection *s, const CioPadDevice *devices, int count, const char *preferred,
                        uint32_t current);

// ---- six-axis sensor (motion_fusion.cpp)

// nn::hid::SixAxisSensorState, the ABI the HID services copy out.
typedef struct {
    int64_t delta_ns, sampling;
    float acc[3], gyro[3], angle[3], dir[9];   // G, revolutions/s, revolutions, controller axes in the reference frame
    uint32_t attributes, reserved;             // bit 0 connected
} CioSixAxis;
typedef struct CioMotion CioMotion;
CioMotion *cio_motion_new(void);
void cio_motion_free(CioMotion *m);
// One sample in the Switch frame (x right, y to the top edge, z out of the face): acceleration in G as gravity reads,
// rotation in rad/s. Fused with a Mahony gravity pull (gain `gain`/s, 0.5 by default) while |a| is within 15 % of 1 G.
void cio_motion_feed(CioMotion *m, const double acc_g[3], const double gyro_rad_s[3], uint64_t now_ns);
int cio_motion_read(CioMotion *m, CioSixAxis *out, int max, uint64_t now_ns);   // newest first; 0 = none in 200 ms
void cio_motion_restart(CioMotion *m);
void cio_motion_set_gain(CioMotion *m, double gain);
// SDL sensor axes (m/s^2, rad/s; x right, y out of the face, z toward the player) to the Switch frame.
void cio_motion_axes_sdl(const float acc_ms2[3], const float gyro[3], double acc_g[3], double gyro_out[3]);

// ---- Switch HD rumble encoding (switch_rumble.cpp)

// One side's {amp_low, freq_low, amp_high, freq_high} as a Switch controller's four rumble bytes; zero amplitudes give
// the neutral 00 01 40 40.
void cio_switch_rumble_encode(const float v[4], uint8_t out[4]);
// The 10-byte packet SDL_SendGamepadEffect takes for a Switch Pro Controller or Joy-Con.
void cio_switch_rumble_packet(const float v[2][4], uint8_t out[10]);

// ---- scripted input (input_script.cpp, pure parser and scheduler)

enum { CIO_SCRIPT_WAIT_NONE, CIO_SCRIPT_WAIT_WORLD, CIO_SCRIPT_WAIT_FILE };
// One line: "[p<N> ]<tick> <button>|LSTICK x y|RSTICK x y [hold]", "@<ms> ..." on the world clock, "[time] wait
// world|file <name> [timeout_ms]". at, hold: 60 Hz ticks, or microseconds of the world clock when timed.
typedef struct {
    uint64_t at, hold, landed;
    int bit, stick, timed, player;
    int32_t x, y;
    int logged;
    int wait, seg;
    int64_t off_t, off_w, armed;
    int armed_set;
    char text[48], arg[64];
} CioScriptEv;
int cio_script_button(const char *name);   // HidNpadButton bit of a script name (A .. DOWN), -1 for none
const char *cio_script_button_name(int bit);
int cio_script_parse_line(char *line, CioScriptEv *e, char *err, size_t err_n);   // 1 event, 0 blank, -1 bad
void cio_script_link(CioScriptEv *ev, int n);
int cio_script_clock(const CioScriptEv *ev, int i, uint64_t *tick, int64_t *w);
int cio_script_wait(CioScriptEv *ev, int i, uint64_t tick, int64_t w, int met);
int cio_script_due(CioScriptEv *e, uint64_t tick, int64_t w, int mixed);
typedef struct { int total, landed, pending, waits, timeouts; uint64_t max_late_ticks; double max_late_ms; } CioScriptSummary;
CioScriptSummary cio_script_summary(const CioScriptEv *ev, int n, uint64_t tick, int64_t w, int mixed);

// ---- the input system

enum { CIO_MAX_PLAYERS = 8 };
enum {
    CIO_INPUT_SDL = 1,       // SDL3 gamepads (desktop builds)
    CIO_INPUT_PS5 = 2,       // scePad (PS5 builds)
    CIO_INPUT_SWITCH2 = 4,   // Switch 2 controllers over Bluetooth LE (Linux, Windows)
    CIO_INPUT_VIRTUAL = 8,   // virtual pads only (tests): cio_input_virtual_*
};

// What a device looks like to the application's filter and the menu.
typedef struct {
    uint32_t id;                 // the library's device id, stable while connected, never 0
    char key[128], name[256];    // key: identity for the saved preference (GUID, name hash, serial or ordinal)
    uint16_t vendor, product;
    int type;                    // SDL_GamepadType where the back end is SDL; CIO_PAD_TYPE_* otherwise
    int rumble, hd_rumble, sensors, battery_band;
    int steam_virtual;           // a Steam virtual gamepad (vendor 0x28de product 0x11ff by its own GUID)
    int switch2;                 // a Switch 2 controller over Bluetooth LE (this library's transport)
    int haptics;                 // plays HD rumble as a waveform on its actuators (DualSense; rumble_haptics)
    int player;                  // the player it plays for, -1 none
} CioDeviceInfo;
enum {   // SDL_GamepadType's values
    CIO_PAD_TYPE_UNKNOWN, CIO_PAD_TYPE_STANDARD, CIO_PAD_TYPE_XBOX360, CIO_PAD_TYPE_XBOXONE, CIO_PAD_TYPE_PS3,
    CIO_PAD_TYPE_PS4, CIO_PAD_TYPE_PS5, CIO_PAD_TYPE_SWITCH_PRO, CIO_PAD_TYPE_JOYCON_LEFT, CIO_PAD_TYPE_JOYCON_RIGHT,
    CIO_PAD_TYPE_JOYCON_PAIR
};

// Start-up data. Zero fields take the defaults in brackets.
typedef struct {
    uint32_t backends;            // CIO_INPUT_* [SDL on desktop, PS5 on the console]
    int max_players;              // 1..8 [1]
    // Player 1's device: 1 = DKB Recomp's hot swap (a new arrival takes over, the saved preference wins), 0 = the
    // first connected keeps it. Players 2.. take the next devices in connection order either way.
    int player1_hot_swap;
    // With hot swap: arrivals become player 2 while player 1's device is there (co-op). The start value;
    // cio_input_set_player1_keep changes it while the game runs (a game that asks for more players).
    int player1_keep;
    const char *preferred_device; // CioDeviceInfo.key of the saved choice ["" none]
    const CioInputMap *defaults;  // [cio_input_map_standard]
    int switch2;                  // Switch 2 over Bluetooth: 0 off, 1 on, 2 on and log every advertisement
    int ps5_pad_grace_ms;         // [2000]
    int virtual_pads;             // virtual gamepads attached at start (local multiplayer without controllers)
    int test_pad, test_axes[4];   // test_pad: one virtual pad whose sticks rest at test_axes (SDL raw, y down)
    // Scripted and recorded input; NULL for none.
    const char *script_path, *record_path, *live_path[2];
    // The clocks scripts run on: 60 Hz ticks of game time, the world clock in us (-1 before it starts), presented
    // frames. NULL: plat_now_ns based ticks, no world clock, no frames.
    uint64_t (*clock_ticks)(void *user);
    int64_t (*clock_world_us)(void *user);
    uint64_t (*clock_frames)(void *user);
    // A device that just connected: 1 play it, 0 ignore it, -1 decide at a later scan (Steam Remote Play guests).
    // NULL: every gamepad plays. guest is set for a device the filter calls a remote guest's (input_guest_pads).
    int (*device_filter)(void *user, const CioDeviceInfo *d, int *guest);
    // 1 while something else plays this player's vibration (RenHDrum): the library leaves the device alone.
    int (*rumble_claimed)(void *user, int player, uint32_t device);
    // A device of player 1 was attached (HD rumble libraries attach to the SDL_Gamepad*; NULL elsewhere) or detached.
    void (*device_attached)(void *user, int player, void *sdl_gamepad, int attached);
    void *user;
} CioInputConfig;

// Settings that change while the game runs (the menu); the runtime calls cio_input_set_options when its own setting
// version changes. Zero is not "default" here: fill every field.
typedef struct {
    int disabled;            // INPUT=none: no device input, scripts still apply
    float dead_zone;         // stick dead zone, fraction of full tilt 0..0.5
    float mouse_sens;        // mouse camera, 0 off .. 10
    char pad_layout[16];     // "auto", "nintendo", "xbox", "xbox_prompts"
    int shortcuts;           // Minus+Plus menu chord, guide button, L3+R3 overlay
    int fullscreen_hold;     // with shortcuts: Minus+Plus held 500 ms toggles fullscreen and the chord does not open the menu
    int pad_background;      // gamepads count while another window is in front
    int rumble_triggers;     // the high motor also drives the impulse triggers
    int rumble_hd;           // Switch HD packets for Switch pads (1), or two motors only (0)
    int rumble_haptics;      // HD rumble as a waveform on pads with voice-coil actuators (1), or two motors only (0)
    int motion;              // feed the six-axis sensor
    int mouse_direct;        // the runtime's direct mouse camera owns raw motion (cio_input_mouse_direct)
} CioInputOptions;
void cio_input_options_default(CioInputOptions *o);

int cio_input_start(const CioInputConfig *cfg);   // once; 1 when any back end runs (keyboard only otherwise)
void cio_input_set_options(const CioInputOptions *o);
// CioInputConfig.player1_keep from now on (taking effect at the next device scan): a runtime whose game can see more
// than one player keeps player 1's device, so a second controller joins as player 2 instead of taking player 1 over.
void cio_input_set_player1_keep(int keep);
// The bind lines in effect (CIO_ACTION_COUNT strings, NULL or "" for the defaults): rebuilds the tables when any
// changed since the last call.
void cio_input_set_binds(const char *const lines[CIO_ACTION_COUNT]);
void cio_input_map_snapshot(CioInputMap *m);
void cio_input_shutdown(void);   // stops the motion thread and the Switch 2 transport, silences every pad

// One poll of a player. Player 0 has the keyboard, the mouse camera and the script's unprefixed lines; every player
// has its gamepad, a remote keyboard and its own script lines. flags: CIO_POLL_UI ignores the text-entry and menu
// blocks (host UI). The stick direction bits 16..23 are set from the sticks.
enum { CIO_POLL_UI = 1 };
enum { CIO_ACT_MENU = 1, CIO_ACT_FULLSCREEN = 2, CIO_ACT_OVERLAY = 4 };   // CioPoll.actions: shortcuts that fired
typedef struct {
    uint64_t buttons;
    int32_t stick[4];        // lx, ly, rx, ry; -32767..32767, up +y
    uint32_t actions;
    int connected;           // the player has a device (player 0: always)
} CioPoll;
void cio_input_poll(int player, int flags, CioPoll *out);
// Bit p: player p has a device, or a script line `p<p+1>` that has not ended yet (bit 0 always); never a player past
// max_players, whose poll is not connected either.
uint32_t cio_input_player_mask(void);
int cio_input_pad_read(uint64_t *buttons, int32_t stick[2]);   // player 1's gamepad alone (menus); 0 without one

// Blocks: the text entry (cio_swkbd) and the in-game menu each hold the game's input; after they close nothing
// reaches the game until every button and direction is released.
void cio_input_block(int on);
void cio_input_menu(int open);
int cio_input_cursor_allowed(void);

// Devices and the menu's information.
int cio_input_devices(CioDeviceInfo *out, int max);   // snapshot of connected devices
void cio_input_selection_changed(const char *preferred_key);   // the menu picked player 1's device
int cio_input_selection_automatic(void);
int cio_input_device_of(int player, CioDeviceInfo *out);   // 0 without one
int cio_input_pad_layout(void);       // player 1's layout in effect, -1 without a pad
int cio_input_pad_label(int pad);     // label on face button pad (CIO_PAD_SOUTH..NORTH) of player 1's pad
int cio_input_last_device(void);      // CIO_LAST_KEYBOARD / CIO_LAST_PAD: what player 1 used last
enum { CIO_LAST_KEYBOARD = 1, CIO_LAST_PAD = 2 };
int cio_input_sony_pad_present(int wait_ms);   // a PlayStation pad is connected (waits up to wait_ms for a list)
int cio_input_battery(int player, int *mv);     // Switch 2 BLE pads: band 1..3, 0 unknown
// The menu's remapping capture: reset takes what is held as the start; then CIO_CAPTURE_KEY / _PAD with *id, or
// _CANCEL for Esc.
enum { CIO_CAPTURE_NONE, CIO_CAPTURE_KEY, CIO_CAPTURE_PAD, CIO_CAPTURE_CANCEL };
int cio_input_capture(int reset, int *id);

// Remote keyboards (a Remote Play guest's keys): a player fed by keys instead of a gamepad.
int cio_input_remote_attach(void);   // the player, -1 when none is free
void cio_input_remote_detach(int player);
void cio_input_remote_key(int player, int key, int down);
int cio_input_key_of_usb(int usage);   // CIO_KEY_* of a USB HID keyboard usage (page 7), 0 for none
int cio_input_guest_pads(void);         // players on devices the filter called a guest's

// Rumble. low/high 0..65535 for ms; v[side] = {amp_low, freq_low, amp_high, freq_high} (curve and strength applied).
// _hd sends a Switch HD packet to a Switch Pro Controller / Joy-Con (rumble_hd on), _stream feeds every value the game
// sets to a Switch 2 BLE controller or to a pad playing it as a waveform (a DualSense on the PS5, rumble_haptics on).
// Each returns 1 if the player's device took it; a device takes one kind at a time. Call _stream for every player
// with every value and the two-motor call too: a haptic pad takes the stream once it has started it and the motors
// until then, and again after its stream failed or rumble_haptics was turned off.
// One value, every device: the library plays it the best way the player's device can, so a runtime that has a full
// HD value needs this call alone. The waveform takes the whole value (voice coils, Switch 2 BLE), else a Switch pad
// takes an HD packet, else the two motors do, the stronger side driving each band through curve and strength (as
// cio_rumble_motor applies them). Returns 1 if any of them took it. The three calls below stay for runtimes that
// have motor values of their own, or that drive one path on purpose.
int cio_input_rumble_value(int player, const float v[2][4], uint32_t ms, float curve, float strength);
int cio_input_rumble(int player, uint16_t low, uint16_t high, uint32_t ms);
int cio_input_rumble_hd(int player, const float v[2][4], uint32_t ms);
int cio_input_rumble_stream(int player, const float v[2][4]);

// Motion: the player's fusion, fed at 250 Hz by the motion thread while its device has a gyro and an accelerometer.
CioMotion *cio_input_motion(int player);
void cio_input_motion_start(void);

// Scripts: a ctl line ("<ticks from now> <button> [hold]", 1 when queued), a file the game opened (wait file), the
// exit report.
int cio_input_script_inject(const char *line);
void cio_input_file_opened(const char *path);
void cio_input_script_report(void);

// Mouse: the direct camera's raw motion in degrees (sens * 0.064 per count), 0 while not captured.
int cio_input_mouse_direct(float degrees[2]);
int cio_input_mouse_direct_recent(void);
uint32_t cio_input_key_char(int key);   // the character on a punctuation key in the layout in use
int cio_input_flight_key(void);         // F8 held while the window is in front
void cio_input_cursor_suspend(int on);  // released around a window mode change
int cio_input_cursor_released(void);

// Virtual pads (tests, and the runtimes' test pad): a device with buttons by position and raw axes (SDL scale, y down).
uint32_t cio_input_virtual_attach(const char *name, uint16_t vendor, uint16_t product, int east_labelled_a);
void cio_input_virtual_set(uint32_t id, const uint8_t down[CIO_PAD_COUNT], const int16_t axes[6]);
void cio_input_virtual_motion(uint32_t id, const float acc_ms2[3], const float gyro[3]);   // SDL axes
void cio_input_virtual_detach(uint32_t id);
// The last rumble a virtual pad got (tests).
void cio_input_virtual_rumble(uint32_t id, uint16_t *low, uint16_t *high, uint8_t hd_packet[10], int *hd_count);
// A virtual pad with a DualSense's ids (054c:0ce6) takes the stream as a haptic pad does: the values it streamed so
// far; fail >= 0 sets whether its stream fails from now on (the console back end's fallback), -1 leaves it (tests).
int cio_input_virtual_stream(uint32_t id, int fail);

// Keyboard and mouse as the window feeds them (window thread); tests call them directly.
void cio_input_key_event(int key, int down);
void cio_input_escape_event(int down, int repeat);
void cio_input_mouse_motion(float dx, float dy);
void cio_input_mouse_button(int key, int down);
void cio_input_focus_event(int in);

#ifdef __cplusplus
}
#endif
