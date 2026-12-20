// SPDX-License-Identifier: GPL-3.0-or-later
// nn::hid on the host's controllers (CradleKit io/input, cio_input): the npad, touch screen, gesture, six-axis sensor
// and vibration calls a game makes, answered without the hid service. The model is DKB Recomp's runtime/ov_input.c
// @ 465a0f1 (from MacNativeGames games/totk/runtime/input.c and hid_feedback.c @ b75be8cf, MIT, Copyright (c) 2026
// MacNativeGames contributors) and nxnative's dm/host/hle_hid.c (MIT, Copyright (c) 2026 seedds), whose state layouts
// follow libnx HID.
//
// Player 1 is always connected: docked (the default) as the full-key controller on No.1 (id 0, style bit 0), handheld
// (OPERATION_MODE=handheld) as the handheld controller (id 0x20, style bit 1). Its state is cio_input_poll's player 0
// (gamepad and keyboard). Touch screen, gestures, mouse and keyboard report nothing; the six-axis sensor is the
// gamepad's fusion when it has one, else at rest lying flat; the two vibration devices play on the gamepad's motors.
//
// More players (players_cap): player N (cio_input_poll's player N - 1: its gamepad, remote keyboard or script lines
// `pN`) is the full-key controller on No.N (id N - 1) only once the game or the settings ask for N players, so a
// single-player game sees one controller whatever is plugged in, as before multiple players. The ask is the controller
// applet (ShowControllerSupport: its player_count_max, 1 in single mode) or INPUT_PLAYERS=N (1..8, default 1). When the
// applet grants two or more players player 1 moves from the handheld id to No.1, as on the console.
// Player 1's controller: a single-player game lets a newly connected one take player 1 over (io's hot swap); once the
// game or the settings ask for more than one player, player 1 keeps its controller and the next one joins as player 2
// (cio_input_set_player1_keep), so the controllers keep their players in the order they connected. Without that the
// PS5's second signed-in user took player 1 and the first user's pad moved to player 2.
// Configuration calls (hold type, assignment modes, communication mode, fusion parameters) are recorded where a getter
// reads them back and are otherwise accepted.
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "cfg.h"
#include "cradleio/cio.h"
#include "cradleio/cio_input.h"
#include "host.h"
#include "ov.h"
#include "platform.h"

enum { STYLE_FULL_KEY = 1u << 0, STYLE_HANDHELD = 1u << 1, STYLE_JOY_DUAL = 1u << 2 };
enum { STYLE_INDEX_FULL_KEY = 3, STYLE_INDEX_HANDHELD = 4 };
enum { ATTR_CONNECTED = 1u << 0, ATTR_WIRED = 1u << 1 };
enum { ID_HANDHELD = 0x20, BIT_HANDHELD = 8 };

// NpadFullKeyState, NpadHandheldState, NpadJoy*State: one 0x28-byte layout
typedef struct { int64_t sampling; uint64_t buttons; int32_t lx, ly, rx, ry; uint32_t attributes, pad; } NpadState;
_Static_assert(sizeof(NpadState) == 0x28, "NpadState");
typedef struct { float amp_low, freq_low, amp_high, freq_high; } VibrationValue;
typedef struct { uint32_t type, position; } VibrationDeviceInfo;   // 1 linear resonant actuator; 0 left, 1 right

static PlatMutex lock = PLAT_MUTEX_INIT;
static uint32_t supported_styles = STYLE_FULL_KEY | STYLE_HANDHELD;
static uint32_t supported_ids = ~0u, disconnected;   // bits 0..7: npad ids 0..7, bit 8: handheld
static int multi;                                     // ShowControllerSupport granted two or more players
// The npad players the game may see (No.1..No.players_cap): INPUT_PLAYERS (default 1) until the controller applet runs,
// then the applet's player_count_max (1 in single mode). SetSupportedNpadIdType is no ask: single-player games list
// every id there as boilerplate.
static int players_cap = 1;
static int8_t assigned[CIO_MAX_PLAYERS] = {0, 1, 2, 3, 4, 5, 6, 7};
static uint64_t style_events[BIT_HANDHELD + 1];       // BindNpadStyleSetUpdateEvent's event per npad id (as id_bit)
static int32_t hold_type = 1, comm_mode, handheld_mode;   // hold type 1: horizontal (the SDK's default)
static int64_t sampling = 1;

static int on_handheld(void) { return ov_handheld() && !multi; }
static uint32_t pad_id(void) { return on_handheld() ? ID_HANDHELD : 0; }
static uint32_t pad_style(void) { return on_handheld() ? STYLE_HANDHELD : STYLE_FULL_KEY; }
static uint32_t style_index(void) { return on_handheld() ? STYLE_INDEX_HANDHELD : STYLE_INDEX_FULL_KEY; }
static int id_bit(uint32_t id) { return id == ID_HANDHELD ? BIT_HANDHELD : id < CIO_MAX_PLAYERS ? (int)id : -1; }

// ---- the input library: started on the first hid call
static void io_log(void *user, const char *line) { (void)user, rt_log("%s", line); }
static void io_fatal(void *user, const char *line) { (void)user, rt_fatal("%s", line); }

static void hooks_once(void *arg) {
    (void)arg;
    static const CioHooks hooks = {io_log, io_fatal, NULL};
    cio_set_hooks(&hooks);
}

// The I/O library's log and fatal hooks (rt_log, rt_fatal), once, before its first call (hid, audio).
void hos_io_hooks(void) {
    static PlatOnce once = PLAT_ONCE_INIT;
    plat_once(&once, hooks_once, NULL);
}

uint64_t frame_step_ticks(void);   // nvn/present.c
int64_t frame_step_world_us(void);

// The scripted input's clocks: game time since the first present (present.c), 60 Hz ticks and microseconds
static uint64_t script_ticks(void *user) {
    (void)user;
    return frame_step_ticks();
}
static int64_t script_world_us(void *user) {
    (void)user;
    return frame_step_world_us();
}

static void start_once(void *arg) {
    (void)arg;
    hos_io_hooks();
    const char *n = cfg_get("INPUT_PLAYERS");
    int cap = n ? atoi(n) : 1;
    if (cap < 1 || cap > CIO_MAX_PLAYERS) {
        if (n) rt_log("hid: INPUT_PLAYERS=%s is not 1..%d: 1 player", n, CIO_MAX_PLAYERS);
        cap = 1;
    }
    CioInputConfig cfg = {0};
    cfg.max_players = CIO_MAX_PLAYERS;   // the input system keeps every player; players_cap decides what the game sees
    cfg.player1_hot_swap = 1;
    cfg.player1_keep = cap > 1;          // more players asked for: a second controller joins as player 2
    cfg.script_path = cfg_get("INPUT_SCRIPT");
    cfg.clock_ticks = script_ticks, cfg.clock_world_us = script_world_us;   // game time: scripts replay the same
    int real = cio_input_start(&cfg);
    CioInputOptions o;
    cio_input_options_default(&o);
    o.disabled = cfg_get("INPUT") && !strcmp(cfg_get("INPUT"), "none");
    // MOUSE_CAMERA (cfg.c): io's mouse camera captures and hides the cursor while the window has the focus; a Switch game
    // has no mouse, so it stays off (the cursor moves freely in and out of the window) unless the port or the player
    // gives it a sensitivity
    o.mouse_sens = (float)cfg_double("MOUSE_CAMERA");
    o.pad_background = cfg_bool("PAD_BACKGROUND");   // out of focus a controller's presses go to the other window
    cio_input_set_options(&o);
    plat_mutex_lock(&lock);
    players_cap = cap;
    plat_mutex_unlock(&lock);
    rt_log("hid: %s, player 1 %s (id %#x), up to %d player%s until the game asks for more", real ? "gamepads and keyboard"
           : "keyboard only", ov_handheld() ? "handheld" : "full-key", pad_id(), cap, cap > 1 ? "s" : "");
}

static void start(void) {
    static PlatOnce once = PLAT_ONCE_INIT;
    plat_once(&once, start_once, NULL);
}

static const uint32_t *need_id(Cpu *c, int i, const char *fn) {
    const uint32_t *id = arg_p(c, i);
    if (!id) rt_fatal_guest(c, "hid: %s with a null id", fn);
    return id;
}

static void styles_changed(void);

// A button (not a stick) held by player p now: a disconnected controller connects again on a press, as a real one does.
static int pressing(int p) {
    CioPoll poll;
    cio_input_poll(p, 0, &poll);
    return (poll.buttons & 0xffffu) != 0;   // HidNpadButton A .. Down; bits 16.. are stick directions
}

// The player (0..CIO_MAX_PLAYERS-1) connected on npad id, or -1 if none. A controller the game disconnected
// (DisconnectNpad) stays disconnected until its player presses a button.
static int id_player(uint32_t id, uint32_t *style) {
    start();
    uint32_t mask = cio_input_player_mask();
    plat_mutex_lock(&lock);
    int bit = id_bit(id), hh = on_handheld();
    int slot = hh ? (id == ID_HANDHELD ? 0 : -1) : (id < (uint32_t)players_cap ? (int)id : -1);
    int p = -1, off = 0;
    if (slot >= 0 && bit >= 0 && (supported_ids >> bit & 1)) {
        int cand = assigned[slot];
        if (cand >= 0 && cand < CIO_MAX_PLAYERS && (mask >> cand & 1)) p = cand, off = disconnected >> bit & 1;
    }
    plat_mutex_unlock(&lock);
    if (off) {
        if (!pressing(p)) return -1;
        plat_mutex_lock(&lock);
        disconnected &= ~(1u << bit);
        plat_mutex_unlock(&lock);
        rt_log("hid: controller %#x connected again by a button press", id);
        styles_changed();
    }
    if (p >= 0 && style) *style = hh ? STYLE_HANDHELD : STYLE_FULL_KEY;
    return p;
}

// The state of a player now, a new sampling number per read.
static void poll(int player, int handheld, NpadState *s) {
    start();
    CioPoll p;
    cio_input_poll(player, 0, &p);
    plat_mutex_lock(&lock);
    s->sampling = sampling++;
    plat_mutex_unlock(&lock);
    s->buttons = p.buttons;
    s->lx = p.stick[0], s->ly = p.stick[1], s->rx = p.stick[2], s->ry = p.stick[3];
    s->attributes = ATTR_CONNECTED | (handheld ? ATTR_WIRED : 0);
    s->pad = 0;
}

// void InitializeNpad() / InitializeTouchScreen() / InitializeGesture()
static void ov_init(Cpu *c) { (void)c, start(); }
// void SetSupportedNpadStyleSet(NpadStyleSet) / NpadStyleSet GetSupportedNpadStyleSet()
static void ov_set_styles(Cpu *c) {
    plat_mutex_lock(&lock);
    supported_styles = (uint32_t)arg_x(c, 0);
    plat_mutex_unlock(&lock);
}
static void ov_get_styles(Cpu *c) { ret_x(c, supported_styles); }
// void SetSupportedNpadIdType(const NpadIdType *, size_t)
static void ov_supported_ids(Cpu *c) {
    const uint32_t *ids = arg_p(c, 0);
    uint64_t n = arg_x(c, 1);
    if (!ids || !n || n > 10) return;
    uint32_t m = 0;
    for (uint64_t i = 0; i < n; i++) {
        int bit = id_bit(ids[i]);
        if (bit >= 0) m |= 1u << bit;
    }
    plat_mutex_lock(&lock);
    supported_ids = m;
    plat_mutex_unlock(&lock);
}
// NpadStyleSet GetNpadStyleSet(const NpadIdType &id): the connected controller's style, as the hardware reports it.
// It is not masked with the supported style set: a game whose set lacks the style still reads the controller it has,
// as before multiple players (a mask would read the only controller as none).
static void ov_style_set(Cpu *c) {
    uint32_t style = 0;
    int p = id_player(*need_id(c, 0, "GetNpadStyleSet"), &style);
    ret_x(c, p >= 0 ? style : 0);
}

// GetNpadState(<State> *out, const NpadIdType &id) and GetNpadStates(<State> *out, int count, const NpadIdType &id):
// want is the overload's style (0 for the Joy-Con overloads, never connected); one state, the newest.
static void npad_state(Cpu *c, uint32_t want, int many) {
    NpadState *out = arg_p(c, 0);
    int count = many ? (int)arg_x(c, 1) : 1;
    const uint32_t *id = need_id(c, many ? 2 : 1, "GetNpadState");
    if (!out || count <= 0) { if (many) ret_x(c, 0); return; }
    NpadState s = {0};
    uint32_t style = 0;
    int p = want ? id_player(*id, &style) : -1;
    if (p >= 0 && want == style) poll(p, style == STYLE_HANDHELD, &s);   // the style GetNpadStyleSet reports
    else s.sampling = sampling;
    *out = s;
    hos_mark_output(out, sizeof *out);
    if (many) ret_x(c, 1);
}
static void ov_state_full_key(Cpu *c) { npad_state(c, STYLE_FULL_KEY, 0); }
static void ov_state_handheld(Cpu *c) { npad_state(c, STYLE_HANDHELD, 0); }
static void ov_state_joy(Cpu *c) { npad_state(c, 0, 0); }
static void ov_states_full_key(Cpu *c) { npad_state(c, STYLE_FULL_KEY, 1); }
static void ov_states_handheld(Cpu *c) { npad_state(c, STYLE_HANDHELD, 1); }
static void ov_states_joy(Cpu *c) { npad_state(c, 0, 1); }

// Hold type, assignment and communication modes: kept for their getters
static void ov_set_hold(Cpu *c) { hold_type = (int32_t)arg_x(c, 0); }
static void ov_get_hold(Cpu *c) { ret_x(c, (uint32_t)hold_type); }
static void ov_set_comm(Cpu *c) { comm_mode = (int32_t)arg_x(c, 0); }
static void ov_get_comm(Cpu *c) { ret_x(c, (uint32_t)comm_mode); }
static void ov_set_handheld_mode(Cpu *c) { handheld_mode = (int32_t)arg_x(c, 0); }
static void ov_get_handheld_mode(Cpu *c) { ret_x(c, (uint32_t)handheld_mode); }
static void ov_joy_assignment(Cpu *c) { (void)c, ret_x(c, 0); }   // NpadJoyAssignmentMode: dual
static void ov_void(Cpu *c) { (void)c; }
static void ov_result_ok(Cpu *c) { ret_x(c, 0); }
// bool SetNpadJoyAssignmentModeSingle(NpadIdType *out, const NpadIdType &, NpadJoyDeviceType): no Joy-Con to split
static void ov_single_out(Cpu *c) { ret_x(c, 0); }
// u64 GetPlayerLedPattern(const NpadIdType &): the console's player LEDs, bit 0 the first LED: players 1-4 light the
// first one to four, players 5-8 1+4, 1+3, 1+3+4, 2+3. The handheld id shows player 1's; other ids none.
static void ov_led(Cpu *c) {
    static const uint8_t pattern[CIO_MAX_PLAYERS] = {0x1, 0x3, 0x7, 0xf, 0x9, 0x5, 0xd, 0x6};
    uint32_t id = *need_id(c, 0, "GetPlayerLedPattern");
    ret_x(c, id < CIO_MAX_PLAYERS ? pattern[id] : id == ID_HANDHELD ? 0x1 : 0);
}
// void SwapNpadAssignment(const NpadIdType &, const NpadIdType &)
static void ov_swap(Cpu *c) {
    uint32_t a = *need_id(c, 0, "SwapNpadAssignment"), b = *need_id(c, 1, "SwapNpadAssignment");
    if (a >= CIO_MAX_PLAYERS || b >= CIO_MAX_PLAYERS) return;
    plat_mutex_lock(&lock);
    int8_t t = assigned[a];
    assigned[a] = assigned[b], assigned[b] = t;
    plat_mutex_unlock(&lock);
}
// The connections changed (a controller connected or disconnected, or player 1 moved between the handheld id and
// No.1): every bound style-set update event is signalled, and the game reads the style sets again.
static void styles_changed(void) {
    uint64_t ev[BIT_HANDHELD + 1];
    plat_mutex_lock(&lock);
    memcpy(ev, style_events, sizeof ev);
    plat_mutex_unlock(&lock);
    for (int i = 0; i <= BIT_HANDHELD; i++)
        if (ev[i]) kern_signal_system_event(ev[i]);
}

// void DisconnectNpad(const NpadIdType &): No.1..No.8 until the player presses a button (id_player) or the controller
// applet runs; the handheld controller cannot be disconnected (its Joy-Con are on the rails), so that id is ignored.
static void ov_disconnect(Cpu *c) {
    uint32_t id = *need_id(c, 0, "DisconnectNpad");
    int bit = id_bit(id);
    if (bit < 0 || id == ID_HANDHELD) return;
    plat_mutex_lock(&lock);
    int changed = !(disconnected >> bit & 1);
    disconnected |= 1u << bit;
    plat_mutex_unlock(&lock);
    if (changed) styles_changed();
}
// Result GetNpadControllerColor(NpadControllerColor *main[, *sub], const NpadIdType &): a dark grey controller
static void ov_color(Cpu *c) {
    uint32_t *m = arg_p(c, 0);
    if (m) m[0] = 0xff323232u, m[1] = 0xff0f0f0fu;
    hos_mark_output(m, 2 * sizeof *m);
    ret_x(c, 0);
}
static void ov_color2(Cpu *c) {
    uint32_t *l = arg_p(c, 0), *r = arg_p(c, 1);
    if (l) l[0] = 0xff323232u, l[1] = 0xff0f0f0fu;
    if (r) r[0] = 0xff323232u, r[1] = 0xff0f0f0fu;
    hos_mark_output(l, 2 * sizeof *l);
    hos_mark_output(r, 2 * sizeof *r);
    ret_x(c, 0);
}
// void BindNpadStyleSetUpdateEvent(const NpadIdType &, os::SystemEventType *, os::EventClearMode): signalled at once,
// for the connection the game finds at start, and again whenever the connections change (styles_changed)
static void ov_bind_style_event(Cpu *c) {
    int bit = id_bit(*need_id(c, 0, "BindNpadStyleSetUpdateEvent"));
    uint64_t ev = arg_x(c, 1);
    if (!ev) return;
    kern_bind_system_event(c, ev, (int)arg_x(c, 2) == 1);
    if (bit >= 0) {
        plat_mutex_lock(&lock);
        style_events[bit] = ev;
        plat_mutex_unlock(&lock);
    }
    kern_signal_system_event(ev);
}

// Result ShowControllerSupport([ControllerSupportResultInfo *out,] const ControllerSupportArg &): the controllers are
// already connected; the applet returns at once with the contiguous connected players up to the arg's maximum, one in
// single mode (as the console's applet disconnects the controllers past it), and that maximum becomes players_cap.
// ControllerSupportArgHeader {s8 player_count_min, player_count_max; bool take_over, left_justify, permit_joy_dual,
// single_mode, identification_color}; ControllerSupportResultInfo {s8 players; u32 id}.
static void controller_support(Cpu *c, uint8_t *out, const int8_t *arg) {
    start();
    int single = arg && arg[5];
    int lo = arg && arg[0] >= 1 ? arg[0] : 1;
    int hi = arg && arg[1] >= 1 && arg[1] <= CIO_MAX_PLAYERS ? arg[1] : CIO_MAX_PLAYERS;
    if (single) lo = hi = 1;
    uint32_t mask = cio_input_player_mask();
    int have = 0;
    while (have < hi && (mask >> have & 1)) have++;
    int players = have >= lo ? have : 0;
    plat_mutex_lock(&lock);
    int changed = 0;
    if (players) {
        int a = players_cap < hi ? players_cap : hi, b = players_cap < hi ? hi : players_cap;
        uint32_t shown = mask & ((1u << b) - 1) & ~((1u << a) - 1);   // connected players the new cap shows or hides
        changed = multi != (players > 1) || disconnected || shown;
        multi = players > 1, disconnected = 0, players_cap = hi;
    }
    uint32_t id = pad_id();
    plat_mutex_unlock(&lock);
    // the ask itself, granted or not: a game waiting for its second player must not lose player 1 to that controller
    cio_input_set_player1_keep(hi > 1);
    if (changed) styles_changed();
    rt_log("hid: controller applet asks for %d-%d players%s, %d connected -> %d players", lo, hi,
           single ? " (single mode)" : "", have, players);
    if (out) {
        memset(out, 0, 8);
        out[0] = (uint8_t)players;
        memcpy(out + 4, &id, 4);
        hos_mark_output(out, 8);
    }
    ret_x(c, 0);
}
static void ov_controller_support(Cpu *c) { controller_support(c, arg_p(c, 0), arg_p(c, 1)); }
static void ov_controller_support_arg(Cpu *c) { controller_support(c, NULL, arg_p(c, 0)); }

// ---- touch screen and gestures: nothing is touched
// GetTouchScreenState<N>(TouchScreenState<N> *out) and GetTouchScreenStates<N>(out, int count) for N = 1..16: the
// state is {s64 sampling; s32 count; pad; TouchState touches[N]}, and only the header is written (count 0).
static void touch_header(void *p) {
    if (!p) return;
    int64_t h[2] = {sampling, 0};
    memcpy(p, h, sizeof h);
    hos_mark_output(p, sizeof h);
}
static void ov_touch_state(Cpu *c) { touch_header(arg_p(c, 0)); }
static void ov_touch_states(Cpu *c) {
    if ((int)arg_x(c, 1) <= 0) { ret_x(c, 0); return; }
    touch_header(arg_p(c, 0));
    ret_x(c, 1);
}
static void ov_none(Cpu *c) { ret_x(c, 0); }   // GetGestureStates: none

// ---- six-axis sensor: handles {u8 style index, u8 npad id, u8 device index}
static uint32_t handle_of(uint32_t id, uint32_t device) { return style_index() | (id & 0xff) << 8 | device << 16; }

// int GetSixAxisSensorHandles(SixAxisSensorHandle *out, int count, const NpadIdType &, NpadStyleSet)
static void ov_six_handles(Cpu *c) {
    uint32_t *out = arg_p(c, 0);
    int count = (int)arg_x(c, 1);
    uint32_t id = *need_id(c, 2, "GetSixAxisSensorHandles");
    if (!out || count <= 0 || id_player(id, NULL) < 0) { ret_x(c, 0); return; }
    out[0] = handle_of(id, 2);
    hos_mark_output(out, sizeof *out);
    ret_x(c, 1);
}

// The sensor lying flat at rest: 1 G down the z axis, no rotation, the identity direction.
static void six_rest(CioSixAxis *s) {
    memset(s, 0, sizeof *s);
    s->acc[2] = -1.0f;
    s->dir[0] = s->dir[4] = s->dir[8] = 1.0f;
    s->attributes = 1;
}

static int six_read(const uint32_t *h, CioSixAxis *out, int max) {
    start();
    int player = h ? id_player((*h >> 8) & 0xff, NULL) : 0;
    CioMotion *m = player >= 0 ? cio_input_motion(player) : NULL;
    int token = m && max > 0 ? plat_mirror_prewrite(out, (uint64_t)max * sizeof *out) : 0;
    int n = m ? cio_motion_read(m, out, max, plat_now_ns()) : 0;
    plat_mirror_native_end(token, out, n > 0 ? (uint64_t)n * sizeof *out : 0);
    if (n <= 0) {
        six_rest(out);
        out->sampling = sampling;
        hos_mark_output(out, sizeof *out);
        n = 1;
    }
    return n;
}

// void GetSixAxisSensorState(SixAxisSensorState *out, const SixAxisSensorHandle &) / int GetSixAxisSensorStates(out,
// int count, handle)
static void ov_six_state(Cpu *c) {
    CioSixAxis *out = arg_p(c, 0);
    if (out) six_read(arg_p(c, 1), out, 1);
}
static void ov_six_states(Cpu *c) {
    CioSixAxis *out = arg_p(c, 0);
    int count = (int)arg_x(c, 1);
    ret_x(c, out && count > 0 ? (uint64_t)six_read(arg_p(c, 2), out, count < 32 ? count : 32) : 0);
}
static void ov_six_start(Cpu *c) { (void)c, start(), cio_input_motion_start(); }
static void ov_true(Cpu *c) { ret_x(c, 1); }   // IsSixAxisSensorAtRest, IsSixAxisSensorFusionEnabled
// void GetSixAxisSensorFusionParameters(float *revise_power, float *revise_range, handle): the SDK's defaults
static void ov_fusion_params(Cpu *c) {
    float *p = arg_p(c, 0), *r = arg_p(c, 1);
    if (p) *p = 0.03f;
    if (r) *r = 0.4f;
    hos_mark_output(p, sizeof *p);
    hos_mark_output(r, sizeof *r);
}
static void ov_zero_drift(Cpu *c) { ret_x(c, 1); }   // GyroscopeZeroDriftMode: standard

// ---- vibration: handles as above, device 0 left and 1 right, played on the gamepad's two motors
// int GetVibrationDeviceHandles(VibrationDeviceHandle *out, int count, const NpadIdType &, NpadStyleSet)
static void ov_vib_handles(Cpu *c) {
    uint32_t *out = arg_p(c, 0);
    int count = (int)arg_x(c, 1);
    uint32_t id = *need_id(c, 2, "GetVibrationDeviceHandles");
    if (!out || count <= 0 || id_player(id, NULL) < 0) { ret_x(c, 0); return; }
    int n = count < 2 ? count : 2;
    for (int i = 0; i < n; i++) out[i] = handle_of(id, (uint32_t)i);
    hos_mark_output(out, (size_t)n * sizeof *out);
    ret_x(c, (uint64_t)n);
}
static void ov_vib_info(Cpu *c) {
    VibrationDeviceInfo *out = arg_p(c, 0);
    const uint32_t *h = arg_p(c, 1);
    if (out) out->type = 1, out->position = h ? (*h >> 16 & 1) : 0;
    hos_mark_output(out, sizeof *out);
}

#define RUMBLE_CURVE 0.6f      // a Switch amplitude is felt further up the motors' range
#define RUMBLE_STRENGTH 1.3f

static VibrationValue vib_last[CIO_MAX_PLAYERS][2];
static float clamp01(float v) { return v > 0 ? (v < 1 ? v : 1) : 0; }   // NaN -> 0

// Both sides as the game set them, then the two motors: a pad with voice-coil actuators (a DualSense) plays the two
// bands as a waveform and leaves its motors alone, while every other pad -- and that one until its stream starts, or
// once it fails or rumble_haptics goes off -- takes the heavy (low band) and light (high band) motor, the stronger
// side driving each. Only the motor call carries a duration: every send lasts 250 ms, renewed while the game keeps
// sending, so the pad stops by itself when it stops; the waveform fades on its own once no value arrives.
static void vib_send(Cpu *c) {
    const uint32_t *h = arg_p(c, 0);
    const VibrationValue *v = arg_p(c, 1);
    if (!h || !v) return;
    int player = id_player((*h >> 8) & 0xff, NULL);
    if (player < 0 || player >= CIO_MAX_PLAYERS) return;
    int side = *h >> 16 & 1;
    plat_mutex_lock(&lock);
    vib_last[player][side] = *v;
    const VibrationValue both[2] = {vib_last[player][0], vib_last[player][1]};
    plat_mutex_unlock(&lock);
    const float stream[2][4] = {
        {clamp01(both[0].amp_low), both[0].freq_low, clamp01(both[0].amp_high), both[0].freq_high},
        {clamp01(both[1].amp_low), both[1].freq_low, clamp01(both[1].amp_high), both[1].freq_high}};
    const int on = stream[0][0] > 0 || stream[1][0] > 0 || stream[0][2] > 0 || stream[1][2] > 0;
    start();
    // RUMBLE_CURVE and RUMBLE_STRENGTH shape what a Switch amplitude feels like on a two-motor pad; which device
    // plays the value, and how, is the input library's to decide.
    cio_input_rumble_value(player, stream, on ? 250 : 0, RUMBLE_CURVE, RUMBLE_STRENGTH);
}
static void ov_vib_send(Cpu *c) { vib_send(c); }
// void GetActualVibrationValue(VibrationValue *out, const VibrationDeviceHandle &): the last value sent
static void ov_vib_actual(Cpu *c) {
    VibrationValue *out = arg_p(c, 0);
    const uint32_t *h = arg_p(c, 1);
    if (!out) return;
    int player = h ? id_player((*h >> 8) & 0xff, NULL) : 0;
    if (player < 0 || player >= CIO_MAX_PLAYERS) player = 0;
    plat_mutex_lock(&lock);
    VibrationValue v = vib_last[player][h ? (*h >> 16 & 1) : 0];
    plat_mutex_unlock(&lock);
    *out = v.freq_low || v.freq_high ? v : (VibrationValue){0, 160, 0, 320};
    hos_mark_output(out, sizeof *out);
}

#define HID(sym, fn) HOST_OVERRIDE("_ZN2nn3hid" sym, fn)
HID("14InitializeNpadEv", ov_init);
HID("21InitializeTouchScreenEv", ov_init);
HID("17InitializeGestureEv", ov_init);
HID("24SetSupportedNpadStyleSetENS_4util10BitFlagSetILi32ENS0_12NpadStyleTagEEE", ov_set_styles);
HID("24GetSupportedNpadStyleSetEv", ov_get_styles);
HID("22SetSupportedNpadIdTypeEPKjm", ov_supported_ids);
HID("15GetNpadStyleSetERKj", ov_style_set);
HID("12GetNpadStateEPNS0_16NpadFullKeyStateERKj", ov_state_full_key);
HID("12GetNpadStateEPNS0_17NpadHandheldStateERKj", ov_state_handheld);
HID("12GetNpadStateEPNS0_16NpadJoyDualStateERKj", ov_state_joy);
HID("12GetNpadStateEPNS0_16NpadJoyLeftStateERKj", ov_state_joy);
HID("12GetNpadStateEPNS0_17NpadJoyRightStateERKj", ov_state_joy);
HID("13GetNpadStatesEPNS0_16NpadFullKeyStateEiRKj", ov_states_full_key);
HID("13GetNpadStatesEPNS0_17NpadHandheldStateEiRKj", ov_states_handheld);
HID("13GetNpadStatesEPNS0_16NpadJoyDualStateEiRKj", ov_states_joy);
HID("13GetNpadStatesEPNS0_16NpadJoyLeftStateEiRKj", ov_states_joy);
HID("13GetNpadStatesEPNS0_17NpadJoyRightStateEiRKj", ov_states_joy);
HID("18SetNpadJoyHoldTypeENS0_15NpadJoyHoldTypeE", ov_set_hold);
HID("18GetNpadJoyHoldTypeEv", ov_get_hold);
HID("24SetNpadCommunicationModeENS0_21NpadCommunicationModeE", ov_set_comm);
HID("24GetNpadCommunicationModeEv", ov_get_comm);
HID("29SetNpadHandheldActivationModeENS0_26NpadHandheldActivationModeE", ov_set_handheld_mode);
HID("29GetNpadHandheldActivationModeEv", ov_get_handheld_mode);
HID("20GetNpadJoyAssignmentERKj", ov_joy_assignment);
HID("28SetNpadJoyAssignmentModeDualERKj", ov_void);
HID("30SetNpadJoyAssignmentModeSingleERKj", ov_void);
HID("30SetNpadJoyAssignmentModeSingleERKjNS0_17NpadJoyDeviceTypeE", ov_void);
HID("30SetNpadJoyAssignmentModeSingleEPjRKjNS0_17NpadJoyDeviceTypeE", ov_single_out);
HID("23MergeSingleJoyAsDualJoyERKjS2_", ov_result_ok);
HID("18SwapNpadAssignmentERKjS2_", ov_swap);
HID("21StartLrAssignmentModeEv", ov_void);
HID("20StopLrAssignmentModeEv", ov_void);
HID("14DisconnectNpadERKj", ov_disconnect);
HID("19GetPlayerLedPatternERKj", ov_led);
HID("22GetNpadControllerColorEPNS0_19NpadControllerColorERKj", ov_color);
HID("22GetNpadControllerColorEPNS0_19NpadControllerColorES2_RKj", ov_color2);
HID("27BindNpadStyleSetUpdateEventERKjPNS_2os15SystemEventTypeENS3_14EventClearModeE", ov_bind_style_event);
HID("21ShowControllerSupportEPNS0_27ControllerSupportResultInfoERKNS0_20ControllerSupportArgE", ov_controller_support);
HID("21ShowControllerSupportERKNS0_20ControllerSupportArgE", ov_controller_support_arg);
HID("24ShowControllerStrapGuideEv", ov_result_ok);
HID("28ShowControllerFirmwareUpdateERKNS0_27ControllerFirmwareUpdateArgE", ov_result_ok);
HID("16GetGestureStatesEPNS0_12GestureStateEi", ov_none);
#define TOUCH(n, unused)                                                                                                 \
    HID("19GetTouchScreenStateILm" #n "EEEvPNS0_16TouchScreenStateIXT_EEE", ov_touch_state);                         \
    HID("20GetTouchScreenStatesILm" #n "EEEiPNS0_16TouchScreenStateIXT_EEEi", ov_touch_states)
TOUCH(1, 1); TOUCH(2, 1); TOUCH(3, 1); TOUCH(4, 1); TOUCH(5, 1); TOUCH(6, 1); TOUCH(7, 1); TOUCH(8, 1); TOUCH(9, 1);
TOUCH(10, 2); TOUCH(11, 2); TOUCH(12, 2); TOUCH(13, 2); TOUCH(14, 2); TOUCH(15, 2); TOUCH(16, 2);
HID("23GetSixAxisSensorHandlesEPNS0_19SixAxisSensorHandleEiRKjNS_4util10BitFlagSetILi32ENS0_12NpadStyleTagEEE", ov_six_handles);
HID("18StartSixAxisSensorERKNS0_19SixAxisSensorHandleE", ov_six_start);
HID("17StopSixAxisSensorERKNS0_19SixAxisSensorHandleE", ov_void);
HID("21GetSixAxisSensorStateEPNS0_18SixAxisSensorStateERKNS0_19SixAxisSensorHandleE", ov_six_state);
HID("22GetSixAxisSensorStatesEPNS0_18SixAxisSensorStateEiRKNS0_19SixAxisSensorHandleE", ov_six_states);
HID("21IsSixAxisSensorAtRestERKNS0_19SixAxisSensorHandleE", ov_true);
HID("28IsSixAxisSensorFusionEnabledERKNS0_19SixAxisSensorHandleE", ov_true);
HID("25EnableSixAxisSensorFusionERKNS0_19SixAxisSensorHandleEb", ov_void);
HID("32GetSixAxisSensorFusionParametersEPfS1_RKNS0_19SixAxisSensorHandleE", ov_fusion_params);
HID("32SetSixAxisSensorFusionParametersERKNS0_19SixAxisSensorHandleEff", ov_void);
HID("34ResetSixAxisSensorFusionParametersERKNS0_19SixAxisSensorHandleE", ov_void);
HID("25GetGyroscopeZeroDriftModeERKNS0_19SixAxisSensorHandleE", ov_zero_drift);
HID("25SetGyroscopeZeroDriftModeERKNS0_19SixAxisSensorHandleERKNS0_22GyroscopeZeroDriftModeE", ov_void);
HID("25GetVibrationDeviceHandlesEPNS0_21VibrationDeviceHandleEiRKjNS_4util10BitFlagSetILi32ENS0_12NpadStyleTagEEE", ov_vib_handles);
HID("25InitializeVibrationDeviceERKNS0_21VibrationDeviceHandleE", ov_void);
HID("22GetVibrationDeviceInfoEPNS0_19VibrationDeviceInfoERKNS0_21VibrationDeviceHandleE", ov_vib_info);
HID("18SendVibrationValueERKNS0_21VibrationDeviceHandleERKNS0_14VibrationValueE", ov_vib_send);
HID("23GetActualVibrationValueEPNS0_14VibrationValueERKNS0_21VibrationDeviceHandleE", ov_vib_actual);
HID("20IsVibrationPermittedEv", ov_true);

// ---- Mouse, keyboard and the Switch 2 mice, from orbitals-cradle runtime/sdk/ov/ov_input.c (Orbitals 0.2.0; MKW 1.8.0
// before it). None is connected: the states are zeroed whole, MouseState 0x28 bytes (sampling, x, y, dx, dy, wheel
// x/y, buttons, attributes), KeyboardState 0x30 (sampling, modifiers, attributes, 256 key bits), attributes 0 = not
// connected. The Joy-Con 2 as a mouse (Jcms) has handles but no samples; there is no USB mouse (Nmouse). Their SDK
// forms open the hid server through sm, which the library does not serve.
static volatile int64_t kb_sample, mouse_sample;
static void ov_mouse_state(Cpu *c) {
    uint8_t *st = arg_p(c, 0);
    if (!st) return;
    memset(st, 0, 0x28);
    *(int64_t *)st = __atomic_add_fetch(&mouse_sample, 1, __ATOMIC_RELAXED);
    hos_mark_output(st, 0x28);
}
static void ov_keyboard_state(Cpu *c) {
    uint8_t *st = arg_p(c, 0);
    if (!st) return;
    memset(st, 0, 0x30);
    *(int64_t *)st = __atomic_add_fetch(&kb_sample, 1, __ATOMIC_RELAXED);
    hos_mark_output(st, 0x30);
}
static void ov_zero(Cpu *c) { ret_x(c, 0); }
// JcmsHandle GetJcmsHandle(const NpadId &, const JcmsType &): a u32, id << 8 | type
static void ov_jcms_handle(Cpu *c) {
    const uint32_t *id = arg_p(c, 0);
    const uint8_t *type = arg_p(c, 1);
    ret_x(c, (id ? *id : 0) << 8 | (type ? *type : 0));
}
// int GetNmouseStates(int *count, NmouseState *, int max, NmouseHandle): no samples
static void ov_nmouse_states(Cpu *c) {
    int32_t *count = arg_p(c, 0);
    if (count) *count = 0;
    hos_mark_output(count, sizeof *count);
    ret_x(c, 0);
}
// void GetNmouseTypeSet(BitFlagSet<32, NmouseType> *, NmouseHandle): no type
static void ov_nmouse_types(Cpu *c) {
    uint32_t *set = arg_p(c, 0);
    if (set) *set = 0;
    hos_mark_output(set, sizeof *set);
}
HID("15InitializeMouseEv", ov_void);
HID("18InitializeKeyboardEv", ov_void);
HID("13GetMouseStateEPNS0_10MouseStateE", ov_mouse_state);
HID("16GetKeyboardStateEPNS0_13KeyboardStateE", ov_keyboard_state);
HID("14InitializeJcmsEPvm", ov_zero);
HID("12FinalizeJcmsEv", ov_zero);
HID("13GetJcmsHandleERKjRKNS0_8JcmsTypeE", ov_jcms_handle);
HID("9StartJcmsERKNS0_10JcmsHandleE", ov_zero);
HID("8StopJcmsERKNS0_10JcmsHandleE", ov_zero);
HID("13GetJcmsStatesEPNS0_9JcmsStateEiRKNS0_10JcmsHandleE", ov_zero);   // 0 samples
HID("16InitializeNmouseEPvmii", ov_zero);
HID("14FinalizeNmouseEv", ov_zero);
HID("16GetNmouseHandlesEPNS0_12NmouseHandleEij", ov_zero);   // 0 mice
HID("15GetNmouseStatesEPiPNS0_11NmouseStateEiNS0_12NmouseHandleE", ov_nmouse_states);
HID("16GetNmouseTypeSetEPNS_4util10BitFlagSetILi32ENS0_10NmouseTypeEEENS0_12NmouseHandleE", ov_nmouse_types);
HID("19EnableNmousePointerENS0_12NmouseHandleEb", ov_zero);
