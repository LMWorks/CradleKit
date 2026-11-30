// SPDX-License-Identifier: GPL-3.0-or-later
// SDL3 gamepads as input devices (input_dev.h), and the SDL scancode table the window's event loop uses for the
// keyboard. Desktop builds only. From DKB Recomp runtime/input.c @ 465a0f1 (identity keys with serials and ordinals,
// failed opens cached, Switch 2 pads kept off the Switch 1 HD path) and input_sdl.c (the scancode table), and Orbitals
// runtime/input/input.c @ c7036a4 (the joystick list in the log, Steam virtual gamepads by their own GUID).
#include "core/cio_internal.h"
#if CIO_SDL
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <SDL3/SDL.h>

#include "input/input_dev.h"
#include "input/input_sdl.h"

using namespace cio::input;

namespace {

enum { MAX_PADS = 32 };
struct Pad {
    SDL_JoystickID jid;
    uint32_t id;
    SDL_Gamepad *g;
    int listed;
    int gone;
    char base[96];       // GUID:namehash, the key without its serial or ordinal
    char key[128];
};
Pad g_pads[MAX_PADS];
int g_started;

uint64_t fnv(const char *s) {
    uint64_t h = 14695981039346656037ull;
    for (; s && *s; s++) h = (h ^ (unsigned char)*s) * 1099511628211ull;
    return h;
}

const SDL_GamepadButton pad_sdl[CIO_PAD_COUNT] = {
    SDL_GAMEPAD_BUTTON_INVALID, SDL_GAMEPAD_BUTTON_SOUTH, SDL_GAMEPAD_BUTTON_EAST, SDL_GAMEPAD_BUTTON_WEST,
    SDL_GAMEPAD_BUTTON_NORTH, SDL_GAMEPAD_BUTTON_LEFT_STICK, SDL_GAMEPAD_BUTTON_RIGHT_STICK,
    SDL_GAMEPAD_BUTTON_LEFT_SHOULDER, SDL_GAMEPAD_BUTTON_RIGHT_SHOULDER, SDL_GAMEPAD_BUTTON_START,
    SDL_GAMEPAD_BUTTON_BACK, SDL_GAMEPAD_BUTTON_DPAD_LEFT, SDL_GAMEPAD_BUTTON_DPAD_UP, SDL_GAMEPAD_BUTTON_DPAD_RIGHT,
    SDL_GAMEPAD_BUTTON_DPAD_DOWN, SDL_GAMEPAD_BUTTON_INVALID, SDL_GAMEPAD_BUTTON_INVALID,   // ZL, ZR: the triggers
    SDL_GAMEPAD_BUTTON_LEFT_PADDLE1, SDL_GAMEPAD_BUTTON_RIGHT_PADDLE1, SDL_GAMEPAD_BUTTON_LEFT_PADDLE2,
    SDL_GAMEPAD_BUTTON_RIGHT_PADDLE2, SDL_GAMEPAD_BUTTON_TOUCHPAD};

int label_of(SDL_GamepadButtonLabel lb) {
    switch (lb) {
    case SDL_GAMEPAD_BUTTON_LABEL_A: return CIO_PAD_LABEL_A;
    case SDL_GAMEPAD_BUTTON_LABEL_B: return CIO_PAD_LABEL_B;
    case SDL_GAMEPAD_BUTTON_LABEL_X: return CIO_PAD_LABEL_X;
    case SDL_GAMEPAD_BUTTON_LABEL_Y: return CIO_PAD_LABEL_Y;
    case SDL_GAMEPAD_BUTTON_LABEL_CROSS: return CIO_PAD_LABEL_CROSS;
    case SDL_GAMEPAD_BUTTON_LABEL_CIRCLE: return CIO_PAD_LABEL_CIRCLE;
    case SDL_GAMEPAD_BUTTON_LABEL_SQUARE: return CIO_PAD_LABEL_SQUARE;
    case SDL_GAMEPAD_BUTTON_LABEL_TRIANGLE: return CIO_PAD_LABEL_TRIANGLE;
    default: return CIO_PAD_LABEL_NONE;
    }
}

// ---- DeviceOps (input lock held)
int p_open(void *ctx) {
    Pad *p = (Pad *)ctx;
    if (!p->g) p->g = SDL_OpenGamepad(p->jid);
    return p->g != NULL;
}
void p_close(void *ctx) {
    Pad *p = (Pad *)ctx;
    if (p->g) {
        SDL_RumbleGamepad(p->g, 0, 0, 0);
        SDL_RumbleGamepadTriggers(p->g, 0, 0, 0);
        SDL_CloseGamepad(p->g);
        p->g = NULL;
    }
    if (p->gone) *p = Pad{};
}
int p_read(void *ctx, RawPad *out) {
    Pad *p = (Pad *)ctx;
    if (!p->g || !SDL_GamepadConnected(p->g)) return 0;
    for (int k = CIO_PAD_SOUTH; k < CIO_PAD_COUNT; k++)
        out->down[k] = pad_sdl[k] != SDL_GAMEPAD_BUTTON_INVALID && SDL_GetGamepadButton(p->g, pad_sdl[k]);
    static const SDL_GamepadAxis ax[AX_COUNT] = {SDL_GAMEPAD_AXIS_LEFTX, SDL_GAMEPAD_AXIS_LEFTY, SDL_GAMEPAD_AXIS_RIGHTX,
                                                 SDL_GAMEPAD_AXIS_RIGHTY, SDL_GAMEPAD_AXIS_LEFT_TRIGGER,
                                                 SDL_GAMEPAD_AXIS_RIGHT_TRIGGER};
    for (int a = 0; a < AX_COUNT; a++) out->axes[a] = SDL_GetGamepadAxis(p->g, ax[a]);
    out->guide = SDL_GetGamepadButton(p->g, SDL_GAMEPAD_BUTTON_GUIDE);
    return 1;
}
int p_sensors_on(void *ctx) {
    Pad *p = (Pad *)ctx;
    if (!p->g) return 0;
    SDL_SetEventEnabled(SDL_EVENT_GAMEPAD_SENSOR_UPDATE, false);   // nothing drains the queue: no event per sample
    int ok = SDL_GamepadHasSensor(p->g, SDL_SENSOR_GYRO) && SDL_GamepadHasSensor(p->g, SDL_SENSOR_ACCEL) &&
             SDL_SetGamepadSensorEnabled(p->g, SDL_SENSOR_GYRO, true) && SDL_SetGamepadSensorEnabled(p->g, SDL_SENSOR_ACCEL, true);
    if (ok)
        cio::log("input: motion sensors on (gyro %.0f Hz, accelerometer %.0f Hz)",
                 (double)SDL_GetGamepadSensorDataRate(p->g, SDL_SENSOR_GYRO),
                 (double)SDL_GetGamepadSensorDataRate(p->g, SDL_SENSOR_ACCEL));
    return ok;
}
int p_sensor_read(void *ctx, float a[3], float g[3]) {
    Pad *p = (Pad *)ctx;
    return p->g && SDL_GetGamepadSensorData(p->g, SDL_SENSOR_ACCEL, a, 3) && SDL_GetGamepadSensorData(p->g, SDL_SENSOR_GYRO, g, 3);
}
int p_rumble(void *ctx, uint16_t lo, uint16_t hi, uint32_t ms) {
    Pad *p = (Pad *)ctx;
    return p->g && SDL_RumbleGamepad(p->g, lo, hi, ms);
}
int p_triggers(void *ctx, uint16_t l, uint16_t r, uint32_t ms) {
    Pad *p = (Pad *)ctx;
    return p->g && SDL_RumbleGamepadTriggers(p->g, l, r, ms);   // unsupported pads return false: ignored
}
int p_effect(void *ctx, const void *data, int size) {
    Pad *p = (Pad *)ctx;
    return p->g && SDL_SendGamepadEffect(p->g, data, size);
}
void *p_sdl(void *ctx) { return ((Pad *)ctx)->g; }
const DeviceOps ops = {p_open, p_close, p_read, p_sensors_on, p_sensor_read, p_rumble, p_triggers, p_effect, NULL, NULL, p_sdl};

// Logs SDL's joysticks each time the list changes: a run where a controller is missing then says whether SDL saw it.
void log_joysticks(void) {
    static uint64_t seen = ~0ull;
    int n = 0;
    SDL_JoystickID *ids = SDL_GetJoysticks(&n);
    uint64_t h = 1469598103934665603ull ^ (uint64_t)n;
    for (int i = 0; ids && i < n; i++) h = (h ^ ids[i]) * 1099511628211ull;
    if (h != seen) {
        seen = h;
        cio::log("input: SDL lists %d joysticks", n);
        for (int i = 0; ids && i < n; i++) {
            Uint16 v = 0, p = 0;
            SDL_GetJoystickGUIDInfo(SDL_GetJoystickGUIDForID(ids[i]), &v, &p, NULL, NULL);
            const char *name = SDL_GetJoystickNameForID(ids[i]), *path = SDL_GetJoystickPathForID(ids[i]);
            cio::log("input:   %u \"%s\" device %04x:%04x, reported %04x:%04x, %s, path %s", (unsigned)ids[i],
                     name ? name : "?", v, p, SDL_GetJoystickVendorForID(ids[i]), SDL_GetJoystickProductForID(ids[i]),
                     SDL_IsGamepad(ids[i]) ? "gamepad" : "not a gamepad", path ? path : "?");
        }
    }
    SDL_free(ids);
}

void list_new(SDL_JoystickID jid) {
    Pad *p = NULL;
    for (auto &s : g_pads)
        if (!s.jid) { p = &s; break; }
    if (!p) return;
    *p = Pad{};
    p->jid = jid;
    DeviceDesc d = {};
    d.ops = &ops;
    d.ctx = p;
    const char *name = SDL_GetGamepadNameForID(jid);
    char guid[33];
    SDL_GUIDToString(SDL_GetGamepadGUIDForID(jid), guid, sizeof guid);
    snprintf(p->base, sizeof p->base, "%s:%016llx", guid, (unsigned long long)fnv(name));
    // The serial needs an open handle; opening only to read it, as an idle controller's open can be a slow handshake.
    SDL_Gamepad *ref = SDL_OpenGamepad(jid);
    const char *serial = ref ? SDL_GetGamepadSerial(ref) : NULL;
    if (serial && *serial) snprintf(d.info.key, sizeof d.info.key, "%s:s%016llx", p->base, (unsigned long long)fnv(serial));
    else {   // identical pads without serials: the first ordinal not taken by a listed one
        int ordinal = 0, used = 1;
        while (used) {
            ordinal++;
            snprintf(d.info.key, sizeof d.info.key, "%s:n%d", p->base, ordinal);
            used = 0;
            for (auto &s : g_pads)
                if (s.jid && !s.gone && &s != p && !strcmp(s.key, d.info.key)) used = 1;
        }
        snprintf(d.info.name, sizeof d.info.name, "%s (#%d, ID %u)", name ? name : "Unknown controller", ordinal, (unsigned)jid);
    }
    if (!d.info.name[0]) snprintf(d.info.name, sizeof d.info.name, "%s (ID %u)", name ? name : "Unknown controller", (unsigned)jid);
    SDL_GamepadType type = SDL_GetGamepadTypeForID(jid);
    d.info.type = type;
    d.info.vendor = SDL_GetGamepadVendorForID(jid);
    d.info.product = SDL_GetGamepadProductForID(jid);
    d.info.rumble = ref && SDL_GetBooleanProperty(SDL_GetGamepadProperties(ref), SDL_PROP_GAMEPAD_CAP_RUMBLE_BOOLEAN, false);
    d.info.sensors = ref && SDL_GamepadHasSensor(ref, SDL_SENSOR_GYRO) && SDL_GamepadHasSensor(ref, SDL_SENSOR_ACCEL);
    Uint16 rv = 0, rp = 0;
    SDL_GetJoystickGUIDInfo(SDL_GetJoystickGUIDForID(jid), &rv, &rp, NULL, NULL);
    d.info.steam_virtual = rv == 0x28DE && rp == 0x11FF;
    // SDL types the Switch 2 controllers (Nintendo 0x2066..0x2073) as their Switch 1 counterparts, but they refuse a
    // Switch 1 HD packet: they take the two-motor path, which SDL plays as their own HD rumble at fixed frequencies.
    int switch2 = d.info.vendor == 0x057E && d.info.product >= 0x2066 && d.info.product <= 0x2073;
    d.switch1_hd = !switch2 && (type == SDL_GAMEPAD_TYPE_NINTENDO_SWITCH_PRO || type == SDL_GAMEPAD_TYPE_NINTENDO_SWITCH_JOYCON_LEFT ||
                                type == SDL_GAMEPAD_TYPE_NINTENDO_SWITCH_JOYCON_RIGHT ||
                                type == SDL_GAMEPAD_TYPE_NINTENDO_SWITCH_JOYCON_PAIR);
    d.info.hd_rumble = d.switch1_hd;
    for (int i = 0; i < 4; i++) d.labels[i] = label_of(SDL_GetGamepadButtonLabelForType(type, pad_sdl[CIO_PAD_SOUTH + i]));
    d.east_labelled_a = d.labels[1] == CIO_PAD_LABEL_A;
    if (ref) SDL_CloseGamepad(ref);
    p->listed = 1;
    cio::copy_str(p->key, sizeof p->key, d.info.key);
    p->id = dev_add(d, 0);
    if (!p->id) p->jid = 0;
}

void scan(void) {
    log_joysticks();
    int n = 0;
    SDL_JoystickID *ids = SDL_GetGamepads(&n);
    for (auto &p : g_pads) p.listed = 0;
    for (int i = 0; ids && i < n; i++) {
        int known = 0;
        for (auto &p : g_pads)
            if (!p.gone && p.jid == ids[i]) p.listed = 1, known = 1;
        if (!known) list_new(ids[i]);
    }
    SDL_free(ids);
    for (auto &p : g_pads)
        if (p.jid && !p.gone && !p.listed) {   // gone: let assign() notify device_attached(..., 0) and close via p_close
            p.gone = 1;
            dev_gone(p.id, 0);
            if (!p.g) p = Pad{};
        }
}

void pump(void) { SDL_UpdateGamepads(); }

int start(const CioInputConfig *) {
    if (!SDL_InitSubSystem(SDL_INIT_GAMEPAD)) {
        cio::log("input: SDL gamepad init failed (%s), keyboard only", SDL_GetError());
        return 0;
    }
    g_started = 1;
    return 1;
}

void stop(void) {
    for (auto &p : g_pads) {
        if (p.g) SDL_CloseGamepad(p.g);
        p = Pad{};
    }
    // On Linux SDL has one udev monitor for all its subsystems, polled by the window thread's event pump; quitting
    // the gamepad subsystem there freed it under that poll (DKB Recomp, a crash in libSDL3 when a device was added).
#ifndef __linux__
    if (g_started) SDL_QuitSubSystem(SDL_INIT_GAMEPAD);
#endif
    g_started = 0;
}

}  // namespace

namespace cio::input {
const Backend backend_sdl = {"sdl", start, scan, pump, stop};

// SDL scancode of a key id, SDL_SCANCODE_UNKNOWN for an id without a key (the mouse buttons).
static SDL_Scancode key_sc(int key) {
    if (key >= CIO_KEY_A && key <= CIO_KEY_Z) return (SDL_Scancode)(SDL_SCANCODE_A + (key - CIO_KEY_A));
    if (key >= CIO_KEY_1 && key <= CIO_KEY_9) return (SDL_Scancode)(SDL_SCANCODE_1 + (key - CIO_KEY_1));
    if (key >= CIO_KEY_NUM1 && key <= CIO_KEY_NUM9) return (SDL_Scancode)(SDL_SCANCODE_KP_1 + (key - CIO_KEY_NUM1));
    switch (key) {
    case CIO_KEY_0: return SDL_SCANCODE_0;
    case CIO_KEY_NUM0: return SDL_SCANCODE_KP_0;
    case CIO_KEY_SPACE: return SDL_SCANCODE_SPACE;
    case CIO_KEY_TAB: return SDL_SCANCODE_TAB;
    case CIO_KEY_LSHIFT: return SDL_SCANCODE_LSHIFT;
    case CIO_KEY_LCTRL: return SDL_SCANCODE_LCTRL;
    case CIO_KEY_UP: return SDL_SCANCODE_UP;
    case CIO_KEY_DOWN: return SDL_SCANCODE_DOWN;
    case CIO_KEY_LEFT: return SDL_SCANCODE_LEFT;
    case CIO_KEY_RIGHT: return SDL_SCANCODE_RIGHT;
    case CIO_KEY_ENTER: return SDL_SCANCODE_RETURN;
    case CIO_KEY_BACKSPACE: return SDL_SCANCODE_BACKSPACE;
    case CIO_KEY_RSHIFT: return SDL_SCANCODE_RSHIFT;
    case CIO_KEY_RCTRL: return SDL_SCANCODE_RCTRL;
    case CIO_KEY_LALT: return SDL_SCANCODE_LALT;
    case CIO_KEY_CAPSLOCK: return SDL_SCANCODE_CAPSLOCK;
    case CIO_KEY_INSERT: return SDL_SCANCODE_INSERT;
    case CIO_KEY_DELETE: return SDL_SCANCODE_DELETE;
    case CIO_KEY_HOME: return SDL_SCANCODE_HOME;
    case CIO_KEY_END: return SDL_SCANCODE_END;
    case CIO_KEY_PAGEUP: return SDL_SCANCODE_PAGEUP;
    case CIO_KEY_PAGEDOWN: return SDL_SCANCODE_PAGEDOWN;
    case CIO_KEY_F2: return SDL_SCANCODE_F2;
    case CIO_KEY_F3: return SDL_SCANCODE_F3;
    case CIO_KEY_F4: return SDL_SCANCODE_F4;
    case CIO_KEY_F5: return SDL_SCANCODE_F5;
    case CIO_KEY_F6: return SDL_SCANCODE_F6;
    case CIO_KEY_F7: return SDL_SCANCODE_F7;
    case CIO_KEY_F9: return SDL_SCANCODE_F9;
    case CIO_KEY_F12: return SDL_SCANCODE_F12;
    case CIO_KEY_NUM_ADD: return SDL_SCANCODE_KP_PLUS;
    case CIO_KEY_NUM_SUB: return SDL_SCANCODE_KP_MINUS;
    case CIO_KEY_NUM_MUL: return SDL_SCANCODE_KP_MULTIPLY;
    case CIO_KEY_NUM_DIV: return SDL_SCANCODE_KP_DIVIDE;
    case CIO_KEY_NUM_DECIMAL: return SDL_SCANCODE_KP_PERIOD;
    case CIO_KEY_MINUS: return SDL_SCANCODE_MINUS;
    case CIO_KEY_EQUALS: return SDL_SCANCODE_EQUALS;
    case CIO_KEY_LBRACKET: return SDL_SCANCODE_LEFTBRACKET;
    case CIO_KEY_RBRACKET: return SDL_SCANCODE_RIGHTBRACKET;
    case CIO_KEY_SEMICOLON: return SDL_SCANCODE_SEMICOLON;
    case CIO_KEY_APOSTROPHE: return SDL_SCANCODE_APOSTROPHE;
    case CIO_KEY_COMMA: return SDL_SCANCODE_COMMA;
    case CIO_KEY_PERIOD: return SDL_SCANCODE_PERIOD;
    case CIO_KEY_SLASH: return SDL_SCANCODE_SLASH;
    case CIO_KEY_BACKSLASH: return SDL_SCANCODE_BACKSLASH;
    case CIO_KEY_GRAVE: return SDL_SCANCODE_GRAVE;
    }
    return SDL_SCANCODE_UNKNOWN;
}

int key_of_scancode(int sc) {
    static uint8_t map[SDL_SCANCODE_COUNT];
    static PlatOnce once = PLAT_ONCE_INIT;
    plat_once(&once, [](void *) {
        for (int k = 1; k < CIO_KEY_COUNT; k++) {
            SDL_Scancode s = key_sc(k);
            if (s != SDL_SCANCODE_UNKNOWN) map[s] = (uint8_t)k;
        }
    }, NULL);
    return sc > 0 && sc < SDL_SCANCODE_COUNT ? map[sc] : 0;
}

int key_of_mouse_button(int button) {
    switch (button) {
    case SDL_BUTTON_LEFT: return CIO_KEY_MOUSE_L;
    case SDL_BUTTON_RIGHT: return CIO_KEY_MOUSE_R;
    case SDL_BUTTON_MIDDLE: return CIO_KEY_MOUSE_M;
    case SDL_BUTTON_X1: return CIO_KEY_MOUSE_X1;
    case SDL_BUTTON_X2: return CIO_KEY_MOUSE_X2;
    }
    return 0;
}

}  // namespace cio::input

extern "C" uint32_t cio_input_key_char(int key) {
    if (key < CIO_KEY_MINUS || key > CIO_KEY_GRAVE) return 0;
    SDL_Keycode k = SDL_GetKeyFromScancode(cio::input::key_sc(key), SDL_KMOD_NONE, false);
    return k & SDLK_SCANCODE_MASK ? 0 : (uint32_t)k;   // a keycode with the mask bit names no character
}
#endif   // CIO_SDL

#if !CIO_SDL
#include "input/input_dev.h"
extern "C" uint32_t cio_input_key_char(int) { return 0; }   // no keyboard on the console
namespace cio::input {
static int no_sdl(const CioInputConfig *) { return 0; }
const Backend backend_sdl = {"sdl", no_sdl, NULL, NULL, NULL};
}  // namespace cio::input
#endif
