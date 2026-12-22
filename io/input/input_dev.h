// SPDX-License-Identifier: GPL-3.0-or-later
// Between the input system (input.cpp: players, mapping, scripts, gates) and its device back ends (input_sdl.cpp,
// ps5/input_ps5.cpp, input_virtual.cpp, switch2.cpp). Internal. A back end lists devices in the registry; the system
// opens the ones it gives to a player and reads them through DeviceOps. Every registry call and every DeviceOps call is
// made with the input lock held (cio::input_lock), except where a function says otherwise.
#pragma once
#include <stdint.h>

#include "cradleio/cio_input.h"
#include "platform.h"

namespace cio::input {

// One device's state by position. Axes on SDL's scale: sticks -32768..32767 with y down, triggers 0..32767.
enum { AX_LX, AX_LY, AX_RX, AX_RY, AX_LT, AX_RT, AX_COUNT };
struct RawPad {
    uint8_t down[CIO_PAD_COUNT];
    int16_t axes[AX_COUNT];
    uint8_t guide;   // the Xbox / PS / Home button
};

struct DeviceOps {
    int (*open)(void *ctx);                   // 1 when it can be read now (called once before a player uses it)
    void (*close)(void *ctx);                 // no player uses it any more: silence it, release what open took
    int (*read)(void *ctx, RawPad *out);      // 0 when it is gone
    int (*sensors_on)(void *ctx);             // 1 when it has a gyro and an accelerometer and they are on now
    int (*sensor_read)(void *ctx, float acc_ms2[3], float gyro[3]);   // SDL axes; 0 without a new sample
    int (*rumble)(void *ctx, uint16_t low, uint16_t high, uint32_t ms);
    int (*rumble_triggers)(void *ctx, uint16_t left, uint16_t right, uint32_t ms);
    int (*effect)(void *ctx, const void *data, int size);   // raw packet (Switch HD rumble)
    int (*stream)(void *ctx, const float v[2][4]);           // every HD value the game sets (Switch 2 BLE, haptics)
    int (*battery)(void *ctx, int *mv);
    void *(*sdl_gamepad)(void *ctx);           // the SDL_Gamepad* behind it, NULL elsewhere
    // A device whose stream can stop (a haptic waveform that failed, or rumble_haptics off): 1 while it takes the
    // stream, so the two-motor path stays off. allowed = 0 asks it to stop its stream and take two motors again. NULL
    // with stream set: the stream is always on (Switch 2 pads).
    int (*stream_active)(void *ctx, int allowed);
};

struct DeviceDesc {
    const DeviceOps *ops;
    void *ctx;
    CioDeviceInfo info;     // id and player are the registry's
    int east_labelled_a;    // the east face button is labelled A (Nintendo layout under "auto")
    int labels[4];          // CIO_PAD_LABEL_* of south, east, west, north
    int switch1_hd;         // takes Switch 1 HD rumble packets (Switch Pro Controller, Joy-Con; not Switch 2 pads)
    int system_slot;        // 1..N when the OS assigns player order (e.g. PS5 login slot + 1); 0 unset
};

// Registry (input.cpp). dev_add returns the new device's id; dev_gone marks it disconnected (its player lets it go at
// the next poll). Both with the input lock held, or from any thread with lock = 1 (the Switch 2 transport).
uint32_t dev_add(const DeviceDesc &d, int lock);
void dev_gone(uint32_t id, int lock);
void dev_update_battery(uint32_t id, int band, int lock);

// Back ends. start: once, input lock held; 0 when this back end cannot run. scan: list arrivals and departures (about
// once a second, and when the system asks). pump: before each read (SDL_UpdateGamepads). stop: at shutdown.
struct Backend {
    const char *name;
    int (*start)(const CioInputConfig *cfg);
    void (*scan)(void);
    void (*pump)(void);
    void (*stop)(void);
};
extern const Backend backend_sdl;       // input_sdl.cpp (desktop)
extern const Backend backend_ps5;       // ps5/input_ps5.cpp
extern const Backend backend_virtual;   // input_virtual.cpp
extern const Backend backend_switch2;   // switch2.cpp (Linux, Windows; a stub elsewhere)

void input_lock(void);
void input_unlock(void);
uint64_t now_ns(void);

// Keyboard and mouse state the window feeds (input.cpp).
int kbm_focused(void);
int kbm_captured(void);
void kbm_set_captured(int on);          // the window applied relative mouse mode (window thread)
int kbm_cursor_released(void);          // Esc or focus loss released it until a click
int kbm_cursor_suspended(void);
void kbm_f8(int down);                 // F8 (the flight recorder key) held
// The window back end's hook, called when what cio_input_cursor_allowed says may have changed (any thread).
void kbm_set_cursor_hook(void (*hook)(void));

}  // namespace cio::input
