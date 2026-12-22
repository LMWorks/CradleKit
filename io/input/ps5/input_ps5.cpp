// SPDX-License-Identifier: GPL-3.0-or-later
// The PS5's controllers as input devices (input_dev.h): scePad, one device per signed-in user. Ported from DKB Recomp
// runtime/input_ps5.c @ 465a0f1, which put the same logic behind SDL3's gamepad calls (sdl_ps5.h); here it is a
// device back end of its own, so no SDL emulation is needed. That code follows Grapnel's host/posix/hos_sdl_ps5.c
// (itself after PS5_VulkanTemplate ps5/src/platform.c, MIT), proven on the console:
// - sceUserServiceInitialize and scePadInit once, then a device per signed-in user (sceUserServiceGetLoginUserIdList
//   read again about once a second); the initial user's first, tried 10 times 100 ms apart (the pad service may not
//   have published the device yet).
// - A device keeps its handle while its user is signed in (closing and reopening made the controller flap in
//   Grapnel's probe). Whether it is there is what its samples say, with a grace period (CioInputConfig
//   ps5_pad_grace_ms): absent only after that long with no sample saying connected; an idle controller produces no
//   new samples, so scePadReadState stands in for them.
// - A sample with SCE_PAD_BUTTON_INTERCEPTED is the shell's (home screen, a system dialog): nothing held.
// - Buttons by position. The PS button is the shell's (no guide) and the console reports no Create button, so BACK
//   (the game's Minus, and with START the menu chord) is the touch pad's click.
// - Rumble: HD rumble as a waveform on the pad's actuators (haptics_ps5.cpp) once the game streams it
//   (cio_input_rumble_stream, rumble_haptics on): the pad stays in its ADVANCED vibration mode and the two motors are
//   not driven. Otherwise, and for good on that pad after any step of the waveform's set-up or its feeder failed,
//   scePadSetVibration's large and small motors in the COMPATIBLE mode (set when the motors are first driven), which
//   holds a level until the next one; the duration expires at the next pump.
// - Motion: scePadSetMotionSensorState with the pad's tilt correction and angular-velocity deadband off (the
//   library's fusion has its own); acceleration in G made m/s^2 and rad/s, on SDL's axes. Not yet checked on a held
//   pad: the first sample is logged.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "core/cio_internal.h"
#include "core/ps5_sce.h"
#include "input/input_dev.h"
#include "input/ps5/haptics_ps5.h"

using namespace cio::input;
using cio::input::ps5::Haptics;

namespace {

enum { PLAYERS = 4, SAMPLES = 64 };
const uint64_t SCAN_NS = 1000000000ull;
const float GRAVITY = 9.80665f;

struct Pad {
    int32_t user, handle;
    int login_slot;            // 0..3 index in SceUserServiceLoginUserIdList, -1 unknown
    uint32_t id;               // registry id, 0 none
    uint64_t seen_ns;          // the last sample that said connected
    ScePadData last;
    int sensors, motion_said;
    ScePadVibrationParam motors;
    uint64_t rumble_until_ns;
    int mode;                  // the vibration mode last set, 0 none yet (the pad's default is ADVANCED)
    Haptics *haptics;          // the waveform plays: the two motors stay off
    int haptics_failed;        // its set-up or its feeder failed: two motors for good on this pad
};
Pad g_pads[PLAYERS];
int32_t g_initial = -1, g_unopened = -1;
uint64_t g_next_scan, g_grace_ns = 2000000000ull;

int present(const Pad *p) { return p->handle >= 0 && p->seen_ns && plat_now_ns() - p->seen_ns < g_grace_ns; }

void rest(Pad *p) {
    *p = Pad{};
    p->user = p->handle = -1;
    p->login_slot = -1;
    p->last.left_x = p->last.left_y = p->last.right_x = p->last.right_y = 128;
}

int pad_slot(const Pad *p) { return p->login_slot >= 0 ? p->login_slot : (int)(p - g_pads); }

int set_mode(Pad *p, int mode) {
    if (p->mode == mode) return 0;
    int r = scePadSetVibrationMode(p->handle, mode);
    if (r >= 0) p->mode = mode;
    cio::log("input: PS5 pad %d vibration mode %s: %#x", pad_slot(p) + 1,
             mode == SCE_PAD_VIBRATION_MODE_ADVANCED ? "advanced (waveform)" : "compatible (two motors)", (unsigned)r);
    return r;
}

void vibrate(Pad *p, uint8_t large, uint8_t small) {
    if (p->handle < 0 || p->haptics || (p->motors.large_motor == large && p->motors.small_motor == small)) return;
    set_mode(p, SCE_PAD_VIBRATION_MODE_COMPATIBLE);
    ScePadVibrationParam v = {large, small};
    if (scePadSetVibration(p->handle, &v) >= 0) p->motors = v;
}

// The waveform: the motors off (still in the compatible mode, if it was), the advanced mode, then the port and its
// feeder. Any failure: two motors for good on this pad.
int haptics_on(Pad *p) {
    vibrate(p, 0, 0);
    p->rumble_until_ns = 0;
    int slot = pad_slot(p), r = set_mode(p, SCE_PAD_VIBRATION_MODE_ADVANCED);
    if (r >= 0) p->haptics = cio::input::ps5::haptics_start(p->user, slot);
    if (!p->haptics) {
        p->haptics_failed = 1;
        cio::log("input: PS5 pad %d: no waveform haptics (%s), two motors instead", slot + 1,
                 r < 0 ? "the advanced vibration mode was refused" : "the vibration port could not be set up");
    }
    return p->haptics != NULL;
}

void haptics_off(Pad *p, int failed) {
    if (!p->haptics) return;
    cio::input::ps5::haptics_stop(p->haptics);
    p->haptics = NULL;
    if (failed) p->haptics_failed = 1;
}

int16_t stick_axis(uint8_t v) {   // 0..255 with 128 at rest -> -32768..32767 (y down on both)
    int s = ((int)v - 128) * 256 + ((int)v - 128) / 2;
    return (int16_t)(s < -32768 ? -32768 : s > 32767 ? 32767 : s);
}

int d_open(void *) { return 1; }
void d_close(void *ctx) {
    Pad *p = (Pad *)ctx;
    haptics_off(p, 0);
    vibrate(p, 0, 0);
    p->rumble_until_ns = 0;
}
int d_read(void *ctx, RawPad *out) {
    Pad *p = (Pad *)ctx;
    if (!present(p)) return 0;
    static const struct { int pad; uint32_t bit; } map[] = {
        {CIO_PAD_SOUTH, SCE_PAD_BUTTON_CROSS}, {CIO_PAD_EAST, SCE_PAD_BUTTON_CIRCLE}, {CIO_PAD_WEST, SCE_PAD_BUTTON_SQUARE},
        {CIO_PAD_NORTH, SCE_PAD_BUTTON_TRIANGLE}, {CIO_PAD_BACK, SCE_PAD_BUTTON_TOUCH_PAD},
        {CIO_PAD_START, SCE_PAD_BUTTON_OPTIONS}, {CIO_PAD_LSTICK, SCE_PAD_BUTTON_L3}, {CIO_PAD_RSTICK, SCE_PAD_BUTTON_R3},
        {CIO_PAD_L, SCE_PAD_BUTTON_L1}, {CIO_PAD_R, SCE_PAD_BUTTON_R1}, {CIO_PAD_DPAD_UP, SCE_PAD_BUTTON_UP},
        {CIO_PAD_DPAD_DOWN, SCE_PAD_BUTTON_DOWN}, {CIO_PAD_DPAD_LEFT, SCE_PAD_BUTTON_LEFT},
        {CIO_PAD_DPAD_RIGHT, SCE_PAD_BUTTON_RIGHT}};
    *out = RawPad{};
    for (const auto &m : map) out->down[m.pad] = (p->last.buttons & m.bit) != 0;
    out->axes[AX_LX] = stick_axis(p->last.left_x), out->axes[AX_LY] = stick_axis(p->last.left_y);
    out->axes[AX_RX] = stick_axis(p->last.right_x), out->axes[AX_RY] = stick_axis(p->last.right_y);
    out->axes[AX_LT] = (int16_t)(p->last.l2 * 32767 / 255), out->axes[AX_RT] = (int16_t)(p->last.r2 * 32767 / 255);
    return 1;
}
int d_sensors_on(void *ctx) {
    Pad *p = (Pad *)ctx;
    if (p->handle < 0) return 0;
    if (p->sensors) return 1;
    int r = scePadSetMotionSensorState(p->handle, 1);
    if (r < 0) {
        cio::log("input: PS5 pad of user %d: motion sensors not turned on (%#x)", (int)p->user, (unsigned)r);
        return 0;
    }
    int rt = scePadSetTiltCorrectionState(p->handle, 0), rd = scePadSetAngularVelocityDeadbandState(p->handle, 0),
        ro = scePadResetOrientation(p->handle);
    p->sensors = 1, p->motion_said = 0;
    cio::log("input: PS5 pad of user %d: motion sensors on (tilt correction off %#x, angular-velocity deadband off %#x, "
             "orientation reset %#x)", (int)p->user, (unsigned)rt, (unsigned)rd, (unsigned)ro);
    return 1;
}
int d_sensor_read(void *ctx, float a[3], float g[3]) {
    Pad *p = (Pad *)ctx;
    if (!p->sensors || !present(p)) return 0;
    for (int i = 0; i < 3; i++) a[i] = p->last.accel[i] * GRAVITY, g[i] = p->last.gyro[i];
    if (!p->motion_said) {   // the axes' check: lying face up should read about (0, +1, 0) G
        p->motion_said = 1;
        cio::log("input: PS5 pad first motion sample: accel (%+.3f, %+.3f, %+.3f) G, gyro (%+.4f, %+.4f, %+.4f) rad/s",
                 (double)p->last.accel[0], (double)p->last.accel[1], (double)p->last.accel[2], (double)p->last.gyro[0],
                 (double)p->last.gyro[1], (double)p->last.gyro[2]);
    }
    return 1;
}
int d_rumble(void *ctx, uint16_t low, uint16_t high, uint32_t ms) {
    Pad *p = (Pad *)ctx;
    if (p->handle < 0 || p->haptics) return 0;   // never both: the compatible mode would silence the waveform
    vibrate(p, (uint8_t)(low >> 8), (uint8_t)(high >> 8));   // large: the low band, small: the high
    if (ms > 0xffff) ms = 0xffff;
    p->rumble_until_ns = (low || high) && ms ? plat_now_ns() + (uint64_t)ms * 1000000ull : 0;
    return 1;
}
// HD rumble's values: the first one starts the waveform, a feeder that gave up stops it.
int d_stream(void *ctx, const float v[2][4]) {
    Pad *p = (Pad *)ctx;
    if (p->handle < 0) return 0;
    if (p->haptics && cio::input::ps5::haptics_failed(p->haptics)) haptics_off(p, 1);
    if (!p->haptics && !present(p)) return 0;   // not started for a pad that is away
    if (!p->haptics && (p->haptics_failed || !haptics_on(p))) return 0;
    cio::input::ps5::haptics_set(p->haptics, v);
    return 1;
}
int d_stream_active(void *ctx, int allowed) {
    Pad *p = (Pad *)ctx;
    if (p->haptics && (!allowed || cio::input::ps5::haptics_failed(p->haptics))) {
        haptics_off(p, allowed);
        if (!allowed) cio::log("input: PS5 pad %d: waveform haptics turned off, two motors", pad_slot(p) + 1);
    }
    return p->haptics != NULL;
}
const DeviceOps ops = {d_open, d_close, d_read, d_sensors_on, d_sensor_read, d_rumble, NULL, NULL, d_stream, NULL, NULL,
                       d_stream_active};

void list(Pad *p) {
    const int slot = pad_slot(p);
    DeviceDesc d = {};
    d.ops = &ops;
    d.ctx = p;
    d.system_slot = slot + 1;
    snprintf(d.info.name, sizeof d.info.name, "DualSense (player %d)", slot + 1);
    snprintf(d.info.key, sizeof d.info.key, "ps5:user%d", (int)p->user);
    d.info.vendor = 0x054C, d.info.product = 0x0CE6, d.info.type = CIO_PAD_TYPE_PS5;
    d.info.rumble = d.info.sensors = d.info.haptics = 1;
    static const int labels[4] = {CIO_PAD_LABEL_CROSS, CIO_PAD_LABEL_CIRCLE, CIO_PAD_LABEL_SQUARE, CIO_PAD_LABEL_TRIANGLE};
    memcpy(d.labels, labels, sizeof labels);
    p->id = dev_add(d, 0);
}

void sync_devices(void) {
    for (auto &p : g_pads) {
        if (p.handle < 0) continue;
        const int online = present(&p);
        if (online && !p.id) {
            cio::log("input: PS5 pad %d online (user %d)", pad_slot(&p) + 1, (int)p.user);
            list(&p);
        } else if (!online && p.id) {
            cio::log("input: PS5 pad %d offline (user %d)", pad_slot(&p) + 1, (int)p.user);
            dev_gone(p.id, 0);
            p.id = 0;
            haptics_off(&p, 0);
            vibrate(&p, 0, 0);
            p.rumble_until_ns = 0;
        }
    }
}

int open_user(int i, int32_t user, int login_slot, int tries) {
    Pad *p = &g_pads[i];
    rest(p);
    int32_t h = -1;
    for (int t = 0; t < tries && h < 0; t++) {   // a title can start before the pad service has published the device
        h = scePadOpen(user, 0, 0, NULL);
        if (h < 0 && t + 1 < tries) sceKernelUsleep(100000);
    }
    if (h < 0) h = scePadGetHandle(user, 0, 0);   // one this process already holds for the user
    if (h < 0) {
        if (user != g_unopened) cio::log("input: scePadOpen failed for user %d (%#x)", (int)user, (unsigned)h);
        g_unopened = user;
        return 0;
    }
    p->user = user, p->handle = h;
    p->login_slot = login_slot;
    // (the vibration mode is left alone here: the waveform needs the default ADVANCED one, the two motors set
    // COMPATIBLE when they are first driven)
    cio::log("input: PS5 pad opened for user %d (handle %d, login slot %d)", (int)user, (int)h, pad_slot(p) + 1);
    return 1;
}

void read_all(void) {
    static ScePadData samples[SAMPLES];
    static union { ScePadData s; uint8_t room[256]; } latest;   // the state call may write past 120 bytes
    for (auto &p : g_pads) {
        if (p.handle < 0) continue;
        int n = scePadRead(p.handle, samples, SAMPLES);
        if (n < 0) continue;
        if (n == 0) {   // nothing new: an idle controller is still there, which the latest state says
            if (scePadReadState(p.handle, &latest) < 0) continue;
            samples[0] = latest.s, n = 1;
        }
        for (int k = 0; k < n && k < SAMPLES; k++) {
            if (!samples[k].connected) continue;
            p.seen_ns = plat_now_ns();
            if (!(samples[k].buttons & SCE_PAD_BUTTON_INTERCEPTED)) p.last = samples[k];
            else {   // the shell has the pad: nothing held, the sticks at rest, no turn kept
                p.last.buttons = 0;
                p.last.left_x = p.last.left_y = p.last.right_x = p.last.right_y = 128;
                p.last.l2 = p.last.r2 = 0;
                memset(p.last.gyro, 0, sizeof p.last.gyro);
            }
        }
        if (p.rumble_until_ns && plat_now_ns() >= p.rumble_until_ns) {
            vibrate(&p, 0, 0);
            p.rumble_until_ns = 0;
        }
    }
    sync_devices();
}

// Reconcile signed-in users and their login slots (sceUserServiceGetLoginUserIdList: index 0..3).
// Handles stay open while a user stays signed in; sync_devices() exposes only connected pads.
void scan(void) {
    if (plat_now_ns() < g_next_scan) return;
    g_next_scan = plat_now_ns() + SCAN_NS;
    SceUserServiceLoginUserIdList ul = {{-1, -1, -1, -1}};
    if (sceUserServiceGetLoginUserIdList(&ul) < 0) return;
    for (int i = 0; i < PLAYERS; i++) {
        Pad *p = &g_pads[i];
        if (p->handle < 0) continue;
        int slot = -1;
        for (int k = 0; k < 4; k++) {
            if (ul.user_id[k] >= 0 && ul.user_id[k] == p->user) {
                slot = k;
                break;
            }
        }
        if (slot < 0) {
            cio::log("input: PS5 pad %d let go (user %d signed out)", pad_slot(p) + 1, (int)p->user);
            if (p->id) dev_gone(p->id, 0);
            haptics_off(p, 0);
            scePadClose(p->handle);
            rest(p);
            continue;
        }
        if (slot != p->login_slot) {
            cio::log("input: PS5 user %d login slot changed %d -> %d", (int)p->user, p->login_slot + 1, slot + 1);
            p->login_slot = slot;
            if (p->id) {
                dev_gone(p->id, 0);
                p->id = 0;
            }
        }
    }
    for (int k = 0; k < 4; k++) {
        int32_t user = ul.user_id[k];
        if (user < 0) continue;
        int known = 0;
        for (int i = 0; i < PLAYERS && !known; i++) known = g_pads[i].handle >= 0 && g_pads[i].user == user;
        for (int i = 0; i < PLAYERS && !known; i++)
            if (g_pads[i].handle < 0) {
                open_user(i, user, k, 1);
                break;
            }
    }
}

int start(const CioInputConfig *cfg) {
    for (auto &p : g_pads) rest(&p);
    if (cfg->ps5_pad_grace_ms > 0) g_grace_ns = (uint64_t)cfg->ps5_pad_grace_ms * 1000000ull;
    int u_init = sceUserServiceInitialize(NULL);
    int u = sceUserServiceGetInitialUser(&g_initial), s = scePadInit();
    if (u < 0 || s < 0) {
        cio::log("input: PS5 pads: no user (%#x) or no pad service (%#x)", (unsigned)u, (unsigned)s);
        return 0;
    }
    SceUserServiceLoginUserIdList ul = {{-1, -1, -1, -1}};
    int ul_r = sceUserServiceGetLoginUserIdList(&ul);
    cio::log("input: PS5 users init=%#x initial=%d list=%#x [%d, %d, %d, %d]", (unsigned)u_init, (int)g_initial,
             (unsigned)ul_r, (int)ul.user_id[0], (int)ul.user_id[1], (int)ul.user_id[2], (int)ul.user_id[3]);
    int init_found = 0;
    if (ul_r >= 0) {
        for (int k = 0; k < 4; k++) {
            int32_t user = ul.user_id[k];
            if (user < 0) continue;
            if (user == g_initial) init_found = 1;
            for (int i = 0; i < PLAYERS; i++)
                if (g_pads[i].handle < 0) {
                    open_user(i, user, k, user == g_initial ? 10 : 1);
                    break;
                }
        }
    }
    if (g_initial >= 0 && !init_found) {
        for (int i = 0; i < PLAYERS; i++)
            if (g_pads[i].handle < 0) {
                open_user(i, g_initial, 0, 10);
                break;
            }
    }
    g_next_scan = plat_now_ns() + SCAN_NS;
    read_all();
    return 1;
}

void stop(void) {
    for (auto &p : g_pads) haptics_off(&p, 0);
}

}  // namespace

namespace cio::input {
const Backend backend_ps5 = {"ps5", start, scan, read_all, stop};
}
