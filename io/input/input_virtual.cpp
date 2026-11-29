// SPDX-License-Identifier: GPL-3.0-or-later
// Virtual pads (cio_input.h cio_input_virtual_*): devices the application or a test sets by hand. They stand in for
// SDL's virtual joysticks the runtimes used (DKB_TEST_PAD, ORBITALS_VIRTUAL_PADS), work on every target and record the
// rumble they get, so the rumble paths can be checked without a controller. One with a DualSense's ids takes the HD
// stream the way the PS5's haptic pads do (ps5/haptics_ps5.cpp): started by the first value, stopped by a failure or
// rumble_haptics off, the two motors meanwhile.
#include <stdio.h>
#include <string.h>

#include "core/cio_internal.h"
#include "input/input_dev.h"

using namespace cio::input;

namespace {
enum { MAX_VIRTUAL = 16 };
struct Virtual {
    uint32_t id;
    RawPad state;
    float acc[3], gyro[3];
    int has_motion, fresh_motion;
    uint16_t low, high;
    uint8_t packet[10];
    int packets;
    int streams, stream_up, stream_fail;
};
Virtual g_v[MAX_VIRTUAL];

Virtual *find(uint32_t id) {
    for (auto &v : g_v)
        if (v.id && v.id == id) return &v;
    return NULL;
}

int v_open(void *) { return 1; }
void v_close(void *ctx) {
    Virtual *v = (Virtual *)ctx;
    v->low = v->high = 0;
}
int v_read(void *ctx, RawPad *out) {
    *out = ((Virtual *)ctx)->state;
    return 1;
}
int v_sensors_on(void *ctx) { return ((Virtual *)ctx)->has_motion; }
int v_sensor_read(void *ctx, float a[3], float g[3]) {
    Virtual *v = (Virtual *)ctx;
    if (!v->has_motion) return 0;
    memcpy(a, v->acc, sizeof v->acc);
    memcpy(g, v->gyro, sizeof v->gyro);
    return 1;
}
int v_rumble(void *ctx, uint16_t low, uint16_t high, uint32_t) {
    Virtual *v = (Virtual *)ctx;
    v->low = low, v->high = high;
    return 1;
}
int v_effect(void *ctx, const void *data, int size) {
    Virtual *v = (Virtual *)ctx;
    if (size != 10) return 0;
    memcpy(v->packet, data, 10);
    v->packets++;
    return 1;
}
int v_stream(void *ctx, const float[2][4]) {
    Virtual *v = (Virtual *)ctx;
    if (v->stream_fail) return v->stream_up = 0;
    v->stream_up = 1;
    v->streams++;
    return 1;
}
int v_stream_active(void *ctx, int allowed) {
    Virtual *v = (Virtual *)ctx;
    if (!allowed || v->stream_fail) v->stream_up = 0;
    return v->stream_up;
}
int v_rumble_haptic(void *ctx, uint16_t low, uint16_t high, uint32_t ms) {
    Virtual *v = (Virtual *)ctx;
    if (v->stream_up) return 0;   // as the console's: the motors stay off while the waveform plays
    return v_rumble(ctx, low, high, ms);
}
void v_close_haptic(void *ctx) {
    ((Virtual *)ctx)->stream_up = 0;
    v_close(ctx);
}
const DeviceOps ops = {v_open, v_close, v_read, v_sensors_on, v_sensor_read, v_rumble, NULL, v_effect, NULL, NULL, NULL,
                       NULL};
const DeviceOps ops_haptic = {v_open, v_close_haptic, v_read, v_sensors_on, v_sensor_read, v_rumble_haptic, NULL, NULL,
                              v_stream, NULL, NULL, v_stream_active};

int start(const CioInputConfig *) { return 1; }
}  // namespace

namespace cio::input {
const Backend backend_virtual = {"virtual", start, NULL, NULL, NULL};
}

extern "C" uint32_t cio_input_virtual_attach(const char *name, uint16_t vendor, uint16_t product, int east_a) {
    input_lock();
    Virtual *v = NULL;
    for (auto &s : g_v)
        if (!s.id) { v = &s; break; }
    uint32_t id = 0;
    if (v) {
        *v = Virtual{};
        DeviceDesc d = {};
        int haptic = vendor == 0x054C && product == 0x0CE6;
        d.ops = haptic ? &ops_haptic : &ops;
        d.info.haptics = haptic;
        d.ctx = v;
        cio::copy_str(d.info.name, sizeof d.info.name, name);
        snprintf(d.info.key, sizeof d.info.key, "virtual:%s", name);
        d.info.vendor = vendor, d.info.product = product;
        d.info.rumble = 1;
        // A Switch Pro Controller's ids make it a Switch 1 HD pad, as SDL would type it.
        int switch_pro = vendor == 0x057E && product == 0x2009;
        d.info.type = switch_pro ? CIO_PAD_TYPE_SWITCH_PRO : CIO_PAD_TYPE_STANDARD;
        d.info.hd_rumble = d.switch1_hd = switch_pro;
        d.east_labelled_a = east_a || switch_pro;
        static const int nin[4] = {CIO_PAD_LABEL_B, CIO_PAD_LABEL_A, CIO_PAD_LABEL_Y, CIO_PAD_LABEL_X};
        static const int xb[4] = {CIO_PAD_LABEL_A, CIO_PAD_LABEL_B, CIO_PAD_LABEL_X, CIO_PAD_LABEL_Y};
        memcpy(d.labels, d.east_labelled_a ? nin : xb, sizeof d.labels);
        v->id = id = dev_add(d, 0);
    }
    input_unlock();
    return id;
}

extern "C" void cio_input_virtual_set(uint32_t id, const uint8_t down[CIO_PAD_COUNT], const int16_t axes[6]) {
    input_lock();
    if (Virtual *v = find(id)) {
        if (down) memcpy(v->state.down, down, sizeof v->state.down);
        if (axes) memcpy(v->state.axes, axes, sizeof v->state.axes);
    }
    input_unlock();
}

extern "C" void cio_input_virtual_motion(uint32_t id, const float acc[3], const float gyro[3]) {
    input_lock();
    if (Virtual *v = find(id)) {
        memcpy(v->acc, acc, sizeof v->acc);
        memcpy(v->gyro, gyro, sizeof v->gyro);
        v->has_motion = 1;
    }
    input_unlock();
}

extern "C" void cio_input_virtual_detach(uint32_t id) {
    input_lock();
    if (Virtual *v = find(id)) {
        dev_gone(id, 0);
        v->id = 0;
    }
    input_unlock();
}

extern "C" void cio_input_virtual_rumble(uint32_t id, uint16_t *low, uint16_t *high, uint8_t pkt[10], int *count) {
    input_lock();
    if (Virtual *v = find(id)) {
        if (low) *low = v->low;
        if (high) *high = v->high;
        if (pkt) memcpy(pkt, v->packet, 10);
        if (count) *count = v->packets;
    }
    input_unlock();
}

extern "C" int cio_input_virtual_stream(uint32_t id, int fail) {
    input_lock();
    int n = 0;
    if (Virtual *v = find(id)) {
        if (fail >= 0) v->stream_fail = fail;
        n = v->streams;
    }
    input_unlock();
    return n;
}
