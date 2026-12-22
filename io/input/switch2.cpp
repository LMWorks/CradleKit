// SPDX-License-Identifier: GPL-3.0-or-later
// Switch 2 controllers over Bluetooth LE: the session on top of a transport (switch2.h), each pad (a Pro Controller 2,
// or one or two Joy-Con 2) a device of the input registry (input_dev.h). Ported from DKB Recomp runtime/switch2.c @
// 465a0f1 (from adriadam10/mkw-recomp, MIT; the flow follows seedds/mkw-neo's CoreBluetooth session, MIT): identity,
// pairing when the controller is in Sync, stick calibration, gyro offset, features, then reports; the player lights
// are written once a second, since the link drops after about ten seconds without a write from the host. Rumble plays
// the game's HD values (both bands' amplitude and frequency per side, 5 ms samples) when they stream in, else the two
// motors at 160 / 320 Hz.
//
// What changed: a pad is a registry device instead of an SDL virtual gamepad, so its buttons, sticks, motion and
// battery reach the input system directly (no SDL axis round trip) and the PS5 and macOS builds need no SDL for it.
// Threads: the transport's thread runs the sessions; the input system reads a pad's state under g_s2 (taken inside
// the input lock, never the other way round: dev_add / dev_gone are called without g_s2 held).
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "core/cio_internal.h"
#include "input/input_dev.h"
#include "input/switch2.h"
#include "input/switch2_proto.h"

using namespace cio::input;

namespace {

enum { S2_REPLY_MAX = 0x50 + S2_REPLY_DATA, S2_TIMEOUT_MS = 2000 };
const uint64_t S2_LED_NS = 1000000000ull;
// HD rumble: no value from the game for this long is silence; a packet's three 5 ms samples end this long before the
// tick that sends it, so every value set within them is known by then (a tick every ~15 ms, later when busy).
const uint64_t S2_HD_STALE_NS = 250000000ull, S2_HD_LAG_NS = 20000000ull;
const float GRAVITY = 9.80665f;

PlatMutex g_s2 = PLAT_MUTEX_INIT;   // every pad's state shared with the input system

struct S2Pad {
    s2_pad_state st;               // its controllers' last reports and calibration
    S2Session *pro, *left, *right;
    uint32_t id;                   // registry id
    int index;                     // player lights
    int band;                      // battery band last logged
    uint16_t mv;
    uint32_t motors;               // low << 16 | high, as the two-motor rumble last set them
    int sensors;                   // a motion sample arrived
    float acc[3], gyro[3];         // the newest, SDL axes (m/s^2, rad/s)
    uint64_t hd_last;
    s2_rumble_log hd_log;
    S2Pad *next;
};
S2Pad *g_pads;

}  // namespace

struct S2Session {
    S2Link *link;
    const S2LinkOps *ops;
    uint16_t pid;
    int use;
    uint8_t host[6];
    S2Pad *pad;
    s2_cal cal[2];
    s2_rest rest;
    float factory[3];
    int have_factory;
    s2_clock clk;
    uint8_t want;
    uint8_t reply[S2_REPLY_MAX];
    size_t reply_n;
    int got;
    uint8_t vseq;
    int quiet;
    s2_rumble_cursor cur;
    uint64_t rate_t0;
    uint32_t rate_c0, rate_n;
    int rate_done;
    uint64_t next_led;
};

extern "C" void s2_log(const char *fmt, ...) {
    char b[512];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(b, sizeof b, fmt, ap);
    va_end(ap);
    cio::log("%s", b);
}

extern "C" uint64_t switch2_now_ns(void) { return plat_now_ns(); }

extern "C" uint32_t switch2_random(void) {
    static uint64_t x;
    if (!x) x = plat_now_ns() | 1;
    x ^= x << 13, x ^= x >> 7, x ^= x << 17;   // xorshift: the pairing keys only need to differ per host
    return (uint32_t)x;
}

namespace {

const char *kind(uint16_t pid) {
    return pid == S2_PID_PRO ? "Pro Controller 2" : pid == S2_PID_JOYCON_L ? "Joy-Con 2 (L)" : "Joy-Con 2 (R)";
}

// ---- commands: one in flight (the controller has one reply channel); the transport pumps until the reply
int command(S2Session *s, uint8_t cmd, uint8_t sub, const uint8_t *payload, size_t n) {
    uint8_t f[8 + 0xFF];
    size_t len = s2_command(f, sizeof f, cmd, sub, payload, n);
    s->want = cmd, s->got = 0;
    if (!len || !s->ops->write_cmd(s->link, f, len)) return s->want = 0, 0;
    for (uint64_t end = switch2_now_ns() + S2_TIMEOUT_MS * 1000000ull; !s->got && switch2_now_ns() < end;) s->ops->pump(10);
    if (!s->got) cio::log("input: %s: command 0x%02x timed out", kind(s->pid), cmd);
    s->want = 0;
    return s->got;
}

int read_memory(S2Session *s, uint8_t len, uint32_t addr, uint8_t *out) {
    uint8_t p[8];
    s2_memory_payload(p, len, addr);
    if (!command(s, S2_CMD_MEMORY, S2_SUB_MEMORY_READ, p, 8)) return 0;
    if (s->reply_n < (size_t)S2_REPLY_DATA + len || s->reply[8] != len) return 0;
    memcpy(out, s->reply + S2_REPLY_DATA, len);
    return 1;
}

void read_cal(S2Session *s, int slot) {   // the player's own calibration when set, else the factory's
    uint8_t d[0x0B];
    if (read_memory(s, sizeof d, slot ? S2_ADDR_USER_STICK2 : S2_ADDR_USER_STICK1, d) && s2_cal_parse(d, sizeof d, &s->cal[slot]))
        return;
    if (read_memory(s, sizeof d, slot ? S2_ADDR_FACTORY_STICK2 : S2_ADDR_FACTORY_STICK1, d)) s2_cal_parse(d, sizeof d, &s->cal[slot]);
}

// The console's pairing: this host's address and two keys of the host's choosing. From then on a button press wakes
// the controller toward this host. A failed step leaves it playing, but needing Sync again.
void bond(S2Session *s) {
    uint8_t host[S2_PAIR_HOST_LEN], k[16], key[S2_PAIR_KEY_LEN], zero = 0;
    s2_pair_host_payload(host, s->host);
    int ok = command(s, S2_CMD_PAIR, S2_SUB_PAIR_HOST, host, sizeof host);
    for (int i = 0; ok && i < 2; i++) {
        for (int j = 0; j < 16; j++) k[j] = (uint8_t)switch2_random();
        s2_pair_key_payload(key, k);
        ok = command(s, S2_CMD_PAIR, i ? S2_SUB_PAIR_KEY2 : S2_SUB_PAIR_KEY1, key, sizeof key);
    }
    ok = ok && command(s, S2_CMD_PAIR, S2_SUB_PAIR_DONE, &zero, 1);
    cio::log("input: %s %s", kind(s->pid), ok ? "paired with this host: from now on a press of any of its buttons connects it"
                                              : "not paired (no answer): it plays now, but needs Sync again next time");
}

// ---- the device (input lock held; g_s2 inside it)
int d_open(void *) { return 1; }
void d_close(void *ctx) {
    cio::Lock l(&g_s2);
    ((S2Pad *)ctx)->motors = 0;
}
int d_read(void *ctx, RawPad *out) {
    S2Pad *p = (S2Pad *)ctx;
    uint64_t b;
    int32_t st[4];
    cio::Lock l(&g_s2);
    if (!s2_pad_input(&p->st, &b, st)) {
        *out = RawPad{};
        return 1;   // no controller in it any more
    }
    static const struct { int bit, pad; } map[] = {   // A east, as on a Switch Pro Controller
        {CIO_B_A, CIO_PAD_EAST}, {CIO_B_B, CIO_PAD_SOUTH}, {CIO_B_X, CIO_PAD_NORTH}, {CIO_B_Y, CIO_PAD_WEST},
        {CIO_B_STICK_L, CIO_PAD_LSTICK}, {CIO_B_STICK_R, CIO_PAD_RSTICK}, {CIO_B_L, CIO_PAD_L}, {CIO_B_R, CIO_PAD_R},
        {CIO_B_PLUS, CIO_PAD_START}, {CIO_B_MINUS, CIO_PAD_BACK}, {CIO_B_LEFT, CIO_PAD_DPAD_LEFT},
        {CIO_B_UP, CIO_PAD_DPAD_UP}, {CIO_B_RIGHT, CIO_PAD_DPAD_RIGHT}, {CIO_B_DOWN, CIO_PAD_DPAD_DOWN}};
    *out = RawPad{};
    for (const auto &m : map) out->down[m.pad] = (b >> m.bit) & 1;
    out->axes[AX_LT] = (b >> CIO_B_ZL) & 1 ? 32767 : 0;
    out->axes[AX_RT] = (b >> CIO_B_ZR) & 1 ? 32767 : 0;
    out->axes[AX_LX] = (int16_t)st[0], out->axes[AX_LY] = (int16_t)-st[1];   // y up here, down on SDL's scale
    out->axes[AX_RX] = (int16_t)st[2], out->axes[AX_RY] = (int16_t)-st[3];
    out->guide = (uint8_t)s2_pad_home(&p->st);
    return 1;
}
int d_sensors_on(void *ctx) { return 1; (void)ctx; }
int d_sensor_read(void *ctx, float a[3], float g[3]) {
    S2Pad *p = (S2Pad *)ctx;
    cio::Lock l(&g_s2);
    if (!p->sensors) return 0;
    memcpy(a, p->acc, sizeof p->acc);
    memcpy(g, p->gyro, sizeof p->gyro);
    return 1;
}
int d_rumble(void *ctx, uint16_t low, uint16_t high, uint32_t) {
    cio::Lock l(&g_s2);
    ((S2Pad *)ctx)->motors = (uint32_t)low << 16 | high;
    return 1;
}
// The game's vibration: v[side] = amplitude 0..1 and Hz of the low band, then the high band; each value is played once,
// in time order, at the controller's 5 ms sample rate.
int d_stream(void *ctx, const float v[2][4]) {
    S2Pad *p = (S2Pad *)ctx;
    s2_haptic m[2];
    for (int side = 0; side < 2; side++) {
        float lo = v[side][0], hi = v[side][2];
        s2_rumble_cap(&lo, &hi);   // the console's limit on the two bands together
        m[side] = s2_haptic_from(lo, v[side][1], hi, v[side][3]);
    }
    uint64_t now = switch2_now_ns();
    cio::Lock l(&g_s2);
    s2_rumble_log_add(&p->hd_log, now, m);
    p->hd_last = now;
    return 1;
}
int d_battery(void *ctx, int *mv) {
    S2Pad *p = (S2Pad *)ctx;
    cio::Lock l(&g_s2);
    if (mv) *mv = p->mv;
    return p->band;
}
const DeviceOps ops = {d_open, d_close, d_read, d_sensors_on, d_sensor_read, d_rumble, NULL, NULL, d_stream, d_battery, NULL};

s2_dev *dev_of(S2Pad *p, uint16_t pid) {
    return pid == S2_PID_PRO ? &p->st.pro : pid == S2_PID_JOYCON_L ? &p->st.left : &p->st.right;
}

// The sticks at their centres until the first report arrives (raw 0 is full left and down)
void neutral(s2_dev *d) {
    uint16_t x[2], y[2];
    for (int i = 0; i < 2; i++) {
        s2_cal c = d->cal[i];
        if (!c.valid) s2_cal_default(&c);   // as s2_cal_apply
        x[i] = (uint16_t)c.cx, y[i] = (uint16_t)c.cy;
    }
    int right = d->pid == S2_PID_PRO;   // a Joy-Con's only stick has the first calibration
    d->r.lx = x[0], d->r.ly = y[0], d->r.rx = x[right], d->r.ry = y[right];
}

// A Joy-Con joins a pad that holds the other one alone; anything else starts a pad (mkw-neo's s2_pad_for). g_s2 held.
S2Pad *pad_for(uint16_t pid, int *fresh) {
    *fresh = 0;
    if (pid != S2_PID_PRO)
        for (S2Pad *p = g_pads; p; p = p->next)
            if (!p->pro && ((pid == S2_PID_JOYCON_L && p->right && !p->left) || (pid == S2_PID_JOYCON_R && p->left && !p->right)))
                return p;
    S2Pad *p = (S2Pad *)calloc(1, sizeof *p);
    if (!p) return NULL;
    int used = 0;
    for (S2Pad *q = g_pads; q; q = q->next) used |= 1 << q->index;
    while (used & 1 << p->index) p->index++;
    p->next = g_pads, g_pads = p, *fresh = 1;
    return p;
}

void unlink_pad(S2Pad *p) {
    S2Pad **l = &g_pads;
    while (*l && *l != p) l = &(*l)->next;
    if (*l) *l = p->next;
}

void set_leds(S2Session *s) {
    uint8_t pl[4] = {s2_led_pattern[s->pad->index & 7], 0, 0, 0}, f[12];
    size_t n = s2_command(f, sizeof f, S2_CMD_LEDS, S2_SUB_LEDS_SET, pl, 4);
    if (n) s->ops->write_cmd(s->link, f, n);
}

uint32_t list_pad(S2Pad *p, uint16_t pid) {
    DeviceDesc d = {};
    d.ops = &ops;
    d.ctx = p;
    snprintf(d.info.name, sizeof d.info.name, "%s (Bluetooth)", pid == S2_PID_PRO ? "Pro Controller 2" : "Joy-Con 2");
    snprintf(d.info.key, sizeof d.info.key, "switch2:%04x:%d", pid, p->index);
    d.info.vendor = S2_VENDOR_ID, d.info.product = S2_PID_PRO, d.info.type = CIO_PAD_TYPE_SWITCH_PRO;
    d.info.rumble = d.info.hd_rumble = d.info.sensors = d.info.switch2 = 1;
    d.east_labelled_a = 1;
    static const int labels[4] = {CIO_PAD_LABEL_B, CIO_PAD_LABEL_A, CIO_PAD_LABEL_Y, CIO_PAD_LABEL_X};
    memcpy(d.labels, labels, sizeof labels);
    return dev_add(d, 1);
}

// One packet every ~15 ms: three 5 ms samples a block, the first block for the left grip (or a Joy-Con's own
// actuator), the second for the right grip. g_s2 held.
void rumble(S2Session *s) {
    if (!s->ops->write_vib) return;
    S2Pad *p = s->pad;
    s2_dev *dev = dev_of(p, s->pid);
    s2_haptic a[3], b[3];
    int on = 0, streamed = 0;
    uint64_t now = switch2_now_ns();
    if (p->hd_last && now - p->hd_last < S2_HD_STALE_NS) {
        streamed = 1;
        unsigned motors = s2_rumble_motors(&p->st, dev);
        s2_rumble_resync(&s->cur, now, S2_HD_LAG_NS);
        for (int i = 0; i < 3; i++) {
            s2_rumble_slot(&p->hd_log, &s->cur, motors);
            s2_rumble_pick(&p->st, dev, s->cur.now, &a[i], &b[i]);
            on |= s2_haptic_on(&a[i]) || s2_haptic_on(&b[i]);
        }
    } else {   // the next stream starts after what is logged now
        memset(&s->cur, 0, sizeof s->cur);
        s->cur.next = p->hd_log.n;
    }
    if (!streamed) {
        uint32_t v = p->motors;
        float low = (float)(v >> 16) / 65535.f, high = (float)(v & 0xFFFF) / 65535.f;
        on = low > 0 || high > 0;
        s2_rumble_cap(&low, &high);
        s2_haptic h = s2_haptic_from(low, 160.f, high, 320.f);
        for (int i = 0; i < 3; i++) a[i] = b[i] = h;
    }
    if (!on) {
        if (!s->quiet) return;
        s->quiet--;   // after the last non-silent packet three silent ones (a write without response can be lost)
        for (int i = 0; i < 3; i++) a[i] = b[i] = s2_haptic{};
    } else s->quiet = 3;
    uint8_t out[33];
    size_t n = s2_rumble_packet3(out, a, b, s->vseq++);
    s->ops->write_vib(s->link, out, n);
}

}  // namespace

extern "C" S2Session *switch2_new(S2Link *l, const S2LinkOps *o, uint16_t pid, int use, const uint8_t host[6]) {
    S2Session *s = (S2Session *)calloc(1, sizeof *s);
    if (!s) return NULL;
    s->link = l, s->ops = o, s->pid = pid, s->use = use;
    if (host) memcpy(s->host, host, 6);
    s2_cal_default(&s->cal[0]);
    s2_cal_default(&s->cal[1]);
    return s;
}

extern "C" void switch2_reply(S2Session *s, const uint8_t *d, size_t n) {
    if (!s->want || !s2_reply_is(d, n, s->want)) return;
    s->reply_n = n < sizeof s->reply ? n : sizeof s->reply;
    memcpy(s->reply, d, s->reply_n);
    s->got = 1;
}

extern "C" int switch2_handshake(S2Session *s) {
    const uint16_t pid = s->pid;
    uint8_t info[0x40], gyro[16];
    uint16_t vid, real;
    char serial[15];
    if (!read_memory(s, sizeof info, S2_ADDR_INFO, info) || !s2_info_parse(info, sizeof info, &vid, &real, serial) ||
        vid != S2_VENDOR_ID) {
        cio::log("input: %s: it did not answer the identity read", kind(pid));
        return 0;
    }
    s->pid = real;
    if (s->use == S2_ADV_PAIR) bond(s);
    if (read_memory(s, sizeof gyro, S2_ADDR_GYRO_CAL, gyro) && s2_gyro_cal_usable(s->pid))
        s->have_factory = s2_gyro_cal_parse(gyro, sizeof gyro, s->factory);
    read_cal(s, 0);
    if (s->pid == S2_PID_PRO) read_cal(s, 1);
    uint8_t feat[4] = {S2_FEATURES, 0, 0, 0};
    command(s, S2_CMD_FEATURE, S2_SUB_FEATURE_SET, feat, 4);
    if (!command(s, S2_CMD_FEATURE, S2_SUB_FEATURE_ENABLE, feat, 4)) {
        cio::log("input: %s: enabling its reports was refused", kind(s->pid));
        return 0;
    }
    int fresh;
    S2Pad *p;
    {
        cio::Lock l(&g_s2);
        p = pad_for(s->pid, &fresh);
        if (!p) return 0;
        *(s->pid == S2_PID_PRO ? &p->pro : s->pid == S2_PID_JOYCON_L ? &p->left : &p->right) = s;
        s2_dev *d = dev_of(p, s->pid);
        memset(d, 0, sizeof *d);
        d->have = 1, d->pid = s->pid, d->cal[0] = s->cal[0], d->cal[1] = s->cal[1];
        neutral(d);
        s->pad = p;
    }
    if (fresh) {
        uint32_t id = list_pad(p, s->pid);   // without g_s2: the registry takes the input lock
        cio::Lock l(&g_s2);
        p->id = id;
    }
    set_leds(s);
    s->next_led = switch2_now_ns() + S2_LED_NS;
    if (!s->ops->start_input(s->link)) cio::log("input: %s: its reports could not be subscribed", kind(s->pid));
    cio::log("input: %s %.14s connected over Bluetooth%s", kind(s->pid), serial, fresh ? "" : ", with the Joy-Con already there");
    return 1;
}

extern "C" void switch2_report(S2Session *s, const uint8_t *d, size_t n, uint64_t at) {
    int band_changed = 0, band = 0;
    uint16_t mv = 0;
    uint32_t id = 0;
    {
        cio::Lock l(&g_s2);
        S2Pad *p = s->pad;
        s2_dev *dev = p ? dev_of(p, s->pid) : NULL;
        s2_report r;   // parsed aside: a notification that is no report leaves the last one in place
        if (!dev || !s2_report_parse(d, n, &r)) return;
        dev->r = r;
        if (!s->rate_t0) s->rate_t0 = at, s->rate_c0 = dev->r.clock_ms;
        else if (!s->rate_done && at - s->rate_t0 >= 5000000000ull) {
            s->rate_done = 1;
            cio::log("input: %s: %.1f reports a second over its first 5 s, %.1f ms apart on its own clock", kind(s->pid),
                     s->rate_n / ((at - s->rate_t0) / 1e9), s->rate_n ? (double)(dev->r.clock_ms - s->rate_c0) / s->rate_n : 0.0);
            if (s->ops->log_link) s->ops->log_link(s->link);
        }
        s->rate_n++;
        s2_clock_sample(&s->clk, dev->r.clock_ms, at, NULL);
        s2_rest_update(&s->rest, dev->r.raw);
        mv = s2_pad_battery_mv(&p->st);
        band = s2_battery_band_next(p->band, mv);
        band_changed = band != p->band && band != S2_BATTERY_UNKNOWN;
        p->band = band, p->mv = mv, id = p->id;
        if (s2_pad_motion_dev(&p->st, 1) == dev) {   // a pair's motion is its right Joy-Con's: one gyro per device
            float acc[3], rot[3];
            const float *bias = s->rest.have ? s->rest.bias : s->have_factory ? s->factory : NULL;
            s2_motion(dev->r.raw, s2_pad_map(&p->st, dev), bias, S2_GYRO_RAD, acc, rot);
            // the Switch frame (G, rad/s) on SDL's axes: SDL x = x, y = z, z = -y; acceleration as a push, m/s^2
            p->acc[0] = -acc[0] * GRAVITY, p->acc[1] = -acc[2] * GRAVITY, p->acc[2] = acc[1] * GRAVITY;
            p->gyro[0] = rot[0], p->gyro[1] = rot[2], p->gyro[2] = -rot[1];
            p->sensors = 1;
        }
    }
    if (band_changed) {
        static const char *const names[] = {"unknown", "low", "medium", "high"};
        cio::log("input: Switch 2 controller battery %u mV (%s)", mv, names[band & 3]);
        dev_update_battery(id, band, 1);
    }
}

extern "C" void switch2_tick(void) {
    uint64_t now = switch2_now_ns();
    cio::Lock l(&g_s2);
    for (S2Pad *p = g_pads; p; p = p->next)
        for (int i = 0; i < 3; i++) {
            S2Session *s = i == 0 ? p->pro : i == 1 ? p->left : p->right;
            if (!s) continue;
            rumble(s);
            if (now >= s->next_led) set_leds(s), s->next_led = now + S2_LED_NS;
        }
}

extern "C" void switch2_close(S2Session *s) {
    uint32_t gone = 0;
    S2Pad *freed = NULL;
    {
        cio::Lock l(&g_s2);
        S2Pad *p = s->pad;
        if (p) {
            cio::log("input: %s disconnected", kind(s->pid));
            memset(dev_of(p, s->pid), 0, sizeof(s2_dev));
            *(s->pid == S2_PID_PRO ? &p->pro : s->pid == S2_PID_JOYCON_L ? &p->left : &p->right) = NULL;
            if (!p->pro && !p->left && !p->right) {
                gone = p->id;
                unlink_pad(p);
                freed = p;
            }
        }
    }
    if (gone) dev_gone(gone, 1);
    // The registry may still hold the pad as a device until its player lets it go at the next poll: keep the memory
    // (a few hundred bytes per disconnect) rather than free it under a reader.
    (void)freed;
    free(s);
}

namespace {
int s2_start(const CioInputConfig *cfg) {
    if (!cfg->switch2) return 0;
    switch2_transport_start(cfg->switch2);
    return 1;
}
}  // namespace

namespace cio::input {
const Backend backend_switch2 = {"switch2", s2_start, NULL, NULL, NULL};
}
