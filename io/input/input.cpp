// SPDX-License-Identifier: GPL-3.0-or-later
// The input system (cio_input.h): the device registry and the players, one merged controller state per player, the
// keyboard and mouse the window feeds, scripts and recordings, rumble and the motion thread. Device back ends sit
// behind input_dev.h.
//
// Merged from DKB Recomp runtime/input.c @ 465a0f1 (device identity and hot swap, player 2 for co-op, the hold and
// background gates, mouse camera, HD rumble, scripted waits) and Orbitals runtime/input/input.c @ c7036a4 (players in
// connection order, remote keyboards, the last device used, guests' pads), both GPL-3.0-or-later and descending from
// TotK Recomp (MIT). What the two read from their settings is CioInputConfig / CioInputOptions here.
//
// Threads: every public call takes g_lock for the registry and the players; scripts have their own lock. The motion
// thread reads sensors under g_lock at 250 Hz. Nothing allocates per poll: the registry, the players and the poll
// buffers are fixed arrays.
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "core/cio_internal.h"
#include "cradleio/cio_input.h"
#include "input/input_dev.h"

using namespace cio::input;

namespace {

enum { MAX_DEVICES = 32, TRIGGER_ON = 16384, STICK_DIR = 16384, RESCAN_MS = 1000, REC_STICK_STEP = 2048 };

struct Device {
    uint32_t id;
    DeviceDesc d;
    uint64_t seq;          // arrival order
    int gone, opened, open_failed;
    int decided, accept, guest;
};

struct Player {
    uint32_t dev;          // 0 none
    int bg_latch, dropped;
    int layout;            // CIO_PAD_LAYOUT_* in effect, -1 to pick again
    CioMotion *motion;
    uint32_t sensor_dev;
    int sensor_ok;
    int remote;            // fed by a remote keyboard
    uint8_t remote_keys[CIO_KEY_COUNT];
    int hd_sent, hd_failed;   // HD packets went out; a disconnect followed them (some clone pads drop the link)
};

struct Live {              // a live-input file (test harness): its first line lists what is held right now
    char path[512];
    unsigned calls;
    uint64_t bits;
    int32_t ls[2], rs[2];
};

PlatMutex g_lock = PLAT_MUTEX_INIT;
int g_state;                       // 0 not started, 1 running (virtual pads at least)
int g_real;                        // a device back end (SDL, scePad, Switch 2) runs
CioInputConfig g_cfg;
char g_pref[128];
char g_script_path[512], g_record_path[512];
CioInputOptions g_opt;
CioInputMap g_defaults, g_map;
char g_binds[CIO_ACTION_COUNT][128];
const Backend *g_backends[4];
int g_nbackends;
Device g_devs[MAX_DEVICES];
int g_ndevs;
uint64_t g_seq;
uint32_t g_next_id = 1;
Player g_players[CIO_MAX_PLAYERS];
int g_max_players = 1;
CioPadSelection g_sel;
uint64_t g_next_scan_ms;
CioHoldGate g_hold;
int g_fullscreen_pending, g_guide_held, g_combo_held, g_overlay_held;
volatile int32_t g_block, g_menu;     // 0 off, 1 open, 2 closed and waiting for every input's release
volatile int32_t g_last_device;
volatile int32_t g_layout_shown = -1, g_labels[4];
Live g_live[2];
int g_motion_thread;
volatile int32_t g_motion_stop;
PlatThread *g_motion;

// ---- keyboard and mouse (fed by the window thread, read by any)
volatile uint8_t k_held[CIO_KEY_COUNT];
volatile int32_t k_esc, k_f8, k_focused = 1, k_captured;
volatile int32_t m_dx, m_dy;
float m_rem_x, m_rem_y;
enum { CUR_REL = 1, CUR_ESC = 2 };
volatile int32_t cur_rel, cur_suspend;
void (*g_cursor_hook)(void);
uint64_t g_mouse_direct_frame = ~0ull;

// ---- scripts
PlatMutex g_script_lock = PLAT_MUTEX_INIT;
CioScriptEv *g_ev;
int g_nev, g_cap_ev, g_script_state, g_script_mixed, g_script_done, g_wait_armed = -1;
PlatMutex g_wait_file_lock = PLAT_MUTEX_INIT;
char g_wait_file_buf[64];
volatile int32_t g_wait_file_active;
volatile int32_t g_wait_file_hit;
// recording
FILE *g_rec;
int g_rec_state;
uint64_t rec_down[16];
int64_t rec_down_w[16];
uint64_t rec_stick_from[2];
int64_t rec_stick_w[2];
int32_t rec_stick[2][2];
int64_t rec_last_w = -1;

uint64_t ticks(void) { return g_cfg.clock_ticks ? g_cfg.clock_ticks(g_cfg.user) : plat_now_ns() * 60 / 1000000000ull; }
int64_t world_us(void) { return g_cfg.clock_world_us ? g_cfg.clock_world_us(g_cfg.user) : -1; }
uint64_t frames(void) { return g_cfg.clock_frames ? g_cfg.clock_frames(g_cfg.user) : plat_now_ns() / 16666667ull; }

Device *dev_by_id(uint32_t id) {
    for (int i = 0; id && i < g_ndevs; i++)
        if (g_devs[i].id == id) return &g_devs[i];
    return NULL;
}

int dev_player(uint32_t id) {
    for (int p = 0; id && p < g_max_players; p++)
        if (g_players[p].dev == id) return p;
    return -1;
}

}  // namespace

// ---- registry (input_dev.h)
namespace cio::input {

void input_lock(void) { plat_mutex_lock(&g_lock); }
void input_unlock(void) { plat_mutex_unlock(&g_lock); }
uint64_t now_ns(void) { return plat_now_ns(); }

uint32_t dev_add(const DeviceDesc &d, int lock) {
    if (lock) input_lock();
    uint32_t id = 0;
    if (g_ndevs < MAX_DEVICES) {
        Device *e = &g_devs[g_ndevs++];
        *e = Device{};
        e->id = id = g_next_id++;
        e->d = d;
        e->d.info.id = id;
        e->d.info.player = -1;
        e->seq = ++g_seq;
        g_next_scan_ms = 0;   // assign at the next poll
    } else cio::log("input: more than %d devices; \"%s\" ignored", MAX_DEVICES, d.info.name);
    if (lock) input_unlock();
    return id;
}

void dev_gone(uint32_t id, int lock) {
    if (lock) input_lock();
    if (Device *e = dev_by_id(id)) e->gone = 1;
    g_next_scan_ms = 0;
    if (lock) input_unlock();
}

void dev_update_battery(uint32_t id, int band, int lock) {
    if (lock) input_lock();
    if (Device *e = dev_by_id(id)) e->d.info.battery_band = band;
    if (lock) input_unlock();
}

int kbm_focused(void) { return k_focused != 0; }
int kbm_captured(void) { return k_captured != 0; }
void kbm_set_captured(int on) {
    if (plat_xchg32(&k_captured, on != 0) != (on != 0)) {
        plat_xchg32(&m_dx, 0);
        plat_xchg32(&m_dy, 0);
        m_rem_x = m_rem_y = 0;
    }
}
int kbm_cursor_released(void) { return (cur_rel & CUR_REL) != 0; }
int kbm_cursor_suspended(void) { return cur_suspend != 0; }
void kbm_set_cursor_hook(void (*hook)(void)) { g_cursor_hook = hook; }

}  // namespace cio::input

namespace {

void cursor_changed(void) {
    if (g_cursor_hook) g_cursor_hook();
}

void mouse_take(int32_t *dx, int32_t *dy) {
    *dx = plat_xchg32(&m_dx, 0);
    *dy = plat_xchg32(&m_dy, 0);
}

// ---- players

void labels_publish(const Device *e) {
    for (int i = 0; i < 4; i++) plat_xchg32(&g_labels[i], e ? e->d.labels[i] : CIO_PAD_LABEL_NONE);
    if (!e) plat_xchg32(&g_layout_shown, -1);
}

void player_release(int p, int disconnected) {
    Player *pl = &g_players[p];
    Device *e = dev_by_id(pl->dev);
    if (e) {
        if (e->opened && e->d.ops->rumble) e->d.ops->rumble(e->d.ctx, 0, 0, 0);
        if (e->opened && e->d.ops->rumble_triggers) e->d.ops->rumble_triggers(e->d.ctx, 0, 0, 0);
        if (g_cfg.device_attached && p == 0)
            g_cfg.device_attached(g_cfg.user, p, e->d.ops->sdl_gamepad ? e->d.ops->sdl_gamepad(e->d.ctx) : NULL, 0);
        if (e->opened && e->d.ops->close) e->d.ops->close(e->d.ctx);
        e->opened = 0;
        e->d.info.player = -1;
        cio::log(disconnected ? "input: player %d's gamepad disconnected" : "input: player %d's gamepad released", p + 1);
        // Some Switch-mode clone pads drop the link at their first HD packets: after a disconnect that follows HD
        // packets, the rest of the session uses the two-motor path (DKB Recomp #363).
        if (disconnected && pl->hd_sent && !pl->hd_failed) {
            pl->hd_failed = 1;
            cio::log("input: HD rumble off for player %d for this session after a disconnect", p + 1);
        }
    }
    pl->dev = 0;
    pl->sensor_dev = 0;
    pl->sensor_ok = 0;
    pl->layout = -1;
    if (pl->motion) cio_motion_restart(pl->motion);
    if (p == 0) labels_publish(NULL);
}

int player_take(int p, Device *e) {
    if (!e->opened) {
        if (e->open_failed) return 0;
        if (e->d.ops->open && !e->d.ops->open(e->d.ctx)) {
            e->open_failed = 1;   // until it disappears: opening an idle controller can be a slow USB handshake
            cio::log("input: cannot open gamepad \"%s\"", e->d.info.name);
            return 0;
        }
        e->opened = 1;
    }
    Player *pl = &g_players[p];
    pl->dev = e->id;
    pl->layout = -1;
    e->d.info.player = p;
    if (p == 0) labels_publish(e);
    if (g_cfg.device_attached && p == 0)
        g_cfg.device_attached(g_cfg.user, p, e->d.ops->sdl_gamepad ? e->d.ops->sdl_gamepad(e->d.ctx) : NULL, 1);
    cio::log("input: gamepad \"%s\" for player %d (%s, %s, east button %s%s)", e->d.info.name, p + 1,
             e->d.info.rumble ? "rumble" : "no rumble", e->d.info.sensors ? "gyro and accelerometer" : "no motion sensors",
             e->d.east_labelled_a ? "labelled A" : "not labelled A", e->guest ? ", a guest's" : "");
    return 1;
}

int eligible(const Device *e) { return !e->gone && e->decided && e->accept && !e->open_failed; }

// Departures, the filter's decisions, then player 1's device and the other players' in connection order.
void assign(void) {
    for (int p = 0; p < g_max_players; p++) {
        Device *e = dev_by_id(g_players[p].dev);
        if (g_players[p].dev && (!e || e->gone)) player_release(p, 1);
    }
    int w = 0;   // forget departed devices nobody plays
    for (int i = 0; i < g_ndevs; i++)
        if (!g_devs[i].gone || dev_player(g_devs[i].id) >= 0) g_devs[w++] = g_devs[i];
    g_ndevs = w;
    int guests = 0;
    for (int i = 0; i < g_ndevs; i++) guests += g_devs[i].guest && dev_player(g_devs[i].id) >= 0;
    for (int i = 0; i < g_ndevs; i++) {
        Device *e = &g_devs[i];
        if (e->decided || e->gone) continue;
        int guest = 0, r = g_cfg.device_filter ? g_cfg.device_filter(g_cfg.user, &e->d.info, &guest) : 1;
        if (r < 0) continue;   // too early to tell: a later scan decides
        e->decided = 1, e->accept = r > 0, e->guest = guest;
        (void)guests;
    }
    bool has_system_slots = false;
    if (!g_pref[0]) {
        for (int i = 0; i < g_ndevs; i++)
            if (eligible(&g_devs[i]) && g_devs[i].d.system_slot > 0) has_system_slots = true;
    }
    if (has_system_slots) {
        Device *ordered[MAX_DEVICES];
        int n = 0;
        for (int i = 0; i < g_ndevs && n < MAX_DEVICES; i++)
            if (eligible(&g_devs[i])) ordered[n++] = &g_devs[i];
        // Sort by system_slot ascending (0/unset last), tie-break by arrival seq.
        for (int i = 1; i < n; i++) {
            Device *cur = ordered[i];
            int cs = cur->d.system_slot > 0 ? cur->d.system_slot : INT_MAX;
            int j = i;
            while (j > 0) {
                int ps = ordered[j - 1]->d.system_slot > 0 ? ordered[j - 1]->d.system_slot : INT_MAX;
                if (ps < cs || (ps == cs && ordered[j - 1]->seq <= cur->seq)) break;
                ordered[j] = ordered[j - 1];
                j--;
            }
            ordered[j] = cur;
        }
        uint32_t want[CIO_MAX_PLAYERS] = {};
        int k = 0;
        for (int p = 0; p < g_max_players; p++) {
            if (p > 0 && g_players[p].remote) continue;
            if (k < n) want[p] = ordered[k++]->id;
        }
        for (int p = 0; p < g_max_players; p++)
            if (g_players[p].dev && g_players[p].dev != want[p]) player_release(p, 0);
        for (int p = 0; p < g_max_players; p++)
            if (want[p] && g_players[p].dev != want[p]) player_take(p, dev_by_id(want[p]));
        return;
    }
    Player *p0 = &g_players[0];
    if (g_cfg.player1_hot_swap) {
        CioPadDevice list[16];
        int n = 0;
        for (int i = 0; i < g_ndevs && n < 16; i++)
            if (eligible(&g_devs[i])) {
                list[n].id = g_devs[i].id;
                cio::copy_str(list[n].key, sizeof list[n].key, g_devs[i].d.info.key);
                cio::copy_str(list[n].name, sizeof list[n].name, g_devs[i].d.info.name);
                n++;
            }
        uint32_t current = p0->dev;
        g_sel.keep = g_cfg.player1_keep;
        uint32_t wanted = cio_pad_choose(&g_sel, list, n, g_pref, current);
        if (wanted != current) {
            Device *next = dev_by_id(wanted);
            int other = wanted ? dev_player(wanted) : -1;
            if (other > 0) player_release(other, 0);   // before the same device carries player 1's input or rumble
            if (current && next) player_release(0, 0);
            int ok = next && player_take(0, next);
            if (!ok && current && dev_by_id(current) && !dev_by_id(current)->gone && !p0->dev) {
                player_take(0, dev_by_id(current));   // a failed arrival must not discard a working controller
                g_sel.automatic = 1;
            }
            if (!ok && !p0->dev)
                for (int i = 0; i < g_ndevs && !p0->dev; i++)
                    if (eligible(&g_devs[i]) && g_devs[i].id != wanted && dev_player(g_devs[i].id) < 0 &&
                        player_take(0, &g_devs[i]))
                        g_sel.automatic = 1;
        }
        if (!p0->dev)   // with no gamepad on player 1 there is no player 2 either: one gamepad always plays player 1
            for (int p = 1; p < g_max_players; p++)
                if (g_players[p].dev) player_release(p, 0);
    } else if (!p0->dev) {
        for (int i = 0; i < g_ndevs && !p0->dev; i++)
            if (eligible(&g_devs[i]) && dev_player(g_devs[i].id) < 0) player_take(0, &g_devs[i]);
    }
    for (int p = 1; p < g_max_players; p++) {
        if (g_players[p].dev || g_players[p].remote) continue;
        if (g_cfg.player1_hot_swap && !p0->dev) break;
        for (int i = 0; i < g_ndevs && !g_players[p].dev; i++)
            if (eligible(&g_devs[i]) && dev_player(g_devs[i].id) < 0) player_take(p, &g_devs[i]);
    }
}

void scan(void) {
    g_next_scan_ms = plat_now_ms() + RESCAN_MS;
    for (int i = 0; i < g_nbackends; i++)
        if (g_backends[i]->scan) g_backends[i]->scan();
    assign();
}

void pump(void) {
    if (plat_now_ms() >= g_next_scan_ms) scan();
    for (int i = 0; i < g_nbackends; i++)
        if (g_backends[i]->pump) g_backends[i]->pump();
}

int layout_of(int p, const Device *e) {
    Player *pl = &g_players[p];
    if (pl->layout < 0) {
        int was = pl->layout;
        pl->layout = cio_input_pad_layout_pick(g_opt.pad_layout, e->d.east_labelled_a);
        if (pl->layout != was && p == 0)
            cio::log("input: gamepad layout %s (pad_layout = %s)", pl->layout == CIO_PAD_LAYOUT_XBOX ? "xbox" : "nintendo",
                     g_opt.pad_layout);
        if (p == 0) plat_xchg32(&g_layout_shown, pl->layout);
    }
    return pl->layout;
}

// The player's device by position; 0 without one. While pad_background = 0 drops it (pl->dropped) pd stays zero.
int physical(int p, uint8_t pd[CIO_PAD_COUNT], RawPad *raw, int *guide) {
    Player *pl = &g_players[p];
    pl->dropped = 0;
    Device *e = dev_by_id(pl->dev);
    *guide = 0;
    if (!e || e->gone || !e->d.ops->read(e->d.ctx, raw)) {
        if (p == 0) {
            uint64_t none = 0;
            cio_gate_hold(&g_hold, 0, plat_now_ns(), &none);
            g_fullscreen_pending = 0;
        }
        return 0;
    }
    for (int k = CIO_PAD_SOUTH; k < CIO_PAD_COUNT; k++) pd[k] = raw->down[k];
    pd[CIO_PAD_ZL] = raw->axes[AX_LT] > TRIGGER_ON;
    pd[CIO_PAD_ZR] = raw->axes[AX_RT] > TRIGGER_ON;
    int held = raw->guide != 0;   // the press that opened the Xbox Game Bar must not open the menu on return
    for (int k = CIO_PAD_SOUTH; k < CIO_PAD_COUNT; k++) held |= pd[k];
    if (cio_gate_background(&pl->bg_latch, !g_opt.pad_background && !k_focused, held)) {
        memset(pd, 0, CIO_PAD_COUNT);
        pl->dropped = 1;
        if (p == 0) {
            uint64_t none = 0;
            cio_gate_hold(&g_hold, 0, plat_now_ns(), &none);
            g_fullscreen_pending = 0;
        }
        return 1;
    }
    *guide = raw->guide;
    if (p != 0) return 1;
    // The fixed Minus+Plus hold works on physical Start/Back before remapping: it neither depends on the bindings nor
    // swallows another device's or the keyboard's inputs.
    if (g_hold.device != e->id) g_fullscreen_pending = 0;
    uint64_t sc = (pd[CIO_PAD_START] ? 1ull << CIO_B_PLUS : 0) | (pd[CIO_PAD_BACK] ? 1ull << CIO_B_MINUS : 0);
    if (g_opt.shortcuts && g_opt.fullscreen_hold) g_fullscreen_pending |= cio_gate_hold(&g_hold, e->id, plat_now_ns(), &sc);
    else g_hold = CioHoldGate{}, g_fullscreen_pending = 0;
    if (!(sc & 1ull << CIO_B_PLUS)) pd[CIO_PAD_START] = 0;
    if (!(sc & 1ull << CIO_B_MINUS)) pd[CIO_PAD_BACK] = 0;
    return 1;
}

int pad_read(int p, uint64_t *b, int32_t sl[2], int32_t sr[2], int *guide) {
    uint8_t pd[CIO_PAD_COUNT] = {0};
    RawPad raw = {};
    if (!physical(p, pd, &raw, guide)) return 0;
    if (g_players[p].dropped) return 1;   // connected, nothing held, sticks centred
    Device *e = dev_by_id(g_players[p].dev);
    *b |= cio_input_map_pad_buttons(&g_map, pd, layout_of(p, e));
    cio_input_pad_stick(raw.axes[AX_LX], -(int32_t)raw.axes[AX_LY], g_opt.dead_zone, sl);
    cio_input_pad_stick(raw.axes[AX_RX], -(int32_t)raw.axes[AX_RY], g_opt.dead_zone, sr);
    return 1;
}

void stick_bits(uint64_t *b, int32_t x, int32_t y, int first) {
    if (x < -STICK_DIR) *b |= 1ull << (first + 0);
    if (y > STICK_DIR) *b |= 1ull << (first + 1);
    if (x > STICK_DIR) *b |= 1ull << (first + 2);
    if (y < -STICK_DIR) *b |= 1ull << (first + 3);
}

void pick(int32_t *x, int32_t *y, int32_t kx, int32_t ky) {
    int64_t a = (int64_t)*x * *x + (int64_t)*y * *y, c = (int64_t)kx * kx + (int64_t)ky * ky;
    if (c > a) *x = kx, *y = ky;
}

// The mouse camera as a right-stick sample held for the whole presented frame (DKB Recomp). g_lock held.
void mouse_camera(int32_t out[2]) {
    static uint64_t frame = ~0ull, t0;
    static int32_t held[2];
    static int resume;
    uint64_t now = plat_now_ns(), cur = frames();
    int32_t dx, dy;
    if (g_mouse_direct_frame != ~0ull && cur - g_mouse_direct_frame <= 2 && k_captured) {
        held[0] = held[1] = 0;   // the direct camera consumes raw motion itself
        frame = ~0ull, resume = 1;
        out[0] = out[1] = 0;
        return;
    }
    if (!k_captured) {
        mouse_take(&dx, &dy);
        held[0] = held[1] = 0;
        frame = ~0ull, resume = 0;
    } else if (resume) {   // counts the direct camera left can span frames: drop that batch, start a fresh interval
        mouse_take(&dx, &dy);
        held[0] = held[1] = 0;
        frame = cur, t0 = now, resume = 0;
    } else {
        double age = frame == ~0ull ? 0 : (double)(now - t0) / 1e9;
        if (cur != frame) {
            double dt = age < 0.004 ? 0.004 : age > 0.1 ? 0.1 : age;
            mouse_take(&dx, &dy);
            cio_input_mouse_stick(dx, dy, dt, g_opt.mouse_sens, held);
            frame = cur, t0 = now;
        } else if (age > 0.1) {
            held[0] = held[1] = 0;   // frames stopped: do not hold a deflection
        }
    }
    out[0] = held[0], out[1] = held[1];
}

int live_read(Live *L, uint64_t *b, int32_t sl[2], int32_t sr[2]) {
    if (!L->path[0]) return 0;
    if (L->calls++ % 6 == 0) {
        L->bits = 0, L->ls[0] = L->ls[1] = L->rs[0] = L->rs[1] = 0;
        if (FILE *f = fopen(L->path, "r")) {
            char line[256];
            if (fgets(line, sizeof line, f)) {
                char *save = NULL;
                for (char *tok = strtok_r(line, " ,\r\n\t", &save); tok; tok = strtok_r(NULL, " ,\r\n\t", &save)) {
                    int x, y;
                    if (sscanf(tok, "LSTICK:%d:%d", &x, &y) == 2) { L->ls[0] = x, L->ls[1] = y; continue; }
                    if (sscanf(tok, "RSTICK:%d:%d", &x, &y) == 2) { L->rs[0] = x, L->rs[1] = y; continue; }
                    int bit = cio_script_button(tok);
                    if (bit >= 0) L->bits |= 1ull << bit;
                }
            }
            fclose(f);
        }
    }
    *b |= L->bits;
    if (L->ls[0] || L->ls[1]) sl[0] = L->ls[0], sl[1] = L->ls[1];
    if (L->rs[0] || L->rs[1]) sr[0] = L->rs[0], sr[1] = L->rs[1];
    return 1;
}

// ---- scripts (g_script_lock held)

void script_add(const CioScriptEv &e) {
    if (g_nev == g_cap_ev) {
        int cap = g_cap_ev ? g_cap_ev * 2 : 32;
        CioScriptEv *n = (CioScriptEv *)realloc(g_ev, (size_t)cap * sizeof *g_ev);
        if (!n) cio::fatal("input: out of memory (script)");
        g_ev = n, g_cap_ev = cap;
    }
    g_ev[g_nev++] = e;
}

void script_load(void) {
    g_script_state = 1;
    if (!g_script_path[0]) return;
    FILE *f = fopen(g_script_path, "r");
    if (!f) {
        cio::log("input: cannot open the input script %s", g_script_path);
        return;
    }
    char line[256];
    int ln = 0;
    while (fgets(line, sizeof line, f)) {
        ln++;
        CioScriptEv e;
        char err[64];
        int r = cio_script_parse_line(line, &e, err, sizeof err);
        if (r < 0) cio::log("input: script line %d: %s", ln, err);
        if (r <= 0) continue;
        script_add(e);
        g_script_mixed |= e.timed && !e.wait;
    }
    fclose(f);
    cio_script_link(g_ev, g_nev);
    cio::log("input: script %s, %d events", g_script_path, g_nev);
}

int wait_met(const CioScriptEv *e, int i, int64_t w) {
    if (g_wait_armed != i) {   // the first call arms it: a file opened before does not count
        g_wait_armed = i;
        plat_xchg32(&g_wait_file_hit, 0);
        cio::Lock wl(&g_wait_file_lock);
        if (e->wait == CIO_SCRIPT_WAIT_FILE && e->arg[0]) {
            cio::copy_str(g_wait_file_buf, sizeof g_wait_file_buf, e->arg);
            __atomic_store_n(&g_wait_file_active, 1, __ATOMIC_RELEASE);
        } else {
            g_wait_file_buf[0] = 0;
            __atomic_store_n(&g_wait_file_active, 0, __ATOMIC_RELEASE);
        }
    }
    return e->wait == CIO_SCRIPT_WAIT_WORLD ? w >= 0 : e->wait == CIO_SCRIPT_WAIT_FILE && g_wait_file_hit;
}

// The players 2.. a script line still drives (bit p for player p + 1): a scripted player is connected from the
// script's start until its last line has ended, the way cio_script_due ends a line (an untimed line also ends where
// the world clock starts in a script with timed lines). Lines behind a wait that has not passed have not ended.
uint32_t script_players(uint64_t tick, int64_t w) {
    uint32_t m = 0;
    for (int i = 0; i < g_nev; i++) {
        const CioScriptEv *e = &g_ev[i];
        if (e->wait || e->player <= 0 || e->player >= CIO_MAX_PLAYERS || (m >> e->player & 1)) continue;
        uint64_t t = tick;
        int64_t sw = w;
        int ended = 0;
        if (cio_script_clock(g_ev, i, &t, &sw)) {
            if (e->timed) ended = sw >= 0 && (uint64_t)sw >= e->at + e->hold && e->logged;
            else ended = (g_script_mixed && sw >= 0) || t >= e->at + e->hold;
        }
        if (!ended) m |= 1u << e->player;
    }
    return m;
}

void script_apply(int player, uint64_t *b, int32_t sl[2], int32_t sr[2], int *connected) {
    cio::Lock l(&g_script_lock);
    if (!g_script_state) script_load();
    if (!g_nev) return;
    uint64_t fr = frames(), tick = ticks();
    int64_t w = world_us();
    if (connected && player > 0 && player < CIO_MAX_PLAYERS && (script_players(tick, w) >> player & 1)) *connected = 1;
    for (int i = 0; i < g_nev; i++) {
        CioScriptEv *e = &g_ev[i];
        uint64_t t = tick;
        int64_t sw = w;
        if (!cio_script_clock(g_ev, i, &t, &sw)) continue;
        if (e->wait) {
            if (player != 0) continue;   // waits advance on player 1's polls
            int r = e->logged ? 0 : cio_script_wait(g_ev, i, tick, w, wait_met(e, i, w));
            if (!r) continue;
            {
                cio::Lock wl(&g_wait_file_lock);
                g_wait_file_buf[0] = 0;
                __atomic_store_n(&g_wait_file_active, 0, __ATOMIC_RELEASE);
            }
            double unit = e->timed ? 1e-3 : 1000.0 / 60, at = e->at * unit, got = e->landed * unit;
            if (e->timed && !e->off_w && !e->landed)
                cio::log("input: script frame %llu: %s %s before the world clock (asked %.1f ms)", (unsigned long long)fr,
                         e->text, r == 1 ? "held" : "timed out", at);
            else
                cio::log("input: script frame %llu: %s %s at %.1f ms (asked %.1f): the lines after it move by %+.1f ms",
                         (unsigned long long)fr, e->text, r == 1 ? "held" : "timed out", got, at, got - at);
            continue;
        }
        if (e->player != player) continue;
        int due = cio_script_due(e, t, sw, g_script_mixed);
        if (!due) continue;
        if (due == 2 && e->timed)
            cio::log("input: script frame %llu at %.1f ms (asked %.1f): %s", (unsigned long long)fr, sw / 1000.0,
                     e->at / 1000.0, e->text);
        else if (due == 2)
            cio::log("input: script frame %llu tick %llu (asked %llu): %s", (unsigned long long)fr, (unsigned long long)t,
                     (unsigned long long)e->at, e->text);
        if (e->stick) {
            int32_t *s = e->stick == 1 ? sl : sr;
            s[0] = e->x, s[1] = e->y;
        } else *b |= 1ull << e->bit;
    }
    if (g_script_done || player != 0) return;
    CioScriptSummary s = cio_script_summary(g_ev, g_nev, tick, w, g_script_mixed);
    if (s.pending) return;
    g_script_done = 1;
    cio::log("input: script done at frame %llu: %d of %d events landed, latest %llu ticks and %.1f ms after the time asked",
             (unsigned long long)fr, s.landed, s.total, (unsigned long long)s.max_late_ticks, s.max_late_ms);
    if (s.waits) cio::log("input: script waits: %d, %d of them timed out", s.waits, s.timeouts);
}

// ---- recording (player 1's merged input as script lines, g_script_lock held)
void rec_line(uint64_t from, int64_t from_w, uint64_t fr, int64_t w, const char *what) {
    if (from_w >= 0 && w >= from_w)
        fprintf(g_rec, "@%.1f %s %.1f\n", from_w / 1000.0, what, (w > from_w ? w - from_w : 1000) / 1000.0);
    else fprintf(g_rec, "%llu %s %llu\n", (unsigned long long)from, what, (unsigned long long)(fr > from ? fr - from : 1));
}

void rec_close_stick(int s, uint64_t fr, int64_t w) {
    if (!rec_stick_from[s]) return;
    char what[48];
    snprintf(what, sizeof what, "%s %d %d", s ? "RSTICK" : "LSTICK", rec_stick[s][0], rec_stick[s][1]);
    rec_line(rec_stick_from[s] - 1, rec_stick_w[s], fr, w, what);
    rec_stick_from[s] = 0;
}

void rec_flush_all(void) {
    cio::Lock l(&g_script_lock);
    if (g_rec_state != 1) return;
    uint64_t fr = ticks() + 1;
    int64_t w = world_us();
    for (int i = 0; i < 16; i++)
        if (rec_down[i]) {
            rec_line(rec_down[i] - 1, rec_down_w[i], fr, w, cio_script_button_name(i));
            rec_down[i] = 0;
        }
    rec_close_stick(0, fr, w);
    rec_close_stick(1, fr, w);
    fflush(g_rec);
}

void rec_apply(uint64_t b, const int32_t sl[2], const int32_t sr[2]) {
    cio::Lock l(&g_script_lock);
    if (!g_rec_state) {
        g_rec = g_record_path[0] ? fopen(g_record_path, "w") : NULL;
        g_rec_state = g_rec ? 1 : -1;
        if (g_record_path[0] && !g_rec) cio::log("input: cannot open the input recording %s", g_record_path);
        if (g_rec) {
            fprintf(g_rec, "# Recorded input; frame = 60 Hz ticks of game time, @ms = world clock.\n");
            atexit(rec_flush_all);
            cio::log("input: recording to %s", g_record_path);
        }
    }
    if (g_rec_state != 1) return;
    uint64_t fr = ticks();
    int64_t w = world_us();
    int wrote = 0;
    if (w >= 0 && rec_last_w < 0) {   // the world clock starts: what is held goes on as timed events from @0
        for (int i = 0; i < 16; i++)
            if (rec_down[i]) {
                rec_line(rec_down[i] - 1, -1, fr, -1, cio_script_button_name(i));
                rec_down[i] = fr + 1, rec_down_w[i] = w, wrote = 1;
            }
        for (int s = 0; s < 2; s++)
            if (rec_stick_from[s]) {
                rec_close_stick(s, fr, -1);
                rec_stick_from[s] = fr + 1, rec_stick_w[s] = w, wrote = 1;
            }
    }
    rec_last_w = w;
    for (int i = 0; i < 16; i++) {
        int down = (b >> i & 1) != 0;
        if (down && !rec_down[i]) rec_down[i] = fr + 1, rec_down_w[i] = w;
        else if (!down && rec_down[i]) {
            rec_line(rec_down[i] - 1, rec_down_w[i], fr, w, cio_script_button_name(i));
            rec_down[i] = 0, wrote = 1;
        }
    }
    const int32_t *st[2] = {sl, sr};
    for (int s = 0; s < 2; s++) {
        int moved = abs(st[s][0] - rec_stick[s][0]) > REC_STICK_STEP || abs(st[s][1] - rec_stick[s][1]) > REC_STICK_STEP ||
                    ((st[s][0] || st[s][1]) != (rec_stick[s][0] || rec_stick[s][1]));
        if (!moved) continue;
        if (rec_stick_from[s]) rec_close_stick(s, fr, w), wrote = 1;
        rec_stick[s][0] = st[s][0], rec_stick[s][1] = st[s][1];
        if (st[s][0] || st[s][1]) rec_stick_from[s] = fr + 1, rec_stick_w[s] = w;
    }
    if (wrote) fflush(g_rec);
}

// 1 while flag blocks the game's input; state 2 ends at the first poll with nothing held.
int blocked(volatile int32_t *flag, uint64_t buttons) {
    int32_t k = *flag;
    return k && !(k == 2 && !buttons && plat_cas32(flag, 0, 2) == 2);
}

void start_locked(void);

void motion_main(void *);

}  // namespace

// ---- public API

extern "C" void cio_input_options_default(CioInputOptions *o) {
    *o = CioInputOptions{};
    o->dead_zone = 0.10f;
    o->mouse_sens = 1.0f;
    cio::copy_str(o->pad_layout, sizeof o->pad_layout, "auto");
    o->shortcuts = 1;
    o->pad_background = 1;
    o->rumble_hd = 1;
    o->rumble_haptics = 1;
    o->motion = 1;
}

namespace {
void start_locked(void) {
    if (g_state) return;
    g_state = 1;
    if (!g_opt.pad_layout[0]) cio_input_options_default(&g_opt);
    if (!g_defaults.npads[0]) cio_input_map_standard(&g_defaults);
    g_map = g_defaults;
    for (int p = 0; p < CIO_MAX_PLAYERS; p++) {
        g_players[p].layout = -1;
        if (!g_players[p].motion) g_players[p].motion = cio_motion_new();
    }
    uint32_t want = g_cfg.backends;
    if (!want) want = CIO_SDL ? CIO_INPUT_SDL : CIO_INPUT_PS5;
    const struct { uint32_t bit; const Backend *b; } all[] = {
        {CIO_INPUT_VIRTUAL, &backend_virtual}, {CIO_INPUT_SDL, &backend_sdl}, {CIO_INPUT_PS5, &backend_ps5},
        {CIO_INPUT_SWITCH2, &backend_switch2}};
    for (const auto &a : all) {
        if (!(want & a.bit) && a.bit != CIO_INPUT_VIRTUAL) continue;   // virtual pads are always available
        if (a.b->start && !a.b->start(&g_cfg)) continue;
        g_backends[g_nbackends++] = a.b;
        if (a.bit != CIO_INPUT_VIRTUAL) g_real = 1;
    }
    if (g_cfg.test_pad) {
        uint32_t id = cio_input_virtual_attach("Test gamepad", 0, 0, 0);
        int16_t ax[6] = {(int16_t)cio::clamp(g_cfg.test_axes[0], -32768, 32767), (int16_t)cio::clamp(g_cfg.test_axes[1], -32768, 32767),
                         (int16_t)cio::clamp(g_cfg.test_axes[2], -32768, 32767), (int16_t)cio::clamp(g_cfg.test_axes[3], -32768, 32767), 0, 0};
        uint8_t none[CIO_PAD_COUNT] = {0};
        cio_input_virtual_set(id, none, ax);
        cio::log("input: test gamepad attached, sticks at %d,%d %d,%d", ax[0], ax[1], ax[2], ax[3]);
    }
    for (int i = 0; i < g_cfg.virtual_pads && i < CIO_MAX_PLAYERS; i++) {
        char name[32];
        snprintf(name, sizeof name, "Virtual gamepad %d", i + 1);
        cio_input_virtual_attach(name, 0, 0, 0);
    }
    scan();
    if (!g_real) cio::log("input: no gamepad back end, keyboard only");
    else if (!g_players[0].dev) cio::log("input: no gamepad (keyboard only until one is connected)");
}
}  // namespace

extern "C" int cio_input_start(const CioInputConfig *cfg) {
    cio::Lock l(&g_lock);
    if (g_state) return g_real;
    g_cfg = cfg ? *cfg : CioInputConfig{};
    g_max_players = cio::clamp(g_cfg.max_players ? g_cfg.max_players : 1, 1, (int)CIO_MAX_PLAYERS);
    cio::copy_str(g_pref, sizeof g_pref, g_cfg.preferred_device);
    cio::copy_str(g_script_path, sizeof g_script_path, g_cfg.script_path);
    cio::copy_str(g_record_path, sizeof g_record_path, g_cfg.record_path);
    for (int i = 0; i < 2; i++) cio::copy_str(g_live[i].path, sizeof g_live[i].path, g_cfg.live_path[i]);
    g_cfg.preferred_device = g_cfg.script_path = g_cfg.record_path = NULL;
    g_cfg.live_path[0] = g_cfg.live_path[1] = NULL;
    if (cfg && cfg->defaults) g_defaults = *cfg->defaults;
    g_cfg.defaults = NULL;
    if (!g_cfg.ps5_pad_grace_ms) g_cfg.ps5_pad_grace_ms = 2000;
    start_locked();
    return g_real;
}

static int g_cursor_opt;   // g_opt.mouse_sens > 0 && !g_opt.disabled, for cio_input_cursor_allowed

extern "C" void cio_input_set_player1_keep(int keep) {
    cio::Lock l(&g_lock);
    g_cfg.player1_keep = keep != 0;   // assign() reads it at every scan
}

extern "C" void cio_input_set_options(const CioInputOptions *o) {
    {
        cio::Lock l(&g_lock);
        int layout_changed = strcmp(o->pad_layout, g_opt.pad_layout) != 0;
        g_opt = *o;
        g_opt.dead_zone = cio::clamp(g_opt.dead_zone, 0.0f, 0.5f);
        g_opt.mouse_sens = cio::clamp(g_opt.mouse_sens, 0.0f, 10.0f);
        g_opt.pad_layout[sizeof g_opt.pad_layout - 1] = 0;
        if (layout_changed)
            for (auto &p : g_players) p.layout = -1;
        if (!g_opt.mouse_direct) g_mouse_direct_frame = ~0ull;
        __atomic_store_n(&g_cursor_opt, g_opt.mouse_sens > 0 && !g_opt.disabled, __ATOMIC_RELAXED);
    }
    cursor_changed();
}

extern "C" void cio_input_set_binds(const char *const lines[CIO_ACTION_COUNT]) {
    cio::Lock l(&g_lock);
    int changed = 0;
    for (int a = 0; a < CIO_ACTION_COUNT; a++) {
        const char *s = lines && lines[a] ? lines[a] : "";
        if (strcmp(s, g_binds[a])) changed = 1, cio::copy_str(g_binds[a], sizeof g_binds[a], s);
    }
    if (!changed) return;
    if (!g_defaults.npads[0]) cio_input_map_standard(&g_defaults);
    g_map = g_defaults;
    for (int a = 0; a < CIO_ACTION_COUNT; a++)
        if (g_binds[a][0] && cio_input_map_bind(&g_map, &g_defaults, cio_input_action_name(a), g_binds[a]))
            cio::log("input: bind %s = %s", cio_input_action_name(a), g_binds[a]);
}

extern "C" void cio_input_map_snapshot(CioInputMap *m) {
    cio::Lock l(&g_lock);
    start_locked();
    *m = g_map;
}

extern "C" void cio_input_poll(int player, int flags, CioPoll *out) {
    *out = CioPoll{};
    if (player < 0 || player >= CIO_MAX_PLAYERS) return;
    uint64_t b = 0, pb = 0;
    int32_t sl[2] = {0, 0}, sr[2] = {0, 0}, pl_[2] = {0, 0}, pr[2] = {0, 0};
    int guide = 0, connected = player == 0, guide_toggle = 0, fullscreen = 0;
    plat_mutex_lock(&g_lock);
    start_locked();
    int in_range = player < g_max_players;   // a player past max_players has no device and no script lines
    if (in_range) {
        if (g_state == 1 && !g_opt.disabled) {
            pump();
            if (pad_read(player, &pb, pl_, pr, &guide)) connected = 1;
            b = pb, sl[0] = pl_[0], sl[1] = pl_[1], sr[0] = pr[0], sr[1] = pr[1];
        }
        if (player == 0) {
            int g = g_opt.shortcuts && guide;   // the guide button opens or closes the menu and is no game input
            guide_toggle = g && !g_guide_held;
            g_guide_held = g;
            fullscreen = g_fullscreen_pending;
            g_fullscreen_pending = 0;
        }
        uint64_t kb = 0;
        if (player == 0 && k_focused && !g_opt.disabled) {
            uint8_t down[CIO_KEY_COUNT] = {0};
            // Mouse buttons count only while the cursor is captured; one already held when the capture began (the
            // click that refocused the window) is ignored until released.
            static int was_captured;
            static uint8_t mouse_ignore[CIO_KEY_COUNT];
            int cap = k_captured;
            for (int k = 1; k < CIO_KEY_COUNT; k++) {
                down[k] = k_held[k];
                if (k < CIO_KEY_MOUSE_L || k > CIO_KEY_MOUSE_X2) continue;
                if (cap && !was_captured) mouse_ignore[k] = down[k];
                if (!down[k]) mouse_ignore[k] = 0;
                if (!cap || mouse_ignore[k]) down[k] = 0;
            }
            was_captured = cap;
            kb = cio_input_map_key_buttons(&g_map, down);
            b |= kb;
            int32_t k[2];
            cio_input_map_key_stick(&g_map, down, 0, k);
            if (k[0] || k[1]) kb |= 1;
            pick(&sl[0], &sl[1], k[0], k[1]);
            cio_input_map_key_stick(&g_map, down, 1, k);
            pick(&sr[0], &sr[1], k[0], k[1]);
            if (g_opt.mouse_sens > 0) {
                mouse_camera(k);
                pick(&sr[0], &sr[1], k[0], k[1]);
            }
        }
        if (player > 0 && g_players[player].remote) {   // a remote keyboard: the key table without the mouse
            const uint8_t *down = g_players[player].remote_keys;
            connected = 1;
            b |= cio_input_map_key_buttons(&g_map, down);
            int32_t k[2];
            cio_input_map_key_stick(&g_map, down, 0, k);
            pick(&sl[0], &sl[1], k[0], k[1]);
            cio_input_map_key_stick(&g_map, down, 1, k);
            pick(&sr[0], &sr[1], k[0], k[1]);
        }
        if (player == 0) {   // the device used last (button icons): a press, or a stick past a third of its travel
            int moved = pb || abs(pl_[0]) > 11000 || abs(pl_[1]) > 11000 || abs(pr[0]) > 11000 || abs(pr[1]) > 11000;
            if (kb && !moved) plat_xchg32(&g_last_device, CIO_LAST_KEYBOARD);
            else if (moved && !kb) plat_xchg32(&g_last_device, CIO_LAST_PAD);
        }
        if (player < 2 && live_read(&g_live[player], &b, sl, sr) && player == 1) connected = 1;
    }
    uint32_t actions = 0;
    int32_t st[4];
    if (player == 0) {
        plat_mutex_unlock(&g_lock);
        script_apply(0, &b, sl, sr, &connected);
        rec_apply(b, sl, sr);
        plat_mutex_lock(&g_lock);
        st[0] = sl[0], st[1] = sl[1], st[2] = sr[0], st[3] = sr[1];
        int menu_open = g_menu == 1;
        if (g_opt.shortcuts && !g_opt.fullscreen_hold) {
            if (cio_gate_menu(&g_combo_held, menu_open, &b, st)) actions |= CIO_ACT_MENU;
        } else {
            g_combo_held = 0;
            if (menu_open) b = 0, st[0] = st[1] = st[2] = st[3] = 0;
        }
        if (g_opt.shortcuts && cio_gate_overlay(&g_overlay_held, &b)) actions |= CIO_ACT_OVERLAY;
        if (guide_toggle) actions |= CIO_ACT_MENU;
        if (fullscreen) actions |= CIO_ACT_FULLSCREEN;
        sl[0] = st[0], sl[1] = st[1], sr[0] = st[2], sr[1] = st[3];
        plat_mutex_unlock(&g_lock);
    } else {
        plat_mutex_unlock(&g_lock);
        if (in_range) script_apply(player, &b, sl, sr, &connected);
    }
    stick_bits(&b, sl[0], sl[1], CIO_B_SL_LEFT);
    stick_bits(&b, sr[0], sr[1], CIO_B_SR_LEFT);
    if (!(flags & CIO_POLL_UI)) {
        if (player == 0) {
            int text = blocked(&g_block, b), menu = blocked(&g_menu, b);
            if (text || menu) b = 0, sl[0] = sl[1] = sr[0] = sr[1] = 0;
        } else if (g_block || g_menu) {   // a text entry or the menu holds every player; only player 1 ends it
            b = 0, sl[0] = sl[1] = sr[0] = sr[1] = 0;
        }
    }
    out->buttons = b;
    out->stick[0] = sl[0], out->stick[1] = sl[1], out->stick[2] = sr[0], out->stick[3] = sr[1];
    out->actions = actions;
    out->connected = connected;
}

extern "C" uint32_t cio_input_player_mask(void) {
    uint32_t m = 1;
    int max_p;
    {
        cio::Lock l(&g_lock);
        start_locked();
        max_p = g_max_players;
        for (int p = 1; p < max_p; p++)
            if (g_players[p].dev || g_players[p].remote || (p == 1 && g_live[1].path[0])) m |= 1u << p;
    }
    {
        cio::Lock sl(&g_script_lock);
        if (!g_script_state) script_load();
        if (g_nev) m |= script_players(ticks(), world_us()) & ((1u << max_p) - 1);
    }
    return m;
}

extern "C" int cio_input_pad_read(uint64_t *buttons, int32_t stick[2]) {
    uint64_t b = 0;
    int32_t sl[2] = {0, 0}, sr[2] = {0, 0};
    int guide = 0, ok = 0;
    {
        cio::Lock l(&g_lock);
        start_locked();
        if (g_state == 1 && !g_opt.disabled) {
            pump();
            ok = pad_read(0, &b, sl, sr, &guide);
        }
    }
    *buttons = b;
    stick[0] = sl[0], stick[1] = sl[1];
    return ok;
}

extern "C" void cio_input_block(int on) {
    plat_xchg32(&g_block, on ? 1 : 2);
    cursor_changed();
}

extern "C" void cio_input_menu(int open) {
    plat_xchg32(&g_menu, open ? 1 : 2);
    if (!open) {   // the capture Esc gave up comes back
        int32_t o = cur_rel;
        if (o & CUR_ESC) plat_cas32(&cur_rel, 0, o);
    }
    cursor_changed();
}

extern "C" int cio_input_cursor_allowed(void) {
    // (the window thread asks: a snapshot, not g_lock, which callers may hold while they wait on that thread)
    if (g_block == 1 || g_menu == 1) return 0;
    return __atomic_load_n(&g_cursor_opt, __ATOMIC_RELAXED);
}

extern "C" int cio_input_devices(CioDeviceInfo *out, int max) {
    cio::Lock l(&g_lock);
    start_locked();
    if (g_state == 1) scan();
    int n = 0;
    for (int i = 0; i < g_ndevs && n < max; i++)
        if (!g_devs[i].gone) out[n++] = g_devs[i].d.info;
    return n;
}

extern "C" void cio_input_selection_changed(const char *key) {
    cio::Lock l(&g_lock);
    cio::copy_str(g_pref, sizeof g_pref, key);
    g_sel.force = 1;
    g_next_scan_ms = 0;
}

extern "C" int cio_input_selection_automatic(void) {
    cio::Lock l(&g_lock);
    return g_sel.automatic;
}

extern "C" int cio_input_device_of(int player, CioDeviceInfo *out) {
    cio::Lock l(&g_lock);
    Device *e = player >= 0 && player < CIO_MAX_PLAYERS ? dev_by_id(g_players[player].dev) : NULL;
    if (!e || e->gone) return 0;
    *out = e->d.info;
    return 1;
}

extern "C" int cio_input_pad_layout(void) { return plat_cas32(&g_layout_shown, 0, 0); }

extern "C" int cio_input_pad_label(int pad) {
    if (pad < CIO_PAD_SOUTH || pad > CIO_PAD_NORTH) return CIO_PAD_LABEL_NONE;
    return plat_cas32(&g_labels[pad - CIO_PAD_SOUTH], 0, 0);
}

extern "C" int cio_input_last_device(void) {
    int d = plat_cas32(&g_last_device, 0, 0);
    if (d) return d;
    cio::Lock l(&g_lock);
    return g_players[0].dev ? CIO_LAST_PAD : CIO_LAST_KEYBOARD;   // before any input: the gamepad when connected
}

extern "C" int cio_input_sony_pad_present(int wait_ms) {
    int sony = 0, n = 0;
    for (int waited = 0;; waited += 20) {
        {
            cio::Lock l(&g_lock);
            start_locked();
            if (g_state != 1 || g_opt.disabled) return 0;
            scan();
            n = 0;
            for (int i = 0; i < g_ndevs; i++) {
                if (g_devs[i].gone) continue;
                n++;
                int t = g_devs[i].d.info.type;
                sony |= t == CIO_PAD_TYPE_PS3 || t == CIO_PAD_TYPE_PS4 || t == CIO_PAD_TYPE_PS5;
            }
        }
        if (n || waited >= wait_ms) break;
        plat_sleep_ms(20);   // a Bluetooth pad is not always listed right after start
    }
    return sony;
}

extern "C" int cio_input_battery(int player, int *mv) {
    cio::Lock l(&g_lock);
    Device *e = player >= 0 && player < CIO_MAX_PLAYERS ? dev_by_id(g_players[player].dev) : NULL;
    if (mv) *mv = 0;
    if (!e || !e->d.ops->battery) return 0;
    return e->d.ops->battery(e->d.ctx, mv);
}

extern "C" int cio_input_capture(int reset, int *id) {
    static uint8_t prev_k[CIO_KEY_COUNT], prev_p[CIO_PAD_COUNT];
    static int prev_esc;
    uint8_t k[CIO_KEY_COUNT] = {0}, pd[CIO_PAD_COUNT] = {0};
    int fg = k_focused;
    for (int i = 1; i < CIO_KEY_COUNT; i++) k[i] = fg && k_held[i];
    int esc = fg && k_esc;
    {
        cio::Lock l(&g_lock);
        start_locked();
        RawPad raw;
        int guide;
        if (g_state == 1) {
            pump();
            physical(0, pd, &raw, &guide);
        }
    }
    int got = CIO_CAPTURE_NONE;
    if (!reset) {
        if (esc && !prev_esc) got = CIO_CAPTURE_CANCEL;
        for (int i = 1; i < CIO_KEY_COUNT && !got; i++)
            if (k[i] && !prev_k[i]) got = CIO_CAPTURE_KEY, *id = i;
        for (int i = 1; i < CIO_PAD_COUNT && !got; i++)
            if (pd[i] && !prev_p[i]) got = CIO_CAPTURE_PAD, *id = i;
    }
    memcpy(prev_k, k, sizeof k);
    memcpy(prev_p, pd, sizeof pd);
    prev_esc = esc;
    return got;
}

extern "C" int cio_input_remote_attach(void) {
    int p = 1;
    {
        cio::Lock l(&g_lock);
        start_locked();
        while (p < g_max_players && (g_players[p].dev || g_players[p].remote)) p++;
        if (p >= g_max_players) return -1;
        g_players[p].remote = 1;
        memset(g_players[p].remote_keys, 0, sizeof g_players[p].remote_keys);
    }
    cio::log("input: remote keyboard for player %d", p + 1);
    return p;
}

extern "C" void cio_input_remote_detach(int player) {
    if (player <= 0 || player >= CIO_MAX_PLAYERS) return;
    int was;
    {
        cio::Lock l(&g_lock);
        was = g_players[player].remote;
        g_players[player].remote = 0;
        memset(g_players[player].remote_keys, 0, sizeof g_players[player].remote_keys);
    }
    if (was) cio::log("input: remote keyboard of player %d gone", player + 1);
}

extern "C" void cio_input_remote_key(int player, int key, int down) {
    if (player <= 0 || player >= CIO_MAX_PLAYERS || key <= CIO_KEY_NONE || key >= CIO_KEY_COUNT) return;
    if (key >= CIO_KEY_MOUSE_L && key <= CIO_KEY_MOUSE_X2) return;   // a guest's mouse drives nothing here
    cio::Lock l(&g_lock);
    if (g_players[player].remote) g_players[player].remote_keys[key] = down != 0;
}

extern "C" int cio_input_key_of_usb(int u) {
    if (u >= 4 && u <= 29) return CIO_KEY_A + (u - 4);
    if (u >= 30 && u <= 38) return CIO_KEY_1 + (u - 30);
    if (u >= 89 && u <= 97) return CIO_KEY_NUM1 + (u - 89);
    switch (u) {
    case 39: return CIO_KEY_0;
    case 40: return CIO_KEY_ENTER;
    case 42: return CIO_KEY_BACKSPACE;
    case 43: return CIO_KEY_TAB;
    case 44: return CIO_KEY_SPACE;
    case 45: return CIO_KEY_MINUS;
    case 46: return CIO_KEY_EQUALS;
    case 47: return CIO_KEY_LBRACKET;
    case 48: return CIO_KEY_RBRACKET;
    case 49: return CIO_KEY_BACKSLASH;
    case 51: return CIO_KEY_SEMICOLON;
    case 52: return CIO_KEY_APOSTROPHE;
    case 53: return CIO_KEY_GRAVE;
    case 54: return CIO_KEY_COMMA;
    case 55: return CIO_KEY_PERIOD;
    case 56: return CIO_KEY_SLASH;
    case 57: return CIO_KEY_CAPSLOCK;
    case 59: return CIO_KEY_F2;
    case 60: return CIO_KEY_F3;
    case 61: return CIO_KEY_F4;
    case 62: return CIO_KEY_F5;
    case 63: return CIO_KEY_F6;
    case 64: return CIO_KEY_F7;
    case 66: return CIO_KEY_F9;
    case 69: return CIO_KEY_F12;
    case 73: return CIO_KEY_INSERT;
    case 74: return CIO_KEY_HOME;
    case 75: return CIO_KEY_PAGEUP;
    case 76: return CIO_KEY_DELETE;
    case 77: return CIO_KEY_END;
    case 78: return CIO_KEY_PAGEDOWN;
    case 79: return CIO_KEY_RIGHT;
    case 80: return CIO_KEY_LEFT;
    case 81: return CIO_KEY_DOWN;
    case 82: return CIO_KEY_UP;
    case 84: return CIO_KEY_NUM_DIV;
    case 85: return CIO_KEY_NUM_MUL;
    case 86: return CIO_KEY_NUM_SUB;
    case 87: return CIO_KEY_NUM_ADD;
    case 98: return CIO_KEY_NUM0;
    case 99: return CIO_KEY_NUM_DECIMAL;
    case 224: return CIO_KEY_LCTRL;
    case 225: return CIO_KEY_LSHIFT;
    case 226: return CIO_KEY_LALT;
    case 228: return CIO_KEY_RCTRL;
    case 229: return CIO_KEY_RSHIFT;
    }
    return 0;
}

extern "C" int cio_input_guest_pads(void) {
    cio::Lock l(&g_lock);
    int n = 0;
    for (int p = 1; p < g_max_players; p++) {
        Device *e = dev_by_id(g_players[p].dev);
        n += e && e->guest && !e->gone;
    }
    return n;
}

// ---- rumble

namespace {
// g_lock held: the player's open device, unless something else plays its vibration.
Device *rumble_dev(int player) {
    if (player < 0 || player >= g_max_players || g_state != 1) return NULL;
    Device *e = dev_by_id(g_players[player].dev);
    if (!e || e->gone || !e->opened) return NULL;
    if (g_cfg.rumble_claimed && g_cfg.rumble_claimed(g_cfg.user, player, e->id)) return NULL;
    return e;
}
int uses_hd(int player, const Device *e) {
    return e->d.switch1_hd && g_opt.rumble_hd && !g_players[player].hd_failed && e->d.ops->effect;
}
// 1 while the device takes the stream rather than two motors (asks a haptic device to stop when the option is off).
int stream_on(Device *e) {
    if (!e->d.ops->stream) return 0;
    return !e->d.ops->stream_active || e->d.ops->stream_active(e->d.ctx, g_opt.rumble_haptics);
}
}  // namespace

extern "C" int cio_input_rumble(int player, uint16_t low, uint16_t high, uint32_t ms) {
    cio::Lock l(&g_lock);
    Device *e = rumble_dev(player);
    if (!e || !e->d.info.rumble || uses_hd(player, e) || stream_on(e) || !e->d.ops->rumble) return 0;
    int ok = e->d.ops->rumble(e->d.ctx, low, high, ms);
    if (g_opt.rumble_triggers && e->d.ops->rumble_triggers) e->d.ops->rumble_triggers(e->d.ctx, high, high, ms);
    return ok;
}

extern "C" int cio_input_rumble_hd(int player, const float v[2][4], uint32_t ms) {
    cio::Lock l(&g_lock);
    Device *e = rumble_dev(player);
    if (!e || !uses_hd(player, e)) return 0;
    static const float zero[2][4] = {{0, 160, 0, 320}, {0, 160, 0, 320}};
    uint8_t pkt[10];   // SDL's driver stamps the packet counter itself
    cio_switch_rumble_packet(ms ? v : zero, pkt);
    int ok = e->d.ops->effect(e->d.ctx, pkt, sizeof pkt);
    if (ok && ms) g_players[player].hd_sent = 1;
    return ok;
}

// The order is what a device can play, richest first: the waveform carries both bands and their frequencies, an HD
// packet carries them to a Switch pad, and the two motors carry what is left of them -- each band's stronger side,
// through the caller's curve. A haptic pad answers 0 here until its first streamed value has started the waveform,
// which is why the motors still run for that one value.
extern "C" int cio_input_rumble_value(int player, const float v[2][4], uint32_t ms, float curve, float strength) {
    if (!v) return 0;
    if (cio_input_rumble_stream(player, v)) return 1;
    if (cio_input_rumble_hd(player, v, ms)) return 1;
    const float lo = v[0][0] > v[1][0] ? v[0][0] : v[1][0], hi = v[0][2] > v[1][2] ? v[0][2] : v[1][2];
    return cio_input_rumble(player, cio_rumble_motor(lo, curve, strength), cio_rumble_motor(hi, curve, strength), ms);
}

extern "C" int cio_input_rumble_stream(int player, const float v[2][4]) {
    cio::Lock l(&g_lock);
    Device *e = rumble_dev(player);
    if (!e || !e->d.ops->stream) return 0;
    if (e->d.ops->stream_active && !g_opt.rumble_haptics) return e->d.ops->stream_active(e->d.ctx, 0), 0;
    return e->d.ops->stream(e->d.ctx, v);
}

// ---- motion

extern "C" CioMotion *cio_input_motion(int player) {
    cio::Lock l(&g_lock);
    if (player < 0 || player >= CIO_MAX_PLAYERS) return NULL;
    if (!g_players[player].motion) g_players[player].motion = cio_motion_new();
    return g_players[player].motion;
}

namespace {
// 250 Hz: each player's newest gyro and accelerometer sample into its fusion. Without a device with sensors, with
// motion off, or while pad_background = 0 drops the pad, nothing is fed and the sensor reads at rest.
void motion_main(void *) {
    while (!plat_cas32(&g_motion_stop, 0, 0)) {
        plat_wait_ns(4000000);
        struct { CioMotion *m; float a[3], g[3]; } got[CIO_MAX_PLAYERS];
        int n = 0;
        {
            cio::Lock l(&g_lock);
            if (!g_opt.motion || g_opt.disabled) continue;
            pump();
            for (int p = 0; p < g_max_players; p++) {
                Player *pl = &g_players[p];
                Device *e = dev_by_id(pl->dev);
                if (!e || e->gone || !e->opened || pl->dropped || !e->d.ops->sensor_read) continue;
                if (pl->sensor_dev != e->id) {
                    pl->sensor_dev = e->id;
                    pl->sensor_ok = e->d.ops->sensors_on && e->d.ops->sensors_on(e->d.ctx);
                    if (!pl->sensor_ok)
                        cio::log("input: \"%s\" has no gyro and accelerometer: player %d's six-axis sensor reads at rest",
                                 e->d.info.name, p + 1);
                }
                if (pl->sensor_ok && e->d.ops->sensor_read(e->d.ctx, got[n].a, got[n].g)) got[n++].m = pl->motion;
            }
        }
        uint64_t now = plat_now_ns();
        for (int i = 0; i < n; i++) {
            double acc[3], gyro[3];
            cio_motion_axes_sdl(got[i].a, got[i].g, acc, gyro);
            cio_motion_feed(got[i].m, acc, gyro, now);
        }
    }
}
}  // namespace

extern "C" void cio_input_motion_start(void) {
    cio::Lock l(&g_lock);
    start_locked();
    if (g_motion_thread) return;
    if (!g_opt.motion) cio::log("input: motion off; it can be turned on while the game runs");
    if (g_state != 1) {
        g_motion_thread = -1;
        return;
    }
    g_motion = plat_thread_new(motion_main, NULL, "motion");
    if (!g_motion) cio::fatal("input: cannot start the motion thread");
    g_motion_thread = 1;
}

extern "C" void cio_input_shutdown(void) {
    PlatThread *t = NULL;
    {
        cio::Lock l(&g_lock);
        if (g_motion_thread == 1) {
            plat_xchg32(&g_motion_stop, 1);
            t = g_motion;
            g_motion = NULL;
            g_motion_thread = 0;
        }
    }
    if (t) plat_thread_join(t);
    cio::Lock l(&g_lock);
    for (int p = 0; p < g_max_players; p++)
        if (g_players[p].dev) player_release(p, 0);
    for (int i = g_nbackends - 1; i >= 0; i--)
        if (g_backends[i]->stop) g_backends[i]->stop();
    g_nbackends = 0;
    g_ndevs = 0;
    g_state = g_real = 0;
    plat_xchg32(&g_motion_stop, 0);
}

// ---- scripts

extern "C" int cio_input_script_inject(const char *text) {
    char line[256];
    cio::copy_str(line, sizeof line, text);
    CioScriptEv e;
    char err[64];
    if (cio_script_parse_line(line, &e, err, sizeof err) <= 0 || e.timed || e.wait) return 0;
    cio::Lock l(&g_script_lock);
    if (!g_script_state) script_load();
    e.at += ticks() + 1;
    e.seg = -1;
    script_add(e);
    return 1;
}

extern "C" void cio_input_file_opened(const char *path) {
    if (!path || !__atomic_load_n(&g_wait_file_active, __ATOMIC_ACQUIRE)) return;
    cio::Lock wl(&g_wait_file_lock);
    if (g_wait_file_buf[0] && strstr(path, g_wait_file_buf)) plat_xchg32(&g_wait_file_hit, 1);
}

extern "C" void cio_input_script_report(void) {
    cio::Lock l(&g_script_lock);
    if (g_script_state != 1 || !g_nev || g_script_done) return;
    g_script_done = 1;
    CioScriptSummary s = cio_script_summary(g_ev, g_nev, ticks(), world_us(), g_script_mixed);
    cio::log("input: script ended at frame %llu: %d of %d events landed, %d pending", (unsigned long long)frames(),
             s.landed, s.total, s.pending);
    if (s.waits) cio::log("input: script waits: %d, %d of them timed out", s.waits, s.timeouts);
}

// ---- mouse

extern "C" int cio_input_mouse_direct(float degrees[2]) {
    cio::Lock l(&g_lock);
    if (!g_opt.mouse_direct) {
        degrees[0] = degrees[1] = 0;
        return 0;   // raw motion stays for the mouse-to-stick path
    }
    uint64_t frame = frames();
    // A slow frame keeps the mouse distance; only leaving the direct camera drops pending motion.
    int continuous = g_mouse_direct_frame != ~0ull && frame - g_mouse_direct_frame <= 2;
    int32_t dx, dy;
    mouse_take(&dx, &dy);
    g_mouse_direct_frame = frame;
    int enabled = k_captured && k_focused && !g_block && !g_menu && !g_opt.disabled;
    float scale = g_opt.mouse_sens * 0.064f;   // degrees per raw count at sensitivity 1
    degrees[0] = enabled && continuous ? dx * scale : 0;
    degrees[1] = enabled && continuous ? dy * scale : 0;
    return enabled && scale > 0;
}

extern "C" int cio_input_mouse_direct_recent(void) {
    cio::Lock l(&g_lock);
    return g_mouse_direct_frame != ~0ull && frames() - g_mouse_direct_frame <= 2;
}

extern "C" int cio_input_flight_key(void) { return k_focused && k_f8; }

extern "C" void cio_input_cursor_suspend(int on) {
    plat_xchg32(&cur_suspend, on != 0);
    cursor_changed();
}

extern "C" int cio_input_cursor_released(void) { return (cur_rel & CUR_REL) != 0; }

// ---- keyboard and mouse events (window thread)

extern "C" void cio_input_key_event(int key, int down) {
    if (key > 0 && key < CIO_KEY_COUNT) k_held[key] = (uint8_t)(down != 0);
}

extern "C" void cio_input_escape_event(int down, int repeat) {
    plat_xchg32(&k_esc, down != 0);
    // Esc is unbound in the game: it releases the cursor and opens the menu
    if (down && !repeat && !(cur_rel & CUR_REL)) plat_xchg32(&cur_rel, CUR_REL | CUR_ESC), cursor_changed();
}

extern "C" void cio_input_mouse_motion(float dx, float dy) {
    if (!k_captured) return;
    m_rem_x += dx, m_rem_y += dy;
    int32_t ix = (int32_t)m_rem_x, iy = (int32_t)m_rem_y;
    m_rem_x -= (float)ix, m_rem_y -= (float)iy;
    if (ix) plat_add32(&m_dx, ix);
    if (iy) plat_add32(&m_dy, iy);
}

extern "C" void cio_input_mouse_button(int key, int down) {
    if (key >= CIO_KEY_MOUSE_L && key <= CIO_KEY_MOUSE_X2) k_held[key] = (uint8_t)(down != 0);
    if (down && (cur_rel & CUR_REL)) plat_xchg32(&cur_rel, 0), cursor_changed();   // a click in the window captures again
}

void cio::input::kbm_f8(int down) { plat_xchg32(&k_f8, down != 0); }

extern "C" void cio_input_focus_event(int in) {
    plat_xchg32(&k_focused, in != 0);
    if (!in) {
        plat_xchg32(&cur_rel, 0);   // coming back (Alt+Tab) captures again
        for (int k = 0; k < CIO_KEY_COUNT; k++) k_held[k] = 0;   // the key-ups go elsewhere
        plat_xchg32(&k_esc, 0);
        plat_xchg32(&k_f8, 0);
    }
    cursor_changed();
}
