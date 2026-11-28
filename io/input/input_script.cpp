// SPDX-License-Identifier: GPL-3.0-or-later
// Scripted input: the line parser and the scheduler (cio_input.h, pure). DKB Recomp's runtime/input_script.c @ 465a0f1
// (wait lines, the two clocks, the landing summary) with Orbitals' "p<N> " player prefix (runtime/input/input_script.c
// @ c7036a4). Format: io/README.md "Scripted input".
#include <stdio.h>
#include <string.h>

#include "core/cio_internal.h"
#include "cradleio/cio_input.h"

static const struct { const char *name; int bit; } buttons[16] = {
    {"A", CIO_B_A}, {"B", CIO_B_B}, {"X", CIO_B_X}, {"Y", CIO_B_Y}, {"LCLICK", CIO_B_STICK_L}, {"RCLICK", CIO_B_STICK_R},
    {"L", CIO_B_L}, {"R", CIO_B_R}, {"ZL", CIO_B_ZL}, {"ZR", CIO_B_ZR}, {"PLUS", CIO_B_PLUS}, {"MINUS", CIO_B_MINUS},
    {"LEFT", CIO_B_LEFT}, {"UP", CIO_B_UP}, {"RIGHT", CIO_B_RIGHT}, {"DOWN", CIO_B_DOWN},
};

static const double WAIT_TIMEOUT_MS = 60000;

extern "C" int cio_script_button(const char *name) {
    for (const auto &b : buttons)
        if (name && !strcmp(name, b.name)) return b.bit;
    return -1;
}

extern "C" const char *cio_script_button_name(int bit) {
    for (const auto &b : buttons)
        if (b.bit == bit) return b.name;
    return NULL;
}

// The rest of a wait line after "wait": "<condition> [file name] [timeout_ms]"; the timeout is in ms whichever clock
// the line runs on.
static int parse_wait(const char *s, CioScriptEv *e, char *err, size_t err_n) {
    char cond[16];
    int off = 0;
    double t, ms = e->timed ? 1000.0 : 0.06;   // ms to us, or to ticks
    e->hold = (uint64_t)(WAIT_TIMEOUT_MS * ms + 0.5);
    if (sscanf(s, "%15s%n", cond, &off) < 1) { snprintf(err, err_n, "wait needs a condition"); return -1; }
    s += off;
    if (!strcmp(cond, "world")) e->wait = CIO_SCRIPT_WAIT_WORLD;
    else if (!strcmp(cond, "file")) {
        if (sscanf(s, "%63s%n", e->arg, &off) < 1) { snprintf(err, err_n, "wait file needs a name"); return -1; }
        if (strlen(e->arg) >= 63) { snprintf(err, err_n, "wait file name is too long"); return -1; }
        s += off;
        e->wait = CIO_SCRIPT_WAIT_FILE;
    } else {
        snprintf(err, err_n, "unknown wait %s", cond);
        return -1;
    }
    if (sscanf(s, "%lf", &t) == 1 && t > 0) e->hold = (uint64_t)(t * ms + 0.5);
    snprintf(e->text, sizeof e->text, "wait %s%s%s", cond, *e->arg ? " " : "", e->arg);
    return 1;
}

extern "C" int cio_script_parse_line(char *line, CioScriptEv *e, char *err, size_t err_n) {
    char *h = strchr(line, '#');
    if (h) *h = 0;
    while (*line == ' ' || *line == '\t') line++;
    int player = 0;
    if (line[0] == 'p' && line[1] >= '1' && line[1] <= '0' + CIO_MAX_PLAYERS && line[2] == ' ')
        player = line[1] - '1', line += 3;
    char name[32];
    double at;
    int off = 0, timed = line[0] == '@';
    if (sscanf(line, " %31s%n", name, &off) == 1 && !strcmp(name, "wait")) {   // a bare wait: tick 0
        *e = CioScriptEv{};
        e->bit = -1, e->seg = -1, e->player = player;
        return parse_wait(line + off, e, err, err_n);
    }
    off = 0;
    if (sscanf(line + timed, "%lf %31s%n", &at, name, &off) < 2 || at < 0) return 0;
    off += timed;
    double unit = timed ? 1000.0 : 1.0;   // ms to us, or ticks
    *e = CioScriptEv{};
    e->at = (uint64_t)(at * unit + 0.5), e->hold = timed ? 66667 : 4, e->bit = -1, e->timed = timed, e->seg = -1;
    e->player = player;
    if (!strcmp(name, "wait")) return parse_wait(line + off, e, err, err_n);
    char who[4] = "";
    if (player) snprintf(who, sizeof who, "p%d ", player + 1);
    long a, b;
    double c;
    if (!strcmp(name, "LSTICK") || !strcmp(name, "RSTICK")) {
        int n = sscanf(line + off, "%ld %ld %lf", &a, &b, &c);
        if (n < 2) { snprintf(err, err_n, "%s needs x y [hold]", name); return -1; }
        e->stick = name[0] == 'L' ? 1 : 2;
        e->x = (int32_t)a, e->y = (int32_t)b;
        if (n >= 3 && c > 0) e->hold = (uint64_t)(c * unit + 0.5);
        snprintf(e->text, sizeof e->text, "%s%s %d %d", who, name, e->x, e->y);
        return 1;
    }
    e->bit = cio_script_button(name);
    if (e->bit < 0) { snprintf(err, err_n, "unknown button %s", name); return -1; }
    if (sscanf(line + off, "%lf", &c) == 1 && c > 0) e->hold = (uint64_t)(c * unit + 0.5);
    snprintf(e->text, sizeof e->text, "%s%s", who, name);
    return 1;
}

extern "C" void cio_script_link(CioScriptEv *ev, int n) {
    int last = -1;
    for (int i = 0; i < n; i++) {
        ev[i].seg = last;
        if (ev[i].wait) last = i;
    }
}

extern "C" int cio_script_clock(const CioScriptEv *ev, int i, uint64_t *tick, int64_t *w) {
    int s = ev[i].seg;
    if (s < 0) return 1;
    if (!ev[s].logged) return 0;
    *tick = (uint64_t)((int64_t)*tick - ev[s].off_t);
    if (*w >= 0) *w -= ev[s].off_w;
    return 1;
}

extern "C" int cio_script_wait(CioScriptEv *ev, int i, uint64_t tick, int64_t w, int met) {
    CioScriptEv *e = &ev[i];
    uint64_t t = tick;
    int64_t sw = w;
    if (e->logged || !cio_script_clock(ev, i, &t, &sw)) return 0;
    // A timed wait's timeout runs on the world clock, so it does not run out before that clock starts.
    int64_t now = e->timed ? sw : (int64_t)t;
    // A bare wait (at == 0) times out from the moment it was reached, not from the earlier wait's recorded time.
    if (!e->armed_set && now >= 0) e->armed = now, e->armed_set = 1;
    int64_t base = e->at ? (int64_t)e->at : e->armed;
    int r = met ? 1 : now >= 0 && now >= base + (int64_t)e->hold ? 2 : 0;
    if (!r) return 0;
    // From here on both clocks read the wait's time: the lines after it keep their spacing from it. The world clock
    // is left unshifted when it had not started yet.
    int64_t at_t = e->timed ? (int64_t)(e->at * 60 / 1000000) : (int64_t)e->at;
    int64_t at_w = e->timed ? (int64_t)e->at : (int64_t)(e->at * 1000000 / 60);
    e->off_t = (int64_t)tick - at_t;
    e->off_w = w >= 0 ? w - at_w : 0;
    e->landed = (uint64_t)(now < 0 ? 0 : now);
    e->logged = r;
    return r;
}

extern "C" int cio_script_due(CioScriptEv *e, uint64_t tick, int64_t w, int mixed) {
    if (e->timed ? w < 0 : mixed && w >= 0) return 0;
    uint64_t now = e->timed ? (uint64_t)w : tick;
    // A timed event shorter than a clock step still applies once; an untimed one runs on whole ticks.
    if (now < e->at || (now >= e->at + e->hold && (e->logged || !e->timed))) return 0;
    if (e->logged) return 1;
    e->logged = 1;
    e->landed = now;
    return 2;
}

extern "C" CioScriptSummary cio_script_summary(const CioScriptEv *ev, int n, uint64_t tick, int64_t w, int mixed) {
    CioScriptSummary s = {};
    s.total = n;
    for (int i = 0; i < n; i++) {
        const CioScriptEv *e = &ev[i];
        uint64_t t = tick;
        int64_t sw = w;
        if (e->wait) {
            s.total--, s.waits++;
            s.pending += !e->logged;
            s.timeouts += e->logged == 2;
            continue;
        }
        if (!cio_script_clock(ev, i, &t, &sw)) { s.pending++; continue; }
        if (!e->logged) {
            s.pending += e->timed || !((mixed && sw >= 0) || t >= e->at + e->hold);
            continue;
        }
        s.landed++;
        uint64_t late = e->landed - e->at;
        if (!e->timed) { if (late > s.max_late_ticks) s.max_late_ticks = late; }
        else if (late / 1000.0 > s.max_late_ms) s.max_late_ms = late / 1000.0;
    }
    return s;
}
