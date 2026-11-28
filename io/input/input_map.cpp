// SPDX-License-Identifier: GPL-3.0-or-later
// Binding tables, bind lines, the pure mapping functions, the menu's remapping edits and the input gates
// (cio_input.h). Ported from DKB Recomp runtime/input_map.c @ 465a0f1 (GPL-3.0-or-later; its layout from TotK Recomp,
// MIT): the tables are now arguments instead of one global, so the defaults are the game's data.
#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

#include "core/cio_internal.h"
#include "cradleio/cio_input.h"

#define STICK_MAX 32767
#define DIAGONAL 23170   // STICK_MAX / sqrt(2)
#define MOUSE_FULL_CPS 3000.0

static const CioBinding standard_keys[] = {
    {CIO_KEY_W, CIO_B_SL_UP}, {CIO_KEY_A, CIO_B_SL_LEFT}, {CIO_KEY_S, CIO_B_SL_DOWN}, {CIO_KEY_D, CIO_B_SL_RIGHT},
    {CIO_KEY_UP, CIO_B_SR_UP}, {CIO_KEY_LEFT, CIO_B_SR_LEFT}, {CIO_KEY_DOWN, CIO_B_SR_DOWN}, {CIO_KEY_RIGHT, CIO_B_SR_RIGHT},
    {CIO_KEY_MOUSE_L, CIO_B_Y}, {CIO_KEY_MOUSE_R, CIO_B_ZL}, {CIO_KEY_Z, CIO_B_ZL}, {CIO_KEY_F, CIO_B_ZR},
    {CIO_KEY_X, CIO_B_ZR}, {CIO_KEY_SPACE, CIO_B_X}, {CIO_KEY_LSHIFT, CIO_B_B}, {CIO_KEY_E, CIO_B_A},
    {CIO_KEY_Q, CIO_B_L}, {CIO_KEY_R, CIO_B_R}, {CIO_KEY_LCTRL, CIO_B_STICK_L}, {CIO_KEY_C, CIO_B_STICK_R},
    {CIO_KEY_1, CIO_B_LEFT}, {CIO_KEY_2, CIO_B_UP}, {CIO_KEY_3, CIO_B_RIGHT}, {CIO_KEY_4, CIO_B_DOWN},
    {CIO_KEY_TAB, CIO_B_PLUS}, {CIO_KEY_M, CIO_B_MINUS},
};

// By position: south is Switch B, east A, west Y, north X (Nintendo); Xbox swaps A with B and X with Y.
static void standard_pads(CioPadBinding *t, int *n, int south, int east, int west, int north) {
    const CioPadBinding p[] = {
        {CIO_PAD_SOUTH, (uint8_t)south}, {CIO_PAD_EAST, (uint8_t)east}, {CIO_PAD_WEST, (uint8_t)west},
        {CIO_PAD_NORTH, (uint8_t)north}, {CIO_PAD_LSTICK, CIO_B_STICK_L}, {CIO_PAD_RSTICK, CIO_B_STICK_R},
        {CIO_PAD_L, CIO_B_L}, {CIO_PAD_R, CIO_B_R}, {CIO_PAD_START, CIO_B_PLUS}, {CIO_PAD_BACK, CIO_B_MINUS},
        {CIO_PAD_DPAD_LEFT, CIO_B_LEFT}, {CIO_PAD_DPAD_UP, CIO_B_UP}, {CIO_PAD_DPAD_RIGHT, CIO_B_RIGHT},
        {CIO_PAD_DPAD_DOWN, CIO_B_DOWN}, {CIO_PAD_ZL, CIO_B_ZL}, {CIO_PAD_ZR, CIO_B_ZR}};
    memcpy(t, p, sizeof p);
    *n = (int)(sizeof p / sizeof *p);
}

extern "C" void cio_input_map_standard(CioInputMap *m) {
    memset(m, 0, sizeof *m);
    cio_input_map_set_keys(m, standard_keys, (int)(sizeof standard_keys / sizeof *standard_keys));
    standard_pads(m->pads[CIO_PAD_LAYOUT_NINTENDO], &m->npads[CIO_PAD_LAYOUT_NINTENDO], CIO_B_B, CIO_B_A, CIO_B_Y, CIO_B_X);
    standard_pads(m->pads[CIO_PAD_LAYOUT_XBOX], &m->npads[CIO_PAD_LAYOUT_XBOX], CIO_B_A, CIO_B_B, CIO_B_X, CIO_B_Y);
}

extern "C" void cio_input_map_set_keys(CioInputMap *m, const CioBinding *keys, int n) {
    if (n > CIO_BINDING_MAX) n = CIO_BINDING_MAX;
    memcpy(m->keys, keys, (size_t)n * sizeof *keys);
    m->nkeys = n;
}

static const char *const action_names[CIO_ACTION_COUNT] = {
    "A", "B", "X", "Y", "LCLICK", "RCLICK", "L", "R", "ZL", "ZR", "PLUS", "MINUS", "LEFT", "UP", "RIGHT", "DOWN",
    "LSTICK_LEFT", "LSTICK_UP", "LSTICK_RIGHT", "LSTICK_DOWN", "RSTICK_LEFT", "RSTICK_UP", "RSTICK_RIGHT", "RSTICK_DOWN"};
static const char *const pad_names[CIO_PAD_COUNT] = {
    NULL, "south", "east", "west", "north", "lstick", "rstick", "l", "r", "start", "back",
    "dpad_left", "dpad_up", "dpad_right", "dpad_down", "zl", "zr", "lpaddle1", "rpaddle1", "lpaddle2", "rpaddle2",
    "touchpad"};
static const char *const key_names[CIO_KEY_COUNT] = {   // in enum order
    NULL,
    "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m", "n", "o", "p", "q", "r", "s", "t",
    "u", "v", "w", "x", "y", "z",
    "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
    "space", "tab", "lshift", "lctrl", "up", "down", "left", "right",
    "mouse_l", "mouse_r", "mouse_m", "mouse_x1", "mouse_x2",
    "enter", "backspace", "rshift", "rctrl", "lalt", "capslock", "insert", "delete", "home", "end",
    "pageup", "pagedown",
    "f2", "f3", "f4", "f5", "f6", "f7", "f9", "f12",
    "num0", "num1", "num2", "num3", "num4", "num5", "num6", "num7", "num8", "num9",
    "num_add", "num_sub", "num_mul", "num_div", "num_decimal",
    "minus", "equals", "lbracket", "rbracket", "semicolon", "apostrophe", "comma", "period", "slash",
    "backslash", "grave"};

extern "C" const char *cio_input_action_name(int a) { return a >= 0 && a < CIO_ACTION_COUNT ? action_names[a] : NULL; }
extern "C" const char *cio_input_key_name(int k) { return k > CIO_KEY_NONE && k < CIO_KEY_COUNT ? key_names[k] : NULL; }
extern "C" const char *cio_input_pad_name(int p) { return p > CIO_PAD_NONE && p < CIO_PAD_COUNT ? pad_names[p] : NULL; }

extern "C" int cio_input_action_id(const char *name) {
    for (int a = 0; name && a < CIO_ACTION_COUNT; a++)
        if (!strcasecmp(action_names[a], name)) return a;
    return -1;
}

extern "C" int cio_input_key_id(const char *name) {
    for (int k = CIO_KEY_A; name && k < CIO_KEY_COUNT; k++)
        if (key_names[k] && !strcasecmp(key_names[k], name)) return k;
    return CIO_KEY_NONE;
}

static int pad_id(const char *name) {
    for (int p = CIO_PAD_SOUTH; p < CIO_PAD_COUNT; p++)
        if (!strcasecmp(pad_names[p], name)) return p;
    return CIO_PAD_NONE;
}

static char *trim(char *s) {
    while (*s == ' ' || *s == '\t') s++;
    char *e = s + strlen(s);
    while (e > s && (e[-1] == ' ' || e[-1] == '\t' || e[-1] == '\r' || e[-1] == '\n')) *--e = 0;
    return s;
}

extern "C" int cio_input_map_keys_of(const CioInputMap *m, int action, uint8_t *out, int max) {
    int n = 0;
    for (int i = 0; i < m->nkeys; i++)
        if (m->keys[i].action == action && n < max) out[n++] = m->keys[i].key;
    return n;
}

extern "C" int cio_input_map_pads_of(const CioInputMap *m, int action, int layout, uint8_t *out, int max) {
    int n = 0;
    for (int i = 0; i < m->npads[layout]; i++)
        if (m->pads[layout][i].action == action && n < max) out[n++] = m->pads[layout][i].pad;
    return n;
}

// action's keys become list[0..n): its old ones go, the new ones are appended (the table keeps its order otherwise).
static void keys_put(CioInputMap *m, int action, const uint8_t *list, int n) {
    int w = 0;
    for (int i = 0; i < m->nkeys; i++)
        if (m->keys[i].action != action) m->keys[w++] = m->keys[i];
    m->nkeys = w;
    for (int i = 0; i < n && m->nkeys < CIO_BINDING_MAX; i++) m->keys[m->nkeys++] = CioBinding{list[i], (uint8_t)action};
}

static void pads_put(CioInputMap *m, int layout, int action, const uint8_t *list, int n) {
    CioPadBinding *t = m->pads[layout];
    int w = 0;
    for (int i = 0; i < m->npads[layout]; i++)
        if (t[i].action != action) t[w++] = t[i];
    m->npads[layout] = w;
    for (int i = 0; i < n && m->npads[layout] < CIO_PAD_BINDING_MAX; i++)
        t[m->npads[layout]++] = CioPadBinding{list[i], (uint8_t)action};
}

extern "C" int cio_input_map_bind(CioInputMap *m, const CioInputMap *defs, const char *button, const char *list) {
    int action = cio_input_action_id(button);
    if (action < 0) {
        cio::log("input: bind: unknown button '%s'", button ? button : "");
        return 0;
    }
    uint8_t keys[CIO_BINDING_MAX], pads[CIO_PAD_BINDING_MAX];
    int nk = 0, np = 0, none = 0, key_def = 0, pad_def = 0, bad = 0;
    char buf[256];
    cio::copy_str(buf, sizeof buf, list);
    char *save = NULL;
    for (char *tok = strtok_r(buf, ",", &save); tok; tok = strtok_r(NULL, ",", &save)) {
        tok = trim(tok);
        if (!strcasecmp(tok, "none")) { none = 1; continue; }
        int ok = 0;
        if (!strncasecmp(tok, "pad:", 4) && action < CIO_B_SL_LEFT) {
            const char *name = trim(tok + 4);
            int p = pad_id(name);
            if (!strcasecmp(name, "default")) pad_def = ok = 1;
            else if (p && np < CIO_PAD_BINDING_MAX) pads[np++] = (uint8_t)p, ok = 1;
        } else if (!strncasecmp(tok, "key:", 4)) {
            const char *name = trim(tok + 4);
            int k = cio_input_key_id(name);
            if (!strcasecmp(name, "default")) key_def = ok = 1;
            else if (k && nk < CIO_BINDING_MAX) keys[nk++] = (uint8_t)k, ok = 1;
        }
        if (!ok) {
            bad++;
            cio::log("input: bind %s: ignoring '%s' (expected pad:<name> or key:<name>; stick directions take keys only)",
                     button, tok);
        }
    }
    if (!nk && !np && !none && !key_def && !pad_def) {
        if (bad) cio::log("input: bind %s: no valid entry, keeping the defaults", button);
        return 0;
    }
    uint8_t list_k[CIO_BINDING_MAX];
    int n = key_def ? cio_input_map_keys_of(defs, action, list_k, CIO_BINDING_MAX) : 0;
    for (int i = 0; i < nk && n < CIO_BINDING_MAX; i++) list_k[n++] = keys[i];
    keys_put(m, action, list_k, n);
    for (int l = 0; l < CIO_PAD_LAYOUT_COUNT; l++) {   // a bind line names physical buttons: the same in every layout
        uint8_t list_p[CIO_PAD_BINDING_MAX];
        int c = pad_def ? cio_input_map_pads_of(defs, action, l, list_p, CIO_PAD_BINDING_MAX) : 0;
        for (int i = 0; i < np && c < CIO_PAD_BINDING_MAX; i++) list_p[c++] = pads[i];
        pads_put(m, l, action, list_p, c);
    }
    return 1;
}

extern "C" void cio_input_map_face_spec(const CioInputMap *m, int layout, char out[5]) {
    static const char letter[CIO_PAD_COUNT] = {0, 's', 'e', 'w', 'n'};
    static const int face[4] = {CIO_B_A, CIO_B_B, CIO_B_X, CIO_B_Y};
    for (int i = 0; i < 4; i++) {
        uint8_t p[CIO_PAD_BINDING_MAX];
        int n = cio_input_map_pads_of(m, face[i], layout, p, CIO_PAD_BINDING_MAX);
        out[i] = '?';
        for (int k = n - 1; k >= 0; k--)   // the first face button in the list
            if (letter[p[k]]) out[i] = letter[p[k]];
    }
    out[4] = 0;
}

extern "C" void cio_input_map_face_keys(const char spec[5], int nintendo_labels, char out[5]) {
    const char *labels = nintendo_labels ? "BAYX" : "ABXY";   // printed at s, e, w, n
    static const char sewn[] = "sewn";
    for (int i = 0; i < 4; i++) {
        const char *at = spec[i] ? strchr(sewn, spec[i]) : NULL;
        out[i] = at ? labels[at - sewn] : '?';
    }
    out[4] = 0;
}

extern "C" int cio_input_map_set_key(CioInputMap *m, int action, int slot, int key) {
    uint8_t list[CIO_BINDING_MAX];
    int n = cio_input_map_keys_of(m, action, list, CIO_BINDING_MAX), lost = -1;
    if (key != CIO_KEY_NONE) {
        for (int i = 0; i < m->nkeys; i++)
            if (m->keys[i].key == key && m->keys[i].action != action) lost = m->keys[i].action;
        if (lost >= 0) {
            uint8_t other[CIO_BINDING_MAX];
            int c = 0;
            for (int i = 0; i < m->nkeys; i++)
                if (m->keys[i].action == lost && m->keys[i].key != key) other[c++] = m->keys[i].key;
            keys_put(m, lost, other, c);
        }
        int w = 0;   // the key once in this action's list too
        for (int i = 0; i < n; i++)
            if (list[i] != key) list[w++] = list[i];
        n = w;
        if (slot < n) list[slot] = (uint8_t)key;
        else if (n < CIO_BINDING_MAX) list[n++] = (uint8_t)key;
    } else if (slot < n) {
        memmove(list + slot, list + slot + 1, (size_t)(n - slot - 1));
        n--;
    }
    keys_put(m, action, list, n);
    return lost;
}

// The same bindings in any order (the menu appends; a line lists them its own way).
static int same_set(const uint8_t *a, int na, const uint8_t *b, int nb) {
    if (na != nb) return 0;
    for (int i = 0; i < na; i++) {
        int ca = 0, cb = 0;
        for (int j = 0; j < na; j++) ca += a[j] == a[i], cb += b[j] == a[i];
        if (ca != cb) return 0;
    }
    return 1;
}

static int pads_at_defaults(const CioInputMap *m, const CioInputMap *defs, int layout) {
    for (int a = 0; a < CIO_B_SL_LEFT; a++) {
        uint8_t p[CIO_PAD_BINDING_MAX], dp[CIO_PAD_BINDING_MAX];
        int np = cio_input_map_pads_of(m, a, layout, p, CIO_PAD_BINDING_MAX);
        if (!same_set(p, np, dp, cio_input_map_pads_of(defs, a, layout, dp, CIO_PAD_BINDING_MAX))) return 0;
    }
    return 1;
}

extern "C" int cio_input_map_set_pad(CioInputMap *m, const CioInputMap *defs, int action, int layout, int pad) {
    uint8_t mine[CIO_PAD_BINDING_MAX];
    int n = cio_input_map_pads_of(m, action, layout, mine, CIO_PAD_BINDING_MAX), other = -1;
    if (pad != CIO_PAD_NONE)
        for (int i = 0; i < m->npads[layout]; i++)
            if (m->pads[layout][i].pad == pad && m->pads[layout][i].action != action) other = m->pads[layout][i].action;
    if (other >= 0) {   // the other action gives up pad and takes this action's old button
        uint8_t list[CIO_PAD_BINDING_MAX];
        int c = 0;
        for (int i = 0; i < m->npads[layout]; i++)
            if (m->pads[layout][i].action == other && m->pads[layout][i].pad != pad) list[c++] = m->pads[layout][i].pad;
        if (n && mine[0] != pad && c < CIO_PAD_BINDING_MAX) list[c++] = mine[0];
        pads_put(m, layout, other, list, c);
    }
    uint8_t p = (uint8_t)pad;
    pads_put(m, layout, action, &p, pad != CIO_PAD_NONE);
    if (pads_at_defaults(m, defs, layout)) {   // put back as it was: the layout setting moves the face buttons again
        memcpy(m->pads, defs->pads, sizeof m->pads);
        memcpy(m->npads, defs->npads, sizeof m->npads);
        return other;
    }
    int pin[6] = {CIO_B_A, CIO_B_B, CIO_B_X, CIO_B_Y, action, other}, npin = other >= 0 ? 6 : 5;
    for (int i = 0; i < npin; i++) {
        uint8_t list[CIO_PAD_BINDING_MAX];
        int c = cio_input_map_pads_of(m, pin[i], layout, list, CIO_PAD_BINDING_MAX);
        for (int l = 0; l < CIO_PAD_LAYOUT_COUNT; l++)
            if (l != layout) pads_put(m, l, pin[i], list, c);
    }
    return other;
}

extern "C" void cio_input_map_line(const CioInputMap *m, const CioInputMap *defs, int action, char *out, size_t n) {
    uint8_t k[CIO_BINDING_MAX], dk[CIO_BINDING_MAX];
    int nk = cio_input_map_keys_of(m, action, k, CIO_BINDING_MAX);
    int key_def = same_set(k, nk, dk, cio_input_map_keys_of(defs, action, dk, CIO_BINDING_MAX));
    int pad_def = 1;
    for (int l = 0; l < CIO_PAD_LAYOUT_COUNT; l++) {
        uint8_t p[CIO_PAD_BINDING_MAX], dp[CIO_PAD_BINDING_MAX];
        int np = cio_input_map_pads_of(m, action, l, p, CIO_PAD_BINDING_MAX);
        pad_def &= same_set(p, np, dp, cio_input_map_pads_of(defs, action, l, dp, CIO_PAD_BINDING_MAX));
    }
    if (!n) return;
    out[0] = 0;
    if (key_def && pad_def) return;
    size_t len = 0;
    auto put = [&](const char *a, const char *b) {
        len += (size_t)snprintf(out + len, len < n ? n - len : 0, "%s%s", a, b);
    };
    if (key_def) put("key:", "default");
    else
        for (int i = 0; i < nk; i++) put(len ? ", key:" : "key:", key_names[k[i]]);
    if (pad_def && action < CIO_B_SL_LEFT) put(len ? ", pad:" : "pad:", "default");
    else if (!pad_def) {
        uint8_t p[CIO_PAD_BINDING_MAX];
        int np = cio_input_map_pads_of(m, action, CIO_PAD_LAYOUT_NINTENDO, p, CIO_PAD_BINDING_MAX);
        for (int i = 0; i < np; i++) put(len ? ", pad:" : "pad:", pad_names[p[i]]);
    }
    if (!len) put("none", "");
}

extern "C" int cio_input_pad_layout_pick(const char *setting, int east_labelled_a) {
    if (setting && (!strcasecmp(setting, "nintendo") || !strcasecmp(setting, "xbox_prompts"))) return CIO_PAD_LAYOUT_NINTENDO;
    if (setting && !strcasecmp(setting, "xbox")) return CIO_PAD_LAYOUT_XBOX;
    return east_labelled_a ? CIO_PAD_LAYOUT_NINTENDO : CIO_PAD_LAYOUT_XBOX;
}

extern "C" uint64_t cio_input_map_pad_buttons(const CioInputMap *m, const uint8_t down[CIO_PAD_COUNT], int layout) {
    const CioPadBinding *t = m->pads[layout];
    uint64_t b = 0;
    for (int i = 0; i < m->npads[layout]; i++)
        if (down[t[i].pad]) b |= 1ull << t[i].action;
    return b;
}

extern "C" uint64_t cio_input_map_key_buttons(const CioInputMap *m, const uint8_t down[CIO_KEY_COUNT]) {
    uint64_t b = 0;
    for (int i = 0; i < m->nkeys; i++)
        if (m->keys[i].action < CIO_B_SL_LEFT && down[m->keys[i].key]) b |= 1ull << m->keys[i].action;
    return b;
}

extern "C" void cio_input_map_key_stick(const CioInputMap *m, const uint8_t down[CIO_KEY_COUNT], int stick, int32_t out[2]) {
    int first = stick ? CIO_B_SR_LEFT : CIO_B_SL_LEFT, dir[4] = {0, 0, 0, 0};   // left, up, right, down
    for (int i = 0; i < m->nkeys; i++) {
        int a = m->keys[i].action - first;
        if (a >= 0 && a < 4 && down[m->keys[i].key]) dir[a] = 1;
    }
    int dx = dir[2] - dir[0], dy = dir[1] - dir[3];
    int32_t mag = dx && dy ? DIAGONAL : STICK_MAX;
    out[0] = dx * mag;
    out[1] = dy * mag;
}

extern "C" void cio_input_mouse_stick(int32_t dx, int32_t dy, double dt_s, float sens, int32_t out[2]) {
    out[0] = out[1] = 0;
    if (!(dt_s > 0) || !(sens > 0)) return;
    double k = STICK_MAX * (double)sens / (MOUSE_FULL_CPS * dt_s);
    double x = dx * k, y = -dy * k, len = sqrt(x * x + y * y);
    if (len > STICK_MAX) x *= STICK_MAX / len, y *= STICK_MAX / len;
    out[0] = (int32_t)lrint(x);
    out[1] = (int32_t)lrint(y);
}

extern "C" void cio_input_pad_stick(int32_t x, int32_t y, float dead, int32_t out[2]) {
    double fx = x / (double)STICK_MAX, fy = y / (double)STICK_MAX, m = sqrt(fx * fx + fy * fy);
    out[0] = out[1] = 0;
    if (m <= dead) return;
    double k = ((m > 1 ? 1 : m) - dead) / (1 - dead) / m;   // past the edge (a square gate's corner) the length is 1
    out[0] = (int32_t)lrint(fmax(-1, fmin(1, fx * k)) * STICK_MAX);
    out[1] = (int32_t)lrint(fmax(-1, fmin(1, fy * k)) * STICK_MAX);
}

extern "C" uint16_t cio_rumble_motor(float a, float curve, float strength) {
    if (!(a > 0) || !(strength > 0)) return 0;
    float v = powf(a > 1 ? 1 : a, curve) * strength * 65535.0f + 0.5f;
    return v >= 65535.0f ? 65535 : (uint16_t)v;
}

// ---- gates

// Once-per-hold latch for the menu and overlay chords; a partial release does not leak the other button.
static int chord(int *held, uint64_t *buttons, uint64_t combo) {
    uint64_t raw = *buttons & combo;
    int edge = 0;
    if (*held) *held = raw != 0;
    else if (raw == combo) *held = 1, edge = 1;
    if (*held) *buttons &= ~combo;
    return edge;
}

extern "C" int cio_gate_menu(int *held, int menu_open, uint64_t *buttons, int32_t sticks[4]) {
    int edge = chord(held, buttons, 1ull << CIO_B_MINUS | 1ull << CIO_B_PLUS);
    if (menu_open) {
        *buttons = 0;
        sticks[0] = sticks[1] = sticks[2] = sticks[3] = 0;
    }
    return edge;
}

extern "C" int cio_gate_overlay(int *held, uint64_t *buttons) {
    return chord(held, buttons, 1ull << CIO_B_STICK_L | 1ull << CIO_B_STICK_R);
}

extern "C" int cio_gate_hold(CioHoldGate *gate, uint32_t device, uint64_t now_ns, uint64_t *buttons) {
    const uint64_t combo = 1ull << CIO_B_MINUS | 1ull << CIO_B_PLUS;
    uint64_t raw = *buttons & combo;
    if (device != gate->device) {
        // A hold cannot continue across selection changes or reconnects; buttons already down on the newly selected
        // device are not a fresh shortcut.
        *gate = CioHoldGate{};
        gate->device = device;
        gate->consumed = gate->fired = raw == combo;
    }
    int edge = 0;
    if (!device || !raw) {
        gate->timing = gate->consumed = gate->fired = 0;
    } else if (raw == combo) {
        gate->consumed = 1;
        if (!gate->fired) {
            if (!gate->timing || now_ns < gate->since_ns) gate->since_ns = now_ns, gate->timing = 1;
            else if (now_ns - gate->since_ns >= 500000000ull) gate->fired = 1, edge = 1;
        }
    } else {
        gate->timing = 0;   // an interrupted hold must start a new continuous half-second
    }
    if (gate->consumed) *buttons &= ~combo;
    return edge;
}

extern "C" int cio_gate_background(int *latch, int background, int held) {
    if (background) {
        *latch = 1;
        return 1;
    }
    if (*latch && held) return 1;
    *latch = 0;
    return 0;
}

static int pad_list_has(const CioPadDevice *devices, int count, uint32_t id) {
    for (int i = 0; i < count; i++)
        if (devices[i].id == id) return 1;
    return 0;
}

extern "C" uint32_t cio_pad_choose(CioPadSelection *s, const CioPadDevice *devices, int count, const char *preferred,
                                   uint32_t current) {
    if (!preferred) preferred = "";
    if (count > 16) count = 16;
    uint32_t wanted = 0;
    if (!s->initialized || s->force || strcmp(preferred, s->preferred)) {
        // The initial inventory is a baseline, not a batch of new connections. An explicit choice wins over
        // simultaneous arrivals and cancels a pending automatic takeover.
        for (int i = 0; i < count; i++)
            if (!strcmp(devices[i].key, preferred)) wanted = devices[i].id;
        s->automatic = !wanted;
        if (!wanted && count) wanted = devices[0].id;
        s->pending = wanted != current ? wanted : 0;
        cio::copy_str(s->preferred, sizeof s->preferred, preferred);
        s->force = 0;
    } else {
        if (s->pending == current || !pad_list_has(devices, count, s->pending)) s->pending = 0;
        for (int i = 0; i < count; i++) {
            int known = 0;
            for (int j = 0; j < s->count; j++) known |= devices[i].id == s->ids[j];
            if (!known && (!(s->keep && pad_list_has(devices, count, current)) || !strcmp(devices[i].key, preferred))) {
                s->pending = devices[i].id;   // several arrivals in one poll: the last enumerated wins
                s->automatic = 1;
            }
        }
        if (s->pending) wanted = s->pending;
        else if (pad_list_has(devices, count, current)) wanted = current;
        else {
            if (count) wanted = devices[0].id;
            s->automatic = 1;
        }
    }
    for (int i = 0; i < count; i++) s->ids[i] = devices[i].id;
    s->count = count;
    s->initialized = 1;
    return wanted;
}

static_assert(sizeof key_names / sizeof *key_names == CIO_KEY_COUNT, "a name for every key id");
static_assert(sizeof pad_names / sizeof *pad_names == CIO_PAD_COUNT, "a name for every pad id");
