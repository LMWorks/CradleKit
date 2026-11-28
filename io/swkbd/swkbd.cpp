// SPDX-License-Identifier: GPL-3.0-or-later (this file as a whole; the MIT terms of its source are kept below)
// nn::swkbd::ShowKeyboard (cio_swkbd.h). Adapted from MacNativeGames games/totk/runtime/swkbd_host.c @ b75be8cf (MIT,
// Copyright (c) 2026 MacNativeGames contributors): the ShowKeyboardArg offsets, the UTF-8/UTF-16 conversions, the
// disabled-key filter and the result codes; through DKB Recomp runtime/swkbd.c @ 465a0f1 and Orbitals
// runtime/sdk/swkbd/swkbd.c @ c7036a4, which differ only in the work buffer's offset (now data: arg_work_offset).
//
// On the Switch the call starts the keyboard library applet, which takes the screen until the player confirms or
// cancels. Here the front end runs on the guest thread that called (the call blocks, as on the Switch); the runtime
// gives the thread's virtual core up meanwhile (CioSwkbdConfig.blocking). The text starts as the game's initial text,
// else the default name, so a controller can confirm it. While the front end is open, and after it closes until
// everything is released, the game reads no input.
#include <stdio.h>
#include <string.h>

#include "core/cio_internal.h"
#include "cradleio/cio_input.h"
#include "cradleio/cio_swkbd.h"

// KeyboardConfig fields read from the SDK setters (MNG) and checked against the SDK by the runtimes' service probes;
// the fields below +0x3d8 are the same in every SDK the runtimes met.
enum {
    KB_TYPE = 0x00, KB_OK_TEXT = 0x04, KB_DISABLED = 0x1c, KB_HEADER = 0x24, KB_SUB = 0xa6, KB_GUIDE = 0x1a8,
    KB_MAX_LEN = 0x3ac, KB_MIN_LEN = 0x3b0, KB_PASSWORD = 0x3b4, KB_UTF8 = 0x3bd, KB_INIT_OFF = 0x3c0, KB_INIT_LEN = 0x3c4,
    KB_TYPE_NUMPAD = 1,
};

static uint32_t rd32(const uint8_t *p) { uint32_t v; memcpy(&v, p, 4); return v; }
static uint64_t rd64(const uint8_t *p) { uint64_t v; memcpy(&v, p, 8); return v; }
static size_t u16_len(const uint16_t *s, size_t max) { size_t n = 0; while (n < max && s[n]) n++; return n; }

// UTF-16 (n units) -> NUL-terminated UTF-8 in cap bytes, cut at a character boundary. Returns the bytes written.
extern "C" size_t cio_swkbd_utf16_to_utf8(const uint16_t *s, size_t n, char *out, size_t cap) {
    size_t o = 0;
    if (!cap) return 0;
    for (size_t i = 0; i < n; i++) {
        uint32_t c = s[i];
        if (c >= 0xd800 && c < 0xdc00 && i + 1 < n && s[i + 1] >= 0xdc00 && s[i + 1] < 0xe000)
            c = 0x10000 + ((c - 0xd800) << 10) + (s[++i] - 0xdc00);
        else if (c >= 0xd800 && c < 0xe000) c = 0xfffd;
        char b[4];
        size_t k;
        if (c < 0x80) { b[0] = (char)c; k = 1; }
        else if (c < 0x800) { b[0] = (char)(0xc0 | c >> 6); b[1] = (char)(0x80 | (c & 0x3f)); k = 2; }
        else if (c < 0x10000) { b[0] = (char)(0xe0 | c >> 12); b[1] = (char)(0x80 | ((c >> 6) & 0x3f)); b[2] = (char)(0x80 | (c & 0x3f)); k = 3; }
        else { b[0] = (char)(0xf0 | c >> 18); b[1] = (char)(0x80 | ((c >> 12) & 0x3f)); b[2] = (char)(0x80 | ((c >> 6) & 0x3f)); b[3] = (char)(0x80 | (c & 0x3f)); k = 4; }
        if (o + k + 1 > cap) break;
        memcpy(out + o, b, k);
        o += k;
    }
    out[o] = 0;
    return o;
}

// UTF-8 -> UTF-16, at most cap units (a character that does not fit whole is dropped); bad bytes become U+FFFD.
extern "C" size_t cio_swkbd_utf8_to_utf16(const char *s, uint16_t *out, size_t cap) {
    const unsigned char *p = (const unsigned char *)s;
    size_t n = 0;
    while (*p) {
        uint32_t c;
        int k;
        if (*p < 0x80) { c = *p; k = 0; }
        else if ((*p & 0xe0) == 0xc0) { c = *p & 0x1f; k = 1; }
        else if ((*p & 0xf0) == 0xe0) { c = *p & 0x0f; k = 2; }
        else if ((*p & 0xf8) == 0xf0) { c = *p & 0x07; k = 3; }
        else { c = 0xfffd; k = 0; }
        p++;
        for (int i = 0; i < k; i++, p++) {
            if ((*p & 0xc0) != 0x80) { c = 0xfffd; break; }
            c = c << 6 | (*p & 0x3f);
        }
        if (c > 0x10ffff || (c >= 0xd800 && c < 0xe000)) c = 0xfffd;
        if (c >= 0x10000) {
            if (n + 2 > cap) break;
            out[n++] = (uint16_t)(0xd800 + ((c - 0x10000) >> 10));
            out[n++] = (uint16_t)(0xdc00 + ((c - 0x10000) & 0x3ff));
        } else {
            if (n + 1 > cap) break;
            out[n++] = (uint16_t)c;
        }
    }
    return n;
}

// Whether the applet would let this character through (single UTF-16 units; pairs are always allowed). Disabled-key
// bits as the applet's: 1 space, 2 '@', 3 '%', 4 '/', 5 '\', 6 digits.
extern "C" int cio_swkbd_allowed(uint16_t c, uint32_t disabled, int digits_only) {
    int digit = c >= '0' && c <= '9';
    if (digits_only && !digit) return 0;
    if (c < 0x20 || c == 0x7f) return 0;
    if ((disabled & 1u << 1 && c == ' ') || (disabled & 1u << 2 && c == '@') || (disabled & 1u << 3 && c == '%')) return 0;
    if ((disabled & 1u << 4 && c == '/') || (disabled & 1u << 5 && c == '\\') || (disabled & 1u << 6 && digit)) return 0;
    return 1;
}

// Drop disallowed characters and keep at most max units without splitting a surrogate pair.
extern "C" size_t cio_swkbd_clean(uint16_t *t, size_t n, size_t max, uint32_t disabled, int digits_only) {
    size_t o = 0;
    for (size_t i = 0; i < n; i++) {
        int pair = t[i] >= 0xd800 && t[i] < 0xdc00 && i + 1 < n;
        size_t k = pair ? 2 : 1;
        if (!pair && !cio_swkbd_allowed(t[i], disabled, digits_only)) continue;
        if (o + k > max) break;
        t[o++] = t[i];
        if (pair) t[o++] = t[++i];
    }
    return o;
}

extern "C" void cio_swkbd_request(const uint8_t *arg, uint32_t work_offset, const char *default_name, CioSwkbdRequest *r) {
    memset(r, 0, sizeof *r);
    int32_t max_len = (int32_t)rd32(arg + KB_MAX_LEN), min_len = (int32_t)rd32(arg + KB_MIN_LEN);
    r->max_len = max_len <= 0 || max_len > CIO_SWKBD_LIMIT ? CIO_SWKBD_LIMIT : max_len;
    r->min_len = min_len < 0 ? 0 : min_len > r->max_len ? r->max_len : min_len;
    r->password = rd32(arg + KB_PASSWORD) != 0;
    r->numeric = rd32(arg + KB_TYPE) == KB_TYPE_NUMPAD;
    r->disabled = rd32(arg + KB_DISABLED);
    static const struct { int off; size_t max; } texts[] = {{KB_HEADER, 0x40}, {KB_GUIDE, 0x100}, {KB_SUB, 0x80}};
    for (size_t i = 0; i < 3 && !r->prompt[0]; i++) {
        const uint16_t *t = (const uint16_t *)(arg + texts[i].off);
        size_t n = u16_len(t, texts[i].max);
        memcpy(r->prompt, t, n * 2);
        r->prompt[n] = 0;
    }
    uint64_t work = rd64(arg + work_offset), work_size = rd64(arg + work_offset + 8);
    int32_t init_off = (int32_t)rd32(arg + KB_INIT_OFF), init_len = (int32_t)rd32(arg + KB_INIT_LEN);
    size_t n = 0;
    if (init_len > 0 && work && init_off >= 0 && (uint64_t)init_off + (uint64_t)init_len * 2 <= work_size) {
        const uint16_t *t = (const uint16_t *)(uintptr_t)(work + (uint64_t)init_off);
        n = u16_len(t, (size_t)(init_len > CIO_SWKBD_LIMIT ? CIO_SWKBD_LIMIT : init_len));
        memcpy(r->initial, t, n * 2);
        r->game_initial = n > 0;
    }
    if (!n && default_name) n = cio_swkbd_utf8_to_utf16(default_name, r->initial, CIO_SWKBD_LIMIT);
    n = cio_swkbd_clean(r->initial, n, (size_t)r->max_len, r->disabled, r->numeric);
    r->initial[n] = 0;
}


namespace cio::swkbd {
int native_front_end(const CioSwkbdConfig &c, const CioSwkbdRequest *req, uint16_t *out, size_t cap, size_t *n);
}

namespace {
CioSwkbdConfig g_cfg;
char g_texts[7][256];
PlatMutex g_one = PLAT_MUTEX_INIT;   // one keyboard at a time (the applet is modal too)

int initial_front_end(const CioSwkbdRequest *req, uint16_t *out, size_t cap, size_t *n) {
    size_t k = 0;
    while (k < cap && req->initial[k]) k++;
    memcpy(out, req->initial, k * 2);
    *n = k;
    if (k) cio::log("swkbd: no text entry on this host: the %s text is taken", req->game_initial ? "game's" : "default");
    else cio::log("swkbd: no text entry on this host and no starting text: cancelled");
    return k > 0;
}
}  // namespace

extern "C" void cio_swkbd_configure(const CioSwkbdConfig *c) {
    g_cfg = *c;
    const char **t[7] = {&g_cfg.answer, &g_cfg.default_name, &g_cfg.title, &g_cfg.prompt, &g_cfg.pad_hint, &g_cfg.ok, &g_cfg.cancel};
    for (int i = 0; i < 7; i++)
        if (*t[i]) cio::copy_str(g_texts[i], sizeof g_texts[i], *t[i]), *t[i] = g_texts[i];
    if (!g_cfg.arg_work_offset) g_cfg.arg_work_offset = 0x518;
}

extern "C" uint32_t cio_swkbd_show(const uint8_t *arg, const uint64_t str[2], const char *caller) {
    static CioSwkbdRequest req;
    static uint16_t u[CIO_SWKBD_LIMIT * 2 + 1];
    if (!arg || !str) cio::fatal("nn::swkbd::ShowKeyboard from %s: null argument", caller ? caller : "?");
    int utf8 = arg[KB_UTF8] != 0;
    size_t n = 0;
    int confirmed;
    const char *forced = g_cfg.answer;
    if (g_cfg.blocking) g_cfg.blocking(g_cfg.user, 1);
    plat_mutex_lock(&g_one);
    cio_swkbd_request(arg, g_cfg.arg_work_offset ? g_cfg.arg_work_offset : 0x518, g_cfg.default_name, &req);
    if (forced && *forced) {
        confirmed = strcmp(forced, "<cancel>") != 0;
        if (!strcmp(forced, "<initial>")) n = u16_len(req.initial, CIO_SWKBD_LIMIT), memcpy(u, req.initial, n * 2);
        else if (confirmed) n = cio_swkbd_utf8_to_utf16(forced, u, CIO_SWKBD_LIMIT * 2);
    } else {
        cio_input_block(1);
        int fe = g_cfg.front_end;
        if (fe == CIO_SWKBD_CUSTOM && g_cfg.custom) confirmed = g_cfg.custom(g_cfg.user, &req, u, CIO_SWKBD_LIMIT * 2, &n);
#ifdef _WIN32
        else if (fe != CIO_SWKBD_INITIAL) confirmed = cio::swkbd::native_front_end(g_cfg, &req, u, CIO_SWKBD_LIMIT * 2, &n);
#endif
        else confirmed = initial_front_end(&req, u, CIO_SWKBD_LIMIT * 2, &n);
        cio_input_block(0);
    }
    n = confirmed ? cio_swkbd_clean(u, n, (size_t)req.max_len, req.disabled, req.numeric) : 0;
    if (confirmed && (int)n < req.min_len) confirmed = 0, n = 0;
    uint64_t buf = str[0], size = str[1];
    if (buf && size) {
        if (utf8) cio_swkbd_utf16_to_utf8(u, n, (char *)(uintptr_t)buf, size);
        else {
            size_t units = size / 2;   // one kept for the terminator
            if (units) {
                if (n > units - 1) {
                    n = units - 1;
                    if (n && u[n - 1] >= 0xd800 && u[n - 1] < 0xdc00) n--;
                }
                memcpy((void *)(uintptr_t)buf, u, n * 2);
                ((uint16_t *)(uintptr_t)buf)[n] = 0;
            }
        }
    }
    static char prompt[0x101 * 3 + 1], shown[CIO_SWKBD_LIMIT * 3 + 1];
    cio_swkbd_utf16_to_utf8(req.prompt, u16_len(req.prompt, 0x100), prompt, sizeof prompt);
    cio_swkbd_utf16_to_utf8(u, n, shown, sizeof shown);
    if (req.password) snprintf(shown, sizeof shown, "(password, %zu units, not logged)", n);
    cio::log("swkbd: from %s: \"%s\" (%d-%d units, disabled keys %#x, %s out, %s start)%s -> %s%s%s", caller ? caller : "?",
             prompt, req.min_len, req.max_len, req.disabled, utf8 ? "UTF-8" : "UTF-16", req.game_initial ? "game" : "default",
             forced && *forced ? " [forced answer]" : "", confirmed ? "\"" : "cancelled", confirmed ? shown : "",
             confirmed ? "\"" : "");
    plat_mutex_unlock(&g_one);
    if (g_cfg.blocking) g_cfg.blocking(g_cfg.user, 0);
    return confirmed ? 0 : CIO_SWKBD_CANCELED;
}
