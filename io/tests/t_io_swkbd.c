// SPDX-License-Identifier: GPL-3.0-or-later
// The software keyboard's core (cio_swkbd.h): the request read from a ShowKeyboardArg built by hand, forced answers,
// the starting-text front end, the applet's filters and limits, UTF-8 and UTF-16 answers, the conversions.
#include <string.h>

#include "cradleio/cio_swkbd.h"
#include "t.h"

static uint8_t arg[0x600];
static uint16_t work[64];

static void put16(int off, const char *ascii) {
    for (int i = 0; ascii[i]; i++) arg[off + 2 * i] = (uint8_t)ascii[i], arg[off + 2 * i + 1] = 0;
}
static void put32(int off, uint32_t v) { memcpy(arg + off, &v, 4); }

static void make_arg(int max_len, int min_len, uint32_t disabled, const char *initial, int utf8) {
    memset(arg, 0, sizeof arg);
    put32(0x3ac, (uint32_t)max_len);
    put32(0x3b0, (uint32_t)min_len);
    put32(0x1c, disabled);
    put16(0x24, "Name your horse");
    arg[0x3bd] = (uint8_t)utf8;
    uint64_t wp = (uint64_t)(uintptr_t)work, ws = sizeof work;
    memcpy(arg + 0x518, &wp, 8);
    memcpy(arg + 0x520, &ws, 8);
    memset(work, 0, sizeof work);
    if (initial) {
        int n = (int)strlen(initial);
        for (int i = 0; i < n; i++) work[4 + i] = (uint16_t)initial[i];
        put32(0x3c0, 8);   // byte offset in the work buffer
        put32(0x3c4, (uint32_t)n);
    }
}

static void configure(const char *answer, const char *def) {
    CioSwkbdConfig c;
    memset(&c, 0, sizeof c);
    c.arg_work_offset = 0x518, c.front_end = CIO_SWKBD_INITIAL, c.answer = answer, c.default_name = def;
    cio_swkbd_configure(&c);
}

static int eq16(const uint16_t *a, const char *ascii) {
    for (int i = 0;; i++) {
        if (a[i] != (uint16_t)(unsigned char)ascii[i]) return 0;
        if (!ascii[i]) return 1;
    }
}

int main(void) {
    uint16_t out16[32];
    char out8[64];
    uint64_t str16[2] = {(uint64_t)(uintptr_t)out16, sizeof out16}, str8[2] = {(uint64_t)(uintptr_t)out8, sizeof out8};

    // the request: limits, filter bits, the header as the prompt, the game's initial text from the work buffer
    CioSwkbdRequest r;
    make_arg(9, 0, 1u << 2, "Epona", 0);
    cio_swkbd_request(arg, 0x518, "Horse", &r);
    T_CHECK(r.max_len == 9 && r.min_len == 0 && r.disabled == 4 && r.game_initial && eq16(r.initial, "Epona") &&
            eq16(r.prompt, "Name your horse"));
    make_arg(0, 20, 0, NULL, 0);   // no limit: the applet's 500; min above max is clamped; the default name
    cio_swkbd_request(arg, 0x518, "Horse", &r);
    T_CHECK(r.max_len == 500 && r.min_len == 20 && !r.game_initial && eq16(r.initial, "Horse"));

    // forced answers: filtered ('@' disabled) and cut to the maximum
    make_arg(9, 0, 1u << 2, "Epona", 0);
    configure("Link@Hero!x", NULL);
    T_CHECK(cio_swkbd_show(arg, str16, "test") == 0 && eq16(out16, "LinkHero!"));
    configure("<cancel>", NULL);
    T_CHECK(cio_swkbd_show(arg, str16, "test") == CIO_SWKBD_CANCELED && out16[0] == 0);
    configure("<initial>", NULL);
    T_CHECK(cio_swkbd_show(arg, str16, "test") == 0 && eq16(out16, "Epona"));
    make_arg(9, 0, 0, NULL, 1);
    configure("Zo\xc3\xab", NULL);   // UTF-8 out
    T_CHECK(cio_swkbd_show(arg, str8, "test") == 0 && !strcmp(out8, "Zo\xc3\xab"));
    // the starting-text front end; too short for the minimum: cancelled
    configure(NULL, "Horse");
    make_arg(9, 0, 0, NULL, 0);
    T_CHECK(cio_swkbd_show(arg, str16, "test") == 0 && eq16(out16, "Horse"));
    make_arg(9, 6, 0, NULL, 0);
    T_CHECK(cio_swkbd_show(arg, str16, "test") == CIO_SWKBD_CANCELED);
    // a UTF-16 buffer too small: cut, terminated
    uint64_t small[2] = {(uint64_t)(uintptr_t)out16, 8};
    make_arg(9, 0, 0, "Epona", 0);
    configure("<initial>", NULL);
    T_CHECK(cio_swkbd_show(arg, small, "test") == 0 && eq16(out16, "Epo"));

    // filters and conversions
    T_CHECK(!cio_swkbd_allowed('1', 1u << 6, 0) && !cio_swkbd_allowed('a', 0, 1) && cio_swkbd_allowed('5', 0, 1));
    T_CHECK(!cio_swkbd_allowed(' ', 1u << 1, 0) && !cio_swkbd_allowed(0x7f, 0, 0) && cio_swkbd_allowed('/', 1u << 5, 0));
    uint16_t u[8];
    size_t n = cio_swkbd_utf8_to_utf16("a\xf0\x9f\x98\x80\xff", u, 8);   // a, U+1F600 as a pair, a bad byte
    T_CHECK(n == 4 && u[0] == 'a' && u[1] == 0xd83d && u[2] == 0xde00 && u[3] == 0xfffd);
    char back[16];
    T_CHECK(cio_swkbd_utf16_to_utf8(u, 3, back, sizeof back) == 5 && !strcmp(back, "a\xf0\x9f\x98\x80"));
    T_CHECK(cio_swkbd_utf16_to_utf8(u, 3, back, 4) == 1);   // a pair that does not fit whole is not split
    uint16_t pair[3] = {0xd83d, 0xde00, 'b'};
    T_CHECK(cio_swkbd_clean(pair, 3, 2, 0, 0) == 2);        // max 2 units keeps the pair, drops b
    return T_DONE();
}
