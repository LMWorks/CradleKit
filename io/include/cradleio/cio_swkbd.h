// SPDX-License-Identifier: GPL-3.0-or-later
// The software keyboard (io/swkbd/): nn::swkbd::ShowKeyboard's request read from the game's ShowKeyboardArg, a front
// end that takes the text, and the answer written back as the applet writes it. The call blocks on the guest thread
// that made it, as on the Switch; the game's input is blocked meanwhile (cio_input_block). Front ends: the starting
// text taken at once (SDL hosts and the PS5 until an overlay or sceImeDialog exists), a native dialog on Windows (an
// edit box that keeps the IME), or the application's own (an overlay).
#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum { CIO_SWKBD_LIMIT = 500 };   // the applet's longest text
enum { CIO_SWKBD_CANCELED = 0x29f };

typedef struct {
    uint16_t prompt[0x101];                 // header, else guide, else sub text (UTF-16, NUL-terminated; may be empty)
    uint16_t initial[CIO_SWKBD_LIMIT + 1];  // starting text (the game's, else the default name)
    int game_initial;                       // the starting text is the game's
    int max_len, min_len, password, numeric;
    uint32_t disabled;                      // the applet's disabled-key bits: 1 space, 2 '@', 3 '%', 4 '/', 5 '\', 6 digits
} CioSwkbdRequest;

// A front end: 1 with the text in out (n units), 0 when cancelled.
typedef int (*CioSwkbdFrontEnd)(void *user, const CioSwkbdRequest *req, uint16_t *out, size_t cap, size_t *n);
enum { CIO_SWKBD_INITIAL = 0, CIO_SWKBD_NATIVE = 1, CIO_SWKBD_CUSTOM = 2 };

typedef struct {
    // The work buffer's {pointer, size} offset in ShowKeyboardArg: KeyboardConfig's size, 0x4d0 in older SDKs, 0x518
    // since SDK 19.3 / 20.5 (a text-check callback at +0x4c8).
    uint32_t arg_work_offset;
    int front_end;              // CIO_SWKBD_* [NATIVE on Windows, else INITIAL]
    CioSwkbdFrontEnd custom;    // with CIO_SWKBD_CUSTOM
    void *user;
    const char *answer;         // answer without a front end (probes, scripts): text, "<cancel>", "<initial>"; NULL none
    int test;                   // the native dialog presses OK (1) or Cancel (-1) at its first tick
    // The texts (UTF-8), from the game's catalog: the default name when the game gives no starting text, and the
    // native dialog's title, prompt, controller hint and buttons.
    const char *default_name, *title, *prompt, *pad_hint, *ok, *cancel;
    void (*blocking)(void *user, int begin);   // around the wait: the runtime gives the guest thread's core up
} CioSwkbdConfig;
void cio_swkbd_configure(const CioSwkbdConfig *c);

// ShowKeyboard(String *out, const ShowKeyboardArg &arg): arg is the argument's bytes, out the String {buffer, byte
// size}, both host pointers (guest address == host address). caller: for the log (the runtime's description of the
// return address), may be NULL. Returns 0 (confirmed) or CIO_SWKBD_CANCELED.
uint32_t cio_swkbd_show(const uint8_t *arg, const uint64_t out[2], const char *caller);

// Pure helpers.
void cio_swkbd_request(const uint8_t *arg, uint32_t work_offset, const char *default_name, CioSwkbdRequest *r);
size_t cio_swkbd_utf16_to_utf8(const uint16_t *s, size_t n, char *out, size_t cap);
size_t cio_swkbd_utf8_to_utf16(const char *s, uint16_t *out, size_t cap);
int cio_swkbd_allowed(uint16_t c, uint32_t disabled, int digits_only);
size_t cio_swkbd_clean(uint16_t *t, size_t n, size_t max, uint32_t disabled, int digits_only);

#ifdef __cplusplus
}
#endif
