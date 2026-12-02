// SPDX-License-Identifier: GPL-3.0-or-later
// Small user interface pieces of the host (io/ui/): image decoding (PNG and JPEG: the game's icon) and the settings
// window shown before the game (Dear ImGui on SDL_Renderer, in its own window, Windows, Linux and macOS). The window
// knows nothing of the application's settings: it is handed rows (what each is called, its choices, its value, whether
// it may be changed) and gives back the values the player picked; the application decides what to keep. The PS5 has no
// window: cio_ui_settings_run returns CIO_UI_UNAVAILABLE there.
#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ---- images
// A PNG or JPEG file's pixels as RGBA8 rows (w x h), NULL when it is neither or broken. Free with cio_image_free.
uint8_t *cio_image_decode(const void *data, size_t n, int *w, int *h);
void cio_image_free(uint8_t *rgba);
// Raw deflate (no zlib header) into out: the bytes written, -1 when the data is broken or does not fit.
int cio_inflate_raw(const void *in, size_t n, void *out, size_t cap);

// ---- the settings window
enum {
    CIO_UI_CHOICE,    // one of options (a list)
    CIO_UI_TOGGLE,    // "0" or "1" (a check box)
    CIO_UI_RANGE,     // an integer in [lo, hi] (a slider)
    CIO_UI_TEXT,      // free text
    CIO_UI_SIZE,      // "WxH": a list of common window sizes, and the current one
    CIO_UI_DISPLAY,   // "0" the system's choice, "1".. a monitor by its position in SDL's list (its name shown)
};
typedef struct { const char *value, *label; } CioUiOption;

#define CIO_UI_VALUE_MAX 128
typedef struct {
    const char *key;                  // the application's name for it (the test script's set KEY=VALUE)
    const char *label;                // its name in the window
    const char *group;                // the heading it goes under ("Display"); rows of a group stay together
    const char *note;                 // one line shown when the pointer rests on the row; NULL none
    int kind;                         // CIO_UI_*
    int advanced;                     // under "Advanced settings" (folded) instead of the first part
    const CioUiOption *options;       // CHOICE: the values and their names
    int option_count;
    int lo, hi;                       // RANGE
    const char *fixed;                // not NULL: why the player cannot change it (shown greyed, this as the reason)
    const char *def;                  // the value "Reset to defaults" gives
    char value[CIO_UI_VALUE_MAX];     // in: the value now; out: the value the player left
} CioUiRow;

enum { CIO_UI_UNAVAILABLE = -1, CIO_UI_QUIT = 0, CIO_UI_PLAY = 1 };

typedef struct {
    const char *title;                // the game's name: the window's title and the heading
    const char *subtitle;             // a line under it (version); NULL none
    const uint8_t *icon_rgba;         // the game's icon, RGBA8 (window icon and the heading); NULL none
    int icon_w, icon_h;
    CioUiRow *rows;
    int row_count;
    int advanced_open;                // in/out: "Advanced settings" unfolded
    int show_at_launch;               // in/out: the "Show this window at launch" box
    const char *show_at_launch_fixed; // not NULL: the box is greyed, this the reason
    // Tests: commands run one per frame from the third frame, ';'-separated: "shot PATH" (the window's pixels as a
    // BMP), "set KEY=VALUE", "advanced 0|1", "reset", "play", "quit". NULL: none.
    const char *test;
} CioUiSettings;

// Shows the window and runs it on the calling thread (macOS: the main thread) until the player picks Play (CIO_UI_PLAY)
// or Quit or closes it (CIO_UI_QUIT). Video is up while it runs and down again after it (the game's window comes later
// through cio_window). CIO_UI_UNAVAILABLE without a display (PS5, no video device); nothing changed then.
int cio_ui_settings_run(CioUiSettings *s);

// The key that asks for the settings window at launch is held now: Option on macOS, Shift on Windows; 0 elsewhere.
int cio_ui_launch_modifier(void);

#ifdef __cplusplus
}
#endif
