// SPDX-License-Identifier: GPL-3.0-or-later
// The settings window (cio_ui.h) on its own, with rows like a game's: x_ui_settings ["TEST COMMANDS"] [ICON.png|jpg].
// Opens a real window (never run by --run); the commands are CioUiSettings.test's ("shot /tmp/a.bmp;reset;play").
// Prints the result and every row's value afterwards.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cradleio/cio_ui.h"
#include "platform.h"

static const CioUiOption modes[] = {{"window", "Window"}, {"fullscreen", "Full screen"}};
static const CioUiOption langs[] = {{"", "Automatic"}, {"en-US", "English (US)"}, {"ja", "Japanese"}, {"fr", "French"}};
static const CioUiOption ops[] = {{"docked", "TV (docked)"}, {"handheld", "Handheld"}};
static const CioUiOption fps[] = {{"30", "30"}, {"60", "60"}, {"display", "The display's refresh rate"}};

int main(int argc, char **argv) {
    static CioUiRow rows[] = {
        {"WINDOW_MODE", "Display mode", "Display", "F11 switches while the game runs.", CIO_UI_CHOICE, 0, modes, 2},
        {"WINDOW_SIZE", "Window size", "Display", NULL, CIO_UI_SIZE},
        {"WINDOW_DISPLAY", "Monitor", "Display", NULL, CIO_UI_DISPLAY},
        {"LANG", "Language", "Game", NULL, CIO_UI_CHOICE, 0, langs, 4},
        {"OPERATION_MODE", "Console mode", "Game", NULL, CIO_UI_CHOICE, 0, ops, 2},
        {"MOUSE_CAMERA", "Mouse camera", "Controls", "0 is off.", CIO_UI_RANGE, 0, NULL, 0, 0, 10},
        {"MUTE_BACKGROUND", "Mute in the background", "Audio", NULL, CIO_UI_TOGGLE},
        {"FPS_LIMIT", "Frame rate limit", "Performance", NULL, CIO_UI_CHOICE, 0, fps, 3},
        {"METAL_HUD", "Metal performance HUD", "Performance", NULL, CIO_UI_TOGGLE},
        {"ASSUME_FOCUS", "In the background", "Game", NULL, CIO_UI_TOGGLE, 1},
    };
    const char *vals[] = {"window", "1280x720", "0", "ja", "docked", "0", "0", "60", "0", "1"};
    const char *defs[] = {"window", "1280x720", "0", "", "docked", "0", "0", "60", "0", "1"};
    int n = (int)(sizeof rows / sizeof *rows);
    for (int i = 0; i < n; i++) snprintf(rows[i].value, CIO_UI_VALUE_MAX, "%s", vals[i]), rows[i].def = defs[i];
    rows[3].fixed = "Set by the environment variable ORBITALS_LANG";
    CioUiSettings s;
    memset(&s, 0, sizeof s);
    s.title = "Orbitals", s.subtitle = "Version 1.0.0  ·  test", s.rows = rows, s.row_count = n, s.show_at_launch = 1;
    s.test = argc > 1 ? argv[1] : NULL;
    uint8_t *icon = NULL;
    if (argc > 2) {
        uint64_t sz = 0;
        uint8_t *f = plat_file_read(argv[2], &sz);
        if (f) icon = cio_image_decode(f, (size_t)sz, &s.icon_w, &s.icon_h), free(f);
        s.icon_rgba = icon;
    }
    int r = cio_ui_settings_run(&s);
    printf("result %d advanced %d show %d\n", r, s.advanced_open, s.show_at_launch);
    for (int i = 0; i < n; i++) printf("%s=%s\n", rows[i].key, rows[i].value);
    if (icon) cio_image_free(icon);
    return 0;
}
