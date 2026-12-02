// SPDX-License-Identifier: GPL-3.0-or-later
// core/settings.c's row model over core/cfg.c: which rows the window shows and how (groups, names, kinds, choices),
// the game's rows over the library's, rows fixed by the environment or --set, what Play keeps in the player's store
// (only changes), and when the window is skipped (tests, no window, --no-launcher, unticked). io/ui is a stand-in.
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>

#include "cfg.c"
#include "settings.c"
#include "t.h"

// The environment, on Windows too (no setenv there; an empty _putenv_s value removes the variable)
static void t_setenv(const char *k, const char *v) {
#ifdef _WIN32
    _putenv_s(k, v);
#else
    setenv(k, v, 1);
#endif
}
static void t_unsetenv(const char *k) {
#ifdef _WIN32
    _putenv_s(k, "");
#else
    unsetenv(k);
#endif
}

static const HosSetting game_settings[] = {
    {.key = "MOUSE_CAMERA", .def = "3", .label = "Look with the mouse", .group = "Controls"},
    {.key = "GAME_SPEED", .def = "normal", .values = "slow|normal|fast", .group = "Game", .label = "Speed",
     .choices = "slow=Slow|normal=Normal|fast=Fast", .level = HOS_SETTING_ADVANCED},
    {.key = "GAME_SECRET", .def = "0", .values = "0|1"},                        // no name: not shown
    {.key = "OPERATION_MODE", .level = HOS_SETTING_HIDDEN},                     // the game hides a library row
};
const HosGame hos_game = {.name = "Test", .settings = game_settings, .setting_count = 4};
const char rt_game_display[] = "1.0.0", rt_port_version[] = "test";

void rt_log(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vprintf(fmt, ap);
    va_end(ap);
    putchar('\n');
}
void rt_fatal(const char *fmt, ...) {
    (void)fmt;
    abort();
}
const char *hos_title(void) { return "Test"; }
const uint8_t *hos_icon(int *w, int *h) { *w = *h = 0; return NULL; }
static int modifier;
int cio_ui_launch_modifier(void) { return modifier; }
int cio_ui_settings_run(CioUiSettings *s) { (void)s; return CIO_UI_UNAVAILABLE; }

static CioUiRow *row(CioUiRow *rows, int n, const char *key) {
    for (int i = 0; i < n; i++)
        if (!strcmp(rows[i].key, key)) return &rows[i];
    return NULL;
}

int main(void) {
    char dir[512], store[600];
    const char *tmp = getenv("TMPDIR");
    snprintf(dir, sizeof dir, "%s/t_hos_settings_%d", tmp && *tmp ? tmp : "/tmp", (int)plat_process_id());
    snprintf(store, sizeof store, "%s/settings.ini", dir);
    cfg_store_open(store);
    t_setenv("CRADLEKIT_TEST_LANG", "ja");

    static CioUiRow rows[CFG_ROWS_MAX];
    int n = settings_rows(rows, CFG_ROWS_MAX);
    T_CHECK(n > 5);
    CioUiRow *r = row(rows, n, "WINDOW_MODE");
    T_CHECK(r && r->kind == CIO_UI_CHOICE && r->option_count == 2 && !strcmp(r->group, "Display") && !r->advanced);
    T_CHECK(r && !strcmp(r->options[1].value, "fullscreen") && !strcmp(r->options[1].label, "Full screen"));
    T_CHECK(r && !strcmp(r->value, "window") && !strcmp(r->def, "window") && !r->fixed);
    T_CHECK((r = row(rows, n, "WINDOW_SIZE")) && r->kind == CIO_UI_SIZE && !strcmp(r->value, "1280x720"));
    T_CHECK((r = row(rows, n, "MUTE_BACKGROUND")) && r->kind == CIO_UI_TOGGLE && !strcmp(r->group, "Audio"));
    // the game's name and default for a library row; its range from the library
    T_CHECK((r = row(rows, n, "MOUSE_CAMERA")) && r->kind == CIO_UI_RANGE && r->lo == 0 && r->hi == 10);
    T_CHECK(r && !strcmp(r->label, "Look with the mouse") && !strcmp(r->value, "3") && !strcmp(r->def, "3"));
    // the game's own row, under Advanced, its names for its values
    T_CHECK((r = row(rows, n, "GAME_SPEED")) && r->advanced && r->kind == CIO_UI_CHOICE && r->option_count == 3);
    T_CHECK(r && !strcmp(r->options[2].label, "Fast") && !strcmp(r->value, "normal"));
    // not shown: developer switches, rows without a name, rows the game hides, rows of another OS or generation
    T_CHECK(!row(rows, n, "TRACE") && !row(rows, n, "GAME_SECRET") && !row(rows, n, "OPERATION_MODE"));
    T_CHECK(!row(rows, n, "GRAPHICS_SCALE") && !row(rows, n, "LAUNCHER"));
#if defined(__APPLE__)
    T_CHECK((r = row(rows, n, "METAL_HUD")) && !strcmp(r->group, "Performance"));
    T_CHECK(!row(rows, n, "CONSOLE"));
#else
    T_CHECK(!row(rows, n, "METAL_HUD"));
#endif
    // fixed by the environment: greyed, with the variable's name
    T_CHECK((r = row(rows, n, "LANG")) && r->fixed && strstr(r->fixed, "CRADLEKIT_TEST_LANG") && !strcmp(r->value, "ja"));

    // Play keeps only what changed; a fixed row is left alone
    snprintf(row(rows, n, "WINDOW_MODE")->value, CIO_UI_VALUE_MAX, "fullscreen");
    snprintf(row(rows, n, "GAME_SPEED")->value, CIO_UI_VALUE_MAX, "fast");
    snprintf(row(rows, n, "LANG")->value, CIO_UI_VALUE_MAX, "fr");
    T_CHECK(settings_keep(rows, n));
    T_CHECK(!strcmp(cfg_store_get("WINDOW_MODE"), "fullscreen") && !strcmp(cfg_store_get("GAME_SPEED"), "fast"));
    T_CHECK(!cfg_store_get("LANG") && !cfg_store_get("WINDOW_SIZE") && !cfg_store_get("MOUSE_CAMERA"));
    // the next build of the rows shows the kept values; Reset (the defaults) forgets them
    n = settings_rows(rows, CFG_ROWS_MAX);
    T_CHECK(!strcmp(row(rows, n, "WINDOW_MODE")->value, "fullscreen") && !strcmp(row(rows, n, "WINDOW_MODE")->def, "window"));
    for (int i = 0; i < n; i++)
        if (!rows[i].fixed) snprintf(rows[i].value, CIO_UI_VALUE_MAX, "%s", rows[i].def);
    T_CHECK(settings_keep(rows, n));
    T_CHECK(!cfg_store_get("WINDOW_MODE") && !cfg_store_get("GAME_SPEED"));
    t_unsetenv("CRADLEKIT_TEST_LANG");
    // --set fixes a row too
    cfg_set("WINDOW_SIZE", "1600x900");
    n = settings_rows(rows, CFG_ROWS_MAX);
    T_CHECK((r = row(rows, n, "WINDOW_SIZE")) && r->fixed && strstr(r->fixed, "--set"));

    // when the window shows
    T_CHECK(settings_window_wanted(0, 0, 0, 1) == 1);    // LAUNCHER defaults to 1
    T_CHECK(settings_window_wanted(1, 0, 30, 1) == 0);   // --seconds: a test
    T_CHECK(settings_window_wanted(1, 0, 0, 0) == 0);    // no window
    T_CHECK(settings_window_wanted(0, 1, 0, 1) == 0);    // --no-launcher
    t_setenv("CRADLEKIT_TEST_INPUT_SCRIPT", "route.txt");
    T_CHECK(settings_window_wanted(1, 0, 0, 1) == 0);    // a scripted run: a test
    t_unsetenv("CRADLEKIT_TEST_INPUT_SCRIPT");
    T_CHECK(cfg_store_put("LAUNCHER", "0"));             // unticked
    T_CHECK(settings_window_wanted(0, 0, 0, 1) == 0 && settings_window_wanted(1, 0, 0, 1) == 1);
    modifier = 1;                                        // the launch key held
    T_CHECK(settings_window_wanted(0, 0, 0, 1) == 1);
    // without a display the window is unavailable and the game starts, nothing kept
    T_CHECK(settings_window() == 1 && !cfg_store_get("WINDOW_MODE"));

    plat_file_delete(store);
    return T_DONE();
}
