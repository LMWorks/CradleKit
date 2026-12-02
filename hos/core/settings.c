// SPDX-License-Identifier: GPL-3.0-or-later
// The settings window before the game (settings.h): its rows made from cfg.c's table, the names and groups below and
// the game's HosGame.settings over them; what the player changed goes into the player's store (cfg_store_put), and
// nothing else. The window itself is io/ui's (cio_ui.h).
//
// When it shows: a game run (no probe mode) with a window, unless the run is a test (--seconds, INPUT_SCRIPT), the
// command line says --no-launcher, or LAUNCHER=0 (the window's "Show this window at launch", unticked) and the launch
// key is not held (Option on macOS, Shift on Windows) and --launcher is not given. As nxnative's Mac settings window
// (docs/settings.md).
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cfg.h"
#include "cradlehos/hos.h"
#include "host.h"
#include "ov.h"
#include "platform.h"
#include "settings.h"
#include "cradleio/cio_ui.h"

enum { OS_MAC = 1, OS_WIN = 2, OS_LINUX = 4, OS_DESKTOP = 7 };
#if defined(__APPLE__)
#define OS_THIS OS_MAC
#elif defined(_WIN32)
#define OS_THIS OS_WIN
#else
#define OS_THIS OS_LINUX
#endif

// The library's rows as the window shows them. A key not listed (or listed HIDDEN) is not shown: the developer
// switches (TRACE, the kernel's and NVN's knobs) stay in the environment and the files.
typedef struct {
    const char *key, *group, *label, *note, *choices;
    int level, kind, os;   // HOS_SETTING_*, CIO_UI_* (-1: from the values), OS_*
} LibRow;
static const LibRow lib_rows[] = {
    {"WINDOW_MODE", "Display", "Display mode", "F11 switches while the game runs; the choice is kept.",
     "window=Window|fullscreen=Full screen", HOS_SETTING_BASIC, CIO_UI_CHOICE, OS_DESKTOP},
    {"WINDOW_SIZE", "Display", "Window size", "The window's size in windowed mode; resizing the window by hand keeps the new size.",
     NULL, HOS_SETTING_BASIC, CIO_UI_SIZE, OS_DESKTOP},
    {"WINDOW_DISPLAY", "Display", "Monitor", "The monitor the window opens on.", NULL, HOS_SETTING_BASIC, CIO_UI_DISPLAY, OS_DESKTOP},
    {"LANG", "Game", "Language", "The system language the game is told. Automatic follows this computer's.",
     "=Automatic|en-US=English (US)|en-GB=English (UK)|ja=Japanese|fr=French|fr-CA=French (Canada)|de=German|it=Italian|"
     "es=Spanish|es-419=Spanish (Latin America)|nl=Dutch|pt=Portuguese|pt-BR=Portuguese (Brazil)|ru=Russian|ko=Korean|"
     "zh-Hans=Chinese (Simplified)|zh-Hant=Chinese (Traditional)|pl=Polish|th=Thai",
     HOS_SETTING_BASIC, CIO_UI_CHOICE, OS_DESKTOP},
    {"OPERATION_MODE", "Game", "Console mode", "Docked plays as on a TV, handheld as on the console's own screen.",
     "docked=TV (docked)|handheld=Handheld", HOS_SETTING_BASIC, CIO_UI_CHOICE, OS_DESKTOP},
    {"MOUSE_CAMERA", "Controls", "Mouse camera", "The mouse turns the camera at this sensitivity and the window captures "
     "the cursor (Esc releases it, a click captures it again). 0 is off: the cursor moves freely.",
     NULL, HOS_SETTING_BASIC, CIO_UI_RANGE, OS_DESKTOP},
    {"PAD_BACKGROUND", "Controls", "Controllers in the background", "Controllers keep playing while another window is in front.",
     NULL, HOS_SETTING_BASIC, CIO_UI_TOGGLE, OS_DESKTOP},
    {"MUTE_BACKGROUND", "Audio", "Mute in the background", "No sound while another window is in front.", NULL,
     HOS_SETTING_BASIC, CIO_UI_TOGGLE, OS_DESKTOP},
    {"FPS_LIMIT", "Performance", "Frame rate limit", "The game's own timing is kept; this caps how often a picture is shown.",
     "30=30|60=60|120=120|display=The display's refresh rate|unlimited=Unlimited", HOS_SETTING_BASIC, CIO_UI_CHOICE, OS_DESKTOP},
    {"METAL_HUD", "Performance", "Metal performance HUD", "Apple's overlay with the frame rate and frame times.", NULL,
     HOS_SETTING_BASIC, CIO_UI_TOGGLE, OS_MAC},
    {"ASSUME_FOCUS", "Game", "In the background", "Pausing tells the game it lost the focus, as a Switch does; some "
     "games do not come back from it cleanly.", "1=Keep running|0=Pause (the game's own handling)",
     HOS_SETTING_ADVANCED, CIO_UI_CHOICE, OS_DESKTOP},
    {"GRAPHICS_SCALE", "Performance", "Graphics scale tier", "What the game is told of the GPU it may use (Switch 2); 0 "
     "the whole GPU.", NULL, HOS_SETTING_ADVANCED, CIO_UI_RANGE, OS_DESKTOP},
    {"CONSOLE", "Debugging", "Keep the console window", "The text window the game's log goes to.", NULL,
     HOS_SETTING_ADVANCED, CIO_UI_TOGGLE, OS_WIN},
};

static const LibRow *lib_row(const char *key) {
    for (size_t i = 0; i < sizeof lib_rows / sizeof *lib_rows; i++)
        if (!strcasecmp(lib_rows[i].key, key)) return &lib_rows[i];
    return NULL;
}

static const HosSetting *game_row(const char *key) {
    for (int i = 0; i < hos_game.setting_count; i++)
        if (!strcasecmp(hos_game.settings[i].key, key)) return &hos_game.settings[i];
    return NULL;
}

// "v=Label|v2=Label2" (or "a|b": the values are their own names) into options from a pool. The pool lives for the
// process (the rows are built once or twice).
static int parse_choices(const char *spec, CioUiOption *out, int max) {
    int n = 0;
    for (const char *p = spec; p && n < max;) {
        size_t len = strcspn(p, "|");
        char *item = malloc(len + 1);
        if (!item) break;
        memcpy(item, p, len);
        item[len] = 0;
        char *eq = strchr(item, '=');
        if (eq) *eq = 0, out[n] = (CioUiOption){item, eq + 1};
        else out[n] = (CioUiOption){item, item};
        n++;
        if (!p[len]) break;
        p += len + 1;
    }
    return n;
}

static int is_range(const char *values, int *lo, int *hi) {
    const char *dots = values ? strstr(values, "..") : NULL;
    if (!dots || strchr(values, '|')) return 0;
    char *end;
    long a = strtol(values, &end, 10);
    if (end != dots) return 0;
    long b = strtol(dots + 2, &end, 10);
    if (*end) return 0;
    *lo = (int)a, *hi = (int)b;
    return 1;
}

#define MAX_OPTIONS 32

int settings_rows(CioUiRow *out, int max) {
    const CfgMeta *metas;
    int nm = cfg_metas(&metas), n = 0;
    static char fixed_why[CFG_ROWS_MAX][96];
    // library rows in the order of lib_rows (the window's order), then the game's own in theirs
    const char *order[CFG_ROWS_MAX];
    int no = 0;
    for (size_t i = 0; i < sizeof lib_rows / sizeof *lib_rows && no < CFG_ROWS_MAX; i++) order[no++] = lib_rows[i].key;
    for (int i = 0; i < hos_game.setting_count && no < CFG_ROWS_MAX; i++)
        if (!lib_row(hos_game.settings[i].key)) order[no++] = hos_game.settings[i].key;
    for (int k = 0; k < no && n < max && n < CFG_ROWS_MAX; k++) {
        const char *key = order[k];
        const CfgMeta *m = NULL;
        for (int i = 0; i < nm; i++)
            if (!strcasecmp(metas[i].key, key)) m = &metas[i];
        const LibRow *l = lib_row(key);
        const HosSetting *g = game_row(key);
        if (!m || (l && !(l->os & OS_THIS))) continue;
        int level = g && g->level ? g->level : l ? l->level : HOS_SETTING_HIDDEN;
        const char *label = g && g->label ? g->label : l ? l->label : NULL;
        if (level == HOS_SETTING_HIDDEN || !label) continue;
        if (!strcasecmp(key, "GRAPHICS_SCALE") && hos_game.generation != HOS_SWITCH2) continue;
        CioUiRow *r = &out[n];
        memset(r, 0, sizeof *r);
        r->key = m->key, r->label = label;
        r->group = g && g->group ? g->group : l ? l->group : "Game";
        r->note = g && g->note ? g->note : l ? l->note : NULL;
        r->advanced = level == HOS_SETTING_ADVANCED;
        const char *choices = g && g->choices ? g->choices : l ? l->choices : NULL;
        int kind = l && !(g && (g->choices || g->values)) ? l->kind : -1;
        if (kind < 0) {
            if (choices) kind = CIO_UI_CHOICE;
            else if (m->values && !strcmp(m->values, "0|1")) kind = CIO_UI_TOGGLE;
            else if (is_range(m->values, &r->lo, &r->hi)) kind = CIO_UI_RANGE;
            else if (m->values) kind = CIO_UI_CHOICE, choices = m->values;
            else kind = CIO_UI_TEXT;
        }
        r->kind = kind;
        if (kind == CIO_UI_RANGE && !r->hi) is_range(m->values, &r->lo, &r->hi);
        if (kind == CIO_UI_CHOICE) {
            CioUiOption *opts = calloc(MAX_OPTIONS, sizeof *opts);
            if (opts) r->option_count = parse_choices(choices ? choices : m->values, opts, MAX_OPTIONS);
            r->options = opts;
        }
        r->def = cfg_base(key);
        const char *v = cfg_get(key);
        snprintf(r->value, sizeof r->value, "%s", v && *v ? v : r->def);
        if (cfg_from_env(key))
            snprintf(fixed_why[n], sizeof fixed_why[n], "Set by the environment variable %s%s",
                     plat_config.env_prefix ? plat_config.env_prefix : "", m->key);
        else if (cfg_fixed(key)) snprintf(fixed_why[n], sizeof fixed_why[n], "Set on the command line (--set %s=...)", m->key);
        else fixed_why[n][0] = 0;
        r->fixed = fixed_why[n][0] ? fixed_why[n] : NULL;
        n++;
    }
    return n;
}

int settings_keep(const CioUiRow *rows, int n) {
    int ok = 1;
    for (int i = 0; i < n; i++)
        if (!rows[i].fixed) ok &= cfg_store_put(rows[i].key, rows[i].value);
    return ok;
}

int settings_window_wanted(int asked, int refused, double seconds, int window) {
    const char *script = cfg_get("INPUT_SCRIPT");
    if (seconds > 0 || (script && *script) || !window || refused) return 0;   // tests, no window, --no-launcher
    if (asked) return 1;                                                         // --launcher
    if (cfg_bool("LAUNCHER")) return 1;
    return cio_ui_launch_modifier();   // unticked: the launch key brings it back
}

int settings_window(void) {
    static CioUiRow rows[CFG_ROWS_MAX];
    int n = settings_rows(rows, CFG_ROWS_MAX);
    CioUiSettings s;
    memset(&s, 0, sizeof s);
    char sub[160];
    snprintf(sub, sizeof sub, "Version %s  ·  %s", rt_game_display, rt_port_version);
    s.title = hos_title(), s.subtitle = sub;
    s.icon_rgba = hos_icon(&s.icon_w, &s.icon_h);
    s.rows = rows, s.row_count = n;
    s.advanced_open = cfg_bool("LAUNCHER_ADVANCED");
    s.show_at_launch = cfg_bool("LAUNCHER");
    static char why[96];
    if (cfg_fixed("LAUNCHER")) {
        snprintf(why, sizeof why, "Set by %s", cfg_from_env("LAUNCHER") ? "the environment" : "the command line");
        s.show_at_launch_fixed = why;
    }
    s.test = cfg_get("LAUNCHER_TEST");
    int r = cio_ui_settings_run(&s);
    if (r == CIO_UI_UNAVAILABLE) return 1;
    settings_keep(rows, n);   // Play or Quit: what the player left is what the next start shows
    if (!s.show_at_launch_fixed) cfg_store_put("LAUNCHER", s.show_at_launch ? "1" : "0");
    cfg_store_put("LAUNCHER_ADVANCED", s.advanced_open ? "1" : "0");
    return r == CIO_UI_PLAY;
}
