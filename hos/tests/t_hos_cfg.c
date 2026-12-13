// SPDX-License-Identifier: GPL-3.0-or-later
// core/cfg.c: the layers (environment, --set, the player's store, the settings file, the rows), the game's rows over the
// library's, and the store's file: only what the player changed is written, and a value back at its default is
// forgotten. The test's own HosGame and plat_config (tests/test_config.c, prefix CRADLEKIT_TEST_).
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>

#include "cfg.c"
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
    {.key = "MOUSE_CAMERA", .def = "2"},                                     // a library row with the game's default
    {.key = "GAME_SPEED", .def = "1", .values = "1|2", .label = "Speed"},  // a row of the game's own
};
const HosGame hos_game = {.name = "Test", .settings = game_settings, .setting_count = 2};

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

static char *slurp(const char *path) {
    uint64_t n = 0;
    uint8_t *d = plat_file_read(path, &n);
    if (!d) return NULL;
    char *s = realloc(d, n + 1);
    s[n] = 0;
    return s;
}

int main(void) {
    char dir[512], store[600], ini[600];
    const char *tmp = getenv("TMPDIR");
    snprintf(dir, sizeof dir, "%s/t_hos_cfg_%d", tmp && *tmp ? tmp : "/tmp", (int)plat_process_id());
    snprintf(store, sizeof store, "%s/profile/settings.ini", dir);
    snprintf(ini, sizeof ini, "%s/game.ini", dir);
    plat_file_mkdir_p(dir);

    // rows: the game's default over the library's, the game's own key, untouched library rows
    T_CHECK(!strcmp(cfg_value("CORE_MANIFEST"), "1"));
    T_CHECK(!strcmp(cfg_meta("CORE_MANIFEST")->values, "0|1|programs"));
    T_CHECK(!strcmp(cfg_value("MOUSE_CAMERA"), "2"));
    T_CHECK(!strcmp(cfg_meta("MOUSE_CAMERA")->values, "0..10"));
    T_CHECK(cfg_meta("GAME_SPEED") && !strcmp(cfg_value("GAME_SPEED"), "1"));
    T_CHECK(!strcmp(cfg_value("OPERATION_MODE"), "docked"));
    const CfgMeta *all;
    int n = cfg_metas(&all);
    T_CHECK(n == (int)(sizeof metas / sizeof *metas) + 1);

    // the settings file (the layer below the store)
    static const char file_text[] = "; the packager's file\nLANG = fr\ncradlekit_test_operation_mode = handheld\n";
    T_CHECK(plat_file_write(ini, file_text, sizeof file_text - 1));
    T_CHECK(load(ini, L_FILE) == 2);
    T_CHECK(!strcmp(cfg_base("LANG"), "fr") && !strcmp(cfg_base("OPERATION_MODE"), "handheld"));
    T_CHECK(!strcmp(cfg_base("MOUSE_CAMERA"), "2"));

    // the store: a missing file is empty; a change is written, a value back at the base is forgotten
    cfg_store_open(store);
    T_CHECK(cfg_store_path() && !cfg_store_get("LANG"));
    unsigned v0 = cfg_version();
    T_CHECK(cfg_store_put("LANG", "ja"));
    T_CHECK(cfg_version() != v0);
    T_CHECK(!strcmp(cfg_get("LANG"), "ja") && !strcmp(cfg_store_get("LANG"), "ja"));
    T_CHECK(cfg_store_put("MOUSE_CAMERA", "2") && !cfg_store_get("MOUSE_CAMERA"));   // the default: not kept
    T_CHECK(cfg_store_put("operation_mode", "docked"));                              // below the file's value
    T_CHECK(!strcmp(cfg_value("OPERATION_MODE"), "docked"));
    char *text = slurp(store);
    T_CHECK(text && strstr(text, "LANG = ja\n") && strstr(text, "OPERATION_MODE = docked\n") && !strstr(text, "MOUSE"));
    free(text);
    T_CHECK(cfg_store_put("OPERATION_MODE", "handheld") && !cfg_store_get("OPERATION_MODE"));   // the file's: forgotten
    T_CHECK(cfg_store_put("LANG", NULL) && !cfg_store_get("LANG") && !strcmp(cfg_get("LANG"), "fr"));
    text = slurp(store);
    T_CHECK(text && !strstr(text, "LANG") && !strstr(text, "OPERATION_MODE"));
    free(text);

    // what the player stored comes back in the next run
    T_CHECK(cfg_store_put("GAME_SPEED", "2"));
    for (int i = 0; i < n_entries; i++) entries[i].v[L_STORE] = NULL;   // (the run ends: read the layer again)
    cfg_store_open(store);
    T_CHECK(cfg_store_get("GAME_SPEED") && !strcmp(cfg_value("GAME_SPEED"), "2"));

    // the environment and --set win, and fix the row
    T_CHECK(!cfg_fixed("GAME_SPEED"));
    cfg_set("GAME_SPEED", "1");
    T_CHECK(cfg_fixed("GAME_SPEED") && !strcmp(cfg_value("GAME_SPEED"), "1"));
    t_setenv("CRADLEKIT_TEST_LANG", "ko");
    T_CHECK(cfg_fixed("LANG") && cfg_from_env("LANG") && !strcmp(cfg_get("LANG"), "ko"));
    t_unsetenv("CRADLEKIT_TEST_LANG");

    plat_file_delete(store);
    plat_file_delete(ini);
    return T_DONE();
}
