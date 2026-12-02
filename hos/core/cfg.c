// SPDX-License-Identifier: GPL-3.0-or-later
// Settings (cfg.h). The file's format: "key = value" lines, '#' or ';' at the start of a line begins a comment,
// [sections] only group. A key is a setting name, with or without the environment prefix, any case. A value is the
// rest of the line, trimmed, optionally in double quotes; an empty value counts as unset. The environment wins over
// the file, the file over the row defaults. Readers take no lock: an entry is complete before n_entries counts it, and
// value pointers are swapped atomically. From DKB Recomp runtime/cfg.c @ 465a0f1 (which came from TotK Recomp, MIT).
#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cfg.h"
#include "cradlehos/hos.h"
#include "host.h"
#include "platform.h"

#define CFG_MAX_KEYS 512
enum { RESTART, LIVE };

typedef struct { char *key, *value; } CfgEntry;   // key upper-case, without the prefix
static CfgEntry entries[CFG_MAX_KEYS];
static int n_entries;
static unsigned version;
static PlatMutex set_lock = PLAT_MUTEX_INIT;

// The settings the library reads with a fixed default. Keys read only through cfg_get (a value or nothing) need no
// row.
static const CfgMeta metas[] = {
    {"CONSOLE", "1", "0|1", RESTART},                 // keep the console window of a game run
    {"TIMER_1MS", "1", "0|1", RESTART},               // 1 ms timer resolution for timed guest waits
    {"METAL_HUD", "0", "0|1", RESTART},               // macOS: Apple's Metal performance HUD (frame rate, times) on the window
    {"ASSUME_FOCUS", "1", "0|1", LIVE},               // the game keeps running when the window loses the focus
    {"LANG", "", NULL, RESTART},                      // the system language the game reads (default: the host's)
    {"OPERATION_MODE", "docked", "docked|handheld", RESTART},
    {"ASYNC_PREEMPT", "1", "0|1|2", RESTART},         // kernel.c: asynchronous preemption of a core holder
    {"FREE_CORES", "0", "0|1", RESTART},              // kernel.c: no virtual cores (experiments)
    {"STALL_DUMP", "5", "0..3600", RESTART},          // kernel.c: seconds a core may be held before the stall dump
    {"SPIN", "1", "0|1", RESTART},                    // kernel.c: spin-wait gate
    {"HEAP_LAZY", "1", "0|1", RESTART},               // memory.c: heap pages committed on first touch
    {"FRZ_LAZY", "1", "0|1", RESTART},                // memory.c: freeze idle 2 MiB regions with lazy holes
    {"MOUSE_CAMERA", "0", "0..10", RESTART},          // services/ov_hid.c: the mouse turns the camera (right stick) at this
                                                      // sensitivity and the window captures the cursor; 0 off
    {"TRACE", "", NULL, RESTART},                     // svc,host,ipc,fs,gfx,perf,sched,audio,present,codec,all
    // nvn/
    {"CALL_REF", "1", "0|1", RESTART},                // CallCommands of a recording without deferred records records a call
    {"LOD_GUARD", "1", "0|1", RESTART},               // a texture LOD change waits for the GPU that still reads it
    {"NVN2_MODE_TRACE", "0", "0|1", RESTART},         // NVN 2 command buffer mode changes, logged
    {"NVN2_MODE_TRACE_START_MS", "0", "0..600000", RESTART},
    {"NVN2_MODE_TRACE_DURATION_MS", "0", "0..600000", RESTART},
    // services/
    {"GRAPHICS_SCALE", "0", "0..2", RESTART},         // nn::oe::GetCurrentGraphicsScale (Switch 2): 0 the whole GPU, 1-2 less
};

static const char *prefix(void) { return plat_config.env_prefix ? plat_config.env_prefix : ""; }

static char *trim(char *s) {
    while (*s == ' ' || *s == '\t') s++;
    char *e = s + strlen(s);
    while (e > s && (e[-1] == ' ' || e[-1] == '\t' || e[-1] == '\r')) *--e = 0;
    return s;
}

// The upper-case key without the prefix, in place.
static char *norm_key(char *key) {
    for (char *p = key; *p; p++) *p = (char)toupper((unsigned char)*p);
    size_t n = strlen(prefix());
    return n && !strncasecmp(key, prefix(), n) ? key + n : key;
}

static void add(char *key, const char *value) {
    key = norm_key(key);
    if (!*key || !*value) return;   // "key =" leaves the setting at its default
    for (int i = 0; i < n_entries; i++)
        if (!strcmp(entries[i].key, key)) {   // a repeated key: the later one wins (the old string is kept)
            __atomic_store_n(&entries[i].value, strdup(value), __ATOMIC_RELEASE);
            return;
        }
    if (n_entries == CFG_MAX_KEYS) return;
    entries[n_entries] = (CfgEntry){strdup(key), strdup(value)};
    __atomic_store_n(&n_entries, n_entries + 1, __ATOMIC_RELEASE);
}

static void load(const char *path) {
    uint64_t size = 0;
    uint8_t *data = plat_file_read(path, &size);
    if (!data) return;
    char *p = (char *)data;
    if (size >= 3 && !memcmp(p, "\xEF\xBB\xBF", 3)) p += 3;   // editors add a BOM
    int keys = 0;
    for (int line = 1; *p; line++) {
        char *eol = strchr(p, '\n');
        if (eol) *eol = 0;
        char *s = trim(p), *eq = strchr(s, '=');
        if (*s && *s != '#' && *s != ';' && *s != '[') {
            if (!eq) rt_log("cfg: %s line %d: no '=' in '%s'", path, line, s);
            else {
                *eq = 0;
                char *v = trim(eq + 1);
                size_t vl = strlen(v);
                if (vl >= 2 && v[0] == '"' && v[vl - 1] == '"') v[vl - 1] = 0, v++;
                add(trim(s), v);
                keys++;
            }
        }
        if (!eol) break;
        p = eol + 1;
    }
    free(data);
    rt_log("cfg: %s: %d keys", path, keys);
}

void cfg_init(void) {
    static int done;
    if (done++) return;
    char path[PLAT_PATH_MAX * 3];
    int n = plat_exe_path(path, sizeof path);
    char *cut = n ? plat_last_sep(path) : NULL;
    if (!cut) return;
    char name[256];
    if (hos_game.settings_file) snprintf(name, sizeof name, "%s", hos_game.settings_file);
    else snprintf(name, sizeof name, "%s.ini", plat_config.exe_name ? plat_config.exe_name : "hos");
    if ((size_t)(cut - path) + strlen(name) + 2 > sizeof path) return;
    snprintf(cut + 1, sizeof path - (size_t)(cut + 1 - path), "%s", name);
    load(path);
}

static const char *env_of(const char *key) {
    char var[128];
    snprintf(var, sizeof var, "%s%s", prefix(), key);
    return getenv(var);
}

const char *cfg_get(const char *name) {
    const char *e = env_of(name);
    if (e) return e;
    int n = __atomic_load_n(&n_entries, __ATOMIC_ACQUIRE);
    for (int i = 0; i < n; i++)
        if (!strcasecmp(entries[i].key, name)) return __atomic_load_n(&entries[i].value, __ATOMIC_ACQUIRE);
    return NULL;
}

int cfg_from_env(const char *name) { return env_of(name) != NULL; }
int cfg_is_set(const char *name) { return cfg_get(name) != NULL; }
unsigned cfg_version(void) { return __atomic_load_n(&version, __ATOMIC_ACQUIRE); }

void cfg_set(const char *name, const char *value) {
    char key[96];
    snprintf(key, sizeof key, "%s", name);
    plat_mutex_lock(&set_lock);
    add(key, value ? value : "");
    __atomic_add_fetch(&version, 1, __ATOMIC_ACQ_REL);
    plat_mutex_unlock(&set_lock);
}

int cfg_set_arg(const char *arg) {
    const char *eq = arg ? strchr(arg, '=') : NULL;
    if (!eq || eq == arg || eq - arg >= 96) return 0;
    char key[96];
    memcpy(key, arg, (size_t)(eq - arg));
    key[eq - arg] = 0;
    cfg_set(key, eq + 1);
    return 1;
}

const CfgMeta *cfg_meta(const char *key) {
    for (size_t i = 0; i < sizeof metas / sizeof *metas; i++)
        if (!strcasecmp(metas[i].key, key)) return &metas[i];
    return NULL;
}

const char *cfg_value(const char *name) {
    const char *e = cfg_get(name);
    if (e && *e) return e;
    const CfgMeta *m = cfg_meta(name);
    if (!m) rt_fatal("cfg: %s has no row in the settings table", name);
    return m->def;
}

int cfg_bool(const char *name) { return strcmp(cfg_value(name), "0") != 0; }
int cfg_int(const char *name) { return atoi(cfg_value(name)); }
double cfg_double(const char *name) { return strtod(cfg_value(name), NULL); }

// A switch read once per call (def when unset): 0 off, 1 on (anything but "0").
int rt_knob(const char *name, const char *def) {
    const char *e = cfg_get(name);
    if (!e || !*e) e = def;
    return strcmp(e, "0") != 0;
}
