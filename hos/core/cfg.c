// SPDX-License-Identifier: GPL-3.0-or-later
// Settings (cfg.h). The file's format: "key = value" lines, '#' or ';' at the start of a line begins a comment,
// [sections] only group. A key is a setting name, with or without the environment prefix, any case. A value is the
// rest of the line, trimmed, optionally in double quotes; an empty value counts as unset. Layers, the first that sets a
// key wins: the environment, --set and cfg_set (this run), the player's store (what the settings window changed, in
// the profile folder: cfg_store_open), the settings file next to the executable, the row defaults (the library's
// table below with the game's HosGame.settings over it). Readers take no lock: an entry is complete before n_entries
// counts it, and value pointers are swapped atomically (an old string is kept). From DKB Recomp runtime/cfg.c @
// 465a0f1 (which came from TotK Recomp, MIT).
#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cfg.h"
#include "cradlehos/hos.h"
#include "host.h"
#include "platform.h"

#define CFG_MAX_KEYS 512
#define CFG_MAX_METAS 256
enum { RESTART, LIVE };
enum { L_FILE, L_STORE, L_ARG, L_N };   // the layers below the environment, lowest first

typedef struct { char *key, *v[L_N]; } CfgEntry;   // key upper-case, without the prefix
static CfgEntry entries[CFG_MAX_KEYS];
static int n_entries;
static unsigned version;
static PlatMutex set_lock = PLAT_MUTEX_INIT;
static char store_path[PLAT_PATH_MAX * 3];

// The settings the library reads with a fixed default. Keys read only through cfg_get (a value or nothing) need no
// row.
static const CfgMeta metas[] = {
    {"NATIVE_SAMPLE", "0", "0|1", RESTART},          // Windows x64 native CPU sampling
    {"NATIVE_SAMPLE_PRESENT", "0", "0|1", RESTART},
    {"HOT_SAMPLE", "0", "0|1", RESTART},             // Windows x64 guest thread sampling
    {"HLE_LIBC", "1", "0|1", RESTART},              // fast paths at lifted SDK libc entries
    {"CONSOLE", "1", "0|1", RESTART},                 // keep the console window of a game run
    {"TIMER_1MS", "1", "0|1", RESTART},               // 1 ms timer resolution for timed guest waits
    {"METAL_HUD", "0", "0|1", RESTART},               // macOS: Apple's Metal performance HUD (frame rate, times) on the window
    {"ASSUME_FOCUS", "1", "0|1", LIVE},               // the game keeps running when the window loses the focus
    {"MUTE_BACKGROUND", "0", "0|1", LIVE},            // boot.c: silent while the window is out of focus
    {"PAD_BACKGROUND", "0", "0|1", RESTART},          // services/ov_hid.c: controllers count while another window
                                                      // is in front (0: ignored there, as nxnative does)
    {"WINDOW_SIZE", "1280x720", NULL, LIVE},          // boot.c: WxH, the windowed window's client area (macOS:
                                                      // points); a window resized by hand saves it
    {"WINDOW_MODE", "window", "window|fullscreen", LIVE},   // boot.c: F11 saves it
    {"WINDOW_DISPLAY", "0", "0..16", RESTART},        // boot.c: the monitor the window opens on, 0 the system's choice
    {"LANG", "", NULL, RESTART},                      // the system language the game reads (default: the host's)
    {"OPERATION_MODE", "docked", "docked|handheld", RESTART},
    {"ASYNC_PREEMPT", "1", "0|1|2", RESTART},         // kernel.c: asynchronous preemption of a core holder
    {"FREE_CORES", "0", "0|1", RESTART},              // kernel.c: no virtual cores (experiments)
    {"STALL_DUMP", "5", "0..3600", RESTART},          // kernel.c: seconds a core may be held before the stall dump
    {"SPIN", "1", "0|1", RESTART},                    // kernel.c: spin-wait gate
    {"WRITE_WATCH", "auto", "auto|soft|os", RESTART}, // auto: soft on Windows and Linux without uffd-wp; os on Linux 6.7+ and macOS
    {"MARK_BITMAP", "1", "0|1", RESTART},             // lifted stores test the GPU page bitmap
    {"HEAP_LAZY", "1", "0|1", RESTART},               // memory.c: heap pages committed on first touch
    {"FRZ_LAZY", "1", "0|1", RESTART},                // memory.c: freeze idle 2 MiB regions with lazy holes
    {"LAUNCHER", "1", "0|1", RESTART},                // settings.c: the settings window before the game
    {"LAUNCHER_ADVANCED", "0", "0|1", RESTART},       // settings.c: its Advanced part unfolded
    {"LAUNCHER_TEST", "", NULL, RESTART},             // settings.c: its test commands (cio_ui.h CioUiSettings.test)
    {"FPS_LIMIT", "60", NULL, LIVE},                  // nvn/present.c: 30..360, display or unlimited; held with a real-time
                                                      // frame step only, which the kit has none of
    {"MOUSE_CAMERA", "0", "0..10", RESTART},          // services/ov_hid.c: the mouse turns the camera (right stick) at this
                                                      // sensitivity and the window captures the cursor; 0 off
    {"TRACE", "", NULL, RESTART},                     // svc,host,ipc,fs,gfx,perf,sched,audio,present,codec,all
#ifdef __PROSPERO__
    {"PS5_FIRST_FLIP_TIMEOUT_S", "0", "0..4294967295", RESTART},   // hos_main to the first displayed flip; 0 disables
    {"PS5_EXIT_TIMEOUT_S", "0", "0..4294967295", RESTART},  // first capped flip or scripted exit to process exit
#endif
    // nvn/
    {"CORE_TRANSLATION_CACHE", "1", "0|1", RESTART},   // persistent SPIR-V and reflection
    {"CORE_TRANSLATION_PROFILE", "", NULL, RESTART},  // export the Vulkan target when set to a path
    {"CORE_MANIFEST", "1", "0|1|programs", RESTART},   // collect programs and optionally draw states
    {"CORE_PREBUILD", "1", "0|1|opening", RESTART},   // background manifest replay
    {"CORE_PREBUILD_UNTIL_S", "", NULL, RESTART},   // exclusive cutoff for opening prebuild
    {"CORE_SPAN_GAP_MB", "0", NULL, RESTART},        // max gap in MiB for OS write-watch spans
    {"CALL_REF", "1", "0|1", RESTART},                // CallCommands of a recording without deferred records records a call
    {"LOD_GUARD", "1", "0|1", RESTART},               // a texture LOD change waits for the GPU that still reads it
    {"NVN2_MODE_TRACE", "0", "0|1", RESTART},         // NVN 2 command buffer mode changes, logged
    {"NVN2_MODE_TRACE_START_MS", "0", "0..600000", RESTART},
    {"NVN2_MODE_TRACE_DURATION_MS", "0", "0..600000", RESTART},
    // services/
    {"AUDIO_PREFILL_MS", "20", "0..500", RESTART},    // services/audio.c: queued audio the output waits for after start or
                                                      // an underrun
    {"GRAPHICS_SCALE", "0", "0..2", RESTART},         // nn::oe::GetCurrentGraphicsScale (Switch 2): 0 the whole GPU, 1-2 less
};

// The library's rows with the game's (HosGame.settings) over them: a game row of a library key replaces its default
// and values where it gives them, a game row of a new key adds a row. Built once, on the first look (cfg_init, on the
// main thread before any other).
static CfgMeta merged[CFG_MAX_METAS];
static int n_merged = -1;

static const CfgMeta *metas_all(int *n) {
    if (n_merged < 0) {
        int k = 0;
        for (size_t i = 0; i < sizeof metas / sizeof *metas && k < CFG_MAX_METAS; i++) merged[k++] = metas[i];
        for (int g = 0; g < hos_game.setting_count; g++) {
            const HosSetting *s = &hos_game.settings[g];
            int at = -1;
            for (int i = 0; i < k; i++)
                if (!strcasecmp(merged[i].key, s->key)) at = i;
            if (at < 0) {
                if (k == CFG_MAX_METAS) continue;
                at = k++;
                merged[at] = (CfgMeta){s->key, "", NULL, s->live};
            }
            if (s->def) merged[at].def = s->def;
            if (s->values) merged[at].values = s->values;
        }
        n_merged = k;
    }
    *n = n_merged;
    return merged;
}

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

static CfgEntry *find(const char *key) {
    int n = __atomic_load_n(&n_entries, __ATOMIC_ACQUIRE);
    for (int i = 0; i < n; i++)
        if (!strcasecmp(entries[i].key, key)) return &entries[i];
    return NULL;
}

// Sets key's value in a layer; an empty value clears the layer's (the file's "key =" leaves the setting at its
// default). Writers hold set_lock or run before any reader thread.
static void add(int layer, char *key, const char *value) {
    key = norm_key(key);
    if (!*key) return;
    CfgEntry *e = find(key);
    if (!e) {
        if (!*value || n_entries == CFG_MAX_KEYS) return;
        entries[n_entries] = (CfgEntry){strdup(key), {NULL}};
        e = &entries[n_entries];
        __atomic_store_n(&e->v[layer], strdup(value), __ATOMIC_RELEASE);
        __atomic_store_n(&n_entries, n_entries + 1, __ATOMIC_RELEASE);
        return;
    }
    __atomic_store_n(&e->v[layer], *value ? strdup(value) : NULL, __ATOMIC_RELEASE);
}

static int load(const char *path, int layer) {
    uint64_t size = 0;
    uint8_t *data = plat_file_read(path, &size);
    if (!data) return -1;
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
                add(layer, trim(s), v);
                keys++;
            }
        }
        if (!eol) break;
        p = eol + 1;
    }
    free(data);
    return keys;
}

void cfg_init(void) {
    static int done;
    if (done++) return;
    int n;
    metas_all(&n);
    char path[PLAT_PATH_MAX * 3];
    int len = plat_exe_path(path, sizeof path);
    char *cut = len ? plat_last_sep(path) : NULL;
    if (!cut) return;
    char name[256];
    if (hos_game.settings_file) snprintf(name, sizeof name, "%s", hos_game.settings_file);
    else snprintf(name, sizeof name, "%s.ini", plat_config.exe_name ? plat_config.exe_name : "hos");
    if ((size_t)(cut - path) + strlen(name) + 2 > sizeof path) return;
    snprintf(cut + 1, sizeof path - (size_t)(cut + 1 - path), "%s", name);
    int keys = load(path, L_FILE);
    if (keys >= 0) rt_log("cfg: %s: %d keys", path, keys);
}

static const char *env_of(const char *key) {
    char var[128];
    snprintf(var, sizeof var, "%s%s", prefix(), key);
    return getenv(var);
}

static const char *layer_of(const char *name, int layer) {
    const CfgEntry *e = find(name);
    return e ? __atomic_load_n(&e->v[layer], __ATOMIC_ACQUIRE) : NULL;
}

const char *cfg_get(const char *name) {
    const char *e = env_of(name);
    if (e) return e;
    const CfgEntry *en = find(name);
    if (!en) return NULL;
    for (int l = L_N - 1; l >= 0; l--) {
        const char *v = __atomic_load_n(&en->v[l], __ATOMIC_ACQUIRE);
        if (v) return v;
    }
    return NULL;
}

int cfg_from_env(const char *name) { return env_of(name) != NULL; }
int cfg_is_set(const char *name) { return cfg_get(name) != NULL; }
int cfg_fixed(const char *name) { return env_of(name) != NULL || layer_of(name, L_ARG) != NULL; }
unsigned cfg_version(void) { return __atomic_load_n(&version, __ATOMIC_ACQUIRE); }

void cfg_set(const char *name, const char *value) {
    char key[96];
    snprintf(key, sizeof key, "%s", name);
    plat_mutex_lock(&set_lock);
    add(L_ARG, key, value ? value : "");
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
    int n;
    const CfgMeta *m = metas_all(&n);
    for (int i = 0; i < n; i++)
        if (!strcasecmp(m[i].key, key)) return &m[i];
    return NULL;
}

int cfg_metas(const CfgMeta **out) {
    int n;
    *out = metas_all(&n);
    return n;
}

const char *cfg_value(const char *name) {
    const char *e = cfg_get(name);
    if (e && *e) return e;
    const CfgMeta *m = cfg_meta(name);
    if (!m) rt_fatal("cfg: %s has no row in the settings table", name);
    return m->def;
}

const char *cfg_base(const char *name) {
    const char *f = layer_of(name, L_FILE);
    if (f) return f;
    const CfgMeta *m = cfg_meta(name);
    return m ? m->def : "";
}

// ---- the player's store
const char *cfg_store_path(void) { return store_path[0] ? store_path : NULL; }
const char *cfg_store_get(const char *name) { return layer_of(name, L_STORE); }

void cfg_store_open(const char *path) {
    snprintf(store_path, sizeof store_path, "%s", path);
    int keys = load(path, L_STORE);
    if (keys >= 0) rt_log("cfg: %s: %d keys the player changed", path, keys);
}

// The store's file: every key with a store value, in the order they were first seen. Under set_lock.
static int store_write(void) {
    if (!store_path[0]) return 0;
    size_t cap = 256, len = 0;
    for (int i = 0; i < n_entries; i++)
        if (entries[i].v[L_STORE]) cap += strlen(entries[i].key) + strlen(entries[i].v[L_STORE]) + 8;
    char *buf = malloc(cap);
    if (!buf) return 0;
    len += (size_t)snprintf(buf, cap, "# The settings the player changed (the settings window). The environment and --set win "
                                      "over these.\n");
    for (int i = 0; i < n_entries; i++)
        if (entries[i].v[L_STORE]) len += (size_t)snprintf(buf + len, cap - len, "%s = %s\n", entries[i].key, entries[i].v[L_STORE]);
    char dir[sizeof store_path];
    snprintf(dir, sizeof dir, "%s", store_path);
    char *cut = plat_last_sep(dir);
    if (cut) *cut = 0, plat_file_mkdir_p(dir);
    int ok = plat_file_write_atomic(store_path, buf, len);
    free(buf);
    if (!ok) rt_log("cfg: cannot write %s", store_path);
    return ok;
}

int cfg_store_put(const char *name, const char *value) {
    char key[96];
    snprintf(key, sizeof key, "%s", name);
    if (value && !strcmp(value, cfg_base(name))) value = NULL;   // the default again: nothing to remember
    plat_mutex_lock(&set_lock);
    const char *old = layer_of(key, L_STORE);
    int same = (!old && !value) || (old && value && !strcmp(old, value)), ok = 1;
    if (!same) {
        add(L_STORE, key, value ? value : "");
        __atomic_add_fetch(&version, 1, __ATOMIC_ACQ_REL);
        ok = store_write();
    }
    plat_mutex_unlock(&set_lock);
    return ok;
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
