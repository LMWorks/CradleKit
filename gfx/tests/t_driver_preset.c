// SPDX-License-Identifier: GPL-3.0-or-later
// The driver preset: the embedded table is preset_ps5.txt, it parses, its hang-class switches are the ones the three
// projects' console runs rest on, the env text the library generates is tools/preset.py's (ps5/env.default.txt), the
// parser refuses what it should, and applying it to an environment sets, merges and keeps as driver.h says.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "t.h"
#include "cradlegfx/driver.h"

// Read the source fixture staged beside a cross-built test, or from the source tree for a local build.
static char *read_src(const char *rel) {
    char path[PLAT_PATH_MAX];
    uint64_t n = 0;
    uint8_t *d = NULL;
#ifdef _WIN32
    if (plat_exe_path(path, sizeof path)) {
        for (char *c = path; *c; c++) if (*c == '\\') *c = '/';
        char *dir_end = strrchr(path, '/');
        if (dir_end) {
            size_t left = sizeof path - (size_t)(++dir_end - path);
            if (strlen(rel) < left) {
                strcpy(dir_end, rel);
                d = plat_file_read(path, &n);
            }
        }
    }
#endif
    if (!d) {
        snprintf(path, sizeof path, "%s", __FILE__);
        for (char *c = path; *c; c++) if (*c == '\\') *c = '/';
        char *cut = strstr(path, "tests/t_driver_preset.c");
        if (!cut || strlen(rel) >= sizeof path - (size_t)(cut - path)) return NULL;
        strcpy(cut, rel);
        d = plat_file_read(path, &n);
    }
    if (!d) return NULL;
    char *text = realloc(d, n + 1);
    if (!text) { free(d); return NULL; }
    text[n] = 0;
    return text;
}

// ---- a fake environment for cg_preset_apply
#define ENV_MAX 32
static struct {
    char name[64], value[256];
} env[ENV_MAX];
static int env_n, env_sets;

static const char *fake_get(void *ctx, const char *name) {
    (void)ctx;
    for (int i = 0; i < env_n; i++)
        if (!strcmp(env[i].name, name)) return env[i].value;
    return NULL;
}
static int fake_set(void *ctx, const char *name, const char *value) {
    (void)ctx;
    env_sets++;
    for (int i = 0; i < env_n; i++)
        if (!strcmp(env[i].name, name)) return snprintf(env[i].value, sizeof env[i].value, "%s", value), 1;
    if (env_n == ENV_MAX) return 0;
    snprintf(env[env_n].name, sizeof env[env_n].name, "%s", name);
    snprintf(env[env_n].value, sizeof env[env_n].value, "%s", value);
    env_n++;
    return 1;
}
static void fake_reset(void) { env_n = env_sets = 0; }
static void quiet(const char *line) { (void)line; }

static int parses(const char *text) {
    char err[256];
    CgPreset *p = cg_preset_parse(text, strlen(text), err, sizeof err);
    cg_preset_free(p);
    return p != NULL;
}

int main(void) {
    cg_driver_log_hook(quiet);

    // The embedded table is the source file, byte for byte (tools/preset.py embed was run).
    char *src = read_src("driver/preset_ps5.txt");
    T_CHECK(src != NULL);
    T_CHECK(src && !strcmp(src, cg_preset_ps5_text()));
    free(src);

    const CgPreset *p = cg_preset_ps5();
    T_CHECK(p != NULL);
    T_EQ_U64(cg_preset_count(p), 29);

    // The hang-class switches: exactly these, and each set by the preset.
    const char *const hang[] = {"RADV_PS5_LATE_ALLOC", "cg.submit_batch_max", "cg.mesh_as_compute", "cg.zero_upload"};
    int nhang = 0;
    for (int i = 0; i < cg_preset_count(p); i++) {
        const CgSwitch *s = cg_preset_at(p, i);
        if (!cg_switch_hang(s)) continue;
        nhang++;
        T_CHECK(strcmp(s->value, "-") != 0);
        int known = 0;
        for (size_t k = 0; k < sizeof hang / sizeof *hang; k++) known |= !strcmp(s->name, hang[k]);
        T_CHECK(known);
        T_CHECK(*s->what && *s->evidence);
    }
    T_EQ_U64(nhang, sizeof hang / sizeof *hang);
    T_CHECK(!strcmp(cg_preset_value(p, "RADV_DEBUG", "unset"), "unset"));   // syncshaders: not used
    T_CHECK(!strcmp(cg_preset_value(p, "RADV_PS5_SYNC_CS", "unset"), "unset"));
    T_CHECK(!strcmp(cg_preset_value(p, "RADV_PS5_LATE_ALLOC", ""), "off"));
    T_EQ_U64(cg_preset_int(p, "cg.submit_batch_max", 0), 1);
    T_EQ_U64(cg_preset_int(p, "cg.compile_stack_mib", 0), 8);
    T_EQ_U64(cg_preset_int(p, "cg.memory_floor_mib", 0), 192);
    T_CHECK(!strcmp(cg_preset_value(p, "RADV_PS5_SYNC_PS", "unset"), "unset"));   // a diag switch: never set
    T_CHECK(cg_preset_value(p, "NO_SUCH", NULL) == NULL);
    T_EQ_U64(cg_preset_int(p, "cg.display_size", -7), (uint64_t)-7);              // "-": the fallback
    T_CHECK(cg_preset_at(p, -1) == NULL && cg_preset_at(p, 29) == NULL);

    // The env text is tools/preset.py's, byte for byte.
    size_t need = cg_preset_env_text(p, NULL, NULL, 0);
    char *text = malloc(need + 1);
    T_EQ_U64(cg_preset_env_text(p, NULL, text, need + 1), need);
    char *golden = read_src("driver/ps5/env.default.txt");
    T_CHECK(golden && !strcmp(golden, text));
    T_CHECK(strstr(text, "\nRADV_PS5_LATE_ALLOC=off\n"));
    T_CHECK(!strstr(text, "\nRADV_PS5_SYNC_PS=") && !strstr(text, "\nRADV_PS5_SYNC_CS=") && !strstr(text, "\nRADV_DEBUG="));   // diagnostics only as comments
    free(golden);
    free(text);
    char small[16];
    T_EQ_U64(cg_preset_env_text(p, NULL, small, sizeof small), need);   // truncated, like snprintf
    T_EQ_U64(strlen(small), sizeof small - 1);
    char with[8192];
    cg_preset_env_text(p, "/data/dkb", with, sizeof with);
    T_CHECK(strstr(with, "\nMESA_SHADER_CACHE_DIR=/data/dkb/mesa-cache\n") != NULL);

    // The parser refuses what the format forbids.
    T_CHECK(parses("[A]\nlayer = driver\nclass = hang\nvalue = 1\n"));
    T_CHECK(!parses(""));
    T_CHECK(!parses("[A]\nlayer = driver\nclass = hang\n"));                            // no value
    T_CHECK(!parses("[A]\nlayer = driver\nclass = hang\nvalue = 1\nwho = me\n"));        // unknown field
    T_CHECK(!parses("[A]\nlayer = driver\nclass = hang\nvalue = 1\nvalue = 2\n"));       // a field twice
    T_CHECK(!parses("[A]\nlayer = driver\nclass = hang\nvalue = 1\n[A]\nlayer = driver\nclass = perf\nvalue = 2\n"));
    T_CHECK(!parses("[A]\nlayer = driver\nclass = diag\nvalue = 1\n"));                  // diag with a value
    T_CHECK(!parses("[a.b]\nlayer = driver\nclass = perf\nvalue = 1\n"));                // not a variable name
    T_CHECK(!parses("[batch]\nlayer = renderer\nclass = perf\nvalue = 1\n"));            // not cg.<name>
    T_CHECK(!parses("[A]\nlayer = gpu\nclass = perf\nvalue = 1\n"));                     // unknown layer
    T_CHECK(!parses("layer = driver\n"));                                                // outside a block
    T_CHECK(!parses("[A]\nlayer = driver\nclass = perf\nvalue = 1\nmerge = set\n"));     // unknown merge
    char err[128];
    T_CHECK(!cg_preset_parse("[A]\nlayer driver\n", 17, err, sizeof err) && !strncmp(err, "line 2:", 7));

    // Lists.
    char m[64];
    T_EQ_U64(cg_env_list_merge("nocache", "syncshaders", m, sizeof m), 19);
    T_CHECK(!strcmp(m, "nocache,syncshaders"));
    cg_env_list_merge("syncshaders,nocache", "syncshaders", m, sizeof m);
    T_CHECK(!strcmp(m, "syncshaders,nocache"));
    cg_env_list_merge(" a , ,b", "b,c", m, sizeof m);
    T_CHECK(!strcmp(m, "a,b,c"));
    T_EQ_U64(cg_env_list_merge("", "", m, sizeof m), 0);
    cg_env_list_merge("-syncshaders,nocache", "syncshaders", m, sizeof m);
    T_CHECK(!strcmp(m, "-syncshaders,nocache,syncshaders"));

    // Applying: an empty environment gets every driver switch with a value; ${DATA} filled in.
    CgEnvOps ops = {fake_get, fake_set, NULL};
    CgApplyReport r;
    fake_reset();
    T_EQ_U64(cg_preset_apply(p, &ops, "/data/t", &r), 0);
    T_EQ_U64(r.set, 4);
    T_CHECK(r.merged == 0 && r.kept == 0 && r.failed == 0);
    T_CHECK(fake_get(NULL, "RADV_DEBUG") == NULL);
    T_CHECK(!strcmp(fake_get(NULL, "MESA_SHADER_CACHE_DIR"), "/data/t/mesa-cache"));
    T_CHECK(fake_get(NULL, "RADV_PS5_SYNC_PS") == NULL);
    // Again: nothing to do.
    env_sets = 0;
    cg_preset_apply(p, &ops, "/data/t", &r);
    T_CHECK(r.set == 0 && r.merged == 0 && r.kept == 0 && env_sets == 0);

    // env.txt's values win; a hang switch overridden is counted; a diagnostic the preset leaves unset is untouched.
    fake_reset();
    fake_set(NULL, "RADV_DEBUG", "nocache");
    fake_set(NULL, "RADV_PS5_LATE_ALLOC", "gfx10");
    fake_set(NULL, "MESA_SHADER_CACHE_MAX_SIZE", "1G");
    T_EQ_U64(cg_preset_apply(p, &ops, NULL, &r), 1);
    T_CHECK(!strcmp(fake_get(NULL, "RADV_DEBUG"), "nocache"));
    T_CHECK(!strcmp(fake_get(NULL, "RADV_PS5_LATE_ALLOC"), "gfx10"));
    T_CHECK(!strcmp(fake_get(NULL, "MESA_SHADER_CACHE_MAX_SIZE"), "1G"));
    T_CHECK(fake_get(NULL, "MESA_SHADER_CACHE_DIR") == NULL);   // no data folder: left to the driver's default
    T_CHECK(r.merged == 0 && r.kept == 2 && r.hang_overridden == 1 && r.set == 1);

    // A list switch (another preset's): the preset's words are added to env.txt's; "-word" stays, as written.
    static const char list_text[] = "[RADV_DEBUG]\nlayer = driver\nclass = hang\nvalue = syncshaders\nmerge = list\n";
    CgPreset *custom = cg_preset_parse(list_text, sizeof list_text - 1, err, sizeof err);
    T_CHECK(custom);
    if (custom) {
        fake_reset();
        fake_set(NULL, "RADV_DEBUG", "nocache");
        T_EQ_U64(cg_preset_apply(custom, &ops, "/data/t", &r), 0);
        T_CHECK(!strcmp(fake_get(NULL, "RADV_DEBUG"), "nocache,syncshaders") && r.merged == 1);
        fake_reset();
        fake_set(NULL, "RADV_DEBUG", "-syncshaders,nocache");
        T_EQ_U64(cg_preset_apply(custom, &ops, "/data/t", &r), 0);
        T_CHECK(!strcmp(fake_get(NULL, "RADV_DEBUG"), "-syncshaders,nocache,syncshaders"));
        T_EQ_U64(r.hang_overridden, 0);
        cg_preset_free(custom);
    }
    return T_DONE();
}
