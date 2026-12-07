// SPDX-License-Identifier: GPL-3.0-or-later
// Unreal Engine's facts (hos/engines/README.md, "Engine facts: Unreal"): the lifter finds the engine's console
// variables in a module by their registered names (lift/cradlelift/unreal.py) and the module's <mod>_engine.c hands
// them to rt_engine_facts_add before main (lift/rt/engine_facts.h). On every present this file logs what was found
// (once), the variables' values once the game has made them, and writes what the settings ask for:
//   UE_FPS=<30|60>         t.MaxFPS (float) to it, rhi.SyncInterval (int; nvn.SyncInterval in UE 4.18's Switch RHI)
//                          to 60 / it: Unreal sleeps out its own frame limit and asks for its present interval, which
//                          the pacer follows (Orbitals sets 30 and 2). Unset: the game's own rate.
//   UE_TEXTURE_POOL=<MB>   r.Streaming.PoolSize raised to it whenever the game sets a smaller one; a larger one, or -1
//                          (no pool size), stays. Unreal's streaming manager reads the variable again when it changes.
// A TAutoConsoleVariable holds at +0x10 the pointer to its value: the game thread's copy, then the render thread's.
// After nxnative dm/host/hle_fpslock.c (its Unreal rows) and hle_uecvar.c @ fe138ad5 (MIT, Copyright (c) 2026 seedds).
#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "cfg.h"
#include "cradlehos/hos.h"
#include "engine_facts.h"
#include "host.h"
#include "platform.h"

#define UE_TABLES 8
typedef struct {
    const char *module;
    const RtEngineFact *facts;
    int count;
} FactTable;
static FactTable tables[UE_TABLES];
static int ntables;

// Called by the generated <mod>_engine.c's constructor, before main: no logging yet.
void rt_engine_facts_add(const char *module, const RtEngineFact *facts, int count) {
    if (ntables < UE_TABLES && facts && count > 0) tables[ntables++] = (FactTable){module, facts, count};
}

// The guest address of the named fact and its module, 0 when no module has it.
uint64_t engine_fact(const char *name, const char **module) {
    for (int t = 0; t < ntables; t++)
        for (int i = 0; i < tables[t].count; i++)
            if (!strcmp(tables[t].facts[i].name, name)) {
                if (module) *module = tables[t].module;
                return tables[t].facts[i].addr;
            }
    return 0;
}

enum { CV_FPS, CV_SYNC, CV_SYNC_NVN, CV_POOL, CV_COUNT };
static const struct { const char *fact; int is_float; } cvars[CV_COUNT] = {
    {"unreal.cvar:t.MaxFPS", 1},
    {"unreal.cvar:rhi.SyncInterval", 0},
    {"unreal.cvar:nvn.SyncInterval", 0},
    {"unreal.cvar:r.Streaming.PoolSize", 0},
};
static struct {
    uint64_t obj;
    int seen;   // the values were logged once the game made them
} cv[CV_COUNT];
static int started, fps_target, pool_target, nlog;
static unsigned cfg_seen;
static PlatMutex settings_lock = PLAT_MUTEX_INIT;

// The value pointer of variable k, or NULL before the game has made it (or the object is not readable).
static uint32_t *value_of(uint64_t obj) {
    if (!obj || !mem_guest_ok(obj + 0x10, 8)) return NULL;
    uint64_t v = LD64(obj + 0x10);
    return v && !(v & 3) && mem_guest_ok(v, 8) ? (uint32_t *)(uintptr_t)v : NULL;
}

static double as_double(int k, uint32_t bits) {
    if (!cvars[k].is_float) return (int32_t)bits;
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

static void settings_read(void) {
    const char *f = cfg_get("UE_FPS"), *p = cfg_get("UE_TEXTURE_POOL");
    int fps = f && *f ? atoi(f) : 0, pool = p && *p ? atoi(p) : 0;
    if (fps && fps != 30 && fps != 60) {
        rt_log("unreal: UE_FPS=%s is not 30 or 60; the game's own rate", f);
        fps = 0;
    }
    if (fps != fps_target) {
        if (fps && !cv[CV_FPS].obj) rt_log("[RED] unreal: UE_FPS=%d but no t.MaxFPS fact (lift/cradlelift/unreal.py)", fps);
        else if (fps) rt_log("unreal: UE_FPS: t.MaxFPS %d, present interval %d", fps, 60 / fps);
        else rt_log("unreal: UE_FPS unset: the game's own frame rate from its next change");
    }
    if (pool != pool_target) {
        if (pool > 0 && !cv[CV_POOL].obj) rt_log("[RED] unreal: UE_TEXTURE_POOL=%d but no r.Streaming.PoolSize fact", pool);
        else if (pool > 0) rt_log("unreal: UE_TEXTURE_POOL: r.Streaming.PoolSize at least %d MB", pool);
    }
    fps_target = fps, pool_target = pool;
}

static void store(int k, int copy, uint32_t *p, uint32_t want) {
    uint32_t cur = __atomic_load_n(p, __ATOMIC_RELAXED);
    if (cur == want) return;
    __atomic_store_n(p, want, __ATOMIC_RELAXED);
    if (nlog < 16) {
        nlog++;
        rt_log("unreal: %s (%s thread) %g -> %g", cvars[k].fact + 12, copy ? "render" : "game", as_double(k, cur),
               as_double(k, want));
    }
}

typedef struct {
    const char *name;
    uint64_t obj;
    uint32_t bits;
    int type, logged;
} Override;

static Override *overrides;
static size_t override_count;
static const char *game_cvars, *explicit_cvars;

static Override resolve_cvar(const char *name) {
    const char prefix[] = "unreal.cvar:";
    Override found = {0};
    for (int t = 0; t < ntables; t++)
        for (int i = 0; i < tables[t].count; i++) {
            const RtEngineFact *f = &tables[t].facts[i];
            if (strncmp(f->name, prefix, sizeof prefix - 1) ||
                strcasecmp(f->name + sizeof prefix - 1, name)) continue;
            if (found.obj && found.obj != f->addr) return (Override){0};
            found = (Override){.name = f->name + sizeof prefix - 1, .obj = f->addr, .type = f->type};
        }
    // The four original facts were emitted without types.
    if (found.name && found.type == RT_FACT_UNTYPED)
        for (int k = 0; k < CV_COUNT; k++)
            if (!strcasecmp(found.name, cvars[k].fact + sizeof prefix - 1))
                found.type = cvars[k].is_float ? RT_FACT_CVAR_FLOAT : RT_FACT_CVAR_INT;
    return found;
}

static char *trim_cvar(char *s) {
    while (isspace((unsigned char)*s)) s++;
    size_t n = strlen(s);
    while (n && isspace((unsigned char)s[n - 1])) s[--n] = 0;
    return s;
}

static int parse_value(Override *cv, const char *s) {
    char *end;
    errno = 0;
    if (cv->type == RT_FACT_CVAR_FLOAT) {
        float value = strtof(s, &end);
        if ((errno == ERANGE && value == 0) || end == s || *end || !isfinite(value)) return 0;
        memcpy(&cv->bits, &value, sizeof value);
        return 1;
    }
    long value = strtol(s, &end, 10);
    if (errno || end == s || *end || value < INT32_MIN || value > INT32_MAX) return 0;
    cv->bits = (uint32_t)value;
    return 1;
}

static void parse_overrides(const char *assignments) {
    if (!assignments || !*assignments) return;
    char *list = strdup(assignments);
    if (!list) return;
    char *next = list;
    while (next) {
        char *row = next;
        next = strchr(row, ',');
        if (next) *next++ = 0;
        row = trim_cvar(row);
        char *eq = strchr(row, '=');
        if (!eq) {
            if (*row) rt_log("[RED] unreal: expected a UE_CVARS name=value assignment: %s", row);
            continue;
        }
        *eq++ = 0;
        const char *name = trim_cvar(row);
        Override item = resolve_cvar(name);
        if (item.type != RT_FACT_CVAR_INT && item.type != RT_FACT_CVAR_FLOAT) {
            rt_log("[RED] unreal: UE_CVARS %s has no unique typed console-variable fact", name);
            continue;
        }
        if (!parse_value(&item, trim_cvar(eq))) {
            rt_log("[RED] unreal: invalid UE_CVARS value for %s: %s", name, eq);
            continue;
        }
        size_t i = 0;
        while (i < override_count && overrides[i].obj != item.obj) i++;
        if (i == override_count) {
            Override *more = realloc(overrides, (i + 1) * sizeof *more);
            if (!more) break;
            overrides = more, override_count++;
        }
        overrides[i] = item;
    }
    free(list);
}

static void overrides_read(const char *value) {
    Override *previous = overrides;
    const size_t count = override_count;
    overrides = NULL, override_count = 0;
    parse_overrides(game_cvars);
    parse_overrides(value);
    for (size_t i = 0; i < override_count; i++)
        for (size_t j = 0; j < count; j++)
            if (overrides[i].obj == previous[j].obj && overrides[i].bits == previous[j].bits)
                overrides[i].logged = previous[j].logged;
    free(previous);
}

static int overridden(uint64_t obj) {
    for (size_t i = 0; i < override_count; i++)
        if (overrides[i].obj == obj) return 1;
    return 0;
}

static void overrides_apply(void) {
    for (size_t i = 0; i < override_count; i++) {
        Override *o = &overrides[i];
        uint32_t *p = value_of(o->obj);
        if (!p) continue;
        for (int c = 0; c < 2; c++)
            if (__atomic_load_n(p + c, __ATOMIC_RELAXED) != o->bits)
                __atomic_store_n(p + c, o->bits, __ATOMIC_RELAXED);
        if (!o->logged) {
            float number;
            memcpy(&number, &o->bits, sizeof number);
            rt_log("unreal: UE_CVARS %s=%g (game and render copies)", o->name,
                   o->type == RT_FACT_CVAR_FLOAT ? (double)number : (double)(int32_t)o->bits);
            o->logged = 1;
        }
    }
}

// Apply after static construction, before game startup can query the renderer policy.
void engine_ue_startup(void) {
    plat_mutex_lock(&settings_lock);
    game_cvars = hos_game.ue_cvars ? hos_game.ue_cvars() : NULL;
    explicit_cvars = cfg_get("UE_CVARS");
    overrides_read(explicit_cvars);
    overrides_apply();
    plat_mutex_unlock(&settings_lock);
}

// Every present (nvn/present.c frame_step_present).
void engine_ue_present(void) {
    plat_mutex_lock(&settings_lock);
    if (!started) {
        started = 1;
        for (int k = 0; k < CV_COUNT; k++) {
            const char *mod = NULL;
            uint64_t a = engine_fact(cvars[k].fact, &mod);
            if (!a) continue;
            cv[k].obj = a;
            const RtLoaded *m = NULL;
            for (int i = 0; i < ldr_count() && !m; i++)
                if (!strcmp(ldr_module(i)->name, mod)) m = ldr_module(i);
            rt_log("unreal: console variable %s at %s+%#llx", cvars[k].fact + 12, mod,
                   (unsigned long long)(m ? a - m->base : a));
        }
    }
    unsigned v = cfg_version();
    if (started == 1 || v != cfg_seen) {
        started = 2, cfg_seen = v;
        settings_read();
        const char *value = cfg_get("UE_CVARS");
        if (value != explicit_cvars && (!value || !explicit_cvars || strcmp(value, explicit_cvars))) {
            explicit_cvars = value;
            overrides_read(value);
        }
    }
    for (int k = 0; k < CV_COUNT; k++) {
        uint32_t *p = cv[k].seen ? NULL : value_of(cv[k].obj);
        if (p) {
            cv[k].seen = 1;
            rt_log("unreal: %s = %g (game thread), %g (render thread)", cvars[k].fact + 12, as_double(k, p[0]),
                   as_double(k, p[1]));
        }
    }
    if (fps_target) {
        uint32_t *p = overridden(cv[CV_FPS].obj) ? NULL : value_of(cv[CV_FPS].obj);
        float f = (float)fps_target;
        uint32_t bits;
        memcpy(&bits, &f, 4);
        for (int c = 0; p && c < 2; c++) store(CV_FPS, c, p + c, bits);
        for (int k = CV_SYNC; k <= CV_SYNC_NVN; k++)
            if (!overridden(cv[k].obj) && (p = value_of(cv[k].obj)))
                for (int c = 0; c < 2; c++) store(k, c, p + c, (uint32_t)(60 / fps_target));
    }
    if (pool_target > 0 && !overridden(cv[CV_POOL].obj)) {
        uint32_t *p = value_of(cv[CV_POOL].obj);
        for (int c = 0; p && c < 2; c++) {
            int32_t cur = (int32_t)__atomic_load_n(p + c, __ATOMIC_RELAXED);
            if (cur > 0 && cur < pool_target) store(CV_POOL, c, p + c, (uint32_t)pool_target);
        }
    }
    overrides_apply();
    plat_mutex_unlock(&settings_lock);
}
