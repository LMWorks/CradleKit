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
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "cfg.h"
#include "engine_facts.h"
#include "host.h"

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

// The value pointer of variable k, or NULL before the game has made it (or the object is not readable).
static uint32_t *value_of(int k) {
    if (!cv[k].obj || !mem_guest_ok(cv[k].obj + 0x10, 8)) return NULL;
    uint64_t v = LD64(cv[k].obj + 0x10);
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

// Every present (nvn/present.c frame_step_present).
void engine_ue_present(void) {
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
    }
    for (int k = 0; k < CV_COUNT; k++) {
        uint32_t *p = cv[k].seen ? NULL : value_of(k);
        if (p) {
            cv[k].seen = 1;
            rt_log("unreal: %s = %g (game thread), %g (render thread)", cvars[k].fact + 12, as_double(k, p[0]),
                   as_double(k, p[1]));
        }
    }
    if (fps_target) {
        uint32_t *p = value_of(CV_FPS);
        float f = (float)fps_target;
        uint32_t bits;
        memcpy(&bits, &f, 4);
        for (int c = 0; p && c < 2; c++) store(CV_FPS, c, p + c, bits);
        for (int k = CV_SYNC; k <= CV_SYNC_NVN; k++)
            if ((p = value_of(k)))
                for (int c = 0; c < 2; c++) store(k, c, p + c, (uint32_t)(60 / fps_target));
    }
    if (pool_target > 0) {
        uint32_t *p = value_of(CV_POOL);
        for (int c = 0; p && c < 2; c++) {
            int32_t cur = (int32_t)__atomic_load_n(p + c, __ATOMIC_RELAXED);
            if (cur > 0 && cur < pool_target) store(CV_POOL, c, p + c, (uint32_t)pool_target);
        }
    }
}
