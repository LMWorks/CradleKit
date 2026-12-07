// SPDX-License-Identifier: GPL-3.0-or-later
// core/engine_ue.c against stand-in console variables: facts registered as a generated <mod>_engine.c registers them,
// TAutoConsoleVariable objects whose value pointer (+0x10) the "game" sets late, and the settings UE_FPS and
// UE_TEXTURE_POOL changed between presents. Host pointers serve as guest addresses (mem_base 0).
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>

#include "engine_ue.c"
#include "t.h"

// ---- stand-ins for the HOS library
static const char *fps_cfg, *pool_cfg, *overrides_cfg;
static unsigned version;
static int red_lines, override_lines;
static const char *game_overrides(void) { return "r.ScreenPercentage=85,r.DynamicRes.OperationMode=0"; }
const HosGame hos_game = {.ue_cvars = game_overrides};
const char *cfg_get(const char *name) {
    if (!strcmp(name, "UE_CVARS")) return overrides_cfg;
    return !strcmp(name, "UE_FPS") ? fps_cfg : !strcmp(name, "UE_TEXTURE_POOL") ? pool_cfg : NULL;
}
unsigned cfg_version(void) { return version; }
void rt_log(const char *fmt, ...) {
    char line[512];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(line, sizeof line, fmt, ap);
    va_end(ap);
    if (!strncmp(line, "[RED]", 5)) red_lines++;
    if (!strncmp(line, "unreal: UE_CVARS ", 17)) override_lines++;
    puts(line);
}
int mem_guest_ok(uint64_t a, uint64_t n) { return a != 0 && n != 0; }
static RtLoaded main_mod = {"main"};
int ldr_count(void) { return 1; }
const RtLoaded *ldr_module(int i) { return i == 0 ? &main_mod : NULL; }

// ---- the game's side: three variables in "main", their values allocated by the game later
typedef struct { uint64_t vtable, registered, value; } Cvar;   // value: +0x10
static Cvar maxfps, sync, pool, screen, dynamic;
static uint32_t maxfps_v[2], sync_v[2], screen_v[2], dynamic_v[2];
static int32_t pool_v[2];

static float f32(uint32_t bits) {
    float f;
    memcpy(&f, &bits, 4);
    return f;
}
static uint32_t bits32(float f) {
    uint32_t b;
    memcpy(&b, &f, 4);
    return b;
}
static uint64_t ptr(const void *p) { return (uint64_t)(uintptr_t)p; }

int main(void) {
    main_mod.base = ptr(&maxfps) & ~0xFFFull;
    static RtEngineFact facts[5];
    facts[0] = (RtEngineFact){"unreal.cvar:t.MaxFPS", ptr(&maxfps)};
    facts[1] = (RtEngineFact){"unreal.cvar:rhi.SyncInterval", ptr(&sync)};
    facts[2] = (RtEngineFact){"unreal.cvar:r.Streaming.PoolSize", ptr(&pool)};
    facts[3] = (RtEngineFact){"unreal.cvar:r.ScreenPercentage", ptr(&screen), RT_FACT_CVAR_FLOAT};
    facts[4] = (RtEngineFact){"unreal.cvar:r.DynamicRes.OperationMode", ptr(&dynamic), RT_FACT_CVAR_INT};
    rt_engine_facts_add("main", facts, 5);
    const char *mod = NULL;
    T_EQ_U64(engine_fact("unreal.cvar:rhi.SyncInterval", &mod), ptr(&sync));
    T_CHECK(mod && !strcmp(mod, "main"));
    T_EQ_U64(engine_fact("unreal.cvar:nvn.SyncInterval", NULL), 0);

    // No settings, no values yet: nothing written, nothing read
    engine_ue_present();
    T_EQ_U64(cv[CV_FPS].obj, ptr(&maxfps));
    T_CHECK(!cv[CV_FPS].seen);
    // The game makes its values (30 fps, interval 2, a 200 MB pool): read once, left as they are
    maxfps_v[0] = maxfps_v[1] = bits32(30.0f), sync_v[0] = sync_v[1] = 2, pool_v[0] = pool_v[1] = 200;
    maxfps.value = ptr(maxfps_v), sync.value = ptr(sync_v), pool.value = ptr(pool_v);
    engine_ue_present();
    T_CHECK(cv[CV_FPS].seen && cv[CV_SYNC].seen && cv[CV_POOL].seen && !cv[CV_SYNC_NVN].seen);
    T_CHECK(f32(maxfps_v[0]) == 30.0f && sync_v[1] == 2 && pool_v[0] == 200);

    // UE_FPS=60: both threads' copies, the frame limit as a float, the interval 60 / 60
    fps_cfg = "60", version++;
    engine_ue_present();
    T_CHECK(f32(maxfps_v[0]) == 60.0f && f32(maxfps_v[1]) == 60.0f);
    T_EQ_U64(sync_v[0], 1);
    T_EQ_U64(sync_v[1], 1);
    // The game sets its own again (a settings change): the next present writes the target back
    maxfps_v[1] = bits32(30.0f), sync_v[0] = 2;
    engine_ue_present();
    T_CHECK(f32(maxfps_v[1]) == 60.0f);
    T_EQ_U64(sync_v[0], 1);
    // 45: refused (the present interval is a whole number of 60 Hz periods, the pacer's at most 60 fps), nothing written from then on
    fps_cfg = "45", version++;
    sync_v[0] = sync_v[1] = 2;
    engine_ue_present();
    T_EQ_U64(fps_target, 0);
    T_EQ_U64(sync_v[0], 2);
    // UE_FPS=30 asks for interval 2
    fps_cfg = "30", version++;
    maxfps_v[0] = maxfps_v[1] = bits32(60.0f);
    engine_ue_present();
    T_CHECK(f32(maxfps_v[0]) == 30.0f && sync_v[1] == 2);

    // UE_TEXTURE_POOL=1000: a smaller pool is raised, a larger one or -1 stays
    pool_cfg = "1000", version++;
    pool_v[1] = 2000;
    engine_ue_present();
    T_EQ_U64(pool_v[0], 1000);
    T_EQ_U64(pool_v[1], 2000);
    pool_v[0] = -1;
    engine_ue_present();
    T_EQ_U64((uint32_t)pool_v[0], (uint32_t)-1);

    // A setting without its fact is a red line, and nothing is touched
    T_EQ_U64(red_lines, 0);
    cv[CV_POOL].obj = 0, pool_cfg = "900", version++;
    engine_ue_present();
    T_EQ_U64(red_lines, 1);

    screen.value = ptr(screen_v), dynamic.value = ptr(dynamic_v);
    dynamic_v[0] = dynamic_v[1] = 1;
    overrides_cfg = " R.ScreenPercentage = 82.5 , r.ScreenPercentage=84.5 ";
    engine_ue_startup();
    T_CHECK(f32(screen_v[0]) == 84.5f && f32(screen_v[1]) == 84.5f);
    T_CHECK(dynamic_v[0] == 0 && dynamic_v[1] == 0);
    T_EQ_U64(override_lines, 2);
    screen_v[1] = bits32(100.f);
    dynamic_v[0] = 2;
    engine_ue_present();
    T_CHECK(f32(screen_v[1]) == 84.5f);
    T_EQ_U64(dynamic_v[0], 0);
    T_EQ_U64(override_lines, 2);
    overrides_cfg = "r.ScreenPercentage=NaN,r.DynamicRes.OperationMode=1.5,r.Unknown=1";
    version++;
    engine_ue_present();
    T_CHECK(f32(screen_v[0]) == 85.f);
    T_EQ_U64(dynamic_v[0], 0);
    T_EQ_U64(red_lines, 4);

    return T_DONE();
}
