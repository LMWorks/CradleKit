// SPDX-License-Identifier: GPL-3.0-or-later
// Engine facts: what the lifter found in a module by an engine's own code and names (cradlelift/unreal.py), for the
// runtime's engine layer (CradleKit hos/core/engine_ue.c). The generator writes them into <mod>/<mod>_engine.c, which
// registers its table with the runtime before main through a constructor; a runtime that links a module with facts
// defines rt_engine_facts_add. A module with none gets no such file.
#pragma once
#include <stdint.h>

// name: "<engine>.<kind>:<what>", e.g. "unreal.cvar:t.MaxFPS" (the TAutoConsoleVariable object); addr: its guest
// address (the module's base included, as the generated code's addresses).
enum { RT_FACT_UNTYPED, RT_FACT_CVAR_INT, RT_FACT_CVAR_FLOAT };

typedef struct {
    const char *name;
    uint64_t addr;
    int type;
} RtEngineFact;

// Called before main, once per module with facts; the table stays valid for the process (it is static data).
void rt_engine_facts_add(const char *module, const RtEngineFact *facts, int count);

#define RT_ENGINE_FACTS_REGISTER(module, table, count)                                                           \
    __attribute__((constructor)) static void rt_engine_facts_register(void) { rt_engine_facts_add(module, table, count); }
