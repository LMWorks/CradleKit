// SPDX-License-Identifier: GPL-3.0-or-later
// CradleKit HOS: the Horizon side of a Switch static recompilation (README.md). A game links the library with its lifted
// modules and defines, once, what is its own:
//
//   const HosGame hos_game = {.name = "Raging Loop", .title_id = "010020400E1C2000", ...};
//   int main(int argc, char **argv) { return hos_main(argc, argv); }
//
// The library reads hos_game before anything else runs; every field left 0 takes the generation's value (Switch or
// Switch 2), so a choice that is per generation is made at run time from .generation, never by a build switch.
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// The arena must still own the freed span exclusively. Discard preserves its guest address and protections.
void hos_mem_discard(uint64_t addr, uint64_t size);
// Call before returning a span from the same arena for allocation, including splits and in-place growth.
void hos_mem_discard_reuse(uint64_t addr, uint64_t size);

enum { HOS_SWITCH = 1, HOS_SWITCH2 = 2 };

// What --probe-loader expects of one module after relocation (measured once on the game's own files): relocation counts
// by kind (RELATIVE, ABS64, GLOB_DAT, JUMP_SLOT), their total, symbolic ones against imports and against own symbols,
// named imports, imports bound into each module of the layout in load order, weak unresolved imports, DT_INIT's offset
// and the init_array's entry count.
typedef struct HosModuleExpect {
    const char *name;
    uint64_t kinds[4], total, sym_import, sym_own;
    uint32_t imports, to[8], weak, init_off, init_array;
} HosModuleExpect;

// A settings row of the game's own (HosGame.settings): a new key, or a library key whose default, values or
// presentation in the settings window the game changes. NULL / 0 fields keep the library's.
enum { HOS_SETTING_KEEP = 0, HOS_SETTING_BASIC = 1, HOS_SETTING_ADVANCED = 2, HOS_SETTING_HIDDEN = 3 };
typedef struct HosSetting {
    const char *key;                // without the environment prefix: "MOUSE_CAMERA"
    const char *def;                // the default ("" none)
    const char *values;             // "a|b|c" or "lo..hi" (NULL: any)
    const char *group;              // the settings window's group ("Display", "Controls", ...)
    const char *label;              // its name there
    const char *note;               // one line of explanation
    const char *choices;            // the values' names: "docked=TV|handheld=Handheld"
    int level;                      // HOS_SETTING_*: shown first, under Advanced, or not at all
    int live;                       // a new key: 1 when a change applies while the game runs
} HosSetting;

typedef enum HosSampleRole {
    HOS_SAMPLE_WORKER = 0,
    HOS_SAMPLE_RENDER,
    HOS_SAMPLE_AUDIO,
} HosSampleRole;

typedef struct HosGame {
    const char *name;               // "Raging Loop": logs, the window title, --version
    const char *title_id;           // "010020400E1C2000"
    int generation;                 // HOS_SWITCH (default) or HOS_SWITCH2
    // Per generation; 0 takes the generation's value
    uint32_t tick_hz;               // CNTFRQ_EL0: 19.2 MHz (Switch), 31.25 MHz (Switch 2)
    int cores;                      // application cores: 3 (Switch), 6 (Switch 2)
    uint64_t app_pool;              // application memory pool in bytes (GetInfo 6): 3.2 GiB (Switch), 9 GiB (Switch 2)
    // The main thread as main.npdm's META gives it; the boot checks the file against these (0: not checked)
    int main_priority, main_core;
    uint32_t main_stack;
    // The modules in load order, and what each must show after relocation (--probe-loader, and the boot's init_array
    // check); NULL or 0 entries: nothing is checked.
    const HosModuleExpect *modules;
    int module_count;
    const char *settings_file;      // "ragingloop.ini" next to the executable (default <exe_name>.ini)
    const HosSetting *settings;     // the game's settings rows (above); may be NULL
    int setting_count;
    // Optional diagnostic hint, called on a new guest worker when stack sampling is enabled.
    // The arguments are the guest entry address and initial argument. NULL leaves it labeled as a worker.
    HosSampleRole (*sample_worker_role)(uint64_t entry, uint64_t arg);
    // Optional startup CVar assignments (static storage), overridden by UE_CVARS. Called after guest constructors.
    const char *(*ue_cvars)(void);
} HosGame;

extern const HosGame hos_game;      // defined by the game

// The generation's values for the fields left 0.
uint32_t hos_tick_hz(void);
int hos_cores(void);
uint64_t hos_app_pool(void);

// After a host hook writes guest memory, publish its complete guest address range to the write tracker.
void hos_mark_guest_write(uint64_t dst, uint64_t size);

// The executable's entry: parses the command line, reserves the guest address space, loads the modules and runs the
// game (or one of the probes). Returns the exit code of a probe; a game run ends the process itself.
int hos_main(int argc, char **argv);

// Called in order at the game's orderly exit (ExitProcess, --seconds), before the process ends: saves, caches. At most
// 16, registered before the guest starts.
void hos_on_exit(void (*fn)(void));

#ifdef __cplusplus
}
#endif
