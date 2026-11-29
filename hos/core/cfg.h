// SPDX-License-Identifier: GPL-3.0-or-later
// Settings: <env_prefix><KEY> environment variables (platform.h plat_config.env_prefix), with the settings file next
// to the executable (hos_game.settings_file, default <exe_name>.ini) behind them. Keys are named without the prefix
// ("TRACE"). From DKB Recomp runtime/cfg.c @ 465a0f1, without its presets, device profiles and menu writes.
#pragma once

// The environment variable when set, else the file's key (any case), else NULL. The pointer stays valid for the
// process. Safe from any thread once cfg_init has returned.
const char *cfg_get(const char *name);
// Reads the settings file once (mem_init, after the address space is claimed and before any setting is read).
void cfg_init(void);
// A value for this run (the command line's --set KEY=VALUE): 1 when arg is KEY=VALUE.
int cfg_set_arg(const char *arg);
// A value set while the game runs; bumps cfg_version.
void cfg_set(const char *name, const char *value);
unsigned cfg_version(void);
int cfg_from_env(const char *name);   // the environment sets name
int cfg_is_set(const char *name);     // the environment or the file sets name

// What a key means when it is unset: def is the consumer's default ("" = none fixed), values the choices or range.
typedef struct { const char *key, *def, *values; int live; } CfgMeta;
const CfgMeta *cfg_meta(const char *key);   // NULL for a key without a row
// cfg_get, else the row's default (fatal for a key without a row).
const char *cfg_value(const char *name);
int cfg_bool(const char *name);       // the value is not "0"
int cfg_int(const char *name);
double cfg_double(const char *name);
