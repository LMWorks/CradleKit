// SPDX-License-Identifier: GPL-3.0-or-later
// Settings: <env_prefix><KEY> environment variables (platform.h plat_config.env_prefix), with --set, the player's store
// (the settings window's changes, <profile>/settings.ini) and the settings file next to the executable
// (hos_game.settings_file, default <exe_name>.ini) behind them, in that order. Keys are named without the prefix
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
int cfg_fixed(const char *name);      // the environment or --set (cfg_set) sets name: the player cannot change it

// What a key means when it is unset: def is the consumer's default ("" = none fixed), values the choices or range.
typedef struct { const char *key, *def, *values; int live; } CfgMeta;
// The rows are the library's table with the game's HosGame.settings over it (cradlehos/hos.h).
const CfgMeta *cfg_meta(const char *key);   // NULL for a key without a row
int cfg_metas(const CfgMeta **out);         // every row; returns the count
// cfg_get, else the row's default (fatal for a key without a row).
const char *cfg_value(const char *name);
int cfg_bool(const char *name);       // the value is not "0"
int cfg_int(const char *name);
double cfg_double(const char *name);
// The value without the player's or this run's choices: the settings file's, else the row's default ("" without either).
const char *cfg_base(const char *name);

// ---- the player's store: what the player changed, and nothing else (a value equal to cfg_base is not kept)
void cfg_store_open(const char *path);   // reads the store's file (missing: empty); before the settings are read
const char *cfg_store_path(void);        // NULL before cfg_store_open
const char *cfg_store_get(const char *name);   // the store's value, NULL when the player left name alone
// Remembers value for name (NULL, "" or the base value forgets it) and rewrites the file; bumps cfg_version. 1 on
// success (0: the file could not be written; the value holds for this run).
int cfg_store_put(const char *name, const char *value);
