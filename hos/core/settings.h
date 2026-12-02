// SPDX-License-Identifier: GPL-3.0-or-later
// The settings window before the game (settings.c): the row model from the settings table and the player's store.
#pragma once
#include "cradleio/cio_ui.h"

#define CFG_ROWS_MAX 128

// The rows the window shows: the library's named rows and the game's (HosGame.settings), for this OS, each with its
// value now, the value Reset gives (cfg_base) and, when the environment or --set fixes it, why. Returns the count.
int settings_rows(CioUiRow *out, int max);
// Remembers the rows' values in the player's store (only those that differ from their base; fixed rows untouched).
// 1 when the store was written.
int settings_keep(const CioUiRow *rows, int n);
// Whether this run shows the window: asked (--launcher), refused (--no-launcher), seconds (--seconds), window (the
// run has a window at all).
int settings_window_wanted(int asked, int refused, double seconds, int window);
// Shows it on the calling thread (the main thread) and keeps what the player changed. 1: play; 0: the player quit.
int settings_window(void);
