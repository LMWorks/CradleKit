// SPDX-License-Identifier: GPL-3.0-or-later
// New for CradleKit.
// The guest window's dirty table for the default span (512 GiB: 128 MiB), a zero-fill array in the program's image
// (platform.h, PLAT_WIN_DIRTY_TABLE). Alone in its object on purpose: an application with another span defines the
// table in its own plat_config.c, and then nothing pulls this member out of the archive.
#include "platform.h"

PLAT_WIN_DIRTY_TABLE(PLAT_WIN_DEFAULT_SPAN);
