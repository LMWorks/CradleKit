// SPDX-License-Identifier: GPL-3.0-or-later
// New for CradleKit.
// tests/t_linux_window.c without the OS write watch (<env_prefix>WIN_OSWATCH=0, as on a kernel before 6.7): PROTECT is
// the default and OSWATCH is refused.
#define LW_MODE 2
#include "t_linux_window.c"
