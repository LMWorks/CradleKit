// SPDX-License-Identifier: GPL-3.0-or-later
// The plat_config the tests link: names no game uses, so a test that leaks one into a path or variable shows it.
// CRADLEKIT_TEST_WIN_FLAGS: plat_config.win_flags (a PS5 title running tests/t_ps5_window.c compiles this file with
// -DCRADLEKIT_TEST_WIN_FLAGS=PLAT_WIN_CFG_PS5_NO_OLD_WINDOW; the old interface's tests need the default, 0).
#include "platform.h"

#ifndef CRADLEKIT_TEST_WIN_FLAGS
#define CRADLEKIT_TEST_WIN_FLAGS 0
#endif

const PlatConfig plat_config = {
    .env_prefix = "CRADLEKIT_TEST_",
    .app_name = "cradlekit-test",
    .exe_name = "cradlekit-test",
    .game_module = NULL,
    .ps5_data_dir = "/data/cradlekit-test",
    .win_flags = CRADLEKIT_TEST_WIN_FLAGS,
};
