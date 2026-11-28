// SPDX-License-Identifier: GPL-3.0-or-later
// The plat_config the tests link: names no game uses, so a test that leaks one into a path or variable shows it.
#include "platform.h"

const PlatConfig plat_config = {
    .env_prefix = "CRADLEKIT_TEST_",
    .app_name = "cradlekit-test",
    .exe_name = "cradlekit-test",
    .game_module = NULL,
    .ps5_data_dir = "/data/cradlekit-test",
};
