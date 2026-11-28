// SPDX-License-Identifier: GPL-3.0-or-later
// The plat_config the tests link: names no game uses, so a test that leaks one into a path or variable shows it.
#include "platform.h"

const PlatConfig plat_config = {
    .env_prefix = "NXPLAT_TEST_",
    .app_name = "nxplat-test",
    .exe_name = "nxplat-test",
    .game_module = NULL,
    .ps5_data_dir = "/data/nxplat-test",
};
