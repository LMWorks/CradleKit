// SPDX-License-Identifier: GPL-3.0-or-later
// The plat_config the tests link: names no game uses, so a test that leaks one into a path or variable shows it.
#include "platform.h"

#ifndef CRADLEKIT_TEST_WIN_FLAGS
#define CRADLEKIT_TEST_WIN_FLAGS 0
#endif

#ifndef CRADLEKIT_TEST_ENV_PREFIX
#define CRADLEKIT_TEST_ENV_PREFIX "CRADLEKIT_TEST_"
#endif
#ifndef CRADLEKIT_TEST_NAME
#define CRADLEKIT_TEST_NAME "cradlekit-test"
#endif

#ifndef CRADLEKIT_TEST_PS5_DATA_DIR
#define CRADLEKIT_TEST_PS5_DATA_DIR "/data/" CRADLEKIT_TEST_NAME
#endif

const PlatConfig plat_config = {
    .env_prefix = CRADLEKIT_TEST_ENV_PREFIX,
    .app_name = CRADLEKIT_TEST_NAME,
    .exe_name = CRADLEKIT_TEST_NAME,
    .game_module = NULL,
    .ps5_data_dir = CRADLEKIT_TEST_PS5_DATA_DIR,
    .win_flags = CRADLEKIT_TEST_WIN_FLAGS,
};
