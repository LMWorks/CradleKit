// SPDX-License-Identifier: GPL-3.0-or-later
// What the driver kit's files share.
#pragma once
#include "cradlegfx/driver.h"

#ifdef __cplusplus
extern "C" {
#endif

// One line to the log hook (cg_driver_log_hook), printf-style, without the trailing newline.
void cg_drv_log(const char *fmt, ...) __attribute__((format(printf, 1, 2)));

#ifdef __cplusplus
}
#endif
