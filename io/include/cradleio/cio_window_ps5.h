// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// The number of display presents accepted by the PS5 backend.
uint64_t cio_window_ps5_presents(void);

#ifdef __cplusplus
}
#endif
