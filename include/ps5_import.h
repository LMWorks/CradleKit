// SPDX-License-Identifier: GPL-3.0-or-later
#ifndef CRADLEKIT_PS5_IMPORT_H
#define CRADLEKIT_PS5_IMPORT_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
uint64_t plat_ps5_import_units(void);   // distinct held 64 KiB backing units
// Check the payload and aligned host span. Unless probing, back the span and retain it until GPU retirement.
// RADV grants GPU access; neither operation changes protection on a live import.
const char *plat_win_import_hold(uint64_t addr, uint64_t size, uint64_t payload, uint64_t bytes, int probe);
void plat_win_import_release(uint64_t addr, uint64_t size, uint64_t payload, uint64_t bytes);
#ifdef __cplusplus
}
#endif
#endif
