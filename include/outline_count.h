// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "platform.h"

#ifdef PLAT_MIRROR_LIFT_OUTLINE
// Start once before guest threads. Resolve guest function entries to slots [0, slots).
void plat_outline_count_start(size_t slots, size_t (*resolve)(uint64_t guest));
// Stop admitting calls and add the final per-slot counts to the array. Return 0 if already stopped.
int plat_outline_count_finish(uint64_t *counts, uint64_t *dropped);
PLAT_MIRROR_SLOW int plat_mirror_lift_begin_counted_preserve_all(uint64_t guest, uint64_t addr, unsigned size,
                                                               const uint8_t *bits);
PLAT_MIRROR_SLOW void plat_mirror_lift_mark_counted_preserve_all(uint64_t guest, uint64_t addr, unsigned size,
                                                               const uint8_t *bits, int token, int filter);
#endif
