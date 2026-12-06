// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <stdint.h>

#if defined(__APPLE__) || defined(__linux__)
void plat_mem_discard_anon(uint64_t lo, uint64_t hi, uint64_t page, uint64_t *calls, uint64_t *bytes);
#endif
#ifdef __APPLE__
void plat_mem_reuse_anon(uint64_t lo, uint64_t hi);
#endif
