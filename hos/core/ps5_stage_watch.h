// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <stdint.h>

#ifdef __PROSPERO__
int ps5_stage_watch_start(uint64_t started_at);
uint64_t ps5_stage_present_cap(void);
int ps5_stage_need_first_flip(void);
void ps5_stage_displayed(uint64_t shown);
void ps5_stage_exit_started(void);
#endif
