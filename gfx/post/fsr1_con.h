// SPDX-License-Identifier: GPL-3.0-or-later
// FSR 1's constants (fsr1_con.c), in C because AMD's header is C on the CPU.
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// EASU: the input rectangle (in_w x in_h at in_x, in_y) of an img_w x img_h image scaled to out_w x out_h.
void cg_fsr1_easu_con(uint32_t con[16], float in_w, float in_h, float img_w, float img_h, float out_w, float out_h,
                      float in_x, float in_y);
// RCAS: sharpness in stops (0 the sharpest).
void cg_fsr1_rcas_con(uint32_t con[4], float sharpness);

#ifdef __cplusplus
}
#endif
