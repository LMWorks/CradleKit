// SPDX-License-Identifier: GPL-3.0-or-later
// FSR 1's constants on the CPU, by AMD's own functions (ffx_fsr1.h FsrEasuConOffset and FsrRcasCon with A_CPU, the way
// AMD's sample computes them), for the push constants of fsr_easu.comp and fsr_rcas.comp.
#include "post/fsr1_con.h"

#include <math.h>
#include <stdlib.h>

// (AMD's header defines every helper as a static function; most are unused here)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#define A_CPU 1
#include "post/shaders/ffx/ffx_a.h"
#include "post/shaders/ffx/ffx_fsr1.h"
#pragma GCC diagnostic pop

void cg_fsr1_easu_con(uint32_t con[16], float in_w, float in_h, float img_w, float img_h, float out_w, float out_h,
                      float in_x, float in_y) {
    FsrEasuConOffset(con, con + 4, con + 8, con + 12, in_w, in_h, img_w, img_h, out_w, out_h, in_x, in_y);
}

void cg_fsr1_rcas_con(uint32_t con[4], float sharpness) { FsrRcasCon(con, sharpness); }
