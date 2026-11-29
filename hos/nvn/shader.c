// SPDX-License-Identifier: GPL-3.0-or-later
// What the NVN front end asks of shader stages before a back end translates them (CradleKit gfx/shader does that).
#include <stdint.h>
#include <string.h>

#include "gfx.h"

// An NVN 2 control section: magic 0x98761234, version 0xC9 (DKB Recomp runtime/gfx_shader.c @ 465a0f1); NVN 1's has
// the same magic and another version.
int gfx_shader_is_nvn2(const uint8_t *control) {
    uint32_t magic, version;
    memcpy(&magic, control, 4), memcpy(&version, control + 4, 4);
    return magic == 0x98761234u && version == 0xC9u;
}
