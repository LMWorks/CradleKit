// SPDX-License-Identifier: GPL-3.0-or-later
#include "cradlegfx/version.h"

uint32_t cg_version(void) { return (uint32_t)CG_VERSION_MAJOR << 16 | CG_VERSION_MINOR; }
