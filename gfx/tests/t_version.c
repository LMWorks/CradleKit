// SPDX-License-Identifier: GPL-3.0-or-later
// The graphics library links, from C, against both libraries.
#include "t.h"
#include "cradlegfx/version.h"

int main(void) {
    T_CHECK(cg_version() == ((uint32_t)CG_VERSION_MAJOR << 16 | CG_VERSION_MINOR));
    return T_DONE();
}
