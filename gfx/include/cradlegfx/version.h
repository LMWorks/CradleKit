// SPDX-License-Identifier: GPL-3.0-or-later
// The graphics library's version and the conventions every public header follows.
//
// Public headers (gfx/include/cradlegfx/) are C: the runtimes are C and C++, and call the library through them. They
// use fixed-width types, no C++ types, and the prefix cg_ (types CgName, constants CG_NAME). The library itself is
// C++20 without exceptions or RTTI (parts carried over from the runtimes may stay C).
#ifndef CRADLEGFX_VERSION_H
#define CRADLEGFX_VERSION_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CG_VERSION_MAJOR 0
#define CG_VERSION_MINOR 1

// The version the library was built as: major << 16 | minor. A program compares it with the CG_VERSION_* it was
// compiled against.
uint32_t cg_version(void);

#ifdef __cplusplus
}
#endif

#endif
