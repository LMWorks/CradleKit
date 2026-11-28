// SPDX-License-Identifier: GPL-3.0-or-later
// From Orbitals runtime/platform/win32_int.h and DKB Recomp runtime/platform/win32.c (see NOTICE.md).
// What the parts of the Windows platform layer share (win32.c, win32_fs.c, win32_mem.c, win32_sys.c, win32_load.c).
#pragma once
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00   // Windows 10, which the games need anyway (Vulkan 1.3): SetProcessInformation
#endif
#include <stdint.h>
#include <windows.h>

#include "platform.h"

#define WPATH 2048   // wide-character path buffers

// The library's own names outside plat_*: prefixed, so a program that links the library statically keeps its own.
#define widen cradlekit_w32_widen
#define qpc_ns cradlekit_w32_qpc_ns
#define env_name cradlekit_w32_env_name
#define fault_install cradlekit_w32_fault_install
#define window_fault cradlekit_w32_window_fault

// win32_fs.c: UTF-8 to UTF-16 for the W file functions, \\?\ for long paths; 0 (and an empty w) when it fails.
int widen(const char *s, wchar_t *w, int cap);
// win32.c: QueryPerformanceCounter ticks to ns, set before main.
extern PlatScale qpc_ns;
// win32_sys.c: plat_config.env_prefix followed by suffix into out ("CRADLEKIT_TEST_" "LOCK_PROF"); out.
const char *env_name(const char *suffix, char *out, size_t cap);
// win32_mem.c: installs the one vectored access-violation handler (fault_veh) of both memory interfaces, once.
void fault_install(void);
// win32_window.c: the guest window's part of that handler, which fault_veh asks first: 1 when the access may run again
// (the window's tables, the core's own faults, the application's access hook; the context's Rip is rewritten when the
// resume hook asked for it), 0 to go on with the old interface's hooks and the crash path.
int window_fault(EXCEPTION_POINTERS *ep);

static inline uint64_t ft64(FILETIME f) { return (uint64_t)f.dwHighDateTime << 32 | f.dwLowDateTime; }
