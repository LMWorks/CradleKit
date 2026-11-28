// SPDX-License-Identifier: GPL-3.0-or-later
// CradleKit host input/output library (libcradleio.a): what every component shares. The application hands its log and
// fatal-error functions over once, before any other cio_ call; without them the library writes to stderr and aborts.
// Everything that differs per game (key tables, window title, players, audio channels) is data handed to the
// component's start call, never a compile-time constant and never an environment variable read behind the
// application's back. io/README.md describes the whole library.
#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CIO_VERSION_MAJOR 0
#define CIO_VERSION_MINOR 1
uint32_t cio_version(void);   // major << 16 | minor

// The application's log and fatal-error functions (the runtimes' rt_log / rt_fatal). fatal must not return. Any thread.
typedef struct {
    void (*log)(void *user, const char *line);    // one line, no trailing newline
    void (*fatal)(void *user, const char *line);  // does not return
    void *user;
} CioHooks;
void cio_set_hooks(const CioHooks *h);

// Which back ends this build of the library has (CIO_HAVE_*), for logs and tests.
enum { CIO_HAVE_SDL3 = 1, CIO_HAVE_PS5 = 2, CIO_HAVE_SWITCH2_BLE = 4, CIO_HAVE_WIN32_HELPERS = 8 };
uint32_t cio_backends(void);

#ifdef __cplusplus
}
#endif
