// SPDX-License-Identifier: GPL-3.0-or-later
// Shared by the library's components (not installed): logging, fatal errors, small helpers. C++ only.
#pragma once
#include <stdarg.h>
#include <stdint.h>
#include <string.h>

#include "cradleio/cio.h"
#include "platform.h"

// SDL3 is the desktop back end; the PS5 has its own. CIO_SDL is 1 where the SDL back ends are compiled.
#if defined(__PROSPERO__)
#define CIO_SDL 0
#else
#define CIO_SDL 1
#endif

namespace cio {

void log(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
[[noreturn]] void fatal(const char *fmt, ...) __attribute__((format(printf, 1, 2)));

// Scoped lock on a PlatMutex.
struct Lock {
    PlatMutex *m;
    explicit Lock(PlatMutex *mu) : m(mu) { plat_mutex_lock(m); }
    ~Lock() { plat_mutex_unlock(m); }
    Lock(const Lock &) = delete;
    Lock &operator=(const Lock &) = delete;
};

template <class T> static inline T clamp(T v, T lo, T hi) { return v < lo ? lo : v > hi ? hi : v; }

// Bounded copy that always terminates.
static inline void copy_str(char *dst, size_t cap, const char *src) {
    if (!cap) return;
    size_t n = src ? strlen(src) : 0;
    if (n >= cap) n = cap - 1;
    if (n) memcpy(dst, src, n);
    dst[n] = 0;
}

}  // namespace cio
