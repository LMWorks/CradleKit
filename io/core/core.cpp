// SPDX-License-Identifier: GPL-3.0-or-later
// The library's version, the application's log and fatal hooks, and the list of back ends this build has.
#include <stdio.h>
#include <stdlib.h>

#include "core/cio_internal.h"

static CioHooks g_hooks;

extern "C" uint32_t cio_version(void) { return CIO_VERSION_MAJOR << 16 | CIO_VERSION_MINOR; }

extern "C" void cio_set_hooks(const CioHooks *h) { g_hooks = h ? *h : CioHooks{}; }

extern "C" uint32_t cio_backends(void) {
    uint32_t b = 0;
#if CIO_SDL
    b |= CIO_HAVE_SDL3;
#endif
#ifdef __PROSPERO__
    b |= CIO_HAVE_PS5;
#endif
#if defined(_WIN32) || defined(__linux__)
    b |= CIO_HAVE_SWITCH2_BLE;
#endif
#ifdef _WIN32
    b |= CIO_HAVE_WIN32_HELPERS;
#endif
    return b;
}

namespace cio {

static void vline(char *buf, size_t cap, const char *fmt, va_list ap) {
    vsnprintf(buf, cap, fmt, ap);
}

void log(const char *fmt, ...) {
    char buf[1024];
    va_list ap;
    va_start(ap, fmt);
    vline(buf, sizeof buf, fmt, ap);
    va_end(ap);
    if (g_hooks.log) g_hooks.log(g_hooks.user, buf);
    else fprintf(stderr, "%s\n", buf);
}

void fatal(const char *fmt, ...) {
    char buf[1024];
    va_list ap;
    va_start(ap, fmt);
    vline(buf, sizeof buf, fmt, ap);
    va_end(ap);
    if (g_hooks.fatal) g_hooks.fatal(g_hooks.user, buf);
    fprintf(stderr, "fatal: %s\n", buf);
    abort();
}

}  // namespace cio

#include "core/cio_log.h"

extern "C" void cio_log_c(const char *fmt, ...) {
    char buf[1024];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    cio::log("%s", buf);
}

extern "C" void cio_fatal_c(const char *fmt, ...) {
    char buf[1024];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    cio::fatal("%s", buf);
}
