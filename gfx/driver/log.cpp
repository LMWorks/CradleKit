// SPDX-License-Identifier: GPL-3.0-or-later
// The driver kit's log: one hook, stderr by default.
#include <stdarg.h>
#include <stdio.h>

#include "driver_int.h"

static void (*volatile log_fn)(const char *line);

void cg_driver_log_hook(void (*fn)(const char *line)) { log_fn = fn; }

void cg_drv_log(const char *fmt, ...) {
    char line[1024];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(line, sizeof line, fmt, ap);
    va_end(ap);
    void (*fn)(const char *) = log_fn;
    if (fn) fn(line);
    else fprintf(stderr, "%s\n", line);
}
