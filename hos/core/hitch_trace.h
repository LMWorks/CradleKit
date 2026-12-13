// SPDX-License-Identifier: GPL-3.0-or-later
#ifndef HOS_HITCH_TRACE_H
#define HOS_HITCH_TRACE_H

#include <stdint.h>

extern int hos_hitch_enabled;
void hos_hitch_init(void);
void hos_hitch_frame(uint64_t frame, uint64_t total_frame);
void hos_hitch_event(const char *event, const char *site, uint64_t a, uint64_t b);

// Event and site must have static storage. Payload expressions are evaluated only when enabled.
#define HITCH(event, site, a, b) \
    do { if (hos_hitch_enabled) hos_hitch_event(event, site, a, b); } while (0)

#endif
