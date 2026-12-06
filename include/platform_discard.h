// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct PlatDiscardPin PlatDiscardPin;

// Pin before a GPU consumer can read or remap the range. Unpin after its last access and any copy-back.
PlatDiscardPin *plat_mem_discard_pin(uint64_t addr, uint64_t size);
void plat_mem_discard_unpin(PlatDiscardPin *pin);

// The caller owns this freed range and serializes against arena mapping changes. Keep one whole host page
// at each end, skip pinned host pages, and report successful advice calls and bytes.
void plat_mem_discard(uint64_t addr, uint64_t size, uint64_t *calls, uint64_t *bytes);
// Restore normal accounting before reissuing a span of previously freed storage.
void plat_mem_discard_reuse(uint64_t addr, uint64_t size);

#ifdef __cplusplus
}
#endif
