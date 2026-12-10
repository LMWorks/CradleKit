// SPDX-License-Identifier: GPL-3.0-or-later
#ifndef NVN_INT_H
#define NVN_INT_H

#include <stdint.h>

int nvn_guest_copy_bytes(void *dst, const void *src, uint64_t size);
void nvn_copy_guest_storage(void *dst, const void *src, uint64_t size);

#endif
