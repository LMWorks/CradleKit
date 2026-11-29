// SPDX-License-Identifier: GPL-3.0-or-later
// nn::crypto's random bytes from the host's system generator, in place of the csrng service the SDK would open.
#include <stdint.h>

#include "host.h"
#include "platform.h"

// void nn::crypto::GenerateCryptographicallyRandomBytes(void *buffer, size_t size)
static void ov_random_bytes(Cpu *c) {
    void *p = arg_p(c, 0);
    uint64_t n = arg_x(c, 1);
    if (n && (!p || !plat_mem_readable((uint64_t)(uintptr_t)p, n) || !plat_random(p, (size_t)n)))
        rt_fatal_guest(c, "crypto: GenerateCryptographicallyRandomBytes(%p, %#llx) failed", p, (unsigned long long)n);
}

HOST_OVERRIDE("_ZN2nn6crypto36GenerateCryptographicallyRandomBytesEPvm", ov_random_bytes);
