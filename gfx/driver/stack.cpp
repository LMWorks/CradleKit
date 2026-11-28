// SPDX-License-Identifier: GPL-3.0-or-later
// The compile threads' stacks, and the memory-pressure rule.
//
// RADV's compiler needs more than 1.5 MiB of stack for large pipelines (Grapnel: a segfault at 1 MiB, a pass at
// 1.5 MiB on the PC, and a 191 KB mesh pipeline that died on the console's 2 MiB; docs/ps5-port.md section 4). On the
// PS5 a pthread asking for more than 2 MiB gets it from the 448 MiB flexible pool, which the title's image and libc
// also live in, so every thread that builds pipelines is made by plat_thread_new_ex, which places the stack in direct
// memory (src/ps5/ps5_mem.c ps5_stack_new). DKB and Orbitals got 16 MiB that way (PLAT_STACK_DEFAULT), Grapnel 8 MiB
// (CompileThread).
#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif
#include <stdint.h>

#if defined(__PROSPERO__)
#include <pthread.h>
#include <pthread_np.h>
#elif defined(__APPLE__) || defined(__linux__)
#include <pthread.h>
#endif

#include "driver_int.h"

extern "C" size_t cg_driver_stack_bytes(void) {
    size_t size = 0;
#if defined(__PROSPERO__)
    pthread_attr_t a;
    if (pthread_attr_init(&a) == 0) {
        if (pthread_attr_get_np(pthread_self(), &a) == 0) pthread_attr_getstacksize(&a, &size);
        pthread_attr_destroy(&a);
    }
#elif defined(__APPLE__)
    size = pthread_get_stacksize_np(pthread_self());
#elif defined(__linux__)
    pthread_attr_t a;
    if (pthread_getattr_np(pthread_self(), &a) == 0) {
        pthread_attr_getstacksize(&a, &size);
        pthread_attr_destroy(&a);
    }
#endif
    return size;
}

extern "C" int cg_driver_stack_ok(void) {
    static thread_local int told;
    size_t n = cg_driver_stack_bytes();
    if (!n || n >= CG_DRIVER_COMPILE_STACK) return 1;
    if (!told) {
        told = 1;
        cg_drv_log("driver: a pipeline build on a thread with %zu KiB of stack, under the %zu KiB the driver's compiler "
                   "may need (cg_driver_compile_thread makes such threads)",
                   n >> 10, (size_t)(CG_DRIVER_COMPILE_STACK >> 10));
    }
    return 0;
}

extern "C" PlatThread *cg_driver_compile_thread(PlatThreadFn fn, void *arg, const char *name, size_t stack) {
    return plat_thread_new_ex(fn, arg, name, stack > CG_DRIVER_COMPILE_STACK ? stack : CG_DRIVER_COMPILE_STACK);
}

extern "C" CgMemLevel cg_mem_level(uint64_t free_bytes, uint64_t want, uint64_t floor_mib, uint64_t keep_free_mib) {
    uint64_t left = free_bytes > want ? free_bytes - want : 0;
    if (floor_mib && left < (floor_mib << 20)) return CG_MEM_CRITICAL;
    if (keep_free_mib && left < (keep_free_mib << 20)) return CG_MEM_LOW;
    return CG_MEM_OK;
}
