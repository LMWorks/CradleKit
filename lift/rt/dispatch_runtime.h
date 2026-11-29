// SPDX-License-Identifier: GPL-3.0-or-later
// What rt/dispatch.c needs from the runtime that links it. Both DKB's and Orbitals' runtimes provide all of it today
// (host.h, platform.h); a runtime includes this header from its own instead of declaring the same names again.
#pragma once
#include <stdint.h>

#include "cpu.h"

// Synthetic guest addresses of host functions: [RT_HOSTFN_BASE, +16 * slots) dispatch straight to the entry
// rt_dispatch_set_hostfn names (DKB). Both runtimes use 0x70_2000_0000; it must lie outside every module.
#ifndef RT_HOSTFN_BASE
#define RT_HOSTFN_BASE 0x7020000000ull
#endif

// A runtime hook at every rt_dispatch (Orbitals' GetTlsValue trace); nothing by default.
#ifndef RT_DISPATCH_HOOK
#define RT_DISPATCH_HOOK(c) ((void)0)
#endif

// The kernel's preemption point, at every SVC and indirect call.
void kern_checkpoint(void);
// A pending preempt request: the first int of the runtime's thread object (c->thread), set by another thread.
static inline int kern_preempt_pending(const void *thread) { return __atomic_load_n((const int *)thread, __ATOMIC_RELAXED); }

// options.setjmp = 'owner' (RT_DISPATCH_SJLJ): resume a live setjmp owner at c->pc, or return when there is none.
void rt_sj_resume(Cpu *c);

// plat_mem_alloc (zeroed, lazily backed memory for the table) and plat_mem_protect (sealing it): CradleKit.
#include "platform.h"
