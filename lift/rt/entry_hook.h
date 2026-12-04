// SPDX-License-Identifier: GPL-3.0-or-later
// Link a definition of RT_ENTRY_HOOK(name) for every host name in a hook row.
// Return nonzero with the guest result in c, or zero to enter the lifted body.
#pragma once
#include "cpu.h"

#ifdef __cplusplus
#define RT_ENTRY_HOOK(name) extern "C" int rt_entry_hook_##name(Cpu *c)
#else
#define RT_ENTRY_HOOK(name) int rt_entry_hook_##name(Cpu *c)
#endif
