// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

// HOS links these entry hooks. A false result leaves the lifted function to handle the call.
extern int hos_sdk_libc_enabled;
#define RT_SDK_LIBC(name) int hos_sdk_libc_##name(Cpu *c)
RT_SDK_LIBC(memcpy);
RT_SDK_LIBC(memmove);
RT_SDK_LIBC(memset);
RT_SDK_LIBC(memcmp);
RT_SDK_LIBC(memchr);
RT_SDK_LIBC(strlen);
RT_SDK_LIBC(strnlen);
RT_SDK_LIBC(strcmp);
RT_SDK_LIBC(strncmp);
RT_SDK_LIBC(strchr);
RT_SDK_LIBC(strrchr);
