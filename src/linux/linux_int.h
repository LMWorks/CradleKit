// SPDX-License-Identifier: GPL-3.0-or-later
// From Orbitals runtime/platform/linux_int.h @ c7036a4 (+ working tree of 2026-11-29); helpers of DKB Recomp's linux.c @ 465a0f1.
// What the parts of the Linux platform layer share (linux.c, linux_sync.c, linux_fs.c, linux_mem.c, linux_sys.c).
#pragma once
#include <stdint.h>

// linux_sys.c: a decimal number from a sysfs or /proc file; 1 when read.
int lx_read_u64_file(const char *path, uint64_t *v);
// linux.c: a signal stack for the calling thread (the fault handler in linux_mem.c runs on it).
void lx_alt_stack(void);
// linux_sys.c: the environment switch plat_config.env_prefix + suffix ("LOCK_PROF" -> "DKB_LOCK_PROF"); NULL when
// unset. The name is built at run time, so no game's prefix is compiled in.
const char *lx_env(const char *suffix);
