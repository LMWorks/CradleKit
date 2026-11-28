// SPDX-License-Identifier: GPL-3.0-or-later
// Ported from Orbitals runtime/platform/darwin_int.h @ c7036a4 (+ working tree 2026-11-29) and DKB Recomp runtime/platform/darwin.c @ 465a0f1.
// What the parts of the macOS platform layer share (darwin.c, darwin_sync.c, darwin_fs.c, darwin_mem.c, darwin_sys.c).
#pragma once
#include <stddef.h>
#include <stdint.h>

#define DARWIN_HOST_PAGE 16384u   // Apple silicon's page; pthread stacks, guard pages and Mach protection come in these

void darwin_alt_stack(void);   // darwin.c: a signal stack for the calling thread (the fault handler in darwin_mem.c runs on it)
int darwin_fsync_full(int fd);   // darwin_fs.c: the file's data on the disk itself (F_FULLFSYNC), not only in its cache
// darwin_sys.c: the environment switch plat_config.env_prefix + suffix ("LOCK_PROF" -> "<prefix>LOCK_PROF"), NULL when
// unset. The name is built at run time, so the library names no game.
const char *darwin_env(const char *suffix);
// darwin_mem.c: the one handler of the synchronous faults, installed once (the guest window's core and the old
// interface's hooks share it).
void darwin_fault_install(void);
// darwin_window.c: the guest window's part of that handler, asked first; 1 when it took the fault. err: 2 a write, 16 an
// instruction fetch (fault_err).
#include <signal.h>
#include <sys/ucontext.h>
int darwin_window_fault(int sig, siginfo_t *si, ucontext_t *u, long err);
