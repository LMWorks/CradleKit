// SPDX-License-Identifier: GPL-3.0-or-later
// Sources: Orbitals runtime/platform/ps5_int.h @ c7036a4 + working tree of 2026-11-29, with the parts of DKB Recomp's runtime/platform/ps5.c @ 465a0f1 the split needs (GPL-3.0-or-later).
// What the parts of the PS5 backend share (ps5.c, ps5_sync.c, ps5_mem.c, ps5_fs.c, ps5_ramfs.c, ps5_sys.c).
#pragma once
#include <stddef.h>
#include <stdint.h>

#define PS5_UNIT 0x10000ull   // direct memory is handed out in 64 KiB units

// ps5_sys.c: the names the application links in (platform.h PlatConfig), read at run time because plat_config is a
// const object the constructors below and .preinit_array (ps5_gametext.c) read before main
const char *ps5_getenv(const char *suffix);   // getenv(plat_config.env_prefix + suffix): "PS5_ROOT" -> "DKB_PS5_ROOT"
const char *ps5_app(void);                    // plat_config.app_name, for the lines the backend writes itself
const char *ps5_exe(void);                    // plat_config.exe_name

// ps5.c
void ps5_alt_stack(void);   // a signal stack for the calling thread (the fault handler in ps5_mem.c runs on it)

// ps5_mem.c: thread and fiber stacks (in the guest window above the modules, else direct memory outside it), runtime
// memory of its own, and guest buffers backed before a system call reads or writes them (an unbacked page is EFAULT
// to the kernel, not a fault the handler answers)
void *ps5_stack_new(size_t size);
void ps5_stack_free(void *p, size_t size);
void ps5_back_for_syscall(const void *buf, size_t n);
int ps5_window_reserved(void);   // 1 when the guest window was granted at load
int32_t ps5_window_error(void);  // the kernel's answer when it was refused
void ps5_mem_settings(void);     // env.txt was read: the window's settings are read again
uint64_t ps5_backed_bytes(void); // guest window memory backed now

// ps5_sync.c
void ps5_clock_syscall(void);   // <env_prefix>PS5_CLOCK=syscall: the monotonic clock from clock_gettime from now on
int ps5_clock_tsc(void);        // 1 while the clock is the time-stamp counter

// ps5_fs.c: the data root and the read-only mode
const char *ps5_root(void);
int ps5_readonly(void);
void ps5_settings_reread(void);   // env.txt was read: the modes asked before are asked again

// ps5_ramfs.c: in a read-only run the profile folder is a copy in memory (ps5_fs.c sends its paths and handles there)
int ps5_ram_path(const char *path);     // 1: a read-only run and the path is in the profile folder
int ps5_ram_handle(const void *h);      // 1: a PlatFile or PlatAppend of that copy
void ps5_ram_reread(void);              // env.txt was read: the mode is decided again
int ps5_ram_kind(const char *path);
int ps5_ram_mkdir(const char *path);
void ps5_ram_mkdir_p(const char *path);
int ps5_ram_rmdir(const char *path);
int ps5_ram_unlink(const char *path);
int ps5_ram_rename(const char *from, const char *to);
int ps5_ram_list(const char *dir, int (*cb)(const char *name, int kind, uint64_t size, void *ctx), void *ctx);
int ps5_ram_file_list(const char *dir, const char *ext, int (*cb)(const char *name, void *ctx), void *ctx);
struct PlatFile *ps5_ram_open(const char *path, int write, int *err);
struct PlatFile *ps5_ram_create(const char *path, int *err);
struct PlatAppend *ps5_ram_append_open(const char *path);
void ps5_ram_close(void *h);
int64_t ps5_ram_pread(void *h, void *buf, uint32_t n, uint64_t off);
int64_t ps5_ram_pwrite(void *h, const void *buf, uint32_t n, uint64_t off);
int ps5_ram_append_write(void *h, const void *data, size_t n);
int ps5_ram_set_size(void *h, uint64_t size);
int ps5_ram_file_id(void *h, void *out);   // out: a PlatFileId
uint8_t *ps5_ram_read(const char *path, uint64_t *size);
int ps5_ram_write(const char *path, const void *data, size_t n);
int ps5_ram_replace(const char *from, const char *to);
int64_t ps5_ram_size(const char *path);

// ps5_sys.c: the kernel log
int ps5_log_klog(void);                    // the log and stderr go to the kernel log (not <env_prefix>PS5_LOG=file)
int ps5_klog_ring_on(void);                // stderr already reaches the kernel log through the ring
void ps5_klog_write(const char *p, size_t n);   // straight to the kernel log, in pieces of at most 1000 bytes
int sceKernelDebugOutText(int channel, const char *text);
