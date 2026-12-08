// SPDX-License-Identifier: GPL-3.0-or-later
// Sources: Orbitals runtime/platform/ps5_int.h @ c7036a4 + working tree of 2026-11-29, with the parts of DKB Recomp's runtime/platform/ps5.c @ 465a0f1 the split needs (GPL-3.0-or-later).
// What the parts of the PS5 backend share (ps5.c, ps5_sync.c, ps5_mem.c, ps5_fs.c, ps5_ramfs.c, ps5_sys.c).
#pragma once
#include <stddef.h>
#include <stdint.h>

#define PS5_UNIT UINT64_C(65536)
#define PS5_HOST_PAGE UINT64_C(16384)

// Classify after host-page rounding. A mixed interval must never reach the kernel directly.
static inline int ps5_protect_span(uint64_t addr, uint64_t n, uint64_t base, uint64_t end,
                                   uint64_t *lo, uint64_t *hi) {
    const uint64_t mask = PS5_HOST_PAGE - 1;
    if (n > UINT64_MAX - addr || addr + n > UINT64_MAX - mask) return -1;
    *lo = addr & ~mask;
    *hi = (addr + n + mask) & ~mask;
    if (!end || *hi <= base || *lo >= end) return 0;
    return *lo >= base && *hi <= end ? 1 : -1;
}

// Signal handlers cannot initialize emulated TLS. Keep ambiguous faults in a fixed thread-ID table.
enum { PS5_FAULT_RETRY_LIMIT = 3, PS5_FAULT_RETRY_SLOTS = 8192 };
typedef struct {
    uint32_t tid, count;
    uint64_t addr;
} Ps5FaultRetry;

static inline int ps5_fault_retry(Ps5FaultRetry *table, uint32_t tid, uint64_t addr, int progress) {
    const uint32_t deleted = UINT32_MAX;
    if (!tid || tid == deleted) return progress;
    unsigned i = tid % PS5_FAULT_RETRY_SLOTS, empty = PS5_FAULT_RETRY_SLOTS;
    for (unsigned probe = 0; probe < PS5_FAULT_RETRY_SLOTS; ++probe, i = (i + 1) % PS5_FAULT_RETRY_SLOTS) {
        Ps5FaultRetry *r = &table[i];
        const uint32_t owner = __atomic_load_n(&r->tid, __ATOMIC_ACQUIRE);
        if (owner == tid) {
            if (progress) {
                __atomic_store_n(&r->tid, deleted, __ATOMIC_RELEASE);
                return 1;
            }
            if (r->addr != addr) r->addr = addr, r->count = 0;
            if (r->count >= PS5_FAULT_RETRY_LIMIT) return 0;
            ++r->count;
            return 1;
        }
        if ((!owner || owner == deleted) && empty == PS5_FAULT_RETRY_SLOTS) empty = i;
        if (!owner) break;
    }
    if (progress) return 1;
    if (empty == PS5_FAULT_RETRY_SLOTS) return 0;
    for (unsigned probe = 0; probe < PS5_FAULT_RETRY_SLOTS; ++probe, empty = (empty + 1) % PS5_FAULT_RETRY_SLOTS) {
        Ps5FaultRetry *r = &table[empty];
        uint32_t vacant = __atomic_load_n(&r->tid, __ATOMIC_ACQUIRE);
        if ((vacant && vacant != deleted) ||
            !__atomic_compare_exchange_n(&r->tid, &vacant, tid, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE))
            continue;
        r->addr = addr;
        r->count = 1;
        return 1;
    }
    return 0;
}

// ps5_sys.c: the names the application links in (platform.h PlatConfig), read at run time because plat_config is a
// const object the constructors below and .preinit_array (ps5_gametext.c) read before main
const char *ps5_getenv(const char *suffix);   // getenv(plat_config.env_prefix + suffix): "PS5_ROOT" -> "DKB_PS5_ROOT"
const char *ps5_app(void);                    // plat_config.app_name, for the lines the backend writes itself
const char *ps5_exe(void);                    // plat_config.exe_name

// ps5.c
void ps5_fault_retry_clear(uint32_t tid);
void ps5_alt_stack(void);   // a signal stack for the calling thread (the fault handler in ps5_mem.c runs on it)

// ps5_stack.c: guarded native stacks outside the guest window, backed through a separate fault path.
void *ps5_stack_new(size_t size);
void ps5_stack_free(void *p, size_t size);
int ps5_stack_fault(uint64_t addr, int access, uint32_t tid);
int ps5_stack_preback(uint64_t addr, size_t size, uint32_t tid);
uint64_t ps5_stack_backed_bytes(void);
uint64_t ps5_stack_peak_bytes(void);

// ps5_mem.c: guest buffers backed before a system call reads or writes them.
int ps5_back_for_syscall(const void *buf, size_t n, int write);
uint64_t ps5_backed_bytes(void);
int ps5_read_backed(uint64_t addr, void *dst, size_t bytes);
void ps5_fault_install(void);   // the process's fault handler (idempotent)
int32_t ps5_map_zeroed(uint64_t at, uint64_t len, int64_t total, int64_t *start, int private_mapping);

// ps5_gametext.c: the guest window's dirty table in .lazybss, left reserved at start for ps5_window.c to back as touched:
// 1 with its range, 0 when the title links none, -1 when it is linked outside .lazybss (in .bss: flexible memory)
int ps5_lazy_table(uint64_t *lo, uint64_t *hi);

// ps5_window.c: the new window's side of the fault handler and of system calls
// 1: made progress, 2: retry a fault on already-backed memory, 0: unhandled.
int ps5_win_fault(uint64_t addr, int access, uint64_t pc, uint64_t ret, uint64_t *resume);
int ps5_win_touch_tables(uint64_t lo, uint64_t hi);
int ps5_win_poisoned(uint64_t addr, uint64_t n);
void ps5_win_report(char *out, size_t cap);       // a line of the new window's counters

// ps5_sync.c
void ps5_cpu_profile_init(void);
void ps5_cpu_thread_start(const char *name);
void ps5_cpu_thread_finish(void);
void ps5_cpu_profile_present(void);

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
