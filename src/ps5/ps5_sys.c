// SPDX-License-Identifier: GPL-3.0-or-later
// Sources: Orbitals runtime/platform/ps5_sys.c @ c7036a4 + working tree of 2026-11-29 and DKB Recomp runtime/platform/ps5.c @ 465a0f1 (GPL-3.0-or-later); the console language after PS5_Grapnel @ 1c1ef33 and PS5_Longshot host/ps5/console_language.c (GPL-3.0).
// PS5 implementation of platform.h, the process, its start and its exit, the kernel log, the system's facts and the
// desktop calls the console has no counterpart for (the parts: ps5_int.h). Adapted from DKB Recomp's PS5 port.
//
// A title starts with no environment, no arguments, and a stderr that reaches nothing. The data root's env.txt
// (KEY=VALUE lines, # comments) sets variables before anything reads them: the runtime's switches (<env_prefix>*,
// below its .ini), the driver's (RADV_DEBUG, RADV_PS5_*) and a command line (Orbitals' ORBITALS_PS5_ARGS). It is read
// by a constructor, before main: the environment names are built from plat_config, a const object, for that reason.
// The log and stderr go to the kernel log (<env_prefix>PS5_LOG=file writes the runtime's log file and stderr.txt in the
// data root instead).
#define _BSD_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <pthread.h>
#include <pthread_np.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

#include <ps5platform/kernel.h>

#include "platform.h"
#include "ps5_int.h"
#include "ps5_sce.h"

// ---- the application's names (platform.h PlatConfig)

const char *ps5_getenv(const char *suffix) {
    char name[128];
    const char *pre = plat_config.env_prefix ? plat_config.env_prefix : "";
    if (snprintf(name, sizeof name, "%s%s", pre, suffix) >= (int)sizeof name) return NULL;
    return getenv(name);
}

const char *ps5_app(void) { return plat_config.app_name && *plat_config.app_name ? plat_config.app_name : "cradlekit"; }
const char *ps5_exe(void) { return plat_config.exe_name && *plat_config.exe_name ? plat_config.exe_name : ps5_app(); }

// ---- the kernel log

// Where the log and stderr go: the kernel log unless <env_prefix>PS5_LOG=file. The log is the runtime's most frequent
// write, and a GPU hang that powers the console off while the title writes to its storage has needed a factory reset;
// the kernel log costs the storage nothing. A read-only run always uses it.
static int log_mode = -1;
int ps5_log_klog(void) {
    if (log_mode < 0) {
        const char *e = ps5_getenv("PS5_LOG");
        log_mode = !(e && !strcmp(e, "file"));
    }
    return log_mode || ps5_readonly();
}

// Text to the kernel log in pieces of at most 1000 bytes (the call takes a NUL-terminated string).
void ps5_klog_write(const char *p, size_t n) {
    char buf[1024];
    while (n) {
        size_t k = n < sizeof buf - 1 ? n : sizeof buf - 1;
        memcpy(buf, p, k);
        buf[k] = 0;
        sceKernelDebugOutText(0, buf);
        p += k, n -= k;
    }
}

// stderr to the kernel log: a pipe whose reading end a thread copies into a ring (no funopen on the console). The
// kernel log is slow: a 1000-byte sceKernelDebugOutText took 43.5 ms and a 27-byte one 1.2 ms (about 23 KB/s) on DKB's
// title, so sending it from the pipe's reader filled the pipe at every burst (the perf trace's lines every 60 frames, a
// slow frame's report) and every thread that logged, the render thread among them, waited in its write: with
// DKB_TRACE=perf the title ran at 11 fps (37 with the ring). So the reader only copies into a ring (klog_ring, 1 MiB,
// the oldest whole lines given up when it is full, and said so) and a second thread sends the ring to the kernel log.
// The process's exits (__wrap_exit and friends, below) wait for both to drain, so the last lines before an exit arrive.
#define KLOG_RING (1u << 20)
static char klog_ring[KLOG_RING];
static uint64_t klog_head, klog_tail, klog_lost;   // klog_mu: bytes written and sent, total; bytes given up
static PlatMutex klog_mu;
static PlatCond klog_cv;
static volatile int klog_pipe_w = -1, klog_pipe_end, klog_pipe_done, klog_out_done;

int ps5_klog_ring_on(void) { return klog_pipe_w >= 0; }

static void klog_put(const char *p, size_t n) {   // the pipe's reader
    plat_mutex_lock(&klog_mu);
    if (n > KLOG_RING / 2) p += n - KLOG_RING / 2, n = KLOG_RING / 2;
    if (klog_head + n - klog_tail > KLOG_RING) {   // give up the oldest lines: past the space needed, to a line's start
        uint64_t t = klog_head + n - KLOG_RING;
        while (t < klog_head && klog_ring[(t - 1) % KLOG_RING] != '\n') t++;
        klog_lost += t - klog_tail;
        klog_tail = t;
    }
    for (size_t i = 0; i < n; i++) klog_ring[(klog_head + i) % KLOG_RING] = p[i];
    klog_head += n;
    plat_cond_signal(&klog_cv);
    plat_mutex_unlock(&klog_mu);
}

static void klog_out_main(void *arg) {   // sends the ring to the kernel log, whole lines where it can
    (void)arg;
    char buf[1024];
    uint64_t lost_said = 0;
    for (;;) {
        plat_mutex_lock(&klog_mu);
        while (klog_head == klog_tail && !__atomic_load_n(&klog_pipe_done, __ATOMIC_ACQUIRE))
            plat_cond_wait(&klog_cv, &klog_mu);
        if (klog_head == klog_tail) {
            plat_mutex_unlock(&klog_mu);
            break;
        }
        size_t k = 0;
        while (k < sizeof buf - 1 && klog_tail + k < klog_head) {
            char ch = klog_ring[(klog_tail + k) % KLOG_RING];
            buf[k++] = ch;
            if (ch == '\n') break;
        }
        klog_tail += k;
        uint64_t lost = klog_lost;
        plat_mutex_unlock(&klog_mu);
        buf[k] = 0;
        if (lost != lost_said) {
            char m[96];
            snprintf(m, sizeof m, "%s: kernel log too slow: %llu bytes of log lines given up so far\n", ps5_app(),
                     (unsigned long long)lost);
            sceKernelDebugOutText(0, m);
            lost_said = lost;
        }
        sceKernelDebugOutText(0, buf);
    }
    __atomic_store_n(&klog_out_done, 1, __ATOMIC_RELEASE);
}

static void klog_pipe_main(void *arg) {
    int fd = (int)(intptr_t)arg;
    char buf[4096];
    for (;;) {
        ssize_t k = read(fd, buf, sizeof buf);
        if (k > 0) {
            klog_put(buf, (size_t)k);
            // the process exits: what the pipe still holds, then EAGAIN ends the loop (at once where the pipe cannot
            // be made non-blocking: the exit waits for this thread, not for the rest)
            if (__atomic_load_n(&klog_pipe_end, __ATOMIC_ACQUIRE) && fcntl(fd, F_SETFL, O_NONBLOCK)) break;
        } else if (k == 0 || errno != EINTR) break;
    }
    plat_mutex_lock(&klog_mu);
    __atomic_store_n(&klog_pipe_done, 1, __ATOMIC_RELEASE);
    plat_cond_signal(&klog_cv);
    plat_mutex_unlock(&klog_mu);
}

// ---- exits: every way out of the process passes here first (the link wraps exit, _Exit and _exit): stdout and
// stderr flushed, the stderr pipe ended and given up to 300 ms to reach the ring and 2 s for the ring to reach the
// kernel log (about 45 KB at its pace), and the exit code said there. The pipe stays open: other threads still run and
// write to stderr, and a file one of them opened meanwhile would get the closed descriptor's number and their lines
// (nor a dup2 over it: Grapnel measured EPERM for a title's dup2 over a file). A line break wakes the reader instead,
// and the writing end no longer blocks, as nobody reads it afterwards.
static void exit_drain(int code, const char *how, int do_flush) {
    static volatile int once;
    if (__atomic_exchange_n(&once, 1, __ATOMIC_ACQ_REL)) return;
    if (do_flush) {
        fflush(stdout);
        fflush(stderr);
    }
    int w = klog_pipe_w;
    if (w >= 0) {
        klog_pipe_w = -1;
        fcntl(w, F_SETFL, O_NONBLOCK);
        __atomic_store_n(&klog_pipe_end, 1, __ATOMIC_RELEASE);
        (void)!write(w, "\n", 1);   // a full pipe refuses it, and wakes the reader by itself
        for (int i = 0; i < 300 && !__atomic_load_n(&klog_pipe_done, __ATOMIC_ACQUIRE); i++) usleep(1000);
        for (int i = 0; i < 2000 && __atomic_load_n(&klog_pipe_done, __ATOMIC_ACQUIRE) &&
                        !__atomic_load_n(&klog_out_done, __ATOMIC_ACQUIRE); i++)
            usleep(1000);
    }
    char msg[96];
    snprintf(msg, sizeof msg, "%s: %s(%d)\n", ps5_app(), how, code);
    sceKernelDebugOutText(0, msg);
}

void __real_exit(int code) __attribute__((noreturn));
void __real__Exit(int code) __attribute__((noreturn));
void __real__exit(int code) __attribute__((noreturn));
void __wrap_exit(int code) __attribute__((noreturn));
void __wrap__Exit(int code) __attribute__((noreturn));
void __wrap__exit(int code) __attribute__((noreturn));
void __wrap_exit(int code) {
    exit_drain(code, "exit", 1);
    __real_exit(code);
}
void __wrap__Exit(int code) {
    exit_drain(code, "_Exit", 0);
    __real__Exit(code);
}
void __wrap__exit(int code) {
    exit_drain(code, "_exit", 0);
    __real__exit(code);
}

FILE *__real_fopen(const char *path, const char *mode);
// stdout goes where stderr goes: the libc that prints (sce_module/libc.prx) writes its own stdout, which reaches no log
// on the console, and Orbitals' --selftest and probes print their verdicts there (the first console selftest ended in
// exit(1) with the failing check's line lost, 28/11/2026). The link wraps printf, vprintf, puts and putchar (a title
// that does not keeps the libc's stdout; these are then unused).
int __wrap_vprintf(const char *fmt, va_list ap);
int __wrap_vprintf(const char *fmt, va_list ap) { return vfprintf(stderr, fmt, ap); }
int __wrap_printf(const char *fmt, ...);
int __wrap_printf(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    int n = vfprintf(stderr, fmt, ap);
    va_end(ap);
    return n;
}
int __wrap_puts(const char *s);
int __wrap_puts(const char *s) { return fputs(s, stderr) < 0 || fputc('\n', stderr) < 0 ? EOF : 1; }
int __wrap_putchar(int c);
int __wrap_putchar(int c) { return fputc(c, stderr); }

FILE *__wrap_fopen(const char *path, const char *mode);
FILE *__wrap_fopen(const char *path, const char *mode) {
    if (ps5_readonly() && strpbrk(mode, "wa+")) {
        errno = EROFS;
        return NULL;
    }
    return __real_fopen(path, mode);
}

// ---- start

static uint64_t start_ns;

// The constructors before this one: ps5_mem.c's window (101) and fault handler (102). DKB took the start time in a
// constructor of its own (103); here it is taken first thing in this one.
__attribute__((constructor(104))) static void ps5_start(void) {
    start_ns = plat_now_ns();
    char p[PATH_MAX];
    snprintf(p, sizeof p, "%s/env.txt", ps5_root());
    FILE *f = fopen(p, "r");
    int n = 0;
    if (f) {
        char line[1024];
        while (fgets(line, sizeof line, f)) {
            line[strcspn(line, "\r\n")] = 0;
            char *s = line;
            while (*s == ' ' || *s == '\t') s++;
            char *eq = strchr(s, '=');
            if (!*s || *s == '#' || !eq || eq == s) continue;
            *eq = 0;
            setenv(s, eq + 1, 1);
            n++;
        }
        fclose(f);
    }
    // asked before env.txt was read (its own fopen passes __wrap_fopen): asked again now
    log_mode = -1;
    ps5_settings_reread();
    const char *clk = ps5_getenv("PS5_CLOCK");
    if (clk && !strcmp(clk, "syscall")) ps5_clock_syscall();
    ps5_cpu_profile_init();
    if (ps5_log_klog()) {   // stderr to the kernel log, line by line
        int pp[2] = {-1, -1}, step = 0;
        FILE *k = NULL;
        if (!pipe(pp) && (step = 1) && plat_thread_spawn(klog_out_main, NULL, "klog out", 256 << 10) &&
            plat_thread_spawn(klog_pipe_main, (void *)(intptr_t)pp[0], "klog pipe", 256 << 10) && (step = 2) &&
            (k = fdopen(pp[1], "w")))
            setvbuf(k, NULL, _IOLBF, 1 << 12), stderr = k, klog_pipe_w = pp[1], step = 3;

        snprintf(p, sizeof p, "%s: stderr to the kernel log: %s (step %d, errno %d)\n", ps5_app(),
                 step == 3 ? "on" : "OFF", step, errno);
        sceKernelDebugOutText(0, p);
    } else {
        // line-buffered: unbuffered, each character would be a system call on the console
        snprintf(p, sizeof p, "%s/stderr.txt", ps5_root());
        if (freopen(p, "w", stderr)) setvbuf(stderr, NULL, _IOLBF, 1 << 14);
    }
    char msg[256];
    snprintf(msg, sizeof msg, "%s: started, data root %s%s, %d variables from env.txt\n",
             ps5_app(), ps5_root(), ps5_readonly() ? " (read-only)" : "", n);
    sceKernelDebugOutText(0, msg);
    fputs(msg, stderr);
    snprintf(msg, sizeof msg, "%s: clock: %s (tsc %llu Hz)\n", ps5_app(),
             ps5_clock_tsc() ? "time-stamp counter" : "clock_gettime (PS5_CLOCK=syscall or no rate)",
             (unsigned long long)sceKernelGetTscFrequency());
    sceKernelDebugOutText(0, msg);
}

// ---- the process and the executable

void plat_exit(int code) {
    fflush(stdout);
    fflush(stderr);
    _exit(code);
}

// NULL or "" removes it (platform.h; DKB's port set it to "" on "").
int plat_setenv(const char *name, const char *value) {
    return (value && *value ? setenv(name, value, 1) : unsetenv(name)) == 0;
}

uint32_t plat_process_id(void) { return (uint32_t)getpid(); }

// The console runs one title at a time: no other process of this title is alive (atomic writes' stale files).
int plat_process_alive(uint32_t pid) { return pid == (uint32_t)getpid(); }

uint64_t plat_process_cpu_ns(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &t)) return 0;
    return (uint64_t)t.tv_sec * 1000000000u + (uint64_t)t.tv_nsec;
}

uint64_t plat_process_uptime_ns(void) { return start_ns ? plat_now_ns() - start_ns : 0; }

uint64_t plat_unix_time_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_REALTIME, &t);
    return (uint64_t)t.tv_sec * 1000000000u + (uint64_t)t.tv_nsec;
}

void plat_local_time(struct tm *out) {
    time_t t = time(NULL);
    localtime_r(&t, out);
}

int plat_localtime(int64_t unix_s, struct tm *out) {
    time_t t = (time_t)unix_s;
    return unix_s >= 0 && unix_s <= PLAT_TIME_MAX && localtime_r(&t, out) != NULL;
}

int plat_gmtime(int64_t unix_s, struct tm *out) {
    time_t t = (time_t)unix_s;
    return unix_s >= 0 && unix_s <= PLAT_TIME_MAX && gmtime_r(&t, out) != NULL;
}

long plat_tz_west(void) {
    time_t t = time(NULL);
    struct tm l;
    if (!localtime_r(&t, &l)) return 0;
    return -(long)l.tm_gmtoff + (l.tm_isdst > 0 ? 3600 : 0);
}

// ---- child processes: none on the console (the shader translator runs on a PC ahead of time)

struct PlatChild {
    int unused;
};

PlatChild *plat_child_start(const char *exe, const char *arg, uint32_t *err) {
    (void)exe, (void)arg;
    if (err) *err = ENOSYS;
    return NULL;
}

void plat_child_stop(PlatChild *c) { (void)c; }

int plat_child_write(PlatChild *c, const void *data, size_t n) {
    (void)c, (void)data, (void)n;
    return 0;
}

long plat_child_read(PlatChild *c, void *buf, size_t cap) {
    (void)c, (void)buf, (void)cap;
    return -1;
}

int plat_run_self(const char *env_name, const char *env_value, char *out, size_t cap, uint32_t timeout_ms) {
    (void)env_name, (void)env_value, (void)timeout_ms;
    if (cap) *out = 0;
    return -1;
}

int plat_random(void *out, size_t n) {
    arc4random_buf(out, n);
    return 1;
}

extern char __executable_start[] __attribute__((weak)), _end[] __attribute__((weak));
uintptr_t plat_exe_base(void) { return (uintptr_t)__executable_start; }

// One module: the title (RADV and the game code are linked into it). (DKB's port answered 0 for every address.)
int plat_module_of(uintptr_t addr, char *name, size_t cap, uintptr_t *base) {
    uintptr_t lo = (uintptr_t)__executable_start, hi = (uintptr_t)_end;
    if (!lo || addr < lo || (hi && addr >= hi)) return 0;
    snprintf(name, cap, "%s", ps5_exe());
    *base = lo;
    return 1;
}

// The data root stands for the executable's folder (ps5_fs.c).
int plat_exe_path(char *out, size_t cap) { return snprintf(out, cap, "%s/%s", ps5_root(), ps5_exe()) < (int)cap; }

size_t plat_getenv(const char *name, char *out, size_t cap) {
    const char *v = getenv(name);
    size_t n = v ? strlen(v) : 0;
    if (!n || n >= cap) return 0;
    memcpy(out, v, n + 1);
    return n;
}

uint32_t plat_thread_id(void) {
    static __thread uint32_t tid;
    if (!tid) tid = (uint32_t)pthread_getthreadid_np();
    return tid;
}

// The console's own language (Settings > System > Language) as a BCP-47 tag, which Orbitals' ov_system.c
// switch_language makes the game's language and the menu its own, as a desktop's preferred language does: what
// Grapnel's PS5 port does (Grapnel host/posix/ps5_console_language.c, after PS5_Longshot host/ps5/console_language.c,
// GPL-3.0), with the tags of the PS4/PS5 SCE_SYSTEM_PARAM_LANG_* numbers. A language the game lacks (Finnish, Turkish,
// Arabic, Ukrainian, ...) still goes through as its tag: the menu has some of them, and the game falls back to English
// as on a PC. <env_prefix>PS5_LANGUAGE (env.txt) overrides it with a tag; an id the table lacks or a failed read gives
// en-US. The runtime's own language setting (its .ini) still chooses over it as on the other systems. (DKB's port
// answered <env_prefix>PS5_LANGUAGE, else en-US: there the language was the user's choice in dkb.ini.)
static const char *const console_tags[] = {
    [0] = "ja-JP",   [1] = "en-US",   [2] = "fr-FR",    [3] = "es-ES",   [4] = "de-DE",    [5] = "it-IT",
    [6] = "nl-NL",   [7] = "pt-PT",   [8] = "ru-RU",    [9] = "ko-KR",   [10] = "zh-Hant", [11] = "zh-Hans",
    [12] = "fi-FI",  [13] = "sv-SE",  [14] = "da-DK",   [15] = "nb-NO",  [16] = "pl-PL",   [17] = "pt-BR",
    [18] = "en-GB",  [19] = "tr-TR",  [20] = "es-419",  [21] = "ar",     [22] = "fr-CA",   [23] = "cs-CZ",
    [24] = "hu-HU",  [25] = "el-GR",  [26] = "ro-RO",   [27] = "th-TH",  [28] = "vi-VN",   [29] = "id-ID",
    [30] = "uk-UA",
};

const char *plat_ui_language(void) {
    static const char *tag;
    static char env_buf[64];
    if (tag) return tag;
    const char *e = ps5_getenv("PS5_LANGUAGE");
    int32_t id = -1;
    if (e && *e) {
        snprintf(env_buf, sizeof env_buf, "%s", e);
        tag = env_buf;
    } else if (sceSystemServiceParamGetInt(SCE_SYSTEM_SERVICE_PARAM_ID_LANG, &id) >= 0 && id >= 0 &&
               (size_t)id < sizeof console_tags / sizeof *console_tags && console_tags[id])
        tag = console_tags[id];
    else tag = "en-US";
    char line[160];
    snprintf(line, sizeof line, "%s: language %s (%s %d)\n", ps5_app(), tag,
             e && *e ? "PS5_LANGUAGE, console id" : "the console's language id", (int)id);
    fputs(line, stderr);
    return tag;
}

const char *plat_user_locale(void) { return plat_ui_language(); }

// No IANA zone name reaches a title (its libc has the offset only): unknown.
int plat_time_zone(char *out, size_t cap) {
    (void)out, (void)cap;
    return 0;
}

// A CJK font in the data root (fonts/NotoSansCJK-Regular.ttc), copied there by hand or by the title's packaging when
// the player asks: the console has no system fonts a title can open by path.
int plat_font_path(const char *lang, char *out, size_t cap) {
    if (strcmp(lang, "ja") && strcmp(lang, "ko") && strcmp(lang, "zh-Hans") && strcmp(lang, "zh-Hant")) return 0;
    char p[PATH_MAX];
    snprintf(p, sizeof p, "%s/fonts/NotoSansCJK-Regular.ttc", ps5_root());
    return plat_file_exists(p) && snprintf(out, cap, "%s", p) < (int)cap;
}

int plat_os_version(char *out, size_t cap) {
    struct ps5_kernel_sw_version v;
    memset(&v, 0, sizeof v);
    v.size = sizeof v;
    if (sceKernelGetSystemSwVersion(&v)) return snprintf(out, cap, "PS5") < (int)cap;
    return snprintf(out, cap, "PS5 (system software %.*s)", (int)sizeof v.text, v.text) < (int)cap;
}

int plat_stderr_path(char *out, size_t cap) {
    if (ps5_log_klog()) return 0;   // the kernel log
    return snprintf(out, cap, "%s/stderr.txt", ps5_root()) < (int)cap;
}

// ---- desktop: none on the console (plat_clipboard_set is common.c's: no hook is given on the console)

int plat_open_folder(const char *path) {
    (void)path;
    return 0;
}

int plat_desktop_shortcut(const char *name, const char *exe, const char *dir, char *out, size_t cap) {
    (void)name, (void)exe, (void)dir;
    if (cap) *out = 0;
    return 0;
}

// ---- dynamic libraries: a title loads none of its own (RADV and the game code are linked in)
void *plat_lib_open(const char *name) {
    (void)name;
    return NULL;
}

void *plat_lib_sym(void *lib, const char *name) {
    (void)lib, (void)name;
    return NULL;
}

// No library installs a crash handler of its own here (no Steam): nothing to keep or give back.
PlatHandlers *plat_handlers_save(void) { return NULL; }
int plat_handlers_restore(PlatHandlers *h) {
    (void)h;
    return 0;
}

// ---- machine load: the console reports no CPU or GPU load to a title. Memory is the direct memory the title may have
// (its whole budget, as there is no swap) and what the guest window holds of it.

struct PlatLoad {
    int unused;
};

PlatLoad *plat_load_open(const uint8_t *gpu_luid, int pci_bus) {
    (void)gpu_luid, (void)pci_bus;
    return calloc(1, sizeof(PlatLoad));
}

void plat_load_close(PlatLoad *l) { free(l); }

void plat_cpu_load(PlatLoad *l, float *total_pct, float *proc_pct, float *temp_c) {
    (void)l;
    *total_pct = *proc_pct = *temp_c = -1;
}

void plat_gpu_load(PlatLoad *l, float *load_pct, float *vram_used_mb) {
    (void)l;
    *load_pct = *vram_used_mb = -1;
}

// Unified memory: no carve-out of the GPU's own.
uint64_t plat_gpu_vram_mib(uint32_t vendor, uint32_t device, const uint8_t *luid) {
    (void)vendor, (void)device, (void)luid;
    return 0;
}

static uint64_t dm_free(void) {
    int64_t start = 0;
    size_t avail = 0;
    if (sceKernelAvailableDirectMemorySize(0, sceKernelGetDirectMemorySize(), 0, &start, &avail)) return 0;
    return avail;
}

void plat_mem_info(float *used_mb, float *total_mb, float *proc_mb) {
    uint64_t total = (uint64_t)sceKernelGetDirectMemorySize(), free_b = dm_free();
    *total_mb = (float)(total >> 20);
    *used_mb = (float)((total - free_b) >> 20);
    *proc_mb = *used_mb;
}

void plat_process_memory(uint64_t *resident, uint64_t *private_bytes) {
    *resident = *private_bytes = ps5_backed_bytes();
}

// Linux's memory-pressure inputs, from direct memory (DKB): no swap.
int plat_mem_avail(uint64_t *avail, uint64_t *swap_free, uint64_t *total, int *has_swap) {
    int64_t t = (int64_t)sceKernelGetDirectMemorySize();
    if (avail) *avail = dm_free();
    if (swap_free) *swap_free = 0;
    if (total) *total = t > 0 ? (uint64_t)t : 0;
    if (has_swap) *has_swap = 0;
    return t > 0;
}

int plat_mem_trim(void) { return 0; }

// The commit charge (DKB): the window's backed memory, and direct memory in use against all of it.
void plat_commit_info(double *proc_mb, double *used_mb, double *limit_mb) {
    uint64_t total = (uint64_t)sceKernelGetDirectMemorySize();
    *proc_mb = (double)(ps5_backed_bytes() >> 20);
    *used_mb = (double)((total - dm_free()) >> 20);
    *limit_mb = (double)(total >> 20);
}

// Windows only (VirtualQuery, QueryWorkingSetEx): nothing here.
void plat_mem_walk(void (*fn)(uint64_t base, uint64_t size, int kind, void *arg), void *arg) { (void)fn, (void)arg; }
void plat_vm_stats(PlatVmStat out[PLAT_VM_N]) { memset(out, 0, PLAT_VM_N * sizeof *out); }

// No per-thread CPU clocks by name here.
int64_t plat_threads_cpu_ns_named(const char *name) {
    (void)name;
    return -1;
}
