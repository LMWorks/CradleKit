// SPDX-License-Identifier: GPL-3.0-or-later
// From Orbitals runtime/platform/darwin_sys.c @ c7036a4 (+ working tree 2026-11-29) and DKB Recomp runtime/platform/darwin.c @ 465a0f1.
// macOS implementation of platform.h: process, child processes, desktop, libraries, machine load and desktop shortcut
// (the parts: darwin_int.h). Mach task and host statistics, sysctl and libproc stand in for Linux's /proc and sysfs;
// Core Foundation gives the user's languages.
#define _DARWIN_C_SOURCE
#include <CoreFoundation/CoreFoundation.h>
#include <crt_externs.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <libproc.h>
#include <limits.h>
#include <mach-o/dyld.h>
#include <mach/mach.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <spawn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include "platform.h"
#include "darwin_int.h"
extern char **environ;

const char *darwin_env(const char *suffix) {
    char name[128];
    const char *prefix = plat_config.env_prefix ? plat_config.env_prefix : "";
    if (snprintf(name, sizeof name, "%s%s", prefix, suffix) >= (int)sizeof name) return NULL;
    return getenv(name);
}

// Looked up once: dyld's dladdr searches the image's symbols (findClosestSymbol) on every call, and the replay calls
// this for each render pass that ends (vk_tex_alias.c gpu_wrote). Uncached it took 61 % of the replay thread at the
// title, the 60 ms "replay" of each frame (28/11/2026, sample of an M4 run).
uintptr_t plat_exe_base(void) {
    static uintptr_t base;
    uintptr_t b = __atomic_load_n(&base, __ATOMIC_RELAXED);
    if (!b) {
        Dl_info d;
        b = dladdr((void *)plat_exe_base, &d) ? (uintptr_t)d.dli_fbase : 0;
        __atomic_store_n(&base, b, __ATOMIC_RELAXED);
    }
    return b;
}

int plat_module_of(uintptr_t addr, char *name, size_t cap, uintptr_t *base) {
    Dl_info d;
    if (!dladdr((void *)addr, &d) || !d.dli_fname) return 0;
    const char *n = strrchr(d.dli_fname, '/');
    *base = (uintptr_t)d.dli_fbase;
    return snprintf(name, cap, "%s", n ? n + 1 : d.dli_fname) < (int)cap;
}

// _NSGetExecutablePath may give a path through a symbolic link or with ".." in it: resolved.
int plat_exe_path(char *out, size_t cap) {
    char tmp[PATH_MAX], real[PATH_MAX];
    uint32_t size = sizeof tmp;
    if (_NSGetExecutablePath(tmp, &size)) return 0;
    const char *p = realpath(tmp, real) ? real : tmp;
    return snprintf(out, cap, "%s", p) < (int)cap;
}

size_t plat_getenv(const char *name, char *out, size_t cap) {
    const char *v = getenv(name);
    size_t n = v ? strlen(v) : 0;
    if (!n || n >= cap) return 0;
    memcpy(out, v, n + 1);
    return n;
}

// The thread's Mach port name: unique in the task while the thread lives, and what thread_info takes
// (plat_thread_cpu_ns). Cached per thread: every recursive mutex asks at each lock.
uint32_t plat_thread_id(void) {
    static _Thread_local uint32_t id;
    if (!id) id = (uint32_t)pthread_mach_thread_np(pthread_self());
    return id;
}

// /etc/localtime is a link to /var/db/timezone/zoneinfo/<name>.
int plat_time_zone(char *out, size_t cap) {
    char link[256];
    ssize_t n = readlink("/etc/localtime", link, sizeof link - 1);
    if (n <= 0) return 0;
    link[n] = 0;
    const char *z = strstr(link, "zoneinfo/");
    if (!z || strlen(z + 9) >= cap) return 0;
    strcpy(out, z + 9);
    return 1;
}

static void cf_string(CFStringRef s, char *out, size_t cap) {
    if (!s || !CFStringGetCString(s, out, (CFIndex)cap, kCFStringEncodingUTF8)) out[0] = 0;
}

// The first of the user's preferred languages ("zh-Hans-CN", "pt-BR"): what System Settings orders, not LANG, which
// an app started from the Finder does not get.
const char *plat_ui_language(void) {
    static char tag[64];
    if (!tag[0]) {
        CFArrayRef langs = CFLocaleCopyPreferredLanguages();
        if (langs) {
            if (CFArrayGetCount(langs) > 0) cf_string((CFStringRef)CFArrayGetValueAtIndex(langs, 0), tag, sizeof tag);
            CFRelease(langs);
        }
    }
    return tag;
}

// The region's format: the current locale ("en_GB") as a BCP-47 tag ("en-GB").
const char *plat_user_locale(void) {
    static char tag[64];
    if (!tag[0]) {
        CFLocaleRef l = CFLocaleCopyCurrent();
        if (l) {
            cf_string(CFLocaleGetIdentifier(l), tag, sizeof tag);
            CFRelease(l);
        }
        for (char *p = tag; *p; p++)
            if (*p == '_') *p = '-';
            else if (*p == '@') *p = 0;
    }
    return tag;
}

// Fonts every macOS install has in /System/Library/Fonts, each covering its language's script (PingFang lives in a
// downloadable asset whose folder name changes; Hiragino Sans GB and STHeiti do not). PingFang.ttc stays last, where
// older systems kept it.
int plat_font_path(const char *lang, char *out, size_t cap) {
    static const struct { const char *lang, *path; } files[] = {
        {"ja", "/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc"},
        {"ko", "/System/Library/Fonts/AppleSDGothicNeo.ttc"},
        {"zh-Hans", "/System/Library/Fonts/Hiragino Sans GB.ttc"},
        {"zh-Hans", "/System/Library/Fonts/STHeiti Medium.ttc"},
        {"zh-Hans", "/System/Library/Fonts/PingFang.ttc"},
        {"zh-Hant", "/System/Library/Fonts/STHeiti Medium.ttc"},
        {"zh-Hant", "/System/Library/Fonts/PingFang.ttc"},
        {"th", "/System/Library/Fonts/Supplemental/Thonburi.ttc"},
        {"th", "/System/Library/Fonts/ThonburiUI.ttc"},
    };
    for (size_t i = 0; i < sizeof files / sizeof *files; i++)
        if (!strcmp(lang, files[i].lang) && plat_file_exists(files[i].path))
            return snprintf(out, cap, "%s", files[i].path) < (int)cap;
    return 0;
}

// "macOS 26.1 (25B78)"; 0 when the system gives no version.
int plat_os_version(char *out, size_t cap) {
    char ver[64] = "", build[64] = "";
    size_t n = sizeof ver;
    if (sysctlbyname("kern.osproductversion", ver, &n, NULL, 0)) ver[0] = 0;
    n = sizeof build;
    if (sysctlbyname("kern.osversion", build, &n, NULL, 0)) build[0] = 0;
    if (ver[0] && build[0]) return snprintf(out, cap, "macOS %s (%s)", ver, build) < (int)cap;
    if (ver[0]) return snprintf(out, cap, "macOS %s", ver) < (int)cap;
    return 0;
}

int plat_stderr_path(char *out, size_t cap) {
    struct stat st;
    char path[PATH_MAX];
    if (fstat(2, &st) || !S_ISREG(st.st_mode) || fcntl(2, F_GETPATH, path) == -1) return 0;
    return snprintf(out, cap, "%s", path) < (int)cap;
}

// ---- process

void plat_exit(int code) {
    fflush(stdout);
    fflush(stderr);
    _exit(code);
}

int plat_setenv(const char *name, const char *value) {
    return (value && *value ? setenv(name, value, 1) : unsetenv(name)) == 0;   // empty removes, as _putenv_s on Windows
}

uint32_t plat_process_id(void) { return (uint32_t)getpid(); }

int plat_process_alive(uint32_t pid) {
    if (!pid || pid > (uint32_t)INT32_MAX) return 0;
    return kill((pid_t)pid, 0) == 0 || errno == EPERM;
}

uint64_t plat_process_cpu_ns(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &t)) return 0;
    return (uint64_t)t.tv_sec * 1000000000u + (uint64_t)t.tv_nsec;
}

// PROC_PIDTBSDINFO has the wall-clock start time; the uptime is the wall clock since.
uint64_t plat_process_uptime_ns(void) {
    struct proc_bsdinfo pb;
    if (proc_pidinfo(getpid(), PROC_PIDTBSDINFO, 0, &pb, sizeof pb) != (int)sizeof pb) return 0;
    uint64_t start = (uint64_t)pb.pbi_start_tvsec * 1000000000u + (uint64_t)pb.pbi_start_tvusec * 1000u;
    uint64_t now = plat_unix_time_ns();
    return now > start ? now - start : 0;
}

uint64_t plat_unix_time_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_REALTIME, &t);
    return (uint64_t)t.tv_sec * 1000000000u + (uint64_t)t.tv_nsec;
}

void plat_local_time(struct tm *out) {
    time_t t = time(NULL);
    localtime_r(&t, out);
}

// PLAT_TIME_MAX: the range of the Windows CRT's localtime_s and gmtime_s (1970 to 3000), which macOS exceeds: the
// game's time service reports times outside it as invalid on both hosts.
int plat_localtime(int64_t unix_s, struct tm *out) {
    time_t t = (time_t)unix_s;
    return unix_s >= 0 && unix_s <= PLAT_TIME_MAX && localtime_r(&t, out) != NULL;
}

int plat_gmtime(int64_t unix_s, struct tm *out) {
    time_t t = (time_t)unix_s;
    return unix_s >= 0 && unix_s <= PLAT_TIME_MAX && gmtime_r(&t, out) != NULL;
}

long plat_tz_west(void) {
    tzset();
    return timezone;
}

static void cloexec(int fd) { fcntl(fd, F_SETFD, fcntl(fd, F_GETFD) | FD_CLOEXEC); }

int plat_run_self(const char *env_name, const char *env_value, char *out, size_t cap, uint32_t timeout_ms) {
    char exe[PATH_MAX];
    if (!plat_exe_path(exe, sizeof exe)) return -1;
    int p[2];
    if (pipe(p)) return -1;   // macOS has no pipe2
    cloexec(p[0]);
    cloexec(p[1]);
    posix_spawn_file_actions_t fa;
    posix_spawn_file_actions_init(&fa);
    posix_spawn_file_actions_adddup2(&fa, p[1], 1);
    posix_spawn_file_actions_adddup2(&fa, p[1], 2);
    // The child's environment is a copy with env_name set: setenv here could race getenv on other threads.
    size_t ne = 0, nl = strlen(env_name);
    while (environ[ne]) ne++;
    char **envp = calloc(ne + 2, sizeof *envp);
    char *entry = malloc(nl + strlen(env_value) + 2);
    pid_t pid;
    int e = -1;
    if (envp && entry) {
        snprintf(entry, nl + strlen(env_value) + 2, "%s=%s", env_name, env_value);
        size_t k = 0;
        for (size_t i = 0; i < ne; i++)
            if (strncmp(environ[i], env_name, nl) || environ[i][nl] != '=') envp[k++] = environ[i];
        envp[k] = entry;
        e = posix_spawn(&pid, exe, &fa, NULL, *_NSGetArgv(), envp);
    }
    free(envp);
    free(entry);
    posix_spawn_file_actions_destroy(&fa);
    close(p[1]);
    if (e) {
        close(p[0]);
        return -1;
    }
    int fl = fcntl(p[0], F_GETFL, 0);
    if (fl >= 0) fcntl(p[0], F_SETFL, fl | O_NONBLOCK);
    uint64_t now = plat_now_ns();
    uint64_t tns = (uint64_t)timeout_ms * 1000000ull;
    uint64_t end = timeout_ms ? (tns > UINT64_MAX - now ? UINT64_MAX : now + tns) : 0;
    size_t len = 0;
    char sink[512];
    int timed_out = 0;
    for (;;) {
        int wait_ms = -1;
        if (timeout_ms) {
            uint64_t cur = plat_now_ns();
            if (cur >= end) { timed_out = 1; break; }
            uint64_t rem = (end - cur + 999999ull) / 1000000ull;
            wait_ms = rem > (uint64_t)INT_MAX ? INT_MAX : (int)rem;
        }
        struct pollfd pfd = {.fd = p[0], .events = POLLIN};
        int pr = poll(&pfd, 1, wait_ms);
        if (pr < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (pr == 0) { timed_out = 1; break; }
        int eof = 0;
        for (;;) {
            ssize_t k = len + 1 < cap ? read(p[0], out + len, cap - 1 - len) : read(p[0], sink, sizeof sink);
            if (k > 0) {
                if (len + 1 < cap) len += (size_t)k;
                continue;
            }
            if (k == 0) { eof = 1; break; }
            if (errno == EINTR) continue;
            if (errno == EAGAIN || errno == EWOULDBLOCK) break;
            eof = 1;
            break;
        }
        if (eof) break;
    }
    if (cap) out[len] = 0;
    close(p[0]);
    int status = 0;
    if (timed_out) {
        kill(pid, SIGKILL);
        while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
    } else {
        for (;;) {
            pid_t w = waitpid(pid, &status, timeout_ms ? WNOHANG : 0);
            if (w == pid) break;
            if (w < 0) {
                if (errno == EINTR) continue;
                break;
            }
            if (plat_now_ns() >= end) {
                kill(pid, SIGKILL);
                while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
                break;
            }
            plat_sleep_ms(10);
        }
    }
    return WIFEXITED(status) ? WEXITSTATUS(status) : 128 + (WIFSIGNALED(status) ? WTERMSIG(status) : 0);
}

int plat_random(void *out, size_t n) {
    arc4random_buf(out, n);   // the kernel's generator; cannot fail
    return 1;
}

// ---- child processes

struct PlatChild {
    pid_t pid;
    int in, out;
};

PlatChild *plat_child_start(const char *exe, const char *arg, uint32_t *err) {
    if (err) *err = 0;
    int in[2], out[2];
    if (pipe(in)) {
        if (err) *err = (uint32_t)errno;
        return NULL;
    }
    cloexec(in[0]);
    cloexec(in[1]);
    if (pipe(out)) {
        if (err) *err = (uint32_t)errno;
        close(in[0]), close(in[1]);
        return NULL;
    }
    cloexec(out[0]);
    cloexec(out[1]);
    posix_spawn_file_actions_t fa;
    posix_spawn_file_actions_init(&fa);
    posix_spawn_file_actions_adddup2(&fa, in[0], 0);
    posix_spawn_file_actions_adddup2(&fa, out[1], 1);
    posix_spawn_file_actions_addopen(&fa, 2, "/dev/null", O_WRONLY, 0);
    char *argv[] = {(char *)exe, (char *)arg, NULL};
    pid_t pid;
    int e = posix_spawn(&pid, exe, &fa, NULL, argv, environ);
    posix_spawn_file_actions_destroy(&fa);
    close(in[0]);
    close(out[1]);
    if (e) {
        close(in[1]), close(out[0]);
        if (err) *err = (uint32_t)e;
        return NULL;
    }
    PlatChild *c = malloc(sizeof *c);
    if (!c) {
        kill(pid, SIGKILL);
        waitpid(pid, NULL, 0);
        close(in[1]), close(out[0]);
        return NULL;
    }
    c->pid = pid, c->in = in[1], c->out = out[0];
    return c;
}

void plat_child_stop(PlatChild *c) {
    if (!c) return;
    close(c->in);
    close(c->out);
    kill(c->pid, SIGKILL);
    waitpid(c->pid, NULL, 0);
    free(c);
}

int plat_child_write(PlatChild *c, const void *data, size_t n) {
    const uint8_t *p = data;
    while (n) {
        ssize_t k = write(c->in, p, n);
        if (k < 0 && errno == EINTR) continue;
        if (k <= 0) return 0;
        p += k, n -= (size_t)k;
    }
    return 1;
}

long plat_child_read(PlatChild *c, void *buf, size_t cap) {
    ssize_t k;
    do k = read(c->out, buf, cap);
    while (k < 0 && errno == EINTR);
    return (long)k;
}

// ---- desktop (plat_clipboard_set is common.c's, through the application's hook)

static void reap_main(void *arg) { waitpid((pid_t)(intptr_t)arg, NULL, 0); }

// open(1) hands the folder to the Finder; it runs detached, so a slow answer does not hold up the caller, and a
// thread of its own reaps it so it does not stay a zombie.
int plat_open_folder(const char *path) {
    struct stat st;
    if (stat(path, &st) || !S_ISDIR(st.st_mode)) return 0;
    char *argv[] = {"/usr/bin/open", (char *)path, NULL};
    pid_t pid;
    if (posix_spawn(&pid, "/usr/bin/open", NULL, NULL, argv, environ)) return 0;
    plat_thread_spawn(reap_main, (void *)(intptr_t)pid, "reap", 64 << 10);
    return 1;
}

// ---- dynamic libraries

// dlopen looks for a bare name in the current directory too, so it only ever gets a path here: a library shipped with
// the application first (its rpaths, then the executable's folder), then the system's.
void *plat_lib_open(const char *name) {
    if (strchr(name, '/')) return dlopen(name, RTLD_NOW | RTLD_LOCAL);
    char path[PATH_MAX];
    void *lib = NULL;
    if (snprintf(path, sizeof path, "@rpath/%s", name) < (int)sizeof path) lib = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    char *leaf = !lib && plat_exe_path(path, sizeof path) ? strrchr(path, '/') : NULL;
    if (leaf) {
        size_t cap = sizeof path - (size_t)(++leaf - path);
        if (snprintf(leaf, cap, "%s", name) < (int)cap) lib = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    }
    if (!lib && snprintf(path, sizeof path, "/usr/lib/%s", name) < (int)sizeof path)
        lib = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    return lib;
}
void *plat_lib_sym(void *lib, const char *name) { return lib ? dlsym(lib, name) : NULL; }

// The faults darwin_mem.c handles and every other signal, so whichever a library takes is given back.
struct PlatHandlers { struct sigaction sa[NSIG]; uint8_t ok[NSIG]; };

PlatHandlers *plat_handlers_save(void) {
    PlatHandlers *h = calloc(1, sizeof *h);
    if (!h) return NULL;
    for (int s = 1; s < NSIG; s++) h->ok[s] = s != SIGKILL && s != SIGSTOP && !sigaction(s, NULL, &h->sa[s]);
    return h;
}

int plat_handlers_restore(PlatHandlers *h) {
    if (!h) return 0;
    int n = 0;
    for (int s = 1; s < NSIG; s++) {
        struct sigaction now;
        if (!h->ok[s] || sigaction(s, NULL, &now)) continue;
        int same = (now.sa_flags & SA_SIGINFO) == (h->sa[s].sa_flags & SA_SIGINFO) &&
                   ((now.sa_flags & SA_SIGINFO) ? now.sa_sigaction == h->sa[s].sa_sigaction
                                                : now.sa_handler == h->sa[s].sa_handler);
        if (same) continue;
        if (!sigaction(s, &h->sa[s], NULL)) n++;
    }
    free(h);
    return n;
}

// ---- machine load: Mach host statistics for the CPU and memory, sysctl for the installed memory. An unprivileged
// process sees neither the CPU temperature nor the GPU's load on macOS: those stay -1.

struct PlatLoad {
    uint64_t busy, total;   // the previous call's CPU ticks, summed over the processors; total 0 before the first
    uint64_t proc_ns, wall_ns;
};

// Apple GPUs share the machine's memory and have none carved out by the firmware.
uint64_t plat_gpu_vram_mib(uint32_t vendor, uint32_t device, const uint8_t *luid) {
    (void)vendor, (void)device, (void)luid;
    return 0;
}

PlatLoad *plat_load_open(const uint8_t *gpu_luid, int pci_bus) {
    (void)gpu_luid, (void)pci_bus;
    return calloc(1, sizeof(PlatLoad));
}

void plat_load_close(PlatLoad *l) { free(l); }

void plat_cpu_load(PlatLoad *l, float *total_pct, float *proc_pct, float *temp_c) {
    *total_pct = *proc_pct = *temp_c = -1;
    if (!l) return;
    host_cpu_load_info_data_t ci;
    mach_msg_type_number_t n = HOST_CPU_LOAD_INFO_COUNT;
    if (host_statistics(mach_host_self(), HOST_CPU_LOAD_INFO, (host_info_t)&ci, &n) != KERN_SUCCESS) return;
    uint64_t total = 0;
    for (int i = 0; i < CPU_STATE_MAX; i++) total += ci.cpu_ticks[i];
    uint64_t busy = total - ci.cpu_ticks[CPU_STATE_IDLE];
    uint64_t pns = plat_process_cpu_ns(), now = plat_now_ns();
    if (l->total && total > l->total && now > l->wall_ns) {
        *total_pct = (float)(100.0 * (double)(busy - l->busy) / (double)(total - l->total));
        // the process time in ns over the wall time of every processor, as Linux's (jiffies summed over the CPUs)
        *proc_pct = (float)(100.0 * (double)(pns - l->proc_ns) / (double)(now - l->wall_ns) / (double)plat_cpu_count());
    }
    l->busy = busy, l->total = total, l->proc_ns = pns, l->wall_ns = now;
}

void plat_gpu_load(PlatLoad *l, float *load_pct, float *vram_used_mb) {
    (void)l;
    *load_pct = *vram_used_mb = -1;
}

// Used: what Activity Monitor calls memory used (app memory, wired, compressed).
void plat_mem_info(float *used_mb, float *total_mb, float *proc_mb) {
    *used_mb = *total_mb = *proc_mb = -1;
    uint64_t total = 0;
    size_t sz = sizeof total;
    if (!sysctlbyname("hw.memsize", &total, &sz, NULL, 0) && total) {
        *total_mb = (float)(total >> 20);
        vm_statistics64_data_t vm;
        mach_msg_type_number_t n = HOST_VM_INFO64_COUNT;
        if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t)&vm, &n) == KERN_SUCCESS) {
            uint64_t app = vm.internal_page_count > vm.purgeable_count ? vm.internal_page_count - vm.purgeable_count : 0;
            uint64_t used = (app + vm.wire_count + vm.compressor_page_count) * (uint64_t)vm_kernel_page_size;
            *used_mb = (float)(used >> 20);
        }
    }
    uint64_t resident, private_bytes;
    plat_process_memory(&resident, &private_bytes);
    if (resident) *proc_mb = (float)(resident >> 20);
}

// The memory-pressure policy (vk_mem_pressure.c) is Linux only, and so is malloc_trim.
int plat_mem_avail(uint64_t *avail, uint64_t *swap_free, uint64_t *total, int *has_swap) {
    (void)avail, (void)swap_free, (void)total, (void)has_swap;
    return 0;
}

int plat_mem_trim(void) { return 0; }

// Private: the physical footprint, what Activity Monitor shows as the process's memory.
void plat_process_memory(uint64_t *resident, uint64_t *private_bytes) {
    *resident = *private_bytes = 0;
    mach_task_basic_info_data_t bi;
    mach_msg_type_number_t n = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, (task_info_t)&bi, &n) == KERN_SUCCESS)
        *resident = bi.resident_size;
    task_vm_info_data_t vi;
    n = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&vi, &n) == KERN_SUCCESS)
        *private_bytes = vi.phys_footprint;
}

// macOS has no commit limit and no global commit counter; the process's footprint still makes sense.
void plat_commit_info(double *proc_mb, double *used_mb, double *limit_mb) {
    *proc_mb = *used_mb = *limit_mb = -1;
    uint64_t resident, private_bytes;
    plat_process_memory(&resident, &private_bytes);
    if (private_bytes) *proc_mb = (double)(private_bytes >> 20);
}

// CPU time (user + system) of this task's threads with that name (THREAD_EXTENDED_INFO), summed; -1 when none.
int64_t plat_threads_cpu_ns_named(const char *name) {
    thread_act_array_t th;
    mach_msg_type_number_t nth;
    if (task_threads(mach_task_self(), &th, &nth) != KERN_SUCCESS) return -1;
    int64_t total = -1;
    for (mach_msg_type_number_t i = 0; i < nth; i++) {
        thread_extended_info_data_t ei;
        mach_msg_type_number_t n = THREAD_EXTENDED_INFO_COUNT;
        if (thread_info(th[i], THREAD_EXTENDED_INFO, (thread_info_t)&ei, &n) == KERN_SUCCESS &&
            !strncmp(ei.pth_name, name, sizeof ei.pth_name))
            total = (total < 0 ? 0 : total) + (int64_t)(ei.pth_user_time + ei.pth_system_time);
        mach_port_deallocate(mach_task_self(), th[i]);
    }
    vm_deallocate(mach_task_self(), (vm_address_t)th, nth * sizeof *th);
    return total;
}

// ---- desktop shortcut: a .command file on the desktop, which the Finder opens in Terminal with a double click; it
// starts the program in its folder and closes its window's shell when the program ends.
int plat_desktop_shortcut(const char *name, const char *exe, const char *dir, char *out, size_t cap) {
    const char *home = getenv("HOME");
    if (!home || strpbrk(exe, "'") || strpbrk(dir, "'")) return 0;   // single-quoted in the script below
    char path[PATH_MAX];
    if (snprintf(path, sizeof path, "%s/Desktop/%s.command", home, name) >= (int)sizeof path) return 0;
    FILE *f = fopen(path, "w");
    if (!f) return 0;
    int ok = fprintf(f, "#!/bin/sh\ncd '%s' && exec '%s'\n", dir, exe) > 0;
    ok = !fclose(f) && ok;
    if (!ok || chmod(path, 0755)) {
        unlink(path);
        return 0;
    }
    if (out && cap) snprintf(out, cap, "%s", path);
    return 1;
}
