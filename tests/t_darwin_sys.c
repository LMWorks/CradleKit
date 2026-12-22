// SPDX-License-Identifier: GPL-3.0-or-later
// macOS backend: the process, child processes, the executable and its modules, the user's environment, signal
// handlers kept across a library's start and the machine load counters.
#ifdef __APPLE__
#include <signal.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "platform.h"
#include "t.h"

static void handler_a(int sig) { (void)sig; }

static void process(void) {
    T_CHECK(plat_process_id() == (uint32_t)getpid());
    T_CHECK(plat_process_alive(plat_process_id()));
    T_CHECK(plat_process_cpu_ns() > 0);
    uint64_t up = plat_process_uptime_ns();
    T_CHECK(up > 0 && up < 3600ull * 1000000000ull);
    T_CHECK(plat_setenv("CRADLEKIT_TEST_X", "1"));
    char v[16];
    T_EQ_U64(plat_getenv("CRADLEKIT_TEST_X", v, sizeof v), 1);
    T_CHECK(!strcmp(v, "1"));
    T_CHECK(plat_setenv("CRADLEKIT_TEST_X", ""));   // empty removes
    T_EQ_U64(plat_getenv("CRADLEKIT_TEST_X", v, sizeof v), 0);
    T_CHECK(getenv("CRADLEKIT_TEST_X") == NULL);
    uint8_t r[32] = {0}, z[32] = {0};
    T_CHECK(plat_random(r, sizeof r) && memcmp(r, z, sizeof r));
    struct tm tm;
    T_CHECK(plat_gmtime(0, &tm) && tm.tm_year == 70);
    T_CHECK(!plat_gmtime(PLAT_TIME_MAX + 1, &tm) && !plat_localtime(-1, &tm));
    T_CHECK(plat_localtime(1700000000, &tm));
    plat_local_time(&tm);
    T_CHECK(tm.tm_year >= 125);
    (void)plat_tz_west();
    char zone[128];
    if (plat_time_zone(zone, sizeof zone)) T_CHECK(strchr(zone, '/') || !strcmp(zone, "UTC"));
}

static void child(void) {
    uint32_t err = 0;
    PlatChild *c = plat_child_start("/bin/cat", NULL, &err);
    T_CHECK(c != NULL && err == 0);
    if (c) {
        T_CHECK(plat_child_write(c, "ping\n", 5));
        char buf[16] = {0};
        long got = 0;
        while (got < 5) {
            long k = plat_child_read(c, buf + got, sizeof buf - 1 - (size_t)got);
            if (k <= 0) break;
            got += k;
        }
        T_EQ_U64(got, 5);
        T_CHECK(!strcmp(buf, "ping\n"));
        plat_child_stop(c);
    }
    T_CHECK(plat_child_start("/nonexistent/prog", "x", &err) == NULL && err != 0);
    // This executable again, with a switch that makes main answer at once
    char out[256];
    int code = plat_run_self("CRADLEKIT_TEST_RUN_SELF", "yes", out, sizeof out, 10000);
    T_EQ_U64(code, 7);
    T_CHECK(strstr(out, "run-self child") != NULL);
}

static void modules(void) {
    char path[1024], name[256];
    T_CHECK(plat_exe_path(path, sizeof path) && strstr(path, "t_darwin_sys"));
    uintptr_t base = plat_exe_base(), b2 = 0;
    T_CHECK(base != 0 && base == plat_exe_base());
    T_CHECK(plat_module_of((uintptr_t)modules, name, sizeof name, &b2) && b2 == base && !strcmp(name, "t_darwin_sys"));
    T_CHECK(plat_module_of((uintptr_t)strlen, name, sizeof name, &b2) && b2 != base);
    T_CHECK(!plat_module_of(0x10, name, sizeof name, &b2));
    void *lib = plat_lib_open("/usr/lib/libSystem.B.dylib");
    T_CHECK(lib && plat_lib_sym(lib, "getpid"));
    T_CHECK(plat_lib_open("/nonexistent.dylib") == NULL && plat_lib_sym(NULL, "x") == NULL);
    T_CHECK(plat_os_version(name, sizeof name) && !strncmp(name, "macOS ", 6));
    const char *loc = plat_user_locale();
    T_CHECK(loc && !strchr(loc, '_'));   // BCP-47, "en-GB" not "en_GB"
    T_CHECK(plat_ui_language() != NULL);
    T_CHECK(plat_font_path("ja", path, sizeof path) && plat_file_exists(path));
    T_CHECK(plat_font_path("zh-Hans", path, sizeof path) && plat_file_exists(path));
    T_CHECK(!plat_font_path("xx", path, sizeof path));
    (void)plat_stderr_path(path, sizeof path);
    T_CHECK(plat_clipboard_set("x") == 0);   // no hook: nothing to call
}

static void handlers(void) {
    PlatHandlers *h = plat_handlers_save();
    T_CHECK(h != NULL);
    signal(SIGUSR1, handler_a);   // a library takes one
    T_EQ_U64(plat_handlers_restore(h), 1);
    struct sigaction now;
    sigaction(SIGUSR1, NULL, &now);
    T_CHECK(now.sa_handler == SIG_DFL);
}

static void load(void) {
    PlatLoad *l = plat_load_open(NULL, -1);
    T_CHECK(l != NULL);
    float tot, proc, temp, gpu, vram;
    plat_cpu_load(l, &tot, &proc, &temp);
    T_CHECK(tot == -1 && proc == -1);   // the first call has nothing to compare with
    for (volatile int i = 0; i < 20000000; i++) {}
    // macOS rate-limits the host's tick counters: after a few reads they stand still for about a second, and a load
    // over no ticks is -1
    for (int i = 0; i < 40 && tot < 0; i++) {
        plat_sleep_ms(50);
        plat_cpu_load(l, &tot, &proc, &temp);
    }
    T_CHECK(tot >= 0 && tot <= 100.5f && proc >= 0);
    plat_gpu_load(l, &gpu, &vram);
    T_CHECK(gpu == -1 && vram == -1);
    plat_load_close(l);
    float used, total, pm;
    plat_mem_info(&used, &total, &pm);
    T_CHECK(total > 0 && used > 0 && used <= total && pm > 0);
    uint64_t res, priv;
    plat_process_memory(&res, &priv);
    T_CHECK(res > 0 && priv > 0);
    double cp, cu, cl;
    plat_commit_info(&cp, &cu, &cl);
    T_CHECK(cp > 0 && cu == -1 && cl == -1);
    uint64_t a, s, t;
    int sw;
    T_CHECK(plat_mem_avail(&a, &s, &t, &sw) == 0 && plat_mem_trim() == 0);
    PlatVmStat vs[PLAT_VM_N];
    plat_vm_stats(vs);
    T_EQ_U64(vs[PLAT_VM_PROTECT].calls, 0);
    T_EQ_U64(plat_gpu_vram_mib(0x106b, 0, NULL), 0);
    T_CHECK(plat_threads_cpu_ns_named("no-such-thread-name") == -1);
}

int main(void) {
    if (getenv("CRADLEKIT_TEST_RUN_SELF")) {
        printf("run-self child\n");
        return 7;
    }
    process();
    child();
    modules();
    handlers();
    load();
    return T_DONE();
}
#else
int main(void) { return 0; }
#endif
