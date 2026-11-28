// SPDX-License-Identifier: GPL-3.0-or-later
// The Linux backend's files, file system, processes and environment without a game, in a folder of its own under
// plat_temp_dir (removed at the end): whole-file and atomic writes, cache writes, the clean-up of torn atomic writes,
// locks, appends, positional reads, plat_fs_* (kinds, never-replacing renames, links, read-only entries), child
// processes, signal handler save and restore, the environment and the machine-load calls.
#ifdef __linux__
#define _GNU_SOURCE
#include <errno.h>
#include <signal.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "platform.h"
#include "t.h"

static char dir[PLAT_PATH_MAX];

static const char *at(const char *name) {
    static char buf[4][PLAT_PATH_MAX * 2];
    static int k;
    char *b = buf[k++ & 3];
    snprintf(b, sizeof buf[0], "%s/%s", dir, name);
    return b;
}

static int count_cb(const char *name, void *ctx) {
    (void)name;
    ++*(int *)ctx;
    return 1;
}

typedef struct { int files, dirs, links; uint64_t bytes; } Listing;
static int list_cb(const char *name, int kind, uint64_t size, void *ctx) {
    (void)name;
    Listing *l = ctx;
    if (kind == PLAT_FS_FILE) l->files++, l->bytes += size;
    else if (kind == PLAT_FS_DIR) l->dirs++;
    else if (kind == PLAT_FS_LINK) l->links++;
    return 1;
}

static PlatAppend *app;
static void appender(void *arg) {
    char line[100];
    memset(line, 'a' + (int)(intptr_t)arg, sizeof line);
    for (int i = 0; i < 200; i++) plat_append_write(app, line, sizeof line);
}

static void files(void) {
    char tmp[PLAT_PATH_MAX];
    T_CHECK(plat_temp_dir(tmp, sizeof tmp) && tmp[0] == '/' && (strlen(tmp) == 1 || tmp[strlen(tmp) - 1] != '/'));
    snprintf(dir, sizeof dir, "%s/cradlekit-fs-%u", tmp, plat_process_id());
    plat_file_mkdir_p(at("a/b/c"));
    T_CHECK(plat_dir_exists(at("a/b/c")));
    T_CHECK(!plat_file_exists(at("a/b/c")));
    char full[PLAT_PATH_MAX];
    T_CHECK(plat_full_path("x/y", full, sizeof full) && full[0] == '/' && strstr(full, "/x/y"));
    T_CHECK(!plat_full_path("x/y", full, 3));

    const char *f = at("one.bin");
    T_CHECK(plat_file_write(f, "hello", 5));
    T_CHECK(plat_file_exists(f));
    uint64_t n = 0;
    uint8_t *d = plat_file_read(f, &n);
    T_CHECK(d && n == 5 && !memcmp(d, "hello", 6));   // NUL after the last byte
    free(d);
    T_EQ_U64(plat_file_size(f), 5);
    T_CHECK(plat_file_size(at("missing")) == -1);
    T_CHECK(plat_file_read(at("missing"), &n) == NULL);
    T_CHECK(plat_file_write(at("empty"), "", 0));
    T_CHECK(plat_file_read(at("empty"), &n) == NULL);   // empty: NULL

    // atomic: no temporary left behind; the clean-up deletes only those of dead processes
    T_CHECK(plat_file_write_atomic(f, "world!", 6));
    d = plat_file_read(f, &n);
    T_CHECK(d && n == 6 && !memcmp(d, "world!", 6));
    free(d);
    int tmps = 0;
    plat_file_list(dir, ".tmp", count_cb, &tmps);
    T_EQ_U64(tmps, 0);
    char stale[PLAT_PATH_MAX * 2], mine[PLAT_PATH_MAX * 2];
    snprintf(stale, sizeof stale, "%s.999999999.7.tmp", f);
    snprintf(mine, sizeof mine, "%s.%u.7.tmp", f, plat_process_id());
    T_CHECK(plat_file_write(stale, "x", 1) && plat_file_write(mine, "x", 1));
    T_EQ_U64(plat_file_atomic_cleanup(f), 1);
    T_CHECK(!plat_file_exists(stale) && plat_file_exists(mine));
    plat_file_delete(mine);
    T_CHECK(!plat_file_exists(mine));

    T_CHECK(plat_file_write_cache(at("cache"), "abc", 3));
    T_EQ_U64(plat_file_size(at("cache")), 3);
    T_CHECK(plat_file_write(at("cache.new"), "abcd", 4));
    T_CHECK(plat_file_replace_cache(at("cache.new"), at("cache")));
    T_EQ_U64(plat_file_size(at("cache")), 4);
    T_CHECK(plat_file_write(at("r.new"), "xy", 2));
    T_CHECK(plat_file_replace(at("r.new"), f));
    T_EQ_U64(plat_file_size(f), 2);
    T_CHECK(plat_file_flush(f));
    T_CHECK(plat_file_truncate(f, 1000));
    T_EQ_U64(plat_file_size(f), 1000);
    FILE *fp = fopen(at("stdio"), "wb");
    T_CHECK(fp && fwrite("abc", 1, 3, fp) == 3 && plat_file_sync(fp));
    T_CHECK(fp && plat_fseek64(fp, 0, SEEK_END) == 0 && plat_ftell64(fp) == 3);
    if (fp) fclose(fp);

    // read-only: kept as it is by the atomic write (as on Windows), unless this process is root
    T_CHECK(plat_file_set_readonly(f, 1));
    if (geteuid()) {
        T_CHECK(!plat_file_write_atomic(f, "zz", 2));
        T_EQ_U64(plat_file_size(f), 1000);
    }
    T_CHECK(plat_file_set_readonly(f, 0));
    T_CHECK(plat_file_write_atomic(f, "zz", 2));

    // a lock: held by this process until it ends; another open of the file cannot take it
    T_EQ_U64(plat_file_lock(at("lock")), 1);
    T_EQ_U64(plat_file_lock(at("lock")), 0);
    T_CHECK(plat_file_lock(at("no/such/dir/lock")) == -1);

    // appends from several threads land whole
    app = plat_append_open(at("log"));
    T_CHECK(app != NULL);
    PlatThread *t[4];
    for (int i = 0; i < 4; i++) t[i] = plat_thread_new(appender, (void *)(intptr_t)i, "append");
    for (int i = 0; i < 4; i++) plat_thread_join(t[i]);
    T_EQ_U64(plat_file_size(at("log")), 4 * 200 * 100);
    d = plat_file_read(at("log"), &n);
    int whole = d != NULL;
    for (uint64_t i = 0; d && i < n; i += 100) whole &= d[i] == d[i + 99];
    T_CHECK(whole);

    int ins = 0;
    plat_file_write(at("x.in"), "1", 1), plat_file_write(at("y.in"), "1", 1), plat_file_write(at("y.out"), "1", 1);
    T_CHECK(plat_file_list(dir, ".in", count_cb, &ins));
    T_EQ_U64(ins, 2);
    T_CHECK(!plat_file_list(at("missing"), ".in", count_cb, &ins));

    // positional reads, ids, maps
    PlatFile *pf = plat_file_open(at("log"));
    T_CHECK(pf != NULL);
    char buf[16];
    T_EQ_U64(plat_file_pread(pf, buf, 10, 100), 10);
    T_CHECK(d && !memcmp(buf, d + 100, 10));
    T_EQ_U64(plat_file_pread(pf, buf, 10, 80000), 0);
    void *ro = mmap(NULL, 4096, PROT_READ, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    T_CHECK(plat_file_pread(pf, ro, 10, 0) == -2);   // the OS refused to write into a read-only page
    munmap(ro, 4096);
    PlatFileId id1 = {0}, id2 = {0};
    T_CHECK(plat_file_id(pf, &id1) && id1.size == 80000 && id1.file_id);
    const uint8_t *map = plat_file_map(pf);
    T_CHECK(map && d && !memcmp(map, d, 80000));
    free(d);
    plat_file_close(pf);
    plat_file_write(at("log"), "changed", 7);
    pf = plat_file_open(at("log"));
    T_CHECK(pf && plat_file_id(pf, &id2) && id2.size == 7 && id2.file_id == id1.file_id);
    plat_file_close(pf);
    T_CHECK(plat_file_open(at("missing")) == NULL);
    PlatFile *ub = plat_file_open_unbuffered(at("log"));   // O_DIRECT: some file systems refuse it
    if (ub) plat_file_close(ub);
}

static void fs(void) {
    T_EQ_U64(plat_fs_kind(at("nope")), (uint64_t)PLAT_FS_MISSING);
    T_EQ_U64(plat_fs_kind(at("a")), (uint64_t)PLAT_FS_DIR);
    T_EQ_U64(plat_fs_kind(at("one.bin")), (uint64_t)PLAT_FS_FILE);
    T_CHECK(!symlink(at("a"), at("link")));
    T_EQ_U64(plat_fs_kind(at("link")), (uint64_t)PLAT_FS_LINK);   // never followed

    T_EQ_U64(plat_fs_mkdir(at("s")), (uint64_t)PLAT_FS_OK);
    T_EQ_U64(plat_fs_mkdir(at("s")), (uint64_t)PLAT_FS_EXISTS);
    T_EQ_U64(plat_fs_mkdir(at("nope/s")), (uint64_t)PLAT_FS_NOT_FOUND);
    T_EQ_U64(plat_fs_os_error(), ENOENT);

    int err = -1;
    PlatFile *c = plat_fs_create(at("s/save"), &err);
    T_CHECK(c != NULL);
    T_EQ_U64(plat_file_pwrite(c, "0123456789", 10, 0), 10);
    T_EQ_U64(plat_file_pwrite(c, "AB", 2, 20), 2);
    T_EQ_U64(plat_file_set_size(c, 16), (uint64_t)PLAT_FS_OK);
    T_CHECK(plat_file_fsync(c));
    plat_file_close(c);
    T_EQ_U64(plat_file_size(at("s/save")), 16);
    T_CHECK(plat_fs_create(at("s/save"), &err) == NULL);
    T_EQ_U64(err, (uint64_t)PLAT_FS_EXISTS);
    err = -1;
    T_CHECK(plat_fs_open(at("s/none"), 0, &err) == NULL);
    T_EQ_U64(err, (uint64_t)PLAT_FS_NOT_FOUND);
    err = -1;
    T_CHECK(plat_fs_open(at("s"), 0, &err) == NULL);   // a directory is not a file
    T_EQ_U64(err, (uint64_t)PLAT_FS_NOT_FOUND);
    PlatFile *o = plat_fs_open(at("s/save"), 1, &err);
    char buf[16];
    T_CHECK(o && plat_file_pread(o, buf, 16, 0) == 16 && !memcmp(buf, "0123456789", 10) && buf[10] == 0);
    if (o) plat_file_close(o);

    // renames never replace
    T_CHECK(plat_file_write(at("s/other"), "o", 1));
    T_EQ_U64(plat_fs_rename(at("s/save"), at("s/other"), 0), (uint64_t)PLAT_FS_EXISTS);
    T_EQ_U64(plat_file_size(at("s/other")), 1);
    T_EQ_U64(plat_fs_rename(at("s/save"), at("s/moved"), 1), (uint64_t)PLAT_FS_OK);
    T_EQ_U64(plat_fs_kind(at("s/save")), (uint64_t)PLAT_FS_MISSING);
    T_EQ_U64(plat_fs_rename(at("s/none"), at("s/x"), 0), (uint64_t)PLAT_FS_NOT_FOUND);
    T_EQ_U64(plat_fs_rename(at("s"), at("s2"), 1), (uint64_t)PLAT_FS_OK);   // a directory too
    T_EQ_U64(plat_fs_link(at("s2/moved"), at("s2/hard")), (uint64_t)PLAT_FS_OK);
    T_EQ_U64(plat_fs_links(at("s2/moved")), 2);
    T_EQ_U64(plat_fs_link(at("s2/moved"), at("s2/hard")), (uint64_t)PLAT_FS_EXISTS);
    T_EQ_U64(plat_fs_links(at("s2/none")), 0);
    plat_fs_sync_dir(at("s2"));
    char why[64] = "x";
    plat_fs_busy_reason(at("s2"), why, sizeof why);
    T_CHECK(why[0] == 0);

    T_CHECK(!symlink("moved", at("s2/sym")));
    Listing l = {0};
    T_EQ_U64(plat_fs_list(at("s2"), list_cb, &l), (uint64_t)PLAT_FS_OK);
    T_EQ_U64(l.files, 3);   // moved, hard, other
    T_EQ_U64(l.links, 1);
    T_EQ_U64(l.bytes, 16 + 16 + 1);
    T_EQ_U64(plat_fs_list(at("nope"), list_cb, &l), (uint64_t)PLAT_FS_NOT_FOUND);

    // removal: a read-only file goes as any other; a non-empty directory does not; a link to a directory is removed,
    // not followed; a file in a read-only directory goes too (its owner's write bit is given back)
    T_CHECK(plat_file_set_readonly(at("s2/hard"), 1));
    T_EQ_U64(plat_fs_unlink(at("s2/hard")), (uint64_t)PLAT_FS_OK);
    T_EQ_U64(plat_fs_rmdir(at("s2")), (uint64_t)PLAT_FS_NOT_EMPTY);
    T_EQ_U64(plat_fs_rmdir(at("link")), (uint64_t)PLAT_FS_OK);
    T_EQ_U64(plat_fs_kind(at("link")), (uint64_t)PLAT_FS_MISSING);
    T_CHECK(plat_dir_exists(at("a")));
    T_EQ_U64(plat_fs_unlink(at("s2/none")), (uint64_t)PLAT_FS_NOT_FOUND);
    T_CHECK(!chmod(at("s2"), 0555));
    T_EQ_U64(plat_fs_unlink(at("s2/moved")), (uint64_t)PLAT_FS_OK);
    T_EQ_U64(plat_fs_unlink(at("s2/other")), (uint64_t)PLAT_FS_OK);
    T_EQ_U64(plat_fs_unlink(at("s2/sym")), (uint64_t)PLAT_FS_OK);
    T_EQ_U64(plat_fs_rmdir(at("s2")), (uint64_t)PLAT_FS_OK);
}

// Every file and folder under dir, depth first, by plat_fs_*.
static void remove_tree(const char *path);
typedef struct { const char *dir; } Tree;
static int rm_cb(const char *name, int kind, uint64_t size, void *ctx) {
    (void)size;
    char p[PLAT_PATH_MAX * 2];
    snprintf(p, sizeof p, "%s/%s", ((Tree *)ctx)->dir, name);
    if (kind == PLAT_FS_DIR) remove_tree(p);
    else plat_fs_unlink(p);
    return 1;
}
static void remove_tree(const char *path) {
    Tree t = {path};
    chmod(path, 0755);
    plat_fs_list(path, rm_cb, &t);
    plat_fs_rmdir(path);
}

static volatile int got_usr1;
static void on_usr1(int s) { (void)s, got_usr1 = 1; }

static void process(void) {
    T_EQ_U64(plat_process_id(), (uint64_t)getpid());
    T_CHECK(plat_process_alive(plat_process_id()));
    T_CHECK(!plat_process_alive(999999999u));
    T_CHECK(plat_thread_id() == (uint32_t)gettid());

    char v[64];
    T_CHECK(plat_setenv("CRADLEKIT_T_VAR", "value"));
    T_EQ_U64(plat_getenv("CRADLEKIT_T_VAR", v, sizeof v), 5);
    T_CHECK(!strcmp(v, "value"));
    T_EQ_U64(plat_getenv("CRADLEKIT_T_VAR", v, 5), 0);   // too long for cap
    T_CHECK(plat_setenv("CRADLEKIT_T_VAR", ""));   // empty removes
    T_CHECK(getenv("CRADLEKIT_T_VAR") == NULL);
    T_CHECK(plat_setenv("CRADLEKIT_T_VAR", NULL));

    char exe[PLAT_PATH_MAX], mod[256];
    T_CHECK(plat_exe_path(exe, sizeof exe) && strstr(exe, "t_linux_fs"));
    uintptr_t base = 0;
    T_CHECK(plat_exe_base() != 0);
    T_CHECK(plat_module_of((uintptr_t)process, mod, sizeof mod, &base) && !strcmp(mod, "t_linux_fs") &&
            base == plat_exe_base());
    T_CHECK(plat_os_version(v, sizeof v) && strstr(v, "Linux"));
    uint8_t r[32] = {0}, zero[32] = {0};
    T_CHECK(plat_random(r, sizeof r) && memcmp(r, zero, sizeof r));
    T_CHECK(plat_font_path("xx", v, sizeof v) == 0);
    char se[PLAT_PATH_MAX];
    (void)plat_stderr_path(se, sizeof se);

    // the locale tags come from the environment, read once
    unsetenv("LC_ALL"), unsetenv("LC_MESSAGES"), unsetenv("LC_TIME");
    setenv("LANG", "ru_RU.UTF-8", 1);
    T_CHECK(!strcmp(plat_ui_language(), "ru-RU"));
    T_CHECK(!strcmp(plat_user_locale(), "ru-RU"));

    // a child process with pipes
    uint32_t e = 0;
    PlatChild *c = plat_child_start("/bin/cat", NULL, &e);
    T_CHECK(c != NULL && e == 0);
    if (c) {
        T_CHECK(plat_child_write(c, "ping\n", 5));
        char buf[16] = {0};
        long got = 0;
        while (got < 5) {
            long k = plat_child_read(c, buf + got, sizeof buf - 1 - (size_t)got);
            if (k <= 0) break;
            got += k;
        }
        T_CHECK(got == 5 && !memcmp(buf, "ping\n", 5));
        plat_child_stop(c);
    }
    T_CHECK(plat_child_start("/nonexistent/program", "x", &e) == NULL && e != 0);

    // signal handlers saved and given back after a library took one
    PlatHandlers *h = plat_handlers_save();
    T_CHECK(h != NULL);
    signal(SIGUSR1, on_usr1);
    T_CHECK(plat_handlers_restore(h) >= 1);
    struct sigaction now;
    sigaction(SIGUSR1, NULL, &now);
    T_CHECK(now.sa_handler == SIG_DFL);

    void *libc = plat_lib_open("libc.so.6");
    T_CHECK(libc && plat_lib_sym(libc, "getpid"));
    T_CHECK(plat_lib_open("libcradlekit-none.so") == NULL && plat_lib_sym(NULL, "x") == NULL);

    // the shortcut, with HOME in the test folder and no gio on the PATH: nothing outside it is touched
    char home[PLAT_PATH_MAX * 2], oldhome[PLAT_PATH_MAX] = "", oldpath[4096] = "", out[PLAT_PATH_MAX * 2];
    plat_getenv("HOME", oldhome, sizeof oldhome);
    plat_getenv("PATH", oldpath, sizeof oldpath);
    snprintf(home, sizeof home, "%s", at("home"));
    setenv("HOME", home, 1), unsetenv("XDG_CONFIG_HOME"), setenv("PATH", "/nonexistent", 1);
    T_CHECK(plat_desktop_shortcut("Game", "/opt/game/run", "/opt/game", out, sizeof out));
    T_CHECK(strstr(out, "/home/Desktop/Game.desktop") != NULL);
    uint64_t n = 0;
    char *de = (char *)plat_file_read(out, &n);
    T_CHECK(de && strstr(de, "Exec=\"/opt/game/run\"") && strstr(de, "Path=/opt/game"));
    free(de);
    T_CHECK(plat_file_exists(at("home/.local/share/applications/Game.desktop")));
    T_CHECK(!plat_desktop_shortcut("Bad", "/opt/\"x", "/opt", out, sizeof out));
    setenv("HOME", oldhome, 1), setenv("PATH", oldpath, 1);
}

static void load(void) {
    PlatLoad *l = plat_load_open(NULL, -1);
    T_CHECK(l != NULL);
    float tot, proc, temp, gpu, vram;
    plat_cpu_load(l, &tot, &proc, &temp);
    T_CHECK(tot == -1 && proc == -1);   // the first call
    for (volatile uint64_t i = 0; i < 50000000; i++) {}
    plat_sleep_ms(50);
    plat_cpu_load(l, &tot, &proc, &temp);
    T_CHECK(tot >= 0 && tot <= 100.5f && proc >= 0);
    plat_gpu_load(l, &gpu, &vram);   // -1 without an amdgpu card
    plat_load_close(l);
    plat_load_close(plat_load_open(NULL, 3));
    T_EQ_U64(plat_gpu_vram_mib(0xffff, 0xffff, NULL), 0);
    float used, total, pmb;
    plat_mem_info(&used, &total, &pmb);
    T_CHECK(total > 0 && used >= 0 && used <= total && pmb > 0);
    double cp, cu, cl;
    plat_commit_info(&cp, &cu, &cl);
    T_CHECK(cp >= 0 && cu > 0 && cl > 0);   // whole MiB: this small process may have less than one
    uint64_t res = 0, priv = 0;
    plat_process_memory(&res, &priv);
    T_CHECK(res > 0 && priv > 0);
}

int main(void) {
    files();
    fs();
    process();
    load();
    remove_tree(dir);
    T_CHECK(plat_fs_kind(dir) == PLAT_FS_MISSING);
    return T_DONE();
}
#else
int main(void) { return 0; }
#endif
