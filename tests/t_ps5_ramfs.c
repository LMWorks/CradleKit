// SPDX-License-Identifier: GPL-3.0-or-later
// The PS5 read-only run's profile folder in memory (src/ps5/ps5_ramfs.c).
// - On the console (__PROSPERO__), through platform.h: a read-only run (<env_prefix>PS5_READONLY=1, set here before the
//   mode is asked again as env.txt's reading does) whose <env_prefix>PS5_RAM_DIR is a test folder: writes, renames and
//   deletions there are seen by the run and never reach the storage. Compiled, not linked (tools/build.py).
// - On macOS and Linux: ps5_ramfs.c itself, which needs nothing of the backend but the data root, the read-only switch,
//   the clock and plat_full_path; the test gives it its own (no plat_* function is called: the host backends are not
//   this one), over a folder made in the temporary directory. Its path handling (a path below the folder or not,
//   relative to the data root, "." and ".." inside), folders, open files and whole-file calls.
#include "platform.h"
#include "t.h"

#if defined(__PROSPERO__)
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

void ps5_settings_reread(void);   // ps5_fs.c: what ps5_sys.c calls once env.txt is read

int main(void) {
    char dir[512], name[128], p[600], q[600];
    snprintf(dir, sizeof dir, "%s/ramfs-test", plat_config.ps5_data_dir);
    plat_file_mkdir_p(dir);   // made before the run turns read-only: folders are made in one anyway
    snprintf(p, sizeof p, "%s/kept.txt", dir);
    if (!plat_file_exists(p)) plat_file_write(p, "kept", 4);
    snprintf(name, sizeof name, "%sPS5_READONLY", plat_config.env_prefix);
    plat_setenv(name, "1");
    snprintf(name, sizeof name, "%sPS5_RAM_DIR", plat_config.env_prefix);
    plat_setenv(name, dir);
    ps5_settings_reread();

    uint64_t n = 0;
    uint8_t *b = plat_file_read(p, &n);   // the storage's copy, read at the first use
    T_CHECK(b && n == 4 && !memcmp(b, "kept", 4));
    free(b);
    snprintf(q, sizeof q, "%s/new.txt", dir);
    T_CHECK(plat_file_write(q, "abc", 3));
    T_CHECK(plat_file_exists(q));
    struct stat st;
    T_CHECK(stat(q, &st) != 0);   // nothing on the storage
    T_CHECK(plat_file_write_atomic(p, "changed", 7));
    T_EQ_U64(plat_file_size(p), 7);
    T_CHECK(stat(p, &st) == 0 && st.st_size == 4);   // the storage's file untouched
    plat_file_delete(p);
    T_CHECK(!plat_file_exists(p));
    T_CHECK(stat(p, &st) == 0);
    // outside the folder a read-only run refuses writes
    snprintf(q, sizeof q, "%s/ramfs-outside.txt", plat_config.ps5_data_dir);
    T_CHECK(!plat_file_write(q, "x", 1));
    T_CHECK(plat_fs_create(q, NULL) == NULL);
    return T_DONE();
}

#elif defined(__APPLE__) || defined(__linux__)
#include <errno.h>
#include <fcntl.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

// What ps5_ramfs.c takes from the rest of the backend, given by the test: plat_now_ns and plat_full_path under other
// names, so the host's backend (src/darwin, src/linux) is not involved.
static uint64_t t_now_ns(void) { return 1; }
static int t_full_path(const char *path, char *out, size_t cap);
#define plat_now_ns t_now_ns
#define plat_full_path t_full_path
#include "../src/ps5/ps5_ramfs.c"
#undef plat_now_ns
#undef plat_full_path

static char root_dir[512];
static const char *ram_dir_env;

const char *ps5_root(void) { return root_dir; }
int ps5_readonly(void) { return 1; }
static int syscall_writes;
int ps5_back_for_syscall(const void *buf, size_t n, int write) {
    (void)buf;
    (void)n;
    syscall_writes = write;
    return 1;
}
const char *ps5_getenv(const char *suffix) { return strcmp(suffix, "PS5_RAM_DIR") ? NULL : ram_dir_env; }
const char *ps5_app(void) { return "cradlekit-test"; }

// ps5_fs.c's: relative paths are the data root's
static int t_full_path(const char *path, char *out, size_t cap) {
    if (path[0] == '/') return snprintf(out, cap, "%s", path) < (int)cap;
    return snprintf(out, cap, "%s/%s", ps5_root(), path) < (int)cap;
}

static void put(const char *rel, const char *text) {
    char p[700];
    snprintf(p, sizeof p, "%s/%s", root_dir, rel);
    int fd = open(p, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd >= 0) {
        (void)!write(fd, text, strlen(text));
        close(fd);
    }
}

static int on_storage(const char *rel) {
    char p[700];
    struct stat st;
    snprintf(p, sizeof p, "%s/%s", root_dir, rel);
    return stat(p, &st) == 0;
}

typedef struct { int n, files, dirs; uint64_t bytes; } Count;
static int count(const char *name, int kind, uint64_t size, void *ctx) {
    Count *c = ctx;
    (void)name;
    c->n++, c->files += kind == PLAT_FS_FILE, c->dirs += kind == PLAT_FS_DIR, c->bytes += size;
    return 1;
}
static int count_names(const char *name, void *ctx) {
    (void)name;
    ++*(int *)ctx;
    return 1;
}

static void paths(void) {
    char p[700];
    snprintf(p, sizeof p, "%s/profile/a.txt", root_dir);
    T_CHECK(ps5_ram_path(p));
    T_CHECK(ps5_ram_path("profile/a.txt"));   // relative: the data root's
    T_CHECK(ps5_ram_path("profile"));         // the folder itself
    T_CHECK(!ps5_ram_path("outside.txt"));
    T_CHECK(!ps5_ram_path("profiles/x"));     // a longer name is not below the folder
    T_CHECK(!ps5_ram_path(NULL));
    T_EQ_U64(ps5_ram_kind("profile"), PLAT_FS_DIR);
    T_EQ_U64(ps5_ram_kind("profile/a.txt"), PLAT_FS_FILE);
    T_EQ_U64(ps5_ram_kind("profile//sub/./b.bin"), PLAT_FS_FILE);
    T_EQ_U64(ps5_ram_kind("profile/sub/../a.txt"), PLAT_FS_FILE);
    // ".." stops at the folder: the storage above it is not reached through the copy
    T_EQ_U64(ps5_ram_kind("profile/../outside.txt"), PLAT_FS_MISSING);
    T_EQ_U64(ps5_ram_kind("profile/missing/x"), PLAT_FS_MISSING);
    T_EQ_U64(ps5_ram_kind("profile/a.txt/x"), PLAT_FS_MISSING);   // a file is no folder
}

static void whole_files(void) {
    uint64_t n = 0;
    uint8_t *b = ps5_ram_read("profile/a.txt", &n);
    T_CHECK(b && n == 5 && !memcmp(b, "hello", 6));   // with a NUL after the last byte
    free(b);
    T_EQ_U64(ps5_ram_size("profile/sub/b.bin"), 3);
    T_CHECK(ps5_ram_size("profile/sub") == -1);
    T_CHECK(ps5_ram_write("profile/c.txt", "new file", 8));
    T_EQ_U64(ps5_ram_size("profile/c.txt"), 8);
    T_CHECK(!on_storage("profile/c.txt"));   // memory only
    T_CHECK(ps5_ram_write("profile/a.txt", "bye", 3));
    b = ps5_ram_read("profile/a.txt", &n);
    T_CHECK(b && n == 3 && !memcmp(b, "bye", 4));
    free(b);
    T_CHECK(!ps5_ram_write("profile/missing/x.txt", "x", 1));   // no folder made on the way
    // replace: rename over an existing file
    T_CHECK(ps5_ram_replace("profile/c.txt", "profile/a.txt"));
    T_EQ_U64(ps5_ram_kind("profile/c.txt"), PLAT_FS_MISSING);
    T_EQ_U64(ps5_ram_size("profile/a.txt"), 8);
}

static void folders(void) {
    T_EQ_U64(ps5_ram_mkdir("profile/d"), PLAT_FS_OK);
    T_EQ_U64(ps5_ram_mkdir("profile/d"), PLAT_FS_EXISTS);
    T_EQ_U64(ps5_ram_mkdir("profile/a.txt"), PLAT_FS_EXISTS);
    T_EQ_U64(ps5_ram_mkdir("profile/x/y"), PLAT_FS_NOT_FOUND);
    ps5_ram_mkdir_p("profile/x/y/z");
    T_EQ_U64(ps5_ram_kind("profile/x/y/z"), PLAT_FS_DIR);
    T_CHECK(!on_storage("profile/x"));
    T_EQ_U64(ps5_ram_rmdir("profile/x"), PLAT_FS_NOT_EMPTY);
    T_EQ_U64(ps5_ram_rmdir("profile/a.txt"), PLAT_FS_NOT_FOUND);   // ENOTDIR: no folder by that name
    T_EQ_U64(ps5_ram_unlink("profile/d"), PLAT_FS_ERROR);      // EISDIR
    T_EQ_U64(ps5_ram_rmdir("profile/x/y/z"), PLAT_FS_OK);
    T_EQ_U64(ps5_ram_rmdir("profile"), PLAT_FS_ERROR);         // the folder itself stays (EBUSY)
    // rename: never over something, never into itself, never out of the copy
    T_EQ_U64(ps5_ram_rename("profile/x", "profile/d"), PLAT_FS_EXISTS);
    T_EQ_U64(ps5_ram_rename("profile/x", "profile/x/y/inside"), PLAT_FS_ERROR);
    T_EQ_U64(ps5_ram_rename("profile/x", "outside"), PLAT_FS_ERROR);   // EXDEV
    T_EQ_U64(ps5_ram_rename("profile/x", "profile/d/x2"), PLAT_FS_OK);
    T_EQ_U64(ps5_ram_kind("profile/d/x2/y"), PLAT_FS_DIR);
    T_EQ_U64(ps5_ram_unlink("profile/missing"), PLAT_FS_NOT_FOUND);
    Count c = {0};
    T_EQ_U64(ps5_ram_list("profile", count, &c), PLAT_FS_OK);
    T_EQ_U64(c.n, 3);   // a.txt, sub, d
    T_EQ_U64(c.files, 1);
    T_EQ_U64(c.dirs, 2);
    T_EQ_U64(c.bytes, 8);
    T_EQ_U64(ps5_ram_list("profile/a.txt", count, &c), PLAT_FS_NOT_FOUND);   // ENOTDIR
    int names = 0;
    T_CHECK(ps5_ram_file_list("profile/sub", ".bin", count_names, &names));
    T_EQ_U64(names, 1);
    T_CHECK(!ps5_ram_file_list("profile/none", ".bin", count_names, &names));
}

static void open_files(void) {
    int err = -1;
    T_CHECK(ps5_ram_open("profile/none", 0, &err) == NULL);
    T_EQ_U64(err, PLAT_FS_NOT_FOUND);
    struct PlatFile *f = ps5_ram_create("profile/f.bin", &err);
    T_CHECK(f != NULL && ps5_ram_handle(f));
    T_CHECK(ps5_ram_create("profile/f.bin", &err) == NULL);
    T_EQ_U64(err, PLAT_FS_EXISTS);
    if (!f) return;
    syscall_writes = -1;
    T_EQ_U64(ps5_ram_pwrite(f, "0123456789", 10, 100), 10);   // a hole before it reads zero
    T_EQ_U64(syscall_writes, 0);
    char buf[16] = {0};
    T_EQ_U64(ps5_ram_pread(f, buf, 4, 98), 4);
    T_EQ_U64(syscall_writes, 1);
    T_CHECK(!memcmp(buf, "\0\0" "01", 4));
    T_EQ_U64(ps5_ram_pread(f, buf, 16, 110), 0);   // at the end
    T_EQ_U64(ps5_ram_set_size(f, 104), PLAT_FS_OK);
    T_EQ_U64(ps5_ram_size("profile/f.bin"), 104);
    PlatFileId id;
    T_CHECK(ps5_ram_file_id(f, &id) && id.size == 104 && id.file_id != 0);
    // unlinked while open: the handle still reads it, the name is gone
    T_EQ_U64(ps5_ram_unlink("profile/f.bin"), PLAT_FS_OK);
    T_EQ_U64(ps5_ram_kind("profile/f.bin"), PLAT_FS_MISSING);
    T_EQ_U64(ps5_ram_pread(f, buf, 4, 100), 4);
    T_CHECK(!memcmp(buf, "0123", 4));
    ps5_ram_close(f);
    T_CHECK(!ps5_ram_handle(&id));   // not a handle of the copy
    // read-only handle: no writes
    struct PlatFile *r = ps5_ram_open("profile/a.txt", 0, &err);
    T_CHECK(r != NULL);
    if (r) {
        T_CHECK(ps5_ram_pwrite(r, "x", 1, 0) == -1 && errno == EBADF);
        ps5_ram_close(r);
    }
    // append: created or truncated
    struct PlatAppend *a = ps5_ram_append_open("profile/log.txt");
    T_CHECK(a != NULL);
    if (a) {
        T_CHECK(ps5_ram_append_write(a, "one\n", 4) && ps5_ram_append_write(a, "two\n", 4));
        ps5_ram_close(a);
    }
    T_EQ_U64(ps5_ram_size("profile/log.txt"), 8);
}

int main(void) {
    const char *tmp = getenv("TMPDIR");
    snprintf(root_dir, sizeof root_dir, "%s/cradlekit-ramfs-XXXXXX", tmp && *tmp ? tmp : "/tmp");
    if (!mkdtemp(root_dir)) {
        fprintf(stderr, "t_ps5_ramfs: no temporary folder\n");
        return 1;
    }
    char p[700];
    snprintf(p, sizeof p, "%s/profile", root_dir);
    mkdir(p, 0755);
    snprintf(p, sizeof p, "%s/profile/sub", root_dir);
    mkdir(p, 0755);
    put("profile/a.txt", "hello");
    put("profile/sub/b.bin", "abc");
    put("outside.txt", "out");

    paths();
    whole_files();
    folders();
    open_files();
    T_CHECK(on_storage("profile/a.txt") && on_storage("profile/sub/b.bin"));   // the storage's copy untouched
    T_CHECK(!on_storage("profile/d") && !on_storage("profile/log.txt"));

    const char *rm[] = {"profile/sub/b.bin", "profile/sub", "profile/a.txt", "profile", "outside.txt"};
    for (size_t i = 0; i < sizeof rm / sizeof *rm; i++) {
        snprintf(p, sizeof p, "%s/%s", root_dir, rm[i]);
        if (remove(p)) T_CHECK(0);
    }
    rmdir(root_dir);
    return T_DONE();
}

#else
int main(void) { return 0; }
#endif
