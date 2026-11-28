// SPDX-License-Identifier: GPL-3.0-or-later
// macOS backend: files and the host file system (plat_file_*, plat_fs_*), in a folder of its own under
// /Volumes/Working/tmp (the system disk is nearly full), removed at the end.
#ifdef __APPLE__
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "platform.h"
#include "t.h"

static char dir[512];

static const char *p(const char *leaf) {
    static char buf[4][768];
    static int k;
    char *b = buf[k++ & 3];
    snprintf(b, sizeof buf[0], "%s/%s", dir, leaf);
    return b;
}

static int listed;
static int count_cb(const char *name, void *ctx) {
    (void)ctx;
    if (strstr(name, ".in")) listed++;
    return 1;
}

typedef struct { int files, dirs, links; uint64_t bytes; } Kinds;
static int kind_cb(const char *name, int kind, uint64_t size, void *ctx) {
    (void)name;
    Kinds *k = ctx;
    if (kind == PLAT_FS_FILE) k->files++, k->bytes += size;
    else if (kind == PLAT_FS_DIR) k->dirs++;
    else if (kind == PLAT_FS_LINK) k->links++;
    return 1;
}

static void files(void) {
    T_CHECK(plat_dir_exists(dir) && !plat_file_exists(dir));
    T_CHECK(plat_file_write(p("a.bin"), "hello", 5));
    T_CHECK(plat_file_exists(p("a.bin")) && !plat_dir_exists(p("a.bin")));
    T_EQ_U64(plat_file_size(p("a.bin")), 5);
    T_EQ_U64(plat_file_size(p("missing")), (uint64_t)-1);
    uint64_t n = 0;
    uint8_t *d = plat_file_read(p("a.bin"), &n);
    T_CHECK(d && n == 5 && !memcmp(d, "hello", 5) && d[5] == 0);
    free(d);
    T_CHECK(plat_file_read(p("missing"), &n) == NULL);
    T_CHECK(plat_file_write(p("empty"), "", 0));
    T_CHECK(plat_file_read(p("empty"), &n) == NULL);   // empty reads as nothing

    T_CHECK(plat_file_write_atomic(p("cfg.ini"), "v=1", 3));
    T_CHECK(plat_file_write_atomic(p("cfg.ini"), "v=22", 4));
    T_EQ_U64(plat_file_size(p("cfg.ini")), 4);
    T_CHECK(plat_file_set_readonly(p("cfg.ini"), 1));
    T_CHECK(!plat_file_write_atomic(p("cfg.ini"), "v=333", 5));   // a read-only file stays as it is
    T_CHECK(!plat_file_write_cache(p("cfg.ini"), "v=333", 5));
    T_EQ_U64(plat_file_size(p("cfg.ini")), 4);
    T_CHECK(plat_file_set_readonly(p("cfg.ini"), 0));
    T_CHECK(plat_file_write_cache(p("cfg.ini"), "v=4444", 6));
    T_EQ_U64(plat_file_size(p("cfg.ini")), 6);
    T_CHECK(plat_file_flush(p("cfg.ini")));
    T_CHECK(plat_file_write(p("b.tmpx"), "bb", 2));
    T_CHECK(plat_file_replace(p("b.tmpx"), p("a.bin")));
    T_EQ_U64(plat_file_size(p("a.bin")), 2);
    T_CHECK(plat_file_write(p("c"), "ccc", 3));
    T_CHECK(plat_file_replace_cache(p("c"), p("a.bin")));
    T_EQ_U64(plat_file_size(p("a.bin")), 3);
    T_CHECK(!plat_file_exists(p("c")));
    T_CHECK(plat_file_truncate(p("a.bin"), 1000));
    T_EQ_U64(plat_file_size(p("a.bin")), 1000);

    // Torn atomic writes: a dead process's leftover goes, a live one's (this process) stays
    char stale[800], mine[800];
    snprintf(stale, sizeof stale, "%s.%u.%u.tmp", p("cfg.ini"), 999999u, 5u);
    snprintf(mine, sizeof mine, "%s.%u.%u.tmp", p("cfg.ini"), plat_process_id(), 5u);
    T_CHECK(!plat_process_alive(999999));
    T_CHECK(plat_file_write(stale, "x", 1) && plat_file_write(mine, "x", 1));
    T_EQ_U64(plat_file_atomic_cleanup(p("cfg.ini")), 1);
    T_CHECK(!plat_file_exists(stale) && plat_file_exists(mine));
    plat_file_delete(mine);
    T_CHECK(!plat_file_exists(mine));

    FILE *f = fopen(p("s.txt"), "wb");
    T_CHECK(f != NULL);
    if (f) {
        fputs("synced", f);
        T_CHECK(plat_fseek64(f, 0, SEEK_END) == 0 && plat_ftell64(f) == 6);
        T_CHECK(plat_file_sync(f));
        fclose(f);
    }

    // Lock: the second open of the same file is refused while the first holds it
    T_EQ_U64(plat_file_lock(p("lock")), 1);
    T_EQ_U64(plat_file_lock(p("lock")), 0);
    T_EQ_U64(plat_file_lock(p("nodir/lock")), (uint64_t)-1);

    PlatAppend *ap = plat_append_open(p("log.txt"));
    T_CHECK(ap != NULL);
    if (ap) {
        T_CHECK(plat_append_write(ap, "one\n", 4));
        T_CHECK(plat_append_write(ap, "two\n", 4));
    }
    T_EQ_U64(plat_file_size(p("log.txt")), 8);

    plat_file_write(p("x.in"), "1", 1);
    plat_file_write(p("y.in"), "2", 1);
    plat_file_write(p(".hidden.in"), "3", 1);
    T_CHECK(plat_file_list(dir, ".in", count_cb, NULL));
    T_EQ_U64(listed, 2);   // dot files are skipped
    T_CHECK(!plat_file_list(p("nodir"), ".in", count_cb, NULL));

    // Positional reads, file id, map, unbuffered
    static uint8_t big[100000];
    for (size_t i = 0; i < sizeof big; i++) big[i] = (uint8_t)(i * 7);
    T_CHECK(plat_file_write(p("big"), big, sizeof big));
    PlatFile *pf = plat_file_open(p("big"));
    T_CHECK(pf != NULL);
    if (pf) {
        uint8_t buf[256];
        T_EQ_U64(plat_file_pread(pf, buf, sizeof buf, 5000), sizeof buf);
        T_CHECK(!memcmp(buf, big + 5000, sizeof buf));
        T_EQ_U64(plat_file_pread(pf, buf, sizeof buf, sizeof big - 10), 10);
        T_EQ_U64(plat_file_pread(pf, buf, sizeof buf, sizeof big + 10), 0);
        PlatFileId id;
        T_CHECK(plat_file_id(pf, &id) && id.size == sizeof big && id.file_id && id.write_time);
        const uint8_t *map = plat_file_map(pf);
        T_CHECK(map && !memcmp(map, big, sizeof big));
        plat_file_close(pf);
    }
    T_CHECK(plat_file_open(p("missing")) == NULL);
    pf = plat_file_open_unbuffered(p("big"));
    T_CHECK(pf != NULL);
    if (pf) {
        static uint8_t buf[16384];
        T_EQ_U64(plat_file_pread(pf, buf, sizeof buf, 16384), sizeof buf);
        T_CHECK(!memcmp(buf, big + 16384, sizeof buf));
        plat_file_close(pf);
    }

    char full[1024], cwd[1024];
    T_CHECK(plat_full_path("/abs/x", full, sizeof full) && !strcmp(full, "/abs/x"));
    T_CHECK(getcwd(cwd, sizeof cwd) && plat_full_path("rel/y", full, sizeof full));
    T_CHECK(!strncmp(full, cwd, strlen(cwd)) && strstr(full, "/rel/y"));
    T_CHECK(!plat_full_path("rel/y", full, 4));
    plat_file_mkdir_p(p("m1/m2/m3"));
    T_CHECK(plat_dir_exists(p("m1/m2/m3")));
}

static void fs(void) {
    int err = -7;
    T_EQ_U64(plat_fs_kind(p("missing")), (uint64_t)PLAT_FS_MISSING);
    T_EQ_U64(plat_fs_mkdir(p("save")), PLAT_FS_OK);
    T_EQ_U64(plat_fs_mkdir(p("save")), PLAT_FS_EXISTS);
    T_EQ_U64(plat_fs_kind(p("save")), PLAT_FS_DIR);
    T_EQ_U64(plat_fs_mkdir(p("nodir/save")), PLAT_FS_NOT_FOUND);
    T_CHECK(plat_fs_os_error() != 0);

    PlatFile *f = plat_fs_create(p("save/a"), &err);
    T_CHECK(f != NULL);
    if (f) {
        T_EQ_U64(plat_file_pwrite(f, "abcdef", 6, 0), 6);
        T_EQ_U64(plat_file_pwrite(f, "XY", 2, 10), 2);
        T_EQ_U64(plat_file_set_size(f, 8), PLAT_FS_OK);
        T_CHECK(plat_file_fsync(f));
        plat_file_close(f);
    }
    T_EQ_U64(plat_file_size(p("save/a")), 8);
    T_CHECK(plat_fs_create(p("save/a"), &err) == NULL && err == PLAT_FS_EXISTS);
    err = -7;
    T_CHECK(plat_fs_open(p("save/none"), 0, &err) == NULL && err == PLAT_FS_NOT_FOUND);
    T_CHECK(plat_fs_open(p("save"), 0, &err) == NULL);   // a directory is not a file
    f = plat_fs_open(p("save/a"), 1, &err);
    T_CHECK(f != NULL);
    if (f) {
        char buf[8];
        T_EQ_U64(plat_file_pwrite(f, "Z", 1, 0), 1);
        T_EQ_U64(plat_file_pread(f, buf, 8, 0), 8);
        T_CHECK(!memcmp(buf, "Zbcdef\0\0", 8));
        plat_file_close(f);
    }
    T_EQ_U64(plat_fs_kind(p("save/a")), PLAT_FS_FILE);

    // Rename never replaces
    T_CHECK(plat_file_write(p("save/b"), "b", 1));
    T_EQ_U64(plat_fs_rename(p("save/a"), p("save/b"), 0), PLAT_FS_EXISTS);
    T_EQ_U64(plat_fs_rename(p("save/a"), p("save/c"), 1), PLAT_FS_OK);
    T_EQ_U64(plat_fs_kind(p("save/a")), (uint64_t)PLAT_FS_MISSING);
    T_EQ_U64(plat_fs_rename(p("save/a"), p("save/d"), 0), PLAT_FS_NOT_FOUND);
    T_EQ_U64(plat_fs_mkdir(p("save2")), PLAT_FS_OK);
    T_EQ_U64(plat_fs_rename(p("save2"), p("save3"), 1), PLAT_FS_OK);
    T_EQ_U64(plat_fs_kind(p("save3")), PLAT_FS_DIR);

    T_EQ_U64(plat_fs_link(p("save/c"), p("save/c2")), PLAT_FS_OK);
    T_EQ_U64(plat_fs_links(p("save/c")), 2);
    T_EQ_U64(plat_fs_link(p("save/c"), p("save/c2")), PLAT_FS_EXISTS);
    T_CHECK(symlink("c", p("save/sl")) == 0);
    T_EQ_U64(plat_fs_kind(p("save/sl")), PLAT_FS_LINK);
    Kinds k = {0};
    T_EQ_U64(plat_fs_list(p("save"), kind_cb, &k), PLAT_FS_OK);
    T_EQ_U64(k.files, 3);   // b, c, c2
    T_EQ_U64(k.links, 1);
    T_EQ_U64(k.bytes, 1 + 8 + 8);
    T_EQ_U64(plat_fs_list(p("nodir"), kind_cb, &k), PLAT_FS_NOT_FOUND);
    plat_fs_sync_dir(p("save"));
    char why[64] = "x";
    plat_fs_busy_reason(p("save"), why, sizeof why);
    T_CHECK(why[0] == 0);

    // Removal: a read-only file goes; a non-empty directory does not; a link to a directory goes as a link
    T_CHECK(plat_file_set_readonly(p("save/b"), 1));
    T_EQ_U64(plat_fs_unlink(p("save/b")), PLAT_FS_OK);
    T_EQ_U64(plat_fs_unlink(p("save/b")), PLAT_FS_NOT_FOUND);
    T_EQ_U64(plat_fs_rmdir(p("save")), PLAT_FS_NOT_EMPTY);
    T_CHECK(symlink("save3", p("dl")) == 0);
    T_EQ_U64(plat_fs_rmdir(p("dl")), PLAT_FS_OK);
    T_EQ_U64(plat_fs_kind(p("save3")), PLAT_FS_DIR);
    // An entry in a read-only directory: the directory gets its write bit back and the removal is retried
    T_CHECK(plat_file_write(p("save3/f"), "f", 1));
    T_CHECK(chmod(p("save3"), 0555) == 0);
    T_EQ_U64(plat_fs_unlink(p("save3/f")), PLAT_FS_OK);
    T_EQ_U64(plat_fs_rmdir(p("save3")), PLAT_FS_OK);
    T_EQ_U64(plat_fs_unlink(p("save/sl")), PLAT_FS_OK);
    T_EQ_U64(plat_fs_kind(p("save/c")), PLAT_FS_FILE);   // the link went, not its target
}

static int rm_cb(const char *name, int kind, uint64_t size, void *ctx);
static void rm_tree(const char *path) {
    if (plat_fs_kind(path) == PLAT_FS_DIR) {
        chmod(path, 0755);
        plat_fs_list(path, rm_cb, (void *)path);
        plat_fs_rmdir(path);
    } else {
        plat_fs_unlink(path);
    }
}
static int rm_cb(const char *name, int kind, uint64_t size, void *ctx) {
    (void)kind, (void)size;
    char sub[1024];
    snprintf(sub, sizeof sub, "%s/%s", (const char *)ctx, name);
    rm_tree(sub);
    return 1;
}

int main(void) {
    snprintf(dir, sizeof dir, "/Volumes/Working/tmp/cradlekit-t-darwin-fs-%u", plat_process_id());
    plat_file_mkdir_p(dir);
    files();
    fs();
    char tmp[1024];
    T_CHECK(plat_temp_dir(tmp, sizeof tmp) && tmp[0] == '/' && (strlen(tmp) == 1 || tmp[strlen(tmp) - 1] != '/'));
    rm_tree(dir);
    T_EQ_U64(plat_fs_kind(dir), (uint64_t)PLAT_FS_MISSING);
    return T_DONE();
}
#else
int main(void) { return 0; }
#endif
