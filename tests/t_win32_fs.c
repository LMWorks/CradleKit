// SPDX-License-Identifier: GPL-3.0-or-later
// The Windows backend's files and plat_fs_* in a folder of the user's temporary directory, long paths (past MAX_PATH)
// included, and the process calls around them: environment, child processes, modules. Everything made is removed.
#ifdef _WIN32
#include <stdlib.h>
#include <string.h>
#include <windows.h>

#include "platform.h"
#include "t.h"

static char root[256];

static void join(char *out, size_t cap, const char *a, const char *b) {
    if (snprintf(out, cap, "%s\\%s", a, b) >= (int)cap) out[0] = 0;
}

typedef struct { int n, files, dirs; uint64_t bytes; char names[8][64]; } Seen;
static int seen_fs(const char *name, int kind, uint64_t size, void *ctx) {
    Seen *s = ctx;
    if (s->n < 8) snprintf(s->names[s->n], 64, "%s", name);
    s->n++;
    s->files += kind == PLAT_FS_FILE, s->dirs += kind == PLAT_FS_DIR, s->bytes += size;
    return 1;
}
static int seen_file(const char *name, void *ctx) {
    Seen *s = ctx;
    if (s->n < 8) snprintf(s->names[s->n], 64, "%s", name);
    s->n++;
    return 1;
}

static void files(void) {
    char p[PLAT_PATH_MAX], q[PLAT_PATH_MAX], d[PLAT_PATH_MAX];
    join(p, sizeof p, root, "a.bin");
    T_CHECK(!plat_file_exists(p) && plat_file_size(p) == -1 && plat_fs_kind(p) == PLAT_FS_MISSING);
    T_CHECK(plat_file_write(p, "hello", 5));
    T_CHECK(plat_file_exists(p) && !plat_dir_exists(p) && plat_dir_exists(root));
    T_EQ_U64(plat_file_size(p), 5);
    uint64_t n = 0;
    uint8_t *b = plat_file_read(p, &n);
    T_CHECK(b && n == 5 && !memcmp(b, "hello", 5) && b[5] == 0);
    free(b);
    T_CHECK(plat_file_write_atomic(p, "atomic!", 7));
    T_EQ_U64(plat_file_size(p), 7);
    T_CHECK(plat_file_write_cache(p, "cache", 5));
    T_EQ_U64(plat_file_size(p), 5);
    T_CHECK(plat_file_flush(p));
    T_CHECK(plat_file_truncate(p, 2));
    T_EQ_U64(plat_file_size(p), 2);
    join(q, sizeof q, root, "b.bin");
    T_CHECK(plat_file_write(q, "bb", 2));
    T_CHECK(plat_file_replace(q, p) && !plat_file_exists(q));
    T_CHECK(plat_file_write(q, "ccc", 3) && plat_file_replace_cache(q, p));
    T_EQ_U64(plat_file_size(p), 3);
    // a torn atomic write of a process that is gone (pid 4 is the System process: alive; a huge one is not)
    char stale[PLAT_PATH_MAX];
    T_CHECK(snprintf(stale, sizeof stale, "%s.%u.%u.tmp", p, 0xfffffff0u, 1u) < (int)sizeof stale);
    T_CHECK(plat_file_write(stale, "x", 1));
    T_EQ_U64(plat_file_atomic_cleanup(p), 1);
    T_CHECK(!plat_file_exists(stale));
    T_CHECK(plat_process_alive(plat_process_id()) && !plat_process_alive(0xfffffff0u));
    // read-only
    T_CHECK(plat_file_set_readonly(p, 1));
    T_CHECK(!plat_file_write(p, "no", 2));
    T_CHECK(plat_file_set_readonly(p, 0));
    // append
    join(q, sizeof q, root, "log.txt");
    PlatAppend *ap = plat_append_open(q);
    T_CHECK(ap && plat_append_write(ap, "one\n", 4) && plat_append_write(ap, "two\n", 4));
    T_EQ_U64(plat_file_size(q), 8);
    // lock: taken once per process; a second process would get 0
    join(d, sizeof d, root, "lock");
    T_EQ_U64(plat_file_lock(d), 1);
    // positional reads and writes: a file no handle writes (plat_file_open shares reading only)
    join(q, sizeof q, root, "ro.txt");
    T_CHECK(plat_file_write(q, "one\ntwo\n", 8));
    PlatFile *f = plat_file_open(q);
    char buf[16] = {0};
    T_CHECK(f && plat_file_pread(f, buf, 3, 4) == 3 && !memcmp(buf, "two", 3));
    T_EQ_U64(plat_file_pread(f, buf, 3, 100), 0);
    PlatFileId id;
    T_CHECK(plat_file_id(f, &id) && id.size == 8 && id.write_time);
    const char *map = plat_file_map(f);
    T_CHECK(map && !memcmp(map, "one\ntwo\n", 8));
    plat_file_close(f);
    f = plat_file_open_unbuffered(q);
    T_CHECK(f != NULL);
    plat_file_close(f);
    // plat_fs_*
    join(d, sizeof d, root, "dir");
    T_EQ_U64(plat_fs_mkdir(d), PLAT_FS_OK);
    T_EQ_U64(plat_fs_mkdir(d), PLAT_FS_EXISTS);
    T_EQ_U64(plat_fs_kind(d), PLAT_FS_DIR);
    T_EQ_U64(plat_fs_kind(p), PLAT_FS_FILE);
    join(q, sizeof q, d, "new.bin");
    int err = -1;
    f = plat_fs_create(q, &err);
    T_CHECK(f != NULL);
    T_EQ_U64(plat_file_pwrite(f, "0123456789", 10, 0), 10);
    T_EQ_U64(plat_file_pwrite(f, "AB", 2, 20), 2);
    T_EQ_U64(plat_file_set_size(f, 16), PLAT_FS_OK);
    T_CHECK(plat_file_fsync(f));
    plat_file_close(f);
    T_EQ_U64(plat_file_size(q), 16);
    T_CHECK(plat_fs_create(q, &err) == NULL && err == PLAT_FS_EXISTS);
    f = plat_fs_open(q, 0, &err);
    T_CHECK(f && plat_file_pread(f, buf, 4, 6) == 4 && !memcmp(buf, "6789", 4));
    plat_file_close(f);
    char missing[PLAT_PATH_MAX];
    join(missing, sizeof missing, d, "missing");
    T_CHECK(plat_fs_open(missing, 1, &err) == NULL && err == PLAT_FS_NOT_FOUND);
    T_EQ_U64(plat_fs_os_error(), ERROR_FILE_NOT_FOUND);
    char l[PLAT_PATH_MAX];
    join(l, sizeof l, d, "hard.bin");
    T_EQ_U64(plat_fs_link(q, l), PLAT_FS_OK);
    T_EQ_U64(plat_fs_links(q), 2);
    Seen s = {0};
    T_EQ_U64(plat_fs_list(d, seen_fs, &s), PLAT_FS_OK);
    T_CHECK(s.n == 2 && s.files == 2 && s.bytes == 32);
    T_EQ_U64(plat_fs_rmdir(d), PLAT_FS_NOT_EMPTY);
    char busy[256] = "x";
    f = plat_fs_open(l, 0, NULL);
    plat_fs_busy_reason(d, busy, sizeof busy);   // our own open file: this process, by name
    plat_file_close(f);
    printf("busy reason: [%s]\n", busy);
    char d2[PLAT_PATH_MAX];
    join(d2, sizeof d2, root, "dir2");
    T_EQ_U64(plat_fs_rename(d, d2, 1), PLAT_FS_OK);
    T_EQ_U64(plat_fs_rename(p, d2, 0), PLAT_FS_EXISTS);   // never replaces
    plat_fs_sync_dir(d2);
    join(q, sizeof q, d2, "new.bin");
    join(l, sizeof l, d2, "hard.bin");
    T_CHECK(plat_file_set_readonly(l, 1));
    T_EQ_U64(plat_fs_unlink(l), PLAT_FS_OK);   // a read-only one too
    T_EQ_U64(plat_fs_unlink(q), PLAT_FS_OK);
    T_EQ_U64(plat_fs_unlink(q), PLAT_FS_NOT_FOUND);
    T_EQ_U64(plat_fs_rmdir(d2), PLAT_FS_OK);
    // plat_file_list by suffix
    join(q, sizeof q, root, "x.in");
    plat_file_write(q, "", 0);
    Seen e = {0};
    T_CHECK(plat_file_list(root, ".in", seen_file, &e) && e.n == 1 && !strcmp(e.names[0], "x.in"));
    plat_file_delete(q);
    T_CHECK(!plat_file_exists(q));
    // stdio sync and 64-bit seeks
    join(q, sizeof q, root, "stdio.bin");
    FILE *fp = fopen(q, "wb");
    T_CHECK(fp && fwrite("abc", 1, 3, fp) == 3 && plat_file_sync(fp));
    T_CHECK(plat_fseek64(fp, 0, SEEK_END) == 0 && plat_ftell64(fp) == 3);
    fclose(fp);
    plat_file_delete(q);
    char full[PLAT_PATH_MAX];
    T_CHECK(plat_full_path("rel\\x.txt", full, sizeof full) && full[1] == ':' && strstr(full, "rel\\x.txt"));
}

// Directories nested past MAX_PATH (260): every call takes the \\?\ form.
static void long_paths(void) {
    char p[PLAT_PATH_MAX], seg[64];
    snprintf(p, sizeof p, "%s", root);
    int levels = 0;
    while (strlen(p) < 400) {
        snprintf(seg, sizeof seg, "\\%s_%02d", "a_rather_long_directory_name_for_the_test", levels++);
        strncat(p, seg, sizeof p - strlen(p) - 1);
    }
    plat_file_mkdir_p(p);
    T_CHECK(plat_dir_exists(p));
    T_EQ_U64(plat_fs_kind(p), PLAT_FS_DIR);
    char f[PLAT_PATH_MAX];
    snprintf(f, sizeof f, "%s/file.txt", p);   // a forward slash too
    T_CHECK(strlen(f) > 400);
    T_CHECK(plat_file_write(f, "deep", 4));
    T_CHECK(plat_file_exists(f));
    T_EQ_U64(plat_file_size(f), 4);
    uint64_t n = 0;
    uint8_t *b = plat_file_read(f, &n);
    T_CHECK(b && n == 4 && !memcmp(b, "deep", 4));
    free(b);
    T_CHECK(plat_file_write_atomic(f, "deeper", 6));
    PlatFile *h = plat_file_open(f);
    char buf[8] = {0};
    T_CHECK(h && plat_file_pread(h, buf, 6, 0) == 6 && !memcmp(buf, "deeper", 6));
    plat_file_close(h);
    Seen s = {0};
    T_EQ_U64(plat_fs_list(p, seen_fs, &s), PLAT_FS_OK);
    T_CHECK(s.n == 1 && !strcmp(s.names[0], "file.txt"));
    Seen e = {0};
    T_CHECK(plat_file_list(p, ".txt", seen_file, &e) && e.n == 1);
    T_EQ_U64(plat_fs_unlink(f), PLAT_FS_OK);
    // remove the levels again, innermost first
    while (levels--) {
        T_EQ_U64(plat_fs_rmdir(p), PLAT_FS_OK);
        *plat_last_sep(p) = 0;
    }
}

// ---- child processes: this executable again, in echo mode
static int echo_child(void) {
    char buf[256];
    DWORD got, put;
    HANDLE in = GetStdHandle(STD_INPUT_HANDLE), out = GetStdHandle(STD_OUTPUT_HANDLE);
    while (ReadFile(in, buf, sizeof buf, &got, NULL) && got) {
        for (DWORD i = 0; i < got; i++) buf[i] = buf[i] >= 'a' && buf[i] <= 'z' ? buf[i] - 32 : buf[i];
        WriteFile(out, buf, got, &put, NULL);
    }
    return 0;
}

static void process(void) {
    char exe[PLAT_PATH_MAX];
    T_CHECK(plat_exe_path(exe, sizeof exe) && strstr(exe, "t_win32_fs"));
    plat_setenv("CRADLEKIT_TEST_ECHO", "1");
    uint32_t err = 0;
    PlatChild *c = plat_child_start(exe, "an-argument", &err);
    plat_setenv("CRADLEKIT_TEST_ECHO", NULL);
    T_CHECK(c != NULL);
    if (c) {
        T_CHECK(plat_child_write(c, "ping", 4));
        char buf[16] = {0};
        long got = 0;
        while (got < 4) {
            long k = plat_child_read(c, buf + got, sizeof buf - 1 - (size_t)got);
            if (k <= 0) break;
            got += k;
        }
        T_CHECK(got == 4 && !strcmp(buf, "PING"));
        plat_child_stop(c);
    }
    T_CHECK(plat_child_start("C:\\no\\such\\program.exe", NULL, &err) == NULL && err != 0);
    // environment
    char v[64];
    T_CHECK(plat_setenv("CRADLEKIT_TEST_VAR", "värde"));
    T_CHECK(plat_getenv("CRADLEKIT_TEST_VAR", v, sizeof v) == strlen("värde") && !strcmp(v, "värde"));
    T_CHECK(getenv("CRADLEKIT_TEST_VAR") != NULL);   // the C runtime's copy too
    T_CHECK(plat_setenv("CRADLEKIT_TEST_VAR", ""));
    T_EQ_U64(plat_getenv("CRADLEKIT_TEST_VAR", v, sizeof v), 0);
    // modules
    char name[256];
    uintptr_t base = 0;
    T_CHECK(plat_module_of((uintptr_t)process, name, sizeof name, &base) && base == plat_exe_base());
    T_CHECK(strstr(name, "t_win32_fs") != NULL);
    T_CHECK(!plat_module_of(16ull << 40, name, sizeof name, &base));
    void *k32 = plat_lib_open("kernel32.dll");
    T_CHECK(k32 && plat_lib_sym(k32, "GetTickCount64") && !plat_lib_sym(k32, "NoSuchFunction"));
    T_CHECK(plat_lib_open("no-such-library.dll") == NULL);
    T_CHECK(plat_handlers_save() == NULL && plat_handlers_restore(NULL) == 0);
    uint8_t rnd[32] = {0}, zero[32] = {0};
    T_CHECK(plat_random(rnd, sizeof rnd) && memcmp(rnd, zero, sizeof rnd));
    char os[64];
    T_CHECK(plat_os_version(os, sizeof os) && !strncmp(os, "Windows 10.0.", 13));
    printf("os: %s, ui language %s, locale %s\n", os, plat_ui_language(), plat_user_locale());
    char font[PLAT_PATH_MAX];
    if (plat_font_path("ja", font, sizeof font)) T_CHECK(plat_file_exists(font));
    T_CHECK(!plat_font_path("xx", font, sizeof font));
    float a, b2, c2;
    plat_mem_info(&a, &b2, &c2);
    T_CHECK(b2 > 0 && a > 0 && c2 > 0);
    double pm, um, lm;
    plat_commit_info(&pm, &um, &lm);
    T_CHECK(pm > 0 && um > 0 && lm >= um);
    uint64_t res, priv;
    plat_process_memory(&res, &priv);
    T_CHECK(res && priv);
    PlatLoad *ld = plat_load_open(NULL, -1);
    T_CHECK(ld != NULL);
    plat_cpu_load(ld, &a, &b2, &c2);
    T_CHECK(a == -1 && b2 == -1);   // the first call has nothing to compare with
    plat_sleep_ms(50);
    plat_cpu_load(ld, &a, &b2, &c2);
    T_CHECK(a >= 0 && a <= 100.5f && b2 >= 0);
    plat_gpu_load(ld, &a, &b2);
    plat_load_close(ld);
    T_EQ_U64(plat_gpu_vram_mib(0, 0, NULL), 0);
    uint64_t avail;
    int sw;
    T_CHECK(!plat_mem_avail(&avail, &avail, &avail, &sw) && !plat_mem_trim());
}

static int walked;
static void walk_fn(uint64_t base, uint64_t size, int kind, void *arg) { (void)base, (void)size, (void)arg, walked += kind == 2; }

int main(void) {
    char v[8];
    if (plat_getenv("CRADLEKIT_TEST_ECHO", v, sizeof v)) return echo_child();
    char tmp[PLAT_PATH_MAX];
    T_CHECK(plat_temp_dir(tmp, sizeof tmp) && !strchr("\\/", tmp[strlen(tmp) - 1]));
    snprintf(root, sizeof root, "%s\\cradlekit-t_win32_fs-%u", tmp, plat_process_id());
    T_EQ_U64(plat_fs_mkdir(root), PLAT_FS_OK);
    files();
    long_paths();
    process();
    plat_mem_walk(walk_fn, NULL);
    T_CHECK(walked > 0);
    // clean-up: what files() left in root
    const char *left[] = {"a.bin", "log.txt", "lock", "ro.txt"};
    for (size_t i = 0; i < sizeof left / sizeof *left; i++) {
        char p[PLAT_PATH_MAX];
        join(p, sizeof p, root, left[i]);
        plat_file_delete(p);
    }
    Seen s = {0};
    plat_fs_list(root, seen_fs, &s);
    for (int i = 0; i < s.n && i < 8; i++) fprintf(stderr, "left behind: %s\n", s.names[i]);
    T_EQ_U64(s.n, 0);
    T_EQ_U64(plat_fs_rmdir(root), PLAT_FS_OK);
    return T_DONE();
}
#else
int main(void) { return 0; }
#endif
