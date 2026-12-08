// SPDX-License-Identifier: GPL-3.0-or-later
// Sources: Orbitals runtime/platform/ps5_fs.c @ c7036a4 + working tree of 2026-11-29 and DKB Recomp runtime/platform/ps5.c @ 465a0f1 (GPL-3.0-or-later); file modes after PS5_Grapnel @ 1c1ef33 (GPL-3.0).
// PS5 implementation of platform.h, files and the file system (the parts: ps5_int.h): POSIX on the console's FreeBSD
// libc, as DKB Recomp's PS5 port has them. What differs from darwin_fs.c:
// - The data root (the settings, logs, saves, caches, the shader folder, romfs/ and exefs/ or the game's .nup) is
//   <env_prefix>PS5_ROOT, else plat_config.ps5_data_dir ("/data/<game>": ShadowMountPlus lets a title see /data), made
//   when missing and writable, else the title's own folder /app0. plat_exe_path answers <root>/<exe_name> (ps5_sys.c),
//   so every "beside the executable" path of the runtime lands there.
// - Read-only runs (<env_prefix>PS5_READONLY=1 in env.txt): nothing is written to the console's storage. A GPU hang
//   powers the console off, and twice one that came while a title was writing to internal storage left the storage
//   needing a factory reset (fw 13.60, Grapnel). Every write here fails as a full disk would and fopen for writing is
//   refused (the link wraps it: __wrap_fopen, ps5_sys.c). Folders are still made. The profile folder (the saves) is the
//   exception: in a read-only run it is a copy in memory that takes writes and is dropped at exit (ps5_ramfs.c).
// - Files are 0666 and folders 0777, as Grapnel found it needs (a storage helper running as another identity may write
//   them too). No file mappings (a mapping would come out of the flexible pool) and no advisory locks.
// - Guest and registered native stack buffers are backed before a read or write names them (ps5_back_for_syscall: an unbacked page is EFAULT).
#define _BSD_SOURCE
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

#include "platform.h"
#include "platform_file_map.h"
#include "ps5_int.h"

// A title has no terminal descriptors. FFmpeg uses this to choose coloured logging.
int __wrap_isatty(int fd) {
    if (fcntl(fd, F_GETFD) >= 0) errno = ENOTTY;
    return 0;
}

#define FILE_MODE 0666
#define DIR_MODE 0777

// ---- the data root and the read-only mode

static char data_root[PATH_MAX];

const char *ps5_root(void) {
    if (data_root[0]) return data_root;
    const char *e = ps5_getenv("PS5_ROOT"), *def = plat_config.ps5_data_dir;
    struct stat st;
    if (e && *e) snprintf(data_root, sizeof data_root, "%s", e);
    else if (def && *def && !stat(def, &st) && S_ISDIR(st.st_mode)) snprintf(data_root, sizeof data_root, "%s", def);
    else if (def && *def && !stat("/data", &st) && S_ISDIR(st.st_mode) && !ps5_readonly() && !mkdir(def, DIR_MODE))
        snprintf(data_root, sizeof data_root, "%s", def);
    else snprintf(data_root, sizeof data_root, "/app0");
    return data_root;
}

static int ro_mode = -1;
int ps5_readonly(void) {
    if (ro_mode < 0) {
        const char *e = ps5_getenv("PS5_READONLY");
        ro_mode = e && *e && strcmp(e, "0");
    }
    return ro_mode;
}

// After env.txt was read: its <env_prefix>PS5_ROOT moves the data root for everything after (env.txt itself is always
// read from the root found without it). A test title built beside a game's own title keeps its env.txt in a folder of
// its own and points the root at the game's data, read-only.
void ps5_settings_reread(void) {
    ro_mode = -1;
    const char *e = ps5_getenv("PS5_ROOT");
    if (e && *e && strcmp(e, data_root)) snprintf(data_root, sizeof data_root, "%s", e);
    ps5_ram_reread();
}

#define RO_FAIL(v) do { if (ps5_readonly()) { errno = EROFS; return v; } } while (0)

// ---- whole files

int plat_file_exists(const char *path) {
    if (ps5_ram_path(path)) return ps5_ram_kind(path) == PLAT_FS_FILE;
    struct stat st;
    return !stat(path, &st) && !S_ISDIR(st.st_mode);
}

int plat_dir_exists(const char *path) {
    if (ps5_ram_path(path)) return ps5_ram_kind(path) == PLAT_FS_DIR;
    struct stat st;
    return !stat(path, &st) && S_ISDIR(st.st_mode);
}

// Relative paths are the data root's: a title's working directory is not a folder of its own.
int plat_full_path(const char *path, char *out, size_t cap) {
    if (path[0] == '/') return snprintf(out, cap, "%s", path) < (int)cap;
    return snprintf(out, cap, "%s/%s", ps5_root(), path) < (int)cap;
}

void plat_file_mkdir_p(const char *path) {
    if (ps5_ram_path(path)) return ps5_ram_mkdir_p(path);
    char tmp[PATH_MAX];
    if (snprintf(tmp, sizeof tmp, "%s", path) >= (int)sizeof tmp) return;
    for (char *p = tmp + 1; *p; p++) {
        if (*p == '/' || *p == '\\') {
            *p = 0;
            mkdir(tmp, DIR_MODE);
            *p = '/';
        }
    }
    mkdir(tmp, DIR_MODE);
}

static int write_all(int fd, const void *data, size_t n) {
    const uint8_t *p = data;
    if (!ps5_back_for_syscall(data, n, 0)) return errno = EFAULT, 0;
    while (n) {
        ssize_t k = write(fd, p, n);
        if (k < 0 && errno == EINTR) continue;
        if (k <= 0) return 0;
        p += k, n -= (size_t)k;
    }
    return 1;
}

uint8_t *plat_file_read(const char *path, uint64_t *size) {
    if (ps5_ram_path(path)) return ps5_ram_read(path, size);
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return NULL;
    struct stat st;
    uint8_t *buf = NULL;
    if (!fstat(fd, &st) && S_ISREG(st.st_mode) && st.st_size > 0 && st.st_size < (1ll << 30)) {
        buf = malloc((size_t)st.st_size + 1);
        size_t got = 0;
        while (buf && got < (size_t)st.st_size) {
            ssize_t k = read(fd, buf + got, (size_t)st.st_size - got);
            if (k < 0 && errno == EINTR) continue;
            if (k <= 0) break;
            got += (size_t)k;
        }
        if (buf && got != (size_t)st.st_size) {
            free(buf);
            buf = NULL;
        }
        if (buf) {
            buf[st.st_size] = 0;
            *size = (uint64_t)st.st_size;
        }
    }
    close(fd);
    return buf;
}

int plat_file_write(const char *path, const void *data, size_t n) {
    if (ps5_ram_path(path)) return ps5_ram_write(path, data, n);
    RO_FAIL(0);
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, FILE_MODE);
    if (fd < 0) return 0;
    int ok = write_all(fd, data, n);
    return close(fd) == 0 && ok;
}

// An append file (the log) is the kernel log while ps5_log_klog says so: the handle -1.
#define APPEND_KLOG ((PlatAppend *)(intptr_t)-1)
PlatAppend *plat_append_open(const char *path) {
    if (ps5_log_klog()) return APPEND_KLOG;
    if (ps5_ram_path(path)) return ps5_ram_append_open(path);
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC | O_APPEND | O_CLOEXEC, FILE_MODE);
    return fd < 0 ? NULL : (PlatAppend *)(intptr_t)(fd + 1);
}

int plat_append_write(PlatAppend *f, const void *data, size_t n) {
    if (f == APPEND_KLOG) {
        // stderr already goes to the kernel log through the ring (ps5_sys.c), and the log writes every line to stderr
        // as well: a second copy here was sent synchronously, at the kernel log's pace, and twice per line
        if (!ps5_klog_ring_on()) ps5_klog_write(data, n);
        return 1;
    }
    if (ps5_ram_handle(f)) return ps5_ram_append_write(f, data, n);
    if (!ps5_back_for_syscall(data, n, 0)) return errno = EFAULT, 0;
    int fd = (int)(intptr_t)f - 1;
    ssize_t k;
    do k = write(fd, data, n);
    while (k < 0 && errno == EINTR);
    return k == (ssize_t)n;
}

static void sync_dir_of(const char *path) {
    char dir[PATH_MAX];
    if (snprintf(dir, sizeof dir, "%s", path) >= (int)sizeof dir) return;
    char *slash = strrchr(dir, '/');
    if (slash == dir) slash[1] = 0;
    else if (slash) *slash = 0;
    else strcpy(dir, ".");
    int fd = open(dir, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (fd >= 0) {
        fsync(fd);
        close(fd);
    }
}

int plat_file_replace(const char *from, const char *to) {
    if (ps5_ram_path(from)) return ps5_ram_replace(from, to);
    RO_FAIL(0);
    if (rename(from, to)) return 0;
    sync_dir_of(to);
    return 1;
}

int plat_file_write_atomic(const char *path, const void *data, size_t n) {
    if (ps5_ram_path(path)) return ps5_ram_write(path, data, n);   // nothing in memory is left half written
    RO_FAIL(0);
    if (access(path, W_OK) && errno != ENOENT) return 0;
    char tmp[PATH_MAX + 48];
    int len = snprintf(tmp, sizeof tmp, "%s.%u.%u.tmp", path, plat_process_id(), plat_thread_id());
    if (len < 0 || len >= (int)sizeof tmp) return 0;
    int fd = open(tmp, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, FILE_MODE);
    if (fd < 0) return 0;
    int ok = write_all(fd, data, n) && fsync(fd) == 0;
    ok = close(fd) == 0 && ok;
    if (ok && !rename(tmp, path)) {
        sync_dir_of(path);
        return 1;
    }
    unlink(tmp);
    return 0;
}

// The cache variants (DKB): as plat_file_write_atomic and plat_file_replace without the flush to the disk.
int plat_file_write_cache(const char *path, const void *data, size_t n) {
    if (ps5_ram_path(path)) return ps5_ram_write(path, data, n);
    RO_FAIL(0);
    if (access(path, W_OK) && errno != ENOENT) return 0;
    char tmp[PATH_MAX + 48];
    int len = snprintf(tmp, sizeof tmp, "%s.%u.%u.tmp", path, plat_process_id(), plat_thread_id());
    if (len < 0 || len >= (int)sizeof tmp) return 0;
    int fd = open(tmp, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, FILE_MODE);
    if (fd < 0) return 0;
    int ok = write_all(fd, data, n);
    ok = close(fd) == 0 && ok;
    if (ok && !rename(tmp, path)) return 1;
    unlink(tmp);
    return 0;
}

int plat_file_replace_cache(const char *from, const char *to) {
    if (ps5_ram_path(from)) return ps5_ram_replace(from, to);
    RO_FAIL(0);
    return rename(from, to) == 0;
}

int plat_file_flush(const char *path) {
    if (ps5_ram_path(path)) return ps5_ram_kind(path) == PLAT_FS_FILE;   // nothing to flush in memory
    RO_FAIL(0);
    int fd = open(path, O_WRONLY | O_CLOEXEC);
    if (fd < 0) return 0;
    int ok = fsync(fd) == 0;
    close(fd);
    return ok;
}

int plat_file_sync(FILE *f) { return !fflush(f) && !fsync(fileno(f)); }

int plat_file_truncate(const char *path, uint64_t size) {
    if (ps5_ram_path(path)) {
        PlatFile *f = ps5_ram_open(path, 1, NULL);
        int ok = f && ps5_ram_set_size(f, size) == PLAT_FS_OK;
        if (f) ps5_ram_close(f);
        return ok;
    }
    RO_FAIL(0);
    return truncate(path, (off_t)size) == 0;
}

void plat_file_delete(const char *path) {
    if (ps5_ram_path(path)) ps5_ram_unlink(path);
    else if (!ps5_readonly()) unlink(path);
}

int64_t plat_file_size(const char *path) {
    if (ps5_ram_path(path)) return ps5_ram_size(path);
    struct stat st;
    return stat(path, &st) ? -1 : (int64_t)st.st_size;
}

int plat_file_set_readonly(const char *path, int on) {
    if (ps5_ram_path(path)) return ps5_ram_kind(path) != PLAT_FS_MISSING;   // no attributes in memory
    RO_FAIL(0);
    struct stat st;
    if (stat(path, &st)) return 0;
    mode_t m = on ? st.st_mode & ~(mode_t)0222 : st.st_mode | S_IWUSR;
    return chmod(path, m & 07777) == 0;
}

// The console runs one title at a time, so no second process of this title can hold the lock; nothing is written to
// the storage for it (no advisory lock is known to hold on the /data view a title sees).
int plat_file_lock(const char *path) {
    (void)path;
    return 1;
}

int plat_file_list(const char *dir, const char *ext, int (*cb)(const char *name, void *ctx), void *ctx) {
    if (ps5_ram_path(dir)) return ps5_ram_file_list(dir, ext, cb, ctx);
    DIR *d = opendir(dir);
    if (!d) return 0;
    size_t el = strlen(ext);
    for (struct dirent *e; (e = readdir(d));) {
        size_t n = strlen(e->d_name);
        if (n < el || strcmp(e->d_name + n - el, ext) || e->d_name[0] == '.') continue;
        if (!cb(e->d_name, ctx)) break;
    }
    closedir(d);
    return 1;
}

// ---- open files

PlatFile *plat_file_open(const char *path) {
    if (ps5_ram_path(path)) return ps5_ram_open(path, 0, NULL);
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    return fd < 0 ? NULL : (PlatFile *)(intptr_t)(fd + 1);
}

PlatFile *plat_file_open_unbuffered(const char *path) { return plat_file_open(path); }

static int fd_of(PlatFile *f) { return (int)(intptr_t)f - 1; }

void plat_file_close(PlatFile *f) {
    if (ps5_ram_handle(f)) ps5_ram_close(f);
    else if (f) close(fd_of(f));
}

int64_t plat_file_pread(PlatFile *f, void *buf, uint32_t n, uint64_t off) {
    if (ps5_ram_handle(f)) {
        const int64_t got = ps5_ram_pread(f, buf, n, off);
        if (got > 0) plat_win_mark_range((uintptr_t)buf, (uint64_t)got);
        return got;
    }
    if (!ps5_back_for_syscall(buf, n, 1)) return errno = EFAULT, -1;
    ssize_t k;
    do k = pread(fd_of(f), buf, n, (off_t)off);
    while (k < 0 && errno == EINTR);
    if (k > 0) plat_win_mark_range((uintptr_t)buf, (uint64_t)k);
    return k >= 0 ? k : errno == EFAULT ? -2 : -1;
}

int plat_file_id(PlatFile *f, PlatFileId *out) {
    if (ps5_ram_handle(f)) return ps5_ram_file_id(f, out);
    struct stat st;
    if (fstat(fd_of(f), &st)) return 0;
    *out = (PlatFileId){(uint64_t)st.st_dev, (uint64_t)st.st_ino, (uint64_t)st.st_size,
                        (uint64_t)st.st_mtim.tv_sec * 1000000000u + (uint64_t)st.st_mtim.tv_nsec,
                        (uint64_t)st.st_ctim.tv_sec * 1000000000u + (uint64_t)st.st_ctim.tv_nsec};
    return 1;
}

// No file mappings for a title: a mapping would come out of the flexible pool. Callers (the RomFS) read positionally.
const void *plat_file_map(PlatFile *f) {
    (void)f;
    return NULL;
}

void *plat_file_map_write(PlatFile *f, size_t n) {
    (void)f;
    (void)n;
    return NULL;
}

void plat_file_unmap_write(void *data, size_t n) {
    (void)data;
    (void)n;
}

// ---- the host file system under the game's save data

static __thread int fs_errno;
int plat_fs_os_error(void) { return fs_errno; }

static int fs_err(int e) {
    fs_errno = e;
    switch (e) {
    case ENOENT: case ENOTDIR: return PLAT_FS_NOT_FOUND;
    case EEXIST: return PLAT_FS_EXISTS;
    case ENOTEMPTY: return PLAT_FS_NOT_EMPTY;
    case EBUSY: case ETXTBSY: return PLAT_FS_BUSY;
    default: return PLAT_FS_ERROR;
    }
}

// lstat, else stat: on the console's /data (a nullfs view ShadowMountPlus gives the title) lstat has been seen to fail
// on a folder stat finds (DKB's port).
int plat_fs_kind(const char *path) {
    if (ps5_ram_path(path)) return ps5_ram_kind(path);
    struct stat st;
    if (lstat(path, &st) && stat(path, &st)) return PLAT_FS_MISSING;
    return S_ISLNK(st.st_mode) ? PLAT_FS_LINK : S_ISDIR(st.st_mode) ? PLAT_FS_DIR : PLAT_FS_FILE;
}

// A folder that is already there is PLAT_FS_EXISTS whatever mkdir answered (on the console's /data a mkdir over an
// existing folder does not always fail with EEXIST), and in a read-only run too, so callers that make their folders
// at start (fs_host.c make_dirs) go on. Folders are made in a read-only run: the runtime makes them at start, long
// before the GPU has work, and a folder is no file's contents. A failure is said on stderr with what stat and lstat
// answer (DKB: the /data view's answers were the open question).
int plat_fs_mkdir(const char *path) {
    if (ps5_ram_path(path)) return ps5_ram_mkdir(path);
    struct stat st;
    if (!stat(path, &st) && S_ISDIR(st.st_mode)) return PLAT_FS_EXISTS;
    if (!mkdir(path, DIR_MODE)) return PLAT_FS_OK;
    int e = errno;
    struct stat lst;
    fprintf(stderr, "platform: mkdir %s: errno %d; stat %d, lstat %d\n", path, e, stat(path, &st), lstat(path, &lst));
    return !stat(path, &st) && S_ISDIR(st.st_mode) ? PLAT_FS_EXISTS : fs_err(e);
}

int plat_fs_rmdir(const char *path) {
    if (ps5_ram_path(path)) return ps5_ram_rmdir(path);
    RO_FAIL(fs_err(EROFS));
    struct stat st;
    if (!lstat(path, &st) && S_ISLNK(st.st_mode)) return unlink(path) ? fs_err(errno) : PLAT_FS_OK;
    if (!rmdir(path)) return PLAT_FS_OK;
    int e = errno;
    fprintf(stderr, "platform: rmdir %s: errno %d\n", path, e);
    return fs_err(e);
}

int plat_fs_unlink(const char *path) {
    if (ps5_ram_path(path)) return ps5_ram_unlink(path);
    RO_FAIL(fs_err(EROFS));
    if (!unlink(path)) return PLAT_FS_OK;
    int e = errno;
    fprintf(stderr, "platform: unlink %s: errno %d\n", path, e);
    return fs_err(e);
}

// No renameat2 or RENAME_EXCL here: the check first, as darwin_fs.c does on a file system without it.
int plat_fs_rename(const char *from, const char *to, int durable) {
    if (ps5_ram_path(from)) return ps5_ram_rename(from, to);
    RO_FAIL(fs_err(EROFS));
    if (plat_fs_kind(to) != PLAT_FS_MISSING) return PLAT_FS_EXISTS;
    if (rename(from, to)) return fs_err(errno);
    if (durable) {
        sync_dir_of(from);
        sync_dir_of(to);
    }
    return PLAT_FS_OK;
}

int plat_fs_link(const char *existing, const char *path) {
    if (ps5_ram_path(path)) return fs_err(EXDEV);   // callers copy instead
    RO_FAIL(fs_err(EROFS));
    return link(existing, path) ? fs_err(errno) : PLAT_FS_OK;
}

int plat_fs_links(const char *path) {
    if (ps5_ram_path(path)) return ps5_ram_kind(path) == PLAT_FS_FILE;
    struct stat st;
    return stat(path, &st) ? 0 : (int)st.st_nlink;
}

void plat_fs_sync_dir(const char *path) {
    if (ps5_ram_path(path)) return;
    int fd = open(path, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (fd >= 0) {
        fsync(fd);
        close(fd);
    }
}

void plat_fs_busy_reason(const char *dir, char *out, size_t cap) {
    (void)dir;
    if (cap) *out = 0;
}

int plat_fs_list(const char *dir, int (*cb)(const char *name, int kind, uint64_t size, void *ctx), void *ctx) {
    if (ps5_ram_path(dir)) return ps5_ram_list(dir, cb, ctx);
    DIR *d = opendir(dir);
    if (!d) return fs_err(errno);
    for (struct dirent *e; (e = readdir(d));) {
        if (!strcmp(e->d_name, ".") || !strcmp(e->d_name, "..")) continue;
        // (without following links, else following them, else the entry's own type: on the console's /data the first
        // has been seen to fail where stat works, and an entry left out was never deleted)
        struct stat st;
        int kind;
        uint64_t size = 0;
        if (!fstatat(dirfd(d), e->d_name, &st, AT_SYMLINK_NOFOLLOW) || !fstatat(dirfd(d), e->d_name, &st, 0)) {
            kind = S_ISLNK(st.st_mode) ? PLAT_FS_LINK : S_ISDIR(st.st_mode) ? PLAT_FS_DIR : PLAT_FS_FILE;
            size = kind == PLAT_FS_FILE ? (uint64_t)st.st_size : 0;
        } else if (e->d_type == DT_DIR) kind = PLAT_FS_DIR;
        else if (e->d_type == DT_LNK) kind = PLAT_FS_LINK;
        else kind = PLAT_FS_FILE;
        if (!cb(e->d_name, kind, size, ctx)) break;
    }
    closedir(d);
    return PLAT_FS_OK;
}

PlatFile *plat_fs_open(const char *path, int write, int *err) {
    if (ps5_ram_path(path)) return ps5_ram_open(path, write, err);
    if (write && ps5_readonly()) {
        if (err) *err = fs_err(EROFS);
        return NULL;
    }
    struct stat st;
    int fd = open(path, (write ? O_RDWR : O_RDONLY) | O_CLOEXEC);
    if (fd >= 0 && (fstat(fd, &st) || !S_ISREG(st.st_mode))) {
        close(fd);
        fd = -1, errno = ENOENT;
    }
    if (fd < 0 && err) *err = fs_err(errno);
    return fd < 0 ? NULL : (PlatFile *)(intptr_t)(fd + 1);
}

PlatFile *plat_fs_create(const char *path, int *err) {
    if (ps5_ram_path(path)) return ps5_ram_create(path, err);
    if (ps5_readonly()) {
        if (err) *err = fs_err(EROFS);
        return NULL;
    }
    int fd = open(path, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, FILE_MODE);
    if (fd < 0 && err) *err = fs_err(errno);
    return fd < 0 ? NULL : (PlatFile *)(intptr_t)(fd + 1);
}

int64_t plat_file_pwrite(PlatFile *f, const void *buf, uint32_t n, uint64_t off) {
    if (ps5_ram_handle(f)) return ps5_ram_pwrite(f, buf, n, off);
    RO_FAIL(-1);
    if (!ps5_back_for_syscall(buf, n, 0)) return errno = EFAULT, -1;
    ssize_t k;
    do k = pwrite(fd_of(f), buf, n, (off_t)off);
    while (k < 0 && errno == EINTR);
    return k;
}

int plat_file_set_size(PlatFile *f, uint64_t size) {
    if (ps5_ram_handle(f)) return ps5_ram_set_size(f, size);
    RO_FAIL(fs_err(EROFS));
    return ftruncate(fd_of(f), (off_t)size) ? fs_err(errno) : 0;
}

int plat_file_fsync(PlatFile *f) { return ps5_ram_handle(f) || fsync(fd_of(f)) == 0; }

int plat_temp_dir(char *out, size_t cap) {
    int ok = snprintf(out, cap, "%s/tmp", ps5_root()) < (int)cap;
    if (ok && !ps5_readonly()) mkdir(out, DIR_MODE);
    return ok;
}
