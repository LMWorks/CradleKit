// SPDX-License-Identifier: GPL-3.0-or-later
// From Orbitals runtime/platform/darwin_fs.c @ c7036a4 (+ working tree 2026-11-29) and DKB Recomp runtime/platform/darwin.c @ 465a0f1.
// macOS implementation of platform.h, files and the file system (the parts: darwin_int.h). POSIX as in linux_fs.c;
// what differs: fsync leaves the data in the drive's cache on macOS (F_FULLFSYNC flushes it), renamex_np's RENAME_EXCL
// in place of renameat2's RENAME_NOREPLACE, F_NOCACHE in place of O_DIRECT, st_mtimespec.
#define _DARWIN_C_SOURCE
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "platform.h"
#include "platform_file_map.h"
#include "darwin_int.h"
#include "window_os.h"

// fsync on macOS hands the data to the drive, which may keep it in its cache across a power loss; F_FULLFSYNC asks
// the drive to write it out. Some file systems (network, FAT) refuse that: plain fsync then.
int darwin_fsync_full(int fd) {
    if (!fcntl(fd, F_FULLFSYNC)) return 0;
    return fsync(fd);
}

// ---- files

int plat_file_exists(const char *path) {
    struct stat st;
    return !stat(path, &st) && !S_ISDIR(st.st_mode);
}

int plat_dir_exists(const char *path) {
    struct stat st;
    return !stat(path, &st) && S_ISDIR(st.st_mode);
}

int plat_full_path(const char *path, char *out, size_t cap) {
    if (path[0] == '/') return snprintf(out, cap, "%s", path) < (int)cap;
    char cwd[PATH_MAX];
    if (!getcwd(cwd, sizeof cwd)) return 0;
    return snprintf(out, cap, "%s/%s", cwd, path) < (int)cap;
}

void plat_file_mkdir_p(const char *path) {
    char tmp[PATH_MAX];
    if (snprintf(tmp, sizeof tmp, "%s", path) >= (int)sizeof tmp) return;
    for (char *p = tmp + 1; *p; p++) {
        if (*p == '/' || *p == '\\') {
            *p = 0;
            mkdir(tmp, 0755);
            *p = '/';
        }
    }
    mkdir(tmp, 0755);
}

static int write_all(int fd, const void *data, size_t n) {
    const uint8_t *p = data;
    while (n) {
        ssize_t k = write(fd, p, n);
        if (k < 0 && errno == EINTR) continue;
        if (k <= 0) return 0;
        p += k, n -= (size_t)k;
    }
    return 1;
}

uint8_t *plat_file_read(const char *path, uint64_t *size) {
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
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (fd < 0) return 0;
    int ok = write_all(fd, data, n);
    return close(fd) == 0 && ok;
}

// O_APPEND makes each write land whole at the end of the file, from any thread.
PlatAppend *plat_append_open(const char *path) {
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC | O_APPEND | O_CLOEXEC, 0644);
    return fd < 0 ? NULL : (PlatAppend *)(intptr_t)(fd + 1);
}

int plat_append_write(PlatAppend *f, const void *data, size_t n) {
    int fd = (int)(intptr_t)f - 1;
    ssize_t k;
    do k = write(fd, data, n);
    while (k < 0 && errno == EINTR);
    return k == (ssize_t)n;
}

// Flushes the directory holding path, so a rename into it survives a crash.
static void sync_dir_of(const char *path) {
    char dir[PATH_MAX];
    if (snprintf(dir, sizeof dir, "%s", path) >= (int)sizeof dir) return;
    char *slash = strrchr(dir, '/');
    if (slash == dir) slash[1] = 0;
    else if (slash) *slash = 0;
    else strcpy(dir, ".");
    int fd = open(dir, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (fd >= 0) {
        darwin_fsync_full(fd);
        close(fd);
    }
}

int plat_file_replace(const char *from, const char *to) {
    if (rename(from, to)) return 0;
    sync_dir_of(to);
    return 1;
}

// path.<pid>.<tid>.tmp written (and, durable, flushed to the disk), then renamed over path. A rename replaces a
// read-only file here (only the folder's permission counts) but not on Windows: a file the player made read-only (an
// .ini set read-only) stays as it is on both.
static int write_via_tmp(const char *path, const void *data, size_t n, int durable) {
    char tmp[PATH_MAX + 48];
    int len = snprintf(tmp, sizeof tmp, "%s.%u.%u.tmp", path, plat_process_id(), plat_thread_id());
    if (len < 0 || len >= (int)sizeof tmp) return 0;
    if (access(path, W_OK) && errno != ENOENT) return 0;
    int fd = open(tmp, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (fd < 0) return 0;
    int ok = write_all(fd, data, n) && (!durable || darwin_fsync_full(fd) == 0);
    ok = close(fd) == 0 && ok;
    if (ok && !rename(tmp, path)) {
        if (durable) sync_dir_of(path);
        return 1;
    }
    unlink(tmp);
    return 0;
}

int plat_file_write_atomic(const char *path, const void *data, size_t n) { return write_via_tmp(path, data, n, 1); }

// See platform.h: replace and write_atomic for re-derivable cache files, without the flush to the disk.
int plat_file_write_cache(const char *path, const void *data, size_t n) { return write_via_tmp(path, data, n, 0); }
int plat_file_replace_cache(const char *from, const char *to) { return rename(from, to) == 0; }

int plat_file_flush(const char *path) {
    int fd = open(path, O_WRONLY | O_CLOEXEC);
    if (fd < 0) return 0;
    int ok = darwin_fsync_full(fd) == 0;
    close(fd);
    return ok;
}

int plat_file_sync(FILE *f) { return !fflush(f) && !darwin_fsync_full(fileno(f)); }

void plat_file_delete(const char *path) { unlink(path); }

int plat_file_truncate(const char *path, uint64_t size) { return truncate(path, (off_t)size) == 0; }

int64_t plat_file_size(const char *path) {
    struct stat st;
    return stat(path, &st) ? -1 : (int64_t)st.st_size;
}

// The owner's write permission stands for Windows' read-only attribute.
int plat_file_set_readonly(const char *path, int on) {
    struct stat st;
    if (stat(path, &st)) return 0;
    mode_t m = on ? st.st_mode & ~(mode_t)0222 : st.st_mode | S_IWUSR;
    return chmod(path, m & 07777) == 0;
}

int plat_file_lock(const char *path) {
    int fd = open(path, O_RDWR | O_CREAT | O_CLOEXEC, 0644);
    if (fd < 0) return -1;
    if (!flock(fd, LOCK_EX | LOCK_NB)) return 1;   // fd stays open: the lock lives as long as the process
    int e = errno;
    close(fd);
    return e == EWOULDBLOCK ? 0 : -1;
}

int plat_file_list(const char *dir, const char *ext, int (*cb)(const char *name, void *ctx), void *ctx) {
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

// A PlatFile is the descriptor + 1, so descriptor 0 is not NULL.
PlatFile *plat_file_open(const char *path) {
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    return fd < 0 ? NULL : (PlatFile *)(intptr_t)(fd + 1);
}

// F_NOCACHE: reads bypass the unified buffer cache, as O_DIRECT on Linux (no alignment rules here).
PlatFile *plat_file_open_unbuffered(const char *path) {
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return NULL;
    fcntl(fd, F_NOCACHE, 1);
    return (PlatFile *)(intptr_t)(fd + 1);
}

static int fd_of(PlatFile *f) { return (int)(intptr_t)f - 1; }

void plat_file_close(PlatFile *f) {
    if (f) close(fd_of(f));
}

int64_t plat_file_pread(PlatFile *f, void *buf, uint32_t n, uint64_t off) {
    ssize_t k;
    const int token = plat_mirror_prewrite(buf, n);
    // The write watch's protected pages (darwin_mem.c) are opened first; another thread's plat_mem_written reset can arm
    // one again before the kernel writes it, and the read then fails with EFAULT (the opening film's RomFS read failure,
    // 29/11/2026). A read is idempotent: opened and made again; a buffer that stays read-only (a frozen region) still
    // answers -2.
    for (int tries = 0;; tries++) {
        if (n && ck_win_contains((uint64_t)(uintptr_t)buf))
            plat_win_kernel_access((uint64_t)(uintptr_t)buf, n, 1);
        else
            plat_mem_kernel_write(buf, n);
        do k = pread(fd_of(f), buf, n, (off_t)off);
        while (k < 0 && errno == EINTR);
        if (k >= 0 || errno != EFAULT || tries == 8) break;
    }
    const int64_t result = k >= 0 ? k : errno == EFAULT ? -2 : -1;
    if (token || __atomic_load_n(&plat_mirror_write_bitmap, __ATOMIC_ACQUIRE))
        plat_mirror_native_end(token, buf, k > 0 ? (uint64_t)k : 0);
    return result;
}

int plat_file_id(PlatFile *f, PlatFileId *out) {
    struct stat st;
    if (fstat(fd_of(f), &st)) return 0;
    *out = (PlatFileId){(uint64_t)st.st_dev, (uint64_t)st.st_ino, (uint64_t)st.st_size,
                        (uint64_t)st.st_mtimespec.tv_sec * 1000000000u + (uint64_t)st.st_mtimespec.tv_nsec,
                        (uint64_t)st.st_ctimespec.tv_sec * 1000000000u + (uint64_t)st.st_ctimespec.tv_nsec};
    return 1;
}

const void *plat_file_map(PlatFile *f) {
    struct stat st;
    if (fstat(fd_of(f), &st) || !st.st_size) return NULL;
    void *v = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_SHARED, fd_of(f), 0);
    return v == MAP_FAILED ? NULL : v;
}

void *plat_file_map_write(PlatFile *f, size_t n) {
    fstore_t store = {F_ALLOCATEALL, F_PEOFPOSMODE, 0, (off_t)n, 0};
    if (fcntl(fd_of(f), F_PREALLOCATE, &store) == -1) return NULL;
    void *v = mmap(NULL, n, PROT_READ | PROT_WRITE, MAP_SHARED, fd_of(f), 0);
    return v == MAP_FAILED ? NULL : v;
}

void plat_file_unmap_write(void *data, size_t n) { munmap(data, n); }

int plat_fs_os_error(void) { return errno; }

static int fs_err(int e) {
    switch (e) {
    case ENOENT: case ENOTDIR: return PLAT_FS_NOT_FOUND;
    case EEXIST: return PLAT_FS_EXISTS;
    case ENOTEMPTY: return PLAT_FS_NOT_EMPTY;
    case EBUSY: case ETXTBSY: return PLAT_FS_BUSY;
    default: return PLAT_FS_ERROR;
    }
}

int plat_fs_kind(const char *path) {
    struct stat st;
    if (lstat(path, &st)) return PLAT_FS_MISSING;
    return S_ISLNK(st.st_mode) ? PLAT_FS_LINK : S_ISDIR(st.st_mode) ? PLAT_FS_DIR : PLAT_FS_FILE;
}

int plat_fs_mkdir(const char *path) { return mkdir(path, 0755) ? fs_err(errno) : PLAT_FS_OK; }

// Deleting needs write access to the directory, not to the entry: a read-only file goes as any other. A read-only
// directory (a save folder copied from elsewhere, a read-only directory as Windows' plat_fs_rmdir clears) gets its
// owner's write bit back once and the removal is retried.
static int remove_entry(const char *path, int dir) {
    if (!(dir ? rmdir(path) : unlink(path))) return PLAT_FS_OK;
    int e = errno;
    char parent[PATH_MAX];
    const char *slash = strrchr(path, '/');
    struct stat st;
    if ((e != EACCES && e != EPERM) || !slash || (size_t)(slash - path) >= sizeof parent) return fs_err(e);
    snprintf(parent, sizeof parent, "%.*s", (int)(slash - path), path);
    if (!*parent || stat(parent, &st) || (st.st_mode & S_IWUSR) || chmod(parent, (st.st_mode & 07777) | S_IWUSR))
        return fs_err(e);
    return (dir ? rmdir(path) : unlink(path)) ? fs_err(errno) : PLAT_FS_OK;
}

int plat_fs_rmdir(const char *path) {
    struct stat st;
    if (!lstat(path, &st) && S_ISLNK(st.st_mode)) return remove_entry(path, 0);
    return remove_entry(path, 1);
}

int plat_fs_unlink(const char *path) { return remove_entry(path, 0); }

// RENAME_EXCL keeps Windows' rule that a rename never replaces; a file system without it (ENOTSUP, EINVAL) gets a
// check first, which another process could race but the save directories are ours.
int plat_fs_rename(const char *from, const char *to, int durable) {
    if (renamex_np(from, to, RENAME_EXCL)) {
        if (errno != EINVAL && errno != ENOTSUP) return fs_err(errno);
        if (plat_fs_kind(to) != PLAT_FS_MISSING) return PLAT_FS_EXISTS;
        if (rename(from, to)) return fs_err(errno);
    }
    if (durable) {
        sync_dir_of(from);
        sync_dir_of(to);
    }
    return PLAT_FS_OK;
}

int plat_fs_link(const char *existing, const char *path) { return link(existing, path) ? fs_err(errno) : PLAT_FS_OK; }

int plat_fs_links(const char *path) {
    struct stat st;
    return stat(path, &st) ? 0 : (int)st.st_nlink;
}

void plat_fs_sync_dir(const char *path) {
    int fd = open(path, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (fd >= 0) {
        darwin_fsync_full(fd);
        close(fd);
    }
}

// Open files never stop a rename here.
void plat_fs_busy_reason(const char *dir, char *out, size_t cap) {
    (void)dir;
    if (cap) *out = 0;
}

int plat_fs_list(const char *dir, int (*cb)(const char *name, int kind, uint64_t size, void *ctx), void *ctx) {
    DIR *d = opendir(dir);
    if (!d) return fs_err(errno);
    for (struct dirent *e; (e = readdir(d));) {
        if (!strcmp(e->d_name, ".") || !strcmp(e->d_name, "..")) continue;
        struct stat st;
        if (fstatat(dirfd(d), e->d_name, &st, AT_SYMLINK_NOFOLLOW)) continue;
        int kind = S_ISLNK(st.st_mode) ? PLAT_FS_LINK : S_ISDIR(st.st_mode) ? PLAT_FS_DIR : PLAT_FS_FILE;
        if (!cb(e->d_name, kind, kind == PLAT_FS_FILE ? (uint64_t)st.st_size : 0, ctx)) break;
    }
    closedir(d);
    return PLAT_FS_OK;
}

PlatFile *plat_fs_open(const char *path, int write, int *err) {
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
    int fd = open(path, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0644);
    if (fd < 0 && err) *err = fs_err(errno);
    return fd < 0 ? NULL : (PlatFile *)(intptr_t)(fd + 1);
}

int64_t plat_file_pwrite(PlatFile *f, const void *buf, uint32_t n, uint64_t off) {
    ssize_t k;
    do k = pwrite(fd_of(f), buf, n, (off_t)off);
    while (k < 0 && errno == EINTR);
    return k;
}

int plat_file_set_size(PlatFile *f, uint64_t size) { return ftruncate(fd_of(f), (off_t)size) ? fs_err(errno) : 0; }

int plat_file_fsync(PlatFile *f) { return darwin_fsync_full(fd_of(f)) == 0; }

int plat_temp_dir(char *out, size_t cap) {
    const char *t = getenv("TMPDIR");
    if (!t || !*t) t = "/tmp";
    size_t n = strlen(t);
    while (n > 1 && t[n - 1] == '/') n--;
    return snprintf(out, cap, "%.*s", (int)n, t) < (int)cap;
}
