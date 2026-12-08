// SPDX-License-Identifier: GPL-3.0-or-later
// Sources: Orbitals runtime/platform/ps5_ramfs.c @ c7036a4 + working tree of 2026-11-29 (GPL-3.0-or-later).
// PS5: the profile folder in memory for read-only runs (<env_prefix>PS5_READONLY=1). A read-only run writes nothing to
// the console's storage (ps5_fs.c), yet the game's save mount needs a working copy it can write (fs_host.c). Here the
// profile folder (<env_prefix>PS5_RAM_DIR, else <data root>/profile) is read whole into memory at its first use, and
// from then on every plat_file_* and plat_fs_* call on a path inside it works on that copy: the run sees its own
// writes, commits, backups and deletions, and all of it is gone at exit. Nothing below the folder is written,
// renamed or deleted on the storage. Hard links are refused (callers copy instead).
#define _BSD_SOURCE
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "platform.h"
#include "ps5_int.h"

#define RAM_MAGIC 0x52414d46u   // "RAMF"

typedef struct Node {
    char *name;
    int dir, refs;        // refs: open handles
    struct Node *parent;  // NULL: the root, or a node unlinked while open (freed at its last close)
    struct Node *kids, *next;
    uint8_t *data;
    uint64_t size, cap, ino, mtime;
} Node;

typedef struct {
    uint32_t magic;
    int write;
    Node *n;
} RamFile;

static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
static Node *root;
static char prefix[PATH_MAX];
static size_t prefix_len;
static uint64_t next_ino = 1;
static int state;   // 0 not decided, 1 on, -1 off

static uint64_t now_ns(void) { return plat_now_ns(); }

__attribute__((noreturn)) static void fatal(const char *what) {
    fprintf(stderr, "FATAL: ps5 ramfs: out of memory (%s)\n", what);
    fflush(stderr);
    _exit(70);
}

static Node *node_new(Node *parent, const char *name, int dir) {
    Node *n = calloc(1, sizeof *n);
    if (!n || !(n->name = strdup(name))) fatal("a node");
    n->dir = dir, n->ino = next_ino++, n->mtime = now_ns();
    if (parent) n->parent = parent, n->next = parent->kids, parent->kids = n;
    return n;
}

static void node_free(Node *n) {
    for (Node *k = n->kids, *nx; k; k = nx) nx = k->next, k->parent = NULL, k->refs ? (void)0 : node_free(k);
    free(n->data);
    free(n->name);
    free(n);
}

static void node_detach(Node *n) {
    Node **p = &n->parent->kids;
    while (*p != n) p = &(*p)->next;
    *p = n->next;
    n->parent = NULL, n->next = NULL;
    if (!n->refs) node_free(n);
}

static Node *kid(Node *d, const char *name, size_t len) {
    for (Node *k = d->kids; k; k = k->next)
        if (strlen(k->name) == len && !memcmp(k->name, name, len)) return k;
    return NULL;
}

static int set_size(Node *n, uint64_t size) {
    if (size > (1ull << 62)) return 0;
    if (size > n->cap) {
        uint64_t cap = n->cap ? n->cap : 4096;
        while (cap < size) cap *= 2;
        uint8_t *d = realloc(n->data, cap);
        if (!d) return 0;
        n->data = d, n->cap = cap;
    }
    if (size > n->size) memset(n->data + n->size, 0, size - n->size);
    n->size = size, n->mtime = now_ns();
    return 1;
}

// ---- the copy of the storage's folder, taken once

static void load_dir(Node *d, const char *path) {
    DIR *dir = opendir(path);
    if (!dir) return;
    char p[PATH_MAX];
    for (struct dirent *e; (e = readdir(dir));) {
        if (!strcmp(e->d_name, ".") || !strcmp(e->d_name, "..")) continue;
        if (snprintf(p, sizeof p, "%s/%s", path, e->d_name) >= (int)sizeof p) continue;
        struct stat st;
        if (stat(p, &st)) continue;
        if (S_ISDIR(st.st_mode)) {
            load_dir(node_new(d, e->d_name, 1), p);
            continue;
        }
        int fd = open(p, O_RDONLY | O_CLOEXEC);
        if (fd < 0) continue;
        Node *n = node_new(d, e->d_name, 0);
        if (!set_size(n, (uint64_t)st.st_size)) fatal(p);
        uint64_t at = 0;
        while (at < n->size) {
            ssize_t k = pread(fd, n->data + at, n->size - at, (off_t)at);
            if (k < 0 && errno == EINTR) continue;
            if (k <= 0) break;
            at += (uint64_t)k;
        }
        n->size = at;
        close(fd);
    }
    closedir(dir);
}

static int on(void) {
    if (state) return state > 0;
    pthread_mutex_lock(&mu);
    if (!state) {
        const char *e = ps5_getenv("PS5_RAM_DIR");
        if (!ps5_readonly()) state = -1;
        else {
            if (e && *e) snprintf(prefix, sizeof prefix, "%s", e);
            else snprintf(prefix, sizeof prefix, "%s/profile", ps5_root());
            prefix_len = strlen(prefix);
            while (prefix_len > 1 && prefix[prefix_len - 1] == '/') prefix[--prefix_len] = 0;
            root = node_new(NULL, "", 1);
            uint64_t t0 = now_ns();
            load_dir(root, prefix);
            fprintf(stderr, "%s: read-only run: %s is in memory (read in %.1f ms); nothing is written to it\n",
                    ps5_app(), prefix, (double)(now_ns() - t0) / 1e6);
            state = 1;
        }
    }
    pthread_mutex_unlock(&mu);
    return state > 0;
}

// The part of an absolute or data-root-relative path below the folder, NULL when outside it.
static const char *below(const char *path, char *buf, size_t cap) {
    if (!path || !on()) return NULL;
    if (!plat_full_path(path, buf, cap)) return NULL;
    if (strncmp(buf, prefix, prefix_len) || (buf[prefix_len] && buf[prefix_len] != '/')) return NULL;
    return buf + prefix_len;
}

// env.txt was read (ps5_settings_reread): a decision taken before it, which can only have been "off", is taken again.
void ps5_ram_reread(void) {
    if (state < 0) state = 0;
}

int ps5_ram_path(const char *path) {
    char b[PATH_MAX];
    return below(path, b, sizeof b) != NULL;
}

int ps5_ram_handle(const void *h) {
    uintptr_t v = (uintptr_t)h;
    return state > 0 && v > 0x100000 && v != (uintptr_t)-1 && ((const RamFile *)h)->magic == RAM_MAGIC;
}

// Walks path (lock held). Returns the node, or NULL with *parent set to the folder the last part would go in and
// *leaf to that last part (NULL *parent: a folder on the way is missing or a file).
static Node *walk(const char *path, Node **parent, const char **leaf, size_t *leaf_len) {
    char b[PATH_MAX];
    const char *p = below(path, b, sizeof b);
    Node *cur = root, *up = NULL;
    static __thread char last[NAME_MAX + 1];
    if (parent) *parent = NULL;
    if (!p) return NULL;
    while (*p) {
        while (*p == '/') p++;
        if (!*p) break;
        const char *s = p;
        while (*p && *p != '/') p++;
        size_t len = (size_t)(p - s);
        if (len == 1 && *s == '.') continue;
        if (len == 2 && s[0] == '.' && s[1] == '.') {
            cur = cur->parent ? cur->parent : cur;
            continue;
        }
        const char *rest = p;
        while (*rest == '/') rest++;
        if (!cur || !cur->dir) return NULL;
        Node *k = kid(cur, s, len);
        if (!*rest) {
            up = cur;
            if (len > NAME_MAX) return NULL;
            memcpy(last, s, len), last[len] = 0;
            if (parent) *parent = up;
            if (leaf) *leaf = last;
            if (leaf_len) *leaf_len = len;
            return k;
        }
        cur = k;
        if (!cur) return NULL;
    }
    return cur;   // the folder itself
}

#define LOCKED(expr)                                                                                                   \
    do {                                                                                                               \
        pthread_mutex_lock(&mu);                                                                                       \
        __typeof__(expr) r_ = (expr);                                                                                  \
        pthread_mutex_unlock(&mu);                                                                                     \
        return r_;                                                                                                     \
    } while (0)

static int fs_res(int e) {
    errno = e;
    switch (e) {
    case ENOENT: case ENOTDIR: return PLAT_FS_NOT_FOUND;
    case EEXIST: return PLAT_FS_EXISTS;
    case ENOTEMPTY: return PLAT_FS_NOT_EMPTY;
    default: return PLAT_FS_ERROR;
    }
}

// ---- kinds and folders

static int kind_l(const char *path) {
    Node *n = walk(path, NULL, NULL, NULL);
    return !n ? PLAT_FS_MISSING : n->dir ? PLAT_FS_DIR : PLAT_FS_FILE;
}
int ps5_ram_kind(const char *path) { LOCKED(kind_l(path)); }

static int mkdir_l(const char *path) {
    Node *up;
    const char *leaf;
    Node *n = walk(path, &up, &leaf, NULL);
    if (n) return n->dir ? PLAT_FS_EXISTS : fs_res(EEXIST);
    if (!up) return fs_res(ENOENT);
    node_new(up, leaf, 1);
    return PLAT_FS_OK;
}
int ps5_ram_mkdir(const char *path) { LOCKED(mkdir_l(path)); }

static int mkdir_p_l(const char *path) {
    char b[PATH_MAX];
    if (snprintf(b, sizeof b, "%s", path) >= (int)sizeof b) return 0;
    for (char *p = b + 1; *p; p++)
        if (*p == '/') {
            *p = 0;
            if (ps5_ram_path(b)) mkdir_l(b);
            *p = '/';
        }
    mkdir_l(b);
    return 1;
}
void ps5_ram_mkdir_p(const char *path) {
    pthread_mutex_lock(&mu);
    mkdir_p_l(path);
    pthread_mutex_unlock(&mu);
}

static int remove_l(const char *path, int want_dir) {
    Node *n = walk(path, NULL, NULL, NULL);
    if (!n || n == root) return fs_res(n ? EBUSY : ENOENT);
    if (want_dir && !n->dir) return fs_res(ENOTDIR);
    if (!want_dir && n->dir) return fs_res(EISDIR);
    if (n->dir && n->kids) return fs_res(ENOTEMPTY);
    node_detach(n);
    return PLAT_FS_OK;
}
int ps5_ram_rmdir(const char *path) { LOCKED(remove_l(path, 1)); }
int ps5_ram_unlink(const char *path) { LOCKED(remove_l(path, 0)); }

static int rename_l(const char *from, const char *to) {
    if (!ps5_ram_path(to)) return fs_res(EXDEV);
    Node *n = walk(from, NULL, NULL, NULL), *up;
    const char *leaf;
    if (!n || n == root) return fs_res(n ? EBUSY : ENOENT);
    if (walk(to, &up, &leaf, NULL)) return PLAT_FS_EXISTS;
    if (!up) return fs_res(ENOENT);
    for (Node *a = up; a; a = a->parent)
        if (a == n) return fs_res(EINVAL);   // into itself
    char *name = strdup(leaf);
    if (!name) return fs_res(ENOMEM);
    Node **p = &n->parent->kids;
    while (*p != n) p = &(*p)->next;
    *p = n->next;
    free(n->name);
    n->name = name, n->parent = up, n->next = up->kids, up->kids = n;
    return PLAT_FS_OK;
}
int ps5_ram_rename(const char *from, const char *to) { LOCKED(rename_l(from, to)); }

typedef struct { char *name; int kind; uint64_t size; } Entry;

int ps5_ram_list(const char *dir, int (*cb)(const char *name, int kind, uint64_t size, void *ctx), void *ctx) {
    // entries are taken under the lock, the callback runs without it (it may call back in here)
    pthread_mutex_lock(&mu);
    Node *d = walk(dir, NULL, NULL, NULL);
    if (!d || !d->dir) {
        pthread_mutex_unlock(&mu);
        return fs_res(d ? ENOTDIR : ENOENT);
    }
    int n = 0;
    for (Node *k = d->kids; k; k = k->next) n++;
    Entry *e = calloc((size_t)n + 1, sizeof *e);
    int i = 0;
    for (Node *k = d->kids; e && k; k = k->next, i++)
        e[i] = (Entry){strdup(k->name), k->dir ? PLAT_FS_DIR : PLAT_FS_FILE, k->dir ? 0 : k->size};
    pthread_mutex_unlock(&mu);
    if (!e) return fs_res(ENOMEM);
    int stop = 0;
    for (i = 0; i < n; i++) {
        if (!stop && e[i].name && !cb(e[i].name, e[i].kind, e[i].size, ctx)) stop = 1;
        free(e[i].name);
    }
    free(e);
    return PLAT_FS_OK;
}

int ps5_ram_file_list(const char *dir, const char *ext, int (*cb)(const char *name, void *ctx), void *ctx) {
    pthread_mutex_lock(&mu);
    Node *d = walk(dir, NULL, NULL, NULL);
    if (!d || !d->dir) {
        pthread_mutex_unlock(&mu);
        return 0;
    }
    int n = 0;
    for (Node *k = d->kids; k; k = k->next) n++;
    char **names = calloc((size_t)n + 1, sizeof *names);
    size_t el = strlen(ext);
    int i = 0;
    for (Node *k = d->kids; names && k; k = k->next) {
        size_t l = strlen(k->name);
        if (l >= el && !strcmp(k->name + l - el, ext) && k->name[0] != '.') names[i++] = strdup(k->name);
    }
    pthread_mutex_unlock(&mu);
    if (!names) return 0;
    int stop = 0;
    for (int j = 0; j < i; j++) {
        if (!stop && names[j] && !cb(names[j], ctx)) stop = 1;
        free(names[j]);
    }
    free(names);
    return 1;
}

// ---- open files

static RamFile *open_l(const char *path, int write, int create, int excl, int trunc, int *res) {
    Node *up;
    const char *leaf;
    Node *n = walk(path, &up, &leaf, NULL);
    if (n && n->dir) return *res = fs_res(EISDIR), NULL;
    if (n && excl) return *res = PLAT_FS_EXISTS, NULL;
    if (!n) {
        if (!create || !up) return *res = fs_res(ENOENT), NULL;
        n = node_new(up, leaf, 0);
    }
    if (trunc) set_size(n, 0);
    RamFile *f = malloc(sizeof *f);
    if (!f) return *res = fs_res(ENOMEM), NULL;
    *f = (RamFile){RAM_MAGIC, write, n};
    n->refs++;
    *res = PLAT_FS_OK;
    return f;
}

static void *open_any(const char *path, int write, int create, int excl, int trunc, int *err) {
    int res;
    pthread_mutex_lock(&mu);
    RamFile *f = open_l(path, write, create, excl, trunc, &res);
    pthread_mutex_unlock(&mu);
    if (!f && err) *err = res;
    return f;
}

PlatFile *ps5_ram_open(const char *path, int write, int *err) { return open_any(path, write, 0, 0, 0, err); }
PlatFile *ps5_ram_create(const char *path, int *err) { return open_any(path, 1, 1, 1, 0, err); }
PlatAppend *ps5_ram_append_open(const char *path) { return open_any(path, 1, 1, 0, 1, NULL); }

void ps5_ram_close(void *h) {
    RamFile *f = h;
    pthread_mutex_lock(&mu);
    f->magic = 0;
    if (!--f->n->refs && !f->n->parent && f->n != root) node_free(f->n);
    pthread_mutex_unlock(&mu);
    free(f);
}

int64_t ps5_ram_pread(void *h, void *buf, uint32_t n, uint64_t off) {
    RamFile *f = h;
    if (!ps5_back_for_syscall(buf, n, 1)) return errno = EFAULT, -1;
    pthread_mutex_lock(&mu);
    uint64_t size = f->n->size;
    uint64_t k = off >= size ? 0 : size - off < n ? size - off : n;
    if (k) memcpy(buf, f->n->data + off, k);
    pthread_mutex_unlock(&mu);
    return (int64_t)k;
}

int64_t ps5_ram_pwrite(void *h, const void *buf, uint32_t n, uint64_t off) {
    RamFile *f = h;
    if (!f->write) return errno = EBADF, -1;
    if (n > UINT64_MAX - off) return errno = EFBIG, -1;
    if (!ps5_back_for_syscall(buf, n, 0)) return errno = EFAULT, -1;
    pthread_mutex_lock(&mu);
    int ok = off + n <= f->n->size || set_size(f->n, off + n);
    if (ok && n) memcpy(f->n->data + off, buf, n), f->n->mtime = now_ns();
    pthread_mutex_unlock(&mu);
    return ok ? (int64_t)n : (errno = ENOSPC, -1);
}

int ps5_ram_append_write(void *h, const void *data, size_t n) {
    RamFile *f = h;
    pthread_mutex_lock(&mu);
    uint64_t at = f->n->size;
    int ok = set_size(f->n, at + n);
    if (ok && n) memcpy(f->n->data + at, data, n);
    pthread_mutex_unlock(&mu);
    return ok;
}

int ps5_ram_set_size(void *h, uint64_t size) {
    RamFile *f = h;
    if (!f->write) return fs_res(EBADF);
    pthread_mutex_lock(&mu);
    int ok = set_size(f->n, size);
    pthread_mutex_unlock(&mu);
    return ok ? PLAT_FS_OK : fs_res(ENOSPC);
}

int ps5_ram_file_id(void *h, void *id) {
    RamFile *f = h;
    PlatFileId *out = id;
    pthread_mutex_lock(&mu);
    *out = (PlatFileId){0x52414d, f->n->ino, f->n->size, f->n->mtime, f->n->mtime};
    pthread_mutex_unlock(&mu);
    return 1;
}

// ---- whole files

uint8_t *ps5_ram_read(const char *path, uint64_t *size) {
    pthread_mutex_lock(&mu);
    Node *n = walk(path, NULL, NULL, NULL);
    uint8_t *buf = NULL;
    if (n && !n->dir && n->size > 0 && n->size < (1ull << 30) && (buf = malloc(n->size + 1))) {
        memcpy(buf, n->data, n->size);
        buf[n->size] = 0;
        if (size) *size = n->size;
    }
    pthread_mutex_unlock(&mu);
    return buf;
}

int ps5_ram_write(const char *path, const void *data, size_t n) {
    pthread_mutex_lock(&mu);
    int res;
    RamFile *f = open_l(path, 1, 1, 0, 1, &res);
    int ok = f && set_size(f->n, n);
    if (ok && n) memcpy(f->n->data, data, n);
    if (f) {
        f->n->refs--;
        free(f);
    }
    pthread_mutex_unlock(&mu);
    return ok;
}

// replace: rename over an existing file
int ps5_ram_replace(const char *from, const char *to) {
    pthread_mutex_lock(&mu);
    Node *f = walk(from, NULL, NULL, NULL);
    if (!f) {
        pthread_mutex_unlock(&mu);
        return 0;
    }
    Node *tp = NULL;
    const char *tn = NULL;
    size_t tl = 0;
    Node *t = walk(to, &tp, &tn, &tl);
    if (f == t) {
        pthread_mutex_unlock(&mu);
        return 1;
    }
    if (!tp || !tp->dir || !tl || (t && t->dir)) {
        pthread_mutex_unlock(&mu);
        return 0;
    }
    if (t) node_detach(t);
    int ok = rename_l(from, to) == PLAT_FS_OK;
    pthread_mutex_unlock(&mu);
    return ok;
}

int64_t ps5_ram_size(const char *path) {
    pthread_mutex_lock(&mu);
    Node *n = walk(path, NULL, NULL, NULL);
    int64_t s = n && !n->dir ? (int64_t)n->size : -1;
    pthread_mutex_unlock(&mu);
    return s;
}
