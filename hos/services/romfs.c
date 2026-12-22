// SPDX-License-Identifier: GPL-3.0-or-later
// The game's RomFS (rt_config()->romfs) as the extracted folder or, read in place, the dump's .nup package:
// nn::fs::MountRom mounts it, every open of "<mount>:/<path>" opens <folder>/<path> on the host, or the file's bytes
// inside the package. A folder is not indexed or hashed at start; a .nup's table of contents is read once (below). A
// path that is not there is PathNotFound, as on the console. Reads are positional (platform.h plat_file_pread), so
// threads read in parallel without a file-pointer lock. Its interface (fs.h) and overrides are DKB Recomp's
// runtime/romfs.c @ 465a0f1, whose image, index and overlay paths are not carried here (its .nup reading is written
// anew below, without DKB's build-time index); that file was adapted from MacNativeGames
// games/totk/runtime/romfs.c @ b75be8cf (MIT, Copyright (c) 2026 MacNativeGames contributors).
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "fs.h"
#include "hitch_trace.h"
#include "host.h"
#include "platform.h"
#include "romfs_path.h"

#define NH 65536                     // RomFS handle slots
#define READ_CHUNK (64u << 20)       // largest single read

static char root[PLAT_PATH_MAX * 2];  // the RomFS folder
static char mount_name[32];
static PlatMutex lock = PLAT_MUTEX_INIT;
static PlatFile *handles[NH];
static uint64_t sizes[NH];
static char *names[NH];               // the RomFS path of an open handle, for the slow-read line
static int refs[NH];
static uint8_t closing[NH];
static uint64_t bases[NH];            // where the handle's bytes start in its PlatFile (0 for a folder's file)

// ---- the .nup package (a55uka/nup, the Switch 2 dump format; CradleKit lift/cradlelift/nup.py reads its ExeFS): its
// RomFS files sorted by path, from every base and update record in table order (an update's files over the base's),
// as the lifter's reader merges them. Files are read at their offset in the package through one shared PlatFile, so a
// 10 GB RomFS needs no extracted copy. zstd-stored files (codec 1) cannot be read at an offset and are refused.
typedef struct { char *path; uint64_t offset, size, seq; int zstd; } NupFile;
static PlatFile *nup;                 // the package, when the RomFS is one
static NupFile *nup_files;
static size_t nup_count;

static uint32_t rd32(const uint8_t *p) { uint32_t v; memcpy(&v, p, 4); return v; }
static uint64_t rd64(const uint8_t *p) { uint64_t v; memcpy(&v, p, 8); return v; }

static void nup_read_at(void *buf, uint64_t n, uint64_t off) {
    for (uint64_t done = 0; done < n;) {
        uint32_t chunk = n - done > READ_CHUNK ? READ_CHUNK : (uint32_t)(n - done);
        int64_t r = plat_file_pread(nup, (uint8_t *)buf + done, chunk, off + done);
        if (r <= 0) rt_fatal("RomFS: %s ends inside its table of contents", root);
        done += (uint64_t)r;
    }
}

static int nup_by_path(const void *a, const void *b) {
    const NupFile *x = a, *y = b;
    int d = strcmp(x->path, y->path);
    return d ? d : (x->seq > y->seq) - (x->seq < y->seq);
}

// Every file under directory `dir` of the table t into nup_files, with its path prefix. Directories are walked with an
// explicit stack, as the lifter's reader does.
static void nup_walk(const uint8_t *t, uint64_t tsize, uint64_t ndirs, uint64_t nfiles, uint64_t dirs, uint64_t files,
                     uint64_t children, uint64_t pool, uint32_t top, size_t *cap) {
    typedef struct { uint32_t dir; char *prefix; } Item;
    size_t sn = 0, scap = 16;
    Item *stack = malloc(scap * sizeof *stack);
    uint8_t *seen = calloc(ndirs / 8 + 1, 1);   // a directory has one parent: a second visit is a cycle
    if (!stack || !seen) rt_fatal("RomFS: out of memory reading %s", root);
    stack[sn++] = (Item){top, strdup("")};
    while (sn) {
        Item it = stack[--sn];
        if (it.dir >= ndirs || dirs + (uint64_t)it.dir * 24 + 24 > tsize) rt_fatal("RomFS: %s: bad directory record", root);
        if (seen[it.dir / 8] >> (it.dir % 8) & 1) rt_fatal("RomFS: %s: directory %u is listed twice", root, it.dir);
        seen[it.dir / 8] |= (uint8_t)(1u << (it.dir % 8));
        const uint8_t *d = t + dirs + (uint64_t)it.dir * 24;
        uint32_t first = rd32(d + 8), count = rd32(d + 12);   // after the name (offset, length)
        for (uint64_t k = first; k < (uint64_t)first + count; k++) {
            if (children + k * 4 + 4 > tsize) rt_fatal("RomFS: %s: bad child index", root);
            uint32_t c = rd32(t + children + k * 4);
            uint64_t rec = c < ndirs ? dirs + (uint64_t)c * 24 : files + (uint64_t)(c - ndirs) * 80;
            if (c >= ndirs + nfiles || rec + (c < ndirs ? 24 : 80) > tsize) rt_fatal("RomFS: %s: bad entry", root);
            uint32_t no = rd32(t + rec), nl = rd32(t + rec + 4);
            if (pool + no + nl > tsize) rt_fatal("RomFS: %s: bad name", root);
            size_t pl = strlen(it.prefix);
            char *path = malloc(pl + nl + 2);
            if (!path) rt_fatal("RomFS: out of memory reading %s", root);
            memcpy(path, it.prefix, pl);
            memcpy(path + pl, t + pool + no, nl);
            path[pl + nl] = 0;
            if (c < ndirs) {
                strcat(path, "/");
                if (sn == scap && !(stack = realloc(stack, (scap *= 2) * sizeof *stack)))
                    rt_fatal("RomFS: out of memory reading %s", root);
                stack[sn++] = (Item){c, path};
                continue;
            }
            uint8_t codec = t[rec + 0x40];
            if (codec > 1) rt_fatal("RomFS: %s: unknown codec %u for %s", root, codec, path);
            if (nup_count == *cap && !(nup_files = realloc(nup_files, (*cap = *cap ? *cap * 2 : 256) * sizeof *nup_files)))
                rt_fatal("RomFS: out of memory reading %s", root);
            nup_files[nup_count] = (NupFile){path, rd64(t + rec + 16), rd64(t + rec + 8), nup_count, codec == 1};
            nup_count++;
        }
        free(it.prefix);
    }
    free(seen);
    free(stack);
}

static void nup_load(void) {
    nup = plat_file_open(root);
    if (!nup) rt_fatal("RomFS: cannot open %s", root);
    uint8_t head[12], th[0x30];
    nup_read_at(head, sizeof head, 0);
    uint32_t toc = rd32(head + 8);
    nup_read_at(th, sizeof th, toc);
    if (memcmp(th, "TOC\x01", 4)) rt_fatal("RomFS: %s has no table of contents", root);
    uint32_t nt = rd32(th + 4);
    uint64_t ndirs = rd64(th + 8), nfiles = rd64(th + 16), pool = rd64(th + 24), pool_size = rd64(th + 32);
    const uint64_t most = 1ull << 31;   // each field alone first, so that no sum or product below wraps
    if (pool > most || pool_size > most - pool || ndirs > most / 24 || nfiles > most / 80)
        rt_fatal("RomFS: %s: table of contents too large (%llu + %llu bytes, %llu folders, %llu files)", root,
                 (unsigned long long)pool, (unsigned long long)pool_size, (unsigned long long)ndirs,
                 (unsigned long long)nfiles);
    uint64_t tsize = pool + pool_size;
    uint64_t dirs = 0x30 + (uint64_t)nt * 0x40, files = dirs + ndirs * 24, children = files + nfiles * 80;
    if (children > tsize) rt_fatal("RomFS: %s: the records do not fit its table of contents", root);
    uint8_t *t = malloc(tsize);
    if (!t) rt_fatal("RomFS: out of memory reading %s", root);
    nup_read_at(t, tsize, toc);
    size_t cap = 0;
    for (uint32_t i = 0; i < nt; i++) {   // base (kind 0) and update (kind 1) records; add-on content (2) is not the game
        const uint8_t *r = t + 0x30 + (uint64_t)i * 0x40;
        uint32_t romfs = rd32(r + 16);
        if (r[0x18] <= 1 && romfs != 0xFFFFFFFFu)
            nup_walk(t, tsize, ndirs, nfiles, dirs, files, children, pool, romfs, &cap);
    }
    free(t);
    // Sorted by path, and of equal paths the later record's file (the update's over the base's): seq is the order the
    // walk found them in, the tie-break that keeps the last.
    qsort(nup_files, nup_count, sizeof *nup_files, nup_by_path);
    size_t n = 0;
    for (size_t i = 0; i < nup_count; i++) {
        if (i + 1 < nup_count && !strcmp(nup_files[i].path, nup_files[i + 1].path)) {
            free(nup_files[i].path);
            continue;
        }
        nup_files[n++] = nup_files[i];
    }
    nup_count = n;
    uint64_t total = 0, packed = 0;
    for (size_t i = 0; i < n; i++) total += nup_files[i].size, packed += nup_files[i].zstd;
    rt_log("RomFS: %zu files (%.2f GB) of the package %s, read in place%s", n, total / 1e9, root,
           packed ? " (some zstd-stored: those are refused)" : "");
}

// The package's file at path, or NULL.
static const NupFile *nup_find(const char *path) {
    NupFile key = {(char *)path, 0, 0, 0, 0};
    size_t lo = 0, hi = nup_count;
    while (lo < hi) {   // the first row not before path (seq 0 sorts first among equal paths; there are none left)
        size_t mid = (lo + hi) / 2;
        if (strcmp(nup_files[mid].path, key.path) < 0) lo = mid + 1;
        else hi = mid;
    }
    return lo < nup_count && !strcmp(nup_files[lo].path, path) ? &nup_files[lo] : NULL;
}

// The first file whose path starts with prefix ("dir/", or "" for the root), or nup_count.
static size_t nup_lower(const char *prefix) {
    size_t lo = 0, hi = nup_count;
    while (lo < hi) {
        size_t mid = (lo + hi) / 2;
        if (strcmp(nup_files[mid].path, prefix) < 0) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

// A directory of the package is any path prefix of a file: "" (the root) or "a/b" when some file is "a/b/...".
static int nup_is_dir(const char *path) {
    if (!*path) return 1;
    char pre[PLAT_PATH_MAX * 2];
    if (snprintf(pre, sizeof pre, "%s/", path) >= (int)sizeof pre) return 0;
    size_t i = nup_lower(pre);
    return i < nup_count && !strncmp(nup_files[i].path, pre, strlen(pre));
}

static void init_once(void *param) {
    (void)param;
    const char *dir = rt_config()->romfs;
    if (!dir || !*dir || snprintf(root, sizeof root, "%s", dir) >= (int)sizeof root)
        rt_fatal("RomFS: no folder configured (--romfs)");
    if (plat_file_exists(root)) {   // a file: the dump's .nup package
        uint8_t magic[4] = {0};
        PlatFile *f = plat_file_open(root);
        int is_nup = f && plat_file_pread(f, magic, 4, 0) == 4 && !memcmp(magic, "NUP\x01", 4);
        if (f) plat_file_close(f);
        if (!is_nup) rt_fatal("RomFS: %s is neither a folder nor a .nup package", root);
        nup_load();
        return;
    }
    if (!plat_dir_exists(root))
        rt_fatal("RomFS: %s is missing (pass the extracted RomFS folder or the game's .nup with --romfs)", root);
    rt_log("RomFS: the files of %s, read in place", root);
}

void fs_init(void) {
    static PlatOnce once = PLAT_ONCE_INIT;
    plat_once(&once, init_once, NULL);
}

static double now_s(void) { return (double)plat_now_ns() / 1e9; }

// Every RomFS and host file open passes here (TRACE=fs: one line per open).
void fs_trace(const char *what, const char *path) {
    static double t0;
    if (!(rt_trace & RT_TRACE_FS)) return;
    if (!t0) t0 = now_s();
    rt_log("fs %8.3f %s %s", now_s() - t0, what, path ? path : "(null)");
}

int romfs_owns(const char *path) {
    size_t n = strlen(mount_name);
    return n && path && !strncmp(path, mount_name, n) && path[n] == ':';
}

// "<mount>:/" (or "<mount>:"), the mount's root itself.
static int romfs_is_root(const char *path) {
    size_t n = strlen(mount_name);
    return n && path && !strncmp(path, mount_name, n) && (!strcmp(path + n, ":/") || !strcmp(path + n, ":"));
}

int romfs_handle(uint64_t h) { return h > ROMFS_HANDLE_BASE && h < ROMFS_HANDLE_BASE + NH; }

uint32_t romfs_mount(const char *name) {
    fs_init();
    if (!name || !romfs_path_valid_relative(name) || strlen(name) >= sizeof mount_name || strchr(name, '/') ||
        strchr(name, ':'))
        return FS_R_INVALID;
    plat_mutex_lock(&lock);
    if (*mount_name && strcmp(name, mount_name)) rt_fatal("second RomFS mount %s (%s is mounted)", name, mount_name);
    strcpy(mount_name, name);
    plat_mutex_unlock(&lock);
    rt_log("fs mount %s: -> RomFS", name);
    return 0;
}

// <folder>/<rel> into out; 0 when it does not fit.
static int host_path(char *out, size_t cap, const char *rel) {
    return snprintf(out, cap, "%s/%s", root, rel) < (int)cap;
}

uint32_t romfs_open(uint64_t *out, const char *path, int mode) {
    fs_trace("rom", path);
    if (!out || mode != FS_OPEN_READ) return FS_R_UNSUPPORTED_OPEN;
    const char *p = romfs_path_relative(mount_name, path);
    PlatFile *f;
    uint64_t size, base = 0;
    if (nup) {   // the package's file: its bytes at their offset in the shared PlatFile
        const NupFile *e = p ? nup_find(p) : NULL;
        if (!e) return FS_R_PATH_NOT_FOUND;
        if (e->zstd) rt_fatal("RomFS: %s is stored zstd-compressed in %s; extract the RomFS to a folder", p, root);
        f = nup, size = e->size, base = e->offset;
    } else {
        char hp[PLAT_PATH_MAX * 3];
        if (!p || !host_path(hp, sizeof hp, p) || !plat_file_exists(hp)) return FS_R_PATH_NOT_FOUND;
        f = plat_file_open(hp);
        if (!f) return FS_R_PATH_NOT_FOUND;
        PlatFileId id;
        size = plat_file_id(f, &id) ? id.size : 0;
    }
    plat_mutex_lock(&lock);
    for (unsigned j = 1; j < NH; j++)
        if (!handles[j]) {
            handles[j] = f;
            sizes[j] = size;
            bases[j] = base;
            names[j] = strdup(p);
            refs[j] = 1;
            closing[j] = 0;
            *out = ROMFS_HANDLE_BASE + j;
            hos_mark_output(out, sizeof *out);
            plat_mutex_unlock(&lock);
            return 0;
        }
    plat_mutex_unlock(&lock);
    rt_fatal("RomFS file handle table full (%d)", NH);
}

static PlatFile *handle_acquire(uint64_t h, uint64_t *size, const char **name, uint64_t *base) {
    if (!romfs_handle(h)) return NULL;
    uint64_t j = h - ROMFS_HANDLE_BASE;
    plat_mutex_lock(&lock);
    PlatFile *f = !closing[j] ? handles[j] : NULL;
    if (f) {
        refs[j]++;
        if (size) *size = sizes[j];
        if (name) *name = names[j];
        if (base) *base = bases[j];
    }
    plat_mutex_unlock(&lock);
    return f;
}

static void handle_release(uint64_t h) {
    uint64_t j = h - ROMFS_HANDLE_BASE;
    PlatFile *f = NULL;
    char *name = NULL;
    plat_mutex_lock(&lock);
    if (--refs[j] == 0) {
        f = handles[j];
        name = names[j];
        handles[j] = NULL;
        names[j] = NULL;
        closing[j] = 0;
    }
    plat_mutex_unlock(&lock);
    if (f && f != nup) plat_file_close(f);   // the package stays open for every handle
    free(name);
}

uint32_t romfs_read(uint64_t *out, uint64_t h, int64_t offset, void *buffer, uint64_t size) {
    uint64_t fsize = 0, base = 0;
    const char *name = NULL;
    PlatFile *f = handle_acquire(h, &fsize, &name, &base);
    if (!out || offset < 0 || !f) {
        if (f) handle_release(h);
        return FS_R_INVALID;
    }
    if ((uint64_t)offset > fsize || (!buffer && size)) {
        handle_release(h);
        return FS_R_INVALID;
    }
    uint64_t n = size < fsize - (uint64_t)offset ? size : fsize - (uint64_t)offset, done = 0;
    HITCH("romfs_read_begin", __func__, h, n);
    uint64_t t0 = plat_now_ns();
    while (done < n) {
        uint32_t chunk = n - done > READ_CHUNK ? READ_CHUNK : (uint32_t)(n - done);
        mem_thaw((uintptr_t)buffer + done, chunk);    // thaw frozen pages before the kernel writes them
        mem_touch((uintptr_t)buffer + done, chunk);   // the kernel's write fails on a lazily uncommitted heap page
        const uint64_t at = base + (uint64_t)offset + done;
        HITCH("file_read_begin", __func__, at, chunk);
        int64_t r = plat_file_pread(f, (uint8_t *)buffer + done, chunk, at);
        HITCH("file_read_end", __func__, at, (uint64_t)r);
        if (r <= 0) rt_fatal("RomFS read failure at %#llx of %s", (unsigned long long)(offset + done), name ? name : "?");
        done += (uint64_t)r;
    }
    uint64_t dt = plat_now_ns() - t0;
    if (dt >= 50000000ull)   // 50 ms: long enough to be the whole frame
        rt_log("romfs: slow read %s: %llu KiB in %.1f ms", name ? name : "?", (unsigned long long)(n / 1024),
               dt / 1e6);
    handle_release(h);
    *out = done;
    hos_mark_output(out, sizeof *out);
    HITCH("romfs_read_end", __func__, h, done);
    return 0;
}

uint32_t romfs_size(int64_t *out, uint64_t h) {
    uint64_t size = 0;
    if (!out || !handle_acquire(h, &size, NULL, NULL)) return FS_R_INVALID;
    handle_release(h);
    *out = (int64_t)size;
    hos_mark_output(out, sizeof *out);
    return 0;
}

void romfs_close(uint64_t h) {
    if (!romfs_handle(h)) rt_fatal("RomFS: close of invalid file handle %#llx", (unsigned long long)h);
    uint64_t j = h - ROMFS_HANDLE_BASE;
    plat_mutex_lock(&lock);
    int ok = handles[j] != NULL && !closing[j];
    if (ok) closing[j] = 1;
    plat_mutex_unlock(&lock);
    if (!ok) rt_fatal("RomFS: close of invalid file handle %#llx", (unsigned long long)h);
    handle_release(h);
}

uint32_t romfs_host_path(const char *path, char *out, size_t cap) {
    if (nup) return FS_R_PATH_NOT_FOUND;   // a package has no host files (romfs_list lists it)
    const char *p = romfs_path_relative(mount_name, path);
    if (!p) {   // the mount's root itself ("rom:/")
        size_t n = strlen(mount_name);
        if (!n || strncmp(path, mount_name, n) || strcmp(path + n, ":/")) return FS_R_PATH_NOT_FOUND;
        return snprintf(out, cap, "%s", root) < (int)cap ? 0 : FS_R_PATH_NOT_FOUND;
    }
    return host_path(out, cap, p) ? 0 : FS_R_PATH_NOT_FOUND;
}

// path without its trailing separators ("rom:/Orbitals/Content/Paks/", Unreal's pak search, names the directory itself;
// the root keeps its one) in out. 0 when there is no path or it does not fit.
static int path_trim(const char *path, char *out, size_t cap) {
    size_t n = path ? strlen(path) : 0;
    if (!path || n >= cap) return 0;
    memcpy(out, path, n + 1);
    while (n > 1 && out[n - 1] == '/' && out[n - 2] != ':') out[--n] = 0;
    return 1;
}

uint32_t romfs_entry_type(int *out, const char *path) {
    if (!out) return FS_R_INVALID;
    char trimmed[PLAT_PATH_MAX * 2];
    if (!path_trim(path, trimmed, sizeof trimmed)) return FS_R_PATH_NOT_FOUND;
    const char *p = romfs_path_relative(mount_name, trimmed);
    if (!p && romfs_is_root(trimmed)) p = "";
    if (!p) return FS_R_PATH_NOT_FOUND;
    if (nup) {
        if (*p && nup_find(p)) *out = FS_ENTRY_FILE;
        else if (nup_is_dir(p)) *out = FS_ENTRY_DIRECTORY;
        else return FS_R_PATH_NOT_FOUND;
        hos_mark_output(out, sizeof *out);
        return 0;
    }
    char hp[PLAT_PATH_MAX * 3];
    if (!(*p ? host_path(hp, sizeof hp, p) : snprintf(hp, sizeof hp, "%s", root) < (int)sizeof hp))
        return FS_R_PATH_NOT_FOUND;
    if (plat_file_exists(hp)) *out = FS_ENTRY_FILE;
    else if (plat_dir_exists(hp)) *out = FS_ENTRY_DIRECTORY;
    else return FS_R_PATH_NOT_FOUND;
    hos_mark_output(out, sizeof *out);
    return 0;
}

// The directory's entries, each once through add (name, PLAT_FS_FILE or PLAT_FS_DIR, size): the folder's own listing,
// or the package's files and folders one level under the path. 0, or FS_R_PATH_NOT_FOUND when it is no directory.
uint32_t romfs_list(const char *path, int (*add)(const char *name, int kind, uint64_t size, void *ctx), void *ctx) {
    char trimmed[PLAT_PATH_MAX * 2];
    if (!path_trim(path, trimmed, sizeof trimmed)) return FS_R_PATH_NOT_FOUND;
    path = trimmed;
    if (!nup) {
        char hp[PLAT_PATH_MAX * 3];
        uint32_t r = romfs_host_path(path, hp, sizeof hp);
        if (r) return r;
        if (plat_fs_kind(hp) != PLAT_FS_DIR) return FS_R_PATH_NOT_FOUND;
        return plat_fs_list(hp, add, ctx) ? FS_R_PATH_NOT_FOUND : 0;
    }
    const char *p = romfs_path_relative(mount_name, path);
    if (!p) p = romfs_is_root(path) ? "" : NULL;
    if (!p || !nup_is_dir(p)) return FS_R_PATH_NOT_FOUND;
    char pre[PLAT_PATH_MAX * 2];
    if (snprintf(pre, sizeof pre, "%s%s", p, *p ? "/" : "") >= (int)sizeof pre) return FS_R_PATH_NOT_FOUND;
    size_t pl = strlen(pre);
    char last[PLAT_PATH_MAX * 2] = "";   // the folder named last: files are sorted, so one folder's files are adjacent
    for (size_t i = nup_lower(pre); i < nup_count && !strncmp(nup_files[i].path, pre, pl); i++) {
        const char *rest = nup_files[i].path + pl, *slash = strchr(rest, '/');
        if (!slash) {
            if (!add(rest, PLAT_FS_FILE, nup_files[i].size, ctx)) break;
            continue;
        }
        size_t k = (size_t)(slash - rest);
        if (k >= sizeof last || (strlen(last) == k && !strncmp(last, rest, k))) continue;
        memcpy(last, rest, k);
        last[k] = 0;
        if (!add(last, PLAT_FS_DIR, 0, ctx)) break;
    }
    return 0;
}

// ---- overrides
// nn::Result nn::fs::MountRom(const char *name, void *cache, size_t cache_size)
static void ov_mount_rom(Cpu *c) { ret_x(c, romfs_mount(arg_p(c, 0))); }
// nn::Result nn::fs::QueryMountRomCacheSize(size_t *out): no cache needed, the host reads the files directly
static void ov_query_cache(Cpu *c) {
    uint64_t *out = arg_p(c, 0);
    if (out) *out = 0;
    hos_mark_output(out, sizeof *out);
    ret_x(c, out ? 0 : FS_R_INVALID);
}
// void nn::fs::InitializeForApplication(): SDK-internal; no fs service session is needed
static void ov_initialize(Cpu *c) {
    (void)c;
    fs_init();
}

HOST_OVERRIDE("_ZN2nn2fs8MountRomEPKcPvm", ov_mount_rom);
HOST_OVERRIDE("_ZN2nn2fs8MountRomEPKc", ov_mount_rom);   // the form without a cache (Switch 2 SDKs); x1, x2 unused
HOST_OVERRIDE("_ZN2nn2fs22QueryMountRomCacheSizeEPm", ov_query_cache);
HOST_OVERRIDE("_ZN2nn2fs24InitializeForApplicationEv", ov_initialize);
