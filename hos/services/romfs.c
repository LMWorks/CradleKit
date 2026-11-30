// SPDX-License-Identifier: GPL-3.0-or-later
// The game's RomFS as the extracted folder (rt_config()->romfs): nn::fs::MountRom mounts it, every open of
// "<mount>:/<path>" opens <folder>/<path> on the host. Nothing is indexed or hashed at start; a path that is not there is
// PathNotFound, as on the console. Reads are positional (platform.h plat_file_pread), so threads read in parallel
// without a file-pointer lock. Its interface (fs.h) and overrides are DKB Recomp's runtime/romfs.c @ 465a0f1, whose
// image, index, overlay and .nup paths are not carried here; that file was adapted from MacNativeGames
// games/totk/runtime/romfs.c @ b75be8cf (MIT, Copyright (c) 2026 MacNativeGames contributors).
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "fs.h"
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

static void init_once(void *param) {
    (void)param;
    const char *dir = rt_config()->romfs;
    if (!dir || !*dir || snprintf(root, sizeof root, "%s", dir) >= (int)sizeof root)
        rt_fatal("RomFS: no folder configured (--romfs)");
    if (!plat_dir_exists(root)) rt_fatal("RomFS: the folder %s is missing (pass the extracted RomFS with --romfs)", root);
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
    char hp[PLAT_PATH_MAX * 3];
    if (!p || !host_path(hp, sizeof hp, p) || !plat_file_exists(hp)) return FS_R_PATH_NOT_FOUND;
    PlatFile *f = plat_file_open(hp);
    if (!f) return FS_R_PATH_NOT_FOUND;
    PlatFileId id;
    uint64_t size = plat_file_id(f, &id) ? id.size : 0;
    plat_mutex_lock(&lock);
    for (unsigned j = 1; j < NH; j++)
        if (!handles[j]) {
            handles[j] = f;
            sizes[j] = size;
            names[j] = strdup(p);
            refs[j] = 1;
            closing[j] = 0;
            *out = ROMFS_HANDLE_BASE + j;
            plat_mutex_unlock(&lock);
            return 0;
        }
    plat_mutex_unlock(&lock);
    rt_fatal("RomFS file handle table full (%d)", NH);
}

static PlatFile *handle_acquire(uint64_t h, uint64_t *size, const char **name) {
    if (!romfs_handle(h)) return NULL;
    uint64_t j = h - ROMFS_HANDLE_BASE;
    plat_mutex_lock(&lock);
    PlatFile *f = !closing[j] ? handles[j] : NULL;
    if (f) {
        refs[j]++;
        if (size) *size = sizes[j];
        if (name) *name = names[j];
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
    if (f) plat_file_close(f);
    free(name);
}

uint32_t romfs_read(uint64_t *out, uint64_t h, int64_t offset, void *buffer, uint64_t size) {
    uint64_t fsize = 0;
    const char *name = NULL;
    PlatFile *f = handle_acquire(h, &fsize, &name);
    if (!out || offset < 0 || !f) {
        if (f) handle_release(h);
        return FS_R_INVALID;
    }
    if ((uint64_t)offset > fsize || (!buffer && size)) {
        handle_release(h);
        return FS_R_INVALID;
    }
    uint64_t n = size < fsize - (uint64_t)offset ? size : fsize - (uint64_t)offset, done = 0;
    uint64_t t0 = plat_now_ns();
    while (done < n) {
        uint32_t chunk = n - done > READ_CHUNK ? READ_CHUNK : (uint32_t)(n - done);
        mem_thaw((uintptr_t)buffer + done, chunk);    // thaw frozen pages before the kernel writes them
        mem_touch((uintptr_t)buffer + done, chunk);   // the kernel's write fails on a lazily uncommitted heap page
        int64_t r = plat_file_pread(f, (uint8_t *)buffer + done, chunk, (uint64_t)offset + done);
        if (r <= 0) rt_fatal("RomFS read failure at %#llx of %s", (unsigned long long)(offset + done), name ? name : "?");
        done += (uint64_t)r;
    }
    uint64_t dt = plat_now_ns() - t0;
    if (dt >= 50000000ull)   // 50 ms: long enough to be the whole frame
        rt_log("romfs: slow read %s: %llu KiB in %.1f ms", name ? name : "?", (unsigned long long)(n / 1024),
               dt / 1e6);
    handle_release(h);
    *out = done;
    return 0;
}

uint32_t romfs_size(int64_t *out, uint64_t h) {
    uint64_t size = 0;
    if (!out || !handle_acquire(h, &size, NULL)) return FS_R_INVALID;
    handle_release(h);
    *out = (int64_t)size;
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
    const char *p = romfs_path_relative(mount_name, path);
    if (!p) {   // the mount's root itself ("rom:/")
        size_t n = strlen(mount_name);
        if (!n || strncmp(path, mount_name, n) || strcmp(path + n, ":/")) return FS_R_PATH_NOT_FOUND;
        return snprintf(out, cap, "%s", root) < (int)cap ? 0 : FS_R_PATH_NOT_FOUND;
    }
    return host_path(out, cap, p) ? 0 : FS_R_PATH_NOT_FOUND;
}

uint32_t romfs_entry_type(int *out, const char *path) {
    if (!out) return FS_R_INVALID;
    const char *p = romfs_path_relative(mount_name, path);
    char hp[PLAT_PATH_MAX * 3];
    if (!p || !host_path(hp, sizeof hp, p)) return FS_R_PATH_NOT_FOUND;
    if (plat_file_exists(hp)) *out = FS_ENTRY_FILE;
    else if (plat_dir_exists(hp)) *out = FS_ENTRY_DIRECTORY;
    else return FS_R_PATH_NOT_FOUND;
    return 0;
}

// ---- overrides
// nn::Result nn::fs::MountRom(const char *name, void *cache, size_t cache_size)
static void ov_mount_rom(Cpu *c) { ret_x(c, romfs_mount(arg_p(c, 0))); }
// nn::Result nn::fs::QueryMountRomCacheSize(size_t *out): no cache needed, the host reads the files directly
static void ov_query_cache(Cpu *c) {
    uint64_t *out = arg_p(c, 0);
    if (out) *out = 0;
    ret_x(c, out ? 0 : FS_R_INVALID);
}
// void nn::fs::InitializeForApplication(): SDK-internal; no fs service session is needed
static void ov_initialize(Cpu *c) {
    (void)c;
    fs_init();
}

HOST_OVERRIDE("_ZN2nn2fs8MountRomEPKcPvm", ov_mount_rom);
HOST_OVERRIDE("_ZN2nn2fs22QueryMountRomCacheSizeEPm", ov_query_cache);
HOST_OVERRIDE("_ZN2nn2fs24InitializeForApplicationEv", ov_initialize);
