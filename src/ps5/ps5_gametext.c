// SPDX-License-Identifier: GPL-3.0-or-later
// Sources: DKB Recomp runtime/platform/ps5_gametext.c @ 465a0f1 and Orbitals runtime/platform/ps5_gametext.c @ c7036a4 + working tree of 2026-11-29 (GPL-3.0-or-later); adapted from Hookshot's PS5 port, host/ps5/ps5_gametext.c (GPL-3.0-or-later).
/* (ps5) The lifted game's code, mapped from direct memory before anything runs. The same mechanism serves every runtime
   that links this backend (DKB Recomp, Orbitals, Grapnel). The kernel loads a title's segments into the flexible pool,
   448 MiB in all, and the lifted code is larger: the title's linker script puts the game's objects in .gametext,
   between the code and the read-only data (DKB: obj/main and obj/sdk, tools/ps5/dkb-ps5.ld; Orbitals: every module
   under gamecode/, tools/build/ps5/orbitals-ps5.ld), and the title's split script (split-gametext.py,
   split_gametext.py) takes it out of the loaded image (the bytes go to game_text.bin beside eboot.bin) and writes the
   code's size and CRC-32 into hs_gametext_stamp. .lazybss holds the zero tables the linker script names, mapped the
   same way (DKB: a64_dirty, a64_gpu_pages), except the guest window's dirty table (plat_win_dirty_table, input section
   .bss.plat_win_dirty_table) when the title links one: its range is only reserved here, and ps5_window.c backs it in
   256 KiB parts as they are first touched (a mark costs memory where it lands, not 128 MiB of direct memory at start;
   Grapnel's whole 128 MiB table brought a save to the memory floor). Here, first in .preinit_array:
   - the region's addresses are checked free (sceKernelVirtualQuery) and reserved exactly there, never MAP_FIXED over
     something else;
   - direct memory is mapped there read-write; the code is read from the file, checked against the stamp, then made
     read+execute.
   All references between the game and the rest are PC-relative in one PIE, so nothing is relocated. Anything that does
   not hold ends the title with the reason in the kernel log (sceKernelDebugOutText) and
   <plat_config.ps5_data_dir>/boot_log.txt. It never runs the game's code half-mapped. Log lines start with
   plat_config.app_name. Only plat_config is read here (a const object: nothing else of the library has run yet).

   What a title that links this backend must give:
   - linker symbols __hs_gametext_start, __hs_gametext_end, __hs_lazybss_start and __hs_lazybss_end around the two
     regions (its linker script). They are weak here: a title without them (an empty region) maps nothing;
   - the split script's stamp in hs_gametext_stamp (defined here: 4 words, [0] the magic "SHGAMTXT");
   - this object in the link: nothing else of the library refers to it, so a link from libcradlekit.a needs
     -u hs_gametext_map (src/ps5/link.txt), and the split script refuses a link where its .preinit_array entry is not
     the first;
   - the wraps the rest of the backend needs (ps5_sys.c): --wrap=exit --wrap=_Exit --wrap=_exit --wrap=fopen, and to
     send stdout to the log --wrap=printf --wrap=vprintf --wrap=puts --wrap=putchar (src/ps5/link.txt).
   The files it looks for: /app0/game_text.bin, then <ps5_data_dir>/game_text.bin. */
#ifdef __PROSPERO__
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>
#include <unistd.h>

#include "platform.h"

int sceKernelReserveVirtualRange(void **addr, size_t len, int flags, size_t align);
int sceKernelAllocateDirectMemory(off_t start, off_t end, size_t len, size_t align, int type, off_t *out);
int sceKernelReleaseDirectMemory(off_t start, size_t len);
int sceKernelMapDirectMemory(void **addr, size_t len, int prot, int flags, off_t start, size_t align);
size_t sceKernelGetDirectMemorySize(void);
int sceKernelMprotect(const void *addr, size_t len, int prot);
int sceKernelMunmap(void *addr, size_t len);
int sceKernelAvailableFlexibleMemorySize(size_t *size);
int sceKernelDebugOutText(int channel, const char *text);
typedef struct {
    void *start, *end;
    off_t offset;
    int protection, memory_type;
    uint8_t flags;
    char name[32];
} Ps5GtQueryInfo;
int sceKernelVirtualQuery(const void *addr, int flags, Ps5GtQueryInfo *info, size_t size);

enum { K_READ = 0x1, K_WRITE = 0x2, K_EXEC = 0x4, K_FIXED = 0x10 };
#define GT_PAGE (16ULL << 10)
#define GT_ALIGN (2ULL << 20)

extern char __hs_gametext_start[] __attribute__((weak)), __hs_gametext_end[] __attribute__((weak)),
    __hs_lazybss_start[] __attribute__((weak)), __hs_lazybss_end[] __attribute__((weak));
/* (the split script writes [1] size, [2] CRC-32 of game_text.bin, [3] the region's link-time offset; [0] stays the magic) */
__attribute__((used, aligned(8))) volatile uint64_t hs_gametext_stamp[4] = {0x5458544D41474853ULL, 0, 0, 0};   /* "SHGAMTXT" */
/* (weak: a title of the old interface links no table, and a reference here must not pull src/window_table.c in) */
extern uint8_t plat_win_dirty_table[] __attribute__((weak));
extern const uint64_t plat_win_dirty_table_bytes __attribute__((weak));
static uintptr_t lazy_table_lo, lazy_table_hi;   /* the dirty table's range, reserved only (ps5_lazy_table) */
static int table_outside;                        /* linked, but not in .lazybss */

int ps5_lazy_table(uint64_t *lo, uint64_t *hi) {
    *lo = lazy_table_lo, *hi = lazy_table_hi;
    return lazy_table_hi > lazy_table_lo ? 1 : table_outside ? -1 : 0;
}

static const char *app(void) { return plat_config.app_name && *plat_config.app_name ? plat_config.app_name : "cradlekit"; }

static void say(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
#include <stdarg.h>
static void say(const char *fmt, ...) {
    char line[512];
    int n0 = snprintf(line, sizeof line - 1, "%s: ", app());
    if (n0 < 0 || n0 >= (int)sizeof line - 1) n0 = 0;
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(line + n0, sizeof line - 1 - (size_t)n0, fmt, ap);
    va_end(ap);
    if (n >= 0) n += n0;
    if (n < 0) return;
    if (n > (int)sizeof line - 2) n = (int)sizeof line - 2;
    line[n++] = '\n';
    line[n] = 0;
    sceKernelDebugOutText(0, line);   /* (a title's stderr does not reach klog, and this runs before main captures it) */
    /* (and a file, read without klog: ps5upload-lab fs-cat <ps5_data_dir>/boot_log.txt) */
    static int fd = -2;
    if (fd == -2) {
        char p[512];
        const char *dir = plat_config.ps5_data_dir;
        fd = dir && *dir && snprintf(p, sizeof p, "%s/boot_log.txt", dir) < (int)sizeof p
                 ? open(p, O_WRONLY | O_CREAT | O_APPEND, 0644)
                 : -1;
    }
    if (fd >= 0) (void)!write(fd, line, (size_t)n);
}
static void fail(const char *what) {
    say("the game's code could not be mapped: %s. The title stops here", what);
    _exit(78);
}

static uint32_t crc_table[256];
static uint32_t crc32_update(uint32_t crc, const uint8_t *p, size_t n) {
    if (!crc_table[1])
        for (uint32_t i = 0; i < 256; i++) {
            uint32_t c = i;
            for (int k = 0; k < 8; k++) c = c & 1 ? 0xEDB88320u ^ (c >> 1) : c >> 1;
            crc_table[i] = c;
        }
    crc = ~crc;
    while (n--) crc = crc_table[(crc ^ *p++) & 0xff] ^ (crc >> 8);
    return ~crc;
}

/* [lo, hi) free in the address space: one query per mapping it meets (flags 1: the next mapping at or above addr) */
static int range_free(uintptr_t lo, uintptr_t hi) {
    Ps5GtQueryInfo q;
    memset(&q, 0, sizeof q);
    if (sceKernelVirtualQuery((const void *)lo, 1, &q, sizeof q) != 0) return 1;   /* (nothing at or above lo) */
    return (uintptr_t)q.start >= hi;
}
/* reserve [lo, lo + len) exactly, map direct memory there read-write; 1 or 0 */
static int map_region(uintptr_t lo, size_t len, const char *name) {
    if (!range_free(lo, lo + len)) {
        say("%s at %#lx (+%#zx) is already in use", name, (unsigned long)lo, len);
        return 0;
    }
    void *at = (void *)lo;
    if (sceKernelReserveVirtualRange(&at, len, 0, 0) != 0 || at != (void *)lo) {
        say("%s: reserving %#lx (+%#zx) gave %p", name, (unsigned long)lo, len, at);
        if (at && at != (void *)lo) sceKernelMunmap(at, len);
        return 0;
    }
    const size_t whole = (len + GT_ALIGN - 1) & ~(GT_ALIGN - 1);
    off_t phys = 0;
    if (sceKernelAllocateDirectMemory(0, (off_t)sceKernelGetDirectMemorySize(), whole, GT_ALIGN, 0, &phys) != 0) {
        say("%s: no %zu MiB of direct memory", name, whole >> 20);
        return 0;
    }
    at = (void *)lo;
    if (sceKernelMapDirectMemory(&at, len, K_READ | K_WRITE, K_FIXED, phys, GT_PAGE) != 0 || at != (void *)lo) {
        say("%s: mapping direct memory at %#lx failed", name, (unsigned long)lo);
        return 0;
    }
    return 1;
}

static int read_all(int fd, uint8_t *to, size_t n) {
    size_t done = 0;
    while (done < n) {
        const ssize_t r = read(fd, to + done, n - done > (64u << 20) ? (64u << 20) : n - done);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) return 0;
        done += (size_t)r;
    }
    return 1;
}

__attribute__((used)) void hs_gametext_map(void) {
    const uintptr_t gt = (uintptr_t)__hs_gametext_start, lz = (uintptr_t)__hs_lazybss_start;
    const size_t gt_len = (size_t)(__hs_gametext_end - __hs_gametext_start);
    const size_t lz_len = (size_t)(__hs_lazybss_end - __hs_lazybss_start);
    size_t flex = 0;
    sceKernelAvailableFlexibleMemorySize(&flex);
    say("game code %zu MiB at %#lx, zero tables %zu MiB at %#lx; flexible memory free %zu MiB", gt_len >> 20,
        (unsigned long)gt, lz_len >> 20, (unsigned long)lz, flex >> 20);
    if (gt_len) {
        if (hs_gametext_stamp[1] != gt_len) fail("the eboot was not split (the split script) or its stamp does not match");
        char data_copy[512];
        const char *dir = plat_config.ps5_data_dir;
        int has_data = dir && *dir && snprintf(data_copy, sizeof data_copy, "%s/game_text.bin", dir) < (int)sizeof data_copy;
        const char *paths[] = {"/app0/game_text.bin", has_data ? data_copy : NULL};
        int fd = -1;
        const char *used = NULL;
        for (int i = 0; i < 2 && fd < 0; i++)
            if (paths[i]) fd = open(used = paths[i], O_RDONLY);
        if (fd < 0) fail("no game_text.bin beside eboot.bin");
        const off_t size = lseek(fd, 0, SEEK_END);
        lseek(fd, 0, SEEK_SET);
        if (size != (off_t)gt_len) { close(fd); fail("game_text.bin is not this eboot's (its size differs)"); }
        if (!map_region(gt, gt_len, "the game's code")) { close(fd); fail("its address range is not free"); }
        const int ok = read_all(fd, (uint8_t *)gt, gt_len);
        close(fd);
        if (!ok) fail("game_text.bin could not be read whole");
        if (crc32_update(0, (const uint8_t *)gt, gt_len) != (uint32_t)hs_gametext_stamp[2])
            fail("game_text.bin is not this eboot's (its CRC-32 differs)");
        if (sceKernelMprotect((void *)gt, gt_len, K_READ | K_EXEC) != 0) {
            if (sceKernelMprotect((void *)gt, gt_len, K_READ | K_WRITE | K_EXEC) != 0)
                fail("the kernel refuses to make direct memory executable");
            say("the game's code is read-write-execute (read-execute was refused)");
        }
        say("the game's code mapped from %s", used);
    }
    /* the guest window's dirty table, when it is in .lazybss: reserved only, the rest of the region mapped around it */
    const uintptr_t t0 = &plat_win_dirty_table_bytes ? (uintptr_t)plat_win_dirty_table : 0;
    const uintptr_t t1 = t0 ? t0 + (uintptr_t)plat_win_dirty_table_bytes : 0;
    if (t0 && !(t0 >= lz && t1 <= lz + lz_len)) table_outside = 1;
    if (t0 && !table_outside && !(t0 % GT_PAGE) && !(t1 % GT_PAGE)) {
        if (t0 > lz && !map_region(lz, t0 - lz, "the zero tables below the dirty table")) fail("the zero tables' range is not free");
        void *at = (void *)t0;
        if (!range_free(t0, t1) || sceKernelReserveVirtualRange(&at, t1 - t0, 0, 0) != 0 || at != (void *)t0)
            fail("the dirty table's range in .lazybss could not be reserved");
        if (lz + lz_len > t1 && !map_region(t1, lz + lz_len - t1, "the zero tables above the dirty table"))
            fail("the zero tables' range is not free");
        if (t0 > lz) memset((void *)lz, 0, t0 - lz);
        if (lz + lz_len > t1) memset((void *)t1, 0, lz + lz_len - t1);
        lazy_table_lo = t0, lazy_table_hi = t1;
        say("the guest window's dirty table: %zu MiB at %#lx, reserved, backed as touched", (size_t)(t1 - t0) >> 20,
            (unsigned long)t0);
    } else if (lz_len) {
        if (!map_region(lz, lz_len, "the zero tables")) fail("the zero tables' address range is not free");
        memset((void *)lz, 0, lz_len);
    }
    flex = 0;
    sceKernelAvailableFlexibleMemorySize(&flex);
    say("regions mapped; flexible memory free %zu MiB", flex >> 20);
}
/* (first of all: .preinit_array runs before every constructor (PS5_Vulkan tooling/native/app_crt.cpp), and a constructor
   could reach the game's code: three of DKB's are the game's own (hl_gate_in_*), and a C++ static constructor could in
   Orbitals. The split script refuses a link where this is not the first entry) */
__attribute__((used, section(".preinit_array"))) static void (*const hs_gametext_pre)(void) = hs_gametext_map;
#endif
