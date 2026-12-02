// SPDX-License-Identifier: GPL-3.0-or-later
// The game's control data for the host's windows (host.h hos_title, hos_icon): its name from the NACP and its icon, as
// nxnative names and decorates its app (dm/tools/nacp.py, scripts/pack_nup.py, MIT). Where they are looked for:
//   - the .nup package the RomFS is read from (a55uka/nup SPEC.md section 5): each base or update record's meta block,
//     NACP (type 2, 0x4000 bytes) and icon (type 3, JPEG or PNG), the update's over the base's. Packages written by nup
//     PR #20 number the types one lower (pack_nup.py shifted_meta): a 0x4000-byte non-image record of type 1 is then the
//     NACP and an image of type 2 the icon.
//   - files beside the RomFS or the ExeFS folder, as nxnative's extraction leaves them: control.nacp, icon.jpg, icon.png,
//     icon_AmericanEnglish.dat.
// The name falls back to HosGame.name, the icon to none. NACP title area: 16 entries of 0x300 bytes (name 0x200,
// publisher 0x100), or in newer SDKs a u16 size and raw deflate inflating to 32 entries.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cradlehos/hos.h"
#include "host.h"
#include "ov.h"
#include "platform.h"
#include "cradleio/cio_ui.h"

#define NACP_SIZE 0x4000
enum { T_NACP = 2, T_ICON = 3 };

static uint32_t rd32(const uint8_t *p) { return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24; }
static uint64_t rd64(const uint8_t *p) { return rd32(p) | (uint64_t)rd32(p + 4) << 32; }
static int is_image(const uint8_t *p, size_t n) {
    return n >= 4 && ((p[0] == 0xFF && p[1] == 0xD8) || !memcmp(p, "\x89PNG", 4));
}

static int pread_all(PlatFile *f, void *buf, uint64_t n, uint64_t off) {
    uint64_t done = 0;
    while (done < n) {
        uint32_t chunk = n - done > (1u << 30) ? (1u << 30) : (uint32_t)(n - done);
        int64_t r = plat_file_pread(f, (uint8_t *)buf + done, chunk, off + done);
        if (r <= 0) return 0;
        done += (uint64_t)r;
    }
    return 1;
}

// The NACP and icon of a .nup's base and update records (the later record's over the earlier's).
static void from_nup(const char *path, uint8_t **nacp, uint8_t **icon, size_t *icon_n) {
    PlatFile *f = plat_file_open(path);
    if (!f) return;
    uint8_t head[0x80], th[0x30];
    if (!pread_all(f, head, sizeof head, 0) || memcmp(head, "NUP\x01", 4)) goto out;
    uint64_t toc = rd64(head + 8), fsize = (uint64_t)plat_file_size(path);
    if (!pread_all(f, th, sizeof th, toc) || memcmp(th, "TOC\x01", 4)) goto out;
    uint32_t nt = rd32(th + 4);
    for (uint32_t i = 0; i < nt && i < 64; i++) {
        uint8_t r[0x40];
        if (!pread_all(f, r, sizeof r, toc + 0x30 + (uint64_t)i * 0x40)) break;
        uint64_t off = rd64(r + 0x20);
        uint32_t size = rd32(r + 0x28);
        if (r[0x18] > 1 || !size || size > (8u << 20) || off > fsize || fsize - off < size) continue;   // base, update
        uint8_t *m = malloc(size);
        if (!m || !pread_all(f, m, size, off)) {
            free(m);
            continue;
        }
        const uint8_t *rec[5] = {0};
        uint32_t len[5] = {0};
        for (uint32_t p = 0; p + 8 <= size;) {
            uint32_t t = (uint32_t)m[p] | (uint32_t)m[p + 1] << 8, n = rd32(m + p + 4);
            p += 8;
            if (n > size - p) break;
            if (t < 5 && !rec[t]) rec[t] = m + p, len[t] = n;
            p += n;
        }
        // SPEC numbering unless the content says the record is one type lower (nup PR #20)
        const uint8_t *nc = NULL, *ic = NULL;
        size_t icn = 0;
        if (rec[T_NACP] && len[T_NACP] == NACP_SIZE && !is_image(rec[T_NACP], len[T_NACP])) nc = rec[T_NACP];
        else if (rec[T_NACP - 1] && len[T_NACP - 1] == NACP_SIZE && memcmp(rec[T_NACP - 1], "META", 4)) nc = rec[T_NACP - 1];
        if (rec[T_ICON] && is_image(rec[T_ICON], len[T_ICON])) ic = rec[T_ICON], icn = len[T_ICON];
        else if (rec[T_ICON - 1] && is_image(rec[T_ICON - 1], len[T_ICON - 1])) ic = rec[T_ICON - 1], icn = len[T_ICON - 1];
        if (nc) {
            free(*nacp);
            if ((*nacp = malloc(NACP_SIZE))) memcpy(*nacp, nc, NACP_SIZE);
        }
        if (ic) {
            free(*icon);
            if ((*icon = malloc(icn))) memcpy(*icon, ic, icn), *icon_n = icn;
        }
        free(m);
    }
out:
    plat_file_close(f);
}

// The folder of a path (a file's, or a folder's parent) into out.
static void parent_of(const char *path, char *out, size_t cap) {
    snprintf(out, cap, "%s", path);
    size_t n = strlen(out);
    while (n > 1 && (out[n - 1] == '/' || out[n - 1] == '\\')) out[--n] = 0;
    char *cut = plat_last_sep(out);
    char *f = strrchr(out, '/');
    if (f > cut) cut = f;
    if (cut) *cut = 0;
    else snprintf(out, cap, ".");
}

static uint8_t *read_beside(const char *const dirs[], int ndirs, const char *const names[], int nnames, uint64_t *n) {
    char p[PLAT_PATH_MAX * 3];
    for (int d = 0; d < ndirs; d++)
        for (int k = 0; k < nnames; k++) {
            if (!dirs[d][0]) continue;
            snprintf(p, sizeof p, "%s/%s", dirs[d], names[k]);
            uint8_t *data = plat_file_exists(p) ? plat_file_read(p, n) : NULL;
            if (data) return data;
        }
    return NULL;
}

// NACP language order (the title entries): Horizon's codes
static const char *const nacp_langs[] = {"en-US", "en-GB", "ja", "fr", "de", "es-419", "es", "it", "nl", "fr-CA", "pt",
                                         "ru", "ko", "zh-Hant", "zh-Hans", "pt-BR", "pl", "th"};

static int printable_utf8(const char *s) {
    for (const unsigned char *p = (const unsigned char *)s; *p; p++)
        if (*p < 0x20 || *p == 0x7F) return 0;
    return 1;
}

static void name_of(const uint8_t *nacp, char *out, size_t cap) {
    static uint8_t area[0x6000];
    const uint8_t *t = nacp;
    int entries = 16;
    uint32_t zn = (uint32_t)nacp[0] | (uint32_t)nacp[1] << 8;
    if (zn && zn <= 0x3000 - 2 && cio_inflate_raw(nacp + 2, zn, area, sizeof area) == (int)sizeof area) t = area, entries = 32;
    const char *want = ov_language();
    int pick = -1;
    for (int i = 0; i < (int)(sizeof nacp_langs / sizeof *nacp_langs) && i < entries; i++)
        if (!strcmp(nacp_langs[i], want) && t[i * 0x300]) pick = i;
    for (int i = 0; i < entries && pick < 0; i++)
        if (t[i * 0x300]) pick = i;
    if (pick < 0) return;
    char name[0x201];
    memcpy(name, t + pick * 0x300, 0x200);
    name[0x200] = 0;
    if (printable_utf8(name)) snprintf(out, cap, "%s", name);
}

static char title[0x201];
static uint8_t *icon_rgba;
static int icon_w, icon_h;

static void load_once(void *arg) {
    (void)arg;
    const RtConfig *c = rt_config();
    uint8_t *nacp = NULL, *icon = NULL;
    size_t icon_n = 0;
    if (c->romfs && !plat_dir_exists(c->romfs)) from_nup(c->romfs, &nacp, &icon, &icon_n);
    char d1[PLAT_PATH_MAX * 3] = "", d2[PLAT_PATH_MAX * 3] = "", d3[PLAT_PATH_MAX * 3] = "";
    if (c->romfs) {
        if (plat_dir_exists(c->romfs)) snprintf(d1, sizeof d1, "%s", c->romfs);
        parent_of(c->romfs, d2, sizeof d2);
    }
    if (c->exefs) parent_of(c->exefs, d3, sizeof d3);
    const char *dirs[] = {d1, d2, d3};
    uint64_t n = 0;
    if (!nacp) {
        static const char *const names[] = {"control.nacp"};
        uint8_t *f = read_beside(dirs, 3, names, 1, &n);
        if (f && n >= NACP_SIZE) nacp = f;
        else free(f);
    }
    if (!icon) {
        static const char *const names[] = {"icon.jpg", "icon.png", "icon_AmericanEnglish.dat"};
        icon = read_beside(dirs, 3, names, 3, &n);
        icon_n = (size_t)n;
    }
    if (nacp) name_of(nacp, title, sizeof title);
    if (icon) icon_rgba = cio_image_decode(icon, icon_n, &icon_w, &icon_h);
    rt_log("control: name %s%s, icon %s", title[0] ? title : hos_game.name ? hos_game.name : plat_config.app_name,
           title[0] ? " (NACP)" : nacp ? " (the NACP's name was empty)" : " (no NACP)",
           icon_rgba ? "found" : icon ? "unreadable" : "none");
    free(nacp);
    free(icon);
}

static void load(void) {
    static PlatOnce once = PLAT_ONCE_INIT;
    plat_once(&once, load_once, NULL);
}

const char *hos_title(void) {
    load();
    return title[0] ? title : hos_game.name ? hos_game.name : plat_config.app_name;
}

const uint8_t *hos_icon(int *w, int *h) {
    load();
    *w = icon_w, *h = icon_h;
    return icon_rgba;
}
