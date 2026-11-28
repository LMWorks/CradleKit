// SPDX-License-Identifier: GPL-3.0-or-later
// The driver fault list: programs whose pipeline compile crashed (or hung, or took too long with) a given driver build,
// never asked of that build again. After Grapnel's longshot_driver_faults.txt (gpu/vk/driver_faults.h), whose lines it
// still reads; the format is gfx/driver/README.md's "Driver fault list".
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <string>
#include <vector>

#include "driver_int.h"

namespace {

const char kHeader[] =
    "# cradlegfx driver fault list v1 (gfx/driver/README.md): <vendor> <driverVersion> <cache UUID or *> <kind> <key> "
    "[note]\n";
const char *const kKinds[] = {"", "crash", "hang", "timeout", "skip"};
constexpr size_t kKeyMax = 128, kNoteMax = 512;

struct Item {
    std::string key;
    CgFaultKind kind;
};

bool hexval(const char *s, size_t n, uint64_t *out) {
    if (!n || n > 16) return false;
    uint64_t v = 0;
    for (size_t i = 0; i < n; i++) {
        char c = s[i];
        int d = c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : c >= 'A' && c <= 'F' ? c - 'A' + 10 : -1;
        if (d < 0) return false;
        v = v << 4 | (uint64_t)d;
    }
    *out = v;
    return true;
}

// A key as stored: lower-case hex letters, so "ABC1" and "abc1" are one program; any other printable character kept.
bool norm_key(const char *s, size_t n, std::string *out) {
    if (!n || n > kKeyMax) return false;
    out->assign(s, n);
    for (char &c : *out) {
        if ((unsigned char)c <= ' ' || c == 0x7f) return false;
        if (c >= 'A' && c <= 'F') c = (char)(c - 'A' + 'a');
    }
    return true;
}

thread_local const char *tl_current;
thread_local char tl_key[kKeyMax + 1];

}  // namespace

struct CgFaultList {
    CgDriverId id;
    bool serial;
    std::vector<Item> bad;
    std::vector<std::string> building;
    PlatMutex mu = PLAT_MUTEX_INIT;
    PlatCond cv = PLAT_COND_INIT;

    const Item *find(const std::string &k) const {
        for (const Item &i : bad)
            if (i.key == k) return &i;
        return nullptr;
    }
    bool is_building(const std::string &k) const {
        for (const std::string &b : building)
            if (b == k) return true;
        return false;
    }
};

extern "C" const char *cg_fault_kind_name(CgFaultKind k) {
    return (unsigned)k < sizeof kKinds / sizeof *kKinds ? kKinds[k] : "";
}

extern "C" CgFaultList *cg_faults_new(const CgDriverId *id, int serial) {
    CgFaultList *l = new CgFaultList;
    l->id = *id;
    l->serial = serial != 0;
    return l;
}

extern "C" void cg_faults_free(CgFaultList *l) { delete l; }

// One line's tokens (spaces and tabs between them); the note is the rest of the line after the fifth.
static int tokens(const char *s, const char *e, const char *tb[6], size_t tn[6], const char **rest) {
    int n = 0;
    *rest = e;
    while (s < e && n < 6) {
        while (s < e && (*s == ' ' || *s == '\t' || *s == '\r')) s++;
        if (s >= e) break;
        if (n == 5) {
            *rest = s;
            break;
        }
        const char *b = s;
        while (s < e && *s != ' ' && *s != '\t' && *s != '\r') s++;
        tb[n] = b, tn[n] = (size_t)(s - b), n++;
    }
    return n;
}

// The line names this build: vendor and driverVersion equal, and the cache UUID equal or "*" (a line of Grapnel's,
// which has none, counts as "*").
static bool same_build(const CgDriverId &id, uint64_t vendor, uint64_t driver, const char *uuid, size_t un) {
    if (vendor != id.vendor || driver != id.driver) return false;
    if (un == 1 && uuid[0] == '*') return true;
    if (un != 32 || !id.has_build) return false;
    for (int i = 0; i < 16; i++) {
        uint64_t b;
        if (!hexval(uuid + 2 * i, 2, &b) || b != id.build[i]) return false;
    }
    return true;
}

extern "C" int cg_faults_parse(CgFaultList *l, const char *text, size_t len, int *malformed) {
    int added = 0, bad = 0;
    const char *s = text, *end = text + len;
    while (s < end) {
        const char *nl = (const char *)memchr(s, '\n', (size_t)(end - s));
        const char *e = nl ? nl : end;
        const char *p = s;
        s = nl ? nl + 1 : end;
        while (p < e && (*p == ' ' || *p == '\t')) p++;
        if (p >= e || *p == '#' || *p == '\r') continue;
        const char *tb[6];
        size_t tn[6];
        const char *rest;
        int n = tokens(p, e, tb, tn, &rest);
        uint64_t vendor, driver;
        std::string key;
        CgFaultKind kind = CG_FAULT_NONE;
        const char *uuid = "*";
        size_t un = 1;
        if (n == 3 && rest == e) {   // Grapnel's line: <vendor> <driver> <key>, a crash
            if (!hexval(tb[0], tn[0], &vendor) || !hexval(tb[1], tn[1], &driver) || !norm_key(tb[2], tn[2], &key)) {
                bad++;
                continue;
            }
            uint64_t k;
            if (!hexval(tb[2], tn[2], &k) || !k) {   // (Grapnel's keys are non-zero 64-bit hex)
                bad++;
                continue;
            }
            kind = CG_FAULT_CRASH;
        } else if (n >= 5) {
            uuid = tb[2], un = tn[2];
            for (int k = 1; k < 5; k++)
                if (strlen(kKinds[k]) == tn[3] && !memcmp(kKinds[k], tb[3], tn[3])) kind = (CgFaultKind)k;
            bool uuid_ok = (un == 1 && *uuid == '*') || un == 32;
            for (size_t i = 0; un == 32 && i < 32; i++) {
                uint64_t d;
                uuid_ok &= hexval(uuid + i, 1, &d);
            }
            if (!hexval(tb[0], tn[0], &vendor) || !hexval(tb[1], tn[1], &driver) || !uuid_ok || kind == CG_FAULT_NONE ||
                !norm_key(tb[4], tn[4], &key) || vendor > 0xffffffffu || driver > 0xffffffffu) {
                bad++;
                continue;
            }
        } else {
            bad++;
            continue;
        }
        if (!same_build(l->id, vendor, driver, uuid, un)) continue;
        plat_mutex_lock(&l->mu);
        if (!l->find(key)) l->bad.push_back(Item{key, kind}), added++;
        plat_mutex_unlock(&l->mu);
    }
    if (malformed) *malformed = bad;
    return added;
}

extern "C" int cg_faults_load(CgFaultList *l, const char *path) {
    if (!plat_file_exists(path)) return 0;
    uint64_t size = 0;
    uint8_t *data = plat_file_read(path, &size);
    if (!data) return -1;
    int malformed = 0;
    int n = cg_faults_parse(l, (const char *)data, (size_t)size, &malformed);
    free(data);
    if (malformed) cg_drv_log("driver: %s: %d malformed lines skipped", path, malformed);
    return n;
}

extern "C" CgFaultKind cg_faults_find(const CgFaultList *l, const char *key) {
    std::string k;
    if (!l || !key || !norm_key(key, strlen(key), &k)) return CG_FAULT_NONE;
    CgFaultList *m = const_cast<CgFaultList *>(l);
    plat_mutex_lock(&m->mu);
    const Item *i = l->find(k);
    CgFaultKind r = i ? i->kind : CG_FAULT_NONE;
    plat_mutex_unlock(&m->mu);
    return r;
}

extern "C" int cg_faults_add(CgFaultList *l, const char *key, CgFaultKind kind) {
    std::string k;
    if (!l || kind == CG_FAULT_NONE || !key || !norm_key(key, strlen(key), &k)) return 0;
    plat_mutex_lock(&l->mu);
    int fresh = !l->find(k);
    if (fresh) l->bad.push_back(Item{k, kind});
    plat_mutex_unlock(&l->mu);
    plat_cond_broadcast(&l->cv);
    return fresh;
}

extern "C" int cg_faults_count(const CgFaultList *l) {
    if (!l) return 0;
    CgFaultList *m = const_cast<CgFaultList *>(l);
    plat_mutex_lock(&m->mu);
    int n = (int)l->bad.size();
    plat_mutex_unlock(&m->mu);
    return n;
}

extern "C" size_t cg_faults_line(const CgDriverId *id, const char *key, CgFaultKind kind, const char *note, char *out,
                                 size_t cap) {
    std::string k;
    if (!key || !norm_key(key, strlen(key), &k) || kind == CG_FAULT_NONE || (unsigned)kind > CG_FAULT_SKIP) {
        if (cap) *out = 0;
        return 0;
    }
    if (note && (strlen(note) > kNoteMax || strpbrk(note, "\r\n"))) {
        if (cap) *out = 0;
        return 0;
    }
    char uuid[33] = "*";
    if (id->has_build)
        for (int i = 0; i < 16; i++) snprintf(uuid + 2 * i, 3, "%02x", id->build[i]);
    int n = snprintf(out, cap, "%04x %08x %s %s %s%s%s\n", id->vendor, id->driver, uuid, kKinds[kind], k.c_str(),
                     note && *note ? " " : "", note && *note ? note : "");
    return n < 0 ? 0 : (size_t)n;
}

extern "C" int cg_faults_append(const char *path, const char *line) {
    uint64_t size = 0;
    uint8_t *old = plat_file_exists(path) ? plat_file_read(path, &size) : nullptr;
    if (plat_file_exists(path) && !old) return 0;   // there, but unreadable: not overwritten
    std::string t = old ? std::string((const char *)old, (size_t)size) : std::string(kHeader);
    free(old);
    if (!t.empty() && t.back() != '\n') t += '\n';
    t += line;
    if (t.back() != '\n') t += '\n';
    return plat_file_write_atomic(path, t.data(), t.size());
}

// ---- the gate

extern "C" CgFaultGate cg_faults_begin(CgFaultList *l, const char *key, int wait) {
    std::string k;
    if (!l || !key || !norm_key(key, strlen(key), &k)) return CG_GATE_GO;   // (no key: nothing to keep out)
    CgFaultGate g = CG_GATE_GO;
    plat_mutex_lock(&l->mu);
    if (l->serial && wait)
        while (!l->find(k) && l->is_building(k)) plat_cond_wait(&l->cv, &l->mu);
    if (l->find(k)) g = CG_GATE_FAULTED;
    else if (l->serial && l->is_building(k)) g = CG_GATE_BUSY;
    else if (l->serial) l->building.push_back(k);
    plat_mutex_unlock(&l->mu);
    if (g == CG_GATE_GO) {
        snprintf(tl_key, sizeof tl_key, "%s", k.c_str());
        tl_current = tl_key;
    }
    return g;
}

extern "C" int cg_faults_end(CgFaultList *l, const char *key, CgFaultKind kind) {
    tl_current = nullptr;
    std::string k;
    if (!l || !key || !norm_key(key, strlen(key), &k)) return 0;
    int fresh = 0;
    plat_mutex_lock(&l->mu);
    for (size_t i = 0; i < l->building.size(); i++)
        if (l->building[i] == k) {
            l->building.erase(l->building.begin() + (long)i);
            break;
        }
    if (kind != CG_FAULT_NONE && !l->find(k)) l->bad.push_back(Item{k, kind}), fresh = 1;
    plat_mutex_unlock(&l->mu);
    plat_cond_broadcast(&l->cv);
    return fresh;
}

extern "C" const char *cg_faults_current(void) { return tl_current; }
