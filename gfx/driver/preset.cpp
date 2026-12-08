// SPDX-License-Identifier: GPL-3.0-or-later
// The driver preset: parsing the table (preset_ps5.txt), the env.txt lines it generates, and applying it to the
// environment. tools/preset.py writes the same env text from the same file; t_driver_preset compares the two.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <string>
#include <vector>

#include "driver_int.h"

namespace {

enum Field { F_NAME, F_LAYER, F_CLASS, F_VALUE, F_MERGE, F_NEEDS, F_DKB, F_ORBITALS, F_GRAPNEL, F_CONFLICT, F_WHAT,
             F_EVIDENCE, F_N };
const char *const kFieldNames[F_N] = {"name", "layer", "class", "value", "merge", "needs", "dkb", "orbitals",
                                      "grapnel", "conflict", "what", "evidence"};
const char *const kLayers[] = {"driver", "renderer", "platform"};
const char *const kClasses[] = {"hang", "safety", "perf", "workaround", "cache", "diag"};

struct Entry {
    std::string f[F_N];
};

bool one_of(const std::string &s, const char *const *set, size_t n) {
    for (size_t i = 0; i < n; i++)
        if (s == set[i]) return true;
    return false;
}

std::string trim(const char *b, const char *e) {
    while (b < e && (*b == ' ' || *b == '\t' || *b == '\r')) b++;
    while (e > b && (e[-1] == ' ' || e[-1] == '\t' || e[-1] == '\r')) e--;
    return std::string(b, e);
}

bool env_name_ok(const std::string &s) {
    if (s.empty()) return false;
    for (char c : s)
        if (!((c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_')) return false;
    return true;
}

}  // namespace

struct CgPreset {
    std::vector<Entry> entries;
    std::vector<CgSwitch> sw;   // pointers into entries, made once parsing is done
};

static int fail(char *err, size_t cap, int line, const char *what, const std::string &detail) {
    if (err && cap) snprintf(err, cap, "line %d: %s%s%s", line, what, detail.empty() ? "" : ": ", detail.c_str());
    return 0;
}

// The block that ends at line `line` (or the end of the text): its required fields and their values.
static int check_entry(const Entry &e, int line, char *err, size_t cap) {
    if (e.f[F_LAYER].empty() || e.f[F_CLASS].empty() || e.f[F_VALUE].empty())
        return fail(err, cap, line, "a block needs layer, class and value", e.f[F_NAME]);
    if (!one_of(e.f[F_LAYER], kLayers, 3)) return fail(err, cap, line, "unknown layer", e.f[F_LAYER]);
    if (!one_of(e.f[F_CLASS], kClasses, 6)) return fail(err, cap, line, "unknown class", e.f[F_CLASS]);
    if (!e.f[F_MERGE].empty() && e.f[F_MERGE] != "list") return fail(err, cap, line, "unknown merge", e.f[F_MERGE]);
    if (e.f[F_LAYER] == "driver" && !env_name_ok(e.f[F_NAME]))
        return fail(err, cap, line, "a driver switch is an environment variable name", e.f[F_NAME]);
    if (e.f[F_LAYER] != "driver" && e.f[F_NAME].compare(0, 3, "cg.") != 0)
        return fail(err, cap, line, "a renderer or platform switch is named cg.<name>", e.f[F_NAME]);
    if (e.f[F_CLASS] == "diag" && e.f[F_VALUE] != "-")
        return fail(err, cap, line, "a diag switch is never set by the preset (value -)", e.f[F_NAME]);
    return 1;
}

extern "C" CgPreset *cg_preset_parse(const char *text, size_t len, char *err, size_t errcap) {
    CgPreset *p = new CgPreset;
    const char *s = text, *end = text + len;
    int line = 0, ok = 1;
    Entry cur;
    bool in = false;
    while (ok && s < end) {
        const char *nl = (const char *)memchr(s, '\n', (size_t)(end - s));
        const char *le = nl ? nl : end;
        line++;
        std::string l = trim(s, le);
        s = nl ? nl + 1 : end;
        if (l.empty() || l[0] == '#') continue;
        if (l[0] == '[') {
            if (l.back() != ']' || l.size() < 3) {
                ok = fail(err, errcap, line, "a block starts with [name]", l);
                break;
            }
            if (in && !(ok = check_entry(cur, line, err, errcap))) break;
            if (in) p->entries.push_back(cur);
            cur = Entry();
            cur.f[F_NAME] = l.substr(1, l.size() - 2);
            for (const Entry &e : p->entries)
                if (e.f[F_NAME] == cur.f[F_NAME]) ok = fail(err, errcap, line, "the name is there twice", cur.f[F_NAME]);
            in = true;
            continue;
        }
        size_t eq = l.find('=');
        if (!in || eq == std::string::npos) {
            ok = fail(err, errcap, line, in ? "a field is key = value" : "a field outside a block", l);
            break;
        }
        std::string k = trim(l.data(), l.data() + eq), v = trim(l.data() + eq + 1, l.data() + l.size());
        int fi = -1;
        for (int i = 1; i < F_N; i++)
            if (k == kFieldNames[i]) fi = i;
        if (fi < 0) {
            ok = fail(err, errcap, line, "unknown field", k);
            break;
        }
        if (!cur.f[fi].empty()) {
            ok = fail(err, errcap, line, "the field is there twice", k);
            break;
        }
        cur.f[fi] = v;
    }
    if (ok && in && (ok = check_entry(cur, line, err, errcap))) p->entries.push_back(cur);
    if (ok && p->entries.empty()) ok = fail(err, errcap, line, "no block", "");
    if (!ok) {
        delete p;
        return nullptr;
    }
    p->sw.resize(p->entries.size());
    for (size_t i = 0; i < p->entries.size(); i++) {
        const std::string *f = p->entries[i].f;
        p->sw[i] = CgSwitch{f[F_NAME].c_str(),     f[F_LAYER].c_str(),   f[F_CLASS].c_str(),    f[F_VALUE].c_str(),
                            f[F_MERGE].c_str(),    f[F_NEEDS].c_str(),   f[F_DKB].c_str(),      f[F_ORBITALS].c_str(),
                            f[F_GRAPNEL].c_str(),  f[F_CONFLICT].c_str(), f[F_WHAT].c_str(),    f[F_EVIDENCE].c_str()};
    }
    return p;
}

extern "C" void cg_preset_free(CgPreset *p) { delete p; }

// ---- the embedded PS5 preset

static const char kPs5Text[] =
#include "preset_ps5.inc"
    ;

extern "C" const char *cg_preset_ps5_text(void) { return kPs5Text; }

static CgPreset *ps5_preset;
static PlatOnce ps5_once = PLAT_ONCE_INIT;

static void ps5_parse(void *) {
    char err[256];
    ps5_preset = cg_preset_parse(kPs5Text, sizeof kPs5Text - 1, err, sizeof err);
    if (!ps5_preset) cg_drv_log("driver: the embedded PS5 preset does not parse (%s)", err);
}

extern "C" const CgPreset *cg_preset_ps5(void) {
    plat_once(&ps5_once, ps5_parse, nullptr);
    return ps5_preset;
}

// ---- queries

extern "C" int cg_preset_count(const CgPreset *p) { return p ? (int)p->sw.size() : 0; }

extern "C" const CgSwitch *cg_preset_at(const CgPreset *p, int i) {
    return p && i >= 0 && (size_t)i < p->sw.size() ? &p->sw[(size_t)i] : nullptr;
}

extern "C" const CgSwitch *cg_preset_find(const CgPreset *p, const char *name) {
    if (!p || !name) return nullptr;
    for (const CgSwitch &s : p->sw)
        if (!strcmp(s.name, name)) return &s;
    return nullptr;
}

extern "C" const char *cg_preset_value(const CgPreset *p, const char *name, const char *fallback) {
    const CgSwitch *s = cg_preset_find(p, name);
    return s && strcmp(s->value, "-") ? s->value : fallback;
}

extern "C" long cg_preset_int(const CgPreset *p, const char *name, long fallback) {
    const char *v = cg_preset_value(p, name, nullptr);
    if (!v) return fallback;
    char *e = nullptr;
    long n = strtol(v, &e, 0);
    return e && e != v && !*e ? n : fallback;
}

extern "C" int cg_switch_hang(const CgSwitch *s) { return s && !strcmp(s->klass, "hang"); }

// ---- the env text

static std::string expand(const char *value, const char *data_dir) {
    std::string v = value;
    if (!data_dir) return v;
    size_t dlen = strlen(data_dir);
    for (size_t at = 0; (at = v.find("${DATA}", at)) != std::string::npos;) {
        v.replace(at, 7, data_dir);
        at += dlen;
    }
    return v;
}

static size_t put(const std::string &s, char *out, size_t cap) {
    if (cap) {
        size_t n = s.size() < cap - 1 ? s.size() : cap - 1;
        memcpy(out, s.data(), n);
        out[n] = 0;
    }
    return s.size();
}

// The format is tools/preset.py's env_text, line for line.
extern "C" size_t cg_preset_env_text(const CgPreset *p, const char *data_dir, char *out, size_t cap) {
    std::string t =
        "# The driver switches of CradleKit's PS5 preset (gfx/driver/preset_ps5.txt), generated by\n"
        "# gfx/driver/tools/preset.py: edit the preset, not this text. A title's env.txt starts from these lines; a line\n"
        "# there wins over the preset, which the library applies at start (cg_ps5_driver_env_apply) to every switch env.txt\n"
        "# leaves unset.\n";
    if (!p) return put(t, out, cap);
    for (const CgSwitch &s : p->sw) {
        if (strcmp(s.layer, "driver") || !strcmp(s.value, "-")) continue;
        t += "\n# [";
        t += s.klass;
        t += "] ";
        t += s.what;
        t += "\n";
        if (!data_dir && strstr(s.value, "${DATA}")) t += "# (set by the library: ${DATA} is the title's data root) ";
        t += s.name;
        t += "=";
        t += expand(s.value, data_dir);
        t += "\n";
    }
    t += "\n# Not set by the preset (gfx/driver/README.md):\n";
    for (const CgSwitch &s : p->sw) {
        if (strcmp(s.layer, "driver") || strcmp(s.value, "-")) continue;
        t += "#   ";
        t += s.name;
        t += " [";
        t += s.klass;
        t += "]";
        if (*s.needs) {
            t += " needs ";
            t += s.needs;
        }
        t += "\n";
    }
    t += "\n# Renderer and platform policy (cg_preset_value; each runtime spells these its own way today):\n";
    for (const CgSwitch &s : p->sw) {
        if (!strcmp(s.layer, "driver")) continue;
        t += "#   ";
        t += s.name;
        t += " = ";
        t += s.value;
        t += " [";
        t += s.klass;
        t += "]\n";
    }
    return put(t, out, cap);
}

// ---- lists

static void split(const char *s, std::vector<std::string> &out) {
    if (!s) return;
    while (*s) {
        const char *c = strchr(s, ',');
        const char *e = c ? c : s + strlen(s);
        std::string item = trim(s, e);
        if (!item.empty()) out.push_back(item);
        s = c ? c + 1 : e;
    }
}

// When applying the PS5 preset, "-x" removes its x without passing "-x" to the driver.
static std::string merge_list(const char *have, const char *want, std::string *dropped = nullptr) {
    std::vector<std::string> h, w, keep;
    split(have, h);
    split(want, w);
    auto removed = [&](const std::string &i) {
        for (const std::string &j : h)
            if (j.size() > 1 && j[0] == '-' && j.compare(1, std::string::npos, i) == 0) return true;
        return false;
    };
    for (const std::string &j : h)
        if (!dropped || j[0] != '-') keep.push_back(j);
    for (const std::string &i : w) {
        if (dropped && removed(i)) {
            *dropped += (dropped->empty() ? "" : ",") + i;
            continue;
        }
        bool there = false;
        for (const std::string &j : keep) there |= i == j;
        if (!there) keep.push_back(i);
    }
    std::string r;
    for (size_t i = 0; i < keep.size(); i++) r += (i ? "," : "") + keep[i];
    return r;
}

extern "C" size_t cg_env_list_merge(const char *have, const char *want, char *out, size_t cap) {
    return put(merge_list(have, want), out, cap);
}

// ---- applying

static const char *env_get(void *, const char *name) { return getenv(name); }
static int env_set(void *, const char *name, const char *value) { return plat_setenv(name, value); }

extern "C" int cg_preset_apply(const CgPreset *p, const CgEnvOps *ops, const char *data_dir, CgApplyReport *report) {
    CgApplyReport r = {};
    CgEnvOps def = {env_get, env_set, nullptr};
    if (!ops) ops = &def;
    const bool ps5 = p && p == cg_preset_ps5();
    for (int i = 0; p && i < cg_preset_count(p); i++) {
        const CgSwitch &s = *cg_preset_at(p, i);
        if (strcmp(s.layer, "driver") || !strcmp(s.value, "-")) continue;
        if (strstr(s.value, "${DATA}") && !data_dir) {
            cg_drv_log("driver: %s not set: its value needs the data folder", s.name);
            continue;
        }
        std::string want = expand(s.value, data_dir);
        const char *have = ops->get(ops->ctx, s.name);
        if (!have || !*have) {
            if (ops->set(ops->ctx, s.name, want.c_str())) r.set++;
            else r.failed++, cg_drv_log("driver: %s=%s could not be set", s.name, want.c_str());
            continue;
        }
        if (!strcmp(s.merge, "list")) {
            std::string dropped;
            std::string m = merge_list(have, want.c_str(), ps5 ? &dropped : nullptr);
            if (!dropped.empty() && cg_switch_hang(&s)) {
                r.hang_overridden++;
                cg_drv_log("driver: WARNING: %s drops the preset's %s, which keeps the GPU from hanging on the console "
                           "(gfx/driver/preset_ps5.txt)", s.name, dropped.c_str());
            }
            if (m == have) continue;
            std::string was = have;   // (have may point into the environment the set below changes)
            if (ops->set(ops->ctx, s.name, m.c_str())) {
                r.merged++;
                cg_drv_log("driver: %s=%s (the preset's %s added to %s)", s.name, m.c_str(), want.c_str(), was.c_str());
            } else {
                r.failed++;
            }
            continue;
        }
        if (want == have) continue;
        r.kept++;
        if (cg_switch_hang(&s)) {
            r.hang_overridden++;
            cg_drv_log("driver: WARNING: %s=%s overrides the preset's %s, which keeps the GPU from hanging on the console "
                       "(gfx/driver/preset_ps5.txt)", s.name, have, want.c_str());
        } else {
            cg_drv_log("driver: %s=%s kept (the preset's is %s)", s.name, have, want.c_str());
        }
    }
    if (report) *report = r;
    return r.hang_overridden;
}
