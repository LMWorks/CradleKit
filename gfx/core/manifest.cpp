// SPDX-License-Identifier: GPL-3.0-or-later
// The manifest (manifest.h): programs and draw states the core was asked for, recorded on every device for a prebuild
// on another. The file is appended to and never rewritten; what is in it already is read at the start so nothing is
// written twice. Programs are recorded by the build thread, draw states by the drawing thread (a hash lookup; a new
// one formats its line into a buffer that the present writes out, at most once a second).
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>

#include <algorithm>
#include <charconv>
#include <memory>
#include <unordered_map>
#include <unordered_set>

#include "manifest.h"
#include "platform.h"
#include "program.h"

namespace cg {

static const char kHeader[] = "cradlegfx-manifest 1";

std::string hex16(const uint8_t h[16]) {
    static const char d[] = "0123456789abcdef";
    std::string s(32, '0');
    for (int i = 0; i < 16; i++) s[2 * i] = d[h[i] >> 4], s[2 * i + 1] = d[h[i] & 15];
    return s;
}

static int hexdigit(char c) {
    return c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : c >= 'A' && c <= 'F' ? c - 'A' + 10 : -1;
}

int unhex16(const char *s, uint8_t h[16]) {
    for (int i = 0; i < 16; i++) {
        int a = hexdigit(s[2 * i]), b = a < 0 ? -1 : hexdigit(s[2 * i + 1]);
        if (b < 0) return 0;
        h[i] = (uint8_t)(a << 4 | b);
    }
    return hexdigit(s[32]) < 0;   // (exactly 32 digits)
}

// ---- the draw key's text

static void word(std::string &s, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
static void word(std::string &s, const char *fmt, ...) {
    char b[96];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(b, sizeof b, fmt, ap);
    va_end(ap);
    if (!s.empty()) s += ' ';
    s += b;
}

std::string drawkey_text(const DrawKey &k) {
    const PipeDesc &d = k.d;
    char b[64];
    std::string s;
#define add(...) word(s, __VA_ARGS__)
    add("p%x", k.prim);
    if (k.store_restart) add("R");
    add("s%x", d.samples);
    add("y%x", d.polygon);
    if (d.ncolor) {
        std::string c = "c";
        for (uint32_t i = 0; i < d.ncolor && i < CG_MAX_COLOR; i++) {
            snprintf(b, sizeof b, i ? ",%x" : "%x", d.color_fmt[i]);
            c += b;
        }
        if (!s.empty()) s += ' ';
        s += c;
    }
    if (d.depth_fmt) add("z%x", d.depth_fmt);
    for (int i = 0; i < CG_MAX_VERTEX; i++)
        if (d.attr_mask >> i & 1) add("a%x:%x.%x.%x", i, d.attr[i].format, d.attr[i].offset, d.attr[i].stream);
    for (int i = 0; i < CG_MAX_VERTEX; i++)
        if (d.stride[i] || d.divisor[i]) add("t%x:%x.%x", i, d.stride[i], d.divisor[i]);
    for (int i = 0; i < CG_MAX_COLOR; i++)
        if (d.blend_en >> i & 1)
            add("b%x:%x.%x.%x.%x.%x.%x", i, d.blend[i][0], d.blend[i][1], d.blend[i][2], d.blend[i][3], d.blend[i][4],
                d.blend[i][5]);
    if (d.chmask) add("m%x", d.chmask);
    if (d.a2c) add("A");
    if (d.depth_clamp) add("C");
#undef add
    return s;
}

// Hex numbers separated by sep into v (at most n); the count read, -1 when malformed
static int nums(const char *s, char sep, uint32_t *v, int n) {
    int k = 0;
    while (*s) {
        char *end;
        unsigned long x = strtoul(s, &end, 16);
        if (end == s || k == n) return -1;
        v[k++] = (uint32_t)x;
        s = end;
        if (*s == sep) s++;
        else if (*s) return -1;
    }
    return k;
}

int drawkey_parse(const char *text, DrawKey *k) {
    memset(k, 0, sizeof *k);
    PipeDesc &d = k->d;
    int have_prim = 0;
    std::string t(text);
    size_t at = 0;
    while (at < t.size()) {
        size_t sp = t.find(' ', at);
        if (sp == std::string::npos) sp = t.size();
        std::string w = t.substr(at, sp - at);
        at = sp + 1;
        if (w.empty()) continue;
        const char *r = w.c_str() + 1;
        uint32_t v[8];
        switch (w[0]) {
        case 'p': if (nums(r, ',', v, 1) != 1) return 0; k->prim = (uint8_t)v[0], have_prim = 1; break;
        case 'R': k->store_restart = 1; break;
        case 's': if (nums(r, ',', v, 1) != 1) return 0; d.samples = (uint8_t)v[0]; break;
        case 'y': if (nums(r, ',', v, 1) != 1) return 0; d.polygon = (uint8_t)v[0]; break;
        case 'c': {
            int n = nums(r, ',', v, CG_MAX_COLOR);
            if (n < 1) return 0;
            d.ncolor = (uint8_t)n;
            for (int i = 0; i < n; i++) d.color_fmt[i] = v[i];
            break;
        }
        case 'z': if (nums(r, ',', v, 1) != 1) return 0; d.depth_fmt = v[0]; break;
        case 'a': case 't': case 'b': {
            const char *colon = strchr(r, ':');
            uint32_t i[1];
            if (!colon || nums(std::string(r, colon).c_str(), ',', i, 1) != 1) return 0;
            int want = w[0] == 'a' ? 3 : w[0] == 't' ? 2 : 6;
            if (nums(colon + 1, '.', v, want) != want) return 0;
            if (w[0] == 'a') {
                if (i[0] >= CG_MAX_VERTEX) return 0;
                d.attr_mask |= 1u << i[0], d.attr[i[0]] = CgVattr{v[0], v[1], v[2]};
            } else if (w[0] == 't') {
                if (i[0] >= CG_MAX_VERTEX) return 0;
                d.stride[i[0]] = v[0], d.divisor[i[0]] = v[1];
            } else {
                if (i[0] >= CG_MAX_COLOR) return 0;
                d.blend_en |= 1u << i[0];
                memcpy(d.blend[i[0]], v, sizeof d.blend[i[0]]);
            }
            break;
        }
        case 'm': if (nums(r, ',', v, 1) != 1) return 0; d.chmask = v[0]; break;
        case 'A': d.a2c = 1; break;
        case 'C': d.depth_clamp = 1; break;
        default: return 0;
        }
    }
    return have_prim;
}

// ---- writing

using Times = std::unordered_map<std::string, uint64_t>;

struct Manifest {
    std::string dir, path;
    void (*log)(const char *);
    PlatMutex m;
    Times lines;   // in the file or pending
    std::unordered_set<uint64_t> seen;       // draw keys looked up (the drawing thread's fast path)
    std::string pending;
    uint64_t start_ns = plat_now_ns();
    uint64_t flushed_ns = 0, programs = 0, draws = 0;
};

static uint64_t fnv(const void *p, size_t n, uint64_t h = 0xcbf29ce484222325ull) {
    const uint8_t *b = (const uint8_t *)p;
    for (size_t i = 0; i < n; i++) h = (h ^ b[i]) * 0x100000001b3ull;
    return h;
}

static void mlog(Manifest *m, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
static void mlog(Manifest *m, const char *fmt, ...) {
    char b[512];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(b, sizeof b, fmt, ap);
    va_end(ap);
    if (m->log) m->log(b);
    else fprintf(stderr, "%s\n", b);
}

// Each line of a manifest's text (the header checked): fn(line); 0 when it is not one of this version
template <class F> static int each_line(const char *text, F fn) {
    const char *s = text;
    const char *nl = strchr(s, '\n');
    std::string first(s, nl ? (size_t)(nl - s) : strlen(s));
    if (!first.empty() && first.back() == '\r') first.pop_back();
    if (first != kHeader) return 0;
    s = nl ? nl + 1 : s + strlen(s);
    while (*s) {
        nl = strchr(s, '\n');
        std::string line(s, nl ? (size_t)(nl - s) : strlen(s));
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.compare(0, 10, "#first-ms ") == 0) {
            uint64_t ms;
            const char *end = line.data() + line.size();
            auto r = std::from_chars(line.data() + 10, end, ms);
            if (r.ec == std::errc{} && r.ptr < end && *r.ptr == ' ')
                fn(line.substr(r.ptr + 1 - line.data()), ms);
        } else if (!line.empty() && line[0] != '#') fn(line, UINT64_MAX);
        s = nl ? nl + 1 : s + strlen(s);
    }
    return 1;
}

// Append the version-1 line once. Earlier observations only append a comment.
static bool remember(Times &times, const std::string &line, uint64_t ms, std::string *pending = nullptr) {
    auto entry = times.emplace(line, UINT64_MAX);
    if (entry.second && pending) *pending += line + "\n";
    if (ms < entry.first->second) {
        entry.first->second = ms;
        if (pending) *pending += "#first-ms " + std::to_string(ms) + " " + line + "\n";
    }
    return entry.second;
}

uint64_t manifest_elapsed_ms(const Manifest *m) { return (plat_now_ns() - m->start_ns) / 1000000; }

Manifest *manifest_open(const char *cache_dir, void (*log)(const char *line)) {
    if (!cache_dir || !*cache_dir) return nullptr;
    Manifest *m = new Manifest;
    m->dir = cache_dir, m->path = m->dir + "/manifest.txt", m->log = log;
    plat_mutex_init(&m->m);
    plat_file_mkdir_p((m->dir + "/stages").c_str());
    uint64_t n = 0;
    if (uint8_t *t = plat_file_read(m->path.c_str(), &n)) {
        int ok = each_line((const char *)t, [&](const std::string &line, uint64_t ms) {
            if (!remember(m->lines, line, ms) || line.empty()) return;
            m->programs += line[0] == 'P', m->draws += line[0] == 'D';
        });
        free(t);
        if (!ok) {   // (another version, or not a manifest: kept aside, a new one begun)
            std::string old = m->path + ".old";
            plat_file_replace(m->path.c_str(), old.c_str());
            m->lines.clear(), m->programs = m->draws = 0;
            mlog(m, "core: manifest: %s was not a manifest of this version (moved to %s)", m->path.c_str(), old.c_str());
        }
    }
    if (!plat_file_exists(m->path.c_str())) {
        std::string h = std::string(kHeader) + "\n";
        plat_file_write(m->path.c_str(), h.data(), h.size());
    }
    m->flushed_ns = plat_now_ns();
    mlog(m, "core: manifest %s: %llu programs, %llu draw states", m->path.c_str(), (unsigned long long)m->programs,
         (unsigned long long)m->draws);
    return m;
}

void manifest_flush(Manifest *m, int now) {
    if (!m) return;
    plat_mutex_lock(&m->m);
    uint64_t t = plat_now_ns();
    if (m->pending.empty() || (!now && t - m->flushed_ns < 1000000000ull)) {
        plat_mutex_unlock(&m->m);
        return;
    }
    std::string out;
    out.swap(m->pending);
    m->flushed_ns = t;
    plat_mutex_unlock(&m->m);
    if (FILE *f = fopen(m->path.c_str(), "ab")) fwrite(out.data(), 1, out.size(), f), fclose(f);
}

void manifest_close(Manifest *m) {
    if (!m) return;
    manifest_flush(m, 1);
    delete m;
}

uint64_t manifest_counts(Manifest *m, uint64_t *draws) {
    plat_mutex_lock(&m->m);
    uint64_t p = m->programs;
    if (draws) *draws = m->draws;
    plat_mutex_unlock(&m->m);
    return p;
}

static std::string stage_path(const std::string &dir, const uint8_t h[16]) { return dir + "/stages/" + hex16(h) + ".bin"; }

static const char *read_stage(const std::string &path, const uint8_t hash[16], StageBin &stage) {
    uint64_t n = 0;
    std::unique_ptr<uint8_t, decltype(&free)> bytes(plat_file_read(path.c_str(), &n), free);
    if (!bytes) return "cannot read stage";
    const uint8_t *b = bytes.get();
    uint32_t hdr[3];
    if (n < 32 || memcmp(b, "CGSTAGE1", 8)) return "invalid stage header";
    memcpy(hdr, b + 8, sizeof hdr);
    if (hdr[0] >= CG_PROG_SLOTS || 32ull + hdr[1] + hdr[2] != n) return "invalid stage slot or size";
    stage.stage = hdr[0];
    stage.control.assign(b + 32, b + 32 + hdr[1]);
    stage.code.assign(b + 32 + hdr[1], b + n);
    return stage_record_matches(stage, hash) ? nullptr : "stage bytes do not match key";
}

static bool write_stage(const std::string &path, const uint8_t hash[16], const StageBin &stage, void (*log)(const char *)) {
    const auto report = [&](const char *why) {
        const std::string line = "core: manifest: " + std::string(why) + " (" + path + ")";
        if (log) log(line.c_str());
        else fprintf(stderr, "%s\n", line.c_str());
    };
    if (!stage_record_matches(stage, hash)) {
        report("refusing to write stage bytes that do not match key");
        return false;
    }
    if (plat_file_exists(path.c_str())) {
        StageBin existing;
        const char *why = read_stage(path, hash, existing);
        if (!why && existing.stage == stage.stage) return true;
        report(why ? why : "stage slot does not match");
        if (!why) return false;
    }
    std::vector<uint8_t> f(32);
    const uint32_t hdr[] = {stage.stage, (uint32_t)stage.control.size(), (uint32_t)stage.code.size()};
    memcpy(f.data(), "CGSTAGE1", 8);
    memcpy(f.data() + 8, hdr, sizeof hdr);
    f.insert(f.end(), stage.control.begin(), stage.control.end());
    f.insert(f.end(), stage.code.begin(), stage.code.end());
    if (plat_file_write_cache(path.c_str(), f.data(), f.size())) return true;
    report("could not write stage");
    return false;
}

bool manifest_store_stages(const char *dir, const Program *p, void (*log)(const char *)) {
    if (!dir || !*dir) return false;
    for (int s = 0; s < CG_PROG_SLOTS; s++)
        if (p->st[s].present && !write_stage(stage_path(dir, p->stage_hash[s]), p->stage_hash[s], p->st[s], log))
            return false;
    return true;
}

std::string manifest_program_text(const Program *p) {
    std::string line = "P " + hex16(p->hash) + (p->depth_zero ? " 1" : " 0");
    for (int s = 0; s < CG_PROG_SLOTS; s++)
        if (p->st[s].present) line += " " + std::to_string(s) + ":" + hex16(p->stage_hash[s]);
    return line;
}

bool manifest_program(Manifest *m, const Program *p, uint64_t first_ms) {
    if (!m || !manifest_store_stages(m->dir.c_str(), p, m->log)) return false;
    std::string line = manifest_program_text(p);
    plat_mutex_lock(&m->m);
    m->programs += remember(m->lines, line, first_ms, &m->pending);
    plat_mutex_unlock(&m->m);
    return true;
}

static void record_draw(Manifest *m, const uint8_t program[16], const DrawKey &k, uint64_t ms) {
    std::string line = "D " + hex16(program) + " " + drawkey_text(k);
    m->draws += remember(m->lines, line, ms, &m->pending);
}

void manifest_import_draw(Manifest *m, const uint8_t program[16], const DrawKey &k, uint64_t ms) {
    if (!m) return;
    plat_mutex_lock(&m->m);
    record_draw(m, program, k, ms);
    plat_mutex_unlock(&m->m);
}

void manifest_draw(Manifest *m, const uint8_t program[16], const DrawKey &k) {
    if (!m) return;
    uint64_t h = fnv(&k, sizeof k, fnv(program, 16));
    plat_mutex_lock(&m->m);
    if (m->seen.insert(h).second) record_draw(m, program, k, manifest_elapsed_ms(m));
    plat_mutex_unlock(&m->m);
}

// ---- reading

// One line of each kind; 0 when malformed
static int parse_program(const std::string &line, ManifestProgram *p) {
    memset(p, 0, sizeof *p);
    if (line.size() < 37 || line[0] != 'P' || line[1] != ' ' || !unhex16(line.c_str() + 2, p->hash) || line[34] != ' ')
        return 0;
    const char *s = line.c_str() + 35;
    if (*s != '0' && *s != '1') return 0;
    p->depth_zero = *s++ == '1';
    while (*s == ' ') {
        int st = s[1] - '0';
        if (st < 0 || st >= CG_PROG_SLOTS || s[2] != ':' || !unhex16(s + 3, p->stage_hash[st])) return 0;
        p->present |= (uint16_t)(1u << st), s += 3 + 32;
    }
    return !*s && p->present;
}
static int parse_draw(const std::string &line, ManifestDraw *d) {
    return line.size() > 35 && line[0] == 'D' && line[1] == ' ' && unhex16(line.c_str() + 2, d->program) &&
           line[34] == ' ' && drawkey_parse(line.c_str() + 35, &d->k);
}

int manifest_read(const char *path, ManifestData *out) {
    uint64_t n = 0;
    uint8_t *t = plat_file_read(path, &n);
    if (!t) return -1;
    std::unordered_map<std::string, ManifestItem> seen;
    int ok = each_line((const char *)t, [&](const std::string &line, uint64_t ms) {
        auto found = seen.find(line);
        if (found != seen.end()) {
            const auto &i = found->second;
            uint64_t &first = i.draw ? out->draws[i.index].first_ms : out->programs[i.index].first_ms;
            first = std::min(first, ms);
            return;
        }
        ManifestProgram p;
        ManifestDraw d;
        if (parse_program(line, &p)) {
            seen.emplace(line, ManifestItem{ms, out->programs.size(), false});
            p.first_ms = ms;
            out->programs.push_back(p);
        } else if (parse_draw(line, &d)) {
            seen.emplace(line, ManifestItem{ms, out->draws.size(), true});
            d.first_ms = ms;
            out->draws.push_back(d);
        } else out->malformed++;
    });
    free(t);
    return ok;
}

std::vector<ManifestItem> manifest_plan(const ManifestData &data, bool opening, uint64_t until_ms) {
    std::vector<ManifestItem> items;
    auto add = [&](uint64_t ms, size_t i, bool draw) {
        if (!opening || ms < until_ms) items.push_back({ms, i, draw});
    };
    for (size_t i = 0; i < data.programs.size(); i++) add(data.programs[i].first_ms, i, false);
    for (size_t i = 0; i < data.draws.size(); i++) add(data.draws[i].first_ms, i, true);
    if (opening) std::stable_sort(items.begin(), items.end(), [](const ManifestItem &a, const ManifestItem &b) {
        return a.first_ms < b.first_ms;
    });
    return items;
}

static std::string dir_of(const char *path) {
    std::string s(path);
    size_t sl = s.find_last_of("/\\");
    return sl == std::string::npos ? "." : s.substr(0, sl);
}

int manifest_stage_load(const char *manifest_path, const uint8_t hash[16], uint32_t *stage, std::vector<uint8_t> *control,
                        std::vector<uint8_t> *code, const char **why) {
    const std::string path = stage_path(dir_of(manifest_path), hash);
    StageBin bin;
    if (const char *error = read_stage(path, hash, bin)) {
        if (why) *why = error;
        else fprintf(stderr, "core: manifest: %s (%s)\n", error, path.c_str());
        return 0;
    }
    *stage = bin.stage;
    *control = std::move(bin.control);
    *code = std::move(bin.code);
    return 1;
}

enum class StageCopy { ok, rejected, write_failed };

static StageCopy copy_program_stages(const std::string &from, const std::string &to, const ManifestProgram &mp,
                                     const std::unordered_set<std::string> &excluded) {
    StageBin stages[CG_PROG_SLOTS];
    for (int s = 0; s < CG_PROG_SLOTS; ++s) {
        if (!(mp.present >> s & 1)) continue;
        const auto *hash = mp.stage_hash[s];
        if (excluded.count(hex16(hash))) {
            fprintf(stderr, "core: manifest: excluded stage %s in program %s\n", hex16(hash).c_str(), hex16(mp.hash).c_str());
            return StageCopy::rejected;
        }
        const std::string source = stage_path(from, hash);
        const char *why = read_stage(source, hash, stages[s]);
        if (why || stages[s].stage != (uint32_t)s) {
            fprintf(stderr, "core: manifest: %s (%s)\n", why ? why : "stage slot does not match", source.c_str());
            return StageCopy::rejected;
        }
    }
    for (int s = 0; s < CG_PROG_SLOTS; ++s) {
        if (!(mp.present >> s & 1)) continue;
        const auto *hash = mp.stage_hash[s];
        if (!write_stage(stage_path(to, hash), hash, stages[s], nullptr)) return StageCopy::write_failed;
    }
    return StageCopy::ok;
}

bool manifest_sanitize(const char *path, const char *out_dir, const std::vector<std::string> &excluded,
                       size_t &programs, size_t &draws, std::string &why) {
    const std::string dest(out_dir), output = dest + "/manifest.txt";
    if (plat_file_exists(output.c_str())) {
        why = output + " already exists";
        return false;
    }
    ManifestData data;
    if (manifest_read(path, &data) != 1) {
        why = std::string(path) + " is not a readable manifest of this version";
        return false;
    }
    plat_file_mkdir_p((dest + "/stages").c_str());
    const std::string source = dir_of(path);
    const std::unordered_set<std::string> denied(excluded.begin(), excluded.end());
    std::unordered_set<std::string> kept;
    Times lines;
    std::string text = std::string(kHeader) + "\n";
    for (const auto &p : data.programs) {
        const auto copied = copy_program_stages(source, dest, p, denied);
        if (copied == StageCopy::rejected) continue;
        if (copied == StageCopy::write_failed) {
            why = "cannot write stages in " + dest;
            return false;
        }
        std::string program = hex16(p.hash);
        kept.insert(program);
        std::string line = "P " + program + (p.depth_zero ? " 1" : " 0");
        for (int s = 0; s < CG_PROG_SLOTS; ++s)
            if (p.present >> s & 1) line += " " + std::to_string(s) + ":" + hex16(p.stage_hash[s]);
        remember(lines, line, p.first_ms, &text);
    }
    for (const auto &d : data.draws) {
        const std::string program = hex16(d.program);
        if (!kept.count(program)) continue;
        remember(lines, "D " + program + " " + drawkey_text(d.k), d.first_ms, &text);
        ++draws;
    }
    programs = kept.size();
    if (plat_file_write_cache(output.c_str(), text.data(), text.size())) return true;
    why = "cannot write " + output;
    return false;
}

long manifest_merge(const char *out_dir, const char *const *in, int n, std::string *why) {
    std::string od(out_dir), op = od + "/manifest.txt";
    plat_file_mkdir_p((od + "/stages").c_str());
    Times have;
    uint64_t sz = 0;
    if (uint8_t *t = plat_file_read(op.c_str(), &sz)) {
        int ok = each_line((const char *)t, [&](const std::string &line, uint64_t ms) { remember(have, line, ms); });
        free(t);
        if (!ok) {
            if (why) *why = op + " is not a manifest of this version";
            return -1;
        }
    } else {
        std::string h = std::string(kHeader) + "\n";
        if (!plat_file_write(op.c_str(), h.data(), h.size())) {
            if (why) *why = "cannot write " + op;
            return -1;
        }
    }
    std::string add;
    long added = 0, rejected = 0;
    for (int i = 0; i < n; i++) {
        uint8_t *t = plat_file_read(in[i], &sz);
        if (!t) {
            if (why) *why += std::string(*why->c_str() ? "; " : "") + in[i] + ": not readable";
            continue;
        }
        std::string src = dir_of(in[i]);
        int ok = each_line((const char *)t, [&](const std::string &line, uint64_t ms) {
            ManifestProgram mp;
            ManifestDraw md;
            if (!parse_program(line, &mp) && !parse_draw(line, &md)) return;   // (malformed: not carried over)
            if (line[0] == 'P' && copy_program_stages(src, od, mp, {}) != StageCopy::ok) {
                ++rejected;
                return;
            }
            added += remember(have, line, ms, &add);
        });
        free(t);
        if (!ok && why) *why += std::string(*why->c_str() ? "; " : "") + in[i] + ": not a manifest of this version";
    }
    if (!add.empty()) {
        FILE *f = fopen(op.c_str(), "ab");
        if (!f || fwrite(add.data(), 1, add.size(), f) != add.size()) {
            if (f) fclose(f);
            if (why) *why = "cannot append to " + op;
            return -1;
        }
        fclose(f);
    }
    if (why && rejected) *why += (why->empty() ? "" : "; ") + std::to_string(rejected) + " programs rejected";
    return added;
}

}   // namespace cg
