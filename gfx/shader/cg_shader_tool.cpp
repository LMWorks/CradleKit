// SPDX-License-Identifier: GPL-3.0-or-later
// cg_shader_tool_main: translates stages from seed packs and folders and reports each one (gfx/shader/README.md).
//
//   x_shader_tool [options] <input>...
//     <input>        a DKB seed pack ("DKBN2SD2", tools/dkb_shader_census.py), a Grapnel seed ("HKSEED01",
//                    nx2/shader_census.py), a folder of <name>.ctl + <name>.code (Orbitals' iostore.py / runtime dumps)
//                    or of <name>.bin (control section then code area: Grapnel's RX_VK_DUMP_STAGES)
//     --jobs N       translating threads (default: the machine's)
//     --validate P   run the SPIR-V validator P (spirv-val) on every translated stage (Vulkan 1.3 rules)
//     --out DIR      where the SPIR-V goes for validation (default: a folder under $TMPDIR); deleted after unless --keep
//     --keep         keep the .spv files
//     --tsv FILE     one line per stage: fnv key, stage, status, microseconds, validation, reason
//     --limit N      the first N stages of each input
//     --stack MIB    the translating threads' stack (default 32; shader.h says how much a translation needs)
//     --stage S      only NVN stage S (0 vertex, 1 fragment, 2 geometry, 3/4 tessellation, 5 compute, 6 task, 7 mesh)
//     --host H       the host to translate for: "default" (a desktop GPU: 16-bit floats and integers, cooperative
//                    matrices, 64 lanes, compute pinned to 32), "nocoopmat" (the same without cooperative matrices:
//                    HMMA is then computed per lane) or "zero" (nothing optional); "default" and "nocoopmat"
//                    have a fused Fma (CgShaderHost.fused_fma)
//     --rounding R   "exact" (the default), "split" (exact, a product's error by Dekker's split: fused_fma 0) or "host"
//                    (directed roundings to nearest: CgShaderHost.host_rounding)
//     --grapnel      install Grapnel's OoT hooks (scene tone map on)
//     --geometry-emulation
//                    a host without geometry stages (CgShaderHost.no_geometry_stages): each geometry stage translates
//                    as its compute program ("gs") and again as the vertex stage that draws its output ("gs-draw"), each
//                    vertex stage again with its outputs stored for the emulation ("vs-store")
//     --vertex-pulling
//                    each vertex stage again reading its attributes from storage buffers ("vs-pull")
//     --no-pools     one descriptor in set 0 per texture handle (CgShaderHost.texture_pools 0) instead of the
//                    descriptor pools the graphics core binds (the default)
// Every stage is translated once (by key) and counted once: ok, header-only, or failed with its status and reason.
// A stage whose code area ends before the program does is "truncated", never ok.
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#if !defined(_WIN32)
#include <dirent.h>
#include <pthread.h>
#include <sys/stat.h>
#include <unistd.h>
#else
#include <direct.h>
#include <windows.h>
#endif

#include "cg_shader_int.h"

namespace {

struct Stage {
    size_t input = 0;
    std::string name;
    const uint8_t* control = nullptr;
    const uint8_t* code = nullptr;
    uint32_t code_size = 0, control_size = 0;
    CgShaderStageInfo info{};
    int variant = 0;   // (1 a vertex stage's store form, 2 a geometry stage's draw form, 3 a vertex stage pulling)
    // results
    CgShaderStatus status = CG_SHADER_INVALID;
    std::string reason, val;
    uint64_t fnv = 0, ns = 0;
    uint32_t questions = 0, words = 0;
};

struct Input {
    std::string path;
    std::vector<uint8_t> blob;                 // a seed pack, whole
    std::vector<std::vector<uint8_t>> files;   // a folder's stages, each control + code
    size_t first = 0, count = 0, programs = 0;
};

bool read_file(const std::string& path, std::vector<uint8_t>& out) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) return false;
    fseek(f, 0, SEEK_END);
    const long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    out.resize(n > 0 ? static_cast<size_t>(n) : 0);
    const bool ok = n >= 0 && fread(out.data(), 1, out.size(), f) == out.size();
    fclose(f);
    return ok;
}

bool is_dir(const std::string& p) {
#if defined(_WIN32)
    const DWORD a = GetFileAttributesA(p.c_str());
    return a != INVALID_FILE_ATTRIBUTES && (a & FILE_ATTRIBUTE_DIRECTORY);
#else
    struct stat s;
    return stat(p.c_str(), &s) == 0 && S_ISDIR(s.st_mode);
#endif
}

std::vector<std::string> list_dir(const std::string& p) {
    std::vector<std::string> out;
#if defined(_WIN32)
    WIN32_FIND_DATAA d;
    HANDLE h = FindFirstFileA((p + "\\*").c_str(), &d);
    if (h == INVALID_HANDLE_VALUE) return out;
    do out.push_back(d.cFileName);
    while (FindNextFileA(h, &d));
    FindClose(h);
#else
    if (DIR* d = opendir(p.c_str())) {
        while (dirent* e = readdir(d)) out.push_back(e->d_name);
        closedir(d);
    }
#endif
    std::sort(out.begin(), out.end());
    return out;
}

uint32_t u32_at(const std::vector<uint8_t>& b, size_t at) {
    uint32_t v = 0;
    if (at + 4 <= b.size()) std::memcpy(&v, b.data() + at, 4);
    return v;
}

bool nvn2_control(const uint8_t* ctl) {
    uint32_t v;
    std::memcpy(&v, ctl + 4, 4);
    return v == 0xc9;
}
// (NVN 1 stages have no number in the control section: the translator reads it from the code; -1 none)
int stage_of(const Stage& s) {
    CgShaderCode c{s.control, s.code, s.code_size, s.control_size};
    return cg_shader_stage(&c);
}
bool control_header_only(const uint8_t* ctl, uint32_t csize) {
    if (!ctl || csize < 0x58 || !nvn2_control(ctl)) return false;
    uint32_t len;
    uint16_t st;
    std::memcpy(&len, ctl + 0x38, 4), std::memcpy(&st, ctl + 0x56, 2);
    return st != CG_SHADER_COMPUTE && len <= CG_SHADER_HEADER_SIZE + 16;
}

// Stages of a seed pack or folder, appended to `stages`; false with a message when the input is not one
bool load(Input& in, std::vector<Stage>& stages, size_t index, std::string& err) {
    in.first = stages.size();
    const auto add = [&](const uint8_t* ctl, uint32_t csize, const uint8_t* code, uint32_t bytes, std::string name) {
        if (csize < 0xc0) return;
        Stage s;
        s.input = index, s.name = std::move(name), s.control = ctl, s.code = code, s.code_size = bytes;
        // (NVN 2: at most its control section's size; NVN 1: 0, its own length (CgShaderCode.control_size), or the
        // bytes there are when they are fewer: the translator refuses a section too short)
        if (nvn2_control(ctl)) {
            s.control_size = std::min<uint32_t>(csize, cg_shader_nvn2_control_size(ctl));
        } else {
            uint32_t own;
            std::memcpy(&own, ctl + 0x20, 4);
            if (own < 0x760 || own > CG_SHADER_NVN1_CONTROL_SIZE) own = CG_SHADER_NVN1_CONTROL_SIZE;
            s.control_size = csize < own ? csize : 0;
        }
        stages.push_back(s);
    };
    if (is_dir(in.path)) {
        // (a moved std::vector keeps its buffer: the stages point into in.files as it grows)
        const std::vector<std::string> names = list_dir(in.path);
        const std::set<std::string> have(names.begin(), names.end());
        for (const std::string& n : names) {
            std::vector<uint8_t> a, b;
            size_t csize = 0;
            if (n.size() > 4 && n.compare(n.size() - 4, 4, ".ctl") == 0) {
                const std::string base = n.substr(0, n.size() - 4);
                if (!have.count(base + ".code") || !read_file(in.path + "/" + n, a) || !read_file(in.path + "/" + base + ".code", b))
                    continue;
                csize = a.size();   // (a .ctl may be longer than an NVN 2 control section)
                a.insert(a.end(), b.begin(), b.end());
            } else if (n.size() > 4 && n.compare(n.size() - 4, 4, ".bin") == 0) {
                if (!read_file(in.path + "/" + n, a)) continue;
                csize = CG_SHADER_CONTROL_SIZE;
            } else {
                continue;
            }
            if (a.size() < CG_SHADER_CONTROL_SIZE || csize > a.size()) continue;
            in.files.push_back(std::move(a));
            const std::vector<uint8_t>& f = in.files.back();
            add(f.data(), static_cast<uint32_t>(csize), f.data() + csize, static_cast<uint32_t>(f.size() - csize), n);
        }
        in.count = stages.size() - in.first;
        return true;
    }
    if (!read_file(in.path, in.blob)) return err = "cannot read " + in.path, false;
    const std::vector<uint8_t>& b = in.blob;
    if (b.size() >= 12 && !memcmp(b.data(), "DKBN2SD2", 8)) {
        // "DKBN2SD2", u32 count; per stage u32 stage, u32 control size, u32 code size, control, code (each padded to
        // 4 bytes); u32 pairs, then per pair u32 geometry, vertex, pixel
        const uint32_t n = u32_at(b, 8);
        size_t at = 12;
        for (uint32_t i = 0; i < n; i++) {
            if (at + 12 > b.size()) return err = "DKB seed cut short", false;
            const uint32_t csize = u32_at(b, at + 4), bytes = u32_at(b, at + 8);
            const size_t ctl = at + 12, code = ctl + ((size_t{csize} + 3) & ~size_t{3});
            if (code + bytes > b.size()) return err = "DKB seed cut short", false;
            add(b.data() + ctl, csize, b.data() + code, bytes, "");
            at = code + ((size_t{bytes} + 3) & ~size_t{3});
        }
        in.count = stages.size() - in.first;
        return true;
    }
    if (b.size() >= 16 && !memcmp(b.data(), "HKSEED01", 8)) {
        // "HKSEED01", u32 programs, u32 stages; per stage u64 key, u32 stage, u32 control bytes, u32 code bytes,
        // control, code; then per program u32 count and that many stage indices
        const uint32_t nprog = u32_at(b, 8), nst = u32_at(b, 12);
        size_t at = 16;
        for (uint32_t i = 0; i < nst; i++) {
            if (at + 20 > b.size()) return err = "Grapnel seed cut short", false;
            const uint32_t csize = u32_at(b, at + 12), bytes = u32_at(b, at + 16);
            if (at + 20 + csize + bytes > b.size()) return err = "Grapnel seed cut short", false;
            add(b.data() + at + 20, csize, b.data() + at + 20 + csize, bytes, "");
            at += 20 + size_t{csize} + bytes;
        }
        in.count = stages.size() - in.first;
        // (task / mesh pairs and their header-only stage: the programs say which go together)
        for (uint32_t p = 0; p < nprog && at + 4 <= b.size(); p++) {
            const uint32_t n = u32_at(b, at);
            if (n > (b.size() - at - 4) / 4) break;
            std::vector<uint32_t> idx(n);
            std::memcpy(idx.data(), b.data() + at + 4, size_t{n} * 4);
            at += 4 + size_t{n} * 4;
            Stage *task = nullptr, *mesh = nullptr, *prim = nullptr;
            for (uint32_t k : idx) {
                if (k >= in.count) continue;
                Stage& s = stages[in.first + k];
                const uint16_t st = stage_of(s);
                if (st == CG_SHADER_TASK) task = &s;
                else if (st == CG_SHADER_MESH) mesh = &s;
                else if (control_header_only(s.control, s.control_size)) prim = &s;
            }
            if (mesh) {
                if (task && !mesh->info.task_control) mesh->info.task_control = task->control;
                if (prim && prim->code_size >= CG_SHADER_HEADER_SIZE && !mesh->info.primitive_header)
                    mesh->info.primitive_header = prim->code;
                if (task && !task->info.mesh_control) task->info.mesh_control = mesh->control;
            }
            in.programs++;
        }
        return true;
    }
    return err = in.path + ": not a seed pack or a folder of stages", false;
}

std::string normalise(const std::string& why) {
    // (numbers out, so that one cause is one group)
    std::string out;
    for (size_t i = 0; i < why.size();) {
        if (why[i] == '0' && i + 1 < why.size() && why[i + 1] == 'x') {
            i += 2;
            while (i < why.size() && isxdigit(static_cast<unsigned char>(why[i]))) i++;
            out += '#';
        } else if (isdigit(static_cast<unsigned char>(why[i]))) {
            while (i < why.size() && isalnum(static_cast<unsigned char>(why[i]))) i++;
            out += '#';
        } else {
            out += why[i++];
        }
    }
    return out;
}

std::string validate(const std::string& tool, const std::string& path) {
#if defined(__PROSPERO__)
    (void)tool, (void)path;
    return "";
#else
    const std::string cmd = "\"" + tool + "\" --target-env vulkan1.3 --uniform-buffer-standard-layout \"" + path + "\" 2>&1";
#if defined(_WIN32)
    FILE* p = _popen(cmd.c_str(), "r");
#else
    FILE* p = popen(cmd.c_str(), "r");
#endif
    if (!p) return "validator did not start";
    std::string out;
    char line[512];
    while (fgets(line, sizeof line, p))
        if (out.empty()) out = line;
#if defined(_WIN32)
    const int rc = _pclose(p);
#else
    const int rc = pclose(p);
#endif
    if (rc == 0) return "";
    while (!out.empty() && (out.back() == '\n' || out.back() == '\r')) out.pop_back();
    return out.empty() ? "invalid" : out;
#endif
}

void usage() {
    fprintf(stderr, "usage: x_shader_tool [--jobs N] [--validate spirv-val] [--out DIR] [--keep] [--tsv FILE] [--limit N] "
                    "[--stage S] [--stack MIB] [--host default|nocoopmat|zero] [--rounding exact|split|host] [--grapnel] <seed pack or folder>...\n");
}

} // namespace

extern "C" int cg_shader_tool_main(int argc, char** argv) {
    unsigned jobs = std::max(1u, std::thread::hardware_concurrency());
    std::string validator, out_dir, tsv, host_name = "default", rounding = "exact";
    bool keep = false, grapnel = false, emulation = false, pulling = false, pools = true;
    long limit = -1, only_stage = -1;
    size_t stack_mib = 32;
    std::vector<Input> inputs;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        const bool more = i + 1 < argc;
        if (a == "--jobs" && more) jobs = static_cast<unsigned>(std::max(1, atoi(argv[++i])));
        else if (a == "--validate" && more) validator = argv[++i];
        else if (a == "--out" && more) out_dir = argv[++i];
        else if (a == "--keep") keep = true;
        else if (a == "--tsv" && more) tsv = argv[++i];
        else if (a == "--limit" && more) limit = atol(argv[++i]);
        else if (a == "--stack" && more) stack_mib = static_cast<size_t>(std::max(1, atoi(argv[++i])));
        else if (a == "--stage" && more) only_stage = atol(argv[++i]);
        else if (a == "--host" && more) host_name = argv[++i];
        else if (a == "--rounding" && more) rounding = argv[++i];
        else if (a == "--grapnel") grapnel = true;
        else if (a == "--geometry-emulation") emulation = true;
        else if (a == "--vertex-pulling") pulling = true;
        else if (a == "--no-pools") pools = false;
        else if (!a.empty() && a[0] == '-') return usage(), 2;
        else inputs.push_back(Input{a});
    }
    if (inputs.empty()) return usage(), 2;
    CgShaderHost host{};
    if (host_name == "default" || host_name == "nocoopmat") {
        host.subgroup_size = 64;
        host.pinned_stages = 1u << CG_SHADER_COMPUTE;
        host.float16 = host.int8 = host.int16 = host.float64 = 1;
        host.float32_atomic_add = 1;
        host.storage_image_nonuniform = host.uniform_texel_nonuniform = host.storage_texel_nonuniform = 1;
        host.handle_tables = 1;
        host.storage_alignment = 16;
        host.cooperative_matrix = host_name == "default";
        host.fused_fma = 1;
    } else if (host_name != "zero") {
        return usage(), 2;
    }
    if (rounding != "exact" && rounding != "split" && rounding != "host") return usage(), 2;
    host.host_rounding = rounding == "host";
    if (rounding == "split") host.fused_fma = 0;
    host.no_geometry_stages = emulation;
    host.texture_pools = pools;
    cg_shader_set_host(&host);
    if (grapnel) cg_shader_set_hooks(cg_shader_hooks_grapnel(1, nullptr));

    std::vector<Stage> stages;
    for (size_t i = 0; i < inputs.size(); i++) {
        std::string err;
        if (!load(inputs[i], stages, i, err)) {
            fprintf(stderr, "x_shader_tool: %s\n", err.c_str());
            return 1;
        }
    }
    // (each stage once: the first of its key; --stage and --limit)
    std::vector<size_t> work;
    {
        std::set<std::vector<uint8_t>> seen;
        std::vector<long> per_input(inputs.size(), 0);
        for (size_t i = 0; i < stages.size(); i++) {
            Stage& s = stages[i];
            if (only_stage >= 0 && stage_of(s) != only_stage) continue;
            if (limit >= 0 && per_input[s.input] >= limit) continue;
            CgShaderCode c{s.control, s.code, s.code_size, s.control_size};
            uint8_t key[32];
            std::vector<uint8_t> k;
            if (cg_shader_key(&c, key)) k.assign(key, key + 32);
            else k.assign(s.control, s.control + 0xc0), k.push_back(static_cast<uint8_t>(i)), k.push_back(static_cast<uint8_t>(i >> 8)),
                k.push_back(static_cast<uint8_t>(i >> 16)), k.push_back(static_cast<uint8_t>(i >> 24));
            if (!seen.insert(k).second) continue;
            per_input[s.input]++;
            work.push_back(i);
        }
        // (the emulation's other forms, after every stage's own)
        const size_t own = work.size();
        for (size_t w = 0; emulation && w < own; w++) {
            const int st = stage_of(stages[work[w]]);
            if (st != CG_SHADER_VERTEX && st != CG_SHADER_GEOMETRY) continue;
            Stage copy = stages[work[w]];
            copy.variant = st == CG_SHADER_VERTEX ? 1 : 2;
            copy.info.geometry_emulation = static_cast<uint8_t>(copy.variant);
            stages.push_back(copy);
            work.push_back(stages.size() - 1);
        }
        for (size_t w = 0; pulling && w < own; w++) {
            if (stage_of(stages[work[w]]) != CG_SHADER_VERTEX) continue;
            Stage copy = stages[work[w]];
            copy.variant = 3, copy.info.vertex_pulling = 1;
            stages.push_back(copy);
            work.push_back(stages.size() - 1);
        }
    }
    if (!validator.empty() && out_dir.empty()) {
        const char* t = getenv("TMPDIR");
        out_dir = std::string(t && *t ? t : "/tmp") + "/cg_shader_tool." + std::to_string(static_cast<long>(
#if defined(_WIN32)
                                                                                      GetCurrentProcessId()
#else
                                                                                      getpid()
#endif
                                                                                      ));
    }
    if (!out_dir.empty()) {
#if defined(_WIN32)
        _mkdir(out_dir.c_str());
#else
        mkdir(out_dir.c_str(), 0755);
#endif
    }
    std::atomic<size_t> next{0}, finished{0};
    const auto t0 = std::chrono::steady_clock::now();
    const auto worker = [&] {
        for (;;) {
            const size_t w = next++;
            if (w >= work.size()) return;
            Stage& s = stages[work[w]];
            CgShaderCode c{s.control, s.code, s.code_size, s.control_size};
            CgShaderResult* r = nullptr;
            static const bool trace = getenv("CG_SHADER_TOOL_TRACE") != nullptr;   // (each stage's index as it starts)
            if (trace) fprintf(stderr, "x_shader_tool: start %zu\n", w);
            s.status = cg_shader_translate(&c, &s.info, nullptr, 0, &r);
            s.reason = cg_shader_reason(r);
            s.ns = cg_shader_time_ns(r);
            if (const CgShaderReflection* rf = cg_shader_reflection(r)) s.fnv = rf->fnv_key, s.questions = rf->question_count;
            size_t words = 0;
            const uint32_t* spv = cg_shader_spirv(r, &words);
            s.words = static_cast<uint32_t>(words);
            if (spv && !out_dir.empty()) {
                char name[64];
                snprintf(name, sizeof name, "/%016llx_%zu.spv", static_cast<unsigned long long>(s.fnv), w);
                const std::string path = out_dir + name;
                if (FILE* f = fopen(path.c_str(), "wb")) {
                    fwrite(spv, 4, words, f);
                    fclose(f);
                    if (!validator.empty()) s.val = validate(validator, path);
                    if (!keep) remove(path.c_str());
                }
            }
            cg_shader_free(r);
            const size_t d = ++finished;
            if (d % 2000 == 0) fprintf(stderr, "x_shader_tool: %zu / %zu\n", d, work.size());
        }
    };
    // (the translation recurses as deep as a program's calls nest and its control flow is structured: Eden's goto
    // elimination; 32 MiB stacks, as a runtime's translating threads have, where the default thread's 512 KiB overflowed
    // on Orbitals' deepest programs)
#if !defined(_WIN32)
    std::vector<pthread_t> pool(jobs);
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, stack_mib << 20);
    for (unsigned i = 0; i < jobs; i++)
        pthread_create(&pool[i], &attr, [](void* f) -> void* { (*static_cast<decltype(&worker)>(f))(); return nullptr; },
                       const_cast<void*>(static_cast<const void*>(&worker)));
    for (auto& t : pool) pthread_join(t, nullptr);
    pthread_attr_destroy(&attr);
#else
    std::vector<std::thread> pool;
    for (unsigned i = 0; i < jobs; i++) pool.emplace_back(worker);
    for (auto& t : pool) t.join();
#endif
    const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (!out_dir.empty() && !keep) remove(out_dir.c_str());

    // ---- report, per input
    FILE* tf = tsv.empty() ? nullptr : fopen(tsv.c_str(), "w");
    if (tf) fprintf(tf, "input\tfnv_key\tstage\tstatus\tus\tquestions\tspirv_words\tvalidation\treason\n");
    static const char* const stage_names[] = {"vs", "fs", "gs", "tcs", "tes", "cs", "task", "mesh", "vs-store", "gs-draw", "vs-pull"};
    int rc = 0;
    for (size_t in = 0; in < inputs.size(); in++) {
        std::map<std::string, size_t> by_status;
        std::map<std::string, size_t> reasons;
        std::map<std::string, size_t> val_reasons;
        std::map<int, std::array<size_t, 3>> by_stage;   // ok, failed, validation errors
        std::vector<double> times;
        size_t total = 0, val_err = 0, ok = 0;
        for (size_t w : work) {
            const Stage& s = stages[w];
            if (s.input != in) continue;
            total++;
            const char* st = cg_shader_status_name(s.status);
            by_status[st]++;
            const int stage = s.variant ? 7 + s.variant : stage_of(s);
            auto& bs = by_stage[stage];
            if (s.status == CG_SHADER_OK) {
                ok++, bs[0]++;
                times.push_back(s.ns / 1e3);
                if (!s.val.empty()) val_err++, bs[2]++, val_reasons[normalise(s.val).substr(0, 160)]++;
            } else if (s.status != CG_SHADER_HEADER_ONLY) {
                bs[1]++;
                reasons[std::string(st) + ": " + normalise(s.reason).substr(0, 160)]++;
            }
            if (tf)
                fprintf(tf, "%zu\t%016llx\t%s\t%s\t%.0f\t%u\t%u\t%s\t%s\n", in, static_cast<unsigned long long>(s.fnv),
                        stage >= 0 && stage < 11 ? stage_names[stage] : "?", st, s.ns / 1e3, s.questions, s.words, s.val.c_str(), s.reason.c_str());
        }
        std::sort(times.begin(), times.end());
        double sum = 0;
        for (double t : times) sum += t;
        printf("== %s: %zu stages (%zu programs listed)\n", inputs[in].path.c_str(), total, inputs[in].programs);
        for (const auto& [k, v] : by_status) printf("   %-18s %zu\n", k.c_str(), v);
        for (const auto& [stage, v] : by_stage)
            printf("   stage %-5s ok %zu, failed %zu, spirv-val errors %zu\n", stage >= 0 && stage < 11 ? stage_names[stage] : "?", v[0], v[1], v[2]);
        if (!validator.empty()) printf("   spirv-val: %zu of %zu translated stages invalid\n", val_err, ok);
        if (!times.empty())
            printf("   time per stage: mean %.2f ms, median %.2f ms, p99 %.2f ms, max %.2f ms\n", sum / times.size() / 1e3,
                   times[times.size() / 2] / 1e3, times[std::min(times.size() - 1, times.size() * 99 / 100)] / 1e3, times.back() / 1e3);
        std::vector<std::pair<size_t, std::string>> rs;
        for (const auto& [k, v] : reasons) rs.emplace_back(v, k);
        std::sort(rs.rbegin(), rs.rend());
        if (!rs.empty()) printf("   failures by reason:\n");
        for (size_t i = 0; i < rs.size() && i < 25; i++) printf("     %6zu  %s\n", rs[i].first, rs[i].second.c_str());
        if (rs.size() > 25) printf("     (%zu more reasons)\n", rs.size() - 25);
        rs.clear();
        for (const auto& [k, v] : val_reasons) rs.emplace_back(v, k);
        std::sort(rs.rbegin(), rs.rend());
        if (!rs.empty()) printf("   spirv-val errors by message:\n");
        for (size_t i = 0; i < rs.size() && i < 15; i++) printf("     %6zu  %s\n", rs[i].first, rs[i].second.c_str());
        if (ok + by_status["header-only"] != total) rc = 1;
    }
    printf("wall %.1f s, %u threads\n", wall, jobs);
    if (tf) fclose(tf);
    return rc;
}
