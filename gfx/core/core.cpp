// SPDX-License-Identifier: GPL-3.0-or-later
// The core object (cradlegfx/core.h): settings, the bindless table, programs, the pass builder per batch, the back end
// below it, fences and the frame counters with their periodic log line.
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>

#include <algorithm>
#include <atomic>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#ifdef __APPLE__
#include <malloc/malloc.h>
#include <dispatch/dispatch.h>
#include <sys/sysctl.h>
#endif

#include "core_int.h"
#include "manifest.h"
#include "pipeline.h"
#include "platform.h"
#include "program.h"
#include "shader/cg_shader_cache.h"
#include "shader/cg_shader_disk.h"
#include "translation_profile.h"
#include "submit_trace.h"

using namespace cg;

static const bool import_stats_enabled = [] {
    if constexpr (!ps5_submit_optimizations) return false;
    const char *s = getenv("CG_VK_IMPORT_STATS");
    return s && !strcmp(s, "1");
}();

const bool cg::submit_profile_enabled = [] {
    const char *s = getenv("CG_CORE_SUBMIT_PROFILE");
    return s && !strcmp(s, "1");
}();
thread_local SubmitSample *cg::submit_sample = nullptr;
const bool cg::wait_profile_enabled = [] {
    const char *s = getenv("CG_WAIT_PROFILE");
    return s && !strcmp(s, "1");
}();
thread_local SubmitSample *cg::present_wait_sample = nullptr;
struct SubmitWindow {
    static constexpr int N = 120;
    SubmitSample frames[N];
    int count = 0;
};

struct CgCore {
    std::unique_ptr<SubmitWindow> submit_window;
    SubmitSample present_waits;
    std::unique_ptr<SubmitTrace> ticket_trace;
    CgCoreConfig cfg;
    CgCoreHost host;
    Bindless bt;
    Programs *progs = nullptr;
    std::vector<const ProgramSummary *> batch_programs;
    uint64_t summary_revision = 0;
    Schedule sched;
    Batch batch{};
    unsigned queue_observers = 0;
    std::atomic<bool> encoding{false};
    BuildState bstate;
    Backend *be = nullptr;
    std::atomic<uint64_t> fence{0}, fence_cpu{0};   // admitted ticket and null-device completion
    CgCoreFrameStats frame, last, total;
    TextureRefresh texture_refresh[TEX_CAUSE_COUNT] = {};
    uint64_t texture_unchanged = 0;
    bool strict_texture_refresh = false, profile_import = false;
    uint64_t import_frame[IF_COUNT] = {};
    uint64_t gap_current = 0;
    uint64_t frame_t0 = 0;
    uint64_t skipped_draws = 0, skipped_dispatches = 0;
    // present to present on the host, over the counter line's window: the frame time a player sees, and its hitches
    uint64_t present_ns = 0, gap_sum = 0, gap_max = 0, gap_n = 0, gap_long = 0, run_long = 0;
    char name[128] = "";
    // scratch memory for versions (pass.cpp): SCRATCH_SLOTS windows taken in turn, one a batch, each free again
    // when the batch that used it is done
    int scratch = 0, scratch_slot = 0;
    bool lazy_scratch = false;
    uint64_t scratch_fence[4] = {};
    Manifest *manifest = nullptr;
    Manifest *draw_manifest = nullptr;   // aliases manifest only when collecting draw states
    std::string cache_dir;
    std::unique_ptr<cg_shader::TranslationCache> translation_cache;
    uint32_t translation_policy = 0;
    bool translate_only = false;
    // the prebuild (cg_core_prebuild): its thread when it runs in the background, its counts
    PlatThread *prebuild_thread = nullptr;
    std::string prebuild_path;
    std::atomic<bool> prebuild_quit{false};
    bool residency = false;
    bool prebuild_opening = false;
    PlatMutex prebuild_m;
    CgCorePrebuildStats prebuild = {};
    // virtual pools (virt.cpp): the page map, the recordings resolved through it (copies), the texture entries over
    // virtual pools as the front end gave them (made again when their pages are mapped again), the counts
    VirtMap virt;
    std::vector<std::vector<uint64_t>> virt_bufs;
    std::vector<const void *> virt_recs;
    std::vector<size_t> virt_bytes;
    struct VirtTex { CgImage img; CgView view; int has_view; };
    std::unordered_map<uint32_t, VirtTex> virt_tex;
    VirtStats virt_st = {}, virt_told = {};
    // every other pool by address (under virt.lock); a pool registered again is one pool until its last owner goes
    struct PoolReg { uint64_t size; uint32_t flags, owners; };
    std::unordered_map<uint64_t, PoolReg> pools;
    int virt_on = 0;                                     // a virtual pool was added (cg_core_pool_resolve, any thread)
};
static const uint64_t SCRATCH_BASE = 1ull << 56, SCRATCH_SLOT_BYTES = 128ull << 20;
static const int SCRATCH_SLOTS = 4;

static CgCore *log_core;   // the log of the core being made, for the program builder's lines

static void core_log(CgCore *c, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
static void core_log(CgCore *c, const char *fmt, ...) {
    char b[2048];   // (the frame line is over 1 KiB)
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(b, sizeof b, fmt, ap);
    va_end(ap);
    if (c && c->host.log) c->host.log(c->host.user, b);
    else fprintf(stderr, "%s\n", b);
}

static void prog_log(const char *line) { core_log(log_core, "%s", line); }

// Default on where the guest's memory is the host's (IMPORT: unified-memory hosts, where every resident byte is
// memory the game cannot use) and off for MIRROR, whose hosts keep the GPU copies apart; CG_VK_PREBUILD_RESIDENCY=0/1
// overrides either way.
bool cg::residency_enabled(const CgCoreConfig &cfg, CgMemMode mode) {
    if (!cfg.cache_dir || !*cfg.cache_dir) return false;
    const char *value = getenv("CG_VK_PREBUILD_RESIDENCY");
    if (value && *value) return strcmp(value, "0") != 0;
    return mode != CG_MEM_MIRROR;
}

static unsigned history_headroom_mb() {
    if (const char *raw = getenv("CG_VK_HISTORY_HEADROOM_MB")) {
        char *end = nullptr;
        const unsigned long value = strtoul(raw, &end, 10);
        if (end != raw && !*end && value < UINT32_MAX) return unsigned(value);
    }
#ifdef _WIN32
    return 4096;
#else
    return 2048;
#endif
}

static double history_headroom(bool &pressure) {
    pressure = false;
#ifdef _WIN32
    double process, used, limit;
    plat_commit_info(&process, &used, &limit);
    return limit >= 0 && used >= 0 ? std::max(0.0, limit - used) : -1;
#elif defined(__APPLE__)
    uint32_t level = 0;
    size_t size = sizeof(level);
    if (sysctlbyname("kern.memorystatus_vm_pressure_level", &level, &size, nullptr, 0) == 0)
        pressure = (level & (DISPATCH_MEMORYPRESSURE_WARN | DISPATCH_MEMORYPRESSURE_CRITICAL)) != 0;
    float used, total, process;
    plat_mem_info(&used, &total, &process);
    return used >= 0 && total >= 0 ? std::max(0.0, double(total) - used) : -1;
#else
    uint64_t available, swap, total;
    int has_swap;
    return plat_mem_avail(&available, &swap, &total, &has_swap) ? available / 1048576.0 : -1;
#endif
}

static size_t prebuild_heap_bytes() {
#ifdef __APPLE__
    malloc_statistics_t stats{};
    malloc_zone_statistics(nullptr, &stats);
    return stats.size_in_use;
#else
    return 0;
#endif
}

std::string cg::residency_usage_path(const CgCoreConfig &cfg, const char *device) {
    return std::string(cfg.cache_dir) + "/pipeline-use-v1-" + device + ".txt";
}

struct PreviousUse {
    std::unordered_map<std::string, size_t> rank;
    std::unordered_set<std::string> draws;
    ManifestData data;
};

static PreviousUse previous_use(const std::string &path) {
    PreviousUse out;
    manifest_read(path.c_str(), &out.data);
    uint64_t size = 0;
    if (uint8_t *text = plat_file_read(path.c_str(), &size)) {
        size_t order = 0;
        for (const char *line = (const char *)text, *next; *line; line = next) {
            const size_t len = strcspn(line, "\r\n");
            next = line + len + strspn(line + len, "\r\n");
            if (len >= 4095) break;
            if (len < 34 || line[1] != ' ') continue;
            const std::string hash(line + 2, 32);
            if (line[0] == 'P') out.rank[hash] = SIZE_MAX - ++order;
            if (line[0] == 'D' && len > 35 && line[34] == ' ') {
                out.rank[hash] = SIZE_MAX - ++order;
                out.draws.emplace(line + 2, len - 2);
            }
        }
        free(text);
    }
    return out;
}

// ---- the prebuild (cradlegfx/core.h cg_core_prebuild; gfx/core/README.md, "Offline prebuild")

static void prebuild_add(CgCore *c, uint64_t CgCorePrebuildStats::*f, uint64_t n = 1) {
    plat_mutex_lock(&c->prebuild_m);
    c->prebuild.*f += n;
    plat_mutex_unlock(&c->prebuild_m);
}

// Coordinate program and draw replay. A program whose serial build a run did not come back from (its hash left in
// <cache_dir>/prebuild-building-<device>.txt: a driver crash, or the game closed meanwhile) is a suspect
// (prebuild-suspects-<device>.txt) until a build of it returns; left over a second time it goes into
// prebuild-faults-<device>.txt and is never built again on that driver. The pipelines have their own fault table
// (pipeline.cpp).
static int prebuild_run(CgCore *c, const char *path, bool opening, bool background) {
    const char *mem_report = getenv("CG_VK_RESIDENCY_REPORT");
    const size_t heap_begin = mem_report && !strcmp(mem_report, "1") ? prebuild_heap_bytes() : 0;
    uint64_t t0 = plat_now_ns();
    const auto cache0 = c->translation_cache ? c->translation_cache->stats() : cg_shader::CacheStats{};
    const bool residency = c->residency;
    const std::string id = c->be && c->be->device_id ? c->be->device_id(c->be->self) : "none";
    const std::string history = residency ? residency_usage_path(c->cfg, id.c_str()) : "";
    PreviousUse used;
    if (residency) used = previous_use(history);
    ManifestData md;
    int r = manifest_read(path, &md);
    if (r <= 0 && (opening || used.data.programs.empty())) {
        core_log(c, "core: prebuild: %s %s", path, r < 0 ? "cannot be read" : "is not a manifest of this version");
        plat_mutex_lock(&c->prebuild_m);
        c->prebuild.done = 1;
        plat_mutex_unlock(&c->prebuild_m);
        return 0;
    }
    auto plan = manifest_plan(md, opening, c->cfg.prebuild_until_ms);
    size_t draws = std::count_if(plan.begin(), plan.end(), [](const ManifestItem &i) { return i.draw; });
    plat_mutex_lock(&c->prebuild_m);
    c->prebuild.programs = plan.size() - draws, c->prebuild.draws = draws;
    plat_mutex_unlock(&c->prebuild_m);
    std::string marker, faults, suspects_path, parallel_marker;
    bool retry_serial = false, parallel = false;
    std::unordered_map<std::string, int> faulted;
    std::set<std::string> suspects;
    const auto read_hashes = [](const std::string &file, const auto &each) {
        uint64_t n = 0;
        uint8_t *t = plat_file_read(file.c_str(), &n);
        if (!t) return;
        for (const char *s = (const char *)t; *s;) {
            const char *nl = strchr(s, '\n');
            std::string line(s, nl ? (size_t)(nl - s) : strlen(s));
            if (line.size() >= 32) each(line.substr(0, 32));
            s = nl ? nl + 1 : s + strlen(s);
        }
        free(t);
    };
    const auto write_suspects = [&] {
        std::string text;
        for (const std::string &h : suspects) text += h + "\n";
        if (text.empty()) plat_file_delete(suspects_path.c_str());
        else plat_file_write_cache(suspects_path.c_str(), text.data(), text.size());
    };
    if (c->be && !c->cache_dir.empty()) {
        marker = c->cache_dir + "/prebuild-building-" + id + ".txt", faults = c->cache_dir + "/prebuild-faults-" + id + ".txt";
        suspects_path = c->cache_dir + "/prebuild-suspects-" + id + ".txt";
        // A crash with several builds in flight cannot identify the culprit. Retry serially
        // with the normal per-program markers before adding anything to the fault table.
        parallel_marker = c->cache_dir + "/prebuild-parallel-" + id + ".txt";
        retry_serial = plat_file_exists(parallel_marker.c_str());
        read_hashes(suspects_path, [&](const std::string &h) { suspects.insert(h); });
        read_hashes(marker, [&](const std::string &h) {   // a program build the last run did not come back from
            if (suspects.erase(h)) {
                const std::string line = h + "\n";
                file_append(faults.c_str(), line.data(), line.size());
                core_log(c, "core: prebuild: two runs ended while program %s was built: never again on this driver", h.c_str());
            } else {
                suspects.insert(h);
                core_log(c, "core: prebuild: the last run ended while program %s was built; again, and it is not built any more",
                         h.c_str());
            }
            write_suspects();
        });
        plat_file_delete(marker.c_str());
        read_hashes(faults, [&](const std::string &h) { faulted[h] = 1; });
    }
    auto replay = [&](size_t count, const auto &build) {
        if (count < 2 || opening || !background || retry_serial || parallel_marker.empty() ||
            programs_worker_count(c->progs) < 2 || cg_shader::shader_has_hooks()) return false;
        if (!plat_file_write(parallel_marker.c_str(), "1", 1)) return false;
        parallel = true;
        programs_replay(c->progs, count, [&](size_t i) {
            if (!c->prebuild_quit) build(i);
        });
        parallel = false;
        plat_file_delete(parallel_marker.c_str());
        return true;
    };
    PipeStats r0 = {}, s0 = {};
    if (c->be && c->be->pipe_stats) c->be->pipe_stats(c->be->self, &r0, &s0);
    uint64_t oc0 = 0, om0 = 0;
    if (c->be && c->be->object_stats) c->be->object_stats(c->be->self, &oc0, &om0);
    std::unordered_map<std::string, uint32_t> ids;
    auto build_program = [&](const ManifestProgram &mp, bool cold, const char *source, bool has_draws) -> Program * {
        std::string h = hex16(mp.hash);
        if (faulted.count(h)) {
            prebuild_add(c, &CgCorePrebuildStats::programs_faulted);
            return nullptr;
        }
        std::vector<uint8_t> ctl[CG_PROG_SLOTS], code[CG_PROG_SLOTS];
        CgStageCode sc[CG_PROG_SLOTS];
        int n = 0, missing = 0;
        for (int s = 0; s < CG_PROG_SLOTS; s++) {
            if (!(mp.present >> s & 1)) continue;
            uint32_t st = 0;
            const char *why = nullptr;
            if (!manifest_stage_load(source, mp.stage_hash[s], &st, &ctl[s], &code[s], &why) || st != (uint32_t)s) {
                core_log(c, "core: prebuild: rejected program %s stage %d (%s): %s", h.c_str(), s,
                         hex16(mp.stage_hash[s]).c_str(), why ? why : "stage slot does not match");
                missing = 1;
                break;
            }
            sc[n++] = CgStageCode{st, ctl[s].data(), code[s].data(), (uint32_t)code[s].size(), (uint32_t)ctl[s].size()};
        }
        if (missing) {
            prebuild_add(c, &CgCorePrebuildStats::programs_missing);
            return nullptr;
        }
        if (!parallel && !marker.empty()) plat_file_write(marker.c_str(), (h + "\n").data(), h.size() + 1);
        bool already_warmed = false;
        Program *p = programs_prebuild(c->progs, sc, n, mp.depth_zero, mp.first_ms, cold,
                                       has_draws ? nullptr : &already_warmed);
        if (!parallel && !marker.empty()) {
            plat_file_delete(marker.c_str());
            if (suspects.erase(h)) write_suspects();   // (it returned: it did not bring the run down)
        }
        if (p && memcmp(p->hash, mp.hash, 16))   // (another translator version keys its stages otherwise)
            core_log(c, "core: prebuild: program %s came back as %s", h.c_str(), hex16(p->hash).c_str());
        const bool ok = p && __atomic_load_n(&p->state, __ATOMIC_ACQUIRE) == PROG_READY;
        prebuild_add(c, ok || already_warmed ? &CgCorePrebuildStats::programs_built : &CgCorePrebuildStats::programs_failed);
        if (!ok) programs_end_prebuild(c->progs, p);
        return ok ? p : nullptr;
    };
    size_t draws_ready = 0;
    std::set<std::pair<uint32_t, uint64_t>> translated_draws;
    auto build_draw = [&](Program *p, const ManifestDraw &d, bool cold) {
        if (!p) {
            prebuild_add(c, &CgCorePrebuildStats::skipped);
            return;
        }
        manifest_import_draw(c->draw_manifest, p->hash, d.k, d.first_ms);   // (this cache dir's manifest holds what it was built from)
        if (c->translate_only) {
            const StageBin &fs = p->st[CG_STAGE_FS];
            if (fs.refl) {
                const auto variant = fragment_variant(fs, d.k.d.color_fmt, d.k.d.blend_en,
                                                      c->translation_policy & TRANSLATE_STATIC_BLEND);
                if (variant.key && (p->temporary || translated_draws.emplace(p->id, variant.key).second)) {
                    char why[160] = "";
                    std::vector<uint32_t> spirv;
                    if (!stage_typed_spirv(fs, variant, spirv, why, sizeof why)) {
                        core_log(c, "core: %s", why);
                        prebuild_add(c, &CgCorePrebuildStats::translation_variants_failed);
                    }
                }
            }
        }
        if (!c->be || !c->be->prebuild_draw) {
            if (c->be && c->be->prebuild_shader_draw && c->be->prebuild_shader_draw(c->be->self, p, d.k)) {
                draws_ready++;
                return;
            }
            prebuild_add(c, &CgCorePrebuildStats::skipped);
            return;
        }
        if (c->be->prebuild_draw(c->be->self, p, d.k, 1, cold)) draws_ready++;
    };
    if (!residency) {
        // Full replay puts all programs before draws. Publish IDs in plan order after the workers drain.
        const size_t count = plan.size() - draws;
        std::vector<Program *> built(draws && !opening ? count : 0);
        const bool replayed = replay(count, [&](size_t i) {
            Program *p = build_program(md.programs[plan[i].index], false, path, true);
            if (draws) built[i] = p;
        });
        if (replayed && draws)
            for (size_t i = 0; i < count; ++i)
                if (built[i]) ids[hex16(md.programs[plan[i].index].hash)] = built[i]->id;
        for (size_t i = replayed ? count : 0; i < plan.size(); ++i) {
            const auto &item = plan[i];
            if (c->prebuild_quit) break;
            if (item.draw) {
                const auto &d = md.draws[item.index];
                auto it = ids.find(hex16(d.program));
                build_draw(it == ids.end() ? nullptr : programs_get(c->progs, it->second), d, false);
            } else {
                const auto &mp = md.programs[item.index];
                if (Program *p = build_program(mp, false, path, true)) ids[hex16(mp.hash)] = p->id;
            }
        }
    } else {
        // The history goes first. Later speculative objects survive only if the guest registers them.
        std::unordered_map<std::string, std::vector<const ManifestDraw *>> draws_by_program;
        struct Candidate { const ManifestProgram *program; const char *source; };
        std::vector<Candidate> group;
        std::unordered_set<std::string> have_programs, have_draws;
        for (const auto &item : plan) {
            if (item.draw) {
                const auto &d = md.draws[item.index];
                const std::string hash = hex16(d.program);
                if (have_draws.emplace(hash + " " + drawkey_text(d.k)).second) draws_by_program[hash].push_back(&d);
            } else {
                const auto &p = md.programs[item.index];
                have_programs.insert(hex16(p.hash));
                group.push_back({&p, path});
            }
        }
        if (!opening) {
            for (const auto &p : used.data.programs)
                if (have_programs.insert(hex16(p.hash)).second) group.push_back({&p, history.c_str()});
            for (const auto &d : used.data.draws) {
                const std::string hash = hex16(d.program);
                if (have_draws.emplace(hash + " " + drawkey_text(d.k)).second) draws_by_program[hash].push_back(&d);
            }
            plat_mutex_lock(&c->prebuild_m);
            c->prebuild.programs = group.size();
            c->prebuild.draws = have_draws.size();
            plat_mutex_unlock(&c->prebuild_m);
        }
        const auto rank = [&](const Candidate &candidate) {
            auto it = used.rank.find(hex16(candidate.program->hash));
            const bool graphics = !(candidate.program->present & (1u << CG_STAGE_CS));
            return std::pair{graphics, it == used.rank.end() ? SIZE_MAX : it->second};
        };
        std::stable_sort(group.begin(), group.end(), [&](const auto &a, const auto &b) { return rank(a) < rank(b); });
        const unsigned headroom_floor = history_headroom_mb();
        unsigned history_candidates = 0;
        bool retain_history = true;
        auto allow_history = [&]() {
            if (retain_history && headroom_floor && (history_candidates++ % 32 == 0)) {
                bool pressure = false;
                const double headroom = history_headroom(pressure);
                if (pressure || (headroom >= 0 && headroom < headroom_floor)) {
                    retain_history = false;
                    core_log(c, "core: residency stopped warming history (headroom %.0f MiB, floor %u MiB, pressure %d)",
                             headroom, headroom_floor, pressure);
                }
            }
            return retain_history;
        };
        // Compute entries are always retained. Speculative graphics and their draw decisions stay ordered.
        size_t first = 0;
        while (first < group.size() && (group[first].program->present & (1u << CG_STAGE_CS)) &&
               !draws_by_program.count(hex16(group[first].program->hash))) ++first;
        const bool replayed = replay(first, [&](size_t i) {
            build_program(*group[i].program, false, group[i].source, false);
        });
        for (size_t i = replayed ? first : 0; i < group.size(); ++i) {
            const auto &candidate = group[i];
            const ManifestProgram *mp = candidate.program;
            if (c->prebuild_quit) break;
            const std::string hash = hex16(mp->hash);
            const bool historical = used.rank.count(hash) && allow_history();
            const bool compute = mp->present & (1u << CG_STAGE_CS);
            const bool cold = !compute && !historical;
            auto it = draws_by_program.find(hash);
            Program *p = build_program(*mp, cold, candidate.source, it != draws_by_program.end());
            if (it != draws_by_program.end()) {
                for (const ManifestDraw *d : it->second) {
                    if (c->prebuild_quit) break;
                    const bool cold_draw = cold || !used.draws.count(hash + " " + drawkey_text(d->k)) ||
                                           !allow_history();
                    build_draw(p, *d, cold_draw);
                }
                draws_by_program.erase(it);
            }
            if (cold) programs_end_prebuild(c->progs, p);
        }
        for (const auto &entry : draws_by_program)
            prebuild_add(c, &CgCorePrebuildStats::skipped, entry.second.size());
    }
    if (retry_serial && !opening && !c->prebuild_quit) plat_file_delete(parallel_marker.c_str());
    PipeStats r1 = {}, s1 = {};
    if (c->be && c->be->pipe_stats) c->be->pipe_stats(c->be->self, &r1, &s1);
    uint64_t oc1 = 0, om1 = 0;
    if (c->be && c->be->object_stats) c->be->object_stats(c->be->self, &oc1, &om1);
    plat_mutex_lock(&c->prebuild_m);
    CgCorePrebuildStats &st = c->prebuild;
    st.pipelines_built = r1.built - r0.built, st.pipelines_failed = r1.failed - r0.failed;
    st.pipelines_faulted = r1.faulted - r0.faulted, st.pipelines_cached = r1.cache_hits - r0.cache_hits;
    st.pipelines_compiled = r1.cache_misses - r0.cache_misses;
    st.standins_built = s1.built - s0.built, st.standins_failed = s1.failed - s0.failed;
    st.objects_cached = oc1 - oc0, st.objects_compiled = om1 - om0;
    if (c->translation_cache) {
        const auto cache = c->translation_cache->stats();
        st.translation_hits = cache.hits - cache0.hits;
        st.translation_misses = cache.misses - cache0.misses;
        st.translation_writes = cache.writes - cache0.writes;
        st.translation_write_failures = cache.write_failures - cache0.write_failures;
    }
    st.ns = plat_now_ns() - t0, st.done = 1;
    CgCorePrebuildStats out = st;
    plat_mutex_unlock(&c->prebuild_m);
    core_log(c, "core: prebuild of %s: %llu programs (%llu built, %llu failed, %llu in the fault table, %llu without their "
             "stages; shader objects: %llu stages from the kept binaries, %llu compiled), %llu draw states (%llu ready, %llu skipped): "
             "%llu pipelines built (%llu from the driver's cache, %llu compiled; %llu failed, %llu in the fault table), %llu "
             "stand-ins built (%llu failed), translation cache %llu hits, %llu misses, %llu writes (%llu failed), %.3f s",
             path, (unsigned long long)out.programs, (unsigned long long)out.programs_built,
             (unsigned long long)out.programs_failed, (unsigned long long)out.programs_faulted,
             (unsigned long long)out.programs_missing, (unsigned long long)out.objects_cached,
             (unsigned long long)out.objects_compiled, (unsigned long long)out.draws, (unsigned long long)draws_ready,
             (unsigned long long)out.skipped,
             (unsigned long long)out.pipelines_built, (unsigned long long)out.pipelines_cached,
             (unsigned long long)out.pipelines_compiled, (unsigned long long)out.pipelines_failed,
             (unsigned long long)out.pipelines_faulted, (unsigned long long)out.standins_built,
             (unsigned long long)out.standins_failed, (unsigned long long)out.translation_hits,
             (unsigned long long)out.translation_misses, (unsigned long long)out.translation_writes,
             (unsigned long long)out.translation_write_failures, out.ns / 1e9);
    if (heap_begin) {
        uint64_t ready, pending, failed;
        programs_counts(c->progs, &ready, &pending, &failed);
        core_log(c, "core: residency prebuild malloc before %.2f after %.2f MiB (policy %s, %llu ready programs)",
                 heap_begin / 1048576.0, prebuild_heap_bytes() / 1048576.0,
                 residency ? "keep on use" : "resident", (unsigned long long)ready);
    }
    return 1;
}

static void prebuild_thread(void *arg) {
    CgCore *c = (CgCore *)arg;
    plat_thread_priority(PLAT_PRIO_BELOW_NORMAL);
    prebuild_run(c, c->prebuild_path.c_str(), c->prebuild_opening, true);
}

extern "C" {
static int start_prebuild(CgCore *c, const char *path, int wait, CgCorePrebuildStats *out, bool opening);
}

static void manifest_log(const char *line) { core_log(log_core, "%s", line); }

// The pass builder can reuse the CPU-visible portion of the selected registration.
static bool cpu_handle_range(void *user, uint64_t addr, uint64_t size, CgRange &range) {
    Backend *be = static_cast<Backend *>(user);
    return be->cpu_handle_range(be->self, addr, size, range);
}

// The pass builder's CPU bytes (BuildEnv.cpu_bytes): a CPU-visible pool's guest memory is at the GPU address
static const uint8_t *cpu_bytes(void *user, uint64_t addr, uint64_t size) {
    Backend *be = (Backend *)user;
    return be->cpu_visible && be->cpu_visible(be->self, addr, size) ? (const uint8_t *)(uintptr_t)addr : nullptr;
}

// The frame dump (CgCoreConfig.dump_frame): each pass's 8-bit colour attachments, read back after the batch
static void dump_passes(CgCore *c, uint64_t batch) {
    const Schedule &s = c->sched;
    static const char *const why[] = {"batch start", "targets", "dependency", "feedback", "barrier", "other"};
    for (size_t p = 0; p < s.passes.size(); p++) {   // every pass: why the one before ended, its targets
        const Pass &q = s.passes[p];
        char t[512];
        int n = 0;
        for (uint32_t k = 0; k < q.ncolor && n < (int)sizeof t - 64; k++)
            if (q.has_color[k])
                n += snprintf(t + n, sizeof t - (size_t)n, " c%u %#llx/%u/%u fmt %#x %s", k, (unsigned long long)q.color[k].key,
                              q.color[k].view.base_level, q.color[k].view.base_layer, q.color[k].view.format ? q.color[k].view.format : q.color[k].img.format,
                              q.load[k] == LOAD_CLEAR ? "clear" : "load");
        if (q.has_depth && n < (int)sizeof t - 64)
            n += snprintf(t + n, sizeof t - (size_t)n, " d %#llx/%u/%u fmt %#x %s", (unsigned long long)q.depth.key, q.depth.view.base_level,
                          q.depth.view.base_layer, q.depth.view.format ? q.depth.view.format : q.depth.img.format,
                          q.load_depth == LOAD_CLEAR ? "clear" : "load");
        core_log(c, "core: dump batch %llu pass %zu begun after %s: %ux%u, %u draws, %u clears in it;%s%s", (unsigned long long)batch, p,
                 why[q.begun_by < 6 ? q.begun_by : 0], q.w, q.h, q.draws, q.clears_in_pass, n ? t : " no targets",
                 q.elided ? " (left out: its clears went to later passes)" : "");
    }
    for (size_t p = 0; p < s.passes.size(); p++)
        if (s.passes[p].begun_by == SPLIT_DEP)
            core_log(c, "core: dump pass %zu begun by op %u meeting %s at %#llx+%#llx", p, s.passes[p].split_op,
                     s.passes[p].split_met == 1 ? "reads" : s.passes[p].split_met == 2 ? "attachments" : "attachments (read)",
                     (unsigned long long)s.passes[p].split_addr, (unsigned long long)s.passes[p].split_size);
    for (size_t p = 0; p < s.passes.size(); p++)
        for (uint32_t k = 0; k < s.passes[p].ncolor; k++) {
            if (!s.passes[p].has_color[k]) continue;
            const Attach &a = s.passes[p].color[k];
            const FormatInfo fi = format_info(a.img.format);
            if (fi.bw != 1 || !fi.bpb) continue;
            if (fi.bpb != 4) {   // (other formats: how much of it is not zero, for the log)
                std::vector<uint8_t> raw((size_t)a.w * a.h * fi.bpb);
                CgRegion r = {0, 0, 0, (int)a.w, (int)a.h, 1};
                if (!c->be->read_image(c->be->self, &a.img, &a.view, &r, raw.data(), (uint64_t)a.w * fi.bpb, raw.size())) continue;
                size_t nz = 0;
                for (uint8_t b : raw) nz += b != 0;
                core_log(c, "core: dump pass %zu colour %u: format %#x, %ux%u at %#llx, %u draws, %.1f%% of its bytes not zero", p, k,
                         a.img.format, a.w, a.h, (unsigned long long)a.img.addr, s.passes[p].draws, 100.0 * nz / (raw.size() ? raw.size() : 1));
                continue;
            }
            std::vector<uint8_t> px((size_t)a.w * a.h * 4);
            CgRegion r = {0, 0, 0, (int)a.w, (int)a.h, 1};
            if (!c->be->read_image(c->be->self, &a.img, &a.view, &r, px.data(), (uint64_t)a.w * 4, px.size())) continue;
            char path[1024];
            snprintf(path, sizeof path, "%s/f%04llu-b%llu-p%02zu-c%u.rgba", c->cfg.dump_dir ? c->cfg.dump_dir : ".",
                     (unsigned long long)c->total.frames + 1, (unsigned long long)batch, p, k);
            FILE *f = fopen(path, "wb");
            if (!f) continue;
            uint32_t wh[2] = {a.w, a.h};
            fwrite(wh, 4, 2, f), fwrite(px.data(), 1, px.size(), f);
            fclose(f);
            core_log(c, "core: dump %s (format %#x, %ux%u at %#llx, %u draws, load %s; depth %s %#x at %#llx load %s)", path,
                     a.img.format, a.w, a.h, (unsigned long long)a.img.addr, s.passes[p].draws,
                     s.passes[p].load[k] == LOAD_CLEAR ? "clear" : "load", s.passes[p].has_depth ? "yes" : "no",
                     s.passes[p].depth.img.format, (unsigned long long)s.passes[p].depth.img.addr,
                     s.passes[p].load_depth == LOAD_CLEAR ? "clear" : "load");
        }
}

const Bindless &cg::core_bindless(CgCore *c) { return c->bt; }
VirtStats cg::core_virt_stats(CgCore *c) { return c->virt_st; }

static void add_batch_stats(CgCore *c, const Batch &b) {
    c->skipped_draws += b.draws_skipped;
    c->skipped_dispatches += b.dispatches_skipped;
    CgCoreFrameStats &f = c->frame;
    f.draws_skipped += b.draws_skipped, f.upload_bytes += b.upload_bytes, f.upload_pages += b.upload_pages;
    f.texture_uploads += b.texture_uploads, f.texture_upload_bytes += b.texture_upload_bytes;
    if (b.strict_texture_refresh) {
        c->strict_texture_refresh = true;
        c->texture_unchanged += b.texture_unchanged;
        for (unsigned i = 0; i < TEX_CAUSE_COUNT; ++i) {
            c->texture_refresh[i].count += b.texture_refresh[i].count;
            c->texture_refresh[i].bytes += b.texture_refresh[i].bytes;
        }
    }
    if (b.profile_import) {
        c->profile_import = true;
        for (unsigned i = 0; i < IF_COUNT; ++i)
            if (i == IF_INTERVAL_BYTES || i == IF_INDEX_BYTES || i == IF_LEDGER_SCRATCH)
                c->import_frame[i] = std::max(c->import_frame[i], b.import_frame[i]);
            else c->import_frame[i] += b.import_frame[i];
    }
    f.barriers += b.barriers, f.barriers_saved += b.barriers_saved, f.gpu_ns += b.gpu_ns;
    f.gpu_gap_ns += b.gpu_gap_ns, f.gpu_batch_gap_ns += b.gpu_batch_gap_ns;
    f.gpu_gaps += b.gpu_gaps, f.gpu_batch_gaps += b.gpu_batch_gaps;
    f.astc_uploads += b.astc_uploads, f.astc_bc_uploads += b.astc_bc_uploads, f.astc_cache_hits += b.astc_cache_hits;
    f.astc_cache_misses += b.astc_cache_misses, f.astc_upload_ns += b.astc_upload_ns;
    f.pipeline_waits += b.pipeline_waits, f.pipeline_wait_ns += b.pipeline_wait_ns;
    f.gs_draws += b.gs_draws, f.gs_primitives += b.gs_primitives, f.gs_skipped += b.gs_skipped;
    f.gs_batched += b.gs_batched;
    f.standin_draws += b.standin_draws;
    f.mesh_draws += b.mesh_draws, f.mesh_skipped += b.mesh_skipped;
    f.readbacks_dropped += b.readbacks_dropped;
    f.alloc_retries_skipped += b.alloc_retries_skipped;
}

// Hand back the schedule, encoder state and its resource generation before editing any of them.
static void core_drain_encode(CgCore *c) {
    if (!c->encoding.load(std::memory_order_acquire)) return;
    c->be->drain_encode(c->be->self);
    add_batch_stats(c, c->batch);
    c->encoding.store(false, std::memory_order_release);
}

extern "C" {

void cg_core_mem_info(CgCore *c, CgCoreMemInfo *out) {
    memset(out, 0, sizeof *out);
    if (c->be && c->be->mem_info) c->be->mem_info(c->be->self, out);
}

static const char *mem_name(CgCore *c) {
    CgCoreMemInfo m;
    cg_core_mem_info(c, &m);
    return m.mode == CG_MEM_IMPORT ? "import (the guest pages are the pools' memory; written images uploaded again)"
                                   : "mirror (device-local, written pages through a staging ring)";
}

static CgCore *core_create(const CgCoreConfig *cfg, const CgCoreHost *host, const TranslationProfile *profile,
                           const char **why) {
    static const char *none = "";
    if (why) *why = none;
    if (cfg->prebuild == CG_PREBUILD_OPENING && !cfg->prebuild_until_ms) {
        if (why) *why = "opening prebuild requires a positive cutoff";
        return nullptr;
    }
    CgCore *c = new CgCore;
    if (submit_profile_enabled) c->submit_window.reset(new SubmitWindow);
    c->cfg = *cfg;
    c->translate_only = profile != nullptr;
    if (profile) c->translation_policy = profile->policy;
    if (host) c->host = *host;
    else memset(&c->host, 0, sizeof c->host);
    memset(&c->frame, 0, sizeof c->frame), memset(&c->last, 0, sizeof c->last), memset(&c->total, 0, sizeof c->total);
    if (!c->cfg.log_every) c->cfg.log_every = 60;
    log_core = c;
    BuildFn bf = nullptr;
    ReleaseFn rf = nullptr;
    void *bs = nullptr;
    if (cfg->device == CG_DEVICE_VULKAN) {
        c->be = vk_backend_new(&c->cfg, &c->host, why);
        if (!c->be) {
            delete c;
            return nullptr;
        }
        snprintf(c->name, sizeof c->name, "%s", c->be->device_name(c->be->self));
        bf = c->be->program_build, rf = c->be->program_release, bs = c->be->self;
        if (c->be->emulate_geometry) c->translation_policy |= TRANSLATE_EMULATE_GEOMETRY;
        if (c->be->standins) c->translation_policy |= TRANSLATE_STANDINS;
        if (c->be->fs_guard_by_blend) c->translation_policy |= TRANSLATE_MASK_NAN_GUARD;
        if (c->be->prebuild_draw) c->translation_policy |= TRANSLATE_PIPELINES;
        if (c->be->static_blend) c->translation_policy |= TRANSLATE_STATIC_BLEND;
    }
    if (c->be && !cfg->no_version && !cfg->no_hoist) {
        const char *lazy = getenv("CG_VK_LAZY_VERSION_SCRATCH");
        c->lazy_scratch = c->be->scratch_prepare && (!lazy || strcmp(lazy, "0"));
        if (!c->lazy_scratch)
            c->be->pool_add(c->be->self, SCRATCH_BASE, SCRATCH_SLOT_BYTES * SCRATCH_SLOTS, 0, nullptr);
        c->scratch = 1;
    }
    plat_mutex_init(&c->prebuild_m);
    c->cache_dir = cfg->cache_dir ? cfg->cache_dir : "";
    CgCoreMemInfo mem{};
    if (c->be && c->be->mem_info) c->be->mem_info(c->be->self, &mem);
    c->residency = residency_enabled(c->cfg, mem.mode);
    c->cfg.cache_dir = c->cache_dir.empty() ? nullptr : c->cache_dir.c_str();   // (the caller's string may go)
    if (!cfg->no_translation_cache && !c->cache_dir.empty())
        c->translation_cache = std::make_unique<cg_shader::TranslationCache>(c->cache_dir);
    if (!cfg->no_manifest) c->manifest = manifest_open(c->cfg.cache_dir, manifest_log);
    if (!cfg->no_draw_manifest) c->draw_manifest = c->manifest;
    ProgramsConfig pc = {cfg->depth_mode_zero, cfg->sync_pipelines,
                         !!(c->translation_policy & TRANSLATE_EMULATE_GEOMETRY),
                         !!(c->translation_policy & TRANSLATE_STANDINS),
                         !!(c->translation_policy & TRANSLATE_MASK_NAN_GUARD), bf, rf, bs, prog_log,
                         c->translation_cache.get(), c->manifest, c->residency ? c->cfg.cache_dir : nullptr};
    if (c->be && !pc.sync) {
#ifndef __PROSPERO__
        pc.workers = std::clamp(plat_cpu_usable() / 4, 1u, 4u);
#endif
        if (const char *n = getenv("CG_CORE_PROGRAM_WORKERS"))
            pc.workers = std::clamp(atoi(n), 1, 8);
    }
    c->progs = programs_new(pc);
    if (c->be && c->be->set_programs) c->be->set_programs(c->be->self, c->progs);
    core_log(c, "core: made: device %s, memory %s, passes: target merge %s, hoist %s, clear as load %s, versions %s, "
             "narrow barriers %s%s",
             c->name[0] ? c->name : "none",
             cfg->device == CG_DEVICE_NONE ? "none" : mem_name(c),
             cfg->no_target_merge ? "off" : "on", cfg->no_hoist ? "off" : "on", cfg->no_clear_load ? "off" : "on",
             cfg->no_version || cfg->no_hoist ? "off" : c->be ? "on" : "on (no device: not run)",
             cfg->no_narrow_barriers ? "off" : "on",
             cfg->sync_pipelines ? ", programs built when first drawn (sync)" : "");
    if (cg_core_async_profile_enabled()) {
        c->ticket_trace = std::make_unique<SubmitTrace>();
        if (c->be && c->be->set_submit_trace) c->be->set_submit_trace(c->be->self, c->ticket_trace.get());
    }
    c->frame_t0 = plat_now_ns();
    if (cfg->prebuild != CG_PREBUILD_OFF && !c->cache_dir.empty())
        start_prebuild(c, (c->cache_dir + "/manifest.txt").c_str(), 0, nullptr, cfg->prebuild == CG_PREBUILD_OPENING);
    return c;
}

CgCore *cg_core_create(const CgCoreConfig *cfg, const CgCoreHost *host, const char **why) {
    return core_create(cfg, host, nullptr, why);
}

int cg_core_write_translation_profile(CgCore *c, const char *path) {
    if (!c || !path || !c->be || cg_shader::shader_has_hooks()) return 0;
    TranslationProfile profile;
    profile.policy = c->translation_policy;
    cg_shader::shader_target(profile.host, profile.switches);
    cg_shader_stamp(profile.stamp);
    return translation_profile_write(path, profile);
}

void cg_core_destroy(CgCore *c) {
    if (!c) return;
    core_drain_encode(c);
    if (c->prebuild_thread) {   // (a background prebuild stops at its next entry)
        c->prebuild_quit = 1;
        plat_thread_join(c->prebuild_thread);
    }
    programs_stop(c->progs);
    cg_core_finish(c);
    if (c->be && c->be->stop_programs) c->be->stop_programs(c->be->self);
    programs_free(c->progs);   // before the back end: it releases the back end's program objects
    manifest_close(c->manifest);
    if (c->be) c->be->destroy(c->be->self);
    if (log_core == c) log_core = nullptr;
    delete c;
}

// ---- virtual pools (virt.cpp)

// The core's log when resolving met something new: an image over several runs, or a range cut to its run
static void virt_note(CgCore *c) {
    VirtStats &s = c->virt_st, &t = c->virt_told;
    if (s.images_split != t.images_split && t.images_split < 8)
        core_log(c, "core: virtual pools: %llu images across noncontiguous mappings",
                 (unsigned long long)s.images_split);
    if (s.ranges_cut != t.ranges_cut && t.ranges_cut < 8)
        core_log(c, "core: virtual pools: %llu bound ranges cut to their run", (unsigned long long)s.ranges_cut);
    if (s.unmapped && !t.unmapped)
        core_log(c, "core: virtual pools: an address in pages not mapped (in no pool)");
    t = s;
}

// The texture entries over the virtual pages [lo, hi) given to the table again, resolved through the map as it is now
static void virt_textures(CgCore *c, uint64_t lo, uint64_t hi) {
    for (auto &e : c->virt_tex) {
        const CgImage &o = e.second.img;
        if (o.addr >= hi || o.addr + (o.size ? o.size : 1) <= lo) continue;
        CgImage img = o;
        virt_resolve_image(c->virt, &img, &c->virt_st);
        const TexEntry *t = c->bt.texture(e.first);
        if (t && t->img.addr == img.addr) continue;
        c->bt.set_texture(e.first, &img, e.second.has_view ? &e.second.view : nullptr);
    }
}

// The virtual ranges changed: the back end's page table and the texture entries over them
static void virt_changed(CgCore *c, const std::vector<CgRange> &rs) {
    plat_mutex_lock_shared(&c->virt.lock);
    for (const CgRange &r : rs) {
        if (c->be && c->be->pool_map) c->be->pool_map(c->be->self, &c->virt, r.addr, r.size);
        virt_textures(c, r.addr, r.addr + r.size);
    }
    plat_mutex_unlock_shared(&c->virt.lock);
    virt_note(c);
}

int cg_core_pool_map(CgCore *c, const CgPoolMapping *m, int n) {
    core_drain_encode(c);
    plat_mutex_lock(&c->virt.lock);
    if (!c->virt.check(m, n)) {
        plat_mutex_unlock(&c->virt.lock);
        return 0;
    }
    std::vector<CgRange> rs;
    for (int i = 0; i < n; i++) c->virt.map(m[i]), rs.push_back(CgRange{m[i].vaddr, m[i].size});
    plat_mutex_unlock(&c->virt.lock);
    virt_changed(c, rs);
    return 1;
}

uint64_t cg_core_pool_resolve(CgCore *c, uint64_t addr, uint64_t size) {
    if (!__atomic_load_n(&c->virt_on, __ATOMIC_ACQUIRE)) return addr;   // (a game without virtual pools: no lock)
    plat_mutex_lock_shared(&c->virt.lock);
    uint64_t r = c->virt.resolve(addr, size);
    plat_mutex_unlock_shared(&c->virt.lock);
    return r;
}

int cg_core_pool_add_flags(CgCore *c, uint64_t addr, uint64_t size, uint32_t flags) {
    return cg_core_pool_add_prepared(c, addr, size, flags, nullptr);
}
void *cg_core_pool_prepare(CgCore *c, uint64_t addr, uint64_t size, uint32_t flags) {
    if ((flags & CG_POOL_VIRTUAL) || !c || !c->be || !c->be->pool_prepare) return nullptr;
    plat_mutex_lock_shared(&c->virt.lock);
    const bool live = c->pools.count(addr) != 0;   // (preparing would replace the live pool's map)
    plat_mutex_unlock_shared(&c->virt.lock);
    if (live) return nullptr;
    return c->be->pool_prepare(c->be->self, addr, size, flags);
}
int cg_core_pool_add_prepared(CgCore *c, uint64_t addr, uint64_t size, uint32_t flags, void *prepared) {
    core_drain_encode(c);
    if (flags & CG_POOL_VIRTUAL) {   // no memory of its own: the core's map alone
        plat_mutex_lock(&c->virt.lock);
        const bool same = c->virt.pool_add(addr, size, flags);
        plat_mutex_unlock(&c->virt.lock);
        if (!same)
            core_log(c, "core: virtual pool [%#llx,+%#llx) flags %#x: another one is registered at its base and stays as it is",
                     (unsigned long long)addr, (unsigned long long)size, flags);
        __atomic_store_n(&c->virt_on, 1, __ATOMIC_RELEASE);
        return 1;
    }
    plat_mutex_lock(&c->virt.lock);
    const auto [it, fresh] = c->pools.try_emplace(addr, CgCore::PoolReg{size, flags, 0});
    const CgCore::PoolReg reg = it->second;
    it->second.owners++;
    plat_mutex_unlock(&c->virt.lock);
    // (the back end keeps a live pool's entry and only releases what was prepared)
    if (c->be && (fresh || prepared)) c->be->pool_add(c->be->self, addr, size, flags, prepared);
    // Not made again with the new range: the live pool's images and device copy would go with the old entry. The pool
    // stays as its first owner made it, until the last one is removed.
    if (reg.size != size || reg.flags != flags)
        core_log(c, "core: pool [%#llx,+%#llx) flags %#x: [+%#llx) flags %#x is registered at its base and stays as it is",
                 (unsigned long long)addr, (unsigned long long)size, flags, (unsigned long long)reg.size, reg.flags);
    if (c->cfg.mem_mode == CG_MEM_IMPORT_STRICT && cg_core_fence_failed(c, 0)) {
        plat_mutex_lock(&c->virt.lock);
        if (auto failed = c->pools.find(addr); failed != c->pools.end() && !--failed->second.owners) c->pools.erase(failed);
        plat_mutex_unlock(&c->virt.lock);
        return 0;
    }
    return 1;
}
size_t cg_core_pool_add_group(CgCore *c, const CgRange *ranges, size_t count, uint32_t flags) {
    if (!c->be || !c->be->pool_add_group || count < 2 || !c->virt.pools.empty()) return 0;
    core_drain_encode(c);
    size_t n = c->be->pool_add_group(c->be->self, ranges, count, flags);
    if (n) {
        plat_mutex_lock(&c->virt.lock);
        for (size_t i = 0; i < n; ++i) {
            CgCore::PoolReg &reg = c->pools[ranges[i].addr];
            if (!reg.owners) reg = {ranges[i].size, flags, 0};
            reg.owners++;
        }
        plat_mutex_unlock(&c->virt.lock);
    }
    return n;
}
int cg_core_pool_add(CgCore *c, uint64_t addr, uint64_t size, int cpu_visible) {
    return cg_core_pool_add_flags(c, addr, size, cpu_visible ? CG_POOL_CPU_VISIBLE : 0u);
}
uint64_t cg_core_pool_remove_fence(CgCore *c, uint64_t addr) {
    core_drain_encode(c);
    plat_mutex_lock_shared(&c->virt.lock);
    const auto it = c->pools.find(addr);
    const bool shared = it != c->pools.end() && it->second.owners > 1;   // (the removal leaves it to its other owners)
    plat_mutex_unlock_shared(&c->virt.lock);
    if (shared) return 0;
    return c->be && c->be->pool_remove_fence ? c->be->pool_remove_fence(c->be->self, addr) : 0;
}
void cg_core_pool_remove(CgCore *c, uint64_t addr) { cg_core_pool_remove_after(c, addr, UINT64_MAX); }
void cg_core_pool_remove_after(CgCore *c, uint64_t addr, uint64_t fence) {
    core_drain_encode(c);
    std::vector<CgRange> rs;
    plat_mutex_lock(&c->virt.lock);
    if (const VirtMap::Pool *v = c->virt.pool_of(addr); v && v->addr == addr) {   // a virtual pool: its pages unmapped
        rs.push_back(CgRange{v->addr, v->size});
        const bool gone = c->virt.pool_remove(addr);
        plat_mutex_unlock(&c->virt.lock);
        if (gone) virt_changed(c, rs);
        return;
    }
    auto reg = c->pools.find(addr);
    if (reg != c->pools.end()) {
        if (--reg->second.owners) {
            plat_mutex_unlock(&c->virt.lock);
            return;
        }
        // virtual pages mapped to the pool go first (the game unmaps them before; if not, they reach nothing, not freed
        // memory)
        if (!c->virt.runs.empty()) c->virt.unmap_target(addr, addr + reg->second.size, &rs);
        c->pools.erase(reg);
    }
    plat_mutex_unlock(&c->virt.lock);
    if (!rs.empty()) virt_changed(c, rs);
    if (c->be) c->be->pool_remove(c->be->self, addr, fence);
}
void cg_core_written(CgCore *c, uint64_t addr, uint64_t size) {
    if (c->be) c->be->written(c->be->self, addr, size, false);
}

void cg_core_texels_written(CgCore *c, uint64_t addr, uint64_t size) {
    if (!c->be) return;
#ifdef __PROSPERO__
    plat_mutex_lock_shared(&c->virt.lock);
    for (uint64_t done = 0; done < size;) {
        uint64_t physical, len;
        const int state = c->virt.segment(addr + done, size - done, &physical, &len);
        if (!len) break;
        if (state != VirtMap::SEG_UNMAPPED)
            c->be->written(c->be->self, state == VirtMap::SEG_MAPPED ? physical : addr + done, len, true);
        done += len;
    }
    plat_mutex_unlock_shared(&c->virt.lock);
#else
    c->be->written(c->be->self, addr, size, true);
#endif
}
void cg_core_mirror_stats(CgCore *c, uint64_t *ranges, uint64_t *untracked) {
    core_drain_encode(c);
    *ranges = *untracked = 0;
    if (c->be && c->be->mirror_stats) c->be->mirror_stats(c->be->self, ranges, untracked);
}
void cg_core_memory_changing(CgCore *c, uint64_t addr, uint64_t size) {
    if (c && c->be && c->be->memory_changing) c->be->memory_changing(c->be->self, addr, size);
}

int cg_core_write_back(CgCore *c, uint64_t addr, uint64_t size) {
    if (!size || !c || !c->be || !c->be->write_back) return 1;
    core_drain_encode(c);
    return c->be->write_back(c->be->self, addr, size);
}

int cg_core_may_access_import(CgCore *c, uint64_t addr, uint64_t size) {
    return c->be && c->be->may_access_import && c->be->may_access_import(c->be->self, addr, size);
}

uint64_t cg_core_import_begin(CgCore *c) {
    return c->be && c->be->import_begin ? c->be->import_begin(c->be->self) : 0;
}
void cg_core_import_end(CgCore *c, uint64_t epoch) {
    if (c->be && c->be->import_end) c->be->import_end(c->be->self, epoch);
}
int cg_core_import_probe(CgCore *c, uint64_t epoch, uint64_t addr, uint64_t size) {
    return c->be && c->be->import_probe ? c->be->import_probe(c->be->self, epoch, addr, size) : 0;
}

int cg_core_import_access_enabled(const CgCore *c) {
    return c->be && c->be->import_cpu_access;
}
int cg_core_import_copy_hazard(const CgCore *c, uint64_t addr, uint64_t size) {
    return c->be && c->be->import_copy_hazard ? c->be->import_copy_hazard(c->be->self, addr, size) : -1;
}
int cg_core_import_copy_hazard_detail(const CgCore *c, uint64_t addr, uint64_t size) {
    return c->be && c->be->import_copy_hazard_detail ? c->be->import_copy_hazard_detail(c->be->self, addr, size)
                                                     : cg_core_import_copy_hazard(c, addr, size);
}

void cg_core_import_copy_write_back(CgCore *c, uint64_t addr, uint64_t size, CgRange *owned) {
    if (c->be && c->be->import_copy_write_back) c->be->import_copy_write_back(c->be->self, addr, size, owned);
}

int cg_core_import_cpu_access(CgCore *c, uint64_t addr, uint64_t size, int write) {
    return !c->be || !c->be->import_cpu_access || c->be->import_cpu_access(c->be->self, addr, size, write != 0);
}

uint64_t cg_core_gpu_images(CgCore *c, CgCoreImageFn fn, void *u, uint64_t *skipped) {
    core_drain_encode(c);
    if (skipped) *skipped = 0;
    return c->be && c->be->gpu_images ? c->be->gpu_images(c->be->self, fn, u, skipped) : 0;
}
int cg_core_restore_image(CgCore *c, const CgImage *img, uint32_t levels, const uint8_t *texels, uint64_t n) {
    core_drain_encode(c);
    return c->be && c->be->restore_image ? c->be->restore_image(c->be->self, img, levels, texels, n) : 0;
}

uint64_t cg_core_gpu_pools(CgCore *c, CgCorePoolFn fn, void *u) {
    core_drain_encode(c);
    return c->be && c->be->gpu_pools ? c->be->gpu_pools(c->be->self, fn, u) : 0;
}
int cg_core_pool_restore(CgCore *c, uint64_t pool, uint64_t offset, const uint8_t *bytes, uint64_t n) {
    core_drain_encode(c);
    return c->be && c->be->pool_restore ? c->be->pool_restore(c->be->self, pool, offset, bytes, n) : 0;
}

int cg_core_may_write_back(CgCore *c, uint64_t addr, uint64_t size) {
    if (!c->be || !c->be->write_back) return 0;
    return c->be->may_write_back ? c->be->may_write_back(c->be->self, addr, size) : 1;
}

int cg_core_may_invalidate(CgCore *c, uint64_t addr, uint64_t size) {
    if (!c->be || !c->be->write_back || !size || size > UINT64_MAX - addr) return 0;
    return c->encoding.load(std::memory_order_acquire) || cg_core_may_write_back(c, addr, size) ||
           (c->be->may_readback && c->be->may_readback(c->be->self, addr, size));
}

void cg_core_texture(CgCore *c, uint32_t id, const CgImage *img, const CgView *view) {
    core_drain_encode(c);
    if (c->virt.pools.empty()) {
        if (!c->virt_tex.empty()) c->virt_tex.erase(id);   // (an entry of a virtual pool that is gone)
        c->bt.set_texture(id, img, view);
        return;
    }
    // an entry over a virtual pool: kept as given, and resolved now and whenever its pages are mapped again
    if (!img || !c->virt.has(img->addr)) {
        if (!c->virt_tex.empty()) c->virt_tex.erase(id);
        c->bt.set_texture(id, img, view);
        return;
    }
    CgCore::VirtTex &e = c->virt_tex[id];
    e.img = *img, e.has_view = view != nullptr;
    if (view) e.view = *view;
    CgImage r = *img;
    plat_mutex_lock_shared(&c->virt.lock);
    virt_resolve_image(c->virt, &r, &c->virt_st);
    plat_mutex_unlock_shared(&c->virt.lock);
    c->bt.set_texture(id, &r, view);
    virt_note(c);
}
void cg_core_sampler(CgCore *c, uint32_t id, const CgSampler *s) {
    core_drain_encode(c);
    c->bt.set_sampler(id, s);
}

uint32_t cg_core_program(CgCore *c, const CgStageCode *stages, int n) { return programs_add(c->progs, stages, n); }
void cg_core_depth_mode(CgCore *c, int near_is_zero) { programs_depth_mode(c->progs, near_is_zero); }
void cg_core_program_release(CgCore *c, uint32_t program) { programs_release(c->progs, program); }

uint64_t cg_core_submit(CgCore *c, const void *const *recs, const size_t *bytes, int n) {
    return cg_core_submit_at(c, recs, bytes, n, 0);
}

void cg_core_queue_observers(CgCore *c, unsigned effects) { c->queue_observers = effects; }

uint64_t cg_core_submit_at(CgCore *c, const void *const *recs, const size_t *bytes, int n, uint64_t admission_ns) {
    return cg_core_submit_at_hint(c, recs, bytes, n, admission_ns, nullptr, nullptr);
}

uint64_t cg_core_submit_at_hint(CgCore *c, const void *const *recs_in, const size_t *bytes_in, int n, uint64_t admission_ns,
                                const size_t *const *transfer_offsets, const size_t *transfer_counts) {
    const bool measure = import_stats_enabled && c->total.frames % (uint64_t)c->cfg.log_every == 0;
    const uint64_t start = measure ? plat_now_ns() : 0;
    core_drain_encode(c);
    Ps5CpuScope cpu(PS5_CPU_ENCODE);
    const uint64_t v = ++c->fence;
    const unsigned observers = ps5_submit_optimizations ? std::exchange(c->queue_observers, 0) : 0;
    if (c->ticket_trace) {
        const uint64_t now = plat_now_ns();
        c->ticket_trace->admit(v, admission_ns ? admission_ns : now, now);
    }
    if (c->submit_window) {
        submit_sample = &c->submit_window->frames[c->submit_window->count];
        submit_sample->since = plat_now_ns();
        submit_sample->previous_handle_pool = UINT64_MAX;
    }
    if (c->residency && c->be && c->be->checkpoint_usage && v % 128 == 0)
        c->be->checkpoint_usage(c->be->self);
    {
        WaitTiming timing("program_summaries");
        programs_summaries(c->progs, c->batch_programs, c->summary_revision);
    }
    BuildEnv env = {&c->bt, c->batch_programs.data(), c->batch_programs.size(), c->cfg.no_target_merge, c->cfg.no_hoist, c->cfg.no_clear_load,
                    c->cfg.no_version, 0, 0, c->be ? cpu_bytes : nullptr, c->be, c->cfg.no_clear_fold, c->cfg.no_handles, submit_profiler()};
    static const bool skip_feedback_count = [] {
        const char *setting = getenv("CG_PASS_SKIP_FEEDBACK");
        return setting ? atoi(setting) != 0 : ps5_submit_optimizations;
    }();
    env.skip_feedback_count = skip_feedback_count;
    env.transfer_offsets = transfer_offsets;
    env.transfer_counts = transfer_counts;
    if (c->be && c->be->cpu_handle_range) env.cpu_handle_range = cpu_handle_range;
    int slot = c->scratch_slot;
    if (c->scratch) {   // this batch's scratch window, once the batch that had it last is done
        if (!c->lazy_scratch && c->scratch_fence[slot]) {
            WaitTiming timing("scratch_slot", c->scratch_fence[slot], v - 1, 0, slot);
            c->be->fence_wait(c->be->self, c->scratch_fence[slot], UINT64_MAX);
        }
        env.scratch_lo = SCRATCH_BASE + (uint64_t)slot * SCRATCH_SLOT_BYTES;
        env.scratch_hi = env.scratch_lo + SCRATCH_SLOT_BYTES;
        if (c->lazy_scratch) {
            env.scratch_user = c;
            env.prepare_scratch = [](void *user) {
                auto *core = static_cast<CgCore *>(user);
                const int slot = core->scratch_slot;
                const uint64_t last = core->scratch_fence[slot];
                if (last) {
                    WaitTiming timing("scratch_slot", last, core->fence.load(std::memory_order_relaxed) - 1, 0, slot);
                    if (core->be->fence_wait(core->be->self, last, UINT64_MAX) <= 0 &&
                        core->be->fence_done(core->be->self) < last) {
                        // Earlier parts of a failed batch can still be using this slot.
                        core->scratch_slot = (slot + 1) % SCRATCH_SLOTS;
                        return false;
                    }
                }
                return core->be->scratch_prepare(core->be->self, SCRATCH_BASE + slot * SCRATCH_SLOT_BYTES,
                                                 SCRATCH_SLOT_BYTES);
            };
        }
    } else if (!c->be && !c->cfg.no_version) {   // no device: the schedule is still formed with versions
        env.scratch_lo = SCRATCH_BASE, env.scratch_hi = SCRATCH_BASE + SCRATCH_SLOT_BYTES;
    }
    const void *const *recs = recs_in;
    const size_t *bytes = bytes_in;
    const bool virtual_pools = __atomic_load_n(&c->virt_on, __ATOMIC_ACQUIRE);
    if (virtual_pools) {
        WaitTiming timing("virtual_resolve");
        plat_mutex_lock_shared(&c->virt.lock);
        if (!c->virt.pools.empty()) {
            c->virt_recs.assign(recs_in, recs_in + n), c->virt_bytes.assign(bytes_in, bytes_in + n);
            virt_resolve_recs(c->virt, c->virt_recs.data(), c->virt_bytes.data(), n, &c->virt_bufs, &c->virt_st);
            recs = c->virt_recs.data(), bytes = c->virt_bytes.data();
            env.transfer_offsets = nullptr;
            if (!c->virt.runs.empty()) env.virt = &c->virt;
        }
    }
    uint64_t pass_ns = 0, handle_words = 0;
    if (measure) env.handle_words = &handle_words;
    {
        ImportFrameTimer timer(measure ? &pass_ns : nullptr);
        SubmitPhase phase(SM_PASS);
        build_passes(env, &c->bstate, recs, bytes, n, &c->sched);
    }
    if (virtual_pools) {
        plat_mutex_unlock_shared(&c->virt.lock);
        virt_note(c);
    }
    Schedule &s = c->sched;
    CgCoreFrameStats &f = c->frame;
    f.submits++;
    for (int i = 0; i < n; i++) f.records += bytes[i];
    f.passes += s.passes.size() - s.passes_elided, f.draws += s.draws, f.clears_load += s.clears_load, f.clears_in_pass += s.clears_in_pass;
    f.dispatches += s.dispatches, f.transfers += s.transfers, f.target_binds += s.target_binds;
    f.target_merges += s.target_merges, f.hoisted += s.hoisted, f.splits_dep += s.splits_dep;
    f.splits_feedback += s.feedback_draws, f.splits_barrier += s.splits_barrier, f.splits_other += s.splits_other, f.load_bytes += s.load_bytes;
    f.store_bytes += s.store_bytes, f.range_merges += s.range_merges;
    f.stores_kept += s.stores_kept, f.store_kept_bytes += s.store_kept_bytes;
    f.versions += s.versions, f.version_draws += s.version_draws, f.version_writebacks += s.version_writebacks;
    f.version_bytes += s.version_bytes, f.version_grows += s.version_grows, f.version_full += s.version_full;
    f.index_bounds += s.index_bounds, f.handle_draws += s.handle_draws, f.handle_unknown += s.handle_unknown;
    f.clears_folded += s.clears_folded;
    if (c->scratch && s.scratch_used) c->scratch_fence[slot] = v, c->scratch_slot = (slot + 1) % SCRATCH_SLOTS;
    if (c->be) {
        Batch &b = c->batch;
        b = {};
        b.s = &s, b.bt = &c->bt, b.progs = c->progs, b.manifest = c->draw_manifest, b.sync = c->cfg.sync_pipelines, b.fence = v;
        b.queue_observers = observers;
        b.profile_import = measure;
        if (measure) {
            b.import_frame[IF_SUBMIT_FRONT] = plat_now_ns() - start;
            b.import_frame[IF_BUILD_PASSES] = pass_ns;
            b.import_frame[IF_PASS_HANDLE_WORDS] = handle_words;
        }
        b.trace = c->cfg.dump_frame && c->cfg.dump_frame == c->total.frames + 1;
        c->encoding.store(true, std::memory_order_release);
        if (!c->be->execute(c->be->self, b)) {
            if (b.trace) dump_passes(c, f.submits);
            add_batch_stats(c, b);
            c->encoding.store(false, std::memory_order_release);
        }
    } else {
        if (c->ticket_trace) {
            const uint64_t now = plat_now_ns();
            c->ticket_trace->recorded(v, now);
            c->ticket_trace->issued(v, 0, now, now, 0, now, true);
        }
        c->fence_cpu = v;
    }
    if (submit_sample) {
        submit_sample->enter(SM_SUBMIT);
        submit_sample = nullptr;
    }
    return v;
}

uint64_t cg_core_fence_done(CgCore *c) {
    uint64_t done = c->be ? c->be->fence_done(c->be->self) : c->fence_cpu.load();
    if (c->ticket_trace && !c->be) c->ticket_trace->gpu(done);
    return done;
}
int cg_core_fence_wait(CgCore *c, uint64_t value, uint64_t timeout_ns) {
    return c->be ? c->be->fence_wait(c->be->self, value, timeout_ns) : value <= cg_core_fence_done(c);
}
#ifndef __PROSPERO__
int cg_core_fence_issue_pending(CgCore *, uint64_t) { return 0; }
#endif
int cg_core_fence_failed(CgCore *c, uint64_t value) {
    return c->be && c->be->fence_failed && c->be->fence_failed(c->be->self, value);
}
void cg_core_guest_timing(CgCore *c, CgCoreGuestTiming kind, uint64_t ns) {
    if (c->ticket_trace && kind >= CG_GUEST_SUBMIT && kind <= CG_SURFACE_ACQUIRE)
        c->ticket_trace->sample((SubmitTrace::Metric)((int)SubmitTrace::GUEST_SUBMIT + (int)kind), ns);
}
void cg_core_submit_returned(CgCore *c, uint64_t value) {
    if (c->ticket_trace) c->ticket_trace->returned(value);
}
void cg_core_effects_published(CgCore *c, uint64_t value) {
    if (c->ticket_trace) c->ticket_trace->effects(value);
}
void cg_core_finish(CgCore *c) { cg_core_finish_checked(c); }

int cg_core_finish_checked(CgCore *c) {
    const bool retired = !c->be || !c->be->quiesce || c->be->quiesce(c->be->self);
    cg_core_fence_done(c);
    return retired;
}
uint32_t cg_core_counter_results(CgCore *c, uint64_t fence, uint64_t *out, uint32_t max) {
    return c->be && c->be->counter_results ? c->be->counter_results(c->be->self, fence, out, max) : 0;
}
const char *cg_core_upscaler(CgCore *c) { return c->be && c->be->upscaler ? c->be->upscaler(c->be->self) : nullptr; }
int cg_core_upscale_sizes(CgCore *c, int method, uint32_t out_w, uint32_t out_h, uint32_t sizes[6]) {
    return c->be && c->be->upscale_sizes ? c->be->upscale_sizes(c->be->self, method, out_w, out_h, sizes) : 0;
}

static void add_stats(CgCoreFrameStats *t, const CgCoreFrameStats &f) {
    uint64_t *a = (uint64_t *)t;
    const uint64_t *b = (const uint64_t *)&f;
    for (size_t i = 0; i < sizeof f / 8; i++) a[i] += b[i];
}

static void pool_scan_profile(CgCore *c, const SubmitWindow &w) {
    std::vector<size_t> lengths;
    for (const auto &frame : w.frames)
        lengths.insert(lengths.end(), frame.pool_scan_lengths.begin(), frame.pool_scan_lengths.end());
    if (lengths.empty()) return;
    std::sort(lengths.begin(), lengths.end());
    const size_t n = lengths.size();
    const double median = (lengths[(n - 1) / 2] + lengths[n / 2]) / 2.0;
    core_log(c, "core: pool image slots per submit frames %llu-%llu: %zu submits min %zu median %.1f p95 %zu max %zu",
             (unsigned long long)(c->total.frames + 2 - w.count), (unsigned long long)(c->total.frames + 1),
             n, lengths.front(), median, lengths[(n * 95 + 99) / 100 - 1], lengths.back());
}

static void wait_events(CgCore *c, SubmitSample &sample) {
    const auto frame = (unsigned long long)(c->total.frames + 1);
    char line[896];
    for (size_t i = 0; i < sample.waits.size();) {
        int used = 0;
        for (unsigned n = 0; i < sample.waits.size() && n < 6; ++n, ++i) {
            const auto &e = sample.waits[i];
            used += snprintf(line + used, sizeof line - used, " %s,%u,%llu,%llu,%llu,%llu,%llu",
                             e.site, (unsigned)e.phase, (unsigned long long)e.ns, (unsigned long long)e.target,
                             (unsigned long long)e.newest, (unsigned long long)e.observed, (unsigned long long)e.part);
        }
        core_log(c, "core: wait events frame %llu:%s", frame, line);
    }
    if (sample.dropped_waits)
        core_log(c, "core: wait events frame %llu dropped %llu", frame, (unsigned long long)sample.dropped_waits);
    sample.waits.clear();
    sample.dropped_waits = 0;
}

static void sink_profile(CgCore *c, const SubmitWindow &w) {
    std::map<SinkSite, SinkHit> totals;
    for (const auto &frame : w.frames)
        for (const auto &[site, hit] : frame.sink_sites) {
            auto &sum = totals[site];
            sum.count += hit.count;
            if (!sum.address) sum.address = hit.address;
        }
    std::vector<decltype(totals)::const_iterator> top;
    for (auto it = totals.cbegin(); it != totals.cend(); ++it) top.push_back(it);
    const auto end = top.begin() + std::min<size_t>(top.size(), 12);
    std::partial_sort(top.begin(), end, top.end(), [](auto a, auto b) {
        return a->second.count != b->second.count ? a->second.count > b->second.count : a->first < b->first;
    });
    for (auto it = top.begin(); it != end; ++it) {
        const auto &[site, hit] = **it;
        const auto &[program, stage, bank, offset, miss, readonly] = site;
        core_log(c, "core: storage sinks frames %llu-%llu: %llu program %u stage %d c%u+%#x %s %s guest_addr_sample=%#llx",
                 (unsigned long long)(c->total.frames + 2 - w.count), (unsigned long long)(c->total.frames + 1),
                 (unsigned long long)hit.count, program, stage, bank, offset, storage_miss_name(miss),
                 readonly ? "read-only" : "possibly-writable", (unsigned long long)hit.address);
    }
}

static void submit_profile_frame(CgCore *c) {
    SubmitWindow &w = *c->submit_window;
    if (wait_profile_enabled) {
        SubmitSample &f = w.frames[w.count];
        wait_events(c, f);
        static const char *const sites[UD_COUNT] = {
            "readback_merge", "pool_reclaim", "spares", "overlap_scan", "staging", "memcpy", "image_marks", "copy_record"
        };
        char line[512];
        int used = 0;
        for (unsigned i = 0; i < UD_COUNT; ++i)
            used += snprintf(line + used, sizeof line - used, " %s,%llu,%llu", sites[i],
                             (unsigned long long)f.upload[i].count, (unsigned long long)f.upload[i].ns);
        core_log(c, "core: upload detail frame %llu: phases %llu,%llu,%llu,%llu,%llu,%llu bytes %llu runs %llu%s "
                 "watch_upload_batches %llu watch_pools_queried %llu watch_upload_bytes %llu",
                 (unsigned long long)(c->total.frames + 1), (unsigned long long)f.value[SM_PASS],
                 (unsigned long long)f.value[SM_WATCH], (unsigned long long)f.value[SM_UPLOAD],
                 (unsigned long long)f.value[SM_PREPARE], (unsigned long long)f.value[SM_ENCODE],
                 (unsigned long long)f.value[SM_SUBMIT], (unsigned long long)f.value[SM_COPY_BYTES],
                 (unsigned long long)f.value[SM_UPLOAD_RUNS], line, (unsigned long long)f.watch_upload_batches,
                 (unsigned long long)f.watch_upload_pools, (unsigned long long)f.watch_upload_bytes);
    }
    if (++w.count != SubmitWindow::N) return;
    sink_profile(c, w);
    uint64_t watch_batches = 0, watch_pools = 0, watch_bytes = 0;
    for (const SubmitSample &frame : w.frames) {
        watch_batches += frame.watch_upload_batches;
        watch_pools += frame.watch_upload_pools;
        watch_bytes += frame.watch_upload_bytes;
    }
    core_log(c, "core: watch upload frames %llu-%llu: batches %llu pools_queried %llu pools_per_batch %.2f bytes %llu",
             (unsigned long long)(c->total.frames + 2 - w.count), (unsigned long long)(c->total.frames + 1),
             (unsigned long long)watch_batches, (unsigned long long)watch_pools,
             watch_batches ? (double)watch_pools / watch_batches : 0.0, (unsigned long long)watch_bytes);
    static const char *const names[] = {
        "pass_ms", "write_watch_ms", "upload_ms", "prepare_ms", "encode_ms", "submit_wait_other_ms",
        "stage_inline", "stage_emu", "stage_emu_sink", "stage_emu_pull", "stage_emu_gs",
        "storage_sink_read_only", "storage_sink_possibly_writable", "storage_sink_shared", "storage_sink_shared_unresolved",
        "storage_sink_zero_bytes",
        "stage_update", "stage_realign", "stage_astc", "stage_texture",
        "stage_mirror", "stage_readback", "stage_fast", "timeline_polls", "mirror_runs", "mirror_copy_calls",
        "mirror_regions", "mirror_bytes", "watch_calls", "watch_MiB", "program_locks",
        "vertex_layout_rebuilds", "vertex_streams_resolved", "vertex_streams_changed", "vertex_bind_calls",
        "set0_pushes", "set0_push_writes", "set0_push_repeated_writes", "set0_pushes_elidable",
        "set0_pushes_emitted", "set0_push_writes_emitted", "set0_pushes_skipped",
        "pool_log_appended", "pool_log_replayed", "pool_replay_unique", "pool_replay_default_skips",
        "pool_replay_same", "pool_replay_elements", "pool_replay_writes", "pool_set_rotations", "pool_driver_update_ms",
        "set0_allocated", "set0_allocated_writes", "set0_allocated_repeated_writes", "set0_allocated_identical",
        "update_copies", "update_bytes", "update_readbacks", "update_groups_eligible", "update_copies_elidable",
        "manifest_draw_key_checks", "manifest_draw_collection_disabled",
        "uniform_gap_hits", "uniform_overlap_searches", "uniform_gap_invalidations",
        "handle_word_loads", "handle_pool_searches", "handle_same_pool",
        "parts", "part_work", "part_work_peak", "part_encode_peak_ms",
        "pass_readset_eligible_draws", "pass_readset_skipped", "pass_readset_adds", "pass_writeset_adds", "gpu_writeset_adds",
        "pass_readset_closest", "pass_writeset_closest", "gpu_writeset_closest",
        "part_pass_cuts", "part_in_pass_cuts", "part_staging_cuts", "part_cuts_240", "part_cuts_512", "part_cuts_1024",
        "queue_call_ms", "first_queue_ms", "first_queue_count", "part_gpu_gap_ms", "part_gpu_gaps", "batch_gpu_gap_ms", "batch_gpu_gaps",
        "program_lookup_bind", "program_lookup_ready", "program_lookup_dynamic", "program_lookup_gs_scan",
        "program_lookup_gs_draw", "program_lookup_dispatch", "program_lookup_mesh", "program_lookup_pass_profile",
        "program_lookup_snapshot", "program_lookup_watch", "program_lookup_mirror_prepare",
        "program_lookup_shader_access", "program_lookup_pipeline_build", "program_lookup_other",
        "program_lock_summaries", "program_lock_build_wait", "program_lock_other", "vertex_vattr_same",
        "vertex_vattr_changed", "vertex_vstream_same", "vertex_vstream_changed", "vertex_layout_reset",
        "vertex_layout_inputs", "vertex_layout_changed", "vertex_layout_identical", "vertex_layout_vbuf_only",
        "pool_img_scan_submits", "pool_img_scan_slots", "pool_img_scan_peak_per_submit", "pool_img_scan_dirty",
        "prepare_image_get", "prepare_image_repeat", "prepare_image_elided", "begin_image_get",
        "begin_image_prepared", "begin_image_repeat", "begin_view_get", "begin_view_repeat",
        "gs_prestep_passes_scanned", "gs_prestep_passes_skipped", "gs_prestep_passes_with_emulation",
        "encode_mirror_scratch_buffers_grown", "encode_attachment_scratch_buffers_grown", "readback_scratch_buffers_grown",
    };
    static_assert(sizeof names / sizeof *names == SM_POOL_RECORDER_READY);
    for (int m = 0; m < SM_POOL_RECORDER_READY; m++) {
        uint64_t samples[SubmitWindow::N], sum = 0;
        for (int i = 0; i < w.count; i++) sum += (samples[i] = w.frames[i].value[m]);
        std::sort(samples, samples + w.count);
        const bool time = m <= SM_SUBMIT || m == SM_PART_ENCODE_PEAK || m == SM_QUEUE_NS ||
                          m == SM_FIRST_QUEUE_NS || m == SM_GPU_GAP_NS || m == SM_GPU_BATCH_GAP_NS || m == SM_POOL_UPDATE_NS;
        double unit = time ? 1e6 : m == SM_WATCH_BYTES ? 1048576.0 : 1.0;
        core_log(c, "core: submit profile frames %llu-%llu: %s mean %.3f median %.3f p95 %.3f max %.3f",
                 (unsigned long long)(c->total.frames + 2 - w.count), (unsigned long long)(c->total.frames + 1),
                 names[m], sum / unit / w.count, (samples[59] / unit + samples[60] / unit) / 2,
                 samples[113] / unit, samples[119] / unit);
    }
    uint64_t counts[SM_COUNT - SM_POOL_RECORDER_READY] = {};
    const SubmitSample *wait_sample = nullptr, *gpu_sample = nullptr;
    for (const SubmitSample &frame : w.frames) {
        for (int m = SM_POOL_RECORDER_READY; m < SM_COUNT; ++m)
            counts[m - SM_POOL_RECORDER_READY] += frame.value[m];
        if (!wait_sample && frame.readback_wait_range.size) wait_sample = &frame;
        if (!gpu_sample && frame.readback_gpu_range.size) gpu_sample = &frame;
    }
    auto count = [&](SubmitMetric metric) { return (unsigned long long)counts[metric - SM_POOL_RECORDER_READY]; };
    const auto last_frame = (unsigned long long)(c->total.frames + 1);
    core_log(c, "core: descriptor waits through frame %llu: recorder_ready %llu recorder_bypassed %llu "
                "set_waits %llu fifo_waits %llu rotation_waits %llu",
             last_frame, count(SM_POOL_RECORDER_READY), count(SM_POOL_RECORDER_BYPASS), count(SM_POOL_RECORDER_WAIT),
             count(SM_POOL_RECORDER_FULL_WAIT), count(SM_POOL_ROTATION_WAIT));
    const CgRange gpu_range = gpu_sample ? gpu_sample->readback_gpu_range : CgRange{};
    const CgRange wait_range = wait_sample ? wait_sample->readback_wait_range : CgRange{};
    core_log(c, "core: readback overlap through frame %llu: gpu_runs %llu gpu_bytes %llu exact_pages %llu "
                "part_waits %llu batch_waits %llu cpu_read_waits %llu changed %llu unordered %llu coarse %llu "
                "gpu_sample %#llx+%#llx wait_sample %#llx+%#llx batch %llu part %llu",
             last_frame, count(SM_RB_GPU_RUNS), count(SM_RB_GPU_BYTES), count(SM_RB_EXACT_PAGES),
             count(SM_RB_PART_WAIT), count(SM_RB_BATCH_WAIT), count(SM_RB_CPU_WAIT), count(SM_RB_CHANGED),
             count(SM_RB_UNORDERED), count(SM_RB_COARSE), (unsigned long long)gpu_range.addr,
             (unsigned long long)gpu_range.size, (unsigned long long)wait_range.addr, (unsigned long long)wait_range.size,
             (unsigned long long)(wait_sample ? wait_sample->readback_wait_batch : 0),
             (unsigned long long)(wait_sample ? wait_sample->readback_wait_part : 0));
    pool_scan_profile(c, w);
    for (unsigned copy = 0; copy < POOL_SET_LIMIT; copy++) {
        uint64_t replayed = 0;
        for (int i = 0; i < w.count; i++) replayed += w.frames[i].pool_replayed_by_copy[copy];
        if (replayed)
            core_log(c, "core: submit profile frames %llu-%llu: pool copy %u replayed %llu log entries",
                     (unsigned long long)(c->total.frames + 2 - w.count), (unsigned long long)(c->total.frames + 1),
                     copy, (unsigned long long)replayed);
    }
    if (c->be && c->be->pool_retire_stats) {
        const PoolRetireStats r = c->be->pool_retire_stats(c->be->self);
        core_log(c, "core: submit profile pool retirement through frame %llu: blocking waits %llu (%.3f ms), "
                    "deferred %llu, pending %zu, peak %zu, upload waits %llu (%.3f ms), "
                    "snapshot fallback waits %llu (%.3f ms)",
                 (unsigned long long)(c->total.frames + 1), (unsigned long long)r.waits, r.wait_ns / 1e6,
                 (unsigned long long)r.deferred, r.pending, r.peak,
                 (unsigned long long)r.upload_waits, r.upload_wait_ns / 1e6,
                 (unsigned long long)r.mapping_waits, r.mapping_wait_ns / 1e6);
    }
    for (auto &frame : w.frames) {
        auto waits = std::move(frame.waits);
        auto scan_lengths = std::move(frame.pool_scan_lengths);
        frame = {};
        frame.waits = std::move(waits);
        scan_lengths.clear();
        frame.pool_scan_lengths = std::move(scan_lengths);
    }
    w.count = 0;
}

void cg_core_present_acquire(CgCore *c) {
    cg_core_present_acquire_timed(c, nullptr);
}

void cg_core_present_acquire_timed(CgCore *c, CgCorePresentTiming *timing) {
    if (c && c->be && c->be->present_acquire) {
        if (wait_profile_enabled) present_wait_sample = &c->present_waits;
        c->be->present_acquire(c->be->self, timing);
        present_wait_sample = nullptr;
    }
}

void cg_core_present(CgCore *c, const CgImage *img, const int crop[4]) {
    cg_core_present_timed(c, img, crop, nullptr);
}

void cg_core_present_feedback(CgCore *c) {
    if (c && c->be && c->be->present_feedback) c->be->present_feedback(c->be->self);
}

void cg_core_present_timed(CgCore *c, const CgImage *img, const int crop[4], CgCorePresentTiming *timing) {
    cg_core_present_requested(c, img, crop, nullptr, timing);
}

void cg_core_present_requested(CgCore *c, const CgImage *img, const int crop[4],
                               const CgCorePresentRequest *request, CgCorePresentTiming *timing) {
    core_drain_encode(c);
    CgImage vimg;
    if (img && c->virt.has(img->addr)) {
        vimg = *img;
        plat_mutex_lock_shared(&c->virt.lock);
        virt_resolve_image(c->virt, &vimg, nullptr);
        plat_mutex_unlock_shared(&c->virt.lock);
        img = &vimg;
    }
    if (c->be && img) {
        if (wait_profile_enabled) present_wait_sample = &c->present_waits;
        c->be->present(c->be->self, img, crop, request, timing);
        present_wait_sample = nullptr;
    }
    if (c->be && c->be->frame_stats) c->be->frame_stats(c->be->self, c->total.frames + 1);
    if (wait_profile_enabled) wait_events(c, c->present_waits);
    if (c->ticket_trace)
        c->ticket_trace->present(c->fence, [](void *p, const char *s) { core_log((CgCore *)p, "%s", s); }, c);
    CgCoreFrameStats &f = c->frame;
    if (c->submit_window) submit_profile_frame(c);
    f.frames = 1;
    uint64_t now = plat_now_ns();
    if (c->present_ns) {
        uint64_t gap = now - c->present_ns;
        c->gap_current = gap;
        c->gap_sum += gap, c->gap_n++, c->gap_max = gap > c->gap_max ? gap : c->gap_max;
        if (gap > 25000000) c->gap_long++, c->run_long++;   // a frame over 25 ms: a missed 60 Hz refresh at least
    }
    c->present_ns = now;
    manifest_flush(c->manifest, 0);
    programs_counts(c->progs, &f.pipelines_ready, &f.pipelines_pending, &f.shaders_failed);
    c->last = f;
    uint64_t ready = f.pipelines_ready, pending = f.pipelines_pending, failed = f.shaders_failed;
    f.pipelines_ready = f.pipelines_pending = f.shaders_failed = 0;
    add_stats(&c->total, f);
    if (c->be && c->total.frames % 600 == 0) {
        core_log(c, "core: last 600 frames: %llu draws skipped, %llu dispatches skipped",
                 (unsigned long long)c->skipped_draws, (unsigned long long)c->skipped_dispatches);
        c->skipped_draws = c->skipped_dispatches = 0;
    }
    c->total.pipelines_ready = ready, c->total.pipelines_pending = pending, c->total.shaders_failed = failed;
    if (c->total.frames % (uint64_t)c->cfg.log_every == 1 || c->cfg.log_every == 1) {
        const CgCoreFrameStats &l = c->last;
        char refresh[320] = {};
        if (c->strict_texture_refresh) {
            static const char *labels[] = {"other", "shader", "cpu-mark", "gpu-write", "writeback", "merge"};
            static_assert(std::size(labels) == TEX_CAUSE_COUNT);
            int at = snprintf(refresh, sizeof refresh, " texture refresh (count/MiB):");
            for (unsigned i = 0; i < TEX_CAUSE_COUNT; ++i) {
                const auto &r = c->texture_refresh[i];
                at += snprintf(refresh + at, sizeof refresh - at, " %s=%llu/%.2f", labels[i],
                               (unsigned long long)r.count, r.bytes / 1048576.0);
            }
            snprintf(refresh + at, sizeof refresh - at, " unchanged-mips=%llu;", (unsigned long long)c->texture_unchanged);
        }
        core_log(c,
                 "core: frame %llu: %llu passes, %llu draws (%llu skipped), %llu set-targets (%llu merged), %llu "
                 "transfers (%llu hoisted), splits %llu dep %llu barrier %llu other, handles read for %llu draws (%llu not), %llu feedback draws, clears %llu as load %llu "
                 "in pass %llu folded, versions %llu (%llu draws, %llu grown, %llu back, %.2f MiB, %llu refused: scratch full), %llu draws bounded by their indices, attachments %.2f MiB loaded %.2f MiB stored (%llu kept: %.2f MiB not stored), barriers %llu (%llu left out), GPU %.3f ms, uploads %.2f MiB (%llu pages, %llu textures "
                 "%.2f MiB, %llu ASTC levels transcoded: %llu as BC, %llu from the cache, %.2f ms),%s pipelines: %llu draws waited, "
                 "%llu drawn by a stand-in, %.2f ms getting them, geometry emulated: %llu draws (%llu primitives, %llu not made), programs %llu ready %llu pending %llu failed, %llu submits; presents %.2f ms apart on "
                 "average, %.2f ms the longest, %llu over 25 ms (%llu in the run)",
                 (unsigned long long)c->total.frames, (unsigned long long)l.passes, (unsigned long long)l.draws,
                 (unsigned long long)l.draws_skipped, (unsigned long long)l.target_binds,
                 (unsigned long long)l.target_merges, (unsigned long long)l.transfers, (unsigned long long)l.hoisted,
                 (unsigned long long)l.splits_dep, (unsigned long long)l.splits_barrier, (unsigned long long)l.splits_other,
                 (unsigned long long)l.handle_draws, (unsigned long long)l.handle_unknown,
                 (unsigned long long)l.splits_feedback, (unsigned long long)l.clears_load,
                 (unsigned long long)l.clears_in_pass, (unsigned long long)l.clears_folded, (unsigned long long)l.versions,
                 (unsigned long long)l.version_draws, (unsigned long long)l.version_grows,
                 (unsigned long long)l.version_writebacks,
                 l.version_bytes / 1048576.0, (unsigned long long)l.version_full, (unsigned long long)l.index_bounds, l.load_bytes / 1048576.0, l.store_bytes / 1048576.0,
                 (unsigned long long)l.stores_kept, l.store_kept_bytes / 1048576.0,
                 (unsigned long long)l.barriers, (unsigned long long)l.barriers_saved, l.gpu_ns / 1e6,
                 l.upload_bytes / 1048576.0, (unsigned long long)l.upload_pages, (unsigned long long)l.texture_uploads,
                 l.texture_upload_bytes / 1048576.0, (unsigned long long)l.astc_uploads, (unsigned long long)l.astc_bc_uploads,
                 (unsigned long long)l.astc_cache_hits, l.astc_upload_ns / 1e6, refresh, (unsigned long long)l.pipeline_waits,
                 (unsigned long long)l.standin_draws, l.pipeline_wait_ns / 1e6, (unsigned long long)l.gs_draws, (unsigned long long)l.gs_primitives,
                 (unsigned long long)l.gs_skipped, (unsigned long long)ready, (unsigned long long)pending,
                 (unsigned long long)failed, (unsigned long long)l.submits,
                 c->gap_n ? c->gap_sum / 1e6 / (double)c->gap_n : 0.0, c->gap_max / 1e6, (unsigned long long)c->gap_long,
                 (unsigned long long)c->run_long);
        // Its own line: whether the GPU waited (idle between parts) or was itself the limit. Needs no profile,
        // because switching one on moves the issuing thread and changes the very thing being measured.
        core_log(c, "core: frame %llu GPU idle: %.3f ms over %llu part boundaries, %.3f ms over %llu submission "
                    "boundaries (GPU busy %.3f ms)",
                 (unsigned long long)c->total.frames, l.gpu_gap_ns / 1e6, (unsigned long long)l.gpu_gaps,
                 l.gpu_batch_gap_ns / 1e6, (unsigned long long)l.gpu_batch_gaps, l.gpu_ns / 1e6);
        if (c->profile_import) {
            const auto &m = c->import_frame;
            const uint64_t draw_record = m[IF_DRAW_RECORD] + m[IF_PIPELINE_RECORD] + m[IF_DESC_PREP_RECORD] +
                m[IF_DESC_EMIT_RECORD] + m[IF_DYNAMIC_RECORD] + m[IF_DRAW_COMMAND];
            const uint64_t fetch_record = import_fetch_ns(m) + m[IF_VIEW_FETCH] + m[IF_STORAGE_FETCH];
            core_log(c, "core: import CPU frame %llu: encode %.3f ms, image-scan %.3f ms/%llu slots, "
                        "hash %.3f ms/%llu mips (%llu speculative), writer-wait %.3f ms, "
                        "marks %.3f ms/%llu ranges, pool-use %.3f ms, %llu parts (%llu image cuts), "
                        "%llu shader writes (%llu repeats skipped), %llu global parts, %llu dynamic texel parts",
                     (unsigned long long)c->total.frames, m[IF_ENCODE] / 1e6,
                     m[IF_IMAGE_SCAN] / 1e6, (unsigned long long)m[IF_SCAN_SLOTS],
                     m[IF_HASH] / 1e6, (unsigned long long)m[IF_HASH_MIPS],
                     (unsigned long long)m[IF_SPECULATIVE_MIPS], m[IF_WRITER_WAIT] / 1e6,
                     m[IF_MARKS] / 1e6, (unsigned long long)m[IF_MARK_RANGES], m[IF_POOL_USE] / 1e6,
                     (unsigned long long)m[IF_PARTS], (unsigned long long)m[IF_IMAGE_CUTS],
                     (unsigned long long)m[IF_SHADER_RANGES], (unsigned long long)m[IF_SHADER_REPEAT],
                     (unsigned long long)m[IF_GLOBAL_PARTS],
                     (unsigned long long)m[IF_DYNAMIC_TEXEL_PARTS]);
            core_log(c, "core: import CPU detail frame %llu: record-sample %llu/%llu, draw/desc %.3f ms, "
                        "handle/desc fetch %.3f ms; command-end %.3f ms, queue-lock %.3f ms, "
                        "driver-issue %.3f ms, retirement %.3f ms, marks %.3f ms, diagnostics %.3f ms, image-sync %.3f ms",
                     (unsigned long long)c->total.frames, (unsigned long long)m[IF_SAMPLED_RECORDS],
                     (unsigned long long)m[IF_RECORDS], draw_record / 1e6,
                     fetch_record / 1e6, m[IF_CMD_END] / 1e6, m[IF_QUEUE_LOCK] / 1e6, m[IF_QUEUE_ISSUE] / 1e6,
                     m[IF_RETIRE] / 1e6, m[IF_MARK_DETAIL] / 1e6, m[IF_DIAGNOSTICS] / 1e6, m[IF_IMAGE_DETAIL] / 1e6);
            core_log(c, "core: import encode split frame %llu: pipeline=%.3f desc-prep=%.3f desc-emit=%.3f "
                        "dynamic=%.3f draw-cmd=%.3f view-fetch=%.3f storage-fetch=%.3f ms (sampled), "
                        "mem-upload=%.3f batch-tail=%.3f ms",
                     (unsigned long long)c->total.frames, m[IF_PIPELINE_RECORD] / 1e6, m[IF_DESC_PREP_RECORD] / 1e6,
                     m[IF_DESC_EMIT_RECORD] / 1e6, m[IF_DYNAMIC_RECORD] / 1e6, m[IF_DRAW_COMMAND] / 1e6,
                     m[IF_VIEW_FETCH] / 1e6, m[IF_STORAGE_FETCH] / 1e6, m[IF_MEM_UPLOAD] / 1e6, m[IF_BATCH_TAIL] / 1e6);
            const double scale = m[IF_SAMPLED_RECORDS] ? double(m[IF_RECORDS]) / m[IF_SAMPLED_RECORDS] : 0;
            const double state = m[IF_STATE_SAMPLES]
                ? double(m[IF_STATE_APPLY]) * m[IF_STATE_RECORDS] / m[IF_STATE_SAMPLES] : 0;
            const double sampled = scale * (draw_record + fetch_record + m[IF_OWNER_CHECK]) + state;
            // Writer/index samples overlap recording. Child timings such as image scan and hash overlap image-sync.
            const uint64_t exact = m[IF_CMD_END] + m[IF_QUEUE_LOCK] + m[IF_QUEUE_ISSUE] + m[IF_RETIRE] +
                m[IF_MARK_DETAIL] + m[IF_DIAGNOSTICS] + m[IF_IMAGE_DETAIL] + m[IF_INTERVAL_SORT] +
                m[IF_INDIRECT_NORMALIZE] + m[IF_EVICT_SCAN] + m[IF_EVICT_DRAIN] + m[IF_ATTACH_PREP] +
                m[IF_PASS_EDGES] + m[IF_CMD_BEGIN] + m[IF_POOL_VERSION] + m[IF_POOL_DESCRIPTORS] +
                m[IF_MEM_UPLOAD] + m[IF_BATCH_TAIL];
            core_log(c, "core: import frame timing frame=%llu interval=%.3f ms core-front=%.3f ms "
                        "build-passes=%.3f ms (handle-words=%llu draws=%llu unknown=%llu) attach-prepare=%.3f ms "
                        "pass-edges=%.3f state-est=%.3f cmd-begin=%.3f pool-version=%.3f pool-descriptors=%.3f ms "
                        "evict-scan=%.3f ms/%llu (visited=%llu candidates=%llu bytes=%llu) "
                        "evict-drain=%.3f ms/%llu encode-unattributed-est=%.3f ms",
                     (unsigned long long)c->total.frames, c->gap_current / 1e6, m[IF_SUBMIT_FRONT] / 1e6,
                     m[IF_BUILD_PASSES] / 1e6, (unsigned long long)m[IF_PASS_HANDLE_WORDS],
                     (unsigned long long)l.handle_draws, (unsigned long long)l.handle_unknown,
                     m[IF_ATTACH_PREP] / 1e6, m[IF_PASS_EDGES] / 1e6, state / 1e6, m[IF_CMD_BEGIN] / 1e6,
                     m[IF_POOL_VERSION] / 1e6, m[IF_POOL_DESCRIPTORS] / 1e6, m[IF_EVICT_SCAN] / 1e6, (unsigned long long)m[IF_EVICT_SCANS],
                     (unsigned long long)m[IF_EVICT_VISITED], (unsigned long long)m[IF_EVICT_CANDIDATES],
                     (unsigned long long)m[IF_EVICT_CANDIDATE_BYTES], m[IF_EVICT_DRAIN] / 1e6,
                     (unsigned long long)m[IF_EVICT_DRAINS], (double(m[IF_ENCODE]) - exact - sampled) / 1e6);
            core_log(c, "core: import pool frame %llu: dirty IDs=%llu changed IDs=%llu, replayed=%llu unique=%llu "
                        "emitted=%llu, views %.3f ms, replay %.3f ms, vkUpdateDescriptorSets %.3f ms",
                     (unsigned long long)c->total.frames, (unsigned long long)m[IF_POOL_DIRTY_IDS],
                     (unsigned long long)m[IF_POOL_CHANGED_IDS], (unsigned long long)m[IF_POOL_REPLAYED],
                     (unsigned long long)m[IF_POOL_UNIQUE], (unsigned long long)m[IF_POOL_EMITTED],
                     m[IF_POOL_VIEWS] / 1e6, m[IF_POOL_REPLAY] / 1e6, m[IF_POOL_DRIVER] / 1e6);
            core_log(c, "core: import draw preflight frame %llu: ownership-sample %.3f ms, buffer probes=%llu, "
                        "texel owner spans=%llu, indirect normalization %.3f ms/%llu calls",
                     (unsigned long long)c->total.frames, m[IF_OWNER_CHECK] / 1e6,
                     (unsigned long long)m[IF_OWNER_PROBES], (unsigned long long)m[IF_OWNER_TEXEL_PROBES],
                     m[IF_INDIRECT_NORMALIZE] / 1e6, (unsigned long long)m[IF_INDIRECT_CHECKS]);
            core_log(c, "core: import work frame %llu: image-index searches=%llu candidates=%llu gap-hits=%llu, "
                        "nodes=%llu, intervals moved=%llu sealed=%llu, handle reads=%llu pool-hint-hits=%llu, "
                        "descriptor reads=%llu inline=%llu cache-hits=%llu, parts=%llu batches=%llu",
                     (unsigned long long)c->total.frames, (unsigned long long)m[IF_IMAGE_SEARCHES],
                     (unsigned long long)m[IF_IMAGE_CANDIDATES], (unsigned long long)m[IF_IMAGE_GAP_HITS],
                     (unsigned long long)m[IF_INDEX_NODES], (unsigned long long)m[IF_INTERVAL_MOVED], (unsigned long long)m[IF_INTERVAL_SEALED],
                     (unsigned long long)m[IF_HANDLE_READS], (unsigned long long)m[IF_HANDLE_CACHE_HITS],
                     (unsigned long long)m[IF_DESCRIPTOR_READS], (unsigned long long)m[IF_DESCRIPTOR_INLINE],
                     (unsigned long long)m[IF_DESCRIPTOR_CACHE_HITS],
                     (unsigned long long)m[IF_PARTS], (unsigned long long)m[IF_BATCHES]);
            core_log(c, "core: import view preflight frame=%llu checks=%llu unresolved=%llu dirty=%llu",
                     (unsigned long long)c->total.frames, (unsigned long long)m[IF_VIEW_CHECKS],
                     (unsigned long long)m[IF_VIEW_UNKNOWN], (unsigned long long)m[IF_VIEW_DIRTY]);
            core_log(c, "core: import writer frame %llu: write-sample %llu/%llu %.3f ms, "
                        "index-sample %llu/%llu %.3f ms, sort/merge %.3f ms (%llu sorted), "
                        "interval/scratch/index capacity %llu/%llu/%llu bytes, index rebuild/grow %llu/%llu, "
                        "word-cache hit/miss %llu/%llu, GPU pitch copies %llu, timing parts %llu (%llu from earlier batches)",
                     (unsigned long long)c->total.frames, (unsigned long long)m[IF_WRITES_SAMPLED],
                     (unsigned long long)m[IF_WRITES], m[IF_WRITE_RECORD] / 1e6,
                     (unsigned long long)m[IF_INDEX_SAMPLES], (unsigned long long)m[IF_IMAGE_SEARCHES],
                     m[IF_INDEX_TIME] / 1e6, m[IF_INTERVAL_SORT] / 1e6,
                     (unsigned long long)m[IF_SORT_ENTRIES], (unsigned long long)m[IF_INTERVAL_BYTES],
                     (unsigned long long)m[IF_LEDGER_SCRATCH], (unsigned long long)m[IF_INDEX_BYTES],
                     (unsigned long long)m[IF_INDEX_REBUILDS], (unsigned long long)m[IF_INDEX_GROWTH],
                     (unsigned long long)m[IF_WORD_CACHE_HIT], (unsigned long long)m[IF_WORD_CACHE_MISS],
                     (unsigned long long)m[IF_GPU_IMAGE_COPIES], (unsigned long long)m[IF_GPU_HARVEST_PARTS],
                     (unsigned long long)m[IF_GPU_HARVEST_EARLIER]);
        }
        c->gap_sum = c->gap_max = c->gap_n = c->gap_long = 0;
    }
    memset(c->texture_refresh, 0, sizeof c->texture_refresh);
    c->strict_texture_refresh = false;
    c->texture_unchanged = 0;
    c->profile_import = false;
    memset(c->import_frame, 0, sizeof c->import_frame);
    memset(&c->frame, 0, sizeof c->frame);
}

int cg_core_read_image(CgCore *c, const CgImage *img, const CgView *view, const CgRegion *r, uint8_t *dst,
                       uint64_t row_bytes, uint64_t img_bytes) {
    core_drain_encode(c);
    CgImage vimg;
    if (img && c->virt.has(img->addr)) {
        vimg = *img;
        plat_mutex_lock_shared(&c->virt.lock);
        virt_resolve_image(c->virt, &vimg, nullptr);
        plat_mutex_unlock_shared(&c->virt.lock);
        img = &vimg;
    }
    if (c->be && c->be->read_image(c->be->self, img, view, r, dst, row_bytes, img_bytes)) return 1;
    FormatInfo f = img ? format_info(img->format) : FormatInfo{};
    uint64_t bh_div = f.bh ? f.bh : 1;
    uint64_t h = (uint64_t)(r->h > 0 ? r->h : 1), bh = (h + bh_div - 1) / bh_div;
    int d = r->d > 0 ? r->d : 1;
    for (int z = 0; z < d; z++) {
        uint8_t *slice = dst + (uint64_t)z * img_bytes;
        const int token = plat_mirror_prewrite(slice, row_bytes * bh);
        memset(slice, 0, row_bytes * bh);
        plat_mirror_native_end(token, slice, row_bytes * bh);
    }
    return 0;
}

#ifdef __PROSPERO__
int cg_core_write_virtual_image(CgCore *c, const CgImage *img, const CgView *view, const CgRegion *r,
                                const uint8_t *src, uint64_t row, uint64_t slice) {
    core_drain_encode(c);
    if (!c->be || !c->be->write_virtual_image) return 0;
    plat_mutex_lock_shared(&c->virt.lock);
    const bool ok = c->be->write_virtual_image(c->be->self, img, view, r, src, row, slice);
    plat_mutex_unlock_shared(&c->virt.lock);
    return ok;
}
#endif

void cg_core_stats(CgCore *c, CgCoreFrameStats *last, CgCoreFrameStats *total) {
    if (last) *last = c->last;
    if (total) *total = c->total;
}

const char *cg_core_device_name(CgCore *c) { return c->name; }

const char *cg_core_device_id(CgCore *c) { return c->be && c->be->device_id ? c->be->device_id(c->be->self) : ""; }

static int start_prebuild(CgCore *c, const char *manifest_path, int wait, CgCorePrebuildStats *out, bool opening) {
    if (c->prebuild_thread) {   // (one at a time: the last one ends first)
        plat_thread_join(c->prebuild_thread);
        c->prebuild_thread = nullptr;
    }
    plat_mutex_lock(&c->prebuild_m);
    memset(&c->prebuild, 0, sizeof c->prebuild);
    plat_mutex_unlock(&c->prebuild_m);
    c->prebuild_quit = 0;
    if (!wait) {
        if (!plat_file_exists(manifest_path)) return 0;
        c->prebuild_path = manifest_path;
        c->prebuild_opening = opening;
        // (translations recurse deeply: gfx/include/cradlegfx/shader.h asks for 2 MiB at least)
        c->prebuild_thread = plat_thread_new_ex(prebuild_thread, c, "cg-prebuild", 8u << 20);
        return c->prebuild_thread != nullptr;
    }
    int ok = prebuild_run(c, manifest_path, opening, false);
    if (out) cg_core_prebuild_stats(c, out);
    return ok;
}

int cg_core_prebuild_builtins(CgCore *c) {
    return c && c->be && c->be->prebuild_builtins && c->be->prebuild_builtins(c->be->self);
}

int cg_core_prebuild(CgCore *c, const char *manifest_path, int wait, CgCorePrebuildStats *out) {
    return start_prebuild(c, manifest_path, wait, out, false);
}

void cg_core_prebuild_stats(CgCore *c, CgCorePrebuildStats *out) {
    plat_mutex_lock(&c->prebuild_m);
    *out = c->prebuild;
    plat_mutex_unlock(&c->prebuild_m);
}

int cg_core_vulkan(CgCore *c, CgCoreVulkan *out) {
    memset(out, 0, sizeof *out);
    out->video_family = UINT32_MAX;
    return c->be && c->be->vulkan ? c->be->vulkan(c->be->self, out) : 0;
}
void cg_core_queue_lock(CgCore *c) {
    if (c->be && c->be->queue_lock) c->be->queue_lock(c->be->self, 1);
}
void cg_core_queue_unlock(CgCore *c) {
    if (c->be && c->be->queue_lock) c->be->queue_lock(c->be->self, 0);
}

}   // extern "C"

CgCore *cg::core_create_profiled(const CgCoreConfig *cfg, const CgCoreHost *host, const TranslationProfile &profile,
                                 const char **why) {
    if (cfg->device != CG_DEVICE_NONE || !cg_shader_set_host(&profile.host)) {
        if (why) *why = "a translation target needs a fresh process and no graphics device";
        return nullptr;
    }
    uint8_t stamp[CG_SHADER_KEY_SIZE];
    cg_shader_stamp(stamp);
    if (memcmp(stamp, profile.stamp, sizeof stamp)) {
        if (why) *why = "translation profile stamp differs from this translator or its switches";
        return nullptr;
    }
    return core_create(cfg, host, &profile, why);
}
