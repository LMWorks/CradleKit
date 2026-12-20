// SPDX-License-Identifier: GPL-3.0-or-later
// The offline prebuild (gfx/core/README.md, "Offline prebuild"): a title's programs and pipelines built ahead of time
// for a chosen Vulkan driver, on any machine, from the manifests its runs recorded (on any device), into a cache dir
// that the title's core then starts with: the core's pipeline cache file (pipelines-<device>.bin) and the driver's own
// disk cache (Mesa's, under <out>/mesa-cache). For the PS5 the driver is the host-model RADV
// (`python3 gfx/driver/tools/radv_build.py host`), which reports the console's GPU and keys its cache as the console's
// driver does; --ps5 applies the console's driver preset (gfx/driver/preset_ps5.txt) and the database cache format.
//
//   x_core_prebuild build <manifest> <out-dir> [--icd <json> | --driver <library>] [--ps5] [--pipelines]
//                         [--no-standins] [--builtins-only] [--once]
//   x_core_prebuild export-host <profile> [--icd <json> | --driver <library>] [--ps5] [--pipelines] [--no-standins]
//   x_core_prebuild presets
//   x_core_prebuild query [--icd <json>] [--pipelines] [--no-standins] [--capabilities]
//   x_core_prebuild translate <manifest> <out-dir> --host <preset | query | profile>
//                             [--pipelines] [--no-standins] [--shader-bounds] [--icd <json> for query]
//   x_core_prebuild translate-stages <stages-dir> <out-dir> --host <preset | query | profile>
//                                    [--depth-mode zero | minus-one-to-one]
//                                    [--pipelines] [--no-standins] [--shader-bounds]
//                                    [--icd <json> for query] [--jobs N] [--compute-manifest <dir>] [-v]
//   x_core_prebuild export-bank <cache-dir> <bank-dir>
//   x_core_prebuild import-bank <bank-dir> <cache-dir>
//   x_core_prebuild merge <out-dir> <manifest>...     the union of several runs' manifests (their stages copied along)
//   x_core_prebuild sanitize <manifest> <out-dir> [<stage-hash>...]
//   x_core_prebuild list <manifest>                   what a manifest holds
//
// build runs the prebuild in a child process of itself and starts it again when it dies (a driver crash on one
// program or pipeline): the core's fault tables in <out-dir> name what it was building, which is then never built again
// on that driver (--once: no child, no restart). Exit 0 when every program and pipeline built, 1 when some failed or
// were refused, 2 on a usage or setup error.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <process.h>
#else
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
extern char **environ;
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <string_view>
#include <vector>

#include "core/manifest.h"
#include "core/translation_presets.h"
#include "core/vk/vk_translation.h"
#include "shader/cg_shader_disk.h"
#include "shader/cg_shader_cache.h"
#include "cradlegfx/core.h"
#include "cradlegfx/driver.h"
#include "platform.h"
#include "core_window_stubs.h"


namespace {

int verbose;
void log_line(void *, const char *line) {
    // the core's lines: the prebuild's own, the device's and the failures always; the rest with -v
    if (verbose || strstr(line, "prebuild") || strstr(line, "failed") || strstr(line, "could not") || strstr(line, "device") ||
        strstr(line, "pipelines") || strstr(line, "fault") || strstr(line, "stand-in"))
        fprintf(stderr, "%s\n", line);
}

int usage() {
    fprintf(stderr,
            "usage: x_core_prebuild build <manifest> <out-dir> [--icd <json> | --driver <library>] [--ps5] [--pipelines]\n"
            "                             [--no-standins] [--no-translation-cache] [--builtins-only] [--once] [-v]\n"
            "       x_core_prebuild export-host <profile> [--icd <json> | --driver <library>] [--ps5] [--pipelines]\n"
            "                                   [--no-standins] [-v]\n"
            "       x_core_prebuild presets\n"
            "       x_core_prebuild query [--icd <json>] [--pipelines] [--no-standins] [--capabilities]\n"
            "       x_core_prebuild translate <manifest> <out-dir> --host <preset | query | profile>\n"
            "                              [--pipelines] [--no-standins] [--shader-bounds] [--icd <json> for query]\n"
            "       x_core_prebuild translate-stages <stages-dir> <out-dir> --host <preset | query | profile>\n"
            "                                     [--depth-mode zero | minus-one-to-one]\n"
            "                                     [--pipelines] [--no-standins] [--shader-bounds]\n"
            "                                     [--icd <json> for query] [--jobs N] [--compute-manifest <dir>] [-v]\n"
            "       x_core_prebuild export-bank <cache-dir> <bank-dir>\n"
            "       x_core_prebuild import-bank <bank-dir> <cache-dir>\n"
            "       x_core_prebuild merge <out-dir> <manifest>...\n"
            "       x_core_prebuild sanitize <manifest> <out-dir> [<stage-hash>...]\n"
            "       x_core_prebuild list <manifest>\n");
    return 2;
}

int setenv_(const char *k, const char *v) {
#ifdef _WIN32
    return _putenv_s(k, v ? v : "") == 0;
#else
    return (v ? setenv(k, v, 1) : unsetenv(k)) == 0;
#endif
}

std::string absolute(const std::string &p) {
    char b[4096];
    return plat_full_path(p.c_str(), b, sizeof b) ? std::string(b) : p;
}

int list(const char *path) {
    cg::ManifestData md;
    int r = cg::manifest_read(path, &md);
    if (r <= 0) {
        fprintf(stderr, "x_core_prebuild: %s %s\n", path, r < 0 ? "cannot be read" : "is not a manifest of this version");
        return 2;
    }
    size_t missing = 0;
    for (const cg::ManifestProgram &p : md.programs)
        for (int s = 0; s < CG_PROG_SLOTS; s++) {
            uint32_t st;
            std::vector<uint8_t> c, k;
            if (p.present >> s & 1) missing += !cg::manifest_stage_load(path, p.stage_hash[s], &st, &c, &k) || st != (uint32_t)s;
        }
    printf("%s: %zu programs (%zu stage binaries missing or invalid), %zu draw states, %d malformed lines\n", path, md.programs.size(),
           missing, md.draws.size(), md.malformed);
    return 0;
}

int merge(int argc, char **argv) {
    if (argc < 4) return usage();
    std::vector<const char *> in(argv + 3, argv + argc);
    std::string why;
    long n = cg::manifest_merge(argv[2], in.data(), (int)in.size(), &why);
    if (n < 0) {
        fprintf(stderr, "x_core_prebuild: %s\n", why.c_str());
        return 2;
    }
    printf("x_core_prebuild: %ld lines added to %s/manifest.txt%s%s\n", n, argv[2], why.empty() ? "" : "; ", why.c_str());
    return why.empty() ? 0 : 1;
}

int sanitize(int argc, char **argv) {
    if (argc < 4) return usage();
    std::vector<std::string> excluded;
    for (int i = 4; i < argc; ++i) {
        uint8_t hash[16];
        if (strlen(argv[i]) != 32 || !cg::unhex16(argv[i], hash)) return usage();
        excluded.push_back(cg::hex16(hash));
    }
    size_t programs = 0, draws = 0;
    std::string why;
    if (!cg::manifest_sanitize(argv[2], argv[3], excluded, programs, draws, why)) {
        fprintf(stderr, "x_core_prebuild: %s\n", why.c_str());
        return 2;
    }
    printf("x_core_prebuild: kept %zu programs and %zu draw states in %s/manifest.txt\n", programs, draws, argv[3]);
    return 0;
}

// The prebuild itself, in this process
int build_here(const std::string &manifest, const std::string &out, int pipelines, int no_standins,
               bool no_translation_cache, bool builtins_only, bool ps5) {
    CgCoreConfig cfg;
    memset(&cfg, 0, sizeof cfg);
    cfg.device = CG_DEVICE_VULKAN, cfg.cache_dir = out.c_str(), cfg.pipelines = pipelines, cfg.no_standins = no_standins;
    cfg.no_translation_cache = no_translation_cache;
    cfg.no_manifest = builtins_only;
    cfg.prebuild = CG_PREBUILD_OFF;   // this tool explicitly builds the selected manifest below
    CgCoreHost host = {nullptr, nullptr, log_line};
    const char *why = "";
    CgCore *c = cg_core_create(&cfg, &host, &why);
    if (!c) {
        fprintf(stderr, "x_core_prebuild: no Vulkan device for the core: %s\n", why);
        return 2;
    }
    printf("x_core_prebuild: device %s (%s)\n", cg_core_device_name(c), cg_core_device_id(c));
    if (pipelines && (ps5 || builtins_only) && !cg_core_prebuild_builtins(c)) {
        fprintf(stderr, "x_core_prebuild: built-in pipeline creation failed\n");
        cg_core_destroy(c);
        return 2;
    }
    if (builtins_only) {
        cg_core_destroy(c);
        puts("x_core_prebuild: indirect and IMPORT detile pipelines ready");
        return 0;
    }
    CgCorePrebuildStats st;
    int ok = cg_core_prebuild(c, manifest.c_str(), 1, &st);
    std::string id = cg_core_device_id(c);
    cg_core_destroy(c);   // (writes the pipeline cache file)
    if (!ok) return 2;
    printf("x_core_prebuild: %llu programs: %llu built, %llu failed, %llu in the fault table, %llu without their stages; "
           "shader objects: %llu stages from the kept binaries, %llu compiled\n",
           (unsigned long long)st.programs, (unsigned long long)st.programs_built, (unsigned long long)st.programs_failed,
           (unsigned long long)st.programs_faulted, (unsigned long long)st.programs_missing,
           (unsigned long long)st.objects_cached, (unsigned long long)st.objects_compiled);
    printf("x_core_prebuild: %llu draw states (%llu skipped: shader objects, or their program did not build): %llu "
           "pipelines built (%llu from the driver's cache, %llu compiled), %llu failed, %llu in the fault table; %llu "
           "stand-ins built, %llu failed; %.2f s\n",
           (unsigned long long)st.draws, (unsigned long long)st.skipped, (unsigned long long)st.pipelines_built,
           (unsigned long long)st.pipelines_cached, (unsigned long long)st.pipelines_compiled,
           (unsigned long long)st.pipelines_failed, (unsigned long long)st.pipelines_faulted,
           (unsigned long long)st.standins_built, (unsigned long long)st.standins_failed, st.ns / 1e9);
    std::string bin = out + "/pipelines-" + id + ".bin";
    int64_t n = plat_file_size(bin.c_str());
    if (n > 0) printf("x_core_prebuild: %s: %lld bytes\n", bin.c_str(), (long long)n);
    const char *mesa = getenv("MESA_SHADER_CACHE_DIR");
    if (mesa) printf("x_core_prebuild: the driver's disk cache (if it keeps one): %s\n", mesa);
    return st.programs_failed + st.programs_faulted + st.programs_missing + st.pipelines_failed + st.pipelines_faulted +
                       st.standins_failed
               ? 1
               : 0;
}

// The prebuild in a child of this process, again after each crash (at most 64 times)
int build_children(int argc, char **argv) {
    std::vector<std::string> args(argv, argv + argc);
    args.push_back("--once");
    std::vector<char *> av;
    for (std::string &a : args) av.push_back(&a[0]);
    av.push_back(nullptr);
    for (int round = 0; round < 64; round++) {
#ifdef _WIN32
        intptr_t code = _spawnv(_P_WAIT, argv[0], av.data());
        if (code >= 0 && code <= 2) return (int)code;
        fprintf(stderr, "x_core_prebuild: the prebuild ended with %#llx: again, without what it was building\n",
                (unsigned long long)code);
#else
        pid_t pid;
        if (posix_spawnp(&pid, argv[0], nullptr, nullptr, av.data(), environ)) {
            fprintf(stderr, "x_core_prebuild: cannot start %s\n", argv[0]);
            return 2;
        }
        int status = 0;
        while (waitpid(pid, &status, 0) < 0) {}
        if (WIFEXITED(status) && WEXITSTATUS(status) <= 2) return WEXITSTATUS(status);
        fprintf(stderr, "x_core_prebuild: the prebuild died (%s %d): again, without what it was building\n",
                WIFSIGNALED(status) ? "signal" : "exit", WIFSIGNALED(status) ? WTERMSIG(status) : WEXITSTATUS(status));
#endif
    }
    fprintf(stderr, "x_core_prebuild: 64 crashes: given up\n");
    return 2;
}

struct DriverOptions {
    std::string icd, driver;
    bool ps5 = false, pipelines = false, no_standins = false;
};

bool driver_option(DriverOptions &opts, const std::string &a, int &i, int argc, char **argv) {
    if (a == "--icd" && i + 1 < argc) opts.icd = absolute(argv[++i]);
    else if (a == "--driver" && i + 1 < argc) opts.driver = absolute(argv[++i]);
    else if (a == "--ps5") opts.ps5 = true;
    else if (a == "--pipelines") opts.pipelines = true;
    else if (a == "--no-standins") opts.no_standins = true;
    else if (a == "-v") verbose = 1;
    else return false;
    return true;
}

bool configure_driver(DriverOptions &opts, const std::string &generated_icd, const char *preset_dir) {
    if (!opts.driver.empty()) {
        if (!opts.icd.empty()) return false;
        opts.icd = generated_icd;
        std::string path;
        for (char c : opts.driver) {
            if (c == '\\' || c == '"') path += '\\';
            path += c;
        }
        const std::string json = "{\"file_format_version\": \"1.0.0\", \"ICD\": {\"library_path\": \"" + path +
                                 "\", \"api_version\": \"1.3.0\"}}\n";
        if (!plat_file_write(opts.icd.c_str(), json.data(), json.size())) return false;
    }
    if (!opts.icd.empty() && (!setenv_("VK_DRIVER_FILES", opts.icd.c_str()) ||
                              !setenv_("VK_ICD_FILENAMES", opts.icd.c_str()))) return false;
    if (opts.ps5) {
        CgApplyReport rep;
        cg_preset_apply(cg_preset_ps5(), nullptr, preset_dir, &rep);
        // Match the console backend defaults in vk_dev.cpp (__PROSPERO__).
        if (!getenv("CG_VK_SHADER_BOUNDS") && !setenv_("CG_VK_SHADER_BOUNDS", "1")) return false;
        if (!getenv("CG_VK_SHADER_ACCESS_DIAG") && !setenv_("CG_VK_SHADER_ACCESS_DIAG", "0")) return false;
        return setenv_("MESA_DISK_CACHE_DATABASE", "1");
    }
    return true;
}

int build(int argc, char **argv) {
    if (argc < 4) return usage();
    const std::string manifest = absolute(argv[2]), out = absolute(argv[3]);
    DriverOptions opts;
    bool once = false, no_translation_cache = false, builtins_only = false;
    for (int i = 4; i < argc; i++) {
        const std::string a = argv[i];
        if (a == "--once") once = true;
        else if (a == "--no-translation-cache") no_translation_cache = true;
        else if (a == "--builtins-only") builtins_only = true;
        else if (!driver_option(opts, a, i, argc, argv)) return usage();
    }
    if (builtins_only && !opts.pipelines) return usage();
    plat_file_mkdir_p(out.c_str());
    if (!configure_driver(opts, out + "/icd.json", out.c_str())) {
        fprintf(stderr, "x_core_prebuild: cannot configure the driver\n");
        return 2;
    }
    if (!getenv("MESA_SHADER_CACHE_DIR")) setenv_("MESA_SHADER_CACHE_DIR", (out + "/mesa-cache").c_str());
    if (!once) return build_children(argc, argv);
#ifdef __PROSPERO__
    constexpr bool ps5 = true;
#else
    const bool ps5 = opts.ps5;
#endif
    return build_here(manifest, out, opts.pipelines, opts.no_standins, no_translation_cache, builtins_only, ps5);
}

int export_host(int argc, char **argv) {
    if (argc < 3) return usage();
    const std::string path = absolute(argv[2]);
    DriverOptions opts;
    for (int i = 3; i < argc; ++i)
        if (!driver_option(opts, argv[i], i, argc, argv)) return usage();
    if (!configure_driver(opts, path + ".icd.json", nullptr)) {
        fprintf(stderr, "x_core_prebuild: cannot configure the driver\n");
        return 2;
    }
    CgCoreConfig cfg{};
    cfg.device = CG_DEVICE_VULKAN;
    cfg.prebuild = CG_PREBUILD_OFF;
    cfg.pipelines = opts.pipelines;
    cfg.no_standins = opts.no_standins;
    CgCoreHost host = {nullptr, nullptr, log_line};
    const char *why = "";
    CgCore *c = cg_core_create(&cfg, &host, &why);
    if (!c) {
        fprintf(stderr, "x_core_prebuild: cannot export the Vulkan target: %s\n", why);
        return 2;
    }
    const bool written = cg_core_write_translation_profile(c, path.c_str()) != 0;
    cg_core_destroy(c);
    if (!written) {
        fprintf(stderr, "x_core_prebuild: cannot write profile %s\n", path.c_str());
        return 2;
    }
    printf("x_core_prebuild: exported %s\n", path.c_str());
    return 0;
}

void print_capabilities(const cg::VkTranslationCaps &caps) {
    printf("driver=%u vendor=%04x device=%04x\n", unsigned(caps.driver), caps.vendor, caps.device);
#define CAP(field) printf(#field "=%lld\n", static_cast<long long>(caps.field))
    CAP(storage_alignment); CAP(storage_buffers); CAP(min_gather_offset); CAP(max_gather_offset);
    CAP(float16); CAP(int8); CAP(int16); CAP(float64);
    CAP(storage_image_nonuniform); CAP(uniform_texel_nonuniform); CAP(storage_texel_nonuniform);
    CAP(barycentric); CAP(explicit_workgroup_layout); CAP(shared_int64); CAP(image_int64);
    CAP(denorm_flush32); CAP(denorm_preserve32); CAP(signed_zero16); CAP(signed_zero32);
    CAP(geometry); CAP(vertex_stores); CAP(draw_parameters);
    CAP(shader_objects); CAP(dynamic_vertex); CAP(dynamic_blend);
    CAP(subgroup_size); CAP(min_subgroup_size); CAP(max_subgroup_size);
    CAP(max_compute_workgroup_subgroups); CAP(required_subgroup_size_stages); CAP(subgroup_size_control);
#undef CAP
}

bool profile_options(int first, int argc, char **argv, CgCoreConfig &cfg, std::string *icd, bool *dump,
                     bool *shader_bounds = nullptr) {
    for (int i = first; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--pipelines") cfg.pipelines = 1;
        else if (arg == "--no-standins") cfg.no_standins = 1;
        else if (shader_bounds && arg == "--shader-bounds") *shader_bounds = true;
        else if (icd && arg == "--icd" && i + 1 < argc) *icd = absolute(argv[++i]);
        else if (dump && arg == "--capabilities") *dump = true;
        else return false;
    }
    return true;
}

bool query_profile(const CgCoreConfig &cfg, const std::string &icd, bool dump, cg::TranslationProfile &profile) {
    if (!icd.empty() && (!setenv_("VK_DRIVER_FILES", icd.c_str()) || !setenv_("VK_ICD_FILENAMES", icd.c_str()))) {
        fprintf(stderr, "x_core_prebuild: cannot select the Vulkan ICD\n");
        return false;
    }
    cg::VkTranslationTarget target;
    const char *why = "";
    if (!cg::vk_query_translation(cfg, target, &why)) {
        fprintf(stderr, "x_core_prebuild: cannot query Vulkan target: %s\n", why);
        return false;
    }
    fprintf(stderr, "x_core_prebuild: local device %s (%s)\n", target.name.c_str(), target.driver.c_str());
    target.profile.switches = cg_shader::read_translation_switches();
    cg_shader::shader_description_stamp(target.profile.host, target.profile.switches, target.profile.stamp);
    if (const auto *preset = cg::translation_preset_for(target)) {
        profile = cg::translation_preset_profile(*preset, cfg);
        const auto differences = cg::translation_profile_differences(profile, target.profile);
        fprintf(stderr, "x_core_prebuild: %s v%u %s\n", preset->name, preset->revision,
                differences.empty() ? "matches" : "differs; using local capabilities");
        for (const auto &difference : differences) fprintf(stderr, "  %s\n", difference.c_str());
        if (!differences.empty()) profile = std::move(target.profile);
    } else {
        fprintf(stderr, "x_core_prebuild: no named preset; using local capabilities\n");
        profile = std::move(target.profile);
    }
    if (dump) print_capabilities(target.caps);
    return true;
}

int query(int argc, char **argv) {
    CgCoreConfig cfg{};
    std::string icd;
    bool dump = false;
    if (!profile_options(2, argc, argv, cfg, &icd, &dump)) return usage();
    cg::TranslationProfile profile;
    return query_profile(cfg, icd, dump, profile) ? 0 : 2;
}

bool resolve_host_profile(const std::string_view name, const CgCoreConfig &target_cfg, const std::string &icd,
                          bool shader_bounds, bool from_file_only, cg::TranslationProfile &profile) {
    if (name == "query" || name == "auto") {
        if (!query_profile(target_cfg, icd, false, profile)) return false;
    } else if (const auto *preset = cg::translation_preset(name)) {
        if (!icd.empty()) {
            fprintf(stderr, "x_core_prebuild: --icd applies only with --host query\n");
            return false;
        }
        profile = cg::translation_preset_profile(*preset, target_cfg);
    } else if (from_file_only) {
        if (shader_bounds) {
            fprintf(stderr, "x_core_prebuild: --shader-bounds cannot be combined with a profile file\n");
            return false;
        }
        if (!cg::translation_profile_read(std::string(name).c_str(), profile)) {
            fprintf(stderr, "x_core_prebuild: unknown preset or unreadable profile %.*s (see presets)\n",
                    int(name.size()), name.data());
            return false;
        }
        return true;
    } else {
        fprintf(stderr, "x_core_prebuild: unknown preset or unreadable profile %.*s (see presets)\n",
                int(name.size()), name.data());
        return false;
    }
    if (shader_bounds) {
        profile.host.access_bounds = 1;
        cg_shader::shader_description_stamp(profile.host, profile.switches, profile.stamp);
    }
    return true;
}

bool apply_profile_switches(const cg::TranslationProfile &profile) {
    for (size_t i = 0; i < profile.switches.size(); ++i) {
        const auto &value = profile.switches[i];
        if (!setenv_(cg_shader::translation_switches[i], value ? value->c_str() : nullptr)) {
            fprintf(stderr, "x_core_prebuild: cannot apply a translation switch from the target profile\n");
            return false;
        }
    }
    return true;
}

int translate(int argc, char **argv) {
    if (argc < 6 || strcmp(argv[4], "--host")) return usage();
    CgCoreConfig target_cfg{};
    std::string icd;
    bool shader_bounds = false;
    if (!profile_options(6, argc, argv, target_cfg, &icd, nullptr, &shader_bounds)) return usage();
    const std::string_view name = argv[5];
    const bool is_named = name == "query" || name == "auto" || cg::translation_preset(name) != nullptr;
    if (!is_named && argc != 6) return usage();
    cg::TranslationProfile profile;
    if (!resolve_host_profile(name, target_cfg, icd, shader_bounds, !is_named, profile)) return 2;
    if (!apply_profile_switches(profile)) return 2;
    const std::string manifest = absolute(argv[2]), out = absolute(argv[3]);
    plat_file_mkdir_p(out.c_str());
    if (!plat_dir_exists(out.c_str())) {
        fprintf(stderr, "x_core_prebuild: cannot create %s\n", out.c_str());
        return 2;
    }
    CgCoreConfig cfg{};
    cfg.device = CG_DEVICE_NONE;
    cfg.cache_dir = out.c_str();
    cfg.prebuild = CG_PREBUILD_OFF;
    CgCoreHost host = {nullptr, nullptr, log_line};
    const char *why = "";
    CgCore *c = cg::core_create_profiled(&cfg, &host, profile, &why);
    if (!c) {
        fprintf(stderr, "x_core_prebuild: %s\n", why);
        return 2;
    }
    CgCorePrebuildStats stats{};
    const bool built = cg_core_prebuild(c, manifest.c_str(), 1, &stats) != 0;
    cg_core_destroy(c);
    if (!built) return 2;
    return stats.programs_failed || stats.programs_missing || stats.translation_variants_failed ||
                   stats.translation_write_failures ? 1 : 0;
}

uint32_t u32_at(const std::vector<uint8_t> &v, size_t off) {
    uint32_t x = 0;
    if (off + 4 <= v.size()) memcpy(&x, v.data() + off, 4);
    return x;
}

bool read_bytes(const std::string &path, std::vector<uint8_t> &out) {
    uint64_t n = 0;
    std::unique_ptr<uint8_t, decltype(&free)> buf(plat_file_read(path.c_str(), &n), free);
    if (!buf) return false;
    out.assign(buf.get(), buf.get() + n);
    return true;
}

struct StageInput {
    std::string name;
    std::vector<uint8_t> control, code;
    int stage = -1;
};

enum class LoadStage { ok, header_only, invalid };

LoadStage normalize_stage(std::vector<uint8_t> &ctl, std::vector<uint8_t> &code, int &stage_out,
                          std::array<uint8_t, CG_SHADER_KEY_SIZE> &key_out) {
    if (ctl.size() < 8 || u32_at(ctl, 0) != 0x98761234u) return LoadStage::invalid;
    const bool nvn2 = u32_at(ctl, 4) == 0xc9u;
    size_t csize = 0;
    uint32_t end = 0;
    if (nvn2) {
        if (ctl.size() < 0xc0) return LoadStage::invalid;
        csize = std::min(ctl.size(), size_t(cg_shader_nvn2_control_size(ctl.data())));
        uint16_t st = 0;
        memcpy(&st, ctl.data() + 0x56, 2);
        if (st != CG_SHADER_COMPUTE && u32_at(ctl, 0x38) <= CG_SHADER_HEADER_SIZE + 16)
            return LoadStage::header_only;
        end = u32_at(ctl, 0x44);
    } else {
        if (ctl.size() < 0x760) return LoadStage::invalid;
        const uint32_t declared = u32_at(ctl, 0x20);
        csize = (declared >= 0x760 && declared < CG_SHADER_NVN1_CONTROL_SIZE)
                    ? std::min(ctl.size(), size_t(declared))
                    : std::min(ctl.size(), size_t(CG_SHADER_NVN1_CONTROL_SIZE));
        end = u32_at(ctl, 0x704);
    }
    ctl.resize(csize);
    if (end && end < code.size()) code.resize(end);
    const CgShaderCode sc{ctl.data(), code.data(), uint32_t(code.size()), uint32_t(ctl.size())};
    if (!cg_shader_key(&sc, key_out.data())) return LoadStage::invalid;
    const int stage = cg_shader_stage(&sc);
    if (stage < 0 || stage > CG_SHADER_MESH) return LoadStage::invalid;
    stage_out = stage;
    return LoadStage::ok;
}

int translate_stages(int argc, char **argv) {
    if (argc < 6) return usage();
    const std::string stages_dir = absolute(argv[2]), out = absolute(argv[3]);
    std::string host_arg, icd, compute_manifest_dir;
    CgCoreConfig target_cfg{};
    bool shader_bounds = false;
    int depth_zero = 1;
    int requested_jobs = 0;
    for (int i = 4; i < argc; ++i) {
        const std::string_view a = argv[i];
        if (a == "--host" && i + 1 < argc) host_arg = argv[++i];
        else if (a == "--depth-mode" && i + 1 < argc) {
            const std::string_view mode = argv[++i];
            if (mode == "zero") depth_zero = 1;
            else if (mode == "minus-one-to-one") depth_zero = 0;
            else return usage();
        } else if (a == "--pipelines") target_cfg.pipelines = 1;
        else if (a == "--no-standins") target_cfg.no_standins = 1;
        else if (a == "--shader-bounds") shader_bounds = true;
        else if (a == "--icd" && i + 1 < argc) icd = absolute(argv[++i]);
        else if (a == "--jobs" && i + 1 < argc) {
            char *end = nullptr;
            const long v = strtol(argv[++i], &end, 10);
            if (!end || *end || v <= 0) return usage();
            requested_jobs = int(std::clamp(v, 1l, 64l));
        } else if (a == "--compute-manifest" && i + 1 < argc) compute_manifest_dir = absolute(argv[++i]);
        else if (a == "-v") verbose = 1;
        else return usage();
    }
    if (host_arg.empty()) return usage();
    if (!plat_dir_exists(stages_dir.c_str())) {
        fprintf(stderr, "x_core_prebuild: stages directory %s does not exist\n", stages_dir.c_str());
        return 2;
    }
    const bool is_named = host_arg == "query" || host_arg == "auto" || cg::translation_preset(host_arg) != nullptr;
    cg::TranslationProfile profile;
    if (!resolve_host_profile(host_arg, target_cfg, icd, shader_bounds, !is_named, profile)) return 2;
    if (!apply_profile_switches(profile)) return 2;
    if (!cg_shader_set_host(&profile.host)) {
        fprintf(stderr, "x_core_prebuild: cannot set translation host profile\n");
        return 2;
    }
    uint8_t stamp[CG_SHADER_KEY_SIZE];
    cg_shader_stamp(stamp);
    if (memcmp(stamp, profile.stamp, sizeof stamp)) {
        fprintf(stderr, "x_core_prebuild: translation profile stamp differs from this translator or its switches\n");
        return 2;
    }
    plat_file_mkdir_p(out.c_str());
    if (!plat_dir_exists(out.c_str())) {
        fprintf(stderr, "x_core_prebuild: cannot create %s\n", out.c_str());
        return 2;
    }

    std::vector<std::string> ctl_names, code_names, bin_names;
    auto collect = [](const char *name, void *ctx) {
        static_cast<std::vector<std::string> *>(ctx)->emplace_back(name);
        return 1;
    };
    plat_file_list(stages_dir.c_str(), ".ctl", collect, &ctl_names);
    plat_file_list(stages_dir.c_str(), ".code", collect, &code_names);
    plat_file_list(stages_dir.c_str(), ".bin", collect, &bin_names);
    std::sort(ctl_names.begin(), ctl_names.end());
    std::sort(bin_names.begin(), bin_names.end());
    const std::set<std::string> code_set(code_names.begin(), code_names.end());

    std::vector<StageInput> stages;
    std::set<std::array<uint8_t, CG_SHADER_KEY_SIZE>> seen;
    uint64_t duplicates = 0, header_only = 0, invalid = 0;
    auto accept = [&](const std::string &name, std::vector<uint8_t> ctl, std::vector<uint8_t> code) {
        int st = -1;
        std::array<uint8_t, CG_SHADER_KEY_SIZE> key{};
        const LoadStage kind = normalize_stage(ctl, code, st, key);
        if (kind == LoadStage::header_only) {
            ++header_only;
            return;
        }
        if (kind == LoadStage::invalid) {
            ++invalid;
            if (verbose) fprintf(stderr, "x_core_prebuild: invalid stage %s\n", name.c_str());
            return;
        }
        if (!seen.insert(key).second) {
            ++duplicates;
            return;
        }
        stages.push_back({name, std::move(ctl), std::move(code), st});
    };

    for (const std::string &name : ctl_names) {
        if (name.size() <= 4) continue;
        const std::string code_name = name.substr(0, name.size() - 4) + ".code";
        if (!code_set.count(code_name)) {
            ++invalid;
            if (verbose) fprintf(stderr, "x_core_prebuild: missing %s for %s\n", code_name.c_str(), name.c_str());
            continue;
        }
        std::vector<uint8_t> ctl, code;
        if (!read_bytes(stages_dir + "/" + name, ctl) || !read_bytes(stages_dir + "/" + code_name, code)) {
            ++invalid;
            continue;
        }
        accept(name, std::move(ctl), std::move(code));
    }
    for (const std::string &name : bin_names) {
        std::vector<uint8_t> bytes;
        if (!read_bytes(stages_dir + "/" + name, bytes)) {
            ++invalid;
            continue;
        }
        if (bytes.size() >= 32 && !memcmp(bytes.data(), "CGSTAGE1", 8)) {
            uint32_t hdr[3];
            memcpy(hdr, bytes.data() + 8, sizeof hdr);
            if (hdr[0] >= CG_PROG_SLOTS || 32ull + hdr[1] + hdr[2] != bytes.size()) {
                ++invalid;
                continue;
            }
            if (hdr[0] == CG_STAGE_MESH_PRIMITIVES) {
                ++header_only;
                continue;
            }
            std::vector<uint8_t> ctl(bytes.begin() + 32, bytes.begin() + 32 + hdr[1]);
            std::vector<uint8_t> code(bytes.begin() + 32 + hdr[1], bytes.end());
            accept(name, std::move(ctl), std::move(code));
            continue;
        }
        if (bytes.size() < 0xc0 || u32_at(bytes, 0) != 0x98761234u) {
            ++invalid;
            continue;
        }
        size_t csize = 0;
        if (u32_at(bytes, 4) == 0xc9u) {
            csize = std::min(bytes.size(), size_t(cg_shader_nvn2_control_size(bytes.data())));
        } else {
            const uint32_t declared = u32_at(bytes, 0x20);
            csize = (declared >= 0x760 && declared < CG_SHADER_NVN1_CONTROL_SIZE) ? declared : CG_SHADER_NVN1_CONTROL_SIZE;
            if (csize > bytes.size()) {
                ++invalid;
                continue;
            }
        }
        std::vector<uint8_t> ctl(bytes.begin(), bytes.begin() + csize);
        std::vector<uint8_t> code(bytes.begin() + csize, bytes.end());
        accept(name, std::move(ctl), std::move(code));
    }

    uint64_t stage_counts[CG_SHADER_STAGES] = {};
    for (const auto &s : stages) stage_counts[s.stage]++;

    uint64_t compute_recorded = 0, compute_failed = 0;
    if (!compute_manifest_dir.empty()) {
        plat_file_mkdir_p(compute_manifest_dir.c_str());
        cg::Manifest *cm = cg::manifest_open(compute_manifest_dir.c_str(), +[](const char *line) { log_line(nullptr, line); });
        if (!cm) {
            fprintf(stderr, "x_core_prebuild: cannot open compute manifest %s\n", compute_manifest_dir.c_str());
            return 2;
        }
        for (const auto &s : stages) {
            if (s.stage != CG_SHADER_COMPUTE) continue;
            const CgStageCode sc{uint32_t(s.stage), s.control.data(), s.code.data(),
                                 uint32_t(s.code.size()), uint32_t(s.control.size())};
            if (cg::manifest_record_program(cm, &sc, 1, depth_zero)) ++compute_recorded;
            else ++compute_failed;
        }
        cg::manifest_close(cm);
    }

    cg_shader::TranslationCache cache(out);
    const uint64_t t0 = plat_now_ns();
    std::atomic<size_t> next{0};
    std::atomic<uint64_t> translated_ok{0}, translated_failed{0};
    std::mutex err_mu;
    const unsigned workers = requested_jobs ? unsigned(requested_jobs) : std::clamp(plat_cpu_usable(), 1u, 16u);
    struct Worker {
        const std::vector<StageInput> *stages;
        cg_shader::TranslationCache *cache;
        uint32_t policy;
        int depth_zero;
        std::atomic<size_t> *next;
        std::atomic<uint64_t> *ok, *failed;
        std::mutex *err_mu;
    } ctx{&stages, &cache, profile.policy, depth_zero, &next, &translated_ok, &translated_failed, &err_mu};

    auto run_worker = [](void *arg) {
        auto &w = *static_cast<Worker *>(arg);
        for (;;) {
            const size_t idx = w.next->fetch_add(1, std::memory_order_relaxed);
            if (idx >= w.stages->size()) break;
            const StageInput &s = (*w.stages)[idx];
            const CgShaderCode sc{s.control.data(), s.code.data(), uint32_t(s.code.size()), uint32_t(s.control.size())};
            CgShaderStageInfo info{};
            info.depth_minus_one_to_one = uint8_t(!w.depth_zero);
            auto one = [&](const CgShaderStageInfo &si, const char *variant, uint32_t *inputs_out = nullptr) -> bool {
                CgShaderResult *res = nullptr;
                const CgShaderStatus st = w.cache->translate(&sc, &si, nullptr, 0, &res);
                if (st == CG_SHADER_OK) {
                    if (inputs_out)
                        if (const auto *refl = cg_shader_reflection(res)) *inputs_out = refl->inputs;
                    w.ok->fetch_add(1, std::memory_order_relaxed);
                    cg_shader_free(res);
                    return true;
                }
                w.failed->fetch_add(1, std::memory_order_relaxed);
                if (verbose) {
                    std::lock_guard lk(*w.err_mu);
                    fprintf(stderr, "x_core_prebuild: %s (%s): %s: %s\n", s.name.c_str(), variant,
                            cg_shader_status_name(st), cg_shader_reason(res));
                }
                cg_shader_free(res);
                return false;
            };
            if (s.stage == CG_SHADER_FRAGMENT && (w.policy & cg::TRANSLATE_MASK_NAN_GUARD))
                info.nan_guard_masked = 1;
            if (s.stage == CG_SHADER_GEOMETRY) {
                const bool emulate = (w.policy & cg::TRANSLATE_EMULATE_GEOMETRY) != 0;
                for (int t = 0; t <= CG_SHADER_TRIANGLES_ADJACENCY; ++t) {
                    info.input_topology = uint8_t(t);
                    if (emulate) {
                        info.geometry_emulation = 1;
                        one(info, "gs-cs");
                        info.geometry_emulation = 2;
                        one(info, "gs-draw");
                    } else {
                        info.geometry_emulation = 0;
                        one(info, "gs");
                    }
                }
            } else if (s.stage == CG_SHADER_VERTEX) {
                uint32_t inputs = 0;
                if (one(info, "base", &inputs) && (w.policy & cg::TRANSLATE_STANDINS) && inputs) {
                    info.vertex_pulling = 1;
                    one(info, "vs-pull");
                }
            } else {
                one(info, "base");
            }
        }
    };

    const unsigned spawn_n = stages.empty() ? 0 : std::min<unsigned>(workers, unsigned(stages.size()));
    std::vector<PlatThread *> threads;
    threads.reserve(spawn_n);
    for (unsigned i = 0; i < spawn_n; ++i) {
        if (auto *th = plat_thread_new_ex(run_worker, &ctx, "cg-xlate", 8u << 20)) threads.push_back(th);
    }
    if (threads.empty() && !stages.empty()) run_worker(&ctx);
    for (auto *th : threads) plat_thread_join(th);

    const auto cs = cache.stats();
    const double secs = (plat_now_ns() - t0) / 1e9;
    const uint64_t other = stage_counts[CG_SHADER_TESS_CONTROL] + stage_counts[CG_SHADER_TESS_EVAL] +
                           stage_counts[CG_SHADER_TASK] + stage_counts[CG_SHADER_MESH];
    printf("x_core_prebuild: %zu unique stages (vs %llu, fs %llu, gs %llu, cs %llu, other %llu; "
           "duplicates %llu, header-only %llu, invalid %llu)\n",
           stages.size(), (unsigned long long)stage_counts[CG_SHADER_VERTEX],
           (unsigned long long)stage_counts[CG_SHADER_FRAGMENT],
           (unsigned long long)stage_counts[CG_SHADER_GEOMETRY],
           (unsigned long long)stage_counts[CG_SHADER_COMPUTE],
           (unsigned long long)other, (unsigned long long)duplicates,
           (unsigned long long)header_only, (unsigned long long)invalid);
    printf("x_core_prebuild: %llu translated, %llu failed; translation cache %llu hits, %llu misses, "
           "%llu writes (%llu failed); %.2f s\n",
           (unsigned long long)translated_ok.load(), (unsigned long long)translated_failed.load(),
           (unsigned long long)cs.hits, (unsigned long long)cs.misses,
           (unsigned long long)cs.writes, (unsigned long long)cs.write_failures, secs);
    if (!compute_manifest_dir.empty())
        printf("x_core_prebuild: compute manifest %s/manifest.txt: %llu recorded, %llu failed\n",
               compute_manifest_dir.c_str(), (unsigned long long)compute_recorded, (unsigned long long)compute_failed);
    return translated_failed.load() || cs.write_failures || compute_failed ? 1 : 0;
}

int copy_bank(int argc, char **argv) {
    if (argc != 4) return usage();
    cg_shader::BankCopyStats stats;
    if (!cg_shader::copy_translation_bank(absolute(argv[2]), absolute(argv[3]), stats)) {
        fprintf(stderr, "x_core_prebuild: cannot open translation bank or destination\n");
        return 2;
    }
    printf("x_core_prebuild: bank %llu copied, %llu already present, %llu rejected, %llu failed\n",
           (unsigned long long)stats.copied, (unsigned long long)stats.existing,
           (unsigned long long)stats.rejected, (unsigned long long)stats.failed);
    return stats.rejected || stats.failed ? 1 : 0;
}

}   // namespace

int main(int argc, char **argv) {
    if (argc < 2) return usage();
    std::string cmd = argv[1];
    if (cmd == "build") return build(argc, argv);
    if (cmd == "export-host") return export_host(argc, argv);
    if (cmd == "presets" && argc == 2) {
        for (const auto &preset : cg::translation_presets())
            printf("%s v%u  %s\n", preset.name, preset.revision, preset.reference);
        return 0;
    }
    if (cmd == "query") return query(argc, argv);
    if (cmd == "translate") return translate(argc, argv);
    if (cmd == "translate-stages") return translate_stages(argc, argv);
    if (cmd == "export-bank" || cmd == "import-bank") return copy_bank(argc, argv);
    if (cmd == "sanitize") return sanitize(argc, argv);
    if (cmd == "merge") return merge(argc, argv);
    if (cmd == "list" && argc == 3) return list(argv[2]);
    return usage();
}
