// SPDX-License-Identifier: GPL-3.0-or-later
// The offline tool in fresh processes, using a synthetic NVN 2 compute stage.
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <initializer_list>
#include <string>
#include <vector>
#ifdef _WIN32
#include <process.h>
#else
#include <spawn.h>
#include <sys/wait.h>
extern char **environ;
#endif

#include "core/manifest.h"
#include "core/program.h"
#include "core/translation_profile.h"
#include "platform.h"
#include "core_window_stubs.h"
#include "shader/cg_shader_cache.h"
#include "shader/cg_shader_disk.h"
#include "t.h"

namespace {

namespace fs = std::filesystem;
using namespace cg_shader;

constexpr uint32_t instructions[] = {0x794d, 0, 0x03800000, 0, 0x7947, 0xfffffff0, 0x0383ffff, 0x000fc000};
constexpr unsigned slot = 5;

std::vector<uint8_t> control(size_t size) {
    std::vector<uint8_t> ctl(size);
    auto word = [&](size_t off, uint32_t n) { memcpy(ctl.data() + off, &n, sizeof n); };
    word(0, 0x98761234), word(4, 0xc9);
    word(0x38, sizeof instructions), word(0x40, sizeof instructions), word(0x44, sizeof instructions);
    word(0x54, CG_SHADER_COMPUTE << 16);
    word(0x58, 32), word(0x5c, 1), word(0x60, 1);
    return ctl;
}

CgShaderCode stage(const std::vector<uint8_t> &ctl) {
    return {ctl.data(), reinterpret_cast<const uint8_t *>(instructions), sizeof instructions, uint32_t(ctl.size())};
}

std::string hex(const uint8_t *bytes, size_t count) {
    std::string out;
    for (size_t i = 0; i < count; ++i) {
        char n[3];
        snprintf(n, sizeof n, "%02x", bytes[i]);
        out += n;
    }
    return out;
}

std::string fixture(const std::string &dir, uint32_t size) {
    const auto ctl = control(size);
    const auto code = stage(ctl);
    uint8_t hash[32]{};
    auto key_code = code;
    if (size > CG_SHADER_CONTROL_SIZE) key_code.control_size = CG_SHADER_CONTROL_SIZE;
    if (!cg_shader_key(&key_code, hash)) return {};

    // Program identity, for a single compute stage and zero-to-one depth.
    uint8_t ids[6 * 16 + 4]{}, id[16];
    memcpy(ids + slot * 16, hash, 16);
    ids[6 * 16] = 1;
    for (unsigned lane = 0; lane < 2; ++lane) {
        uint64_t h = 0xcbf29ce484222325ull ^ (0x50524f4743474b31ull + lane * 0x9e3779b97f4a7c15ull);
        for (uint8_t b : ids) h = (h ^ b) * 0x100000001b3ull;
        memcpy(id + 8 * lane, &h, sizeof h);
    }
    const std::string stages = dir + "/stages", manifest = dir + "/manifest.txt";
    plat_file_mkdir_p(stages.c_str());
    const uint32_t header[] = {slot, size, sizeof instructions, 0, 0, 0};
    DiskWriter binary;
    binary.raw("CGSTAGE1", 8);
    binary(header);
    binary.raw(ctl.data(), ctl.size());
    binary(instructions);
    const std::string short_key = hex(hash, 16);
    if (!plat_file_write((stages + "/" + short_key + ".bin").c_str(), binary.bytes.data(), binary.bytes.size())) return {};
    const std::string text = "cradlegfx-manifest 1\nP " + hex(id, 16) + " 1 5:" + short_key + "\n";
    return plat_file_write(manifest.c_str(), text.data(), text.size()) ? manifest : "";
}

int run(const std::string &exe, std::initializer_list<std::string> args) {
    std::vector<std::string> strings{exe};
    strings.insert(strings.end(), args.begin(), args.end());
    std::vector<char *> argv;
    for (auto &s : strings) argv.push_back(s.data());
    argv.push_back(nullptr);
#ifdef _WIN32
    const int result = (int)_spawnv(_P_WAIT, exe.c_str(), argv.data());
    if (result == -1) fprintf(stderr, "t_core_prebuild_tool: cannot launch %s: %s\n", exe.c_str(), strerror(errno));
    return result;
#else
    pid_t pid;
    if (posix_spawn(&pid, exe.c_str(), nullptr, nullptr, argv.data(), environ)) return -1;
    int status;
    pid_t result;
    do result = waitpid(pid, &status, 0);
    while (result < 0 && errno == EINTR);
    return result == pid && WIFEXITED(status) ? WEXITSTATUS(status) : -1;
#endif
}

CgShaderHost host(const char *kind) {
    CgShaderHost h{};
    if (kind[0] == 'b') {
        h.position_invariant = 1;
        h.no_denorm_flush32 = h.no_denorm_preserve32 = h.no_signed_zero16 = h.no_signed_zero32 = 1;
        h.nan_guard = h.broken_fragment_shuffle = h.no_geometry_stages = 1; // irrelevant for compute
    }
    if (kind[0] == 'c') h.int8 = 1; // an instruction-lowering capability
    return h;
}

int profile(const char *path, const char *kind) {
    const auto caps = host(kind);
    if (!cg_shader_set_host(&caps)) return 1;
    cg::TranslationProfile p;
    shader_target(p.host, p.switches);
    cg_shader_stamp(p.stamp);
    if (kind[0] == 's') p.stamp[0] ^= 1;
    return cg::translation_profile_write(path, p) ? 0 : 1;
}

// Compare the shared entry materialized on this target with a translation made directly for it.
int check_hit(const char *dir, const char *kind, uint32_t size) {
    const auto caps = host(kind);
    if (!cg_shader_set_host(&caps)) return 1;
    TranslationCache cache(dir);
    const auto ctl = control(size);
    const auto code = stage(ctl);
    const CgShaderStageInfo info{};
    CgShaderResult *cached = nullptr, *direct = nullptr;
    T_EQ_U64(cache.translate(&code, &info, nullptr, 0, &cached), CG_SHADER_OK);
    T_EQ_U64(cache.stats().hits, 1);
    T_EQ_U64(cg_shader_translate(&code, &info, nullptr, 0, &direct), CG_SHADER_OK);
    size_t n = 0, m = 0;
    const auto *a = cg_shader_spirv(cached, &n), *b = cg_shader_spirv(direct, &m);
    T_CHECK(a && b && n == m && !memcmp(a, b, n * sizeof(uint32_t)));
    cg_shader_free(cached);
    cg_shader_free(direct);
    return t_report("t_core_prebuild_tool (target materialization)");
}

size_t entries(const std::string &dir) {
    size_t count = 0;
    plat_file_list((dir + "/" + translation_bank_dir).c_str(), ".bin", [](const char *, void *user) {
        ++*static_cast<size_t *>(user);
        return 1;
    }, &count);
    return count;
}

std::string record_after_guest_overwrite(const std::string &dir) {
    auto guest_control = control(CG_SHADER_CONTROL_SIZE);
    const auto original_control = guest_control;
    uint32_t guest_code[sizeof instructions / sizeof *instructions];
    memcpy(guest_code, instructions, sizeof guest_code);
    const CgStageCode input{slot, guest_control.data(), reinterpret_cast<const uint8_t *>(guest_code),
                            sizeof guest_code, uint32_t(guest_control.size())};

    auto *manifest = cg::manifest_open(dir.c_str(), nullptr);
    TranslationCache cache(dir);
    cg::ProgramsConfig cfg{};
    cfg.depth_zero = 1;
    cfg.manifest = manifest;
    cfg.cache = &cache;
    cfg.residency_dir = dir.c_str();
    auto *programs = cg::programs_new(cfg);
    const uint64_t first_ms = 10;   // Hold the build until the simulated guest overwrites both ranges.
    auto *p = cg::programs_get(programs, cg::programs_add(programs, &input, 1, 1, &first_ms));
    memset(guest_code, 0x10, sizeof guest_code);
    memset(guest_control.data(), 0, guest_control.size());
    T_CHECK(cg::programs_ready(programs, p, 1));
    T_EQ_U64(cache.stats().writes, 1);
    cg::programs_free(programs);
    cg::manifest_close(manifest);

    const std::string path = dir + "/manifest.txt";
    cg::ManifestData md;
    T_CHECK(cg::manifest_read(path.c_str(), &md) == 1 && md.programs.size() == 1);
    if (md.programs.size() != 1) return {};
    uint32_t actual_slot = UINT32_MAX;
    std::vector<uint8_t> ctl, bytes;
    T_CHECK(cg::manifest_stage_load(path.c_str(), md.programs[0].stage_hash[slot], &actual_slot, &ctl, &bytes));
    T_CHECK(actual_slot == slot && ctl == original_control);
    T_CHECK(bytes.size() == sizeof instructions && !memcmp(bytes.data(), instructions, sizeof instructions));
    return path;
}

void first_use_residency(const std::string &dir) {
    const auto ctl = control(CG_SHADER_CONTROL_SIZE);
    const auto code = stage(ctl);
    const CgStageCode input{slot, ctl.data(), code.code, code.code_size, code.control_size};
    TranslationCache cache(dir);
    cg::ProgramsConfig cfg{};
    cfg.cache = &cache;
    cfg.residency_dir = dir.c_str();
    auto *programs = cg::programs_new(cfg);
    auto *cold = cg::programs_prebuild(programs, &input, 1, 1, 0, true);
    const uint32_t cold_id = cold->id;
    cg::programs_end_prebuild(programs, cold);
    T_CHECK(!cg::programs_get(programs, cold_id));
    const uint32_t live_id = cg::programs_add(programs, &input, 1, 1);
    auto *live = cg::programs_get(programs, live_id);
    T_CHECK(cg::programs_ready(programs, live, 0));
    T_CHECK(cg::programs_ready(programs, live, 0));
    T_CHECK(cg::programs_prebuild(programs, &input, 1, 1, 0, true) == live);
    cg::programs_end_prebuild(programs, live);
    T_CHECK(cg::programs_get(programs, live_id) == live);
    cg::programs_stop(programs);
    T_EQ_U64(cg::programs_restored(programs), 1);
    cg::programs_free(programs);

    programs = cg::programs_new(cfg);
    auto *adopted = cg::programs_prebuild(programs, &input, 1, 1, 0, true);
    std::vector<const cg::ProgramSummary *> summaries;
    uint64_t revision = 0;
    cg::programs_summaries(programs, summaries, revision);
    T_CHECK(!summaries[adopted->id]);
    T_EQ_U64(cg::programs_add(programs, &input, 1, 1), adopted->id);
    cg::programs_summaries(programs, summaries, revision);
    T_CHECK(summaries[adopted->id] == &adopted->sum);
    cg::programs_end_prebuild(programs, adopted);
    T_CHECK(cg::programs_ready(programs, adopted, 0));
    T_CHECK(!adopted->restore);
    T_EQ_U64(cg::programs_restored(programs), 0);
    cg::programs_free(programs);
}

void reject_invalid_stage(const std::string &tool, const std::string &root, const std::string &manifest,
                          const std::string &profile) {
    cg::ManifestData md;
    if (cg::manifest_read(manifest.c_str(), &md) != 1 || md.programs.size() != 1) {
        T_CHECK(false);
        return;
    }
    const std::string hash = cg::hex16(md.programs[0].stage_hash[slot]);
    cg::DrawKey draw{};
    auto *recording = cg::manifest_open(fs::path(manifest).parent_path().string().c_str(), nullptr);
    cg::manifest_import_draw(recording, md.programs[0].hash, draw, 25);
    cg::manifest_close(recording);

    const std::string clean = root + "/clean";
    T_EQ_U64(run(tool, {"sanitize", manifest, clean}), 0);
    cg::ManifestData kept;
    T_CHECK(cg::manifest_read((clean + "/manifest.txt").c_str(), &kept) == 1);
    T_CHECK(kept.draws.size() == 1 && kept.draws[0].first_ms == 25);
    T_EQ_U64(run(tool, {"translate", clean + "/manifest.txt", root + "/clean-bank", "--host", profile}), 0);
    T_EQ_U64(entries(root + "/clean-bank"), 1);
    const std::string path = (fs::path(manifest).parent_path() / "stages" / (hash + ".bin")).string();
    uint64_t size = 0;
    uint8_t *bytes = plat_file_read(path.c_str(), &size);
    if (!bytes || !size) {
        free(bytes);
        T_CHECK(false);
        return;
    }
    bytes[size - 1] ^= 1;
    T_CHECK(plat_file_write(path.c_str(), bytes, size));
    free(bytes);
    const std::string bad = root + "/rejected";
    T_EQ_U64(run(tool, {"translate", manifest, bad, "--host", profile}), 1);
    T_EQ_U64(entries(bad), 0);
    for (const auto &dir : {root + "/filtered", root + "/excluded"}) {
        if (dir == root + "/excluded") T_EQ_U64(run(tool, {"sanitize", clean + "/manifest.txt", dir, hash}), 0);
        else T_EQ_U64(run(tool, {"sanitize", manifest, dir}), 0);
        cg::ManifestData filtered;
        T_CHECK(cg::manifest_read((dir + "/manifest.txt").c_str(), &filtered) == 1 &&
                filtered.programs.empty() && filtered.draws.empty());
    }
}

} // namespace

int main(int argc, char **argv) {
    if (argc == 4 && !strcmp(argv[1], "profile")) return profile(argv[2], argv[3]);
    if ((argc == 4 || argc == 5) && !strcmp(argv[1], "check-hit"))
        return check_hit(argv[2], argv[3], argc == 5 ? CG_SHADER_CONTROL_SIZE : 0xc0);

    const auto exe = fs::absolute(argv[0]);
    const auto tool_path = exe.parent_path() / ("x_core_prebuild" + exe.extension().string());
    std::error_code tool_error;
    if (!fs::is_regular_file(tool_path, tool_error)) {
        fprintf(stderr, "t_core_prebuild_tool: missing companion executable %s\n", tool_path.string().c_str());
        return 1;
    }
    const std::string tool = tool_path.string();
    const char *tmp = getenv("TMPDIR");
    const std::string root = std::string(tmp ? tmp : ".") + "/cradle-bank-test-" +
                             std::to_string(plat_process_id()) + "-" + std::to_string(plat_now_ns());
    const auto input = fixture(root + "/input", 0xc0);
    const auto padded = fixture(root + "/legacy", 0x880);
    T_CHECK(!input.empty() && !padded.empty());
    const std::string a = root + "/a", b = root + "/b", c = root + "/c", stale = root + "/stale";
    for (const auto &p : {a, b, c, stale}) {
        const std::string kind = p == stale ? "s" : p.substr(p.size() - 1);
        T_EQ_U64(run(exe.string(), {"profile", p, kind}), 0);
    }
    const std::string bank = root + "/bank", portable = root + "/portable", runtime = root + "/runtime";
    T_EQ_U64(run(tool, {"translate", input, bank, "--host", a}), 0);
    T_EQ_U64(entries(bank), 1);
    T_EQ_U64(run(tool, {"export-bank", bank, portable}), 0);
    T_EQ_U64(run(tool, {"import-bank", portable, runtime}), 0);
    T_EQ_U64(run(tool, {"import-bank", portable, runtime}), 0);
    T_EQ_U64(run(exe.string(), {"check-hit", runtime, "b"}), 0);
    T_EQ_U64(run(tool, {"translate", input, runtime, "--host", b}), 0);
    T_EQ_U64(entries(runtime), 1);
    T_EQ_U64(run(tool, {"translate", input, runtime, "--host", c}), 0);
    T_EQ_U64(entries(runtime), 2);
    T_EQ_U64(run(tool, {"translate", padded, runtime, "--host", b}), 0);
    T_EQ_U64(entries(runtime), 3);
    T_EQ_U64(run(tool, {"translate", input, runtime, "--host", stale}), 2);
    T_CHECK(plat_file_write((portable + "/" + translation_bank_dir + "/broken.bin").c_str(), "torn", 4));
    T_EQ_U64(run(tool, {"import-bank", portable, runtime}), 1);
    T_EQ_U64(entries(runtime), 3);

    reject_invalid_stage(tool, root, fixture(root + "/tampered", 0xc0), a);
    const std::string recorded = root + "/recorded", exported = root + "/exported";
    first_use_residency(root + "/first-use");
    T_CHECK(!record_after_guest_overwrite(recorded).empty());
    T_EQ_U64(run(tool, {"export-bank", recorded, exported}), 0);
    T_EQ_U64(run(exe.string(), {"check-hit", exported, "a", "full-control"}), 0);

    const std::string named = root + "/named";
    T_EQ_U64(run(tool, {"presets"}), 0);
    T_EQ_U64(run(tool, {"translate", input, named, "--host", "steam-deck"}), 0);
    T_EQ_U64(entries(named), 1);
    T_EQ_U64(run(tool, {"translate", input, named, "--host", "ps5-radv", "--pipelines"}), 0);
    T_EQ_U64(entries(named), 1);
    T_EQ_U64(run(tool, {"translate", input, named, "--host", "unknown-preset"}), 2);

    // If a test ICD is set, also verify export and import through the live Vulkan prebuild path.
    if (getenv("VK_DRIVER_FILES")) {
        const std::string gpu = root + "/gpu-host", gpu_cache = root + "/gpu-cache";
        T_EQ_U64(run(tool, {"query", "--pipelines", "--capabilities"}), 0);
        T_EQ_U64(run(tool, {"translate", input, gpu_cache, "--host", "query", "--pipelines"}), 0);
        T_EQ_U64(entries(gpu_cache), 1);
        T_EQ_U64(run(tool, {"export-host", gpu, "--pipelines"}), 0);
        T_EQ_U64(run(tool, {"translate", input, gpu_cache, "--host", gpu}), 0);
        T_EQ_U64(entries(gpu_cache), 1);
        T_EQ_U64(run(tool, {"translate", input, runtime, "--host", gpu}), 0);
        T_EQ_U64(run(tool, {"export-bank", runtime, gpu_cache}), 0);
        const auto before = entries(gpu_cache);
        T_EQ_U64(run(tool, {"build", input, gpu_cache, "--pipelines", "--once"}), 0);
        T_EQ_U64(entries(gpu_cache), before);
    }
    std::error_code error;
    fs::remove_all(root, error);
    return t_report("t_core_prebuild_tool");
}
