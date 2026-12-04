// SPDX-License-Identifier: GPL-3.0-or-later
#include <cstdlib>
#include <cstring>
#include <memory>

#include "platform.h"
#include "shader/cg_shader_cache.h"
#include "t.h"

int main() {
    const char *tmp = getenv("TMPDIR");
    const std::string root = std::string(tmp ? tmp : ".") + "/cradle-translation-test-" +
                             std::to_string(plat_process_id()) + "-" + std::to_string(plat_now_ns());
    std::string entries = root + "/translations-v1";
    const uint32_t instructions[][4] = {
        {0x0000794d, 0, 0x03800000, 0},   // EXIT
        {0x00007947, 0xfffffff0, 0x0383ffff, 0x000fc000},
    };
    uint8_t control[CG_SHADER_CONTROL_SIZE] = {};
    auto word = [&](size_t off, uint32_t n) { memcpy(control + off, &n, 4); };
    word(0, 0x98761234);
    word(4, 0xc9);
    word(0x38, sizeof instructions);
    word(0x40, sizeof instructions);
    word(0x44, sizeof instructions);
    word(0x54, CG_SHADER_COMPUTE << 16);
    word(0x58, 32), word(0x5c, 1), word(0x60, 1);

    const CgShaderCode code{control, reinterpret_cast<const uint8_t *>(instructions), sizeof instructions, 0};
    using Result = std::unique_ptr<CgShaderResult, decltype(&cg_shader_free)>;
    auto translate = [&](cg_shader::TranslationCache &cache, const CgShaderAnswer *answer = nullptr) {
        CgShaderResult *r = nullptr;
        T_EQ_U64(cache.translate(&code, nullptr, answer, answer ? 1 : 0, &r), CG_SHADER_OK);
        if (cg_shader_status(r) != CG_SHADER_OK) fprintf(stderr, "%s\n", cg_shader_reason(r));
        return Result(r, cg_shader_free);
    };
    cg_shader::TranslationCache cache(root);
    const auto cold = translate(cache);
    T_EQ_U64(cache.stats().misses, 1);
    T_EQ_U64(cache.stats().writes, 1);
    // Use a fresh reader to prove the result came from disk.
    cg_shader::TranslationCache reopened(root);
    const auto warm = translate(reopened);
    T_EQ_U64(reopened.stats().hits, 1);
    T_EQ_U64(reopened.stats().writes, 0);
    if (cg_shader_status(cold.get()) != CG_SHADER_OK || cg_shader_status(warm.get()) != CG_SHADER_OK)
        return t_report("t_shader_cache");
    size_t cwords = 0, wwords = 0;
    const uint32_t *cspv = cg_shader_spirv(cold.get(), &cwords), *wspv = cg_shader_spirv(warm.get(), &wwords);
    T_CHECK(cwords && cwords == wwords && !memcmp(cspv, wspv, cwords * 4));
    const auto *refl = cg_shader_reflection(warm.get());
    T_CHECK(refl && refl->stage == CG_SHADER_COMPUTE && refl->workgroup[0] == 32);

    std::string file;
    plat_file_list(entries.c_str(), ".bin", [](const char *name, void *user) {
        *static_cast<std::string *>(user) = name;
        return 1;
    }, &file);
    T_CHECK(!file.empty());
    if (file.empty()) return t_report("t_shader_cache");
    file = entries + "/" + file;
    uint64_t n = 0;
    std::unique_ptr<uint8_t, decltype(&std::free)> bytes(plat_file_read(file.c_str(), &n), std::free);
    T_CHECK(bytes && n > 100);
    if (!bytes || n <= 100) return t_report("t_shader_cache");
    bytes.get()[n - 1] ^= 1;
    T_CHECK(plat_file_write(file.c_str(), bytes.get(), size_t(n)));
    translate(reopened);
    T_EQ_U64(reopened.stats().misses, 1);
    T_CHECK(plat_file_write(file.c_str(), "torn", 4));
    translate(reopened);
    T_EQ_U64(reopened.stats().misses, 2);
    T_EQ_U64(reopened.stats().writes, 2);
    const CgShaderAnswer answer{CG_SHADER_Q_CBUF_WORD, 3, 0, 8, 7};
    translate(reopened, &answer);
    T_EQ_U64(reopened.stats().misses, 3);
    translate(reopened, &answer);
    T_EQ_U64(reopened.stats().hits, 2);
    plat_file_list(entries.c_str(), ".bin", [](const char *name, void *user) {
        plat_file_delete(((*static_cast<const std::string *>(user)) + "/" + name).c_str());
        return 1;
    }, &entries);
    plat_fs_rmdir(entries.c_str());
    plat_fs_rmdir(root.c_str());
    return t_report("t_shader_cache");
}
