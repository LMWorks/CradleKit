// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <atomic>
#include <string>
#include <vector>

#include "cradlegfx/shader.h"

namespace cg_shader {

inline constexpr char translation_bank_dir[] = "translations-v2";

struct BankCopyStats {
    uint64_t copied = 0, existing = 0, rejected = 0, failed = 0;
};

// Copies matching-format, checksummed entries. Driver binaries and manifests are separate.
bool copy_translation_bank(const std::string &source, const std::string &destination, BankCopyStats &stats);

struct CacheStats {
    uint64_t hits, misses, writes, write_failures;
};

class TranslationCache {
public:
    explicit TranslationCache(const std::string &cache_dir);
    CgShaderStatus translate(const CgShaderCode *code, const CgShaderStageInfo *info, const CgShaderAnswer *answers,
                             uint32_t count, CgShaderResult **out);
    CacheStats stats() const { return {hits.load(), misses.load(), writes.load(), write_failures.load()}; }

private:
    std::string dir;
    std::atomic<uint64_t> hits{0}, misses{0}, writes{0}, write_failures{0};
};

bool shader_has_hooks();
void shader_disk_key(const uint8_t *stage_key, CgShaderStage stage, const CgShaderStageInfo *info,
                     const CgShaderAnswer *answers, uint32_t count, uint8_t *key);
CgShaderStatus shader_disk_translate(const CgShaderCode *code, const CgShaderStageInfo *info,
                                     const CgShaderAnswer *answers, uint32_t count, CgShaderResult **out);
bool shader_materialize(CgShaderResult &result);
bool shader_host_nan_guard();
bool rewrite_int_outputs(const uint32_t *spirv, size_t words, const uint8_t color_types[8],
                         std::vector<uint32_t> &out);

} // namespace cg_shader
