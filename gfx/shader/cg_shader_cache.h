// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <atomic>
#include <string>

#include "cradlegfx/shader.h"

namespace cg_shader {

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

} // namespace cg_shader
