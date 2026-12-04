// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <optional>
#include <string>
#include <vector>

#include "cradlegfx/core.h"
#include "cradlegfx/shader.h"

namespace cg {

enum : uint32_t {
    TRANSLATE_EMULATE_GEOMETRY = 1 << 0,
    TRANSLATE_STANDINS = 1 << 1,
    TRANSLATE_MASK_NAN_GUARD = 1 << 2,
    TRANSLATE_PIPELINES = 1 << 3,
    TRANSLATE_STATIC_BLEND = 1 << 4,
};
constexpr uint32_t translation_policy_mask = (TRANSLATE_STATIC_BLEND << 1) - 1;

struct TranslationProfile {
    CgShaderHost host{};
    uint32_t policy = 0;
    uint8_t stamp[CG_SHADER_KEY_SIZE]{};
    std::vector<std::optional<std::string>> switches;
};

// The profile and the toolkit share the translator's fixed list of environment switches.
bool translation_profile_read(const char *path, TranslationProfile &out);
bool translation_profile_write(const char *path, const TranslationProfile &profile);
CgCore *core_create_profiled(const CgCoreConfig *cfg, const CgCoreHost *host, const TranslationProfile &profile,
                             const char **why);

} // namespace cg
