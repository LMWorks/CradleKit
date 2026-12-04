// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <span>
#include <string_view>

#include "translation_profile.h"

namespace cg {

struct VkTranslationTarget;

struct TranslationPreset {
    const char *name;
    unsigned revision;
    const char *reference;
    CgShaderHost host;
    uint32_t policy, pipeline_policy;
};

std::span<const TranslationPreset> translation_presets();
const TranslationPreset *translation_preset(std::string_view name);
const TranslationPreset *translation_preset_for(const VkTranslationTarget &target);
TranslationProfile translation_preset_profile(const TranslationPreset &preset, const CgCoreConfig &cfg);
std::vector<std::string> translation_profile_differences(const TranslationProfile &preset, const TranslationProfile &actual);

} // namespace cg
