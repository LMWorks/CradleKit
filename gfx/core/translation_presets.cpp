// SPDX-License-Identifier: GPL-3.0-or-later
#include "translation_presets.h"

#include "shader/cg_shader_disk.h"
#include "vk/vk_translation.h"

namespace cg {
namespace {

// Effective runtime descriptions. Keep the raw Vulkan capability fixtures in gfx/tests/translation_caps.h.
constexpr CgShaderHost nvidia_ada{
    .subgroup_size = 32, .storage_alignment = 16,
    .float16 = 1, .int8 = 1, .int16 = 1, .float64 = 1,
    .storage_image_nonuniform = 1, .uniform_texel_nonuniform = 1, .storage_texel_nonuniform = 1,
    .texture_pools = 1, .fragment_barycentric = 1, .shared_int64_atomics = 1, .image_int64_atomics = 1,
    .no_denorm_flush32 = 1, .no_denorm_preserve32 = 1,
    .max_storage_buffers = 64, .min_gather_offset = -32, .max_gather_offset = 31,
};

constexpr CgShaderHost radv{
    .subgroup_size = 64,
    .pinned_stages = (1u << CG_SHADER_COMPUTE) | (1u << CG_SHADER_FRAGMENT) | (1u << CG_SHADER_TASK) | (1u << CG_SHADER_MESH),
    .storage_alignment = 4,
    .float16 = 1, .int8 = 1, .int16 = 1, .float64 = 1,
    .storage_image_nonuniform = 1, .uniform_texel_nonuniform = 1, .storage_texel_nonuniform = 1,
    .position_invariant = 1, .fetch_bounds = 1, .texture_pools = 1,
    .fragment_barycentric = 1, .shared_int64_atomics = 1, .image_int64_atomics = 1,
    .max_storage_buffers = 64, .min_gather_offset = -32, .max_gather_offset = 31,
};

constexpr CgShaderHost apple_kosmickrisp{
    .subgroup_size = 32, .storage_alignment = 16,
    .float16 = 1, .int8 = 1, .int16 = 1,
    .storage_image_nonuniform = 1, .uniform_texel_nonuniform = 1, .storage_texel_nonuniform = 1,
    .nan_guard = 1, .position_invariant = 1, .fetch_bounds = 1, .texture_pools = 1,
    .no_geometry_stages = 1, .no_denorm_flush32 = 1, .no_denorm_preserve32 = 1,
    .max_storage_buffers = 64, .min_gather_offset = -8, .max_gather_offset = 7,
};

constexpr CgShaderHost apple_moltenvk = [] {
    auto host = apple_kosmickrisp;
    host.max_storage_buffers = 15;
    return host;
}();

constexpr CgShaderHost intel_anv_dg2{
    .subgroup_size = 32,
    .pinned_stages = (1u << CG_SHADER_COMPUTE) | (1u << CG_SHADER_TASK) | (1u << CG_SHADER_MESH),
    .storage_alignment = 4,
    .float16 = 1, .int8 = 1, .int16 = 1,
    .storage_image_nonuniform = 1, .uniform_texel_nonuniform = 1, .storage_texel_nonuniform = 1,
    .position_invariant = 1, .fetch_bounds = 1, .texture_pools = 1,
    .max_storage_buffers = 64, .min_gather_offset = -32, .max_gather_offset = 31,
};

constexpr uint32_t metal = TRANSLATE_EMULATE_GEOMETRY | TRANSLATE_STANDINS | TRANSLATE_MASK_NAN_GUARD |
                           TRANSLATE_PIPELINES | TRANSLATE_STATIC_BLEND;

// Revisions identify the published data. Keys hash the effective description and switches, so a renamed preset
// still shares entries with a matching live target. Prebuild policy selects variants with their own keys.
constexpr TranslationPreset presets[] = {
    {"nvidia-ada", 1, "GeForce RTX 4060 desktop/laptop, NVIDIA proprietary driver", nvidia_ada, 0, TRANSLATE_PIPELINES},
    {"radv-rdna2", 2, "RADV RDNA2; reference translation class from Van Gogh and gfx1013", radv, 0, TRANSLATE_PIPELINES},
    {"radv-rdna3", 2, "Radeon RX 7900 XTX (Navi 31), RADV Mesa 26.0.6", radv, 0, TRANSLATE_PIPELINES},
    {"steam-deck", 2, "Steam Deck (Van Gogh), RADV Mesa 26.2.0-devel", radv, 0, TRANSLATE_PIPELINES},
    {"apple-kosmickrisp", 1, "Apple M4, KosmicKrisp (Metal 4)", apple_kosmickrisp, metal, metal},
    {"apple-moltenvk", 1, "Apple M4, MoltenVK 1.4.2 with Metal argument buffers", apple_moltenvk, metal, metal},
    {"intel-anv-dg2", 2, "Intel Arc A770 (DG2), ANV Mesa 25.0.2", intel_anv_dg2, TRANSLATE_PIPELINES, TRANSLATE_PIPELINES},
    {"ps5-radv", 2, "PS5 gfx1013 RADV host model, Mesa 26.2.0 (0f86253f67)", radv, 0, TRANSLATE_PIPELINES},
};

template<class T> std::string field_value(const T &value) {
    if constexpr (std::is_array_v<T>) {
        std::string s;
        for (const auto &v : value) {
            if (!s.empty()) s += ",";
            s += std::to_string(v);
        }
        return s;
    } else {
        return std::to_string(value);
    }
}

} // namespace

std::span<const TranslationPreset> translation_presets() { return presets; }

const TranslationPreset *translation_preset(std::string_view name) {
    for (const auto &preset : presets)
        if (preset.name == name) return &preset;
    return nullptr;
}

const TranslationPreset *translation_preset_for(const VkTranslationTarget &target) {
    const std::string_view name = target.name;
    const auto &caps = target.caps;
    switch (caps.driver) {
    case VK_DRIVER_ID_NVIDIA_PROPRIETARY:
        if (name.find("GeForce RTX 40") != name.npos) return translation_preset("nvidia-ada");
        break;
    case VK_DRIVER_ID_MESA_RADV:
        if (name.find("PlayStation 5") != name.npos) return translation_preset("ps5-radv");
        if (name.find("VANGOGH") != name.npos || name.find("SEPHIROTH") != name.npos || caps.device == 0x1435)
            return translation_preset("steam-deck");
        if (name.find("NAVI2") != name.npos) return translation_preset("radv-rdna2");
        if (name.find("NAVI3") != name.npos) return translation_preset("radv-rdna3");
        break;
    case VK_DRIVER_ID_MESA_KOSMICKRISP:
        if (caps.vendor == 0x106b) return translation_preset("apple-kosmickrisp");
        break;
    case VK_DRIVER_ID_MOLTENVK:
        if (caps.vendor == 0x106b) return translation_preset("apple-moltenvk");
        break;
    case VK_DRIVER_ID_INTEL_OPEN_SOURCE_MESA:
        if (caps.device == 0x56a0 || name.find("(DG2)") != name.npos) return translation_preset("intel-anv-dg2");
        break;
    default:
        break;
    }
    return nullptr;
}

TranslationProfile translation_preset_profile(const TranslationPreset &preset, const CgCoreConfig &cfg) {
    TranslationProfile profile;
    profile.host = preset.host;
    profile.policy = cfg.pipelines ? preset.pipeline_policy : preset.policy;
    if (cfg.no_standins) profile.policy &= ~TRANSLATE_STANDINS;
    for (auto key = cg_shader::translation_switches; *key; ++key) profile.switches.emplace_back();
    cg_shader::shader_description_stamp(profile.host, profile.switches, profile.stamp);
    return profile;
}

std::vector<std::string> translation_profile_differences(const TranslationProfile &preset, const TranslationProfile &actual) {
    std::vector<std::string> differences;
    cg_shader::named_host_fields([&](const char *name, auto member) {
        const auto &expected = preset.host.*member, &observed = actual.host.*member;
        if (std::memcmp(&expected, &observed, sizeof expected))
            differences.emplace_back(std::string(name) + " " + field_value(expected) + " -> " + field_value(observed));
    });
    constexpr const char *policies[] = {"emulate_geometry", "standins", "guard_by_blend", "pipelines", "static_blend"};
    static_assert((1u << std::size(policies)) - 1 == translation_policy_mask);
    for (size_t i = 0; i < std::size(policies); ++i) {
        const bool expected = preset.policy >> i & 1, observed = actual.policy >> i & 1;
        if (expected != observed)
            differences.emplace_back(std::string(policies[i]) + (expected ? " 1 -> 0" : " 0 -> 1"));
    }
    for (size_t i = 0; i < actual.switches.size(); ++i) {
        if (preset.switches[i] != actual.switches[i])
            differences.emplace_back(std::string(cg_shader::translation_switches[i]) + " " +
                                     preset.switches[i].value_or("(unset)") + " -> " + actual.switches[i].value_or("(unset)"));
    }
    return differences;
}

} // namespace cg
