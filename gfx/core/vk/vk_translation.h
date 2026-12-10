// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include "core/translation_profile.h"
#include <vulkan/vulkan_core.h>

namespace cg {

// The physical-device properties and feature bits used to derive a translation target.
struct VkTranslationCaps {
    VkDriverId driver{};
    uint32_t vendor = 0, device = 0;
    uint32_t storage_alignment = 0, storage_buffers = 0;
    int32_t min_gather_offset = 0, max_gather_offset = 0;
    bool float16 = false, int8 = false, int16 = false, float64 = false;
    bool storage_image_nonuniform = false, uniform_texel_nonuniform = false, storage_texel_nonuniform = false;
    bool barycentric = false, explicit_workgroup_layout = false, shared_int64 = false, image_int64 = false;
    bool denorm_flush32 = false, denorm_preserve32 = false, signed_zero16 = false, signed_zero32 = false;
    bool geometry = false, vertex_stores = false, draw_parameters = false;
    bool shader_objects = false, dynamic_vertex = false, dynamic_blend = false;
    uint32_t subgroup_size = 32;
    uint32_t min_subgroup_size = 32;
    uint32_t max_subgroup_size = 32;
    uint32_t max_compute_workgroup_subgroups = 0;
    VkShaderStageFlags required_subgroup_size_stages = 0;
    bool subgroup_size_control = false;
};

struct VkTranslationTarget {
    VkTranslationCaps caps;
    std::string name, driver;
    TranslationProfile profile;
};

TranslationProfile vk_translation_profile(const VkTranslationCaps &caps, const CgCoreConfig &cfg);
bool vk_query_translation(const CgCoreConfig &cfg, VkTranslationTarget &target, const char **why);

} // namespace cg
