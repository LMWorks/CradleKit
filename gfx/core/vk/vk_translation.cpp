// SPDX-License-Identifier: GPL-3.0-or-later
#include "vk_translation.h"

namespace cg {

TranslationProfile vk_translation_profile(const VkTranslationCaps &caps, const CgCoreConfig &cfg) {
    TranslationProfile profile;
    CgShaderHost &sh = profile.host;
    const bool metal = caps.driver == VK_DRIVER_ID_MOLTENVK || caps.driver == VK_DRIVER_ID_MESA_KOSMICKRISP;
    sh.subgroup_size = 32;
    sh.storage_alignment = caps.storage_alignment;
    sh.float16 = caps.float16, sh.int8 = caps.int8, sh.int16 = caps.int16, sh.float64 = caps.float64;
    sh.fragment_barycentric = caps.barycentric && caps.driver != VK_DRIVER_ID_MOLTENVK;
    sh.shared_int64_atomics = caps.explicit_workgroup_layout && caps.shared_int64;
    sh.image_int64_atomics = caps.image_int64;
    sh.no_geometry_stages = metal || !caps.geometry;
    sh.no_denorm_flush32 = !caps.denorm_flush32, sh.no_denorm_preserve32 = !caps.denorm_preserve32;
    sh.no_signed_zero16 = !caps.signed_zero16, sh.no_signed_zero32 = !caps.signed_zero32;
    // NVIDIA already returns zero for out-of-bounds fetches and computes matching positions across passes.
    sh.fetch_bounds = sh.position_invariant = caps.vendor != 0x10de;
    sh.nan_guard = metal;   // Metal's blender propagates NaN through a zero weight
    sh.texture_pools = 1;
    // Keep room for the other bindings. Larger tables fall back to descriptor sets, even on push-descriptor devices.
    sh.max_storage_buffers = caps.storage_buffers >= 80 ? 64 : (caps.storage_buffers > 24 ? caps.storage_buffers - 16 : 8);
    sh.storage_image_nonuniform = caps.storage_image_nonuniform;
    sh.uniform_texel_nonuniform = caps.uniform_texel_nonuniform;
    sh.storage_texel_nonuniform = caps.storage_texel_nonuniform;
    sh.min_gather_offset = (int16_t)caps.min_gather_offset, sh.max_gather_offset = (int16_t)caps.max_gather_offset;

    if (!cfg.no_geometry_emulation && (sh.no_geometry_stages || cfg.geometry_emulation) && caps.vertex_stores)
        profile.policy |= TRANSLATE_EMULATE_GEOMETRY;
    if (!caps.shader_objects || cfg.pipelines) {
        profile.policy |= TRANSLATE_PIPELINES;
        if (metal) profile.policy |= TRANSLATE_MASK_NAN_GUARD;
        if (!caps.dynamic_blend) profile.policy |= TRANSLATE_STATIC_BLEND;
        if (caps.draw_parameters && (cfg.standin_only || (!cfg.no_standins && !caps.dynamic_vertex)))
            profile.policy |= TRANSLATE_STANDINS;
    }
    return profile;
}

} // namespace cg
