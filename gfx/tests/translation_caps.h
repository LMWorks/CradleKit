// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include "core/vk/vk_translation.h"

namespace translation_fixtures {

using cg::VkTranslationCaps;

// Steam Deck: Hookshot's bake/vkinfo.json, Mesa 5c65d4fc31 (SteamOS).
constexpr VkTranslationCaps steam_deck{
    .driver = VK_DRIVER_ID_MESA_RADV, .vendor = 0x1002, .device = 0x1435,
    .storage_alignment = 4, .storage_buffers = 8388606, .min_gather_offset = -32, .max_gather_offset = 31,
    .float16 = true, .int8 = true, .int16 = true, .float64 = true,
    .storage_image_nonuniform = true, .uniform_texel_nonuniform = true, .storage_texel_nonuniform = true,
    .barycentric = true, .explicit_workgroup_layout = true, .shared_int64 = true, .image_int64 = true,
    .denorm_flush32 = true, .denorm_preserve32 = true, .signed_zero16 = true, .signed_zero32 = true,
    .geometry = true, .vertex_stores = true, .draw_parameters = true,
    .shader_objects = true, .dynamic_vertex = true, .dynamic_blend = true,
    .subgroup_size = 64, .min_subgroup_size = 32, .max_subgroup_size = 64,
    .max_compute_workgroup_subgroups = UINT32_MAX,
    .required_subgroup_size_stages = VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_FRAGMENT_BIT |
                                     VK_SHADER_STAGE_TASK_BIT_EXT | VK_SHADER_STAGE_MESH_BIT_EXT,
    .subgroup_size_control = true,
};

// RADV host model: physical-device query on macOS with Mesa 0f86253f67 and RADV_FORCE_FAMILY=gfx1013.
constexpr VkTranslationCaps ps5_radv = [] {
    auto caps = steam_deck;
    caps.device = 0;
    return caps;
}();

// RX 7900 XTX: vulkaninfo on Mesa 26.0.6, gist Patola/27a40d67ab63e2128feb23ce055e0ee3.
constexpr VkTranslationCaps radv_rdna3 = [] {
    auto caps = steam_deck;
    caps.device = 0x744c;
    return caps;
}();

// RTX 4060-class: Linux vulkaninfo from OpenBenchmarking and the RTX 4060 Laptop Windows 572.70 core log.
// The Windows log independently confirms the storage-buffer limit, shader objects and the three optional ops.
constexpr VkTranslationCaps nvidia_ada{
    .driver = VK_DRIVER_ID_NVIDIA_PROPRIETARY, .vendor = 0x10de, .device = 0x2882,
    .storage_alignment = 16, .storage_buffers = 1048576, .min_gather_offset = -32, .max_gather_offset = 31,
    .float16 = true, .int8 = true, .int16 = true, .float64 = true,
    .storage_image_nonuniform = true, .uniform_texel_nonuniform = true, .storage_texel_nonuniform = true,
    .barycentric = true, .explicit_workgroup_layout = true, .shared_int64 = true, .image_int64 = true,
    .signed_zero16 = true, .signed_zero32 = true, .geometry = true, .vertex_stores = true, .draw_parameters = true,
    .shader_objects = true, .dynamic_vertex = true, .dynamic_blend = true,
    .subgroup_size = 32, .min_subgroup_size = 32, .max_subgroup_size = 32,
    .subgroup_size_control = true,
};

// M4 Metal: recorded pool limits and geometry/pipeline path in gfx/core/README.md.
// KosmicKrisp: Mesa ae820e242697, kk_physical_device.c and kk_private.h.
constexpr VkTranslationCaps kosmickrisp{
    .driver = VK_DRIVER_ID_MESA_KOSMICKRISP, .vendor = 0x106b, .device = 100,
    .storage_alignment = 16, .storage_buffers = 1048576, .min_gather_offset = -8, .max_gather_offset = 7,
    .float16 = true, .int8 = true, .int16 = true,
    .storage_image_nonuniform = true, .uniform_texel_nonuniform = true, .storage_texel_nonuniform = true,
    .explicit_workgroup_layout = true, .signed_zero16 = true, .signed_zero32 = true,
    .vertex_stores = true, .draw_parameters = true,
    .subgroup_size = 32, .min_subgroup_size = 32, .max_subgroup_size = 32,
    .max_compute_workgroup_subgroups = 32, .subgroup_size_control = true,
};

// MoltenVK 1.4.2 MVKDevice.mm: 31 base storage slots per stage, separate from the update-after-bind pool limit.
constexpr VkTranslationCaps moltenvk{
    .driver = VK_DRIVER_ID_MOLTENVK, .vendor = 0x106b,
    .storage_alignment = 16, .storage_buffers = 31, .min_gather_offset = -8, .max_gather_offset = 7,
    .float16 = true, .int8 = true, .int16 = true,
    .storage_image_nonuniform = true, .uniform_texel_nonuniform = true, .storage_texel_nonuniform = true,
    .barycentric = true, .signed_zero16 = true, .signed_zero32 = true,
    .vertex_stores = true, .draw_parameters = true,
    .subgroup_size = 32, .min_subgroup_size = 32, .max_subgroup_size = 32,
    .max_compute_workgroup_subgroups = 32, .subgroup_size_control = true,
};

// Arc A770: Mesa 25.0.2-arch1.2, vulkaninfo in Arch Linux Forums topic 304625.
constexpr VkTranslationCaps intel_dg2{
    .driver = VK_DRIVER_ID_INTEL_OPEN_SOURCE_MESA, .vendor = 0x8086, .device = 0x56a0,
    .storage_alignment = 4, .storage_buffers = 33554432, .min_gather_offset = -32, .max_gather_offset = 31,
    .float16 = true, .int8 = true, .int16 = true,
    .storage_image_nonuniform = true, .uniform_texel_nonuniform = true, .storage_texel_nonuniform = true,
    .explicit_workgroup_layout = true, .denorm_flush32 = true, .denorm_preserve32 = true,
    .signed_zero16 = true, .signed_zero32 = true, .geometry = true, .vertex_stores = true, .draw_parameters = true,
    .dynamic_vertex = true, .dynamic_blend = true,
    .subgroup_size = 32, .min_subgroup_size = 8, .max_subgroup_size = 32,
    .max_compute_workgroup_subgroups = 128,
    .required_subgroup_size_stages = VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_TASK_BIT_EXT | VK_SHADER_STAGE_MESH_BIT_EXT,
    .subgroup_size_control = true,
};

} // namespace translation_fixtures
