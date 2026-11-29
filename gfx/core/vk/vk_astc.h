// SPDX-License-Identifier: GPL-3.0-or-later
// ASTC decode for the Vulkan back end (vk_astc.cpp): blocks in a buffer to RGBA8 texels in a buffer, on the GPU.
#pragma once
#include <stdint.h>

#include <vulkan/vulkan_core.h>

namespace cg {

struct AstcTranscoder;
// NULL with *why set when the device cannot run it
AstcTranscoder *vk_astc_create(VkInstance inst, VkPhysicalDevice pd, VkDevice dev, uint32_t family,
                               PFN_vkGetInstanceProcAddr gipa, const char **why);
void vk_astc_destroy(AstcTranscoder *a);   // after the GPU is idle
// Records the decode of w x h x slices texels of bw x bh blocks (tight rows of blocks at src_off) into dst at 0
int vk_astc_decode(AstcTranscoder *a, VkCommandBuffer cb, VkBuffer src, uint64_t src_off, uint64_t src_bytes, VkBuffer dst,
                   uint64_t dst_bytes, uint32_t w, uint32_t h, uint32_t slices, uint32_t bw, uint32_t bh, int srgb);

}   // namespace cg
