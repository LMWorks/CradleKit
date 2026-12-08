// SPDX-License-Identifier: GPL-3.0-or-later
// ASTC decode for the Vulkan back end (vk_astc.cpp): blocks in a buffer to RGBA8 texels in a buffer, on the GPU.
#pragma once
#include <stdint.h>

#include <vulkan/vulkan_core.h>

namespace cg {

struct AstcTranscoder;
// NULL with *why set when the device cannot run it
AstcTranscoder *vk_astc_create(VkInstance inst, VkPhysicalDevice pd, VkDevice dev, uint32_t family,
                               PFN_vkGetInstanceProcAddr gipa, VkPipelineCache cache, bool cache_only, const char **why, bool *permanent);
void vk_astc_destroy(AstcTranscoder *a);   // after the GPU is idle
// Records the decode of w x h x slices texels of bw x bh blocks (tight rows of blocks at src_off) into dst at 0
int vk_astc_decode(AstcTranscoder *a, VkCommandBuffer cb, VkBuffer src, uint64_t src_off, uint64_t src_bytes, VkBuffer dst,
                   uint64_t dst_bytes, uint32_t w, uint32_t h, uint32_t slices, uint32_t bw, uint32_t bh, int srgb);
// The same decode into scratch (RGBA8, w * h * slices * 4 bytes), then BC3 or BC7 (bc 3 or 7) blocks into dst at 0
int vk_astc_to_bc(AstcTranscoder *a, VkCommandBuffer cb, VkBuffer src, uint64_t src_off, uint64_t src_bytes, VkBuffer scratch,
                  uint64_t scratch_bytes, VkBuffer dst, uint64_t dst_bytes, uint32_t w, uint32_t h, uint32_t slices,
                  uint32_t bw, uint32_t bh, int srgb, int bc);
// What the transcoder's results depend on besides its input: a hash of its decoder's and encoders' SPIR-V (the disk
// cache's entries are keyed with it, so a changed shader makes them miss)
uint64_t vk_astc_version(void);

}   // namespace cg
