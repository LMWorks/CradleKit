// SPDX-License-Identifier: GPL-3.0-or-later
// NVN formats (nvn.h NVNformat numbers) as Vulkan formats: images and vertex attributes.
#include "vk_int.h"

namespace cg {

VkFormat vk_format(uint32_t f) {
    switch (f) {
    case 0x01: return VK_FORMAT_R8_UNORM;
    case 0x02: return VK_FORMAT_R8_SNORM;
    case 0x03: return VK_FORMAT_R8_UINT;
    case 0x04: return VK_FORMAT_R8_SINT;
    case 0x05: return VK_FORMAT_R16_SFLOAT;
    case 0x06: return VK_FORMAT_R16_UNORM;
    case 0x07: return VK_FORMAT_R16_SNORM;
    case 0x08: return VK_FORMAT_R16_UINT;
    case 0x09: return VK_FORMAT_R16_SINT;
    case 0x0a: return VK_FORMAT_R32_SFLOAT;
    case 0x0b: return VK_FORMAT_R32_UINT;
    case 0x0c: return VK_FORMAT_R32_SINT;
    case 0x0d: return VK_FORMAT_R8G8_UNORM;
    case 0x0e: return VK_FORMAT_R8G8_SNORM;
    case 0x0f: return VK_FORMAT_R8G8_UINT;
    case 0x10: return VK_FORMAT_R8G8_SINT;
    case 0x11: return VK_FORMAT_R16G16_SFLOAT;
    case 0x12: return VK_FORMAT_R16G16_UNORM;
    case 0x13: return VK_FORMAT_R16G16_SNORM;
    case 0x14: return VK_FORMAT_R16G16_UINT;
    case 0x15: return VK_FORMAT_R16G16_SINT;
    case 0x16: return VK_FORMAT_R32G32_SFLOAT;
    case 0x17: return VK_FORMAT_R32G32_UINT;
    case 0x18: return VK_FORMAT_R32G32_SINT;
    case 0x25: return VK_FORMAT_R8G8B8A8_UNORM;
    case 0x26: return VK_FORMAT_R8G8B8A8_SNORM;
    case 0x27: return VK_FORMAT_R8G8B8A8_UINT;
    case 0x28: return VK_FORMAT_R8G8B8A8_SINT;
    case 0x29: return VK_FORMAT_R16G16B16A16_SFLOAT;
    case 0x2a: return VK_FORMAT_R16G16B16A16_UNORM;
    case 0x2b: return VK_FORMAT_R16G16B16A16_SNORM;
    case 0x2c: return VK_FORMAT_R16G16B16A16_UINT;
    case 0x2d: return VK_FORMAT_R16G16B16A16_SINT;
    case 0x2e: return VK_FORMAT_R32G32B32A32_SFLOAT;
    case 0x2f: return VK_FORMAT_R32G32B32A32_UINT;
    case 0x30: return VK_FORMAT_R32G32B32A32_SINT;
    case 0x31: return VK_FORMAT_S8_UINT;
    case 0x32: return VK_FORMAT_D16_UNORM;
    case 0x33: return VK_FORMAT_X8_D24_UNORM_PACK32;
    case 0x34: return VK_FORMAT_D32_SFLOAT;
    case 0x35: return VK_FORMAT_D24_UNORM_S8_UINT;
    case 0x36: return VK_FORMAT_D32_SFLOAT_S8_UINT;
    case 0x37: return VK_FORMAT_R8G8B8A8_SRGB;
    case 0x38: return VK_FORMAT_R8G8B8A8_SRGB;
    // NVN names packed components from the least significant bit (R in the low bits), Vulkan from the most significant
    case 0x39: return VK_FORMAT_A4B4G4R4_UNORM_PACK16;
    case 0x3a: return VK_FORMAT_A1B5G5R5_UNORM_PACK16_KHR;   // (needs maintenance5: vk_format_dev for images)
    case 0x3b: return VK_FORMAT_A1B5G5R5_UNORM_PACK16_KHR;
    case 0x3c: return VK_FORMAT_B5G6R5_UNORM_PACK16;
    case 0x3d: return VK_FORMAT_A2B10G10R10_UNORM_PACK32;
    case 0x3e: return VK_FORMAT_A2B10G10R10_UINT_PACK32;
    case 0x3f: return VK_FORMAT_B10G11R11_UFLOAT_PACK32;
    case 0x40: return VK_FORMAT_E5B9G9R9_UFLOAT_PACK32;
    case 0x41: return VK_FORMAT_BC1_RGB_UNORM_BLOCK;
    case 0x42: return VK_FORMAT_BC1_RGBA_UNORM_BLOCK;
    case 0x43: return VK_FORMAT_BC2_UNORM_BLOCK;
    case 0x44: return VK_FORMAT_BC3_UNORM_BLOCK;
    case 0x45: return VK_FORMAT_BC1_RGB_SRGB_BLOCK;
    case 0x46: return VK_FORMAT_BC1_RGBA_SRGB_BLOCK;
    case 0x47: return VK_FORMAT_BC2_SRGB_BLOCK;
    case 0x48: return VK_FORMAT_BC3_SRGB_BLOCK;
    case 0x49: return VK_FORMAT_BC4_UNORM_BLOCK;
    case 0x4a: return VK_FORMAT_BC4_SNORM_BLOCK;
    case 0x4b: return VK_FORMAT_BC5_UNORM_BLOCK;
    case 0x4c: return VK_FORMAT_BC5_SNORM_BLOCK;
    case 0x4d: return VK_FORMAT_BC7_UNORM_BLOCK;
    case 0x4e: return VK_FORMAT_BC7_SRGB_BLOCK;
    case 0x4f: return VK_FORMAT_BC6H_SFLOAT_BLOCK;
    case 0x50: return VK_FORMAT_BC6H_UFLOAT_BLOCK;
    case 0x6d: return VK_FORMAT_R8G8B8A8_UNORM;   // RGBX: alpha read as one by the view's swizzle
    case 0x71: return VK_FORMAT_R16G16B16A16_SFLOAT;
    case 0x76: return VK_FORMAT_R32G32B32A32_SFLOAT;
    case 0x99: return VK_FORMAT_B8G8R8A8_UNORM;
    case 0x9a: return VK_FORMAT_B8G8R8A8_UNORM;
    case 0x9b: return VK_FORMAT_B8G8R8A8_SRGB;
    case 0x9c: return VK_FORMAT_B8G8R8A8_SRGB;
    default: break;
    }
    if (f >= 0x79 && f <= 0x94) {   // ASTC: the device must have it (a transcode is the next step)
        static const VkFormat astc[14] = {
            VK_FORMAT_ASTC_4x4_UNORM_BLOCK, VK_FORMAT_ASTC_5x4_UNORM_BLOCK, VK_FORMAT_ASTC_5x5_UNORM_BLOCK,
            VK_FORMAT_ASTC_6x5_UNORM_BLOCK, VK_FORMAT_ASTC_6x6_UNORM_BLOCK, VK_FORMAT_ASTC_8x5_UNORM_BLOCK,
            VK_FORMAT_ASTC_8x6_UNORM_BLOCK, VK_FORMAT_ASTC_8x8_UNORM_BLOCK, VK_FORMAT_ASTC_10x5_UNORM_BLOCK,
            VK_FORMAT_ASTC_10x6_UNORM_BLOCK, VK_FORMAT_ASTC_10x8_UNORM_BLOCK, VK_FORMAT_ASTC_10x10_UNORM_BLOCK,
            VK_FORMAT_ASTC_12x10_UNORM_BLOCK, VK_FORMAT_ASTC_12x12_UNORM_BLOCK};
        VkFormat u = astc[(f - 0x79) % 14];
        return f >= 0x87 ? (VkFormat)(u + 1) : u;   // each _SRGB follows its _UNORM
    }
    return VK_FORMAT_UNDEFINED;
}

VkFormat vk_vertex_format(uint32_t f) {
    // 32-bit integer attributes as the float format of their size: the translation reads every attribute as float
    // words holding the raw bits (CgShaderStageInfo.attribute_types' default), and an integer format would be
    // converted to float on the way (Metal's fetch does: Unreal's per-draw primitive index 1 became 1.0, 0x3f800000)
    switch (f) {
    case 0xb: case 0xc: return VK_FORMAT_R32_SFLOAT;                // R32UI, R32I
    case 0x17: case 0x18: return VK_FORMAT_R32G32_SFLOAT;           // RG32UI, RG32I
    case 0x23: case 0x24: return VK_FORMAT_R32G32B32_SFLOAT;        // RGB32UI, RGB32I
    case 0x2f: case 0x30: return VK_FORMAT_R32G32B32A32_SFLOAT;     // RGBA32UI, RGBA32I
    default: break;
    }
    switch (f) {
    case 0x19: return VK_FORMAT_R8G8B8_UNORM;
    case 0x1a: return VK_FORMAT_R8G8B8_SNORM;
    case 0x1b: return VK_FORMAT_R8G8B8_UINT;
    case 0x1c: return VK_FORMAT_R8G8B8_SINT;
    case 0x1d: return VK_FORMAT_R16G16B16_SFLOAT;
    case 0x1e: return VK_FORMAT_R16G16B16_UNORM;
    case 0x1f: return VK_FORMAT_R16G16B16_SNORM;
    case 0x20: return VK_FORMAT_R16G16B16_UINT;
    case 0x21: return VK_FORMAT_R16G16B16_SINT;
    case 0x22: return VK_FORMAT_R32G32B32_SFLOAT;
    case 0x23: return VK_FORMAT_R32G32B32_UINT;
    case 0x24: return VK_FORMAT_R32G32B32_SINT;
    case 0x51: return VK_FORMAT_R8_USCALED;
    case 0x52: return VK_FORMAT_R8_SSCALED;
    case 0x53: return VK_FORMAT_R16_USCALED;
    case 0x54: return VK_FORMAT_R16_SSCALED;
    case 0x57: return VK_FORMAT_R8G8_USCALED;
    case 0x58: return VK_FORMAT_R8G8_SSCALED;
    case 0x59: return VK_FORMAT_R16G16_USCALED;
    case 0x5a: return VK_FORMAT_R16G16_SSCALED;
    case 0x5d: return VK_FORMAT_R8G8B8_USCALED;
    case 0x5e: return VK_FORMAT_R8G8B8_SSCALED;
    case 0x5f: return VK_FORMAT_R16G16B16_USCALED;
    case 0x60: return VK_FORMAT_R16G16B16_SSCALED;
    case 0x63: return VK_FORMAT_R8G8B8A8_USCALED;
    case 0x64: return VK_FORMAT_R8G8B8A8_SSCALED;
    case 0x65: return VK_FORMAT_R16G16B16A16_USCALED;
    case 0x66: return VK_FORMAT_R16G16B16A16_SSCALED;
    case 0x69: return VK_FORMAT_A2B10G10R10_SNORM_PACK32;
    case 0x6a: return VK_FORMAT_A2B10G10R10_SINT_PACK32;
    default: return vk_format(f);
    }
}

// RGBA4, RGB5, RGB5A1 and RGB565 (0x39-0x3c): the Vulkan format of the same bits where the device samples and renders
// it, else one with the components in other places, which the sampled view's swizzle puts right (vk_img_view). Vulkan
// 1.3 leaves A4B4G4R4 and B5G6R5 optional, and Metal has only the other orders.
void vk_format_init(Vk *v, bool maintenance5) {
    enum : uint8_t { R = 2, G, B, A };
    struct Row { uint32_t nvn; VkFormat fmt; uint8_t order[4]; bool maintenance5; };
    static const Row rows[] = {
        {0x39, VK_FORMAT_A4B4G4R4_UNORM_PACK16, {}, false},
        {0x39, VK_FORMAT_B4G4R4A4_UNORM_PACK16, {A, R, G, B}, false},
        {0x39, VK_FORMAT_R4G4B4A4_UNORM_PACK16, {A, B, G, R}, false},
        {0x3a, VK_FORMAT_A1B5G5R5_UNORM_PACK16_KHR, {}, true},
        {0x3a, VK_FORMAT_A1R5G5B5_UNORM_PACK16, {B, G, R, A}, false},
        {0x3b, VK_FORMAT_A1B5G5R5_UNORM_PACK16_KHR, {}, true},
        {0x3b, VK_FORMAT_A1R5G5B5_UNORM_PACK16, {B, G, R, A}, false},
        {0x3c, VK_FORMAT_B5G6R5_UNORM_PACK16, {}, false},
        {0x3c, VK_FORMAT_R5G6B5_UNORM_PACK16, {B, G, R, A}, false},
    };
    const VkFormatFeatureFlags sampled = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
    for (VkFormatFeatureFlags need : {sampled | VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT, sampled})
        for (const Row &row : rows) {
            Vk::PackedFormat &p = v->packed16[row.nvn - 0x39];
            if (p.fmt != VK_FORMAT_UNDEFINED || (row.maintenance5 && !maintenance5)) continue;
            VkFormatProperties fp;
            vkGetPhysicalDeviceFormatProperties(v->pd, row.fmt, &fp);
            if ((fp.optimalTilingFeatures & need) != need) continue;
            p.fmt = row.fmt;
            memcpy(p.order, row.order, sizeof p.order);
        }
}

const uint8_t *vk_format_order(const Vk *v, uint32_t f) {
    if (f < 0x39 || f > 0x3c) return nullptr;
    const Vk::PackedFormat &p = v->packed16[f - 0x39];
    return p.fmt != VK_FORMAT_UNDEFINED && p.order[0] ? p.order : nullptr;
}

// Depth images never leave the GPU (vk_img_prepare, vk_img_write_back), so a device without 24-bit depth attachments
// takes 32-bit float depth in their place: the same values to sampling and testing, the depth bias's unit aside
VkFormat vk_format_dev(const Vk *v, uint32_t f) {
    if (f >= 0x39 && f <= 0x3c) return v->packed16[f - 0x39].fmt;
    VkFormat r = vk_format(f);
    if (v->no_d24 && r == VK_FORMAT_X8_D24_UNORM_PACK32) return VK_FORMAT_D32_SFLOAT;
    if (v->no_d24 && r == VK_FORMAT_D24_UNORM_S8_UINT) return VK_FORMAT_D32_SFLOAT_S8_UINT;
    return r;
}

VkImageAspectFlags vk_aspects(uint32_t f) {
    switch (format_info(f).kind) {
    case FMT_DEPTH: return VK_IMAGE_ASPECT_DEPTH_BIT;
    case FMT_STENCIL: return VK_IMAGE_ASPECT_STENCIL_BIT;
    case FMT_DEPTH_STENCIL: return VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
    default: return VK_IMAGE_ASPECT_COLOR_BIT;
    }
}

}   // namespace cg
