// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <vulkan/vulkan.h>

// The host span and Vulkan requirements for one buffer import.
struct VkHostImport {
    uint64_t lo, size, offset;
    VkMemoryRequirements requirements;
    uint32_t host_bits, type;
    VkResult result;
};

inline bool vk_host_import_span(uint64_t addr, uint64_t size, uint64_t align, VkHostImport &import) {
    if (!align || (align & (align - 1)) || !size || addr > UINT64_MAX - size ||
        addr + size > UINT64_MAX - (align - 1)) return false;
    import.lo = addr & ~(align - 1);
    import.size = ((addr + size + align - 1) & ~(align - 1)) - import.lo;
    import.offset = addr - import.lo;
    return true;
}

// Prefer device-local and cached memory among types the host sees coherently.
inline uint32_t vk_coherent_host_type(const VkPhysicalDeviceMemoryProperties &mp, uint32_t bits) {
    const VkMemoryPropertyFlags need = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    uint32_t best = UINT32_MAX;
    int best_score = -1;
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
        const VkMemoryPropertyFlags flags = mp.memoryTypes[i].propertyFlags;
        if (!(bits >> i & 1) || (flags & need) != need) continue;
        const int score = (flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT ? 2 : 0) +
                          (flags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT ? 1 : 0);
        if (score > best_score) best = i, best_score = score;
    }
    return best;
}

// The caller owns the buffer and memory handles returned by successful Vulkan calls.
inline const char *vk_host_import_buffer(VkDevice device, const VkPhysicalDeviceMemoryProperties &mp,
                                        uint64_t size, VkBufferUsageFlags usage, VkHostImport &import, VkBuffer &buffer,
                                        PFN_vkGetMemoryHostPointerPropertiesEXT host_props,
                                        PFN_vkCreateBuffer create_buffer, PFN_vkGetBufferMemoryRequirements requirements) {
    const auto handle = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
    VkMemoryHostPointerPropertiesEXT hp = {VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT, nullptr, 0};
    import.type = UINT32_MAX;
    import.result = host_props(device, handle, (void *)(uintptr_t)import.lo, &hp);
    import.host_bits = hp.memoryTypeBits;
    if (import.result != VK_SUCCESS || !import.host_bits) return "host-pointer-rejected";
    const VkExternalMemoryBufferCreateInfo external = {VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO, nullptr, handle};
    const VkBufferCreateInfo info = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, &external, 0, size, usage, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
    VkBuffer created = VK_NULL_HANDLE;
    import.result = create_buffer(device, &info, nullptr, &created);
    if (import.result != VK_SUCCESS) return "buffer-create-failed";
    buffer = created;
    auto &req = import.requirements;
    requirements(device, buffer, &req);
    import.type = vk_coherent_host_type(mp, req.memoryTypeBits & import.host_bits);
    if (import.type == UINT32_MAX) return "no-coherent-host-memory-type";
    if (req.alignment && import.offset % req.alignment) return "bind-offset-misaligned";
    if (req.size > import.size - import.offset) return "buffer-exceeds-host-span";
    return nullptr;
}

inline const char *vk_host_import_memory(VkDevice device, bool addresses, VkHostImport &import, VkBuffer buffer,
                                        VkDeviceMemory &memory, PFN_vkAllocateMemory allocate, PFN_vkBindBufferMemory bind) {
    const VkImportMemoryHostPointerInfoEXT host = {VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT, nullptr,
        VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, (void *)(uintptr_t)import.lo};
    const VkMemoryAllocateFlagsInfo flags = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, &host,
                                             VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT, 0};
    const VkMemoryAllocateInfo info = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        addresses ? (const void *)&flags : &host, import.size, import.type};
    VkDeviceMemory allocated = VK_NULL_HANDLE;
    import.result = allocate(device, &info, nullptr, &allocated);
    if (import.result != VK_SUCCESS) return "import-allocation-failed";
    memory = allocated;
    import.result = bind(device, buffer, memory, import.offset);
    return import.result == VK_SUCCESS ? nullptr : "bind-failed";
}
