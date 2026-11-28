// SPDX-License-Identifier: GPL-3.0-or-later
// The GPU tests' harness (t_gpu_*): opens the system's Vulkan loader at run time (the library itself never links
// one), makes an instance and, for every physical device (or those whose name contains CG_TEST_VK_DEVICE), a device
// with one compute queue, and gives the tests images, buffers, uploads, downloads and one-shot submissions. With no
// loader or no device the test prints why and exits 0: a GPU test skips cleanly.
//
// Loader: CG_TEST_VULKAN_LIB, else libvulkan.1.dylib (Homebrew's vulkan-loader: MoltenVK, KosmicKrisp and lavapipe
// are its drivers on this Mac; VK_DRIVER_FILES picks one), libvulkan.so.1, vulkan-1.dll; on macOS libMoltenVK.dylib
// as the last resort (it exports vkGetInstanceProcAddr itself). On the PS5 the tests are compiled, never run.
#pragma once

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <vulkan/vulkan_core.h>

#if defined(_WIN32)
#include <windows.h>
static inline void *gh_dlopen(const char *n) { return (void *)LoadLibraryA(n); }
static inline void *gh_dlsym(void *l, const char *s) { return (void *)GetProcAddress((HMODULE)l, s); }
#elif defined(__PROSPERO__)
static inline void *gh_dlopen(const char *n) { (void)n; return NULL; }
static inline void *gh_dlsym(void *l, const char *s) { (void)l, (void)s; return NULL; }
#else
#include <dlfcn.h>
static inline void *gh_dlopen(const char *n) { return dlopen(n, RTLD_NOW | RTLD_LOCAL); }
static inline void *gh_dlsym(void *l, const char *s) { return dlsym(l, s); }
#endif

#define GH_INSTANCE_FNS(X)                         \
    X(vkCreateInstance)                            \
    X(vkEnumerateInstanceExtensionProperties)

#define GH_INSTANCE_LEVEL_FNS(X)                   \
    X(vkDestroyInstance)                           \
    X(vkEnumeratePhysicalDevices)                  \
    X(vkGetPhysicalDeviceProperties)               \
    X(vkGetPhysicalDeviceQueueFamilyProperties)    \
    X(vkEnumerateDeviceExtensionProperties)        \
    X(vkGetPhysicalDeviceFeatures)                 \
    X(vkGetPhysicalDeviceMemoryProperties)         \
    X(vkGetPhysicalDeviceFormatProperties)         \
    X(vkCreateDevice)                              \
    X(vkGetDeviceProcAddr)

#define GH_DEVICE_FNS(X)                           \
    X(vkDestroyDevice)                             \
    X(vkGetDeviceQueue)                            \
    X(vkCreateCommandPool)                         \
    X(vkDestroyCommandPool)                        \
    X(vkAllocateCommandBuffers)                    \
    X(vkResetCommandBuffer)                        \
    X(vkBeginCommandBuffer)                        \
    X(vkEndCommandBuffer)                          \
    X(vkQueueSubmit)                               \
    X(vkQueueWaitIdle)                             \
    X(vkDeviceWaitIdle)                            \
    X(vkCreateImage)                               \
    X(vkDestroyImage)                              \
    X(vkCreateImageView)                           \
    X(vkDestroyImageView)                          \
    X(vkCreateBuffer)                              \
    X(vkDestroyBuffer)                             \
    X(vkGetImageMemoryRequirements)                \
    X(vkGetBufferMemoryRequirements)               \
    X(vkAllocateMemory)                            \
    X(vkFreeMemory)                                \
    X(vkBindImageMemory)                           \
    X(vkBindBufferMemory)                          \
    X(vkMapMemory)                                 \
    X(vkCmdCopyBufferToImage)                      \
    X(vkCmdCopyImageToBuffer)                      \
    X(vkCmdPipelineBarrier)                        \
    X(vkCmdFillBuffer)                             \
    X(vkCreateQueryPool)                           \
    X(vkDestroyQueryPool)                          \
    X(vkCmdResetQueryPool)                         \
    X(vkCmdWriteTimestamp)                         \
    X(vkGetQueryPoolResults)

typedef struct GhVk {
    PFN_vkGetInstanceProcAddr vkGetInstanceProcAddr;
#define GH_MEMBER(n) PFN_##n n;
    GH_INSTANCE_FNS(GH_MEMBER)
    GH_INSTANCE_LEVEL_FNS(GH_MEMBER)
    GH_DEVICE_FNS(GH_MEMBER)
#undef GH_MEMBER
} GhVk;

typedef struct Gh {
    void *lib;
    GhVk vk;
    VkInstance instance;
    uint32_t api;
    VkPhysicalDevice phys[16];
    uint32_t nphys;
    // the device open now
    VkPhysicalDevice pd;
    VkPhysicalDeviceProperties props;
    VkPhysicalDeviceMemoryProperties mem;
    VkPhysicalDeviceFeatures enabled;
    uint32_t dev_api;   // the device's version as used: min(instance, device)
    VkDevice dev;
    VkQueue queue;
    uint32_t family;
    VkCommandPool pool;
    VkCommandBuffer cmd;
    const char *exts[4];
    uint32_t next;
} Gh;

typedef struct GhImage {
    VkImage image;
    VkImageView view;
    VkDeviceMemory memory;
    VkFormat format;
    uint32_t w, h;
} GhImage;

typedef struct GhBuffer {
    VkBuffer buffer;
    VkDeviceMemory memory;
    void *map;
    VkDeviceSize size;
} GhBuffer;

static inline int gh_has_ext(const VkExtensionProperties *e, uint32_t n, const char *name) {
    for (uint32_t i = 0; i < n; i++)
        if (!strcmp(e[i].extensionName, name)) return 1;
    return 0;
}

// The loader and an instance; 0 with the reason printed when there is none (the test then skips).
static inline int gh_init(Gh *g, const char *test) {
    memset(g, 0, sizeof *g);
    const char *names[] = {getenv("CG_TEST_VULKAN_LIB"),
#if defined(_WIN32)
                           "vulkan-1.dll",
#elif defined(__APPLE__)
                           "libvulkan.1.dylib", "/opt/homebrew/lib/libvulkan.1.dylib", "/usr/local/lib/libvulkan.1.dylib",
                           "libMoltenVK.dylib", "/opt/homebrew/lib/libMoltenVK.dylib",
#else
                           "libvulkan.so.1", "libvulkan.so",
#endif
                           NULL};
    for (size_t i = 0; i < sizeof names / sizeof names[0] && !g->lib; i++)
        if (names[i]) g->lib = gh_dlopen(names[i]);
    if (!g->lib) {
        printf("%s: skipped: no Vulkan loader\n", test);
        return 0;
    }
    g->vk.vkGetInstanceProcAddr = (PFN_vkGetInstanceProcAddr)gh_dlsym(g->lib, "vkGetInstanceProcAddr");
    if (!g->vk.vkGetInstanceProcAddr) {
        printf("%s: skipped: the loader has no vkGetInstanceProcAddr\n", test);
        return 0;
    }
#define GH_LOAD0(n) g->vk.n = (PFN_##n)g->vk.vkGetInstanceProcAddr(NULL, #n);
    GH_INSTANCE_FNS(GH_LOAD0)
#undef GH_LOAD0
    PFN_vkEnumerateInstanceVersion ver =
        (PFN_vkEnumerateInstanceVersion)g->vk.vkGetInstanceProcAddr(NULL, "vkEnumerateInstanceVersion");
    g->api = VK_API_VERSION_1_0;
    if (ver) ver(&g->api);
    if (g->api > VK_API_VERSION_1_3) g->api = VK_API_VERSION_1_3;
    uint32_t n = 0;
    g->vk.vkEnumerateInstanceExtensionProperties(NULL, &n, NULL);
    VkExtensionProperties *e = (VkExtensionProperties *)calloc(n ? n : 1, sizeof *e);
    g->vk.vkEnumerateInstanceExtensionProperties(NULL, &n, e);
    const char *iexts[2];
    uint32_t ni = 0;
    VkInstanceCreateFlags flags = 0;
    if (gh_has_ext(e, n, "VK_KHR_portability_enumeration")) {
        iexts[ni++] = "VK_KHR_portability_enumeration";
        flags |= 0x00000001;   // VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR
    }
    if (gh_has_ext(e, n, VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME))
        iexts[ni++] = VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME;
    free(e);
    VkApplicationInfo app = {VK_STRUCTURE_TYPE_APPLICATION_INFO, NULL, test, 1, "CradleKit tests", 1, g->api};
    VkInstanceCreateInfo ci = {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, NULL, flags, &app, 0, NULL, ni, iexts};
    VkResult r = g->vk.vkCreateInstance(&ci, NULL, &g->instance);
    if (r != VK_SUCCESS) {
        printf("%s: skipped: vkCreateInstance failed (%d)\n", test, (int)r);
        return 0;
    }
#define GH_LOADI(n) g->vk.n = (PFN_##n)g->vk.vkGetInstanceProcAddr(g->instance, #n);
    GH_INSTANCE_LEVEL_FNS(GH_LOADI)
#undef GH_LOADI
    g->nphys = 16;
    if (g->vk.vkEnumeratePhysicalDevices(g->instance, &g->nphys, g->phys) < 0 || !g->nphys) {
        printf("%s: skipped: no Vulkan device\n", test);
        return 0;
    }
    return 1;
}

// Opens physical device i: 0 (with the reason printed) when it is filtered out or lacks what the passes need.
static inline int gh_open(Gh *g, uint32_t i, const char *test) {
    g->pd = g->phys[i];
    g->vk.vkGetPhysicalDeviceProperties(g->pd, &g->props);
    g->vk.vkGetPhysicalDeviceMemoryProperties(g->pd, &g->mem);
    g->dev_api = g->props.apiVersion < g->api ? g->props.apiVersion : g->api;
    const char *want = getenv("CG_TEST_VK_DEVICE");
    if (want && *want && !strstr(g->props.deviceName, want)) return 0;
    uint32_t nq = 0;
    g->vk.vkGetPhysicalDeviceQueueFamilyProperties(g->pd, &nq, NULL);
    VkQueueFamilyProperties qf[16];
    if (nq > 16) nq = 16;
    g->vk.vkGetPhysicalDeviceQueueFamilyProperties(g->pd, &nq, qf);
    g->family = UINT32_MAX;
    for (uint32_t q = 0; q < nq && g->family == UINT32_MAX; q++)
        if (qf[q].queueFlags & VK_QUEUE_COMPUTE_BIT) g->family = q;
    uint32_t n = 0;
    g->vk.vkEnumerateDeviceExtensionProperties(g->pd, NULL, &n, NULL);
    VkExtensionProperties *e = (VkExtensionProperties *)calloc(n ? n : 1, sizeof *e);
    g->vk.vkEnumerateDeviceExtensionProperties(g->pd, NULL, &n, e);
    g->next = 0;
    int push = gh_has_ext(e, n, VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME);
    if (push) g->exts[g->next++] = VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME;
    if (gh_has_ext(e, n, "VK_KHR_portability_subset")) g->exts[g->next++] = "VK_KHR_portability_subset";
    free(e);
    VkPhysicalDeviceFeatures have;
    g->vk.vkGetPhysicalDeviceFeatures(g->pd, &have);
    if (g->family == UINT32_MAX || !push || !have.shaderStorageImageWriteWithoutFormat) {
        printf("%s: %s: skipped: %s\n", test, g->props.deviceName,
               g->family == UINT32_MAX ? "no compute queue"
               : !push                 ? "no VK_KHR_push_descriptor"
                                       : "no shaderStorageImageWriteWithoutFormat");
        return 0;
    }
    memset(&g->enabled, 0, sizeof g->enabled);
    g->enabled.shaderStorageImageWriteWithoutFormat = VK_TRUE;
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qi = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, NULL, 0, g->family, 1, &prio};
    VkDeviceCreateInfo di = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, NULL, 0, 1, &qi, 0, NULL, g->next, g->exts, &g->enabled};
    VkResult r = g->vk.vkCreateDevice(g->pd, &di, NULL, &g->dev);
    if (r != VK_SUCCESS) {
        printf("%s: %s: skipped: vkCreateDevice failed (%d)\n", test, g->props.deviceName, (int)r);
        return 0;
    }
#define GH_LOADD(n) g->vk.n = (PFN_##n)g->vk.vkGetDeviceProcAddr(g->dev, #n);
    GH_DEVICE_FNS(GH_LOADD)
#undef GH_LOADD
    g->vk.vkGetDeviceQueue(g->dev, g->family, 0, &g->queue);
    VkCommandPoolCreateInfo pi = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, NULL,
                                  VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, g->family};
    g->vk.vkCreateCommandPool(g->dev, &pi, NULL, &g->pool);
    VkCommandBufferAllocateInfo ai = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, NULL, g->pool,
                                      VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
    g->vk.vkAllocateCommandBuffers(g->dev, &ai, &g->cmd);
    return 1;
}

static inline void gh_close(Gh *g) {
    if (!g->dev) return;
    g->vk.vkDeviceWaitIdle(g->dev);
    g->vk.vkDestroyCommandPool(g->dev, g->pool, NULL);
    g->vk.vkDestroyDevice(g->dev, NULL);
    g->dev = VK_NULL_HANDLE;
}

static inline void gh_fini(Gh *g) {
    gh_close(g);
    if (g->instance) g->vk.vkDestroyInstance(g->instance, NULL);
    g->instance = VK_NULL_HANDLE;
}

static inline uint32_t gh_memtype(Gh *g, uint32_t bits, VkMemoryPropertyFlags want) {
    for (uint32_t i = 0; i < g->mem.memoryTypeCount; i++)
        if ((bits & (1u << i)) && (g->mem.memoryTypes[i].propertyFlags & want) == want) return i;
    return 0;
}

static inline int gh_format_ok(Gh *g, VkFormat f, VkFormatFeatureFlags need) {
    VkFormatProperties fp;
    g->vk.vkGetPhysicalDeviceFormatProperties(g->pd, f, &fp);
    return (fp.optimalTilingFeatures & need) == need;
}

static inline int gh_image(Gh *g, GhImage *im, VkFormat f, uint32_t w, uint32_t h, VkImageUsageFlags usage) {
    memset(im, 0, sizeof *im);
    VkImageCreateInfo ci = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ci.imageType = VK_IMAGE_TYPE_2D;
    ci.format = f;
    ci.extent.width = w, ci.extent.height = h, ci.extent.depth = 1;
    ci.mipLevels = ci.arrayLayers = 1;
    ci.samples = VK_SAMPLE_COUNT_1_BIT;
    ci.tiling = VK_IMAGE_TILING_OPTIMAL;
    ci.usage = usage | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if (g->vk.vkCreateImage(g->dev, &ci, NULL, &im->image) != VK_SUCCESS) return 0;
    VkMemoryRequirements req;
    g->vk.vkGetImageMemoryRequirements(g->dev, im->image, &req);
    VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, NULL, req.size,
                               gh_memtype(g, req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
    if (g->vk.vkAllocateMemory(g->dev, &ai, NULL, &im->memory) != VK_SUCCESS) return 0;
    g->vk.vkBindImageMemory(g->dev, im->image, im->memory, 0);
    VkImageViewCreateInfo vi = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vi.image = im->image;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = f;
    vi.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    vi.subresourceRange.levelCount = vi.subresourceRange.layerCount = 1;
    if (g->vk.vkCreateImageView(g->dev, &vi, NULL, &im->view) != VK_SUCCESS) return 0;
    im->format = f, im->w = w, im->h = h;
    return 1;
}

static inline void gh_image_free(Gh *g, GhImage *im) {
    if (im->view) g->vk.vkDestroyImageView(g->dev, im->view, NULL);
    if (im->image) g->vk.vkDestroyImage(g->dev, im->image, NULL);
    if (im->memory) g->vk.vkFreeMemory(g->dev, im->memory, NULL);
    memset(im, 0, sizeof *im);
}

static inline int gh_buffer(Gh *g, GhBuffer *b, VkDeviceSize size, VkBufferUsageFlags usage) {
    memset(b, 0, sizeof *b);
    VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, NULL, 0, size,
                             usage | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT};
    if (g->vk.vkCreateBuffer(g->dev, &bi, NULL, &b->buffer) != VK_SUCCESS) return 0;
    VkMemoryRequirements req;
    g->vk.vkGetBufferMemoryRequirements(g->dev, b->buffer, &req);
    VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, NULL, req.size,
                               gh_memtype(g, req.memoryTypeBits,
                                          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
    if (g->vk.vkAllocateMemory(g->dev, &ai, NULL, &b->memory) != VK_SUCCESS) return 0;
    g->vk.vkBindBufferMemory(g->dev, b->buffer, b->memory, 0);
    if (g->vk.vkMapMemory(g->dev, b->memory, 0, VK_WHOLE_SIZE, 0, &b->map) != VK_SUCCESS) return 0;
    b->size = size;
    return 1;
}

static inline void gh_buffer_free(Gh *g, GhBuffer *b) {
    if (b->buffer) g->vk.vkDestroyBuffer(g->dev, b->buffer, NULL);
    if (b->memory) g->vk.vkFreeMemory(g->dev, b->memory, NULL);
    memset(b, 0, sizeof *b);
}

static inline VkCommandBuffer gh_begin(Gh *g) {
    g->vk.vkResetCommandBuffer(g->cmd, 0);
    VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, NULL,
                                   VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, NULL};
    g->vk.vkBeginCommandBuffer(g->cmd, &bi);
    return g->cmd;
}

static inline int gh_submit(Gh *g) {
    g->vk.vkEndCommandBuffer(g->cmd);
    VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO, NULL, 0, NULL, NULL, 1, &g->cmd, 0, NULL};
    if (g->vk.vkQueueSubmit(g->queue, 1, &si, VK_NULL_HANDLE) != VK_SUCCESS) return 0;
    return g->vk.vkQueueWaitIdle(g->queue) == VK_SUCCESS;
}

static inline void gh_barrier(Gh *g, VkCommandBuffer cmd, VkImage image, VkImageLayout from, VkImageLayout to) {
    VkImageMemoryBarrier b = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    b.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    b.oldLayout = from, b.newLayout = to;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = image;
    b.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    b.subresourceRange.levelCount = b.subresourceRange.layerCount = 1;
    g->vk.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, NULL, 0,
                               NULL, 1, &b);
}

static inline void gh_buffer_barrier(Gh *g, VkCommandBuffer cmd) {
    VkMemoryBarrier mb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL, VK_ACCESS_MEMORY_WRITE_BIT,
                          VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT};
    g->vk.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mb, 0,
                               NULL, 0, NULL);
}

// The bytes of the whole image (tightly packed, bpp bytes a texel) into it, left in `layout`.
static inline int gh_upload(Gh *g, GhImage *im, const void *data, uint32_t bpp, VkImageLayout layout) {
    GhBuffer s;
    VkDeviceSize bytes = (VkDeviceSize)im->w * im->h * bpp;
    if (!gh_buffer(g, &s, bytes, 0)) return 0;
    memcpy(s.map, data, (size_t)bytes);
    VkCommandBuffer cmd = gh_begin(g);
    gh_barrier(g, cmd, im->image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    VkBufferImageCopy c = {0};
    c.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    c.imageSubresource.layerCount = 1;
    c.imageExtent.width = im->w, c.imageExtent.height = im->h, c.imageExtent.depth = 1;
    g->vk.vkCmdCopyBufferToImage(cmd, s.buffer, im->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &c);
    gh_barrier(g, cmd, im->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, layout);
    int ok = gh_submit(g);
    gh_buffer_free(g, &s);
    return ok;
}

// A uniform fill of the image (every texel the same bpp bytes), left in `layout`.
static inline int gh_fill(Gh *g, GhImage *im, const void *texel, uint32_t bpp, VkImageLayout layout) {
    size_t n = (size_t)im->w * im->h;
    uint8_t *data = (uint8_t *)malloc(n * bpp);
    for (size_t i = 0; i < n; i++) memcpy(data + i * bpp, texel, bpp);
    int ok = gh_upload(g, im, data, bpp, layout);
    free(data);
    return ok;
}

// The whole image (in `layout`) out to `out`, w * h * bpp bytes.
static inline int gh_download(Gh *g, GhImage *im, VkImageLayout layout, void *out, uint32_t bpp) {
    GhBuffer s;
    VkDeviceSize bytes = (VkDeviceSize)im->w * im->h * bpp;
    if (!gh_buffer(g, &s, bytes, 0)) return 0;
    VkCommandBuffer cmd = gh_begin(g);
    gh_barrier(g, cmd, im->image, layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    VkBufferImageCopy c = {0};
    c.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    c.imageSubresource.layerCount = 1;
    c.imageExtent.width = im->w, c.imageExtent.height = im->h, c.imageExtent.depth = 1;
    g->vk.vkCmdCopyImageToBuffer(cmd, im->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, s.buffer, 1, &c);
    gh_barrier(g, cmd, im->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, layout);
    int ok = gh_submit(g);
    if (ok) memcpy(out, s.map, (size_t)bytes);
    gh_buffer_free(g, &s);
    return ok;
}

// IEEE half <-> float, for RGBA16F data.
static inline uint16_t gh_half(float f) {
    union { float f; uint32_t u; } v = {f};
    uint32_t s = (v.u >> 16) & 0x8000u, e = (v.u >> 23) & 0xffu, m = v.u & 0x7fffffu;
    if (e == 255) return (uint16_t)(s | 0x7c00u | (m ? 0x200u : 0));
    int ee = (int)e - 127 + 15;
    if (ee >= 31) return (uint16_t)(s | 0x7c00u);
    if (ee <= 0) {
        if (ee < -10) return (uint16_t)s;
        m |= 0x800000u;
        uint32_t shift = (uint32_t)(14 - ee);
        uint32_t h = m >> shift, rem = m & ((1u << shift) - 1), half = 1u << (shift - 1);
        if (rem > half || (rem == half && (h & 1))) h++;
        return (uint16_t)(s | h);
    }
    uint32_t h = (uint32_t)ee << 10 | m >> 13, rem = m & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1))) h++;
    return (uint16_t)(s | h);
}

static inline float gh_float(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000u) << 16, e = (h >> 10) & 0x1fu, m = h & 0x3ffu, u;
    if (e == 0) {
        if (!m) u = s;
        else {
            e = 127 - 15 + 1;
            while (!(m & 0x400u)) m <<= 1, e--;
            u = s | e << 23 | (m & 0x3ffu) << 13;
        }
    } else if (e == 31) u = s | 0x7f800000u | m << 13;
    else u = s | (e - 15 + 127) << 23 | m << 13;
    union { uint32_t u; float f; } v = {u};
    return v.f;
}

// Pass descriptions for cradlegfx: the harness's device as the library's input.
#define GH_POST_DESC(g)                                                                                               \
    {(g)->instance, (g)->pd, (g)->dev, (g)->family, (g)->vk.vkGetInstanceProcAddr, (g)->dev_api, (g)->exts, (g)->next,     \
     &(g)->enabled, NULL, NULL, VK_NULL_HANDLE, 2, 0, NULL, NULL, NULL}
