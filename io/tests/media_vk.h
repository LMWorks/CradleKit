// SPDX-License-Identifier: GPL-3.0-or-later
// A renderer's Vulkan device as the tests and the benchmark of io/media make one (what gfx/core will hand over): the
// loader opened at run time, an instance, the physical device with the most video decode operations (a discrete GPU
// first), a device with a graphics queue and a video decode queue and the extensions Vulkan Video decoding needs, and
// the CioMediaVulkan describing it. Also a consumer: a copy of a decoded image's two planes into a host buffer on the
// graphics queue, ordered by the frame's timeline semaphore, as a renderer's sampling pass would be.
#pragma once
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cradleio/cio_media.h"

#if defined(_WIN32)
#include <windows.h>
#define MVK_HAVE 1
#elif defined(__linux__)
#include <dlfcn.h>
#define MVK_HAVE 1
#else
#define MVK_HAVE 0
#endif

#if MVK_HAVE
typedef struct {
    PFN_vkGetInstanceProcAddr gipa;
    VkInstance inst;
    VkPhysicalDevice phys;
    VkDevice dev;
    char name[256];
    uint32_t gfx_family, dec_family;
    VkVideoCodecOperationFlagsKHR dec_ops;
    VkQueue gfx;
    const char *dev_ext[24];
    uint32_t n_dev_ext;
    VkPhysicalDeviceFeatures2 f2;
    VkPhysicalDeviceVulkan11Features f11;
    VkPhysicalDeviceVulkan12Features f12;
    VkPhysicalDeviceVulkan13Features f13;
    CioMediaVulkan media;
    // the consumer
    VkCommandPool pool;
    VkCommandBuffer cmd;
    VkBuffer buf;
    VkDeviceMemory mem;
    void *map;
    VkDeviceSize buf_size;
    VkFence fence;
#define MVK_FN(n) PFN_##n n
    MVK_FN(vkCreateInstance); MVK_FN(vkEnumeratePhysicalDevices); MVK_FN(vkGetPhysicalDeviceProperties);
    MVK_FN(vkGetPhysicalDeviceQueueFamilyProperties2); MVK_FN(vkEnumerateDeviceExtensionProperties);
    MVK_FN(vkCreateDevice); MVK_FN(vkGetDeviceQueue); MVK_FN(vkCreateCommandPool); MVK_FN(vkAllocateCommandBuffers);
    MVK_FN(vkBeginCommandBuffer); MVK_FN(vkEndCommandBuffer); MVK_FN(vkCmdPipelineBarrier2); MVK_FN(vkCmdCopyImageToBuffer);
    MVK_FN(vkQueueSubmit2); MVK_FN(vkCreateBuffer); MVK_FN(vkGetBufferMemoryRequirements); MVK_FN(vkAllocateMemory);
    MVK_FN(vkBindBufferMemory); MVK_FN(vkMapMemory); MVK_FN(vkGetPhysicalDeviceMemoryProperties); MVK_FN(vkCreateFence);
    MVK_FN(vkWaitForFences); MVK_FN(vkResetFences); MVK_FN(vkResetCommandBuffer); MVK_FN(vkWaitSemaphores);
    MVK_FN(vkDeviceWaitIdle); MVK_FN(vkDestroyDevice); MVK_FN(vkDestroyInstance); MVK_FN(vkGetPhysicalDeviceFeatures2);
#undef MVK_FN
} Mvk;

static inline int mvk_has(const VkExtensionProperties *e, uint32_t n, const char *name) {
    for (uint32_t i = 0; i < n; i++)
        if (!strcmp(e[i].extensionName, name)) return 1;
    return 0;
}

// 0 when there is no Vulkan device with a video decode queue
static inline int mvk_open(Mvk *v) {
    memset(v, 0, sizeof *v);
#if defined(_WIN32)
    HMODULE lib = LoadLibraryA("vulkan-1.dll");
    if (!lib) return 0;
    v->gipa = (PFN_vkGetInstanceProcAddr)(void (*)(void))GetProcAddress(lib, "vkGetInstanceProcAddr");
#else
    void *lib = dlopen("libvulkan.so.1", RTLD_NOW);
    if (!lib) return 0;
    v->gipa = (PFN_vkGetInstanceProcAddr)dlsym(lib, "vkGetInstanceProcAddr");
#endif
    if (!v->gipa) return 0;
    v->vkCreateInstance = (PFN_vkCreateInstance)v->gipa(NULL, "vkCreateInstance");
    VkApplicationInfo app = {VK_STRUCTURE_TYPE_APPLICATION_INFO, NULL, "cradlekit-media-test", 1, "cradlekit", 1, VK_API_VERSION_1_3};
    VkInstanceCreateInfo ici = {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, NULL, 0, &app, 0, NULL, 0, NULL};
    if (v->vkCreateInstance(&ici, NULL, &v->inst) != VK_SUCCESS) return 0;
#define MVK_I(n) v->n = (PFN_##n)v->gipa(v->inst, #n)
    MVK_I(vkEnumeratePhysicalDevices); MVK_I(vkGetPhysicalDeviceProperties); MVK_I(vkGetPhysicalDeviceQueueFamilyProperties2);
    MVK_I(vkEnumerateDeviceExtensionProperties); MVK_I(vkCreateDevice); MVK_I(vkDestroyInstance);
    MVK_I(vkGetPhysicalDeviceMemoryProperties); MVK_I(vkGetPhysicalDeviceFeatures2);
    PFN_vkGetDeviceProcAddr gdpa = (PFN_vkGetDeviceProcAddr)v->gipa(v->inst, "vkGetDeviceProcAddr");
    VkPhysicalDevice devs[8];
    uint32_t nd = 8;
    v->vkEnumeratePhysicalDevices(v->inst, &nd, devs);
    int best = -1, best_score = -1;
    uint32_t best_gfx = 0, best_dec = 0;
    VkVideoCodecOperationFlagsKHR best_ops = 0;
    for (uint32_t i = 0; i < nd; i++) {
        VkQueueFamilyVideoPropertiesKHR vp[16];
        VkQueueFamilyProperties2 qp[16];
        uint32_t nq = 16;
        for (int k = 0; k < 16; k++) {
            vp[k] = (VkQueueFamilyVideoPropertiesKHR){VK_STRUCTURE_TYPE_QUEUE_FAMILY_VIDEO_PROPERTIES_KHR};
            qp[k] = (VkQueueFamilyProperties2){VK_STRUCTURE_TYPE_QUEUE_FAMILY_PROPERTIES_2, &vp[k]};
        }
        v->vkGetPhysicalDeviceQueueFamilyProperties2(devs[i], &nq, qp);
        int gfx = -1, dec = -1;
        VkVideoCodecOperationFlagsKHR ops = 0;
        for (uint32_t q = 0; q < nq; q++) {
            if (gfx < 0 && (qp[q].queueFamilyProperties.queueFlags & VK_QUEUE_GRAPHICS_BIT)) gfx = (int)q;
            if (dec < 0 && (qp[q].queueFamilyProperties.queueFlags & VK_QUEUE_VIDEO_DECODE_BIT_KHR)) {
                dec = (int)q;
                ops = vp[q].videoCodecOperations;
            }
        }
        if (gfx < 0 || dec < 0) continue;
        VkPhysicalDeviceProperties pr;
        v->vkGetPhysicalDeviceProperties(devs[i], &pr);
        int score = __builtin_popcount(ops) * 4 + (pr.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? 2 : 0);
        if (score > best_score) {
            best = (int)i; best_score = score; best_gfx = (uint32_t)gfx; best_dec = (uint32_t)dec; best_ops = ops;
            snprintf(v->name, sizeof v->name, "%s", pr.deviceName);
        }
    }
    if (best < 0) return 0;
    v->phys = devs[best];
    v->gfx_family = best_gfx;
    v->dec_family = best_dec;
    v->dec_ops = best_ops;
    VkExtensionProperties ext[512];
    uint32_t ne = 512;
    v->vkEnumerateDeviceExtensionProperties(v->phys, NULL, &ne, ext);
    static const char *want[] = {"VK_KHR_video_queue", "VK_KHR_video_decode_queue", "VK_KHR_video_decode_h264",
                                 "VK_KHR_video_decode_h265", "VK_KHR_video_decode_av1", "VK_KHR_video_decode_vp9",
                                 "VK_KHR_video_maintenance1", "VK_KHR_push_descriptor",
                                 "VK_KHR_external_memory_win32", "VK_KHR_external_semaphore_win32"};
    for (unsigned i = 0; i < sizeof want / sizeof *want; i++)
        if (mvk_has(ext, ne, want[i])) v->dev_ext[v->n_dev_ext++] = want[i];
    // the features the device is made with: what it has of timeline semaphores, synchronization2, YCbCr samplers
    v->f13 = (VkPhysicalDeviceVulkan13Features){VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    v->f12 = (VkPhysicalDeviceVulkan12Features){VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &v->f13};
    v->f11 = (VkPhysicalDeviceVulkan11Features){VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &v->f12};
    v->f2 = (VkPhysicalDeviceFeatures2){VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &v->f11};
    v->vkGetPhysicalDeviceFeatures2(v->phys, &v->f2);
    VkPhysicalDeviceFeatures2 on = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &v->f11};
    on.features.shaderInt64 = v->f2.features.shaderInt64;
    v->f2.features = on.features;   // only what is turned on is described to the decoder
    VkPhysicalDeviceVulkan11Features f11 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &v->f12};
    f11.samplerYcbcrConversion = v->f11.samplerYcbcrConversion;
    v->f11 = f11;
    VkPhysicalDeviceVulkan12Features f12 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &v->f13};
    f12.timelineSemaphore = v->f12.timelineSemaphore;
    f12.hostQueryReset = v->f12.hostQueryReset;
    v->f12 = f12;
    VkPhysicalDeviceVulkan13Features f13 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    f13.synchronization2 = v->f13.synchronization2;
    v->f13 = f13;
    float prio = 1;
    VkDeviceQueueCreateInfo qci[2] = {{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, NULL, 0, v->gfx_family, 1, &prio},
                                      {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, NULL, 0, v->dec_family, 1, &prio}};
    VkDeviceCreateInfo dci = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &on, 0, v->gfx_family == v->dec_family ? 1u : 2u, qci,
                              0, NULL, v->n_dev_ext, v->dev_ext, NULL};
    if (v->vkCreateDevice(v->phys, &dci, NULL, &v->dev) != VK_SUCCESS) return 0;
#define MVK_D(n) v->n = (PFN_##n)gdpa(v->dev, #n)
    MVK_D(vkGetDeviceQueue); MVK_D(vkCreateCommandPool); MVK_D(vkAllocateCommandBuffers); MVK_D(vkBeginCommandBuffer);
    MVK_D(vkEndCommandBuffer); MVK_D(vkCmdPipelineBarrier2); MVK_D(vkCmdCopyImageToBuffer); MVK_D(vkQueueSubmit2);
    MVK_D(vkCreateBuffer); MVK_D(vkGetBufferMemoryRequirements); MVK_D(vkAllocateMemory); MVK_D(vkBindBufferMemory);
    MVK_D(vkMapMemory); MVK_D(vkCreateFence); MVK_D(vkWaitForFences); MVK_D(vkResetFences); MVK_D(vkResetCommandBuffer);
    MVK_D(vkWaitSemaphores); MVK_D(vkDeviceWaitIdle); MVK_D(vkDestroyDevice);
#undef MVK_D
#undef MVK_I
    v->vkGetDeviceQueue(v->dev, v->gfx_family, 0, &v->gfx);
    CioMediaVulkan *m = &v->media;
    m->get_instance_proc_addr = v->gipa;
    m->instance = v->inst;
    m->physical = v->phys;
    m->device = v->dev;
    m->device_extensions = v->dev_ext;
    m->n_device_extensions = v->n_dev_ext;
    m->features = &v->f2;
    m->queues[0] = (CioMediaVkQueue){v->gfx_family, 1, VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT, 0};
    m->n_queues = 1;
    if (v->dec_family != v->gfx_family)
        m->queues[m->n_queues++] = (CioMediaVkQueue){v->dec_family, 1, VK_QUEUE_VIDEO_DECODE_BIT_KHR, v->dec_ops};
    // the consumer's command buffer, fence and a host buffer for up to 4096 x 2304 NV12
    VkCommandPoolCreateInfo pci = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, NULL,
                                   VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, v->gfx_family};
    v->vkCreateCommandPool(v->dev, &pci, NULL, &v->pool);
    VkCommandBufferAllocateInfo cai = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, NULL, v->pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
    v->vkAllocateCommandBuffers(v->dev, &cai, &v->cmd);
    VkFenceCreateInfo fci = {VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    v->vkCreateFence(v->dev, &fci, NULL, &v->fence);
    v->buf_size = 4096ull * 2304 * 3 / 2;
    VkBufferCreateInfo bci = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, NULL, 0, v->buf_size, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                              VK_SHARING_MODE_EXCLUSIVE, 0, NULL};
    v->vkCreateBuffer(v->dev, &bci, NULL, &v->buf);
    VkMemoryRequirements mr;
    v->vkGetBufferMemoryRequirements(v->dev, v->buf, &mr);
    VkPhysicalDeviceMemoryProperties mp;
    v->vkGetPhysicalDeviceMemoryProperties(v->phys, &mp);
    uint32_t type = 0;
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
        if ((mr.memoryTypeBits >> i & 1) && (mp.memoryTypes[i].propertyFlags & (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) ==
                                                (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) { type = i; break; }
    VkMemoryAllocateInfo mai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, NULL, mr.size, type};
    v->vkAllocateMemory(v->dev, &mai, NULL, &v->mem);
    v->vkBindBufferMemory(v->dev, v->buf, v->mem, 0);
    v->vkMapMemory(v->dev, v->mem, 0, VK_WHOLE_SIZE, 0, &v->map);
    return 1;
}

// The consumer: copies the frame's two planes (8-bit NV12) into the host buffer on the graphics queue, waiting on the
// frame's semaphore and signalling it, as the cio_media_gpu_begin / _end bracket asks. Y at 0 (pitch w), UV after it.
// Returns 1 when the copy completed.
static inline int mvk_consume(Mvk *v, CioMediaStream *s, CioMediaFrame *f) {
    if (f->gpu != CIO_GPU_VULKAN) return 0;
    cio_media_gpu_begin(s, f);
    v->vkResetCommandBuffer(v->cmd, 0);
    VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, NULL, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    v->vkBeginCommandBuffer(v->cmd, &bi);
    VkImageMemoryBarrier2 b = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2, NULL, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                               VK_ACCESS_2_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
                               f->g.vk.layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_QUEUE_FAMILY_IGNORED,
                               VK_QUEUE_FAMILY_IGNORED, f->g.vk.image, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    if (f->g.vk.queue_family == VK_QUEUE_FAMILY_EXTERNAL) {   // an imported image: acquired from its external owner
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_EXTERNAL;
        b.dstQueueFamilyIndex = v->gfx_family;
    }
    VkImageMemoryBarrier2 bs[2] = {b, b};
    bs[1].image = f->g.vk.image_uv;
    VkDependencyInfo di = {VK_STRUCTURE_TYPE_DEPENDENCY_INFO, NULL, 0, 0, NULL, 0, NULL, f->g.vk.image_uv ? 2u : 1u, bs};
    v->vkCmdPipelineBarrier2(v->cmd, &di);
    uint32_t w = (uint32_t)f->width, h = (uint32_t)f->height;
    VkBufferImageCopy rg[2] = {
        {0, w, h, {VK_IMAGE_ASPECT_PLANE_0_BIT, 0, 0, 1}, {0, 0, 0}, {w, h, 1}},
        {(VkDeviceSize)w * h, w / 2, h / 2, {VK_IMAGE_ASPECT_PLANE_1_BIT, 0, 0, 1}, {0, 0, 0}, {w / 2, h / 2, 1}},
    };
    if (f->g.vk.image_uv) {   // two images, each one plane
        rg[0].imageSubresource.aspectMask = rg[1].imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        v->vkCmdCopyImageToBuffer(v->cmd, f->g.vk.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, v->buf, 1, &rg[0]);
        v->vkCmdCopyImageToBuffer(v->cmd, f->g.vk.image_uv, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, v->buf, 1, &rg[1]);
    } else {
        v->vkCmdCopyImageToBuffer(v->cmd, f->g.vk.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, v->buf, 2, rg);
    }
    v->vkEndCommandBuffer(v->cmd);
    VkSemaphoreSubmitInfo wait = {VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, NULL, f->g.vk.semaphore, f->g.vk.wait_value,
                                  VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0};
    VkSemaphoreSubmitInfo sig = {VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, NULL, f->g.vk.semaphore, f->g.vk.wait_value + 1,
                                 VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0};
    VkCommandBufferSubmitInfo cbi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, NULL, v->cmd, 0};
    VkSubmitInfo2 si = {VK_STRUCTURE_TYPE_SUBMIT_INFO_2, NULL, 0, 1, &wait, 1, &cbi, 1, &sig};
    v->vkResetFences(v->dev, 1, &v->fence);
    VkResult r = v->vkQueueSubmit2(v->gfx, 1, &si, v->fence);
    f->g.vk.layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    cio_media_gpu_end(s, f, r == VK_SUCCESS);
    static int told;
    if (r != VK_SUCCESS) { if (told++ < 3) fprintf(stderr, "mvk_consume: vkQueueSubmit2 %d\n", (int)r); return 0; }
    r = v->vkWaitForFences(v->dev, 1, &v->fence, VK_TRUE, 2000000000ull);
    if (r != VK_SUCCESS && told++ < 3) fprintf(stderr, "mvk_consume: fence %d (wait value %llu)\n", (int)r, (unsigned long long)f->g.vk.wait_value);
    return r == VK_SUCCESS;
}
#endif
