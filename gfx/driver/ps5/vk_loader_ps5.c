// SPDX-License-Identifier: GPL-3.0-or-later
// Sources: DKB Recomp tools/ps5/gen_vk_loader.py @ 465a0f1 (the trampolines and their resolution) and Orbitals'
// copy of it (tools/build/ps5/gen_vk_loader.py, working tree of 2026-11-29); Grapnel's way is the same in substance
// (vkGetInstanceProcAddr = RADV's vk_icdGetInstanceProcAddr, docs/ps5-port.md section 7).
//
// The Vulkan entry points of a PS5 title. The console has no Vulkan loader: RADV is linked into the title whole and
// exports only the ICD interface (vk_icdGetInstanceProcAddr). Runtimes call vkCreateBuffer and the like by name, as
// they do against the loader elsewhere, so each command of vulkan_core.h is a one-instruction trampoline through
// cg_vk_slot (vk_trampolines_ps5.inc, written by tools/gen_vk_loader.py): the global commands look up their ICD entry on demand,
// the rest when vkCreateInstance returns (Mesa answers every instance, physical-device and device command for an
// instance, the device ones through its dispatching trampolines). Until then, and for a command the driver lacks, the
// entry is a stub that stops the title with the command's name, where DKB's and Orbitals' tables jumped to 0.
#include <stdio.h>
#include <stdlib.h>
#include <vulkan/vulkan.h>

#include "cradlegfx/driver_ps5.h"
#include "../driver_int.h"

PFN_vkVoidFunction vk_icdGetInstanceProcAddr(VkInstance instance, const char *name);

#include "vk_trampolines_ps5.inc"

extern PFN_vkVoidFunction cg_vk_slot[CG_VK_N] __attribute__((visibility("hidden")));
static unsigned char resolved[CG_VK_N];

// A trampoline's entry before it was filled, or for a command the driver lacks (vk_trampolines_ps5.inc's stubs).
__attribute__((visibility("hidden"), noreturn, used)) void cg_ps5_vk_missing(int i) {
    char line[160];
    snprintf(line, sizeof line, "vk: PS5: %s was called, but the driver has no such command (or no instance exists yet)",
             i >= 0 && i < CG_VK_N ? cg_vk_names[i] : "?");
    cg_drv_log("%s", line);
    fprintf(stderr, "%s\n", line);
    fflush(stderr);
    abort();
}

static int resolve(VkInstance instance) {
    int got = 0;
    for (int i = 0; i < CG_VK_N; i++) {
        PFN_vkVoidFunction f = vk_icdGetInstanceProcAddr(instance, cg_vk_names[i]);
        if (f) cg_vk_slot[i] = f, resolved[i] = 1;
        got += resolved[i];
    }
    return got;
}

VKAPI_ATTR VkResult VKAPI_CALL vkEnumerateInstanceExtensionProperties(
    const char *layer, uint32_t *count, VkExtensionProperties *properties) {
    PFN_vkEnumerateInstanceExtensionProperties enumerate =
        (PFN_vkEnumerateInstanceExtensionProperties)vk_icdGetInstanceProcAddr(NULL, "vkEnumerateInstanceExtensionProperties");
    return enumerate ? enumerate(layer, count, properties) : VK_ERROR_INITIALIZATION_FAILED;
}

VKAPI_ATTR VkResult VKAPI_CALL vkEnumerateInstanceLayerProperties(uint32_t *count, VkLayerProperties *properties) {
    PFN_vkEnumerateInstanceLayerProperties enumerate =
        (PFN_vkEnumerateInstanceLayerProperties)vk_icdGetInstanceProcAddr(NULL, "vkEnumerateInstanceLayerProperties");
    if (enumerate) return enumerate(count, properties);
    *count = 0;
    return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL vkEnumerateInstanceVersion(uint32_t *version) {
    PFN_vkEnumerateInstanceVersion enumerate =
        (PFN_vkEnumerateInstanceVersion)vk_icdGetInstanceProcAddr(NULL, "vkEnumerateInstanceVersion");
    if (enumerate) return enumerate(version);
    *version = VK_API_VERSION_1_0;
    return VK_SUCCESS;
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkGetInstanceProcAddr(VkInstance instance, const char *name) {
    return vk_icdGetInstanceProcAddr(instance, name);
}

VKAPI_ATTR VkResult VKAPI_CALL vkCreateInstance(const VkInstanceCreateInfo *info, const VkAllocationCallbacks *alloc,
                                                VkInstance *instance) {
    PFN_vkCreateInstance create = (PFN_vkCreateInstance)vk_icdGetInstanceProcAddr(VK_NULL_HANDLE, "vkCreateInstance");
    if (!create) return VK_ERROR_INITIALIZATION_FAILED;
    VkResult r = create(info, alloc, instance);
    if (r == VK_SUCCESS) {
        int got = resolve(*instance);
        cg_drv_log("vk: PS5: %d of %d Vulkan commands reach the driver", got, CG_VK_N);
    }
    return r;
}

int cg_ps5_vk_count(void) { return CG_VK_N; }

const char *cg_ps5_vk_name(int i) { return i >= 0 && i < CG_VK_N ? cg_vk_names[i] : NULL; }

int cg_ps5_vk_resolved(void) {
    int n = 0;
    for (int i = 0; i < CG_VK_N; i++) n += resolved[i];
    return n;
}
