// SPDX-License-Identifier: GPL-3.0-or-later
// The Vulkan device of the core's back end: the loader opened at run time, the instance, one device and queue with
// what the back end needs (Vulkan 1.3 with dynamic rendering and synchronization2, shader objects with all state
// dynamic, push descriptors, a timeline semaphore), memory helpers, and the window's swapchain on io/window.
#include <cassert>
#include <stdarg.h>
#include <stdio.h>
#ifndef _WIN32
#include <unistd.h>
#endif

#include <algorithm>
#include <iterator>
#include <string>

#include "cradlegfx/shader.h"
#include "cradleio/cio_window.h"
#ifdef __PROSPERO__
#include "cradlegfx/diagnostics_ps5.h"
#endif
#include "vk_int.h"
#include "vk_translation.h"
#include "shader/cg_shader_disk.h"

#ifdef __PROSPERO__
extern "C" PFN_vkVoidFunction vkGetInstanceProcAddr(VkInstance, const char *);
extern "C" VkResult vkCreateInstance(const VkInstanceCreateInfo *, const VkAllocationCallbacks *, VkInstance *);
#endif

namespace cg {

#define CG_VK_DEF(n) PFN_##n n;
CG_VK_GLOBAL(CG_VK_DEF) CG_VK_INSTANCE(CG_VK_DEF) CG_VK_DEVICE(CG_VK_DEF)
#undef CG_VK_DEF
static PFN_vkGetInstanceProcAddr gipa;

// The instance is kept for the process and shared by the cores that ask for the same extensions; only the devices
// come and go. NVIDIA's Windows driver (572.70, nvoglv64.dll 32.0.15.7270, RTX 4060 Laptop, 2026-12-02) starts a thread
// of its own whose argument is gone when an instance that had a device is destroyed before the thread runs: an access
// violation in that thread (`callq *0x10(%rbx)`). A raw create-instance/device/destroy loop of 300 went down in 3 of 4
// runs with every implicit layer off; 1200 devices on one kept instance, or 1200 instances without a device, never.
static PlatMutex kept_lock = PLAT_MUTEX_INIT;
static VkInstance kept_inst;
static std::string kept_key;   // its flags and extensions
static int kept_users;

static VkResult instance_get(Vk *v, const VkInstanceCreateInfo &ici) {
    std::string key = std::to_string(ici.flags);
    // (and the entry point it was made through: an instance made without Streamline is not one Streamline saw, so a
    // core that takes DLSS after it gets its own, vk_dlss.cpp)
    key += ' ', key += std::to_string((uintptr_t)gipa);
    for (uint32_t i = 0; i < ici.enabledExtensionCount; i++) key += ' ', key += ici.ppEnabledExtensionNames[i];
    plat_mutex_lock(&kept_lock);
    VkResult r = VK_SUCCESS;
    if (kept_inst && key == kept_key) {
        v->inst = kept_inst, v->inst_kept = 1, kept_users++;
    } else if (!kept_inst || !kept_users) {   // (another set of extensions: the unused kept one goes)
        if (kept_inst) ((PFN_vkDestroyInstance)gipa(kept_inst, "vkDestroyInstance"))(kept_inst, nullptr);
        kept_inst = VK_NULL_HANDLE;
        r = vkCreateInstance(&ici, nullptr, &v->inst);
        if (!r) kept_inst = v->inst, kept_key = key, kept_users = 1, v->inst_kept = 1;
    } else {
        r = vkCreateInstance(&ici, nullptr, &v->inst);   // (the kept one is in use with other extensions)
    }
    plat_mutex_unlock(&kept_lock);
    return r;
}

static void instance_put(Vk *v) {
    if (!v->inst_kept) {
        vkDestroyInstance(v->inst, nullptr);
        return;
    }
    plat_mutex_lock(&kept_lock);
    kept_users--;
    plat_mutex_unlock(&kept_lock);
    v->inst_kept = 0;
}

void vk_log(Vk *v, const char *fmt, ...) {
    char b[1024];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(b, sizeof b, fmt, ap);
    va_end(ap);
    if (v->host.log) v->host.log(v->host.user, b);
    else fprintf(stderr, "%s\n", b);
}

static int has_ext(const std::vector<VkExtensionProperties> &l, const char *n) {
    for (const auto &e : l)
        if (!strcmp(e.extensionName, n)) return 1;
    return 0;
}

static int load_loader(Vk *v, bool runtime) {
#if defined(__PROSPERO__)
    (void)v;
    (void)runtime;
    gipa = ::vkGetInstanceProcAddr;
#else
#if defined(_WIN32)
    const char *names[] = {"vulkan-1.dll"};
#elif defined(__APPLE__)
    const char *names[] = {"libvulkan.1.dylib", "/opt/homebrew/lib/libvulkan.1.dylib", "/usr/local/lib/libvulkan.1.dylib"};
#else
    const char *names[] = {"libvulkan.so.1", "libvulkan.so"};
#endif
    for (const char *n : names)
        if ((v->lib = plat_lib_open(n))) break;
    if (!v->lib) return 0;
    gipa = (PFN_vkGetInstanceProcAddr)plat_lib_sym(v->lib, "vkGetInstanceProcAddr");
    if (!gipa) return 0;
    // DLSS wanted: Streamline's entry point instead, so that it sees the instance, the device and the swapchain
    if (runtime) {
        if (PFN_vkGetInstanceProcAddr sl = vk_dlss_preinit(v, gipa)) gipa = sl;
    }
#endif
#define G(n) n = (PFN_##n)gipa(nullptr, #n);
    CG_VK_GLOBAL(G)
#undef G
#ifdef __PROSPERO__
    // The wrapper also resolves the entry points used by io/window and io/media.
    vkCreateInstance = ::vkCreateInstance;
#endif
    return vkCreateInstance != nullptr;
}

#ifdef _WIN32
// One target per device. Resize and teardown have already waited for the queue.
static void free_gdi_target(Vk *v) {
    if (v->gdi_pixels) {
        vkDestroyBuffer(v->dev, v->gdi_pixels, nullptr);
        vk_free(v, &v->gdi_pixels_alloc);
        v->gdi_pixels = VK_NULL_HANDLE;
    }
    if (v->gdi_image) {
        vkDestroyImage(v->dev, v->gdi_image, nullptr);
        if (v->gdi_image_alloc.mem) vk_free(v, &v->gdi_image_alloc);
        v->gdi_image = VK_NULL_HANDLE;
        v->sc_images.clear();
    }
}

static bool create_gdi_target(Vk *v, VkExtent2D ext) {
    VkImageCreateInfo ci = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ci.imageType = VK_IMAGE_TYPE_2D;
    ci.format = VK_FORMAT_B8G8R8A8_UNORM;
    ci.extent = {ext.width, ext.height, 1};
    ci.mipLevels = ci.arrayLayers = 1;
    ci.samples = VK_SAMPLE_COUNT_1_BIT;
    ci.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    VkFormatProperties props;
    vkGetPhysicalDeviceFormatProperties(v->pd, ci.format, &props);
    if (!(props.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_DST_BIT)) return false;
    VkImage image;
    if (vkCreateImage(v->dev, &ci, nullptr, &image) != VK_SUCCESS) return false;
    v->gdi_image = image;
    VkMemoryRequirements req;
    vkGetImageMemoryRequirements(v->dev, v->gdi_image, &req);
    Alloc &a = v->gdi_image_alloc;
    if (!vk_alloc(v, req, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, &a, 0, 1) ||
        vkBindImageMemory(v->dev, v->gdi_image, a.mem, a.off) != VK_SUCCESS) return false;
    const uint64_t bytes = uint64_t(ext.width) * ext.height * 4;
    const auto host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    v->gdi_pixels = vk_buffer(v, bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, host | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                              &v->gdi_pixels_alloc);
    if (!v->gdi_pixels) v->gdi_pixels = vk_buffer(v, bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, host, &v->gdi_pixels_alloc);
    if (!v->gdi_pixels) return false;
    v->sc_images = {v->gdi_image};
    v->sc_extent = ext;
    v->sc_format = ci.format;
    vk_log(v, "core: Windows GDI present %ux%u", ext.width, ext.height);
    return true;
}
#endif

static int create_swapchain(Vk *v) {
#ifdef _WIN32
    free_gdi_target(v);
#endif
    VkSurfaceCapabilitiesKHR caps;
    if (vkGetPhysicalDeviceSurfaceCapabilitiesKHR(v->pd, v->surface, &caps)) return 0;
    uint32_t n = 0;
    vkGetPhysicalDeviceSurfaceFormatsKHR(v->pd, v->surface, &n, nullptr);
    std::vector<VkSurfaceFormatKHR> fmts(n);
    vkGetPhysicalDeviceSurfaceFormatsKHR(v->pd, v->surface, &n, fmts.data());
    VkSurfaceFormatKHR f = fmts.empty() ? VkSurfaceFormatKHR{VK_FORMAT_B8G8R8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR} : fmts[0];
    for (const auto &x : fmts)   // NVN's window textures hold sRGB-encoded bytes as unorm: present them as they are
        if ((x.format == VK_FORMAT_B8G8R8A8_UNORM || x.format == VK_FORMAT_R8G8B8A8_UNORM) &&
            x.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) {
            f = x;
            break;
        }
    int w = 0, h = 0;
    cio_window_size(&w, &h);
    VkExtent2D ext = caps.currentExtent.width != 0xffffffffu ? caps.currentExtent : VkExtent2D{(uint32_t)w, (uint32_t)h};
    // A surface that reports its size in points (a high-density window on macOS: KosmicKrisp's currentExtent is the
    // layer's bounds, half the window's pixels at 200%) gets a swapchain of the window's pixels when the surface allows
    // it: presented at the point size, the picture is first scaled down to it (moire on fine patterns such as screen
    // tones) and then up again by the compositor.
    if (w > 0 && h > 0 && ((uint32_t)w > ext.width || (uint32_t)h > ext.height) && (uint32_t)w <= caps.maxImageExtent.width &&
        (uint32_t)h <= caps.maxImageExtent.height)
        ext = VkExtent2D{(uint32_t)w, (uint32_t)h};
    {
        static int told;
        if (told++ < 2)
            vk_log(v, "core: surface %ux%u (allowed up to %ux%u), window %dx%d pixels", caps.currentExtent.width,
                   caps.currentExtent.height, caps.maxImageExtent.width, caps.maxImageExtent.height, w, h);
    }
    if (!ext.width || !ext.height) return 0;
#ifdef _WIN32
    if (v->gdi_present) {
        if (create_gdi_target(v, ext)) return 1;
        free_gdi_target(v);
        v->gdi_present = false;
        vk_log(v, "core: GDI target unavailable, using the Vulkan swapchain");
    }
#endif
    uint32_t count = caps.minImageCount + 1;
    if (caps.maxImageCount && count > caps.maxImageCount) count = caps.maxImageCount;
    VkSwapchainCreateInfoKHR ci = {VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
    ci.surface = v->surface, ci.minImageCount = count, ci.imageFormat = f.format, ci.imageColorSpace = f.colorSpace;
    ci.imageExtent = ext, ci.imageArrayLayers = 1;
    ci.imageUsage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    ci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE, ci.preTransform = caps.currentTransform;
    ci.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR, ci.presentMode = VK_PRESENT_MODE_FIFO_KHR, ci.clipped = VK_TRUE;
    ci.oldSwapchain = v->swapchain;
    VkSwapchainKHR sc;
    VkResult result = vkCreateSwapchainKHR(v->dev, &ci, nullptr, &sc);
    if (v->swapchain) {
        vkDestroySwapchainKHR(v->dev, v->swapchain, nullptr);
#ifdef __PROSPERO__
        uint64_t shown;
        vk_sync_failed(v, cg_ps5_wait_displayed(0, &shown), "retire swapchain");
#endif
    }
    v->swapchain = VK_NULL_HANDLE;   // oldSwapchain is retired even if creation fails
    v->previous_id = v->last_id = v->observed_id = 0;
    v->displayed_id = v->displayed_ns = v->refresh_ns = 0;
    if (result != VK_SUCCESS) return 0;
    ++v->sc_generation;
    VkRefreshCycleDurationGOOGLE refresh;
    if (v->refresh_cycle && v->refresh_cycle(v->dev, sc, &refresh) == VK_SUCCESS)
        v->refresh_ns = refresh.refreshDuration;
    v->swapchain = sc, v->sc_format = f.format, v->sc_extent = ext;
    vkGetSwapchainImagesKHR(v->dev, sc, &n, nullptr);
    v->sc_images.resize(n);
    vkGetSwapchainImagesKHR(v->dev, sc, &n, v->sc_images.data());
    vk_log(v, "core: swapchain %ux%u, %u images, format %d", ext.width, ext.height, n, (int)f.format);
    return 1;
}

static VKAPI_ATTR VkBool32 VKAPI_CALL dbg_cb(VkDebugUtilsMessageSeverityFlagBitsEXT sev, VkDebugUtilsMessageTypeFlagsEXT type,
                                             const VkDebugUtilsMessengerCallbackDataEXT *data, void *user) {
    (void)sev, (void)type;
    if (data && data->pMessage) vk_log((Vk *)user, "core: vk: %s", data->pMessage);
    return VK_FALSE;
}

// A unified-memory device (gfx/core/README.md, "Memory"): an integrated GPU, or one whose memory is a single
// device-local heap with a type the host sees coherently (Apple's GPUs report both; lavapipe the second). A discrete
// GPU has a device-local heap of its own besides the host's.
static int unified_memory(const Vk *v) {
    if (v->props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) return 1;
    if (v->mp.memoryHeapCount != 1 || !(v->mp.memoryHeaps[0].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)) return 0;
    const VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                       VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    for (uint32_t i = 0; i < v->mp.memoryTypeCount; i++)
        if ((v->mp.memoryTypes[i].propertyFlags & want) == want) return 1;
    return 0;
}

// The memory mode (CgCoreConfig.mem_mode): IMPORT asked for, or AUTO on a unified-memory device, when the device can
// back a pool with the guest pages (a host-pointer import, or a placed map where the platform keeps its write watch
// over one: macOS, whose watch is page protection the core puts back after the map); MIRROR otherwise. SHADOW is not
// written: taken as MIRROR. Before the device is made: the extensions IMPORT needs are enabled then.
static void mem_mode_pick(Vk *v, const std::vector<VkExtensionProperties> &ex, VkPhysicalDeviceMapMemoryPlacedFeaturesEXT *pf) {
    int want = v->cfg->mem_mode;
    const char *diag = getenv("CG_DIAG_POOLS");
    v->diag_pools = diag && *diag && strcmp(diag, "0");
    const char *watch_diag = getenv("CG_DIAG_WATCH_RANGES");
    v->diag_watch_ranges = watch_diag && !strcmp(watch_diag, "1");
    const char *why = want == CG_MEM_IMPORT ? "asked for" : want == CG_MEM_MIRROR ? "asked for"
                      : want == CG_MEM_SHADOW ? "shadow asked for, not written" : nullptr;
    v->has_host_import = has_ext(ex, "VK_EXT_external_memory_host");
#ifdef __APPLE__
    VkPhysicalDeviceMapMemoryPlacedFeaturesEXT pl = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAP_MEMORY_PLACED_FEATURES_EXT};
    if (want != CG_MEM_IMPORT_STRICT && !v->cfg->mem_no_placed &&
        has_ext(ex, "VK_EXT_map_memory_placed") && has_ext(ex, "VK_KHR_map_memory2")) {
        VkPhysicalDeviceFeatures2 q = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &pl};
        vkGetPhysicalDeviceFeatures2(v->pd, &q);
        v->has_placed = pl.memoryMapPlaced && pl.memoryUnmapReserve;
    }
#endif
    int can = v->has_host_import || v->has_placed, unified = unified_memory(v);
    if (want == CG_MEM_AUTO) {
        want = can && unified ? CG_MEM_IMPORT : CG_MEM_MIRROR;
        why = want == CG_MEM_IMPORT ? "unified memory" : unified ? "unified memory, but no import or placed maps"
                                                                 : "not unified memory";
    }
#ifdef __PROSPERO__
    want = CG_MEM_IMPORT;
    v->strict_import = true;
    v->incremental_writeback = true;
    why = "PS5 guest backing";
#else
    if (want == CG_MEM_IMPORT_STRICT) {
        want = CG_MEM_IMPORT;
        v->strict_import = v->incremental_writeback = true;
        why = "strict host-pointer import requested";
    } else if (want == CG_MEM_IMPORT && !can) {
        want = CG_MEM_MIRROR;
        why = "import asked for: the device has no import or placed maps";
    }
#endif
    if (want != CG_MEM_IMPORT) {
        want = CG_MEM_MIRROR;
        v->has_placed = 0;
        if (!v->diag_pools) v->has_host_import = 0;
    }
    v->mem_mode = want;
    if (v->has_host_import || v->has_placed) {
        VkPhysicalDeviceMapMemoryPlacedPropertiesEXT pp = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAP_MEMORY_PLACED_PROPERTIES_EXT};
        VkPhysicalDeviceExternalMemoryHostPropertiesEXT hp = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT};
        void *chain = nullptr;
        if (v->has_placed) pp.pNext = chain, chain = &pp;
        if (v->has_host_import) hp.pNext = chain, chain = &hp;
        VkPhysicalDeviceProperties2 p2 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, chain};
        vkGetPhysicalDeviceProperties2(v->pd, &p2);
        // (at least the host's page: what the platform maps and protects)
        uint64_t page = 4096;
#ifndef _WIN32
        if (sysconf(_SC_PAGESIZE) > 0) page = (uint64_t)sysconf(_SC_PAGESIZE);
#endif
        v->import_align = hp.minImportedHostPointerAlignment > page ? hp.minImportedHostPointerAlignment : page;
        v->placed_align = pp.minPlacedMemoryMapAlignment > page ? pp.minPlacedMemoryMapAlignment : page;
        if (v->has_placed) pf->memoryMapPlaced = VK_TRUE, pf->memoryUnmapReserve = VK_TRUE;
    }
    const char *import_stats = getenv("CG_VK_IMPORT_STATS");
    v->import_stats = import_stats && !strcmp(import_stats, "1");
    vk_log(v, "core: memory: %s (%s)%s%s", want == CG_MEM_IMPORT ? "import" : "mirror", why,
           v->has_placed ? "; placed maps over whole host pages" : "",
           v->has_host_import ? (v->has_placed ? ", else host-pointer imports" :
                                 want == CG_MEM_IMPORT ? "; host-pointer imports" : "; host-import eligibility checks") : "");
    if (want == CG_MEM_IMPORT)
        vk_log(v, "core: memory: import alignment %llu, placed map alignment %llu", (unsigned long long)v->import_align,
               (unsigned long long)(v->has_placed ? v->placed_align : 0));
}

static void retirement_timeout(Vk *v) {
    const char *env = getenv("CG_VK_RETIRE_TIMEOUT_MS");
    if (!env || *env < '1' || *env > '9') return;
    char *end;
    const unsigned long long ms = strtoull(env, &end, 10);
    if (!*end && ms <= UINT32_MAX) v->retire_timeout_ns = ms * UINT64_C(1000000);
}

static int dev_init(Vk *v, const char **why, VkTranslationTarget *query, bool selftest = false) {
    if (!load_loader(v, !query)) {
        *why = "no Vulkan loader";
        return 0;
    }
    std::vector<const char *> iext;
    if (!query && v->cfg->window) {
        CioWindowConfig wc;
        memset(&wc, 0, sizeof wc);
        wc.title = plat_config.app_name, wc.width = 1280, wc.height = 720;
        wc.fullscreen_exclusive = 0;
        if (cio_window_init(&wc)) {
#ifndef __APPLE__
            cio_window_main_thread();   // (returns at once: the library runs a window thread of its own)
#endif
            // (macOS: the application runs cio_window_main_thread on the process's main thread, and the game on
            // another; called here it would never return)
            const char *e[16];
            int n = cio_window_vk_extensions(e, 16);
            for (int i = 0; i < n; i++) iext.push_back(e[i]);
            v->window = n > 0;
        }
        if (!v->window) vk_log(v, "core: no window (io/window did not start): drawing offscreen");
    }
    VkApplicationInfo app = {VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr, plat_config.app_name, 1, "CradleKit", 1,
                             VK_API_VERSION_1_3};
    VkInstanceCreateFlags iflags = 0;
    int has_dbg = 0;
    {   // portability drivers (MoltenVK) are listed only when the instance asks for them
        uint32_t n = 0;
        vkEnumerateInstanceExtensionProperties(nullptr, &n, nullptr);
        std::vector<VkExtensionProperties> ie(n);
        vkEnumerateInstanceExtensionProperties(nullptr, &n, ie.data());
        if (has_ext(ie, "VK_KHR_portability_enumeration"))
            iext.push_back("VK_KHR_portability_enumeration"), iflags |= VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
        if (has_ext(ie, "VK_EXT_debug_utils")) iext.push_back("VK_EXT_debug_utils"), has_dbg = 1;
    }
    VkInstanceCreateInfo ici = {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, nullptr, iflags, &app, 0, nullptr,
                                (uint32_t)iext.size(), iext.data()};
    if (instance_get(v, ici)) {
        *why = "vkCreateInstance failed";
        return 0;
    }
#define I(n) n = (PFN_##n)gipa(v->inst, #n);
    CG_VK_INSTANCE(I)
#undef I
    if (has_dbg && vkCreateDebugUtilsMessengerEXT) {
        VkDebugUtilsMessengerCreateInfoEXT di = {VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT};
        di.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
        di.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT;
        di.pfnUserCallback = dbg_cb, di.pUserData = v;
        vkCreateDebugUtilsMessengerEXT(v->inst, &di, nullptr, &v->dbg_messenger);
    }
    uint32_t npd = 0;
    vkEnumeratePhysicalDevices(v->inst, &npd, nullptr);
    std::vector<VkPhysicalDevice> pds(npd);
    vkEnumeratePhysicalDevices(v->inst, &npd, pds.data());
    // the first discrete GPU, else the first device; with push descriptors (and shader objects, or the pipeline path)
    int best = -1, best_score = -1;
    for (uint32_t i = 0; i < npd; i++) {
        uint32_t ne = 0;
        vkEnumerateDeviceExtensionProperties(pds[i], nullptr, &ne, nullptr);
        std::vector<VkExtensionProperties> ex(ne);
        vkEnumerateDeviceExtensionProperties(pds[i], nullptr, &ne, ex.data());
        VkPhysicalDeviceProperties p;
        vkGetPhysicalDeviceProperties(pds[i], &p);
        if (p.apiVersion < VK_API_VERSION_1_3 || !has_ext(ex, "VK_KHR_push_descriptor")) continue;
        static const char *only = getenv("CG_VK_DEVICE_NAME");   // (tests: the device whose name holds this)
        if (only && *only && !strstr(p.deviceName, only)) continue;
        int score = p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? 3 : p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ? 2 : 1;
        if (score > best_score) best = (int)i, best_score = score;
    }
    if (best < 0) {
        *why = "no Vulkan 1.3 device with VK_KHR_push_descriptor";
        return 0;
    }
    v->pd = pds[(size_t)best];
    vkGetPhysicalDeviceProperties(v->pd, &v->props);
    if (const char *e = getenv("CG_VK_MAX_VERTEX_INPUTS")) {   // (tests: a device with fewer, as Metal's 31)
        uint32_t n = (uint32_t)atoi(e);
        VkPhysicalDeviceLimits &l = v->props.limits;
        if (n && n < l.maxVertexInputAttributes) l.maxVertexInputAttributes = n;
        if (n && n < l.maxVertexInputBindings) l.maxVertexInputBindings = n;
    }
    if (const char *e = getenv("CG_VK_MAX_WORKGROUPS")) {   // (tests: a device with fewer workgroups a dispatch)
        uint32_t n = (uint32_t)atoi(e);
        for (uint32_t &g : v->props.limits.maxComputeWorkGroupCount)
            if (n && n < g) g = n;
    }
    vkGetPhysicalDeviceMemoryProperties(v->pd, &v->mp);
    snprintf(v->name, sizeof v->name, "%s", v->props.deviceName);
    uint32_t ne = 0;
    vkEnumerateDeviceExtensionProperties(v->pd, nullptr, &ne, nullptr);
    std::vector<VkExtensionProperties> ex(ne);
    vkEnumerateDeviceExtensionProperties(v->pd, nullptr, &ne, ex.data());
    uint32_t nq = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(v->pd, &nq, nullptr);
    std::vector<VkQueueFamilyProperties> qf(nq);
    vkGetPhysicalDeviceQueueFamilyProperties(v->pd, &nq, qf.data());
    v->qfam = 0;
    for (uint32_t i = 0; i < nq; i++)
        if (qf[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) {
            v->qfam = i;
            break;
        }
    if (v->window) {
        cio_window_open();   // (the surface is the window's: there is none before the window exists)
        v->surface = cio_window_surface(v->inst, v->pd, v->qfam);
        VkBool32 ok = VK_FALSE;
        if (v->surface) vkGetPhysicalDeviceSurfaceSupportKHR(v->pd, v->qfam, v->surface, &ok);
        if (!ok) {
            vk_log(v, "core: the window's surface cannot be presented from queue family %u: drawing offscreen", v->qfam);
            v->window = 0;
        }
    }
    // A video decode queue for io/media (it decodes on this device; the core itself never uses it): its family and
    // the decode extensions, when the device has them
    v->vfam = UINT32_MAX;
    for (uint32_t i = 0; i < nq; i++)
        if (qf[i].queueFlags & VK_QUEUE_VIDEO_DECODE_BIT_KHR) {
            v->vfam = i;
            break;
        }
    // shader objects where the device has them (and the pipelines are not asked for), else the pipeline path with what
    // dynamic state the device has (pipeline.h: the rest goes into the key)
    bool has_shader_objects = false;
    if (has_ext(ex, "VK_EXT_shader_object")) {
        VkPhysicalDeviceShaderObjectFeaturesEXT so_have = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_OBJECT_FEATURES_EXT};
        VkPhysicalDeviceFeatures2 q = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &so_have};
        vkGetPhysicalDeviceFeatures2(v->pd, &q);
        has_shader_objects = !!so_have.shaderObject;
    }
    v->pipe_mode = !has_shader_objects || v->cfg->pipelines;
    std::vector<const char *> dext = {"VK_KHR_push_descriptor"};
    auto setting = [](const char *name, bool fallback) {
        const char *value = getenv(name);
        return value ? atoi(value) != 0 : fallback;
    };
    v->staging_fast = setting("CG_VK_STAGING_FAST", true);
#ifdef _WIN32
    v->display_keepalive = v->window && setting("CG_VK_DISPLAY_KEEPALIVE", false);
    if (v->display_keepalive) vk_log(v, "core: Win32 display keepalive enabled for Vulkan swapchains");
    v->gdi_present = v->window && setting("CG_VK_GDI_PRESENT", false);
#endif
    v->push_set0_delta = setting("CG_VK_PUSH_SET0_DELTA", true);
    v->group_pool_upload = setting("CG_VK_GROUP_POOL_UPLOAD", true);
    v->reuse_pool_upload = setting("CG_VK_REUSE_POOL_UPLOAD", true);
    v->mirror_batch = setting("CG_VK_MIRROR_BATCH", true);
    v->incremental_writeback = setting("CG_VK_WRITEBACK_INCREMENTAL", true);
    v->fast_readback = setting("CG_VK_READBACK_FAST", true);
    const bool diagnostics = v->trace_loss = setting("CG_VK_DEVICE_DIAG", false);
    v->trace_draws = diagnostics && atoi(getenv("CG_VK_DEVICE_DIAG")) >= 2;
    const bool checkpoints = diagnostics && has_ext(ex, VK_NV_DEVICE_DIAGNOSTIC_CHECKPOINTS_EXTENSION_NAME);
    if (checkpoints) dext.push_back(VK_NV_DEVICE_DIAGNOSTIC_CHECKPOINTS_EXTENSION_NAME);
    VkPhysicalDeviceFaultFeaturesEXT fault = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FAULT_FEATURES_EXT};
    if (diagnostics && has_ext(ex, VK_EXT_DEVICE_FAULT_EXTENSION_NAME)) {
        VkPhysicalDeviceFeatures2 query = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &fault};
        vkGetPhysicalDeviceFeatures2(v->pd, &query);
        if (fault.deviceFault) dext.push_back(VK_EXT_DEVICE_FAULT_EXTENSION_NAME);
    }
    if (!v->pipe_mode) dext.push_back("VK_EXT_shader_object");
    v->has_portability = has_ext(ex, "VK_KHR_portability_subset");
    if (v->has_portability) dext.push_back("VK_KHR_portability_subset");
    VkPhysicalDeviceExtendedDynamicState3FeaturesEXT e3_have = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_FEATURES_EXT};
    VkPhysicalDeviceVertexInputDynamicStateFeaturesEXT vi_have = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_INPUT_DYNAMIC_STATE_FEATURES_EXT};
    int has_e3 = has_ext(ex, "VK_EXT_extended_dynamic_state3"), has_vi = has_ext(ex, "VK_EXT_vertex_input_dynamic_state");
    if (v->pipe_mode || query) {
        void *chain = nullptr;
        if (has_e3) e3_have.pNext = chain, chain = &e3_have;
        if (has_vi) vi_have.pNext = chain, chain = &vi_have;
        VkPhysicalDeviceFeatures2 q = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, chain};
        vkGetPhysicalDeviceFeatures2(v->pd, &q);
    }
    if (v->pipe_mode) {
        v->statics = (vi_have.vertexInputDynamicState ? 0 : PS_VERTEX) |
                     (e3_have.extendedDynamicState3ColorBlendEnable && e3_have.extendedDynamicState3ColorBlendEquation ? 0 : PS_BLEND) |
                     (e3_have.extendedDynamicState3ColorWriteMask ? 0 : PS_WRITE_MASK) |
                     (e3_have.extendedDynamicState3PolygonMode ? 0 : PS_POLYGON) |
                     (e3_have.extendedDynamicState3RasterizationSamples && e3_have.extendedDynamicState3SampleMask ? 0 : PS_SAMPLES) |
                     (e3_have.extendedDynamicState3AlphaToCoverageEnable ? 0 : PS_A2C) |
                     (e3_have.extendedDynamicState3DepthClampEnable ? 0 : PS_DEPTH_CLAMP);
        if (has_e3) dext.push_back("VK_EXT_extended_dynamic_state3");
        if (vi_have.vertexInputDynamicState) dext.push_back("VK_EXT_vertex_input_dynamic_state");
    }
    if (v->vfam != UINT32_MAX && has_ext(ex, "VK_KHR_video_queue") && has_ext(ex, "VK_KHR_video_decode_queue")) {
        dext.push_back("VK_KHR_video_queue"), dext.push_back("VK_KHR_video_decode_queue");
        for (const char *e : {"VK_KHR_video_decode_h264", "VK_KHR_video_decode_h265", "VK_KHR_video_decode_av1",
                              "VK_KHR_video_decode_vp9", "VK_KHR_video_maintenance1"})
            if (has_ext(ex, e)) dext.push_back(e);
    } else {
        v->vfam = UINT32_MAX;
    }
    if (v->window) dext.push_back("VK_KHR_swapchain");
    v->has_uint8_index = has_ext(ex, "VK_EXT_index_type_uint8") || has_ext(ex, "VK_KHR_index_type_uint8");
    if (v->has_uint8_index) dext.push_back(has_ext(ex, "VK_KHR_index_type_uint8") ? "VK_KHR_index_type_uint8" : "VK_EXT_index_type_uint8");
    // LOAD_OP_NONE for an attachment a pass neither reads nor writes (pass.cpp "Store actions"), where the device has it
    v->has_load_none = has_ext(ex, "VK_KHR_load_store_op_none") || has_ext(ex, "VK_EXT_load_store_op_none");
    if (v->has_load_none) dext.push_back(has_ext(ex, "VK_KHR_load_store_op_none") ? "VK_KHR_load_store_op_none" : "VK_EXT_load_store_op_none");
    VkPhysicalDeviceIndexTypeUint8FeaturesEXT u8 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INDEX_TYPE_UINT8_FEATURES_EXT};
    u8.indexTypeUint8 = VK_TRUE;
    // the rarer instructions' features (CgShaderHost): fragment barycentrics (LDTRAM), 64-bit shared atomics (ATOMS .64,
    // with the explicit workgroup layout), 64-bit image atomics (SUATOM / SURED .64): enabled where the device has them
    VkPhysicalDeviceFragmentShaderBarycentricFeaturesKHR bary_have = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADER_BARYCENTRIC_FEATURES_KHR};
    VkPhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR wg_have = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_FEATURES_KHR};
    VkPhysicalDeviceShaderImageAtomicInt64FeaturesEXT img64_have = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_IMAGE_ATOMIC_INT64_FEATURES_EXT};
    VkPhysicalDeviceDynamicRenderingUnusedAttachmentsFeaturesEXT unused_have = {
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_UNUSED_ATTACHMENTS_FEATURES_EXT};
    // instance-rate divisors above 1 (a vertex stream that advances every n instances): the KHR extension, else the
    // EXT one it came from (one feature structure for both)
    const char *div_ext = has_ext(ex, "VK_KHR_vertex_attribute_divisor")   ? "VK_KHR_vertex_attribute_divisor"
                          : has_ext(ex, "VK_EXT_vertex_attribute_divisor") ? "VK_EXT_vertex_attribute_divisor"
                                                                           : nullptr;
    VkPhysicalDeviceVertexAttributeDivisorFeatures div_have = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_FEATURES};
    VkPhysicalDeviceVulkan11Features f11_have = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    VkPhysicalDeviceVulkan12Features f12_have = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceVulkan13Features f13_have = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    VkPhysicalDeviceFeatures2 have = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f11_have};
    {
        void *chain = nullptr;
        if (has_ext(ex, "VK_KHR_fragment_shader_barycentric")) bary_have.pNext = chain, chain = &bary_have;
        if (has_ext(ex, "VK_KHR_workgroup_memory_explicit_layout")) wg_have.pNext = chain, chain = &wg_have;
        if (has_ext(ex, "VK_EXT_shader_image_atomic_int64")) img64_have.pNext = chain, chain = &img64_have;
        if (has_ext(ex, "VK_EXT_dynamic_rendering_unused_attachments")) unused_have.pNext = chain, chain = &unused_have;
        if (div_ext) div_have.pNext = chain, chain = &div_have;
        f13_have.pNext = chain, f12_have.pNext = &f13_have, f11_have.pNext = &f12_have;
        vkGetPhysicalDeviceFeatures2(v->pd, &have);
    }
    if (!f12_have.runtimeDescriptorArray || !f12_have.descriptorBindingPartiallyBound ||
        !f12_have.descriptorBindingSampledImageUpdateAfterBind || !f12_have.shaderSampledImageArrayNonUniformIndexing ||
        !f12_have.descriptorBindingUpdateUnusedWhilePending) {
        *why = "the device has no descriptor indexing for the pools (runtime arrays, partially bound, update after bind)";
        return 0;
    }
    VkPhysicalDeviceVulkan13Properties p13 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES};
    VkPhysicalDeviceVulkan12Properties p12 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES, &p13};
    VkPhysicalDeviceVulkan11Properties p11 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES, &p12};
    VkPhysicalDeviceProperties2 pp2 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &p11};
    vkGetPhysicalDeviceProperties2(v->pd, &pp2);
    const auto &limits = v->props.limits;
    const VkTranslationCaps caps{
        .driver = p12.driverID, .vendor = v->props.vendorID, .device = v->props.deviceID,
        .storage_alignment = (uint32_t)limits.minStorageBufferOffsetAlignment,
        .storage_buffers = limits.maxPerStageDescriptorStorageBuffers,
        .min_gather_offset = limits.minTexelGatherOffset, .max_gather_offset = (int32_t)limits.maxTexelGatherOffset,
        .float16 = !!f12_have.shaderFloat16, .int8 = !!f12_have.shaderInt8,
        .int16 = !!have.features.shaderInt16, .float64 = !!have.features.shaderFloat64,
        .storage_image_nonuniform = !!f12_have.shaderStorageImageArrayNonUniformIndexing,
        .uniform_texel_nonuniform = !!f12_have.shaderUniformTexelBufferArrayNonUniformIndexing,
        .storage_texel_nonuniform = !!f12_have.shaderStorageTexelBufferArrayNonUniformIndexing,
        .barycentric = !!bary_have.fragmentShaderBarycentric,
        .explicit_workgroup_layout = !!wg_have.workgroupMemoryExplicitLayout,
        .shared_int64 = !!f12_have.shaderSharedInt64Atomics, .image_int64 = !!img64_have.shaderImageInt64Atomics,
        .denorm_flush32 = !!p12.shaderDenormFlushToZeroFloat32, .denorm_preserve32 = !!p12.shaderDenormPreserveFloat32,
        .signed_zero16 = !!p12.shaderSignedZeroInfNanPreserveFloat16, .signed_zero32 = !!p12.shaderSignedZeroInfNanPreserveFloat32,
        .geometry = !!have.features.geometryShader, .vertex_stores = !!have.features.vertexPipelineStoresAndAtomics,
        .draw_parameters = !!f11_have.shaderDrawParameters, .shader_objects = has_shader_objects,
        .dynamic_vertex = !!vi_have.vertexInputDynamicState,
        .dynamic_blend = e3_have.extendedDynamicState3ColorBlendEnable && e3_have.extendedDynamicState3ColorBlendEquation,
        .subgroup_size = p11.subgroupSize,
        .min_subgroup_size = p13.minSubgroupSize, .max_subgroup_size = p13.maxSubgroupSize,
        .max_compute_workgroup_subgroups = p13.maxComputeWorkgroupSubgroups,
        .required_subgroup_size_stages = p13.requiredSubgroupSizeStages,
        .subgroup_size_control = !!f13_have.subgroupSizeControl,
    };
    TranslationProfile translation = vk_translation_profile(caps, *v->cfg);
    CgShaderHost &sh = translation.host;
    const bool shader_bda = f12_have.bufferDeviceAddress && have.features.shaderInt64;
    const bool guest_bda = v->cfg->guest_pages && shader_bda;
    sh.no_guest_pages = !shader_bda;
    // The translator freezes its host profile at its first translation.
#ifdef __PROSPERO__
    const bool shader_bounds = true;
#else
    static const bool shader_bounds = setting("CG_VK_SHADER_BOUNDS", false);
#endif
    sh.access_bounds = v->shader_bounds = shader_bounds;
#ifdef __PROSPERO__
    const bool access_diagnostics = setting("CG_VK_SHADER_ACCESS_DIAG", false);
#else
    const bool access_diagnostics = setting("CG_VK_SHADER_ACCESS_DIAG", diagnostics || submit_profile_enabled);
#endif
    if (sh.access_bounds && shader_bda && access_diagnostics)
        sh.access_diagnostics = 1u | (have.features.fragmentStoresAndAtomics ? 2u : 0u) |
                                (have.features.vertexPipelineStoresAndAtomics ? 4u : 0u);
    // MoltenVK advertises barycentrics, but its SPIR-V to MSL conversion rejects PerVertexKHR.
    const bool has_bary = sh.fragment_barycentric, has_shared64 = sh.shared_int64_atomics, has_img64 = sh.image_int64_atomics;
    if (query) {
        *query = {caps, v->props.deviceName, p12.driverInfo, translation};
        return 1;
    }
    VkPhysicalDeviceFragmentShaderBarycentricFeaturesKHR bary = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADER_BARYCENTRIC_FEATURES_KHR};
    VkPhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR wg = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_FEATURES_KHR};
    VkPhysicalDeviceShaderImageAtomicInt64FeaturesEXT img64 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_IMAGE_ATOMIC_INT64_FEATURES_EXT};
    VkPhysicalDeviceDynamicRenderingUnusedAttachmentsFeaturesEXT unused = {
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_UNUSED_ATTACHMENTS_FEATURES_EXT};
    void *opt = v->has_uint8_index ? (void *)&u8 : nullptr;
    VkPhysicalDevicePresentIdFeaturesKHR present_id = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_ID_FEATURES_KHR};
    VkPhysicalDevicePresentWaitFeaturesKHR present_wait = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_WAIT_FEATURES_KHR};
    const bool feedback = v->window && v->cfg->display_trace && setting("CG_VK_DISPLAY_FEEDBACK", true);
    const bool display_timing = feedback && has_ext(ex, VK_GOOGLE_DISPLAY_TIMING_EXTENSION_NAME);
    if (display_timing) dext.push_back(VK_GOOGLE_DISPLAY_TIMING_EXTENSION_NAME);
    if (feedback && has_ext(ex, VK_KHR_PRESENT_ID_EXTENSION_NAME) && has_ext(ex, VK_KHR_PRESENT_WAIT_EXTENSION_NAME)) {
        present_wait.pNext = &present_id;
        VkPhysicalDeviceFeatures2 q = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &present_wait};
        vkGetPhysicalDeviceFeatures2(v->pd, &q);
        if (present_id.presentId && present_wait.presentWait) {
            present_id.pNext = opt, opt = &present_wait;
            dext.push_back(VK_KHR_PRESENT_ID_EXTENSION_NAME);
            dext.push_back(VK_KHR_PRESENT_WAIT_EXTENSION_NAME);
        }
    }
    if (has_bary) bary.fragmentShaderBarycentric = VK_TRUE, bary.pNext = opt, opt = &bary, dext.push_back("VK_KHR_fragment_shader_barycentric");
    if (has_shared64) {
        wg.workgroupMemoryExplicitLayout = VK_TRUE, wg.workgroupMemoryExplicitLayout8BitAccess = wg_have.workgroupMemoryExplicitLayout8BitAccess;
        wg.workgroupMemoryExplicitLayout16BitAccess = wg_have.workgroupMemoryExplicitLayout16BitAccess;
        wg.pNext = opt, opt = &wg, dext.push_back("VK_KHR_workgroup_memory_explicit_layout");
    }
    if (has_img64) img64.shaderImageInt64Atomics = VK_TRUE, img64.pNext = opt, opt = &img64, dext.push_back("VK_EXT_shader_image_atomic_int64");
    if (unused_have.dynamicRenderingUnusedAttachments) {
        unused.dynamicRenderingUnusedAttachments = VK_TRUE, unused.pNext = opt, opt = &unused;
        dext.push_back("VK_EXT_dynamic_rendering_unused_attachments");
    }
    VkPhysicalDeviceVertexAttributeDivisorFeatures divf = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_FEATURES};
    v->has_divisor = div_ext && div_have.vertexAttributeInstanceRateDivisor;
    if (v->has_divisor) divf.vertexAttributeInstanceRateDivisor = VK_TRUE, divf.pNext = opt, opt = &divf, dext.push_back(div_ext);
    // the memory mode (vk_mem.cpp): IMPORT's extensions
    VkPhysicalDeviceMapMemoryPlacedFeaturesEXT placedf = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAP_MEMORY_PLACED_FEATURES_EXT};
    mem_mode_pick(v, ex, &placedf);
    if (v->strict_import) retirement_timeout(v);
    v->coarse_ledger = v->strict_import && setting("CG_VK_COARSE_LEDGER", true);
    v->desktop_import_ranges = !v->strict_import && v->mem_mode == CG_MEM_IMPORT &&
                               setting("CG_VK_IMPORT_RANGES", false);
    v->dynamic_diff = setting("CG_VK_DYNAMIC_DIFF", true);
    v->barrier_elide = setting("CG_VK_BARRIER_ELIDE", true);
    v->scoped_barriers = setting("CG_VK_SCOPED_BARRIERS", true);
    v->sparse_pool = setting("CG_VK_SPARSE_POOL", true);
    v->push_range_reuse = setting("CG_VK_PUSH_RANGE_REUSE", true);
    v->fast_descriptor_inputs = setting("CG_VK_FAST_DESCRIPTOR_INPUTS", true);
    v->eager_ready_images = v->strict_import && setting("CG_VK_EAGER_READY_IMAGES", true);
    v->fast_texel_writes = setting("CG_VK_FAST_TEXEL_WRITES", true);
    v->sweep_shader_overlaps = setting("CG_VK_SWEEP_OVERLAPS", true);
    v->adapt_texel_overlaps = setting("CG_VK_ADAPT_TEXEL_OVERLAPS", true);
    v->sweep_overlaps_check = setting("CG_VK_SWEEP_CHECK", false);
    v->skip_visible_texel_sort = setting("CG_VK_SKIP_VISIBLE_TEXEL_SORT", true);
    v->texel_radix_order = setting("CG_VK_TEXEL_RADIX", true);
    v->texel_order_check = setting("CG_VK_TEXEL_ORDER_CHECK", false);
    v->sweep_owner_images = setting("CG_VK_SWEEP_OWNERS", true);
    v->adapt_texel_owners = setting("CG_VK_ADAPT_TEXEL_OWNERS", true);
    v->sweep_owners_check = setting("CG_VK_SWEEP_OWNERS_CHECK", false);
    v->import_gpu_retile = setting("CG_VK_IMPORT_GPU_RETILE", true);
#ifdef __PROSPERO__
    v->readback_gpu_order = v->pool_targeted_drain = v->strict_import;
    v->img_evict_batching = v->strict_import && setting("CG_VK_IMPORT_EVICT_BATCHING", true);
    assert(v->strict_import && v->coarse_ledger == setting("CG_VK_COARSE_LEDGER", true));
    vk_log(v, "core: strict IMPORT writer ledger: %s", v->coarse_ledger ? "coarse (3 MiB cap)" : "exact");
#endif
    if (v->has_host_import) dext.push_back("VK_EXT_external_memory_host");
    if (v->has_placed) {
        dext.push_back("VK_KHR_map_memory2"), dext.push_back("VK_EXT_map_memory_placed");
        placedf.pNext = opt, opt = &placedf;
    }
    // mesh draws (CG_REC_DRAW_MESH): VK_EXT_mesh_shader's mesh and task stages where the device has them and they are
    // not turned off (CgCoreConfig.no_mesh_shaders; KosmicKrisp and MoltenVK have none: those draws are skipped)
    VkPhysicalDeviceMeshShaderFeaturesEXT meshf = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT};
    if (!v->cfg->no_mesh_shaders && has_ext(ex, "VK_EXT_mesh_shader")) {
        VkPhysicalDeviceMeshShaderFeaturesEXT have = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT};
        VkPhysicalDeviceFeatures2 q = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &have};
        vkGetPhysicalDeviceFeatures2(v->pd, &q);
        v->has_mesh = have.meshShader, v->has_task = have.meshShader && have.taskShader;
    }
    if (v->has_mesh) {
        meshf.meshShader = VK_TRUE, meshf.taskShader = v->has_task ? VK_TRUE : VK_FALSE;
        meshf.pNext = opt, opt = &meshf, dext.push_back("VK_EXT_mesh_shader");
        VkPhysicalDeviceMeshShaderPropertiesEXT mp = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_PROPERTIES_EXT};
        VkPhysicalDeviceProperties2 pp = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &mp};
        vkGetPhysicalDeviceProperties2(v->pd, &pp);
        v->mesh_max_task_x = mp.maxTaskWorkGroupCount[0], v->mesh_max_task_total = mp.maxTaskWorkGroupTotalCount;
        v->mesh_max_mesh_x = mp.maxMeshWorkGroupCount[0], v->mesh_max_mesh_total = mp.maxMeshWorkGroupTotalCount;
    }
    // the pipeline path's dynamic state: what the device has of EDS3 and dynamic vertex input
    VkPhysicalDeviceExtendedDynamicState3FeaturesEXT e3 = e3_have;
    VkPhysicalDeviceVertexInputDynamicStateFeaturesEXT vi = vi_have;
    if (v->pipe_mode && has_e3) {
        e3.extendedDynamicState3TessellationDomainOrigin = VK_FALSE;   // (only what the encoder sets)
        e3.pNext = opt, opt = &e3;
    }
    if (v->pipe_mode && vi_have.vertexInputDynamicState) vi.pNext = opt, opt = &vi;
    // maintenance5: the A1B5G5R5 format (vk_format_init), and what pipeline binaries need
    VkPhysicalDeviceMaintenance5FeaturesKHR maintenance5{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES_KHR};
#ifdef __PROSPERO__   // (the console's driver keeps the features it has run with: for pipeline binaries only)
    const bool want_maintenance5 = residency_enabled(*v->cfg, CgMemMode(v->mem_mode)) &&
                                   has_ext(ex, VK_KHR_PIPELINE_BINARY_EXTENSION_NAME);
#else
    const bool want_maintenance5 = true;
#endif
    if (want_maintenance5 && has_ext(ex, VK_KHR_MAINTENANCE_5_EXTENSION_NAME)) {
        VkPhysicalDeviceFeatures2 q{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &maintenance5};
        vkGetPhysicalDeviceFeatures2(v->pd, &q);
        if (maintenance5.maintenance5) {
            maintenance5.pNext = opt, opt = &maintenance5;
            dext.push_back(VK_KHR_MAINTENANCE_5_EXTENSION_NAME);
        }
    }
    VkPhysicalDevicePipelineBinaryFeaturesKHR binaries{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_BINARY_FEATURES_KHR};
    if (maintenance5.maintenance5 && residency_enabled(*v->cfg, CgMemMode(v->mem_mode)) &&
        has_ext(ex, VK_KHR_PIPELINE_BINARY_EXTENSION_NAME)) {
        VkPhysicalDeviceFeatures2 q{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &binaries};
        vkGetPhysicalDeviceFeatures2(v->pd, &q);
        if (binaries.pipelineBinaries) {
            binaries.pNext = opt, opt = &binaries;
            dext.push_back(VK_KHR_PIPELINE_BINARY_EXTENSION_NAME);
            v->pipeline_binary = true;
        }
    }
    VkPhysicalDeviceShaderObjectFeaturesEXT so = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_OBJECT_FEATURES_EXT, opt};
    so.shaderObject = VK_TRUE;
    VkPhysicalDeviceVulkan13Features f13 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, v->pipe_mode ? opt : (void *)&so};
    f13.dynamicRendering = VK_TRUE, f13.synchronization2 = VK_TRUE, f13.maintenance4 = f13_have.maintenance4;
    v->cache_only = setting("CG_VK_CACHE_ONLY", false);
    if (v->cache_only && (!v->pipe_mode || !f13_have.pipelineCreationCacheControl)) {
        *why = "CG_VK_CACHE_ONLY needs the pipeline path and pipelineCreationCacheControl";
        return 0;
    }
    f13.pipelineCreationCacheControl = v->cache_only;
    f13.shaderDemoteToHelperInvocation = f13_have.shaderDemoteToHelperInvocation;
    f13.subgroupSizeControl = f13_have.subgroupSizeControl;
    VkPhysicalDeviceVulkan12Features f12 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &f13};
    f12.drawIndirectCount = v->has_draw_indirect_count = f12_have.drawIndirectCount;
    // A single draw uses its index or vertex count as its predicate, which can be any uint32_t.
    v->full_indirect_count = f12.drawIndirectCount && limits.maxDrawIndirectCount == UINT32_MAX;
    f12.timelineSemaphore = VK_TRUE, f12.uniformBufferStandardLayout = VK_TRUE, f12.shaderFloat16 = f12_have.shaderFloat16;
    f12.shaderInt8 = f12_have.shaderInt8, f12.scalarBlockLayout = f12_have.scalarBlockLayout;
    f12.storageBuffer8BitAccess = f12_have.storageBuffer8BitAccess;
    f12.uniformAndStorageBuffer8BitAccess = f12_have.uniformAndStorageBuffer8BitAccess;
    f12.shaderSharedInt64Atomics = has_shared64 ? VK_TRUE : VK_FALSE;
    f12.shaderBufferInt64Atomics = f12_have.shaderBufferInt64Atomics;
    f12.shaderOutputLayer = f12_have.shaderOutputLayer;
    f12.shaderOutputViewportIndex = f12_have.shaderOutputViewportIndex;
    // the descriptor pools (vk_pool.cpp): runtime arrays indexed nonuniformly, updated after bind, partially bound
    f12.descriptorIndexing = f12_have.descriptorIndexing, f12.runtimeDescriptorArray = f12_have.runtimeDescriptorArray;
    f12.descriptorBindingPartiallyBound = f12_have.descriptorBindingPartiallyBound;
    f12.descriptorBindingUpdateUnusedWhilePending = f12_have.descriptorBindingUpdateUnusedWhilePending;
    f12.descriptorBindingSampledImageUpdateAfterBind = f12_have.descriptorBindingSampledImageUpdateAfterBind;
    f12.descriptorBindingStorageImageUpdateAfterBind = f12_have.descriptorBindingStorageImageUpdateAfterBind;
    f12.descriptorBindingUniformTexelBufferUpdateAfterBind = f12_have.descriptorBindingUniformTexelBufferUpdateAfterBind;
    f12.descriptorBindingStorageTexelBufferUpdateAfterBind = f12_have.descriptorBindingStorageTexelBufferUpdateAfterBind;
    f12.shaderSampledImageArrayNonUniformIndexing = f12_have.shaderSampledImageArrayNonUniformIndexing;
    f12.shaderStorageImageArrayNonUniformIndexing = f12_have.shaderStorageImageArrayNonUniformIndexing;
    f12.shaderUniformTexelBufferArrayNonUniformIndexing = f12_have.shaderUniformTexelBufferArrayNonUniformIndexing;
    f12.shaderStorageTexelBufferArrayNonUniformIndexing = f12_have.shaderStorageTexelBufferArrayNonUniformIndexing;
    // the guest page table (vk_mem.cpp): buffer device addresses, when the front end asked for it
    v->has_bda = guest_bda;
    f12.bufferDeviceAddress = shader_bda ? VK_TRUE : VK_FALSE;
    VkPhysicalDeviceVulkan11Features f11 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &f12};
    f11.storageBuffer16BitAccess = f11_have.storageBuffer16BitAccess;
    f11.uniformAndStorageBuffer16BitAccess = f11_have.uniformAndStorageBuffer16BitAccess;
    f11.shaderDrawParameters = f11_have.shaderDrawParameters;
    // what the device has of the optional ones the translations may use
    VkPhysicalDeviceFeatures2 f2 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f11};
    f2.features.depthClamp = have.features.depthClamp, f2.features.samplerAnisotropy = have.features.samplerAnisotropy;
    f2.features.multiDrawIndirect = have.features.multiDrawIndirect;
    f2.features.drawIndirectFirstInstance = have.features.drawIndirectFirstInstance;
    v->multi_draw_indirect = have.features.multiDrawIndirect;
    f2.features.shaderInt16 = have.features.shaderInt16, f2.features.shaderInt64 = have.features.shaderInt64;
    f2.features.shaderFloat64 = have.features.shaderFloat64, f2.features.fillModeNonSolid = have.features.fillModeNonSolid;
    f2.features.independentBlend = have.features.independentBlend, f2.features.dualSrcBlend = have.features.dualSrcBlend;
    // the samples-passed counter's exact counts (vk_query.cpp); without it a query may give any nonzero number
    f2.features.occlusionQueryPrecise = have.features.occlusionQueryPrecise;
    v->has_precise_occlusion = have.features.occlusionQueryPrecise;
    // Metal has no geometry stages: MoltenVK and KosmicKrisp take the emulation whatever they report
    const bool metal = sh.nan_guard;
    have.features.geometryShader = !sh.no_geometry_stages;
    f2.features.imageCubeArray = have.features.imageCubeArray, f2.features.geometryShader = have.features.geometryShader;
    f2.features.textureCompressionBC = have.features.textureCompressionBC;
    f2.features.shaderImageGatherExtended = have.features.shaderImageGatherExtended;
    f2.features.shaderStorageImageReadWithoutFormat = have.features.shaderStorageImageReadWithoutFormat;
    f2.features.shaderStorageImageWriteWithoutFormat = have.features.shaderStorageImageWriteWithoutFormat;
    f2.features.shaderClipDistance = have.features.shaderClipDistance, f2.features.wideLines = have.features.wideLines;
    // a stage writing ViewportIndex (shaderOutputViewportIndex below; the translation declares MultiViewport for it)
    // picks one of the state's viewports: the encoder sets them all then (vk_exec.cpp viewport_count)
    f2.features.multiViewport = have.features.multiViewport;
    v->has_multi_viewport = have.features.multiViewport;
    v->has_geometry = have.features.geometryShader;
    // Pipelines only: with the feature on, every shader-object draw must bind the two stages, and vk_exec.cpp's
    // bind_set does not
    f2.features.tessellationShader = v->pipe_mode ? have.features.tessellationShader : VK_FALSE;
    v->has_tess = f2.features.tessellationShader;
    v->has_anisotropy = have.features.samplerAnisotropy;
    // the geometry emulation's vertex stage stores its outputs (gfx/shader/README.md, "Geometry emulation")
    f2.features.vertexPipelineStoresAndAtomics = have.features.vertexPipelineStoresAndAtomics;
    f2.features.fragmentStoresAndAtomics = have.features.fragmentStoresAndAtomics;
    v->emulate_gs = !!(translation.policy & TRANSLATE_EMULATE_GEOMETRY);
    float prio = 1;
    VkDeviceQueueCreateInfo qi[2] = {{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, nullptr, 0, v->qfam, 1, &prio},
                                     {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, nullptr, 0, v->vfam, 1, &prio}};
    uint32_t nqi = v->vfam != UINT32_MAX && v->vfam != v->qfam ? 2 : 1;
    if (fault.deviceFault) {
        fault.deviceFaultVendorBinary = VK_FALSE;
        fault.pNext = f2.pNext, f2.pNext = &fault;
    }
    VkDeviceCreateInfo di = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &f2, 0, nqi, qi, 0, nullptr, (uint32_t)dext.size(), dext.data()};
    VkResult r = vkCreateDevice(v->pd, &di, nullptr, &v->dev);
    if (r) {
        static char b[96];
        snprintf(b, sizeof b, "vkCreateDevice failed (%d)", (int)r);
        *why = b;
        return 0;
    }
#define D(n) n = (PFN_##n)vkGetDeviceProcAddr(v->dev, #n);
    CG_VK_DEVICE(D)
#undef D
    if (present_id.presentId && present_wait.presentWait)
        v->wait_present = (PFN_vkWaitForPresentKHR)vkGetDeviceProcAddr(v->dev, "vkWaitForPresentKHR");
    if (display_timing) {
        v->refresh_cycle = (PFN_vkGetRefreshCycleDurationGOOGLE)vkGetDeviceProcAddr(v->dev, "vkGetRefreshCycleDurationGOOGLE");
        v->past_timing = (PFN_vkGetPastPresentationTimingGOOGLE)vkGetDeviceProcAddr(v->dev, "vkGetPastPresentationTimingGOOGLE");
    }
    if (v->window && v->cfg->display_trace)
        vk_log(v, "core: display trace, KHR completion %s, GOOGLE timing %s",
               v->wait_present ? "available" : "unavailable", v->past_timing ? "available" : "unavailable");
    if (f12.drawIndirectCount) {
        v->draw_indexed_indirect_count = (PFN_vkCmdDrawIndexedIndirectCount)vkGetDeviceProcAddr(v->dev, "vkCmdDrawIndexedIndirectCount");
        v->draw_indirect_count = (PFN_vkCmdDrawIndirectCount)vkGetDeviceProcAddr(v->dev, "vkCmdDrawIndirectCount");
    }
    if (checkpoints) {
        v->checkpoint = (PFN_vkCmdSetCheckpointNV)vkGetDeviceProcAddr(v->dev, "vkCmdSetCheckpointNV");
        v->checkpoint_data = (PFN_vkGetQueueCheckpointDataNV)vkGetDeviceProcAddr(v->dev, "vkGetQueueCheckpointDataNV");
    }
    if (fault.deviceFault)
        v->fault_info = (PFN_vkGetDeviceFaultInfoEXT)vkGetDeviceProcAddr(v->dev, "vkGetDeviceFaultInfoEXT");
    if (diagnostics)
        vk_log(v, "core: staging fast %d, mirror batch %d, checkpoints %d, fault info %d",
               v->staging_fast, v->mirror_batch, !!v->checkpoint, !!v->fault_info);
    vk_dlss_device(v);   // (CG_REC_UPSCALE: DLSS where Streamline runs it on this device)
    if (v->has_host_import)
        v->host_props = (PFN_vkGetMemoryHostPointerPropertiesEXT)vkGetDeviceProcAddr(v->dev, "vkGetMemoryHostPointerPropertiesEXT");
    if (v->has_placed) {
        v->map2 = (PFN_vkMapMemory2KHR)vkGetDeviceProcAddr(v->dev, "vkMapMemory2KHR");
        v->unmap2 = (PFN_vkUnmapMemory2KHR)vkGetDeviceProcAddr(v->dev, "vkUnmapMemory2KHR");
    }
    v->has_host_import = v->has_host_import && v->host_props;
    if (v->strict_import && !v->has_host_import) {
        *why = "strict IMPORT requires VK_EXT_external_memory_host";
        vk_log(v, "core: %s", *why);
        return 0;
    }
    v->has_placed = v->has_placed && v->map2 && v->unmap2;
    v->nan_guard_blend = !!(translation.policy & TRANSLATE_MASK_NAN_GUARD);
    // the throttle's pass count (vk_execute): Metal's watchdog only; elsewhere a batch of 68+ passes is an ordinary
    // Unreal frame's first batch, which it held back on the one before every frame (Windows, RTX 4060: 20-28 ms a
    // present in Orbitals' 3D area). CG_VK_HEAVY_PASSES=0/1 sets it
    v->heavy_passes = metal;
    if (const char *hp = getenv("CG_VK_HEAVY_PASSES")) v->heavy_passes = atoi(hp) != 0;
    VkPhysicalDevicePushDescriptorPropertiesKHR push = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PUSH_DESCRIPTOR_PROPERTIES_KHR};
    VkPhysicalDeviceProperties2 push_props = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &push};
    vkGetPhysicalDeviceProperties2(v->pd, &push_props);
    vk_log(v, "core: storage buffers a stage: %u (%u a stage, %u push descriptors a set)", sh.max_storage_buffers,
           limits.maxPerStageDescriptorStorageBuffers, push.maxPushDescriptors);
    v->pinned_stages = sh.pinned_stages;
    v->max_compute_workgroup_subgroups = caps.max_compute_workgroup_subgroups;
    CgShaderHost active;
    if (!cg_shader_set_host(&sh) && cg_shader::frozen_host(&active)) {
        const uint32_t active_sg = active.subgroup_size ? active.subgroup_size : 32;
        const uint32_t dev_sg = sh.subgroup_size ? sh.subgroup_size : 32;
        const uint32_t default_sg = caps.subgroup_size ? caps.subgroup_size : 32;
        const uint32_t min_sg = caps.subgroup_size_control && caps.max_subgroup_size
                                    ? (caps.min_subgroup_size ? caps.min_subgroup_size : default_sg)
                                    : default_sg;
        for (int s = 0; s <= CG_SHADER_MESH; s++) {
            const uint32_t bit = 1u << s;
            const bool active_wave32 = (active.pinned_stages & bit) || active_sg <= 32;
            if ((dev_sg > 32 && active_wave32 && !(sh.pinned_stages & bit)) ||
                (!active_wave32 && dev_sg > active_sg)) {
                *why = "frozen shader host subgroup profile is incompatible with this Vulkan device";
                return 0;
            }
            if (!active_wave32 && min_sg >= 32) v->pinned_stages &= ~bit;
        }
    }
    vk_log(v, "core: subgroups %u..%u (default %u, size control %s), wave32 stage mask %#x",
           caps.min_subgroup_size, caps.max_subgroup_size, caps.subgroup_size,
           f13.subgroupSizeControl ? "on" : "off", v->pinned_stages);
    vkGetDeviceQueue(v->dev, v->qfam, 0, &v->q);
    if (v->vfam != UINT32_MAX) vkGetDeviceQueue(v->dev, v->vfam, 0, &v->vq);
    vk_log(v, "core: device %s, video decode queue %s; fragment barycentrics %s, 64-bit shared atomics %s, 64-bit image "
           "atomics %s", v->name, v->vfam != UINT32_MAX ? "yes" : "none", has_bary ? "yes" : "no", has_shared64 ? "yes" : "no",
           has_img64 ? "yes" : "no");
    if (selftest) return 1;
    vk_log(v, "core: mesh draws %s", v->has_mesh ? (v->has_task ? "through VK_EXT_mesh_shader (task and mesh stages)"
                                                                 : "through VK_EXT_mesh_shader (mesh stages; no task stages)")
                                     : v->cfg->no_mesh_shaders ? "skipped (turned off)"
                                                               : "skipped: the device has no VK_EXT_mesh_shader");
    if (v->emulate_gs || !v->has_geometry)
        vk_log(v, "core: geometry stages %s", v->emulate_gs ? (v->has_geometry ? "through the emulation (asked for)" : "through the emulation (the device has none)")
                                                          : "not drawn: the device has none and no vertex stage stores for the emulation");
    VkFormatProperties d24;
    vkGetPhysicalDeviceFormatProperties(v->pd, VK_FORMAT_D24_UNORM_S8_UINT, &d24);
    v->no_d24 = !(d24.optimalTilingFeatures & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT);
    if (v->no_d24) vk_log(v, "core: no 24-bit depth attachments; 32-bit float depth in their place");
    vk_format_init(v, maintenance5.maintenance5);
    // the device and driver in cache file names (the pipeline cache, the fault tables, the prebuild's)
    snprintf(v->device_id, sizeof v->device_id, "%04x-%04x-%08x-", v->props.vendorID, v->props.deviceID,
             v->props.driverVersion);
    for (int i = 0; i < 8; i++)   // (the pipeline cache's UUID's first half: its data is this driver's)
        snprintf(v->device_id + strlen(v->device_id), 3, "%02x", v->props.pipelineCacheUUID[i]);
    // Stand-ins: where the vertex layout is in the key (or asked for alone, the tests), with shaderDrawParameters
    // (the pulling vertex stage reads gl_BaseInstance). The translation decorates the pulled streams and the layout
    // block NonWritable, so reading them in the vertex stage needs no vertexPipelineStoresAndAtomics (a storing stage
    // of the geometry emulation still does: v->emulate_gs asks for it). The set's size is checked per program
    // (vk_prog.cpp)
    v->has_draw_params = f11_have.shaderDrawParameters;
    if (push.maxPushDescriptors) v->max_push_descriptors = push.maxPushDescriptors;
    if (const char *np = getenv("CG_VK_NO_PUSH_DESC")) v->force_desc_set = atoi(np) != 0;
    if (!v->pipe_mode && v->cfg->cache_dir && *v->cfg->cache_dir && !v->cfg->no_object_cache) {   // shader objects' binaries (vk_prog.cpp)
        VkPhysicalDeviceShaderObjectPropertiesEXT so = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_OBJECT_PROPERTIES_EXT};
        VkPhysicalDeviceProperties2 pp = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &so};
        vkGetPhysicalDeviceProperties2(v->pd, &pp);
        char d[64] = "";
        for (int i = 0; i < 16; i++) snprintf(d + 2 * i, 3, "%02x", so.shaderBinaryUUID[i]);
        v->sobin_dir = std::string(v->cfg->cache_dir) + "/shaders-" + d + "-" + std::to_string(so.shaderBinaryVersion);
        plat_file_mkdir_p(v->sobin_dir.c_str());
    }
    v->standins = !!(translation.policy & TRANSLATE_STANDINS);
    if (v->pipe_mode) {
        vk_log(v, "core: pipelines instead of shader objects (%s); in the key besides the shaders:%s%s%s%s%s%s%s",
               v->cfg->pipelines ? "asked for" : "the device has none", v->statics & PS_VERTEX ? " vertex input" : "",
               v->statics & PS_BLEND ? " blend" : "", v->statics & PS_WRITE_MASK ? " write masks" : "",
               v->statics & PS_POLYGON ? " polygon mode" : "", v->statics & PS_SAMPLES ? " samples" : "",
               v->statics & PS_A2C ? " alpha to coverage" : "", v->statics & PS_DEPTH_CLAMP ? " depth clamp" : "");
        vk_log(v, "core: stand-in pipelines %s", v->standins ? (v->cfg->standin_only ? "only (the real ones never asked for)" : "on")
                   : !v->has_draw_params ? "off: no shaderDrawParameters" : v->cfg->no_standins ? "off (asked for)"
                   : "off: the vertex layout is dynamic");
    }
    if (!vk_pool_init(v, why)) return 0;
    plat_mutex_init(&v->qlock);
    plat_mutex_init(&v->rblock);
    plat_cond_init(&v->rb_changed);
    plat_mutex_init(&v->mem_lock);
    v->mem_lock_init = 1;
    plat_mutex_init(&v->spare_lock);
    plat_mutex_init(&v->retired_lock);
    plat_mutex_init(&v->typed_lock);
    plat_mutex_init(&v->layout_lock);
    v->layout_lock_ready = true;
#ifdef __PROSPERO__
    v->no_spares = 1;
#else
    v->no_spares = !(getenv("CG_VK_POOL_SPARES") && atoi(getenv("CG_VK_POOL_SPARES")));   // (off unless asked for)
#endif
    __atomic_store_n(&v->spare_ready, 1, __ATOMIC_RELEASE);
    __atomic_store_n(&v->retired_lock_ready, 1, __ATOMIC_RELEASE);
    if (const char *s = getenv("CG_VK_DEFER_POOL_RETIRE")) v->defer_pool_retire = atoi(s) != 0;
    v->lazy_pools = !(getenv("CG_VK_LAZY_POOLS") && !atoi(getenv("CG_VK_LAZY_POOLS")));
    if (const char *fu = getenv("CG_VK_FAIL_POOL_UPLOAD")) v->fail_pool_upload = atoi(fu);   // (tests)
    {   // Image memory budget for idle texture eviction (CG_VK_IMG_BUDGET_MB overrides; 0 disables budget eviction)
        uint64_t dev_heap = 0;
        for (uint32_t i = 0; i < v->mp.memoryHeapCount; i++)
            if ((v->mp.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) && v->mp.memoryHeaps[i].size > dev_heap)
                dev_heap = v->mp.memoryHeaps[i].size;
        const int integrated = v->props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;
        uint64_t cap = integrated ? (dev_heap <= (16384ull << 20) ? (1024ull << 20) : (2048ull << 20)) : (4096ull << 20);
        uint64_t share = integrated ? dev_heap / 4 : dev_heap / 2;
        if (share && share < cap) cap = share;
        if (cap < (256ull << 20)) cap = 256ull << 20;
        if (const char *eb = getenv("CG_VK_IMG_BUDGET_MB")) {
            long long mb = atoll(eb);
            cap = mb > 0 ? (uint64_t)mb << 20 : 0;
        }
        v->img_budget = cap;
        vk_log(v, "core: memory sub-allocator on (16 MiB dev / 4 MiB host blocks, lazy pools %s); image budget %.0f MiB (device heap %.0f MiB)",
               v->lazy_pools ? "on" : "off", v->img_budget / 1048576.0, dev_heap / 1048576.0);
    }
    VkSemaphoreTypeCreateInfo st = {VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO, nullptr, VK_SEMAPHORE_TYPE_TIMELINE, 0};
    VkSemaphoreCreateInfo sci = {VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &st};
    vkCreateSemaphore(v->dev, &sci, nullptr, &v->timeline);
    vkCreateSemaphore(v->dev, &sci, nullptr, &v->seq_tl);   // (the parts' submits: Vk::cmds)
    v->timestamp_bits = qf[v->qfam].timestampValidBits;
    v->has_timestamps = v->timestamp_bits != 0;
    if (diagnostics && v->has_timestamps)
        v->copy_watch_queries = (PFN_vkCmdCopyQueryPoolResults)vkGetDeviceProcAddr(v->dev, "vkCmdCopyQueryPoolResults");
    if (const char *pp = getenv("CG_VK_PASS_PROF")) v->prof = v->has_timestamps ? atoi(pp) : 0;   // (diagnosis)
    if (const char *ws = getenv("CG_VK_WAIT_STATS")) v->wait_stats = atoi(ws);   // (diagnosis)
    v->staging_size = 256ull << 20;
    // (storage: the ASTC transcoder reads its blocks from here, the geometry emulation keeps its buffers here)
    v->staging = vk_buffer(v, v->staging_size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                           VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                           VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
                           VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, &v->staging_a);
    v->zero = vk_buffer(v, 65536, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                        VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, &v->zero_a);
    if (!v->staging || !v->zero) {
        *why = "no memory for the staging ring";
        return 0;
    }
    memset(v->zero_a.map, 0, 65536);
    if (diagnostics || submit_profile_enabled)
        vk_log(v, "core: shader access bounds: %s", v->shader_bounds ? "on" : "off");
    if (sh.access_diagnostics) {
        const uint64_t bytes = sizeof(ShaderAccessRecord) * CG_SHADER_ACCESS_KINDS * Vk::NBATCH;
        v->shader_access = vk_buffer(v, bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                    &v->shader_access_alloc);
        if (v->shader_access) {
            memset(v->shader_access_alloc.map, 0, bytes);
            VkBufferDeviceAddressInfo ai = {VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, nullptr, v->shader_access};
            v->shader_access_address = vkGetBufferDeviceAddress(v->dev, &ai);
        }
        vk_log(v, "core: shader access diagnostics: %s (stage families %#x)",
               v->shader_access_address ? "enabled" : "no buffer", sh.access_diagnostics);
    }
    if (v->has_bda) {   // two-level 4 KiB guest page table: L1 root (2 MiB, covers [0, 1 TiB)), L2 tables on demand
        v->gpages = vk_buffer(v, Vk::GPAGES_L1_BYTES, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                              VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, &v->gpages_a);
        if (v->gpages) {
            memset(v->gpages_a.map, 0, Vk::GPAGES_L1_BYTES);
            v->gpages_l1_shadow.assign(Vk::GPAGES_L1_ENTRIES, 0);
            VkBufferDeviceAddressInfo ai = {VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, nullptr, v->gpages};
            v->gpages_addr = vkGetBufferDeviceAddress(v->dev, &ai);
        }
        vk_log(v, "core: guest page table: %s (2-level 4 KiB, [0, 1 TiB), %.1f MiB L1 root, L2 on demand)",
               v->gpages ? "made" : "NO MEMORY", Vk::GPAGES_L1_BYTES / 1048576.0);
    }
    if (v->window) {
        VkSemaphoreCreateInfo bs = {VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        for (auto &s : v->sc_acquire) vkCreateSemaphore(v->dev, &bs, nullptr, &s);
        for (auto &s : v->sc_release) vkCreateSemaphore(v->dev, &bs, nullptr, &s);
        VkFenceCreateInfo fi = {VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, VK_FENCE_CREATE_SIGNALED_BIT};
        vkCreateFence(v->dev, &fi, nullptr, &v->present_fence);
        cio_window_open();
        if (!create_swapchain(v)) vk_log(v, "core: no swapchain yet (window size 0?)");
    }
    return 1;
}

int vk_dev_init(Vk *v, const char **why) { return dev_init(v, why, nullptr); }

bool vk_query_translation(const CgCoreConfig &cfg, VkTranslationTarget &target, const char **why) {
    auto v = std::make_unique<Vk>();
    v->cfg = &cfg;
    const bool ok = dev_init(v.get(), why, &target);
    vk_dev_destroy(v.get());
    return ok;
}

void vk_dev_destroy(Vk *v, bool idle) {
    if (v->dev) {
#ifdef __PROSPERO__
        if (v->swapchain) vk_sync_failed(v, cg_ps5_finish_display(0), "destroy swapchain");
        if (!idle && v->q) {
            VkResult result = vk_queue_idle(v, v->q);
            if (result == VK_SUCCESS && v->vq && v->vq != v->q) result = vk_queue_idle(v, v->vq);
            vk_sync_failed(v, result, "destroy device");
        }
#else
        if (!idle && vkDeviceWaitIdle(v->dev) != VK_SUCCESS) {
            vk_log(v, "core: device idle failed during teardown; retaining Vulkan resources");
            vk_dlss_forget(v);
            return;
        }
#endif
#ifdef _WIN32
        free_gdi_target(v);
#endif
        if (v->swapchain) {
            vkDestroySwapchainKHR(v->dev, v->swapchain, nullptr);
#ifdef __PROSPERO__
            uint64_t shown;
            vk_sync_failed(v, cg_ps5_wait_displayed(0, &shown), "destroy swapchain");
#endif
        }
        for (auto &s : v->sc_acquire) if (s) vkDestroySemaphore(v->dev, s, nullptr);
        for (auto &s : v->sc_release) if (s) vkDestroySemaphore(v->dev, s, nullptr);
        for (auto &p : v->present_pools) if (p) vkDestroyCommandPool(v->dev, p, nullptr), p = VK_NULL_HANDLE;
        for (auto &c : v->present_cbs) c = VK_NULL_HANDLE;
        if (v->present_fence) vkDestroyFence(v->dev, v->present_fence, nullptr);
        if (v->present_staging)
            vkDestroyBuffer(v->dev, v->present_staging, nullptr), vk_free(v, &v->present_staging_alloc);
        for (Frame &f : v->frames) {
            if (f.watch_mirror) vkDestroyBuffer(v->dev, f.watch_mirror, nullptr), vk_free(v, &f.watch_mirror_alloc);
            if (f.mirror_uniform_readback)
                vkDestroyBuffer(v->dev, f.mirror_uniform_readback, nullptr), vk_free(v, &f.mirror_uniform_alloc);
            for (auto &ib : f.indirect) vkDestroyBuffer(v->dev, ib.buf, nullptr), vk_free(v, &ib.allocation);
            for (auto &rb : f.retired) vkDestroyBuffer(v->dev, rb.buf, nullptr), vk_free(v, &rb.a);
            f.retired.clear();
            for (VkDescriptorPool dp : f.desc_pools) vkDestroyDescriptorPool(v->dev, dp, nullptr);
            f.desc_pools.clear(), f.desc_pool_cur = 0;
        }
        for (Cmd &c : v->cmds) {
            if (c.pool) vkDestroyCommandPool(v->dev, c.pool, nullptr);
            if (c.pq) vkDestroyQueryPool(v->dev, c.pq, nullptr);
            if (c.watch_queries) vkDestroyQueryPool(v->dev, c.watch_queries, nullptr);
            if (c.watch_args) vkDestroyBuffer(v->dev, c.watch_args, nullptr), vk_free(v, &c.watch_alloc);
        }
        if (v->part_times) vkDestroyQueryPool(v->dev, v->part_times, nullptr);
        v->cmds.clear(), v->cur_cmd = -1;
        if (v->cmd_peak)
            vk_log(v, "core: parts: at most %llu command buffers in flight, %llu waits for a free one",
                   (unsigned long long)v->cmd_peak, (unsigned long long)v->cmd_waits);
        if (v->timeline) vkDestroySemaphore(v->dev, v->timeline, nullptr);
        if (v->seq_tl) vkDestroySemaphore(v->dev, v->seq_tl, nullptr);
        if (v->staging) vkDestroyBuffer(v->dev, v->staging, nullptr), vk_free(v, &v->staging_a);
        if (v->mirror_publish_scratch)
            vkDestroyBuffer(v->dev, v->mirror_publish_scratch, nullptr), vk_free(v, &v->mirror_publish_alloc);
        if (v->zero) vkDestroyBuffer(v->dev, v->zero, nullptr), vk_free(v, &v->zero_a);
        for (Vk::MemBlock &b : v->mem_blocks)
            if (b.mem) vkFreeMemory(v->dev, b.mem, nullptr), b.mem = VK_NULL_HANDLE, b.map = nullptr;
        v->mem_blocks.clear();
        if (v->mem_peak_allocs)
            vk_log(v, "core: memory: peak %llu VkDeviceMemory allocations, %llu images evicted (%.1f MiB)",
                   (unsigned long long)v->mem_peak_allocs, (unsigned long long)v->img_evicted,
                   v->img_evicted_bytes / 1048576.0);
        vkDestroyDevice(v->dev, nullptr);
        v->dev = VK_NULL_HANDLE;
    }
    v->mem_lock_init = 0;
    if (v->dbg_messenger && v->inst && vkDestroyDebugUtilsMessengerEXT)
        vkDestroyDebugUtilsMessengerEXT(v->inst, v->dbg_messenger, nullptr), v->dbg_messenger = VK_NULL_HANDLE;
    if (v->surface && v->inst) vkDestroySurfaceKHR(v->inst, v->surface, nullptr), v->surface = VK_NULL_HANDLE;
    if (v->inst) instance_put(v), v->inst = VK_NULL_HANDLE;
    vk_dlss_forget(v);
}

PFN_vkGetInstanceProcAddr vk_gipa(void) { return gipa; }

static int alloc_from_block(Vk::MemBlock &b, uint64_t size, uint64_t align, uint64_t *out_off) {
    for (size_t i = 0; i < b.free.size(); i++) {
        const Vk::MemSpan sp = b.free[i];
        const uint64_t aligned = align > 1 ? ((sp.off + align - 1) / align) * align : sp.off;
        if (aligned < sp.off || size > sp.size || aligned - sp.off > sp.size - size) continue;
        const uint64_t end = aligned + size;
        const uint64_t sp_end = sp.off + sp.size;
        const uint64_t pre = aligned - sp.off;
        const uint64_t post = sp_end - end;
        if (pre && post) {
            b.free[i] = {sp.off, pre};
            b.free.insert(b.free.begin() + (ptrdiff_t)(i + 1), {end, post});
        } else if (pre) {
            b.free[i] = {sp.off, pre};
        } else if (post) {
            b.free[i] = {end, post};
        } else {
            b.free.erase(b.free.begin() + (ptrdiff_t)i);
        }
        b.used += size;
        *out_off = aligned;
        return 1;
    }
    return 0;
}

int vk_alloc(Vk *v, VkMemoryRequirements req, VkMemoryPropertyFlags want, VkMemoryPropertyFlags avoid, Alloc *a,
             int bda, int optimal) {
    *a = {};
    const uint64_t align = req.alignment ? req.alignment : 1;
    const uint8_t need_bda = (uint8_t)((bda && v->has_bda) ? 1 : 0);
    const uint8_t need_map = (uint8_t)((want & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0);
    const uint8_t is_opt = (uint8_t)(optimal ? 1 : 0);
    const uint64_t block_bytes = need_map ? (4ull << 20) : (16ull << 20);
    const uint64_t suballoc_max = block_bytes / 2;

    int map_failed = 0;
    if (v->mem_lock_init) plat_mutex_lock(&v->mem_lock);
    for (int pass = 0; pass < 2; pass++)
        for (uint32_t i = 0; i < v->mp.memoryTypeCount; i++) {
            VkMemoryPropertyFlags f = v->mp.memoryTypes[i].propertyFlags;
            if (!(req.memoryTypeBits >> i & 1) || (f & want) != want || (pass == 0 && (f & avoid))) continue;
            const uint8_t mapped = (uint8_t)(need_map && (f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT));
            // 1. Sub-allocate smaller objects from per-(type, bda, mapped, optimal) blocks to keep VkDeviceMemory
            //    counts low (dozens instead of thousands) and keep linear/optimal allocations separated.
            if (req.size <= suballoc_max && align <= suballoc_max) {
                for (size_t bi = 0; bi < v->mem_blocks.size(); bi++) {
                    Vk::MemBlock &b = v->mem_blocks[bi];
                    if (!b.mem || b.mem_type != i || b.bda != need_bda || b.mapped != mapped || b.optimal != is_opt) continue;
                    uint64_t off = 0;
                    if (alloc_from_block(b, req.size, align, &off)) {
                        a->mem = b.mem, a->off = off, a->size = req.size, a->block = (int32_t)bi;
                        a->map = b.map ? (uint8_t *)b.map + off : nullptr;
                        v->mem_used += req.size;
                        if (v->mem_lock_init) plat_mutex_unlock(&v->mem_lock);
                        return 1;
                    }
                }
                // Allocate a new block; on OOM fall through to a dedicated allocation of req.size
                VkMemoryAllocateFlagsInfo fl = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, nullptr,
                                                VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT, 0};
                VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, need_bda ? &fl : nullptr, block_bytes, i};
                VkDeviceMemory bm = VK_NULL_HANDLE;
                void *bmap = nullptr;
                VkResult mr = VK_SUCCESS;
                if (vkAllocateMemory(v->dev, &ai, nullptr, &bm)) bm = VK_NULL_HANDLE;
                else if (mapped && ((mr = vkMapMemory(v->dev, bm, 0, VK_WHOLE_SIZE, 0, &bmap)) != VK_SUCCESS || !bmap)) {
                    map_failed = mr ? (int)mr : -1;   // (a block that cannot be mapped is no block: a dedicated one next)
                    vkFreeMemory(v->dev, bm, nullptr), bm = VK_NULL_HANDLE;
                }
                if (bm) {
                    size_t bi = v->mem_blocks.size();
                    for (size_t k = 0; k < v->mem_blocks.size(); k++)
                        if (!v->mem_blocks[k].mem) { bi = k; break; }
                    if (bi == v->mem_blocks.size()) v->mem_blocks.emplace_back();
                    Vk::MemBlock &b = v->mem_blocks[bi];
                    b.mem = bm, b.map = bmap, b.size = block_bytes, b.used = 0;
                    b.mem_type = i, b.bda = need_bda, b.mapped = mapped, b.optimal = is_opt;
                    b.free.assign(1, {0, block_bytes});
                    v->mem_allocated += block_bytes;
                    v->mem_allocs++;
                    if (v->mem_allocs > v->mem_peak_allocs) v->mem_peak_allocs = v->mem_allocs;
                    uint64_t off = 0;
                    if (alloc_from_block(b, req.size, align, &off)) {
                        a->mem = b.mem, a->off = off, a->size = req.size, a->block = (int32_t)bi;
                        a->map = b.map ? (uint8_t *)b.map + off : nullptr;
                        v->mem_used += req.size;
                        if (v->mem_lock_init) plat_mutex_unlock(&v->mem_lock);
                        return 1;
                    }
                }
            }
            // 2. Dedicated allocation (large objects > suballoc_max, or fallback if block allocation failed)
            VkMemoryAllocateFlagsInfo fl = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, nullptr,
                                            VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT, 0};
            VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, need_bda ? &fl : nullptr, req.size, i};
            if (vkAllocateMemory(v->dev, &ai, nullptr, &a->mem)) {
                a->mem = VK_NULL_HANDLE;
                continue;
            }
            if (mapped) {
                VkResult mr = vkMapMemory(v->dev, a->mem, 0, VK_WHOLE_SIZE, 0, &a->map);
                if (mr || !a->map) {   // (the caller writes through the map: no allocation rather than none to write to)
                    map_failed = mr ? (int)mr : -1;
                    vkFreeMemory(v->dev, a->mem, nullptr);
                    *a = {};
                    continue;
                }
            }
            a->off = 0, a->size = req.size, a->block = -1;
            v->mem_allocated += req.size;
            v->mem_used += req.size;
            v->mem_allocs++;
            if (v->mem_allocs > v->mem_peak_allocs) v->mem_peak_allocs = v->mem_allocs;
            if (v->mem_lock_init) plat_mutex_unlock(&v->mem_lock);
            return 1;
        }
    if (v->mem_lock_init) plat_mutex_unlock(&v->mem_lock);
    if (map_failed) {
        static int told;
        if (told++ < 4) vk_log(v, "core: memory: vkMapMemory failed (%d): an allocation of %llu bytes failed", map_failed,
                               (unsigned long long)req.size);
    }
    return 0;
}

void vk_free(Vk *v, Alloc *a) {
    if (!a || !a->mem) return;
    int mismatch = 0;
    const Alloc was = *a;
    if (v->mem_lock_init) plat_mutex_lock(&v->mem_lock);
    if (a->block < 0) {
        vkFreeMemory(v->dev, a->mem, nullptr);
        v->mem_allocated -= a->size;
        v->mem_used -= a->size;
        v->mem_allocs--;
        v->mem_free_gen++;
    } else if ((size_t)a->block >= v->mem_blocks.size() || v->mem_blocks[(size_t)a->block].mem != a->mem) {
        mismatch = 1;   // (not this block's: freeing it there would corrupt another object's span; leaked instead)
    } else {
        Vk::MemBlock &b = v->mem_blocks[(size_t)a->block];
        {
            // Insert [a->off, a->off + a->size) in sorted order and coalesce adjacent free spans
            size_t pos = 0;
            while (pos < b.free.size() && b.free[pos].off < a->off) pos++;
            b.free.insert(b.free.begin() + (ptrdiff_t)pos, {a->off, a->size});
            if (pos + 1 < b.free.size() && b.free[pos].off + b.free[pos].size == b.free[pos + 1].off) {
                b.free[pos].size += b.free[pos + 1].size;
                b.free.erase(b.free.begin() + (ptrdiff_t)(pos + 1));
            }
            if (pos > 0 && b.free[pos - 1].off + b.free[pos - 1].size == b.free[pos].off) {
                b.free[pos - 1].size += b.free[pos].size;
                b.free.erase(b.free.begin() + (ptrdiff_t)pos);
            }
            b.used -= a->size;
            v->mem_used -= a->size;
            // Reclaim completely empty blocks back to the OS immediately
            if (b.used == 0) {
                vkFreeMemory(v->dev, b.mem, nullptr);
                v->mem_allocated -= b.size;
                v->mem_allocs--;
                b.mem = VK_NULL_HANDLE, b.map = nullptr, b.size = 0;
                b.free.clear();
                v->mem_free_gen++;
            }
        }
    }
    *a = {};
    if (v->mem_lock_init) plat_mutex_unlock(&v->mem_lock);
    if (mismatch) {
        static int told;
        if (told++ < 4)
            vk_log(v, "core: memory: freeing %llu bytes at %llu of block %d, which does not hold that memory: not freed",
                   (unsigned long long)was.size, (unsigned long long)was.off, (int)was.block);
    }
}

VkBuffer vk_buffer(Vk *v, uint64_t size, VkBufferUsageFlags usage, VkMemoryPropertyFlags want, Alloc *a) {
    VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, size, usage, VK_SHARING_MODE_EXCLUSIVE};
    VkBuffer b;
    if (vkCreateBuffer(v->dev, &bi, nullptr, &b)) return VK_NULL_HANDLE;
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(v->dev, b, &req);
    VkMemoryPropertyFlags avoid = want & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT ? 0 : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    if (!vk_alloc(v, req, want, avoid, a, (usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) != 0, 0)) {
        vkDestroyBuffer(v->dev, b, nullptr);
        return VK_NULL_HANDLE;
    }
    vkBindBufferMemory(v->dev, b, a->mem, a->off);
    return b;
}

VkCommandBuffer vk_once_begin(Vk *v, VkCommandPool *pool) {
    VkCommandPoolCreateInfo pci = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, VK_COMMAND_POOL_CREATE_TRANSIENT_BIT, v->qfam};
    if (vkCreateCommandPool(v->dev, &pci, nullptr, pool) != VK_SUCCESS) {
        *pool = VK_NULL_HANDLE;
        return VK_NULL_HANDLE;
    }
    VkCommandBufferAllocateInfo ai = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, *pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
    VkCommandBuffer cb;
    VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    if (vkAllocateCommandBuffers(v->dev, &ai, &cb) != VK_SUCCESS ||
        vkBeginCommandBuffer(cb, &bi) != VK_SUCCESS) {
        vkDestroyCommandPool(v->dev, *pool, nullptr);
        *pool = VK_NULL_HANDLE;
        return VK_NULL_HANDLE;
    }
    return cb;
}

VkResult vk_once_end(Vk *v, VkCommandPool pool, VkCommandBuffer cb, ImportWaitSite site) {
    SubmitPhase phase(SM_SUBMIT);
    const char *operation = "vkEndCommandBuffer";
    VkResult r = [&] {
        ImportDetailScope timing(v->strict_import ? v->batch : nullptr, IF_CMD_END);
        return vkEndCommandBuffer(cb);
    }();
    VkFence f = VK_NULL_HANDLE;
    if (r == VK_SUCCESS) {
        operation = "vkCreateFence";
        VkFenceCreateInfo fi = {VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        r = vkCreateFence(v->dev, &fi, nullptr, &f);
    }
    if (r == VK_SUCCESS) {
        operation = "vkQueueSubmit2";
        VkCommandBufferSubmitInfo cbi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, cb, 0};
        VkSubmitInfo2 si = {VK_STRUCTURE_TYPE_SUBMIT_INFO_2, nullptr, 0, 0, nullptr, 1, &cbi, 0, nullptr};
        r = vk_submit_drain(v);
        if (r == VK_SUCCESS) {
            {
                ImportDetailScope timing(v->strict_import ? v->batch : nullptr, IF_QUEUE_LOCK);
                plat_mutex_lock(&v->qlock);
            }
            {
                ImportDetailScope timing(v->strict_import ? v->batch : nullptr, IF_QUEUE_ISSUE);
                r = vk_submit_terminal(v) ? VK_ERROR_DEVICE_LOST : vkQueueSubmit2(v->q, 1, &si, f);
            }
            plat_mutex_unlock(&v->qlock);
        }
        if (r == VK_SUCCESS) {
            operation = "vkWaitForFences";
            WaitTiming timing("standalone_fence", 0, 0, 0, 0, true);
            ImportDetailScope retire(v->strict_import ? v->batch : nullptr, IF_RETIRE);
            const bool measure = site != IMPORT_WAIT_COUNT && v->import_stats;
            const uint64_t start = measure ? plat_now_ns() : 0;
            r = vkWaitForFences(v->dev, 1, &f, VK_TRUE, v->strict_import ? v->retire_timeout_ns : UINT64_MAX);
            if (measure) vk_mem_import_record_wait(v, site, plat_now_ns() - start);
        }
    }
    if (r != VK_SUCCESS) {
        if (v->trace_loss && !__atomic_load_n(&v->fault_reported, __ATOMIC_RELAXED))
            vk_log(v, "core: standalone Vulkan work failed at %s (%d)", operation, (int)r);
        vk_sync_failed(v, r, operation);
        return r;
    }
    if (f) vkDestroyFence(v->dev, f, nullptr);
    vkDestroyCommandPool(v->dev, pool, nullptr);
    return r;
}

VkResult vk_queue_idle(Vk *v, VkQueue queue) {
#ifdef __PROSPERO__
    // A fence on an empty submit covers earlier work, including WSI and media submits.
    if (vk_submit_terminal(v)) return VK_ERROR_DEVICE_LOST;
    VkFence fence = VK_NULL_HANDLE;
    VkFenceCreateInfo info = {VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkResult result = vkCreateFence(v->dev, &info, nullptr, &fence);
    const VkSubmitInfo2 submit = {VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
    if (result == VK_SUCCESS) result = vkQueueSubmit2(queue, 1, &submit, fence);
    if (result == VK_SUCCESS) result = vkWaitForFences(v->dev, 1, &fence, VK_TRUE, v->retire_timeout_ns);
    if (result == VK_SUCCESS) vkDestroyFence(v->dev, fence, nullptr);
    return result;
#else
    (void)v;
    return vkQueueWaitIdle(queue);
#endif
}

// Wait under qlock: media and pipeline uploads can submit from other threads.
VkResult vk_idle(Vk *v, const char *site) {
    SubmitPhase phase(SM_SUBMIT);
    VkResult result = vk_submit_drain(v);
    if (result != VK_SUCCESS) return result;
    plat_mutex_lock(&v->qlock);
    {
        WaitTiming timing(site, 0, 0, 0, 0, true);
#ifdef __PROSPERO__
        result = vk_queue_idle(v, v->q);
        if (result == VK_SUCCESS && v->vq && v->vq != v->q) result = vk_queue_idle(v, v->vq);
#else
        result = vkDeviceWaitIdle(v->dev);
#endif
    }
    plat_mutex_unlock(&v->qlock);
    vk_sync_failed(v, result, site);
    return result;
}

// CG_VK_WAIT_STATS times the existing Vulkan calls without querying the timeline first.
static void record_wait(Vk *v, uint64_t elapsed) {
    v->wait_n[v->wait_why]++;
    v->wait_ns[v->wait_why] += elapsed;
}

void vk_log_shader_program(Vk *v, const Program *p) {
    if (!p) return;
    for (uint32_t i = 0; i < CG_PROG_SLOTS; i++) {
        if (!p->st[i].present || !p->st[i].refl) continue;
        char key[CG_SHADER_KEY_SIZE * 2 + 1];
        for (unsigned k = 0; k < CG_SHADER_KEY_SIZE; k++) snprintf(key + k * 2, 3, "%02x", p->st[i].key[k]);
        const auto &r = *p->st[i].refl;
        unsigned storage = 0;
        for (uint32_t k = 0; k < r.resource_count; k++) storage += r.resources[k].kind == CG_SHADER_RES_STORAGE;
        vk_log(v, "core: GPU program %u stage %u shader %s global %u storage bindings %u", p->id, i, key,
               !!(r.features & CG_SHADER_F_GLOBAL_MEMORY), storage);
    }
}

static void lost_checkpoints(Vk *v, const PartTrace *history) {
    if (!v->checkpoint_data) return;
    uint32_t n = 0;
    plat_mutex_lock(&v->qlock);
    v->checkpoint_data(v->q, &n, nullptr);
    std::vector<VkCheckpointDataNV> data(n, {VK_STRUCTURE_TYPE_CHECKPOINT_DATA_NV});
    if (n) v->checkpoint_data(v->q, &n, data.data());
    plat_mutex_unlock(&v->qlock);
    const char *names[] = {"unknown", "part", "mirror", "pool", "prepare", "pass", "compute", "transfer", "end",
                           "draw", "indirect draw", "mesh", "indirect compute"};
    for (uint32_t i = 0; i < n; i++) {
        uint64_t m = (uintptr_t)data[i].pCheckpointMarker;
        unsigned kind = (m >> 32) & 15, seq = (unsigned)(m >> 36);
        const PartTrace *part = std::find_if(history, history + 64, [=](const PartTrace &p) {
            return p.seq && (p.seq & 0xfffffff) == seq;
        });
        vk_log(v, "core: GPU checkpoint stage %#x batch %llu part %u %s detail %08x", (unsigned)data[i].stage,
               (unsigned long long)(part != history + 64 ? part->batch : 0), seq,
               kind <= CP_COMPUTE_INDIRECT ? names[kind] : names[0], (unsigned)m);
        if (kind == CP_PASS && part != history + 64) {
            vk_watch_checkpoint(v, part->seq, (uint32_t)m);
            std::vector<const Program *> seen;
            for (const auto &work : part->work) {
                if (work.pass != (uint32_t)m || std::find(seen.begin(), seen.end(), work.program) != seen.end()) continue;
                seen.push_back(work.program);
                vk_log_shader_program(v, work.program);
            }
        }
    }
}

void vk_device_lost(Vk *v, VkResult result) {
    if (result != VK_ERROR_DEVICE_LOST) return;
    v->device_lost.store(true, std::memory_order_release);
    if ((v->strict_import && v->async_parts) ||
        !v->trace_loss || __atomic_exchange_n(&v->fault_reported, 1, __ATOMIC_RELAXED)) return;
    // A guest fence observer can report loss while the producer records a new part.
    PartTrace history[64];
    plat_mutex_lock(&v->history_lock);
    std::copy(v->recent, v->recent + 64, history);
    plat_mutex_unlock(&v->history_lock);
    std::sort(std::begin(history), std::end(history), [](const PartTrace &a, const PartTrace &b) { return a.seq < b.seq; });
    for (const auto &p : history) if (p.seq)
        vk_log(v, "core: GPU history batch %llu part %llu ring [%llu,%llu) flush %d mirror %u calls %u regions %llu bytes "
               "readbacks %u textures %u compute %u passes %u pool %u refused %u descriptor flush %u", (unsigned long long)p.batch, (unsigned long long)p.seq,
               (unsigned long long)p.start, (unsigned long long)p.end, p.flushed, p.copies, p.regions,
               (unsigned long long)p.copy_bytes, p.readbacks, p.textures, p.compute, p.passes, p.pool,
               p.staging_refused, p.descriptor_flushes);
    lost_checkpoints(v, history);
    if (v->fault_info) {
        VkDeviceFaultCountsEXT counts = {VK_STRUCTURE_TYPE_DEVICE_FAULT_COUNTS_EXT};
        VkResult r = v->fault_info(v->dev, &counts, nullptr);
        if (r != VK_SUCCESS) {
            vk_log(v, "core: GPU fault counts failed (%d)", (int)r);
            return;
        }
        std::vector<VkDeviceFaultAddressInfoEXT> addresses(counts.addressInfoCount);
        std::vector<VkDeviceFaultVendorInfoEXT> vendors(counts.vendorInfoCount);
        VkDeviceFaultInfoEXT fault = {VK_STRUCTURE_TYPE_DEVICE_FAULT_INFO_EXT};
        fault.pAddressInfos = addresses.data(), fault.pVendorInfos = vendors.data();
        r = v->fault_info(v->dev, &counts, &fault);
        vk_log(v, "core: GPU fault result %d: %s", (int)r, fault.description);
        if (r != VK_SUCCESS && r != VK_INCOMPLETE) return;
        for (const auto &a : addresses)
            vk_log(v, "core: GPU fault address %#llx precision %llu type %u", (unsigned long long)a.reportedAddress,
                   (unsigned long long)a.addressPrecision, (unsigned)a.addressType);
        for (const auto &x : vendors)
            vk_log(v, "core: GPU vendor fault %s code %#llx data %#llx", x.description,
                   (unsigned long long)x.vendorFaultCode, (unsigned long long)x.vendorFaultData);
    }
}

bool vk_sync_failed(Vk *v, VkResult result, const char *site) {
    if (result == VK_SUCCESS) return false;
    VkResult expected = VK_SUCCESS;
    const bool first = v->submit_error.compare_exchange_strong(expected, result, std::memory_order_acq_rel);
    if (first)
        vk_log(v, "[RED] core: GPU synchronization failed at %s (%d); retaining unproven storage", site, (int)result);
#ifdef __PROSPERO__
    // Teardown may itself need the stopped GPU or a worker still using its allocations.
    v->device_lost.store(true, std::memory_order_release);
    plat_exit(EXIT_FAILURE);
#else
    vk_device_lost(v, result);
    return true;
#endif
}

// A terminal failure leaves the retirement signal unproven.
VkResult vk_wait_retirement(Vk *v, const VkSemaphoreWaitInfo &wi) {
    if (!v->strict_import) {
        while (!vk_submit_terminal(v)) {
            const VkResult result = vkWaitSemaphores(v->dev, &wi, 10000000);
            if (result != VK_TIMEOUT) return result;
        }
        if (v->device_lost.load(std::memory_order_acquire)) return VK_ERROR_DEVICE_LOST;
        vk_idle(v, "terminal_idle");
        return v->submit_error.load(std::memory_order_acquire);
    }
    const uint64_t timeout_ns = v->retire_timeout_ns;
    uint64_t progress_at = plat_now_ns();
    uint64_t marker = 0;
    bool sampled = false;
    while (!vk_submit_terminal(v)) {
        const uint64_t elapsed = plat_now_ns() - progress_at;
        if (elapsed >= timeout_ns) {
            vk_log(v, "core: completion marker stalled at %llu waiting for %llu (%llu ms without progress)",
                   (unsigned long long)marker, (unsigned long long)*wi.pValues,
                   (unsigned long long)(timeout_ns / 1000000));
            return VK_TIMEOUT;
        }
        const VkResult waited = vkWaitSemaphores(v->dev, &wi, std::min(timeout_ns - elapsed, UINT64_C(10000000)));
        if (waited != VK_TIMEOUT) {
            if (waited != VK_SUCCESS || !vk_submit_terminal(v)) return waited;
            break;
        }
        uint64_t observed = 0;
        const VkResult polled = vk_timeline_poll(v->dev, *wi.pSemaphores, &observed);
        if (polled != VK_SUCCESS) return polled;
        if (sampled && observed > marker) progress_at = plat_now_ns();
        marker = std::max(marker, observed);
        sampled = true;
    }
    if (v->device_lost.load(std::memory_order_acquire)) return VK_ERROR_DEVICE_LOST;
    const VkResult terminal = v->submit_error.load(std::memory_order_acquire);
    return terminal != VK_SUCCESS ? terminal : VK_ERROR_DEVICE_LOST;
}

VkResult vk_wait(Vk *v, uint64_t value, const char *site, uint64_t observed, bool retired_mapping, ReadbackScope scope) {
    SubmitPhase phase(SM_SUBMIT);
    if (!value) return VK_SUCCESS;
    const VkResult issued = vk_submit_wait_issue(v, value, true);
    if (vk_sync_failed(v, issued, site)) return issued;
    VkSemaphoreWaitInfo wi = {VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO, nullptr, 0, 1, &v->timeline, &value};
    const bool profile = retired_mapping && submit_profile_enabled;
    const bool timed = v->wait_stats || profile;
    const uint64_t t0 = timed ? plat_now_ns() : 0;
    WaitTiming timing(site, value, wait_profile_enabled && submit_sample ? v->submitted : 0,
                      observed ? observed : wait_profile_enabled && submit_sample
                          ? v->completed.load(std::memory_order_relaxed) : 0, 0, true);
    VkResult r = [&] {
        ImportDetailScope retire(v->strict_import ? v->batch : nullptr, IF_RETIRE);
        return vk_wait_retirement(v, wi);
    }();
    const uint64_t elapsed = timed ? plat_now_ns() - t0 : 0;
    timing.stop();
    if (profile) {
        v->pool_retire_stats.upload_waits++;
        v->pool_retire_stats.upload_wait_ns += elapsed;
    }
    if (v->wait_stats) record_wait(v, elapsed);
    if (!vk_sync_failed(v, r, site)) vk_mem_readback_drain(v, value, scope);
    return r;
}

VkResult vk_wait_seq(Vk *v, uint64_t seq, const char *site, uint64_t batch, uint64_t observed, bool through_part) {
    SubmitPhase phase(SM_SUBMIT);
    if (!seq || !v->seq_tl) return VK_SUCCESS;
    const VkResult issued = vk_submit_wait_issue(v, seq, false);
    if (vk_sync_failed(v, issued, site)) return issued;
    VkSemaphoreWaitInfo wi = {VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO, nullptr, 0, 1, &v->seq_tl, &seq};
    const uint64_t t0 = v->wait_stats ? plat_now_ns() : 0;
    WaitTiming timing(site, batch, wait_profile_enabled && submit_sample ? v->submitted : 0, observed, seq, true);
    VkResult r = [&] {
        ImportDetailScope retire(v->strict_import ? v->batch : nullptr, IF_RETIRE);
        return vk_wait_retirement(v, wi);
    }();
    if (v->wait_stats) record_wait(v, plat_now_ns() - t0);
    timing.stop();
    if (!vk_sync_failed(v, r, site)) {
        if (through_part) vk_mem_readback_drain_part(v, seq);
        else vk_mem_readback_drain(v, 0);
    }
    return r;
}

VkResult vk_wait_all(Vk *v, const char *site) {
    const VkResult batch = vk_wait(v, v->submitted, site);
    return batch == VK_SUCCESS ? vk_wait_seq(v, v->seq_submitted, site) : batch;
}

void vk_barrier_all(VkCommandBuffer cb) {
    vk_barrier_scoped(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
}

void vk_barrier_scoped(VkCommandBuffer cb, VkPipelineStageFlags2 src_stage, VkAccessFlags2 src_access) {
    // The indirect command read named although MEMORY_READ covers it: Intel's Windows driver (31.0.101.4502, Iris Xe)
    // otherwise lets a later vkCmdDrawIndirect read its arguments before a shader's writes to them land
    VkMemoryBarrier2 mb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, nullptr, src_stage, src_access,
                           VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                           VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT};
    VkDependencyInfo di = {VK_STRUCTURE_TYPE_DEPENDENCY_INFO, nullptr, 0, 1, &mb, 0, nullptr, 0, nullptr};
    vkCmdPipelineBarrier2(cb, &di);
}

static void image_barrier(VkCommandBuffer cb, VkImage img, VkImageLayout from, VkImageLayout to, VkImageAspectFlags aspects) {
    VkImageMemoryBarrier2 ib = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2, nullptr, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT, from, to,
                                VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, img, {aspects, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS}};
    VkDependencyInfo di = {VK_STRUCTURE_TYPE_DEPENDENCY_INFO, nullptr, 0, 0, nullptr, 0, nullptr, 1, &ib};
    vkCmdPipelineBarrier2(cb, &di);
}

#ifdef __PROSPERO__
// Run before enabling guest rendering, media, or the window.
extern "C" [[noreturn]] void cg_ps5_gpu_selftest(void) {
    const CgCoreConfig config{.device = CG_DEVICE_VULKAN, .mem_mode = CG_MEM_MIRROR};
    auto v = std::make_unique<Vk>();
    v->cfg = &config;
    const char *why = nullptr;
    vk_log(v.get(), "core: GPU selftest: starting offscreen clear and readback");
    if (!dev_init(v.get(), &why, nullptr, true)) {
        vk_log(v.get(), "[RED] core: GPU selftest: failed to initialize (%s)", why ? why : "unknown");
        plat_exit(EXIT_FAILURE);
    }

    // Keep the callback owner and submitted resources alive through the failure exit.
    const auto fail = [&](const char *site, VkResult result) {
        vk_log(v.get(), "[RED] core: GPU selftest: %s failed (%d)", site, int(result));
        plat_exit(EXIT_FAILURE);
    };
#define CHECK_SELFTEST(call) do { const VkResult r = (call); if (r != VK_SUCCESS) fail(#call, r); } while (0)
    const auto allocate = [&](VkMemoryRequirements req, VkMemoryPropertyFlags flags, VkDeviceMemory *memory) {
        for (uint32_t i = 0; i < v->mp.memoryTypeCount; i++) {
            if ((req.memoryTypeBits & (1u << i)) && (v->mp.memoryTypes[i].propertyFlags & flags) == flags) {
                VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, req.size, i};
                return vkAllocateMemory(v->dev, &ai, nullptr, memory);
            }
        }
        return VK_ERROR_FEATURE_NOT_PRESENT;
    };

    constexpr uint32_t side = 8, bytes = side * side * 4;
    VkImage image;
    const VkImageCreateInfo image_info = {
        VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, nullptr, 0, VK_IMAGE_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM,
        {side, side, 1}, 1, 1, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL,
        VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_SHARING_MODE_EXCLUSIVE,
        0, nullptr, VK_IMAGE_LAYOUT_UNDEFINED
    };
    CHECK_SELFTEST(vkCreateImage(v->dev, &image_info, nullptr, &image));
    VkMemoryRequirements req;
    VkDeviceMemory image_memory;
    vkGetImageMemoryRequirements(v->dev, image, &req);
    CHECK_SELFTEST(allocate(req, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &image_memory));
    CHECK_SELFTEST(vkBindImageMemory(v->dev, image, image_memory, 0));

    VkBuffer buffer;
    const VkBufferCreateInfo buffer_info = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, bytes,
                                          VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_SHARING_MODE_EXCLUSIVE};
    CHECK_SELFTEST(vkCreateBuffer(v->dev, &buffer_info, nullptr, &buffer));
    VkDeviceMemory buffer_memory;
    vkGetBufferMemoryRequirements(v->dev, buffer, &req);
    CHECK_SELFTEST(allocate(req, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, &buffer_memory));
    CHECK_SELFTEST(vkBindBufferMemory(v->dev, buffer, buffer_memory, 0));
    void *map;
    CHECK_SELFTEST(vkMapMemory(v->dev, buffer_memory, 0, bytes, 0, &map));
    memset(map, 0x5a, bytes);

    VkCommandPool pool;
    const VkCommandPoolCreateInfo pool_info = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, 0, v->qfam};
    CHECK_SELFTEST(vkCreateCommandPool(v->dev, &pool_info, nullptr, &pool));
    VkCommandBuffer cb;
    const VkCommandBufferAllocateInfo cb_info = {
        VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1
    };
    CHECK_SELFTEST(vkAllocateCommandBuffers(v->dev, &cb_info, &cb));
    const VkCommandBufferBeginInfo begin = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr,
                                            VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    CHECK_SELFTEST(vkBeginCommandBuffer(cb, &begin));
    const VkImageSubresourceRange range = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    const VkClearColorValue color = {{1.0f, 0.0f, 1.0f, 1.0f}};
    image_barrier(cb, image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, range.aspectMask);
    vkCmdClearColorImage(cb, image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &color, 1, &range);
    image_barrier(cb, image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, range.aspectMask);
    const VkBufferImageCopy copy = {0, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {side, side, 1}};
    vkCmdCopyImageToBuffer(cb, image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, buffer, 1, &copy);
    const VkMemoryBarrier2 host_read = {VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, nullptr, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                                       VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT};
    const VkDependencyInfo dependency = {VK_STRUCTURE_TYPE_DEPENDENCY_INFO, nullptr, 0, 1, &host_read};
    vkCmdPipelineBarrier2(cb, &dependency);
    CHECK_SELFTEST(vkEndCommandBuffer(cb));

    VkFence fence;
    const VkFenceCreateInfo fence_info = {VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    CHECK_SELFTEST(vkCreateFence(v->dev, &fence_info, nullptr, &fence));
    const VkCommandBufferSubmitInfo command = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, cb, 0};
    const VkSubmitInfo2 submit = {VK_STRUCTURE_TYPE_SUBMIT_INFO_2, nullptr, 0, 0, nullptr, 1, &command};
    CHECK_SELFTEST(vkQueueSubmit2(v->q, 1, &submit, fence));
    CHECK_SELFTEST(vkWaitForFences(v->dev, 1, &fence, VK_TRUE, v->retire_timeout_ns));
#undef CHECK_SELFTEST

    constexpr uint8_t pixel[] = {255, 0, 255, 255};
    for (uint32_t offset = 0; offset < bytes; offset += sizeof pixel) {
        const auto *sample = static_cast<const uint8_t *>(map) + offset;
        if (memcmp(sample, pixel, sizeof pixel)) {
            vk_log(v.get(), "[RED] core: GPU selftest: readback mismatch at pixel %u (%u %u %u %u)",
                   offset / 4, sample[0], sample[1], sample[2], sample[3]);
            plat_exit(EXIT_FAILURE);
        }
    }
    vkDestroyFence(v->dev, fence, nullptr);
    vkDestroyCommandPool(v->dev, pool, nullptr);
    vkDestroyImage(v->dev, image, nullptr);
    vkFreeMemory(v->dev, image_memory, nullptr);
    vkUnmapMemory(v->dev, buffer_memory);
    vkDestroyBuffer(v->dev, buffer, nullptr);
    vkFreeMemory(v->dev, buffer_memory, nullptr);
    vk_dev_destroy(v.get(), true);
    vk_log(v.get(), "core: GPU selftest: PASS (256 bytes verified after fence completion)");
    plat_exit(EXIT_SUCCESS);
}
#endif


// The waits of a present (the previous present's fence, the next swapchain image: the display's pace), apart from its
// recording so that a front end can make them outside the lock its submits take. Its image is kept until the present
// that uses it (a second call before that waits for nothing). Calls to it and vk_present must not overlap.
void vk_present_acquire(Vk *v, CgCorePresentTiming *perf) {
    if (!v->window || v->sc_acquired || vk_submit_terminal(v)) return;
    bool ready = v->swapchain != VK_NULL_HANDLE;
#ifdef _WIN32
    ready |= v->gdi_image != VK_NULL_HANDLE;
#endif
    if (cio_window_take_dirty() || !ready) {
        if (vk_idle(v, "swapchain_recreate") != VK_SUCCESS) return;
        if (!create_swapchain(v)) return;
    }
    if (v->present_pending) {
        WaitTiming timing("present_fence", v->prof_present_batch, 0, 0, 0, true);
        const uint64_t start = perf ? plat_now_ns() : 0;
        VkResult r = vkWaitForFences(v->dev, 1, &v->present_fence, VK_TRUE,
                                     v->strict_import ? v->retire_timeout_ns : UINT64_MAX);
        if (perf) perf->prior_blit_ns += plat_now_ns() - start;
        timing.stop();
        if (vk_sync_failed(v, r, "present fence")) return;
        v->present_pending = 0;
    }
    int slot = (v->present_slot + 1) % Vk::NFRAMES;
#ifdef _WIN32
    if (v->gdi_image) {
        v->present_slot = slot, v->sc_index = 0, v->sc_acquired = 1;
        return;
    }
#endif
    uint32_t idx;
    WaitTiming timing("acquire_image", 0, 0, 0, 0, true);
    const uint64_t start = perf ? plat_now_ns() : 0;
    uint64_t acquire_timeout = UINT64_MAX;
#ifdef __PROSPERO__
    acquire_timeout = v->retire_timeout_ns;
#endif
    VkResult r = vkAcquireNextImageKHR(v->dev, v->swapchain, acquire_timeout, v->sc_acquire[slot], VK_NULL_HANDLE, &idx);
    if (perf) perf->acquire_image_ns += plat_now_ns() - start;
    timing.stop();
    if (r == VK_ERROR_OUT_OF_DATE_KHR) {
        cio_window_mark_dirty();
        return;
    }
    if (r && r != VK_SUBOPTIMAL_KHR) { vk_sync_failed(v, r, "acquire display image"); return; }
    v->present_slot = slot, v->sc_index = idx, v->sc_acquired = 1;
}

static const Vk::PresentSample &present_sample(const Vk *v, uint64_t id) {
    return v->present_samples[id % std::size(v->present_samples)];
}

static void display_actual(Vk *v) {
    VkPastPresentationTimingGOOGLE timings[32];
    uint32_t n = std::size(timings);
    VkResult r = v->past_timing(v->dev, v->swapchain, &n, timings);
    if (r != VK_SUCCESS && r != VK_INCOMPLETE) return;
    std::sort(timings, timings + n, [](const auto &a, const auto &b) { return a.actualPresentTime < b.actualPresentTime; });
    const uint64_t observed = n ? plat_now_ns() : 0;
    for (uint32_t i = 0; i < n; ++i) {
        const auto &t = timings[i];
        const auto &sample = present_sample(v, t.presentID);
        if (uint32_t(sample.id) != t.presentID || !sample.id || sample.id > v->last_id || sample.id <= v->displayed_id ||
            t.actualPresentTime <= v->displayed_ns) continue;
        // A missing timing record makes the hold length of the previous image unknown.
        const uint64_t gap = v->displayed_id && sample.id == v->displayed_id + 1 ? t.actualPresentTime - v->displayed_ns : 0;
        const uint64_t holds = v->refresh_ns && gap ? (gap + v->refresh_ns / 2) / v->refresh_ns : 0;
        const uint64_t age = sample.queued_ns <= t.actualPresentTime && t.actualPresentTime <= observed
                             ? t.actualPresentTime - sample.queued_ns : 0;
        vk_log(v, "display: actual frame %llu swapchain %u id %llu actual_ns %llu interval_ns %llu previous_holds %llu "
                  "refresh_ns %llu queue_age_ns %llu margin_ns %llu",
               (unsigned long long)sample.frame, v->sc_generation, (unsigned long long)sample.id,
               (unsigned long long)t.actualPresentTime, (unsigned long long)gap, (unsigned long long)holds,
               (unsigned long long)v->refresh_ns, (unsigned long long)age, (unsigned long long)t.presentMargin);
        v->displayed_id = sample.id, v->displayed_ns = t.actualPresentTime;
    }
}

// Opportunistic feedback from guest acquire. A missed poll leaves FIFO submission and swapchain state alone.
void vk_present_feedback(Vk *v) {
    if (!v->swapchain || !v->last_id || vk_submit_terminal(v)) return;
    if (v->wait_present) {
        const uint64_t id = v->previous_id > v->observed_id ? v->previous_id : v->last_id;
        if (id > v->observed_id && v->wait_present(v->dev, v->swapchain, id, 0) == VK_SUCCESS) {
            v->observed_id = id;
            const auto &sample = present_sample(v, id);
            vk_log(v, "display: completion frame %llu swapchain %u id %llu observed_ns %llu",
                   (unsigned long long)sample.frame, v->sc_generation, (unsigned long long)id,
                   (unsigned long long)plat_now_ns());
        }
    }
    if (v->past_timing) display_actual(v);
}

// Presents crop of src scaled into the window, on its own command buffer after the batches before it (the queue keeps
// their order). FIFO: the swapchain paces at the display's rate (in vk_present_acquire, made here when it was not)
void vk_present(Vk *v, Img *src, const int crop[4], const CgCorePresentRequest *request, CgCorePresentTiming *perf) {
    if (v->shader_access_address && ++v->shader_access_presents % 120 == 0) {
        const auto &n = v->shader_access_counts;
        vk_log(v, "core: shader access samples through present %u: global read %llu, global write or atomic %llu, "
                  "storage bounds %llu, descriptor index %llu", v->shader_access_presents,
               (unsigned long long)n[0], (unsigned long long)n[1], (unsigned long long)n[2], (unsigned long long)n[3]);
    }
    if (v->wait_stats && ++v->wait_presents % 60 == 0) {
        static const char *const why[Vk::WAIT_KINDS] = {"other", "pool", "ring", "throttle", "cmd", "staging", "readback"};
        char line[512];
        size_t at = 0;
        for (int i = 0; i < Vk::WAIT_KINDS; i++) {
            int w = snprintf(line + at, sizeof line - at, " %s %llu %.1f ms", why[i], (unsigned long long)v->wait_n[i],
                             v->wait_ns[i] / 1e6 / 60);
            if (w > 0 && (size_t)w < sizeof line - at) at += (size_t)w;
            v->wait_n[i] = v->wait_ns[i] = 0;
        }
        vk_log(v, "core: GPU waits over 60 presents (API call count, ms per present):%s; pool copies switched %llu", line,
               (unsigned long long)v->pool_switches);
    }
    if (!v->window || !src) return;
    const uint64_t drain_start = perf ? plat_now_ns() : 0;
    const VkResult drained = vk_submit_drain(v);
    if (perf) perf->submit_drain_ns += plat_now_ns() - drain_start;
    if (vk_sync_failed(v, drained, "present issue order") || vk_submit_terminal(v)) return;
    vk_present_acquire(v, perf);
    if (!v->sc_acquired) return;
    v->present_src = VK_NULL_HANDLE;   // acquire has waited for the previous source
    const int slot = v->present_slot;
    const uint32_t idx = v->sc_index;
    VkCommandPoolCreateInfo pci = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, VK_COMMAND_POOL_CREATE_TRANSIENT_BIT, v->qfam};
    if (!v->present_pools[slot]) vkCreateCommandPool(v->dev, &pci, nullptr, &v->present_pools[slot]);
    VkCommandPool pool = v->present_pools[slot];
    vkResetCommandPool(v->dev, pool, 0);
    VkCommandBufferAllocateInfo ai = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
    if (!v->present_cbs[slot]) vkAllocateCommandBuffers(v->dev, &ai, &v->present_cbs[slot]);
    VkCommandBuffer cb = v->present_cbs[slot];
    VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    vkBeginCommandBuffer(cb, &bi);
    const bool source_ready = vk_img_prepare_present(v, cb, src);
    VkImage dst = v->sc_images[idx];
    image_barrier(cb, dst, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT);
    VkClearColorValue black = {};
    VkImageSubresourceRange all = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdClearColorImage(cb, dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &black, 1, &all);
    if (source_ready) {
        vk_barrier_all(cb);
        // the guest's crop where it lies inside the texture, else the whole texture (as hos/nvn/present.c's crop_of)
        int cx = 0, cy = 0, cw = (int)src->d.width, ch = (int)src->d.height;
        if (crop && crop[0] >= 0 && crop[1] >= 0 && crop[2] > 0 && crop[3] > 0 &&
            (int64_t)crop[0] + crop[2] <= cw && (int64_t)crop[1] + crop[3] <= ch)
            cx = crop[0], cy = crop[1], cw = crop[2], ch = crop[3];
        // fit the picture into the window, keeping its aspect
        double sx = (double)v->sc_extent.width / cw, sy = (double)v->sc_extent.height / ch, s = sx < sy ? sx : sy;
        int dw = (int)(cw * s), dh = (int)(ch * s), dx = ((int)v->sc_extent.width - dw) / 2, dy = ((int)v->sc_extent.height - dh) / 2;
        VkImageBlit b = {{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {{cx, cy, 0}, {cx + cw, cy + ch, 1}},
                         {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {{dx, dy, 0}, {dx + dw, dy + dh, 1}}};
        vkCmdBlitImage(cb, src->img, VK_IMAGE_LAYOUT_GENERAL, dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &b, VK_FILTER_LINEAR);
    }
    bool readback = false;
#ifdef _WIN32
    readback = v->gdi_image != VK_NULL_HANDLE;
    if (readback) {
        image_barrier(cb, dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT);
        VkBufferImageCopy copy = {};
        copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        copy.imageExtent = {v->sc_extent.width, v->sc_extent.height, 1};
        vkCmdCopyImageToBuffer(cb, dst, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, v->gdi_pixels, 1, &copy);
        VkMemoryBarrier2 host = {VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, nullptr, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                                 VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT};
        VkDependencyInfo dep = {VK_STRUCTURE_TYPE_DEPENDENCY_INFO, nullptr, 0, 1, &host};
        vkCmdPipelineBarrier2(cb, &dep);
    }
#endif
    if (!readback)
        image_barrier(cb, dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, VK_IMAGE_ASPECT_COLOR_BIT);
    vkEndCommandBuffer(cb);
    VkSemaphoreSubmitInfo wait = {VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, v->sc_acquire[slot], 0, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0};
    VkSemaphoreSubmitInfo sig = {VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, v->sc_release[idx % 8], 0, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0};
    VkCommandBufferSubmitInfo cbi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, cb, 0};
    VkSubmitInfo2 si = {VK_STRUCTURE_TYPE_SUBMIT_INFO_2, nullptr, 0, 1, &wait, 1, &cbi, 1, &sig};
    if (readback) si.waitSemaphoreInfoCount = si.signalSemaphoreInfoCount = 0;
    plat_mutex_lock(&v->qlock);
    VkResult r = vk_submit_terminal(v) ? VK_ERROR_DEVICE_LOST : vkResetFences(v->dev, 1, &v->present_fence);
    if (r == VK_SUCCESS) {
        Ps5CpuScope cpu(PS5_CPU_SUBMIT);
        WaitTiming timing("present_queue_submit", v->submitted);
        r = vkQueueSubmit2(v->q, 1, &si, v->present_fence);
    }
    if (r != VK_SUCCESS) {
        plat_mutex_unlock(&v->qlock);
        vk_sync_failed(v, r, "present queue submit");
        return;
    }
    v->present_src = src->img;
    v->present_pending = 1;
    if (wait_profile_enabled) v->prof_present_batch = v->submitted;
    v->sc_acquired = 0;
#ifdef _WIN32
    if (readback) {
        plat_mutex_unlock(&v->qlock);
        const uint64_t start = perf ? plat_now_ns() : 0;
        WaitTiming timing("gdi_present_fence", v->prof_present_batch, 0, 0, 0, true);
        r = vkWaitForFences(v->dev, 1, &v->present_fence, VK_TRUE, v->strict_import ? v->retire_timeout_ns : UINT64_MAX);
        timing.stop();
        if (vk_sync_failed(v, r, "GDI present fence")) return;
        v->present_pending = 0;
        v->present_src = VK_NULL_HANDLE;
        if (cio_window_blit_bgra(v->gdi_pixels_alloc.map, v->sc_extent.width, v->sc_extent.height)) {
            cio_window_presented();
            __atomic_add_fetch(&v->prof_presents, 1, __ATOMIC_RELAXED);
        } else {
            vk_log(v, "core: GDI present failed, using the Vulkan swapchain");
            v->gdi_present = false;
            cio_window_mark_dirty();
        }
        if (perf) perf->queue_present_ns += plat_now_ns() - start;
        return;
    }
#endif
    const uint64_t id = perf && !perf->timings_only && request ? ++v->present_id : 0;
    VkPresentIdKHR present_id = {VK_STRUCTURE_TYPE_PRESENT_ID_KHR, nullptr, 1, &id};
    VkPresentTimeGOOGLE when = {uint32_t(id), 0};
    VkPresentTimesInfoGOOGLE times = {VK_STRUCTURE_TYPE_PRESENT_TIMES_INFO_GOOGLE,
                                     v->wait_present ? &present_id : nullptr, 1, &when};
    const void *chain = nullptr;
    if (id) chain = v->past_timing ? static_cast<const void *>(&times) : v->wait_present ? &present_id : nullptr;
    VkPresentInfoKHR pi = {VK_STRUCTURE_TYPE_PRESENT_INFO_KHR, chain, 1, &v->sc_release[idx % 8], 1, &v->swapchain, &idx, nullptr};
    const uint64_t queued = perf ? plat_now_ns() : 0;
    {
        WaitTiming timing("queue_present", v->submitted);
        r = vkQueuePresentKHR(v->q, &pi);
        if (perf) perf->queue_present_ns += plat_now_ns() - queued;
    }
    if (id && (r == VK_SUCCESS || r == VK_SUBOPTIMAL_KHR)) {
        v->previous_id = v->last_id, v->last_id = id;
        v->present_samples[id % std::size(v->present_samples)] = {id, request->frame, queued};
        perf->present_id = id, perf->queue_ns = queued;
        perf->swapchain_generation = v->sc_generation;
    }
    __atomic_add_fetch(&v->prof_presents, 1, __ATOMIC_RELAXED);
    plat_mutex_unlock(&v->qlock);
    if (r == VK_ERROR_OUT_OF_DATE_KHR || r == VK_SUBOPTIMAL_KHR) cio_window_mark_dirty();
    else vk_sync_failed(v, r, "queue present");
    if (r == VK_SUCCESS || r == VK_SUBOPTIMAL_KHR) {
#ifdef _WIN32
        if (v->display_keepalive) cio_window_display_keepalive();
#endif
        cio_window_presented();
    }
}

}   // namespace cg
