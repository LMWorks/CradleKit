// SPDX-License-Identifier: GPL-3.0-or-later
// NVIDIA DLSS Super Resolution / DLAA through Streamline for CG_REC_UPSCALE (NVN 2's nvnCommandBufferEvaluateDlss), on
// Windows (after Recompia's runtime/src/gfx/extras/temporal_dlss.cpp). Streamline's headers are vendored
// (gfx/third_party/nvidia_streamline, MIT); its DLLs are loaded at run time and nothing is linked: sl.interposer.dll
// (its NVIDIA signature checked first), its plugins sl.common.dll and sl.dlss.dll, and nvngx_dlss.dll (NVIDIA RTX SDK
// licence, never in this repository) from CgCoreConfig.upscaler_dir, else upscalers/streamline next to the executable,
// else the executable's folder. Streamline has to see vkCreateInstance, vkCreateDevice and the swapchain calls, so when
// DLSS is wanted the loader's entry points come from its vkGetInstanceProcAddr (vk_dlss_preinit, called by vk_dev.cpp
// before the instance); it is started once a process, by the first core that wants it.
// Elsewhere (and when DLSS cannot be had) CG_REC_UPSCALE is a filtered copy (vk_exec.cpp).
#ifdef _WIN32   // (sl_security.h's signature check uses Windows 8's WinVerifyTrust settings: MinGW's headers hide them below)
#undef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00
#undef NTDDI_VERSION
#define NTDDI_VERSION 0x0A000000
#endif
#include "vk_int.h"

#ifdef _WIN32
#include <windows.h>

#include <string>
#include <unordered_map>
#include <vector>

#include "../../third_party/nvidia_streamline/include/sl.h"
#include "../../third_party/nvidia_streamline/include/sl_consts.h"
#include "../../third_party/nvidia_streamline/include/sl_dlss.h"
#include "../../third_party/nvidia_streamline/include/sl_security.h"
#endif

namespace cg {

#ifdef _WIN32
namespace {

std::wstring widen(const char *s) {
    if (!s || !*s) return {};
    int n = MultiByteToWideChar(CP_UTF8, 0, s, -1, nullptr, 0);
    std::wstring w((size_t)(n > 0 ? n - 1 : 0), L'\0');
    if (n > 1) MultiByteToWideChar(CP_UTF8, 0, s, -1, w.data(), n);
    return w;
}
std::string narrow(const std::wstring &w) {
    int n = WideCharToMultiByte(CP_UTF8, 0, w.c_str(), -1, nullptr, 0, nullptr, nullptr);
    std::string s((size_t)(n > 0 ? n - 1 : 0), '\0');
    if (n > 1) WideCharToMultiByte(CP_UTF8, 0, w.c_str(), -1, s.data(), n, nullptr, nullptr);
    return s;
}
int exists(const std::wstring &p) { return GetFileAttributesW(p.c_str()) != INVALID_FILE_ATTRIBUTES; }

// The folder of sl.interposer.dll (with a trailing separator)
std::wstring sl_dir(const char *cfg_dir) {
    std::wstring p = widen(cfg_dir);
    if (p.empty()) {
        wchar_t b[MAX_PATH];
        DWORD n = GetModuleFileNameW(nullptr, b, MAX_PATH);
        std::wstring exe(b, n);
        size_t s = exe.find_last_of(L"\\/");
        exe = s == std::wstring::npos ? std::wstring() : exe.substr(0, s + 1);
        std::wstring pkg = exe + L"upscalers\\streamline\\";
        return exists(pkg + L"sl.interposer.dll") ? pkg : exe;
    }
    if (p.back() != L'\\' && p.back() != L'/') p += L'\\';
    return p;
}

struct Sl {
    HMODULE mod = nullptr;
    int tried = 0, started = 0;
    PFN_vkGetInstanceProcAddr gipa = nullptr;
    PFun_slIsFeatureSupported *supported = nullptr;
    PFun_slGetNewFrameToken *token = nullptr;
    PFun_slSetConstants *constants = nullptr;
    PFun_slSetTagForFrame *tag = nullptr;
    PFun_slEvaluateFeature *evaluate = nullptr;
    PFun_slGetFeatureFunction *feature_fn = nullptr;
    PFun_slDLSSSetOptions *set_options = nullptr;
    PFun_slDLSSGetOptimalSettings *optimal = nullptr;
    std::wstring dir;
    Vk *log_to = nullptr;   // (Streamline's lines go to the core that started it, then to the next made; log_lock)
    struct View { sl::DLSSMode mode = sl::DLSSMode::eCount; uint32_t w = 0, h = 0; float pre = -1; uint32_t flags = ~0u; };
    std::unordered_map<uint32_t, View> views;   // by viewport (a network each)
    uint64_t evaluations = 0;
    int failed = 0;
};
Sl sl_state;
PlatMutex sl_lock = PLAT_MUTEX_INIT;   // (vk_dlss_preinit: cores made on several threads)
PlatMutex log_lock = PLAT_MUTEX_INIT;  // (log_to: Streamline logs from its own threads and inside calls under sl_lock)

void on_log(sl::LogType type, const char *msg) {
    if (type == sl::LogType::eInfo) return;
    std::string m = msg ? msg : "";
    while (!m.empty() && (m.back() == '\n' || m.back() == '\r')) m.pop_back();
    plat_mutex_lock(&log_lock);
    if (sl_state.log_to) vk_log(sl_state.log_to, "core: streamline: %s", m.c_str());
    plat_mutex_unlock(&log_lock);
}
// v takes Streamline's lines when no live core does
void log_adopt(Vk *v) {
    plat_mutex_lock(&log_lock);
    if (!sl_state.log_to) sl_state.log_to = v;
    plat_mutex_unlock(&log_lock);
}

// NVN's method (0: input 1/2, 1: 1/3, 2: 1/1) as DLSS's mode
sl::DLSSMode mode_of_method(int method) {
    return method == 1 ? sl::DLSSMode::eUltraPerformance : method == 2 ? sl::DLSSMode::eDLAA : sl::DLSSMode::eMaxPerformance;
}
// An evaluation's mode from its sizes (the game may render at any size of the range)
sl::DLSSMode mode_of_ratio(double r) {
    return r < 1.01 ? sl::DLSSMode::eDLAA : r < 1.55 ? sl::DLSSMode::eMaxQuality : r < 1.8 ? sl::DLSSMode::eBalanced
           : r < 2.2 ? sl::DLSSMode::eMaxPerformance : sl::DLSSMode::eUltraPerformance;
}

// Whether the device the core will take (vk_dev.cpp's choice: the first discrete GPU, CG_VK_DEVICE_NAME) is an NVIDIA
// GPU with the extensions Streamline's vkCreateDevice requires: with Streamline in front, a device without them is
// not made at all (Iris Xe: "Required device extension VK_NVX_binary_import unsupported"). A short-lived instance of
// the loader's own, without a device.
int nvidia_device(PFN_vkGetInstanceProcAddr loader) {
    auto create = (PFN_vkCreateInstance)loader(nullptr, "vkCreateInstance");
    VkApplicationInfo app = {VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr, "probe", 1, "CradleKit", 1, VK_API_VERSION_1_3};
    VkInstanceCreateInfo ici = {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, nullptr, 0, &app, 0, nullptr, 0, nullptr};
    VkInstance inst = VK_NULL_HANDLE;
    if (!create || create(&ici, nullptr, &inst)) return 0;
    auto destroy = (PFN_vkDestroyInstance)loader(inst, "vkDestroyInstance");
    auto enumerate = (PFN_vkEnumeratePhysicalDevices)loader(inst, "vkEnumeratePhysicalDevices");
    auto props = (PFN_vkGetPhysicalDeviceProperties)loader(inst, "vkGetPhysicalDeviceProperties");
    auto exts = (PFN_vkEnumerateDeviceExtensionProperties)loader(inst, "vkEnumerateDeviceExtensionProperties");
    int ok = 0, best_score = -1;
    uint32_t n = 0;
    if (enumerate && props && exts && !enumerate(inst, &n, nullptr) && n) {
        std::vector<VkPhysicalDevice> pds(n);
        enumerate(inst, &n, pds.data());
        const char *only = getenv("CG_VK_DEVICE_NAME");
        for (VkPhysicalDevice pd : pds) {
            VkPhysicalDeviceProperties p;
            props(pd, &p);
            uint32_t ne = 0;
            exts(pd, nullptr, &ne, nullptr);
            std::vector<VkExtensionProperties> ex(ne);
            exts(pd, nullptr, &ne, ex.data());
            int push = 0, nvx = 0;
            for (const VkExtensionProperties &e : ex)
                push |= !strcmp(e.extensionName, "VK_KHR_push_descriptor"), nvx |= !strcmp(e.extensionName, "VK_NVX_binary_import");
            if (p.apiVersion < VK_API_VERSION_1_3 || !push || (only && *only && !strstr(p.deviceName, only))) continue;
            int score = p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? 3 : p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ? 2 : 1;
            if (score > best_score) best_score = score, ok = p.vendorID == 0x10de && nvx;
        }
    }
    if (destroy) destroy(inst, nullptr);
    return ok;
}

}   // namespace

PFN_vkGetInstanceProcAddr vk_dlss_preinit(Vk *v, PFN_vkGetInstanceProcAddr loader) {
    if (v->cfg->upscaler == CG_UPSCALER_OFF) return nullptr;
    plat_mutex_lock(&sl_lock);
    Sl &s = sl_state;
    if (s.tried) {
        PFN_vkGetInstanceProcAddr g = s.started ? s.gipa : nullptr;
        if (g) log_adopt(v);
        plat_mutex_unlock(&sl_lock);
        return g;
    }
    s.tried = 1;
    s.dir = sl_dir(v->cfg->upscaler_dir);
    const std::wstring dll = s.dir + L"sl.interposer.dll";
    const int asked = v->cfg->upscaler == CG_UPSCALER_DLSS;
    auto none = [&](const char *why) -> PFN_vkGetInstanceProcAddr {
        if (asked || why[0] != '-') vk_log(v, "core: DLSS: %s: the filtered copy stands in", why[0] == '-' ? why + 1 : why);
        plat_mutex_unlock(&sl_lock);
        return nullptr;
    };
    if (!exists(dll) || !exists(s.dir + L"sl.dlss.dll") || !exists(s.dir + L"nvngx_dlss.dll"))
        return none(("-no sl.interposer.dll, sl.dlss.dll and nvngx_dlss.dll in " + narrow(s.dir)).c_str());
    if (!nvidia_device(loader)) return none("-the GPU taken is not an NVIDIA GPU that runs DLSS");
    if (!sl::security::verifyEmbeddedSignature(dll.c_str())) return none("sl.interposer.dll has no valid NVIDIA signature");
    s.mod = LoadLibraryW(dll.c_str());
    if (!s.mod) return none("sl.interposer.dll does not load");
    auto get = [&](const char *n) { return (void *)GetProcAddress(s.mod, n); };
    auto init = (PFun_slInit *)get("slInit");
    s.supported = (PFun_slIsFeatureSupported *)get("slIsFeatureSupported");
    s.token = (PFun_slGetNewFrameToken *)get("slGetNewFrameToken");
    s.constants = (PFun_slSetConstants *)get("slSetConstants");
    s.tag = (PFun_slSetTagForFrame *)get("slSetTagForFrame");
    s.evaluate = (PFun_slEvaluateFeature *)get("slEvaluateFeature");
    s.feature_fn = (PFun_slGetFeatureFunction *)get("slGetFeatureFunction");
    s.gipa = (PFN_vkGetInstanceProcAddr)get("vkGetInstanceProcAddr");
    if (!init || !s.supported || !s.token || !s.constants || !s.tag || !s.evaluate || !s.feature_fn || !s.gipa)
        return none("sl.interposer.dll lacks the Streamline API");
    static const wchar_t *paths[1];
    paths[0] = s.dir.c_str();
    static const sl::Feature features[] = {sl::kFeatureDLSS};
    sl::Preferences pref;
    pref.showConsole = false;
    pref.logLevel = sl::LogLevel::eDefault;
    pref.pathsToPlugins = paths;
    pref.numPathsToPlugins = 1;
    pref.pathToLogsAndData = nullptr;
    pref.logMessageCallback = &on_log;
    // no state restored after an evaluation (vk_exec.cpp binds everything again); resources tagged a frame at a time
    pref.flags = sl::PreferenceFlags::eDisableCLStateTracking | sl::PreferenceFlags::eUseFrameBasedResourceTagging;
    pref.featuresToLoad = features;
    pref.numFeaturesToLoad = 1;
    pref.engine = sl::EngineType::eCustom;
    pref.engineVersion = "1.0";
    pref.projectId = "3c5d2a8e-6b1f-4f0a-9e72-1d4b8c6a5f39";
    pref.renderAPI = sl::RenderAPI::eVulkan;
    log_adopt(v);
    sl::Result r = init(pref, sl::kSDKVersion);
    if (r != sl::Result::eOk) {
        char b[64];
        snprintf(b, sizeof b, "slInit failed (%d)", (int)r);
        return none(b);
    }
    s.started = 1;
    vk_log(v, "core: DLSS: Streamline %d.%d.%d started from %s: the Vulkan instance and device are made through it",
           SL_VERSION_MAJOR, SL_VERSION_MINOR, SL_VERSION_PATCH, narrow(s.dir).c_str());
    PFN_vkGetInstanceProcAddr g = s.gipa;
    plat_mutex_unlock(&sl_lock);
    return g;
}

void vk_dlss_device(Vk *v) {
    Sl &s = sl_state;
    v->dlss = 0;
    if (!s.started || v->cfg->upscaler == CG_UPSCALER_OFF) return;
    plat_mutex_lock(&sl_lock);
    sl::AdapterInfo ai;
    ai.vkPhysicalDevice = (void *)v->pd;
    sl::Result sup = s.supported(sl::kFeatureDLSS, ai);
    if (sup != sl::Result::eOk) {
        vk_log(v, "core: DLSS: not supported on %s (slIsFeatureSupported %d): the filtered copy stands in", v->name, (int)sup);
    } else if (s.feature_fn(sl::kFeatureDLSS, "slDLSSSetOptions", (void *&)s.set_options) != sl::Result::eOk || !s.set_options ||
               s.feature_fn(sl::kFeatureDLSS, "slDLSSGetOptimalSettings", (void *&)s.optimal) != sl::Result::eOk || !s.optimal) {
        vk_log(v, "core: DLSS: the plugin's functions are missing: the filtered copy stands in");
    } else {
        v->dlss = 1;
        vk_log(v, "core: DLSS: on %s", v->name);
    }
    plat_mutex_unlock(&sl_lock);
}

int vk_dlss_sizes(Vk *v, int method, uint32_t w, uint32_t h, uint32_t out[6]) {
    Sl &s = sl_state;
    if (!v->dlss || !w || !h) return 0;
    sl::DLSSOptions o;
    o.mode = mode_of_method(method);
    o.outputWidth = w, o.outputHeight = h;
    sl::DLSSOptimalSettings st;
    plat_mutex_lock(&sl_lock);
    sl::Result r = s.optimal(o, st);
    plat_mutex_unlock(&sl_lock);
    if (r != sl::Result::eOk || !st.optimalRenderWidth) return 0;
    out[0] = st.optimalRenderWidth, out[1] = st.optimalRenderHeight;
    out[2] = st.renderWidthMin ? st.renderWidthMin : st.optimalRenderWidth;
    out[3] = st.renderHeightMin ? st.renderHeightMin : st.optimalRenderHeight;
    out[4] = st.renderWidthMax ? st.renderWidthMax : st.optimalRenderWidth;
    out[5] = st.renderHeightMax ? st.renderHeightMax : st.optimalRenderHeight;
    return 1;
}

int vk_dlss_evaluate(Vk *v, VkCommandBuffer cb, const CgRecUpscale *u) {
    Sl &s = sl_state;
    if (!v->dlss || s.failed || !u->depth.addr || !u->motion.addr) return 0;   // (DLSS needs depth and motion vectors)
    CgView whole;
    memset(&whole, 0, sizeof whole);
    whole.target = 0xff;
    struct In { const CgImage *d; Img *im; VkImageView view; };
    In in[6] = {{&u->color}, {&u->depth}, {&u->motion}, {&u->out}, {&u->exposure}, {&u->bias}};
    for (int k = 0; k < 6; k++) {
        if (!in[k].d->addr) continue;
        in[k].im = vk_img_get(v, in[k].d, 0);
        if (!in[k].im || !vk_img_prepare(v, cb, in[k].im)) return 0;
        in[k].view = vk_img_view(v, in[k].im, &whole, k == 3 ? 2 : 0);   // (the output: a storage view)
        if (!in[k].view) return 0;
    }
    auto res = [](const In &x) {
        sl::Resource r(sl::ResourceType::eTex2d, (void *)x.im->img, nullptr, (void *)x.view, (uint32_t)VK_IMAGE_LAYOUT_GENERAL);
        r.width = x.d->width, r.height = x.d->height, r.nativeFormat = (uint32_t)x.im->fmt;
        r.mipLevels = 1, r.arrayLayers = 1, r.flags = 0, r.usage = x.im->usage;
        return r;
    };
    plat_mutex_lock(&sl_lock);
    const sl::ViewportHandle vp((uint32_t)(u->network & 0xffffffffu));
    sl::FrameToken *frame = nullptr;
    sl::Result r = s.token(frame, nullptr);
    if (r != sl::Result::eOk || !frame) goto fail;
    {
        const uint32_t ow = (uint32_t)u->dst.w, oh = (uint32_t)u->dst.h;
        const double ratio = (double)ow / (double)(u->in.w > 0 ? u->in.w : 1);
        const int has_exposure = u->exposure.addr != 0;
        sl::DLSSOptions o;
        o.mode = mode_of_ratio(ratio);
        o.outputWidth = ow, o.outputHeight = oh;
        o.preExposure = u->pre_exposure > 0 ? u->pre_exposure : 1.0f;
        o.colorBuffersHDR = (u->flags & 1) ? sl::Boolean::eTrue : sl::Boolean::eFalse;
        o.useAutoExposure = !has_exposure || (u->flags & 0x40) ? sl::Boolean::eTrue : sl::Boolean::eFalse;
        Sl::View &vs = s.views[(uint32_t)vp];
        if (o.mode != vs.mode || ow != vs.w || oh != vs.h || o.preExposure != vs.pre || u->flags != vs.flags) {
            if ((r = s.set_options(vp, o)) != sl::Result::eOk) goto fail;
            if (o.mode != vs.mode || ow != vs.w || oh != vs.h)
                vk_log(v, "core: DLSS: viewport %u: mode %u, %dx%d -> %ux%u", (unsigned)(uint32_t)vp, (unsigned)o.mode, u->in.w,
                       u->in.h, ow, oh);
            vs.mode = o.mode, vs.w = ow, vs.h = oh, vs.pre = o.preExposure, vs.flags = u->flags;
        }
        // No camera comes with NVN's evaluation: identity matrices (DLSS Super Resolution reads the jitter, the motion
        // vectors and the reset, not the camera)
        sl::Constants c;
        sl::float4x4 id;
        for (int i = 0; i < 4; i++) id.row[i] = sl::float4(i == 0, i == 1, i == 2, i == 3);
        c.cameraViewToClip = c.clipToCameraView = c.clipToLensClip = c.clipToPrevClip = c.prevClipToClip = id;
        c.jitterOffset = sl::float2(u->jitter[0], u->jitter[1]);
        // NVN's scale takes the motion vectors to input pixels (NGX's convention); Streamline's to [-1, 1] of the input
        c.mvecScale = sl::float2(u->mv_scale[0] / (float)(u->in.w > 0 ? u->in.w : 1), u->mv_scale[1] / (float)(u->in.h > 0 ? u->in.h : 1));
        c.cameraPinholeOffset = sl::float2(0, 0);
        c.cameraPos = sl::float3(0, 0, 0), c.cameraUp = sl::float3(0, 1, 0), c.cameraRight = sl::float3(1, 0, 0);
        c.cameraFwd = sl::float3(0, 0, 1);
        c.cameraNear = 0.1f, c.cameraFar = 1000.0f, c.cameraFOV = 1.0f;
        c.cameraAspectRatio = (float)(u->in.w > 0 ? u->in.w : 1) / (float)(u->in.h > 0 ? u->in.h : 1);
        c.depthInverted = (u->flags & 8) ? sl::Boolean::eTrue : sl::Boolean::eFalse;
        c.cameraMotionIncluded = sl::Boolean::eTrue;
        c.motionVectors3D = sl::Boolean::eFalse;
        c.reset = u->reset ? sl::Boolean::eTrue : sl::Boolean::eFalse;
        c.motionVectorsJittered = (u->flags & 4) ? sl::Boolean::eTrue : sl::Boolean::eFalse;
        if ((r = s.constants(c, *frame, vp)) != sl::Result::eOk) goto fail;
        sl::Resource rc = res(in[0]), rd = res(in[1]), rm = res(in[2]), ro = res(in[3]);
        sl::Resource rx = in[4].im ? res(in[4]) : rc, rb = in[5].im ? res(in[5]) : rc;
        const uint32_t iw = (uint32_t)u->in.w, ih = (uint32_t)u->in.h;
        const sl::Extent ec{(uint32_t)u->in.y, (uint32_t)u->in.x, iw, ih};
        const sl::Extent ed{(uint32_t)u->depth_base[1], (uint32_t)u->depth_base[0], iw, ih};
        const sl::Extent em{(uint32_t)u->motion_base[1], (uint32_t)u->motion_base[0], iw, ih};
        const sl::Extent eo{(uint32_t)u->dst.y, (uint32_t)u->dst.x, ow, oh};
        const sl::Extent ex{0, 0, 1, 1};
        const sl::Extent eb{(uint32_t)u->bias_base[1], (uint32_t)u->bias_base[0], iw, ih};
        const sl::ResourceLifecycle life = sl::ResourceLifecycle::eValidUntilEvaluate;
        sl::ResourceTag tags[6] = {sl::ResourceTag(&rc, sl::kBufferTypeScalingInputColor, life, &ec),
                                   sl::ResourceTag(&rd, sl::kBufferTypeDepth, life, &ed),
                                   sl::ResourceTag(&rm, sl::kBufferTypeMotionVectors, life, &em),
                                   sl::ResourceTag(&ro, sl::kBufferTypeScalingOutputColor, life, &eo),
                                   sl::ResourceTag(&rx, sl::kBufferTypeExposure, life, &ex),
                                   sl::ResourceTag(&rb, sl::kBufferTypeBiasCurrentColorHint, life, &eb)};
        uint32_t ntags = 4;
        if (in[4].im) ntags++;
        if (in[5].im) tags[ntags++] = tags[5];
        auto *slcb = (sl::CommandBuffer *)cb;
        if ((r = s.tag(*frame, vp, tags, ntags, slcb)) != sl::Result::eOk) goto fail;
        const sl::BaseStructure *inputs[] = {&vp};
        if ((r = s.evaluate(sl::kFeatureDLSS, *frame, inputs, 1, slcb)) != sl::Result::eOk) goto fail;
    }
    s.evaluations++;
    plat_mutex_unlock(&sl_lock);
    vk_barrier_all(cb);
    vk_img_gpu_wrote(v, in[3].im);
    return 1;
fail:
    vk_log(v, "core: DLSS: a Streamline call failed (%d): DLSS off, the filtered copy stands in", (int)r);
    s.failed = 1;
    plat_mutex_unlock(&sl_lock);
    return 0;
}

const char *vk_dlss_name(Vk *v) { return v->dlss && !sl_state.failed ? "DLSS" : nullptr; }

void vk_dlss_forget(Vk *v) {
    plat_mutex_lock(&log_lock);
    if (sl_state.log_to == v) sl_state.log_to = nullptr;
    plat_mutex_unlock(&log_lock);
}

#else   // (Streamline is Windows-only)

PFN_vkGetInstanceProcAddr vk_dlss_preinit(Vk *v, PFN_vkGetInstanceProcAddr loader) {
    (void)loader;
    if (v->cfg->upscaler == CG_UPSCALER_DLSS) vk_log(v, "core: DLSS: Windows only: the filtered copy stands in");
    return nullptr;
}
void vk_dlss_device(Vk *v) { v->dlss = 0; }
int vk_dlss_sizes(Vk *v, int method, uint32_t w, uint32_t h, uint32_t out[6]) { return (void)v, (void)method, (void)w, (void)h, (void)out, 0; }
int vk_dlss_evaluate(Vk *v, VkCommandBuffer cb, const CgRecUpscale *u) { return (void)v, (void)cb, (void)u, 0; }
const char *vk_dlss_name(Vk *v) { return (void)v, nullptr; }
void vk_dlss_forget(Vk *v) { (void)v; }

#endif

}   // namespace cg
