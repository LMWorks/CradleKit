// SPDX-License-Identifier: GPL-3.0-or-later
// From DKB Recomp runtime/nvn_api_nvn2.c @ 465a0f1.
// NVN 2 procs beyond NVN 1's (nvn_procs_nvn2.inc), which Donkey Kong Bananza asked for. Only the calls whose effect
// the host can honour without knowing a new NVN 2 structure layout are here; the rest stop with their name
// (nvn_procs.c) until a call shows what they need.
#include <stdint.h>
#include <string.h>

#include "gfx.h"
#include "gfx_upscale.h"
#include "host.h"
#include "nvn_api.h"
#include "nvn_mode_trace.h"
#include "nvn_obj.h"

// ---- Queues. The host has one queue model: a queue's primary queue and its ray-tracing memory change nothing.
// void nvnQueueBuilderSetPrimaryQueue(NVNqueueBuilder *b, NVNqueue *primary)
NVN_API(nvnQueueBuilderSetPrimaryQueue) { NVN_LOG("QueueBuilderSetPrimaryQueue %p", arg_p(c, 1)); }
// void nvnQueueBuilderSetRayTracingMemorySize(NVNqueueBuilder *b, size_t n): kept for the getter only
NVN_API(nvnQueueBuilderSetRayTracingMemorySize) { ((queue_builder_t *)arg_p(c, 0))->rt_sz = (uint32_t)arg_x(c, 1); }
// NVNboolean nvnQueueBuilderGetRayTracingMemorySize(const NVNqueueBuilder *b, int *size): writes the size and says
// whether it was set (NVN 2's queue-builder getters, nxnative hle_nvn.c qb_get: "str w8, [x1]; ldrb w0, ...")
NVN_API(nvnQueueBuilderGetRayTracingMemorySize) {
    const queue_builder_t *b = arg_p(c, 0);
    int *size = arg_p(c, 1);
    if (size) *size = (int)b->rt_sz;
    ret_x(c, b->rt_sz != 0);
}
// size_t nvnQueueGetTotalRayTracingMemoryUsed(const NVNqueue *q): the host traces no rays and uses none
NVN_API(nvnQueueGetTotalRayTracingMemoryUsed) { ret_x(c, 0); }

// ---- Device
// int nvnDeviceGetFlags(const NVNdevice *d): the flags the device was initialized with
NVN_API(nvnDeviceGetFlags) { ret_x(c, ((const dev_t_ *)arg_p(c, 0))->flags); }
// NVNboolean nvnDeviceRegisterFastClear{Color,Colori,Colorui}Index(NVNdevice *, const T *color, NVNformat, int index),
// ...Stencil(NVNdevice *, int value): like the NVN 1 forms (nvn_api_core.c), "not registered" keeps the normal clear
NVN_API(nvnDeviceRegisterFastClearColorIndex) { ret_x(c, 0); }
NVN_API(nvnDeviceRegisterFastClearColoriIndex) { ret_x(c, 0); }
NVN_API(nvnDeviceRegisterFastClearColoruiIndex) { ret_x(c, 0); }
NVN_API(nvnDeviceRegisterFastClearStencil) { ret_x(c, 0); }

// ---- Device message buffer (driver debug messages): the host driver writes none
NVN_API(nvnDeviceMessageBufferSetDefaults) { (void)c; }
NVN_API(nvnDeviceMessageBufferSetDevice) { (void)c; }
NVN_API(nvnDeviceMessageBufferSetStorage) { (void)c; }
NVN_API(nvnDeviceMessageBufferBeginMessages) { (void)c; }
NVN_API(nvnDeviceMessageBufferEndMessages) { (void)c; }
NVN_API(nvnDeviceMessageBufferReset) { (void)c; }
// const NVNdeviceMessage *nvnDeviceMessageBufferGetNextMessage(...): no message
NVN_API(nvnDeviceMessageBufferGetNextMessage) { ret_x(c, 0); }

// ---- Multisample state: coverage truncation is a hint the Vulkan back end has no switch for
NVN_API(nvnMultisampleStateSetCoverageTruncationEnable) { (void)c; }
NVN_API(nvnMultisampleStateGetCoverageTruncationEnable) { ret_x(c, 0); }

// ---- Window colour space and HDR metadata: the host presents SDR sRGB
// void nvnWindowBuilderSetColorSpace(NVNwindowBuilder *, NVNcolorSpace), NVNcolorSpace ...GetColorSpace(...): 0, sRGB
NVN_API(nvnWindowBuilderSetColorSpace) { NVN_LOG("WindowBuilderSetColorSpace %d", (int)arg_x(c, 1)); }
NVN_API(nvnWindowBuilderGetColorSpace) { ret_x(c, 0); }
// void ...Set{Hdr}Display/ContentMetadata(obj, const metadata *): kept by no one
NVN_API(nvnWindowBuilderSetHdrDisplayMetadata) { (void)c; }
NVN_API(nvnWindowBuilderSetHdrContentMetadata) { (void)c; }
NVN_API(nvnWindowSetHdrDisplayMetadata) { (void)c; }
NVN_API(nvnWindowSetHdrContentMetadata) { (void)c; }

// void nvnCommandBufferSetComputeOverlapMode(NVNcommandBuffer *cmd, uint32_t mode)
// NVN 2 changes compute/graphics scheduling, not shader or resource state (docs/nvn2-command-modes.md).
// Our dispatch and graphics-pass boundaries already insert full barriers on one queue, so both scheduling modes
// retain that conservative ordering. Allowing overlap does not require the host to execute work concurrently.
NVN_API(nvnCommandBufferSetComputeOverlapMode) { (void)c; }

// ---- Command buffer calls new in NVN 2. Until the Vulkan back end learns them (ray tracing, DLSS,
// variable-rate shading, device command buffers), they are accepted and
// recorded nowhere, and the first call of each is logged, so a run lists what the back end still has to do. None of
// them returns a value.
#define NVN2_NOT_RECORDED(n)                                                                                         \
    NVN_API(n) {                                                                                                     \
        static volatile int32_t logged;                                                                              \
        (void)c;                                                                                                     \
        if (!__atomic_exchange_n(&logged, 1, __ATOMIC_RELAXED)) rt_log("nvn2: " #n " accepted, not recorded yet");   \
    }
// A mode call whose values up to `ok` are handled by doing nothing, with the reason in docs/nvn2-command-modes.md; a
// larger value is logged once with its number, so a scene that needs more than the host gives shows up in the log.
#define NVN2_MODE_HANDLED(n, kind, ok)                                                                                \
    NVN_API(n) {                                                                                                    \
        static volatile int32_t logged;                                                                             \
        uint32_t mode = (uint32_t)arg_x(c, 1);                                                                      \
        nvn_mode_trace(kind, arg_x(c, 0), 0, mode, 0);                                                              \
        if (mode > (ok) && !__atomic_exchange_n(&logged, 1, __ATOMIC_RELAXED))                                      \
            rt_log("nvn2: " #n " mode %u is not supported (handled: 0..%u); accepted, not recorded", mode, (unsigned)(ok)); \
    }
// Recording mode: 0 and 1 are what the tutorial and cave call. 1 selects the SDK's compute synchronization path,
// which the host's barriers around dispatches and passes already cover. 2 (copy fence) to 4 (packing) are not.
NVN2_MODE_HANDLED(nvnCommandBufferSetRecordingMode, NVN_MODE_RECORDING, 1)
NVN2_NOT_RECORDED(nvnCommandBufferBeginDeviceCommands)
NVN2_NOT_RECORDED(nvnCommandBufferEndDeviceCommands)
NVN2_NOT_RECORDED(nvnCommandBufferSubmitDeviceCommands)
// Ray tracing: NVN 2 has no query a game asks whether rays are traced (no device-info item is known to say so), so a
// game that builds acceleration structures and dispatches rays gets no rays traced: its ray-traced result stays as
// it was (Nintendo Switch 2 Welcome Tour's Balloon Hunt is the only title known to dispatch rays; Donkey Kong Bananza
// only looks the procs up). A Vulkan implementation (VK_KHR_ray_tracing_pipeline, NVN 2's ray-tracing shader modules
// translated) is not done.
NVN2_NOT_RECORDED(nvnCommandBufferBindAccelerationStructure)
NVN2_NOT_RECORDED(nvnCommandBufferBindAccelerationStructures)
NVN2_NOT_RECORDED(nvnCommandBufferBindAccelerationStructuresDeferred)
NVN2_NOT_RECORDED(nvnCommandBufferBuildAccelerationStructures)
NVN2_NOT_RECORDED(nvnCommandBufferCompactAccelerationStructure)
NVN2_NOT_RECORDED(nvnCommandBufferCopyAccelerationStructure)
NVN2_NOT_RECORDED(nvnCommandBufferRelocateAccelerationStructure)
NVN2_NOT_RECORDED(nvnCommandBufferDispatchRays)
NVN2_NOT_RECORDED(nvnCommandBufferDispatchRaysIndirect)
NVN2_NOT_RECORDED(nvnCommandBufferBindDeviceMessageBuffer)
NVN2_NOT_RECORDED(nvnCommandBufferBindDeviceMessageBufferDeferred)
NVN2_NOT_RECORDED(nvnCommandBufferResetDeviceMessageBuffer)
NVN2_NOT_RECORDED(nvnCommandBufferResetDeviceMessageBufferDeferred)
// Variable-rate shading: BindShadingRateImage(cmd, const NVNtextureView *, const NVNtexture *), SetShadingRatePaletteMode(
// cmd, int), ShadingRateImagePalette(cmd, int first, int n, const void *entries) (nxnative's argument lists). Every
// fragment shaded at full rate is always a valid picture (only GPU time is lost), and the palette entries' layout, which
// maps the image's texels to rates, is not known, so VK_KHR_fragment_shading_rate is not used: the calls are counted,
// and logged at the 1st, 1,000th and 1,000,000th (Mario Kart World binds them every frame).
#define NVN2_VRS_IGNORED(n)                                                                                          \
    NVN_API(n) {                                                                                                     \
        static volatile uint64_t calls;                                                                              \
        (void)c;                                                                                                     \
        uint64_t k = __atomic_add_fetch(&calls, 1, __ATOMIC_RELAXED);                                                \
        if (k == 1 || k == 1000 || k == 1000000)                                                                     \
            rt_log("nvn2: " #n " ignored (full-rate shading), %llu calls", (unsigned long long)k);                    \
    }
NVN2_VRS_IGNORED(nvnCommandBufferBindShadingRateImage)
NVN2_VRS_IGNORED(nvnCommandBufferSetShadingRatePaletteMode)
NVN2_VRS_IGNORED(nvnCommandBufferShadingRateImagePalette)
NVN2_NOT_RECORDED(nvnCommandBufferComputeDirtyTileMap)
// The DrawMeshTasks* calls are recorded in nvn_api_cmd.c (OP_DRAW_MESH).
NVN2_NOT_RECORDED(nvnCommandBufferEnableExclusiveScissor)
NVN2_NOT_RECORDED(nvnCommandBufferSetExclusiveScissor)
NVN2_NOT_RECORDED(nvnCommandBufferSetExclusiveScissors)
NVN2_NOT_RECORDED(nvnCommandBufferInsertDebugMarkerCompute)
NVN2_NOT_RECORDED(nvnCommandBufferInsertDebugMarkerGraphics)
NVN2_NOT_RECORDED(nvnCommandBufferPushDebugGroupCompute)
NVN2_NOT_RECORDED(nvnCommandBufferPushDebugGroupGraphics)
NVN2_NOT_RECORDED(nvnCommandBufferPopDebugGroupCompute)
NVN2_NOT_RECORDED(nvnCommandBufferPopDebugGroupGraphics)
// nvnCommandBufferPush{Graphics,Compute}Constants and their Deferred forms are recorded in nvn_api_cmd.c (OP_PUSH_CONST).
// nvnCommandBufferSet{Compute,Copy}Enable[Conditional] are recorded in nvn_api_cmd.c (OP_WORK_ENABLE).
NVN2_NOT_RECORDED(nvnCommandBufferSetConservativeRasterMode)
// Geometry processing mode 0 is the traditional vertex pipeline (every capture so far called it with 0), 1 the mesh
// pipeline: the draws themselves say which one they take (DrawMeshTasks* the bound task and mesh stages, the others
// the vertex stages), so both are handled by doing nothing.
NVN2_MODE_HANDLED(nvnCommandBufferSetGeometryProcessingMode, NVN_MODE_GEOMETRY, 1)
NVN2_NOT_RECORDED(nvnCommandBufferSetRepresentativeFragmentTest)

// ---- DLSS. The host has no DLSS network: the API keeps what the game sets (dlss_*_t in nvn_obj.h, packed in the
// memory the game gives each object), and an evaluation (nvnCommandBufferEvaluateDlss, nvn_api_cmd.c) goes to the back
// end's upscaler (gfx_upscale.h): a filtered resample of the input colour onto the output by default. The calls follow
// nxnative's (dm/gfx/nvn/hle_nvn.c, "NVN2's DLSS"), which Fire Emblem Fortune's Weave, Star Fox, Xenoblade Chronicles 2
// and Fast Fusion run with. A few getters' argument lists are not known; those answer 0 and are logged once.
#define NVN2_DLSS_UNKNOWN(n)                                                                                         \
    NVN_API(n) {                                                                                                     \
        static volatile int32_t logged;                                                                              \
        if (!__atomic_exchange_n(&logged, 1, __ATOMIC_RELAXED)) rt_log("nvn2: DLSS call " #n " (arguments not known): 0"); \
        ret_x(c, 0);                                                                                                 \
    }
static dlss_builder_t *dlss_b(const Cpu *c) { return (dlss_builder_t *)arg_p(c, 0); }
static dlss_params_t *dlss_p(const Cpu *c) { return (dlss_params_t *)arg_p(c, 0); }
// The output is this many times the input, by the builder's method (nxnative, from Fire Emblem's choice: an output of
// twice the input and under is method 0, three times 1, the same size 2)
static int dlss_factor(int method) { return method == 1 ? 3 : method == 2 ? 1 : 2; }
static int ceil_div(int v, int d) { return (v + d - 1) / d; }
// void nvnDlssNetworkBuilderSetDefaults(NVNdlssNetworkBuilder *b), SetDevice(b, NVNdevice *), SetOutputResolution(b,
// int w, int h), SetMethod(b, int), SetPreset(b, int), SetFlags(b, int), SetMaxEvaluationEntries(b, int),
// SetTextureIDs(b, const NVNtexturePool *, const int *ids, int n): the network's own textures, which the host has no
// use for (the pool is kept for its getter), SetStorage(b, void *, size_t)
NVN_API(nvnDlssNetworkBuilderSetDefaults) { memset(dlss_b(c), 0, sizeof(dlss_builder_t)); }
NVN_API(nvnDlssNetworkBuilderSetDevice) { dlss_b(c)->dev = arg_p(c, 1); }
NVN_API(nvnDlssNetworkBuilderSetOutputResolution) { dlss_b(c)->w = (int)arg_x(c, 1), dlss_b(c)->h = (int)arg_x(c, 2); }
NVN_API(nvnDlssNetworkBuilderSetMethod) { dlss_b(c)->method = (int)arg_x(c, 1); }
NVN_API(nvnDlssNetworkBuilderSetPreset) { dlss_b(c)->preset = (int)arg_x(c, 1); }
NVN_API(nvnDlssNetworkBuilderSetFlags) { dlss_b(c)->flags = (uint32_t)arg_x(c, 1); }
NVN_API(nvnDlssNetworkBuilderSetMaxEvaluationEntries) { dlss_b(c)->max_entries = (int)arg_x(c, 1); }
NVN_API(nvnDlssNetworkBuilderSetTextureIDs) { dlss_b(c)->tex_pool = arg_p(c, 1); }
NVN_API(nvnDlssNetworkBuilderSetStorage) { dlss_b(c)->storage = arg_p(c, 1), dlss_b(c)->storage_size = arg_x(c, 2); }
NVN_API(nvnDlssNetworkBuilderGetDevice) { ret_x(c, (uint64_t)(uintptr_t)dlss_b(c)->dev); }
NVN_API(nvnDlssNetworkBuilderGetFlags) { ret_x(c, dlss_b(c)->flags); }
NVN_API(nvnDlssNetworkBuilderGetMaxEvaluationEntries) { ret_x(c, (uint64_t)(int64_t)dlss_b(c)->max_entries); }
NVN_API(nvnDlssNetworkBuilderGetMethod) { ret_x(c, (uint64_t)(int64_t)dlss_b(c)->method); }
NVN_API(nvnDlssNetworkBuilderGetPreset) { ret_x(c, (uint64_t)(int64_t)dlss_b(c)->preset); }
NVN_API(nvnDlssNetworkBuilderGetTexturePool) { ret_x(c, (uint64_t)(uintptr_t)dlss_b(c)->tex_pool); }
// size_t nvnDlssNetworkBuilderGetStorageSize(const NVNdlssNetworkBuilder *b): the host keeps nothing there; a page, for
// a game that allocates what it is told (nxnative's answer)
NVN_API(nvnDlssNetworkBuilderGetStorageSize) { ret_x(c, 0x1000); }
// NVNboolean nvnDlssNetworkBuilderGetOptimalSettings(const NVNdlssNetworkBuilder *b, int *w, int *h, int *min_w,
// int *min_h, int *max_w, int *max_h, float *sharpness): the optimal input size, then the smallest and the largest
// input the network takes (not NGX's order: Xenoblade Chronicles 2 checks min <= input <= max before it evaluates, and
// answering one size made it skip DLSS and show black frames in nxnative). With DLSS (gfx_upscale_sizes) its own
// sizes for the method; else the host's range: a third of the output (ultra performance) up to the output (DLAA),
// which the filtered copy takes at any scale.
NVN_API(nvnDlssNetworkBuilderGetOptimalSettings) {
    const dlss_builder_t *b = dlss_b(c);
    int f = dlss_factor(b->method);
    int *o[6] = {arg_p(c, 1), arg_p(c, 2), arg_p(c, 3), arg_p(c, 4), arg_p(c, 5), arg_p(c, 6)};
    int v[6] = {ceil_div(b->w, f), ceil_div(b->h, f), ceil_div(b->w, 3), ceil_div(b->h, 3), b->w, b->h};
    uint32_t d[6];
    if (gfx_upscale_sizes && b->w > 0 && b->h > 0 && gfx_upscale_sizes(b->method, (uint32_t)b->w, (uint32_t)b->h, d))
        for (int i = 0; i < 6; i++) v[i] = (int)d[i];
    for (int i = 0; i < 6; i++)
        if (o[i]) *o[i] = v[i];
    float *sharp = arg_p(c, 7);
    if (sharp) *sharp = 0;
    ret_x(c, 1);
}
// The pair getters' and the memory getters' argument lists are not known (no game seen calls them)
NVN2_DLSS_UNKNOWN(nvnDlssNetworkBuilderGetOutputResolution)
NVN2_DLSS_UNKNOWN(nvnDlssNetworkBuilderGetTextureIDs)
NVN2_DLSS_UNKNOWN(nvnDlssNetworkBuilderGetMemory)
NVN2_DLSS_UNKNOWN(nvnDlssNetworkBuilderGetMemorySize)
// NVNboolean nvnDlssNetworkInitialize(NVNdlssNetwork *n, const NVNdlssNetworkBuilder *b): what it was built with and a
// serial of its own (a network made again in the same memory is another network: a history of its own)
NVN_API(nvnDlssNetworkInitialize) {
    dlss_net_t *n = arg_p(c, 0);
    const dlss_builder_t *b = arg_p(c, 1);
    n->b = *b, n->serial = nvn_new_serial();
    rt_log("nvn2: DLSS network %dx%d, method %d (input 1/%d), preset %d, flags %#x: %s stands in", b->w, b->h, b->method,
           dlss_factor(b->method), b->preset, b->flags, gfx_upscaler_name());
    ret_x(c, 1);
}
NVN_API(nvnDlssNetworkFinalize) { (void)c; }
// NVNboolean nvnDlssNetworkResize(NVNdlssNetwork *n, int w, int h): Star Fox calls it once with the size of its 3D
// targets; each evaluation brings its own input size, and the output is the output texture's
NVN_API(nvnDlssNetworkResize) {
    static int once;
    if (!once++) rt_log("nvn2: DLSS network resized to %dx%d (each evaluation's own sizes are used)", (int)arg_x(c, 1), (int)arg_x(c, 2));
    ret_x(c, 1);
}
// void nvnDlssParametersSetDefaults(NVNdlssParameters *p), the texture setters (p, const NVNtexture *, const
// NVNtextureView *: a view is not kept, the whole texture is used), Set*SubrectangleBase(p, int x, int y),
// SetInputSubrectangleSize(p, int w, int h), SetMotionVectorScale / SetJitterOffset(p, float x, float y),
// SetPreExposure(p, float), SetHistoryReset(p, NVNboolean), SetEvaluationIndex(p, int)
NVN_API(nvnDlssParametersSetDefaults) {
    dlss_params_t *p = dlss_p(c);
    memset(p, 0, sizeof *p);
    p->pre_exposure = 1, p->mv[0] = p->mv[1] = 1;
}
static void dlss_tex(const Cpu *c, int k) {
    dlss_p(c)->tex[k] = arg_p(c, 1);
    if (arg_p(c, 2)) {
        static int once;
        if (!once++) rt_log("nvn2: a DLSS texture given with a view: the whole texture is used");
    }
}
NVN_API(nvnDlssParametersSetInputColor) { dlss_tex(c, DLSS_COLOR); }
NVN_API(nvnDlssParametersSetDepth) { dlss_tex(c, DLSS_DEPTH); }
NVN_API(nvnDlssParametersSetMotionVectors) { dlss_tex(c, DLSS_MOTION); }
NVN_API(nvnDlssParametersSetOutputColor) { dlss_tex(c, DLSS_OUTPUT); }
NVN_API(nvnDlssParametersSetBiasCurrentColorMask) { dlss_tex(c, DLSS_BIAS); }
NVN_API(nvnDlssParametersSetExposureTexture) { dlss_tex(c, DLSS_EXPOSURE); }
static void dlss_base(const Cpu *c, int k) { dlss_p(c)->base[k][0] = (int)arg_x(c, 1), dlss_p(c)->base[k][1] = (int)arg_x(c, 2); }
NVN_API(nvnDlssParametersSetInputColorSubrectangleBase) { dlss_base(c, DLSS_COLOR); }
NVN_API(nvnDlssParametersSetDepthSubrectangleBase) { dlss_base(c, DLSS_DEPTH); }
NVN_API(nvnDlssParametersSetMotionVectorSubrectangleBase) { dlss_base(c, DLSS_MOTION); }
NVN_API(nvnDlssParametersSetOutputSubrectangleBase) { dlss_base(c, DLSS_OUTPUT); }
NVN_API(nvnDlssParametersSetBiasCurrentColorSubrectangleBase) { dlss_base(c, DLSS_BIAS); }
NVN_API(nvnDlssParametersSetInputSubrectangleSize) { dlss_p(c)->iw = (int)arg_x(c, 1), dlss_p(c)->ih = (int)arg_x(c, 2); }
NVN_API(nvnDlssParametersSetMotionVectorScale) { dlss_p(c)->mv[0] = arg_s(c, 0), dlss_p(c)->mv[1] = arg_s(c, 1); }
NVN_API(nvnDlssParametersSetJitterOffset) { dlss_p(c)->jitter[0] = arg_s(c, 0), dlss_p(c)->jitter[1] = arg_s(c, 1); }
NVN_API(nvnDlssParametersSetPreExposure) { dlss_p(c)->pre_exposure = arg_s(c, 0); }
NVN_API(nvnDlssParametersSetHistoryReset) { dlss_p(c)->reset = (uint32_t)arg_x(c, 1) & 0xff; }   // (an NVNboolean)
NVN_API(nvnDlssParametersSetEvaluationIndex) { (void)c; }   // (the network's frames in flight: the host runs them in order)
NVN_API(nvnDlssParametersGetHistoryReset) { ret_x(c, dlss_p(c)->reset); }
NVN_API(nvnDlssParametersGetPreExposure) { ret_s(c, dlss_p(c)->pre_exposure); }
NVN_API(nvnDlssParametersGetEvaluationIndex) { ret_x(c, 0); }
// The debug overlays draw nothing here
NVN_API(nvnDlssParametersSetOverlayDebugLayer) { (void)c; }
NVN_API(nvnDlssParametersSetOverlayFullScreen) { (void)c; }
NVN_API(nvnDlssParametersSetOverlayJitterDebug) { (void)c; }
NVN_API(nvnDlssParametersSetOverlayShowNans) { (void)c; }
NVN2_DLSS_UNKNOWN(nvnDlssParametersGetBiasCurrentColorSubrectangleBase)
NVN2_DLSS_UNKNOWN(nvnDlssParametersGetDepthSubrectangleBase)
NVN2_DLSS_UNKNOWN(nvnDlssParametersGetInputColorSubrectangleBase)
NVN2_DLSS_UNKNOWN(nvnDlssParametersGetInputSubrectangleSize)
NVN2_DLSS_UNKNOWN(nvnDlssParametersGetJitterOffset)
NVN2_DLSS_UNKNOWN(nvnDlssParametersGetMotionVectorScale)
NVN2_DLSS_UNKNOWN(nvnDlssParametersGetMotionVectorSubrectangleBase)
NVN2_DLSS_UNKNOWN(nvnDlssParametersGetOutputSubrectangleBase)

// ---- Getters of builders and descriptor pools (NVN 1 has them too; Switch 2 games call them, NVN 2's front ends of
// Orbitals and MKW answered them, orbitals-cradle runtime/gfx/nvn/api). Each reads back what its setter stored.
// int nvnTexturePoolGetSize / nvnSamplerPoolGetSize(const NVN*Pool *), NVNmemoryPool *...GetMemoryPool, ptrdiff_t
// ...GetMemoryOffset
NVN_API(nvnTexturePoolGetSize) { ret_x(c, (uint64_t)(int64_t)((const dpool_t *)arg_p(c, 0))->n); }
NVN_API(nvnTexturePoolGetMemoryPool) { ret_x(c, (uint64_t)(uintptr_t)((const dpool_t *)arg_p(c, 0))->pool); }
NVN_API(nvnTexturePoolGetMemoryOffset) { ret_x(c, (uint64_t)((const dpool_t *)arg_p(c, 0))->off); }
NVN_API(nvnSamplerPoolGetSize) { ret_x(c, (uint64_t)(int64_t)((const dpool_t *)arg_p(c, 0))->n); }
NVN_API(nvnSamplerPoolGetMemoryPool) { ret_x(c, (uint64_t)(uintptr_t)((const dpool_t *)arg_p(c, 0))->pool); }
NVN_API(nvnSamplerPoolGetMemoryOffset) { ret_x(c, (uint64_t)((const dpool_t *)arg_p(c, 0))->off); }
// NVNbufferBuilder: device, memory pool, offset, size
NVN_API(nvnBufferBuilderGetDevice) { ret_x(c, (uint64_t)(uintptr_t)((const buf_builder_t *)arg_p(c, 0))->dev); }
NVN_API(nvnBufferBuilderGetMemoryPool) { ret_x(c, (uint64_t)(uintptr_t)((const buf_builder_t *)arg_p(c, 0))->pool); }
NVN_API(nvnBufferBuilderGetMemoryOffset) { ret_x(c, (uint64_t)((const buf_builder_t *)arg_p(c, 0))->off); }
NVN_API(nvnBufferBuilderGetSize) { ret_x(c, ((const buf_builder_t *)arg_p(c, 0))->size); }
// NVNmemoryPoolBuilder: device, memory, size, flags
NVN_API(nvnMemoryPoolBuilderGetDevice) { ret_x(c, (uint64_t)(uintptr_t)((const pool_builder_t *)arg_p(c, 0))->dev); }
NVN_API(nvnMemoryPoolBuilderGetMemory) { ret_x(c, (uint64_t)(uintptr_t)((const pool_builder_t *)arg_p(c, 0))->mem); }
NVN_API(nvnMemoryPoolBuilderGetSize) { ret_x(c, ((const pool_builder_t *)arg_p(c, 0))->size); }
NVN_API(nvnMemoryPoolBuilderGetFlags) { ret_x(c, ((const pool_builder_t *)arg_p(c, 0))->flags); }
// NVNqueueBuilder: device, flags, the memory sizes, the flush threshold, the queue memory
NVN_API(nvnQueueBuilderGetDevice) { ret_x(c, (uint64_t)(uintptr_t)((const queue_builder_t *)arg_p(c, 0))->dev); }
NVN_API(nvnQueueBuilderGetFlags) { ret_x(c, ((const queue_builder_t *)arg_p(c, 0))->flags); }
NVN_API(nvnQueueBuilderGetCommandMemorySize) { ret_x(c, ((const queue_builder_t *)arg_p(c, 0))->cmd_sz); }
NVN_API(nvnQueueBuilderGetComputeMemorySize) { ret_x(c, ((const queue_builder_t *)arg_p(c, 0))->comp_sz); }
NVN_API(nvnQueueBuilderGetControlMemorySize) { ret_x(c, ((const queue_builder_t *)arg_p(c, 0))->ctl_sz); }
NVN_API(nvnQueueBuilderGetCommandFlushThreshold) { ret_x(c, ((const queue_builder_t *)arg_p(c, 0))->flush); }
NVN_API(nvnQueueBuilderGetMemory) { ret_x(c, (uint64_t)(uintptr_t)((const queue_builder_t *)arg_p(c, 0))->mem); }
NVN_API(nvnQueueBuilderGetMemorySize) { ret_x(c, ((const queue_builder_t *)arg_p(c, 0))->mem_sz); }
// NVNeventBuilder: memory pool and offset; NVNdeviceBuilder: flags
NVN_API(nvnEventBuilderGetMemoryPool) { ret_x(c, (uint64_t)(uintptr_t)((const ev_builder_t *)arg_p(c, 0))->pool); }
NVN_API(nvnEventBuilderGetMemoryOffset) { ret_x(c, (uint64_t)((const ev_builder_t *)arg_p(c, 0))->off); }
NVN_API(nvnDeviceBuilderGetFlags) { ret_x(c, ((const dev_builder_t *)arg_p(c, 0))->flags); }

// ---- Scheduling hints of NVN 2 command buffers: the workload priority of graphics and compute and the resource
// occupancy share the GPU between queues; one host queue runs everything in order, so there is nothing to share.
NVN_API(nvnCommandBufferSetGraphicsWorkloadPriority) { (void)c; }
NVN_API(nvnCommandBufferSetComputeWorkloadPriority) { (void)c; }
NVN_API(nvnCommandBufferSetResourceOccupancy) { (void)c; }

// void nvnTexturePoolRegisterImage(const NVNtexturePool *tp, int id, const NVNtexture *t, const NVNtextureView *v): an
// image handle is the texture pool index (nvnDeviceGetImageHandle returns the id), so an image descriptor is the
// texture descriptor at that index, as orbitals-cradle runtime/gfx/nvn/procs/nvn2.c registers it
NVN_API(nvnTexturePoolRegisterImage) {
    dpool_ref pool;
    if (!nvn_dpool_snapshot(arg_p(c, 0), 1u << 20, &pool)) rt_fatal("nvn: invalid texture descriptor pool");
    gfx_backend()->texture_register(&pool, (int)arg_x(c, 1), arg_p(c, 2), arg_p(c, 3));
}
