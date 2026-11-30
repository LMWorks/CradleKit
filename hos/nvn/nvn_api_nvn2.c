// SPDX-License-Identifier: GPL-3.0-or-later
// From DKB Recomp runtime/nvn_api_nvn2.c @ 465a0f1.
// NVN 2 procs beyond NVN 1's (nvn_procs_nvn2.inc), which Donkey Kong Bananza asked for. Only the calls whose effect
// the host can honour without knowing a new NVN 2 structure layout are here; the rest stop with their name
// (nvn_procs.c) until a call shows what they need.
#include <stdint.h>
#include <string.h>

#include "gfx.h"
#include "host.h"
#include "nvn_api.h"
#include "nvn_mode_trace.h"
#include "nvn_obj.h"

// ---- Queues. The host has one queue model: a queue's primary queue and its ray-tracing memory change nothing.
// void nvnQueueBuilderSetPrimaryQueue(NVNqueueBuilder *b, NVNqueue *primary)
NVN_API(nvnQueueBuilderSetPrimaryQueue) { NVN_LOG("QueueBuilderSetPrimaryQueue %p", arg_p(c, 1)); }
// void nvnQueueBuilderSetRayTracingMemorySize(NVNqueueBuilder *b, size_t n)
NVN_API(nvnQueueBuilderSetRayTracingMemorySize) { (void)c; }
// size_t nvnQueueBuilderGetRayTracingMemorySize(const NVNqueueBuilder *b)
NVN_API(nvnQueueBuilderGetRayTracingMemorySize) { ret_x(c, 0); }
// size_t nvnQueueGetTotalRayTracingMemoryUsed(const NVNqueue *q)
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

// ---- Command buffer calls new in NVN 2. Until the Vulkan back end learns them (mesh shaders, ray tracing, DLSS,
// variable-rate shading, conditional enables, device command buffers), they are accepted and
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
NVN2_NOT_RECORDED(nvnCommandBufferBindShadingRateImage)
NVN2_NOT_RECORDED(nvnCommandBufferSetShadingRatePaletteMode)
NVN2_NOT_RECORDED(nvnCommandBufferShadingRateImagePalette)
NVN2_NOT_RECORDED(nvnCommandBufferComputeDirtyTileMap)
NVN2_NOT_RECORDED(nvnCommandBufferDrawMeshTasks)
NVN2_NOT_RECORDED(nvnCommandBufferDrawMeshTasks3D)
NVN2_NOT_RECORDED(nvnCommandBufferDrawMeshTasks3DIndirect)
NVN2_NOT_RECORDED(nvnCommandBufferDrawMeshTasksIndirect)
NVN2_NOT_RECORDED(nvnCommandBufferMultiDrawMeshTasks3DIndirect)
NVN2_NOT_RECORDED(nvnCommandBufferMultiDrawMeshTasks3DIndirectCount)
NVN2_NOT_RECORDED(nvnCommandBufferMultiDrawMeshTasksIndirect)
NVN2_NOT_RECORDED(nvnCommandBufferMultiDrawMeshTasksIndirectCount)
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
NVN2_NOT_RECORDED(nvnCommandBufferSetComputeEnable)
NVN2_NOT_RECORDED(nvnCommandBufferSetComputeEnableConditional)
NVN2_NOT_RECORDED(nvnCommandBufferSetCopyEnable)
NVN2_NOT_RECORDED(nvnCommandBufferSetCopyEnableConditional)
NVN2_NOT_RECORDED(nvnCommandBufferSetConservativeRasterMode)
// Geometry processing mode 0 is the traditional vertex pipeline, the only one the replay builds (every capture so far
// called it with 0). A nonzero value selects the mesh pipeline, which has no Vulkan counterpart here yet.
NVN2_MODE_HANDLED(nvnCommandBufferSetGeometryProcessingMode, NVN_MODE_GEOMETRY, 0)
NVN2_NOT_RECORDED(nvnCommandBufferSetRepresentativeFragmentTest)

// DLSS entry points. The back end has no upscaler, so each call is accepted and answers 0 (void, or false from
// nvnDlssNetworkInitialize, so a game that checks falls back to its own path); the first call of each is logged to
// show whether the game uses DLSS at all. Keep the list in step with the nvnDlss rows of nvn_procs_nvn2.inc: a row
// missing here stops the run with "not implemented".
#define NVN2_DLSS(n)                                                                                                 \
    NVN_API(n) {                                                                                                     \
        static volatile int32_t logged;                                                                              \
        if (!__atomic_exchange_n(&logged, 1, __ATOMIC_RELAXED)) rt_log("nvn2: DLSS call " #n " (accepted, not recorded)"); \
        ret_x(c, 0);                                                                                                 \
    }
NVN2_DLSS(nvnCommandBufferEvaluateDlss)
NVN2_DLSS(nvnDlssNetworkBuilderGetDevice)
NVN2_DLSS(nvnDlssNetworkBuilderGetFlags)
NVN2_DLSS(nvnDlssNetworkBuilderGetMaxEvaluationEntries)
NVN2_DLSS(nvnDlssNetworkBuilderGetMemory)
NVN2_DLSS(nvnDlssNetworkBuilderGetMemorySize)
NVN2_DLSS(nvnDlssNetworkBuilderGetMethod)
NVN2_DLSS(nvnDlssNetworkBuilderGetOptimalSettings)
NVN2_DLSS(nvnDlssNetworkBuilderGetOutputResolution)
NVN2_DLSS(nvnDlssNetworkBuilderGetPreset)
NVN2_DLSS(nvnDlssNetworkBuilderGetStorageSize)
NVN2_DLSS(nvnDlssNetworkBuilderSetDefaults)
NVN2_DLSS(nvnDlssNetworkBuilderSetDevice)
NVN2_DLSS(nvnDlssNetworkBuilderSetFlags)
NVN2_DLSS(nvnDlssNetworkBuilderSetMaxEvaluationEntries)
NVN2_DLSS(nvnDlssNetworkBuilderSetMethod)
NVN2_DLSS(nvnDlssNetworkBuilderSetOutputResolution)
NVN2_DLSS(nvnDlssNetworkBuilderSetPreset)
NVN2_DLSS(nvnDlssNetworkBuilderSetStorage)
NVN2_DLSS(nvnDlssNetworkBuilderSetTextureIDs)
NVN2_DLSS(nvnDlssNetworkFinalize)
NVN2_DLSS(nvnDlssNetworkInitialize)
NVN2_DLSS(nvnDlssParametersGetBiasCurrentColorSubrectangleBase)
NVN2_DLSS(nvnDlssParametersGetDepthSubrectangleBase)
NVN2_DLSS(nvnDlssParametersGetEvaluationIndex)
NVN2_DLSS(nvnDlssParametersGetHistoryReset)
NVN2_DLSS(nvnDlssParametersGetInputColorSubrectangleBase)
NVN2_DLSS(nvnDlssParametersGetInputSubrectangleSize)
NVN2_DLSS(nvnDlssParametersGetJitterOffset)
NVN2_DLSS(nvnDlssParametersGetMotionVectorScale)
NVN2_DLSS(nvnDlssParametersGetMotionVectorSubrectangleBase)
NVN2_DLSS(nvnDlssParametersGetOutputSubrectangleBase)
NVN2_DLSS(nvnDlssParametersGetPreExposure)
NVN2_DLSS(nvnDlssParametersSetBiasCurrentColorMask)
NVN2_DLSS(nvnDlssParametersSetBiasCurrentColorSubrectangleBase)
NVN2_DLSS(nvnDlssParametersSetDefaults)
NVN2_DLSS(nvnDlssParametersSetDepth)
NVN2_DLSS(nvnDlssParametersSetDepthSubrectangleBase)
NVN2_DLSS(nvnDlssParametersSetEvaluationIndex)
NVN2_DLSS(nvnDlssParametersSetExposureTexture)
NVN2_DLSS(nvnDlssParametersSetHistoryReset)
NVN2_DLSS(nvnDlssParametersSetInputColor)
NVN2_DLSS(nvnDlssParametersSetInputColorSubrectangleBase)
NVN2_DLSS(nvnDlssParametersSetInputSubrectangleSize)
NVN2_DLSS(nvnDlssParametersSetJitterOffset)
NVN2_DLSS(nvnDlssParametersSetMotionVectorScale)
NVN2_DLSS(nvnDlssParametersSetMotionVectorSubrectangleBase)
NVN2_DLSS(nvnDlssParametersSetMotionVectors)
NVN2_DLSS(nvnDlssParametersSetOutputColor)
NVN2_DLSS(nvnDlssParametersSetOutputSubrectangleBase)
NVN2_DLSS(nvnDlssParametersSetOverlayDebugLayer)
NVN2_DLSS(nvnDlssParametersSetOverlayFullScreen)
NVN2_DLSS(nvnDlssParametersSetOverlayJitterDebug)
NVN2_DLSS(nvnDlssParametersSetOverlayShowNans)
NVN2_DLSS(nvnDlssParametersSetPreExposure)
NVN2_DLSS(nvnDlssNetworkBuilderGetTextureIDs)
NVN2_DLSS(nvnDlssNetworkBuilderGetTexturePool)
NVN2_DLSS(nvnDlssNetworkResize)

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
