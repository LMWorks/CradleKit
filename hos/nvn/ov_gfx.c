// SPDX-License-Identifier: GPL-3.0-or-later
// From DKB Recomp runtime/ov_gfx.c @ 465a0f1, adapted from MacNativeGames games/totk/runtime/frontend.m (nn::vi,
// lines 345-359) and gfx_bridge.c (nv, lines 74-86) @ b75be8cf (MIT, Copyright (c) 2026 MacNativeGames contributors).
// The graphics bring-up the system side answers:
//   nv::*                record the game's allocator callbacks and graphics work memory (guest addresses) for the NVN
//                        implementation (ov_nv_state)
//   nn::vi::*            display, layer and native window identities; the vsync event is bound here
//   nvnBootstrapLoader   the end of --boot (rt_boot_event "nvn"); otherwise the synthetic address of an NVN proc
//                        (nvn_procs.c)
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "gfx.h"
#include "host.h"
#include "nvn_api.h"
#include "ov.h"
#include "platform.h"

#define VI_R_INVALID 0xf601u   // MacNativeGames' result for a call on an unknown display or layer

static OvNvState nv;
static PlatMutex lock = PLAT_MUTEX_INIT;

const OvNvState *ov_nv_state(void) { return &nv; }

static void set_allocator(Cpu *c, OvNvAllocator *a) {
    plat_mutex_lock(&lock);
    *a = (OvNvAllocator){arg_x(c, 0), arg_x(c, 1), arg_x(c, 2), arg_x(c, 3)};
    plat_mutex_unlock(&lock);
}

// void nv::SetGraphicsAllocator(AllocateFunction, FreeFunction, ReallocateFunction, void *user)
static void ov_graphics_allocator(Cpu *c) { set_allocator(c, &nv.graphics); }
// void nv::SetGraphicsDevtoolsAllocator(AllocateFunction, FreeFunction, ReallocateFunction, void *user)
static void ov_devtools_allocator(Cpu *c) { set_allocator(c, &nv.devtools); }

// void nv::InitializeGraphics(void *memory, size_t size): a Switch game hands over a work buffer; a Switch 2 game may
// pass (0, 0) and leave the driver to its allocator callbacks. Nothing on the host reads the buffer.
static void ov_initialize_graphics(Cpu *c) {
    uint64_t mem = arg_x(c, 0), size = arg_x(c, 1);
    if (!mem != !size) rt_fatal("nv::InitializeGraphics: work memory %#llx with size %#llx", (unsigned long long)mem,
                                (unsigned long long)size);
    plat_mutex_lock(&lock);
    nv.memory = mem;
    nv.memory_size = size;
    nv.initialized = 1;
    plat_mutex_unlock(&lock);
    rt_log("nv: graphics work memory %#llx+%#llx recorded", (unsigned long long)mem, (unsigned long long)size);
}

// void nv::InitCheck(): aborts unless nv::InitializeGraphics ran, and that call is the host's (above), so the SDK's own
// flag is never set.
static void ov_init_check(Cpu *c) { (void)c; }

// ---- nn::vi: the identities are small zeroed blocks in the guest-visible kernel region, in case SDK code reads them
static int vi_ready;
static void *display, *layer, *window;

// void nn::vi::Initialize()
static void ov_vi_initialize(Cpu *c) {
    (void)c;
    plat_mutex_lock(&lock);
    if (!display) {
        display = mem_kernel_alloc(64, 16);
        layer = mem_kernel_alloc(64, 16);
        window = mem_kernel_alloc(64, 16);
    }
    vi_ready = 1;
    plat_mutex_unlock(&lock);
}

static int vi_up(void) {
    plat_mutex_lock_shared(&lock);
    int r = vi_ready;
    plat_mutex_unlock_shared(&lock);
    return r;
}

// Result nn::vi::OpenDefaultDisplay(Display **out)
static void ov_open_display(Cpu *c) {
    void **out = arg_p(c, 0);
    if (!out || !vi_up()) { ret_x(c, VI_R_INVALID); return; }
    *out = display;
    ret_x(c, 0);
}

// Result nn::vi::CreateLayer(Layer **out, Display *display)
static void ov_create_layer(Cpu *c) {
    void **out = arg_p(c, 0);
    if (!out || !vi_up() || arg_p(c, 1) != display) { ret_x(c, VI_R_INVALID); return; }
    *out = layer;
    ret_x(c, 0);
}

// Result nn::vi::GetNativeWindow(void **out, Layer *layer): a placeholder the NVN implementation recognises
static void ov_native_window(Cpu *c) {
    void **out = arg_p(c, 0);
    if (!out || !vi_up() || arg_p(c, 1) != layer) { ret_x(c, VI_R_INVALID); return; }
    *out = window;
    ret_x(c, 0);
}

// Result nn::vi::SetLayerScalingMode(Layer *, ScalingMode): the host scales the presented picture itself
static void ov_scaling_mode(Cpu *c) { ret_x(c, arg_p(c, 0) == layer ? 0 : VI_R_INVALID); }

// Result nn::vi::GetDisplayVsyncEvent(os::SystemEventType *event, Display *display): auto-clear system event
static void ov_vsync_event(Cpu *c) {
    uint64_t ev = arg_x(c, 0);
    if (!ev || !vi_up() || arg_p(c, 1) != display) { ret_x(c, VI_R_INVALID); return; }
    kern_bind_system_event(c, ev, 1);
    gfx_vsync_bind(ev);
    ret_x(c, 0);
}

// void *nvnBootstrapLoader(const char *name): the first NVN call
static void ov_nvn_bootstrap(Cpu *c) {
    const char *name = arg_p(c, 0);
    if (!name) name = "(null)";
    static int32_t first = 1;
    if (rt_config()->boot && plat_xchg32(&first, 0)) rt_boot_event("nvn", c, name);   // ends --boot; returns
                                                                                       // when --seconds goes on
    ret_x(c, nvn_proc_address(name));
}

// The NVN procs need their synthetic addresses before hostfn_seal; the loader seals at the end of the boot, so the
// registration runs at start-up.
__attribute__((constructor)) static void ov_nvn_procs_register(void) { nvn_procs_register(); }

HOST_OVERRIDE("_ZN2nv20SetGraphicsAllocatorEPFPvmmS0_EPFvS0_S0_EPFS0_S0_mS0_ES0_", ov_graphics_allocator);
HOST_OVERRIDE("_ZN2nv18InitializeGraphicsEPvm", ov_initialize_graphics);
HOST_OVERRIDE("_ZN2nv9InitCheckEv", ov_init_check);
HOST_OVERRIDE("_ZN2nv28SetGraphicsDevtoolsAllocatorEPFPvmmS0_EPFvS0_S0_EPFS0_S0_mS0_ES0_", ov_devtools_allocator);
HOST_OVERRIDE("_ZN2nn2vi10InitializeEv", ov_vi_initialize);
HOST_OVERRIDE("_ZN2nn2vi18OpenDefaultDisplayEPPNS0_7DisplayE", ov_open_display);
HOST_OVERRIDE("_ZN2nn2vi11CreateLayerEPPNS0_5LayerEPNS0_7DisplayE", ov_create_layer);
HOST_OVERRIDE("_ZN2nn2vi15GetNativeWindowEPPvPNS0_5LayerE", ov_native_window);
HOST_OVERRIDE("_ZN2nn2vi19SetLayerScalingModeEPNS0_5LayerENS0_11ScalingModeE", ov_scaling_mode);
HOST_OVERRIDE("_ZN2nn2vi20GetDisplayVsyncEventEPNS_2os15SystemEventTypeEPNS0_7DisplayE", ov_vsync_event);
HOST_OVERRIDE("nvnBootstrapLoader", ov_nvn_bootstrap);

// ---- the rest of nn::vi that Switch 2 SDKs call, from orbitals-cradle runtime/sdk/ov/ov_gfx.c (Orbitals 0.2.0;
// MKW 1.8.0 before it). Several are weak imports a game's SDK does not define (Orbitals' main binds
// SetDisplayVrrCapability, SetDisplay120HzRefreshRateCapability and SetLayerExtendedSwapInterval to nothing and calls
// them), the rest reach the vi2 layer object behind nn::vi::Layer, which the layer made above does not have. HDR
// metadata describes the next frame for the console's display pipeline, which the host's SDR swapchain does not take;
// VRR and 120 Hz: a display without them.
static void ov_vi_nothing(Cpu *c) { ret_x(c, 0); }
// Result QueryDisplayVrrSupported(bool *, const Display *) / QueryDisplayHdrStatus(bool *, HdrOutputFormat *,
// uint16_t *, const Display *): no VRR, no HDR
static void ov_vi_vrr(Cpu *c) {
    uint8_t *b = arg_p(c, 0);
    if (b) *b = 0;
    ret_x(c, 0);
}
static void ov_hdr_status(Cpu *c) {
    uint8_t *on = arg_p(c, 0);
    uint32_t *format = arg_p(c, 1);
    uint16_t *nits = arg_p(c, 2);
    if (on) *on = 0;
    if (format) *format = 0;
    if (nits) *nits = 0;
    ret_x(c, 0);
}
// Result QueryDisplayHdrPaperWhite(uint16_t *nits, const Display *): SDR reference white
static void ov_hdr_paper_white(Cpu *c) {
    uint16_t *nits = arg_p(c, 0);
    if (nits) *nits = 203;
    ret_x(c, 0);
}

// ---- frame history (Orbitals' Unreal reads it each frame and its RenderThread waits for each frame's record). What
// the console's SDK answers, measured on 2026-11-17 on a console (orbitals-cradle's notes):
//   - ListFrameHistory(NULL, 0, layer), the size query, answers 8, the history's capacity, before any frame and after.
//   - ListFrameHistory(array, n, layer) fills one 40-byte FrameInfo per frame shown, newest first, and returns how
//     many; entries past the count stay as the caller zeroed them.
//   - A FrameInfo is five u64: +0x00 = 2, +0x08 the frame number (from 1), +0x10 a tick taken when the game queued
//     the present, +0x18 and +0x20 a tick taken when it was shown, the two equal. Ticks are the guest clock.
//   - GetLatestFrameNumber counts the presents queued, which runs ahead of the history; before the first present it
//     fails with 0x1672 (module 114, vi; description 11).
// A frame counts as shown once the pacer's display time for it (nvnQueuePresentTexture's slot) has passed.
#define VI_HISTORY_MAX 8
#define VI_R_NO_FRAME 0x1672u
typedef struct { uint64_t frame, queued_ticks, shown_ticks, shown_ns; } ViFrame;
static ViFrame hist[VI_HISTORY_MAX];   // ring, by frame number
static uint64_t presents_queued;

// nvnQueuePresentTexture: the present is queued now and shown at display_ns (kern_now_ns clock)
void vi_history_present(uint64_t display_ns) {
    uint64_t now = rt_ticks(), now_ns = kern_now_ns();
    uint64_t shown = now + (display_ns > now_ns ? rt_ns_to_ticks(display_ns - now_ns) : 0);
    plat_mutex_lock(&lock);
    uint64_t f = ++presents_queued;
    hist[f % VI_HISTORY_MAX] = (ViFrame){f, now, shown, display_ns};
    plat_mutex_unlock(&lock);
}

// Result GetLatestFrameNumber(uint64_t *out, const Layer *): the presents queued so far
static void ov_latest_frame(Cpu *c) {
    uint64_t *out = arg_p(c, 0);
    plat_mutex_lock(&lock);
    uint64_t queued = presents_queued;
    plat_mutex_unlock(&lock);
    if (out && queued) *out = queued;
    ret_x(c, !out ? 1 : queued ? 0 : VI_R_NO_FRAME);
}

// int ListFrameHistory(FrameInfo *out, int count, const Layer *): the size query answers the capacity; with an array,
// the frames shown, newest first, as many as fit.
static void ov_frame_history(Cpu *c) {
    uint64_t *e = arg_p(c, 0);
    int count = (int)arg_x(c, 1);
    if (!e && count == 0) { ret_x(c, VI_HISTORY_MAX); return; }
    uint64_t n = 0, now = kern_now_ns();
    if (e && count > 0) {
        plat_mutex_lock(&lock);
        uint64_t f = presents_queued;
        while (f >= 1 && hist[f % VI_HISTORY_MAX].frame == f && hist[f % VI_HISTORY_MAX].shown_ns > now) f--;   // not yet shown
        for (; f >= 1 && n < VI_HISTORY_MAX && n < (uint64_t)count; f--) {
            const ViFrame *h = &hist[f % VI_HISTORY_MAX];
            if (h->frame != f) break;   // older than the ring holds
            uint64_t *o = e + n * 5;
            o[0] = 2, o[1] = f, o[2] = h->queued_ticks, o[3] = o[4] = h->shown_ticks;
            n++;
        }
        plat_mutex_unlock(&lock);
    }
    ret_x(c, n);
}

HOST_OVERRIDE("_ZN2nn2vi8FinalizeEv", ov_vi_nothing);
HOST_OVERRIDE("_ZN2nn2vi24QueryDisplayVrrSupportedEPbPKNS0_7DisplayE", ov_vi_vrr);
HOST_OVERRIDE("_ZN2nn2vi23SetDisplayVrrCapabilityEPNS0_7DisplayEb", ov_vi_nothing);
HOST_OVERRIDE("_ZN2nn2vi36SetDisplay120HzRefreshRateCapabilityEPNS0_7DisplayEb", ov_vi_nothing);
HOST_OVERRIDE("_ZN2nn2vi28SetLayerExtendedSwapIntervalEPNS0_5LayerEii", ov_vi_nothing);
HOST_OVERRIDE("_ZN2nn2vi30ClearLayerExtendedSwapIntervalEPNS0_5LayerE", ov_vi_nothing);
HOST_OVERRIDE("_ZN2nn2vi21QueryDisplayHdrStatusEPbPNS0_15HdrOutputFormatEPtPKNS0_7DisplayE", ov_hdr_status);
HOST_OVERRIDE("_ZN2nn2vi25QueryDisplayHdrPaperWhiteEPtPKNS0_7DisplayE", ov_hdr_paper_white);
HOST_OVERRIDE("_ZN2nn2vi52SetLayerNextHdrStandardContentLuminanceRangeMetadataEPNS0_5LayerEtt", ov_vi_nothing);
HOST_OVERRIDE("_ZN2nn2vi52SetLayerNextHdrExtendedContentLuminanceRangeMetadataEPNS0_5LayerEtt", ov_vi_nothing);
HOST_OVERRIDE("_ZN2nn2vi35SetLayerNextHdrContentGamutMetadataEPNS0_5LayerENS0_15HdrContentGamutE", ov_vi_nothing);
HOST_OVERRIDE("_ZN2nn2vi39SetLayerNextHdrAdjustableBezierMetadataEPNS0_5LayerEfff", ov_vi_nothing);
HOST_OVERRIDE("_ZN2nn2vi39SetLayerNextHdrToSdrToneMappingMetadataEPNS0_5LayerENS0_14HdrToneMappingE", ov_vi_nothing);
HOST_OVERRIDE("_ZN2nn2vi20GetLatestFrameNumberEPmPKNS0_5LayerE", ov_latest_frame);
HOST_OVERRIDE("_ZN2nn2vi16ListFrameHistoryEPNS0_9FrameInfoEiPKNS0_5LayerE", ov_frame_history);
