// SPDX-License-Identifier: GPL-3.0-or-later
// The upscalers that stand in for NVN 2's DLSS (nvnCommandBufferEvaluateDlss, OP_DLSS): one evaluation's inputs as
// graphics-core images, and an interface a real temporal upscaler (DLSS through Streamline / NGX, FSR) can be added
// behind later. The one there is now (gfx_upscale.c) resamples the input colour onto the output with a filtered copy.
// The graphics core's back end (gfx_core.c) records an evaluation through gfx_upscale_record into its batch.
#pragma once
#include <stdint.h>

#include "cradlegfx/core.h"
#include "nvn_api.h"

typedef struct GfxUpscaleFrame {
    CgImage img[DLSS_TEXTURES];   // by DLSS_COLOR, DLSS_DEPTH, ... (nvn_obj.h)
    CgView view[DLSS_TEXTURES];   // (whole textures: NVN's views are not kept)
    uint8_t has[DLSS_TEXTURES];
    CgRegion in;                  // the input colour's rectangle (x, y, w, h; z 0, d 1)
    CgRegion out;                 // the output's
    int32_t base[DLSS_TEXTURES][2];   // each texture's rectangle origin (depth, motion vectors: the input's size)
    float jitter[2];              // the input's sub-pixel offset, in input pixels
    float mv_scale[2], pre_exposure;
    int reset;                    // no usable history
    int method, preset;           // the network's (NVN's numbers)
    uint32_t flags;               // the network builder's (taken to be NGX's DLSS feature flags: CgRecUpscale)
    uint64_t network;             // the network's serial: a history per network
} GfxUpscaleFrame;

typedef struct GfxUpscaler {
    const char *name;
    void *self;
    // Records the evaluation into w (the core's records, in command order); 1 when it did, 0 to leave it to the next
    // upscaler (a frame it cannot take: no depth or motion vectors for a temporal one, a format it does not write)
    int (*evaluate)(void *self, CgRecWriter *w, const GfxUpscaleFrame *f);
} GfxUpscaler;

// A frame from an evaluation's record, with the textures turned into images by image_of (the back end's)
void gfx_upscale_frame(const p_dlss *d, void (*image_of)(const tex_t *t, CgImage *o), GfxUpscaleFrame *f);
// Records the evaluation with the first upscaler that takes it, the filtered copy last. 0: nothing recorded (no
// input colour or no output)
int gfx_upscale_record(CgRecWriter *w, const GfxUpscaleFrame *f);
// Adds an upscaler, tried before the ones added earlier and before the filtered copy (at most 4)
void gfx_upscale_add(const GfxUpscaler *u);
// The upscaler a frame of a whole input and output would take now (for the log)
const char *gfx_upscaler_name(void);
// The input sizes the upscaler the back end runs takes for an output of w x h at NVN's method: optimal, smallest,
// largest (cg_core_upscale_sizes); NULL, or 0 returned: none (the host's range stands)
extern int (*gfx_upscale_sizes)(int method, uint32_t w, uint32_t h, uint32_t out[6]);
// The filtered copy, for tests: the input rectangle onto the output one, linear filtering
int gfx_upscale_bilinear(void *self, CgRecWriter *w, const GfxUpscaleFrame *f);
