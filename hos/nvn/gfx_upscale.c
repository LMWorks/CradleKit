// SPDX-License-Identifier: GPL-3.0-or-later
// The DLSS stand-ins (gfx_upscale.h). The filtered copy is what nxnative falls back to when its temporal scaler cannot
// run (nvn_mtl.m dlss_eval): the input colour's rectangle ({base, input size}) onto the output texture from the output
// base to its edge, filtered (a linear blit in the core, CG_REC_COPY_I2I flag 1). It takes no history, depth or motion,
// and the jitter is not undone (a blit has no sub-texel offset): the picture keeps the game's sub-pixel shake.
#include <string.h>

#include "gfx_upscale.h"

int (*gfx_upscale_sizes)(int method, uint32_t w, uint32_t h, uint32_t out[6]);
static GfxUpscaler ups[4];
static int nups;

void gfx_upscale_add(const GfxUpscaler *u) {
    if (nups < (int)(sizeof ups / sizeof *ups)) ups[nups++] = *u;
}

const char *gfx_upscaler_name(void) { return nups ? ups[nups - 1].name : "a filtered resample of the input colour"; }

void gfx_upscale_frame(const p_dlss *d, void (*image_of)(const tex_t *t, CgImage *o), GfxUpscaleFrame *f) {
    memset(f, 0, sizeof *f);
    for (int k = 0; k < DLSS_TEXTURES; k++) {
        f->view[k].target = 0xff;
        f->base[k][0] = d->base[k][0], f->base[k][1] = d->base[k][1];
        if (d->tex[k]) image_of(d->tex[k], &f->img[k]), f->has[k] = 1;
    }
    const CgImage *in = &f->img[DLSS_COLOR], *out = &f->img[DLSS_OUTPUT];
    int32_t ix = d->base[DLSS_COLOR][0], iy = d->base[DLSS_COLOR][1];
    int32_t ox = d->base[DLSS_OUTPUT][0], oy = d->base[DLSS_OUTPUT][1];
    f->in = (CgRegion){ix, iy, 0, d->iw > 0 ? d->iw : (int32_t)in->width - ix, d->ih > 0 ? d->ih : (int32_t)in->height - iy, 1};
    f->out = (CgRegion){ox, oy, 0, (int32_t)out->width - ox, (int32_t)out->height - oy, 1};
    memcpy(f->jitter, d->jitter, sizeof f->jitter), memcpy(f->mv_scale, d->mv, sizeof f->mv_scale);
    f->pre_exposure = d->pre_exposure, f->reset = d->reset != 0, f->method = d->method, f->preset = d->preset;
    f->flags = d->flags;
    f->network = d->net;
}

int gfx_upscale_bilinear(void *self, CgRecWriter *w, const GfxUpscaleFrame *f) {
    (void)self;
    CgRecCopyImage *r = cg_rec_put(w, CG_REC_COPY_I2I, sizeof *r);
    if (!r) return 1;   // (the writer is full: the batch is recorded again in a larger one)
    r->src = f->img[DLSS_COLOR], r->dst = f->img[DLSS_OUTPUT];
    r->sv = f->view[DLSS_COLOR], r->dv = f->view[DLSS_OUTPUT];
    r->sr = f->in, r->dr = f->out;
    r->flags = 1;   // linear filtering
    return 1;
}

int gfx_upscale_record(CgRecWriter *w, const GfxUpscaleFrame *f) {
    if (!f->has[DLSS_COLOR] || !f->has[DLSS_OUTPUT] || f->in.w <= 0 || f->in.h <= 0 || f->out.w <= 0 || f->out.h <= 0)
        return 0;
    for (int i = nups - 1; i >= 0; i--)
        if (ups[i].evaluate(ups[i].self, w, f)) return 1;
    return gfx_upscale_bilinear(NULL, w, f);
}
