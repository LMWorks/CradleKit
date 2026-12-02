// SPDX-License-Identifier: GPL-3.0-or-later
// The DLSS stand-ins (gfx_upscale.c): an evaluation's record becomes the input colour's rectangle filtered onto the
// output from its base to its edge (nxnative's fallback); an upscaler added is tried first and may leave a frame to the
// filtered copy; an evaluation without an output records nothing.
#include <string.h>

#include "t.h"
#include "gfx_upscale.h"

// (the HOS tests do not link the graphics library: its record writer, as gfx/core/rec.cpp has it)
void *cg_rec_put(CgRecWriter *w, uint32_t op, size_t payload) {
    size_t sz = (sizeof(CgRecHdr) + payload + 7) & ~(size_t)7;
    int failed = w->need != w->used || w->used + sz > w->cap;
    w->need += sz;
    if (failed) return NULL;
    CgRecHdr *h = (CgRecHdr *)(w->buf + w->used);
    h->op = op, h->size = (uint32_t)sz;
    memset(h + 1, 0, sz - sizeof *h);
    w->used += sz;
    return h + 1;
}

static tex_t tex[2];   // (only their addresses matter here: image_of below)
static void image_of(const tex_t *t, CgImage *o) {
    memset(o, 0, sizeof *o);
    int out = t == &tex[1];
    o->addr = out ? 0x20000 : 0x10000, o->format = 0x25, o->target = 1, o->depth = 1, o->levels = 1, o->layers = 1;
    o->width = out ? 2048 : 1280, o->height = out ? 1152 : 720;
}

static int taken, declined;
static int temporal(void *self, CgRecWriter *w, const GfxUpscaleFrame *f) {
    (void)self, (void)w;
    if (!f->has[DLSS_DEPTH]) return declined++, 0;   // (a temporal upscaler wants depth and motion)
    taken++;
    return 1;
}

static const CgRecCopyImage *first_copy(const uint8_t *buf, size_t used) {
    for (const uint8_t *p = buf; p + sizeof(CgRecHdr) <= buf + used;) {
        const CgRecHdr *h = (const CgRecHdr *)p;
        if (h->op == CG_REC_COPY_I2I) return (const CgRecCopyImage *)(h + 1);
        if (!h->size) break;
        p += h->size;
    }
    return NULL;
}

int main(void) {
    static uint8_t buf[4096] __attribute__((aligned(8)));
    p_dlss d;
    memset(&d, 0, sizeof d);
    d.tex[DLSS_COLOR] = &tex[0], d.tex[DLSS_OUTPUT] = &tex[1];
    d.iw = 1024, d.ih = 576, d.ow = 2048, d.oh = 1152, d.jitter[0] = 0.25f, d.net = 7;
    d.base[DLSS_COLOR][0] = 16, d.base[DLSS_COLOR][1] = 8;
    GfxUpscaleFrame f;
    gfx_upscale_frame(&d, image_of, &f);
    T_EQ_U64(f.in.x, 16);
    T_EQ_U64(f.in.y, 8);
    T_EQ_U64(f.in.w, 1024);
    T_EQ_U64(f.in.h, 576);
    T_EQ_U64(f.out.w, 2048);
    T_EQ_U64(f.out.h, 1152);
    T_EQ_U64(f.network, 7);
    CgRecWriter w = {buf, sizeof buf, 0, 0};
    T_EQ_U64(gfx_upscale_record(&w, &f), 1);
    const CgRecCopyImage *c = first_copy(buf, w.used);
    T_CHECK(c != NULL);
    if (c) {
        T_EQ_U64(c->src.addr, 0x10000);
        T_EQ_U64(c->dst.addr, 0x20000);
        T_EQ_U64(c->sr.w, 1024);
        T_EQ_U64(c->dr.w, 2048);
        T_EQ_U64(c->dr.h, 1152);
        T_EQ_U64(c->flags, 1);   // filtered
    }
    // an input size not given: the colour texture's from its base
    d.iw = d.ih = 0;
    gfx_upscale_frame(&d, image_of, &f);
    T_EQ_U64(f.in.w, 1280 - 16);
    T_EQ_U64(f.in.h, 720 - 8);
    // an upscaler added: it takes frames with depth, and leaves the others to the filtered copy
    GfxUpscaler u = {"temporal", NULL, temporal};
    gfx_upscale_add(&u);
    w = (CgRecWriter){buf, sizeof buf, 0, 0};
    T_EQ_U64(gfx_upscale_record(&w, &f), 1);
    T_EQ_U64(declined, 1);
    T_CHECK(first_copy(buf, w.used) != NULL);
    d.tex[DLSS_DEPTH] = &tex[0];
    gfx_upscale_frame(&d, image_of, &f);
    w = (CgRecWriter){buf, sizeof buf, 0, 0};
    T_EQ_U64(gfx_upscale_record(&w, &f), 1);
    T_EQ_U64(taken, 1);
    T_EQ_U64(w.used, 0);
    // no output: nothing
    d.tex[DLSS_OUTPUT] = NULL;
    gfx_upscale_frame(&d, image_of, &f);
    w = (CgRecWriter){buf, sizeof buf, 0, 0};
    T_EQ_U64(gfx_upscale_record(&w, &f), 0);
    return T_DONE();
}
