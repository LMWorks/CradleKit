// SPDX-License-Identifier: GPL-3.0-or-later
// The recording format's writer, checker and names (cradlegfx/core.h), and the image key.
#include <stdio.h>
#include <string.h>

#include "cradlegfx/core.h"

template<bool Raw>
static void *rec_put(CgRecWriter *w, uint32_t op, size_t payload) {
    constexpr size_t max_payload = (UINT32_MAX & ~size_t(7)) - sizeof(CgRecHdr);
    if (payload > max_payload) {
        w->need = SIZE_MAX;
        return nullptr;
    }
    const size_t sz = (sizeof(CgRecHdr) + payload + 7) & ~(size_t)7;
    const bool failed = w->need != w->used || w->used > w->cap || sz > w->cap - w->used;   // full once: stays failed, need keeps counting
    w->need = sz > SIZE_MAX - w->need ? SIZE_MAX : w->need + sz;
    if (failed) return nullptr;
    CgRecHdr *h = (CgRecHdr *)(w->buf + w->used);
    h->op = op, h->size = (uint32_t)sz;
    if constexpr (Raw) {
        const size_t padding = sz - sizeof *h - payload;
        if (padding) memset((uint8_t *)(h + 1) + payload, 0, padding);
    } else {
        memset(h + 1, 0, sz - sizeof *h);
    }
    w->used += sz;
    return h + 1;
}

void *cg_rec_put(CgRecWriter *w, uint32_t op, size_t payload) { return rec_put<false>(w, op, payload); }

void *cg_rec_put_raw(CgRecWriter *w, uint32_t op, size_t payload) { return rec_put<true>(w, op, payload); }

void cg_rec_end(CgRecWriter *w) { cg_rec_put(w, CG_REC_END, 0); }

static const char *const names[CG_REC_OP_COUNT] = {
    "END", "TARGETS", "CLEAR_COLOR", "CLEAR_DS", "VIEWPORTS", "SCISSORS", "DEPTH_RANGES", "PROGRAM", "STATE", "VATTR",
    "VSTREAM", "STENCIL", "POLY_OFFSET", "BLEND_COLOR", "FLAG", "PRIM_RESTART", "VBUF", "UBO", "SSBO", "CONST",
    "TEX_POOL", "SAMP_POOL", "DRAW", "DRAW_IDX", "DRAW_IDX_IND", "DISPATCH", "BARRIER", "UPDATE", "COPY_BUF",
    "FILL_BUF", "COPY_B2I", "COPY_I2B", "COPY_I2I", "CLEAR_IMAGE", "DRAW_MESH", "COUNTER", "UPSCALE", "DRAW_INDIRECT"};

const char *cg_rec_op_name(uint32_t op) { return op < CG_REC_OP_COUNT ? names[op] : "?"; }

static const size_t min_payload[CG_REC_OP_COUNT] = {
    0,                              // CG_REC_END
    sizeof(CgRecTargets),           // CG_REC_TARGETS
    sizeof(CgRecClearColor),        // CG_REC_CLEAR_COLOR
    sizeof(CgRecClearDs),           // CG_REC_CLEAR_DS
    offsetof(CgRecViewports, v),    // CG_REC_VIEWPORTS
    offsetof(CgRecScissors, r),     // CG_REC_SCISSORS
    offsetof(CgRecDepthRanges, r),  // CG_REC_DEPTH_RANGES
    sizeof(CgRecProgram),           // CG_REC_PROGRAM
    sizeof(CgRecState),             // CG_REC_STATE
    offsetof(CgRecVattr, a),        // CG_REC_VATTR
    sizeof(CgRecVstream),           // CG_REC_VSTREAM
    sizeof(CgRecStencil),           // CG_REC_STENCIL
    sizeof(CgRecPolyOffset),        // CG_REC_POLY_OFFSET
    sizeof(CgRecBlendColor),        // CG_REC_BLEND_COLOR
    sizeof(CgRecFlag),              // CG_REC_FLAG
    sizeof(CgRecPrimRestart),       // CG_REC_PRIM_RESTART
    offsetof(CgRecVbuf, r),         // CG_REC_VBUF
    sizeof(CgRecBuf),               // CG_REC_UBO
    sizeof(CgRecBuf),               // CG_REC_SSBO
    sizeof(CgRecConst),             // CG_REC_CONST
    sizeof(CgRecPool),              // CG_REC_TEX_POOL
    sizeof(CgRecPool),              // CG_REC_SAMP_POOL
    sizeof(CgRecDraw),              // CG_REC_DRAW
    sizeof(CgRecDrawIdx),           // CG_REC_DRAW_IDX
    sizeof(CgRecDrawIdxInd),        // CG_REC_DRAW_IDX_IND
    sizeof(CgRecDispatch),          // CG_REC_DISPATCH
    sizeof(CgRecBarrier),           // CG_REC_BARRIER
    sizeof(CgRecUpdate),            // CG_REC_UPDATE
    sizeof(CgRecCopyBuf),           // CG_REC_COPY_BUF
    sizeof(CgRecFillBuf),           // CG_REC_FILL_BUF
    sizeof(CgRecCopyBufImage),      // CG_REC_COPY_B2I
    sizeof(CgRecCopyBufImage),      // CG_REC_COPY_I2B
    sizeof(CgRecCopyImage),         // CG_REC_COPY_I2I
    sizeof(CgRecClearImage),        // CG_REC_CLEAR_IMAGE
    sizeof(CgRecDrawMesh),          // CG_REC_DRAW_MESH
    sizeof(CgRecCounter),           // CG_REC_COUNTER
    sizeof(CgRecUpscale),           // CG_REC_UPSCALE
    sizeof(CgRecDrawIndirect),      // CG_REC_DRAW_INDIRECT
};

template<class T, class E, size_t N>
static bool active_prefix_valid(const CgRecHdr *h, E (T::*tail)[N], size_t offset) {
    const auto *r = (const T *)(h + 1);
    return r->n <= 0 ||
           (r->first >= 0 && (size_t)r->n <= N && (size_t)r->first <= N - (size_t)r->n &&
            h->size >= sizeof *h + offset + (size_t)r->n * sizeof((r->*tail)[0]));
}

namespace cg {
size_t rec_min_payload(uint32_t op) { return min_payload[op]; }

bool rec_record_valid(const CgRecHdr *h, size_t avail) {
    if (avail < sizeof(CgRecHdr) || h->size < sizeof *h || h->size % 8 || h->size > avail || h->op >= CG_REC_OP_COUNT)
        return false;
    if (h->size < sizeof *h + min_payload[h->op]) return false;
    switch (h->op) {
    case CG_REC_VIEWPORTS:
        if (!active_prefix_valid(h, &CgRecViewports::v, offsetof(CgRecViewports, v))) return false;
        break;
    case CG_REC_SCISSORS:
        if (!active_prefix_valid(h, &CgRecScissors::r, offsetof(CgRecScissors, r))) return false;
        break;
    case CG_REC_DEPTH_RANGES:
        if (!active_prefix_valid(h, &CgRecDepthRanges::r, offsetof(CgRecDepthRanges, r))) return false;
        break;
    case CG_REC_VATTR:
        if (!active_prefix_valid(h, &CgRecVattr::a, offsetof(CgRecVattr, a))) return false;
        break;
    case CG_REC_VBUF:
        if (!active_prefix_valid(h, &CgRecVbuf::r, offsetof(CgRecVbuf, r))) return false;
        break;
    default: break;
    }
    if (h->op == CG_REC_UPDATE) {
        const CgRecUpdate *u = (const CgRecUpdate *)(h + 1);
        if (u->size > h->size - sizeof *h - sizeof *u) return false;
    }
    if (h->op == CG_REC_CONST) {
        const CgRecConst *k = (const CgRecConst *)(h + 1);
        if (k->size > h->size - sizeof *h - sizeof *k || k->size > CG_CONST_MAX || k->stage < 0 ||
            k->stage >= CG_STAGES || k->bank < 0 || k->bank >= 18)
            return false;
    }
    return true;
}
}

int cg_rec_valid(const void *rec, size_t bytes) {
    const uint8_t *p = (const uint8_t *)rec, *end = p + bytes;
    if ((uintptr_t)p % 8) return 0;
    while (p + sizeof(CgRecHdr) <= end) {
        const CgRecHdr *h = (const CgRecHdr *)p;
        if (!cg::rec_record_valid(h, (size_t)(end - p))) return 0;
        if (h->op == CG_REC_END) return 1;
        p += h->size;
    }
    return 0;
}

int cg_rec_saved_key_check(const void *key, uint32_t len, const char **why) {
    static char b[160];
    const char *w = "not saved recordings";
    const uint32_t klen = (uint32_t)(sizeof CG_REC_SAVED_KEY - 1);
    if (key && len == klen && !memcmp(key, CG_REC_SAVED_KEY, len)) return 1;
    if (key && len > 4 && len < 16 && !memcmp(key, "CGRS", 4)) {   // (another layout's)
        snprintf(b, sizeof b, "saved recordings of record layout %.*s (this build reads layout %d: a capture made "
                 "before the change; capture again)", (int)(len - 4), (const char *)key + 4, CG_REC_LAYOUT);
        w = b;
    }
    if (why) *why = w;
    return 0;
}

uint64_t cg_image_key(const CgImage *img) {
    // FNV-1a 64 over the fields that make the image (not its padding)
    uint64_t h = 0xcbf29ce484222325ull;
    auto mix = [&h](uint64_t v, int n) {
        for (int i = 0; i < n; i++) h = (h ^ ((v >> (8 * i)) & 0xff)) * 0x100000001b3ull;
    };
    mix(img->addr, 8), mix(img->size, 8), mix(img->layer_size, 8), mix(img->format, 4), mix(img->target, 4);
    mix(img->width, 4), mix(img->height, 4), mix(img->depth, 4), mix(img->levels, 4), mix(img->layers, 4);
    mix(img->samples, 4), mix(img->stride, 4), mix(img->linear, 1), mix(img->tile_h, 1), mix(img->tile_d, 1);
    mix(img->gob_order, 1);
    return h;
}
