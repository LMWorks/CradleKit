// SPDX-License-Identifier: GPL-3.0-or-later
// GPU texture transcoding (transcode.h): astc_decode.comp (DKB Recomp's port of LAS Recomp's decoder, MIT, to compute),
// bc1_encode.comp and bc3_encode.comp (DKB's, the bounding-box method of stb_dxt and yuzu), bc7_encode.comp (Orbitals',
// mode 6 by power iteration). DKB's vk_astc.c also chunked the regions over a scratch ring, copied the blocks in and
// timed the dispatches; those belong to the caller's upload path, which owns the buffers and the image.
#include <stdlib.h>
#include <string.h>

#include "cradlegfx/transcode.h"
#include "post/post_internal.h"

// The decoder's unquantization tables (DKB runtime/vk_astc.c fill_tables; LAS Recomp's tables generated from the
// spec's formulas): 28 uint offsets, then the weight rows (QUANT_2..QUANT_32 -> 0..64) and the colour rows
// (QUANT_6..QUANT_256 -> 0..255).
#include "post/astc_tables.inc"

enum { TAB_BYTES = 28 * 4, TAB_WUNQ = TAB_BYTES, TAB_CUNQ = TAB_BYTES + 144, TAB_SIZE = TAB_CUNQ + 936 };

struct CgTranscoder {
    CgPass pass;          // (pipelines and the dispatch helpers' stats live here)
    CgBuf table;
    CgTranscodeStats stats;
};

enum { P_ASTC, P_BC1, P_BC3, P_BC7 };

VkDeviceSize cg_astc_size(CgTexSize s, uint32_t bw, uint32_t bh) {
    if (!bw || !bh) return 0;
    return (VkDeviceSize)((s.width + bw - 1) / bw) * ((s.height + bh - 1) / bh) * s.slices * 16;
}
VkDeviceSize cg_rgba8_size(CgTexSize s) { return (VkDeviceSize)s.width * s.height * s.slices * 4; }
VkDeviceSize cg_bc_size(CgTexSize s, CgBcFormat f) {
    return (VkDeviceSize)((s.width + 3) / 4) * ((s.height + 3) / 4) * s.slices * (f == CG_BC1 ? 8 : 16);
}
int cg_astc_footprint_ok(uint32_t bw, uint32_t bh) {
    static const uint8_t ok[][2] = {{4, 4}, {5, 4}, {5, 5}, {6, 5}, {6, 6}, {8, 5}, {8, 6}, {8, 8},
                                    {10, 5}, {10, 6}, {10, 8}, {10, 10}, {12, 10}, {12, 12}};
    for (const auto &f : ok)
        if (f[0] == bw && f[1] == bh) return 1;
    return 0;
}

CgResult cg_transcoder_create(CgPostContext *ctx, CgTranscoder **out) {
    if (!out) return CG_ERR_INVALID;
    *out = NULL;
    if (!ctx) return CG_ERR_INVALID;
    if (!ctx->push_descriptor) return CG_ERR_UNSUPPORTED;
    CgTranscoder *t = (CgTranscoder *)calloc(1, sizeof *t);
    if (!t) return CG_ERR_HOST_MEMORY;
    t->pass.ctx = ctx;
    static const CgShader sh[4] = {CG_SH_ASTC_DECODE, CG_SH_BC1_ENCODE, CG_SH_BC3_ENCODE, CG_SH_BC7_ENCODE};
    CgResult r = CG_OK;
    for (int i = 0; i < 4; i++) {
        t->pass.pipe[i] = cg_pipeline(ctx, CG_LAYOUT_BUFFER, cg_spv[sh[i]].code, cg_spv[sh[i]].bytes);
        if (!t->pass.pipe[i]) r = CG_ERR_VULKAN;
    }
    t->pass.pipes = 4;
    if (r == CG_OK && cg_buf_create(ctx, &t->table, TAB_SIZE, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 1) != VK_SUCCESS)
        r = CG_ERR_DEVICE_MEMORY;
    if (r != CG_OK) {
        cg_transcoder_destroy(t);
        return r;
    }
    uint32_t off[28];
    for (int i = 0; i < 12; i++) off[i] = TAB_WUNQ + wunq_off[i];
    for (int i = 0; i < 16; i++) off[12 + i] = TAB_CUNQ + cunq_off[i];
    uint8_t *p = (uint8_t *)t->table.mem.mapped;
    memset(p, 0, TAB_SIZE);
    memcpy(p, off, sizeof off);
    memcpy(p + TAB_WUNQ, wunq_data, sizeof wunq_data);
    memcpy(p + TAB_CUNQ, cunq_data, sizeof cunq_data);
    *out = t;
    return CG_OK;
}

void cg_transcoder_destroy(CgTranscoder *t) {
    if (!t) return;
    CgPostContext *ctx = t->pass.ctx;
    cg_buf_destroy(ctx, &t->table);
    for (uint32_t i = 0; i < t->pass.pipes; i++)
        if (t->pass.pipe[i]) ctx->vk.vkDestroyPipeline(ctx->device, t->pass.pipe[i], ctx->desc.host_allocator);
    free(t);
}

CgTranscodeStats cg_transcoder_stats(const CgTranscoder *t) { return t ? t->stats : CgTranscodeStats{}; }

// A buffer range as a descriptor bound at the device's alignment below its offset, and the element index of its start.
struct Bound {
    VkDescriptorBufferInfo info;
    uint32_t base;
};
static int bind(const CgPostContext *ctx, const CgBufferRange &r, VkDeviceSize need, uint32_t elem, Bound *b) {
    if (!r.buffer || r.offset % elem || r.size < need) return 0;
    VkDeviceSize align = ctx->props.limits.minStorageBufferOffsetAlignment ? ctx->props.limits.minStorageBufferOffsetAlignment : 1;
    VkDeviceSize at = r.offset / align * align;
    b->info = VkDescriptorBufferInfo{r.buffer, at, r.offset - at + need};
    b->base = (uint32_t)((r.offset - at) / elem);
    return 1;
}

static void dispatch(CgTranscoder *t, VkCommandBuffer cmd, int pipe, const VkDescriptorBufferInfo *bufs, uint32_t n,
                     const void *push, uint32_t bytes, uint32_t gx, uint32_t gy, uint32_t gz) {
    CgPostContext *ctx = t->pass.ctx;
    VkWriteDescriptorSet w[3];
    for (uint32_t i = 0; i < n; i++) {
        w[i] = VkWriteDescriptorSet{};
        w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[i].dstBinding = i;
        w[i].descriptorCount = 1;
        w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w[i].pBufferInfo = &bufs[i];
    }
    ctx->vk.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, t->pass.pipe[pipe]);
    ctx->vk.vkCmdPushDescriptorSetKHR(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->layout[CG_LAYOUT_BUFFER], 0, n, w);
    ctx->vk.vkCmdPushConstants(cmd, ctx->layout[CG_LAYOUT_BUFFER], VK_SHADER_STAGE_COMPUTE_BIT, 0, bytes, push);
    ctx->vk.vkCmdDispatch(cmd, gx, gy, gz);
}

static int size_ok(CgTexSize s) { return s.width && s.height && s.slices; }

CgResult cg_transcode_astc(CgTranscoder *t, VkCommandBuffer cmd, const CgAstcDecode *d) {
    if (!t || !cmd || !d || !size_ok(d->size) || !cg_astc_footprint_ok(d->block_w, d->block_h)) return CG_ERR_INVALID;
    Bound src, dst;
    if (!bind(t->pass.ctx, d->src, cg_astc_size(d->size, d->block_w, d->block_h), 16, &src) ||
        !bind(t->pass.ctx, d->dst, cg_rgba8_size(d->size), 4, &dst))
        return CG_ERR_INVALID;
    const uint32_t bx = (d->size.width + d->block_w - 1) / d->block_w, by = (d->size.height + d->block_h - 1) / d->block_h;
    CgPushAstc pc = {src.base, dst.base, d->size.width, d->size.height, d->block_w, d->block_h, bx, bx * by,
                     d->srgb ? 1u : 0u};
    const VkDescriptorBufferInfo bufs[3] = {src.info, dst.info, {t->table.buffer, 0, TAB_SIZE}};
    const uint32_t g = d->block_w * d->block_h, bpw = g <= 64 ? 64 / g : 1;   // blocks per workgroup (astc_decode.comp)
    dispatch(t, cmd, P_ASTC, bufs, 3, &pc, sizeof pc, (bx + bpw - 1) / bpw, by, d->size.slices);
    t->stats.astc_dispatches++;
    t->stats.astc_texels += (uint64_t)d->size.width * d->size.height * d->size.slices;
    return CG_OK;
}

CgResult cg_transcode_bc(CgTranscoder *t, VkCommandBuffer cmd, const CgBcEncode *e) {
    if (!t || !cmd || !e || !size_ok(e->size) || (e->format != CG_BC1 && e->format != CG_BC3 && e->format != CG_BC7))
        return CG_ERR_INVALID;
    const uint32_t elem = e->format == CG_BC1 ? 8 : 16;
    Bound src, dst;
    if (!bind(t->pass.ctx, e->src, cg_rgba8_size(e->size), 4, &src) ||
        !bind(t->pass.ctx, e->dst, cg_bc_size(e->size, e->format), elem, &dst))
        return CG_ERR_INVALID;
    const uint32_t bx = (e->size.width + 3) / 4, by = (e->size.height + 3) / 4;
    CgPushBc pc = {src.base, dst.base, e->size.width, e->size.height, bx, bx * by};
    const VkDescriptorBufferInfo bufs[2] = {src.info, dst.info};
    const int pipe = e->format == CG_BC1 ? P_BC1 : e->format == CG_BC3 ? P_BC3 : P_BC7;
    dispatch(t, cmd, pipe, bufs, 2, &pc, sizeof pc, (bx + 7) / 8, (by + 7) / 8, e->size.slices);
    t->stats.bc_dispatches++;
    t->stats.bc_texels += (uint64_t)e->size.width * e->size.height * e->size.slices;
    return CG_OK;
}

CgResult cg_transcode_astc_to_bc(CgTranscoder *t, VkCommandBuffer cmd, const CgAstcDecode *d, CgBcFormat format,
                                 CgBufferRange bc_dst) {
    CgResult r = cg_transcode_astc(t, cmd, d);
    if (r != CG_OK) return r;
    VkMemoryBarrier mb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT};
    t->pass.ctx->vk.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                         0, 1, &mb, 0, NULL, 0, NULL);
    CgBcEncode e = {d->dst, bc_dst, d->size, format};
    return cg_transcode_bc(t, cmd, &e);
}
