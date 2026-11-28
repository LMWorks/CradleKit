// SPDX-License-Identifier: GPL-3.0-or-later
// The HDR encode (hdr_encode.comp): DKB's SDR lift and menu (runtime/vk_hdr.c), Grapnel's Expanded/Native modes and
// contrast grade (gpu/vk/shaders/hdr_encode.comp, vk_framegen.cpp framegen_hdr), PsychoV35 for scene-linear input,
// PQ or scRGB out. One dispatch from the input rectangle into the output rectangle; nothing of its own to allocate.
// The swapchain's format choice and the HDR10 metadata stay with the runtime (cg_hdr_metadata gives DKB's values).
#include "post/post_internal.h"

CgResult cg_hdr_create(CgPass *p) {
    p->pipe[0] = cg_pipeline(p->ctx, CG_LAYOUT_IMAGE, cg_spv[CG_SH_HDR_ENCODE].code, cg_spv[CG_SH_HDR_ENCODE].bytes);
    p->pipes = 1;
    return CG_OK;
}

CgResult cg_hdr_record(CgPass *p, VkCommandBuffer cmd, const CgPassIO *io, const CgHdrParams *params) {
    CgPostContext *ctx = p->ctx;
    const CgRect in = cg_rect(&io->input), out = cg_rect(&io->output);
    const int menu = io->ui.view != VK_NULL_HANDLE;
    cg_io_begin(p, cmd, io, menu);
    CgPushHdr pc = {};
    pc.uv[0] = (float)in.x / (float)io->input.width;
    pc.uv[1] = (float)in.y / (float)io->input.height;
    pc.uv[2] = (float)(in.x + (int32_t)in.width) / (float)io->input.width;
    pc.uv[3] = (float)(in.y + (int32_t)in.height) / (float)io->input.height;
    pc.dst[0] = out.x, pc.dst[1] = out.y, pc.dst[2] = (int32_t)out.width, pc.dst[3] = (int32_t)out.height;
    pc.white = params->paper_white;
    pc.peak = params->peak;
    pc.knee = params->lift == CG_HDR_LIFT_NONE ? 1.0f : params->knee;
    pc.contrast = params->contrast;
    pc.exposure = params->exposure;
    pc.ui_white = params->ui_white;
    pc.tm_gain = params->tonemap_gain;
    pc.input_kind = (uint32_t)params->input;
    pc.lift = (uint32_t)params->lift;
    pc.tonemap = (uint32_t)params->tonemap;
    pc.out_kind = (uint32_t)params->output;
    const int passthrough = cg_has(ctx, CG_OPT_HDR_PASSTHROUGH);
    pc.flags = (menu ? 1u : 0u) | (passthrough ? 2u : 0u);
    if (menu) {
        const CgRect u = cg_rect(&io->ui);
        pc.ui_offset[0] = u.x, pc.ui_offset[1] = u.y;
    }
    if (passthrough && !menu && params->input == CG_HDR_IN_PQ && params->output == CG_HDR_OUT_PQ &&
        params->contrast == 1.0f && params->exposure == 1.0f)
        p->stats.skipped++;   // (the decode, grade and encode the fast path leaves out)
    const VkImageLayout in_layout = cg_read_layout(&io->input);
    const CgBind b[3] = {cg_sampled(0, ctx->sampler[CG_SAMPLER_LINEAR], io->input.view, in_layout),
                         cg_storage(1, io->output.view),
                         menu ? cg_sampled(2, ctx->sampler[CG_SAMPLER_NEAREST], io->ui.view, cg_read_layout(&io->ui))
                              : cg_sampled(2, ctx->sampler[CG_SAMPLER_NEAREST], io->input.view, in_layout)};
    cg_dispatch(p, cmd, CG_LAYOUT_IMAGE, p->pipe[0], b, 3, &pc, sizeof pc, (out.width + 7) / 8, (out.height + 7) / 8);
    cg_io_end(p, cmd, io, menu);
    return CG_OK;
}
