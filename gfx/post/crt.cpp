// SPDX-License-Identifier: GPL-3.0-or-later
// CRT monitor and TV filters, ported by DKB Recomp (runtime/vk_crt.c) from Hookshot (gpu/vk/vk_framegen.cpp init_crt,
// record_crt; crt_policy.h) and identical in Grapnel: crt_downsample.comp reduces the picture by exact area weights to
// a virtual raster (240, 480 or 720 lines, cg_crt_raster), then the chosen filter draws the raster at the output
// rectangle's size as scanlines and a mask. Samplers clamp to an opaque black border (nearest for Lottes and Hyllian,
// linear for zfast). The shaders are libretro's (Lottes public domain, Hyllian MIT, zfast GPL-2.0-or-later).
//
// The raster lives in the pass's RGBA8 image made by resize, large enough for any output up to max_output (at most
// max_output.width / 2 by min(720, max_output.height / 2)); a smaller raster sits in its corner, the rest cleared to
// black, and the filters read it through uv_scale, so the border they see is black either way.
// DKB copied the picture out of the swapchain image and the result back; here the passes read and write the caller's
// rectangles.
#include "post/post_internal.h"

enum { DOWN, LOTTES, HYLLIAN, ZFAST };

CgResult cg_crt_create(CgPass *p) {
    static const CgShader sh[4] = {CG_SH_CRT_DOWNSAMPLE, CG_SH_CRT_LOTTES, CG_SH_CRT_HYLLIAN, CG_SH_CRT_ZFAST};
    for (int i = 0; i < 4; i++) p->pipe[i] = cg_pipeline(p->ctx, CG_LAYOUT_IMAGE, cg_spv[sh[i]].code, cg_spv[sh[i]].bytes);
    p->pipes = 4;
    return CG_OK;
}

CgResult cg_crt_resize(CgPass *p) {
    if (!p->max_out.width || !p->max_out.height) return CG_OK;   // (nothing of this size is needed yet)
    uint32_t w = (p->max_out.width + 1) / 2, h = (p->max_out.height + 1) / 2;
    if (h > 720) h = 720;
    VkResult r = cg_img_create(p->ctx, &p->work[0], VK_FORMAT_R8G8B8A8_UNORM, w ? w : 1, h ? h : 1,
                               VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
    return r == VK_SUCCESS ? CG_OK : CG_ERR_DEVICE_MEMORY;
}

CgResult cg_crt_record(CgPass *p, VkCommandBuffer cmd, const CgPassIO *io, const CgCrtParams *params) {
    CgPostContext *ctx = p->ctx;
    const CgRect in = cg_rect(&io->input), out = cg_rect(&io->output);
    const CgExtent raster = cg_crt_raster(out.width, out.height, params->lines);
    const CgImg &img = p->work[0];
    if (!img.image || raster.width > img.width || raster.height > img.height) return CG_ERR_SIZE;
    cg_io_begin(p, cmd, io, 0);
    cg_barrier_discard(p, cmd, &img.image, 1);
    if (raster.width != img.width || raster.height != img.height) {   // (the margin black, as the border)
        VkClearColorValue black = {};
        black.float32[3] = 1.0f;
        VkImageSubresourceRange all = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        ctx->vk.vkCmdClearColorImage(cmd, img.image, VK_IMAGE_LAYOUT_GENERAL, &black, 1, &all);
        CgBarriers bs = {};
        bs.src = VK_PIPELINE_STAGE_TRANSFER_BIT;
        bs.dst = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        cg_barrier_add(&bs, img.image, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_TRANSFER_WRITE_BIT,
                       VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT);
        cg_barrier_flush(p, cmd, &bs);
    }
    CgPushCrtDown dp = {{in.x, in.y, (int32_t)in.width, (int32_t)in.height}, {(int32_t)raster.width, (int32_t)raster.height}, {0, 0}};
    const CgBind db[2] = {cg_sampled(0, ctx->sampler[CG_SAMPLER_NEAREST], io->input.view, cg_read_layout(&io->input)),
                          cg_storage(1, img.view)};
    cg_dispatch(p, cmd, CG_LAYOUT_IMAGE, p->pipe[DOWN], db, 2, &dp, sizeof dp, (raster.width + 7) / 8,
                (raster.height + 7) / 8);
    cg_barrier_work(p, cmd, img.image);
    const int shader = params->filter <= CG_CRT_LOTTES_TV ? LOTTES : params->filter == CG_CRT_HYLLIAN ? HYLLIAN : ZFAST;
    CgPushCrt pc = {};
    pc.source[0] = (float)raster.width, pc.source[1] = (float)raster.height;
    pc.source[2] = 1.0f / (float)raster.width, pc.source[3] = 1.0f / (float)raster.height;
    pc.output[0] = (float)out.width, pc.output[1] = (float)out.height;
    pc.output[2] = 1.0f / (float)out.width, pc.output[3] = 1.0f / (float)out.height;
    pc.style = (uint32_t)params->filter;   // (Lottes: 1 the flat aperture grille, 2 the curved TV)
    pc.uv_scale[0] = (float)raster.width / (float)img.width;
    pc.uv_scale[1] = (float)raster.height / (float)img.height;
    pc.dst_offset[0] = out.x, pc.dst_offset[1] = out.y;
    const VkSampler s = ctx->sampler[shader == ZFAST ? CG_SAMPLER_LINEAR_BLACK : CG_SAMPLER_NEAREST_BLACK];
    const CgBind fb[2] = {cg_sampled(0, s, img.view, VK_IMAGE_LAYOUT_GENERAL), cg_storage(1, io->output.view)};
    cg_dispatch(p, cmd, CG_LAYOUT_IMAGE, p->pipe[shader], fb, 2, &pc, sizeof pc, (out.width + 7) / 8, (out.height + 7) / 8);
    cg_io_end(p, cmd, io, 0);
    return CG_OK;
}
