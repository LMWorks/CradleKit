// SPDX-License-Identifier: GPL-3.0-or-later
// FSR 1 (EASU, then RCAS) and DKB's window filter (scale.comp), the two ways DKB's present scales the picture to the
// window (DKB runtime/vk_fsr.c, whose plan window_filter.h decides which; that decision stays with the runtime).
//
// FSR 1: EASU from the input rectangle to the output rectangle, straight into the output when RCAS is off; with RCAS,
// into the pass's RGBA16F image (cg_pass_resize: max_output) and RCAS from there into the output. At 1:1 EASU has
// nothing to do: RCAS alone runs on the input (CG_OPT_EASU_SKIP_1X), and with RCAS off nothing runs (CG_NOOP).
// DKB made its images on the first frame that needed them and waited for the device on a size change; here they are
// made by resize, and the record never waits.
#include "post/fsr1_con.h"
#include "post/post_internal.h"

enum { EASU, RCAS };

CgResult cg_fsr1_create(CgPass *p) {
    p->pipe[EASU] = cg_pipeline(p->ctx, CG_LAYOUT_IMAGE, cg_spv[CG_SH_FSR_EASU].code, cg_spv[CG_SH_FSR_EASU].bytes);
    p->pipe[RCAS] = cg_pipeline(p->ctx, CG_LAYOUT_IMAGE, cg_spv[CG_SH_FSR_RCAS].code, cg_spv[CG_SH_FSR_RCAS].bytes);
    p->pipes = 2;
    return CG_OK;
}

CgResult cg_fsr1_resize(CgPass *p) {
    if (!p->max_out.width || !p->max_out.height) return CG_OK;   // (nothing of this size is needed yet)
    VkResult r = cg_img_create(p->ctx, &p->work[0], VK_FORMAT_R16G16B16A16_SFLOAT, p->max_out.width, p->max_out.height,
                               VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
    return r == VK_SUCCESS ? CG_OK : CG_ERR_DEVICE_MEMORY;
}

CgResult cg_fsr1_record(CgPass *p, VkCommandBuffer cmd, const CgPassIO *io, const CgFsr1Params *params) {
    CgPostContext *ctx = p->ctx;
    const CgRect in = cg_rect(&io->input), out = cg_rect(&io->output);
    const int rcas = params->sharpness >= 0.0f;
    const int one = in.width == out.width && in.height == out.height;
    if (one && !rcas && cg_has(ctx, CG_OPT_NOOP_SKIP)) return CG_NOOP;
    const int easu = !(one && rcas && cg_has(ctx, CG_OPT_EASU_SKIP_1X));
    const int work = easu && rcas;
    if (work && (!p->work[0].image || out.width > p->work[0].width || out.height > p->work[0].height)) return CG_ERR_SIZE;

    cg_io_begin(p, cmd, io, 0);
    const VkImageLayout in_layout = cg_read_layout(&io->input);
    if (work) cg_barrier_discard(p, cmd, &p->work[0].image, 1);
    if (easu) {
        CgPushEasu pc = {};
        cg_fsr1_easu_con(pc.con, (float)in.width, (float)in.height, (float)io->input.width, (float)io->input.height,
                         (float)out.width, (float)out.height, (float)in.x, (float)in.y);
        pc.dst_rect[0] = work ? 0 : out.x;
        pc.dst_rect[1] = work ? 0 : out.y;
        pc.dst_rect[2] = (int32_t)out.width;
        pc.dst_rect[3] = (int32_t)out.height;
        const CgBind b[2] = {cg_sampled(0, ctx->sampler[CG_SAMPLER_LINEAR], io->input.view, in_layout),
                             cg_storage(1, work ? p->work[0].view : io->output.view)};
        cg_dispatch(p, cmd, CG_LAYOUT_IMAGE, p->pipe[EASU], b, 2, &pc, sizeof pc, (out.width + 15) / 16,
                    (out.height + 15) / 16);
    } else {
        p->stats.skipped++;
    }
    if (rcas) {
        if (work) cg_barrier_work(p, cmd, p->work[0].image);
        CgPushRcas pc = {};
        cg_fsr1_rcas_con(pc.con, params->sharpness);
        pc.src_rect[0] = work ? 0 : in.x;
        pc.src_rect[1] = work ? 0 : in.y;
        pc.src_rect[2] = (int32_t)out.width;
        pc.src_rect[3] = (int32_t)out.height;
        pc.dst_offset[0] = out.x;
        pc.dst_offset[1] = out.y;
        const CgBind b[2] = {work ? cg_sampled(0, ctx->sampler[CG_SAMPLER_NEAREST], p->work[0].view, VK_IMAGE_LAYOUT_GENERAL)
                                  : cg_sampled(0, ctx->sampler[CG_SAMPLER_NEAREST], io->input.view, in_layout),
                             cg_storage(1, io->output.view)};
        cg_dispatch(p, cmd, CG_LAYOUT_IMAGE, p->pipe[RCAS], b, 2, &pc, sizeof pc, (out.width + 15) / 16,
                    (out.height + 15) / 16);
    }
    cg_io_end(p, cmd, io, 0);
    return CG_OK;
}

// ---- the window filter

CgResult cg_scale_create(CgPass *p) {
    p->pipe[0] = cg_pipeline(p->ctx, CG_LAYOUT_IMAGE, cg_spv[CG_SH_SCALE].code, cg_spv[CG_SH_SCALE].bytes);
    p->pipes = 1;
    return CG_OK;
}

CgResult cg_scale_record(CgPass *p, VkCommandBuffer cmd, const CgPassIO *io, const CgScaleParams *params) {
    CgPostContext *ctx = p->ctx;
    const CgRect in = cg_rect(&io->input), out = cg_rect(&io->output);
    // (DKB window_filter.h wf_plan: linear at the picture's size with no sharpening is the plain copy)
    if (params->filter == CG_SCALE_LINEAR && params->sharpness == 0.0f && in.width == out.width &&
        in.height == out.height && cg_has(ctx, CG_OPT_NOOP_SKIP))
        return CG_NOOP;
    cg_io_begin(p, cmd, io, 0);
    CgPushScale pc = {};
    pc.crop[0] = in.x, pc.crop[1] = in.y, pc.crop[2] = (int32_t)in.width, pc.crop[3] = (int32_t)in.height;
    pc.dst[0] = out.x, pc.dst[1] = out.y, pc.dst[2] = (int32_t)out.width, pc.dst[3] = (int32_t)out.height;
    pc.mode = (int32_t)params->filter;
    pc.sharp = params->sharpness;
    const VkImageLayout in_layout = cg_read_layout(&io->input);
    const CgBind b[2] = {cg_sampled(0, ctx->sampler[CG_SAMPLER_NEAREST], io->input.view, in_layout),
                         cg_storage(1, io->output.view)};
    cg_dispatch(p, cmd, CG_LAYOUT_IMAGE, p->pipe[0], b, 2, &pc, sizeof pc, (out.width + 7) / 8, (out.height + 7) / 8);
    cg_io_end(p, cmd, io, 0);
    return CG_OK;
}
