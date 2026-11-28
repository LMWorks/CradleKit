// SPDX-License-Identifier: GPL-3.0-or-later
// The colour adjustment (color_grade.comp, DKB Recomp runtime/vk_color.c): brightness, contrast, saturation, gamma, one
// dispatch from the input rectangle into the output rectangle; nothing of its own to allocate.
#include "post/post_internal.h"

CgResult cg_color_create(CgPass *p) {
    p->pipe[0] = cg_pipeline(p->ctx, CG_LAYOUT_IMAGE, cg_spv[CG_SH_COLOR_GRADE].code, cg_spv[CG_SH_COLOR_GRADE].bytes);
    p->pipes = 1;
    return CG_OK;
}

CgResult cg_color_record(CgPass *p, VkCommandBuffer cmd, const CgPassIO *io, const CgColorParams *params) {
    CgPostContext *ctx = p->ctx;
    // (DKB vk_color.c adjusting(): at the neutral values nothing is recorded and the picture goes on as it is)
    if (params->brightness == 0.0f && params->contrast == 1.0f && params->saturation == 1.0f && params->gamma == 1.0f &&
        cg_has(ctx, CG_OPT_NOOP_SKIP))
        return CG_NOOP;
    const CgRect in = cg_rect(&io->input), out = cg_rect(&io->output);
    cg_io_begin(p, cmd, io, 0);
    CgPushColor pc = {{in.x, in.y}, {(int32_t)in.width, (int32_t)in.height},
                      {params->brightness, params->contrast, params->saturation, params->gamma}, {out.x, out.y}, {0, 0}};
    const CgBind b[2] = {cg_sampled(0, ctx->sampler[CG_SAMPLER_NEAREST], io->input.view, cg_read_layout(&io->input)),
                         cg_storage(1, io->output.view)};
    cg_dispatch(p, cmd, CG_LAYOUT_IMAGE, p->pipe[0], b, 2, &pc, sizeof pc, (in.width + 7) / 8, (in.height + 7) / 8);
    cg_io_end(p, cmd, io, 0);
    return CG_OK;
}

