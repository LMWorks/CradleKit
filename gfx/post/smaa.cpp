// SPDX-License-Identifier: GPL-3.0-or-later
// SMAA 1x (Jimenez et al., SMAA.hlsl, MIT): colour edge detection, blending weights from the area and search lookup
// textures, neighbourhood blending; the preset picks the first two shaders. From DKB Recomp runtime/vk_smaa.c, which
// copied the picture's rectangle out of the swapchain image, ran the three passes and copied the result back; here the
// blend writes into the output rectangle directly, and the input is read in place when it is a whole image
// (CG_OPT_SMAA_DIRECT), else copied to the pass's colour image first (copy.comp).
//
// Images: the lookup textures and their staging bytes at create (the first record uploads them, so the command buffer
// of the first record must be submitted before any later one); at resize the colour copy (RGBA16F), the edges and the
// weights (RGBA8), at the input rectangle's size exactly (SMAA addresses them by normalized coordinates).
#include <string.h>

#include "post/post_internal.h"
#include "post/shaders/smaa/AreaTex.h"
#include "post/shaders/smaa/SearchTex.h"

enum { EDGES = 0, WEIGHTS = 4, BLEND = 8, COPY = 9 };   // pipelines: edges and weights per preset
enum { COLOR, EDGE, WEIGHT };                           // work images
enum { AREA, SEARCH };                                  // fixed images

CgResult cg_smaa_create(CgPass *p) {
    CgPostContext *ctx = p->ctx;
    for (int i = 0; i < 4; i++) {
        p->pipe[EDGES + i] = cg_pipeline(ctx, CG_LAYOUT_SMAA, cg_spv[CG_SH_SMAA_EDGES_LOW + i].code,
                                         cg_spv[CG_SH_SMAA_EDGES_LOW + i].bytes);
        p->pipe[WEIGHTS + i] = cg_pipeline(ctx, CG_LAYOUT_SMAA, cg_spv[CG_SH_SMAA_WEIGHTS_LOW + i].code,
                                           cg_spv[CG_SH_SMAA_WEIGHTS_LOW + i].bytes);
    }
    p->pipe[BLEND] = cg_pipeline(ctx, CG_LAYOUT_SMAA, cg_spv[CG_SH_SMAA_BLEND].code, cg_spv[CG_SH_SMAA_BLEND].bytes);
    p->pipe[COPY] = cg_pipeline(ctx, CG_LAYOUT_IMAGE, cg_spv[CG_SH_COPY].code, cg_spv[CG_SH_COPY].bytes);
    p->pipes = 10;
    const VkImageUsageFlags usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    if (cg_img_create(ctx, &p->fixed[AREA], VK_FORMAT_R8G8_UNORM, AREATEX_WIDTH, AREATEX_HEIGHT, usage) != VK_SUCCESS ||
        cg_img_create(ctx, &p->fixed[SEARCH], VK_FORMAT_R8_UNORM, SEARCHTEX_WIDTH, SEARCHTEX_HEIGHT, usage) != VK_SUCCESS ||
        cg_buf_create(ctx, &p->staging, AREATEX_SIZE + SEARCHTEX_SIZE, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, 1) != VK_SUCCESS)
        return CG_ERR_DEVICE_MEMORY;
    memcpy(p->staging.mem.mapped, areaTexBytes, AREATEX_SIZE);
    memcpy((uint8_t *)p->staging.mem.mapped + AREATEX_SIZE, searchTexBytes, SEARCHTEX_SIZE);
    p->mem.create_bytes = p->fixed[AREA].mem.size + p->fixed[SEARCH].mem.size + p->staging.mem.size;
    return CG_OK;
}

CgResult cg_smaa_resize(CgPass *p) {
    if (!p->max_in.width || !p->max_in.height) return CG_OK;   // (nothing of this size is needed yet)
    const uint32_t w = p->max_in.width, h = p->max_in.height;
    const VkImageUsageFlags work = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    if (cg_img_create(p->ctx, &p->work[COLOR], VK_FORMAT_R16G16B16A16_SFLOAT, w, h, work) != VK_SUCCESS ||
        cg_img_create(p->ctx, &p->work[EDGE], VK_FORMAT_R8G8B8A8_UNORM, w, h, work) != VK_SUCCESS ||
        cg_img_create(p->ctx, &p->work[WEIGHT], VK_FORMAT_R8G8B8A8_UNORM, w, h, work) != VK_SUCCESS)
        return CG_ERR_DEVICE_MEMORY;
    return CG_OK;
}

static void upload(CgPass *p, VkCommandBuffer cmd) {
    CgPostContext *ctx = p->ctx;
    CgBarriers bs = {};
    bs.src = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
    bs.dst = VK_PIPELINE_STAGE_TRANSFER_BIT;
    for (int i = 0; i < 2; i++)
        cg_barrier_add(&bs, p->fixed[i].image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0,
                       VK_ACCESS_TRANSFER_WRITE_BIT);
    cg_barrier_flush(p, cmd, &bs);
    VkBufferImageCopy area = {};
    area.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    area.imageExtent = {AREATEX_WIDTH, AREATEX_HEIGHT, 1};
    VkBufferImageCopy search = area;
    search.bufferOffset = AREATEX_SIZE;
    search.imageExtent = {SEARCHTEX_WIDTH, SEARCHTEX_HEIGHT, 1};
    ctx->vk.vkCmdCopyBufferToImage(cmd, p->staging.buffer, p->fixed[AREA].image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1,
                                   &area);
    ctx->vk.vkCmdCopyBufferToImage(cmd, p->staging.buffer, p->fixed[SEARCH].image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                   1, &search);
    bs.src = VK_PIPELINE_STAGE_TRANSFER_BIT;
    bs.dst = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    for (int i = 0; i < 2; i++)
        cg_barrier_add(&bs, p->fixed[i].image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                       VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
    cg_barrier_flush(p, cmd, &bs);
    p->uploaded = 1;
}

CgResult cg_smaa_record(CgPass *p, VkCommandBuffer cmd, const CgPassIO *io, const CgSmaaParams *params) {
    CgPostContext *ctx = p->ctx;
    const CgRect in = cg_rect(&io->input), out = cg_rect(&io->output);
    if (!p->work[COLOR].image || in.width != p->work[COLOR].width || in.height != p->work[COLOR].height)
        return CG_ERR_SIZE;
    const int direct = cg_has(ctx, CG_OPT_SMAA_DIRECT) && in.x == 0 && in.y == 0 && in.width == io->input.width &&
                       in.height == io->input.height;
    if (!p->uploaded) upload(p, cmd);
    cg_io_begin(p, cmd, io, 0);
    const VkImage work[3] = {p->work[COLOR].image, p->work[EDGE].image, p->work[WEIGHT].image};
    cg_barrier_discard(p, cmd, direct ? work + 1 : work, direct ? 2 : 3);
    const VkSampler linear = ctx->sampler[CG_SAMPLER_LINEAR], nearest = ctx->sampler[CG_SAMPLER_NEAREST];
    const VkImageLayout G = VK_IMAGE_LAYOUT_GENERAL;
    CgBind color = cg_sampled(0, linear, io->input.view, cg_read_layout(&io->input));
    if (!direct) {
        CgPushCopy pc = {{in.x, in.y, (int32_t)in.width, (int32_t)in.height}, {0, 0}, {0, 0}};
        const CgBind b[2] = {cg_sampled(0, nearest, io->input.view, cg_read_layout(&io->input)),
                             cg_storage(1, p->work[COLOR].view)};
        cg_dispatch(p, cmd, CG_LAYOUT_IMAGE, p->pipe[COPY], b, 2, &pc, sizeof pc, (in.width + 7) / 8, (in.height + 7) / 8);
        cg_barrier_work(p, cmd, p->work[COLOR].image);
        color = cg_sampled(0, linear, p->work[COLOR].view, G);
    } else {
        p->stats.skipped++;
    }
    CgPushSmaa pc = {{1.0f / (float)in.width, 1.0f / (float)in.height, (float)in.width, (float)in.height}, {0, 0}, {0, 0}};
    const uint32_t gx = (in.width + 7) / 8, gy = (in.height + 7) / 8;
    const CgBind edges[2] = {color, cg_storage(3, p->work[EDGE].view)};
    cg_dispatch(p, cmd, CG_LAYOUT_SMAA, p->pipe[EDGES + (int)params->preset], edges, 2, &pc, sizeof pc, gx, gy);
    cg_barrier_work(p, cmd, p->work[EDGE].image);
    const CgBind weights[4] = {cg_sampled(0, linear, p->work[EDGE].view, G),
                               cg_sampled(1, linear, p->fixed[AREA].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
                               cg_sampled(2, nearest, p->fixed[SEARCH].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
                               cg_storage(3, p->work[WEIGHT].view)};
    cg_dispatch(p, cmd, CG_LAYOUT_SMAA, p->pipe[WEIGHTS + (int)params->preset], weights, 4, &pc, sizeof pc, gx, gy);
    cg_barrier_work(p, cmd, p->work[WEIGHT].image);
    pc.dst_offset[0] = out.x;
    pc.dst_offset[1] = out.y;
    const CgBind blend[3] = {color, cg_sampled(1, linear, p->work[WEIGHT].view, G), cg_storage(3, io->output.view)};
    cg_dispatch(p, cmd, CG_LAYOUT_SMAA, p->pipe[BLEND], blend, 3, &pc, sizeof pc, gx, gy);
    cg_io_end(p, cmd, io, 0);
    return CG_OK;
}
