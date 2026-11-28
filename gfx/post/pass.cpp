// SPDX-License-Identifier: GPL-3.0-or-later
// A pass's life (create, resize, record, destroy), the record's contract (cg_post_validate), and what every kind
// shares: the barriers around a record and one dispatch with pushed descriptors and constants.
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "post/post_internal.h"

// ---- the contract

CgRect cg_rect(const CgImage *img) {
    CgRect r = img->rect;
    if (!r.width && !r.height) r = CgRect{0, 0, img->width, img->height};
    return r;
}

static int srgb_format(VkFormat f) {
    switch (f) {
    case VK_FORMAT_R8G8B8A8_SRGB:
    case VK_FORMAT_B8G8R8A8_SRGB:
    case VK_FORMAT_A8B8G8R8_SRGB_PACK32:
    case VK_FORMAT_R8G8B8_SRGB:
    case VK_FORMAT_B8G8R8_SRGB: return 1;
    default: return 0;
    }
}

namespace {
struct Why {
    char *buf;
    size_t cap;
    CgResult fail(const char *fmt, ...)
#if defined(__GNUC__)
        __attribute__((format(printf, 2, 3)))
#endif
    {
        if (buf && cap) {
            va_list ap;
            va_start(ap, fmt);
            vsnprintf(buf, cap, fmt, ap);
            va_end(ap);
        }
        return CG_ERR_INVALID;
    }
};
}   // namespace

static CgResult check_image(Why &w, const char *name, const CgImage *img, int output, uint32_t flags) {
    if (!img->view) return w.fail("%s: no view", name);
    if (!img->width || !img->height) return w.fail("%s: no extent", name);
    CgRect r = cg_rect(img);
    if (r.x < 0 || r.y < 0 || !r.width || !r.height || (uint64_t)r.x + r.width > img->width ||
        (uint64_t)r.y + r.height > img->height)
        return w.fail("%s: rectangle %d,%d %ux%u outside the %ux%u image", name, r.x, r.y, r.width, r.height, img->width,
                      img->height);
    if (output && srgb_format(img->format)) return w.fail("%s: an sRGB format cannot be a storage image", name);
    if (flags & CG_IO_CALLER_SYNC) {
        if (output && img->layout != VK_IMAGE_LAYOUT_GENERAL) return w.fail("%s: CG_IO_CALLER_SYNC needs GENERAL", name);
        if (!output && img->layout != VK_IMAGE_LAYOUT_GENERAL && img->layout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)
            return w.fail("%s: CG_IO_CALLER_SYNC needs GENERAL or SHADER_READ_ONLY_OPTIMAL", name);
    } else if (!output && img->layout == VK_IMAGE_LAYOUT_UNDEFINED) {
        return w.fail("%s: an input in UNDEFINED has no content", name);
    }
    return CG_OK;
}

static int same_size(CgRect a, CgRect b) { return a.width == b.width && a.height == b.height; }

static int finite_pos(float v) { return v > 0.0f && v < 1e30f; }

CgResult cg_post_validate(CgPassKind kind, const CgPassIO *io, const void *params, char *why, size_t cap) {
    Why w{why, cap};
    if (why && cap) why[0] = 0;
    if (!io) return w.fail("no io");
    if (!params) return w.fail("no params");
    if (*(const CgPassKind *)params != kind) return w.fail("params of kind %d for a pass of kind %d", (int)*(const CgPassKind *)params, (int)kind);
    if ((int)kind >= CG_PASS_FSR3) {   // part 2: the shape only
        CgResult r = check_image(w, "input", &io->input, 0, io->flags);
        if (r != CG_OK) return r;
        if (kind >= CG_PASS_FSR3 && kind <= CG_PASS_XESS) {
            const CgUpscaleParams *u = (const CgUpscaleParams *)params;
            if (!u->frame) return w.fail("no frame constants");
            if ((r = check_image(w, "output", &io->output, 1, io->flags)) != CG_OK) return r;
            if ((r = check_image(w, "depth", &io->depth, 0, io->flags)) != CG_OK) return r;
            if ((r = check_image(w, "motion", &io->motion, 0, io->flags)) != CG_OK) return r;
            return CG_OK;
        }
        if (kind >= CG_PASS_FSR3_FI && kind <= CG_PASS_LSFG) {
            if (!io->outputs || !io->output_count) return w.fail("no outputs for the generated frames");
            for (uint32_t i = 0; i < io->output_count; i++)
                if ((r = check_image(w, "outputs[]", &io->outputs[i], 1, io->flags)) != CG_OK) return r;
            return CG_OK;
        }
        return w.fail("unknown kind %d", (int)kind);
    }
    CgResult r = check_image(w, "input", &io->input, 0, io->flags);
    if (r == CG_OK) r = check_image(w, "output", &io->output, 1, io->flags);
    if (r != CG_OK) return r;
    if (io->input.image && io->input.image == io->output.image) return w.fail("input and output are the same image");
    CgRect in = cg_rect(&io->input), out = cg_rect(&io->output);
    switch (kind) {
    case CG_PASS_FSR1: {
        const CgFsr1Params *p = (const CgFsr1Params *)params;
        if (out.width < in.width || out.height < in.height) return w.fail("FSR 1 only upscales (EASU)");
        if (p->sharpness > 16.0f) return w.fail("sharpness %g stops", (double)p->sharpness);
        return CG_OK;
    }
    case CG_PASS_SCALE: {
        const CgScaleParams *p = (const CgScaleParams *)params;
        if ((unsigned)p->filter > CG_SCALE_LANCZOS2) return w.fail("filter %d", (int)p->filter);
        if (!(p->sharpness >= 0.0f && p->sharpness <= 1.0f)) return w.fail("sharpness %g outside 0..1", (double)p->sharpness);
        return CG_OK;
    }
    case CG_PASS_SMAA: {
        const CgSmaaParams *p = (const CgSmaaParams *)params;
        if ((unsigned)p->preset > CG_SMAA_ULTRA) return w.fail("preset %d", (int)p->preset);
        if (!same_size(in, out)) return w.fail("SMAA's input and output rectangles differ in size");
        return CG_OK;
    }
    case CG_PASS_CRT: {
        const CgCrtParams *p = (const CgCrtParams *)params;
        if (p->filter < CG_CRT_LOTTES_GRILLE || p->filter > CG_CRT_ZFAST) return w.fail("filter %d", (int)p->filter);
        if (out.height < 2) return w.fail("an output of fewer than 2 lines");
        return CG_OK;
    }
    case CG_PASS_COLOR: {
        const CgColorParams *p = (const CgColorParams *)params;
        if (!same_size(in, out)) return w.fail("the colour pass's input and output rectangles differ in size");
        if (!(p->gamma > 0.0f)) return w.fail("gamma %g", (double)p->gamma);
        return CG_OK;
    }
    case CG_PASS_HDR: {
        const CgHdrParams *p = (const CgHdrParams *)params;
        if ((unsigned)p->input > CG_HDR_IN_PQ || (unsigned)p->lift > CG_HDR_LIFT_LUMINANCE ||
            (unsigned)p->tonemap > CG_HDR_TONEMAP_PSYCHOV35 || (unsigned)p->output > CG_HDR_OUT_SCRGB)
            return w.fail("an enumeration out of range");
        if (!finite_pos(p->paper_white) || !finite_pos(p->peak)) return w.fail("paper white and peak are nits above 0");
        if (p->input == CG_HDR_IN_SDR && p->lift != CG_HDR_LIFT_NONE && !(p->knee >= 0.0f && p->knee < 1.0f))
            return w.fail("knee %g outside [0, 1)", (double)p->knee);
        if (!finite_pos(p->contrast) || !finite_pos(p->exposure)) return w.fail("contrast and exposure are above 0");
        if (p->tonemap == CG_HDR_TONEMAP_PSYCHOV35 && !finite_pos(p->tonemap_gain)) return w.fail("tonemap_gain %g", (double)p->tonemap_gain);
        if (io->ui.view) {
            if ((r = check_image(w, "ui", &io->ui, 0, io->flags)) != CG_OK) return r;
            if (!same_size(cg_rect(&io->ui), out)) return w.fail("the menu's rectangle is not the output's size");
            if (!finite_pos(p->ui_white)) return w.fail("ui_white %g", (double)p->ui_white);
        }
        return CG_OK;
    }
    default: return w.fail("unknown kind %d", (int)kind);
    }
}

// ---- barriers

void cg_barrier_add(CgBarriers *bs, VkImage image, VkImageLayout from, VkImageLayout to, VkAccessFlags src_access,
                    VkAccessFlags dst_access) {
    if (bs->n >= sizeof bs->b / sizeof bs->b[0]) return;
    VkImageMemoryBarrier &b = bs->b[bs->n++];
    b = VkImageMemoryBarrier{};
    b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    b.srcAccessMask = src_access;
    b.dstAccessMask = dst_access;
    b.oldLayout = from;
    b.newLayout = to;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = image;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
}

void cg_barrier_flush(CgPass *pass, VkCommandBuffer cmd, CgBarriers *bs) {
    if (!bs->n) return;
    pass->ctx->vk.vkCmdPipelineBarrier(cmd, bs->src, bs->dst, 0, 0, NULL, 0, NULL, bs->n, bs->b);
    pass->stats.barriers++;
    bs->n = 0;
}

void cg_barrier_work(CgPass *pass, VkCommandBuffer cmd, VkImage image) {
    CgBarriers bs = {};
    bs.src = bs.dst = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    cg_barrier_add(&bs, image, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_SHADER_WRITE_BIT,
                   VK_ACCESS_SHADER_READ_BIT);
    cg_barrier_flush(pass, cmd, &bs);
}

void cg_barrier_discard(CgPass *pass, VkCommandBuffer cmd, const VkImage *images, uint32_t n) {
    CgBarriers bs = {};
    bs.src = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    bs.dst = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
    for (uint32_t i = 0; i < n; i++)
        cg_barrier_add(&bs, images[i], VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0,
                       VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
    cg_barrier_flush(pass, cmd, &bs);
}

VkImageLayout cg_read_layout(const CgImage *img) {
    return img->layout == VK_IMAGE_LAYOUT_GENERAL || img->layout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
               ? img->layout
               : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
}

static VkImageLayout final_of(const CgImage *img, int output) {
    if (img->final_layout != VK_IMAGE_LAYOUT_UNDEFINED) return img->final_layout;
    return output ? VK_IMAGE_LAYOUT_GENERAL : img->layout;
}

// Before: the input's earlier writes visible to the compute reads, in a layout it can be read in; the output's earlier
// accesses done and the output in GENERAL.
void cg_io_begin(CgPass *pass, VkCommandBuffer cmd, const CgPassIO *io, int use_ui) {
    if (io->flags & CG_IO_CALLER_SYNC) return;
    CgBarriers bs = {};
    bs.src = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    bs.dst = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    const CgImage *ins[2] = {&io->input, use_ui ? &io->ui : NULL};
    for (const CgImage *in : ins)
        if (in && in->image)
            cg_barrier_add(&bs, in->image, in->layout, cg_read_layout(in), VK_ACCESS_MEMORY_WRITE_BIT,
                           VK_ACCESS_SHADER_READ_BIT);
    if (io->output.image)
        cg_barrier_add(&bs, io->output.image, io->output.layout, VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_MEMORY_WRITE_BIT,
                       VK_ACCESS_SHADER_WRITE_BIT);
    cg_barrier_flush(pass, cmd, &bs);
}

// After: the output's writes available to everything after, each image in its final layout.
void cg_io_end(CgPass *pass, VkCommandBuffer cmd, const CgPassIO *io, int use_ui) {
    if (io->flags & CG_IO_CALLER_SYNC) return;
    CgBarriers bs = {};
    bs.src = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    bs.dst = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    const CgImage *ins[2] = {&io->input, use_ui ? &io->ui : NULL};
    for (const CgImage *in : ins)
        if (in && in->image && final_of(in, 0) != cg_read_layout(in))
            cg_barrier_add(&bs, in->image, cg_read_layout(in), final_of(in, 0), 0, 0);
    if (io->output.image)
        cg_barrier_add(&bs, io->output.image, VK_IMAGE_LAYOUT_GENERAL, final_of(&io->output, 1),
                       VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT);
    cg_barrier_flush(pass, cmd, &bs);
}

void cg_dispatch(CgPass *pass, VkCommandBuffer cmd, CgLayout layout, VkPipeline pipe, const CgBind *binds, uint32_t n,
                 const void *push, uint32_t push_bytes, uint32_t gx, uint32_t gy) {
    CgPostContext *ctx = pass->ctx;
    VkDescriptorImageInfo info[4];
    VkWriteDescriptorSet w[4];
    for (uint32_t i = 0; i < n && i < 4; i++) {
        info[i] = VkDescriptorImageInfo{binds[i].sampler, binds[i].view, binds[i].layout};
        w[i] = VkWriteDescriptorSet{};
        w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[i].dstBinding = binds[i].binding;
        w[i].descriptorCount = 1;
        w[i].descriptorType = binds[i].type;
        w[i].pImageInfo = &info[i];
    }
    ctx->vk.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    ctx->vk.vkCmdPushDescriptorSetKHR(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->layout[layout], 0, n, w);
    ctx->vk.vkCmdPushConstants(cmd, ctx->layout[layout], VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes, push);
    ctx->vk.vkCmdDispatch(cmd, gx, gy, 1);
    pass->stats.dispatches++;
}

// ---- life

static int part1(CgPassKind k) { return k >= CG_PASS_FSR1 && k <= CG_PASS_HDR; }

CgResult cg_pass_create(CgPostContext *ctx, const CgPassDesc *desc, CgPass **out) {
    if (!out) return CG_ERR_INVALID;
    *out = NULL;
    if (!ctx || !desc) return CG_ERR_INVALID;
    if (!part1(desc->kind)) return desc->kind >= CG_PASS_FSR3 && desc->kind <= CG_PASS_LSFG ? CG_ERR_NOT_IMPLEMENTED
                                                                                           : CG_ERR_INVALID;
    if (!ctx->push_descriptor || !ctx->write_without_format) {
        cg_log(ctx, "post: pass %d: %s", (int)desc->kind, ctx->why);
        return CG_ERR_UNSUPPORTED;
    }
    CgPass *p = (CgPass *)calloc(1, sizeof *p);
    if (!p) return CG_ERR_HOST_MEMORY;
    p->ctx = ctx;
    p->desc = *desc;
    CgResult r = CG_OK;
    switch (desc->kind) {
    case CG_PASS_FSR1: r = cg_fsr1_create(p); break;
    case CG_PASS_SCALE: r = cg_scale_create(p); break;
    case CG_PASS_SMAA: r = cg_smaa_create(p); break;
    case CG_PASS_CRT: r = cg_crt_create(p); break;
    case CG_PASS_COLOR: r = cg_color_create(p); break;
    case CG_PASS_HDR: r = cg_hdr_create(p); break;
    default: r = CG_ERR_INVALID;
    }
    for (uint32_t i = 0; r == CG_OK && i < p->pipes; i++)
        if (!p->pipe[i]) r = CG_ERR_VULKAN;
    p->mem.pipelines = p->pipes;
    if (r == CG_OK && (desc->max_input.width || desc->max_output.width))
        r = cg_pass_resize(p, desc->max_input, desc->max_output);
    if (r != CG_OK) {
        cg_log(ctx, "post: pass %d could not be made: %s", (int)desc->kind, cg_result_name(r));
        cg_pass_destroy(p);
        return r;
    }
    *out = p;
    return CG_OK;
}

static void free_work(CgPass *p) {
    for (int i = 0; i < CG_MAX_WORK; i++) cg_img_destroy(p->ctx, &p->work[i]);
    p->max_in = p->max_out = CgExtent{0, 0};
    p->mem.resize_bytes = 0;
}

CgResult cg_pass_resize(CgPass *p, CgExtent max_in, CgExtent max_out) {
    if (!p) return CG_ERR_INVALID;
    free_work(p);
    if (!max_in.width && !max_in.height && !max_out.width && !max_out.height) return CG_OK;   // handed back
    p->max_in = max_in;
    p->max_out = max_out;
    CgResult r = CG_OK;
    switch (p->desc.kind) {
    case CG_PASS_FSR1: r = cg_fsr1_resize(p); break;
    case CG_PASS_SMAA: r = cg_smaa_resize(p); break;
    case CG_PASS_CRT: r = cg_crt_resize(p); break;
    default: break;   // nothing depends on the size
    }
    for (int i = 0; i < CG_MAX_WORK; i++) p->mem.resize_bytes += p->work[i].mem.size;
    if (r != CG_OK) free_work(p);
    return r;
}

CgResult cg_pass_record(CgPass *p, VkCommandBuffer cmd, const CgPassIO *io, const void *params) {
    if (!p || !cmd) return CG_ERR_INVALID;
    char why[192];
    CgResult r = cg_post_validate(p->desc.kind, io, params, why, sizeof why);
    if (r != CG_OK) {
        cg_log(p->ctx, "post: pass %d: %s", (int)p->desc.kind, why);
        return r;
    }
    switch (p->desc.kind) {
    case CG_PASS_FSR1: r = cg_fsr1_record(p, cmd, io, (const CgFsr1Params *)params); break;
    case CG_PASS_SCALE: r = cg_scale_record(p, cmd, io, (const CgScaleParams *)params); break;
    case CG_PASS_SMAA: r = cg_smaa_record(p, cmd, io, (const CgSmaaParams *)params); break;
    case CG_PASS_CRT: r = cg_crt_record(p, cmd, io, (const CgCrtParams *)params); break;
    case CG_PASS_COLOR: r = cg_color_record(p, cmd, io, (const CgColorParams *)params); break;
    case CG_PASS_HDR: r = cg_hdr_record(p, cmd, io, (const CgHdrParams *)params); break;
    default: r = CG_ERR_NOT_IMPLEMENTED;
    }
    if (r == CG_OK) p->stats.records++;
    else if (r == CG_NOOP) p->stats.noops++;
    return r;
}

void cg_pass_destroy(CgPass *p) {
    if (!p) return;
    CgPostContext *ctx = p->ctx;
    free_work(p);
    for (int i = 0; i < 2; i++) cg_img_destroy(ctx, &p->fixed[i]);
    cg_buf_destroy(ctx, &p->staging);
    for (uint32_t i = 0; i < p->pipes; i++)
        if (p->pipe[i]) ctx->vk.vkDestroyPipeline(ctx->device, p->pipe[i], ctx->desc.host_allocator);
    free(p);
}

CgPassMemory cg_pass_memory(const CgPass *p) { return p ? p->mem : CgPassMemory{}; }
CgPassStats cg_pass_stats(const CgPass *p) { return p ? p->stats : CgPassStats{}; }
