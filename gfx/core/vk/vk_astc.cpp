// SPDX-License-Identifier: GPL-3.0-or-later
// ASTC on a device without it: gfx/post's transcoder (cradlegfx/transcode.h) behind a small interface, in a file of
// its own because post.h and the core's interface both name a CgImage.
#include <string.h>

#include "cradlegfx/transcode.h"
#include "vk_astc.h"

namespace cg {

struct AstcTranscoder {
    CgPostContext *ctx;
    CgTranscoder *t;
};

AstcTranscoder *vk_astc_create(VkInstance inst, VkPhysicalDevice pd, VkDevice dev, uint32_t family,
                               PFN_vkGetInstanceProcAddr gipa, const char **why) {
    CgPostDeviceDesc d;
    memset(&d, 0, sizeof d);
    d.instance = inst, d.physical_device = pd, d.device = dev, d.queue_family = family;
    d.get_instance_proc_addr = gipa, d.api_version = VK_API_VERSION_1_3;
    CgPostContext *ctx = nullptr;
    CgTranscoder *t = nullptr;
    CgResult r = cg_post_context_create(&d, &ctx);
    if (r == CG_OK) r = cg_transcoder_create(ctx, &t);
    if (r != CG_OK) {
        *why = cg_result_name(r);
        if (ctx) cg_post_context_destroy(ctx);
        return nullptr;
    }
    return new AstcTranscoder{ctx, t};
}

void vk_astc_destroy(AstcTranscoder *a) {
    if (!a) return;
    cg_transcoder_destroy(a->t);
    cg_post_context_destroy(a->ctx);
    delete a;
}

int vk_astc_decode(AstcTranscoder *a, VkCommandBuffer cb, VkBuffer src, uint64_t src_off, uint64_t src_bytes, VkBuffer dst,
                   uint64_t dst_bytes, uint32_t w, uint32_t h, uint32_t slices, uint32_t bw, uint32_t bh, int srgb) {
    CgAstcDecode d = {{src, src_off, src_bytes}, {dst, 0, dst_bytes}, {w, h, slices}, bw, bh, srgb};
    return cg_transcode_astc(a->t, cb, &d) == CG_OK;
}

}   // namespace cg
