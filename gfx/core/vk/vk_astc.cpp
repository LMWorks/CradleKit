// SPDX-License-Identifier: GPL-3.0-or-later
// ASTC on a device without it: gfx/post's transcoder (cradlegfx/transcode.h) behind a small interface, in a file of
// its own because post.h and the core's interface both name a CgImage.
#include <string.h>

#include "cradlegfx/transcode.h"
#include "vk_astc.h"
#include "post/spv/astc_decode_spv.h"
#include "post/spv/bc3_encode_spv.h"
#include "post/spv/bc7_encode_spv.h"

namespace cg {

struct AstcTranscoder {
    CgPostContext *ctx;
    CgTranscoder *t;
};

AstcTranscoder *vk_astc_create(VkInstance inst, VkPhysicalDevice pd, VkDevice dev, uint32_t family,
                               PFN_vkGetInstanceProcAddr gipa, VkPipelineCache cache, bool cache_only, const char **why, bool *permanent) {
    CgPostDeviceDesc d;
    memset(&d, 0, sizeof d);
    d.instance = inst, d.physical_device = pd, d.device = dev, d.queue_family = family;
    d.get_instance_proc_addr = gipa, d.api_version = VK_API_VERSION_1_3;
    d.pipeline_cache = cache;
    d.cache_only = cache_only;
    CgPostContext *ctx = nullptr;
    CgTranscoder *t = nullptr;
    CgResult r = cg_post_context_create(&d, &ctx);
    if (r == CG_OK) r = cg_transcoder_create(ctx, &t);
    if (r != CG_OK) {
        *why = cg_result_name(r);
        *permanent = r == CG_ERR_INVALID || r == CG_ERR_UNSUPPORTED;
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

int vk_astc_to_bc(AstcTranscoder *a, VkCommandBuffer cb, VkBuffer src, uint64_t src_off, uint64_t src_bytes, VkBuffer scratch,
                  uint64_t scratch_bytes, VkBuffer dst, uint64_t dst_bytes, uint32_t w, uint32_t h, uint32_t slices,
                  uint32_t bw, uint32_t bh, int srgb, int bc) {
    CgAstcDecode d = {{src, src_off, src_bytes}, {scratch, 0, scratch_bytes}, {w, h, slices}, bw, bh, srgb};
    return cg_transcode_astc_to_bc(a->t, cb, &d, bc == 7 ? CG_BC7 : CG_BC3, CgBufferRange{dst, 0, dst_bytes}) == CG_OK;
}

uint64_t vk_astc_version(void) {
    static uint64_t v;
    if (!v) {
        uint64_t h = 0xcbf29ce484222325ull;
        auto mix = [&](const uint32_t *p, size_t n) {
            const uint8_t *b = (const uint8_t *)p;
            for (size_t i = 0; i < n; i++) h = (h ^ b[i]) * 0x100000001b3ull;
        };
        mix(astc_decode_spv, sizeof astc_decode_spv), mix(bc3_encode_spv, sizeof bc3_encode_spv);
        mix(bc7_encode_spv, sizeof bc7_encode_spv);
        v = h ? h : 1;
    }
    return v;
}

}   // namespace cg
