// SPDX-License-Identifier: GPL-3.0-or-later
// io/media's Vulkan Video back end on a device the test makes as a renderer would (media_vk.h): the stream decodes on
// that device, its frames are VkImages a graphics-queue copy reads through the frame's timeline semaphore, and the
// copied pictures equal the references of make_clips.py. Windows and Linux with a Vulkan device that decodes video;
// skipped elsewhere.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cradleio/cio_media.h"
#include "media_vk.h"
#include "platform.h"
#include "t.h"

#if MVK_HAVE
static PlatMutex g_qmu = PLAT_MUTEX_INIT;
static int g_locks;
static void qlock(void *u, uint32_t family, uint32_t index) { (void)u; (void)family; (void)index; plat_mutex_lock(&g_qmu); g_locks++; }
static void qunlock(void *u, uint32_t family, uint32_t index) { (void)u; (void)family; (void)index; plat_mutex_unlock(&g_qmu); }

static uint64_t hash_nv12(const uint8_t *p, int w, int h) {
    uint64_t x = 0xcbf29ce484222325ull;
#define FNV(b) (x = (x ^ (uint8_t)(b)) * 0x100000001b3ull)
    for (size_t i = 0; i < (size_t)w * h; i++) FNV(p[i]);
    const uint8_t *uv = p + (size_t)w * h;
    for (int c = 0; c < 2; c++)
        for (int i = 0; i < (w / 2) * (h / 2); i++) FNV(uv[2 * i + c]);
#undef FNV
    return x;
}

typedef struct { long long pts; int w, h; unsigned long long hash; } Ref;

// be: Vulkan Video (VkImages of its own), or a D3D11 back end whose frames are imported into the device
static void run_clip(Mvk *v, const char *dir, const char *clip, CioCodec codec, VkVideoCodecOperationFlagsKHR op,
                     CioMediaBackend be) {
    char path[1200];
    snprintf(path, sizeof path, "%s/%s.ref", dir, clip);
    static Ref ref[4096];
    int nref = 0;
    FILE *rf = fopen(path, "r");
    if (!rf) { printf("  %s: no reference, skipped\n", clip); return; }
    while (nref < 4096 && fscanf(rf, "%lld %d %d %llx", &ref[nref].pts, &ref[nref].w, &ref[nref].h, &ref[nref].hash) == 4) nref++;
    fclose(rf);
    if (!(cio_media_codecs_built() >> codec & 1)) return;
    snprintf(path, sizeof path, "%s/%s", dir, clip);
    CioDemux *d;
    if (cio_demux_open_file(path, 0, &d)) return;
    int vt = -1;
    CioMediaTrack t;
    for (int i = 0; i < cio_demux_track_count(d); i++) {
        cio_demux_track(d, i, &t);
        if (!t.is_audio && vt < 0) vt = i;
        else cio_demux_select(d, i, 0);
    }
    cio_demux_track(d, vt, &t);
    CioMediaStreamConfig cfg;
    cio_media_config_from_track(&t, &cfg);
    CioMediaBackend order = be;
    cfg.order = &order;
    cfg.n_order = 1;
    cfg.output = CIO_MEDIA_OUT_GPU;
    cfg.vulkan = &v->media;
    CioMediaStream *s;
    int st = cio_media_open(&cfg, &s);
    if (be == CIO_MB_VULKAN && !(v->dec_ops & op)) {
        printf("  %-12s the device has no decode operation for it: %s\n", clip, cio_media_status_name(st));
        T_CHECK(st == CIO_MEDIA_ERR_NO_BACKEND);
        cio_demux_close(d);
        return;
    }
    if (be != CIO_MB_VULKAN && st) {
        printf("  %-12s %s: %s\n", clip, cio_media_backend_name(be), cio_media_status_name(st));
        cio_demux_close(d);
        return;
    }
    T_CHECK(st == CIO_MEDIA_OK);
    if (st) { cio_demux_close(d); return; }
    int frames = 0, images = 0, equal = 0, times = 0;
    CioMediaBackend used = CIO_MB_NONE;
    CioMediaPacket p;
    int end = 0;
    while (!end) {
        if (cio_demux_read(d, &p, NULL) != CIO_MEDIA_OK) {
            memset(&p, 0, sizeof p);
            p.flags = CIO_PKT_EOS;
            end = 1;
        }
        while (cio_media_send(s, &p) == CIO_MEDIA_AGAIN) {}
        CioMediaFrame f;
        while (cio_media_receive(s, &f) == CIO_MEDIA_OK) {
            used = f.backend;
            if (f.gpu == CIO_GPU_VULKAN && f.g.vk.image && f.g.vk.semaphore) images++;
            if (frames < nref && mvk_consume(v, s, &f)) {
                if (!frames && getenv("MVK_DUMP")) {
                    const uint8_t *m = (const uint8_t *)v->map;
                    size_t uv = (size_t)f.width * f.height;
                    fprintf(stderr, "first frame %dx%d: Y %u %u %u %u .. %u, UV %u %u %u %u\n", f.width, f.height, m[0], m[1],
                            m[2], m[3], m[uv / 2 + 100], m[uv], m[uv + 1], m[uv + 2], m[uv + 3]);
                }
                equal += hash_nv12((const uint8_t *)v->map, f.width, f.height) == ref[frames].hash;
                times += f.pts == ref[frames].pts;
            }
            frames++;
            cio_media_release(s, &f);
        }
    }
    printf("  %-12s %d pictures, %d VkImages, %d copied on the graphics queue equal, %d times (%s)\n", clip, frames,
           images, equal, times, cio_media_backend_name(used));
    T_CHECK(used == be);
    T_EQ_U64(frames, nref);
    T_EQ_U64(images, nref);
    T_EQ_U64(equal, nref);
    T_EQ_U64(times, nref);
    cio_media_close(s);
    cio_demux_close(d);
}
#endif

int main(void) {
#if MVK_HAVE
    if (!(cio_media_backends_built() >> CIO_MB_VULKAN & 1)) {
        printf("t_io_media_vk: no Vulkan back end in this build, skipped\n");
        return T_DONE();
    }
    const char *env = getenv("CIO_MEDIA_CLIPS");
    const char *dir = env ? env : "media-clips";
    static Mvk v;
    if (!mvk_open(&v)) {
        printf("t_io_media_vk: no Vulkan device with a video decode queue, skipped\n");
        return T_DONE();
    }
    v.media.lock_queue = qlock;
    v.media.unlock_queue = qunlock;
    printf("t_io_media_vk: %s, decode family %u (ops %#x: h264 %d, h265 %d, av1 %d, vp9 %d), graphics family %u\n", v.name,
           v.dec_family, (unsigned)v.dec_ops, !!(v.dec_ops & VK_VIDEO_CODEC_OPERATION_DECODE_H264_BIT_KHR),
           !!(v.dec_ops & VK_VIDEO_CODEC_OPERATION_DECODE_H265_BIT_KHR), !!(v.dec_ops & VK_VIDEO_CODEC_OPERATION_DECODE_AV1_BIT_KHR),
           !!(v.dec_ops & VK_VIDEO_CODEC_OPERATION_DECODE_VP9_BIT_KHR), v.gfx_family);
    uint32_t bes = cio_media_backends_built();
    static const CioMediaBackend kinds[] = {CIO_MB_VULKAN, CIO_MB_D3D11VA, CIO_MB_MEDIA_FOUNDATION};
    for (int k = 0; k < 3; k++) {
        if (!(bes >> kinds[k] & 1)) continue;
        printf(" %s%s\n", cio_media_backend_name(kinds[k]), k ? " (D3D11 textures imported into the VkDevice)" : "");
        run_clip(&v, dir, "h264_aac.mp4", CIO_CODEC_H264, VK_VIDEO_CODEC_OPERATION_DECODE_H264_BIT_KHR, kinds[k]);
        run_clip(&v, dir, "hevc.mp4", CIO_CODEC_HEVC, VK_VIDEO_CODEC_OPERATION_DECODE_H265_BIT_KHR, kinds[k]);
        run_clip(&v, dir, "vp9.webm", CIO_CODEC_VP9, VK_VIDEO_CODEC_OPERATION_DECODE_VP9_BIT_KHR, kinds[k]);
        run_clip(&v, dir, "av1.mp4", CIO_CODEC_AV1, VK_VIDEO_CODEC_OPERATION_DECODE_AV1_BIT_KHR, kinds[k]);
    }
    printf("t_io_media_vk: the decoder took the renderer's queue lock %d times\n", g_locks);
    T_CHECK(g_locks > 0);
#else
    printf("t_io_media_vk: no Vulkan loader on this target, skipped\n");
#endif
    return T_DONE();
}
