// SPDX-License-Identifier: GPL-3.0-or-later
// io/media's back ends against each other on 1080p clips (make_clips.py --bench: bench_h264.mp4, bench_hevc.mp4,
// bench_vp9.webm, bench_av1.mp4; 300 pictures each at 30 a second). Per codec and back end, two ways of taking frames:
//   gpu: the frame as the back end gives it (a VkImage, a D3D11 texture, a CVPixelBuffer, CPU planes for software);
//        for Vulkan the test waits on the host for the frame's semaphore, so "ready" means decoded on the GPU
//   cpu: CPU planes (hardware frames copied down)
// and per picture: wall time, the process's CPU time, and the latency from sending its packet to its frame being
// ready (reordering included: a B-frame stream holds pictures back). One stream at a time, packets sent as fast as the
// decoder takes them. The Vulkan back end runs on a device made as a renderer would (media_vk.h).
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cradleio/cio_media.h"
#include "media_vk.h"
#include "platform.h"

#if defined(_WIN32)
static double cpu_s(void) {
    FILETIME c, e, k, u;
    GetProcessTimes(GetCurrentProcess(), &c, &e, &k, &u);
    return ((double)(((uint64_t)k.dwHighDateTime << 32) | k.dwLowDateTime) +
            (double)(((uint64_t)u.dwHighDateTime << 32) | u.dwLowDateTime)) / 1e7;
}
#else
#include <sys/resource.h>
static double cpu_s(void) {
    struct rusage r;
    getrusage(RUSAGE_SELF, &r);
    return r.ru_utime.tv_sec + r.ru_stime.tv_sec + (r.ru_utime.tv_usec + r.ru_stime.tv_usec) / 1e6;
}
#endif

static int cmp_d(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y;
}

#if MVK_HAVE
static Mvk g_vk;
static int g_have_vk;
#endif

// mode: 0 the back end's own frame, 1 CPU planes, 2 a VkImage on the renderer's device (Vulkan Video's own frames;
// D3D11 textures imported through a shared handle), 3 / 4 the own frame with CIO_MEDIA_REALTIME / CIO_MEDIA_SYNCHRONOUS
static const char *kModes[] = {"gpu", "cpu", "vk", "gpu+rt", "gpu+sync", "vk+rt"};
static int g_reps = 3;   // CIO_MEDIA_BENCH_REPS
static void bench(const char *dir, const char *clip, CioMediaBackend be, int mode) {
    int cpu = mode == 1;
    (void)cpu;
    char path[1200];
    snprintf(path, sizeof path, "%s/%s", dir, clip);
    CioDemux *d;
    if (cio_demux_open_file(path, 0, &d)) { printf("%-16s missing\n", clip); return; }
    CioMediaTrack t;
    cio_demux_track(d, 0, &t);
    CioMediaStreamConfig cfg;
    cio_media_config_from_track(&t, &cfg);
    cfg.order = &be;
    cfg.n_order = 1;
    cfg.output = cpu ? CIO_MEDIA_OUT_CPU : CIO_MEDIA_OUT_GPU;
#if MVK_HAVE
    if ((be == CIO_MB_VULKAN || mode == 2 || mode == 5) && g_have_vk) cfg.vulkan = &g_vk.media;
#endif
    if (mode == 3 || mode == 5) cfg.flags = CIO_MEDIA_REALTIME;
    if (mode == 4) cfg.flags = CIO_MEDIA_SYNCHRONOUS;
    // all packets in memory first: the file is not what is measured
    static CioMediaPacket pk[2048];
    static uint8_t *data[2048];
    int n = 0;
    CioMediaPacket p;
    while (n < 2048 && cio_demux_read(d, &p, NULL) == CIO_MEDIA_OK) {
        data[n] = (uint8_t *)malloc(p.size);
        memcpy(data[n], p.data, p.size);
        pk[n] = p;
        pk[n].data = data[n];
        pk[n].user = (uint64_t)n;
        n++;
    }
    // REPS runs (a fresh stream each), the one with the median wall time reported: the test machines are shared
    typedef struct { double wall, cpu, recv, avg, p95; int frames, fell_back, wrong_kind; } Res;
    Res res[9];
    int reps = g_reps, done = 0;
    for (int rep = 0; rep < reps; rep++) {
        CioMediaStream *s;
        int st = cio_media_open(&cfg, &s);
        if (st) {
            printf("%-16s %-15s %-8s not available (%s)\n", clip, cio_media_backend_name(be), kModes[mode],
                   cio_media_status_name(st));
            break;
        }
        static double sent[2048], lat[2048];
        int frames = 0, fell_back = 0, wrong_kind = 0;
        double recv_ns = 0;
        double c0 = cpu_s();
        uint64_t t0 = plat_now_ns();
        for (int i = 0; i <= n; i++) {
            CioMediaPacket e = {0};
            e.flags = CIO_PKT_EOS;
            const CioMediaPacket *q = i < n ? &pk[i] : &e;
            if (i < n) sent[i] = (double)plat_now_ns();
            for (;;) {
                st = cio_media_send(s, q);
                CioMediaFrame f;
                for (;;) {
                    uint64_t r0 = plat_now_ns();
                    if (cio_media_receive(s, &f) != CIO_MEDIA_OK) break;
                    recv_ns += (double)(plat_now_ns() - r0);
                    if ((mode == 2 || mode == 5) && f.gpu != CIO_GPU_VULKAN) wrong_kind++;
#if MVK_HAVE
                    if (f.gpu == CIO_GPU_VULKAN) {
                        VkSemaphoreWaitInfo wi = {VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO, NULL, 0, 1, &f.g.vk.semaphore, &f.g.vk.wait_value};
                        g_vk.vkWaitSemaphores(g_vk.dev, &wi, 5000000000ull);
                    }
#endif
                    fell_back |= f.backend != be;
                    if (f.user < (uint64_t)n && frames < 2048) lat[frames] = ((double)plat_now_ns() - sent[f.user]) / 1e6;
                    frames++;
                    cio_media_release(s, &f);
                }
                if (st != CIO_MEDIA_AGAIN) break;
            }
        }
        Res *r = &res[done++];
        r->wall = (plat_now_ns() - t0) / 1e9;
        r->cpu = cpu_s() - c0;
        r->frames = frames;
        r->recv = recv_ns;
        r->fell_back = fell_back;
        r->wrong_kind = wrong_kind;
        int nl = frames < 2048 ? frames : 2048;
        qsort(lat, (size_t)nl, sizeof *lat, cmp_d);
        double sum = 0;
        for (int i = 0; i < nl; i++) sum += lat[i];
        r->avg = nl ? sum / nl : 0;
        r->p95 = nl ? lat[nl * 95 / 100] : 0;
        cio_media_close(s);
    }
    if (done) {
        for (int i = 0; i < done; i++)   // sort by wall time; the middle one is reported
            for (int j = i + 1; j < done; j++)
                if (res[j].wall < res[i].wall) { Res t = res[i]; res[i] = res[j]; res[j] = t; }
        Res *r = &res[done / 2];
        int frames = r->frames ? r->frames : 1;
        printf("%-16s %-15s %-8s %4d pictures %7.1f fps %6.2f ms/picture  cpu %6.2f ms/picture  receive %5.2f ms  latency avg %6.2f p95 %6.2f ms%s%s\n",
               clip, cio_media_backend_name(be), kModes[mode], r->frames, r->frames / r->wall, r->wall * 1e3 / frames,
               r->cpu * 1e3 / frames, r->recv / 1e6 / frames, r->avg, r->p95,
               r->fell_back ? "  (fell back to software)" : "", r->wrong_kind ? "  (not as VkImages)" : "");
        fflush(stdout);
    }
    for (int i = 0; i < n; i++) free(data[i]);
    cio_demux_close(d);   // (last: the configuration points into its track)
}

int main(int argc, char **argv) {
    const char *env = getenv("CIO_MEDIA_CLIPS");
    const char *dir = env ? env : "media-clips";
    const char *only = argc > 1 ? argv[1] : NULL;   // a codec name: that clip only
    if (getenv("CIO_MEDIA_BENCH_REPS")) g_reps = atoi(getenv("CIO_MEDIA_BENCH_REPS"));
    if (g_reps < 1 || g_reps > 9) g_reps = 3;
    CioMediaConfig mc;
    memset(&mc, 0, sizeof mc);
    mc.device_hint[CIO_MB_D3D11VA] = getenv("CIO_MEDIA_D3D11_ADAPTER");   // (Vulkan uses media_vk.h's device)
    mc.device_hint[CIO_MB_MEDIA_FOUNDATION] = getenv("CIO_MEDIA_D3D11_ADAPTER");
    cio_media_configure(&mc);
#if MVK_HAVE
    g_have_vk = (cio_media_backends_built() >> CIO_MB_VULKAN & 1) && mvk_open(&g_vk);
    if (g_have_vk)
        printf("b_io_media: Vulkan device %s, decode ops %#x (h264 %d h265 %d av1 %d vp9 %d)\n", g_vk.name, (unsigned)g_vk.dec_ops,
               !!(g_vk.dec_ops & VK_VIDEO_CODEC_OPERATION_DECODE_H264_BIT_KHR), !!(g_vk.dec_ops & VK_VIDEO_CODEC_OPERATION_DECODE_H265_BIT_KHR),
               !!(g_vk.dec_ops & VK_VIDEO_CODEC_OPERATION_DECODE_AV1_BIT_KHR), !!(g_vk.dec_ops & VK_VIDEO_CODEC_OPERATION_DECODE_VP9_BIT_KHR));
#endif
    static const char *clips[] = {"bench_h264.mp4", "bench_hevc.mp4", "bench_vp9.webm", "bench_av1.mp4"};
    uint32_t bes = cio_media_backends_built();
    for (int c = 0; c < 4; c++) {
        if (only && !strstr(clips[c], only)) continue;
        for (int b = CIO_MB_SOFTWARE; b < CIO_MB_COUNT; b++) {
            if (!(bes >> b & 1)) continue;
            bench(dir, clips[c], (CioMediaBackend)b, 0);
            if (b == CIO_MB_SOFTWARE) continue;
            bench(dir, clips[c], (CioMediaBackend)b, 1);
#if MVK_HAVE
            if (g_have_vk && (b == CIO_MB_D3D11VA || b == CIO_MB_MEDIA_FOUNDATION)) bench(dir, clips[c], (CioMediaBackend)b, 2);
#endif
            if (b == CIO_MB_VIDEOTOOLBOX_DIRECT || b == CIO_MB_MEDIA_FOUNDATION) {
                bench(dir, clips[c], (CioMediaBackend)b, 3);
#if MVK_HAVE
                if (g_have_vk && b == CIO_MB_MEDIA_FOUNDATION) bench(dir, clips[c], (CioMediaBackend)b, 5);
#endif
                if (b == CIO_MB_VIDEOTOOLBOX_DIRECT) bench(dir, clips[c], (CioMediaBackend)b, 4);
            }
        }
    }
    return 0;
}
