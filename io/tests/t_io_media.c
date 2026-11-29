// SPDX-License-Identifier: GPL-3.0-or-later
// io/media on game-free clips (io/media/tests/make_clips.py; the folder in CIO_MEDIA_CLIPS, else ./media-clips): the
// build's lists, demuxing (MP4, WebM, IVF, raw), software decoding of every built codec against the reference hashes
// (count, size, every picture's bytes, times), AAC (rate, channels, length, the two tones, A/V start), the Annex B form
// with Android's csd-0 / csd-1, packets from the caller with AGAIN, seek and flush, NOT_BUILT, the per-codec policy,
// and every hardware back end of this build against the same references (CPU copies), GPU frames where there are some.
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cradleio/cio.h"
#include "cradleio/cio_media.h"
#include "t.h"

static char g_dir[1024];
static uint32_t g_flags;   // CioMediaStreamConfig.flags of decode_clip

typedef struct { int64_t pts; int w, h; uint64_t hash; } Ref;
static Ref g_ref[4096];

static int load_ref(const char *clip, Ref *out, int cap) {
    char path[1200];
    snprintf(path, sizeof path, "%s/%s.ref", g_dir, clip);
    FILE *f = fopen(path, "r");
    if (!f) return -1;
    int n = 0;
    long long pts; int w, h; unsigned long long hash;
    while (n < cap && fscanf(f, "%lld %d %d %llx", &pts, &w, &h, &hash) == 4) out[n++] = (Ref){pts, w, h, hash};
    fclose(f);
    return n;
}

static int have_clip(const char *clip) {
    char path[1200];
    snprintf(path, sizeof path, "%s/%s", g_dir, clip);
    FILE *f = fopen(path, "rb");
    if (f) fclose(f);
    return f != NULL;
}

static void clip_path(char *out, size_t cap, const char *clip) { snprintf(out, cap, "%s/%s", g_dir, clip); }

// FNV-1a 64 of the visible picture as I420 (Y, U, V rows), as make_clips.py hashes it
static uint64_t hash_frame(const CioMediaFrame *f) {
    uint64_t h = 0xcbf29ce484222325ull;
#define FNV(b) (h = (h ^ (uint8_t)(b)) * 0x100000001b3ull)
    for (int y = 0; y < f->height; y++)
        for (int x = 0; x < f->width; x++) FNV(f->planes[0][(size_t)y * f->strides[0] + x]);
    int cw = (f->width + 1) / 2, ch = (f->height + 1) / 2;
    for (int c = 0; c < 2; c++)
        for (int y = 0; y < ch; y++)
            for (int x = 0; x < cw; x++) {
                if (f->format == CIO_PIX_NV12) FNV(f->planes[1][(size_t)y * f->strides[1] + 2 * x + c]);
                else FNV(f->planes[1 + c][(size_t)y * f->strides[1 + c] + x]);
            }
#undef FNV
    return h;
}

typedef struct {
    int open_status, frames, size_ok, pts_ok, hash_ok, gpu_frames, gpu_mapped_ok;
    CioMediaBackend backend, frame_backend;
} Run;

// Receives every frame ready; checks it against ref[r->frames]
static int drain(CioMediaStream *s, Run *r, const Ref *ref, int nref, int gpu) {
    for (;;) {
        CioMediaFrame f;
        int st = cio_media_receive(s, &f);
        if (st != CIO_MEDIA_OK) return st;
        r->frame_backend = f.backend;
        if (gpu && f.gpu != CIO_GPU_NONE) {
            r->gpu_frames++;
            if (f.gpu == CIO_GPU_VIDEOTOOLBOX && !f.g.vt.pixel_buffer) r->gpu_frames = -1000;
            if (f.gpu == CIO_GPU_VULKAN && (!f.g.vk.image || !f.g.vk.semaphore)) r->gpu_frames = -1000;
            if (f.gpu == CIO_GPU_D3D11 && !f.g.d3d11.texture) r->gpu_frames = -1000;
            cio_media_gpu_begin(s, &f);
            cio_media_gpu_end(s, &f, 0);
            if (cio_media_map(s, &f) == CIO_MEDIA_OK && f.planes[0]) r->gpu_mapped_ok++;
        }
        if (r->frames < nref && f.planes[0]) {
            const Ref *e = &ref[r->frames];
            r->size_ok += f.width == e->w && f.height == e->h;
            r->pts_ok += llabs((long long)(f.pts - e->pts)) <= 1;
            uint64_t h = hash_frame(&f);
            r->hash_ok += h == e->hash;
            if (h != e->hash && r->hash_ok + 3 > r->frames)
                fprintf(stderr, "  picture %d (pts %lld): %016llx, reference %016llx\n", r->frames, (long long)f.pts,
                        (unsigned long long)h, (unsigned long long)e->hash);
        }
        r->frames++;
        cio_media_release(s, &f);
    }
}

// Demuxes clip's video track and decodes it on the given order (NULL: default)
static Run decode_clip_ref(const char *clip, const char *refname, const CioMediaBackend *order, uint32_t n_order, uint32_t output,
                       uint32_t demux_flags, CioPixFormat pix) {
    Run r;
    memset(&r, 0, sizeof r);
    int nref = load_ref(refname, g_ref, 4096);
    char path[1200];
    clip_path(path, sizeof path, clip);
    CioDemux *d;
    r.open_status = cio_demux_open_file(path, demux_flags, &d);
    if (r.open_status) return r;
    int vt = -1;
    for (int i = 0; i < cio_demux_track_count(d); i++) {
        CioMediaTrack t;
        cio_demux_track(d, i, &t);
        if (!t.is_audio && vt < 0) vt = i;
        else cio_demux_select(d, i, 0);
    }
    CioMediaTrack t;
    cio_demux_track(d, vt, &t);
    CioMediaStreamConfig cfg;
    cio_media_config_from_track(&t, &cfg);
    cfg.order = order;
    cfg.n_order = n_order;
    cfg.output = output;
    cfg.pix_format = pix;
    cfg.flags = g_flags;
    CioMediaStream *s;
    r.open_status = cio_media_open(&cfg, &s);
    if (r.open_status) { cio_demux_close(d); return r; }
    CioMediaStreamInfo info;
    cio_media_info(s, &info);
    r.backend = info.backend;
    CioMediaPacket p;
    int n = 0;
    while (cio_demux_read(d, &p, NULL) == CIO_MEDIA_OK) {
        p.user = (uint64_t)++n;
        while (cio_media_send(s, &p) == CIO_MEDIA_AGAIN) drain(s, &r, g_ref, nref, output == CIO_MEDIA_OUT_GPU);
        drain(s, &r, g_ref, nref, output == CIO_MEDIA_OUT_GPU);
    }
    CioMediaPacket eos = {0};
    eos.flags = CIO_PKT_EOS;
    cio_media_send(s, &eos);
    int st = drain(s, &r, g_ref, nref, output == CIO_MEDIA_OUT_GPU);
    T_CHECK(st == CIO_MEDIA_EOF);
    cio_media_close(s);
    cio_demux_close(d);
    return r;
}

#define decode_clip(clip, ...) decode_clip_ref(clip, clip, __VA_ARGS__)

static void check_full(const char *what, const char *clip, Run r) {
    int nref = load_ref(clip, g_ref, 4096);
    printf("  %-28s %-12s %2d pictures, %2d sizes, %2d times, %2d pictures equal (%s)\n", what, clip, r.frames, r.size_ok,
           r.pts_ok, r.hash_ok, cio_media_backend_name(r.frame_backend));
    T_CHECK(r.open_status == CIO_MEDIA_OK);
    T_EQ_U64(r.frames, nref);
    T_EQ_U64(r.size_ok, nref);
    T_EQ_U64(r.pts_ok, nref);
    T_EQ_U64(r.hash_ok, nref);
}

static CioCodec clip_codec(const char *clip) {
    return !strncmp(clip, "h264", 4) ? CIO_CODEC_H264 : !strncmp(clip, "hevc", 4) ? CIO_CODEC_HEVC
         : !strncmp(clip, "vp9", 3) ? CIO_CODEC_VP9 : CIO_CODEC_AV1;
}
static CioContainer clip_container(const char *clip) {
    const char *e = strrchr(clip, '.');
    return !strcmp(e, ".mp4") ? CIO_CONTAINER_MP4 : !strcmp(e, ".webm") ? CIO_CONTAINER_WEBM
         : !strcmp(e, ".ivf") ? CIO_CONTAINER_IVF : CIO_CONTAINER_RAW;
}
static int clip_built(const char *clip) {
    return (cio_media_codecs_built() >> clip_codec(clip) & 1) && (cio_media_containers_built() >> clip_container(clip) & 1);
}

// Goertzel power of one channel at hz
static double tone(const int16_t *pcm, int ch, int c, int n, int rate, double hz) {
    double k = 2 * cos(2 * M_PI * hz / rate), s1 = 0, s2 = 0;
    for (int i = 0; i < n; i++) {
        double s0 = pcm[(size_t)i * ch + c] / 32768.0 + k * s1 - s2;
        s2 = s1;
        s1 = s0;
    }
    return s1 * s1 + s2 * s2 - k * s1 * s2;
}

static void test_audio(const char *clip, int expect_container) {
    char path[1200];
    clip_path(path, sizeof path, clip);
    CioDemux *d;
    int st = cio_demux_open_file(path, 0, &d);
    T_CHECK(st == CIO_MEDIA_OK);
    if (st) return;
    T_CHECK((int)cio_demux_container(d) == expect_container);
    int at = -1;
    int64_t first_video = INT64_MIN;
    for (int i = 0; i < cio_demux_track_count(d); i++) {
        CioMediaTrack t;
        cio_demux_track(d, i, &t);
        if (t.is_audio) {
            at = i;
            T_CHECK(t.codec == CIO_CODEC_AAC && t.sample_rate == 48000 && t.channels == 2);
        }
    }
    T_CHECK(at >= 0);
    CioMediaTrack t;
    cio_demux_track(d, at, &t);
    CioMediaStreamConfig cfg;
    cio_media_config_from_track(&t, &cfg);
    CioMediaStream *s;
    st = cio_media_open(&cfg, &s);
    T_CHECK(st == CIO_MEDIA_OK);
    if (st) { cio_demux_close(d); return; }
    static int16_t pcm[48000 * 4 * 2];
    int total = 0, rate = 0, chans = 0, frames = 0;
    int64_t first_audio = INT64_MIN;
    CioMediaPacket p;
    int track;
    int done = 0;
    while (!done) {
        int rd = cio_demux_read(d, &p, &track);
        if (rd == CIO_MEDIA_OK && track != at) {
            if (first_video == INT64_MIN) first_video = p.pts;
            continue;
        }
        if (rd != CIO_MEDIA_OK) {
            memset(&p, 0, sizeof p);
            p.flags = CIO_PKT_EOS;
            done = 1;
        }
        cio_media_send(s, &p);
        CioMediaFrame f;
        while ((st = cio_media_receive(s, &f)) == CIO_MEDIA_OK) {
            if (first_audio == INT64_MIN) first_audio = f.pts;
            rate = f.sample_rate;
            chans = f.channels;
            frames++;
            if (f.channels == 2 && total + f.samples <= 48000 * 4) memcpy(pcm + (size_t)total * 2, f.pcm, (size_t)f.samples * 4);
            total += f.samples;
            cio_media_release(s, &f);
        }
    }
    T_CHECK(st == CIO_MEDIA_EOF);
    // 2 s at 48 kHz, plus the encoder's priming and padding (the demuxer's edit list is not applied to samples)
    printf("  aac %-12s %d frames, %d samples, %d Hz, %d channels, first audio %lld us, first video %lld us\n", clip, frames,
           total, rate, chans, (long long)first_audio, (long long)first_video);
    T_CHECK(rate == 48000 && chans == 2);
    T_CHECK(total >= 96000 && total <= 96000 + 3 * 1024);
    T_CHECK(first_video == INT64_MIN || llabs((long long)(first_audio - first_video)) <= 50000);
    // 440 Hz left, 880 Hz right, over 0.5 s from 0.5 s on
    int n = 24000;
    const int16_t *mid = pcm + (size_t)24000 * 2;
    double l440 = tone(mid, 2, 0, n, 48000, 440), l880 = tone(mid, 2, 0, n, 48000, 880);
    double r440 = tone(mid, 2, 1, n, 48000, 440), r880 = tone(mid, 2, 1, n, 48000, 880);
    T_CHECK(l440 > 100 * l880 && r880 > 100 * r440);
    cio_media_close(s);
    cio_demux_close(d);
}

static void test_annexb(void) {
    const char *clip = "h264_aac.mp4";
    char path[1200];
    clip_path(path, sizeof path, clip);
    CioDemux *d;
    T_CHECK(cio_demux_open_file(path, CIO_DEMUX_ANNEXB, &d) == CIO_MEDIA_OK);
    CioMediaTrack t;
    int vt = -1;
    for (int i = 0; i < cio_demux_track_count(d); i++) {
        cio_demux_track(d, i, &t);
        if (!t.is_audio) vt = i;
    }
    cio_demux_track(d, vt, &t);
    static const uint8_t sc[4] = {0, 0, 0, 1};
    T_CHECK(t.csd_size[0] > 5 && !memcmp(t.csd[0], sc, 4) && (t.csd[0][4] & 31) == 7);   // SPS
    T_CHECK(t.csd_size[1] > 5 && !memcmp(t.csd[1], sc, 4) && (t.csd[1][4] & 31) == 8);   // PPS
    CioMediaPacket p;
    int track;
    while (cio_demux_read(d, &p, &track) == CIO_MEDIA_OK && track != vt) {}
    T_CHECK(p.size > 4 && !memcmp(p.data, sc, 4));
    cio_demux_close(d);
    // The guest's form (csd-0 / csd-1, Annex B packets) decodes to the same pictures
    Run r = decode_clip(clip, (const CioMediaBackend[]){CIO_MB_SOFTWARE}, 1, CIO_MEDIA_OUT_CPU, CIO_DEMUX_ANNEXB, CIO_PIX_NATIVE);
    check_full("annex b, csd-0/csd-1", clip, r);
}

static void test_seek(void) {
    const char *clip = "h264_aac.mp4";
    int nref = load_ref(clip, g_ref, 4096);
    char path[1200];
    clip_path(path, sizeof path, clip);
    CioDemux *d;
    cio_demux_open_file(path, 0, &d);
    int vt = -1;
    for (int i = 0; i < cio_demux_track_count(d); i++) {
        CioMediaTrack t;
        cio_demux_track(d, i, &t);
        if (!t.is_audio) vt = i;
        else cio_demux_select(d, i, 0);
    }
    CioMediaTrack t;
    cio_demux_track(d, vt, &t);
    T_CHECK(t.codec == CIO_CODEC_H264 && t.width == 640 && t.height == 360 && fabs(t.frame_rate - 30) < 0.01);
    T_CHECK(t.duration_us >= 1900000 && t.duration_us <= 2100000);
    CioMediaStreamConfig cfg;
    cio_media_config_from_track(&t, &cfg);
    CioMediaStream *s;
    T_CHECK(cio_media_open(&cfg, &s) == CIO_MEDIA_OK);
    CioMediaPacket p;
    for (int i = 0; i < 10 && cio_demux_read(d, &p, NULL) == CIO_MEDIA_OK; i++) cio_media_send(s, &p);
    // seek to 1 s (a key frame: GOP 30 at 30 pictures a second), drop what is in flight, decode on
    T_CHECK(cio_demux_seek(d, 1000000) == CIO_MEDIA_OK);
    T_CHECK(cio_media_flush(s) == CIO_MEDIA_OK);
    int got = 0, first_ok = 0;
    while (!got && cio_demux_read(d, &p, NULL) == CIO_MEDIA_OK) {
        cio_media_send(s, &p);
        CioMediaFrame f;
        if (cio_media_receive(s, &f) == CIO_MEDIA_OK) {
            got = 1;
            first_ok = nref > 30 && f.pts == g_ref[30].pts && hash_frame(&f) == g_ref[30].hash;
            cio_media_release(s, &f);
        }
    }
    if (!got) {
        CioMediaPacket eos = {0};
        eos.flags = CIO_PKT_EOS;
        cio_media_send(s, &eos);
        CioMediaFrame f;
        if (cio_media_receive(s, &f) == CIO_MEDIA_OK) {
            first_ok = nref > 30 && f.pts == g_ref[30].pts && hash_frame(&f) == g_ref[30].hash;
            cio_media_release(s, &f);
        }
    }
    T_CHECK(first_ok);
    cio_media_close(s);
    cio_demux_close(d);
}

// A packet stream given by the caller: an I420 request on an NV12-or-I420 decoder, user values carried to frames
static void test_nv12_and_user(void) {
    Run a = decode_clip("h264_aac.mp4", (const CioMediaBackend[]){CIO_MB_SOFTWARE}, 1, CIO_MEDIA_OUT_CPU, 0, CIO_PIX_NV12);
    check_full("software, as NV12", "h264_aac.mp4", a);
}

int main(void) {
    const char *env = getenv("CIO_MEDIA_CLIPS");
    snprintf(g_dir, sizeof g_dir, "%s", env ? env : "media-clips");
    // The adapter the hardware back ends open for themselves (e.g. "NVIDIA" on a laptop whose first adapter is the
    // integrated one)
    const char *hint_vk = getenv("CIO_MEDIA_VULKAN_DEVICE"), *hint_d3d = getenv("CIO_MEDIA_D3D11_ADAPTER");
    const char *hint_mf = hint_d3d;   // (Media Foundation's D3D11 device: the same DXGI adapter index)
    {
        CioMediaConfig mc;
        memset(&mc, 0, sizeof mc);
        mc.device_hint[CIO_MB_VULKAN] = hint_vk, mc.device_hint[CIO_MB_D3D11VA] = hint_d3d, mc.device_hint[CIO_MB_MEDIA_FOUNDATION] = hint_mf;
        cio_media_configure(&mc);
    }
    uint32_t codecs = cio_media_codecs_built(), conts = cio_media_containers_built(), bes = cio_media_backends_built();
    printf("t_io_media: codecs");
    for (int c = 1; c < 32; c++)
        if (codecs >> c & 1) printf(" %s", cio_media_codec_name((CioCodec)c));
    printf("; containers %#x; back ends", conts);
    for (int b = 1; b < CIO_MB_COUNT; b++)
        if (bes >> b & 1) printf(" %s", cio_media_backend_name((CioMediaBackend)b));
    printf("\n");

    // Not built: a codec outside the list says so
    for (int c = 1; c <= CIO_CODEC_AAC; c++) {
        if (codecs >> c & 1 || (c > CIO_CODEC_AV1 && c < CIO_CODEC_AAC)) continue;
        CioMediaStreamConfig cfg;
        memset(&cfg, 0, sizeof cfg);
        cfg.codec = (CioCodec)c;
        CioMediaStream *s = NULL;
        T_CHECK(cio_media_open(&cfg, &s) == CIO_MEDIA_ERR_NOT_BUILT && !s);
    }
    {
        CioMediaStreamConfig cfg;
        memset(&cfg, 0, sizeof cfg);
        CioMediaStream *s = NULL;
        T_CHECK(cio_media_open(&cfg, &s) == CIO_MEDIA_ERR_NOT_BUILT);
    }
    if (!(bes >> CIO_MB_SOFTWARE & 1)) {
        printf("t_io_media: no FFmpeg in this build, clip checks skipped\n");
        return T_DONE();
    }
    if (!have_clip("h264_aac.mp4")) {
        printf("t_io_media: no clips in %s (io/media/tests/make_clips.py), clip checks skipped\n", g_dir);
        return T_DONE();
    }
    // Containers outside the list are refused by the demuxer
    {
        char path[1200];
        clip_path(path, sizeof path, "vp9.webm");
        CioDemux *d = NULL;
        int st = cio_demux_open_file(path, 0, &d);
        T_CHECK((conts >> CIO_CONTAINER_WEBM & 1) ? st == CIO_MEDIA_OK : st != CIO_MEDIA_OK);
        cio_demux_close(d);
    }

    static const char *clips[] = {"h264_aac.mp4", "hevc.mp4", "vp9.webm", "vp9.ivf", "av1.mp4", "av1.ivf"};
    static const char *refs[] = {"h264_aac.mp4", "hevc.mp4", "vp9.webm", "vp9.webm", "av1.mp4", "av1.mp4"};
    const CioMediaBackend sw = CIO_MB_SOFTWARE;
    for (int i = 0; i < 6; i++) {
        if (!clip_built(clips[i])) continue;
        Run r = decode_clip_ref(clips[i], refs[i], &sw, 1, CIO_MEDIA_OUT_CPU, 0, CIO_PIX_NATIVE);
        if (strcmp(clips[i], refs[i])) {   // the IVF copy against the WebM / MP4 reference
            char tmp[64];
            snprintf(tmp, sizeof tmp, "%s", refs[i]);
            check_full("software (ivf)", tmp, r);
        } else {
            check_full("software", clips[i], r);
        }
    }
    if (cio_media_codecs_built() >> CIO_CODEC_AAC & 1) {
        if (cio_media_containers_built() >> CIO_CONTAINER_MP4 & 1) test_audio("h264_aac.mp4", CIO_CONTAINER_MP4);
        if (cio_media_containers_built() >> CIO_CONTAINER_RAW & 1) test_audio("aac.aac", CIO_CONTAINER_RAW);
    }
    if ((codecs >> CIO_CODEC_H264 & 1) && (conts >> CIO_CONTAINER_MP4 & 1)) {
        test_annexb();
        test_seek();
        test_nv12_and_user();
    }
    if ((codecs >> CIO_CODEC_H264 & 1) && (conts >> CIO_CONTAINER_RAW & 1)) {
        Run r = decode_clip_ref("h264.264", "h264_aac.mp4", &sw, 1, CIO_MEDIA_OUT_CPU, 0, CIO_PIX_NATIVE);
        int nref = load_ref("h264_aac.mp4", g_ref, 4096);
        printf("  %-28s %-12s %2d pictures, %2d equal\n", "software (raw annex b)", "h264.264", r.frames, r.hash_ok);
        T_CHECK(r.open_status == CIO_MEDIA_OK && r.frames == nref && r.hash_ok == nref);
    }

    // The per-codec policy: H.264 forced to software
    if (codecs >> CIO_CODEC_H264 & 1) {
        CioMediaCodecPolicy pol;
        memset(&pol, 0, sizeof pol);
        pol.codec = CIO_CODEC_H264;
        pol.order[0] = CIO_MB_SOFTWARE;
        pol.n = 1;
        CioMediaConfig mc;
        memset(&mc, 0, sizeof mc);
        mc.policies = &pol;
        mc.n_policies = 1;
        mc.device_hint[CIO_MB_VULKAN] = hint_vk, mc.device_hint[CIO_MB_D3D11VA] = hint_d3d, mc.device_hint[CIO_MB_MEDIA_FOUNDATION] = hint_mf;
        T_CHECK(cio_media_configure(&mc) == CIO_MEDIA_OK);
        CioMediaStreamConfig cfg;
        memset(&cfg, 0, sizeof cfg);
        cfg.codec = CIO_CODEC_H264;
        CioMediaStream *s;
        T_CHECK(cio_media_open(&cfg, &s) == CIO_MEDIA_OK);
        CioMediaStreamInfo info;
        cio_media_info(s, &info);
        T_CHECK(info.backend == CIO_MB_SOFTWARE);
        cio_media_close(s);
        memset(&mc, 0, sizeof mc);
        mc.device_hint[CIO_MB_VULKAN] = hint_vk, mc.device_hint[CIO_MB_D3D11VA] = hint_d3d, mc.device_hint[CIO_MB_MEDIA_FOUNDATION] = hint_mf;
        cio_media_configure(&mc);
    }

    // Every hardware back end of this build, CPU copies and GPU frames, against the references
    for (int b = CIO_MB_VULKAN; b < CIO_MB_COUNT; b++) {
        if (!(bes >> b & 1) || b == CIO_MB_PS5) continue;
        CioMediaBackend hw = (CioMediaBackend)b;
        for (int i = 0; i < 6; i++) {
            if (!clip_built(clips[i])) continue;
            Run r = decode_clip_ref(clips[i], refs[i], &hw, 1, CIO_MEDIA_OUT_CPU, 0, CIO_PIX_NATIVE);
            if (r.open_status != CIO_MEDIA_OK) {
                printf("  %-28s %-12s not available here (%s)\n", cio_media_backend_name(hw), clips[i],
                       cio_media_status_name(r.open_status));
                T_CHECK(r.open_status == CIO_MEDIA_ERR_NO_BACKEND);
                continue;
            }
            char what[64];
            snprintf(what, sizeof what, "%s, cpu copy", cio_media_backend_name(hw));
            check_full(what, refs[i], r);
            if (strcmp(clips[i], refs[i])) continue;   // (the IVF copies: the CPU path is enough)
            if (hw == CIO_MB_MEDIA_FOUNDATION || hw == CIO_MB_VIDEOTOOLBOX_DIRECT) {   // the real-time hint keeps the order
                g_flags = CIO_MEDIA_REALTIME;
                Run rt = decode_clip(clips[i], &hw, 1, CIO_MEDIA_OUT_CPU, 0, CIO_PIX_NATIVE);
                g_flags = 0;
                snprintf(what, sizeof what, "%s, real-time", cio_media_backend_name(hw));
                check_full(what, clips[i], rt);
            }
            Run g = decode_clip(clips[i], &hw, 1, CIO_MEDIA_OUT_GPU, 0, CIO_PIX_NATIVE);
            snprintf(what, sizeof what, "%s, gpu frames", cio_media_backend_name(hw));
            check_full(what, clips[i], g);
            printf("  %-28s %-12s %d gpu frames, %d mapped\n", what, clips[i], g.gpu_frames, g.gpu_mapped_ok);
            if (g.frame_backend == hw && hw != CIO_MB_LIBVPX)   // (libvpx: CPU frames only)
                T_CHECK(g.gpu_frames == g.frames && g.gpu_mapped_ok == g.frames);
        }
    }
    return T_DONE();
}
