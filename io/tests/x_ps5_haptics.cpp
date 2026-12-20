// SPDX-License-Identifier: GPL-3.0-or-later
// PS5 probe of the DualSense's waveform haptics through AudioOut2 (io/README.md, "DualSense haptics"): compiled with
// the io tests, never run by them; on a console it runs as a small title (no GPU) linked as the README describes.
//   1. the initial user's pad (scePadOpen, ten tries 100 ms apart); its vibration mode left at the default;
//   2. AudioOut2 by hand, every return code logged: initialise, the context parameters' defaults (dumped), query
//      memory, context, user of the pad's owner, the vibration port (16-bit stereo, 48 kHz);
//   3. a pattern of about 14 s, amplitude at most 0.4 of full scale: 160 Hz on both actuators, 320 Hz, both together,
//      left only, right only, a 40 -> 1250 Hz logarithmic sweep, amplitude steps 0.1 .. 0.4 at 160 Hz; the grain
//      pacing (time per blocking push) is logged per segment;
//   4. port, user and context destroyed; then 2 s through the library's own path (haptics_start, the synthesizer at
//      160 + 320 Hz, 0.2 each; haptics_stop);
//   5. the two-motor path: the compatible mode, the large motor at 100 for 0.4 s, then off; the pad closed.
// A watchdog ends the pattern at 25 s. The log goes to stdout (the kernel log in a CradleKit title) and to
// /data/hapticprobe_log.txt.
#ifdef __PROSPERO__
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "core/ps5_sce.h"
#include "input/ps5/haptics_ps5.h"
#include "platform.h"

using namespace cio::input::ps5;

namespace {

FILE *g_log;
uint64_t g_t0;
const CioAo2Api *A;   // cio_ps5_ao2(), resolved in by_hand

void say(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
void say(const char *fmt, ...) {
    char line[512];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(line, sizeof line, fmt, ap);
    va_end(ap);
    double t = (double)(plat_now_ns() - g_t0) / 1e9;
    printf("hapticprobe %7.3f %s\n", t, line);
    if (g_log) fprintf(g_log, "%7.3f %s\n", t, line), fflush(g_log);
}

const double TAU = 6.283185307179586476925;
const float CAP = 0.4f;                       // of full scale, for every segment
const uint64_t WATCHDOG_NS = 25000000000ull;

struct Segment {
    const char *name;
    double seconds;
    float f1, f2;          // Hz; f2 0 = one sine; sweep: f1 -> f2 logarithmically
    float a1, a2;          // amplitude of each sine (fraction of full scale)
    float left, right;     // channel weights
    int sweep;
};
const Segment k_pattern[] = {
    {"160 Hz both", 2, 160, 0, 0.4f, 0, 1, 1, 0},
    {"320 Hz both", 2, 320, 0, 0.4f, 0, 1, 1, 0},
    {"160 + 320 Hz both", 2, 160, 320, 0.2f, 0.2f, 1, 1, 0},
    {"160 Hz left only", 1, 160, 0, 0.4f, 0, 1, 0, 0},
    {"160 Hz right only", 1, 160, 0, 0.4f, 0, 0, 1, 0},
    {"sweep 40 -> 1250 Hz both", 4, 40, 1250, 0.4f, 0, 1, 1, 1},
    {"160 Hz at 0.1", 0.5, 160, 0, 0.1f, 0, 1, 1, 0},
    {"160 Hz at 0.2", 0.5, 160, 0, 0.2f, 0, 1, 1, 0},
    {"160 Hz at 0.3", 0.5, 160, 0, 0.3f, 0, 1, 1, 0},
    {"160 Hz at 0.4", 0.5, 160, 0, 0.4f, 0, 1, 1, 0},
};

int16_t s16(double x) {
    if (x > CAP) x = CAP;
    if (x < -CAP) x = -CAP;
    return (int16_t)lrint(x * 32767.0);
}

// Runs the pattern on an open port; returns the number of grains that failed.
int play(CioAo2Context ctx, CioAo2Port port, uint64_t deadline) {
    enum { BUFS = 8 };
    static int16_t pcm[BUFS][HAPTICS_GRAIN * 2];
    static const float gain[2] = {1.0f, 1.0f};
    double ph1 = 0, ph2 = 0;
    int bad = 0, k = 0;
    for (const Segment &sg : k_pattern) {
        int grains = (int)(sg.seconds * HAPTICS_RATE / HAPTICS_GRAIN);
        int frames = grains * HAPTICS_GRAIN, at = 0, said = 0, fails = 0;
        uint64_t worst = 0, start = plat_now_ns();
        for (int g = 0; g < grains; g++, k = (k + 1) % BUFS) {
            if (plat_now_ns() > deadline) {
                say("watchdog: pattern stopped in \"%s\"", sg.name);
                return bad;
            }
            int16_t *b = pcm[k];
            for (int i = 0; i < HAPTICS_GRAIN; i++, at++) {
                double f1 = sg.f1;
                if (sg.sweep) f1 = sg.f1 * pow((double)sg.f2 / sg.f1, (double)at / frames);
                // 10 ms ramps at each segment's ends: no click between segments
                double env = fmin(1.0, fmin(at, frames - at) / (0.010 * HAPTICS_RATE));
                double y = env * (sg.a1 * sin(TAU * ph1) + (sg.f2 && !sg.sweep ? sg.a2 * sin(TAU * ph2) : 0));
                ph1 += f1 / HAPTICS_RATE, ph1 -= floor(ph1);
                if (sg.f2 && !sg.sweep) ph2 += sg.f2 / HAPTICS_RATE, ph2 -= floor(ph2);
                b[i * 2] = s16(y * sg.left), b[i * 2 + 1] = s16(y * sg.right);
            }
            CioAo2Pcm p = {b};
            CioAo2Attribute attrs[2] = {{CIO_AO2_ATTR_GAIN, 0, gain, sizeof gain}, {CIO_AO2_ATTR_PCM, 0, &p, sizeof p}};
            uint64_t t = plat_now_ns();
            int rs = A->PortSetAttributes(port, attrs, 2);
            int ra = A->ContextAdvance(ctx);
            int rp = A->ContextPush(ctx, CIO_AO2_PUSH_BLOCKING);
            uint64_t dt = plat_now_ns() - t;
            worst = dt > worst ? dt : worst;
            if (rs < 0 || ra < 0 || rp < 0) {
                fails++, bad++;
                if (said++ < 3)
                    say("  grain %d: attributes %#x advance %#x push %#x", g, (unsigned)rs, (unsigned)ra, (unsigned)rp);
                if (rp < 0) sceKernelUsleep(5333);
            }
        }
        double ms = (double)(plat_now_ns() - start) / 1e6;
        say("segment \"%s\": %d grains in %.1f ms (%.3f ms per grain, %.3f expected; slowest push %.3f ms), %d failed",
            sg.name, grains, ms, ms / grains, 1000.0 * HAPTICS_GRAIN / HAPTICS_RATE, (double)worst / 1e6, fails);
    }
    return bad;
}

void by_hand(int32_t user, uint64_t deadline) {
    if (!(A = cio_ps5_ao2())) {
        say("AudioOut2: not resolved from libSceAudioOut (see the log)");
        return;
    }
    say("sceAudioOut2Initialize %#x", (unsigned)A->Initialize());
    CioAo2ContextParam cp;
    memset(&cp, 0xEE, sizeof cp);
    int r = A->ContextResetParam(&cp);
    const uint32_t *w = (const uint32_t *)&cp;
    say("ContextResetParam %#x: defaults %u %u %u %u %u %#x, reserved %08x %08x %08x %08x %08x %08x %08x %08x %08x %08x",
        (unsigned)r, w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7], w[8], w[9], w[10], w[11], w[12], w[13], w[14],
        w[15]);
    cp.max_ports = 2, cp.max_object_ports = 0, cp.guarantee_object_ports = 0;
    cp.queue_depth = 1, cp.num_grains = HAPTICS_GRAIN, cp.flags = CIO_AO2_CONTEXT_FLAG_MAIN;
    size_t size = 0;
    r = A->ContextQueryMemory(&cp, &size);
    say("ContextQueryMemory %#x: %zu bytes", (unsigned)r, size);
    if (r < 0 || !size) return;
    size_t alloc = (size + 16383) / 16384 * 16384;
    void *mem = aligned_alloc(16384, alloc);
    if (!mem) return say("no memory");
    memset(mem, 0, alloc);
    CioAo2Context ctx = ~0ull;
    r = A->ContextCreate(&cp, mem, alloc, &ctx);
    say("ContextCreate %#x: context %#llx", (unsigned)r, (unsigned long long)ctx);
    if (r >= 0) {
        CioAo2User u = (CioAo2User)~0ull;
        r = A->UserCreate((uint32_t)user, &u);
        say("UserCreate(%d) %#x: user %#llx", (int)user, (unsigned)r, (unsigned long long)u);
        if (r >= 0) {
            CioAo2PortParam pp;
            memset(&pp, 0, sizeof pp);
            pp.port_type = CIO_AO2_PORT_VIBRATION;
            pp.data_format = CIO_AO2_FORMAT_S16 | 2 << CIO_AO2_FORMAT_CHANNELS_SHIFT;
            pp.sampling_freq = HAPTICS_RATE;
            pp.user = u;
            CioAo2Port port = ~0ull;
            r = A->PortCreate(ctx, &pp, &port);
            say("PortCreate(vibration, s16 stereo, 48000) %#x: port %#llx", (unsigned)r, (unsigned long long)port);
            if (r >= 0) {
                say("pattern: %d grains failed", play(ctx, port, deadline));
                say("PortDestroy %#x", (unsigned)A->PortDestroy(port));
            }
            say("UserDestroy %#x", (unsigned)A->UserDestroy(u));
        }
        say("ContextDestroy %#x", (unsigned)A->ContextDestroy(ctx));
    }
    free(mem);
}

}  // namespace

int main(void) {
    g_t0 = plat_now_ns();
    g_log = fopen("/data/hapticprobe_log.txt", "w");
    uint64_t deadline = g_t0 + WATCHDOG_NS;
    int32_t user = -1;
    say("sceUserServiceInitialize %#x", (unsigned)sceUserServiceInitialize(NULL));
    say("sceUserServiceGetInitialUser %#x: user %d", (unsigned)sceUserServiceGetInitialUser(&user), (int)user);
    say("scePadInit %#x", (unsigned)scePadInit());
    int32_t h = -1;
    for (int t = 0; t < 10 && h < 0; t++) {
        h = scePadOpen(user, 0, 0, NULL);
        if (h < 0) sceKernelUsleep(100000);
    }
    say("scePadOpen %#x", (unsigned)h);
    if (h < 0) {
        if (g_log) fclose(g_log);
        return 1;
    }
    by_hand(user, deadline);

    // the library's path, as input_ps5.cpp drives it
    Haptics *hp = haptics_start(user, 0);
    say("haptics_start: %s", hp ? "on" : "failed");
    if (hp) {
        const float v[2][4] = {{0.2f, 160, 0.2f, 320}, {0.2f, 160, 0.2f, 320}};
        for (int i = 0; i < 400 && plat_now_ns() < deadline; i++) {   // 2 s of values every 5 ms
            haptics_set(hp, v);
            sceKernelUsleep(5000);
        }
        say("haptics_failed %d", haptics_failed(hp));
        haptics_stop(hp);
    }

    // the two-motor path still works
    say("scePadSetVibrationMode(compatible) %#x", (unsigned)scePadSetVibrationMode(h, SCE_PAD_VIBRATION_MODE_COMPATIBLE));
    ScePadVibrationParam on = {100, 0}, off = {0, 0};
    say("scePadSetVibration(100, 0) %#x", (unsigned)scePadSetVibration(h, &on));
    sceKernelUsleep(400000);
    say("scePadSetVibration(0, 0) %#x", (unsigned)scePadSetVibration(h, &off));
    say("scePadClose %#x", (unsigned)scePadClose(h));
    say("done");
    if (g_log) fclose(g_log);
    return 0;
}
#else
#include <stdio.h>
int main(void) {
    printf("x_ps5_haptics: a PS5 probe; nothing to do on this host\n");
    return 0;
}
#endif
