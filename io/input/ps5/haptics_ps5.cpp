// SPDX-License-Identifier: GPL-3.0-or-later
// DualSense waveform haptics on the PS5 through AudioOut2 (haptics_ps5.h). Per pad:
// - sceAudioOut2Initialize once for the process (already initialised or not ready yet are both fine);
// - a context in our own memory: two ports at most, no object ports, one grain of 256 frames queued, the MAIN flag;
// - a user for the pad owner's user id, and a port of the vibration type on it: 16-bit stereo at 48 kHz, left channel
//   the left actuator, right the right;
// - a feeder thread: per grain, the synthesizer's 256 frames, the port's GAIN (1.0 per channel) and PCM attributes,
//   ContextAdvance, then a blocking ContextPush, which paces the loop at one grain (5.33 ms).
// The pad stays in its ADVANCED vibration mode while the port plays (the two-motor COMPATIBLE mode is what turns the
// waveform off); input_ps5.cpp sets the mode and owns the fallback. The functions come from cio_ps5_ao2 (below), not
// from imports: ps5_sce.h says why. Every return code is logged so a run tells what the console accepts.
#ifdef __PROSPERO__
#include "input/ps5/haptics_ps5.h"

#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#include "core/cio_internal.h"
#include "core/ps5_sce.h"
#include "input/haptic_synth.h"

namespace cio::input::ps5 {

namespace {
enum { BUFFERS = 4, FAIL_LIMIT = 40, MEM_ALIGN = 16384 };   // buffers kept alive well past the one queued grain
const uint64_t INVALID = ~0ull;

int g_init_rc = 1;   // sceAudioOut2Initialize's result, 1 before the first call
const CioAo2Api *ao2;  // set before any Haptics exists (haptics_start)
}  // namespace

struct Haptics {
    CioHapticSynth synth;
    CioAo2Context ctx;
    CioAo2User user;
    CioAo2Port port;
    void *mem;
    PlatThread *thread;
    volatile int32_t run, failed, drain;   // drain: end once the output has faded to silence
    int pad;
    uint64_t grains, failures;
    int16_t pcm[BUFFERS][HAPTICS_GRAIN * HAPTICS_CHANNELS];
};

namespace {

void feeder(void *arg) {
    Haptics *h = (Haptics *)arg;
    plat_thread_priority(PLAT_PRIO_HIGHEST);
    static const float gain[HAPTICS_CHANNELS] = {1.0f, 1.0f};   // the synthesizer applies the level
    int fails = 0, said = 0;
    for (unsigned k = 0; __atomic_load_n(&h->run, __ATOMIC_ACQUIRE); k = (k + 1) % BUFFERS) {
        if (__atomic_load_n(&h->drain, __ATOMIC_ACQUIRE) && cio_hsynth_silent(&h->synth)) break;
        int16_t *buf = h->pcm[k];
        cio_hsynth_render_s16(&h->synth, buf, HAPTICS_GRAIN, HAPTICS_CHANNELS, 0, 1);
        CioAo2Pcm pcm = {buf};
        CioAo2Attribute attrs[2] = {{CIO_AO2_ATTR_GAIN, 0, gain, sizeof gain}, {CIO_AO2_ATTR_PCM, 0, &pcm, sizeof pcm}};
        int rs = ao2->PortSetAttributes(h->port, attrs, 2);
        int ra = ao2->ContextAdvance(h->ctx);
        int rp = ao2->ContextPush(h->ctx, CIO_AO2_PUSH_BLOCKING);
        if (rs < 0 || ra < 0 || rp < 0) {
            h->failures++;
            if (!said) {
                said = 1;
                cio::log("input: PS5 pad %d haptics: grain %llu failed (attributes %#x, advance %#x, push %#x)",
                         h->pad + 1, (unsigned long long)h->grains, (unsigned)rs, (unsigned)ra, (unsigned)rp);
            }
            if (++fails >= FAIL_LIMIT) {
                cio::log("input: PS5 pad %d haptics: %d grains in a row failed, back to two motors", h->pad + 1, fails);
                __atomic_store_n(&h->failed, 1, __ATOMIC_RELEASE);
                return;
            }
            if (rp < 0) sceKernelUsleep(5333);   // a push that failed did not wait for the grain
            continue;
        }
        fails = 0;
        h->grains++;
    }
}

void undo(Haptics *h) {
    if (h->port != INVALID) {
        int r = ao2->PortDestroy(h->port);
        if (r < 0) cio::log("input: PS5 pad %d haptics: port destroy %#x", h->pad + 1, (unsigned)r);
    }
    if (h->user != (CioAo2User)INVALID) {
        int r = ao2->UserDestroy(h->user);
        if (r < 0) cio::log("input: PS5 pad %d haptics: user destroy %#x", h->pad + 1, (unsigned)r);
    }
    if (h->ctx != INVALID) {
        int r = ao2->ContextDestroy(h->ctx);
        if (r < 0) cio::log("input: PS5 pad %d haptics: context destroy %#x", h->pad + 1, (unsigned)r);
    }
    free(h->mem);
    free(h);
}

}  // namespace

Haptics *haptics_start(int32_t user_id, int pad) {
    if (!ao2 && !(ao2 = cio_ps5_ao2())) {
        cio::log("input: PS5 pad %d haptics: no AudioOut2 functions", pad + 1);
        return NULL;
    }
    if (g_init_rc == 1) {
        g_init_rc = ao2->Initialize();
        cio::log("input: PS5 AudioOut2 initialise %#x", (unsigned)g_init_rc);
    }
    if (g_init_rc < 0 && g_init_rc != CIO_AO2_ERROR_ALREADY_INITIALISED && g_init_rc != CIO_AO2_ERROR_NOT_READY) {
        cio::log("input: PS5 pad %d haptics: no AudioOut2 (%#x)", pad + 1, (unsigned)g_init_rc);
        return NULL;
    }
    Haptics *h = (Haptics *)calloc(1, sizeof *h);
    if (!h) return NULL;
    h->ctx = h->port = INVALID;
    h->user = (CioAo2User)INVALID;
    h->pad = pad;
    cio_hsynth_init(&h->synth, HAPTICS_RATE, 0);

    CioAo2ContextParam cp;
    memset(&cp, 0, sizeof cp);
    int r = ao2->ContextResetParam(&cp);
    cp.max_ports = 2, cp.max_object_ports = 0, cp.guarantee_object_ports = 0;
    cp.queue_depth = 1, cp.num_grains = HAPTICS_GRAIN, cp.flags = CIO_AO2_CONTEXT_FLAG_MAIN;
    size_t size = 0;
    int rq = r < 0 ? r : ao2->ContextQueryMemory(&cp, &size);
    if (r < 0 || rq < 0 || !size) {
        cio::log("input: PS5 pad %d haptics: context parameters (reset %#x, query %#x, %zu bytes)", pad + 1,
                 (unsigned)r, (unsigned)rq, size);
        undo(h);
        return NULL;
    }
    size_t alloc = (size + MEM_ALIGN - 1) / MEM_ALIGN * MEM_ALIGN;
    h->mem = aligned_alloc(MEM_ALIGN, alloc);
    if (!h->mem) {
        cio::log("input: PS5 pad %d haptics: no memory for the context (%zu bytes)", pad + 1, alloc);
        undo(h);
        return NULL;
    }
    memset(h->mem, 0, alloc);
    r = ao2->ContextCreate(&cp, h->mem, alloc, &h->ctx);
    if (r < 0) {
        cio::log("input: PS5 pad %d haptics: context create %#x (%zu bytes)", pad + 1, (unsigned)r, alloc);
        h->ctx = INVALID;
        undo(h);
        return NULL;
    }
    r = ao2->UserCreate((uint32_t)user_id, &h->user);
    if (r < 0) {
        cio::log("input: PS5 pad %d haptics: user create for user %d %#x", pad + 1, (int)user_id, (unsigned)r);
        h->user = (CioAo2User)INVALID;
        undo(h);
        return NULL;
    }
    CioAo2PortParam pp;
    memset(&pp, 0, sizeof pp);
    pp.port_type = CIO_AO2_PORT_VIBRATION;
    pp.data_format = CIO_AO2_FORMAT_S16 | HAPTICS_CHANNELS << CIO_AO2_FORMAT_CHANNELS_SHIFT;
    pp.sampling_freq = HAPTICS_RATE;
    pp.flags = 0;
    pp.user = h->user;
    r = ao2->PortCreate(h->ctx, &pp, &h->port);
    if (r < 0) {
        cio::log("input: PS5 pad %d haptics: vibration port create %#x", pad + 1, (unsigned)r);
        h->port = INVALID;
        undo(h);
        return NULL;
    }
    h->run = 1;
    h->thread = plat_thread_new_ex(feeder, h, "pad-haptics", 256u << 10);
    if (!h->thread) {
        cio::log("input: PS5 pad %d haptics: no feeder thread", pad + 1);
        undo(h);
        return NULL;
    }
    cio::log("input: PS5 pad %d haptics on: AudioOut2 vibration port for user %d (context %zu bytes)", pad + 1,
             (int)user_id, alloc);
    return h;
}

void haptics_set(Haptics *h, const float v[2][4]) { cio_hsynth_set(&h->synth, v); }

int haptics_failed(const Haptics *h) { return __atomic_load_n(&h->failed, __ATOMIC_ACQUIRE); }

void haptics_stop(Haptics *h) {
    if (!h) return;
    // fade out first (one ramp, a couple of grains) so the coils do not click when the port goes
    static const float zero[2][4] = {{0, 160, 0, 320}, {0, 160, 0, 320}};
    cio_hsynth_set(&h->synth, zero);
    __atomic_store_n(&h->drain, 1, __ATOMIC_RELEASE);
    if (!plat_thread_join_ns(h->thread, 50000000ull)) {
        __atomic_store_n(&h->run, 0, __ATOMIC_RELEASE);
        plat_thread_join(h->thread);   // at most one blocking push (a grain) away
    }
    cio::log("input: PS5 pad %d haptics off (%llu grains, %llu failed)", h->pad + 1, (unsigned long long)h->grains,
             (unsigned long long)h->failures);
    undo(h);
}

}  // namespace cio::input::ps5

extern "C" const CioAo2Api *cio_ps5_ao2(void) {
    static PlatMutex mu = PLAT_MUTEX_INIT;
    static CioAo2Api api;
    static int state;   // 0 not tried, 1 resolved, -1 missing
    cio::Lock l(&mu);
    if (state) return state > 0 ? &api : NULL;
    state = -1;
    static const struct { const char *name; uintptr_t fn; } members[] = {
#define M(n) {"sceAudioOut2" #n, (uintptr_t)&sceAudioOut2##n}
        M(Initialize), M(ContextResetParam), M(ContextQueryMemory), M(ContextCreate), M(ContextDestroy),
        M(ContextAdvance), M(ContextPush), M(UserCreate), M(UserDestroy), M(PortCreate), M(PortDestroy),
        M(PortSetAttributes),
#undef M
    };
    for (const auto &m : members) {
        volatile uintptr_t p = m.fn;
        if (!p) {
            cio::log("input: PS5 AudioOut2: %s unresolved (title link needs libSceAudioOut2)", m.name);
            return NULL;
        }
    }
    api = {
        sceAudioOut2Initialize,
        sceAudioOut2ContextResetParam,
        sceAudioOut2ContextQueryMemory,
        sceAudioOut2ContextCreate,
        sceAudioOut2ContextDestroy,
        sceAudioOut2ContextAdvance,
        sceAudioOut2ContextPush,
        sceAudioOut2UserCreate,
        sceAudioOut2UserDestroy,
        sceAudioOut2PortCreate,
        sceAudioOut2PortDestroy,
        sceAudioOut2PortSetAttributes,
    };
    state = 1;
    cio::log("input: PS5 AudioOut2 imported from libSceAudioOut2");
    return &api;
}
#endif   // __PROSPERO__
