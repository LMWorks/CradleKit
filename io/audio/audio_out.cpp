// SPDX-License-Identifier: GPL-3.0-or-later
// Output streams (cio_audio.h CioAudioStream): a single-producer single-consumer ring of float frames that an output
// device drains without taking any lock (an empty ring plays silence and never blocks the producer), the device's
// clock pacing the producer, and the settings the audio component shares. Ported from DKB Recomp
// runtime/audio_mixer.c @ 465a0f1 (ring_pull, sdl_pull, output_open, audio_mixer_fill, the PS5 output) with Orbitals'
// 5.1 choice (runtime/audio/audio_mixer.c @ c7036a4 audio_output_channels).
//
// Pacing: the device's clock paces the producer, as the audio hardware paces the Switch's DSP: one block every block
// period of host time, nudged by at most 5 % toward the target, max(prefill, two device periods), so the queue and
// the delay to the speakers stay there and the two clocks cannot drift apart, without the bursts a large device
// period gave (dkb-pc-recomp #133, #272). Without a device, while stopped and while the device takes nothing (a stall)
// the producer keeps time on its own; what piled up meanwhile is skipped once the device resumes (more than
// QUEUE_SLACK_MS above the target plus the device's request).
//
// Back ends: SDL3's audio stream callback (desktop), one sceAudioOut port shared by every stream (PS5: 48 kHz S16
// stereo in 256-frame grains, one thread summing the streams as SDL mixes its own), none.
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <atomic>

#include "audio/audren_int.h"
#include "core/cio_internal.h"
#if CIO_SDL
#include <SDL3/SDL.h>
#endif
#ifdef __PROSPERO__
#include "core/ps5_sce.h"
#endif

namespace {

// RING_FRAMES holds the longest prefill (500 ms at 48 kHz) and what the producer keeps above it (two device periods)
enum { RING_FRAMES = 32768, TARGET_MAX = RING_FRAMES / 4 * 3, OUT_MAX = 6, QUEUE_SLACK_MS = 40, STALL_MS = 50 };

CioAudioConfig g_cfg = {CIO_AUDIO_OUT_AUTO, 0, 20, 0, NULL, 0};
char g_raw[512];
std::atomic<float> g_volume{1.0f}, g_device_volume{1.0f};
std::atomic<int> g_bg_mute{0}, g_focused{1}, g_channels{0};

int backend(void) {
    if (g_cfg.backend != CIO_AUDIO_OUT_AUTO) return g_cfg.backend;
#ifdef __PROSPERO__
    return CIO_AUDIO_OUT_PS5;
#else
    return CIO_AUDIO_OUT_SDL;
#endif
}

}  // namespace

struct CioAudioStream {
    int rate, channels, block, prefill_frames;
    int device_ok, target, period;
    uint64_t stall_ns;
    float ring[RING_FRAMES * OUT_MAX];
    std::atomic<uint64_t> wr{0}, rd{0}, underruns{0}, overruns{0}, missing_frames{0}, callback_frames{0},
        callback_nonzero{0}, skipped_frames{0};
    std::atomic<int> playing{0};
    int ready;                                  // the consumer's own state: the prefill was reached
    std::atomic<uint64_t> pulled_ns{0};         // the device's last request, 0 before the first
    std::atomic<uint64_t> flush_until{0};
    std::atomic<unsigned> stop_epoch{0};
    unsigned callback_epoch;
#if CIO_SDL
    SDL_AudioStream *sdl;
#endif
    int ps5_slot;
};

extern "C" {

extern int audio_effect_reference_delay;   // audio_effects.c

void cio_audio_configure(const CioAudioConfig *c) {
    g_cfg = *c;
    if (g_cfg.prefill_ms < 0 || g_cfg.prefill_ms > 500) {
        cio::log("audio: prefill %d ms is not 0..500 ms: using 20", g_cfg.prefill_ms);
        g_cfg.prefill_ms = 20;
    }
    cio::copy_str(g_raw, sizeof g_raw, c->raw_path);
    g_cfg.raw_path = g_raw[0] ? g_raw : NULL;
    audio_effect_reference_delay = g_cfg.effect_reference_delay != 0;
}

const CioAudioConfig *audio_config(void) { return &g_cfg; }

void cio_audio_set_volume(float v) { g_volume = v < 0 ? 0 : v > 1 ? 1 : v; }
void cio_audio_set_background_mute(int on) { g_bg_mute = on != 0; }
void cio_audio_set_focus(int focused) { g_focused = focused != 0; }
float audio_host_gain(void) { return g_bg_mute && !g_focused ? 0.0f : g_volume.load(); }

const char *cio_audio_device_name(void) { return "AudioTvOutput"; }
float cio_audio_device_volume(void) { return g_device_volume; }
void cio_audio_device_set_volume(float v) { g_device_volume = isfinite(v) ? v : 0.0f; }

#if CIO_SDL
static PlatMutex g_sdl_audio_mu = PLAT_MUTEX_INIT;
#endif

// The output channels of this run, decided once: 2, 6, or with auto 6 when the default playback device has at least
// six (FL FR C LFE RL RR, the device sink's order and SDL's). IAudioDevice reports the same count to the game, which
// picks its sink layout from it.
int cio_audio_output_channels(void) {
    int n = g_channels;
    if (n) return n;
    if (backend() == CIO_AUDIO_OUT_NONE || g_cfg.channels == 2) n = 2;
    else if (g_cfg.channels == 6) n = 6;
#if CIO_SDL
    else if (backend() == CIO_AUDIO_OUT_SDL) {
        cio::Lock l(&g_sdl_audio_mu);
        SDL_AudioSpec dev = {};
        int inited = SDL_InitSubSystem(SDL_INIT_AUDIO);
        n = inited && SDL_GetAudioDeviceFormat(SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK, &dev, NULL) && dev.channels >= 6 ? 6 : 2;
        if (inited) SDL_QuitSubSystem(SDL_INIT_AUDIO);   // the stream's open initialises it again
        cio::log("audio: channels auto: the default device has %d channels, output %s", dev.channels, n == 6 ? "5.1" : "stereo");
    }
#endif
    else n = 2;   // the console's port is stereo
    int expected = 0;
    return g_channels.compare_exchange_strong(expected, n) ? n : expected;
}

}  // extern "C"

namespace {

// Fills frames from the ring (zeros for what is missing). Lock-free: the device's thread.
void ring_pull(CioAudioStream *m, float *out, uint32_t frames) {
    const int oc = m->channels;
    m->callback_frames += frames;
    unsigned epoch = m->stop_epoch.load(std::memory_order_acquire);
    uint64_t rd = m->rd.load(), wr = m->wr.load(std::memory_order_acquire), have = wr - rd;
    if (epoch != m->callback_epoch) {   // stopped: drop what was queued before the stop
        uint64_t until = m->flush_until.load(std::memory_order_acquire);
        if (until > rd) {
            rd = until < wr ? until : wr;
            m->rd.store(rd, std::memory_order_release);
        }
        have = wr - rd;
        m->callback_epoch = epoch;
        m->ready = 0;
    }
    if (!m->playing.load(std::memory_order_acquire)) {
        memset(out, 0, (size_t)frames * oc * sizeof(float));
        m->ready = 0;
        m->rd.store(wr, std::memory_order_release);
        return;
    }
    // never above the target: the producer stops a little over it, so a longer prefill would not be reached
    uint64_t prefill = (uint64_t)(m->prefill_frames < m->target ? m->prefill_frames : m->target);
    if (prefill < frames) prefill = frames;
    if (prefill > RING_FRAMES) prefill = RING_FRAMES;
    if (!m->ready) {
        if (have < prefill) {
            memset(out, 0, (size_t)frames * oc * sizeof(float));
            return;
        }
        m->ready = 1;
    }
    uint64_t keep = (prefill > (uint64_t)m->target ? prefill : (uint64_t)m->target) + frames;
    uint64_t slack = (uint64_t)m->rate * QUEUE_SLACK_MS / 1000;
    if (have > keep + slack) {   // piled up while the device stalled: skip the oldest, keep target + request
        m->skipped_frames += have - keep;
        rd = wr - keep;
        have = keep;
    }
    uint32_t n = frames < have ? frames : (uint32_t)have;
    uint64_t nonzero = 0;
    for (uint32_t i = 0; i < n; i++) {
        uint64_t k = (rd + i) % RING_FRAMES;
        int sound = 0;
        for (int c = 0; c < oc; c++) sound |= (out[oc * i + c] = m->ring[oc * k + c]) != 0;
        nonzero += sound;
    }
    m->callback_nonzero += nonzero;
    if (n < frames) {
        memset(out + (size_t)oc * n, 0, (size_t)(frames - n) * oc * sizeof(float));
        m->underruns++;
        m->missing_frames += frames - n;
        m->ready = 0;
    }
    m->rd.store(rd + n, std::memory_order_release);
}

void pacing(CioAudioStream *m, int period) {
    m->period = period > 0 ? period : m->block;
    m->target = m->prefill_frames > 2 * m->period ? m->prefill_frames : 2 * m->period;
    if (m->target > TARGET_MAX) m->target = TARGET_MAX;
    uint64_t period_ns = (uint64_t)m->period * 1000000000ull / (uint64_t)m->rate;
    m->stall_ns = 4 * period_ns > STALL_MS * 1000000ull ? 4 * period_ns : STALL_MS * 1000000ull;
}

#if CIO_SDL
void SDLCALL sdl_pull(void *user, SDL_AudioStream *stream, int additional, int) {
    CioAudioStream *m = (CioAudioStream *)user;
    float tmp[OUT_MAX * 1024];
    const uint32_t frame_bytes = (uint32_t)m->channels * sizeof(float);
    m->pulled_ns.store(plat_now_ns(), std::memory_order_release);
    while (additional > 0) {
        uint32_t frames = (uint32_t)additional / frame_bytes;
        if (!frames) break;
        if (frames > 1024) frames = 1024;
        ring_pull(m, tmp, frames);
        if (!SDL_PutAudioStreamData(stream, tmp, (int)(frames * frame_bytes))) break;
        additional -= (int)(frames * frame_bytes);
    }
}

int sdl_open(CioAudioStream *m, CioAudioStreamInfo *info) {
    cio::Lock l(&g_sdl_audio_mu);
    if (!SDL_InitSubSystem(SDL_INIT_AUDIO)) {
        cio::log("audio: SDL audio init failed (%s): no sound", SDL_GetError());
        return 0;
    }
#if defined(__linux__)
    // PipeWire gives a 1024-frame period. Asking for one block per period keeps the delay to the speakers small where
    // the server grants it, unless the player's SDL_AUDIO_DEVICE_SAMPLE_FRAMES says otherwise (default priority).
    char frames[16];
    snprintf(frames, sizeof frames, "%d", m->block);
    SDL_SetHintWithPriority(SDL_HINT_AUDIO_DEVICE_SAMPLE_FRAMES, frames, SDL_HINT_DEFAULT);
#endif
    SDL_AudioSpec spec = {SDL_AUDIO_F32, m->channels, m->rate};
    m->sdl = SDL_OpenAudioDeviceStream(SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK, &spec, sdl_pull, m);
    if (!m->sdl && m->channels != 2) {   // the device refuses 5.1: stereo (the sink downmix is on the mixing side)
        cio::log("audio: 5.1 output refused (%s): trying stereo", SDL_GetError());
        m->channels = spec.channels = 2;
        m->sdl = SDL_OpenAudioDeviceStream(SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK, &spec, sdl_pull, m);
    }
    if (!m->sdl) {
        cio::log("audio: no output device (%s): no sound", SDL_GetError());
        SDL_QuitSubSystem(SDL_INIT_AUDIO);
        return 0;
    }
#if !defined(__linux__)
    // A Windows laptop whose device opened with a 1024-frame period clicked at block edges (#272) where 480-frame
    // devices are clean: when the opened device's period is not a whole number of blocks, reopen it asking for one
    // block per period (WASAPI may keep its period; then nothing changes).
    {
        SDL_AudioSpec d0;
        int f0 = 0;
        if (m->block > 0 && SDL_GetAudioDeviceFormat(SDL_GetAudioStreamDevice(m->sdl), &d0, &f0) && f0 > 0 &&
            f0 % m->block && !SDL_GetHint(SDL_HINT_AUDIO_DEVICE_SAMPLE_FRAMES)) {
            char frames[16];
            snprintf(frames, sizeof frames, "%d", m->block);
            SDL_SetHintWithPriority(SDL_HINT_AUDIO_DEVICE_SAMPLE_FRAMES, frames, SDL_HINT_DEFAULT);
            SDL_DestroyAudioStream(m->sdl);
            m->sdl = SDL_OpenAudioDeviceStream(SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK, &spec, sdl_pull, m);
            cio::log("audio: the device opened with a %d-frame period, not a multiple of %d: reopened asking for %d (%s)",
                     f0, m->block, m->block, m->sdl ? "ok" : SDL_GetError());
            if (!m->sdl) {
                SDL_QuitSubSystem(SDL_INIT_AUDIO);
                return 0;
            }
        }
    }
#endif
    SDL_AudioSpec dev = {};
    int period = 0;
    if (!SDL_GetAudioDeviceFormat(SDL_GetAudioStreamDevice(m->sdl), &dev, &period) || period <= 0) period = m->block;
    pacing(m, period);
    m->device_ok = 1;   // before the device starts pulling
    if (!SDL_ResumeAudioStreamDevice(m->sdl)) {
        cio::log("audio: starting the output failed (%s): no sound", SDL_GetError());
        SDL_DestroyAudioStream(m->sdl);
        m->sdl = NULL;
        m->device_ok = 0;
        SDL_QuitSubSystem(SDL_INIT_AUDIO);
        return 0;
    }
    const char *name = SDL_GetAudioDeviceName(SDL_GetAudioStreamDevice(m->sdl));
    cio::copy_str(info->device, sizeof info->device, name ? name : "?");
    cio::log("audio: SDL device '%s' opened, %d Hz %s float (device %d channels), prefill %d ms, device period %d frames; "
             "the device paces at %.1f ms queued", info->device, m->rate, m->channels == 6 ? "5.1" : "stereo",
             dev.channels, g_cfg.prefill_ms, period, m->target * 1000.0 / m->rate);
    return 1;
}
#endif

#ifdef __PROSPERO__
// One port (the system user's main port) and one thread for the whole run (an ended thread's stack is not given back
// on the console): the thread pulls a grain from every attached stream, sums them, converts to S16 and blocks in
// sceAudioOutOutput while the console plays the previous grain, which paces it. While none is attached the port is
// fed silence.
enum { PS5_GRAIN = 256, PS5_RATE = 48000, PS5_STREAMS = 4 };
PlatMutex ps5_mu = PLAT_MUTEX_INIT;
CioAudioStream *ps5_streams[PS5_STREAMS];
int32_t ps5_port = -1;
int ps5_state;   // 0 not tried, 1 running, -1 refused

void ps5_main(void *) {
    static float mix[PS5_GRAIN * 2], one[PS5_GRAIN * 2];
    static int16_t grain[PS5_GRAIN * 2] __attribute__((aligned(64)));
    unsigned errors = 0;
    for (;;) {
        memset(mix, 0, sizeof mix);
        plat_mutex_lock(&ps5_mu);   // a close waits for the pull: what it frees is not read after it returns
        for (CioAudioStream *m : ps5_streams) {
            if (!m) continue;
            m->pulled_ns.store(plat_now_ns(), std::memory_order_release);
            ring_pull(m, one, PS5_GRAIN);
            for (int k = 0; k < PS5_GRAIN * 2; k++) mix[k] += one[k];
        }
        plat_mutex_unlock(&ps5_mu);
        for (int k = 0; k < PS5_GRAIN * 2; k++) {
            float x = mix[k] * 32767.0f;
            grain[k] = (int16_t)(x > 32767.0f ? 32767 : x < -32768.0f ? -32768 : lrintf(x));
        }
        if (sceAudioOutOutput(ps5_port, grain) < 0) {   // an output that stops taking grains is said once
            if (!errors++) cio::log("audio: PS5: sceAudioOutOutput failed");
            sceKernelUsleep(5000);
        }
    }
}

int ps5_start(void) {
    cio::Lock l(&ps5_mu);
    if (!ps5_state) {
        int r = sceAudioOutInit();
        if (r < 0 && r != SCE_AUDIO_OUT_ERROR_ALREADY_INITIALISED) {
            cio::log("audio: PS5: sceAudioOutInit failed (%#x): no sound", (unsigned)r);
            ps5_state = -1;
        } else if ((ps5_port = sceAudioOutOpen(SCE_USER_SERVICE_USER_ID_SYSTEM, SCE_AUDIO_OUT_PORT_TYPE_MAIN, 0, PS5_GRAIN,
                                               PS5_RATE, SCE_AUDIO_OUT_PARAM_FORMAT_S16_STEREO)) < 0) {
            cio::log("audio: PS5: sceAudioOutOpen failed (%#x): no sound", (unsigned)ps5_port);
            ps5_state = -1;
        } else if (!plat_thread_spawn(ps5_main, NULL, "audio-out", 256 << 10)) {
            cio::log("audio: PS5: no output thread: no sound");
            sceAudioOutClose(ps5_port);
            ps5_port = -1, ps5_state = -1;
        } else {
            ps5_state = 1;
            cio::log("audio: PS5: sceAudioOut port %d, %d Hz S16 stereo, %d-frame grains", (int)ps5_port, PS5_RATE, PS5_GRAIN);
        }
    }
    return ps5_state > 0;
}

int ps5_open(CioAudioStream *m, CioAudioStreamInfo *info) {
    if (m->rate != PS5_RATE) {
        cio::log("audio: PS5: %d Hz asked, the console's output plays %d Hz only: no sound", m->rate, PS5_RATE);
        return 0;
    }
    if (m->channels != 2) cio::log("audio: PS5: 5.1 output is not available: stereo");
    m->channels = 2;
    if (!ps5_start()) return 0;
    pacing(m, PS5_GRAIN);   // set before the port can pull
    m->device_ok = 1;
    cio::Lock l(&ps5_mu);
    for (int i = 0; i < PS5_STREAMS; i++)
        if (!ps5_streams[i]) {
            ps5_streams[i] = m, m->ps5_slot = i;
            cio::copy_str(info->device, sizeof info->device, "sceAudioOut main port");
            return 1;
        }
    cio::log("audio: PS5: more than %d streams open: this one has no sound", PS5_STREAMS);
    m->device_ok = 0;
    return 0;
}
#endif

}  // namespace

extern "C" {

CioAudioStream *cio_audio_stream_open(const CioAudioStreamSpec *spec, CioAudioStreamInfo *info) {
    CioAudioStream *m = new CioAudioStream();
    if (!m) cio::fatal("audio: out of memory (stream)");
    *info = CioAudioStreamInfo{};
    m->rate = spec->rate > 0 ? spec->rate : 48000;
    m->channels = spec->channels == 6 ? 6 : 2;
    m->block = spec->block > 0 ? spec->block : 240;
    m->prefill_frames = (int)((int64_t)g_cfg.prefill_ms * m->rate / 1000);
    m->ps5_slot = -1;
    if (m->prefill_frames < m->block && g_cfg.prefill_ms) m->prefill_frames = m->block;
    // the prefill in whole blocks, as the renderer pushes them (20 ms = four 5 ms blocks)
    if (m->block) m->prefill_frames = (m->prefill_frames + m->block - 1) / m->block * m->block;
    int ok = 0;
    switch (backend()) {
#if CIO_SDL
    case CIO_AUDIO_OUT_SDL: ok = sdl_open(m, info); break;
#endif
#ifdef __PROSPERO__
    case CIO_AUDIO_OUT_PS5: ok = ps5_open(m, info); break;
#endif
    case CIO_AUDIO_OUT_NONE: cio::log("audio: output none: mixing without a device"); break;
    case CIO_AUDIO_OUT_PULL:   // the application pulls (cio_audio_stream_pull) as a device would
        pacing(m, m->block);
        m->device_ok = ok = 1;
        cio::copy_str(info->device, sizeof info->device, "pull");
        break;
    default: cio::log("audio: no such output back end in this build: mixing without a device"); break;
    }
    if (!ok) pacing(m, m->block), m->device_ok = 0;
    info->device_ok = m->device_ok;
    info->channels = m->channels;
    info->period = m->period;
    info->target = m->target;
    return m;
}

void cio_audio_stream_close(CioAudioStream *m) {
    if (!m) return;
#if CIO_SDL
    if (m->sdl) {   // destroying the stream closes the device and waits for the callback to finish
        cio::Lock l(&g_sdl_audio_mu);
        SDL_DestroyAudioStream(m->sdl);
        SDL_QuitSubSystem(SDL_INIT_AUDIO);
    }
#endif
#ifdef __PROSPERO__
    if (m->ps5_slot >= 0) {
        cio::Lock l(&ps5_mu);   // held: the thread is out of this stream's ring once it is detached
        ps5_streams[m->ps5_slot] = NULL;
    }
#endif
    delete m;
}

void cio_audio_stream_write(CioAudioStream *m, const float *out, int frames) {
    const int oc = m->channels;
    uint64_t wr = m->wr.load(), rd = m->rd.load(std::memory_order_acquire);
    if (m->device_ok && wr + (uint64_t)frames - rd > RING_FRAMES) {   // device stalled: drop this block
        m->overruns++;
        return;
    }
    for (int i = 0; i < frames; i++) {
        uint64_t k = (wr + (uint64_t)i) % RING_FRAMES;
        memcpy(&m->ring[oc * k], &out[oc * i], (size_t)oc * sizeof(float));
    }
    m->wr.store(wr + (uint64_t)frames, std::memory_order_release);
    if (!m->device_ok) m->rd.store(wr + (uint64_t)frames);   // no device: the ring only keeps the latest frames
}

int cio_audio_stream_fill(CioAudioStream *m, uint64_t now, int64_t *have, int64_t *target, int64_t *period) {
    if (!m->device_ok || !m->playing.load(std::memory_order_acquire)) return 0;
    uint64_t pulled = m->pulled_ns.load(std::memory_order_acquire);
    if (!pulled || (now > pulled && now - pulled > m->stall_ns)) return 0;
    *have = (int64_t)(m->wr.load() - m->rd.load(std::memory_order_acquire));
    *target = m->target;
    *period = m->period > 0 ? m->period : m->block;
    return 1;
}

void cio_audio_stream_set_playing(CioAudioStream *m, int playing) {
    if (!playing) {
        m->flush_until.store(m->wr.load(std::memory_order_acquire), std::memory_order_release);
        m->stop_epoch.fetch_add(1, std::memory_order_release);
    }
    m->playing.store(playing != 0, std::memory_order_release);
}

void cio_audio_stream_stats(CioAudioStream *m, CioAudioStats *o) {
    o->written = m->wr, o->underruns = m->underruns, o->overruns = m->overruns, o->missing_frames = m->missing_frames;
    o->callback_frames = m->callback_frames, o->callback_nonzero = m->callback_nonzero, o->skipped_frames = m->skipped_frames;
}

int cio_audio_stream_queued(CioAudioStream *m) { return (int)(m->wr.load() - m->rd.load()); }

void cio_audio_stream_pull(CioAudioStream *m, float *out, uint32_t frames) {
    m->pulled_ns.store(plat_now_ns(), std::memory_order_release);
    ring_pull(m, out, frames);
}

}  // extern "C"
