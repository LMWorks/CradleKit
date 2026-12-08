// SPDX-License-Identifier: GPL-3.0-or-later
// The audio services on CradleKit io/audio: audren:u (and aud:u, the Switch 2 SDK's way to it) over the renderer core
// cio_audren, with IAudioDevice; audout:u over an output stream (cio_audio_stream). The renderer front end is DKB
// Recomp's runtime/audren.c @ 465a0f1 (from MacNativeGames games/totk/runtime/, MIT, Copyright (c) 2026 MacNativeGames
// contributors); the audio out service follows Switchbrew's "Audio services" (IAudioOutManager, IAudioOut).
//
// Audio out (FMOD's output on the Switch): the game appends PCM buffers (AudioOutBuffer {next, sample buffer,
// capacity, data size, data offset}); a player thread per open audio out copies each buffer into the output stream
// as the device takes it, then moves it to the released list and signals the buffer event, as the console does once a
// buffer has played.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cfg.h"
#include "cradleio/cio_audio.h"
#include "host.h"
#include "hot_sample.h"
#include "ipc.h"
#include "ov.h"
#include "platform.h"

static void need(int ok, const char *what) {
    if (ok) return;
    ipc_backtrace();
    rt_fatal("audio: %s", what);
}

static IpcBuffer pick(const IpcBuffer *a, unsigned na, const IpcBuffer *b, unsigned nb, unsigned i) {
    IpcBuffer x = i < na ? a[i] : (IpcBuffer){0}, y = i < nb ? b[i] : (IpcBuffer){0};
    return x.size ? x : y;
}

static void audio_start_once(void *arg) {
    (void)arg;
    hos_io_hooks();
    CioAudioConfig c = {0};
    c.prefill_ms = cfg_int("AUDIO_PREFILL_MS");   // 0 resumes after one 5 ms block: gaps under load
    c.trace = (rt_trace & RT_TRACE_AUDIO) != 0;   // TRACE=audio: the output's level line every 5 s
    cio_audio_configure(&c);
}

static void audio_start(void) {
    static PlatOnce once = PLAT_ONCE_INIT;
    plat_once(&once, audio_start_once, NULL);
}

// ---- IAudioRenderer
typedef struct {
    CioAudren *r;
    uint32_t event;   // writable end of the frame event
    int logged;
} Renderer;

static void *guest_buffer(void *user, uint64_t addr, uint64_t size) { (void)user; return ipc_guest(addr, size); }
static void frame_signal(void *user) { kern_event_signal(((Renderer *)user)->event); }

static void renderer_handler(IpcSession *s, const IpcRequest *rq, IpcResponse *rs) {
    Renderer *g = s->state;
    const CioAudrenParameter *p = cio_audren_parameter(g->r);
    switch (rq->cmd) {
    case 0: { int32_t v = p->sample_rate; IPC_OUT(rs, v); return; }       // GetSampleRate
    case 1: { int32_t v = p->sample_count; IPC_OUT(rs, v); return; }      // GetSampleCount
    case 2: { int32_t v = p->mix_buffer_count; IPC_OUT(rs, v); return; }  // GetMixBufferCount
    case 3: { uint32_t v = cio_audren_state(g->r); IPC_OUT(rs, v); return; }   // GetState
    case 4: case 10: {   // RequestUpdate(Auto): out(output), out(performance), in(input)
        IpcBuffer in = pick(rq->a, rq->na, rq->x, rq->nx, 0);
        IpcBuffer out = pick(rq->b, rq->nb, rq->c, rq->nc, 0), perf = pick(rq->b, rq->nb, rq->c, rq->nc, 1);
        need(in.size && out.size, "RequestUpdate buffers");
        void *dst = ipc_guest(out.addr, out.size);
        int token = plat_mirror_prewrite(dst, out.size);
        cio_audren_update(g->r, dst, out.size, perf.size, ipc_guest(in.addr, in.size), in.size);
        plat_mirror_native_end(token, dst, out.size);
        for (unsigned i = 0; i < rq->nc && rq->cmd == 10; i++)
            if (rq->c[i].size && (i >= rq->nb || !rq->b[i].size))
                rs->xout[rs->nxout++] = (IpcBuffer){rq->c[i].addr, rq->c[i].size, i};
        return;
    }
    case 5: cio_audren_set_running(g->r, 1); return;   // Start
    case 6: cio_audren_set_running(g->r, 0); return;   // Stop
    case 7: rs->copy[rs->ncopy++] = kern_event_readable(g->event); return;   // QuerySystemEvent
    case 8: cio_audren_set_time_limit(g->r, IPC_ARG(rq, uint32_t, 0)); return;   // SetRenderingTimeLimit
    case 9: { uint32_t v = cio_audren_time_limit(g->r); IPC_OUT(rs, v); return; }   // GetRenderingTimeLimit
    case 12: cio_audren_set_voice_drop(g->r, IPC_ARG(rq, float, 0)); return;   // [15.0.0+] Set/GetVoiceDropParameter
    case 13: { float v = cio_audren_voice_drop(g->r); IPC_OUT(rs, v); return; }
    case 14: return;   // [23.0.0+] SetAsyncMemoryPoolControlEnabled(bool): memory pools are always synchronous here
    default: ipc_unimplemented(s, rq);
    }
}

static void renderer_close(void *p) {
    Renderer *g = p;
    int away = kern_core_away();
    cio_audren_close(g->r);
    kern_core_back(&away);
    kern_handle_close(g->event);
    free(g);
}

// ---- IAudioDevice: one output device ("AudioTvOutput")
static void device_name_out(const IpcRequest *rq, IpcResponse *rs, int with_count) {
    IpcBuffer b = pick(rq->b, rq->nb, rq->c, rq->nc, 0);
    const char *name = cio_audio_device_name();
    int32_t n = 0;
    if (b.size >= 0x100) {
        char *o = ipc_guest(b.addr, 0x100);
        int token = plat_mirror_prewrite(o, 0x100);
        memset(o, 0, 0x100);
        snprintf(o, 0x100, "%s", name);
        plat_mirror_native_end(token, o, 0x100);
        n = 1;
        if (rq->nc && (!rq->nb || !rq->b[0].size)) rs->xout[rs->nxout++] = (IpcBuffer){b.addr, 0x100, 0};
    }
    if (with_count) IPC_OUT(rs, n);
}

static uint32_t g_device_event;
static void device_event_init(void *arg) {
    (void)arg;
    g_device_event = kern_event_new();
}

static void device_handler(IpcSession *s, const IpcRequest *rq, IpcResponse *rs) {
    static PlatOnce event_once = PLAT_ONCE_INIT;
    switch (rq->cmd) {
    case 0: case 6: device_name_out(rq, rs, 1); return;   // ListAudioDeviceName(Auto) -> count
    case 1: case 7: cio_audio_device_set_volume(IPC_ARG(rq, float, 0)); return;   // SetAudioDeviceOutputVolume(Auto)
    case 2: case 8: { float v = cio_audio_device_volume(); IPC_OUT(rs, v); return; }   // GetAudioDeviceOutputVolume(Auto)
    case 3: case 10: device_name_out(rq, rs, 0); return;   // GetActiveAudioDeviceName(Auto)
    case 4: case 11: case 12: {   // QueryAudioDeviceSystemEvent / InputEvent / OutputEvent: never signalled
        plat_once(&event_once, device_event_init, NULL);
        rs->copy[rs->ncopy++] = kern_event_readable(g_device_event);
        return;
    }
    case 5: { int32_t v = cio_audio_output_channels(); IPC_OUT(rs, v); return; }   // GetActiveChannelCount
    case 13: device_name_out(rq, rs, 0); return;   // GetActiveAudioOutputDeviceName (13.0.0+)
    case 14: device_name_out(rq, rs, 1); return;   // ListAudioOutputDeviceName (13.0.0+) -> count
    // Switch 2: SetAudioDeviceOutputVolumeAutoTuneEnabled(bool) / IsAudioDeviceOutputVolumeAutoTuneEnabled -> bool:
    // the console's loudness tuning; the host has none (orbitals-cradle runtime/audio/audren_sf.c)
    case 19: return;
    case 20: { uint8_t v = 0; IPC_OUT(rs, v); return; }
    default: ipc_unimplemented(s, rq);
    }
}

// ---- IAudioRendererManager
static void audren_handler(IpcSession *s, const IpcRequest *rq, IpcResponse *rs) {
    switch (rq->cmd) {
    case 0: {   // OpenAudioRenderer(param, pad, work size, aruid; copy tmem, process; pid)
        audio_start();
        CioAudrenParameter p = IPC_ARG(rq, CioAudrenParameter, 0);
        uint64_t work = IPC_ARG(rq, uint64_t, 0x38);
        need(rq->ncopy >= 1, "OpenAudioRenderer without a transfer memory handle");
        IpcTransferMemory *tm = kern_handle_get(rq->copy[0], KERN_TMEM);
        need(tm && tm->size >= work, "OpenAudioRenderer work buffer is not a transfer memory of the stated size");
        Renderer *g = calloc(1, sizeof *g);
        need(g != NULL, "renderer allocation");
        g->event = kern_event_new();
        CioAudrenHooks h = {guest_buffer, frame_signal, g, 0};
        g->r = cio_audren_open(&p, &h);
        rt_log("audio: renderer open %d Hz x%d, voices %d, sinks %d, REV%d", p.sample_rate, p.sample_count,
               p.voice_count, p.sink_count, (int)(p.revision >> 24) - '0');
        rs->move[rs->nmove++] = ipc_session_new("IAudioRenderer", renderer_handler, g, renderer_close);
        return;
    }
    case 1: {   // GetWorkBufferSize(param) -> u64
        CioAudrenParameter p = IPC_ARG(rq, CioAudrenParameter, 0);
        uint64_t v = cio_audren_work_buffer_size(&p);
        IPC_OUT(rs, v);
        return;
    }
    case 2: case 4:   // GetAudioDeviceService(aruid), GetAudioDeviceServiceWithRevisionInfo(revision, aruid)
        audio_start();
        rs->move[rs->nmove++] = ipc_session_new("IAudioDevice", device_handler, NULL, NULL);
        return;
    default: ipc_unimplemented(s, rq);
    }
}

// aud:u (Switch 2): IUserClientSession; command 2 is the renderer manager
static void aud_user_handler(IpcSession *s, const IpcRequest *rq, IpcResponse *rs) {
    if (rq->cmd != 2) ipc_unimplemented(s, rq);
    rs->move[rs->nmove++] = ipc_session_new("audren:u", audren_handler, NULL, NULL);
}

// ---- IAudioOut
enum { OUT_STARTED = 0, OUT_STOPPED = 1 };
enum { PCM_INT16 = 2 };
#define OUT_RATE 48000
#define OUT_MAX 64   // buffers the game may have appended and not yet taken back
typedef struct { uint64_t next, samples, capacity, size, offset; } AudioOutBuffer;   // the guest's struct
typedef struct { uint64_t tag; AudioOutBuffer buf; } QueuedOut;
typedef struct {
    PlatMutex lock;
    uint32_t event;                 // writable end of the buffer event
    int channels, state, running;
    float volume;
    QueuedOut queue[OUT_MAX];
    uint64_t released[OUT_MAX];     // tags of released AudioOutBuffers
    int nqueue, nreleased;
    uint64_t played;                // frames played (GetAudioOutPlayedSampleCount)
    CioAudioStream *stream;
    PlatThread *thread;
} AudioOut;

// The player: takes the oldest appended buffer while the device wants frames, converts it to float into the stream,
// then releases it and signals the event.
static void out_thread(void *arg) {
    hos_hot_thread_enter(HOT_AUDIO);
    AudioOut *o = arg;
    float *f = NULL;
    size_t fcap = 0;
    while (__atomic_load_n(&o->running, __ATOMIC_ACQUIRE)) {
        int64_t have = 0, target = 0, period = 0;
        int paced = cio_audio_stream_fill(o->stream, plat_now_ns(), &have, &target, &period);
        QueuedOut q = {0};
        int has = 0;
        float vol = 1.0f;
        plat_mutex_lock(&o->lock);
        if (o->state == OUT_STARTED && o->nqueue && (!paced || have < target)) {
            q = o->queue[0];
            has = 1;
            vol = o->volume;
        }
        plat_mutex_unlock(&o->lock);
        if (!has) {
            plat_sleep_ms(2);
            continue;
        }
        uint64_t bytes = q.buf.size, frames = bytes / 2 / (uint64_t)o->channels;
        if (bytes && frames) {
            const int16_t *pcm = ipc_guest(q.buf.samples + q.buf.offset, bytes);
            if (frames * (uint64_t)o->channels > fcap) {
                fcap = frames * (uint64_t)o->channels;
                f = realloc(f, fcap * sizeof *f);
                if (!f) rt_fatal("audio: out of memory for an audio out buffer");
            }
            float scale = vol / 32768.0f;
            for (uint64_t i = 0; i < frames * (uint64_t)o->channels; i++) f[i] = pcm[i] * scale;
            cio_audio_stream_write(o->stream, f, (int)frames);
            if (!paced) plat_sleep_ms((uint32_t)(frames * 1000 / OUT_RATE));   // no device: keep the console's time
        }
        plat_mutex_lock(&o->lock);
        if (o->nqueue > 0) {
            memmove(o->queue, o->queue + 1, (size_t)(o->nqueue - 1) * sizeof *o->queue);
            o->nqueue--;
        }
        if (o->nreleased < OUT_MAX) o->released[o->nreleased++] = q.tag;
        o->played += frames;
        plat_mutex_unlock(&o->lock);
        kern_event_signal(o->event);
    }
    free(f);
    hos_hot_thread_leave();
}

static void out_handler(IpcSession *s, const IpcRequest *rq, IpcResponse *rs) {
    AudioOut *o = s->state;
    switch (rq->cmd) {
    case 0: {   // GetAudioOutState
        plat_mutex_lock(&o->lock);
        uint32_t v = (uint32_t)o->state;
        plat_mutex_unlock(&o->lock);
        IPC_OUT(rs, v);
        return;
    }
    case 1: case 2:   // StartAudioOut / StopAudioOut
        plat_mutex_lock(&o->lock);
        o->state = rq->cmd == 1 ? OUT_STARTED : OUT_STOPPED;
        plat_mutex_unlock(&o->lock);
        cio_audio_stream_set_playing(o->stream, rq->cmd == 1);
        return;
    case 3: case 7: {   // AppendAudioOutBuffer(Auto)(u64 tag; in buffer AudioOutBuffer)
        uint64_t tag = IPC_ARG(rq, uint64_t, 0);
        IpcBuffer b = pick(rq->a, rq->na, rq->x, rq->nx, 0);
        need(b.size >= sizeof(AudioOutBuffer), "AppendAudioOutBuffer buffer");
        AudioOutBuffer ab;
        memcpy(&ab, ipc_guest(b.addr, sizeof ab), sizeof ab);
        plat_mutex_lock(&o->lock);
        need(o->nqueue < OUT_MAX, "more audio out buffers appended than the host keeps");
        o->queue[o->nqueue++] = (QueuedOut){tag, ab};
        plat_mutex_unlock(&o->lock);
        return;
    }
    case 4: rs->copy[rs->ncopy++] = kern_event_readable(o->event); return;   // RegisterBufferEvent
    case 5: case 8: {   // GetReleasedAudioOutBuffers(Auto) -> count; out buffer of guest tags
        IpcBuffer b = pick(rq->b, rq->nb, rq->c, rq->nc, 0);
        uint64_t *out = b.size ? ipc_guest(b.addr, b.size) : NULL;
        uint32_t max = (uint32_t)(b.size / 8), n = 0;
        plat_mutex_lock(&o->lock);
        while (n < max && n < (uint32_t)o->nreleased) out[n] = o->released[n], n++;
        memmove(o->released, o->released + n, (size_t)(o->nreleased - (int)n) * sizeof *o->released);
        o->nreleased -= (int)n;
        plat_mutex_unlock(&o->lock);
        if (n < max && out) out[n] = 0;
        if (rq->cmd == 8 && rq->nc && (!rq->nb || !rq->b[0].size) && b.size)
            rs->xout[rs->nxout++] = (IpcBuffer){b.addr, b.size, 0};
        IPC_OUT(rs, n);
        return;
    }
    case 6: {   // ContainsAudioOutBuffer(u64 tag) -> bool
        uint64_t tag = IPC_ARG(rq, uint64_t, 0);
        uint8_t v = 0;
        plat_mutex_lock(&o->lock);
        for (int i = 0; i < o->nqueue; i++) v |= o->queue[i].tag == tag;
        plat_mutex_unlock(&o->lock);
        IPC_OUT(rs, v);
        return;
    }
    case 9: {   // GetAudioOutBufferCount
        plat_mutex_lock(&o->lock);
        uint32_t v = (uint32_t)o->nqueue;
        plat_mutex_unlock(&o->lock);
        IPC_OUT(rs, v);
        return;
    }
    case 10: {   // GetAudioOutPlayedSampleCount
        plat_mutex_lock(&o->lock);
        uint64_t v = o->played;
        plat_mutex_unlock(&o->lock);
        IPC_OUT(rs, v);
        return;
    }
    case 11: { uint8_t v = 0; IPC_OUT(rs, v); return; }                     // FlushAudioOutBuffers: none pending in the DSP
    case 12: {   // SetAudioOutVolume(float)
        float v = IPC_ARG(rq, float, 0);
        plat_mutex_lock(&o->lock);
        o->volume = v;
        plat_mutex_unlock(&o->lock);
        return;
    }
    case 13: {   // GetAudioOutVolume -> float
        plat_mutex_lock(&o->lock);
        float v = o->volume;
        plat_mutex_unlock(&o->lock);
        IPC_OUT(rs, v);
        return;
    }
    default: ipc_unimplemented(s, rq);
    }
}

static void out_close(void *p) {
    AudioOut *o = p;
    __atomic_store_n(&o->running, 0, __ATOMIC_RELEASE);
    int away = kern_core_away();
    plat_thread_join(o->thread);
    kern_core_back(&away);
    cio_audio_stream_close(o->stream);
    kern_handle_close(o->event);
    free(o);
}

// ---- IAudioOutManager (audout:u)
static void audout_handler(IpcSession *s, const IpcRequest *rq, IpcResponse *rs) {
    switch (rq->cmd) {
    case 0: case 2: {   // ListAudioOuts(Auto) -> count; out buffer of 0x100-byte names
        IpcBuffer b = pick(rq->b, rq->nb, rq->c, rq->nc, 0);
        uint32_t n = 0;
        if (b.size >= 0x100) {
            char *o = ipc_guest(b.addr, 0x100);
            int token = plat_mirror_prewrite(o, 0x100);
            memset(o, 0, 0x100);
            strcpy(o, "DeviceOut");
            plat_mirror_native_end(token, o, 0x100);
            n = 1;
            if (rq->cmd == 2) rs->xout[rs->nxout++] = (IpcBuffer){b.addr, 0x100, 0};
        }
        IPC_OUT(rs, n);
        return;
    }
    case 1: case 3: {   // OpenAudioOut(Auto)(u32 rate, u16 channels, u16 pad, u64 aruid; in name; copy process)
        audio_start();
        uint32_t rate = IPC_ARG(rq, uint32_t, 0);
        uint16_t channels = IPC_ARG(rq, uint16_t, 4);
        if (!rate) rate = OUT_RATE;
        if (!channels) channels = 2;
        need(rate == OUT_RATE, "OpenAudioOut at a rate other than 48000 Hz");
        need(channels == 2 || channels == 6, "OpenAudioOut with other than 2 or 6 channels");
        AudioOut *o = calloc(1, sizeof *o);
        need(o != NULL, "audio out allocation");
        o->channels = channels;
        o->state = OUT_STOPPED;
        o->volume = 1.0f;
        o->event = kern_event_new();
        CioAudioStreamSpec spec = {OUT_RATE, channels, 240};
        CioAudioStreamInfo info;
        o->stream = cio_audio_stream_open(&spec, &info);
        need(o->stream && info.channels == channels, "audio out stream (the device takes another channel count)");
        o->running = 1;
        o->thread = plat_thread_new(out_thread, o, "audout");
        need(o->thread != NULL, "audio out thread");
        rt_log("audio: audio out open %u Hz x%u on %s", rate, channels, info.device_ok ? info.device : "no device");
        // out: u32 rate, u32 channels, u32 sample format (PCM int16), u32 state; out buffer: the name
        uint32_t out[4] = {rate, channels, PCM_INT16, OUT_STOPPED};
        ipc_out(rs, out, sizeof out);
        IpcBuffer nb = pick(rq->b, rq->nb, rq->c, rq->nc, 0);
        if (nb.size) {
            char *n = ipc_guest(nb.addr, nb.size);
            uint64_t bytes = nb.size < sizeof "DeviceOut" ? nb.size : sizeof "DeviceOut";
            int token = plat_mirror_prewrite(n, bytes);
            snprintf(n, nb.size, "DeviceOut");
            plat_mirror_native_end(token, n, bytes);
            if (rq->cmd == 3) rs->xout[rs->nxout++] = (IpcBuffer){nb.addr, nb.size, 0};
        }
        rs->move[rs->nmove++] = ipc_session_new("IAudioOut", out_handler, o, out_close);
        return;
    }
    default: ipc_unimplemented(s, rq);
    }
}

IPC_SERVICE("audren:u", audren_handler);
IPC_SERVICE("aud:u", aud_user_handler);
IPC_SERVICE("audout:u", audout_handler);

// ---- nn::audio's output streams (Switch 2 SDKs): OpenOutputStream on a virtual output device, then Write / Start /
// Stop / Purge / Close, with a free-frame count and an event as the stream drains. The SDK's own code reaches them
// through the device manager service auddmg:u, which is not served: they are replaced by name on an output stream of
// io/audio, as nxnative's dm/host/hle_audio.c (fe138ad, MIT, Copyright (c) 2026 seedds) does on its AudioOut; the
// state numbers, the device properties and the statistics' size are its findings. Orbitals' Unreal (its Opus-decoded
// voices and music) writes one.
enum { OS_NONE = 0, OS_STOPPED = 1, OS_STARTED = 2 };
enum { OS_FMT_PCM16 = 2, OS_FMT_FLOAT = 5 };   // nn::audio::SampleFormat
enum { VDEV_NAME = 0x100 };                    // nn::audio::AudioDeviceName
static const char VDEV_OUT[] = "AudioVirtualOutput";   // the host's one virtual output device
#define OS_MIN_NS 10000000ll                   // the shortest stream the device asks for: one 10 ms period
#define OS_MAX 16

typedef struct {
    uint64_t guest;            // the game's OutputStreamType
    uint64_t event;            // its SystemEventType (0: the game polls)
    int channels, format, cap, out_channels, state;
    float gain;
    CioAudioStream *stream;
} OutStream;
static OutStream *streams[OS_MAX];
static PlatMutex streams_lock = PLAT_MUTEX_INIT;
static PlatThread *streams_thread;

static OutStream *os_find(uint64_t g) {   // holding streams_lock
    for (int i = 0; i < OS_MAX; i++)
        if (streams[i] && streams[i]->guest == g) return streams[i];
    return NULL;
}
static int os_free(OutStream *o) {   // holding streams_lock
    int n = o->cap - cio_audio_stream_queued(o->stream);
    return n < 0 ? 0 : n;
}

// Signals each started stream's event every 5 ms while it has room: the console signals as blocks play.
// TRACE=audio: each started stream's underruns and gaps every 5 s, as the renderer's level line gives its own.
static void streams_main(void *arg) {
    hos_hot_thread_enter(HOT_AUDIO);
    (void)arg;
    int trace = (rt_trace & RT_TRACE_AUDIO) != 0;
    uint64_t next_note = plat_now_ns() + 5000000000ull;
    for (;;) {
        plat_sleep_ms(5);
        int note = trace && plat_now_ns() >= next_note;
        if (note) next_note += 5000000000ull;
        plat_mutex_lock(&streams_lock);
        for (int i = 0; i < OS_MAX; i++) {
            OutStream *o = streams[i];
            if (o && o->event && o->state == OS_STARTED && os_free(o) > 0) kern_signal_system_event(o->event);
            if (note && o && o->state == OS_STARTED) {
                CioAudioStats st;
                cio_audio_stream_stats(o->stream, &st);
                rt_log("audio: output stream %d: underruns %llu, missing frames %llu, skipped %llu, queued %d frames", i,
                       (unsigned long long)st.underruns, (unsigned long long)st.missing_frames,
                       (unsigned long long)st.skipped_frames, cio_audio_stream_queued(o->stream));
            }
        }
        plat_mutex_unlock(&streams_lock);
    }
}

// void GetDefaultVirtualOutputDevice(AudioDeviceName *)
static void ov_default_vdev(Cpu *c) {
    char *name = arg_p(c, 0);
    if (!name) return;
    memset(name, 0, VDEV_NAME);
    memcpy(name, VDEV_OUT, sizeof VDEV_OUT);
    hos_mark_output(name, VDEV_NAME);
}
// Result GetVirtualOutputDeviceProperties(VirtualDeviceProperties *, const AudioDeviceName &): 0x110 bytes, the
// name at +0, the shortest stream in ns at +0x100 (OutputStreamImpl::Open refuses a capacity below it), 0 at +0x108
static void ov_vdev_props(Cpu *c) {
    uint8_t *p = arg_p(c, 0);
    const char *name = arg_p(c, 1);
    if (!p || !name || strncmp(name, VDEV_OUT, VDEV_NAME)) { ret_x(c, RT_RESULT(153, 1)); return; }
    memset(p, 0, 0x110);
    memcpy(p, name, sizeof VDEV_OUT);
    int64_t min_ns = OS_MIN_NS;
    memcpy(p + 0x100, &min_ns, 8);
    hos_mark_output(p, 0x110);
    ret_x(c, 0);
}

// Result OpenOutputStream(OutputStreamType *, SystemEvent *, void *buffer, size_t, const AudioDeviceName &,
// const StreamFormat &, int frames, int threshold, BitFlagSet flags) and its forms without flags and without an event.
// StreamFormat: {format, channels, rate}.
static void os_open(Cpu *c, uint64_t g, uint64_t ev, const int32_t *fmt, int frames) {
    audio_start();
    int f = fmt ? fmt[0] : 0, ch = fmt ? fmt[1] : 0, rate = fmt ? fmt[2] : 0;
    if ((f != OS_FMT_FLOAT && f != OS_FMT_PCM16) || (rate && rate != OUT_RATE) || ch <= 0 || ch > 6 || frames <= 0) {
        rt_log("audio: OpenOutputStream format %d, %d channels, %d Hz, %d frames: not supported", f, ch, rate, frames);
        ret_x(c, RT_RESULT(153, 2));
        return;
    }
    OutStream *o = calloc(1, sizeof *o);
    need(o != NULL, "output stream allocation");
    o->guest = g, o->channels = ch, o->format = f, o->cap = frames, o->state = OS_STOPPED, o->gain = 1.0f;
    o->out_channels = ch == 6 ? 6 : 2;
    CioAudioStreamSpec spec = {OUT_RATE, o->out_channels, 240};
    CioAudioStreamInfo info;
    o->stream = cio_audio_stream_open(&spec, &info);
    need(o->stream && info.channels == o->out_channels, "output stream (the device takes another channel count)");
    if (ev) {
        uint64_t sev = ev;   // nn::os::SystemEvent holds its SystemEventType first
        kern_bind_system_event(c, sev, 1);
        o->event = sev;
    }
    plat_mutex_lock(&streams_lock);
    int slot = -1;
    for (int i = 0; i < OS_MAX && slot < 0; i++)
        if (!streams[i]) slot = i;
    need(slot >= 0, "more output streams open than the host keeps");
    streams[slot] = o;
    if (!streams_thread) streams_thread = plat_thread_new(streams_main, NULL, "outstream");
    plat_mutex_unlock(&streams_lock);
    rt_log("audio: output stream %d ch, %s, %d frames on %s", ch, f == OS_FMT_FLOAT ? "float" : "pcm16", frames,
           info.device_ok ? info.device : "no device");
    ret_x(c, 0);
}
static void ov_os_open(Cpu *c) { os_open(c, arg_x(c, 0), arg_x(c, 1), arg_p(c, 5), (int)arg_x(c, 6)); }
static void ov_os_open_noev(Cpu *c) { os_open(c, arg_x(c, 0), 0, arg_p(c, 4), (int)arg_x(c, 5)); }

static void os_set_state(Cpu *c, int state) {
    plat_mutex_lock(&streams_lock);
    OutStream *o = os_find(arg_x(c, 0));
    if (o) {
        o->state = state;
        cio_audio_stream_set_playing(o->stream, state == OS_STARTED);
    }
    plat_mutex_unlock(&streams_lock);
}
static void ov_os_start(Cpu *c) { os_set_state(c, OS_STARTED); ret_x(c, 0); }   // Result StartOutputStream(*)
static void ov_os_stop(Cpu *c) { os_set_state(c, OS_STOPPED); }                // void StopOutputStream(*)
// void PurgeOutputStream(*): drops the frames not played yet (stopping the device stream drops its queue)
static void ov_os_purge(Cpu *c) {
    plat_mutex_lock(&streams_lock);
    OutStream *o = os_find(arg_x(c, 0));
    if (o) {
        cio_audio_stream_set_playing(o->stream, 0);
        if (o->state == OS_STARTED) cio_audio_stream_set_playing(o->stream, 1);
    }
    plat_mutex_unlock(&streams_lock);
}
static void ov_os_close(Cpu *c) {   // void CloseOutputStream(*)
    OutStream *o = NULL;
    plat_mutex_lock(&streams_lock);
    for (int i = 0; i < OS_MAX; i++)
        if (streams[i] && streams[i]->guest == arg_x(c, 0)) o = streams[i], streams[i] = NULL;
    plat_mutex_unlock(&streams_lock);
    if (!o) return;
    cio_audio_stream_close(o->stream);
    free(o);
}
static void ov_os_state(Cpu *c) {   // int GetOutputStreamState(const *): 0 not open, 1 stopped, 2 started
    plat_mutex_lock(&streams_lock);
    OutStream *o = os_find(arg_x(c, 0));
    int s = o ? o->state : OS_NONE;
    plat_mutex_unlock(&streams_lock);
    ret_x(c, (uint64_t)s);
}
static void ov_os_free_frames(Cpu *c) {   // int GetOutputStreamFreeFrameCount(const *)
    plat_mutex_lock(&streams_lock);
    OutStream *o = os_find(arg_x(c, 0));
    int n = o ? os_free(o) : 0;
    plat_mutex_unlock(&streams_lock);
    ret_x(c, (uint64_t)n);
}
static void ov_os_filled_frames(Cpu *c) {   // int GetOutputStreamFilledFrameCount(const *)
    plat_mutex_lock(&streams_lock);
    OutStream *o = os_find(arg_x(c, 0));
    int n = o ? cio_audio_stream_queued(o->stream) : 0;
    plat_mutex_unlock(&streams_lock);
    ret_x(c, (uint64_t)n);
}
// int WriteOutputStream(*, const void *data, int frames): the frames taken, at most the free count; converted to the
// device stream's float frames with the gain (mono goes to both sides, 3-5 channels keep the first two)
static void ov_os_write(Cpu *c) {
    const void *data = arg_p(c, 1);
    int frames = (int)arg_x(c, 2);
    plat_mutex_lock(&streams_lock);
    OutStream *o = os_find(arg_x(c, 0));
    if (!o || !data || frames <= 0) {
        plat_mutex_unlock(&streams_lock);
        ret_x(c, 0);
        return;
    }
    int room = os_free(o);
    if (frames > room) frames = room;
    float *f = malloc((size_t)(frames ? frames : 1) * (size_t)o->out_channels * sizeof *f);
    need(f != NULL, "output stream block");
    for (int i = 0; i < frames; i++)
        for (int k = 0; k < o->out_channels; k++) {
            int src = o->channels == 1 ? 0 : k < o->channels ? k : -1;
            float v = 0;
            if (src >= 0) {
                size_t at = (size_t)i * (size_t)o->channels + (size_t)src;
                v = o->format == OS_FMT_FLOAT ? ((const float *)data)[at] : ((const int16_t *)data)[at] / 32768.0f;
            }
            f[(size_t)i * (size_t)o->out_channels + (size_t)k] = v * o->gain;
        }
    if (frames) cio_audio_stream_write(o->stream, f, frames);
    plat_mutex_unlock(&streams_lock);
    free(f);
    ret_x(c, (uint64_t)frames);
}
// void SetOutputStreamGain(*, float gain, TimeSpan fade): the gain at once (no fade)
static void ov_os_gain(Cpu *c) {
    plat_mutex_lock(&streams_lock);
    OutStream *o = os_find(arg_x(c, 0));
    if (o) o->gain = arg_s(c, 0);
    plat_mutex_unlock(&streams_lock);
}
// Statistics GetOutputStreamStatistics(*, bool reset): 24 bytes returned through x8; a count above 0 at +0x10 reads as
// a glitch to the game, so none are reported
static void ov_os_stats(Cpu *c) {
    void *out = (void *)(uintptr_t)c->x[8];
    if (out) {
        memset(out, 0, 24);
        hos_mark_output(out, 24);
    }
}

HOST_OVERRIDE("_ZN2nn5audio29GetDefaultVirtualOutputDeviceEPNS0_15AudioDeviceNameE", ov_default_vdev);
HOST_OVERRIDE("_ZN2nn5audio6detail29GetDefaultVirtualOutputDeviceEPNS0_15AudioDeviceNameE", ov_default_vdev);
HOST_OVERRIDE("_ZN2nn5audio32GetVirtualOutputDevicePropertiesEPNS0_23VirtualDevicePropertiesERKNS0_15AudioDeviceNameE", ov_vdev_props);
HOST_OVERRIDE("_ZN2nn5audio16OpenOutputStreamEPNS0_16OutputStreamTypeEPNS_2os11SystemEventEPvmRKNS0_15AudioDeviceNameERKNS0_12StreamFormatEiiNS_4util10BitFlagSetILi32ENS0_16OutputStreamFlagEEE", ov_os_open);
HOST_OVERRIDE("_ZN2nn5audio16OpenOutputStreamEPNS0_16OutputStreamTypeEPNS_2os11SystemEventEPvmRKNS0_15AudioDeviceNameERKNS0_12StreamFormatEii", ov_os_open);
HOST_OVERRIDE("_ZN2nn5audio16OpenOutputStreamEPNS0_16OutputStreamTypeEPvmRKNS0_15AudioDeviceNameERKNS0_12StreamFormatEiNS_4util10BitFlagSetILi32ENS0_16OutputStreamFlagEEE", ov_os_open_noev);
HOST_OVERRIDE("_ZN2nn5audio17StartOutputStreamEPNS0_16OutputStreamTypeE", ov_os_start);
HOST_OVERRIDE("_ZN2nn5audio16StopOutputStreamEPNS0_16OutputStreamTypeE", ov_os_stop);
HOST_OVERRIDE("_ZN2nn5audio17PurgeOutputStreamEPNS0_16OutputStreamTypeE", ov_os_purge);
HOST_OVERRIDE("_ZN2nn5audio17CloseOutputStreamEPNS0_16OutputStreamTypeE", ov_os_close);
HOST_OVERRIDE("_ZN2nn5audio20GetOutputStreamStateEPKNS0_16OutputStreamTypeE", ov_os_state);
HOST_OVERRIDE("_ZN2nn5audio29GetOutputStreamFreeFrameCountEPKNS0_16OutputStreamTypeE", ov_os_free_frames);
HOST_OVERRIDE("_ZN2nn5audio31GetOutputStreamFilledFrameCountEPKNS0_16OutputStreamTypeE", ov_os_filled_frames);
HOST_OVERRIDE("_ZN2nn5audio17WriteOutputStreamEPNS0_16OutputStreamTypeEPKvi", ov_os_write);
HOST_OVERRIDE("_ZN2nn5audio19SetOutputStreamGainEPNS0_16OutputStreamTypeEfNS_8TimeSpanE", ov_os_gain);
HOST_OVERRIDE("_ZN2nn5audio25GetOutputStreamStatisticsEPNS0_16OutputStreamTypeEb", ov_os_stats);
