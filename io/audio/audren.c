// SPDX-License-Identifier: GPL-3.0-or-later (this file as a whole; the MIT terms of its sources are kept below)
// Adapted from MacNativeGames games/totk/runtime/audio_renderer.c @ b75be8c (MIT, Copyright (c) 2026 MacNativeGames
// contributors); its voice lifetime (play state, wave buffer release, flush) is ported from Ryujinx.Audio VoiceInfo /
// DataSourceHelper (MIT, Copyright (c) Ryujinx Team and Contributors). Carried into CradleKit from DKB Recomp
// runtime/audren.c @ 465a0f1 (validation, the device-paced render clock, records of unused voices) with Orbitals'
// functional interface (runtime/audio/audren.c @ c7036a4: audren_open / update / set_running / close, the pitch clamp,
// the endless empty loop guard); the IPC and sf front ends stay in the runtimes (cio_audio.h).
//
// The SDK's nn::audio client builds RequestUpdate input unchanged; this server validates every section against the
// header, keeps server-side voice state, advances it in real time (one frame of sample_count / sample_rate seconds per
// render tick, signalling the client) and writes the output status the client expects. The mixer is audio_mixer.c.
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "audio/audren_int.h"
#include "core/cio_log.h"

static volatile int32_t g_live;

long cio_audren_live(void) { return plat_cas32(&g_live, 0, 0); }

void *audren_guest(AudioRenderer *r, uint64_t addr, uint64_t size) {
    if (r->hooks.guest) return r->hooks.guest(r->hooks.user, addr, size);
    return (void *)(uintptr_t)addr;
}

static int revision_number(uint32_t rev) { return (int)(rev >> 24) - '0'; }

static void need(int ok, const char *what) {
    if (!ok) cio_fatal_c("audren: %s", what);
}

static AudioRenderer *renderer_new(const AudrenParameter *p) {
    need(p->sample_rate == 48000 || p->sample_rate == 32000, "unsupported output rate");
    need(p->sample_count > 0 && p->sample_count <= 4800, "sample count");
    need(p->voice_count > 0 && p->voice_count <= 1024 && p->sink_count > 0 && p->sink_count <= 256 &&
             p->effect_count >= 0 && p->effect_count <= 4096 && p->submix_count >= 0 && p->submix_count < 256,
         "renderer counts");
    AudioRenderer *r = calloc(1, sizeof *r);
    need(r != NULL, "renderer allocation");
    r->param = *p;
    r->revision = p->revision;
    r->voices = calloc((size_t)p->voice_count, sizeof *r->voices);
    r->pools = calloc((size_t)p->effect_count + 4u * (size_t)p->voice_count, sizeof *r->pools);
    r->mixes = calloc((size_t)p->submix_count + 1, sizeof *r->mixes);
    r->sinks = calloc((size_t)p->sink_count, sizeof *r->sinks);
    r->effects = calloc((size_t)(p->effect_count ? p->effect_count : 1), sizeof *r->effects);
    r->channels = calloc((size_t)p->voice_count * 6, sizeof *r->channels);
    need(r->voices && r->pools && r->mixes && r->sinks && r->effects && r->channels, "renderer tables");
    for (int i = 0; i < p->voice_count; i++) r->voices[i].adpcm.buffer = -1;   // as voice_reset
    plat_mutex_init(&r->lock);
    r->state = 1;   // stopped
    return r;
}

static void renderer_free(AudioRenderer *r) {
    free(r->voices);
    free(r->pools);
    free(r->mixes);
    free(r->sinks);
    free(r->effects);
    free(r->channels);
    free(r);
}

// ---- RequestUpdate
typedef struct { const uint8_t *p, *end; } Reader;

static const uint8_t *take(Reader *in, uint32_t n, const char *what) {
    if (in->p > in->end || (size_t)(in->end - in->p) < n) {
        cio_log_c("audren: input section %s (%u bytes) overruns the request", what, n);
        need(0, "update input section size");
    }
    const uint8_t *p = in->p;
    in->p += n;
    return p;
}

static void voice_reset(ServerVoice *v) {
    memset(v->valid, 0, sizeof v->valid);
    memset(v->pending, 0, sizeof v->pending);
    v->state = SV_STOPPED;
    v->flush = v->flush_from = 0;
    v->index = 0;
    v->offset = 0;
    v->fraction = 0;
    v->played = 0;
    v->consumed = 0;
    v->loops_done = 0;
    memset(&v->adpcm, 0, sizeof v->adpcm);
    v->adpcm.buffer = -1;   // none decoded yet: the first buffer starts from its own context
    memset(v->biquad_state, 0, sizeof v->biquad_state);
}

static void update_voice(AudioRenderer *r, const AudrenVoiceIn *in) {
    need(in->id < (uint32_t)r->param.voice_count, "voice id out of range");
    ServerVoice *v = &r->voices[in->id];
    if (in->is_new || !in->in_use) voice_reset(v);
    v->in = *in;
    v->use_float_biquads = 0;
    if (!in->in_use) return;
    need(in->wave_buffer_index < 4, "wave buffer index");
    // The play state as the DSP keeps it (Ryujinx VoiceInfo.UpdatePlayState): Stop on a voice that is not stopped
    // becomes Stopping, which the next render frame turns into Stopped after giving back every queued buffer.
    if (in->play_state == PLAY_STARTED) v->state = SV_STARTED;
    else if (in->play_state == PLAY_PAUSED) v->state = SV_PAUSED;
    else if (v->state != SV_STOPPED) v->state = SV_STOPPING;
    for (unsigned i = 0; i < 4; i++) {   // a new buffer waits until a render frame finds the voice playing
        const AudrenWaveBuffer *w = &in->wave_buffers[i];
        if (!w->sent) {
            v->buffers[i] = *w;
            v->pending[i] = 1;
        }
    }
    v->flush += in->flush_wave_buffer_count;
    v->flush_from = in->wave_buffer_index;
    if (in->clear_voice_drop) v->drops = 0;
}

// No samples (no memory, no size or an empty range): the DSP counts the buffer as played when it reaches it, so a
// stream's empty last buffer does not hold up the buffers queued behind it.
int audio_buffer_empty(const AudrenWaveBuffer *b) { return !b->address || !b->size || b->end <= b->start; }

static void skip_empty(AudioRenderer *r, ServerVoice *v) {
    while (v->valid[v->index] && audio_buffer_empty(&v->buffers[v->index])) {
        const AudrenWaveBuffer *b = &v->buffers[v->index];
        if (b->loop && b->loop_count < 0) break;   // an endless empty loop starves the voice, as on the DSP
        v->valid[v->index] = 0;
        v->consumed++;
        v->offset = 0;
        v->loops_done = 0;
        v->index = (v->index + 1) & 3;
        r->empty_played++;
        if (b->end_of_stream) {
            v->played = 0;
            break;
        }
    }
}

// Each render frame, before mixing (Ryujinx VoiceInfo.UpdateParametersForCommandGeneration): flush, stop, start.
static void voices_prepare(AudioRenderer *r) {
    for (int k = 0; k < r->param.voice_count; k++) {
        ServerVoice *v = &r->voices[k];
        if (!v->in.in_use) continue;
        if (v->flush) {   // FlushWaveBuffers: from the client's current buffer, the queued ones count as played
            unsigned i = v->flush_from & 3;
            for (uint32_t n = v->flush; n; n--, i = (i + 1) & 3) {
                v->pending[i] = 0;
                if (v->valid[i]) {
                    v->valid[i] = 0;
                    v->consumed++;
                    v->index = (v->index + 1) & 3;
                    v->offset = 0;
                    v->loops_done = 0;
                    r->flushed++;
                }
            }
            v->flush = 0;
        }
        if (v->state == SV_STOPPING) {   // every queued buffer counts as played; unsent ones are dropped
            for (int i = 0; i < 4; i++) {
                if (v->valid[i]) {
                    v->consumed++;
                    v->index = (v->index + 1) & 3;
                    r->stop_released++;
                }
                v->valid[i] = 0;
                v->pending[i] = 0;
            }
            v->offset = 0;
            v->played = 0;
            v->fraction = 0;
            v->loops_done = 0;
            v->state = SV_STOPPED;
            continue;
        }
        if (v->state == SV_STARTED) {
            for (int i = 0; i < 4; i++)
                if (v->pending[i]) {
                    v->pending[i] = 0;
                    v->valid[i] = 1;
                    if ((unsigned)i == v->index) {
                        v->offset = 0;
                        v->loops_done = 0;
                    }
                }
            skip_empty(r, v);
        }
    }
}

static uint32_t effect_out_bytes(const AudioRenderer *r) { return revision_number(r->revision) >= 9 ? 0x90u : 0x10u; }

static void request_update(AudioRenderer *r, const uint8_t *input, uint64_t in_size, uint8_t *output,
                           uint64_t out_size, uint64_t perf_size) {
    need(in_size >= sizeof(AudrenHeader), "update input too small");
    AudrenHeader h;
    memcpy(&h, input, sizeof h);
    need(h.total >= sizeof h && h.total <= in_size, "update total size");
    Reader in = {input + sizeof h, input + h.total};
    plat_mutex_lock(&r->lock);
    r->revision = h.revision;
    const int vc = r->param.voice_count, ec = r->param.effect_count, sc = r->param.sink_count,
              mc = r->param.submix_count + 1;
    const uint32_t npools = (uint32_t)ec + 4u * (uint32_t)vc;
    if (!r->logged) {
        r->logged = 1;
        cio_log_c("audren: update REV%d sizes behavior=%u pools=%u voices=%u channels=%u effects=%u mixes=%u sinks=%u "
               "perf=%u splitters=%u render=%u total=%u out=%llu perf_out=%llu",
               revision_number(h.revision), h.behavior, h.memory_pools, h.voices, h.voice_resources, h.effects,
               h.mixes, h.sinks, h.performance, h.splitters, h.render_info, h.total, (unsigned long long)out_size,
               (unsigned long long)perf_size);
    }
    need(h.behavior == 0x10, "behavior section size");
    const uint8_t *behavior = take(&in, h.behavior, "behavior");
    memcpy(&r->behavior_flags, behavior + 8, 8);
    need(h.memory_pools == npools * sizeof(AudrenPoolIn), "memory pool section size");
    const AudrenPoolIn *pools = (const AudrenPoolIn *)take(&in, h.memory_pools, "memory pools");
    need(h.voice_resources % sizeof(AudrenChannelIn) == 0 &&
             h.voice_resources / sizeof(AudrenChannelIn) <= (uint32_t)vc * 6,
         "voice channel section size");
    const AudrenChannelIn *chans = (const AudrenChannelIn *)take(&in, h.voice_resources, "voice channels");
    const int float_voices = revision_number(h.revision) >= 15;
    const size_t voice_stride = float_voices ? sizeof(AudrenVoiceInV2) : sizeof(AudrenVoiceIn);
    need(h.voices == (uint32_t)vc * voice_stride, "voice section size");
    const uint8_t *voices = take(&in, h.voices, "voices");
    need(h.effects == (uint32_t)ec * sizeof(AudrenEffectIn), "effect section size");
    const AudrenEffectIn *effects = (const AudrenEffectIn *)take(&in, h.effects, "effects");
    const uint8_t *splitters = take(&in, h.splitters, "splitters");
    const uint8_t *mixes = take(&in, h.mixes, "mixes");
    need(h.sinks == (uint32_t)sc * sizeof(AudrenSinkIn), "sink section size");
    const AudrenSinkIn *sinks = (const AudrenSinkIn *)take(&in, h.sinks, "sinks");
    take(&in, h.performance, "performance");
    take(&in, h.render_info, "render info");
    need(in.p == in.end, "unconsumed update input");

    for (uint32_t i = 0; i < h.voice_resources / sizeof(AudrenChannelIn); i++) {
        need(chans[i].id < (uint32_t)vc * 6, "channel resource id");
        r->channels[chans[i].id] = chans[i];
    }
    for (int i = 0; i < vc; i++) {
        AudrenVoiceIn v;
        AudrenVoiceInV2 v2;
        if (float_voices) {
            memcpy(&v2, voices + i * voice_stride, sizeof v2);
            memset(&v, 0, sizeof v);
            memcpy(&v, v2.prefix, sizeof v2.prefix);
            memcpy((uint8_t *)&v + 0x3c, v2.tail, sizeof v2.tail);
            for (unsigned f = 0; f < 2; f++) {
                v.biquads[f].enable = v2.biquads[f].enable;
                if (!v.biquads[f].enable) continue;
                for (unsigned c = 0; c < 3; c++) need(isfinite(v2.biquads[f].numerator[c]), "voice biquad numerator");
                for (unsigned c = 0; c < 2; c++)
                    need(isfinite(v2.biquads[f].denominator[c]), "voice biquad denominator");
            }
        } else
            memcpy(&v, voices + i * voice_stride, sizeof v);
        // A record that is not in use can be all zero, id included (Bananza leaves the records of voices it never used
        // untouched). Its id then names voice 0 and the reset below would wipe that voice on every update, silencing
        // the left half of a stereo pair (#63). Eglantine audio_core/renderer/behavior/info_updater.cpp,
        // InfoUpdater::UpdateVoices, skips such a record; here it applies to the slot it occupies.
        if (!v.in_use) v.id = (uint32_t)i;
        update_voice(r, &v);
        ServerVoice *server = &r->voices[v.id];
        server->use_float_biquads = (uint8_t)float_voices;
        if (float_voices) memcpy(server->float_biquads, v2.biquads, sizeof v2.biquads);
    }
    for (int i = 0; i < ec; i++) r->effects[i] = effects[i];
    audio_mixer_update_effects(r);
    audio_mixer_update_routing(r, splitters, h.splitters, mixes, h.mixes, mc);
    for (int i = 0; i < sc; i++) r->sinks[i] = sinks[i];

    // ---- output
    const uint32_t eo = effect_out_bytes(r);
    AudrenHeader o = {0};
    o.revision = AUDREN_REV(revision_number(h.revision) >= 1 ? revision_number(h.revision) : 1);
    o.memory_pools = npools * sizeof(AudrenPoolOut);
    o.voices = (uint32_t)vc * sizeof(AudrenVoiceOut);
    o.effects = (uint32_t)ec * eo;
    o.sinks = (uint32_t)sc * sizeof(AudrenSinkOut);
    o.performance = 0x10;
    o.behavior = AUDREN_BEHAVIOR_OUT;
    o.render_info = AUDREN_RENDER_INFO_OUT;
    o.total = (uint32_t)sizeof o + o.memory_pools + o.voices + o.effects + o.sinks + o.performance + o.behavior +
              o.render_info;
    if (o.total > out_size) {
        cio_log_c("audren: output needs %u bytes, the client gave %llu (effect out %u)", o.total,
               (unsigned long long)out_size, eo);
        need(0, "update output size");
    }
    memset(output, 0, out_size);
    uint8_t *w = output;
    memcpy(w, &o, sizeof o);
    w += sizeof o;
    for (uint32_t i = 0; i < npools; i++) {
        uint32_t s = pools[i].state;
        if (s == POOL_REQUEST_ATTACH) s = POOL_ATTACHED;
        else if (s == POOL_REQUEST_DETACH) s = POOL_DETACHED;
        r->pools[i] = pools[i];
        r->pools[i].state = s;
        AudrenPoolOut po = {s, {0}};
        memcpy(w, &po, sizeof po);
        w += sizeof po;
    }
    for (int i = 0; i < vc; i++) {
        AudrenVoiceOut vo = {r->voices[i].played, r->voices[i].consumed, r->voices[i].drops};
        memcpy(w, &vo, sizeof vo);
        w += sizeof vo;
    }
    for (int i = 0; i < ec; i++) {   // EffectStatus Enabled 3 / Disabled 4
        w[0] = effects[i].enabled ? 3 : 4;
        if (eo > 16) audio_mixer_effect_result(r, i, w + 16, eo - 16);
        w += eo;
    }
    for (int i = 0; i < sc; i++) {
        AudrenSinkOut so = {0};
        if (r->sinks[i].type == SINK_CIRCULAR) so.last_written_offset = audio_mixer_sink_written(r, i);
        memcpy(w, &so, sizeof so);
        w += sizeof so;
    }
    w += 0x10;                    // performance: nothing written
    w += AUDREN_BEHAVIOR_OUT;     // behavior: no errors
    memcpy(w, &r->elapsed_frames, 8);
    plat_mutex_unlock(&r->lock);
}

// ---- render tick: one frame every sample_count / sample_rate seconds of the host clock, nudged toward the output
// target while the device paces rendering (audio_mixer_fill, render_thread); plain host time without a device, while
// stopped or while it stalls
static void advance_voice(AudioRenderer *r, ServerVoice *v, double out_seconds) {
    if (!v->in.in_use || v->state != SV_STARTED || !v->in.sample_rate) return;
    double want = v->fraction + out_seconds * v->in.sample_rate * audio_pitch(v->in.pitch);
    uint64_t samples = (uint64_t)want;
    v->fraction = want - (double)samples;
    while (samples && v->valid[v->index]) {
        AudrenWaveBuffer *b = &v->buffers[v->index];
        if (b->end <= b->start && b->loop && b->loop_count < 0) break;   // skip_empty's endless empty loop: it would spin
        uint64_t length = (uint64_t)(b->end - b->start), left = length - v->offset;
        uint64_t step = samples < left ? samples : left;
        v->offset += step;
        v->played += step;
        samples -= step;
        if (v->offset < length) break;
        if (b->loop && (b->loop_count < 0 || v->loops_done < b->loop_count)) {
            v->loops_done++;
            v->offset = b->loop_start > b->start && b->loop_start < b->end ? (uint64_t)(b->loop_start - b->start) : 0;
            continue;
        }
        v->valid[v->index] = 0;
        v->consumed++;
        v->offset = 0;
        v->loops_done = 0;
        v->index = (v->index + 1) & 3;
        if (b->end_of_stream) {
            v->played = 0;
            break;
        }
        skip_empty(r, v);
    }
}

// One frame: flush, stop and start the voices, mix, advance them, signal the client.
static void render_frame(AudioRenderer *r, double frame) {
    plat_mutex_lock(&r->lock);
    if (r->state == 0) {
        voices_prepare(r);
        audio_mixer_render(r, frame);
        for (int i = 0; i < r->param.voice_count; i++) advance_voice(r, &r->voices[i], frame);
        r->elapsed_frames++;
        uint64_t given = r->stop_released + r->empty_played + r->flushed;
        if (audio_config()->trace && given != r->logged_released && r->elapsed_frames % 1000 == 0) {
            r->logged_released = given;
            cio_log_c("audren: wave buffers given back: %llu by stopped voices, %llu without samples, %llu flushed",
                      (unsigned long long)r->stop_released, (unsigned long long)r->empty_played,
                      (unsigned long long)r->flushed);
        }
    }
    plat_mutex_unlock(&r->lock);
    if (r->hooks.signal) r->hooks.signal(r->hooks.user);
}

static void render_thread(void *p) {
    AudioRenderer *r = p;
    plat_thread_priority(PLAT_PRIO_HIGHEST);
    const uint64_t frame_ns = (uint64_t)r->param.sample_count * 1000000000ull / (uint64_t)r->param.sample_rate;
    const double frame = (double)r->param.sample_count / r->param.sample_rate;
    uint64_t next = plat_now_ns();
    const int64_t block = (int64_t)r->param.sample_count;
    while (plat_cas32(&r->running, 0, 0)) {
        uint64_t now = plat_now_ns();
        // Even pacing (Linux crackle fix, dkb-pc-recomp #133 / #272): one frame every frame_ns of host time, as the Switch's
        // DSP renders, nudged by at most 5 % toward the output target so the queue stays there. Rendering whenever the
        // device had taken the ring below the target made bursts of four or five frames after each large device period
        // (1024 frames on PipeWire), with no game update between them, and the output clicked at every 240-frame edge.
        // A burst is still allowed only to refill a nearly empty queue (start, underrun).
        int64_t have, target, period;
        if (audio_mixer_fill(r, now, &have, &target, &period)) {
            if (have > target + 2 * period) {   // well above the target: let the device take some first
                int64_t ns = (have - target - period) * 1000000000ll / (int64_t)r->param.sample_rate;
                plat_wait_ns((uint64_t)(ns < 500000 ? 500000 : ns));
                next = plat_now_ns();
                continue;
            }
            // Steady state the queue saws between about target - period / 2 and target + period / 2 as the device takes a
            // period at a time; more than half a period and two blocks under that low point it is behind (start,
            // underrun): refill now instead of at the +5 % ramp.
            if (have < target - period - 2 * block || have < 2 * block) {
                next = now + frame_ns;   // refill now
            } else {
                double err = (double)(have - target) / (double)(target > 0 ? target : 1);   // > 0: too full
                double k = 1.0 + (err * 0.1 > 0.05 ? 0.05 : err * 0.1 < -0.05 ? -0.05 : err * 0.1);
                if (next > now) plat_wait_ns(next - now);
                else if (now - next > 100000000ull) next = now;
                next += (uint64_t)((double)frame_ns * k);
            }
        } else {   // no device, stopped or stalled: the host clock alone
            if (next > now) plat_wait_ns(next - now);
            else if (now - next > 100000000ull) next = now;   // fell far behind (debugger, sleep): resynchronise
            next += frame_ns;
        }
        render_frame(r, frame);
    }
}

// ---- the renderer's interface (cio_audio.h)
CioAudren *cio_audren_open(const CioAudrenParameter *p, const CioAudrenHooks *h) {
    AudioRenderer *r = renderer_new(p);
    if (h) r->hooks = *h;
    r->running = 1;
    r->voice_drop = 1.0f;
    audio_mixer_open(r);
    if (!r->hooks.manual) {
        r->thread = plat_thread_new(render_thread, r, "audren");
        if (!r->thread) cio_fatal_c("audren: cannot start the render thread");
    }
    plat_inc32(&g_live);
    cio_log_c("audren: renderer open %d Hz x%d, mix buffers %d, voices %d, effects %d, submixes %d, sinks %d, "
              "splitters %d/%d, REV%d", p->sample_rate, p->sample_count, p->mix_buffer_count, p->voice_count,
              p->effect_count, p->submix_count, p->sink_count, p->splitter_count, p->splitter_destination_count,
              revision_number(p->revision));
    return r;
}

uint64_t cio_audren_work_buffer_size(const CioAudrenParameter *p) {
    need(p->sample_rate == 48000 || p->sample_rate == 32000, "GetWorkBufferSize: unsupported output rate");
    return AUDREN_WORK_BUFFER_BYTES;
}

void cio_audren_update(CioAudren *r, void *out, uint64_t out_size, uint64_t perf_size, const void *in, uint64_t in_size) {
    need(in && out && in_size && out_size, "RequestUpdate buffers");
    request_update(r, (const uint8_t *)in, in_size, (uint8_t *)out, out_size, perf_size);
}

void cio_audren_set_running(CioAudren *r, int on) {
    plat_mutex_lock(&r->lock);
    r->state = on ? 0 : 1;
    audio_mixer_set_running(r, on);
    plat_mutex_unlock(&r->lock);
}

uint32_t cio_audren_state(CioAudren *r) { return r->state; }
const CioAudrenParameter *cio_audren_parameter(CioAudren *r) { return &r->param; }
void cio_audren_set_time_limit(CioAudren *r, uint32_t pct) { r->time_limit = pct; }
uint32_t cio_audren_time_limit(CioAudren *r) { return r->time_limit ? r->time_limit : 100; }
// [15.0.0+] Set/GetVoiceDropParameter: the host mixer drops no voices, so the value is only kept for the getter.
void cio_audren_set_voice_drop(CioAudren *r, float v) { r->voice_drop = v; }
float cio_audren_voice_drop(CioAudren *r) { return r->voice_drop; }

void cio_audren_tick(CioAudren *r) { render_frame(r, (double)r->param.sample_count / r->param.sample_rate); }

int cio_audren_last_block(CioAudren *r, float *out, int max_frames) {
    plat_mutex_lock(&r->lock);
    int n = audio_mixer_last_block(r, out, max_frames);
    plat_mutex_unlock(&r->lock);
    return n;
}

void cio_audren_close(CioAudren *r) {
    plat_xchg32(&r->running, 0);
    if (r->thread) plat_thread_join(r->thread);
    plat_dec32(&g_live);
    audio_mixer_close(r);
    cio_log_c("audren: renderer closed after %llu frames", (unsigned long long)r->elapsed_frames);
    renderer_free(r);
}
