// SPDX-License-Identifier: GPL-3.0-or-later
// The audio renderer core headless (cio_audio.h): a RequestUpdate built by hand (REV13: one PCM16 voice into a
// submix, the submix into the final mix, a buffer-mix effect on the final mix, a device sink), rendered frame by frame
// in manual mode, and the output status and the mixed samples checked against the values the mix arithmetic gives.
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "audio/audio_effects.h"
#include "audio/audren_int.h"
#include "cradleio/cio_audio.h"
#include "t.h"

enum { RATE = 48000, BLOCK = 240, SAMPLES = 480 };
static int16_t pcm[SAMPLES];
static int signals;
static void on_signal(void *user) { (void)user, signals++; }

typedef struct {
    AudrenHeader h;
    uint8_t behavior[0x10];
    AudrenPoolIn pools[5];
    AudrenChannelIn chans[1];
    AudrenVoiceIn voices[1];
    AudrenEffectIn effects[1];
    AudrenMixIn mixes[2];
    AudrenSinkIn sinks[1];
} Update;

static void build(Update *u, int play_state, int sent) {
    memset(u, 0, sizeof *u);
    u->h.revision = CIO_AUDREN_REV(13);
    u->h.behavior = 0x10, u->h.memory_pools = sizeof u->pools, u->h.voice_resources = sizeof u->chans;
    u->h.voices = sizeof u->voices, u->h.effects = sizeof u->effects, u->h.mixes = sizeof u->mixes, u->h.sinks = sizeof u->sinks;
    u->h.total = sizeof *u;
    u->chans[0].id = 0, u->chans[0].in_use = 1, u->chans[0].mix[0] = 1.0f, u->chans[0].mix[1] = 1.0f;
    AudrenVoiceIn *v = &u->voices[0];
    v->id = 0, v->in_use = 1, v->is_new = !sent, v->play_state = (uint8_t)play_state, v->sample_format = FMT_PCM16;
    v->sample_rate = RATE, v->channel_count = 1, v->pitch = 1.0f, v->volume = 0.5f, v->wave_buffer_count = 1;
    v->mix_id = 1, v->splitter_id = 0xffffffffu, v->channel_ids[0] = 0;
    v->wave_buffers[0].address = (uint64_t)(uintptr_t)pcm, v->wave_buffers[0].size = sizeof pcm;
    v->wave_buffers[0].start = 0, v->wave_buffers[0].end = SAMPLES, v->wave_buffers[0].sent = (uint8_t)sent;
    for (int i = 1; i < 4; i++) v->wave_buffers[i].sent = 1;   // slots the client never filled
    AudrenEffectIn *e = &u->effects[0];   // buffer mix on the final mix: buffer 0 into buffer 1 at volume 1
    e->type = 1, e->enabled = 1, e->is_new = !sent, e->mix_id = 0, e->order = 0;
    AudrenBufferMixParam bm;
    memset(&bm, 0, sizeof bm);
    bm.input[0] = 0, bm.output[0] = 1, bm.volume[0] = 1.0f, bm.count = 1;
    memcpy(e->specific, &bm, sizeof bm);
    for (int i = 0; i < 2; i++) {
        AudrenMixIn *m = &u->mixes[i];
        m->in_use = 1, m->buffer_count = 2, m->mix_id = i, m->sample_rate = RATE, m->dest_splitter_id = 0xffffffffu;
        m->volume = i ? 0.5f : 1.0f, m->dest_mix_id = i ? 0 : -1;
        m->mix[0][0] = m->mix[1][1] = 1.0f;
    }
    u->sinks[0].type = SINK_DEVICE, u->sinks[0].in_use = 1, u->sinks[0].input_count = 2;
    u->sinks[0].inputs[0] = 0, u->sinks[0].inputs[1] = 1;
}

static uint8_t outbuf[0x1000];
static void voice_out(AudrenVoiceOut *vo) {
    // header, pools (5 x 0x10), then the voice
    memcpy(vo, outbuf + sizeof(AudrenHeader) + 5 * sizeof(AudrenPoolOut), sizeof *vo);
}

int main(void) {
    for (int i = 0; i < SAMPLES; i++) pcm[i] = 16384;   // 0.5
    CioAudioConfig ac;
    memset(&ac, 0, sizeof ac);
    ac.backend = CIO_AUDIO_OUT_NONE, ac.channels = 2, ac.prefill_ms = 20;
    cio_audio_configure(&ac);
    CioAudrenParameter p;
    memset(&p, 0, sizeof p);
    p.sample_rate = RATE, p.sample_count = BLOCK, p.mix_buffer_count = 4, p.submix_count = 1, p.voice_count = 1;
    p.sink_count = 1, p.effect_count = 1, p.revision = CIO_AUDREN_REV(13);
    T_EQ_U64(cio_audren_work_buffer_size(&p), 0x10000);
    CioAudrenHooks hooks = {NULL, on_signal, NULL, 1};
    CioAudren *r = cio_audren_open(&p, &hooks);
    T_CHECK(cio_audren_state(r) == 1 && cio_audren_time_limit(r) == 100 && cio_audren_parameter(r)->voice_count == 1);
    static Update u;
    build(&u, PLAY_STARTED, 0);
    cio_audren_update(r, outbuf, sizeof outbuf, 0x10, &u, sizeof u);
    AudrenHeader oh;
    memcpy(&oh, outbuf, sizeof oh);
    T_CHECK(oh.revision == CIO_AUDREN_REV(13) && oh.memory_pools == 5 * 0x10 && oh.voices == 0x10 && oh.effects == 0x90 &&
            oh.sinks == 0x20 && oh.behavior == 0xb0 && oh.render_info == 0x10);
    T_EQ_U64(oh.total, 0x40 + 0x50 + 0x10 + 0x90 + 0x20 + 0x10 + 0xb0 + 0x10);
    T_CHECK(outbuf[0x40 + 0x50 + 0x10] == 3);   // the effect's status: enabled

    cio_audren_tick(r);   // stopped: nothing plays
    AudrenVoiceOut vo;
    cio_audren_update(r, outbuf, sizeof outbuf, 0x10, &u, sizeof u);
    voice_out(&vo);
    T_CHECK(vo.played_samples == 0 && signals == 1);

    cio_audren_set_running(r, 1);
    build(&u, PLAY_STARTED, 1);
    cio_audren_update(r, outbuf, sizeof outbuf, 0x10, &u, sizeof u);
    cio_audren_tick(r);
    float lr[BLOCK * 2];
    T_CHECK(cio_audren_last_block(r, lr, BLOCK) == BLOCK);
    // 0.5 x voice 0.5 into the submix, x 0.5 into the final mix: 0.125 on both; the buffer mix adds buffer 0 to 1
    T_CHECK(fabsf(lr[0] - 0.125f) < 1e-6f && fabsf(lr[1] - 0.25f) < 1e-6f && fabsf(lr[2 * BLOCK - 2] - 0.125f) < 1e-6f);
    cio_audio_set_volume(0.5f);   // the player's volume on top
    cio_audren_tick(r);
    cio_audren_last_block(r, lr, BLOCK);
    T_CHECK(fabsf(lr[0] - 0.0625f) < 1e-6f);
    cio_audio_set_volume(1.0f);
    cio_audren_update(r, outbuf, sizeof outbuf, 0x10, &u, sizeof u);
    voice_out(&vo);
    T_CHECK(vo.played_samples == 480 && vo.wave_buffers_consumed == 1);   // two blocks: the buffer is done
    uint64_t frames;
    memcpy(&frames, outbuf + oh.total - 0x10, 8);
    T_EQ_U64(frames, 2);   // render info: elapsed frames

    // a new buffer, then Stop: the next frame gives back what was queued (Ryujinx VoiceInfo semantics)
    build(&u, PLAY_STARTED, 0);
    u.voices[0].is_new = 0;
    cio_audren_update(r, outbuf, sizeof outbuf, 0x10, &u, sizeof u);
    cio_audren_tick(r);
    build(&u, PLAY_STOPPED, 1);
    cio_audren_update(r, outbuf, sizeof outbuf, 0x10, &u, sizeof u);
    cio_audren_tick(r);
    cio_audren_update(r, outbuf, sizeof outbuf, 0x10, &u, sizeof u);
    voice_out(&vo);
    T_CHECK(vo.wave_buffers_consumed == 2 && vo.played_samples == 0);
    cio_audren_tick(r);
    cio_audren_last_block(r, lr, BLOCK);
    T_CHECK(lr[0] == 0.0f);   // a stopped voice is silent
    T_CHECK(signals == 6 && cio_audren_live() == 1);
    cio_audren_set_voice_drop(r, 0.25f);
    T_CHECK(cio_audren_voice_drop(r) == 0.25f);
    cio_audren_close(r);
    T_CHECK(cio_audren_live() == 0);
    // IAudioDevice
    T_CHECK(!strcmp(cio_audio_device_name(), "AudioTvOutput") && cio_audio_output_channels() == 2);
    cio_audio_device_set_volume(NAN);
    T_CHECK(cio_audio_device_volume() == 0.0f);
    return T_DONE();
}
