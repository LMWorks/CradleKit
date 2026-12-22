// SPDX-License-Identifier: GPL-3.0-or-later
// Output streams headless (cio_audio.h, the PULL back end standing in for a device): the prefill after start and after
// an underrun, the order of frames, the stop that drops what was queued, the pacing figures and the stall.
#include <string.h>

#include "cradleio/cio_audio.h"
#include "platform.h"
#include "t.h"

static float block[240 * 2], got[480 * 2];

static void write_block(CioAudioStream *s, float v) {
    for (int i = 0; i < 480; i++) block[i] = v;
    cio_audio_stream_write(s, block, 240);
}

int main(void) {
    CioAudioConfig c;
    memset(&c, 0, sizeof c);
    c.backend = CIO_AUDIO_OUT_PULL, c.channels = 2, c.prefill_ms = 20;
    cio_audio_configure(&c);
    CioAudioStreamSpec spec = {48000, 2, 240};
    CioAudioStreamInfo info;
    CioAudioStream *s = cio_audio_stream_open(&spec, &info);
    T_CHECK(info.device_ok && info.channels == 2 && info.period == 240 && info.target == 960);
    int64_t have, target, period;
    T_CHECK(!cio_audio_stream_fill(s, plat_now_ns(), &have, &target, &period));   // not playing
    cio_audio_stream_set_playing(s, 1);
    for (int i = 0; i < 3; i++) write_block(s, 0.1f * (i + 1));
    cio_audio_stream_pull(s, got, 240);
    T_CHECK(got[0] == 0 && got[479] == 0);   // 720 frames < the 960-frame prefill: silence
    T_CHECK(cio_audio_stream_fill(s, plat_now_ns(), &have, &target, &period) && have == 720 && target == 960 && period == 240);
    write_block(s, 0.4f);
    cio_audio_stream_pull(s, got, 480);   // ready: the oldest frames first
    T_CHECK(got[0] == 0.1f && got[479] == 0.1f && got[480] == 0.2f && got[959] == 0.2f);
    CioAudioStats st;
    cio_audio_stream_pull(s, got, 480);   // 480 left
    cio_audio_stream_pull(s, got, 240);   // none: an underrun, silence, and the prefill again
    cio_audio_stream_stats(s, &st);
    T_CHECK(st.underruns == 1 && st.missing_frames == 240 && st.written == 960 && got[0] == 0);
    write_block(s, 0.5f);
    cio_audio_stream_pull(s, got, 240);
    T_CHECK(got[0] == 0);   // waiting for the prefill after the underrun
    // stop: what was queued goes
    for (int i = 0; i < 4; i++) write_block(s, 0.6f);
    cio_audio_stream_set_playing(s, 0);
    cio_audio_stream_pull(s, got, 240);
    T_CHECK(got[0] == 0 && cio_audio_stream_queued(s) == 0);
    cio_audio_stream_set_playing(s, 1);
    for (int i = 0; i < 4; i++) write_block(s, 0.7f);
    cio_audio_stream_pull(s, got, 240);
    T_CHECK(got[0] == 0.7f);
    // a stall: no request for longer than the stall time, the producer keeps its own time
    T_CHECK(!cio_audio_stream_fill(s, plat_now_ns() + 1000000000ull, &have, &target, &period));
    // overrun: a full ring drops the block
    for (int i = 0; i < 160; i++) write_block(s, 0.8f);
    cio_audio_stream_stats(s, &st);
    T_CHECK(st.overruns > 0);
    cio_audio_stream_close(s);
    return T_DONE();
}
