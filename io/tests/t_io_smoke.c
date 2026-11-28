// SPDX-License-Identifier: GPL-3.0-or-later
// Smoke test of the real back ends: an SDL window (hidden), an output device playing silence for a moment, the
// gamepad list. Each part skips cleanly, with the reason, when this machine has no display, no Vulkan loader, no audio
// device or no SDL3 at all (the cross targets link a stand-in that refuses to start).
#include <stdio.h>
#include <string.h>

#include "cradleio/cio.h"
#include "cradleio/cio_audio.h"
#include "cradleio/cio_input.h"
#include "cradleio/cio_window.h"
#include "platform.h"
#include "t.h"

int main(void) {
    printf("smoke: back ends in this build: %#x\n", cio_backends());
    CioWindowConfig w;
    memset(&w, 0, sizeof w);
    w.backend = CIO_WINDOW_SDL, w.title = "CradleKit smoke", w.width = 640, w.height = 360, w.background = 2;
    if (!(cio_backends() & CIO_HAVE_SDL3) || !cio_window_init(&w)) printf("smoke: window skipped (no SDL video or no Vulkan loader)\n");
    else {
        const char *ext[8];
        int n = cio_window_vk_extensions(ext, 8);
        T_CHECK(n >= 2);
        if (cio_window_open()) {
            int ww, hh;
            cio_window_size(&ww, &hh);
            printf("smoke: window %dx%d pixels, %d instance extensions, refresh %.3f Hz, dpi %u\n", ww, hh, n,
                   cio_window_refresh_hz(), cio_window_dpi());
            T_CHECK(ww > 0 && hh > 0);
            float white, headroom;
            printf("smoke: display HDR %d (white %.0f nits, headroom %.2f)\n", cio_window_hdr(&white, &headroom), white, headroom);
        } else printf("smoke: window not opened (no display?)\n");
    }

    CioAudioConfig ac;
    memset(&ac, 0, sizeof ac);
    ac.backend = CIO_AUDIO_OUT_AUTO, ac.channels = 2, ac.prefill_ms = 20;
    cio_audio_configure(&ac);
    CioAudioStreamSpec spec = {48000, 2, 240};
    CioAudioStreamInfo info;
    CioAudioStream *s = cio_audio_stream_open(&spec, &info);
    if (!info.device_ok) printf("smoke: audio skipped (no output device)\n");
    else {
        static float silence[240 * 2];
        cio_audio_stream_set_playing(s, 1);
        for (int i = 0; i < 40; i++) {   // 200 ms of silence, one 5 ms block at a time
            cio_audio_stream_write(s, silence, 240);
            plat_sleep_ms(5);
        }
        CioAudioStats st;
        cio_audio_stream_stats(s, &st);
        printf("smoke: audio device '%s', period %d frames, the device took %llu frames\n", info.device, info.period,
               (unsigned long long)st.callback_frames);
        T_CHECK(st.callback_frames > 0);
    }
    cio_audio_stream_close(s);

    CioInputConfig ic;
    memset(&ic, 0, sizeof ic);
    if (!cio_input_start(&ic)) printf("smoke: gamepads skipped (no gamepad back end)\n");
    else {
        CioDeviceInfo d[8];
        int n = cio_input_devices(d, 8);
        printf("smoke: %d gamepads\n", n);
        for (int i = 0; i < n; i++) printf("smoke:   %s (%04x:%04x)\n", d[i].name, d[i].vendor, d[i].product);
        cio_input_shutdown();
    }
    return T_DONE();
}
