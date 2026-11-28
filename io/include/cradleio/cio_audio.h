// SPDX-License-Identifier: GPL-3.0-or-later
// Host audio (io/audio/): the audio renderer service core (nn::audio's RequestUpdate wire format, voices, mixes,
// splitters, effects, sinks), its mixer, and the output back ends (SDL3 on the desktop, sceAudioOut on the PS5, none).
// The runtimes keep their front ends (DKB Recomp's audren:u IPC handler, Orbitals' sf objects, Grapnel's nn::audio HLE)
// and call this core; IAudioDevice's state is here too.
//
// Two layers a runtime can use on their own:
// - CioAudioStream: a lock-free ring of interleaved float frames played by an output device, paced by the device's
//   clock (Grapnel's own mixer writes into one).
// - CioAudren: the renderer: RequestUpdate parsing, the render thread and the mixer, writing into a CioAudioStream.
#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ---- settings, once at start (CioAudioConfig) and live (the setters)

// PULL: no device; the application (or a test) pulls frames with cio_audio_stream_pull as a device would.
enum { CIO_AUDIO_OUT_AUTO, CIO_AUDIO_OUT_SDL, CIO_AUDIO_OUT_PS5, CIO_AUDIO_OUT_NONE, CIO_AUDIO_OUT_PULL };
typedef struct {
    int backend;             // CIO_AUDIO_OUT_* [AUTO: SDL on the desktop, sceAudioOut on the PS5]
    int channels;            // 0 auto (6 when the default device has 6 or more), 2 or 6
    int prefill_ms;          // queued audio the output waits for after start or underrun, 0..500 [20]
    int trace;               // the level line every 5 s, voices run dry, pauses (DKB_TRACE=audio / ORBITALS_TRACE=audio)
    const char *raw_path;    // every rendered block appended as float32 at the output rate and channels; NULL none
    // The delay effect's ring: 0 one ring length for the cursor and the taps (no dropout; Orbitals, totk-pc-recomp
    // d22a19c), 1 the reference DelayLine timing for sample comparisons (DKB Recomp)
    int effect_reference_delay;
} CioAudioConfig;
void cio_audio_configure(const CioAudioConfig *c);   // before the first stream or renderer
void cio_audio_set_volume(float v);           // the player's volume 0..1 on top of the game's own
void cio_audio_set_background_mute(int on);   // silent while the window is out of focus (cio_audio_set_focus)
void cio_audio_set_focus(int focused);
int cio_audio_output_channels(void);          // 2 or 6: what IAudioDevice reports and the output opens with (decided once)

// ---- output streams

typedef struct CioAudioStream CioAudioStream;
typedef struct {
    int rate;                // frames per second
    int channels;            // 2 or 6 (FL FR C LFE RL RR); the device may give 2: see info.channels
    int block;               // the producer's block size in frames (the renderer's sample_count) [240]
} CioAudioStreamSpec;
typedef struct {
    int device_ok;           // a device plays it (0: frames are taken and dropped, the timer paces)
    int channels;            // what the stream takes per frame
    int period;              // the device's request size in frames
    int target;              // queued frames the producer is paced to
    char device[128];
} CioAudioStreamInfo;
CioAudioStream *cio_audio_stream_open(const CioAudioStreamSpec *spec, CioAudioStreamInfo *info);
void cio_audio_stream_close(CioAudioStream *s);
// Producer side (one thread). write: never blocks; a full ring (a device stall) drops the block (counted).
void cio_audio_stream_write(CioAudioStream *s, const float *frames, int n);
// 1 while the device paces the producer: *have queued frames, *target, *period (frames). 0: no device, stopped or
// stalled, the producer keeps time on its own.
int cio_audio_stream_fill(CioAudioStream *s, uint64_t now_ns, int64_t *have, int64_t *target, int64_t *period);
// Playing or not: stopping drops what was queued before the stop; starting waits for the prefill again.
void cio_audio_stream_set_playing(CioAudioStream *s, int playing);
typedef struct { uint64_t written, underruns, overruns, missing_frames, callback_frames, callback_nonzero, skipped_frames; } CioAudioStats;
void cio_audio_stream_stats(CioAudioStream *s, CioAudioStats *out);
int cio_audio_stream_queued(CioAudioStream *s);
// Pulls frames as the device would (tests, and an application that drives its own device). Lock-free.
void cio_audio_stream_pull(CioAudioStream *s, float *out, uint32_t frames);

// ---- the audio renderer (nn::audio)

// AudioRendererParameterInternal, as OpenAudioRenderer and GetWorkBufferSize take it.
typedef struct {
    int32_t sample_rate, sample_count, mix_buffer_count, submix_count, voice_count, sink_count, effect_count,
        performance_frame_count;
    uint8_t voice_drop_enabled, unknown, rendering_device, execution_mode;
    int32_t splitter_count, splitter_destination_count;
    uint32_t external_context_size, revision;
} CioAudrenParameter;
#define CIO_AUDREN_REV(n) (0x30564552u + ((uint32_t)(n) << 24))   // "REVn"

typedef struct CioAudren CioAudren;
typedef struct {
    // A client buffer (wave buffers, ADPCM coefficients, aux and capture rings, circular sinks) as a host pointer;
    // NULL hook: guest address == host address. The hook is fatal for a range outside guest memory.
    void *(*guest)(void *user, uint64_t addr, uint64_t size);
    void (*signal)(void *user);   // one frame rendered: the renderer's system event
    void *user;
    int manual;                   // no render thread: cio_audren_tick renders a frame (tests)
} CioAudrenHooks;

// Invalid parameters and malformed updates are fatal (cio_set_hooks), as the console's audio service aborts.
CioAudren *cio_audren_open(const CioAudrenParameter *p, const CioAudrenHooks *h);
uint64_t cio_audren_work_buffer_size(const CioAudrenParameter *p);
// RequestUpdate: in -> out (the output status the client expects); perf_size is the performance buffer's size.
void cio_audren_update(CioAudren *r, void *out, uint64_t out_size, uint64_t perf_size, const void *in, uint64_t in_size);
void cio_audren_set_running(CioAudren *r, int on);   // Start (1) / Stop (0)
uint32_t cio_audren_state(CioAudren *r);             // 0 started, 1 stopped
const CioAudrenParameter *cio_audren_parameter(CioAudren *r);
void cio_audren_set_time_limit(CioAudren *r, uint32_t pct);
uint32_t cio_audren_time_limit(CioAudren *r);        // 100 when never set
void cio_audren_set_voice_drop(CioAudren *r, float v);   // SetVoiceDropParameter: kept for the getter
float cio_audren_voice_drop(CioAudren *r);
void cio_audren_close(CioAudren *r);
void cio_audren_tick(CioAudren *r);                  // manual mode: one frame (prepare, mix, advance, signal)
// The last rendered block of the device sink (interleaved, cio_audio_output_channels per frame); returns its frames.
int cio_audren_last_block(CioAudren *r, float *out, int max_frames);
long cio_audren_live(void);                          // renderers whose render tick runs

// ---- IAudioDevice: one output device, which does not change
const char *cio_audio_device_name(void);            // "AudioTvOutput"
float cio_audio_device_volume(void);
void cio_audio_device_set_volume(float v);           // non-finite reads as 0

#ifdef __cplusplus
}
#endif
