# io/media: video and audio decoding

The decoders behind the runtimes' movie services (`nn::movie`'s `Decoder` and `Extractor`, `nn::codec`, a game's own
player): compressed packets in, pictures and PCM out, plus a demuxer for the containers games ship (MP4, WebM, IVF).
The interface is `include/cradleio/cio_media.h` (C); the code is C++20 without exceptions or RTTI.

## The interface in brief

**Streams.** `cio_media_open(&cfg, &s)` for one codec (`CIO_CODEC_H264`, `_HEVC` (reserved: decoded where a back end
has it), `_VP9`, `_AV1`, `_AAC`) with its configuration in either of the forms games hand over: the MP4 record (avcC,
hvcC, av1C, AudioSpecificConfig) in `extradata`, or Android's split `csd[0]` / `csd[1]` (Annex B SPS / PPS, as
`nn::movie::Decoder::Configure`'s MediaData has them). `cio_media_send` takes one packet (an access unit) with its
pts / dts in the stream's time base (microseconds by default) and a `user` value carried to its frame; H.264 / HEVC
packets may be Annex B or length-prefixed whatever the configuration's form. `cio_media_receive` hands out frames until
`AGAIN` (send more) or `EOF` (after an `CIO_PKT_EOS` packet); `cio_media_release` gives a frame back.
`cio_media_flush` drops what is in flight (a seek). Calls are synchronous on the caller's thread: call them from a host
thread with a normal stack, never from a guest stack (hos runs a decode thread per movie, as nxnative's
`hle_movie.c` does).

**Video frames.** Always the visible size (cropping applied), the colour description (matrix, range, primaries,
transfer as ISO/IEC 23091-4 numbers), and one of:
- CPU planes: NV12 or I420 (8-bit; P010 / I010 for 10-bit), with strides. `CIO_MEDIA_OUT_CPU` asks for them always
  (hardware frames are copied down), `pix_format` converts between NV12 and I420.
- a GPU frame (`CIO_MEDIA_OUT_GPU`): `CIO_GPU_VULKAN` a `VkImage` (G8_B8R8_2PLANE_420) on the renderer's device with
  a timeline semaphore; `CIO_GPU_VIDEOTOOLBOX` a `CVPixelBufferRef` (IOSurface backed, for zero-copy Metal later);
  `CIO_GPU_D3D11` an `ID3D11Texture2D` array slice; `CIO_GPU_PS5` direct memory mapped for the CPU and the GPU (the
  planes are that memory). `cio_media_map` makes CPU planes of any of them.

**Vulkan frames and the renderer's device.** gfx/core hands its `VkInstance`, `VkPhysicalDevice`, `VkDevice`, the
enabled extensions and features, and its queue families (with each decode family's `VkVideoCodecOperationFlagsKHR`) as
a `CioMediaVulkan`, per stream or once through `cio_media_configure`; `lock_queue` / `unlock_queue` serialise the
decoder's submissions with the renderer's on shared queues. The device needs `VK_KHR_video_queue`,
`VK_KHR_video_decode_queue`, the codec's `VK_KHR_video_decode_*`, synchronization2, timeline semaphores and YCbCr
samplers (the test's `io/tests/media_vk.h` makes such a device). To use a frame: `cio_media_gpu_begin` (locks the image,
refreshes `layout` / `wait_value`), submit work that waits on `semaphore` for `wait_value` and signals `wait_value + 1`,
store the layout the work leaves, `cio_media_gpu_end`. The images are created with concurrent sharing across the
families given, so the graphics queue reads them without an ownership transfer (`t_io_media_vk` copies them that way).
The decoder may still read a frame as a reference; it waits on the same semaphore.

**Audio.** Interleaved S16 (default) or F32 PCM at the stream's rate and channel count, one frame per AAC access unit
(1024 samples; the encoder's priming is not cut: the demuxer reports a negative first pts instead).

**Demuxer.** `cio_demux_open_file(path)` or `cio_demux_open(&io)` with the caller's read / seek / size callbacks (a
guest file through hos's fs, memory), then `cio_demux_track` (codec, extradata, size, rate, duration, frame rate),
`cio_demux_select`, `cio_demux_read` (packets in file order, microsecond timestamps, key flags), `cio_demux_seek`.
`CIO_DEMUX_ANNEXB` gives H.264 / HEVC in the form Android's MPEG4Extractor gives a guest decoder: Annex B packets and
`csd[0]` = SPS, `csd[1]` = PPS (HEVC: VPS + SPS + PPS in `csd[0]`). `cio_media_config_from_track` makes a stream
configuration of a track.

## Back ends

Hardware first where the frame can stay on the GPU, software only where the hardware lacks the codec.

- **FFmpeg's hwaccels** (`media_ffmpeg.cpp`): libavcodec parses the bitstream, keeps the DPB and drives Vulkan Video,
  D3D11VA, VA-API or VideoToolbox; this component picks the device, checks the codec against what the device reports
  (`VkQueueFamilyVideoPropertiesKHR`, the DXVA decoder profiles, `VTIsHardwareDecodeSupported`) and turns `AVFrame`s
  into `CioMediaFrame`s. A profile the hardware refuses after open (seen only when the SPS arrives) falls back to
  software inside libavcodec, and the frames say so (`CioMediaFrame.backend`).
- **VideoToolbox directly** (`CIO_MB_VIDEOTOOLBOX_DIRECT`, `darwin/media_vt.cpp`), no FFmpeg in the decode path: a
  `VTDecompressionSession` per stream from the parameter sets (H.264, HEVC; in band or in the configuration; a change
  makes a new session) or the av1C record (the MP4's, or one made from the first sequence header OBU), hardware only,
  asynchronous; samples are the access units with 4-byte lengths. VideoToolbox hands pictures out in decode order even
  with temporal processing, so they are put back in display order by the stream's reorder bound (H.264's
  `max_num_reorder_frames`, else its level's DPB size; HEVC's `sps_max_num_reorder_pics`; AV1 none). Frames are NV12
  `CVPixelBuffer`s backed by IOSurfaces and Metal-compatible; CPU planes lock the buffer (no copy on Apple silicon).
  `CIO_MEDIA_REALTIME` sets the session's RealTime property, `CIO_MEDIA_SYNCHRONOUS` turns asynchronous decompression
  off; neither changed the numbers below.
- **Media Foundation** (`CIO_MB_MEDIA_FOUNDATION`, `win32/media_mf.cpp`), no FFmpeg in the decode path: the system's
  synchronous decoder MFTs (Microsoft's H.264 decoder, the HEVC, VP9 and AV1 video extensions from the Store where
  installed: all four are on rea-msi) with a DXGI device manager on a D3D11 video device of this component's (the
  renderer's adapter by LUID when it gave a VkDevice), so they decode with DXVA and hand out NV12 / P010 texture array
  slices. It always runs in `MF_LOW_LATENCY` mode (display order kept: checked; see the measurements). CPU planes go
  through `IMF2DBuffer2::Lock2DSize`.
- **D3D11 frames into Vulkan** (`win32/d3d11_vk.cpp`): when the renderer gave its VkDevice and asks for GPU frames, a
  D3D11 frame (Media Foundation's, FFmpeg's D3D11VA) is handed out as Vulkan images on that device: a GPU copy of the
  slice and a small compute shader (compiled at first use with d3dcompiler_47) split it into two shareable textures,
  R8 luma and R8G8 chroma, each imported once (`VK_KHR_external_memory_win32`, D3D11_TEXTURE NT handles, dedicated
  allocations) from a ring of 8, and a shared `ID3D11Fence` per slot imported as a timeline semaphore
  (`VK_KHR_external_semaphore_win32`) orders it all: the frame's `wait_value` is signalled by D3D11 after the split,
  the consumer signals `wait_value + 1`, and D3D11 waits for that on the GPU before reusing the slot. The frame then
  has `image` (luma) and `image_uv` (chroma), `queue_family` = `VK_QUEUE_FAMILY_EXTERNAL` (acquire from there). The
  planes are separate because importing the NV12 texture as one G8_B8R8_2PLANE_420 image read its luma right but its
  chroma from the wrong place on the RTX 4060, and the next submission lost the device. No CPU round trip. The VkDevice
  needs the two extensions; without them the frames stay D3D11.
- **libvpx** (`CIO_MB_LIBVPX`, `media_vpx.cpp`): VP9 in software as DKB Recomp and Orbitals run it (four threads, row
  multithreading), built when the game's list has vp9; its frame buffers come from the stream's pool, so pictures are
  handed out without a copy.
- **The PS5's decoders** (`ps5/media_ps5.cpp`), below.

| Platform | Default video order | AAC | Frames | State |
|---|---|---|---|---|
| Windows | Vulkan Video, Media Foundation, D3D11VA, (VP9: libvpx), software; VP9 without Vulkan Video | software | `VkImage`s on the renderer's device | Built (mingw cross, FFmpeg DLLs); all tests pass on rea-msi (RTX 4060 Laptop, Iris Xe) |
| Linux | Vulkan Video, VA-API, (VP9: libvpx), software | software | `VkImage` | Built (cross, Vulkan; VA-API only when the sysroot has libva, which the Mac's has not); not run |
| macOS | VideoToolbox direct, FFmpeg's VideoToolbox, (VP9: libvpx), software | software | `CVPixelBuffer` | Built; all tests pass on the M4 Mac |
| PS5 | the console's decoder (AVC, HEVC, VP9), (VP9: libvpx), software (AV1 is software only) | the console's decoder, software | direct memory, CPU + GPU | Compiled and linked against the stub SDK; NOT RUN ON A CONSOLE |

`cio_media_default_order` gives the table's order (chosen by the measurements below); `cio_media_configure` reorders or
restricts it per codec at run time (`{CIO_MB_SOFTWARE}` forces libavcodec's software decoder, `{CIO_MB_LIBVPX}` libvpx
for VP9), a stream's `order` overrides both. Back ends not in the build (an FFmpeg hwaccel, a codec outside the game's
list, libvpx without vp9) answer `NO_BACKEND` and the next one is tried. A hardware back end with no device given makes
its own on the adapter `CioMediaConfig.device_hint[backend]` names (libavutil's device string; for Media Foundation a
DXGI adapter index), else the system's first one, which on a laptop is often the integrated GPU (on rea-msi Intel's
Vulkan driver crashed once in a flush on its own device; the renderer's device is the path that matters).

What the RTX 4060 Laptop (driver 32.0.15.7270) decodes in hardware, each path checked picture for picture against the
software references: Vulkan Video H.264, HEVC, AV1 (the driver exposes no `VK_KHR_video_decode_vp9` operation); D3D11VA
H.264, HEVC, VP9, AV1; Media Foundation (DXVA) H.264, HEVC, VP9, AV1, also imported into Vulkan. The Iris Xe decodes all
four through D3D11VA and Media Foundation as well. VideoToolbox on the M4 Mac (both ways): H.264, HEVC, AV1; no VP9.

DKB and Orbitals decode VP9 with libvpx and Grapnel AV1 with dav1d (Media Foundation as fallback on Windows). libvpx is
now this component's VP9 software default (bit-exact with libavcodec's VP9 on the test clips); moving DKB / Orbitals to
a hardware VP9 path (D3D11VA, the PS5's) still needs a picture and speed comparison on their own movies first.

### PS5

Video: the firmware's video decoder library (libSceVideodec2), loaded at run time with `sceSysmoduleLoadModule(0xcf)`
and `sceKernelLoadStartModule("/<sandbox word>/common/lib/libSceVideodec2.sprx")` (`cio_ps5_system_module`: a game sees /system under its sandbox word) + `sceKernelDlsym` (the homebrew SDK has no
stub library for it; a title that plays no movie does not import it). Facts used (from the console SDK's interface,
declared here by hand): a compute queue of the decoder's own (pipe 2, queue 2 by default; `ps5_compute_pipe` /
`_queue` choose others), three memories it asks for (heap; direct memory type C; type C shared, mapped CPU + GPU),
presets High 4.2 1920x1088 (5.2 3840x2160 above that), HEVC Main 4.1 / 5.1 with 6 DPB pictures, VP9 profile 0 4.1 /
5.1; one access unit per `sceVideodec2Decode`, which may write one picture in display order into the frame buffer the
call hands over (NV12, chroma at pitch x height); `Flush` hands out the remaining ones; a size change is an error
that needs `Reset`. Frame buffers are direct memory mapped CPU + GPU, so a frame is both CPU planes and a GPU-readable
image without a copy. What is inferred and unverified: that the decoder runs on the video hardware as its name and its
compute-queue and GPU memory requirements suggest; that a title may load it this way; the timestamps passed through
`attachedData` / the picture information; visible size from the stream (the decoder reports coded sizes).

Audio: the firmware also has an audio decoder library (libSceAudiodec: ATRAC9, MP3, MPEG-4 AAC (LC, HE-AAC; raw frames
with a sampling frequency index, or ADTS; up to 8 channels), Opus), one synchronous call per access unit, interleaved
16-bit / float / 24-bit output, with a two-frame output delay unless its "nondelay" mode is chosen, and a separate CPU
library (libSceAudiodecCpu, which carries only HE-VAG). The SDK headers do not say where libSceAudiodec runs; that it
is the hardware (audio co-processor) path is an inference from the separate "Cpu" library.

The PS5 uses the system's interfaces wherever there is one: AAC goes to libSceAudiodec first (nondelay mode, L R C LFE
Ls Rs order; raw frames with the AudioSpecificConfig's rate index and HE-AAC switch, or ADTS without one), and to
FFmpeg's software decoder only when the module does not load or the stream is outside what it takes (a rate outside
its twelve, more than 8 channels). A policy `{CIO_MB_SOFTWARE}` for AAC switches to software. What the software
decoder has for it: the desktops run and test it bit for bit, it takes any AudioSpecificConfig, and an AAC frame costs it
well under 0.1 ms of a Zen 2 core. Both PS5 decoders (video and audio) are unverified on hardware until a console test.

## Per-game codecs

Each game builds only the codecs and containers it uses: smaller binaries and fewer licences to list.

| Game | List |
|---|---|
| Raging Loop (nn::movie, MP4) | `h264,aac,mp4` |
| DKB Recomp | `vp9` (+ its container, e.g. `webm`) |
| Grapnel | `av1` (+ `ivf` / `mp4` if it demuxes here) |

1. FFmpeg for that list: `io/media/deps/build_ffmpeg.sh <target> --codecs h264,aac --containers mp4 --name ragingloop`
   (configure `--disable-everything` plus those decoders, parsers, hwaccels and demuxers; libdav1d only with `av1`)
   into `$CRADLEKIT_DEPS/<target>-ragingloop`. Without `--codecs` / `--containers` it builds the development superset
   into `$CRADLEKIT_DEPS/<target>`.
2. The library: `tools/build.py --target <t> --lib io --media h264,aac,mp4 --media-deps $CRADLEKIT_DEPS/<t>-ragingloop`.
   `--media` becomes `-DCIO_MEDIA_H264=1 -DCIO_MEDIA_AAC=1 -DCIO_MEDIA_MP4=1`, and `-DCIO_MEDIA_FFMPEG=1` with
   `-isystem <deps>/include` when FFmpeg is there; a game that builds io/ itself defines the same. `--media none` (or no
   define at all) builds no decoder.
3. At run time: `cio_media_codecs_built()` / `cio_media_containers_built()` / `cio_media_backends_built()` say what is
   in; opening a codec outside the list returns `CIO_MEDIA_ERR_NOT_BUILT`, a container outside it fails to open;
   `cio_media_configure` restricts or reorders back ends per codec.

Measured on the Mac (t_io_media with `-g`): the full build's test is 6.7 MB, the `h264,aac,mp4` build's 3.4 MB;
libavcodec.a 16.1 MB against 9.1 MB. The system back ends (VideoToolbox direct, Media Foundation, the PS5's) follow the
same list: they are built for the listed video codecs only.

## FFmpeg, dav1d and libvpx

FFmpeg 9.0.2 and dav1d 1.5.1 (pinned by hash in `deps/build_ffmpeg.sh`), built on the Mac into a folder outside the
repository (`$CRADLEKIT_DEPS`, default `/Volumes/Working/Git/nx/cradlekit-deps`), never committed. FFmpeg is configured
without `--enable-gpl` or `--enable-nonfree`: LGPL-2.1-or-later; dav1d BSD-2-Clause; both combined here under
CradleKit's GPL-3.0-or-later (`NOTICE.md`). Static libraries except on Windows, where FFmpeg is three DLLs
(`avcodec-63.dll` with dav1d inside, `avformat-63.dll`, `avutil-61.dll`; they need only KERNEL32, bcrypt and the UCRT)
with import libraries, shipped beside the exe as SDL3.dll is, so the llvm-mingw game build links them without mixing
runtimes. The superset's configure line (darwin; the other targets add their cross flags and hardware APIs, and each
prefix keeps its exact line in `ffmpeg-configure.txt`, its component list in `ffmpeg-components.txt`):

```
configure --arch=arm64 --cc=clang --disable-autodetect --disable-everything --disable-programs --disable-doc
  --disable-network --disable-avdevice --disable-avfilter --disable-swscale --disable-swresample --enable-pthreads
  --enable-decoder=h264,hevc,vp9,av1,libdav1d,aac --enable-parser=h264,hevc,vp9,av1,aac
  --enable-demuxer=mov,matroska,ivf,h264,hevc,aac --enable-libdav1d
  --enable-videotoolbox --enable-hwaccel=h264_videotoolbox,hevc_videotoolbox,vp9_videotoolbox,av1_videotoolbox
  --disable-shared --enable-static
win32: --target-os=mingw32 --enable-w32threads --enable-d3d11va --enable-vulkan
  --enable-hwaccel=<codec>_d3d11va,<codec>_d3d11va2,<codec>_vulkan --enable-shared --extra-ldflags=-static
linux: --target-os=linux --enable-vulkan --enable-hwaccel=<codec>_vulkan (and --enable-vaapi with libva)
ps5:   --target-os=freebsd with the console's compiler, no hardware API
```

libvpx 1.15.2 (the tag's `git archive`, pinned by hash; only with vp9 in the list), static on every target, into the
same prefix: `configure --target=<arm64-darwin23-gcc | x86_64-win64-gcc | x86_64-linux-gcc> --disable-vp8
--disable-vp9-encoder --enable-vp9-decoder --disable-examples --disable-tools --disable-docs --disable-unit-tests
--enable-static --disable-shared --enable-pic --enable-multithread --disable-webm-io --disable-libyuv` (x86: `--as=nasm`;
PS5 also `--disable-runtime-cpu-detect --disable-avx512`, as DKB Recomp builds it; Windows with Homebrew clang and the
MinGW-w64 sysroot). libvpx.a: 0.5 MB (darwin), 1.0 MB (linux). BSD-3-Clause with the WebM patent grant
(`LIBVPX-LICENSE.txt`, `LIBVPX-PATENTS.txt` in the prefix).

| Build | Sizes |
|---|---|
| darwin superset | libavcodec.a 16.1 MB, libavformat.a 3.5 MB, libavutil.a 2.9 MB, libdav1d.a 1.0 MB |
| darwin `h264,aac,mp4` | libavcodec.a 9.1 MB, libavformat.a 2.9 MB, libavutil.a 2.9 MB |
| win32 superset | avcodec-63.dll 8.4 MB, avformat-63.dll 0.6 MB, avutil-61.dll 1.2 MB |
| ps5 superset | libavcodec.a 24.1 MB, libavformat.a 5.0 MB, libavutil.a 3.6 MB, libdav1d.a 3.2 MB (unstripped) |

The Linux build on the 189 VM is not done (its disk is nearly full): the Mac cross-builds it; the tests compile and
link but were not run.

## Tests

The clips are made, never taken from a game: `python3 io/media/tests/make_clips.py DIR [--bench]` (Homebrew's ffmpeg:
testsrc2 640x360 at 30 pictures a second, 2 s, with a 440 / 880 Hz sine at 48 kHz; H.264 Main with B-frames + AAC in
MP4, HEVC in MP4, VP9 with hidden frames in WebM and IVF, AV1 in MP4 and IVF, raw H.264 and ADTS AAC), each video clip
with a `.ref` of every picture's FNV-1a hash and time as libavcodec decodes it. The tests read `CIO_MEDIA_CLIPS`
(default `./media-clips`); `CIO_MEDIA_VULKAN_DEVICE` / `CIO_MEDIA_D3D11_ADAPTER` pick the adapters the back ends open
for themselves.

| Test | Checks |
|---|---|
| `t_io_media` | the lists; NOT_BUILT for codecs and containers outside them; every built codec in software against the references (count, size, every picture's bytes, times; IVF against the same); AAC (rate, channels, length, the two tones by Goertzel, A/V start within 50 ms; MP4 and ADTS); the Annex B / csd-0 / csd-1 form; raw Annex B; seek and flush (the picture at 1 s equals the reference); NV12 output; a per-codec policy; every hardware back end with CPU copies and with GPU frames (all mapped), against the same references |
| `t_io_media_vk` | On a device the test makes as a renderer would (with the Win32 external memory and semaphore extensions): Vulkan Video's frames, and D3D11VA's and Media Foundation's imported into it, read by a graphics-queue copy ordered by their semaphores (acquired from `VK_QUEUE_FAMILY_EXTERNAL` when imported); every picture equals the reference; the decoder takes the renderer's queue lock |
| `b_io_media` | the benchmark below (not run by `--run`; `CIO_MEDIA_BENCH_REPS` runs per configuration, default 3) |

Results (2026-11-29): darwin, full build 219 checks (VideoToolbox both ways H.264, HEVC, AV1 bit-exact, also from IVF
with a made-up av1C; libvpx bit-exact; the real-time hint keeps display order), `h264,aac,mp4` build 78 checks; win32
on rea-msi 306 checks with the NVIDIA adapters (Vulkan Video H.264 / HEVC / AV1, D3D11VA, Media Foundation and libvpx,
all bit-exact) and `t_io_media_vk` 68 checks (Vulkan Video's own images, and D3D11VA's and Media Foundation's frames
imported into the device, all four codecs, read back by a graphics-queue copy and bit-exact); linux built and linked;
ps5 compiled and a trial link against the stub SDK has no unresolved media, FFmpeg or libvpx symbol.

## Measurements

`b_io_media` (2026-11-29), 1080p30 clips at 8 Mbit/s (`make_clips.py --bench`), 300 pictures, packets from memory,
each configuration run 3 (Mac) or 5 (Windows) times with a fresh stream and the run with the median time reported.
Modes: **gpu** the back end's own frame (Vulkan Video and imported frames: waited for on their semaphore, so "ready"
means decoded on the GPU; D3D11 textures and `CVPixelBuffer`s: at receive); **vk** a VkImage on the renderer's device
(D3D11 frames imported, the copy and split included and waited for); **cpu** CPU planes. Latency: from sending a
picture's packet to its frame being ready, B-frame reordering included. CPU: the process's time per picture
(libavcodec's software decoders use every core, libvpx 4 threads). Power was not measured (`powermetrics` needs root).

**M4 Mac** (macOS 26, idle):

| Codec | Back end | Pictures/s | CPU ms/picture | Latency avg / p95 ms |
|---|---|---|---|---|
| H.264 | VideoToolbox direct | 2465 | 0.17 | 2.7 / 3.7 |
| H.264 | FFmpeg's VideoToolbox | 263 | 0.52 | 11.3 / 27.7 |
| H.264 | software (libavcodec) | 1739 | 4.17 | 7.4 / 12.1 |
| HEVC | VideoToolbox direct | 2846 | 0.12 | 2.4 / 3.8 |
| HEVC | FFmpeg's VideoToolbox | 357 | 0.48 | 8.3 / 23.7 |
| HEVC | software | 581 | 7.40 | 21.9 / 32.9 |
| AV1 | VideoToolbox direct | 2434 | 0.12 | 1.6 / 2.9 |
| AV1 | FFmpeg's VideoToolbox | 461 | 0.35 | 7.3 / 21.0 |
| AV1 | software (dav1d) | 419 | 5.22 | 8.5 / 20.7 |
| VP9 | libvpx | 389 to 579 | 3.3 to 5.0 | 1.7 / 5.1 to 2.6 / 6.6 |
| VP9 | software (libavcodec) | 757 | 4.80 | 13.6 / 18.3 |

VideoToolbox direct is 6 to 9 times FFmpeg's hwaccel (which decodes synchronously, one picture per call) at a third of
its CPU time and a quarter of its latency; its CPU planes cost nothing extra (the IOSurface is locked, not copied).
`CIO_MEDIA_REALTIME` changed nothing measurable; synchronous decompression (`CIO_MEDIA_SYNCHRONOUS`) halves to quarters
the rate (514 / 1266 / 1118 pictures/s). Default: VideoToolbox direct, FFmpeg's VideoToolbox, software.

**rea-msi** (i9-13900H, RTX 4060 Laptop, driver 32.0.15.7270; Windows 11). The machine is shared: other processes held
it at 30 to 75 % CPU during the runs, and the same configuration varied by up to 3x between runs, so rates are
indicative; the CPU cost per picture and the order between back ends held across runs. A Vulkan renderer's view (the
frame in its VkDevice):

| Codec | Back end, into Vulkan | Pictures/s | CPU ms/picture | Latency avg / p95 ms |
|---|---|---|---|---|
| H.264 | Vulkan Video | 581 (714 to 719 in quieter runs) | 0.36 | 5.1 / 9.8 |
| H.264 | Media Foundation, imported | 543 | 0.94 | 5.4 / 9.0 |
| H.264 | D3D11VA, imported | 178 (618 in a quieter run) | 0.89 | 16.6 / 28.1 |
| HEVC | Vulkan Video | 415 (1326 quieter) | 0.36 | 6.8 / 16.2 |
| HEVC | Media Foundation, imported | 623 to 851 | 0.94 to 1.30 | 3.4 / 8.7 |
| HEVC | D3D11VA, imported | 348 (991 quieter) | 1.25 | 8.4 / 19.6 |
| VP9 | Media Foundation, imported | 683 to 847 | 0.94 to 1.25 | 1.1 / 1.9 |
| VP9 | D3D11VA, imported | 254 (878 quieter) | 0.94 | 3.9 / 6.3 |
| AV1 | Vulkan Video | 633 (1196 quieter) | 0.47 | 5.3 / 14.5 |
| AV1 | Media Foundation, imported | 466 to 821 | 1.15 to 1.61 | 1.2 / 3.4 |
| AV1 | D3D11VA, imported | 482 (1038 quieter) | 1.30 | 6.3 / 18.6 |

Without a Vulkan device (the frame as each gives it; D3D11 textures not waited for): D3D11VA 821 / 1395 / 1331 / 1343
and Media Foundation 889 / 1612 / 1483 / 1439 pictures/s (H.264 / HEVC / VP9 / AV1), both 0.3 to 1 ms of CPU.
CPU planes (a copy down): Vulkan 1.7 to 3.1 ms of CPU per picture, D3D11VA 4 to 6 ms, Media Foundation 0.9 to 1.8 ms of
CPU but 7.5 to 9 ms in receive (`Lock2D`), the slowest. Software: libavcodec 7.3 to 11.8 ms of CPU per picture (H.264
1040, HEVC 247, AV1 264 pictures/s with every core); VP9 libvpx 353 to 379 pictures/s at 8.8 to 9.6 ms of CPU and 2.6
to 2.8 ms latency against libavcodec's 337 to 362 pictures/s at 7.3 to 8.0 ms and 40 ms latency (frame threading);
both bit-exact with the references. Media Foundation without its low-latency mode held H.264 pictures back 35 ms on
average (160 ms with CPU planes): it now always runs in that mode.

What became the default on Windows: Vulkan Video first for H.264, HEVC and AV1 (its frames are the renderer's own
images: no copy, the least CPU per picture in every run, a few ms of latency); then Media Foundation imported into the
device, which beat D3D11VA imported the same way in rate and latency in the runs that had both in low-latency mode;
then D3D11VA; for VP9 (no Vulkan Video VP9 on this driver) Media Foundation, D3D11VA. Consumers that ask for CPU
planes get D3D11VA before Media Foundation. Then libvpx (VP9) and libavcodec's software decoders. Every order is
switchable per codec (`cio_media_configure`).

## What hos does with it (Raging Loop)

Raging Loop plays MP4 (H.264 Main + AAC) through `nn::movie` in subsdk0 (the OMX path). Two shapes, both served:

- The game gives packets (`movie::Extractor` runs as guest code, as nxnative found on Metroid Dread, and the host
  takes over `movie::Decoder` only): `Configure(MediaData)` gives the codec, `csd-0` / `csd-1` (Annex B SPS / PPS, or
  `avcc`), `width` / `height`, `channel-count` / `sample-rate`: `cio_media_open` with `csd[]` (or extradata),
  `output = CIO_MEDIA_OUT_CPU` and `pix_format = CIO_PIX_NV12` for the CPU output mode (NV12 into the client's buffer,
  stride = width as Unity expects) or `OUT_GPU` for a texture mode later; `sample_format = CIO_SAMPLE_S16` (the SDK's
  PCM16). `SendInputBufferForDecode(index, offset, size, time_us, flags)` is `cio_media_send` with `user = index` and
  `CIO_PKT_EOS` for the end flag; `AcquireOutputBufferIndex` is `cio_media_receive` (`AGAIN` = 0x100e "no output");
  `GetOutputBuffer` copies `planes` into the guest buffer; `ReleaseOutputBufferIndex` is `cio_media_release`; `Flush`
  is `cio_media_flush`; `GetOutputFormat` answers from `cio_media_info`. The events and the input-index bookkeeping
  stay in hos (nxnative `dm/host/hle_movie.c` has the protocol), on a host decode thread per decoder.
- The game gives a file (`Extractor::SetDataSource(path)` taken over): `cio_demux_open` with `CioMediaIo` callbacks
  reading the guest file through hos's fs (or `cio_demux_open_file` on a host path), `CIO_DEMUX_ANNEXB` so the tracks'
  `csd[]` and packets are what the guest's decoder expects; `GetTrackCount` / `GetTrackFormat` from `cio_demux_track`,
  `SelectTrack`, `ReadSampleData` / `GetSampleTime` / `Advance` from `cio_demux_read`, `SeekTo` from `cio_demux_seek`.

Before the first stream hos calls `cio_media_configure` with gfx/core's `CioMediaVulkan` (and any per-game policy).

## Files

| File | What |
|---|---|
| `media.cpp` | Names, lists, policy and default order, opening on the first back end that takes the stream, the packet form, CPU plane conversion |
| `bitstream.cpp` | avcC / hvcC to Annex B, length prefixes to start codes, AAC AudioSpecificConfig |
| `media_ffmpeg.cpp` | The FFmpeg back ends (software, Vulkan, D3D11VA, VA-API, VideoToolbox) and the demuxer |
| `media_vpx.cpp` | libvpx's VP9 decoder |
| `darwin/media_vt.cpp` | VideoToolbox directly |
| `win32/media_mf.cpp` | Media Foundation |
| `win32/d3d11_vk.cpp` | D3D11 frames imported into the renderer's VkDevice |
| `ps5/media_ps5.cpp` | The console's video and audio decoders |
| `media_int.h` | Internals: the stream, the back-end table, the build list |
| `deps/build_ffmpeg.sh` | FFmpeg and dav1d per target and per game list |
| `tests/make_clips.py` | The test clips and their references |

## Not done

- Nothing ran on a PS5 (the console decoders need the user's go-ahead for a console run); nothing ran on Linux.
- HDR / 10-bit streams are passed through (P010 / I010, Vulkan's 10-bit format) but not tested.
- The D3D11VA and Media Foundation devices are the back ends' own, not shared with a D3D renderer; there is none.
- No VideoToolbox-to-Metal import code (the frames are IOSurface-backed `CVPixelBuffer`s, ready for a
  `CVMetalTextureCache`); vendors' asynchronous hardware MFTs are not used (Microsoft's synchronous ones use DXVA).
- libvpx for Windows is built with Homebrew clang and the MinGW-w64 sysroot on the Mac and linked by the mingw-gcc
  tests; linking it into the llvm-mingw game build is not checked yet.
