# CradleKit host input/output library

The host I/O shared by the Switch static-recompilation runtimes: the game window and its Vulkan surface, input (one
controller state per player for the HID services), the software keyboard, audio (the audio renderer service core,
its mixer and effects, and the output devices), and media decoding (movies: `media/README.md`). It is built as `libcradleio.a` next to the OS layer (`libcradlekit.a`),
which it uses; it does not use the graphics library.

SDL3 is the back end on Windows, Linux and macOS; the PS5 has its own (scePad, sceAudioOut, VK_KHR_display) and needs no
SDL emulation. Every component also has a back end for tests that needs no device.

## Conventions

As in `gfx/README.md`:

- Public headers are C, in `include/cradleio/`, prefix `cio_`. Implementation is C++20 without exceptions or RTTI; the
  audio renderer, mixer and effects and the two Switch 2 transports are carried-over C and stay C.
- What differs per game (key table, players, window title, fullscreen behaviour, SDK offsets, the texts of the
  keyboard dialog) is data handed to the component's start call. The library reads no environment variable and no
  settings file: the runtime maps its own settings onto `CioInputConfig` / `CioInputOptions`, `CioWindowConfig`,
  `CioAudioConfig`, `CioSwkbdConfig`.
- Nothing is allocated per frame or per poll: devices, players and rings are fixed arrays.
- Behaviour that is a choice has a switch: HD rumble (`rumble_hd`), HD rumble as a DualSense waveform
  (`rumble_haptics`), the delay effect's ring timing
  (`effect_reference_delay`), exclusive or borderless fullscreen (`fullscreen_exclusive`), keeping the client size in
  pixels across monitors (`keep_pixels_on_dpi`), fullscreen deferred to the first activation (`defer_fullscreen`).
- Logs and fatal errors go through `cio_set_hooks` (the runtimes' `rt_log` / `rt_fatal`).

## Layout

| Path | What it is |
|---|---|
| `include/cradleio/cio.h` | Version, the log and fatal hooks, the back ends of this build |
| `include/cradleio/cio_window.h` | Window, surface, size and modes, refresh, DPI, HDR state and format choice, vsync clock, fit rectangle |
| `include/cradleio/cio_input.h` | Ids, bindings, gates, six-axis fusion, HD rumble encoding, scripts, the input system |
| `include/cradleio/cio_swkbd.h` | `nn::swkbd::ShowKeyboard` |
| `include/cradleio/cio_audio.h` | Output streams, the audio renderer, IAudioDevice's state |
| `include/cradleio/cio_ui.h` | The settings window before the game, image decoding |
| `include/cradleio/cio_media.h` | Video and audio decoding streams, GPU frames, the demuxer, the per-game codec list (`media/README.md`) |
| `core/` | Version, hooks; `ps5_sce.h` (the console calls the homebrew SDK does not declare, AudioOut2 included) |
| `window/` | `window.cpp` the core; `window_sdl.cpp`, `ps5/window_ps5.cpp`, `window_fake.cpp` back ends; `win32/window_win32.cpp` the Windows helpers SDL lacks |
| `input/` | `input.cpp` the system (registry, players, merge, scripts, rumble, motion thread); `input_map.cpp` bindings and gates; `input_script.cpp`; `motion_fusion.cpp`; `switch_rumble.cpp`; `haptic_synth.cpp` (HD rumble as a two-actuator waveform); back ends `input_sdl.cpp`, `ps5/input_ps5.cpp` (+ `ps5/haptics_ps5.cpp`), `input_virtual.cpp`, `switch2.cpp` (+ `switch2_proto.h`, `linux/switch2_bluez.c`, `win32/switch2_win.c`) |
| `swkbd/` | `swkbd.cpp` the core; `win32/swkbd_win32.cpp` the native dialog |
| `audio/` | `audren.c` renderer, `audio_mixer.c`, `audio_effects.c`, `audio_reverb.c`, `audio_out.cpp` streams and devices |
| `media/` | `media.cpp` the core, `bitstream.cpp`, `media_ffmpeg.cpp` (FFmpeg: software, Vulkan Video, D3D11VA, VA-API, VideoToolbox; the demuxer), `media_vpx.cpp` (libvpx), `darwin/media_vt.cpp` (VideoToolbox directly), `win32/media_mf.cpp` (Media Foundation), `win32/d3d11_vk.cpp` (D3D11 frames into Vulkan), `ps5/media_ps5.cpp` (the console's decoders), `deps/build_ffmpeg.sh`, `tests/make_clips.py` |
| `ui/` | `ui_settings.cpp` the settings window before the game (rows handed in, values handed back; Dear ImGui on SDL_Renderer, software-drawn on macOS); `ui_image.cpp` PNG and JPEG decoding, raw deflate; `ui_vendor.cpp` the vendored Dear ImGui (`imgui/`) and stb_image (`stb/`), unchanged, compiled as one unit (`build.txt`: `imgui/` on the include path) |
| `third_party/SDL3/` | SDL 3.4.18's public headers (zlib); no SDL code |
| `tests/` | `t_io_*` tests, `x_ps5_haptics.cpp` (the console probe, never run by the tests), `link_<target>.txt`, `support_<target>.c` (the SDL3 stand-in of the cross targets) |

## The interface in brief

**Window.** `cio_window_init(&cfg)` brings video up before the Vulkan instance (`cio_window_vk_extensions`,
`cio_window_vk_presentable`); `cio_window_open` makes the window, `cio_window_surface` a surface. The renderer asks
`cio_window_size`, `cio_window_minimized`, and rebuilds the swapchain when `cio_window_dirty` (cleared by
`cio_window_take_dirty`). Settings changes go through `cio_window_apply(w, h, mode)`, which acts only on a change;
F11 and `cio_window_toggle_mode` switch between windowed and the last fullscreen mode and tell `on_mode` (the runtime
saves its setting there), and `on_resize` reports a window the player resized by hand; `display` picks the monitor
the window opens on and `icon_rgba` its icon. `cio_window_hdr` gives the display's HDR state, SDR white and headroom; `cio_hdr_pick`
chooses HDR10, scRGB or SDR from the surface's formats under a policy (DKB Recomp's `hdr = 1`, Orbitals' `auto` that
waits for the game to ask) and `cio_hdr_metadata` fills `VkHdrMetadataEXT`. `cio_window_vsync_bind` runs a callback
at 60 Hz (the runtimes signal their display events there). `cio_window_exit_begin` is the exit latch; the exit
sequence itself (saves, device release) stays the runtime's. macOS: the application calls `cio_window_main_thread()`
on the main thread.

**Input.** `cio_input_start(&cfg)` once, `cio_input_set_options(&opt)` and `cio_input_set_binds(lines)` whenever the
runtime's settings change, then `cio_input_poll(player, flags, &poll)`: Switch button bits (stick directions included),
stick axes, and the shortcuts that fired (`CIO_ACT_MENU`, `_FULLSCREEN`, `_OVERLAY`) for the runtime to act on.
Player 0 has the keyboard, the mouse camera and the script; every player has a device (hot swap as DKB Recomp, or
co-op: `player1_keep`, switched with `cio_input_set_player1_keep` when the game asks for more players), a remote keyboard or script lines `p<N>`. On PS5, connected DualSense pads are ordered by the console's `sceUserServiceGetLoginUserIdList` (1P–4P login slot order) and removed after the grace window when offline so disconnected pads do not occupy player slots. Rumble: `cio_input_rumble` (two
motors), `_hd` (Switch Pro / Joy-Con HD packets), `_stream` (every HD value: Switch 2 over Bluetooth, and the
DualSense's waveform haptics on the PS5); the runtime calls all three for every player, and each device takes one kind
at a time (see "DualSense haptics"). Motion:
`cio_input_motion(player)` is the player's fusion (`cio_motion_read` gives `nn::hid::SixAxisSensorState` records).
The pure parts (map, gates, script, fusion, encoder) are public for the runtimes' own tests.

**Software keyboard.** `cio_swkbd_configure(&cfg)` with the SDK's `KeyboardConfig` size and the catalog's texts, then
`cio_swkbd_show(arg, out, caller)` from the `ShowKeyboard` override; the runtime gives the guest thread's core up in the
`blocking` hook.

**Audio.** `cio_audio_configure(&cfg)` once. The renderer: `cio_audren_open` / `_update` / `_set_running` / `_close`
and the getters behind the runtime's IPC or sf front end; `CioAudrenHooks` translate guest buffers and signal the
renderer's event. `cio_audio_output_channels` and `cio_audio_device_*` answer IAudioDevice. `CioAudioStream` is the
ring and device pair the renderer writes into, usable on its own.

**Media.** `cio_media_open` a stream for a codec, `cio_media_send` packets, `cio_media_receive` frames (CPU planes, or
the hardware decoder's GPU frame: a `VkImage` on the renderer's device, a `CVPixelBuffer`, PS5 direct memory);
`cio_demux_*` reads MP4 / WebM / IVF from a file or the caller's callbacks. Which codecs and containers are built is the
game's list (`tools/build.py --media`); FFmpeg (and dav1d) is linked by the application. `media/README.md`.

## Building and testing

```sh
python3 tools/build.py --target darwin --lib io --run    # macOS (Homebrew SDL3)
python3 tools/build.py --target linux --lib io --tests   # cross; also win32, ps5 (compiled, not linked)
```

SDL3 is a link-time dependency the application provides. The library compiles against the vendored headers
(`third_party/SDL3/include`, put on the include path by `tools/build.py`); the darwin tests link Homebrew's
`libSDL3.dylib` (`tests/link_darwin.txt`); the linux and win32 tests link `tests/sdl3_standin.inc`, which refuses
`SDL_InitSubSystem`, because those sysroots have no SDL3.

Tests (checks passing on darwin, linux on the Linux VM 192.168.51.189, win32 on rea-msi, 2026-11-29):

| Test | What | Checks |
|---|---|---|
| `t_io_input_map` | tables, bind lines, remapping, sticks, mouse, rumble values, gates, hot-swap choice | 60 |
| `t_io_script` | parser (players, timed, waits), scheduler, clocks shifted by waits, summary | 27 |
| `t_io_motion` | fusion at rest, a known turn, gravity pull, restart, staleness, SDL axes, HD rumble bytes | 15 |
| `t_io_input` | the system with virtual pads: layouts, dead zone, keyboard, chord, block release, players, hot swap (player 1 kept or taken over, switched at run time), rumble paths (a haptic stream, `rumble_haptics` off, its fallback), two-player script (a scripted player 2 leaving when its lines end, none past `max_players`), recording, remote keyboard, motion thread | 65 |
| `t_io_haptics` | the HD rumble synthesizer: silence, band frequencies (Goertzel), clamps, continuity at value changes, stale fade, stereo separation, gain, s16 into channels 3/4 of four, the hand-over under a concurrent writer | 27 |
| `t_io_effects` | delay, reverb, compressor, 3D reverb against reference outputs of both runtimes' code | 7 |
| `t_io_audren` | a hand-built RequestUpdate (voice, submix, buffer-mix effect, sink): output status, mixed values, volume, stop | 18 |
| `t_io_stream` | prefill, order, underrun, stop flush, pacing figures, stall, overrun | 11 |
| `t_io_window` | fake back end: deferred fullscreen, topmost while focused, F11, settings on change, probes, exit latch, fit, HDR choice, vsync | 38 |
| `t_io_swkbd` | the request from a built ShowKeyboardArg, forced answers, filters, limits, UTF-8/16 | 15 |
| `t_io_media` | codec lists, demuxing, every built codec and back end against reference hashes, AAC, Annex B, seek, policy (`media/README.md`; needs the clips of `media/tests/make_clips.py`) | 219 on the Mac, 306 on rea-msi |
| `t_io_media_vk` | Vulkan Video and imported D3D11 frames on a renderer-made device, read by a graphics-queue copy | 68 on rea-msi, skipped on the Mac |
| `t_io_smoke` | real SDL window (hidden), audio device, gamepad list; skips cleanly without them | 3 on the Mac, skipped elsewhere |

`t_io_haptics` and the haptic checks of `t_io_input` (2026-11-29) ran on darwin; on linux and win32 they are built,
not yet run.

The effect references are the runtimes' own `audio_effects.c` / `audio_reverb.c` (DKB Recomp @ `465a0f1`, Orbitals @
`c7036a4`) compiled alone on the Mac; they agree with the library to 2e-5 on all three targets.

## DualSense haptics

A Switch game drives HD rumble: per side a low and a high band, each a frequency and an amplitude
(`nn::hid::VibrationValue`), up to about every 5 ms. A DualSense has a voice-coil actuator in each grip that plays a
waveform, so the frequencies can be kept instead of mapping the bands onto two motors.

**Synthesizer** (`input/haptic_synth.{h,cpp}`, OS-independent, C linkage). Per side two sine oscillators whose phase
never resets; a new value is reached over one ramp (5 ms): the frequency glides linearly in log f, the amplitude
linearly. Bands clamped to the Switch's encodable ranges (`switch_rumble.cpp`: low 40.875..626.5 Hz, high
81.75..1252 Hz), amplitudes to 0..1, the two together per side capped at 1, a soft knee above 0.9, a gain, a hard clamp.
No value for 250 ms fades the side out over 20 ms; zero amplitudes are exact zeros. The writer (`cio_hsynth_set`,
serialised by the input lock) hands values to the render thread through a triple buffer: lock-free, nothing allocated.
`cio_hsynth_render[_s16]` writes any two channels of an interleaved buffer (stereo on the PS5, channels 3/4 of the
DualSense's USB audio). Measured in `t_io_haptics`: the largest step between samples over 400 random low-band values up
to 200 Hz is 0.025 (bound 0.031; a phase reset at each value gives 0.97), over the full range 0.155 (bound 0.17).

**Input system.** `DeviceOps.stream_active(ctx, allowed)` makes "this device takes the stream" dynamic: a haptic pad
takes the two motors until its first streamed value starts the waveform, then the stream alone (`cio_input_rumble`
returns 0 for it), and the motors again once its stream failed or `rumble_haptics` (default 1) was turned off. Switch 2
pads have no `stream_active` and stream always, as before. `CioDeviceInfo.haptics` marks the pads that can. The library
streams for every player. A runtime that holds a full HD value calls `cio_input_rumble_value` for every player and
nothing else: it tries the waveform, then a Switch pad's HD packet, then the two motors with each band's stronger
side through the caller's curve, so the chain lives here and not in every runtime (DKB Recomp's `ov_input.c` still
drives the three calls itself, for player 0 only).

**PS5** (`input/ps5/haptics_ps5.cpp`, `input/ps5/input_ps5.cpp`). Facts used (the console's AudioOut2 interface, all
declared by hand in `core/ps5_sce.h`). `libSceAudioOut.sprx` exports these twelve functions under its separate library
`libSceAudioOut2`, not under the module-named library `libSceAudioOut`, so `sceKernelDlsym` returns `0x80020003` and a
single-library title link leaves them unresolved (0). The title link (`ps5-native-tool`) emits a second
`DT_SCE_IMPORT_LIB` entry for `libSceAudioOut2` under `libSceAudioOut.sprx` and binds `sceAudioOut2*` to it directly.
`cio_ps5_ao2` verifies that all twelve imported pointers resolved non-NULL (through a volatile load) before use; if an
older link tool leaves any entry unresolved, it logs once and the pads keep two motors.
- `sceAudioOut2Initialize()` once: success, "already initialised" (0x80268004) and "not ready" (0x80268008) all go on.
- A context per pad: parameters are six u32 (max ports, max object ports, guaranteed object ports, queue depth, grains,
  flags) and ten reserved u32, reset by `sceAudioOut2ContextResetParam`; here 2 ports, no object ports, queue depth 1,
  256 frames per grain (48 kHz), flags MAIN (1). `sceAudioOut2ContextQueryMemory` gives the size, the caller provides
  the memory (16 KiB aligned here), `sceAudioOut2ContextCreate` returns a u64 handle.
- `sceAudioOut2UserCreate(pad owner's user id, &user)`, a pointer-sized handle.
- A port: u16 type, u16 padding, u32 data format, u32 rate, u32 flags, the user handle (at 0x10), ten reserved u32; type 6
  is the pad's vibration, format `1 | 2 << 8` 16-bit stereo, 48000 Hz, flags 0. Left channel left actuator, right right.
- Per grain: `sceAudioOut2PortSetAttributes(port, attrs, 2)` with attributes {u32 id, padding, value pointer, size}:
  GAIN (1) one float per channel, PCM (0) a struct holding the grain's sample pointer; `sceAudioOut2ContextAdvance`;
  `sceAudioOut2ContextPush(ctx, 1)`, which blocks and paces the feeder thread. Teardown: port, user, context.
- `scePadSetVibrationMode`: 1 ADVANCED (the default), 2 COMPATIBLE, 3 COMPATIBLE2, 4 ADVANCED_AND_COMPATIBLE,
  5 ADVANCED_AND_COMPATIBLE2. COMPATIBLE is what turns waveform haptics off, so the pads are no longer put into it at
  open: the two-motor path sets it when it first drives the motors, the waveform sets ADVANCED (motors zeroed first).

Fallback per pad: if the ADVANCED mode, any AudioOut2 step or the feeder fails (40 grains in a row), the return code is
logged once, everything made is undone, and that pad uses the two-motor COMPATIBLE path for good (until it is opened
again); there is no other haptics route. While the waveform plays `d_rumble` and the rumble expiry do nothing. The
port goes (after a fade of one ramp) when the pad's player lets it go, its user signs out, `rumble_haptics` is turned
off, and at `cio_input_shutdown` (the back end's stop). Not played on a console yet.

**Probe** (`tests/x_ps5_haptics.cpp`, compiled with `--target ps5 --lib io --tests`): the first pad, AudioOut2 by hand
with every return code (the context parameters' defaults dumped), a 14 s pattern capped at 0.4 of full scale (160 Hz,
320 Hz, both, left only, right only, a 40 -> 1250 Hz sweep, amplitude steps) with the push timing per segment, teardown,
2 s through the library's `haptics_start`, then the two-motor path (COMPATIBLE, the large motor for 0.4 s); a 25 s
watchdog; log to stdout and `/data/hapticprobe_log.txt`. No GPU. To make a title of it, link it as a runtime's title is
linked (e.g. `dkb-cradle/tools/ps5/link-ps5.sh OUT RSP` with its own `DKB_TITLE_ID` and param.json): the response file
lists `build/ps5/io/tests/obj/x_ps5_haptics.o`, `build/ps5/io/tests/obj/test_config.o` (the `plat_config`),
`build/ps5/libcradleio.a` and `build/ps5/libcradlekit.a`; the script adds the CRT, the wraps of `src/ps5/link.txt` and
every SDK stub library (`libScePad`, `libSceAudioOut`, `libSceUserService` are the ones it uses). RADV and the AGC
stubs that script also links are unused here (a slimmer recipe can drop them); the empty `.gametext` maps nothing.
Run it as a title, not a payload, and only after the launch preflight.

**PC (not done).** A wired DualSense is also a USB audio device of four channels at 48 kHz whose channels 3/4 drive
the left/right actuators. The path would be: for an SDL gamepad that is a DualSense (054c:0ce6, 0df2) connected by
wire, the SDL audio output device whose name holds "DualSense" (or "Wireless Controller"), an `SDL_AudioStream` of 4
channels S16 or F32 at 48 kHz fed by `cio_hsynth_render(..., 4, 2, 3)` with channels 1/2 zero, and `stream` /
`stream_active` ops on the SDL device. SDL's own DualSense rumble turns audio haptics off on the pad, so no
`SDL_RumbleGamepad` may reach a pad that streams (one zero rumble when it starts). On macOS the device must be set to
four channels in Audio MIDI Setup (fewer: fall back). Left for later: matching the audio device to the pad (by name,
container id on Windows), hot plug, and a pad to test with.

## Scripted input

One event per line, `#` starts a comment. `[p<N> ]<tick> <BUTTON> [hold]` presses a button (A B X Y LCLICK RCLICK L R
ZL ZR PLUS MINUS LEFT UP RIGHT DOWN) at a 60 Hz tick of game time for `hold` ticks (4); `<tick> LSTICK|RSTICK x y
[hold]` sets a stick (up is +y). `@<ms> ...` runs on the world clock (milliseconds, hold in ms; 66.667 by default); in a
script with timed lines the untimed ones end where the world clock starts. `[time] wait world|file <name>
[timeout_ms]` holds the lines after it until the condition holds or times out (60 s), then shifts their clocks so they
read `time` there. The clocks are the runtime's (`CioInputConfig.clock_ticks`, `clock_world_us`); `cio_input_file_opened`
feeds `wait file`. The recording writes the same format. A live file's first line lists what is held now
(`A,B LSTICK:x:y`), read every sixth poll. A player with `p<N>` lines (N >= 2, within `max_players`) is connected from the script's start
until its last line has ended, then disconnected unless a device plays it.

## SDL3 and the Win32 window

The question was whether SDL3 can replace DKB Recomp's native Win32 window (`runtime/gfx_window_win.c`) including its
HDR path. It can; one small piece of Windows code stays (`window/win32/window_win32.cpp`, about 60 lines), not a window
back end.

- **HDR.** DKB Recomp's Win32 window has no HDR code. Its HDR path is the renderer's (`vk_hdr.c`): an HDR10 format among
  the surface's (`vk_hdr_surface_format`, VK_COLOR_SPACE_HDR10_ST2084_EXT with A2B10G10R10 / A2R10G10B10),
  `VK_EXT_hdr_metadata` (`vk_hdr_metadata`) and the encode passes. All of it works on a surface SDL creates
  (`SDL_Vulkan_CreateSurface` makes the same `VkWin32SurfaceKHR`). SDL3 adds what the Win32 window never had: whether
  the display is in HDR, its SDR white and headroom (SDL 3.4 `SDL_windowsmodes.c` `WIN_GetHDRProperties`:
  `IDXGIOutput6::GetDesc1`, HDR when the colour space is `DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020`, SDR white from
  `DisplayConfigGetDeviceInfo`'s SDR white level, headroom = MaxLuminance / 80 / SDR white; refreshed on
  `WM_DISPLAYCHANGE` with `SDL_EVENT_WINDOW_HDR_STATE_CHANGED`). That is the same detection Recompia does by hand in
  `gfx/extras/win_display.cpp`, except Recompia also requires the CCD advanced-colour flag. `cio_window_hdr` returns
  it and `cio_hdr_pick`'s `auto` uses it. scRGB: neither runtime uses it; `cio_hdr_pick` can choose
  R16G16B16A16_SFLOAT / extended sRGB linear (`allow_scrgb`), which is again the surface's, not the window's.
- **Refresh rate.** The Win32 window reads the exact rational rate with `QueryDisplayConfig`. SDL's is rational when
  DXGI's `FindClosestMatchingMode` matches the mode, else whole hertz (`WIN_GetRefreshRate`). The library keeps the
  `QueryDisplayConfig` read (`win32_refresh_hz`) and falls back to SDL's.
- **DPI.** Per-monitor v2 awareness is SDL's default (`SDL_WINDOWS_DPI_AWARENESS`); the DPI is
  `SDL_GetWindowDisplayScale` * 96. On a monitor at another scale SDL scales the client area with the DPI
  (`WM_GETDPISCALEDSIZE`: "we instead want the client size to scale linearly"); DKB Recomp kept it in pixels. The library
  sets the pixel size back on `SDL_EVENT_WINDOW_DISPLAY_SCALE_CHANGED` (`keep_pixels_on_dpi`). Not yet checked by hand on
  a two-monitor Windows machine.
- **Fullscreen.** DKB Recomp's "fullscreen" is a borderless popup kept topmost while the game has the focus (no display
  mode change: the flip-model present bypasses the compositor anyway). SDL does that as borderless fullscreen plus
  `SDL_SetWindowAlwaysOnTop`, toggled on focus by the core (`fullscreen_exclusive = 0`, the Windows default). SDL's
  exclusive mode (`ChangeDisplaySettingsExW` with `CDS_FULLSCREEN`) is available as `fullscreen_exclusive = 1`.
  `VK_EXT_full_screen_exclusive` is the renderer's choice in both cases.
- **Frame pacing.** The Win32 window does none; the present modes and the 60 Hz vsync clock are not window-system
  code (the clock is `window.cpp`'s, from `gfx_window.c`).
- **The rest.** Background windows (no activation: `SDL_HINT_WINDOW_ACTIVATE_WHEN_SHOWN`, `SDL_WINDOW_NOT_FOCUSABLE`;
  behind the user's windows: `win32_to_bottom`), the flashing taskbar button (`SDL_FlashWindow(SDL_FLASH_UNTIL_FOCUSED)`),
  fullscreen deferred to the first activation (the core), the icon resource (`SDL_HINT_WINDOWS_INTRESOURCE_ICON`), the
  IME detached (SDL does it until text input starts; `win32_detach_ime` too), keeping the system awake (SDL asks for the
  display only, `ES_DISPLAY_REQUIRED`; `win32_keep_awake` adds `ES_SYSTEM_REQUIRED` as DKB Recomp did), raw mouse
  motion and cursor confinement (SDL's relative mouse mode), F11 (the core). Alt+Enter was not bound and is not.
- **What SDL cannot do here:** nothing the window needs. The Win32 software-keyboard dialog stays native
  (`swkbd/win32/swkbd_win32.cpp`), because an edit control of Windows' own is the only text entry with a full IME
  until the runtimes have an overlay.

**Shipping SDL3.** The runtimes link SDL3 dynamically from SDL's release builds: `SDL3.dll` beside the exe on Windows
(the official `SDL3-<ver>-win32-x64.zip`, or a mingw build), `libSDL3.so.0` on Linux bundled beside the binary with
`$ORIGIN` in the rpath (Steam Runtime sniper also carries SDL3; the bundled one wins), `SDL3.framework` or
`libSDL3.0.dylib` in the app bundle's `Contents/Frameworks` on macOS. The version must be at least 3.4.18 (the vendored
headers; SDL3's ABI is stable within the major version). The PS5 build links no SDL.

## What was dropped or not done

- **Dropped:** DKB Recomp's Win32 window (`gfx_window_win.c`) and Win32 keyboard and mouse (`input_win.c`); the SDL
  emulation on the PS5 for input and audio (`sdl_ps5.h`, `input_ps5.c`'s SDL functions, Orbitals' `audio_ps5.c`): the
  library's own console back ends replace them; SDL virtual joysticks as the vehicle for Switch 2 pads and test pads
  (registry devices now; `DKB_TEST_PAD` and `ORBITALS_VIRTUAL_PADS` become `test_pad` / `virtual_pads`); environment and
  ini reading inside the I/O code. The pairing keys for Switch 2 pads come from a xorshift seeded by the clock
  instead of `SDL_rand_bits` (they only need to differ per host).
- **Changed on purpose:** the delay effect's ring is Orbitals' (one ring length, no dropout per tap) unless
  `effect_reference_delay` asks for DKB Recomp's reference timing; the 3D reverb ring is Orbitals' (wraps at the length
  its taps use); submixes are processed in dependency order (DKB Recomp) instead of by depth (Orbitals).
- **Kept in the runtimes:** the IPC / sf front ends of the audio renderer and IAudioDevice, the `nn::hid` services,
  the exit sequence, RenHDrum (via `rumble_claimed` and `device_attached`), Steam Remote Play's guest logic (via
  `device_filter`), the menu (via `CioWindowConfig.event`), `ui_text` catalogs (handed to swkbd as strings).
- **Not done:** DualSense waveform haptics on PC (USB audio; Bluetooth report 0x32) and their first console run (see
  "DualSense haptics"); a Switch 2 Bluetooth transport for macOS (CoreBluetooth; the runtimes have none either); `sceImeDialog`
  on the PS5 and a text entry on SDL hosts (the starting text is taken, as today); HDR on the PS5; the transports'
  threads are not stopped by `cio_input_shutdown` (as before); a Switch 2 pad's memory is kept after it disconnects
  (a few hundred bytes) rather than freed under a reader. The SDL window, audio and gamepad back ends ran on the Mac
  only (smoke test); on Windows and Linux they compile and link but ran against the stand-in.

## Migration

The runtimes rename their `input_map.h` ids to `CIO_*` (same values), build a `CioInputMap` from their default key
table, map their settings to the config structs at start and to `cio_input_set_options` / `cio_input_set_binds` /
`cio_window_apply` when their settings version changes, and call `cio_set_hooks(rt_log, rt_fatal)` first.

### DKB Recomp (`dkb-ps5/runtime`, @ 465a0f1)

| Deletes | Calls instead |
|---|---|
| `gfx_window_win.c:1-404`, `gfx_window_sdl.c:1-463`, `gfx_window_ps5.c:1-202`, `gfx_wsys.h` | `cio_window_*`; `vk_present.c:146,167,230,529,531,881,883,904` (`wsys_*`) become `cio_window_presented/size/minimized/open/surface`; `vk_device.c:128,271` `cio_window_vk_extensions/presentable` |
| `gfx_window.c:32-52` (dirty, focus), `113-143` (mode, size, refresh), `145-216` (vsync), `226-236` (fit) | `cio_window_dirty/take_dirty/mark_dirty`; `on_focus` calls `oe_set_focus` + `oe_push_message`; `cio_window_apply`, `cio_window_refresh_hz`; `cio_window_vsync_bind(fn)` with `fn` signalling the event of `ov_gfx.c:108`; `cio_fit_rect(..., aspect == stretch)` |
| `gfx_window.c:65-111` keeps the exit sequence | guarded by `cio_window_exit_begin`, `on_close` starts it |
| `vk_hdr.c:65-118` (format pick, metadata) | `cio_hdr_pick` (mode `CIO_HDR_ON` for `hdr = 1`), `cio_hdr_metadata` + `vkSetHdrMetadataEXT`; the encode passes (`120-393`) stay |
| `input.c:1-1328`, `input_win.c`, `input_sdl.c`, `input_ps5.c`, `input_wsys.h`, `input_win.h`, `input_sdl.h`, `sdl_ps5.h` (input part) | `cio_input_*`; `ov_input.c:82,113` `cio_input_poll(1 / 0, ...)` (actions: `menu_toggle`, `gfx_window_toggle_fullscreen`, `menu_perf_cycle`); `ov_input.c:377-384` `cio_input_rumble_stream/rumble/rumble_hd(p, ...)` for every player (the stream also feeds DualSense haptics on the PS5); `ov_input.c:511-531` `cio_input_motion(0)`, `cio_input_motion_start` |
| `input_map.c:1-496`, `input_script.c`, `motion_fusion.c`, `switch_rumble.c`, `switch2.c`, `switch2_bluez.c`, `switch2_win.c`, `switch2_proto.h` | the library's; `ui/binds_page.cpp` uses `cio_input_map_*` with its `CioInputMap` copy |
| `swkbd.c:1-126` (helpers), `swkbd.c:157-205` (body), `swkbd_win.c`, `swkbd_sdl.c`, `swkbd_ps5.c` | `ov_show_keyboard` becomes `ret_x(c, cio_swkbd_show(arg, str, caller))` with `blocking` doing `kern_core_away/back`; `arg_work_offset = RT_V143 ? 0x518 : 0x4d0` |
| `audren.c:1-415`, `audio_mixer.c:1-1062`, `audio_effects.*`, `audio_reverb.*` | `renderer_handler` (`audren.c:424-468`) calls `cio_audren_update/set_running/state/...`; `audren_manager_handler` (`496-530`) `cio_audren_open` with hooks `ipc_guest`, `kern_event_signal`; `renderer_close` (`470-481`) keeps `kern_core_away` around `cio_audren_close` |
| `audio_mixer.c:1064-1124` keeps IAudioDevice's IPC | answers from `cio_audio_device_*`, `cio_audio_output_channels` |

### Orbitals (`pmocer-latibro/runtime`, @ c7036a4 and the working tree of 2026-11-29)

| Deletes | Calls instead |
|---|---|
| `gfx/nvn/host/gfx_window_sdl.c`, `gfx_window_ps5.c`, `gfx_wsys.h` | `cio_window_*` from `gfx/nvn/host/gfx_present.c` (its `wsys_*` callers); `app_icon_set` / `app_icon_custom` in `on_window`; `background = 2` for `ORBITALS_BACKGROUND_WINDOW=hidden`; `gfx_window_shape` = `cio_window_shape` |
| `gfx/nvn/host/gfx_hdr.c` pick and metadata | `cio_hdr_pick` with `CIO_HDR_AUTO`, `wait_for_game = 1`, `game_asked` from `gfx_hdr_query`; `gfx_hdr_to_srgb8` stays (captures) |
| `input/` except `README.md` (`input.c`, `input_map.*`, `input_script.*`, `input_sdl.*`, `input_ps5.c`, `motion_fusion.c`, `switch2*`, `linux_switch2.c`, `darwin_switch2.c`) | `sdk/ov/ov_input.c:121,144` `cio_input_poll(player, ...)`; `input_player_mask` = `cio_input_player_mask`; Steam RPT (`steam/steam_rpt.c`): `device_filter` (Steam virtual pads by `steam_virtual`), `cio_input_remote_*`, `cio_input_key_of_usb`, `cio_input_guest_pads`; `ORBITALS_CTL` = `cio_input_script_inject`; `max_players = 2`, `player1_hot_swap = 0` |
| `sdk/swkbd/swkbd.c` helpers and body, `swkbd_sdl.c` | `cio_swkbd_show`, `arg_work_offset = 0x518` |
| `audio/audren.c`, `audio_mixer.c`, `audio_effects.*`, `audio_reverb.*`, `audio_ps5.c`, `platform/sdl_ps5.h` (audio part) | `audio/audren_sf.c:85,124` call `cio_audren_open/update`; its IAudioDevice objects answer from `cio_audio_device_*`; `ORBITALS_BACKGROUND_MUTE` = `cio_audio_set_background_mute` + `cio_audio_set_focus` from `on_focus`; `ORBITALS_AUDIO_RAW` = `raw_path`; `ORBITALS_TRACE=audio` = `trace` |

### Grapnel (`Grapnel`, @ 44047b8)

Grapnel's HID and audio are HLE of the `nn::` library functions, not services, so it keeps its HLE surfaces and its
own audio mixer (`host/nn_audio.c:173-718, 1210-1381`, an API-level renderer with no RequestUpdate parser) and takes the
devices, the window and the output from the library.

| Deletes | Calls instead |
|---|---|
| `host/display.c:128-168, 311-574` (Win32 window, wndproc, fullscreen, DPI), `host/posix/display_sdl.c:141-485` (SDL path, keeping the PS5 block `291-309` until `ps5_display_surface` moves to `window/ps5`), `host/hos_sdl.c:121-392` (SDL loader, window, events) | `cio_window_*`; `gpu/vk/vk_main.cpp:1551-1566` `cio_window_surface`, `1251-1261` `cio_window_size`, `1834-1869` `cio_window_refresh_hz`, `1614-1640` `cio_window_shape`; the renderer's `WM_APP+7..12` posts (`vk_menu.cpp:5739-5760, 6505, 6759, 6765, 6813`) become `cio_window_toggle_mode`, `cio_window_request_close` and Grapnel's own callbacks; `MkwVkWindow` (`vk_api.h:343-353`) is filled from the library |
| `host/nn_hid.c:53-59, 747-863` (XInput, pad reading), `279-301` (`game_in_front`), `host/pad_sdl.c:1-579`, `host/display.c:46-126, 170-307` (mouse, keys), `host/posix/hos_sdl_ps5.c:228-392, 474-621` (scePad) | `cio_input_poll(0, ...)` feeding `read_input` (`nn_hid.c:1057-1166`, kept with its OoT ocarina and flight logic); `cio_window_focused`; `cio_input_rumble_hd` / `cio_input_rumble` from `rumble_map` (`nn_hid.c:1343-1401`, its OoT boost kept as data); `cio_input_motion(0)` for the six-axis HLE (`1273-1331`) |
| `host/hos_motion.h`, `host/hd_rumble.h` | `cio_motion_*`, `cio_switch_rumble_*` (check `tests/test_motion.py` against `t_io_motion`) |
| `host/nn_audio.c:719-1208` (waveOut/WASAPI, device choice, WAV dump), `host/audio_output_devices.c`, `host/hos_sdl.c:394-605`, `host/posix/hos_sdl_ps5.c:121-226` (sceAudioOut) | `output_frame` writes into a `CioAudioStream` (`cio_audio_stream_write`); the 5 ms mixer thread (`nn_audio.c:1442-1475`) paces on `cio_audio_stream_fill`; `raw_path` for `HOS_AUDIO_DUMP`; volume and background mute (`1382-1441`) through `cio_audio_set_*` |
| `host/posix/win32_posix.c:1894-2045` (GetAsyncKeyState, GetForegroundWindow, PostMessage, waveOut on SDL), `host/posix/xinput.h`, `host/posix/mmsystem.h` | nothing: their callers moved to the library |

Grapnel has no software keyboard; its menu's text fields keep their own path (`rx_backend.c:242-285`), fed by the
window's `event` hook.
