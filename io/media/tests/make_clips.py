#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Makes the game-free clips t_io_media and b_io_media read, with the ffmpeg command-line tool (Homebrew's: libx264,
libx265, libvpx-vp9, libsvtav1, its AAC encoder), and their references.

  python3 io/media/tests/make_clips.py OUT_DIR [--bench]

Clips (2 s, 30 pictures a second, 640x360: H.264 and HEVC code 368 lines and crop 8, testing the cropping): testsrc2
with a 440 Hz (left) / 880 Hz (right) sine at 48 kHz.
  h264_aac.mp4  H.264 Main with B-frames + AAC-LC stereo (the shape of Raging Loop's movies)
  hevc.mp4      HEVC Main with B-frames (hvc1)
  vp9.webm      VP9 profile 0 with alternate reference (hidden) frames; vp9.ivf the same stream
  av1.mp4       AV1 main (SVT-AV1); av1.ivf the same stream
  h264.264      H.264 Annex B elementary stream; aac.aac ADTS
For each video clip CLIP.ref: one line per picture in presentation order, `pts_us width height fnv1a64` of the
picture's visible I420 planes as libavcodec decodes them (the 8-bit decoders are bit-exact, so every software decode
must match). --bench adds 1920x1080 clips of 10 s (bench_<codec>.mp4 / .webm, about 8 Mbit/s) for b_io_media.
Standard library only; never game data.
"""
import json
import subprocess
import sys
from pathlib import Path

FF = 'ffmpeg'


def run(args):
    subprocess.run([FF, '-hide_banner', '-loglevel', 'error', '-y'] + args, check=True)


def fnv(b):
    h = 0xcbf29ce484222325
    for x in b:
        h = ((h ^ x) * 0x100000001b3) & 0xffffffffffffffff
    return h


def reference(clip, w, h):
    """The decoded pictures' hashes and times (ffprobe for the times)."""
    probe = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
                            'frame=best_effort_timestamp_time', '-of', 'json', str(clip)],
                           check=True, stdout=subprocess.PIPE, text=True)
    times = [round(float(f['best_effort_timestamp_time']) * 1e6) for f in json.loads(probe.stdout)['frames']]
    raw = subprocess.run([FF, '-hide_banner', '-loglevel', 'error', '-i', str(clip), '-map', '0:v:0', '-f', 'rawvideo',
                          '-pix_fmt', 'yuv420p', '-'], check=True, stdout=subprocess.PIPE).stdout
    size = w * h + 2 * ((w + 1) // 2) * ((h + 1) // 2)
    n = len(raw) // size
    if n != len(times):
        sys.exit(f'make_clips: {clip}: {n} pictures but {len(times)} times')
    lines = [f'{times[i]} {w} {h} {fnv(raw[i * size:(i + 1) * size]):016x}' for i in range(n)]
    Path(str(clip) + '.ref').write_text('\n'.join(lines) + '\n')


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    bench = '--bench' in sys.argv[2:]
    w, h, d = 640, 360, 2
    src = ['-f', 'lavfi', '-i', f'testsrc2=size={w}x{h}:rate=30:duration={d}']
    snd = ['-f', 'lavfi', '-i', f'aevalsrc=0.5*sin(440*2*PI*t)|0.5*sin(880*2*PI*t):s=48000:d={d}']
    gop = ['-g', '30', '-pix_fmt', 'yuv420p']
    run(src + snd + ['-c:v', 'libx264', '-profile:v', 'main', '-bf', '2'] + gop +
        ['-c:a', 'aac', '-b:a', '128k', '-movflags', '+faststart', str(out / 'h264_aac.mp4')])
    run(src + ['-c:v', 'libx265', '-tag:v', 'hvc1', '-x265-params', 'bframes=2:log-level=error'] + gop +
        [str(out / 'hevc.mp4')])
    run(src + ['-c:v', 'libvpx-vp9', '-b:v', '600k', '-auto-alt-ref', '1', '-lag-in-frames', '16'] + gop +
        [str(out / 'vp9.webm')])
    run(['-i', str(out / 'vp9.webm'), '-c', 'copy', str(out / 'vp9.ivf')])
    run(src + ['-c:v', 'libsvtav1', '-preset', '10', '-svtav1-params', 'loglevel=0'] + gop + [str(out / 'av1.mp4')])
    run(['-i', str(out / 'av1.mp4'), '-c', 'copy', str(out / 'av1.ivf')])
    run(['-i', str(out / 'h264_aac.mp4'), '-map', '0:v', '-c', 'copy', '-bsf:v', 'h264_mp4toannexb', '-f', 'h264',
         str(out / 'h264.264')])
    run(['-i', str(out / 'h264_aac.mp4'), '-map', '0:a', '-c', 'copy', '-f', 'adts', str(out / 'aac.aac')])
    for clip in ('h264_aac.mp4', 'hevc.mp4', 'vp9.webm', 'av1.mp4'):
        reference(out / clip, w, h)
    if bench:
        bsrc = ['-f', 'lavfi', '-i', 'testsrc2=size=1920x1080:rate=30:duration=10']
        rate = ['-b:v', '8M', '-maxrate', '8M', '-bufsize', '16M']
        run(bsrc + ['-c:v', 'libx264', '-profile:v', 'high', '-bf', '2', '-preset', 'fast'] + rate + gop +
            [str(out / 'bench_h264.mp4')])
        run(bsrc + ['-c:v', 'libx265', '-tag:v', 'hvc1', '-preset', 'fast', '-x265-params', 'log-level=error'] + rate +
            gop + [str(out / 'bench_hevc.mp4')])
        run(bsrc + ['-c:v', 'libvpx-vp9', '-deadline', 'realtime', '-cpu-used', '8', '-row-mt', '1'] + rate + gop +
            [str(out / 'bench_vp9.webm')])
        run(bsrc + ['-c:v', 'libsvtav1', '-preset', '10', '-svtav1-params', 'loglevel=0', '-b:v', '8M'] + gop +
            [str(out / 'bench_av1.mp4')])
    print(f'make_clips: {out}')


if __name__ == '__main__':
    main()
