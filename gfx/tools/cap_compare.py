#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Compares the presented images of two replays (gfx/cap/README.md): two renderers on one capture, a replay against
the capture's own images (`cap images`), or two settings of one renderer. Python standard library only.

  python3 gfx/tools/cap_compare.py A B [--threshold N] [--diff DIR]

A and B are PNG (or .rgba) files, or folders: images are paired by their frame number (the `-fNNNN` of the name).
A pixel differs when a channel differs by more than the threshold (default 2). Prints, per frame, the pixels that
differ, the largest and the mean channel difference; --diff writes a grey PGM per differing frame (brighter: larger).
Exit 0 when every pair matched, 1 when one differs, 2 on unreadable input.
"""
import argparse
import re
import struct
import sys
import zlib
from pathlib import Path


def read_png(path):
    """(width, height, rows of RGB bytes) of an 8-bit RGB or RGBA PNG, any filter."""
    data = path.read_bytes()
    if data[:8] != b'\x89PNG\r\n\x1a\n':
        raise ValueError(f'{path}: not a PNG')
    at, idat, w = 8, b'', None
    while at + 8 <= len(data):
        n, kind = struct.unpack('>I4s', data[at:at + 8])
        body = data[at + 8:at + 8 + n]
        if kind == b'IHDR':
            w, h, depth, color = struct.unpack('>IIBB', body[:10])
            if depth != 8 or color not in (2, 6):
                raise ValueError(f'{path}: only 8-bit RGB or RGBA')
            bpp = 3 if color == 2 else 4
        elif kind == b'IDAT':
            idat += body
        at += 12 + n
    if w is None:
        raise ValueError(f'{path}: no IHDR')
    raw = zlib.decompress(idat)
    stride = w * bpp
    rows, prev = [], bytearray(stride)
    for y in range(h):
        f, line = raw[y * (stride + 1)], bytearray(raw[y * (stride + 1) + 1:(y + 1) * (stride + 1)])
        for i in range(stride):
            a = line[i - bpp] if i >= bpp else 0
            b = prev[i]
            c = prev[i - bpp] if i >= bpp else 0
            if f == 1:
                line[i] = (line[i] + a) & 255
            elif f == 2:
                line[i] = (line[i] + b) & 255
            elif f == 3:
                line[i] = (line[i] + (a + b) // 2) & 255
            elif f == 4:
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                line[i] = (line[i] + (a if pa <= pb and pa <= pc else b if pb <= pc else c)) & 255
        prev = line
        rows.append(bytes(line) if bpp == 3 else bytes(v for k, v in enumerate(line) if k % 4 != 3))
    return w, h, rows


def read_rgba(path):
    data = path.read_bytes()
    w, h = struct.unpack('<II', data[:8])
    px = data[8:]
    return w, h, [bytes(v for k, v in enumerate(px[y * w * 4:(y + 1) * w * 4]) if k % 4 != 3) for y in range(h)]


def read_image(path):
    return read_rgba(path) if path.suffix == '.rgba' else read_png(path)


def compare(a, b, threshold):
    """(differing pixels, max channel difference, mean channel difference, per-pixel max list) or None on size."""
    wa, ha, ra = a
    wb, hb, rb = b
    if (wa, ha) != (wb, hb):
        return None
    over, worst, total, grey = 0, 0, 0, []
    for y in range(ha):
        for x in range(wa):
            d = max(abs(ra[y][3 * x + c] - rb[y][3 * x + c]) for c in range(3))
            total += sum(abs(ra[y][3 * x + c] - rb[y][3 * x + c]) for c in range(3))
            over += d > threshold
            worst = max(worst, d)
            grey.append(d)
    return over, worst, total / (3 * wa * ha), grey


FRAME = re.compile(r'-f(\d+)\.(png|rgba)$')


def pairs(a, b):
    if a.is_file() and b.is_file():
        return [(a.name, a, b)]
    def index(d):
        return {int(m.group(1)): p for p in sorted(d.iterdir()) if (m := FRAME.search(p.name))}
    ia, ib = index(a), index(b)
    return [(f'frame {k}', ia[k], ib[k]) for k in sorted(set(ia) & set(ib))]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('a', type=Path)
    ap.add_argument('b', type=Path)
    ap.add_argument('--threshold', type=int, default=2)
    ap.add_argument('--diff', type=Path, help='write a grey PGM of each differing frame here')
    args = ap.parse_args()
    ps = pairs(args.a, args.b)
    if not ps:
        print('cap_compare: no images to pair', file=sys.stderr)
        return 2
    bad = 0
    for name, pa, pb in ps:
        try:
            r = compare(read_image(pa), read_image(pb), args.threshold)
        except (OSError, ValueError, zlib.error) as e:
            print(f'cap_compare: {e}', file=sys.stderr)
            return 2
        if r is None:
            print(f'{name}: sizes differ')
            bad += 1
            continue
        over, worst, mean, grey = r
        print(f'{name}: {over} pixels differ (max {worst}, mean {mean:.3f})')
        if over:
            bad += 1
            if args.diff:
                args.diff.mkdir(parents=True, exist_ok=True)
                w, h, _ = read_image(pa)
                (args.diff / f'diff-{pa.stem}.pgm').write_bytes(
                    b'P5 %d %d 255\n' % (w, h) + bytes(min(255, d * 4) for d in grey))
    print(f'cap_compare: {len(ps)} pairs, {bad} differ')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
