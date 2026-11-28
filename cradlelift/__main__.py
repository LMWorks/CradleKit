# SPDX-License-Identifier: GPL-3.0-or-later
"""Command line of the lifter.

  python3 -m cradlelift gen --exefs <dir|file.nup> --out <dir> [--profile <file>] [--jobs N] [--modules a,b]
                            [--limit N] [--chunk-fns N] [--chunk-bytes B] [--big-fn B] [--mods DIR] [--image FILE]
  python3 -m cradlelift layout --exefs <dir|file.nup> [--profile <file>]     the module bases, one per line
  python3 -m cradlelift options                                              every option with its default
"""
import argparse
import sys
from dataclasses import fields
from pathlib import Path

from . import gen
from .layout import layout
from .options import Options
from .profile import Profile, load


def main(argv=None):
    ap = argparse.ArgumentParser(prog='cradlelift', description='AArch64 to C lifter for Switch games')
    sub = ap.add_subparsers(dest='cmd', required=True)
    g = sub.add_parser('gen', help='lift an ExeFS into C')
    g.add_argument('--exefs', type=Path, required=True, help='the ExeFS folder, or a .nup package')
    g.add_argument('--out', type=Path, required=True)
    g.add_argument('--profile', type=Path, help='the game\'s profile (TOML; cradlelift/profile.py)')
    g.add_argument('--modules', default='', help='comma-separated; default: the profile\'s, else every module')
    g.add_argument('--jobs', type=int, default=0, help='emit workers (default: by free memory and CPU count)')
    g.add_argument('--limit', type=int, default=0, help='emit only the first N functions of each module')
    g.add_argument('--chunk-fns', type=int, default=3000, help='functions per chunk at most')
    g.add_argument('--chunk-bytes', type=int, default=3000000, help='estimated bytes of C per chunk')
    g.add_argument('--big-fn', type=int, default=300000,
                   help='estimated bytes of C from which a function gets its own chunk')
    g.add_argument('--mods', type=Path, help='code mods folder (options.code_mods; default: mods/ beside --exefs)')
    g.add_argument('--image', type=Path, help='the enabled code mods\' bytes, JSON (options.code_mods)')
    g.add_argument('--no-manifest-options', action='store_true',
                   help='leave the profile name and changed options out of manifest.json (as the originals)')
    lo = sub.add_parser('layout', help='print the module bases')
    lo.add_argument('--exefs', type=Path, required=True)
    lo.add_argument('--profile', type=Path)
    sub.add_parser('options', help='list the options and their defaults')
    a = ap.parse_args(argv)
    if a.cmd == 'options':
        for f in fields(Options):
            print(f'{f.name} = {f.default!r}')
        return 0
    prof = load(a.profile) if a.profile else Profile()
    if a.cmd == 'layout':
        for n, b, s in layout(a.exefs, prof.window):
            print(f'{n:8} {b:#x} {s:#x}')
        return 0
    return gen.run(prof, a.exefs, a.out, jobs=a.jobs, limit=a.limit, chunk_fns=a.chunk_fns,
                   chunk_bytes=a.chunk_bytes, big_fn=a.big_fn,
                   modules=a.modules.split(',') if a.modules else None, mods_dir=a.mods, image_path=a.image,
                   manifest_options=not a.no_manifest_options)


if __name__ == '__main__':
    sys.exit(main())
