# SPDX-License-Identifier: GPL-3.0-or-later
"""Build the HOS loop regressions through the same verified mark-object pipeline as a port."""
import argparse
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('marker', type=Path)
    parser.add_argument('clang')
    parser.add_argument('flags', nargs=argparse.REMAINDER)
    args = parser.parse_args()

    kit = Path(__file__).resolve().parents[3]
    hos = kit / 'hos'
    includes = [kit / p for p in ('include', 'io/include', 'gfx/include', 'lift/rt')]
    includes += [p for p in sorted(hos.iterdir()) if p.is_dir() and p.name not in ('engines', 'tests')]
    flags = ['-O2', '-g', '-fno-strict-aliasing', *(f'-I{p}' for p in includes), *args.flags]
    with tempfile.TemporaryDirectory(prefix='hostmark-hos-') as tmp:
        for source in ('core/cfg.c', 'ipc/ipc.c', 'loader/loader.c'):
            obj = Path(tmp) / Path(source).with_suffix('.o').name
            subprocess.run([sys.executable, str(kit / 'tools/cradle_build.py'), 'mark-object',
                            str(args.marker.resolve()), str(hos / source), str(obj), args.clang, *flags], check=True)
            print(f'hostmark: verified {source}', flush=True)


if __name__ == '__main__':
    main()
