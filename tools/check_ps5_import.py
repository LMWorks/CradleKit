#!/usr/bin/env python3
"""Mac PS5 IMPORT round check. Use --full for the merge gate."""
import argparse
import subprocess
import sys
from pathlib import Path
from time import monotonic

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full', action='store_true', help='run all host graphics checks and cross-build Linux, Windows and Windows tests')
    parser.add_argument('--jobs', default=2, type=int, choices=(1, 2), help='simultaneous compiles')
    args = parser.parse_args()

    cache = () if args.full else ('--incremental',)

    def build(target, library, *options):
        print(f'Checking {target} {library} {" ".join(options)}', flush=True)
        start = monotonic()
        subprocess.run(
            [sys.executable, str(ROOT / 'tools/build.py'), '--target', target, '--lib', library,
             '--jobs', str(args.jobs), *cache, *options],
            cwd=ROOT, check=True,
        )
        print(f'{target} {library} completed in {monotonic() - start:.1f} s', flush=True)

    start = monotonic()
    selection = () if args.full else ('--test', 't_core_vk', '--test-arg=--ps5-import-only')
    build('darwin', 'gfx', '--run', *selection)
    targets = ('ps5', 'linux', 'win32') if args.full else ('ps5',)
    for target in targets:
        build(target, 'gfx', *(('--tests',) if target == 'win32' else ()))
        build(target, 'hos', '--media', 'none')
        if target == 'win32':
            build(target, 'kit', '--tests')
    print(f'{"Merge gate" if args.full else "Round check"} completed in {monotonic() - start:.1f} s')


if __name__ == '__main__':
    main()
