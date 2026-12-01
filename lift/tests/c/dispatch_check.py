# SPDX-License-Identifier: GPL-3.0-or-later
"""Build and run tests/c/dispatch_check.c with rt/dispatch.c, with and without RT_DISPATCH_SJLJ.

Usage: dispatch_check.py [--host native|x86_64] [--option abi=pinned ...]. Needs CradleKit's include/ (platform.h)
beside this repository, or CRADLEKIT=<its folder>. With lifter options, the rt_abi.h they give (cradlelift/gen.py
abi_header) is written into the work folder, so rt/dispatch.c is built for that calling convention.
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tests' / 'diff'))
from common import add_host_args, cflags_of, compiler, options_of, work_dir  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_host_args(ap)
    args = ap.parse_args()
    kit = Path(os.environ.get('CRADLEKIT', ROOT.parent)) / 'include'   # the lifter lives in CradleKit's lift/
    if not (kit / 'platform.h').exists():
        raise SystemExit(f'{kit}/platform.h not found: set CRADLEKIT')
    work = work_dir('dispatch', args)
    from cradlelift.gen import abi_header
    (work / 'rt_abi.h').write_text(abi_header(options_of(args)))
    rc = 0
    for extra in ([], ['-DRT_DISPATCH_SJLJ']):
        exe = work / ('dispatch_check' + ('_sjlj' if extra else '') + ('.exe' if sys.platform == 'win32' else ''))
        subprocess.check_call([compiler(), '-O1', '-Wall', *cflags_of(args).split(), *extra, '-I', str(work), '-I', str(ROOT / 'rt'),
                               '-I', str(kit), str(ROOT / 'rt' / 'dispatch.c'), str(ROOT / 'tests' / 'c' / 'dispatch_check.c'),
                               '-o', str(exe)])
        rc |= subprocess.run([str(exe)]).returncode
    return rc


if __name__ == '__main__':
    sys.exit(main())
