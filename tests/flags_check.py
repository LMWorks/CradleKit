# SPDX-License-Identifier: GPL-3.0-or-later
"""Build and run tests/flags_check.c: rt/cpu.h's function-local flag helpers against its packed flag helpers, at -O0
and -O1, for each host and FPCR model given. From DKB Recomp tests/flags_check.py @ 465a0f1.

Usage: flags_check.py [--host native|x86_64] [--define MACRO ...]
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tests' / 'diff'))
from common import MSYS_BIN, add_host_args, cflags_of, compiler, work_dir  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_host_args(ap)
    args = ap.parse_args()
    work = work_dir('flags', args)
    exe = work / ('flags_check.exe' if os.name == 'nt' else 'flags_check')
    env = dict(os.environ)
    if os.name == 'nt' and MSYS_BIN.exists():
        env['PATH'] = str(MSYS_BIN) + os.pathsep + env.get('PATH', '')
    for opt in ('-O0', '-O1'):
        # As the games' builds compile on x86: -march for the FP lowering, and denormals left to MXCSR.DAZ.
        subprocess.check_call([compiler(), opt, *cflags_of(args).split(), '-fno-strict-aliasing', '-I', str(ROOT / 'rt'),
                               str(ROOT / 'tests' / 'flags_check.c'), '-o', str(exe)], env=env)
        print(opt, end=': ', flush=True)
        if subprocess.run([str(exe)], env=env).returncode:
            return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
