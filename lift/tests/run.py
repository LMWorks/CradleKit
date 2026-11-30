#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Run every game-free test, in every host and guest-model configuration this machine can run, and print one line per
run. Exit 0 when every gating run passed.

Usage: python3 tests/run.py [--quick] [--jobs N] [--only NAME ...] [--abi c|pinned]

On an Apple silicon Mac the x86-64 runs execute under Rosetta 2. Runs marked "info" are not gates: they show a
configuration whose findings are documented in README.md ("Tests") rather than fixed. --abi pinned runs every test that
takes lifter options with options.abi = 'pinned' (the instruction-level tests lift one instruction into a function of
their own, so only the convention around it changes). The dispatch test and, when CRADLELIFT_TEST_EXEFS names a game's
ExeFS, the whole-function test (tests/diff/func.py, the one test that needs a game) run under both conventions anyway.
"""
import argparse
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable


def runs(quick, jobs, abi='c'):
    enc = ['--encodings', '3000', '--cases', '4', '--no-validity'] if quick else []
    j = ['--jobs', str(jobs)]
    pinned = ['--option', "abi='pinned'"]
    x86 = platform.machine().lower() in ('amd64', 'x86_64') or (sys.platform == 'darwin' and _rosetta())
    arm = platform.machine().lower() in ('arm64', 'aarch64')
    out = [
        ('unit', [PY, '-m', 'unittest', 'discover', '-s', 'tests/unit'], True),
        ('dispatch', [PY, 'tests/c/dispatch_check.py'], True),
        ('dispatch pinned', [PY, 'tests/c/dispatch_check.py'] + pinned, True),
        ('flags', [PY, 'tests/flags_check.py'], True),
        ('excl_mt', [PY, 'tests/excl_mt.py'], True),
        ('excl_mt cas', [PY, 'tests/excl_mt.py', '--define', 'RT_EXCL_CAS'], True),
        ('atomic', [PY, 'tests/diff/atomic.py'] + j, True),
        ('atomic cas', [PY, 'tests/diff/atomic.py', '--define', 'RT_EXCL_CAS'] + j, True),
        ('lift_new', [PY, 'tests/diff/lift_new.py', '--n', '2000' if quick else '5000'], True),
        ('simd', [PY, 'tests/diff/simd.py'] + enc + j, True),
        ('simd fp16 (max)', [PY, 'tests/diff/simd.py', '--model', 'max', '--filter', '0EF8F800/9FFFFC00',
                             '--cases', '50'] + j, True),
        ('simd dot (max)', [PY, 'tests/diff/simd.py', '--model', 'max', '--filter', '0E809400/9FE0FC00',
                            '--cases', '50'] + j, True),
        ('simd dot indexed (max)', [PY, 'tests/diff/simd.py', '--model', 'max', '--filter', '0F80E000/9FC0F400',
                                    '--cases', '20'] + j, True),
        ('intops', [PY, 'tests/diff/intops.py'] + enc + j, True),
        # options.mem_base: guest memory at guest + 16 TiB, every access through the base
        ('intops mem_base', [PY, 'tests/diff/intops.py', '--option', 'mem_base=0x100000000000'] + enc + j, True),
        ('atomic mem_base', [PY, 'tests/diff/atomic.py', '--option', 'mem_base=0x100000000000'] + j, True),
        ('simd mem_base', [PY, 'tests/diff/simd.py', '--option', 'mem_base=0x100000000000'] + enc + j, True),
        # options.fpsr: FPSR's cumulative bits and QC compared too; options.fast_fp: the regions
        ('simd fpsr', [PY, 'tests/diff/simd.py', '--option', 'fpsr=true'] + enc + j, True),
        ('simd fp16 fpsr (max)', [PY, 'tests/diff/simd.py', '--model', 'max', '--filter', '0EF8F800/9FFFFC00',
                                  '--cases', '50', '--option', 'fpsr=true'] + j, True),
        ('intops fpsr', [PY, 'tests/diff/intops.py', '--option', 'fpsr=true'] + enc + j, True),
        ('fastfp', [PY, 'tests/diff/fastfp.py'] + (['--runs', '100'] if quick else []) + j, True),
        # options.dirty_marks: every page a lifted store changes is marked (harness.c checks after each case)
        ('intops dirty_marks', [PY, 'tests/diff/intops.py', '--option', 'dirty_marks=true', '--option',
                                "dirty_marks_skip='none'"] + enc + j, True),
        ('atomic dirty_marks', [PY, 'tests/diff/atomic.py', '--option', 'dirty_marks=true', '--option',
                                "dirty_marks_skip='none'"] + j, True),
        ('simd dirty_marks', [PY, 'tests/diff/simd.py', '--option', 'dirty_marks=true', '--option',
                              "dirty_marks_skip='none'"] + enc + j, True),
    ]
    if arm:
        out += [('flags arm-guest', [PY, 'tests/flags_check.py', '--define', 'RT_ARM_FPCR_GUEST'], True),
                ('simd arm-guest', [PY, 'tests/diff/simd.py', '--define', 'RT_ARM_FPCR_GUEST'] + enc + j, False)]
    if x86 and arm:
        h = ['--host', 'x86_64']
        out += [('flags x86-64', [PY, 'tests/flags_check.py'] + h, True),
                ('excl_mt x86-64', [PY, 'tests/excl_mt.py'] + h, True),
                ('atomic x86-64', [PY, 'tests/diff/atomic.py'] + h + j, True),
                ('simd x86-64', [PY, 'tests/diff/simd.py', '--no-validity'] + enc[:-1] + h + j, True),
                ('intops x86-64', [PY, 'tests/diff/intops.py', '--no-validity'] + enc[:-1] + h + j, True),
                ('dispatch x86-64', [PY, 'tests/c/dispatch_check.py'] + h, True),
                ('dispatch x86-64 pinned', [PY, 'tests/c/dispatch_check.py'] + h + pinned, True),
                ('simd x86-64 fpsr', [PY, 'tests/diff/simd.py', '--no-validity', '--option', 'fpsr=true'] + enc[:-1]
                 + h + j, True),
                ('fastfp x86-64', [PY, 'tests/diff/fastfp.py'] + (['--runs', '100'] if quick else []) + h + j, True),
                ('intops x86-64 mem_base dirty_marks', [PY, 'tests/diff/intops.py', '--no-validity'] + enc[:-1] + h
                 + ['--option', 'mem_base=0x100000000000', '--option', 'dirty_marks=true', '--option',
                    "dirty_marks_skip='none'"] + j, True)]
    exefs = os.environ.get('CRADLELIFT_TEST_EXEFS')
    if exefs:   # whole functions of a game against Unicorn (tests/diff/func.py), both conventions
        fn = [PY, 'tests/diff/func.py', '--exefs', exefs] + (['--functions', '100', '--cases', '4'] if quick else []) + j
        out += [('func', fn, True), ('func pinned', fn + pinned, True)]
        if x86 and arm:
            out += [('func x86-64', fn + ['--host', 'x86_64'], True),
                    ('func x86-64 pinned', fn + ['--host', 'x86_64'] + pinned, True)]
    if abi == 'pinned':
        takes = ('tests/diff/', 'tests/flags_check.py', 'tests/excl_mt.py', 'tests/c/dispatch_check.py')
        out = [(n, cmd + pinned if any(cmd[1].startswith(t) for t in takes) and pinned[1] not in cmd
                and 'lift_new' not in cmd[1] else cmd, g)
               for n, cmd, g in out]
    return out


def _rosetta():
    try:
        return subprocess.run(['arch', '-x86_64', '/usr/bin/true'], capture_output=True).returncode == 0
    except OSError:
        return False


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--quick', action='store_true', help='smaller samples (about 2 minutes instead of 15)')
    ap.add_argument('--jobs', type=int, default=min(4, os.cpu_count() or 4))
    ap.add_argument('--only', nargs='*', help='run names to run (prefix match)')
    ap.add_argument('--logs', type=Path, default=ROOT / 'build' / 'test' / 'logs')
    ap.add_argument('--abi', default='c', choices=('c', 'pinned'), help="options.abi for the tests that take options")
    args = ap.parse_args()
    args.logs.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    failed = []
    for name, cmd, gate in runs(args.quick, args.jobs, args.abi):
        if args.only and not any(name.startswith(o) for o in args.only):
            continue
        t0 = time.time()
        log = args.logs / (name.replace(' ', '_') + '.log')
        with open(log, 'w') as f:
            rc = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, env=env).returncode
        lines = [ln for ln in log.read_text().splitlines() if ln.strip()]
        last = next((ln for ln in reversed(lines) if any(k in ln for k in ('failing', 'checks', 'agree', 'PASSED',
                                                                           'FAILED', 'OK', 'mismatches'))),
                    lines[-1] if lines else '')
        status = 'pass' if rc == 0 else ('FAIL' if gate else 'info')
        if rc and gate:
            failed.append(name)
        print(f'{status:4}  {name:18} {time.time() - t0:5.0f}s  {last.strip()[:110]}', flush=True)
    print(f'{len(failed)} gating runs failed' + (f': {", ".join(failed)}' if failed else '') + f' (logs in {args.logs})')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
