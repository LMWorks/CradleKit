#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Run every game-free test, in every host and guest-model configuration this machine can run, and print one line per
run. Exit 0 when every gating run passed.

Usage: python3 tests/run.py [--quick] [--jobs N] [--only NAME ...] [--abi c|pinned]
       python3 tests/run.py --accuracy [--quick] [--jobs N] [--only NAME ...]

On an Apple silicon Mac the x86-64 runs execute under Rosetta 2. Runs marked "info" are not gates: they show a
configuration whose findings are documented in README.md ("Tests") rather than fixed. --abi pinned runs every test that
takes lifter options with options.abi = 'pinned' (the instruction-level tests lift one instruction into a function of
their own, so only the convention around it changes). The dispatch test and, when CRADLELIFT_TEST_EXEFS names a game's
ExeFS, the whole-function test (tests/diff/func.py, the one test that needs a game) run under both conventions anyway.

--accuracy runs the differential tests with each backend (tests/diff/backend.py: c-fn, the C backend's generated
functions, and ir, the same functions through the LLVM IR backend with C for what it leaves) and prints them side by
side per test class: cases, mismatches against Unicorn, the cases the IR backend built itself (IR coverage). On an Apple
silicon Mac it also runs the cases natively (native.py) and lists where Unicorn and the CPU disagree, and builds the C
with UndefinedBehaviorSanitizer (--ubsan) and lists each report by the instruction that reached it.
"""
import argparse
import shutil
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


def accuracy_runs(quick, jobs):
    """(name, command, config) of the --accuracy runs; each command gets --backend appended."""
    enc = ['--encodings', '3000', '--cases', '4'] if quick else []
    j = ['--jobs', str(jobs)]
    x86 = platform.machine().lower() in ('amd64', 'x86_64') or (sys.platform == 'darwin' and _rosetta())
    arm = platform.machine().lower() in ('arm64', 'aarch64')
    out = [
        ('intops', [PY, 'tests/diff/intops.py'] + enc + j),
        ('intops fpsr', [PY, 'tests/diff/intops.py', '--option', 'fpsr=true', '--no-validity'] + enc + j),
        ('atomic', [PY, 'tests/diff/atomic.py'] + j),
        ('lift_new', [PY, 'tests/diff/lift_new.py', '--n', '2000' if quick else '5000']),
        ('simd', [PY, 'tests/diff/simd.py'] + enc + j),
        ('simd fpsr', [PY, 'tests/diff/simd.py', '--option', 'fpsr=true'] + enc + j),
        ('simd fp16 (max)', [PY, 'tests/diff/simd.py', '--model', 'max', '--filter', '0EF8F800/9FFFFC00',
                             '--cases', '50'] + j),
        ('simd dot (max)', [PY, 'tests/diff/simd.py', '--model', 'max', '--filter', '0E809400/9FE0FC00',
                            '--cases', '50'] + j),
        ('fastfp', [PY, 'tests/diff/fastfp.py'] + (['--runs', '100'] if quick else []) + j),
        # the FP and vector spaces alone (the default sample is mostly loads and stores)
        ('simd fp only', [PY, 'tests/diff/simd.py', '--filter', '1E000000/5E000000'] + enc + j),
        ('simd vector only', [PY, 'tests/diff/simd.py', '--filter', '0E000000/9E000000'] + enc + j),
    ]
    if x86 and arm:
        h = ['--host', 'x86_64']
        out += [('simd x86-64 fp only', [PY, 'tests/diff/simd.py', '--filter', '1E000000/5E000000'] + enc + h + j),
                ('simd x86-64 vector only', [PY, 'tests/diff/simd.py', '--filter', '0E000000/9E000000'] + enc + h
                 + j),
                ('intops x86-64', [PY, 'tests/diff/intops.py', '--no-validity'] + enc + h + j),
                ('atomic x86-64', [PY, 'tests/diff/atomic.py'] + h + j),
                ('simd x86-64', [PY, 'tests/diff/simd.py', '--no-validity'] + enc + h + j),
                ('simd x86-64 fpsr', [PY, 'tests/diff/simd.py', '--no-validity', '--option', 'fpsr=true'] + enc + h
                 + j),
                ('fastfp x86-64', [PY, 'tests/diff/fastfp.py'] + (['--runs', '100'] if quick else []) + h + j)]
    exefs = os.environ.get('CRADLELIFT_TEST_EXEFS')
    if exefs:
        fn = [PY, 'tests/diff/func.py', '--exefs', exefs] + (['--functions', '100', '--cases', '4'] if quick else []) + j
        out += [('func', fn)] + ([('func x86-64', fn + ['--host', 'x86_64'])] if x86 and arm else [])
    return out


def accuracy(args, env):
    """--accuracy: every run of accuracy_runs with --backend c-fn and ir, then the table; the c-fn run also takes
    --native on an AArch64 Mac; a third run per test (c-fn, native host) builds with --ubsan."""
    # The IR backend (cradlelift/ir.py) lives on the llvm-stage2 branch; without it only the C runs are made.
    has_ir = (ROOT / 'cradlelift' / 'ir.py').exists()
    if not has_ir:
        print('accuracy: no IR backend in this tree (cradlelift/ir.py): C backend, native reference and UBSan only')
    import json
    arm_mac = sys.platform == 'darwin' and platform.machine().lower() == 'arm64'
    rows, natives, ubsans, failed = {}, [], [], []
    native_ok = ('intops', 'intops fpsr', 'atomic', 'simd', 'simd fpsr', 'simd fp16 (max)', 'simd dot (max)',
                 'simd fp only', 'simd vector only')
    for name, cmd in accuracy_runs(args.quick, args.jobs):
        if args.only and not any(name.startswith(o) for o in args.only):
            continue
        variants = [('c-fn', ['--native'] if arm_mac and name in native_ok else [])] + ([('ir', [])] if has_ir else [])
        if 'x86-64' not in name and 'lift_new' not in name:
            variants.append(('ubsan', []))
        for be, extra in variants:
            full = cmd + (['--backend', 'c-fn', '--ubsan'] if be == 'ubsan' else ['--backend', be]) + extra
            t0 = time.time()
            log = args.logs / ('accuracy_' + f'{name}_{be}'.replace(' ', '_').replace('(', '').replace(')', '') + '.log')
            with open(log, 'w', encoding='utf-8') as f:
                rc = subprocess.run(full, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, env=env).returncode
            # (errors='replace': a compiler or OS message may still come in the locale's code page)
            text = log.read_text(encoding='utf-8', errors='replace')
            # the work folders hold hundreds of MB of cases and records each: gone once the log has the result
            for d in (ROOT / 'build' / 'test').glob('*'):
                if d.is_dir() and d.resolve() != args.logs.resolve():
                    shutil.rmtree(d, ignore_errors=True)
            got = False
            for line in text.splitlines():
                if line.startswith('ACCURACY ') and be != 'ubsan':
                    rows.setdefault(name, {})[be] = json.loads(line[9:])['classes']
                    got = True
                elif line.startswith('NATIVE '):
                    natives.append((name, json.loads(line[7:])))
                elif line.startswith('UBSAN '):
                    ubsans.append((name, json.loads(line[6:])))
                    got = True
            if not got:
                failed.append(f'{name} {be}')
            print(f'{"done" if got else "FAIL"}  {name:18} {be:5} {time.time() - t0:5.0f}s  rc {rc}  ({log.name})',
                  flush=True)
    print('\nAccuracy against Unicorn, per class: cases; mismatching cases (C backend, IR backend); the cases the IR '
          'backend built (the rest is its C fallback)')
    print(f'{"run":18} {"class":16} {"cases":>8} {"C mism":>7} {"IR mism":>8} {"IR mism in IR":>13} {"IR coverage":>12} '
          f'{"intended":>8}')
    for name, by in rows.items():
        c, i = by.get('c-fn', {}), by.get('ir', {})
        for cls in sorted(set(c) | set(i)):
            rc_, ri = c.get(cls, {}), i.get(cls, {})
            cases = ri.get('cases', rc_.get('cases', 0))
            cov = f'{100 * ri["ir_cases"] / ri["cases"]:.1f}%' if ri.get('cases') else '-'
            print(f'{name:18} {cls:16} {cases:8} {rc_.get("mismatches", "-"):>7} {ri.get("mismatches", "-"):>8} '
                  f'{ri.get("ir_mismatches", "-"):>13} {cov:>12} {max(rc_.get("intended", 0), ri.get("intended", 0)):>8}')
    if natives:
        print('\nUnicorn against this CPU (native.py; not lifter results): disagreements per class')
        for name, n in natives:
            for cls, r in sorted(n['classes'].items()):
                print(f'{name:18} {cls:16} {r["cases"]:8} cases  {r["disagree"]:6} disagree  (lifted code matched '
                      f'native {r["lifted_matches_native"]}, Unicorn {r["lifted_matches_unicorn"]}); '
                      f'{r.get("unpredictable_differ", 0)} CONSTRAINED UNPREDICTABLE differ, {r["stopped"]} stopped')
                for k, e in n['examples'].get(cls, [])[:4]:
                    print(f'{"":36}{k}: {e}'[:220])
    if ubsans:
        print('\nUndefinedBehaviorSanitizer (C backend, generated functions): reports by site')
        for name, u in ubsans:
            if not u['sites']:
                print(f'{name:18} none')
            for site in u['sites']:
                print(f'{name:18} {site["site"]}: {site["message"]}\n{"":20}from {" | ".join(site["from"][:4])}')
    print(f'\n{len(failed)} runs without a result' + (f': {", ".join(failed)}' if failed else '') + f' (logs in {args.logs})')
    return 1 if failed else 0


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
    ap.add_argument('--accuracy', action='store_true',
                    help='the C and IR backends side by side, the native cross-check of Unicorn and UBSan (above)')
    args = ap.parse_args()
    args.logs.mkdir(parents=True, exist_ok=True)
    # (PYTHONIOENCODING: the tests' output in UTF-8 whatever the locale, e.g. GBK on a Chinese Windows)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONIOENCODING='utf-8')
    if args.accuracy:
        return accuracy(args, env)
    failed = []
    for name, cmd, gate in runs(args.quick, args.jobs, args.abi):
        if args.only and not any(name.startswith(o) for o in args.only):
            continue
        t0 = time.time()
        log = args.logs / (name.replace(' ', '_') + '.log')
        with open(log, 'w', encoding='utf-8') as f:
            rc = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, env=env).returncode
        lines = [ln for ln in log.read_text(encoding='utf-8', errors='replace').splitlines() if ln.strip()]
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
