# SPDX-License-Identifier: GPL-3.0-or-later
"""Differential test of options.fast_fp's fast float regions (cradlelift/gen.py fast_fp_regions, rt/simd.h) against
Unicorn: random straight runs of single-precision FADD, FSUB, FMUL, FDIV, FSQRT, FMADD/FMSUB/FNMADD/FNMSUB and vector
FADD/FSUB/FMUL (2S, 4S), lifted as the generator lifts a region (the fast copy, then the exact copy it falls back to),
run from random states (normal values mostly, NaNs, infinities, denormals, FPCR FZ/DN/RMode, FPSR with or without
IXC). V0-V31 and FPSR's cumulative bits must match. On an AArch64 host the fast copy always completes; on x86-64 it
falls back to the exact copy on invalid, denormal and underflow flags, and both paths are exercised.

Usage: fastfp.py [--runs N] [--cases K] [--seed S] [--host x86_64]
"""
import argparse
import os
import random
import struct
import sys
import time

from unicorn import arm64_const as A

from common import Emu, add_host_args, build_harness, cflags_of, diff_state, options_of, rand_f32, run_harness, \
    work_dir
from cradlelift.gen import Emitter
from cradlelift.lifter import Lifter
import backend as be

CODE, CODE_SIZE = 0x7100000000, 0x100000
BUF = 0x7200000000


def ops(r):
    """One random instruction word of the region's kinds, registers v0-v7."""
    d, n, m, a = (r.randrange(8) for _ in range(4))
    k = r.randrange(12)
    if k < 4:
        return (0x1E202800, 0x1E203800, 0x1E200800, 0x1E201800)[k] | m << 16 | n << 5 | d   # fadd/fsub/fmul/fdiv s
    if k == 4:
        return 0x1E21C000 | n << 5 | d                                                        # fsqrt s
    if k < 9:
        return (0x1F000000, 0x1F008000, 0x1F200000, 0x1F208000)[k - 5] | m << 16 | a << 10 | n << 5 | d   # fmadd...
    q = r.randrange(2) << 30
    return q | (0x0E20D400, 0x0EA0D400, 0x2E20DC00)[k - 9] | m << 16 | n << 5 | d           # fadd/fsub/fmul .2s/.4s


class _Mod:
    """What Emitter's region methods read of a module: its words."""

    def __init__(self, words):
        self.words = words

    def word(self, a):
        return self.words[(a - CODE) // 4]


def rand_reg(r):
    """A V register of four lanes: mostly ordinary floats, sometimes the edge cases."""
    lanes = []
    for _ in range(4):
        if r.random() < 0.85:
            lanes.append(struct.unpack('<I', struct.pack('<f', r.choice([r.uniform(-8, 8), r.uniform(-1e4, 1e4),
                                                                         r.uniform(-1e-3, 1e-3)])))[0])
        else:
            lanes.append(rand_f32(r))
    return sum(v << (32 * i) for i, v in enumerate(lanes))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--runs', type=int, default=300)
    ap.add_argument('--cases', type=int, default=24)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--jobs', type=int, default=min(4, os.cpu_count() or 4))
    add_host_args(ap)
    be.add_backend_arg(ap)
    args = ap.parse_args()
    if not any(o.startswith('fast_fp') for o in args.option):
        args.option += ['fpsr=true', 'fast_fp=true', 'fast_fp_min=4', "setjmp='none'"]
    opt = options_of(args)
    r = random.Random(args.seed)
    t0 = time.time()
    lifter = Lifter(0, 'c', opt)
    words, bodies, spans = [], [], []
    for _ in range(args.runs):
        run = [ops(r) for _ in range(r.randint(opt.fast_fp_min, 14))]
        entry = CODE + 4 * len(words)
        words += run
        spans.append((entry, len(run)))
    mod = _Mod(words)
    e = Emitter(mod, set(), opt=opt)
    regions = 0
    for entry, n in spans:
        insns = [lifter.lift(mod.word(entry + 4 * i), entry + 4 * i) for i in range(n)]
        ff = e.fast_fp_regions(insns, entry, set(), {})
        body = []
        for i, ins in enumerate(insns):
            if i in ff:
                head, tail = e.fast_fp_text(insns, entry, i, ff[i][0])
                body.append(head)
                regions += 1
            body.append(ins.code)
            if any(j == i for j, _ in ff.values()):
                body.append(tail)
        bodies.append('\n'.join(body))
    print(f'{len(bodies)} runs, {regions} regions, {len(words)} instructions')
    work = work_dir('fastfp', args)
    if args.backend == 'c':
        exe = build_harness(work, bodies, args.jobs, cflags_of(args))
        built = ['c'] * len(spans)
    else:   # each run a function of its own, its regions as the generator emits them (backend.py)
        exe, cov = be.build_functions(work, CODE, words + [0] * 16, [(a, a + 4 * n, '', 0) for a, n in spans],
                                      {0: opt}, args.backend, args.jobs, cflags_of(args))
        built = [cov[k] for k in range(len(spans))]
        if args.backend == 'ir':
            print(f'IR coverage: {built.count("ir")} of {len(built)} runs in IR (the exact copy only); left to C: '
                  f'{dict((b[3:], built.count(b)) for b in set(built) if b != "ir")}')
    code = struct.pack(f'<{len(words)}I', *words)
    emu = Emu([(CODE, code + bytes(CODE_SIZE - len(code)))], A.UC_CPU_ARM64_A57)
    cases, expect = [], []
    for k, (entry, n) in enumerate(spans):
        for _ in range(args.cases):
            fpcr = r.choice([0, 0, 0, 1 << 24, 1 << 25, (1 << 24) | (1 << 25), r.randrange(4) << 22])
            fpsr0 = r.choice([0, 0x10, 0x10, r.getrandbits(32) & 0x0800009F])
            v = [rand_reg(r) for _ in range(32)]
            x = [0] * 31
            ox, osp, onz, opc, ov = emu.run(entry, fpcr, x, 0, 0, v, count=n, fpsr=fpsr0)
            cases.append((k, fpcr, x, 0, 0, v, False, fpsr0))
            expect.append((ox, osp, onz, opc, ov, 0, emu.fpsr))
    code_path = work / 'code.bin'
    code_path.write_bytes(code)
    recs, err = run_harness(exe, work, bytes(0x40000), cases, [(CODE, code_path)], pcmode=args.backend != 'c')
    if args.ubsan:
        from common import dis, ubsan_reports
        be.print_ubsan('fastfp', ubsan_reports(exe, work, bytes(0x40000), cases, [(CODE, code_path)],
                                               pcmode=args.backend != 'c'),
                       lambda k: f'run {k}: ' + ' ; '.join(dis(w) for w in words[(spans[k][0] - CODE) // 4:
                                                                               (spans[k][0] - CODE) // 4 + spans[k][1]]))
    if err:
        print(f'harness failed: {err}')
    fails = 0
    tally = be.Tally('fastfp', args.backend)
    for case, want, got in zip(cases, expect, recs):
        d = diff_state(got, want, check_pc=False, check_mem=False, check_nzcv=False)
        tally.add('fast fp region', built[case[0]], bool(d))
        if d:
            fails += 1
            if fails <= 10:
                entry, n = spans[case[0]]
                print(f'  run {case[0]} fpcr={case[1]:x} fpsr0={case[7]:x}: {"; ".join(d[:3])}')
    print(f'{len(cases)} cases: {fails} failing ({time.time() - t0:.0f}s)')
    tally.print()
    return 1 if fails or err else 0


if __name__ == '__main__':
    sys.exit(main())
