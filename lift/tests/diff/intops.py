# SPDX-License-Identifier: GPL-3.0-or-later
"""Differential test of everything outside FP/SIMD against Unicorn (CPU model "max": ARMv8.x with LSE, RCpc, PAC).

Why: the games cannot be run while the lifter is merged, so this is the safety net for the integer side. simd.py covers
FP/SIMD; this covers the rest the same way, over the encoding space instead of a game's words:

- every opcode bit pattern (register fields random) of data processing (immediate) and (register), loads and stores
  of general registers, and branches / exceptions / system: which encodings the lifter and Unicorn accept;
- a stratified sample of the encodings both accept (one per opcode signature first), each lifted at its own address
  and run from random states: X0-X30, SP, NZCV, PC (branches) and the scratch memory (loads and stores, by CRC) must
  match. Exclusives need a pair (atomic.py); exceptions, ERET-like branches and MSR/MRS are kept out of the sweep;
- system registers the lifter supports, read (MRS) and written then read back (MSR; MRS): TPIDR_EL0, TPIDRRO_EL0,
  NZCV, FPCR, FPSR against Unicorn; CNTFRQ_EL0, CNTPCT_EL0, CNTVCT_EL0, DCZID_EL0 and CTR_EL0 against the values the
  lifter is meant to return (the console's, or the runtime's), Unicorn's own shown beside them;
- STLR, LDAR and LDAPR under both options.stlr values; PAC instructions as the lifter treats them (identity), with
  Unicorn's result counted apart: on the host pointers are never signed, so a difference there is intended.

Usage: intops.py [--encodings N] [--cases K] [--seed S] [--jobs J] [--host native|x86_64] [--no-validity]
"""
import argparse
import dataclasses
import functools
import os
import random
import struct
import sys
import time
import zlib
from collections import Counter, defaultdict

import unicorn as uc
from unicorn import arm64_const as A

from common import options_of, BUF, BUF_SIZE, UC_INVALID, Emu, add_host_args, build_harness, cflags_of, diff_state, dis, \
    mnemonic, rand_fpcr, rand_v, rand_x, run_harness, work_dir
from cradlelift.lifter import Lifter, Unsupported, bits
from cradlelift.options import Options
import backend as be

print = functools.partial(print, flush=True)
BUF_MID = BUF + 0x10000
CODE, CODE_SIZE = 0x7230000000, 0x800000
TICK_HZ = 19200000   # harness.c rt_tick_hz


def is_mem(w):
    return bits(w, 25, 1) == 0 and bits(w, 27, 1) == 1 and bits(w, 26, 1) == 0


def is_sysreg(w):
    """MSR/MRS/SYS/SYSL and MSR (immediate): state outside the registers this test compares."""
    if (w & 0xFFC00000) != 0xD5000000:
        return False
    op0, crn = bits(w, 19, 2), bits(w, 12, 4)
    return op0 != 0 or crn == 4   # op0 0: hints (CRn 2), barriers (CRn 3), PSTATE (CRn 4)


def kind_of(w):
    """'skip' (not run in Unicorn: exceptions, ERET and friends, hints that wait), 'sys' (MSR/MRS: own list), 'excl'
    (exclusives: atomic.py), else the space name."""
    if (w & 0xFF000000) == 0xD4000000:          # SVC, HVC, SMC, BRK, HLT, DCPS
        return 'skip'
    if (w & 0xFE000000) == 0xD6000000 and bits(w, 21, 4) >= 3 and bits(w, 21, 4) not in (8, 9):
        return 'skip'                            # ERET, DRPS and the authenticated ERETAx
    if (w & 0xFFFFF01F) == 0xD503201F and bits(w, 5, 7) in (2, 3, 4, 5, 6):   # WFE, WFI, SEV, SEVL, DGH
        return 'skip'
    if is_sysreg(w):
        return 'sys'
    if (w & 0x3F000000) == 0x08000000 and (bits(w, 23, 1) == 0 or bits(w, 21, 1)):
        if bits(w, 21, 1) and bits(w, 23, 1):     # CAS family: run here
            return 'ldst'
        if bits(w, 21, 1) and bits(w, 31, 1) == 0:   # CASP
            return 'ldst'
        return 'excl'
    if (w >> 26) & 7 == 0b100:
        return 'dpi'
    if (w >> 25) & 7 == 0b101:
        return 'dpr'
    if is_mem(w):
        return 'ldst'
    if (w >> 26) & 7 == 0b101:
        return 'branch'
    return 'other'


def unpredictable(w):
    """CONSTRAINED UNPREDICTABLE loads and stores, where the architecture allows several results and the lifter and
    Unicorn pick different ones: writeback with Rt (or Rt2) == Rn, Rn not SP (the lifter lets the load win, Unicorn
    the writeback), and a load pair with Rt == Rt2."""
    if not is_mem(w):
        return False
    rt, rn, rt2 = bits(w, 0, 5), bits(w, 5, 5), bits(w, 10, 5)
    if bits(w, 27, 3) == 0b101:   # pairs: post (01), pre (11) index write back
        wb = bits(w, 23, 2) in (1, 3)
        return (wb and rn != 31 and rn in (rt, rt2)) or (bits(w, 22, 1) and rt == rt2)
    if bits(w, 27, 3) == 0b111 and bits(w, 24, 2) == 0 and not bits(w, 21, 1) and bits(w, 10, 2) in (1, 3):
        return rn != 31 and rn == rt   # single register, post- or pre-index
    return False


def signed_minmax(w):
    """LDSMAX/LDSMIN on bytes, halfwords and words: Unicorn 2.1 compares them unsigned (atomic.py)."""
    return (w & 0x3F200C00) == 0x38200000 and (w >> 30) < 3 and not (w >> 15) & 1 and (w >> 12) & 7 in (4, 5)


def signed_minmax_mem(w, x, sp, buf0):
    """The memory CRC LDSMAX/LDSMIN leave per the ARM pseudocode (signed compare at the access size)."""
    nb = 1 << (w >> 30)
    rs, rn = (w >> 16) & 31, (w >> 5) & 31
    off = (sp if rn == 31 else x[rn]) - BUF
    old = int.from_bytes(buf0[off:off + nb], 'little', signed=True)
    opnd = int.from_bytes((((x[rs] if rs != 31 else 0)) & ((1 << 8 * nb) - 1)).to_bytes(nb, 'little'), 'little',
                          signed=True)
    new = max(old, opnd) if (w >> 12) & 7 == 4 else min(old, opnd)
    mem = bytearray(buf0)
    mem[off:off + nb] = new.to_bytes(nb, 'little', signed=True)
    return zlib.crc32(bytes(mem))


# Lifter deviations this test found and that are not fixed (README.md, "Tests"): each is counted and shown apart from
# the failures, so the test stays a gate for everything else. Empty since `ret xN` and RMIF/SETF were fixed.
KNOWN = {}


def pac(w):
    """PAC*/AUT*/XPAC* (data processing 1-source) and PACGA: the host never signs pointers."""
    return ((w & 0xFFFFC000) == 0xDAC10000) or ((w & 0xFFE0FC00) == 0x9AC03000)


def candidates(r):
    """Every opcode bit pattern of the four integer spaces, register fields (bits 9-0) random."""
    out = []
    for p in range(1 << 19):
        lo = r.getrandbits(10)
        hi3, mid16 = p >> 16, p & 0xFFFF
        out.append(hi3 << 29 | 0b100 << 26 | mid16 << 10 | lo)                  # data processing (immediate)
        out.append(hi3 << 29 | 0b101 << 26 | mid16 << 10 | lo)                  # branches, exceptions, system
        hi4, mid15 = p >> 15, p & 0x7FFF
        out.append(hi4 << 28 | 0b101 << 25 | mid15 << 10 | lo)                  # data processing (register)
        out.append(hi4 << 28 | 1 << 27 | mid15 << 10 | lo)                      # loads and stores, V = 0
    return out


def accepted(lifter, w, pc):
    try:
        ins = lifter.lift(w, pc)
    except Unsupported:
        return None
    if ins.kind == 'trap' and ins.code.startswith('rt_udf'):
        return None
    return ins


def to_test_body(ins, pc):
    """The lifted instruction as a test body: branches set c->pc as gen.py's control flow would reach it."""
    if ins.kind == 'op':
        return ins.code
    nxt = f'0x{pc + 4:x}ull'
    if ins.kind == 'b':
        return f'c->pc = 0x{ins.target:x}ull;'
    if ins.kind == 'bl':
        return f'c->x[30] = {nxt}; c->pc = 0x{ins.target:x}ull;'
    if ins.kind == 'bcond':
        return f'c->pc = ({ins.cond}) ? 0x{ins.target:x}ull : {nxt};'
    if ins.kind == 'br':
        return f'c->pc = {ins.target};'
    if ins.kind == 'blr':
        return f'{{ uint64_t t = {ins.target}; c->x[30] = {nxt}; c->pc = t; }}'
    if ins.kind == 'ret':
        return 'c->pc = c->x[30];'   # gen.py: `return;` to the caller, whose return address is X30
    raise Unsupported(ins.kind)


def validity(lifter, ws, emu):
    """{word: (lifter accepts, Unicorn accepts or None when not run)} for words at CODE + 4i."""
    mu = emu.mu
    res = {}
    step = CODE_SIZE // 4
    base_area = BUF_MID
    for base in range(0, len(ws), step):
        chunk = ws[base:base + step]
        mu.mem_write(CODE, struct.pack(f'<{len(chunk)}I', *chunk))
        mu.ctl_remove_cache(CODE, CODE + CODE_SIZE)
        state = list(zip(emu.xregs, [base_area] * 31)) + [(A.UC_ARM64_REG_SP, base_area)]
        for i, w in enumerate(chunk):
            pc = CODE + 4 * i
            lok = accepted(lifter, w, pc) is not None
            if kind_of(w) in ('skip', 'sys', 'excl'):
                res[w] = (lok, None)
                continue
            if i % 32 == 0:
                mu.reg_write_batch(state)
            try:
                mu.emu_start(pc, pc + 4, count=1)
                uok = True
            except uc.UcError as e:
                uok = e.errno not in UC_INVALID
            res[w] = (lok, uok)
    return res


def class_key(w):
    """Opcode signature: Rd, Rn and Rm (bits 0-9, 16-20) cleared, except where those bits are opcode (branches)."""
    if (w >> 26) & 7 == 0b101:
        return w & 0xFFFFFC1F if (w & 0xFE000000) == 0xD6000000 else w & 0xFF00001F
    return w & 0xFFE0FC00


def make_case(r, w):
    fpcr = rand_fpcr(r)
    nzcv = r.getrandbits(4) << 28
    v = [0] * 32   # V registers are not touched here; zero keeps the records small to compare
    if is_mem(w) or (w & 0x3F000000) == 0x08000000:
        x = [BUF_MID + r.randrange(0, 0x100, 16) for _ in range(31)]
        rm = bits(w, 16, 5)
        regoff = bits(w, 21, 1) and bits(w, 10, 2) == 2 and (w & 0x3B000000) == 0x38000000
        if regoff and rm != bits(w, 5, 5) and rm < 31:
            x[rm] = r.randrange(0, 0x100)
        # CAS/CASP and LSE: random operands (a matching compare value is atomic.py's)
        if (w & 0x3F000000) == 0x08000000 or (w & 0x3F200C00) == 0x38200000:
            for k in range(31):
                if k != bits(w, 5, 5) and r.random() < 0.5:
                    x[k] = rand_x(r)
    else:
        x = [rand_x(r) for _ in range(31)]
    if (w & 0xFE000000) == 0xD6000000:   # BR, BLR, RET (and the PAC forms): targets Unicorn can fetch
        x[bits(w, 5, 5) % 31] = CODE + 4 * r.randrange(CODE_SIZE // 4)
        x[30] = CODE + 4 * r.randrange(CODE_SIZE // 4)
    sp = BUF_MID + r.randrange(0, 0x100, 16)
    return fpcr, x, sp, nzcv, v


# MRS/MSR the lifter supports: (name, MRS word without Rt, MSR word without Rt or None, Unicorn register or None).
SYSREGS = [
    ('TPIDR_EL0', 0xD53BD040, 0xD51BD040, A.UC_ARM64_REG_TPIDR_EL0),
    ('TPIDRRO_EL0', 0xD53BD060, None, A.UC_ARM64_REG_TPIDRRO_EL0),
    ('NZCV', 0xD53B4200, 0xD51B4200, None),
    ('FPCR', 0xD53B4400, 0xD51B4400, None),
    ('FPSR', 0xD53B4420, 0xD51B4420, None),
    ('CNTFRQ_EL0', 0xD53BE000, None, None),
    ('CNTPCT_EL0', 0xD53BE020, None, None),
    ('CNTVCT_EL0', 0xD53BE040, None, None),
    ('DCZID_EL0', 0xD53B00E0, None, None),
    ('CTR_EL0', 0xD53B0020, None, None),
]
# What the lifter returns on purpose instead of the CPU's value (lifter.py system()): the runtime's counter (rt_ticks
# and rt_tick_hz, 0 and 19.2 MHz in harness.c), the console's 64-byte DC ZVA block and its cache type.
INTENDED = {'CNTFRQ_EL0': TICK_HZ, 'CNTPCT_EL0': 0, 'CNTVCT_EL0': 0, 'DCZID_EL0': 4, 'CTR_EL0': 0x8444c004}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--encodings', type=int, default=20000)
    ap.add_argument('--cases', type=int, default=8)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--jobs', type=int, default=min(4, os.cpu_count() or 4))
    ap.add_argument('--no-validity', action='store_true', help='sample 4 x --encodings candidates instead of all')
    ap.add_argument('--show', type=int, default=40)
    add_host_args(ap)
    be.add_backend_arg(ap)
    ap.add_argument('--native', action='store_true', help='also run the cases on this AArch64 Mac\'s own CPU and '
                    'report where Unicorn and the CPU disagree (native.py)')
    args = ap.parse_args()
    r = random.Random(args.seed)
    t0 = time.time()
    opt = options_of(args)
    lifter = Lifter(0, 'c', opt)
    release = Lifter(0, 'c', dataclasses.replace(opt, stlr='release'))
    emu = Emu([(CODE, bytes(CODE_SIZE))], A.UC_CPU_ARM64_MAX)
    # Direct branches reach +-128 MiB: memory around the code, so Unicorn can fetch every target (it stops there).
    emu.mu.mem_map(CODE - (128 << 20), 128 << 20)
    emu.mu.mem_map(CODE + CODE_SIZE, 128 << 20)
    cands = candidates(r)
    if args.no_validity:
        cands = r.sample(cands, min(len(cands), args.encodings * 4))
    val = validity(lifter, cands, emu)
    agree, only, notrun = Counter(), defaultdict(list), Counter()
    for w, (lok, uok) in val.items():
        if uok is None:
            notrun[(kind_of(w), lok)] += 1
            continue
        agree[(lok, uok)] += 1
        if lok != uok:
            only['lifter' if lok else 'unicorn'].append(w)
    print(f'validity: {len(val)} encodings, both valid {agree[(True, True)]}, both invalid {agree[(False, False)]}, '
          f'lifter-only {agree[(True, False)]}, unicorn-only {agree[(False, True)]}, not run in Unicorn '
          f'{sum(notrun.values())} ({dict((f"{k} lifted" if l else f"{k} rejected", n) for (k, l), n in notrun.items())}) '
          f'({time.time() - t0:.0f}s)')
    for kind in ('lifter', 'unicorn'):
        ws = only[kind]
        if ws:
            print(f'  {kind}-only by mnemonic: {dict(Counter(mnemonic(w) for w in ws).most_common(30))}')
            for w in ws[:args.show // 2]:
                print(f'    {w:08x} {dis(w)}')

    valid = [w for w, (lok, uok) in val.items() if lok and uok and not unpredictable(w)]
    print(f'constrained unpredictable loads/stores accepted by both, not compared: '
          f'{sum(1 for w, (lok, uok) in val.items() if lok and uok and unpredictable(w))}')
    r.shuffle(valid)
    seen, pick = set(), []
    for w in valid:
        k = class_key(w)
        if k not in seen:
            seen.add(k)
            pick.append(w)
    picked = set(pick)
    pick = (pick + [w for w in valid if w not in picked])[:args.encodings]
    # Literal loads get an offset into the code region, as in simd.py.
    for i, w in enumerate(pick):
        if (w & 0x3B000000) == 0x18000000:
            pc = CODE + 4 * i
            tgt = CODE + r.randrange(0, (len(pick) * 4 + 0x1000) & ~3, 4)
            pick[i] = (w & ~(0x7FFFF << 5)) | ((((tgt - pc) >> 2) & 0x7FFFF) << 5)
    tests = [(w, CODE + 4 * i, to_test_body(lifter.lift(w, CODE + 4 * i), CODE + 4 * i), 'sweep')
             for i, w in enumerate(pick)]
    words = list(pick)
    fn = {}   # --backend c-fn / ir: {test: (words in its function, code before the call, options group)}

    # RET with a register other than X30, which the sweep meets only by chance.
    for rn in r.sample([n for n in range(31) if n != 30], 3):
        w = 0xD65F0000 | rn << 5
        pc = CODE + 4 * len(words)
        words.append(w)
        tests.append((w, pc, to_test_body(lifter.lift(w, pc), pc), 'sweep'))
    # STLR, LDAR, LDAPR (and the byte/half/word forms) under options.stlr = 'release' as well.
    for size in range(4):
        for w in (0x089FFC00 | size << 30, 0x08DFFC00 | size << 30, 0x38BFC000 | size << 30):
            w |= r.randrange(31) << 5 | r.randrange(32)
            pc = CODE + 4 * len(words)
            words.append(w)
            tests.append((w, pc, to_test_body(release.lift(w, pc), pc), 'stlr release'))
            fn[len(tests) - 1] = (1, '', 1)
    # System registers: MRS alone, and MSR then MRS of the same register.
    sysfix = {}
    for name, mrs, msr, ureg in SYSREGS:
        for rt in (r.randrange(31), r.randrange(31)):
            pc = CODE + 4 * len(words)
            words.append(mrs | rt)
            pre = f'c->tpidr = 0x{0x1234567890abcdef:x}ull; c->tpidrro = 0x{0xfedcba0987654321:x}ull; ' \
                if ureg else ''
            tests.append((mrs | rt, pc, pre + to_test_body(lifter.lift(mrs | rt, pc), pc), 'mrs ' + name))
            sysfix[len(tests) - 1] = (name, rt, ureg)
            fn[len(tests) - 1] = (1, pre, 0)
        if msr is not None:
            rs, rt = r.sample(range(31), 2)
            pc = CODE + 4 * len(words)
            words += [msr | rs, mrs | rt]
            body = ' '.join(to_test_body(lifter.lift(w, pc + 4 * j), pc + 4 * j) for j, w in enumerate((msr | rs, mrs | rt)))
            tests.append((msr | rs, pc, body, 'msr ' + name))
            sysfix[len(tests) - 1] = (name, rt, ureg)
            fn[len(tests) - 1] = (2, '', 0)
            words.append(0)
    code_bytes = struct.pack(f'<{len(words)}I', *words) + bytes(0x1000 + 64)
    work = work_dir('intops', args)
    t1 = time.time()
    if args.backend == 'c':
        exe = build_harness(work, [t[2] for t in tests], args.jobs, cflags_of(args))
        built = ['c'] * len(tests)
    else:
        # each test a function of its own: [pc, pc + 4n), options group 0 (the run's) or 1 (stlr = 'release')
        ftests = [(pc, pc + 4 * fn.get(k, (1,))[0], fn.get(k, (1, '', 0))[1], fn.get(k, (1, '', 0))[2])
                  for k, (w, pc, _, _) in enumerate(tests)]
        exe, cov = be.build_functions(work, CODE, words + [0] * 16, ftests,
                                      {0: opt, 1: dataclasses.replace(opt, stlr='release')}, args.backend,
                                      args.jobs, cflags_of(args))
        built = [cov[k] for k in range(len(tests))]
        print('IR coverage: ' + (f'{built.count("ir")} of {len(built)} tests in IR; left to C: ' +
                                 str(dict(Counter(b[3:] for b in built if b != 'ir').most_common(8)))
                                 if args.backend == 'ir' else 'none (C backend)'))
    print(f'compiled {len(tests)} tests ({time.time() - t1:.0f}s)')

    mu = emu.mu
    mu.mem_write(CODE, code_bytes)
    mu.ctl_remove_cache(CODE, CODE + CODE_SIZE)
    buf0 = bytes(r.getrandbits(8) for _ in range(4096)) * (BUF_SIZE // 4096)
    mu.mem_write(BUF, buf0)
    code_path = work / 'code.bin'
    code_path.write_bytes(code_bytes)
    cases, expect, unicorn_sys, dropped = [], [], defaultdict(set), defaultdict(int)
    t2 = time.time()
    for k, (w, pc, _, what) in enumerate(tests):
        mem = is_mem(w) or (w & 0x3F000000) == 0x08000000 or (w & 0xFFFFFFE0) == 0xD50B7420   # DC ZVA
        count = 2 if what.startswith('msr ') else 1
        for _ in range(args.cases):
            fpcr, x, sp, nzcv, v = make_case(r, w)
            if what.startswith(('mrs ', 'msr ')):
                mu.reg_write(A.UC_ARM64_REG_TPIDR_EL0, 0x1234567890abcdef)
                mu.reg_write(A.UC_ARM64_REG_TPIDRRO_EL0, 0xfedcba0987654321)
                mu.reg_write(A.UC_ARM64_REG_FPSR, 0)
            try:
                ox, osp, onz, opc, ov = emu.run(pc, fpcr, x, sp, nzcv, v, count=count)
            except uc.UcError:
                if mem:
                    mu.mem_write(BUF, buf0)
                continue
            if signed_minmax(w):
                mh = signed_minmax_mem(w, x, sp, buf0)
                mu.mem_write(BUF, buf0)
                cases.append((k, fpcr, x, sp, nzcv, v, mem))
                expect.append((ox, osp, onz, opc, ov, mh))
                continue
            if what == 'msr FPCR':
                # The lifter keeps the FPCR bits it models (AHP, DN, FZ, RMode: 0x7c00000); Unicorn also keeps FZ16
                # and the AArch32 Len bits. Compared on the modelled bits; the rest is reported.
                name, rt, _ = sysfix[k]
                dropped[name] |= ox[rt] & ~0x7c00000
                ox = list(ox)
                ox[rt] &= 0x7c00000
            if k in sysfix and sysfix[k][0] in INTENDED:
                name, rt, _ = sysfix[k]
                unicorn_sys[name].add(ox[rt])
                ox = list(ox)
                ox[rt] = INTENDED[name]
            mh = 0
            if mem:
                mh = zlib.crc32(bytes(mu.mem_read(BUF, BUF_SIZE)))
                mu.mem_write(BUF, buf0)
            cases.append((k, fpcr, x, sp, nzcv, v, mem))
            expect.append((ox, osp, onz, opc, ov, mh))
    print(f'unicorn: {len(cases)} cases ({time.time() - t2:.0f}s)')
    for name, vals in sorted(unicorn_sys.items()):
        print(f'  {name}: lifted as {INTENDED[name]:#x} on purpose; Unicorn read {", ".join(hex(v) for v in sorted(vals)[:3])}')

    for name, m in dropped.items():
        print(f'  MSR {name}: bits {m:#x} Unicorn keeps and the lifter drops (not modelled)')
    t3 = time.time()
    recs, err = run_harness(exe, work, buf0, cases, [(CODE, code_path)], pcmode=args.backend != 'c')
    if args.ubsan:
        from common import ubsan_reports
        be.print_ubsan('intops', ubsan_reports(exe, work, buf0, cases, [(CODE, code_path)], pcmode=args.backend != 'c'),
                       lambda k: f'{tests[k][0]:08x} {dis(tests[k][0], tests[k][1])} [{tests[k][3]}]')
    print(f'harness: {len(recs)} of {len(cases)} cases ({time.time() - t3:.0f}s)')
    if err:
        k = cases[len(recs)][0] if len(recs) < len(cases) else None
        print(f'harness failed: {err}' + (f', stopped at {tests[k][0]:08x} {dis(tests[k][0])}' if k is not None else ''))

    if args.native:   # the second reference (native.py): Unicorn against this machine's own CPU
        import native
        if not native.available():
            print('native: not an AArch64 Mac, skipped')
        else:
            meta = []
            for k, (w, pc, _, what) in enumerate(tests):
                meta.append((pc, fn.get(k, (1,))[0]) + native.literal_data(w, pc))

            def eligible(k):
                w, pc, _, what = tests[k]
                d0, dn = meta[k][2], meta[k][3]
                return (what in ('sweep', 'stlr release') and kind_of(w) not in ('sys', 'skip', 'excl') and
                        not pac(w) and not (dn and d0 < pc + 8 and d0 + dn > pc + 4))   # (data over the stop)

            def check(case):
                w = tests[case[0]][0]
                return (w >> 26) & 7 == 0b101 and not is_sysreg(w), case[6]
            native.cross_check('intops', cases, expect, recs, eligible,
                               lambda k: tests[k][3] if tests[k][3] != 'sweep' else kind_of(tests[k][0]),
                               lambda k: f'{tests[k][0]:08x} {dis(tests[k][0], tests[k][1])}', check, work, buf0,
                               CODE, code_bytes, meta)
    fails, pac_diff, nfail, known = {}, Counter(), 0, defaultdict(set)
    per_kind = Counter()
    tally = be.Tally('intops', args.backend)
    for case, want, got in zip(cases, expect, recs):
        k = case[0]
        w, pc, _, what = tests[k]
        cls = what if what != 'sweep' else kind_of(w)
        cls = cls.split(' ')[0] if cls.startswith(('mrs ', 'msr ')) else cls
        per_kind[cls] += 1
        branch = (w >> 26) & 7 == 0b101 and not is_sysreg(w) and (w & 0xFFC00000) != 0xD5000000
        if args.backend != 'c':
            got = be.fix_pc(got, lifter.lift(w, pc).kind == 'ret')
        d = diff_state(got, want, check_pc=branch, check_mem=case[6])
        tally.add('pac' if pac(w) else cls, built[k], bool(d), intended=bool(d) and pac(w))
        if d:
            if pac(w):
                pac_diff[mnemonic(w)] += 1
                continue
            why = next((k for k, f in KNOWN.items() if f(w)), None)
            if why:
                known[why].add(w)
                continue
            nfail += 1
            fails.setdefault(w, (what, pc, d[:4], case[2], built[k]))
    print('cases by kind: ' + ', '.join(f'{k} {n}' for k, n in sorted(per_kind.items())))
    if pac_diff:
        print(f'  PAC as identity, differing from Unicorn (intended): {dict(pac_diff)}')
    for why, ws in known.items():
        print(f'  KNOWN lifter deviation, {len(ws)} encodings: {why} (e.g. {min(ws):08x} {dis(min(ws))})')
    print(f'{len(tests)} tests, {len(cases)} cases: {nfail} failing cases, {len(fails)} failing encodings '
          f'({time.time() - t0:.0f}s total)')
    if fails:
        print('  failing by mnemonic:', dict(Counter(mnemonic(w) for w in fails).most_common(40)))
    for w, (what, pc, d, x, b) in list(fails.items())[:args.show]:
        print(f'  {w:08x} {dis(w, pc):40} [{what}{"" if b in ("c", "ir") else ", IR fallback"}] {"; ".join(d)}')
    tally.print()
    return 1 if fails or err else 0


if __name__ == '__main__':
    sys.exit(main())
