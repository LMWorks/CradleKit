# SPDX-License-Identifier: GPL-3.0-or-later
# From DKB Recomp tests/diff/func.py (dkb-cradle 870a960), with tail calls and options.abi added.
"""Differential test of whole emitted functions: cradlelift/gen.py's C for a guest function against Unicorn running the
same function from its entry until it returns. It needs a game's ExeFS (--exefs, or CRADLELIFT_TEST_EXEFS): the one
test here that is not game-free, so tests/run.py runs it only when that variable names one. Nothing of the game leaves
build/test/.

Picks functions from the ExeFS modules: no SVC, BRK, system register, exclusive or atomic instructions; with
conditional branches, and loops, jump tables, SIMD, calls and tail calls where the module has them.
Emits them with the generator's own Emitter, compiles them with tests/diff/harness.c, and runs each from random
states: x0-x7 point into the scratch buffer (or hold small integers), the buffer holds pointers into itself and random
data, SP sits near the buffer's top and LR is a sentinel address. Unicorn (Cortex-A57) stops when PC reaches the
sentinel. A case is skipped when Unicorn faults, writes outside the scratch buffer (module images are mapped
read-only), leaves the function, or runs longer than --steps instructions. Compares X0-X30, SP, V0-V31 and the
scratch buffer; NZCV is local to a generated function (recomp/flags.py).

Every BL and BLR goes to one stub on both sides (rt_stub in harness.c, Runner.stub here) instead of its callee. The
stub folds the guest state at the call into a digest and sets the caller-saved registers from it, so the test sees
whether the emitted code had every register in the Cpu at the call and reads them back after it. A branch out of the
function (a tail call: B, B.cond, CBZ, TBZ to another function, or a BR the generator sends through rt_dispatch) goes
to the stub too, which then returns to the function's caller, on both sides. Callers of another picked function are
dropped, as the C side would run that function instead of the stub.

--option NAME=VALUE sets lifter options (as the other differential tests): abi=pinned tests the pinned calling
convention (cradlelift/regs.py "Pinned ABI"), where the stub, as a lifted callee or rt/dispatch.c's slow path would,
stores the pinned registers into the Cpu before it reads them.

With --patches, the spin waits of the table (recomp/patches.py `spin`) are emitted with their gates, and functions
that hold one come first (a quarter of the picks at most); a case whose loop does not leave runs into --steps.

Usage: func.py --exefs DIR [--modules main,subsdk0,sdk] [--functions N] [--cases K] [--seed S] [--jobs J]
               [--patches FILE] [--host native|x86_64] [--option NAME=VALUE ...]
"""
import argparse
import os
import random
import subprocess
import sys
import time
import zlib
from collections import Counter
from pathlib import Path

import numpy as np
import unicorn as uc
from unicorn import arm64_const as A

from common import (BUF, BUF_SIZE, MSYS_BIN, ROOT, Emu, add_host_args, compiler, diff_state, host_flags, options_of,
                    rand_fpcr, rand_v, rand_x, run_harness)
from cradlelift import gen, patches
from cradlelift.layout import layout
from cradlelift.module import Module
import backend as be

SENTINEL = 0x7210000000  # LR on entry; never executed
PTR_LO, PTR_HI = BUF + 0x8000, BUF + 0x28000
STACK_TOP = BUF + 0x3F000
MIN_INSNS, MAX_INSNS = 6, 600


FNV = 0x100000001B3
M64 = (1 << 64) - 1


def splitmix(z):
    z = (z + 0x9E3779B97F4A7C15) & M64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
    return z ^ (z >> 31)


def call_mask(w):
    return ((w & 0xFC000000) == 0x94000000) | ((w & 0xFFFFFC1F) == 0xD63F0000)   # BL, BLR


def forbidden_mask(w):
    """Words a picked function must not contain."""
    m = (w & 0xFF000000) == 0xD4000000                    # SVC, HVC, SMC, BRK, HLT, DCPS
    sysi = (w & 0xFFC00000) == 0xD5000000                 # system: MRS, MSR, SYS (DC ZVA), hints, barriers
    hint_or_barrier = ((w & 0xFFFFF000) == 0xD5032000) | ((w & 0xFFFFF000) == 0xD5033000)
    m |= sysi & ~hint_or_barrier
    m |= (w & 0x3F000000) == 0x08000000                   # exclusives, load-acquire / store-release, CAS
    m |= (w & 0x3F200C00) == 0x38200000                   # LSE atomics
    return m


def cond_mask(w):
    return (((w & 0xFE000010) == 0x54000000) | ((w & 0x7E000000) == 0x34000000) |
            ((w & 0x7E000000) == 0x36000000))


def simd_mask(w):
    return ((w & 0x0E000000) == 0x0E000000) | (((w & 0x0A000000) == 0x08000000) & (((w >> 26) & 1) == 1))


def pick_functions(name, mod, count, r, spins=None, opt=None):
    """[(entry, end, tags)] of up to count functions of mod, plus the Emitter that will emit them. spins: {spin wait
    back-edge: head}, emitted with gates."""
    starts, _ = gen.discover(mod, opt)
    w = mod.words
    ends = np.append(starts[1:], len(w))

    def per_fn(mask):
        cs = np.concatenate([[0], np.cumsum(mask.astype(np.int64))])
        return cs[ends] - cs[starts]

    size = ends - starts
    ok = (per_fn(forbidden_mask(w)) == 0) & (per_fn(cond_mask(w)) > 0) & (size >= MIN_INSNS) & (size <= MAX_INSNS)
    has_br = per_fn((w & 0xFFFFFC1F) == 0xD61F0000) > 0
    has_call = per_fn(call_mask(w)) > 0
    cand = np.flatnonzero(ok)
    with_br = [int(i) for i in cand if has_br[i]]
    with_call = [int(i) for i in cand if has_call[i] and not has_br[i]]
    rest = [int(i) for i in cand if not has_br[i] and not has_call[i]]
    spins = spins or {}
    gated = np.searchsorted(mod.lo + starts * 4, np.array(sorted(spins), dtype=np.int64), side='right') - 1
    with_spin = sorted({int(i) for i in gated} & set(cand.tolist()))
    for pool in (with_spin, with_br, with_call, rest):
        r.shuffle(pool)
    emitter = gen.Emitter(mod, set((mod.lo + starts * 4).tolist()), opt=opt, spins=spins)
    picks, tags_seen = [], Counter()
    # Functions with a spin wait first, then with a br (jump tables, fallbacks), at most a quarter of the picks each;
    # then functions with calls, at most half.
    for pool, quota in ((with_spin, count // 4), (with_br, count // 4), (with_call, count // 2), (rest, count)):
        taken = 0
        for i in pool:
            if len(picks) >= count or taken >= quota:
                break
            entry, end = mod.lo + int(starts[i]) * 4, mod.lo + int(ends[i]) * 4
            if any(e == entry for e, _, _ in picks):
                continue
            tags = check_function(emitter, entry, end)
            if tags is None:
                continue
            if any(spins.get(x) is not None for x in range(entry, end, 4)):
                tags.add('spin_gate')
            picks.append((entry, end, tags))
            taken += 1
    picked = {e for e, _, _ in picks}
    picks = [p for p in picks if not callees(emitter, p[0], p[1]) & picked]
    for _, _, tags in picks:
        tags_seen.update(tags)
    print(f'{name}: {len(starts)} functions, {len(cand)} candidates, picked {len(picks)}: '
          f'{dict(tags_seen)}', flush=True)
    return picks, emitter


def call_sites(mod, entry, end):
    """Addresses of the BL and BLR instructions of [entry, end)."""
    return [a for a in range(entry, end, 4) if mod.lift(a).kind in ('bl', 'blr')]


def callees(emitter, entry, end):
    """Function starts the emitted C of [entry, end) calls or tail-calls directly (`f_<addr>(c)`, not through
    rt_dispatch)."""
    mod = emitter.mod
    out = set()
    for a in range(entry, end, 4):
        ins = mod.lift(a)
        if ins.kind in ('bl', 'b', 'bcond') and not entry <= ins.target < end and ins.target in emitter.starts:
            out.add(ins.target)
        elif ins.kind == 'bl' and ins.target in emitter.starts:   # a recursive call: the C calls the function itself
            out.add(ins.target)
    if mod.lift(end - 4).kind not in gen.TERMINATORS and end in emitter.starts:
        out.add(end)   # falls through into the next function: a tail call too
    return out


def check_function(emitter, entry, end):
    """Tags of a function the test can run in isolation, or None."""
    mod = emitter.mod
    insns = [mod.lift(a) for a in range(entry, end, 4)]
    if insns[-1].kind not in gen.TERMINATORS or not any(i.kind == 'ret' for i in insns):
        return None
    tags = set()
    for k, ins in enumerate(insns):
        a = entry + 4 * k
        if ins.kind in ('bl', 'blr'):
            tags.add('calls')
        if ins.kind in ('b', 'bcond'):
            if not entry <= ins.target < end:
                tags.add('tail')
            elif ins.target <= a:
                tags.add('loop')
        if ins.kind == 'br':
            jt = gen.jumptables.resolve(mod, a, entry, end)
            if jt:
                tags.add('jump_table')
            elif gen.jumptables.is_computed(mod, a, entry):
                tags.add('all_label_fallback')
            else:
                tags.add('br_dispatch')
    if 'all_label_fallback' in tags and ('tail' in tags or 'br_dispatch' in tags):
        return None   # (an unresolved computed br re-enters every label: Unicorn's way out would differ)
    if simd_mask(mod.words[(entry - mod.lo) >> 2:(end - mod.lo) >> 2]).any():
        tags.add('simd')
    return tags


def build(work, emitted, jobs, cflags, opt, backend='c'):
    """Compile the emitted functions with harness.c into work/func[.exe]; tests[k] is emitted[k]. backend 'ir': the
    functions through the IR backend, C for what it leaves (backend.py). Returns (exe, {entry: 'c' | 'ir' |
    'c: <reason>'})."""
    cc = compiler()
    env = dict(os.environ)
    if os.name == 'nt' and MSYS_BIN.exists():
        env['PATH'] = str(MSYS_BIN) + os.pathsep + env.get('PATH', '')
    # rt_abi.h in the work folder: the chunks, the table and harness.c see the lifted functions' convention
    (work / 'rt_abi.h').write_text(gen.abi_header(opt))
    flags = ['-O1', '-fno-strict-aliasing', '-Wno-return-type', '-Wno-unused-label', '-I', str(ROOT / 'rt'),
             '-I', str(work)]
    flags += cflags.split()
    groups = {}
    for name, entry, end, emitter in emitted:
        groups.setdefault(name, []).append((entry, end))
    srcs, n, lls, cov = [], max(1, jobs), [], {}
    for p in work.glob('*.ll'):
        p.unlink()
    for name, fns in groups.items():
        emitter = next(e for m, _, _, e in emitted if m == name)
        per = (len(fns) + n - 1) // n
        for j in range(0, len(fns), per):
            part = fns[j:j + per]
            for e, _ in part:
                cov[e] = 'c'
            if backend == 'ir':
                from cradlelift.ir import IRModule
                irm = IRModule(emitter)
                text, fallback = irm.chunk(name, j // per, part)
                ll = work / f'{name}_{j // per:03d}.ll'
                ll.write_text(text)
                lls.append(ll)
                for e, end in part:
                    cov[e] = 'ir'
                for e, end in fallback:
                    try:
                        irm.function(e, end)
                        cov[e] = 'c: ?'
                    except Exception as ex:
                        cov[e] = f'c: {ex}'
                part = fallback
                if not part:
                    continue
            path = work / f'{name}_{j // per:03d}.c'
            path.write_text(gen.chunk_text(name, j // per, emitter, part))
            srcs.append(path)
    table = work / 'table.c'
    called = set()
    for _, entry, end, emitter in emitted:
        called |= callees(emitter, entry, end)
    if opt.abi == 'pinned':   # a stub is a lifted callee: it gets the pinned registers and returns X0
        proto, ptr = 'RT_PIN_FN({});\n', '(GuestFn){}'
        stub = 'RT_PIN_FN({0}) {{ RT_PIN_STORE(c); rt_stub_call(c, {1}ull); return c->x[0]; }}\n'
    else:
        proto, ptr = 'void {}(Cpu *c);\n', '{}'
        stub = 'void {0}(Cpu *c) {{ rt_stub_call(c, {1}ull); }}\n'
    table.write_text('#include "cpu.h"\n' + ''.join(proto.format(gen.fname(e)) for _, e, _, _ in emitted) +
                     'GuestFn tests[] = {' + ','.join(ptr.format(gen.fname(e)) for _, e, _, _ in emitted) + '};\n' +
                     f'int ntests = {len(emitted)};\n' + 'void rt_stub_call(Cpu *c, uint64_t target);\n' +
                     ''.join(stub.format(gen.fname(t), hex(t)) for t in sorted(called)))
    srcs += [table, ROOT / 'tests' / 'diff' / 'harness.c']
    objs, procs = [], be.Jobs(jobs)
    for s in srcs:
        o = work / (s.stem + '.o')
        objs.append(o)
        procs.append([cc] + flags + ['-c', str(s), '-o', str(o)], env)
    if lls:
        objs += be.compile_ir(work, lls, cflags, procs)
    if procs.failed():
        raise SystemExit('compile failed')
    exe = work / ('func.exe' if os.name == 'nt' else 'func')
    subprocess.check_call([cc] + be.link_flags(cflags) + ['-o', str(exe)] + [str(o) for o in objs], env=env)
    return exe, cov


def make_buffer(r):
    out = bytearray()
    for _ in range(BUF_SIZE // 8):
        k = r.random()
        if k < 0.4:
            v = r.randrange(PTR_LO, PTR_HI, 8)
        elif k < 0.7:
            v = r.randrange(0, 256)
        else:
            v = r.getrandbits(64)
        out += v.to_bytes(8, 'little')
    return bytes(out)


def make_case(r):
    x = [rand_x(r) for _ in range(31)]
    for i in range(8):
        k = r.random()
        if k < 0.7:
            x[i] = r.randrange(PTR_LO, PTR_HI, 16)
        elif k < 0.9:
            x[i] = r.randrange(0, 64)
    x[30] = SENTINEL
    sp = STACK_TOP - r.randrange(0, 0x100, 16)
    return rand_fpcr(r), x, sp, r.getrandbits(4) << 28, [rand_v(r) for _ in range(32)]


class Runner:
    """Unicorn with the module images read-only, a block hook that stops when execution leaves the function, and a
    code hook on every call site of the picked functions that stops before the call, for the stub."""

    MAX_CALLS = 1000

    def __init__(self, images, buf0, sites):
        self.emu = Emu(images)
        mu = self.emu.mu
        for base, data in images:
            mu.mem_protect(base, (len(data) + 0xFFFF) & ~0xFFFF, uc.UC_PROT_READ | uc.UC_PROT_EXEC)
        mu.mem_map(SENTINEL, 0x1000)
        mu.mem_write(BUF, buf0)
        self.buf0 = buf0
        self.lo = self.hi = self.h = 0
        self.left = False
        self.at_call = None
        self.tail = None
        mu.hook_add(uc.UC_HOOK_BLOCK, self._block)
        # One hook per call site, all added before anything is translated, so no cached block lacks one.
        for a in sorted(sites):
            mu.hook_add(uc.UC_HOOK_CODE, self._call, begin=a, end=a)

    def _block(self, mu, address, size, user):
        if not self.lo <= address < self.hi and address != SENTINEL:
            # a branch out of the function: a tail call, to the stub as on the C side (then back to the caller)
            if self.tail is None and self.from_inside:
                self.tail = address
            else:
                self.left = True
            mu.emu_stop()
        self.from_inside = self.lo <= address < self.hi

    def _call(self, mu, address, size, user):
        if self.lo <= address < self.hi:
            self.at_call = address
            mu.emu_stop()

    def stub(self, a, tail=None):
        """harness.c rt_stub for the call at a, which Unicorn has not executed yet, or for the tail call to tail, which
        it has. Returns the address to resume at."""
        e, mu = self.emu, self.emu.mu
        if tail is not None:
            target = tail
        else:
            w = int.from_bytes(mu.mem_read(a, 4), 'little')
            if (w & 0xFC000000) == 0x94000000:   # BL
                imm = w & 0x03FFFFFF
                target = (a + ((imm - (1 << 26) if imm >> 25 else imm) << 2)) & M64
            else:                                 # BLR
                target = mu.reg_read(e.xregs[(w >> 5) & 31])
            mu.reg_write(A.UC_ARM64_REG_X30, a + 4)
        h = ((self.h ^ target) * FNV) & M64
        for val in list(mu.reg_read_batch(e.xregs)) + [mu.reg_read(A.UC_ARM64_REG_SP)]:
            h = ((h ^ val) * FNV) & M64
        for val in mu.reg_read_batch(e.qregs[:8]):
            h = ((h ^ (val & M64)) * FNV) & M64
            h = ((h ^ (val >> 64)) * FNV) & M64
        self.h = h
        regs = []
        for i in range(19):
            s = splitmix((h + i) & M64)
            regs.append((e.xregs[i], PTR_LO + ((s >> 4) % ((PTR_HI - PTR_LO) // 16)) * 16 if i < 8 and s & 3 else s))
        regs.append((A.UC_ARM64_REG_NZCV, splitmix((h + 19) & M64) >> 60 << 28))
        for i in range(8):
            regs.append((e.qregs[i], splitmix((h + 33 + 2 * i) & M64) << 64 | splitmix((h + 32 + 2 * i) & M64)))
        mu.reg_write_batch(regs)
        top = BUF + BUF_SIZE - 16
        n = int.from_bytes(mu.mem_read(top, 8), 'little')
        mu.mem_write(top, ((n + 1) & M64).to_bytes(8, 'little') + h.to_bytes(8, 'little'))
        return mu.reg_read(A.UC_ARM64_REG_X30) if tail is not None else a + 4

    def run(self, entry, end, case, steps):
        """(x, sp, nzcv, pc, v, crc of the buffer) or None if the case is skipped."""
        fpcr, x, sp, nzcv, v = case
        e, mu = self.emu, self.emu.mu
        self.lo, self.hi, self.left, self.h, self.tail, self.from_inside = entry, end, False, 0, None, True
        mu.reg_write_batch(list(zip(e.xregs, x[:31])) + list(zip(e.qregs, v)) +
                           [(A.UC_ARM64_REG_SP, sp), (A.UC_ARM64_REG_NZCV, nzcv), (A.UC_ARM64_REG_FPCR, fpcr)])
        pc, ok = entry, False
        try:
            for _ in range(self.MAX_CALLS):
                self.at_call = None
                mu.emu_start(pc, SENTINEL, count=steps)
                if self.tail is not None and not self.left:
                    pc = self.stub(None, self.tail)
                    self.tail = None
                    if pc != SENTINEL:   # the tail call's caller is not the test's: leave it
                        break
                    ok = True
                    break
                if self.at_call is None:
                    ok = not self.left and mu.reg_read(A.UC_ARM64_REG_PC) == SENTINEL
                    break
                pc = self.stub(self.at_call)
        except uc.UcError:
            ok = False
        if not ok:
            mu.mem_write(BUF, self.buf0)
            return None
        o = mu.reg_read_batch(e.out_regs)
        crc = zlib.crc32(bytes(mu.mem_read(BUF, BUF_SIZE)))
        mu.mem_write(BUF, self.buf0)
        return list(o[:31]), o[31], o[32] & 0xF0000000, o[33], list(o[34:]), crc


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--exefs', type=Path, default=os.environ.get('CRADLELIFT_TEST_EXEFS'),
                    help='a game ExeFS folder (or .nup); default $CRADLELIFT_TEST_EXEFS')
    ap.add_argument('--modules', default='main,subsdk0,sdk')
    ap.add_argument('--functions', type=int, default=400, help='per module')
    ap.add_argument('--cases', type=int, default=12, help='random states tried per function')
    ap.add_argument('--steps', type=int, default=200000, help='Unicorn instruction cap per case')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--jobs', type=int, default=min(4, os.cpu_count() or 4))
    ap.add_argument('--show', type=int, default=20)
    ap.add_argument('--patches', type=Path, help='patch table whose spin waits are emitted with their gates')
    add_host_args(ap)
    be.add_backend_arg(ap)
    args = ap.parse_args()
    if not args.exefs:
        raise SystemExit('func.py needs a game ExeFS: --exefs DIR or CRADLELIFT_TEST_EXEFS')
    opt = options_of(args)
    if args.backend == 'ir' and opt.abi == 'pinned':
        raise SystemExit("--backend ir: the IR backend writes the C convention only (options.abi = 'pinned' refused)")
    cflags = ' '.join(host_flags(args.host) + [f'-D{d}' for d in args.define] + ([args.cflags] if args.cflags else []) +
                      (['-fsanitize=undefined'] if getattr(args, 'ubsan', False) else []))
    r = random.Random(args.seed)
    t0 = time.time()
    want = args.modules.split(',')

    tag = '-'.join(['func'] + ([args.host] if args.host != 'native' else []) + [d.lower() for d in args.define] +
                   [o.replace('=', '_').replace("'", '').replace('"', '') for o in args.option] +
                   ([args.backend] if args.backend != 'c' else []))
    work = ROOT / 'build' / 'test' / tag
    work.mkdir(parents=True, exist_ok=True)
    images, emitted, tags = [], [], []
    mods = layout(args.exefs)
    table = patches.load(args.patches, mods) if args.patches else patches.Table()
    for name, base, _ in mods:
        if name not in want:
            continue
        from cradlelift.exefs import ExeFS
        mod = Module(name, ExeFS(args.exefs).spec(name), base, 'c', (), opt)
        img = work / f'{name}.img'
        img.write_bytes(mod.image)
        images.append((base, img, mod.image))
        picks, emitter = pick_functions(name, mod, args.functions, r, table.spins_for(name, base), opt)
        for entry, end, t in picks:
            emitted.append((name, entry, end, emitter))
            tags.append(t)
    print(f'picked {len(emitted)} functions ({time.time() - t0:.0f}s)', flush=True)

    t1 = time.time()
    exe, cov = build(work, emitted, args.jobs, cflags, opt, args.backend)
    if args.backend == 'ir':
        built_all = list(cov.values())
        print(f'IR coverage: {built_all.count("ir")} of {len(built_all)} functions in IR; left to C: '
              f'{dict(Counter(b[3:] for b in built_all if b != "ir").most_common(8))}', flush=True)
    print(f'compiled ({time.time() - t1:.0f}s)', flush=True)

    buf0 = make_buffer(r)
    sites = set()
    for _, entry, end, emitter in emitted:
        sites.update(call_sites(emitter.mod, entry, end))
    runner = Runner([(base, data) for base, _, data in images], buf0, sites)
    cases, expect, tested, skipped = [], [], set(), 0
    t2 = time.time()
    for k, (name, entry, end, _) in enumerate(emitted):
        for _ in range(args.cases):
            case = make_case(r)
            want_state = runner.run(entry, end, case, args.steps)
            if want_state is None:
                skipped += 1
                continue
            fpcr, x, sp, nzcv, v = case
            cases.append((k, fpcr, x, sp, nzcv, v, True))
            expect.append(want_state)
            tested.add(k)
    print(f'unicorn: {len(cases)} cases on {len(tested)} functions, {skipped} skipped ({time.time() - t2:.0f}s)',
          flush=True)

    t3 = time.time()
    recs, err = run_harness(exe, work, buf0, cases, [(base, img) for base, img, _ in images], stubs=True)
    if args.ubsan:
        from common import ubsan_reports
        be.print_ubsan('func', ubsan_reports(exe, work, buf0, cases, [(base, img) for base, img, _ in images],
                                             stubs=True),
                       lambda k: f'{emitted[k][0]} {gen.fname(emitted[k][1])} {sorted(tags[k])}')
    print(f'harness: {len(recs)} of {len(cases)} cases ({time.time() - t3:.0f}s)')
    if err:
        k = cases[len(recs)][0] if len(recs) < len(cases) else None
        where = f', stopped in {emitted[k][0]} {emitted[k][1]:#x}' if k is not None else ''
        print(f'harness failed: {err}{where}')

    fails, nfail = {}, 0
    tally = be.Tally('func', args.backend)
    for case, want_state, got in zip(cases, expect, recs):
        # Generated functions keep NZCV in a local (cradlelift/flags.py) and leave c->nzcv as it was: flags only count
        # where the function reads them, which the registers and memory show.
        d = diff_state(got, want_state, check_pc=False, check_mem=True, check_nzcv=False)
        tally.add('functions (' + ('simd' if 'simd' in tags[case[0]] else 'integer') + ')',
                  'ir' if cov[emitted[case[0]][1]] == 'ir' else 'c', bool(d))
        if d:
            nfail += 1
            fails.setdefault(case[0], d[:4])
    by_tag, fail_tag = Counter(), Counter()
    for k in tested:
        by_tag.update(tags[k] or {'plain'})
        if k in fails:
            fail_tag.update(tags[k] or {'plain'})
    print(f'{len(tested)} functions, {len(cases)} cases: {nfail} failing cases, {len(fails)} failing functions '
          f'({time.time() - t0:.0f}s total)')
    print(f'  tested by tag: {dict(by_tag)}; failing by tag: {dict(fail_tag)}')
    for k, d in list(fails.items())[:args.show]:
        name, entry, end, _ = emitted[k]
        print(f'  {name:8} {gen.fname(entry)} ({(end - entry) // 4} insns, {sorted(tags[k])}, '
              f'{cov[entry]}): {"; ".join(d)}')
    tally.print()
    return 1 if fails or err else 0


if __name__ == '__main__':
    sys.exit(main())
