# SPDX-License-Identifier: GPL-3.0-or-later
"""The backend axis of the differential tests: the same guest instructions lifted by the C backend (cradlelift/gen.py)
or the LLVM IR backend (cradlelift/ir.py), built into the same harness and compared with the same reference.

--backend picks how a test's instructions become code:

- `c` (the default, unchanged): each test is the lifter's C for its instructions pasted into a function body
  (common.build_harness), registers and flags in the Cpu. This is what the tests always did.
- `c-fn`: each test is a guest function of its own, [pc, pc + 4n), emitted by the generator's Emitter the way a game's
  chunks are (registers in locals, the flag plan, the sync at the exits), compiled as C.
- `ir`: the same functions through the IR backend (IRModule.chunk), compiled from LLVM IR with the IR shims
  (rt/ir_shims.c, rt/ir_shims_fp.c) linked in; a function the IR backend leaves to C (its fallback) is the C
  backend's, and is counted apart ("IR coverage"), never as IR.

`c-fn` and `ir` lift exactly the same functions, so their difference is the backend's alone. A function's exit is how a
game's code leaves it: a branch out of it, and the fall-through past its last instruction, end in rt_dispatch with
c->pc set; harness.c (In.pcmode) records the first such pc as the case's PC, or ~0 when the function returned.

The IR is compiled with LLVM's clang and linked with llvm-link (LLVM_BIN, else `llvm-config --bindir`, else Homebrew's
llvm@21); the C parts with common.compiler(), as the C backend's tests.
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from common import MSYS_BIN, ROOT, Jobs, compiler  # noqa: F401 (Jobs: func.py)

BACKENDS = ('c', 'c-fn', 'ir')
RETURNED = (1 << 64) - 1   # harness.c: the function returned without reaching rt_dispatch


def add_backend_arg(ap):
    ap.add_argument('--backend', default='c', choices=BACKENDS,
                    help='c: instruction bodies (default); c-fn: one generated function per test, C backend; '
                         'ir: the same functions through the LLVM IR backend (C fallback counted apart)')


def llvm_bin():
    b = os.environ.get('LLVM_BIN')
    if b:
        return Path(b)
    cfg = shutil.which('llvm-config')
    if cfg:
        return Path(subprocess.check_output([cfg, '--bindir'], text=True).strip())
    for p in ('/opt/homebrew/opt/llvm@21/bin', '/usr/local/opt/llvm@21/bin', '/usr/lib/llvm-21/bin'):
        if Path(p, 'llvm-link').exists():
            return Path(p)
    raise SystemExit('--backend ir needs LLVM 21 (llvm-link, clang): set LLVM_BIN')


class FakeNso:
    relocs, syms = [], []

    def __init__(self):
        self.text = (0, 0)


def module(base, words, opt):
    """A cradlelift Module over the instruction words at base (no NSO file: what gen.py and ir.py read)."""
    from cradlelift.lifter import Lifter
    from cradlelift.module import Module
    m = Module.__new__(Module)
    m.name, m.nso, m.base = 'test', FakeNso(), base
    m.image = np.asarray(words, dtype='<u4').tobytes()
    m.lo, m.hi = base, base + 4 * len(words)
    m.words = np.frombuffer(m.image, dtype='<u4')
    m.lifter = Lifter(base, 'c', opt)
    from collections import OrderedDict
    m._cache = OrderedDict()
    return m


def _env():
    env = dict(os.environ)
    if os.name == 'nt' and MSYS_BIN.exists():
        env['PATH'] = str(MSYS_BIN) + os.pathsep + env.get('PATH', '')
    return env


def _target(cflags):
    t = cflags.split()
    return t[t.index('-target'):t.index('-target') + 2] if '-target' in t else []


def build_functions(work, base, words, tests, groups, backend, jobs, cflags):
    """Build the harness for function-form tests.

    base, words: the code image (every test's instructions at its pc). No address is a function start for the
    generator, so a branch out of a test's function and the fall-through past its end leave through rt_dispatch.
    tests: [(entry, end, pre, group)] in test order: tests[k] is `void t<k>(Cpu *c) { <pre> f_<entry>(c); }`.
    groups: {group: Options}: the lifter options each group's functions are lifted with (one module and Emitter per
    group). backend: 'c-fn' or 'ir'.
    Returns (exe, coverage): coverage[k] is 'ir', or 'c' for c-fn, or 'c: <reason>' when the IR backend left the
    function to C."""
    from cradlelift import gen
    objs, procs, coverage = compile_functions(work, base, words, [(e, n, g) for e, n, _, g in tests], groups, backend,
                                              jobs, cflags)
    table = work / 'table.c'
    fnames = sorted({gen.fname(e) for e, _, _, _ in tests})
    table.write_text('#include "cpu.h"\n#include "simd.h"\n' + ''.join(f'void {f}(Cpu *c);\n' for f in fnames) +
                     ''.join(f'static void t{k}(Cpu *c) {{ {pre} {gen.fname(e)}(c); }}\n'
                             for k, (e, _, pre, _) in enumerate(tests)) +
                     'GuestFn tests[] = {' + ','.join(f't{k}' for k in range(len(tests))) + '};\n' +
                     f'int ntests = {len(tests)};\n')
    objs += compile_c(work, [table, ROOT / 'tests' / 'diff' / 'harness.c'], cflags, procs)
    if procs.failed():
        raise SystemExit('compile failed')
    exe = work / ('harness.exe' if os.name == 'nt' else 'harness')
    subprocess.check_call([compiler()] + link_flags(cflags) + ['-o', str(exe)] + [str(o) for o in objs], env=_env())
    return exe, coverage


def link_flags(cflags):
    """The flags the link needs of cflags: the target, and the sanitizers' runtimes (--ubsan)."""
    return _target(cflags) + ([] if sys.platform == 'darwin' else ['-fuse-ld=lld']) + \
        [f for f in cflags.split() if f.startswith('-fsanitize')]


def compile_c(work, srcs, cflags, procs, extra=()):
    """Start compiling C sources as the differential tests do; returns the objects (procs gets the processes)."""
    flags = ['-O1', '-fno-strict-aliasing', '-Wno-unused-label', '-Wno-return-type', '-I', str(ROOT / 'rt'),
             '-I', str(work)] + list(extra) + cflags.split()
    objs = []
    for s in srcs:
        o = work / (Path(s).stem + '.o')
        objs.append(o)
        procs.append([compiler()] + flags + ['-c', str(s), '-o', str(o)], _env())
    return objs


def compile_functions(work, base, words, fns, groups, backend, jobs, cflags, extra=()):
    """Emit and start compiling the functions fns ([(entry, end, group)]) with the C backend (c-fn) or the IR backend
    (ir, C for its fallback). Returns (objects, processes, coverage by index of fns)."""
    from cradlelift import gen
    if backend == 'ir':
        from cradlelift.ir import IRModule   # the llvm-stage2 branch only
    for p in list(work.glob('g*_*.ll')) + list(work.glob('g*_*.c')):
        p.unlink()
    srcs, lls, coverage = [], [], {}
    by_entry = {}
    for k, (entry, end, g) in enumerate(fns):
        by_entry.setdefault(entry, []).append(k)
    for g, opt in groups.items():
        (work / 'rt_abi.h').write_text(gen.abi_header(opt))
        part_all = sorted({(e, n) for e, n, gg in fns if gg == g})
        if not part_all:
            continue
        em = gen.Emitter(module(base, words, opt), set(), None, opt)
        n = max(1, min(jobs * 2, len(part_all) // 150 + 1))
        per = (len(part_all) + n - 1) // n
        for j in range(0, len(part_all), per):
            part = part_all[j:j + per]
            stem = f'g{g}_{j // per:03d}'
            if backend == 'ir':
                irm = IRModule(em)
                text, fallback = irm.chunk(f'g{g}', j // per, part)
                (work / f'{stem}.ll').write_text(text)
                lls.append(work / f'{stem}.ll')
                reasons = {}
                for e, end in fallback:   # chunk() counts reasons only: ask each function again for its own
                    try:
                        irm.function(e, end)
                    except Exception as ex:   # IRError (or a lowering bug: shown as the reason)
                        reasons[e] = str(ex)
                for e, _ in part:
                    for k in by_entry[e]:
                        coverage[k] = f'c: {reasons[e]}' if e in reasons else 'ir'
                part = fallback
            else:
                for e, _ in part:
                    for k in by_entry[e]:
                        coverage[k] = 'c'
            if part:
                (work / f'{stem}.c').write_text(gen.chunk_text(f'g{g}', j // per, em, part))
                srcs.append(work / f'{stem}.c')
    procs = Jobs(jobs)
    objs = compile_c(work, srcs, cflags, procs, extra)
    if lls:
        objs += compile_ir(work, lls, cflags, procs, extra)
    return objs, procs, coverage


def compile_ir(work, lls, cflags, procs, extra=()):
    """Compile IR chunks as a game's build would: the shims (rt/ir_shims.c, rt/ir_shims_fp.c) built to bitcode with
    the same macros, linked into each chunk (internalized, so they inline and do not collide between chunks), then
    the chunk optimised and compiled. Appends the compile processes to procs; returns the objects."""
    lb = llvm_bin()
    clang, link = str(lb / 'clang'), str(lb / 'llvm-link')
    flags = ['-O2', '-fno-strict-aliasing', '-I', str(ROOT / 'rt'), '-I', str(work)] + list(extra) + cflags.split()
    if sys.platform == 'darwin':   # LLVM's own clang does not find the SDK for a cross target by itself
        flags += ['-isysroot', subprocess.check_output(['xcrun', '--show-sdk-path'], text=True).strip()]
    shims = []
    for s in ('ir_shims.c', 'ir_shims_fp.c'):
        bc = work / (Path(s).stem + '.bc')
        subprocess.check_call([clang] + flags + ['-c', '-emit-llvm', str(ROOT / 'rt' / s), '-o', str(bc)])
        shims.append(str(bc))
    objs = []
    for ll in lls:
        bc = ll.with_suffix('.linked.bc')
        subprocess.check_call([link, str(ll), '--only-needed', '--internalize'] + shims + ['-o', str(bc)])
        o = ll.with_suffix('.ir.o')   # (the chunk's C fallback is <stem>.o)
        objs.append(o)
        # -O1, as the C parts: the IR is optimised the way the C chunks are
        procs.append([clang, '-O1', '-Wno-override-module'] + list(extra) + cflags.split() +
                     ['-c', str(bc), '-o', str(o)])
    return objs


def fix_pc(got, ret_kind):
    """A function-form record's PC: ~0 (returned) is the return address in X30 for a RET, as gen.py's `return;`
    gives the caller."""
    if got[3] == RETURNED and ret_kind:
        return (got[0], got[1], got[2], got[0][30]) + tuple(got[4:])
    return got


class Tally:
    """Cases and mismatches per class, split by what built them (IR, or C under --backend ir), for the
    side-by-side report (tests/run.py --accuracy reads the ACCURACY line)."""

    def __init__(self, test, backend):
        self.test, self.backend = test, backend
        self.d = {}

    def add(self, cls, built, failed, intended=False):
        row = self.d.setdefault(cls, {'cases': 0, 'mismatches': 0, 'intended': 0, 'ir_cases': 0, 'ir_mismatches': 0})
        row['cases'] += 1
        if intended:
            row['intended'] += 1
        elif failed:
            row['mismatches'] += 1
        if built == 'ir':
            row['ir_cases'] += 1
            row['ir_mismatches'] += bool(failed and not intended)

    def print(self, extra=None):
        out = {'test': self.test, 'backend': self.backend, 'classes': self.d}
        if extra:
            out.update(extra)
        print('ACCURACY ' + json.dumps(out, sort_keys=True), flush=True)


def print_ubsan(test, reports, describe):
    """--ubsan: print the reports (common.ubsan_reports) by site with the instructions that reached each, and an UBSAN
    line for tests/run.py --accuracy. describe(k): the test's instruction(s) and class."""
    by_site = {}
    for site, msg, k in reports:
        by_site.setdefault((site, msg), []).append(k)
    print(f'ubsan: {len(by_site)} sites')
    rows = []
    for (site, msg), ks in sorted(by_site.items()):
        what = [describe(k) if k is not None else '?' for k in ks]
        print(f'  {site}: {msg}\n      from: ' + ' | '.join(what))
        rows.append({'site': site, 'message': msg, 'from': what})
    print('UBSAN ' + json.dumps({'test': test, 'sites': rows}), flush=True)
