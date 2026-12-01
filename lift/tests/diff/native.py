# SPDX-License-Identifier: GPL-3.0-or-later
"""The second reference: guest instructions run natively on an AArch64 host (tests/diff/native.c), as a cross-check of
Unicorn. On an Apple silicon Mac the host ISA is the guest's, so where the two references disagree, one of them is
wrong, or the Apple core differs from the Switch's Cortex-A57 (FPCR.AH and the other ARMv8.7 FP controls, the
implementation-defined choices): never a lifter bug by itself. The differential tests report the disagreements apart
(--native) and keep Unicorn as the reference for pass/fail; each disagreement also says which of the two the lifted
code matched.

Not run natively (the callers leave them out): system registers, PAC (the host's keys sign), timers, exceptions.
"""
import json
import platform
import struct
import subprocess
import sys

from common import OUT_SIZE, ROOT, compiler, write_cases

NOUT = OUT_SIZE   # native.c's Out is harness.c's, with the stopping signal in place of the padding
SIGNALS = {5: 'SIGTRAP', 4: 'SIGILL', 8: 'SIGFPE', 10: 'SIGBUS', 11: 'SIGSEGV', 14: 'SIGALRM'}


def available():
    return sys.platform == 'darwin' and platform.machine().lower() == 'arm64'


def build(work):
    exe = work / 'native'
    src = ROOT / 'tests' / 'diff' / 'native.c'
    if not exe.exists() or exe.stat().st_mtime < src.stat().st_mtime:
        subprocess.check_call([compiler(), '-O1', '-o', str(exe), str(src)])
    return exe


def literal_data(w, pc):
    """(address, bytes) a PC-relative load reads (LDR/LDRSW/PRFM literal, general or SIMD), else (0, 0)."""
    if (w & 0x3B000000) != 0x18000000:
        return 0, 0
    imm = (w >> 5) & 0x7FFFF
    tgt = pc + ((imm - (1 << 19) if imm >> 18 else imm) << 2)
    opc, simd = w >> 30, (w >> 26) & 1
    n = (4, 8, 16, 0)[opc] if simd else (4, 8, 4, 0)[opc]
    return (tgt, n) if n else (0, 0)


def run(work, buf0, cases, code_base, code_bytes, tests):
    """Run cases natively. tests[k] = (pc, words, data address, data bytes). Returns records like
    common.run_harness's, plus the signal name that stopped each case."""
    exe = build(work)
    (work / 'native_buf.bin').write_bytes(buf0)
    (work / 'native_code.bin').write_bytes(code_bytes)
    with open(work / 'native_tests.bin', 'wb') as f:
        for t in tests:
            f.write(struct.pack('<4Q', *t))
    order = sorted(range(len(cases)), key=lambda i: cases[i][0])   # by test: the code region changes per test
    write_cases(work / 'native_cases.bin', [cases[i] for i in order])
    out = work / 'native_out.bin'
    p = subprocess.run([str(exe), str(work / 'native_buf.bin'), str(work / 'native_cases.bin'), str(out),
                        str(work / 'native_code.bin'), f'{code_base:x}', str(work / 'native_tests.bin')],
                       capture_output=True)
    if p.returncode:
        raise SystemExit(f'native runner failed ({p.returncode}): {p.stderr.decode(errors="replace")[-500:]}')
    data = out.read_bytes()
    recs = [None] * len(cases)
    for j, i in enumerate(order):
        rec = data[j * NOUT:(j + 1) * NOUT]
        x = struct.unpack_from('<31Q', rec, 0)
        fault = struct.unpack_from('<Q', rec, 248)[0]
        sp, nzcv, pc, mem = struct.unpack_from('<4Q', rec, 256)
        v = [int.from_bytes(rec[288 + 16 * j2:304 + 16 * j2], 'little') for j2 in range(32)]
        fpsr, sig = struct.unpack_from('<QQ', rec, 800)
        recs[i] = (x, sp, nzcv, pc, mem, v, fpsr, SIGNALS.get(sig, str(sig)), fault)
    return recs


class Report:
    """Unicorn-vs-native disagreements per class, each with which reference the lifted code matched."""

    def __init__(self, test):
        self.test = test
        self.rows = {}
        self.examples = {}

    def add(self, cls, what, lifted_matches, example):
        """what: a short kind of disagreement ('v0', 'nzcv', 'fault', ...); lifted_matches: 'unicorn', 'native',
        'neither' or None (not run)."""
        r = self.rows.setdefault(cls, {'cases': 0, 'disagree': 0, 'lifted_matches_native': 0,
                                       'lifted_matches_unicorn': 0, 'stopped': 0, 'unpredictable_differ': 0})
        r['cases'] += 1
        if what is None:
            return
        if what == 'stopped':
            r['stopped'] += 1
            return
        if what == 'unpredictable':
            r['unpredictable_differ'] += 1
            return
        r['disagree'] += 1
        if lifted_matches == 'native':
            r['lifted_matches_native'] += 1
        elif lifted_matches == 'unicorn':
            r['lifted_matches_unicorn'] += 1
        ex = self.examples.setdefault(cls, {})
        key = example[0]
        if key not in ex and len(ex) < 12:
            ex[key] = example[1]

    def print(self):
        for cls, r in sorted(self.rows.items()):
            print(f'  native {cls}: {r["cases"]} cases, {r["disagree"]} Unicorn-vs-native disagreements '
                  f'(lifted code matched native {r["lifted_matches_native"]}, Unicorn {r["lifted_matches_unicorn"]}), '
                  f'{r["stopped"]} not measured (watchdog, or X18 zeroed by macOS), {r["unpredictable_differ"]} CONSTRAINED UNPREDICTABLE differ '
                  f'(not compared)')
            for k, e in self.examples.get(cls, {}).items():
                print(f'      {k}: {e}')
        print('NATIVE ' + json.dumps({'test': self.test, 'classes': self.rows,
                                      'examples': {c: list(e.items()) for c, e in self.examples.items()}}), flush=True)


def compare(want, nat, check_pc, check_mem, check_nzcv=True, check_fpsr=False):
    """Fields where Unicorn's state (want) and the native record differ; ['fault: ...'] when the native run
    faulted or stopped somewhere else than Unicorn."""
    from common import FPSR_BITS
    x, sp, nz, pc, mem, v, fpsr, sig, fault = nat
    if sig in ('SIGSEGV', 'SIGBUS') and fault == pc and check_pc:
        sig = 'SIGTRAP'   # a branch to an address outside the code region: it stopped where it went
    if sig not in ('SIGTRAP',):
        return [f'{sig} at pc {pc:x}' + (f' address {fault:x}' if sig in ('SIGSEGV', 'SIGBUS') else '')]
    d = [f'x{j}' for j in range(31) if x[j] != want[0][j]]
    if sp != want[1]:
        d.append('sp')
    if check_nzcv and nz != want[2]:
        d.append('nzcv')
    if check_pc and pc != want[3]:
        d.append('pc')
    if check_mem and mem != want[5]:
        d.append('memory')
    d += [f'v{j}' for j in range(32) if v[j] != want[4][j]]
    if check_fpsr and len(want) > 6 and want[6] is not None and (fpsr ^ want[6]) & FPSR_BITS:
        d.append('fpsr')
    return d


def cross_check(test, cases, expect, recs, eligible, class_of, describe, check, work, buf0, code_base, code_bytes,
                meta, fpsr=False, unpredictable=None):
    """Run the eligible cases natively and report Unicorn-vs-native disagreements (Report). check(case) gives
    (check_pc, check_mem); meta[k]: (pc, words, data address, data bytes) of test k; recs: the lifted code's records
    (to say which reference it matched). unpredictable(k): CONSTRAINED UNPREDICTABLE encodings (the CPU may pick
    another of the allowed results, or UNDEFINED): run, counted apart, not compared."""
    from common import diff_state
    idx = [i for i, c in enumerate(cases) if eligible(c[0])]
    nat = run(work, buf0, [cases[i] for i in idx], code_base, code_bytes, meta)
    rep = Report(test)
    for i, n in zip(idx, nat):
        k = cases[i][0]
        cpc, cmem = check(cases[i])
        d = compare(expect[i], n, cpc, cmem, check_fpsr=fpsr)
        cls = class_of(k)
        if unpredictable and unpredictable(k):
            rep.add(cls, 'unpredictable' if d else None, None, (describe(k), ', '.join(d[:2])) if d else None)
            continue
        if d == ['x18'] and n[0][18] == 0:   # X18 zeroed by a kernel entry in both runs (native.c): not the CPU's
            rep.add(cls, 'stopped', None, None)
            continue
        if d and n[7] == 'SIGALRM':
            rep.add(cls, 'stopped', None, None)
            continue
        if not d:
            rep.add(cls, None, None, None)
            continue
        lifted = None
        if i < len(recs):
            g = recs[i]
            if not diff_state(g, expect[i], cpc, cmem):
                lifted = 'unicorn'
            elif n[7] == 'SIGTRAP' and not diff_state(g, (n[0], n[1], n[2], n[3], n[5], n[4]) +
                                                      ((n[6],) if fpsr else ()), cpc, cmem):
                lifted = 'native'
            else:
                lifted = 'neither'
        x0 = cases[i]
        regs = ', '.join(d[:4])
        rep.add(cls, d[0], lifted, (describe(k), f'{regs} (fpcr {x0[1]:x}, lifted code matched {lifted}); '
                                                 f'e.g. ' + detail(d, expect[i], n)))
    rep.print()
    return rep


def detail(d, want, n):
    """One differing field, Unicorn's value against the native one."""
    f = d[0]
    if f.startswith('x') and f[1:].isdigit():
        j = int(f[1:])
        return f'{f} unicorn {want[0][j]:x} native {n[0][j]:x}'
    if f.startswith('v') and f[1:].isdigit():
        j = int(f[1:])
        return f'{f} unicorn {want[4][j]:032x} native {n[5][j]:032x}'
    if f == 'nzcv':
        return f'nzcv unicorn {want[2]:x} native {n[2]:x}'
    if f == 'fpsr':
        return f'fpsr unicorn {want[6]:x} native {n[6]:x}'
    if f == 'pc':
        return f'pc unicorn {want[3]:x} native {n[3]:x}'
    return f
