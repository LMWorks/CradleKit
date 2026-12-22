#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Compare two lifter outputs (gen --out folders): file by file, then function by function, and sort every differing
function into the option or fix that explains it.

Why: the merged lifter must reproduce each original lifter's output exactly with the game's legacy profile, and every
difference under the recommended profile must trace back to a named fix (README.md, "Equivalence check"). Outputs are
large (Orbitals' is about 2 GB of C), so files are hashed as they stream and functions are kept as hashes and file
offsets, never as text, until a differing pair is classified.

Usage: python3 tools/equiv.py A B [--json OUT] [--show N]
       A: the original lifter's output, B: the merged lifter's. Prints a summary; exit 0 when byte-identical.
Generated files hold game code: run this on local copies only and keep its report to counts.
"""
import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

# A function's definition under either convention (options.abi)
FN = re.compile(rb'(?:^|\n)(?:(?:static )?void (f_[0-9a-f]+)\(Cpu \*c\)|RT_PIN_FN\((f_[0-9a-f]+)\)) \{')
VOLATILE = {'timings', 'seconds', 'chunks_written', 'stale_chunks_removed', 'profile', 'options'}
LIFT_STAMP = Path('lift-stamp.json')


def file_hash(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        while b := f.read(8 << 20):
            h.update(b)
    return h.hexdigest()


def strip(d):
    """A manifest without what varies from run to run (timings) or names the run (profile, options)."""
    if isinstance(d, dict):
        return {k: strip(v) for k, v in d.items() if k not in VOLATILE}
    if isinstance(d, list):
        return [strip(v) for v in d]
    return d


def functions(moddir):
    """{function name: (sha256, file, offset, length)} over every chunk of a module folder."""
    out = {}
    for p in sorted(moddir.glob('*_[0-9][0-9][0-9][0-9].c')):
        data = p.read_bytes()
        parts = data.split(b'\n\n')
        off = 0
        for i, part in enumerate(parts):
            if i:   # the first part is the header and prototypes
                m = FN.search(part)
                if m:
                    out[(m.group(1) or m.group(2)).decode()] = (hashlib.sha256(part).digest(), p, off, len(part))
            off += len(part) + 2
    return out


def text(entry):
    _, p, off, n = entry
    with open(p, 'rb') as f:
        f.seek(off)
        return f.read(n).decode()


STL = re.compile(r'__atomic_store_n\(\(uint(\d+)_t \*\)\(uintptr_t\)\((.*?)\), \(uint\1_t\)(.*?), __ATOMIC_SEQ_CST\);')


def normalise(b, a):
    """Both texts in one form for the purely textual options (loop barriers removed from both, B's seq_cst STLR and
    CNTFRQ written as A's); returns (A's text, B's text, classes)."""
    cls = []
    bar = '__asm__ volatile("" ::: "memory"); '
    if b.count(bar) != a.count(bar):
        cls.append('loop_barrier')
    t = b.replace(bar, '')
    a = a.replace(bar, '')
    u = STL.sub(lambda m: f'stl{m.group(1)}({m.group(2)}, {m.group(3)});', t)
    if u != t and 'stl' in a:
        cls.append('stlr seq_cst')
        t = u
    if 'rt_tick_hz()' in t and 'rt_tick_hz()' not in a:
        for old in ('19200000ull', 'RT_TICK_HZ'):
            if old in a:
                t = t.replace('rt_tick_hz()', old)
                cls.append('cntfrq')
                break
    return a, t, cls


def markers(a, b):
    """Classes recognised by what only one side contains (they change the flow or the plans, not just one line)."""
    cls = []
    if 'rt_pacga' in b and 'rt_pacga' not in a:
        cls.append('pacga')
    if ('(uint16_t)0x8000' in b or '(uint16_t)0x7fff' in b) and 'simd vector' in a:
        cls.append('fp16_sign')
    if 'branch reg variant' in a and 'branch reg variant' not in b:
        cls.append('pac_branches')
    if 'branch reg variant' in b and 'branch reg variant' not in a:
        cls.append('pac_branches (narrower)')
    if 'ffcmp_' in b and 'ffcmp_' not in a:
        cls.append('lazy_fcmp')
    if 'ffcmp_' in a and 'ffcmp_' not in b:
        cls.append('lazy_fcmp off')
    if 'rt_setjmp_arm' in a + b or 'rt_sj_owner' in a + b:
        cls.append('setjmp')
    return cls


def compare(a, b, show):
    report = {'files': Counter(), 'differing_files': [], 'modules': {}}
    fa = {p.relative_to(a) for p in a.rglob('*') if p.is_file()}
    fb = {p.relative_to(b) for p in b.rglob('*') if p.is_file()}
    for rel in sorted((fa | fb) - {LIFT_STAMP}):
        if rel not in fa or rel not in fb:
            report['files']['only in ' + ('A' if rel in fa else 'B')] += 1
            report['differing_files'].append(str(rel))
            continue
        if rel.name == 'manifest.json':
            same = strip(json.loads((a / rel).read_text())) == strip(json.loads((b / rel).read_text()))
        else:
            same = (a / rel).stat().st_size == (b / rel).stat().st_size and file_hash(a / rel) == file_hash(b / rel)
        report['files']['identical' if same else 'differing'] += 1
        if not same:
            report['differing_files'].append(str(rel))
    for moddir in sorted(p for p in a.iterdir() if p.is_dir()):
        name = moddir.name
        if not (b / name).is_dir():
            continue
        if not any(str(Path(name)) in f for f in report['differing_files']):
            report['modules'][name] = {'functions': 'all files identical'}
            continue
        A, B = functions(moddir), functions(b / name)
        starts_a = sorted(int(k[2:], 16) for k in A)
        starts_b = sorted(int(k[2:], 16) for k in B)
        nxt_a = dict(zip(starts_a, starts_a[1:] + [None]))
        nxt_b = dict(zip(starts_b, starts_b[1:] + [None]))
        cls, examples = Counter(), {}
        same = 0
        for k in sorted(set(A) | set(B)):
            if k not in A or k not in B:
                cls['discovery: start only in ' + ('A' if k in A else 'B')] += 1
                continue
            if A[k][0] == B[k][0]:
                same += 1
                continue
            ta, tb = text(A[k]), text(B[k])
            addr = int(k[2:], 16)
            c = []
            if nxt_a[addr] != nxt_b[addr]:
                c.append('discovery: end moved')
            na, t, n = normalise(tb, ta)
            if t == na:
                c += n
            else:
                c += markers(ta, tb) + n
            key = ' + '.join(sorted(set(c))) or 'UNCLASSIFIED'
            cls[key] += 1
            if key == 'UNCLASSIFIED' and len(examples) < show:
                examples[k] = (ta, tb)
        report['modules'][name] = {'functions_a': len(A), 'functions_b': len(B), 'identical': same,
                                   'classes': dict(cls.most_common())}
        for k, (ta, tb) in examples.items():
            print(f'--- unclassified {name} {k} (first differing lines)')
            la, lb = ta.split('\n'), tb.split('\n')
            for i in range(max(len(la), len(lb))):
                x = la[i] if i < len(la) else '<none>'
                y = lb[i] if i < len(lb) else '<none>'
                if x != y:
                    print(f'  A: {x[:200]}\n  B: {y[:200]}')
                    break
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('a', type=Path)
    ap.add_argument('b', type=Path)
    ap.add_argument('--json', type=Path)
    ap.add_argument('--show', type=int, default=3, help='unclassified functions to print the first difference of')
    args = ap.parse_args()
    r = compare(args.a, args.b, args.show)
    out = {'files': dict(r['files']), 'differing_files': len(r['differing_files']),
           'differing_non_chunk_files': [f for f in r['differing_files'] if not re.search(r'_\d{4}\.c$', f)],
           'modules': r['modules']}
    print(json.dumps(out, indent=1))
    if args.json:
        args.json.write_text(json.dumps(out, indent=1) + '\n')
    return 0 if not r['differing_files'] else 1


if __name__ == '__main__':
    sys.exit(main())
