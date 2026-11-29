#!/usr/bin/env python3
"""The SM86 / SM87 (Ampere, the Switch 2's GPU) opcode table from NVIDIA's disassembler, without any game code: every
12-bit opcode is tried with generated operand patterns, nvdisasm (CUDA's, -b SM87) says which encodings are valid and
names them, mutation rounds (single-bit flips, the other forms of bits 9-11, valid operand bits moved into the opcodes
still missing) widen the set, and the translator's result for each valid encoding (x_ampere_each) is joined to it.
nvdisasm's output is facts about the encoding: only mnemonics, modifiers and counts are kept here, no text of NVIDIA's.

  python3 ampere_opcode_table.py gen OUT.bin                      the first candidates (4,096 opcodes x 32 patterns,
                                                                  each with and without scheduling bits)
  python3 ampere_opcode_table.py round VALID.bin OUT.bin SEED     the next round's candidates from the valid ones
  python3 ampere_opcode_table.py valid IN.bin OUT.bin             (where nvdisasm is) IN's valid encodings: nvdisasm
                                                                  names the bad ones' addresses, or, where it does not,
                                                                  bisection; also writes OUT.txt (index, text)
  python3 ampere_opcode_table.py table VALID.bin VALID.txt XL OUT.tsv
        XL: x_ampere_each's lines for VALID.bin (index, opcode, status, reason). OUT.tsv: per opcode the mnemonics and
        modifiers nvdisasm gave, the encodings found (guard !PT left out), those whose text names an invalid sub-field
        (INVALIDn / ???n), those it prints no text for, and of the rest how many the translator took and its reasons
        for the others

The committed ampere_opcode_table.tsv came from gen and six rounds alone (548 opcodes; an earlier run that also
mutated encodings seen in Orbitals' programs found 546, all of them among these). The environment variable NVDISASM
names the disassembler (default: CUDA 12.8's on Windows)."""
import collections
import os
import random
import re
import struct
import subprocess
import sys

NVDISASM = os.environ.get('NVDISASM', r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin\nvdisasm.exe')
GUARD_PT = 7 << 12
# Scheduling bits (105-127) as NVIDIA's compiler writes them before a branch or a store (a stall of 5, the yield, no
# barriers): nvdisasm calls flow, barrier and store encodings with all of them zero illegal
CONTROL = 0x000fea << 40


def read(path):
    b = open(path, 'rb').read()
    return [struct.unpack_from('<QQ', b, i) for i in range(0, len(b), 16)]


def write(path, encs):
    open(path, 'wb').write(b''.join(struct.pack('<QQ', lo, hi) for lo, hi in encs))


def base(op, regs):
    lo = op | GUARD_PT | regs << 16 | regs << 24 | regs << 32
    hi = regs
    for at in (68, 77, 81, 84, 87):   # (predicate fields: PT)
        hi |= 7 << (at - 64)
    return lo, hi


def gen(out):
    rng = random.Random(87)
    encs = []
    for op in range(4096):
        encs += [base(op, 0), base(op, 0xff), base(op, 0x3f)]
        for k in range(29):
            lo, hi = base(op, 0xff)
            if k % 2:
                lo |= rng.getrandbits(4) << 60
            mask = rng.getrandbits(27) << 8   # (bits 72-98)
            hi = (hi & ~(((1 << 27) - 1) << 8)) | mask if k % 3 else hi | mask
            if k % 5 == 0:
                lo = (lo & 0xffff) | rng.getrandbits(48) << 16
            encs.append((lo, hi & ((1 << 41) - 1)))
        encs += [(lo, hi | CONTROL) for lo, hi in encs[-32:]]
    write(out, encs)
    print(len(encs))


def round_(valid, out, seed):
    encs = read(valid)
    by = collections.defaultdict(list)
    for lo, hi in encs:
        by[lo & 0xfff].append((lo, hi))
    rng = random.Random(seed)
    res = set()
    for op, l in by.items():
        if len(l) < 60:   # (single-bit flips of a few)
            for lo, hi in l[:3]:
                for bit in range(12, 91):
                    res.add((lo ^ (1 << bit), hi) if bit < 64 else (lo, hi ^ (1 << (bit - 64))))
        for lo, hi in rng.sample(l, min(4, len(l))):   # (the other forms)
            for form in range(8):
                res.add(((lo & ~0xe00) | form << 9, hi))
    pool = rng.sample(encs, min(600, len(encs)))
    for op in range(4096):   # (valid operand bits under the opcodes still missing)
        if op not in by:
            for lo, hi in rng.sample(pool, min(30, len(pool))):
                res.add(((lo & ~0xfff) | op, hi))
    res -= set(encs)
    write(out, sorted(res))
    print(len(res))


def disassemble(encs, path):
    write(path, encs)
    return subprocess.run([NVDISASM, '-b', 'SM87', '-hex', path], capture_output=True, text=True, errors='replace')


def valid(inp, out):
    encs = read(inp)
    tmp = out + '.part'
    good = []

    def walk(items):
        r = disassemble(items, tmp)
        bad = set(int(m.group(1), 16) // 16 for m in re.finditer(r'at address 0x([0-9a-fA-F]+)', r.stderr))
        if bad:
            walk([e for i, e in enumerate(items) if i not in bad])
            return
        if not r.stderr.strip():
            good.extend(items)
            return
        if len(items) > 1:
            h = len(items) // 2
            walk(items[:h])
            walk(items[h:])
    for i in range(0, len(encs), 4096):
        walk(encs[i:i + 4096])
    write(out, good)
    r = disassemble(good, tmp)
    os.remove(tmp)
    lines = []
    for l in r.stdout.splitlines():
        m = re.match(r'\s*/\*([0-9a-f]+)\*/\s+(.*?)\s*;?\s*/\* 0x([0-9a-f]{16}) \*/', l)
        if m:
            text = re.sub(r'^@!?U?P[T0-9]+\s+', '', m.group(2))
            lines.append('%d\t%s' % (int(m.group(1), 16) // 16, ' '.join(text.split())[:100]))
    open(os.path.splitext(out)[0] + '.txt', 'w').write('\n'.join(lines) + '\n')
    print(len(encs), '->', len(good), 'valid,', len(set(lo & 0xfff for lo, _ in good)), 'opcodes')


def table(vbin, vtxt, xl, out):
    encs = read(vbin)
    text = {}
    for l in open(vtxt, errors='replace'):
        if '\t' in l:
            i, t = l.rstrip('\n').split('\t', 1)
            text[int(i)] = t
    ops = collections.defaultdict(lambda: {'mn': collections.Counter(), 'mods': collections.Counter(), 'n': 0,
                                           'invalid': 0, 'unnamed': 0, 'ok': 0, 'bad': collections.Counter()})
    for l in open(xl, errors='replace'):
        p = l.rstrip('\n').split('\t')
        if len(p) < 3:
            continue
        i = int(p[0])
        lo, _ = encs[i]
        if (lo >> 12) & 0xf == 0xf:   # (guard !PT: never runs)
            continue
        o = ops[lo & 0xfff]
        o['n'] += 1
        t = text.get(i)
        if not t:
            o['unnamed'] += 1
            continue
        word = t.split()[0]
        o['mn'][word.split('.')[0]] += 1
        for m in word.split('.')[1:]:
            o['mods'][m] += 1
        if 'INVALID' in t or '???' in t:
            o['invalid'] += 1
            continue
        why = p[3] if len(p) > 3 else ''
        # (not the instruction's: an unaligned constant offset or a read past the program, the harness's; a constant
        # bank NVN 2 does not bind, 18-23 and 25-31, refused by design)
        if p[2] == 'ok' or 'unaligned constant' in why or 'read past' in why or 'constant buffer bank' in why:
            o['ok'] += 1
            continue
        why = re.sub(r'\([0-9a-f]{32}\)', '', why)
        why = re.sub(r' at 0x[0-9a-f]+', '', why).replace('translating: ', '').replace(' is not implemented', '')
        o['bad'][why.strip()[:80]] += 1
    with open(out, 'w') as f:
        f.write('opcode\tmnemonic\tmodifiers\tencodings\tinvalid_subfield\tunnamed\ttranslated\trefused\treasons\n')
        for op in sorted(ops):
            o = ops[op]
            named = o['n'] - o['invalid'] - o['unnamed']
            mods = sorted(m for m in o['mods'] if not m.startswith('INVALID') and not m.startswith('???'))
            f.write('%03x\t%s\t%s\t%d\t%d\t%d\t%d\t%d\t%s\n' % (
                op, '/'.join(m for m, _ in o['mn'].most_common()), ' '.join(mods[:40]), o['n'], o['invalid'],
                o['unnamed'], o['ok'], named - o['ok'], ' | '.join('%s (%d)' % kv for kv in o['bad'].most_common(3))))
    print(len(ops), 'opcodes')


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else ''
    if cmd == 'gen' and len(sys.argv) == 3:
        gen(sys.argv[2])
    elif cmd == 'round' and len(sys.argv) == 5:
        round_(sys.argv[2], sys.argv[3], int(sys.argv[4]))
    elif cmd == 'valid' and len(sys.argv) == 4:
        valid(sys.argv[2], sys.argv[3])
    elif cmd == 'table' and len(sys.argv) == 6:
        table(*sys.argv[2:6])
    else:
        sys.exit(__doc__)
