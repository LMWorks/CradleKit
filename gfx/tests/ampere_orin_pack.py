#!/usr/bin/env python3
"""Packs nxnative's Ampere ground truth (dm/gfx/tests/ampere_orin/: each op's program and the 1,024 rows a Jetson Orin,
sm_87, computed) into the flat file t_gpu_ampere_orin reads (CG_TEST_AMPERE_ORIN). Only the recorded ops, none of
nxnative's synthetic variants. nxnative's own lists (APPROX: the ops whose result is an approximation; KNOWN: the ops it
knows to differ, with its reason) are read from its test's source and carried along as flags and notes.

  python3 gfx/tests/ampere_orin_pack.py <nxnative>/dm/gfx/tests/ampere_orin /Volumes/Working/tmp/cradlekit_orin.bin

Layout, little endian: "CGAO" u32 version (1) u32 ops; per op: str name, str family, str ins (input kinds), str outs
(output kinds), str note (KNOWN's reason or ""), u32 flags (1 exact bits: NaN against NaN is not equal; 2 APPROX),
u32 cases, u32 program bytes, the program, u32 rows[cases * W] (W = len(ins) + len(outs): each row its inputs, then the
GPU's outputs). str: u16 length, bytes."""
import ast
import gzip
import json
import struct
import sys
from pathlib import Path

EXACT_BITS = {'f2fp_pack_bf16x2', 'f2fp_pack_f16x2_relu'}   # (as nxnative's load_fixture marks them)
# Approximate on the console too, beyond nxnative's APPROX list: MUFU.TANH is within about 2^-11 of tanh (up to ~130
# ULP from the correctly rounded value in the recordings), which no host formula reproduces bit for bit
APPROX_TOO = {'mufu_tanh', 'mufu_tanh_f16x2'}


def lists_of(test_py):
    """APPROX and KNOWN from nxnative's test, by parsing it (it is not imported: it needs its tool chain)"""
    approx, known = set(), {}
    if not test_py.exists():
        return approx, known
    for node in ast.parse(test_py.read_text()).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name == 'APPROX':
                approx = set(ast.literal_eval(node.value))
            elif name == 'KNOWN':
                known = dict(ast.literal_eval(node.value))
    return approx, known


def s(v):
    b = v.encode()
    return struct.pack('<H', len(b)) + b


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    fixture, out = Path(sys.argv[1]), Path(sys.argv[2])
    approx, known = lists_of(fixture.parent / 'test_dmsh_ampere_orin.py')
    doc = json.loads((fixture / 'manifest.json').read_text())
    blob = gzip.decompress((fixture / 'ampere_orin.u32.gz').read_bytes())
    parts = [b'CGAO', struct.pack('<II', 1, len(doc['ops']))]
    for o in doc['ops']:
        prog = blob[o['prog'][0]:o['prog'][0] + o['prog'][1]]
        rows = blob[o['rows'][0]:o['rows'][0] + o['rows'][1]]
        w = len(o['ins']) + len(o['outs'])
        if len(prog) % 16 or len(rows) != o['cases'] * w * 4:
            sys.exit(f"{o['name']}: bad sizes")
        flags = (1 if o['name'] in EXACT_BITS else 0) | (2 if o['name'] in approx or o['name'] in APPROX_TOO else 0)
        parts += [s(o['name']), s(o['family']), s(o['ins']), s(o['outs']), s(known.get(o['name'], '')),
                  struct.pack('<III', flags, o['cases'], len(prog)), prog, rows]
    out.write_bytes(b''.join(parts))
    print(f"{out}: {len(doc['ops'])} ops, {out.stat().st_size} bytes")


if __name__ == '__main__':
    main()
