# SPDX-License-Identifier: GPL-3.0-or-later
"""The CPU is separate from guest buffers, which may still overlap each other."""
import shutil
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import runner  # noqa: E402
import sample  # noqa: E402

SRC = """
.text
.globl fn_leaf
fn_leaf:
    ldr q0, [x0]
    fmla v0.4s, v1.4s, v2.4s
    str q0, [x1]
    ldr q3, [x0]
    ret
.globl fn_host
fn_host:
    ldr q0, [x0]
    svc #1
    ret
.globl fn_call
fn_call:
    ldr q0, [x0]
    bl fn_leaf
    ret
.globl fn_indirect
fn_indirect:
    ldr q0, [x0]
    blr x2
    ret
"""

BODY = """
    float a[] = {1, 2, 3, 4, 5};
    c->x[0] = (uintptr_t)a;
    c->x[1] = (uintptr_t)(a + 1);
    memcpy(&c->v[1], a, 16);
    memcpy(&c->v[2], a, 16);
    CALL(f_@LEAF@);
    float want[] = {1, 2, 6, 12, 20};
    return memcmp(a, want, sizeof a) || memcmp(&c->v[0], want + 1, 16) || memcmp(&c->v[3], want, 16);
"""


@unittest.skipUnless(sample.available() and shutil.which('clang') and sys.platform != 'win32',
                     'needs clang, ld.lld and llvm-objcopy, and a POSIX host')
class SimdLeaf(unittest.TestCase):
    def test_overlap_and_boundaries(self):
        _, syms = sample.build(SRC)
        leaf = f'{syms["fn_leaf"]:x}'
        enable = 'restrict_simd_leaf = true\n'
        for i, opts in enumerate((enable, '', enable + 'abi = "pinned"\n')):
            with self.subTest(options=opts):
                rc, log, out = runner.run(f'simd-leaf-{i}', SRC, opts, BODY.replace('@LEAF@', leaf))
                self.assertEqual(rc, 0, log)
                text = ''.join(p.read_text() for p in (out / 'main').glob('main_0*.c'))
                self.assertEqual(text.count('Cpu *__restrict c'), int(i == 0))
                if not i:
                    self.assertIn(f'void f_{leaf}(Cpu *__restrict c)', text)
