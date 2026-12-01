# SPDX-License-Identifier: GPL-3.0-or-later
"""The C backend's fast float regions (options.fast_fp) next to a branch out of the function."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from cradlelift import gen  # noqa: E402
from cradlelift.lifter import Lifter  # noqa: E402
from cradlelift.module import Module  # noqa: E402
from cradlelift.options import Options  # noqa: E402

BASE = 0x7000000000
NOP = 0xd503201f
FADD_S = 0x1e222820   # fadd s0, s1, s2


class FakeNso:
    relocs, syms = [], []


def module(words, opt):
    """A Module over the given instruction words at BASE (no NSO file: the parts gen.py reads)."""
    m = Module.__new__(Module)
    m.name, m.nso, m.base = 'test', FakeNso(), BASE
    m.image = np.asarray(words, dtype='<u4').tobytes()
    m.lo, m.hi = BASE, BASE + 4 * len(words)
    m.words = np.frombuffer(m.image, dtype='<u4')
    m.lifter = Lifter(BASE, 'c', opt)
    m._cache = {}
    return m


def b(frm, to):
    return 0x14000000 | (((to - frm) // 4) & 0x3FFFFFF)


class FastFpThenBranchOut(unittest.TestCase):
    def test_tail_call_after_region(self):
        # a fast float region, then a branch out of the function (its tail call) in the same function
        opt = Options(fpsr=True, fast_fp=True)
        m = module([FADD_S] * 8 + [b(BASE + 32, BASE + 0x1000)] + [NOP] * 0x400, opt)
        text = gen.chunk_text('test', 0, gen.Emitter(m, {BASE}, None, opt), [(BASE, BASE + 36)])
        self.assertIn('c->pc = 0x7000001000ull; __attribute__((musttail)) return rt_dispatch(c);', text)


if __name__ == '__main__':
    unittest.main()
