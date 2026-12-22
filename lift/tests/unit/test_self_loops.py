# SPDX-License-Identifier: GPL-3.0-or-later
"""tools/self_loops.py on small objects: every arm64 and x86-64 branch form to itself is counted, a guest self-loop
in the C offsets one, and the baseline check fails only on extras it does not allow."""
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))

import equiv  # noqa: E402
import sample  # noqa: E402
import self_loops  # noqa: E402

ARM64 = """
    .text
    .globl f_10
f_10:
    b .
    b.ne .
    cbz w0, .
    cbnz x1, .
    tbz w2, #3, .
    tbnz x3, #40, .
    b 2f                        // a local branch forward: not counted
2:  ret
    .globl f_20
f_20:
    cbz w0, 1f
1:  ret
"""

X86 = """
    .text
    .globl f_30
f_30:
    jmp .
    jne .
    ret
"""

C = """void f_10(Cpu *c) {
L_10:;
    goto L_10;
}
"""


@unittest.skipUnless(sample.available() and (shutil.which('llvm-objdump') or shutil.which('objdump')),'needs clang, ld.lld, llvm-objcopy and objdump')
class SelfLoops(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        work = sample.WORK / 'self_loops'
        shutil.rmtree(work, ignore_errors=True)
        (work / 'gen' / 'main').mkdir(parents=True)
        (work / 'gen' / 'main' / 'main_000.c').write_text(C)
        cls.host = {}
        for name, target, src in (('arm64', 'aarch64-linux-gnu', ARM64), ('x86', 'x86_64-linux-gnu', X86)):
            s = work / f'{name}.s'
            s.write_text(src)
            o = work / f'{name}.o'
            subprocess.check_call([sample.CLANG, '-target', target, '-c', str(s), '-o', str(o)])
            cls.host.update(self_loops.host_counts(o))
        cls.guest = self_loops.guest_counts(work / 'gen')
        cls.work = work

    def test_counts(self):
        self.assertEqual(self.host, {'f_10': 6, 'f_30': 2})
        self.assertEqual(dict(self.guest), {'f_10': 1})
        self.assertEqual(self_loops.extras(self.host, self.guest), {'f_10': 5, 'f_30': 2})

    def test_pinned(self):
        # options.abi = 'pinned'; the loop is in the static fb_ of the second function
        gen = self.work / 'pinned'
        (gen / 'main').mkdir(parents=True)
        loop = 'L_10:;\n    goto L_10;\n}\n'
        (gen / 'main' / 'main_0000.c').write_text(
            '// header\n\nRT_PIN_FN(f_10) {\n' + loop
            + '\nstatic RT_PIN_FN(fb_20);\nRT_PIN_FN(f_20) {\n}\nstatic RT_PIN_FN(fb_20) {\n' + loop)
        self.assertEqual(dict(self_loops.guest_counts(gen)), {'f_10': 1, 'f_20': 1})
        self.assertEqual(self_loops.host_name('_fb_20.cold'), 'f_20')
        self.assertEqual(sorted(equiv.functions(gen / 'main')), ['f_10', 'f_20'])

    def test_baseline(self):
        extra = self_loops.extras(self.host, self.guest)
        base = self.work / 'baseline.txt'
        base.write_text('# reviewed\nf_10 5\nf_30 1  # one known\n')
        self.assertEqual(self_loops.over(extra, self_loops.read_baseline(base)), {'f_30': 2})
        base.write_text('f_10 5\nf_30 2\n')
        self.assertEqual(self_loops.over(extra, self_loops.read_baseline(base)), {})


if __name__ == '__main__':
    unittest.main()
